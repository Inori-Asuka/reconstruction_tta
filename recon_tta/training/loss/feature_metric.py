"""Feature-metric reprojection loss.

Instead of comparing raw RGB values across views (photometric loss), this
loss compares dense feature maps extracted from VGGT's aggregator.  The
aggregator features have undergone alternating-attention over all input
frames and encode both appearance and cross-view geometry — making them
more robust than RGB to brightness changes, occlusions, and textureless
regions.

Formulation (see vggt_tta_self_supervised_losses.md §9):
    F_reproj(p) = F_src( π(K_src · T_src⁻¹ · T_ref · D_ref(p) · K_ref⁻¹ · p̃) )
    L = Σ_{i,j,p} w(p) · ρ( F_reproj(p) − F_ref(p) )

where F are the aggregator patch-token features at each spatial position,
and ρ is the Huber robust loss.

Reference:
    VGGT TTA self-supervised losses, §9 Feature-metric BA / Reprojection Loss.
    Shu et al., "Feature-metric Loss for Self-supervised Learning of Depth and
    Egomotion", ECCV 2020.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .geometry import EPS, pixel_grid


def _pool_depth_to_features(
    depth_nhw: torch.Tensor,
    feature_h: int,
    feature_w: int,
) -> torch.Tensor:
    """Average-pool depth to match the feature map spatial resolution."""
    return F.adaptive_avg_pool2d(depth_nhw.unsqueeze(1), (feature_h, feature_w)).squeeze(1)


def _scale_intrinsics_to_features(
    intrinsics_n33: torch.Tensor,
    image_h: int,
    image_w: int,
    feature_h: int,
    feature_w: int,
) -> torch.Tensor:
    """Scale camera intrinsics from image-pixel to feature-pixel coordinates.

    K_feat = diag(feat_w/img_w, feat_h/img_h, 1) · K
    """
    scale_x = float(feature_w) / max(float(image_w), 1.0)
    scale_y = float(feature_h) / max(float(image_h), 1.0)
    K_feat = intrinsics_n33.clone()
    K_feat[:, 0, [0, 2]] *= scale_x
    K_feat[:, 1, [1, 2]] *= scale_y
    return K_feat


def _warp_features(
    src_features_bchw: torch.Tensor,
    ref_depth_1hw: torch.Tensor,
    ref_K_33: torch.Tensor,
    ref_c2w_44: torch.Tensor,
    src_K_33: torch.Tensor,
    src_w2c_44: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Warp source features to reference view via predicted depth and poses.

    Same geometric pipeline as ``warp_source_to_reference`` in geometry.py,
    but operates on feature tensors [B, C, H_f, W_f] instead of RGB.

    Args:
        src_features_bchw: Source feature maps [B, C, H_f, W_f].
        ref_depth_1hw: Reference depth at feature resolution [1, H_f, W_f].
        ref_K_33: Reference intrinsics at feature resolution [3, 3].
        ref_c2w_44: Reference camera-to-world [4, 4].
        src_K_33: Source intrinsics at feature resolution [3, 3].
        src_w2c_44: Source world-to-camera [4, 4].

    Returns:
        warped: Source features sampled at projected locations [B, C, H_f, W_f].
        valid: Boolean validity mask [B, 1, H_f, W_f].
    """
    B, C, h_f, w_f = src_features_bchw.shape

    # Homogeneous pixel grid at feature resolution
    grid = pixel_grid(h_f, w_f, device=src_features_bchw.device, dtype=src_features_bchw.dtype)
    grid = grid.expand(B, -1, -1)  # [B, H_f*W_f, 3]

    # Backproject: X_cam = D * K_ref⁻¹ * p̃
    cam = torch.bmm(torch.linalg.inv(ref_K_33.unsqueeze(0)), grid.transpose(1, 2))
    cam = cam * ref_depth_1hw.view(1, 1, -1)

    # Transform to source camera frame
    cam_h = torch.cat([cam, torch.ones_like(cam[:, :1])], dim=1)
    src_cam = torch.bmm(src_w2c_44.unsqueeze(0), torch.bmm(ref_c2w_44.unsqueeze(0), cam_h))[:, :3]

    # Project to source feature-pixel coordinates
    proj = torch.bmm(src_K_33.unsqueeze(0), src_cam)
    x = proj[:, 0:1] / (proj[:, 2:3] + EPS)
    y = proj[:, 1:2] / (proj[:, 2:3] + EPS)

    # Normalize to [-1, 1] for grid_sample
    x_norm = 2.0 * (x / max(w_f - 1, 1)) - 1.0
    y_norm = 2.0 * (y / max(h_f - 1, 1)) - 1.0
    sample_grid = torch.stack([x_norm, y_norm], dim=-1).view(B, h_f, w_f, 2)

    valid = (
        (ref_depth_1hw > EPS)
        & (src_cam[:, 2:3].view(1, 1, h_f, w_f) > EPS)
        & (sample_grid[..., 0].abs().unsqueeze(1) <= 1.0)
        & (sample_grid[..., 1].abs().unsqueeze(1) <= 1.0)
    )

    warped = F.grid_sample(src_features_bchw, sample_grid, mode="bilinear", padding_mode="border", align_corners=True)
    return warped, valid


def _edge_pairs_feat(n: int, offsets: tuple[int, ...], bidirectional: bool, device: torch.device):
    """Build (src, ref) frame-index pairs (same as photometric._edge_pairs)."""
    src, ref = [], []
    for offset in offsets:
        for j in range(offset, n):
            i = j - offset
            src.append(i)
            ref.append(j)
            if bidirectional:
                src.append(j)
                ref.append(i)
    return torch.tensor(src, device=device), torch.tensor(ref, device=device)


def compute_feature_metric_loss(
    rgb_n3hw: torch.Tensor,
    prediction: dict[str, torch.Tensor],
    *,
    edge_offsets: tuple[int, ...] = (1,),
    bidirectional: bool = False,
    huber_delta: float = 0.5,
    feature_lambda: float = 1.0,
) -> dict[str, torch.Tensor | int]:
    """Feature-metric reprojection loss using VGGT aggregator features.

    Requires ``features_s2chw`` in the prediction dict — set
    ``return_features=True`` on the wrapper's ``forward_depth_pose`` call.

    The loss works at the feature map's native spatial resolution (typically
    37×37 for VGGT with patch_size=14 on 518 px inputs).  Depth and
    intrinsics are pooled/scaled accordingly.

    Args:
        rgb_n3hw: Input frames [N, 3, H, W] (used only for device/dtype and
                  to determine the image resolution for intrinsics scaling).
        prediction: Dict with ``depth_nhw``, ``intrinsics_n33``, ``c2w_n44``,
                    ``w2c_n44``, and ``features_s2chw`` [N, C_feat, H_f, W_f].
        edge_offsets: Frame-gap sizes for constructing (src, ref) pairs.
        bidirectional: If True, evaluate both forward and backward.
        huber_delta: Huber loss delta in feature space.
        feature_lambda: Overall weight (combined with registry weight).

    Returns:
        Dict with ``loss``, ``feature_error``, ``valid_ratio``, ``num_edges``.
    """
    features = prediction.get("features_s2chw")
    if features is None:
        raise ValueError(
            "feature_metric loss requires features_s2chw in prediction. "
            "Set return_features=True on forward_depth_pose."
        )

    n_frames = rgb_n3hw.shape[0]
    _, _, image_h, image_w = rgb_n3hw.shape
    _, c_feat, h_feat, w_feat = features.shape

    depth = prediction["depth_nhw"]
    intr = prediction["intrinsics_n33"]
    c2w = prediction["c2w_n44"]
    w2c = prediction["w2c_n44"]

    # Pool depth to feature resolution (use avg to be robust)
    depth_feat = _pool_depth_to_features(depth, h_feat, w_feat)

    # Scale intrinsics to feature-pixel coordinates
    K_feat = _scale_intrinsics_to_features(intr, image_h, image_w, h_feat, w_feat)

    src_idx, ref_idx = _edge_pairs_feat(
        n_frames, edge_offsets, bidirectional, rgb_n3hw.device
    )
    if src_idx.numel() == 0:
        zero = rgb_n3hw.new_zeros(())
        return {"loss": zero, "feature_error": zero, "valid_ratio": zero, "num_edges": 0}

    errors = []
    valid_ratios = []

    for k in range(src_idx.numel()):
        s = int(src_idx[k])
        r = int(ref_idx[k])

        # Warp source features to reference
        warped, valid = _warp_features(
            features[s : s + 1],          # [1, C_feat, h_f, w_f]
            depth_feat[r : r + 1],         # [1, h_f, w_f]
            K_feat[r],                     # [3, 3]
            c2w[r],                        # [4, 4]
            K_feat[s],                     # [3, 3]
            w2c[s],                        # [4, 4]
        )

        ref_features = features[r : r + 1]

        # Feature-metric error: Huber over feature dimension, then spatial mean
        diff = warped - ref_features  # [1, C_feat, h_f, w_f]
        # Per-pixel feature distance (L2 over channels)
        feat_dist = diff.norm(dim=1, keepdim=True)  # [1, 1, h_f, w_f]

        # Huber robust loss
        abs_dist = feat_dist.abs()
        quadratic = 0.5 * feat_dist.pow(2)
        linear = huber_delta * (abs_dist - 0.5 * huber_delta)
        robust = torch.where(abs_dist <= huber_delta, quadratic, linear)

        weight = valid.float()
        total_error = (robust * weight).sum()
        total_weight = weight.sum().clamp_min(1.0)
        errors.append(total_error)
        valid_ratios.append(weight.mean())

    feature_error = torch.stack(errors).sum() / max(len(errors), 1)
    valid_ratio = torch.stack(valid_ratios).mean() if valid_ratios else rgb_n3hw.new_zeros(())

    return {
        "loss": float(feature_lambda) * feature_error,
        "feature_error": feature_error,
        "valid_ratio": valid_ratio,
        "num_edges": int(src_idx.numel()),
    }
