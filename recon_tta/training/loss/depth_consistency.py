"""Multi-view depth consistency loss.

Enforces that predicted depth maps are consistent across views: the depth
value of a 3D point projected from frame i should match the depth predicted
at the corresponding pixel in frame j. Unlike photometric loss, this operates
in depth space and is invariant to brightness changes.

Formulation:
    p̂_j = π(K_j · T_j⁻¹ · T_i · D_i(p_i) · K_i⁻¹ · p̃_i)
    L = Σ ρ( D_i(p_i)_reprojected_to_j - D_j(p̂_j) )

where D_i(p_i)_reprojected_to_j is the Z-coordinate of the transformed 3D point
in frame j's camera frame, and ρ is scale-invariant L1 loss.

Reference:
    Bian et al., "Unsupervised Scale-consistent Depth and Ego-motion Learning
    from Monocular Video", NeurIPS 2019.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .geometry import EPS, pixel_grid


def _edge_pairs(
    n: int, offsets: tuple[int, ...], bidirectional: bool, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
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


def _scale_invariant_l1(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Scale-invariant L1 loss per element, robust to global scale shifts."""
    diff = pred - target
    diff = diff - diff.mean()
    return diff.abs().mean()


def compute_depth_consistency_loss(
    rgb_n3hw: torch.Tensor,
    prediction: dict[str, torch.Tensor],
    *,
    edge_offsets: tuple[int, ...] = (1,),
    bidirectional: bool = False,
    min_depth: float = 1.0e-4,
    sample_stride: int = 2,
) -> dict[str, torch.Tensor | int]:
    """Multi-view depth consistency: depths should agree when reprojected.

    Args:
        rgb_n3hw: Input frames [N, 3, H, W] (used for device/dtype, shape).
        prediction: Dict with ``depth_nhw``, ``intrinsics_n33``, ``c2w_n44``,
                    ``w2c_n44``.
        edge_offsets: Frame-gap sizes for constructing (src, ref) pairs.
        bidirectional: If True, evaluate both directions.
        min_depth: Minimum depth for valid point consideration.
        sample_stride: Pixel stride for subsampling (efficiency).

    Returns:
        Dict with ``loss``, ``depth_error``, ``valid_ratio``, ``num_edges``.
    """
    n_frames = rgb_n3hw.shape[0]
    _, _, height, width = rgb_n3hw.shape

    src_idx, ref_idx = _edge_pairs(n_frames, edge_offsets, bidirectional, rgb_n3hw.device)
    if src_idx.numel() == 0:
        zero = rgb_n3hw.new_zeros(())
        return {"loss": zero, "depth_error": zero, "valid_ratio": zero, "num_edges": 0}

    depth = prediction["depth_nhw"]
    intr = prediction["intrinsics_n33"]
    c2w = prediction["c2w_n44"]
    w2c = prediction["w2c_n44"]

    # Subsample pixel grid for efficiency
    ys = torch.arange(0, height, sample_stride, device=rgb_n3hw.device, dtype=torch.float32)
    xs = torch.arange(0, width, sample_stride, device=rgb_n3hw.device, dtype=torch.float32)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    grid_homo = torch.stack([gx.flatten(), gy.flatten(), torch.ones_like(gy.flatten())], dim=0)  # [3, S]
    num_samples = grid_homo.shape[1]

    errors = []
    valid_counts = []

    for k in range(src_idx.numel()):
        s = int(src_idx[k])
        r = int(ref_idx[k])

        # Backproject source pixels to 3D camera coordinates
        K_inv = torch.linalg.inv(intr[s])
        cam = (K_inv @ grid_homo) * depth[s, gy.long(), gx.long()].flatten().unsqueeze(0)  # [3, S]

        valid_s = (depth[s, gy.long(), gx.long()] > min_depth).flatten()
        if not valid_s.any():
            continue

        cam = cam[:, valid_s]

        # Transform to ref camera frame
        cam_h = torch.cat([cam, torch.ones_like(cam[:1])], dim=0)
        ref_cam = (w2c[r] @ c2w[s] @ cam_h)[:3]  # [3, S_valid]

        # Compute depth in ref frame (Z component)
        depth_reproj = ref_cam[2]  # [S_valid]

        # Project to ref pixel coordinates
        proj = intr[r] @ ref_cam
        u = proj[0] / (proj[2] + EPS)
        v = proj[1] / (proj[2] + EPS)

        in_bounds = (
            (ref_cam[2] > min_depth)
            & (u >= 0) & (u < width - 1)
            & (v >= 0) & (v < height - 1)
        )
        if not in_bounds.any():
            continue

        u = u[in_bounds]
        v = v[in_bounds]
        depth_reproj = depth_reproj[in_bounds]

        # Sample ref depth at projected locations
        u_norm = 2.0 * u / max(width - 1, 1) - 1.0
        v_norm = 2.0 * v / max(height - 1, 1) - 1.0
        grid = torch.stack([u_norm, v_norm], dim=-1).view(1, -1, 1, 2)
        depth_ref = depth[r].unsqueeze(0).unsqueeze(1)  # [1, 1, H, W]
        depth_ref_sampled = F.grid_sample(
            depth_ref, grid, mode="bilinear", padding_mode="border", align_corners=True
        ).squeeze()

        # Scale-invariant error on log depth
        valid = (depth_ref_sampled > min_depth) & (depth_reproj > min_depth)
        if not valid.any():
            continue

        log_reproj = torch.log(depth_reproj[valid].clamp_min(min_depth))
        log_ref = torch.log(depth_ref_sampled[valid].clamp_min(min_depth))
        diff = log_reproj - log_ref
        diff = diff - diff.mean()
        errors.append(diff.abs().sum())
        valid_counts.append(valid.sum().float())

    if not errors:
        zero = rgb_n3hw.new_zeros(())
        return {"loss": zero, "depth_error": zero, "valid_ratio": zero, "num_edges": 0}

    depth_error = torch.stack(errors).sum() / torch.stack(valid_counts).sum().clamp_min(1.0)
    valid_ratio = torch.stack(valid_counts).sum() / max(1, len(errors) * num_samples)
    return {
        "loss": depth_error,
        "depth_error": depth_error,
        "valid_ratio": valid_ratio,
        "num_edges": int(src_idx.numel()),
    }
