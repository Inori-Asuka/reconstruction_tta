"""Frozen-teacher feature reprojection loss.

This is a more conservative variant of ``feature_metric``.  The feature field
comes from frozen VGGT, while depth/pose/intrinsics come from the adapted
student.  Gradients therefore pressure the student geometry to explain stable
cross-view teacher features instead of letting the adapter reduce the loss by
moving the feature representation itself.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .feature_metric import (
    _edge_pairs_feat,
    _pool_depth_to_features,
    _scale_intrinsics_to_features,
    _warp_features,
)


def compute_teacher_feature_metric_loss(
    rgb_n3hw: torch.Tensor,
    teacher_prediction: dict[str, torch.Tensor],
    student_prediction: dict[str, torch.Tensor],
    *,
    edge_offsets: tuple[int, ...] = (1,),
    bidirectional: bool = False,
    huber_delta: float = 0.25,
    normalize_features: bool = True,
    use_confidence_weight: bool = True,
    confidence_power: float = 1.0,
    residual_quantile: float = 0.8,
    min_depth: float = 1.0e-4,
    feature_key: str = "features_s2chw",
) -> dict[str, torch.Tensor | int]:
    """Compare frozen teacher features after warping with student geometry.

    Args:
        rgb_n3hw: Input frames [N, 3, H, W].
        teacher_prediction: Frozen VGGT output. Must include
            ``features_s2chw`` and may include ``depth_conf_nhw``.
        student_prediction: Adapted VGGT output with depth, pose, intrinsics.
        edge_offsets: Frame-gap sizes for view pairs.
        bidirectional: Evaluate both pair directions when true.
        huber_delta: Huber delta in normalized feature-distance space.
        normalize_features: L2-normalize teacher features channel-wise before
            comparing them.
        use_confidence_weight: Weight target pixels by frozen depth confidence.
        confidence_power: Exponent for confidence weighting.
        residual_quantile: Keep only the lowest residual fraction among valid
            pixels.  Set to 1.0 to disable trimming.
        min_depth: Minimum valid student depth.
    """
    features = teacher_prediction.get(str(feature_key))
    if features is None:
        raise ValueError(
            f"teacher_feature_metric requires {feature_key!r} in teacher_prediction. "
            "Register it with needs_features=True and use a wrapper that returns that feature."
        )

    features = features.detach().float()
    if normalize_features:
        features = F.normalize(features, dim=1)

    n_frames = rgb_n3hw.shape[0]
    _, _, image_h, image_w = rgb_n3hw.shape
    _, _, h_feat, w_feat = features.shape

    depth = student_prediction["depth_nhw"]
    intr = student_prediction["intrinsics_n33"]
    c2w = student_prediction["c2w_n44"]
    w2c = student_prediction["w2c_n44"]

    depth_feat = _pool_depth_to_features(depth.clamp_min(float(min_depth)), h_feat, w_feat)
    K_feat = _scale_intrinsics_to_features(intr, image_h, image_w, h_feat, w_feat)

    conf_feat = None
    if use_confidence_weight and teacher_prediction.get("depth_conf_nhw") is not None:
        conf_feat = _pool_depth_to_features(
            teacher_prediction["depth_conf_nhw"].detach().float().clamp(0.0, 1.0),
            h_feat,
            w_feat,
        ).pow(float(confidence_power))

    src_idx, ref_idx = _edge_pairs_feat(
        n_frames, edge_offsets, bidirectional, rgb_n3hw.device
    )
    if src_idx.numel() == 0:
        zero = rgb_n3hw.new_zeros(())
        return {
            "loss": zero,
            "feature_error": zero,
            "valid_ratio": zero,
            "kept_ratio": zero,
            "mean_conf": zero,
            "num_edges": 0,
        }

    per_edge_losses = []
    valid_ratios = []
    kept_ratios = []
    mean_confs = []
    trim_q = min(max(float(residual_quantile), 0.0), 1.0)

    for k in range(src_idx.numel()):
        src = int(src_idx[k])
        ref = int(ref_idx[k])

        warped, valid = _warp_features(
            features[src : src + 1],
            depth_feat[ref : ref + 1],
            K_feat[ref],
            c2w[ref],
            K_feat[src],
            w2c[src],
        )
        valid = valid & (depth_feat[ref : ref + 1].unsqueeze(1) > float(min_depth))

        ref_features = features[ref : ref + 1]
        dist = (warped - ref_features).norm(dim=1, keepdim=True)
        abs_dist = dist.abs()
        robust = torch.where(
            abs_dist <= float(huber_delta),
            0.5 * dist.pow(2),
            float(huber_delta) * (abs_dist - 0.5 * float(huber_delta)),
        )

        weight = valid.float()
        if conf_feat is not None:
            conf_w = conf_feat[ref : ref + 1].unsqueeze(1).to(
                device=weight.device,
                dtype=weight.dtype,
            )
            weight = weight * conf_w
            mean_confs.append(conf_w[valid].mean() if valid.any() else rgb_n3hw.new_zeros(()))
        else:
            mean_confs.append(rgb_n3hw.new_ones(()))

        if trim_q < 1.0 and valid.any():
            threshold = torch.quantile(robust.detach()[valid].float(), trim_q).to(
                device=robust.device,
                dtype=robust.dtype,
            )
            keep = robust.detach() <= threshold
            weight = weight * keep.float()
            kept_ratios.append((keep & valid).float().sum() / valid.float().sum().clamp_min(1.0))
        else:
            kept_ratios.append(valid.float().mean())

        denom = weight.sum().clamp_min(1.0)
        per_edge_losses.append((robust * weight).sum() / denom)
        valid_ratios.append(valid.float().mean())

    feature_error = torch.stack(per_edge_losses).mean()
    return {
        "loss": feature_error,
        "feature_error": feature_error,
        "valid_ratio": torch.stack(valid_ratios).mean(),
        "kept_ratio": torch.stack(kept_ratios).mean(),
        "mean_conf": torch.stack(mean_confs).mean(),
        "num_edges": int(src_idx.numel()),
    }
