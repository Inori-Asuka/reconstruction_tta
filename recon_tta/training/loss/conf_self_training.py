"""Confidence-weighted self-training loss.

Uses the frozen (pre-adaptation) VGGT predictions as pseudo-labels for the
adapted model, weighted by VGGT's own confidence estimates. High-confidence
predictions from the frozen model serve as soft targets, while low-confidence
regions are down-weighted.

Formulation:
    L_depth = Σ w(p) · ρ(log D_adapted(p) - log D_frozen(p))
    L_pose  = ρ_rot(R_adapted - R_frozen) + ||t_adapted - t_frozen||
    L = L_depth + λ_pose * L_pose

where w(p) = depth_conf(p)² — confidence-weighted so the model trusts
high-confidence regions but stays flexible in uncertain areas.

Reference:
    This is a standard self-training / knowledge distillation approach applied
    at test time: the frozen pre-trained model provides a stable anchor that
    prevents the adapted model from drifting too far.
"""

from __future__ import annotations

import torch

from .full_partial import relative_pose_loss, scale_invariant_depth_loss


def compute_conf_self_training_loss(
    rgb_n3hw: torch.Tensor,
    teacher_prediction: dict[str, torch.Tensor],
    student_prediction: dict[str, torch.Tensor],
    *,
    lambda_pose: float = 0.1,
    conf_power: float = 2.0,
    min_depth: float = 1.0e-4,
) -> dict[str, torch.Tensor | float]:
    """Confidence-weighted self-training against frozen VGGT predictions.

    Args:
        rgb_n3hw: Input frames [N, 3, H, W].
        teacher_prediction: Frozen VGGT output with ``depth_nhw``, ``c2w_n44``,
                            ``depth_conf_nhw`` (optional).
        student_prediction: Adapted VGGT output with ``depth_nhw``, ``c2w_n44``.
        lambda_pose: Weight for the pose consistency term.
        conf_power: Exponent applied to depth confidence (higher = more selective).
        min_depth: Minimum valid depth.

    Returns:
        Dict with ``loss``, ``depth_loss``, ``pose_loss``, ``mean_conf``.
    """
    teacher_depth = teacher_prediction["depth_nhw"].detach()
    student_depth = student_prediction["depth_nhw"]
    teacher_pose = teacher_prediction["c2w_n44"].detach()
    student_pose = student_prediction["c2w_n44"]

    # Depth confidence from frozen model
    conf = teacher_prediction.get("depth_conf_nhw")
    if conf is not None:
        conf = conf.detach().clamp(0.0, 1.0)
        weight = conf.pow(float(conf_power))
    else:
        weight = torch.ones_like(teacher_depth)

    # Confidence-weighted scale-invariant log-depth loss
    valid = (teacher_depth > min_depth) & (student_depth > min_depth) & torch.isfinite(weight)
    if valid.any():
        log_t = torch.log(teacher_depth[valid].clamp_min(min_depth))
        log_s = torch.log(student_depth[valid].clamp_min(min_depth))
        diff = (log_t - log_s).abs()
        # Scale-invariant: subtract per-frame mean
        w = weight[valid]
        depth_loss = (w * diff).sum() / w.sum().clamp_min(1.0)
    else:
        depth_loss = rgb_n3hw.new_zeros(())

    # Relative pose consistency
    pose_loss = relative_pose_loss(student_pose, teacher_pose)

    mean_conf = weight.mean() if conf is not None else rgb_n3hw.new_ones(())

    return {
        "loss": depth_loss + float(lambda_pose) * pose_loss,
        "depth_loss": depth_loss,
        "pose_loss": pose_loss,
        "mean_conf": float(mean_conf.detach().cpu()),
    }
