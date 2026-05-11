"""Full-window teacher → partial-window student consistency loss.

Based on the "Free Geometry" principle: a model seeing more views (full window,
frozen VGGT as teacher) generally produces more reliable geometry than one
seeing fewer views (random partial subset, PEFT-adapted student).

Formulation:
    L = L_depth(D_student, D_teacher) + λ_pose * L_pose(T_student, T_teacher)

where L_depth is scale-invariant log-depth loss and L_pose compares relative
poses after anchoring to the first common frame.

Reference:
    "Free Geometry: Refining 3D Reconstruction from Longer Versions of Itself"
    See also: vggt_tta_self_supervised_losses.md §7
"""

from __future__ import annotations

import torch


def scale_invariant_depth_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Scale-invariant log-depth L1 loss (Eigen et al., NIPS 2014).

    Subtracts the per-frame mean log-depth from both prediction and target
    before computing L1, making the loss invariant to global scale.
    """
    valid = torch.isfinite(pred) & torch.isfinite(target) & (pred > 0) & (target > 0)
    if not torch.any(valid):
        return pred.new_zeros(())
    pred_log = torch.log(pred[valid].clamp_min(1.0e-6))
    target_log = torch.log(target[valid].clamp_min(1.0e-6))
    return ((pred_log - pred_log.mean()) - (target_log - target_log.mean())).abs().mean()


def relative_pose_loss(pred_c2w: torch.Tensor, target_c2w: torch.Tensor) -> torch.Tensor:
    """Pose consistency after anchoring both trajectories to their first common frame.

    Uses relative poses (w.r.t. the first frame) to avoid penalizing the
    arbitrary global coordinate frame choice.
    """
    pred_rel = torch.linalg.inv(pred_c2w[:1]) @ pred_c2w
    target_rel = torch.linalg.inv(target_c2w[:1]) @ target_c2w
    trans = (pred_rel[:, :3, 3] - target_rel[:, :3, 3]).norm(dim=-1).mean()
    rot = (pred_rel[:, :3, :3] - target_rel[:, :3, :3]).abs().mean()
    return trans + rot


def compute_full_partial_loss(
    student: dict[str, torch.Tensor],
    teacher: dict[str, torch.Tensor],
    partial_indices: torch.Tensor,
    *,
    lambda_pose: float = 0.1,
) -> dict[str, torch.Tensor]:
    """Teacher-student consistency between full-window and partial-window predictions.

    The teacher (frozen VGGT, no PEFT) sees the full frame window.
    The student (PEFT-adapted VGGT) sees a random subset of frames.
    Loss enforces consistency on the overlapping frames.

    Args:
        student: Student predictions with keys ``depth_nhw``, ``c2w_n44``.
        teacher: Teacher predictions with the same keys (full window, detached).
        partial_indices: Integer tensor of frame indices seen by the student,
                         used to select the corresponding teacher frames.
        lambda_pose: Weight for the relative pose consistency term.

    Returns:
        Dict with ``loss``, ``depth``, and ``pose`` scalar tensors.
    """
    teacher_depth = teacher["depth_nhw"].index_select(0, partial_indices).detach()
    teacher_pose = teacher["c2w_n44"].index_select(0, partial_indices).detach()
    depth = scale_invariant_depth_loss(student["depth_nhw"], teacher_depth)
    pose = relative_pose_loss(student["c2w_n44"], teacher_pose)
    return {"loss": depth + float(lambda_pose) * pose, "depth": depth, "pose": pose}

