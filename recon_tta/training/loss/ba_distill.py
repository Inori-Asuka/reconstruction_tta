"""Pseudo-BA geometric distillation loss.

The first implementation deliberately avoids a heavy differentiable BA solver.
It uses frozen VGGT geometry as a stop-gradient target, then keeps only sparse
match/track factors that the frozen geometry can explain.  The adapted student
is optimized with robust sparse reprojection plus conservative pose/depth priors.
"""

from __future__ import annotations

from typing import Any

import torch

from .full_partial import relative_pose_loss, scale_invariant_depth_loss
from .track_reprojection import backproject_tracks, huber_loss, project_points


def _zero_like(prediction: dict[str, Any]) -> torch.Tensor:
    for value in prediction.values():
        if torch.is_tensor(value):
            return value.sum() * 0.0
    return torch.tensor(0.0)


def _empty_output(zero: torch.Tensor) -> dict[str, torch.Tensor | int]:
    return {
        "loss": zero,
        "loss_ba_reproj": zero,
        "loss_ba_pose": zero,
        "loss_ba_point": zero,
        "loss_ba_scale": zero,
        "ba_num_factors": 0,
        "ba_inlier_ratio": zero,
        "ba_target_available": zero,
    }


def _sample_bool_mask(mask_hw: torch.Tensor, points_uv: torch.Tensor) -> torch.Tensor:
    height, width = mask_hw.shape
    u = points_uv[:, 0].round().long().clamp(0, width - 1)
    v = points_uv[:, 1].round().long().clamp(0, height - 1)
    return mask_hw[v, u].bool()


def _student_reprojection_residual(
    student: dict[str, torch.Tensor],
    ref_idx: int,
    src_idx: int,
    ref_pts: torch.Tensor,
    src_pts_gt: torch.Tensor,
    *,
    min_depth: float,
    max_reproj_px: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    pts_3d = backproject_tracks(
        ref_pts,
        student["depth_nhw"][ref_idx],
        student["intrinsics_n33"][ref_idx],
    )
    valid = (pts_3d[:, 2] > float(min_depth)) & torch.isfinite(pts_3d).all(dim=-1)
    if not valid.any():
        return ref_pts.new_zeros((0,)), valid
    pred_pts = project_points(
        pts_3d[valid],
        student["c2w_n44"][ref_idx],
        student["intrinsics_n33"][src_idx],
        student["w2c_n44"][src_idx],
    )
    residual = (pred_pts - src_pts_gt[valid]).norm(dim=-1).clamp_max(float(max_reproj_px))
    return residual, valid


def _frozen_residual_keep(
    teacher: dict[str, torch.Tensor],
    ref_idx: int,
    src_idx: int,
    ref_pts: torch.Tensor,
    src_pts_gt: torch.Tensor,
    *,
    min_depth: float,
    max_frozen_reproj_px: float,
) -> torch.Tensor:
    with torch.no_grad():
        residual, valid = _student_reprojection_residual(
            teacher,
            ref_idx,
            src_idx,
            ref_pts,
            src_pts_gt,
            min_depth=min_depth,
            max_reproj_px=max_frozen_reproj_px,
        )
        keep = torch.zeros(ref_pts.shape[0], device=ref_pts.device, dtype=torch.bool)
        if residual.numel() == 0:
            return keep
        valid_idx = torch.nonzero(valid, as_tuple=False).flatten()
        keep[valid_idx] = torch.isfinite(residual) & (residual <= float(max_frozen_reproj_px))
        return keep


def _append_factor_residuals(
    residuals: list[torch.Tensor],
    weights: list[torch.Tensor],
    student: dict[str, torch.Tensor],
    teacher: dict[str, torch.Tensor],
    ref_idx: int,
    src_idx: int,
    ref_pts: torch.Tensor,
    src_pts_gt: torch.Tensor,
    factor_weight: torch.Tensor,
    *,
    static_mask_nhw: torch.Tensor | None,
    min_depth: float,
    max_reproj_px: float,
    use_static_mask: bool,
    use_frozen_residual_filter: bool,
    max_frozen_reproj_px: float,
) -> int:
    if ref_pts.numel() == 0:
        return 0

    keep = torch.isfinite(ref_pts).all(dim=-1) & torch.isfinite(src_pts_gt).all(dim=-1)
    if use_static_mask and static_mask_nhw is not None and keep.any():
        static_ref = _sample_bool_mask(static_mask_nhw[ref_idx], ref_pts)
        static_src = _sample_bool_mask(static_mask_nhw[src_idx], src_pts_gt)
        keep = keep & static_ref & static_src

    if use_frozen_residual_filter and keep.any():
        frozen_keep = _frozen_residual_keep(
            teacher,
            ref_idx,
            src_idx,
            ref_pts,
            src_pts_gt,
            min_depth=min_depth,
            max_frozen_reproj_px=max_frozen_reproj_px,
        )
        keep = keep & frozen_keep

    if not keep.any():
        return 0

    ref_kept = ref_pts[keep]
    src_kept = src_pts_gt[keep]
    w_kept = factor_weight[keep].clamp_min(0.0)
    residual, valid_depth = _student_reprojection_residual(
        student,
        ref_idx,
        src_idx,
        ref_kept,
        src_kept,
        min_depth=min_depth,
        max_reproj_px=max_reproj_px,
    )
    if residual.numel() == 0:
        return 0
    residuals.append(residual)
    weights.append(w_kept[valid_depth])
    return int(residual.numel())


def _collect_match_residuals(
    residuals: list[torch.Tensor],
    weights: list[torch.Tensor],
    rgb_n3hw: torch.Tensor,
    teacher: dict[str, torch.Tensor],
    student: dict[str, torch.Tensor],
    *,
    matches: list[dict[str, Any]] | None,
    frame_indices: torch.Tensor | None,
    static_mask_nhw: torch.Tensor | None,
    min_depth: float,
    max_reproj_px: float,
    use_static_mask: bool,
    use_frozen_residual_filter: bool,
    max_frozen_reproj_px: float,
) -> int:
    if not matches:
        return 0
    if frame_indices is None:
        frame_indices = torch.arange(rgb_n3hw.shape[0], device=rgb_n3hw.device)
    global_to_local = {int(idx): pos for pos, idx in enumerate(frame_indices.tolist())}

    count = 0
    for match in matches:
        i_global = int(match["i"])
        j_global = int(match["j"])
        if i_global not in global_to_local or j_global not in global_to_local:
            continue
        ref_idx = int(global_to_local[i_global])
        src_idx = int(global_to_local[j_global])
        ref_pts = torch.as_tensor(match["pts_i"], device=rgb_n3hw.device, dtype=torch.float32)
        src_pts = torch.as_tensor(match["pts_j"], device=rgb_n3hw.device, dtype=torch.float32)
        conf = match.get("conf")
        if conf is None:
            conf_t = torch.ones(ref_pts.shape[0], device=rgb_n3hw.device)
        else:
            conf_t = torch.as_tensor(conf, device=rgb_n3hw.device, dtype=torch.float32)
        count += _append_factor_residuals(
            residuals,
            weights,
            student,
            teacher,
            ref_idx,
            src_idx,
            ref_pts,
            src_pts,
            conf_t,
            static_mask_nhw=static_mask_nhw,
            min_depth=min_depth,
            max_reproj_px=max_reproj_px,
            use_static_mask=use_static_mask,
            use_frozen_residual_filter=use_frozen_residual_filter,
            max_frozen_reproj_px=max_frozen_reproj_px,
        )
    return count


def _collect_track_residuals(
    residuals: list[torch.Tensor],
    weights: list[torch.Tensor],
    rgb_n3hw: torch.Tensor,
    teacher: dict[str, torch.Tensor],
    student: dict[str, torch.Tensor],
    *,
    tracks_uv: torch.Tensor | None,
    track_visibility: torch.Tensor | None,
    track_confidence: torch.Tensor | None,
    static_mask_nhw: torch.Tensor | None,
    edge_offsets: tuple[int, ...],
    bidirectional: bool,
    min_depth: float,
    max_reproj_px: float,
    use_static_mask: bool,
    use_frozen_residual_filter: bool,
    max_frozen_reproj_px: float,
) -> int:
    if tracks_uv is None:
        return 0
    n_frames = int(rgb_n3hw.shape[0])
    count = 0
    for offset in edge_offsets:
        gap = max(1, int(offset))
        for ref_idx in range(gap, n_frames):
            src_idx = ref_idx - gap
            pairs = ((ref_idx, src_idx), (src_idx, ref_idx)) if bidirectional else ((ref_idx, src_idx),)
            for ref, src in pairs:
                ref_pts_all = tracks_uv[:, ref]
                src_pts_all = tracks_uv[:, src]
                if track_visibility is not None:
                    visible = track_visibility[:, ref] & track_visibility[:, src]
                else:
                    visible = ~torch.isnan(ref_pts_all).any(dim=-1) & ~torch.isnan(src_pts_all).any(dim=-1)
                if not visible.any():
                    continue
                conf = (
                    track_confidence[:, ref]
                    if track_confidence is not None
                    else torch.ones(visible.shape[0], device=rgb_n3hw.device)
                )
                count += _append_factor_residuals(
                    residuals,
                    weights,
                    student,
                    teacher,
                    ref,
                    src,
                    ref_pts_all[visible],
                    src_pts_all[visible],
                    conf[visible],
                    static_mask_nhw=static_mask_nhw,
                    min_depth=min_depth,
                    max_reproj_px=max_reproj_px,
                    use_static_mask=use_static_mask,
                    use_frozen_residual_filter=use_frozen_residual_filter,
                    max_frozen_reproj_px=max_frozen_reproj_px,
                )
    return count


def compute_ba_distill_loss(
    rgb_n3hw: torch.Tensor,
    teacher_prediction: dict[str, torch.Tensor],
    student_prediction: dict[str, torch.Tensor],
    *,
    matches: list[dict[str, Any]] | None = None,
    frame_indices: torch.Tensor | None = None,
    tracks_uv: torch.Tensor | None = None,
    track_visibility: torch.Tensor | None = None,
    track_confidence: torch.Tensor | None = None,
    static_mask_nhw: torch.Tensor | None = None,
    edge_offsets: tuple[int, ...] = (1, 2),
    bidirectional: bool = False,
    lambda_reproj: float = 1.0,
    lambda_pose: float = 0.05,
    lambda_point: float = 0.1,
    lambda_scale: float = 0.01,
    huber_delta: float = 3.0,
    residual_trim_quantile: float = 0.7,
    min_factors: int = 100,
    min_depth: float = 1.0e-4,
    max_reproj_px: float = 5.0,
    use_tracks: bool = True,
    use_matches: bool = True,
    use_static_mask: bool = True,
    use_frozen_residual_filter: bool = True,
    max_frozen_reproj_px: float = 5.0,
    detach_target: bool = True,
    sim3_align: bool = True,
) -> dict[str, torch.Tensor | int]:
    """Compute pseudo-BA distillation loss for one optimization window."""
    del sim3_align  # First version uses scale-invariant depth instead of full Sim3.
    zero = _zero_like(student_prediction)
    teacher = {
        key: value.detach() if detach_target and torch.is_tensor(value) else value
        for key, value in teacher_prediction.items()
    }

    residuals: list[torch.Tensor] = []
    weights: list[torch.Tensor] = []
    factor_count = 0
    if use_matches:
        factor_count += _collect_match_residuals(
            residuals,
            weights,
            rgb_n3hw,
            teacher,
            student_prediction,
            matches=matches,
            frame_indices=frame_indices,
            static_mask_nhw=static_mask_nhw,
            min_depth=min_depth,
            max_reproj_px=max_reproj_px,
            use_static_mask=bool(use_static_mask),
            use_frozen_residual_filter=bool(use_frozen_residual_filter),
            max_frozen_reproj_px=max_frozen_reproj_px,
        )
    if use_tracks:
        factor_count += _collect_track_residuals(
            residuals,
            weights,
            rgb_n3hw,
            teacher,
            student_prediction,
            tracks_uv=tracks_uv,
            track_visibility=track_visibility,
            track_confidence=track_confidence,
            static_mask_nhw=static_mask_nhw,
            edge_offsets=tuple(edge_offsets),
            bidirectional=bool(bidirectional),
            min_depth=min_depth,
            max_reproj_px=max_reproj_px,
            use_static_mask=bool(use_static_mask),
            use_frozen_residual_filter=bool(use_frozen_residual_filter),
            max_frozen_reproj_px=max_frozen_reproj_px,
        )

    if not residuals or factor_count < int(min_factors):
        return _empty_output(zero)

    residual = torch.cat(residuals, dim=0)
    weight = torch.cat(weights, dim=0).to(device=residual.device, dtype=residual.dtype)
    finite = torch.isfinite(residual) & torch.isfinite(weight) & (weight > 0)
    if not finite.any():
        return _empty_output(zero)
    residual = residual[finite]
    weight = weight[finite]

    trim_q = min(max(float(residual_trim_quantile), 0.0), 1.0)
    if trim_q < 1.0 and residual.numel() > 8:
        threshold = torch.quantile(residual.detach().float(), trim_q).to(
            device=residual.device,
            dtype=residual.dtype,
        )
        keep = residual.detach() <= threshold
        if keep.any():
            residual = residual[keep]
            weight = weight[keep]
    inlier_ratio = residual.new_tensor(float(residual.numel()) / max(1, int(factor_count)))

    reproj = (weight * huber_loss(residual, delta=float(huber_delta))).sum() / weight.sum().clamp_min(1.0)
    pose = relative_pose_loss(student_prediction["c2w_n44"], teacher["c2w_n44"])
    point = scale_invariant_depth_loss(student_prediction["depth_nhw"], teacher["depth_nhw"])

    student_depth_med = student_prediction["depth_nhw"].clamp_min(float(min_depth)).median()
    teacher_depth_med = teacher["depth_nhw"].detach().clamp_min(float(min_depth)).median()
    scale = (torch.log(student_depth_med.clamp_min(float(min_depth))) - torch.log(teacher_depth_med.clamp_min(float(min_depth)))).abs()

    total = (
        float(lambda_reproj) * reproj
        + float(lambda_pose) * pose
        + float(lambda_point) * point
        + float(lambda_scale) * scale
    )
    return {
        "loss": total,
        "loss_ba_reproj": reproj.detach(),
        "loss_ba_pose": pose.detach(),
        "loss_ba_point": point.detach(),
        "loss_ba_scale": scale.detach(),
        "ba_num_factors": int(factor_count),
        "ba_inlier_ratio": inlier_ratio.detach(),
        "ba_target_available": residual.new_tensor(1.0),
    }
