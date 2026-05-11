"""Agreement-filtered multi-context consistency for VGGT TTA.

This objective combines the Test3R/Free-Geometry idea of comparing overlapping
view contexts with a conservative self-training filter: only pixels whose frozen
VGGT predictions are stable across two contexts become pseudo-labels for the
adapted model.  It is designed to be a low-drift default when no external
tracks, matches, or optical flow are available.
"""

from __future__ import annotations

import torch

from .full_partial import relative_pose_loss


def _overlap_context_indices(
    n_frames: int,
    overlap_ratio: float,
    subset_ratio: float,
    seed: int,
    step: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample two subsets and return aligned overlap positions."""
    subset_size = max(2, min(n_frames, int(round(n_frames * float(subset_ratio)))))
    n_overlap = max(1, min(subset_size - 1, int(round(subset_size * float(overlap_ratio)))))
    n_unique = subset_size - n_overlap

    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 1543 + int(step))
    order = torch.randperm(n_frames, generator=gen)
    overlap_frames = order[:n_overlap]
    remaining = order[n_overlap:]

    unique_a = remaining[:n_unique]
    unique_b = remaining[n_unique : n_unique * 2]
    if unique_b.numel() < n_unique:
        used = set(int(v) for v in torch.cat([overlap_frames, unique_a]).tolist())
        fallback = torch.tensor([i for i in range(n_frames) if i not in used], dtype=torch.long)
        need = n_unique - unique_b.numel()
        unique_b = torch.cat([unique_b, fallback[:need]])

    idx_a = torch.sort(torch.cat([overlap_frames, unique_a])).values
    idx_b = torch.sort(torch.cat([overlap_frames, unique_b])).values

    pos_a = torch.stack([torch.where(idx_a == frame)[0][0] for frame in overlap_frames])
    pos_b = torch.stack([torch.where(idx_b == frame)[0][0] for frame in overlap_frames])
    return idx_a, idx_b, pos_a, pos_b


def _confidence_weight(conf: torch.Tensor | None, ref: torch.Tensor, power: float) -> torch.Tensor:
    if conf is None:
        return torch.ones_like(ref)
    conf = conf.detach().to(device=ref.device, dtype=ref.dtype).clamp(0.0, 1.0)
    return conf.pow(float(power))


def _center_log_depth(
    depth: torch.Tensor,
    valid: torch.Tensor,
    weight: torch.Tensor,
    min_depth: float,
) -> torch.Tensor:
    log_depth = torch.log(depth.clamp_min(float(min_depth)))
    w = torch.where(valid, weight, torch.zeros_like(weight))
    mean = (log_depth * w).sum(dim=(1, 2), keepdim=True)
    mean = mean / w.sum(dim=(1, 2), keepdim=True).clamp_min(1.0)
    return log_depth - mean


def compute_consensus_consistency_loss(
    wrapper,
    rgb_all: torch.Tensor,
    *,
    overlap_ratio: float = 0.5,
    subset_ratio: float = 0.7,
    lambda_pose: float = 0.05,
    confidence_power: float = 1.0,
    agreement_quantile: float = 0.7,
    min_depth: float = 1.0e-4,
    seed: int = 47,
    step: int = 0,
) -> dict[str, torch.Tensor | int]:
    """Train adapted VGGT on stable frozen predictions from two contexts.

    Two overlapping subsets are forwarded through frozen VGGT.  Their shared
    frames define pseudo-labels only where log-depth agrees across contexts and
    confidence is high.  The adapted model is then optimized on one subset to
    match that consensus, with an optional relative-pose anchor.
    """
    n_frames = int(rgb_all.shape[0])
    if n_frames < 3:
        zero = rgb_all.new_zeros(())
        return {
            "loss": zero,
            "depth": zero,
            "pose": zero,
            "valid_ratio": zero,
            "mean_conf": zero,
            "agreement": zero,
            "num_overlap": 0,
        }

    idx_a, idx_b, overlap_a, overlap_b = _overlap_context_indices(
        n_frames, overlap_ratio, subset_ratio, seed, step
    )
    idx_a_dev = idx_a.to(rgb_all.device)
    idx_b_dev = idx_b.to(rgb_all.device)
    overlap_a_dev = overlap_a.to(rgb_all.device)
    overlap_b_dev = overlap_b.to(rgb_all.device)

    rgb_a = rgb_all.index_select(0, idx_a_dev)
    rgb_b = rgb_all.index_select(0, idx_b_dev)

    with torch.no_grad():
        teacher_a = wrapper.forward_depth_pose(rgb_a, use_adapters=False)
        teacher_b = wrapper.forward_depth_pose(rgb_b, use_adapters=False)

    student_a = wrapper.forward_depth_pose(rgb_a, use_adapters=True)

    depth_ta = teacher_a["depth_nhw"].index_select(0, overlap_a_dev).detach()
    depth_tb = teacher_b["depth_nhw"].index_select(0, overlap_b_dev).detach()
    depth_s = student_a["depth_nhw"].index_select(0, overlap_a_dev)

    conf_a = teacher_a.get("depth_conf_nhw")
    conf_b = teacher_b.get("depth_conf_nhw")
    conf_a = None if conf_a is None else conf_a.index_select(0, overlap_a_dev)
    conf_b = None if conf_b is None else conf_b.index_select(0, overlap_b_dev)

    valid = (
        torch.isfinite(depth_ta)
        & torch.isfinite(depth_tb)
        & torch.isfinite(depth_s)
        & (depth_ta > float(min_depth))
        & (depth_tb > float(min_depth))
        & (depth_s > float(min_depth))
    )
    weight = torch.minimum(
        _confidence_weight(conf_a, depth_ta, confidence_power),
        _confidence_weight(conf_b, depth_tb, confidence_power),
    )

    centered_ta = _center_log_depth(depth_ta, valid, weight, min_depth)
    centered_tb = _center_log_depth(depth_tb, valid, weight, min_depth)
    agreement = (centered_ta - centered_tb).abs().detach()

    stable = valid
    if valid.any() and float(agreement_quantile) < 1.0:
        q = min(max(float(agreement_quantile), 0.0), 1.0)
        threshold = torch.quantile(agreement[valid].float(), q).to(
            device=agreement.device,
            dtype=agreement.dtype,
        )
        stable = stable & (agreement <= threshold)

    stable_weight = torch.where(stable, weight, torch.zeros_like(weight))
    if stable_weight.sum() > 0:
        centered_s = _center_log_depth(depth_s, stable, stable_weight, min_depth)
        target = 0.5 * (centered_ta + centered_tb)
        depth_loss = ((centered_s - target).abs() * stable_weight).sum()
        depth_loss = depth_loss / stable_weight.sum().clamp_min(1.0)
    else:
        depth_loss = rgb_all.new_zeros(())

    if overlap_a.numel() >= 2 and float(lambda_pose) > 0:
        pose_s = student_a["c2w_n44"].index_select(0, overlap_a_dev)
        pose_ta = teacher_a["c2w_n44"].index_select(0, overlap_a_dev).detach()
        pose_tb = teacher_b["c2w_n44"].index_select(0, overlap_b_dev).detach()
        pose_loss = 0.5 * (relative_pose_loss(pose_s, pose_ta) + relative_pose_loss(pose_s, pose_tb))
    else:
        pose_loss = rgb_all.new_zeros(())

    valid_ratio = stable.float().mean() if stable.numel() else rgb_all.new_zeros(())
    mean_conf = stable_weight[stable].mean() if stable.any() else rgb_all.new_zeros(())
    mean_agreement = agreement[valid].mean() if valid.any() else rgb_all.new_zeros(())
    return {
        "loss": depth_loss + float(lambda_pose) * pose_loss,
        "depth": depth_loss,
        "pose": pose_loss,
        "valid_ratio": valid_ratio,
        "mean_conf": mean_conf,
        "agreement": mean_agreement,
        "num_overlap": int(overlap_a.numel()),
    }
