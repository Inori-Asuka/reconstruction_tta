"""Optical flow supervision loss.

If pre-computed optical flow is available, this loss compares the flow field
induced by the predicted depth and camera pose against the reference flow.
This provides dense pixel-level correspondence supervision that jointly
constrains depth and pose.

Formulation:
    For a source pixel p_i, the predicted flow to frame j is:
        flow_pred(p_i) = π(K_j · T_j⁻¹ · T_i · D_i(p_i) · K_i⁻¹ · p̃_i) - p_i

    L = Σ ρ(flow_pred(p_i) - flow_gt(p_i))

where ρ is the Huber robust loss and flow_gt is pre-computed optical flow.

Requires ``flows`` in SequenceSample: list of [N-1, H, W, 2] flow arrays or
a single [N, N, H, W, 2] dense flow tensor for all pairs.

Reference:
    Ranjan et al., "Competitive Collaboration: Joint Unsupervised Learning of
    Depth, Camera Motion, Optical Flow and Motion Segmentation", CVPR 2019.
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


def _huber(residual: torch.Tensor, delta: float = 1.0) -> torch.Tensor:
    abs_r = residual.abs()
    quadratic = 0.5 * residual.pow(2)
    linear = delta * (abs_r - 0.5 * delta)
    return torch.where(abs_r <= delta, quadratic, linear)


def compute_flow_supervision_loss(
    rgb_n3hw: torch.Tensor,
    prediction: dict[str, torch.Tensor],
    *,
    edge_offsets: tuple[int, ...] = (1,),
    bidirectional: bool = False,
    sample_stride: int = 4,
    huber_delta: float = 1.0,
    min_depth: float = 1.0e-4,
) -> dict[str, torch.Tensor | int]:
    """Supervise predicted depth + pose via pre-computed optical flow.

    Args:
        rgb_n3hw: Input frames [N, 3, H, W].
        prediction: Dict with ``depth_nhw``, ``intrinsics_n33``, ``c2w_n44``,
                    ``w2c_n44``, and optionally ``flow_nhw2`` [N-1, H, W, 2]
                    for consecutive frames.
        edge_offsets: Frame-gap sizes for flow pairs.
        bidirectional: If True, evaluate both directions.
        sample_stride: Pixel stride for subsampling.
        huber_delta: Huber loss delta (pixels).
        min_depth: Minimum depth threshold.

    Returns:
        Dict with ``loss``, ``flow_error``, ``valid_ratio``, ``num_edges``.
    """
    n_frames, _, height, width = rgb_n3hw.shape

    # Check for pre-computed flow
    flow_gt = prediction.get("flow_nhw2")
    if flow_gt is None:
        zero = rgb_n3hw.new_zeros(())
        return {"loss": zero, "flow_error": zero, "valid_ratio": zero, "num_edges": 0}

    src_idx, ref_idx = _edge_pairs(n_frames, edge_offsets, bidirectional, rgb_n3hw.device)
    if src_idx.numel() == 0:
        zero = rgb_n3hw.new_zeros(())
        return {"loss": zero, "flow_error": zero, "valid_ratio": zero, "num_edges": 0}

    depth = prediction["depth_nhw"]
    intr = prediction["intrinsics_n33"]
    c2w = prediction["c2w_n44"]
    w2c = prediction["w2c_n44"]

    # Subsample pixel grid
    ys = torch.arange(0, height, sample_stride, device=rgb_n3hw.device, dtype=torch.float32)
    xs = torch.arange(0, width, sample_stride, device=rgb_n3hw.device, dtype=torch.float32)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    grid_homo = torch.stack([gx.flatten(), gy.flatten(), torch.ones_like(gy.flatten())], dim=0)
    num_samples = grid_homo.shape[1]

    errors = []
    valid_counts = []

    for k in range(src_idx.numel()):
        s = int(src_idx[k])
        r = int(ref_idx[k])

        # Skip if flow not available for this pair
        # flow_gt is indexed as flow[s, r] for non-consecutive, or flow[s] for s+1==r
        if flow_gt.dim() == 4 and r == s + 1:
            gt_flow = flow_gt[s]  # [H, W, 2], flow from s to s+1
        elif flow_gt.dim() == 5:
            gt_flow = flow_gt[s, r]  # [H, W, 2]
        else:
            continue

        # Backproject source pixels to 3D
        K_inv = torch.linalg.inv(intr[s])
        depth_flat = depth[s, gy.long(), gx.long()].flatten()
        cam_3d = (K_inv @ grid_homo) * depth_flat.unsqueeze(0)

        valid_2d = depth[s, gy.long(), gx.long()] > min_depth
        valid = valid_2d.flatten()
        if not valid.any():
            continue

        cam_3d = cam_3d[:, valid]
        indices_y = gy.flatten()[valid]
        indices_x = gx.flatten()[valid]

        # Transform to ref camera frame
        cam_h = torch.cat([cam_3d, torch.ones_like(cam_3d[:1])], dim=0)
        ref_cam = (w2c[r] @ c2w[s] @ cam_h)[:3]

        # Project to ref frame
        proj = intr[r] @ ref_cam
        u = proj[0] / (proj[2] + EPS)
        v = proj[1] / (proj[2] + EPS)

        # Predicted flow: projected location minus source pixel location
        flow_pred_u = u - indices_x.float()
        flow_pred_v = v - indices_y.float()

        in_bounds = (
            (ref_cam[2] > min_depth)
            & (u >= 0) & (u < width - 1)
            & (v >= 0) & (v < height - 1)
        )
        if not in_bounds.any():
            continue

        flow_pred_u = flow_pred_u[in_bounds]
        flow_pred_v = flow_pred_v[in_bounds]
        indices_y_v = indices_y[in_bounds]
        indices_x_v = indices_x[in_bounds]

        # Sample GT flow at source pixel locations
        gt_flow_sampled_u = gt_flow[indices_y_v.long(), indices_x_v.long(), 0]
        gt_flow_sampled_v = gt_flow[indices_y_v.long(), indices_x_v.long(), 1]

        valid_gt = torch.isfinite(gt_flow_sampled_u) & torch.isfinite(gt_flow_sampled_v)
        if not valid_gt.any():
            continue

        flow_pred = torch.stack([
            flow_pred_u[valid_gt], flow_pred_v[valid_gt]
        ], dim=-1)
        flow_gt_valid = torch.stack([
            gt_flow_sampled_u[valid_gt], gt_flow_sampled_v[valid_gt]
        ], dim=-1)

        flow_diff = (flow_pred - flow_gt_valid).norm(dim=-1)
        errors.append(_huber(flow_diff, delta=huber_delta).sum())
        valid_counts.append(valid_gt.sum().float())

    if not errors:
        zero = rgb_n3hw.new_zeros(())
        return {"loss": zero, "flow_error": zero, "valid_ratio": zero, "num_edges": 0}

    flow_error = torch.stack(errors).sum() / torch.stack(valid_counts).sum().clamp_min(1.0)
    valid_ratio = torch.stack(valid_counts).sum() / max(1, len(errors) * num_samples)
    return {
        "loss": flow_error,
        "flow_error": flow_error,
        "valid_ratio": valid_ratio,
        "num_edges": int(src_idx.numel()),
    }
