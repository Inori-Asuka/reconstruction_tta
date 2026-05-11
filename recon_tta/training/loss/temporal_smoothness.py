"""Temporal depth smoothness loss.

Penalizes abrupt frame-to-frame depth changes that are not explained by
image edges. This is the temporal analogue of Monodepth2's edge-aware
spatial smoothness: large RGB changes across frames suppress the smoothness
penalty, preserving depth boundaries at object motion boundaries.

Formulation:
    ΔD_t = |D_t - D_{t+1}|            (depth change across adjacent frames)
    L = Σ_t |∂_x ΔD_t| e^{-|∂_x I_t|} + |∂_y ΔD_t| e^{-|∂_y I_t|}

This encourages depth to change smoothly in time except where the image
content also changes (i.e., at motion boundaries).

Reference:
    Inspired by Monodepth2's edge-aware smoothness (Godard et al., ICCV 2019),
    extended to the temporal dimension.
"""

from __future__ import annotations

import torch

from .geometry import EPS


def compute_temporal_smoothness_loss(
    rgb_n3hw: torch.Tensor,
    prediction: dict[str, torch.Tensor],
    *,
    lambda_temporal: float = 1.0e-2,
    min_depth: float = 1.0e-4,
) -> dict[str, torch.Tensor | int]:
    """Temporal edge-aware depth smoothness for adjacent frames.

    Args:
        rgb_n3hw: Input frames [N, 3, H, W] in [0, 1] or [0, 255].
        prediction: Dict with ``depth_nhw`` [N, H, W].
        lambda_temporal: Weight for the temporal smoothness term.
        min_depth: Minimum depth threshold for valid pixels.

    Returns:
        Dict with ``loss``, ``temporal_smooth``, ``num_edges``.
    """
    n_frames = rgb_n3hw.shape[0]
    if n_frames < 2:
        zero = rgb_n3hw.new_zeros(())
        return {"loss": zero, "temporal_smooth": zero, "num_edges": 0}

    depth = prediction["depth_nhw"]

    # Normalize inverse depth for smoothness computation
    inv_depth = torch.zeros_like(depth)
    valid = depth > min_depth
    inv_depth[valid] = 1.0 / depth[valid]

    # Per-frame mean normalization for scale invariance
    inv_depth = inv_depth / inv_depth.mean(dim=(1, 2), keepdim=True).clamp_min(EPS)
    inv_depth = inv_depth.unsqueeze(1)  # [N, 1, H, W]

    # Temporal depth difference: ΔD between adjacent frames
    # D_t and D_{t+1} at the same spatial location
    inv_cur = inv_depth[:-1]  # [N-1, 1, H, W]
    inv_nxt = inv_depth[1:]   # [N-1, 1, H, W]
    diff = inv_cur - inv_nxt   # [N-1, 1, H, W]

    # Edge weights from the current frame's RGB gradients
    rgb_cur = rgb_n3hw[:-1]  # [N-1, 3, H, W]

    # Spatial gradients of temporal depth difference
    dx = (diff[:, :, :, :-1] - diff[:, :, :, 1:]).abs()
    dy = (diff[:, :, :-1, :] - diff[:, :, 1:, :]).abs()

    # Image edges suppress smoothness penalty
    edge_dx = (rgb_cur[:, :, :, :-1] - rgb_cur[:, :, :, 1:]).abs().mean(1, keepdim=True)
    edge_dy = (rgb_cur[:, :, :-1, :] - rgb_cur[:, :, 1:, :]).abs().mean(1, keepdim=True)

    weight_x = torch.exp(-edge_dx)
    weight_y = torch.exp(-edge_dy)

    temporal_smooth = (dx * weight_x).mean() + (dy * weight_y).mean()

    return {
        "loss": float(lambda_temporal) * temporal_smooth,
        "temporal_smooth": temporal_smooth,
        "num_edges": n_frames - 1,
    }
