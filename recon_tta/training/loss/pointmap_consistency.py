"""Pointmap cross-view 3D consistency loss.

Uses VGGT's predicted pointmap (world-coordinate 3D points per pixel) to
enforce multi-view consistency: the pointmap from frame i, when transformed
to frame j's coordinate system, should agree with frame j's pointmap at
the corresponding projected pixel locations.

Formulation (see vggt_tta_self_supervised_losses.md §8):
    L = Σ_{i,j,p} w_ij(p) · ρ( T_j^{-1}·T_i·X_i(p) − X_j(p̂_j) )

where p̂_j = π(K_j·T_j^{-1}·T_i·X_i(p)) is the projected pixel location of
the 3D point from frame i into frame j.

Key advantage: uses VGGT's own structured output (pointmap), no external model.
Key risk: can be self-consistent but wrong if depth and pose co-drift.

Reference:
    VGGT TTA self-supervised losses, §8 Pointmap Cross-view 3D Consistency.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .geometry import EPS


def _sample_grid(height: int, width: int, stride: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a strided grid of pixel coordinates for efficiency."""
    ys = torch.arange(0, height, stride, device=device, dtype=torch.float32)
    xs = torch.arange(0, width, stride, device=device, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    return grid_y.flatten(), grid_x.flatten()


def compute_pointmap_consistency_loss(
    rgb_n3hw: torch.Tensor,
    prediction: dict[str, torch.Tensor],
    *,
    edge_offsets: tuple[int, ...] = (1,),
    bidirectional: bool = False,
    sample_stride: int = 4,
    huber_delta: float = 0.1,
    min_depth: float = 1.0e-4,
) -> dict[str, torch.Tensor | int]:
    """Cross-view 3D pointmap consistency loss.

    Args:
        rgb_n3hw: Input frames [N, 3, H, W] (device/dtype context).
        prediction: Dict with ``depth_nhw``, ``intrinsics_n33``, ``c2w_n44``,
                    ``w2c_n44``, and optionally ``world_points`` [N,H,W,3]
                    (computed from depth if not present).
        edge_offsets: Frame-gap sizes for constructing frame pairs.
        bidirectional: If True, evaluate in both directions.
        sample_stride: Pixel stride for subsampling (4 = every 4th pixel).
        huber_delta: Huber loss delta (meters in 3D).
        min_depth: Minimum depth threshold.

    Returns:
        Dict with ``loss``, ``pointmap_error``, ``valid_ratio``, ``num_pairs``.
    """
    n_frames = rgb_n3hw.shape[0]
    height, width = rgb_n3hw.shape[2:4]

    # Build frame pairs
    pairs = []
    for offset in edge_offsets:
        for j in range(offset, n_frames):
            pairs.append((j - offset, j))
            if bidirectional:
                pairs.append((j, j - offset))

    if not pairs:
        zero = rgb_n3hw.new_zeros(())
        return {"loss": zero, "pointmap_error": zero, "valid_ratio": zero, "num_pairs": 0}

    # Get or compute world pointmaps
    if "world_points" in prediction and prediction["world_points"] is not None:
        world_points = prediction["world_points"]  # [N, H, W, 3]
    else:
        # Compute from depth: X_world = C * K^{-1} * D * p̃
        depth = prediction["depth_nhw"]
        intr = prediction["intrinsics_n33"]
        c2w = prediction["c2w_n44"]
        n, h, w = depth.shape
        gy, gx = torch.meshgrid(
            torch.arange(h, device=depth.device, dtype=torch.float32),
            torch.arange(w, device=depth.device, dtype=torch.float32),
            indexing="ij",
        )
        fx = intr[:, 0, 0].view(n, 1, 1)
        fy = intr[:, 1, 1].view(n, 1, 1)
        cx = intr[:, 0, 2].view(n, 1, 1)
        cy = intr[:, 1, 2].view(n, 1, 1)
        x = (gx - cx) * depth / fx.clamp_min(EPS)
        y = (gy - cy) * depth / fy.clamp_min(EPS)
        cam = torch.stack([x, y, depth, torch.ones_like(depth)], dim=-1)  # [N,H,W,4]
        world_points = torch.einsum("nhwc,ndc->nhwd", cam, c2w)  # [N,H,W,4]
        world_points = world_points[..., :3]  # [N,H,W,3]

    depth = prediction["depth_nhw"]
    intr = prediction["intrinsics_n33"]
    w2c = prediction["w2c_n44"]

    # Subsample pixel grid
    gy_s, gx_s = _sample_grid(height, width, sample_stride, rgb_n3hw.device)
    num_samples = gy_s.numel()

    errors = []
    total_valid = 0

    for src_idx, ref_idx in pairs:
        # Sample pointmaps and depth
        src_pts = world_points[src_idx, gy_s.long(), gx_s.long()]  # [S, 3]
        src_depth = depth[src_idx, gy_s.long(), gx_s.long()]  # [S]

        # Valid source points
        valid_src = (src_depth > min_depth) & torch.isfinite(src_pts).all(dim=-1)
        if not valid_src.any():
            continue

        src_pts = src_pts[valid_src]

        # Transform src world points to ref camera frame
        src_pts_h = torch.cat([src_pts, torch.ones(src_pts.shape[0], 1, device=src_pts.device)], dim=-1)
        ref_cam = src_pts_h @ w2c[ref_idx].T  # [S_valid, 4]
        ref_cam_3d = ref_cam[:, :3]

        # Project to ref pixel coordinates
        proj = ref_cam_3d @ intr[ref_idx].T
        u = proj[:, 0] / (proj[:, 2] + EPS)
        v = proj[:, 1] / (proj[:, 2] + EPS)

        # Check bounds
        in_bounds = (
            (u >= 0) & (u < width - 1) & (v >= 0) & (v < height - 1)
            & (ref_cam_3d[:, 2] > min_depth)
            & torch.isfinite(u) & torch.isfinite(v)
        )
        if not in_bounds.any():
            continue

        u = u[in_bounds]
        v = v[in_bounds]

        # Sample reference pointmap at projected locations
        u_norm = 2.0 * u / max(width - 1, 1) - 1.0
        v_norm = 2.0 * v / max(height - 1, 1) - 1.0
        grid = torch.stack([u_norm, v_norm], dim=-1).view(1, -1, 1, 2)

        ref_pts = F.grid_sample(
            world_points[ref_idx].permute(2, 0, 1).unsqueeze(0),  # [1,3,H,W]
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        ).squeeze(0).squeeze(-1).T  # [S_remaining, 3]

        # 3D consistency error in the shared world coordinate system.
        error = huber_loss_fn(
            (src_pts[in_bounds] - ref_pts).norm(dim=-1),
            delta=huber_delta,
        )
        errors.append(error.sum())
        total_valid += error.numel()

    if not errors or total_valid == 0:
        zero = rgb_n3hw.new_zeros(())
        return {"loss": zero, "pointmap_error": zero, "valid_ratio": zero, "num_pairs": 0}

    pointmap_error = torch.stack(errors).sum() / max(total_valid, 1)
    return {
        "loss": pointmap_error,
        "pointmap_error": pointmap_error,
        "valid_ratio": torch.tensor(total_valid / max(1, len(pairs) * num_samples), device=rgb_n3hw.device),
        "num_pairs": len(pairs),
    }


def huber_loss_fn(residual: torch.Tensor, delta: float = 0.1) -> torch.Tensor:
    """Huber robust loss in 3D metric space."""
    abs_r = residual.abs()
    quadratic = 0.5 * residual.pow(2)
    linear = delta * (abs_r - 0.5 * delta)
    return torch.where(abs_r <= delta, quadratic, linear)
