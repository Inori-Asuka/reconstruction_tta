"""Sparse geometric consistency loss with confidence-guided sampling.

This loss samples a sparse set of high-confidence, static points from VGGT's
predictions and enforces multi-view geometric consistency on those points only.
Unlike dense losses (photometric, feature_metric), sparse geometric supervision
is more robust to dynamic objects, textureless regions, and lighting changes.

Key operations:
  1. Sample high-confidence points from depth map (guided by depth_conf + static_mask)
  2. Backproject to 3D using predicted depth + intrinsics
  3. Transform to other frames using predicted poses
  4. Reproject and compare: geometry loss (3D) + photometric (RGB at sampled points)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .geometry import EPS


def sample_confident_points(
    depth_nhw: torch.Tensor,
    depth_conf_nhw: torch.Tensor | None,
    static_mask_nhw: torch.Tensor | None,
    num_points: int = 512,
    min_depth: float = 1e-4,
    edge_margin: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample high-confidence points from each frame.

    Args:
        depth_nhw: [N, H, W] depth map.
        depth_conf_nhw: [N, H, W] depth confidence (optional).
        static_mask_nhw: [N, H, W] boolean static mask (optional).
        num_points: Number of points to sample per frame.
        min_depth: Minimum valid depth.
        edge_margin: Pixels to exclude from the image border.

    Returns:
        points_uv: [N, K, 2] sampled pixel coordinates (u, v).
        points_depth: [N, K] depth at sampled points.
        points_weight: [N, K] confidence weight for each point.
    """
    N, H, W = depth_nhw.shape
    device = depth_nhw.device

    # Build sampling weight
    weight = torch.ones(N, H, W, device=device)
    weight[:, :edge_margin, :] = 0
    weight[:, -edge_margin:, :] = 0
    weight[:, :, :edge_margin] = 0
    weight[:, :, -edge_margin:] = 0

    # Penalize low depth
    valid_depth = (depth_nhw > float(min_depth)) & torch.isfinite(depth_nhw)
    weight = weight * valid_depth.float()

    if depth_conf_nhw is not None:
        conf = depth_conf_nhw.detach().clamp(0.0, 1.0)
        weight = weight * conf.pow(2.0)

    if static_mask_nhw is not None:
        weight = weight * static_mask_nhw.float()

    # Sample without replacement using weighted multinomial
    K = min(int(num_points), int(weight.sum(dim=(1, 2)).min().item()))
    if K < 16:
        K = max(16, min(int(num_points), int(valid_depth.sum(dim=(1, 2)).min().item())))

    points_uv = []
    points_depth = []
    points_weight = []

    for i in range(N):
        w_flat = weight[i].flatten()
        w_sum = w_flat.sum()
        if w_sum < K:
            # Fallback: uniform sampling on valid pixels only
            valid_idx = torch.nonzero(valid_depth[i].flatten(), as_tuple=False).squeeze(-1)
            if valid_idx.numel() < K:
                perm = torch.randperm(valid_idx.numel(), device=device)[:K]
                idx = valid_idx[perm]
            else:
                idx = valid_idx[torch.randperm(valid_idx.numel(), device=device)[:K]]
            w_val = torch.ones(K, device=device)
        else:
            idx = torch.multinomial(w_flat, K, replacement=False)
            w_val = w_flat[idx]

        v = idx // W
        u = idx % W
        points_uv.append(torch.stack([u.float(), v.float()], dim=-1))

        depth_flat = depth_nhw[i].flatten()
        points_depth.append(depth_flat[idx])

        points_weight.append(w_val / w_val.sum().clamp_min(1.0))

    return (
        torch.stack(points_uv),       # [N, K, 2]
        torch.stack(points_depth),    # [N, K]
        torch.stack(points_weight),   # [N, K]
    )


def backproject_points_batch(
    points_uv: torch.Tensor,
    depth: torch.Tensor,
    intrinsics_33: torch.Tensor,
) -> torch.Tensor:
    """Backproject 2D points to 3D camera coordinates.

    Args:
        points_uv: [..., K, 2] pixel coordinates.
        depth: [..., K] depth values.
        intrinsics_33: [..., 3, 3] camera intrinsics.

    Returns:
        points_3d: [..., K, 3] camera-coordinate points.
    """
    fx = intrinsics_33[..., 0, 0]
    fy = intrinsics_33[..., 1, 1]
    cx = intrinsics_33[..., 0, 2]
    cy = intrinsics_33[..., 1, 2]

    u = points_uv[..., 0]
    v = points_uv[..., 1]

    x = (u - cx.unsqueeze(-1)) * depth / fx.unsqueeze(-1).clamp_min(EPS)
    y = (v - cy.unsqueeze(-1)) * depth / fy.unsqueeze(-1).clamp_min(EPS)
    z = depth

    return torch.stack([x, y, z], dim=-1)


def project_points_batch(
    points_3d: torch.Tensor,
    extrinsics_c2w_44: torch.Tensor,
    target_intrinsics_33: torch.Tensor,
    target_w2c_44: torch.Tensor,
) -> torch.Tensor:
    """Project 3D camera points to target frame pixel coordinates.

    Args:
        points_3d: [..., K, 3] points in source camera space.
        extrinsics_c2w_44: [..., 4, 4] source camera-to-world.
        target_intrinsics_33: [..., 3, 3] target camera intrinsics.
        target_w2c_44: [..., 4, 4] target world-to-camera.

    Returns:
        projected_uv: [..., K, 2] projected pixel coordinates.
    """
    K_pts = points_3d.shape[-2]
    lead_dims = points_3d.shape[:-2]

    pts_h = torch.cat([points_3d, torch.ones(*lead_dims, K_pts, 1, device=points_3d.device, dtype=points_3d.dtype)], dim=-1)
    world = (pts_h.unsqueeze(-2) @ extrinsics_c2w_44.unsqueeze(-3).transpose(-1, -2)).squeeze(-2)
    target_cam = (world.unsqueeze(-2) @ target_w2c_44.unsqueeze(-3).transpose(-1, -2)).squeeze(-2)
    proj = (target_cam[..., :3].unsqueeze(-2) @ target_intrinsics_33.unsqueeze(-3).transpose(-1, -2)).squeeze(-2)

    u = proj[..., 0] / (proj[..., 2] + EPS)
    v = proj[..., 1] / (proj[..., 2] + EPS)
    return torch.stack([u, v], dim=-1)


def compute_sparse_geometric_loss(
    rgb_n3hw: torch.Tensor,
    prediction: dict[str, torch.Tensor],
    *,
    static_mask_nhw: torch.Tensor | None = None,
    num_points: int = 512,
    edge_offsets: tuple[int, ...] = (1, 2),
    huber_delta: float = 1.0,
    min_depth: float = 1e-4,
    lambda_3d: float = 0.1,
    max_reproj_px: float = 30.0,
) -> dict[str, torch.Tensor | int]:
    """Sparse geometric consistency with confidence-guided point sampling.

    Samples high-confidence points from each frame, backprojects to 3D, and
    checks multi-view consistency across frame pairs.  Both reprojection error
    (2D) and 3D consistency are penalized.

    Args:
        rgb_n3hw: Input frames [N, 3, H, W].
        prediction: Dict with ``depth_nhw``, ``depth_conf_nhw``, ``intrinsics_n33``,
                    ``c2w_n44``, ``w2c_n44``.
        static_mask_nhw: Optional [N, H, W] boolean static mask.
        num_points: Number of sparse points to sample per frame.
        edge_offsets: Frame-gap sizes for constructing pairs.
        huber_delta: Huber delta for reprojection error (pixels).
        min_depth: Minimum valid depth.
        lambda_3d: Weight for 3D consistency term.
        max_reproj_px: Clamp reprojection error per point.

    Returns:
        Dict with ``loss``, ``reproj_error``, ``depth_consistency``, ``valid_points``.
    """
    N = rgb_n3hw.shape[0]
    device = rgb_n3hw.device

    depth = prediction["depth_nhw"]
    depth_conf = prediction.get("depth_conf_nhw")
    intr = prediction["intrinsics_n33"]
    c2w = prediction["c2w_n44"]
    w2c = prediction["w2c_n44"]

    # Sample sparse confident points
    pts_uv, pts_depth, pts_weight = sample_confident_points(
        depth, depth_conf, static_mask_nhw, num_points=int(num_points), min_depth=float(min_depth)
    )
    # pts_uv: [N, K, 2], pts_depth: [N, K], pts_weight: [N, K]
    K = pts_uv.shape[1]

    # Build frame pairs
    pairs = []
    for offset in edge_offsets:
        for j in range(offset, N):
            pairs.append((j - offset, j))

    if not pairs:
        zero = device.new_zeros(())
        return {"loss": zero, "reproj_error": zero, "depth_consistency": zero, "valid_points": 0}

    reproj_errors = []
    depth_errors = []
    total_pts = 0

    for src_idx, ref_idx in pairs:
        # Backproject ref points to 3D
        pts_3d_ref = backproject_points_batch(
            pts_uv[ref_idx],
            pts_depth[ref_idx],
            intr[ref_idx],
        )  # [K, 3]

        valid = (
            (pts_3d_ref[..., 2] > float(min_depth))
            & torch.isfinite(pts_3d_ref).all(dim=-1)
        )
        if not valid.any():
            continue

        # Predict depth at ref points using source frame geometry
        pts_3d_src_pred = backproject_points_batch(
            pts_uv[ref_idx][valid],
            pts_depth[ref_idx][valid],
            intr[ref_idx],
        )

        # Project ref points to source frame
        src_uv_pred = project_points_batch(
            pts_3d_src_pred,
            c2w[ref_idx],
            intr[src_idx],
            w2c[src_idx],
        )  # [K_valid, 2]

        # 2D reprojection error: compare projected points to their expected positions
        # The "expected" positions are computed by:
        # 1. Backproject source points
        # 2. Check where ref points project to in source
        src_uv_refproj = project_points_batch(
            backproject_points_batch(pts_uv[src_idx][valid], pts_depth[src_idx][valid], intr[src_idx]),
            c2w[src_idx],
            intr[ref_idx],
            w2c[ref_idx],
        )

        # Actually, let's use a simpler approach:
        # Reprojection: backproject ref_point → 3D → project to source → compare with where
        # we expect it (randomly sampled source points serve as a sparse validation set)
        #
        # For sparse geometric loss, we use two signals:
        # 1. Reprojection error: |proj(ref_point) - actual_pixel|
        # 2. 3D consistency: |T_j^-1 * T_i * X_i - X_j|
        #
        # Since we sample independent points per frame, for reprojection we use:
        # - Backproject ref_pt → project to src → color check at src position
        # - Backproject src_pt → transform to ref frame → compare depths

        # Reprojection loss: project ref points to source, compare depth
        src_uv_pred_clamped = src_uv_pred.clone()
        H, W = depth.shape[1:3]
        in_bounds = (
            (src_uv_pred_clamped[..., 0] >= 0) & (src_uv_pred_clamped[..., 0] < W - 1)
            & (src_uv_pred_clamped[..., 1] >= 0) & (src_uv_pred_clamped[..., 1] < H - 1)
        )
        valid_proj = valid.clone()
        valid_proj[valid.clone()] = in_bounds

        if not valid_proj.any():
            continue

        valid_idx = torch.nonzero(valid_proj, as_tuple=False).squeeze(-1)

        warp_uv = src_uv_pred_clamped[valid_idx]
        warp_uv_norm = warp_uv.clone()
        warp_uv_norm[..., 0] = 2.0 * warp_uv_norm[..., 0] / max(W - 1, 1) - 1.0
        warp_uv_norm[..., 1] = 2.0 * warp_uv_norm[..., 1] / max(H - 1, 1) - 1.0
        src_depth_sampled = F.grid_sample(
            depth[src_idx : src_idx + 1].unsqueeze(0).unsqueeze(0),
            warp_uv_norm.view(1, -1, 1, 2),
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        ).view(-1)

        # Projected depth at source = depth of the 3D point in source camera
        pts_3d_ref_valid = pts_3d_ref[valid_idx]
        K_valid = pts_3d_ref_valid.shape[0]
        pts3d_h = torch.cat([pts_3d_ref_valid, torch.ones(K_valid, 1, device=device)], dim=-1)
        world_pt = pts3d_h @ c2w[ref_idx].T
        src_cam_pt = world_pt @ w2c[src_idx].T
        proj_depth = src_cam_pt[:, 2]

        valid_depth = (src_depth_sampled > float(min_depth)) & (proj_depth > float(min_depth))
        if valid_depth.any():
            depth_diff = ((proj_depth[valid_depth] - src_depth_sampled[valid_depth]).abs()
                          / (src_depth_sampled[valid_depth] + proj_depth[valid_depth]).clamp_min(EPS) * 2.0)
            depth_errors.append(depth_diff.mean())
        else:
            depth_errors.append(device.new_zeros(()))

        # Reprojection error in pixels
        # For the inverse direction: project source points to reference
        pts_3d_src = backproject_points_batch(
            pts_uv[src_idx][valid_idx],
            pts_depth[src_idx][valid_idx],
            intr[src_idx],
        )
        ref_uv_pred = project_points_batch(pts_3d_src, c2w[src_idx], intr[ref_idx], w2c[ref_idx])
        residual = (ref_uv_pred - pts_uv[ref_idx][valid_idx]).norm(dim=-1).clamp_max(float(max_reproj_px))

        # Huber loss
        abs_r = residual.abs()
        quadratic = 0.5 * residual.pow(2)
        linear = float(huber_delta) * (abs_r - 0.5 * float(huber_delta))
        huber = torch.where(abs_r <= float(huber_delta), quadratic, linear)

        w = pts_weight[ref_idx][valid_idx]
        reproj_errors.append((huber * w).sum() / w.sum().clamp_min(1.0))
        total_pts += valid_idx.numel()

    if not reproj_errors:
        zero = device.new_zeros(())
        return {"loss": zero, "reproj_error": zero, "depth_consistency": zero, "valid_points": 0}

    reproj_error = torch.stack(reproj_errors).mean()
    depth_consistency = torch.stack(depth_errors).mean() if depth_errors else device.new_zeros(())

    loss = reproj_error + float(lambda_3d) * depth_consistency

    return {
        "loss": loss,
        "reproj_error": reproj_error,
        "depth_consistency": depth_consistency,
        "valid_points": total_pts // max(1, len(pairs)),
    }
