"""Track-based geometric reprojection loss.

Uses point tracks (from CoTracker, TAPIR, or VGGT's own track head) to
supervise depth and pose predictions.  For each visible track across a
pair of frames, the reference frame's depth backprojects the track point
to 3D, then the predicted pose transforms and projects it to the source
frame where it is compared against the observed track position.

Formulation (see vggt_tta_self_supervised_losses.md §3):
    L = Σ_{i,j,k} w_ijk * ρ( π(K_j·T_j^{-1}·T_i·D_i(p_i^k)·K_i^{-1}·p̃_i^k) − p_j^k )

where ρ is a robust loss (Huber by default) and w_ijk encodes track
confidence, visibility, and a static-scene inlier mask.

Reference:
    VGGT TTA self-supervised losses, §3 Track-based Geometric Reprojection Loss.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .geometry import EPS


def huber_loss(residual: torch.Tensor, delta: float = 1.0) -> torch.Tensor:
    """Huber robust loss: quadratic for |x| <= delta, linear otherwise."""
    abs_r = residual.abs()
    quadratic = 0.5 * residual.pow(2)
    linear = delta * (abs_r - 0.5 * delta)
    return torch.where(abs_r <= delta, quadratic, linear)


def backproject_tracks(
    tracks_uv: torch.Tensor,
    depth_map_hw: torch.Tensor,
    intrinsics_33: torch.Tensor,
) -> torch.Tensor:
    """Backproject 2D track points to 3D camera coordinates.

    Args:
        tracks_uv: Track pixel coordinates [K, 2] (u, v) in the reference frame.
        depth_map_hw: Predicted depth map [H, W].
        intrinsics_33: Camera intrinsics [3, 3].

    Returns:
        points_3d: 3D camera-coordinate points [K, 3].
    """
    height, width = depth_map_hw.shape
    u = tracks_uv[:, 0].clamp(0, width - 1)
    v = tracks_uv[:, 1].clamp(0, height - 1)

    # Normalized grid sample coordinates
    u_norm = 2.0 * u / max(width - 1, 1) - 1.0
    v_norm = 2.0 * v / max(height - 1, 1) - 1.0
    grid = torch.stack([u_norm, v_norm], dim=-1).view(1, -1, 1, 2)

    depth = F.grid_sample(
        depth_map_hw.unsqueeze(0).unsqueeze(0),
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    ).view(-1)

    fx, fy = intrinsics_33[0, 0], intrinsics_33[1, 1]
    cx, cy = intrinsics_33[0, 2], intrinsics_33[1, 2]

    x = (u - cx) * depth / max(float(fx), EPS)
    y = (v - cy) * depth / max(float(fy), EPS)
    return torch.stack([x, y, depth], dim=-1)


def project_points(
    points_3d: torch.Tensor,
    extrinsics_c2w_44: torch.Tensor,
    src_intrinsics_33: torch.Tensor,
    src_w2c_44: torch.Tensor,
) -> torch.Tensor:
    """Project 3D camera points from reference to source pixel coordinates.

    Args:
        points_3d: Points in reference camera space [K, 3].
        extrinsics_c2w_44: Reference camera-to-world pose [4, 4].
        src_intrinsics_33: Source camera intrinsics [3, 3].
        src_w2c_44: Source world-to-camera pose [4, 4].

    Returns:
        Projected pixel coordinates [K, 2].
    """
    K = points_3d.shape[0]
    pts_h = torch.cat([points_3d, torch.ones(K, 1, device=points_3d.device, dtype=points_3d.dtype)], dim=-1)
    world = pts_h @ extrinsics_c2w_44.T
    src_cam = world @ src_w2c_44.T
    proj = src_cam[:, :3] @ src_intrinsics_33.T
    u = proj[:, 0] / (proj[:, 2] + EPS)
    v = proj[:, 1] / (proj[:, 2] + EPS)
    return torch.stack([u, v], dim=-1)


def compute_track_reprojection_loss(
    rgb_n3hw: torch.Tensor,
    prediction: dict[str, torch.Tensor],
    *,
    tracks_uv: torch.Tensor | None = None,
    track_visibility: torch.Tensor | None = None,
    track_confidence: torch.Tensor | None = None,
    static_mask_nhw: torch.Tensor | None = None,
    edge_offsets: tuple[int, ...] = (1,),
    bidirectional: bool = False,
    huber_delta: float = 1.0,
    min_depth: float = 1.0e-4,
    max_reproj_px: float = 50.0,
    residual_quantile: float = 1.0,
) -> dict[str, torch.Tensor | int]:
    """Geometric reprojection loss using pre-computed point tracks.

    Args:
        rgb_n3hw: Input frames [N, 3, H, W] (used only for device/dtype context).
        prediction: Dict with ``depth_nhw``, ``intrinsics_n33``, ``c2w_n44``, ``w2c_n44``.
        tracks_uv: Track coordinates [T, N, 2] where T is the number of tracks.
                   Each track may be NaN for invisible frames.
        track_visibility: Boolean visibility mask [T, N] (True = visible).
        track_confidence: Optional confidence weights [T, N] in [0, 1].
        static_mask_nhw: Optional static-pixel mask [N,H,W], True = usable.
        edge_offsets: Frame-gap sizes for constructing track pairs.
        bidirectional: If True, evaluate reprojection in both directions.
        huber_delta: Huber loss delta parameter.
        min_depth: Minimum depth threshold for valid backprojection.
        max_reproj_px: Clamp raw reprojection residual to this value.
        residual_quantile: Keep the lowest-residual fraction per pair.

    Returns:
        Dict with ``loss``, ``reproj_error``, ``num_valid_tracks``, ``valid_track_ratio``.
    """
    device = rgb_n3hw.device
    n_frames = rgb_n3hw.shape[0]

    # Build (src, ref) frame pairs
    pairs = []
    for offset in edge_offsets:
        for j in range(offset, n_frames):
            pairs.append((j - offset, j))
            if bidirectional:
                pairs.append((j, j - offset))

    if not pairs:
        zero = rgb_n3hw.new_zeros(())
        return {"loss": zero, "reproj_error": zero, "num_valid_tracks": 0, "valid_track_ratio": zero}

    depth = prediction["depth_nhw"]
    intr = prediction["intrinsics_n33"]
    c2w = prediction["c2w_n44"]
    w2c = prediction["w2c_n44"]

    errors = []
    valid_counts = []

    for src_idx, ref_idx in pairs:
        if tracks_uv is not None:
            # Use pre-computed tracks
            ref_tracks = tracks_uv[:, ref_idx]
            src_tracks = tracks_uv[:, src_idx]
            if track_visibility is not None:
                visible = track_visibility[:, ref_idx] & track_visibility[:, src_idx]
            else:
                visible = ~torch.isnan(ref_tracks).any(dim=-1) & ~torch.isnan(src_tracks).any(dim=-1)
            conf = track_confidence[:, ref_idx] if track_confidence is not None else torch.ones(
                visible.shape[0], device=device
            )
        else:
            # Fallback: use dense pixel grid (degenerates to dense flow supervision)
            height, width = depth.shape[1:3]
            ys, xs = torch.meshgrid(
                torch.arange(height, device=device, dtype=torch.float32),
                torch.arange(width, device=device, dtype=torch.float32),
                indexing="ij",
            )
            ref_tracks = torch.stack([xs.flatten(), ys.flatten()], dim=-1)
            src_tracks = ref_tracks.clone()  # placeholder, not used for dense
            visible = torch.ones(ref_tracks.shape[0], device=device, dtype=torch.bool)
            conf = torch.ones(ref_tracks.shape[0], device=device)

        if not visible.any():
            continue

        ref_pts = ref_tracks[visible]
        src_pts_gt = src_tracks[visible]
        w = conf[visible]

        if static_mask_nhw is not None:
            ref_static = _sample_bool_mask(static_mask_nhw[ref_idx], ref_pts)
            src_static = _sample_bool_mask(static_mask_nhw[src_idx], src_pts_gt)
            static = ref_static & src_static
            if not static.any():
                continue
            ref_pts = ref_pts[static]
            src_pts_gt = src_pts_gt[static]
            w = w[static]

        # Backproject track points in reference frame
        pts_3d = backproject_tracks(ref_pts, depth[ref_idx], intr[ref_idx])

        # Filter points behind camera or with invalid depth
        valid_depth = (pts_3d[:, 2] > min_depth) & torch.isfinite(pts_3d).all(dim=-1)
        if not valid_depth.any():
            continue
        pts_3d = pts_3d[valid_depth]
        src_pts_gt = src_pts_gt[valid_depth]
        w = w[valid_depth]

        # Project to source frame
        src_pts_pred = project_points(pts_3d, c2w[ref_idx], intr[src_idx], w2c[src_idx])

        # Robust reprojection error
        residual = (src_pts_pred - src_pts_gt).norm(dim=-1).clamp_max(float(max_reproj_px))
        trim_q = min(max(float(residual_quantile), 0.0), 1.0)
        if trim_q < 1.0 and residual.numel() > 8:
            threshold = torch.quantile(residual.detach().float(), trim_q).to(
                device=residual.device,
                dtype=residual.dtype,
            )
            keep = residual.detach() <= threshold
            if keep.any():
                residual = residual[keep]
                w = w[keep]
        reproj = huber_loss(residual, delta=huber_delta)
        errors.append((w * reproj).sum())
        valid_counts.append(w.sum().clamp_min(1))

    if not errors:
        zero = rgb_n3hw.new_zeros(())
        return {"loss": zero, "reproj_error": zero, "num_valid_tracks": 0, "valid_track_ratio": zero}

    total_error = torch.stack(errors).sum()
    total_count = torch.stack(valid_counts).sum()
    reproj_error = total_error / total_count

    return {
        "loss": reproj_error,
        "reproj_error": reproj_error,
        "num_valid_tracks": int(total_count.item()),
        "valid_track_ratio": total_count / max(1, len(pairs) * visible.shape[0]),
    }


def _sample_bool_mask(mask_hw: torch.Tensor, points_uv: torch.Tensor) -> torch.Tensor:
    """Nearest-neighbor sample a boolean mask at pixel coordinates."""
    height, width = mask_hw.shape
    u = points_uv[:, 0].round().long().clamp(0, width - 1)
    v = points_uv[:, 1].round().long().clamp(0, height - 1)
    return mask_hw[v, u].bool()
