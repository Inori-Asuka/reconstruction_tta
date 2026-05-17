"""Matcher-based correspondence reprojection loss.

Uses sparse or semi-dense 2D correspondences from a feature matcher
(LoFTR, RoMa, SuperPoint+SuperGlue, etc.) to supervise depth and pose
predictions via geometric reprojection.

For each matched pair (p_i, p_j) in frames (i, j), the loss backprojects
p_i using predicted depth, transforms to frame j, and compares against p_j.

Formulation (see vggt_tta_self_supervised_losses.md §4):
    L = Σ_m w_m · ρ( π(K_j·T_j^{-1}·T_i·D_i(p_i^m)·K_i^{-1}·p̃_i^m) − p_j^m )

This is a pairwise analogue of the track-based loss, but each match is
independent (no temporal linking).

Reference:
    VGGT TTA self-supervised losses, §4 Matcher-based Correspondence Reprojection.
"""

from __future__ import annotations

import torch

from .geometry import EPS
from .track_reprojection import backproject_tracks, huber_loss, project_points


def _build_match_pairs(
    matches_uv: list[dict[str, torch.Tensor]],
    frame_indices: torch.Tensor,
    device: torch.device,
) -> list[dict[str, torch.Tensor]]:
    """Filter match dictionaries to the current frame indices.

    Each entry in ``matches_uv`` is expected to be a dict with:
        i: int, j: int,
        pts_i: [M, 2], pts_j: [M, 2],
        conf: [M] (optional)
    """
    idx_set = set(frame_indices.tolist())
    return [
        m for m in matches_uv
        if m["i"] in idx_set and m["j"] in idx_set
    ]


def compute_match_reprojection_loss(
    rgb_n3hw: torch.Tensor,
    prediction: dict[str, torch.Tensor],
    *,
    matches: list[dict[str, torch.Tensor]] | None = None,
    frame_indices: torch.Tensor | None = None,
    static_mask_nhw: torch.Tensor | None = None,
    huber_delta: float = 1.0,
    min_depth: float = 1.0e-4,
    max_reproj_px: float = 50.0,
) -> dict[str, torch.Tensor | int]:
    """Sparse correspondence reprojection loss.

    Args:
        rgb_n3hw: Input frames [N, 3, H, W] (device/dtype context).
        prediction: Dict with ``depth_nhw``, ``intrinsics_n33``, ``c2w_n44``, ``w2c_n44``.
        matches: List of per-pair match dicts, each with keys:
                 ``i`` (int), ``j`` (int), ``pts_i`` [M,2], ``pts_j`` [M,2],
                 and optionally ``conf`` [M].
                 When None, returns zero loss (useful as a no-op placeholder).
        frame_indices: Which global frame indices correspond to the window
                       (needed when the window is a subset of all frames).
        static_mask_nhw: Optional static-pixel mask [N,H,W], True = usable.
        huber_delta: Huber loss delta (pixels).
        min_depth: Minimum depth for valid backprojection.
        max_reproj_px: Clamp reprojection error per-match to this maximum.

    Returns:
        Dict with ``loss``, ``reproj_error``, ``num_matches``, ``match_ratio``.
    """
    if not matches:
        zero = rgb_n3hw.new_zeros(())
        return {"loss": zero, "reproj_error": zero, "num_matches": 0, "match_ratio": zero}

    n_frames = rgb_n3hw.shape[0]
    if frame_indices is None:
        frame_indices = torch.arange(n_frames, device=rgb_n3hw.device)

    # Map global frame index → window position
    global_to_local = {int(idx): pos for pos, idx in enumerate(frame_indices.tolist())}

    depth = prediction["depth_nhw"]
    intr = prediction["intrinsics_n33"]
    c2w = prediction["c2w_n44"]
    w2c = prediction["w2c_n44"]

    errors = []
    total_matches = 0

    for match in matches:
        i_global = int(match["i"])
        j_global = int(match["j"])
        if i_global not in global_to_local or j_global not in global_to_local:
            continue

        i_local = global_to_local[i_global]
        j_local = global_to_local[j_global]
        pts_i = torch.as_tensor(match["pts_i"], device=rgb_n3hw.device, dtype=torch.float32)
        pts_j = torch.as_tensor(match["pts_j"], device=rgb_n3hw.device, dtype=torch.float32)
        conf = match.get("conf", torch.ones(pts_i.shape[0], device=rgb_n3hw.device))
        if conf is not None:
            conf = torch.as_tensor(conf, device=rgb_n3hw.device, dtype=torch.float32)

        if static_mask_nhw is not None:
            static_i = _sample_bool_mask(static_mask_nhw[i_local], pts_i)
            static_j = _sample_bool_mask(static_mask_nhw[j_local], pts_j)
            static = static_i & static_j
            if not static.any():
                continue
            pts_i = pts_i[static]
            pts_j = pts_j[static]
            conf = conf[static]

        # Backproject reference points (frame i)
        pts_3d = backproject_tracks(pts_i, depth[i_local], intr[i_local])
        valid = (pts_3d[:, 2] > min_depth) & torch.isfinite(pts_3d).all(dim=-1)
        if not valid.any():
            continue

        pts_3d = pts_3d[valid]
        pts_j_gt = pts_j[valid]
        w = conf[valid] if conf is not None else torch.ones(pts_3d.shape[0], device=pts_3d.device)

        # Project to frame j
        pts_j_pred = project_points(pts_3d, c2w[i_local], intr[j_local], w2c[j_local])

        reproj = huber_loss(
            (pts_j_pred - pts_j_gt).norm(dim=-1).clamp_max(max_reproj_px),
            delta=huber_delta,
        )
        errors.append((w * reproj).sum())
        total_matches += w.sum().item()

    if not errors or total_matches == 0:
        zero = rgb_n3hw.new_zeros(())
        return {"loss": zero, "reproj_error": zero, "num_matches": 0, "match_ratio": zero}

    reproj_error = torch.stack(errors).sum() / max(total_matches, 1)
    return {
        "loss": reproj_error,
        "reproj_error": reproj_error,
        "num_matches": int(total_matches),
        "match_ratio": torch.tensor(total_matches / max(1, len(matches)), device=rgb_n3hw.device),
    }


def _sample_bool_mask(mask_hw: torch.Tensor, points_uv: torch.Tensor) -> torch.Tensor:
    """Nearest-neighbor sample a boolean mask at pixel coordinates."""
    height, width = mask_hw.shape
    u = points_uv[:, 0].round().long().clamp(0, width - 1)
    v = points_uv[:, 1].round().long().clamp(0, height - 1)
    return mask_hw[v, u].bool()
