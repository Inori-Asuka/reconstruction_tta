"""Track cache builders for track-based TTA losses."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

from recon_tta.utils.io import sanitize_name
from recon_tta.utils.transforms import rgb_nhwc_to_n3hw
from recon_tta.training.loss.track_reprojection import backproject_tracks, project_points


def _cache_key(sample, *, dataset_name: str, config: dict[str, Any]) -> str:
    payload = {
        "dataset": dataset_name,
        "sequence_id": str(sample.sequence_id),
        "num_frames": int(sample.num_frames),
        "image_hw": tuple(int(v) for v in sample.image_hw),
        "image_paths": [str(path) for path in sample.image_paths[:3]] + [str(path) for path in sample.image_paths[-3:]],
        "config": config,
    }
    blob = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()[:16]


def _save_cache(
    path: Path,
    *,
    tracks_uv: np.ndarray,
    visibility: np.ndarray,
    confidence: np.ndarray,
    static_mask: np.ndarray | None,
    meta: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    payload = {
        "tracks_uv": tracks_uv.astype(np.float32),
        "visibility": visibility.astype(bool),
        "confidence": confidence.astype(np.float32),
        "meta": json.dumps(meta, sort_keys=True),
    }
    if static_mask is not None:
        payload["static_mask"] = static_mask.astype(bool)
    with tmp.open("wb") as handle:
        np.savez_compressed(handle, **payload)
    os.replace(tmp, path)


def _decode_meta(value: Any) -> dict[str, Any]:
    if isinstance(value, np.ndarray):
        value = value.item()
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if not value:
        return {}
    return json.loads(str(value))


def load_track_cache(path: str | Path) -> dict[str, Any]:
    with np.load(Path(path), allow_pickle=False) as data:
        out: dict[str, Any] = {
            "tracks_uv": data["tracks_uv"].astype(np.float32),
            "visibility": data["visibility"].astype(bool),
            "confidence": data["confidence"].astype(np.float32),
        }
        if "static_mask" in data:
            out["static_mask"] = data["static_mask"].astype(bool)
        if "meta" in data:
            out["meta"] = _decode_meta(data["meta"])
    return out


def _detect_query_points(
    sample,
    frame_index: int,
    *,
    max_points: int,
    max_width: int,
) -> np.ndarray:
    import cv2

    rgb = np.asarray(sample.rgb_nhwc[int(frame_index)], dtype=np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    scale = 1.0
    work = gray
    if max_width > 0 and w > max_width:
        scale = float(max_width) / float(w)
        work = cv2.resize(gray, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)

    sift = cv2.SIFT_create(nfeatures=int(max_points * 2))
    keypoints = sift.detect(work, None)
    if not keypoints:
        return _grid_query_points(h, w, int(max_points))

    pts = np.asarray([kp.pt for kp in keypoints], dtype=np.float32)
    response = np.asarray([kp.response for kp in keypoints], dtype=np.float32)
    pts /= float(scale)
    if getattr(sample, "depth_valid_mask_nhw", None) is not None:
        valid = sample.depth_valid_mask_nhw[int(frame_index)]
        x = np.clip(np.rint(pts[:, 0]).astype(np.int64), 0, w - 1)
        y = np.clip(np.rint(pts[:, 1]).astype(np.int64), 0, h - 1)
        keep = valid[y, x]
        pts, response = pts[keep], response[keep]
    if pts.shape[0] == 0:
        return _grid_query_points(h, w, int(max_points))
    order = np.argsort(-response)[: int(max_points)]
    return pts[order].astype(np.float32)


def _grid_query_points(h: int, w: int, max_points: int) -> np.ndarray:
    count = max(1, int(np.sqrt(max_points)))
    ys = np.linspace(0.1 * h, 0.9 * h, count, dtype=np.float32)
    xs = np.linspace(0.1 * w, 0.9 * w, count, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(xs, ys)
    pts = np.stack([grid_x.reshape(-1), grid_y.reshape(-1)], axis=-1)
    return pts[:max_points].astype(np.float32)


def _paint_dynamic_track_pixels(
    static: np.ndarray,
    tracks_uv: np.ndarray,
    moving: np.ndarray,
    *,
    radius: int,
) -> None:
    _, n_frames = moving.shape
    _, h, w = static.shape
    rr = max(0, int(radius))
    for t in range(n_frames):
        pts = tracks_uv[moving[:, t], t]
        if pts.size == 0:
            continue
        x = np.clip(np.rint(pts[:, 0]).astype(np.int64), 0, w - 1)
        y = np.clip(np.rint(pts[:, 1]).astype(np.int64), 0, h - 1)
        for px, py in zip(x, y):
            static[t, max(0, py - rr): min(h, py + rr + 1), max(0, px - rr): min(w, px + rr + 1)] = False


def _visibility_static_mask(
    tracks_uv: np.ndarray,
    visibility: np.ndarray,
    image_hw: tuple[int, int],
    *,
    residual_quantile: float = 0.85,
    min_residual_px: float = 2.0,
    radius: int = 8,
) -> np.ndarray:
    """Cheap dynamic filter: pixels belonging to tracks with unstable velocity are not static."""
    n_tracks, n_frames = visibility.shape
    h, w = image_hw
    static = np.ones((n_frames, h, w), dtype=bool)
    if n_tracks == 0 or n_frames < 3:
        return static
    residual_quantile = min(max(float(residual_quantile), 0.0), 1.0)

    speed = np.full((n_tracks, n_frames - 1), np.nan, dtype=np.float32)
    for t in range(n_frames - 1):
        ok = visibility[:, t] & visibility[:, t + 1]
        speed[ok, t] = np.linalg.norm(tracks_uv[ok, t + 1] - tracks_uv[ok, t], axis=-1)
    med_speed = np.zeros(n_frames - 1, dtype=np.float32)
    for t in range(n_frames - 1):
        col = speed[:, t]
        finite = np.isfinite(col)
        med_speed[t] = float(np.median(col[finite])) if finite.any() else 0.0
    for t in range(n_frames):
        local = []
        if t > 0:
            local.append(speed[:, t - 1] - med_speed[t - 1])
        if t < n_frames - 1:
            local.append(speed[:, t] - med_speed[t])
        if not local:
            continue
        local_arr = np.stack(local, axis=0)
        valid_local = np.isfinite(local_arr)
        residual = np.full(local_arr.shape[1], np.nan, dtype=np.float32)
        counts = valid_local.sum(axis=0)
        good = counts > 0
        if good.any():
            residual[good] = np.nansum(local_arr[:, good], axis=0) / counts[good]
        finite = residual[np.isfinite(residual)]
        threshold = np.nanpercentile(finite, 100.0 * float(residual_quantile)) if finite.size else np.inf
        threshold = max(float(threshold), float(min_residual_px))
        moving = visibility[:, t] & np.isfinite(residual) & (residual > threshold)
        moving_all = np.zeros((n_tracks, n_frames), dtype=bool)
        moving_all[:, t] = moving
        _paint_dynamic_track_pixels(static, tracks_uv, moving_all, radius=radius)
    return static


def _geometry_static_mask(
    tracks_uv: np.ndarray,
    visibility: np.ndarray,
    frame_residual_px: np.ndarray,
    image_hw: tuple[int, int],
    *,
    residual_quantile: float = 0.85,
    min_residual_px: float = 6.0,
    radius: int = 8,
) -> np.ndarray:
    """Mask pixels near tracks whose frozen-geometry reprojection residual is high."""
    n_tracks, n_frames = visibility.shape
    h, w = image_hw
    static = np.ones((n_frames, h, w), dtype=bool)
    if n_tracks == 0:
        return static
    residual_quantile = min(max(float(residual_quantile), 0.0), 1.0)
    moving = np.zeros((n_tracks, n_frames), dtype=bool)
    for t in range(n_frames):
        residual = frame_residual_px[:, t]
        finite = visibility[:, t] & np.isfinite(residual)
        if not finite.any():
            continue
        threshold = np.nanpercentile(residual[finite], 100.0 * float(residual_quantile))
        threshold = max(float(threshold), float(min_residual_px))
        moving[:, t] = finite & (residual > threshold)
    _paint_dynamic_track_pixels(static, tracks_uv, moving, radius=radius)
    return static


def _frozen_geometry_residuals(
    wrapper,
    rgb_n3hw: torch.Tensor,
    tracks_uv: np.ndarray,
    visibility: np.ndarray,
    *,
    edge_offsets: tuple[int, ...],
    max_residual_px: float = 100.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    n_tracks, n_frames = visibility.shape
    if n_tracks == 0:
        return (
            np.full((0,), np.nan, dtype=np.float32),
            np.full((0, n_frames), np.nan, dtype=np.float32),
            {"enabled": True, "num_before": 0, "num_observations": 0},
        )

    with torch.no_grad():
        pred = wrapper.forward_depth_pose(rgb_n3hw, use_adapters=False)
    device = pred["depth_nhw"].device
    depth = pred["depth_nhw"]
    intr = pred["intrinsics_n33"]
    c2w = pred["c2w_n44"]
    w2c = pred["w2c_n44"]

    tracks = torch.as_tensor(tracks_uv, device=device, dtype=torch.float32)
    vis = torch.as_tensor(visibility, device=device, dtype=torch.bool)
    sum_res = torch.zeros(n_tracks, device=device, dtype=torch.float32)
    count = torch.zeros(n_tracks, device=device, dtype=torch.float32)
    frame_sum = torch.zeros(n_tracks, n_frames, device=device, dtype=torch.float32)
    frame_count = torch.zeros(n_tracks, n_frames, device=device, dtype=torch.float32)

    for offset in edge_offsets:
        gap = max(1, int(offset))
        for ref_idx in range(gap, n_frames):
            src_idx = ref_idx - gap
            ok = vis[:, ref_idx] & vis[:, src_idx]
            if not ok.any():
                continue
            track_ids = torch.nonzero(ok, as_tuple=False).flatten()
            ref_pts = tracks[track_ids, ref_idx]
            src_pts_gt = tracks[track_ids, src_idx]
            pts_3d = backproject_tracks(ref_pts, depth[ref_idx], intr[ref_idx])
            valid = (pts_3d[:, 2] > 1.0e-4) & torch.isfinite(pts_3d).all(dim=-1)
            if not valid.any():
                continue
            track_ids = track_ids[valid]
            pts_3d = pts_3d[valid]
            src_pts_gt = src_pts_gt[valid]
            src_pts_pred = project_points(pts_3d, c2w[ref_idx], intr[src_idx], w2c[src_idx])
            residual = (src_pts_pred - src_pts_gt).norm(dim=-1).clamp_max(float(max_residual_px))
            finite = torch.isfinite(residual)
            if not finite.any():
                continue
            track_ids = track_ids[finite]
            residual = residual[finite]
            ones = torch.ones_like(residual)
            sum_res.index_add_(0, track_ids, residual)
            count.index_add_(0, track_ids, ones)
            frame_sum.index_put_((track_ids, torch.full_like(track_ids, ref_idx)), residual, accumulate=True)
            frame_sum.index_put_((track_ids, torch.full_like(track_ids, src_idx)), residual, accumulate=True)
            frame_count.index_put_((track_ids, torch.full_like(track_ids, ref_idx)), ones, accumulate=True)
            frame_count.index_put_((track_ids, torch.full_like(track_ids, src_idx)), ones, accumulate=True)

    mean_res = sum_res / count.clamp_min(1.0)
    frame_res = frame_sum / frame_count.clamp_min(1.0)
    mean_np = mean_res.detach().cpu().numpy().astype(np.float32)
    frame_np = frame_res.detach().cpu().numpy().astype(np.float32)
    mean_np[count.detach().cpu().numpy() <= 0] = np.nan
    frame_np[frame_count.detach().cpu().numpy() <= 0] = np.nan
    finite_mean = np.isfinite(mean_np)
    meta = {
        "enabled": True,
        "num_before": int(n_tracks),
        "num_observations": int(count.sum().detach().cpu().item()),
        "mean_reproj_px_all": float(np.nanmean(mean_np[finite_mean])) if finite_mean.any() else None,
    }
    return mean_np, frame_np, meta


def _filter_tracks_by_frozen_geometry(
    wrapper,
    rgb_n3hw: torch.Tensor,
    tracks_uv: np.ndarray,
    visibility: np.ndarray,
    confidence: np.ndarray,
    *,
    edge_offsets: tuple[int, ...],
    residual_quantile: float,
    max_mean_reproj_px: float,
    mean_residual_px: np.ndarray | None = None,
    residual_meta: dict[str, Any] | None = None,
    min_tracks: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    n_tracks, n_frames = visibility.shape
    if n_tracks == 0:
        return tracks_uv, visibility, confidence, {"enabled": True, "num_before": 0, "num_after": 0}

    if mean_residual_px is None:
        mean_residual_px, _, residual_meta = _frozen_geometry_residuals(
            wrapper,
            rgb_n3hw,
            tracks_uv,
            visibility,
            edge_offsets=edge_offsets,
            max_residual_px=100.0,
        )
    mean_np = np.asarray(mean_residual_px, dtype=np.float32)
    finite_np = np.isfinite(mean_np)
    if int(finite_np.sum()) < max(16, min_tracks // 4):
        return tracks_uv, visibility, confidence, {
            "enabled": True,
            "num_before": int(n_tracks),
            "num_after": int(n_tracks),
            "fallback": "too_few_geometric_observations",
            "residuals": residual_meta or {},
        }

    q = min(max(float(residual_quantile), 0.0), 1.0)
    threshold = min(float(np.nanquantile(mean_np[finite_np], q)), float(max_mean_reproj_px))
    keep_np = finite_np & (mean_np <= threshold)
    if int(keep_np.sum()) < min(min_tracks, n_tracks):
        threshold = float(np.nanquantile(mean_np[finite_np], min(0.95, max(q, 0.9))))
        keep_np = finite_np & (mean_np <= threshold)

    conf_scale = 1.0 / (1.0 + np.nan_to_num(mean_np, nan=float(max_mean_reproj_px)) / 5.0)
    confidence = confidence * conf_scale[:, None].astype(np.float32)
    meta = {
        "enabled": True,
        "num_before": int(n_tracks),
        "num_after": int(keep_np.sum()),
        "threshold_px": float(threshold),
        "mean_reproj_px": float(np.mean(mean_np[keep_np])) if keep_np.any() else None,
        "residuals": residual_meta or {},
    }
    return tracks_uv[keep_np], visibility[keep_np], confidence[keep_np], meta


def build_or_load_vggt_tracks(
    sample,
    *,
    dataset_name: str,
    cache_root: str | Path,
    wrapper,
    max_query_points: int = 512,
    query_frame_count: int = 3,
    max_width: int = 640,
    visibility_threshold: float = 0.5,
    confidence_threshold: float = 0.2,
    build_static_mask: bool = True,
    static_mask_radius: int = 8,
    static_mask_quantile: float = 0.85,
    static_mask_min_residual_px: float = 2.0,
    static_mask_from_geometry: bool = False,
    static_mask_geometry_quantile: float = 0.85,
    static_mask_geometry_min_px: float = 6.0,
    geometry_filter: bool = True,
    geometry_filter_offsets: tuple[int, ...] = (1, 2, 4),
    geometry_filter_quantile: float = 0.8,
    geometry_filter_max_px: float = 20.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    cfg = {
        "max_query_points": int(max_query_points),
        "query_frame_count": int(query_frame_count),
        "max_width": int(max_width),
        "visibility_threshold": float(visibility_threshold),
        "confidence_threshold": float(confidence_threshold),
        "build_static_mask": bool(build_static_mask),
        "static_mask_radius": int(static_mask_radius),
        "static_mask_quantile": float(static_mask_quantile),
        "static_mask_min_residual_px": float(static_mask_min_residual_px),
        "static_mask_from_geometry": bool(static_mask_from_geometry),
        "static_mask_geometry_quantile": float(static_mask_geometry_quantile),
        "static_mask_geometry_min_px": float(static_mask_geometry_min_px),
        "geometry_filter": bool(geometry_filter),
        "geometry_filter_offsets": tuple(int(v) for v in geometry_filter_offsets),
        "geometry_filter_quantile": float(geometry_filter_quantile),
        "geometry_filter_max_px": float(geometry_filter_max_px),
        "version": 3,
    }
    seq_name = sanitize_name(str(sample.sequence_id))
    key = _cache_key(sample, dataset_name=dataset_name, config=cfg)
    path = Path(cache_root) / sanitize_name(dataset_name) / f"{seq_name}__{key}.npz"
    if path.is_file():
        cache = load_track_cache(path)
        meta = dict(cache.get("meta") or {})
        meta.update({
            "cache_path": str(path),
            "num_tracks": int(cache["tracks_uv"].shape[0]),
            "cache_hit": True,
            "has_static_mask": "static_mask" in cache,
        })
        return cache, meta

    n_frames = int(sample.num_frames)
    query_count = max(1, min(int(query_frame_count), n_frames))
    query_frames = np.unique(np.linspace(0, n_frames - 1, query_count, dtype=np.int64))
    rgb = rgb_nhwc_to_n3hw(sample.rgb_nhwc)
    all_tracks = []
    all_vis = []
    all_conf = []
    for frame_idx in query_frames.tolist():
        pts = _detect_query_points(sample, frame_idx, max_points=int(max_query_points), max_width=int(max_width))
        if pts.shape[0] == 0:
            continue
        with torch.no_grad():
            pred = wrapper.forward_tracks(
                rgb,
                torch.from_numpy(pts),
                query_frame_index=int(frame_idx),
                use_adapters=False,
                visibility_threshold=float(visibility_threshold),
                confidence_threshold=float(confidence_threshold),
            )
        tracks = pred["tracks_uv"].detach().cpu().numpy().astype(np.float32)
        vis = pred["visibility"].detach().cpu().numpy().astype(bool)
        conf = pred["confidence"].detach().cpu().numpy().astype(np.float32)
        good = vis.sum(axis=1) >= max(2, min(n_frames, 3))
        tracks, vis, conf = tracks[good], vis[good], conf[good]
        all_tracks.append(tracks)
        all_vis.append(vis)
        all_conf.append(conf)

    if all_tracks:
        tracks_uv = np.concatenate(all_tracks, axis=0)
        visibility = np.concatenate(all_vis, axis=0)
        confidence = np.concatenate(all_conf, axis=0)
    else:
        tracks_uv = np.zeros((0, n_frames, 2), dtype=np.float32)
        visibility = np.zeros((0, n_frames), dtype=bool)
        confidence = np.zeros((0, n_frames), dtype=np.float32)

    raw_tracks_uv = tracks_uv
    raw_visibility = visibility
    geom_mean: np.ndarray | None = None
    geom_frame: np.ndarray | None = None
    residual_meta: dict[str, Any] = {"enabled": False}
    needs_geometry_residuals = tracks_uv.shape[0] > 0 and (
        bool(geometry_filter) or (bool(build_static_mask) and bool(static_mask_from_geometry))
    )
    if needs_geometry_residuals:
        geom_mean, geom_frame, residual_meta = _frozen_geometry_residuals(
            wrapper,
            rgb,
            raw_tracks_uv,
            raw_visibility,
            edge_offsets=tuple(int(v) for v in geometry_filter_offsets),
            max_residual_px=100.0,
        )

    static_mask = None
    static_meta: dict[str, Any] = {"enabled": bool(build_static_mask)}
    if build_static_mask:
        masks = [
            _visibility_static_mask(
                raw_tracks_uv,
                raw_visibility,
                sample.image_hw,
                residual_quantile=float(static_mask_quantile),
                min_residual_px=float(static_mask_min_residual_px),
                radius=int(static_mask_radius),
            )
        ]
        static_meta["velocity_static_ratio"] = float(masks[-1].mean())
        if static_mask_from_geometry and geom_frame is not None:
            masks.append(
                _geometry_static_mask(
                    raw_tracks_uv,
                    raw_visibility,
                    geom_frame,
                    sample.image_hw,
                    residual_quantile=float(static_mask_geometry_quantile),
                    min_residual_px=float(static_mask_geometry_min_px),
                    radius=int(static_mask_radius),
                )
            )
            static_meta["geometry_static_ratio"] = float(masks[-1].mean())
        static_mask = np.logical_and.reduce(masks)
        static_meta["combined_static_ratio"] = float(static_mask.mean())

    filter_meta: dict[str, Any] = {"enabled": False}
    if geometry_filter and tracks_uv.shape[0] > 0:
        tracks_uv, visibility, confidence, filter_meta = _filter_tracks_by_frozen_geometry(
            wrapper,
            rgb,
            tracks_uv,
            visibility,
            confidence,
            edge_offsets=tuple(int(v) for v in geometry_filter_offsets),
            residual_quantile=float(geometry_filter_quantile),
            max_mean_reproj_px=float(geometry_filter_max_px),
            mean_residual_px=geom_mean,
            residual_meta=residual_meta,
        )

    meta = {
        "cache_path": str(path),
        "num_tracks": int(tracks_uv.shape[0]),
        "num_tracks_raw": int(raw_tracks_uv.shape[0]),
        "num_query_frames": int(len(query_frames)),
        "cache_hit": False,
        "has_static_mask": static_mask is not None,
        "static_mask": static_meta,
        "geometry_filter": filter_meta,
        "config": cfg,
    }
    _save_cache(
        path,
        tracks_uv=tracks_uv,
        visibility=visibility,
        confidence=confidence,
        static_mask=static_mask,
        meta=meta,
    )
    return load_track_cache(path), meta
