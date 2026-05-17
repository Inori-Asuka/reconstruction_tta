"""Fast sparse correspondence cache for matcher-based TTA losses."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from recon_tta.utils.io import sanitize_name


def _load_cv2():
    try:
        import cv2
    except ImportError as exc:
        raise ImportError("match_reprojection cache generation requires opencv-python") from exc
    return cv2


def _pair_indices(num_frames: int, offsets: Iterable[int]) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    for offset in offsets:
        gap = max(1, int(offset))
        for j in range(gap, int(num_frames)):
            pairs.append((j - gap, j))
    return pairs


def _resize_for_matching(gray: np.ndarray, max_width: int) -> tuple[np.ndarray, tuple[float, float]]:
    h, w = gray.shape[:2]
    if max_width <= 0 or w <= max_width:
        return gray, (1.0, 1.0)
    scale = float(max_width) / float(w)
    cv2 = _load_cv2()
    resized = cv2.resize(gray, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    return resized, (float(w) / float(resized.shape[1]), float(h) / float(resized.shape[0]))


def _detect_sift(gray: np.ndarray, *, max_features: int, max_width: int):
    cv2 = _load_cv2()
    work, (sx, sy) = _resize_for_matching(gray, max_width)
    sift = cv2.SIFT_create(nfeatures=int(max_features))
    keypoints, descriptors = sift.detectAndCompute(work, None)
    if descriptors is None or not keypoints:
        return np.zeros((0, 2), np.float32), None
    pts = np.asarray([kp.pt for kp in keypoints], dtype=np.float32)
    pts[:, 0] *= sx
    pts[:, 1] *= sy
    return pts, descriptors.astype(np.float32, copy=False)


def _match_pair(
    pts_i: np.ndarray,
    desc_i: np.ndarray | None,
    pts_j: np.ndarray,
    desc_j: np.ndarray | None,
    *,
    ratio: float,
    max_matches: int,
    min_inliers: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if desc_i is None or desc_j is None or len(desc_i) < 8 or len(desc_j) < 8:
        return (
            np.zeros((0, 2), np.float32),
            np.zeros((0, 2), np.float32),
            np.zeros((0,), np.float32),
        )
    cv2 = _load_cv2()
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    raw = matcher.knnMatch(desc_i, desc_j, k=2)
    kept = []
    for item in raw:
        if len(item) < 2:
            continue
        first, second = item
        if first.distance < float(ratio) * second.distance:
            conf = max(0.0, 1.0 - float(first.distance) / max(float(second.distance), 1.0e-6))
            kept.append((first.queryIdx, first.trainIdx, conf, first.distance))
    if len(kept) < 8:
        return (
            np.zeros((0, 2), np.float32),
            np.zeros((0, 2), np.float32),
            np.zeros((0,), np.float32),
        )

    src = np.asarray([pts_i[q] for q, _, _, _ in kept], dtype=np.float32)
    dst = np.asarray([pts_j[t] for _, t, _, _ in kept], dtype=np.float32)
    conf = np.asarray([c for _, _, c, _ in kept], dtype=np.float32)
    try:
        method = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)
        _, mask = cv2.findFundamentalMat(src, dst, method, 1.5, 0.999, 10000)
    except Exception:
        mask = None
    if mask is not None:
        inliers = mask.reshape(-1).astype(bool)
        if int(inliers.sum()) >= int(min_inliers):
            src, dst, conf = src[inliers], dst[inliers], conf[inliers]

    if src.shape[0] > int(max_matches):
        order = np.argsort(-conf)[: int(max_matches)]
        src, dst, conf = src[order], dst[order], conf[order]
    return src.astype(np.float32), dst.astype(np.float32), conf.astype(np.float32)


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


def _save_cache(path: Path, matches: list[dict[str, Any]], meta: dict[str, Any]) -> None:
    counts = np.asarray([m["pts_i"].shape[0] for m in matches], dtype=np.int32)
    starts = np.concatenate([[0], np.cumsum(counts, dtype=np.int64)])
    pair_i = np.asarray([m["i"] for m in matches], dtype=np.int32)
    pair_j = np.asarray([m["j"] for m in matches], dtype=np.int32)
    if starts[-1] > 0:
        pts_i = np.concatenate([m["pts_i"] for m in matches], axis=0).astype(np.float32)
        pts_j = np.concatenate([m["pts_j"] for m in matches], axis=0).astype(np.float32)
        conf = np.concatenate([m["conf"] for m in matches], axis=0).astype(np.float32)
    else:
        pts_i = np.zeros((0, 2), np.float32)
        pts_j = np.zeros((0, 2), np.float32)
        conf = np.zeros((0,), np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with tmp.open("wb") as handle:
        np.savez_compressed(
            handle,
            pair_i=pair_i,
            pair_j=pair_j,
            starts=starts,
            pts_i=pts_i,
            pts_j=pts_j,
            conf=conf,
            meta=json.dumps(meta, sort_keys=True),
        )
    os.replace(tmp, path)


def load_match_cache(path: str | Path) -> list[dict[str, np.ndarray]]:
    data = np.load(Path(path), allow_pickle=False)
    starts = data["starts"]
    matches: list[dict[str, np.ndarray]] = []
    for idx, (i, j) in enumerate(zip(data["pair_i"], data["pair_j"])):
        start, end = int(starts[idx]), int(starts[idx + 1])
        matches.append(
            {
                "i": int(i),
                "j": int(j),
                "pts_i": data["pts_i"][start:end].astype(np.float32),
                "pts_j": data["pts_j"][start:end].astype(np.float32),
                "conf": data["conf"][start:end].astype(np.float32),
            }
        )
    return matches


def build_or_load_sparse_matches(
    sample,
    *,
    dataset_name: str,
    cache_root: str | Path,
    edge_offsets: Iterable[int] = (1,),
    max_features: int = 4096,
    max_matches_per_pair: int = 512,
    ratio: float = 0.75,
    min_inliers: int = 32,
    max_width: int = 640,
) -> tuple[list[dict[str, np.ndarray]], dict[str, Any]]:
    """Return cached SIFT+RANSAC matches in the sample RGB coordinate system."""
    cfg = {
        "edge_offsets": tuple(int(v) for v in edge_offsets),
        "max_features": int(max_features),
        "max_matches_per_pair": int(max_matches_per_pair),
        "ratio": float(ratio),
        "min_inliers": int(min_inliers),
        "max_width": int(max_width),
        "version": 1,
    }
    seq_name = sanitize_name(str(sample.sequence_id))
    key = _cache_key(sample, dataset_name=dataset_name, config=cfg)
    path = Path(cache_root) / sanitize_name(dataset_name) / f"{seq_name}__{key}.npz"
    if path.is_file():
        matches = load_match_cache(path)
        total = sum(int(m["pts_i"].shape[0]) for m in matches)
        return matches, {"cache_path": str(path), "num_pairs": len(matches), "num_matches": total, "cache_hit": True}

    cv2 = _load_cv2()
    grays = [cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2GRAY) for rgb in sample.rgb_nhwc]
    features = [
        _detect_sift(gray, max_features=int(max_features), max_width=int(max_width))
        for gray in grays
    ]
    matches: list[dict[str, Any]] = []
    for i, j in _pair_indices(sample.num_frames, cfg["edge_offsets"]):
        pts_i, desc_i = features[i]
        pts_j, desc_j = features[j]
        src, dst, conf = _match_pair(
            pts_i,
            desc_i,
            pts_j,
            desc_j,
            ratio=float(ratio),
            max_matches=int(max_matches_per_pair),
            min_inliers=int(min_inliers),
        )
        if src.shape[0] == 0:
            continue
        matches.append({"i": int(i), "j": int(j), "pts_i": src, "pts_j": dst, "conf": conf})
    meta = {
        "cache_path": str(path),
        "num_pairs": len(matches),
        "num_matches": sum(int(m["pts_i"].shape[0]) for m in matches),
        "cache_hit": False,
        "config": cfg,
    }
    _save_cache(path, matches, meta)
    return load_match_cache(path), meta
