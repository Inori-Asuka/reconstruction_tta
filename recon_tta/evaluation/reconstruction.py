"""Point-cloud reconstruction metrics."""

from __future__ import annotations

import numpy as np

from recon_tta.datasets.sample import depth_sequence_to_world_points
from recon_tta.evaluation.pose import estimate_similarity


def flatten_valid_points(points_nhw3: np.ndarray, valid_nhw: np.ndarray, *, max_points: int = 50000) -> np.ndarray:
    points = np.asarray(points_nhw3, dtype=np.float32)[np.asarray(valid_nhw, dtype=bool)]
    points = points[np.isfinite(points).all(axis=1)]
    if points.shape[0] > max_points:
        rng = np.random.default_rng(0)
        points = points[rng.choice(points.shape[0], size=max_points, replace=False)]
    return points.astype(np.float32)


def nearest_neighbor(query: np.ndarray, ref: np.ndarray) -> np.ndarray:
    if query.size == 0 or ref.size == 0:
        return np.zeros((0,), dtype=np.float32)
    try:
        from scipy.spatial import cKDTree

        return cKDTree(ref).query(query, workers=-1)[0].astype(np.float32)
    except Exception:
        diff = query[:, None, :] - ref[None, :, :]
        return np.sqrt(np.min(np.sum(diff * diff, axis=-1), axis=1)).astype(np.float32)


def compute_reconstruction_metrics(pred_points: np.ndarray, gt_points: np.ndarray, *, threshold: float = 0.05) -> dict[str, float]:
    if pred_points.shape[0] < 3 or gt_points.shape[0] < 3:
        return {"Acc": float("nan"), "Comp": float("nan"), "Overall": float("nan"), "CompletionRatio@0.05": float("nan")}
    scale, rot, trans = estimate_similarity(pred_points[: min(len(pred_points), len(gt_points))], gt_points[: min(len(pred_points), len(gt_points))])
    aligned = scale * (pred_points @ rot.T) + trans
    acc = nearest_neighbor(aligned, gt_points)
    comp = nearest_neighbor(gt_points, aligned)
    return {
        "Acc": float(np.mean(acc)),
        "Comp": float(np.mean(comp)),
        "Overall": float((np.mean(acc) + np.mean(comp)) * 0.5),
        "CompletionRatio@0.05": float(np.mean(comp < threshold)),
    }


def depth_prediction_to_world_points(prediction: dict[str, np.ndarray]) -> np.ndarray:
    return depth_sequence_to_world_points(
        prediction["depth_nhw"],
        prediction["intrinsics_n33"],
        prediction["c2w_n44"],
    )

