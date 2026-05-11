"""Depth metrics with sequence-level scale/shift alignment."""

from __future__ import annotations

import numpy as np

EPS = 1.0e-8


def sequence_disparity_scale_shift_align(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, float, float]:
    pred = np.asarray(pred, dtype=np.float32)
    gt = np.asarray(gt, dtype=np.float32)
    mask = np.asarray(valid, dtype=bool) & (pred > EPS) & (gt > EPS)
    if not np.any(mask):
        return pred.copy(), 1.0, 0.0
    pred_disp = 1.0 / np.clip(pred[mask], EPS, None)
    gt_disp = 1.0 / np.clip(gt[mask], EPS, None)
    a = np.stack([pred_disp, np.ones_like(pred_disp)], axis=1)
    scale, shift = np.linalg.lstsq(a, gt_disp, rcond=None)[0]
    aligned_disp = scale * (1.0 / np.clip(pred, EPS, None)) + shift
    aligned = 1.0 / np.clip(aligned_disp, EPS, None)
    return aligned.astype(np.float32), float(scale), float(shift)


def compute_depth_metrics(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray) -> dict[str, float]:
    mask = np.asarray(valid, dtype=bool) & (gt > EPS) & np.isfinite(pred) & np.isfinite(gt)
    if not np.any(mask):
        return {"AbsRel": float("nan"), "RMSE": float("nan"), "Delta1": float("nan")}
    p = np.asarray(pred, dtype=np.float32)[mask]
    g = np.asarray(gt, dtype=np.float32)[mask]
    ratio = np.maximum(p / np.clip(g, EPS, None), g / np.clip(p, EPS, None))
    return {
        "AbsRel": float(np.mean(np.abs(p - g) / np.clip(g, EPS, None))),
        "RMSE": float(np.sqrt(np.mean((p - g) ** 2))),
        "Delta1": float(np.mean(ratio < 1.25)),
    }

