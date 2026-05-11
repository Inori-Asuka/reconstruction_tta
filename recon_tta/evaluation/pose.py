"""Trajectory pose metrics."""

from __future__ import annotations

import numpy as np

EPS = 1.0e-8


def estimate_similarity(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape[0] < 3:
        return 1.0, np.eye(3, dtype=np.float32), np.zeros(3, dtype=np.float32)
    mu_x = src.mean(axis=0, keepdims=True)
    mu_y = dst.mean(axis=0, keepdims=True)
    x = src - mu_x
    y = dst - mu_y
    cov = y.T @ x / src.shape[0]
    u, s, vh = np.linalg.svd(cov)
    sign = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vh) < 0:
        sign[-1, -1] = -1
    rot = u @ sign @ vh
    scale = float(np.trace(np.diag(s) @ sign) / max(float((x * x).sum(axis=1).mean()), EPS))
    trans = (mu_y - scale * mu_x @ rot.T).reshape(3)
    return scale, rot.astype(np.float32), trans.astype(np.float32)


def rotation_error_deg(rot: np.ndarray) -> float:
    trace = float(np.trace(rot))
    cos = np.clip((trace - 1.0) * 0.5, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos)))


def compute_pose_metrics(pred_c2w: np.ndarray, gt_c2w: np.ndarray) -> dict[str, float]:
    pred_t = np.asarray(pred_c2w, dtype=np.float32)[:, :3, 3]
    gt_t = np.asarray(gt_c2w, dtype=np.float32)[:, :3, 3]
    scale, rot, trans = estimate_similarity(pred_t, gt_t)
    aligned_t = scale * (pred_t @ rot.T) + trans
    ate = float(np.sqrt(np.mean(np.sum((aligned_t - gt_t) ** 2, axis=1))))
    rpe_t, rpe_r = [], []
    for i in range(max(0, pred_c2w.shape[0] - 1)):
        dp = np.linalg.inv(pred_c2w[i]) @ pred_c2w[i + 1]
        dg = np.linalg.inv(gt_c2w[i]) @ gt_c2w[i + 1]
        err = np.linalg.inv(dg) @ dp
        rpe_t.append(float(np.linalg.norm(err[:3, 3])))
        rpe_r.append(rotation_error_deg(err[:3, :3]))
    return {
        "ATE": ate,
        "RPE_trans": float(np.mean(rpe_t)) if rpe_t else 0.0,
        "RPE_rot": float(np.mean(rpe_r)) if rpe_r else 0.0,
        "align_scale": float(scale),
    }

