"""Artifact IO helpers shared by training and evaluation."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def sanitize_name(name: str) -> str:
    return name.replace("\\", "__").replace("/", "__").replace(" ", "_")


def sequence_dir(root: str | Path, sequence_id: str) -> Path:
    return ensure_dir(Path(root) / sanitize_name(sequence_id))


def prepare_output_dir(path: str | Path, *, overwrite: bool = False) -> Path:
    path = Path(path)
    if path.exists() and not overwrite and (path / "summary.json").exists():
        raise FileExistsError(f"{path} already contains summary.json; pass overwrite=True")
    return ensure_dir(path)


def _serializable(value: Any) -> Any:
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serializable(item) for item in value]
    return value


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    path.write_text(json.dumps(_serializable(payload), indent=2, sort_keys=True) + "\n")


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(_serializable(row), sort_keys=True) + "\n")


def save_npy(path: str | Path, array: np.ndarray) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    np.save(path, np.asarray(array))


def write_summary_csv(path: str | Path, summary: dict[str, Any]) -> None:
    flat = {k: v for k, v in summary.items() if isinstance(v, (str, int, float, bool)) or v is None}
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat.keys()))
        writer.writeheader()
        writer.writerow(_serializable(flat))


def write_standard_outputs(root: str | Path, summary: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    root = Path(root)
    write_json(root / "summary.json", summary)
    write_summary_csv(root / "summary.csv", summary)
    write_jsonl(root / "metrics_per_sequence.jsonl", rows)


def mean_numeric(rows: list[dict[str, Any]]) -> dict[str, float]:
    out = {}
    for key in sorted(set().union(*(row.keys() for row in rows)) if rows else []):
        vals = [float(row[key]) for row in rows if isinstance(row.get(key), (int, float, np.integer, np.floating))]
        vals = [val for val in vals if not math.isnan(val)]
        if vals:
            out[key] = float(np.mean(vals))
    return out


def save_depth_vis(path: str | Path, depth_hw: np.ndarray, valid_hw: np.ndarray | None = None) -> None:
    depth = np.asarray(depth_hw, dtype=np.float32)
    valid = np.isfinite(depth) if valid_hw is None else np.asarray(valid_hw, dtype=bool) & np.isfinite(depth)
    image = np.zeros(depth.shape, dtype=np.uint8)
    if np.any(valid):
        lo, hi = np.percentile(depth[valid], [2, 98])
        image = (np.clip((depth - lo) / max(float(hi - lo), 1.0e-6), 0, 1) * 255).astype(np.uint8)
    rgb = np.stack([image, np.flipud(image), 255 - image], axis=-1)
    rgb[~valid] = 0
    path = Path(path)
    ensure_dir(path.parent)
    Image.fromarray(rgb).save(path)

