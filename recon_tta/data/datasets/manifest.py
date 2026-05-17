"""Manifest loader for new datasets and preprocessed benchmark subsets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

from ..base import BaseSequenceDataset
from ..sample import SequenceSample, depth_sequence_to_world_points, invert_se3
from ..sampling import select_frame_indices


def _load_manifest(path: Path) -> list[dict]:
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    payload = json.loads(path.read_text())
    return payload["sequences"] if isinstance(payload, dict) else payload


def _resolve(base: Path, value: str | None) -> Path | None:
    if value is None:
        return None
    path = Path(value)
    return path if path.is_absolute() else base / path


def _load_array(path: Path | None, default_shape: tuple[int, ...], default_value: float = 0.0) -> np.ndarray:
    if path is None:
        return np.full(default_shape, default_value, dtype=np.float32)
    return np.load(path).astype(np.float32)


def _load_sequence(base: Path, spec: dict, *, num_frames, frame_stride, sampling_strategy, max_candidate_frames) -> SequenceSample:
    frames = spec["frames"]
    indices = select_frame_indices(
        len(frames),
        num_frames=num_frames,
        frame_stride=frame_stride,
        sampling_strategy=sampling_strategy,
        max_candidate_frames=max_candidate_frames,
    )
    rgb, depth, valid, intr, c2w, paths = [], [], [], [], [], []
    for idx in indices:
        frame = frames[int(idx)]
        rgb_path = _resolve(base, frame["rgb"])
        image = np.asarray(Image.open(rgb_path).convert("RGB"), dtype=np.uint8)
        h, w = image.shape[:2]
        depth_i = _load_array(_resolve(base, frame.get("depth")), (h, w), 0.0)
        valid_i = _load_array(_resolve(base, frame.get("valid_mask")), (h, w), 1.0).astype(bool) & (depth_i > 0)
        intr_i = _load_array(_resolve(base, frame.get("intrinsics")), (3, 3))
        c2w_i = _load_array(_resolve(base, frame.get("c2w")), (4, 4))
        rgb.append(image)
        depth.append(depth_i)
        valid.append(valid_i)
        intr.append(intr_i)
        c2w.append(c2w_i)
        paths.append(str(rgb_path))
    depth_nhw = np.stack(depth).astype(np.float32)
    intr_n33 = np.stack(intr).astype(np.float32)
    c2w_n44 = np.stack(c2w).astype(np.float32)
    return SequenceSample(
        sequence_id=str(spec["sequence_id"]),
        image_paths=paths,
        rgb_nhwc=np.stack(rgb),
        depth_gt_nhw=depth_nhw,
        depth_valid_mask_nhw=np.stack(valid).astype(bool),
        intrinsics_n33=intr_n33,
        extrinsics_c2w_n44=c2w_n44,
        extrinsics_w2c_n44=invert_se3(c2w_n44),
        pointmap_world_nhw3=depth_sequence_to_world_points(depth_nhw, intr_n33, c2w_n44),
    )


def iter_manifest_sequences(
    *,
    root: str | None = None,
    scenes: list[str] | tuple[str, ...] | None = None,
    sequence_ids: list[str] | tuple[str, ...] | None = None,
    num_frames: int | None = None,
    frame_stride: int = 1,
    sampling_strategy: str = "head",
    max_candidate_frames: int | None = None,
    max_sequences: int | None = None,
) -> Iterable[SequenceSample]:
    yield from ManifestDataset(
        root=root,
        scenes=scenes,
        sequence_ids=sequence_ids,
        num_frames=num_frames,
        frame_stride=frame_stride,
        sampling_strategy=sampling_strategy,
        max_candidate_frames=max_candidate_frames,
        max_sequences=max_sequences,
    )


class ManifestDataset(BaseSequenceDataset):
    default_root = "manifest.json"

    @property
    def manifest_path(self) -> Path:
        return self.root_path

    @property
    def base_dir(self) -> Path:
        return self.manifest_path.parent

    def iter_sequence_specs(self) -> Iterable[dict]:
        wanted = None if self.sequence_ids is None else {str(item) for item in self.sequence_ids}
        specs = [
            spec
            for spec in _load_manifest(self.manifest_path)
            if wanted is None or str(spec["sequence_id"]) in wanted
        ]
        return specs[: int(self.max_sequences)] if self.max_sequences is not None else specs

    def load_sequence(self, spec: dict) -> SequenceSample:
        return _load_sequence(
            self.base_dir,
            spec,
            **self.frame_sampling_kwargs(),
        )
