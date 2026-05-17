"""KITTI depth-selection loader grouped into drive/camera pseudo-sequences."""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

from ..base import BaseSequenceDataset
from ..common import make_sample, read_rgb
from ..sampling import select_frame_indices

DEFAULT_ROOT = "/wly/data/kitti"
DEPTH_SCALE = 256.0
PATTERN = re.compile(r"(?P<drive>.+_drive_\d+_sync)_image_(?P<frame>\d+)_(?P<cam>image_\d+)\.png")


def _split_root(root: Path, split: str | None) -> Path:
    if (root / "image").exists():
        return root
    split_name = split or "val_selection_cropped"
    return root / "depth_selection" / split_name


def _parse_name(path: Path) -> tuple[str, int, str]:
    match = PATTERN.match(path.name)
    if match is None:
        raise ValueError(f"Unexpected KITTI depth-selection filename: {path.name}")
    return match.group("drive"), int(match.group("frame")), match.group("cam")


def _groups(root: Path, sequence_ids, max_sequences) -> list[tuple[str, list[Path]]]:
    grouped: dict[str, list[Path]] = defaultdict(list)
    for image_path in sorted((root / "image").glob("*.png")):
        drive, _, cam = _parse_name(image_path)
        grouped[f"{drive}/{cam}"].append(image_path)
    wanted = None if sequence_ids is None else {str(item) for item in sequence_ids}
    items = [(key, sorted(paths, key=lambda p: _parse_name(p)[1])) for key, paths in sorted(grouped.items())]
    items = [(key, paths) for key, paths in items if wanted is None or key in wanted or key.split("/")[0] in wanted]
    return items[: int(max_sequences)] if max_sequences is not None else items


def _depth_path(root: Path, image_path: Path) -> Path:
    drive, frame, cam = _parse_name(image_path)
    return root / "groundtruth_depth" / f"{drive}_groundtruth_depth_{frame:010d}_{cam}.png"


def _intrinsics_path(root: Path, image_path: Path) -> Path:
    return root / "intrinsics" / f"{image_path.stem}.txt"


def _load_depth(path: Path) -> tuple[np.ndarray, np.ndarray]:
    raw = np.asarray(Image.open(path), dtype=np.uint16)
    depth = raw.astype(np.float32) / DEPTH_SCALE
    valid = raw > 0
    depth[~valid] = 0.0
    return depth, valid


def _load_sequence(root: Path, sequence_id: str, files: list[Path], *, num_frames, frame_stride, sampling_strategy, max_candidate_frames):
    indices = select_frame_indices(
        len(files),
        num_frames=num_frames,
        frame_stride=frame_stride,
        sampling_strategy=sampling_strategy,
        max_candidate_frames=max_candidate_frames,
    )
    rgb, depth, valid, intr, w2c, paths = [], [], [], [], [], []
    eye = np.eye(4, dtype=np.float32)
    for idx in indices:
        image_path = files[int(idx)]
        depth_i, valid_i = _load_depth(_depth_path(root, image_path))
        rgb_i = read_rgb(image_path)
        intr_i = np.loadtxt(_intrinsics_path(root, image_path), dtype=np.float32).reshape(3, 3)
        rgb.append(rgb_i)
        depth.append(depth_i)
        valid.append(valid_i)
        intr.append(intr_i)
        w2c.append(eye)
        paths.append(str(image_path))
    return make_sample(
        sequence_id=sequence_id,
        image_paths=paths,
        rgb=rgb,
        depth=depth,
        valid=valid,
        intrinsics=intr,
        w2c=w2c,
        pointmap=True,
    )


def iter_kitti_depth_sequences(
    *,
    root: str | None = None,
    scenes: list[str] | tuple[str, ...] | None = None,
    sequence_ids: list[str] | tuple[str, ...] | None = None,
    num_frames: int | None = None,
    frame_stride: int = 1,
    sampling_strategy: str = "head",
    max_candidate_frames: int | None = None,
    max_sequences: int | None = None,
    split: str | None = None,
) -> Iterable:
    yield from KITTIDepthDataset(
        root=root,
        scenes=scenes,
        sequence_ids=sequence_ids,
        num_frames=num_frames,
        frame_stride=frame_stride,
        sampling_strategy=sampling_strategy,
        max_candidate_frames=max_candidate_frames,
        max_sequences=max_sequences,
        split=split,
    )


class KITTIDepthDataset(BaseSequenceDataset):
    default_root = DEFAULT_ROOT

    @property
    def split_root(self) -> Path:
        return _split_root(self.root_path, self.split)

    def iter_sequence_specs(self) -> Iterable[tuple[str, list[Path]]]:
        return _groups(self.split_root, self.sequence_ids, self.max_sequences)

    def load_sequence(self, spec: tuple[str, list[Path]]):
        sequence_id, files = spec
        return _load_sequence(
            self.split_root,
            sequence_id,
            files,
            **self.frame_sampling_kwargs(),
        )
