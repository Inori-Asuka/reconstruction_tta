"""Virtual KITTI 1.3.1 loader."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

from ..base import BaseSequenceDataset
from ..sample import SequenceSample, depth_sequence_to_world_points, invert_se3
from ..sampling import select_frame_indices

DEFAULT_ROOT = "/wly/data/Virtual_KITTI"
INTRINSICS = np.array([[725.0, 0.0, 620.5], [0.0, 725.0, 187.0], [0.0, 0.0, 1.0]], dtype=np.float32)
MAX_DEPTH_M = 80.0


def _frame_id(path: Path) -> int:
    return int(path.stem)


def _parse_sequence_id(value: str) -> tuple[str, str]:
    value = str(value)
    if "/" in value:
        return tuple(value.split("/", 1))
    if "_" in value:
        return tuple(value.split("_", 1))
    return value, "clone"


def _specs(root: Path, scenes, sequence_ids, max_sequences) -> list[tuple[str, str]]:
    if sequence_ids:
        specs = [_parse_sequence_id(item) for item in sequence_ids]
    else:
        rgb_root = root / "vkitti_1.3.1_rgb"
        worlds = list(scenes) if scenes else sorted(path.name for path in rgb_root.iterdir() if path.is_dir())
        specs = []
        for world in worlds:
            world_dir = rgb_root / world
            variations = ["clone"] if (world_dir / "clone").exists() else sorted(path.name for path in world_dir.iterdir())
            specs.extend((world, variation) for variation in variations)
    return specs[: int(max_sequences)] if max_sequences is not None else specs


def _read_extrinsics(path: Path) -> dict[int, np.ndarray]:
    rows = np.genfromtxt(path, dtype=np.float32, skip_header=1)
    rows = rows[None] if rows.ndim == 1 else rows
    return {int(row[0]): row[1:].reshape(4, 4).astype(np.float32) for row in rows}


def _load_depth(path: Path) -> tuple[np.ndarray, np.ndarray]:
    depth = np.asarray(Image.open(path), dtype=np.uint16).astype(np.float32) / 100.0
    valid = (depth > 0.0) & (depth < MAX_DEPTH_M)
    depth[~valid] = 0.0
    return depth, valid


def _load_sequence(root: Path, world: str, variation: str, *, num_frames, frame_stride, sampling_strategy, max_candidate_frames):
    rgb_dir = root / "vkitti_1.3.1_rgb" / world / variation
    depth_dir = root / "vkitti_1.3.1_depthgt" / world / variation
    image_files = sorted(rgb_dir.glob("*.png"), key=_frame_id)
    indices = select_frame_indices(
        len(image_files),
        num_frames=num_frames,
        frame_stride=frame_stride,
        sampling_strategy=sampling_strategy,
        max_candidate_frames=max_candidate_frames,
    )
    w2c_by_frame = _read_extrinsics(root / "vkitti_1.3.1_extrinsicsgt" / f"{world}_{variation}.txt")
    rgb, depth, valid, w2c, paths = [], [], [], [], []
    for idx in indices:
        image_path = image_files[int(idx)]
        frame = _frame_id(image_path)
        depth_i, valid_i = _load_depth(depth_dir / f"{frame:05d}.png")
        rgb.append(np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8))
        depth.append(depth_i)
        valid.append(valid_i)
        w2c.append(w2c_by_frame[frame])
        paths.append(str(image_path))
    depth_nhw = np.stack(depth).astype(np.float32)
    w2c_n44 = np.stack(w2c).astype(np.float32)
    c2w_n44 = invert_se3(w2c_n44)
    intr = np.repeat(INTRINSICS[None], len(paths), axis=0)
    return SequenceSample(
        sequence_id=f"{world}/{variation}",
        image_paths=paths,
        rgb_nhwc=np.stack(rgb),
        depth_gt_nhw=depth_nhw,
        depth_valid_mask_nhw=np.stack(valid).astype(bool),
        intrinsics_n33=intr,
        extrinsics_c2w_n44=c2w_n44,
        extrinsics_w2c_n44=w2c_n44,
        pointmap_world_nhw3=depth_sequence_to_world_points(depth_nhw, intr, c2w_n44),
    )


def iter_virtual_kitti_sequences(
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
    yield from VirtualKITTIDataset(
        root=root,
        scenes=scenes,
        sequence_ids=sequence_ids,
        num_frames=num_frames,
        frame_stride=frame_stride,
        sampling_strategy=sampling_strategy,
        max_candidate_frames=max_candidate_frames,
        max_sequences=max_sequences,
    )


class VirtualKITTIDataset(BaseSequenceDataset):
    default_root = DEFAULT_ROOT

    def iter_sequence_specs(self) -> Iterable[tuple[str, str]]:
        return _specs(self.root_path, self.scenes, self.sequence_ids, self.max_sequences)

    def load_sequence(self, spec: tuple[str, str]) -> SequenceSample:
        world, variation = spec
        return _load_sequence(
            self.root_path,
            world,
            variation,
            **self.frame_sampling_kwargs(),
        )
