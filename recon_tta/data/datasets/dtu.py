"""DTU MVSNet-style sequence loader."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

from ..base import BaseSequenceDataset
from ..common import make_sample, numeric_id, read_rgb, resize_rgb_depth_intrinsics, scene_dirs
from ..sampling import select_frame_indices

DEFAULT_ROOT = "/wly/data/DTU"
DEFAULT_IMAGE_WIDTH = 518


def read_mvsnet_camera(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return OpenCV intrinsics and world-to-camera extrinsic from MVSNet text."""
    words = path.read_text().split()
    w2c = np.eye(4, dtype=np.float32)
    intr = np.eye(3, dtype=np.float32)
    for i in range(4):
        for j in range(4):
            w2c[i, j] = float(words[1 + 4 * i + j])
    for i in range(3):
        for j in range(3):
            intr[i, j] = float(words[18 + 3 * i + j])
    return intr, w2c


def _load_mask(path: Path, shape_hw: tuple[int, int]) -> np.ndarray:
    if not path.exists():
        return np.ones(shape_hw, dtype=bool)
    mask = np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
    if mask.shape != shape_hw:
        mask = np.asarray(Image.fromarray(mask).resize((shape_hw[1], shape_hw[0]), Image.Resampling.NEAREST))
    return mask > 127


def _load_sequence(
    scene_dir: Path,
    *,
    num_frames,
    frame_stride,
    sampling_strategy,
    max_candidate_frames,
    image_width,
):
    files = sorted((scene_dir / "images").glob("*.jpg"), key=numeric_id)
    indices = select_frame_indices(
        len(files),
        num_frames=num_frames,
        frame_stride=frame_stride,
        sampling_strategy=sampling_strategy,
        max_candidate_frames=max_candidate_frames,
    )
    rgb, depth, valid, intr, w2c, paths = [], [], [], [], [], []
    for idx in indices:
        image_path = files[int(idx)]
        frame = image_path.stem
        depth_i = np.nan_to_num(np.load(scene_dir / "depths" / f"{frame}.npy").astype(np.float32), 0.0)
        valid_i = (depth_i > 0) & _load_mask(scene_dir / "binary_masks" / f"{frame}.png", depth_i.shape)
        rgb_i = read_rgb(image_path)
        if rgb_i.shape[:2] != depth_i.shape:
            rgb_i = np.asarray(Image.fromarray(rgb_i).resize((depth_i.shape[1], depth_i.shape[0])), dtype=np.uint8)
        intr_i, w2c_i = read_mvsnet_camera(scene_dir / "cams" / f"{frame}_cam.txt")
        rgb_i, depth_i, valid_i, intr_i = resize_rgb_depth_intrinsics(
            rgb_i,
            depth_i,
            valid_i,
            intr_i,
            image_width=image_width or DEFAULT_IMAGE_WIDTH,
        )
        rgb.append(rgb_i)
        depth.append(depth_i)
        valid.append(valid_i)
        intr.append(intr_i)
        w2c.append(w2c_i)
        paths.append(str(image_path))
    return make_sample(
        sequence_id=scene_dir.name,
        image_paths=paths,
        rgb=rgb,
        depth=depth,
        valid=valid,
        intrinsics=intr,
        w2c=w2c,
    )


def iter_dtu_sequences(
    *,
    root: str | None = None,
    scenes: list[str] | tuple[str, ...] | None = None,
    sequence_ids: list[str] | tuple[str, ...] | None = None,
    num_frames: int | None = None,
    frame_stride: int = 1,
    sampling_strategy: str = "head",
    max_candidate_frames: int | None = None,
    max_sequences: int | None = None,
    image_width: int | None = None,
) -> Iterable:
    yield from DTUDataset(
        root=root,
        scenes=scenes,
        sequence_ids=sequence_ids,
        num_frames=num_frames,
        frame_stride=frame_stride,
        sampling_strategy=sampling_strategy,
        max_candidate_frames=max_candidate_frames,
        max_sequences=max_sequences,
        image_width=image_width,
    )


class DTUDataset(BaseSequenceDataset):
    default_root = DEFAULT_ROOT

    def iter_sequence_specs(self) -> Iterable[Path]:
        scenes = self.sequence_ids if self.sequence_ids is not None and self.scenes is None else self.scenes
        return scene_dirs(self.root_path, scenes, self.max_sequences)

    def load_sequence(self, spec: Path):
        return _load_sequence(
            spec,
            **self.frame_sampling_kwargs(),
            image_width=self.image_width,
        )
