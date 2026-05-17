"""Neural-RGBD sequence loader."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

from ..base import BaseSequenceDataset
from ..common import make_sample, numeric_id, read_rgb, resize_rgb_depth_intrinsics, scene_dirs
from ..sampling import select_frame_indices

DEFAULT_ROOT = "/wly/data/Neural-RGBD"
DEFAULT_IMAGE_WIDTH = 518
MAX_DEPTH_M = 10.0


def _read_poses(path: Path) -> np.ndarray:
    rows = np.loadtxt(path, dtype=np.float32)
    mats = rows.reshape(-1, 4, 4)
    # Reference loaders convert the provided OpenGL camera pose to OpenCV by
    # flipping the camera y/z axes before inversion.
    mats[:, :, 1:3] *= -1.0
    return mats.astype(np.float32)


def _intrinsics(scene_dir: Path, image_hw: tuple[int, int]) -> np.ndarray:
    focal_path = scene_dir / "focal.txt"
    focal = float(focal_path.read_text().strip()) if focal_path.exists() else 554.2562584220408
    h, w = image_hw
    return np.array([[focal, 0.0, w * 0.5], [0.0, focal, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float32)


def _load_depth(path: Path) -> tuple[np.ndarray, np.ndarray]:
    depth = np.asarray(Image.open(path), dtype=np.int32).astype(np.float32) / 1000.0
    valid = (depth > 1.0e-3) & (depth < MAX_DEPTH_M) & np.isfinite(depth)
    depth[~valid] = 0.0
    return depth, valid


def _load_sequence(
    scene_dir: Path,
    *,
    num_frames,
    frame_stride,
    sampling_strategy,
    max_candidate_frames,
    image_width,
):
    files = sorted((scene_dir / "images").glob("img*.png"), key=numeric_id)
    c2w_all = _read_poses(scene_dir / "poses.txt")
    n = min(len(files), c2w_all.shape[0])
    indices = select_frame_indices(
        n,
        num_frames=num_frames,
        frame_stride=frame_stride,
        sampling_strategy=sampling_strategy,
        max_candidate_frames=max_candidate_frames,
    )
    rgb, depth, valid, intr, w2c, paths = [], [], [], [], [], []
    for idx in indices:
        image_path = files[int(idx)]
        frame = numeric_id(image_path)
        rgb_i = read_rgb(image_path)
        depth_i, valid_i = _load_depth(scene_dir / "depth" / f"depth{frame}.png")
        if rgb_i.shape[:2] != depth_i.shape:
            rgb_i = np.asarray(Image.fromarray(rgb_i).resize((depth_i.shape[1], depth_i.shape[0])), dtype=np.uint8)
        intr_i = _intrinsics(scene_dir, depth_i.shape)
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
        w2c.append(np.linalg.inv(c2w_all[frame]).astype(np.float32))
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


def iter_neural_rgbd_sequences(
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
    yield from NeuralRGBDDataset(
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


class NeuralRGBDDataset(BaseSequenceDataset):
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
