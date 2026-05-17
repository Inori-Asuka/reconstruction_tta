"""ETH3D multi-view loader for custom-undistorted images."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np

from ..base import BaseSequenceDataset
from ..common import make_sample, read_rgb, resize_rgb_depth_intrinsics, scene_dirs
from ..sampling import select_frame_indices

DEFAULT_ROOT = "/wly/data/ETH3D"
DEFAULT_IMAGE_WIDTH = 518
DEPTH_EPS = 1.0e-4


def _as_w2c(matrix: np.ndarray) -> np.ndarray:
    out = np.eye(4, dtype=np.float32)
    out[: matrix.shape[0], : matrix.shape[1]] = matrix.astype(np.float32)
    return out


def _frame_files(scene_dir: Path) -> list[Path]:
    image_dir = scene_dir / "images" / "custom_undistorted"
    depth_dir = scene_dir / "ground_truth_depth" / "custom_undistorted"
    cam_dir = scene_dir / "custom_undistorted_cam"
    files = sorted(image_dir.glob("*.JPG")) + sorted(image_dir.glob("*.jpg"))
    return [path for path in files if (depth_dir / path.name).exists() and (cam_dir / f"{path.stem}.npz").exists()]


def _read_depth(path: Path, image_hw: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    depth = np.fromfile(path, dtype=np.float32).reshape(image_hw)
    valid = np.isfinite(depth) & (depth > DEPTH_EPS)
    depth = np.nan_to_num(depth.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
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
    files = _frame_files(scene_dir)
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
        rgb_i = read_rgb(image_path)
        depth_i, valid_i = _read_depth(
            scene_dir / "ground_truth_depth" / "custom_undistorted" / image_path.name,
            rgb_i.shape[:2],
        )
        cam = np.load(scene_dir / "custom_undistorted_cam" / f"{image_path.stem}.npz")
        rgb_i, depth_i, valid_i, intr_i = resize_rgb_depth_intrinsics(
            rgb_i,
            depth_i,
            valid_i,
            cam["intrinsics"],
            image_width=image_width or DEFAULT_IMAGE_WIDTH,
        )
        rgb.append(rgb_i)
        depth.append(depth_i)
        valid.append(valid_i)
        intr.append(intr_i)
        w2c.append(_as_w2c(cam["extrinsics"]))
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


def iter_eth3d_sequences(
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
    yield from ETH3DDataset(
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


class ETH3DDataset(BaseSequenceDataset):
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
