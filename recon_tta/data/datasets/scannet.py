"""Raw ScanNet scans/scans_test sequence loader."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

from ..base import BaseSequenceDataset
from ..sample import SequenceSample, depth_sequence_to_world_points, invert_se3
from ..sampling import select_frame_indices

DEFAULT_ROOT = "/wly/data/ScanNet"
DEPTH_SCALE = 1000.0
TARGET_SIZE = (640, 480)  # width, height


def _scans_root(root: str | Path) -> Path:
    root = Path(root)
    if root.name in {"scans", "scans_test"}:
        return root
    if (root / "scans_test").exists():
        return root / "scans_test"
    if (root / "scans").exists():
        return root / "scans"
    return root


def _load_intrinsics(path: Path) -> np.ndarray:
    k = np.loadtxt(path, dtype=np.float32)
    return k[:3, :3] if k.shape == (4, 4) else k


def _scale_intrinsics(k: np.ndarray, src_size: tuple[int, int], dst_size: tuple[int, int]) -> np.ndarray:
    src_w, src_h = src_size
    dst_w, dst_h = dst_size
    out = k.astype(np.float32).copy()
    out[0, [0, 2]] *= dst_w / float(src_w)
    out[1, [1, 2]] *= dst_h / float(src_h)
    return out


def _frame_id(path: Path) -> int:
    return int(path.stem.replace(".color", "").split("-")[-1])


def _load_rgb(path: Path) -> tuple[np.ndarray, tuple[int, int]]:
    image = Image.open(path).convert("RGB")
    src_size = image.size
    image = image.resize(TARGET_SIZE, Image.Resampling.BICUBIC)
    return np.asarray(image, dtype=np.uint8), src_size


def _load_depth(path: Path) -> tuple[np.ndarray, np.ndarray]:
    raw = np.asarray(Image.open(path), dtype=np.uint16)
    depth = raw.astype(np.float32) / DEPTH_SCALE
    valid = raw > 0
    depth[~valid] = 0.0
    return depth, valid


def _scene_dirs(root: Path, scenes, max_sequences) -> list[Path]:
    dirs = sorted(path for path in root.iterdir() if path.is_dir())
    if scenes:
        wanted = {str(scene).lower() for scene in scenes}
        dirs = [path for path in dirs if path.name.lower() in wanted]
    return dirs[: int(max_sequences)] if max_sequences is not None else dirs


def _load_sequence(scene_dir: Path, *, num_frames, frame_stride, sampling_strategy, max_candidate_frames) -> SequenceSample:
    sensor_dir = scene_dir / "sensor_data"
    color_files = sorted(sensor_dir.glob("frame-*.color.jpg"), key=_frame_id)
    indices = select_frame_indices(
        len(color_files),
        num_frames=num_frames,
        frame_stride=frame_stride,
        sampling_strategy=sampling_strategy,
        max_candidate_frames=max_candidate_frames,
    )
    raw_k = _load_intrinsics(scene_dir / "intrinsic" / "intrinsic_color.txt")
    rgb, depth, valid, c2w, paths = [], [], [], [], []
    scaled_k = None
    for idx in indices:
        color_path = color_files[int(idx)]
        stem = color_path.name.replace(".color.jpg", "")
        rgb_i, src_size = _load_rgb(color_path)
        scaled_k = _scale_intrinsics(raw_k, src_size, TARGET_SIZE) if scaled_k is None else scaled_k
        depth_i, valid_i = _load_depth(sensor_dir / f"{stem}.depth.png")
        rgb.append(rgb_i)
        depth.append(depth_i)
        valid.append(valid_i)
        c2w.append(np.loadtxt(sensor_dir / f"{stem}.pose.txt", dtype=np.float32))
        paths.append(str(color_path))
    depth_nhw = np.stack(depth).astype(np.float32)
    c2w_n44 = np.stack(c2w).astype(np.float32)
    intr = np.repeat(scaled_k[None], len(paths), axis=0)
    return SequenceSample(
        sequence_id=scene_dir.name,
        image_paths=paths,
        rgb_nhwc=np.stack(rgb),
        depth_gt_nhw=depth_nhw,
        depth_valid_mask_nhw=np.stack(valid).astype(bool),
        intrinsics_n33=intr,
        extrinsics_c2w_n44=c2w_n44,
        extrinsics_w2c_n44=invert_se3(c2w_n44),
        pointmap_world_nhw3=depth_sequence_to_world_points(depth_nhw, intr, c2w_n44),
    )


def iter_scannet_sequences(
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
    yield from ScanNetDataset(
        root=root,
        scenes=scenes,
        sequence_ids=sequence_ids,
        num_frames=num_frames,
        frame_stride=frame_stride,
        sampling_strategy=sampling_strategy,
        max_candidate_frames=max_candidate_frames,
        max_sequences=max_sequences,
    )


class ScanNetDataset(BaseSequenceDataset):
    default_root = DEFAULT_ROOT

    def iter_sequence_specs(self) -> Iterable[Path]:
        scenes = self.sequence_ids if self.sequence_ids is not None and self.scenes is None else self.scenes
        return _scene_dirs(_scans_root(self.root_path), scenes, self.max_sequences)

    def load_sequence(self, spec: Path) -> SequenceSample:
        return _load_sequence(
            spec,
            **self.frame_sampling_kwargs(),
        )
