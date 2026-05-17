"""KITTI odometry loader with projected sparse LiDAR depth."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

from ..base import BaseSequenceDataset
from ..sample import SequenceSample, depth_sequence_to_world_points, invert_se3
from ..sampling import select_frame_indices

DEFAULT_ROOT = "/wly/data/KITTI/odometry"
MAX_DEPTH_M = 80.0


def _root(root: str | Path) -> Path:
    root = Path(root)
    if (root / "dataset" / "sequences").exists():
        return root / "dataset"
    if (root / "sequences").exists():
        return root
    return root / "odometry" / "dataset" if (root / "odometry" / "dataset").exists() else root


def _read_calib(path: Path) -> dict[str, np.ndarray]:
    data = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        key, value = line.split(":", 1)
        nums = np.fromstring(value, sep=" ", dtype=np.float32)
        if key.startswith("P"):
            data[key] = nums.reshape(3, 4)
        elif key == "Tr":
            mat = np.eye(4, dtype=np.float32)
            mat[:3, :] = nums.reshape(3, 4)
            data[key] = mat
    return data


def _read_poses(path: Path) -> np.ndarray:
    rows = np.loadtxt(path, dtype=np.float32)
    rows = rows[None] if rows.ndim == 1 else rows
    poses = np.tile(np.eye(4, dtype=np.float32)[None], (rows.shape[0], 1, 1))
    poses[:, :3, :] = rows.reshape(-1, 3, 4)
    return poses


def _frame_id(path: Path) -> int:
    return int(path.stem)


def _project_velodyne(path: Path, calib: dict[str, np.ndarray], image_hw: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    height, width = image_hw
    depth = np.zeros((height, width), dtype=np.float32)
    points = np.fromfile(path, dtype=np.float32).reshape(-1, 4)
    if points.size == 0:
        return depth, depth > 0
    points_h = np.ones((points.shape[0], 4), dtype=np.float32)
    points_h[:, :3] = points[:, :3]
    cam = (calib["Tr"] @ points_h.T).T
    cam = cam[cam[:, 2] > 0]
    proj = (calib["P2"] @ cam.T).T
    z = np.clip(proj[:, 2], 1.0e-6, None)
    u = np.round(proj[:, 0] / z).astype(np.int32)
    v = np.round(proj[:, 1] / z).astype(np.int32)
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height) & (cam[:, 2] < MAX_DEPTH_M)
    order = np.argsort(cam[inside, 2])[::-1]
    depth[v[inside][order], u[inside][order]] = cam[inside, 2][order]
    return depth, depth > 0


def _sequence_ids(dataset_root: Path, sequence_ids, max_sequences) -> list[str]:
    if sequence_ids:
        ids = [str(item).zfill(2) for item in sequence_ids]
    else:
        pose_ids = {path.stem for path in (dataset_root / "poses").glob("*.txt")}
        ids = [path.name for path in sorted((dataset_root / "sequences").iterdir()) if path.name in pose_ids]
    return ids[: int(max_sequences)] if max_sequences is not None else ids


def _load_sequence(root: Path, sequence_id: str, *, num_frames, frame_stride, sampling_strategy, max_candidate_frames) -> SequenceSample:
    seq_dir = root / "sequences" / sequence_id
    images = sorted((seq_dir / "image_2").glob("*.png"), key=_frame_id)
    indices = select_frame_indices(
        len(images),
        num_frames=num_frames,
        frame_stride=frame_stride,
        sampling_strategy=sampling_strategy,
        max_candidate_frames=max_candidate_frames,
    )
    calib = _read_calib(seq_dir / "calib.txt")
    poses = _read_poses(root / "poses" / f"{sequence_id}.txt")
    rgb, depth, valid, c2w, paths = [], [], [], [], []
    for idx in indices:
        image_path = images[int(idx)]
        frame = _frame_id(image_path)
        rgb_i = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
        depth_i, valid_i = _project_velodyne(seq_dir / "velodyne" / f"{frame:06d}.bin", calib, rgb_i.shape[:2])
        rgb.append(rgb_i)
        depth.append(depth_i)
        valid.append(valid_i)
        c2w.append(poses[frame])
        paths.append(str(image_path))
    depth_nhw = np.stack(depth).astype(np.float32)
    c2w_n44 = np.stack(c2w).astype(np.float32)
    intr = np.repeat(calib["P2"][:3, :3][None].astype(np.float32), len(paths), axis=0)
    return SequenceSample(
        sequence_id=sequence_id,
        image_paths=paths,
        rgb_nhwc=np.stack(rgb),
        depth_gt_nhw=depth_nhw,
        depth_valid_mask_nhw=np.stack(valid).astype(bool),
        intrinsics_n33=intr,
        extrinsics_c2w_n44=c2w_n44,
        extrinsics_w2c_n44=invert_se3(c2w_n44),
        pointmap_world_nhw3=depth_sequence_to_world_points(depth_nhw, intr, c2w_n44),
    )


def iter_kitti_odometry_sequences(
    *,
    root: str | None = None,
    sequence_ids: list[str] | tuple[str, ...] | None = None,
    num_frames: int | None = None,
    frame_stride: int = 1,
    sampling_strategy: str = "head",
    max_candidate_frames: int | None = None,
    max_sequences: int | None = None,
) -> Iterable[SequenceSample]:
    yield from KITTIOdometryDataset(
        root=root,
        sequence_ids=sequence_ids,
        num_frames=num_frames,
        frame_stride=frame_stride,
        sampling_strategy=sampling_strategy,
        max_candidate_frames=max_candidate_frames,
        max_sequences=max_sequences,
    )


class KITTIOdometryDataset(BaseSequenceDataset):
    default_root = DEFAULT_ROOT

    @property
    def dataset_root(self) -> Path:
        return _root(self.root_path)

    def iter_sequence_specs(self) -> Iterable[str]:
        return _sequence_ids(self.dataset_root, self.sequence_ids, self.max_sequences)

    def load_sequence(self, spec: str) -> SequenceSample:
        return _load_sequence(
            self.dataset_root,
            spec,
            **self.frame_sampling_kwargs(),
        )
