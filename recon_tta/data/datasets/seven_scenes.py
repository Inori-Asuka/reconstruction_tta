"""Minimal raw 7-Scenes sequence loader."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

from ..base import BaseSequenceDataset
from ..sample import SequenceSample, depth_sequence_to_world_points, invert_se3
from ..sampling import select_frame_indices

DEFAULT_ROOT = "/wly/data/7-scenes"
SCENES = ("chess", "fire", "heads", "office", "pumpkin", "redkitchen", "stairs")
DEPTH_SCALE = 1000.0
MAX_DEPTH_M = 10.0


def _intrinsics() -> np.ndarray:
    k = np.eye(3, dtype=np.float32)
    k[0, 0] = 525.0
    k[1, 1] = 525.0
    k[0, 2] = 320.0
    k[1, 2] = 240.0
    return k


def _test_sequences(scene_dir: Path) -> list[str]:
    split = scene_dir / "TestSplit.txt"
    if not split.exists():
        return []
    seqs = []
    for line in split.read_text().splitlines():
        line = line.strip()
        if line:
            seqs.append(f"seq-{int(line.replace('sequence', '')):02d}")
    return seqs


def _frame_id(path: Path) -> int:
    return int(path.stem.replace(".color", "").split("-")[-1])


def _load_depth(path: Path) -> tuple[np.ndarray, np.ndarray]:
    raw = np.asarray(Image.open(path), dtype=np.uint16)
    depth = raw.astype(np.float32) / DEPTH_SCALE
    valid = (raw > 0) & (depth < MAX_DEPTH_M)
    depth[~valid] = 0.0
    return depth, valid


def _iter_specs(root: Path, scenes, sequence_ids, max_sequences) -> list[tuple[str, str]]:
    wanted = None if sequence_ids is None else {str(item).lower() for item in sequence_ids}
    specs = []
    for scene in (list(scenes) if scenes else list(SCENES)):
        for seq in _test_sequences(root / scene):
            full = f"{scene}/{seq}".lower()
            if wanted is not None and seq.lower() not in wanted and full not in wanted:
                continue
            specs.append((scene, seq))
    return specs[: int(max_sequences)] if max_sequences is not None else specs


def _load_sequence(
    root: Path,
    scene: str,
    seq: str,
    *,
    num_frames,
    frame_stride,
    sampling_strategy,
    max_candidate_frames,
) -> SequenceSample:
    seq_dir = root / scene / seq
    color_files = sorted(seq_dir.glob("frame-*.color.png"), key=_frame_id)
    indices = select_frame_indices(
        len(color_files),
        num_frames=num_frames,
        frame_stride=frame_stride,
        sampling_strategy=sampling_strategy,
        max_candidate_frames=max_candidate_frames,
    )
    rgb, depth, valid, c2w, paths = [], [], [], [], []
    for idx in indices:
        color_path = color_files[int(idx)]
        stem = color_path.name.replace(".color.png", "")
        rgb.append(np.asarray(Image.open(color_path).convert("RGB"), dtype=np.uint8))
        depth_i, valid_i = _load_depth(seq_dir / f"{stem}.depth.png")
        depth.append(depth_i)
        valid.append(valid_i)
        c2w.append(np.loadtxt(seq_dir / f"{stem}.pose.txt", dtype=np.float32))
        paths.append(str(color_path))
    depth_nhw = np.stack(depth).astype(np.float32)
    c2w_n44 = np.stack(c2w).astype(np.float32)
    intr = np.repeat(_intrinsics()[None], len(paths), axis=0)
    pointmap = depth_sequence_to_world_points(depth_nhw, intr, c2w_n44)
    return SequenceSample(
        sequence_id=f"{scene}/{seq}",
        image_paths=paths,
        rgb_nhwc=np.stack(rgb),
        depth_gt_nhw=depth_nhw,
        depth_valid_mask_nhw=np.stack(valid).astype(bool),
        intrinsics_n33=intr,
        extrinsics_c2w_n44=c2w_n44,
        extrinsics_w2c_n44=invert_se3(c2w_n44),
        pointmap_world_nhw3=pointmap,
    )


def iter_7scenes_sequences(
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
    yield from SevenScenesDataset(
        root=root,
        scenes=scenes,
        sequence_ids=sequence_ids,
        num_frames=num_frames,
        frame_stride=frame_stride,
        sampling_strategy=sampling_strategy,
        max_candidate_frames=max_candidate_frames,
        max_sequences=max_sequences,
    )


class SevenScenesDataset(BaseSequenceDataset):
    default_root = DEFAULT_ROOT

    def iter_sequence_specs(self) -> Iterable[tuple[str, str]]:
        return _iter_specs(self.root_path, self.scenes, self.sequence_ids, self.max_sequences)

    def load_sequence(self, spec: tuple[str, str]) -> SequenceSample:
        scene, seq = spec
        return _load_sequence(
            self.root_path,
            scene,
            seq,
            **self.frame_sampling_kwargs(),
        )
