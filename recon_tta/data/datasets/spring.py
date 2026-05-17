"""Spring synthetic sequence loader with direct official-zip support."""

from __future__ import annotations

from io import BytesIO, StringIO
from pathlib import Path
from typing import Iterable
from zipfile import ZipFile

import numpy as np
from PIL import Image

from ..base import BaseSequenceDataset
from ..common import make_sample, read_rgb, resize_rgb_depth_intrinsics
from ..sampling import select_frame_indices

DEFAULT_ROOT = "/wly/data/Spring"
DEFAULT_IMAGE_WIDTH = 960
BASELINE_M = 0.065


def _read_dsp5(data: bytes) -> np.ndarray:
    try:
        import h5py
    except ImportError as exc:
        raise ImportError("Spring .dsp5 disparity requires h5py; install the environment file.") from exc
    with h5py.File(BytesIO(data), "r") as handle:
        return handle["disparity"][()].astype(np.float32)


def _camera(intr_row: np.ndarray, extr_row: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    intr = np.array(
        [[intr_row[0], 0.0, intr_row[2]], [0.0, intr_row[1], intr_row[3]], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    return intr, extr_row.reshape(4, 4).astype(np.float32)


def _ensure_rows(array: np.ndarray) -> np.ndarray:
    return array[None] if array.ndim == 1 else array


def _spring_member(split: str, seq: str, rel: str) -> str:
    return f"spring/{split}/{seq}/{rel}"


def _read_array_text(path: Path, zip_file: ZipFile | None, member: str) -> np.ndarray:
    if path.exists():
        return np.loadtxt(path, dtype=np.float32)
    if zip_file is None:
        raise FileNotFoundError(path)
    return np.loadtxt(StringIO(zip_file.read(member).decode()), dtype=np.float32)


def _depth_from_disp(disp: np.ndarray, fx: float, image_hw: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    if disp.shape[0] == image_hw[0] * 2 and disp.shape[1] == image_hw[1] * 2:
        disp = disp[::2, ::2]
    valid = np.isfinite(disp) & (disp > 1.0e-4)
    depth = np.zeros_like(disp, dtype=np.float32)
    depth[valid] = float(fx) * BASELINE_M / disp[valid]
    return depth, valid


def _zip_sequences(root: Path, split: str) -> list[str]:
    with ZipFile(root / f"{split}_cam_data.zip") as cam_zip:
        seqs = {
            name.split("/")[2]
            for name in cam_zip.namelist()
            if name.startswith(f"spring/{split}/") and name.endswith("/cam_data/intrinsics.txt")
        }
    return sorted(seqs)


def _load_zip_sequence(
    root: Path,
    split: str,
    seq: str,
    *,
    num_frames,
    frame_stride,
    sampling_strategy,
    max_candidate_frames,
    image_width,
):
    with (
        ZipFile(root / f"{split}_frame_left.zip") as image_zip,
        ZipFile(root / f"{split}_disp1_left.zip") as disp_zip,
        ZipFile(root / f"{split}_cam_data.zip") as cam_zip,
    ):
        prefix = f"spring/{split}/{seq}"
        intr_rows = np.loadtxt(
            StringIO(cam_zip.read(f"{prefix}/cam_data/intrinsics.txt").decode()),
            dtype=np.float32,
        )
        extr_rows = np.loadtxt(
            StringIO(cam_zip.read(f"{prefix}/cam_data/extrinsics.txt").decode()),
            dtype=np.float32,
        )
        intr_rows = _ensure_rows(intr_rows)
        extr_rows = _ensure_rows(extr_rows)
        image_rel = f"{prefix}/frame_left/frame_left_{{:04d}}.png"
        disp_rel = f"{prefix}/disp1_left/disp1_left_{{:04d}}.dsp5"
        return _load_rows(
            seq,
            intr_rows,
            extr_rows,
            lambda i: np.asarray(Image.open(BytesIO(image_zip.read(image_rel.format(i + 1)))).convert("RGB")),
            lambda i: disp_zip.read(disp_rel.format(i + 1)),
            lambda i: f"zip://{root}/{split}_frame_left.zip!{image_rel.format(i + 1)}",
            num_frames=num_frames,
            frame_stride=frame_stride,
            sampling_strategy=sampling_strategy,
            max_candidate_frames=max_candidate_frames,
            image_width=image_width,
        )


def _load_rows(
    sequence_id: str,
    intr_rows: np.ndarray,
    extr_rows: np.ndarray,
    rgb_at,
    dsp_at,
    path_at,
    *,
    num_frames,
    frame_stride,
    sampling_strategy,
    max_candidate_frames,
    image_width,
):
    indices = select_frame_indices(
        min(len(intr_rows), len(extr_rows)),
        num_frames=num_frames,
        frame_stride=frame_stride,
        sampling_strategy=sampling_strategy,
        max_candidate_frames=max_candidate_frames,
    )
    rgb, depth, valid, intr, w2c, paths = [], [], [], [], [], []
    for idx in indices:
        i = int(idx)
        rgb_i = rgb_at(i)
        intr_i, w2c_i = _camera(intr_rows[i], extr_rows[i])
        depth_i, valid_i = _depth_from_disp(_read_dsp5(dsp_at(i)), intr_i[0, 0], rgb_i.shape[:2])
        rgb_i, depth_i, valid_i, intr_i = resize_rgb_depth_intrinsics(
            rgb_i,
            depth_i,
            valid_i,
            intr_i,
            image_width=image_width or DEFAULT_IMAGE_WIDTH,
        )
        rgb.append(rgb_i.astype(np.uint8))
        depth.append(depth_i)
        valid.append(valid_i)
        intr.append(intr_i)
        w2c.append(w2c_i)
        paths.append(path_at(i))
    return make_sample(
        sequence_id=sequence_id,
        image_paths=paths,
        rgb=rgb,
        depth=depth,
        valid=valid,
        intrinsics=intr,
        w2c=w2c,
    )


def _extracted_root(root: Path, split: str) -> Path | None:
    for candidate in (root / "spring" / split, root / split, root):
        if (candidate / "0001" / "frame_left").exists() or any(candidate.glob("*/frame_left")):
            return candidate
    return None


def _load_extracted_sequence(
    root: Path,
    base: Path,
    split: str,
    seq: str,
    *,
    num_frames,
    frame_stride,
    sampling_strategy,
    max_candidate_frames,
    image_width,
):
    seq_dir = base / seq
    cam_zip = None
    image_zip = None
    disp_zip = None
    try:
        intr_path = seq_dir / "cam_data" / "intrinsics.txt"
        extr_path = seq_dir / "cam_data" / "extrinsics.txt"
        if not intr_path.exists() or not extr_path.exists():
            cam_zip = ZipFile(root / f"{split}_cam_data.zip")
        intr_rows = _ensure_rows(_read_array_text(intr_path, cam_zip, _spring_member(split, seq, "cam_data/intrinsics.txt")))
        extr_rows = _ensure_rows(_read_array_text(extr_path, cam_zip, _spring_member(split, seq, "cam_data/extrinsics.txt")))

        def rgb_at(i):
            rel = f"frame_left/frame_left_{i + 1:04d}.png"
            path = seq_dir / rel
            if path.exists():
                return read_rgb(path)
            nonlocal image_zip
            if image_zip is None:
                image_zip = ZipFile(root / f"{split}_frame_left.zip")
            return np.asarray(Image.open(BytesIO(image_zip.read(_spring_member(split, seq, rel)))).convert("RGB"))

        def dsp_at(i):
            rel = f"disp1_left/disp1_left_{i + 1:04d}.dsp5"
            path = seq_dir / rel
            if path.exists():
                return path.read_bytes()
            nonlocal disp_zip
            if disp_zip is None:
                disp_zip = ZipFile(root / f"{split}_disp1_left.zip")
            return disp_zip.read(_spring_member(split, seq, rel))

        def path_at(i):
            rel = f"frame_left/frame_left_{i + 1:04d}.png"
            path = seq_dir / rel
            if path.exists():
                return str(path)
            return f"zip://{root}/{split}_frame_left.zip!{_spring_member(split, seq, rel)}"

        return _load_rows(
            seq,
            intr_rows,
            extr_rows,
            rgb_at,
            dsp_at,
            path_at,
            num_frames=num_frames,
            frame_stride=frame_stride,
            sampling_strategy=sampling_strategy,
            max_candidate_frames=max_candidate_frames,
            image_width=image_width,
        )
    finally:
        for handle in (cam_zip, image_zip, disp_zip):
            if handle is not None:
                handle.close()


def iter_spring_sequences(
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
    image_width: int | None = None,
) -> Iterable:
    yield from SpringDataset(
        root=root,
        scenes=scenes,
        sequence_ids=sequence_ids,
        num_frames=num_frames,
        frame_stride=frame_stride,
        sampling_strategy=sampling_strategy,
        max_candidate_frames=max_candidate_frames,
        max_sequences=max_sequences,
        split=split,
        image_width=image_width,
    )


class SpringDataset(BaseSequenceDataset):
    default_root = DEFAULT_ROOT

    @property
    def split_name(self) -> str:
        return self.split or "train"

    def iter_sequence_specs(self) -> Iterable[tuple[str, Path | None, str]]:
        wanted = set(self.scenes or self.sequence_ids or [])
        base = _extracted_root(self.root_path, self.split_name)
        if base is not None:
            seqs = sorted(path.name for path in base.iterdir() if (path / "frame_left").exists())
            mode = "extracted"
        else:
            seqs = _zip_sequences(self.root_path, self.split_name)
            mode = "zip"
        if wanted:
            seqs = [seq for seq in seqs if seq in {str(item) for item in wanted}]
        seqs = seqs[: int(self.max_sequences)] if self.max_sequences is not None else seqs
        for seq in seqs:
            yield mode, base, seq

    def load_sequence(self, spec: tuple[str, Path | None, str]):
        mode, base, seq = spec
        if mode == "extracted":
            if base is None:
                raise ValueError("Extracted Spring sequence spec is missing its base path")
            return _load_extracted_sequence(
                self.root_path,
                base,
                self.split_name,
                seq,
                **self.frame_sampling_kwargs(),
                image_width=self.image_width,
            )
        return _load_zip_sequence(
            self.root_path,
            self.split_name,
            seq,
            **self.frame_sampling_kwargs(),
            image_width=self.image_width,
        )
