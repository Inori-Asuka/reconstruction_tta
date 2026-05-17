"""CO3Dv2 loader for official extracted folders or category zip shards."""

from __future__ import annotations

import gzip
import json
from io import BytesIO
from pathlib import Path
from typing import Callable, Iterable
from zipfile import BadZipFile, ZipFile

import numpy as np
from PIL import Image

from ..base import BaseSequenceDataset
from ..common import make_sample, resize_rgb_depth_intrinsics
from ..sampling import select_frame_indices

DEFAULT_ROOT = "/wly/data/Co3Dv2"
DEFAULT_IMAGE_WIDTH = 518


def _wanted(value: str, scenes) -> bool:
    return scenes is None or value.lower() in {str(scene).lower() for scene in scenes}


def _sources(root: Path, scenes) -> Iterable[tuple[str, Path, str]]:
    for category_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        if (category_dir / "frame_annotations.jgz").exists() and _wanted(category_dir.name, scenes):
            yield "dir", category_dir, category_dir.name
    for archive in sorted(root.glob("*.zip")):
        try:
            with ZipFile(archive) as zf:
                anns = [name for name in zf.namelist() if name.endswith("/frame_annotations.jgz")]
        except BadZipFile:
            continue
        for ann in anns:
            category = ann.split("/", 1)[0]
            if _wanted(category, scenes):
                yield "zip", archive, category


def _reader(kind: str, path: Path, category: str) -> Callable[[str], bytes]:
    if kind == "dir":
        return lambda rel: (path / rel.split("/", 1)[1]).read_bytes()
    zf = ZipFile(path)

    def read(rel: str) -> bytes:
        return zf.read(rel)

    read.close = zf.close  # type: ignore[attr-defined]
    return read


def _annotations(read: Callable[[str], bytes], category: str) -> dict[str, list[dict]]:
    payload = gzip.GzipFile(fileobj=BytesIO(read(f"{category}/frame_annotations.jgz"))).read()
    grouped: dict[str, list[dict]] = {}
    for frame in json.loads(payload):
        grouped.setdefault(frame["sequence_name"], []).append(frame)
    for frames in grouped.values():
        frames.sort(key=lambda item: int(item["frame_number"]))
    return grouped


def _sequence_allowed(category: str, sequence: str, sequence_ids) -> bool:
    if sequence_ids is None:
        return True
    wanted = {str(item) for item in sequence_ids}
    return sequence in wanted or f"{category}/{sequence}" in wanted


def _read_image(read: Callable[[str], bytes], rel: str) -> np.ndarray:
    return np.asarray(Image.open(BytesIO(read(rel))).convert("RGB"), dtype=np.uint8)


def _read_depth(read: Callable[[str], bytes], ann: dict) -> tuple[np.ndarray, np.ndarray]:
    rel = ann["depth"]["path"]
    raw = np.asarray(Image.open(BytesIO(read(rel))), dtype=np.uint16)
    depth = np.frombuffer(raw.tobytes(), dtype=np.float16).astype(np.float32).reshape(raw.shape)
    depth *= float(ann["depth"].get("scale_adjustment", 1.0))
    valid = np.isfinite(depth) & (depth > 1.0e-4)
    mask_rel = ann["depth"].get("mask_path")
    if mask_rel:
        mask = np.asarray(Image.open(BytesIO(read(mask_rel))).convert("L"), dtype=np.uint8)
        valid &= mask > 127
    depth[~valid] = 0.0
    return depth, valid


def _camera_from_viewpoint(viewpoint: dict, image_size_hw: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Convert CO3D/PyTorch3D NDC camera annotations to OpenCV w2c and K."""
    r = np.asarray(viewpoint["R"], dtype=np.float32).copy()
    t = np.asarray(viewpoint["T"], dtype=np.float32).copy()
    focal = np.asarray(viewpoint["focal_length"], dtype=np.float32)
    pp = np.asarray(viewpoint["principal_point"], dtype=np.float32)
    t[:2] *= -1.0
    r[:, :2] *= -1.0
    w2c = np.eye(4, dtype=np.float32)
    w2c[:3, :3] = r.T
    w2c[:3, 3] = t

    wh = np.array([image_size_hw[1], image_size_hw[0]], dtype=np.float32)
    scale = float(np.min(wh) * 0.5)
    center = wh * 0.5
    principal = -pp * scale + center
    focal_px = focal * scale
    intr = np.array(
        [[focal_px[0], 0.0, principal[0]], [0.0, focal_px[1], principal[1]], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    return intr, w2c


def _load_sequence(
    read: Callable[[str], bytes],
    category: str,
    sequence: str,
    frames: list[dict],
    *,
    num_frames,
    frame_stride,
    sampling_strategy,
    max_candidate_frames,
    image_width,
):
    indices = select_frame_indices(
        len(frames),
        num_frames=num_frames,
        frame_stride=frame_stride,
        sampling_strategy=sampling_strategy,
        max_candidate_frames=max_candidate_frames,
    )
    rgb, depth, valid, intr, w2c, paths = [], [], [], [], [], []
    for idx in indices:
        ann = frames[int(idx)]
        rgb_i = _read_image(read, ann["image"]["path"])
        depth_i, valid_i = _read_depth(read, ann)
        intr_i, w2c_i = _camera_from_viewpoint(ann["viewpoint"], ann["image"]["size"])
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
        paths.append(f"co3d://{ann['image']['path']}")
    return make_sample(
        sequence_id=f"{category}/{sequence}",
        image_paths=paths,
        rgb=rgb,
        depth=depth,
        valid=valid,
        intrinsics=intr,
        w2c=w2c,
    )


def iter_co3dv2_sequences(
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
    yield from CO3Dv2Dataset(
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


class CO3Dv2Dataset(BaseSequenceDataset):
    default_root = DEFAULT_ROOT

    def iter_sequence_specs(self) -> Iterable[tuple[str, Path, str, str, list[dict]]]:
        yielded = 0
        seen_sequences: set[tuple[str, str]] = set()
        for kind, path, category in _sources(self.root_path, self.scenes):
            read = _reader(kind, path, category)
            try:
                grouped = _annotations(read, category)
                for sequence, frames in sorted(grouped.items()):
                    if not _sequence_allowed(category, sequence, self.sequence_ids):
                        continue
                    key = (str(category).lower(), str(sequence).lower())
                    if key in seen_sequences:
                        continue
                    seen_sequences.add(key)
                    yield kind, path, category, sequence, frames
                    yielded += 1
                    if self.max_sequences is not None and yielded >= int(self.max_sequences):
                        return
            finally:
                close = getattr(read, "close", None)
                if close is not None:
                    close()

    def load_sequence(self, spec: tuple[str, Path, str, str, list[dict]]):
        kind, path, category, sequence, frames = spec
        read = _reader(kind, path, category)
        try:
            return _load_sequence(
                read,
                category,
                sequence,
                frames,
                **self.frame_sampling_kwargs(),
                image_width=self.image_width,
            )
        finally:
            close = getattr(read, "close", None)
            if close is not None:
                close()
