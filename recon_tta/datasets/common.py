"""Small dataset-side image, depth, and camera helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageFile

from .sample import SequenceSample, depth_sequence_to_world_points, invert_se3

Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True


def numeric_id(path: Path) -> int:
    digits = "".join(ch for ch in path.stem if ch.isdigit())
    return int(digits) if digits else 0


def scene_dirs(root: Path, scenes: Iterable[str] | None, max_sequences: int | None) -> list[Path]:
    dirs = sorted(path for path in root.iterdir() if path.is_dir())
    if scenes:
        wanted = {str(scene).lower() for scene in scenes}
        dirs = [path for path in dirs if path.name.lower() in wanted]
    return dirs[: int(max_sequences)] if max_sequences is not None else dirs


def read_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def resize_rgb_depth_intrinsics(
    rgb_hwc: np.ndarray,
    depth_hw: np.ndarray,
    valid_hw: np.ndarray,
    intr_33: np.ndarray,
    *,
    image_width: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Resize RGB/depth together and scale OpenCV intrinsics.

    The resize is only applied when ``image_width`` is set and the current width
    differs. Depth uses nearest-neighbor resampling to preserve metric values.
    """
    if image_width is None:
        return rgb_hwc, depth_hw, valid_hw.astype(bool), intr_33.astype(np.float32)
    height, width = rgb_hwc.shape[:2]
    if width == int(image_width):
        return rgb_hwc, depth_hw, valid_hw.astype(bool), intr_33.astype(np.float32)
    scale = int(image_width) / float(width)
    new_size = (int(image_width), max(1, int(round(height * scale))))
    rgb = np.asarray(Image.fromarray(rgb_hwc).resize(new_size, Image.Resampling.BICUBIC), dtype=np.uint8)
    depth = np.asarray(Image.fromarray(depth_hw.astype(np.float32), mode="F").resize(new_size, Image.Resampling.NEAREST))
    valid = np.asarray(Image.fromarray(valid_hw.astype(np.uint8)).resize(new_size, Image.Resampling.NEAREST)) > 0
    intr = intr_33.astype(np.float32).copy()
    intr[0, [0, 2]] *= new_size[0] / float(width)
    intr[1, [1, 2]] *= new_size[1] / float(height)
    return rgb, depth.astype(np.float32), valid, intr


def make_sample(
    *,
    sequence_id: str,
    image_paths: list[str],
    rgb: list[np.ndarray],
    depth: list[np.ndarray],
    valid: list[np.ndarray],
    intrinsics: list[np.ndarray],
    w2c: list[np.ndarray],
    pointmap: bool = True,
) -> SequenceSample:
    depth_nhw = np.stack(depth).astype(np.float32)
    intr_n33 = np.stack(intrinsics).astype(np.float32)
    w2c_n44 = np.stack(w2c).astype(np.float32)
    c2w_n44 = invert_se3(w2c_n44)
    return SequenceSample(
        sequence_id=sequence_id,
        image_paths=image_paths,
        rgb_nhwc=np.stack(rgb),
        depth_gt_nhw=depth_nhw,
        depth_valid_mask_nhw=np.stack(valid).astype(bool),
        intrinsics_n33=intr_n33,
        extrinsics_c2w_n44=c2w_n44,
        extrinsics_w2c_n44=w2c_n44,
        pointmap_world_nhw3=depth_sequence_to_world_points(depth_nhw, intr_n33, c2w_n44) if pointmap else None,
    )
