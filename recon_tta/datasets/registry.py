"""Built-in sequence dataset registry."""

from __future__ import annotations

from typing import Iterable

from .co3dv2 import iter_co3dv2_sequences
from .dtu import iter_dtu_sequences
from .eth3d import iter_eth3d_sequences
from .kitti_depth import iter_kitti_depth_sequences
from .kitti_odometry import iter_kitti_odometry_sequences
from .manifest import iter_manifest_sequences
from .neural_rgbd import iter_neural_rgbd_sequences
from .scannet import iter_scannet_sequences
from .seven_scenes import iter_7scenes_sequences
from .spring import iter_spring_sequences
from .virtual_kitti import iter_virtual_kitti_sequences


def normalize_dataset_name(name: str) -> str:
    key = name.strip().lower().replace("-", "").replace("_", "").replace(" ", "")
    aliases = {
        "7scenes": "7scenes",
        "sevenscenes": "7scenes",
        "co3d": "co3dv2",
        "co3dv2": "co3dv2",
        "dtu": "dtu",
        "eth3d": "eth3d",
        "scannet": "scannet",
        "kitti": "kitti_depth",
        "kittidepth": "kitti_depth",
        "kittidepthselection": "kitti_depth",
        "kittiodometry": "kitti_odometry",
        "kittiodom": "kitti_odometry",
        "neuralrgbd": "neural_rgbd",
        "nrgbd": "neural_rgbd",
        "spring": "spring",
        "virtualkitti": "virtual_kitti",
        "vkitti": "virtual_kitti",
        "manifest": "manifest",
    }
    if key not in aliases:
        raise ValueError(f"Unsupported dataset: {name}")
    return aliases[key]


def build_dataset(
    name: str,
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
    name = normalize_dataset_name(name)
    kwargs = dict(
        root=root,
        scenes=scenes,
        sequence_ids=sequence_ids,
        num_frames=num_frames,
        frame_stride=frame_stride,
        sampling_strategy=sampling_strategy,
        max_candidate_frames=max_candidate_frames,
        max_sequences=max_sequences,
    )
    image_kwargs = {**kwargs, "image_width": image_width}
    if name == "7scenes":
        return iter_7scenes_sequences(**kwargs)
    if name == "co3dv2":
        return iter_co3dv2_sequences(**image_kwargs)
    if name == "dtu":
        return iter_dtu_sequences(**image_kwargs)
    if name == "eth3d":
        return iter_eth3d_sequences(**image_kwargs)
    if name == "scannet":
        return iter_scannet_sequences(**kwargs)
    if name == "kitti_depth":
        kwargs.pop("scenes")
        return iter_kitti_depth_sequences(**kwargs, split=split)
    if name == "kitti_odometry":
        kwargs.pop("scenes")
        return iter_kitti_odometry_sequences(**kwargs)
    if name == "neural_rgbd":
        return iter_neural_rgbd_sequences(**image_kwargs)
    if name == "spring":
        return iter_spring_sequences(**image_kwargs, split=split)
    if name == "virtual_kitti":
        return iter_virtual_kitti_sequences(**kwargs)
    return iter_manifest_sequences(**kwargs)
