"""Built-in sequence dataset registry."""

from __future__ import annotations

from .base import BaseSequenceDataset
from .datasets import (
    CO3Dv2Dataset,
    DTUDataset,
    ETH3DDataset,
    KITTIDepthDataset,
    KITTIOdometryDataset,
    ManifestDataset,
    NeuralRGBDDataset,
    ScanNetDataset,
    SevenScenesDataset,
    SpringDataset,
    VirtualKITTIDataset,
)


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


DATASET_CLASSES: dict[str, type[BaseSequenceDataset]] = {
    "7scenes": SevenScenesDataset,
    "co3dv2": CO3Dv2Dataset,
    "dtu": DTUDataset,
    "eth3d": ETH3DDataset,
    "kitti_depth": KITTIDepthDataset,
    "kitti_odometry": KITTIOdometryDataset,
    "manifest": ManifestDataset,
    "neural_rgbd": NeuralRGBDDataset,
    "scannet": ScanNetDataset,
    "spring": SpringDataset,
    "virtual_kitti": VirtualKITTIDataset,
}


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
) -> BaseSequenceDataset:
    dataset_name = normalize_dataset_name(name)
    dataset_cls = DATASET_CLASSES[dataset_name]
    return dataset_cls(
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
