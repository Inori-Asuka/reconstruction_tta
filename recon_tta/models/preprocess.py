"""VGGT image preprocessing and matching geometry bookkeeping."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class VGGTPreprocessMetadata:
    input_hw: tuple[int, int]
    resized_hw: tuple[int, int]
    processed_hw: tuple[int, int]
    scale_xy: tuple[float, float]
    crop_top: int
    crop_left: int = 0


def prepare_images(rgb_n3hw: torch.Tensor, target_width: int = 518) -> tuple[torch.Tensor, VGGTPreprocessMetadata]:
    """Resize to VGGT width, crop tall inputs, and record intrinsics updates."""
    if rgb_n3hw.ndim != 4 or rgb_n3hw.shape[1] != 3:
        raise ValueError(f"expected [N,3,H,W], got {tuple(rgb_n3hw.shape)}")
    _, _, height, width = rgb_n3hw.shape
    resized_h = round(height * (target_width / width) / 14) * 14
    image = F.interpolate(rgb_n3hw, size=(resized_h, target_width), mode="bicubic", align_corners=False)
    crop_top = max((resized_h - 518) // 2, 0)
    if crop_top:
        image = image[:, :, crop_top : crop_top + 518, :]
    meta = VGGTPreprocessMetadata(
        input_hw=(height, width),
        resized_hw=(resized_h, target_width),
        processed_hw=tuple(int(v) for v in image.shape[-2:]),
        scale_xy=(target_width / float(width), resized_h / float(height)),
        crop_top=int(crop_top),
    )
    return image, meta


def resize_scalar_map(map_nhw: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
    return F.interpolate(map_nhw.unsqueeze(1), size=target_hw, mode="bilinear", align_corners=False).squeeze(1)


def preprocess_scalar_map(map_nhw: torch.Tensor, meta: VGGTPreprocessMetadata, *, mode: str = "bilinear") -> torch.Tensor:
    kwargs = {"align_corners": False} if mode in {"bilinear", "bicubic"} else {}
    out = F.interpolate(map_nhw.unsqueeze(1), size=meta.resized_hw, mode=mode, **kwargs).squeeze(1)
    return out[:, meta.crop_top : meta.crop_top + meta.processed_hw[0], :] if meta.crop_top else out


def preprocess_intrinsics(intrinsics_n33: torch.Tensor, meta: VGGTPreprocessMetadata) -> torch.Tensor:
    scaled = intrinsics_n33.clone().float()
    sx, sy = meta.scale_xy
    scaled[:, 0, [0, 2]] *= sx
    scaled[:, 1, [1, 2]] *= sy
    scaled[:, 1, 2] -= float(meta.crop_top)
    scaled[:, 0, 2] -= float(meta.crop_left)
    return scaled

