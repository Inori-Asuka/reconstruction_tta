"""Deterministic frame sampling helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def select_frame_indices(
    num_available_frames: int,
    *,
    num_frames: int | None = None,
    frame_stride: int = 1,
    sampling_strategy: str = "head",
    max_candidate_frames: int | None = None,
) -> np.ndarray:
    if num_available_frames <= 0:
        return np.zeros((0,), dtype=np.int64)
    indices = np.arange(0, num_available_frames, max(int(frame_stride), 1), dtype=np.int64)
    if max_candidate_frames is not None:
        indices = indices[: int(max_candidate_frames)]
    if num_frames is None or indices.shape[0] <= int(num_frames):
        return indices
    if sampling_strategy == "head":
        return indices[: int(num_frames)]
    if sampling_strategy == "uniform":
        positions = np.linspace(0, indices.shape[0] - 1, int(num_frames)).astype(np.int64)
        return indices[positions]
    raise ValueError(f"Unsupported sampling_strategy: {sampling_strategy}")


@dataclass(frozen=True)
class FrameSampler:
    num_frames: int | None = None
    frame_stride: int = 1
    sampling_strategy: str = "head"
    max_candidate_frames: int | None = None

    def select(self, num_available_frames: int) -> np.ndarray:
        return select_frame_indices(
            num_available_frames,
            num_frames=self.num_frames,
            frame_stride=self.frame_stride,
            sampling_strategy=self.sampling_strategy,
            max_candidate_frames=self.max_candidate_frames,
        )
