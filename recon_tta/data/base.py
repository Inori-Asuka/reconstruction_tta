"""Base classes for sequence-level reconstruction datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

from torch.utils.data import IterableDataset, get_worker_info

from .sample import SequenceSample
from .sampling import FrameSampler


def _optional_tuple(values: Iterable[str] | None) -> tuple[str, ...] | None:
    if values is None:
        return None
    items = tuple(str(item) for item in values)
    return items or None


class BaseSequenceDataset(IterableDataset):
    """Iterable dataset that yields one ``SequenceSample`` per sequence.

    Subclasses list lightweight sequence specs separately from loading the
    arrays.  ``__iter__`` shards those specs across PyTorch DataLoader workers
    before calling ``load_sequence``, so multi-worker loading does not duplicate
    sequence work.
    """

    default_root: str | None = None

    def __init__(
        self,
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
    ) -> None:
        super().__init__()
        self.root = root
        self.scenes = _optional_tuple(scenes)
        self.sequence_ids = _optional_tuple(sequence_ids)
        self.num_frames = num_frames
        self.frame_stride = int(frame_stride)
        self.sampling_strategy = str(sampling_strategy)
        self.max_candidate_frames = max_candidate_frames
        self.max_sequences = max_sequences
        self.split = split
        self.image_width = image_width
        self.frame_sampler = FrameSampler(
            num_frames=num_frames,
            frame_stride=frame_stride,
            sampling_strategy=sampling_strategy,
            max_candidate_frames=max_candidate_frames,
        )

    @property
    def root_path(self) -> Path:
        if self.root is None:
            if self.default_root is None:
                raise ValueError(f"{type(self).__name__} requires a dataset root")
            return Path(self.default_root)
        return Path(self.root)

    def frame_sampling_kwargs(self) -> dict[str, Any]:
        return {
            "num_frames": self.num_frames,
            "frame_stride": self.frame_stride,
            "sampling_strategy": self.sampling_strategy,
            "max_candidate_frames": self.max_candidate_frames,
        }

    def iter_sequence_specs(self) -> Iterable[Any]:
        raise NotImplementedError

    def load_sequence(self, spec: Any) -> SequenceSample:
        raise NotImplementedError

    def __iter__(self):
        worker = get_worker_info()
        for spec_index, spec in enumerate(self.iter_sequence_specs()):
            if worker is not None and spec_index % worker.num_workers != worker.id:
                continue
            yield self.load_sequence(spec)
