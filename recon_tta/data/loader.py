"""DataLoader helpers for sequence-level datasets."""

from __future__ import annotations

from typing import Iterable

from torch.utils.data import DataLoader, IterableDataset, get_worker_info


class IterableAdapter(IterableDataset):
    def __init__(self, iterable: Iterable) -> None:
        super().__init__()
        self.iterable = iterable

    def __iter__(self):
        worker = get_worker_info()
        for index, sample in enumerate(iter(self.iterable)):
            if worker is not None and index % worker.num_workers != worker.id:
                continue
            yield sample


def _identity(sample):
    return sample


def _as_dataloader_dataset(dataset: Iterable):
    if isinstance(dataset, IterableDataset):
        return dataset
    if hasattr(dataset, "__len__") and hasattr(dataset, "__getitem__"):
        return dataset
    return IterableAdapter(dataset)


def build_dataloader(
    dataset: Iterable,
    *,
    num_workers: int = 0,
    pin_memory: bool = False,
    prefetch_factor: int | None = None,
    persistent_workers: bool = False,
):
    """Return a PyTorch DataLoader that yields one SequenceSample at a time."""

    worker_count = int(num_workers)
    kwargs = {
        "batch_size": None,
        "num_workers": worker_count,
        "pin_memory": bool(pin_memory),
        "collate_fn": _identity,
    }
    if worker_count > 0:
        kwargs["persistent_workers"] = bool(persistent_workers)
        if prefetch_factor is not None:
            kwargs["prefetch_factor"] = int(prefetch_factor)
    return DataLoader(_as_dataloader_dataset(dataset), **kwargs)
