"""Assemble sensor windows on two ranks with two loading workers per rank.

Run `uv run --python 3.11 --extra dev examples/temporal_windows.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import torch.distributed as dist
import torch.multiprocessing as mp
from _distributed_sampling import (
    CacheLocation,
    Produced,
    RankSlice,
    Worker,
    cache,
    check_epoch,
    keep_batch,
    start_rank,
)
from torch.utils.data import Sampler
from typing_extensions import override

import dataset_rt as drt

if TYPE_CHECKING:
    from collections.abc import Iterator


@dataclass(frozen=True)
class WindowKey:
    """Identify one logical example and its ordered physical sensor rows."""

    epoch: int
    slot: int
    rows: range


class WindowSampler(Sampler[WindowKey]):
    """Choose a variable-length window independently for every example slot."""

    def __init__(self, rank_slice: RankSlice, row_count: int, seed: int) -> None:
        """Keep only the rank's partition, population size, and seed."""
        if row_count < 2:
            raise ValueError("window sampling requires at least two readings")
        self.rank_slice = rank_slice
        self.row_count = row_count
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        """Count the complete windows requested by this rank."""
        return len(self.rank_slice.slots())

    @override
    def __iter__(self) -> Iterator[WindowKey]:
        """Generate window requests without building an epoch-wide index array."""
        for slot in self.rank_slice.slots():
            rng = Random(f"{self.seed}:{self.epoch}:{slot}")
            length = rng.randint(2, min(4, self.row_count))
            first = rng.randrange(self.row_count - length + 1)
            yield WindowKey(self.epoch, slot, range(first, first + length))


@dataclass(frozen=True)
class SensorWindow:
    """Carry the source positions and readings in chronological order."""

    rows: range
    readings: tuple[int, ...]


@dataclass(frozen=True)
class WindowDataset:
    """Materialize one window from the sampler's ordered physical rows."""

    reader: drt.CachedDataset
    cache_id: int

    def __getitem__(self, key: WindowKey, /) -> Produced[SensorWindow]:
        """Fetch the group in one bounded bulk-read operation."""
        refs = tuple(drt.SampleRef(self.cache_id, row) for row in key.rows)
        readings = tuple(int(sample.data) for sample in self.reader.get_items(refs))
        return Produced(key.epoch, key.slot, Worker.current(), SensorWindow(key.rows, readings))


@dataclass(frozen=True)
class OpenWindows:
    """Open the immutable input using the runtime provided in the worker."""

    recordings: CacheLocation

    def __call__(self, runtime: drt.DatasetRuntime) -> WindowDataset:
        """Create one process-local dataset for temporal windows."""
        return WindowDataset(self.recordings.open(runtime), self.recordings.cache_id)


def check_window(window: SensorWindow) -> None:
    """Check grouped results across the configured native prefetch bound."""
    assert 2 <= len(window.readings) <= 4
    assert window.readings == tuple(row * 10 for row in window.rows)


def run_rank(rank: int, world_size: int, rendezvous: str, recordings: CacheLocation) -> None:
    """Supply the user-defined sampler and typed factory in each training rank."""
    start_rank(rank, world_size, rendezvous)
    try:
        partition = RankSlice(rank, world_size, total=8)
        sampler = WindowSampler(partition, recordings.row_count, seed=42)
        loader = drt.KeyedDataset(OpenWindows(recordings)).to_torch_dataloader(
            sampler=sampler,
            batch_size=2,
            num_workers=2,
            native_num_workers=1,
            collate_fn=keep_batch,
        )
        first = check_epoch(loader, partition, 0, check_window)
        sampler.epoch = 1
        second = check_epoch(loader, partition, 1, check_window)
        assert second.workers == first.workers
        print(f"Rank {rank} windows: {first.slots}, {len(first.workers)} workers", flush=True)
        del loader
    finally:
        dist.destroy_process_group()


def main() -> None:
    """Create the recording once, then launch two training ranks."""
    with TemporaryDirectory(prefix="dataset-rt-windows-") as directory:
        root = Path(directory)
        recordings = cache(
            drt.DatasetRuntime(num_workers=1),
            root,
            "recordings",
            (str(row * 10).encode() for row in range(16)),
        )
        mp.spawn(
            run_rank,
            args=(2, (root / "rendezvous").as_uri(), recordings),
            nprocs=2,
            join=True,
        )


if __name__ == "__main__":
    main()
