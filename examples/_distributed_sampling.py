"""Support for the standalone distributed sampling examples."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import timedelta
from typing import TYPE_CHECKING, Generic, TypeVar, cast

import torch
import torch.distributed as dist
from torch.utils.data import get_worker_info

import dataset_rt as drt

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator
    from pathlib import Path

    from torch.utils.data import DataLoader

READER_CONFIG = drt.ReaderConfig(seed=0, shuffle=False, prefetch_size=2)
T = TypeVar("T")


@dataclass(frozen=True)
class CacheLocation:
    """Reopen an immutable cache without transferring a live Rust handle."""

    path: Path
    cache_id: int
    row_count: int

    def open(self, runtime: drt.DatasetRuntime) -> drt.CachedDataset:
        """Open this cache inside the worker's runtime."""
        return runtime.cached_dataset([self.path], reader_config=READER_CONFIG)


@dataclass(frozen=True)
class RankSlice:
    """Assign disjoint logical slots to ranks with constant memory."""

    rank: int
    world_size: int
    total: int

    def slots(self) -> range:
        """Return this rank's disjoint subset of global example slots."""
        return range(self.rank, self.total, self.world_size)


@dataclass(frozen=True)
class Worker:
    """Record a worker identity for demo assertions and rank reports."""

    id: int
    pid: int

    @classmethod
    def current(cls) -> Worker:
        """Get the loading process identity without touching the process group."""
        info = get_worker_info()
        return cls(info.id if info is not None else -1, os.getpid())


@dataclass(frozen=True)
class Produced(Generic[T]):
    """Attach diagnostics to one user-produced training example."""

    epoch: int
    slot: int
    worker: Worker
    value: T


def keep_batch(batch: list[Produced[T]]) -> list[Produced[T]]:
    """Keep variable-width examples as typed records in a batch."""
    return batch


@dataclass(frozen=True)
class RankReport:
    """Report coverage and ownership without shipping example payloads."""

    slots: tuple[int, ...]
    workers: frozenset[Worker]


def check_epoch(
    loader: DataLoader[Produced[T]],
    rank_slice: RankSlice,
    epoch: int,
    check_example: Callable[[T], None],
) -> RankReport:
    """Verify rank-local batches and collective coverage of the example slots."""
    slots: list[int] = []
    workers: set[Worker] = set()
    for batch in loader:
        assert len(batch) == 2
        for item in batch:
            assert item.epoch == epoch
            assert item.worker.pid != os.getpid()
            slots.append(item.slot)
            workers.add(item.worker)
            check_example(item.value)
    assert tuple(slots) == tuple(rank_slice.slots())
    assert {worker.id for worker in workers} == {0, 1}
    report = RankReport(tuple(slots), frozenset(workers))
    submitted: list[RankReport | None] = [None] * rank_slice.world_size
    dist.all_gather_object(submitted, report)
    reports = [cast("RankReport", item) for item in submitted]
    assert sorted(slot for item in reports for slot in item.slots) == list(range(rank_slice.total))
    assert (
        len({worker.pid for item in reports for worker in item.workers})
        == 2 * rank_slice.world_size
    )
    return report


def start_rank(rank: int, world_size: int, rendezvous: str) -> None:
    """Start one CPU rank in the example's local process group."""
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )


@dataclass
class Source:
    """Implement the existing DatasetRT CacheSource protocol for demo data."""

    name: str
    records: Iterable[bytes]

    def __iter__(self) -> Iterator[drt.CacheInput]:
        """Stream each already encoded payload into the cache writer."""
        for payload in self.records:
            yield drt.CacheInput(data=payload, metadata={})


def cache(
    runtime: drt.DatasetRuntime, root: Path, name: str, records: Iterable[bytes]
) -> CacheLocation:
    """Publish one cache and record its public ID for the point-read examples."""
    result = runtime.from_cache_sources(
        Source(name, records),
        root,
        reader_config=READER_CONFIG,
        writer_config=drt.WriterConfig(show_progress=False),
    )
    if not isinstance(result, drt.CacheSourcesDatasetSuccess):
        raise RuntimeError(result)
    dataset = result.dataset
    return CacheLocation(
        dataset.cache_paths[0], int(dataset.get_metadata().get_column("cache_id")[0]), len(dataset)
    )
