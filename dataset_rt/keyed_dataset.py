"""Typed dataset recipes for caller-defined example keys."""

from __future__ import annotations

from typing import TYPE_CHECKING, Generic, Literal, Protocol, TypeVar

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from torch.utils.data import DataLoader

    from dataset_rt.runtime import DatasetRuntime

K = TypeVar("K")
K_co = TypeVar("K_co", covariant=True)
K_contra = TypeVar("K_contra", contravariant=True)
T = TypeVar("T")
T_co = TypeVar("T_co", covariant=True)
BatchT = TypeVar("BatchT")


class KeySampler(Protocol[K_co]):
    """A finite rank-local stream of keys and its example count."""

    __module__ = "dataset_rt.api"

    def __iter__(self) -> Iterator[K_co]:
        """Yield keys in the order the training rank requests them."""
        ...

    def __len__(self) -> int:
        """Return the number of keys the sampler will yield."""
        ...


class KeyedReader(Protocol[K_contra, T_co]):
    """A process-local reader that constructs one example from a typed key."""

    __module__ = "dataset_rt.api"

    def __getitem__(self, key: K_contra, /) -> T_co:
        """Build one example, including any dependent reads needed for that key."""
        ...


class KeyedDataset(Generic[K, T]):
    """A dataset recipe that opens one process-local reader for caller-defined keys."""

    __module__ = "dataset_rt.api"

    def __init__(self, open_dataset: Callable[[DatasetRuntime], KeyedReader[K, T]], /) -> None:
        """Store the factory until a rank or worker needs to build an example."""
        self._open_dataset = open_dataset

    def to_torch_dataloader(
        self,
        *,
        sampler: KeySampler[K],
        batch_size: int = 1,
        num_workers: int | Literal["auto"] = "auto",
        native_num_workers: int | Literal["auto"] = "auto",
        drop_last: bool = False,
        pin_memory: bool = False,
        collate_fn: Callable[[list[T]], BatchT] | None = None,
    ) -> DataLoader[T]:
        """Load caller-defined keys with process-local DatasetRT readers.

        The sampler yields a finite rank-local stream. Its length counts examples
        before batching. The caller owns rank partitioning and epoch changes.
        With loading workers, the factory and keys must be serializable under spawn.
        Each persistent worker calls the factory once with its own native runtime.
        With zero loading workers the factory runs in the training process.
        """
        from torch.utils.data import DataLoader

        from dataset_rt.integrations.keyed import WorkerDataset, resolve_keyed_worker_counts

        counts = resolve_keyed_worker_counts(num_workers, native_num_workers)
        use_workers = counts.processes > 0
        return DataLoader(
            WorkerDataset(self._open_dataset, counts.native_threads),
            sampler=sampler,
            batch_size=batch_size,
            num_workers=counts.processes,
            multiprocessing_context="spawn" if use_workers else None,
            persistent_workers=use_workers,
            prefetch_factor=1 if use_workers else None,
            drop_last=drop_last,
            pin_memory=pin_memory,
            collate_fn=collate_fn,
        )
