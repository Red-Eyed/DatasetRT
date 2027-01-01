"""Process-local reader ownership for caller-defined PyTorch datasets."""

from __future__ import annotations

from typing import TYPE_CHECKING, Generic, Literal, TypeVar

from torch.utils.data import Dataset
from typing_extensions import override

from dataset_rt.integrations.loading import capture_replica, resolve_worker_counts
from dataset_rt.runtime import DatasetRuntime

if TYPE_CHECKING:
    from collections.abc import Callable

    from dataset_rt.integrations.loading import WorkerCounts
    from dataset_rt.keyed_dataset import KeyedReader

K = TypeVar("K")
T = TypeVar("T")


class WorkerDataset(Dataset[T], Generic[K, T]):
    """Send the factory to workers and keep the initialized reader local."""

    def __init__(
        self, open_dataset: Callable[[DatasetRuntime], KeyedReader[K, T]], native_num_workers: int
    ) -> None:
        """Store only the reconstruction inputs until the first key is requested."""
        self.open_dataset = open_dataset
        self.native_num_workers = native_num_workers
        self.dataset: KeyedReader[K, T] | None = None

    @override
    def __getitem__(self, index: K) -> T:
        """Initialize one local runtime and hand the original key to the caller's dataset."""
        if self.dataset is None:
            self.dataset = self.open_dataset(DatasetRuntime(num_workers=self.native_num_workers))
        return self.dataset[index]

    def __reduce__(self) -> tuple[type[WorkerDataset[K, T]], tuple[object, ...]]:
        """Reconstruct the adapter from the factory, including after serial iteration."""
        return type(self), (self.open_dataset, self.native_num_workers)


def resolve_keyed_worker_counts(
    num_workers: int | Literal["auto"], native_num_workers: int | Literal["auto"]
) -> WorkerCounts:
    """Apply the same CPU budgeting as the built-in distributed loader."""
    if num_workers != "auto" and (type(num_workers) is not int or num_workers < 0):
        raise ValueError("num_workers must be a nonnegative integer or 'auto'")
    if native_num_workers != "auto" and (
        type(native_num_workers) is not int or native_num_workers < 1
    ):
        raise ValueError("native_num_workers must be a positive integer or 'auto'")
    replica = capture_replica()
    return resolve_worker_counts(num_workers, native_num_workers, world_size=replica.world_size)
