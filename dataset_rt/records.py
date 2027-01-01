"""Public source protocols, payload records, and typed cache outcomes."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Generic, Literal, NamedTuple, Protocol, TypeAlias, TypeVar

if TYPE_CHECKING:
    from pathlib import Path

    import pyarrow as pa

    from dataset_rt.config import ReaderConfig
    from dataset_rt.dataset import CachedDataset

T = TypeVar("T")
E = TypeVar("E")


@dataclass(frozen=True)
class Ok(Generic[T]):
    """Carry a successful outcome that callers narrow with pattern matching."""

    value: T
    """Accepted value, available after narrowing this outcome to Ok."""


@dataclass(frozen=True)
class Err(Generic[E]):
    """Carry an expected failure without converting it into exception control flow."""

    error: E
    """Typed rejection, available after narrowing this outcome to Err."""


Result: TypeAlias = Ok[T] | Err[E]
"""Typed expected success/failure contract; interrupts and unexpected bugs may unwind."""


@dataclass(frozen=True)
class ManifestUpdateEntry:
    """Describe a replacement or unchanged manifest; durability may be unconfirmed."""

    path: Path
    """Resolved manifest file that was replaced or left unchanged."""
    cache_id: int
    """Dataset identity retained in the persisted manifest."""
    status: Literal["updated", "unchanged", "durability_unknown"]
    """Replacement state; durability_unknown means rename succeeded but directory sync failed."""


@dataclass(frozen=True)
class ManifestUpdateReport:
    """One entry per cache after a complete, identity-preserving migration."""

    entries: tuple[ManifestUpdateEntry, ...]
    """Immutable input-ordered outcomes for every cache in the completed request."""


@dataclass(frozen=True)
class AbsentManifestTarget:
    """A rejected request has no individual filesystem target."""

    reason: str
    """Why the rejected request cannot identify an individual manifest."""


@dataclass(frozen=True)
class ManifestUpdateError:
    """Retain completed replacements so callers can safely inspect and retry."""

    path: Path | AbsentManifestTarget
    """Failed manifest target, or a reason-carrying absence for invalid requests."""
    message: str
    """Boundary diagnostic describing the expected validation or filesystem failure."""
    entries: tuple[ManifestUpdateEntry, ...] = ()
    """Completed or durability-uncertain outcomes before the request stopped."""


@dataclass(frozen=True)
class OriginalMetadata:
    """Use immutable cache metadata; no active-table override has been applied."""


@dataclass(frozen=True)
class MetadataSnapshot:
    """Accepted immutable Arrow owners; compatibility IPC is serialized only on request."""

    table: pa.Table
    selection: pa.Table | None = None

    @property
    def ipc(self) -> bytes:
        """Materialize legacy reconstruction bytes only for callers explicitly requesting them."""
        from dataset_rt.reconstruction import metadata_ipc

        table = self.table
        if self.selection is not None:
            table = table.take(self.selection.column(0))
        return metadata_ipc(table)


@dataclass(frozen=True)
class RowSpan:
    """Contiguous active-row positions; original physical IDs remain unchanged."""

    offset: int
    length: int


@dataclass(frozen=True)
class ReaderRecipe:
    """Internal reconstruction inputs with no runtime, reader, or cursor state.

    Cache order fixes traversal and legacy v2 IDs. The finite count reflects the current
    dataset length; metadata remains original unless Rust accepted an override.
    """

    cache_paths: tuple[Path, ...]
    reader_config: ReaderConfig
    sample_count: int
    metadata: OriginalMetadata | MetadataSnapshot


MetadataValue: TypeAlias = bool | int | float | str
"""Primitive metadata value accepted by the Rust cache writer."""

Metadata: TypeAlias = Mapping[str, MetadataValue]
"""Mapping from metadata column name to primitive metadata value."""

BytesLike: TypeAlias = bytes | bytearray | memoryview
"""Payload object accepted by `CacheInput`.

Project-specific serialization must happen before values reach DatasetRT.
Rust stores and returns these payloads as bytes without interpreting them.
"""


class CacheInput(NamedTuple):
    """One sample yielded by a `CacheSource`.

    `data` is an already-serialized payload. `metadata` is stored separately in
    Arrow-compatible columns and is available for weighting/filtering.
    """

    # Existing pickles resolve public classes through the compatibility facade.
    __module__ = "dataset_rt.api"

    data: BytesLike
    """Bytes-like payload to store in DatasetRT shards."""

    metadata: Metadata
    """Primitive metadata columns for this physical sample."""


class SampleRef(NamedTuple):
    """Physical identity of a record in one of a reader's caches."""

    __module__ = "dataset_rt.api"

    cache_id: int
    """Persisted cache ID, or the cache position for legacy v2 manifests."""

    sample_id: int
    """Physical row in the cache."""


class CachedSample(NamedTuple):
    """One sample emitted by `CachedDataset` iteration."""

    # Existing pickles resolve public classes through the compatibility facade.
    __module__ = "dataset_rt.api"

    data: bytes
    """Payload bytes loaded from the immutable cache."""

    metadata: dict[str, MetadataValue]
    """Metadata row associated with this physical sample."""

    cache_id: int
    """Stored v3 cache identity, or the supplied cache-path position for legacy v2."""

    sample_id: int
    """Physical sample row within the source cache."""


class CacheWriteSuccess(NamedTuple):
    """Successful per-source cache write result."""

    # Existing pickles resolve public classes through the compatibility facade.
    __module__ = "dataset_rt.api"

    source_name: str
    """Source name used to derive the cache path."""

    path: Path
    """Published cache directory."""


class CacheWriteError(NamedTuple):
    """Failed per-source cache write result."""

    # Existing pickles resolve public classes through the compatibility facade.
    __module__ = "dataset_rt.api"

    source_name: str
    """Source name, or a source index label if the name could not be read."""

    message: str
    """Human-readable reason the source was not written."""


CacheWriteResult: TypeAlias = CacheWriteSuccess | CacheWriteError
"""Per-source cache write outcome returned by `DatasetRuntime.write_cache`."""


class CacheSourcesDatasetSuccess(NamedTuple):
    """Dataset creation result when at least one source produced a cache."""

    # Existing pickles resolve public classes through the compatibility facade.
    __module__ = "dataset_rt.api"

    dataset: CachedDataset
    """Dataset loaded from all successful cache writes."""

    results: list[CacheWriteResult]
    """Per-source write outcomes, including failures."""


class CacheSourcesDatasetError(NamedTuple):
    """Dataset creation result when no source produced a cache."""

    # Existing pickles resolve public classes through the compatibility facade.
    __module__ = "dataset_rt.api"

    results: list[CacheWriteResult]
    """Per-source write outcomes explaining why no dataset was loaded."""

    message: str
    """Human-readable summary of the failed dataset creation."""


CacheSourcesDatasetResult: TypeAlias = CacheSourcesDatasetSuccess | CacheSourcesDatasetError
"""Best-effort result returned by `DatasetRuntime.from_cache_sources`."""


class SizedTorchIterableDataset(Protocol):
    """Sized PyTorch iterable view returned by `to_torch_iterable_dataset`."""

    # Existing pickles resolve public classes through the compatibility facade.
    __module__ = "dataset_rt.api"

    def __iter__(self) -> Iterator[CachedSample]:
        """Yield cached samples in DatasetRT iterator order."""
        ...

    def __len__(self) -> int:
        """Return the physical sample count visible to PyTorch."""
        ...


class CacheSource(Protocol):
    """Synchronous source protocol consumed by the Rust cache writer."""

    # Existing pickles resolve public classes through the compatibility facade.
    __module__ = "dataset_rt.api"

    name: str
    """Plain source name used by Rust when generating `base_cache_dir/name`."""

    def __iter__(self) -> Iterator[CacheInput]:
        """Yield cache inputs synchronously.

        Rust pulls from this iterator and owns bounded sample prefetching,
        worker threads, and commits. Optional spawned source writers execute
        this iterator in a child; payloads stay in that process.
        """
        ...


@dataclass
class CacheSourceFactory:
    """Create a source or input iterator lazily in its owning writer process.

    Pass an importable, picklable zero-argument callable, optionally a
    `functools.partial` with small picklable arguments. The callable may return
    a live generator: it is invoked only when Rust starts consuming this source,
    including in serial mode, and is skipped when a complete cache is reused.
    Factory failures become ordinary per-source write errors. Capturing a live
    generator, open file, or native runtime in the callable still prevents spawn.
    """

    __module__ = "dataset_rt.api"

    name: str
    """Destination identity, independent of any iterable returned by the factory."""
    factory: Callable[[], Iterable[CacheInput]]
    """Construct input iteration without transferring payloads between processes."""

    def __iter__(self) -> Iterator[CacheInput]:
        """Construct the iterable only when its owning writer consumes this source."""
        return iter(self.factory())
