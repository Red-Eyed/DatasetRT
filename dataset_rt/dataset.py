"""Delegation to authoritative Rust dataset state and native iterators."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypeVar, overload

from dataset_rt._dataset_rt import CachedDataset as _RustCachedDataset
from dataset_rt._dataset_rt import DatasetRuntime as _RustDatasetRuntime
from dataset_rt.integrations.torch import to_torch_iterable_dataset
from dataset_rt.metadata import decode_arrow_metadata
from dataset_rt.records import (
    AbsentManifestTarget,
    CachedSample,
    Err,
    ManifestUpdateEntry,
    ManifestUpdateError,
    ManifestUpdateReport,
    MetadataSnapshot,
    Ok,
    OriginalMetadata,
    ReaderRecipe,
    Result,
    SizedTorchIterableDataset,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence
    from multiprocessing.context import BaseContext

    import polars as pl
    import pyarrow as pa
    from pydantic import DirectoryPath, FilePath, PositiveInt
    from torch.utils.data import DataLoader

    from dataset_rt.config import ReaderConfig
    from dataset_rt.reconstruction import DatasetConfiguration
    from dataset_rt.records import SampleRef

T = TypeVar("T")
BatchT = TypeVar("BatchT")


class CachedDataset:
    """Synchronous iterable view over Rust-owned dataset state.

    Users do not construct this class directly; use
    `DatasetRuntime.cached_dataset` or `DatasetRuntime.from_cache_sources`.
    Rust owns cache validation, active metadata state, epoch planning, sampling,
    bounded prefetching, and iterator cancellation.
    """

    # Existing pickles resolve public classes through the compatibility facade.
    __module__ = "dataset_rt.api"

    cache_paths: list[Path]
    """Cache directories in physical traversal order; only legacy IDs depend on it."""

    reader_config: ReaderConfig
    """Reader configuration used when this dataset was loaded."""

    _inner: _RustCachedDataset
    _recipe: ReaderRecipe
    _runtime_num_workers: int

    def update_manifests(
        self, version: Literal[3]
    ) -> Result[ManifestUpdateReport, ManifestUpdateError]:
        """Persist current cache IDs when upgrading v2 manifests to v3.

        Construct legacy datasets in the original cache order used by saved
        metadata tables. This explicit migration preserves those IDs; it does
        not replace them with name hashes. Already-v3 manifests are unchanged.
        Rust preflights all targets, then atomically replaces each manifest.
        Partial failures retain completed entries; retry in the original order.
        Caller owns manifest mutation exclusively. Sample files, active metadata,
        weights and iterator state are unchanged.
        """
        if type(version) is not int or version != 3:
            return Err(
                ManifestUpdateError(
                    AbsentManifestTarget("unsupported migration request"),
                    "unsupported manifest migration target; expected integer 3",
                )
            )
        success, records, failed_path, message = self._inner.update_manifests(version)
        entries: list[ManifestUpdateEntry] = []
        for path, cache_id, status in records:
            match status:
                case "updated" | "unchanged" | "durability_unknown":
                    entries.append(ManifestUpdateEntry(Path(path), cache_id, status))
                case _:
                    raise ValueError(f"invalid native manifest update status: {status}")
        if success:
            return Ok(ManifestUpdateReport(tuple(entries)))
        target = (
            Path(failed_path)
            if failed_path is not None
            else AbsentManifestTarget("request has no filesystem target")
        )
        return Err(ManifestUpdateError(target, message, tuple(entries)))

    def __init__(self) -> None:
        """Reject direct construction because every dataset requires a runtime."""
        raise TypeError("use DatasetRuntime.cached_dataset() to create a CachedDataset")

    @classmethod
    def _load(
        cls,
        runtime: _RustDatasetRuntime,
        paths: Sequence[str | Path],
        reader_config: ReaderConfig,
        *,
        num_workers: int,
    ) -> CachedDataset:
        """Construct a dataset bound to an already-created native runtime."""
        dataset = cls.__new__(cls)
        dataset.cache_paths = [Path(path) for path in paths]
        dataset.reader_config = reader_config
        dataset._runtime_num_workers = num_workers
        dataset._inner = _RustCachedDataset(
            runtime,
            [str(path) for path in dataset.cache_paths],
            reader_config.seed,
            reader_config.prefetch_size,
            reader_config.shuffle,
            reader_config.validate_cache,
        )
        # Freeze original construction inputs: public path lists can be edited,
        # but a future worker must reconstruct the same physical cache IDs.
        dataset._recipe = ReaderRecipe(
            tuple(path.resolve() for path in dataset.cache_paths),
            reader_config,
            len(dataset._inner),
            OriginalMetadata(),
        )
        return dataset

    def dump_config(self, path: DirectoryPath) -> FilePath:
        """Save construction settings and active metadata Arrow into an existing directory.

        Return the generated dataset.json file. Cache payloads are referenced by
        absolute paths, not copied. Active row order, duplicates, weights, extra
        columns, and epoch length are preserved; reader progress is not saved.
        The directory must be exclusively owned for export and contain no prior
        export. Publish configuration after metadata is complete; existing files
        are never overwritten. Keep the artifacts immutable while readers use them.
        """
        from dataset_rt.reconstruction import dump_configuration

        return dump_configuration(self, path)

    @classmethod
    def from_config(cls, path: FilePath) -> CachedDataset:
        """Construct fresh native state from an existing config and its metadata Arrow.

        Validate paths and config before construction, then validate metadata in
        Rust. Restore the finite epoch length after metadata and start fresh
        cursors. No caller runtime or saved native handles are required.
        """
        from dataset_rt.reconstruction import load_configuration, load_metadata

        config = load_configuration(path)
        return cls._from_configuration(config, load_metadata(path, config))

    @classmethod
    def _from_configuration(
        cls, config: DatasetConfiguration, metadata: pa.Table, selection: pa.Table | None = None
    ) -> CachedDataset:
        """Create one native reader from validated settings and selected columnar metadata."""
        dataset = cls._load(
            _RustDatasetRuntime(config.num_workers),
            config.cache_paths,
            config.reader_config,
            num_workers=config.num_workers,
        )
        dataset._restore_metadata(MetadataSnapshot(metadata, selection))
        dataset.set_epoch_len(config.epoch_len)
        return dataset

    @classmethod
    def _from_sampling_configuration(
        cls, config: DatasetConfiguration, metadata: pa.Table, sampling_path: Path
    ) -> CachedDataset:
        """Open immutable parent sampling state without restoring population-sized vectors."""
        dataset = cls._load(
            _RustDatasetRuntime(config.num_workers),
            config.cache_paths,
            config.reader_config,
            num_workers=config.num_workers,
        )
        import pyarrow as pa

        selection_capsule = dataset._inner.open_sampling_snapshot(
            str(sampling_path), metadata.__arrow_c_stream__()
        )
        selection = (
            None
            if selection_capsule is None
            else pa.RecordBatchReader._import_from_c_capsule(selection_capsule).read_all()
        )
        dataset._recipe = replace(
            dataset._recipe,
            sample_count=config.row_count,
            metadata=MetadataSnapshot(metadata, selection),
        )
        dataset.set_epoch_len(config.epoch_len)
        return dataset

    def _reader_recipe(self) -> ReaderRecipe:
        """Snapshot accepted reconstruction inputs without exporting default metadata.

        The immutable recipe can cross process boundaries. It neither creates a
        new native reader nor advances the existing native sampling cursor.
        """
        return self._recipe

    def _restore_metadata(self, snapshot: MetadataSnapshot) -> None:
        """Retain Arrow owners directly in Rust without IPC copies or forked Polars pools."""
        selection = None if snapshot.selection is None else snapshot.selection.__arrow_c_stream__()
        self._inner.update_metadata_arrow(snapshot.table.__arrow_c_stream__(), selection)
        self._recipe = replace(self._recipe, sample_count=len(self._inner), metadata=snapshot)

    def __iter__(self) -> Iterator[CachedSample]:
        """Create an iterator from the current active metadata table and epoch length.

        Iterator construction snapshots Rust runtime state. Later `set_epoch_len`
        or `update_metadata` calls affect future iterators, not this iterator.

        With `ReaderConfig.shuffle=True`, Rust creates a deterministic weighted
        multinomial stream over active metadata rows. With `shuffle=False`,
        iteration follows active metadata table order from the current cyclic
        cursor, including duplicate rows.
        """
        for data, metadata, cache_id, sample_id in self._inner:
            yield CachedSample(data, metadata, cache_id, sample_id)

    def __len__(self) -> int:
        """Return the number of samples emitted by each future iterator.

        This value changes after `set_epoch_len` or `update_metadata`. Existing
        iterators keep their own snapshot even if this value changes mid-epoch.
        """
        return len(self._inner)

    def get_item(self, cache_id: int, sample_id: int) -> CachedSample:
        """Read a physical sample without advancing an iterator or sampling cursor.

        IDs refer to immutable cache contents, so filtered or duplicated active
        metadata rows do not change which sample this method returns.

        Raises:
            TypeError: If either ID is not a plain integer.
            IndexError: If either ID is outside the loaded cache range.
        """
        if type(cache_id) is not int or type(sample_id) is not int:
            raise TypeError("cache_id and sample_id must be integers")
        if not 0 <= cache_id <= (1 << 64) - 1:
            raise IndexError(f"cache_id {cache_id} is out of range")
        if not 0 <= sample_id <= (1 << 64) - 1:
            raise IndexError(f"sample_id {sample_id} is out of range")

        data, metadata, resolved_cache_id, resolved_sample_id = self._inner.get_item(
            cache_id, sample_id
        )
        return CachedSample(data, metadata, resolved_cache_id, resolved_sample_id)

    def get_items(self, refs: Sequence[SampleRef], /) -> list[CachedSample]:
        """Read a finite group of physical samples in request order.

        Identical references produce repeated results. Empty input returns an
        empty list. Reads are independent of active metadata and sampling cursors.
        Rust validates the full group before it submits bounded read jobs.
        The returned list contains the entire group, so size each request for the
        memory available to the caller.

        Raises:
            TypeError: If a reference is malformed or either ID is not a plain integer.
            IndexError: If a reference contains an out-of-range or unknown ID.
        """
        return [CachedSample(*sample) for sample in self._inner.get_items(refs)]

    def set_epoch_len(self, epoch_len: int) -> None:
        """Set how many samples each future iterator emits before stopping.

        `epoch_len` must be at least 1. The active metadata table remains the
        sampling population; this method changes only the finite window length.
        Existing iterators keep their snapshot.

        With `ReaderConfig.shuffle=False`, future iterators continue from the
        current cyclic active-row cursor. With `ReaderConfig.shuffle=True`,
        future iterators continue from the current multinomial draw stream.
        `update_metadata` resets the cursor or draw stream and sets `epoch_len`
        to the new table row count. Call `set_epoch_len` afterward to override it.
        """
        if epoch_len < 1:
            raise ValueError("epoch_len must be at least 1")
        self._inner.set_epoch_len(epoch_len)
        self._recipe = replace(self._recipe, sample_count=len(self._inner))

    def to_torch_iterable_dataset(self) -> SizedTorchIterableDataset:
        """Return a sized `torch.utils.data.IterableDataset` view.

        The adapter yields the same `CachedSample` objects as DatasetRT's
        normal iterator and implements `__len__`, so PyTorch consumers can use
        it with `DataLoader` while keeping domain decoding in Python.

        Raises:
            ImportError: If PyTorch is not installed in the active environment.
        """
        return to_torch_iterable_dataset(self)

    @overload
    def to_torch_dataloader(
        self,
        *,
        batch_size: PositiveInt = 1,
        sample_transform_fn: Callable[[CachedSample], T],
        collate_fn: Callable[[list[T]], BatchT],
        shuffle: bool = True,
        seed: int | Literal["random"] = "random",
        samples_per_epoch: PositiveInt | None = None,
        worker_partition: Literal["split", "replicate"] | None = None,
        work_dir: DirectoryPath | None = None,
        num_workers: int | Literal["auto"] = "auto",
        drop_last: bool = False,
        pin_memory: bool = False,
        timeout: float = 0,
        native_num_workers: int | Literal["auto"] = "auto",
        multiprocessing_context: Literal["inherit", "fork", "spawn", "forkserver"]
        | BaseContext = "spawn",
        worker_init_fn: Callable[[int], None] | None = None,
        prefetch_factor: int | Literal["auto"] = "auto",
        persistent_workers: bool | Literal["auto"] = "auto",
        verbose: bool = True,
        dataloader_kwargs: Mapping[str, object] | None = None,
    ) -> DataLoader[CachedSample | T]:
        """Collate lists of transformed samples into a caller-defined result."""
        ...

    @overload
    def to_torch_dataloader(
        self,
        *,
        batch_size: PositiveInt = 1,
        sample_transform_fn: None = None,
        collate_fn: Callable[[list[CachedSample]], BatchT],
        shuffle: bool = True,
        seed: int | Literal["random"] = "random",
        samples_per_epoch: PositiveInt | None = None,
        worker_partition: Literal["split", "replicate"] | None = None,
        work_dir: DirectoryPath | None = None,
        num_workers: int | Literal["auto"] = "auto",
        drop_last: bool = False,
        pin_memory: bool = False,
        timeout: float = 0,
        native_num_workers: int | Literal["auto"] = "auto",
        multiprocessing_context: Literal["inherit", "fork", "spawn", "forkserver"]
        | BaseContext = "spawn",
        worker_init_fn: Callable[[int], None] | None = None,
        prefetch_factor: int | Literal["auto"] = "auto",
        persistent_workers: bool | Literal["auto"] = "auto",
        verbose: bool = True,
        dataloader_kwargs: Mapping[str, object] | None = None,
    ) -> DataLoader[CachedSample | T]:
        """Collate lists of cache records without a sample transform."""
        ...

    @overload
    def to_torch_dataloader(
        self,
        *,
        batch_size: PositiveInt = 1,
        sample_transform_fn: Callable[[CachedSample], T] | None = None,
        collate_fn: None = None,
        shuffle: bool = True,
        seed: int | Literal["random"] = "random",
        samples_per_epoch: PositiveInt | None = None,
        worker_partition: Literal["split", "replicate"] | None = None,
        work_dir: DirectoryPath | None = None,
        num_workers: int | Literal["auto"] = "auto",
        drop_last: bool = False,
        pin_memory: bool = False,
        timeout: float = 0,
        native_num_workers: int | Literal["auto"] = "auto",
        multiprocessing_context: Literal["inherit", "fork", "spawn", "forkserver"]
        | BaseContext = "spawn",
        worker_init_fn: Callable[[int], None] | None = None,
        prefetch_factor: int | Literal["auto"] = "auto",
        persistent_workers: bool | Literal["auto"] = "auto",
        verbose: bool = True,
        dataloader_kwargs: Mapping[str, object] | None = None,
    ) -> DataLoader[CachedSample | T]:
        """Delegate to Torch default collation when no custom callback is supplied."""
        ...

    def to_torch_dataloader(
        self,
        *,
        shuffle: bool = True,
        seed: int | Literal["random"] = "random",
        samples_per_epoch: PositiveInt | None = None,
        worker_partition: Literal["split", "replicate"] | None = None,
        work_dir: DirectoryPath | None = None,
        batch_size: PositiveInt = 1,
        num_workers: int | Literal["auto"] = "auto",
        sample_transform_fn: Callable[[CachedSample], T] | None = None,
        collate_fn: (
            Callable[[list[T]], BatchT] | Callable[[list[CachedSample]], BatchT] | None
        ) = None,
        drop_last: bool = False,
        pin_memory: bool = False,
        timeout: float = 0,
        native_num_workers: int | Literal["auto"] = "auto",
        multiprocessing_context: Literal["inherit", "fork", "spawn", "forkserver"]
        | BaseContext = "spawn",
        worker_init_fn: Callable[[int], None] | None = None,
        prefetch_factor: int | Literal["auto"] = "auto",
        persistent_workers: bool | Literal["auto"] = "auto",
        verbose: bool = True,
        dataloader_kwargs: Mapping[str, object] | None = None,
    ) -> DataLoader[CachedSample | T]:
        """Build a finite PyTorch DataLoader for training or evaluation.

        Construction-time safety contract:

        - Resolved num_workers>0 requires persistent workers. Keep
          persistent_workers="auto" or True; False raises ValueError. With
          num_workers=0, "auto" resolves to False and True raises ValueError.
        - shuffle=False with worker_partition="replicate" raises ValueError
          when multiple consumers have positive sample quotas. Consumers span
          distributed ranks and their loading workers, or the rank's main
          process when num_workers=0. Use "split" for sequential partitioning.
        - drop_last=True requires samples_per_epoch >= world_size * batch_size;
          otherwise ValueError prevents a zero-batch epoch. For example, seven
          global samples, four ranks, and batch size two require at least eight
          samples. Increase the budget, reduce batch size/ranks, or disable dropping.
        - WORLD_SIZE>1 requires an initialized default torch.distributed process
          group before this call; otherwise RuntimeError prevents each rank
          silently planning as a standalone reader.

        Reuse the same loader across epochs to retain sampling progress. Creating
        a new loader with the same explicit seed and topology restarts its stream.
        seed="random" chooses randomness once per loader, not once per epoch.
        verbose=False does not disable safety checks. Errors never silently change
        persistence, partitioning, shuffle, or the dropping policy.

        ``samples_per_epoch`` counts global samples before batching,
        not batches or optimizer steps. None inherits ``len(self)`` at loader
        construction, including any ``set_epoch_len`` override. A positive integer
        overrides that inherited count for this loader. Sequential readers wrap
        around their population when necessary. Later changes to the source
        dataset do not change an existing loader's sample budget.
        The inherited or explicit count must be between 1 and
        min(sys.maxsize, 2**53), keeping PyTorch's batch-length calculation exact.

        With one training process, ``len(loader)`` is exact: with batch size B
        and sample budget N it is ceil(N / B), or floor(N / B) with
        ``drop_last=True``. For example, N=10
        and B=3 yields four batches, or three when dropping the incomplete batch.
        ``batch_size`` must be a positive integer no larger than sys.maxsize;
        None is not supported.
        Worker quotas consist of whole batches plus at most one incomplete batch.
        Increasing ``num_workers`` neither multiplies N nor adds dropped tails.
        Workers without an assigned quota yield nothing.

        With an initialized default distributed group of R training processes,
        each receives ceil(N/R) samples when drop_last=False, or
        B*floor(N/(R*B)) when drop_last=True. All report the same batch length.
        A remainder pads the global count or discards samples respectively;
        process zero warns with requested and effective counts. For N=1000,
        R=3, B=32, each gets 334 samples and 11 batches, or 320 samples and
        10 batches when dropping tails. If dropping would leave zero batches,
        construction raises ValueError instead of returning an empty loader.

        ``worker_partition=None`` (the default) selects replicate for shuffled
        training and split for sequential reading. Replicate preserves global
        weighted frequencies. Consumers share immutable mapped sampling columns;
        untouched full populations use an implicit unit-weight representation.

        ``worker_partition="split"`` divides active row positions across training
        processes, then their loading workers. Padding may repeat row positions.
        With ``shuffle=False``, metadata stays in its existing order and workers
        read their populations sequentially. With ``shuffle=True``, metadata rows
        use one common seeded ordering before splitting, then each worker samples
        its own population by weight with replacement. Randomized splits
        improve the weight mix but do not guarantee the global weighted frequency:
        worker quotas follow batch counts, not partition weight sums.

        ``worker_partition="replicate"`` gives every worker the full population
        while sharing the same total sample budget. With shuffle=True,
        each worker samples by weight with replacement. With shuffle=False,
        multiple active consumers are rejected because each would start at the
        beginning and duplicate sequential samples.
        With one training process and one consumer, both modes use the full population.
        Torch interleaves worker batches; multiworker output need not match global
        metadata order. Weights do not affect sequential reads.

        An integer ``seed`` is accepted only with shuffle=True; otherwise
        ValueError avoids silently ignoring it. An explicit seed reproduces fresh
        loaders with the same worker topology. "random" (the default) selects
        randomness once during construction and is unused for sequential reading.
        None is not accepted as a seed or worker-count mode.
        Repeated passes reuse native state in the main process or persistent
        workers and continue their draw streams/cursors. Restarting workers would
        reconstruct fresh readers with the same saved seed and reset draw offset
        or sequential cursor each pass, repeating the same sample sequence when
        metadata is unchanged. seed="random" would not prevent this, because its
        randomness is chosen once per loader. Short epochs would therefore keep
        omitting the same population rows. With num_workers>0, use
        persistent_workers="auto" (the default) to continue across epochs; explicit
        False raises ValueError for all positive worker counts, including split
        populations.
        With num_workers=0 the reader stays in the main process and continues
        without persistent workers; auto disables the worker-only flag in that mode.
        Explicit persistent_workers=True requires positive loading workers.
        Split populations are fixed for the loader's lifetime.

        Construction saves a config and active metadata Arrow without loading
        payloads or creating a consuming native reader. Parent edits do not change
        snapshots. Workers receive the config path and compact partition instructions,
        map shared metadata and sampling snapshots without rebuilding population-sized
        sampling arrays. They do not query
        distributed groups. With shuffle=True and seed="random", training processes
        agree a random partition seed during construction; construct loaders in
        the same order with the same global budget and batch size on every process.
        Each worker uses a distinct derived sampling seed.

        ``work_dir`` is an existing directory for exported construction artifacts.
        Each loader creates its own subdirectory there, retained for inspection
        or reconstruction. None creates a managed temporary directory, removed
        when the parent loader and its active iterators release their dataset.
        Keep artifacts immutable and accessible to every consuming process.
        A hard process kill can leave temporary artifacts behind.
        Native setup happens on first consumption, or before worker_init_fn in
        each worker. num_workers="auto" selects up to four Torch processes from
        the CPU budget per local rank minus one; a one-CPU budget selects zero.
        This leaves room in the process-count heuristic for training, but does not
        reserve CPUs or account for other workload threads. Explicit zero keeps
        loading in the main process and allows non-picklable local transforms.
        native_num_workers="auto" then selects 1–4 Rust reader threads per consumer.
        Both modes share one budget observation from CPU affinity and visible
        cgroup v1/v2 quota and CPU-set limits, divided among consumers and local ranks.
        LOCAL_WORLD_SIZE supplies local rank count; absent launcher information
        conservatively uses distributed world size. Explicit positive integers
        override detection. Fractional quotas round down with a one-thread
        minimum; unreadable limits warn and fall back to one CPU. Automatic
        counts can vary across machines; fix both counts for reproducible topology.
        This is a resource
        budget, not a throughput guarantee. Queues remain bounded
        by ReaderConfig.prefetch_size. With num_workers>0, sample_transform_fn
        is checked for picklability before export or worker startup, for every
        start method. Other callbacks must also be picklable for spawn/forkserver.
        Successful serialization does not guarantee child imports will succeed;
        startup and callback errors propagate rather than replacing samples.

        persistent_workers="auto" enables persistence exactly when loading
        workers exist. prefetch_factor="auto" selects two batches per loading
        worker, or disables prefetch for main-process loading. Explicit prefetch
        must be a positive integer with loading workers. None is not accepted
        for either selection mode.

        verbose=True reports resolved sampling seeds, process/native thread
        counts, partition, persistence, prefetching, and reader starts/passes.
        Initial reader starts report sampling_reset=True; repeated passes retain
        the reader PID and report continued sampling.
        Events use INFO on the standard logger "dataset_rt.loader", respecting
        application handlers and filters; unconfigured processes use stderr.
        verbose=False suppresses lifecycle diagnostics but never configuration
        errors.
        Logs describe configured budgets, not measured thread activity or exact
        native draw offsets. Sampling seeds do not seed random user transforms.

        dataloader_kwargs forwards additional PyTorch options, for example
        {"in_order": False}. Keys matching explicit helper arguments, dataset,
        sampler, or batch_sampler are rejected. PyTorch validates remaining keys.
        in_order=False allows completion-order batches and can affect reproducibility.

        Collation always receives a list, including when batch_size=1. The list
        contains transformed samples if sample_transform_fn is supplied, otherwise
        CachedSample values. multiprocessing_context selects how workers start:
        "spawn" (the default), "fork", "forkserver", or a multiprocessing BaseContext
        object. "inherit" uses Python's platform default. With num_workers=0,
        the context is omitted because no subprocesses are created. Resolved pinning,
        timeout, prefetch, and worker lifetime follow ordinary PyTorch semantics. PyTorch is optional
        until called.
        """
        from dataset_rt.integrations.loader import make_dataloader

        return make_dataloader(
            self,
            shuffle=shuffle,
            seed=seed,
            samples_per_epoch=samples_per_epoch,
            worker_partition=worker_partition,
            work_dir=work_dir,
            batch_size=batch_size,
            num_workers=num_workers,
            sample_transform_fn=sample_transform_fn,
            collate_fn=collate_fn,
            drop_last=drop_last,
            pin_memory=pin_memory,
            timeout=timeout,
            native_num_workers=native_num_workers,
            multiprocessing_context=multiprocessing_context,
            worker_init_fn=worker_init_fn,
            prefetch_factor=prefetch_factor,
            persistent_workers=persistent_workers,
            verbose=verbose,
            dataloader_kwargs=dataloader_kwargs,
        )

    def samples_metadata(self) -> pl.DataFrame:
        """Compatibility alias for `get_metadata`.

        Returns the same active metadata table as `get_metadata`. Prefer
        `get_metadata` in new code.
        """
        return self.get_metadata()

    def get_metadata(self) -> pl.DataFrame:
        """Return the in-memory metadata table that controls future iterators.

        Contract:

        - Returns a Polars `DataFrame` with shared immutable buffers; editing it does not mutate the
          dataset until the whole frame is passed to `update_metadata`.
        - Columns are `cache_id`, `sample_id`, every metadata column stored in
          the cache, `weight`, and any extra columns preserved from the previous
          `update_metadata` call.
        - `cache_id` is persisted in v3 manifests. Legacy v2 caches use their
          supplied path positions until explicit manifest migration. `sample_id`
          is the physical row inside that cache.
        - Each row is one active sampling row. Duplicate `(cache_id, sample_id)`
          rows are allowed and represent repeated entries for the same physical
          sample.
        - `len(dataset)` equals the configured epoch length. By default it
          matches the active row count, including duplicate rows.
        - Original cache metadata is mapped lazily on first access. Later calls
          share the retained Arrow buffers. No cache files are rewritten.
        """
        return decode_arrow_metadata(self._inner)

    def set_samples_metadata(self, metadata: pl.DataFrame) -> None:
        """Compatibility alias for `update_metadata`.

        Applies the same validation and runtime-only update semantics as
        `update_metadata`. Prefer `update_metadata` in new code.
        """
        self.update_metadata(metadata)

    def update_metadata(self, metadata: pl.DataFrame) -> None:
        """Replace the Rust-owned active metadata table for future iterators.

        Input contract:

        - `metadata` must be a Polars `DataFrame`.
        - Required columns are `cache_id`, `sample_id`, every metadata column
          stored in the cache, and `weight`.
        - `cache_id` and `sample_id` must be non-null integer columns that map
          to known physical cache samples.
        - Stored metadata columns must be present with the same Arrow types as
          the immutable cache metadata schema.
        - `weight` must be a non-null numeric column, and every value must be
          positive and finite.
        - Extra columns are allowed and preserved in runtime memory; they are
          returned by the next `get_metadata` call.

        Row semantics:

        - Rows absent from `metadata` are removed from the active sampling
          space and excluded from future iterators.
        - Duplicate `(cache_id, sample_id)` rows are allowed. Each duplicate is
          a separate active row that points to the same immutable physical
          sample, useful for row-duplication balancing or OHEM.
        - `len(dataset)` becomes the new table row count, replacing any previous
          `set_epoch_len` override.
        - With `ReaderConfig(shuffle=False)`, future iterators emit active rows
          exactly in table order, including duplicates.
        - With `ReaderConfig.shuffle=True`, future iterators sample with
          replacement over active rows using each row's `weight`.

        Mutation boundary:

        - Rust validates the full table before replacing runtime state; a
          validation error leaves the previous active table intact.
        - The update is runtime-only and does not rewrite `metadata.arrow`,
          `index.bin`, shards, or manifests.
        - Iterators created before this call keep their existing snapshot;
          iterators created after this call use the new active table.
        """
        # Arrow owners are retained only after native validation accepts the entire update.
        self._restore_metadata(MetadataSnapshot(metadata.to_arrow()))
