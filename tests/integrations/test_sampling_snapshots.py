"""Shared sampling artifacts preserve released worker streams and metadata views."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, NamedTuple

import polars as pl
import pytest
from torch.utils.data import get_worker_info

from dataset_rt import CacheInput, CacheWriteSuccess, DatasetRuntime, ReaderConfig, WriterConfig
from dataset_rt.dataset import CachedDataset
from dataset_rt.integrations import loader as loader_module
from dataset_rt.integrations.loader import ReaderAdapter
from dataset_rt.reconstruction import (
    load_configuration,
    load_metadata,
    sampling_snapshot_path,
    select_population,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from dataset_rt import CachedSample
    from dataset_rt.integrations.loading import WorkerPlan
    from dataset_rt.records import MetadataSnapshot


class Source:
    """Distinguish samples across multiple independent physical caches."""

    def __init__(self, name: str) -> None:
        """Fix immutable source identity for this cache writer."""
        self.name = name

    def __iter__(self) -> Iterator[CacheInput]:
        """Keep fixture payloads small while metadata exercises active row selection."""
        for index in range(37):
            yield CacheInput(str(index).encode(), {"index": index})


class Draw(NamedTuple):
    """Identify the real consumer and delivered physical sample."""

    worker: int
    cache: int
    sample: int


def observe(sample: CachedSample) -> Draw:
    """Observe actual DataLoader process identity without carrying native objects."""
    info = get_worker_info()
    return Draw(0 if info is None else info.id, sample.cache_id, sample.sample_id)


def collate(samples: list[Draw]) -> list[Draw]:
    """Retain explicit observations across Torch's collation boundary."""
    return samples


@pytest.fixture
def dataset(tmp_path: Path) -> CachedDataset:
    """Create multiple caches with stable public identities and bounded reader buffers."""
    runtime = DatasetRuntime(num_workers=1)
    results = runtime.write_cache(
        [Source("first"), Source("second")],
        tmp_path,
        writer_config=WriterConfig(show_progress=False),
    )
    paths = []
    for result in results:
        assert isinstance(result, CacheWriteSuccess)
        paths.append(result.path)
    return runtime.cached_dataset(paths, reader_config=ReaderConfig(seed=17, prefetch_size=2))


@pytest.mark.parametrize("kind", ["original", "ones", "weighted", "duplicates"])
@pytest.mark.parametrize("partition", ["replicate", "split"])
@pytest.mark.parametrize("workers", [0, 2])
def test_worker_draws_match_legacy_reconstruction(
    dataset: CachedDataset,
    kind: str,
    partition: Literal["replicate", "split"],
    workers: int,
    tmp_path: Path,
) -> None:
    """Compare each consumer's continued draws to the unchanged legacy reconstruction path."""
    if kind != "original":
        metadata = dataset.get_metadata()
        if kind in ("weighted", "duplicates"):
            metadata = metadata.with_columns(((pl.col("index") + 1) ** 2).alias("weight"))
        if kind == "duplicates":
            metadata = pl.concat([metadata.slice(5, 15).reverse(), metadata.slice(7, 4)])
        dataset.update_metadata(metadata)
    loader = dataset.to_torch_dataloader(
        seed=19,
        samples_per_epoch=24,
        batch_size=3,
        num_workers=workers,
        native_num_workers=1,
        worker_partition=partition,
        sample_transform_fn=observe,
        collate_fn=collate,
        verbose=False,
    )
    adapter = loader.dataset
    assert isinstance(adapter, ReaderAdapter)
    export = tmp_path / "reference"
    export.mkdir()
    reference_path = dataset.dump_config(export)
    config = load_configuration(reference_path)
    metadata = load_metadata(reference_path, config)
    actual = [draw for _ in range(2) for batch in loader for draw in batch]
    for plan in adapter.partitions:
        selected = select_population(
            metadata,
            offset=plan.offset,
            length=plan.population_size,
            partition_seed=plan.partition_seed,
        )
        reference_config = config.model_copy(
            update={
                "epoch_len": plan.sample_count,
                "reader_config": config.reader_config.model_copy(update={"seed": plan.seed}),
            }
        )
        reference = CachedDataset._from_configuration(reference_config, selected)
        expected = [(sample.cache_id, sample.sample_id) for _ in range(2) for sample in reference]
        assert [
            (draw.cache, draw.sample) for draw in actual if draw.worker == plan.worker_id
        ] == expected
    artifacts = list(adapter.config_path.parent.glob("sampling-*.bin"))
    assert len(artifacts) == len(
        {(plan.offset, plan.population_size) for plan in adapter.partitions}
    )
    if kind == "original" and partition == "replicate":
        assert [path.stat().st_size for path in artifacts] == [64]
        assert not (adapter.config_path.parent / "metadata.arrow").exists()
        worker = adapter._create_dataset(adapter.partitions[0])
        assert worker.get_metadata().equals(dataset.get_metadata())
    else:
        assert (adapter.config_path.parent / "metadata.arrow").is_file()
    assert not (adapter.config_path.parent / "partition-order.npy").exists()


def test_worker_setup_bypasses_metadata_vector_restore(
    dataset: CachedDataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Loading a prepared population never calls the legacy dense metadata restoration path."""
    loader = dataset.to_torch_dataloader(
        num_workers=0,
        samples_per_epoch=8,
        sample_transform_fn=observe,
        collate_fn=collate,
        verbose=False,
    )

    def unexpected_restore(self: CachedDataset, snapshot: MetadataSnapshot) -> None:
        """Fail if worker setup starts building dense physical-index and weight arrays."""
        raise AssertionError("legacy metadata restoration used")

    monkeypatch.setattr(CachedDataset, "_restore_metadata", unexpected_restore)
    assert sum(len(batch) for batch in loader) == 8


def test_mapped_selection_metadata_and_export_remain_compatible(
    dataset: CachedDataset, tmp_path: Path
) -> None:
    """Selected metadata retains custom columns, duplicates, ordering, and export compatibility."""
    table = (
        dataset.get_metadata().slice(3, 9).reverse().with_columns(pl.lit("custom").alias("extra"))
    )
    dataset.update_metadata(pl.concat([table, table.slice(0, 2)]))
    loader = dataset.to_torch_dataloader(
        num_workers=0, samples_per_epoch=4, worker_partition="split", seed=13, verbose=False
    )
    adapter = loader.dataset
    assert isinstance(adapter, ReaderAdapter)
    plan = adapter.partitions[0]
    config = load_configuration(adapter.config_path)
    metadata = load_metadata(adapter.config_path, config)
    worker = adapter._create_dataset(plan)
    expected = pl.from_arrow(
        select_population(
            metadata,
            offset=plan.offset,
            length=plan.population_size,
            partition_seed=plan.partition_seed,
        )
    )
    assert isinstance(expected, pl.DataFrame)
    assert worker.get_metadata().equals(expected)
    export = tmp_path / "worker-export"
    export.mkdir()
    restored = CachedDataset.from_config(worker.dump_config(export))
    assert restored.get_metadata().equals(expected)
    assert sampling_snapshot_path(adapter.config_path, plan.offset, plan.population_size).is_file()


def test_bad_snapshot_inputs_preserve_existing_dataset(
    dataset: CachedDataset, tmp_path: Path
) -> None:
    """Reject invalid parent inputs and mismatched metadata before changing native state."""
    import pyarrow as pa

    metadata = dataset.get_metadata().to_arrow()
    count = metadata.num_rows
    invalid_orders = [
        pa.table({"row_index": pa.array([0], type=pa.uint64())}),
        pa.table({"row_index": pa.array([None] * count, type=pa.uint64())}),
        pa.table({"row_index": pa.array([count] * count, type=pa.uint64())}),
    ]
    for index, order in enumerate(invalid_orders):
        with pytest.raises(ValueError, match="length mismatch|out of range"):
            dataset._inner.export_sampling_snapshot(
                str(tmp_path / f"bad-{index}.bin"), 0, count, order.__arrow_c_stream__()
            )
    with pytest.raises(ValueError, match="length mismatch"):
        dataset._inner.export_sampling_snapshot(str(tmp_path / "empty.bin"), 0, 0)
    path = tmp_path / "valid.bin"
    dataset._inner.export_sampling_snapshot(str(path), 0, count)
    with pytest.raises(ValueError, match="expected 74, actual 1"):
        dataset._inner.open_sampling_snapshot(str(path), metadata.slice(0, 1).__arrow_c_stream__())
    explicit = tmp_path / "explicit.bin"
    dataset._inner.export_sampling_snapshot(str(explicit), 1, count - 1)
    with pytest.raises(ValueError, match="explicit sampling snapshot requires exported metadata"):
        dataset._inner.open_sampling_snapshot(str(explicit), None)
    assert dataset.get_metadata().to_arrow().equals(metadata)
    assert not list(tmp_path.glob("*.partial"))


def test_reexport_preserves_original_weights_and_old_iterators(
    dataset: CachedDataset, tmp_path: Path
) -> None:
    """Retain iterator ownership across updates and preserve weights through nested exports."""
    dataset.update_metadata(
        dataset.get_metadata().with_columns(
            ((pl.col("index") % 5 + 1).cast(pl.Float64) / 7).alias("weight")
        )
    )
    loader = dataset.to_torch_dataloader(seed=17, num_workers=0, samples_per_epoch=8, verbose=False)
    adapter = loader.dataset
    assert isinstance(adapter, ReaderAdapter)
    worker = adapter._create_dataset(adapter.partitions[0])
    before = worker.get_metadata()
    nested = worker.to_torch_dataloader(
        seed=17,
        num_workers=0,
        samples_per_epoch=8,
        verbose=False,
        sample_transform_fn=observe,
        collate_fn=collate,
    )
    original = iter(worker)
    first = next(original)
    export = tmp_path / "reference"
    export.mkdir()
    reference = CachedDataset.from_config(worker.dump_config(export))
    expected = [(sample.cache_id, sample.sample_id) for sample in reference]
    worker.update_metadata(before.head(1))
    continued = [
        (first.cache_id, first.sample_id),
        *((sample.cache_id, sample.sample_id) for sample in original),
    ]
    assert continued == expected
    assert [(draw.cache, draw.sample) for batch in nested for draw in batch] == expected


@pytest.mark.parametrize("edited", [False, True])
def test_metadata_update_during_export_cannot_mix_snapshots(
    dataset: CachedDataset, monkeypatch: pytest.MonkeyPatch, edited: bool
) -> None:
    """Abort both compact and Arrow loader construction if metadata changes during preparation."""
    if edited:
        dataset.update_metadata(dataset.get_metadata())
    original = loader_module.prepare_sampling_snapshots

    def update_after_export(
        source: CachedDataset, path: Path, plans: tuple[WorkerPlan, ...], revision: int
    ) -> None:
        """Inject a same-length weight update between metadata and sampling exports."""
        source.update_metadata(source.get_metadata().with_columns(pl.lit(2.0).alias("weight")))
        original(source, path, plans, revision)

    monkeypatch.setattr(loader_module, "prepare_sampling_snapshots", update_after_export)
    with pytest.raises(ValueError, match="metadata changed during loader construction"):
        dataset.to_torch_dataloader(num_workers=0, samples_per_epoch=8, verbose=False)
