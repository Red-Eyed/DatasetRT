"""Artifact reconstruction, compact transport, and parent-owned output lifetimes."""

from __future__ import annotations

import gc
import json
import multiprocessing
import os
import pickle
import signal
import warnings
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import polars as pl
import pyarrow as pa
import pytest
from polars.testing import assert_frame_equal
from pydantic import ValidationError
from torch.utils.data import get_worker_info

from dataset_rt import (
    CachedDataset,
    CacheInput,
    CacheWriteSuccess,
    DatasetRuntime,
    ReaderConfig,
    reconstruction,
)
from dataset_rt._dataset_rt import _LoaderArtifacts
from dataset_rt.config import WriterConfig
from dataset_rt.integrations.loader import LocalReader, ReaderAdapter
from dataset_rt.integrations.loading import ReplicaIdentity, rank_budget
from dataset_rt.metadata import arrow_metadata
from dataset_rt.records import MetadataSnapshot

if TYPE_CHECKING:
    from collections.abc import Iterator
    from multiprocessing.connection import Connection

    from dataset_rt.records import CachedSample


class Source:
    """Stream physical identities without holding a sample collection."""

    name = "reconstruction"

    def __iter__(self) -> Iterator[CacheInput]:
        """Supply stable payloads for independent reconstructed readers."""
        for index in range(10):
            yield CacheInput(str(index).encode(), {"index": index})


@dataclass
class ScaleSource:
    """Stream enough rows per cache to exercise bounded metadata export chunks."""

    name: str

    def __iter__(self) -> Iterator[CacheInput]:
        """Generate metadata without retaining Python rows in the test producer."""
        for index in range(70_000):
            yield CacheInput(str(index).encode(), {"index": index, "label": "train"})


@pytest.fixture
def large_dataset(tmp_path: Path) -> CachedDataset:
    """Build multiple caches spanning several export chunks with a streaming producer."""
    runtime = DatasetRuntime(num_workers=2)
    results = runtime.write_cache(
        [ScaleSource("first"), ScaleSource("second")],
        tmp_path,
        writer_config=WriterConfig(show_progress=False),
    )
    assert all(isinstance(result, CacheWriteSuccess) for result in results)
    paths = [result.path for result in results if isinstance(result, CacheWriteSuccess)]
    return runtime.cached_dataset(paths, reader_config=ReaderConfig(seed=0, shuffle=False))


@pytest.fixture
def dataset(tmp_path: Path) -> CachedDataset:
    """Retain native source state while constructing independent artifacts."""
    runtime = DatasetRuntime(num_workers=2)
    result = runtime.write_cache(
        Source(), tmp_path, writer_config=WriterConfig(show_progress=False)
    )[0]
    assert isinstance(result, CacheWriteSuccess)
    return runtime.cached_dataset([result.path], reader_config=ReaderConfig(seed=7, shuffle=False))


def collate(samples: list[CachedSample]) -> list[int]:
    """Expose bounded batch payloads without Torch's default record collation."""
    return [int(sample.data) for sample in samples]


def test_round_trip_preserves_snapshot_and_epoch(dataset: CachedDataset, tmp_path: Path) -> None:
    """Restore duplicate rows, extras, weights, and epoch overrides with fresh cursors."""
    original = dataset.get_metadata()
    frame = pl.concat([original.slice(8, 1), original.slice(1, 1), original.slice(8, 1)])
    frame = frame.with_columns(pl.Series("weight", [3.0, 1.0, 6.0]), pl.lit("kept").alias("extra"))
    dataset.update_metadata(frame)
    dataset.set_epoch_len(7)
    export = tmp_path / "export"
    export.mkdir()
    config = dataset.dump_config(export)
    assert set(path.name for path in export.iterdir()) == {"dataset.json", "metadata.arrow"}
    dataset.update_metadata(original)
    restored = CachedDataset.from_config(config)
    assert_frame_equal(restored.get_metadata(), frame)
    assert len(restored) == 7
    assert restored._runtime_num_workers == 2
    assert [sample.sample_id for sample in restored] == [8, 1, 8, 8, 1, 8, 8]
    assert [sample.sample_id for sample in CachedDataset.from_config(config)] == [
        8,
        1,
        8,
        8,
        1,
        8,
        8,
    ]
    relocated = tmp_path / "moved"
    export.rename(relocated)
    assert_frame_equal(CachedDataset.from_config(relocated / config.name).get_metadata(), frame)


def test_export_refuses_overwrite(dataset: CachedDataset, tmp_path: Path) -> None:
    """Existing snapshots remain byte-for-byte unchanged after a rejected export."""
    directory = tmp_path / "export"
    directory.mkdir()
    config = dataset.dump_config(directory)
    before = config.read_bytes()
    with pytest.raises(FileExistsError):
        dataset.dump_config(directory)
    assert config.read_bytes() == before


def test_extra_column_types_survive_selection(dataset: CachedDataset, tmp_path: Path) -> None:
    """Primitive and nested extras retain their logical types through shuffled selection."""
    frame = dataset.get_metadata().with_columns(
        pl.lit(date(2026, 10, 10)).alias("day"),
        pl.lit(datetime(2026, 10, 10, 12)).alias("timestamp"),
        pl.lit(["a", "b"]).alias("labels"),
        pl.struct(pl.col("index"), pl.lit("kept").alias("text")).alias("record"),
    )
    dataset.update_metadata(frame)
    directory = tmp_path / "export"
    directory.mkdir()
    assert_frame_equal(
        CachedDataset.from_config(dataset.dump_config(directory)).get_metadata(), frame
    )
    loader = dataset.to_torch_dataloader(num_workers=0, shuffle=True, seed=7, collate_fn=collate)
    assert len(list(loader)) == 10


def test_native_validation_rejects_bad_saved_weights(
    dataset: CachedDataset, tmp_path: Path
) -> None:
    """Editing a saved artifact cannot bypass Rust's authoritative weight validation."""
    directory = tmp_path / "export"
    directory.mkdir()
    config = dataset.dump_config(directory)
    frame = dataset.get_metadata().with_columns(pl.lit(-1.0).alias("weight"))
    with pa.OSFile(str(directory / "metadata.arrow"), "wb") as stream:
        table = frame.to_arrow()
        with pa.ipc.new_file(stream, table.schema) as writer:
            writer.write_table(table)
    with pytest.raises(ValueError, match="weight"):
        CachedDataset.from_config(config)


def test_file_directory_boundaries(dataset: CachedDataset, tmp_path: Path) -> None:
    """DirectoryPath and FilePath contracts fail before reader construction."""
    with pytest.raises(ValidationError):
        dataset.dump_config(tmp_path / "missing")
    with pytest.raises(ValidationError):
        CachedDataset.from_config(tmp_path)


@pytest.mark.parametrize("loader", [False, True])
def test_failed_export_cleans_only_owned_files(
    dataset: CachedDataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, loader: bool
) -> None:
    """A failed artifact write removes its partial output while preserving caller files."""
    directory = tmp_path / "export"
    directory.mkdir()
    sentinel = directory / "caller.txt"
    sentinel.write_text("keep", encoding="utf-8")

    def fail_sync(path: Path) -> None:
        """Simulate storage failure after a complete temporary metadata write."""
        raise OSError(f"cannot synchronize {path.name}")

    monkeypatch.setattr(reconstruction, "_sync_file", fail_sync)
    with pytest.raises(OSError, match="cannot synchronize"):
        if loader:
            dataset.to_torch_dataloader(num_workers=0, work_dir=directory)
        else:
            dataset.dump_config(directory)
    assert tuple(directory.iterdir()) == (sentinel,)


@pytest.mark.parametrize("corruption", ["metadata", "config", "rows", "version", "parquet"])
def test_broken_artifacts_fail_clearly(
    dataset: CachedDataset, tmp_path: Path, corruption: str
) -> None:
    """Incomplete, malformed, and incompatible snapshots never become usable readers."""
    directory = tmp_path / "export"
    directory.mkdir()
    config = dataset.dump_config(directory)
    if corruption == "metadata":
        (directory / "metadata.arrow").unlink()
    elif corruption == "config":
        config.write_text("invalid", encoding="utf-8")
    elif corruption == "parquet":
        data = json.loads(config.read_bytes())
        data["version"] = 1
        data["metadata_file"] = "metadata.parquet"
        config.write_text(json.dumps(data), encoding="utf-8")
    else:
        data = json.loads(config.read_bytes())
        data["row_count" if corruption == "rows" else "version"] = 11
        config.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        CachedDataset.from_config(config)


def test_transform_validation_precedes_export(dataset: CachedDataset, tmp_path: Path) -> None:
    """Reject local callbacks before creating output, while permitting serial callbacks."""
    with pytest.raises(TypeError, match="sample_transform_fn must be picklable"):
        dataset.to_torch_dataloader(
            num_workers=1, work_dir=tmp_path, sample_transform_fn=lambda sample: sample.data
        )
    assert not tuple(tmp_path.glob("dataset-rt-*"))
    loader = dataset.to_torch_dataloader(
        num_workers=0,
        shuffle=False,
        sample_transform_fn=lambda sample: int(sample.data),
        batch_size=2,
    )
    assert next(iter(loader)).tolist() == [0, 1]


def test_compact_pickle_does_not_include_metadata(dataset: CachedDataset) -> None:
    """Wide metadata increases artifact size without increasing worker control payloads."""
    first = dataset.to_torch_dataloader(shuffle=False, num_workers=4)
    assert isinstance(first.dataset, ReaderAdapter)
    baseline = len(pickle.dumps(first.dataset))
    frame = dataset.get_metadata().with_columns(pl.lit("x" * 1_000_000).alias("wide"))
    dataset.update_metadata(frame)
    second = dataset.to_torch_dataloader(shuffle=False, num_workers=4)
    assert isinstance(second.dataset, ReaderAdapter)
    assert abs(len(pickle.dumps(second.dataset)) - baseline) < 64
    assert len(pickle.dumps(second.dataset)) < 4096


def test_temporary_artifacts_follow_active_iterator(dataset: CachedDataset) -> None:
    """Deleting the loader cannot invalidate an iterator that still owns its dataset."""
    loader = dataset.to_torch_dataloader(num_workers=0, shuffle=False, collate_fn=collate)
    assert isinstance(loader.dataset, ReaderAdapter)
    directory = loader.dataset.config_path.parent
    iterator = iter(loader)
    del loader
    gc.collect()
    assert directory.exists()
    assert next(iterator) == [0]
    del iterator
    gc.collect()
    assert not directory.exists()


def assert_worker_artifact_lease(worker_id: int) -> None:
    """Verify Torch startup acquired a native lease before invoking user code."""
    info = get_worker_info()
    assert info is not None and info.id == worker_id
    assert isinstance(info.dataset, ReaderAdapter)
    state = info.dataset._state
    assert isinstance(state, LocalReader)
    assert state.lease is not None
    assert state.lease.directory == info.dataset.config_path.parent


@pytest.mark.parametrize("context", ["fork", "spawn"])
def test_temporary_artifacts_follow_worker_iterator(
    dataset: CachedDataset, context: Literal["fork", "spawn"]
) -> None:
    """Real persistent children finish before the final parent owner releases artifacts."""
    loader = dataset.to_torch_dataloader(
        shuffle=False,
        num_workers=1,
        multiprocessing_context=context,
        persistent_workers=True,
        collate_fn=collate,
        worker_init_fn=assert_worker_artifact_lease,
        timeout=15,
    )
    assert isinstance(loader.dataset, ReaderAdapter)
    directory = loader.dataset.config_path.parent
    iterator = iter(loader)
    assert next(iterator) == [0]
    del loader
    gc.collect()
    assert directory.exists()
    assert len(list(iterator)) == 9
    del iterator
    gc.collect()
    assert not directory.exists()


def test_explicit_work_dir_is_isolated_and_retained(dataset: CachedDataset, tmp_path: Path) -> None:
    """Independent loaders publish distinct snapshots under caller-owned output."""
    first = dataset.to_torch_dataloader(num_workers=0, shuffle=False, work_dir=tmp_path)
    second = dataset.to_torch_dataloader(num_workers=0, shuffle=False, work_dir=tmp_path)
    assert isinstance(first.dataset, ReaderAdapter) and isinstance(second.dataset, ReaderAdapter)
    paths = (first.dataset.config_path, second.dataset.config_path)
    assert paths[0] != paths[1]
    del first, second
    gc.collect()
    assert all(path.is_file() for path in paths)


def hold_artifact_lease(root: Path, directory: Path | None, control: Connection) -> None:
    """Hold a parent or worker lease in an independent process until released."""
    with control:
        artifacts = (
            _LoaderArtifacts.create(root, os.geteuid())
            if directory is None
            else _LoaderArtifacts.open(directory)
        )
        control.send(artifacts.directory)
        control.recv()
        del artifacts


@pytest.mark.parametrize("context_name", ["fork", "spawn"])
def test_managed_artifacts_reclaim_after_hard_kill(
    tmp_path: Path, context_name: Literal["fork", "spawn"]
) -> None:
    """An abandoned bundle survives active workers and is reclaimed on the next allocation."""
    existing = _LoaderArtifacts.create(tmp_path, os.geteuid())
    context = (
        multiprocessing.get_context("fork")
        if context_name == "fork"
        else multiprocessing.get_context("spawn")
    )
    owner_control, owner_child = context.Pipe()
    worker_control, worker_child = context.Pipe()
    owner = context.Process(target=hold_artifact_lease, args=(tmp_path, None, owner_child))
    owner.start()
    worker = None
    try:
        assert owner_control.poll(20)
        directory = Path(owner_control.recv())
        artifact = directory / "metadata.arrow"
        artifact.write_bytes(b"worker input")
        worker = context.Process(
            target=hold_artifact_lease, args=(tmp_path, directory, worker_child)
        )
        worker.start()
        assert worker_control.poll(20)
        assert worker_control.recv() == directory

        owner.kill()
        owner.join(20)
        assert owner.exitcode == -signal.SIGKILL
        live = _LoaderArtifacts.create(tmp_path, os.geteuid())
        assert artifact.read_bytes() == b"worker input"

        worker_control.send(None)
        worker.join(20)
        assert worker.exitcode == 0
        replacement = _LoaderArtifacts.create(tmp_path, os.geteuid())
        assert not directory.exists()
        assert existing.directory.is_dir()
        assert live.directory.is_dir()
        assert replacement.directory.is_dir()
        with pytest.raises(RuntimeError, match="open loader artifacts"):
            _LoaderArtifacts.open(directory)
    finally:
        for process in (owner, worker):
            if process is not None:
                if process.is_alive():
                    process.kill()
                process.join()
        for connection in (owner_control, owner_child, worker_control, worker_child):
            connection.close()


def test_managed_artifacts_ignore_unowned_entries(tmp_path: Path) -> None:
    """Recover interrupted allocation without following links or sweeping legacy directories."""
    legacy = tmp_path / "dataset-rt-example"
    legacy.mkdir()
    initial = _LoaderArtifacts.create(tmp_path, os.geteuid())
    root = initial.directory.parent
    interrupted = root / ("loader-" + "0" * 32)
    interrupted.mkdir()
    linked = root / ("loader-" + "1" * 32)
    linked.symlink_to(legacy, target_is_directory=True)
    unrelated = root / "user-data"
    unrelated.mkdir()

    other = _LoaderArtifacts.create(tmp_path, os.geteuid())
    assert not interrupted.exists()
    assert linked.is_symlink()
    assert legacy.is_dir()
    assert unrelated.is_dir()
    assert initial.directory.is_dir()
    assert other.directory.is_dir()
    with pytest.raises(ValueError, match="invalid managed loader directory"):
        _LoaderArtifacts.open(legacy)


def test_managed_artifacts_reject_shared_root(tmp_path: Path) -> None:
    """Reject an existing root accessible by other users before scanning it."""
    root = tmp_path / f"dataset-rt-managed-{os.geteuid()}"
    root.mkdir()
    root.chmod(0o755)
    untouched = root / ("loader-" + "0" * 32)
    untouched.mkdir()
    with pytest.raises(RuntimeError, match="prepare loader artifacts.*private directory"):
        _LoaderArtifacts.create(tmp_path, os.geteuid())
    assert untouched.is_dir()


def test_managed_artifacts_report_malformed_lease(tmp_path: Path) -> None:
    """Report an unreadable lease without deleting its bundle or disrupting a live loader."""
    active = _LoaderArtifacts.create(tmp_path, os.geteuid())
    damaged = active.directory.parent / ("loader-" + "0" * 32)
    lease = damaged / ".lease"
    lease.mkdir(parents=True)
    artifact = damaged / "metadata.arrow"
    artifact.write_bytes(b"retained until the lease can be checked")

    with pytest.raises(RuntimeError, match="reclaim loader artifacts") as error:
        _LoaderArtifacts.create(tmp_path, os.geteuid())
    assert str(damaged) in str(error.value)
    assert artifact.is_file()
    assert active.directory.is_dir()

    lease.rmdir()
    replacement = _LoaderArtifacts.create(tmp_path, os.geteuid())
    assert not damaged.exists()
    assert active.directory.is_dir()
    assert replacement.directory.is_dir()


def test_managed_artifacts_report_missing_temporary_root(tmp_path: Path) -> None:
    """Retain context if the system removes the temporary root before allocation."""
    missing = tmp_path / "missing"
    with pytest.raises(RuntimeError, match="prepare loader artifacts") as error:
        _LoaderArtifacts.create(missing, os.geteuid())
    assert str(missing) in str(error.value)


@pytest.mark.parametrize("drop_last,expected", [(False, 334), (True, 320)])
def test_global_budget_warns_only_in_rank_zero(drop_last: bool, expected: int) -> None:
    """The 1000/3/32 example gives identical quotas with one adjustment warning."""
    with warnings.catch_warnings(record=True) as emitted:
        warnings.simplefilter("always")
        quotas = [
            rank_budget(1000, ReplicaIdentity(rank=rank, world_size=3), 32, drop_last)
            for rank in range(3)
        ]
    assert quotas == [expected] * 3
    assert len(emitted) == 1
    assert f"effective {expected * 3}" in str(emitted[0].message)


def test_mapped_metadata_retains_shared_buffers(dataset: CachedDataset, tmp_path: Path) -> None:
    """Wide columns map without heap expansion and native import retains the same addresses."""
    frame = dataset.get_metadata().with_columns(
        pl.Series("wide", [f"{index}:" + "x" * 1_000_000 for index in range(10)])
    )
    dataset.update_metadata(frame)
    directory = tmp_path / "mapped"
    directory.mkdir()
    path = dataset.dump_config(directory)
    assert (directory / "metadata.arrow").stat().st_size > 10_000_000
    config = reconstruction.load_configuration(path)
    before = pa.total_allocated_bytes()
    table = reconstruction.load_metadata(path, config)
    restored = CachedDataset._from_configuration(config, table)
    exported = arrow_metadata(restored._inner)
    assert pa.total_allocated_bytes() - before < 100_000
    for original_chunk, exported_chunk in zip(
        table.column("wide").chunks, exported.column("wide").chunks, strict=True
    ):
        assert [buffer.address for buffer in original_chunk.buffers() if buffer is not None] == [
            buffer.address for buffer in exported_chunk.buffers() if buffer is not None
        ]
    del table, exported
    gc.collect()
    assert_frame_equal(restored.get_metadata(), frame)


@pytest.mark.parametrize("partition", ["split", "replicate"])
def test_worker_setup_avoids_ipc_and_metadata_gather(
    dataset: CachedDataset,
    monkeypatch: pytest.MonkeyPatch,
    partition: Literal["split", "replicate"],
) -> None:
    """A selected reader retains full mapped metadata and mapped sampling-row owners."""
    frame = dataset.get_metadata().with_columns(pl.lit("x" * 1_000_000).alias("wide"))

    def reject_ipc(table: pa.Table) -> bytes:
        """Fail if a scalable API reintroduces full-table serialization."""
        raise AssertionError(f"unexpected serialization of {table.num_rows} rows")

    monkeypatch.setattr(reconstruction, "metadata_ipc", reject_ipc)
    dataset.update_metadata(frame)
    loader = dataset.to_torch_dataloader(
        shuffle=True, seed=7, num_workers=0, collate_fn=collate, worker_partition=partition
    )
    assert isinstance(loader.dataset, ReaderAdapter)
    loader.dataset.setup()
    assert isinstance(loader.dataset._state, LocalReader)
    worker = loader.dataset._state.dataset
    snapshot = worker._reader_recipe().metadata
    assert isinstance(snapshot, MetadataSnapshot)
    assert snapshot.table.num_rows == 10
    if partition == "split":
        assert snapshot.selection is not None
        assert snapshot.selection.num_rows == 10
        expected = np.random.default_rng(7).permutation(10)
    else:
        assert snapshot.selection is not None
        expected = np.arange(10)
    np.testing.assert_array_equal(
        worker.get_metadata().get_column("sample_id").to_numpy(),
        expected,
    )


@pytest.mark.parametrize("seed", [0, 7, (1 << 64) - 1])
@pytest.mark.parametrize("offset,length", [(0, 10), (3, 4), (8, 5), (15, 24)])
def test_shared_permutation_matches_previous_order(
    dataset: CachedDataset, tmp_path: Path, seed: int, offset: int, length: int
) -> None:
    """Mapped shuffle preserves exact NumPy seed ordering, including cyclic padding."""
    path = dataset.dump_config(tmp_path)
    reconstruction.prepare_row_order(path, 10, seed)
    selection = reconstruction.population_selection(
        path, 10, offset=offset, length=length, partition_seed=seed
    )
    assert selection is not None
    expected = np.random.default_rng(seed).permutation(10)
    positions = (np.arange(length) + offset) % 10
    np.testing.assert_array_equal(selection.column(0).to_numpy(), expected[positions])


@pytest.mark.parametrize("rows", [[0, 10], [0, None], [-1, 0]])
def test_native_row_view_rejection_is_atomic(
    dataset: CachedDataset, rows: list[int | None]
) -> None:
    """Invalid row positions cannot replace the accepted population or cursor state."""
    table = arrow_metadata(dataset._inner)
    dtype = pa.int64() if -1 in rows else pa.uint64()
    selection = pa.table({"row_index": pa.array(rows, type=dtype)})
    with pytest.raises(ValueError):
        dataset._inner.update_metadata_arrow(
            table.__arrow_c_stream__(), selection.__arrow_c_stream__()
        )
    assert [sample.sample_id for sample in dataset] == list(range(10))


def test_selected_native_view_preserves_metadata_and_lifetime(
    dataset: CachedDataset, tmp_path: Path
) -> None:
    """Duplicate row views preserve extras, order, and old owners after later updates."""
    frame = dataset.get_metadata().with_columns(pl.lit("kept").alias("extra"))
    dataset.update_metadata(frame)
    path = dataset.dump_config(tmp_path)
    config = reconstruction.load_configuration(path)
    table = reconstruction.load_metadata(path, config)
    selection = pa.table({"row_index": pa.array([8, 1, 8], type=pa.uint64())})
    restored = CachedDataset._from_configuration(
        config.model_copy(update={"epoch_len": 3}), table, selection
    )
    del table, selection
    gc.collect()
    selected = restored.get_metadata()
    assert_frame_equal(
        selected, pl.concat([frame.slice(8, 1), frame.slice(1, 1), frame.slice(8, 1)])
    )
    old_iterator = iter(restored)
    assert next(old_iterator).sample_id == 8
    restored.update_metadata(frame)
    assert [sample.sample_id for sample in old_iterator] == [1, 8]
    assert selected.get_column("extra").to_list() == ["kept"] * 3


def test_large_multicache_export_is_chunked(large_dataset: CachedDataset, tmp_path: Path) -> None:
    """Mapped original metadata exports bounded chunks and resolves rows across cache boundaries."""
    directory = tmp_path / "export"
    directory.mkdir()
    path = large_dataset.dump_config(directory)
    config = reconstruction.load_configuration(path)
    before = pa.total_allocated_bytes()
    table = reconstruction.load_metadata(path, config)
    assert pa.total_allocated_bytes() - before < 100_000
    assert [batch.num_rows for batch in table.to_batches()] == [65_536, 4_464, 65_536, 4_464]
    positions = pa.table({"row_index": pa.array([69_999, 70_000, 0, 139_999], type=pa.uint64())})
    restored = CachedDataset._from_configuration(
        config.model_copy(update={"epoch_len": 4}), table, positions
    )
    assert [sample.sample_id for sample in restored] == [69_999, 0, 0, 69_999]
    metadata = restored.get_metadata()
    assert metadata.get_column("index").to_list() == [69_999, 0, 0, 69_999]
    assert metadata.get_column("label").to_list() == ["train"] * 4


@pytest.mark.parametrize("contents", [b"", b"ARROW1", b"broken metadata" + b"\0" * 32])
def test_mapped_cache_metadata_corruption_is_rejected(
    dataset: CachedDataset, contents: bytes
) -> None:
    """Malformed unmapped metadata fails clearly without slicing unchecked file offsets."""
    (dataset.cache_paths[0] / "metadata.arrow").write_bytes(contents)
    with pytest.raises((ValueError, OSError)):
        dataset.get_metadata()
