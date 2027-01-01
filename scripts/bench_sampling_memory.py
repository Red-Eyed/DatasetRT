"""Measure worker-private sampling memory with fixed draws and synthetic cache populations."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple

import numpy as np
import polars as pl
import psutil
import pyarrow as pa
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import BaseSettings, CliApp, CliImplicitFlag, SettingsConfigDict
from typing_extensions import override

from dataset_rt import CacheInput, CacheWriteSuccess, DatasetRuntime, ReaderConfig, WriterConfig
from dataset_rt.dataset import CachedDataset
from dataset_rt.integrations import loader as loader_module
from dataset_rt.integrations.loader import ReaderAdapter
from dataset_rt.reconstruction import load_configuration, load_metadata, population_selection

if TYPE_CHECKING:
    from collections.abc import Iterator

    from dataset_rt import CachedSample
    from dataset_rt.integrations.loading import WorkerPlan


class Record(BaseModel):
    """Validate persisted benchmark inputs and results at process boundaries."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class MetadataField(Record):
    """Preserve the writer's primitive metadata schema when expanding synthetic fixtures."""

    name: str
    kind: str


class Compression(Record):
    """Retain the writer-generated shard codec specification unchanged."""

    algo: str
    mode: str
    level: int


class Shard(Record):
    """Keep writer-generated payload bounds and checksums for reused fixture records."""

    name: str
    byte_len: int
    uncompressed_byte_len: int
    sha256: str
    compression: Compression


class Manifest(Record):
    """Expand only row counts and table checksums in private synthetic fixtures."""

    format_version: int
    cache_id: int
    source_name: str
    sample_count: int
    metadata_schema: tuple[MetadataField, ...]
    metadata_sha256: str
    index_sha256: str
    shards: tuple[Shard, ...]


class Source:
    """Use a real writer record as the payload oracle for all synthetic index rows."""

    def __init__(self, name: str) -> None:
        """Make each synthetic cache's public identity distinct."""
        self.name = name

    def __iter__(self) -> Iterator[CacheInput]:
        """Keep payload I/O negligible so the benchmark isolates sampling allocations."""
        yield CacheInput(b"sampling-memory", {"value": 1})


class Observation(NamedTuple):
    """Identify a worker and physical draw with bounded interprocess output."""

    pid: int
    cache: int
    sample: int
    uss: int
    rss: int


@dataclass
class Observe:
    """Measure inside workers only after the parent has received a batch from every consumer."""

    ready: Path
    uss: int = 0
    rss: int = 0

    def __call__(self, sample: CachedSample) -> Observation:
        """Avoid measuring uniquely resident mapped pages before other workers have opened them."""
        if self.uss == 0 and self.ready.is_file():
            memory = psutil.Process().memory_full_info()
            self.uss, self.rss = memory.uss, memory.rss
        return Observation(os.getpid(), sample.cache_id, sample.sample_id, self.uss, self.rss)


def collate(samples: list[Observation]) -> list[Observation]:
    """Preserve compact observations without tensor conversion."""
    return samples


class LegacyReaderAdapter(ReaderAdapter[Observation]):
    """Run the unchanged dense reconstruction path as a paired allocation baseline."""

    @override
    def _create_dataset(self, recipe: WorkerPlan) -> CachedDataset:
        """Reproduce historical worker selection and WeightedIndex construction exactly."""
        config = load_configuration(self.config_path)
        metadata = load_metadata(self.config_path, config)
        selection = population_selection(
            self.config_path,
            config.row_count,
            offset=recipe.offset,
            length=recipe.population_size,
            partition_seed=recipe.partition_seed,
        )
        config = config.model_copy(
            update={
                "num_workers": self.native_num_workers,
                "epoch_len": recipe.sample_count,
                "reader_config": config.reader_config.model_copy(
                    update={"shuffle": self.shuffle, "seed": recipe.seed}
                ),
            }
        )
        return CachedDataset._from_configuration(config, metadata, selection)


class Trial(Record):
    """Use the same caches, budgets and reader settings for both representations."""

    paths: tuple[Path, ...]
    rows: int
    backend: Literal["legacy", "mapped"]
    weighted: bool
    workers: int
    draws: int


class Consumption(Record):
    """RSS includes shared pages; USS measures private residency rather than theoretical sizes."""

    backend: str
    rows: int
    weighted: bool
    workers: int
    worker_uss: tuple[int, ...]
    worker_rss: tuple[int, ...]
    parent_uss_before_loader: int
    parent_uss_after_first_batches: int
    construction_seconds: float
    first_batches_seconds: float
    remaining_draws_seconds: float
    digest: str


def consume(spec: Trial) -> Consumption:
    """Observe workers after all consumers deliver a batch, then verify the full draw stream."""
    if spec.backend == "legacy":
        loader_module.ReaderAdapter = LegacyReaderAdapter
    runtime = DatasetRuntime(num_workers=1)
    dataset = runtime.cached_dataset(
        spec.paths, reader_config=ReaderConfig(seed=7, prefetch_size=2)
    )
    if spec.weighted:
        dataset.update_metadata(
            dataset.get_metadata().with_columns(
                ((pl.col("sample_id") % 17 + 1).cast(pl.Float64) / 3).alias("weight")
            )
        )
    parent = psutil.Process()
    parent_before = parent.memory_full_info().uss
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="datasetrt-measure-") as barrier_directory:
        ready = Path(barrier_directory) / "ready"
        return consume_loader(spec, dataset, parent, parent_before, start, ready)


def consume_loader(
    spec: Trial,
    dataset: CachedDataset,
    parent: psutil.Process,
    parent_before: int,
    start: float,
    ready: Path,
) -> Consumption:
    """Drain enough batches to synchronize worker mappings before recording private residency."""
    loader = dataset.to_torch_dataloader(
        seed=7,
        samples_per_epoch=spec.draws,
        batch_size=32,
        num_workers=spec.workers,
        native_num_workers=1,
        multiprocessing_context="spawn",
        prefetch_factor=1,
        work_dir=ready.parent,
        sample_transform_fn=Observe(ready),
        collate_fn=collate,
        verbose=False,
    )
    construction = time.perf_counter() - start
    stream = iter(loader)
    observations: dict[int, Observation] = {}
    digest = hashlib.sha256()
    while len(observations) < spec.workers or any(item.uss == 0 for item in observations.values()):
        batch = next(stream)
        for sample in batch:
            observations[sample.pid] = sample
            if len(observations) == spec.workers and not ready.is_file():
                ready.touch()
            digest.update(sample.cache.to_bytes(8, "little") + sample.sample.to_bytes(8, "little"))
    first = time.perf_counter() - start - construction
    memory = [observations[pid] for pid in sorted(observations)]
    parent_after = parent.memory_full_info().uss
    start = time.perf_counter()
    for batch in stream:
        for sample in batch:
            digest.update(sample.cache.to_bytes(8, "little") + sample.sample.to_bytes(8, "little"))
    return Consumption(
        backend=spec.backend,
        rows=spec.rows,
        weighted=spec.weighted,
        workers=spec.workers,
        worker_uss=tuple(item.uss for item in memory),
        worker_rss=tuple(item.rss for item in memory),
        parent_uss_before_loader=parent_before,
        parent_uss_after_first_batches=parent_after,
        construction_seconds=construction,
        first_batches_seconds=first,
        remaining_draws_seconds=time.perf_counter() - start,
        digest=digest.hexdigest(),
    )


class Measurement(Consumption):
    """Add sampled parent peak USS, including explicit metadata setup and loader construction."""

    parent_peak_uss: int


def parent_peak(stop: threading.Event) -> int:
    """Sample this process only; worker observations are measured inside each consumer."""
    process = psutil.Process()
    peak = process.memory_full_info().uss
    while not stop.wait(0.02):
        peak = max(peak, process.memory_full_info().uss)
    return max(peak, process.memory_full_info().uss)


def measure(spec: Trial) -> Measurement:
    """Bound the resource observer's lifetime and propagate measurement failures."""
    stop = threading.Event()
    with ThreadPoolExecutor(max_workers=1) as executor:
        observation = executor.submit(parent_peak, stop)
        try:
            result = consume(spec)
        finally:
            stop.set()
        peak = observation.result()
    return Measurement.model_validate(result.model_dump() | {"parent_peak_uss": peak})


def expand_fixture(path: Path, count: int) -> None:
    """Stream valid repeated-address indexes and constant metadata without population-sized RAM."""
    manifest_path = path / "manifest.json"
    manifest = Manifest.model_validate_json(manifest_path.read_bytes())
    index_path = path / "index.bin"
    row = index_path.read_bytes()
    index_hash = hashlib.sha256()
    schema = pa.schema([("value", pa.int64())])
    with index_path.open("wb") as index, pa.OSFile(str(path / "metadata.arrow"), "wb") as metadata:
        with pa.ipc.new_file(metadata, schema) as writer:
            for start in range(0, count, 65_536):
                size = min(65_536, count - start)
                data = row * size
                index.write(data)
                index_hash.update(data)
                writer.write_batch(
                    pa.record_batch([pa.array(np.ones(size, dtype=np.int64))], schema=schema)
                )
    metadata_hash = hashlib.sha256()
    with (path / "metadata.arrow").open("rb") as source:
        while block := source.read(1 << 20):
            metadata_hash.update(block)
    manifest = manifest.model_copy(
        update={
            "sample_count": count,
            "metadata_sha256": metadata_hash.hexdigest(),
            "index_sha256": index_hash.hexdigest(),
        }
    )
    manifest_path.write_text(manifest.model_dump_json(indent=2) + "\n")


class Benchmark(BaseSettings):
    """Generate multi-cache fixtures and report paired memory measurements as JSON."""

    model_config = SettingsConfigDict(cli_kebab_case=True)

    populations: tuple[int, ...] = (10_000_000, 30_000_000)
    workers: int = Field(default=2, gt=0)
    draws: int = Field(default=52_000, ge=512)
    weighted: CliImplicitFlag[bool] = False
    quiet: CliImplicitFlag[bool] = False
    internal_trial: CliImplicitFlag[bool] = False
    output: Path = Path("plan/evidence/sampling-memory.json")

    def cli_cmd(self) -> None:
        """Isolate each trial in a fresh interpreter and keep progress separate from JSON."""
        if self.internal_trial:
            print(measure(Trial.model_validate_json(sys.stdin.read())).model_dump_json())
            return
        results: list[Measurement] = []
        with tempfile.TemporaryDirectory(prefix="datasetrt-memory-") as directory:
            for rows in self.populations:
                if rows < 2 or self.draws < self.workers * 256:
                    raise ValueError(
                        "require at least two rows and eight complete batches per worker"
                    )
                if not self.quiet:
                    print(f"Preparing {rows:,} synthetic rows across two caches", file=sys.stderr)
                root = Path(directory) / str(rows)
                root.mkdir()
                runtime = DatasetRuntime(num_workers=1)
                written = runtime.write_cache(
                    [Source("first"), Source("second")],
                    root,
                    writer_config=WriterConfig(show_progress=False),
                )
                paths: list[Path] = []
                for index, result in enumerate(written):
                    if not isinstance(result, CacheWriteSuccess):
                        raise RuntimeError(str(result))
                    expand_fixture(result.path, rows // 2 + (rows % 2 if index == 0 else 0))
                    paths.append(result.path)
                for backend in ("legacy", "mapped"):
                    if not self.quiet:
                        print(f"Measuring {backend} workers at {rows:,} rows", file=sys.stderr)
                    trial = Trial(
                        paths=tuple(paths),
                        rows=rows,
                        backend=backend,
                        weighted=self.weighted,
                        workers=self.workers,
                        draws=self.draws,
                    )
                    completed = subprocess.run(
                        [sys.executable, __file__, "--internal-trial"],
                        input=trial.model_dump_json(),
                        text=True,
                        capture_output=True,
                        check=False,
                    )
                    if completed.returncode:
                        raise RuntimeError(completed.stderr)
                    results.append(Measurement.model_validate_json(completed.stdout))
                if results[-1].digest != results[-2].digest:
                    raise AssertionError("mapped and legacy draw streams differ")
        self.output.parent.mkdir(parents=True, exist_ok=True)
        rendered = (
            "[\n" + ",\n".join(result.model_dump_json(indent=2) for result in results) + "\n]\n"
        )
        self.output.write_text(rendered)
        print(rendered)


if __name__ == "__main__":
    CliApp.run(Benchmark)
