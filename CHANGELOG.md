# Changelog

All notable changes to DatasetRT are documented here.

## 0.7.0

### New Features

- Build training examples from caller-defined keys with
  `KeyedDataset.to_torch_dataloader(sampler=...)`. Each training rank supplies
  its sampler, and each loading worker opens its own readers through the
  caller's factory. Existing `CachedDataset` loaders support the same built-in
  sampling policies. [#3](https://github.com/Red-Eyed/DatasetRT/pull/3)
- Read groups of physical records with `CachedDataset.get_items()` and
  `SampleRef`. Reads preserve request order and duplicates, use bounded native
  prefetching, and work with existing caches.

### Documentation

- Add standalone distributed examples for [temporal windows](examples/temporal_windows.py)
  and [dependent lookups](examples/dependent_lookup.py).
- Explain how to choose a public entry point in the published README. Installed
  package help describes DatasetRT's purpose and links to the documentation.

## 0.6.0

### Performance

- Reduce `to_torch_dataloader()` worker-private memory by sharing immutable
  mapped sampling state instead of rebuilding population-sized index, weight,
  and cumulative-weight arrays in each worker. Untouched full populations use
  implicit unit weights. Preserve historical seeded draws, explicit weighted,
  filtered and duplicated populations, split/DDP plans, and persistent-worker
  continuation. Existing cache formats and public reconstruction exports remain
  compatible; no cache migration is required.
- Prepare each distinct sampling population once with bounded working buffers.
  Explicit sampling snapshots use additional disk space. Parent-owned metadata,
  resident mapped pages, decoded records, and prefetched batches still use RAM.

### Documentation

- Add [worker-memory measurements and graphs](docs/sampling-memory.md) for
  10-million- and 30-million-row synthetic populations, including two- and
  four-worker cases. These measurements do not establish production throughput.

### Developers

- Add `scripts/bench_sampling_memory.py` to compare legacy and mapped worker
  reconstruction with JSON results, fixed draw budgets, and output-digest checks.

## 0.5.14

### Performance

- Avoid an intermediate Python buffer copy when writing `bytes` payloads.
  Preserve owned snapshots for mutable buffers and memoryviews.
- Remove metadata key and value clones when encoding legacy records, and move
  parsed metadata values into decoded rows instead of cloning them.

### Developers

- Deny redundant clones, unnecessary owned conversions, and unnecessary
  pass-by-value parameters in Clippy. Borrow read-only inputs and make shared
  `Arc` ownership explicit across the native runtime.

## 0.5.13

### Bug Fixes

- Remove the serial writer's temporary cache when source iterator construction
  fails, including `KeyboardInterrupt` and `SystemExit`. Preserve the original
  exception and allow a later write to retry the same destination.

### Developers

- Require at least 90% Rust and Python line coverage in CI. Include Python
  subprocess coverage and publish both reports before enforcing the Rust gate,
  so Codecov receives current data even when that threshold fails.
- Exercise source discovery and iterator-construction failures through both
  native writer entry points.

## 0.5.12

### Documentation

- Add coverage, documentation build status, and supported Python version badges
  to the README.

### Developers

- Collect Rust and Python coverage in a dedicated CI job, including native
  code exercised by Python integration tests. Save reports as CI artifacts and
  upload them to Codecov without imposing coverage thresholds.

## 0.5.11

### Improvements

- Support standard CPython 3.10–3.15 with the same platform `cp310-abi3`
  wheel. Exercise installed artifacts in CI instead of rebuilding the extension
  separately for each interpreter. Keep benchmark timestamp handling compatible
  with Python 3.10 and fix test compatibility with Polars 2.

## 0.5.10

### Improvements

- Write format v5 with typed compression policies, storing metadata exclusively
  in `metadata.arrow` and only payload bytes in shards. New caches require
  DatasetRT 0.5.10 or newer; older readers cannot read v5. The new reader remains
  backward compatible with v2–v4 caches, which remain unchanged;
  rewrite into a new destination to remove their metadata duplication. Deprecated
  `ShardCompression` policies retain their historical v3 output.

### Developers

- Freeze v2–v5 caches and ground truth from isolated producer builds. Verify
  payloads, metadata, identities and historical weighted epochs in the current
  reader; require a new producer oracle whenever the writer format advances.
- Add paired storage benchmarks for small text and large PNG payloads, with
  correctness smoke tests, isolated release interpreters, JSON reports, and
  optional repeated read-throughput regression gates.

## 0.5.9

### Features

- Accept an optional `worker_init_fn(worker_id)` on both cache writer entry
  points. Run it once per spawned process before receiving sources, and report
  initialization failures through the existing source outcomes.

## 0.5.8

### Backwards Incompatible Changes

- Require persistent workers for every multiprocessing DataLoader, including
  split populations. Explicit `persistent_workers=False` now raises `ValueError`
  before metadata export, even with automatic worker counts and `seed="random"`.
  Keep `persistent_workers="auto"`, select `True`, or use `num_workers=0` to
  retain sampling progress instead of replaying the same stream each epoch.
- Reject sequential replicated reading across multiple active consumers with
  `ValueError`; use split populations for disjoint sequential reading.
- Reject `drop_last=True` epochs that cannot provide a full batch per rank with
  `ValueError`. Increase the budget, reduce batch size/ranks, or disable dropping.
- Raise `RuntimeError` when `WORLD_SIZE>1` advertises a distributed launcher but
  no process group is initialized. Initialize the group before loader construction.

## 0.5.7

### Bug Fixes

- Stream cache metadata batches and index entries during ingestion instead of
  retaining every row until completion. Count reordered writer results against
  the scheduling window so delayed jobs cannot bypass backpressure.
- Flush and sync cache files before manifest publication, propagate final
  manifest flush failures, and sync directory entries after publication. Report
  unconfirmed durability if syncing fails after the cache directory is renamed.
- Write empty metadata mappings with explicit Arrow row counts and reject schema
  changes after an empty first sample.

## 0.5.6

### Documentation

- Restore Python syntax highlighting in the documentation site.

## 0.5.5

### Documentation

- Lead onboarding with installation and a complete cache/reuse example, clarify
  the metadata-driven workflow, and document available wheel platforms.
- Add software citation metadata, contribution guidance, issue and pull-request
  templates, and repository social-preview artwork.

## 0.5.4

### Improvements

- Include cache paths, sample identities, underlying causes, and expected/actual
  values in cache-loading, integrity, and sample-read errors. Distinguish missing
  manifests from other file-open failures and explain unsupported cache formats.
- Identify conflicting caches in identity/schema errors and reader/writer stages
  in worker-result failures while preserving Python exception categories.

## 0.5.3

### Improvements

- Add `Zstd(level=...)` whole-record compression with validated positive standard
  levels 1–22 and make `Zstd(level=3)` the default for new caches. Frames carry
  decoded sizes and content checksums; Rust bounds allocation and rejects
  truncated, corrupt, concatenated, or trailing frame data. The codec library
  is statically bundled and adds no internal worker threads.

### Compatibility

- Existing caches retain their codecs and remain readable. New Zstd caches
  require DatasetRT 0.5.3 or newer; select `Lz4Fast()` explicitly to share new
  caches with 0.5.0–0.5.2 readers. Cache reuse preserves existing compression;
  use a new destination to rebuild with Zstd.

## 0.5.2

### Improvements

- Add `CacheSourceFactory(name, factory)` to construct generator-backed sources
  inside their owning writer process. Pass an importable, picklable callable
  instead of a source holding a live generator; cache reuse skips construction.
- Explain how to construct generators and open resources in the worker when
  parallel source serialization fails.

## 0.5.1

### Improvements

- Add optional `Brotli(level=5)` whole-record compression using the pure-Rust
  encoder and decoder, with validated levels 0–11 and bounded decoded output.
  Fast LZ4 remains the default; existing metadata layout and caches are preserved.

## 0.5.0

### Improvements

- Add `NoCompression`, `Lz4Fast(acceleration=...)`, and `Lz4HC(level=...)` typed
  compression policies with Rust-side validation and statically bundled LZ4.
- New policies write format v4, compressing each complete metadata/payload record
  independently while preserving random access and stable sample identities.
- Default new writes to `Lz4Fast(acceleration=1)` for complete-record compression.
  Readers support mixed v2/v3/v4 caches without changes to old-cache loading.
  Explicit legacy `ShardCompression` calls retain their v3 layout and behavior.

### Fixes

- Preserve macOS release-library alignment by disabling debug-info stripping.

### Deprecations

- Explicit `ShardCompression(...)` construction emits `DeprecationWarning` with
  replacement examples. Its legacy `ratio` never controlled compression and is
  not reinterpreted as a level. Implicit writer defaults remain quiet.
- New format v4 caches require a v4-capable reader; older releases continue to
  read existing caches but cannot read the new complete-record layout.

## 0.4.10

### Fixes

- Reject overflowing weight totals before updating dataset state; failed sampler
  construction no longer advances the shuffled draw position.
- Validate metadata shapes, indexed record bounds, and LZ4 size envelopes before
  column access or payload allocation. Use fallible queue and payload allocation.
- Preserve unexpected native panic diagnostics in Python runtime errors and
  contain dependency unwinds at Arrow and sampler boundaries.

## 0.4.9

### Fixes

- Bound metadata Arrow batches by rows and string bytes to avoid UTF-8 offset
  overflow when writing large caches. Preserve the existing cache format.
- Reject oversized LZ4 payloads and check shard and record size arithmetic.

## 0.4.8

### Improvements

- Add `dataloader_kwargs` to `to_torch_dataloader()` for additional PyTorch
  options such as `in_order=False`, rejecting overrides of DatasetRT-controlled
  arguments and existing explicit options.

## 0.4.7

### Documentation

- Organize documentation into a persistent sidebar with getting-started, guide,
  concept, API, and benchmark sections. Keep the quickstart on-site and remove
  automatic GitHub edit links.
- Distinguish serialized payload storage from the separate metadata table, and
  explain metadata analysis, filtering, weighted sampling, native read speed,
  and mmap sharing of metadata and indexes across loading processes.
- Clarify DatasetRT's Python/Rust dataset caching purpose, add a runnable
  quickstart, and expose documentation, repository, issue, and changelog URLs
  in package metadata.
- Add a static public documentation build with canonical URLs, page descriptions,
  a search index, a sitemap, and a GitHub Pages workflow. Exclude internal
  investigations, agent review checklists, and maintainer instructions.
- Add runnable caching, Polars weighting, and PyTorch loading tutorials, with
  application-facing runtime and architecture guides. Show iterable sources
  packing Python records with pickle or dill and read transforms unpacking them.
- Document reproducible reader measurements with raw JSON evidence and compare
  dataset tools using their upstream documentation.

### Developers

- Add `just docs-build`, `just docs-serve`, and strict documentation validation
  to `just check`, using an isolated documentation dependency group.
- Add `just bench-reader` to build the extension automatically before benchmarking.

## 0.4.0 - 2026-10-15

This release consolidates the 0.4 release candidates since 0.3.2.

### Highlights

- Add finite, metadata-aware PyTorch DataLoaders with persistent sampling streams,
  automatic worker sizing, and distributed sample budgets.
- Add optional spawned cache-source writers and portable dataset reconstruction
  settings that reference existing cache payloads.
- Reduce reader memory with shared immutable Arrow metadata and mapped indexes,
  and bound outstanding reads together with queued and reordered results.

### Backwards Incompatible Changes

- Write new caches with v3 manifests and persistent name-derived `cache_id`
  values. Existing v2 caches remain readable with positional IDs. Treat IDs as
  opaque; use `CachedDataset.update_manifests(version=3)` for explicit migration,
  constructing legacy datasets in their original path order to preserve IDs.
  Older releases that only read v2 cannot read migrated caches.
- Make `CachedDataset.to_torch_dataloader()` epochs finite instead of the
  infinite streams in early release candidates. Set `samples_per_epoch` for a
  global sample budget, or omit it to inherit `len(dataset)` at construction.
  Iterate the loader directly instead of externally limiting an infinite stream.
  `batch_size` must be a positive integer; use `1` for single-sample collation.
- Use explicit automatic modes for `num_workers`, `native_num_workers`,
  `persistent_workers`, and `prefetch_factor` (`"auto"`), and for seeds
  (`"random"`). Replace previous release-candidate `None` selections accordingly.
  Sequential loading rejects an explicit seed. Automatic persistence is enabled
  with loading workers; automatic prefetch uses two batches per worker and is
  disabled with zero workers. Explicit persistence or integer prefetch with
  zero workers raises an error.
- Default loading processes to `multiprocessing_context="spawn"`. Use a guarded
  application entry point and picklable callbacks. Replace release-candidate
  `None` contexts with `"inherit"` to select Python's platform default.
- Default shuffled loading to replicated populations for global weighted
  sampling; sequential loading defaults to split populations. Explicit
  `worker_partition="split"` remains available, but equal consumer quotas can
  approximate the global weight distribution. Replication retains private
  weights and sampling state per consumer; 10M f64 weights require 80 MB per
  consumer, in addition to sampling state.
- Divide global sample budgets equally across initialized DDP ranks, padding
  with `drop_last=False` or discarding with `drop_last=True` to complete local
  batches. Rank zero warns when the effective budget changes. Rank lengths and
  reported loader lengths match emitted batches.
- Replace release-candidate v1 reconstruction bundles containing
  `metadata.parquet` with v2 bundles containing `metadata.arrow`. Recreate old
  exports with `CachedDataset.dump_config()` before calling `from_config()`.

### New Features

- Add `WriterConfig.num_processes` for bounded spawned source writers with
  input-order outcomes; zero retains serial writing. Sources must be picklable
  and importable. Worker death or timeout stops processing without retries.
- Add `CachedDataset.dump_config()` and `CachedDataset.from_config()` for
  reconstruction settings and immutable active metadata snapshots. Loader
  `work_dir` controls retained snapshots; the default manages temporary output.
- Add `python -m dataset_rt.run_benchmark` with the `benchmark` extra for local
  rank launch or external `torchrun`, generated or existing caches, CPU/Gloo or
  CUDA/NCCL execution, correctness checks, and JSON resource/performance reports.

### Improvements

- Resolve automatic loader counts from CPU affinity and visible container quota
  and CPU-set limits, accounting for local ranks. Choose up to four loading
  processes and 1–4 native threads per consumer; a one-CPU budget uses zero
  loading processes. Set explicit counts for a reproducible worker topology.
- Log loader configuration and reader lifecycle through `dataset_rt.loader`.
  `verbose=False` suppresses diagnostics while retaining the warning that
  explicitly nonpersistent workers repeat their sampling stream each epoch.
- Validate worker options, finite timeouts, sample budgets, and multiprocess
  transform picklability before exporting loader reconstruction artifacts.

### Bug Fixes

- Continue sampling across short epochs by retaining loading workers by default.
  Explicit `persistent_workers=False` still restarts reader progress and now
  warns about repeated samples.
- Preserve bounded reader memory when an early read completes late, while
  retaining planned emission order and iterator-drop cancellation.
- Allow fresh native runtimes after macOS `fork` without reusing an inherited
  thread parker; bounded channels retain FIFO delivery and backpressure.
- Assign whole-batch worker quotas so `len(loader)` matches emitted batches and
  `drop_last=True` drops at most one local tail.

### Performance

- Share immutable memory-mapped Arrow metadata, selected row views, cache
  indexes, and shuffled split permutations across consumers on one host.
  Weights and sampling state remain private. Avoid whole-table IPC copies in
  metadata access and updates, and stream reconstruction exports in bounded
  chunks.

### Developers

- Add paired reader/writer benchmarks, CPU DDP acceptance examples, and
  `just test-correctness` for fast behavioral checks with spawned workers.
- Preserve public imports and pickle paths while splitting Python modules;
  enforce precise annotations and run ordinary tests with pytest-xdist.

### Validation coverage

- CPU acceptance is verified. CUDA/NCCL and physical multi-host acceptance
  remain planned validation work on suitable hardware.

## 0.3.2 - 2026-09-28

### Added

- Add `CachedDataset.get_item(cache_id, sample_id)` to read an immutable physical sample directly, including samples excluded from the active metadata table, without advancing an iterator or sampling cursor.

## 0.3.0 - 2026-08-08

### Added

- Added `CachedDataset.set_epoch_len()` to control how many samples each future iterator emits.
- Added cyclic non-shuffled epoch windows so short epochs continue through active rows across iterator boundaries.
- Added continuous shuffled draw streams so short shuffled epochs split one deterministic multinomial stream.

### Changed

- Made `len(dataset)` report the configured epoch length while metadata updates continue to control only the active sampling population.
- Reset ordered and shuffled stream positions after `update_metadata()` without changing the configured epoch length.

## 0.2.6 - 2026-08-04

### Changed

- Allowed duplicate `(cache_id, sample_id)` rows in `update_metadata()` so callers can duplicate rows for balancing, OHEM, or other custom sampling strategies.
- Made active metadata row count, including duplicates, the dataset length used by future iterators.
- Documented `get_metadata()` and `update_metadata()` directly from Python API docstrings to keep agent-facing API docs aligned with code.
- Added an API docs sync check to `just check` so Markdown docs cannot drift from the Python docstrings.

## 0.2.5 - 2026-08-04

### Added

- Added `CachedDataset.get_metadata()` and `update_metadata()` as the runtime metadata table API.
- Added support for runtime-only metadata table edits that can keep optional columns alongside required identity, cache metadata, and `weight` columns.

### Changed

- Made the active metadata table authoritative for dataset length and future sampling, so removing rows limits subsequent iterators to the remaining physical samples.
- Kept `update_metadata()` in memory only; it does not rewrite cache files and existing iterators continue using the metadata snapshot they were created with.
- Kept `samples_metadata()` and `set_samples_metadata()` as compatibility aliases.
- Rewrote the README as a shorter project overview and moved detailed behavior to the docs.

### Fixed

- Validated metadata updates through Rust before mutating runtime state, including required columns, stable physical sample identities, unknown rows, and positive finite weights.

## 0.2.3 - 2026-07-31

### Added

- Added `DatasetRuntime(num_workers=...)` as the explicit owner of one fixed, reusable Rust worker pool.

### Changed

- Moved cache writing, cache loading, and source-to-dataset construction to `DatasetRuntime` methods so `num_workers` is configured exactly once.
- Kept finite per-operation task and result windows bounded by the runtime worker count and each operation's `prefetch_size`.
- Kept loaded datasets bound to their runtime pool for all subsequent sample reads.

### Fixed

- Removed the contradictory global-pool worker-count validation that could reject an operation even when both counts were equal.

### Removed

- Removed hidden process-global worker-pool state and implicit first-call initialization.
- Removed operation-level `num_workers` arguments, the public `write_cache` function, direct `CachedDataset` construction, and `CachedDataset.from_cache_sources`.
- Removed deprecated `weight_table` and `set_weight_table` compatibility aliases.

## 0.2.2 - 2026-07-31

### Changed

- Reused one explicitly sized process-wide Rust worker pool for cache loading, sample reads, and writer jobs.
- Made `num_workers` a required top-level argument to `write_cache`, `CachedDataset`, and `CachedDataset.from_cache_sources`.
- Loaded cache directories concurrently with bounded work while preserving constructor order and stable `cache_id` values.
- Kept per-operation task and result windows bounded by `num_workers` and `prefetch_size`.
- Preserved deterministic read ordering, iterator cancellation, ordered writer commits, and interruption cleanup.

### Removed

- Removed per-operation scheduler, reader, cache-loader, and writer thread creation.
- Removed worker-count fields and legacy aliases from `ReaderConfig` and `WriterConfig`.

## 0.2.0 - 2026-07-30

### Added

- Added `CachedDataset.samples_metadata()` and `set_samples_metadata()` as the canonical metadata-aware weight editing API.
- Added deprecated compatibility aliases for `weight_table()` and `set_weight_table()`.

### Changed

- Moved samples metadata table construction to Rust-owned Arrow IPC instead of Python reading `metadata.arrow`.
- Reused Arrow metadata batches directly when exporting samples metadata, avoiding Python row objects and Rust metadata-cell expansion.
- Kept default uniform weights implicit instead of materializing an all-ones vector at dataset load.
- Streamed physical-order and shuffled epoch planning to avoid unnecessary full plan vectors.
- Preserved `shuffle=True` as deterministic weighted multinomial sampling with replacement.
- Cached shard readers per worker to reduce repeated file-open overhead during random reads.

### Removed

- Removed the row-based Python/Rust weight bridge and unused private weight-vector bindings.

## 0.1.12 - 2026-07-29

### Added

- Added `WriterProfilerConfig` for optional JSON writer timing summaries.
- Writer profiling now separates Python iterator time, Python-to-Rust extraction, queue backpressure, compression, disk writes, finish steps, and cache publish time.
- Enabled best-effort profiler summary flushing for handled writer failures, including Ctrl-C/`KeyboardInterrupt`.

## 0.1.11 - 2026-07-29

### Changed

- Cache checksum validation is now opt-in with `WriterConfig(validate_cache=True)` and `ReaderConfig(validate_cache=True)`.
- Default dataset construction still reads manifests, metadata, indexes, and shard file lengths, but no longer hashes every payload shard during restart.

## 0.1.10 - 2026-07-29

### Changed

- Multi-source cache writes now reuse one bounded writer pipeline across the whole source list.
- Python ingestion now continues across source boundaries until the configured queue is full, while cache commit and publish remain sequential.
- Writer progress rendering was split into focused Rust modules to keep writer internals easier to read.

## 0.1.9 - 2026-07-29

### Added

- Multi-source cache writes now show a source-level progress bar with completed source count, source throughput, and ETA when `show_progress=True`.

## 0.1.8 - 2026-07-29

### Fixed

- Writer Ctrl-C handling now preserves `KeyboardInterrupt` and `SystemExit` instead of converting them into per-source cache write errors.
- Long writer ingestion waits now poll Python signals so interrupted writes stop promptly and clean up temporary cache directories.

## 0.1.7 - 2026-07-29

### Changed

- `write_cache` now returns per-source `CacheWriteSuccess` or `CacheWriteError` results instead of failing the whole batch on source-level errors.
- `CachedDataset.from_cache_sources` now returns a matchable dataset result containing all source outcomes, so partial source failures can be logged while successful caches are still loaded.

## 0.1.6 - 2026-07-29

### Changed

- Cache directories now use the plain `CacheSource.name` instead of a hashed suffix.
- Writers now stage cache builds under `base_cache_dir/tmp` and publish with an atomic rename after a successful write.
- Multi-source writes now reject duplicate generated cache paths before writing any cache.

## 0.1.5 - 2026-07-29

### Changed

- Bumped the cache storage format to v2 and embedded each sample's metadata redundantly in its shard record for debugging, visualization, and raw record inspection.
- Readers now validate embedded shard metadata against `metadata.arrow` when materializing a sample.

## 0.1.4 - 2026-07-28

### Added

- Added optional Rust-owned write progress with committed samples/s and MB/s.
- Added per-payload LZ4 shard compression with transparent Rust-side decompression on read.

## 0.1.3 - 2026-07-28

### Changed

- Bumped the package patch version for a fresh PyPI artifact set.

## 0.1.2 - 2026-07-28

### Changed

- Rebuilt artifact packaging with `cp310-abi3` wheels for Python 3.10 through 3.13.
- Added local Linux `x86_64` and `aarch64` wheel builds through `maturin --zig`.
- Clarified local artifact building with `just build-all`.

## 0.1.0 - 2026-07-28

### Added

- Rust-backed immutable cache storage with manifests, checksums, Arrow metadata, binary indexes, and payload shards.
- Thin Python API with `CacheSource`, `CacheInput`, `CachedDataset`, `ReaderConfig`, `WriterConfig`, and `ShardCompression`.
- `CachedDataset.from_cache_sources` factory that creates missing caches, reuses valid existing caches, and loads the dataset.
- Deterministic weighted sampling with Polars `weight_table` and `set_weight_table`.
- Reader configuration for `prefetch_size`, `num_workers`, and `shuffle`.
- Rust-owned writer prefetching, worker threads, ordered commits, and multi-source cache writes.
- Optional sized PyTorch `IterableDataset` adapter through `to_torch_iterable_dataset`.
- Stable ABI wheels (`cp310-abi3`) for Python 3.10 through 3.13.
- Local artifact build tooling for macOS arm64, macOS x86_64, Linux x86_64, Linux aarch64, and sdist artifacts.
- GitHub CI for checks, plus `just` project commands for common workflows.

### Limits

- Payloads are bytes-like only: `bytes`, `bytearray`, or `memoryview`.
- Metadata values are primitive only: `bool`, `int`, `float`, or `str`.
- Shard compression is intentionally limited to `ShardCompression(algo="none", ratio=1.0)`.
- Domain decoding, such as JPEG/tensor/object decoding, stays in Python.
