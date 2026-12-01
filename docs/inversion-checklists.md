# Inversion review checklists

Start with “How could this abstraction fail?” rather than “Does the happy path
work?” For each relevant item, construct a counterexample and record the source,
test, measurement, or documented limitation that answers it. Leave unsupported
claims unchecked. These are review templates, not a record of completed checks.

The [inversion analysis](inversion-analysis.md) explains the architectural
principle. This document turns it into checks for the Python API, Rust core, and
their boundaries. Sections group related types by the contract they share;
private implementation helpers belong to their owning abstraction. When adding
an abstraction, add its failure conditions here.

For example, ten epoch samples with batch size three imply four emitted batches,
or three with `drop_last=True`. An inversion asks what could break that promise:
each worker receiving ten samples, each worker dropping its own tail, or an
inherited epoch override being mistaken for the population size.

## Checks across all abstractions

- [ ] State the observable contract, its owner, and how failure reaches callers.
  Distinguish expected errors, interrupts, worker failures, and process death.
- [ ] Try empty inputs, smallest valid inputs, invalid values, numeric limits,
  malformed external data, and failure after partial progress.
- [ ] Account for memory and work in samples, caches, shards, metadata columns,
  threads, and processes. Separate fixed bounds from input-sized allocations.
- [ ] Check cancellation and lifetime boundaries: who owns resources, who wakes
  blocked work, and what survives failure or an interrupted caller?
- [ ] Verify deterministic ordering and stable identity where promised. Separate
  intentional repeated samples from accidental duplication or lost work.
- [ ] Reject Python row-object expansion, accidental quadratic lookup, unbounded
  queues, and accidental temporary-file bridges on scalable paths. Explicit
  config/Arrow snapshots are construction artifacts with an owned lifetime.
- [ ] Make examples and types agree with behavior. Describe ignored or advisory
  settings explicitly; avoid making an unrelated flag select a hidden mode.

## Python configuration and native validated types

Sources: [config.py](../dataset_rt/config.py),
[types.rs](../src/dataset_rt/types.rs).

Failure to prevent: an apparently valid configuration reaches native work with
an impossible value or silently changes meaning at the language boundary.

- [ ] Exercise zero, negatives, booleans used as integers, nonintegral numbers,
  NaN, infinity, and values beyond the target integer representation.
- [ ] Verify Rust validates correctness-sensitive values independently of Python
  validation, including calls made directly through the extension.
- [ ] Check combinations: compression algorithm and ratio, zero-worker options,
  profiling and source processes, and context-dependent timeout semantics.
- [ ] Keep units explicit: bytes, samples, queue capacities, threads, processes,
  and seconds must not be interchangeable.
- [ ] Frozen Python settings and native newtypes must preserve their invariants
  through reconstruction and must not conceal unsupported settings.

## Source and payload records

Sources: [records.py](../dataset_rt/records.py),
[writer.rs](../src/dataset_rt/writer.rs).

Failure to prevent: source objects or domain serialization corrupt the cache
contract or escape the owning process.

- [ ] Reject unsupported payload objects and metadata values before publication;
  exercise bytes, bytearray, memoryview, and changing source schemas.
- [ ] Establish when mutable input buffers become owned bytes; later source
  mutation must not alter queued or committed payloads.
- [ ] Treat source iteration, name access, serialization, and deserialization as
  possible failure points, including KeyboardInterrupt and SystemExit.
- [ ] Keep domain decoding outside Rust. Returned bytes and physical IDs must
  describe the stored sample, independent of active-table filtering.
- [ ] Spawned source descriptors are importable and picklable; files and live
  connections are opened in the consuming process rather than inherited.

## Results and boundary errors

Sources: [records.py](../dataset_rt/records.py),
[runtime.py](../dataset_rt/runtime.py), [types.rs](../src/dataset_rt/types.rs).

Failure to prevent: a caller interprets an error as proof that nothing happened,
or a boundary loses the identity and extent of partial success.

- [ ] Preserve source/path identity, diagnostics, and input ordering when
  converting native outcomes into Python result records.
- [ ] Distinguish no target from a known failing target, and retain completed
  outcomes when later work fails.
- [ ] Do not report successful publication as rolled back when outcome delivery
  fails, or a replaced manifest as unchanged when directory sync fails.
- [ ] Expected malformed inputs return typed native errors rather than panics;
  Python interrupts keep their interruption semantics after cleanup.

## DatasetRuntime and runtime construction

Sources: [runtime.py](../dataset_rt/runtime.py),
[dataset_runtime.rs](../src/dataset_rt/dataset_runtime.rs).

Failure to prevent: a thin factory creates hidden pools, imports optional
frameworks, or reconstructs a different dataset than the caller requested.

- [ ] Pool sizes are explicit; operations reuse the runtime's pool instead of
  creating threads proportional to samples or cache count.
- [ ] Test empty path/source inputs, failures among successful sources, and
  existing-cache reuse without hiding unsuccessful outcomes.
- [ ] Preserve supplied cache order and accepted reader settings through factory
  composition; do not silently discard a source or substitute a cache.
- [ ] Importing the package does not require Torch. Native handles stay in their
  creating process; reconstruction uses immutable inputs and fresh runtimes.

## CachedDataset and iterator snapshots

Sources: [dataset.py](../dataset_rt/dataset.py),
[dataset.rs](../src/dataset_rt/dataset.rs).

Failure to prevent: changing future dataset state alters an existing iterator,
or epoch length is confused with the sampling population.

- [ ] Capture an iterator, then change metadata and epoch length: the captured
  iterator retains its snapshot and future iterators adopt accepted changes.
- [ ] Exercise sequential wraparound, short windows, long windows, and multiple
  live iterators. Confirm when cursor/draw ranges are reserved, including when
  an iterator is abandoned before consuming its whole window.
- [ ] Metadata updates reset the stream and epoch length as documented;
  `set_epoch_len` changes the finite window without changing the population.
- [ ] Failed updates leave native state and the Python reconstruction recipe
  consistent. Public mutable path lists must not change frozen reconstruction.
- [ ] Concurrent operations cannot observe partially replaced metadata, weights,
  epoch length, or cursor state.

## Physical identity, cache lookup, and direct access

Sources: [dataset.rs](../src/dataset_rt/dataset.rs),
[runtime.rs](../src/dataset_rt/runtime.rs), [types.rs](../src/dataset_rt/types.rs).

Failure to prevent: a public cache ID is treated as an array position, or an
active-row position is mistaken for a physical sample ID.

- [ ] Use noncontiguous v3 IDs and reordered cache paths. Resolve IDs through the
  lookup rather than indexing a cache array with the public ID.
- [ ] Reject duplicate physical cache IDs, unknown cache IDs, and out-of-range
  sample IDs; preserve positional legacy v2 identity until explicit migration.
- [ ] Direct reads return immutable physical samples even when active metadata
  filters, reorders, or duplicates their identities, without advancing cursors.
- [ ] Check identity lookup and cache-offset arithmetic for overflow and missing
  entries; many-cache workloads must not scan all samples per lookup.

## Active metadata and authoritative weights

Sources: [samples_metadata.rs](../src/dataset_rt/samples_metadata.rs),
[dataset.rs](../src/dataset_rt/dataset.rs), [dataset.py](../dataset_rt/dataset.py).

Failure to prevent: valid-looking columnar edits select the wrong samples or
partially mutate authoritative state.

- [ ] Reject missing required columns, incompatible Arrow types, null identity
  or weight cells, unknown identities, and nonpositive or nonfinite weights.
- [ ] Validate the whole update before committing it. A bad final row must leave
  the previous table, weights, epoch budget, and recipe intact.
- [ ] Preserve filtering, table order, duplicate active rows, and extra columns.
  Duplicate active rows are allowed; they are not duplicate cache identities.
- [ ] Verify each active row's weight follows that row after reorder or
  duplication. Repeated identities contribute separate sampling entries.
- [ ] Editing an exported table alone does not mutate the dataset. Runtime
  updates do not rewrite immutable cache metadata or payload files.
- [ ] Measure export, validation, and identity resolution on many caches and
  rows; keep columns columnar and avoid per-row Python callbacks.

## Shared Arrow metadata bridge

Sources: [metadata.py](../dataset_rt/metadata.py),
[arrow_metadata.rs](../src/dataset_rt/arrow_metadata.rs),
[samples_metadata.rs](../src/dataset_rt/samples_metadata.rs).

Failure to prevent: crossing the Python/Rust boundary copies full metadata tables,
loses schema, expands rows into Python objects, or releases buffers still in use.

- [ ] Round-trip integer widths, floating weights, extra columns, column order,
  duplicated rows, and sliced frames without changing accepted semantics.
- [ ] Invalid required cells and row selections fail at the native validation
  boundary before authoritative state changes.
- [ ] Retain Arrow owners across Python/native views and after source handles
  close; later updates cannot invalidate an existing snapshot.
- [ ] Map one immutable Arrow snapshot and shuffle permutation per loader;
  workers map parent-validated sampling columns without gathering metadata columns.
- [ ] Bound original-cache export chunks independently of cache row count.
- [ ] Forked consumers import Arrow owners directly rather than entering
  inherited Polars thread pools or creating full-table IPC byte buffers.

## ReaderRecipe, MetadataSnapshot, and RowSpan

Source: [records.py](../dataset_rt/records.py).

Failure to prevent: reconstruction transports live state or recreates a reader
with different cache identity, population, or length.

- [ ] Recipes contain construction inputs, not native handles, open iterators,
  synchronization objects, or a hidden mutable cursor.
- [ ] Preserve accepted cache order, metadata snapshot, reader settings, and
  finite sample count through serialization.
- [ ] Distinguish original metadata from an accepted override; an unaccepted
  candidate table must never enter the recipe.
- [ ] Row spans partition active positions with valid bounds, including empty
  slices; slicing must never renumber physical sample identities.

## DatasetConfiguration, WorkerPlan, and construction artifacts

Sources: [reconstruction.py](../dataset_rt/reconstruction.py),
[integrations/loading.py](../dataset_rt/integrations/loading.py).

Failure to prevent: an ordinary reconstruction hides disk writes, transports a
full metadata table, or deletes an artifact still owned by a reader.

- [ ] Export is explicit, accepts an existing directory, returns a real FilePath,
  references immutable caches, and publishes config only after metadata finishes.
- [ ] Never overwrite an existing snapshot; failed writes remove only owned files.
- [ ] Config schema rejects unsupported versions and paths; Rust validates restored
  identities and weights. Test missing, malformed, and incompatible artifacts.
- [ ] Preserve active order, duplicates, logical column types, and epoch overrides;
  restored readers have fresh cursors and require no caller-owned runtime.
- [ ] Serialized adapters contain paths and small plans, excluding native state
  and materialized metadata. Fork setup must also work without invoking pickle.
- [ ] Keep one common partition seed and distinct sampling seeds. Children never
  initialize/query distributed groups or inherited columnar thread pools.
- [ ] Parent-owned temporary output outlives active iterators and persistent workers;
  child destructors cannot remove it. Explicit output survives teardown.
- [ ] Account separately for artifact export, Parquet decoding, permutations,
  selected IPC, and native state; transport reduction is not a zero-copy claim.

## EpochSampler and EpochPlan

Sources: [sampling.rs](../src/dataset_rt/sampling.rs),
[runtime.rs](../src/dataset_rt/runtime.rs).

Failure to prevent: sampling changes distribution or sequence when a finite
window is split, or planning allocates an epoch-sized task list unnecessarily.

- [ ] Same population, weights, seed, and draw range reproduce the same sequence;
  split finite windows reproduce the corresponding uninterrupted draw stream.
- [ ] Weighted draws use replacement. Test extreme valid weights and reject
  invalid distributions, including failures while constructing cumulative sums.
- [ ] Uniform defaults avoid a full all-ones weight vector; sequential plans
  avoid materializing every physical position in an epoch.
- [ ] Exercise draw-index and cursor arithmetic near numeric limits; overflow
  must not silently repeat draws or address the wrong row.
- [ ] Active indices map planned positions to physical samples correctly for
  filtered, reordered, and duplicated metadata.

## RuntimeIterator and ordered read scheduling

Source: [runtime.rs](../src/dataset_rt/runtime.rs).

Failure to prevent: slow or failed reads reorder output, deadlock shared workers,
or let completed results grow without bound.

- [ ] Deliberately complete reads out of order and verify planned output order.
  A slow first read must not permit an unbounded reorder buffer.
- [ ] Reserve result capacity before submitting jobs; check active reads and
  buffered results against the operation window under a slow consumer.
- [ ] Dropping an iterator stops future submissions, disconnects result delivery,
  and lets outstanding jobs release resources without trapping pool threads.
- [ ] Corrupt records and worker failures reach the caller at the documented
  boundary without skipped samples or indefinite waits.
- [ ] Account for maximum loaded sample size and transient read/decompression
  buffers; a count-bounded queue alone does not bound bytes for arbitrary inputs.

## WorkerPool

Source: [worker_pool.rs](../src/dataset_rt/worker_pool.rs).

Failure to prevent: one operation monopolizes the shared pool or leaves a caller
waiting forever after a job fails.

- [ ] Test thread-creation failure, submission after disconnection, and job
  unwinding; accepted jobs deliver a result or encounter a cancelled receiver.
- [ ] Multiple reader/writer operations cannot deadlock workers on full result
  queues while callers block submitting more jobs.
- [ ] Queued jobs remain bounded, worker count stays fixed, and shutdown releases
  queued closures and captured resources.
- [ ] Runtime ownership and process boundaries are explicit; a freshly created
  child pool must not reuse inherited native synchronization state.

## Bounded channels

Source: [channel.rs](../src/dataset_rt/channel.rs).

Failure to prevent: lost wakeups, premature disconnection, or resource destructors
running under a lock prevent progress.

- [ ] Zero capacity is rejected; full queues block producers without exceeding
  capacity, and receive order preserves the queue's FIFO contract.
- [ ] Last-sender drop wakes receivers and allows queued values to drain;
  last-receiver drop wakes blocked senders and disconnects delivery.
- [ ] Cloned endpoints share one queue and keep it connected until the last owner
  drops. Concurrent transport neither loses nor duplicates values.
- [ ] Timeouts do not close the channel or restart the deadline after every
  wakeup; waits tolerate spurious wakeups.
- [ ] Queued payload destruction happens outside the queue lock. Check teardown
  with reentrant or slow destructors and previously active parent runtimes.

## CacheBuilder and native writer pipelines

Sources: [storage.rs](../src/dataset_rt/storage.rs),
[writer.rs](../src/dataset_rt/writer.rs),
[writer/pipeline.rs](../src/dataset_rt/writer/pipeline.rs).

Failure to prevent: parallel serialization changes physical sample order or
publishes an incomplete cache after an ingestion or disk error.

- [ ] Out-of-order worker completion still commits samples, metadata, indexes,
  checksums, and source outcomes in their required order.
- [ ] Slow commit applies backpressure before ingestion accumulates an unbounded
  number of Python inputs or serialized records.
- [ ] Source iteration errors, compression failures, disk-full conditions, and
  interruption leave no newly published incomplete cache.
- [ ] Shard rotation handles empty and oversized records with documented target
  size semantics; offsets and byte lengths use checked arithmetic.
- [ ] Finish flushes and durably completes required files before publication;
  cleanup removes only temporary files owned by this operation.
- [ ] Existing-cache reuse honors requested validation without rewriting a
  completed cache or bypassing required shape checks.

## Spawned source-writer supervision

Source: [writer.py](../dataset_rt/writer.py).

Failure to prevent: multiple children own the same destination, a failed child
strands resources, or a retry repeats external source side effects.

- [ ] Preflight rejects duplicate, case-folded, Unicode-normalized, and reserved
  destination names before starting children; existing foreign temporary paths
  are not adopted or deleted.
- [ ] Each source has one owner and each child at most one active job; transport
  contains descriptors and outcomes rather than per-sample payloads.
- [ ] Test serialization failure, startup failure, death before outcome delivery,
  timeout, malformed messages, and parent interruption. Retain completed results
  in input order and do not automatically retry source side effects.
- [ ] Stop a child before deleting its temporary output. Shutdown joins are
  bounded and escalate termination without deleting published caches.
- [ ] Symlinks, resolved temporary paths, and same-filesystem publication retain
  explicit ownership. Hard process termination may leave inspectable artifacts.
- [ ] Account for aggregate threads, buffers, descriptors, and outcomes across
  all children; document timeout exclusions and source-created subprocesses.

## Manifest, index, shard, and LoadedCache validation

Sources: [storage.rs](../src/dataset_rt/storage.rs),
[storage/manifest.rs](../src/dataset_rt/storage/manifest.rs).

Failure to prevent: plausible metadata makes a missing, incompatible, or corrupt
cache appear complete, or ordinary startup reads all payloads.

- [ ] Missing or malformed manifests, unsupported versions, inconsistent schemas,
  duplicate reserved fields, and mismatched counts fail clearly.
- [ ] Reject malformed index lengths, invalid shard references, overflowing or
  out-of-file record ranges, and missing shard files before unsafe access.
- [ ] Check metadata schema and row-count agreement with the manifest and index;
  redundant embedded metadata validation must follow its documented policy.
- [ ] Required shape validation remains active when full checksum validation is
  disabled. Checksum failures are detected when `validate_cache=True` requests it.
- [ ] Default construction avoids hashing all shards or eagerly expanding all
  metadata cells. Account explicitly for necessary manifest and index storage.
- [ ] Validate on-disk names and paths so records cannot redirect reads or writes
  outside their intended cache directories.

## ShardReaderCache and record access

Source: [storage.rs](../src/dataset_rt/storage.rs).

Failure to prevent: random access exhausts file descriptors, reuses a stale
handle, or trusts corrupt lengths before allocating memory.

- [ ] Many-cache/shard workloads keep open handles within the configured cache
  bound and release evicted handles.
- [ ] Repeated random reads seek correctly and return the addressed record;
  worker-local readers must not share a mutable file cursor accidentally.
- [ ] Truncated metadata envelopes and payloads fail without unchecked slicing;
  validate lengths and range arithmetic before allocating record buffers.
- [ ] Thread-local handle retention has an explicit lifetime; cache immutability
  and replacement assumptions must not conceal stale reads.

## Per-record compression

Sources: [compression.rs](../src/dataset_rt/compression.rs),
[types.rs](../src/dataset_rt/types.rs).

Failure to prevent: compression changes payload meaning or corrupt size headers
cause excessive allocation before an error.

- [ ] Round-trip empty, incompressible, repetitive, and large payloads for every
  supported algorithm; compression is per record and preserves random access.
- [ ] Unknown algorithms, truncated envelopes, malformed LZ4 data, and impossible
  decoded lengths fail clearly.
- [ ] Compression policy and manifest agree; advisory ratio metadata must not
  become a correctness assumption about actual compressed sizes.
- [ ] Include stored record buffers and decoded buffers in peak memory estimates;
  verify how untrusted size headers are bounded before allocation.

## Manifest migration and update reports

Sources: [storage/migration.rs](../src/dataset_rt/storage/migration.rs),
[storage/manifest.rs](../src/dataset_rt/storage/manifest.rs),
[records.py](../dataset_rt/records.py).

Failure to prevent: an explicit identity-preserving upgrade renumbers samples,
partially rewrites payload files, or misreports persistence after a failure.

- [ ] Preflight all targets before replacement, reject conflicting identities,
  and retain resolved legacy IDs rather than recomputing name-derived IDs.
- [ ] Update only manifests; indexes, shards, active metadata, and live iterator
  state remain unchanged. Already-upgraded targets are idempotent.
- [ ] Inject failures before write, before rename, and after rename during
  directory sync. Report completed and durability-uncertain entries accurately.
- [ ] Partial updates are retryable in the original legacy cache order; do not
  imply an atomic transaction across multiple cache directories.
- [ ] Require exclusive caller ownership for mutation and remove only owned
  temporary manifests; use no speculative lock files.

## Writer profiling and progress

Sources: [writer/profiler.rs](../src/dataset_rt/writer/profiler.rs),
[writer/progress.rs](../src/dataset_rt/writer/progress.rs).

Failure to prevent: optional observability changes cache correctness, blocks
cancellation, or reports ingestion as durable completion.

- [ ] Disabled profiling avoids collecting detailed timing state or producing
  artifacts. Progress settings do not change sample order or results.
- [ ] Rates and totals distinguish queued, committed, and published work;
  empty sources and zero elapsed time do not produce invalid statistics.
- [ ] Profiling output failure and interrupted writes follow the documented error
  policy without concealing the cache's actual publication state.
- [ ] Source-level statistics stay bounded by source/stage count, and child
  progress output does not compete with the parent's display.

## PyO3 surface, stubs, and public Python facade

Sources: [lib.rs](../src/dataset_rt/lib.rs),
[_dataset_rt.pyi](../dataset_rt/_dataset_rt.pyi),
[api.py](../dataset_rt/api.py), [__init__.py](../dataset_rt/__init__.py).

Failure to prevent: runtime behavior, static types, pickle paths, and public
imports describe different interfaces.

- [ ] Changed native signatures, return shapes, and errors are reflected in
  stubs and wrapper conversions; direct extension calls preserve validation.
- [ ] Public classes keep supported import and pickle identities. Implementation
  modules do not depend on the public facade and create import cycles.
- [ ] GIL release, Python callbacks, and signal checks preserve object ownership
  and responsiveness without introducing hidden Python sample queues.
- [ ] Generated API documentation and examples match accepted values, units,
  collation output, and mutation/lifetime behavior.

## Legacy Torch iterable view

Source: [integrations/torch.py](../dataset_rt/integrations/torch.py).

Failure to prevent: a wrapper around a live dataset is mistakenly used as a
multiprocess reconstruction adapter.

- [ ] The view delegates current dataset length and iteration without changing
  sample types or sampling semantics.
- [ ] Worker use fails clearly rather than consuming inherited native state or
  silently duplicating a parent reader.
- [ ] Missing Torch raises a focused optional-dependency error only when the
  integration is requested.

## DataLoader orchestration and worker budgets

Sources: [integrations/loader.py](../dataset_rt/integrations/loader.py),
[integrations/loading.py](../dataset_rt/integrations/loading.py),
[dataset.py](../dataset_rt/dataset.py).

Failure to prevent: independent workers multiply the epoch budget, alter the
promised population, or retain native state from another process. These checks
cover ordinary DataLoader workers and initialized default-group DDP.

- [ ] Invalid options fail before reading/serializing metadata: worker counts,
  batch size, sample count, context, persistence, timeout, prefetch, and seed.
  Finite counts must fit Python's length protocol and native integer bounds.
- [ ] Inherit `len(dataset)`, including `set_epoch_len`, once at construction;
  explicit budgets override it globally. Later source edits require rebuilding.
- [ ] Compare `len(loader)` with emitted batches for short/exact/long windows,
  uneven tails, excess workers, both partition modes, and both `drop_last`
  settings. Allocate whole batches and at most one tail across one total budget.
- [ ] Sequential reads randomize neither metadata nor native output. Explain
  wraparound, replicated overlap, and worker interleaving rather than promising
  global order or unique physical coverage.
- [ ] Reading every active row once requires a complete sequential split pass,
  a budget equal to the active row count, divisibility across ranks, and no dropped tail. Active duplicate
  rows still intentionally repeat their physical sample.
- [ ] Split consumers reproduce one common seeded ordering before slicing. Unequal-weight tests
  expose the difference between per-partition and global weighted distributions;
  shuffling does not make fixed worker quotas globally exact.
- [ ] Replicated workers receive the full population but share the epoch budget;
  weighted sampling uses replacement and is not a shuffled permutation.
- [ ] State reproducibility conditions: fresh loaders, same seed and topology,
  persistent versus nonpersistent workers, and partial passes with discarded
  prefetch. Repeated passes need not replay persistent reader streams.
- [ ] Setup creates native readers in the consumer before the user's initializer;
  zero-quota workers create none. PID mismatches and unexpected worker topology
  fail explicitly; serialization excludes initialized readers.
- [ ] Include Parquet decoding, seeded permutation, selected IPC, native metadata/index
  copies, Torch batch prefetch, and native read buffers in process-tree memory.
  Control pickle size must be independent of full metadata byte size.
- [ ] Collation receives lists even for batch size one; transformed samples and
  custom batch return types agree with overloads and examples.
- [ ] Initialization, transform/read errors, timeout, worker death, interruption,
  and partial teardown propagate or clean up under supported start contexts.

### Loader and reconstruction review

Evidence uses real native caches, fork/spawn/forkserver workers, and CPU Gloo
ranks. It establishes neither GPU-kernel nor multi-host behavior. Checklists for
other abstractions remain review templates rather than blanket claims of proof.

| Failure condition | Evidence |
| --- | --- |
| Ignored options or incorrect finite lengths | Serial option, inherited-budget, numeric-limit, batching, and wraparound tests; whole-batch worker quotas plus at most one local tail. |
| Shuffle silently implies validation | Both split/replicate modes exercise sequential and weighted reads. No flag selects a validation mode. |
| Split quotas pretend to reproduce global weights | Extreme-weight tests emit 50/100 heavy draws in split/replicate modes respectively. Replicate preserves full-population replacement sampling; split approximates the distribution. |
| Worker IPC grows with metadata | `test_compact_pickle_does_not_include_metadata` and measured 1/2/4-worker control sizes: 540/609/748 bytes, unchanged between 1,795-byte and 1,001,811-byte metadata IPC. Native handles and materialized populations are excluded. |
| Reconstruction loses accepted state | Config round-trip tests preserve duplicate order, weights, extras, date/time and nested types, epoch length, and fresh cursors. Relocated exports use absolute cache references. |
| Malformed artifacts bypass Rust | Missing/malformed configs or metadata, unsupported versions, row-count mismatches, and invalid saved weights fail. Rust remains authoritative for restored identities and weights. |
| Failure destroys caller-owned files | Export refusal and failed-sync tests preserve existing files. Each loader allocates an exclusive subdirectory; failed construction removes its owned output. |
| Premature cleanup invalidates workers | Serial and real persistent fork/spawn iterator tests retain temporary artifacts after loader deletion, then remove them after final iterator teardown. Explicit work directories retain snapshots. |
| Unpicklable transforms fail after expensive preparation | Multiprocess callback validation precedes export; zero-worker local callbacks remain supported. Serialization cannot prove child imports, so real startup supervision still applies. |
| Wrong-PID readers or worker topology | Lazy setup, initializer ordering, pickle exclusion, inherited-fork rejection, and unexpected consumer-count tests. Zero quotas avoid native construction. |
| Worker death or interruption hangs cleanup | Real-worker initializer/transform/native errors, death, timeout, partial teardown, and Ctrl-C tests run with independent deadlines under supported contexts. |
| Rank lengths diverge or remainder exceptions recur | Real DDP tests cover two/four ranks, zero/one/two loading workers, padding/discarding, zero effective budgets, seeded replay, persistent readers, common random partition seeds, and terminal failures. Training uses ordinary DDP without join to conceal unequal lengths. |

Workers map shared Arrow metadata, original cache indexes, and parent-prepared
sampling snapshots. Selected physical indices, original weights, and cumulative
weights are shared within a loader export; cursors and bounded queues remain
process-local. Untouched unpartitioned populations use implicit unit weights.
No dataset-scale Python row-object bridge or full-table IPC transport is used.
The historical smoke measurements below predate shared Arrow mapping.

On the acceptance Mac, one-repeat spawn smoke measurements used 512 samples in
two caches, 64-byte payloads, batch size 32, and cheap transforms. The wide case
added 32 KiB metadata per row (16 MiB logical metadata). Values are whole-tree
summed RSS, which can double-count shared pages; startup includes interpreter and
Torch costs. Concurrent acceptance tests and a single repeat prevent throughput
or causal memory claims.

| Workers | Narrow cold first batch, ms | Wide cold first batch, ms | Narrow peak RSS, MiB | Wide peak RSS, MiB |
| --- | ---: | ---: | ---: | ---: |
| 0 | 1.4 | 11.5 | 264.7 | 400.3 |
| 1 | 454.4 | 484.9 | 537.4 | 719.4 |
| 2 | 483.0 | 734.6 | 794.0 | 1012.4 |
| 4 | 894.2 | 630.3 | 1311.9 | 1642.2 |

Reproduce using `scripts/bench_reader.py --samples-per-cache 256 --caches 2
--payload-bytes 64 --batch-size 32 --contexts '["spawn"]' --workloads '["cheap"]'
--shuffles '[false]' --repeats 1`, adding `--metadata-bytes 32768` for the wide case.
The compact transport gate is supported by measured pickle-size independence,
real worker tests, and explicit process-memory accounting; this is not a claim of
zero-copy Parquet loading or constant total memory.

Verification: `just check` passed with 518 Python tests and 15 Rust tests,
including formatting, lint, precise types, Pyrefly, generated docs, Clippy, and
native rebuild. The separate slow CPU DDP matrix passed all 50 tests; the updated
two-rank example completed its requested two steps per rank. Rust source and
binding signatures remain unchanged by this reconstruction implementation.

## Portable benchmark

Invert the result: what would make a plausible timing misleading or leave a job
running after failure?

| Abstraction | Failure to prevent | Check |
| --- | --- | --- |
| CLI configuration | Invalid topology reaches worker startup | Validate positive counts, existing cache directories, supported contexts, and CUDA process context before launch. |
| Local launcher | Nested ranks or orphaned jobs | Reuse external `RANK` identity; supervise only the owned local process session with a finite deadline. |
| Rank inputs | Ranks train against different configurations | Compare configuration, metadata, and source fingerprints before training. |
| Loader measurement | Progress hides unequal work | Check compact partition plans, actual samples, batches, and agreement across ranks. |
| Synthetic source and transform | Incorrect reads still produce tensors | Validate fixture payload identity and ordered split output; keep payload generation streaming and collation batch-bounded. |
| Training step | A successful reader run conceals broken collectives | Run real DDP backward steps and compare final model parameters. |
| Replay | Repeatability is assumed | Compare a bounded four-batch prefix from a fresh seeded loader. |
| Resource observer | Monitoring creates unbounded state | Retain maxima only; stop and join the observer after every pass. |
| Report | Numbers imply unmeasured guarantees | Record startup, versions, code fingerprints, and memory limits; distinguish CPU verification from GPU and physical multi-host verification. |

Rust cache validation, sampling, queues, and cancellation retain their existing
checklists above. The benchmark uses those public APIs without changing native
authority. See [remote validation](remote-validation.md) for measurement limits
and hardware acceptance commands.

Local acceptance: `just check` passed 528 Python tests and 15 Rust tests.
The focused benchmark suite passed 19 tests; four CUDA/NCCL cases skipped on
this CPU-only machine. A native/serial/spawn reader smoke run included eight
loading workers. The macOS ARM64 wheel contains the benchmark modules and extra,
and its extracted module entry point passed the CLI help check. GPU throughput
and physical multi-host behavior remain hardware acceptance tasks.

## Training failure analysis: nonpersistent worker replay — 2026-10-13

The user reported affected training with a 10-million-sample weighted population
and a 1-million-sample epoch. With loading workers and
`persistent_workers=False`, each DataLoader pass reconstructs native readers
from the same saved worker seeds and resets their draw offsets to zero. The same
weighted draw sequence repeats each epoch when the snapshot and topology are
unchanged. A million draws can contain duplicates and do not represent a million
distinct samples. The remaining population is never explored beyond that fixed
sequence. Sequential cursors reset too. Metadata and weights survive; progress
through the sampling stream does not.

`seed=None` does not prevent replay: a common random seed is chosen once when the
loader is built, and its derived worker seeds are retained in the construction
recipe. PyTorch's worker randomness is not the native DatasetRT sampling seed.

The default copied PyTorch's `persistent_workers=False` without accounting for
DatasetRT's worker-owned sampling progress. Existing replay tests verified the
behavior but did not require a warning or treat it as a training coverage hazard.
Earlier assistant advice incorrectly said persistence was unnecessary for
correctness before checking reconstruction and native draw-offset initialization.
The user reports training impact; its duration and model-quality impact have not
been measured here.

The initial mitigation defaults to persistent workers and warns at loader construction
whenever positive loading workers
use nonpersistent readers, documents seed reuse and cursor reset, and tests both
explicit and omitted seeds. Persistent workers retain native progress; zero-worker
loading retains its reader in the main process. The warning does not repair old
training runs or advance an epoch counter for reconstructed workers. Parent-owned
epoch or draw-offset propagation remains a separate correctness improvement.

The 0.5.8 guard rejects `persistent_workers=False` for all positive loading worker
counts, including split populations. Validation
runs before metadata export or worker startup, even with `verbose=False` and
`seed="random"`. Persistence or main-process loading retains sampling progress;
split populations require persistence too. This prevents new worker-restart
replay configurations; it cannot repair results from earlier training runs.

Additional 0.5.8 guards reject sequential replication across multiple active
consumers, zero-batch `drop_last=True` epochs, and `WORLD_SIZE>1` launchers without
an initialized process group. These checks use O(1) configuration and budget
validation before exporting metadata or starting workers. Recreating a loader with a
fixed seed still intentionally replays its stream; persistence protects repeated
passes of the same loader, not independent loader construction.

### Loader default review

| Default | Consequence and guidance |
| --- | --- |
| `num_workers="auto"`, `persistent_workers="auto"` | Select up to four loading processes from the per-rank CPU budget minus one. A one-CPU budget selects zero and keeps the main-process reader. Auto persistence follows process availability; explicitly disabling it rejects all positive worker counts. |
| `shuffle=True`, `seed="random"` | Weighted sampling with replacement; randomness is selected once per loader, not once per epoch. Persistence advances draw offsets while retaining the seed. Explicit integers and fixed topology give reproducible fresh loaders. |
| `samples_per_epoch=None` | Inherits the dataset's configured epoch length at construction, which may be shorter than the population. A short epoch neither reduces the population nor guarantees coverage. |
| `worker_partition=None` | Shuffled loading defaults to replicate for global weighted sampling; sequential loading defaults to split to avoid duplicate starts. Replicate shares immutable mapped sampling state. Explicit split can distort weighted frequencies. |
| `batch_size=1`, `drop_last=False` | Keeps incomplete batches; distributed budgets may pad counts. Set batching and tail policy explicitly for training. |
| `native_num_workers="auto"`, `prefetch_factor="auto"` | Select 1–4 native threads using the same CPU-budget observation as automatic process selection. Auto prefetch resolves to two batches per loading worker or disabled with zero workers. Private buffers multiply across ranks and workers. |
| `verbose=True` | Log resolved seeds, counts, prefetch, and reader starts/passes; restarted readers report sampling resets. Quiet mode suppresses these events but retains validation errors. |
| `multiprocessing_context="spawn"` | Start fresh loading processes by default. `"inherit"` selects Python's platform default; zero-worker loading omits the context. Spawn requires a guarded entry point and picklable callbacks. |
| `pin_memory=False`, `timeout=0` | No pinned-memory transfer optimization and no positive loader timeout. Choose these according to accelerator and failure-detection needs. |

- [ ] A new worker-lifecycle implementation must prove continuing draw/cursor
  progress across reconstructed readers, with both explicit and omitted seeds.
- [x] Earlier fork/spawn/forkserver tests demonstrated that restarted workers
  replay short weighted epochs with different PIDs and unchanged draw sequences.
  Current tests reject worker-restart configurations before workers start, with
  fixed and random seeds, and verify persistent workers continue their exact
  weighted streams. Checking saved weights alone would not detect this failure.

## Writer memory failure analysis — 2026-11-05

Status: **unresolved production scalability defect**. The Arrow offset fix and
panic hardening address specific failures; they do not establish bounded total
writer memory. No production memory ceiling or time-to-failure has been measured.

### Cause and scale

Source: [CacheBuilder in storage.rs](../src/dataset_rt/storage.rs).
`push_sample()` writes the payload record to its shard, then appends the metadata
row to `metadata_rows` and the index entry to `index`. Both collections remain
alive until `finish()` writes the metadata and index files. Payload bytes are
streamed, but metadata and index state accumulate with accepted sample count.

For ten million samples with 200 bytes of string metadata per sample, retained
string bytes alone total 2 GB (decimal). Three `u64` fields per index entry add
240 MB before vector spare capacity. This excludes each row's vector, metadata
enum values, string/vector capacities, allocator overhead, other metadata values,
shard manifests, source-process memory, and bounded in-flight payloads. It is an
illustrative accounting example, not an RSS measurement or a safe size limit.

Retained state grows as O(total metadata bytes + samples × metadata columns +
shards). Independent writer processes add their own retained state. A bounded
pipeline limits in-flight work, not these completed-sample accumulators.
`max_shard_bytes` rotates payload files; it does not flush metadata or index rows.
Reducing `prefetch_size` cannot bound the accumulating portion of writer memory.

### What can fail

| Failure | Observable effect | Recovery and integrity limit |
| --- | --- | --- |
| Memory pressure and swapping | Throughput can collapse as the cache grows; other training or preprocessing processes compete for RAM. | A write may still complete, but no predictable RAM ceiling exists. |
| Collection growth | Row/index vector growth can require a larger allocation and additional transient memory, depending on allocator behavior. | These accumulators still use infallible allocation paths; panic containment does not make allocator aborts recoverable. |
| Allocation abort or OS kill | The process can exit without returning a Python error, potentially after hours of source work. | Destructors and handled-error cleanup do not run reliably on abrupt termination. |
| Interrupted publication | Shards and partially written auxiliary files can remain in the temporary cache directory. | No completed cache is published before the manifest and publication steps succeed; abandoned temporary files can consume disk space. |
| Late failure and retry | Metadata/index finalization starts only after ingestion, so accumulated RAM and substantial completed I/O coexist near the end. | The writer has no ingestion checkpoint/resume contract; a retry must rebuild the failed source rather than continue its accepted rows. |

The user-provided backtrace confirms an Arrow byte-array offset overflow in
54.3.1. The cache writer constructed a whole-cache `StringArray`, whose signed
32-bit offsets cannot represent a string column above roughly 2 GiB. Version
0.4.9 introduced row- and string-byte-bounded Arrow batches. Version 0.4.10 adds
validation, fallible allocations on selected paths, and diagnostic containment
for dependency unwinds. Those mitigations do not remove the retained row/index
collections. Catching an unwind also cannot recover an allocator abort, OS kill,
or invalid memory access.

### Required design and acceptance evidence

Stream metadata batches and fixed-width index entries into their final cache
files during ingestion, under the existing temporary cache directory. Keep only
the current bounded batch, counters, shard descriptors, and bounded pipeline
state. These files are cache artifacts, not an internal Python/Rust transport.
Preserve deterministic row order, checksums, durability, handled-failure cleanup,
and manifest-last publication. Explicitly account for shard-manifest state,
which still grows with shard count.

- [ ] Remove full-cache metadata-row and index-entry collections from the writer.
- [ ] Bound metadata batches by row count and bytes, including a documented policy
  for a single row larger than the normal batch target.
- [ ] Show a memory plateau as sample count increases with fixed schema, sample
  size, queue settings, and controlled shard count; account separately for
  O(shards) manifest state and independent processes.
- [ ] Exercise high metadata volume and many samples across multiple caches;
  report process memory and throughput rather than inferring bounds from queues.
- [ ] Inject metadata/index write failures and interruptions before publication;
  verify typed errors, cleanup, rejection of incomplete caches, and retry behavior.
- [ ] Verify output ordering, sample identities, checksums, and compatibility for
  both compressed and uncompressed caches.
