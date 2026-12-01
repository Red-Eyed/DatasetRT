# DataLoader sampling memory

Local measurements on 2026-12-01 compare the previous dense worker
reconstruction with shared sampling snapshots. Both paths produced identical
physical draw digests in every paired case.

![Measured worker-private memory before and after shared sampling snapshots](assets/sampling-memory.svg)

At 10 million rows, mean private resident memory fell from about 425 MB to
185 MB per worker. At 30 million rows, the final untouched-population run fell
from 876 MB to 187 MB; custom weighted sampling fell from 786 MB to 188 MB.
With four workers at 10 million rows, combined worker-private residency fell
from 1.70 GB to 0.74 GB. These are measured USS values, not calculated array
sizes or total system RAM savings. MB and GB use decimal units.

The new workers stayed near their interpreter/runtime baseline as the population
tripled. Source datasets with explicit edits still retain their accepted arrays
in the parent. Parent peak USS was approximately unchanged between paired
representations; this work targets duplicated worker state.

## Measurement boundary

The workloads use two synthetic caches with repeated addresses of one real
writer-generated payload record and streamed numeric metadata. They isolate
sampling overhead rather than image decoding or production storage throughput.
Each case uses 52,000 draws, batch size 32, one native reader thread per worker,
native prefetch two, Torch prefetch one, and persistent spawned workers. Weights
are either untouched unit weights or `(sample_id % 17 + 1) / 3`.

Workers measure themselves after every consumer has delivered a batch, so
startup does not count metadata pages as uniquely resident simply because
other workers have not mapped them yet. USS excludes shared resident pages;
macOS compression, paging, and page ownership can change its value. Earlier
30-million-row trials had lower baseline USS under different memory pressure.
The graph uses one final paired trial per case, not a statistical confidence
interval. Resident shared pages still consume RAM, and summed RSS double-counts
them. No 379-million-row end-to-end memory reduction is claimed.

The legacy baseline retains the previous worker reconstruction and weighted
sampler. Both cases use the current parent preparation, including sampling
artifact creation; construction timings therefore do not compare the complete
old release against the new implementation. Timings are diagnostic, not
representative read-throughput acceptance results.

The tested implementation is the local development extension accompanying this
report, on branch `0.6.rc`, based on commit `2d304f1`. Its package metadata is
still `0.5.14`; it is not a published prerelease. The environment was macOS
27.2.1 ARM64, CPython 3.11.15, Torch 2.14.1, psutil 7.2.2, Arrow 26.0.0, and
Polars 1.43.1. Exact per-worker observations, parent peaks, timings, and output
digests are retained in [the JSON results](sampling-memory-results.json).

## Reproduce

The benchmark generates its private fixtures automatically and writes JSON.
Progress goes to stderr; `--quiet` suppresses it. Run cases without concurrent
benchmarks or test suites:

```bash
uv run --python 3.11 --extra dev scripts/bench_sampling_memory.py --output plan/evidence/sampling-memory-uniform.json
uv run --python 3.11 --extra dev scripts/bench_sampling_memory.py --weighted --output plan/evidence/sampling-memory-weighted.json
uv run --python 3.11 --extra dev scripts/bench_sampling_memory.py --populations '[10000000]' --workers 4 --output plan/evidence/sampling-memory-four-workers.json
```

The default populations are 10 million and 30 million rows across both caches
combined. Private-memory queries require process-inspection permissions on
macOS. Do not substitute RSS for USS and call the difference private-memory
savings.
