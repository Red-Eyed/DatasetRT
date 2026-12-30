---
title: Use DatasetRT with a PyTorch DataLoader
description: Build a finite PyTorch DataLoader over cached payloads with explicit spawned workers, deterministic weighted sampling, and Python tensor decoding.
---

# Use DatasetRT with a PyTorch DataLoader

DatasetRT caches bytes and metadata; Python transforms turn those bytes into
training inputs. Use `CachedDataset.to_torch_dataloader()` for finite batches and
managed loading processes backed by native reader threads.

For 32 requested samples and batch size 8, one training process receives four
batches. Two loading workers divide that work; they do not multiply it to 64
samples. Native reader threads and Python loading processes are separate settings.

## Complete example

Install `dataset-rt` and the appropriate [PyTorch build](https://pytorch.org/get-started/locally/).
Save this as `train_cached.py` and run `uv run train_cached.py`. Keep the guarded
entry point and module-level transform: spawned workers must import them.

```python
"""Unpack cached training dictionaries in spawned PyTorch loading workers."""

import pickle
from collections.abc import Iterator
from pathlib import Path

import torch
from pydantic import TypeAdapter
from typing_extensions import TypedDict

import dataset_rt as drt


class TrainingRecord(TypedDict):
    """Describe the Python dictionary packed into each cache payload."""

    features: list[float]
    target: int


RECORD_ADAPTER = TypeAdapter(TrainingRecord)


class TrainingSamples:
    """Pack complete records while keeping targets queryable as metadata."""

    name = "training_records_v1"

    def __iter__(self) -> Iterator[drt.CacheInput]:
        """Serialize one preprocessed dictionary at a time."""
        for index in range(32):
            record = TrainingRecord(features=[index / 32, 1.0], target=index % 2)
            yield drt.CacheInput(
                data=pickle.dumps(record, protocol=pickle.HIGHEST_PROTOCOL),
                metadata={"target": record["target"]},
            )


def decode(sample: drt.CachedSample) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack and validate a record before Torch collates a bounded CPU batch."""
    record = RECORD_ADAPTER.validate_python(pickle.loads(sample.data))
    features = torch.tensor(record["features"])
    target = torch.tensor(record["target"], dtype=torch.long)
    return features, target


def main() -> None:
    """Construct a fixed loader topology and consume one finite sample budget."""
    runtime = drt.DatasetRuntime(num_workers=2)
    result = runtime.from_cache_sources(
        TrainingSamples(),
        Path("cache_torch"),
        reader_config=drt.ReaderConfig(seed=42, shuffle=True),
    )
    match result:
        case drt.CacheSourcesDatasetSuccess(dataset=dataset):
            pass
        case failure:
            raise RuntimeError(failure)

    loader = dataset.to_torch_dataloader(
        sample_transform_fn=decode,
        batch_size=8,
        samples_per_epoch=32,
        num_workers=2,
        native_num_workers=1,
        shuffle=True,
        seed=42,
        multiprocessing_context="spawn",
    )
    for features, targets in loader:
        print(features.shape, targets.shape)


if __name__ == "__main__":
    main()
```

The loader emits four batches with feature shape `[8, 2]` and target shape `[8]`.
The loader's explicit seed controls its shuffled readers. Decode tensors on the
CPU in loading workers, then transfer batches to the training device as needed.

## Sampling, workers, and memory

- Shuffled loading samples by weight with replacement. For reproducibility,
  keep the seed, worker topology, active metadata, and stream history fixed.
- Persistent loading workers are automatic when `num_workers > 0`, allowing
  sampling streams to continue between epochs. All positive
  worker counts reject `persistent_workers=False` at construction: restarting
  readers would replay their initial stream, including with `seed="random"`.
  Keep persistence enabled, or use `num_workers=0` to retain the main-process
  reader. Split mode also requires persistent workers.
- Sequential replication rejects multiple active consumers because their cursors
  would read the same prefix. Use `worker_partition="split"` for sequential reads.
- `drop_last=True` rejects a budget below `world_size * batch_size` rather than
  returning an empty epoch. Increase the budget, reduce the batch size/rank count,
  or disable `drop_last`.
- A launcher advertising `WORLD_SIZE>1` requires an initialized distributed process
  group before loader construction; otherwise construction raises `RuntimeError`.
- The default shuffled partition mode replicates the population for global
  weighted frequencies. Consumers share immutable mapped sampling state;
  decoded samples and prefetched batches still multiply with worker count.
  Explicit split mode changes the weighting tradeoff.
- Apply metadata edits **before** constructing the loader. Existing loaders use
  their exported snapshot. Build a new loader when the active population changes.
- Set `num_workers=0` for a single-process baseline. Native reading remains
  parallel through `native_num_workers`; more Python processes are not always faster.

The legacy `to_torch_iterable_dataset()` adapter requires a Torch DataLoader with
`num_workers=0`. Use the API demonstrated here for multiprocessing.

For distributed global sample budgets, padding, and ordering guarantees, see
the [loader contract](runtime-guide.md) and [API reference](python-api.md). Run the
[portable benchmark](remote-validation.md) on your own hardware before choosing
a worker count.

Additional PyTorch options can be passed with
`dataloader_kwargs={"in_order": False}`. This allows batches to arrive in
completion order and can affect reproducibility. The installed PyTorch version
must support the supplied options. Keys matching explicit helper arguments,
`dataset`, `sampler`, or `batch_sampler` are rejected.

## Use a custom sampler

Create a `dataset_rt.KeyedDataset(open_dataset)` for caller-defined example keys.
The factory receives a runtime and returns a reader with `__getitem__` for those
keys. Pass a sized rank-local `sampler` to `dataset.to_torch_dataloader()`.
A key can be an integer or an importable, picklable record with the
information needed to build one example. Each loading process opens its own
readers through the factory and keeps them across epochs.

The sampler runs in the training rank and owns example order, rank assignment,
and epoch changes. Budget equal training steps across DDP ranks using each
sampler's length, batch size, and dropping policy. To make epoch changes visible
to persistent workers, carry the epoch or its seed in each key. PyTorch may
request keys ahead of consumption.

Use `CachedDataset.get_item()` for individual or dependent reads and
`CachedDataset.get_items()` for a finite ordered group of physical references.
Two standalone examples use two CPU ranks and two spawned loading workers per
rank. Each creates its own fixture caches.

- [Temporal windows](https://github.com/Red-Eyed/DatasetRT/blob/main/examples/temporal_windows.py)
  uses a sampler that chooses a group of physical rows per example.
- [Dependent lookups](https://github.com/Red-Eyed/DatasetRT/blob/main/examples/dependent_lookup.py)
  uses a sampler that chooses the starting record. The worker reads its contents
  to decide which records to read next.

```bash
uv run --python 3.11 --extra dev examples/temporal_windows.py
uv run --python 3.11 --extra dev examples/dependent_lookup.py
```
