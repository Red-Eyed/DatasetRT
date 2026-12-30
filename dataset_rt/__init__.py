"""Reuse preprocessed training records across experiments.

Use DatasetRuntime.from_cache_sources() to build or reuse caches from an
iterable of CacheInput records. Use DatasetRuntime.cached_dataset() to open
existing caches. DatasetRT stores serialized bytes and sample metadata.
Application code decodes the bytes and builds training inputs.

Choose an entry point for the training job.

- CachedDataset iterates stored records and supports metadata filtering,
  weighting, and built-in sampling. Use its to_torch_dataloader() for batches.
- KeyedDataset builds a logical example from a caller-defined key. Give it a
  reader factory, then pass your sampler to to_torch_dataloader(sampler=...).
- CachedDataset.get_item() reads one physical record. Use get_items() with
  SampleRef values to read an ordered group of records.

PyTorch is optional. The Python API guide and runnable examples are linked
from https://red-eyed.github.io/DatasetRT/.
"""

from dataset_rt.api import (
    AbsentManifestTarget,
    Brotli,
    CachedDataset,
    CachedSample,
    CacheInput,
    CacheSource,
    CacheSourceFactory,
    CacheSourcesDatasetError,
    CacheSourcesDatasetResult,
    CacheSourcesDatasetSuccess,
    CacheWriteError,
    CacheWriteResult,
    CacheWriteSuccess,
    DatasetRuntime,
    Err,
    KeyedDataset,
    KeyedReader,
    KeySampler,
    Lz4Fast,
    Lz4HC,
    ManifestUpdateEntry,
    ManifestUpdateError,
    ManifestUpdateReport,
    NoCompression,
    Ok,
    ReaderConfig,
    RecordCompression,
    Result,
    SampleRef,
    ShardCompression,
    SizedTorchIterableDataset,
    WriterConfig,
    WriterProfilerConfig,
    Zstd,
)

__all__ = [
    "Brotli",
    "CacheInput",
    "CacheSource",
    "CacheSourceFactory",
    "CacheSourcesDatasetError",
    "CacheSourcesDatasetResult",
    "CacheSourcesDatasetSuccess",
    "CacheWriteError",
    "CacheWriteResult",
    "CacheWriteSuccess",
    "CachedDataset",
    "CachedSample",
    "SampleRef",
    "DatasetRuntime",
    "KeyedDataset",
    "KeyedReader",
    "KeySampler",
    "ReaderConfig",
    "Lz4Fast",
    "Lz4HC",
    "NoCompression",
    "RecordCompression",
    "ShardCompression",
    "SizedTorchIterableDataset",
    "WriterConfig",
    "WriterProfilerConfig",
    "Zstd",
    "AbsentManifestTarget",
    "Err",
    "ManifestUpdateEntry",
    "ManifestUpdateError",
    "ManifestUpdateReport",
    "Ok",
    "Result",
]
