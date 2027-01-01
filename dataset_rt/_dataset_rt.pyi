from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import NamedTuple

from typing_extensions import CapsuleType

from dataset_rt.config import WriterConfig
from dataset_rt.records import CacheSource

MetadataValue = bool | int | float | str

class CacheWriteRecord(NamedTuple):
    status: str
    source_name: str
    detail: str

class DatasetRuntime:
    def __init__(self, num_workers: int) -> None: ...

class _LoaderArtifacts:
    @staticmethod
    def create(root: Path, uid: int, managed: bool) -> _LoaderArtifacts: ...
    @staticmethod
    def open(directory: Path) -> _LoaderArtifacts | None: ...
    @property
    def directory(self) -> Path: ...
    @property
    def managed(self) -> bool: ...
    def discard(self) -> None: ...

class CachedDataset:
    def __init__(
        self,
        runtime: DatasetRuntime,
        paths: Sequence[str],
        seed: int,
        prefetch_size: int,
        shuffle: bool,
        validate_cache: bool,
    ) -> None: ...
    def __iter__(self) -> Iterator[tuple[bytes, dict[str, MetadataValue], int, int]]: ...
    def __len__(self) -> int: ...
    def get_item(
        self, cache_id: int, sample_id: int
    ) -> tuple[bytes, dict[str, MetadataValue], int, int]: ...
    def set_epoch_len(self, epoch_len: int) -> None: ...
    def update_manifests(
        self, version: int
    ) -> tuple[bool, list[tuple[str, int, str]], str | None, str]: ...
    def metadata_ipc(self) -> bytes: ...
    def metadata_arrow(self) -> CapsuleType: ...
    def export_metadata_arrow(self, path: str, allow_original: bool) -> tuple[int, bool]: ...
    def metadata_revision(self) -> int: ...
    def export_sampling_snapshot(
        self,
        path: str,
        offset: int,
        length: int,
        order: CapsuleType | None = None,
        revision: int | None = None,
    ) -> None: ...
    def open_sampling_snapshot(
        self, path: str, metadata: CapsuleType | None
    ) -> CapsuleType | None: ...
    def update_metadata_arrow(
        self, metadata: CapsuleType, selection: CapsuleType | None = None
    ) -> None: ...
    def update_metadata_ipc(self, ipc: bytes) -> None: ...
    def samples_metadata_ipc(self) -> bytes: ...
    def set_samples_metadata_ipc(self, ipc: bytes) -> None: ...

def write_cache(
    runtime: DatasetRuntime,
    sources: CacheSource | list[CacheSource],
    base_cache_dir: str,
    writer_config: WriterConfig,
    reuse_existing: bool,
) -> list[CacheWriteRecord]: ...
