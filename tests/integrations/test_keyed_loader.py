from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import torch.distributed as dist

from dataset_rt import KeyedDataset

if TYPE_CHECKING:
    from dataset_rt import DatasetRuntime


@dataclass(frozen=True)
class WindowKey:
    """Identify one logical request carrying several values."""

    readings: tuple[int, ...]


class WindowDataset:
    """Construct one record from the exact typed key the sampler produced."""

    def __getitem__(self, key: WindowKey, /) -> int:
        """Reduce one varying-length group to a single example."""
        return sum(key.readings)


class OpenWindows:
    """Record serial factory calls and the native thread setting supplied."""

    def __init__(self) -> None:
        """Keep initialization deferred until the first key is consumed."""
        self.calls: list[int] = []

    def __call__(self, runtime: DatasetRuntime) -> WindowDataset:
        """Return a process-local dataset and record its runtime configuration."""
        self.calls.append(runtime.num_workers)
        return WindowDataset()


def test_keyed_loader_uses_sampler_order_and_reuses_serial_reader() -> None:
    """A sized iterable controls keys and length without reader creation in the constructor."""
    factory = OpenWindows()
    first = WindowKey((1, 2))
    second = WindowKey((4, 3, 6))
    loader = KeyedDataset(factory).to_torch_dataloader(
        sampler=(second, first, second),
        batch_size=2,
        num_workers=0,
        native_num_workers=2,
        collate_fn=tuple,
    )
    assert len(loader) == 2
    assert factory.calls == []
    assert list(loader) == [(13, 3), (13,)]
    assert list(loader) == [(13, 3), (13,)]
    assert factory.calls == [2]


@pytest.mark.parametrize(("num_workers", "native_num_workers"), [(-1, 1), (0, 0)])
def test_keyed_loader_rejects_invalid_worker_counts(
    num_workers: int, native_num_workers: int
) -> None:
    """Reject invalid topology before opening a reader or spawning a worker."""
    with pytest.raises(ValueError, match="workers must be"):
        KeyedDataset(OpenWindows()).to_torch_dataloader(
            sampler=(WindowKey((1,)),),
            num_workers=num_workers,
            native_num_workers=native_num_workers,
        )


@pytest.mark.skipif(not dist.is_gloo_available(), reason="standalone examples require Gloo")
@pytest.mark.parametrize(
    ("filename", "label"), [("temporal_windows.py", "windows"), ("dependent_lookup.py", "search")]
)
def test_keyed_loader_standalone_distributed_examples(filename: str, label: str) -> None:
    """Exercise two ranks, real spawned workers, and persistent reader reuse for each example."""
    script = Path(__file__).resolve().parents[2] / "examples" / filename
    result = subprocess.run(
        [sys.executable, str(script)],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"Rank 0 {label}: (0, 2, 4, 6), 2 workers" in result.stdout
    assert f"Rank 1 {label}: (1, 3, 5, 7), 2 workers" in result.stdout
