"""Follow dependent cache lookups on two ranks with two workers per rank.

Run `uv run --python 3.11 --extra dev examples/dependent_lookup.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import torch.distributed as dist
import torch.multiprocessing as mp
from _distributed_sampling import (
    CacheLocation,
    Produced,
    RankSlice,
    Worker,
    cache,
    check_epoch,
    keep_batch,
    start_rank,
)
from pydantic import BaseModel
from torch.utils.data import Sampler
from typing_extensions import override

import dataset_rt as drt

if TYPE_CHECKING:
    from collections.abc import Iterator


@dataclass(frozen=True)
class QueryKey:
    """Select the first record in one dependent-read chain."""

    epoch: int
    slot: int
    query_row: int


class QuerySampler(Sampler[QueryKey]):
    """Rotate the starting queries across ranks without a full index array."""

    def __init__(self, rank_slice: RankSlice) -> None:
        """Use the global query count as the logical epoch size."""
        self.rank_slice = rank_slice
        self.epoch = 0

    def __len__(self) -> int:
        """Count the number of query chains requested by this rank."""
        return len(self.rank_slice.slots())

    @override
    def __iter__(self) -> Iterator[QueryKey]:
        """Assign every physical query row once per epoch."""
        for slot in self.rank_slice.slots():
            row = (slot + self.epoch) % self.rank_slice.total
            yield QueryKey(self.epoch, slot, row)


class Query(BaseModel):
    """Stored query payload selects a rule and the desired evidence depth."""

    text: str
    rule_row: int
    advanced: bool


class Rule(BaseModel):
    """Stored rule payload selects passage rows for this query type."""

    overview_row: int
    details_row: int


@dataclass(frozen=True)
class SearchCaches:
    """Typed user inputs for the three-stage example."""

    queries: CacheLocation
    rules: CacheLocation
    passages: CacheLocation


@dataclass(frozen=True)
class SearchExample:
    """One query and the passages chosen by the dependent lookups."""

    query: Query
    evidence: tuple[str, ...]


@dataclass(frozen=True)
class SearchDataset:
    """Resolve the remaining physical reads after inspecting the initial key."""

    caches: SearchCaches
    queries: drt.CachedDataset
    rules: drt.CachedDataset
    passages: drt.CachedDataset

    def __getitem__(self, key: QueryKey, /) -> Produced[SearchExample]:
        """Fetch the query, then its rule, then the rule-selected passages."""
        raw_query = self.queries.get_item(self.caches.queries.cache_id, key.query_row)
        query = Query.model_validate_json(raw_query.data)

        raw_rule = self.rules.get_item(self.caches.rules.cache_id, query.rule_row)
        rule = Rule.model_validate_json(raw_rule.data)
        rows = (rule.overview_row, rule.details_row) if query.advanced else (rule.overview_row,)
        refs = tuple(drt.SampleRef(self.caches.passages.cache_id, row) for row in rows)
        evidence = tuple(sample.data.decode() for sample in self.passages.get_items(refs))
        return Produced(key.epoch, key.slot, Worker.current(), SearchExample(query, evidence))


@dataclass(frozen=True)
class OpenSearch:
    """Share one worker-local runtime across the three cache readers."""

    caches: SearchCaches

    def __call__(self, runtime: drt.DatasetRuntime) -> SearchDataset:
        """Open all inputs in the process that will materialize requests."""
        return SearchDataset(
            self.caches,
            self.caches.queries.open(runtime),
            self.caches.rules.open(runtime),
            self.caches.passages.open(runtime),
        )


def check_search(example: SearchExample) -> None:
    """Check that the source query and its rule select the correct payloads."""
    expected = "Deploy the release." if example.query.rule_row == 0 else "Choose a snapshot."
    assert example.evidence[0] == expected
    assert len(example.evidence) == (2 if example.query.advanced else 1)


def run_rank(rank: int, world_size: int, rendezvous: str, search: SearchCaches) -> None:
    """Supply a user-defined sampler for just the initial record of each chain."""
    start_rank(rank, world_size, rendezvous)
    try:
        partition = RankSlice(rank, world_size, search.queries.row_count)
        sampler = QuerySampler(partition)
        loader = drt.KeyedDataset(OpenSearch(search)).to_torch_dataloader(
            sampler=sampler,
            batch_size=2,
            num_workers=2,
            native_num_workers=1,
            collate_fn=keep_batch,
        )
        first = check_epoch(loader, partition, 0, check_search)
        sampler.epoch = 1
        second = check_epoch(loader, partition, 1, check_search)
        assert second.workers == first.workers
        print(f"Rank {rank} search: {first.slots}, {len(first.workers)} workers", flush=True)
        del loader
    finally:
        dist.destroy_process_group()


def main() -> None:
    """Write fixture caches once and launch two ranks on this machine."""
    with TemporaryDirectory(prefix="dataset-rt-typed-samplers-") as directory:
        root = Path(directory)
        runtime = drt.DatasetRuntime(num_workers=1)
        query_records = (
            Query(text="Deploy service", rule_row=0, advanced=False),
            Query(text="Recover server", rule_row=1, advanced=True),
            Query(text="Deploy model", rule_row=0, advanced=True),
            Query(text="Find backup", rule_row=1, advanced=False),
            Query(text="Deploy update", rule_row=0, advanced=False),
            Query(text="Restore database", rule_row=1, advanced=True),
            Query(text="Deploy hotfix", rule_row=0, advanced=True),
            Query(text="Find snapshot", rule_row=1, advanced=False),
        )
        rules = (Rule(overview_row=0, details_row=1), Rule(overview_row=2, details_row=3))
        search = SearchCaches(
            queries=cache(
                runtime,
                root,
                "queries",
                (query.model_dump_json().encode() for query in query_records),
            ),
            rules=cache(
                runtime, root, "rules", (rule.model_dump_json().encode() for rule in rules)
            ),
            passages=cache(
                runtime,
                root,
                "passages",
                (
                    b"Deploy the release.",
                    b"Verify service health.",
                    b"Choose a snapshot.",
                    b"Verify the restored data.",
                ),
            ),
        )
        mp.spawn(
            run_rank,
            args=(2, (root / "rendezvous").as_uri(), search),
            nprocs=2,
            join=True,
        )


if __name__ == "__main__":
    main()
