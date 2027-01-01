use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::channel::{bounded, Receiver, Sender};

use crate::sampling::EpochSampler;
use crate::sampling_snapshot::SamplingSnapshot;
use crate::storage::{LoadedCache, ShardReaderCache};
use crate::types::{CacheError, CacheResult, LoadedSample, NumWorkers, PrefetchSize, SampleId};
use crate::worker_pool::WorkerPool;

thread_local! {
    static SHARD_READERS: RefCell<ShardReaderCache> = RefCell::new(ShardReaderCache::new());
}

struct LoadedResult {
    sequence: usize,
    result: LoadedSample,
}

pub enum EpochPlan {
    Explicit(Vec<usize>),
    Mapped {
        snapshot: Arc<SamplingSnapshot>,
        sampler: Option<Box<EpochSampler>>,
        len: usize,
        start: usize,
    },
    Sequential {
        len: usize,
        start: usize,
        population_len: usize,
        physical_indices: Option<Arc<Vec<usize>>>,
    },
    Shuffled {
        sampler: Box<EpochSampler>,
        physical_indices: Option<Arc<Vec<usize>>>,
    },
}

impl EpochPlan {
    /// Return the number of samples the plan will emit without materializing physical order.
    fn len(&self) -> usize {
        match self {
            Self::Explicit(indices) => indices.len(),
            Self::Mapped { len, .. } | Self::Sequential { len, .. } => *len,
            Self::Shuffled { sampler, .. } => sampler.len(),
        }
    }

    /// Return the next physical sample without materializing an epoch-wide task list.
    fn next_physical_index(&mut self, sequence: usize) -> CacheResult<Option<usize>> {
        match self {
            Self::Explicit(indices) => Ok(indices.get(sequence).copied()),
            Self::Mapped {
                snapshot,
                sampler,
                len,
                start,
            } => {
                if sequence >= *len {
                    return Ok(None);
                }
                let position = match sampler {
                    Some(sampler) => sampler.next().transpose()?,
                    None => wrapping_add_mod(*start, sequence, snapshot.len()),
                };
                Ok(position.and_then(|position| snapshot.physical(position)))
            }
            Self::Sequential {
                len,
                start,
                population_len,
                physical_indices,
            } => {
                if sequence >= *len {
                    return Ok(None);
                }
                let position = wrapping_add_mod(*start, sequence, *population_len);
                Ok(position.and_then(|index| match physical_indices {
                    Some(indices) => indices.get(index).copied(),
                    None => Some(index),
                }))
            }
            Self::Shuffled {
                sampler,
                physical_indices,
            } => {
                let position = sampler.next().transpose()?;
                Ok(position.and_then(|index| match physical_indices {
                    Some(indices) => indices.get(index).copied(),
                    None => Some(index),
                }))
            }
        }
    }
}

fn wrapping_add_mod(start: usize, offset: usize, modulo: usize) -> Option<usize> {
    if modulo == 0 {
        return None;
    }
    let offset = offset % modulo;
    let distance_to_wrap = modulo.checked_sub(offset)?;
    if start >= distance_to_wrap {
        Some(start - distance_to_wrap)
    } else {
        Some(start + offset)
    }
}

#[cfg(test)]
#[path = "runtime/tests.rs"]
mod tests;

pub struct RuntimeIterator {
    pool: Arc<WorkerPool>,
    caches: Arc<Vec<LoadedCache>>,
    cache_offsets: Arc<Vec<usize>>,
    plan: EpochPlan,
    output_sender: Sender<CacheResult<LoadedResult>>,
    output: Receiver<CacheResult<LoadedResult>>,
    cancelled: Arc<AtomicBool>,
    pending: BTreeMap<usize, LoadedSample>,
    parallelism: usize,
    scheduled: usize,
    emitted: usize,
    total: usize,
}

impl RuntimeIterator {
    pub fn start(
        pool: Arc<WorkerPool>,
        caches: Arc<Vec<LoadedCache>>,
        cache_offsets: Arc<Vec<usize>>,
        plan: EpochPlan,
        prefetch_size: PrefetchSize,
        num_workers: NumWorkers,
    ) -> CacheResult<Self> {
        let total = plan.len();
        let parallelism = num_workers
            .as_usize()
            .min(prefetch_size.as_usize())
            .min(total);
        let (output_sender, output) = bounded(parallelism)?;
        let mut iterator = Self {
            pool,
            caches,
            cache_offsets,
            output_sender,
            output,
            plan,
            cancelled: Arc::new(AtomicBool::new(false)),
            pending: BTreeMap::new(),
            parallelism,
            scheduled: 0,
            emitted: 0,
            total,
        };
        iterator.schedule_available()?;
        Ok(iterator)
    }

    /// Count every scheduled, unconsumed sample against the bound, including reordered results.
    fn schedule_available(&mut self) -> CacheResult<()> {
        while self.scheduled - self.emitted < self.parallelism && self.scheduled < self.total {
            self.schedule_next()?;
        }
        Ok(())
    }

    /// Submit one finite read job while preserving its planned output sequence.
    fn schedule_next(&mut self) -> CacheResult<()> {
        let sequence = self.scheduled;
        let physical_index = self.plan.next_physical_index(sequence)?.ok_or_else(|| {
            CacheError::WorkerFailed.context(format!(
                "reader scheduling: missing planned sample at sequence {sequence}"
            ))
        })?;
        let caches = Arc::clone(&self.caches);
        let cache_offsets = Arc::clone(&self.cache_offsets);
        let output_sender = self.output_sender.clone();
        let cancelled = Arc::clone(&self.cancelled);

        self.pool.submit(output_sender, move || {
            if cancelled.load(Ordering::Acquire) {
                return Err(CacheError::WorkerFailed);
            }
            let result = SHARD_READERS
                .with(|readers| {
                    load_planned_sample(
                        caches.as_ref(),
                        cache_offsets.as_ref(),
                        physical_index,
                        &mut readers.borrow_mut(),
                    )
                })
                .map_err(|error| error.context(format!("reader worker sequence {sequence}")))?;
            if cancelled.load(Ordering::Acquire) {
                return Err(CacheError::WorkerFailed);
            }
            Ok(LoadedResult { sequence, result })
        })?;

        self.scheduled += 1;
        Ok(())
    }
}

impl Iterator for RuntimeIterator {
    type Item = CacheResult<LoadedSample>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.emitted >= self.total {
            return None;
        }
        if let Err(error) = self.schedule_available() {
            self.emitted = self.total;
            self.cancelled.store(true, Ordering::Release);
            return Some(Err(error));
        }

        loop {
            if let Some(result) = self.pending.remove(&self.emitted) {
                self.emitted += 1;
                return Some(Ok(result));
            }

            let loaded = match self.output.recv() {
                Ok(Ok(loaded)) => loaded,
                Ok(Err(error)) => {
                    self.emitted = self.total;
                    self.cancelled.store(true, Ordering::Release);
                    return Some(Err(error.context("receive reader worker result")));
                }
                Err(_) => {
                    self.emitted = self.total;
                    self.cancelled.store(true, Ordering::Release);
                    return Some(Err(CacheError::WorkerFailed.context(
                        "reader result channel disconnected before iteration completed",
                    )));
                }
            };
            // Read workers may finish out of order; Python observes the planned
            // sampler order, so completed future samples wait in a small buffer.
            if loaded.sequence == self.emitted {
                self.emitted += 1;
                return Some(Ok(loaded.result));
            }

            if self
                .pending
                .insert(loaded.sequence, loaded.result)
                .is_some()
            {
                self.emitted = self.total;
                self.cancelled.store(true, Ordering::Release);
                return Some(Err(CacheError::WorkerFailed.context(format!(
                    "reader received duplicate result sequence {}",
                    loaded.sequence
                ))));
            }
        }
    }
}

impl Drop for RuntimeIterator {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Release);
    }
}

fn load_planned_sample(
    caches: &[LoadedCache],
    cache_offsets: &[usize],
    physical_index: usize,
    shard_readers: &mut ShardReaderCache,
) -> CacheResult<LoadedSample> {
    let (cache_index, sample_index) =
        locate_physical_sample(caches, cache_offsets, physical_index)?;
    let cache = caches
        .get(cache_index)
        .ok_or_else(|| CacheError::InvalidCache("cache id is out of range".to_string()))?;
    load_resolved_sample(cache, sample_index, shard_readers)
}

/// Resolve a physical identity without consulting the active sampling state.
pub fn resolve_sample_identity(
    caches: &[LoadedCache],
    cache_lookup: &std::collections::HashMap<u64, usize>,
    cache_id: u64,
    sample_id: u64,
) -> CacheResult<(usize, usize)> {
    let cache_index = cache_lookup
        .get(&cache_id)
        .copied()
        .ok_or_else(|| CacheError::InvalidInput(format!("cache_id {cache_id} is out of range")))?;
    let sample_index = usize::try_from(sample_id)
        .map_err(|_| CacheError::InvalidInput(format!("sample_id {sample_id} is out of range")))?;
    let cache = caches
        .get(cache_index)
        .ok_or_else(|| CacheError::InvalidInput(format!("cache_id {cache_id} is out of range")))?;
    if sample_index >= cache.sample_count() {
        return Err(CacheError::InvalidInput(format!(
            "sample_id {sample_id} is out of range for cache_id {cache_id}"
        )));
    }
    Ok((cache_index, sample_index))
}

/// Read one resolved sample through the worker's bounded shard-reader cache.
fn load_resolved_sample(
    cache: &LoadedCache,
    sample_index: usize,
    shard_readers: &mut ShardReaderCache,
) -> CacheResult<LoadedSample> {
    let sample = cache.read_sample_with_cache(sample_index, shard_readers)?;
    Ok(LoadedSample {
        data: sample.data,
        metadata: sample.metadata,
        cache_id: cache.cache_id,
        sample_id: SampleId::from_position(sample_index)?,
    })
}

/// Read one physical identity without consulting or advancing the active sampling state.
pub fn load_sample_by_identity(
    caches: &[LoadedCache],
    cache_lookup: &std::collections::HashMap<u64, usize>,
    cache_id: u64,
    sample_id: u64,
) -> CacheResult<LoadedSample> {
    let (cache_index, sample_index) =
        resolve_sample_identity(caches, cache_lookup, cache_id, sample_id)?;
    let cache = caches.get(cache_index).ok_or_else(|| {
        CacheError::InvalidCache(format!("resolved cache_id {cache_id} is missing"))
    })?;
    SHARD_READERS
        .with(|readers| load_resolved_sample(cache, sample_index, &mut readers.borrow_mut()))
}

/// Resolve a compact physical index into cache-local identity for sample materialization.
fn locate_physical_sample(
    caches: &[LoadedCache],
    cache_offsets: &[usize],
    physical_index: usize,
) -> CacheResult<(usize, usize)> {
    let cache_index = cache_offsets
        .partition_point(|offset| *offset <= physical_index)
        .checked_sub(1)
        .ok_or_else(|| {
            CacheError::InvalidCache(format!("physical sample {physical_index} is out of range"))
        })?;
    let cache_offset = cache_offsets
        .get(cache_index)
        .copied()
        .ok_or_else(|| CacheError::InvalidCache("cache offset is out of range".to_string()))?;
    let sample_index = physical_index.checked_sub(cache_offset).ok_or_else(|| {
        CacheError::InvalidCache(format!("physical sample {physical_index} is out of range"))
    })?;
    let cache = caches
        .get(cache_index)
        .ok_or_else(|| CacheError::InvalidCache("cache id is out of range".to_string()))?;
    if sample_index >= cache.sample_count() {
        return Err(CacheError::InvalidCache(format!(
            "physical sample {physical_index} is out of range"
        )));
    }
    Ok((cache_index, sample_index))
}
