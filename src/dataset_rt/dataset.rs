use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use arrow_array::Array;
use pyo3::exceptions::{PyIndexError, PyMemoryError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{
    PyBytes, PyBytesMethods, PyCapsule, PyDict, PyInt, PySequence, PySequenceMethods,
};

use crate::arrow_metadata::{import_selection, import_table, ArrowMetadata};
use crate::channel::{bounded, Sender};
use crate::dataset_runtime::PyDatasetRuntime;
use crate::runtime::{
    load_sample_by_identity, resolve_sample_identity, EpochPlan, RuntimeIterator,
};
use crate::samples_metadata::{
    build_samples_metadata, extract_metadata_arrow, extract_metadata_ipc, write_metadata_ipc,
    write_samples_metadata_file, ActiveMetadataTable, WeightState,
};
use crate::sampling::EpochSampler;
use crate::sampling_snapshot::SamplingSnapshot;
use crate::storage::{load_cache, LoadedCache};
use crate::types::{
    CacheError, CacheResult, EpochLen, MetadataField, MetadataValue, NumWorkers, PrefetchSize,
};
use crate::worker_pool::WorkerPool;

#[pyclass(name = "CachedDataset")]
pub struct PyCachedDataset {
    inner: Arc<DatasetState>,
}

struct DatasetState {
    pool: Arc<WorkerPool>,
    caches: Arc<Vec<LoadedCache>>,
    cache_lookup: Arc<HashMap<u64, usize>>,
    cache_offsets: Arc<Vec<usize>>,
    total_samples: usize,
    schema: Vec<MetadataField>,
    seed: u64,
    prefetch_size: PrefetchSize,
    num_workers: NumWorkers,
    shuffle: bool,
    mutable: Mutex<MutableDatasetState>,
}

struct MutableDatasetState {
    metadata_revision: u64,
    active: ActiveMetadata,
    original_metadata: Option<ArrowMetadata>,
    epoch_len: EpochLen,
    sequential_offset: usize,
    shuffled_draw_offset: u64,
}

enum ActiveMetadata {
    Full,
    Table(ActiveMetadataTable),
    Snapshot {
        sampling: Arc<SamplingSnapshot>,
        metadata: ArrowMetadata,
    },
}

#[pymethods]
impl PyCachedDataset {
    /// Persist resolved cache IDs without replacing active dataset state or sample files.
    fn update_manifests(&self, py: Python<'_>, version: u32) -> PyResult<ManifestUpdateTuple> {
        let mut signal_error = None;
        let outcome = crate::storage::migration::update_manifests(
            self.inner.caches.as_ref(),
            version,
            || {
                py.check_signals().map_err(|error| {
                    signal_error = Some(error);
                    CacheError::WorkerFailed
                })
            },
        );
        if let Some(error) = signal_error {
            return Err(error);
        }
        Ok(match outcome {
            Ok(entries) => (true, migration_entries(entries), None, String::new()),
            Err(error) => (
                false,
                migration_entries(error.entries),
                error.path.map(|path| path.to_string_lossy().into_owned()),
                error.message,
            ),
        })
    }

    #[new]
    fn new(
        runtime: &PyDatasetRuntime,
        paths: Vec<String>,
        seed: u64,
        prefetch_size: usize,
        shuffle: bool,
        validate_cache: bool,
    ) -> PyResult<Self> {
        DatasetState::load(
            runtime.pool(),
            runtime.num_workers(),
            paths,
            seed,
            prefetch_size,
            shuffle,
            validate_cache,
        )
        .map(|state| Self {
            inner: Arc::new(state),
        })
        .map_err(CacheError::into_py_err)
    }

    fn __len__(&self) -> PyResult<usize> {
        self.inner.epoch_len().map_err(CacheError::into_py_err)
    }

    fn __iter__(&self) -> PyResult<PyDatasetIterator> {
        let iterator = self
            .inner
            .start_iterator()
            .map_err(CacheError::into_py_err)?;
        Ok(PyDatasetIterator {
            schema: self.inner.schema.clone(),
            runtime: Mutex::new(iterator),
        })
    }

    /// Read a physical sample independently of active rows and iterator cursors.
    fn get_item<'py>(
        &self,
        py: Python<'py>,
        cache_id: u64,
        sample_id: u64,
    ) -> PyResult<PySampleTuple<'py>> {
        let sample = self
            .inner
            .get_item(cache_id, sample_id)
            .map_err(|error| match error {
                CacheError::InvalidInput(message) => PyIndexError::new_err(message),
                error => error.into_py_err(),
            })?;
        sample_to_python(py, &self.inner.schema, &sample)
    }

    /// Validate the complete group before submitting bounded ordered reads.
    #[pyo3(signature = (refs, /))]
    fn get_items<'py>(
        &self,
        py: Python<'py>,
        refs: &Bound<'py, PySequence>,
    ) -> PyResult<Vec<PySampleTuple<'py>>> {
        let count = refs.len()?;
        if count == 0 {
            return Ok(Vec::new());
        }
        let mut indices = Vec::new();
        indices.try_reserve_exact(count).map_err(|error| {
            PyMemoryError::new_err(format!(
                "cannot allocate {count} sample references: {error}"
            ))
        })?;
        for position in 0..count {
            let reference = refs.get_item(position)?;
            let (cache_id, sample_id) = reference
                .extract::<(Bound<'_, PyAny>, Bound<'_, PyAny>)>()
                .map_err(|_| {
                    PyTypeError::new_err(format!("refs[{position}] must be a pair of IDs"))
                })?;
            let cache_id = extract_sample_ref_id(&cache_id, position, "cache_id")?;
            let sample_id = extract_sample_ref_id(&sample_id, position, "sample_id")?;
            let index =
                self.inner
                    .physical_index(cache_id, sample_id)
                    .map_err(|error| match error {
                        CacheError::InvalidInput(message) => {
                            PyIndexError::new_err(format!("refs[{position}]: {message}"))
                        }
                        error => error.into_py_err(),
                    })?;
            indices.push(index);
        }
        let mut samples = Vec::new();
        samples.try_reserve_exact(count).map_err(|error| {
            PyMemoryError::new_err(format!("cannot allocate {count} sample results: {error}"))
        })?;
        let mut reader = py
            .detach(|| self.inner.start_plan(EpochPlan::Explicit(indices)))
            .map_err(CacheError::into_py_err)?;
        while let Some(sample) = py.detach(|| reader.next()) {
            py.check_signals()?;
            let sample = sample.map_err(CacheError::into_py_err)?;
            samples.push(sample_to_python(py, &self.inner.schema, &sample)?);
        }
        Ok(samples)
    }

    /// Return Arrow IPC metadata for the current active sample table.
    fn metadata_ipc<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let ipc = self.inner.metadata_ipc().map_err(CacheError::into_py_err)?;
        Ok(PyBytes::new(py, &ipc))
    }

    /// Export the immutable current table through Arrow ownership rather than IPC copies.
    fn metadata_arrow<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyCapsule>> {
        self.inner
            .metadata_arrow()
            .map_err(CacheError::into_py_err)?
            .export(py)
    }

    /// Write an explicit immutable construction artifact without building whole-table IPC bytes.
    fn export_metadata_arrow(&self, path: &str) -> PyResult<usize> {
        self.inner
            .export_metadata_arrow(std::path::Path::new(path))
            .map_err(CacheError::into_py_err)
    }

    /// Identify the accepted metadata state so multi-artifact exports cannot mix updates.
    fn metadata_revision(&self) -> PyResult<u64> {
        let guard = self
            .inner
            .mutable
            .lock()
            .map_err(|_| CacheError::WorkerFailed.into_py_err())?;
        Ok(guard.metadata_revision)
    }

    /// Build one parent-owned population artifact; workers never reconstruct its dense arrays.
    #[pyo3(signature = (path, offset, length, order=None, revision=None))]
    fn export_sampling_snapshot(
        &self,
        py: Python<'_>,
        path: &str,
        offset: usize,
        length: usize,
        order: Option<&Bound<'_, PyCapsule>>,
        revision: Option<u64>,
    ) -> PyResult<()> {
        let order = order.map(import_selection).transpose()?;
        let guard = self
            .inner
            .mutable
            .lock()
            .map_err(|_| CacheError::WorkerFailed.into_py_err())?;
        if revision.is_some_and(|revision| revision != guard.metadata_revision) {
            return Err(CacheError::InvalidInput("dataset metadata changed during loader construction; finish metadata updates before constructing a loader".to_string()).into_py_err());
        }
        let count = active_len(&guard.active, self.inner.total_samples);
        if length == 0
            || order
                .as_ref()
                .is_some_and(|order| order.len() != count || order.null_count() != 0)
        {
            return Err(CacheError::InvalidInput(
                "sampling population/order length mismatch".to_string(),
            )
            .into_py_err());
        }
        let implicit = matches!(guard.active, ActiveMetadata::Full)
            && offset == 0
            && length == count
            && order.is_none()
            && count as u64 <= 1_u64 << 53;
        let mut signal_error = None;
        let outcome = SamplingSnapshot::write(
            std::path::Path::new(path),
            length,
            count,
            implicit,
            |position| {
                if position % crate::samples_metadata::METADATA_BATCH_ROWS == 0 {
                    py.check_signals().map_err(|error| {
                        signal_error = Some(error);
                        CacheError::WorkerFailed
                    })?;
                }
                let index = advance_cyclic_offset(offset % count, position, count)?;
                let source = match &order {
                    Some(order) => usize::try_from(order.value(index)).map_err(|_| {
                        CacheError::InvalidInput("partition row exceeds usize".to_string())
                    })?,
                    None => index,
                };
                match &guard.active {
                    ActiveMetadata::Full if source < count => Ok((source, source, 1.0)),
                    ActiveMetadata::Table(active) => {
                        let physical =
                            active
                                .physical_indices
                                .get(source)
                                .copied()
                                .ok_or_else(|| {
                                    CacheError::InvalidInput(
                                        "partition row is out of range".to_string(),
                                    )
                                })?;
                        let weight = active
                            .weights
                            .get(source)
                            .copied()
                            .ok_or(CacheError::WorkerFailed)?;
                        Ok((source, physical, weight))
                    }
                    ActiveMetadata::Snapshot { sampling, .. } => {
                        let physical = sampling.physical(source).ok_or_else(|| {
                            CacheError::InvalidInput("partition row is out of range".to_string())
                        })?;
                        Ok((source, physical, sampling.weight(source)?))
                    }
                    ActiveMetadata::Full => Err(CacheError::InvalidInput(
                        "partition row is out of range".to_string(),
                    )),
                }
            },
        );
        if let Some(error) = signal_error {
            return Err(error);
        }
        outcome.map_err(CacheError::into_py_err)
    }

    /// Open parent-validated immutable sampling columns without scanning or copying their rows.
    fn open_sampling_snapshot<'py>(
        &self,
        py: Python<'py>,
        path: &str,
        metadata: &Bound<'_, PyCapsule>,
    ) -> PyResult<Option<Bound<'py, PyCapsule>>> {
        let sampling = Arc::new(
            SamplingSnapshot::open(std::path::Path::new(path)).map_err(CacheError::into_py_err)?,
        );
        let mut metadata = import_table(metadata)?;
        if metadata.len() != sampling.source_len() {
            return Err(CacheError::InvalidInput(format!(
                "sampling snapshot metadata row count mismatch: expected {}, actual {}",
                sampling.source_len(),
                metadata.len()
            ))
            .into_py_err());
        }
        let selection_export =
            if let Some(selection) = sampling.selection().map_err(CacheError::into_py_err)? {
                let batch = arrow_array::RecordBatch::try_from_iter([(
                    "row_index",
                    Arc::new(selection.clone()) as arrow_array::ArrayRef,
                )])
                .map_err(|error| CacheError::from(error).into_py_err())?;
                let exported = ArrowMetadata::new(batch.schema(), vec![batch])
                    .map_err(CacheError::into_py_err)?
                    .export(py)?;
                metadata = metadata.select_snapshot(selection);
                Some(exported)
            } else {
                None
            };
        if selection_export.is_none() && metadata.len() != sampling.len() {
            return Err(CacheError::InvalidInput(
                "sampling snapshot metadata row count mismatch".to_string(),
            )
            .into_py_err());
        }
        let mut guard = self
            .inner
            .mutable
            .lock()
            .map_err(|_| CacheError::WorkerFailed.into_py_err())?;
        let next_revision =
            next_metadata_revision(guard.metadata_revision).map_err(CacheError::into_py_err)?;
        guard.epoch_len = EpochLen::new(sampling.len()).map_err(CacheError::into_py_err)?;
        guard.metadata_revision = next_revision;
        guard.active = ActiveMetadata::Snapshot { sampling, metadata };
        guard.original_metadata = None;
        guard.sequential_offset = 0;
        guard.shuffled_draw_offset = 0;
        Ok(selection_export)
    }

    /// Validate a shared Arrow snapshot and optional row view before atomically replacing state.
    #[pyo3(signature = (metadata, selection=None))]
    fn update_metadata_arrow(
        &self,
        metadata: &Bound<'_, PyCapsule>,
        selection: Option<&Bound<'_, PyCapsule>>,
    ) -> PyResult<()> {
        let mut table = import_table(metadata)?;
        if let Some(selection) = selection {
            table = table
                .select(import_selection(selection)?)
                .map_err(CacheError::into_py_err)?;
        }
        let active = extract_metadata_arrow(
            table,
            self.inner.caches.as_ref(),
            self.inner.cache_offsets.as_ref(),
            self.inner.cache_lookup.as_ref(),
            &self.inner.schema,
        )
        .map_err(CacheError::into_py_err)?;
        let mut guard = self
            .inner
            .mutable
            .lock()
            .map_err(|_| CacheError::WorkerFailed.into_py_err())?;
        guard
            .replace_active(active)
            .map_err(CacheError::into_py_err)
    }

    /// Return Arrow IPC metadata using the compatibility native method name.
    fn samples_metadata_ipc<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        self.metadata_ipc(py)
    }

    /// Replace the active metadata table after Rust validates identities and weights.
    fn update_metadata_ipc(&self, ipc: &Bound<'_, PyBytes>) -> PyResult<()> {
        let active = self
            .inner
            .extract_metadata_ipc(ipc.as_bytes())
            .map_err(CacheError::into_py_err)?;
        let mut guard = self
            .inner
            .mutable
            .lock()
            .map_err(|_| CacheError::WorkerFailed.into_py_err())?;
        guard
            .replace_active(active)
            .map_err(CacheError::into_py_err)?;
        Ok(())
    }

    /// Replace metadata using the compatibility native method name.
    fn set_samples_metadata_ipc(&self, ipc: &Bound<'_, PyBytes>) -> PyResult<()> {
        self.update_metadata_ipc(ipc)
    }

    /// Set the finite number of samples emitted by future iterators.
    fn set_epoch_len(&self, epoch_len: usize) -> PyResult<()> {
        self.inner
            .set_epoch_len(epoch_len)
            .map_err(CacheError::into_py_err)
    }
}

impl DatasetState {
    /// Stream original cache batches or the accepted active view into an exclusively owned file.
    fn export_metadata_arrow(&self, path: &std::path::Path) -> CacheResult<usize> {
        let guard = self.mutable.lock().map_err(|_| CacheError::WorkerFailed)?;
        match &guard.active {
            ActiveMetadata::Full => {
                write_samples_metadata_file(
                    path,
                    self.caches.as_ref(),
                    self.cache_offsets.as_ref(),
                    &self.schema,
                )?;
                Ok(self.total_samples)
            }
            ActiveMetadata::Snapshot { metadata, .. } => {
                metadata.write_file(path)?;
                Ok(metadata.len())
            }
            ActiveMetadata::Table(active) => {
                active.metadata.write_file(path)?;
                Ok(active.metadata.len())
            }
        }
    }

    /// Schedule one bounded read on the runtime pool without changing mutable dataset state.
    fn get_item(&self, cache_id: u64, sample_id: u64) -> CacheResult<crate::types::LoadedSample> {
        let caches = Arc::clone(&self.caches);
        let cache_lookup = Arc::clone(&self.cache_lookup);
        let (sender, receiver) = bounded(1)?;
        self.pool.submit(sender, move || {
            load_sample_by_identity(caches.as_ref(), cache_lookup.as_ref(), cache_id, sample_id)
        })?;
        receiver.recv().map_err(|_| CacheError::WorkerFailed)?
    }

    fn load(
        pool: Arc<WorkerPool>,
        num_workers: NumWorkers,
        paths: Vec<String>,
        seed: u64,
        prefetch_size: usize,
        shuffle: bool,
        validate_cache: bool,
    ) -> CacheResult<Self> {
        if paths.is_empty() {
            return Err(CacheError::InvalidInput(
                "CachedDataset requires at least one cache path".to_string(),
            ));
        }

        let prefetch_size = PrefetchSize::new(prefetch_size)?;
        let caches = load_caches(&pool, paths, validate_cache, num_workers)?;
        let cache_lookup = cache_lookup(&caches)?;
        let schema = common_schema(&caches)?;
        let (cache_offsets, total_samples) = collect_cache_offsets(&caches)?;
        if total_samples == 0 {
            return Err(CacheError::InvalidCache(
                "dataset contains no physical samples".to_string(),
            ));
        }

        Ok(Self {
            pool,
            caches: Arc::new(caches),
            cache_lookup: Arc::new(cache_lookup),
            cache_offsets: Arc::new(cache_offsets),
            total_samples,
            schema,
            seed,
            prefetch_size,
            num_workers,
            shuffle,
            mutable: Mutex::new(MutableDatasetState {
                metadata_revision: 0,
                active: ActiveMetadata::Full,
                original_metadata: None,
                epoch_len: EpochLen::new(total_samples)?,
                sequential_offset: 0,
                shuffled_draw_offset: 0,
            }),
        })
    }

    fn start_iterator(&self) -> CacheResult<RuntimeIterator> {
        let plan = self.epoch_plan()?;
        self.start_plan(plan)
    }

    /// Start an already validated plan using the dataset's shared worker pool.
    fn start_plan(&self, plan: EpochPlan) -> CacheResult<RuntimeIterator> {
        RuntimeIterator::start(
            Arc::clone(&self.pool),
            Arc::clone(&self.caches),
            Arc::clone(&self.cache_offsets),
            plan,
            self.prefetch_size,
            self.num_workers,
        )
    }

    /// Resolve public IDs to the compact index used by the ordered worker scheduler.
    fn physical_index(&self, cache_id: u64, sample_id: u64) -> CacheResult<usize> {
        let (cache, sample) =
            resolve_sample_identity(&self.caches, &self.cache_lookup, cache_id, sample_id)?;
        self.cache_offsets
            .get(cache)
            .and_then(|start| start.checked_add(sample))
            .ok_or_else(|| {
                CacheError::InvalidCache(format!("missing offset for cache_id {cache_id}"))
            })
    }

    /// Snapshot the active table and construct the epoch plan used by one iterator.
    fn epoch_plan(&self) -> CacheResult<EpochPlan> {
        let mut guard = self.mutable.lock().map_err(|_| CacheError::WorkerFailed)?;
        let epoch_len = guard.epoch_len.as_usize();
        if let ActiveMetadata::Snapshot { sampling, .. } = &guard.active {
            let sampling = Arc::clone(sampling);
            let start = guard.sequential_offset;
            let sampler = if self.shuffle {
                let offset = guard.shuffled_draw_offset;
                guard.shuffled_draw_offset = advance_draw_offset(offset, epoch_len)?;
                Some(Box::new(EpochSampler::mapped(
                    Arc::clone(&sampling),
                    self.seed,
                    offset,
                    epoch_len,
                )))
            } else {
                guard.sequential_offset = advance_cyclic_offset(start, epoch_len, sampling.len())?;
                None
            };
            return Ok(EpochPlan::Mapped {
                snapshot: sampling,
                sampler,
                len: epoch_len,
                start,
            });
        }
        if !self.shuffle {
            let population_len = active_len(&guard.active, self.total_samples);
            let start = guard.sequential_offset;
            guard.sequential_offset = advance_cyclic_offset(start, epoch_len, population_len)?;
            return Ok(EpochPlan::Sequential {
                len: epoch_len,
                start,
                population_len,
                physical_indices: active_physical_indices(&guard.active),
            });
        }

        let start_draw = guard.shuffled_draw_offset;
        let next_draw = advance_draw_offset(start_draw, epoch_len)?;
        let plan = match &guard.active {
            ActiveMetadata::Snapshot { .. } => Err(CacheError::WorkerFailed),
            ActiveMetadata::Full => Ok::<EpochPlan, CacheError>(EpochPlan::Shuffled {
                sampler: Box::new(EpochSampler::uniform(
                    self.total_samples,
                    self.seed,
                    start_draw,
                    epoch_len,
                )?),
                physical_indices: None,
            }),
            ActiveMetadata::Table(active) => Ok(EpochPlan::Shuffled {
                sampler: Box::new(EpochSampler::weighted(
                    &active.weights,
                    self.seed,
                    start_draw,
                    epoch_len,
                )?),
                physical_indices: Some(Arc::clone(&active.physical_indices)),
            }),
        }?;
        guard.shuffled_draw_offset = next_draw;
        Ok(plan)
    }

    /// Return the finite number of samples emitted by future dataset iterators.
    fn epoch_len(&self) -> CacheResult<usize> {
        let guard = self.mutable.lock().map_err(|_| CacheError::WorkerFailed)?;
        Ok(guard.epoch_len.as_usize())
    }

    /// Set the future iterator length without changing the active sampling population.
    fn set_epoch_len(&self, epoch_len: usize) -> CacheResult<()> {
        let epoch_len = EpochLen::new(epoch_len)?;
        let mut guard = self.mutable.lock().map_err(|_| CacheError::WorkerFailed)?;
        guard.epoch_len = epoch_len;
        Ok(())
    }

    /// Serialize legacy IPC only on explicit request, mapping original metadata lazily if needed.
    fn metadata_ipc(&self) -> CacheResult<Vec<u8>> {
        write_metadata_ipc(&self.metadata_arrow()?)
    }

    /// Load original metadata lazily once; snapshots share buffers across native and Python views.
    fn metadata_arrow(&self) -> CacheResult<ArrowMetadata> {
        let mut guard = self.mutable.lock().map_err(|_| CacheError::WorkerFailed)?;
        match &guard.active {
            ActiveMetadata::Table(active) => Ok(active.metadata.clone()),
            ActiveMetadata::Snapshot { metadata, .. } => Ok(metadata.clone()),
            ActiveMetadata::Full => {
                if guard.original_metadata.is_none() {
                    guard.original_metadata = Some(build_samples_metadata(
                        self.caches.as_ref(),
                        self.cache_offsets.as_ref(),
                        &self.schema,
                        &WeightState::Uniform,
                    )?);
                }
                guard
                    .original_metadata
                    .clone()
                    .ok_or(CacheError::WorkerFailed)
            }
        }
    }

    /// Parse an active metadata table and validate every included sample identity.
    fn extract_metadata_ipc(&self, ipc: &[u8]) -> CacheResult<ActiveMetadataTable> {
        extract_metadata_ipc(
            ipc,
            self.caches.as_ref(),
            self.cache_offsets.as_ref(),
            self.cache_lookup.as_ref(),
            &self.schema,
        )
    }
}

impl MutableDatasetState {
    /// Replace the population and epoch length together after validating the row count.
    fn replace_active(&mut self, active: ActiveMetadataTable) -> CacheResult<()> {
        let epoch_len = EpochLen::new(active.physical_indices.len())?;
        let revision = next_metadata_revision(self.metadata_revision)?;
        self.metadata_revision = revision;
        self.active = ActiveMetadata::Table(active);
        self.original_metadata = None;
        self.epoch_len = epoch_len;
        self.sequential_offset = 0;
        self.shuffled_draw_offset = 0;
        Ok(())
    }
}

/// Never reuse a metadata revision after a successful authoritative state replacement.
fn next_metadata_revision(revision: u64) -> CacheResult<u64> {
    revision
        .checked_add(1)
        .ok_or_else(|| CacheError::InvalidInput("metadata revision overflow".to_string()))
}

fn active_len(active: &ActiveMetadata, total_samples: usize) -> usize {
    match active {
        ActiveMetadata::Full => total_samples,
        ActiveMetadata::Table(active) => active.physical_indices.len(),
        ActiveMetadata::Snapshot { sampling, .. } => sampling.len(),
    }
}

fn active_physical_indices(active: &ActiveMetadata) -> Option<Arc<Vec<usize>>> {
    match active {
        ActiveMetadata::Full | ActiveMetadata::Snapshot { .. } => None,
        ActiveMetadata::Table(active) => Some(Arc::clone(&active.physical_indices)),
    }
}

fn advance_cyclic_offset(start: usize, step: usize, population_len: usize) -> CacheResult<usize> {
    if population_len == 0 {
        return Err(CacheError::InvalidInput(
            "cannot iterate an empty active population".to_string(),
        ));
    }
    let step = step % population_len;
    let distance_to_wrap = population_len.checked_sub(step).ok_or_else(|| {
        CacheError::InvalidInput("active population length overflowed usize".to_string())
    })?;
    if start >= distance_to_wrap {
        Ok(start - distance_to_wrap)
    } else {
        Ok(start + step)
    }
}

fn advance_draw_offset(start: u64, step: usize) -> CacheResult<u64> {
    let step = u64::try_from(step)
        .map_err(|_| CacheError::InvalidInput("epoch_len does not fit in u64".to_string()))?;
    start
        .checked_add(step)
        .ok_or_else(|| CacheError::InvalidInput("shuffled draw offset overflowed u64".to_string()))
}

/// Build prefix offsets that map each cache to its first physical sample index.
fn cache_offsets(caches: &[LoadedCache]) -> CacheResult<Vec<usize>> {
    let mut offsets = Vec::with_capacity(caches.len());
    let mut next_offset = 0_usize;
    for cache in caches {
        offsets.push(next_offset);
        next_offset = next_offset
            .checked_add(cache.sample_count())
            .ok_or_else(|| {
                CacheError::InvalidInput("total sample count overflowed usize".to_string())
            })?;
    }
    Ok(offsets)
}

type PySampleTuple<'py> = (Bound<'py, PyBytes>, Bound<'py, PyDict>, u64, u64);
type ManifestUpdateTuple = (bool, Vec<(String, u64, String)>, Option<String>, String);

/// Require plain unsigned Python integers and report the offending group position.
fn extract_sample_ref_id(value: &Bound<'_, PyAny>, position: usize, field: &str) -> PyResult<u64> {
    if !value.is_exact_instance_of::<PyInt>() {
        return Err(PyTypeError::new_err(format!(
            "refs[{position}].{field} must be an integer"
        )));
    }
    value.extract::<u64>().map_err(|_| {
        PyIndexError::new_err(format!("refs[{position}].{field} {value} is out of range"))
    })
}

/// Keep the Python boundary column-free: one bounded outcome record per cache directory.
fn migration_entries(
    entries: Vec<crate::storage::migration::UpdateEntry>,
) -> Vec<(String, u64, String)> {
    entries
        .into_iter()
        .map(|entry| {
            (
                entry.path.to_string_lossy().into_owned(),
                entry.cache_id,
                entry.status.to_string(),
            )
        })
        .collect()
}

#[pyclass]
pub struct PyDatasetIterator {
    schema: Vec<MetadataField>,
    runtime: Mutex<RuntimeIterator>,
}

#[pymethods]
impl PyDatasetIterator {
    fn __iter__(self_: PyRef<'_, Self>) -> PyRef<'_, Self> {
        self_
    }

    fn __next__<'py>(&self, py: Python<'py>) -> PyResult<Option<PySampleTuple<'py>>> {
        let mut guard = self
            .runtime
            .lock()
            .map_err(|_| CacheError::WorkerFailed.into_py_err())?;
        match guard.next() {
            Some(Ok(sample)) => sample_to_python(py, &self.schema, &sample).map(Some),
            Some(Err(error)) => Err(error.into_py_err()),
            None => Ok(None),
        }
    }
}

struct CacheLoadResult {
    position: usize,
    cache: LoadedCache,
}

/// Load cache directories with bounded concurrency while preserving constructor path order.
fn load_caches(
    pool: &WorkerPool,
    paths: Vec<String>,
    validate_cache: bool,
    num_workers: NumWorkers,
) -> CacheResult<Vec<LoadedCache>> {
    let total = paths.len();
    let parallelism = num_workers.as_usize().min(total);
    let (result_sender, result_receiver) = bounded(parallelism)?;
    let mut paths = paths.into_iter().enumerate();
    let mut scheduled = 0_usize;

    while scheduled < parallelism {
        submit_next_cache_load(pool, &mut paths, &result_sender, validate_cache)?;
        scheduled += 1;
    }

    let mut results = Vec::with_capacity(total);
    while results.len() < total {
        results.push(result_receiver.recv().map_err(|_| {
            CacheError::WorkerFailed.context("cache-loading result channel disconnected")
        })??);
        if scheduled < total {
            submit_next_cache_load(pool, &mut paths, &result_sender, validate_cache)?;
            scheduled += 1;
        }
    }

    order_loaded_caches(results)
}

/// Submit one cache load while retaining its constructor identity position.
fn submit_next_cache_load(
    pool: &WorkerPool,
    paths: &mut impl Iterator<Item = (usize, String)>,
    result_sender: &Sender<CacheResult<CacheLoadResult>>,
    validate_cache: bool,
) -> CacheResult<()> {
    let Some((position, path)) = paths.next() else {
        return Err(CacheError::WorkerFailed);
    };
    let path = PathBuf::from(path);
    let result_sender = result_sender.clone();
    pool.submit(result_sender, move || {
        let cache = load_cache(&path, validate_cache, position)?;
        Ok(CacheLoadResult { position, cache })
    })
}

/// Restore physical traversal order and legacy IDs after parallel loading.
fn order_loaded_caches(results: Vec<CacheLoadResult>) -> CacheResult<Vec<LoadedCache>> {
    let mut ordered = results
        .into_iter()
        .map(|result| (result.position, result.cache))
        .collect::<Vec<_>>();
    ordered.sort_by_key(|(position, _)| *position);

    Ok(ordered.into_iter().map(|(_, cache)| cache).collect())
}

/// Reject ambiguous identities once, before accepting any sample or metadata lookup.
fn cache_lookup(caches: &[LoadedCache]) -> CacheResult<HashMap<u64, usize>> {
    let mut lookup = HashMap::with_capacity(caches.len());
    for (position, cache) in caches.iter().enumerate() {
        let id = cache.cache_id.as_u64();
        if let Some(previous) = lookup.insert(id, position) {
            let previous = caches.get(previous).ok_or_else(|| {
                CacheError::WorkerFailed.context("resolve conflicting cache identity")
            })?;
            return Err(CacheError::InvalidCache(format!("duplicate cache_id {id}: '{}' conflicts with '{}'. Supply each cache identity only once", previous.path.display(), cache.path.display())));
        }
    }
    Ok(lookup)
}

fn common_schema(caches: &[LoadedCache]) -> CacheResult<Vec<MetadataField>> {
    let first = caches
        .first()
        .ok_or_else(|| CacheError::InvalidInput("no caches provided".to_string()))?;
    for cache in caches.iter().skip(1) {
        if cache.manifest.fields().metadata_schema.len()
            != first.manifest.fields().metadata_schema.len()
        {
            return Err(CacheError::InvalidCache(format!(
                "all caches must share the same metadata schema: '{}' has {} columns; '{}' has {} columns",
                first.path.display(), first.manifest.fields().metadata_schema.len(),
                cache.path.display(), cache.manifest.fields().metadata_schema.len()
            )));
        }
        for (left, right) in cache
            .manifest
            .fields()
            .metadata_schema
            .iter()
            .zip(first.manifest.fields().metadata_schema.iter())
        {
            if left.name != right.name || left.kind != right.kind {
                return Err(CacheError::InvalidCache(format!(
                    "all caches must share the same metadata schema: '{}' expects column '{}' of type {:?}; '{}' has column '{}' of type {:?}",
                    first.path.display(), right.name, right.kind,
                    cache.path.display(), left.name, left.kind
                )));
            }
        }
    }
    Ok(first.manifest.fields().metadata_schema.clone())
}

/// Build compact dataset identity state from loaded cache sample counts.
fn collect_cache_offsets(caches: &[LoadedCache]) -> CacheResult<(Vec<usize>, usize)> {
    let offsets = cache_offsets(caches)?;
    let total = caches.iter().try_fold(0_usize, |total, cache| {
        total.checked_add(cache.sample_count()).ok_or_else(|| {
            CacheError::InvalidInput("total sample count overflowed usize".to_string())
        })
    })?;
    Ok((offsets, total))
}

fn sample_to_python<'py>(
    py: Python<'py>,
    schema: &[MetadataField],
    sample: &crate::types::LoadedSample,
) -> PyResult<PySampleTuple<'py>> {
    let metadata = metadata_to_dict(py, schema, &sample.metadata)?;
    Ok((
        PyBytes::new(py, &sample.data),
        metadata,
        sample.cache_id.as_u64(),
        sample.sample_id.as_u64(),
    ))
}

fn metadata_to_dict<'py>(
    py: Python<'py>,
    schema: &[MetadataField],
    metadata: &[MetadataValue],
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    for (field, value) in schema.iter().zip(metadata.iter()) {
        match value {
            MetadataValue::Bool(value) => dict.set_item(&field.name, *value)?,
            MetadataValue::Int(value) => dict.set_item(&field.name, *value)?,
            MetadataValue::Float(value) => dict.set_item(&field.name, *value)?,
            MetadataValue::String(value) => dict.set_item(&field.name, value)?,
        }
    }
    Ok(dict)
}
