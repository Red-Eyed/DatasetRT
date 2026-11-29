use std::collections::HashMap;
use std::fs::OpenOptions;
use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, Float32Array, Float64Array, Int32Array, Int64Array, RecordBatch, UInt32Array,
    UInt64Array,
};
use arrow_ipc::reader::FileReader;
use arrow_ipc::writer::FileWriter;
use arrow_schema::{DataType, Field, Schema};

use crate::arrow_metadata::ArrowMetadata;
use crate::sampling::validate_weights;
use crate::storage::LoadedCache;
use crate::types::{native_result, CacheError, CacheResult, MetadataField, MetadataKind};

/// Bound identity construction and serialization work independently of cache row counts.
pub const METADATA_BATCH_ROWS: usize = 65_536;

/// Sampling weight storage that avoids materializing uniform all-one vectors.
pub enum WeightState {
    Uniform,
}

/// Active metadata table accepted by Rust after validating identity and weights.
pub struct ActiveMetadataTable {
    pub physical_indices: Arc<Vec<usize>>,
    pub weights: Vec<f64>,
    pub metadata: ArrowMetadata,
}

#[derive(Clone, Copy)]
struct WeightUpdate {
    cache_id: u64,
    sample_id: u64,
    weight: f64,
}

#[derive(Clone, Copy)]
enum WeightSlice {
    Uniform { len: usize },
}

/// Load the original columnar population once without a second serialized full-table buffer.
pub fn build_samples_metadata(
    caches: &[LoadedCache],
    cache_offsets: &[usize],
    schema: &[MetadataField],
    weights: &WeightState,
) -> CacheResult<ArrowMetadata> {
    let arrow_schema = samples_metadata_schema(schema);
    let batches = samples_metadata_batches(caches, cache_offsets, schema, &arrow_schema, weights)?;
    ArrowMetadata::new(arrow_schema, batches)
}

/// Validate only the selected sampling rows while retaining shared full-table metadata buffers.
pub fn extract_metadata_arrow(
    table: ArrowMetadata,
    caches: &[LoadedCache],
    cache_offsets: &[usize],
    cache_lookup: &HashMap<u64, usize>,
    schema: &[MetadataField],
) -> CacheResult<ActiveMetadataTable> {
    validate_active_metadata(table.len())?;
    let mut columns = Vec::with_capacity(table.batches.len());
    for batch in table.batches.iter() {
        validate_required_metadata_columns(batch, schema)?;
        columns.push((
            required_column(batch, "cache_id")?,
            required_column(batch, "sample_id")?,
            required_column(batch, "weight")?,
        ));
    }
    let mut weights = Vec::with_capacity(table.len());
    let mut physical_indices = Vec::with_capacity(table.len());
    for position in 0..table.len() {
        let (batch_index, row) = table.location(position)?;
        let (cache_ids, sample_ids, weight_values) =
            columns.get(batch_index).ok_or(CacheError::WorkerFailed)?;
        let update = WeightUpdate {
            cache_id: read_u64_cell(cache_ids, row, "cache_id")?,
            sample_id: read_u64_cell(sample_ids, row, "sample_id")?,
            weight: read_f64_cell(weight_values, row, "weight")?,
        };
        apply_metadata_update(
            update,
            caches,
            cache_offsets,
            cache_lookup,
            &mut physical_indices,
            &mut weights,
        )?;
    }
    validate_weights(&weights, table.len())?;
    Ok(ActiveMetadataTable {
        physical_indices: Arc::new(physical_indices),
        weights,
        metadata: table,
    })
}

/// Parse an active metadata table and validate that every included sample is usable.
pub fn extract_metadata_ipc(
    ipc: &[u8],
    caches: &[LoadedCache],
    cache_offsets: &[usize],
    cache_lookup: &HashMap<u64, usize>,
    schema: &[MetadataField],
) -> CacheResult<ActiveMetadataTable> {
    native_result("samples metadata IPC import", || {
        let mut weights = Vec::new();
        let mut physical_indices = Vec::new();
        let mut row_count = 0_usize;
        let reader = FileReader::try_new(Cursor::new(ipc), None)?;
        let arrow_schema = reader.schema();
        let mut batches = Vec::new();

        for batch in reader {
            let batch = batch?;
            row_count = row_count.checked_add(batch.num_rows()).ok_or_else(|| {
                CacheError::InvalidInput("samples metadata row count overflowed usize".to_string())
            })?;
            validate_required_metadata_columns(&batch, schema)?;
            apply_metadata_batch(
                &batch,
                caches,
                cache_offsets,
                cache_lookup,
                &mut physical_indices,
                &mut weights,
            )?;
            batches.push(batch);
        }

        validate_active_metadata(row_count)?;
        validate_weights(&weights, row_count)?;
        Ok(ActiveMetadataTable {
            physical_indices: Arc::new(physical_indices),
            weights,
            metadata: ArrowMetadata::new(arrow_schema, batches)?,
        })
    })
}

/// Ensure updates preserve the stored metadata columns with their original Arrow types.
fn validate_required_metadata_columns(
    batch: &RecordBatch,
    schema: &[MetadataField],
) -> CacheResult<()> {
    for field in schema {
        let column = required_column(batch, &field.name)?;
        let expected_type = arrow_type(&field.kind);
        if !metadata_update_type_matches(column.data_type(), &expected_type) {
            return Err(CacheError::InvalidInput(format!(
                "samples metadata column '{}' must have Arrow type {:?}",
                field.name, expected_type
            )));
        }
    }
    Ok(())
}

/// Accept equivalent Arrow string layouts exported by Polars.
fn metadata_update_type_matches(actual: &DataType, expected: &DataType) -> bool {
    actual == expected
        || matches!(
            (actual, expected),
            (DataType::LargeUtf8 | DataType::Utf8View, DataType::Utf8)
        )
}

/// Build Arrow batches for every cache without expanding metadata cells into Rust objects.
fn samples_metadata_batches(
    caches: &[LoadedCache],
    cache_offsets: &[usize],
    metadata_schema: &[MetadataField],
    arrow_schema: &Arc<Schema>,
    weights: &WeightState,
) -> CacheResult<Vec<RecordBatch>> {
    let mut output_batches = Vec::new();
    visit_samples_metadata(
        caches,
        cache_offsets,
        metadata_schema,
        arrow_schema,
        weights,
        |batch| {
            output_batches.push(batch);
            Ok(())
        },
    )?;
    Ok(output_batches)
}

/// Publish an explicit Arrow snapshot with serialization buffers bounded by export chunk size.
pub fn write_samples_metadata_file(
    path: &Path,
    caches: &[LoadedCache],
    cache_offsets: &[usize],
    schema: &[MetadataField],
) -> CacheResult<()> {
    native_result("samples metadata snapshot write", || {
        let arrow_schema = samples_metadata_schema(schema);
        let file = OpenOptions::new().write(true).create_new(true).open(path)?;
        let mut writer = FileWriter::try_new(file, &arrow_schema)?;
        visit_samples_metadata(
            caches,
            cache_offsets,
            schema,
            &arrow_schema,
            &WeightState::Uniform,
            |batch| writer.write(&batch).map_err(CacheError::from),
        )?;
        writer.finish()?;
        writer.get_ref().sync_all()?;
        Ok(())
    })
}

/// Process immutable cache batches in physical order without retaining prior batches.
fn visit_samples_metadata(
    caches: &[LoadedCache],
    cache_offsets: &[usize],
    metadata_schema: &[MetadataField],
    arrow_schema: &Arc<Schema>,
    weights: &WeightState,
    mut consume: impl FnMut(RecordBatch) -> CacheResult<()>,
) -> CacheResult<()> {
    for (cache_index, cache) in caches.iter().enumerate() {
        let cache_offset = cache_offset(cache_offsets, cache_index)?;
        let mut sample_start = 0_usize;
        let reader = cache.metadata_batches()?;
        for batch in reader {
            let metadata_batch = batch?;
            for start in (0..metadata_batch.num_rows()).step_by(METADATA_BATCH_ROWS) {
                let row_count = (metadata_batch.num_rows() - start).min(METADATA_BATCH_ROWS);
                let chunk = metadata_batch.slice(start, row_count);
                let physical_offset = physical_offset(cache_offset, sample_start)?;
                let weights = weight_slice(weights, physical_offset, row_count);
                consume(samples_metadata_batch(
                    cache.cache_id.as_u64(),
                    sample_start,
                    arrow_schema,
                    metadata_schema,
                    &chunk,
                    weights,
                )?)?;
                sample_start = sample_start.checked_add(row_count).ok_or_else(|| {
                    CacheError::InvalidInput("metadata row count overflowed usize".to_string())
                })?;
            }
        }
        validate_cache_metadata_rows(cache_index, cache.sample_count(), sample_start)?;
    }
    Ok(())
}

/// Return the stable public samples metadata schema used by Rust IPC exports.
fn samples_metadata_schema(schema: &[MetadataField]) -> Arc<Schema> {
    Arc::new(Schema::new(samples_metadata_fields(schema)))
}

/// Build the public samples metadata fields in stable column order.
fn samples_metadata_fields(schema: &[MetadataField]) -> Vec<Field> {
    let mut fields = Vec::with_capacity(schema.len() + 3);
    fields.push(Field::new("cache_id", DataType::UInt64, false));
    fields.push(Field::new("sample_id", DataType::UInt64, false));
    fields.extend(
        schema
            .iter()
            .map(|field| Field::new(&field.name, arrow_type(&field.kind), false)),
    );
    fields.push(Field::new("weight", DataType::Float64, false));
    fields
}

/// Map DatasetRT metadata kinds onto Arrow types used by Polars.
fn arrow_type(kind: &MetadataKind) -> DataType {
    match kind {
        MetadataKind::Bool => DataType::Boolean,
        MetadataKind::Int => DataType::Int64,
        MetadataKind::Float => DataType::Float64,
        MetadataKind::String => DataType::Utf8,
    }
}

/// Return the first physical sample offset for one cache.
fn cache_offset(cache_offsets: &[usize], cache_index: usize) -> CacheResult<usize> {
    cache_offsets
        .get(cache_index)
        .copied()
        .ok_or_else(|| CacheError::InvalidCache("cache offset is out of range".to_string()))
}

/// Add a cache-local batch offset to a cache's physical base offset.
fn physical_offset(cache_offset: usize, sample_start: usize) -> CacheResult<usize> {
    cache_offset.checked_add(sample_start).ok_or_else(|| {
        CacheError::InvalidInput("physical metadata offset overflowed usize".to_string())
    })
}

/// Ensure `metadata.arrow` produced exactly the manifest/index row count for one cache.
fn validate_cache_metadata_rows(
    cache_index: usize,
    expected_rows: usize,
    actual_rows: usize,
) -> CacheResult<()> {
    if actual_rows != expected_rows {
        return Err(CacheError::InvalidCache(format!(
            "metadata row count for cache {cache_index} expected {expected_rows}, got {actual_rows}"
        )));
    }
    Ok(())
}

/// Return the weight range for one cache without materializing uniform weights.
fn weight_slice(_weights: &WeightState, _offset: usize, len: usize) -> WeightSlice {
    WeightSlice::Uniform { len }
}

/// Build one output batch by reusing metadata arrays and adding identity plus weight columns.
fn samples_metadata_batch(
    cache_id: u64,
    sample_start: usize,
    arrow_schema: &Arc<Schema>,
    metadata_schema: &[MetadataField],
    metadata_batch: &RecordBatch,
    weights: WeightSlice,
) -> CacheResult<RecordBatch> {
    let row_count = metadata_batch.num_rows();
    if row_count != weight_len(&weights) {
        return Err(CacheError::InvalidCache(
            "metadata and weight row counts diverged".to_string(),
        ));
    }

    let mut columns = Vec::with_capacity(metadata_schema.len() + 3);
    columns.push(Arc::new(UInt64Array::from(vec![cache_id; row_count])) as ArrayRef);
    columns.push(Arc::new(sample_id_array(sample_start, row_count)?) as ArrayRef);
    columns.extend(metadata_columns(metadata_batch, metadata_schema)?);
    columns.push(Arc::new(weight_array(weights)) as ArrayRef);

    RecordBatch::try_new(Arc::clone(arrow_schema), columns).map_err(CacheError::from)
}

/// Build the sample_id column for one metadata batch within a cache.
fn sample_id_array(sample_start: usize, row_count: usize) -> CacheResult<UInt64Array> {
    let sample_end = sample_start
        .checked_add(row_count)
        .ok_or_else(|| CacheError::InvalidInput("sample_id range overflowed usize".to_string()))?;
    let values = (sample_start..sample_end)
        .map(|sample_index| {
            u64::try_from(sample_index)
                .map_err(|_| CacheError::InvalidInput("sample_id does not fit in u64".to_string()))
        })
        .collect::<CacheResult<Vec<_>>>()?;
    Ok(UInt64Array::from(values))
}

/// Reuse metadata columns after verifying they match the manifest schema.
fn metadata_columns(
    metadata_batch: &RecordBatch,
    metadata_schema: &[MetadataField],
) -> CacheResult<Vec<ArrayRef>> {
    if metadata_batch.num_columns() != metadata_schema.len() {
        return Err(CacheError::InvalidCache(
            "metadata batch column count does not match manifest".to_string(),
        ));
    }
    metadata_schema
        .iter()
        .enumerate()
        .map(|(column_index, field)| metadata_column(metadata_batch, column_index, field))
        .collect()
}

/// Return one metadata array if its Arrow field matches the expected manifest field.
fn metadata_column(
    metadata_batch: &RecordBatch,
    column_index: usize,
    expected: &MetadataField,
) -> CacheResult<ArrayRef> {
    let schema = metadata_batch.schema();
    let actual = schema
        .fields()
        .get(column_index)
        .ok_or_else(|| CacheError::InvalidCache("metadata field is out of range".to_string()))?;
    let expected_type = arrow_type(&expected.kind);
    if actual.name() != &expected.name || actual.data_type() != &expected_type {
        return Err(CacheError::InvalidCache(format!(
            "metadata column '{}' does not match manifest schema",
            expected.name
        )));
    }
    metadata_batch
        .columns()
        .get(column_index)
        .map(Arc::clone)
        .ok_or_else(|| CacheError::InvalidCache("metadata column is out of range".to_string()))
}

/// Build the current weight column for one cache.
fn weight_array(weights: WeightSlice) -> Float64Array {
    match weights {
        WeightSlice::Uniform { len } => Float64Array::from(vec![1.0; len]),
    }
}

/// Return the number of rows represented by a weight slice.
fn weight_len(weights: &WeightSlice) -> usize {
    match weights {
        WeightSlice::Uniform { len } => *len,
    }
}

/// Serialize Arrow record batches sharing one schema to an IPC file payload.
pub fn write_metadata_ipc(table: &ArrowMetadata) -> CacheResult<Vec<u8>> {
    native_result("samples metadata IPC export", || {
        let mut bytes = Vec::new();
        {
            let mut writer = FileWriter::try_new(&mut bytes, &table.schema)?;
            for batch in table.reader() {
                writer.write(&batch?)?;
            }
            writer.finish()?;
        }
        Ok(bytes)
    })
}

/// Apply one Arrow record batch of active metadata without converting rows through Python.
fn apply_metadata_batch(
    batch: &RecordBatch,
    caches: &[LoadedCache],
    cache_offsets: &[usize],
    cache_lookup: &HashMap<u64, usize>,
    physical_indices: &mut Vec<usize>,
    weights: &mut Vec<f64>,
) -> CacheResult<()> {
    let cache_ids = required_column(batch, "cache_id")?;
    let sample_ids = required_column(batch, "sample_id")?;
    let weight_values = required_column(batch, "weight")?;

    for row_index in 0..batch.num_rows() {
        let update = WeightUpdate {
            cache_id: read_u64_cell(cache_ids, row_index, "cache_id")?,
            sample_id: read_u64_cell(sample_ids, row_index, "sample_id")?,
            weight: read_f64_cell(weight_values, row_index, "weight")?,
        };
        apply_metadata_update(
            update,
            caches,
            cache_offsets,
            cache_lookup,
            physical_indices,
            weights,
        )?;
    }

    Ok(())
}

/// Store one active metadata row after resolving its physical sample identity.
fn apply_metadata_update(
    update: WeightUpdate,
    caches: &[LoadedCache],
    cache_offsets: &[usize],
    cache_lookup: &HashMap<u64, usize>,
    physical_indices: &mut Vec<usize>,
    weights: &mut Vec<f64>,
) -> CacheResult<()> {
    let physical_index = physical_index(
        caches,
        cache_offsets,
        cache_lookup,
        update.cache_id,
        update.sample_id,
    )?;
    physical_indices.push(physical_index);
    weights.push(update.weight);
    Ok(())
}

/// Convert a `(cache_id, sample_id)` identity into the compact physical index space.
fn physical_index(
    caches: &[LoadedCache],
    cache_offsets: &[usize],
    cache_lookup: &HashMap<u64, usize>,
    cache_id: u64,
    sample_id: u64,
) -> CacheResult<usize> {
    let cache_index = cache_lookup.get(&cache_id).copied().ok_or_else(|| {
        CacheError::InvalidInput(format!(
            "unknown samples metadata row identity cache_id={cache_id} sample_id={sample_id}"
        ))
    })?;
    let sample_index = usize::try_from(sample_id)
        .map_err(|_| CacheError::InvalidInput("sample_id does not fit in usize".to_string()))?;
    let cache = caches.get(cache_index).ok_or_else(|| {
        CacheError::InvalidInput(format!(
            "unknown samples metadata row identity cache_id={cache_id} sample_id={sample_id}"
        ))
    })?;
    if sample_index >= cache.sample_count() {
        return Err(CacheError::InvalidInput(format!(
            "unknown samples metadata row identity cache_id={cache_id} sample_id={sample_id}"
        )));
    }
    let offset = cache_offsets
        .get(cache_index)
        .copied()
        .ok_or_else(|| CacheError::InvalidCache("cache offset is out of range".to_string()))?;
    offset.checked_add(sample_index).ok_or_else(|| {
        CacheError::InvalidInput("physical weight index overflowed usize".to_string())
    })
}

/// Ensure an active metadata table contains at least one sample.
fn validate_active_metadata(row_count: usize) -> CacheResult<()> {
    if row_count == 0 {
        return Err(CacheError::InvalidInput(
            "metadata table must include at least one sample".to_string(),
        ));
    }
    Ok(())
}

/// Fetch a required Arrow column by name with a user-facing validation error.
fn required_column<'a>(batch: &'a RecordBatch, name: &str) -> CacheResult<&'a ArrayRef> {
    batch.column_by_name(name).ok_or_else(|| {
        CacheError::InvalidInput(format!("samples metadata missing '{name}' column"))
    })
}

/// Read a non-null integer identity cell from an Arrow column as `u64`.
fn read_u64_cell(column: &ArrayRef, row_index: usize, name: &str) -> CacheResult<u64> {
    reject_null_cell(column, row_index, name)?;
    if let Some(values) = column.as_any().downcast_ref::<UInt64Array>() {
        return Ok(values.value(row_index));
    }
    if let Some(values) = column.as_any().downcast_ref::<UInt32Array>() {
        return Ok(u64::from(values.value(row_index)));
    }
    if let Some(values) = column.as_any().downcast_ref::<Int64Array>() {
        return non_negative_i64_as_u64(values.value(row_index), name);
    }
    if let Some(values) = column.as_any().downcast_ref::<Int32Array>() {
        return non_negative_i64_as_u64(i64::from(values.value(row_index)), name);
    }
    Err(CacheError::InvalidInput(format!(
        "samples metadata column '{name}' must be an integer"
    )))
}

/// Read a non-null numeric weight cell from an Arrow column as `f64`.
fn read_f64_cell(column: &ArrayRef, row_index: usize, name: &str) -> CacheResult<f64> {
    reject_null_cell(column, row_index, name)?;
    if let Some(values) = column.as_any().downcast_ref::<Float64Array>() {
        return Ok(values.value(row_index));
    }
    if let Some(values) = column.as_any().downcast_ref::<Float32Array>() {
        return Ok(f64::from(values.value(row_index)));
    }
    if let Some(values) = column.as_any().downcast_ref::<UInt64Array>() {
        return Ok(values.value(row_index) as f64);
    }
    if let Some(values) = column.as_any().downcast_ref::<UInt32Array>() {
        return Ok(f64::from(values.value(row_index)));
    }
    if let Some(values) = column.as_any().downcast_ref::<Int64Array>() {
        return Ok(values.value(row_index) as f64);
    }
    if let Some(values) = column.as_any().downcast_ref::<Int32Array>() {
        return Ok(f64::from(values.value(row_index)));
    }
    Err(CacheError::InvalidInput(format!(
        "samples metadata column '{name}' must be numeric"
    )))
}

/// Reject null identity or weight cells before type-specific extraction.
fn reject_null_cell(column: &ArrayRef, row_index: usize, name: &str) -> CacheResult<()> {
    if column.is_null(row_index) {
        return Err(CacheError::InvalidInput(format!(
            "samples metadata column '{name}' contains null"
        )));
    }
    Ok(())
}

/// Convert signed identity values only when they are representable cache/sample IDs.
fn non_negative_i64_as_u64(value: i64, name: &str) -> CacheResult<u64> {
    u64::try_from(value).map_err(|_| {
        CacheError::InvalidInput(format!(
            "samples metadata column '{name}' must be non-negative"
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::{load_cache, CacheBuilder};
    use crate::test_support::TestDirectory;
    use crate::types::{MetadataValue, ShardCompression};
    use std::collections::BTreeMap;

    /// Build an immutable population with every supported metadata kind.
    fn cache(path: &Path) -> CacheResult<LoadedCache> {
        let mut builder = CacheBuilder::create(
            path.to_path_buf(),
            "metadata".to_string(),
            1024,
            ShardCompression::None,
        )?;
        for index in 0..3 {
            builder.push_sample(
                vec![index as u8],
                BTreeMap::from([
                    ("bool".to_string(), MetadataValue::Bool(index % 2 == 0)),
                    (
                        "float".to_string(),
                        MetadataValue::Float(index as f64 + 0.5),
                    ),
                    ("int".to_string(), MetadataValue::Int(index)),
                    (
                        "text".to_string(),
                        MetadataValue::String(format!("row-{index}")),
                    ),
                ]),
            )?;
        }
        builder.finish()?;
        load_cache(path, true, 0)
    }

    /// IPC and file snapshots retain identities, typed metadata, and explicit row selection.
    #[test]
    fn metadata_snapshots_round_trip_selected_batches() -> CacheResult<()> {
        let directory = TestDirectory::new()?;
        let caches = vec![cache(&directory.path().join("cache"))?];
        let loaded = caches.first().ok_or(CacheError::WorkerFailed)?;
        let schema = &loaded.manifest.fields().metadata_schema;
        let lookup = HashMap::from([(loaded.cache_id.as_u64(), 0)]);
        let original = build_samples_metadata(&caches, &[0], schema, &WeightState::Uniform)?;
        let selected = original.select(UInt64Array::from(vec![2, 0, 2]))?;
        let ipc = write_metadata_ipc(&selected)?;
        let active = extract_metadata_ipc(&ipc, &caches, &[0], &lookup, schema)?;
        assert_eq!(active.physical_indices.as_ref(), &[2, 0, 2]);
        assert_eq!(active.weights, vec![1.0; 3]);
        assert_eq!(active.metadata.len(), 3);
        let snapshot = directory.path().join("metadata.arrow");
        write_samples_metadata_file(&snapshot, &caches, &[0], schema)?;
        let reader = FileReader::try_new(std::fs::File::open(&snapshot)?, None)?;
        let batches = reader.collect::<Result<Vec<_>, _>>()?;
        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 3);
        assert!(write_samples_metadata_file(&snapshot, &caches, &[0], schema).is_err());
        Ok(())
    }

    /// External IPC must contain nonempty rows and all authoritative control columns.
    #[test]
    fn ipc_rejects_empty_corrupt_and_incomplete_tables() -> CacheResult<()> {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "other",
            DataType::Int64,
            false,
        )]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from(vec![1]))],
        )?;
        for (batches, diagnostic) in [
            (
                Vec::new(),
                "metadata table must include at least one sample",
            ),
            (vec![batch], "samples metadata missing 'cache_id' column"),
        ] {
            let ipc = write_metadata_ipc(&ArrowMetadata::new(Arc::clone(&schema), batches)?)?;
            let error = extract_metadata_ipc(&ipc, &[], &[], &HashMap::new(), &[])
                .err()
                .ok_or(CacheError::WorkerFailed)?;
            assert!(error.to_string().contains(diagnostic));
        }
        assert!(extract_metadata_ipc(b"not arrow", &[], &[], &HashMap::new(), &[]).is_err());
        Ok(())
    }

    /// Every numeric Arrow representation accepted at the IPC boundary resolves identically.
    #[test]
    fn numeric_ipc_columns_validate_before_state_changes() -> CacheResult<()> {
        let directory = TestDirectory::new()?;
        let caches = vec![cache(&directory.path().join("cache"))?];
        let loaded = caches.first().ok_or(CacheError::WorkerFailed)?;
        let lookup = HashMap::from([(loaded.cache_id.as_u64(), 0)]);
        let identities: Vec<ArrayRef> = vec![
            Arc::new(UInt32Array::from(vec![1])),
            Arc::new(UInt64Array::from(vec![1])),
            Arc::new(Int32Array::from(vec![1])),
            Arc::new(Int64Array::from(vec![1])),
        ];
        let weights: Vec<ArrayRef> = vec![
            Arc::new(Float32Array::from(vec![2.0])),
            Arc::new(Float64Array::from(vec![2.0])),
            Arc::new(UInt32Array::from(vec![2])),
            Arc::new(UInt64Array::from(vec![2])),
            Arc::new(Int32Array::from(vec![2])),
            Arc::new(Int64Array::from(vec![2])),
        ];
        for identity in &identities {
            for weight in &weights {
                let columns: Vec<ArrayRef> = vec![
                    Arc::new(UInt64Array::from(vec![loaded.cache_id.as_u64()])),
                    Arc::clone(identity),
                    Arc::clone(weight),
                ];
                let schema = Arc::new(Schema::new(
                    ["cache_id", "sample_id", "weight"]
                        .into_iter()
                        .zip(&columns)
                        .map(|(name, column)| Field::new(name, column.data_type().clone(), false))
                        .collect::<Vec<_>>(),
                ));
                let batch = RecordBatch::try_new(Arc::clone(&schema), columns)?;
                let ipc = write_metadata_ipc(&ArrowMetadata::new(schema, vec![batch])?)?;
                let active = extract_metadata_ipc(&ipc, &caches, &[0], &lookup, &[])?;
                assert_eq!(active.physical_indices.as_ref(), &[1]);
                assert_eq!(active.weights, vec![2.0]);
            }
        }
        Ok(())
    }

    /// Corrupt table dimensions and overflowing offsets fail before identity allocation.
    #[test]
    fn metadata_shape_and_offset_guards_are_explicit() -> CacheResult<()> {
        assert!(
            matches!(cache_offset(&[], 0), Err(CacheError::InvalidCache(message))
            if message == "cache offset is out of range")
        );
        assert!(
            matches!(physical_offset(usize::MAX, 1), Err(CacheError::InvalidInput(message))
            if message == "physical metadata offset overflowed usize")
        );
        assert!(
            matches!(sample_id_array(usize::MAX, 1), Err(CacheError::InvalidInput(message))
            if message == "sample_id range overflowed usize")
        );
        assert!(
            matches!(validate_cache_metadata_rows(4, 2, 1), Err(CacheError::InvalidCache(message))
            if message.contains("cache 4 expected 2, got 1"))
        );
        let expected = MetadataField {
            name: "value".to_string(),
            kind: MetadataKind::Int,
        };
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new(
                "wrong",
                DataType::Int64,
                false,
            )])),
            vec![Arc::new(Int64Array::from(vec![1]))],
        )?;
        assert!(metadata_column(&batch, 0, &expected).is_err());
        assert!(metadata_column(&batch, 1, &expected).is_err());
        assert!(metadata_columns(&batch, &[]).is_err());
        assert!(samples_metadata_batch(
            7,
            0,
            &samples_metadata_schema(&[]),
            &[],
            &batch,
            WeightSlice::Uniform { len: 0 },
        )
        .is_err());
        Ok(())
    }
}
