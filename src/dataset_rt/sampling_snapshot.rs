//! Immutable sampling artifacts shared by process-owned DataLoader readers.

use std::fs::{File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::Arc;

use arrow_array::UInt64Array;
use arrow_buffer::{Buffer, ScalarBuffer};
use memmap2::Mmap;
use rand::distributions::{Distribution, Uniform};
use rand::Rng;

use crate::types::{CacheError, CacheResult};

const MAGIC: &[u8; 8] = b"DRTSMP01";
const HEADER: usize = 64;
const CHUNK: usize = 65_536;

/// Each explicit column is contiguous so row selections can also back Arrow views.
pub struct SamplingSnapshot {
    mapping: Arc<Mmap>,
    path: PathBuf,
    count: usize,
    source_count: usize,
    implicit: bool,
    total: f64,
    distribution: Uniform<f64>,
}

impl SamplingSnapshot {
    /// Write bounded column chunks; the header is published only after all rows are durable.
    pub fn write(
        path: &Path,
        count: usize,
        source_count: usize,
        implicit: bool,
        mut row: impl FnMut(usize) -> CacheResult<(usize, usize, f64)>,
    ) -> CacheResult<()> {
        let pending = path.with_extension("partial");
        let result = (|| {
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&pending)?;
            let outcome = Self::write_inner(&mut file, count, source_count, implicit, &mut row)
                .and_then(|()| Ok(std::fs::hard_link(&pending, path)?));
            let cleanup = std::fs::remove_file(&pending);
            outcome?;
            cleanup?;
            if let Some(parent) = path.parent() {
                File::open(parent)?.sync_all()?;
            }
            Ok(())
        })();
        result.map_err(|error: CacheError| {
            error.context(format!("write sampling snapshot {}", path.display()))
        })
    }

    /// Keep construction memory independent of population size, including weighted partitions.
    fn write_inner(
        file: &mut File,
        count: usize,
        source_count: usize,
        implicit: bool,
        row: &mut impl FnMut(usize) -> CacheResult<(usize, usize, f64)>,
    ) -> CacheResult<()> {
        if count == 0
            || source_count == 0
            || (implicit && (count != source_count || count as u64 > (1_u64 << 53)))
        {
            return Err(invalid("empty or unsupported implicit population"));
        }
        let bytes = file_len(count, implicit)?;
        file.set_len(bytes as u64)?;
        let mut total = 0.0;
        if implicit {
            total = count as f64;
        } else {
            let mut positions = Vec::with_capacity(CHUNK * 8);
            let mut physical = Vec::with_capacity(CHUNK * 8);
            let mut cumulative = Vec::with_capacity(CHUNK * 8);
            let mut weights = Vec::with_capacity(CHUNK * 8);
            for start in (0..count).step_by(CHUNK) {
                positions.clear();
                physical.clear();
                cumulative.clear();
                weights.clear();
                for position in start..count.min(start + CHUNK) {
                    let (source, identity, weight) = row(position)?;
                    if source >= source_count {
                        return Err(invalid("source row is out of range"));
                    }
                    if !weight.is_finite() || weight <= 0.0 {
                        return Err(invalid(&format!(
                            "row {position} weight must be positive and finite"
                        )));
                    }
                    // Preserve WeightedIndex's left-to-right f64 accumulation exactly.
                    total += weight;
                    if !total.is_finite() {
                        return Err(invalid("weight total must be finite"));
                    }
                    positions.extend_from_slice(&(source as u64).to_le_bytes());
                    physical.extend_from_slice(&(identity as u64).to_le_bytes());
                    cumulative.extend_from_slice(&total.to_le_bytes());
                    weights.extend_from_slice(&weight.to_le_bytes());
                }
                for (column, data) in [&positions, &physical, &cumulative, &weights]
                    .into_iter()
                    .enumerate()
                {
                    file.seek(SeekFrom::Start(
                        (HEADER + (column * count + start) * 8) as u64,
                    ))?;
                    file.write_all(data)?;
                }
            }
        }
        file.sync_all()?;
        file.seek(SeekFrom::Start(0))?;
        file.write_all(MAGIC)?;
        file.write_all(&(count as u64).to_le_bytes())?;
        file.write_all(&u64::from(implicit).to_le_bytes())?;
        file.write_all(&total.to_le_bytes())?;
        file.write_all(&(source_count as u64).to_le_bytes())?;
        file.sync_all()?;
        file.set_permissions(read_only_permissions(file)?)?;
        Ok(())
    }

    /// Validate the artifact header and shape without touching population-sized columns.
    pub fn open(path: &Path) -> CacheResult<Self> {
        Self::open_inner(path)
            .map_err(|error| error.context(format!("open sampling snapshot {}", path.display())))
    }

    /// Mapped artifacts obey the same immutable-file contract as cache indexes and Arrow files.
    fn open_inner(path: &Path) -> CacheResult<Self> {
        let file = File::open(path)?;
        if file.metadata()?.len() < HEADER as u64 {
            return Err(invalid("truncated header"));
        }
        // The parent publishes once, never mutates, and retains the artifact for all workers.
        // Arc owners keep the read-only mapping alive through iterators and Arrow exports.
        let mapping = Arc::new(unsafe { Mmap::map(&file)? });
        if mapping.get(..8) != Some(MAGIC.as_slice()) {
            return Err(invalid("unsupported or unpublished header"));
        }
        let count =
            usize::try_from(word(&mapping, 8)?).map_err(|_| invalid("row count exceeds usize"))?;
        let implicit = match word(&mapping, 16)? {
            0 => false,
            1 => true,
            _ => return Err(invalid("unknown representation")),
        };
        let total = f64::from_bits(word(&mapping, 24)?);
        let source_count = usize::try_from(word(&mapping, 32)?)
            .map_err(|_| invalid("source count exceeds usize"))?;
        if count == 0 || source_count == 0 || !total.is_finite() || total <= 0.0 {
            return Err(invalid("invalid population count or total weight"));
        }
        if implicit
            && (count != source_count || count as u64 > 1_u64 << 53 || total != count as f64)
        {
            return Err(invalid("invalid implicit unit weights"));
        }
        if mapping.len() != file_len(count, implicit)? {
            return Err(invalid(&format!(
                "expected {} bytes, actual {}",
                file_len(count, implicit)?,
                mapping.len()
            )));
        }
        Ok(Self {
            path: path.to_path_buf(),
            mapping,
            count,
            source_count,
            implicit,
            total,
            distribution: Uniform::new(0.0, total),
        })
    }

    /// Return population length without decoding mapped rows.
    pub fn len(&self) -> usize {
        self.count
    }

    /// Bind row selections to the exact source-table shape used during parent validation.
    pub fn source_len(&self) -> usize {
        self.source_count
    }

    /// Resolve one identity with checked byte access; corrupted rows cannot index cache arrays.
    pub fn physical(&self, position: usize) -> Option<usize> {
        if position >= self.count {
            return None;
        }
        if self.implicit {
            return Some(position);
        }
        word(&self.mapping, HEADER + (self.count + position) * 8)
            .ok()
            .and_then(|v| usize::try_from(v).ok())
    }

    /// Preserve original f64 weights for subsequent populations without subtracting rounded prefixes.
    pub fn weight(&self, position: usize) -> CacheResult<f64> {
        if position >= self.count {
            return Err(invalid("weight row out of range"));
        }
        if self.implicit {
            return Ok(1.0);
        }
        Ok(f64::from_bits(word(
            &self.mapping,
            HEADER + (3 * self.count + position) * 8,
        )?))
    }

    /// Share the selected source-row column with Arrow, avoiding a worker-owned index vector.
    pub fn selection(&self) -> CacheResult<Option<UInt64Array>> {
        if self.implicit {
            return Ok(None);
        }
        if !cfg!(target_endian = "little") {
            return Err(invalid(
                "mapped Arrow selections require a little-endian host",
            ));
        }
        let pointer = NonNull::new(self.mapping.as_ptr().cast_mut())
            .ok_or_else(|| invalid("null mapping"))?;
        // The pointer spans the entire mapping and its Arc owner outlives all exported buffers.
        let owner = Arc::clone(&self.mapping);
        let buffer = unsafe { Buffer::from_custom_allocation(pointer, self.mapping.len(), owner) };
        let values = ScalarBuffer::<u64>::new(
            buffer.slice_with_length(HEADER, self.count * 8),
            0,
            self.count,
        );
        Ok(Some(UInt64Array::new(values, None)))
    }

    /// Reproduce WeightedIndex's float distribution and first-greater cumulative search.
    pub fn sample(&self, rng: &mut impl Rng) -> CacheResult<usize> {
        self.sample_inner(rng)
            .map_err(|error| error.context(format!("sample from {}", self.path.display())))
    }

    /// Check touched cumulative values without scanning all rows during worker startup.
    fn sample_inner(&self, rng: &mut impl Rng) -> CacheResult<usize> {
        let chosen = self.distribution.sample(rng);
        let mut left = 0;
        let mut right = self.count - 1;
        while left < right {
            let mid = left + (right - left) / 2;
            let cumulative = if self.implicit {
                (mid + 1) as f64
            } else {
                f64::from_bits(word(&self.mapping, HEADER + (2 * self.count + mid) * 8)?)
            };
            if !cumulative.is_finite() || cumulative <= 0.0 || cumulative > self.total {
                return Err(invalid(
                    "cumulative weight must be positive, finite, and at most the total",
                ));
            }
            if cumulative <= chosen {
                left = mid + 1;
            } else {
                right = mid;
            }
        }
        Ok(left)
    }
}

/// Reject oversized shapes before computing byte offsets or creating a sparse artifact.
fn file_len(count: usize, implicit: bool) -> CacheResult<usize> {
    if implicit {
        return Ok(HEADER);
    }
    count
        .checked_mul(32)
        .and_then(|n| n.checked_add(HEADER))
        .ok_or_else(|| invalid("file length overflow"))
}

/// Decode fixed-width values without alignment assumptions or unchecked slicing.
fn word(bytes: &[u8], start: usize) -> CacheResult<u64> {
    let raw = bytes
        .get(
            start
                ..start
                    .checked_add(8)
                    .ok_or_else(|| invalid("word offset overflow"))?,
        )
        .ok_or_else(|| invalid("truncated column"))?;
    Ok(u64::from_le_bytes(
        raw.try_into().map_err(|_| invalid("invalid word"))?,
    ))
}

/// Keep published snapshots read-only, including caller-retained inspection artifacts.
fn read_only_permissions(file: &File) -> CacheResult<std::fs::Permissions> {
    let mut permissions = file.metadata()?.permissions();
    permissions.set_readonly(true);
    Ok(permissions)
}

/// Keep every snapshot failure distinguishable from payload/cache corruption.
fn invalid(message: &str) -> CacheError {
    CacheError::InvalidInput(format!("invalid sampling snapshot: {message}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampling::EpochSampler;
    use crate::test_support::TestDirectory;

    /// Compare historical draws, including repeated cumulative values from f64 rounding.
    #[test]
    fn mapped_draws_match_released_weighted_sampler() -> CacheResult<()> {
        let directory = TestDirectory::new()?;
        for weights in [
            vec![1.0],
            vec![1.0; 19],
            vec![0.1, 1e20, 1.0, 7.5, 1e20],
            vec![0.25, 1.5, 9.0, 2.0],
        ] {
            for implicit in [false, true] {
                if implicit && weights.iter().any(|weight| *weight != 1.0) {
                    continue;
                }
                let path = directory
                    .path()
                    .join(format!("{}-{implicit}.bin", weights.len()));
                SamplingSnapshot::write(&path, weights.len(), weights.len(), implicit, |row| {
                    Ok((row, row, *weights.get(row).ok_or(CacheError::WorkerFailed)?))
                })?;
                let snapshot = Arc::new(SamplingSnapshot::open(&path)?);
                for seed in [0, 1, 17, 42, u64::MAX] {
                    for offset in [0, 1, 52_000, 1_u64 << 40] {
                        let expected: Vec<_> =
                            EpochSampler::weighted(&weights, seed, offset, 1000)?
                                .collect::<CacheResult<Vec<_>>>()?;
                        let actual: Vec<_> =
                            EpochSampler::mapped(Arc::clone(&snapshot), seed, offset, 1000)
                                .collect::<CacheResult<Vec<_>>>()?;
                        assert_eq!(
                            actual, expected,
                            "seed={seed} offset={offset} implicit={implicit}"
                        );
                    }
                }
                assert_eq!(snapshot.physical(weights.len()), None);
                if let Some(selection) = snapshot.selection()? {
                    drop(snapshot);
                    assert_eq!(
                        selection.value(weights.len() - 1),
                        (weights.len() - 1) as u64
                    );
                }
            }
        }
        Ok(())
    }

    /// Production-size implicit populations require neither column allocation nor row callbacks.
    #[test]
    fn large_implicit_population_has_constant_artifact_size() -> CacheResult<()> {
        let directory = TestDirectory::new()?;
        let path = directory.path().join("large.bin");
        SamplingSnapshot::write(&path, 379_000_000, 379_000_000, true, |_| {
            Err(CacheError::WorkerFailed)
        })?;
        assert_eq!(std::fs::metadata(&path)?.len(), HEADER as u64);
        let snapshot = SamplingSnapshot::open(&path)?;
        assert_eq!(snapshot.len(), 379_000_000);
        assert_eq!(snapshot.physical(378_999_999), Some(378_999_999));
        assert!(snapshot.selection()?.is_none());
        Ok(())
    }

    /// Column offsets remain correct across bounded write chunks and duplicate source rows.
    #[test]
    fn chunked_columns_preserve_identity_and_selection() -> CacheResult<()> {
        let directory = TestDirectory::new()?;
        let path = directory.path().join("chunks.bin");
        let count = CHUNK + 3;
        SamplingSnapshot::write(&path, count, 11, false, |row| Ok((row % 11, row % 17, 1.5)))?;
        let snapshot = SamplingSnapshot::open(&path)?;
        let selection = snapshot.selection()?.ok_or(CacheError::WorkerFailed)?;
        for position in [0, CHUNK - 1, CHUNK, count - 1] {
            assert_eq!(snapshot.physical(position), Some(position % 17));
            assert_eq!(selection.value(position), (position % 11) as u64);
        }
        assert_eq!(word(&snapshot.mapping, 24)?, (count as f64 * 1.5).to_bits());
        Ok(())
    }

    /// Malformed and incomplete artifacts fail with path context before state is installed.
    #[test]
    fn invalid_headers_shapes_and_weights_are_rejected() -> CacheResult<()> {
        let directory = TestDirectory::new()?;
        let path = directory.path().join("bad.bin");
        for bytes in [vec![], vec![0; HEADER], MAGIC.to_vec()] {
            std::fs::write(&path, bytes)?;
            let error = SamplingSnapshot::open(&path)
                .err()
                .ok_or(CacheError::WorkerFailed)?;
            assert!(error.to_string().contains("bad.bin"));
        }
        assert!(
            SamplingSnapshot::write(&directory.path().join("empty"), 0, 0, false, |_| Ok((
                0, 0, 1.0
            )))
            .is_err()
        );
        for (index, weight) in [0.0, -1.0, f64::NAN, f64::INFINITY].into_iter().enumerate() {
            assert!(SamplingSnapshot::write(
                &directory.path().join(format!("weight-{index}")),
                1,
                1,
                false,
                |_| Ok((0, 0, weight))
            )
            .is_err());
        }
        assert!(
            SamplingSnapshot::write(&directory.path().join("overflow"), 2, 2, false, |_| Ok((
                0,
                0,
                f64::MAX
            )))
            .is_err()
        );
        assert!(file_len(usize::MAX, false).is_err());
        assert!(word(&[], 0).is_err());
        Ok(())
    }
    /// Publication never overwrites another export and failed construction removes only its staging file.
    #[test]
    fn publication_and_open_failures_preserve_owned_boundaries() -> CacheResult<()> {
        let directory = TestDirectory::new()?;
        let path = directory.path().join("snapshot.bin");
        SamplingSnapshot::write(&path, 2, 2, false, |row| Ok((row, row, 1.0)))?;
        let original = std::fs::read(&path)?;
        assert!(SamplingSnapshot::write(&path, 2, 2, false, |row| Ok((row, row, 2.0))).is_err());
        assert_eq!(std::fs::read(&path)?, original);
        assert!(!path.with_extension("partial").exists());
        let failed = directory.path().join("failed.bin");
        assert!(
            SamplingSnapshot::write(&failed, 2, 2, false, |_| Err(CacheError::WorkerFailed))
                .is_err()
        );
        assert!(!failed.exists());
        assert!(!failed.with_extension("partial").exists());
        assert!(SamplingSnapshot::open(&failed).is_err());
        let staged = failed.with_extension("partial");
        std::fs::write(&staged, b"another owner")?;
        assert!(SamplingSnapshot::write(&failed, 2, 2, false, |row| Ok((row, row, 1.0))).is_err());
        assert_eq!(std::fs::read(&staged)?, b"another owner");
        Ok(())
    }

    /// Shape and touched-value corruption fail before yielding a draw, without a full startup scan.
    #[test]
    fn malformed_headers_and_cumulative_values_return_context() -> CacheResult<()> {
        let directory = TestDirectory::new()?;
        let path = directory.path().join("valid.bin");
        SamplingSnapshot::write(&path, 2, 2, false, |row| Ok((row, row, 1.0)))?;
        let original = std::fs::read(&path)?;
        let bad = directory.path().join("corrupt.bin");
        for (offset, value) in [(8, 0), (16, 7), (24, f64::NAN.to_bits()), (32, 0)] {
            let mut bytes = original.clone();
            bytes
                .get_mut(offset..offset + 8)
                .ok_or(CacheError::WorkerFailed)?
                .copy_from_slice(&value.to_le_bytes());
            std::fs::write(&bad, bytes)?;
            assert!(SamplingSnapshot::open(&bad).is_err());
        }
        std::fs::write(
            &bad,
            original
                .get(..original.len() - 1)
                .ok_or(CacheError::WorkerFailed)?,
        )?;
        assert!(SamplingSnapshot::open(&bad).is_err());
        let mut bytes = original;
        bytes
            .get_mut(HEADER + 4 * 8..HEADER + 5 * 8)
            .ok_or(CacheError::WorkerFailed)?
            .copy_from_slice(&f64::NAN.to_le_bytes());
        std::fs::write(&bad, bytes)?;
        let snapshot = Arc::new(SamplingSnapshot::open(&bad)?);
        assert!(snapshot.weight(2).is_err());
        let error = EpochSampler::mapped(snapshot, 7, 0, 1)
            .next()
            .ok_or(CacheError::WorkerFailed)?
            .err()
            .ok_or(CacheError::WorkerFailed)?;
        assert!(error.to_string().contains("corrupt.bin"));
        assert!(error.to_string().contains("cumulative weight"));
        assert!(word(&[], usize::MAX).is_err());
        let implicit = directory.path().join("implicit.bin");
        SamplingSnapshot::write(&implicit, 1, 1, true, |_| Err(CacheError::WorkerFailed))?;
        assert_eq!(SamplingSnapshot::open(&implicit)?.weight(0)?, 1.0);
        Ok(())
    }
}
