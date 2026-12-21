//! Process leases for library-managed DataLoader construction artifacts.

use std::fs::{self, DirBuilder, File, OpenOptions, TryLockError};
use std::io::{self, ErrorKind};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

use pyo3::prelude::*;
use rand::{rngs::OsRng, RngCore};

use crate::types::{CacheError, CacheResult};

const REGISTRY: &str = ".registry";
const LEASE: &str = ".lease";
const BUNDLE_PREFIX: &str = "loader-";

#[pyclass(name = "_LoaderArtifacts", module = "dataset_rt._dataset_rt")]
pub(crate) struct LoaderArtifacts {
    directory: PathBuf,
    lease: Option<File>,
    owner_pid: Option<u32>,
}

#[pymethods]
impl LoaderArtifacts {
    /// Reclaim abandoned bundles before registering a new parent lease.
    #[staticmethod]
    fn create(mut temporary_root: PathBuf, uid: u32) -> PyResult<Self> {
        temporary_root.push(format!("dataset-rt-managed-{uid}"));
        // Keep Python-managed fork from inheriting a transient registry descriptor.
        create_bundle(&temporary_root, uid).map_err(|error| {
            error
                .context(format!(
                    "prepare loader artifacts in {}",
                    temporary_root.display()
                ))
                .into_py_err()
        })
    }

    /// Reserve the bundle for this worker before it opens any artifact paths.
    #[staticmethod]
    fn open(directory: PathBuf) -> PyResult<Self> {
        let lease = open_lease(&directory).map_err(|error| {
            error
                .context(format!("open loader artifacts in {}", directory.display()))
                .into_py_err()
        })?;
        Ok(Self {
            directory,
            lease: Some(lease),
            owner_pid: None,
        })
    }

    /// Return the directory while this object retains the process lease.
    #[getter]
    fn directory(&self) -> &Path {
        &self.directory
    }
}

impl Drop for LoaderArtifacts {
    /// Close the inherited descriptor without unlocking the parent's lease after fork.
    fn drop(&mut self) {
        drop(self.lease.take());
        if self.owner_pid == Some(std::process::id()) {
            // A worker can still hold the directory. The next allocation retries cleanup.
            let _ = remove_owned_bundle(&self.directory);
        }
    }
}

/// Validate a private registry before accessing its contents.
fn prepare_root(root: &Path, uid: u32) -> CacheResult<()> {
    match DirBuilder::new().mode(0o700).create(root) {
        Ok(()) => {}
        Err(error) if error.kind() == ErrorKind::AlreadyExists => {}
        Err(error) => return Err(error.into()),
    }
    let metadata = fs::symlink_metadata(root)?;
    if !metadata.is_dir() || metadata.uid() != uid || metadata.mode() & 0o077 != 0 {
        return Err(CacheError::Io(io::Error::new(
            ErrorKind::PermissionDenied,
            "loader artifact root must be a private directory owned by the current user",
        )));
    }
    Ok(())
}

/// Keep registry creation, sweeping and worker admission ordered across processes.
fn create_bundle(root: &Path, uid: u32) -> CacheResult<LoaderArtifacts> {
    prepare_root(root, uid)?;
    let registry = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .open(root.join(REGISTRY))?;
    registry.lock()?;
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        if entry.file_type()?.is_dir() && is_bundle_name(&entry.file_name()) {
            let path = entry.path();
            reclaim(&path).map_err(|error| {
                error.context(format!("reclaim loader artifacts in {}", path.display()))
            })?;
        }
    }
    let mut id = [0; 16];
    OsRng.try_fill_bytes(&mut id).map_err(|error| {
        CacheError::NativeFailure(format!("allocate unique loader directory: {error}"))
    })?;
    let directory = root.join(format!("{BUNDLE_PREFIX}{}", hex::encode(id)));
    DirBuilder::new().mode(0o700).create(&directory)?;
    let lease = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(directory.join(LEASE))?;
    lease.lock_shared()?;
    Ok(LoaderArtifacts {
        directory,
        lease: Some(lease),
        owner_pid: Some(std::process::id()),
    })
}

/// Recognize only the bundle names reserved by this registry.
fn is_bundle_name(name: &std::ffi::OsStr) -> bool {
    name.to_str()
        .and_then(|name| name.strip_prefix(BUNDLE_PREFIX))
        .is_some_and(|id| id.len() == 32 && id.bytes().all(|byte| byte.is_ascii_hexdigit()))
}

/// Hold the registry while opening the shared lease so a sweep cannot race the open.
fn open_lease(directory: &Path) -> CacheResult<File> {
    let registry = File::open(bundle_root(directory)?.join(REGISTRY))?;
    registry.lock_shared()?;
    let lease = File::open(directory.join(LEASE))?;
    lease.lock_shared()?;
    Ok(lease)
}

/// Serialize eager parent cleanup with other allocations and worker admission.
fn remove_owned_bundle(directory: &Path) -> CacheResult<()> {
    let registry = OpenOptions::new()
        .read(true)
        .write(true)
        .open(bundle_root(directory)?.join(REGISTRY))?;
    registry.lock()?;
    reclaim(directory)
}

/// Reject paths that lack the managed bundle layout.
fn bundle_root(directory: &Path) -> CacheResult<&Path> {
    directory
        .parent()
        .filter(|_| directory.file_name().is_some_and(is_bundle_name))
        .ok_or_else(|| CacheError::InvalidInput("invalid managed loader directory".into()))
}

/// Remove only a bundle with no live lease, including interrupted registration.
fn reclaim(directory: &Path) -> CacheResult<()> {
    match OpenOptions::new()
        .read(true)
        .write(true)
        .open(directory.join(LEASE))
    {
        Ok(lease) => match lease.try_lock() {
            Ok(()) => remove_bundle(directory)?,
            Err(TryLockError::WouldBlock) => {}
            Err(TryLockError::Error(error)) => return Err(error.into()),
        },
        Err(error) if error.kind() == ErrorKind::NotFound => remove_bundle(directory)?,
        Err(error) => return Err(error.into()),
    }
    Ok(())
}

/// Allow a parent drop to follow a sweep that has already removed the bundle.
fn remove_bundle(directory: &Path) -> io::Result<()> {
    match fs::remove_dir_all(directory) {
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
        outcome => outcome,
    }
}
