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
const ROOT_PREFIX: &str = "dataset-rt-managed-";
const BUNDLE_PREFIX: &str = "loader-";

enum Lifetime {
    Managed { lease: File, pid: u32 },
    Worker { _lease: File },
    Export { pid: u32 },
    Released,
}

#[pyclass(name = "_LoaderArtifacts", module = "dataset_rt._dataset_rt")]
pub(crate) struct LoaderArtifacts {
    directory: PathBuf,
    lifetime: Lifetime,
}

#[pymethods]
impl LoaderArtifacts {
    /// Reserve a private bundle and reclaim abandoned managed bundles when applicable.
    #[staticmethod]
    fn create(root: PathBuf, uid: u32, managed: bool) -> PyResult<Self> {
        // Keep Python-managed fork from inheriting a transient registry descriptor.
        Self::allocate(root, uid, managed).map_err(CacheError::into_py_err)
    }

    /// Acquire a lease for managed bundles before the worker opens their artifacts.
    #[staticmethod]
    fn open(directory: PathBuf) -> PyResult<Option<Self>> {
        Self::acquire(directory).map_err(CacheError::into_py_err)
    }

    /// Return the directory while this object retains the process lease.
    #[getter]
    fn directory(&self) -> &Path {
        &self.directory
    }

    /// Distinguish transient scratch from explicit reconstruction exports.
    #[getter]
    fn managed(&self) -> bool {
        matches!(self.lifetime, Lifetime::Managed { .. })
    }

    /// Roll back this construction's directory after an error.
    fn discard(&mut self) {
        self.release(true);
    }
}

impl LoaderArtifacts {
    /// Keep directory allocation and error reporting independent of the Python binding.
    fn allocate(mut root: PathBuf, uid: u32, managed: bool) -> CacheResult<Self> {
        let result = if managed {
            root.push(format!("{ROOT_PREFIX}{uid}"));
            create_bundle(&root, uid)
        } else {
            allocate_directory(&root, "dataset-rt-").map(|directory| Self {
                directory,
                lifetime: Lifetime::Export {
                    pid: std::process::id(),
                },
            })
        };
        result.map_err(|error| {
            error.context(format!("prepare loader artifacts in {}", root.display()))
        })
    }

    /// Open the lease only when the path names a managed bundle.
    fn acquire(directory: PathBuf) -> CacheResult<Option<Self>> {
        let Some(root) = bundle_root(&directory) else {
            return Ok(None);
        };
        let lease = open_lease(root, &directory).map_err(|error| {
            error.context(format!("open loader artifacts in {}", directory.display()))
        })?;
        Ok(Some(Self {
            directory,
            lifetime: Lifetime::Worker { _lease: lease },
        }))
    }

    /// Close inherited leases without unlocking the parent or removing its files.
    fn release(&mut self, discard: bool) {
        let current = std::process::id();
        match std::mem::replace(&mut self.lifetime, Lifetime::Released) {
            Lifetime::Managed { lease, pid } => {
                drop(lease);
                if pid == current {
                    // Another process can still hold a lease. The next allocation retries.
                    let _ = remove_owned_bundle(&self.directory);
                }
            }
            Lifetime::Export { pid } if discard && pid == current => {
                let _ = remove_bundle(&self.directory);
            }
            Lifetime::Worker { .. } | Lifetime::Export { .. } | Lifetime::Released => {}
        }
    }
}

impl Drop for LoaderArtifacts {
    /// Release managed scratch while preserving caller-owned exports.
    fn drop(&mut self) {
        self.release(false);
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
    let directory = allocate_directory(root, BUNDLE_PREFIX)?;
    let lease = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(directory.join(LEASE))?;
    lease.lock_shared()?;
    Ok(LoaderArtifacts {
        directory,
        lifetime: Lifetime::Managed {
            lease,
            pid: std::process::id(),
        },
    })
}

/// Reserve an exclusive directory with OS randomness across process creation modes.
fn allocate_directory(root: &Path, prefix: &str) -> CacheResult<PathBuf> {
    let mut id = [0; 16];
    OsRng.try_fill_bytes(&mut id).map_err(|error| {
        CacheError::NativeFailure(format!("allocate unique loader directory: {error}"))
    })?;
    let directory = root.join(format!("{prefix}{}", hex::encode(id)));
    DirBuilder::new().mode(0o700).create(&directory)?;
    Ok(directory)
}

/// Recognize only the bundle names reserved by this registry.
fn is_bundle_name(name: &std::ffi::OsStr) -> bool {
    name.to_str()
        .and_then(|name| name.strip_prefix(BUNDLE_PREFIX))
        .is_some_and(|id| id.len() == 32 && id.bytes().all(|byte| byte.is_ascii_hexdigit()))
}

/// Hold the registry while opening the shared lease so a sweep cannot race the open.
fn open_lease(root: &Path, directory: &Path) -> CacheResult<File> {
    let registry = File::open(root.join(REGISTRY))?;
    registry.lock_shared()?;
    let lease = File::open(directory.join(LEASE))?;
    lease.lock_shared()?;
    Ok(lease)
}

/// Serialize eager parent cleanup with other allocations and worker admission.
fn remove_owned_bundle(directory: &Path) -> CacheResult<()> {
    let root = bundle_root(directory)
        .ok_or_else(|| CacheError::InvalidInput("invalid managed loader directory".into()))?;
    let registry = OpenOptions::new()
        .read(true)
        .write(true)
        .open(root.join(REGISTRY))?;
    registry.lock()?;
    reclaim(directory)
}

/// Identify managed bundles without probing a caller-owned export.
fn bundle_root(directory: &Path) -> Option<&Path> {
    let root = directory.parent()?;
    let uid = root.file_name()?.to_str()?.strip_prefix(ROOT_PREFIX)?;
    uid.parse::<u32>().ok()?;
    directory
        .file_name()
        .is_some_and(is_bundle_name)
        .then_some(root)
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

#[cfg(test)]
mod tests;
