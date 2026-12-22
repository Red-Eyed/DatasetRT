use std::io::Read;
use std::os::unix::fs::{symlink, PermissionsExt};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use super::*;
use crate::test_support::TestDirectory;

const CHILD_ROOT: &str = "DATASETRT_ARTIFACT_LEASE_TEST_ROOT";

/// Use the registry's real naming scheme in a private test directory.
fn registry(fixture: &Path) -> CacheResult<(PathBuf, u32)> {
    let uid = fs::metadata(fixture)?.uid();
    Ok((fixture.join(format!("{ROOT_PREFIX}{uid}")), uid))
}

#[test]
/// Publish the acquired lease before blocking for the parent to kill this process.
fn lease_owner_child() -> CacheResult<()> {
    let Some(fixture) = std::env::var_os(CHILD_ROOT).map(PathBuf::from) else {
        return Ok(());
    };
    let (root, uid) = registry(&fixture)?;
    let artifacts = create_bundle(&root, uid)?;
    let name = artifacts.directory.file_name().ok_or_else(|| {
        CacheError::InvalidInput("loader test directory is missing its name".into())
    })?;
    let pending = fixture.join("ready.partial");
    fs::write(&pending, name.to_string_lossy().as_bytes())?;
    fs::rename(pending, fixture.join("ready"))?;
    let _ = io::stdin().read(&mut [0; 1])?;
    Ok(())
}

/// Wait for the child's atomic readiness marker with a bounded deadline.
fn wait_for_owner(child: &mut Child, fixture: &Path) -> CacheResult<String> {
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        match fs::read_to_string(fixture.join("ready")) {
            Ok(name) => return Ok(name),
            Err(error) if error.kind() == ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
        if child.try_wait()?.is_some() || Instant::now() >= deadline {
            return Err(CacheError::InvalidInput(
                "loader lease test child exited or timed out".into(),
            ));
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[test]
/// Killing the owner cannot remove a worker's bundle. The next unleased sweep can.
fn hard_kill_preserves_worker_lease_then_reclaims() -> CacheResult<()> {
    let fixture = TestDirectory::new()?;
    let (root, uid) = registry(fixture.path())?;
    let existing = create_bundle(&root, uid)?;
    let mut child = Command::new(std::env::current_exe()?)
        .args(["--exact", "loader_artifacts::tests::lease_owner_child"])
        .env(CHILD_ROOT, fixture.path())
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .spawn()?;
    let acquired = wait_for_owner(&mut child, fixture.path()).and_then(|name| {
        let directory = root.join(name);
        LoaderArtifacts::acquire(directory)?.ok_or_else(|| {
            CacheError::InvalidInput("child did not register a managed loader bundle".into())
        })
    });
    let killed = child.kill();
    let status = child.wait()?;
    let lease = acquired?;
    killed?;
    assert!(!status.success());

    let directory = lease.directory.clone();
    let artifact = directory.join("metadata.arrow");
    fs::write(&artifact, b"worker input")?;
    let current = create_bundle(&root, uid)?;
    assert_eq!(fs::read(&artifact)?, b"worker input");
    drop(lease);
    let replacement = create_bundle(&root, uid)?;
    assert!(!directory.exists());
    let result = LoaderArtifacts::acquire(directory.clone());
    assert!(matches!(
        result,
        Err(CacheError::Context { context, .. })
            if context == format!("open loader artifacts in {}", directory.display())
    ));
    remove_bundle(&directory)?;
    assert!(existing.directory.is_dir());
    assert!(current.directory.is_dir());
    assert!(replacement.directory.is_dir());
    Ok(())
}

#[test]
/// Sweep interrupted registrations without touching links or caller exports.
fn sweep_is_limited_to_managed_directories() -> CacheResult<()> {
    let fixture = TestDirectory::new()?;
    let (root, uid) = registry(fixture.path())?;
    let initial = create_bundle(&root, uid)?;
    let export = allocate_directory(&root, "dataset-rt-")?;
    let interrupted = root.join(format!("{BUNDLE_PREFIX}{:032x}", 0));
    fs::create_dir(&interrupted)?;
    let linked = root.join(format!("{BUNDLE_PREFIX}{:032x}", 1));
    symlink(&export, &linked)?;
    let replacement = create_bundle(&root, uid)?;
    assert!(LoaderArtifacts::acquire(export.clone())?.is_none());
    assert!(!interrupted.exists());
    assert!(linked.is_symlink());
    assert!(export.is_dir());
    assert!(initial.directory.is_dir());
    assert!(replacement.directory.is_dir());
    Ok(())
}

#[test]
/// Reject a public registry or missing temporary root before a sweep begins.
fn invalid_registry_reports_filesystem_error() -> CacheResult<()> {
    let fixture = TestDirectory::new()?;
    let (root, uid) = registry(fixture.path())?;
    assert!(matches!(
        create_bundle(&root.join("unreachable"), uid),
        Err(CacheError::Io(error)) if error.kind() == ErrorKind::NotFound
    ));
    let missing = fixture.path().join("missing");
    let result = LoaderArtifacts::allocate(missing.clone(), uid, false);
    assert!(matches!(
        result,
        Err(CacheError::Context { context, .. })
            if context == format!("prepare loader artifacts in {}", missing.display())
    ));
    fs::create_dir(&root)?;
    fs::set_permissions(&root, fs::Permissions::from_mode(0o755))?;
    let interrupted = root.join(format!("{BUNDLE_PREFIX}{:032x}", 0));
    fs::create_dir(&interrupted)?;
    assert!(matches!(
        create_bundle(&root, uid),
        Err(CacheError::Io(error)) if error.kind() == ErrorKind::PermissionDenied
    ));
    assert!(interrupted.is_dir());
    Ok(())
}

#[test]
/// Preserve a bundle whose lease could not be opened and retry after repair.
fn malformed_lease_reports_path_and_preserves_files() -> CacheResult<()> {
    let fixture = TestDirectory::new()?;
    let (root, uid) = registry(fixture.path())?;
    let initial = create_bundle(&root, uid)?;
    let damaged = root.join(format!("{BUNDLE_PREFIX}{:032x}", 0));
    let lease = damaged.join(LEASE);
    fs::create_dir_all(&lease)?;
    let artifact = damaged.join("metadata.arrow");
    fs::write(&artifact, b"preserved")?;
    let result = create_bundle(&root, uid);
    assert!(matches!(
        result,
        Err(CacheError::Context { context, .. })
            if context == format!("reclaim loader artifacts in {}", damaged.display())
    ));
    assert!(artifact.is_file());
    fs::remove_dir(&lease)?;
    let replacement = create_bundle(&root, uid)?;
    assert!(!damaged.exists());
    assert!(initial.directory.is_dir());
    assert!(replacement.directory.is_dir());
    Ok(())
}
