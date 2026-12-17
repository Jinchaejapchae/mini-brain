use std::fs::{self, OpenOptions};
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use super::now_ms;

pub(super) static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Exclusive cross-process lock: a `<board>.lock` file created with `create_new`.
pub(super) struct FileLock {
    path: PathBuf,
}

impl FileLock {
    pub(super) fn acquire(
        path: &Path,
        timeout: Duration,
        stale_after: Duration,
    ) -> Result<Self, String> {
        let start = Instant::now();
        let mut backoff_ms = 1u64;
        loop {
            match OpenOptions::new().write(true).create_new(true).open(path) {
                Ok(mut f) => {
                    let _ = writeln!(f, "{} {}", std::process::id(), now_ms());
                    return Ok(Self {
                        path: path.to_path_buf(),
                    });
                }
                Err(e) if e.kind() == ErrorKind::AlreadyExists => {
                    if lock_is_stale(path, stale_after) {
                        break_stale_lock(path, stale_after);
                        continue;
                    }
                    if start.elapsed() >= timeout {
                        return Err(format!(
                            "timed out after {:?} waiting for board lock {}",
                            timeout,
                            path.display()
                        ));
                    }
                    thread::sleep(Duration::from_millis(backoff_ms));
                    backoff_ms = (backoff_ms * 2).min(20);
                }
                #[cfg(windows)]
                Err(e) if e.kind() == ErrorKind::PermissionDenied && start.elapsed() < timeout => {
                    // On Windows, `create_new` on a concurrently unlinked lock file transiently
                    // returns ERROR_ACCESS_DENIED (os error 5 / STATUS_DELETE_PENDING).
                    thread::sleep(Duration::from_millis(backoff_ms));
                    backoff_ms = (backoff_ms * 2).min(20);
                }
                Err(e) => return Err(format!("cannot create board lock {}: {e}", path.display())),
            }
        }
    }
}

impl Drop for FileLock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

pub(super) fn lock_is_stale(path: &Path, stale_after: Duration) -> bool {
    fs::metadata(path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|m| m.elapsed().ok())
        .map(|age| age > stale_after)
        .unwrap_or(false)
}

/// Remove a lock left behind by a crashed process. The lock is first renamed to a unique
/// name (only one breaker can win that rename); if what we grabbed turns out to be fresh
/// (another process re-created it in between), it is put back with `hard_link`, which never
/// overwrites a lock someone else holds.
pub(super) fn break_stale_lock(path: &Path, stale_after: Duration) {
    let grave = path.with_extension(format!(
        "lock.stale.{}.{}",
        std::process::id(),
        TMP_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    if fs::rename(path, &grave).is_err() {
        return;
    }
    if !lock_is_stale(&grave, stale_after) {
        let _ = fs::hard_link(&grave, path);
    }
    let _ = fs::remove_file(&grave);
}

pub(super) fn write_atomic(path: &Path, contents: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() && !parent.exists() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
        }
    }
    let mut tmp_os = path.as_os_str().to_os_string();
    tmp_os.push(format!(
        ".tmp.{}.{}",
        std::process::id(),
        TMP_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let tmp = PathBuf::from(tmp_os);
    let res = (|| {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(contents.as_bytes())?;
        f.sync_all()?;
        drop(f);
        fs::rename(&tmp, path)
    })();
    if let Err(e) = res {
        let _ = fs::remove_file(&tmp);
        return Err(format!("cannot write board {}: {e}", path.display()));
    }
    Ok(())
}
