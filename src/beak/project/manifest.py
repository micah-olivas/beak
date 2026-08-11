"""Read/write the project's TOML files (beak.project.toml, history.toml).

Uses tomllib (3.11+) or tomli for reads, tomli-w for writes — the
latter handles datetimes, lists, and arrays-of-tables that the
hand-rolled writer in beak.config doesn't.
"""

import os
import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict

# Per-path in-process locks. flock serializes *processes*; two threads
# in one process share the same fd table, so a second flock on an
# already-locked path from the same process succeeds immediately and
# would let two TUI workers interleave a read-modify-write. Guard the
# in-process case with an RLock keyed on the resolved path.
_PATH_LOCKS: Dict[str, threading.RLock] = {}
_PATH_LOCKS_GUARD = threading.Lock()


def lock_for(path: Path) -> threading.RLock:
    """The process-wide RLock guarding `path`."""
    key = str(Path(path).resolve())
    with _PATH_LOCKS_GUARD:
        lock = _PATH_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _PATH_LOCKS[key] = lock
        return lock


def _tomllib():
    if sys.version_info >= (3, 11):
        import tomllib
        return tomllib
    try:
        import tomli as tomllib  # type: ignore
        return tomllib
    except ImportError as e:
        raise ImportError(
            "Python <3.11 requires the 'tomli' package. Install with: pip install tomli"
        ) from e


def read_toml(path: Path) -> Dict[str, Any]:
    with open(path, 'rb') as f:
        return _tomllib().load(f)


@contextmanager
def file_lock(path: Path):
    """Hold an exclusive lock on `path` for a read-modify-write cycle.

    Takes both the in-process RLock and an `fcntl.flock` on a sibling
    `<file>.lock`, so concurrent writers — two threads in one TUI, or
    a CLI process writing while the TUI updates — serialize against
    each other rather than clobbering half of one another's changes.

    Callers that need to *read then write* (appending a run to
    history.toml, say) must hold this across both halves; locking only
    the write leaves the classic lost-update race where two appenders
    each read N runs and each write N+1.

    fcntl is POSIX-only — beak runs on macOS and Linux, and `import
    fcntl` is fine on both.
    """
    import fcntl
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(path.suffix + '.lock')
    with lock_for(path):
        # Open the lockfile for writing so flock has a real fd to
        # attach to even on the first run.
        with open(lock_path, 'a+') as lockf:
            fcntl.flock(lockf.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lockf.fileno(), fcntl.LOCK_UN)


def write_toml_atomic(path: Path, data: Dict[str, Any]) -> None:
    """Write `data` to `path` as TOML without tearing the file.

    A torn write (crash / OOM mid-`tomli_w.dump`) leaves invalid TOML
    on disk and silently orphans every layer the file pointed at.
    Write to a sibling temp file, fsync the bytes to disk, then
    `os.replace` for a POSIX atomic rename — readers either see the
    previous file or the new one, never a half-flushed mix.

    Does NOT take the lock; callers doing a read-modify-write should
    wrap both halves in `file_lock(path)`. `write_manifest` is the
    lock-taking convenience wrapper for plain overwrites.
    """
    import tomli_w
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with open(tmp, 'wb') as f:
        tomli_w.dump(data, f)
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass
    os.replace(tmp, path)


def read_manifest(path: Path) -> Dict[str, Any]:
    return read_toml(path)


def write_manifest(path: Path, data: Dict[str, Any]) -> None:
    """Atomically write the manifest TOML, with cross-process locking.

    The manifest is the project's single source of truth for job IDs,
    layer pointers, and active-set bookkeeping.
    """
    with file_lock(path):
        write_toml_atomic(path, data)
