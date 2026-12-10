"""Disk-safe writes for low-disk machines: atomic checkpoint saves and atomic cache-directory updates.

Exit codes used by the CLIs (documented here once):
    28  EXIT_DISK_FULL   a required file (final checkpoint / data cache) could not be written for lack of disk space
    12  EXIT_MEMORY      (mem_plan.py) the run cannot fit in RAM, stopped before allocating
    69  EXIT_NETWORK     (data_prep.py) the dataset download kept failing and too little data was collected
"""

from __future__ import annotations

import contextlib
import errno
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any

from . import hw

MB = 1024 * 1024
EXIT_DISK_FULL = 28
CHECKPOINT_MARGIN_BYTES = 1 * MB  # slack on top of the estimated payload (zip headers, alignment, pickled config/tokenizer)
CHECKPOINT_MARGIN_FRAC = 0.03

_DISK_ERRNOS = {errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC), getattr(errno, "EFBIG", errno.ENOSPC)}
_DISK_MARKERS = (
    "unexpected pos",  # torch PyTorchStreamWriter short write
    "file write failed",
    "pytorchstreamwriter failed",
    "no space left",
    "disk quota",
    "not enough space",
    "write failed",
)


class DiskFullError(RuntimeError):
    """A write could not complete for lack of disk space. `.message` is the bilingual user-facing text."""

    exit_code = EXIT_DISK_FULL

    def __init__(self, message: str, path: Path | None = None, free: int | None = None, needed: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.path = path
        self.free = free
        self.needed = needed


class CheckpointDiskError(DiskFullError):
    """A checkpoint save was skipped or failed for lack of disk; the previous checkpoint (if any) is untouched."""


def is_disk_error(exc: BaseException) -> bool:
    if isinstance(exc, OSError) and exc.errno in _DISK_ERRNOS:
        return True
    msg = str(exc).lower()
    return isinstance(exc, (OSError, RuntimeError)) and any(m in msg for m in _DISK_MARKERS)


def tensor_bytes(obj: Any, _seen: set[int] | None = None) -> int:
    """Total bytes of the distinct tensor storages reachable in nested dict/list/tuple (shared/tied storage counted once)."""
    import torch

    seen = _seen if _seen is not None else set()
    if isinstance(obj, torch.Tensor):
        try:
            key = obj.untyped_storage().data_ptr() if obj.numel() else id(obj)
        except Exception:  # noqa: BLE001
            key = id(obj)
        if key in seen:
            return 0
        seen.add(key)
        try:
            return int(obj.untyped_storage().nbytes())
        except Exception:  # noqa: BLE001
            return int(obj.numel() * obj.element_size())
    if isinstance(obj, dict):
        return sum(tensor_bytes(v, seen) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(tensor_bytes(v, seen) for v in obj)
    return 0


def needed_bytes_for(payload_bytes: int) -> int:
    return int(payload_bytes * (1.0 + CHECKPOINT_MARGIN_FRAC)) + CHECKPOINT_MARGIN_BYTES


def effective_free_bytes(parent: Path, ram_available: int | None = None) -> tuple[int | None, bool]:
    """(usable bytes for a new file in `parent`, limited_by_ram). On tmpfs/ramfs the file lives in RAM, so the limit is
    half of the available RAM (serialization buffers + the process itself) when that is below the filesystem's free space."""
    free = hw.free_disk_bytes(parent)
    if not hw.is_ram_backed(parent):
        return free, False
    ram = hw.available_ram_bytes() if ram_available is None else ram_available
    if ram is None:
        return free, False
    half = max(0, ram) // 2
    if free is None or half < free:
        return half, True
    return free, False


def _limit_note(ram_backed: bool) -> tuple[str, str]:
    if not ram_backed:
        return "", ""
    return (
        " 이 폴더는 디스크가 아니라 RAM(tmpfs)이라 한도는 남은 RAM입니다.",
        " This folder is RAM-backed (tmpfs), so the limit is free RAM, not disk.",
    )


def checkpoint_disk_message(path: Path, free: int | None, needed: int, final: bool, cause: str = "", ram_backed: bool = False) -> str:
    free_s = "unknown" if free is None else f"{free / MB:.1f} MB"
    cause_s = f" ({cause})" if cause else ""
    note_ko, note_en = _limit_note(ram_backed)
    what_ko = "RAM" if ram_backed else "디스크"
    what_en = "RAM" if ram_backed else "disk"
    if final:
        return (
            f"[오류] 체크포인트를 저장할 {what_ko} 공간이 부족합니다{cause_s}: {path}\n"
            f"       남은 공간 {free_s}, 필요한 공간 약 {needed / MB:.1f} MB.{note_ko} 이전 체크포인트는 그대로 보존되었습니다. "
            f"해결: 디스크를 비우거나 --save 를 여유 있는 드라이브로 바꾼 뒤 다시 실행하세요 "
            f"(종료 코드 {EXIT_DISK_FULL}).\n"
            f"[ERROR] Not enough {what_en} space to save the checkpoint{cause_s}: {path}\n"
            f"        free {free_s}, need about {needed / MB:.1f} MB.{note_en} The previous checkpoint is untouched. "
            f"Fix: free up disk space or point --save at a drive with room, then rerun (exit code {EXIT_DISK_FULL})."
        )
    return (
        f"CHECKPOINT_SKIPPED_DISK={path} free={free_s} needed={needed / MB:.1f}MB "
        f"[경고] {what_ko} 공간 부족으로 이번 저장을 건너뜁니다{cause_s};{note_ko} 이전 체크포인트는 보존되고 학습은 계속됩니다 "
        f"/ WARNING: not enough {what_en} space, skipping this save{cause_s};{note_en} the previous checkpoint is kept and training continues"
    )


def atomic_torch_save(payload: dict[str, Any], out: Path, final: bool = False) -> Path:
    """`torch.save(payload)` to `out` via `<out>.tmp` + os.replace, safe on a nearly full disk.

    - A stale `<out>.tmp` from a crashed run is removed first (it would hold space the new file needs).
    - Free space (shutil.disk_usage) is compared with the payload estimate plus a margin BEFORE writing.
    - Any write failure removes the partial temp file and leaves the previous `out` untouched; disk-type failures
      (ENOSPC/EDQUOT, torch's "unexpected pos" short write) raise CheckpointDiskError, anything else is re-raised as is.
    """
    import torch

    out = Path(out)
    tmp = out.with_name(f"{out.name}.tmp")
    with contextlib.suppress(OSError):
        tmp.unlink()
    needed = needed_bytes_for(tensor_bytes(payload))
    free, ram_backed = effective_free_bytes(out.parent)  # tmpfs "disk": the file occupies RAM, often scarcer than the fs size
    if free is not None and free < needed:
        raise CheckpointDiskError(checkpoint_disk_message(out, free, needed, final, ram_backed=ram_backed), out, free, needed)
    try:
        torch.save(payload, tmp)
        os.replace(tmp, out)
    except BaseException as exc:  # noqa: BLE001 - always drop the partial file, then classify
        with contextlib.suppress(OSError):
            tmp.unlink()
        if isinstance(exc, Exception) and is_disk_error(exc):
            free_now, ram_now = effective_free_bytes(out.parent)
            raise CheckpointDiskError(
                checkpoint_disk_message(out, free_now, needed, final, cause=type(exc).__name__, ram_backed=ram_now), out, free_now, needed
            ) from exc
        raise
    return out


def exit_for_disk_error(err: DiskFullError) -> None:
    """Print the bilingual message (no traceback) and exit with EXIT_DISK_FULL."""
    print(err.message, file=sys.stderr, flush=True)
    raise SystemExit(EXIT_DISK_FULL)


# ----------------------------------------------------------------------------------------------------------------
# Data-cache directory: build everything in a temp dir, then promote with meta.json last.
# ----------------------------------------------------------------------------------------------------------------

CACHE_FILES_BEFORE_META = ("raw_corpus.txt", "bpe.json", "train.bin", "val.bin")


BUILD_DIR_RE = re.compile(r"^\.build-(\d+)$")  # only directories named exactly like prepare_dataset's temp dirs
STALE_BUILD_MAX_AGE_SEC = 24 * 3600  # PID reuse guard: a build dir this old is stale even if its PID is alive now


def pid_alive(pid: int) -> bool:
    """Cross-platform "is this process running?" (POSIX: kill(pid, 0); Windows: OpenProcess + GetExitCodeProcess)."""
    if pid <= 0:
        return False
    if sys.platform == "win32":
        try:
            import ctypes

            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
            if not handle:
                return ctypes.GetLastError() == 5  # access denied: it exists
            try:
                code = ctypes.c_ulong()
                if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                    return True
                return code.value == 259  # STILL_ACTIVE
            finally:
                kernel32.CloseHandle(handle)
        except Exception:  # noqa: BLE001 - unknown: be conservative, the age rule still applies
            return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def list_build_dirs(out: Path, include_self: bool = False) -> list[Path]:
    """`<out>/.build-<pid>` directories (exact pattern only), excluding this process's own unless asked."""
    found: list[Path] = []
    try:
        entries = list(out.iterdir())
    except OSError:
        return found
    for p in entries:
        m = BUILD_DIR_RE.match(p.name)
        if m and p.is_dir() and not p.is_symlink() and (include_self or int(m.group(1)) != os.getpid()):
            found.append(p)
    return found


def sweep_stale_builds(out: Path, force: bool = False) -> list[Path]:
    """Delete leftover `.build-<pid>` dirs of killed runs: PID not alive, or older than 24 h. `force` removes all of them
    (for callers that know no build is running). Returns the removed paths. Never touches anything else."""
    removed: list[Path] = []
    now = time.time()
    for d in list_build_dirs(out):
        pid = int(BUILD_DIR_RE.match(d.name).group(1))  # type: ignore[union-attr]
        try:
            age = now - d.stat().st_mtime
        except OSError:
            continue
        if force or not pid_alive(pid) or age > STALE_BUILD_MAX_AGE_SEC:
            shutil.rmtree(d, ignore_errors=True)
            if not d.exists():
                removed.append(d)
    return removed


def cache_disk_message(out: Path, free: int | None, needed: int, cause: str = "") -> str:
    free_s = "unknown" if free is None else f"{free / MB:.1f} MB"
    cause_s = f" ({cause})" if cause else ""
    left = list_build_dirs(out)
    left_ko = left_en = ""
    if left:
        names = ", ".join(str(p) for p in left)
        left_ko = f"\n       남아 있는 임시 빌드 폴더(다른 실행 중이거나 지워지지 않음): {names} — 실행 중인 것이 없다면 직접 삭제하세요."
        left_en = f"\n        Leftover build folders (another run, or could not be removed): {names} - delete them if nothing is running."
    return (
        f"[오류] 데이터 캐시를 쓸 디스크 공간이 부족합니다{cause_s}: {out}\n"
        f"       남은 공간 {free_s}, 필요한 공간 약 {needed / MB:.1f} MB. 기존 캐시는 그대로 보존되었습니다. "
        f"해결: 디스크를 비우거나 --out 을 여유 있는 드라이브로 바꾸거나 더 작은 데이터(--wiki-articles/--hf-max-docs)를 쓰세요 "
        f"(종료 코드 {EXIT_DISK_FULL}).{left_ko}\n"
        f"[ERROR] Not enough disk space to write the data cache{cause_s}: {out}\n"
        f"        free {free_s}, need about {needed / MB:.1f} MB. The existing cache is untouched. "
        f"Fix: free disk space, use a --out on a roomier drive, or prepare less data (exit code {EXIT_DISK_FULL}).{left_en}"
    )


def publish_cache_dir(build_dir: Path, out: Path, names: tuple[str, ...] = CACHE_FILES_BEFORE_META + ("meta.json",)) -> None:
    """Move a fully built cache from `build_dir` (same filesystem, inside/next to `out`) into `out`.

    The old meta.json is removed FIRST and the new one is moved LAST: at no moment do new token files sit next to an old
    meta.json, and a crash in between leaves a cache without meta.json, which readers treat as "rebuild".
    """
    with contextlib.suppress(FileNotFoundError):
        (out / "meta.json").unlink()
    for name in names:
        src = build_dir / name
        if src.exists():
            os.replace(src, out / name)


def remove_tree(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)
