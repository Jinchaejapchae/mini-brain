"""Cross-platform hardware probes (RAM, CPU, disk, accelerator) with no third-party dependencies.

Everything here is best-effort and never raises: an unreadable source yields ``None`` ("unknown") so that callers
can skip a check instead of crashing on an unusual machine (container, Windows, macOS, old kernel).
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

_UNLIMITED = 1 << 60  # cgroup "no limit" values are huge (v1: ~9.2e18, v2: the string "max")


def _read_text(path: str | os.PathLike[str]) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except (OSError, ValueError):
        return None


def _read_int(path: str | os.PathLike[str]) -> int | None:
    txt = _read_text(path)
    if txt is None or txt == "" or txt == "max":
        return None
    try:
        val = int(txt.split()[0])
    except ValueError:
        return None
    return None if val >= _UNLIMITED else val


def _meminfo_kb(key: str, text: str | None = None) -> int | None:
    text = text if text is not None else _read_text("/proc/meminfo")
    if not text:
        return None
    for line in text.splitlines():
        if line.startswith(key + ":"):
            parts = line.split()
            try:
                return int(parts[1])
            except (IndexError, ValueError):
                return None
    return None


def _cgroup_dirs(root: str = "/sys/fs/cgroup", proc_cgroup: str = "/proc/self/cgroup") -> list[tuple[str, str]]:
    """Candidate (version, directory) pairs for this process's memory cgroup, own group first, then the roots."""
    out: list[tuple[str, str]] = []
    own = _read_text(proc_cgroup) or ""
    for line in own.splitlines():
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        _, controllers, rel = parts
        rel = rel.strip("/")
        if controllers == "":  # cgroup v2 unified hierarchy
            d = os.path.join(root, rel) if rel else root
            out.append(("v2", d))
            while rel:  # parents can carry the limit too
                rel = rel.rpartition("/")[0]
                out.append(("v2", os.path.join(root, rel) if rel else root))
        elif "memory" in controllers.split(","):
            d = os.path.join(root, "memory", rel) if rel else os.path.join(root, "memory")
            out.append(("v1", d))
            while rel:
                rel = rel.rpartition("/")[0]
                out.append(("v1", os.path.join(root, "memory", rel) if rel else os.path.join(root, "memory")))
    out.append(("v2", root))
    out.append(("v1", os.path.join(root, "memory")))
    seen: set[tuple[str, str]] = set()
    return [x for x in out if not (x in seen or seen.add(x))]


def _stat_value(path: str, key: str) -> int:
    text = _read_text(path) or ""
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] == key:
            try:
                return int(parts[1])
            except ValueError:
                return 0
    return 0


def cgroup_memory() -> tuple[int | None, int | None]:
    """(limit_bytes, reclaim-adjusted usage_bytes) of the tightest memory cgroup limit above this process, else (None, None).

    Usage subtracts file-backed page cache (reclaimable) so that a limit is not reported as "used up" just because
    the kernel cached files.
    """
    best: tuple[int, int] | None = None
    for ver, d in _cgroup_dirs():
        if ver == "v2":
            limit = _read_int(os.path.join(d, "memory.max"))
            usage = _read_int(os.path.join(d, "memory.current"))
            stat = os.path.join(d, "memory.stat")
            cache = _stat_value(stat, "inactive_file") + _stat_value(stat, "active_file")
        else:
            limit = _read_int(os.path.join(d, "memory.limit_in_bytes"))
            usage = _read_int(os.path.join(d, "memory.usage_in_bytes"))
            stat = os.path.join(d, "memory.stat")
            cache = _stat_value(stat, "total_inactive_file") + _stat_value(stat, "total_active_file")
            if cache == 0:
                cache = _stat_value(stat, "inactive_file") + _stat_value(stat, "active_file")
        if limit is None:
            continue
        used = max(0, (usage or 0) - cache)
        if best is None or (limit - used) < (best[0] - best[1]):
            best = (limit, used)
    return best if best is not None else (None, None)


def _sysctl_int(name: str) -> int | None:
    try:
        out = subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=3, check=False).stdout.strip()
        return int(out)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _windows_memory() -> tuple[int, int] | None:
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):  # type: ignore[attr-defined]
            return None
        return int(st.ullTotalPhys), int(st.ullAvailPhys)
    except Exception:  # noqa: BLE001 - probes must never crash the caller
        return None


def _macos_memory() -> tuple[int | None, int | None]:
    total = _sysctl_int("hw.memsize")
    if total is None:
        try:
            total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except (ValueError, OSError, AttributeError):
            total = None
    avail: int | None = None
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=3, check=False).stdout
        page = 4096
        counts: dict[str, int] = {}
        for line in out.splitlines():
            if "page size of" in line:
                page = int("".join(c for c in line.split("page size of")[1] if c.isdigit()) or 4096)
            elif ":" in line:
                k, _, v = line.partition(":")
                digits = "".join(c for c in v if c.isdigit())
                if digits:
                    counts[k.strip()] = int(digits)
        pages = counts.get("Pages free", 0) + counts.get("Pages inactive", 0) + counts.get("Pages speculative", 0)
        avail = pages * page if pages else None
    except (OSError, ValueError, subprocess.SubprocessError):
        avail = None
    return total, avail


def total_ram_bytes() -> int | None:
    """Physical RAM visible to this process (cgroup limit applied when lower), or None if unknown."""
    total: int | None = None
    if sys.platform.startswith("linux"):
        kb = _meminfo_kb("MemTotal")
        total = kb * 1024 if kb else None
    elif sys.platform == "darwin":
        total = _macos_memory()[0]
    elif sys.platform == "win32":
        w = _windows_memory()
        total = w[0] if w else None
    else:
        try:
            total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except (ValueError, OSError, AttributeError):
            total = None
    limit, _ = cgroup_memory() if sys.platform.startswith("linux") else (None, None)
    if limit is not None:
        total = limit if total is None else min(total, limit)
    return total


def _host_available_bytes() -> int | None:
    """MemAvailable (else MemFree) of the whole machine, in bytes, ignoring any cgroup limit (Linux); None if unknown."""
    kb = _meminfo_kb("MemAvailable")
    if kb is None:
        kb = _meminfo_kb("MemFree")
    return kb * 1024 if kb is not None else None


def cgroup_is_binding() -> bool:
    """True when a cgroup limit's headroom (limit - used) is the SMALLER of the two figures `available_ram_bytes` takes the
    minimum of, i.e. the cgroup (not the machine's free RAM) is what runs out first. A limit at or above the physical RAM
    (docker --memory bigger than the host, a generous systemd MemoryMax) is not binding: the global OOM killer is."""
    if not sys.platform.startswith("linux"):
        return False
    limit, used = cgroup_memory()
    if limit is None or used is None:
        return False
    room = max(0, limit - used)
    host = _host_available_bytes()
    return host is None or room <= host


def available_ram_bytes() -> int | None:
    """RAM this process can still allocate: MemAvailable (Linux), capped by the cgroup limit minus its usage."""
    avail: int | None = None
    if sys.platform.startswith("linux"):
        avail = _host_available_bytes()
        limit, used = cgroup_memory()
        if limit is not None and used is not None:
            room = max(0, limit - used)
            avail = room if avail is None else min(avail, room)
    elif sys.platform == "darwin":
        avail = _macos_memory()[1]
    elif sys.platform == "win32":
        w = _windows_memory()
        avail = w[1] if w else None
    return avail


def usable_cpu_count() -> int:
    """CPUs this process may actually run on (affinity / cgroup quota aware), at least 1."""
    n: int | None = None
    getter = getattr(os, "sched_getaffinity", None)
    if getter is not None:
        try:
            n = len(getter(0))
        except OSError:
            n = None
    if not n:
        n = os.cpu_count() or 1
    quota = _cpu_quota()
    if quota is not None:
        n = min(n, max(1, int(quota + 0.999)))
    return max(1, n)


def _cpu_quota() -> float | None:
    for ver, d in _cgroup_dirs():
        if ver == "v2":
            txt = _read_text(os.path.join(d, "cpu.max"))
            if txt:
                a, _, b = txt.partition(" ")
                if a != "max":
                    try:
                        return int(a) / int(b or 100000)
                    except ValueError:
                        continue
        else:
            q = _read_text(os.path.join(d, "cpu.cfs_quota_us"))
            p = _read_text(os.path.join(d, "cpu.cfs_period_us"))
            try:
                if q is not None and int(q) > 0 and p is not None and int(p) > 0:
                    return int(q) / int(p)
            except ValueError:
                continue
    return None


def free_disk_bytes(path: str | os.PathLike[str]) -> int | None:
    """Free bytes on the filesystem that holds `path` (walks up to the nearest existing parent), or None."""
    p = Path(os.path.abspath(path))
    for cand in [p, *p.parents]:
        try:
            if cand.exists():
                return int(shutil.disk_usage(cand).free)
        except OSError:
            return None
    return None


def is_ram_backed(path: str | os.PathLike[str]) -> bool:
    """True when `path` lives on tmpfs/ramfs (Linux): files there consume RAM, not disk (and count against a cgroup limit)."""
    if not sys.platform.startswith("linux"):
        return False
    text = _read_text("/proc/mounts")
    if not text:
        return False
    p = os.path.realpath(os.path.abspath(path))
    best_len, best_type = -1, ""
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        mnt = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), parts[1])  # /proc/mounts octal escapes (\040, \011, \134...)
        if (p == mnt or p.startswith(mnt.rstrip("/") + "/")) and len(mnt) > best_len:
            best_len, best_type = len(mnt), parts[2]
    return best_type in ("tmpfs", "ramfs")


def accelerator() -> str:
    """'cuda', 'mps' or 'cpu' (torch is imported lazily; without torch the answer is 'cpu')."""
    try:
        import torch
    except Exception:  # noqa: BLE001
        return "cpu"
    try:
        if torch.cuda.is_available():
            return "cuda"
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
    except Exception:  # noqa: BLE001
        pass
    return "cpu"


def is_phone() -> bool:
    """True on a phone or tablet OS (Android, including Termux, or iOS/iPadOS).

    `MINIBRAIN_PHONE=1` / `0` overrides the guess (for a Linux container on a phone or a desktop that looks like one).
    """
    forced = os.environ.get("MINIBRAIN_PHONE", "").strip().lower()
    if forced in ("1", "true", "yes", "on"):
        return True
    if forced in ("0", "false", "no", "off"):
        return False
    if sys.platform in ("android", "ios"):  # Python 3.13+ reports these directly
        return True
    if os.environ.get("TERMUX_VERSION") or (os.environ.get("ANDROID_ROOT") and os.environ.get("ANDROID_DATA")):
        return True
    machine = platform.machine()
    return machine.startswith(("iPhone", "iPad", "iPod"))


@dataclass(frozen=True)
class HardwareInfo:
    total_ram: int | None
    available_ram: int | None
    cpus: int
    accelerator: str
    platform: str


def probe(with_accelerator: bool = True) -> HardwareInfo:
    return HardwareInfo(
        total_ram=total_ram_bytes(),
        available_ram=available_ram_bytes(),
        cpus=usable_cpu_count(),
        accelerator=accelerator() if with_accelerator else "cpu",
        platform=sys.platform,
    )


def fmt_mb(n: float | int | None) -> str:
    return "unknown" if n is None else f"{n / (1024 * 1024):.0f} MB"


if __name__ == "__main__":  # python -m minibrain.hw
    from .cli_common import make_stdio_safe

    make_stdio_safe()
    info = probe()
    print(f"RAM total={fmt_mb(info.total_ram)} available={fmt_mb(info.available_ram)} cpus={info.cpus} "
          f"accelerator={info.accelerator} platform={info.platform}")
