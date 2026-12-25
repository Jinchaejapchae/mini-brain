"""PyTorch training, VAL_BPB evaluation, time-budget loop, grad accumulation, and checkpoint CLI."""

from __future__ import annotations

import collections
import contextlib
import math
import os
import random
import re
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

try:
    import numpy as np
    import torch
    import torch.nn.functional as F
except ModuleNotFoundError as _missing:  # clear message instead of a raw traceback on a fresh machine
    raise SystemExit(
        f"[오류] 필수 패키지 '{_missing.name}' 가 설치되어 있지 않습니다. 설치: pip install numpy torch "
        f"(또는 pip install -e .[torch])\n"
        f"[ERROR] Required package '{_missing.name}' is not installed. Install it with: pip install numpy torch "
        f"(or pip install -e .[torch])"
    ) from None

from . import mem_plan, tiers
from .brand import PRODUCT_NAME
from .bpe import ByteBPETokenizer
from .cli_common import build_arg_parser, cosine_lr, cosine_lr_progress
from .config import ModelConfig, build_config
from .data import encode_stream, load_corpus, split_docs
from .data_prep import CacheIncompleteError, load_cached_dataset
from .model_torch import ModernGPT
from .optim_torch import build_optimizer, can_use_fused_adamw, optimizer_state_floats, set_optimizer_lr
from . import hw, safeio
from .safeio import CheckpointDiskError, atomic_torch_save, exit_for_disk_error

TokenStream = list[int] | np.ndarray

# Checkpoints whose path starts with this prefix are written locally first, then copied to Drive in a background thread.
DRIVE_PREFIX = os.environ.get("MINIBRAIN_DRIVE_PREFIX", "/content/drive/")
COMPILE_MODES = ("default", "reduce-overhead", "max-autotune")


def _clock() -> float:
    return time.monotonic()


def _perf() -> float:
    """Wall clock for TIME_BREAKDOWN_SEC only (separate from `_clock`, which drives the time budget)."""
    return time.perf_counter()


def as_token_array(stream: TokenStream, vocab_size: int) -> np.ndarray:
    """Token stream as a numpy array (uint16 when ids fit, else uint32); arrays pass through unchanged."""
    if isinstance(stream, np.ndarray):
        return stream
    if vocab_size <= 0xFFFF:
        try:
            return np.asarray(stream, dtype=np.uint16)
        except OverflowError:
            pass
    return np.asarray(stream, dtype=np.uint32)


def validate_dropout(dropout: float | None) -> None:
    if dropout is not None and not (0.0 <= float(dropout) < 1.0):
        raise ValueError(f"--dropout must satisfy 0 <= dropout < 1 (got {dropout})")


def assert_same_tokenizer(ckpt_tok: dict[str, Any], data_tok: ByteBPETokenizer, source: str) -> None:
    """Raise if the dataset tokenizer differs from the checkpoint's (token ids would be meaningless)."""
    a = [tuple(int(v) for v in m) for m in ckpt_tok["merges"]]
    b = [tuple(int(v) for v in m) for m in data_tok.to_dict()["merges"]]
    pa, pb = str(ckpt_tok.get("pretok", "legacy")), str(getattr(data_tok, "pretok", "legacy"))  # no key = legacy: old checkpoints stay compatible
    if a != b or pa != pb:
        raise ValueError(
            f"Tokenizer mismatch{'' if pa == pb else f' (pre-tokenizer {pa!r} vs {pb!r})'}: the checkpoint tokenizer ({len(a)} merges) differs from the "
            f"tokenizer of {source} ({len(b)} merges, vocab={data_tok.vocab_size}). Use the data dir the checkpoint was "
            "trained on, or start a fresh run without --load."
        )


def _cpu_compiler_available() -> bool:
    """torch.compile on CPU (inductor) needs a C++ compiler on PATH."""
    import shutil

    return any(shutil.which(c) for c in ("g++", "c++", "clang++", "cl"))


class _EagerFallback:
    """Callable that runs the compiled model; torch.compile is lazy, so a missing/broken compiler only fails at the FIRST
    call. That one failure switches to the eager model (one NOTE line) and the call is repeated; later errors are real.
    Limitation: errors that only appear later (the backward pass of the compiled graph, a recompilation on a new shape) are NOT
    caught here and stop the run; a failure at the first forward call is the common case (missing/broken compiler)."""

    def __init__(self, eager: torch.nn.Module, compiled: torch.nn.Module) -> None:
        self.eager, self.compiled, self.checked = eager, compiled, False

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self.checked:
            return self.compiled(*args, **kwargs)
        try:
            out = self.compiled(*args, **kwargs)
        except Exception as err:  # noqa: BLE001
            print(f"NOTE: torch.compile failed on CPU ({type(err).__name__}); running without it "
                  f"/ [안내] CPU torch.compile 실패, 컴파일 없이 실행합니다", file=sys.stderr, flush=True)
            self.compiled, self.checked = self.eager, True
            return self.eager(*args, **kwargs)
        self.checked = True
        return out


def _wrap_compile(
    raw_model: ModernGPT, device: torch.device, use_compile: bool, mode: str = "default"
) -> tuple[torch.nn.Module, bool]:
    if not use_compile:
        return raw_model, False
    if device.type == "cuda":
        return torch.compile(raw_model, mode=mode), True  # type: ignore[return-value]
    if device.type == "cpu":
        # opt-in (cold compile costs ~20-30 s; measured +15-25% tok/s with bf16 autocast, none with fp32). No compiler or a
        # failing torch.compile call: keep the eager model, one line, never stop the run.
        if not _cpu_compiler_available():
            print("NOTE: --compile on CPU needs a C++ compiler (g++/clang++), none found; running without it "
                  "/ [안내] CPU --compile에는 C++ 컴파일러가 필요한데 없어 컴파일 없이 실행합니다", file=sys.stderr, flush=True)
            return raw_model, False
        try:
            return _EagerFallback(raw_model, torch.compile(raw_model)), True  # type: ignore[return-value]
        except Exception as err:  # noqa: BLE001
            print(f"NOTE: torch.compile failed on CPU ({type(err).__name__}); running without it "
                  f"/ [안내] CPU torch.compile 실패, 컴파일 없이 실행합니다", file=sys.stderr, flush=True)
            return raw_model, False
    print(
        f"[안내] --compile은 CUDA 또는 CPU에서 활성화됩니다 (현재 device={device.type}에서는 건너뜀).",
        file=sys.stderr,
        flush=True,
    )
    return raw_model, False


def resolve_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _cpu_bf16_flags() -> bool:
    """CPU feature flags for bf16 matmul (Intel AMX or AVX512-BF16). Flags alone can lie in VMs/containers."""
    try:
        return bool(torch.cpu._is_amx_tile_supported() or torch.cpu._is_avx512_bf16_supported())
    except Exception:  # noqa: BLE001 - older torch without these probes: stay on fp32
        return False


BF16_MIN_SPEEDUP = 1.3  # measured on AMX: ~2.5x for these matmul shapes; below this bf16 is not worth the casts


BF16_BENCH_MAX_SEC = 4.0  # total wall budget of the micro-benchmark; a slower CPU is "not fast" and stops early


def _bf16_matmul_speedup() -> float:
    """fp32 time / bf16-autocast time for a training-sized matmul (best of 7 each, ~0.15 s on AMX), 1.0 on any error or when
    the whole check would take longer than BF16_BENCH_MAX_SEC (a slow CPU: stop early, the answer is then 'no')."""
    import time

    try:
        g = torch.Generator().manual_seed(0)
        x = torch.randn(512, 512, generator=g)
        w = torch.randn(512, 1408, generator=g)
        deadline = time.perf_counter() + BF16_BENCH_MAX_SEC
        prev_threads = torch.get_num_threads()
        torch.set_num_threads(1)  # one thread: CPU time is then the work done (OpenMP spin-waits would distort it when busy)

        def best(use_bf16: bool) -> float | None:
            res = float("inf")
            for i in range(8):  # the first call is a warm-up
                t0 = time.process_time()  # CPU time, not wall time: a busy machine must not flip the answer
                with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=use_bf16):
                    for _ in range(8):
                        torch.nn.functional.linear(x, w.t())
                if i:
                    res = min(res, time.process_time() - t0)
                if time.perf_counter() > deadline:
                    return None
            return res

        try:
            f32 = best(False)
            # Out of time already: the answer is 'no', so skip the bf16 run (on a CPU without bf16 its kernels can be slow
            # or, on some virtual machines, not run at all).
            b16 = best(True) if f32 is not None else None
        finally:
            torch.set_num_threads(prev_threads)
        if f32 is None or b16 is None:
            return 1.0
        return f32 / max(b16, 1e-9)
    except Exception:  # noqa: BLE001
        return 1.0


_BF16_NATIVE: bool | None = None


def cpu_bf16_native() -> bool:
    """True when bf16 autocast is really faster than fp32 on this CPU: the feature flags say AMX/AVX512-BF16 AND a short
    matmul micro-benchmark (cached per process) confirms >= BF16_MIN_SPEEDUP. Without both, fp32 is kept (phones, old CPUs,
    emulated flags in VMs)."""
    global _BF16_NATIVE
    if _BF16_NATIVE is None:
        _BF16_NATIVE = _cpu_bf16_flags() and _bf16_matmul_speedup() >= BF16_MIN_SPEEDUP
    return _BF16_NATIVE


def _uses_cpu_bf16_tier(tier_profile: Any) -> bool:
    """Only the mid/high tiers (and plugin tiers ranked above low) may switch to bf16 on the CPU; low stays fp32."""
    return tier_profile is not None and int(getattr(tier_profile, "rank", 0)) > 0


def resolve_amp_dtype(amp: str, device: torch.device, tier: bool = False) -> tuple[torch.dtype | None, bool]:
    """Return (autocast_dtype, use_grad_scaler) from CLI --amp flag and device.

    `tier=True` (a mid/high --tier run; never the low tier): `auto` or `bf16` on a CPU with fast bf16 means bf16 autocast (fp32
    master weights); on any other CPU it stays fp32. Without a tier, and under low, nothing changed: `auto` is fp32 on CPU and
    an explicit `bf16` falls back to fp32 with a NOTE."""
    if amp == "none":
        return None, False
    if amp == "auto":
        if device.type == "cuda":
            if torch.cuda.is_bf16_supported():
                return torch.bfloat16, False
            return torch.float16, True
        if tier and device.type == "cpu" and cpu_bf16_native():
            return torch.bfloat16, False
        return None, False
    if amp == "bf16" and tier and device.type == "cpu" and cpu_bf16_native():
        return torch.bfloat16, False  # explicit bf16 under a mid/high tier on a CPU where bf16 is measured faster
    if amp in ("bf16", "fp16"):
        if device.type not in ("cuda", "mps"):
            print(
                f"NOTE: --amp {amp} needs a CUDA or MPS device (this one is {device.type}); falling back to fp32 "
                f"/ [안내] --amp {amp} 는 CUDA 또는 MPS 장치에서만 쓸 수 있어 fp32로 실행합니다 (현재 {device.type})",
                flush=True,
            )
            return None, False
        if amp == "bf16":
            return torch.bfloat16, False
        return torch.float16, device.type == "cuda"
    raise ValueError(f"Unknown --amp mode {amp!r}; choose auto, bf16, fp16, or none")


def save_torch_checkpoint(
    path: Path,
    cfg: ModelConfig,
    tok: ByteBPETokenizer,
    raw_model: ModernGPT,
    optimizer: torch.optim.Optimizer | None = None,
    train_state: dict[str, Any] | None = None,
    final: bool = False,
    last_resort: bool = False,
) -> Path:
    """Atomically save a weights_only=True compatible MiniBrain checkpoint.

    Disk-safe: free space is checked first, the write goes to `<path>.tmp`, and any failure removes the partial temp file
    and keeps the previous checkpoint. A disk failure raises CheckpointDiskError (message is bilingual; `final` picks the
    wording for a must-succeed save vs a skippable periodic one)."""
    out = path.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "config": cfg.to_dict(),
        "tokenizer": tok.to_dict(),
        "weights": raw_model.state_dict(),
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if train_state is not None:
        payload["train_state"] = dict(train_state)
    return atomic_torch_save(payload, out, final=final, last_resort=last_resort)


_OOM_MARKERS = ("out of memory", "not enough memory", "defaultcpuallocator", "cannot allocate memory")  # last: mmap ENOMEM


def _is_oom(exc: BaseException) -> bool:
    return isinstance(exc, MemoryError) or (isinstance(exc, RuntimeError) and any(m in str(exc).lower() for m in _OOM_MARKERS))


def _peek_checkpoint(path: Path, extract: Any) -> Any:
    """`extract(checkpoint_dict)` for the file at `path`, loaded with mmap=True (a big file is not read into RAM; falls back to a
    plain read for old torch / a zip that cannot be mapped). The loaded object is released before returning (on Windows a
    mapped file stays locked until its tensors are collected, which could break a later os.replace of the same path).
    Raises MemoryError when the machine runs out of memory (so callers can treat it as "unknown", not "no"); any other read
    problem propagates as an ordinary exception."""
    ck = None
    try:
        try:
            try:
                ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            except Exception as exc:  # noqa: BLE001 - old torch without mmap / file not mmap-able
                if _is_oom(exc):
                    raise
                ck = torch.load(path, map_location="cpu", weights_only=True)
        except RuntimeError as exc:
            if _is_oom(exc):
                raise MemoryError(str(exc)) from exc
            raise
        return extract(ck)
    finally:
        del ck
        if sys.platform == "win32":
            import gc

            gc.collect()


def _resumable_or_unknown(path: Path) -> bool | None:
    """True / False as `has_resumable_state`; None when the machine ran out of memory while looking (cannot tell)."""
    if not Path(path).is_file():
        return False
    try:
        return bool(_peek_checkpoint(path, lambda ck: isinstance(ck, dict) and ck.get("optimizer") is not None))
    except MemoryError:
        return None
    except Exception:  # noqa: BLE001
        return False


def has_resumable_state(path: Path, on_oom: bool = False) -> bool:
    """True if `path` is a readable checkpoint that holds optimizer state (what `--resume` needs). Uses mmap when available so
    a big file is not read into RAM; any read problem counts as "not resumable". Running out of memory while looking is NOT
    a read problem: it returns `on_oom` (callers that would otherwise replace a user's file pass True to keep it)."""
    r = _resumable_or_unknown(path)
    return on_oom if r is None else r


PREFLIGHT_RAM_UNCERTAINTY_MIN = 64 * 1024 * 1024
WEIGHTS_ONLY_MARKER = "weights_only_fallback"  # key in train_state of every weights-only file this code writes


def is_our_weights_only(path: Path) -> bool:
    """True if `path` is a weights-only checkpoint written by the final-save fallback (marker set, no optimizer state)."""
    try:
        return bool(
            _peek_checkpoint(
                path,
                lambda ck: isinstance(ck, dict) and ck.get("optimizer") is None and (ck.get("train_state") or {}).get(WEIGHTS_ONLY_MARKER) is True,
            )
        )
    except Exception:  # noqa: BLE001 - unreadable / not ours / out of memory: never claim a file is ours, so it is never overwritten
        return False


def weights_only_path(path: Path) -> Path:
    """Sibling used for a weights-only save when `path` holds a resumable checkpoint: `<stem>.weights<suffix>`. A file already
    there that is NOT one of our weights-only files (a user's own file) is never overwritten: `<stem>.weights.1<suffix>`,
    `.2`, ... is used instead."""
    for n in range(0, 50):
        cand = path.with_name(f"{path.stem}.weights{'' if n == 0 else '.' + str(n)}{path.suffix}")
        if not cand.exists() or is_our_weights_only(cand):
            return cand
    return path.with_name(f"{path.stem}.weights.{os.getpid()}{path.suffix}")


EXIT_RESUME_NO_STATE = 3  # --resume given, but the checkpoint is weights-only


class ResumeStateMissingError(ValueError):
    """`--resume` from a checkpoint without optimizer state (.best.pt or a weights-only fallback file)."""

    def __init__(self, load_path: Path) -> None:
        self.load_path = Path(load_path)
        self.unverified = False  # set by _real_resumable: a candidate could not be checked (out of memory)
        real = self._real_resumable()
        self.message = (
            f"[오류] --resume 에는 옵티마이저 상태가 필요한데 {load_path} 에는 없습니다 (.best.pt 또는 공간 부족으로 가중치만 저장된 파일). "
            + (
                f"이어 학습할 수 있는 체크포인트: {real} — 이 경로로 --load 하세요. "
                if real
                else (
                    "메모리가 부족해 이어 학습할 수 있는 체크포인트가 있는지 확인하지 못했습니다. "
                    if self.unverified
                    else "이어 학습할 수 있는 전체 체크포인트가 없습니다. "
                )
            )
            + "이 가중치로 새로 학습하려면 --resume 을 빼세요.\n"
            f"[ERROR] --resume needs optimizer state, but {load_path} has none (a .best.pt, or a weights-only file saved because "
            f"space ran out). "
            + (f"Resumable checkpoint: {real} - use it with --load. " if real else ("Could not check for a resumable checkpoint (out of memory). " if self.unverified else "No resumable full checkpoint was found. ")
            )
            + "Drop --resume to start a new run from these weights."
        )
        super().__init__(self.message)

    def _real_resumable(self) -> Path | None:
        p = self.load_path
        cands = []
        m = re.match(r"^(.*)\.weights(\.\d+)?$", p.stem)
        if m:
            base = m.group(1)
            cands.append(p.with_name(base + p.suffix))
            if base.endswith(".best"):  # `x.best.weights.pt`: the user's own `x.best.pt` first (above), else the real `x.pt`
                cands.append(p.with_name(base[: -len(".best")] + p.suffix))
        if p.stem.endswith(".best"):
            cands.append(p.with_name(p.stem[: -len(".best")] + p.suffix))
        for c in cands:
            r = _resumable_or_unknown(c)
            if r is None:
                self.unverified = True
            elif r:
                return c
        return None


def save_final_checkpoint(
    path: Path,
    cfg: ModelConfig,
    tok: ByteBPETokenizer,
    model: ModernGPT,
    optimizer: torch.optim.Optimizer | None,
    train_state: dict[str, Any] | None,
    writer: Any = None,
) -> tuple[Path, bool]:
    """Final save that must not lose the trained weights. Tries the full checkpoint first; if it does not fit (disk, or RAM on
    a tmpfs target) it frees the optimizer state + gradients and saves WEIGHTS ONLY (config, tokenizer, weights: usable by
    --load / sft / grpo / generation, but NOT `--resume`). Where it goes:
      - a resumable checkpoint already exists at `path` (e.g. a periodic save): the weights-only file is written to the sibling
        `<stem>.weights<suffix>` and the resumable file is left untouched (the space needed is the same either way, since
        the atomic write keeps the old file until os.replace);
      - no resumable file at `path`: the weights-only file takes `path` itself.
    Returns (written path, weights_only). Raises CheckpointDiskError only when even the weights do not fit."""
    save = writer.save if writer is not None else save_torch_checkpoint
    if hw.is_ram_backed(Path(path).parent):
        # training garbage (activations, freed batches) still sits in the heap; on a tmpfs target the checkpoint needs that RAM
        import gc

        gc.collect()
        mem_plan.release_memory()
    try:
        return save(path, cfg, tok, model, optimizer=optimizer, train_state=train_state, final=True), False
    except CheckpointDiskError as full_err:
        if optimizer is None:
            raise
        keep_old = has_resumable_state(path, on_oom=True)  # cannot tell (out of memory): keep the user's file, never replace it
        target = weights_only_path(path) if keep_old else path
        mb = 1024 * 1024
        free_s = "unknown" if full_err.free is None else f"{full_err.free / mb:.1f} MB"
        need_s = "unknown" if full_err.needed is None else f"{full_err.needed / mb:.1f} MB"
        where_ko = (
            f"기존 이어학습 가능 체크포인트 {path} 는 그대로 두고, 가중치만 저장한 파일을 {target} 에 씁니다"
            if keep_old
            else f"가중치만 저장한 파일이 {path} 를 대신합니다 (이 경로에는 이어학습 가능한 파일이 없었습니다)"
        )
        where_en = (
            f"the existing resumable checkpoint {path} is kept and a weights-only file is written to {target}"
            if keep_old
            else f"a weights-only file takes {path} (no resumable file existed there)"
        )
        print(
            f"[경고] 전체 체크포인트(옵티마이저 포함)를 저장할 공간이 부족합니다: {path} (남은 공간 {free_s}, 필요 약 {need_s}). "
            f"{where_ko}. 가중치만 있는 파일은 --resume 으로 이어 학습할 수 없습니다. "
            f"전체 체크포인트를 얻으려면 공간(디스크 또는 RAM)을 확보하거나 --save 를 실제 디스크 경로로 바꿔 다시 실행하세요.\n"
            f"[WARNING] Not enough space for the full checkpoint (with optimizer) at {path} (free {free_s}, need about {need_s}): "
            f"{where_en}. A weights-only file cannot be used with --resume. "
            f"To get a full checkpoint, free up space (disk or RAM) or rerun with --save on a real disk.",
            file=sys.stderr,
            flush=True,
        )
        optimizer.state.clear()  # free ~2x the weights (AdamW) before the smaller write; training is over
        model.zero_grad(set_to_none=True)
        import gc

        gc.collect()
        mem_plan.release_memory()  # give freed heap back to the OS: on tmpfs the file needs that RAM
        marked_state = dict(train_state or {})
        marked_state[WEIGHTS_ONLY_MARKER] = True  # lets a later run tell our fallback file from a user's own `.weights` file
        out = save(target, cfg, tok, model, optimizer=None, train_state=marked_state, final=True, last_resort=True)  # may raise
        resume_hint_ko = f"이어 학습은 {path} 로 하세요" if keep_old else "이어 학습용 전체 체크포인트는 없습니다"
        resume_hint_en = f"resume from {path}" if keep_old else "there is no full checkpoint to resume from"
        print(
            f"CHECKPOINT_SAVED_WEIGHTS_ONLY={out} "
            f"[경고] 공간이 부족해 옵티마이저 상태 없이 가중치만 저장했습니다: {out}. --load / SFT / GRPO / 생성에는 쓸 수 있고 "
            f"--resume 에는 못 씁니다 ({resume_hint_ko}) "
            f"/ WARNING: saved WEIGHTS ONLY (no optimizer state) to {out}: fine for --load, SFT, GRPO and generation, NOT for "
            f"--resume ({resume_hint_en}).",
            flush=True,
        )
        return out, True


def preflight_final_save(save_path: Path, raw_model: ModernGPT) -> None:
    """Before training starts: is there room for the final checkpoint? Full checkpoint fits: silent. Only weights fit: loud
    WARNING (the final save will fall back to weights only, no --resume). Not even weights fit: raise CheckpointDiskError
    now, because training for the whole budget and then failing to save would throw all of it away.

    On a RAM-backed target (tmpfs) the free RAM AT SAVE TIME is estimated, not at the training peak: activations are gone by
    then, so what remains is available RAM now minus the gradients (4 bytes/param, == weights) that stay allocated; a full
    checkpoint is also written while the optimizer state (2x weights) is alive, the weights-only fallback after it is freed."""
    if is_drive_path(save_path):
        return  # staged on local disk first; the stage save does its own check
    out = save_path.resolve()
    weights = safeio.tensor_bytes(raw_model.state_dict())
    ram_now = hw.available_ram_bytes()
    # The prediction is made before training; heap fragmentation and allocator caches make the real figure lower (measured:
    # 520 MB predicted vs 443 MB real after gc + malloc_trim for 86 MB of weights), so keep a safety margin.
    unsure = max(PREFLIGHT_RAM_UNCERTAINTY_MIN, weights)
    ram_w = None if ram_now is None else ram_now - weights - unsure  # weights-only save: grads still held
    ram_full = None if ram_now is None else ram_now - 3 * weights - unsure  # full save: grads + AdamW m, v held
    free_w, ram_backed_w = safeio.effective_free_bytes(out.parent, ram_w, last_resort=True)
    free_full, ram_backed = safeio.effective_free_bytes(out.parent, ram_full)  # label and number come from this same call
    if free_w is None:
        return
    need_full = safeio.needed_bytes_for(weights * 3)  # weights + AdamW m, v
    need_w = safeio.needed_bytes_for(weights)
    # on RAM-backed targets the estimate stays uncertain: a full save that fits only barely is reported as TIGHT too
    comfortable = need_full * (1.15 if ram_backed else 1.0)
    if free_full is not None and free_full >= comfortable:
        return
    if free_w >= need_w:
        mb = 1024 * 1024
        where_ko = "RAM(tmpfs)" if ram_backed else "디스크"
        where_en = "RAM (tmpfs)" if ram_backed else "disk"
        shown = free_full if free_full is not None else free_w
        if free_full is None:
            where_ko, where_en = ("RAM(tmpfs)", "RAM (tmpfs)") if ram_backed_w else ("디스크", "disk")
        print(
            f"WARNING_FINAL_CHECKPOINT_TIGHT={out} free={shown / mb:.1f}MB full_needs={need_full / mb:.1f}MB weights_only_needs={need_w / mb:.1f}MB "
            f"[경고] {where_ko} 여유({shown / mb:.1f} MB)가 전체 체크포인트({need_full / mb:.1f} MB)에는 부족하고 가중치만({need_w / mb:.1f} MB)은 들어갑니다. "
            f"학습 끝에 옵티마이저 없이 가중치만 저장되며(이어학습 가능한 파일이 이미 있으면 그 옆 .weights 파일로) --resume 은 못 합니다 "
            f"/ WARNING: free {where_en} ({shown / mb:.1f} MB) fits weights only ({need_w / mb:.1f} MB), not the full checkpoint "
            f"({need_full / mb:.1f} MB): the final save will drop the optimizer state (no --resume). Free some space to get the full file.",
            flush=True,
        )
        return
    raise CheckpointDiskError(safeio.checkpoint_disk_message(out, free_w, need_w, True, ram_backed=ram_backed_w, phase="preflight"), out, free_w, need_w)


def is_drive_path(path: Path) -> bool:
    return os.fspath(path).startswith(DRIVE_PREFIX) or os.fspath(Path(os.path.abspath(path))).startswith(DRIVE_PREFIX)


def _stage_dir() -> str:
    override = os.environ.get("MINIBRAIN_STAGE_DIR")
    if override:
        return override
    return "/content" if os.path.isdir("/content") else tempfile.gettempdir()


MAX_CONSECUTIVE_COPY_FAILURES = 3


class AsyncCheckpointWriter:
    """Checkpoint saver. Normal paths: plain atomic `save_torch_checkpoint`. Drive paths (DRIVE_PREFIX): write the file
    to a local staging dir first (fast, synchronous), then queue a copy to Drive for ONE background FIFO worker (one file
    at a time, temp name + `os.replace`, so the Drive file is always the old or the complete new checkpoint). `save()` never
    waits for earlier copies. A queued copy is dropped (and its stage file deleted) when a newer one for the same
    destination is queued. `wait()` drains the queue and re-raises failed copies. A failed copy logs to stderr at once and
    keeps its stage file (the only good copy), but only the newest one per destination. After
    MAX_CONSECUTIVE_COPY_FAILURES failures in a row `save()` raises so training stops instead of filling the local disk."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._queue: collections.deque[tuple[Path, Path]] = collections.deque()
        self._worker: threading.Thread | None = None
        self._fatal: list[str] = []  # internal worker errors (always raised by wait())
        self._recovered: list[str] = []  # destinations whose earlier failed copy was later superseded by a success
        self._failed: dict[Path, tuple[Path, str]] = {}  # dest -> (newest kept stage file, error) of a standing failure
        self._consecutive_failures = 0
        self._active = 0  # 1 while the worker is copying a job it has already taken off the queue

    @staticmethod
    def _unlink(p: Path) -> None:
        try:
            p.unlink()
        except OSError:
            pass

    def pending_count(self) -> int:
        with self._lock:
            # a started-but-not-yet-scheduled worker has taken nothing yet: its job is still in the queue (counting the worker
            # too reported 2 for a single copy right after save())
            return len(self._queue) + self._active

    def _start_worker_locked(self) -> None:
        self._worker = threading.Thread(target=self._run, name="ckpt-drive-copy")  # non-daemon: finishes at exit
        self._worker.start()

    def _run(self) -> None:
        try:
            while True:
                with self._lock:
                    if not self._queue:
                        # Idle exit: clear `_worker` in the SAME locked block as the emptiness check, so a concurrent
                        # save() either enqueued before (we see it) or sees `_worker is None` and starts a new worker.
                        self._worker = None
                        return
                    stage, dest = self._queue.popleft()
                    self._active = 1
                try:
                    self._copy(stage, dest)
                except BaseException as e:  # noqa: BLE001 - never let the worker die with jobs queued
                    with self._lock:
                        self._fatal.append(f"{dest} (worker error {e!r}); local copy kept at {stage}")
                finally:
                    with self._lock:
                        self._active = 0
        finally:
            # Only abnormal exits get here with work left (the normal idle exit already cleared `_worker`).
            with self._lock:
                if self._worker is threading.current_thread():
                    self._worker = None
                if self._queue and self._worker is None:
                    try:
                        self._start_worker_locked()  # keep draining instead of dropping jobs
                    except BaseException as e:  # noqa: BLE001
                        dropped = ", ".join(f"{d} (local copy kept at {st})" for st, d in self._queue)
                        self._fatal.append(f"copy worker died and could not restart ({e!r}); dropped: {dropped}")
                        self._queue.clear()

    def wait(self) -> None:
        """Drain the queue. Raises only for problems that still stand: a destination whose NEWEST copy failed (its stage
        file is kept), or an internal worker error. Failures that a later copy to the same destination recovered from are
        reported as a one-line warning."""
        while True:
            with self._lock:
                t = self._worker
            if t is None:
                break
            t.join()
            if not t.is_alive():
                with self._lock:
                    if self._worker is t:
                        self._worker = None
        with self._lock:
            fatal, self._fatal = self._fatal, []
            recovered, self._recovered = self._recovered, []
            standing = [f"{d} ({m}); the complete local copy is kept at {st}" for d, (st, m) in self._failed.items()]
        if recovered:
            with contextlib.suppress(Exception):
                print(
                    f"[경고] Drive 복사 {len(recovered)}회 실패 후 복구됨 / {len(recovered)} Drive copy failure(s) recovered "
                    f"by a later copy: {', '.join(sorted(set(recovered)))}",
                    file=sys.stderr,
                    flush=True,
                )
        if fatal or standing:
            raise RuntimeError("background checkpoint copy to Drive failed: " + "; ".join(fatal + standing))

    def _copy(self, stage: Path, dest: Path) -> None:
        tmp = dest.with_name(f"{dest.name}.tmp")
        try:
            shutil.copyfile(stage, tmp)
            os.replace(tmp, dest)
        except BaseException as e:  # noqa: BLE001 - logged now, re-raised by wait() if it is still the newest copy
            msg = repr(e)
            with contextlib.suppress(Exception):  # e.g. BrokenPipeError after a notebook interrupt: must not kill the worker
                print(
                    f"[오류] Drive 체크포인트 복사 실패 / checkpoint copy to Drive FAILED: {dest} ({msg}); "
                    f"the complete local copy is kept at {stage}",
                    file=sys.stderr,
                    flush=True,
                )
            with self._lock:
                self._consecutive_failures += 1
                older = self._failed.get(dest)
                self._failed[dest] = (stage, msg)
            if older is not None and older[0] != stage:
                self._unlink(older[0])  # keep only the newest failed stage file per destination
            self._unlink(tmp)
            return
        self._unlink(stage)
        with self._lock:
            self._consecutive_failures = 0
            stale = self._failed.pop(dest, None)
            if stale is not None:
                self._recovered.append(str(dest))
        if stale is not None:
            self._unlink(stale[0])  # a newer checkpoint reached Drive: the old failed copy is obsolete

    def save(
        self,
        path: Path,
        cfg: ModelConfig,
        tok: ByteBPETokenizer,
        raw_model: ModernGPT,
        optimizer: torch.optim.Optimizer | None = None,
        train_state: dict[str, Any] | None = None,
        final: bool = False,
        last_resort: bool = False,
    ) -> Path:
        if not is_drive_path(path):
            return save_torch_checkpoint(
                path, cfg, tok, raw_model, optimizer=optimizer, train_state=train_state, final=final, last_resort=last_resort
            )
        with self._lock:
            if self._consecutive_failures >= MAX_CONSECUTIVE_COPY_FAILURES:
                kept = ", ".join(f"{d} <- {st}" for d, (st, _) in self._failed.items())
                raise RuntimeError(
                    f"[오류] Drive 체크포인트 복사가 연속 {self._consecutive_failures}번 실패해 학습을 중단합니다 "
                    f"(Drive 용량/연결 확인; 로컬 사본은 보존됨) / checkpoint copy to Drive failed "
                    f"{self._consecutive_failures} times in a row; stopping training. Destination <- kept local file: {kept}"
                )
        dest = Path(os.path.abspath(path))
        stage_dir = Path(_stage_dir())
        stage_dir.mkdir(parents=True, exist_ok=True)
        fd, stage_name = tempfile.mkstemp(prefix=f"{dest.name}.", suffix=".stage", dir=stage_dir)
        os.close(fd)
        stage = Path(stage_name)
        try:
            # local, synchronous; a full local disk raises CheckpointDiskError here (no partial .tmp, no empty stage file)
            save_torch_checkpoint(
                stage, cfg, tok, raw_model, optimizer=optimizer, train_state=train_state, final=final, last_resort=last_resort
            )
        except BaseException:
            self._unlink(stage)
            raise
        dest.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            for old_stage, old_dest in [j for j in self._queue if j[1] == dest]:  # superseded by this newer copy
                self._queue.remove((old_stage, old_dest))
                self._unlink(old_stage)
            self._queue.append((stage, dest))
            if self._worker is None:
                self._start_worker_locked()
        return dest


def byte_len_lut(tok: ByteBPETokenizer, min_size: int = 0) -> np.ndarray:
    n = max(int(tok.vocab_size), int(min_size))
    return np.fromiter((tok.token_byte_len(i) for i in range(n)), dtype=np.int64, count=n)


def val_target_bytes(tok: ByteBPETokenizer, val_stream: TokenStream, max_val_tokens: int = 0) -> int:
    """Total byte length of the eval targets (tokens 1..val_limit): identical to summing `tok.total_byte_len` per window."""
    val_limit = len(val_stream) - 1
    if max_val_tokens > 0:
        val_limit = min(val_limit, max_val_tokens)
    if val_limit <= 0:
        return 0
    ids = np.asarray(val_stream[1 : val_limit + 1])
    return int(byte_len_lut(tok, int(ids.max()) + 1)[ids].sum())


@torch.no_grad()
def evaluate_torch(
    model: ModernGPT,
    val_stream: TokenStream,
    tok: ByteBPETokenizer,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
    max_val_tokens: int = 0,
    eval_batch_size: int = 32,
    val_bytes: int | None = None,
) -> tuple[float, float]:
    """Mean val loss and VAL_BPB. Full `block_size` windows run `eval_batch_size` at a time; the trailing partial window
    runs alone (same windows/targets as one-window-per-forward). `val_bytes` = precomputed `val_target_bytes(...)`."""
    was_training = model.training
    model.eval()
    block_size = model.cfg.block_size
    total_nats = 0.0
    total_tokens = 0
    total_bytes = 0

    val_limit = len(val_stream) - 1
    if max_val_tokens > 0:
        val_limit = min(val_limit, max_val_tokens)

    if val_limit > 0:
        ids = np.asarray(val_stream[: val_limit + 1])
        bs = max(1, int(eval_batch_size))
        n_full = val_limit // block_size

        def window_nats(x_np: np.ndarray, y_np: np.ndarray) -> float:
            x = torch.from_numpy(x_np.astype(np.int64)).to(device)
            y = torch.from_numpy(y_np.astype(np.int64)).to(device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits, _ = model(x)
            loss_sum = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
            return float(loss_sum.item())

        for b0 in range(0, n_full, bs):
            b1 = min(b0 + bs, n_full)
            lo, hi = b0 * block_size, b1 * block_size
            total_nats += window_nats(ids[lo:hi].reshape(b1 - b0, block_size), ids[lo + 1 : hi + 1].reshape(b1 - b0, block_size))
        tail = n_full * block_size
        if val_limit > tail:  # final partial window, run on its own
            total_nats += window_nats(ids[tail:val_limit][None, :], ids[tail + 1 : val_limit + 1][None, :])
        total_tokens = val_limit
        total_bytes = val_bytes if val_bytes is not None else int(byte_len_lut(tok, int(ids[1:].max()) + 1)[ids[1:]].sum())

    if was_training:
        model.train()
    mean_loss = total_nats / max(1, total_tokens)
    val_bpb = total_nats / (math.log(2.0) * max(1, total_bytes))
    return mean_loss, val_bpb


NONFINITE_PRINT_FIRST = 5
NONFINITE_PRINT_EVERY = 50


def _scale_snapshot(scaler: torch.amp.GradScaler) -> torch.Tensor:
    """Current GradScaler scale as a tensor copy (no host sync; update() rewrites the scale in place)."""
    getter = getattr(scaler, "_get_scale_async", None)
    if getter is not None:
        return getter().detach().clone()
    return torch.tensor(float(scaler.get_scale()))


def _amp_optimizer_step(scaler: torch.amp.GradScaler, optimizer: torch.optim.Optimizer, params: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """unscale -> clip -> scaler.step -> update. Returns (grad_norm, skipped) tensors; skipped is 1 when the scaler
    dropped the step (scale decreased after update), without a host sync."""
    scaler.unscale_(optimizer)
    grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
    before = _scale_snapshot(scaler)
    scaler.step(optimizer)
    scaler.update()
    skipped = (_scale_snapshot(scaler) < before).to(torch.int64)
    return grad_norm, skipped


def _skip_nonfinite_step(optimizer: torch.optim.Optimizer, scaler: torch.amp.GradScaler | None) -> None:
    """Drop this step: no optimizer step, grads cleared. The GradScaler is deliberately left alone (no unscale_/update):
    a non-finite *loss* is a forward-pass overflow/data problem that a smaller loss scale does not fix, and not touching
    the scaler leaves no "unscale_ already called" state behind for the next step. (Inf grads under a finite loss are
    the scaler's own business and go through `_amp_optimizer_step`.)"""
    del scaler  # kept in the signature for call-site symmetry
    optimizer.zero_grad(set_to_none=True)


def _sample_batch(
    stream: TokenStream,
    batch_size: int,
    block_size: int,
    rng: random.Random,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random (x, y) windows. Window starts come from `rng.randint` exactly as before (reproducible/resumable); the
    gather is one numpy fancy-index of `block_size + 1` tokens per window, split into x (first block) and y (shifted)."""
    arr = stream if isinstance(stream, np.ndarray) else np.asarray(stream)
    max_start = len(arr) - block_size - 1
    if max_start <= 0:
        eff_len = len(arr) - 1
        x_row = torch.from_numpy(arr[:eff_len].astype(np.int64))
        y_row = torch.from_numpy(arr[1 : eff_len + 1].astype(np.int64))
        return x_row.repeat(batch_size, 1).to(device), y_row.repeat(batch_size, 1).to(device)
    starts = np.fromiter((rng.randint(0, max_start) for _ in range(batch_size)), dtype=np.int64, count=batch_size)
    idx = starts[:, None] + np.arange(block_size + 1, dtype=np.int64)[None, :]
    win = torch.from_numpy(arr[idx].astype(np.int64))  # (B, block+1) single gather; int64 first (uint16 indexing needs torch>=2.3; GradScaler("cuda") too)
    if device.type == "cuda":
        win = win.pin_memory().to(device, non_blocking=True)
    else:
        win = win.to(device)
    return win[:, :-1].contiguous(), win[:, 1:].contiguous()


def generate_samples_torch(
    model: ModernGPT,
    tok: ByteBPETokenizer,
    device: torch.device,
    prompt: str = "[트랜스포머 구조]",
    n_samples: int = 2,
    max_new_tokens: int = 64,
    temperature: float = 0.7,
    top_k: int = 40,
    kv_cache: bool = False,
) -> list[str]:
    prefix = tok.encode(prompt, add_bos=True, add_eos=False)
    if len(prefix) > model.cfg.block_size - 1:
        prefix = prefix[-(model.cfg.block_size - 1) :]
    out: list[str] = []
    for _ in range(n_samples):
        idx = torch.tensor([prefix], dtype=torch.long, device=device)
        gen = model.generate(
            idx,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            eos_id=tok.bos_id,
            use_cache=kv_cache,
        )
        out.append(tok.decode(gen[0].tolist()))
    return out


def _prepare_streams(
    data_dir: Path | None,
    corpus_path: Path | None,
    vocab_size: int,
    seed: int,
    preloaded: tuple[ByteBPETokenizer, TokenStream, TokenStream] | None,
) -> tuple[ByteBPETokenizer, TokenStream, TokenStream]:
    if preloaded is not None:
        return preloaded
    if data_dir is not None:
        tok, train_stream, val_stream, _ = load_cached_dataset(data_dir, as_numpy=True)
        return tok, train_stream, val_stream
    docs = load_corpus(corpus_path)
    train_docs, val_docs = split_docs(docs, seed=seed)
    tok = ByteBPETokenizer.train("\n".join(train_docs), vocab_size=vocab_size)
    train_stream, _ = encode_stream(train_docs, tok)
    val_stream, _ = encode_stream(val_docs, tok)
    return tok, train_stream, val_stream


def run_training_torch(
    preset: str = "micro",
    norm: str = "rms",
    pos: str = "rope",
    mlp: str = "swiglu",
    attn: str = "gqa",
    sda_groups: int = 4,
    n_experts: int = 4,
    moe_top_k: int = 2,
    moe_aux_coef: float = 0.01,
    n_kv_head: int | None = None,
    vocab_size: int = 512,
    optim_name: str = "adamw",
    steps: int = 80,
    time_budget: float = 0.0,
    batch_size: int = 8,
    grad_accum: int = 1,
    lr: float = 3e-3,
    seed: int = 42,
    device_str: str = "auto",
    corpus_path: Path | None = None,
    data_dir: Path | None = None,
    load_path: Path | None = None,
    preloaded: tuple[ByteBPETokenizer, TokenStream, TokenStream] | None = None,
    prompt: str = "[트랜스포머 구조]",
    temp: float = 0.7,
    top_k: int = 40,
    max_new_tokens: int = 64,
    amp: str = "auto",
    use_compile: bool = False,
    save_path: Path | None = None,
    save_every: int = 0,
    eval_every: int = 0,
    resume: bool = False,
    max_val_tokens: int = 0,
    dropout: float | None = None,
    weight_decay: float = 0.01,
    verbose: bool = False,
    eval_batch_size: int = 32,
    compile_mode: str = "default",
    max_nonfinite_skips: int = 20,
    early_stop_evals: int = 0,
    early_stop_min_delta: float = 0.002,
    skip_memory_check: bool = False,
    skip_disk_check: bool = False,
    kv_cache: bool = False,
    tier_profile: Any = None,
    warmup_ratio: float = 0.1,
    min_lr_ratio: float = 0.1,
) -> dict[str, Any]:
    validate_dropout(dropout)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    device = resolve_device(device_str)
    grad_accum = max(1, int(grad_accum))
    amp_dtype, use_scaler = resolve_amp_dtype(amp, device, tier=_uses_cpu_bf16_tier(tier_profile))

    ckpt: dict[str, Any] | None = None
    if load_path is not None:
        ckpt = torch.load(load_path.resolve(), map_location="cpu", weights_only=True)  # cpu: never hold weights twice on a GPU
        if resume and ckpt.get("optimizer") is None:
            raise ResumeStateMissingError(load_path)
        tok = ByteBPETokenizer.from_dict(ckpt["tokenizer"])
        cfg = ModelConfig.from_dict(ckpt["config"])
        if dropout is not None:
            cfg.dropout = float(dropout)  # explicit override (incl. 0.0); None keeps the checkpoint's (old ckpts: 0.0)
        raw_model = ModernGPT(cfg).to(device)
        raw_model.load_state_dict(ckpt.pop("weights"))  # popped: the copy in the checkpoint dict is freed right away
        if not resume:
            ckpt.pop("optimizer", None)  # not needed without --resume (frees 2x the weights for AdamW checkpoints)
        if preloaded is not None:
            data_tok, train_stream, val_stream = preloaded
            assert_same_tokenizer(ckpt["tokenizer"], data_tok, "the preloaded data")
        elif data_dir is not None:
            data_tok, train_stream, val_stream, _ = load_cached_dataset(data_dir, as_numpy=True)
            assert_same_tokenizer(ckpt["tokenizer"], data_tok, f"--data-dir {data_dir}")
        else:
            docs = load_corpus(corpus_path)
            train_docs, val_docs = split_docs(docs, seed=seed)
            train_stream, _ = encode_stream(train_docs, tok)
            val_stream, _ = encode_stream(val_docs, tok)
    else:
        tok, train_stream, val_stream = _prepare_streams(
            data_dir=data_dir,
            corpus_path=corpus_path,
            vocab_size=vocab_size,
            seed=seed,
            preloaded=preloaded,
        )
        cfg = build_config(
            preset=preset,
            vocab_size=tok.vocab_size,
            norm=norm,  # type: ignore[arg-type]
            pos=pos,  # type: ignore[arg-type]
            mlp=mlp,  # type: ignore[arg-type]
            attn=attn,  # type: ignore[arg-type]
            sda_groups=sda_groups,
            n_experts=n_experts,
            moe_top_k=moe_top_k,
            moe_aux_coef=moe_aux_coef,
            n_kv_head=n_kv_head,
            dropout=0.0 if dropout is None else float(dropout),
        )
        raw_model = ModernGPT(cfg).to(device)

    train_stream = as_token_array(train_stream, tok.vocab_size)
    val_stream = as_token_array(val_stream, tok.vocab_size)
    val_bytes = val_target_bytes(tok, val_stream, max_val_tokens)  # val stream is fixed for the run: count bytes once

    amp_label = str(amp_dtype).replace("torch.", "") if amp_dtype is not None else "fp32"
    param_count = raw_model.count_parameters()
    tiers.report_model(
        tier_profile, cfg, param_count, tok.vocab_size,
        source="load" if load_path is not None else "data-dir" if data_dir is not None else "corpus" if corpus_path is not None else "builtin",
    )
    if device.type in ("cpu", "mps"):  # pre-flight RAM check before grads / optimizer state / activations are allocated
        plan = mem_plan.plan_batch(
            cfg,
            param_count,
            batch_size,
            grad_accum,
            eval_batch_size,
            # weights are already allocated (part of the estimate); on --resume the checkpoint's optimizer state is still in
            # `ckpt` (freed right after it is restored, before training allocates anything), so it must not count as taken
            held_bytes=4 * param_count + (safeio.tensor_bytes(ckpt) if ckpt is not None else 0),
            preset=None if load_path is not None else preset,
            stage="pretrain",
            skip=skip_memory_check,
            bf16=amp_dtype == torch.bfloat16 and device.type == "cpu",
            state_floats_per_param=optimizer_state_floats(optim_name),
        )
        if plan.changed:
            print(plan.note, flush=True)
            batch_size, grad_accum, eval_batch_size = plan.batch, plan.grad_accum, plan.eval_batch
    if save_path is not None and not skip_disk_check:
        preflight_final_save(save_path, raw_model)  # stop NOW if even the weights could not be saved later
    if verbose:
        print(
            f"{PRODUCT_NAME} PyTorch | device={device} | amp={amp_label} | preset={preset} | params={param_count:,} "
            f"| vocab={tok.vocab_size} | attn={cfg.attn} | norm={cfg.norm} | pos={cfg.pos} | mlp={cfg.mlp} "
            f"| kv_heads={cfg.n_kv_head}/{cfg.n_head} | optim={optim_name} | grad_accum={grad_accum} "
            f"| dropout={cfg.dropout} | weight_decay={weight_decay}",
            flush=True,
        )

    # TIME_BREAKDOWN_SEC accounting (this function only; main()'s final --save is excluded). Plain perf_counter with
    # no extra torch.cuda.synchronize(): each step ends with one host sync (`torch.stack([...losses, grad_norm]).tolist()`),
    # so step/data timings are accurate without adding any extra per-step sync. (With a GradScaler and a non-fused
    # optimizer such as Muon, `scaler.step` adds one more sync internally.)
    perf_run0 = _perf()
    eval_sec = 0.0
    eval_calls = 0
    data_sec = 0.0
    step_sec = 0.0
    save_sec = 0.0

    def timed_eval() -> tuple[float, float]:
        nonlocal eval_sec, eval_calls
        e0 = _perf()
        out = evaluate_torch(
            raw_model,
            val_stream,
            tok,
            device,
            amp_dtype=amp_dtype,
            max_val_tokens=max_val_tokens,
            eval_batch_size=eval_batch_size,
            val_bytes=val_bytes,
        )
        eval_sec += _perf() - e0
        eval_calls += 1
        return out

    init_val_loss, init_val_bpb = timed_eval()
    before_samples = generate_samples_torch(
        raw_model,
        tok,
        device,
        prompt=prompt,
        n_samples=2,
        max_new_tokens=max_new_tokens,
        temperature=temp,
        top_k=top_k,
        kv_cache=kv_cache,
    )

    optimizer = build_optimizer(raw_model, optim_name=optim_name, lr=lr, weight_decay=weight_decay)

    start_step = 0
    tokens_seen_total = 0
    elapsed_offset = 0.0
    best_val_bpb = init_val_bpb
    best_step = 0
    evals_since_best = 0
    es_ref = best_val_bpb  # early-stop reference: best val BPB at the last counter reset
    if ckpt is not None and resume:
        train_state = ckpt.get("train_state") or {}
        start_step = int(train_state.get("step_idx", 0))
        tokens_seen_total = int(train_state.get("tokens_seen", 0))
        best_val_bpb = float(train_state.get("best_val_bpb", init_val_bpb))
        best_step = int(train_state.get("best_step", -1))  # -1: older checkpoint, the step of the best eval is unknown
        evals_since_best = int(train_state.get("evals_since_best", 0))
        es_ref = float(train_state.get("early_stop_ref", best_val_bpb))  # older checkpoints: current best
        elapsed_offset = max(0.0, float(train_state.get("elapsed_train_sec", 0.0)))
        saved_rng = train_state.get("data_rng_state")
        if saved_rng is not None:
            rng.setstate((int(saved_rng[0]), tuple(int(v) for v in saved_rng[1]), saved_rng[2]))
        else:
            print(
                "NOTE: checkpoint has no data_rng_state (older version); data order restarts from the seed "
                "/ [안내] 체크포인트에 data_rng_state가 없습니다(구버전). 데이터 순서가 시드의 처음부터 다시 시작됩니다.",
                flush=True,
            )
        saved_torch_rng = train_state.get("torch_rng_state")
        if saved_torch_rng is not None:
            torch.set_rng_state(saved_torch_rng.cpu())
        saved_cuda_rng = train_state.get("cuda_rng_state")
        if saved_cuda_rng is not None and device.type == "cuda" and isinstance(saved_cuda_rng, torch.Tensor):
            torch.cuda.set_rng_state(saved_cuda_rng.cpu(), device)
        ckpt_opt = ckpt.get("optimizer")
        if ckpt_opt is not None and train_state.get("optim_name", optim_name) == optim_name:
            fresh_wd = [float(g["weight_decay"]) for g in optimizer.param_groups]
            optimizer.load_state_dict(ckpt_opt)
            # NOTE: load_state_dict overwrites the group hyper-parameters with the saved ones, including AdamW's `fused`
            # flag. We keep the checkpoint's flag (an old/CPU checkpoint resumes unfused, matching its CPU step counters).
            # Forcing fused ON for such a checkpoint is the risky direction, so we never do it. Forcing it OFF is safe:
            # do that when this device has no fused kernel (e.g. a fused CUDA checkpoint resumed on CPU/MPS).
            if not can_use_fused_adamw(p for g in optimizer.param_groups for p in g["params"]):
                for g in optimizer.param_groups:
                    if "fused" in g:
                        g["fused"] = False
            # load_state_dict restores the saved weight_decay; re-apply the requested one (no-decay groups stay 0).
            if len(fresh_wd) == len(optimizer.param_groups):
                for g, wd in zip(optimizer.param_groups, fresh_wd):
                    g["weight_decay"] = wd
        del ckpt_opt
        ckpt.pop("optimizer", None)  # restored: free the checkpoint's copy of the optimizer state

    train_model, compiled = _wrap_compile(
        raw_model, device, use_compile, **({} if compile_mode == "default" else {"mode": compile_mode})
    )

    scaler = torch.amp.GradScaler("cuda", enabled=True) if use_scaler else None
    if scaler is not None and ckpt is not None and resume:
        saved_scaler = (ckpt.get("train_state") or {}).get("scaler_state")
        if saved_scaler:  # keep the calibrated loss scale: avoids a burst of skipped steps after every resume
            scaler.load_state_dict(saved_scaler)
    writer = AsyncCheckpointWriter()
    best_path: Path | None = None
    if save_path is not None:
        resolved_save = save_path.resolve()
        best_path = resolved_save.with_name(f"{resolved_save.stem}.best{resolved_save.suffix}")

    raw_model.train()
    tokens_seen_session = 0
    step_logs: list[tuple[int, float]] = []
    eval_logs: list[tuple[int, float, float]] = []
    use_budget = time_budget > 0.0 and steps > 0
    resume_budget_exhausted = bool(use_budget and ckpt is not None and resume and elapsed_offset >= time_budget)
    if resume_budget_exhausted:
        print(
            f"RESUME_BUDGET_EXHAUSTED=1 (stored elapsed {elapsed_offset:.1f}s >= --time-budget {time_budget:g}s; "
            "skipping training, running final eval/save only). "
            f"[안내] 이어서 학습하려면 --time-budget을 늘리세요. 처음부터 다시 하려면 체크포인트({load_path})를 삭제하거나 --resume을 빼세요. "
            f"/ Hint: raise --time-budget to continue training, or delete the checkpoint ({load_path}) / drop --resume to start fresh.",
            flush=True,
        )
    if early_stop_evals > 0 and eval_every <= 0:
        print("WARNING: --early-stop-evals has no effect without --eval-every > 0 / --eval-every가 0이면 조기 종료가 동작하지 않습니다", flush=True)
    resume_early_stopped = bool(ckpt is not None and resume and early_stop_evals > 0 and evals_since_best >= early_stop_evals)
    if resume_early_stopped:
        shown_step = "unknown" if best_step < 0 else str(best_step)
        print(
            f"EARLY_STOPPED_ALREADY=1 (stored evals_since_best {evals_since_best} >= --early-stop-evals {early_stop_evals}; "
            f"best {best_val_bpb:.4f} at step {shown_step}; no training, no checkpoint written). "
            "[안내] 이 체크포인트는 이미 조기 종료되었습니다. 계속 학습하려면 --early-stop-evals 0 또는 더 큰 값을 주세요. "
            f"최고 성능 가중치는 .best.pt를 사용하세요. / Hint: pass --early-stop-evals 0 (or a larger value) to keep training, "
            "or use the .best.pt weights.",
            flush=True,
        )
    excluded = 0.0  # eval/save/compile-warmup wall time that must not consume the schedule's budget
    compile_warmup_sec = 0.0

    def sched_elapsed() -> float:
        return elapsed_offset + max(0.0, _clock() - t0 - excluded)

    def train_state(elapsed: float | None = None) -> dict[str, Any]:
        return {
            "step_idx": step_idx,
            "tokens_seen": tokens_seen_total + tokens_seen_session,
            "best_val_bpb": best_val_bpb,
            "optim_name": optim_name,
            "elapsed_train_sec": sched_elapsed() if elapsed is None else elapsed,
            "time_budget": float(time_budget) if use_budget else 0.0,
            "best_step": best_step,
            "evals_since_best": evals_since_best,
            "early_stop_ref": es_ref,
            "data_rng_state": rng.getstate(),
            "torch_rng_state": torch.get_rng_state(),
            **({"cuda_rng_state": torch.cuda.get_rng_state(device)} if device.type == "cuda" else {}),
            **({"scaler_state": scaler.state_dict()} if scaler is not None else {}),
        }

    step_idx = start_step
    steps_run_session = 0
    total_lbl = "budget" if use_budget else str(steps)
    log_every = 10 if (not use_budget and steps > 20) else max(1, steps // 4)
    nonfinite_total = 0
    nonfinite_consec = 0
    nonfinite_stopped = False
    early_stopped = False
    amp_skipped_dev = torch.zeros((), dtype=torch.int64, device=device)
    last_grad_norm: torch.Tensor | None = None
    save_pending = False
    oom_retries = 0
    skipped_saves = 0

    def guarded_save(path: Path, **kw: Any) -> Path | None:
        """Periodic/best save: a full disk skips this save (WARNING CHECKPOINT_SKIPPED_DISK=...) and training goes on."""
        nonlocal skipped_saves
        try:
            return writer.save(path, cfg, tok, raw_model, **kw)
        except CheckpointDiskError as err:
            skipped_saves += 1
            print(f"{err.message} (count={skipped_saves})", flush=True)  # message starts with CHECKPOINT_SKIPPED_DISK=<path>
            return None

    try:
        t0 = _clock()
        while True:
            if resume_budget_exhausted or resume_early_stopped:
                break
            if use_budget:
                elapsed_now = sched_elapsed()
                if steps_run_session > 0 and elapsed_now >= time_budget:
                    break
                lr_t = cosine_lr_progress(elapsed_now / time_budget, lr, min_lr_ratio, warmup_ratio)
            else:
                if step_idx >= steps:
                    break
                lr_t = cosine_lr(step_idx, max(1, steps), lr, min_lr_ratio, warmup_ratio)

            step_t0 = _clock()
            perf_step0 = _perf()
            step_data_sec = 0.0
            set_optimizer_lr(optimizer, lr_t)
            optimizer.zero_grad(set_to_none=True)
            while True:  # retried only after a real out-of-memory error (batch halved, grad_accum doubled)
                micro_losses: list[torch.Tensor] = []
                step_tokens = 0
                oom_exc: BaseException | None = None
                try:
                    for _ in range(grad_accum):
                        d0 = _perf()
                        x, y = _sample_batch(train_stream, batch_size, cfg.block_size, rng, device)
                        step_data_sec += _perf() - d0
                        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                            _, micro_loss = train_model(x, y)
                        assert micro_loss is not None
                        scaled_loss = micro_loss / float(grad_accum)
                        if scaler is not None:
                            scaler.scale(scaled_loss).backward()
                        else:
                            scaled_loss.backward()
                        # clone: under torch.compile cudagraphs (reduce-overhead/max-autotune) the output lives in the graph pool and
                        # the next micro-step's forward overwrites it; we only read the losses after the last micro-step
                        micro_losses.append(micro_loss.detach().clone())
                        step_tokens += x.numel()
                except Exception as exc:  # noqa: BLE001 - only OOM is handled, everything else is re-raised unchanged
                    if not mem_plan.is_oom_error(exc):
                        raise
                    oom_exc = exc
                if oom_exc is None:
                    tokens_seen_session += step_tokens
                    break
                # out of memory: free what the failed attempt held, halve the micro-batch, keep the effective batch
                oom_retries += 1
                if batch_size <= 1 or oom_retries > mem_plan.MAX_OOM_RETRIES:
                    print(mem_plan.oom_giveup_message("pretrain"), file=sys.stderr, flush=True)
                    raise oom_exc
                new_batch = next(d for d in [*mem_plan._divisors_desc(batch_size), 1] if d <= max(1, batch_size // 2))
                new_accum = grad_accum * (batch_size // new_batch)  # same effective batch
                print(
                    mem_plan.oom_retry_message("pretrain", batch_size, new_batch, grad_accum, new_accum, oom_retries, mem_plan.MAX_OOM_RETRIES),
                    flush=True,
                )
                batch_size, grad_accum = new_batch, new_accum
                oom_exc = None
                x = y = micro_loss = scaled_loss = None  # drop the failed attempt's autograd graph before retrying
                micro_losses.clear()
                optimizer.zero_grad(set_to_none=True)
                mem_plan.release_memory()

            # One host sync per step: losses (+ the grad norm when there is no GradScaler to police the grads).
            # accum_loss is the same float sum as before (each micro loss converted, divided by grad_accum, added in order).
            grad_norm_t: torch.Tensor | None = None
            if scaler is None:
                grad_norm_t = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
                synced = torch.stack([*(m.float() for m in micro_losses), grad_norm_t.detach().float()]).tolist()
                gn_val = float(synced.pop())
            else:
                synced = torch.stack([m.float() for m in micro_losses]).tolist()
                gn_val = 0.0
            accum_loss = 0.0
            for v in synced:
                accum_loss += float(v) / float(grad_accum)

            step_finite = math.isfinite(accum_loss) and math.isfinite(gn_val)  # no scaler: NaN/inf grads must not reach step()
            if not step_finite:
                _skip_nonfinite_step(optimizer, scaler)
                nonfinite_total += 1
                nonfinite_consec += 1
                last_grad_norm = None
                if nonfinite_total <= NONFINITE_PRINT_FIRST or nonfinite_total % NONFINITE_PRINT_EVERY == 0:
                    print(f"NONFINITE_SKIP step={step_idx + 1} count={nonfinite_total}", flush=True)
            else:
                nonfinite_consec = 0
                if scaler is not None:
                    last_grad_norm, amp_skip = _amp_optimizer_step(scaler, optimizer, raw_model.parameters())
                    amp_skipped_dev += amp_skip
                else:
                    last_grad_norm = grad_norm_t
                    optimizer.step()

            step_idx += 1
            steps_run_session += 1
            if compiled and steps_run_session == 1:  # whole first step (incl. its data time) is compile_warmup: no double count
                compile_warmup_sec = _clock() - step_t0
                excluded += compile_warmup_sec
                print(f"COMPILE_WARMUP_SEC={compile_warmup_sec:.2f}", flush=True)
            else:
                data_sec += step_data_sec
                step_sec += max(0.0, _perf() - perf_step0 - step_data_sec)

            should_log = (
                (steps_run_session == 1 or steps_run_session % 20 == 0)
                if use_budget
                else (steps_run_session == 1 or step_idx % log_every == 0 or step_idx == steps)
            )
            if should_log:
                step_logs.append((step_idx, accum_loss))
                if verbose:
                    dt = max(1e-6, _clock() - t0)
                    tps = tokens_seen_session / dt
                    gn = float("nan") if last_grad_norm is None else float(last_grad_norm.item())  # sync only at log points
                    extra = f" | grad_norm={gn:.4f}"
                    if scaler is not None:
                        extra += f" | scale={scaler.get_scale():g} | amp_skipped={int(amp_skipped_dev.item())}"
                    print(
                        f"  step {step_idx:4d}/{total_lbl:<6} | train_loss={accum_loss:.4f} | tok/s={tps:.0f} | elapsed={dt:.1f}s{extra}",
                        flush=True,
                    )

            if nonfinite_consec >= max(1, max_nonfinite_skips):
                nonfinite_stopped = True
                print(
                    f"NONFINITE_STOP=step {step_idx}: {nonfinite_consec} consecutive non-finite losses/gradients "
                    f"(--max-nonfinite-skips {max_nonfinite_skips}); no new checkpoint was written over the last good one. "
                    "[안내] 손실/기울기가 연속으로 NaN/inf입니다: --lr을 낮추거나 데이터(손상/빈 문서)를 확인하세요. "
                    "마지막 정상 체크포인트는 그대로 보존됩니다. "
                    "/ Hint: lower --lr and check the data; the last good checkpoint is untouched.",
                    flush=True,
                )
                break

            if nonfinite_consec == 0 and eval_every > 0 and steps_run_session > 0 and step_idx % eval_every == 0:  # no eval/save on a skipped step
                io_t0 = _clock()
                ev_loss, ev_bpb = timed_eval()
                eval_logs.append((step_idx, ev_loss, ev_bpb))
                if verbose:
                    print(
                        f"  eval step {step_idx:4d} | val_loss={ev_loss:.4f} | val_bpb={ev_bpb:.4f}",
                        flush=True,
                    )
                excluded += _clock() - io_t0  # eval time never counts toward the schedule
                io_t0 = _clock()
                sv0 = _perf()
                reset_es = early_stop_evals > 0 and es_ref - ev_bpb > early_stop_min_delta
                if early_stop_evals > 0 and not reset_es:
                    evals_since_best += 1
                improved = ev_bpb < best_val_bpb
                if improved:
                    best_val_bpb = ev_bpb
                    best_step = step_idx
                if reset_es:  # cumulative gain over the reference beats min-delta: new reference = best so far
                    es_ref = best_val_bpb
                    evals_since_best = 0
                if improved and best_path is not None:
                    # weights+config+tokenizer+train_state only: no optimizer state (keeps Drive writes small)
                    if guarded_save(best_path, optimizer=None, train_state=train_state()) is not None and verbose:
                        print(f"  [saved] {best_path}", flush=True)
                save_sec += _perf() - sv0
                excluded += _clock() - io_t0

            if save_every > 0 and save_path is not None and steps_run_session > 0 and step_idx % save_every == 0:
                save_pending = True
            if save_pending and nonfinite_consec == 0:  # a save due on a skipped step waits for the next finite step
                save_pending = False
                io_t0 = _clock()
                sv0 = _perf()
                state_now = train_state()  # snapshot before the save itself is timed
                # Drive paths: local write now (excluded from the budget), Drive copy continues in the background
                saved_ckpt = guarded_save(save_path, optimizer=optimizer, train_state=state_now)
                if verbose and saved_ckpt is not None:
                    print(f"  [saved] {saved_ckpt}", flush=True)
                save_sec += _perf() - sv0
                excluded += _clock() - io_t0

            if early_stop_evals > 0 and evals_since_best >= early_stop_evals:
                early_stopped = True
                shown_best = "unknown" if best_step < 0 else str(best_step)
                print(
                    f"EARLY_STOP=step {step_idx}: no val improvement > {early_stop_min_delta:g} in {early_stop_evals} evals "
                    f"(best {best_val_bpb:.4f} at step {shown_best})",
                    flush=True,
                )
                print(
                    f"[조기 종료] step {step_idx}: 검증 BPB가 {early_stop_evals}회 연속 {early_stop_min_delta:g} 이상 "
                    f"개선되지 않아 학습을 멈춥니다 (최고 {best_val_bpb:.4f}, step {shown_best})",
                    flush=True,
                )
                break

        elapsed = max(1e-6, _clock() - t0)
        train_elapsed_sec = sched_elapsed()
        final_val_loss, final_val_bpb = timed_eval()
        if final_val_bpb < best_val_bpb:
            best_step = step_idx
        best_val_bpb = min(best_val_bpb, final_val_bpb)
        final_state = train_state(train_elapsed_sec)
        sv0 = _perf()
        if not (nonfinite_stopped or resume_early_stopped) and eval_every > 0 and best_path is not None and final_val_bpb <= best_val_bpb:
            guarded_save(best_path, optimizer=None, train_state=train_state(train_elapsed_sec))
    except BaseException:
        # surface a failed Drive copy without masking the original error (OOM, Ctrl-C, ...)
        n_pending = writer.pending_count()
        if n_pending > 0:
            print(f"[알림] Drive 복사 {n_pending}개 끝나기를 기다립니다 / waiting for {n_pending} pending Drive copies", flush=True)
        try:
            writer.wait()
        except RuntimeError as copy_err:
            print(f"[경고] {copy_err}", file=sys.stderr, flush=True)
        raise
    writer.wait()  # the last Drive copy must finish (and surface any error) before we return
    save_sec += _perf() - sv0

    total_sec = _perf() - perf_run0
    other_sec = max(0.0, total_sec - data_sec - step_sec - eval_sec - save_sec - compile_warmup_sec)
    time_breakdown = {
        "data": data_sec,
        "step": step_sec,
        "eval": eval_sec,
        "save": save_sec,
        "compile_warmup": compile_warmup_sec,
        "other": other_sec,
    }
    eval_sec_per_call = eval_sec / max(1, eval_calls)
    if verbose:
        print("TIME_BREAKDOWN_SEC=" + " ".join(f"{k}:{v:.2f}" for k, v in time_breakdown.items()), flush=True)
        print(f"EVAL_SEC_PER_CALL={eval_sec_per_call:.3f}", flush=True)

    return {
        "model": raw_model,
        "optimizer": optimizer,
        "optim_name": optim_name,
        "tokenizer": tok,
        "config": cfg,
        "device": str(device),
        "amp": amp_label,
        "params": param_count,
        "vocab_size": tok.vocab_size,
        "steps_run": steps_run_session,
        "total_steps": step_idx,
        "tokens_seen": tokens_seen_total + tokens_seen_session,
        "init_val_loss": init_val_loss,
        "final_val_loss": final_val_loss,
        "init_val_bpb": init_val_bpb,
        "final_val_bpb": final_val_bpb,
        "best_val_bpb": best_val_bpb,
        "elapsed_sec": elapsed,
        "train_elapsed_sec": train_elapsed_sec,
        "time_budget": float(time_budget) if use_budget else 0.0,
        "resume_budget_exhausted": resume_budget_exhausted,
        "compile_warmup_sec": compile_warmup_sec,
        "time_breakdown_sec": time_breakdown,
        "eval_sec_per_call": eval_sec_per_call,
        "eval_calls": eval_calls,
        "tok_per_sec": tokens_seen_session / elapsed,
        "step_logs": step_logs,
        "eval_logs": eval_logs,
        "before_samples": before_samples,
        "nonfinite_skips": nonfinite_total,
        "nonfinite_stopped": nonfinite_stopped,
        "amp_skipped": int(amp_skipped_dev.item()),
        "early_stopped": early_stopped,
        "resume_early_stopped": resume_early_stopped,
        "evals_since_best": evals_since_best,
        "best_step": best_step,
        "final_train_state": final_state,
    }


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser(f"{PRODUCT_NAME} PyTorch training CLI")
    parser.add_argument(
        "--dropout",
        type=float,
        default=None,
        help="Model dropout in [0,1). Omitted: keep the checkpoint's on --load (0.0 for a fresh run); explicit value (incl. 0.0) overrides",
    )
    parser.add_argument("--weight-decay", type=float, default=0.01, help="Optimizer weight decay")
    parser.add_argument("--warmup-ratio", type=float, default=0.1, help="Fraction of the run spent on LR warmup, in [0,1). Default 0.1 (a --tier sets its own)")
    parser.add_argument("--min-lr-ratio", type=float, default=0.1, help="Floor of the cosine LR decay as a fraction of --lr, in [0,1]. Default 0.1 (a --tier sets its own)")
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=32,
        help="Validation windows per forward pass. Results equal the one-window-per-forward eval up to floating-point rounding (exact on CPU fp32; last-bit differences possible under fp16 on GPU); larger is faster. Default 32",
    )
    parser.add_argument(
        "--compile-mode",
        default="default",
        choices=list(COMPILE_MODES),
        help=(
            "torch.compile mode when --compile is set (CUDA only). 'default' = current behaviour. "
            "'reduce-overhead' uses CUDA graphs (less launch overhead) but can misbehave with GradScaler or a "
            "different-shaped final batch, so it is opt-in; 'max-autotune' compiles slower for faster kernels."
        ),
    )
    parser.add_argument(
        "--max-nonfinite-skips",
        type=int,
        default=20,
        help=(
            "Stop training (exit code 1, no checkpoint overwrite) after this many consecutive steps with a NaN/inf loss or "
            "gradient; values <= 0 behave like 1 (stop at the first). Default 20"
        ),
    )
    parser.add_argument(
        "--early-stop-evals",
        type=int,
        default=0,
        help=(
            "Stop when this many consecutive evals fail to improve on the reference val BPB (best at the last reset) by "
            "more than --early-stop-min-delta; 0 = early stopping off (needs --eval-every > 0)"
        ),
    )
    parser.add_argument(
        "--early-stop-min-delta",
        type=float,
        default=0.002,
        help="Minimum val BPB improvement that counts for --early-stop-evals. Default 0.002",
    )
    parser.add_argument(
        "--skip-memory-check",
        action="store_true",
        default=False,
        help="Skip the pre-flight RAM estimate (no automatic micro-batch reduction, no early stop when RAM looks too small)",
    )
    parser.add_argument(
        "--skip-disk-check",
        action="store_true",
        default=False,
        help="Do not check before training that the final checkpoint will fit on disk / in RAM (tmpfs)",
    )
    tiers.add_tier_args(parser)
    args = parser.parse_args(argv)
    if args.dropout is not None and not (0.0 <= args.dropout < 1.0):
        parser.error(f"--dropout must satisfy 0 <= dropout < 1 (got {args.dropout})")
    tiers.apply_tier(args, parser, argv, tiers.PRETRAIN_MAPPING)  # no --tier: nothing changes
    if args.tier_profile is not None and args.tier_profile.recipe_by_steps and args.time_budget <= 0:
        # a step-count dependent recipe: fill lr / warmup / floor from the number of steps unless the user set them. (With
        # --time-budget the step count is unknown, so the profile's fixed short-run values stay.)
        given = tiers.explicit_dests(parser, argv)
        for dest, value in zip(("lr", "warmup_ratio", "min_lr_ratio"), tiers.recipe_for_steps(args.tier_profile, args.steps)):
            if dest not in given:
                setattr(args, dest, value)
    if not (0.0 <= args.warmup_ratio < 1.0):
        parser.error(f"--warmup-ratio must satisfy 0 <= ratio < 1 (got {args.warmup_ratio})")
    if not (0.0 <= args.min_lr_ratio <= 1.0):
        parser.error(f"--min-lr-ratio must satisfy 0 <= ratio <= 1 (got {args.min_lr_ratio})")
    if args.tier_profile is not None:  # TIER_DEFAULTS (printed earlier) shows the profile's fixed values; this is what the run really uses
        steps_txt = "time-budget: short-run recipe" if args.time_budget > 0 else f"steps={args.steps}"
        print(f"TIER_RECIPE={args.tier_profile.name} {steps_txt} lr={args.lr:g} warmup_ratio={args.warmup_ratio:g} min_lr_ratio={args.min_lr_ratio:g}", flush=True)
    if args.resume:
        print(
            f"NOTE: --resume does not restore lr/warmup/min-lr (not stored in the checkpoint): this run uses lr={args.lr:g} "
            f"warmup_ratio={args.warmup_ratio:g} min_lr_ratio={args.min_lr_ratio:g}; pass the original run's values to continue the same schedule "
            "/ [안내] --resume 은 lr/warmup/min-lr 을 복원하지 않습니다(체크포인트에 없음). 같은 스케줄로 이어가려면 처음 값을 다시 지정하세요.",
            flush=True,
        )
    try:
        return _main_run(args)
    except mem_plan.MemoryPlanError as err:
        mem_plan.fail_exit(err.message, err.exit_code)
    except CheckpointDiskError as err:  # not expected here (periodic saves are skipped); defensive
        exit_for_disk_error(err)
    except CacheIncompleteError as err:
        mem_plan.fail_exit(str(err), 2)
    except ResumeStateMissingError as err:
        mem_plan.fail_exit(err.message, EXIT_RESUME_NO_STATE)
    return 1  # pragma: no cover


def _main_run(args: Any) -> int:
    res = run_training_torch(
        preset=args.preset,
        norm=args.norm,
        pos=args.pos,
        mlp=args.mlp,
        attn=args.attn,
        sda_groups=args.sda_groups,
        n_experts=args.n_experts,
        moe_top_k=args.moe_top_k,
        moe_aux_coef=args.moe_aux_coef,
        n_kv_head=args.n_kv_head,
        vocab_size=args.vocab_size,
        optim_name=args.optim,
        steps=args.steps,
        time_budget=args.time_budget,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        seed=args.seed,
        device_str=args.device,
        corpus_path=args.corpus,
        data_dir=args.data_dir,
        load_path=args.load,
        prompt=args.prompt,
        temp=args.temp,
        top_k=args.top_k,
        max_new_tokens=args.max_new_tokens,
        amp=args.amp,
        use_compile=args.compile,
        save_path=args.save,
        save_every=args.save_every,
        eval_every=args.eval_every,
        resume=args.resume,
        max_val_tokens=args.max_val_tokens,
        dropout=args.dropout,
        weight_decay=args.weight_decay,
        verbose=True,
        eval_batch_size=args.eval_batch_size,
        compile_mode=args.compile_mode,
        max_nonfinite_skips=args.max_nonfinite_skips,
        early_stop_evals=args.early_stop_evals,
        early_stop_min_delta=args.early_stop_min_delta,
        skip_memory_check=args.skip_memory_check,
        skip_disk_check=args.skip_disk_check,
        kv_cache=args.kv_cache_on,
        tier_profile=args.tier_profile,
        warmup_ratio=args.warmup_ratio,
        min_lr_ratio=args.min_lr_ratio,
    )

    cfg: ModelConfig = res["config"]
    model: ModernGPT = res["model"]
    tok: ByteBPETokenizer = res["tokenizer"]
    device = torch.device(res["device"])

    for i, s in enumerate(res["before_samples"], start=1):
        print(f"  before {i}: {s}")

    print(f"STEPS_RUN={res['steps_run']}")
    print(f"TOTAL_STEPS={res['total_steps']}")
    print(f"INIT_VAL_LOSS={res['init_val_loss']:.4f}")
    print(f"FINAL_VAL_LOSS={res['final_val_loss']:.4f}")
    print(f"INIT_VAL_BPB={res['init_val_bpb']:.4f}")
    print(f"VAL_BPB={res['final_val_bpb']:.4f}")
    print(f"BEST_VAL_BPB={res['best_val_bpb']:.4f}")
    print(f"TOK_PER_SEC={res['tok_per_sec']:.1f}")
    print(f"ELAPSED_SEC={res['elapsed_sec']:.2f}")
    print(f"TRAIN_ELAPSED_SEC={res['train_elapsed_sec']:.2f}")
    print(f"NONFINITE_SKIPS_TOTAL={res['nonfinite_skips']}")
    print(f"AMP_SKIPPED_TOTAL={res['amp_skipped']}")
    if res["nonfinite_stopped"]:
        print("NOT_SAVED: stopped on non-finite losses; the previous checkpoint is kept / 정상 체크포인트 보존", flush=True)
        return 1

    if args.samples > 0:
        torch.manual_seed(args.seed + 100)
        after = generate_samples_torch(
            model,
            tok,
            device,
            prompt=args.prompt,
            n_samples=args.samples,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temp,
            top_k=args.top_k,
            kv_cache=args.kv_cache_on,
        )
        for i, s in enumerate(after, start=1):
            print(f"  after {i}: {s}")

    if res["resume_early_stopped"]:
        print("NOT_SAVED: checkpoint was already early-stopped; left untouched / 이미 조기 종료된 체크포인트를 그대로 둡니다", flush=True)
    elif args.save is not None:
        final_writer = AsyncCheckpointWriter()
        try:
            out_path, _weights_only = save_final_checkpoint(
                args.save, cfg, tok, model, res["optimizer"], res["final_train_state"], writer=final_writer
            )
            final_writer.wait()  # Drive copy (if any) must be complete before reporting success
        except CheckpointDiskError as err:  # the final checkpoint must exist: clear message, distinct exit code, no traceback
            print("CHECKPOINT_FAILED_DISK=" + str(args.save), flush=True)
            exit_for_disk_error(err)
        print(f"CHECKPOINT_SAVED={out_path}")

    return 0


if __name__ == "__main__":
    from .cli_common import make_stdio_safe

    make_stdio_safe()
    sys.exit(main())
