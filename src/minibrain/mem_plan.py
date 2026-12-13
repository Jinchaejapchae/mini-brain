"""Pre-flight memory estimate + automatic micro-batch reduction for low-RAM machines.

The estimate is deliberately simple and conservative. It was calibrated by measuring real peak RSS
(/proc/self/status VmHWM, reset after the model was built) for presets micro/nano/small/base, several vocab sizes
and batch sizes on CPU (fp32, AdamW), and re-checked against whole-process peaks (peak minus the ~220 MB interpreter +
torch import baseline): micro b16 162 MB, nano b8 243, small b4 991, small b16 2796, base b2 2335. With the 25% safety
margin the estimate is above every one of those measurements (+3% .. +25%); the tests pin these points. That is the calibration
of the micro/nano models (the low tier). Models with n_embd >= 512 (small/base: mid and high tiers) use their own steady-state
fit, see LARGE_EMBD below.

Baseline: the estimate covers memory the run ADDS (weights, grads, optimizer state, activations, first-use workspace). The
interpreter + torch import (~220 MB) is not in it because it is already resident when the check runs, hence already
missing from "available RAM". Do not call the check before importing torch.

    train  = FIXED + 12*P (grads + Adam m,v) + N*4*(ACT_K*L*E + LOGIT_K*V)         N = micro_batch * block_size
    eval   = EVAL_FIXED + EVAL_LOGIT_K*N_e*V*4 + EVAL_ACT_K*N_e*E*4                N_e = eval_batch * block_size
    total  = (4*P weights + extra_param_copies*4*P + max(train, eval)) * SAFETY

`P` is the parameter count. Weights are counted in `total` but are normally already allocated when the check runs,
so callers pass them as `held_bytes` (added to the available RAM before comparing).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any

from . import hw

MB = 1024 * 1024

FIXED_BYTES = 90 * MB  # torch/autograd/BLAS first-use workspace (measured ~80 MB even for a 1 MB model)
ACT_K = 30.0  # saved activation floats per token per (layer * n_embd)
LOGIT_K = 4.2  # floats per token per vocab entry (logits, float copy, softmax/grad)
EVAL_FIXED_BYTES = 20 * MB
EVAL_LOGIT_K = 2.6
EVAL_ACT_K = 12.0
SAFETY = 1.25

# Models with n_embd >= LARGE_EMBD (small/base presets: the mid and high tiers) use their own constants. They are fitted to the
# STEADY STATE of real `train_torch` runs, not to a single step: 3 optimizer steps, an eval after step 2 and at the end, the final
# checkpoint save, whole-process VmHWM minus the RSS at the moment `plan_batch` runs, plus the weights (that is what the pre-flight
# must cover). 39 (config, fp32/bf16) points, 2-10 repeats each, from three measurement sessions on 1 and 4 threads,
# small and base, vocab 1024..16384, micro-batch 1..16, eval batch 2..48. The constants below keep the estimate above the largest
# repeat of every point: ratio 1.13-1.45, 1.7-1.8 only for the unrealistic eval batch 48 (min 1.13, on base b3 e16 fp32 and a few bf16 points; the sessions differ by up to ~8% on
# the same config, so unseen configs may sit about 9% closer to the estimate than the fitted ones, still above 1.0), the tests pin >= 1.10;
# tests/test_cpu_tiers.py pins the table; journal has the data). The legacy constants (kept for micro/nano, the low tier)
# underestimated these runs by 1-21% (up to 0.79x) because a first step alone does not show the memory the allocator keeps after later steps.
# bf16 autocast scales the activation term and the eval term separately (eval holds extra bf16/fp32 logits copies).
LARGE_EMBD = 512  # n_embd >= 512: the small and base presets (nano is 192); decided by width, not parameter count, so nano + a huge vocab keeps the legacy constants
FIXED_LARGE = 72.4 * MB
STATE_EXTRA_LARGE = 1.45
ACT_K_LARGE = 44.0
LOGIT_K_LARGE = 8.13
EVAL_FIXED_LARGE = 194.0 * MB
EVAL_LOGIT_K_LARGE = 5.14
EVAL_ACT_K_LARGE = 3.9
SAFETY_LARGE = 1.0
BF16_ACT_SCALE = 0.67
BF16_EVAL_SCALE = 1.08

EXIT_MEMORY = 12  # documented exit code: pre-flight says the run cannot fit in RAM (ENOMEM)


class MemoryPlanError(RuntimeError):
    """Raised when even micro-batch 1 does not fit. `.message` is the bilingual, user-facing text."""

    exit_code = EXIT_MEMORY

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


@dataclass
class MemPlan:
    batch: int
    grad_accum: int
    eval_batch: int
    estimate_bytes: int
    available_bytes: int | None
    changed: bool
    note: str = ""


def count_params_meta(cfg: Any) -> int:
    """Parameter count of a config without allocating weights (meta device)."""
    import torch

    from .model_torch import ModernGPT

    with torch.device("meta"):
        m = ModernGPT(cfg)
    seen: set[int] = set()
    total = 0
    for p in m.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            total += p.numel()
    return total


def estimate_bytes(
    cfg: Any,
    n_params: int,
    batch: int,
    eval_batch: int = 0,
    seq_len: int | None = None,
    extra_param_copies: int = 0,
    state_floats_per_param: int = 3,
    bf16: bool = False,
) -> int:
    """Peak RAM for weights + `extra_param_copies` frozen copies + grads + optimizer state + activations (+ eval).

    `bf16=True` (CPU bf16 autocast) scales the activation term; it only applies to the large-model constants (n_embd >= 512)."""
    large = cfg.n_embd >= LARGE_EMBD
    t = int(seq_len or cfg.block_size)
    n_tok = max(1, int(batch)) * t
    if large:
        states = state_floats_per_param + STATE_EXTRA_LARGE
        act = n_tok * 4 * (ACT_K_LARGE * cfg.n_layer * cfg.n_embd + LOGIT_K_LARGE * cfg.vocab_size) * (BF16_ACT_SCALE if bf16 else 1.0)
        train = FIXED_LARGE + states * 4 * n_params + act
        ev = 0.0
        if eval_batch > 0:
            n_e = int(eval_batch) * t
            ev = EVAL_FIXED_LARGE + (EVAL_LOGIT_K_LARGE * n_e * cfg.vocab_size * 4 + EVAL_ACT_K_LARGE * n_e * cfg.n_embd * 4) * (BF16_EVAL_SCALE if bf16 else 1.0)
        safety = SAFETY_LARGE
    else:
        states = state_floats_per_param
        act = n_tok * 4 * (ACT_K * cfg.n_layer * cfg.n_embd + LOGIT_K * cfg.vocab_size)
        train = FIXED_BYTES + states * 4 * n_params + act
        ev = 0.0
        if eval_batch > 0:
            n_e = int(eval_batch) * t
            ev = EVAL_FIXED_BYTES + EVAL_LOGIT_K * n_e * cfg.vocab_size * 4 + EVAL_ACT_K * n_e * cfg.n_embd * 4
        safety = SAFETY
    # periodic/final evals run while grads + optimizer state are still alive, so they sit on top of those
    peak = max(train, ev + states * 4 * n_params if ev else 0.0)
    weights = 4 * n_params * (1 + extra_param_copies)
    return int((weights + peak) * safety)


def _divisors_desc(n: int) -> list[int]:
    return [d for d in range(n - 1, 0, -1) if n % d == 0]


def suggest_presets(
    vocab_size: int, avail_bytes: int, optim_states: int = 3, extra_param_copies: int = 0, eval_batch: int = 1
) -> list[tuple[str, int]]:
    """[(preset, estimated_bytes at batch 1)] for the presets that fit, largest first."""
    from .config import PRESETS, build_config

    fits: list[tuple[str, int]] = []
    for name in PRESETS:
        try:
            cfg = build_config(preset=name, vocab_size=vocab_size)
            p = count_params_meta(cfg)
        except Exception:  # noqa: BLE001
            continue
        est = estimate_bytes(cfg, p, 1, eval_batch, extra_param_copies=extra_param_copies, state_floats_per_param=optim_states)
        if est <= avail_bytes:
            fits.append((name, est))
    fits.sort(key=lambda x: -x[1])
    return fits


def _no_fit_message(
    est: int, avail: int, cfg: Any, preset: str | None, vocab: int, extra_copies: int, optim_states: int, stage: str, skip_flag: str
) -> str:
    fits = suggest_presets(vocab, avail, optim_states, extra_copies)
    if fits:
        sug_ko = ", ".join(f"--preset {n} (약 {e / MB:.0f} MB)" for n, e in fits)
        sug_en = ", ".join(f"--preset {n} (~{e / MB:.0f} MB)" for n, e in fits)
        hint_ko = f"이 메모리에서 들어가는 더 작은 프리셋: {sug_ko}"
        hint_en = f"Smaller presets that fit in this RAM: {sug_en}"
    else:
        hint_ko = "가장 작은 프리셋(micro)도 들어가지 않습니다. 다른 프로그램을 닫거나 --vocab-size를 줄이세요."
        hint_en = "Even the smallest preset (micro) does not fit. Close other programs or lower --vocab-size."
    name = preset or "custom"
    return (
        f"[메모리 부족 예상] {stage}: 배치 1로도 예상 메모리 {est / MB:.0f} MB가 사용 가능한 RAM {avail / MB:.0f} MB를 넘습니다 "
        f"(preset={name}). 할당 전에 중단합니다. {hint_ko} (무시하고 강제 실행: {skip_flag})\n"
        f"[Out of memory expected] {stage}: even micro-batch 1 needs ~{est / MB:.0f} MB but only {avail / MB:.0f} MB RAM is "
        f"available (preset={name}). Stopping before allocating. {hint_en} (override: {skip_flag})"
    )


def plan_batch(
    cfg: Any,
    n_params: int,
    batch: int,
    grad_accum: int,
    eval_batch: int = 0,
    *,
    held_bytes: int = 0,
    extra_param_copies: int = 0,
    state_floats_per_param: int = 3,
    preset: str | None = None,
    stage: str = "train",
    seq_len: int | None = None,
    skip: bool = False,
    avail_bytes: int | None = None,
    skip_flag: str = "--skip-memory-check",
    bf16: bool = False,
) -> MemPlan:
    """Return the (possibly reduced) micro-batch plan, or raise MemoryPlanError when even batch 1 cannot fit.

    Nothing changes (same batch/accum/eval_batch, no output) when the estimate fits or RAM is unknown.
    `held_bytes` is what the model weights already occupy (they are inside the estimate but not in `available`).
    """
    batch = max(1, int(batch))
    grad_accum = max(1, int(grad_accum))
    avail = avail_bytes if avail_bytes is not None else hw.available_ram_bytes()

    def est(b: int, eb: int) -> int:
        return estimate_bytes(cfg, n_params, b, eb, seq_len, extra_param_copies, state_floats_per_param, bf16)

    est0 = est(batch, eval_batch)
    if skip or avail is None:
        return MemPlan(batch, grad_accum, eval_batch, est0, avail, False)
    budget = avail + held_bytes
    if est0 <= budget:
        return MemPlan(batch, grad_accum, eval_batch, est0, avail, False)

    eff = batch * grad_accum
    cur_batch, cur_eval = batch, eval_batch
    for b in [batch, *_divisors_desc(batch)]:
        e_b = cur_eval
        while e_b > 1 and est(b, e_b) > budget:
            e_b = max(1, e_b // 2)
        if est(b, e_b) <= budget:
            cur_batch, cur_eval = b, e_b
            break
    else:
        cur_batch = 0
    if cur_batch == 0:  # not even batch 1 (divisors always include 1, so this is "nothing fit")
        e1 = est(1, 1 if eval_batch > 0 else 0)
        raise MemoryPlanError(
            _no_fit_message(e1, budget, cfg, preset, cfg.vocab_size, extra_param_copies, state_floats_per_param, stage, skip_flag)
        )
    new_accum = max(1, eff // cur_batch)
    plan = MemPlan(cur_batch, new_accum, cur_eval, est(cur_batch, cur_eval), avail, True)
    plan.note = (
        f"MEMORY_AUTO_BATCH=batch_size {batch}->{cur_batch} grad_accum {grad_accum}->{new_accum} "
        f"eval_batch {eval_batch}->{cur_eval} (effective batch {eff} kept) est={plan.estimate_bytes / MB:.0f}MB "
        f"avail={budget / MB:.0f}MB  [{stage}] "
        f"[메모리 절약: 마이크로배치를 {batch}->{cur_batch}로 줄이고 grad_accum을 {grad_accum}->{new_accum}로 늘렸습니다 "
        f"(유효 배치 {eff} 유지) / reduced micro-batch to fit RAM; same effective batch]"
    )
    return plan


OOM_MARKERS = ("out of memory", "can't allocate memory", "cannot allocate memory", "defaultcpuallocator")


def is_oom_error(exc: BaseException) -> bool:
    """True for torch.cuda.OutOfMemoryError, MemoryError and RuntimeErrors that say 'out of memory'."""
    if isinstance(exc, MemoryError):
        return True
    try:
        import torch

        oom = getattr(torch.cuda, "OutOfMemoryError", None)
        if oom is not None and isinstance(exc, oom):
            return True
    except Exception:  # noqa: BLE001
        pass
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return any(m in msg for m in OOM_MARKERS)
    return False


def release_memory() -> None:
    """Best-effort: drop dead tensors after an OOM before retrying with a smaller batch."""
    import gc

    gc.collect()
    try:  # glibc keeps freed heap pages in the process; hand them back so e.g. a tmpfs checkpoint write has the RAM
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:  # noqa: BLE001 - not glibc / not Linux
        pass
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def oom_retry_message(what: str, old_batch: int, new_batch: int, old_accum: int, new_accum: int, attempt: int, limit: int) -> str:
    return (
        f"MEMORY_OOM_RETRY={attempt}/{limit} {what}: out of memory, micro-batch {old_batch}->{new_batch}, "
        f"grad_accum {old_accum}->{new_accum}, retrying the step "
        f"[메모리 부족 발생: 마이크로배치를 {old_batch}->{new_batch}로 줄이고 이 스텝을 다시 시도합니다]"
    )


def oom_giveup_message(what: str) -> str:
    return (
        f"[메모리 부족] {what}: 마이크로배치를 더 줄일 수 없거나 재시도 한도를 넘었습니다. 더 작은 --preset, --batch-size, "
        f"--vocab-size를 쓰거나 다른 프로그램을 닫으세요.\n"
        f"[Out of memory] {what}: cannot reduce the micro-batch further (or retry limit reached). Use a smaller --preset, "
        f"--batch-size or --vocab-size, or close other programs."
    )


MAX_OOM_RETRIES = 4


def fail_exit(message: str, code: int) -> None:
    """Print a user-facing message (no traceback) and exit with `code`."""
    print(message, file=sys.stderr, flush=True)
    raise SystemExit(code)
