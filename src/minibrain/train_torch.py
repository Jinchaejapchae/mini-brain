"""PyTorch training, VAL_BPB evaluation, time-budget loop, grad accumulation, and checkpoint CLI."""

from __future__ import annotations

import collections
import contextlib
import math
import os
import random
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .bpe import ByteBPETokenizer
from .cli_common import build_arg_parser, cosine_lr, cosine_lr_progress
from .config import ModelConfig, build_config
from .data import encode_stream, load_corpus, split_docs
from .data_prep import load_cached_dataset
from .model_torch import ModernGPT
from .optim_torch import build_optimizer, can_use_fused_adamw, set_optimizer_lr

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
    if a != b:
        raise ValueError(
            f"Tokenizer mismatch: the checkpoint tokenizer ({len(a)} merges) differs from the "
            f"tokenizer of {source} ({len(b)} merges, vocab={data_tok.vocab_size}). Use the data dir the checkpoint was "
            "trained on, or start a fresh run without --load."
        )


def _wrap_compile(
    raw_model: ModernGPT, device: torch.device, use_compile: bool, mode: str = "default"
) -> tuple[torch.nn.Module, bool]:
    if not use_compile:
        return raw_model, False
    if device.type == "cuda":
        return torch.compile(raw_model, mode=mode), True  # type: ignore[return-value]
    print(
        f"[안내] --compile은 CUDA GPU에서 활성화됩니다 (현재 device={device.type}에서는 건너뜀).",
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


def resolve_amp_dtype(amp: str, device: torch.device) -> tuple[torch.dtype | None, bool]:
    """Return (autocast_dtype, use_grad_scaler) from CLI --amp flag and device."""
    if amp == "none":
        return None, False
    if amp == "auto":
        if device.type == "cuda":
            if torch.cuda.is_bf16_supported():
                return torch.bfloat16, False
            return torch.float16, True
        return None, False
    if amp == "bf16":
        return torch.bfloat16, False
    if amp == "fp16":
        return torch.float16, device.type == "cuda"
    raise ValueError(f"Unknown --amp mode {amp!r}; choose auto, bf16, fp16, or none")


def save_torch_checkpoint(
    path: Path,
    cfg: ModelConfig,
    tok: ByteBPETokenizer,
    raw_model: ModernGPT,
    optimizer: torch.optim.Optimizer | None = None,
    train_state: dict[str, Any] | None = None,
) -> Path:
    """Atomically save a weights_only=True compatible MiniBrain checkpoint."""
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
    tmp = out.with_name(f"{out.name}.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, out)
    return out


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

    @staticmethod
    def _unlink(p: Path) -> None:
        try:
            p.unlink()
        except OSError:
            pass

    def pending_count(self) -> int:
        with self._lock:
            return len(self._queue) + (1 if self._worker is not None else 0)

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
                try:
                    self._copy(stage, dest)
                except BaseException as e:  # noqa: BLE001 - never let the worker die with jobs queued
                    with self._lock:
                        self._fatal.append(f"{dest} (worker error {e!r}); local copy kept at {stage}")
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
    ) -> Path:
        if not is_drive_path(path):
            return save_torch_checkpoint(path, cfg, tok, raw_model, optimizer=optimizer, train_state=train_state)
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
        save_torch_checkpoint(stage, cfg, tok, raw_model, optimizer=optimizer, train_state=train_state)  # local, synchronous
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
    win = torch.from_numpy(arr[idx].astype(np.int64))  # (B, block+1) single gather; int64 first (uint16 needs torch>=2.3)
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
) -> dict[str, Any]:
    validate_dropout(dropout)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    device = resolve_device(device_str)
    grad_accum = max(1, int(grad_accum))
    amp_dtype, use_scaler = resolve_amp_dtype(amp, device)

    ckpt: dict[str, Any] | None = None
    if load_path is not None:
        ckpt = torch.load(load_path.resolve(), map_location=device, weights_only=True)
        if resume and ckpt.get("optimizer") is None:
            raise ValueError(
                f"--resume needs optimizer state, but {load_path} has none (a .best.pt keeps weights only). "
                "Resume from the periodic checkpoint (.pt) instead, or drop --resume to start a new run from these weights."
            )
        tok = ByteBPETokenizer.from_dict(ckpt["tokenizer"])
        cfg = ModelConfig.from_dict(ckpt["config"])
        if dropout is not None:
            cfg.dropout = float(dropout)  # explicit override (incl. 0.0); None keeps the checkpoint's (old ckpts: 0.0)
        raw_model = ModernGPT(cfg).to(device)
        raw_model.load_state_dict(ckpt["weights"])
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
    if verbose:
        print(
            f"MiniBrain PyTorch | device={device} | amp={amp_label} | preset={preset} | params={param_count:,} "
            f"| vocab={tok.vocab_size} | attn={cfg.attn} | norm={cfg.norm} | pos={cfg.pos} | mlp={cfg.mlp} "
            f"| kv_heads={cfg.n_kv_head}/{cfg.n_head} | optim={optim_name} | grad_accum={grad_accum} "
            f"| dropout={cfg.dropout} | weight_decay={weight_decay}",
            flush=True,
        )

    # TIME_BREAKDOWN_SEC accounting (this function only; main()'s final --save is excluded). Plain perf_counter with
    # no extra torch.cuda.synchronize(): every micro-step already
    # syncs through `micro_loss.item()`, so step/data timings are accurate without adding any per-step sync.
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
    )

    optimizer = build_optimizer(raw_model, optim_name=optim_name, lr=lr, weight_decay=weight_decay)

    start_step = 0
    tokens_seen_total = 0
    elapsed_offset = 0.0
    best_val_bpb = init_val_bpb
    if ckpt is not None and resume:
        train_state = ckpt.get("train_state") or {}
        start_step = int(train_state.get("step_idx", 0))
        tokens_seen_total = int(train_state.get("tokens_seen", 0))
        best_val_bpb = float(train_state.get("best_val_bpb", init_val_bpb))
        elapsed_offset = max(0.0, float(train_state.get("elapsed_train_sec", 0.0)))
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

    train_model, compiled = _wrap_compile(
        raw_model, device, use_compile, **({} if compile_mode == "default" else {"mode": compile_mode})
    )

    scaler = torch.amp.GradScaler("cuda", enabled=True) if use_scaler else None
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
        }
    step_idx = start_step
    steps_run_session = 0
    total_lbl = "budget" if use_budget else str(steps)
    log_every = 10 if (not use_budget and steps > 20) else max(1, steps // 4)

    try:
        t0 = _clock()
        while True:
            if resume_budget_exhausted:
                break
            if use_budget:
                elapsed_now = sched_elapsed()
                if steps_run_session > 0 and elapsed_now >= time_budget:
                    break
                lr_t = cosine_lr_progress(elapsed_now / time_budget, lr)
            else:
                if step_idx >= steps:
                    break
                lr_t = cosine_lr(step_idx, max(1, steps), lr)

            step_t0 = _clock()
            perf_step0 = _perf()
            step_data_sec = 0.0
            set_optimizer_lr(optimizer, lr_t)
            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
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
                accum_loss += float(micro_loss.item()) / float(grad_accum)
                tokens_seen_session += x.numel()

            if scaler is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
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
                    print(
                        f"  step {step_idx:4d}/{total_lbl:<6} | train_loss={accum_loss:.4f} | tok/s={tps:.0f} | elapsed={dt:.1f}s",
                        flush=True,
                    )

            if eval_every > 0 and steps_run_session > 0 and step_idx % eval_every == 0:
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
                if ev_bpb < best_val_bpb:
                    best_val_bpb = ev_bpb
                    if best_path is not None:
                        # weights+config+tokenizer+train_state only: no optimizer state (keeps Drive writes small)
                        writer.save(best_path, cfg, tok, raw_model, optimizer=None, train_state=train_state())
                        if verbose:
                            print(f"  [saved] {best_path}", flush=True)
                save_sec += _perf() - sv0
                excluded += _clock() - io_t0

            if save_every > 0 and save_path is not None and steps_run_session > 0 and step_idx % save_every == 0:
                io_t0 = _clock()
                sv0 = _perf()
                state_now = train_state()  # snapshot before the save itself is timed
                # Drive paths: local write now (excluded from the budget), Drive copy continues in the background
                saved_ckpt = writer.save(save_path, cfg, tok, raw_model, optimizer=optimizer, train_state=state_now)
                if verbose:
                    print(f"  [saved] {saved_ckpt}", flush=True)
                save_sec += _perf() - sv0
                excluded += _clock() - io_t0

        elapsed = max(1e-6, _clock() - t0)
        train_elapsed_sec = sched_elapsed()
        final_val_loss, final_val_bpb = timed_eval()
        best_val_bpb = min(best_val_bpb, final_val_bpb)
        sv0 = _perf()
        if eval_every > 0 and best_path is not None and final_val_bpb <= best_val_bpb:
            writer.save(best_path, cfg, tok, raw_model, optimizer=None, train_state=train_state(train_elapsed_sec))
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
    }


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser("MiniBrain PyTorch training CLI")
    parser.add_argument(
        "--dropout",
        type=float,
        default=None,
        help="Model dropout in [0,1). Omitted: keep the checkpoint's on --load (0.0 for a fresh run); explicit value (incl. 0.0) overrides",
    )
    parser.add_argument("--weight-decay", type=float, default=0.01, help="Optimizer weight decay")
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
    args = parser.parse_args(argv)
    if args.dropout is not None and not (0.0 <= args.dropout < 1.0):
        parser.error(f"--dropout must satisfy 0 <= dropout < 1 (got {args.dropout})")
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
        )
        for i, s in enumerate(after, start=1):
            print(f"  after {i}: {s}")

    if args.save is not None:
        final_writer = AsyncCheckpointWriter()
        out_path = final_writer.save(
            args.save,
            cfg,
            tok,
            model,
            optimizer=res["optimizer"],
            train_state={
                "step_idx": res["total_steps"],
                "tokens_seen": res["tokens_seen"],
                "best_val_bpb": res["best_val_bpb"],
                "optim_name": args.optim,
                "elapsed_train_sec": res["train_elapsed_sec"],
                "time_budget": res["time_budget"],
            },
        )
        final_writer.wait()  # Drive copy (if any) must be complete before reporting success
        print(f"CHECKPOINT_SAVED={out_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
