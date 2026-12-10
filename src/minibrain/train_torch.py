"""PyTorch training, VAL_BPB evaluation, time-budget loop, grad accumulation, and checkpoint CLI."""

from __future__ import annotations

import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .bpe import ByteBPETokenizer
from .cli_common import build_arg_parser, cosine_lr, cosine_lr_progress
from .config import ModelConfig, build_config
from .data import encode_stream, load_corpus, split_docs
from .data_prep import load_cached_dataset
from .model_torch import ModernGPT
from .optim_torch import build_optimizer, set_optimizer_lr


def _clock() -> float:
    return time.monotonic()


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


def _wrap_compile(raw_model: ModernGPT, device: torch.device, use_compile: bool) -> tuple[torch.nn.Module, bool]:
    if not use_compile:
        return raw_model, False
    if device.type == "cuda":
        return torch.compile(raw_model), True  # type: ignore[return-value]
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


@torch.no_grad()
def evaluate_torch(
    model: ModernGPT,
    val_stream: list[int],
    tok: ByteBPETokenizer,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
    max_val_tokens: int = 0,
) -> tuple[float, float]:
    was_training = model.training
    model.eval()
    block_size = model.cfg.block_size
    total_nats = 0.0
    total_tokens = 0
    total_bytes = 0

    val_limit = len(val_stream) - 1
    if max_val_tokens > 0:
        val_limit = min(val_limit, max_val_tokens)

    for start in range(0, val_limit, block_size):
        end = min(start + block_size, val_limit)
        if end <= start:
            continue
        x = torch.tensor(val_stream[start:end], dtype=torch.long, device=device).unsqueeze(0)
        y = torch.tensor(val_stream[start + 1 : end + 1], dtype=torch.long, device=device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits, _ = model(x)
        loss_sum = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y, reduction="sum")
        total_nats += float(loss_sum.item())
        total_tokens += y.numel()
        total_bytes += tok.total_byte_len(val_stream[start + 1 : end + 1])

    if was_training:
        model.train()
    mean_loss = total_nats / max(1, total_tokens)
    val_bpb = total_nats / (math.log(2.0) * max(1, total_bytes))
    return mean_loss, val_bpb


def _sample_batch(
    stream: list[int],
    batch_size: int,
    block_size: int,
    rng: random.Random,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = len(stream) - block_size - 1
    if max_start <= 0:
        eff_len = len(stream) - 1
        x_row = stream[:eff_len]
        y_row = stream[1 : eff_len + 1]
        x = torch.tensor([x_row] * batch_size, dtype=torch.long, device=device)
        y = torch.tensor([y_row] * batch_size, dtype=torch.long, device=device)
        return x, y
    starts = [rng.randint(0, max_start) for _ in range(batch_size)]
    x = torch.tensor([stream[s : s + block_size] for s in starts], dtype=torch.long, device=device)
    y = torch.tensor([stream[s + 1 : s + 1 + block_size] for s in starts], dtype=torch.long, device=device)
    return x, y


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
    preloaded: tuple[ByteBPETokenizer, list[int], list[int]] | None,
) -> tuple[ByteBPETokenizer, list[int], list[int]]:
    if preloaded is not None:
        return preloaded
    if data_dir is not None:
        tok, train_stream, val_stream, _ = load_cached_dataset(data_dir)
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
    preloaded: tuple[ByteBPETokenizer, list[int], list[int]] | None = None,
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
            data_tok, train_stream, val_stream, _ = load_cached_dataset(data_dir)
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

    init_val_loss, init_val_bpb = evaluate_torch(
        raw_model,
        val_stream,
        tok,
        device,
        amp_dtype=amp_dtype,
        max_val_tokens=max_val_tokens,
    )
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
            # load_state_dict restores the saved weight_decay; re-apply the requested one (no-decay groups stay 0).
            if len(fresh_wd) == len(optimizer.param_groups):
                for g, wd in zip(optimizer.param_groups, fresh_wd):
                    g["weight_decay"] = wd

    train_model, compiled = _wrap_compile(raw_model, device, use_compile)

    scaler = torch.amp.GradScaler("cuda", enabled=True) if use_scaler else None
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
        set_optimizer_lr(optimizer, lr_t)
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(grad_accum):
            x, y = _sample_batch(train_stream, batch_size, cfg.block_size, rng, device)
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
        if compiled and steps_run_session == 1:
            compile_warmup_sec = _clock() - step_t0
            excluded += compile_warmup_sec
            print(f"COMPILE_WARMUP_SEC={compile_warmup_sec:.2f}", flush=True)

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
            ev_loss, ev_bpb = evaluate_torch(
                raw_model,
                val_stream,
                tok,
                device,
                amp_dtype=amp_dtype,
                max_val_tokens=max_val_tokens,
            )
            eval_logs.append((step_idx, ev_loss, ev_bpb))
            if verbose:
                print(
                    f"  eval step {step_idx:4d} | val_loss={ev_loss:.4f} | val_bpb={ev_bpb:.4f}",
                    flush=True,
                )
            excluded += _clock() - io_t0  # eval time never counts toward the schedule
            io_t0 = _clock()
            if ev_bpb < best_val_bpb:
                best_val_bpb = ev_bpb
                if best_path is not None:
                    # weights+config+tokenizer+train_state only: no optimizer state (keeps Drive writes small)
                    save_torch_checkpoint(best_path, cfg, tok, raw_model, optimizer=None, train_state=train_state())
                    if verbose:
                        print(f"  [saved] {best_path}", flush=True)
            excluded += _clock() - io_t0

        if save_every > 0 and save_path is not None and steps_run_session > 0 and step_idx % save_every == 0:
            io_t0 = _clock()
            state_now = train_state()  # snapshot before the save itself is timed
            saved_ckpt = save_torch_checkpoint(
                save_path, cfg, tok, raw_model, optimizer=optimizer, train_state=state_now
            )
            if verbose:
                print(f"  [saved] {saved_ckpt}", flush=True)
            excluded += _clock() - io_t0

    elapsed = max(1e-6, _clock() - t0)
    train_elapsed_sec = sched_elapsed()
    final_val_loss, final_val_bpb = evaluate_torch(
        raw_model,
        val_stream,
        tok,
        device,
        amp_dtype=amp_dtype,
        max_val_tokens=max_val_tokens,
    )
    best_val_bpb = min(best_val_bpb, final_val_bpb)
    if eval_every > 0 and best_path is not None and final_val_bpb <= best_val_bpb:
        save_torch_checkpoint(
            best_path, cfg, tok, raw_model, optimizer=None, train_state=train_state(train_elapsed_sec)
        )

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
        out_path = save_torch_checkpoint(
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
        print(f"CHECKPOINT_SAVED={out_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
