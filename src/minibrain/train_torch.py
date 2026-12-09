"""PyTorch training, VAL_BPB evaluation, time-budget loop, grad accumulation, and checkpoint CLI."""

from __future__ import annotations

import math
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


def resolve_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def evaluate_torch(
    model: ModernGPT,
    val_stream: list[int],
    tok: ByteBPETokenizer,
    device: torch.device,
) -> tuple[float, float]:
    was_training = model.training
    model.eval()
    block_size = model.cfg.block_size
    total_nats = 0.0
    total_tokens = 0
    total_bytes = 0

    for start in range(0, len(val_stream) - 1, block_size):
        end = min(start + block_size, len(val_stream) - 1)
        if end <= start:
            continue
        x = torch.tensor(val_stream[start:end], dtype=torch.long, device=device).unsqueeze(0)
        y = torch.tensor(val_stream[start + 1 : end + 1], dtype=torch.long, device=device)
        logits, _ = model(x)
        loss_sum = F.cross_entropy(logits.view(-1, logits.size(-1)), y, reduction="sum")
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
) -> dict[str, Any]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    device = resolve_device(device_str)
    grad_accum = max(1, int(grad_accum))

    if load_path is not None:
        ckpt = torch.load(load_path.resolve(), map_location=device, weights_only=True)
        tok = ByteBPETokenizer.from_dict(ckpt["tokenizer"])
        cfg = ModelConfig.from_dict(ckpt["config"])
        model = ModernGPT(cfg).to(device)
        model.load_state_dict(ckpt["weights"])
        if data_dir is not None:
            _, train_stream, val_stream, _ = load_cached_dataset(data_dir)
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
        )
        model = ModernGPT(cfg).to(device)

    init_val_loss, init_val_bpb = evaluate_torch(model, val_stream, tok, device)
    before_samples = generate_samples_torch(
        model,
        tok,
        device,
        prompt=prompt,
        n_samples=2,
        max_new_tokens=max_new_tokens,
        temperature=temp,
        top_k=top_k,
    )

    optimizer = build_optimizer(model, optim_name=optim_name, lr=lr, weight_decay=0.01)
    model.train()
    tokens_seen = 0
    step_logs: list[tuple[int, float]] = []
    use_budget = time_budget > 0.0 and steps > 0
    step_idx = 0

    t0 = time.monotonic()
    while True:
        if use_budget:
            elapsed_now = time.monotonic() - t0
            if step_idx > 0 and elapsed_now >= time_budget:
                break
            lr_t = cosine_lr_progress(elapsed_now / time_budget, lr)
        else:
            if step_idx >= steps:
                break
            lr_t = cosine_lr(step_idx, steps, lr)

        set_optimizer_lr(optimizer, lr_t)
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(grad_accum):
            x, y = _sample_batch(train_stream, batch_size, cfg.block_size, rng, device)
            _, micro_loss = model(x, y)
            assert micro_loss is not None
            (micro_loss / float(grad_accum)).backward()
            accum_loss += float(micro_loss.item()) / float(grad_accum)
            tokens_seen += x.numel()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        step_idx += 1

        if use_budget:
            if step_idx == 1 or step_idx % 20 == 0:
                step_logs.append((step_idx, accum_loss))
        elif step_idx == 1 or step_idx % max(1, steps // 4) == 0 or step_idx == steps:
            step_logs.append((step_idx, accum_loss))

    elapsed = max(1e-6, time.monotonic() - t0)
    final_val_loss, final_val_bpb = evaluate_torch(model, val_stream, tok, device)

    return {
        "model": model,
        "tokenizer": tok,
        "config": cfg,
        "device": str(device),
        "params": model.count_parameters(),
        "vocab_size": tok.vocab_size,
        "steps_run": step_idx,
        "init_val_loss": init_val_loss,
        "final_val_loss": final_val_loss,
        "init_val_bpb": init_val_bpb,
        "final_val_bpb": final_val_bpb,
        "elapsed_sec": elapsed,
        "tok_per_sec": tokens_seen / elapsed,
        "step_logs": step_logs,
        "before_samples": before_samples,
    }


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser("MiniBrain PyTorch training CLI").parse_args(argv)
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
    )

    cfg: ModelConfig = res["config"]
    model: ModernGPT = res["model"]
    tok: ByteBPETokenizer = res["tokenizer"]
    device = torch.device(res["device"])

    print(
        f"MiniBrain PyTorch | device={res['device']} | preset={args.preset} | params={res['params']:,} "
        f"| vocab={res['vocab_size']} | attn={cfg.attn} | norm={cfg.norm} | pos={cfg.pos} | mlp={cfg.mlp} "
        f"| kv_heads={cfg.n_kv_head}/{cfg.n_head} | optim={args.optim} | grad_accum={args.grad_accum}"
    )
    for i, s in enumerate(res["before_samples"], start=1):
        print(f"  before {i}: {s}")
    total_lbl = "budget" if (args.time_budget > 0.0 and args.steps > 0) else str(args.steps)
    for st, lv in res["step_logs"]:
        print(f"  step {st:4d}/{total_lbl:<6} | train_loss={lv:.4f}")

    print(f"STEPS_RUN={res['steps_run']}")
    print(f"INIT_VAL_LOSS={res['init_val_loss']:.4f}")
    print(f"FINAL_VAL_LOSS={res['final_val_loss']:.4f}")
    print(f"INIT_VAL_BPB={res['init_val_bpb']:.4f}")
    print(f"VAL_BPB={res['final_val_bpb']:.4f}")
    print(f"TOK_PER_SEC={res['tok_per_sec']:.1f}")
    print(f"ELAPSED_SEC={res['elapsed_sec']:.2f}")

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
        out_path = args.save.resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": cfg.to_dict(),
            "tokenizer": tok.to_dict(),
            "weights": model.state_dict(),
        }
        torch.save(payload, out_path)
        print(f"CHECKPOINT_SAVED={out_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
