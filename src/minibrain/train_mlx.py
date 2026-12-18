"""Pure Apple Silicon MLX training CLI supporting GQA, Solar Delta Attention, Hybrid, and Top-K MoE."""

from __future__ import annotations

import json
import math
import random
import sys
import time
from typing import Any

from .bpe import ByteBPETokenizer
from .cli_common import build_arg_parser, cosine_lr, cosine_lr_progress
from .config import ModelConfig, build_config
from .data import encode_stream, load_corpus, split_docs
from .data_prep import load_cached_dataset
from .model_mlx import MLXModernGPT, MLX_AVAILABLE, mx, nn, require_mlx


def evaluate_mlx(
    model: MLXModernGPT, val_stream: list[int], tok: ByteBPETokenizer
) -> tuple[float, float]:
    require_mlx()
    block_size = model.cfg.block_size
    total_nats = 0.0
    total_tokens = 0
    total_bytes = 0

    for start in range(0, len(val_stream) - 1, block_size):
        end = min(start + block_size, len(val_stream) - 1)
        if end <= start:
            continue
        x = mx.array([val_stream[start:end]], dtype=mx.int32)
        y = mx.array([val_stream[start + 1 : end + 1]], dtype=mx.int32)
        logits = model(x)
        loss = nn.losses.cross_entropy(logits, y, reduction="sum")
        mx.eval(loss)
        total_nats += float(loss.item())
        total_tokens += end - start
        total_bytes += tok.total_byte_len(val_stream[start + 1 : end + 1])

    mean_loss = total_nats / max(1, total_tokens)
    val_bpb = total_nats / (math.log(2.0) * max(1, total_bytes))
    return mean_loss, val_bpb


def generate_samples_mlx(
    model: MLXModernGPT,
    tok: ByteBPETokenizer,
    prompt: str = "[트랜스포머 구조]",
    n_samples: int = 2,
    max_new_tokens: int = 64,
    temperature: float = 0.7,
    top_k: int = 40,
) -> list[str]:
    require_mlx()
    prefix = tok.encode(prompt, add_bos=True, add_eos=False)
    if len(prefix) > model.cfg.block_size - 1:
        prefix = prefix[-(model.cfg.block_size - 1) :]
    out: list[str] = []
    temp = max(temperature, 1e-4)
    for _ in range(n_samples):
        ids = list(prefix)
        for _ in range(max_new_tokens):
            cond = ids[-model.cfg.block_size :]
            logits = model(mx.array([cond], dtype=mx.int32))
            next_logits = logits[0, -1, :] / temp
            if top_k > 0:
                k = min(top_k, int(next_logits.shape[-1]))
                thresh = mx.min(mx.topk(next_logits, k))
                next_logits = mx.where(next_logits < thresh, -1e9, next_logits)
            next_id = int(mx.random.categorical(next_logits).item())
            if next_id == tok.bos_id:
                break
            ids.append(next_id)
        out.append(tok.decode(ids))
    return out


def _sample_batch_mlx(
    stream: list[int], batch_size: int, block_size: int, rng: random.Random
) -> tuple[Any, Any]:
    max_start = len(stream) - block_size - 1
    if max_start <= 0:
        eff_len = len(stream) - 1
        x_row = stream[:eff_len]
        y_row = stream[1 : eff_len + 1]
        return mx.array([x_row] * batch_size, dtype=mx.int32), mx.array([y_row] * batch_size, dtype=mx.int32)
    starts = [rng.randint(0, max_start) for _ in range(batch_size)]
    xb = mx.array([stream[s : s + block_size] for s in starts], dtype=mx.int32)
    yb = mx.array([stream[s + 1 : s + 1 + block_size] for s in starts], dtype=mx.int32)
    return xb, yb


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser(description="MiniBrain Apple Silicon MLX training CLI")
    args = parser.parse_args(argv)
    if not MLX_AVAILABLE:
        print(
            "[오류] Apple MLX(mlx)가 설치되어 있지 않습니다. M4 맥북에서 bash setup_mac.sh 실행 후 사용하세요.",
            file=sys.stderr,
        )
        return 2

    import mlx.optimizers as optim
    from mlx.utils import tree_flatten, tree_map

    mx.random.seed(args.seed)
    rng = random.Random(args.seed)
    grad_accum = max(1, int(args.grad_accum))

    if args.load is not None:
        base = args.load.resolve()
        meta = json.loads((base.with_suffix(".meta.json")).read_text(encoding="utf-8"))
        tok = ByteBPETokenizer.from_dict(meta["tokenizer"])
        cfg = ModelConfig.from_dict(meta["config"])
        model = MLXModernGPT(cfg)
        model.load_weights(str(base))
        if args.data_dir is not None:
            _, train_stream, val_stream, _ = load_cached_dataset(args.data_dir)
        else:
            docs = load_corpus(args.corpus)
            train_docs, val_docs = split_docs(docs, seed=args.seed)
            train_stream, _ = encode_stream(train_docs, tok)
            val_stream, _ = encode_stream(val_docs, tok)
    else:
        if args.data_dir is not None:
            tok, train_stream, val_stream, _ = load_cached_dataset(args.data_dir)
        else:
            docs = load_corpus(args.corpus)
            train_docs, val_docs = split_docs(docs, seed=args.seed)
            tok = ByteBPETokenizer.train("\n".join(train_docs), vocab_size=args.vocab_size)
            train_stream, _ = encode_stream(train_docs, tok)
            val_stream, _ = encode_stream(val_docs, tok)

        cfg = build_config(
            preset=args.preset,
            vocab_size=tok.vocab_size,
            norm=args.norm,
            pos=args.pos,
            mlp=args.mlp,
            attn=args.attn,
            sda_groups=args.sda_groups,
            n_experts=args.n_experts,
            moe_top_k=args.moe_top_k,
            moe_aux_coef=args.moe_aux_coef,
            n_kv_head=args.n_kv_head,
        )
        model = MLXModernGPT(cfg)

    mx.eval(model.parameters())
    param_count = sum(v.size for _, v in tree_flatten(model.parameters()))

    init_val_loss, init_val_bpb = evaluate_mlx(model, val_stream, tok)
    before = generate_samples_mlx(
        model,
        tok,
        prompt=args.prompt,
        n_samples=2,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temp,
        top_k=args.top_k,
    )

    if args.optim in ("muon", "adafactor"):
        print(f"[안내] MLX 백엔드는 현재 AdamW 옵티마이저로 학습합니다 ({args.optim}는 train_torch.py 지원).")

    optimizer = optim.AdamW(learning_rate=args.lr, weight_decay=0.01)

    def loss_fn(mdl: MLXModernGPT, x: Any, y: Any) -> Any:
        logits, aux = mdl.forward_with_aux(x)
        ce = nn.losses.cross_entropy(logits, y, reduction="mean")
        if aux is not None:
            return ce + mdl.cfg.moe_aux_coef * aux
        return ce

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    tokens_seen = 0
    step_logs: list[tuple[int, float]] = []
    use_budget = args.time_budget > 0.0 and args.steps > 0
    step_idx = 0

    t0 = time.monotonic()
    while True:
        if use_budget:
            elapsed_now = time.monotonic() - t0
            if step_idx > 0 and elapsed_now >= args.time_budget:
                break
            optimizer.learning_rate = cosine_lr_progress(elapsed_now / args.time_budget, args.lr)
        else:
            if step_idx >= args.steps:
                break
            optimizer.learning_rate = cosine_lr(step_idx, args.steps, args.lr)

        acc_grads = None
        acc_loss = 0.0
        for _ in range(grad_accum):
            xb, yb = _sample_batch_mlx(train_stream, args.batch_size, cfg.block_size, rng)
            loss, grads = loss_and_grad(model, xb, yb)
            mx.eval(loss, grads)
            acc_loss += float(loss.item()) / float(grad_accum)
            if acc_grads is None:
                acc_grads = grads
            else:
                acc_grads = tree_map(lambda a, b: a + b, acc_grads, grads)
            tokens_seen += args.batch_size * cfg.block_size

        if grad_accum > 1 and acc_grads is not None:
            inv_ga = 1.0 / float(grad_accum)
            acc_grads = tree_map(lambda g: g * inv_ga, acc_grads)

        optimizer.update(model, acc_grads)
        mx.eval(model.parameters(), optimizer.state)
        step_idx += 1

        if use_budget:
            if step_idx == 1 or step_idx % 20 == 0:
                step_logs.append((step_idx, acc_loss))
        elif step_idx == 1 or step_idx % max(1, args.steps // 4) == 0 or step_idx == args.steps:
            step_logs.append((step_idx, acc_loss))

    elapsed = max(1e-6, time.monotonic() - t0)
    final_val_loss, final_val_bpb = evaluate_mlx(model, val_stream, tok)

    print(
        f"MiniBrain MLX | device={mx.default_device()} | preset={args.preset} | params={param_count:,} "
        f"| vocab={tok.vocab_size} | attn={cfg.attn} | norm={cfg.norm} | pos={cfg.pos} | mlp={cfg.mlp} "
        f"| kv_heads={cfg.n_kv_head}/{cfg.n_head} | grad_accum={grad_accum}"
    )
    for i, s in enumerate(before, start=1):
        print(f"  before {i}: {s}")
    total_lbl = "budget" if use_budget else str(args.steps)
    for st, lv in step_logs:
        print(f"  step {st:4d}/{total_lbl:<6} | train_loss={lv:.4f}")

    print(f"STEPS_RUN={step_idx}")
    print(f"INIT_VAL_LOSS={init_val_loss:.4f}")
    print(f"FINAL_VAL_LOSS={final_val_loss:.4f}")
    print(f"INIT_VAL_BPB={init_val_bpb:.4f}")
    print(f"VAL_BPB={final_val_bpb:.4f}")
    print(f"TOK_PER_SEC={tokens_seen / elapsed:.1f}")
    print(f"ELAPSED_SEC={elapsed:.2f}")

    if args.samples > 0:
        after = generate_samples_mlx(
            model,
            tok,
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
        model.save_weights(str(out_path))
        meta = {"config": cfg.to_dict(), "tokenizer": tok.to_dict()}
        out_path.with_suffix(".meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"CHECKPOINT_SAVED={out_path}")

    return 0


if __name__ == "__main__":
    from .cli_common import make_stdio_safe

    make_stdio_safe()
    sys.exit(main())
