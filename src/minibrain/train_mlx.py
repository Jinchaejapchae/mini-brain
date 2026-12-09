"""Native Apple Silicon MLX training CLI sharing flags and VAL_BPB metrics with train_torch."""

from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

from .bpe import ByteBPETokenizer
from .config import ModelConfig, build_config
from .data import encode_stream, load_corpus, split_docs
from .model_mlx import MLXModernGPT, MLX_AVAILABLE, mx, nn, require_mlx
from .optim_torch import cosine_lr
from .train_torch import build_arg_parser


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
    prompt: str = "",
    n_samples: int = 2,
    max_new_tokens: int = 64,
    temperature: float = 0.8,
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
            next_id = int(mx.random.categorical(next_logits).item())
            if next_id == tok.bos_id:
                break
            ids.append(next_id)
        out.append(tok.decode(ids))
    return out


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
    from mlx.utils import tree_flatten

    mx.random.seed(args.seed)
    rng = random.Random(args.seed)
    docs = load_corpus(args.corpus)
    train_docs, val_docs = split_docs(docs, seed=args.seed)

    if args.load is not None:
        base = args.load.resolve()
        meta = json.loads((base.with_suffix(".meta.json")).read_text(encoding="utf-8"))
        tok = ByteBPETokenizer.from_dict(meta["tokenizer"])
        cfg = ModelConfig.from_dict(meta["config"])
        model = MLXModernGPT(cfg)
        model.load_weights(str(base))
    else:
        tok = ByteBPETokenizer.train("\n".join(train_docs), vocab_size=args.vocab_size)
        cfg = build_config(
            preset=args.preset,
            vocab_size=tok.vocab_size,
            norm=args.norm,
            pos=args.pos,
            mlp=args.mlp,
            n_kv_head=args.n_kv_head,
        )
        model = MLXModernGPT(cfg)

    mx.eval(model.parameters())
    param_count = sum(v.size for _, v in tree_flatten(model.parameters()))
    train_stream, _ = encode_stream(train_docs, tok)
    val_stream, _ = encode_stream(val_docs, tok)

    init_val_loss, init_val_bpb = evaluate_mlx(model, val_stream, tok)
    before = generate_samples_mlx(model, tok, prompt=args.prompt, n_samples=2)

    if args.optim == "muon":
        print("[안내] MLX 백엔드는 현재 AdamW 옵티마이저로 학습합니다 (Muon 직교화는 train_torch.py 지원).")

    optimizer = optim.AdamW(learning_rate=args.lr, weight_decay=0.01)

    def loss_fn(mdl: MLXModernGPT, x: Any, y: Any) -> Any:
        logits = mdl(x)
        return nn.losses.cross_entropy(logits, y, reduction="mean")

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    max_start = max(1, len(train_stream) - cfg.block_size - 1)
    tokens_seen = 0
    step_logs: list[tuple[int, float]] = []

    t0 = time.monotonic()
    for step in range(args.steps):
        optimizer.learning_rate = cosine_lr(step, args.steps, args.lr)
        starts = [rng.randint(0, max_start) for _ in range(args.batch_size)]
        xb = mx.array([train_stream[s : s + cfg.block_size] for s in starts], dtype=mx.int32)
        yb = mx.array([train_stream[s + 1 : s + 1 + cfg.block_size] for s in starts], dtype=mx.int32)
        loss, grads = loss_and_grad(model, xb, yb)
        optimizer.update(model, grads)
        mx.eval(model.parameters(), optimizer.state, loss)
        tokens_seen += args.batch_size * cfg.block_size
        if step == 0 or (step + 1) % max(1, args.steps // 4) == 0 or step == args.steps - 1:
            step_logs.append((step + 1, float(loss.item())))

    elapsed = max(1e-6, time.monotonic() - t0)
    final_val_loss, final_val_bpb = evaluate_mlx(model, val_stream, tok)

    print(
        f"MiniBrain MLX | device={mx.default_device()} | preset={args.preset} | params={param_count:,} "
        f"| vocab={tok.vocab_size} | norm={cfg.norm} | pos={cfg.pos} | mlp={cfg.mlp} "
        f"| kv_heads={cfg.n_kv_head}/{cfg.n_head}"
    )
    for i, s in enumerate(before, start=1):
        print(f"  before {i}: {s}")
    for st, lv in step_logs:
        print(f"  step {st:4d}/{args.steps:<4d} | train_loss={lv:.4f}")

    print(f"INIT_VAL_LOSS={init_val_loss:.4f}")
    print(f"FINAL_VAL_LOSS={final_val_loss:.4f}")
    print(f"INIT_VAL_BPB={init_val_bpb:.4f}")
    print(f"VAL_BPB={final_val_bpb:.4f}")
    print(f"TOK_PER_SEC={tokens_seen / elapsed:.1f}")
    print(f"ELAPSED_SEC={elapsed:.2f}")

    if args.samples > 0:
        after = generate_samples_mlx(model, tok, prompt=args.prompt, n_samples=args.samples)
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
    sys.exit(main())
