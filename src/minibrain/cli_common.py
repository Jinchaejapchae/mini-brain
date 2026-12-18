"""Shared zero-dependency CLI parser and cosine LR schedule helpers for PyTorch & MLX."""

from __future__ import annotations

import argparse
import math
from pathlib import Path


def cosine_lr_progress(
    progress: float,
    max_lr: float,
    min_lr_ratio: float = 0.1,
    warmup_ratio: float = 0.1,
) -> float:
    """Cosine decay with linear warmup over normalized progress in [0.0, 1.0]."""
    p = min(1.0, max(0.0, float(progress)))
    if warmup_ratio > 0.0 and p < warmup_ratio:
        return max_lr * max(0.05, p / warmup_ratio)
    span = max(1e-9, 1.0 - warmup_ratio)
    decay_p = min(1.0, max(0.0, (p - warmup_ratio) / span))
    cosine = 0.5 * (1.0 + math.cos(math.pi * decay_p))
    return max_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def cosine_lr(
    step: int,
    total_steps: int,
    max_lr: float,
    min_lr_ratio: float = 0.1,
    warmup_ratio: float = 0.1,
) -> float:
    if total_steps <= 1:
        return max_lr
    warmup = max(1, int(total_steps * warmup_ratio))
    if step < warmup:
        return max_lr * float(step + 1) / float(warmup)
    progress = float(step - warmup) / float(max(1, total_steps - warmup))
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return max_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def build_arg_parser(description: str = "MiniBrain training CLI") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--preset", default="micro", choices=["micro", "nano", "small", "base"])
    parser.add_argument("--norm", default="rms", choices=["rms", "layer"])
    parser.add_argument("--pos", default="rope", choices=["rope", "learned"])
    parser.add_argument("--mlp", default="swiglu", choices=["swiglu", "relu", "moe"])
    parser.add_argument("--attn", default="gqa", choices=["gqa", "sda", "hybrid"])
    parser.add_argument("--sda-groups", type=int, default=4)
    parser.add_argument("--n-experts", type=int, default=4)
    parser.add_argument("--moe-top-k", type=int, default=2)
    parser.add_argument("--moe-aux-coef", type=float, default=0.01)
    parser.add_argument("--n-kv-head", type=int, default=None)
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument(
        "--optim",
        default="adamw",
        choices=["adamw", "muon", "adafactor"],
        help="adamw (default), muon, or adafactor (opt-in: no momentum + factored 2nd moment, less RAM; long-run quality not verified)",
    )
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--time-budget", type=float, default=0.0, help="Fixed wall-clock seconds (>0 overrides --steps)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--corpus", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=None, help="Pre-tokenized dataset directory from data_prep")
    parser.add_argument("--prompt", default="[트랜스포머 구조]")
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--temp", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--save", type=Path, default=None)
    parser.add_argument("--load", type=Path, default=None)
    parser.add_argument("--amp", default="auto", choices=["auto", "bf16", "fp16", "none"])
    parser.add_argument("--compile", action="store_true", default=False)
    parser.add_argument("--save-every", type=int, default=0, help="Save resumable checkpoint every N steps to --save")
    parser.add_argument("--eval-every", type=int, default=0, help="Evaluate VAL_BPB every N steps (0=only start/end)")
    parser.add_argument("--resume", action="store_true", default=False, help="Restore optimizer & step state from --load")
    parser.add_argument("--max-val-tokens", type=int, default=0, help="Cap validation tokens per eval (0=full stream)")
    return parser


def make_stdio_safe() -> None:
    """Keep a CLI alive when stdout/stderr cannot encode what it prints (e.g. Korean text into a Windows cp1252 pipe).

    Only the error handler changes (`errors="replace"`); the encoding is never touched, so output on a working UTF-8
    terminal or pipe is byte-identical to before. Streams without `reconfigure` (replaced or wrapped) are left alone.
    """
    import sys

    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(errors="replace")
        except Exception:  # noqa: BLE001 - never let a cosmetic safeguard stop a CLI
            pass
