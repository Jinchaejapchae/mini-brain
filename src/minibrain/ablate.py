"""Fair fixed-seed PyTorch A/B ablation comparing Legacy GPT vs Modern + Muon."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import PRESETS
from .train_torch import run_training_torch


def run_ablation(
    preset: str = "micro",
    steps: int = 60,
    vocab_size: int = 512,
    batch_size: int = 8,
    lr: float = 3e-3,
    seed: int = 42,
    device: str = "auto",
    corpus: Path | None = None,
) -> list[dict]:
    preset_kv = PRESETS[preset]["n_kv_head"]
    preset_h = PRESETS[preset]["n_head"]
    variants = [
        ("legacy_gpt", "layer", "learned", "relu", preset_h, "adamw"),
        ("modern_adamw", "rms", "rope", "swiglu", preset_kv, "adamw"),
        ("modern_muon", "rms", "rope", "swiglu", preset_kv, "muon"),
    ]
    rows: list[dict] = []
    for label, norm, pos, mlp, kv_h, opt in variants:
        r = run_training_torch(
            preset=preset,
            norm=norm,
            pos=pos,
            mlp=mlp,
            n_kv_head=kv_h,
            vocab_size=vocab_size,
            optim_name=opt,
            steps=steps,
            batch_size=batch_size,
            lr=lr,
            seed=seed,
            device_str=device,
            corpus_path=corpus,
        )
        rows.append(
            {
                "variant": label,
                "params": r["params"],
                "init_bpb": r["init_val_bpb"],
                "final_bpb": r["final_val_bpb"],
                "elapsed_sec": r["elapsed_sec"],
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run fixed-seed Legacy vs Modern+Muon A/B ablation.")
    parser.add_argument("--preset", default="micro", choices=sorted(PRESETS))
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--corpus", type=Path, default=None)
    args = parser.parse_args(argv)

    rows = run_ablation(
        preset=args.preset,
        steps=args.steps,
        vocab_size=args.vocab_size,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        device=args.device,
        corpus=args.corpus,
    )
    base_bpb = rows[0]["final_bpb"]
    print(f"Ablation ({args.preset}, steps={args.steps}, seed={args.seed})")
    print("| Variant | Params | INIT_VAL_BPB | FINAL_VAL_BPB | Delta vs Legacy | Elapsed |")
    print("|---|---:|---:|---:|---:|---:|")
    for row in rows:
        delta = row["final_bpb"] - base_bpb
        print(
            f"| {row['variant']} | {row['params']:,} | {row['init_bpb']:.4f} | "
            f"{row['final_bpb']:.4f} | {delta:+.4f} | {row['elapsed_sec']:.2f}s |"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
