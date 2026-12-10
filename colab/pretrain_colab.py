"""Turnkey Google Colab GPU pretraining runner for MiniBrain small (25M) and base (100M) presets."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def detect_gpu_profile() -> dict[str, Any]:
    """Detect NVIDIA CUDA GPU name and VRAM in GiB cleanly without crashing on CPU."""
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            vram_gb = round(float(props.total_memory) / float(1024**3), 2)
            return {
                "has_cuda": True,
                "gpu_name": str(torch.cuda.get_device_name(0)),
                "vram_gb": vram_gb,
                "bf16_supported": bool(torch.cuda.is_bf16_supported()),
            }
    except Exception:
        pass
    return {"has_cuda": False, "gpu_name": "CPU", "vram_gb": 0.0, "bf16_supported": False}


def resolve_attn_for_tier(requested_attn: str, tier: str) -> str:
    """Resolve attention mechanism by GPU tier (T4 defaults to fast CUDA SDPA 'gqa'; L4/A100 use 'hybrid')."""
    if requested_attn != "auto":
        return requested_attn
    if tier in ("A100_40GB+", "L4_24GB"):
        return "hybrid"
    return "gqa"


def recommend_scale_config(vram_gb: float, requested_preset: str = "auto") -> dict[str, Any]:
    """Choose sensible Colab GPU defaults based on available VRAM (T4 16GB / L4 24GB / A100 40GB+)."""
    if vram_gb >= 36.0:
        cfg: dict[str, Any] = {
            "tier": "A100_40GB+",
            "preset": "base",
            "batch_size": 32,
            "grad_accum": 4,
            "amp": "bf16",
            "use_compile": True,
            "vocab_size": 4096,
        }
    elif vram_gb >= 20.0:
        cfg = {
            "tier": "L4_24GB",
            "preset": "small",
            "batch_size": 32,
            "grad_accum": 2,
            "amp": "bf16",
            "use_compile": False,
            "vocab_size": 4096,
        }
    elif vram_gb > 0.0:
        cfg = {
            "tier": "T4_16GB",
            "preset": "small",
            "batch_size": 16,
            "grad_accum": 4,
            "amp": "fp16",
            "use_compile": False,
            "vocab_size": 2048,
        }
    else:
        cfg = {
            "tier": "CPU_FALLBACK",
            "preset": "micro",
            "batch_size": 8,
            "grad_accum": 2,
            "amp": "none",
            "use_compile": False,
            "vocab_size": 1024,
        }

    if requested_preset != "auto":
        cfg["preset"] = requested_preset
    return cfg


LEGACY_DATASET = "wiki-ko"
LEGACY_VOCAB = 2048


def checkpoint_name(preset: str, attn: str, mlp: str, dataset: str, vocab_size: int) -> str:
    """Legacy name for the wiki-ko/v2048 run; otherwise embed dataset+vocab so --resume never loads a mismatched ckpt."""
    base = f"minibrain_{preset}_{attn}_{mlp}"
    if dataset == LEGACY_DATASET and vocab_size == LEGACY_VOCAB:
        return f"{base}.pt"
    return f"{base}_{dataset}_v{vocab_size}.pt"


def build_commands(args: argparse.Namespace, gpu: dict[str, Any]) -> dict[str, Any]:
    rec = recommend_scale_config(gpu["vram_gb"], requested_preset=args.preset)
    eff_attn = resolve_attn_for_tier(args.attn, rec["tier"])
    vocab_size = args.vocab_size if args.vocab_size > 0 else rec["vocab_size"]

    work_root = args.drive_dir.resolve() if args.drive_dir is not None else (REPO_ROOT / "runs" / "pretrain")
    data_dir = work_root / "data" / f"{args.dataset}_v{vocab_size}"
    batch_size = args.batch_size if args.batch_size > 0 else rec["batch_size"]
    grad_accum = args.grad_accum if args.grad_accum > 0 else rec["grad_accum"]
    ckpt_name = checkpoint_name(rec["preset"], eff_attn, args.mlp, args.dataset, vocab_size)
    ckpt_path = work_root / "checkpoints" / ckpt_name

    prep_cmd = [
        sys.executable,
        "-u",
        "-m",
        "minibrain.data_prep",
        "--dataset",
        args.dataset,
        "--out",
        str(data_dir),
        "--vocab-size",
        str(vocab_size),
        "--bpe-sample-bytes",
        str(args.bpe_sample_bytes),
        "--wiki-articles",
        str(args.wiki_articles),
        "--seed",
        str(args.seed),
    ]
    if args.corpus is not None:
        prep_cmd.extend(["--corpus", str(args.corpus.resolve())])
    if args.dataset == "hf":
        prep_cmd.extend(
            [
                "--hf-dataset",
                args.hf_dataset or "wikimedia/wikipedia",
                "--hf-split",
                args.hf_split,
                "--hf-text-field",
                args.hf_text_field,
                "--hf-max-docs",
                str(args.hf_max_docs),
            ]
        )
        if args.hf_config:
            prep_cmd.extend(["--hf-config", args.hf_config])

    train_cmd = [
        sys.executable,
        "-u",
        "-m",
        "minibrain.train_torch",
        "--data-dir",
        str(data_dir),
        "--preset",
        str(rec["preset"]),
        "--attn",
        eff_attn,
        "--mlp",
        args.mlp,
        "--optim",
        args.optim,
        "--steps",
        str(args.steps),
        "--batch-size",
        str(batch_size),
        "--grad-accum",
        str(grad_accum),
        "--lr",
        str(args.lr),
        "--amp",
        str(rec["amp"]),
        "--save",
        str(ckpt_path),
        "--save-every",
        str(args.save_every),
        "--eval-every",
        str(args.eval_every),
        "--max-val-tokens",
        str(args.max_val_tokens),
        "--seed",
        str(args.seed),
    ]
    if args.time_budget > 0:
        train_cmd.extend(["--time-budget", str(args.time_budget)])
    if args.dropout != 0.0:
        train_cmd.extend(["--dropout", str(args.dropout)])
    if args.weight_decay != 0.01:
        train_cmd.extend(["--weight-decay", str(args.weight_decay)])
    if rec["use_compile"] or args.compile:
        train_cmd.append("--compile")
    if args.resume and ckpt_path.is_file():
        train_cmd.extend(["--load", str(ckpt_path), "--resume"])

    return {
        "gpu": gpu,
        "recommended": rec,
        "attn": eff_attn,
        "vocab_size": vocab_size,
        "data_dir": str(data_dir),
        "checkpoint": str(ckpt_path),
        "prep_cmd": prep_cmd,
        "train_cmd": train_cmd,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Colab GPU pretraining launcher for MiniBrain Step 5.")
    parser.add_argument(
        "--dataset",
        default="wiki-ko",
        choices=["wiki-ko", "wiki-en", "hf", "starter", "local", "code"],
    )
    parser.add_argument("--corpus", type=Path, default=None)
    parser.add_argument("--hf-dataset", default=None)
    parser.add_argument("--hf-config", default=None)
    parser.add_argument("--hf-split", default="train")
    parser.add_argument("--hf-text-field", default="text")
    parser.add_argument("--hf-max-docs", type=int, default=20000)
    parser.add_argument("--wiki-articles", type=int, default=600)
    parser.add_argument("--bpe-sample-bytes", type=int, default=2_097_152)
    parser.add_argument("--vocab-size", type=int, default=0, help="0 = auto by GPU tier")
    parser.add_argument("--preset", default="auto", choices=["auto", "micro", "nano", "small", "base"])
    parser.add_argument("--attn", default="auto", choices=["auto", "gqa", "sda", "hybrid"])
    parser.add_argument("--mlp", default="swiglu", choices=["swiglu", "relu", "moe"])
    parser.add_argument("--optim", default="muon", choices=["adamw", "muon"])
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--time-budget", type=int, default=0, help="Wall-clock seconds for training (0 = use --steps)")
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=0, help="0 = GPU tier default")
    parser.add_argument("--grad-accum", type=int, default=0, help="0 = GPU tier default")
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--max-val-tokens", type=int, default=8192)
    parser.add_argument("--drive-dir", type=Path, default=None, help="Optional Google Drive persistence directory")
    parser.add_argument("--resume", action="store_true", default=False)
    parser.add_argument("--compile", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", default=False)
    args = parser.parse_args(argv)

    gpu = detect_gpu_profile()
    plan = build_commands(args, gpu)

    print(f"GPU_PROFILE={gpu['gpu_name']} ({gpu['vram_gb']} GiB)", flush=True)
    print(
        f"SCALE_PRESET={plan['recommended']['preset']} | ATTN={plan['attn']} "
        f"| TIER={plan['recommended']['tier']} | AMP={plan['recommended']['amp']}",
        flush=True,
    )
    if args.attn == "auto" and plan["attn"] == "gqa" and plan["recommended"]["tier"] == "T4_16GB":
        print(
            "[안내] T4(16GB)에서는 fused CUDA SDPA 속도 최적화를 위해 --attn gqa를 기본 선택합니다 "
            "(SDA 실험 시 --attn hybrid 지정 가능).",
            flush=True,
        )
    print("PREP_CMD=" + " ".join(plan["prep_cmd"]), flush=True)
    print("TRAIN_CMD=" + " ".join(plan["train_cmd"]), flush=True)

    if args.dry_run:
        print("PRETRAIN_PLAN_JSON=" + json.dumps(plan, ensure_ascii=False), flush=True)
        print("PRETRAIN_DRY_RUN_OK=1", flush=True)
        return 0

    child_env = dict(os.environ, PYTHONUNBUFFERED="1")
    data_dir = Path(plan["data_dir"])
    if not ((data_dir / "train.bin").is_file() and (data_dir / "val.bin").is_file()):
        sys.stdout.flush()
        p_prep = subprocess.run(plan["prep_cmd"], cwd=REPO_ROOT, env=child_env, check=False)
        if p_prep.returncode != 0:
            return p_prep.returncode
    else:
        print(f"[재사용] 기존 바이너리 캐시를 사용합니다: {data_dir}", flush=True)

    sys.stdout.flush()
    p_train = subprocess.run(plan["train_cmd"], cwd=REPO_ROOT, env=child_env, check=False)
    return p_train.returncode


if __name__ == "__main__":
    sys.exit(main())
