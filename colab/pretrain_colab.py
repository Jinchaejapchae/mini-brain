"""Turnkey Google Colab GPU pretraining runner for MiniBrain small (25M) and base (100M) presets."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from minibrain.config import PRESETS
from minibrain.data_prep import corpus_identity  # noqa: E402
from minibrain.safeio import sweep_stale_builds  # noqa: E402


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


def recommend_scale_config(
    vram_gb: float, requested_preset: str = "auto", attn: str = "gqa", mlp: str = "swiglu"
) -> dict[str, Any]:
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
        # Micro-batch 64 x accum 1 (same 64-sequence effective batch as the old 16 x 4, and the same windows: the RNG
        # draws the same 64 starts per step). Measured saved activations for `small` (26,354,176 params, vocab 8192,
        # block 256, fp16, no checkpointing) at batch 64: gqa/swiglu 4.23 GiB, moe 7.05 GiB, hybrid/sda ~30 GiB (OOM).
        # So 64 x 1 is used only for gqa + dense MLP; sda/hybrid/moe and `base` keep 16 x 4 (see below). Params + grads +
        # optimizer state add ~0.4 GB; a periodic checkpoint (weights + Muon momentum + Adam state) is ~230 MB.
        # Not exactly equivalent for moe (aux loss is computed per micro-batch), which is moot since moe keeps 16 x 4.
        cfg = {
            "tier": "T4_16GB",
            "preset": "small",
            "batch_size": 64,
            "grad_accum": 1,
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
    if cfg["tier"] == "T4_16GB" and (cfg["preset"] == "base" or attn in ("sda", "hybrid") or mlp == "moe"):
        # base needs ~4-5x the activation memory per sequence; sda/hybrid ~7x and moe ~1.7x that of gqa/swiglu: stay 16 x 4
        cfg["batch_size"], cfg["grad_accum"] = 16, 4
    return cfg


LEGACY_DATASET = "wiki-ko"
LEGACY_VOCAB = 2048


def checkpoint_name(
    preset: str, attn: str, mlp: str, dataset: str, vocab_size: int, pretok: str = "legacy"
) -> str:
    """Legacy name for the wiki-ko/v2048 run; otherwise embed dataset+vocab(+pretok) so --resume never loads a mismatched ckpt."""
    base = f"minibrain_{preset}_{attn}_{mlp}"
    if dataset == LEGACY_DATASET and vocab_size == LEGACY_VOCAB and pretok == "legacy":
        return f"{base}.pt"
    suffix = f"_{pretok}" if pretok != "legacy" else ""
    return f"{base}_{dataset}_v{vocab_size}{suffix}.pt"


def build_commands(args: argparse.Namespace, gpu: dict[str, Any]) -> dict[str, Any]:
    rec = recommend_scale_config(gpu["vram_gb"], requested_preset=args.preset)
    eff_attn = resolve_attn_for_tier(args.attn, rec["tier"])
    rec = recommend_scale_config(gpu["vram_gb"], requested_preset=args.preset, attn=eff_attn, mlp=args.mlp)  # batch depends on attn/mlp
    vocab_size = args.vocab_size if args.vocab_size > 0 else rec["vocab_size"]
    pretok = getattr(args, "pretok", "legacy")

    work_root = args.drive_dir.resolve() if args.drive_dir is not None else (REPO_ROOT / "runs" / "pretrain")
    pretok_suffix = f"_{pretok}" if pretok != "legacy" else ""
    data_dir = work_root / "data" / f"{args.dataset}_v{vocab_size}{pretok_suffix}"
    batch_size = args.batch_size if args.batch_size > 0 else rec["batch_size"]
    grad_accum = args.grad_accum if args.grad_accum > 0 else rec["grad_accum"]
    derived = False
    if args.batch_size > 0 and args.grad_accum <= 0:  # only --batch-size: aim for the tier's effective batch
        grad_accum = max(1, round(rec["batch_size"] * rec["grad_accum"] / args.batch_size))
        derived = True
    elif args.grad_accum > 0 and args.batch_size <= 0:  # only --grad-accum: keep the tier's micro-batch
        derived = True
    if derived:
        tier_eff = rec["batch_size"] * rec["grad_accum"]
        eff = batch_size * grad_accum
        block = PRESETS[rec["preset"]]["block_size"]
        note = "" if eff == tier_eff else f" (티어 기본 {tier_eff}과 다름 / differs from the tier default {tier_eff})"
        print(
            f"[안내] batch_size={batch_size} grad_accum={grad_accum} -> 유효 배치 {eff}시퀀스 = {eff * block}토큰/스텝 / "
            f"effective batch {eff} sequences = {eff * block} tokens/step{note}",
            flush=True,
        )
    ckpt_name = checkpoint_name(rec["preset"], eff_attn, args.mlp, args.dataset, vocab_size, pretok=pretok)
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
    if pretok != "legacy":
        prep_cmd.extend(["--pretok", pretok])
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
    if args.dropout is not None:  # forwarded whenever the user passed it (incl. 0.0, which overrides a checkpoint's dropout)
        train_cmd.extend(["--dropout", str(args.dropout)])
    if args.weight_decay != 0.01:
        train_cmd.extend(["--weight-decay", str(args.weight_decay)])
    # stability flags: forwarded only when non-default (getattr: callers may build their own Namespace)
    if getattr(args, "early_stop_evals", 0) > 0:
        train_cmd.extend(["--early-stop-evals", str(args.early_stop_evals)])
    if getattr(args, "early_stop_min_delta", 0.002) != 0.002:
        train_cmd.extend(["--early-stop-min-delta", str(args.early_stop_min_delta)])
    if getattr(args, "max_nonfinite_skips", 20) != 20:
        train_cmd.extend(["--max-nonfinite-skips", str(args.max_nonfinite_skips)])
    compile_mode = getattr(args, "compile_mode", "default")  # getattr: callers may build their own Namespace
    if rec["use_compile"] or args.compile:
        train_cmd.append("--compile")
        if compile_mode != "default":  # default == the trainer's own default; only forward an explicit choice
            train_cmd.extend(["--compile-mode", compile_mode])
    elif compile_mode != "default":
        print(f"WARNING: --compile-mode {compile_mode} is ignored because compile is off (pass --compile).", flush=True)
    will_resume = bool(args.resume) and not getattr(args, "fresh", False) and ckpt_path.is_file()
    if will_resume:
        train_cmd.extend(["--load", str(ckpt_path), "--resume"])

    return {
        "gpu": gpu,
        "recommended": rec,
        "attn": eff_attn,
        "vocab_size": vocab_size,
        "data_dir": str(data_dir),
        "checkpoint": str(ckpt_path),
        "will_resume": will_resume,
        "prep_cmd": prep_cmd,
        "train_cmd": train_cmd,
    }


def data_request(args: argparse.Namespace, vocab_size: int) -> dict[str, Any]:
    """Settings that determine the cached token streams (compared against meta.json of an existing cache)."""
    req: dict[str, Any] = {
        "dataset": args.dataset,
        "vocab_size_requested": int(vocab_size),
        "bpe_sample_bytes": int(args.bpe_sample_bytes),
        "seed": int(args.seed),
    }
    pretok = getattr(args, "pretok", "legacy")
    if pretok != "legacy":
        req["pretok"] = pretok
    if args.dataset == "hf":
        req["hf_dataset"] = args.hf_dataset or "wikimedia/wikipedia"
        req["hf_config"] = args.hf_config or None
        req["hf_max_docs"] = int(args.hf_max_docs)
        req["hf_split"] = args.hf_split
        req["hf_text_field"] = args.hf_text_field
    elif args.dataset in ("wiki-ko", "wiki-en"):
        req["wiki_articles"] = int(args.wiki_articles)
    elif args.dataset in ("local", "code"):
        corpus = args.corpus
        if corpus is None and args.dataset == "code":
            corpus = REPO_ROOT  # data_prep runs with cwd=REPO_ROOT, so that is its default code root
        req["corpus_id"] = corpus_identity(args.dataset, corpus)
    return req


def cache_rebuild_reason(data_dir: Path, request: dict[str, Any]) -> str | None:
    """None if the cache in data_dir is complete and matches the request; else a short reason to rebuild it."""
    if not ((data_dir / "train.bin").is_file() and (data_dir / "val.bin").is_file()):
        return "no_cache"
    try:
        meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            raise ValueError("meta.json is not an object")
    except (OSError, ValueError):
        return "meta_missing_or_unreadable"
    if not (data_dir / "bpe.json").is_file():
        return "bpe_json_missing"
    keys = ["dataset", "vocab_size_requested", "bpe_sample_bytes", "seed"]
    if "pretok" in request:
        keys.append("pretok")
    if request["dataset"] == "hf":
        keys += ["hf_dataset", "hf_config", "hf_max_docs", "hf_split", "hf_text_field"]
    elif request["dataset"] in ("wiki-ko", "wiki-en"):
        keys.append("wiki_articles")
    elif request["dataset"] in ("local", "code"):
        keys.append("corpus_id")
    for key in keys:
        if key == "corpus_id" and isinstance(meta.get(key), dict) and "sha256" not in meta[key]:
            # written by the path+mtime identity (PR #12): not comparable to the content hash -> reuse, but say so
            print(
                f"CACHE_WARN corpus_id 에 내용 해시(sha256)가 없는 이전 형식입니다(알 수 없음 → 재사용) / "
                f"old-format corpus_id without content hash (unknown -> reusing); dir={data_dir}",
                flush=True,
            )
            continue
        if key not in meta or (key in ("wiki_articles", "corpus_id") and meta[key] is None):
            if key in ("wiki_articles", "corpus_id"):  # legacy cache: value unknown, reuse but say so
                print(
                    f"CACHE_WARN {key} 정보가 없는 레거시 캐시입니다(알 수 없음 → 재사용) / "
                    f"legacy cache lacks {key} (unknown -> reusing); dir={data_dir}",
                    flush=True,
                )
                continue
            if key == "vocab_size_requested":  # legacy cache: fall back to the realised vocab size in meta
                if "vocab_size" in meta and int(meta["vocab_size"]) > int(request[key]):
                    return f"vocab_size meta={meta['vocab_size']} requested={request[key]}"
                continue
            if request["dataset"] == "hf" or key == "dataset":
                return f"meta_lacks_field {key}"
            continue
        if meta[key] != request[key]:
            return f"{key} meta={meta[key]!r} requested={request[key]!r}"
    return None


_OLD_CACHE_REASONS = ("meta_missing_or_unreadable", "bpe_json_missing")


def is_old_cache_reason(reason: str) -> bool:
    """True when the rebuild reason means the cache came from an older code version, not from a changed setting."""
    return reason in _OLD_CACHE_REASONS or reason.startswith("meta_lacks_field")


def resume_refusal_message(reason: str, data_dir: Path, ckpt: Any) -> str:
    """Bilingual refusal text for 'cache must be rebuilt but the plan would resume a checkpoint' (nothing is deleted)."""
    head = (
        f"[오류] 캐시를 다시 만들어야 하지만 기존 체크포인트를 이어 학습(--resume)하려 합니다 / "
        f"ERROR: the data cache must be rebuilt but the plan would --load/--resume an existing checkpoint.\n"
        f"  이유 / reason : {reason}\n"
        f"  캐시 폴더 / cache dir : {data_dir}\n"
        f"  체크포인트 / checkpoint : {ckpt}\n"
    )
    overwrite = (
        "--fresh 는 기존 체크포인트와 .best.pt 를 덮어씁니다 / "
        "--fresh OVERWRITES the existing checkpoint and .best.pt"
    )
    if is_old_cache_reason(reason):
        field = reason.split(" ", 1)[1] if reason.startswith("meta_lacks_field ") else None
        if reason == "meta_missing_or_unreadable":
            why_ko = "meta.json 이 없거나 읽을 수 없습니다: 이전 버전 코드가 만들었거나 손상된 캐시입니다(예: 쓰기 중단)"
            why_en = "meta.json is missing or unreadable: the cache was made by an older code version or is damaged (e.g. interrupted write)"
        else:
            what_ko = f"'{field}' 항목이 없습니다" if field else "필요한 메타데이터/파일이 없습니다"
            what_en = f"lacks '{field}'" if field else "lacks required metadata/files"
            why_ko = f"이 캐시는 이전 버전의 코드로 만들어져 {what_ko}"
            why_en = f"This cache was made by an older version of the code and {what_en}"
        return (
            head
            + f"  {why_ko}. 설정을 바꾼 것이 아니므로 되돌릴 설정이 없습니다. "
            f"아무것도 삭제하지 않았습니다 / nothing was deleted.\n"
            f"  {why_en}; "
            f"you changed no setting, so there is nothing to revert. 선택지 / options:\n"
            f"   1) --fresh 를 준다: 캐시를 다시 만들고 처음부터 학습 / pass --fresh to rebuild the cache and start training over "
            f"({overwrite})\n"
            f"   2) 체크포인트를 삭제하거나 이름을 바꾼다 / delete or rename the checkpoint\n"
            f"   3) --resume 을 뺀다 / drop --resume"
        )
    return (
        head
        + f"  토크나이저/데이터가 바뀌면 이어 학습이 깨집니다. 아무것도 삭제하지 않았습니다 / nothing was deleted. 선택지 / options:\n"
        f"   1) 바뀐 설정을 원래대로 되돌린다 / revert the changed setting\n"
        f"   2) 체크포인트를 삭제하거나 이름을 바꾼다 / delete or rename the checkpoint\n"
        f"   3) --resume 을 빼거나 --fresh 를 준다 (처음부터 새로 학습) / drop --resume, or pass --fresh to rebuild and start over "
        f"({overwrite})"
    )


def clear_cache_files(data_dir: Path) -> None:
    """Remove only this cache dir's own outputs so an interrupted rebuild is never mistaken for a valid cache."""
    for name in ("meta.json", "train.bin", "val.bin", "bpe.json"):
        try:
            (data_dir / name).unlink()
        except FileNotFoundError:
            pass
    sweep_stale_builds(data_dir, force=True)  # temp `.build-<pid>` dirs of killed data_prep runs (exact name pattern only)


def best_checkpoint_path(ckpt: Path) -> Path:
    """Where train_torch writes the best-val checkpoint for `ckpt` (<stem>.best<suffix>)."""
    return ckpt.with_name(f"{ckpt.stem}.best{ckpt.suffix}")


def rename_hint(src: Path | str, dst: Path | str) -> str:
    """Shell command that renames `src` to `dst`: `mv` with POSIX quoting, or `move "src" "dst"` on Windows.

    Windows form is for ORDINARY paths only (letters, digits, spaces, `.` `-` `_`, drive and separators): `move` with double
    quotes works unchanged in both cmd and PowerShell, which a PowerShell-only `Move-Item -LiteralPath '...'` would not (cmd has
    no such command and we cannot tell which shell the user runs). A path with PowerShell metacharacters (`$`, `[ ]`, backtick)
    or cmd's `%VAR%` needs extra escaping the hint does not do; the hint is advice, nothing runs it."""
    if sys.platform == "win32":
        q = lambda x: '"' + str(x).replace('"', '""') + '"'  # noqa: E731
        return f"move {q(src)} {q(dst)}"
    return f"mv {shlex.quote(str(src))} {shlex.quote(str(dst))}"


def warn_fresh_overwrites(ckpt: Path) -> list[Path]:
    """--fresh trains from scratch and saves over existing files: name each one in a WARNING. Never deletes/renames."""
    existing = [p for p in (ckpt, best_checkpoint_path(ckpt)) if p.is_file()]
    if not existing:
        return existing
    print(
        "WARNING: --fresh 는 아래 기존 파일을 덮어씁니다 (자동 삭제/이름 변경은 하지 않음) / "
        "--fresh will OVERWRITE these existing files (nothing is deleted or renamed automatically):",
        flush=True,
    )
    for p in existing:
        print(f"FRESH_OVERWRITES={p}", flush=True)
    print("  보관하려면 --fresh 로 실행하기 전에 이름을 바꾸세요 / to keep them, rename them before running with --fresh:", flush=True)
    for p in existing:
        print(f"  {rename_hint(p, Path(str(p) + '.bak'))}", flush=True)
    return existing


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
    parser.add_argument(
        "--pretok",
        default="legacy",
        choices=["legacy", "gpt2"],
        help="Tokenizer pre-splitter ('gpt2' required for exact GGUF / minibrain-rs parity; default 'legacy')",
    )
    parser.add_argument("--vocab-size", type=int, default=0, help="0 = auto by GPU tier")
    parser.add_argument("--preset", default="auto", choices=["auto", "micro", "nano", "small", "base"])
    parser.add_argument("--attn", default="auto", choices=["auto", "gqa", "sda", "hybrid"])
    parser.add_argument("--mlp", default="swiglu", choices=["swiglu", "relu", "moe"])
    parser.add_argument("--optim", default="muon", choices=["adamw", "muon"])
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--time-budget", type=int, default=0, help="Wall-clock seconds for training (0 = use --steps)")
    parser.add_argument(
        "--dropout",
        type=float,
        default=None,
        help="Dropout in [0,1). Omitted: not forwarded (checkpoint value kept on resume, 0.0 for a fresh run)",
    )
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=0, help="0 = GPU tier default")
    parser.add_argument("--grad-accum", type=int, default=0, help="0 = GPU tier default")
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--max-val-tokens", type=int, default=8192)
    parser.add_argument(
        "--early-stop-evals",
        type=int,
        default=0,
        help="Stop after this many consecutive evals without a val-BPB gain > --early-stop-min-delta over the reference (0 = off; needs --eval-every > 0)",
    )
    parser.add_argument("--early-stop-min-delta", type=float, default=0.002, help="Minimum val-BPB gain that counts as improvement")
    parser.add_argument(
        "--max-nonfinite-skips",
        type=int,
        default=20,
        help="Stop (non-zero exit, last good checkpoint kept) after this many consecutive steps with a NaN/inf loss or gradient (<= 0 behaves like 1)",
    )
    parser.add_argument("--drive-dir", type=Path, default=None, help="Optional Google Drive persistence directory")
    parser.add_argument("--resume", action="store_true", default=False)
    parser.add_argument(
        "--fresh",
        action="store_true",
        default=False,
        help=(
            "Ignore an existing checkpoint (no --load/--resume) so a cache rebuild can start training over. "
            "WARNING: training then OVERWRITES the existing checkpoint and its .best.pt "
            "(경고: 기존 체크포인트와 .best.pt 를 덮어씁니다; 보관하려면 먼저 이름을 바꾸세요)"
        ),
    )
    parser.add_argument("--compile", action="store_true", default=False)
    parser.add_argument(
        "--compile-mode",
        default="default",
        choices=["default", "reduce-overhead", "max-autotune"],
        help=(
            "torch.compile mode (needs --compile / a compiling tier). 'default' = current behaviour. "
            "'reduce-overhead' = CUDA graphs: faster launches, but can misbehave with GradScaler/variable final batch, "
            "so it is never on by default."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", default=False)
    args = parser.parse_args(argv)
    if args.dropout is not None and not (0.0 <= args.dropout < 1.0):
        parser.error(f"--dropout must satisfy 0 <= dropout < 1 (got {args.dropout})")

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

    if args.fresh:
        warn_fresh_overwrites(Path(plan["checkpoint"]))

    if args.dry_run:
        print("PRETRAIN_PLAN_JSON=" + json.dumps(plan, ensure_ascii=False), flush=True)
        print("PRETRAIN_DRY_RUN_OK=1", flush=True)
        return 0

    child_env = dict(os.environ, PYTHONUNBUFFERED="1")
    data_dir = Path(plan["data_dir"])
    reason = cache_rebuild_reason(data_dir, data_request(args, plan["vocab_size"]))
    if reason is not None:
        if reason != "no_cache" and plan["will_resume"]:
            print(resume_refusal_message(reason, data_dir, plan["checkpoint"]), file=sys.stderr, flush=True)
            return 2
        if reason != "no_cache":
            print(f"CACHE_REBUILD reason={reason} dir={data_dir}", flush=True)
            clear_cache_files(data_dir)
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
    from minibrain.cli_common import make_stdio_safe

    make_stdio_safe()
    sys.exit(main())
