"""From-scratch ChatML Supervised Fine-Tuning (SFT) with assistant-only loss masking."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from . import mem_plan, tiers
from .brand import PRODUCT_NAME
from .bpe import ByteBPETokenizer
from .cli_common import cosine_lr
from .config import PRESETS, ModelConfig, build_config
from .model_torch import ModernGPT
from .optim_torch import build_optimizer, set_optimizer_lr
from .posttrain_data import (
    CHATML_END,
    DEFAULT_SYSTEM_PROMPT,
    format_chat_prompt,
    generate_reasoning_dataset,
    validate_system_text,
    resolve_system_prompt,
    system_prompt_arg,
)
from .safeio import CheckpointDiskError, exit_for_disk_error
from .train_torch import (
    generate_samples_torch,
    _uses_cpu_bf16_tier,
    resolve_amp_dtype,
    resolve_device,
    save_final_checkpoint,
    save_torch_checkpoint,
)

EXIT_BAD_DATA = 2  # too few SFT examples (usage-style error)


class TooFewExamplesError(ValueError):
    """The SFT data leaves no training (or validation) example. `.message` is the bilingual user-facing text."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


def check_sft_counts(n_train: int, n_val: int, source: str) -> None:
    if n_train >= 1 and n_val >= 1:
        return
    raise TooFewExamplesError(
        f"[오류] SFT 데이터가 너무 적습니다: {source} 에서 학습 {n_train}건, 검증 {n_val}건을 얻었습니다 "
        f"(학습·검증 각각 1건 이상, 보통은 3건 이상 필요). 예시를 더 추가하거나 --n-examples 를 늘리세요. "
        f"검증 파일을 따로 쓰려면 --val-data 를 지정하세요.\n"
        f"[ERROR] Too few SFT examples: {source} gave {n_train} train and {n_val} validation record(s) "
        f"(need at least 1 of each, 3+ recommended). Add more examples or raise --n-examples, "
        f"or pass a separate --val-data file."
    )


def encode_sft_example(
    tok: ByteBPETokenizer,
    user_prompt: str,
    assistant_response: str,
    block_size: int,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> tuple[list[int], list[int]]:
    """Tokenize ChatML example into (x, y) with prompt target positions strictly masked as -100."""
    prompt_str = format_chat_prompt(user_prompt, system_prompt=system_prompt)
    prompt_ids = tok.encode(prompt_str, add_bos=True, add_eos=False)
    resp_ids = tok.encode(assistant_response + CHATML_END, add_bos=False, add_eos=True)
    if not resp_ids:
        resp_ids = [tok.bos_id]

    max_full = block_size + 1
    if len(prompt_ids) + len(resp_ids) > max_full:
        min_resp = min(len(resp_ids), max(4, block_size // 3))
        max_prompt = max(1, max_full - min_resp)
        if len(prompt_ids) > max_prompt:
            if max_prompt == 1:
                prompt_ids = [tok.bos_id]
            else:
                prompt_ids = [tok.bos_id] + prompt_ids[-(max_prompt - 1) :]
        avail_resp = max(1, max_full - len(prompt_ids))
        resp_ids = resp_ids[:avail_resp]

    full = prompt_ids + resp_ids
    x = full[:-1]
    y = list(full[1:])
    mask_len = max(0, len(prompt_ids) - 1)
    for i in range(mask_len):
        y[i] = -100
    return x, y


def collate_sft_batch(
    examples: list[tuple[list[int], list[int]]],
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(x) for x, _ in examples)
    xb: list[list[int]] = []
    yb: list[list[int]] = []
    for x, y in examples:
        pad_n = max_len - len(x)
        xb.append(x + [pad_id] * pad_n)
        yb.append(y + [-100] * pad_n)
    return (
        torch.tensor(xb, dtype=torch.long, device=device),
        torch.tensor(yb, dtype=torch.long, device=device),
    )


def _extract_record(raw: dict[str, Any]) -> dict[str, str]:
    msgs = raw.get("messages")
    if isinstance(msgs, list):
        sys_txt = DEFAULT_SYSTEM_PROMPT
        user_txt = ""
        asst_txt = ""
        for msg in msgs:
            if not isinstance(msg, dict):
                continue
            role = msg.get("role")
            content = str(msg.get("content") or "")
            if role == "system":
                sys_txt = content
            elif role == "user":
                user_txt = content
            elif role == "assistant":
                asst_txt = content
        return {"system": sys_txt, "prompt": user_txt, "response": asst_txt}
    return {
        "system": str(raw.get("system") or DEFAULT_SYSTEM_PROMPT),
        "prompt": str(raw.get("prompt") or ""),
        "response": str(raw.get("response") or ""),
    }


def _read_jsonl_records(path: Path) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for line in path.resolve().read_text(encoding="utf-8").splitlines():
        clean = line.strip()
        if not clean:
            continue
        rec = _extract_record(json.loads(clean))
        if rec["prompt"] and rec["response"]:
            out.append(rec)
    return out


def load_sft_records(
    sft_data: Path | None = None,
    val_data: Path | None = None,
    n_examples: int = 120,
    seed: int = 42,
    system_prompt: str | None = None,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """`system_prompt` (None = leave records as they are) replaces the system text of every train/valid record."""
    train, val = _load_sft_records(sft_data, val_data, n_examples, seed)
    if system_prompt is not None:
        validate_system_text(system_prompt)
        train = [{**r, "system": system_prompt} for r in train]
        val = [{**r, "system": system_prompt} for r in val]
    return train, val


def _load_sft_records(
    sft_data: Path | None,
    val_data: Path | None,
    n_examples: int,
    seed: int,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    if sft_data is not None:
        all_train = _read_jsonl_records(sft_data)
        if val_data is not None:
            return all_train, _read_jsonl_records(val_data)
        sibling_val = sft_data.resolve().with_name("valid.jsonl")
        if sft_data.name == "train.jsonl" and sibling_val.is_file():
            return all_train, _read_jsonl_records(sibling_val)
        shuffled = list(all_train)
        random.Random(seed).shuffle(shuffled)
        n_val = max(2, min(len(shuffled) - 1, int(round(len(shuffled) * 0.15))))
        return shuffled[n_val:], shuffled[:n_val]

    raw = generate_reasoning_dataset(n_examples=n_examples, seed=seed)
    records = [{"system": r["system"], "prompt": r["prompt"], "response": r["response"]} for r in raw]
    random.Random(seed).shuffle(records)
    n_val = max(2, min(len(records) - 1, int(round(len(records) * 0.15))))
    return records[n_val:], records[:n_val]


@torch.no_grad()
def evaluate_sft_torch(
    model: ModernGPT,
    val_examples: list[tuple[list[int], list[int]]],
    pad_id: int,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
    batch_size: int = 8,
) -> float:
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for start in range(0, len(val_examples), batch_size):
        batch = val_examples[start : start + batch_size]
        x, y = collate_sft_batch(batch, pad_id=pad_id, device=device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits, _ = model(x)
        loss_sum = F.cross_entropy(
            logits.float().view(-1, logits.size(-1)),
            y.view(-1),
            ignore_index=-100,
            reduction="sum",
        )
        valid_tokens = int((y != -100).sum().item())
        total_loss += float(loss_sum.item())
        total_tokens += valid_tokens
    if was_training:
        model.train()
    return total_loss / max(1, total_tokens)


def _sft_forward_backward(
    model: ModernGPT,
    batch: list[tuple[list[int], list[int]]],
    pad_id: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    scaler: Any,
    accum: int,
) -> torch.Tensor:
    """Forward + backward for one optimizer step. accum == 1 is the plain full-batch path (unchanged). accum > 1 splits the
    sampled batch into micro-batches whose losses are weighted by their share of the supervised tokens, so the summed
    gradient equals the full-batch gradient (the loss is a mean over non-masked tokens) while peak memory shrinks."""
    if accum <= 1:
        x, y = collate_sft_batch(batch, pad_id=pad_id, device=device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            _, loss = model(x, y)
        assert loss is not None
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        return loss
    micro = -(-len(batch) // accum)
    n_total = max(1, sum(1 for _, y in batch for t in y if t != -100))
    total = torch.zeros((), dtype=torch.float32)
    for i in range(0, len(batch), micro):
        chunk = batch[i : i + micro]
        n_chunk = sum(1 for _, y in chunk for t in y if t != -100)
        if n_chunk == 0:  # nothing supervised here: its loss would be NaN (mean over zero tokens) and its weight is 0 anyway
            continue
        x, y = collate_sft_batch(chunk, pad_id=pad_id, device=device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            _, loss_c = model(x, y)
        assert loss_c is not None
        weighted = loss_c * (float(n_chunk) / float(n_total))
        if scaler is not None:
            scaler.scale(weighted).backward()
        else:
            weighted.backward()
        total = total + weighted.detach().float().cpu()
    return total


def run_sft_torch(
    load_path: Path | None = None,
    preset: str = "micro",
    vocab_size: int = 768,
    sft_data: Path | None = None,
    val_data: Path | None = None,
    n_examples: int = 120,
    steps: int = 60,
    batch_size: int = 8,
    lr: float = 2e-3,
    amp: str = "auto",
    device_str: str = "auto",
    seed: int = 42,
    save_path: Path | None = None,
    verbose: bool = False,
    dropout: float | None = None,
    skip_memory_check: bool = False,
    tier_profile: Any = None,
    system_prompt: str | None = None,
) -> dict[str, Any]:
    if dropout is not None and not (0.0 <= float(dropout) < 1.0):
        raise ValueError(f"--dropout must satisfy 0 <= dropout < 1 (got {dropout})")
    torch.manual_seed(seed)
    rng = random.Random(seed)
    device = resolve_device(device_str)
    amp_dtype, use_scaler = resolve_amp_dtype(amp, device, tier=_uses_cpu_bf16_tier(tier_profile))

    train_recs, val_recs = load_sft_records(
        sft_data=sft_data,
        val_data=val_data,
        n_examples=n_examples,
        seed=seed,
        system_prompt=system_prompt,
    )
    check_sft_counts(len(train_recs), len(val_recs), str(sft_data) if sft_data is not None else f"--n-examples {n_examples}")

    if load_path is not None:
        ckpt = torch.load(load_path.resolve(), map_location="cpu", weights_only=True)
        tok = ByteBPETokenizer.from_dict(ckpt["tokenizer"])
        cfg = ModelConfig.from_dict(ckpt["config"])
        if dropout is not None:
            cfg.dropout = float(dropout)  # explicit override (incl. 0.0); None inherits the checkpoint's
        model = ModernGPT(cfg).to(device)
        model.load_state_dict(ckpt["weights"])
        del ckpt  # restored: do not keep a second copy of the weights (and optimizer state) alive
    else:
        sft_corpus = "\n".join(
            format_chat_prompt(r["prompt"], r["system"]) + r["response"] + CHATML_END
            for r in train_recs
        )
        tok = ByteBPETokenizer.train(sft_corpus, vocab_size=vocab_size)
        cfg = build_config(preset=preset, vocab_size=tok.vocab_size)
        if dropout is not None:
            cfg.dropout = float(dropout)
        model = ModernGPT(cfg).to(device)

    train_ex = [
        encode_sft_example(tok, r["prompt"], r["response"], cfg.block_size, r["system"])
        for r in train_recs
    ]
    val_ex = [
        encode_sft_example(tok, r["prompt"], r["response"], cfg.block_size, r["system"])
        for r in val_recs
    ]

    param_count = model.count_parameters()
    tiers.report_model(tier_profile, cfg, param_count, tok.vocab_size, source="load" if load_path is not None else "data")
    eval_bs = batch_size
    sft_accum = 1
    if device.type in ("cpu", "mps"):  # pre-flight RAM check before grads / optimizer state / activations exist
        plan = mem_plan.plan_batch(
            cfg,
            param_count,
            batch_size,
            1,
            batch_size,
            held_bytes=4 * param_count,
            preset=None if load_path is not None else preset,
            stage="sft",
            skip=skip_memory_check,
            bf16=amp_dtype == torch.bfloat16 and device.type == "cpu",
        )
        if plan.changed:
            print(plan.note, flush=True)
            sft_accum = plan.grad_accum  # the sampled batch is split into this many equal micro-batches
            eval_bs = plan.eval_batch
    if verbose:
        print(
            f"{PRODUCT_NAME} SFT | device={device} | params={param_count:,} "
            f"| train={len(train_ex)} | val={len(val_ex)} | steps={steps}",
            flush=True,
        )

    init_val_loss = evaluate_sft_torch(
        model, val_ex, pad_id=tok.bos_id, device=device, amp_dtype=amp_dtype, batch_size=eval_bs
    )
    optimizer = build_optimizer(model, optim_name="adamw", lr=lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=True) if use_scaler else None

    model.train()
    step_logs: list[tuple[int, float]] = []
    log_every = 10 if steps > 20 else max(1, steps // 4)
    t0 = time.monotonic()
    oom_retries = 0
    for step_idx in range(steps):
        lr_t = cosine_lr(step_idx, max(1, steps), lr)
        set_optimizer_lr(optimizer, lr_t)
        batch = [train_ex[rng.randrange(len(train_ex))] for _ in range(batch_size)]
        optimizer.zero_grad(set_to_none=True)
        while True:  # normally one pass; repeated with a smaller micro-batch only after a real out-of-memory error
            oom_exc: BaseException | None = None
            try:
                loss = _sft_forward_backward(model, batch, tok.bos_id, device, amp_dtype, scaler, sft_accum)
            except Exception as exc:  # noqa: BLE001 - only OOM is handled
                if not mem_plan.is_oom_error(exc):
                    raise
                oom_exc = exc
            if oom_exc is None:
                break
            oom_retries += 1
            if sft_accum >= len(batch) or oom_retries > mem_plan.MAX_OOM_RETRIES:
                print(mem_plan.oom_giveup_message("sft"), file=sys.stderr, flush=True)
                raise oom_exc
            new_accum = min(len(batch), sft_accum * 2)
            print(
                mem_plan.oom_retry_message(
                    "sft", -(-len(batch) // sft_accum), -(-len(batch) // new_accum), sft_accum, new_accum, oom_retries, mem_plan.MAX_OOM_RETRIES
                ),
                flush=True,
            )
            sft_accum = new_accum
            oom_exc = None
            optimizer.zero_grad(set_to_none=True)
            mem_plan.release_memory()
        if scaler is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        step_num = step_idx + 1
        if step_num == 1 or step_num % log_every == 0 or step_num == steps:
            loss_val = float(loss.item())
            step_logs.append((step_num, loss_val))
            if verbose:
                print(f"  step {step_num:4d}/{steps:<4} | sft_loss={loss_val:.4f}", flush=True)

    elapsed = max(1e-6, time.monotonic() - t0)
    final_val_loss = evaluate_sft_torch(
        model, val_ex, pad_id=tok.bos_id, device=device, amp_dtype=amp_dtype, batch_size=eval_bs
    )

    saved_path: Path | None = None
    if save_path is not None:
        saved_path, _ = save_final_checkpoint(
            save_path, cfg, tok, model, optimizer, {"stage": "sft", "steps": steps, "sft_val_loss": final_val_loss}
        )

    return {
        "model": model,
        "tokenizer": tok,
        "config": cfg,
        "device": str(device),
        "params": param_count,
        "train_examples": len(train_ex),
        "valid_examples": len(val_ex),
        "steps_run": steps,
        "init_val_loss": init_val_loss,
        "final_val_loss": final_val_loss,
        "elapsed_sec": elapsed,
        "step_logs": step_logs,
        "sample_prompt": val_recs[0]["prompt"],
        "sample_system": val_recs[0]["system"],
        "saved_path": saved_path,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=f"{PRODUCT_NAME} PyTorch ChatML SFT CLI")
    parser.add_argument("--load", type=Path, default=None)
    parser.add_argument("--preset", default="micro", choices=sorted(PRESETS))
    parser.add_argument("--vocab-size", type=int, default=768)
    parser.add_argument("--sft-data", type=Path, default=None)
    parser.add_argument("--val-data", type=Path, default=None)
    parser.add_argument("--n-examples", type=int, default=120)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--amp", default="auto", choices=["auto", "bf16", "fp16", "none"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save", type=Path, default=None)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument(
        "--dropout",
        type=float,
        default=None,
        help="Dropout in [0,1). Omitted: inherit the checkpoint's (0.0 for a fresh run); explicit value overrides",
    )
    parser.add_argument("--skip-memory-check", action="store_true", default=False, help="Skip the pre-flight RAM estimate")
    parser.add_argument(
        "--system-prompt",
        type=system_prompt_arg,
        default="default",
        metavar="{default,compact,TEXT}",
        help="Replace the system prompt of all SFT records: 'default' keeps the data as is, 'compact' is short (for "
        "1-4B/4k models), anything else is literal text. Use only when training anew; old models were trained with default",
    )
    tiers.add_tier_args(parser)
    args = parser.parse_args(argv)
    if args.dropout is not None and not (0.0 <= args.dropout < 1.0):
        parser.error(f"--dropout must satisfy 0 <= dropout < 1 (got {args.dropout})")
    tiers.apply_tier(args, parser, argv, tiers.SFT_MAPPING)  # no --tier: nothing changes
    try:
        return _main_run(args)
    except TooFewExamplesError as err:
        mem_plan.fail_exit(err.message, EXIT_BAD_DATA)
    except mem_plan.MemoryPlanError as err:
        mem_plan.fail_exit(err.message, err.exit_code)
    except CheckpointDiskError as err:
        exit_for_disk_error(err)
    return 1  # pragma: no cover


def _main_run(args: Any) -> int:
    res = run_sft_torch(
        load_path=args.load,
        preset=args.preset,
        vocab_size=args.vocab_size,
        sft_data=args.sft_data,
        val_data=args.val_data,
        n_examples=args.n_examples,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        amp=args.amp,
        device_str=args.device,
        dropout=args.dropout,
        seed=args.seed,
        save_path=args.save,
        verbose=True,
        skip_memory_check=args.skip_memory_check,
        tier_profile=args.tier_profile,
        system_prompt=None if args.system_prompt == "default" else resolve_system_prompt(args.system_prompt),
    )

    print(f"STEPS_RUN={res['steps_run']}")
    print(f"SFT_INIT_VAL_LOSS={res['init_val_loss']:.4f}")
    print(f"SFT_FINAL_VAL_LOSS={res['final_val_loss']:.4f}")
    print(f"ELAPSED_SEC={res['elapsed_sec']:.2f}")

    if args.samples > 0:
        chat_prefix = format_chat_prompt(res["sample_prompt"], res["sample_system"])
        gens = generate_samples_torch(
            res["model"],
            res["tokenizer"],
            torch.device(res["device"]),
            prompt=chat_prefix,
            n_samples=args.samples,
            max_new_tokens=64,
            temperature=0.6,
            top_k=30,
            kv_cache=args.kv_cache_on,
        )
        for i, g in enumerate(gens, start=1):
            print(f"  sample {i}: {g}")

    if res["saved_path"] is not None:
        print(f"CHECKPOINT_SAVED={res['saved_path']}")
    return 0


if __name__ == "__main__":
    from .cli_common import make_stdio_safe

    make_stdio_safe()
    sys.exit(main())
