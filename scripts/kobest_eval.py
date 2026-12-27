"""KoBEST zero-shot scores for a Nouslet checkpoint (BoolQ, COPA, HellaSwag, SentiNeg, WiC).

Each choice is scored by the log-likelihood the model gives it after the prompt, as lm-evaluation-harness
does for its `kobest_*` tasks (same prompts and choice words), so the numbers can be set beside published
zero-shot results. HellaSwag uses length-normalised scores (acc_norm). KoBEST's headline metric is macro F1.

    python scripts/kobest_eval.py --load runs/high_base.pt --data-dir kobest/ [--limit 200] [--out kobest.json]

`--data-dir` holds `<task>_test.parquet` from the skt/kobest_v1 dataset on Hugging Face (CC BY-SA 4.0):
https://huggingface.co/api/datasets/skt/kobest_v1/parquet/<task>/test/0.parquet
Prompts follow lm-evaluation-harness `lm_eval/tasks/kobest` (they may change upstream)."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable

TASKS = ("boolq", "copa", "hellaswag", "sentineg", "wic")


def task_items(task: str, row: dict[str, Any]) -> tuple[str, list[str], int]:
    """(context, choices, gold index) for one KoBEST row."""
    if task == "boolq":
        return f"{row['paragraph']} 질문: {row['question']} 답변: ", ["아니오", "예"], int(row["label"])
    if task == "copa":
        connector = {"원인": " 왜냐하면", "결과": " 그래서"}[row["question"].strip()]
        premise = row["premise"].strip()
        if premise.endswith("."):
            premise = premise[:-1]
        return premise + connector, [" " + row["alternative_1"], " " + row["alternative_2"]], int(row["label"])
    if task == "hellaswag":
        return row["context"], [" " + row[f"ending_{i}"] for i in range(1, 5)], int(row["label"])
    if task == "sentineg":
        return f"문장: {row['sentence']} 긍부정:", [" 부정", " 긍정"], int(row["label"])
    if task == "wic":
        text = f"문장1: {row['context_1']} 문장2: {row['context_2']} 두 문장에서 {row['word']}가 같은 뜻으로 쓰였나?"
        return text, [" 아니오", " 예"], int(row["label"])
    raise ValueError(task)


def macro_f1(golds: list[int], preds: list[int], n_classes: int) -> float:
    scores = []
    for c in range(n_classes):
        tp = sum(1 for g, p in zip(golds, preds) if g == c and p == c)
        fp = sum(1 for g, p in zip(golds, preds) if g != c and p == c)
        fn = sum(1 for g, p in zip(golds, preds) if g == c and p != c)
        scores.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return sum(scores) / n_classes


def evaluate(rows_by_task: dict[str, list[dict[str, Any]]],
             score: Callable[[str, str], tuple[float, int]]) -> dict[str, dict[str, float]]:
    """`score(context, continuation)` -> (sum log-prob of the continuation, its length in characters)."""
    out: dict[str, dict[str, float]] = {}
    for task, rows in rows_by_task.items():
        golds, preds = [], []
        for row in rows:
            ctx, choices, gold = task_items(task, row)
            lls = []
            for ch in choices:
                lp, n_chars = score(ctx, ch)
                lls.append(lp / max(1, n_chars) if task == "hellaswag" else lp)
            preds.append(max(range(len(choices)), key=lambda i: lls[i]))
            golds.append(gold)
        n_cls = 4 if task == "hellaswag" else 2
        out[task] = {
            "n": len(rows),
            "acc": round(sum(g == p for g, p in zip(golds, preds)) / len(rows), 4),
            "macro_f1": round(macro_f1(golds, preds, n_cls), 4),
        }
    return out


def nouslet_scorer(ckpt: Path, device: str = "cpu") -> Callable[[str, str], tuple[float, int]]:
    import torch
    import torch.nn.functional as F

    from minibrain.gguf_export import load_checkpoint
    from minibrain.model_torch import ModernGPT

    cfg, tok, weights = load_checkpoint(ckpt)
    model = ModernGPT(cfg)
    model.load_state_dict(weights)
    model.to(device)
    model.eval()
    block = cfg.block_size

    def score(context: str, continuation: str) -> tuple[float, int]:
        ctx_ids = tok.encode(context, add_bos=True)
        full = tok.encode(context + continuation, add_bos=True)
        # Score the tokens past the shared prefix (BPE may merge across the boundary).
        k = 0
        while k < min(len(ctx_ids), len(full)) and ctx_ids[k] == full[k]:
            k += 1
        k = max(1, min(k, len(full) - 1))
        if len(full) > block:  # keep the end: the continuation must fit
            cut = len(full) - block
            full, k = full[cut:], max(1, k - cut)
        with torch.no_grad():
            logits, _ = model(torch.tensor([full], device=device))
        logp = F.log_softmax(logits[0, :-1].float(), dim=-1)
        target = torch.tensor(full[1:], device=device)
        lp = logp[torch.arange(len(full) - 1, device=device), target][k - 1:].sum().item()
        return float(lp), len(continuation)

    return score


def hf_scorer(name: str) -> Callable[[str, str], tuple[float, int]]:
    """A public causal LM from Hugging Face, for comparison (needs `transformers`)."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
    model.eval()
    block = int(getattr(model.config, "max_position_embeddings", 1024) or 1024)
    vocab = model.get_input_embeddings().num_embeddings
    named = tok.convert_tokens_to_ids("</s>") if "</s>" in tok.get_vocab() else None  # KoGPT2 starts with </s>
    start = next((i for i in (tok.bos_token_id, tok.eos_token_id, named) if i is not None and 0 <= i < vocab), None)
    bos = [start] if start is not None else []

    def score(context: str, continuation: str) -> tuple[float, int]:
        ctx_ids = bos + tok.encode(context, add_special_tokens=False)
        full = bos + tok.encode(context + continuation, add_special_tokens=False)
        k = 0
        while k < min(len(ctx_ids), len(full)) and ctx_ids[k] == full[k]:
            k += 1
        k = max(1, min(k, len(full) - 1))
        if len(full) > block:
            cut = len(full) - block
            full, k = full[cut:], max(1, k - cut)
        with torch.no_grad():
            logits = model(torch.tensor([full])).logits
        logp = F.log_softmax(logits[0, :-1].float(), dim=-1)
        target = torch.tensor(full[1:])
        return float(logp[torch.arange(len(full) - 1), target][k - 1:].sum().item()), len(continuation)

    return score


def load_rows(data_dir: Path, tasks: list[str], limit: int | None) -> dict[str, list[dict[str, Any]]]:
    import pyarrow.parquet as pq

    out = {}
    for task in tasks:
        rows = pq.read_table(data_dir / f"{task}_test.parquet").to_pylist()
        out[task] = rows[:limit] if limit else rows
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--load", type=Path, help="Nouslet checkpoint (.pt)")
    src.add_argument("--hf", help="A Hugging Face causal LM id to compare with, e.g. skt/kogpt2-base-v2")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--limit", type=int, default=None, help="First N rows of each task (default all)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--device", default="cpu", help="cpu or cuda (Nouslet checkpoints only)")
    args = ap.parse_args(argv)
    tasks = [t for t in args.tasks.split(",") if t]
    bad = [t for t in tasks if t not in TASKS]
    if bad:
        ap.error(f"unknown task(s): {bad}")
    t0 = time.time()
    scorer = nouslet_scorer(args.load, args.device) if args.load else hf_scorer(args.hf)
    res = evaluate(load_rows(args.data_dir, tasks, args.limit), scorer)
    mean_f1 = sum(r["macro_f1"] for r in res.values()) / len(res)
    for task, r in res.items():
        print(f"KOBEST {task:9s} n={r['n']:5d} acc={r['acc']:.4f} macro_f1={r['macro_f1']:.4f}")
    print(f"KOBEST_MEAN_MACRO_F1={mean_f1:.4f} SECONDS={time.time() - t0:.0f}")
    if args.out:
        args.out.write_text(json.dumps({"load": str(args.load or args.hf), "tasks": res, "mean_macro_f1": round(mean_f1, 4)},
                                       ensure_ascii=False, indent=1), encoding="utf-8")
    return 0 if all(not math.isnan(r["acc"]) for r in res.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
