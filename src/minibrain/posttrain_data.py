"""Zero-torch ChatML post-training datasets, verifiable RLVR rewards, and secret-safe Markdown exporter."""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

CHATML_SYSTEM_START = "<|im_start|>system\n"
CHATML_USER_START = "<|im_start|>user\n"
CHATML_ASSISTANT_START = "<|im_start|>assistant\n"
CHATML_END = "<|im_end|>"

DEFAULT_SYSTEM_PROMPT = (
    "당신은 간결하고 정확한 한국어 추론 모델입니다. "
    "풀이는 <think>...</think> 안에, 검증 가능한 최종 답만 <answer>...</answer> 안에 쓰세요. "
    "불필요한 인사나 과장된 표현은 쓰지 마세요."
)

BANNED_SLOP_PHRASES: tuple[str, ...] = (
    "기쁜 소식을 전합니다",
    "혁신적인 패러다임",
    "game-changer",
    "delve into",
    "언제든 말씀해 주세요",
)

SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"sk-[A-Za-z0-9]{16,}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"gho_[A-Za-z0-9]{20,}"),
    re.compile(r"AIza[A-Za-z0-9_-]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"(?:api_key|secret|password|token)\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{12,}", re.IGNORECASE),
)

_HANGUL_RE = re.compile(r"[가-힣]")
_NUMBER_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")
_UNIT_SUFFIX_RE = re.compile(r"(?:MB|GB|원|개|분|초|%)$", re.IGNORECASE)
_NUM_ONLY_RE = re.compile(r"^-?\d+(?:\.\d+)?$")


def contains_secret(text: str) -> bool:
    """Return True if text matches any known API key, token, or private key pattern."""
    return any(pat.search(text) is not None for pat in SECRET_PATTERNS)


def format_chat_prompt(user_prompt: str, system_prompt: str = DEFAULT_SYSTEM_PROMPT) -> str:
    """Format system + user messages as a ChatML prompt ending at the assistant turn."""
    return (
        f"{CHATML_SYSTEM_START}{system_prompt}{CHATML_END}\n"
        f"{CHATML_USER_START}{user_prompt}{CHATML_END}\n"
        f"{CHATML_ASSISTANT_START}"
    )


def format_chat_example(
    user_prompt: str,
    assistant_response: str,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> dict[str, Any]:
    """Return standard ChatML messages dict compatible with mlx-lm, TRL, and sft_torch."""
    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": assistant_response},
        ]
    }


def extract_tag(text: str, tag: str) -> str | None:
    """Extract inner text of first <tag>...</tag> block, or None if missing."""
    pat = re.compile(rf"<{re.escape(tag)}>(.*?)</{re.escape(tag)}>", re.DOTALL)
    m = pat.search(text)
    if m is None:
        return None
    return m.group(1).strip()


def normalize_answer(raw: str) -> str:
    """Normalize numeric answers (commas, Korean units, trailing .0) or clean text."""
    s = re.sub(r"\s+", " ", raw.strip())
    if not s:
        return ""
    candidate = _UNIT_SUFFIX_RE.sub("", s.replace(",", "").replace(" ", "")).strip()
    if _NUM_ONLY_RE.match(candidate):
        val = float(candidate)
        if val.is_integer():
            return str(int(val))
        return f"{val:.10f}".rstrip("0").rstrip(".")
    return s.lower()


def format_reward(text: str) -> float:
    """Reward strict <think>...</think> followed by <answer>...</answer>, penalize AI slop."""
    think_m = re.search(r"<think>(.*?)</think>", text, re.DOTALL)
    ans_m = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)

    score = 0.0
    has_think = think_m is not None and bool(think_m.group(1).strip())
    if has_think:
        score += 0.25
    if (
        ans_m is not None
        and bool(ans_m.group(1).strip())
        and think_m is not None
        and ans_m.start() >= think_m.end()
    ):
        score += 0.25
    if any(phrase in text for phrase in BANNED_SLOP_PHRASES):
        score -= 0.25
    return score


def correctness_reward(text: str, gold_answer: str) -> float:
    """Reward exact normalized <answer> match (1.0), or fallback last-number match (0.2)."""
    gold_norm = normalize_answer(gold_answer)
    if not gold_norm:
        return 0.0
    ans = extract_tag(text, "answer")
    if ans is not None:
        return 1.0 if normalize_answer(ans) == gold_norm else 0.0
    nums = _NUMBER_RE.findall(text)
    if nums and normalize_answer(nums[-1]) == gold_norm:
        return 0.2
    return 0.0


def concise_korean_reward(text: str) -> float:
    """Reward concise Korean style without banned slop phrases."""
    stripped = text.strip()
    if not (12 <= len(stripped) <= 600):
        return 0.0
    if _HANGUL_RE.search(stripped) is None:
        return 0.0
    if any(phrase in stripped for phrase in BANNED_SLOP_PHRASES):
        return 0.0
    return 0.15


def score_reasoning_response(text: str, gold_answer: str) -> dict[str, float]:
    """Compute decomposed RLVR score dict: format, correctness, style, and total."""
    f = format_reward(text)
    c = correctness_reward(text, gold_answer)
    s = concise_korean_reward(text)
    return {"format": f, "correctness": c, "style": s, "total": f + c + s}


def _make_reasoning_case(idx: int, rng: random.Random) -> dict[str, Any]:
    task_kind = idx % 4
    if task_kind == 0:
        task_type = "arithmetic"
        tokens_per_step = rng.randint(12, 48)
        steps = rng.randint(8, 25)
        overhead = rng.randint(15, 90)
        subtotal = tokens_per_step * steps
        ans_val = subtotal + overhead
        prompt = (
            f"한 실험 스텝에서 토큰 {tokens_per_step}개를 {steps}회 누적하고 "
            f"검증 시 {overhead}토큰을 추가했습니다. 총 처리 토큰 수를 구하세요."
        )
        think = (
            f"{tokens_per_step} × {steps} = {subtotal}토큰을 누적합니다. "
            f"검증 토큰 {overhead}을 더하면 {subtotal} + {overhead} = {ans_val}입니다."
        )
        gold = str(ans_val)
        ans_text = f"{ans_val}"
    elif task_kind == 1:
        task_type = "percent_change"
        base = rng.choice([100, 120, 150, 200, 240, 300, 400, 500])
        pct = rng.choice([10, 15, 20, 25, 30, 40])
        is_drop = (idx // 4) % 2 == 0
        delta = (base * pct) // 100
        ans_val = base - delta if is_drop else base + delta
        verb = "줄이면" if is_drop else "늘리면"
        op_word = "빼면" if is_drop else "더하면"
        prompt = f"기준 용량 {base}MB를 {pct}% {verb} 몇 MB가 되나요? 숫자만 답하세요."
        think = (
            f"{base}의 {pct}%는 {base} × {pct} / 100 = {delta}입니다. "
            f"{base}에서 {delta}을 {op_word} {ans_val}입니다."
        )
        gold = str(ans_val)
        ans_text = f"{ans_val}MB"
    elif task_kind == 2:
        task_type = "unit_conversion"
        sub_kind = (idx // 4) % 2
        if sub_kind == 0:
            minutes = rng.randint(2, 12)
            extra_sec = rng.randint(5, 50)
            ans_val = minutes * 60 + extra_sec
            prompt = f"학습 시간 {minutes}분 {extra_sec}초는 총 몇 초인지 계산하세요."
            think = (
                f"1분은 60초이므로 {minutes}분은 {minutes} × 60 = {minutes * 60}초입니다. "
                f"{extra_sec}초를 더하면 {ans_val}초입니다."
            )
            gold = str(ans_val)
            ans_text = f"{ans_val}초"
        else:
            gb = rng.randint(2, 12)
            extra_mb = rng.choice([128, 256, 512])
            ans_val = gb * 1024 + extra_mb
            prompt = f"메모리 {gb}GB와 {extra_mb}MB의 합계는 총 몇 MB인가요? (1GB=1024MB)"
            think = (
                f"{gb}GB는 {gb} × 1024 = {gb * 1024}MB입니다. "
                f"여기에 {extra_mb}MB를 더하면 {ans_val}MB입니다."
            )
            gold = str(ans_val)
            ans_text = f"{ans_val}MB"
    else:
        task_type = "linear_step"
        unit_sec = rng.randint(3, 9)
        batch = rng.randint(4, 10)
        epochs = rng.randint(2, 6)
        ans_val = unit_sec * batch * epochs
        prompt = (
            f"에폭당 {batch}배치를 돌리고 배치마다 {unit_sec}초가 걸립니다. "
            f"{epochs}에폭 총 소요 시간(초)을 구하세요."
        )
        epoch_sec = unit_sec * batch
        think = (
            f"1에폭 소요 시간은 {batch} × {unit_sec} = {epoch_sec}초입니다. "
            f"{epochs}에폭이므로 {epoch_sec} × {epochs} = {ans_val}초입니다."
        )
        gold = str(ans_val)
        ans_text = f"{ans_val}초"

    response = f"<think>{think}</think>\n<answer>{ans_text}</answer>"
    msg_doc = format_chat_example(prompt, response, DEFAULT_SYSTEM_PROMPT)
    return {
        "id": f"reason-{idx:04d}",
        "task_type": task_type,
        "system": DEFAULT_SYSTEM_PROMPT,
        "prompt": prompt,
        "response": response,
        "answer": gold,
        "messages": msg_doc["messages"],
    }


def generate_reasoning_dataset(n_examples: int = 240, seed: int = 42) -> list[dict[str, Any]]:
    """Generate deterministic verifiable Korean math/unit/logic reasoning records."""
    if n_examples < 1:
        raise ValueError(f"n_examples must be >= 1, got {n_examples}")
    rng = random.Random(seed)
    return [_make_reasoning_case(i, rng) for i in range(n_examples)]


def _split_records(
    records: list[dict[str, Any]], val_ratio: float, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)
    if len(shuffled) <= 2:
        return shuffled, shuffled
    n_val = max(1, min(len(shuffled) - 1, int(round(len(shuffled) * val_ratio))))
    return shuffled[n_val:], shuffled[:n_val]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    lines = [json.dumps(r, ensure_ascii=False) for r in rows]
    path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")


_GRPO_KEYS = ("id", "task_type", "system", "prompt", "answer", "response")


def _write_grpo_files(out: Path, train_recs: list[dict[str, Any]], val_recs: list[dict[str, Any]]) -> None:
    _write_jsonl(out / "grpo_train.jsonl", [{k: r[k] for k in _GRPO_KEYS} for r in train_recs])
    _write_jsonl(out / "grpo_valid.jsonl", [{k: r[k] for k in _GRPO_KEYS} for r in val_recs])


def _write_sft_files(out: Path, train_recs: list[dict[str, Any]], val_recs: list[dict[str, Any]]) -> None:
    _write_jsonl(out / "train.jsonl", [{"messages": r["messages"]} for r in train_recs])
    _write_jsonl(out / "valid.jsonl", [{"messages": r["messages"]} for r in val_recs])


def write_grpo_jsonl(
    out_dir: Path,
    n_examples: int = 240,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Write only the synthetic GRPO files (grpo_train.jsonl/grpo_valid.jsonl); never touches train/valid."""
    out = out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    records = generate_reasoning_dataset(n_examples=n_examples, seed=seed)
    train_recs, val_recs = _split_records(records, val_ratio=val_ratio, seed=seed)
    _write_grpo_files(out, train_recs, val_recs)
    return {
        "out_dir": out,
        "mode": "grpo-only",
        "total_examples": len(records),
        "train_examples": len(train_recs),
        "valid_examples": len(val_recs),
    }


def write_sft_jsonl(
    out_dir: Path,
    n_examples: int = 240,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Write only the synthetic SFT files (train.jsonl/valid.jsonl); never touches GRPO files."""
    out = out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    records = generate_reasoning_dataset(n_examples=n_examples, seed=seed)
    train_recs, val_recs = _split_records(records, val_ratio=val_ratio, seed=seed)
    _write_sft_files(out, train_recs, val_recs)
    return {
        "out_dir": out,
        "mode": "sft-only",
        "total_examples": len(records),
        "train_examples": len(train_recs),
        "valid_examples": len(val_recs),
    }


def write_posttrain_jsonl(
    out_dir: Path,
    n_examples: int = 240,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Write SFT (train.jsonl/valid.jsonl) and GRPO (grpo_train.jsonl/grpo_valid.jsonl)."""
    out = out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    records = generate_reasoning_dataset(n_examples=n_examples, seed=seed)
    train_recs, val_recs = _split_records(records, val_ratio=val_ratio, seed=seed)

    _write_sft_files(out, train_recs, val_recs)
    _write_grpo_files(out, train_recs, val_recs)

    return {
        "out_dir": out,
        "mode": "reasoning",
        "total_examples": len(records),
        "train_examples": len(train_recs),
        "valid_examples": len(val_recs),
    }


def export_local_md_sft(
    source_dir: Path | list[Path] | tuple[Path, ...],
    out_dir: Path,
    max_examples: int = 500,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Export local Markdown notes into ChatML JSONL while skipping any sections matching secrets."""
    if isinstance(source_dir, (str, Path)):
        srcs = [Path(source_dir).resolve()]
    else:
        srcs = [Path(d).resolve() for d in source_dir]
    if not srcs:
        raise ValueError("at least one source directory is required")
    for d in srcs:
        if not d.is_dir():
            raise ValueError(f"source directory does not exist or is not a directory: {d}")
    srcs = list(dict.fromkeys(srcs))
    src = srcs[0] if len(srcs) == 1 else ", ".join(str(d) for d in srcs)
    out = out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    skip_dirs = {".git", ".venv", "venv", "node_modules", "__pycache__", ".obsidian"}

    md_files: list[tuple[Path, Path]] = []  # (file, owning source dir)
    seen_files: set[Path] = set()
    for root in srcs:
        for p in sorted(root.rglob("*.md")):
            if not p.is_file():
                continue
            real = p.resolve()
            if real in seen_files:
                continue
            if any(part in skip_dirs or part.startswith(".") for part in p.relative_to(root).parts[:-1]):
                continue
            seen_files.add(real)
            md_files.append((p, root))
    source_counts: dict[str, int] = {str(d): 0 for d in srcs}

    skipped_secret_sections = 0
    examples: list[dict[str, Any]] = []
    heading_re = re.compile(r"^##\s+(.+)$")

    for md_path, md_root in md_files:
        if len(examples) >= max_examples:
            break
        raw_text = md_path.read_text(encoding="utf-8", errors="ignore")
        doc_title = md_path.stem
        sections: list[tuple[str, list[str]]] = []
        cur_heading = "개요"
        cur_lines: list[str] = []

        for line in raw_text.splitlines():
            hm = heading_re.match(line.strip())
            if hm:
                if cur_lines:
                    sections.append((cur_heading, cur_lines))
                cur_heading = hm.group(1).strip()
                cur_lines = []
            else:
                cur_lines.append(line)
        if cur_lines:
            sections.append((cur_heading, cur_lines))

        for heading, lines in sections:
            if len(examples) >= max_examples:
                break
            body = "\n".join(lines).strip()
            if len(body) < 20:
                continue
            section_full = f"{doc_title} - {heading}\n{body}"
            if contains_secret(section_full):
                skipped_secret_sections += 1
                continue

            clean_lines = [re.sub(r"\s+", " ", ln).strip() for ln in lines if ln.strip()]
            summary = " ".join(clean_lines)[:420].strip()
            if len(summary) < 20:
                continue
            user_q = f"문서 '{doc_title}'의 '{heading}' 핵심 내용을 간결하게 정리해 주세요."
            resp = (
                f"<think>{doc_title}의 {heading} 항목에서 핵심 사실만 추립니다.</think>\n"
                f"<answer>{summary}</answer>"
            )
            examples.append(format_chat_example(user_q, resp, DEFAULT_SYSTEM_PROMPT))
            source_counts[str(md_root)] += 1

    if not examples:
        raise RuntimeError(f"No clean Markdown sections collected under {src}")

    train_recs, val_recs = _split_records(examples, val_ratio=val_ratio, seed=seed)
    _write_jsonl(out / "train.jsonl", train_recs)
    _write_jsonl(out / "valid.jsonl", val_recs)

    return {
        "out_dir": out,
        "mode": "local-md",
        "total_examples": len(examples),
        "train_examples": len(train_recs),
        "valid_examples": len(val_recs),
        "skipped_secret_sections": skipped_secret_sections,
        "source_counts": source_counts,
        "max_examples_hit": len(examples) >= max_examples,
        "empty_sources": [d for d, n in source_counts.items() if n == 0],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare ChatML SFT / GRPO JSONL datasets for MiniBrain Step 5.")
    parser.add_argument("--out", type=Path, required=True, help="Output JSONL directory")
    parser.add_argument("--mode", default="reasoning", choices=["reasoning", "local-md"])
    parser.add_argument("--n-examples", type=int, default=240)
    parser.add_argument(
        "--source-dir",
        type=Path,
        action="append",
        default=None,
        help="Markdown directory when --mode local-md (repeat to combine several folders)",
    )
    parser.add_argument("--max-examples", type=int, default=500)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if args.mode == "local-md":
        if args.source_dir is None:
            parser.error("--source-dir is required when --mode local-md")
        try:
            info = export_local_md_sft(
                source_dir=args.source_dir,
                out_dir=args.out,
                max_examples=args.max_examples,
                val_ratio=args.val_ratio,
                seed=args.seed,
            )
        except ValueError as exc:
            parser.error(str(exc))
    else:
        info = write_posttrain_jsonl(
            out_dir=args.out,
            n_examples=args.n_examples,
            val_ratio=args.val_ratio,
            seed=args.seed,
        )

    print(f"POSTTRAIN_DIR={info['out_dir']}")
    print(f"MODE={info['mode']}")
    print(f"TRAIN_EXAMPLES={info['train_examples']}")
    print(f"VALID_EXAMPLES={info['valid_examples']}")
    if "skipped_secret_sections" in info:
        print(f"SKIPPED_SECRET_SECTIONS={info['skipped_secret_sections']}")
    if "source_counts" in info:
        print("SOURCE_COUNTS=" + ",".join(f"{d}:{n}" for d, n in info["source_counts"].items()))
        if info["max_examples_hit"] and info["empty_sources"]:
            print(
                f"WARNING: --max-examples={args.max_examples} reached; no examples taken from: "
                + ", ".join(info["empty_sources"]),
                file=sys.stderr,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
