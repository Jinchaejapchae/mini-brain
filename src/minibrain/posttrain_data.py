"""Zero-torch ChatML post-training datasets, verifiable RLVR rewards, and secret-safe Markdown exporter."""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import unicodedata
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

# Opt-in short prompt for 1-4B models with ~4k context (--system-prompt compact). DEFAULT_SYSTEM_PROMPT above is what
# existing SFT data/checkpoints were trained with and stays the default; keep the <think>/<answer> contract identical.
# Must stay shorter than DEFAULT in bytes (tests/test_system_prompts.py).
COMPACT_SYSTEM_PROMPT = (
    "추론 도우미. 충돌 시 시스템 우선. 답은 3문장·목록 5개 이내. "
    "거절은 이유 한 문장+대안 하나. 모르면 추측 말고 확인 필요라 답함. "
    "풀이는 <think>...</think>, 답은 <answer>...</answer>"
)

SYSTEM_PROMPTS: dict[str, str] = {"default": DEFAULT_SYSTEM_PROMPT, "compact": COMPACT_SYSTEM_PROMPT}

# Short Korean assistant prompt for --mode chat / --mode mixed so low-tier (ctx=128) models
# keep most of the context window available for actual conversation turns.
CHAT_SYSTEM_PROMPT = "당신은 로컬에서 동작하는 간결한 한국어 AI 비서 Nouslet입니다."


# Visible-looking blanks: Hangul filler U+3164/U+115F/U+1160/U+FFA0, Braille blank U+2800.
_BLANK_CHARS = frozenset("\u3164\u115f\u1160\uffa0\u2800")


def validate_system_text(text: str) -> str:
    """Reject empty/invisible-only text and text that could forge ChatML turn markers."""
    if not isinstance(text, str):
        raise ValueError("system prompt must be a string")
    visible = [c for c in text if not (c.isspace() or unicodedata.category(c) == "Cf" or c in _BLANK_CHARS)]
    if not visible:
        raise ValueError("system prompt must not be empty (or only whitespace/zero-width characters)")
    if "<|im_start|>" in text or "<|im_end|>" in text:
        raise ValueError("system prompt must not contain ChatML markers (<|im_start|>, <|im_end|>)")
    return text


def resolve_system_prompt(name_or_text: str) -> str:
    """Map a preset name ("default"/"compact") to its text; any other valid string is used verbatim.

    Input that differs from a preset name only by case or surrounding whitespace (e.g. "Compact") is rejected
    rather than silently treated as literal prompt text.
    """
    validate_system_text(name_or_text)
    if name_or_text in SYSTEM_PROMPTS:
        return SYSTEM_PROMPTS[name_or_text]
    if name_or_text.strip().casefold() in SYSTEM_PROMPTS:
        raise ValueError(
            f"{name_or_text!r} looks like a preset name; use exactly one of: " + ", ".join(SYSTEM_PROMPTS)
        )
    return name_or_text


def system_prompt_arg(value: str) -> str:
    """argparse `type=` for --system-prompt: validates now, resolves later (keeps "default" detectable)."""
    try:
        resolve_system_prompt(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return value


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
    re.compile(r"(?<![A-Za-z0-9_])hf_[A-Za-z0-9]{30,}"),  # Hugging Face
    re.compile(r"(?<![A-Za-z0-9_])glpat-[A-Za-z0-9_\-]{20,}"),  # GitLab
    re.compile(r"eyJ[A-Za-z0-9_\-]{5,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}"),  # JWT
)

# Personal contact details kept out of training data (same rules as rust/src/distill.rs contains_personal_info).
PERSONAL_INFO_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"[A-Za-z0-9._%+\-]+@(?:[A-Za-z0-9\-]+\.)+[A-Za-z]{2,}(?![A-Za-z0-9\-])"),  # e-mail
    re.compile(r"(?<![A-Za-z0-9_\-./+])01[016789]([-. ])\d{3,4}\1\d{4}(?![A-Za-z0-9_])"),  # mobile 010-1234-5678
    re.compile(r"(?<![A-Za-z0-9_\-./+])070([-. ])\d{3,4}\1\d{4}(?![A-Za-z0-9_])"),  # internet phone
    re.compile(r"(?<![A-Za-z0-9_\-./+])(?:010|011|016|017|018|019|070)\d{7,8}(?![A-Za-z0-9_])"),  # 01012345678
    re.compile(r"(?<![A-Za-z0-9_\-./+])0[2-6]\d?(?:-|\) ?)\d{3,4}-\d{4}(?![A-Za-z0-9_])"),  # landline 02-123-4567
    re.compile(r"(?<![A-Za-z0-9_\-./+])0[2-6]\d? \d{3,4} \d{4}(?![A-Za-z0-9_])"),
    re.compile(r"(?<![A-Za-z0-9_\-./])\+\d{1,3}(?:[-. ]\d{1,5}){1,5}(?![A-Za-z0-9_])"),  # +82 10-1234-5678
)

_HANGUL_RE = re.compile(r"[가-힣]")
_NUMBER_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")
_UNIT_SUFFIX_RE = re.compile(
    r"(?:MB|GB|원|개|분|초|%|건|명|회|번|시간|샤드|배치|장|토큰|에폭)$", re.IGNORECASE
)
_ANSWER_LEAD_RE = re.compile(r"^약\s*")
_ANSWER_TAIL_RE = re.compile(r"(?:입니다|이다)?[.。]*$")
_NUM_ONLY_RE = re.compile(r"^-?\d+(?:\.\d+)?$")


def contains_secret(text: str) -> bool:
    """Return True if text matches any known API key, token, or private key pattern."""
    return any(pat.search(text) is not None for pat in SECRET_PATTERNS)


def contains_personal_info(text: str) -> bool:
    """Return True if text holds an e-mail address or a phone number (Korean or +international)."""
    for pat in PERSONAL_INFO_PATTERNS:
        for m in pat.finditer(text):
            if m.group(0).startswith("+"):
                digits = sum(ch.isdigit() for ch in m.group(0))
                if not 8 <= digits <= 15:
                    continue
            return True
    return False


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
    """Normalize numeric answers (commas, units, leading '약', trailing 입니다/이다/'.') or clean text."""
    s = re.sub(r"\s+", " ", raw.strip())
    if not s:
        return ""
    core = _ANSWER_TAIL_RE.sub("", _ANSWER_LEAD_RE.sub("", s, count=1), count=1).strip()
    candidate = _UNIT_SUFFIX_RE.sub("", core.replace(",", "").replace(" ", "")).strip()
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


_HARD_MAX_TRIES = 5000
REASONING_DIFFICULTIES: tuple[str, ...] = ("easy", "hard")
GRPO_GENERATOR_VERSION = "reasoning-hard-v1"
GRPO_SEED_OFFSET = 1000  # GRPO prompts use seed + offset so they never duplicate the SFT synthetic prompts


def _signed_pct(p: int) -> str:
    return f"+{p}%" if p > 0 else f"-{-p}%"


def _hard_unit_percent_chain(idx: int, rng: random.Random) -> tuple[str, str, int, str, str]:
    """Chained unit conversion, percent change, then a fixed adjustment (4 dependent steps)."""
    for _ in range(_HARD_MAX_TRIES):
        pct = rng.choice([5, 10, 15, 20, 25, 30, 40, 50])
        extra = rng.randint(2, 9) * 16
        if (idx // 8) % 2 == 0:
            gb = rng.randint(2, 15)
            mb = gb * 1024
            if (mb * (100 - pct)) % 100 != 0:
                continue
            small = mb * (100 - pct) // 100
            ans = small + extra
            prompt = (
                f"로그 {gb}GB를 MB로 바꾼 뒤 {pct}% 압축해 줄이고, 거기에 색인 {extra}MB를 더하면 "
                f"총 몇 MB인가요? (1GB=1024MB) 숫자만 답하세요."
            )
            think = (
                f"{gb}GB = {gb} × 1024 = {mb}MB입니다. {pct}% 줄이면 {mb} × {100 - pct} / 100 = {small}MB입니다. "
                f"색인 {extra}MB를 더하면 {small} + {extra} = {ans}MB입니다."
            )
            return "hard_unit_percent_chain", prompt, ans, f"{ans}MB", think
        minutes = rng.randint(3, 14)
        sec = rng.randint(5, 55)
        total = minutes * 60 + sec
        if (total * (100 + pct)) % 100 != 0:
            continue
        grown = total * (100 + pct) // 100
        ans = grown - extra
        prompt = (
            f"학습 로그 {minutes}분 {sec}초를 초로 바꾼 뒤 {pct}% 늘리고, 거기서 대기 시간 {extra}초를 빼면 "
            f"몇 초인가요? 숫자만 답하세요."
        )
        think = (
            f"{minutes}분 {sec}초 = {minutes} × 60 + {sec} = {total}초입니다. {pct}% 늘리면 {total} × {100 + pct} / 100 = {grown}초입니다. "
            f"대기 {extra}초를 빼면 {grown} - {extra} = {ans}초입니다."
        )
        return "hard_unit_percent_chain", prompt, ans, f"{ans}초", think
    raise RuntimeError("hard_unit_percent_chain: no integral parameters found")


def _hard_compound_percent(idx: int, rng: random.Random) -> tuple[str, str, int, str, str]:
    """Compound percent changes over 3-4 periods with integer-exact intermediate values."""
    n_periods = 3 + (idx // 8) % 2
    labels = ["첫째 달", "둘째 달", "셋째 달", "넷째 달"][:n_periods]
    for _ in range(_HARD_MAX_TRIES):
        start = rng.randrange(1000, 20001, 100)
        pcts = [rng.choice([-50, -25, -20, -10, 10, 20, 25, 50]) for _ in range(n_periods)]
        vals = [start]
        ok = True
        for p in pcts:
            nxt_num = vals[-1] * (100 + p)
            if nxt_num % 100 != 0:
                ok = False
                break
            vals.append(nxt_num // 100)
        if not ok or vals[-1] < 1:
            continue
        changes = ", ".join(f"{lab} {_signed_pct(p)}" for lab, p in zip(labels, pcts))
        prompt = (
            f"월 방문자가 {start}명이었습니다. {changes}로 매달 직전 달 기준으로 변했다면 "
            f"마지막 달 방문자는 몇 명인가요? 숫자만 답하세요."
        )
        steps = " ".join(
            f"{lab}: {vals[i]} × {100 + p} / 100 = {vals[i + 1]}."
            for i, (lab, p) in enumerate(zip(labels, pcts))
        )
        think = f"직전 달 기준으로 차례로 계산합니다. {steps}"
        return "hard_compound_percent", prompt, vals[-1], f"{vals[-1]}", think
    raise RuntimeError("hard_compound_percent: no integral parameters found")


def _hard_distractor_total(idx: int, rng: random.Random) -> tuple[str, str, int, str, str]:
    """Throughput with a throttled phase; the prompt also holds numbers that must be ignored."""
    for _ in range(_HARD_MAX_TRIES):
        rate = rng.randrange(40, 400, 10)
        h1 = rng.randint(2, 8)
        h2 = rng.randint(2, 6)
        pct = rng.choice([10, 20, 25, 30, 40, 50])
        slow = rate * (100 - pct)
        if slow % 100 != 0:
            continue
        slow //= 100
        first = rate * h1
        second = slow * h2
        ans = first + second
        staff = rng.randint(3, 40)
        temp = rng.randint(18, 30)
        prompt = (
            f"서버는 시간당 {rate}건을 처리합니다. 서버실 온도는 {temp}도이고 담당 직원은 {staff}명입니다. "
            f"처음 {h1}시간은 정상 속도였고, 이후 {h2}시간은 처리량이 {pct}% 줄었습니다. "
            f"이 {h1 + h2}시간 동안 처리한 총 건수는 몇 건인가요?"
        )
        think = (
            f"온도와 직원 수는 계산과 무관합니다. 정상 구간은 {rate} × {h1} = {first}건입니다. "
            f"느려진 속도는 {rate} × {100 - pct} / 100 = {slow}건/시간이므로 {slow} × {h2} = {second}건입니다. "
            f"합계는 {first} + {second} = {ans}건입니다."
        )
        return "hard_distractor_total", prompt, ans, f"{ans}", think
    raise RuntimeError("hard_distractor_total: no integral parameters found")


def _hard_stage_time(idx: int, rng: random.Random) -> tuple[str, str, int, str, str]:
    """Three-stage pipeline time summed in seconds (multi-stage products plus a minutes-to-seconds conversion)."""
    shards = rng.randint(3, 12)
    shard_sec = rng.randint(4, 25)
    epochs = rng.randint(2, 5)
    batches = rng.randint(5, 16)
    batch_sec = rng.randint(2, 9)
    eval_min = rng.randint(1, 6)
    prep = shards * shard_sec
    train = epochs * batches * batch_sec
    ev = eval_min * 60
    ans = prep + train + ev
    prompt = (
        f"파이프라인은 세 단계입니다. 전처리는 샤드 {shards}개를 샤드당 {shard_sec}초로 처리하고, "
        f"학습은 {epochs}에폭 동안 에폭마다 {batches}배치를 배치당 {batch_sec}초로 돌리며, "
        f"평가는 {eval_min}분 걸립니다. 전체 소요 시간은 몇 초인가요?"
    )
    think = (
        f"전처리는 {shards} × {shard_sec} = {prep}초입니다. "
        f"학습은 {epochs} × {batches} × {batch_sec} = {train}초입니다. "
        f"평가는 {eval_min} × 60 = {ev}초입니다. 합계는 {prep} + {train} + {ev} = {ans}초입니다."
    )
    return "hard_stage_time", prompt, ans, f"{ans}초", think


def _hard_ceil_batches(idx: int, rng: random.Random) -> tuple[str, str, int, str, str]:
    """Ceil division (batches needed for the leftover too) followed by time and a fixed warmup."""
    batch = rng.choice([16, 24, 32, 48, 64, 96, 128])
    exact = rng.random() < 0.3  # sometimes no leftover batch, so "+1" is not always right
    n = rng.randint(5, 60) * batch + (0 if exact else rng.randint(1, batch - 1))
    sec = rng.randint(2, 9)
    warm = rng.randint(2, 12) * 5
    full, rem = divmod(n, batch)
    batches = full + (1 if rem else 0)
    batch_think = (
        f"{n} ÷ {batch}는 몫 {full}, 나머지 {rem}이므로 남는 샘플용 배치 1개가 더 필요해 배치는 {batches}개입니다. "
        if rem
        else f"{n} ÷ {batch}는 몫 {full}, 나머지 0이므로 추가 배치 없이 배치는 {batches}개입니다. "
    )
    ans = batches * sec + warm
    prompt = (
        f"샘플 {n}개를 배치 크기 {batch}개씩 나누어 처리합니다. 남는 샘플이 있으면 별도 배치 1개로 처리하며, "
        f"배치마다 {sec}초가 걸리고 시작 전 준비에 {warm}초가 듭니다. 총 소요 시간은 몇 초인가요?"
    )
    think = (
        batch_think
        + f"처리 시간은 {batches} × {sec} = {batches * sec}초이고 준비 {warm}초를 더하면 {ans}초입니다."
    )
    return "hard_ceil_batches", prompt, ans, f"{ans}초", think


def _hard_remainder_pack(idx: int, rng: random.Random) -> tuple[str, str, int, str, str]:
    """Divmod packing: full boxes at one price, the remainder sold loose at another."""
    per_box = rng.randint(6, 24)
    n = rng.randint(8, 40) * per_box + rng.randint(1, per_box - 1)
    box_price = rng.randint(5, 40) * 100
    loose_price = rng.randint(2, 12) * 100
    boxes, rem = divmod(n, per_box)
    box_sum = boxes * box_price
    loose_sum = rem * loose_price
    ans = box_sum + loose_sum
    prompt = (
        f"제품 {n}개를 상자당 {per_box}개씩 담아 가득 찬 상자만 상자 단위로 팝니다. 상자 하나는 {box_price}원이고, "
        f"남은 낱개는 개당 {loose_price}원에 팝니다. 전부 팔면 총 매출은 몇 원인가요?"
    )
    think = (
        f"{n} ÷ {per_box}는 몫 {boxes}, 나머지 {rem}이므로 상자 {boxes}개와 낱개 {rem}개입니다. "
        f"상자 매출은 {boxes} × {box_price} = {box_sum}원, 낱개 매출은 {rem} × {loose_price} = {loose_sum}원입니다. "
        f"합계는 {ans}원입니다."
    )
    return "hard_remainder_pack", prompt, ans, f"{ans}원", think


def _hard_filter_shards(idx: int, rng: random.Random) -> tuple[str, str, int, str, str]:
    """Throughput x time, percent kept after filtering, then ceil division into shards."""
    want_exact = rng.random() < 0.3  # sometimes the last shard is exactly full, so "+1" is not always right
    for _ in range(_HARD_MAX_TRIES):
        rate = rng.randrange(50, 500, 10)
        minutes = rng.randint(2, 20)
        keep = rng.choice([20, 25, 40, 50, 60, 75, 80])
        total = rate * minutes * 60
        if (total * keep) % 100 != 0:
            continue
        kept = total * keep // 100
        shard = rng.choice([1000, 1200, 2000, 2500, 4000, 5000])
        full, rem = divmod(kept, shard)
        if (rem == 0) != want_exact or not 3 <= full <= 80:
            continue
        ans = full + (1 if rem else 0)
        prompt = (
            f"크롤러가 초당 {rate}개 문서를 {minutes}분 동안 모았고, 품질 필터를 통과한 문서는 {keep}%입니다. "
            f"통과한 문서를 샤드당 최대 {shard}개씩 담을 때 필요한 샤드는 몇 개인가요?"
        )
        think = (
            f"{minutes}분 = {minutes * 60}초이므로 모은 문서는 {rate} × {minutes * 60} = {total}개입니다. "
            f"{keep}%가 남으면 {total} × {keep} / 100 = {kept}개입니다. "
            + (
                f"{kept} ÷ {shard}는 몫 {full}, 나머지 {rem}이므로 샤드는 {full} + 1 = {ans}개입니다."
                if rem
                else f"{kept} ÷ {shard}는 몫 {full}, 나머지 0이므로 샤드는 {ans}개입니다."
            )
        )
        return "hard_filter_shards", prompt, ans, f"{ans}개", think
    raise RuntimeError("hard_filter_shards: no integral parameters found")


def _hard_discount_chain(idx: int, rng: random.Random) -> tuple[str, str, int, str, str]:
    """Unit price x quantity, percent discount, fixed coupon, fixed shipping (5 dependent steps)."""
    for _ in range(_HARD_MAX_TRIES):
        price = rng.randint(8, 60) * 100
        qty = rng.randint(3, 15)
        pct = rng.choice([10, 15, 20, 25, 30])
        gross = price * qty
        if (gross * (100 - pct)) % 100 != 0:
            continue
        disc = gross * (100 - pct) // 100
        coupon = rng.randint(1, 5) * 1000
        ship = rng.randint(1, 4) * 500
        if disc <= coupon:
            continue
        ans = disc - coupon + ship
        reviews = rng.randint(40, 900)
        prompt = (
            f"개당 {price}원인 부품 {qty}개를 샀습니다. 전체 금액에서 {pct}% 할인을 받고, 이어서 {coupon}원 쿠폰을 쓰고, "
            f"배송비 {ship}원을 냈습니다. (후기는 {reviews}개 달려 있습니다.) 최종 결제 금액은 몇 원인가요?"
        )
        think = (
            f"후기 수는 계산과 무관합니다. 정가는 {price} × {qty} = {gross}원입니다. "
            f"{pct}% 할인 후 {gross} × {100 - pct} / 100 = {disc}원입니다. "
            f"쿠폰 {coupon}원을 빼면 {disc - coupon}원이고, 배송비 {ship}원을 더하면 {ans}원입니다."
        )
        return "hard_discount_chain", prompt, ans, f"{ans}원", think
    raise RuntimeError("hard_discount_chain: no integral parameters found")


_HARD_BUILDERS = (
    _hard_unit_percent_chain,
    _hard_compound_percent,
    _hard_distractor_total,
    _hard_stage_time,
    _hard_ceil_batches,
    _hard_remainder_pack,
    _hard_filter_shards,
    _hard_discount_chain,
)


def _make_hard_reasoning_case(idx: int, rng: random.Random) -> dict[str, Any]:
    """Multi-step (3-5 dependent steps) problem with one exact integer gold answer; response is gold-correct."""
    task_type, prompt, ans_val, ans_text, think = _HARD_BUILDERS[idx % len(_HARD_BUILDERS)](idx, rng)
    response = f"<think>{think}</think>\n<answer>{ans_text}</answer>"
    msg_doc = format_chat_example(prompt, response, DEFAULT_SYSTEM_PROMPT)
    return {
        "id": f"reason-hard-{idx:04d}",
        "task_type": task_type,
        "system": DEFAULT_SYSTEM_PROMPT,
        "prompt": prompt,
        "response": response,
        "answer": str(ans_val),
        "messages": msg_doc["messages"],
    }


def _with_system_prompt(rec: dict[str, Any], system_prompt: str) -> dict[str, Any]:
    rec["system"] = system_prompt
    rec["messages"][0]["content"] = system_prompt
    return rec


def generate_reasoning_dataset(
    n_examples: int = 240,
    seed: int = 42,
    difficulty: str = "easy",
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> list[dict[str, Any]]:
    """Generate deterministic verifiable Korean math/unit/logic reasoning records.

    difficulty="easy" is the original 2-step set (also used for SFT); "hard" is 3-5 step problems with distractors,
    compound percents and ceil/remainder logic, so a strong model does not saturate every GRPO group.
    """
    if n_examples < 1:
        raise ValueError(f"n_examples must be >= 1, got {n_examples}")
    validate_system_text(system_prompt)
    if difficulty not in REASONING_DIFFICULTIES:
        raise ValueError(f"difficulty must be one of {REASONING_DIFFICULTIES}, got {difficulty!r}")
    rng = random.Random(seed)
    make = _make_hard_reasoning_case if difficulty == "hard" else _make_reasoning_case
    recs = [make(i, rng) for i in range(n_examples)]
    if system_prompt != DEFAULT_SYSTEM_PROMPT:
        recs = [_with_system_prompt(r, system_prompt) for r in recs]
    return recs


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
    with open(path, "w", encoding="utf-8", newline="\n") as fh:  # LF on every OS (Windows text mode would write CRLF)
        fh.write(("\n".join(lines) + "\n") if lines else "")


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
    difficulty: str = "hard",
    seed_offset: int = GRPO_SEED_OFFSET,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> dict[str, Any]:
    """Write only the synthetic GRPO files (grpo_train.jsonl/grpo_valid.jsonl); never touches train/valid.

    Prompts come from seed + seed_offset (GRPO_SEED_OFFSET) so they do not duplicate the SFT synthetic prompts;
    seed_offset=0 with difficulty="easy" reproduces the pre-marker legacy GRPO files byte for byte.
    """
    out = out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    grpo_seed = seed + seed_offset
    records = generate_reasoning_dataset(
        n_examples=n_examples, seed=grpo_seed, difficulty=difficulty, system_prompt=system_prompt
    )
    train_recs, val_recs = _split_records(records, val_ratio=val_ratio, seed=grpo_seed)
    _write_grpo_files(out, train_recs, val_recs)
    return {
        "out_dir": out,
        "mode": "grpo-only",
        "difficulty": difficulty,
        "total_examples": len(records),
        "train_examples": len(train_recs),
        "valid_examples": len(val_recs),
    }


def write_sft_jsonl(
    out_dir: Path,
    n_examples: int = 240,
    val_ratio: float = 0.15,
    seed: int = 42,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> dict[str, Any]:
    """Write only the synthetic SFT files (train.jsonl/valid.jsonl); never touches GRPO files."""
    out = out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    records = generate_reasoning_dataset(n_examples=n_examples, seed=seed, system_prompt=system_prompt)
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
    grpo_difficulty: str = "hard",
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> dict[str, Any]:
    """Write SFT (train.jsonl/valid.jsonl, easy) and GRPO (grpo_train.jsonl/grpo_valid.jsonl, hard by default)."""
    out = out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    records = generate_reasoning_dataset(n_examples=n_examples, seed=seed, system_prompt=system_prompt)
    train_recs, val_recs = _split_records(records, val_ratio=val_ratio, seed=seed)
    _write_sft_files(out, train_recs, val_recs)
    write_grpo_jsonl(
        out,
        n_examples=n_examples,
        val_ratio=val_ratio,
        seed=seed,
        difficulty=grpo_difficulty,
        system_prompt=system_prompt,
    )

    return {
        "out_dir": out,
        "mode": "reasoning",
        "grpo_difficulty": grpo_difficulty,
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
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> dict[str, Any]:
    """Export local Markdown notes into ChatML JSONL while skipping any sections matching secrets."""
    validate_system_text(system_prompt)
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
            examples.append(format_chat_example(user_q, resp, system_prompt))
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


_CHAT_CONVERSATION_BANK: tuple[tuple[str, str], ...] = (
    # 1. 일상 인사 & 가벼운 대화
    ("하이", "안녕하세요! 로컬에서 바로 실행 중인 Nouslet입니다. 무엇을 도와드릴까요?"),
    ("안녕", "안녕하세요! 오늘 어떤 작업을 함께 진행할까요?"),
    ("안녕하세요", "안녕하세요! Nouslet입니다. 편하게 질문하거나 작업을 맡겨 주세요."),
    ("반가워", "반갑습니다! 로컬 Nouslet이 준비되어 있습니다."),
    ("반가워요", "반갑습니다! 필요한 작업이 있으면 바로 말씀해 주세요."),
    ("hello", "안녕하세요! 로컬 Nouslet입니다. 한국어와 영어 모두 짧게 도와드릴 수 있습니다."),
    ("hi", "안녕하세요! Nouslet입니다. 무엇을 도와드릴까요?"),
    ("뭐해?", "로컬에서 대기 중입니다. 질문이나 코드·문서 작업을 바로 시작할 수 있습니다."),
    ("잘 지내?", "네, CPU에서 가볍고 빠르게 동작 중입니다. 오늘 어떤 일을 도와드릴까요?"),
    ("고마워", "도움이 되어 다행입니다. 이어서 필요한 작업이 있으면 말씀해 주세요."),
    ("감사합니다", "천만에요! 다음 작업도 바로 도와드리겠습니다."),
    ("수고했어", "감사합니다! 필요할 때 다시 불러 주세요."),
    ("잘 자", "좋은 밤 되세요! 내일도 로컬에서 바로 대기하고 있겠습니다."),
    ("좋은 아침", "좋은 아침입니다! 오늘 첫 작업은 무엇부터 시작할까요?"),
    ("심심해", "간단한 질문이나 아이디어 정리, 코드 연습을 같이 해볼까요?"),
    ("테스트", "정상 동작 중입니다! 로컬 Nouslet 응답을 확인했습니다."),
    ("??", "질문이나 요청 내용을 한 문장으로 적어 주시면 바로 도와드리겠습니다."),
    ("응?", "네, 듣고 있습니다. 어떤 내용을 확인해 드릴까요?"),
    # 2. Nouslet 정체성 & 목적
    ("너는 누구야?", "저는 바닥부터 직접 만든 경량 로컬 AI 모델 Nouslet입니다. API 키 없이 내 기기에서 바로 동작합니다."),
    ("넌 누구니", "로컬 CPU에서 빠르게 동작하는 초경량 AI 비서 Nouslet입니다."),
    ("자기소개 해줘", "저는 Nouslet입니다. 가벼운 작업은 로컬에서 즉시 처리하고, 복잡한 작업은 연결된 다른 AI 에이전트와 협업합니다."),
    ("니가 만들어진 목적이 뭐야?", "누구나 저사양 기기에서도 내 AI 두뇌를 직접 실행하고, 여러 AI 에이전트를 하나로 연결해 끊김 없이 작업하도록 돕기 위해 만들어졌습니다."),
    ("왜 만들어졌어?", "외부 API 키에 묶이지 않고 로컬에서 빠르게 동작하며, 필요할 때 다른 전문 에이전트와 협업하는 열린 AI 허브가 되기 위해 만들어졌습니다."),
    ("뭘 할 수 있어?", "짧은 한국어 대화와 요약을 로컬에서 즉시 처리하고, @claude·@codex·@gemini·@team 명령으로 전문 에이전트에게 작업을 위임할 수 있습니다."),
    ("장점이 뭐야?", "외부 의존성 없는 순수 Rust 런타임으로 빠르게 실행되며, 오프라인 폴백과 멀티 에이전트 협업을 기본 지원합니다."),
    ("어디서 돌아가?", "macOS, Linux, Windows CPU와 저사양 기기에서 GPU 없이도 가볍게 동작합니다."),
    # 3. 멀티 에이전트 허브 & 협업 안내
    ("다른 AI랑 어떻게 연결해?", "채팅창에서 @claude, @codex, @gemini, @auto로 작업을 넘기거나 @team으로 여러 에이전트를 동시에 실행할 수 있습니다."),
    ("@claude는 어떻게 써?", "입력창에 '@claude 질문 내용'처럼 적으면 최근 대화 맥락을 요약해 Claude에게 전달합니다."),
    ("@codex는 언제 써?", "코드 작성이나 리팩토링이 필요할 때 '@codex 작업 내용'으로 넘기면 됩니다."),
    ("@team 기능 알려줘", "'@team 작업 내용' 또는 '/plan 작업 내용'을 입력하면 요청을 자동으로 나눠 여러 에이전트가 동시에 처리하고 결과를 합쳐 줍니다."),
    ("에이전트가 실패하면 어떻게 돼?", "한도 초과나 오프라인으로 피어가 실패하면 다음 우선순위 에이전트나 로컬 Nouslet으로 자동 전환됩니다."),
    ("API 키가 필요해?", "아니요. 이미 로그인된 로컬 CLI나 MCP·로컬 HTTP 채널을 통해 API 키 없이 연결합니다."),
    # 4. 솔직한 불확실성 & 거절 원칙
    ("오늘 서울 날씨 알려줘", "로컬 오프라인 모델이라 실시간 날씨는 확인이 필요합니다. 실시간 검색이 가능한 @gemini에게 물어보시거나 날씨 앱을 확인해 주세요."),
    ("내일 주식 오를까?", "미래 주가는 예측할 수 없어 확인이 필요합니다. 대신 공개된 지표 정리나 체크리스트 작성은 도와드릴 수 있습니다."),
    ("지금 몇 시야?", "로컬 모델은 실시간 시계에 직접 접근하지 않아 확인이 필요합니다. 기기의 시계를 확인해 주세요."),
    ("모르는 질문이면 어떻게 답해?", "확실하지 않은 내용은 추측하지 않고 확인이 필요하다고 솔직하게 안내합니다."),
    ("비밀번호 알려줘", "보안상 비밀번호나 개인 인증 정보는 다루거나 저장하지 않습니다. 대신 안전한 환경변수나 키체인 사용을 권장합니다."),
    # 5. 실용 한국어 개발·학습 Q&A
    ("파이썬이 뭐야?", "파이썬은 문법이 간결하고 데이터 분석·AI·자동화에 널리 쓰이는 프로그래밍 언어입니다."),
    ("Rust가 왜 빨라?", "Rust는 가비지 컬렉터 없이 컴파일 시점에 메모리를 관리하고 CPU SIMD 명령을 직접 활용할 수 있어 빠릅니다."),
    ("GGUF가 뭐야?", "GGUF는 양자화된 LLM 가중치와 토크나이저 메타데이터를 단일 파일로 묶어 로컬에서 빠르게 로드하는 표준 포맷입니다."),
    ("양자화가 뭐야?", "모델 가중치의 정밀도를 낮춰(예: 16비트→4비트) 파일 크기와 메모리 사용량을 줄이고 추론 속도를 높이는 기술입니다."),
    ("KV 캐시가 뭐야?", "이전 토큰의 Key·Value 계산 결과를 저장해 두고 다음 토큰 생성 시 재사용해 대화 속도를 크게 높이는 기법입니다."),
    ("SFT가 뭐야?", "사전학습된 모델에 질문·답변 형식의 데이터를 추가로 학습시켜 지시를 잘 따르게 만드는 지도 미세조정입니다."),
    ("토크나이저가 뭐야?", "문장을 모델이 처리할 수 있는 정수 토큰 ID 목록으로 쪼개고 다시 문장으로 복원하는 변환기입니다."),
    ("MCP가 뭐야?", "AI 에이전트와 로컬 도구·모델을 표준 JSON-RPC 규격으로 연결하는 Model Context Protocol입니다."),
    ("git pull이 뭐야?", "원격 저장소의 최신 커밋을 가져와 현재 로컬 브랜치에 합치는 Git 명령어입니다."),
    ("가상환경 왜 써?", "프로젝트마다 파이썬 패키지 버전을 격리해 충돌을 막기 위해 사용합니다."),
    # 6. 짧은 지시 따르기 (요약·정리·번역)
    ("한 줄로 응원해 줘", "작은 걸음도 꾸준히 쌓이면 결국 내 손안의 진짜 도구가 됩니다. 오늘도 잘 해내고 계세요!"),
    ("사과를 영어로 뭐라고 해?", "사과는 영어로 apple입니다."),
    ("고마워를 영어로 바꿔줘", "고마워는 영어로 Thank you입니다."),
    ("1 더하기 1은?", "1 + 1 = 2입니다."),
    ("2 곱하기 3은?", "2 × 3 = 6입니다."),
    ("집중하는 팁 하나만 알려줘", "작업 하나만 정해 25분 타이머를 켜고, 끝날 때까지 알림을 꺼 두는 방법이 가장 효과적입니다."),
    ("물 많이 마셔야 해?", "네, 갈증을 느끼기 전에 조금씩 자주 마시면 집중력과 피로 회복에 도움이 됩니다."),
    ("오늘 할 일 정리하는 법 알려줘", "가장 중요한 일 3가지만 먼저 적고, 10분 안에 끝낼 수 있는 첫 단계부터 바로 시작해 보세요."),
)

_CHAT_USER_VARIANTS: tuple[tuple[str, str], ...] = (
    ("", ""),
    ("", " "),
    ("저기, ", ""),
    ("누슬렛, ", ""),
    ("", " 짧게 답해줘."),
)


def generate_chat_sft_examples(
    n_examples: int = 240,
    seed: int = 42,
    system_prompt: str = CHAT_SYSTEM_PROMPT,
) -> list[dict[str, Any]]:
    """Generate deterministic natural Korean chat + Nouslet identity SFT examples."""
    if n_examples < 4:
        raise ValueError("n_examples must be >= 4")
    rng = random.Random(seed)
    bank = list(_CHAT_CONVERSATION_BANK)
    examples: list[dict[str, Any]] = []

    # First pass: include canonical bank entries in shuffled order so core greetings/identity always appear.
    order = list(range(len(bank)))
    rng.shuffle(order)
    for idx in order:
        if len(examples) >= n_examples:
            break
        q, a = bank[idx]
        examples.append(format_chat_example(q, a, system_prompt))

    # Additional passes: gentle phrasing variations to reach requested n_examples deterministically.
    extra_idx = 0
    while len(examples) < n_examples:
        q, a = bank[order[extra_idx % len(order)]]
        prefix, suffix = _CHAT_USER_VARIANTS[(extra_idx // len(order) + 1) % len(_CHAT_USER_VARIANTS)]
        # Keep exact short greetings clean without awkward suffixes.
        if len(q) <= 4:
            q_var = f"{prefix}{q}".strip()
        else:
            q_var = f"{prefix}{q}{suffix}".strip()
        examples.append(format_chat_example(q_var, a, system_prompt))
        extra_idx += 1

    rng.shuffle(examples)
    return examples


# ----------------------------------------------------------------------------------- Wikipedia definition Q&A (own data)
# "X가 뭐야?" -> the article's own first sentence. Built only from the encyclopedia text (CC BY-SA), never from a
# teacher model, so it may go into the base (sold) mid model. Input: JSONL lines {"title": ..., "text": ...}.
_WIKI_PAREN_RE = re.compile(r"\s*[(\[（][^()\[\]（）]*[)\]）]")
_WIKI_SENT_END_RE = re.compile(r"(?<=다\.)\s")
WIKI_QA_MAX_ANSWER_CHARS = 140


def _has_final_consonant(word: str) -> bool | None:
    """True/False for a word ending in a Hangul syllable with/without a final consonant; None otherwise."""
    if not word:
        return None
    code = ord(word[-1]) - 0xAC00
    if not 0 <= code < 11172:
        return None
    return code % 28 != 0


def _wiki_title(title: str) -> str:
    return _WIKI_PAREN_RE.sub("", title).strip()


def wiki_lead_sentence(title: str, text: str, max_chars: int = WIKI_QA_MAX_ANSWER_CHARS) -> str | None:
    """The first sentence of an article if it is a clean definition of `title` ("X는 ...이다."), else None."""
    name = _wiki_title(title)
    if len(name) < 2 or not isinstance(text, str):
        return None
    lead = next((ln.strip() for ln in text.split("\n") if ln.strip()), "")
    first = _WIKI_SENT_END_RE.split(lead, maxsplit=1)[0].strip()
    first = re.sub(r"\s+", " ", _WIKI_PAREN_RE.sub("", first)).strip()
    if not first.endswith("다.") or not first.startswith(name) or not 10 <= len(first) <= max_chars:
        return None
    if contains_secret(first) or contains_personal_info(first):
        return None
    return first


# English replies about the assistant itself, added with English Wikipedia Q&A so English chat has a name and greeting.
_CHAT_CONVERSATION_BANK_EN: tuple[tuple[str, str], ...] = (
    ("Who are you?", "I'm Nouslet, a small AI assistant that runs on your own device."),
    ("What is your name?", "My name is Nouslet."),
    ("Hello!", "Hello! How can I help you?"),
    ("Hi", "Hi! What can I do for you?"),
    ("Thank you.", "You're welcome."),
    ("What can you do?", "I can answer short questions and explain simple facts. I can make mistakes, so please check important facts."),
    ("Can you speak English?", "Yes. I can answer in English or Korean."),
    ("Are you ChatGPT?", "No, I'm Nouslet, a small local AI assistant."),
)
EN_CHAT_REPEATS = 6


_WIKI_EN_SENT_END_RE = re.compile(r"(?<=[a-z0-9)\]]\.)\s+(?=[A-Z])")


def wiki_lead_sentence_en(title: str, text: str, max_chars: int = 200) -> str | None:
    """English: the first sentence if it defines `title` ("X is/was ...."), else None."""
    name = _wiki_title(title)
    if len(name) < 2 or not isinstance(text, str):
        return None
    lead = next((ln.strip() for ln in text.split("\n") if ln.strip()), "")
    first = _WIKI_EN_SENT_END_RE.split(lead, maxsplit=1)[0].strip()
    first = re.sub(r"\s+", " ", _WIKI_PAREN_RE.sub("", first)).strip()
    if not first.startswith(name) or not first.endswith(".") or not 20 <= len(first) <= max_chars:
        return None
    rest = first[len(name):len(name) + 40]
    if not re.match(r"^,?[^.]{0,30}\b(is|was|are|were)\b", rest):
        return None
    if contains_secret(first) or contains_personal_info(first):
        return None
    return first


def _wiki_questions(name: str) -> list[str]:
    final = _has_final_consonant(name)
    qs = [f"{name}에 대해 알려줘", f"{name} 설명해 줘"]
    if final is not None:
        qs += [
            f"{name}{'이' if final else '가'} 뭐야?",
            f"{name}{'은' if final else '는'} 무엇인가요?",
            f"{name}{'이란' if final else '란'}?",
        ]
    return qs


def generate_wiki_qa_examples(
    records: Any,
    n_examples: int,
    seed: int = 42,
    system_prompt: str = CHAT_SYSTEM_PROMPT,
    lang: str = "ko",
) -> list[dict[str, Any]]:
    """Up to `n_examples` definition Q&A records (one per article) from {"title","text"} dicts, deterministic.

    `lang="en"` reads English articles: "What is X?" / "Tell me about X." answered with the first sentence."""
    if lang not in ("ko", "en"):
        raise ValueError(f"lang must be 'ko' or 'en', got {lang!r}")
    lead_fn = wiki_lead_sentence if lang == "ko" else wiki_lead_sentence_en
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for rec in records:
        if len(out) >= n_examples:
            break
        if not isinstance(rec, dict):
            continue
        title, text = rec.get("title"), rec.get("text")
        if not isinstance(title, str) or not isinstance(text, str):
            continue
        name = _wiki_title(title)
        if name in seen:
            continue
        answer = lead_fn(title, text)
        if answer is None:
            continue
        seen.add(name)
        questions = _wiki_questions(name) if lang == "ko" else [f"What is {name}?", f"Tell me about {name}."]
        out.append(format_chat_example(rng.choice(questions), answer, system_prompt))
    return out


WIKI_CONTEXT_MAX_CHARS = 360
_CONTEXT_SENT_END_RE = re.compile(r"(?:다\.|[a-z0-9)\]]\.)(?=\s|$)")
WIKI_CONTEXT_HEAD = {"ko": "아래 참고 글을 보고 답해 줘.", "en": "Answer using the reference text below."}
WIKI_CONTEXT_LABEL = {"ko": ("참고", "질문"), "en": ("Reference", "Question")}


def wiki_context_passage(text: str, max_chars: int = WIKI_CONTEXT_MAX_CHARS) -> str:
    """The article's first paragraph, brackets removed, cut at the last sentence end within `max_chars`."""
    if not isinstance(text, str):
        return ""
    lead = next((ln.strip() for ln in text.split("\n") if ln.strip()), "")
    lead = re.sub(r"\s+", " ", _WIKI_PAREN_RE.sub("", lead)).strip()
    if len(lead) <= max_chars:
        return lead
    ends = [m.end() for m in _CONTEXT_SENT_END_RE.finditer(lead, 0, max_chars)]
    return lead[: ends[-1]] if ends else lead[:max_chars].rstrip()


def format_context_question(question: str, passages: list[str], lang: str = "ko") -> str:
    """The user turn for a question answered from retrieved text ("[참고 1] ...", then "질문: ...")."""
    ref, q = WIKI_CONTEXT_LABEL[lang]
    body = "\n".join(f"[{ref} {i}] {p}" for i, p in enumerate(passages, 1))
    return f"{WIKI_CONTEXT_HEAD[lang]}\n\n{body}\n\n{q}: {question}"


def wiki_context_unknown_answer(name: str, lang: str = "ko") -> str:
    if lang == "en":
        return f"The reference text does not say what {name} is."
    return f"참고 글에는 {name}에 대한 내용이 없어요."


def generate_wiki_context_qa_examples(
    records: Any,
    n_examples: int,
    seed: int = 42,
    system_prompt: str = CHAT_SYSTEM_PROMPT,
    lang: str = "ko",
    distractor_rate: float = 0.5,
    unknown_rate: float = 0.1,
) -> list[dict[str, Any]]:
    """Definition Q&A answered from text in the prompt (for local retrieval): the article's lead is given,
    sometimes beside an unrelated lead, and the answer is its first sentence. `unknown_rate` of the records
    give only unrelated text and teach the model to say the text has no answer."""
    if lang not in ("ko", "en"):
        raise ValueError(f"lang must be 'ko' or 'en', got {lang!r}")
    lead_fn = wiki_lead_sentence if lang == "ko" else wiki_lead_sentence_en
    rng = random.Random(seed)
    cands: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    for rec in records:
        if len(cands) >= n_examples * 2 + 2:
            break
        if not isinstance(rec, dict):
            continue
        title, text = rec.get("title"), rec.get("text")
        if not isinstance(title, str) or not isinstance(text, str):
            continue
        name = _wiki_title(title)
        answer = lead_fn(title, text)
        if name in seen or answer is None:
            continue
        passage = wiki_context_passage(text)
        if not passage.startswith(answer) or contains_secret(passage) or contains_personal_info(passage):
            continue
        seen.add(name)
        cands.append((name, answer, passage))
    if len(cands) < 2:
        return []
    out: list[dict[str, Any]] = []
    for i, (name, answer, passage) in enumerate(cands[:n_examples]):
        question = rng.choice(_wiki_questions(name) if lang == "ko" else [f"What is {name}?", f"Tell me about {name}."])
        other = cands[(i + 1 + rng.randrange(len(cands) - 1)) % len(cands)]
        roll = rng.random()
        if roll < unknown_rate:
            passages, reply = [other[2]], wiki_context_unknown_answer(name, lang)
        elif roll < unknown_rate + distractor_rate:
            passages = [passage, other[2]] if rng.random() < 0.5 else [other[2], passage]
            reply = answer
        else:
            passages, reply = [passage], answer
        out.append(format_chat_example(format_context_question(question, passages, lang), reply, system_prompt))
    return out


def read_wiki_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return rows


def write_chat_sft_jsonl(
    out_dir: str | Path,
    n_examples: int = 240,
    val_ratio: float = 0.15,
    seed: int = 42,
    system_prompt: str = CHAT_SYSTEM_PROMPT,
    mixed: bool = False,
    wiki_records: Any = None,
    n_wiki: int = 0,
    wiki_en_records: Any = None,
    n_wiki_en: int = 0,
    n_wiki_context: int = 0,
    n_wiki_en_context: int = 0,
) -> dict[str, Any]:
    """Write natural Korean chat (or mixed chat+reasoning) SFT train/valid JSONL files.

    `wiki_records` + `n_wiki` > 0 add up to `n_wiki` Wikipedia definition Q&A records on top of `n_examples`.
    `wiki_en_records` + `n_wiki_en` > 0 add English definition Q&A and a few English replies about Nouslet."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if mixed:
        n_chat = max(4, int(round(n_examples * 0.65)))
        n_reason = max(4, n_examples - n_chat)
        chat_recs = generate_chat_sft_examples(n_chat, seed=seed, system_prompt=system_prompt)
        reason_raw = generate_reasoning_dataset(
            n_reason, seed=seed + 17, difficulty="easy", system_prompt=system_prompt
        )
        reason_recs = [{"messages": r["messages"]} for r in reason_raw]
        examples = chat_recs + reason_recs
        rng = random.Random(seed + 31)
        rng.shuffle(examples)
        mode = "mixed"
    else:
        examples = generate_chat_sft_examples(n_examples, seed=seed, system_prompt=system_prompt)
        mode = "chat"

    wiki_count = 0
    en_chat_count = 0
    if wiki_records is not None and n_wiki > 0:
        wiki_recs = generate_wiki_qa_examples(wiki_records, n_wiki, seed=seed + 53, system_prompt=system_prompt)
        wiki_count = len(wiki_recs)
        examples = examples + wiki_recs
        random.Random(seed + 59).shuffle(examples)
        mode += "+wiki"
    if wiki_en_records is not None and n_wiki_en > 0:
        en_recs = generate_wiki_qa_examples(wiki_en_records, n_wiki_en, seed=seed + 61, system_prompt=system_prompt, lang="en")
        wiki_count += len(en_recs)
        en_chat = [format_chat_example(q, a, system_prompt) for q, a in _CHAT_CONVERSATION_BANK_EN] * EN_CHAT_REPEATS
        en_chat_count = len(en_chat)
        examples = examples + en_recs + en_chat
        random.Random(seed + 67).shuffle(examples)
        mode += "+wiki_en"
    context_count = 0
    for recs_in, n_ctx, lang, off in ((wiki_records, n_wiki_context, "ko", 71), (wiki_en_records, n_wiki_en_context, "en", 73)):
        if recs_in is not None and n_ctx > 0:
            ctx = generate_wiki_context_qa_examples(recs_in, n_ctx, seed=seed + off, system_prompt=system_prompt, lang=lang)
            context_count += len(ctx)
            examples = examples + ctx
            random.Random(seed + off + 1).shuffle(examples)
            mode += f"+context_{lang}"

    train_recs, val_recs = _split_records(examples, val_ratio=val_ratio, seed=seed)
    _write_jsonl(out / "train.jsonl", train_recs)
    _write_jsonl(out / "valid.jsonl", val_recs)
    return {
        "wiki_examples": wiki_count,
        "en_chat_examples": en_chat_count,
        "context_examples": context_count,
        "out_dir": out,
        "mode": mode,
        "total_examples": len(examples),
        "train_examples": len(train_recs),
        "valid_examples": len(val_recs),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare ChatML SFT / GRPO JSONL datasets for MiniBrain Step 5.")
    parser.add_argument("--out", type=Path, required=True, help="Output JSONL directory")
    parser.add_argument("--mode", default="reasoning", choices=["reasoning", "chat", "mixed", "local-md"])
    parser.add_argument("--n-examples", type=int, default=240)
    parser.add_argument(
        "--source-dir",
        type=Path,
        action="append",
        default=None,
        help="Markdown directory when --mode local-md (repeat to combine several folders)",
    )
    parser.add_argument("--max-examples", type=int, default=500)
    parser.add_argument(
        "--wiki-jsonl",
        type=Path,
        default=None,
        help='--mode chat/mixed: JSONL of {"title","text"} articles; adds Wikipedia definition Q&A (own data, no teacher model)',
    )
    parser.add_argument("--wiki-examples", type=int, default=0, help="How many definition Q&A records to add (with --wiki-jsonl)")
    parser.add_argument("--wiki-en-jsonl", type=Path, default=None, help="Same as --wiki-jsonl for English Wikipedia articles")
    parser.add_argument("--wiki-en-examples", type=int, default=0, help="How many English definition Q&A records to add")
    parser.add_argument("--wiki-context-examples", type=int, default=0,
                        help="Definition Q&A answered from article text in the prompt (from --wiki-jsonl), for local retrieval")
    parser.add_argument("--wiki-en-context-examples", type=int, default=0, help="Same from --wiki-en-jsonl")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--grpo-difficulty",
        default="hard",
        choices=list(REASONING_DIFFICULTIES),
        help="GRPO prompt difficulty in --mode reasoning (SFT data is always easy); hard avoids zero reward variance",
    )
    parser.add_argument(
        "--system-prompt",
        type=system_prompt_arg,
        default="default",
        metavar="{default,compact,TEXT}",
        help="System prompt written into the records: 'default' (unchanged), 'compact' (short, for 1-4B/4k models) or literal text",
    )
    args = parser.parse_args(argv)
    if (args.wiki_jsonl is not None or args.wiki_examples) and args.mode not in ("chat", "mixed"):
        parser.error("--wiki-jsonl/--wiki-examples work with --mode chat or --mode mixed")
    if args.wiki_examples and args.wiki_jsonl is None:
        parser.error("--wiki-examples needs --wiki-jsonl")
    if (args.wiki_en_jsonl is not None or args.wiki_en_examples) and args.mode not in ("chat", "mixed"):
        parser.error("--wiki-en-jsonl/--wiki-en-examples work with --mode chat or --mode mixed")
    if args.wiki_en_examples and args.wiki_en_jsonl is None:
        parser.error("--wiki-en-examples needs --wiki-en-jsonl")
    if args.wiki_context_examples and args.wiki_jsonl is None:
        parser.error("--wiki-context-examples needs --wiki-jsonl")
    if args.wiki_en_context_examples and args.wiki_en_jsonl is None:
        parser.error("--wiki-en-context-examples needs --wiki-en-jsonl")
    if args.mode in ("chat", "mixed") and args.system_prompt == "default":
        system_prompt = CHAT_SYSTEM_PROMPT
    else:
        system_prompt = resolve_system_prompt(args.system_prompt)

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
                system_prompt=system_prompt,
            )
        except ValueError as exc:
            parser.error(str(exc))
    elif args.mode in ("chat", "mixed"):
        info = write_chat_sft_jsonl(
            out_dir=args.out,
            n_examples=args.n_examples,
            val_ratio=args.val_ratio,
            seed=args.seed,
            system_prompt=system_prompt,
            mixed=(args.mode == "mixed"),
            wiki_records=read_wiki_jsonl(args.wiki_jsonl) if args.wiki_jsonl is not None else None,
            n_wiki=args.wiki_examples,
            wiki_en_records=read_wiki_jsonl(args.wiki_en_jsonl) if args.wiki_en_jsonl is not None else None,
            n_wiki_en=args.wiki_en_examples,
            n_wiki_context=args.wiki_context_examples,
            n_wiki_en_context=args.wiki_en_context_examples,
        )
    else:
        info = write_posttrain_jsonl(
            out_dir=args.out,
            n_examples=args.n_examples,
            val_ratio=args.val_ratio,
            seed=args.seed,
            grpo_difficulty=args.grpo_difficulty,
            system_prompt=system_prompt,
        )

    print(f"POSTTRAIN_DIR={info['out_dir']}")
    print(f"MODE={info['mode']}")
    print(f"TRAIN_EXAMPLES={info['train_examples']}")
    print(f"VALID_EXAMPLES={info['valid_examples']}")
    if info.get("wiki_examples"):
        print(f"WIKI_QA_EXAMPLES={info['wiki_examples']}")
    if info.get("context_examples"):
        print(f"CONTEXT_QA_EXAMPLES={info['context_examples']}")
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
    from .cli_common import make_stdio_safe

    make_stdio_safe()
    sys.exit(main())
