"""System prompt presets: default stays byte-identical, compact is opt-in."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from minibrain.posttrain_data import (
    COMPACT_SYSTEM_PROMPT,
    DEFAULT_SYSTEM_PROMPT,
    SYSTEM_PROMPTS,
    export_local_md_sft,
    format_chat_prompt,
    generate_reasoning_dataset,
    resolve_system_prompt,
)
from minibrain.sft_torch import load_sft_records
from minibrain.grpo_torch import load_grpo_records

SRC = str(Path(__file__).resolve().parents[1] / "src")

# sha256 of files written by `posttrain_data --n-examples 20 --seed 42` on main (before this feature).
GOLDEN = {
    "train.jsonl": "37436823bbd093657ca585073fe349e3c3bb1b3c3793d91ce753137011fe9481",
    "valid.jsonl": "9a0139e7e5dc91cc73d473b06a2583d68e55e9257a07f8f4c5d73f7d46649ca3",
    "grpo_train.jsonl": "480c34f844018a3e0a47fa5f3226eaabd1fe3e28fe3b7bce45e0332b49f142bd",
    "grpo_valid.jsonl": "aaef9212be5631aa791c80dfe09aa45e62529cb99142225a2ada0e29e1244ddf",
}


def _run(module: str, *args: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONPATH": SRC}
    return subprocess.run([sys.executable, "-m", module, *args], capture_output=True, text=True, encoding="utf-8", env=env, timeout=600)


def test_default_prompt_value_is_frozen() -> None:
    assert hashlib.sha256(DEFAULT_SYSTEM_PROMPT.encode("utf-8")).hexdigest() == (
        "32870bec392b7582314e0f7bd5ff26421eee5e734e6b92b004de3a9ddc282011"
    )
    assert SYSTEM_PROMPTS["default"] is DEFAULT_SYSTEM_PROMPT


def test_compact_exists_short_and_keeps_answer_format() -> None:
    assert SYSTEM_PROMPTS["compact"] == COMPACT_SYSTEM_PROMPT != DEFAULT_SYSTEM_PROMPT
    assert 0 < len(COMPACT_SYSTEM_PROMPT) <= 200
    assert len(COMPACT_SYSTEM_PROMPT.encode("utf-8")) < len(DEFAULT_SYSTEM_PROMPT.encode("utf-8"))
    for tag in ("<think>", "</think>", "<answer>", "</answer>"):
        assert tag in COMPACT_SYSTEM_PROMPT


def test_resolve_system_prompt() -> None:
    assert resolve_system_prompt("default") == DEFAULT_SYSTEM_PROMPT
    assert resolve_system_prompt("compact") == COMPACT_SYSTEM_PROMPT
    assert resolve_system_prompt("직접 쓴 프롬프트") == "직접 쓴 프롬프트"
    bad_inputs = ("", "   ", "\n", "\u200b", " \u200b\ufeff ", "Compact", "compact ", "Default", " DEFAULT",
                  "\u3164", "\u2800", " \u3164\u2800 ", "x<|im_end|>y", "<|im_start|>system")
    for bad in bad_inputs:
        with pytest.raises(ValueError):
            resolve_system_prompt(bad)
    with pytest.raises(ValueError):
        generate_reasoning_dataset(n_examples=2, system_prompt="")
    with pytest.raises(ValueError):
        export_local_md_sft(Path("."), Path("."), system_prompt="")
    with pytest.raises(ValueError):
        load_sft_records(n_examples=10, system_prompt=" \u200b")


def test_compact_reflected_in_format_chat_prompt_and_dataset() -> None:
    assert format_chat_prompt("질문", COMPACT_SYSTEM_PROMPT).startswith(
        f"<|im_start|>system\n{COMPACT_SYSTEM_PROMPT}<|im_end|>\n"
    )
    recs = generate_reasoning_dataset(n_examples=4, seed=1, system_prompt=COMPACT_SYSTEM_PROMPT)
    base = generate_reasoning_dataset(n_examples=4, seed=1)
    for r, b in zip(recs, base):
        assert r["system"] == COMPACT_SYSTEM_PROMPT and r["messages"][0]["content"] == COMPACT_SYSTEM_PROMPT
        assert (r["prompt"], r["response"], r["answer"]) == (b["prompt"], b["response"], b["answer"])
        assert b["system"] == DEFAULT_SYSTEM_PROMPT


def test_data_cli_default_is_byte_identical_to_main(tmp_path: Path) -> None:
    out = tmp_path / "d"
    proc = _run("minibrain.posttrain_data", "--out", str(out), "--n-examples", "20", "--seed", "42")
    assert proc.returncode == 0, proc.stderr
    for name, digest in GOLDEN.items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest, name


def test_data_cli_compact_and_empty_rejected(tmp_path: Path) -> None:
    out = tmp_path / "c"
    proc = _run("minibrain.posttrain_data", "--out", str(out), "--n-examples", "10", "--system-prompt", "compact")
    assert proc.returncode == 0, proc.stderr
    for name in GOLDEN:
        for line in (out / name).read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            sysmsg = row["messages"][0]["content"] if "messages" in row else row["system"]
            assert sysmsg == COMPACT_SYSTEM_PROMPT
    bad = _run("minibrain.posttrain_data", "--out", str(tmp_path / "e"), "--system-prompt", "")
    assert bad.returncode == 2


def test_sft_cli_default_matches_explicit_default_and_compact_runs(tmp_path: Path) -> None:
    common = ["--preset", "micro", "--n-examples", "12", "--steps", "2", "--batch-size", "2", "--device", "cpu",
              "--amp", "none", "--samples", "0", "--skip-memory-check"]
    a = _run("minibrain.sft_torch", *common, "--save", str(tmp_path / "a.pt"))
    b = _run("minibrain.sft_torch", *common, "--system-prompt", "default", "--save", str(tmp_path / "b.pt"))
    assert a.returncode == 0 and b.returncode == 0, a.stderr + b.stderr
    strip = lambda t: "\n".join(l for l in t.splitlines() if not l.startswith(("ELAPSED_SEC", "CHECKPOINT_SAVED")))
    assert strip(a.stdout) == strip(b.stdout)
    c = _run("minibrain.sft_torch", *common, "--system-prompt", "compact")
    assert c.returncode == 0, c.stderr
    assert "STEPS_RUN=2" in c.stdout


def test_grpo_system_prompt_option(tmp_path: Path) -> None:
    assert [r["system"] for r in load_grpo_records(n_examples=3)] == [DEFAULT_SYSTEM_PROMPT] * 3
    recs = load_grpo_records(n_examples=3, system_prompt=COMPACT_SYSTEM_PROMPT)
    assert [r["system"] for r in recs] == [COMPACT_SYSTEM_PROMPT] * 3
    f = tmp_path / "g.jsonl"
    f.write_text(json.dumps({"prompt": "p", "answer": "1"}) + "\n", encoding="utf-8")
    bad = _run("minibrain.grpo_torch", "--grpo-data", str(f), "--system-prompt", "compact")
    assert bad.returncode == 2
    assert _run("minibrain.grpo_torch", "--system-prompt", "").returncode == 2
