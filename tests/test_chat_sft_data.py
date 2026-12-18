"""Tests for natural Korean chat / mixed SFT dataset generation in posttrain_data."""

from __future__ import annotations

import json
from pathlib import Path

from minibrain.posttrain_data import (
    BANNED_SLOP_PHRASES,
    CHAT_SYSTEM_PROMPT,
    contains_secret,
    generate_chat_sft_examples,
    main as posttrain_main,
)


def test_chat_sft_examples_clean_deterministic_and_concise() -> None:
    a = generate_chat_sft_examples(n_examples=120, seed=42)
    b = generate_chat_sft_examples(n_examples=120, seed=42)
    assert a == b
    assert len(a) == 120

    users = []
    for rec in a:
        msgs = rec["messages"]
        assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
        assert msgs[0]["content"] == CHAT_SYSTEM_PROMPT
        user_txt = msgs[1]["content"]
        asst_txt = msgs[2]["content"]
        users.append(user_txt)
        assert not contains_secret(user_txt)
        assert not contains_secret(asst_txt)
        for slop in BANNED_SLOP_PHRASES:
            assert slop not in asst_txt
        assert len(asst_txt) <= 140

    assert "하이" in users
    assert "니가 만들어진 목적이 뭐야?" in users


def test_posttrain_cli_chat_and_mixed_modes(tmp_path: Path) -> None:
    chat_dir = tmp_path / "chat_sft"
    rc = posttrain_main(["--mode", "chat", "--out", str(chat_dir), "--n-examples", "80", "--seed", "7"])
    assert rc == 0
    train_lines = (chat_dir / "train.jsonl").read_text(encoding="utf-8").strip().splitlines()
    val_lines = (chat_dir / "valid.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(train_lines) + len(val_lines) == 80
    first = json.loads(train_lines[0])
    assert first["messages"][0]["content"] == CHAT_SYSTEM_PROMPT

    mixed_dir = tmp_path / "mixed_sft"
    rc2 = posttrain_main(["--mode", "mixed", "--out", str(mixed_dir), "--n-examples", "80", "--seed", "7"])
    assert rc2 == 0
    mixed_train = [json.loads(ln) for ln in (mixed_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    mixed_val = [json.loads(ln) for ln in (mixed_dir / "valid.jsonl").read_text(encoding="utf-8").splitlines()]
    all_asst = [r["messages"][2]["content"] for r in mixed_train + mixed_val]
    assert any("<think>" in txt for txt in all_asst)
    assert any("<think>" not in txt for txt in all_asst)


def test_chat_sft_end_to_end_with_sft_torch(tmp_path: Path) -> None:
    import pytest

    pytest.importorskip("torch")
    pytest.importorskip("numpy")
    from minibrain import sft_torch

    chat_dir = tmp_path / "chat_sft"
    assert posttrain_main(["--mode", "chat", "--out", str(chat_dir), "--n-examples", "60", "--seed", "42"]) == 0
    out_pt = tmp_path / "chat_sft.pt"
    res = sft_torch.run_sft_torch(
        preset="micro",
        sft_data=chat_dir / "train.jsonl",
        steps=10,
        batch_size=4,
        save_path=out_pt,
        device_str="cpu",
        amp="none",
    )
    assert out_pt.is_file()
    assert res["final_val_loss"] < res["init_val_loss"]


def test_personal_info_and_new_token_patterns() -> None:
    """Decided 2026-12-19: e-mail, phone numbers, JWT, hf_ and glpat- tokens never reach training data."""
    from minibrain.posttrain_data import contains_personal_info

    for text in (
        "메일은 hong.gildong@mail.example.com 로 주세요",
        "연락처 010-1234-5678",
        "연락처 010 1234 5678",
        "연락처 01012345678",
        "회사 02-123-4567",
        "울산 052-123-4567 로 전화",
        "call +1 415 555 0132",
        "+82 10-1234-5678",
    ):
        assert contains_personal_info(text), text
    for text in (
        "@claude 에게 물어봐",
        "@property 데코레이터와 user@host 표기",
        "2026-12-18 회의, 버전 0.5.0, 1588-1234",
        "시드 0123456789 와 3.14159265 와 12,345,678원",
        "x = 1 + 2, 온도 +25 도",
    ):
        assert not contains_personal_info(text), text
    assert contains_secret("h" + "f_AbCdEfGhIjKlMnOpQrStUvWxYz01234567")
    assert contains_secret("glp" + "at-abcDEF0123456789xyzQ")
    assert contains_secret("ey" + "JhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N")
    assert not contains_secret("self_hf_loader and the hf_hub module")
