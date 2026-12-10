"""Hard GRPO data, synthetic-marker migration, zero-variance guard (TRL callback logic) and torch GRPO zero-std stats."""

from __future__ import annotations

import hashlib
import json
import sys
import types
from pathlib import Path

import pytest

from minibrain import grpo_torch
from minibrain.posttrain_data import (
    GRPO_GENERATOR_VERSION,
    generate_reasoning_dataset,
    score_reasoning_response,
    write_grpo_jsonl,
    write_posttrain_jsonl,
    write_sft_jsonl,
)
from minibrain.posttrain_data import (
    main as posttrain_main,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MAX_SCORE = 1.65


def _colab():  # type: ignore[no-untyped-def]
    sys.path.insert(0, str(REPO_ROOT / "colab"))
    try:
        import importlib

        return importlib.import_module("finetune_grpo_gguf_colab")
    finally:
        sys.path.pop(0)


def _rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


# a) hard generator ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [0, 1, 7, 42, 1042])
def test_hard_records_all_score_max(seed: int) -> None:
    recs = generate_reasoning_dataset(n_examples=500, seed=seed, difficulty="hard")
    assert len(recs) == 500
    for r in recs:
        assert r["answer"].isdigit() and int(r["answer"]) > 0
        assert score_reasoning_response(r["response"], r["answer"])["total"] == pytest.approx(MAX_SCORE)
        assert len(r["response"]) <= 600


def test_hard_variety_ids_and_determinism() -> None:
    recs = generate_reasoning_dataset(n_examples=64, seed=3, difficulty="hard")
    assert recs == generate_reasoning_dataset(n_examples=64, seed=3, difficulty="hard")
    types_hard = {r["task_type"] for r in recs}
    types_easy = {r["task_type"] for r in generate_reasoning_dataset(n_examples=64, seed=3)}
    assert len(types_hard) >= 6 and not (types_hard & types_easy)
    assert recs[0]["id"] == "reason-hard-0000" and recs[7]["id"] == "reason-hard-0007"
    assert len({r["prompt"] for r in recs}) > 60
    assert all(r["messages"][1]["content"] == r["prompt"] for r in recs)


def test_hard_has_multi_step_reasoning() -> None:
    for r in generate_reasoning_dataset(n_examples=80, seed=5, difficulty="hard"):
        assert r["response"].count("=") + r["response"].count("입니다") >= 3  # >= 3 dependent steps in <think>


def test_easy_default_is_unchanged_and_bad_difficulty_rejected() -> None:
    easy = generate_reasoning_dataset(n_examples=24, seed=42)
    assert easy == generate_reasoning_dataset(n_examples=24, seed=42, difficulty="easy")
    digest = hashlib.sha256(json.dumps(easy, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    assert digest == "86b20af7b595f466a464050c0ef15d1dd3ced0e4a69c27cc44182f4da4eeb5a7"  # output of the pre-change code
    assert easy[0]["id"] == "reason-0000"
    with pytest.raises(ValueError):
        generate_reasoning_dataset(n_examples=2, difficulty="impossible")


# b) writers + CLI ----------------------------------------------------------------------------------------------------
def test_grpo_default_hard_with_separate_seed_and_sft_stays_easy(tmp_path: Path) -> None:
    write_posttrain_jsonl(tmp_path / "full", n_examples=40, seed=9)
    write_grpo_jsonl(tmp_path / "g", n_examples=40, seed=9)
    write_sft_jsonl(tmp_path / "s", n_examples=40, seed=9)
    grpo = _rows(tmp_path / "g" / "grpo_train.jsonl") + _rows(tmp_path / "g" / "grpo_valid.jsonl")
    sft = _rows(tmp_path / "s" / "train.jsonl") + _rows(tmp_path / "s" / "valid.jsonl")
    assert all(r["id"].startswith("reason-hard-") for r in grpo)
    assert all(r["messages"][2]["content"].startswith("<think>") and "hard" not in r["messages"][0]["content"] for r in sft)
    sft_prompts = {r["messages"][1]["content"] for r in sft}
    assert not ({r["prompt"] for r in grpo} & sft_prompts)  # no GRPO prompt duplicates an SFT prompt
    for name in ("grpo_train.jsonl", "grpo_valid.jsonl"):  # full writer == grpo-only writer; SFT files identical to sft-only
        assert (tmp_path / "g" / name).read_bytes() == (tmp_path / "full" / name).read_bytes()
    assert (tmp_path / "s" / "train.jsonl").read_bytes() == (tmp_path / "full" / "train.jsonl").read_bytes()
    write_grpo_jsonl(tmp_path / "e", n_examples=10, seed=9, difficulty="easy")
    assert all(r["id"].startswith("reason-0") for r in _rows(tmp_path / "e" / "grpo_train.jsonl"))


def test_cli_grpo_difficulty(tmp_path: Path) -> None:
    assert posttrain_main(["--out", str(tmp_path / "a"), "--n-examples", "12"]) == 0
    assert _rows(tmp_path / "a" / "grpo_train.jsonl")[0]["id"].startswith("reason-hard-")
    assert posttrain_main(["--out", str(tmp_path / "b"), "--n-examples", "12", "--grpo-difficulty", "easy"]) == 0
    assert not _rows(tmp_path / "b" / "grpo_train.jsonl")[0]["id"].startswith("reason-hard-")
    assert _rows(tmp_path / "a" / "train.jsonl") == _rows(tmp_path / "b" / "train.jsonl")  # SFT always easy


# c) synthetic marker migration ---------------------------------------------------------------------------------------
def _legacy_dir(d: Path, mod) -> dict[str, bytes]:  # type: ignore[no-untyped-def]
    """SFT + easy GRPO synthetic files recorded in a marker without grpo_generator (what old runs left on Drive)."""
    write_sft_jsonl(d, n_examples=12, seed=1)
    write_grpo_jsonl(d, n_examples=12, seed=1, difficulty="easy")
    marker = {k: {n: mod._file_sig(d / n) for n in names} for k, names in mod._PAIR_FILES.items()}
    (d / mod.SYNTHETIC_MARKER).write_text(json.dumps({"synthetic": marker}), encoding="utf-8")
    return {n: (d / n).read_bytes() for names in mod._PAIR_FILES.values() for n in names}


def test_legacy_synthetic_grpo_regenerated_once(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    mod = _colab()
    before = _legacy_dir(tmp_path, mod)
    mod._ensure_posttrain_data(tmp_path, 12, 1)
    out = capsys.readouterr().out
    assert f"GRPO_DATA_REGENERATED={GRPO_GENERATOR_VERSION} (old=legacy)" in out
    assert "POSTTRAIN_DATA=synthetic,synthetic" in out
    for n in ("train.jsonl", "valid.jsonl"):  # SFT never regenerated
        assert (tmp_path / n).read_bytes() == before[n]
    new = _rows(tmp_path / "grpo_train.jsonl")
    assert new and all(r["id"].startswith("reason-hard-") for r in new)
    assert all(score_reasoning_response(r["response"], r["answer"])["total"] == pytest.approx(MAX_SCORE) for r in new)
    doc = json.loads((tmp_path / mod.SYNTHETIC_MARKER).read_text(encoding="utf-8"))
    assert doc["grpo_generator"] == GRPO_GENERATOR_VERSION
    assert doc["synthetic"]["grpo"]["grpo_train.jsonl"] == mod._file_sig(tmp_path / "grpo_train.jsonl")
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".grpo_regen") or p.suffix == ".tmp"]
    snapshot = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    mod._ensure_posttrain_data(tmp_path, 12, 1)  # second run: nothing to do
    out = capsys.readouterr().out
    assert "GRPO_DATA_REGENERATED" not in out and "POSTTRAIN_DATA=synthetic,synthetic" in out
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == snapshot


def test_known_older_generator_regenerated_unknown_kept(tmp_path: Path, monkeypatch, capsys) -> None:  # type: ignore[no-untyped-def]
    mod = _colab()
    before = _legacy_dir(tmp_path, mod)
    mf = tmp_path / mod.SYNTHETIC_MARKER

    def set_gen(v: str) -> None:
        doc = json.loads(mf.read_text(encoding="utf-8"))
        doc["grpo_generator"] = v
        mf.write_text(json.dumps(doc), encoding="utf-8")

    set_gen("reasoning-hard-v2")  # newer/unknown: never downgraded
    mod._ensure_posttrain_data(tmp_path, 12, 1)
    out = capsys.readouterr().out
    assert "NOTE" in out and "GRPO_DATA_REGENERATED" not in out and "POSTTRAIN_DATA=synthetic,synthetic" in out
    assert (tmp_path / "grpo_train.jsonl").read_bytes() == before["grpo_train.jsonl"]
    assert json.loads(mf.read_text(encoding="utf-8"))["grpo_generator"] == "reasoning-hard-v2"
    monkeypatch.setattr(mod, "_KNOWN_OLDER_GRPO_GENERATORS", frozenset({"reasoning-hard-v2"}))
    mod._ensure_posttrain_data(tmp_path, 12, 1)
    assert f"GRPO_DATA_REGENERATED={GRPO_GENERATOR_VERSION} (old=reasoning-hard-v2)" in capsys.readouterr().out


def test_regenerate_failure_restores_both_files(tmp_path: Path, monkeypatch, capsys) -> None:  # type: ignore[no-untyped-def]
    mod = _colab()
    before = _legacy_dir(tmp_path, mod)
    real = mod.os.replace
    calls = {"n": 0}

    def flaky(src, dst):  # type: ignore[no-untyped-def]
        calls["n"] += 1
        if calls["n"] == 4:  # 2 backups, 1st new file placed, 2nd new file fails
            raise PermissionError("boom")
        return real(src, dst)

    monkeypatch.setattr(mod.os, "replace", flaky)
    assert mod._regenerate_synthetic_grpo(tmp_path, 12, 1) is False
    monkeypatch.setattr(mod.os, "replace", real)
    assert "could not regenerate" in capsys.readouterr().out
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == {**before, mod.SYNTHETIC_MARKER: (tmp_path / mod.SYNTHETIC_MARKER).read_bytes()}
    # whole flow: failure keeps old files, reports synthetic and records no new generator
    calls["n"] = 0
    monkeypatch.setattr(mod.os, "replace", flaky)
    mod._ensure_posttrain_data(tmp_path, 12, 1)
    monkeypatch.setattr(mod.os, "replace", real)
    out = capsys.readouterr().out
    assert "GRPO_DATA_REGENERATED" not in out and (tmp_path / "grpo_train.jsonl").read_bytes() == before["grpo_train.jsonl"]
    assert (tmp_path / "grpo_valid.jsonl").read_bytes() == before["grpo_valid.jsonl"]
    assert "grpo_generator" not in json.loads((tmp_path / mod.SYNTHETIC_MARKER).read_text(encoding="utf-8"))
    assert not [p for p in tmp_path.iterdir() if "regen" in p.name]


def test_user_grpo_files_never_regenerated(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    mod = _colab()
    # (1) not in marker at all
    write_sft_jsonl(tmp_path / "a", n_examples=12, seed=1)
    write_grpo_jsonl(tmp_path / "a", n_examples=12, seed=1, difficulty="easy")
    snap = {p.name: p.read_bytes() for p in (tmp_path / "a").iterdir()}
    mod._ensure_posttrain_data(tmp_path / "a", 12, 1)
    assert "GRPO_DATA_REGENERATED" not in capsys.readouterr().out
    for n, b in snap.items():
        assert (tmp_path / "a" / n).read_bytes() == b
    # (2) in marker, but the user edited the file afterwards (signature mismatch)
    d = tmp_path / "b"
    d.mkdir()
    _legacy_dir(d, mod)
    g = d / "grpo_train.jsonl"
    g.write_text(g.read_text(encoding="utf-8") + '{"id": "mine", "prompt": "p", "answer": "1", "response": "r"}\n',
                 encoding="utf-8")
    edited = g.read_bytes()
    valid = (d / "grpo_valid.jsonl").read_bytes()
    mod._ensure_posttrain_data(d, 12, 1)
    out = capsys.readouterr().out
    assert "GRPO_DATA_REGENERATED" not in out and "POSTTRAIN_DATA=synthetic,user" in out
    assert g.read_bytes() == edited and (d / "grpo_valid.jsonl").read_bytes() == valid


def _legacy_unmarked(d: Path, n: int = 12, seed: int = 1) -> dict[str, bytes]:
    """What pre-marker code wrote: easy GRPO data from exactly `seed`, no posttrain_sources.json."""
    write_sft_jsonl(d, n_examples=n, seed=seed)
    write_grpo_jsonl(d, n_examples=n, seed=seed, difficulty="easy", seed_offset=0)
    return {p.name: p.read_bytes() for p in d.iterdir()}


def test_legacy_easy_output_for_240_42_is_reproduced(tmp_path: Path) -> None:
    write_grpo_jsonl(tmp_path, n_examples=240, seed=42, difficulty="easy", seed_offset=0)
    assert (tmp_path / "grpo_train.jsonl").stat().st_size == 117537  # size of the file on the user's Drive


def test_unmarked_legacy_easy_grpo_regenerated_and_marked(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    mod = _colab()
    before = _legacy_unmarked(tmp_path)
    mod._ensure_posttrain_data(tmp_path, 12, 1)
    out = capsys.readouterr().out
    assert f"GRPO_DATA_REGENERATED={GRPO_GENERATOR_VERSION} (old=legacy-unmarked-easy)" in out
    assert "POSTTRAIN_DATA=user,synthetic" in out
    assert (tmp_path / "train.jsonl").read_bytes() == before["train.jsonl"]
    assert _rows(tmp_path / "grpo_train.jsonl")[0]["id"].startswith("reason-hard-")
    doc = json.loads((tmp_path / mod.SYNTHETIC_MARKER).read_text(encoding="utf-8"))
    assert doc["grpo_generator"] == GRPO_GENERATOR_VERSION and set(doc["synthetic"]) == {"grpo"}
    mod._ensure_posttrain_data(tmp_path, 12, 1)
    assert "GRPO_DATA_REGENERATED" not in capsys.readouterr().out


def test_unmarked_one_byte_difference_stays_user(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    mod = _colab()
    _legacy_unmarked(tmp_path)
    g = tmp_path / "grpo_train.jsonl"
    raw = g.read_bytes()
    g.write_bytes(raw[:-2] + (b"X" if raw[-2:-1] != b"X" else b"Y") + raw[-1:])
    snap = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    mod._ensure_posttrain_data(tmp_path, 12, 1)
    out = capsys.readouterr().out
    assert "GRPO_DATA_REGENERATED" not in out and "POSTTRAIN_DATA=user,user" in out
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.name in snap} == snap
    # valid file altered instead of train: also user data
    d2 = tmp_path / "v"
    d2.mkdir()
    _legacy_unmarked(d2)
    (d2 / "grpo_valid.jsonl").write_bytes((d2 / "grpo_valid.jsonl").read_bytes() + b"\n")
    mod._ensure_posttrain_data(d2, 12, 1)
    assert "GRPO_DATA_REGENERATED" not in capsys.readouterr().out


def test_unmarked_legacy_with_other_n_or_seed_is_user(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    mod = _colab()
    _legacy_unmarked(tmp_path, n=12, seed=1)
    mod._ensure_posttrain_data(tmp_path, 13, 1)  # generator args differ -> cannot prove it is ours
    assert "GRPO_DATA_REGENERATED" not in capsys.readouterr().out


def test_old_mtime_marker_regenerates_only_if_content_is_legacy(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    mod = _colab()
    names = mod._PAIR_FILES["grpo"]

    def old_marker(d: Path) -> None:
        old = {"synthetic": {"grpo": {n: [(d / n).stat().st_size, 1] for n in names}}}
        (d / mod.SYNTHETIC_MARKER).write_text(json.dumps(old), encoding="utf-8")

    _legacy_unmarked(tmp_path)  # content equals the legacy easy output -> regenerated in the same run
    old_marker(tmp_path)
    mod._ensure_posttrain_data(tmp_path, 12, 1)
    out = capsys.readouterr().out
    assert "migrating" in out and f"GRPO_DATA_REGENERATED={GRPO_GENERATOR_VERSION} (old=legacy)" in out
    assert _rows(tmp_path / "grpo_train.jsonl")[0]["id"].startswith("reason-hard-")
    d2 = tmp_path / "other"  # same sizes recorded, but content is not the legacy output -> never overwritten
    d2.mkdir()
    write_sft_jsonl(d2, n_examples=12, seed=1)
    write_grpo_jsonl(d2, n_examples=12, seed=1, difficulty="easy")  # seed+1000 variant
    old_marker(d2)
    snap = {n: (d2 / n).read_bytes() for n in names}
    mod._ensure_posttrain_data(d2, 12, 1)
    out = capsys.readouterr().out
    assert "migrating" in out and "GRPO_DATA_REGENERATED" not in out
    assert {n: (d2 / n).read_bytes() for n in names} == snap


def test_old_mtime_marker_user_edit_same_size_untouched_over_two_runs(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    mod = _colab()
    write_sft_jsonl(tmp_path, n_examples=12, seed=1)
    write_grpo_jsonl(tmp_path, n_examples=12, seed=1, difficulty="easy", seed_offset=0)
    names = mod._PAIR_FILES["grpo"]
    g = tmp_path / "grpo_train.jsonl"
    raw = g.read_bytes()
    i = next(k for k, c in enumerate(raw) if 48 <= c <= 56)  # a digit that is not 9: bump it, size unchanged
    g.write_bytes(raw[:i] + bytes([raw[i] + 1]) + raw[i + 1 :])
    assert g.stat().st_size == len(raw)
    old = {"synthetic": {"grpo": {n: [(tmp_path / n).stat().st_size, 1] for n in names}}}
    (tmp_path / mod.SYNTHETIC_MARKER).write_text(json.dumps(old), encoding="utf-8")
    snap = {n: (tmp_path / n).read_bytes() for n in names}
    for _ in range(2):
        mod._ensure_posttrain_data(tmp_path, 12, 1)
        out = capsys.readouterr().out
        assert "POSTTRAIN_DATA=user,user" in out and "GRPO_DATA_REGENERATED" not in out
        assert {n: (tmp_path / n).read_bytes() for n in names} == snap
        marker_file = tmp_path / mod.SYNTHETIC_MARKER
        assert not marker_file.exists() or "grpo" not in json.loads(marker_file.read_text(encoding="utf-8"))["synthetic"]


def test_fresh_generation_records_generator(tmp_path: Path) -> None:
    mod = _colab()
    mod._ensure_posttrain_data(tmp_path, 12, 1)
    doc = json.loads((tmp_path / mod.SYNTHETIC_MARKER).read_text(encoding="utf-8"))
    assert doc["grpo_generator"] == GRPO_GENERATOR_VERSION
    assert _rows(tmp_path / "grpo_train.jsonl")[0]["id"].startswith("reason-hard-")
    assert not _rows(tmp_path / "train.jsonl")[0]["messages"][1]["content"].startswith("reason-hard")


# d) zero-std monitor + callback --------------------------------------------------------------------------------------
def test_monitor_consecutive_count_resets_and_stops_once() -> None:
    mod = _colab()
    m = mod.ZeroStdMonitor(patience=3)
    zero = {"frac_reward_zero_std": 1.0, "reward_std": 0.0}
    ok = {"frac_reward_zero_std": 0.5}
    assert [m.update(zero), m.update(zero), m.update(ok), m.update(zero), m.update(zero)] == [False] * 5
    assert m.update(zero) is True and m.consecutive == 3
    assert m.update(zero) is False  # already told the trainer to stop
    assert (m.n_zero, m.n_logged) == (6, 7)
    assert m.summary_lines()[0] == f"GRPO_ZERO_STD_FRAC={6 / 7:.4f}"
    assert m.summary_lines()[1] == "GRPO_ZERO_STD_COUNT=6/7"


def test_monitor_threshold_fallback_and_ignored_logs() -> None:
    mod = _colab()
    m = mod.ZeroStdMonitor(patience=2)
    assert m.update({"train_runtime": 3.0}) is False and m.update(None) is False and m.update({}) is False
    assert m.n_logged == 0  # lines without reward information do not count
    assert m.update({"frac_reward_zero_std": "0.99"}) is False  # >= 0.99 counts (string values tolerated)
    assert m.update({"frac_reward_zero_std": 0.98}) is False and m.consecutive == 0
    assert m.update({"reward_std": 0.0}) is False and m.update({"reward_std": "0"}) is True  # fallback: reward_std == 0
    assert mod.ZeroStdMonitor(patience=2).update({"reward_std": 0.3}) is False


def test_monitor_patience_zero_never_stops_but_counts() -> None:
    mod = _colab()
    m = mod.ZeroStdMonitor(patience=0)
    assert not any(m.update({"frac_reward_zero_std": 1.0}) for _ in range(50))
    assert m.fraction == 1.0 and m.n_logged == 50
    assert any("경고" in line for line in m.summary_lines())
    assert mod.ZeroStdMonitor().fraction == 0.0


def test_callback_sets_should_training_stop_and_prints(monkeypatch, capsys) -> None:  # type: ignore[no-untyped-def]
    mod = _colab()
    fake = types.ModuleType("transformers")
    fake.TrainerCallback = type("TrainerCallback", (), {})  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake)
    cb = mod.build_zero_std_callback(mod.ZeroStdMonitor(patience=2))
    assert isinstance(cb, fake.TrainerCallback)
    control = types.SimpleNamespace(should_training_stop=False)
    state = types.SimpleNamespace(global_step=4)
    cb.on_log(None, state, control, logs={"frac_reward_zero_std": 1.0})
    assert control.should_training_stop is False
    state.global_step = 5
    assert cb.on_log(None, state, control, logs={"frac_reward_zero_std": 1.0}) is control
    assert control.should_training_stop is True
    out = capsys.readouterr().out
    assert "GRPO_ZERO_STD_STOP=step 5: 2 consecutive logs with all completions scoring the same" in out
    assert "GRPO stopped early to save GPU time" in out and "[경고] GRPO 답이 모두 같은 점수" in out
    cb.on_log(None, state, control, logs=None)  # tolerant of logs=None


def test_module_imports_without_transformers_and_cli_flag(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    mod = _colab()
    monkeypatch.setitem(sys.modules, "transformers", None)  # ImportError on any import
    with pytest.raises(ImportError):
        mod.build_zero_std_callback(mod.ZeroStdMonitor())
    with pytest.raises(SystemExit):
        mod.main(["--zero-std-patience", "-1", "--dry-run"])


def test_dry_run_accepts_patience(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    mod = _colab()
    rc = mod.main(["--dry-run", "--zero-std-patience", "0", "--out-dir", str(tmp_path), "--n-examples", "12"])
    out = capsys.readouterr().out
    assert rc == 0 and "DRY_RUN_OK=1" in out and "SAMPLE_GOLD_SCORE=1.65" in out
    assert _rows(tmp_path / "data" / "grpo_train.jsonl")[0]["id"].startswith("reason-hard-")


# e) torch GRPO -------------------------------------------------------------------------------------------------------
def test_torch_grpo_reports_zero_std_frac(monkeypatch, capsys) -> None:  # type: ignore[no-untyped-def]
    kw = {"steps": 3, "group_size": 2, "n_examples": 4, "max_new_tokens": 4, "device_str": "cpu"}
    monkeypatch.setattr(grpo_torch, "score_reasoning_response", lambda text, gold: {"total": 0.5})
    res = grpo_torch.run_grpo_torch(**kw)
    assert res["zero_std_frac"] == 1.0 and res["zero_std_groups"] == 3
    assert "GRPO_ZERO_STD_FRAC=1.0000" in capsys.readouterr().out
    scores = iter([0.0, 1.0] * 3)
    monkeypatch.setattr(grpo_torch, "score_reasoning_response", lambda text, gold: {"total": next(scores)})
    res = grpo_torch.run_grpo_torch(**kw)
    assert res["zero_std_frac"] == 0.0 and "GRPO_ZERO_STD_FRAC=0.0000" in capsys.readouterr().out


# --- answer normalisation (units / polite endings) -------------------------------------------------------------------
@pytest.mark.parametrize(
    "ans,gold",
    [
        ("2040건", "2040"), ("11286명", "11286"), ("약 370초", "370"), ("370초입니다", "370"), ("370초입니다.", "370"),
        ("1,500원", "1500"), ("11개", "11"), ("3시간", "3"), ("370.", "370"), ("약 1,234 명입니다", "1234"), ("12MB", "12"),
    ],
)
def test_answers_with_units_and_endings_score_correct(ans: str, gold: str) -> None:
    r = score_reasoning_response(f"<think>풀이 과정을 적습니다.</think>\n<answer>{ans}</answer>", gold)
    assert r["correctness"] == 1.0 and r["total"] == pytest.approx(MAX_SCORE)


def test_normalisation_stays_exact() -> None:
    for ans, gold in [("2041건", "2040"), ("약 371초", "370"), ("370.5초", "370")]:
        assert score_reasoning_response(f"<think>풀이</think><answer>{ans}</answer>", gold)["correctness"] == 0.0


def test_every_hard_task_type_accepts_its_unit_word() -> None:
    recs = generate_reasoning_dataset(n_examples=200, seed=11, difficulty="hard")
    for r in recs:
        for unit in ("", "건", "명", "초", "개", "원", "MB", "회", "시간"):
            text = f"<think>풀이 과정입니다.</think><answer>약 {r['answer']}{unit}입니다.</answer>"
            assert score_reasoning_response(text, r["answer"])["correctness"] == 1.0


def test_ceil_and_shard_templates_mix_exact_and_leftover_cases() -> None:
    recs = [
        r
        for seed in range(4)
        for r in generate_reasoning_dataset(n_examples=800, seed=seed, difficulty="hard")
        if r["task_type"] in ("hard_ceil_batches", "hard_filter_shards")
    ]
    for tt in ("hard_ceil_batches", "hard_filter_shards"):
        sub = [r for r in recs if r["task_type"] == tt]
        frac = sum("나머지 0" in r["response"] for r in sub) / len(sub)
        assert 0.2 <= frac <= 0.4, (tt, frac)
        assert all(score_reasoning_response(r["response"], r["answer"])["total"] == pytest.approx(MAX_SCORE) for r in sub)


def test_default_patience_and_stop_message_window() -> None:
    mod = _colab()
    assert mod.ZeroStdMonitor().patience == 10
    m = mod.ZeroStdMonitor(patience=3)
    for _ in range(3):
        stop = m.update({"frac_reward_zero_std": 1.0})
    assert stop and "window=3 logs" in m.stop_lines(7)[0]
    assert mod.ZeroStdMonitor(patience=10).update({"frac_reward_zero_std": 1.0}) is False
    import contextlib
    import io

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), pytest.raises(SystemExit):
        mod.main(["--help"])
    assert "--zero-std-patience" in buf.getvalue() and "default 10" in buf.getvalue().replace("\n", " ")
