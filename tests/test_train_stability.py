"""Training stability: non-finite guard, resumable data order/RNG, validation early stopping, GRPO regen crash
recovery, BPE encode-cache cap. CPU only."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Any

import pytest
import torch

from minibrain import bpe, train_torch
from minibrain.bpe import ByteBPETokenizer
from minibrain.model_torch import ModernGPT
from minibrain.posttrain_data import write_grpo_jsonl, write_sft_jsonl
from minibrain.train_torch import run_training_torch

REPO_ROOT = Path(__file__).resolve().parents[1]
PRETRAIN_PY = REPO_ROOT / "colab" / "pretrain_colab.py"

_TEXT = ("한국어 트랜스포머 학습 안정성 테스트 문장입니다. dropout weight decay 확인.\n" * 60).strip()


def _streams() -> tuple[ByteBPETokenizer, list[int], list[int]]:
    tok = ByteBPETokenizer.train(_TEXT, vocab_size=300, min_freq=2)
    ids = tok.encode(_TEXT, add_bos=True, add_eos=True)
    cut = int(len(ids) * 0.85)
    return tok, ids[:cut], ids[cut:]


def _run(**kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "preset": "micro", "steps": 8, "batch_size": 2, "seed": 7, "device_str": "cpu", "amp": "none",
        "max_new_tokens": 4, "dropout": 0.0,
    }
    base.update(kw)
    base.setdefault("preloaded", _streams())
    return run_training_torch(**base)


# 2. resume continues the data order ---------------------------------------------------------------------------------
def _spy_batches(monkeypatch: pytest.MonkeyPatch) -> list[torch.Tensor]:
    seen: list[torch.Tensor] = []
    orig = train_torch._sample_batch

    def spy(*a: Any, **k: Any) -> Any:
        x, y = orig(*a, **k)
        seen.append(x.clone())
        return x, y

    monkeypatch.setattr(train_torch, "_sample_batch", spy)
    return seen


@pytest.mark.parametrize("optim", ["adamw", "muon", "adafactor"])
def test_resume_continues_batches_and_losses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, optim: str) -> None:
    ck = tmp_path / "m.pt"
    seen = _spy_batches(monkeypatch)
    full = _run(optim_name=optim, save_path=ck, save_every=5, grad_accum=2)  # uninterrupted 8 steps, ckpt at step 5
    n_full = len(seen)
    assert n_full == 8 * 2
    full_batches = list(seen)
    seen.clear()
    resumed = _run(optim_name=optim, load_path=ck, resume=True, grad_accum=2)  # steps 6..8
    assert resumed["steps_run"] == 3 and len(seen) == 3 * 2
    for a, b in zip(full_batches[5 * 2 :], seen, strict=True):  # second half: identical window starts
        assert torch.equal(a, b)
    full_logs, res_logs = dict(full["step_logs"]), dict(resumed["step_logs"])
    for step in (6, 8):
        assert abs(full_logs[step] - res_logs[step]) < 1e-6
    for (n1, p1), (n2, p2) in zip(full["model"].named_parameters(), resumed["model"].named_parameters(), strict=True):
        assert n1 == n2 and torch.allclose(p1, p2, atol=1e-6, rtol=0)


def test_checkpoint_keeps_rng_state_and_old_checkpoint_notes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:  # type: ignore[no-untyped-def]
    ck = tmp_path / "m.pt"
    _run(save_path=ck, save_every=5)
    state = torch.load(ck, weights_only=True)["train_state"]
    assert "data_rng_state" in state and "torch_rng_state" in state and "evals_since_best" in state
    capsys.readouterr()
    _run(load_path=ck, resume=True)
    assert "data_rng_state" not in capsys.readouterr().out  # restored silently

    payload = torch.load(ck, weights_only=True)
    for key in ("data_rng_state", "torch_rng_state"):
        payload["train_state"].pop(key)
    old = tmp_path / "old.pt"
    torch.save(payload, old)
    seen = _spy_batches(monkeypatch)
    _run(load_path=old, resume=True)
    out = capsys.readouterr().out
    assert "NOTE: checkpoint has no data_rng_state (older version); data order restarts from the seed" in out
    assert "구버전" in out
    assert len(seen) == 3


# 1. non-finite guard ------------------------------------------------------------------------------------------------
def _nan_forward(monkeypatch: pytest.MonkeyPatch, bad_calls: set[int]) -> None:
    orig = ModernGPT.forward
    calls = {"n": 0}

    def fwd(self: ModernGPT, *a: Any, **k: Any) -> Any:
        logits, loss = orig(self, *a, **k)
        if self.training and loss is not None:
            calls["n"] += 1
            if calls["n"] in bad_calls:
                loss = loss * float("nan")
        return logits, loss

    monkeypatch.setattr(ModernGPT, "forward", fwd)


def test_nonfinite_steps_are_skipped_and_logged(monkeypatch: pytest.MonkeyPatch, capsys) -> None:  # type: ignore[no-untyped-def]
    _nan_forward(monkeypatch, {2, 3})  # steps 2 and 3 (grad_accum=1)
    res = _run(steps=6, verbose=True)
    out = capsys.readouterr().out
    assert res["nonfinite_skips"] == 2 and not res["nonfinite_stopped"] and res["steps_run"] == 6
    assert "NONFINITE_SKIP step=2 count=1" in out and "NONFINITE_SKIP step=3 count=2" in out
    assert "grad_norm=" in out
    assert all(bool(torch.isfinite(p).all()) for p in res["model"].parameters())


def test_nonfinite_skip_does_not_move_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    _nan_forward(monkeypatch, set(range(1, 100)))
    res = _run(steps=5, max_nonfinite_skips=100)
    ref = _run(steps=0)  # same seed: untouched initial weights
    assert res["nonfinite_skips"] == 5
    for p, q in zip(res["model"].parameters(), ref["model"].parameters(), strict=True):
        assert torch.equal(p, q)


def test_nonfinite_log_rate_limit(monkeypatch: pytest.MonkeyPatch, capsys) -> None:  # type: ignore[no-untyped-def]
    _nan_forward(monkeypatch, set(range(1, 200)) - set(range(8, 11)) - set(range(60, 64)))  # resets keep it from stopping
    _run(steps=120, max_nonfinite_skips=1000, batch_size=1)
    counts = [int(ln.rsplit("count=", 1)[1]) for ln in capsys.readouterr().out.splitlines() if ln.startswith("NONFINITE_SKIP")]
    assert counts[:5] == [1, 2, 3, 4, 5] and counts[5:] == [50, 100]


def test_nonfinite_stop_keeps_last_good_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:  # type: ignore[no-untyped-def]
    ck = tmp_path / "m.pt"
    _run(steps=2, save_path=ck, save_every=2)
    before = ck.read_bytes()
    _nan_forward(monkeypatch, set(range(1, 100)))
    res = _run(steps=10, max_nonfinite_skips=3, load_path=ck, resume=True, save_path=ck, save_every=1, eval_every=1)
    out = capsys.readouterr().out
    assert res["nonfinite_stopped"] and res["nonfinite_skips"] == 3
    assert "NONFINITE_STOP=" in out and "--lr" in out and "lower" in out
    assert ck.read_bytes() == before and not list(tmp_path.glob("*.best.pt"))


def test_main_exits_nonzero_and_skips_save_on_nonfinite_stop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:  # type: ignore[no-untyped-def]
    _nan_forward(monkeypatch, set(range(1, 100)))
    ck = tmp_path / "m.pt"
    argv = ["--steps", "10", "--vocab-size", "300", "--samples", "0", "--device", "cpu", "--amp", "none",
            "--batch-size", "2", "--max-new-tokens", "2", "--max-nonfinite-skips", "2", "--save", str(ck)]
    assert train_torch.main(argv) == 1
    out = capsys.readouterr().out
    assert "NONFINITE_SKIPS_TOTAL=2" in out and "AMP_SKIPPED_TOTAL=0" in out and not ck.exists()


def test_main_reports_totals_and_saves_normally(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    ck = tmp_path / "m.pt"
    argv = ["--steps", "4", "--vocab-size", "300", "--samples", "0", "--device", "cpu", "--amp", "none",
            "--batch-size", "2", "--max-new-tokens", "2", "--save", str(ck)]
    assert train_torch.main(argv) == 0
    assert "NONFINITE_SKIPS_TOTAL=0" in capsys.readouterr().out and ck.is_file()
    assert torch.load(ck, weights_only=True)["train_state"]["step_idx"] == 4


def _scaler_setup() -> tuple[torch.nn.Linear, torch.optim.Optimizer, torch.amp.GradScaler]:
    torch.manual_seed(0)
    lin = torch.nn.Linear(3, 1)
    return lin, torch.optim.SGD(lin.parameters(), lr=0.1), torch.amp.GradScaler("cpu", init_scale=1024.0)


def test_scaler_untouched_by_nonfinite_loss_skip_and_next_step_works() -> None:
    lin, opt, scaler = _scaler_setup()
    w0 = lin.weight.detach().clone()
    scaler.scale(lin(torch.ones(2, 3)).sum() * float("nan")).backward()
    train_torch._skip_nonfinite_step(opt, scaler)
    assert scaler.get_scale() == 1024.0  # a NaN loss is not a loss-scale problem: the scaler is left alone
    assert torch.equal(lin.weight, w0) and lin.weight.grad is None
    # the next normal step is still allowed (no "unscale_ already called" state left behind)
    scaler.scale(lin(torch.ones(2, 3)).sum()).backward()
    gn, skipped = train_torch._amp_optimizer_step(scaler, opt, lin.parameters())
    assert int(skipped) == 0 and torch.isfinite(gn) and not torch.equal(lin.weight, w0)


def test_amp_step_counts_scaler_skips() -> None:
    lin, opt, scaler = _scaler_setup()
    w0 = lin.weight.detach().clone()
    scaler.scale(lin(torch.ones(2, 3)).sum()).backward()
    lin.weight.grad = lin.weight.grad * float("inf")  # inf grads with a finite loss: the classic fp16 overflow
    _, skipped = train_torch._amp_optimizer_step(scaler, opt, lin.parameters())
    assert int(skipped) == 1 and scaler.get_scale() == 512.0 and torch.equal(lin.weight, w0)


# 3. early stopping --------------------------------------------------------------------------------------------------
def test_early_stop_triggers_and_runs_normal_end_path(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    ck = tmp_path / "m.pt"
    res = _run(steps=40, lr=0.0, eval_every=2, early_stop_evals=3, save_path=ck, verbose=True)  # lr 0: val never improves
    out = capsys.readouterr().out
    assert res["early_stopped"] and res["total_steps"] == 6 and res["evals_since_best"] == 3
    assert "EARLY_STOP=step 6: no val improvement > 0.002 in 3 evals (best " in out and "at step 0)" in out
    assert "조기 종료" in out and "TIME_BREAKDOWN_SEC=" in out
    assert res["eval_calls"] == 1 + 3 + 1  # initial + 3 periodic + final


def test_early_stop_off_by_default_and_with_real_improvement(capsys) -> None:  # type: ignore[no-untyped-def]
    res = _run(steps=10, lr=0.0, eval_every=2)
    assert not res["early_stopped"] and res["total_steps"] == 10
    capsys.readouterr()


def test_real_improvement_prevents_early_stop(monkeypatch: pytest.MonkeyPatch, capsys) -> None:  # type: ignore[no-untyped-def]
    _scripted_evals(monkeypatch, [3.0, 2.9, 2.8, 2.7, 2.6, 2.5, 2.4, 2.3])  # init + 6 evals + final, each gain >> delta
    res = _run(steps=6, lr=0.0, eval_every=1, early_stop_evals=2)
    assert not res["early_stopped"] and res["total_steps"] == 6 and res["evals_since_best"] == 0
    assert "EARLY_STOP" not in capsys.readouterr().out


def test_early_stop_counter_survives_resume(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    ck = tmp_path / "m.pt"
    first = _run(steps=40, lr=0.0, eval_every=2, early_stop_evals=3, save_path=ck, save_every=4, max_new_tokens=2)
    assert first["total_steps"] == 6
    # re-create the state of a run interrupted after 2 non-improving evals (step 4 save) and resume it
    payload = torch.load(ck, weights_only=True)
    assert payload["train_state"]["evals_since_best"] == 2
    capsys.readouterr()
    second = _run(steps=40, lr=0.0, eval_every=2, early_stop_evals=3, load_path=ck, resume=True)
    assert second["early_stopped"] and second["total_steps"] == 6 and second["steps_run"] == 2


def test_best_checkpoint_unchanged_by_early_stop(tmp_path: Path) -> None:
    ck = tmp_path / "m.pt"
    res = _run(steps=30, lr=3e-3, eval_every=3, save_path=ck, early_stop_evals=2, early_stop_min_delta=1e9)
    assert res["early_stopped"] and res["total_steps"] == 6
    assert ck.with_name("m.best.pt").is_file()  # first eval improved on init -> .best written as before


def test_cli_flags_defaults_and_passthrough(tmp_path: Path) -> None:
    seen: dict[str, Any] = {}

    def spy(**kw: Any) -> Any:
        seen.update(kw)
        raise SystemExit(0)

    orig = train_torch.run_training_torch
    train_torch.run_training_torch = spy  # type: ignore[assignment]
    try:
        with pytest.raises(SystemExit):
            train_torch.main([])
    finally:
        train_torch.run_training_torch = orig  # type: ignore[assignment]
    assert (seen["max_nonfinite_skips"], seen["early_stop_evals"], seen["early_stop_min_delta"]) == (20, 0, 0.002)

    def dry(*extra: str) -> list[str]:
        p = subprocess.run(
            [sys.executable, str(PRETRAIN_PY), "--dry-run", "--drive-dir", str(tmp_path / "d"), "--preset", "small", *extra],
            cwd=tempfile.gettempdir(), capture_output=True, text=True, check=False,
        )
        assert p.returncode == 0, p.stderr
        line = next(ln for ln in p.stdout.splitlines() if ln.startswith("PRETRAIN_PLAN_JSON="))
        return json.loads(line.split("=", 1)[1])["train_cmd"]

    base = dry()
    assert not {"--early-stop-evals", "--early-stop-min-delta", "--max-nonfinite-skips"} & set(base)
    cmd = dry("--early-stop-evals", "10", "--early-stop-min-delta", "0.005", "--max-nonfinite-skips", "5")
    assert cmd[cmd.index("--early-stop-evals") + 1] == "10"
    assert cmd[cmd.index("--early-stop-min-delta") + 1] == "0.005"
    assert cmd[cmd.index("--max-nonfinite-skips") + 1] == "5"


def test_notebook_cell_has_early_stop_and_bigger_val(tmp_path: Path) -> None:
    import ast

    nb = json.loads((REPO_ROOT / "colab" / "MiniBrain_Step5_Colab.ipynb").read_text(encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for src in code:
        ast.parse("\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith(("!", "%"))))
    cell = next(s for s in code if "pretrain_colab.py" in s)
    assert '"--early-stop-evals", "10"' in cell and '"--max-val-tokens", "131072"' in cell and "65536" not in cell


# 4. GRPO regen crash recovery ---------------------------------------------------------------------------------------
def _colab():  # type: ignore[no-untyped-def]
    sys.path.insert(0, str(REPO_ROOT / "colab"))
    try:
        import importlib

        return importlib.import_module("finetune_grpo_gguf_colab")
    finally:
        sys.path.pop(0)


def _legacy(d: Path, mod) -> dict[str, bytes]:  # type: ignore[no-untyped-def]
    write_sft_jsonl(d, n_examples=12, seed=1)
    write_grpo_jsonl(d, n_examples=12, seed=1, difficulty="easy")
    marker = {k: {n: mod._file_sig(d / n) for n in names} for k, names in mod._PAIR_FILES.items()}
    (d / mod.SYNTHETIC_MARKER).write_text(json.dumps({"synthetic": marker}), encoding="utf-8")
    return {n: (d / n).read_bytes() for n in mod._PAIR_FILES["grpo"]}


def _bak(d: Path, name: str) -> Path:
    return d / f"{name}.regen-bak"


def _assert_regenerated(d: Path, out: str, old: dict[str, bytes]) -> None:
    assert "GRPO_REGEN_RECOVERED=" in out and "GRPO_DATA_REGENERATED" in out
    assert not list(d.glob("*.regen-bak")) and not [p for p in d.iterdir() if p.name.startswith(".grpo_regen")]
    first = json.loads((d / "grpo_train.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert first["id"].startswith("reason-hard-")
    assert (d / "grpo_valid.jsonl").is_file() and (d / "grpo_train.jsonl").read_bytes() != old["grpo_train.jsonl"]


def test_regen_killed_after_both_backups(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    mod = _colab()
    old = _legacy(tmp_path, mod)
    for n in mod._PAIR_FILES["grpo"]:
        (tmp_path / n).rename(_bak(tmp_path, n))  # (a) only backups left
    mod._ensure_posttrain_data(tmp_path, 12, 1)
    out = capsys.readouterr().out
    assert "GRPO_REGEN_RECOVERED=grpo_train.jsonl,grpo_valid.jsonl" in out
    _assert_regenerated(tmp_path, out, old)


def test_regen_killed_after_first_backup(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    mod = _colab()
    old = _legacy(tmp_path, mod)
    (tmp_path / "grpo_train.jsonl").rename(_bak(tmp_path, "grpo_train.jsonl"))  # (b) train.bak + valid
    mod._ensure_posttrain_data(tmp_path, 12, 1)
    out = capsys.readouterr().out
    assert "GRPO_REGEN_RECOVERED=grpo_train.jsonl" in out and "grpo_valid.jsonl," not in out
    _assert_regenerated(tmp_path, out, old)


def test_regen_killed_after_new_train_placed(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    mod = _colab()
    old = _legacy(tmp_path, mod)
    for n in mod._PAIR_FILES["grpo"]:
        (tmp_path / n).rename(_bak(tmp_path, n))
    write_grpo_jsonl(tmp_path / "gen", n_examples=12, seed=1)  # (c) the real new-generator train file + both baks
    (tmp_path / "gen" / "grpo_train.jsonl").replace(tmp_path / "grpo_train.jsonl")
    (tmp_path / "gen" / "grpo_valid.jsonl").unlink()
    (tmp_path / "gen").rmdir()
    mod._ensure_posttrain_data(tmp_path, 12, 1)
    out = capsys.readouterr().out
    _assert_regenerated(tmp_path, out, old)


def test_recovery_restores_old_bytes_and_never_touches_user_files(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    mod = _colab()
    old = _legacy(tmp_path, mod)
    for n in mod._PAIR_FILES["grpo"]:
        (tmp_path / n).rename(_bak(tmp_path, n))
    assert mod._recover_interrupted_regen(tmp_path, 12, 1) == ["grpo_train.jsonl", "grpo_valid.jsonl"]
    assert {n: (tmp_path / n).read_bytes() for n in old} == old
    assert mod._recover_interrupted_regen(tmp_path, 12, 1) == []  # nothing left to do
    # a user's lone file without any backup is neither restored over nor deleted: the old safety error stays
    (tmp_path / "grpo_valid.jsonl").unlink()
    user = (tmp_path / "grpo_train.jsonl").read_bytes()
    with pytest.raises(FileNotFoundError):
        mod._ensure_posttrain_data(tmp_path, 12, 1)
    assert (tmp_path / "grpo_train.jsonl").read_bytes() == user
    capsys.readouterr()


def test_recovery_keeps_user_file_written_after_a_kill(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    mod = _colab()
    old = _legacy(tmp_path, mod)
    for n in mod._PAIR_FILES["grpo"]:
        (tmp_path / n).rename(_bak(tmp_path, n))
    user = b'{"prompt": "my own data"}\n'
    (tmp_path / "grpo_train.jsonl").write_bytes(user)  # user put a file there after the killed run
    restored = mod._recover_interrupted_regen(tmp_path, 12, 1)
    out = capsys.readouterr().out
    assert restored == ["grpo_valid.jsonl"]  # the missing target is restored, the user's file is not
    assert (tmp_path / "grpo_train.jsonl").read_bytes() == user
    assert _bak(tmp_path, "grpo_train.jsonl").read_bytes() == old["grpo_train.jsonl"]  # backup left in place
    assert "WARNING" in out and "grpo_train.jsonl" in out and "regen-bak" in out
    assert (tmp_path / "grpo_valid.jsonl").read_bytes() == old["grpo_valid.jsonl"]


def test_recovery_survives_read_only_failures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:  # type: ignore[no-untyped-def]
    mod = _colab()
    _legacy(tmp_path, mod)
    (tmp_path / "grpo_train.jsonl").rename(_bak(tmp_path, "grpo_train.jsonl"))

    def boom(*a: Any, **k: Any) -> None:
        raise OSError("read-only")

    monkeypatch.setattr(mod.os, "replace", boom)
    assert mod._recover_interrupted_regen(tmp_path, 12, 1) == []
    assert "WARNING" in capsys.readouterr().out and _bak(tmp_path, "grpo_train.jsonl").is_file()


# 5. BPE encode cache cap --------------------------------------------------------------------------------------------
def test_encode_cache_cap_does_not_change_output(monkeypatch: pytest.MonkeyPatch) -> None:
    assert bpe.ENCODE_CACHE_MAX == 1_000_000
    text = _TEXT + "\n" + "새로운 단어들 unseen words 12345 !?\n" * 5
    tok = ByteBPETokenizer.train(_TEXT, vocab_size=320, min_freq=2)
    big = tok.encode(text, add_bos=True, add_eos=True)
    monkeypatch.setattr(bpe, "ENCODE_CACHE_MAX", 1)
    small_tok = ByteBPETokenizer.train(_TEXT, vocab_size=320, min_freq=2)
    small = small_tok.encode(text, add_bos=True, add_eos=True)
    assert len(small_tok._encode_cache) <= 1 and len(tok._encode_cache) > 1
    assert small == big
    assert small_tok.encode(text, add_bos=True, add_eos=True) == big  # repeat (partially cached) is identical too


# A. early stop reference = best val BPB at the last counter reset ----------------------------------------------------
def _scripted_evals(monkeypatch: pytest.MonkeyPatch, values: list[float]) -> None:
    it = iter(values)
    monkeypatch.setattr(train_torch, "evaluate_torch", lambda *a, **k: (1.0, next(it)))


def test_early_stop_tiny_steady_gains_add_up_and_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    # init 3.000, then -0.0015 per eval (each < delta 0.002, cumulative > delta within N=3 evals): never stops
    vals = [3.0] + [3.0 - 0.0015 * k for k in range(1, 13)] + [2.9]  # init + 12 evals + final
    _scripted_evals(monkeypatch, vals)
    res = _run(steps=12, lr=0.0, eval_every=1, early_stop_evals=3, early_stop_min_delta=0.002)
    assert not res["early_stopped"] and res["total_steps"] == 12


def test_early_stop_flat_stops_after_n(monkeypatch: pytest.MonkeyPatch) -> None:
    _scripted_evals(monkeypatch, [3.0] * 20)
    res = _run(steps=12, lr=0.0, eval_every=1, early_stop_evals=3)
    assert res["early_stopped"] and res["total_steps"] == 3 and res["evals_since_best"] == 3


def test_early_stop_reference_is_best_at_last_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    # 3.0 -> 2.99 (gain .01 > delta: reset, ref 2.99) -> 2.9895, 2.989 (tiny; count 1, 2) -> 2.987: ref-ev = .003 > .002 reset
    _scripted_evals(monkeypatch, [3.0, 2.99, 2.9895, 2.989, 2.987, 2.987, 2.9])
    res = _run(steps=5, lr=0.0, eval_every=1, early_stop_evals=3, early_stop_min_delta=0.002)
    assert not res["early_stopped"] and res["evals_since_best"] == 1
    assert res["final_train_state"]["early_stop_ref"] == pytest.approx(2.987)


def test_early_stop_ref_persisted_and_old_checkpoint_falls_back(tmp_path: Path) -> None:
    ck = tmp_path / "m.pt"
    _run(steps=8, lr=0.0, eval_every=2, early_stop_evals=50, save_path=ck, save_every=5)
    payload = torch.load(ck, weights_only=True)
    assert "early_stop_ref" in payload["train_state"]
    payload["train_state"].pop("early_stop_ref")
    old = tmp_path / "old.pt"
    torch.save(payload, old)
    res = _run(steps=8, lr=0.0, eval_every=2, early_stop_evals=50, load_path=old, resume=True)
    assert res["final_train_state"]["early_stop_ref"] == pytest.approx(payload["train_state"]["best_val_bpb"])


# B. leftover .grpo_regen.* temp dirs ---------------------------------------------------------------------------------
def test_recovery_removes_only_our_regen_tmp_dirs(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    mod = _colab()
    old = _legacy(tmp_path, mod)
    junk = tmp_path / ".grpo_regen.abc123"
    junk.mkdir()
    (junk / "grpo_train.jsonl").write_text("half\n", encoding="utf-8")
    keep_dir = tmp_path / ".grpo_regen_other"  # different prefix: untouched
    keep_dir.mkdir()
    keep_file = tmp_path / ".grpo_regen.file"  # same prefix but not a directory: untouched
    keep_file.write_text("x", encoding="utf-8")
    mod._ensure_posttrain_data(tmp_path, 12, 1)
    capsys.readouterr()
    assert not junk.exists() and keep_dir.is_dir() and keep_file.is_file()
    assert (tmp_path / "grpo_train.jsonl").read_bytes() != old["grpo_train.jsonl"]  # regeneration still ran


def test_recovery_tmp_dir_removal_failure_only_warns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:  # type: ignore[no-untyped-def]
    mod = _colab()
    (tmp_path / ".grpo_regen.zzz").mkdir()

    def boom(*a: Any, **k: Any) -> None:
        raise OSError("nope")

    monkeypatch.setattr(mod.shutil, "rmtree", boom)
    assert mod._recover_interrupted_regen(tmp_path, 12, 1) == []
    assert "WARNING" in capsys.readouterr().out


# C. heap-based BPE training == original full-scan implementation ------------------------------------------------------
def _train_merges_reference(text: str, vocab_size: int, min_freq: int) -> list[tuple[int, int, int]]:
    """Verbatim copy of the pre-heap `ByteBPETokenizer.train` merge loop (full scan of pair_counts per merge)."""
    from collections import Counter, defaultdict

    first = bpe.FIRST_MERGE_ID
    target_merges = vocab_size - first
    chunk_counts: Counter[tuple[int, ...]] = Counter()
    for ch in bpe.CHUNK_RE.findall(text):
        seq = tuple(ch.encode("utf-8"))
        if seq:
            chunk_counts[seq] += 1
    seqs: list[list[int]] = [list(s) for s in chunk_counts]
    freqs: list[int] = list(chunk_counts.values())
    pair_counts: dict[tuple[int, int], int] = defaultdict(int)
    pair_to_seqs: dict[tuple[int, int], set[int]] = defaultdict(set)
    for idx, seq in enumerate(seqs):
        w = freqs[idx]
        for i in range(len(seq) - 1):
            pair = (seq[i], seq[i + 1])
            pair_counts[pair] += w
            pair_to_seqs[pair].add(idx)
    merges: list[tuple[int, int, int]] = []
    for step in range(target_merges):
        best_pair: tuple[int, int] | None = None
        best_freq = 0
        for pair, cnt in list(pair_counts.items()):
            if cnt <= 0:
                del pair_counts[pair]
                pair_to_seqs.pop(pair, None)
                continue
            if cnt > best_freq or (cnt == best_freq and (best_pair is None or pair > best_pair)):
                best_freq = cnt
                best_pair = pair
        if best_pair is None or best_freq < min_freq:
            break
        new_id = first + step
        merges.append((best_pair[0], best_pair[1], new_id))
        for idx in list(pair_to_seqs.get(best_pair, ())):
            old_seq = seqs[idx]
            w = freqs[idx]
            for i in range(len(old_seq) - 1):
                p = (old_seq[i], old_seq[i + 1])
                pair_counts[p] -= w
                pair_to_seqs[p].discard(idx)
            new_seq = bpe._apply_merge_to_seq(old_seq, best_pair, new_id)
            seqs[idx] = new_seq
            for i in range(len(new_seq) - 1):
                p = (new_seq[i], new_seq[i + 1])
                pair_counts[p] += w
                pair_to_seqs[p].add(idx)
    return merges


def _random_text(seed: int, n: int) -> str:
    import random

    r = random.Random(seed)
    return "".join(r.choice("abcdefgh \n가나다라마바사") for _ in range(n))


def _korean_like(seed: int, n_words: int) -> str:
    import random

    r = random.Random(seed)
    syl = [chr(0xAC00 + r.randrange(0, 11172, 37)) for _ in range(60)]
    return " ".join("".join(r.choice(syl) for _ in range(r.randint(1, 4))) + r.choice(["", "은", "는", "을", "다."]) for _ in range(n_words))


_BPE_CORPORA: dict[str, Any] = {
    "tiny_fixture": lambda: _TEXT,
    "random_a": lambda: _random_text(1, 4000),
    "random_b": lambda: _random_text(2, 6000),
    "random_bytes": lambda: bytes(__import__("random").Random(3).randrange(256) for _ in range(5000)).decode("latin-1"),
    "repeated_pattern": lambda: "ab ab ab abab aabb " * 300 + "xyxyxy " * 200,
    "all_ties": lambda: " ".join("abcdefg"[i % 7] + "abcdefg"[(i * 3) % 7] for i in range(2000)),
    "run_of_one_char": lambda: "aaaaaaaaaaaaaaa aaaaaaaa aaa " * 80,
    "korean_like": lambda: _korean_like(5, 5000),
    "repo_default_corpus": lambda: "\n".join(__import__("minibrain.data", fromlist=["x"]).build_default_corpus()),
}


@pytest.mark.parametrize("vocab", [300, 1000, 4096])
@pytest.mark.parametrize("min_freq", [1, 2, 3])
@pytest.mark.parametrize("name", sorted(_BPE_CORPORA))
def test_heap_bpe_merges_equal_reference(name: str, min_freq: int, vocab: int) -> None:
    text = _BPE_CORPORA[name]()
    assert ByteBPETokenizer.train(text, vocab_size=vocab, min_freq=min_freq).merges == _train_merges_reference(text, vocab, min_freq)


# review fixes ------------------------------------------------------------------------------------------------------
def _nan_backward(monkeypatch: pytest.MonkeyPatch, bad_calls: set[int]) -> None:
    """Finite loss, NaN gradients on the chosen training forward calls."""

    class NanGrad(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: torch.Tensor) -> torch.Tensor:
            return x.clone()

        @staticmethod
        def backward(ctx: Any, g: torch.Tensor) -> torch.Tensor:
            return g * float("nan")

    orig = ModernGPT.forward
    calls = {"n": 0}

    def fwd(self: ModernGPT, *a: Any, **k: Any) -> Any:
        logits, loss = orig(self, *a, **k)
        if self.training and loss is not None:
            calls["n"] += 1
            if calls["n"] in bad_calls:
                loss = NanGrad.apply(loss)
        return logits, loss

    monkeypatch.setattr(ModernGPT, "forward", fwd)


def test_nan_grads_with_finite_loss_are_skipped_without_scaler(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:  # type: ignore[no-untyped-def]
    _nan_backward(monkeypatch, {2, 3})
    ck = tmp_path / "m.pt"
    res = _run(steps=4, save_path=ck, save_every=3)  # save is due on a skipped step -> deferred to step 4
    assert res["nonfinite_skips"] == 2 and "NONFINITE_SKIP step=2 count=1" in capsys.readouterr().out
    assert all(bool(torch.isfinite(p).all()) for p in res["model"].parameters())
    saved = torch.load(ck, weights_only=True)
    assert saved["train_state"]["step_idx"] == 4  # deferred to the next finite step, not dropped
    assert all(bool(torch.isfinite(w).all()) for w in saved["weights"].values())


def test_nan_grad_stop_keeps_checkpoint_weights_finite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ck = tmp_path / "m.pt"
    _run(steps=2, save_path=ck, save_every=2)
    before = ck.read_bytes()
    _nan_backward(monkeypatch, set(range(1, 100)))
    res = _run(steps=10, max_nonfinite_skips=2, load_path=ck, resume=True, save_path=ck, save_every=1)
    assert res["nonfinite_stopped"] and ck.read_bytes() == before


def test_isolated_nan_on_save_step_defers_save(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _nan_forward(monkeypatch, {3})
    ck = tmp_path / "m.pt"
    _run(steps=4, save_path=ck, save_every=3)
    assert torch.load(ck, weights_only=True)["train_state"]["step_idx"] == 4


def test_resume_of_early_stopped_checkpoint_does_nothing(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    ck = tmp_path / "m.pt"
    first = _run(steps=40, lr=0.0, eval_every=2, early_stop_evals=3, save_path=ck, save_every=6)
    assert first["early_stopped"] and first["total_steps"] == 6
    before = ck.read_bytes()
    capsys.readouterr()
    res = _run(steps=40, lr=0.0, eval_every=2, early_stop_evals=3, load_path=ck, resume=True, save_path=ck)
    out = capsys.readouterr().out
    assert res["steps_run"] == 0 and res["resume_early_stopped"] and "EARLY_STOPPED_ALREADY=1" in out
    assert "--early-stop-evals 0" in out and ".best.pt" in out and "조기 종료" in out
    assert ck.read_bytes() == before
    again = _run(steps=40, lr=0.0, eval_every=2, early_stop_evals=6, load_path=ck, resume=True)  # raised limit: continues
    assert again["steps_run"] > 0 and not again["resume_early_stopped"]
    off = _run(steps=40, lr=0.0, eval_every=2, early_stop_evals=0, load_path=ck, resume=True)
    assert off["steps_run"] == 34


def test_main_resume_of_early_stopped_checkpoint_exits_zero_and_keeps_file(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    ck = tmp_path / "m.pt"
    base = ["--vocab-size", "300", "--samples", "0", "--device", "cpu", "--amp", "none", "--batch-size", "2",
            "--max-new-tokens", "2", "--lr", "0", "--eval-every", "2", "--early-stop-evals", "2", "--save", str(ck)]
    assert train_torch.main(["--steps", "30", "--save-every", "4", *base]) == 0
    before = ck.read_bytes()
    capsys.readouterr()
    assert train_torch.main(["--steps", "30", "--load", str(ck), "--resume", *base]) == 0
    out = capsys.readouterr().out
    assert "EARLY_STOPPED_ALREADY=1" in out and "NOT_SAVED" in out and ck.read_bytes() == before


def test_warn_when_early_stop_without_eval_every(capsys) -> None:  # type: ignore[no-untyped-def]
    _run(steps=2, early_stop_evals=3)
    assert "WARNING: --early-stop-evals has no effect" in capsys.readouterr().out


def test_old_checkpoint_best_step_unknown(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    ck = tmp_path / "m.pt"
    _run(steps=8, lr=0.0, eval_every=100, save_path=ck, save_every=2)
    payload = torch.load(ck, weights_only=True)
    for k in ("best_step", "evals_since_best", "early_stop_ref"):
        payload["train_state"].pop(k, None)
    torch.save(payload, ck)
    capsys.readouterr()
    _run(steps=40, lr=0.0, eval_every=1, early_stop_evals=2, load_path=ck, resume=True)
    assert "at step unknown)" in capsys.readouterr().out


def test_scaler_state_roundtrips_through_weights_only_checkpoint(tmp_path: Path) -> None:
    sc = torch.amp.GradScaler("cpu", init_scale=2.0**12)
    path = tmp_path / "s.pt"
    torch.save({"train_state": {"scaler_state": sc.state_dict()}}, path)
    state = torch.load(path, weights_only=True)["train_state"]["scaler_state"]
    fresh = torch.amp.GradScaler("cpu")
    fresh.load_state_dict(state)
    assert fresh.get_scale() == 2.0**12


def test_no_scaler_state_on_cpu_checkpoint(tmp_path: Path) -> None:
    ck = tmp_path / "m.pt"
    _run(steps=2, save_path=ck, save_every=2)
    assert "scaler_state" not in torch.load(ck, weights_only=True)["train_state"]


def test_heap_rebuild_keeps_merges_identical(monkeypatch: pytest.MonkeyPatch) -> None:
    text = _korean_like(9, 6000)
    ref = _train_merges_reference(text, 1500, 2)
    import heapq as _hq

    pushes = {"n": 0}
    orig_heapify = _hq.heapify

    def counting(h: list) -> None:  # type: ignore[type-arg]
        pushes["n"] += 1
        orig_heapify(h)

    monkeypatch.setattr(bpe.heapq, "heapify", counting)
    monkeypatch.setattr(bpe, "HEAP_REBUILD_SLACK", 0)  # force frequent rebuilds
    # Pin the Python trainer: with a built rust/target/release binary, backend="auto" hands
    # texts this large to Rust and the heap being counted here is never used.
    tok = ByteBPETokenizer.train(text, vocab_size=1500, min_freq=2, backend="python")
    assert tok.merges == ref and pushes["n"] >= 3  # initial heapify + rebuilds


def test_micro_losses_are_cloned_not_views_of_module_output(monkeypatch: pytest.MonkeyPatch) -> None:
    outs: list[torch.Tensor] = []
    orig = ModernGPT.forward

    def fwd(self: ModernGPT, *a: Any, **k: Any) -> Any:
        logits, loss = orig(self, *a, **k)
        if self.training and loss is not None:
            outs.append(loss)
        return logits, loss

    stacked: list[list[torch.Tensor]] = []
    orig_stack = torch.stack

    def spy_stack(tensors: Any, *a: Any, **k: Any) -> torch.Tensor:
        stacked.append(list(tensors))
        return orig_stack(tensors, *a, **k)

    monkeypatch.setattr(ModernGPT, "forward", fwd)
    _run(steps=1, grad_accum=2)  # warm path first without the stack spy (eval does not use stack)
    outs.clear()
    monkeypatch.setattr(torch, "stack", spy_stack)
    _run(steps=1, grad_accum=2)
    ptrs = {o.data_ptr() for o in outs}
    step_lists = [lst for lst in stacked if len(lst) == 3 and all(t.dim() == 0 for t in lst)]  # training loop: 2 losses + grad norm (0-dim)
    assert step_lists and all(t.data_ptr() not in ptrs for t in step_lists[0][:2])


# regen recovery: backup cleanup that was cut short ---------------------------------------------------------------------
def _finished_regen_state(tmp_path: Path, mod, capsys) -> tuple[dict[str, bytes], dict[str, bytes]]:  # type: ignore[no-untyped-def]
    """New pair in place, both old backups left behind, marker still holding the OLD hashes (it is rewritten only after
    the backup unlinks), as after a kill right after the renames."""
    old = _legacy(tmp_path, mod)
    write_grpo_jsonl(tmp_path / "gen", n_examples=12, seed=1)
    for n in mod._PAIR_FILES["grpo"]:
        (tmp_path / n).rename(_bak(tmp_path, n))
        (tmp_path / "gen" / n).replace(tmp_path / n)
    (tmp_path / "gen").rmdir()
    capsys.readouterr()
    return old, {n: (tmp_path / n).read_bytes() for n in old}


def test_recovery_s4_finished_regen_with_one_stale_backup(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    mod = _colab()
    old, new = _finished_regen_state(tmp_path, mod, capsys)
    _bak(tmp_path, "grpo_train.jsonl").unlink()  # killed between the two backup unlinks
    mod._ensure_posttrain_data(tmp_path, 12, 1)
    out = capsys.readouterr().out
    assert "GRPO_REGEN_STALE_BACKUPS_REMOVED=grpo_valid.jsonl" in out and "GRPO_REGEN_RECOVERED" not in out
    assert not list(tmp_path.glob("*.regen-bak"))
    assert {n: (tmp_path / n).read_bytes() for n in old} == new  # no old/new mix


def test_recovery_user_made_backup_is_kept_with_warning(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    mod = _colab()
    write_sft_jsonl(tmp_path, n_examples=12, seed=1)
    write_grpo_jsonl(tmp_path, n_examples=12, seed=1)  # current-generator pair in place, no marker entry
    user = b'{"id": "user-own-backup", "prompt": "mine", "answer": "1"}\n'
    _bak(tmp_path, "grpo_train.jsonl").write_bytes(user)
    assert mod._recover_interrupted_regen(tmp_path, 12, 1) == []
    out = capsys.readouterr().out
    assert _bak(tmp_path, "grpo_train.jsonl").read_bytes() == user  # not proven synthetic -> never deleted
    assert "WARNING" in out and "regen-bak" in out and "STALE_BACKUPS_REMOVED" not in out


def test_recovery_removes_legacy_easy_backup_without_marker(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    mod = _colab()
    old, new = _finished_regen_state(tmp_path, mod, capsys)
    (tmp_path / mod.SYNTHETIC_MARKER).unlink()  # pre-marker data: the backups are provable as legacy-easy output
    write_grpo_jsonl(tmp_path / "leg", n_examples=12, seed=1, difficulty="easy", seed_offset=0)  # true pre-marker bytes
    for n in mod._PAIR_FILES["grpo"]:
        (tmp_path / "leg" / n).replace(_bak(tmp_path, n))
    (tmp_path / "leg").rmdir()
    assert mod._recover_interrupted_regen(tmp_path, 12, 1) == []
    assert "STALE_BACKUPS_REMOVED" in capsys.readouterr().out
    assert not list(tmp_path.glob("*.regen-bak")) and {n: (tmp_path / n).read_bytes() for n in old} == new


def test_recovery_s6_rerun_with_other_args_after_finished_regen(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    mod = _colab()
    old = _legacy(tmp_path, mod)  # marker still records the old pair, as in a crashed regeneration
    write_grpo_jsonl(tmp_path / "gen", n_examples=12, seed=1)
    for n in mod._PAIR_FILES["grpo"]:
        (tmp_path / n).rename(_bak(tmp_path, n))
        (tmp_path / "gen" / n).replace(tmp_path / n)  # new files in place, both backups left behind
    (tmp_path / "gen").rmdir()
    new = {n: (tmp_path / n).read_bytes() for n in old}
    capsys.readouterr()
    assert mod._recover_interrupted_regen(tmp_path, 14, 2) == []  # different n_examples/seed than the crashed run
    out = capsys.readouterr().out
    assert "GRPO_REGEN_STALE_BACKUPS_REMOVED=" in out and "WARNING" not in out
    assert not list(tmp_path.glob("*.regen-bak")) and {n: (tmp_path / n).read_bytes() for n in old} == new


def test_recovery_restores_unprovable_backup_into_missing_target(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    mod = _colab()
    write_sft_jsonl(tmp_path, n_examples=12, seed=1)  # legacy dir: no marker at all
    write_grpo_jsonl(tmp_path, n_examples=12, seed=1, difficulty="easy", seed_offset=0)
    legacy = (tmp_path / "grpo_train.jsonl").read_bytes()
    (tmp_path / "grpo_train.jsonl").rename(_bak(tmp_path, "grpo_train.jsonl"))  # killed after rename 1; train missing
    assert mod._recover_interrupted_regen(tmp_path, 20, 5) == ["grpo_train.jsonl"]  # rerun with other n_examples/seed
    assert (tmp_path / "grpo_train.jsonl").read_bytes() == legacy and not list(tmp_path.glob("*.regen-bak"))
    capsys.readouterr()
    mod._ensure_posttrain_data(tmp_path, 20, 5)  # the pair check passes (no FileNotFoundError)


# regen journal: hard kill (fork + os._exit) at every step of _regenerate_synthetic_grpo, then rerun ---------------------
_KILL_POINTS = [
    ("tmp_written", 0), ("fsync", 0),  # before the journal exists / while its temp file is being written
    ("replace", 1),  # journal in place, nothing renamed
    ("replace", 2), ("replace", 3), ("replace", 4), ("replace", 5),  # after rename 1..4
    ("unlink", 1), ("unlink", 2),  # after each backup unlink
    ("replace", 6),  # after the marker write
    ("journal_unlink", 0),  # right before the journal delete
]


def _fork_and_kill(mod, d: Path, kind: str, k: int) -> None:  # type: ignore[no-untyped-def]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # "multi-threaded fork": the child only does file I/O
        pid = os.fork()
    if pid == 0:  # child: patch, run, die hard at the chosen point (no finally blocks, like SIGKILL)
        try:
            sys.stdout = open(os.devnull, "w")  # noqa: SIM115
            cnt = {"n": 0}
            if kind == "tmp_written":
                real_w = mod.write_grpo_jsonl

                def w(*a: Any, **kw: Any) -> Any:
                    r = real_w(*a, **kw)
                    if Path(kw["out_dir"]).name.startswith(mod._REGEN_TMP_PREFIX):
                        os._exit(9)
                    return r

                mod.write_grpo_jsonl = w
            elif kind == "fsync":
                os.fsync = lambda fd: os._exit(9)  # type: ignore[assignment]
            elif kind == "replace":
                real_r = os.replace

                def r(a: Any, b: Any, *x: Any, **kw: Any) -> None:
                    real_r(a, b, *x, **kw)
                    cnt["n"] += 1
                    if cnt["n"] == k:
                        os._exit(9)

                os.replace = r  # type: ignore[assignment]
            else:
                real_u = Path.unlink

                def u(self: Path, *a: Any, **kw: Any) -> None:
                    if kind == "journal_unlink" and self.name == mod._REGEN_JOURNAL:
                        os._exit(9)
                    real_u(self, *a, **kw)
                    if kind == "unlink" and self.name.endswith(".regen-bak"):
                        cnt["n"] += 1
                        if cnt["n"] == k:
                            os._exit(9)

                Path.unlink = u  # type: ignore[method-assign]
            mod._ensure_posttrain_data(d, 12, 1)
        finally:
            os._exit(0)
    _, status = os.waitpid(pid, 0)
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 9, f"kill point {kind}/{k} was never reached"


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.parametrize("marker", ["sha", "none"])
@pytest.mark.parametrize("rerun_n", [12, 20])
@pytest.mark.parametrize(("kind", "k"), _KILL_POINTS)
def test_regen_journal_kill_matrix(tmp_path: Path, capsys, kind: str, k: int, rerun_n: int, marker: str) -> None:  # type: ignore[no-untyped-def]
    mod = _colab()
    _legacy(tmp_path, mod)
    if marker == "none":  # pre-marker data: provable only as the legacy easy generator's exact bytes
        (tmp_path / mod.SYNTHETIC_MARKER).unlink()
        write_grpo_jsonl(tmp_path, n_examples=12, seed=1, difficulty="easy", seed_offset=0)
    _fork_and_kill(mod, tmp_path, kind, k)
    capsys.readouterr()
    mod._ensure_posttrain_data(tmp_path, rerun_n, 1)  # must not raise
    out = capsys.readouterr().out
    refs: dict[str, dict[str, bytes]] = {}
    for label, kw in {"OLD": {"n_examples": 12, "seed": 1, "difficulty": "easy", "seed_offset": 0},
                      "NEW12": {"n_examples": 12, "seed": 1}, f"NEW{rerun_n}": {"n_examples": rerun_n, "seed": 1}}.items():
        write_grpo_jsonl(tmp_path / f"ref_{label}", **kw)
        refs[label] = {n: (tmp_path / f"ref_{label}" / n).read_bytes() for n in mod._PAIR_FILES["grpo"]}
        for n in mod._PAIR_FILES["grpo"]:
            (tmp_path / f"ref_{label}" / n).unlink()
        (tmp_path / f"ref_{label}").rmdir()
    pair = tuple((tmp_path / n).read_bytes() for n in mod._PAIR_FILES["grpo"])  # never missing (read would raise)
    labels = {lab for lab, r in refs.items() if tuple(r[n] for n in mod._PAIR_FILES["grpo"]) == pair}
    assert labels, "mixed or unknown pair"  # a consistent pair of one generator, never train from one and valid from another
    unprovable = marker == "none" and kind == "tmp_written" and rerun_n == 20  # pristine legacy data, nothing to prove it
    if not unprovable:
        assert "OLD" not in labels  # the old pair was regenerated
        assert "POSTTRAIN_DATA=" in out and out.strip().splitlines()[-1].endswith(",synthetic")  # our pair is labeled synthetic
    assert not list(tmp_path.glob("*.regen-bak")) and not list(tmp_path.glob(".grpo_regen*"))


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.parametrize("user", ["both", "train_only"])
@pytest.mark.parametrize(("kind", "k"), _KILL_POINTS)
def test_regen_journal_kill_user_files_untouched(tmp_path: Path, capsys, kind: str, k: int, user: str) -> None:  # type: ignore[no-untyped-def]
    mod = _colab()
    _legacy(tmp_path, mod)
    _fork_and_kill(mod, tmp_path, kind, k)
    mine = mod._PAIR_FILES["grpo"] if user == "both" else mod._PAIR_FILES["grpo"][:1]
    data = {n: (json.dumps({"id": f"user-{n}", "prompt": "mine", "answer": "1"}) + "\n").encode() for n in mine}
    for n, b in data.items():
        (tmp_path / n).write_bytes(b)
    capsys.readouterr()
    mod._ensure_posttrain_data(tmp_path, 12, 1)  # no exception
    capsys.readouterr()
    mod._ensure_posttrain_data(tmp_path, 20, 2)
    second = capsys.readouterr().out
    assert {n: (tmp_path / n).read_bytes() for n in data} == data  # user files never touched
    assert not (tmp_path / mod._REGEN_JOURNAL).exists() and not list(tmp_path.glob("*.regen-bak"))  # nothing left over
    assert "WARNING" not in second  # and no warning repeating on later runs


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_regen_journal_user_made_backup_next_to_user_file_is_kept_and_journal_retired(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    mod = _colab()
    _legacy(tmp_path, mod)
    _fork_and_kill(mod, tmp_path, "replace", 3)  # both backups exist, journal in place
    mine = b'{"id": "user-own", "prompt": "mine", "answer": "1"}\n'
    (tmp_path / "grpo_train.jsonl").write_bytes(mine)
    _bak(tmp_path, "grpo_train.jsonl").write_bytes(b"user made backup\n")  # not equal to the journal's "old"
    capsys.readouterr()
    mod._recover_interrupted_regen(tmp_path, 12, 1)
    out = capsys.readouterr().out
    assert (tmp_path / "grpo_train.jsonl").read_bytes() == mine
    assert _bak(tmp_path, "grpo_train.jsonl").read_bytes() == b"user made backup\n"
    assert not (tmp_path / mod._REGEN_JOURNAL).exists()
    assert "NOTE" in out and str(_bak(tmp_path, "grpo_train.jsonl")) in out
