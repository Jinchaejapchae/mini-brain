"""Regression tests for the pretrain review findings: resume weight-decay, dropout sentinel, time-budget resume,
optimizer-free .best.pt, data-cache keying, tokenizer check on --load, CLI validation."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import pytest
import torch

from minibrain import data_prep, train_torch
from minibrain.bpe import ByteBPETokenizer
from minibrain.train_torch import run_training_torch

REPO_ROOT = Path(__file__).resolve().parents[1]
PRETRAIN_PY = REPO_ROOT / "colab" / "pretrain_colab.py"

_TEXT = ("한국어 트랜스포머 학습 과적합 테스트 문장입니다. dropout weight decay 확인.\n" * 40).strip()
_OTHER = ("completely different english text for another tokenizer abcdefg hijklmn.\n" * 40).strip()


def _tok_streams(text: str = _TEXT, vocab: int = 300):
    tok = ByteBPETokenizer.train(text, vocab_size=vocab, min_freq=2)
    ids = tok.encode(text, add_bos=True, add_eos=True)
    cut = int(len(ids) * 0.85)
    return tok, ids[:cut], ids[cut:]


def _run(**kw):
    base = dict(preset="micro", steps=3, batch_size=2, seed=7, device_str="cpu", amp="none", max_new_tokens=4)
    base.update(kw)
    base.setdefault("preloaded", _tok_streams())
    return run_training_torch(**base)


def _save_state(path: Path, res: dict, **extra) -> None:
    train_torch.save_torch_checkpoint(
        path, res["config"], res["tokenizer"], res["model"], optimizer=res["optimizer"],
        train_state={"step_idx": res["total_steps"], "tokens_seen": res["tokens_seen"],
                     "best_val_bpb": res["best_val_bpb"], "optim_name": res["optim_name"], **extra},
    )


# 1. weight decay on resume ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("optim", ["adamw", "muon", "adafactor"])
def test_resume_reapplies_requested_weight_decay(tmp_path: Path, optim: str) -> None:
    ck = tmp_path / "m.pt"
    first = _run(optim_name=optim, weight_decay=0.01, save_path=ck, save_every=3)
    assert {g["weight_decay"] for g in first["optimizer"].param_groups} >= {0.01, 0.0}
    second = _run(optim_name=optim, weight_decay=0.1, load_path=ck, resume=True, steps=5)
    assert second["steps_run"] == 2
    wds = [g["weight_decay"] for g in second["optimizer"].param_groups]
    assert 0.1 in wds and 0.01 not in wds
    for g in second["optimizer"].param_groups:  # no-decay groups stay at 0
        assert g["weight_decay"] in (0.1, 0.0)
    assert 0.0 in wds


# 2. dropout sentinel ---------------------------------------------------------------------------------------------
def test_dropout_sentinel_on_load_and_validation(tmp_path: Path) -> None:
    ck = tmp_path / "d.pt"
    _save_state(ck, _run(dropout=0.2))
    assert _run(load_path=ck)["config"].dropout == 0.2  # omitted: keep checkpoint's
    assert _run(load_path=ck, dropout=0.0)["config"].dropout == 0.0  # explicit 0.0 overrides
    assert _run(load_path=ck, dropout=0.3)["config"].dropout == 0.3
    assert _run()["config"].dropout == 0.0  # fresh default
    for bad in (-0.1, 1.0, 1.5):
        with pytest.raises(ValueError, match="dropout"):
            _run(dropout=bad)


def test_train_torch_cli_dropout_default_none_and_range() -> None:
    seen: dict = {}

    def spy(**kw):  # type: ignore[no-untyped-def]
        seen.update(kw)
        raise SystemExit(0)

    orig = train_torch.run_training_torch
    train_torch.run_training_torch = spy  # type: ignore[assignment]
    try:
        for argv in ([], ["--dropout", "0.0"]):
            with pytest.raises(SystemExit):
                train_torch.main(argv)
            assert seen["dropout"] == (None if not argv else 0.0)
        with pytest.raises(SystemExit) as e:
            train_torch.main(["--dropout", "1.0"])
        assert e.value.code == 2
    finally:
        train_torch.run_training_torch = orig  # type: ignore[assignment]


def _dry(tmp_path: Path, *extra: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(PRETRAIN_PY), "--dry-run", "--drive-dir", str(tmp_path / "d"), *extra],
        cwd=tempfile.gettempdir(), capture_output=True, text=True, check=False,
    )


def _plan(p: subprocess.CompletedProcess) -> dict:
    assert p.returncode == 0, p.stderr
    return json.loads(next(ln for ln in p.stdout.splitlines() if ln.startswith("PRETRAIN_PLAN_JSON=")).split("=", 1)[1])


def test_pretrain_colab_forwards_dropout_when_given(tmp_path: Path) -> None:
    assert "--dropout" not in _plan(_dry(tmp_path))["train_cmd"]
    cmd = _plan(_dry(tmp_path, "--dropout", "0.0"))["train_cmd"]
    assert cmd[cmd.index("--dropout") + 1] == "0.0"
    cmd = _plan(_dry(tmp_path, "--dropout", "0.15"))["train_cmd"]
    assert cmd[cmd.index("--dropout") + 1] == "0.15"
    for bad in ("1.0", "-0.5"):
        p = _dry(tmp_path, "--dropout", bad)
        assert p.returncode == 2 and "dropout" in p.stderr


# 3. time budget + resume -----------------------------------------------------------------------------------------
class _Clock:
    """Fake clock moved only by patched step / eval / save calls so schedule elapsed is exactly predictable."""

    def __init__(self, monkeypatch, step: float = 1.0, eval_cost: float = 100.0, save_cost: float = 50.0, first_step: float | None = None):  # type: ignore[no-untyped-def]
        self.t = 1000.0
        self.first = first_step
        orig_sample, orig_eval, orig_save = train_torch._sample_batch, train_torch.evaluate_torch, train_torch.save_torch_checkpoint

        def sample(*a, **k):  # type: ignore[no-untyped-def]
            self.t += self.first if self.first is not None else step
            self.first = None
            return orig_sample(*a, **k)

        def ev(*a, **k):  # type: ignore[no-untyped-def]
            self.t += eval_cost
            return orig_eval(*a, **k)

        def save(*a, **k):  # type: ignore[no-untyped-def]
            self.t += save_cost
            return orig_save(*a, **k)

        monkeypatch.setattr(train_torch, "_clock", lambda: self.t)
        monkeypatch.setattr(train_torch, "_sample_batch", sample)
        monkeypatch.setattr(train_torch, "evaluate_torch", ev)
        monkeypatch.setattr(train_torch, "save_torch_checkpoint", save)


def test_time_budget_excludes_eval_and_save_and_resumes(tmp_path: Path, monkeypatch, capsys) -> None:  # type: ignore[no-untyped-def]
    _Clock(monkeypatch)
    ck = tmp_path / "t.pt"
    r1 = _run(steps=1000, time_budget=5.0, eval_every=2, save_every=2, save_path=ck)
    # 1s per step, 100s evals and 50s saves excluded -> exactly 5 steps fit the 5s budget
    assert r1["steps_run"] == 5 and r1["train_elapsed_sec"] == 5.0
    st = torch.load(ck, weights_only=True)["train_state"]
    assert st["step_idx"] == 4 and st["elapsed_train_sec"] == 4.0 and st["time_budget"] == 5.0

    # resume from step 4 (4s used): only one more second of budget remains
    r2 = _run(steps=1000, time_budget=5.0, load_path=ck, resume=True)
    assert r2["steps_run"] == 1 and r2["total_steps"] == 5 and r2["train_elapsed_sec"] == 5.0
    assert not r2["resume_budget_exhausted"]


def test_resume_budget_exhausted_skips_training_but_still_evals(tmp_path: Path, monkeypatch, capsys) -> None:  # type: ignore[no-untyped-def]
    _Clock(monkeypatch)
    ck = tmp_path / "t.pt"
    _run(steps=1000, time_budget=5.0, save_every=5, save_path=ck)
    assert torch.load(ck, weights_only=True)["train_state"]["elapsed_train_sec"] == 5.0
    capsys.readouterr()
    r = _run(steps=1000, time_budget=5.0, load_path=ck, resume=True)
    assert r["resume_budget_exhausted"] and r["steps_run"] == 0 and r["total_steps"] == 5
    assert "RESUME_BUDGET_EXHAUSTED=1" in capsys.readouterr().out
    assert r["final_val_bpb"] > 0  # final eval still ran
    # a bigger budget continues the run instead
    r3 = _run(steps=1000, time_budget=7.0, load_path=ck, resume=True)
    assert not r3["resume_budget_exhausted"] and r3["steps_run"] == 2


def test_compile_warmup_excluded_from_budget(monkeypatch, capsys) -> None:  # type: ignore[no-untyped-def]
    _Clock(monkeypatch, first_step=30.0)
    monkeypatch.setattr(train_torch, "_wrap_compile", lambda m, d, c: (m, True))
    r = _run(steps=1000, time_budget=5.0, use_compile=True)
    assert r["compile_warmup_sec"] == 30.0
    assert "COMPILE_WARMUP_SEC=30.00" in capsys.readouterr().out
    assert r["steps_run"] == 6  # the 30s first step is free; steps 2..6 spend the 5s budget


# 4. .best.pt without optimizer -----------------------------------------------------------------------------------
def test_best_checkpoint_has_no_optimizer_and_all_loaders_work(tmp_path: Path) -> None:
    ck = tmp_path / "b.pt"
    res = _run(steps=4, eval_every=1, save_path=ck, save_every=4, lr=3e-3)
    best = tmp_path / "b.best.pt"
    assert best.is_file()
    payload = torch.load(best, weights_only=True)
    assert set(payload) == {"config", "tokenizer", "weights", "train_state"}
    assert {"step_idx", "best_val_bpb", "elapsed_train_sec"} <= set(payload["train_state"])
    assert "optimizer" in torch.load(ck, weights_only=True)  # periodic checkpoint keeps it

    # train_torch --load without --resume
    again = _run(load_path=best, steps=2)
    assert again["steps_run"] == 2
    # resume from best: clear error
    with pytest.raises(ValueError, match="optimizer state"):
        _run(load_path=best, resume=True)

    from minibrain.grpo_torch import run_grpo_torch
    from minibrain.sft_torch import run_sft_torch

    sft = run_sft_torch(load_path=best, steps=1, batch_size=2, n_examples=8, device_str="cpu", amp="none",
                        save_path=tmp_path / "sft.pt")
    assert sft is not None
    run_grpo_torch(load_path=best, steps=1, group_size=2, n_examples=4, max_new_tokens=4, device_str="cpu",
                   save_path=tmp_path / "grpo.pt")
    assert res["config"].block_size > 0


# 5. data cache keying --------------------------------------------------------------------------------------------
def _pc():
    sys.path.insert(0, str(REPO_ROOT / "colab"))
    try:
        import importlib

        return importlib.import_module("pretrain_colab")
    finally:
        sys.path.pop(0)


def _fake_cache(d: Path, **meta) -> None:
    d.mkdir(parents=True, exist_ok=True)
    for n in ("train.bin", "val.bin", "bpe.json"):
        (d / n).write_bytes(b"old")
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


_HF_META = dict(dataset="hf", vocab_size=8192, vocab_size_requested=8192, bpe_sample_bytes=8388608, seed=42,
                hf_dataset="wikimedia/wikipedia", hf_config="20231101.ko", hf_max_docs=50000,
                hf_split="train", hf_text_field="text")
_ARGS = ["--dataset", "hf", "--hf-dataset", "wikimedia/wikipedia", "--hf-config", "20231101.ko",
         "--hf-max-docs", "50000", "--vocab-size", "8192", "--bpe-sample-bytes", "8388608"]


def _args(pc, *extra):  # type: ignore[no-untyped-def]
    d = dict(dataset="hf", hf_dataset="wikimedia/wikipedia", hf_config="20231101.ko", hf_max_docs=50000,
             hf_split="train", hf_text_field="text", wiki_articles=600, corpus=None, bpe_sample_bytes=8388608, seed=42)
    it = iter(extra)
    for k in it:
        d[k] = next(it)
    return types.SimpleNamespace(**d)


@pytest.mark.parametrize(
    "override,needle",
    [
        ({"hf_max_docs": 20000}, "hf_max_docs"),
        ({"hf_config": "20231101.en"}, "hf_config"),
        ({"hf_dataset": "other/ds"}, "hf_dataset"),
        ({"bpe_sample_bytes": 2097152}, "bpe_sample_bytes"),
        ({"seed": 1}, "seed"),
    ],
)
def test_cache_rebuild_reason_detects_mismatch(tmp_path: Path, override: dict, needle: str) -> None:
    pc = _pc()
    _fake_cache(tmp_path / "c", **{**_HF_META, **override})
    reason = pc.cache_rebuild_reason(tmp_path / "c", pc.data_request(_args(pc), 8192))
    assert reason is not None and needle in reason
    _fake_cache(tmp_path / "ok", **_HF_META)
    assert pc.cache_rebuild_reason(tmp_path / "ok", pc.data_request(_args(pc), 8192)) is None
    assert "vocab" in pc.cache_rebuild_reason(tmp_path / "ok", pc.data_request(_args(pc), 4096))
    assert pc.cache_rebuild_reason(tmp_path / "nothing", pc.data_request(_args(pc), 8192)) == "no_cache"


def test_cache_without_hf_fields_is_rebuilt(tmp_path: Path) -> None:
    pc = _pc()
    legacy = {k: v for k, v in _HF_META.items() if not k.startswith("hf_") and k != "vocab_size_requested"}
    _fake_cache(tmp_path / "c", **legacy)
    assert "hf_dataset" in pc.cache_rebuild_reason(tmp_path / "c", pc.data_request(_args(pc), 8192))
    # a legacy non-hf cache (no hf fields) is still reused
    _fake_cache(tmp_path / "w", dataset="wiki-ko", vocab_size=2048, bpe_sample_bytes=2097152, seed=42)
    a = _args(pc, "dataset", "wiki-ko", "bpe_sample_bytes", 2097152)
    assert pc.cache_rebuild_reason(tmp_path / "w", pc.data_request(a, 2048)) is None


def test_main_rebuilds_mismatched_cache_in_same_dir(tmp_path: Path, monkeypatch, capsys) -> None:  # type: ignore[no-untyped-def]
    pc = _pc()
    data_dir = tmp_path / "d" / "data" / "hf_v8192"
    _fake_cache(data_dir, **{**_HF_META, "hf_max_docs": 20000})
    (data_dir / "unrelated.txt").write_text("keep")
    sibling = tmp_path / "d" / "data" / "hf_v4096"
    _fake_cache(sibling, **_HF_META)
    calls: list[list[str]] = []

    def fake_run(cmd, **kw):  # type: ignore[no-untyped-def]
        calls.append(list(cmd))
        if "minibrain.data_prep" in cmd:  # a rebuild must start from an empty cache dir
            assert not (data_dir / "train.bin").exists() and not (data_dir / "meta.json").exists()
            _fake_cache(data_dir, **_HF_META)
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(pc.subprocess, "run", fake_run)
    argv = [*_ARGS, "--drive-dir", str(tmp_path / "d")]
    assert pc.main(argv) == 0
    out = capsys.readouterr().out
    assert "CACHE_REBUILD reason=hf_max_docs" in out
    assert sum("minibrain.data_prep" in c for c in calls) == 1 and len(calls) == 2
    assert (data_dir / "unrelated.txt").read_text() == "keep"
    assert (sibling / "train.bin").read_bytes() == b"old"  # other caches untouched

    calls.clear()
    assert pc.main(argv) == 0  # now matching: reused, no prep
    assert "CACHE_REBUILD" not in capsys.readouterr().out and len(calls) == 1


def test_data_prep_meta_records_cache_key(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    rows = [{"text": f"한국어 위키 문서 번호 {i} 본문입니다. 충분히 긴 문장을 만듭니다." * 2} for i in range(12)]
    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=lambda *a, **k: iter(rows)))
    info = data_prep.prepare_dataset(tmp_path / "o", dataset="hf", hf_dataset="x/y", hf_config="cfg", hf_max_docs=12,
                                     vocab_size=300, bpe_sample_bytes=4096, seed=5)
    meta = json.loads((tmp_path / "o" / "meta.json").read_text(encoding="utf-8"))
    assert (meta["hf_dataset"], meta["hf_config"], meta["hf_max_docs"]) == ("x/y", "cfg", 12)
    assert (meta["bpe_sample_bytes"], meta["seed"], meta["dataset"], meta["vocab_size_requested"]) == (4096, 5, "hf", 300)
    assert meta["vocab_size"] == info["vocab_size"]
    pc = _pc()
    a = _args(pc, "hf_dataset", "x/y", "hf_config", "cfg", "hf_max_docs", 12, "bpe_sample_bytes", 4096, "seed", 5)
    assert pc.cache_rebuild_reason(tmp_path / "o", pc.data_request(a, 300)) is None


# 6. tokenizer check on --load ------------------------------------------------------------------------------------
def _write_data_dir(d: Path, tok: ByteBPETokenizer, ids: list[int], val: list[int]) -> None:
    d.mkdir(parents=True, exist_ok=True)
    tok.save(d / "bpe.json")
    data_prep._write_u32(d / "train.bin", ids)
    data_prep._write_u32(d / "val.bin", val)
    (d / "meta.json").write_text("{}", encoding="utf-8")


def test_load_with_mismatched_tokenizer_data_dir_errors(tmp_path: Path) -> None:
    tok, tr, va = _tok_streams()
    ck = tmp_path / "m.pt"
    _save_state(ck, _run())
    _write_data_dir(tmp_path / "same", tok, tr, va)
    otok, otr, ova = _tok_streams(_OTHER, vocab=300)
    _write_data_dir(tmp_path / "other", otok, otr, ova)

    ok = _run(load_path=ck, data_dir=tmp_path / "same", preloaded=None, steps=1)
    assert ok["steps_run"] == 1
    with pytest.raises(ValueError, match="Tokenizer mismatch"):
        _run(load_path=ck, data_dir=tmp_path / "other", preloaded=None, steps=1)
    with pytest.raises(ValueError, match="Tokenizer mismatch"):
        _run(load_path=ck, preloaded=(otok, otr, ova), steps=1)
