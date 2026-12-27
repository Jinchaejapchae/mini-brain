"""Tests for the pretrain speed work: batched eval, numpy token streams, background Drive checkpoint copy,
--compile-mode plumbing, T4 tier defaults, fused AdamW gating and the TIME_BREAKDOWN_SEC report."""

from __future__ import annotations

import collections
import importlib.util
import json
import math
import os
import random
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from minibrain import optim_torch, train_torch
from minibrain.bpe import ByteBPETokenizer
from minibrain.config import build_config
from minibrain.data_prep import _write_u32, load_cached_dataset, read_u32_array
from minibrain.model_torch import ModernGPT
from minibrain.train_torch import (
    AsyncCheckpointWriter,
    _sample_batch,
    as_token_array,
    evaluate_torch,
    run_training_torch,
    val_target_bytes,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PRETRAIN_PY = REPO_ROOT / "colab" / "pretrain_colab.py"

_TEXT = ("한국어 트랜스포머 학습 과적합 테스트 문장입니다. dropout weight decay 확인.\n" * 60).strip()


def _tok_streams(vocab: int = 300) -> tuple[ByteBPETokenizer, list[int], list[int]]:
    tok = ByteBPETokenizer.train(_TEXT, vocab_size=vocab, min_freq=2)
    ids = tok.encode(_TEXT, add_bos=True, add_eos=True)
    cut = int(len(ids) * 0.6)
    return tok, ids[:cut], ids[cut:]


def _load_pretrain_colab():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location("pretrain_colab_under_test", PRETRAIN_PY)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---- copies of the pre-change implementations (origin/main 013a0ed) -------------------------------------------------
@torch.no_grad()
def _old_evaluate_torch(model, val_stream, tok, device, amp_dtype=None, max_val_tokens=0):  # type: ignore[no-untyped-def]
    was_training = model.training
    model.eval()
    block_size = model.cfg.block_size
    total_nats = 0.0
    total_tokens = 0
    total_bytes = 0
    val_limit = len(val_stream) - 1
    if max_val_tokens > 0:
        val_limit = min(val_limit, max_val_tokens)
    for start in range(0, val_limit, block_size):
        end = min(start + block_size, val_limit)
        if end <= start:
            continue
        x = torch.tensor(val_stream[start:end], dtype=torch.long, device=device).unsqueeze(0)
        y = torch.tensor(val_stream[start + 1 : end + 1], dtype=torch.long, device=device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits, _ = model(x)
        loss_sum = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y, reduction="sum")
        total_nats += float(loss_sum.item())
        total_tokens += y.numel()
        total_bytes += tok.total_byte_len(val_stream[start + 1 : end + 1])
    if was_training:
        model.train()
    mean_loss = total_nats / max(1, total_tokens)
    val_bpb = total_nats / (math.log(2.0) * max(1, total_bytes))
    return mean_loss, val_bpb


def _old_sample_batch(stream, batch_size, block_size, rng, device):  # type: ignore[no-untyped-def]
    max_start = len(stream) - block_size - 1
    if max_start <= 0:
        eff_len = len(stream) - 1
        x_row = stream[:eff_len]
        y_row = stream[1 : eff_len + 1]
        x = torch.tensor([x_row] * batch_size, dtype=torch.long, device=device)
        y = torch.tensor([y_row] * batch_size, dtype=torch.long, device=device)
        return x, y
    starts = [rng.randint(0, max_start) for _ in range(batch_size)]
    x = torch.tensor([stream[s : s + block_size] for s in starts], dtype=torch.long, device=device)
    y = torch.tensor([stream[s + 1 : s + 1 + block_size] for s in starts], dtype=torch.long, device=device)
    return x, y


# ---- 1. batched eval ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("eval_batch_size", [1, 3, 32])
@pytest.mark.parametrize("max_val_tokens", [0, 777, 128 * 4, 128 * 4 + 1])
def test_batched_eval_matches_old_eval(eval_batch_size: int, max_val_tokens: int) -> None:
    tok, _, val = _tok_streams()
    torch.manual_seed(0)
    cfg = build_config(preset="micro", vocab_size=tok.vocab_size)
    model = ModernGPT(cfg)
    dev = torch.device("cpu")
    assert len(val) > 128 * 5  # several full windows plus a partial tail
    old = _old_evaluate_torch(model, val, tok, dev, max_val_tokens=max_val_tokens)
    arr = as_token_array(val, tok.vocab_size)
    vb = val_target_bytes(tok, arr, max_val_tokens)
    for stream, kw in ((val, {}), (arr, {"val_bytes": vb})):
        new = evaluate_torch(model, stream, tok, dev, max_val_tokens=max_val_tokens, eval_batch_size=eval_batch_size, **kw)
        assert abs(new[0] - old[0]) < 1e-5 and abs(new[1] - old[1]) < 1e-5
    assert vb == tok.total_byte_len(val[1 : min(len(val) - 1, max_val_tokens or 10**9) + 1])


def test_eval_restores_train_mode_and_handles_tiny_stream() -> None:
    tok, _, val = _tok_streams()
    model = ModernGPT(build_config(preset="micro", vocab_size=tok.vocab_size))
    model.train()
    evaluate_torch(model, val[:50], tok, torch.device("cpu"))
    assert model.training
    assert evaluate_torch(model, [1], tok, torch.device("cpu")) == (0.0, 0.0)


# ---- 2. numpy token streams / get_batch ----------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [0, 1, 7, 1234])
@pytest.mark.parametrize("batch_size,block", [(4, 16), (64, 32)])
def test_sample_batch_identical_to_old(seed: int, batch_size: int, block: int) -> None:
    _, train, _ = _tok_streams()
    arr = as_token_array(train, 300)
    assert arr.dtype == np.uint16
    dev = torch.device("cpu")
    r_old, r_new, r_list = random.Random(seed), random.Random(seed), random.Random(seed)
    for _ in range(5):  # successive calls keep the RNG streams in lock-step
        xo, yo = _old_sample_batch(train, batch_size, block, r_old, dev)
        xn, yn = _sample_batch(arr, batch_size, block, r_new, dev)
        xl, yl = _sample_batch(train, batch_size, block, r_list, dev)
        for a, b in ((xo, xn), (yo, yn), (xo, xl), (yo, yl)):
            assert a.dtype == b.dtype == torch.long and torch.equal(a, b)
    assert r_old.getstate() == r_new.getstate()


def test_sample_batch_does_not_hand_uint16_to_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = []
    real = torch.from_numpy
    monkeypatch.setattr(torch, "from_numpy", lambda a: seen.append(a.dtype) or real(a))
    _sample_batch(np.arange(500, dtype=np.uint16), 3, 16, random.Random(0), torch.device("cpu"))
    assert seen and all(d == np.int64 for d in seen)  # torch<2.3 cannot take uint16/uint32 arrays


def test_sample_batch_tiny_stream_branch_identical() -> None:
    dev = torch.device("cpu")
    for stream in ([5, 6, 7, 8, 9], [3], []):
        xo, yo = _old_sample_batch(stream, 3, 16, random.Random(0), dev)
        xn, yn = _sample_batch(np.asarray(stream, dtype=np.uint16), 3, 16, random.Random(0), dev)
        assert xo.shape == xn.shape and yo.shape == yn.shape and torch.equal(xo, xn) and torch.equal(yo, yn)


def test_numpy_stream_loading_converts_in_blocks(tmp_path: Path, monkeypatch) -> None:
    import minibrain.data_prep as dp

    monkeypatch.setattr(dp, "_U32_READ_BLOCK", 4)
    p = tmp_path / "t.bin"
    ids = list(range(11))
    _write_u32(p, ids)
    a = read_u32_array(p)
    assert a.dtype == np.uint16 and a.tolist() == ids
    late_big = [1, 2, 3, 4, 5, 6, 7, 70000, 9]  # the id that needs u32 sits in the second block
    _write_u32(p, late_big)
    b = read_u32_array(p)
    assert b.dtype == np.uint32 and b.tolist() == late_big


def test_numpy_stream_loading_round_trip(tmp_path: Path) -> None:
    ids = [0, 1, 65535, 7, 300, 4242] * 50
    p = tmp_path / "t.bin"
    _write_u32(p, ids)
    a16 = read_u32_array(p, vocab_size=8192)
    assert a16.dtype == np.uint16 and a16.tolist() == ids
    big = [0, 70000, 5]
    _write_u32(p, big)
    a32 = read_u32_array(p, vocab_size=100000)
    assert a32.dtype == np.uint32 and a32.tolist() == big
    _write_u32(p, [])
    assert read_u32_array(p).size == 0

    from minibrain.data_prep import prepare_dataset

    d = tmp_path / "cache"
    prepare_dataset(out_dir=d, dataset="starter", vocab_size=512, seed=42)
    _, tr_l, va_l, _ = load_cached_dataset(d)
    _, tr_n, va_n, _ = load_cached_dataset(d, as_numpy=True)
    assert isinstance(tr_l, list) and isinstance(tr_n, np.ndarray)
    assert tr_n.tolist() == tr_l and va_n.tolist() == va_l
    assert tr_n.nbytes * 4 <= len(tr_l) * 8 + 8  # 2 B/token vs the list's 8 B pointer (plus int objects)


# ---- 3 / 4. tiers and compile-mode plumbing ------------------------------------------------------------------------
def test_t4_tier_defaults_and_other_tiers_unchanged() -> None:
    mod = _load_pretrain_colab()
    t4 = mod.recommend_scale_config(15.0)
    assert (t4["tier"], t4["batch_size"], t4["grad_accum"]) == ("T4_16GB", 64, 1)
    assert t4["batch_size"] * t4["grad_accum"] == 16 * 4  # same effective batch as before
    nano = mod.recommend_scale_config(15.0, requested_preset="nano")
    assert (nano["batch_size"], nano["grad_accum"]) == (64, 1)
    for kw in ({"requested_preset": "base"}, {"attn": "sda"}, {"attn": "hybrid"}, {"mlp": "moe"}):
        r = mod.recommend_scale_config(15.0, **kw)
        assert (r["batch_size"], r["grad_accum"]) == (16, 4), kw  # heavier activations: keep the old split
    assert mod.recommend_scale_config(15.0, mlp="relu")["batch_size"] == 64
    l4 = mod.recommend_scale_config(24.0)
    a100 = mod.recommend_scale_config(40.0)
    cpu = mod.recommend_scale_config(0.0)
    assert (l4["batch_size"], l4["grad_accum"]) == (32, 2)
    assert (a100["batch_size"], a100["grad_accum"]) == (32, 4)
    assert (cpu["batch_size"], cpu["grad_accum"]) == (8, 2)


def _t4_plan(capsys: pytest.CaptureFixture[str], *extra: str) -> dict:
    mod = _load_pretrain_colab()
    mod.detect_gpu_profile = lambda: {"has_cuda": True, "gpu_name": "Tesla T4", "vram_gb": 14.74, "bf16_supported": False}
    assert mod.main(["--dry-run", "--dataset", "starter", *extra]) == 0
    out = capsys.readouterr().out
    return json.loads(next(ln for ln in out.splitlines() if ln.startswith("PRETRAIN_PLAN_JSON=")).split("=", 1)[1])


def _bs_accum(plan: dict) -> tuple[str, str]:
    cmd = plan["train_cmd"]
    return cmd[cmd.index("--batch-size") + 1], cmd[cmd.index("--grad-accum") + 1]


@pytest.mark.parametrize(
    "extra,expected",
    [
        ((), ("64", "1")),
        (("--attn", "gqa"), ("64", "1")),
        (("--attn", "hybrid"), ("16", "4")),
        (("--attn", "sda"), ("16", "4")),
        (("--mlp", "moe"), ("16", "4")),
        (("--preset", "base"), ("16", "4")),
        (("--batch-size", "8", "--grad-accum", "8"), ("8", "8")),  # explicit flags still win
    ],
)
def test_t4_dry_run_plan_batch_split(capsys: pytest.CaptureFixture[str], extra: tuple[str, ...], expected: tuple[str, str]) -> None:
    plan = _t4_plan(capsys, *extra)
    assert plan["recommended"]["tier"] == "T4_16GB"
    assert _bs_accum(plan) == expected


def _dry_plan(*extra: str) -> dict:
    p = subprocess.run(
        [sys.executable, str(PRETRAIN_PY), "--dry-run", "--dataset", "starter", *extra],
        capture_output=True, text=True, timeout=120, check=False,
    )
    assert p.returncode == 0, p.stderr
    line = next(ln for ln in p.stdout.splitlines() if ln.startswith("PRETRAIN_PLAN_JSON="))
    return json.loads(line.split("=", 1)[1])


def test_compile_mode_plumbed_through_dry_run_plan() -> None:
    default = _dry_plan("--compile")["train_cmd"]
    assert "--compile" in default and "--compile-mode" not in default  # default mode: nothing extra forwarded
    plan = _dry_plan("--compile", "--compile-mode", "reduce-overhead")["train_cmd"]
    assert plan[plan.index("--compile-mode") + 1] == "reduce-overhead"
    bad = subprocess.run(
        [sys.executable, str(PRETRAIN_PY), "--dry-run", "--compile-mode", "nope"], capture_output=True, text=True, check=False
    )
    assert bad.returncode == 2


def test_compile_mode_without_compile_warns(capsys: pytest.CaptureFixture[str]) -> None:
    plan = _t4_plan(capsys, "--compile-mode", "reduce-overhead")
    assert "--compile" not in plan["train_cmd"]
    # _t4_plan consumed stdout; rerun to look at the warning text itself
    mod = _load_pretrain_colab()
    mod.detect_gpu_profile = lambda: {"has_cuda": True, "gpu_name": "T4", "vram_gb": 14.74, "bf16_supported": False}
    mod.main(["--dry-run", "--dataset", "starter", "--compile-mode", "max-autotune"])
    assert "WARNING: --compile-mode max-autotune is ignored" in capsys.readouterr().out


def test_wrap_compile_passes_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict = {}
    monkeypatch.setattr(torch, "compile", lambda m, **kw: seen.update(kw) or m)
    model = torch.nn.Linear(1, 1)
    train_torch._wrap_compile(model, torch.device("cuda"), True)  # type: ignore[arg-type]
    assert seen == {"mode": "default"}
    train_torch._wrap_compile(model, torch.device("cuda"), True, mode="reduce-overhead")  # type: ignore[arg-type]
    assert seen == {"mode": "reduce-overhead"}
    seen.clear()
    train_torch._wrap_compile(model, torch.device("cpu"), True)  # type: ignore[arg-type]
    assert seen == {}  # CPU: compile skipped


def test_train_cli_exposes_new_flags() -> None:
    p = subprocess.run(
        [sys.executable, "-m", "minibrain.train_torch", "--help"], capture_output=True, text=True, check=False,
        env=dict(os.environ, PYTHONPATH=str(REPO_ROOT / "src")),
    )
    assert "--compile-mode" in p.stdout and "--eval-batch-size" in p.stdout and "reduce-overhead" in p.stdout


# ---- 5. background Drive copy ---------------------------------------------------------------------------------------
def _writer_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    drive = tmp_path / "content" / "drive"
    stage = tmp_path / "stage"
    drive.mkdir(parents=True)
    monkeypatch.setattr(train_torch, "DRIVE_PREFIX", str(drive) + os.sep)
    monkeypatch.setenv("MINIBRAIN_STAGE_DIR", str(stage))
    return drive, stage


def _model_bits():  # type: ignore[no-untyped-def]
    tok, _, _ = _tok_streams()
    cfg = build_config(preset="micro", vocab_size=tok.vocab_size)
    return cfg, tok, ModernGPT(cfg)


def test_drive_checkpoint_copy_is_background_atomic_and_clean(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    drive, stage = _writer_env(tmp_path, monkeypatch)
    cfg, tok, model = _model_bits()
    dest = drive / "MyDrive" / "ck" / "m.pt"
    old_payload = b"OLD-COMPLETE-CHECKPOINT"
    dest.parent.mkdir(parents=True)
    dest.write_bytes(old_payload)

    started, release = threading.Event(), threading.Event()
    real_copy = train_torch.shutil.copyfile

    def slow_copy(src, dst):  # type: ignore[no-untyped-def]
        data = Path(src).read_bytes()
        Path(dst).write_bytes(data[: len(data) // 2])  # half-written temp name on the destination side
        started.set()
        assert release.wait(10)
        return real_copy(src, dst)

    monkeypatch.setattr(train_torch.shutil, "copyfile", slow_copy)
    w = AsyncCheckpointWriter()
    out = w.save(dest, cfg, tok, model, optimizer=None, train_state={"step_idx": 3})
    assert out == dest
    assert started.wait(10)
    # mid-copy: save() already returned, destination still holds the previous complete file, temp is separate
    assert dest.read_bytes() == old_payload
    assert (dest.parent / "m.pt.tmp").exists()
    release.set()
    w.wait()
    ck = torch.load(dest, weights_only=True)
    assert ck["train_state"]["step_idx"] == 3 and set(ck["weights"]) == set(model.state_dict())
    assert not (dest.parent / "m.pt.tmp").exists()
    assert list(stage.glob("*")) == []  # staged local file removed
    assert sorted(p.name for p in dest.parent.iterdir()) == ["m.pt"]


def test_drive_copy_fifo_does_not_block_and_errors_surface(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    drive, stage = _writer_env(tmp_path, monkeypatch)
    cfg, tok, model = _model_bits()
    w = AsyncCheckpointWriter()
    gate = threading.Event()
    real_copy = train_torch.shutil.copyfile
    active = []
    peak = []

    def gated(src, dst):  # type: ignore[no-untyped-def]
        active.append(1)
        peak.append(len(active))
        assert gate.wait(10)
        real_copy(src, dst)
        active.pop()

    monkeypatch.setattr(train_torch.shutil, "copyfile", gated)
    for step in (1, 2, 3):  # same-destination saves queue up: save() returns while the first copy is still blocked
        w.save(drive / "a.pt", cfg, tok, model, train_state={"step_idx": step})
    w.save(drive / "a.best.pt", cfg, tok, model)
    gate.set()
    w.wait()
    assert max(peak) == 1  # one file at a time
    assert torch.load(drive / "a.pt", weights_only=True)["train_state"]["step_idx"] == 3  # FIFO: last write wins
    assert (drive / "a.best.pt").is_file() and list(stage.glob("*")) == []

    def boom(src, dst):  # type: ignore[no-untyped-def]
        raise OSError("drive quota")

    monkeypatch.setattr(train_torch.shutil, "copyfile", boom)
    w.save(drive / "b.pt", cfg, tok, model)
    with pytest.raises(RuntimeError, match="drive quota"):
        w.wait()
    err = capsys.readouterr().err  # logged immediately from the thread, naming destination and the kept staged file
    assert str(drive / "b.pt") in err and ".stage" in err and "drive quota" in err
    assert not (drive / "b.pt").exists() and not (drive / "b.pt.tmp").exists()
    assert len(list(stage.glob("b.pt.*.stage"))) == 1  # the staged local copy is kept
    with pytest.raises(RuntimeError, match="drive quota"):
        w.wait()  # still the newest copy of b.pt and still failed: keeps being reported


def test_training_failure_still_drains_drive_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    drive, _ = _writer_env(tmp_path, monkeypatch)
    ck = drive / "t.pt"
    calls = {"n": 0}
    orig = train_torch._sample_batch

    def dying(*a, **k):  # type: ignore[no-untyped-def]
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyboardInterrupt  # e.g. Ctrl-C after the step-2 save
        return orig(*a, **k)

    monkeypatch.setattr(train_torch, "_sample_batch", dying)
    with pytest.raises(KeyboardInterrupt):  # the original exception is not masked
        run_training_torch(
            preset="micro", steps=6, batch_size=2, seed=3, device_str="cpu", amp="none", max_new_tokens=2,
            preloaded=_tok_streams(), save_path=ck, save_every=2,
        )
    assert torch.load(ck, weights_only=True)["train_state"]["step_idx"] == 2  # in-flight copy completed


def test_non_drive_path_saves_synchronously(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _writer_env(tmp_path, monkeypatch)
    cfg, tok, model = _model_bits()
    w = AsyncCheckpointWriter()
    out = w.save(tmp_path / "plain.pt", cfg, tok, model)
    assert out.is_file() and w._worker is None
    assert not list(tmp_path.glob("*.tmp"))


def test_training_with_drive_path_final_checkpoints_complete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    drive, _ = _writer_env(tmp_path, monkeypatch)
    ck = drive / "run" / "t.pt"
    r = run_training_torch(
        preset="micro", steps=4, batch_size=2, seed=3, device_str="cpu", amp="none", max_new_tokens=2,
        preloaded=_tok_streams(), save_path=ck, save_every=2, eval_every=2, max_val_tokens=300,
    )
    assert r["steps_run"] == 4
    best = ck.with_name("t.best.pt")
    assert torch.load(ck, weights_only=True)["train_state"]["step_idx"] == 4  # periodic save at step 4 finished
    assert "optimizer" not in torch.load(best, weights_only=True)  # .best.pt stays weights-only
    assert sorted(p.name for p in ck.parent.iterdir()) == ["t.best.pt", "t.pt"]


# ---- 6. fused AdamW -------------------------------------------------------------------------------------------------
def test_fused_adamw_only_when_all_params_on_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    model = ModernGPT(build_config(preset="micro", vocab_size=300))
    assert not optim_torch.can_use_fused_adamw(model.parameters())  # CPU
    opt = optim_torch.build_optimizer(model, "adamw")
    assert opt.defaults.get("fused") in (None, False)

    captured: dict = {}

    class Rec(torch.optim.AdamW):
        def __init__(self, params, **kw):  # type: ignore[no-untyped-def]
            captured.update(kw)
            kw.pop("fused", None)
            super().__init__(params, **kw)

    monkeypatch.setattr(optim_torch, "can_use_fused_adamw", lambda ps: True)
    monkeypatch.setattr(torch.optim, "AdamW", Rec)
    optim_torch.build_optimizer(model, "adamw")
    assert captured.get("fused") is True
    captured.clear()
    monkeypatch.setattr(optim_torch, "can_use_fused_adamw", lambda ps: False)
    optim_torch.build_optimizer(model, "adamw")
    assert "fused" not in captured


# ---- 7. timing breakdown + end-to-end -------------------------------------------------------------------------------
def test_end_to_end_cpu_prints_time_breakdown(capsys: pytest.CaptureFixture[str]) -> None:
    r = run_training_torch(
        preset="micro", steps=6, batch_size=4, grad_accum=2, seed=5, device_str="cpu", amp="none", max_new_tokens=2,
        preloaded=_tok_streams(), eval_every=3, max_val_tokens=400, eval_batch_size=4, optim_name="muon", verbose=True,
    )
    out = capsys.readouterr().out
    m = re.search(
        r"^TIME_BREAKDOWN_SEC=data:([\d.]+) step:([\d.]+) eval:([\d.]+) save:([\d.]+) compile_warmup:([\d.]+) other:([\d.]+)$",
        out, re.MULTILINE,
    )
    assert m, out
    assert re.search(r"^EVAL_SEC_PER_CALL=[\d.]+$", out, re.MULTILINE)
    tb = r["time_breakdown_sec"]
    assert set(tb) == {"data", "step", "eval", "save", "compile_warmup", "other"}
    assert all(v >= 0.0 for v in tb.values()) and tb["step"] > 0 and tb["eval"] > 0
    assert r["eval_calls"] == 1 + 2 + 1 and r["eval_sec_per_call"] > 0  # init + steps 3,6 + final
    assert [round(float(g), 2) for g in m.groups()] == [round(tb[k], 2) for k in ("data", "step", "eval", "save", "compile_warmup", "other")]


def test_batch_split_does_not_change_training_and_resume_across_split(tmp_path: Path) -> None:
    """16x4 -> 64x1 style change: same sequences per step (same RNG draws), so losses match; resume works across it."""
    kw: dict = {"preset": "micro", "steps": 4, "seed": 11, "device_str": "cpu", "amp": "none", "max_new_tokens": 2, "preloaded": _tok_streams()}
    a = run_training_torch(batch_size=2, grad_accum=4, **kw)  # type: ignore[arg-type]
    b = run_training_torch(batch_size=8, grad_accum=1, **kw)  # type: ignore[arg-type]
    for (s1, l1), (s2, l2) in zip(a["step_logs"], b["step_logs"], strict=True):
        assert s1 == s2 and abs(l1 - l2) < 1e-4
    ck = tmp_path / "x.pt"
    run_training_torch(batch_size=2, grad_accum=4, save_path=ck, save_every=2, **{**kw, "steps": 2})  # type: ignore[arg-type]
    r = run_training_torch(batch_size=8, grad_accum=1, load_path=ck, resume=True, **{**kw, "steps": 4})  # type: ignore[arg-type]
    assert r["steps_run"] == 2 and r["total_steps"] == 4


# ---- writer robustness: dead worker, coalescing, disk-fill guard ----------------------------------------------------
def test_worker_survives_broken_stderr_and_wait_does_not_spin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    drive, _ = _writer_env(tmp_path, monkeypatch)
    cfg, tok, model = _model_bits()

    def enospc(src, dst):  # type: ignore[no-untyped-def]
        raise OSError(28, "No space left on device")

    def broken_print(*a, **k):  # type: ignore[no-untyped-def]
        raise BrokenPipeError

    monkeypatch.setattr(train_torch.shutil, "copyfile", enospc)
    monkeypatch.setattr(train_torch, "print", broken_print, raising=False)
    w = AsyncCheckpointWriter()
    result: list = []

    def drive_it() -> None:
        w.save(drive / "a.pt", cfg, tok, model)
        w.save(drive / "b.pt", cfg, tok, model)  # queued behind / after the failing one
        try:
            w.wait()
        except RuntimeError as e:
            result.append(str(e))

    t = threading.Thread(target=drive_it, daemon=True)
    t.start()
    t.join(30)
    assert not t.is_alive(), "wait() hung"
    assert result and "a.pt" in result[0] and "b.pt" in result[0] and "No space" in result[0]
    assert w._worker is None


def test_copies_to_same_destination_are_coalesced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    drive, stage = _writer_env(tmp_path, monkeypatch)
    cfg, tok, model = _model_bits()
    gate, copied = threading.Event(), []
    real = train_torch.shutil.copyfile

    def gated(src, dst):  # type: ignore[no-untyped-def]
        assert gate.wait(10)
        copied.append(Path(src).name)
        real(src, dst)

    monkeypatch.setattr(train_torch.shutil, "copyfile", gated)
    w = AsyncCheckpointWriter()
    for step in range(5):
        w.save(drive / "a.pt", cfg, tok, model, train_state={"step_idx": step})
    assert len(list(stage.glob("*.stage"))) <= 2  # in-progress copy + the one newest pending job, older ones deleted
    gate.set()
    w.wait()
    assert len(copied) <= 2
    assert torch.load(drive / "a.pt", weights_only=True)["train_state"]["step_idx"] == 4
    assert list(stage.glob("*")) == []


def test_failed_copies_keep_only_newest_stage_and_stop_after_three(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    drive, stage = _writer_env(tmp_path, monkeypatch)
    cfg, tok, model = _model_bits()
    ok = train_torch.shutil.copyfile
    fail = {"on": True}

    def flaky(src, dst):  # type: ignore[no-untyped-def]
        if fail["on"]:
            raise OSError(28, "No space left on device")
        return ok(src, dst)

    monkeypatch.setattr(train_torch.shutil, "copyfile", flaky)
    w = AsyncCheckpointWriter()

    def save_and_wait() -> None:
        w.save(drive / "a.best.pt", cfg, tok, model)
        with pytest.raises(RuntimeError):
            w.wait()

    save_and_wait()
    save_and_wait()
    assert len(list(stage.glob("a.best.pt.*.stage"))) == 1  # older failed stage file deleted
    save_and_wait()  # third consecutive failure
    assert len(list(stage.glob("a.best.pt.*.stage"))) == 1
    with pytest.raises(RuntimeError, match="3") as ei:
        w.save(drive / "a.best.pt", cfg, tok, model)
    assert str(drive / "a.best.pt") in str(ei.value) and ".stage" in str(ei.value)
    assert len(list(stage.glob("*.stage"))) == 1  # the refused save staged nothing new
    capsys.readouterr()


def test_single_transient_failure_does_not_stop_training(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    drive, stage = _writer_env(tmp_path, monkeypatch)
    cfg, tok, model = _model_bits()
    ok = train_torch.shutil.copyfile
    calls = {"n": 0}

    def once_bad(src, dst):  # type: ignore[no-untyped-def]
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("transient")
        return ok(src, dst)

    monkeypatch.setattr(train_torch.shutil, "copyfile", once_bad)
    w = AsyncCheckpointWriter()
    w.save(drive / "a.pt", cfg, tok, model)
    with pytest.raises(RuntimeError, match="transient"):
        w.wait()
    for _ in range(4):  # later successes reset the counter; saves keep working
        w.save(drive / "a.pt", cfg, tok, model)
        w.wait()
    assert (drive / "a.pt").is_file() and list(stage.glob("*")) == []  # success also removed the stale failed stage file


def test_interrupt_prints_pending_copy_notice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    drive, _ = _writer_env(tmp_path, monkeypatch)
    real = train_torch.shutil.copyfile
    gate = threading.Event()  # the copy stays blocked until the interrupt handler calls wait(): no timers, no timing races
    monkeypatch.setattr(train_torch.shutil, "copyfile", lambda s, d: (gate.wait(30), real(s, d))[1])
    real_wait = train_torch.AsyncCheckpointWriter.wait

    def open_gate_then_wait(self):  # type: ignore[no-untyped-def]
        gate.set()  # the pending-copies notice is printed BEFORE wait() is called
        return real_wait(self)

    monkeypatch.setattr(train_torch.AsyncCheckpointWriter, "wait", open_gate_then_wait)
    orig = train_torch._sample_batch
    n = {"i": 0}

    def dying(*a, **k):  # type: ignore[no-untyped-def]
        n["i"] += 1
        if n["i"] == 3:
            raise KeyboardInterrupt
        return orig(*a, **k)

    monkeypatch.setattr(train_torch, "_sample_batch", dying)
    with pytest.raises(KeyboardInterrupt):
        run_training_torch(
            preset="micro", steps=6, batch_size=2, seed=3, device_str="cpu", amp="none", max_new_tokens=2,
            preloaded=_tok_streams(), save_path=drive / "t.pt", save_every=2,
        )
    assert "waiting for 1 pending Drive copies" in capsys.readouterr().out
    assert (drive / "t.pt").is_file()


def test_pending_count_is_one_for_one_copy_even_before_the_worker_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: right after save() the worker thread may not have taken its job yet; the job was counted twice (queue + worker)."""
    drive, _ = _writer_env(tmp_path, monkeypatch)
    cfg, tok, model = _model_bits()
    real = train_torch.shutil.copyfile
    gate = threading.Event()
    monkeypatch.setattr(train_torch.shutil, "copyfile", lambda s, d: (gate.wait(30), real(s, d))[1])
    w = AsyncCheckpointWriter()
    w._start_worker_locked = lambda: None  # type: ignore[method-assign]  # worker "started" but never scheduled yet
    w.save(drive / "a.pt", cfg, tok, model)
    w._worker = threading.Thread(target=w._run)  # now let a real worker exist (as after Thread.start() but before it ran)
    assert w.pending_count() == 1
    w._worker.start()
    gate.set()
    w.wait()
    assert w.pending_count() == 0 and (drive / "a.pt").is_file()


# ---- fused flag on resume ---------------------------------------------------------------------------------------------
def test_resume_forces_fused_off_when_no_fused_kernel(tmp_path: Path) -> None:
    ck = tmp_path / "m.pt"
    kw = {"preset": "micro", "seed": 2, "device_str": "cpu", "amp": "none", "max_new_tokens": 2, "preloaded": _tok_streams(), "batch_size": 2}
    run_training_torch(steps=2, save_path=ck, save_every=2, **kw)
    blob = torch.load(ck, weights_only=True)
    for g in blob["optimizer"]["param_groups"]:
        g["fused"] = True  # as if saved by a fused CUDA run
    torch.save(blob, ck)
    r = run_training_torch(steps=3, load_path=ck, resume=True, **kw)
    assert r["steps_run"] == 1
    assert all(g.get("fused") is False for g in r["optimizer"].param_groups)


# ---- batch-size / grad-accum overrides keep the tier's effective batch ----------------------------------------------
def test_only_batch_size_or_only_grad_accum_keeps_effective_batch(capsys: pytest.CaptureFixture[str]) -> None:
    assert _bs_accum(_t4_plan(capsys, "--batch-size", "16")) == ("16", "4")
    assert _bs_accum(_t4_plan(capsys, "--batch-size", "32")) == ("32", "2")
    assert _bs_accum(_t4_plan(capsys, "--batch-size", "128")) == ("128", "1")  # max(1, round(0.5))
    assert _bs_accum(_t4_plan(capsys, "--grad-accum", "2")) == ("64", "2")
    assert _bs_accum(_t4_plan(capsys, "--batch-size", "16", "--grad-accum", "3")) == ("16", "3")


# ---- recovered failures, idle-exit race, override message ---------------------------------------------------------
def test_recovered_failures_only_warn_and_final_failure_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    drive, stage = _writer_env(tmp_path, monkeypatch)
    cfg, tok, model = _model_bits()
    real = train_torch.shutil.copyfile
    plan: list[bool] = []  # True = this copy fails

    def scripted(src, dst):  # type: ignore[no-untyped-def]
        if plan.pop(0):
            raise OSError(5, "Input/output error")
        return real(src, dst)

    monkeypatch.setattr(train_torch.shutil, "copyfile", scripted)
    w = AsyncCheckpointWriter()
    plan[:] = [True, False, True, False, True, False]  # alternating, never 3 failures in a row, ends in success
    for step in range(6):
        w.save(drive / "a.pt", cfg, tok, model, train_state={"step_idx": step})
        try:
            w.wait()
        except RuntimeError:
            pass  # an intermediate wait may report the then-newest failure; only the final state matters
    w.wait()  # ends in success: must not raise
    err = capsys.readouterr().err
    assert "recovered" in err and torch.load(drive / "a.pt", weights_only=True)["train_state"]["step_idx"] == 5
    assert list(stage.glob("*")) == []
    plan[:] = [True]
    w.save(drive / "a.pt", cfg, tok, model)
    with pytest.raises(RuntimeError, match=r"\.stage"):  # newest copy failed: standing failure, stage file named
        w.wait()


def test_transient_copy_failure_does_not_fail_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    from minibrain.data_prep import prepare_dataset

    drive, _ = _writer_env(tmp_path, monkeypatch)
    prepare_dataset(out_dir=tmp_path / "data", dataset="starter", vocab_size=300, seed=1)
    real = train_torch.shutil.copyfile
    n = {"i": 0}

    def eio_once(src, dst):  # type: ignore[no-untyped-def]
        n["i"] += 1
        if n["i"] == 1:
            raise OSError(5, "Input/output error")
        return real(src, dst)

    monkeypatch.setattr(train_torch.shutil, "copyfile", eio_once)
    rc = train_torch.main([
        "--data-dir", str(tmp_path / "data"), "--preset", "micro", "--steps", "6", "--batch-size", "2", "--seed", "1",
        "--device", "cpu", "--amp", "none", "--samples", "0", "--max-new-tokens", "2", "--max-val-tokens", "200",
        "--save", str(drive / "m.pt"), "--save-every", "2", "--eval-every", "100",
    ])
    cap = capsys.readouterr()
    assert rc == 0 and "VAL_BPB=" in cap.out and "CHECKPOINT_SAVED=" in cap.out and "STEPS_RUN=6" in cap.out
    assert "recovered" in cap.err
    assert torch.load(drive / "m.pt", weights_only=True)["train_state"]["step_idx"] == 6


def test_idle_worker_exit_race_does_not_drop_jobs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    drive, _ = _writer_env(tmp_path, monkeypatch)
    cfg, tok, model = _model_bits()
    w = AsyncCheckpointWriter()
    gap = threading.Event()
    state = {"empty_checked": False}

    class SpyQueue(collections.deque):
        def __len__(self) -> int:
            n = super().__len__()
            if n == 0 and threading.current_thread().name == "ckpt-drive-copy":
                state["empty_checked"] = True
            return n

        def __bool__(self) -> bool:  # CPython 3.10 truth-tests a deque subclass without calling the overridden __len__
            return self.__len__() > 0

    class GapLock:
        """Lock that, right after the worker's empty-queue check releases it, stalls the worker to widen the race."""

        def __init__(self) -> None:
            self._l = threading.Lock()

        def __enter__(self) -> None:
            self._l.acquire()

        def __exit__(self, *exc) -> None:  # type: ignore[no-untyped-def]
            self._l.release()
            if state["empty_checked"] and threading.current_thread().name == "ckpt-drive-copy":
                state["empty_checked"] = False
                gap.set()
                time.sleep(0.4)

    w._queue = SpyQueue()  # type: ignore[assignment]
    w._lock = GapLock()  # type: ignore[assignment]
    w.save(drive / "a.pt", cfg, tok, model, train_state={"step_idx": 1})
    assert gap.wait(20)  # worker found the queue empty and is stalled right after releasing the lock
    w.save(drive / "a.pt", cfg, tok, model, train_state={"step_idx": 2})  # lands inside the gap
    w.wait()
    assert torch.load(drive / "a.pt", weights_only=True)["train_state"]["step_idx"] == 2


def test_batch_override_message_states_actual_effective_batch(capsys: pytest.CaptureFixture[str]) -> None:
    _t4_plan(capsys, "--batch-size", "48")
    out = capsys.readouterr().out  # _t4_plan already drained; rerun to read the message
    mod = _load_pretrain_colab()
    mod.detect_gpu_profile = lambda: {"has_cuda": True, "gpu_name": "T4", "vram_gb": 14.74, "bf16_supported": False}
    mod.main(["--dry-run", "--dataset", "starter", "--batch-size", "48"])
    out = capsys.readouterr().out
    assert "batch_size=48 grad_accum=1" in out and "effective batch 48 sequences = 12288 tokens/step" in out
    assert "differs from the tier default 64" in out
    mod.main(["--dry-run", "--dataset", "starter", "--batch-size", "16"])
    out = capsys.readouterr().out
    assert "effective batch 64 sequences = 16384 tokens/step" in out and "differs" not in out
    assert _bs_accum(_t4_plan(capsys, "--batch-size", "48")) == ("48", "1")
