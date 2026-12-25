"""CPU-only mid/high: bf16 selection under --tier, CPU --compile fallback, recalibrated memory estimate, profile gates."""
from __future__ import annotations

import sys

import pytest
import torch

from minibrain import mem_plan, tiers, train_torch
from minibrain.config import build_config
from minibrain.model_torch import ModernGPT

CPU = torch.device("cpu")

# MEASURED_TABLE (generated from the journal data, see scratchpad r8_mem4/r8_mem1.jsonl): steady state of real `train_torch` runs
# (3 steps, evals, final save): (preset, vocab, micro-batch, eval batch, bf16, MB the plan_batch pre-flight must cover =
# VmHWM at exit - RSS when plan_batch ran + weights; max over repeats, threads and the two measurement sessions (own + independent verifier))
MEASURED = [
    ('base', 1024, 2, 4, False, 2324),
    ('base', 1024, 2, 4, True, 1947),
    ('base', 4096, 6, 12, False, 5077),
    ('base', 8192, 2, 8, False, 2971),
    ('base', 8192, 2, 8, True, 2602),
    ('base', 8192, 4, 8, False, 4148),
    ('base', 8192, 4, 8, True, 3452),
    ('base', 16384, 1, 2, False, 2244),
    ('base', 16384, 2, 8, False, 3351),
    ('base', 16384, 2, 8, True, 3094),
    ('base', 16384, 3, 16, False, 4446),
    ('base', 16384, 3, 16, True, 4083),
    ('base', 16384, 4, 8, False, 4678),
    ('base', 16384, 4, 8, True, 4013),
    ('base', 16384, 4, 32, False, 6219),
    ('base', 16384, 4, 32, True, 5833),
    ('base', 16384, 6, 8, True, 4232),
    ('base', 16384, 8, 8, False, 7219),
    ('base', 16384, 8, 8, True, 5266),
    ('small', 1024, 16, 8, False, 2822),
    ('small', 1024, 16, 8, True, 1818),
    ('small', 4096, 8, 16, False, 1625),
    ('small', 4096, 8, 16, True, 1276),
    ('small', 8192, 2, 16, False, 1102),
    ('small', 8192, 2, 16, True, 1094),
    ('small', 8192, 2, 48, False, 1582),
    ('small', 8192, 2, 48, True, 1726),
    ('small', 8192, 3, 24, False, 1372),
    ('small', 8192, 4, 16, False, 1332),
    ('small', 8192, 4, 16, True, 1257),
    ('small', 8192, 6, 24, False, 1692),
    ('small', 8192, 6, 24, True, 1581),
    ('small', 8192, 8, 16, False, 1929),
    ('small', 8192, 8, 16, True, 1592),
    ('small', 8192, 8, 32, False, 2150),
    ('small', 8192, 8, 32, True, 1887),
    ('small', 16384, 8, 16, False, 2233),
    ('small', 16384, 8, 16, True, 1941),
    ('small', 16384, 12, 4, True, 2186),
]


def test_estimate_large_models_cover_steady_state_measurements_with_bounded_slack():
    assert MEASURED
    for preset, v, b, eb, bf16, need in MEASURED:
        cfg = build_config(preset, v)
        n = mem_plan.count_params_meta(cfg)
        est = mem_plan.estimate_bytes(cfg, n, b, eb, bf16=bf16) / 2**20
        hi = 1.85 if eb >= 48 else 1.50
        assert 1.10 * need <= est <= hi * need, (preset, v, b, eb, bf16, need, round(est))


def test_estimate_small_models_keep_legacy_constants_even_with_a_huge_vocab():
    cfg = build_config("nano", 49152)
    n = mem_plan.count_params_meta(cfg)
    assert cfg.n_embd < mem_plan.LARGE_EMBD
    legacy = int((4 * n + max(mem_plan.FIXED_BYTES + 12 * n + 8 * 128 * 4 * (mem_plan.ACT_K * cfg.n_layer * cfg.n_embd + mem_plan.LOGIT_K * cfg.vocab_size),
                              mem_plan.EVAL_FIXED_BYTES + mem_plan.EVAL_LOGIT_K * 32 * 128 * cfg.vocab_size * 4 + mem_plan.EVAL_ACT_K * 32 * 128 * cfg.n_embd * 4 + 12 * n)) * mem_plan.SAFETY)
    assert mem_plan.estimate_bytes(cfg, n, 8, 32) == legacy
    assert mem_plan.estimate_bytes(cfg, n, 8, 32) == mem_plan.estimate_bytes(cfg, n, 8, 32, bf16=True)  # bf16 flag only for the large regime


def test_cpu_bf16_only_under_mid_high_tiers_on_fast_bf16_cpu(monkeypatch, capsys):
    monkeypatch.setattr(train_torch, "cpu_bf16_native", lambda: True)
    assert train_torch.resolve_amp_dtype("auto", CPU) == (None, False)  # no --tier: old behaviour
    assert train_torch.resolve_amp_dtype("auto", CPU, tier=True) == (torch.bfloat16, False)
    assert train_torch.resolve_amp_dtype("bf16", CPU, tier=True) == (torch.bfloat16, False)
    assert train_torch.resolve_amp_dtype("none", CPU, tier=True) == (None, False)
    # no tier / low tier: an explicit bf16 still falls back to fp32 with the old NOTE, even on an AMX CPU
    assert train_torch.resolve_amp_dtype("bf16", CPU) == (None, False)
    assert "NOTE" in capsys.readouterr().out
    low, mid, high = (tiers.CORE_PROFILES[n] for n in ("low", "mid", "high"))
    assert train_torch._uses_cpu_bf16_tier(None) is False and train_torch._uses_cpu_bf16_tier(low) is False
    assert train_torch._uses_cpu_bf16_tier(mid) is True and train_torch._uses_cpu_bf16_tier(high) is True
    monkeypatch.setattr(train_torch, "cpu_bf16_native", lambda: False)
    assert train_torch.resolve_amp_dtype("auto", CPU, tier=True) == (None, False)  # no bf16 hardware: fp32 stays


def test_bf16_requires_flags_and_a_confirming_microbenchmark(monkeypatch):
    monkeypatch.setattr(train_torch, "_BF16_NATIVE", None)
    monkeypatch.setattr(train_torch, "_cpu_bf16_flags", lambda: True)
    monkeypatch.setattr(train_torch, "_bf16_matmul_speedup", lambda: 0.9)  # flags lie (VM / emulation): bf16 is slower
    assert train_torch.cpu_bf16_native() is False
    monkeypatch.setattr(train_torch, "_BF16_NATIVE", None)
    monkeypatch.setattr(train_torch, "_bf16_matmul_speedup", lambda: 2.4)
    assert train_torch.cpu_bf16_native() is True
    monkeypatch.setattr(train_torch, "_BF16_NATIVE", None)
    monkeypatch.setattr(train_torch, "_cpu_bf16_flags", lambda: False)
    monkeypatch.setattr(train_torch, "_bf16_matmul_speedup", lambda: (_ for _ in ()).throw(AssertionError("benchmark must not run without flags")))
    assert train_torch.cpu_bf16_native() is False
    monkeypatch.setattr(train_torch, "_BF16_NATIVE", None)


def test_compile_on_cpu_without_compiler_runs_eager(monkeypatch, capsys):
    monkeypatch.setattr(train_torch, "_cpu_compiler_available", lambda: False)
    model = ModernGPT(build_config("micro", 300))
    out, compiled = train_torch._wrap_compile(model, CPU, True)
    assert out is model and compiled is False
    assert "C++" in capsys.readouterr().err
    out, compiled = train_torch._wrap_compile(model, CPU, False)  # default: off
    assert out is model and compiled is False


def test_compile_failure_on_first_call_falls_back_to_eager(monkeypatch, capsys):
    monkeypatch.setattr(train_torch, "_cpu_compiler_available", lambda: True)

    def boom(m, **kw):
        def run(*a, **k):
            raise RuntimeError("no working compiler")
        return run

    monkeypatch.setattr(torch, "compile", boom)
    model = ModernGPT(build_config("micro", 300))
    wrapped, compiled = train_torch._wrap_compile(model, CPU, True)
    assert compiled is True
    x = torch.randint(0, 300, (2, 16))
    _, loss = wrapped(x, x)  # first call fails inside "compile", the eager model answers
    assert torch.isfinite(loss)
    assert "running without it" in capsys.readouterr().err
    _, loss2 = wrapped(x, x)
    assert torch.isfinite(loss2)


def test_mid_high_are_cpu_profiles_low_unchanged():
    p = tiers.CORE_PROFILES
    for name in ("mid", "high"):
        assert p[name].min_vram_gb == 0 and p[name].min_cpus >= 4
    assert p["high"].optim == "adamw" and p["high"].apple_ok is False
    assert (p["high"].batch_size, p["high"].grad_accum, p["high"].eval_batch_size) == (4, 8, 8)
    low = p["low"]
    assert (low.optim, low.amp, low.batch_size, low.grad_accum, low.min_ram_gb, low.min_cpus, low.budget.max_train_ram_mb) == ("adamw", "none", 8, 1, 0.0, 1, 580)
    assert (p["mid"].min_ram_gb, p["high"].min_ram_gb) == (7.0, 12.5)  # conservative auto gates: phones must not move up
    for name in ("low", "mid", "high"):
        assert tiers.budget_violations(p[name]) == []


def test_microbenchmark_stops_early_on_a_slow_cpu(monkeypatch):
    monkeypatch.setattr(train_torch, "BF16_BENCH_MAX_SEC", -1.0)  # deadline already passed after the first timing
    real_autocast = torch.autocast
    bf16_runs = []

    def counting_autocast(*args, **kwargs):
        if kwargs.get("enabled", True):
            bf16_runs.append(kwargs.get("dtype"))
        return real_autocast(*args, **kwargs)

    monkeypatch.setattr(torch, "autocast", counting_autocast)
    assert train_torch._bf16_matmul_speedup() == 1.0
    assert bf16_runs == []  # out of time after the fp32 timing: the bf16 kernels are never run


def test_gpu_bypass_gate_only_for_cuda_with_enough_memory():
    G = 2**30
    high = tiers.CORE_PROFILES["high"]
    t4 = tiers.DeviceInfo(int(12.7 * G), 2, "cuda", int(15 * G))
    assert tiers.unmet(high, t4) == []  # 2-core Colab T4
    assert tiers.unmet(high, tiers.DeviceInfo(int(12.7 * G), 2, "cuda", int(8 * G))) != []
    assert tiers.unmet(high, tiers.DeviceInfo(int(12.7 * G), 2, "cpu", None)) != []
    assert tiers.unmet(high, tiers.DeviceInfo(int(7.5 * G), 2, "cuda", int(15 * G))) == []  # old GPU rule: 7 GiB RAM
    assert tiers.unmet(high, tiers.DeviceInfo(int(6.5 * G), 8, "cuda", int(15 * G))) != []
