"""Per-tier budgets: the guard behind "adding skills never makes a tier slower".

Each tier has a FIXED model size. Parameters, training RAM, Q4 file size and the generation-cost proxy (FLOPs per token,
KV-cache bytes at block_size) are computed deterministically and must stay inside the profile's `TierBudget`. Growing a
preset (or a tier's vocab/batch) fails here until the budget is raised deliberately, in the same change.

The measured speed test is opt-in: MINIBRAIN_SPEED_TESTS=1 python -m pytest tests/test_tier_budgets.py -m slow
"""

from __future__ import annotations

import os

import pytest

from minibrain import config, mem_plan, tiers

CORE = ["low", "mid", "high"]


@pytest.mark.parametrize("name", CORE)
def test_profile_within_budget(name):
    prof = tiers.CORE_PROFILES[name]
    m = tiers.tier_metrics(prof)
    assert tiers.budget_violations(prof, m) == [], (name, m)


@pytest.mark.parametrize("name", CORE)
def test_budget_is_tight_enough_to_catch_growth(name):
    """A budget more than ~25% above the real number would let a preset grow unnoticed."""
    prof = tiers.CORE_PROFILES[name]
    m, b = tiers.tier_metrics(prof), prof.budget
    assert b.max_params <= m.params * 1.10
    assert b.max_train_ram_mb <= m.train_ram_mb * 1.15
    assert b.max_q4_mb <= m.q4_mb * 1.15
    assert b.max_gflops_per_token <= m.gflops_per_token * 1.15
    assert b.max_kv_cache_kb <= m.kv_cache_kb * 1.15


def test_fixed_model_sizes():
    """The tier -> preset mapping is part of the product: change it on purpose, together with the budgets."""
    p = tiers.CORE_PROFILES
    assert (p["low"].preset, p["mid"].preset, p["high"].preset) == ("nano", "small", "base")
    assert p["low"].vocab_size == 2048
    assert tiers.count_params(p["low"].model_config()) == 2_016_960
    assert tiers.count_params(p["mid"].model_config()) == 26_354_176
    assert tiers.count_params(p["high"].model_config()) == 88_099_584


def test_growing_a_preset_fails_the_budget(monkeypatch):
    grown = dict(config.PRESETS["nano"], n_embd=256, n_head=4, n_layer=6)
    monkeypatch.setitem(config.PRESETS, "nano", grown)
    assert tiers.budget_violations(tiers.CORE_PROFILES["low"])


def test_low_tier_phone_and_one_core_limits():
    from dataclasses import replace

    low = tiers.CORE_PROFILES["low"]
    m = tiers.tier_metrics(low)
    assert m.q4_mb < 150  # phone: pure Q4_0 weight bytes (no GGUF metadata) far under the ~150 MB ceiling
    assert m.params < 2_500_000 and m.q4_mb < 2
    assert m.train_ram_mb < 700  # one core, well under 1 GB (estimate includes the ~220 MB torch baseline)
    assert m.kv_cache_kb < 500  # decode state: a few hundred KB
    assert low.min_vram_gb == 0 and low.min_ram_gb == 0
    # the checks can fail: the next size up (small) breaks the 1 GB / phone-state limits
    bigger = tiers.tier_metrics(replace(low, preset="small", vocab_size=8192, batch_size=8))
    assert bigger.train_ram_mb > 1024 and bigger.kv_cache_kb > 500


def test_tiers_are_ordered_by_cost():
    ms = [tiers.tier_metrics(tiers.CORE_PROFILES[n]) for n in CORE]
    for a, b in zip(ms, ms[1:]):
        assert a.params < b.params and a.q4_mb < b.q4_mb and a.gflops_per_token < b.gflops_per_token and a.kv_cache_kb < b.kv_cache_kb


@pytest.mark.parametrize("name", CORE)
def test_params_match_the_real_model(name):
    cfg = tiers.CORE_PROFILES[name].model_config()
    assert tiers.count_params(cfg) == mem_plan.count_params_meta(cfg)


def test_q4_bytes_formula():
    cfg = tiers.CORE_PROFILES["low"].model_config()
    inv = tiers.param_inventory(cfg)
    two_d = sum(a * b for _, (a, b, *_) in [(n, s) for n, s in inv if len(s) == 2])
    one_d = sum(s[0] for _, s in inv if len(s) == 1)
    assert tiers.q4_bytes(cfg) == two_d // 32 * 18 + 4 * one_d


def test_decode_cache_bytes_matches_decodecache():
    import torch

    from minibrain.model_torch import DecodeCache, ModernGPT

    for attn in ("gqa", "hybrid"):
        cfg = config.build_config("micro", vocab_size=300, attn=attn)
        m = ModernGPT(cfg).eval()
        cache = DecodeCache(cfg)
        m.forward_cached(torch.randint(0, 300, (1, cfg.block_size)), cache)
        total = 0
        for lc in cache.layers:
            for key in ("k", "v", "state"):
                if key in lc:
                    total += lc[key].numel() * 4
        assert total == tiers.decode_cache_bytes(cfg)


def test_decode_flops_counts_what_is_used():
    moe = config.build_config("micro", vocab_size=512, mlp="moe", moe_top_k=2)
    all_experts = config.build_config("micro", vocab_size=512, mlp="moe", moe_top_k=moe.n_experts)
    dense = config.build_config("micro", vocab_size=512, mlp="swiglu")
    # MoE is charged for top_k experts per token: the difference to "all experts" is exactly the unused experts' MACs
    unused = (all_experts.moe_top_k - moe.moe_top_k) * 3 * moe.n_embd * moe.moe_hidden * moe.n_layer * 2
    assert tiers.decode_flops_per_token(all_experts) - tiers.decode_flops_per_token(moe) == unused
    assert tiers.decode_flops_per_token(moe) < 2 * tiers.count_params(moe)  # less than touching every weight
    assert tiers.decode_flops_per_token(dense, 10) < tiers.decode_flops_per_token(dense)  # attention cost grows with context
    # dense swiglu, gqa: 2 * (matmul weights incl. lm_head) + 4 * heads * head_dim * ctx per layer, spelled out
    e, hd = dense.n_embd, dense.head_dim
    macs = dense.n_layer * (e * dense.n_head * hd + 2 * e * dense.n_kv_head * hd + e * e + 3 * e * dense.swiglu_hidden) + e * dense.vocab_size
    assert tiers.decode_flops_per_token(dense) == 2 * macs + dense.n_layer * 4 * dense.n_head * hd * dense.block_size


# ------------------------------------------------------------------------------------------------ measured (opt-in)
# Baseline recorded on the development container (1 thread, KV cache on, random weights, 48 new tokens), see
# scripts/tier_report.py. A different CPU is expected, so the check is a generous floor, not a benchmark.
BASELINE_TOK_S = {"low": 660.0, "mid": 120.0}
TOLERANCE = 0.35  # must reach at least 35% of the baseline (catches 3x regressions, ignores machine noise)


@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("MINIBRAIN_SPEED_TESTS") != "1", reason="set MINIBRAIN_SPEED_TESTS=1 to run measured speed tests")
@pytest.mark.parametrize("name", ["low", "mid"])
def test_generation_speed_one_thread(name):
    got = tiers.measure_decode_tok_s(tiers.CORE_PROFILES[name], threads=1, new_tokens=48, repeats=3)
    assert got >= BASELINE_TOK_S[name] * TOLERANCE, f"{name}: {got:.1f} tok/s < {TOLERANCE:.0%} of baseline {BASELINE_TOK_S[name]}"
