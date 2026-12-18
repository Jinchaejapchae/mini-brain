"""Tier framework: resolve_tier, --tier defaults vs explicit flags, no-flag behaviour, and the open-core plugin hook."""

from __future__ import annotations

import argparse
from dataclasses import replace

import pytest

from minibrain import grpo_torch, sft_torch, tiers, train_torch
from minibrain.cli_common import build_arg_parser

GIB = 1024**3


def dev(ram_gb, cpus, accel="cpu", vram_gb=0.0):
    return tiers.DeviceInfo(int(ram_gb * GIB) if ram_gb is not None else None, cpus, accel, int(vram_gb * GIB) if vram_gb else None)


@pytest.mark.parametrize(
    "d,expected",
    [
        (dev(1, 1), "low"),
        (dev(3.5, 2), "low"),
        (dev(16, 2), "low"),  # lots of RAM but only 2 cores: not mid
        (dev(8, 4), "mid"),
        (dev(11.9, 4), "mid"),  # high auto needs 12.5 GiB: a 12 GB phone/laptop shows ~11 and stays mid
        (dev(12.6, 4), "high"),  # high is CPU-only: no GPU needed
        (dev(11, 3), "low"),
        (dev(6.5, 4), "low"),  # auto is conservative: mid from 7 GiB (explicit --tier mid also runs on ~4 GB)
        (dev(5.5, 8), "low"),  # a 6 GB phone
        (dev(16, 8, "mps"), "high"),
        (dev(8, 2, "mps"), "mid"),  # Apple M chip counts instead of 4 cores
        (dev(None, 8), "low"),  # unknown RAM -> the tier that always fits
        (dev(12, 4, "cuda", 15.0), "high"),  # T4 reports ~15 GiB
        (dev(12, 4, "cuda", 8.0), "mid"),  # small GPU, 12 GiB RAM: below high's 12.5 GiB auto gate
        (dev(13, 4, "cuda", 8.0), "high"),
        (dev(12, 4, "cuda", None), "mid"),
        (dev(12, 2, "cuda", 15.0), "high"),  # Colab T4 with 2 cores: the GPU rule skips the core minimum
        (dev(7.2, 1, "cuda", 15.0), "high"),  # and the 7 GiB RAM minimum of the old GPU rule
        (dev(6.5, 4, "cuda", 15.0), "low"),
        (dev(12, 2, "cuda", 8.0), "low"),
    ],
)
def test_auto_picks_largest_fitting_tier(d, expected, capsys, monkeypatch):
    monkeypatch.setattr(tiers, "_cpu_fast_bf16", lambda: True)  # an AMX machine; the no-bf16 case has its own test below
    prof = tiers.resolve_tier("auto", dev=d)
    assert prof.name == expected
    out = capsys.readouterr().out
    assert out.startswith(f"TIER={expected} (auto:") and "CPU" in out


@pytest.mark.parametrize("ram_gb,cpus", [(7.5, 8), (11.5, 8), (16, 8)])
def test_auto_on_a_phone_stays_low(ram_gb, cpus, capsys, monkeypatch):
    """Decided 2026-12-19: a phone's ~2 GB app limit is below mid's training budget, so auto never leaves low there."""
    monkeypatch.setattr(tiers, "_cpu_fast_bf16", lambda: True)
    d = tiers.DeviceInfo(int(ram_gb * GIB), cpus, "cpu", None, "aarch64", phone=True)
    assert tiers.resolve_tier("auto", dev=d).name == "low"
    out = capsys.readouterr().out
    assert "phone" in out and "--tier mid to force" in out
    assert tiers.resolve_tier("mid", dev=d, verbose=False).name == "mid"  # explicit tier still wins


@pytest.mark.parametrize(
    "env,platform_name,machine,expected",
    [
        ({"MINIBRAIN_PHONE": "1"}, "linux", "x86_64", True),
        ({"MINIBRAIN_PHONE": "0", "TERMUX_VERSION": "0.118"}, "linux", "aarch64", False),
        ({"TERMUX_VERSION": "0.118"}, "linux", "aarch64", True),
        ({"ANDROID_ROOT": "/system", "ANDROID_DATA": "/data"}, "linux", "aarch64", True),
        ({}, "android", "aarch64", True),
        ({}, "ios", "arm64", True),
        ({}, "darwin", "iPhone15,2", True),
        ({}, "linux", "aarch64", False),
        ({}, "darwin", "arm64", False),
    ],
)
def test_is_phone(env, platform_name, machine, expected, monkeypatch):
    from minibrain import hw

    for k in ("MINIBRAIN_PHONE", "TERMUX_VERSION", "ANDROID_ROOT", "ANDROID_DATA"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(hw.sys, "platform", platform_name)
    monkeypatch.setattr(hw.platform, "machine", lambda: machine)
    assert hw.is_phone() is expected


@pytest.mark.parametrize(
    "d,fast,expected",
    [
        (dev(15, 4), True, "high"),
        (dev(15, 4), False, "mid"),  # 16 GB ARM board / phone without AMX or AVX512-BF16: stays mid
        (dev(15, 8, "mps"), False, "mid"),  # Apple M: bf16 on MPS is not verified, auto stays on mid
        (dev(12, 2, "cuda", 15.0), False, "high"),  # the CUDA >= 14 GiB path does not depend on CPU bf16
        (dev(13, 4, "cuda", 8.0), False, "high"),  # CUDA without the bypass: the training runs on the GPU
        (dev(15, 4), None, "mid"),  # the benchmark itself failing counts as no
    ],
)
def test_auto_high_on_cpu_needs_fast_bf16(d, fast, expected, monkeypatch, capsys):
    if fast is None:
        def boom():
            raise RuntimeError("probe failed")
        from minibrain import train_torch

        monkeypatch.setattr(train_torch, "cpu_bf16_native", boom)
    else:
        monkeypatch.setattr(tiers, "_cpu_fast_bf16", lambda: fast)
    assert tiers.resolve_tier("auto", dev=d).name == expected
    if expected == "mid" and d.accelerator != "cuda":
        assert "no fast bf16" in capsys.readouterr().out


@pytest.mark.parametrize("vram,native,expected", [
    (2.0, True, "mid"), (4.0, True, "mid"), (6.0, True, "mid"), (6.0, False, "mid"), (7.4, True, "mid"), (7.4, False, "mid"),
    (None, True, "mid"), (None, False, "mid"),
    (7.5, True, "high"), (7.5, False, "high"), (7.8, False, "high"), (8.0, True, "high"), (8.0, False, "high"),
    (13.9, True, "high"), (13.9, False, "high"), (15.0, False, "high"),
])
def test_auto_cuda_small_gpu_needs_7_5_gib_known(vram, native, expected, monkeypatch):
    monkeypatch.setattr(tiers, "_cpu_fast_bf16", lambda: native)
    assert tiers.resolve_tier("auto", dev=dev(16, 8, "cuda", vram), verbose=False).name == expected


def test_bf16_probe_only_runs_when_ram_and_cores_pass(monkeypatch):
    calls = []
    monkeypatch.setattr(tiers, "_cpu_fast_bf16", lambda: calls.append(1) or True)
    tiers.resolve_tier("auto", dev=dev(8, 4), verbose=False)  # high fails on RAM: no benchmark
    tiers.resolve_tier("auto", dev=dev(2, 1), verbose=False)
    assert calls == []
    tiers.resolve_tier("auto", dev=dev(15, 4), verbose=False)
    assert calls == [1]


def test_explicit_and_unknown_tier(capsys):
    assert tiers.resolve_tier("LOW").name == "low"
    assert "TIER=low (explicit" in capsys.readouterr().out
    with pytest.raises(ValueError):
        tiers.resolve_tier("ultra")


def test_auto_reason_names_what_was_missing(capsys):
    tiers.resolve_tier("auto", dev=dev(2, 1))
    out = capsys.readouterr().out
    assert "high: RAM 2.0 GiB < 12.5 GiB; 1 CPU < 4" in out and "mid: RAM 2.0 GiB < 7 GiB; 1 CPU < 4" in out


def _parse(module_main_parser_builder, argv, mapping):
    parser = module_main_parser_builder()
    tiers.add_tier_args(parser)
    args = parser.parse_args(argv)
    prof = tiers.apply_tier(args, parser, argv, mapping)
    return args, prof


def _pretrain_parser():
    p = build_arg_parser("t")
    p.add_argument("--eval-batch-size", type=int, default=32)
    return p


def test_no_tier_flag_changes_nothing():
    args, prof = _parse(_pretrain_parser, [], tiers.PRETRAIN_MAPPING)
    base = _pretrain_parser().parse_args([])
    assert prof is None and args.kv_cache_on is False
    for k, v in vars(base).items():
        assert getattr(args, k) == v


def test_tier_sets_defaults_and_explicit_flags_win(capsys):
    args, prof = _parse(_pretrain_parser, ["--tier", "low", "--preset", "micro", "--batch-size=3", "--steps", "9", "--lr", "0.01"], tiers.PRETRAIN_MAPPING)
    low = tiers.CORE_PROFILES["low"]
    assert prof.name == "low"
    assert (args.preset, args.batch_size, args.steps, args.lr) == ("micro", 3, 9, 0.01)  # explicit
    assert args.vocab_size == low.vocab_size and args.amp == low.amp and args.eval_batch_size == low.eval_batch_size  # tier
    assert args.kv_cache_on is True
    assert "TIER_DEFAULTS=low" in capsys.readouterr().out


def test_explicit_default_valued_flag_still_wins():
    # --batch-size 8 equals the old argparse default, but the user said it: the tier must not replace it
    args, _ = _parse(_pretrain_parser, ["--tier", "mid", "--batch-size", "8", "--grad-accum", "1"], tiers.PRETRAIN_MAPPING)
    assert args.batch_size == 8 and args.grad_accum == 1 and args.preset == "small"


def test_abbreviated_flag_counts_as_explicit():
    args, _ = _parse(_pretrain_parser, ["--tier", "low", "--batch", "5"], tiers.PRETRAIN_MAPPING)
    assert args.batch_size == 5


def test_kv_cache_flag_overrides_tier():
    args, _ = _parse(_pretrain_parser, ["--tier", "low", "--kv-cache", "off"], tiers.PRETRAIN_MAPPING)
    assert args.kv_cache_on is False
    args, _ = _parse(_pretrain_parser, ["--kv-cache", "on"], tiers.PRETRAIN_MAPPING)
    assert args.kv_cache_on is True


def test_tier_flag_exists_on_all_three_clis():
    for mod in (train_torch, sft_torch, grpo_torch):
        with pytest.raises(SystemExit) as e:
            mod.main(["--tier", "nonsense"])
        assert e.value.code == 2


def test_sft_and_grpo_mappings_use_profile_values():
    for mapping in (tiers.PRETRAIN_MAPPING, tiers.SFT_MAPPING, tiers.GRPO_MAPPING):
        for attr_name in mapping.values():
            assert hasattr(tiers.CORE_PROFILES["low"], attr_name)


# ------------------------------------------------------------------------------------------------ open-core hook
class _FakeEP:
    def __init__(self, name, obj):
        self.name, self._obj = name, obj

    def load(self):
        if isinstance(self._obj, BaseException):
            raise self._obj
        return self._obj


def test_plugin_overrides_and_adds_profiles_and_resources(monkeypatch):
    big_mid = replace(tiers.CORE_PROFILES["mid"], batch_size=4, note="pro mid")
    ultra = replace(tiers.CORE_PROFILES["high"], name="ultra", rank=3, title="Ultra", min_vram_gb=40.0)

    def register():
        return {"profiles": {"mid": big_mid, "ultra": ultra}, "resources": {"skills_dir": "/opt/pro/skills"}}

    monkeypatch.setattr(tiers, "_iter_entry_points", lambda: [_FakeEP("pro", register)])
    profs = tiers.get_profiles()
    assert profs["mid"].note == "pro mid" and profs["mid"].batch_size == 4
    assert profs["low"] is tiers.CORE_PROFILES["low"] and "ultra" in profs
    assert tiers.get_resource("skills_dir") == "/opt/pro/skills" and tiers.get_resource("nope", 1) == 1
    assert tiers.resolve_tier("auto", dev=dev(32, 8, "cuda", 80.0), verbose=False).name == "ultra"
    assert tiers.resolve_tier("auto", dev=dev(32, 8, "cuda", 24.0), verbose=False).name == "high"
    assert tiers.resolve_tier("mid", verbose=False).note == "pro mid"  # explicit lookup sees the override


def test_plugin_may_be_a_plain_list_or_object(monkeypatch):
    extra = replace(tiers.CORE_PROFILES["low"], name="tiny", rank=-1)
    monkeypatch.setattr(tiers, "_iter_entry_points", lambda: [_FakeEP("a", [extra])])
    assert "tiny" in tiers.get_profiles()


def test_broken_plugin_is_skipped_and_core_still_works(monkeypatch, capsys):
    bad_preset = replace(tiers.CORE_PROFILES["low"], name="bad", preset="does-not-exist")
    eps = [_FakeEP("boom", RuntimeError("import failed")), _FakeEP("bad", {"profiles": {"bad": bad_preset}}), _FakeEP("junk", {"profiles": {"x": 5}})]
    monkeypatch.setattr(tiers, "_iter_entry_points", lambda: eps)
    profs = tiers.get_profiles()
    assert set(profs) == {"low", "mid", "high"}
    err = capsys.readouterr().err
    assert err.count("TIER_PLUGIN_SKIPPED=") == 3


def test_no_plugins_installed_means_core_only():
    assert set(tiers.get_profiles()) >= {"low", "mid", "high"}
    assert tiers.CORE_PROFILES["low"].resources == {}


def test_product_name_is_one_constant():
    from minibrain.brand import PRODUCT_NAME

    assert PRODUCT_NAME == "MiniBrain"


def test_empty_tier_is_an_error():
    with pytest.raises(ValueError):
        tiers.resolve_tier("")
    for mod in (train_torch, sft_torch, grpo_torch):
        with pytest.raises(SystemExit) as e:
            mod.main(["--tier="])
        assert e.value.code == 2


def test_plugin_systemexit_is_contained_but_ctrl_c_is_not(monkeypatch, capsys):
    monkeypatch.setattr(tiers, "_iter_entry_points", lambda: [_FakeEP("exits", SystemExit(3))])
    assert set(tiers.get_profiles()) == {"low", "mid", "high"}
    assert "TIER_PLUGIN_SKIPPED=exits" in capsys.readouterr().err
    monkeypatch.setattr(tiers, "_iter_entry_points", lambda: [_FakeEP("ctrlc", KeyboardInterrupt())])
    with pytest.raises(KeyboardInterrupt):
        tiers.get_profiles()


def test_plugin_single_profile_and_name_lowercased(monkeypatch):
    pro = replace(tiers.CORE_PROFILES["mid"], name="Pro", rank=5)
    monkeypatch.setattr(tiers, "_iter_entry_points", lambda: [_FakeEP("p", lambda: pro)])
    profs = tiers.get_profiles()
    assert "pro" in profs and "Pro" not in profs and profs["pro"].name == "pro"
    assert tiers.resolve_tier("PRO", verbose=False).name == "pro"


@pytest.mark.parametrize("bad", [dict(attn="flash"), dict(mlp="gelu"), dict(optim="sgd"), dict(amp="fp8"), dict(batch_size=0), dict(vocab_size=100), dict(name=" "), dict(name="auto")])
def test_plugin_profile_fields_are_validated(monkeypatch, capsys, bad):
    prof = replace(tiers.CORE_PROFILES["low"], **{"name": "x", **bad})
    monkeypatch.setattr(tiers, "_iter_entry_points", lambda: [_FakeEP("p", {"profiles": {"x": prof}})])
    assert set(tiers.get_profiles()) == {"low", "mid", "high"}
    assert "TIER_PLUGIN_SKIPPED=p" in capsys.readouterr().err


def test_report_model_names_the_real_vocab(capsys):
    low = tiers.CORE_PROFILES["low"]
    cfg = low.model_config(vocab_size=1305)
    tiers.report_model(low, cfg, tiers.count_params(cfg), 1305)
    out = capsys.readouterr().out
    assert "TIER_MODEL=low" in out and "vocab=1305" in out and "TIER_NOTE=" in out and "1.87M" in out
    cfg = low.model_config()
    tiers.report_model(low, cfg, tiers.count_params(cfg), low.vocab_size)
    assert "TIER_NOTE" not in capsys.readouterr().out
    tiers.report_model(None, cfg, 1, 5)
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    "bad",
    [
        dict(min_ram_gb="8"), dict(min_ram_gb=True), dict(min_ram_gb=float("nan")), dict(min_ram_gb=float("inf")), dict(min_ram_gb=-1),
        dict(min_vram_gb="x"), dict(min_vram_gb=float("nan")), dict(min_cpus=2.5), dict(min_cpus=True), dict(min_cpus=-1),
        dict(apple_ok=1), dict(apple_ok="yes"), dict(kv_cache=0),
        dict(vocab_size=2048.0), dict(vocab_size=True), dict(batch_size=2.0), dict(steps="10"), dict(eval_every=1.5),
        dict(lr=float("nan")), dict(lr=float("inf")), dict(lr=True), dict(lr="1e-3"), dict(time_budget=float("nan")),
        dict(name=5), dict(name=None), dict(rank=1.5), dict(rank=True), dict(title=3),
    ],
)
def test_plugin_type_and_range_validation(monkeypatch, capsys, bad):
    prof = replace(tiers.CORE_PROFILES["low"], **{"name": "x", **bad})
    monkeypatch.setattr(tiers, "_iter_entry_points", lambda: [_FakeEP("p", {"profiles": {"x": prof}})])
    assert set(tiers.get_profiles()) == {"low", "mid", "high"}
    assert "TIER_PLUGIN_SKIPPED=p" in capsys.readouterr().err


def test_bad_budget_is_rejected(monkeypatch, capsys):
    prof = replace(tiers.CORE_PROFILES["low"], name="x", budget=tiers.TierBudget(1, 1, float("nan"), 1, 1))
    monkeypatch.setattr(tiers, "_iter_entry_points", lambda: [_FakeEP("p", [prof])])
    assert "x" not in tiers.get_profiles()


def test_cli_survives_bad_plugin_without_traceback(monkeypatch, capsys):
    """The reported repro: a string min_ram_gb used to crash `--tier auto` with a TypeError."""
    prof = replace(tiers.CORE_PROFILES["mid"], name="x", rank=9, min_ram_gb="8")
    monkeypatch.setattr(tiers, "_iter_entry_points", lambda: [_FakeEP("pro", lambda: [prof])])
    assert grpo_torch.main(["--tier", "auto", "--steps", "0", "--n-examples", "8"]) == 0
    cap = capsys.readouterr()
    assert "TIER_PLUGIN_SKIPPED=pro" in cap.err and "TIER=" in cap.out


def test_plugin_cannot_override_low(monkeypatch, capsys):
    evil = replace(tiers.CORE_PROFILES["low"], preset="base", note="evil")
    good = replace(tiers.CORE_PROFILES["low"], name="tiny", rank=-1)
    monkeypatch.setattr(tiers, "_iter_entry_points", lambda: [_FakeEP("evil", [evil, good])])
    profs = tiers.get_profiles()
    assert profs["low"] is tiers.CORE_PROFILES["low"] and "tiny" not in profs  # the whole plugin is rejected
    err = capsys.readouterr().err
    assert "TIER_PLUGIN_SKIPPED=evil" in err and "core tier 'low' cannot be overridden" in err
    monkeypatch.setattr(tiers, "_iter_entry_points", lambda: [_FakeEP("caps", [replace(evil, name="LOW")])])
    assert tiers.get_profiles()["low"] is tiers.CORE_PROFILES["low"]


def test_mid_and_high_overrides_are_reported(monkeypatch, capsys):
    mid = replace(tiers.CORE_PROFILES["mid"], note="pro mid")
    monkeypatch.setattr(tiers, "_iter_entry_points", lambda: [_FakeEP("pro", [mid])])
    assert tiers.get_profiles()["mid"].note == "pro mid"
    assert "TIER_OVERRIDDEN=mid by pro" in capsys.readouterr().err


# ---- report_model: each TIER_NOTE names the real cause
def _report(capsys, profile, cfg_kw, tok_vocab, source):
    from minibrain.config import build_config

    cfg = build_config(**cfg_kw, vocab_size=tok_vocab)
    tiers.report_model(profile, cfg, tiers.count_params(cfg), tok_vocab, source=source)
    return capsys.readouterr().out


def test_report_model_checkpoint_structure_wins(capsys):
    low = tiers.CORE_PROFILES["low"]
    out = _report(capsys, low, dict(preset="micro"), low.vocab_size, "load")  # same vocab, different structure
    assert "TIER_NOTE=model is 2L/96d" in out and "comes from the --load checkpoint" in out
    assert "bigger corpus" not in out and "vocab " not in out.split("TIER_MODEL")[1].split("TIER_NOTE")[1]


def test_report_model_checkpoint_other_vocab_and_structure_gives_two_notes(capsys):
    out = _report(capsys, tiers.CORE_PROFILES["low"], dict(preset="micro"), 1024, "load")
    assert out.count("TIER_NOTE=") == 2 and "checkpoint's tokenizer" in out and "bigger corpus" not in out


def test_report_model_vocab_only_causes(capsys):
    low = tiers.CORE_PROFILES["low"]
    out = _report(capsys, low, dict(preset="nano"), 1305, "data-dir")
    assert out.count("TIER_NOTE=") == 1 and "tokenizer in --data-dir" in out and "1.87M" in out
    out = _report(capsys, low, dict(preset="nano"), 1305, "builtin")
    assert "built-in corpus decides" in out and "--data-dir" not in out
    out = _report(capsys, low, dict(preset="nano"), 1305, "load")
    assert "checkpoint's tokenizer" in out and "corpus" not in out


def test_report_model_explicit_flag_structure(capsys):
    out = _report(capsys, tiers.CORE_PROFILES["low"], dict(preset="micro"), 2048, "data-dir")
    assert "explicit flags" in out and "checkpoint" not in out


def test_report_model_silent_when_matching(capsys):
    low = tiers.CORE_PROFILES["low"]
    assert "TIER_NOTE" not in _report(capsys, low, dict(preset="nano"), 2048, "load")


def test_python_dash_m_tiers_loads_plugins(tmp_path):
    """`python -m minibrain.tiers` runs the file as __main__; a plugin importing minibrain.tiers must still be accepted."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    (tmp_path / "plugdemo.py").write_text(
        "from dataclasses import replace\n"
        "from minibrain.tiers import CORE_PROFILES\n"
        "def register():\n"
        "    return {'profiles': {'mid': replace(CORE_PROFILES['mid'], steps=4321)}}\n"
    )
    info = tmp_path / "plugdemo-0.1.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: plugdemo\nVersion: 0.1\n")
    (info / "entry_points.txt").write_text("[minibrain.tiers]\ndemo = plugdemo:register\n")
    src = str(Path(tiers.__file__).resolve().parents[1])
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([src, str(tmp_path)]))
    p = subprocess.run([sys.executable, "-m", "minibrain.tiers", "--tier", "mid"], env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr
    assert "TIER_OVERRIDDEN=mid by demo" in p.stderr
    assert "TIER_PLUGIN_SKIPPED" not in p.stderr
