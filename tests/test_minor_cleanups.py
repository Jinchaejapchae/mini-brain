"""Regression tests for the small cleanups: last-resort slack, resume advice, Windows hints, tier gate/notes/cache."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path, PurePosixPath

import pytest
import torch

from minibrain import hw, safeio, tiers, train_torch

GB = 2**30
REPO_ROOT = Path(__file__).resolve().parents[1]


# ---- 1. last_resort_slack: the 8 MB slack only when the cgroup headroom is the binding figure
@pytest.fixture
def linux(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")


def _mem(monkeypatch, cgroup, host_avail, total):
    monkeypatch.setattr(hw, "cgroup_memory", lambda: cgroup)
    monkeypatch.setattr(hw, "_host_available_bytes", lambda: host_avail)
    monkeypatch.setattr(hw, "total_ram_bytes", lambda: total)


def test_slack_cgroup_smaller_than_ram_uses_tiny_slack(monkeypatch, linux):
    _mem(monkeypatch, (1 * GB, 0), 12 * GB, 16 * GB)
    assert safeio.last_resort_slack() == 8 * 2**20


def test_slack_cgroup_larger_than_ram_uses_no_cgroup_rule(monkeypatch, linux):
    _mem(monkeypatch, (64 * GB, 1 * GB), 12 * GB, 16 * GB)  # docker --memory bigger than the host
    assert safeio.last_resort_slack() == int(16 * GB * 0.03)


def test_slack_no_cgroup(monkeypatch, linux):
    _mem(monkeypatch, (None, None), 12 * GB, 1 * GB)
    assert safeio.last_resort_slack() == 64 * 2**20


def test_slack_unknown_ram_with_cgroup_trusts_cgroup(monkeypatch, linux):
    _mem(monkeypatch, (1 * GB, 0), None, None)
    assert safeio.last_resort_slack() == 8 * 2**20
    _mem(monkeypatch, (1 * GB, None), 12 * GB, 16 * GB)  # usage unknown: cannot tell, same as available_ram_bytes (ignores it)
    assert safeio.last_resort_slack() == int(16 * GB * 0.03)


def test_slack_non_linux_ignores_cgroup(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(hw, "cgroup_memory", lambda: (1 * GB, 0))
    monkeypatch.setattr(hw, "total_ram_bytes", lambda: 1 * GB)
    assert safeio.last_resort_slack() == 64 * 2**20


# ---- 2. resume advice for .best.weights*.pt
def _fake_resumable(monkeypatch, good: set[Path]):
    monkeypatch.setattr(train_torch, "_resumable_or_unknown", lambda p: Path(p) in good)


def test_resume_advice_best_weights_points_to_user_best_file(monkeypatch, tmp_path):
    _fake_resumable(monkeypatch, {tmp_path / "x.best.pt"})  # user saved to x.best.pt
    err = train_torch.ResumeStateMissingError(tmp_path / "x.best.weights.pt")
    assert train_torch.ResumeStateMissingError(tmp_path / "x.best.weights.pt")._real_resumable() == tmp_path / "x.best.pt"
    assert f"{tmp_path / 'x.best.pt'} " in err.message


def test_resume_advice_best_weights_falls_back_to_base_checkpoint(monkeypatch, tmp_path):
    _fake_resumable(monkeypatch, {tmp_path / "x.pt"})
    for name in ("x.best.weights.pt", "x.best.weights.1.pt"):
        assert train_torch.ResumeStateMissingError(tmp_path / name)._real_resumable() == tmp_path / "x.pt"


def test_resume_advice_unchanged_cases(monkeypatch, tmp_path):
    _fake_resumable(monkeypatch, {tmp_path / "x.pt"})
    assert train_torch.ResumeStateMissingError(tmp_path / "x.weights.pt")._real_resumable() == tmp_path / "x.pt"
    assert train_torch.ResumeStateMissingError(tmp_path / "x.best.pt")._real_resumable() == tmp_path / "x.pt"
    _fake_resumable(monkeypatch, set())
    assert train_torch.ResumeStateMissingError(tmp_path / "x.best.weights.pt")._real_resumable() is None


# ---- 3. Windows rename hint
@pytest.fixture
def colab(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO_ROOT / "colab"))
    import pretrain_colab

    return pretrain_colab


def test_rename_hint_posix_unchanged(colab, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    assert colab.rename_hint("/a b/x.pt", "/a b/x.pt.bak") == "mv '/a b/x.pt' '/a b/x.pt.bak'"
    assert colab.rename_hint(PurePosixPath("/a/x.pt"), PurePosixPath("/a/x.pt.bak")) == "mv /a/x.pt /a/x.pt.bak"


def test_rename_hint_windows_uses_move_with_double_quotes(colab, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    got = colab.rename_hint("C:\\my dir\\x.pt", "C:\\my dir\\x.pt.bak")
    assert got == 'move "C:\\my dir\\x.pt" "C:\\my dir\\x.pt.bak"' and "'" not in got
    assert colab.rename_hint('a"b.pt', "c.pt") == 'move "a""b.pt" "c.pt"'


def test_warn_fresh_overwrites_prints_hint(colab, monkeypatch, tmp_path, capsys):
    ck = tmp_path / "a b.pt"
    ck.write_bytes(b"x")
    monkeypatch.setattr(sys, "platform", "linux")
    colab.warn_fresh_overwrites(ck)
    assert f"  mv '{ck}' '{ck}.bak'" in capsys.readouterr().out


# ---- 4. checkpoint peeks: mmap everywhere, released, and out-of-memory never means "not resumable"
@pytest.mark.parametrize("plat", ["win32", "linux", "darwin"])
def test_checkpoint_peeks_always_use_mmap_and_release(monkeypatch, tmp_path, plat):
    f = tmp_path / "c.pt"
    f.write_bytes(b"x")
    seen = []

    def fake_load(path, **kw):
        seen.append(kw.get("mmap"))
        return {"optimizer": {"s": 1}, "train_state": {}}

    monkeypatch.setattr(torch, "load", fake_load)
    monkeypatch.setattr(sys, "platform", plat)
    assert train_torch.has_resumable_state(f) is True
    assert train_torch.is_our_weights_only(f) is False
    assert seen == [True, True]


@pytest.mark.parametrize("exc", [MemoryError(), RuntimeError("[enforce fail] DefaultCPUAllocator: not enough memory"), RuntimeError("CUDA out of memory")])
def test_peek_oom_is_unknown_not_unresumable(monkeypatch, tmp_path, exc):
    f = tmp_path / "c.pt"
    f.write_bytes(b"x")
    calls = []

    def boom(path, **kw):
        calls.append(kw.get("mmap"))
        raise exc

    monkeypatch.setattr(torch, "load", boom)
    assert train_torch.has_resumable_state(f) is False  # default for informational callers
    assert train_torch.has_resumable_state(f, on_oom=True) is True
    assert train_torch.is_our_weights_only(f) is False  # never claims a file is ours, so it is never overwritten
    assert set(calls) == {True}  # no second, un-mapped (RAM hungry) attempt after an OOM


def test_unreadable_file_is_still_not_resumable(monkeypatch, tmp_path):
    f = tmp_path / "c.pt"
    f.write_bytes(b"not a checkpoint")
    assert train_torch.has_resumable_state(f, on_oom=True) is False


def test_final_save_keeps_existing_file_when_peek_runs_out_of_memory(monkeypatch, tmp_path):
    path = tmp_path / "x.pt"
    path.write_bytes(b"user resumable file")
    cfg_model = train_torch.ModernGPT(train_torch.build_config(preset="micro", vocab_size=300))
    opt = torch.optim.AdamW(cfg_model.parameters())
    saves = []

    def fake_save(p, *a, optimizer=None, final=False, **kw):
        saves.append((Path(p), optimizer is None))
        if optimizer is not None:
            raise train_torch.CheckpointDiskError("disk full", p, 10, 100)
        return Path(p)

    def oom_load(p, **kw):
        raise MemoryError()

    class W:
        save = staticmethod(fake_save)

    monkeypatch.setattr(torch, "load", oom_load)
    out, weights_only = train_torch.save_final_checkpoint(path, None, None, cfg_model, opt, {}, writer=W)
    assert weights_only and out != path and out == train_torch.weights_only_path(path)
    assert path.read_bytes() == b"user resumable file"  # not replaced by the weights-only file


# ---- 5a. apple gate needs Apple silicon
def _dev(ram, cpus, accel, machine):
    return tiers.DeviceInfo(int(ram * GB), cpus, accel, None, machine)


def test_intel_mac_with_metal_gpu_is_not_mid(monkeypatch):
    monkeypatch.setattr(tiers, "_cpu_fast_bf16", lambda: True)
    assert tiers.resolve_tier("auto", dev=_dev(8, 2, "mps", "x86_64"), verbose=False).name == "low"
    for m in ("arm64", "aarch64", "ARM64"):
        assert tiers.resolve_tier("auto", dev=_dev(8, 2, "mps", m), verbose=False).name == "mid"
    assert tiers.resolve_tier("auto", dev=_dev(16, 8, "mps", "x86_64"), verbose=False).name == "high"  # 8 cores pass on their own (high is CPU-only now)


def test_probe_device_reports_machine(monkeypatch):
    monkeypatch.setattr(tiers.platform, "machine", lambda: "arm64")
    assert tiers.probe_device().machine == "arm64"


# ---- 5b. TIER_NOTE below the minimum
def test_auto_below_minimum_prints_one_note_and_does_not_refuse(capsys):
    prof = tiers.resolve_tier("auto", dev=tiers.DeviceInfo(int(0.3 * GB), 1, "cpu"))
    assert prof.name == "low"
    out = capsys.readouterr().out
    notes = [ln for ln in out.splitlines() if ln.startswith("TIER_NOTE=")]
    assert out.startswith("TIER=low (auto:") and len(notes) == 1 and "below the minimum recommended for low" in notes[0] and "0.29 GiB" in notes[0]


@pytest.mark.parametrize("d", [tiers.DeviceInfo(1 * GB, 1, "cpu"), tiers.DeviceInfo(None, 1, "cpu"), tiers.DeviceInfo(16 * GB, 8, "cpu")])
def test_auto_no_note_on_normal_machines(d, capsys):
    tiers.resolve_tier("auto", dev=d)
    assert "TIER_NOTE" not in capsys.readouterr().out


def test_explicit_low_prints_no_note(capsys):
    tiers.resolve_tier("low")
    assert "TIER_NOTE" not in capsys.readouterr().out


class _EP:
    def __init__(self, name, obj):
        self.name, self._obj = name, obj

    def load(self):
        return self._obj


def test_auto_warns_when_lowest_tier_gate_is_raised(monkeypatch, capsys):
    # plugins cannot replace `low`, so this defensive path is only reachable by raising the lowest tier's gate directly
    monkeypatch.setitem(tiers.CORE_PROFILES, "low", replace(tiers.CORE_PROFILES["low"], min_ram_gb=4.0))
    prof = tiers.resolve_tier("auto", dev=tiers.DeviceInfo(2 * GB, 1, "cpu"))
    assert prof.name == "low"
    out = capsys.readouterr().out
    assert out.count("TIER_NOTE=") == 1 and "does not meet the low tier's minimum" in out and "RAM 2.0 GiB < 4 GiB" in out


# ---- 5c. registry cache
def test_registry_messages_print_once_per_process(monkeypatch, capsys):
    bad = _EP("broken", RuntimeError("boom"))
    bad.load = lambda: (_ for _ in ()).throw(RuntimeError("boom"))
    mid = replace(tiers.CORE_PROFILES["mid"], note="pro mid")
    eps = [bad, _EP("pro", [mid])]
    monkeypatch.setattr(tiers, "_iter_entry_points", lambda: eps)
    for _ in range(3):
        assert tiers.get_profiles()["mid"].note == "pro mid"
        tiers.get_resource("nothing")
    err = capsys.readouterr().err
    assert err.count("TIER_PLUGIN_SKIPPED=broken") == 1 and err.count("TIER_OVERRIDDEN=mid by pro") == 1
    tiers.reset_registry_cache()
    tiers.get_profiles()
    err = capsys.readouterr().err
    assert err.count("TIER_PLUGIN_SKIPPED=broken") == 1 and err.count("TIER_OVERRIDDEN=mid by pro") == 1


def test_registry_cache_returns_copies_and_follows_entry_point_changes(monkeypatch):
    p = tiers.get_profiles()
    p.pop("low")
    assert "low" in tiers.get_profiles()  # a caller mutating its copy cannot poison the cache
    extra = replace(tiers.CORE_PROFILES["low"], name="extra", rank=-5)
    monkeypatch.setattr(tiers, "_iter_entry_points", lambda: [_EP("later", [extra])])
    assert "extra" in tiers.get_profiles()  # a different entry-point set is a different cache key


def test_registry_cache_survives_id_reuse_of_freed_entry_points(monkeypatch):
    """Entry points without `.value` used to be keyed by id(); a freed object's id is reused, giving a stale hit."""
    import gc

    for i in range(40):
        prof = replace(tiers.CORE_PROFILES["mid"], note=f"note {i}")
        monkeypatch.setattr(tiers, "_iter_entry_points", lambda prof=prof: [_EP("pro", [prof])])
        assert tiers.get_profiles()["mid"].note == f"note {i}"
        gc.collect()


def test_registry_cache_notices_core_profile_patch(monkeypatch):
    monkeypatch.setattr(tiers, "_iter_entry_points", lambda: [])
    assert tiers.get_profiles()["mid"].note == tiers.CORE_PROFILES["mid"].note
    monkeypatch.setitem(tiers.CORE_PROFILES, "mid", replace(tiers.CORE_PROFILES["mid"], note="patched"))
    assert tiers.get_profiles()["mid"].note == "patched"


def test_registry_resources_are_deep_copied(monkeypatch):
    monkeypatch.setattr(tiers, "_iter_entry_points", lambda: [_EP("p", {"resources": {"data": {"k": [1]}}})])
    tiers.get_resource("data")["k"].append(2)
    assert tiers.get_resource("data") == {"k": [1]}


def test_below_minimum_note_with_plugin_tier_under_low(monkeypatch, capsys):
    under = replace(tiers.CORE_PROFILES["low"], name="under", rank=-1)
    monkeypatch.setattr(tiers, "_iter_entry_points", lambda: [_EP("p", [under])])
    assert tiers.resolve_tier("auto", dev=tiers.DeviceInfo(int(0.3 * GB), 1, "cpu")).name == "low"
    out = capsys.readouterr().out
    assert out.count("TIER_NOTE=") == 1 and "2 GB recommended" in out and "under 1 GiB" in out


def test_peek_mmap_enomem_message_is_oom(monkeypatch, tmp_path):
    f = tmp_path / "c.pt"
    f.write_bytes(b"x")
    calls = []

    def boom(path, **kw):
        calls.append(kw.get("mmap"))
        raise RuntimeError("unable to mmap 600000000 bytes from file <c.pt>: Cannot allocate memory (12)")

    monkeypatch.setattr(torch, "load", boom)
    assert train_torch.has_resumable_state(f, on_oom=True) is True
    assert train_torch.has_resumable_state(f) is False
    assert calls == [True, True]  # one mapped attempt each, never a plain full read


def test_resume_error_says_unverified_when_candidate_oom(monkeypatch, tmp_path):
    (tmp_path / "x.pt").write_bytes(b"x")

    def boom(path, **kw):
        raise MemoryError()

    monkeypatch.setattr(torch, "load", boom)
    err = train_torch.ResumeStateMissingError(tmp_path / "x.weights.pt")
    assert err.unverified and "확인하지 못했습니다" in err.message and "Could not check" in err.message
    assert "No resumable full checkpoint was found" not in err.message
    plain = train_torch.ResumeStateMissingError(tmp_path / "nothing.weights.pt")
    assert not plain.unverified and "No resumable full checkpoint was found" in plain.message


def test_copy_resources_copies_per_key(monkeypatch):
    import threading

    lock = threading.Lock()
    monkeypatch.setattr(tiers, "_iter_entry_points", lambda: [_EP("p", {"resources": {"lock": lock, "items": [1]}})])
    got = tiers.get_resource("items")
    got.append(2)
    assert tiers.get_resource("items") == [1]  # the list is still copied although the lock is not copyable
    assert tiers.get_resource("lock") is lock


def test_note_ram_text_not_contradictory_just_below_1gib(capsys):
    tiers.resolve_tier("auto", dev=tiers.DeviceInfo(GB - 1, 1, "cpu"))
    note = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("TIER_NOTE=")][0]
    assert "RAM 0.99 GiB is below" in note and "under 1 GiB" in note  # rounded down, never "1.00 ... under 1 GiB"
