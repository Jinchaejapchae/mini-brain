"""Low-spec robustness: network retry, disk-full safety, RAM pre-flight, compact data prep, small CLI guards."""

from __future__ import annotations

import copy
import errno
import io
import json
import subprocess
import sys
import urllib.error
from pathlib import Path

import pytest
import torch

from minibrain import data_prep, grpo_torch, hw, mem_plan, safeio, sft_torch, train_torch
from minibrain.bpe import ByteBPETokenizer
from minibrain.config import build_config
from minibrain.data import encode_stream
from minibrain.model_torch import ModernGPT


# ----------------------------------------------------------------------------------------------- helpers
def _tiny_data(tmp_path: Path, name: str = "data") -> Path:
    out = tmp_path / name
    data_prep.prepare_dataset(out, dataset="starter", vocab_size=300)
    return out


def _train(tmp_path: Path, **kw):
    d = _tiny_data(tmp_path)
    args = dict(data_dir=d, preset="micro", steps=6, batch_size=4, device_str="cpu", amp="none")
    args.update(kw)
    return train_torch.run_training_torch(**args)


def _wiki_payload(n: int = 3) -> bytes:
    pages = {str(i): {"extract": f"이것은 위키 문서 번호 {i} 의 충분히 긴 소개 문장입니다 abc {i}.\n두 번째 줄도 충분히 길게 써 둡니다 {i} xyz."} for i in range(n)}
    return json.dumps({"query": {"pages": pages}}).encode()


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _http_error(code: int, retry_after: str | None = None) -> urllib.error.HTTPError:
    hdrs = {"Retry-After": retry_after} if retry_after else {}
    import email.message

    m = email.message.Message()
    for k, v in hdrs.items():
        m[k] = v
    return urllib.error.HTTPError("http://x", code, "Too Many Requests" if code == 429 else "Err", m, None)


# ----------------------------------------------------------------------------------------------- hw
def test_hw_probes_return_sane_values():
    assert hw.usable_cpu_count() >= 1
    avail, total = hw.available_ram_bytes(), hw.total_ram_bytes()
    assert avail is None or avail > 0
    assert total is None or total >= (avail or 0) or avail is None
    assert hw.free_disk_bytes("/definitely/not/here/at/all") is not None  # walks up to an existing parent
    assert hw.accelerator() in ("cpu", "cuda", "mps")
    assert hw._meminfo_kb("MemAvailable", "MemTotal: 10 kB\nMemAvailable:   2048 kB\n") == 2048


def test_hw_cgroup_v2_and_v1_limits(tmp_path, monkeypatch):
    v2 = tmp_path / "v2"
    v2.mkdir()
    (v2 / "memory.max").write_text(str(512 * 1024 * 1024))
    (v2 / "memory.current").write_text(str(100 * 1024 * 1024))
    (v2 / "memory.stat").write_text("inactive_file 0\nactive_file 0\n")
    monkeypatch.setattr(hw, "_cgroup_dirs", lambda *a, **k: [("v2", str(v2))])
    assert hw.cgroup_memory() == (512 * 1024 * 1024, 100 * 1024 * 1024)
    if sys.platform.startswith("linux"):
        assert hw.available_ram_bytes() <= 412 * 1024 * 1024
    (v2 / "memory.max").write_text("max")
    assert hw.cgroup_memory() == (None, None)
    v1 = tmp_path / "v1"
    v1.mkdir()
    (v1 / "memory.limit_in_bytes").write_text(str(256 * 1024 * 1024))
    (v1 / "memory.usage_in_bytes").write_text(str(56 * 1024 * 1024))
    monkeypatch.setattr(hw, "_cgroup_dirs", lambda *a, **k: [("v1", str(v1))])
    assert hw.cgroup_memory() == (256 * 1024 * 1024, 56 * 1024 * 1024)


# ----------------------------------------------------------------------------------------------- network
def test_wiki_429_retry_after_then_success(monkeypatch):
    calls: list[int] = []
    slept: list[float] = []

    def fake_urlopen(req, timeout=0):
        calls.append(1)
        if len(calls) == 1:
            raise _http_error(429, "12")
        return _Resp(_wiki_payload())

    monkeypatch.setattr(data_prep.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(data_prep, "_sleep", slept.append)
    docs = data_prep.fetch_wikipedia_docs(target_articles=2, min_docs=1)
    assert len(docs) >= 4 and len(calls) == 2
    assert slept and 12 <= slept[0] <= data_prep.WIKI_RETRY_CAP_SEC  # Retry-After honoured, capped


def test_wiki_retry_after_is_capped(monkeypatch):
    slept: list[float] = []
    n = [0]

    def fake_urlopen(req, timeout=0):
        n[0] += 1
        if n[0] == 1:
            raise _http_error(503, "3600")
        return _Resp(_wiki_payload())

    monkeypatch.setattr(data_prep.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(data_prep, "_sleep", slept.append)
    data_prep.fetch_wikipedia_docs(target_articles=1, min_docs=1)
    assert slept[0] <= data_prep.WIKI_RETRY_CAP_SEC


def test_wiki_backoff_for_timeouts_and_urlerror(monkeypatch):
    seq = [urllib.error.URLError("dns"), TimeoutError("slow"), None]
    slept: list[float] = []

    def fake_urlopen(req, timeout=0):
        e = seq.pop(0)
        if e is not None:
            raise e
        return _Resp(_wiki_payload())

    monkeypatch.setattr(data_prep.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(data_prep, "_sleep", slept.append)
    assert data_prep.fetch_wikipedia_docs(target_articles=1, min_docs=1)
    assert slept[1] > slept[0] * 1.2 or slept[1] >= data_prep.WIKI_BACKOFF_BASE_SEC * 2  # exponential growth


def test_wiki_gives_up_with_clean_message(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(data_prep.urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(_http_error(429)))
    monkeypatch.setattr(data_prep, "_sleep", lambda s: None)
    with pytest.raises(data_prep.DataFetchError) as ei:
        data_prep.fetch_wikipedia_docs(target_articles=5)
    msg = ei.value.message
    assert "--dataset starter" in msg and "--dataset local --corpus" in msg and "[오류]" in msg and "[ERROR]" in msg
    rc = data_prep.main(["--dataset", "wiki-ko", "--out", str(tmp_path / "w")])
    cap = capsys.readouterr()
    assert rc == data_prep.EXIT_NETWORK and "Traceback" not in cap.err + cap.out
    assert not (tmp_path / "w" / "meta.json").exists()


def test_wiki_keeps_partial_docs_with_warning(monkeypatch, capsys):
    n = [0]

    def fake_urlopen(req, timeout=0):
        n[0] += 1
        if n[0] <= 2:
            return _Resp(_wiki_payload(6))
        raise _http_error(429)

    monkeypatch.setattr(data_prep.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(data_prep, "_sleep", lambda s: None)
    docs = data_prep.fetch_wikipedia_docs(target_articles=500, min_docs=10)
    assert len(docs) >= 10
    assert "WARNING" in capsys.readouterr().err


def test_wiki_non_retryable_status_fails_fast(monkeypatch):
    calls = [0]

    def fake_urlopen(req, timeout=0):
        calls[0] += 1
        raise _http_error(403)

    monkeypatch.setattr(data_prep.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(data_prep, "_sleep", lambda s: None)
    with pytest.raises(data_prep.DataFetchError):
        data_prep.fetch_wikipedia_docs(target_articles=1)
    assert calls[0] == 1


# ----------------------------------------------------------------------------------------------- disk: checkpoints
def _payload():
    return {"weights": {"w": torch.randn(64, 64)}, "config": {"a": 1}}


def test_atomic_save_short_write_keeps_old_and_cleans_tmp(tmp_path, monkeypatch):
    out = tmp_path / "pre.pt"
    safeio.atomic_torch_save(_payload(), out)
    good = out.read_bytes()

    def bad_save(obj, path, *a, **k):
        Path(path).write_bytes(b"partial")
        raise RuntimeError("[enforce fail at inline_container.cc:671] unexpected pos 123 vs 99")

    monkeypatch.setattr(torch, "save", bad_save)
    with pytest.raises(safeio.CheckpointDiskError):
        safeio.atomic_torch_save(_payload(), out)
    assert out.read_bytes() == good
    assert not (tmp_path / "pre.pt.tmp").exists()


def test_atomic_save_enospc_oserror_and_precheck(tmp_path, monkeypatch):
    out = tmp_path / "c.pt"

    def enospc(obj, path, *a, **k):
        Path(path).write_bytes(b"x")
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(torch, "save", enospc)
    with pytest.raises(safeio.CheckpointDiskError) as ei:
        safeio.atomic_torch_save(_payload(), out, final=True)
    assert not out.exists() and not (tmp_path / "c.pt.tmp").exists()
    assert "[오류]" in ei.value.message and "[ERROR]" in ei.value.message and "pre-check" not in ei.value.message
    # pre-check: no write attempted at all when free space is below the estimate
    called = []
    monkeypatch.setattr(torch, "save", lambda *a, **k: called.append(1))
    monkeypatch.setattr(hw, "free_disk_bytes", lambda p: 10)
    with pytest.raises(safeio.CheckpointDiskError) as ei2:
        safeio.atomic_torch_save(_payload(), out)
    assert not called and "CHECKPOINT_SKIPPED_DISK" in ei2.value.message


def test_stale_tmp_is_removed_before_save(tmp_path):
    out = tmp_path / "s.pt"
    (tmp_path / "s.pt.tmp").write_bytes(b"junk" * 100)
    safeio.atomic_torch_save(_payload(), out)
    assert out.exists() and not (tmp_path / "s.pt.tmp").exists()


def test_periodic_save_skipped_training_continues(tmp_path, monkeypatch, capsys):
    real_save = torch.save
    state = {"n": 0}

    def flaky(obj, path, *a, **k):
        state["n"] += 1
        if state["n"] >= 2:  # first periodic save works, later ones hit a full disk
            Path(path).write_bytes(b"partial")
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_save(obj, path, *a, **k)

    save = tmp_path / "runs" / "pre.pt"
    monkeypatch.setattr(torch, "save", flaky)
    res = _train(tmp_path, steps=9, save_path=save, save_every=3, verbose=True)
    assert res["steps_run"] == 9
    cap = capsys.readouterr()
    assert "CHECKPOINT_SKIPPED_DISK=" in cap.out
    assert save.exists() and not list(save.parent.glob("*.tmp"))
    monkeypatch.setattr(torch, "save", real_save)
    assert torch.load(save, weights_only=True)["weights"]  # the earlier checkpoint is intact


def test_final_save_failure_exits_28_without_traceback(tmp_path, monkeypatch, capsys):
    d = _tiny_data(tmp_path)

    def enospc(obj, path, *a, **k):
        Path(path).write_bytes(b"x")
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(torch, "save", enospc)
    save = tmp_path / "out" / "final.pt"
    with pytest.raises(SystemExit) as ei:
        train_torch.main(["--data-dir", str(d), "--steps", "2", "--device", "cpu", "--amp", "none", "--samples", "0", "--save", str(save)])
    assert ei.value.code == safeio.EXIT_DISK_FULL == 28
    cap = capsys.readouterr()
    assert str(save) in cap.err and "Traceback" not in cap.err + cap.out
    assert not list(save.parent.glob("*.tmp"))


def test_drive_writer_cleans_stage_on_disk_error(tmp_path, monkeypatch):
    monkeypatch.setattr(train_torch, "DRIVE_PREFIX", str(tmp_path / "drive") + "/")
    monkeypatch.setenv("MINIBRAIN_STAGE_DIR", str(tmp_path / "stage"))
    monkeypatch.setattr(torch, "save", lambda *a, **k: (_ for _ in ()).throw(OSError(errno.ENOSPC, "full")))
    cfg = build_config("micro", 300)
    tok = ByteBPETokenizer.train("hello world " * 50, vocab_size=300)
    model = ModernGPT(cfg)
    w = train_torch.AsyncCheckpointWriter()
    (tmp_path / "drive").mkdir()
    with pytest.raises(safeio.CheckpointDiskError):
        w.save(tmp_path / "drive" / "a.pt", cfg, tok, model)
    assert not list((tmp_path / "stage").glob("*"))


# ----------------------------------------------------------------------------------------------- disk: data cache
def test_cache_rebuild_failure_keeps_old_cache_consistent(tmp_path, monkeypatch):
    out = tmp_path / "c"
    data_prep.prepare_dataset(out, dataset="starter", vocab_size=300)
    before = {f: (out / f).read_bytes() for f in ("train.bin", "val.bin", "bpe.json", "meta.json")}
    orig = data_prep._write_u32

    def failing(path, ids):
        if path.name == "val.bin":
            raise OSError(errno.ENOSPC, "No space left on device")
        return orig(path, ids)

    monkeypatch.setattr(data_prep, "_write_u32", failing)
    with pytest.raises(data_prep.DiskFullError) as ei:
        data_prep.prepare_dataset(out, dataset="starter", vocab_size=400)
    assert "[오류]" in ei.value.message and "[ERROR]" in ei.value.message
    assert {f: (out / f).read_bytes() for f in before} == before
    assert not [p for p in out.iterdir() if p.name.startswith(".build")]


def test_cache_precheck_and_cli_exit_code(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(hw, "free_disk_bytes", lambda p: 100)
    rc = data_prep.main(["--dataset", "starter", "--out", str(tmp_path / "d")])
    cap = capsys.readouterr()
    assert rc == safeio.EXIT_DISK_FULL and "Traceback" not in cap.err and "[ERROR]" in cap.err
    assert not (tmp_path / "d" / "meta.json").exists()


def test_publish_removes_old_meta_first(tmp_path):
    out, build = tmp_path / "o", tmp_path / "o" / ".b"
    build.mkdir(parents=True)
    (out / "meta.json").write_text("old")
    (out / "train.bin").write_bytes(b"old")
    for n in ("raw_corpus.txt", "bpe.json", "train.bin", "val.bin", "meta.json"):
        (build / n).write_text("new")
    order: list[str] = []
    real = safeio.os.replace
    safeio.os.replace = lambda a, b: (order.append(Path(b).name), real(a, b))[1]
    try:
        safeio.publish_cache_dir(build, out)
    finally:
        safeio.os.replace = real
    assert order[-1] == "meta.json" and (out / "meta.json").read_text() == "new"


# ----------------------------------------------------------------------------------------------- data prep memory
def test_compact_stream_matches_legacy_and_disk_format(tmp_path):
    docs = ["안녕하세요 반갑습니다 mini brain", "hello world, hello tokens", "세 번째 문서 입니다 12345"] * 5
    tok = ByteBPETokenizer.train("\n".join(docs), vocab_size=300)
    ids, nbytes = encode_stream(docs, tok)
    arr, nb2 = data_prep._encode_stream_compact(docs, tok)
    assert list(arr) == ids and nb2 == nbytes
    p = tmp_path / "x.bin"
    data_prep._write_u32(p, arr)
    import struct

    assert p.read_bytes() == struct.pack(f"<{len(ids)}I", *ids)
    p2 = tmp_path / "y.bin"
    data_prep._write_u32(p2, ids)  # list input still works
    assert p2.read_bytes() == p.read_bytes()
    data_prep._write_u32(tmp_path / "e.bin", [])
    assert (tmp_path / "e.bin").read_bytes() == b""


def test_bpe_auto_cap_only_above_threshold(tmp_path, monkeypatch):
    small = tmp_path / "s"
    info = data_prep.prepare_dataset(small, dataset="starter", vocab_size=300)
    meta = json.loads((small / "meta.json").read_text())
    assert "bpe_auto_capped" not in meta and meta["bpe_sample_bytes"] == 0 and info["bpe_sample_bytes"] == 0

    monkeypatch.setattr(data_prep, "BPE_AUTO_CAP_THRESHOLD_BYTES", 1000)
    monkeypatch.setattr(data_prep, "BPE_AUTO_CAP_BYTES", 600)
    big = tmp_path / "b"
    data_prep.prepare_dataset(big, dataset="starter", vocab_size=300)
    m2 = json.loads((big / "meta.json").read_text())
    assert m2["bpe_auto_capped"] is True and m2["bpe_sample_bytes_effective"] == 600 and m2["bpe_sample_bytes"] == 0
    # the cap equals an explicit --bpe-sample-bytes 600 run (same deterministic sample)
    monkeypatch.setattr(data_prep, "BPE_AUTO_CAP_THRESHOLD_BYTES", 10**12)
    explicit = tmp_path / "e"
    data_prep.prepare_dataset(explicit, dataset="starter", vocab_size=300, bpe_sample_bytes=600)
    assert (big / "bpe.json").read_bytes() == (explicit / "bpe.json").read_bytes()


# ----------------------------------------------------------------------------------------------- memory plan
def _cfg(preset="micro", vocab=300):
    cfg = build_config(preset, vocab)
    return cfg, mem_plan.count_params_meta(cfg)


def test_plan_unchanged_when_memory_is_sufficient(capsys):
    cfg, p = _cfg()
    plan = mem_plan.plan_batch(cfg, p, 8, 2, 32, avail_bytes=8 << 30)
    assert (plan.batch, plan.grad_accum, plan.eval_batch, plan.changed) == (8, 2, 32, False)
    assert capsys.readouterr().out == ""
    unknown = mem_plan.plan_batch(cfg, p, 8, 2, 32, avail_bytes=None)  # may probe the real machine; must not shrink here
    assert unknown.batch == 8


def test_plan_reduces_batch_keeps_effective_batch():
    cfg, p = _cfg("small", 1024)
    need8 = mem_plan.estimate_bytes(cfg, p, 8, 8)
    need1 = mem_plan.estimate_bytes(cfg, p, 1, 1)
    avail = (need1 + need8) // 2
    plan = mem_plan.plan_batch(cfg, p, 8, 1, 8, avail_bytes=avail, held_bytes=0)
    assert plan.changed and plan.batch < 8 and plan.batch * plan.grad_accum == 8
    assert "MEMORY_AUTO_BATCH=" in plan.note
    assert mem_plan.estimate_bytes(cfg, p, plan.batch, plan.eval_batch) <= avail
    plan2 = mem_plan.plan_batch(cfg, p, 6, 2, 0, avail_bytes=mem_plan.estimate_bytes(cfg, p, 3, 0), held_bytes=0)
    assert plan2.batch * plan2.grad_accum == 12


def test_plan_stops_before_allocating_and_suggests_presets():
    cfg, p = _cfg("base", 1024)
    with pytest.raises(mem_plan.MemoryPlanError) as ei:
        mem_plan.plan_batch(cfg, p, 4, 1, 4, avail_bytes=1 << 30, preset="base", held_bytes=0)
    m = ei.value.message
    assert "[메모리 부족 예상]" in m and "[Out of memory expected]" in m and "--preset" in m and "--skip-memory-check" in m
    assert "--preset nano" in m or "--preset micro" in m or "--preset small" in m
    assert ei.value.exit_code == mem_plan.EXIT_MEMORY == 12
    ok = mem_plan.plan_batch(cfg, p, 4, 1, 4, avail_bytes=1 << 30, skip=True)
    assert not ok.changed


def test_estimate_is_not_below_measured_calibration_points():
    # (preset, vocab, batch, eval_batch, measured MB: weights + max(train, eval + states)) from real VmHWM runs
    pts = [("micro", 512, 8, 32, 103), ("nano", 4096, 16, 32, 448), ("small", 8192, 4, 8, 1108), ("base", 1024, 2, 4, 2255)]
    for preset, v, b, eb, mb in pts:
        cfg, p = _cfg(preset, v)
        est = mem_plan.estimate_bytes(cfg, p, b, eb) / 2**20
        assert mb <= est <= mb * 1.6


def test_pretrain_auto_batch_runs_and_reports(tmp_path, monkeypatch, capsys):
    cfg, p = _cfg()
    avail = mem_plan.estimate_bytes(cfg, p, 1, 1) + 4 * p + (1 << 20)  # fits batch 1 only
    monkeypatch.setattr(mem_plan.hw, "available_ram_bytes", lambda: avail)
    res = _train(tmp_path, steps=4, batch_size=8, eval_batch_size=32, verbose=True)
    out = capsys.readouterr().out
    assert "MEMORY_AUTO_BATCH=" in out and "grad_accum=" in out
    assert res["steps_run"] == 4


def test_pretrain_stops_before_training_when_nothing_fits(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(mem_plan.hw, "available_ram_bytes", lambda: 1 << 20)
    d = _tiny_data(tmp_path)
    with pytest.raises(SystemExit) as ei:
        train_torch.main(["--data-dir", str(d), "--steps", "2", "--device", "cpu", "--amp", "none", "--samples", "0"])
    assert ei.value.code == 12
    cap = capsys.readouterr()
    assert "Traceback" not in cap.err and "[메모리 부족 예상]" in cap.err
    train_torch.main(["--data-dir", str(d), "--steps", "1", "--device", "cpu", "--amp", "none", "--samples", "0", "--skip-memory-check"])


def test_runtime_oom_halves_batch_and_retries(tmp_path, monkeypatch, capsys):
    real_forward = ModernGPT.forward
    state = {"raised": 0}

    def oom_forward(self, idx, targets=None):
        if targets is not None and idx.shape[0] > 2 and state["raised"] < 1:
            state["raised"] += 1
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return real_forward(self, idx, targets)

    monkeypatch.setattr(ModernGPT, "forward", oom_forward)
    res = _train(tmp_path, steps=3, batch_size=8, grad_accum=1, verbose=True)
    out = capsys.readouterr().out
    assert "MEMORY_OOM_RETRY=1/" in out and res["steps_run"] == 3
    assert res["final_train_state"]["step_idx"] == 3


def test_oom_classifier():
    assert mem_plan.is_oom_error(MemoryError())
    assert mem_plan.is_oom_error(RuntimeError("DefaultCPUAllocator: can't allocate memory: you tried to allocate 5 bytes"))
    assert mem_plan.is_oom_error(RuntimeError("CUDA out of memory"))
    assert not mem_plan.is_oom_error(RuntimeError("shape mismatch"))
    assert not mem_plan.is_oom_error(ValueError("out of memory"))


def test_oom_gives_up_cleanly_at_batch_one(tmp_path, monkeypatch):
    monkeypatch.setattr(ModernGPT, "forward", lambda self, idx, targets=None: (_ for _ in ()).throw(MemoryError()))
    with pytest.raises(MemoryError):
        _train(tmp_path, steps=2, batch_size=2, skip_memory_check=True)


# ----------------------------------------------------------------------------------------------- SFT / GRPO
def test_sft_too_few_examples_clear_error(tmp_path, capsys):
    f = tmp_path / "one.jsonl"
    f.write_text(json.dumps({"prompt": "1+1?", "response": "2"}) + "\n", encoding="utf-8")
    with pytest.raises(sft_torch.TooFewExamplesError) as ei:
        sft_torch.run_sft_torch(sft_data=f, steps=2, device_str="cpu", amp="none")
    assert "[오류]" in ei.value.message and "[ERROR]" in ei.value.message
    with pytest.raises(SystemExit) as se:
        sft_torch.main(["--sft-data", str(f), "--steps", "2", "--device", "cpu", "--amp", "none"])
    assert se.value.code == sft_torch.EXIT_BAD_DATA
    assert "Traceback" not in capsys.readouterr().err


def test_sft_microbatch_gradient_matches_full_batch():
    torch.manual_seed(0)
    cfg = build_config("micro", 300)
    model = ModernGPT(cfg)
    ex = [([5 + i, 6, 7, 8, 9 + i][: 3 + i % 3], [-100, 7, 8, 9, 10][: 3 + i % 3]) for i in range(6)]
    dev = torch.device("cpu")
    grads = {}
    for accum in (1, 3):
        model.zero_grad(set_to_none=True)
        sft_torch._sft_forward_backward(model, ex, 0, dev, None, None, accum)
        grads[accum] = [p.grad.clone() for p in model.parameters() if p.grad is not None]
    for a, b in zip(grads[1], grads[3]):
        assert torch.allclose(a, b, atol=1e-5, rtol=1e-4)


def test_grpo_chunked_update_matches_full_group():
    torch.manual_seed(1)
    cfg = build_config("micro", 300)
    m1 = ModernGPT(cfg)
    m2 = copy.deepcopy(m1)
    ref = copy.deepcopy(m1).eval()
    full_ids = torch.randint(0, 300, (4, 20))
    mask = torch.ones(4, 10)
    adv = torch.tensor([[1.0], [-1.0], [0.5], [-0.5]])
    res = []
    for m, chunk in ((m1, 4), (m2, 2)):
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        res.append(grpo_torch._grpo_update(m, ref, opt, cfg, full_ids, mask, adv, 10, chunk=chunk, ppo_epochs=2, clip_eps=0.2, kl_coef=0.04))
    assert res[0][0] == pytest.approx(res[1][0], abs=1e-4) and res[0][1] == pytest.approx(res[1][1], abs=1e-4)
    for a, b in zip(m1.parameters(), m2.parameters()):
        assert torch.allclose(a, b, atol=1e-5)


def test_grpo_preflight_counts_reference_model():
    cfg, p = _cfg("small", 1024)
    one = mem_plan.estimate_bytes(cfg, p, 4, 0)
    two = mem_plan.estimate_bytes(cfg, p, 4, 0, extra_param_copies=1)
    assert two - one >= int(4 * p)


# ----------------------------------------------------------------------------------------------- small guards
def test_amp_bf16_fp16_fall_back_to_fp32_on_cpu_with_note(capsys):
    for mode in ("bf16", "fp16"):
        assert train_torch.resolve_amp_dtype(mode, torch.device("cpu")) == (None, False)
        assert "NOTE" in capsys.readouterr().out
    assert train_torch.resolve_amp_dtype("auto", torch.device("cpu")) == (None, False)


def test_missing_numpy_gives_install_hint():
    code = "import sys; sys.modules['numpy'] = None; import minibrain.train_torch"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode != 0 and "pip install" in r.stderr and "Traceback" not in r.stderr


def test_checkpoint_loading_drops_weights_from_dict(tmp_path):
    res = _train(tmp_path, steps=2, save_path=tmp_path / "a.pt", save_every=1)
    ck = tmp_path / "a.pt"
    train_torch.save_torch_checkpoint(ck, res["config"], res["tokenizer"], res["model"], optimizer=res["optimizer"], train_state=res["final_train_state"])
    res2 = _train(tmp_path, steps=3, load_path=ck, resume=True)
    assert res2["total_steps"] == 3


# ----------------------------------------------------------------------------------------------- checker round 6
def test_grpo_oom_in_epoch_two_retries_only_that_epoch():
    torch.manual_seed(2)
    cfg = build_config("micro", 300)
    model = ModernGPT(cfg)
    ref = copy.deepcopy(model).eval()
    full_ids = torch.randint(0, 300, (4, 20))
    mask = torch.ones(4, 10)
    adv = torch.tensor([[1.0], [-1.0], [0.5], [-0.5]])
    steps = {"n": 0}
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    real_step = opt.step

    def counting_step(*a, **k):
        steps["n"] += 1
        return real_step(*a, **k)

    opt.step = counting_step  # type: ignore[method-assign]
    calls = {"no_grad": 0, "grad": 0}
    real_lp = grpo_torch._completion_token_logprobs

    def lp(m, ids, plen):
        if torch.is_grad_enabled() and m.training:
            calls["grad"] += 1
            if calls["grad"] == 2:  # first grad forward of PPO epoch 2
                raise RuntimeError("DefaultCPUAllocator: can't allocate memory")
        else:
            calls["no_grad"] += 1
        return real_lp(m, ids, plen)

    grpo_torch._completion_token_logprobs = lp  # type: ignore[assignment]
    try:
        state = grpo_torch._OomState(4, 4)
        grpo_torch._grpo_update(model, ref, opt, cfg, full_ids, mask, adv, 10, chunk=state, ppo_epochs=2, clip_eps=0.2, kl_coef=0.04)
    finally:
        grpo_torch._completion_token_logprobs = real_lp  # type: ignore[assignment]
    assert steps["n"] == 2  # one optimizer step per epoch, none applied twice
    assert calls["no_grad"] == 2  # logp_old and logp_ref computed once (old+ref), never redone after the retry
    assert state.chunk == 2 and state.retries == 1


def test_stale_build_dirs_are_swept_and_only_ours(tmp_path):
    out = tmp_path / "c"
    out.mkdir()
    dead = out / ".build-999999"  # no such process
    dead.mkdir()
    (dead / "train.bin").write_bytes(b"x" * 1000)
    other = [out / ".build-abc", out / ".buildx-5", out / "build-7", out / "keep"]
    for d in other:
        d.mkdir()
    alive = out / f".build-{__import__('os').getppid()}"
    alive.mkdir()
    data_prep.prepare_dataset(out, dataset="starter", vocab_size=300)
    assert not dead.exists()
    assert all(d.exists() for d in other) and alive.exists()  # exact pattern only, live PIDs kept
    old = alive.stat().st_mtime - 3 * 24 * 3600
    __import__("os").utime(alive, (old, old))
    assert alive in safeio.sweep_stale_builds(out) and not alive.exists()  # PID-reuse guard: very old dirs go too


def test_exit28_message_and_colab_clear_cache_mention_build_dirs(tmp_path, monkeypatch):
    out = tmp_path / "c"
    out.mkdir()
    live = out / f".build-{__import__('os').getppid()}"
    live.mkdir()
    msg = safeio.cache_disk_message(out, 10, 1000)
    assert str(live) in msg and "[ERROR]" in msg
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "colab"))
    import importlib

    pc = importlib.import_module("pretrain_colab")
    pc.clear_cache_files(out)
    assert not live.exists()


def test_wiki_incomplete_read_is_retried(monkeypatch):
    import http.client

    seq = [http.client.IncompleteRead(b"abc", 100), http.client.RemoteDisconnected("closed"), None]
    slept: list[float] = []

    def fake_urlopen(req, timeout=0):
        e = seq.pop(0)
        if e is not None:
            raise e
        return _Resp(_wiki_payload())

    monkeypatch.setattr(data_prep.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(data_prep, "_sleep", slept.append)
    assert data_prep.fetch_wikipedia_docs(target_articles=1, min_docs=1)
    assert len(slept) >= 2


def test_load_cached_dataset_incomplete_cache_message(tmp_path):
    d = _tiny_data(tmp_path)
    (d / "meta.json").unlink()
    with pytest.raises(data_prep.CacheIncompleteError) as ei:
        data_prep.load_cached_dataset(d)
    assert "meta.json" in str(ei.value) and "data_prep" in str(ei.value) and isinstance(ei.value, FileNotFoundError)
    with pytest.raises(SystemExit) as se:
        train_torch.main(["--data-dir", str(d), "--steps", "1", "--device", "cpu"])
    assert se.value.code == 2


def test_final_save_preflight_stops_before_training_when_nothing_fits(tmp_path, monkeypatch, capsys):
    d = _tiny_data(tmp_path)
    monkeypatch.setattr(hw, "free_disk_bytes", lambda p: 1000)
    with pytest.raises(SystemExit) as ei:
        train_torch.main(["--data-dir", str(d), "--steps", "3", "--device", "cpu", "--amp", "none", "--samples", "0", "--save", str(tmp_path / "o" / "m.pt")])
    cap = capsys.readouterr()
    assert ei.value.code == 28 and "STEPS_RUN" not in cap.out and "Traceback" not in cap.err


def test_final_save_preflight_tight_warns_and_falls_back_to_weights_only(tmp_path, monkeypatch, capsys):
    real_save = torch.save

    def picky(obj, path, *a, **k):  # the full checkpoint (with optimizer) never fits; weights-only does
        if isinstance(obj, dict) and obj.get("optimizer") is not None:
            Path(path).write_bytes(b"partial")
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_save(obj, path, *a, **k)

    d = _tiny_data(tmp_path)
    save = tmp_path / "o" / "m.pt"
    monkeypatch.setattr(torch, "save", picky)
    # tight: fits weights-only (~1.3 MB) + margin but not weights*3
    monkeypatch.setattr(safeio, "effective_free_bytes", lambda parent, ram=None: (3_000_000, False))
    rc = train_torch.main(["--data-dir", str(d), "--steps", "2", "--device", "cpu", "--amp", "none", "--samples", "0", "--save", str(save)])
    out = capsys.readouterr().out
    assert rc == 0 and "WARNING_FINAL_CHECKPOINT_TIGHT" in out and "CHECKPOINT_SAVED_WEIGHTS_ONLY" in out
    monkeypatch.setattr(torch, "save", real_save)
    ck = torch.load(save, weights_only=True)
    assert "optimizer" not in ck and ck["weights"]
    assert not list(save.parent.glob("*.tmp"))


def test_ram_backed_target_message_names_ram(tmp_path, monkeypatch):
    monkeypatch.setattr(hw, "is_ram_backed", lambda p: True)
    monkeypatch.setattr(hw, "available_ram_bytes", lambda: 2_000_000)
    monkeypatch.setattr(hw, "free_disk_bytes", lambda p: 10**12)
    with pytest.raises(safeio.CheckpointDiskError) as ei:
        safeio.atomic_torch_save(_payload(), tmp_path / "r.pt", final=True)
    assert "RAM(tmpfs)" in ei.value.message and "RAM" in ei.value.message and "tmpfs" in ei.value.message


def test_hw_mounts_octal_unescape(monkeypatch, tmp_path):
    mnt = tmp_path / "my disk"
    mnt.mkdir()
    esc = str(mnt).replace(" ", "\\040")
    monkeypatch.setattr(hw, "_read_text", lambda p: f"tmpfs {esc} tmpfs rw 0 0\n")
    assert hw.is_ram_backed(mnt / "sub")


def test_sft_chunk_without_supervised_tokens_is_skipped():
    torch.manual_seed(0)
    cfg = build_config("micro", 300)
    model = ModernGPT(cfg)
    ex = [([5, 6, 7], [-100, -100, -100]), ([5, 6, 7], [-100, -100, -100]), ([8, 9, 10], [-100, 11, 12]), ([8, 9, 10], [-100, 12, 13])]
    sft_torch._sft_forward_backward(model, ex, 0, torch.device("cpu"), None, None, 2)  # first chunk has 0 supervised tokens
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_estimate_covers_checker_measurements():
    for preset, v, b, eb, mb in [("micro", 512, 16, 32, 162), ("nano", 4096, 8, 32, 243), ("small", 1024, 4, 8, 991), ("small", 1024, 16, 8, 2796), ("base", 1024, 2, 4, 2335)]:
        cfg, p = _cfg(preset, v)
        assert mem_plan.estimate_bytes(cfg, p, b, eb) / 2**20 >= mb
