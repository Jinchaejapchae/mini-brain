"""Cache-key completeness, refuse rebuild-then-resume (+ --fresh), synthetic GRPO marker, dropout-free RL."""

from __future__ import annotations

import json
import os
import shlex
import sys
import types
from pathlib import Path

import pytest

from minibrain import data_prep, grpo_torch, sft_torch
from minibrain.posttrain_data import write_grpo_jsonl

REPO_ROOT = Path(__file__).resolve().parents[1]


def _mod(name: str):
    sys.path.insert(0, str(REPO_ROOT / "colab"))
    try:
        import importlib

        return importlib.import_module(name)
    finally:
        sys.path.pop(0)


def _fake_cache(d: Path, **meta) -> None:
    d.mkdir(parents=True, exist_ok=True)
    for n in ("train.bin", "val.bin", "bpe.json"):
        (d / n).write_bytes(b"old")
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


def _ns(**kw):
    base = dict(dataset="wiki-ko", hf_dataset=None, hf_config=None, hf_max_docs=20000, hf_split="train",
                hf_text_field="text", wiki_articles=600, corpus=None, bpe_sample_bytes=2097152, seed=42)
    base.update(kw)
    return types.SimpleNamespace(**base)


_WIKI = dict(dataset="wiki-ko", vocab_size=2048, vocab_size_requested=2048, bpe_sample_bytes=2097152, seed=42,
             wiki_articles=600)


# 1. cache key ------------------------------------------------------------------------------------------------------
def test_wiki_articles_mismatch_rebuilds_and_legacy_warns(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    pc = _mod("pretrain_colab")
    _fake_cache(tmp_path / "c", **_WIKI)
    assert pc.cache_rebuild_reason(tmp_path / "c", pc.data_request(_ns(), 2048)) is None
    r = pc.cache_rebuild_reason(tmp_path / "c", pc.data_request(_ns(wiki_articles=3000), 2048))
    assert r is not None and "wiki_articles" in r
    # legacy (no wiki_articles): reused, with a visible warning
    legacy = {k: v for k, v in _WIKI.items() if k != "wiki_articles"}
    _fake_cache(tmp_path / "l", **legacy)
    capsys.readouterr()
    assert pc.cache_rebuild_reason(tmp_path / "l", pc.data_request(_ns(wiki_articles=3000), 2048)) is None
    assert "CACHE_WARN" in capsys.readouterr().out
    _fake_cache(tmp_path / "n", **{**_WIKI, "wiki_articles": None})  # null == unknown as well
    assert pc.cache_rebuild_reason(tmp_path / "n", pc.data_request(_ns(), 2048)) is None


@pytest.mark.parametrize("field,val", [("hf_split", "validation"), ("hf_text_field", "body")])
def test_hf_split_and_text_field_in_key(tmp_path: Path, field: str, val: str) -> None:
    pc = _mod("pretrain_colab")
    meta = dict(dataset="hf", vocab_size=300, vocab_size_requested=300, bpe_sample_bytes=2097152, seed=42,
                hf_dataset="x/y", hf_config=None, hf_max_docs=20000, hf_split="train", hf_text_field="text")
    ns = _ns(dataset="hf", hf_dataset="x/y")
    _fake_cache(tmp_path / "ok", **meta)
    assert pc.cache_rebuild_reason(tmp_path / "ok", pc.data_request(ns, 300)) is None
    _fake_cache(tmp_path / "bad", **{**meta, field: val})
    assert field in pc.cache_rebuild_reason(tmp_path / "bad", pc.data_request(ns, 300))
    _fake_cache(tmp_path / "missing", **{k: v for k, v in meta.items() if k != field})
    assert f"meta_lacks_field {field}" == pc.cache_rebuild_reason(tmp_path / "missing", pc.data_request(ns, 300))


def test_local_corpus_identity_in_key(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    pc = _mod("pretrain_colab")
    corpus = tmp_path / "notes"
    corpus.mkdir()
    (corpus / "a.txt").write_text("첫 번째 줄입니다 충분히 길게\n" * 20, encoding="utf-8")
    ns = _ns(dataset="local", corpus=corpus)
    meta = dict(dataset="local", vocab_size=300, vocab_size_requested=300, bpe_sample_bytes=2097152, seed=42,
                corpus_id=data_prep.corpus_identity("local", corpus))
    _fake_cache(tmp_path / "c", **meta)
    assert pc.cache_rebuild_reason(tmp_path / "c", pc.data_request(ns, 300)) is None
    (corpus / "b.md").write_text("새 파일\n", encoding="utf-8")  # corpus grew
    assert "corpus_id" in pc.cache_rebuild_reason(tmp_path / "c", pc.data_request(ns, 300))
    (corpus / "b.md").unlink()
    other = tmp_path / "other"  # same content, different resolved path: identical identity, cache reused
    other.mkdir()
    (other / "a.txt").write_text((corpus / "a.txt").read_text(encoding="utf-8"), encoding="utf-8")
    assert pc.cache_rebuild_reason(tmp_path / "c", pc.data_request(_ns(dataset="local", corpus=other), 300)) is None
    legacy = {k: v for k, v in meta.items() if k != "corpus_id"}
    _fake_cache(tmp_path / "l", **legacy)
    capsys.readouterr()
    assert pc.cache_rebuild_reason(tmp_path / "l", pc.data_request(ns, 300)) is None
    assert "CACHE_WARN" in capsys.readouterr().out


def _write_corpus(root: Path) -> None:
    (root / "sub").mkdir(parents=True)
    (root / "a.txt").write_text("alpha line\n" * 50, encoding="utf-8")
    (root / "b.md").write_text("beta line\n" * 50, encoding="utf-8")


@pytest.mark.parametrize("dataset", ["local", "code"])
def test_corpus_identity_is_content_only(tmp_path: Path, dataset: str) -> None:
    one, two = tmp_path / "one", tmp_path / "two"
    for root in (one, two):
        _write_corpus(root)
        (root / "sub" / "c.py").write_text("x = 1\n", encoding="utf-8")
    os.utime(one / "b.md", ns=(1_000_000_000, 1_000_000_000))  # different mtimes, different absolute path
    os.utime(two / "b.md", ns=(9_000_000_000, 9_000_000_000))
    ida = data_prep.corpus_identity(dataset, one)
    assert ida == data_prep.corpus_identity(dataset, two)
    assert "sha256" in ida and ida["n_files"] >= 2
    (two / "b.md").write_bytes((two / "b.md").read_bytes().replace(b"beta", b"betb", 1))  # one byte, same size
    assert data_prep.corpus_identity(dataset, two)["sha256"] != ida["sha256"]
    assert data_prep.corpus_identity(dataset, two)["total_size"] == ida["total_size"]


def test_corpus_identity_non_utf8_filename(tmp_path: Path) -> None:
    _write_corpus(tmp_path / "c")
    try:
        bad = Path(os.fsdecode(os.fsencode(tmp_path / "c") + b"/\xff.md"))
        bad.write_text("odd name\n", encoding="utf-8")
    except (OSError, UnicodeError):
        pytest.skip("filesystem does not allow non-UTF-8 file names")
    ident = data_prep.corpus_identity("local", tmp_path / "c")
    assert ident["n_files"] == 3 and len(ident["sha256"]) == 64


def test_pr12_format_corpus_id_warns_and_reuses(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    pc = _mod("pretrain_colab")
    corpus = tmp_path / "notes"
    _write_corpus(corpus)
    old_id = {"path": str(corpus.resolve()), "n_files": 2, "total_size": 1, "newest_mtime_ns": 5}
    _fake_cache(tmp_path / "c", dataset="local", vocab_size=300, vocab_size_requested=300, bpe_sample_bytes=2097152,
                seed=42, corpus_id=old_id)
    capsys.readouterr()
    assert pc.cache_rebuild_reason(tmp_path / "c", pc.data_request(_ns(dataset="local", corpus=corpus), 300)) is None
    assert "CACHE_WARN" in capsys.readouterr().out


def test_code_corpus_identity_tracks_edits(tmp_path: Path) -> None:
    (tmp_path / "x.py").write_bytes(b"print(1)\n")  # bytes: text mode would write CRLF on Windows
    (tmp_path / "ignored.txt").write_text("not a code suffix", encoding="utf-8")
    a = data_prep.corpus_identity("code", tmp_path)
    assert a["n_files"] == 1 and a["total_size"] == 9 and "path" not in a and "newest_mtime_ns" not in a
    assert data_prep.corpus_identity("code", tmp_path) == a
    (tmp_path / "x.py").write_bytes(b"print(22)\n")
    assert data_prep.corpus_identity("code", tmp_path) != a
    assert data_prep.corpus_identity("starter", None) is None


def test_data_prep_meta_records_new_key_fields(tmp_path: Path) -> None:
    corpus = tmp_path / "c.txt"
    corpus.write_text("\n".join(f"로컬 코퍼스의 {i}번째 문장입니다. 충분히 길게 씁니다." for i in range(30)), encoding="utf-8")
    data_prep.prepare_dataset(tmp_path / "o", dataset="local", corpus=corpus, vocab_size=300, seed=3)
    meta = json.loads((tmp_path / "o" / "meta.json").read_text(encoding="utf-8"))
    assert meta["corpus_id"] == data_prep.corpus_identity("local", corpus)
    assert meta["wiki_articles"] is None and meta["hf_split"] is None and meta["hf_text_field"] is None
    pc = _mod("pretrain_colab")
    ns = _ns(dataset="local", corpus=corpus, seed=3, bpe_sample_bytes=0)
    assert pc.cache_rebuild_reason(tmp_path / "o", pc.data_request(ns, 300)) is None


# 2. rebuild-then-resume ----------------------------------------------------------------------------------------------
def _main_setup(tmp_path: Path, monkeypatch):  # type: ignore[no-untyped-def]
    pc = _mod("pretrain_colab")
    drive = tmp_path / "d"
    data_dir = drive / "data" / "starter_v512"
    _fake_cache(data_dir, dataset="starter", vocab_size=512, vocab_size_requested=512, bpe_sample_bytes=2097152, seed=42)
    ckpt = drive / "checkpoints" / pc.checkpoint_name("micro", "gqa", "swiglu", "starter", 512)
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"ckpt")
    calls: list[list[str]] = []

    def fake_run(cmd, **kw):  # type: ignore[no-untyped-def]
        calls.append(list(cmd))
        if "minibrain.data_prep" in cmd:
            _fake_cache(data_dir, dataset="starter", vocab_size=512, vocab_size_requested=512,
                        bpe_sample_bytes=2097152, seed=7)
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(pc.subprocess, "run", fake_run)
    argv = ["--dataset", "starter", "--preset", "micro", "--attn", "gqa", "--vocab-size", "512",
            "--drive-dir", str(drive), "--seed", "7"]
    return pc, data_dir, ckpt, calls, argv


def test_rebuild_with_resume_refuses_before_deleting(tmp_path: Path, monkeypatch, capsys) -> None:  # type: ignore[no-untyped-def]
    pc, data_dir, ckpt, calls, argv = _main_setup(tmp_path, monkeypatch)
    assert pc.main([*argv, "--resume"]) != 0
    err = capsys.readouterr().err
    assert "seed" in err and str(data_dir) in err and str(ckpt) in err and "--fresh" in err and "--resume" in err
    assert "체크포인트" in err and "checkpoint" in err
    assert calls == []  # neither prep nor train ran
    assert (data_dir / "train.bin").read_bytes() == b"old" and json.loads((data_dir / "meta.json").read_text())["seed"] == 42
    assert ckpt.read_bytes() == b"ckpt"


def test_rebuild_with_fresh_proceeds_without_load(tmp_path: Path, monkeypatch, capsys) -> None:  # type: ignore[no-untyped-def]
    pc, data_dir, ckpt, calls, argv = _main_setup(tmp_path, monkeypatch)
    assert pc.main([*argv, "--resume", "--fresh"]) == 0
    assert "CACHE_REBUILD reason=seed" in capsys.readouterr().out
    assert any("minibrain.data_prep" in c for c in calls)
    train = next(c for c in calls if "minibrain.train_torch" in c)
    assert "--load" not in train and "--resume" not in train
    assert ckpt.read_bytes() == b"ckpt"  # --fresh never deletes the old checkpoint (train overwrites on save)


def test_rebuild_without_resume_or_checkpoint_still_proceeds(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    pc, data_dir, ckpt, calls, argv = _main_setup(tmp_path, monkeypatch)
    assert pc.main(argv) == 0  # no --resume
    ckpt.unlink()
    _fake_cache(data_dir, dataset="starter", vocab_size=512, vocab_size_requested=512, bpe_sample_bytes=2097152, seed=42)
    calls.clear()
    assert pc.main([*argv, "--resume"]) == 0  # --resume but no checkpoint exists: nothing to conflict with
    train = next(c for c in calls if "minibrain.train_torch" in c)
    assert "--load" not in train


def test_fresh_dry_run_plan_has_no_load(tmp_path: Path) -> None:
    pc = _mod("pretrain_colab")
    ckpt = tmp_path / "d" / "checkpoints" / pc.checkpoint_name("micro", "gqa", "swiglu", "starter", 512)
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"x")
    ns = types.SimpleNamespace(**{**vars(_ns(dataset="starter")), "preset": "micro", "attn": "gqa", "vocab_size": 512,
        "drive_dir": tmp_path / "d", "batch_size": 0, "grad_accum": 0, "mlp": "swiglu", "optim": "muon", "steps": 1,
        "lr": 1e-3, "save_every": 1, "eval_every": 1, "max_val_tokens": 64, "time_budget": 0, "dropout": None,
        "weight_decay": 0.01, "compile": False, "resume": True, "fresh": False, "wiki_articles": 60,
        "bpe_sample_bytes": 1})
    gpu = {"has_cuda": False, "gpu_name": "CPU", "vram_gb": 0.0, "bf16_supported": False}
    assert "--load" in pc.build_commands(ns, gpu)["train_cmd"]
    ns.fresh = True
    plan = pc.build_commands(ns, gpu)
    assert "--load" not in plan["train_cmd"] and plan["will_resume"] is False


# 3. synthetic GRPO marker --------------------------------------------------------------------------------------------
def _user_sft(d: Path) -> None:
    d.mkdir(parents=True, exist_ok=True)
    for n in ("train.jsonl", "valid.jsonl"):
        (d / n).write_text('{"id": "u", "prompt": "p", "response": "r"}\n', encoding="utf-8")


def test_synthetic_grpo_stays_reported_as_synthetic(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    mod = _mod("finetune_grpo_gguf_colab")
    _user_sft(tmp_path)
    mod._ensure_posttrain_data(tmp_path, 12, 1)
    assert "POSTTRAIN_DATA=user,synthetic" in capsys.readouterr().out
    assert (tmp_path / mod.SYNTHETIC_MARKER).is_file()
    mod._ensure_posttrain_data(tmp_path, 12, 1)  # later run: still synthetic, files untouched
    assert "POSTTRAIN_DATA=user,synthetic" in capsys.readouterr().out
    # user replaces the generated file -> now user data, marker entry dropped
    g = tmp_path / "grpo_train.jsonl"
    g.write_text(g.read_text(encoding="utf-8") + '{"id": "mine", "prompt": "p", "answer": "1", "response": "r"}\n',
                 encoding="utf-8")
    mod._ensure_posttrain_data(tmp_path, 12, 1)
    assert "POSTTRAIN_DATA=user,user" in capsys.readouterr().out
    assert not (tmp_path / mod.SYNTHETIC_MARKER).exists()
    assert "mine" in g.read_text(encoding="utf-8")


def test_marker_never_makes_user_file_synthetic_and_survives_garbage(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    mod = _mod("finetune_grpo_gguf_colab")
    _user_sft(tmp_path)
    write_grpo_jsonl(tmp_path, n_examples=12, seed=1)  # looks synthetic but no marker -> treated as user data
    mod._ensure_posttrain_data(tmp_path, 12, 1)
    assert "POSTTRAIN_DATA=user,user" in capsys.readouterr().out
    (tmp_path / mod.SYNTHETIC_MARKER).write_text("{not json", encoding="utf-8")
    mod._ensure_posttrain_data(tmp_path, 12, 1)
    assert "POSTTRAIN_DATA=user,user" in capsys.readouterr().out


# 4. dropout ---------------------------------------------------------------------------------------------------------
def _ckpt_with_dropout(tmp_path: Path, p: float) -> Path:
    from minibrain.bpe import ByteBPETokenizer
    from minibrain.config import build_config
    from minibrain.model_torch import ModernGPT
    from minibrain import train_torch

    tok = ByteBPETokenizer.train("abc def ghi jkl mno pqr " * 50, vocab_size=300, min_freq=2)
    cfg = build_config(preset="micro", vocab_size=tok.vocab_size, dropout=p)
    model = ModernGPT(cfg)
    path = tmp_path / "m.pt"
    train_torch.save_torch_checkpoint(path, cfg, tok, model)
    return path


def test_grpo_disables_dropout(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    ck = _ckpt_with_dropout(tmp_path, 0.3)
    res = grpo_torch.run_grpo_torch(load_path=ck, steps=1, group_size=2, n_examples=4, max_new_tokens=4,
                                    device_str="cpu", save_path=tmp_path / "g.pt")
    assert "GRPO_DROPOUT_DISABLED=0.3" in capsys.readouterr().out
    assert res["config"].dropout == 0.0
    ck0 = _ckpt_with_dropout(tmp_path, 0.0)
    grpo_torch.run_grpo_torch(load_path=ck0, steps=1, group_size=2, n_examples=4, max_new_tokens=4, device_str="cpu")
    assert "GRPO_DROPOUT_DISABLED" not in capsys.readouterr().out


def test_sft_dropout_override_and_inherit(tmp_path: Path) -> None:
    ck = _ckpt_with_dropout(tmp_path, 0.2)
    kw = dict(load_path=ck, steps=1, batch_size=2, n_examples=6, device_str="cpu", amp="none")
    assert sft_torch.run_sft_torch(**kw)["config"].dropout == 0.2  # None inherits
    assert sft_torch.run_sft_torch(**kw, dropout=0.0)["config"].dropout == 0.0
    assert sft_torch.run_sft_torch(**kw, dropout=0.05)["config"].dropout == 0.05
    assert sft_torch.run_sft_torch(steps=1, batch_size=2, n_examples=6, device_str="cpu", amp="none",
                                   dropout=0.1)["config"].dropout == 0.1
    with pytest.raises(ValueError):
        sft_torch.run_sft_torch(**kw, dropout=1.0)
    with pytest.raises(SystemExit):
        sft_torch.main(["--dropout", "1.5"])


# 5. content-hash synthetic marker -------------------------------------------------------------------------------------
def _truncate_mtimes_to_ms(d: Path) -> None:
    for f in d.glob("*.jsonl"):
        ns = f.stat().st_mtime_ns // 1_000_000 * 1_000_000 + 1_000_000  # ms precision, and different from the original
        os.utime(f, ns=(ns, ns))


def test_marker_survives_mtime_truncation(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    mod = _mod("finetune_grpo_gguf_colab")
    _user_sft(tmp_path)
    mod._ensure_posttrain_data(tmp_path, 12, 1)
    assert "POSTTRAIN_DATA=user,synthetic" in capsys.readouterr().out
    _truncate_mtimes_to_ms(tmp_path)  # what a later Google Drive session may do
    mod._ensure_posttrain_data(tmp_path, 12, 1)
    assert "POSTTRAIN_DATA=user,synthetic" in capsys.readouterr().out
    assert (tmp_path / mod.SYNTHETIC_MARKER).is_file()
    assert not list(tmp_path.glob("*.tmp"))


def test_same_size_edit_counts_as_user(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    mod = _mod("finetune_grpo_gguf_colab")
    _user_sft(tmp_path)
    mod._ensure_posttrain_data(tmp_path, 12, 1)
    capsys.readouterr()
    g = tmp_path / "grpo_train.jsonl"
    raw = g.read_bytes()
    g.write_bytes(raw[:-2] + (b"X" if raw[-2:-1] != b"X" else b"Y") + raw[-1:])  # same size, one byte different
    assert g.stat().st_size == len(raw)
    mod._ensure_posttrain_data(tmp_path, 12, 1)
    assert "POSTTRAIN_DATA=user,user" in capsys.readouterr().out
    assert not (tmp_path / mod.SYNTHETIC_MARKER).exists()


def test_old_mtime_marker_migrates(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    mod = _mod("finetune_grpo_gguf_colab")
    _user_sft(tmp_path)
    write_grpo_jsonl(tmp_path, n_examples=12, seed=1)
    names = ("grpo_train.jsonl", "grpo_valid.jsonl")
    old = {"synthetic": {"grpo": {n: [(tmp_path / n).stat().st_size, 123456789] for n in names}}}
    mf = tmp_path / mod.SYNTHETIC_MARKER
    mf.write_text(json.dumps(old), encoding="utf-8")
    mod._ensure_posttrain_data(tmp_path, 12, 1)
    out = capsys.readouterr().out
    assert "POSTTRAIN_DATA=user,synthetic" in out and "migrating" in out
    new = json.loads(mf.read_text(encoding="utf-8"))["synthetic"]["grpo"]
    assert all("sha256" in v for v in new.values())
    mod._ensure_posttrain_data(tmp_path, 12, 1)
    assert "POSTTRAIN_DATA=user,synthetic" in capsys.readouterr().out
    # old-format entry whose size no longer matches -> user data
    (tmp_path / "grpo_train.jsonl").write_text((tmp_path / "grpo_train.jsonl").read_text(encoding="utf-8") + "\n\n",
                                               encoding="utf-8")
    mf.write_text(json.dumps(old), encoding="utf-8")
    mod._ensure_posttrain_data(tmp_path, 12, 1)
    assert "POSTTRAIN_DATA=user,user" in capsys.readouterr().out


def test_unwritable_marker_dir_does_not_crash(tmp_path: Path, monkeypatch, capsys) -> None:  # type: ignore[no-untyped-def]
    mod = _mod("finetune_grpo_gguf_colab")
    _user_sft(tmp_path)
    mod._ensure_posttrain_data(tmp_path, 12, 1)
    capsys.readouterr()

    def deny(*a, **k):  # type: ignore[no-untyped-def]
        raise PermissionError("read-only")

    monkeypatch.setattr(mod.os, "replace", deny)
    monkeypatch.setattr(Path, "unlink", deny)
    g = tmp_path / "grpo_train.jsonl"
    g.write_text(g.read_text(encoding="utf-8") + "\n", encoding="utf-8")  # user edit -> marker must be dropped (unlink)
    mod._ensure_posttrain_data(tmp_path, 12, 1)
    out = capsys.readouterr().out
    assert "POSTTRAIN_DATA=user,user" in out and "WARNING" in out
    # no marker yet + generation of a missing pair -> marker write goes through os.replace
    d2 = tmp_path / "d2"
    _user_sft(d2)
    mod._ensure_posttrain_data(d2, 12, 1)
    out = capsys.readouterr().out
    assert "POSTTRAIN_DATA=user,synthetic" in out and "WARNING" in out


# 6. --fresh overwrite warning ----------------------------------------------------------------------------------------
def test_fresh_warns_about_overwritten_files(tmp_path: Path, monkeypatch, capsys) -> None:  # type: ignore[no-untyped-def]
    pc, _data_dir, ckpt, _calls, argv = _main_setup(tmp_path, monkeypatch)
    best = ckpt.with_name(f"{ckpt.stem}.best{ckpt.suffix}")
    best.write_bytes(b"best")
    assert pc.main([*argv, "--dry-run", "--fresh"]) == 0
    out = capsys.readouterr().out
    assert f"FRESH_OVERWRITES={ckpt}" in out and f"FRESH_OVERWRITES={best}" in out and "WARNING" in out
    assert "OVERWRITE" in out and "덮어씁니다" in out and "Ctrl+C" not in out
    if sys.platform == "win32":  # the hint is `move "src" "dst"` there (cmd and PowerShell both accept it)
        assert out.count("  move ") == 2 and f'move "{ckpt}" "{ckpt}.bak"' in out and f'move "{best}" "{best}.bak"' in out
    else:
        assert out.count("  mv ") == 2 and f"mv {shlex.quote(str(ckpt))} {shlex.quote(str(ckpt) + '.bak')}" in out and f"mv {shlex.quote(str(best))} {shlex.quote(str(best) + '.bak')}" in out
    assert ckpt.read_bytes() == b"ckpt" and best.read_bytes() == b"best"  # nothing deleted or renamed
    assert pc.main([*argv, "--dry-run"]) == 0  # without --fresh: no warning
    assert "FRESH_OVERWRITES" not in capsys.readouterr().out
    ckpt.unlink()
    best.unlink()
    assert pc.main([*argv, "--dry-run", "--fresh"]) == 0  # --fresh but nothing exists: silent
    out = capsys.readouterr().out
    assert "FRESH_OVERWRITES" not in out and "WARNING" not in out


def test_fresh_warning_uses_windows_move_hint_on_win32(tmp_path: Path, monkeypatch, capsys) -> None:  # type: ignore[no-untyped-def]
    pc, _data_dir, ckpt, _calls, argv = _main_setup(tmp_path, monkeypatch)
    monkeypatch.setattr(sys, "platform", "win32")  # exercise the Windows branch of rename_hint on any OS
    assert pc.main([*argv, "--dry-run", "--fresh"]) == 0
    out = capsys.readouterr().out
    assert f'  move "{ckpt}" "{ckpt}.bak"' in out and "  mv " not in out and "'" not in [ln for ln in out.splitlines() if ln.startswith("  move ")][0]


def test_refusal_and_help_mention_overwrite(tmp_path: Path, monkeypatch, capsys) -> None:  # type: ignore[no-untyped-def]
    pc, _data_dir, _ckpt, _calls, argv = _main_setup(tmp_path, monkeypatch)
    assert pc.main([*argv, "--resume"]) != 0
    assert "OVERWRITES" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        pc.main(["--help"])
    assert "OVERWRITES" in capsys.readouterr().out.replace("\n", " ").replace("  ", " ")


def test_refusal_for_real_setting_change_keeps_revert_option(tmp_path: Path, monkeypatch, capsys) -> None:  # type: ignore[no-untyped-def]
    pc, data_dir, ckpt, calls, argv = _main_setup(tmp_path, monkeypatch)
    assert pc.main([*argv, "--resume"]) == 2
    err = capsys.readouterr().err
    assert "revert the changed setting" in err and "older version" not in err
    assert calls == [] and (data_dir / "train.bin").read_bytes() == b"old" and ckpt.read_bytes() == b"ckpt"


@pytest.mark.parametrize("variant", ["bpe_json_missing", "meta_lacks_field dataset", "meta_missing_or_unreadable"])
def test_refusal_for_old_cache_does_not_tell_user_to_revert(  # type: ignore[no-untyped-def]
    tmp_path: Path, monkeypatch, capsys, variant: str
) -> None:
    pc, data_dir, ckpt, calls, argv = _main_setup(tmp_path, monkeypatch)
    if variant == "bpe_json_missing":
        (data_dir / "bpe.json").unlink()
    elif variant == "meta_lacks_field dataset":
        (data_dir / "meta.json").write_text(json.dumps({"vocab_size": 512}), encoding="utf-8")
    else:
        (data_dir / "meta.json").write_text("{not json", encoding="utf-8")
    assert pc.main([*argv, "--resume"]) == 2
    err = capsys.readouterr().err
    assert variant.split()[0] in err and "nothing was deleted" in err
    if variant == "meta_missing_or_unreadable":
        assert "damaged" in err and "손상" in err and "older code version" in err
    else:
        assert "older version" in err and "이전 버전" in err
    assert "revert the changed setting" not in err and "원래대로 되돌린다" not in err
    assert "nothing was deleted" in err and "--fresh" in err and "OVERWRITES" in err and "drop --resume" in err
    assert "delete or rename the checkpoint" in err
    if variant == "meta_lacks_field dataset":
        assert "'dataset'" in err
    assert calls == []  # neither prep nor train ran, nothing deleted
    assert (data_dir / "train.bin").read_bytes() == b"old" and ckpt.read_bytes() == b"ckpt"


def test_old_hf_cache_missing_hf_split_message(tmp_path: Path) -> None:
    pc = _mod("pretrain_colab")
    assert pc.is_old_cache_reason("meta_lacks_field hf_split") and not pc.is_old_cache_reason("seed meta=1 requested=2")
    msg = pc.resume_refusal_message("meta_lacks_field hf_split", tmp_path, tmp_path / "m.pt")
    assert "'hf_split'" in msg and "older version" in msg and "revert the changed setting" not in msg
    assert "--fresh" in msg and "OVERWRITES" in msg and str(tmp_path / "m.pt") in msg
