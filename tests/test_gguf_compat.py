"""Tests for minibrain.gguf_compat and the Colab PocketPal export helper (stdlib + pytest only)."""

from __future__ import annotations

import importlib.util
import random
import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from minibrain import gguf_compat as gc

NE0 = 256
D_INNER, D_STATE, N_GROUP, N_HEADS = 64, 16, 2, 4
QKV_ROWS = 2 * N_GROUP * D_STATE + D_INNER  # 128
GATE_ROWS = D_INNER  # 64
BA_ROWS = 2 * N_HEADS  # 8
F32, F16, Q4_K, Q6_K = 0, 1, 12, 14


def _s(x: str) -> bytes:
    r = x.encode()
    return struct.pack("<Q", len(r)) + r


def _kv(key: str, vtype: int, payload: bytes) -> bytes:
    return _s(key) + struct.pack("<I", vtype) + payload


def _kv_section(arch: str = "qwen35", with_ssm: bool = True, alignment: int = 32, time_step_rank: int = N_HEADS, mmproj_type: bool = False, dims: tuple[int, int, int, int] | None = None) -> tuple[bytes, int]:
    items = [
        _kv("general.architecture", 8, _s(arch)),
        _kv("general.alignment", 4, struct.pack("<I", alignment)),
        _kv("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, 3) + _s("a") + _s("bb") + _s("")),
        _kv("tokenizer.ggml.token_type", 9, struct.pack("<IQ", 5, 3) + struct.pack("<3i", 1, 1, 3)),
        _kv("general.name", 8, _s("tiny")),
    ]
    if mmproj_type:
        items.append(_kv("general.type", 8, _s("mmproj")))
    if with_ssm:
        di, ds, ng, th = dims or (D_INNER, D_STATE, N_GROUP, time_step_rank)
        for k, v in (("inner_size", di), ("state_size", ds), ("group_count", ng), ("time_step_rank", th)):
            items.append(_kv(f"{arch}.ssm.{k}", 4, struct.pack("<I", v)))
    return b"".join(items), len(items)


def make_gguf(path: Path, tensors: list[tuple[str, tuple[int, ...], int, bytes]], version: int = 3, **kw) -> None:
    align = kw.get("alignment") or 32
    kv, n_kv = _kv_section(**kw)
    infos, data, off = b"", b"", 0
    for name, ne, gtype, raw in tensors:
        pad = (-off) % align
        data += b"\0" * pad
        off += pad
        infos += _s(name) + struct.pack("<I", len(ne)) + b"".join(struct.pack("<Q", d) for d in ne)
        infos += struct.pack("<IQ", gtype, off)
        data += raw
        off += len(raw)
    head = b"GGUF" + struct.pack("<IQQ", version, len(tensors), n_kv) + kv + infos
    head += b"\0" * ((-len(head)) % align)
    path.write_bytes(head + data)


def _rand(n: int, seed: int) -> bytes:
    return random.Random(seed).randbytes(n)


def _size(gtype: int, ne: tuple[int, ...]) -> int:
    n = gc.tensor_nbytes(gtype, ne)
    assert n is not None
    return n


def build_fused(path: Path, **kw) -> dict[str, bytes]:
    specs = [
        ("token_embd.weight", (NE0, 5), F32),
        ("blk.0.attn_qkv_gate.weight", (NE0, QKV_ROWS + GATE_ROWS), Q6_K),
        ("blk.0.ssm_beta_alpha.weight", (NE0, BA_ROWS), Q4_K),
        ("blk.0.ssm_out.weight", (NE0, 3), F16),
        ("blk.3.attn_q.weight", (NE0, 7), Q4_K),
    ]
    raws = {n: _rand(_size(t, ne) , i) for i, (n, ne, t) in enumerate(specs)}
    make_gguf(path, [(n, ne, t, raws[n]) for n, ne, t in specs], **kw)
    return raws


def tensor_bytes(g: gc.GGUFFile, name: str) -> bytes:
    t = next(t for t in g.tensors if t.name == name)
    with open(g.path, "rb") as f:
        f.seek(g.data_start + t.offset)
        return f.read(t.size)


def test_unfuse_splits_rows(tmp_path):
    src, dst = tmp_path / "in.gguf", tmp_path / "out.gguf"
    raws = build_fused(src)
    stats = gc.unfuse(src, dst)
    assert stats["tensors_in"] == 5 and stats["tensors_out"] == 7 and stats["split_pairs"] == 2

    g = gc.read_gguf(dst)
    assert [t.name for t in g.tensors] == [
        "token_embd.weight",
        "blk.0.attn_qkv.weight",
        "blk.0.attn_gate.weight",
        "blk.0.ssm_beta.weight",
        "blk.0.ssm_alpha.weight",
        "blk.0.ssm_out.weight",
        "blk.3.attn_q.weight",
    ]
    by = {t.name: t for t in g.tensors}
    assert (by["blk.0.attn_qkv.weight"].ne, by["blk.0.attn_qkv.weight"].ggml_type) == ((NE0, QKV_ROWS), Q6_K)
    assert (by["blk.0.attn_gate.weight"].ne, by["blk.0.attn_gate.weight"].ggml_type) == ((NE0, GATE_ROWS), Q6_K)
    assert by["blk.0.ssm_beta.weight"].ne == (NE0, N_HEADS) and by["blk.0.ssm_beta.weight"].ggml_type == Q4_K
    assert by["blk.0.ssm_alpha.weight"].ne == (NE0, N_HEADS)

    fused = raws["blk.0.attn_qkv_gate.weight"]
    cut = QKV_ROWS * (NE0 // 256 * 210)
    assert tensor_bytes(g, "blk.0.attn_qkv.weight") == fused[:cut]
    assert tensor_bytes(g, "blk.0.attn_gate.weight") == fused[cut:]
    ba = raws["blk.0.ssm_beta_alpha.weight"]
    cut = N_HEADS * (NE0 // 256 * 144)
    assert tensor_bytes(g, "blk.0.ssm_beta.weight") == ba[:cut]
    assert tensor_bytes(g, "blk.0.ssm_alpha.weight") == ba[cut:]
    for n in ("token_embd.weight", "blk.0.ssm_out.weight", "blk.3.attn_q.weight"):
        assert tensor_bytes(g, n) == raws[n]

    assert all((g.data_start + t.offset) % 32 == 0 for t in g.tensors)
    assert g.kv_raw == gc.read_gguf(src).kv_raw
    assert gc.verify(src, dst) is True


def test_verify_detects_corruption(tmp_path):
    src, dst = tmp_path / "in.gguf", tmp_path / "out.gguf"
    build_fused(src)
    gc.unfuse(src, dst)
    data = bytearray(dst.read_bytes())
    data[-1] ^= 0xFF
    dst.write_bytes(bytes(data))
    assert gc.verify(src, dst) is False


def test_no_fused_tensors_writes_nothing(tmp_path):
    src, dst = tmp_path / "plain.gguf", tmp_path / "plain-out.gguf"
    make_gguf(src, [("token_embd.weight", (NE0, 2), F32, _rand(NE0 * 2 * 4, 1))])
    stats = gc.unfuse(src, dst)
    assert stats["split_pairs"] == 0 and stats["tensors_in"] == stats["tensors_out"] == 1
    assert not dst.exists()


def test_qkv_gate_without_metadata_errors_but_beta_alpha_falls_back(tmp_path):
    src = tmp_path / "in.gguf"
    build_fused(src, with_ssm=False)
    with pytest.raises(gc.GGUFError):
        gc.unfuse(src, tmp_path / "out.gguf")
    only_ba = tmp_path / "ba.gguf"
    raw = _rand(_size(Q4_K, (NE0, BA_ROWS)), 9)
    make_gguf(only_ba, [("blk.0.ssm_beta_alpha.weight", (NE0, BA_ROWS), Q4_K, raw)], with_ssm=False)
    out = tmp_path / "ba-out.gguf"
    assert gc.unfuse(only_ba, out)["split_pairs"] == 1
    assert gc.read_gguf(out).tensors[0].ne == (NE0, BA_ROWS // 2)


def test_bad_split_sum_errors(tmp_path):
    src = tmp_path / "in.gguf"
    make_gguf(src, [("blk.0.attn_qkv_gate.weight", (NE0, 100), Q6_K, _rand(_size(Q6_K, (NE0, 100)), 3))])
    with pytest.raises(gc.GGUFError):
        gc.unfuse(src, tmp_path / "out.gguf")


def test_cli(tmp_path, capsys):
    src, dst = tmp_path / "in.gguf", tmp_path / "out.gguf"
    build_fused(src)
    assert gc.main(["--input", str(src), "--output", str(dst), "--verify"]) == 0
    out = capsys.readouterr().out
    assert "TENSORS_IN=5" in out and "TENSORS_OUT=7" in out and "SPLIT_PAIRS=2" in out
    assert "VERIFY_BYTE_EXACT_OK=1" in out


def test_is_mmproj(tmp_path):
    f = tmp_path / "model-mmproj-F16.gguf"
    f.write_bytes(b"")
    assert gc.is_mmproj(f)
    plain = tmp_path / "m.gguf"
    build_fused(plain)
    assert not gc.is_mmproj(plain)


def _load_colab_script():
    spec = importlib.util.spec_from_file_location("finetune_grpo_gguf_colab", ROOT / "colab" / "finetune_grpo_gguf_colab.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_colab_export_helper(tmp_path, capsys):
    mod = _load_colab_script()
    gguf_dir, drive = tmp_path / "gguf", tmp_path / "drive"
    (gguf_dir / "sub").mkdir(parents=True)
    build_fused(gguf_dir / "sub" / "model-Q4_K_M.gguf")
    (gguf_dir / "sub" / "model-mmproj-F16.gguf").write_bytes(b"GGUFjunk")

    copied = mod.export_gguf_files(gguf_dir, drive)
    names = sorted(p.name for p in copied)
    assert names == ["model-Q4_K_M-pocketpal.gguf", "model-Q4_K_M.gguf", "model-mmproj-F16.gguf"]
    assert (gguf_dir / "sub" / "model-Q4_K_M-pocketpal.gguf").exists()
    assert not (gguf_dir / "sub" / "model-mmproj-F16-pocketpal.gguf").exists()
    assert gc.verify(drive / "model-Q4_K_M.gguf", drive / "model-Q4_K_M-pocketpal.gguf")
    out = capsys.readouterr().out
    assert "POCKETPAL_GGUF=" in out and "DRIVE_COPIED=" in out

    # rerun must not unfuse the -pocketpal output again, and the flag turns the feature off
    mod.export_gguf_files(gguf_dir, tmp_path / "drive2", pocketpal=False)
    assert not (tmp_path / "drive2" / "model-mmproj-F16-pocketpal.gguf").exists()
    assert sorted(p.name for p in (tmp_path / "drive2").iterdir()) == ["model-Q4_K_M.gguf", "model-mmproj-F16.gguf"]


def _flip(path: Path, g: gc.GGUFFile, name: str, delta: int = 0) -> None:
    t = next(t for t in g.tensors if t.name == name)
    data = bytearray(path.read_bytes())
    i = g.data_start + t.offset + t.size // 2 + delta
    data[i] ^= 0x01
    path.write_bytes(bytes(data))


def test_refuses_same_path(tmp_path, capsys):
    src = tmp_path / "in.gguf"
    build_fused(src)
    before = src.read_bytes()
    with pytest.raises(gc.GGUFError):
        gc.unfuse(src, src)
    with pytest.raises(gc.GGUFError):
        gc.unfuse(src, tmp_path / "." / "in.gguf")
    assert gc.main(["--input", str(src), "--output", str(src)]) != 0
    assert src.read_bytes() == before
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("part", ["blk.0.attn_qkv.weight", "blk.0.attn_gate.weight", "blk.0.ssm_beta.weight", "blk.0.ssm_alpha.weight"])
def test_verify_detects_corruption_in_each_part(tmp_path, part):
    src, dst = tmp_path / "in.gguf", tmp_path / "out.gguf"
    build_fused(src)
    gc.unfuse(src, dst)
    assert gc.verify(src, dst)
    _flip(dst, gc.read_gguf(dst), part)
    assert gc.verify(src, dst) is False


def test_verify_detects_kv_difference(tmp_path):
    src, dst = tmp_path / "in.gguf", tmp_path / "out.gguf"
    build_fused(src)
    gc.unfuse(src, dst)
    g = gc.read_gguf(dst)
    data = bytearray(dst.read_bytes())
    i = data.index(b"tiny")
    data[i] = ord("T")
    dst.write_bytes(bytes(data))
    assert g.kv_raw != gc.read_gguf(dst).kv_raw
    assert gc.verify(src, dst) is False


def test_v2_roundtrip(tmp_path):
    src, dst = tmp_path / "in.gguf", tmp_path / "out.gguf"
    specs = [("blk.0.ssm_beta_alpha.weight", (NE0, BA_ROWS), Q4_K), ("blk.0.attn_qkv_gate.weight", (NE0, QKV_ROWS + GATE_ROWS), Q6_K)]
    make_gguf(src, [(n, ne, t, _rand(_size(t, ne), 5)) for n, ne, t in specs], version=2)
    gc.unfuse(src, dst)
    assert gc.read_gguf(dst).version == 2
    assert dst.read_bytes()[4:8] == struct.pack("<I", 2)
    assert gc.verify(src, dst)


def test_alignment_64_roundtrip(tmp_path):
    src, dst = tmp_path / "in.gguf", tmp_path / "out.gguf"
    raws = build_fused(src, alignment=64)
    gc.unfuse(src, dst)
    g = gc.read_gguf(dst)
    assert g.alignment == 64 and g.data_start % 64 == 0
    assert all(t.offset % 64 == 0 for t in g.tensors)
    assert tensor_bytes(g, "blk.3.attn_q.weight") == raws["blk.3.attn_q.weight"]
    assert gc.verify(src, dst)


@pytest.mark.parametrize("bad", [0, 48, 3])
def test_bad_alignment_rejected(tmp_path, bad):
    src = tmp_path / "in.gguf"
    build_fused(src, alignment=bad)
    with pytest.raises(gc.GGUFError):
        gc.read_gguf(src)


def test_bool_alignment_rejected(tmp_path):
    src = tmp_path / "in.gguf"
    build_fused(src)
    data = src.read_bytes()
    key = _s("general.alignment") + struct.pack("<I", 4) + struct.pack("<I", 32)
    new = _s("general.alignment") + struct.pack("<I", 7) + struct.pack("<B", 1)
    src.write_bytes(data.replace(key, new, 1))  # KV count unchanged; value is bool true
    with pytest.raises(gc.GGUFError):
        gc.read_gguf(src)


def test_invalid_utf8_tensor_name_rejected(tmp_path):
    src = tmp_path / "in.gguf"
    make_gguf(src, [("blk.0.xx.weight", (NE0, 1), F32, _rand(NE0 * 4, 2))])
    src.write_bytes(src.read_bytes().replace(b"blk.0.xx.weight", b"blk.0.\xff\xfe.weight", 1))
    with pytest.raises(gc.GGUFError):
        gc.read_gguf(src)


def test_unknown_type_between_fused_is_copied_exact(tmp_path):
    src, dst = tmp_path / "in.gguf", tmp_path / "out.gguf"
    unk = _rand(96, 77)  # 3 x 32 bytes, ggml type 23 is not in the table
    t1 = (NE0, BA_ROWS)
    make_gguf(
        src,
        [
            ("blk.0.ssm_beta_alpha.weight", t1, Q4_K, _rand(_size(Q4_K, t1), 1)),
            ("weird.weight", (96,), 23, unk),
            ("blk.1.ssm_beta_alpha.weight", t1, Q4_K, _rand(_size(Q4_K, t1), 2)),
        ],
    )
    stats = gc.unfuse(src, dst)
    assert stats["split_pairs"] == 2 and stats["tensors_out"] == 5
    g = gc.read_gguf(dst)
    assert tensor_bytes(g, "weird.weight") == unk
    assert gc.verify(src, dst)

    bad = tmp_path / "bad.gguf"
    make_gguf(bad, [("blk.0.ssm_beta_alpha.weight", (96,) if False else (NE0, BA_ROWS), 23, _rand(NE0 * BA_ROWS, 3))])
    with pytest.raises(gc.GGUFError):
        gc.unfuse(bad, tmp_path / "bad-out.gguf")


def test_is_mmproj_by_metadata(tmp_path):
    f = tmp_path / "model.gguf"
    make_gguf(f, [("token_embd.weight", (NE0, 1), F32, _rand(NE0 * 4, 1))], mmproj_type=True)
    assert gc.is_mmproj(f)


def test_time_step_rank_mismatch_errors(tmp_path):
    src = tmp_path / "in.gguf"
    raw = _rand(_size(Q4_K, (NE0, BA_ROWS)), 9)
    make_gguf(src, [("blk.0.ssm_beta_alpha.weight", (NE0, BA_ROWS), Q4_K, raw)], time_step_rank=N_HEADS + 1)
    with pytest.raises(gc.GGUFError):
        gc.unfuse(src, tmp_path / "out.gguf")


def test_4b_shaped_metadata(tmp_path):
    ne0 = 2560
    src, dst = tmp_path / "4b.gguf", tmp_path / "4b-out.gguf"
    a = (ne0, 12288)
    b = (ne0, 64)
    make_gguf(
        src,
        [
            ("blk.0.attn_qkv_gate.weight", a, Q6_K, _rand(_size(Q6_K, a), 1)),
            ("blk.0.ssm_beta_alpha.weight", b, Q4_K, _rand(_size(Q4_K, b), 2)),
        ],
        dims=(4096, 128, 16, 32),
    )
    stats = gc.unfuse(src, dst)
    assert stats["split_pairs"] == 2
    g = gc.read_gguf(dst)
    assert [(t.name, t.ne) for t in g.tensors] == [
        ("blk.0.attn_qkv.weight", (ne0, 8192)),
        ("blk.0.attn_gate.weight", (ne0, 4096)),
        ("blk.0.ssm_beta.weight", (ne0, 32)),
        ("blk.0.ssm_alpha.weight", (ne0, 32)),
    ]
    assert gc.verify(src, dst)


def test_colab_duplicate_basenames_and_summary(tmp_path, capsys):
    mod = _load_colab_script()
    gguf_dir, drive = tmp_path / "gguf", tmp_path / "drive"
    for sub in ("a", "b"):
        (gguf_dir / sub).mkdir(parents=True)
        build_fused(gguf_dir / sub / "model.gguf")
    (gguf_dir / "a" / "model-mmproj.gguf").write_bytes(b"GGUFjunk")
    (gguf_dir / "b" / "broken.gguf").write_bytes(b"GGUF\x03\x00\x00\x00")
    copied = mod.export_gguf_files(gguf_dir, drive)
    names = [p.name for p in copied]
    assert len(names) == len(set(names))
    assert {"a__model.gguf", "b__model.gguf", "a__model-pocketpal.gguf", "b__model-pocketpal.gguf"} <= set(names)
    assert all(p.exists() for p in copied)
    out = capsys.readouterr().out
    assert "POCKETPAL_SUMMARY made=2 already_compatible=0 skipped_mmproj=1 failed=1" in out
    assert "WARNING:" in out


def test_colab_export_finds_sibling_gguf_dir(tmp_path, capsys):
    mod = _load_colab_script()
    gguf_dir, drive = tmp_path / "gguf", tmp_path / "drive"
    gguf_dir.mkdir()
    (gguf_dir / "config.json").write_text("{}")  # merged HF model only, no GGUF
    sib = tmp_path / "gguf_gguf"
    sib.mkdir()
    build_fused(sib / "Qwen.Q4_K_M.gguf")
    copied = mod.export_gguf_files(gguf_dir, drive)
    assert sorted(p.name for p in copied) == ["Qwen.Q4_K_M-pocketpal.gguf", "Qwen.Q4_K_M.gguf"]
    assert (sib / "Qwen.Q4_K_M-pocketpal.gguf").exists()
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert f"GGUF_EXPORT_DIR={sib}" in lines and f"GGUF_EXPORT_DIR={gguf_dir}" not in lines
    assert "DRIVE_COPIED=" in out


def test_colab_export_same_basename_in_both_roots(tmp_path):
    mod = _load_colab_script()
    gguf_dir, drive = tmp_path / "gguf", tmp_path / "drive"
    gguf_dir.mkdir()
    sib = tmp_path / "gguf_gguf"
    (sib / "x").mkdir(parents=True)
    build_fused(gguf_dir / "model.gguf")
    build_fused(sib / "model.gguf")
    build_fused(sib / "x" / "model.gguf")
    copied = mod.export_gguf_files(gguf_dir, drive)
    names = [p.name for p in copied]
    assert len(names) == len(set(names)) == 6
    assert "model.gguf" in names and "gguf_gguf__model.gguf" in names and "gguf_gguf__x__model.gguf" in names
    assert all(p.exists() for p in copied)


def test_colab_export_no_gguf_raises(tmp_path, capsys):
    mod = _load_colab_script()
    gguf_dir = tmp_path / "gguf"
    gguf_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        mod.export_gguf_files(gguf_dir, tmp_path / "drive")
    cap = capsys.readouterr()
    assert "ERROR:" in cap.out and str(gguf_dir) in cap.out and "gguf_gguf" in cap.out
    assert "[오류]" in cap.err


def test_clear_stale_gguf(tmp_path, capsys):
    mod = _load_colab_script()
    gguf_dir = tmp_path / "gguf"
    sib = tmp_path / "gguf_gguf"
    gguf_dir.mkdir()
    sib.mkdir()
    (sib / "old.gguf").write_bytes(b"x")
    (gguf_dir / "old2.gguf").write_bytes(b"x")
    (gguf_dir / "config.json").write_text("{}")
    removed = mod.clear_stale_gguf(gguf_dir)
    assert sorted(p.name for p in removed) == ["old.gguf", "old2.gguf"]
    assert not list(tmp_path.rglob("*.gguf")) and (gguf_dir / "config.json").exists()
    assert f"STALE_GGUF_REMOVED={sib / 'old.gguf'}" in capsys.readouterr().out
    assert mod.clear_stale_gguf(tmp_path / "none") == []


def test_colab_export_skips_f16_intermediate(tmp_path, capsys):
    mod = _load_colab_script()
    gguf_dir = tmp_path / "gguf"
    gguf_dir.mkdir()
    build_fused(gguf_dir / "m.F16.gguf")
    build_fused(gguf_dir / "m.Q4_K_M.gguf")
    (gguf_dir / "m-mmproj-F16.gguf").write_bytes(b"GGUFjunk")
    copied = mod.export_gguf_files(gguf_dir, tmp_path / "d", quant="q4_k_m")
    assert sorted(p.name for p in copied) == ["m-mmproj-F16.gguf", "m.Q4_K_M-pocketpal.gguf", "m.Q4_K_M.gguf"]
    assert f"SKIP_INTERMEDIATE={gguf_dir / 'm.F16.gguf'}" in capsys.readouterr().out
    copied = mod.export_gguf_files(gguf_dir, tmp_path / "d2", quant="f16")
    assert "m.F16.gguf" in {p.name for p in copied}
    copied = mod.export_gguf_files(gguf_dir, tmp_path / "d3")  # quant None: export all
    assert "m.F16.gguf" in {p.name for p in copied}


def test_colab_export_only_intermediate_raises(tmp_path):
    mod = _load_colab_script()
    gguf_dir = tmp_path / "gguf"
    gguf_dir.mkdir()
    build_fused(gguf_dir / "m-BF16.gguf")
    with pytest.raises(FileNotFoundError):
        mod.export_gguf_files(gguf_dir, None, quant="q4_k_m")
