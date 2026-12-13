"""Tests for minibrain.gguf_export (own ModernGPT -> llama.cpp GGUF).

Always run: GGUF structure round-trip (own parser), the llama.cpp weight/RoPE conventions through an independent numpy
reference decoder, refusal of unsupported variants, tokenizer tables. Skipped without `llama_cpp` (llama-cpp-python):
real llama.cpp loads the file and its logits/tokens are compared with PyTorch.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

torch = pytest.importorskip("torch")

from minibrain import gguf_export as ge
from minibrain.bpe import ByteBPETokenizer, gpt2_chunks
from minibrain.config import ModelConfig
from minibrain.model_torch import ModernGPT
from minibrain.train_torch import save_torch_checkpoint

TEXT = (
    "Hello, world! It's a small test of the tokenizer. RMSNorm normalizes hidden activations. "
    "안녕하세요 반갑습니다. 한국어 문장도 잘 처리해야 합니다.\n\nfn main() { println!(\"hi\"); }\n" * 12
)


def _tok(pretok: str = "gpt2", vocab: int = 300) -> ByteBPETokenizer:
    return ByteBPETokenizer.train(TEXT, vocab_size=vocab, pretok=pretok)


def _cfg(tok: ByteBPETokenizer, **kw) -> ModelConfig:
    base = dict(vocab_size=tok.vocab_size, block_size=48, n_layer=2, n_head=4, n_kv_head=2, n_embd=64)
    base.update(kw)
    return ModelConfig(**base)


def _model(cfg: ModelConfig, seed: int = 0) -> ModernGPT:
    torch.manual_seed(seed)
    m = ModernGPT(cfg)
    with torch.no_grad():  # random-init is ~0.02: scale up so logits are not all ~0
        for p in m.parameters():
            if p.ndim == 2:
                p.mul_(8.0)
            else:
                p.add_(torch.randn_like(p) * 0.1)
    return m.eval()


def _export(tmp_path: Path, cfg: ModelConfig, tok: ByteBPETokenizer, model: ModernGPT, quant: str = "f32", **kw):
    out = tmp_path / f"m_{quant}.gguf"
    rep = ge.build_gguf(cfg, tok, model.state_dict(), out, quant=quant, **kw)
    return out, rep


# ------------------------------------------------------------------------------------------ structure round-trip
def test_roundtrip_metadata_and_tensors(tmp_path):
    tok = _tok()
    cfg = _cfg(tok)
    m = _model(cfg)
    out, rep = _export(tmp_path, cfg, tok, m, "f32")
    assert rep["warnings"] == []
    kv, ts = ge.read_back(out)
    assert kv["general.architecture"] == "llama"
    assert kv["llama.context_length"] == cfg.block_size
    assert kv["llama.embedding_length"] == cfg.n_embd
    assert kv["llama.block_count"] == cfg.n_layer
    assert kv["llama.feed_forward_length"] == cfg.swiglu_hidden
    assert kv["llama.attention.head_count"] == cfg.n_head
    assert kv["llama.attention.head_count_kv"] == cfg.n_kv_head
    assert kv["llama.rope.dimension_count"] == cfg.head_dim
    assert kv["llama.rope.freq_base"] == pytest.approx(cfg.rope_theta)
    assert kv["llama.attention.layer_norm_rms_epsilon"] == pytest.approx(1e-6)
    assert kv["tokenizer.ggml.model"] == "gpt2" and kv["tokenizer.ggml.pre"] == "gpt-2"
    assert kv["tokenizer.ggml.bos_token_id"] == 256 == kv["tokenizer.ggml.eos_token_id"]
    assert kv["tokenizer.ggml.add_bos_token"] is True and kv["tokenizer.ggml.clean_spaces"] is False
    assert len(kv["tokenizer.ggml.tokens"]) == cfg.vocab_size == len(kv["tokenizer.ggml.token_type"])
    assert len(kv["tokenizer.ggml.merges"]) == len(tok.merges)
    assert "output.weight" not in ts  # tied embeddings
    st = m.state_dict()
    np.testing.assert_array_equal(ts["token_embd.weight"][2], st["wte.weight"].numpy())
    np.testing.assert_array_equal(ts["blk.1.ffn_down.weight"][2], st["blocks.1.mlp.w_down.weight"].numpy())
    assert ts["blk.0.attn_q.weight"][0] == (cfg.n_head * cfg.head_dim, cfg.n_embd)
    assert ts["blk.0.attn_k.weight"][0] == (cfg.n_kv_head * cfg.head_dim, cfg.n_embd)
    assert ts["blk.0.ffn_gate.weight"][0] == (cfg.swiglu_hidden, cfg.n_embd)
    assert ts["output_norm.weight"][1] == ge.GGML_F32
    # q/k rows are permuted rotate-half -> consecutive pairs; undoing it gives the original weights
    q = ts["blk.0.attn_q.weight"][2]
    hd, half = cfg.head_dim, cfg.head_dim // 2
    orig = st["blocks.0.attn.q_proj.weight"].numpy()
    for h in range(cfg.n_head):
        for i in range(half):
            for j in range(2):
                np.testing.assert_array_equal(q[h * hd + 2 * i + j], orig[h * hd + j * half + i])


def test_untied_embeddings_write_output_tensor(tmp_path):
    tok = _tok()
    cfg = _cfg(tok, tie_weights=False)
    m = _model(cfg)
    out, _ = _export(tmp_path, cfg, tok, m, "f32")
    _, ts = ge.read_back(out)
    np.testing.assert_array_equal(ts["output.weight"][2], m.lm_head.weight.detach().numpy())
    assert not np.array_equal(ts["output.weight"][2], ts["token_embd.weight"][2])


@pytest.mark.parametrize("quant,tol", [("f16", 2e-3), ("q8_0", 2e-2), ("q4_0", 0.16)])
def test_quantized_weights_roundtrip(tmp_path, quant, tol):
    tok = _tok()
    cfg = _cfg(tok)
    m = _model(cfg)
    out, rep = _export(tmp_path, cfg, tok, m, quant)
    kv, ts = ge.read_back(out)
    assert kv["general.file_type"] == ge.FTYPE[quant]
    assert all(t[1] == ge.GGML_F32 for n, t in ts.items() if n.endswith("norm.weight"))  # 1-D stays f32
    want = {"f16": ge.GGML_F16, "q8_0": ge.GGML_Q8_0, "q4_0": ge.GGML_Q4_0}[quant]
    assert ts["blk.0.ffn_up.weight"][1] == want
    w = m.state_dict()["blocks.0.mlp.w_up.weight"].numpy()
    got = ts["blk.0.ffn_up.weight"][2]
    assert np.abs(got - w).max() <= tol * np.abs(w).max()


@pytest.mark.parametrize("quant", ["q8_0", "q4_0"])
def test_block_quant_falls_back_to_f16_when_row_not_multiple_of_32(tmp_path, quant):
    tok = _tok()
    cfg = _cfg(tok, n_embd=48, n_head=4, n_kv_head=2)  # 48 % 32 != 0
    m = _model(cfg)
    out, rep = _export(tmp_path, cfg, tok, m, quant)
    assert rep["tensor_types"]["blk.0.attn_q.weight"] == "f16"
    assert len(rep["warnings"]) == 1
    assert "not a multiple of 32" in rep["warnings"][0] and quant in rep["warnings"][0]
    assert ge.read_back(out)[0]["general.file_type"] == ge.FTYPE["f16"]


def test_q8_0_block_format():
    rng = np.random.default_rng(0)
    w = rng.normal(size=(3, 64)).astype(np.float32)
    raw = ge.quantize_q8_0(w)
    assert len(raw) == 3 * 2 * 34
    back = ge.dequantize_q8_0(raw, w.size).reshape(w.shape)
    assert np.abs(back - w).max() <= np.abs(w).max() / 127 * 0.51 + 1e-3
    d = np.frombuffer(raw[:2], dtype="<f2")[0]
    assert float(d) == pytest.approx(np.abs(w[0, :32]).max() / 127, rel=1e-3)


def test_q4_0_block_format_and_zero_block():
    rng = np.random.default_rng(1)
    w = rng.normal(size=(3, 64)).astype(np.float32)
    w[2, :32] = 0.0  # zero block must stay exact zero without NaN/Inf
    raw = ge.quantize_q4_0(w)
    assert len(raw) == 3 * 2 * 18
    back = ge.dequantize_q4_0(raw, w.size).reshape(w.shape)
    assert np.all(back[2, :32] == 0.0)
    assert np.isfinite(back).all()
    for blk_idx in range(4):
        row, col = divmod(blk_idx, 2)
        orig_blk = w[row, col * 32 : (col + 1) * 32]
        got_blk = back[row, col * 32 : (col + 1) * 32]
        max_idx = int(np.argmax(np.abs(orig_blk)))
        expected_d = float(orig_blk[max_idx] / -8.0)
        d = float(np.frombuffer(raw[blk_idx * 18 : blk_idx * 18 + 2], dtype="<f2")[0])
        assert d == pytest.approx(expected_d, rel=2e-3, abs=1e-4)
        # Every element within ~0.55 quantization step (and dominant extreme exact up to f16 scale rounding)
        assert np.abs(got_blk - orig_blk).max() <= abs(expected_d) * 1.05 + 1e-3


# ------------------------------------------------------------------------------------------ refusals
@pytest.mark.parametrize(
    "kw,needle",
    [
        ({"norm": "layer"}, "norm="),
        ({"pos": "learned"}, "pos="),
        ({"mlp": "relu"}, "mlp="),
        ({"mlp": "moe"}, "mlp="),
        ({"attn": "sda"}, "attn="),
        ({"attn": "hybrid"}, "attn="),
    ],
)
def test_unsupported_variants_refused_with_bilingual_message(tmp_path, kw, needle):
    tok = _tok()
    cfg = _cfg(tok, **kw)
    with pytest.raises(ge.UnsupportedVariantError) as ei:
        ge.build_gguf(cfg, tok, {}, tmp_path / "x.gguf")
    msg = str(ei.value)
    assert needle in msg and "지원" in msg and "Unsupported" in msg
    assert not (tmp_path / "x.gguf").exists()


def test_cli_refuses_unsupported_checkpoint_nonzero_exit(tmp_path, capsys):
    tok = _tok()
    cfg = _cfg(tok, norm="layer", pos="learned")
    ck = tmp_path / "bad.pt"
    save_torch_checkpoint(ck, cfg, tok, ModernGPT(cfg), final=True)
    rc = ge.main(["--load", str(ck), "--out", str(tmp_path / "o.gguf")])
    err = capsys.readouterr().err
    assert rc == 2 and "norm=" in err and "pos=" in err and "지원" in err
    assert not (tmp_path / "o.gguf").exists()


def test_cli_exports_checkpoint(tmp_path, capsys):
    tok = _tok()
    cfg = _cfg(tok)
    ck = tmp_path / "ok.pt"
    save_torch_checkpoint(ck, cfg, tok, _model(cfg), final=True)
    assert ge.main(["--load", str(ck), "--out", str(tmp_path / "o.gguf"), "--quant", "f16"]) == 0
    out = capsys.readouterr().out
    assert "GGUF_OUT=" in out and (tmp_path / "o.gguf").stat().st_size > 0
    assert ge.main(["--load", str(ck), "--out", str(tmp_path / "q4.gguf"), "--quant", "q4_0"]) == 0
    q4_out = capsys.readouterr().out
    assert "GGUF_OUT=" in q4_out and "'q4_0'" in q4_out
    assert (tmp_path / "q4.gguf").stat().st_size < (tmp_path / "o.gguf").stat().st_size
    assert ge.main(["--load", str(tmp_path / "missing.pt"), "--out", str(tmp_path / "p.gguf")]) == 1


# ------------------------------------------------------------------------------------------ file safety
def _ckpt(tmp_path, name="ck.pt", **kw):
    tok = _tok()
    cfg = _cfg(tok, **kw)
    ck = tmp_path / name
    save_torch_checkpoint(ck, cfg, tok, _model(cfg), final=True)
    return ck


def test_out_equal_to_load_is_refused_and_checkpoint_survives(tmp_path, capsys):
    ck = _ckpt(tmp_path)
    before = ck.read_bytes()
    for out in (ck, ck.parent / "." / ck.name):
        assert ge.main(["--load", str(ck), "--out", str(out), "--force"]) == 2
        assert "같은 파일" in capsys.readouterr().err
    link = tmp_path / "link.gguf"
    link.symlink_to(ck)
    assert ge.main(["--load", str(ck), "--out", str(link), "--force"]) == 2
    assert ck.read_bytes() == before and not ck.is_symlink()


def test_existing_out_needs_force_and_failure_keeps_it(tmp_path, capsys, monkeypatch):
    ck = _ckpt(tmp_path)
    out = tmp_path / "o.gguf"
    out.write_bytes(b"precious")
    assert ge.main(["--load", str(ck), "--out", str(out)]) == 2
    assert "--force" in capsys.readouterr().err and out.read_bytes() == b"precious"
    monkeypatch.setattr(Path, "replace", lambda self, target: (_ for _ in ()).throw(OSError("boom")))
    assert ge.main(["--load", str(ck), "--out", str(out), "--force"]) == 1
    monkeypatch.undo()
    assert out.read_bytes() == b"precious" and not list(tmp_path.glob("*.tmp"))
    assert ge.main(["--load", str(ck), "--out", str(out), "--force"]) == 0
    assert out.read_bytes()[:4] == b"GGUF"
    # an existing file reached through a symlink is protected too
    other = tmp_path / "real.gguf"
    other.write_bytes(b"keep")
    lnk = tmp_path / "l.gguf"
    lnk.symlink_to(other)
    assert ge.main(["--load", str(ck), "--out", str(lnk)]) == 2 and other.read_bytes() == b"keep"


def test_loading_a_gguf_or_garbage_gives_clean_message(tmp_path, capsys):
    ck = _ckpt(tmp_path)
    g = tmp_path / "a.gguf"
    assert ge.main(["--load", str(ck), "--out", str(g)]) == 0
    capsys.readouterr()
    junk = tmp_path / "junk.pt"
    junk.write_bytes(b"not a pickle at all")
    for bad in (g, junk):
        assert ge.main(["--load", str(bad), "--out", str(tmp_path / "x.gguf")]) == 2
        err = capsys.readouterr().err
        assert "MiniBrain" in err and "weights_only=False" not in err and "Traceback" not in err
        assert not (tmp_path / "x.gguf").exists()
    plain = tmp_path / "plain.pt"
    torch.save({"a": 1}, plain)
    assert ge.main(["--load", str(plain), "--out", str(tmp_path / "x.gguf")]) == 2


def test_disk_full_exit_code(tmp_path, capsys, monkeypatch):
    ck = _ckpt(tmp_path)
    monkeypatch.setattr(ge.hw, "free_disk_bytes", lambda p: 1000)
    assert ge.main(["--load", str(ck), "--out", str(tmp_path / "o.gguf")]) == 28
    assert "디스크" in capsys.readouterr().err and not (tmp_path / "o.gguf").exists()


def test_enospc_while_writing_maps_to_exit_28_and_keeps_old_file(tmp_path, capsys, monkeypatch):
    import errno as _errno

    ck = _ckpt(tmp_path)
    out = tmp_path / "o.gguf"
    out.write_bytes(b"old")

    def full(self, target):
        raise OSError(_errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(Path, "replace", full)
    assert ge.main(["--load", str(ck), "--out", str(out), "--force"]) == 28
    assert "디스크" in capsys.readouterr().err
    monkeypatch.undo()
    assert out.read_bytes() == b"old" and not list(tmp_path.glob("*.tmp"))


def test_q8_0_with_f16_fallback_records_honest_file_type(tmp_path):
    tok = _tok()
    cfg = _cfg(tok, n_embd=48)
    m = _model(cfg)
    out, rep = _export(tmp_path, cfg, tok, m, "q8_0")
    assert len(rep["warnings"]) == 1  # one summary line, not one per tensor
    assert ge.read_back(out)[0]["general.file_type"] == ge.FTYPE["f16"]


def test_assert_same_tokenizer_compares_pretok():
    from minibrain.train_torch import assert_same_tokenizer

    leg, g2 = _tok("legacy"), _tok("gpt2")
    assert_same_tokenizer(leg.to_dict(), leg, "x")  # old checkpoints (no pretok key) vs legacy data: fine
    assert_same_tokenizer(g2.to_dict(), g2, "x")
    twin = ByteBPETokenizer(g2.merges, pretok="legacy")  # same merges, different splitter
    with pytest.raises(ValueError, match="pre-tokenizer"):
        assert_same_tokenizer(g2.to_dict(), twin, "x")
    with pytest.raises(ValueError):
        assert_same_tokenizer(twin.to_dict(), g2, "x")


def test_eos_text_is_recognised_end_of_generation_name():
    assert ge.BOS_TEXT == "<|endoftext|>"


# ------------------------------------------------------------------------------------------ tokenizer
def test_bytes_to_unicode_is_a_bijection_onto_printable_chars():
    m = ge.bytes_to_unicode()
    assert len(m) == 256 and len(set(m.values())) == 256
    assert m[ord("a")] == "a" and m[ord(" ")] == "Ġ" and m[ord("\n")] == "Ċ"
    assert all(c.isprintable() and not c.isspace() for c in m.values())


def test_token_tables_match_tokenizer():
    tok = _tok()
    tokens, types, merges = ge.tokenizer_tables(tok, tok.vocab_size + 5)
    u2b = {v: k for k, v in ge.bytes_to_unicode().items()}
    for i in range(256, tok.vocab_size):
        if i == 256:
            assert tokens[i] == ge.BOS_TEXT and types[i] == ge.TOK_CONTROL
        else:
            assert bytes(u2b[c] for c in tokens[i]) == tok.token_bytes[i]
    assert tokens[tok.vocab_size] == f"<|unused_{tok.vocab_size}|>" and types[-1] == ge.TOK_UNUSED
    a, b, nid = tok.merges[0]
    assert merges[0] == f"{tokens[a]} {tokens[b]}" and tokens[nid] == tokens[a] + tokens[b]
    assert len(set(tokens)) == len(tokens)


def test_duplicate_token_text_is_refused():
    # two different merge paths to the same bytes: (a,b)->257, (b,c)->258, (257,c)->259, (a,258)->260 spell "abc" twice
    a, b, c = ord("a"), ord("b"), ord("c")
    tok = ByteBPETokenizer([(a, b, 257), (b, c, 258), (257, c, 259), (a, 258, 260)])
    with pytest.raises(ge.TokenizerExportError):
        ge.tokenizer_tables(tok, tok.vocab_size)


def test_legacy_tokenizer_warns_and_strict_refuses(tmp_path):
    tok = _tok("legacy")
    cfg = _cfg(tok)
    m = _model(cfg)
    _, rep = _export(tmp_path, cfg, tok, m, "f32")
    assert rep["warnings"] and "gpt2" in rep["warnings"][0]
    with pytest.raises(ge.TokenizerExportError):
        ge.build_gguf(cfg, tok, m.state_dict(), tmp_path / "s.gguf", strict_tokenizer=True)


def test_pretok_default_is_unchanged_and_gpt2_is_opt_in():
    legacy = _tok("legacy")
    assert "pretok" not in legacy.to_dict()  # existing tokenizer files / checkpoints stay byte-identical
    assert ByteBPETokenizer.from_dict(legacy.to_dict()).pretok == "legacy"
    assert ByteBPETokenizer.train(TEXT, vocab_size=300).to_dict() == legacy.to_dict()
    g = _tok("gpt2")
    assert g.to_dict()["pretok"] == "gpt2" and ByteBPETokenizer.from_dict(g.to_dict()).pretok == "gpt2"
    s = "Hello, world! 안녕하세요 반갑습니다\n"
    assert g.decode(g.encode(s)) == s and legacy.decode(legacy.encode(s)) == s
    assert g.encode(s) != legacy.encode(s)
    with pytest.raises(ValueError):
        ByteBPETokenizer([], pretok="nope")


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Hello, world", ["Hello", ",", " world"]),
        ("it's we're I'll x'y", ["it", "'s", " we", "'re", " I", "'ll", " x", "'", "y"]),
        ("a  b", ["a", " ", " b"]),
        ("a\n\n b", ["a", "\n\n", " b"]),
        ("x  ", ["x", "  "]),
        ("12.5kg", ["12", ".", "5", "kg"]),
        ("안녕하세요 반갑습니다", ["안녕하세요", " 반갑습니다"]),
        ("a b　", ["a", " ", "b", "　"]),
    ],
)
def test_gpt2_chunks_known_cases(text, expected):
    assert gpt2_chunks(text) == expected
    assert "".join(gpt2_chunks(text)) == text


def test_gpt2_chunks_matches_regex_package_if_installed():
    regex = pytest.importorskip("regex")
    pat = regex.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+")
    import random

    rng = random.Random(3)
    alpha = list("ab Z09.,!?'\"\n\t  ") + ["s", "re", "ll", "한", "é", " ", "　", "٣", "½", "😀", "_"]
    for _ in range(500):
        s = "".join(rng.choice(alpha) for _ in range(rng.randint(0, 16)))
        assert gpt2_chunks(s) == pat.findall(s), s


# ------------------------------------------------------------------------------------------ llama semantics (numpy)
def _rms(x, w, eps):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w


def numpy_llama_logits(path: Path, ids: list[int]) -> np.ndarray:
    """Independent reference decoder of the GGUF using llama.cpp's documented `llama` semantics: RoPE on consecutive pairs
    (2i, 2i+1), freq_base from the file, GQA, SwiGLU, tied output when output.weight is absent."""
    kv, ts = ge.read_back(path)
    t = {k: v[2].astype(np.float64) for k, v in ts.items()}
    nh, nkv = kv["llama.attention.head_count"], kv["llama.attention.head_count_kv"]
    d, eps, base = kv["llama.embedding_length"], kv["llama.attention.layer_norm_rms_epsilon"], kv["llama.rope.freq_base"]
    hd = d // nh
    n = len(ids)
    x = t["token_embd.weight"][ids]
    pos = np.arange(n)[:, None]
    ang = pos * base ** (-2.0 * np.arange(hd // 2) / hd)[None, :]
    cos, sin = np.cos(ang), np.sin(ang)

    def rope(v):  # v: [n, heads, hd]; pairs (2i, 2i+1)
        a, b = v[..., 0::2], v[..., 1::2]
        out = np.empty_like(v)
        out[..., 0::2] = a * cos[:, None, :] - b * sin[:, None, :]
        out[..., 1::2] = a * sin[:, None, :] + b * cos[:, None, :]
        return out

    mask = np.triu(np.full((n, n), -np.inf), 1)
    for i in range(kv["llama.block_count"]):
        h = _rms(x, t[f"blk.{i}.attn_norm.weight"], eps)
        q = rope((h @ t[f"blk.{i}.attn_q.weight"].T).reshape(n, nh, hd))
        k = rope((h @ t[f"blk.{i}.attn_k.weight"].T).reshape(n, nkv, hd))
        v = (h @ t[f"blk.{i}.attn_v.weight"].T).reshape(n, nkv, hd)
        k, v = np.repeat(k, nh // nkv, axis=1), np.repeat(v, nh // nkv, axis=1)
        s = np.einsum("qhd,khd->hqk", q, k) / np.sqrt(hd) + mask
        p = np.exp(s - s.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        x = x + np.einsum("hqk,khd->qhd", p, v).reshape(n, d) @ t[f"blk.{i}.attn_output.weight"].T
        h = _rms(x, t[f"blk.{i}.ffn_norm.weight"], eps)
        g, u = h @ t[f"blk.{i}.ffn_gate.weight"].T, h @ t[f"blk.{i}.ffn_up.weight"].T
        x = x + (g / (1 + np.exp(-g)) * u) @ t[f"blk.{i}.ffn_down.weight"].T
    x = _rms(x, t["output_norm.weight"], eps)
    return x @ t.get("output.weight", t["token_embd.weight"]).T


@pytest.mark.parametrize("kw", [{}, {"n_kv_head": 4}, {"n_kv_head": 1, "tie_weights": False}, {"rope_theta": 500.0, "n_head": 2, "n_kv_head": 1}])
def test_exported_file_follows_llama_semantics_and_matches_pytorch(tmp_path, kw):
    tok = _tok()
    cfg = _cfg(tok, **kw)
    m = _model(cfg, seed=3)
    out, _ = _export(tmp_path, cfg, tok, m, "f32")
    ids = [256] + tok.encode("Hello, world! 안녕하세요")
    ids = ids[: cfg.block_size]
    with torch.no_grad():
        ref = m(torch.tensor([ids]))[0][0].numpy()
    got = numpy_llama_logits(out, ids)
    assert np.abs(got - ref).max() < 2e-4 * max(1.0, np.abs(ref).max())
    assert (got.argmax(1) == ref.argmax(1)).all()


def test_skipping_the_rope_row_permutation_would_be_wrong(tmp_path, monkeypatch):
    tok = _tok()
    cfg = _cfg(tok)
    m = _model(cfg, seed=3)
    monkeypatch.setattr(ge, "permute_rope_rows", lambda w, n: w)
    out, _ = _export(tmp_path, cfg, tok, m, "f32")
    ids = [256] + tok.encode("Hello, world!")
    with torch.no_grad():
        ref = m(torch.tensor([ids]))[0][0].numpy()
    assert np.abs(numpy_llama_logits(out, ids) - ref).max() > 0.1


# ------------------------------------------------------------------------------------------ real llama.cpp
@pytest.mark.parametrize("quant,tol", [("f32", 5e-2), ("f16", 0.1), ("q8_0", 1.0)])
def test_real_llama_cpp_loads_and_matches_pytorch(tmp_path, quant, tol):
    llama_cpp = pytest.importorskip("llama_cpp", reason="llama-cpp-python not installed: real llama.cpp loading not tested")
    tok = _tok("gpt2")
    cfg = _cfg(tok, block_size=96, n_embd=64)
    m = _model(cfg, seed=5)
    out, _ = _export(tmp_path, cfg, tok, m, quant)
    llm = llama_cpp.Llama(model_path=str(out), n_ctx=96, logits_all=True, verbose=False, n_threads=1)
    for text in ["Hello, world! It's tiny.", "안녕하세요 반갑습니다. 한국어", "x" * 40 + " end"]:
        ids = llm.tokenize(text.encode("utf-8"), add_bos=True, special=False)
        assert ids == [256] + tok.encode(text)  # tokenizer parity (gpt2 pre-tokenizer)
        llm.reset()
        llm.eval(ids)
        got = np.array(llm.scores[: len(ids)])
        with torch.no_grad():
            ref = m(torch.tensor([ids]))[0][0].numpy()
        assert np.abs(got - ref).max() < tol
        if quant != "q8_0":
            assert (got.argmax(1) == ref.argmax(1)).all()
        assert llm.detokenize(ids[1:]).decode("utf-8") == text
