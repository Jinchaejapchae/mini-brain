"""Cross-language parity tests verifying the Pure-Rust `minibrain-rs` GGUF runtime against PyTorch `ModernGPT`."""

from __future__ import annotations

import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch", reason="PyTorch is required to build test GGUF weights")

from minibrain.bpe import BOS_ID, FIRST_MERGE_ID, ByteBPETokenizer  # noqa: E402
from minibrain.config import ModelConfig, build_config  # noqa: E402
from minibrain.model_torch import ModernGPT  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUST_DIR = ROOT / "rust"
RUST_MANIFEST = RUST_DIR / "Cargo.toml"
CORPUS = (
    "MiniBrain builds small language models in Python and runs them in Rust. "
    "Hello, world! It's tiny, they're fast, we'll check contractions & 1234 numbers. "
    "안녕하세요 반갑습니다. 한국어 토크나이저와 추론 결과를 검증합니다.\n"
) * 6


def _cargo_bin_name() -> str:
    return "minibrain-rs.exe" if sys.platform == "win32" else "minibrain-rs"


@pytest.fixture(scope="module")
def rust_bin() -> Path:
    if shutil.which("cargo") is None:
        pytest.skip("cargo not installed: skipping Rust inference parity tests")
    res = subprocess.run(
        ["cargo", "build", "--manifest-path", str(RUST_MANIFEST)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        pytest.fail(f"cargo build failed:\n{res.stdout}\n{res.stderr}")
    exe = RUST_DIR / "target" / "debug" / _cargo_bin_name()
    if not exe.exists():
        pytest.fail(f"compiled binary not found at {exe}")
    return exe


def _bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def _tok_tables(tok: ByteBPETokenizer, vocab_size: int) -> tuple[list[str], list[int], list[str]]:
    b2u = _bytes_to_unicode()
    spell = lambda raw: "".join(b2u[b] for b in raw)  # noqa: E731
    tokens = [""] * vocab_size
    types = [5] * vocab_size
    for i in range(256):
        tokens[i] = spell(bytes([i]))
        types[i] = 1
    tokens[BOS_ID] = "<|endoftext|>"
    types[BOS_ID] = 3
    merges: list[str] = []
    for a, b, nid in tok.merges:
        tokens[nid] = spell(tok.token_bytes[nid])
        types[nid] = 1
        merges.append(f"{tokens[a]} {tokens[b]}")
    for i in range(tok.vocab_size, vocab_size):
        tokens[i] = f"<|unused_{i}|>"
    return tokens, types, merges


def _permute_rope_torch(w: torch.Tensor, n_head: int) -> torch.Tensor:
    hd = w.shape[0] // n_head
    return w.reshape(n_head, 2, hd // 2, *w.shape[1:]).transpose(1, 2).reshape(w.shape).contiguous()


def _encode_tensor_torch(t: torch.Tensor, quant: str) -> tuple[int, bytes]:
    a = t.detach().to("cpu", dtype=torch.float32).contiguous()
    if a.ndim == 1 or quant == "f32":
        vals = a.reshape(-1).tolist()
        return 0, struct.pack(f"<{len(vals)}f", *vals)
    if quant == "q8_0" and a.shape[-1] % 32 == 0:
        flat = a.reshape(-1, 32)
        amax = flat.abs().amax(dim=1)
        d = amax / 127.0
        inv = torch.where(d != 0, 1.0 / torch.where(d != 0, d, 1.0), 0.0)
        scaled = flat * inv[:, None]
        q = torch.clamp(torch.sign(scaled) * torch.floor(torch.abs(scaled) + 0.5), -127, 127).to(torch.int8)
        d_i16 = d.to(torch.float16).view(torch.int16).tolist()
        q_rows = q.tolist()
        out = bytearray()
        for scale_bits, row_q in zip(d_i16, q_rows):
            out.extend(struct.pack("<h32b", scale_bits, *row_q))
        return 8, bytes(out)
    if quant == "q4_0" and a.shape[-1] % 32 == 0:
        flat = a.reshape(-1, 32)
        idx = flat.abs().argmax(dim=1)
        max_v = flat[torch.arange(flat.shape[0]), idx]
        d = max_v / -8.0
        inv = torch.where(d != 0, 1.0 / torch.where(d != 0, d, 1.0), 0.0)
        q = torch.clamp(torch.floor(flat * inv[:, None] + 8.5), 0, 15).to(torch.uint8)
        qs = (q[:, :16] | (q[:, 16:] << 4)).tolist()
        d_i16 = d.to(torch.float16).view(torch.int16).tolist()
        out = bytearray()
        for scale_bits, row_qs in zip(d_i16, qs):
            out.extend(struct.pack("<h16B", scale_bits, *row_qs))
        return 2, bytes(out)
    vals_i16 = a.to(torch.float16).view(torch.int16).reshape(-1).tolist()
    return 1, struct.pack(f"<{len(vals_i16)}h", *vals_i16)


def _dequantize_q4_0_torch(t: torch.Tensor) -> torch.Tensor:
    """Apply the exact Q4_0 quantize -> dequantize roundtrip on a 2-D tensor (for exact Rust parity checks)."""
    a = t.detach().to("cpu", dtype=torch.float32).contiguous()
    if a.ndim == 1 or a.shape[-1] % 32 != 0:
        return a
    flat = a.reshape(-1, 32)
    idx = flat.abs().argmax(dim=1)
    max_v = flat[torch.arange(flat.shape[0]), idx]
    d = max_v / -8.0
    inv = torch.where(d != 0, 1.0 / torch.where(d != 0, d, 1.0), 0.0)
    q = torch.clamp(torch.floor(flat * inv[:, None] + 8.5), 0, 15).to(torch.int32)
    d_f16 = d.to(torch.float16).to(torch.float32)[:, None]
    return ((q - 8).to(torch.float32) * d_f16).reshape(a.shape)


def _export_torch_gguf(
    cfg: ModelConfig,
    tok: ByteBPETokenizer,
    model: ModernGPT,
    out: Path,
    quant: str = "f32",
    permute_rope: bool = True,
) -> None:
    """Pure-torch + stdlib GGUF exporter mirroring `minibrain.gguf_export` without requiring numpy."""
    state = model.state_dict()
    tokens, types, merges = _tok_tables(tok, cfg.vocab_size)

    def pack_s(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def kv(k: str, vt: int, payload: bytes) -> bytes:
        return pack_s(k) + struct.pack("<I", vt) + payload

    kvs = [
        kv("general.architecture", 8, pack_s("llama")),
        kv("general.name", 8, pack_s("minibrain-test")),
        kv("llama.context_length", 4, struct.pack("<I", cfg.block_size)),
        kv("llama.embedding_length", 4, struct.pack("<I", cfg.n_embd)),
        kv("llama.block_count", 4, struct.pack("<I", cfg.n_layer)),
        kv("llama.feed_forward_length", 4, struct.pack("<I", cfg.swiglu_hidden)),
        kv("llama.attention.head_count", 4, struct.pack("<I", cfg.n_head)),
        kv("llama.attention.head_count_kv", 4, struct.pack("<I", cfg.n_kv_head)),
        kv("llama.attention.layer_norm_rms_epsilon", 6, struct.pack("<f", 1e-6)),
        kv("llama.rope.freq_base", 6, struct.pack("<f", float(cfg.rope_theta))),
        kv("llama.rope.dimension_count", 4, struct.pack("<I", cfg.head_dim)),
        kv("llama.vocab_size", 4, struct.pack("<I", cfg.vocab_size)),
        kv("tokenizer.ggml.model", 8, pack_s("gpt2")),
        kv("tokenizer.ggml.pre", 8, pack_s("gpt-2")),
        kv("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, len(tokens)) + b"".join(pack_s(x) for x in tokens)),
        kv("tokenizer.ggml.token_type", 9, struct.pack("<IQ", 5, len(types)) + struct.pack(f"<{len(types)}i", *types)),
        kv("tokenizer.ggml.merges", 9, struct.pack("<IQ", 8, len(merges)) + b"".join(pack_s(x) for x in merges)),
        kv("tokenizer.ggml.bos_token_id", 4, struct.pack("<I", BOS_ID)),
        kv("tokenizer.ggml.eos_token_id", 4, struct.pack("<I", BOS_ID)),
        kv("tokenizer.ggml.add_bos_token", 7, struct.pack("<B", 1)),
        kv("tokenizer.ggml.add_eos_token", 7, struct.pack("<B", 0)),
    ]

    plan: list[tuple[str, torch.Tensor]] = [
        ("token_embd.weight", state["wte.weight"]),
        ("output_norm.weight", state["norm_f.weight"]),
    ]
    if not cfg.tie_weights:
        plan.append(("output.weight", state["lm_head.weight"]))
    for i in range(cfg.n_layer):
        p = f"blocks.{i}."
        qw = state[p + "attn.q_proj.weight"]
        kw = state[p + "attn.k_proj.weight"]
        if permute_rope:
            qw = _permute_rope_torch(qw, cfg.n_head)
            kw = _permute_rope_torch(kw, cfg.n_kv_head)
        plan.extend(
            [
                (f"blk.{i}.attn_norm.weight", state[p + "norm1.weight"]),
                (f"blk.{i}.attn_q.weight", qw),
                (f"blk.{i}.attn_k.weight", kw),
                (f"blk.{i}.attn_v.weight", state[p + "attn.v_proj.weight"]),
                (f"blk.{i}.attn_output.weight", state[p + "attn.o_proj.weight"]),
                (f"blk.{i}.ffn_norm.weight", state[p + "norm2.weight"]),
                (f"blk.{i}.ffn_gate.weight", state[p + "mlp.w_gate.weight"]),
                (f"blk.{i}.ffn_down.weight", state[p + "mlp.w_down.weight"]),
                (f"blk.{i}.ffn_up.weight", state[p + "mlp.w_up.weight"]),
            ]
        )

    tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []
    for name, tensor in plan:
        gtype, raw = _encode_tensor_torch(tensor, quant)
        tensors.append((name, tuple(tensor.shape), gtype, raw))

    head = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)))
    for item in kvs:
        head += item
    offset = 0
    for name, shape, gtype, raw in tensors:
        head += pack_s(name) + struct.pack("<I", len(shape)) + struct.pack(f"<{len(shape)}Q", *reversed(shape))
        head += struct.pack("<IQ", gtype, offset)
        offset += (len(raw) + 31) // 32 * 32
    head += b"\0" * (-len(head) % 32)
    with open(out, "wb") as f:
        f.write(head)
        for _, _, _, raw in tensors:
            f.write(raw)
            f.write(b"\0" * (-len(raw) % 32))


def _make_tok_and_model(seed: int = 3, **cfg_kw: Any) -> tuple[ByteBPETokenizer, ModelConfig, ModernGPT]:
    tok = ByteBPETokenizer.train(CORPUS, vocab_size=320, min_freq=2, pretok="gpt2")
    assert tok.vocab_size > FIRST_MERGE_ID
    defaults: dict[str, Any] = {
        "vocab_size": tok.vocab_size + 16,
        "block_size": 96,
        "n_layer": 2,
        "n_head": 4,
        "n_kv_head": 2,
        "n_embd": 64,
    }
    defaults.update(cfg_kw)
    cfg = ModelConfig(**defaults)
    torch.manual_seed(seed)
    model = ModernGPT(cfg)
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim == 2:
                p.mul_(8.0)
            else:
                p.add_(torch.randn_like(p) * 0.1)
    model = model.eval()
    return tok, cfg, model


def _run_rust_json(rust_bin: Path, *args: str) -> dict[str, Any]:
    res = subprocess.run([str(rust_bin), *args], capture_output=True, text=True, check=True)
    return json.loads(res.stdout)


def test_rust_tokenizer_parity_with_python(tmp_path: Path, rust_bin: Path) -> None:
    tok, cfg, model = _make_tok_and_model(seed=1)
    gguf_path = tmp_path / "tok.gguf"
    _export_torch_gguf(cfg, tok, model, gguf_path, quant="f32")

    samples = [
        "Hello, world! It's tiny.",
        "I've you're we'll she'd he'm won't — 12345!",
        "안녕하세요 반갑습니다. 한국어 테스트 42.",
        "a   b\t\nc  ",
        "",
    ]
    for text in samples:
        py_ids = tok.encode(text, add_bos=True)
        rs = _run_rust_json(rust_bin, "tokenize", "--model", str(gguf_path), "--text", text, "--json")
        assert rs["ids"] == py_ids, f"mismatch for {text!r}: {rs['ids']} != {py_ids}"


@pytest.mark.parametrize(
    "kw,quant,max_tol,check_argmax",
    [
        ({}, "f32", 2e-4, True),
        ({"n_kv_head": 4}, "f32", 2e-4, True),
        ({"n_kv_head": 1, "tie_weights": False}, "f32", 2e-4, True),
        ({"rope_theta": 500.0, "n_head": 2, "n_kv_head": 1}, "f32", 2e-4, True),
        ({}, "f16", 0.1, True),
        ({}, "q8_0", 1.0, False),
    ],
)
def test_rust_forward_parity_across_configs_and_quants(
    tmp_path: Path,
    rust_bin: Path,
    kw: dict[str, Any],
    quant: str,
    max_tol: float,
    check_argmax: bool,
) -> None:
    tok, cfg, model = _make_tok_and_model(seed=3, **kw)
    gguf_path = tmp_path / f"model_{quant}.gguf"
    _export_torch_gguf(cfg, tok, model, gguf_path, quant=quant)

    prompt = "Hello, world! 안녕하세요 2026"
    ids = tok.encode(prompt, add_bos=True)
    with torch.no_grad():
        ref = model(torch.tensor([ids]))[0][0, -1].tolist()

    rs = _run_rust_json(
        rust_bin,
        "run",
        "--model",
        str(gguf_path),
        "--prompt",
        prompt,
        "--threads",
        "2",
        "--dump-logits-json",
    )
    assert rs["ids"] == ids
    got = rs["last_logits"]
    assert len(got) == len(ref)
    max_diff = max(abs(a - b) for a, b in zip(got, ref))
    assert max_diff < max_tol, f"quant={quant} kw={kw} max_diff={max_diff} >= {max_tol}"
    if check_argmax:
        ref_argmax = max(range(len(ref)), key=lambda i: ref[i])
        assert rs["argmax"] == ref_argmax


def test_rust_catches_missing_rope_permutation(tmp_path: Path, rust_bin: Path) -> None:
    tok, cfg, model = _make_tok_and_model(seed=3, rope_theta=500.0)
    good_path = tmp_path / "permuted.gguf"
    bad_path = tmp_path / "unpermuted.gguf"
    _export_torch_gguf(cfg, tok, model, good_path, quant="f32", permute_rope=True)
    _export_torch_gguf(cfg, tok, model, bad_path, quant="f32", permute_rope=False)

    prompt = "Hello, world! MiniBrain verifies RoPE consecutive-pair permutation over multiple token positions."
    ids = tok.encode(prompt, add_bos=True)
    with torch.no_grad():
        ref = model(torch.tensor([ids]))[0][0, -1].tolist()
    good_rs = _run_rust_json(rust_bin, "run", "--model", str(good_path), "--prompt", prompt, "--dump-logits-json")
    bad_rs = _run_rust_json(rust_bin, "run", "--model", str(bad_path), "--prompt", prompt, "--dump-logits-json")
    good_diff = max(abs(a - b) for a, b in zip(good_rs["last_logits"], ref))
    bad_diff = max(abs(a - b) for a, b in zip(bad_rs["last_logits"], ref))
    assert good_diff < 2e-4
    assert bad_diff > 0.01 and bad_diff > good_diff * 50.0


def test_rust_greedy_generation_parity(tmp_path: Path, rust_bin: Path) -> None:
    tok, cfg, model = _make_tok_and_model(seed=7)
    gguf_path = tmp_path / "gen_f32.gguf"
    _export_torch_gguf(cfg, tok, model, gguf_path, quant="f32")

    prompt = "MiniBrain runs in Rust"
    ids = tok.encode(prompt, add_bos=True)
    n_gen = 12
    with torch.no_grad():
        pt_out = model.generate(
            torch.tensor([ids]),
            max_new_tokens=n_gen,
            temperature=1e-4,
            top_k=1,
            eos_id=None,
            use_cache=True,
        )[0].tolist()
    pt_gen = pt_out[len(ids) :]

    rs = _run_rust_json(
        rust_bin,
        "run",
        "--model",
        str(gguf_path),
        "--prompt",
        prompt,
        "--max-tokens",
        str(n_gen),
        "--temperature",
        "0",
        "--ignore-eos",
        "--threads",
        "2",
        "--dump-logits-json",
    )
    assert rs["generated_ids"] == pt_gen


def test_rust_low_tier_nano_smoke(tmp_path: Path, rust_bin: Path) -> None:
    tok = ByteBPETokenizer.train(CORPUS, vocab_size=512, min_freq=2, pretok="gpt2")
    cfg = build_config("nano", vocab_size=2048)
    torch.manual_seed(11)
    model = ModernGPT(cfg).eval()
    gguf_path = tmp_path / "nano_f16.gguf"
    _export_torch_gguf(cfg, tok, model, gguf_path, quant="f16")

    insp = subprocess.run(
        [str(rust_bin), "inspect", "--model", str(gguf_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "n_layer=4 n_embd=192" in insp.stdout
    assert "KV_CACHE_KB=" in insp.stdout

    run = subprocess.run(
        [
            str(rust_bin),
            "run",
            "--model",
            str(gguf_path),
            "--prompt",
            "안녕하세요",
            "--max-tokens",
            "8",
            "--temperature",
            "0",
            "--stats",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "DECODE_TOK_PER_SEC=" in run.stderr


def test_rust_q4_0_exact_dequant_parity_and_nano_size(tmp_path: Path, rust_bin: Path) -> None:
    tok, cfg, model = _make_tok_and_model(seed=9)
    gguf_path = tmp_path / "model_q4_0.gguf"
    _export_torch_gguf(cfg, tok, model, gguf_path, quant="q4_0")

    # Build a PyTorch model holding the exact dequantized Q4_0 weights: Rust Q4_0 must match it within < 2e-4
    deq_model = ModernGPT(cfg).eval()
    with torch.no_grad():
        src_sd = model.state_dict()
        deq_sd = {k: _dequantize_q4_0_torch(v) for k, v in src_sd.items()}
        deq_model.load_state_dict(deq_sd)

    prompt = "Hello, world! 안녕하세요 Q4_0"
    ids = tok.encode(prompt, add_bos=True)
    with torch.no_grad():
        ref = deq_model(torch.tensor([ids]))[0][0, -1].tolist()
    rs = _run_rust_json(rust_bin, "run", "--model", str(gguf_path), "--prompt", prompt, "--threads", "2", "--dump-logits-json")
    assert rs["ids"] == ids
    max_diff = max(abs(a - b) for a, b in zip(rs["last_logits"], ref))
    assert max_diff < 2e-4, f"q4_0 Rust vs dequantized PyTorch max_diff={max_diff}"
    assert rs["argmax"] == max(range(len(ref)), key=lambda i: ref[i])

    # Low-tier nano (vocab 2048, ~2.02M params) exported as pure Q4_0 must fit under 1.3 MB
    nano_tok = ByteBPETokenizer.train(CORPUS, vocab_size=512, min_freq=2, pretok="gpt2")
    nano_cfg = build_config("nano", vocab_size=2048)
    torch.manual_seed(13)
    nano_model = ModernGPT(nano_cfg).eval()
    nano_q4 = tmp_path / "nano_q4_0.gguf"
    _export_torch_gguf(nano_cfg, nano_tok, nano_model, nano_q4, quant="q4_0")
    assert nano_q4.stat().st_size < 1_300_000
    insp = subprocess.run([str(rust_bin), "inspect", "--model", str(nano_q4)], capture_output=True, text=True, check=True)
    assert "q4_0:" in insp.stdout


@pytest.mark.parametrize("quant", ["f16", "q8_0", "q4_0"])
def test_rust_official_gguf_export_parity(tmp_path: Path, rust_bin: Path, quant: str) -> None:
    pytest.importorskip("numpy", reason="numpy is required by minibrain.gguf_export")
    from minibrain.gguf_export import build_gguf

    tok, cfg, model = _make_tok_and_model(seed=5, block_size=96)
    out = tmp_path / f"official_{quant}.gguf"
    rep = build_gguf(cfg, tok, model.state_dict(), out, quant=quant)
    assert rep["warnings"] == []

    prompt = "안녕하세요 MiniBrain"
    ids = tok.encode(prompt, add_bos=True)
    rs = _run_rust_json(rust_bin, "run", "--model", str(out), "--prompt", prompt, "--dump-logits-json")
    assert rs["ids"] == ids

    if quant == "q4_0":
        deq_model = ModernGPT(cfg).eval()
        with torch.no_grad():
            deq_model.load_state_dict({k: _dequantize_q4_0_torch(v) for k, v in model.state_dict().items()})
            ref = deq_model(torch.tensor([ids]))[0][0, -1].tolist()
        max_diff = max(abs(a - b) for a, b in zip(rs["last_logits"], ref))
        assert max_diff < 2e-4
        assert rs["argmax"] == max(range(len(ref)), key=lambda i: ref[i])
    else:
        with torch.no_grad():
            ref = model(torch.tensor([ids]))[0][0, -1].tolist()
        max_diff = max(abs(a - b) for a, b in zip(rs["last_logits"], ref))
        tol = 0.1 if quant == "f16" else 1.0
        assert max_diff < tol
        if quant == "f16":
            assert rs["argmax"] == max(range(len(ref)), key=lambda i: ref[i])
