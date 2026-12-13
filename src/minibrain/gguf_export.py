"""Export a MiniBrain checkpoint (the project's OWN from-scratch ModernGPT) to a llama.cpp-loadable GGUF.

Only the plain Llama-style variant is exportable: ``norm="rms"``, ``pos="rope"``, ``mlp="swiglu"``, ``attn="gqa"``.
That is what every tier (low/mid/high) uses unless the hybrid/sda/moe options are chosen. The file is written with
``general.architecture = "llama"`` by a small built-in GGUF v3 writer (no gguf-py, no llama.cpp convert script, only
numpy + torch for reading the checkpoint). ``python -m minibrain.gguf_export --load ckpt.pt --out model.gguf``.

Exact mapping (verified against the llama.cpp sources and by loading the files in llama.cpp, see tests/ and README)
-------------------------------------------------------------------------------------------------------------------
Checkpoint (train_torch.save_torch_checkpoint, ``torch.load(weights_only=True)``): dict with ``config`` (ModelConfig
dict), ``tokenizer`` (ByteBPETokenizer.to_dict) and ``weights`` (ModernGPT.state_dict). Tensors (torch ``[out, in]``
row-major == GGUF ``ne = [in, out]``):

    wte.weight                    -> token_embd.weight          [vocab, n_embd]
    lm_head.weight                -> output.weight              only when cfg.tie_weights is False (tied: omitted;
                                                                llama.cpp then reuses token_embd.weight)
    norm_f.weight                 -> output_norm.weight         f32
    blocks.N.norm1.weight         -> blk.N.attn_norm.weight     f32
    blocks.N.attn.q_proj.weight   -> blk.N.attn_q.weight        ROWS PERMUTED (see below)
    blocks.N.attn.k_proj.weight   -> blk.N.attn_k.weight        ROWS PERMUTED (see below)
    blocks.N.attn.v_proj.weight   -> blk.N.attn_v.weight
    blocks.N.attn.o_proj.weight   -> blk.N.attn_output.weight
    blocks.N.norm2.weight         -> blk.N.ffn_norm.weight      f32
    blocks.N.mlp.w_gate.weight    -> blk.N.ffn_gate.weight      SwiGLU: down(silu(gate(x)) * up(x))
    blocks.N.mlp.w_up.weight      -> blk.N.ffn_up.weight
    blocks.N.mlp.w_down.weight    -> blk.N.ffn_down.weight
    (no biases anywhere; RMSNorm eps 1e-6 -> llama.attention.layer_norm_rms_epsilon)

RoPE. model_torch.apply_rope is ROTATE-HALF: pair i is (x[i], x[i + head_dim/2]), angle = pos * theta^(-2i/head_dim),
theta = cfg.rope_theta (default 10000) -> llama.rope.freq_base. llama.cpp's ``llama`` architecture uses
LLAMA_ROPE_TYPE_NORM (pairs of CONSECUTIVE values (2i, 2i+1)), the opposite convention (the NEOX/rotate-half type is
used by other architectures). So the rows of q_proj and k_proj are permuted per head, exactly what llama.cpp's own
HF converter does: new row 2i+j of a head = old row j*half+i. The attention scores are invariant to this joint
permutation of q and k within a head, so no other tensor changes. (A common assumption that llama.cpp is rotate-half
for ``llama`` is wrong; the numerical comparison fails by O(1) if the permutation is skipped.)

GQA: llama.head_count = n_head, llama.attention.head_count_kv = n_kv_head; kv head g serves query heads
g*n_rep..(g+1)*n_rep-1 in both (repeat_interleave), identical. Attention scale 1/sqrt(head_dim) in both.

Tokenizer (byte-level BPE, minibrain.bpe): id 0..255 = raw bytes, 256 = <BOS>/<EOS> (the same id; training prepends it
to every document), 257+ = merges in rank order. In the GGUF: ``tokenizer.ggml.model = "gpt2"``, tokens spelled in
GPT-2's byte-to-unicode alphabet (bytes_to_unicode), ``tokenizer.ggml.merges`` = ``"A B"`` in rank order (same
lowest-rank-first algorithm), id 256 is the CONTROL token ``<|endoftext|>`` (bos = eos = 256, ``add_bos_token`` true like
``tok.encode(..., add_bos=True)`` used by every training and sampling path), ids beyond the tokenizer (vocab_size
larger than 257 + merges) are filled with UNUSED placeholders, ``clean_spaces`` is false (our decode is lossless).
Two different merges must not spell the same bytes (llama.cpp keys tokens by text); the exporter refuses if they do.

PRE-TOKENIZER MISMATCH (important). minibrain.bpe splits text with ``CHUNK_RE = \\S+[ \\t]*|[ \\t]+|\\n+`` (a word keeps its
punctuation and its TRAILING spaces, merges never cross a chunk). llama.cpp has no custom-regex key; ``tokenizer.ggml.pre``
selects a built-in regex and ``"gpt-2"``/``"default"`` differ from CHUNK_RE (GPT-2: ``'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+|
 ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)``: LEADING space, letters/digits/punctuation split apart). For a tokenizer
trained with ``pretok="legacy"`` the vocabulary and merges load fine but llama.cpp segments text differently from
training for almost all multi-word text (see README). A tokenizer trained with ``pretok="gpt2"`` (new flag, default
unchanged) is split by the GPT-2 regex and matches llama.cpp. The exporter warns for legacy tokenizers
(``--strict-tokenizer`` turns the warning into a refusal).

Quantization: ``f32``, ``f16`` (default), ``q8_0`` (block of 32: f16 scale + 32 int8) and ``q4_0`` (block of 32: f16
scale + 16 packed nibble bytes, ggml split-half layout). Both ``q8_0`` and ``q4_0`` need row length % 32 == 0, and
other 2-D tensors fall back to f16. 1-D norm weights are always f32. Q4_K and friends are NOT written here: run
llama.cpp's ``llama-quantize`` on the f16/f32 file (K-quants need row length % 256).
"""

from __future__ import annotations

import argparse
import errno
import pickle
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .bpe import BOS_ID, FIRST_MERGE_ID, ByteBPETokenizer
from . import hw
from .config import ModelConfig
from .safeio import EXIT_DISK_FULL, DiskFullError

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
ALIGNMENT = 32
RMS_EPS = 1e-6  # model_torch.RMSNorm default (ModelConfig has no eps field)

# gguf value types
T_UINT32, T_INT32, T_FLOAT32, T_BOOL, T_STRING, T_ARRAY = 4, 5, 6, 7, 8, 9
# ggml tensor types
GGML_F32, GGML_F16, GGML_Q4_0, GGML_Q8_0 = 0, 1, 2, 8
# llama_ftype for general.file_type
FTYPE = {"f32": 0, "f16": 1, "q4_0": 2, "q8_0": 7}
# tokenizer.ggml.token_type
TOK_NORMAL, TOK_CONTROL, TOK_UNUSED = 1, 3, 5

QUANTS = ("f16", "f32", "q8_0", "q4_0")
BOS_TEXT = "<|endoftext|>"  # a name llama.cpp recognises as end-of-generation (any other text makes it warn at every load)


class UnsupportedVariantError(ValueError):
    """The checkpoint is not the plain Llama-style ModernGPT (bilingual message names what is unsupported)."""


class OutputPathError(ValueError):
    """--out would overwrite the checkpoint or an existing file."""


class CheckpointLoadError(ValueError):
    """--load is not a MiniBrain checkpoint (wrong or damaged file)."""


class TokenizerExportError(ValueError):
    """The tokenizer cannot be represented faithfully in a llama.cpp BPE vocabulary."""


# ------------------------------------------------------------------------------------------------ config check
def unsupported_reasons(cfg: ModelConfig) -> list[str]:
    out: list[str] = []
    if cfg.norm != "rms":
        out.append(f"norm={cfg.norm!r} (layernorm; only rmsnorm is exportable / layernorm은 내보낼 수 없음)")
    if cfg.pos != "rope":
        out.append(f"pos={cfg.pos!r} (learned positions; only rope is exportable / 학습형 위치 임베딩은 내보낼 수 없음)")
    if cfg.mlp != "swiglu":
        out.append(f"mlp={cfg.mlp!r} (only swiglu is exportable; relu and moe are not / swiglu만 가능)")
    if cfg.attn != "gqa":
        out.append(f"attn={cfg.attn!r} (sda/hybrid layers have no llama.cpp counterpart; only gqa / sda·hybrid는 불가)")
    return out


def check_supported(cfg: ModelConfig) -> None:
    reasons = unsupported_reasons(cfg)
    if reasons:
        raise UnsupportedVariantError(
            "GGUF export (llama architecture) supports only norm=rms, pos=rope, mlp=swiglu, attn=gqa. Unsupported here: "
            + "; ".join(reasons)
            + "\nGGUF 내보내기(llama 아키텍처)는 norm=rms, pos=rope, mlp=swiglu, attn=gqa 변형만 지원합니다. 지원되지 않는 항목: "
            + "; ".join(reasons)
        )


# ------------------------------------------------------------------------------------------------ tokenizer
def bytes_to_unicode() -> dict[int, str]:
    """GPT-2's reversible byte -> printable unicode char map (the alphabet of llama.cpp's byte-level BPE vocab)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def tokenizer_tables(tok: ByteBPETokenizer, vocab_size: int) -> tuple[list[str], list[int], list[str]]:
    """(token texts, token types, merges) for `vocab_size` rows of the embedding matrix."""
    if vocab_size < tok.vocab_size:
        raise TokenizerExportError(
            f"model vocab_size {vocab_size} is smaller than the tokenizer ({tok.vocab_size}) / 모델 어휘 크기가 토크나이저보다 작습니다"
        )
    b2u = bytes_to_unicode()

    def spell(raw: bytes) -> str:
        return "".join(b2u[b] for b in raw)

    tokens: list[str] = [""] * vocab_size
    types: list[int] = [TOK_UNUSED] * vocab_size
    for i in range(256):
        tokens[i] = spell(bytes([i]))
        types[i] = TOK_NORMAL
    tokens[BOS_ID] = BOS_TEXT
    types[BOS_ID] = TOK_CONTROL
    merges: list[str] = []
    for a, b, nid in tok.merges:
        if nid != FIRST_MERGE_ID + len(merges):
            raise TokenizerExportError(f"merge ids are not consecutive at id {nid} / 병합 id가 연속이 아닙니다")
        tokens[nid] = spell(tok.token_bytes[nid])
        types[nid] = TOK_NORMAL
        merges.append(f"{tokens[a]} {tokens[b]}")
    for i in range(tok.vocab_size, vocab_size):
        tokens[i] = f"<|unused_{i}|>"
    seen: dict[str, int] = {}
    for i, t in enumerate(tokens):
        if t in seen:
            raise TokenizerExportError(
                f"tokens {seen[t]} and {i} spell the same bytes ({t!r}); llama.cpp identifies tokens by text, so this "
                f"vocabulary cannot be exported faithfully / 서로 다른 두 토큰이 같은 바이트열을 가져 내보낼 수 없습니다"
            )
        seen[t] = i
    return tokens, types, merges


# ------------------------------------------------------------------------------------------------ weights
def permute_rope_rows(w: np.ndarray, n_head: int) -> np.ndarray:
    """Rows of a q/k projection [n_head*head_dim, in]: rotate-half head layout -> llama.cpp's consecutive-pair layout."""
    rows = w.shape[0]
    hd = rows // n_head
    return w.reshape(n_head, 2, hd // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def quantize_q8_0(w: np.ndarray) -> bytes:
    """ggml Q8_0: per block of 32 values an f16 scale d = max|x|/127 and 32 int8 round(x/d) (row-major, rows % 32 == 0)."""
    flat = np.ascontiguousarray(w, dtype=np.float32).reshape(-1, 32)
    amax = np.abs(flat).max(axis=1)
    d = (amax / 127.0).astype(np.float32)
    inv = np.where(d != 0, 1.0 / np.where(d != 0, d, 1.0), 0.0).astype(np.float32)
    q = np.clip(np.sign(flat * inv[:, None]) * np.floor(np.abs(flat * inv[:, None]) + 0.5), -127, 127).astype(np.int8)
    out = np.empty(flat.shape[0], dtype=np.dtype([("d", "<f2"), ("q", "i1", (32,))]))
    out["d"] = d.astype(np.float16)
    out["q"] = q
    return out.tobytes()


def dequantize_q8_0(raw: bytes, n_elems: int) -> np.ndarray:
    blk = np.frombuffer(raw, dtype=np.dtype([("d", "<f2"), ("q", "i1", (32,))]), count=n_elems // 32)
    return (blk["q"].astype(np.float32) * blk["d"].astype(np.float32)[:, None]).reshape(-1)


def quantize_q4_0(w: np.ndarray) -> bytes:
    """ggml Q4_0: per block of 32 values an f16 scale d = signed_max / -8 and 16 packed nibble bytes (split-half layout,
    row-major, row length % 32 == 0). Matches llama.cpp's ``quantize_row_q4_0_ref``."""
    flat = np.ascontiguousarray(w, dtype=np.float32).reshape(-1, 32)
    idx = np.argmax(np.abs(flat), axis=1)
    max_v = flat[np.arange(flat.shape[0]), idx]
    d = (max_v / -8.0).astype(np.float32)
    inv = np.where(d != 0, 1.0 / np.where(d != 0, d, 1.0), 0.0).astype(np.float32)
    q = np.clip(np.floor(flat * inv[:, None] + 8.5), 0, 15).astype(np.uint8)
    qs = (q[:, :16] | (q[:, 16:] << 4)).astype(np.uint8)
    out = np.empty(flat.shape[0], dtype=np.dtype([("d", "<f2"), ("qs", "u1", (16,))]))
    out["d"] = d.astype(np.float16)
    out["qs"] = qs
    return out.tobytes()


def dequantize_q4_0(raw: bytes, n_elems: int) -> np.ndarray:
    blk = np.frombuffer(raw, dtype=np.dtype([("d", "<f2"), ("qs", "u1", (16,))]), count=n_elems // 32)
    d = blk["d"].astype(np.float32)[:, None]
    qs = blk["qs"]
    lo = ((qs & 0x0F).astype(np.int32) - 8).astype(np.float32) * d
    hi = ((qs >> 4).astype(np.int32) - 8).astype(np.float32) * d
    return np.concatenate([lo, hi], axis=1).reshape(-1)


def _encode_tensor(arr: np.ndarray, quant: str) -> tuple[int, bytes, str]:
    """(ggml type, bytes, effective quant name). 1-D tensors are always f32."""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    if a.ndim == 1 or quant == "f32":
        return GGML_F32, a.tobytes(), "f32"
    if quant == "q8_0" and a.shape[-1] % 32 == 0:
        return GGML_Q8_0, quantize_q8_0(a), "q8_0"
    if quant == "q4_0" and a.shape[-1] % 32 == 0:
        return GGML_Q4_0, quantize_q4_0(a), "q4_0"
    return GGML_F16, a.astype("<f2").tobytes(), "f16"


# ------------------------------------------------------------------------------------------------ gguf writer
def _s(x: str) -> bytes:
    b = x.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _kv(key: str, vtype: int, payload: bytes) -> bytes:
    return _s(key) + struct.pack("<I", vtype) + payload


def kv_u32(key: str, v: int) -> bytes:
    return _kv(key, T_UINT32, struct.pack("<I", int(v)))


def kv_f32(key: str, v: float) -> bytes:
    return _kv(key, T_FLOAT32, struct.pack("<f", float(v)))


def kv_bool(key: str, v: bool) -> bytes:
    return _kv(key, T_BOOL, struct.pack("<B", 1 if v else 0))


def kv_str(key: str, v: str) -> bytes:
    return _kv(key, T_STRING, _s(v))


def kv_str_array(key: str, items: list[str]) -> bytes:
    return _kv(key, T_ARRAY, struct.pack("<IQ", T_STRING, len(items)) + b"".join(_s(x) for x in items))


def kv_i32_array(key: str, items: list[int]) -> bytes:
    return _kv(key, T_ARRAY, struct.pack("<IQ", T_INT32, len(items)) + struct.pack(f"<{len(items)}i", *items))


def write_gguf(path: Path, kvs: list[bytes], tensors: list[tuple[str, tuple[int, ...], int, bytes]]) -> None:
    """Write a GGUF v3 file. `tensors`: (name, numpy shape, ggml type, raw bytes); ne = reversed shape."""
    head = bytearray(GGUF_MAGIC + struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kvs)))
    for k in kvs:
        head += k
    offset = 0
    offsets: list[int] = []
    for _, _, _, data in tensors:
        offsets.append(offset)
        offset += (len(data) + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
    for (name, shape, gtype, _), off in zip(tensors, offsets):
        head += _s(name) + struct.pack("<I", len(shape)) + struct.pack(f"<{len(shape)}Q", *reversed(shape))
        head += struct.pack("<IQ", gtype, off)
    head += b"\0" * (-len(head) % ALIGNMENT)
    needed = len(head) + offset
    free = hw.free_disk_bytes(path.parent)
    if free is not None and free < needed + (1 << 20):
        raise DiskFullError(
            f"[오류] 디스크 공간이 부족합니다: GGUF에 {needed / 1e6:.1f} MB 필요, 여유 {free / 1e6:.1f} MB ({path.parent}). "
            f"공간을 비우고 다시 실행하세요 (종료 코드 {EXIT_DISK_FULL}).\n"
            f"[ERROR] Not enough disk space: the GGUF needs {needed / 1e6:.1f} MB, {free / 1e6:.1f} MB free in {path.parent}. "
            f"Free some space and rerun (exit code {EXIT_DISK_FULL}).",
            path=path,
            free=free,
            needed=needed,
        )
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "wb") as f:
            f.write(head)
            for _, _, _, data in tensors:
                f.write(data)
                f.write(b"\0" * (-len(data) % ALIGNMENT))
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


# ------------------------------------------------------------------------------------------------ export
def _np(state: dict[str, Any], key: str) -> np.ndarray:
    v = state[key]
    return v.detach().to("cpu").float().numpy() if hasattr(v, "detach") else np.asarray(v, dtype=np.float32)


def build_gguf(
    cfg: ModelConfig,
    tok: ByteBPETokenizer,
    state: dict[str, Any],
    out: Path,
    quant: str = "f16",
    pre: str = "gpt-2",
    name: str = "minibrain",
    strict_tokenizer: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Write `out`; returns a small report (tensor types, size, warnings). Raises UnsupportedVariantError / TokenizerExportError."""
    if quant not in QUANTS:
        raise ValueError(f"quant must be one of {QUANTS}, got {quant!r}")
    check_supported(cfg)
    out = Path(out).resolve()  # a symlink --out is followed: the real target is checked and written
    if out.exists() and not overwrite:
        raise OutputPathError(
            f"{out} already exists; refusing to overwrite it (pass --force to replace it) / 이미 있는 파일입니다. 덮어쓰려면 --force를 쓰세요"
        )
    warnings: list[str] = []
    if getattr(tok, "pretok", "legacy") != "gpt2":
        msg = (
            "tokenizer pre-tokenization is the legacy MiniBrain chunker, which differs from llama.cpp's built-in GPT-2 "
            "regex: llama.cpp will segment multi-word text differently from training (quality drops). Train new models "
            "with --pretok gpt2 / 이 토크나이저는 예전 청크 규칙이라 llama.cpp의 GPT-2 정규식과 분절이 달라 품질이 떨어집니다. "
            "새 모델은 --pretok gpt2로 학습하세요"
        )
        if strict_tokenizer:
            raise TokenizerExportError(msg)
        warnings.append(msg)
    tokens, types, merges = tokenizer_tables(tok, cfg.vocab_size)
    for k in ("q_proj", "k_proj"):
        if not any(f"blocks.0.attn.{k}.weight" == s for s in state):
            raise UnsupportedVariantError(f"checkpoint has no blocks.0.attn.{k}.weight / 체크포인트에 필요한 텐서가 없습니다")

    plan: list[tuple[str, np.ndarray]] = [("token_embd.weight", _np(state, "wte.weight"))]
    plan.append(("output_norm.weight", _np(state, "norm_f.weight")))
    if not cfg.tie_weights:
        plan.append(("output.weight", _np(state, "lm_head.weight")))
    for i in range(cfg.n_layer):
        p = f"blocks.{i}."
        plan += [
            (f"blk.{i}.attn_norm.weight", _np(state, p + "norm1.weight")),
            (f"blk.{i}.attn_q.weight", permute_rope_rows(_np(state, p + "attn.q_proj.weight"), cfg.n_head)),
            (f"blk.{i}.attn_k.weight", permute_rope_rows(_np(state, p + "attn.k_proj.weight"), cfg.n_kv_head)),
            (f"blk.{i}.attn_v.weight", _np(state, p + "attn.v_proj.weight")),
            (f"blk.{i}.attn_output.weight", _np(state, p + "attn.o_proj.weight")),
            (f"blk.{i}.ffn_norm.weight", _np(state, p + "norm2.weight")),
            (f"blk.{i}.ffn_gate.weight", _np(state, p + "mlp.w_gate.weight")),
            (f"blk.{i}.ffn_down.weight", _np(state, p + "mlp.w_down.weight")),
            (f"blk.{i}.ffn_up.weight", _np(state, p + "mlp.w_up.weight")),
        ]
    tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []
    types_used: dict[str, str] = {}
    fallback: list[str] = []
    for tname, arr in plan:
        gtype, raw, eff = _encode_tensor(arr, quant)
        if quant in ("q8_0", "q4_0") and arr.ndim == 2 and eff != quant:
            fallback.append(tname)
        types_used[tname] = eff
        tensors.append((tname, tuple(arr.shape), gtype, raw))
    if fallback:
        warnings.append(
            f"{quant} requested but {len(fallback)} tensors (e.g. {fallback[0]}, row length not a multiple of 32) are stored as f16; "
            f"general.file_type is recorded as MOSTLY_F16"
        )
    present = set(types_used.values()) - {"f32"} or {"f32"}
    file_type = FTYPE[quant] if present == {quant} or quant == "f32" else FTYPE["f16"]  # honest label for a q8_0/q4_0 request with f16 fallbacks
    kvs: list[bytes] = [
        kv_str("general.architecture", "llama"),
        kv_str("general.name", name),
        kv_u32("general.file_type", file_type),
        kv_u32("general.quantization_version", 2),
        kv_u32("llama.context_length", cfg.block_size),
        kv_u32("llama.embedding_length", cfg.n_embd),
        kv_u32("llama.block_count", cfg.n_layer),
        kv_u32("llama.feed_forward_length", cfg.swiglu_hidden),
        kv_u32("llama.attention.head_count", cfg.n_head),
        kv_u32("llama.attention.head_count_kv", cfg.n_kv_head),
        kv_f32("llama.attention.layer_norm_rms_epsilon", RMS_EPS),
        kv_f32("llama.rope.freq_base", cfg.rope_theta),
        kv_u32("llama.rope.dimension_count", cfg.head_dim),
        kv_u32("llama.vocab_size", cfg.vocab_size),
        kv_str("tokenizer.ggml.model", "gpt2"),
        kv_str("tokenizer.ggml.pre", pre),
        kv_str_array("tokenizer.ggml.tokens", tokens),
        kv_i32_array("tokenizer.ggml.token_type", types),
        kv_str_array("tokenizer.ggml.merges", merges),
        kv_u32("tokenizer.ggml.bos_token_id", BOS_ID),
        kv_u32("tokenizer.ggml.eos_token_id", BOS_ID),
        kv_bool("tokenizer.ggml.add_bos_token", True),
        kv_bool("tokenizer.ggml.add_eos_token", False),
        kv_bool("tokenizer.ggml.clean_spaces", False),
    ]

    out.parent.mkdir(parents=True, exist_ok=True)
    write_gguf(out, kvs, tensors)
    return {"path": str(out), "bytes": out.stat().st_size, "tensor_types": types_used, "warnings": warnings, "n_tensors": len(tensors)}


def load_checkpoint(path: Path) -> tuple[ModelConfig, ByteBPETokenizer, dict[str, Any]]:
    import torch

    try:
        ck = torch.load(Path(path).resolve(), map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, RuntimeError, EOFError):
        raise CheckpointLoadError(
            f"{path} is not a MiniBrain checkpoint (not a torch weights_only file; a GGUF, an unrelated pickle or a damaged file). "
            f"Pass the .pt written by train_torch/sft_torch/grpo_torch.\n"
            f"{path} 는 MiniBrain 체크포인트가 아닙니다 (torch weights_only 파일이 아니거나 GGUF·다른 pickle·손상된 파일). "
            f"train_torch/sft_torch/grpo_torch 가 만든 .pt 를 지정하세요."
        ) from None
    if not isinstance(ck, dict) or not {"config", "tokenizer", "weights"} <= set(ck):
        raise CheckpointLoadError(
            f"{path}: missing config/tokenizer/weights; not a MiniBrain checkpoint / config·tokenizer·weights가 없어 MiniBrain 체크포인트가 아닙니다"
        )
    cfg = ModelConfig.from_dict(ck["config"])
    tok = ByteBPETokenizer.from_dict(ck["tokenizer"])
    return cfg, tok, ck["weights"]


# ------------------------------------------------------------------------------------------------ read back (tests)
_FIXED = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<B", 10: "<Q", 11: "<q", 12: "<d"}


def read_back(path: Path) -> tuple[dict[str, Any], dict[str, tuple[tuple[int, ...], int, np.ndarray]]]:
    """Parse a GGUF this module (or llama.cpp) wrote: (kv dict, {tensor name: (numpy shape, ggml type, float32 values)}).
    Understands F32/F16/Q8_0/Q4_0 only; independent of the writer code path above (a read-only parser for tests)."""
    buf = Path(path).read_bytes()
    pos = 0

    def take(fmt: str) -> Any:
        nonlocal pos
        v = struct.unpack_from(fmt, buf, pos)[0]
        pos += struct.calcsize(fmt)
        return v

    def rstr() -> str:
        nonlocal pos
        n = take("<Q")
        s = buf[pos : pos + n].decode("utf-8")
        pos += n
        return s

    def rval(t: int) -> Any:
        if t == 8:
            return rstr()
        if t == 9:
            et, n = take("<I"), take("<Q")
            return [rval(et) for _ in range(n)]
        v = take(_FIXED[t])
        return bool(v) if t == 7 else v

    if buf[:4] != GGUF_MAGIC:
        raise ValueError("not a GGUF file")
    pos = 4
    version, n_t, n_kv = take("<I"), take("<Q"), take("<Q")
    if version != 3:
        raise ValueError(f"unsupported GGUF version {version}")
    kv: dict[str, Any] = {}
    for _ in range(n_kv):
        k = rstr()
        kv[k] = rval(take("<I"))
    infos = []
    for _ in range(n_t):
        name = rstr()
        nd = take("<I")
        ne = [take("<Q") for _ in range(nd)]
        gtype, off = take("<I"), take("<Q")
        infos.append((name, tuple(reversed(ne)), gtype, off))
    align = int(kv.get("general.alignment", ALIGNMENT))
    data0 = (pos + align - 1) // align * align
    out: dict[str, tuple[tuple[int, ...], int, np.ndarray]] = {}
    for name, shape, gtype, off in infos:
        n = int(np.prod(shape))
        start = data0 + off
        if gtype == GGML_F32:
            arr = np.frombuffer(buf, dtype="<f4", count=n, offset=start).astype(np.float32)
        elif gtype == GGML_F16:
            arr = np.frombuffer(buf, dtype="<f2", count=n, offset=start).astype(np.float32)
        elif gtype == GGML_Q8_0:
            arr = dequantize_q8_0(buf[start : start + n // 32 * 34], n)
        elif gtype == GGML_Q4_0:
            arr = dequantize_q4_0(buf[start : start + n // 32 * 18], n)
        else:
            raise ValueError(f"tensor {name}: unsupported ggml type {gtype}")
        out[name] = (shape, gtype, arr.reshape(shape))
    return kv, out


# ------------------------------------------------------------------------------------------------ CLI
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Export a MiniBrain checkpoint (plain Llama-style ModernGPT) to a llama.cpp GGUF. / MiniBrain 체크포인트를 llama.cpp GGUF로 내보냅니다."
    )
    p.add_argument("--load", required=True, type=Path, help="checkpoint .pt (weights_only) / 체크포인트")
    p.add_argument("--out", required=True, type=Path, help="output .gguf / 출력 파일")
    p.add_argument("--quant", choices=QUANTS, default="f16", help="weight type (default f16; f32, q8_0, q4_0 built in; K-quants via llama-quantize)")
    p.add_argument("--pre", default="gpt-2", help='tokenizer.ggml.pre written to the file (default "gpt-2")')
    p.add_argument("--name", default="minibrain", help="general.name")
    p.add_argument("--force", action="store_true", help="replace --out if it already exists (never allowed to be the --load file)")
    p.add_argument("--strict-tokenizer", action="store_true", help="refuse legacy-pretokenizer checkpoints instead of warning")
    args = p.parse_args(argv)
    try:
        if args.out.resolve() == args.load.resolve():
            raise OutputPathError(
                "--out is the same file as --load; the checkpoint would be destroyed / --out이 --load와 같은 파일이라 체크포인트가 사라집니다"
            )
        cfg, tok, state = load_checkpoint(args.load)
        rep = build_gguf(
            cfg, tok, state, args.out, quant=args.quant, pre=args.pre, name=args.name,
            strict_tokenizer=args.strict_tokenizer, overwrite=args.force,
        )
    except DiskFullError as exc:
        print(exc.message, file=sys.stderr)
        return EXIT_DISK_FULL
    except (UnsupportedVariantError, TokenizerExportError, OutputPathError, CheckpointLoadError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        if getattr(exc, "errno", None) == errno.ENOSPC:  # disk filled up while writing (the pre-check can be wrong)
            print(
                f"[오류] 쓰는 중 디스크가 가득 찼습니다 (종료 코드 {EXIT_DISK_FULL}); 기존 파일은 그대로입니다.\n"
                f"[ERROR] The disk filled up while writing (exit code {EXIT_DISK_FULL}); any existing file is untouched.",
                file=sys.stderr,
            )
            return EXIT_DISK_FULL
        print(f"ERROR: cannot export / 내보내기 실패: {exc}", file=sys.stderr)
        return 1
    except (KeyError, RuntimeError, ValueError) as exc:
        print(f"ERROR: cannot export / 내보내기 실패: {exc}", file=sys.stderr)
        return 1
    for w in rep["warnings"]:
        print(f"WARNING: {w}", file=sys.stderr)
    counts: dict[str, int] = {}
    for t in rep["tensor_types"].values():
        counts[t] = counts.get(t, 0) + 1
    print(
        f"NOTE=llama.cpp pads the app's context length up to a multiple of 256, so positions beyond block_size={cfg.block_size} "
        "can be generated with extrapolated RoPE (quality not trained for it) / llama.cpp는 컨텍스트를 256 단위로 올려 "
        f"학습 범위({cfg.block_size}) 밖 위치까지 생성될 수 있습니다",
        file=sys.stderr,
    )
    print(f"GGUF_OUT={rep['path']}")
    print(f"GGUF_BYTES={rep['bytes']}")
    print(f"GGUF_TENSORS={rep['n_tensors']} types={counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
