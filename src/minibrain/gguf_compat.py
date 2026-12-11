"""PocketPal AI compatibility for Qwen3.5 GGUF files (stdlib only).

Newer llama.cpp converters fuse two tensor pairs in every Gated DeltaNet layer:

    blk.N.attn_qkv_gate.weight = rows(attn_qkv)  ++ rows(attn_gate)
    blk.N.ssm_beta_alpha.weight = rows(ssm_beta) ++ rows(ssm_alpha)

PocketPal AI (llama.rn 0.13.0-rc.11) predates that change and cannot load the fused
layout.  ``unfuse`` rewrites the file with the original, separate tensors.  Tensor
bytes are copied verbatim (rows are contiguous in GGUF, so a split is a byte slice);
the metadata (KV) section is copied byte for byte.

CLI: python -m minibrain.gguf_compat --input X --output Y [--verify]
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import struct
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

GGUF_MAGIC = b"GGUF"
DEFAULT_ALIGNMENT = 32
CHUNK = 8 * 1024 * 1024

# ggml type id -> (block size in elements, bytes per block)
GGML_TYPES: dict[int, tuple[int, int]] = {
    0: (1, 4),  # F32
    1: (1, 2),  # F16
    2: (32, 18),  # Q4_0
    3: (32, 20),  # Q4_1
    6: (32, 22),  # Q5_0
    7: (32, 24),  # Q5_1
    8: (32, 34),  # Q8_0
    9: (32, 36),  # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110),  # Q3_K
    12: (256, 144),  # Q4_K
    13: (256, 176),  # Q5_K
    14: (256, 210),  # Q6_K
    15: (256, 292),  # Q8_K
    30: (1, 2),  # BF16
}

# KV value types
_SCALAR_FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<B", 10: "<Q", 11: "<q", 12: "<d"}
_T_STRING = 8
_T_ARRAY = 9

# fused name suffix -> (part A suffix, part B suffix)
FUSED_PAIRS = {
    "attn_qkv_gate": ("attn_qkv", "attn_gate"),
    "ssm_beta_alpha": ("ssm_beta", "ssm_alpha"),
}
_FUSED_RE = re.compile(r"^(?P<prefix>.*)\.(?P<kind>attn_qkv_gate|ssm_beta_alpha)\.(?P<suffix>[^.]+)$")


class GGUFError(ValueError):
    pass


@dataclass
class TensorInfo:
    name: str
    ne: tuple[int, ...]
    ggml_type: int
    offset: int  # relative to the start of the data section
    size: int = -1  # bytes, filled in by GGUFFile


@dataclass
class GGUFFile:
    path: Path
    version: int
    n_tensors: int
    n_kv: int
    kv_raw: bytes
    kv: dict[str, Any]  # scalars and strings only; arrays are stored as None
    tensors: list[TensorInfo]
    alignment: int
    data_start: int
    file_size: int
    fields: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------- low-level reading
def _read_exact(f: BinaryIO, n: int) -> bytes:
    b = f.read(n)
    if len(b) != n:
        raise GGUFError("unexpected end of file")
    return b


def _read_u32(f: BinaryIO) -> int:
    return struct.unpack("<I", _read_exact(f, 4))[0]


def _read_u64(f: BinaryIO) -> int:
    return struct.unpack("<Q", _read_exact(f, 8))[0]


def _read_str(f: BinaryIO) -> str:
    n = _read_u64(f)
    if n > 1 << 30:
        raise GGUFError(f"implausible string length {n}")
    try:
        return _read_exact(f, n).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise GGUFError(f"invalid UTF-8 in GGUF string: {exc}") from exc


def _skip_value(f: BinaryIO, vtype: int) -> None:
    if vtype in _SCALAR_FMT:
        f.seek(struct.calcsize(_SCALAR_FMT[vtype]), os.SEEK_CUR)
    elif vtype == _T_STRING:
        n = _read_u64(f)
        f.seek(n, os.SEEK_CUR)
    elif vtype == _T_ARRAY:
        etype = _read_u32(f)
        count = _read_u64(f)
        if etype in _SCALAR_FMT:
            f.seek(struct.calcsize(_SCALAR_FMT[etype]) * count, os.SEEK_CUR)
        else:
            for _ in range(count):
                _skip_value(f, etype)
    else:
        raise GGUFError(f"unknown KV value type {vtype}")


def tensor_nbytes(ggml_type: int, ne: tuple[int, ...]) -> int | None:
    """Byte size of a tensor, or None when the ggml type is not in the table."""
    spec = GGML_TYPES.get(ggml_type)
    if spec is None:
        return None
    blck, bpb = spec
    if not ne or ne[0] % blck != 0:
        raise GGUFError(f"ne0={ne[0] if ne else None} is not a multiple of block size {blck}")
    n = 1
    for d in ne[1:]:
        n *= d
    return ne[0] // blck * bpb * n


def read_gguf(path: str | Path) -> GGUFFile:
    path = Path(path)
    with open(path, "rb") as f:
        if _read_exact(f, 4) != GGUF_MAGIC:
            raise GGUFError(f"{path} is not a GGUF file (bad magic)")
        version = _read_u32(f)
        if version not in (2, 3):
            raise GGUFError(f"unsupported GGUF version {version} (only v2/v3)")
        n_tensors = _read_u64(f)
        n_kv = _read_u64(f)
        kv_start = f.tell()
        kv: dict[str, Any] = {}
        for _ in range(n_kv):
            key = _read_str(f)
            vtype = _read_u32(f)
            if vtype == _T_ARRAY:
                kv[key] = None
                _skip_value(f, vtype)
            elif vtype == _T_STRING:
                kv[key] = _read_str(f)
            elif vtype in _SCALAR_FMT:
                fmt = _SCALAR_FMT[vtype]
                val = struct.unpack(fmt, _read_exact(f, struct.calcsize(fmt)))[0]
                kv[key] = bool(val) if vtype == 7 else val
            else:
                raise GGUFError(f"unknown KV value type {vtype} for key {key!r}")
        kv_end = f.tell()
        f.seek(kv_start)
        kv_raw = _read_exact(f, kv_end - kv_start)

        tensors: list[TensorInfo] = []
        for _ in range(n_tensors):
            name = _read_str(f)
            n_dims = _read_u32(f)
            if not 1 <= n_dims <= 8:
                raise GGUFError(f"tensor {name!r} has implausible n_dims={n_dims}")
            ne = tuple(_read_u64(f) for _ in range(n_dims))
            gtype = _read_u32(f)
            offset = _read_u64(f)
            tensors.append(TensorInfo(name, ne, gtype, offset))
        info_end = f.tell()
        f.seek(0, os.SEEK_END)
        file_size = f.tell()

    alignment = kv.get("general.alignment", DEFAULT_ALIGNMENT)
    if isinstance(alignment, bool) or not isinstance(alignment, int) or alignment <= 0 or alignment & (alignment - 1):
        raise GGUFError(f"general.alignment must be a positive power of two, got {alignment!r}")
    data_start = _align(info_end, alignment)
    data_size = max(file_size - data_start, 0)
    _fill_sizes(tensors, data_size)
    return GGUFFile(path, version, n_tensors, n_kv, kv_raw, kv, tensors, alignment, data_start, file_size)


def _align(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def _fill_sizes(tensors: list[TensorInfo], data_size: int) -> None:
    """Known types: formula.  Unknown types: distance to the next offset (or data end)."""
    ends = sorted({t.offset for t in tensors} | {data_size})
    for t in tensors:
        n = tensor_nbytes(t.ggml_type, t.ne)
        if n is None:
            nxt = next((e for e in ends if e > t.offset), data_size)
            n = nxt - t.offset
        t.size = n
        if t.offset + n > data_size:
            raise GGUFError(f"tensor {t.name!r} extends past the end of the file (truncated?)")


# ---------------------------------------------------------------- mmproj detection
def is_mmproj(path: str | Path) -> bool:
    """True for multimodal projector files (name contains 'mmproj', or metadata says clip/mmproj)."""
    path = Path(path)
    if "mmproj" in path.name.lower():
        return True
    try:
        g = read_gguf(path)
    except (OSError, GGUFError):
        return False
    return g.kv.get("general.type") == "mmproj" or g.kv.get("general.architecture") == "clip"


# ---------------------------------------------------------------- splitting plan
def _split_rows(g: GGUFFile, t: TensorInfo, kind: str) -> tuple[int, int]:
    if len(t.ne) != 2:
        raise GGUFError(f"{t.name}: expected a 2-D tensor, got ne={t.ne}")
    total = t.ne[1]
    if t.ggml_type not in GGML_TYPES:
        raise GGUFError(f"{t.name}: cannot split unknown ggml type {t.ggml_type}")
    arch = g.kv.get("general.architecture")
    if kind == "attn_qkv_gate":
        keys = [f"{arch}.ssm.{k}" for k in ("inner_size", "state_size", "group_count")]
        vals = [g.kv.get(k) for k in keys]
        if not arch or any(not isinstance(v, int) for v in vals):
            raise GGUFError(
                f"{t.name}: cannot split attn_qkv_gate; missing metadata keys "
                f"{', '.join(k for k, v in zip(keys, vals) if not isinstance(v, int)) or 'general.architecture'}"
            )
        d_inner, d_state, n_group = vals
        a, b = 2 * n_group * d_state + d_inner, d_inner
        if a + b != total:
            raise GGUFError(f"{t.name}: split rows {a}+{b} != fused rows {total}")
        return a, b
    # ssm_beta_alpha
    heads = g.kv.get(f"{arch}.ssm.time_step_rank") if arch else None
    if isinstance(heads, int):
        if 2 * heads != total:
            raise GGUFError(f"{t.name}: split rows {heads}+{heads} != fused rows {total}")
        return heads, heads
    if total % 2:
        raise GGUFError(f"{t.name}: odd row count {total}, cannot split evenly")
    return total // 2, total // 2


@dataclass
class _OutTensor:
    name: str
    ne: tuple[int, ...]
    ggml_type: int
    src_offset: int  # relative to data start of the source
    size: int
    out_offset: int = 0


def _plan(g: GGUFFile) -> tuple[list[_OutTensor], int]:
    out: list[_OutTensor] = []
    pairs = 0
    for t in g.tensors:
        m = _FUSED_RE.match(t.name)
        if not m:
            out.append(_OutTensor(t.name, t.ne, t.ggml_type, t.offset, t.size))
            continue
        kind = m["kind"]
        rows_a, rows_b = _split_rows(g, t, kind)
        row_bytes = tensor_nbytes(t.ggml_type, (t.ne[0],))
        assert row_bytes is not None
        if row_bytes * t.ne[1] != t.size:
            raise GGUFError(f"{t.name}: size mismatch")
        name_a, name_b = (f"{m['prefix']}.{p}.{m['suffix']}" for p in FUSED_PAIRS[kind])
        out.append(_OutTensor(name_a, (t.ne[0], rows_a), t.ggml_type, t.offset, rows_a * row_bytes))
        out.append(_OutTensor(name_b, (t.ne[0], rows_b), t.ggml_type, t.offset + rows_a * row_bytes, rows_b * row_bytes))
        pairs += 1
    names = [o.name for o in out]
    if len(set(names)) != len(names):
        raise GGUFError("unfusing would create duplicate tensor names")
    return out, pairs


def _write_str(b: bytearray, s: str) -> None:
    raw = s.encode("utf-8")
    b += struct.pack("<Q", len(raw)) + raw


def _copy_range(src: BinaryIO, dst: BinaryIO, start: int, size: int) -> None:
    src.seek(start)
    left = size
    while left:
        chunk = src.read(min(CHUNK, left))
        if not chunk:
            raise GGUFError("unexpected end of file while copying")
        dst.write(chunk)
        left -= len(chunk)


def unfuse(input_path: str | Path, output_path: str | Path) -> dict[str, Any]:
    """Split fused Qwen3.5 tensors. Streams the data; never loads the file into memory.

    If the input has no fused tensors nothing is written (``written`` is False in the
    returned stats and the output path is left untouched).
    """
    if Path(input_path).resolve() == Path(output_path).resolve():
        raise GGUFError("input and output must be different files")
    g = read_gguf(input_path)
    out, pairs = _plan(g)
    stats: dict[str, Any] = {
        "tensors_in": len(g.tensors),
        "tensors_out": len(out),
        "split_pairs": pairs,
        "written": False,
    }
    if pairs == 0:
        return stats

    off = 0
    for o in out:
        off = _align(off, g.alignment)
        o.out_offset = off
        off += o.size

    header = bytearray(GGUF_MAGIC + struct.pack("<IQQ", g.version, len(out), g.n_kv))
    header += g.kv_raw
    for o in out:
        _write_str(header, o.name)
        header += struct.pack("<I", len(o.ne)) + b"".join(struct.pack("<Q", d) for d in o.ne)
        header += struct.pack("<IQ", o.ggml_type, o.out_offset)
    header += b"\0" * (_align(len(header), g.alignment) - len(header))

    out_path = Path(output_path)
    tmp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=out_path.resolve().parent, suffix=".tmp", delete=False) as dst:
            tmp = Path(dst.name)
            with open(g.path, "rb") as src:
                dst.write(header)
                pos = 0
                for o in out:
                    dst.write(b"\0" * (o.out_offset - pos))
                    _copy_range(src, dst, g.data_start + o.src_offset, o.size)
                    pos = o.out_offset + o.size
            dst.flush()
            os.fsync(dst.fileno())
        os.replace(tmp, out_path)
        tmp = None
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    stats["written"] = True
    return stats


# ---------------------------------------------------------------- verification
def _hash_ranges(f: BinaryIO, ranges: list[tuple[int, int]]) -> str:
    h = hashlib.sha256()
    for start, size in ranges:
        f.seek(start)
        left = size
        while left:
            chunk = f.read(min(CHUNK, left))
            if not chunk:
                raise GGUFError("unexpected end of file while hashing")
            h.update(chunk)
            left -= len(chunk)
    return h.hexdigest()


def verify_problems(original: str | Path, unfused: str | Path) -> list[str]:
    """Return a list of problems (empty list means byte-exact equivalence)."""
    a, b = read_gguf(original), read_gguf(unfused)
    problems: list[str] = []
    if a.kv_raw != b.kv_raw:
        problems.append("KV section differs")
    if a.alignment != b.alignment:
        problems.append("alignment differs")
    by_name = {t.name: t for t in b.tensors}
    if len(by_name) != len(b.tensors):
        problems.append("duplicate tensor names in unfused file")
    for t in b.tensors:
        if (b.data_start + t.offset) % b.alignment:
            problems.append(f"{t.name}: offset not aligned")
    expected = 0
    seen: set[str] = set()
    with open(a.path, "rb") as fa, open(b.path, "rb") as fb:
        for t in a.tensors:
            m = _FUSED_RE.match(t.name)
            if m and t.name not in by_name:  # fused in the original, split in the output
                pa, pb = (by_name.get(f"{m['prefix']}.{p}.{m['suffix']}") for p in FUSED_PAIRS[m["kind"]])
                expected += 2
                if pa is None or pb is None:
                    problems.append(f"{t.name}: parts missing in unfused file")
                    continue
                seen.update((pa.name, pb.name))
                if pa.ggml_type != t.ggml_type or pb.ggml_type != t.ggml_type:
                    problems.append(f"{t.name}: part type differs")
                if pa.ne[0] != t.ne[0] or pb.ne[0] != t.ne[0] or pa.ne[1] + pb.ne[1] != t.ne[1]:
                    problems.append(f"{t.name}: part shapes do not add up")
                h_fused = _hash_ranges(fa, [(a.data_start + t.offset, t.size)])
                h_parts = _hash_ranges(fb, [(b.data_start + pa.offset, pa.size), (b.data_start + pb.offset, pb.size)])
                if pa.size + pb.size != t.size or h_fused != h_parts:
                    problems.append(f"{t.name}: concat(parts) bytes differ from fused tensor")
            else:
                expected += 1
                u = by_name.get(t.name)
                if u is None:
                    problems.append(f"{t.name}: missing in unfused file")
                    continue
                seen.add(u.name)
                if (u.ne, u.ggml_type, u.size) != (t.ne, t.ggml_type, t.size):
                    problems.append(f"{t.name}: shape/type/size differs")
                elif _hash_ranges(fa, [(a.data_start + t.offset, t.size)]) != _hash_ranges(fb, [(b.data_start + u.offset, u.size)]):
                    problems.append(f"{t.name}: bytes differ")
    if len(b.tensors) != expected or seen != set(by_name):
        problems.append(f"tensor set mismatch (unfused has {len(b.tensors)}, expected {expected})")
    return problems


def verify(original: str | Path, unfused: str | Path) -> bool:
    return not verify_problems(original, unfused)


# ---------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Unfuse Qwen3.5 GGUF tensors for PocketPal AI.")
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args(argv)
    try:
        stats = unfuse(args.input, args.output)
        print(f"TENSORS_IN={stats['tensors_in']}")
        print(f"TENSORS_OUT={stats['tensors_out']}")
        print(f"SPLIT_PAIRS={stats['split_pairs']}")
        if not stats["written"]:
            print("NOTHING_TO_DO=1 (no fused tensors; output not written)")
            return 0
        if args.verify:
            problems = verify_problems(args.input, args.output)
            if problems:
                for line in problems:
                    print(f"VERIFY_FAIL: {line}", file=sys.stderr)
                return 2
            print("VERIFY_BYTE_EXACT_OK=1")
    except (GGUFError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    from .cli_common import make_stdio_safe

    make_stdio_safe()
    sys.exit(main())
