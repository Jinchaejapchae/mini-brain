"""Optional pure-Rust BPE training and corpus encoding accelerator (stdlib only).

Uses the compiled `minibrain-rs` binary when present to speed up Byte-Level BPE
training and document stream encoding while staying bit-identical to pure Python
`minibrain.bpe.ByteBPETokenizer`.
"""

from __future__ import annotations

import array
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

_U32_CODE = "I" if array.array("I").itemsize == 4 else "L"
_DISABLED_VALUES = frozenset({"0", "off", "false", "no"})

# Minimum corpus sizes for automatic Rust offload (`backend="auto"`), avoiding
# subprocess startup overhead on tiny test inputs.
RUST_TRAIN_MIN_CHARS = 16_384
RUST_ENCODE_MIN_BYTES = 32_768


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def find_rust_binary() -> Path | None:
    """Locate a release `minibrain-rs` binary (CWD-independent), or None if disabled/absent."""
    flag = os.environ.get("MINIBRAIN_RUST_BPE", "").strip().lower()
    if flag in _DISABLED_VALUES:
        return None

    env_bin = os.environ.get("MINIBRAIN_RUST_BIN", "").strip()
    if env_bin:
        p = Path(env_bin).expanduser().resolve()
        return p if p.is_file() else None

    exe_name = "minibrain-rs.exe" if sys.platform == "win32" else "minibrain-rs"
    release_bin = _repo_root() / "rust" / "target" / "release" / exe_name
    if release_bin.is_file():
        return release_bin

    which_bin = shutil.which("minibrain-rs")
    if which_bin:
        p = Path(which_bin).resolve()
        if p.is_file():
            return p

    return None


def _resolve_binary(bin_path: Path | None) -> Path:
    exe = bin_path.resolve() if bin_path is not None else find_rust_binary()
    if exe is None or not exe.is_file():
        raise RuntimeError(
            "minibrain-rs binary not found; build it with `bash scripts/build_rust.sh release` "
            "or set MINIBRAIN_RUST_BIN"
        )
    return exe


def train_bpe_rust(
    text: str,
    vocab_size: int = 512,
    min_freq: int = 2,
    pretok: str = "legacy",
    bin_path: Path | None = None,
) -> list[tuple[int, int, int]]:
    """Train BPE merge rules via `minibrain-rs bpe-train` and return `(a, b, new_id)` tuples."""
    exe = _resolve_binary(bin_path)
    with tempfile.TemporaryDirectory(prefix="minibrain_rust_bpe_") as tmp:
        tmp_dir = Path(tmp)
        in_path = tmp_dir / "corpus.txt"
        out_path = tmp_dir / "bpe.json"
        in_path.write_bytes(text.encode("utf-8"))

        proc = subprocess.run(
            [
                str(exe),
                "bpe-train",
                "--input",
                str(in_path),
                "--vocab-size",
                str(vocab_size),
                "--min-freq",
                str(min_freq),
                "--pretok",
                pretok,
                "--out",
                str(out_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()
            raise RuntimeError(f"minibrain-rs bpe-train failed (rc={proc.returncode}): {detail}")

        data = json.loads(out_path.read_text(encoding="utf-8"))
        return [(int(a), int(b), int(nid)) for a, b, nid in data["merges"]]


def encode_docs_rust(
    docs: list[str],
    tok: Any,
    bin_path: Path | None = None,
) -> tuple[array.array, int]:
    """Encode BOS-prefixed documents into a compact uint32 array and target byte count via Rust."""
    if not docs:
        return array.array(_U32_CODE), 0

    exe = _resolve_binary(bin_path)
    with tempfile.TemporaryDirectory(prefix="minibrain_rust_enc_") as tmp:
        tmp_dir = Path(tmp)
        tok_path = tmp_dir / "bpe.json"
        framed_path = tmp_dir / "docs.framed"
        out_path = tmp_dir / "tokens.bin"

        tok_path.write_bytes(json.dumps(tok.to_dict(), separators=(",", ":")).encode("utf-8"))
        pack_u32 = struct.Struct("<I").pack
        with framed_path.open("wb") as fh:
            for doc in docs:
                raw = doc.encode("utf-8")
                fh.write(pack_u32(len(raw)))
                fh.write(raw)

        proc = subprocess.run(
            [
                str(exe),
                "bpe-encode",
                "--tokenizer",
                str(tok_path),
                "--docs-framed",
                str(framed_path),
                "--out",
                str(out_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()
            raise RuntimeError(f"minibrain-rs bpe-encode failed (rc={proc.returncode}): {detail}")

        kv: dict[str, int] = {}
        for part in proc.stdout.strip().split():
            if "=" in part:
                k, v = part.split("=", 1)
                if k in ("TOKENS", "TARGET_BYTES"):
                    kv[k] = int(v)
        if "TOKENS" not in kv or "TARGET_BYTES" not in kv:
            raise RuntimeError(f"unexpected minibrain-rs bpe-encode output: {proc.stdout!r}")

        arr = array.array(_U32_CODE)
        arr.frombytes(out_path.read_bytes())
        if sys.byteorder != "little":
            arr.byteswap()
        if len(arr) != kv["TOKENS"]:
            raise RuntimeError(f"token count mismatch: binary has {len(arr)}, CLI reported {kv['TOKENS']}")
        return arr, kv["TARGET_BYTES"]
