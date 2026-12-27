"""Pack `data_prep` token caches into a small compressed copy, and unpack it again for training.

    python scripts/token_cache_pack.py pack --out packed/ part_000/ part_001/ ...   # one or more caches, one tokenizer
    python scripts/token_cache_pack.py unpack packed/ --out data/                   # ready for train_torch --data-dir

`data_prep` writes 4 bytes per token. A vocabulary of up to 65,536 fits in 2, and zlib on top brings Korean web text
to about 1.45 bytes per token (measured 2026-12-27 on the 16k tokenizer), so 1.3 B tokens take about 1.9 GB instead
of 5.2 GB. Keep the packed copy on slow or small storage (Google Drive) and unpack it to local disk before training:
the unpacked cache holds `train.u16.bin` / `val.u16.bin`, which `load_cached_dataset` memory-maps, so training reads
it from disk as it goes instead of holding a second copy in RAM.

Chunks are zlib streams of at most --chunk-tokens tokens; the manifest `pack.json` is written last, so an interrupted
pack is never taken for a finished one, and unpack checks every chunk's token count and sha256.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import zlib
from pathlib import Path

import numpy as np

SUMMED = ("docs_collected", "raw_bytes", "train_docs", "val_docs", "train_tokens", "val_tokens", "train_bytes",
          "val_bytes")
READ_BLOCK = 1 << 24  # tokens read from a source file at a time


def _source_files(d: Path, split: str) -> tuple[Path, str]:
    for name, dtype in ((f"{split}.u16.bin", "<u2"), (f"{split}.bin", "<u4")):
        if (d / name).is_file():
            return d / name, dtype
    raise SystemExit(f"{d} has no {split}.bin: run data_prep on it first")


def _iter_tokens(paths: list[tuple[Path, str]]):
    for path, dtype in paths:
        if path.stat().st_size == 0:
            continue
        arr = np.memmap(path, dtype=dtype, mode="r")
        for i in range(0, arr.size, READ_BLOCK):
            block = np.asarray(arr[i:i + READ_BLOCK])
            if block.size and int(block.max()) > 0xFFFF:
                raise SystemExit(f"{path} holds a token id above 65535: this cache cannot be stored in 2 bytes")
            yield block.astype("<u2")
        del arr


def pack(out: Path, sources: list[Path], chunk_tokens: int = 1 << 26, level: int = 6) -> dict:
    if not sources:
        raise SystemExit("no caches given")
    tok_bytes = None
    metas = []
    for s in sources:
        for name in ("meta.json", "bpe.json"):
            if not (s / name).is_file():
                raise SystemExit(f"{s} has no {name}: run data_prep on it first")
        b = (s / "bpe.json").read_bytes()
        if tok_bytes is None:
            tok_bytes = b
        elif b != tok_bytes:
            raise SystemExit(f"{s}/bpe.json differs from {sources[0]}/bpe.json: every cache needs the same tokenizer")
        metas.append(json.loads((s / "meta.json").read_text(encoding="utf-8")))
    vocab = max(int(m.get("vocab_size", 0) or 0) for m in metas)
    if vocab > 0x10000:
        raise SystemExit(f"vocabulary of {vocab} does not fit in 2 bytes per token")
    out.mkdir(parents=True, exist_ok=True)
    (out / "pack.json").unlink(missing_ok=True)
    for old in list(out.glob("train.*.zz")) + list(out.glob("val.*.zz")):
        old.unlink()
    (out / "bpe.json").write_bytes(tok_bytes)
    manifest: dict = {"format": "nouslet-token-pack", "version": 1, "dtype": "<u2", "codec": "zlib", "level": level}
    for split in ("train", "val"):
        chunks, buf, n_buf, total = [], [], 0, 0

        def flush() -> None:
            nonlocal buf, n_buf
            if not n_buf:
                return
            raw = np.concatenate(buf).tobytes()
            name = f"{split}.{len(chunks):03d}.zz"
            data = zlib.compress(raw, level)
            (out / name).write_bytes(data)
            chunks.append({"file": name, "tokens": n_buf, "sha256": hashlib.sha256(data).hexdigest()})
            buf, n_buf = [], 0

        for block in _iter_tokens([_source_files(s, split) for s in sources]):
            while block.size:
                take = min(block.size, chunk_tokens - n_buf)
                buf.append(block[:take])
                n_buf += take
                total += take
                block = block[take:]
                if n_buf == chunk_tokens:
                    flush()
        flush()
        manifest[split] = {"tokens": total, "chunks": chunks}
    meta = dict(metas[0])
    for k in SUMMED:
        if all(k in m for m in metas):
            meta[k] = sum(int(m[k]) for m in metas)
    meta.pop("corpus_id", None)
    meta.pop("elapsed_sec", None)
    meta["packed_from"] = [str(s) for s in sources]
    for split in ("train", "val"):
        if meta.get(f"{split}_tokens", manifest[split]["tokens"]) != manifest[split]["tokens"]:
            raise SystemExit(f"{split}: the caches' meta.json add up to {meta[f'{split}_tokens']} tokens but their "
                             f"files hold {manifest[split]['tokens']}")
    manifest["meta"] = meta
    (out / "pack.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return manifest


def unpack(src: Path, out: Path) -> dict:
    mf = src / "pack.json"
    if not mf.is_file():
        raise SystemExit(f"{src} has no pack.json: the pack is missing or was interrupted")
    manifest = json.loads(mf.read_text(encoding="utf-8"))
    if manifest.get("format") != "nouslet-token-pack" or manifest.get("dtype") != "<u2":
        raise SystemExit(f"{mf} is not a Nouslet token pack")
    out.mkdir(parents=True, exist_ok=True)
    (out / "meta.json").unlink(missing_ok=True)
    for split in ("train", "val"):
        n = 0
        with open(out / f"{split}.u16.bin", "wb") as fo:
            for c in manifest[split]["chunks"]:
                data = (src / c["file"]).read_bytes()
                if hashlib.sha256(data).hexdigest() != c["sha256"]:
                    raise SystemExit(f"{src / c['file']} is damaged (sha256 differs): pack again")
                raw = zlib.decompress(data)
                if len(raw) != 2 * c["tokens"]:
                    raise SystemExit(f"{src / c['file']} holds {len(raw) // 2} tokens, the manifest says {c['tokens']}")
                fo.write(raw)
                n += c["tokens"]
        if n != manifest[split]["tokens"]:
            raise SystemExit(f"{split}: unpacked {n} tokens, the manifest says {manifest[split]['tokens']}")
    shutil.copy(src / "bpe.json", out / "bpe.json")
    meta = dict(manifest["meta"])
    meta["token_dtype"] = "uint16"
    meta["unpacked_from"] = str(src)
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack", help="compress one or more data_prep caches")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--chunk-tokens", type=int, default=1 << 26)
    p.add_argument("--level", type=int, default=6, help="zlib level 1-9")
    p.add_argument("caches", type=Path, nargs="+")
    u = sub.add_parser("unpack", help="restore a packed cache for training")
    u.add_argument("pack", type=Path)
    u.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "pack":
        m = pack(a.out, a.caches, a.chunk_tokens, a.level)
        size = sum((a.out / c["file"]).stat().st_size for s in ("train", "val") for c in m[s]["chunks"])
        print(f"PACKED train_tokens={m['train']['tokens']} val_tokens={m['val']['tokens']} bytes={size} "
              f"bytes_per_token={size / max(1, m['train']['tokens'] + m['val']['tokens']):.3f}", flush=True)
    else:
        meta = unpack(a.pack, a.out)
        print(f"UNPACKED train_tokens={meta['train_tokens']} val_tokens={meta['val_tokens']} out={a.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
