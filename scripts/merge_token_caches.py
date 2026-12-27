"""Join several `data_prep` token caches made with the same tokenizer into one cache for `train_torch`.

    python scripts/merge_token_caches.py --out data/web_all part_000/ part_001/ ...

train.bin and val.bin are appended in the order given (each part's documents were already shuffled), the parts'
bpe.json must be byte-for-byte the same, and meta.json is written last, so an interrupted run leaves no cache that
`load_cached_dataset` would accept.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

SUMMED = ("docs_collected", "raw_bytes", "train_docs", "val_docs", "train_tokens", "val_tokens", "train_bytes",
          "val_bytes")


def merge(out: Path, parts: list[Path]) -> dict:
    if not parts:
        raise SystemExit("no parts given")
    tok_hash = None
    metas = []
    for p in parts:
        for name in ("meta.json", "bpe.json", "train.bin", "val.bin"):
            if not (p / name).is_file():
                raise SystemExit(f"{p} has no {name}: run data_prep on it first")
        h = hashlib.sha256((p / "bpe.json").read_bytes()).hexdigest()
        if tok_hash is None:
            tok_hash = h
        elif h != tok_hash:
            raise SystemExit(f"{p}/bpe.json differs from {parts[0]}/bpe.json: every part needs the same tokenizer")
        metas.append(json.loads((p / "meta.json").read_text(encoding="utf-8")))
    out.mkdir(parents=True, exist_ok=True)
    (out / "meta.json").unlink(missing_ok=True)
    shutil.copy(parts[0] / "bpe.json", out / "bpe.json")
    for name in ("train.bin", "val.bin"):
        with open(out / name, "wb") as fo:
            for p in parts:
                with open(p / name, "rb") as fi:
                    shutil.copyfileobj(fi, fo, length=1 << 24)
    meta = dict(metas[0])
    for k in SUMMED:
        if all(k in m for m in metas):
            meta[k] = sum(int(m[k]) for m in metas)
    meta["merged_from"] = [str(p) for p in parts]
    meta.pop("corpus_id", None)
    meta.pop("elapsed_sec", None)
    for name, key in (("train.bin", "train_tokens"), ("val.bin", "val_tokens")):
        n = (out / name).stat().st_size // 4
        if n != meta.get(key, n):
            raise SystemExit(f"{name} holds {n} tokens but the parts' meta.json add up to {meta[key]}")
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("parts", type=Path, nargs="+")
    a = ap.parse_args(argv)
    meta = merge(a.out, a.parts)
    print(f"MERGED train_tokens={meta['train_tokens']} val_tokens={meta['val_tokens']} parts={len(a.parts)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
