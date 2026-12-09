"""Dataset downloaders and binary uint32 token cache for fast repeatable Step 3/4 experiments."""

from __future__ import annotations

import argparse
import array
import json
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from .bpe import ByteBPETokenizer
from .data import build_default_corpus, encode_stream, load_corpus, split_docs


def parse_wiki_response(payload: dict[str, Any]) -> list[str]:
    """Extract clean Korean/English plain-text paragraphs from a MediaWiki query JSON payload."""
    pages = (payload.get("query") or {}).get("pages") or {}
    if isinstance(pages, list):
        page_iter = pages
    elif isinstance(pages, dict):
        page_iter = pages.values()
    else:
        return []

    seen: set[str] = set()
    docs: list[str] = []
    for page in page_iter:
        if not isinstance(page, dict):
            continue
        extract = page.get("extract") or ""
        for raw_line in str(extract).splitlines():
            line = re.sub(r"\s+", " ", raw_line).strip()
            if len(line) < 20:
                continue
            if line.startswith("="):
                continue
            if line not in seen:
                seen.add(line)
                docs.append(line)
    return docs


def fetch_wikipedia_docs(
    lang: str = "ko",
    target_articles: int = 60,
    batch_size: int = 20,
    timeout: float = 15.0,
) -> list[str]:
    """Fetch plain-text article introductions via MediaWiki API (exintro=1&exlimit=20)."""
    docs: list[str] = []
    seen_lines: set[str] = set()
    collected_articles = 0
    max_requests = max(8, (target_articles // 10) + 6)
    headers = {"User-Agent": "MiniBrain-Research/0.4 (https://github.com/Jinchaejapchae/mini-brain)"}

    for _ in range(max_requests):
        limit = min(20, max(1, batch_size))
        url = (
            f"https://{lang}.wikipedia.org/w/api.php?"
            f"action=query&generator=random&grnnamespace=0&grnlimit={limit}"
            f"&prop=extracts&exintro=1&explaintext=1&exlimit={limit}&format=json"
        )
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        pages = (payload.get("query") or {}).get("pages") or {}
        page_iter = pages if isinstance(pages, list) else pages.values() if isinstance(pages, dict) else []
        for page in page_iter:
            lines = parse_wiki_response({"query": {"pages": [page]}})
            added_any = False
            for ln in lines:
                if ln not in seen_lines:
                    seen_lines.add(ln)
                    docs.append(ln)
                    added_any = True
            if added_any:
                collected_articles += 1
        if collected_articles >= target_articles:
            break
    return docs


def _write_u32(path: Path, ids: list[int]) -> None:
    arr = array.array("I", ids)
    if sys.byteorder != "little":
        arr.byteswap()
    path.write_bytes(arr.tobytes())


def _read_u32(path: Path) -> list[int]:
    arr = array.array("I")
    arr.frombytes(path.read_bytes())
    if sys.byteorder != "little":
        arr.byteswap()
    return list(arr)


def prepare_dataset(
    out_dir: Path,
    dataset: str = "starter",
    corpus: Path | None = None,
    vocab_size: int = 1024,
    seed: int = 42,
    val_ratio: float = 0.15,
    wiki_articles: int = 60,
) -> dict[str, Any]:
    t0 = time.monotonic()
    out = out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    if dataset == "starter":
        docs = build_default_corpus()
    elif dataset == "local":
        if corpus is None:
            raise ValueError("--corpus is required when --dataset local")
        docs = load_corpus(corpus)
    elif dataset == "wiki-ko":
        docs = fetch_wikipedia_docs(lang="ko", target_articles=wiki_articles)
    elif dataset == "wiki-en":
        docs = fetch_wikipedia_docs(lang="en", target_articles=wiki_articles)
    else:
        raise ValueError(f"Unknown dataset {dataset!r}; choose starter, local, wiki-ko, or wiki-en")

    if len(docs) < 6:
        raise RuntimeError(f"Too few clean documents collected ({len(docs)}) for dataset={dataset!r}")

    raw_text = "\n".join(docs) + "\n"
    (out / "raw_corpus.txt").write_text(raw_text, encoding="utf-8")
    train_docs, val_docs = split_docs(docs, seed=seed, val_ratio=val_ratio)
    tok = ByteBPETokenizer.train("\n".join(train_docs), vocab_size=vocab_size)
    train_ids, train_bytes = encode_stream(train_docs, tok)
    val_ids, val_bytes = encode_stream(val_docs, tok)

    tok.save(out / "bpe.json")
    _write_u32(out / "train.bin", train_ids)
    _write_u32(out / "val.bin", val_ids)

    elapsed = max(1e-6, time.monotonic() - t0)
    meta = {
        "dataset": dataset,
        "docs_collected": len(docs),
        "raw_bytes": len(raw_text.encode("utf-8")),
        "vocab_size": tok.vocab_size,
        "seed": seed,
        "val_ratio": val_ratio,
        "train_docs": len(train_docs),
        "val_docs": len(val_docs),
        "train_tokens": len(train_ids),
        "val_tokens": len(val_ids),
        "train_bytes": train_bytes,
        "val_bytes": val_bytes,
        "elapsed_sec": round(elapsed, 3),
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"out_dir": out, **meta}


def load_cached_dataset(data_dir: Path) -> tuple[ByteBPETokenizer, list[int], list[int], dict[str, Any]]:
    d = data_dir.resolve()
    tok = ByteBPETokenizer.load(d / "bpe.json")
    train_ids = _read_u32(d / "train.bin")
    val_ids = _read_u32(d / "val.bin")
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    return tok, train_ids, val_ids, meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare cached binary token streams for MiniBrain Step 3/4.")
    parser.add_argument("--dataset", default="starter", choices=["starter", "local", "wiki-ko", "wiki-en"])
    parser.add_argument("--out", type=Path, required=True, help="Output cache directory")
    parser.add_argument("--corpus", type=Path, default=None, help="Input file or dir when --dataset local")
    parser.add_argument("--vocab-size", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--wiki-articles", type=int, default=60)
    args = parser.parse_args(argv)

    info = prepare_dataset(
        out_dir=args.out,
        dataset=args.dataset,
        corpus=args.corpus,
        vocab_size=args.vocab_size,
        seed=args.seed,
        val_ratio=args.val_ratio,
        wiki_articles=args.wiki_articles,
    )
    print(f"DATA_DIR={info['out_dir']}")
    print(f"DATASET={info['dataset']}")
    print(f"DOCS_COLLECTED={info['docs_collected']}")
    print(f"RAW_BYTES={info['raw_bytes']}")
    print(f"VOCAB_SIZE={info['vocab_size']}")
    print(f"TRAIN_TOKENS={info['train_tokens']}")
    print(f"VAL_TOKENS={info['val_tokens']}")
    print(f"VAL_BYTES={info['val_bytes']}")
    print(f"ELAPSED_SEC={info['elapsed_sec']:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
