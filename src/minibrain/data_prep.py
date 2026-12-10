"""Dataset downloaders and binary uint32 token cache for fast repeatable Step 3/4 experiments."""

from __future__ import annotations

import argparse
import array
import hashlib
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .bpe import ByteBPETokenizer
from .data import build_default_corpus, encode_stream, load_corpus, split_docs

if TYPE_CHECKING:  # numpy is only needed (and imported lazily) by the torch training path; core data prep stays dependency-free
    import numpy as np

    TokenStream = list[int] | np.ndarray  # token ids: Python list (legacy/MLX) or numpy uint16/uint32 array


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
    verbose: bool = False,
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
        if verbose:
            print(
                f"[wiki-{lang}] 수집 진행: {collected_articles}/{target_articles} 문서 ({len(docs)} 문장)",
                flush=True,
            )
        if collected_articles >= target_articles:
            break
    return docs


CODE_SUFFIXES = {".py", ".md", ".ts", ".tsx", ".js", ".sh", ".rs", ".go"}
SKIP_CODE_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", "dist", ".next"}


def _code_corpus_files(src_root: Path, max_files: int = 2000) -> list[Path]:
    files: list[Path] = []
    for path in sorted(src_root.rglob("*")):
        if len(files) >= max_files:
            break
        if not path.is_file() or path.suffix.lower() not in CODE_SUFFIXES:
            continue
        rel_parts = path.relative_to(src_root).parts[:-1]
        if any(part in SKIP_CODE_DIRS or part.startswith(".") for part in rel_parts):
            continue
        files.append(path)
    return files


def _sha256_file(path: Path) -> str:
    """Streaming sha256 (1 MiB chunks) so large corpora are never loaded into memory."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def corpus_identity(dataset: str, corpus: Path | None) -> dict[str, Any] | None:
    """Content identity of a local/code corpus for cache keying.

    sha256 over the sorted (relative path, file sha256) list of the files the loader reads, plus n_files and total_size.
    Absolute path and mtimes are deliberately excluded: a fresh `git clone` of the same content gives the same identity.
    """
    if dataset not in ("local", "code"):
        return None
    root = (corpus if corpus is not None else Path.cwd()).resolve()
    if not root.exists():
        return {"sha256": hashlib.sha256(b"").hexdigest(), "n_files": 0, "total_size": 0}
    if dataset == "code":
        files = _code_corpus_files(root)
    elif root.is_dir():
        files = sorted(list(root.glob("*.txt")) + list(root.glob("*.md")))
    else:
        files = [root]
    entries: list[tuple[str, str]] = []
    total = 0
    for f in files:
        rel = f.name if root.is_file() else f.relative_to(root).as_posix()
        entries.append((rel, _sha256_file(f)))
        total += f.stat().st_size
    entries.sort()
    top = hashlib.sha256()
    for rel, digest in entries:
        top.update(os.fsencode(rel) + b"\0" + digest.encode("ascii") + b"\n")
    return {"sha256": top.hexdigest(), "n_files": len(files), "total_size": total}


def load_code_corpus(
    root: Path,
    max_files: int = 2000,
    max_bytes_per_file: int = 200_000,
) -> list[str]:
    """Collect clean non-empty text lines from source/doc files while skipping caches and hidden dirs."""
    src_root = root.resolve()
    if not src_root.exists():
        raise FileNotFoundError(f"Code corpus directory not found: {src_root}")
    docs: list[str] = []
    for path in _code_corpus_files(src_root, max_files):
        raw = path.read_bytes()[:max_bytes_per_file].decode("utf-8", errors="ignore")
        for ln in raw.splitlines():
            clean = ln.strip()
            if clean:
                docs.append(clean)
    return docs


def fetch_hf_docs(
    dataset_name: str,
    config_name: str | None = None,
    split: str = "train",
    text_field: str = "text",
    max_docs: int = 20000,
) -> list[str]:
    """Stream text documents from Hugging Face Hub with lazy datasets import."""
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Hugging Face datasets 패키지가 필요합니다. Colab/로컬에서 `pip install datasets` 후 실행하세요."
        ) from exc

    ds = (
        load_dataset(dataset_name, config_name, split=split, streaming=True)
        if config_name
        else load_dataset(dataset_name, split=split, streaming=True)
    )
    docs: list[str] = []
    for row in ds:
        if len(docs) >= max_docs:
            break
        if not isinstance(row, dict):
            continue
        val = row.get(text_field)
        if not isinstance(val, str):
            continue
        clean = re.sub(r"\s+", " ", val).strip()
        if len(clean) >= 20:
            docs.append(clean)
    return docs


def _sample_bpe_text(train_docs: list[str], bpe_sample_bytes: int) -> str:
    if bpe_sample_bytes <= 0:
        return "\n".join(train_docs)
    picked: list[str] = []
    used_bytes = 0
    for doc in train_docs:
        b_len = len(doc.encode("utf-8")) + 1
        if picked and used_bytes + b_len > bpe_sample_bytes:
            break
        picked.append(doc)
        used_bytes += b_len
        if used_bytes >= bpe_sample_bytes:
            break
    return "\n".join(picked)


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
    bpe_sample_bytes: int = 0,
    hf_dataset: str | None = None,
    hf_config: str | None = None,
    hf_split: str = "train",
    hf_text_field: str = "text",
    hf_max_docs: int = 20000,
    verbose: bool = False,
) -> dict[str, Any]:
    t0 = time.monotonic()
    out = out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    corpus_id = corpus_identity(dataset, corpus)  # snapshot before reading, so a concurrent edit invalidates the cache
    if dataset == "starter":
        docs = build_default_corpus()
    elif dataset == "local":
        if corpus is None:
            raise ValueError("--corpus is required when --dataset local")
        docs = load_corpus(corpus)
    elif dataset == "code":
        docs = load_code_corpus(corpus if corpus is not None else Path.cwd())
    elif dataset == "wiki-ko":
        docs = fetch_wikipedia_docs(lang="ko", target_articles=wiki_articles, verbose=verbose)
    elif dataset == "wiki-en":
        docs = fetch_wikipedia_docs(lang="en", target_articles=wiki_articles, verbose=verbose)
    elif dataset == "hf":
        if not hf_dataset:
            raise ValueError("--hf-dataset is required when --dataset hf")
        docs = fetch_hf_docs(
            dataset_name=hf_dataset,
            config_name=hf_config,
            split=hf_split,
            text_field=hf_text_field,
            max_docs=hf_max_docs,
        )
    else:
        raise ValueError(
            f"Unknown dataset {dataset!r}; choose starter, local, code, wiki-ko, wiki-en, or hf"
        )

    if len(docs) < 6:
        raise RuntimeError(f"Too few clean documents collected ({len(docs)}) for dataset={dataset!r}")

    if verbose:
        print(f"[data_prep] 문서 {len(docs)}건 확보 → BPE(vocab={vocab_size}) 학습 시작...", flush=True)

    raw_text = "\n".join(docs) + "\n"
    (out / "raw_corpus.txt").write_text(raw_text, encoding="utf-8")
    train_docs, val_docs = split_docs(docs, seed=seed, val_ratio=val_ratio)
    bpe_text = _sample_bpe_text(train_docs, bpe_sample_bytes=bpe_sample_bytes)
    tok = ByteBPETokenizer.train(bpe_text, vocab_size=vocab_size)

    if verbose:
        print("[data_prep] train/val 토큰 인코딩 중...", flush=True)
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
        "vocab_size_requested": vocab_size,
        "bpe_sample_bytes": bpe_sample_bytes,
        "seed": seed,
        "hf_dataset": hf_dataset if dataset == "hf" else None,
        "hf_config": hf_config if dataset == "hf" else None,
        "hf_max_docs": hf_max_docs if dataset == "hf" else None,
        "hf_split": hf_split if dataset == "hf" else None,
        "hf_text_field": hf_text_field if dataset == "hf" else None,
        "wiki_articles": wiki_articles if dataset in ("wiki-ko", "wiki-en") else None,
        "corpus_id": corpus_id,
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


def read_u32_array(path: Path, vocab_size: int | None = None) -> np.ndarray:
    """Read a little-endian u32 token file as a numpy array (uint16 when every id fits, else uint32).

    ~4x smaller than the Python list from `_read_u32` (75M tokens: ~2.7 GB -> ~150 MB as uint16).
    """
    import numpy as np

    arr = np.fromfile(path, dtype="<u4")
    if arr.size == 0:
        return arr.astype(np.uint16 if (vocab_size or 0) <= 0xFFFF else np.uint32)
    if (vocab_size is None or vocab_size <= 0xFFFF) and int(arr.max()) <= 0xFFFF:
        return arr.astype(np.uint16)
    return arr.astype(np.uint32)


def load_cached_dataset(
    data_dir: Path, as_numpy: bool = False
) -> tuple[ByteBPETokenizer, TokenStream, TokenStream, dict[str, Any]]:
    """Load tokenizer + train/val streams. `as_numpy=True` returns numpy arrays instead of Python lists."""
    d = data_dir.resolve()
    tok = ByteBPETokenizer.load(d / "bpe.json")
    if as_numpy:
        train_ids: TokenStream = read_u32_array(d / "train.bin", tok.vocab_size)
        val_ids: TokenStream = read_u32_array(d / "val.bin", tok.vocab_size)
    else:
        train_ids = _read_u32(d / "train.bin")
        val_ids = _read_u32(d / "val.bin")
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    return tok, train_ids, val_ids, meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare cached binary token streams for MiniBrain Step 3/4/5.")
    parser.add_argument(
        "--dataset",
        default="starter",
        choices=["starter", "local", "code", "wiki-ko", "wiki-en", "hf"],
    )
    parser.add_argument("--out", type=Path, required=True, help="Output cache directory")
    parser.add_argument("--corpus", type=Path, default=None, help="Input file or dir when --dataset local or code")
    parser.add_argument("--vocab-size", type=int, default=1024)
    parser.add_argument("--bpe-sample-bytes", type=int, default=0, help="Sample prefix bytes for fast BPE training (0=all)")
    parser.add_argument("--hf-dataset", default=None, help="HF dataset repo ID when --dataset hf")
    parser.add_argument("--hf-config", default=None)
    parser.add_argument("--hf-split", default="train")
    parser.add_argument("--hf-text-field", default="text")
    parser.add_argument("--hf-max-docs", type=int, default=20000)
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
        bpe_sample_bytes=args.bpe_sample_bytes,
        hf_dataset=args.hf_dataset,
        hf_config=args.hf_config,
        hf_split=args.hf_split,
        hf_text_field=args.hf_text_field,
        hf_max_docs=args.hf_max_docs,
        verbose=True,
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
