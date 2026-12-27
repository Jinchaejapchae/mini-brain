"""Korean web text for pretraining, written as shuffled chunk files that each fit in memory for `data_prep`.

Sources (any mix):
  --parquet   FineWeb-2-style parquet files with a `text` column (e.g. HuggingFaceFW/fineweb-2 kor_Hang or
              minpeter/fineweb-2-edu-korean). Kept: 300 to 20,000 characters, at least 40% Hangul, no e-mail address,
              phone number or secret (`posttrain_data.contains_personal_info` / `contains_secret`).
  --nsmc      NSMC movie review files (id<TAB>document<TAB>label, CC0), joined 10 reviews to a line.
  --text      Plain text files that are already clean, one document per line (e.g. `kowiki_corpus.py` output),
              taken as they are. Reviews and these files go in first, so --max-bytes only ever trims the parquets.
Documents are deduplicated on their first 200 characters. With --kobest-dir (the `<task>_test.parquet` files that
`scripts/kobest_eval.py` reads), every line holding a KoBEST test string of 12 characters or more is dropped, and so
is every review equal to a SentiNeg test sentence, so the scores stay honest.

Each document goes to a random chunk; each chunk is shuffled on its own and kept under --chunk-bytes, so the whole
corpus never has to sit in memory. Run `python -m minibrain.data_prep` on each chunk with one tokenizer, then join
the caches with `scripts/merge_token_caches.py`.

    python scripts/web_corpus.py --out web/ --parquet edu/*.parquet --nsmc nsmc/ratings.txt --kobest-dir kobest/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Iterable, Iterator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from minibrain.posttrain_data import contains_personal_info, contains_secret  # noqa: E402

HANGUL = re.compile(r"[\uac00-\ud7a3]")
SPACE = re.compile(r"\s+")
KOBEST_FIELDS = {
    "boolq": ("paragraph", "question"),
    "copa": ("premise", "alternative_1", "alternative_2"),
    "hellaswag": ("context", "ending_1", "ending_2", "ending_3", "ending_4"),
    "sentineg": ("sentence",),
    "wic": ("context_1", "context_2"),
}
MIN_PATTERN_CHARS = 12  # shorter test strings ("예", a lone word) would drop ordinary text


def clean_doc(text: object, stats: dict[str, int]) -> str | None:
    """One web document as a single line, or None when the filter drops it."""
    if not isinstance(text, str) or not 300 <= len(text) <= 20000 or len(HANGUL.findall(text)) < 0.4 * len(text):
        stats["short_long_or_foreign"] += 1
        return None
    if contains_personal_info(text) or contains_secret(text):
        stats["personal_or_secret"] += 1
        return None
    return SPACE.sub(" ", text).strip()


def doc_key(line: str) -> bytes:
    return hashlib.md5(line[:200].encode("utf-8")).digest()


def kobest_patterns(kobest_dir: Path) -> tuple[list[str], set[str]]:
    """(test strings to keep out of the corpus, SentiNeg test sentences)."""
    import pyarrow.parquet as pq

    pats: set[str] = set()
    senti: set[str] = set()
    for task, fields in KOBEST_FIELDS.items():
        f = kobest_dir / f"{task}_test.parquet"
        if not f.exists():
            continue
        for row in pq.read_table(f).to_pylist():
            for name in fields:
                v = SPACE.sub(" ", str(row.get(name) or "")).strip()
                if task == "sentineg" and name == "sentence":
                    senti.add(v)
                if len(v) >= MIN_PATTERN_CHARS:
                    pats.add(v)
    return sorted(pats), senti


def drop_pattern_lines(path: Path, patterns: list[str], workdir: Path) -> int:
    """Remove every line of `path` that contains any of `patterns`; returns how many lines went.

    GNU grep -F (Aho-Corasick in C) when available: thousands of fixed strings over GBs in minutes. Otherwise a
    slower pure-Python scan, fine for small files."""
    import shutil
    import subprocess

    if not patterns:
        return 0
    before = sum(1 for _ in open(path, encoding="utf-8"))
    grep = shutil.which("grep")
    kept = path.with_suffix(".kept")
    if grep:
        pat_file = workdir / ".kobest_patterns.txt"
        pat_file.write_text("\n".join(patterns) + "\n", encoding="utf-8", newline="\n")
        with open(kept, "wb") as fo:
            # -a: read the chunk as text even when a document holds a NUL byte. Without it grep calls the file
            # binary, prints only "binary file matches" and exits 0, and the whole chunk would be replaced by nothing.
            r = subprocess.run([grep, "-a", "-v", "-F", "-f", str(pat_file), str(path)], stdout=fo,
                               env={**os.environ, "LC_ALL": "C"})
        if r.returncode not in (0, 1):  # 1 = every line matched (nothing kept)
            raise RuntimeError(f"grep failed with exit {r.returncode}")
    else:
        with open(path, encoding="utf-8") as fi, open(kept, "w", encoding="utf-8", newline="\n") as fo:
            for line in fi:
                if not any(p in line for p in patterns):
                    fo.write(line)
    kept.replace(path)
    return before - sum(1 for _ in open(path, encoding="utf-8"))


def parquet_texts(path: Path) -> Iterator[object]:
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=2000, columns=["text"]):
        yield from batch.column("text").to_pylist()


def nsmc_lines(paths: list[Path], senti_test: set[str], rng: random.Random, stats: dict[str, int]) -> list[str]:
    reviews: list[str] = []
    for p in paths:
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines()):
            parts = line.split("\t")
            if i == 0 and parts[:2] == ["id", "document"] or len(parts) != 3 or not parts[1].strip():
                continue
            r = SPACE.sub(" ", parts[1]).strip()
            if r in senti_test:
                stats["nsmc_equal_to_sentineg_test"] += 1
                continue
            if contains_personal_info(r) or contains_secret(r):
                stats["nsmc_personal_or_secret"] += 1
                continue
            reviews.append(r)
    reviews = list(dict.fromkeys(reviews))
    rng.shuffle(reviews)
    stats["nsmc_reviews"] = len(reviews)
    return [" ".join(reviews[i:i + 10]) for i in range(0, len(reviews), 10)]


def build(out: Path, parquets: list[Path], nsmc: list[Path], kobest_dir: Path | None, chunk_bytes: int,
          max_bytes: int, seed: int, texts: list[Path] | None = None) -> dict[str, int]:
    rng = random.Random(seed)
    stats = {k: 0 for k in ("docs_seen", "short_long_or_foreign", "personal_or_secret", "duplicates",
                            "kobest_overlap_lines", "nsmc_equal_to_sentineg_test", "nsmc_personal_or_secret",
                            "nsmc_reviews", "text_lines", "lines_written", "bytes_written")}
    pats, senti = kobest_patterns(kobest_dir) if kobest_dir else ([], set())
    stats["kobest_patterns"] = len(pats)
    texts = list(texts or [])
    est_total = (sum(p.stat().st_size for p in parquets) * 2 + sum(p.stat().st_size for p in nsmc)
                 + sum(p.stat().st_size for p in texts))
    if max_bytes:
        est_total = min(est_total, max_bytes)
    n_chunks = max(1, -(-est_total // chunk_bytes))
    out.mkdir(parents=True, exist_ok=True)
    tmp = [open(out / f".part_{i:03d}.txt", "w", encoding="utf-8", newline="\n") for i in range(n_chunks)]
    sizes = [0] * n_chunks
    seen: set[bytes] = set()

    def emit(line: str) -> bool:
        n = len(line.encode("utf-8")) + 1
        if max_bytes and stats["bytes_written"] + n > max_bytes:
            return False
        open_ = [i for i in range(n_chunks) if sizes[i] + n <= chunk_bytes]
        if not open_:
            tmp.append(open(out / f".part_{len(tmp):03d}.txt", "w", encoding="utf-8", newline="\n"))
            sizes.append(0)
            open_ = [len(tmp) - 1]
        i = rng.choice(open_)
        tmp[i].write(line + "\n")
        sizes[i] += n
        stats["lines_written"] += 1
        stats["bytes_written"] += n
        return True

    full = False
    for line in nsmc_lines(nsmc, senti, rng, stats) if nsmc else []:
        if not emit(line):
            full = True
            break
    for p in texts:
        if full:
            break
        with open(p, encoding="utf-8") as fi:
            for raw in fi:
                line = SPACE.sub(" ", raw).strip()
                if not line:
                    continue
                k = doc_key(line)
                if k in seen:
                    stats["duplicates"] += 1
                    continue
                seen.add(k)
                if not emit(line):
                    full = True
                    break
                stats["text_lines"] += 1
    for p in parquets:
        if full:
            break
        for text in parquet_texts(p):
            stats["docs_seen"] += 1
            line = clean_doc(text, stats)
            if line is None:
                continue
            k = doc_key(line)
            if k in seen:
                stats["duplicates"] += 1
                continue
            seen.add(k)
            if not emit(line):
                full = True
                break
        print(json.dumps({"file": p.name, **stats}, ensure_ascii=False), flush=True)
    for f in tmp:
        f.close()
    for old in out.glob("chunk_*.txt"):
        old.unlink()
    n = 0
    for i in range(len(tmp)):
        part = out / f".part_{i:03d}.txt"
        lines = part.read_text(encoding="utf-8").splitlines()
        part.unlink()
        if not lines:
            continue
        rng.shuffle(lines)
        chunk = out / f"chunk_{n:03d}.txt"
        chunk.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        del lines
        stats["kobest_overlap_lines"] += drop_pattern_lines(chunk, pats, out)
        n += 1
    stats["chunks"] = n
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--parquet", type=Path, nargs="*", default=[])
    ap.add_argument("--nsmc", type=Path, nargs="*", default=[])
    ap.add_argument("--text", type=Path, nargs="*", default=[], help="Clean text files, one document per line")
    ap.add_argument("--kobest-dir", type=Path, default=None)
    ap.add_argument("--chunk-bytes", type=int, default=1_800_000_000, help="Largest chunk (data_prep holds one in RAM)")
    ap.add_argument("--max-bytes", type=int, default=0, help="Stop once this much text is written (0 = all)")
    ap.add_argument("--seed", type=int, default=2035)
    a = ap.parse_args(argv)
    stats = build(a.out, a.parquet, a.nsmc, a.kobest_dir, a.chunk_bytes, a.max_bytes, a.seed, a.text)
    print("WEB_CORPUS=" + json.dumps(stats, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
