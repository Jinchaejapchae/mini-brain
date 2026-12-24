"""Wikipedia parquet shards (Korean, or English to mix in) -> a pretraining corpus (one article per line) and titled JSONL.

    python scripts/kowiki_corpus.py --out data/kowiki_full shard0.parquet shard1.parquet shard2.parquet

Writes into --out:
  corpus.txt              one cleaned article per line (feed to `data_prep --dataset local --corpus`)
  train_articles.jsonl    {"title","text"} of the articles data_prep puts in the TRAIN split (feed to
                          `posttrain_data --wiki-jsonl`), so definition Q&A never comes from a validation article
  val_articles.jsonl      the held-out articles, for evaluation

The train/val split repeats `data.split_docs(seed, val_ratio)`, so pass the same --seed/--val-ratio to data_prep.
Paragraphs under 30 characters and "각주 / 외부 링크 / 참고 문헌 / 같이 보기" lines are dropped, articles under 200
characters are skipped and each article is cut at --max-chars. Needs pyarrow (preinstalled on Colab).

English shards use the same cleaning (plus "References / External links / See also / Further reading"); take a slice
with --max-bytes-per-shard and append its corpus.txt to the Korean one to mix languages before data_prep.

Appending changes the corpus that data_prep splits, so the train/val JSONL written above no longer match its split. After
appending, rewrite them from the combined corpus (run once per --out folder, with the same --seed/--val-ratio):

    python scripts/kowiki_corpus.py --resplit data/combined/corpus.txt --out data/kowiki_full
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

TAIL_PREFIXES = ("각주", "외부 링크", "참고 문헌", "같이 보기", "References", "External links", "See also", "Further reading")


def clean_article(text: str, max_chars: int = 6000) -> str | None:
    paras = [p.strip() for p in text.split("\n") if p.strip()]
    paras = [p for p in paras if len(p) >= 30 and not p.startswith(TAIL_PREFIXES)]
    body = re.sub(r"\s+", " ", " ".join(paras)).strip()
    if len(body) < 200:
        return None
    return body[:max_chars]


def iter_parquet(paths: list[Path], max_bytes_per_shard: int):
    import pyarrow.parquet as pq

    for src in paths:
        total = 0
        for batch in pq.ParquetFile(src).iter_batches(batch_size=2000, columns=["title", "text"]):
            for title, text in zip(batch.column("title").to_pylist(), batch.column("text").to_pylist()):
                if not isinstance(title, str) or not isinstance(text, str):
                    continue
                yield src, title, text
                total += len(text.encode("utf-8"))
            if max_bytes_per_shard and total >= max_bytes_per_shard:
                break


def build(paths: list[Path], out: Path, seed: int = 42, val_ratio: float = 0.02, max_chars: int = 6000,
          max_bytes_per_shard: int = 0) -> dict[str, int]:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from minibrain.data import split_docs

    out.mkdir(parents=True, exist_ok=True)
    items: list[tuple[str, str, str]] = []
    for _src, title, text in iter_parquet(paths, max_bytes_per_shard):
        line = clean_article(text, max_chars)
        if line is not None:
            items.append((title, text, line))
    with open(out / "corpus.txt", "w", encoding="utf-8") as fh:
        for _t, _x, line in items:
            fh.write(line + "\n")
    _train, val = split_docs([it[2] for it in items], seed=seed, val_ratio=val_ratio)
    val_set = set(val)
    n_train = n_val = 0
    with open(out / "train_articles.jsonl", "w", encoding="utf-8") as ft, open(out / "val_articles.jsonl", "w", encoding="utf-8") as fv:
        for title, text, line in items:
            rec = json.dumps({"title": title, "text": text}, ensure_ascii=False) + "\n"
            if line in val_set:
                fv.write(rec)
                n_val += 1
            else:
                ft.write(rec)
                n_train += 1
    return {"articles": len(items), "train": n_train, "val": n_val,
            "bytes": sum(len(it[2].encode("utf-8")) + 1 for it in items)}


def resplit(corpus_txt: Path, out: Path, seed: int = 42, val_ratio: float = 0.02, max_chars: int = 6000) -> dict[str, int]:
    """Rewrite out/train_articles.jsonl and out/val_articles.jsonl so they follow data_prep's split of `corpus_txt`.

    Needed after other lines were appended to corpus.txt (e.g. English mixed into Korean): data_prep then shuffles a
    different list, and some articles marked train here would be in its validation split."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from minibrain.data import load_corpus, split_docs

    _train, val = split_docs(load_corpus(corpus_txt), seed=seed, val_ratio=val_ratio)
    val_set = set(val)
    rows: list[str] = []
    for name in ("train_articles.jsonl", "val_articles.jsonl"):
        p = out / name
        if p.is_file():
            rows.extend(ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip())
    n_train = n_val = 0
    with open(out / "train_articles.jsonl", "w", encoding="utf-8") as ft, open(out / "val_articles.jsonl", "w", encoding="utf-8") as fv:
        for row in rows:
            line = clean_article(json.loads(row).get("text", ""), max_chars)
            if line is not None and line in val_set:
                fv.write(row + "\n")
                n_val += 1
            else:
                ft.write(row + "\n")
                n_train += 1
    return {"train": n_train, "val": n_val}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("parquet", type=Path, nargs="*")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-ratio", type=float, default=0.02)
    ap.add_argument("--max-chars", type=int, default=6000)
    ap.add_argument("--max-bytes-per-shard", type=int, default=0, help="0 = whole shard")
    ap.add_argument("--resplit", type=Path, default=None,
                    help="corpus.txt that data_prep will read: rewrite --out's train/val JSONL to its split (no parquet)")
    a = ap.parse_args(argv)
    if a.resplit is not None:
        if a.parquet:
            ap.error("--resplit takes no parquet files")
        info = resplit(a.resplit, a.out, a.seed, a.val_ratio, a.max_chars)
    elif not a.parquet:
        ap.error("give parquet files, or --resplit CORPUS")
    else:
        info = build(a.parquet, a.out, a.seed, a.val_ratio, a.max_chars, a.max_bytes_per_shard)
    for k, v in info.items():
        print(f"{k.upper()}={v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
