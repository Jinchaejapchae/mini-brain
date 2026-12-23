"""scripts/kowiki_corpus.py: parquet -> corpus lines + titled train/val JSONL with data_prep's split."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

from minibrain.data import split_docs  # noqa: E402

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "kowiki_corpus.py"


def _load():
    spec = importlib.util.spec_from_file_location("kowiki_corpus", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_clean_article_drops_short_paragraphs_and_tails():
    mod = _load()
    body = "가" * 250
    assert mod.clean_article(f"짧음\n{body}\n각주 {'나' * 40}") == body
    assert mod.clean_article("너무 짧은 글이다." * 2) is None
    assert len(mod.clean_article("다" * 9000, max_chars=6000)) == 6000


def test_build_matches_data_prep_split(tmp_path):
    mod = _load()
    titles = [f"문서{i}" for i in range(60)]
    texts = [f"문서{i}는 테스트용 가상의 문서이다. " + "내용 " * 80 for i in range(60)]
    src = tmp_path / "s.parquet"
    pq.write_table(pa.table({"title": titles, "text": texts}), src)
    info = mod.build([src], tmp_path / "out", seed=42, val_ratio=0.1)
    assert info["articles"] == 60 and info["train"] + info["val"] == 60
    lines = (tmp_path / "out" / "corpus.txt").read_text(encoding="utf-8").splitlines()
    _train, val = split_docs(lines, seed=42, val_ratio=0.1)
    val_rows = [json.loads(ln) for ln in (tmp_path / "out" / "val_articles.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {mod.clean_article(r["text"]) for r in val_rows} == set(val)
    train_rows = (tmp_path / "out" / "train_articles.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(train_rows) == info["train"]


def _rows(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def test_resplit_follows_data_prep_after_mixing_in_english(tmp_path):
    mod = _load()
    ko_src, en_src = tmp_path / "ko.parquet", tmp_path / "en.parquet"
    pq.write_table(
        pa.table({"title": [f"문서{i}" for i in range(80)], "text": [f"문서{i}는 가상의 문서이다. " + "내용 " * 80 for i in range(80)]}),
        ko_src,
    )
    pq.write_table(
        pa.table({"title": [f"Doc{i}" for i in range(40)], "text": [f"Doc{i} is a made-up article. " + "words " * 60 for i in range(40)]}),
        en_src,
    )
    ko, en = tmp_path / "ko", tmp_path / "en"
    mod.build([ko_src], ko, seed=42, val_ratio=0.1)
    mod.build([en_src], en, seed=42, val_ratio=0.1)
    with open(ko / "corpus.txt", "a", encoding="utf-8") as fh:  # what the Colab notebook does to mix languages
        fh.write((en / "corpus.txt").read_text(encoding="utf-8"))
    lines = (ko / "corpus.txt").read_text(encoding="utf-8").splitlines()
    _train, val = split_docs(lines, seed=42, val_ratio=0.1)
    val_set = set(val)
    leaked = [r for r in _rows(ko / "train_articles.jsonl") if mod.clean_article(r["text"]) in val_set]
    assert leaked, "mixing must change data_prep's split, or this test proves nothing"

    for d in (ko, en):
        mod.main(["--resplit", str(ko / "corpus.txt"), "--out", str(d), "--seed", "42", "--val-ratio", "0.1"])
    train_lines = {mod.clean_article(r["text"]) for d in (ko, en) for r in _rows(d / "train_articles.jsonl")}
    val_lines = {mod.clean_article(r["text"]) for d in (ko, en) for r in _rows(d / "val_articles.jsonl")}
    assert not (train_lines & val_set)
    assert val_lines == val_set
    assert len(_rows(ko / "train_articles.jsonl")) + len(_rows(ko / "val_articles.jsonl")) == 80
