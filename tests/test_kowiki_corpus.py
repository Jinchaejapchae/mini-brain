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
