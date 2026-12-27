"""scripts/web_corpus.py and scripts/merge_token_caches.py: web text -> filtered chunks -> one token cache."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _doc(i: int) -> str:
    return f"웹 문서 {i}번은 시험용으로 만든 한국어 글입니다. " + "평범한 내용이 이어집니다. " * 20


def test_build_filters_dedups_and_keeps_kobest_out(tmp_path: Path) -> None:
    mod = _load("web_corpus")
    copa_premise = "연구실에서 시료를 압축 성형기로 눌렀다"
    texts = [_doc(i) for i in range(40)]
    texts += [_doc(3)]  # duplicate
    texts += ["짧은 글"]  # too short
    texts += ["English only text. " * 30]  # not Korean
    texts += [_doc(50) + " 연락처 test@example.com"]  # personal info
    texts += [_doc(51) + " " + copa_premise + " 문장이 들어 있다"]  # holds a KoBEST test string
    web = tmp_path / "web.parquet"
    pq.write_table(pa.table({"text": texts}), web)
    kb = tmp_path / "kobest"
    kb.mkdir()
    pq.write_table(pa.table({"premise": [copa_premise], "alternative_1": ["가"], "alternative_2": ["나"],
                             "question": ["결과"], "label": [0]}), kb / "copa_test.parquet")
    pq.write_table(pa.table({"sentence": ["이 영화 정말 최고예요 강력 추천합니다"], "label": [1]}), kb / "sentineg_test.parquet")
    nsmc = tmp_path / "ratings.txt"
    rows = ["id\tdocument\tlabel"] + [f"{i}\t리뷰 {i}번 재미있었어요\t1" for i in range(25)]
    rows += ["99\t이 영화 정말 최고예요 강력 추천합니다\t1"]  # equals a SentiNeg test sentence
    nsmc.write_text("\n".join(rows) + "\n", encoding="utf-8")

    wiki = tmp_path / "wiki.txt"
    wiki.write_text("위키 글 하나는 이미 정리된 줄이다\n\n위키 글 둘\n위키 글 하나는 이미 정리된 줄이다\n", encoding="utf-8")
    out = tmp_path / "out"
    stats = mod.build(out, [web], [nsmc], kb, chunk_bytes=8000, max_bytes=0, seed=1, texts=[wiki])
    chunks = sorted(out.glob("chunk_*.txt"))
    assert len(chunks) == stats["chunks"] >= 2
    lines = [ln for c in chunks for ln in c.read_text(encoding="utf-8").splitlines()]
    assert all(c.stat().st_size <= 8000 for c in chunks)
    web_lines = [ln for ln in lines if ln.startswith("웹 문서")]
    assert len(web_lines) == 40 and len(set(web_lines)) == 40
    assert not any("example.com" in ln or copa_premise in ln for ln in lines)
    assert sorted(ln for ln in lines if ln.startswith("위키")) == ["위키 글 둘", "위키 글 하나는 이미 정리된 줄이다"]
    assert stats["text_lines"] == 2
    assert stats["duplicates"] == 2 and stats["personal_or_secret"] == 1 and stats["kobest_overlap_lines"] == 1
    assert stats["nsmc_equal_to_sentineg_test"] == 1 and stats["nsmc_reviews"] == 25
    reviews = [ln for ln in lines if ln.startswith("리뷰")]
    assert len(reviews) == 3 and not any("최고예요" in ln for ln in lines)
    assert json.loads((out / "stats.json").read_text(encoding="utf-8"))["chunks"] == len(chunks)
    assert not list(out.glob(".part_*"))


def test_max_bytes_stops_early(tmp_path: Path) -> None:
    mod = _load("web_corpus")
    web = tmp_path / "web.parquet"
    pq.write_table(pa.table({"text": [_doc(i) for i in range(50)]}), web)
    stats = mod.build(tmp_path / "out", [web], [], None, chunk_bytes=10**6, max_bytes=5000, seed=1)
    assert 0 < stats["bytes_written"] <= 5000 and stats["lines_written"] < 50


def test_merge_token_caches_joins_parts(tmp_path: Path) -> None:
    from minibrain.data_prep import load_cached_dataset, prepare_dataset

    merge = _load("merge_token_caches")
    a, b = tmp_path / "a", tmp_path / "b"
    prepare_dataset(out_dir=a, dataset="starter", vocab_size=512, seed=42)
    tok_path = a / "bpe.json"
    corpus = tmp_path / "c.txt"
    corpus.write_text("\n".join(f"다른 문장 {i} 입니다." for i in range(200)) + "\n", encoding="utf-8")
    prepare_dataset(out_dir=b, dataset="local", corpus=corpus, vocab_size=512, seed=42, tokenizer_path=tok_path)
    out = tmp_path / "m"
    meta = merge.merge(out, [a, b])
    _, ta, va, ma = load_cached_dataset(a)
    _, tb, vb, mb = load_cached_dataset(b)
    _, tm, vm, mm = load_cached_dataset(out)
    assert tm == ta + tb and vm == va + vb
    assert mm["train_tokens"] == ma["train_tokens"] + mb["train_tokens"] == meta["train_tokens"]

    c = tmp_path / "c"
    prepare_dataset(out_dir=c, dataset="local", corpus=corpus, vocab_size=300, seed=7)
    with pytest.raises(SystemExit):
        merge.merge(tmp_path / "bad", [a, c])


@pytest.mark.parametrize("use_grep", [True, False])
def test_drop_pattern_lines_with_and_without_grep(tmp_path: Path, monkeypatch, use_grep: bool) -> None:
    import shutil

    mod = _load("web_corpus")
    if not use_grep:
        monkeypatch.setattr(shutil, "which", lambda name: None)
    elif shutil.which("grep") is None:
        pytest.skip("no grep here")
    f = tmp_path / "chunk_000.txt"
    f.write_text("첫 줄은 그대로 둔다\n둘째 줄에는 시험 문장이 들어 있다고 하자\n셋째 줄\n", encoding="utf-8", newline="\n")
    assert mod.drop_pattern_lines(f, ["시험 문장이 들어 있다"], tmp_path) == 1
    assert f.read_text(encoding="utf-8") == "첫 줄은 그대로 둔다\n셋째 줄\n"
    assert mod.drop_pattern_lines(f, [], tmp_path) == 0


def test_pack_and_unpack_round_trip(tmp_path: Path) -> None:
    import numpy as np

    from minibrain.data_prep import load_cached_dataset, prepare_dataset

    tp = _load("token_cache_pack")
    a, b = tmp_path / "a", tmp_path / "b"
    prepare_dataset(out_dir=a, dataset="starter", vocab_size=512, seed=42)
    corpus = tmp_path / "c.txt"
    corpus.write_text("\n".join(f"다른 문장 {i} 입니다." for i in range(300)) + "\n", encoding="utf-8")
    prepare_dataset(out_dir=b, dataset="local", corpus=corpus, vocab_size=512, seed=42, tokenizer_path=a / "bpe.json")
    packed = tmp_path / "packed"
    manifest = tp.pack(packed, [a, b], chunk_tokens=1000)
    assert len(manifest["train"]["chunks"]) > 1  # small chunks: the join across chunk edges is exercised
    out = tmp_path / "unpacked"
    tp.unpack(packed, out)
    assert not (out / "train.bin").exists() and (out / "train.u16.bin").is_file()
    _, ta, va, _ = load_cached_dataset(a)
    _, tb, vb, _ = load_cached_dataset(b)
    _, tl, vl, ml = load_cached_dataset(out)
    assert tl == ta + tb and vl == va + vb and ml["train_tokens"] == len(ta) + len(tb)
    _, tn, vn, _ = load_cached_dataset(out, as_numpy=True)
    assert isinstance(tn, np.ndarray) and tn.dtype == np.uint16 and tn.tolist() == ta + tb
    total = sum((packed / c["file"]).stat().st_size for c in manifest["train"]["chunks"])
    assert total < 2 * len(tl)  # compressed below 2 bytes per token

    # a damaged chunk is caught, and a pack without its manifest is refused
    first = packed / manifest["train"]["chunks"][0]["file"]
    first.write_bytes(first.read_bytes()[:-3] + b"xyz")
    with pytest.raises(SystemExit):
        tp.unpack(packed, tmp_path / "bad")
    (packed / "pack.json").unlink()
    with pytest.raises(SystemExit):
        tp.unpack(packed, tmp_path / "bad2")


def test_pack_refuses_mixed_tokenizers(tmp_path: Path) -> None:
    from minibrain.data_prep import prepare_dataset

    tp = _load("token_cache_pack")
    a, c = tmp_path / "a", tmp_path / "c"
    prepare_dataset(out_dir=a, dataset="starter", vocab_size=512, seed=42)
    corpus = tmp_path / "c.txt"
    corpus.write_text("\n".join(f"문장 {i}" for i in range(200)) + "\n", encoding="utf-8")
    prepare_dataset(out_dir=c, dataset="local", corpus=corpus, vocab_size=300, seed=7)
    with pytest.raises(SystemExit):
        tp.pack(tmp_path / "p", [a, c])
