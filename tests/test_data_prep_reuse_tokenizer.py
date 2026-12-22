"""data_prep --tokenizer: encode new data with an existing bpe.json (continued training)."""

from __future__ import annotations

import json

from minibrain import data_prep
from minibrain.bpe import ByteBPETokenizer


def test_reused_tokenizer_is_kept_and_recorded(tmp_path):
    first = tmp_path / "first"
    assert data_prep.main(["--dataset", "starter", "--out", str(first), "--vocab-size", "300", "--pretok", "gpt2"]) == 0
    corpus = tmp_path / "new.txt"
    corpus.write_text("\n".join(f"새로운 문서 {i} 는 계속 학습을 위한 다른 글이다." for i in range(40)) + "\n", encoding="utf-8")
    second = tmp_path / "second"
    rc = data_prep.main(["--dataset", "local", "--corpus", str(corpus), "--out", str(second),
                         "--vocab-size", "999", "--tokenizer", str(first / "bpe.json")])
    assert rc == 0
    assert (second / "bpe.json").read_text(encoding="utf-8") == (first / "bpe.json").read_text(encoding="utf-8")
    meta = json.loads((second / "meta.json").read_text(encoding="utf-8"))
    assert meta["tokenizer_from"].endswith("bpe.json")
    assert meta["pretok"] == "gpt2"
    tok = ByteBPETokenizer.load(first / "bpe.json")
    assert meta["vocab_size"] == tok.vocab_size
