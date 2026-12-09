"""Unit tests for ByteBPETokenizer."""

from __future__ import annotations

from pathlib import Path

from minibrain.bpe import BOS_ID, ByteBPETokenizer


def test_bpe_lossless_korean_english_emoji_roundtrip() -> None:
    corpus = "\n".join(
        [
            "작은 모델이 손실을 줄인다. Tiny model lowers loss!",
            "작은 모델은 문맥을 배운다. 🤖🔥",
            "   인덴트와\t탭\n줄바꿈  유지  ",
        ]
        * 5
    )
    tok = ByteBPETokenizer.train(corpus, vocab_size=340, min_freq=2)
    assert tok.bos_id == BOS_ID
    assert 257 <= tok.vocab_size <= 340

    samples = [
        "작은 모델이 손실을 줄인다.",
        "미등록 한자 漢字 및 이모지 🚀✨ 테스트!",
        "   leading and trailing   \n\n",
    ]
    for s in samples:
        ids = tok.encode(s, add_bos=False, add_eos=False)
        assert tok.decode(ids) == s
        assert tok.total_byte_len(ids) == len(s.encode("utf-8"))

        ids_bos = tok.encode(s, add_bos=True, add_eos=True)
        assert ids_bos[0] == BOS_ID and ids_bos[-1] == BOS_ID
        assert tok.decode(ids_bos) == s


def test_bpe_deterministic_and_save_load(tmp_path: Path) -> None:
    text = "RMSNorm과 RoPE는 작은 트랜스포머 학습을 안정화한다. " * 10
    tok1 = ByteBPETokenizer.train(text, vocab_size=310, min_freq=2)
    tok2 = ByteBPETokenizer.train(text, vocab_size=310, min_freq=2)
    assert tok1.merges == tok2.merges

    out = tmp_path / "bpe.json"
    tok1.save(out)
    tok3 = ByteBPETokenizer.load(out)
    assert tok3.merges == tok1.merges
    probe = "RMSNorm RoPE 테스트!"
    assert tok3.encode(probe, add_bos=True) == tok1.encode(probe, add_bos=True)
