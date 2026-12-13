"""Bit-identical parity tests for the Pure-Rust BPE training and encoding accelerator."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from minibrain import rust_bpe
from minibrain.bpe import ByteBPETokenizer
from minibrain.data_prep import _encode_stream_compact, prepare_dataset

ROOT = Path(__file__).resolve().parents[1]
RUST_DIR = ROOT / "rust"
RUST_MANIFEST = RUST_DIR / "Cargo.toml"

RICH_CORPUS = (
    "MiniBrain builds small language models in Python and accelerates BPE in Rust.\n"
    "Hello, world!  \tIt's tiny, they're fast, we'll test I'd you've I'm & 12345 numbers.\r\n"
    "안녕하세요 반갑습니다. 작은 모델이 손실을 줄인다! 한글\u00a0공백\u3000전각\x0b수직\x0c폼피드.\n"
    "Tie-break check: aa bb cc dd ab cd ef gh aa bb cc dd ab cd ef gh.\n"
    "Emoji 🚀✨🔥 and symbols @#$%^&*()_+-=[]{}|;:',.<>?/`~   \n\n"
) * 12


def _cargo_bin_name() -> str:
    return "minibrain-rs.exe" if sys.platform == "win32" else "minibrain-rs"


@pytest.fixture(scope="module")
def rust_bin() -> Path:
    release_bin = RUST_DIR / "target" / "release" / _cargo_bin_name()
    if release_bin.is_file():
        return release_bin
    if shutil.which("cargo") is None:
        pytest.skip("cargo not installed: skipping Rust BPE parity tests")
    res = subprocess.run(
        ["cargo", "build", "--manifest-path", str(RUST_MANIFEST)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        pytest.fail(f"cargo build failed:\n{res.stderr}")
    exe = RUST_DIR / "target" / "debug" / _cargo_bin_name()
    assert exe.is_file(), f"expected compiled binary at {exe}"
    return exe


def test_rust_bpe_has_no_torch_or_numpy_dependency() -> None:
    code = (
        "import sys; import minibrain.rust_bpe, minibrain.bpe, minibrain.data_prep; "
        "assert 'torch' not in sys.modules and 'numpy' not in sys.modules"
    )
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr


def test_backend_validation_and_env_disable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MINIBRAIN_RUST_BPE", "off")
    assert rust_bpe.find_rust_binary() is None

    with pytest.raises(ValueError, match="backend"):
        ByteBPETokenizer.train("hello hello", vocab_size=260, backend="invalid")

    tok = ByteBPETokenizer.train("hello hello", vocab_size=260, backend="python")
    with pytest.raises(ValueError, match="backend"):
        _encode_stream_compact(["hello"], tok, backend="invalid")


@pytest.mark.parametrize("pretok", ["legacy", "gpt2"])
@pytest.mark.parametrize("min_freq", [1, 2, 5])
def test_train_parity_legacy_and_gpt2(
    rust_bin: Path,
    monkeypatch: pytest.MonkeyPatch,
    pretok: str,
    min_freq: int,
) -> None:
    monkeypatch.delenv("MINIBRAIN_RUST_BPE", raising=False)
    monkeypatch.setenv("MINIBRAIN_RUST_BIN", str(rust_bin))

    tok_py = ByteBPETokenizer.train(RICH_CORPUS, vocab_size=360, min_freq=min_freq, pretok=pretok, backend="python")
    tok_rs = ByteBPETokenizer.train(RICH_CORPUS, vocab_size=360, min_freq=min_freq, pretok=pretok, backend="rust")

    assert tok_rs.pretok == tok_py.pretok
    assert tok_rs.vocab_size == tok_py.vocab_size
    assert tok_rs.merges == tok_py.merges
    assert tok_rs.to_dict() == tok_py.to_dict()


@pytest.mark.parametrize("pretok", ["legacy", "gpt2"])
def test_encode_docs_parity(
    rust_bin: Path,
    monkeypatch: pytest.MonkeyPatch,
    pretok: str,
) -> None:
    monkeypatch.delenv("MINIBRAIN_RUST_BPE", raising=False)
    monkeypatch.setenv("MINIBRAIN_RUST_BIN", str(rust_bin))

    tok = ByteBPETokenizer.train(RICH_CORPUS, vocab_size=340, pretok=pretok, backend="python")

    doc_cases: list[list[str]] = [
        [],
        [""],
        ["", "a", ""],
        [
            "안녕하세요\n두번째 줄\r\n세번째\0널문자 포함",
            "It's a test: they're 99.9% identical! 🚀\u00a0\u3000",
            "   leading and trailing spaces\t\t",
            RICH_CORPUS[:1500],
        ],
    ]
    for docs in doc_cases:
        ids_py, bytes_py = _encode_stream_compact(docs, tok, backend="python")
        ids_rs, bytes_rs = _encode_stream_compact(docs, tok, backend="rust")
        assert list(ids_rs) == list(ids_py)
        assert bytes_rs == bytes_py


@pytest.mark.parametrize("pretok", ["legacy", "gpt2"])
def test_prepare_dataset_byte_identical_python_vs_rust(
    rust_bin: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pretok: str,
) -> None:
    corpus_file = tmp_path / "corpus.txt"
    lines = [
        f"문서 {i}: 작은 언어 모델이 한국어와 English contractions (it's, we'll, they're) {i * 7} 을 학습합니다."
        for i in range(600)
    ]
    corpus_text = "\n".join(lines) + "\n"
    assert len(corpus_text.encode("utf-8")) > rust_bpe.RUST_ENCODE_MIN_BYTES * 2
    corpus_file.write_text(corpus_text, encoding="utf-8")

    out_py = tmp_path / f"out_py_{pretok}"
    out_rs = tmp_path / f"out_rs_{pretok}"

    monkeypatch.setenv("MINIBRAIN_RUST_BPE", "off")
    meta_py = prepare_dataset(
        out_dir=out_py,
        dataset="local",
        corpus=corpus_file,
        vocab_size=420,
        seed=42,
        pretok=pretok,
    )

    monkeypatch.delenv("MINIBRAIN_RUST_BPE", raising=False)
    monkeypatch.setenv("MINIBRAIN_RUST_BIN", str(rust_bin))
    meta_rs = prepare_dataset(
        out_dir=out_rs,
        dataset="local",
        corpus=corpus_file,
        vocab_size=420,
        seed=42,
        pretok=pretok,
    )

    for key in ("vocab_size", "train_tokens", "val_tokens", "train_bytes", "val_bytes", "docs_collected"):
        assert meta_rs[key] == meta_py[key], f"meta mismatch on {key}"

    for fname in ("bpe.json", "train.bin", "val.bin"):
        assert (out_rs / fname).read_bytes() == (out_py / fname).read_bytes(), f"{fname} bytes differ!"
