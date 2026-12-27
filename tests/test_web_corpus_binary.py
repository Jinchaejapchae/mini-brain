"""scripts/web_corpus.py drop_pattern_lines must keep a chunk whose text holds a NUL byte."""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "web_corpus.py"


def _load():
    spec = importlib.util.spec_from_file_location("web_corpus", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("use_grep", [True, False])
def test_drop_pattern_lines_keeps_a_chunk_with_a_nul_byte(tmp_path: Path, monkeypatch, use_grep: bool) -> None:
    mod = _load()
    if use_grep and shutil.which("grep") is None:
        pytest.skip("no grep on this machine")
    if not use_grep:
        monkeypatch.setattr(shutil, "which", lambda _name: None)
    f = tmp_path / "chunk_000.txt"
    f.write_text("첫 줄\n둘째 줄에는 \x00 문자가 있다\n셋째 줄에 시험 문장이 들어 있다\n넷째 줄\n", encoding="utf-8")
    assert mod.drop_pattern_lines(f, ["시험 문장이 들어 있다"], tmp_path) == 1
    assert f.read_text(encoding="utf-8") == "첫 줄\n둘째 줄에는 \x00 문자가 있다\n넷째 줄\n"
