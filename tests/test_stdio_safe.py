"""make_stdio_safe: Korean output must not crash a CLI whose stdout cannot encode it (e.g. Windows cp1252 pipes)."""

from __future__ import annotations

import io
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from minibrain.cli_common import make_stdio_safe

SRC = str(Path(__file__).resolve().parents[1] / "src")


def test_make_stdio_safe_only_changes_the_error_handler(monkeypatch):
    out = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict")
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", io.TextIOWrapper(io.BytesIO(), encoding="utf-8", errors="strict"))
    make_stdio_safe()
    assert out.encoding == "cp1252" and out.errors == "replace"
    print("한글 abc", file=out, flush=True)  # would raise UnicodeEncodeError before
    assert sys.stderr.encoding == "utf-8"


def test_make_stdio_safe_ignores_streams_without_reconfigure(monkeypatch):
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    monkeypatch.setattr(sys, "stderr", io.StringIO())
    make_stdio_safe()  # must not raise


def test_utf8_output_is_byte_identical(tmp_path):
    code = "from minibrain.cli_common import make_stdio_safe\nimport sys\nif sys.argv[1] == '1': make_stdio_safe()\nprint('한글 ok ✓')"
    env = dict(os.environ, PYTHONPATH=SRC, PYTHONIOENCODING="utf-8")
    a = subprocess.run([sys.executable, "-c", code, "0"], env=env, capture_output=True, cwd=tempfile.gettempdir())
    b = subprocess.run([sys.executable, "-c", code, "1"], env=env, capture_output=True, cwd=tempfile.gettempdir())
    assert a.returncode == b.returncode == 0 and a.stdout == b.stdout
    assert a.stdout.replace(b"\r\n", b"\n") == "한글 ok ✓\n".encode()  # Windows prints CRLF


def test_data_prep_cli_survives_cp1252_stdout(tmp_path):
    env = dict(os.environ, PYTHONPATH=SRC, PYTHONIOENCODING="cp1252")
    p = subprocess.run(
        [sys.executable, "-m", "minibrain.data_prep", "--dataset", "starter", "--out", str(tmp_path / "d"), "--vocab-size", "512"],
        env=env, capture_output=True, cwd=tempfile.gettempdir(), timeout=300,
    )
    assert p.returncode == 0, p.stderr.decode("cp1252", "replace")
    assert b"UnicodeEncodeError" not in p.stderr
