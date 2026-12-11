"""Integration tests for CWD-independent PyTorch CLI, checkpoint reload, and ablation."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

from minibrain.ablate import run_ablation


def _extract_val(stdout: str, key: str) -> str:
    for ln in stdout.splitlines():
        if ln.startswith(f"{key}="):
            return ln.split("=", 1)[1].strip()
    raise AssertionError(f"Missing {key} in stdout:\n{stdout}")


def test_train_torch_cli_cwd_independent_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    ckpt = tmp_path / "minibrain.pt"

    p1 = subprocess.run(
        [
            sys.executable,
            "-m",
            "minibrain.train_torch",
            "--preset",
            "micro",
            "--steps",
            "20",
            "--batch-size",
            "4",
            "--samples",
            "2",
            "--save",
            str(ckpt),
        ],
        cwd=tempfile.gettempdir(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p1.returncode == 0, p1.stderr
    assert ckpt.is_file()

    init_bpb = float(_extract_val(p1.stdout, "INIT_VAL_BPB"))
    val_bpb = float(_extract_val(p1.stdout, "VAL_BPB"))
    assert val_bpb < init_bpb

    p2 = subprocess.run(
        [
            sys.executable,
            "-m",
            "minibrain.train_torch",
            "--load",
            str(ckpt),
            "--steps",
            "0",
            "--samples",
            "2",
        ],
        cwd=tempfile.gettempdir(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p2.returncode == 0, p2.stderr
    assert _extract_val(p1.stdout, "FINAL_VAL_LOSS") == _extract_val(p2.stdout, "FINAL_VAL_LOSS")
    assert _extract_val(p1.stdout, "VAL_BPB") == _extract_val(p2.stdout, "VAL_BPB")


def test_ablate_smoke_runs_three_variants() -> None:
    rows = run_ablation(preset="micro", steps=10, batch_size=4, seed=42, device="cpu")
    assert [r["variant"] for r in rows] == ["legacy_gpt", "modern_adamw", "modern_muon"]
    for row in rows:
        assert row["final_bpb"] < row["init_bpb"]
