"""Contract tests verifying Apple MLX parity with PyTorch CLI & config (plus live test when on Mac)."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

from minibrain.config import ModelConfig
from minibrain.model_mlx import MLX_AVAILABLE, MLXModernGPT
from minibrain.train_torch import build_arg_parser

PKG_DIR = Path(__file__).resolve().parents[1] / "src" / "minibrain"


def test_mlx_modules_ast_valid_and_cli_contract() -> None:
    for fname in ("model_mlx.py", "train_mlx.py"):
        src = (PKG_DIR / fname).read_text(encoding="utf-8")
        ast.parse(src, filename=fname)

    train_mlx_src = (PKG_DIR / "train_mlx.py").read_text(encoding="utf-8")
    assert "VAL_BPB=" in train_mlx_src
    assert "build_arg_parser" in train_mlx_src

    parser = build_arg_parser("mlx")
    opts = {opt for action in parser._actions for opt in action.option_strings}
    for req in ("--preset", "--norm", "--pos", "--mlp", "--n-kv-head", "--steps", "--seed"):
        assert req in opts

    if not MLX_AVAILABLE:
        proc = subprocess.run(
            [sys.executable, "-m", "minibrain.train_mlx", "--preset", "micro", "--steps", "1"],
            cwd="/tmp",
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 2
        assert "setup_mac.sh" in proc.stderr


@pytest.mark.skipif(not MLX_AVAILABLE, reason="Apple MLX runtime unavailable on Linux")
def test_mlx_live_forward_and_causal_mask() -> None:
    import mlx.core as mx

    cfg = ModelConfig(vocab_size=300, block_size=16, n_layer=2, n_head=4, n_kv_head=2, n_embd=32)
    model = MLXModernGPT(cfg)
    x1 = mx.array([[10, 20, 30, 40, 50, 60]], dtype=mx.int32)
    x2 = mx.array([[10, 20, 30, 40, 50, 99]], dtype=mx.int32)
    l1 = model(x1)
    l2 = model(x2)
    mx.eval(l1, l2)
    diff_prefix = float(mx.max(mx.abs(l1[:, :5, :] - l2[:, :5, :])).item())
    assert diff_prefix < 1e-5
