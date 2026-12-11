"""Contract tests verifying Apple MLX parity, zero torch import, Step 4 symbols, and conditional live MLX."""

from __future__ import annotations

import ast
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from minibrain.cli_common import build_arg_parser
from minibrain.config import ModelConfig
from minibrain.model_mlx import MLX_AVAILABLE, MLXModernGPT

PKG_DIR = Path(__file__).resolve().parents[1] / "src" / "minibrain"


def test_mlx_modules_ast_valid_and_cli_contract() -> None:
    for fname in ("cli_common.py", "model_mlx.py", "train_mlx.py"):
        src = (PKG_DIR / fname).read_text(encoding="utf-8")
        ast.parse(src, filename=fname)

    model_mlx_src = (PKG_DIR / "model_mlx.py").read_text(encoding="utf-8")
    for expected in (
        "MLXSolarDeltaAttention",
        "MLXMoEFeedForward",
        "sda_recurrence_mlx",
        "forward_with_aux",
        "mx.argpartition(-mx.stop_gradient(probs)",
    ):
        assert expected in model_mlx_src, f"Missing {expected} in model_mlx.py"

    train_mlx_src = (PKG_DIR / "train_mlx.py").read_text(encoding="utf-8")
    for expected in ("VAL_BPB=", "STEPS_RUN=", "build_arg_parser", "cosine_lr_progress", "load_cached_dataset", "forward_with_aux"):
        assert expected in train_mlx_src, f"Missing {expected} in train_mlx.py"

    parser = build_arg_parser("mlx")
    opts = {opt for action in parser._actions for opt in action.option_strings}
    for req in (
        "--preset",
        "--norm",
        "--pos",
        "--mlp",
        "--attn",
        "--sda-groups",
        "--n-experts",
        "--moe-top-k",
        "--moe-aux-coef",
        "--n-kv-head",
        "--steps",
        "--seed",
        "--data-dir",
        "--time-budget",
        "--grad-accum",
        "--temp",
        "--top-k",
    ):
        assert req in opts

    if not MLX_AVAILABLE:
        proc = subprocess.run(
            [sys.executable, "-m", "minibrain.train_mlx", "--preset", "micro", "--steps", "1"],
            cwd=tempfile.gettempdir(),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 2
        assert "setup_mac.sh" in proc.stderr


def test_train_mlx_does_not_import_torch() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, minibrain.cli_common, minibrain.model_mlx, minibrain.train_mlx; "
            "assert 'torch' not in sys.modules, 'train_mlx unexpectedly imported torch!'",
        ],
        cwd=tempfile.gettempdir(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.skipif(not MLX_AVAILABLE, reason="Apple MLX runtime unavailable on Linux")
@pytest.mark.parametrize(
    ("attn", "mlp"),
    [("gqa", "swiglu"), ("sda", "swiglu"), ("hybrid", "moe")],
)
def test_mlx_live_forward_and_causal_mask(attn: str, mlp: str) -> None:
    import mlx.core as mx
    import mlx.nn as nn

    cfg = ModelConfig(
        vocab_size=300,
        block_size=16,
        n_layer=4,
        n_head=4,
        n_kv_head=2,
        n_embd=32,
        attn=attn,  # type: ignore[arg-type]
        mlp=mlp,  # type: ignore[arg-type]
    )
    model = MLXModernGPT(cfg)
    x1 = mx.array([[10, 20, 30, 40, 50, 60]], dtype=mx.int32)
    x2 = mx.array([[10, 20, 30, 40, 50, 99]], dtype=mx.int32)
    l1, aux1 = model.forward_with_aux(x1)
    l2, _ = model.forward_with_aux(x2)
    mx.eval(l1, l2)
    diff_prefix = float(mx.max(mx.abs(l1[:, :5, :] - l2[:, :5, :])).item())
    assert diff_prefix < 1e-5
    if mlp == "moe":
        mx.eval(aux1)
        assert float(aux1.item()) > 0.5

    def loss_fn(mdl: MLXModernGPT, x: mx.array, y: mx.array) -> mx.array:
        logits, aux = mdl.forward_with_aux(x)
        ce = nn.losses.cross_entropy(logits, y, reduction="mean")
        return ce + mdl.cfg.moe_aux_coef * aux if aux is not None else ce

    y1 = mx.array([[20, 30, 40, 50, 60, 70]], dtype=mx.int32)
    loss, grads = nn.value_and_grad(model, loss_fn)(model, x1, y1)
    mx.eval(loss, grads)
    assert float(loss.item()) > 0.0
