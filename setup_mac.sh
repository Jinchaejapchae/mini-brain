#!/usr/bin/env bash
# CWD-independent environment setup for MacBook (PyTorch MPS + Apple MLX) or Linux/Colab
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$SCRIPT_DIR/.venv"

if command -v uv >/dev/null 2>&1; then
  uv venv "$VENV_DIR" --python python3 --seed
  UV_PY="$VENV_DIR/bin/python"
  uv pip install --python "$UV_PY" torch numpy pytest
  if [ "$(uname -s)" = "Darwin" ] && [ "$(uname -m)" = "arm64" ]; then
    uv pip install --python "$UV_PY" mlx
  fi
  uv pip install --python "$UV_PY" -e "$SCRIPT_DIR" --no-deps
else
  python3 -m venv "$VENV_DIR"
  "$VENV_DIR/bin/python" -m pip install --upgrade pip
  "$VENV_DIR/bin/python" -m pip install torch numpy pytest
  if [ "$(uname -s)" = "Darwin" ] && [ "$(uname -m)" = "arm64" ]; then
    "$VENV_DIR/bin/python" -m pip install mlx
  fi
  "$VENV_DIR/bin/python" -m pip install -e "$SCRIPT_DIR" --no-deps
fi

"$VENV_DIR/bin/python" - <<'PY'
import torch
mps_ok = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
print("PyTorch:", torch.__version__, "| MPS:", mps_ok, "| CUDA:", torch.cuda.is_available())
try:
    import mlx.core as mx
    print("Apple MLX:", mx.default_device())
except ImportError:
    print("Apple MLX: not installed (expected on non-Apple-Silicon)")
PY
