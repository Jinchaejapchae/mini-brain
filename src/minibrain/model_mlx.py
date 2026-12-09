"""Native Apple Silicon MLX mirror of ModernGPT sharing ModelConfig and ByteBPETokenizer."""

from __future__ import annotations

import math
from typing import Any

from .config import ModelConfig

try:
    import mlx.core as mx
    import mlx.nn as nn
    MLX_AVAILABLE = True
except ImportError:
    mx = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    MLX_AVAILABLE = False


def require_mlx() -> None:
    if not MLX_AVAILABLE:
        raise RuntimeError(
            "Apple MLX (mlx) is not installed in this environment. Run on Apple Silicon Mac after setup_mac.sh."
        )


if MLX_AVAILABLE:

    def _make_norm(cfg: ModelConfig) -> nn.Module:
        if cfg.norm == "rms":
            return nn.RMSNorm(cfg.n_embd)
        return nn.LayerNorm(cfg.n_embd, bias=False)

    class MLXCausalSelfAttention(nn.Module):
        def __init__(self, cfg: ModelConfig) -> None:
            super().__init__()
            self.n_head = cfg.n_head
            self.n_kv_head = cfg.n_kv_head
            self.head_dim = cfg.head_dim
            self.n_rep = cfg.n_rep
            self.scale = 1.0 / math.sqrt(cfg.head_dim)

            self.q_proj = nn.Linear(cfg.n_embd, cfg.n_head * cfg.head_dim, bias=False)
            self.k_proj = nn.Linear(cfg.n_embd, cfg.n_kv_head * cfg.head_dim, bias=False)
            self.v_proj = nn.Linear(cfg.n_embd, cfg.n_kv_head * cfg.head_dim, bias=False)
            self.o_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
            self.rope = nn.RoPE(cfg.head_dim, traditional=False, base=cfg.rope_theta) if cfg.pos == "rope" else None

        def __call__(self, x: Any) -> Any:
            bsz, seq_len, dim = x.shape
            q = self.q_proj(x).reshape(bsz, seq_len, self.n_head, self.head_dim).transpose(0, 2, 1, 3)
            k = self.k_proj(x).reshape(bsz, seq_len, self.n_kv_head, self.head_dim).transpose(0, 2, 1, 3)
            v = self.v_proj(x).reshape(bsz, seq_len, self.n_kv_head, self.head_dim).transpose(0, 2, 1, 3)

            if self.rope is not None:
                q = self.rope(q)
                k = self.rope(k)

            if self.n_rep > 1:
                k = mx.repeat(k, self.n_rep, axis=1)
                v = mx.repeat(v, self.n_rep, axis=1)

            y = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask="causal")
            y = y.transpose(0, 2, 1, 3).reshape(bsz, seq_len, dim)
            return self.o_proj(y)

    class MLXFeedForward(nn.Module):
        def __init__(self, cfg: ModelConfig) -> None:
            super().__init__()
            self.kind = cfg.mlp
            if cfg.mlp == "swiglu":
                hidden = cfg.swiglu_hidden
                self.w_gate = nn.Linear(cfg.n_embd, hidden, bias=False)
                self.w_up = nn.Linear(cfg.n_embd, hidden, bias=False)
                self.w_down = nn.Linear(hidden, cfg.n_embd, bias=False)
            else:
                hidden = 4 * cfg.n_embd
                self.fc1 = nn.Linear(cfg.n_embd, hidden, bias=False)
                self.fc2 = nn.Linear(hidden, cfg.n_embd, bias=False)

        def __call__(self, x: Any) -> Any:
            if self.kind == "swiglu":
                return self.w_down(nn.silu(self.w_gate(x)) * self.w_up(x))
            return self.fc2(nn.relu(self.fc1(x)))

    class MLXTransformerBlock(nn.Module):
        def __init__(self, cfg: ModelConfig) -> None:
            super().__init__()
            self.norm1 = _make_norm(cfg)
            self.attn = MLXCausalSelfAttention(cfg)
            self.norm2 = _make_norm(cfg)
            self.mlp = MLXFeedForward(cfg)

        def __call__(self, x: Any) -> Any:
            x = x + self.attn(self.norm1(x))
            x = x + self.mlp(self.norm2(x))
            return x

    class MLXModernGPT(nn.Module):
        def __init__(self, cfg: ModelConfig) -> None:
            super().__init__()
            self.cfg = cfg
            self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
            self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd) if cfg.pos == "learned" else None
            self.blocks = [MLXTransformerBlock(cfg) for _ in range(cfg.n_layer)]
            self.norm_f = _make_norm(cfg)
            self.lm_head = None if cfg.tie_weights else nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        def __call__(self, idx: Any) -> Any:
            _, seq_len = idx.shape
            x = self.wte(idx)
            if self.wpe is not None:
                pos = mx.arange(seq_len)
                x = x + self.wpe(pos)[None, :, :]
            for block in self.blocks:
                x = block(x)
            x = self.norm_f(x)
            if self.lm_head is None:
                return x @ self.wte.weight.T
            return self.lm_head(x)

else:

    class MLXModernGPT:  # type: ignore[no-redef]
        def __init__(self, cfg: ModelConfig) -> None:
            require_mlx()
