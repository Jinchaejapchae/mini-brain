"""Native Apple Silicon MLX mirror of ModernGPT (GQA, Solar Delta Attention, SwiGLU, Top-K MoE)."""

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

    def _l2_normalize_last(x: Any) -> Any:
        return x * mx.rsqrt(mx.sum(x * x, axis=-1, keepdims=True) + 1e-12)

    def sda_recurrence_mlx(
        q: Any,
        k: Any,
        v: Any,
        g: Any,
        beta: Any,
        scale: float | None = None,
        use_qk_l2norm: bool = True,
    ) -> Any:
        bsz, seq_len, n_head, head_dim = q.shape
        n_groups = g.shape[-1]
        gw = head_dim // n_groups
        sc = scale if scale is not None else head_dim**-0.5

        qf = q.astype(mx.float32)
        kf = k.astype(mx.float32)
        vf = v.astype(mx.float32)
        gf = g.astype(mx.float32)
        bf = beta.astype(mx.float32)

        if use_qk_l2norm:
            qf = _l2_normalize_last(qf)
            kf = _l2_normalize_last(kf)

        state = mx.zeros((bsz, n_head, head_dim, head_dim), dtype=mx.float32)
        outs: list[Any] = []
        for t in range(seq_len):
            alpha = mx.repeat(mx.exp(gf[:, t, :, :]), gw, axis=-1)
            state = state * alpha[:, :, :, None]
            kt = kf[:, t, :, :]
            vt = vf[:, t, :, :]
            bt = bf[:, t, :, None]
            erase = mx.sum((bt * kt)[:, :, :, None] * state, axis=2)
            state = (
                state
                - kt[:, :, :, None] * erase[:, :, None, :]
                + kt[:, :, :, None] * (bt * vt)[:, :, None, :]
            )
            outs.append(sc * mx.sum(qf[:, t, :, :, None] * state, axis=2))
        return mx.stack(outs, axis=1).astype(q.dtype)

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

    class MLXSolarDeltaAttention(nn.Module):
        def __init__(self, cfg: ModelConfig) -> None:
            super().__init__()
            self.n_head = cfg.n_head
            self.head_dim = cfg.head_dim
            self.n_groups = cfg.sda_groups

            self.q_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
            self.k_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
            self.v_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
            self.g_proj = nn.Linear(cfg.n_embd, cfg.n_head * cfg.sda_groups, bias=False)
            self.b_proj = nn.Linear(cfg.n_embd, cfg.n_head, bias=False)
            self.A_log = mx.zeros((cfg.n_head,))
            self.dt_bias = mx.full((cfg.n_head, cfg.sda_groups), -1.0)
            self.o_norm = nn.RMSNorm(cfg.head_dim)
            self.o_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)

        def __call__(self, x: Any) -> Any:
            bsz, seq_len, dim = x.shape
            q = self.q_proj(x).reshape(bsz, seq_len, self.n_head, self.head_dim)
            k = self.k_proj(x).reshape(bsz, seq_len, self.n_head, self.head_dim)
            v = self.v_proj(x).reshape(bsz, seq_len, self.n_head, self.head_dim)
            g_raw = self.g_proj(x).reshape(bsz, seq_len, self.n_head, self.n_groups)

            g = -mx.exp(self.A_log.reshape(1, 1, self.n_head, 1)) * nn.softplus(
                g_raw + self.dt_bias.reshape(1, 1, self.n_head, self.n_groups)
            )
            beta = mx.sigmoid(self.b_proj(x))
            out = sda_recurrence_mlx(q, k, v, g, beta, use_qk_l2norm=True)
            out = self.o_norm(out).reshape(bsz, seq_len, dim)
            return self.o_proj(out)

    class MLXSwiGLUExpert(nn.Module):
        def __init__(self, n_embd: int, hidden: int) -> None:
            super().__init__()
            self.w_gate = nn.Linear(n_embd, hidden, bias=False)
            self.w_up = nn.Linear(n_embd, hidden, bias=False)
            self.w_down = nn.Linear(hidden, n_embd, bias=False)

        def __call__(self, x: Any) -> Any:
            return self.w_down(nn.silu(self.w_gate(x)) * self.w_up(x))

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

        def __call__(self, x: Any) -> tuple[Any, Any | None]:
            if self.kind == "swiglu":
                return self.w_down(nn.silu(self.w_gate(x)) * self.w_up(x)), None
            return self.fc2(nn.relu(self.fc1(x))), None

    class MLXMoEFeedForward(nn.Module):
        def __init__(self, cfg: ModelConfig) -> None:
            super().__init__()
            self.n_experts = cfg.n_experts
            self.top_k = cfg.moe_top_k
            self.router = nn.Linear(cfg.n_embd, cfg.n_experts, bias=False)
            self.experts = [MLXSwiGLUExpert(cfg.n_embd, cfg.moe_hidden) for _ in range(cfg.n_experts)]

        def __call__(self, x: Any) -> tuple[Any, Any]:
            bsz, seq_len, dim = x.shape
            x_flat = x.reshape(bsz * seq_len, dim)
            probs = mx.softmax(self.router(x_flat), axis=-1)
            top_idx = mx.stop_gradient(
                mx.argpartition(-mx.stop_gradient(probs), self.top_k - 1, axis=-1)[:, : self.top_k]
            )
            eye = mx.eye(self.n_experts, dtype=probs.dtype)
            mask = mx.stop_gradient(mx.sum(eye[top_idx], axis=1))
            masked = probs * mask
            weights = masked / (mx.sum(masked, axis=-1, keepdims=True) + 1e-9)

            f = mx.mean(mask, axis=0) / float(self.top_k)
            p_mean = mx.mean(probs, axis=0)
            aux_loss = float(self.n_experts) * mx.sum(f * p_mean)

            exp_outs = mx.stack([exp(x_flat) for exp in self.experts], axis=1)
            out = mx.sum(exp_outs * weights[:, :, None], axis=1).reshape(bsz, seq_len, dim)
            return out, aux_loss

    class MLXTransformerBlock(nn.Module):
        def __init__(self, cfg: ModelConfig, layer_idx: int) -> None:
            super().__init__()
            self.norm1 = _make_norm(cfg)
            self.attn_kind = cfg.layer_attn_kind(layer_idx)
            self.attn: nn.Module = (
                MLXSolarDeltaAttention(cfg) if self.attn_kind == "sda" else MLXCausalSelfAttention(cfg)
            )
            self.norm2 = _make_norm(cfg)
            self.mlp: nn.Module = MLXMoEFeedForward(cfg) if cfg.mlp == "moe" else MLXFeedForward(cfg)

        def __call__(self, x: Any) -> tuple[Any, Any | None]:
            x = x + self.attn(self.norm1(x))
            mlp_out, aux_loss = self.mlp(self.norm2(x))
            return x + mlp_out, aux_loss

    class MLXModernGPT(nn.Module):
        def __init__(self, cfg: ModelConfig) -> None:
            super().__init__()
            self.cfg = cfg
            self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
            self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd) if cfg.pos == "learned" else None
            self.blocks = [MLXTransformerBlock(cfg, li) for li in range(cfg.n_layer)]
            self.norm_f = _make_norm(cfg)
            self.lm_head = None if cfg.tie_weights else nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        def forward_with_aux(self, idx: Any) -> tuple[Any, Any | None]:
            _, seq_len = idx.shape
            x = self.wte(idx)
            if self.wpe is not None:
                pos = mx.arange(seq_len)
                x = x + self.wpe(pos)[None, :, :]
            aux_losses: list[Any] = []
            for block in self.blocks:
                x, aux = block(x)
                if aux is not None:
                    aux_losses.append(aux)
            x = self.norm_f(x)
            logits = (x @ self.wte.weight.T) if self.lm_head is None else self.lm_head(x)
            mean_aux = mx.mean(mx.stack(aux_losses, axis=0)) if aux_losses else None
            return logits, mean_aux

        def __call__(self, idx: Any) -> Any:
            logits, _ = self.forward_with_aux(idx)
            return logits

else:

    class MLXModernGPT:  # type: ignore[no-redef]
        def __init__(self, cfg: ModelConfig) -> None:
            require_mlx()
