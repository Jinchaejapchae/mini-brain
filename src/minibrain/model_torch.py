"""Modern Decoder-Only Transformer in PyTorch (GQA, Upstage Solar Delta Attention, SwiGLU, Top-2 MoE)."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


def precompute_rope_freqs(
    block_size: int, head_dim: int, theta: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32) * 2.0 / head_dim))
    pos = torch.arange(block_size, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    t_len = x.size(2)
    half = x.size(-1) // 2
    c = cos[:t_len].view(1, 1, t_len, half).to(dtype=x.dtype, device=x.device)
    s = sin[:t_len].view(1, 1, t_len, half).to(dtype=x.dtype, device=x.device)
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)


def apply_rope_at(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, start: int) -> torch.Tensor:
    """`apply_rope` for tokens at absolute positions [start, start + T): the same arithmetic, shifted table slice (KV-cache decode)."""
    t_len = x.size(2)
    half = x.size(-1) // 2
    c = cos[start : start + t_len].view(1, 1, t_len, half).to(dtype=x.dtype, device=x.device)
    s = sin[start : start + t_len].view(1, 1, t_len, half).to(dtype=x.dtype, device=x.device)
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)


def _make_norm(cfg: ModelConfig) -> nn.Module:
    if cfg.norm == "rms":
        return RMSNorm(cfg.n_embd)
    return nn.LayerNorm(cfg.n_embd, bias=False)


def sda_recurrence_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: Optional[float] = None,
    use_qk_l2norm: bool = True,
    state: Optional[torch.Tensor] = None,
    return_state: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Batched Upstage Solar Delta Attention (arXiv:2612.08728, MIT reference).

    S_t = (I - beta_t k_t k_t^T)(Diag(exp(g_t)) S_{t-1}) + beta_t k_t v_t^T
    o_t = scale * S_t^T q_t

    `state` / `return_state` (decode only) continue a previous call: the loop body is the same, so splitting a sequence
    into chunks gives the same per-step arithmetic as one call. Defaults leave the training path untouched.
    """
    bsz, seq_len, n_head, head_dim = q.shape
    n_groups = g.shape[-1]
    assert head_dim % n_groups == 0
    gw = head_dim // n_groups
    sc = scale if scale is not None else head_dim**-0.5

    qf = q.float()
    kf = k.float()
    vf = v.float()
    gf = g.float()
    bf = beta.float()

    if use_qk_l2norm:
        qf = F.normalize(qf, p=2, dim=-1, eps=1e-6)
        kf = F.normalize(kf, p=2, dim=-1, eps=1e-6)

    if state is None:
        state = qf.new_zeros((bsz, n_head, head_dim, head_dim))
    outs: list[torch.Tensor] = []
    for t in range(seq_len):
        alpha = gf[:, t].exp().repeat_interleave(gw, dim=-1)
        state = state * alpha.unsqueeze(-1)
        kt = kf[:, t]
        vt = vf[:, t]
        bt = bf[:, t].unsqueeze(-1)
        erase = torch.einsum("bhk,bhkv->bhv", bt * kt, state)
        state = (
            state
            - torch.einsum("bhk,bhv->bhkv", kt, erase)
            + torch.einsum("bhk,bhv->bhkv", kt, bt * vt)
        )
        outs.append(sc * torch.einsum("bhk,bhkv->bhv", qf[:, t], state))
    out = torch.stack(outs, dim=1).to(dtype=q.dtype)
    return (out, state) if return_state else out


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head
        self.head_dim = cfg.head_dim
        self.n_rep = cfg.n_rep
        self.use_rope = cfg.pos == "rope"
        self.dropout = cfg.dropout

        self.q_proj = nn.Linear(cfg.n_embd, cfg.n_head * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.n_embd, cfg.n_kv_head * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.n_embd, cfg.n_kv_head * cfg.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_head, self.head_dim).transpose(1, 2)

        if self.use_rope and rope_cos is not None and rope_sin is not None:
            q = apply_rope(q, rope_cos, rope_sin)
            k = apply_rope(k, rope_cos, rope_sin)

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        drop_p = self.dropout if self.training else 0.0
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p, is_causal=(seq_len > 1))
        y = y.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        return self.o_proj(y)


    def forward_cached(
        self,
        x: torch.Tensor,
        rope_cos: Optional[torch.Tensor],
        rope_sin: Optional[torch.Tensor],
        layer_cache: dict,
        start: int,
    ) -> torch.Tensor:
        """Incremental attention: `x` holds tokens at absolute positions [start, start+T); their K/V are appended to
        `layer_cache` (preallocated to block_size) and attended together with everything cached before."""
        bsz, seq_len, dim = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_head, self.head_dim).transpose(1, 2)
        if self.use_rope and rope_cos is not None and rope_sin is not None:
            q = apply_rope_at(q, rope_cos, rope_sin, start)
            k = apply_rope_at(k, rope_cos, rope_sin, start)
        kb = layer_cache.get("k")
        if kb is None:
            cap = layer_cache["capacity"]
            kb = layer_cache["k"] = k.new_zeros((bsz, self.n_kv_head, cap, self.head_dim))
            layer_cache["v"] = v.new_zeros((bsz, self.n_kv_head, cap, self.head_dim))
        vb = layer_cache["v"]
        kb[:, :, start : start + seq_len] = k
        vb[:, :, start : start + seq_len] = v
        k_all = kb[:, :, : start + seq_len]
        v_all = vb[:, :, : start + seq_len]
        if self.n_rep > 1:
            k_all = k_all.repeat_interleave(self.n_rep, dim=1)
            v_all = v_all.repeat_interleave(self.n_rep, dim=1)
        if seq_len > 1 and start > 0:
            # chunk appended to a non-empty cache: query i (absolute position start+i) sees keys 0..start+i. is_causal would
            # align the mask to the top-left corner and be wrong here, so pass the offset mask explicitly.
            rows = torch.arange(seq_len, device=x.device).unsqueeze(1) + start
            cols = torch.arange(start + seq_len, device=x.device).unsqueeze(0)
            y = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=(cols <= rows), dropout_p=0.0)
        else:
            # one new token (decode) attends to every cached key; a chunk into an empty cache (prefill) is plain causal
            y = F.scaled_dot_product_attention(q, k_all, v_all, dropout_p=0.0, is_causal=(seq_len > 1))
        y = y.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        return self.o_proj(y)


class SolarDeltaAttention(nn.Module):
    """Upstage Solar Delta Attention layer with channel-grouped decay gates."""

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
        self.A_log = nn.Parameter(torch.zeros(cfg.n_head))
        self.dt_bias = nn.Parameter(torch.full((cfg.n_head, cfg.sda_groups), -1.0))
        self.o_norm = RMSNorm(cfg.head_dim)
        self.o_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_head, self.head_dim)
        k = self.k_proj(x).view(bsz, seq_len, self.n_head, self.head_dim)
        v = self.v_proj(x).view(bsz, seq_len, self.n_head, self.head_dim)
        g_raw = self.g_proj(x).view(bsz, seq_len, self.n_head, self.n_groups)

        g = -torch.exp(self.A_log.view(1, 1, self.n_head, 1)) * F.softplus(
            g_raw + self.dt_bias.view(1, 1, self.n_head, self.n_groups)
        )
        beta = torch.sigmoid(self.b_proj(x))
        out = sda_recurrence_torch(q, k, v, g, beta, use_qk_l2norm=True)
        out = self.o_norm(out).reshape(bsz, seq_len, dim)
        return self.drop(self.o_proj(out))


    def forward_cached(
        self,
        x: torch.Tensor,
        rope_cos: Optional[torch.Tensor],
        rope_sin: Optional[torch.Tensor],
        layer_cache: dict,
        start: int,
    ) -> torch.Tensor:
        """Incremental SDA: the recurrent state S (bsz, heads, d, d) is carried in `layer_cache['state']`."""
        bsz, seq_len, dim = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_head, self.head_dim)
        k = self.k_proj(x).view(bsz, seq_len, self.n_head, self.head_dim)
        v = self.v_proj(x).view(bsz, seq_len, self.n_head, self.head_dim)
        g_raw = self.g_proj(x).view(bsz, seq_len, self.n_head, self.n_groups)
        g = -torch.exp(self.A_log.view(1, 1, self.n_head, 1)) * F.softplus(
            g_raw + self.dt_bias.view(1, 1, self.n_head, self.n_groups)
        )
        beta = torch.sigmoid(self.b_proj(x))
        out, layer_cache["state"] = sda_recurrence_torch(
            q, k, v, g, beta, use_qk_l2norm=True, state=layer_cache.get("state"), return_state=True
        )
        out = self.o_norm(out).reshape(bsz, seq_len, dim)
        return self.drop(self.o_proj(out))


class SwiGLUExpert(nn.Module):
    def __init__(self, n_embd: int, hidden: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(n_embd, hidden, bias=False)
        self.w_up = nn.Linear(n_embd, hidden, bias=False)
        self.w_down = nn.Linear(hidden, n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class FeedForward(nn.Module):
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
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.kind == "swiglu":
            out = self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))
        else:
            out = self.fc2(F.relu(self.fc1(x)))
        return self.drop(out), None


class MoEFeedForward(nn.Module):
    """Top-K Mixture of Experts with Switch load-balancing auxiliary loss."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_experts = cfg.n_experts
        self.top_k = cfg.moe_top_k
        self.router = nn.Linear(cfg.n_embd, cfg.n_experts, bias=False)
        self.experts = nn.ModuleList(
            [SwiGLUExpert(cfg.n_embd, cfg.moe_hidden) for _ in range(cfg.n_experts)]
        )
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, dim = x.shape
        x_flat = x.reshape(bsz * seq_len, dim)
        probs = F.softmax(self.router(x_flat), dim=-1)
        top_vals, top_idx = torch.topk(probs, k=self.top_k, dim=-1)
        top_weights = top_vals / (top_vals.sum(dim=-1, keepdim=True) + 1e-9)

        weights_sparse = torch.zeros_like(probs)
        weights_sparse.scatter_(1, top_idx, top_weights)

        mask_oh = F.one_hot(top_idx, num_classes=self.n_experts).sum(dim=1).float()
        f = mask_oh.mean(dim=0) / float(self.top_k)
        p_mean = probs.mean(dim=0)
        aux_loss = float(self.n_experts) * (f.detach() * p_mean).sum()

        exp_outs = torch.stack([exp(x_flat) for exp in self.experts], dim=1)
        out = (exp_outs * weights_sparse.unsqueeze(-1)).sum(dim=1).reshape(bsz, seq_len, dim)
        return self.drop(out), aux_loss


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.norm1 = _make_norm(cfg)
        self.attn_kind = cfg.layer_attn_kind(layer_idx)
        self.attn: nn.Module = (
            SolarDeltaAttention(cfg) if self.attn_kind == "sda" else CausalSelfAttention(cfg)
        )
        self.norm2 = _make_norm(cfg)
        self.mlp: nn.Module = MoEFeedForward(cfg) if cfg.mlp == "moe" else FeedForward(cfg)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = x + self.attn(self.norm1(x), rope_cos, rope_sin)
        mlp_out, aux_loss = self.mlp(self.norm2(x))
        return x + mlp_out, aux_loss


    def forward_cached(
        self,
        x: torch.Tensor,
        rope_cos: Optional[torch.Tensor],
        rope_sin: Optional[torch.Tensor],
        layer_cache: dict,
        start: int,
    ) -> torch.Tensor:
        x = x + self.attn.forward_cached(self.norm1(x), rope_cos, rope_sin, layer_cache, start)  # type: ignore[operator]
        mlp_out, _ = self.mlp(self.norm2(x))
        return x + mlp_out


class DecodeCache:
    """Per-layer decode state for `ModernGPT.forward_cached`: K/V buffers (gqa layers) or the recurrent state (sda layers).

    `length` is the number of tokens already consumed. It never exceeds `cfg.block_size`: beyond that the old sliding-window
    recompute is used instead (positions and deeper-layer context shift when the window slides, so a cache cannot match it).
    """

    def __init__(self, cfg: ModelConfig) -> None:
        self.length = 0
        self.layers: list[dict] = [{"capacity": cfg.block_size} for _ in range(cfg.n_layer)]


class ModernGPT(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd) if cfg.pos == "learned" else None
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(cfg, li) for li in range(cfg.n_layer)]
        )
        self.norm_f = _make_norm(cfg)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.last_aux_loss: Optional[torch.Tensor] = None

        if cfg.pos == "rope":
            cos, sin = precompute_rope_freqs(cfg.block_size, cfg.head_dim, cfg.rope_theta)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        else:
            self.register_buffer("rope_cos", None, persistent=False)
            self.register_buffer("rope_sin", None, persistent=False)

        self._init_weights()
        if cfg.tie_weights:
            self.lm_head.weight = self.wte.weight

    def _init_weights(self) -> None:
        res_std = 0.02 / math.sqrt(2 * max(1, self.cfg.n_layer))
        for name, mod in self.named_modules():
            if isinstance(mod, nn.Linear):
                std = res_std if name.endswith(("o_proj", "w_down", "fc2")) else 0.02
                nn.init.normal_(mod.weight, mean=0.0, std=std)
            elif isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)

    def count_parameters(self) -> int:
        seen: set[int] = set()
        total = 0
        for p in self.parameters():
            if p.requires_grad and p.data_ptr() not in seen:
                seen.add(p.data_ptr())
                total += p.numel()
        return total

    def forward(
        self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        _, seq_len = idx.shape
        if seq_len > self.cfg.block_size:
            raise ValueError(f"Sequence length {seq_len} exceeds block_size {self.cfg.block_size}")

        x = self.wte(idx)
        if self.wpe is not None:
            pos = torch.arange(0, seq_len, device=idx.device, dtype=torch.long)
            x = x + self.wpe(pos)[None, :, :]
        x = self.drop(x)

        aux_losses: list[torch.Tensor] = []
        for block in self.blocks:
            x, aux = block(x, self.rope_cos, self.rope_sin)
            if aux is not None:
                aux_losses.append(aux)
        x = self.norm_f(x)
        logits = self.lm_head(x)

        self.last_aux_loss = (
            torch.stack(aux_losses).mean() if aux_losses else None
        )

        loss: Optional[torch.Tensor] = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-100,
            )
            if self.training and self.last_aux_loss is not None:
                loss = loss + self.cfg.moe_aux_coef * self.last_aux_loss
        return logits, loss

    @torch.no_grad()
    def forward_cached(self, idx: torch.Tensor, cache: DecodeCache) -> torch.Tensor:
        """Logits (bsz, 1, vocab) of the LAST of the new tokens `idx`, continuing the sequence already held in `cache`.

        Feed the whole prompt first (cache empty = prefill), then one token at a time. Inference only (no grad; raises in train mode); the training forward is not touched. Same math as `forward(full_sequence)[:, -1:]` up to GEMM-shape
        rounding (~1e-6).
        """
        if self.training:
            raise RuntimeError("forward_cached is inference only: call model.eval() first (dropout would be applied)")
        _, seq_len = idx.shape
        start = cache.length
        if start + seq_len > self.cfg.block_size:
            raise ValueError(f"Sequence length {start + seq_len} exceeds block_size {self.cfg.block_size}")
        x = self.wte(idx)
        if self.wpe is not None:
            pos = torch.arange(start, start + seq_len, device=idx.device, dtype=torch.long)
            x = x + self.wpe(pos)[None, :, :]
        x = self.drop(x)
        for block, layer_cache in zip(self.blocks, cache.layers):
            x = block.forward_cached(x, self.rope_cos, self.rope_sin, layer_cache, start)
        cache.length = start + seq_len
        return self.lm_head(self.norm_f(x[:, -1:, :]))

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: Optional[int] = 40,
        eos_id: Optional[int] = None,
        use_cache: bool = False,
    ) -> torch.Tensor:
        """Sample `max_new_tokens` tokens. `use_cache=True` decodes incrementally (KV cache / SDA state) while the context
        still fits in block_size and falls back to the full recompute of the last block_size tokens, exactly as before, once
        the window starts to slide. Default False keeps the original numbers bit for bit."""
        was_training = self.training
        self.eval()
        cache: Optional[DecodeCache] = None
        for _ in range(max_new_tokens):
            if use_cache and idx.size(1) <= self.cfg.block_size:
                if cache is None:
                    cache = DecodeCache(self.cfg)
                    logits = self.forward_cached(idx, cache)  # prefill with the whole prompt
                else:
                    logits = self.forward_cached(idx[:, -1:], cache)
            else:
                idx_cond = idx[:, -self.cfg.block_size :]
                logits, _ = self(idx_cond)
            next_logits = logits[:, -1, :] / max(temperature, 1e-4)
            if top_k is not None and top_k > 0:
                k = min(top_k, next_logits.size(-1))
                vals, _ = torch.topk(next_logits, k)
                next_logits = next_logits.masked_fill(next_logits < vals[:, [-1]], float("-inf"))
            probs = F.softmax(next_logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
            if eos_id is not None and idx.size(0) == 1 and int(next_tok.item()) == eos_id:
                break
            idx = torch.cat([idx, next_tok], dim=1)
        if was_training:
            self.train()
        return idx
