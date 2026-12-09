"""Shared model configuration and presets across PyTorch and Apple MLX backends."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any, Literal

NormKind = Literal["rms", "layer"]
PosKind = Literal["rope", "learned"]
MlpKind = Literal["swiglu", "relu", "moe"]
AttnKind = Literal["gqa", "sda", "hybrid"]


@dataclass
class ModelConfig:
    vocab_size: int = 512
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_kv_head: int = 2
    n_embd: int = 192
    norm: NormKind = "rms"
    pos: PosKind = "rope"
    mlp: MlpKind = "swiglu"
    attn: AttnKind = "gqa"
    sda_groups: int = 4
    n_experts: int = 4
    moe_top_k: int = 2
    moe_aux_coef: float = 0.01
    dropout: float = 0.0
    tie_weights: bool = True
    rope_theta: float = 10000.0

    def __post_init__(self) -> None:
        if self.vocab_size < 257:
            raise ValueError(f"vocab_size must be >= 257 (256 bytes + BOS), got {self.vocab_size}")
        if self.n_embd % self.n_head != 0:
            raise ValueError(f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})")
        if self.n_head % self.n_kv_head != 0:
            raise ValueError(f"n_head ({self.n_head}) must be divisible by n_kv_head ({self.n_kv_head})")
        head_dim = self.n_embd // self.n_head
        if self.pos == "rope" and head_dim % 2 != 0:
            raise ValueError(f"RoPE requires even head_dim, got {head_dim}")
        if self.attn in ("sda", "hybrid"):
            if self.sda_groups < 1 or head_dim % self.sda_groups != 0:
                raise ValueError(
                    f"SDA requires head_dim ({head_dim}) divisible by sda_groups ({self.sda_groups})"
                )
        if self.mlp == "moe":
            if self.n_experts < 2:
                raise ValueError(f"MoE requires n_experts >= 2, got {self.n_experts}")
            if not (1 <= self.moe_top_k <= self.n_experts):
                raise ValueError(f"moe_top_k ({self.moe_top_k}) must be in [1, {self.n_experts}]")

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    @property
    def n_rep(self) -> int:
        return self.n_head // self.n_kv_head

    @property
    def swiglu_hidden(self) -> int:
        raw = int(8 * self.n_embd / 3)
        return ((raw + 31) // 32) * 32

    @property
    def moe_hidden(self) -> int:
        raw = int(4 * self.n_embd / 3)
        return max(32, ((raw + 31) // 32) * 32)

    def layer_attn_kind(self, layer_idx: int) -> Literal["gqa", "sda"]:
        if self.attn == "gqa":
            return "gqa"
        if self.attn == "sda":
            return "sda"
        if layer_idx == self.n_layer - 1 or (layer_idx + 1) % 4 == 0:
            return "gqa"
        return "sda"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelConfig:
        valid = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)


PRESETS: dict[str, dict[str, Any]] = {
    "micro": {
        "block_size": 96,
        "n_layer": 2,
        "n_head": 4,
        "n_kv_head": 2,
        "n_embd": 96,
    },
    "nano": {
        "block_size": 128,
        "n_layer": 4,
        "n_head": 4,
        "n_kv_head": 2,
        "n_embd": 192,
    },
    "small": {
        "block_size": 256,
        "n_layer": 8,
        "n_head": 8,
        "n_kv_head": 2,
        "n_embd": 512,
    },
    "base": {
        "block_size": 512,
        "n_layer": 12,
        "n_head": 12,
        "n_kv_head": 4,
        "n_embd": 768,
    },
}


def build_config(
    preset: str = "micro",
    vocab_size: int = 512,
    norm: NormKind = "rms",
    pos: PosKind = "rope",
    mlp: MlpKind = "swiglu",
    attn: AttnKind = "gqa",
    sda_groups: int = 4,
    n_experts: int = 4,
    moe_top_k: int = 2,
    moe_aux_coef: float = 0.01,
    n_kv_head: int | None = None,
    dropout: float = 0.0,
) -> ModelConfig:
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset {preset!r}; choose from {sorted(PRESETS)}")
    kw = dict(PRESETS[preset])
    if n_kv_head is not None:
        kw["n_kv_head"] = int(n_kv_head)
    return ModelConfig(
        vocab_size=vocab_size,
        norm=norm,
        pos=pos,
        mlp=mlp,
        attn=attn,
        sda_groups=sda_groups,
        n_experts=n_experts,
        moe_top_k=moe_top_k,
        moe_aux_coef=moe_aux_coef,
        dropout=dropout,
        **kw,
    )
