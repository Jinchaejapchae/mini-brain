"""Shared model configuration and presets across PyTorch and Apple MLX backends."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

NormKind = Literal["rms", "layer"]
PosKind = Literal["rope", "learned"]
MlpKind = Literal["swiglu", "relu"]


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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelConfig:
        return cls(**data)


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
        dropout=dropout,
        **kw,
    )
