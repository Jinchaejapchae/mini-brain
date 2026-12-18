"""Unit tests for PyTorch ModernGPT, GQA/RoPE/SwiGLU, causal mask, and MuonAdamW."""

from __future__ import annotations

import pytest
import torch

from minibrain.config import ModelConfig
from minibrain.model_torch import ModernGPT
from minibrain.optim_torch import build_optimizer


@pytest.mark.parametrize(
    ("norm", "pos", "mlp", "n_kv_head"),
    [
        ("rms", "rope", "swiglu", 2),
        ("layer", "learned", "relu", 4),
        ("rms", "learned", "swiglu", 1),
    ],
)
def test_forward_backward_all_ablation_combos(norm: str, pos: str, mlp: str, n_kv_head: int) -> None:
    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=300,
        block_size=16,
        n_layer=2,
        n_head=4,
        n_kv_head=n_kv_head,
        n_embd=32,
        norm=norm,  # type: ignore[arg-type]
        pos=pos,  # type: ignore[arg-type]
        mlp=mlp,  # type: ignore[arg-type]
    )
    model = ModernGPT(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 12))
    y = torch.randint(0, cfg.vocab_size, (2, 12))
    logits, loss = model(x, y)
    assert logits.shape == (2, 12, cfg.vocab_size)
    assert loss is not None and torch.isfinite(loss)

    loss.backward()
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"Missing grad on {name}"
            assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name}"


def test_causal_mask_zero_future_leakage() -> None:
    torch.manual_seed(42)
    cfg = ModelConfig(
        vocab_size=300,
        block_size=16,
        n_layer=2,
        n_head=4,
        n_kv_head=2,
        n_embd=32,
        norm="rms",
        pos="rope",
        mlp="swiglu",
    )
    model = ModernGPT(cfg)
    model.eval()

    x1 = torch.tensor([[10, 20, 30, 40, 50, 60, 70, 80]])
    x2 = x1.clone()
    x2[0, 5] = 99

    with torch.no_grad():
        l1, _ = model(x1)
        l2, _ = model(x2)

    assert torch.allclose(l1[:, :5, :], l2[:, :5, :], atol=1e-6)
    assert float((l1[:, 5, :] - l2[:, 5, :]).abs().max().item()) > 1e-3


@pytest.mark.parametrize("optim_name", ["adamw", "muon", "adafactor"])
def test_adamw_and_muon_reduce_loss(optim_name: str) -> None:
    torch.manual_seed(7)
    cfg = ModelConfig(
        vocab_size=300,
        block_size=16,
        n_layer=2,
        n_head=4,
        n_kv_head=2,
        n_embd=32,
    )
    model = ModernGPT(cfg)
    opt = build_optimizer(model, optim_name=optim_name, lr=5e-3)
    x = torch.randint(0, 300, (4, 16))
    y = torch.roll(x, shifts=-1, dims=1)

    model.eval()
    with torch.no_grad():
        _, init_loss = model(x, y)
        assert init_loss is not None
        init_val = float(init_loss.item())

    model.train()
    for _ in range(12):
        _, loss = model(x, y)
        assert loss is not None
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        _, final_loss = model(x, y)
        assert final_loss is not None
        assert float(final_loss.item()) < init_val * 0.7


def test_adafactor_state_is_much_smaller_than_adamw() -> None:
    """--optim adafactor (opt-in, 2026-12-19): no momentum and a factored 2nd moment, so far less optimizer state."""
    from minibrain.optim_torch import optimizer_state_floats

    def state_floats(optim_name: str) -> int:
        torch.manual_seed(0)
        model = ModernGPT(ModelConfig(vocab_size=300, block_size=16, n_layer=2, n_head=4, n_kv_head=2, n_embd=64))
        opt = build_optimizer(model, optim_name=optim_name, lr=1e-3)
        x = torch.randint(0, 300, (2, 16))
        _, loss = model(x, torch.roll(x, -1, 1))
        loss.backward()
        opt.step()
        return sum(t.numel() for st in opt.state.values() for t in st.values() if torch.is_tensor(t) and t.ndim > 0)

    n_params = sum(p.numel() for p in ModernGPT(ModelConfig(vocab_size=300, block_size=16, n_layer=2, n_head=4, n_kv_head=2, n_embd=64)).parameters())
    assert state_floats("adamw") >= 2 * n_params * 0.99
    assert state_floats("adafactor") < 0.1 * n_params
    assert optimizer_state_floats("adafactor") < optimizer_state_floats("muon") < optimizer_state_floats("adamw")
