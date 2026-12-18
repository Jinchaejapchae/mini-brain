"""PyTorch optimizers: AdamW and hybrid Muon+AdamW (Newton-Schulz matrix orthogonalization)."""

from __future__ import annotations

import inspect
from typing import Any, Iterable

import torch

from .cli_common import cosine_lr  # re-exported for backward compatibility


def zeropower_via_newtonschulz5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5-step Newton-Schulz orthogonalization of 2D matrix gradients."""
    assert g.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.float()
    transposed = False
    if x.size(0) > x.size(1):
        x = x.t()
        transposed = True
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        a_mat = x @ x.t()
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if transposed:
        x = x.t()
    return x.to(dtype=g.dtype)


class MuonAdamW(torch.optim.Optimizer):
    """Hybrid optimizer: Muon for 2D Transformer matrices + AdamW for embeddings, biases, and norms."""

    def __init__(
        self,
        muon_params: Iterable[torch.nn.Parameter],
        adam_decay_params: Iterable[torch.nn.Parameter],
        adam_nodecay_params: Iterable[torch.nn.Parameter],
        lr: float = 3e-3,
        muon_lr_mult: float = 4.0,
        momentum: float = 0.95,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        param_groups: list[dict[str, Any]] = [
            {
                "params": list(muon_params),
                "kind": "muon",
                "lr": lr * muon_lr_mult,
                "base_mult": muon_lr_mult,
                "momentum": momentum,
                "weight_decay": weight_decay,
            },
            {
                "params": list(adam_decay_params),
                "kind": "adamw",
                "lr": lr,
                "base_mult": 1.0,
                "betas": betas,
                "eps": eps,
                "weight_decay": weight_decay,
            },
            {
                "params": list(adam_nodecay_params),
                "kind": "adamw",
                "lr": lr,
                "base_mult": 1.0,
                "betas": betas,
                "eps": eps,
                "weight_decay": 0.0,
            },
        ]
        super().__init__(param_groups, {})

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            kind = group["kind"]
            lr = group["lr"]
            wd = group["weight_decay"]

            if kind == "muon":
                mom = group["momentum"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    st = self.state[p]
                    if "momentum_buffer" not in st:
                        st["momentum_buffer"] = torch.zeros_like(g)
                    buf = st["momentum_buffer"]
                    buf.mul_(mom).add_(g)
                    g_nesterov = g.add(buf, alpha=mom)
                    u = zeropower_via_newtonschulz5(g_nesterov, steps=5)
                    scale = max(1.0, u.size(0) / max(1, u.size(1))) ** 0.5
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(u, alpha=-lr * scale)
            else:
                b1, b2 = group["betas"]
                eps = group["eps"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    st = self.state[p]
                    if "step" not in st:
                        st["step"] = 0
                        st["exp_avg"] = torch.zeros_like(p)
                        st["exp_avg_sq"] = torch.zeros_like(p)
                    st["step"] += 1
                    t = st["step"]
                    exp_avg = st["exp_avg"]
                    exp_avg_sq = st["exp_avg_sq"]
                    exp_avg.mul_(b1).add_(g, alpha=1.0 - b1)
                    exp_avg_sq.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    m_hat = exp_avg / (1.0 - b1**t)
                    v_hat = exp_avg_sq / (1.0 - b2**t)
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-lr)

        return loss


def can_use_fused_adamw(params: Iterable[torch.nn.Parameter]) -> bool:
    """True only when every param is on CUDA and this torch's AdamW accepts `fused` (otherwise keep the default path)."""
    plist = list(params)
    if not plist or not all(p.is_cuda for p in plist):
        return False
    return "fused" in inspect.signature(torch.optim.AdamW.__init__).parameters


def build_optimizer(
    model: torch.nn.Module,
    optim_name: str = "adamw",
    lr: float = 3e-3,
    weight_decay: float = 0.01,
) -> torch.optim.Optimizer:
    seen: set[int] = set()
    muon_params: list[torch.nn.Parameter] = []
    decay_params: list[torch.nn.Parameter] = []
    nodecay_params: list[torch.nn.Parameter] = []

    for name, p in model.named_parameters():
        if not p.requires_grad or p.data_ptr() in seen:
            continue
        seen.add(p.data_ptr())
        is_embed = name.startswith(("wte.", "wpe.", "lm_head."))
        is_gate_or_bias = name.endswith(("A_log", "dt_bias", ".bias"))
        if optim_name == "muon" and p.ndim == 2 and not is_embed and not is_gate_or_bias:
            muon_params.append(p)
        elif p.ndim >= 2 and not is_gate_or_bias:
            decay_params.append(p)
        else:
            nodecay_params.append(p)

    if optim_name == "muon":
        return MuonAdamW(
            muon_params=muon_params,
            adam_decay_params=decay_params,
            adam_nodecay_params=nodecay_params,
            lr=lr,
            weight_decay=weight_decay,
        )
    if optim_name == "adafactor":
        return build_adafactor(decay_params, nodecay_params, lr=lr, weight_decay=weight_decay)
    if optim_name != "adamw":
        raise ValueError(f"Unknown optimizer {optim_name!r}; choose 'adamw', 'muon' or 'adafactor'")

    extra: dict[str, Any] = {}
    if can_use_fused_adamw(decay_params + nodecay_params):
        extra["fused"] = True  # single fused CUDA kernel instead of a per-param loop; same update rule
    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay, "base_mult": 1.0},
            {"params": nodecay_params, "weight_decay": 0.0, "base_mult": 1.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        **extra,
    )


def build_adafactor(
    decay_params: list[torch.nn.Parameter],
    nodecay_params: list[torch.nn.Parameter],
    lr: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    """Opt-in memory saver (`--optim adafactor`, decided 2026-12-19: compare on mid, the default stays AdamW).

    torch's Adafactor keeps no momentum and a factored second moment (one row + one column vector per matrix), so the
    optimizer state is ~0 floats per weight instead of AdamW's 2. Its step is normally RELATIVE to each tensor's RMS
    (alpha = max(eps2, RMS(param)) * min(lr, 1/sqrt(t))); eps2 = 1.0 turns that into an absolute step of `lr` (RMS of our
    weights is far below 1), so `--lr`, warmup and the cosine schedule mean the same thing as with AdamW and a comparison
    run can reuse the tier's recipe. Quality over a long run is NOT verified yet.
    """
    if not hasattr(torch.optim, "Adafactor"):
        raise ValueError("--optim adafactor needs torch 2.5 or newer (torch.optim.Adafactor) / torch 2.5 이상이 필요합니다")
    return torch.optim.Adafactor(
        [
            {"params": decay_params, "weight_decay": weight_decay, "base_mult": 1.0},
            {"params": nodecay_params, "weight_decay": 0.0, "base_mult": 1.0},
        ],
        lr=lr,
        eps=(None, 1.0),
    )


def optimizer_state_floats(optim_name: str) -> int:
    """Floats kept per weight during training besides the weight itself: the gradient + optimizer state (mem_plan input)."""
    return {"adamw": 3, "muon": 2, "adafactor": 1}.get(optim_name, 3)


def set_optimizer_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for g in optimizer.param_groups:
        g["lr"] = lr * float(g.get("base_mult", 1.0))
