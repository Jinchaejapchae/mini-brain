"""Step 4 architecture tests: Upstage SDA parity, Hybrid/SDA causality, Top-2 MoE grads, wiki exlimit."""

from __future__ import annotations

import io
import json
import urllib.request

import pytest
import torch
import torch.nn.functional as F

from minibrain.ablate import run_ablation
from minibrain.config import ModelConfig
from minibrain.data_prep import fetch_wikipedia_docs
from minibrain.model_torch import ModernGPT, sda_recurrence_torch


def _upstage_reference_naive_sda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    bsz, seq_len, n_head, dk = q.shape
    dv = v.shape[-1]
    n_groups = g.shape[-1]
    gw = dk // n_groups
    scale = dk**-0.5

    q, k, v, g, beta = (x.float() for x in (q, k, v, g, beta))
    q = F.normalize(q, p=2, dim=-1, eps=1e-6)
    k = F.normalize(k, p=2, dim=-1, eps=1e-6)

    out = torch.zeros(bsz, seq_len, n_head, dv, dtype=torch.float32)
    for bb in range(bsz):
        state = torch.zeros(n_head, dk, dv, dtype=torch.float32)
        for t in range(seq_len):
            alpha = g[bb, t].exp().repeat_interleave(gw, dim=-1)
            state = state * alpha.unsqueeze(-1)
            kt = k[bb, t]
            bt = beta[bb, t].unsqueeze(-1)
            erase = torch.einsum("hk,hkv->hv", bt * kt, state)
            state = (
                state
                - torch.einsum("hk,hv->hkv", kt, erase)
                + torch.einsum("hk,hv->hkv", kt, bt * v[bb, t])
            )
            out[bb, t] = scale * torch.einsum("hk,hkv->hv", q[bb, t], state)
    return out


def test_sda_recurrence_matches_upstage_naive_reference() -> None:
    torch.manual_seed(123)
    bsz, seq_len, n_head, dk, n_groups = 2, 10, 4, 16, 4
    q = torch.randn(bsz, seq_len, n_head, dk)
    k = torch.randn(bsz, seq_len, n_head, dk)
    v = torch.randn(bsz, seq_len, n_head, dk)
    g = -F.softplus(torch.randn(bsz, seq_len, n_head, n_groups))
    beta = torch.sigmoid(torch.randn(bsz, seq_len, n_head))

    batched = sda_recurrence_torch(q, k, v, g, beta, use_qk_l2norm=True)
    ref = _upstage_reference_naive_sda(q, k, v, g, beta)
    max_diff = float((batched - ref).abs().max().item())
    assert max_diff < 1e-5, f"max_diff={max_diff}"


@pytest.mark.parametrize("attn", ["sda", "hybrid"])
def test_sda_and_hybrid_strict_causality(attn: str) -> None:
    torch.manual_seed(42)
    cfg = ModelConfig(
        vocab_size=300,
        block_size=16,
        n_layer=4,
        n_head=4,
        n_kv_head=2,
        n_embd=32,
        attn=attn,  # type: ignore[arg-type]
        sda_groups=4,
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


@pytest.mark.parametrize(
    ("attn", "mlp"),
    [("sda", "swiglu"), ("hybrid", "moe"), ("gqa", "moe")],
)
def test_sda_hybrid_and_moe_backward_gradients(attn: str, mlp: str) -> None:
    torch.manual_seed(9)
    cfg = ModelConfig(
        vocab_size=300,
        block_size=16,
        n_layer=4,
        n_head=4,
        n_kv_head=2,
        n_embd=32,
        attn=attn,  # type: ignore[arg-type]
        sda_groups=4,
        mlp=mlp,  # type: ignore[arg-type]
        n_experts=4,
        moe_top_k=2,
    )
    model = ModernGPT(cfg)
    model.train()
    x = torch.randint(0, 300, (2, 12))
    y = torch.randint(0, 300, (2, 12))

    _, loss = model(x, y)
    assert loss is not None and torch.isfinite(loss)
    if mlp == "moe":
        assert model.last_aux_loss is not None
        assert float(model.last_aux_loss.item()) > 0.5
    else:
        assert model.last_aux_loss is None

    loss.backward()
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"Missing grad on {name}"
            assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name}"


def test_step4_ablation_suite_improves_all_four_variants() -> None:
    rows = run_ablation(
        preset="micro",
        suite="step4",
        steps=12,
        batch_size=4,
        seed=42,
        device="cpu",
    )
    assert [r["variant"] for r in rows] == [
        "gqa_swiglu",
        "sda_swiglu",
        "hybrid_sda_gqa",
        "gqa_moe",
    ]
    for row in rows:
        assert row["final_bpb"] < row["init_bpb"]
        assert row["tok_per_sec"] > 0.0


def test_wiki_fetcher_uses_exintro_and_exlimit(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_urls: list[str] = []
    batch_num = 0

    def fake_urlopen(req: urllib.request.Request, timeout: float = 15.0):
        nonlocal batch_num
        batch_num += 1
        seen_urls.append(req.full_url)
        pages = {}
        for idx in range(20):
            pages[str(batch_num * 100 + idx)] = {
                "pageid": batch_num * 100 + idx,
                "title": f"문서_{batch_num}_{idx}",
                "extract": f"한국어 위키백과 테스트 문서 {batch_num}-{idx} 본문 도입부입니다.",
            }
        body = json.dumps({"query": {"pages": pages}}).encode("utf-8")

        class _Resp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        return _Resp(body)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    docs = fetch_wikipedia_docs(lang="ko", target_articles=35, batch_size=20)
    assert len(docs) == 40
    assert len(seen_urls) == 2
    for u in seen_urls:
        assert "exintro=1" in u
        assert "explaintext=1" in u
        assert "exlimit=20" in u
