"""KV-cache / incremental decode equivalence: same tokens as the full recompute, logits within rounding."""

from __future__ import annotations

import pytest
import torch

from minibrain.config import ModelConfig
from minibrain.model_torch import DecodeCache, ModernGPT

BLOCK = 24
ARCHS = [
    pytest.param(dict(attn="gqa", mlp="swiglu", norm="rms", pos="rope"), id="gqa-swiglu-rms-rope"),
    pytest.param(dict(attn="gqa", mlp="relu", norm="rms", pos="rope"), id="gqa-relu-rms-rope"),
    pytest.param(dict(attn="gqa", mlp="swiglu", norm="layer", pos="learned"), id="gqa-layernorm-learned"),
    pytest.param(dict(attn="sda", mlp="swiglu", norm="rms", pos="rope"), id="sda"),
    pytest.param(dict(attn="hybrid", mlp="moe", norm="rms", pos="rope"), id="hybrid-moe"),
]


def _model(**kw) -> ModernGPT:
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=300, block_size=BLOCK, n_layer=4, n_head=4, n_kv_head=2, n_embd=64, **kw)
    return ModernGPT(cfg).eval()


# prompt length / new tokens: 1-token prompt, longer prompts, exactly block_size, block_size-1, over block_size, long run past the edge
CASES = [(1, 10), (5, 30), (BLOCK - 1, 5), (BLOCK, 3), (BLOCK + 6, 6), (2, 40)]


@pytest.mark.parametrize("arch", ARCHS)
@pytest.mark.parametrize("plen,new", CASES)
def test_greedy_and_seeded_sampling_identical(arch, plen, new):
    m = _model(**arch)
    prompt = torch.randint(0, 300, (1, plen))
    torch.manual_seed(1)
    a = m.generate(prompt, new, top_k=1, use_cache=False)  # top_k=1 = greedy
    torch.manual_seed(1)
    b = m.generate(prompt, new, top_k=1, use_cache=True)
    assert torch.equal(a, b)
    torch.manual_seed(7)
    c = m.generate(prompt, new, temperature=0.9, top_k=40, use_cache=False)  # one multinomial draw per step in both paths
    torch.manual_seed(7)
    d = m.generate(prompt, new, temperature=0.9, top_k=40, use_cache=True)
    assert torch.equal(c, d)


@pytest.mark.parametrize("arch", ARCHS)
def test_logits_match_full_forward(arch):
    m = _model(**arch)
    seq = torch.randint(0, 300, (3, BLOCK))
    cache = DecodeCache(m.cfg)
    plen = 5
    got = m.forward_cached(seq[:, :plen], cache)
    want, _ = m(seq[:, :plen])
    assert (got[:, 0] - want[:, -1]).abs().max().item() < 1e-5
    for t in range(plen, BLOCK):
        got = m.forward_cached(seq[:, t : t + 1], cache)
        want, _ = m(seq[:, : t + 1])
        assert (got[:, 0] - want[:, -1]).abs().max().item() < 1e-5, t
    assert cache.length == BLOCK


def test_cache_refuses_to_exceed_block_size():
    m = _model(attn="gqa")
    cache = DecodeCache(m.cfg)
    m.forward_cached(torch.randint(0, 300, (1, BLOCK)), cache)
    with pytest.raises(ValueError):
        m.forward_cached(torch.randint(0, 300, (1, 1)), cache)


def test_eos_stops_like_before():
    m = _model(attn="gqa")
    prompt = torch.randint(0, 300, (1, 4))
    torch.manual_seed(3)
    a = m.generate(prompt, 20, eos_id=5, use_cache=False)
    torch.manual_seed(3)
    b = m.generate(prompt, 20, eos_id=5, use_cache=True)
    assert torch.equal(a, b)


def test_default_generate_path_is_the_old_one(monkeypatch):
    """use_cache defaults to False: forward_cached is never touched, so default numbers cannot change."""
    m = _model(attn="gqa")

    def boom(*a, **k):  # pragma: no cover - must not run
        raise AssertionError("cache used by default")

    monkeypatch.setattr(ModernGPT, "forward_cached", boom)
    m.generate(torch.randint(0, 300, (1, 4)), 5)


def test_grpo_rollout_cache_matches_default():
    from minibrain.grpo_torch import _rollout_group

    m = _model(attn="gqa")
    kw = dict(prompt_ids=[1, 5, 9, 12, 7], group_size=4, max_new_tokens=14, temperature=0.8, top_k=40, eos_id=0, device=torch.device("cpu"))
    torch.manual_seed(11)
    ids0, mask0, p0 = _rollout_group(m, **kw)
    torch.manual_seed(11)
    ids1, mask1, p1 = _rollout_group(m, kv_cache=True, **kw)
    assert p0 == p1 and torch.equal(ids0, ids1) and torch.equal(mask0, mask1)
    torch.manual_seed(11)
    g0 = _rollout_group(m, **{**kw, "temperature": 1e-4, "top_k": 1})[0]
    torch.manual_seed(11)
    g1 = _rollout_group(m, kv_cache=True, **{**kw, "temperature": 1e-4, "top_k": 1})[0]
    assert torch.equal(g0, g1)


@pytest.mark.parametrize("arch", ARCHS)
def test_multi_token_chunk_after_prefill_matches_full_forward(arch):
    """prefill 8 -> 4-token chunk -> 4-token chunk: the chunked queries must see the cached prefix causally (offset mask)."""
    m = _model(**arch)
    seq = torch.randint(0, 300, (2, 16))
    cache = DecodeCache(m.cfg)
    m.forward_cached(seq[:, :8], cache)
    for lo in (8, 12):
        got = m.forward_cached(seq[:, lo : lo + 4], cache)
        want, _ = m(seq[:, : lo + 4])
        assert (got[:, 0] - want[:, -1]).abs().max().item() < 1e-5, lo
    assert cache.length == 16


def test_forward_cached_refuses_train_mode():
    m = _model(attn="gqa").train()
    with pytest.raises(RuntimeError):
        m.forward_cached(torch.randint(0, 300, (1, 3)), DecodeCache(m.cfg))
