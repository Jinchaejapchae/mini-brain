"""Tests for --pretok gpt2 in colab/pretrain_colab.py and MiniBrain_Mid_Korean_GGUF_Colab.ipynb."""

from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PRETRAIN_PY = REPO_ROOT / "colab" / "pretrain_colab.py"
MID_KO_NB = REPO_ROOT / "colab" / "MiniBrain_Mid_Korean_GGUF_Colab.ipynb"


def _load_pretrain_colab():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location("pretrain_colab_gpt2_test", PRETRAIN_PY)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_pretrain_colab_pretok_gpt2_isolation_and_legacy_default(tmp_path: Path) -> None:
    mod = _load_pretrain_colab()
    assert mod.checkpoint_name("small", "gqa", "swiglu", "wiki-ko", 2048) == "minibrain_small_gqa_swiglu.pt"
    assert (
        mod.checkpoint_name("small", "gqa", "swiglu", "hf", 8192, pretok="gpt2")
        == "minibrain_small_gqa_swiglu_hf_v8192_gpt2.pt"
    )

    import argparse

    ns_legacy = argparse.Namespace(
        dataset="hf",
        corpus=None,
        hf_dataset="wikimedia/wikipedia",
        hf_config="20231101.ko",
        hf_split="train",
        hf_text_field="text",
        hf_max_docs=100,
        wiki_articles=600,
        bpe_sample_bytes=1024,
        pretok="legacy",
        vocab_size=8192,
        preset="small",
        attn="gqa",
        mlp="swiglu",
        optim="muon",
        steps=10,
        time_budget=0,
        dropout=None,
        weight_decay=0.01,
        batch_size=0,
        grad_accum=0,
        lr=6e-4,
        save_every=200,
        eval_every=100,
        max_val_tokens=8192,
        drive_dir=tmp_path,
        resume=False,
        fresh=False,
        compile=False,
        seed=42,
    )
    gpu = {"has_cuda": False, "gpu_name": "CPU", "vram_gb": 0.0, "bf16_supported": False}
    plan_legacy = mod.build_commands(ns_legacy, gpu)
    assert "--pretok" not in plan_legacy["prep_cmd"]
    assert plan_legacy["data_dir"].endswith("hf_v8192")

    ns_gpt2 = argparse.Namespace(**{**vars(ns_legacy), "pretok": "gpt2"})
    plan_gpt2 = mod.build_commands(ns_gpt2, gpu)
    assert "--pretok" in plan_gpt2["prep_cmd"]
    assert plan_gpt2["prep_cmd"][plan_gpt2["prep_cmd"].index("--pretok") + 1] == "gpt2"
    assert plan_gpt2["data_dir"].endswith("hf_v8192_gpt2")
    assert plan_gpt2["checkpoint"].endswith("minibrain_small_gqa_swiglu_hf_v8192_gpt2.pt")


def test_mid_korean_colab_notebook_cells_parse_and_contract() -> None:
    nb = json.loads(MID_KO_NB.read_text(encoding="utf-8"))
    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 4
    for idx, src in enumerate(code_cells):
        ast.parse(src, filename=f"{MID_KO_NB.name}#cell{idx}")

    assert '"--pretok", "gpt2"' in code_cells[1]
    assert '"--hf-config", "20231101.ko"' in code_cells[1]
    assert "minibrain.posttrain_data" in code_cells[2]
    assert '"--mode", "mixed"' in code_cells[2]
    assert "minibrain.gguf_export" in code_cells[2]
    assert '"--strict-tokenizer"' in code_cells[2]
    assert "mid_ko_chat_q4.gguf" in code_cells[2]
