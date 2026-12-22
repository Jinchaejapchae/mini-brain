"""colab/Nouslet_High_Korean_Colab.ipynb: valid notebook, own-model pipeline only."""

from __future__ import annotations

import ast
import json
from pathlib import Path

NB = Path(__file__).resolve().parents[1] / "colab" / "Nouslet_High_Korean_Colab.ipynb"


def _code() -> str:
    nb = json.loads(NB.read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for src in cells:
        ast.parse(src)
    return "\n".join(cells)


def test_notebook_parses_and_runs_the_own_pipeline():
    code = _code()
    for needle in ('"--tier", "high"', '"--pretok", "gpt2"', '"--vocab-size", "16384"', "kowiki_corpus.py",
                   '"--wiki-jsonl"', '"--resume"', '"--tokenizer"', "INIT_CKPT", "EN_SHARE", "20231101.en", "minibrain.gguf_export", '"q4_0"'):
        assert needle in code, needle


def test_notebook_uses_no_third_party_model():
    code = _code().lower()  # the markdown may say "Qwen 없이"; no code cell may load another model
    assert "qwen" not in code
    assert "from_pretrained" not in code
