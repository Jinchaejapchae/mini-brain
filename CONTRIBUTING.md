# Contributing to MiniBrain

Thanks for helping. MiniBrain is a small from-scratch LLM that must stay runnable on a CPU-only, low-spec machine
(Linux and macOS; Windows is a goal that CI checks, not yet verified on real hardware). By contributing you agree your work is licensed under Apache-2.0 (see [LICENSE](LICENSE)).

## Dev setup

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # macOS: plain `pip install torch`
pip install -e ".[torch,dev]"
python -m pytest -q
```

If another checkout of this project is installed in editable mode on your machine, the tests may import that copy instead of this one: run `PYTHONPATH=src python -m pytest -q` (Windows PowerShell: `$env:PYTHONPATH="src"; python -m pytest -q`) or use a fresh virtual environment with `pip install -e .` from this checkout.

Python 3.10+ is supported. Install from a clone of the GitHub repository: the `minibrain` name on PyPI belongs to an unrelated project, and the distribution name will change when the product name is final (the product name lives in one place, `src/minibrain/brand.py`). The suite runs on CPU; tests marked `slow` (measured speed tests) are skipped unless
`MINIBRAIN_SPEED_TESTS=1` is set.

## Rules

- **Compatibility:** a change that is not behind `--tier` or `--kv-cache` must keep the output tensor-identical to the
  previous version (same seed, same flags, same logits and checkpoints). Add or keep a test that shows it.
- **Tier budgets:** a tier's model size is fixed. `tests/test_tier_budgets.py` fails if a preset grows past its budget;
  raise a budget only on purpose and explain why in the pull request.
- **Low-spec first:** no new hard dependencies (the core has none besides optional `torch`/`numpy`), nothing that needs a GPU
  or the network for the default path, and keep memory use of the low tier under its budget.
- **Cross-platform:** use `pathlib`, no POSIX-only calls in code paths that run on Windows, no hard-coded absolute paths.
- **Style:** type hints, `from __future__ import annotations`, small functions, comments that explain why. Keep the existing
  formatting (line length is generous; no reformatting of untouched code).
- **Tests:** every bug fix and feature comes with a test. Keep tests offline and fast (use the `starter` corpus and tiny presets).
- **No private data:** never commit tokens, keys, e-mail addresses or personal paths. Run `python scripts/audit_public.py` before
  opening a pull request.
- **Docs:** the README starts in English; the Korean section below it is kept in sync for user-visible changes.

## Reporting issues

Open a GitHub issue with: what you ran (full command), your OS, Python and torch versions, and the complete output
(including `TIER=` / `TIER_MODEL=` lines). For a security problem do not open a public issue: see [SECURITY.md](SECURITY.md).

## Paid / private add-ons

Mid/high trained weights, premium skills and auto-tuning live outside this repository and plug in through the
`minibrain.tiers` entry-point group (see the README). Core changes must not depend on them.
