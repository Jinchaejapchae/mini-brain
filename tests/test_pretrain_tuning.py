"""Tests for --dropout / --weight-decay in train_torch and the pretrain_colab pass-through + checkpoint naming."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from minibrain.bpe import ByteBPETokenizer
from minibrain.config import ModelConfig
from minibrain.train_torch import run_training_torch

REPO_ROOT = Path(__file__).resolve().parents[1]
PRETRAIN_PY = REPO_ROOT / "colab" / "pretrain_colab.py"

_TEXT = ("한국어 트랜스포머 학습 과적합 테스트 문장입니다. dropout weight decay 확인.\n" * 40).strip()


def _tiny_preloaded() -> tuple[ByteBPETokenizer, list[int], list[int]]:
    tok = ByteBPETokenizer.train(_TEXT, vocab_size=300, min_freq=2)
    ids = tok.encode(_TEXT, add_bos=True, add_eos=True)
    cut = int(len(ids) * 0.85)
    return tok, ids[:cut], ids[cut:]


def _run(**kw):
    return run_training_torch(
        preset="micro",
        steps=3,
        batch_size=2,
        seed=7,
        device_str="cpu",
        amp="none",
        preloaded=_tiny_preloaded(),
        max_new_tokens=4,
        **kw,
    )


def _wds(opt: torch.optim.Optimizer) -> set[float]:
    return {float(g["weight_decay"]) for g in opt.param_groups}


def test_train_torch_dropout_and_weight_decay_flags() -> None:
    base = _run()
    assert base["config"].dropout == 0.0
    assert max(_wds(base["optimizer"])) == 0.01

    tuned = _run(dropout=0.1, weight_decay=0.1)
    assert tuned["config"].dropout == 0.1
    assert tuned["config"].to_dict()["dropout"] == 0.1
    assert max(_wds(tuned["optimizer"])) == 0.1


def test_train_torch_defaults_are_unchanged_and_old_ckpt_config_loads() -> None:
    a, b = _run(), _run(dropout=0.0, weight_decay=0.01)
    assert a["final_val_loss"] == b["final_val_loss"]

    old = a["config"].to_dict()
    old.pop("dropout")  # checkpoint written before the flag existed
    assert ModelConfig.from_dict(old).dropout == 0.0


def test_train_torch_cli_parses_new_flags(tmp_path: Path) -> None:
    from minibrain import train_torch

    parser_args: dict = {}
    orig = train_torch.run_training_torch

    def spy(**kw):  # type: ignore[no-untyped-def]
        parser_args.update(kw)
        raise SystemExit(0)

    train_torch.run_training_torch = spy  # type: ignore[assignment]
    try:
        try:
            train_torch.main(["--dropout", "0.2", "--weight-decay", "0.3"])
        except SystemExit:
            pass
    finally:
        train_torch.run_training_torch = orig  # type: ignore[assignment]
    assert parser_args["dropout"] == 0.2 and parser_args["weight_decay"] == 0.3


def _dry(tmp_path: Path, *extra: str) -> dict:
    p = subprocess.run(
        [sys.executable, str(PRETRAIN_PY), "--dry-run", "--drive-dir", str(tmp_path / "d"), *extra],
        cwd=tempfile.gettempdir(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p.returncode == 0, p.stderr
    line = next(ln for ln in p.stdout.splitlines() if ln.startswith("PRETRAIN_PLAN_JSON="))
    return json.loads(line.split("=", 1)[1])


def test_pretrain_colab_default_plan_has_no_new_flags_and_legacy_ckpt(tmp_path: Path) -> None:
    plan = _dry(tmp_path, "--preset", "small", "--attn", "gqa", "--vocab-size", "2048")
    cmd = plan["train_cmd"]
    for flag in ("--time-budget", "--dropout", "--weight-decay"):
        assert flag not in cmd
    assert Path(plan["checkpoint"]).name == "minibrain_small_gqa_swiglu.pt"


def test_pretrain_colab_passthrough_and_checkpoint_naming(tmp_path: Path) -> None:
    plan = _dry(
        tmp_path,
        "--preset", "small", "--attn", "gqa", "--dataset", "hf",
        "--hf-dataset", "wikimedia/wikipedia", "--hf-config", "20231101.ko", "--hf-max-docs", "50000",
        "--vocab-size", "8192", "--time-budget", "2400", "--dropout", "0.1", "--weight-decay", "0.1",
        "--batch-size", "24", "--grad-accum", "3", "--eval-every", "50",
    )
    cmd = plan["train_cmd"]
    assert cmd[cmd.index("--time-budget") + 1] == "2400"
    assert cmd[cmd.index("--dropout") + 1] == "0.1"
    assert cmd[cmd.index("--weight-decay") + 1] == "0.1"
    assert cmd[cmd.index("--batch-size") + 1] == "24"
    assert cmd[cmd.index("--grad-accum") + 1] == "3"
    assert cmd[cmd.index("--eval-every") + 1] == "50"
    assert Path(plan["checkpoint"]).name == "minibrain_small_gqa_swiglu_hf_v8192.pt"

    prep = plan["prep_cmd"]
    assert prep[prep.index("--hf-dataset") + 1] == "wikimedia/wikipedia"
    assert prep[prep.index("--hf-config") + 1] == "20231101.ko"
    assert prep[prep.index("--hf-text-field") + 1] == "text"
    assert prep[prep.index("--hf-max-docs") + 1] == "50000"


def test_pretrain_colab_legacy_checkpoint_name_and_resume_isolation() -> None:
    sys.path.insert(0, str(REPO_ROOT / "colab"))
    try:
        from pretrain_colab import checkpoint_name
    finally:
        sys.path.pop(0)
    assert checkpoint_name("small", "gqa", "swiglu", "wiki-ko", 2048) == "minibrain_small_gqa_swiglu.pt"
    assert checkpoint_name("small", "gqa", "swiglu", "hf", 8192) != "minibrain_small_gqa_swiglu.pt"
    assert checkpoint_name("small", "gqa", "swiglu", "wiki-ko", 8192) != "minibrain_small_gqa_swiglu.pt"


def test_fetch_hf_docs_wikipedia_ko_args_flow(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    import types

    from minibrain.data_prep import fetch_hf_docs

    seen: dict = {}

    def fake_load_dataset(name, *args, **kw):  # type: ignore[no-untyped-def]
        seen.update(name=name, args=args, kw=kw)
        return iter([{"text": "한국어 위키 문서 본문입니다. " * 5}, {"title": "x"}, {"text": "짧음"}] * 3)

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=fake_load_dataset))
    docs = fetch_hf_docs("wikimedia/wikipedia", "20231101.ko", "train", "text", max_docs=2)
    assert seen["name"] == "wikimedia/wikipedia" and seen["args"] == ("20231101.ko",)
    assert seen["kw"] == {"split": "train", "streaming": True}
    assert len(docs) == 2


def test_notebook_cell3_checkpoint_picker(tmp_path: Path) -> None:
    import os

    nb = json.loads((REPO_ROOT / "colab" / "MiniBrain_Step5_Colab.ipynb").read_text(encoding="utf-8"))
    src = "".join(nb["cells"][3]["source"])
    start = src.index("PRETRAIN_TAG =")
    end = src.index("drive_root = Path")
    ns: dict = {}
    exec("from pathlib import Path\n" + src[start:end], ns)  # noqa: S102
    pick = ns["pick_pretrain_ckpt"]
    assert ns["PRETRAIN_TAG"] == "small_gqa_swiglu_hf_v8192"

    assert pick(tmp_path) is None
    names = ["minibrain_small_gqa_swiglu.pt", "minibrain_small_gqa_swiglu_hf_v8192.pt",
             "minibrain_small_gqa_swiglu.best.pt", "minibrain_small_gqa_swiglu_hf_v8192.best.pt",
             "minibrain_small_gqa_swiglu_hf_v4096.best.pt", "minibrain_nano_gqa_swiglu_hf_v8192.best.pt", "minibrain_nano_gqa_swiglu_hf_v8192.pt", "minibrain_small_gqa_swiglu_wiki-ko_v8192.best.pt",
             "minibrain_sft.pt", "minibrain_sft.best.pt", "minibrain_sft_hf_v8192.pt", "minibrain_grpo.pt"]
    for i, n in enumerate(names):
        f = tmp_path / n
        f.write_bytes(b"x")
        os.utime(f, (1000 + i, 1000 + i))  # non-matching tags are newer than the matching ones
    assert pick(tmp_path).name == "minibrain_small_gqa_swiglu_hf_v8192.best.pt"
    (tmp_path / "minibrain_small_gqa_swiglu_hf_v8192.best.pt").unlink()
    assert pick(tmp_path).name == "minibrain_small_gqa_swiglu_hf_v8192.pt"
    (tmp_path / "minibrain_small_gqa_swiglu_hf_v8192.pt").unlink()
    assert pick(tmp_path) is None  # only other-tag / legacy / sft files remain
    assert pick(tmp_path, tag="nano_gqa_swiglu_hf_v8192").name == "minibrain_nano_gqa_swiglu_hf_v8192.best.pt"
    assert "SFT_BASE_CKPT=" in src


def test_notebook_cell2_flags() -> None:
    nb = json.loads((REPO_ROOT / "colab" / "MiniBrain_Step5_Colab.ipynb").read_text(encoding="utf-8"))
    src = "".join(nb["cells"][2]["source"])
    assert '"--bpe-sample-bytes", "8388608"' in src
    assert '"--max-val-tokens", "131072"' in src
