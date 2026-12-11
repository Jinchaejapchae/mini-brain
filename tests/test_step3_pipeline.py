"""Step 3 integration tests: binary cache, wiki parser, time-budget training, and experiment_loop E2E."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from minibrain.data_prep import load_cached_dataset, parse_wiki_response, prepare_dataset


def _extract_val(stdout: str, key: str) -> str:
    for ln in stdout.splitlines():
        if ln.startswith(f"{key}="):
            return ln.split("=", 1)[1].strip()
    raise AssertionError(f"Missing {key} in stdout:\n{stdout}")


def test_data_prep_starter_and_local_cache_roundtrip(tmp_path: Path) -> None:
    starter_dir = tmp_path / "starter_cache"
    info = prepare_dataset(out_dir=starter_dir, dataset="starter", vocab_size=512, seed=42)
    assert info["vocab_size"] == 512
    assert (starter_dir / "train.bin").is_file()
    assert (starter_dir / "val.bin").is_file()
    assert (starter_dir / "bpe.json").is_file()
    assert (starter_dir / "meta.json").is_file()

    tok, train_ids, val_ids, meta = load_cached_dataset(starter_dir)
    assert tok.vocab_size == 512
    assert len(train_ids) == meta["train_tokens"] and len(train_ids) > 100
    assert len(val_ids) == meta["val_tokens"] and len(val_ids) > 50
    assert meta["val_bytes"] > 0

    local_txt = tmp_path / "local.txt"
    local_txt.write_text(
        "\n".join(f"로컬 코퍼스 문장 번호 {i}: 미니 모델 학습 데이터를 점검한다." for i in range(25)),
        encoding="utf-8",
    )
    local_dir = tmp_path / "local_cache"
    local_info = prepare_dataset(out_dir=local_dir, dataset="local", corpus=local_txt, vocab_size=340, seed=7)
    assert local_info["dataset"] == "local"
    assert local_info["train_tokens"] > 0 and local_info["val_tokens"] > 0


def test_parse_wiki_response_offline() -> None:
    payload = {
        "query": {
            "pages": {
                "101": {
                    "pageid": 101,
                    "title": "인공지능",
                    "extract": (
                        "인공지능은 기계가 인간의 학습과 추론 능력을 구현하는 컴퓨터 과학 분야이다.\n"
                        "\n"
                        "짧음\n"
                        "== 역사 ==\n"
                        "현대 인공지능은 대규모 신경망과 트랜스포머 아키텍처를 중심으로 빠르게 발전했다.\n"
                        "인공지능은 기계가 인간의 학습과 추론 능력을 구현하는 컴퓨터 과학 분야이다.\n"
                    ),
                },
                "102": {
                    "pageid": 102,
                    "title": "언어 모델",
                    "extract": "대규모 언어 모델은 다음 토큰 확률 분포를 예측하도록 학습된다.\n",
                },
            }
        }
    }
    docs = parse_wiki_response(payload)
    assert len(docs) == 3
    assert all(not d.startswith("=") for d in docs)
    assert all(len(d) >= 20 for d in docs)


def test_train_torch_cached_time_budget_and_grad_accum(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    prepare_dataset(out_dir=cache_dir, dataset="starter", vocab_size=512, seed=42)

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "minibrain.train_torch",
            "--data-dir",
            str(cache_dir),
            "--preset",
            "micro",
            "--time-budget",
            "1.5",
            "--batch-size",
            "4",
            "--grad-accum",
            "2",
            "--samples",
            "1",
            "--temp",
            "0.5",
            "--top-k",
            "20",
        ],
        cwd=tempfile.gettempdir(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    steps_run = int(_extract_val(proc.stdout, "STEPS_RUN"))
    init_bpb = float(_extract_val(proc.stdout, "INIT_VAL_BPB"))
    val_bpb = float(_extract_val(proc.stdout, "VAL_BPB"))
    assert steps_run >= 1
    assert val_bpb < init_bpb


def test_experiment_loop_end_to_end_with_minibrain(tmp_path: Path) -> None:
    # the external grader is not part of this repository: point MINIBRAIN_EXPERIMENT_LOOP at it to run this test
    exp_loop = Path(os.environ.get("MINIBRAIN_EXPERIMENT_LOOP", "experiment_loop.py"))
    if not exp_loop.is_file():
        pytest.skip("set MINIBRAIN_EXPERIMENT_LOOP to the path of experiment_loop.py to run this test")

    repo = tmp_path / "exp_repo"
    repo.mkdir()
    (repo / ".gitignore").write_text("__pycache__/\n.pytest_cache/\ndata/\nresults.tsv\n.autoresearch-state.json\n", encoding="utf-8")
    (repo / "tune_cfg.py").write_text("LR = 1e-5\n", encoding="utf-8")
    (repo / "test_gate.py").write_text("import tune_cfg\ndef test_lr_positive():\n    assert tune_cfg.LR > 0\n", encoding="utf-8")

    cache_dir = repo / "data" / "starter"
    prepare_dataset(out_dir=cache_dir, dataset="starter", vocab_size=512, seed=42)

    def git(*args: str) -> None:
        r = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=False)
        assert r.returncode == 0, r.stderr

    git("init", "-b", "main")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.com")
    git("add", ".gitignore", "tune_cfg.py", "test_gate.py")
    git("commit", "-m", "init")
    git("checkout", "-b", "exp/step3-e2e")

    cmd = (
        f'PYTHONDONTWRITEBYTECODE=1 "{sys.executable}" -c '
        f'"import sys, tune_cfg; from minibrain.train_torch import main; '
        f'sys.exit(main([\'--data-dir\', \'data/starter\', \'--preset\', \'micro\', '
        f'\'--steps\', \'12\', \'--batch-size\', \'4\', \'--samples\', \'0\', '
        f'\'--lr\', str(tune_cfg.LR)]))"'
    )
    gate_cmd = f'PYTHONDONTWRITEBYTECODE=1 "{sys.executable}" -m pytest -q test_gate.py'

    base = subprocess.run(
        [
            sys.executable,
            str(exp_loop),
            "baseline",
            "--repo",
            str(repo),
            "--target",
            "tune_cfg.py",
            "--lock",
            "test_gate.py",
            "--gate-cmd",
            gate_cmd,
            "--cmd",
            cmd,
            "--metric-regex",
            "VAL_BPB=([0-9.]+)",
            "--direction",
            "lower",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert base.returncode == 0, base.stdout + base.stderr
    assert "[OK] Baseline captured" in base.stdout

    (repo / "tune_cfg.py").write_text("LR = 4e-3\n", encoding="utf-8")
    step = subprocess.run(
        [
            sys.executable,
            str(exp_loop),
            "eval-step",
            "--repo",
            str(repo),
            "--hypothesis",
            "raise LR from 1e-5 to 4e-3",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert step.returncode == 0, step.stdout + step.stderr
    assert "[KEEP]" in step.stdout

    status = subprocess.run(
        [sys.executable, str(exp_loop), "status", "--repo", str(repo)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert status.returncode == 0, status.stderr
    assert "KEEP" in status.stdout
