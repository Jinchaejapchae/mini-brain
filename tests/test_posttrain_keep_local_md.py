"""Regression: user-prepared SFT files must never be overwritten by synthetic post-training data."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from minibrain.posttrain_data import export_local_md_sft, main, write_grpo_jsonl, write_posttrain_jsonl

REPO_ROOT = Path(__file__).resolve().parents[1]


def _colab():
    sys.path.insert(0, str(REPO_ROOT / "colab"))
    try:
        import finetune_grpo_gguf_colab as mod  # stdlib/minibrain only at import time
    finally:
        sys.path.pop(0)
    return mod


def _note(dir_: Path, name: str, body: str) -> None:
    dir_.mkdir(parents=True, exist_ok=True)
    (dir_ / name).write_text(f"## 메모\n{body}\n", encoding="utf-8")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_local_md_sft_kept_and_grpo_added(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    notes = tmp_path / "notes"
    _note(notes, "a.md", "첫 번째 노트의 충분히 긴 본문 내용입니다. 학습 로그 정리.")
    _note(notes, "b.md", "두 번째 노트의 충분히 긴 본문 내용입니다. 실험 계획 메모.")
    data = tmp_path / "data"
    assert main(["--mode", "local-md", "--source-dir", str(notes), "--out", str(data)]) == 0
    before = {n: _sha(data / n) for n in ("train.jsonl", "valid.jsonl")}
    assert not (data / "grpo_train.jsonl").exists()
    capsys.readouterr()

    mod = _colab()
    assert mod._ensure_posttrain_data(data, 24, 42) == data.resolve()
    assert "POSTTRAIN_DATA=user,synthetic" in capsys.readouterr().out
    assert {n: _sha(data / n) for n in before} == before
    assert (data / "grpo_train.jsonl").is_file() and (data / "grpo_valid.jsonl").is_file()

    mod._ensure_posttrain_data(data, 24, 42)  # generated GRPO files are remembered via the marker
    assert "POSTTRAIN_DATA=user,synthetic" in capsys.readouterr().out


def test_full_synthetic_path_unchanged(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ref = tmp_path / "ref"
    write_posttrain_jsonl(ref, n_examples=24, seed=7)
    got = tmp_path / "got"
    _colab()._ensure_posttrain_data(got, 24, 7)
    assert "POSTTRAIN_DATA=synthetic,synthetic" in capsys.readouterr().out
    for name in ("train.jsonl", "valid.jsonl", "grpo_train.jsonl", "grpo_valid.jsonl"):
        assert (got / name).read_bytes() == (ref / name).read_bytes()


def test_write_grpo_jsonl_matches_full_and_skips_sft(tmp_path: Path) -> None:
    full, only = tmp_path / "full", tmp_path / "only"
    write_posttrain_jsonl(full, n_examples=20, seed=3)
    write_grpo_jsonl(only, n_examples=20, seed=3)
    assert sorted(p.name for p in only.iterdir()) == ["grpo_train.jsonl", "grpo_valid.jsonl"]
    for name in ("grpo_train.jsonl", "grpo_valid.jsonl"):
        assert (only / name).read_bytes() == (full / name).read_bytes()


@pytest.mark.parametrize("present", ["train.jsonl", "valid.jsonl"])
def test_only_one_sft_file_raises_without_overwrite(tmp_path: Path, present: str) -> None:
    (tmp_path / present).write_text('{"messages": []}\n', encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        _colab()._ensure_posttrain_data(tmp_path, 12, 1)
    assert sorted(p.name for p in tmp_path.iterdir()) == [present]
    assert (tmp_path / present).read_text(encoding="utf-8") == '{"messages": []}\n'


def test_multi_source_dir_export_keeps_same_named_files(tmp_path: Path) -> None:
    d1, d2 = tmp_path / "one", tmp_path / "two"
    _note(d1, "todo.md", "첫 폴더의 todo 노트 본문입니다. 충분히 긴 내용.")
    _note(d2, "todo.md", "둘째 폴더의 todo 노트 본문입니다. 충분히 긴 내용.")
    _note(d2, "extra.md", "둘째 폴더의 추가 노트 본문입니다. 충분히 긴 내용.")
    out = tmp_path / "out"
    info = export_local_md_sft([d1, d2, d1], out, val_ratio=0.2)
    assert info["total_examples"] == 3
    rows = [json.loads(x) for f in ("train.jsonl", "valid.jsonl") for x in (out / f).read_text(encoding="utf-8").splitlines()]
    users = [r["messages"][1]["content"] for r in rows]
    assert sum("'todo'" in u for u in users) == 2  # doc_title stays the file stem
    # CLI: repeated --source-dir
    out2 = tmp_path / "out2"
    assert main(["--mode", "local-md", "--source-dir", str(d1), "--source-dir", str(d2), "--out", str(out2)]) == 0
    assert (out2 / "train.jsonl").is_file()
    # single use still works
    assert export_local_md_sft(d1, tmp_path / "out3")["total_examples"] == 1


def test_grpo_only_dir_gets_synthetic_sft_and_keeps_grpo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "grpo_train.jsonl").write_text('{"id": "u1", "prompt": "p", "answer": "1", "response": "r"}\n', encoding="utf-8")
    (tmp_path / "grpo_valid.jsonl").write_text('{"id": "u2", "prompt": "p", "answer": "1", "response": "r"}\n', encoding="utf-8")
    before = {n: _sha(tmp_path / n) for n in ("grpo_train.jsonl", "grpo_valid.jsonl")}
    _colab()._ensure_posttrain_data(tmp_path, 20, 5)
    assert "POSTTRAIN_DATA=synthetic,user" in capsys.readouterr().out
    assert {n: _sha(tmp_path / n) for n in before} == before
    assert (tmp_path / "train.jsonl").is_file() and (tmp_path / "valid.jsonl").is_file()


def test_write_sft_jsonl_matches_full_and_skips_grpo(tmp_path: Path) -> None:
    from minibrain.posttrain_data import write_sft_jsonl

    full, only = tmp_path / "full", tmp_path / "only"
    write_posttrain_jsonl(full, n_examples=20, seed=3)
    write_sft_jsonl(only, n_examples=20, seed=3)
    assert sorted(p.name for p in only.iterdir()) == ["train.jsonl", "valid.jsonl"]
    for name in ("train.jsonl", "valid.jsonl"):
        assert (only / name).read_bytes() == (full / name).read_bytes()


def test_grpo_valid_only_raises(tmp_path: Path) -> None:
    (tmp_path / "grpo_valid.jsonl").write_text('{"a": 1}\n', encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        _colab()._ensure_posttrain_data(tmp_path, 12, 1)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["grpo_valid.jsonl"]


@pytest.mark.parametrize("empty", ["train.jsonl", "valid.jsonl", "grpo_train.jsonl"])
def test_empty_user_file_rejected(tmp_path: Path, empty: str) -> None:
    write_posttrain_jsonl(tmp_path, n_examples=12, seed=1)
    (tmp_path / empty).write_text("\n  \n", encoding="utf-8")
    with pytest.raises(ValueError, match="0"):
        _colab()._ensure_posttrain_data(tmp_path, 12, 1)


def test_symlinked_file_counted_once(tmp_path: Path) -> None:
    d1, d2 = tmp_path / "one", tmp_path / "two"
    _note(d1, "a.md", "원본 노트 본문입니다. 충분히 긴 내용으로 작성합니다.")
    d2.mkdir()
    try:
        (d2 / "link.md").symlink_to(d1 / "a.md")
    except (OSError, NotImplementedError) as exc:  # Windows without symlink privilege
        pytest.skip(f"symlinks not available here: {exc}")
    info = export_local_md_sft([d1, d2], tmp_path / "out")
    assert info["total_examples"] == 1
    assert info["source_counts"] == {str(d1.resolve()): 1, str(d2.resolve()): 0}


def test_missing_source_dir_raises_and_cli_errors(tmp_path: Path) -> None:
    bad = tmp_path / "nope"
    with pytest.raises(ValueError, match="nope"):
        export_local_md_sft([bad], tmp_path / "out")
    with pytest.raises(SystemExit):
        main(["--mode", "local-md", "--source-dir", str(bad), "--out", str(tmp_path / "o2")])


def test_source_counts_and_max_examples_warning(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    d1, d2 = tmp_path / "one", tmp_path / "two"
    _note(d1, "a.md", "첫 폴더 노트 본문입니다. 충분히 긴 내용으로 작성합니다.")
    _note(d2, "b.md", "둘째 폴더 노트 본문입니다. 충분히 긴 내용으로 작성합니다.")
    rc = main(["--mode", "local-md", "--source-dir", str(d1), "--source-dir", str(d2),
               "--max-examples", "1", "--out", str(tmp_path / "out")])
    assert rc == 0
    cap = capsys.readouterr()
    assert f"SOURCE_COUNTS={d1.resolve()}:1,{d2.resolve()}:0" in cap.out
    assert "WARNING" in cap.err and str(d2.resolve()) in cap.err


def _run_mlx(data: Path, *extra: str) -> subprocess.CompletedProcess[str]:
    bindir = data.parent / "bin"
    bindir.mkdir(exist_ok=True)
    fake = bindir / "python3"  # fake interpreter: mlx_lm import check succeeds, any other call is logged
    fake.write_text(f'#!/bin/bash\necho "$@" >> "{data.parent}/calls.log"\nexit 0\n', encoding="utf-8")
    fake.chmod(0o755)
    env = dict(os.environ, MINIBRAIN_PY_BIN=str(fake))
    return subprocess.run(["bash", str(REPO_ROOT / "scripts" / "finetune_mlx_mac.sh"), "--data-dir", str(data), *extra],
                          capture_output=True, text=True, env=env, cwd=REPO_ROOT)


@pytest.mark.skipif(sys.platform == "win32", reason="runs a bash script with a fake #!/bin/bash interpreter")
def test_mlx_script_one_sft_file_errors_and_dry_run_ok(tmp_path: Path) -> None:
    data = tmp_path / "d"
    data.mkdir()
    (data / "train.jsonl").write_text('{"messages": []}\n', encoding="utf-8")
    proc = _run_mlx(data)
    assert proc.returncode != 0
    assert "하나만" in proc.stderr
    assert not (tmp_path / "calls.log").exists() or "posttrain_data" not in (tmp_path / "calls.log").read_text()
    assert (data / "train.jsonl").read_text(encoding="utf-8") == '{"messages": []}\n'
    dry = subprocess.run(["bash", str(REPO_ROOT / "scripts" / "finetune_mlx_mac.sh"), "--dry-run"],
                         capture_output=True, text=True, cwd=REPO_ROOT)
    assert dry.returncode == 0 and "DRY_RUN_OK=1" in dry.stdout


def test_notebook_cell_has_conditional_data_dir() -> None:
    nb = json.loads((REPO_ROOT / "colab" / "MiniBrain_Step5_Colab.ipynb").read_text(encoding="utf-8"))
    src = "".join(nb["cells"][4]["source"])
    assert "USER_DATA_DIR =" in src
    assert '"train.jsonl").is_file()' in src
    assert '["--data-dir", USER_DATA_DIR]' in src and "+ data_args" in src


@pytest.mark.skipif(sys.platform == "win32", reason="runs bash scripts")
def test_mlx_vault_flag_and_serve_mlx_peer_dry_run(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    vault.mkdir()
    _note(vault, "memo.md", "개인 노트 내용입니다. 파인튜닝 테스트용 문장입니다.")

    dry = subprocess.run(
        ["bash", str(REPO_ROOT / "scripts" / "finetune_mlx_mac.sh"), "--vault", str(vault), "--dry-run"],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )
    assert dry.returncode == 0
    assert "DRY_RUN_OK=1" in dry.stdout
    assert "--mode" in dry.stdout and "local-md" in dry.stdout
    assert str(vault) in dry.stdout
    assert "my_vault_sft" in dry.stdout

    srv = subprocess.run(
        ["bash", str(REPO_ROOT / "scripts" / "serve_mlx_peer.sh"), "--port", "11435", "--dry-run"],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )
    assert srv.returncode == 0
    assert "DRY_RUN_OK=1" in srv.stdout
    assert "http://127.0.0.1:11435/v1/chat/completions" in srv.stdout
    assert "mlx_lm.server" in srv.stdout
