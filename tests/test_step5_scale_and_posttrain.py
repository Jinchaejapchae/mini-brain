"""Step 5 tests: BPE cache, large-corpus prep, AMP/resume, SFT masking, GRPO/RLVR, and Colab/MLX contracts."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
import torch

from minibrain.bpe import ByteBPETokenizer
from minibrain.data_prep import prepare_dataset
from minibrain.grpo_torch import compute_group_advantages, schulman_kl_penalty
from minibrain.posttrain_data import (
    DEFAULT_SYSTEM_PROMPT,
    export_local_md_sft,
    format_chat_prompt,
    generate_reasoning_dataset,
    score_reasoning_response,
    write_posttrain_jsonl,
)
from minibrain.sft_torch import encode_sft_example
from minibrain.train_torch import resolve_amp_dtype

REPO_ROOT = Path(__file__).resolve().parents[1]


def _extract_val(stdout: str, key: str) -> str:
    for ln in stdout.splitlines():
        if ln.startswith(f"{key}="):
            return ln.split("=", 1)[1].strip()
    raise AssertionError(f"Missing {key} in stdout:\n{stdout}")


def test_bpe_chunk_cache_matches_uncached_exactly() -> None:
    corpus = ("한국어 트랜스포머 학습과 CUDA Colab scale-up 테스트 123\n" * 6).strip()
    tok_cached = ByteBPETokenizer.train(corpus, vocab_size=340, min_freq=2)
    tok_fresh = ByteBPETokenizer.from_dict(tok_cached.to_dict())

    probe = "한국어 트랜스포머 학습과 CUDA Colab scale-up 테스트! 미등록 한자 漢字 🚀"
    first = tok_cached.encode(probe, add_bos=True, add_eos=True)
    second = tok_cached.encode(probe, add_bos=True, add_eos=True)
    assert len(tok_cached._encode_cache) > 0
    assert first == second

    tok_fresh._encode_cache.clear()
    uncached = tok_fresh.encode(probe, add_bos=True, add_eos=True)
    assert first == uncached
    assert tok_cached.decode(first) == probe


def test_data_prep_bpe_sample_bytes_and_code_dataset(tmp_path: Path) -> None:
    src = tmp_path / "code_src"
    (src / "pkg").mkdir(parents=True)
    (src / ".git").mkdir()
    (src / "__pycache__").mkdir()
    (src / ".hidden").mkdir()

    for i in range(10):
        (src / "pkg" / f"mod_{i}.py").write_text(
            f"def step_{i}(x: int) -> int:\n    return x + {i}\n",
            encoding="utf-8",
        )
    (src / "README.md").write_text(
        "# 코드 말뭉치\n바닥부터 구현한 BPE 토크나이저와 모델 테스트 문서입니다.\n",
        encoding="utf-8",
    )
    (src / ".git" / "ignored.py").write_text("IGNORED_GIT_MARKER = True\n", encoding="utf-8")
    (src / "__pycache__" / "skip.py").write_text("IGNORED_PYCACHE_MARKER = True\n", encoding="utf-8")
    (src / ".hidden" / "skip.py").write_text("IGNORED_HIDDEN_MARKER = True\n", encoding="utf-8")

    out_dir = tmp_path / "code_cache"
    info = prepare_dataset(
        out_dir=out_dir,
        dataset="code",
        corpus=src,
        vocab_size=320,
        bpe_sample_bytes=180,
        seed=42,
    )
    assert info["dataset"] == "code"
    assert info["bpe_sample_bytes"] == 180
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["bpe_sample_bytes"] == 180
    raw = (out_dir / "raw_corpus.txt").read_text(encoding="utf-8")
    assert "IGNORED_GIT_MARKER" not in raw
    assert "IGNORED_PYCACHE_MARKER" not in raw
    assert "IGNORED_HIDDEN_MARKER" not in raw
    assert info["train_tokens"] > 20 and info["val_tokens"] > 5


@pytest.mark.parametrize("optim_name", ["adamw", "muon", "adafactor"])
def test_train_torch_amp_helper_and_resume_atomic_checkpoints(
    tmp_path: Path, optim_name: str
) -> None:
    assert resolve_amp_dtype("none", torch.device("cpu")) == (None, False)
    assert resolve_amp_dtype("auto", torch.device("cpu")) == (None, False)
    # bf16/fp16 autocast only on CUDA/MPS; on CPU they fall back to fp32 with a NOTE
    assert resolve_amp_dtype("bf16", torch.device("cpu")) == (None, False)
    assert resolve_amp_dtype("fp16", torch.device("cpu")) == (None, False)

    ckpt = tmp_path / f"{optim_name}_ckpt.pt"
    best_ckpt = tmp_path / f"{optim_name}_ckpt.best.pt"

    p1 = subprocess.run(
        [
            sys.executable,
            "-m",
            "minibrain.train_torch",
            "--preset",
            "micro",
            "--optim",
            optim_name,
            "--steps",
            "10",
            "--batch-size",
            "4",
            "--samples",
            "0",
            "--save",
            str(ckpt),
            "--save-every",
            "5",
            "--eval-every",
            "5",
            "--max-val-tokens",
            "256",
        ],
        cwd=tempfile.gettempdir(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p1.returncode == 0, p1.stderr
    assert ckpt.is_file()
    assert best_ckpt.is_file()
    assert int(_extract_val(p1.stdout, "STEPS_RUN")) == 10
    assert int(_extract_val(p1.stdout, "TOTAL_STEPS")) == 10

    loaded = torch.load(ckpt, map_location="cpu", weights_only=True)
    assert "optimizer" in loaded
    assert loaded["train_state"]["step_idx"] == 10

    p2 = subprocess.run(
        [
            sys.executable,
            "-m",
            "minibrain.train_torch",
            "--load",
            str(ckpt),
            "--resume",
            "--optim",
            optim_name,
            "--steps",
            "20",
            "--batch-size",
            "4",
            "--samples",
            "0",
        ],
        cwd=tempfile.gettempdir(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p2.returncode == 0, p2.stderr
    assert int(_extract_val(p2.stdout, "STEPS_RUN")) == 10
    assert int(_extract_val(p2.stdout, "TOTAL_STEPS")) == 20


def test_posttrain_data_rewards_and_secret_filter(tmp_path: Path) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, minibrain.posttrain_data; assert 'torch' not in sys.modules",
        ],
        cwd=tempfile.gettempdir(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    r1 = generate_reasoning_dataset(n_examples=24, seed=42)
    r2 = generate_reasoning_dataset(n_examples=24, seed=42)
    assert r1 == r2

    jsonl_dir = tmp_path / "posttrain"
    info = write_posttrain_jsonl(out_dir=jsonl_dir, n_examples=24, seed=42)
    assert info["train_examples"] + info["valid_examples"] == 24
    for fname in ("train.jsonl", "valid.jsonl", "grpo_train.jsonl", "grpo_valid.jsonl"):
        assert (jsonl_dir / fname).is_file()

    exact = score_reasoning_response("<think>풀이 과정입니다.</think>\n<answer>1,500원</answer>", "1500")
    assert exact["format"] == pytest.approx(0.5)
    assert exact["correctness"] == pytest.approx(1.0)
    assert exact["style"] == pytest.approx(0.15)
    assert exact["total"] == pytest.approx(1.65)

    fallback = score_reasoning_response("계산 결과는 1500입니다", "1500")
    assert fallback["correctness"] == pytest.approx(0.2)

    wrong_tag = score_reasoning_response("<think>1500이지만</think><answer>999</answer>", "1500")
    assert wrong_tag["correctness"] == pytest.approx(0.0)

    slop = score_reasoning_response("기쁜 소식을 전합니다! <think>풀이</think><answer>1500</answer>", "1500")
    assert slop["format"] == pytest.approx(0.25)
    assert slop["style"] == pytest.approx(0.0)

    notes_dir = tmp_path / "vault_notes"
    notes_dir.mkdir()
    (notes_dir / "note.md").write_text(
        "# 노트\n"
        "## 개요\n"
        "로컬 추론 모델은 맥북 16GB 메모리에서 Q4_K_M 양자화로 빠르게 동작합니다.\n"
        "## API 키 메모\n"
        "테스트용 OPENAI_KEY=sk-testSecretKey1234567890abcdef 보관 금지 예시입니다.\n"
        "## 깃허브 토큰 메모\n"
        "ghp_abcdefghijklmnopqrstuvwxyz123456 같은 토큰은 반드시 제외되어야 합니다.\n",
        encoding="utf-8",
    )
    export_dir = tmp_path / "md_export"
    md_info = export_local_md_sft(source_dir=notes_dir, out_dir=export_dir, seed=42)
    assert md_info["skipped_secret_sections"] >= 2
    exported_txt = (export_dir / "train.jsonl").read_text(encoding="utf-8") + (export_dir / "valid.jsonl").read_text(
        encoding="utf-8"
    )
    assert "sk-testSecretKey1234567890abcdef" not in exported_txt
    assert "ghp_abcdefghijklmnopqrstuvwxyz123456" not in exported_txt
    assert "Q4_K_M" in exported_txt


def test_sft_torch_assistant_only_masking_and_cli(tmp_path: Path) -> None:
    user_q = "토큰 10개씩 3스텝 합은?"
    asst_a = "<think>10×3=30</think>\n<answer>30</answer>"
    corpus = format_chat_prompt(user_q, DEFAULT_SYSTEM_PROMPT) + asst_a
    tok = ByteBPETokenizer.train(corpus * 4, vocab_size=320)

    prompt_ids = tok.encode(format_chat_prompt(user_q, DEFAULT_SYSTEM_PROMPT), add_bos=True, add_eos=False)
    resp_ids = tok.encode(asst_a + "<|im_end|>", add_bos=False, add_eos=True)
    x_full, y_full = encode_sft_example(tok, user_q, asst_a, block_size=512)
    mask_prefix = len(prompt_ids) - 1
    assert mask_prefix > 0
    assert set(y_full[:mask_prefix]) == {-100}
    assert y_full[mask_prefix:] == resp_ids
    assert len(x_full) == len(y_full) <= 512

    x_trunc, y_trunc = encode_sft_example(tok, user_q, asst_a, block_size=64)
    assert len(x_trunc) == len(y_trunc) == 64
    unmasked = [tid for tid in y_trunc if tid != -100]
    assert unmasked == resp_ids
    assert set(y_trunc[: 64 - len(unmasked)]) == {-100}

    long_resp = "<think>" + ("단계 " * 12) + "</think>\n<answer>30</answer>"
    x_long, y_long = encode_sft_example(tok, user_q, long_resp, block_size=64)
    assert len(x_long) == len(y_long) == 64
    unmasked_long = [tid for tid in y_long if tid != -100]
    assert len(unmasked_long) >= 64 // 3
    assert set(y_long[: 64 - len(unmasked_long)]) == {-100}
    assert all(tid >= 0 for tid in unmasked_long)

    sft_ckpt = tmp_path / "sft_micro.pt"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "minibrain.sft_torch",
            "--preset",
            "micro",
            "--n-examples",
            "32",
            "--steps",
            "25",
            "--batch-size",
            "4",
            "--samples",
            "0",
            "--save",
            str(sft_ckpt),
        ],
        cwd=tempfile.gettempdir(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    init_loss = float(_extract_val(proc.stdout, "SFT_INIT_VAL_LOSS"))
    final_loss = float(_extract_val(proc.stdout, "SFT_FINAL_VAL_LOSS"))
    assert final_loss < init_loss
    assert sft_ckpt.is_file()
    loaded = torch.load(sft_ckpt, map_location="cpu", weights_only=True)
    assert loaded["train_state"]["stage"] == "sft"


def test_grpo_torch_advantages_kl_and_e2e_cli(tmp_path: Path) -> None:
    adv = compute_group_advantages([1.0, 2.0, 3.0])
    assert sum(adv) == pytest.approx(0.0, abs=1e-6)
    assert adv[0] < 0.0 < adv[2]

    zero_adv = compute_group_advantages([1.5, 1.5, 1.5])
    assert zero_adv == [0.0, 0.0, 0.0]

    lp_ref = torch.tensor([[-1.2, -0.5, -2.0]])
    kl_zero = schulman_kl_penalty(lp_ref, lp_ref)
    assert float(kl_zero.abs().max().item()) < 1e-7

    lp_div = torch.tensor([[-0.6, -1.1, -1.3]])
    kl_pos = schulman_kl_penalty(lp_div, lp_ref)
    assert bool((kl_pos > 0.0).all().item())

    grpo_ckpt = tmp_path / "grpo_micro.pt"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "minibrain.grpo_torch",
            "--preset",
            "micro",
            "--n-examples",
            "16",
            "--steps",
            "3",
            "--group-size",
            "2",
            "--ppo-epochs",
            "2",
            "--max-new-tokens",
            "16",
            "--save",
            str(grpo_ckpt),
        ],
        cwd=tempfile.gettempdir(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    mean_kl = float(_extract_val(proc.stdout, "GRPO_MEAN_KL"))
    assert mean_kl >= 0.0
    assert grpo_ckpt.is_file()
    loaded = torch.load(grpo_ckpt, map_location="cpu", weights_only=True)
    assert loaded["train_state"]["stage"] == "grpo"


def test_colab_scripts_notebook_and_mlx_script_contracts(tmp_path: Path) -> None:
    sys.path.insert(0, str(REPO_ROOT / "colab"))
    try:
        from finetune_grpo_gguf_colab import resolve_finetune_target
        from pretrain_colab import resolve_attn_for_tier
    finally:
        sys.path.pop(0)

    assert resolve_attn_for_tier("auto", "T4_16GB") == "gqa"
    assert resolve_attn_for_tier("auto", "A100_40GB+") == "hybrid"
    assert resolve_attn_for_tier("hybrid", "T4_16GB") == "hybrid"

    t4_cfg = resolve_finetune_target("auto", 14.56, False)
    assert t4_cfg["base_model"] == "unsloth/Qwen2.5-3B-Instruct"
    assert t4_cfg["sft_steps"] == 40
    assert t4_cfg["grpo_steps"] == 20
    assert t4_cfg["max_seq_length"] == 1024

    l4_cfg = resolve_finetune_target("auto", 22.5, True)
    assert l4_cfg["base_model"] == "unsloth/Qwen3.5-4B"
    assert l4_cfg["sft_steps"] == 80
    assert l4_cfg["grpo_steps"] == 40

    pretrain_py = REPO_ROOT / "colab" / "pretrain_colab.py"
    p_pre = subprocess.run(
        [
            sys.executable,
            str(pretrain_py),
            "--dry-run",
            "--drive-dir",
            str(tmp_path / "drive_pretrain"),
        ],
        cwd=tempfile.gettempdir(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_pre.returncode == 0, p_pre.stderr
    assert _extract_val(p_pre.stdout, "PRETRAIN_DRY_RUN_OK") == "1"
    plan = json.loads(_extract_val(p_pre.stdout, "PRETRAIN_PLAN_JSON"))
    assert "prep_cmd" in plan and "train_cmd" in plan
    assert plan["attn"] == "gqa"

    ft_py = REPO_ROOT / "colab" / "finetune_grpo_gguf_colab.py"
    ft_src = ft_py.read_text(encoding="utf-8")
    assert ft_src.index("from unsloth import FastLanguageModel") < ft_src.index("import transformers")

    p_ft = subprocess.run(
        [
            sys.executable,
            str(ft_py),
            "--dry-run",
            "--out-dir",
            str(tmp_path / "ft_out"),
        ],
        cwd=tempfile.gettempdir(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_ft.returncode == 0, p_ft.stderr
    assert _extract_val(p_ft.stdout, "DRY_RUN_OK") == "1"
    assert _extract_val(p_ft.stdout, "BASE_MODEL") == "unsloth/Qwen3.5-4B"
    assert _extract_val(p_ft.stdout, "EXPORT_QUANT") == "q4_k_m"
    assert _extract_val(p_ft.stdout, "REWARD_FUNCS") == "3"

    nb_path = REPO_ROOT / "colab" / "MiniBrain_Step5_Colab.ipynb"
    nb_raw = nb_path.read_text(encoding="utf-8")
    nb = json.loads(nb_raw)
    nb_code = "\n".join("".join(c["source"]) for c in nb["cells"])
    # clone is anonymous-first and token-optional; the repo URL is one easy-to-edit variable
    assert 'REPO_URL = "https://github.com/Jinchaejapchae/mini-brain.git"' in nb_code
    anon_at = nb_code.index('["git", "clone", REPO_URL')
    token_at = nb_code.index('"https://x-access-token@" + REPO_URL.strip()[len("https://"):]')
    assert anon_at < token_at, "anonymous clone must be tried before the token"
    assert "if rc != 0 and gh_token and url_ok:" in nb_code, "token is used only when the anonymous clone failed and a token exists"
    assert "github.com/x-access-token@" not in nb_code
    # token is read lazily (only after the anonymous clone failed) and only for a plain https:// REPO_URL
    assert "def get_gh_token" in nb_code and nb_code.index("def get_gh_token") < anon_at
    assert nb_code.index("gh_token = get_gh_token() if rc != 0 else None") > anon_at
    assert 'parts.scheme == "https" and "@" not in parts.netloc' in nb_code
    # a CPU-only runtime has no nvidia-smi: must not crash
    assert 'if shutil.which("nvidia-smi"):' in nb_code
    assert 'run_live(["nvidia-smi"], check=False)\nrun' not in nb_code
    assert "drive_repo" in nb_code, "Drive-folder fallback is kept"
    assert "GIT_TERMINAL_PROMPT" in nb_code
    for ln in nb_code.splitlines():  # the token (and the URL built from it) is never printed
        assert not ("print(" in ln and ("gh_token" in ln or "token_url" in ln)), ln
    assert "run_live" in nb_code
    assert "PYTHONUNBUFFERED" in nb_code
    assert "flush=True" in nb_code
    assert "getincrementaldecoder" in nb_code
    assert "os.read" in nb_code
    assert '"--base-model", "auto"' in nb_code
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) == 5
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            lines = [
                ln
                for ln in "".join(cell["source"]).splitlines()
                if not ln.lstrip().startswith(("!", "%"))
            ]
            ast.parse("\n".join(lines), filename=f"notebook_cell_{idx}")

    if sys.platform != "win32":  # the Mac fine-tune helper is a bash script
        mlx_sh = REPO_ROOT / "scripts" / "finetune_mlx_mac.sh"
        p_sh_syntax = subprocess.run(["bash", "-n", str(mlx_sh)], capture_output=True, text=True, check=False)
        assert p_sh_syntax.returncode == 0, p_sh_syntax.stderr

        p_sh_dry = subprocess.run(
            ["bash", str(mlx_sh), "--dry-run", "--install-qwen-app"],
            cwd=tempfile.gettempdir(),
            capture_output=True,
            text=True,
            check=False,
        )
        assert p_sh_dry.returncode == 0, p_sh_dry.stderr
        assert _extract_val(p_sh_dry.stdout, "DRY_RUN_OK") == "1"
