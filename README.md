# MiniBrain: hardware tiers, quick start

MiniBrain is a small LLM built from scratch (own tokenizer, own transformer, SFT and GRPO). One codebase, three fixed model sizes:

| Tier | For | Hardware | Model (Q4 file) | What you get |
|---|---|---|---|---|
| **low** | old phones, small laptops, no GPU | 1-2 CPU cores, 2-4 GB RAM (phone: 3-4 GB RAM, ~2 GB app limit) | `nano`, 2.0 M params (Q4_0 weights ~1.1 MB) | Trains on one core in under 1 GB (about 0.55 GB peak RSS measured with the starter corpus on Linux CPU, torch 2.15), generates several hundred tok/s on one core (see `scripts/tier_report.py`). Meant to be open source. |
| **mid** | everyday laptop or desktop | 8-16 GB RAM, 4+ cores or an Apple M chip | `small`, 26 M params (Q4_0 weights ~14 MB) | The same pipeline at 13x the size. Default size profile in the open core; trained weights and premium data are not included. |
| **high** | GPU users, Colab | CUDA GPU with 16 GB+ | `base`, 88 M params (Q4_0 weights ~47 MB) | Same as mid, sized for a GPU. Default size profile only. |

Sizes are for the tier's nominal vocabulary (low 2048, mid 8192, high 16384). With `--data-dir` the tokenizer's real vocabulary decides the model size, so a small corpus gives a smaller model; the run prints `TIER_MODEL=` (actual vocab and params) and a `TIER_NOTE=` when it differs. "Q4" figures are pure Q4_0 weight bytes (2-D tensors at 4.5 bits, norms in fp32), without GGUF metadata or a separate output tensor; exporting these models to GGUF is not implemented yet. A tier's model size is fixed. Skills are added later as data or merged LoRA weights, so a tier never gets slower. `tests/test_tier_budgets.py`
enforces this (parameters, training RAM, Q4 size, FLOPs per token, KV-cache bytes). `python scripts/tier_report.py` prints the measured table.

Licensing and the open-core plugin hook are described in [License / Open core](#license--open-core) below.

## Install (CPU only)

MiniBrain targets Linux, macOS and Windows on CPU. Linux is exercised by the test suite; **Windows is a support goal that is being checked in CI and has not been verified on real hardware yet.**

**Name note:** the `minibrain` package on PyPI is an unrelated project, not this one. For now install from the GitHub repository (clone it, then run the commands below). The distribution name may change when the product name is final (the product name lives in `src/minibrain/brand.py`).

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[torch]"      # the extra adds numpy; it sees the CPU torch above and does not replace it
```

(Building needs setuptools>=77. If you use `--no-build-isolation`, upgrade it first: `pip install -U "setuptools>=77"`.)

(macOS: plain `pip install torch` already ships the CPU/MPS build. GPU users: install the CUDA build from pytorch.org instead.)

## Quick start per tier

`--tier low|mid|high|auto` works on `train_torch`, `sft_torch` and `grpo_torch`. `auto` picks the largest tier that fits the machine and prints a `TIER=...` line with the reason.
Explicit flags (`--preset`, `--batch-size`, ...) always override the tier defaults. Without `--tier` nothing changes. The RAM pre-flight still runs on top.

```bash
# low: 1 core, under 1 GB. The tiny `starter` corpus only supports a ~1300-token vocabulary (a 1.87M-param model);
# wiki-ko (Wikipedia intro texts via the MediaWiki API) with 120 articles reaches the tier's 2048 (2.02M params, verified).
python -m minibrain.data_prep --dataset wiki-ko --out data/wiki --vocab-size 2048 --wiki-articles 120
python -m minibrain.train_torch --tier low --data-dir data/wiki --save runs/low.pt
python -m minibrain.sft_torch  --tier low --load runs/low.pt --save runs/low_sft.pt
python -m minibrain.grpo_torch --tier low --load runs/low_sft.pt --save runs/low_grpo.pt

# low, fully offline smoke test (no downloads): measured about 40-45 s on one CPU core
python -m minibrain.data_prep --dataset starter --out data/starter --vocab-size 2048
python -m minibrain.train_torch --tier low --data-dir data/starter --save runs/low_starter.pt

# mid: laptop (a vocab of 8192 needs a much larger corpus than 120 articles; check TIER_MODEL= for the real size)
python -m minibrain.data_prep --dataset wiki-ko --out data/wiki --vocab-size 8192 --wiki-articles 600
python -m minibrain.train_torch --tier mid --data-dir data/wiki --save runs/mid.pt

# high: GPU (vocab 16384)
python -m minibrain.data_prep --dataset wiki-ko --out data/wiki16k --vocab-size 16384 --wiki-articles 2000
python -m minibrain.train_torch --tier high --data-dir data/wiki16k --save runs/high.pt

# let the machine decide
python -m minibrain.tiers            # prints TIER=... and the size/budget numbers
```

Flag note: argparse accepts abbreviations, so `--ti` is ambiguous with `--time-budget`; write `--tier` in full.

System prompt option: `posttrain_data`, `sft_torch` and `grpo_torch` take `--system-prompt {default,compact,TEXT}` (default `default`). `compact` (232 bytes vs 234 for the default) is a shorter prompt for 1-4B models with ~4k context: role, system rules win, short answers, refusal format, say "needs checking" when unsure; it keeps the `<think>/<answer>` format. Only the exact names `default`/`compact` are presets (`Compact` is rejected); other text is used verbatim; empty text and text containing `<|im_start|>`/`<|im_end|>` are rejected.
`default` means different things: `posttrain_data` writes the default prompt text; `sft_torch` leaves the data's own system untouched (any other value overwrites the system of every record, `--sft-data` files included); `grpo_torch` applies it to synthetic prompts only and errors when a non-`default` value is combined with `--grpo-data`. If you SFT with `compact`, give GRPO the same option or a `grpo_*.jsonl` made with `posttrain_data --system-prompt compact`.
Existing models and data were trained with `default`; use `compact` only for new training/SFT (a train/inference prompt mismatch can hurt quality, and checkpoints do not store the system prompt).

`--kv-cache auto|on|off` (default: on under `--tier`, off otherwise) makes sampling and GRPO rollouts decode incrementally: 2x to 8x faster on one core.
In fp32 (the CPU default) all equivalence tests give identical tokens and logits within ~1e-6; in bf16/fp16 a near-tie can sample a different token.
Training is never affected.

## License / Open core

MiniBrain is released under the **Apache License 2.0** (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).

**Free and open (this repository):** the whole core (tokenizer, model, training, SFT, GRPO, tier framework, Colab scripts) and the **low** tier, which is complete and is designed to run on a CPU-only machine with 2 GB of RAM. The `mid` and `high` tiers exist here as default size profiles only (no trained weights, no premium data).

**Open core:** trained mid/high model weights, premium skills and auto-tuning can be shipped as a separate package that is not part of this repository. It plugs in through the entry-point group `minibrain.tiers` (see `src/minibrain/tiers.py`) without editing this code: it can replace the `mid` / `high` profiles, add new tiers and register extra resources. The `low` tier cannot be replaced by a plugin. There is no licence check in the core. A broken plugin is skipped with one warning and never stops the low tier.

A minimal plugin (tested against `tiers.py`). `pyproject.toml` of the plugin package:

```toml
[project]
name = "minibrain-pro"
version = "0.1.0"
# No "minibrain" dependency on purpose: install the core from the GitHub repository first
# (the PyPI project named "minibrain" is a different, unrelated package).
dependencies = []

[project.entry-points."minibrain.tiers"]
pro = "minibrain_pro:register"

[tool.setuptools]
py-modules = ["minibrain_pro"]
```

`minibrain_pro.py`:

```python
from dataclasses import replace

from minibrain.tiers import CORE_PROFILES


def register():
    mid = CORE_PROFILES["mid"]
    return {
        # a profile named "mid" or "high" replaces the core default (one TIER_OVERRIDDEN= line is printed)
        "profiles": {"mid": replace(mid, steps=4000, note="my mid profile")},
        # any object; read it back with minibrain.tiers.get_resource("example_skill_pack")
        "resources": {"example_skill_pack": {"version": 1}},
    }
```

After `pip install .` of that package, `python -m minibrain.tiers --tier mid` prints `TIER_OVERRIDDEN=mid by pro` and `python -c "from minibrain.tiers import get_resource; print(get_resource('example_skill_pack'))"` prints `{'version': 1}`. Every profile is validated (known preset/attn/mlp/norm/pos/optim/amp, positive sizes); an invalid one skips the whole plugin with a `TIER_PLUGIN_SKIPPED=` line.

## Third-party data and models

This repository ships no model weights and no third-party datasets. The built-in `starter` corpus is generated from templates written by the project. Scripts can download things at run time, and those have their own licenses:

- **Wikipedia text** (`--dataset wiki-ko` / `wiki-en`, which call `{lang}.wikipedia.org/w/api.php`, or `--dataset hf --hf-dataset wikimedia/wikipedia`) is CC BY-SA 4.0. You download it yourself; it is not redistributed here.
- **Models downloaded by the Colab scripts differ in license.** According to their model-card metadata at the time of writing (the license texts were not reviewed), Qwen3.5-4B (the default on L4/A100) and Qwen2.5-0.5B/1.5B/7B-Instruct are Apache-2.0, but **Qwen2.5-3B-Instruct, which the script selects automatically on a T4, is under the Qwen Research License (non-commercial research; commercial use may not be allowed)**. This repository's code is Apache-2.0, the models you download follow their own licenses. Check the model card before use, and again for anything you publish or sell.

Details are in [NOTICE](NOTICE). Contributing: [CONTRIBUTING.md](CONTRIBUTING.md). Security reports: [SECURITY.md](SECURITY.md).

---

# MiniBrain — 바닥부터 만드는 현대식 미니 LLM (`PyTorch` + `Apple MLX`)

바닥부터 **Byte-Level BPE 토크나이저**, 현대 트랜스포머 블록(`RMSNorm`, `RoPE`, `SwiGLU`, `GQA`, `Muon`), **바이너리 토큰 캐시(`data_prep`)**, **고정 시간 예산 학습(`--time-budget`)**, 그리고 Upstage 논문 **Solar Delta Attention (`SDA`)** · **Hybrid `SDA+GQA`** · **Top-2 MoE**를 직접 구현해 `VAL_BPB`로 실험하는 저장소입니다.

## 아키텍처 구성

| 파일 | 역할 |
|---|---|
| `src/minibrain/cli_common.py` | `torch`/`mlx` 무의존 공용 CLI 파서 및 진행률 코사인 학습률 |
| `src/minibrain/bpe.py` | 증분 페어 인덱스 기반 고속 Byte-Level BPE 토크나이저 (UTF-8 무손실) |
| `src/minibrain/data_prep.py` | `starter` / `local` / `wiki-ko`(`exintro=1&exlimit=20`) / `wiki-en` 말뭉치 수집 및 `uint32` 바이너리 캐시 |
| `src/minibrain/config.py` | `micro` · `nano` · `small` · `base` 프리셋 및 `--attn gqa\|sda\|hybrid`, `--mlp swiglu\|relu\|moe` 설정 |
| `src/minibrain/model_torch.py` | PyTorch `ModernGPT` (`GQA`, Upstage `SolarDeltaAttention`, `Hybrid`, `SwiGLU`, `Top-2 MoE`) |
| `src/minibrain/optim_torch.py` | `AdamW` + 5-step Newton-Schulz 직교화 `MuonAdamW` |
| `src/minibrain/train_torch.py` | CUDA (`bf16`/`fp16` AMP, `--compile`) · Apple MPS · CPU 학습 + `--save-every`/`--resume` |
| `src/minibrain/model_mlx.py` | Apple Silicon 네이티브 MLX `MLXModernGPT` 대칭 구현 (`GQA`, `SDA`, `Hybrid`, `MoE`) |
| `src/minibrain/train_mlx.py` | `torch` 미로딩 순수 Apple MLX 학습 + `--time-budget` + `--grad-accum` + Top-K 샘플링 |
| `src/minibrain/posttrain_data.py` | ChatML SFT/GRPO 데이터셋, 검증 가능 보상 함수(`format`/`correctness`/`concise`), 비밀필터 내보내기 |
| `src/minibrain/sft_torch.py` | 바닥부터 구현한 PyTorch SFT (응답 토큰 전용 `-100` 마스킹 손실) |
| `src/minibrain/grpo_torch.py` | 바닥부터 구현한 PyTorch GRPO/RLVR (그룹 상대 이점 + Schulman KL 패널티) |
| `colab/pretrain_colab.py` | Colab T4/L4/A100 VRAM 자동 감지 `small`/`base` GPU 사전학습 런처 |
| `colab/finetune_grpo_gguf_colab.py` | Unsloth+TRL `Qwen3.5-4B` SFT+GRPO → `Q4_K_M` `.gguf` 변환기 (`PocketPal AI`/`Qwen AI`) |
| `scripts/finetune_mlx_mac.sh` | M4 맥북 16GB 로컬 `mlx-lm` LoRA SFT + Fuse 스크립트 |
| `src/minibrain/ablate.py` | Step 2(`legacy` vs `modern`+`muon`) 및 Step 4(`GQA` vs `SDA` vs `Hybrid` vs `MoE`) A/B 비교 |
| `scripts/init_experiment.sh` | 실험 브랜치에서 잠긴 채점기(`experiment_loop.py`) 기준선을 1줄로 고정 |

## 1. 맥북 초기 설치 및 한국어 위키 캐시 생성

최초 1회 가상환경 및 PyTorch/Apple MLX 설치:
```zsh
bash ~/mini-brain/setup_mac.sh
```

한국어 위키백과 문서 수집 + 바이너리 캐시 생성 (`wiki-ko`, `vocab=2048`):
```zsh
~/mini-brain/.venv/bin/python -m minibrain.data_prep --dataset wiki-ko --out ~/mini-brain/data/wiki-ko --vocab-size 2048 --wiki-articles 120
```

스타터 코퍼스 바이너리 캐시 생성 (`vocab=1024`):
```zsh
~/mini-brain/.venv/bin/python -m minibrain.data_prep --dataset starter --out ~/mini-brain/data/starter --vocab-size 1024
```

## 2. Step 4 아키텍처 실전 비교 (`GQA` · `SDA` · `Hybrid` · `MoE`)

Apple Silicon MLX — `Solar Delta Attention` 30초 학습:
```zsh
~/mini-brain/.venv/bin/python -m minibrain.train_mlx --data-dir ~/mini-brain/data/wiki-ko --preset nano --attn sda --time-budget 30 --temp 0.5 --top-k 20
```

Apple Silicon MLX — `Hybrid (SDA + GQA)` 30초 학습:
```zsh
~/mini-brain/.venv/bin/python -m minibrain.train_mlx --data-dir ~/mini-brain/data/wiki-ko --preset nano --attn hybrid --time-budget 30 --temp 0.5 --top-k 20
```

Apple Silicon MLX — `Top-2 MoE` (전문가 4개 중 토큰당 2개 활성) 30초 학습:
```zsh
~/mini-brain/.venv/bin/python -m minibrain.train_mlx --data-dir ~/mini-brain/data/wiki-ko --preset nano --mlp moe --n-experts 4 --moe-top-k 2 --time-budget 30 --temp 0.5 --top-k 20
```

Step 4 4종 아키텍처 공정 A/B 비교 (`gqa_swiglu` · `sda_swiglu` · `hybrid_sda_gqa` · `gqa_moe`):
```zsh
~/mini-brain/.venv/bin/python -m minibrain.ablate --suite step4 --data-dir ~/mini-brain/data/wiki-ko --preset micro --steps 80 --seed 42
```

## 3. Step 5 — Colab GPU 스케일업 & SFT/GRPO 후처리·경량 배포

PyTorch SFT + GRPO 기초 체인 (로컬/Colab 공용):
```zsh
~/mini-brain/.venv/bin/python -m minibrain.sft_torch --preset micro --n-examples 80 --steps 40 --save ~/mini-brain/runs/sft_micro.pt && ~/mini-brain/.venv/bin/python -m minibrain.grpo_torch --load ~/mini-brain/runs/sft_micro.pt --steps 8 --group-size 4 --save ~/mini-brain/runs/grpo_micro.pt
```

시스템 프롬프트 선택 옵션: `posttrain_data`(데이터 생성), `sft_torch`, `grpo_torch`가 `--system-prompt {default,compact,<텍스트>}`(기본 `default`)를 받습니다. `compact`(232바이트)는 기본 프롬프트(234바이트)보다 짧은 1~4B·4k 컨텍스트 모델용으로, 역할·규칙 우선·짧은 답·거절 형식·모르면 확인을 담고 `<think>/<answer>` 형식은 유지합니다. 프리셋 이름은 정확히 `default`/`compact`만 인정하고(`Compact` 등은 거부), 그 외 문자열은 그대로 쓰며 빈 값과 `<|im_start|>`/`<|im_end|>` 포함 텍스트는 거부합니다.
`default`의 뜻은 도구마다 다릅니다: `posttrain_data`는 기본 프롬프트 텍스트를 기록하고, `sft_torch`는 데이터의 system을 그대로 둡니다(`default`가 아니면 `--sft-data` 파일 포함 모든 레코드의 system을 덮어씀). `grpo_torch`는 `--grpo-data` 없이 합성 프롬프트를 쓸 때만 적용되며 `default` 이외 값을 `--grpo-data`와 함께 쓰면 오류입니다. `compact`로 SFT 했다면 GRPO에도 같은 옵션을 주거나 `posttrain_data --system-prompt compact`로 만든 `grpo_*.jsonl`을 `--grpo-data`로 쓰세요.
기존 모델·데이터는 모두 `default`로 학습됐으니 `compact`는 새로 학습/SFT 할 때만 쓰세요(학습과 추론의 시스템 프롬프트가 다르면 품질이 떨어질 수 있고, 체크포인트에는 시스템 프롬프트가 저장되지 않습니다).

M4 맥북 16GB 로컬 `mlx-lm` LoRA SFT + Fuse (`--dry-run`으로 명령 먼저 확인):
```zsh
bash ~/mini-brain/scripts/finetune_mlx_mac.sh --dry-run
```

Google Colab 실전 스케일업·GGUF 내보내기: `colab/MiniBrain_Step5_Colab.ipynb` 파일을 Colab에 업로드해 GPU 런타임에서 실행하세요 (`pretrain_colab.py` + `finetune_grpo_gguf_colab.py` 포함).

## 4. 자동 탐색 루프 & 단위 테스트

실험 브랜치에서 기준선(`VAL_BPB`) 잠금 (채점기 `experiment_loop.py`는 이 저장소에 포함되어 있지 않으므로 직접 경로를 지정하거나 환경변수 `MINIBRAIN_EXPERIMENT_LOOP`를 설정하세요):
```zsh
git -C ~/mini-brain checkout -b exp/tune-sda && bash ~/mini-brain/scripts/init_experiment.sh --experiment-loop /path/to/experiment_loop.py --backend mlx --preset nano --time-budget 30 --data-dir data/starter
```

단위 테스트 실행:
```zsh
~/mini-brain/.venv/bin/pytest -q ~/mini-brain/tests
```

다른 체크아웃이 editable로 설치돼 있으면 엉뚱한 소스가 import될 수 있으니 `PYTHONPATH=src python -m pytest -q`로 실행하거나 새 가상환경에서 이 체크아웃을 `pip install -e .` 하세요.

## 5. 라이선스

Apache License 2.0 (`LICENSE`, `NOTICE`). 코어와 low 티어는 무료·공개이며, mid/high 학습 가중치·프리미엄 스킬·자동 튜닝은 별도 패키지가 `minibrain.tiers` 엔트리포인트로 붙을 수 있습니다(위 영문 "License / Open core" 참조). Wikipedia 등 학습 데이터와 Qwen 모델은 각자의 라이선스를 따르며 이 저장소에 포함되지 않습니다.
