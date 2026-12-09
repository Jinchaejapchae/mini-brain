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

M4 맥북 16GB 로컬 `mlx-lm` LoRA SFT + Fuse (`--dry-run`으로 명령 먼저 확인):
```zsh
bash ~/mini-brain/scripts/finetune_mlx_mac.sh --dry-run
```

Google Colab 실전 스케일업·GGUF 내보내기: `colab/MiniBrain_Step5_Colab.ipynb` 파일을 Colab에 업로드해 GPU 런타임에서 실행하세요 (`pretrain_colab.py` + `finetune_grpo_gguf_colab.py` 포함).

## 4. 자동 탐색 루프 & 단위 테스트

실험 브랜치에서 기준선(`VAL_BPB`) 잠금:
```zsh
git -C ~/mini-brain checkout -b exp/tune-sda && bash ~/mini-brain/scripts/init_experiment.sh --backend mlx --preset nano --time-budget 30 --data-dir data/starter
```

단위 테스트 실행:
```zsh
~/mini-brain/.venv/bin/pytest -q ~/mini-brain/tests
```
