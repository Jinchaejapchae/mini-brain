# MiniBrain — Step 2~3 현대식 미니 LLM + 데이터 캐시 + 자동 탐색 루프

바닥부터 **Byte-Level BPE 토크나이저**, 현대 트랜스포머 블록(`RMSNorm`, `RoPE`, `SwiGLU`, `GQA`, `Muon`), **바이너리 토큰 캐시(`data_prep`)**, **고정 시간 예산 학습(`--time-budget`)**을 결합해 `VAL_BPB`(Bits Per Byte)를 체계적으로 깎아 나가는 저장소입니다.

## 아키텍처 구성

| 파일 | 역할 |
|---|---|
| `src/minibrain/cli_common.py` | `torch`/`mlx` 무의존 공용 CLI 파서 및 진행률 기반 코사인 학습률 |
| `src/minibrain/bpe.py` | 증분 페어 인덱스 기반 고속 Byte-Level BPE 토크나이저 (UTF-8 무손실) |
| `src/minibrain/data_prep.py` | `starter` / `local` / `wiki-ko` / `wiki-en` 말뭉치 수집 및 `uint32` 바이너리 캐시 |
| `src/minibrain/config.py` | `micro` · `nano` · `small` · `base` 프리셋 및 구조 토글 |
| `src/minibrain/model_torch.py` | PyTorch `ModernGPT` (`RMSNorm`/`LayerNorm`, `RoPE`/Learned, `GQA`/`MHA`, `SwiGLU`/`ReLU`) |
| `src/minibrain/optim_torch.py` | `AdamW` + 5-step Newton-Schulz 직교화 `MuonAdamW` |
| `src/minibrain/train_torch.py` | CUDA · Apple MPS · CPU 자동 감지 + 시간 예산 + Gradient Accumulation |
| `src/minibrain/model_mlx.py` | Apple Silicon 네이티브 MLX `MLXModernGPT` 대칭 구현 |
| `src/minibrain/train_mlx.py` | `torch` import 없는 순수 Apple MLX 학습 + `--time-budget` + `--grad-accum` + Top-K 샘플링 |
| `src/minibrain/ablate.py` | 공용 캐시 기반 Legacy GPT vs Modern AdamW vs Modern Muon 공정 비교 |
| `scripts/init_experiment.sh` | 실험 브랜치에서 잠긴 채점기(`experiment_loop.py`) 기준선을 1줄로 고정 |

## 1. 맥북 초기 설치 및 데이터 캐시 생성

최초 1회 가상환경 및 PyTorch/Apple MLX 설치:
```zsh
bash ~/mini-brain/setup_mac.sh
```

스타터 코퍼스 바이너리 캐시 생성 (`vocab=1024`):
```zsh
~/mini-brain/.venv/bin/python -m minibrain.data_prep --dataset starter --out ~/mini-brain/data/starter --vocab-size 1024
```

한국어 위키백과 랜덤 문서 다운로드 + 바이너리 캐시 생성:
```zsh
~/mini-brain/.venv/bin/python -m minibrain.data_prep --dataset wiki-ko --out ~/mini-brain/data/wiki-ko --vocab-size 2048 --wiki-articles 80
```

## 2. 고정 시간 예산 학습 (`--time-budget`)

Apple Silicon 네이티브 MLX 30초 고정 학습 (순수 MLX, PyTorch 경고 없음):
```zsh
~/mini-brain/.venv/bin/python -m minibrain.train_mlx --data-dir ~/mini-brain/data/starter --preset nano --time-budget 30 --temp 0.5 --top-k 20
```

PyTorch MPS + Muon + Gradient Accumulation 학습:
```zsh
~/mini-brain/.venv/bin/python -m minibrain.train_torch --data-dir ~/mini-brain/data/starter --preset nano --optim muon --time-budget 30 --grad-accum 2
```

Legacy GPT vs Modern+Muon A/B 비교 실험:
```zsh
~/mini-brain/.venv/bin/python -m minibrain.ablate --data-dir ~/mini-brain/data/starter --preset micro --time-budget 10 --seed 42
```

Colab GPU (`base` ~100M 프리셋) 학습:
```bash
python3 -m minibrain.train_torch --data-dir data/wiki-ko --preset base --device cuda --optim muon --time-budget 300
```

## 3. 자동 탐색 루프 (`autoresearch`) 시작

실험 브랜치 생성 후 기준선(`VAL_BPB`) 잠금:
```zsh
git -C ~/mini-brain checkout -b exp/tune-attention && bash ~/mini-brain/scripts/init_experiment.sh --backend mlx --preset nano --time-budget 30 --data-dir data/starter
```

가설 1개 수정 뒤 자동 `KEEP` / `REVERT` 판정:
```zsh
python3 ~/claude-config/tools/eval-runner/experiment_loop.py eval-step --repo ~/mini-brain --hypothesis "tune rope theta or block config"
```

단위 테스트 실행:
```zsh
~/mini-brain/.venv/bin/pytest -q ~/mini-brain/tests
```
