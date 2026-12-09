# MiniBrain — Step 2 현대식 미니 LLM (PyTorch + Apple MLX)

바닥부터 **Byte-Level BPE 토크나이저**와 현대 트랜스포머 구성 요소(`RMSNorm`, `RoPE`, `SwiGLU`, `GQA`, `Muon`)를 직접 조립해 `VAL_BPB`(Bits Per Byte)로 비교 실험하는 저장소입니다.

## 아키텍처 구성

| 파일 | 역할 |
|---|---|
| `src/minibrain/bpe.py` | 순수 Python stdlib Byte-Level BPE 토크나이저 (UTF-8 무손실, `VAL_BPB` 바이트 계산) |
| `src/minibrain/config.py` | `micro` · `nano` · `small` · `base` 프리셋 및 구조 토글 설정 |
| `src/minibrain/model_torch.py` | PyTorch `ModernGPT` (`RMSNorm`/`LayerNorm`, `RoPE`/Learned, `GQA`/`MHA`, `SwiGLU`/`ReLU`) |
| `src/minibrain/optim_torch.py` | `AdamW` + 5-step Newton-Schulz 직교화 하이브리드 `MuonAdamW` + 코사인 스케줄 |
| `src/minibrain/train_torch.py` | CUDA · Apple MPS · CPU 자동 감지 학습·검증(`VAL_BPB`)·생성 CLI |
| `src/minibrain/model_mlx.py` | Apple Silicon 네이티브 MLX `MLXModernGPT` 대칭 구현 |
| `src/minibrain/train_mlx.py` | 맥북 Air M4 네이티브 MLX 학습·검증 CLI |
| `src/minibrain/ablate.py` | 동일 시드·스텝 기준 Legacy GPT vs Modern AdamW vs Modern Muon 공정 A/B 비교 |

## 맥북 설치 및 실행

최초 1회 가상환경 및 PyTorch/Apple MLX 설치:
```zsh
bash setup_mac.sh
```

Apple Silicon MLX 네이티브 학습 (맥북 고속 모드):
```zsh
.venv/bin/python -m minibrain.train_mlx --preset nano --steps 200 --seed 42
```

PyTorch MPS 학습 (현대 구조 + Muon):
```zsh
.venv/bin/python -m minibrain.train_torch --preset nano --optim muon --steps 200 --seed 42
```

Legacy GPT vs Modern+Muon A/B 비교 실험:
```zsh
.venv/bin/python -m minibrain.ablate --preset micro --steps 60 --seed 42
```

Colab GPU (`base` ~100M 프리셋) 학습:
```bash
python3 -m minibrain.train_torch --preset base --device cuda --optim muon --steps 1000
```

단위 테스트 실행:
```zsh
.venv/bin/pytest -q
```

## 자동 실험 루프 연동 (`experiment_loop.py`)

`Claude-config`의 잠긴 채점기 루프와 결합할 때 기준선 고정 명령:
```zsh
python3 ~/claude-config/tools/eval-runner/experiment_loop.py baseline --repo . --target src/minibrain/model_torch.py --lock tests/ --gate-cmd ".venv/bin/pytest -q" --cmd ".venv/bin/python -m minibrain.train_torch --preset micro --steps 60 --samples 0" --metric-regex "VAL_BPB=([0-9.]+)" --direction lower
```
