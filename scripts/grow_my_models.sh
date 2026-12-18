#!/usr/bin/env bash
# CWD-independent Self-Growing Model Trainer:
# Feeds collected teacher-agent replies (`data/distill/collected.jsonl`) + optional vault notes
# into your own local models:
#   --target mlx  : fine-tune @my-mlx (Apple Silicon MLX LoRA)
#   --target mid  : fine-tune 100% self-trained MiniBrain 26M + GGUF export, into a PERSONAL copy
#   --target both : grow BOTH models in one command
#
# Model principle (decided 2026-12-19): the model that is sold is our own model trained only on our own
# data. Teacher-agent replies (@claude, @ollama/Qwen, ...) may grow a personal, local-only copy, never the
# base checkpoint. So Track A reads the base `runs/mid_ko_chat.pt` (or the personal copy when it already
# exists) and always writes `runs/mid_ko_chat_personal.pt` + `runs/mid_ko_chat_personal_q8.gguf`; the base
# checkpoint is never overwritten. Records holding a secret, an e-mail address or a phone number are dropped
# again here, so files collected before the filter was widened are cleaned too.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

TARGET="both"
DISTILL_FILE="$REPO_ROOT/data/distill/collected.jsonl"
VAULT_DIR=""
OUT_DATA_DIR="$REPO_ROOT/data/distill_sft"
MID_CKPT="$REPO_ROOT/runs/mid_ko_chat.pt"
MID_OUT="$REPO_ROOT/runs/mid_ko_chat_personal.pt"
MID_GGUF="$REPO_ROOT/runs/mid_ko_chat_personal_q8.gguf"
MID_STEPS=40
MLX_ITERS=120
MIN_SAMPLES=20
INCLUDE_VAULT_SFT=0
FORCE=0
DRY_RUN=0

while [ $# -gt 0 ]; do
  case "$1" in
    --target) TARGET="${2:-}"; shift 2 ;;
    --distill) DISTILL_FILE="${2:-}"; shift 2 ;;
    --vault) VAULT_DIR="${2:-}"; shift 2 ;;
    --out-data) OUT_DATA_DIR="${2:-}"; shift 2 ;;
    --mid-ckpt) MID_CKPT="${2:-}"; shift 2 ;;
    --mid-out) MID_OUT="${2:-}"; shift 2 ;;
    --mid-gguf) MID_GGUF="${2:-}"; shift 2 ;;
    --mid-steps) MID_STEPS="${2:-}"; shift 2 ;;
    --mlx-iters) MLX_ITERS="${2:-}"; shift 2 ;;
    --min-samples) MIN_SAMPLES="${2:-}"; shift 2 ;;
    --include-vault-sft) INCLUDE_VAULT_SFT=1; shift 1 ;;
    --force) FORCE=1; shift 1 ;;
    --dry-run) DRY_RUN=1; shift 1 ;;
    -h|--help)
      echo "Usage: $0 [--target mlx|mid|both] [--distill FILE] [--vault DIR] [--include-vault-sft] [--mid-ckpt BASE.pt] [--mid-out PERSONAL.pt] [--mid-gguf PERSONAL.gguf] [--min-samples 20] [--mid-steps 40] [--mlx-iters 120] [--force] [--dry-run]"
      exit 0
      ;;
    *) echo "[오류] 알 수 없는 옵션: $1" >&2; exit 1 ;;
  esac
done

case "$TARGET" in
  mlx|mid|both) ;;
  *) echo "[오류] --target 은 mlx, mid, both 중 하나여야 합니다: $TARGET" >&2; exit 1 ;;
esac

PY_BIN="python3"
if [ -x "$REPO_ROOT/.venv/bin/python" ]; then
  PY_BIN="$REPO_ROOT/.venv/bin/python"
fi
if [ -n "${MINIBRAIN_PY_BIN:-}" ]; then
  PY_BIN="$MINIBRAIN_PY_BIN"
fi

if [ "$DRY_RUN" -eq 1 ]; then
  echo "DRY_RUN_OK=1"
  echo "TARGET=$TARGET"
  echo "DISTILL_FILE=$DISTILL_FILE"
  echo "OUT_DATA_DIR=$OUT_DATA_DIR"
  echo "MID_CKPT=$MID_CKPT"
  echo "MID_OUT=$MID_OUT"
  echo "MID_GGUF=$MID_GGUF"
  exit 0
fi

if [ ! -s "$DISTILL_FILE" ]; then
  echo "[안내] 아직 수집된 증류 학습 데이터가 없습니다: $DISTILL_FILE" >&2
  echo "MiniBrain Chat에서 @claude / @ollama / @ollama-reason 등과 대화하면 자동으로 쌓입니다." >&2
  exit 2
fi

mkdir -p "$OUT_DATA_DIR"

# Optional: also export vault notes and merge with collected teacher replies
VAULT_TMP=""
if [ -n "$VAULT_DIR" ] && [ -d "$VAULT_DIR" ]; then
  VAULT_TMP="$OUT_DATA_DIR/_vault_tmp"
  "$PY_BIN" -m minibrain.posttrain_data --mode local-md --source-dir "$VAULT_DIR" --system-prompt compact --out "$VAULT_TMP"
fi

VAULT_SFT_DIR=""
if [ "$INCLUDE_VAULT_SFT" -eq 1 ] && [ -d "$REPO_ROOT/data/my_vault_sft" ]; then
  VAULT_SFT_DIR="$REPO_ROOT/data/my_vault_sft"
fi

"$PY_BIN" - "$DISTILL_FILE" "$OUT_DATA_DIR" "$VAULT_TMP" "$VAULT_SFT_DIR" "$REPO_ROOT" <<'PY'
import json
import random
import sys
from pathlib import Path

distill_path = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
vault_tmp = Path(sys.argv[3]) if sys.argv[3] else None
vault_sft_dir = Path(sys.argv[4]) if sys.argv[4] else None
sys.path.insert(0, str(Path(sys.argv[5]) / "src"))
from minibrain.posttrain_data import contains_personal_info, contains_secret

records = []
seen = set()
dropped_private = 0

STUDENT_PEERS = {"my-mlx", "local-minibrain"}

def load_jsonl(p: Path, filter_students: bool = False) -> None:
    global dropped_private
    if not p.is_file():
        return
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        if filter_students:
            teacher = str(obj.get("teacher") or "").strip().lower()
            if teacher in STUDENT_PEERS:
                continue
        msgs = obj.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 2:
            continue
        if filter_students:
            text = "\n".join(str(m.get("content", "")) for m in msgs if isinstance(m, dict))
            if contains_secret(text) or contains_personal_info(text):
                dropped_private += 1
                continue
        key = json.dumps(msgs, ensure_ascii=False, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        records.append({"messages": msgs})

load_jsonl(distill_path, filter_students=True)
if vault_tmp:
    load_jsonl(vault_tmp / "train.jsonl")
    load_jsonl(vault_tmp / "valid.jsonl")
if vault_sft_dir:
    load_jsonl(vault_sft_dir / "train.jsonl")
    load_jsonl(vault_sft_dir / "valid.jsonl")

if not records:
    raise SystemExit("no valid ChatML records found to train on")

rng = random.Random(42)
rng.shuffle(records)
val_n = max(1, len(records) // 6) if len(records) >= 4 else 1
val_recs = records[:val_n]
train_recs = records[val_n:] if len(records) > val_n else records

(out_dir / "train.jsonl").write_text(
    "\n".join(json.dumps(r, ensure_ascii=False) for r in train_recs) + "\n",
    encoding="utf-8",
)
(out_dir / "valid.jsonl").write_text(
    "\n".join(json.dumps(r, ensure_ascii=False) for r in val_recs) + "\n",
    encoding="utf-8",
)
(out_dir / ".total_count").write_text(str(len(records)), encoding="utf-8")
print(f"GROW_DATASET_READY total={len(records)} train={len(train_recs)} valid={len(val_recs)} dropped_private={dropped_private}")
PY

if [ -n "$VAULT_TMP" ] && [ -d "$VAULT_TMP" ]; then
  rm -rf "$VAULT_TMP"
fi

if [ "$TARGET" = "mid" ] || [ "$TARGET" = "both" ]; then
  MID_SRC="$MID_CKPT"
  if [ -f "$MID_OUT" ]; then
    MID_SRC="$MID_OUT"
  fi
  if [ "$(cd "$(dirname "$MID_OUT")" 2>/dev/null && pwd)/$(basename "$MID_OUT")" = "$(cd "$(dirname "$MID_CKPT")" 2>/dev/null && pwd)/$(basename "$MID_CKPT")" ]; then
    echo "[오류] --mid-out 이 기본 체크포인트($MID_CKPT)와 같습니다. 에이전트 답변으로 학습한 모델은 개인용 파일로만 저장합니다." >&2
    exit 5
  fi
  if [ -f "$MID_SRC" ]; then
    echo "[Grow Track A] Fine-tuning a personal copy of self-trained 26M MiniBrain ($MID_SRC -> $MID_OUT)..."
    "$PY_BIN" -m minibrain.sft_torch \
      --load "$MID_SRC" \
      --sft-data "$OUT_DATA_DIR/train.jsonl" \
      --val-data "$OUT_DATA_DIR/valid.jsonl" \
      --steps "$MID_STEPS" \
      --save "$MID_OUT"
    "$PY_BIN" -m minibrain.gguf_export \
      --load "$MID_OUT" \
      --out "$MID_GGUF" \
      --quant q8_0 \
      --force
    echo "TRACK_A_GROWN=$MID_GGUF"
  else
    echo "[Grow Track A] 건너뜀: $MID_CKPT 파일이 없습니다." >&2
    if [ "$TARGET" = "mid" ]; then
      exit 3
    fi
  fi
fi

TOTAL_RECORDS="$(cat "$OUT_DATA_DIR/.total_count" 2>/dev/null || echo 0)"
rm -f "$OUT_DATA_DIR/.total_count"

if [ "$TARGET" = "mlx" ] || [ "$TARGET" = "both" ]; then
  if [ "$FORCE" -ne 1 ] && [ "$TOTAL_RECORDS" -lt "$MIN_SAMPLES" ]; then
    echo "[Grow Track B] 중단: 학습 데이터가 ${TOTAL_RECORDS}건뿐입니다(최소 ${MIN_SAMPLES}건 필요 — 소량 과적합 방지)." >&2
    echo "교사 모델(@claude/@ollama) 응답을 더 모으거나 --include-vault-sft (또는 --force)를 사용하세요." >&2
    exit 4
  fi
  echo "[Grow Track B] Fine-tuning local @my-mlx on collected teacher data (${TOTAL_RECORDS} records)..."
  bash "$REPO_ROOT/scripts/finetune_mlx_mac.sh" \
    --data-dir "$OUT_DATA_DIR" \
    --iters "$MLX_ITERS"
  echo "TRACK_B_GROWN=$REPO_ROOT/runs/MiniBrain-Qwen3.5-4B-MLX"
fi
