#!/usr/bin/env bash
# Train Nouslet's own mid model (26M, `small` preset) from scratch: no Qwen, no teacher-agent data.
#
#   1. Korean Wikipedia (wikimedia/wikipedia 20231101.ko, CC BY-SA 4.0) -> own byte-level BPE (vocab 8192, gpt2 pretok)
#   2. pretrain `--tier mid` from random weights
#   3. SFT on the project's own data: template chat + reasoning (`posttrain_data --mode mixed`) plus Wikipedia
#      definition Q&A ("X가 뭐야?" -> the article's first sentence). Never on collected agent replies.
#   4. export q8_0 and q4_0 GGUF for minibrain-rs / llama.cpp apps
#
# Output: runs/mid_ko_base.pt, runs/mid_ko_chat.pt, runs/mid_ko_chat_q8.gguf, runs/mid_ko_chat_q4.gguf.
# These are the base files that may be sold. `grow_my_models.sh --target mid` later reads runs/mid_ko_chat.pt and writes
# a personal copy; it never changes these files.
#
# Usage: bash scripts/train_own_mid.sh [--docs 150000] [--steps 30000] [--sft-steps 1000] [--wiki-qa 6000] [--force]
# Needs: the repo installed (`pip install -e ".[torch]"`) and `pip install datasets` for the download.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-python3}"
if [ -x "$REPO_ROOT/.venv/bin/python" ] && [ -z "${PYTHON:-}" ]; then PY="$REPO_ROOT/.venv/bin/python"; fi

DOCS=150000
STEPS=30000
SFT_STEPS=1000
SFT_EXAMPLES=1200
WIKI_QA=6000
FORCE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --docs) DOCS="$2"; shift 2 ;;
    --steps) STEPS="$2"; shift 2 ;;
    --sft-steps) SFT_STEPS="$2"; shift 2 ;;
    --sft-examples) SFT_EXAMPLES="$2"; shift 2 ;;
    --wiki-qa) WIKI_QA="$2"; shift 2 ;;
    --force) FORCE=1; shift 1 ;;
    -h|--help)
      sed -n '2,15p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

DATA_DIR="$REPO_ROOT/data/kowiki_mid_v8192"
RUNS="$REPO_ROOT/runs"
BASE="$RUNS/mid_ko_base.pt"
CHAT="$RUNS/mid_ko_chat.pt"
SFT_DIR="$REPO_ROOT/data/sft_mid_own"
mkdir -p "$RUNS"

if [ -f "$CHAT" ] && [ "$FORCE" -ne 1 ]; then
  echo "$CHAT already exists; pass --force to train again (the old file is overwritten)." >&2
  exit 1
fi

echo "[1/4] Korean Wikipedia ($DOCS articles) -> $DATA_DIR"
if [ ! -f "$DATA_DIR/meta.json" ]; then
  "$PY" -m minibrain.data_prep --dataset hf --hf-dataset wikimedia/wikipedia --hf-config 20231101.ko \
    --hf-max-docs "$DOCS" --out "$DATA_DIR" --vocab-size 8192 --pretok gpt2 \
    --bpe-sample-bytes 16777216 --val-ratio 0.02
fi

echo "[2/4] pretrain mid from scratch ($STEPS steps, 4096 tokens per step) -> $BASE"
# --save-every keeps a resumable checkpoint; after an interruption rerun with: --load "$BASE" --resume
"$PY" -m minibrain.train_torch --tier mid --data-dir "$DATA_DIR" --steps "$STEPS" \
  --eval-every 1000 --save-every 1000 --seed 1337 --save "$BASE"
BEST="${BASE%.pt}.best.pt"
[ -f "$BEST" ] && BASE="$BEST"

echo "[3/4] SFT on the project's own data (template chat + reasoning + Wikipedia definitions) -> $CHAT"
WIKI_JSONL="$REPO_ROOT/data/kowiki_articles.jsonl"
if [ ! -f "$WIKI_JSONL" ]; then
  "$PY" - "$WIKI_JSONL" "$DOCS" <<'PYEOF'
import json, sys
from datasets import load_dataset
out, n = sys.argv[1], int(sys.argv[2])
ds = load_dataset("wikimedia/wikipedia", "20231101.ko", split="train", streaming=True)
with open(out, "w", encoding="utf-8") as fh:
    for i, row in enumerate(ds):
        if i >= n:
            break
        fh.write(json.dumps({"title": row["title"], "text": row["text"]}, ensure_ascii=False) + "\n")
PYEOF
fi
"$PY" -m minibrain.posttrain_data --mode mixed --out "$SFT_DIR" --n-examples "$SFT_EXAMPLES" --seed 42 \
  --wiki-jsonl "$WIKI_JSONL" --wiki-examples "$WIKI_QA"
"$PY" -m minibrain.sft_torch --tier mid --load "$BASE" --sft-data "$SFT_DIR/train.jsonl" \
  --val-data "$SFT_DIR/valid.jsonl" --steps "$SFT_STEPS" --save "$CHAT"

echo "[4/4] GGUF export"
"$PY" -m minibrain.gguf_export --load "$CHAT" --out "$RUNS/mid_ko_chat_q8.gguf" --quant q8_0 --strict-tokenizer --force
"$PY" -m minibrain.gguf_export --load "$CHAT" --out "$RUNS/mid_ko_chat_q4.gguf" --quant q4_0 --strict-tokenizer --force
echo "OWN_MID_BASE=$BASE"
echo "OWN_MID_CHAT=$CHAT"
echo "OWN_MID_GGUF=$RUNS/mid_ko_chat_q8.gguf"
