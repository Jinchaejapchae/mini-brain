# Nouslet: hardware tiers, quick start

[한국어 설명은 여기](#nouslet-구-minibrain--바닥부터-만드는-현대식-미니-llm-pytorch--apple-mlx)

Nouslet (formerly MiniBrain) is a small LLM built from scratch (own tokenizer, own transformer, SFT and GRPO). One codebase, three fixed model sizes:

| Tier | For | Hardware | Model (Q4 file) | What you get |
|---|---|---|---|---|
| **low** | old phones, small laptops, no GPU | 1-2 CPU cores, 2-4 GB RAM (phone: 3-4 GB RAM, ~2 GB app limit) | `nano`, 2.0 M params (Q4_0 weights ~1.1 MB) | Trains on one core in under 1 GB (about 0.55 GB peak RSS measured with the starter corpus on Linux CPU, torch 2.15), generates several hundred tok/s on one core (see `scripts/tier_report.py`). Meant to be open source. |
| **mid** | everyday laptop or desktop | 8-16 GB RAM (`--tier auto` picks mid from 7 GiB; `--tier mid` also runs on ~4 GB), 4+ cores or an Apple M chip; no GPU | `small`, 26 M params (Q4_0 weights ~14 MB) | The same pipeline at 13x the size, CPU only. Measured on a 4-core CPU with AMX (torch 2.15, whole `train_torch` run): about 4,000-5,000 tok/s training with bf16 autocast (2,400 in fp32), 1.8 GB (bf16) to 2.1 GB (fp32) peak RSS at batch 8, decode ~100 tok/s on one core. Default size profile in the open core; trained weights and premium data are not included. |
| **high** | desktop or laptop CPU (a GPU only makes it faster) | 12.5+ GiB RAM for `--tier auto` and 4+ cores (manual `--tier high` works from ~8 GiB; the auto gate is conservative so phones and 12 GB machines stay on mid, relaxing it is the user's decision) (a CUDA GPU with 14 GiB+ counts without the core minimum; on a smaller CUDA GPU of 7.5 GiB or more — covering 8 GB cards — `--tier auto` picks high and trains on the GPU, with less than 7.5 GiB or unknown GPU memory it picks mid); no GPU needed | `base`, 88 M params (Q4_0 weights ~47 MB) | Same as mid at 3.3x the size, CPU only (AdamW, micro-batch 4 x accumulation 8). Measured on the same 4-core AMX CPU: about 1,400-1,900 tok/s training with bf16 (800 in fp32), 4.2 GB (bf16) to 4.9 GB (fp32) peak RSS, decode ~30 tok/s on one core. The default 3,000 steps (49 M tokens, 16k per step) take about 8-10 hours on a CPU with AMX or AVX512-BF16; without a bf16-capable CPU, `--tier auto` stays on mid while manual `--tier high` still runs in fp32 (~800 tok/s, 17+ hours, ~4.9 GB RSS); training from scratch to a useful token count is not realistic on a CPU. Default size profile only. |

Under `--tier mid` or `--tier high`, `--amp auto` (and an explicit `--amp bf16`) uses bf16 autocast on a CPU that is measurably faster with it (AMX or AVX512-BF16 flags plus a short single-thread matmul check, roughly 4-6 s at most, normally under 0.4 s and cached) and fp32 everywhere else. The low tier and runs without `--tier` are unchanged: always fp32 on CPU (`--amp bf16` there prints a NOTE and falls back to fp32). `--compile` (still off by default) now also compiles on CPU, including runs without `--tier`: it needs a C++ compiler, costs 15-30 s on the first step and gains +15-25% with bf16 (none in fp32); without a compiler, or when the first compiled call fails, it falls back to eager with one NOTE line. Errors that only show later (the backward pass of the compiled graph, a recompilation) are not caught and stop the run. This is a known limit of the opt-in flag.

On a GPU, the `--tier high` recipe changed with the CPU work: it used to be Muon with batch 16 x accumulation 4; it is now AdamW with batch 4 x accumulation 8, eval batch 8 (was 32) and `max_val_tokens` 32768 (was 65536).

Sizes are for the tier's nominal vocabulary (low 2048, mid 8192, high 16384). With `--data-dir` the tokenizer's real vocabulary decides the model size, so a small corpus gives a smaller model; the run prints `TIER_MODEL=` (actual vocab and params) and a `TIER_NOTE=` when it differs. "Q4" figures are pure Q4_0 weight bytes (2-D tensors at 4.5 bits, norms in fp32), without GGUF metadata or a separate output tensor; see "Run on a phone (own model)" below for the GGUF export. A tier's model size is fixed. Skills are added later as data or merged LoRA weights, so a tier never gets slower. `tests/test_tier_budgets.py`
enforces this (parameters, training RAM, Q4 size, FLOPs per token, KV-cache bytes). `python scripts/tier_report.py` prints the measured table.
Plugin warnings (`TIER_PLUGIN_SKIPPED`, `TIER_OVERRIDDEN`) are printed once per process: calling `main()` again in the same notebook or process does not repeat them, and a plugin that failed is not retried in that process (`tiers.reset_registry_cache()` starts over).

Licensing and the open-core plugin hook are described in [License / Open core](#license--open-core) below.

## Install (CPU only)

Nouslet targets Linux, macOS and Windows on CPU. Linux is exercised by the test suite; **Windows is a support goal that is being checked in CI and has not been verified on real hardware yet.**

**Name note:** install from the GitHub repository (clone it, then run the commands below); Nouslet is not on PyPI. The `minibrain` package on PyPI is an unrelated project, not this one. The distribution name is `nouslet` and the import name stays `minibrain` (see [Name](#name-decided-2026-12-19)).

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

# high: CPU or GPU (vocab 16384)
python -m minibrain.data_prep --dataset wiki-ko --out data/wiki16k --vocab-size 16384 --wiki-articles 2000
python -m minibrain.train_torch --tier high --data-dir data/wiki16k --save runs/high.pt

# let the machine decide
python -m minibrain.tiers            # prints TIER=... and the size/budget numbers
```

Flag note: argparse accepts abbreviations, so `--ti` is ambiguous with `--time-budget`; write `--tier` in full.

LR schedule flags (`train_torch`): `--warmup-ratio` (fraction of the run spent warming up, default 0.1) and `--min-lr-ratio` (floor of the cosine decay as a fraction of `--lr`, default 0.1). Without `--tier` nothing changes. `--tier low` picks its recipe from `--steps` (`TIER_RECIPE=` prints the values actually used): up to 600 steps (the default is 300) lr 2e-3, warmup 0.4, floor 0.3, which gave about 0.2 lower val BPB than the old lr 3e-3 / 0.1 / 0.1 on a fixed Korean Wikipedia validation set; at 1200 steps about 0.06 lower (much of that is the old recipe's unstable seeds); the recipe is interpolated for every run of 601-1799 steps and from 1800 steps on it IS the old recipe, so there is no evidence of any gain there. Only 1200, 1350, 1500 and 1650 steps were measured inside the interpolated range; the values used for 601-1199 steps (e.g. 800 steps: lr 2.194e-3, warmup 0.317, floor 0.258) were never measured. In the interpolated part the result can be equal to or slightly worse than the old recipe on some seeds. With `--time-budget` the number of steps is unknown, so the short-run values are used: pass `--lr`, `--warmup-ratio` and `--min-lr-ratio` yourself for long time budgets. `--resume` does not restore these values (the checkpoint does not store them): repeat the original run's flags. Abbreviations: `--w` is ambiguous with `--weight-decay`, write `--warmup-ratio` in full. Caveats: measured on one corpus (Korean Wikipedia, about 1.5M tokens) whose train/validation split is by paragraph, so paragraphs of one article can sit on both sides (topic leakage: absolute BPB is optimistic); the values were tuned on that validation set (selection bias); no other data, no real phone. A plugin tier that copies `low` with `dataclasses.replace` and changes `lr`/`warmup_ratio`/`min_lr_ratio` must also set `recipe_by_steps=()`, otherwise the profile is rejected.
(한국어) LR 스케줄 플래그: `--warmup-ratio`(워밍업 비율, 기본 0.1), `--min-lr-ratio`(코사인 감쇠 하한/`--lr`, 기본 0.1). `--tier` 없이는 동작이 그대로입니다. `--tier low` 는 `--steps` 로 레시피를 고릅니다(실제 값은 `TIER_RECIPE=` 줄에 출력). 600스텝 이하(기본 300)는 lr 2e-3 / 워밍업 0.4 / 하한 0.3 으로 고정 한국어 위키 검증세트 val BPB 가 옛 레시피(3e-3 / 0.1 / 0.1)보다 약 0.2 낮았고, 1200스텝은 약 0.06 낮았으며(상당 부분은 옛 레시피의 불안정한 시드가 사라진 효과), 601-1799스텝 전체는 보간, 1800스텝부터는 옛 레시피와 같아서 개선 근거가 없습니다. 보간 구간에서는 1200/1350/1500/1650스텝만 측정했고, 601-1199스텝에 쓰이는 값(예: 800스텝은 lr 2.194e-3, 워밍업 0.317, 하한 0.258)은 측정하지 않았습니다. 보간 구간은 시드에 따라 동률이거나 약간 나쁠 수 있습니다. `--time-budget` 에서는 스텝 수를 몰라 짧은 학습 값을 쓰므로 긴 시간 예산에서는 `--lr`, `--warmup-ratio`, `--min-lr-ratio` 를 직접 지정하세요. `--resume` 은 이 값들을 복원하지 않으므로(체크포인트에 없음) 처음 실행의 플래그를 다시 주세요. 축약형 `--w` 는 `--weight-decay` 와 충돌하니 `--warmup-ratio` 를 전부 쓰세요. 주의: 한 코퍼스(한국어 위키 약 150만 토큰)에서만, 문단 단위로 학습/검증을 나눠(같은 문서의 문단이 양쪽에 섞여 주제 누수 가능, 절대 BPB 는 낙관적) 측정했고 값도 그 검증세트로 골랐으며(선택 편향), 다른 데이터·실제 폰은 확인하지 못했습니다. `low` 를 `dataclasses.replace` 로 복제하는 플러그인 tier 가 `lr`/`warmup_ratio`/`min_lr_ratio` 를 바꾸려면 `recipe_by_steps=()` 도 지정해야 하며, 아니면 프로필이 거부됩니다.

System prompt option: `posttrain_data`, `sft_torch` and `grpo_torch` take `--system-prompt {default,compact,TEXT}` (default `default`). `compact` (232 bytes vs 234 for the default) is a shorter prompt for 1-4B models with ~4k context: role, system rules win, short answers, refusal format, say "needs checking" when unsure; it keeps the `<think>/<answer>` format. Only the exact names `default`/`compact` are presets (`Compact` is rejected); other text is used verbatim; empty text and text containing `<|im_start|>`/`<|im_end|>` are rejected.
`default` means different things: `posttrain_data` writes the default prompt text; `sft_torch` leaves the data's own system untouched (any other value overwrites the system of every record, `--sft-data` files included); `grpo_torch` applies it to synthetic prompts only and errors when a non-`default` value is combined with `--grpo-data`. If you SFT with `compact`, give GRPO the same option or a `grpo_*.jsonl` made with `posttrain_data --system-prompt compact`.
Existing models and data were trained with `default`; use `compact` only for new training/SFT (a train/inference prompt mismatch can hurt quality, and checkpoints do not store the system prompt).

`--kv-cache auto|on|off` (default: on under `--tier`, off otherwise) makes sampling and GRPO rollouts decode incrementally: 2x to 8x faster on one core.
In fp32 (the CPU default) all equivalence tests give identical tokens and logits within ~1e-6; in bf16/fp16 a near-tie can sample a different token.
Training is never affected.

## Run on a phone (own model)

`minibrain.gguf_export` writes the project's own model (not a Qwen fine-tune) as a llama.cpp GGUF (`general.architecture = "llama"`), so llama.cpp-based apps such as PocketPal AI / llama.rn can load it. It needs no llama.cpp checkout and no extra package (torch + numpy only).

```bash
# 1. train with the GPT-2 pre-tokenizer so llama.cpp / minibrain-rs tokenize exactly like training (new flag, default stays "legacy")
python -m minibrain.data_prep --dataset wiki-ko --out data/wiki --vocab-size 2048 --wiki-articles 120 --pretok gpt2
python -m minibrain.train_torch --tier low --data-dir data/wiki --save runs/low.pt
# 2. export (f16 default; f32, q8_0 and q4_0 are built in — no llama-quantize needed for Q4_0)
python -m minibrain.gguf_export --load runs/low.pt --out runs/low-f16.gguf
python -m minibrain.gguf_export --load runs/low.pt --out runs/low-q8.gguf --quant q8_0
python -m minibrain.gguf_export --load runs/low.pt --out runs/low-q4.gguf --quant q4_0
# 3. run directly on CPU with the zero-dependency Rust runtime (no Python/PyTorch needed at inference time)
bash scripts/build_rust.sh release
./rust/target/release/minibrain-rs run --model runs/low-q4.gguf --prompt "안녕하세요" --max-tokens 64 --stats
./rust/target/release/minibrain-rs peers init --out minibrain.peers.json        # detect local agent CLIs (Claude/Codex/Gemini/Ollama), zero API keys
./rust/target/release/minibrain-rs chat --model runs/low-q4.gguf --peers minibrain.peers.json --system default --stats
./rust/target/release/minibrain-rs serve --model runs/low-q4.gguf --peers minibrain.peers.json --board minibrain.board.json --port 8787   # OpenAI API + Peer Handoff + /v1/board/* + A2A Card + Web Chat UI
./rust/target/release/minibrain-rs mcp --model runs/low-q4.gguf --peers minibrain.peers.json --board minibrain.board.json     # MCP stdio server (6 core + 9 board tools)
./rust/target/release/minibrain-rs handoff --model runs/low-q4.gguf --peers minibrain.peers.json --task "Refactor parser" --capability code
./rust/target/release/minibrain-rs orchestrate --model runs/low-q4.gguf --peers minibrain.peers.json --task "[research] Compare SIMD ; [code] Write kernel"
./rust/target/release/minibrain-rs orchestrate --model runs/low-q4.gguf --peers minibrain.peers.json --task "[research] Compare SIMD ; [code] Write kernel" --board minibrain.board.json --plan-mode llm --review   # shared task board, LLM/board planning & auto-review (docs/task-board.md)
./rust/target/release/minibrain-rs board work --board minibrain.board.json --agent mb-1 --model runs/low-q4.gguf --peers minibrain.peers.json   # extra worker pulling from the same board
./rust/target/release/minibrain-rs agent-config --model runs/low-q4.gguf --board minibrain.board.json   # print copy-paste JSON for all AI agents
#    or install a double-click macOS Desktop launcher: bash scripts/install_desktop_launcher.sh
# 4. or copy the .gguf to a phone (PocketPal AI / llama.rn; see the context-length note below)
#    for K-quants (Q4_K_M etc.), run llama.cpp's llama-quantize on the f16/f32 file
# the exporter refuses to overwrite an existing file without --force, and never the --load file
```

Only the plain Llama-style variant is exportable (`norm=rms`, `pos=rope`, `mlp=swiglu`, `attn=gqa`, dense: what the tiers use by default). Checkpoints with layernorm, learned positions, relu/moe MLPs or sda/hybrid attention are refused with a bilingual message.

What was verified (llama.cpp built from source, llama-cpp-python 0.3.38 in a scratch venv, and the built-in `minibrain-rs` Rust runtime; CPU only):
- The file loads in llama.cpp (source build, commit 2fff9e6) and in llama-cpp-python 0.3.38. With f32 weights, f32 KV cache and flash attention off, logits match PyTorch to 6e-5 absolute (3e-6 relative) on a trained nano model and to 4e-4 absolute (4e-5 relative) on a random-init one with enlarged weights, including Korean text and a 300-token sequence (longer than `block_size` 128; the PyTorch reference then uses an extended RoPE table). With llama.cpp's defaults (f16 KV cache, flash attention) the difference is up to about 4e-3 relative; f16 weights are similar, q8_0 weights up to about 2e-2 relative on the trained nano; other models can reach about 3e-2, and small-width models store many tensors as f16 instead of q8_0 (the exporter says so).
- The zero-dependency Rust runtime (`rust/`, `minibrain-rs`, ~1.7 MB release binary, with x86_64 AVX2+FMA+F16C and aarch64 NEON SIMD kernels) loads Nouslet's `f32`/`f16`/`q8_0`/`q4_0` GGUFs directly on CPU (~1,700+ tok/s on `nano` `q4_0`/`q8_0` with AVX2+FMA, `< 2e-4` f32 logit parity vs PyTorch, exact greedy & `gpt2` tokenizer parity; see `tests/test_rust_inference.py`). Even from the open-source `low` tier, it interoperates with external AI agents without API keys via a built-in **zero-API-key Peer Hub, capability-based task handoff, parallel multi-agent orchestrator & shared task board** (`peers init|list`, `handoff`, `orchestrate` with `--plan-mode rule|llm|board`, `--review`, `--board`, and scorecard-weighted routing, `@peer`/`@auto`/`@team`/`/plan` in `chat` & Web UI, `GET /v1/peers`, `POST /v1/handoff`, `POST /v1/orchestrate`, `/v1/board/*`, and `board` CLI — see `docs/task-board.md`), a built-in **MCP `stdio` JSON-RPC 2.0 server** (`mcp`, 6 core tools + 9 `minibrain_board_*` tools = 15 with `--board`), a concurrent loopback-only **OpenAI-compatible HTTP/SSE server** (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, up to 32 concurrent requests while serializing local model inference so `/health` and `/v1/board/*` stay responsive during orchestration) + **A2A Agent Card** (`/.well-known/agent.json`) + Web Chat UI (`serve`, with task board & scorecard popover), copy-paste `agent-config` (with optional `--board`), and automatic large-corpus BPE offload (`MINIBRAIN_RUST_BPE=off` to force pure Python).
- Greedy decoding gives identical token ids to PyTorch: 100 tokens for f32 and f16 and for q8_0 on this particular model and these three prompts (q8_0 can split at a near-tie on other models or prompts), and 220 tokens for f32, on the trained nano model. The 220-token run goes past `block_size`; there the PyTorch reference is a single forward over absolute positions with an extended RoPE table, which is what llama.cpp does. It is NOT the project's own `generate`, which slides a window and recomputes: that often diverges from llama.cpp once past `block_size` (some prompts did not diverge within 120 tokens; independent measurement: first differing absolute positions 67 and 71 for block_size 64, 63/66/60 for 48, 33/34/70 for 32).
- llama.cpp's `llama` architecture rotates consecutive pairs of head values, ModernGPT rotates halves: the exporter permutes the q/k rows accordingly (without it, logits are wrong by O(1); there is a test for that).
- Tokenizer: with `--pretok gpt2` llama.cpp's token ids equal `ByteBPETokenizer.encode` on 44 paragraphs and 400 random strings with unusual unicode/whitespace.

Limitations, stated plainly:
- Tokenizer mismatch for existing models: models trained before `--pretok gpt2` exist use the legacy chunker (a word keeps its punctuation and trailing spaces), which llama.cpp cannot express. They load, but llama.cpp splits text differently from training (only 2 of 44 README paragraphs tokenized identically, about 40% more tokens), so output quality suffers. The exporter warns (`--strict-tokenizer` refuses). Retrain with `--pretok gpt2`.
- Q4: built-in `--quant q4_0` encodes every 2-D tensor whose row length is a multiple of 32 directly as ggml `Q4_0` (~1.2 MB for `nano` v2048, falling back to `f16` if a row length is not a multiple of 32). K-quants (`Q4_K_M` etc.) need every weight row to be a multiple of 256, so `llama-quantize` on `nano` (width 192) falls back to mostly `Q5_0` (~1.6 MB) and its `Q4_0` keeps the tied embedding as `Q8_0` (~1.4 MB). Width 256 does not fix K-quants either (FFN width 704); only widths like 768 do.
- Not verified here: loading in PocketPal AI / llama.rn, any phone (ARM) run, memory use on a 3-4 GB device, GPU backends. Context length: llama.cpp rounds the context up to a multiple of 256 (`GGML_PAD` in `llama-context.cpp`), so a nano model trained with `block_size` 128 can never be limited to 128 from an app. Anything past `block_size` (up to at least 256 tokens) is generated with extrapolated RoPE, which the model was not trained for, and quality degrades there; llama.cpp has no sliding-window recompute like `generate`, and an app's context shift (dropping old tokens and re-positioning the cache) is not what the model saw in training either. Keep conversations short. The exporter prints a NOTE about this.
- No chat template is written. An app may inject its own template, which can differ from the plain ChatML text used by `sft_torch`.
- Character classes (letter/number) in the `gpt2` splitter follow the running Python's `unicodedata`; another Python version can disagree with llama.cpp only for recently added characters. Older versions of this code silently ignore the `pretok` key in `bpe.json`/checkpoints (it would tokenize with the legacy chunker), so use this version to load such files.
- Only `data_prep --pretok gpt2` followed by `train_torch --data-dir ...` produces a GGUF-ready model. Other paths (`--corpus` without it, the tokenizer SFT/GRPO train for themselves, the Colab scripts, MLX) use the legacy tokenizer, and exporting such a checkpoint prints a warning (`--strict-tokenizer` refuses). `train_torch --load` now also refuses a data dir whose pre-tokenizer differs from the checkpoint's (old checkpoints without the key count as legacy).
- Writing needs free disk for the whole file. A pre-check exits with code 28 and a message when there is clearly too little; if the disk fills up during the write (ENOSPC) the exporter also exits with 28, keeps any existing file and removes its temporary file.
- Run the llama.cpp comparison tests with `pip install llama-cpp-python` (they are skipped otherwise); the structure, refusal and numpy-reference tests always run.

## License / Open core

Nouslet is released under the **Apache License 2.0** (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).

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

After `pip install .` of that package, `python -m minibrain.tiers --tier mid` prints `TIER_OVERRIDDEN=mid by pro` and `python -c "from minibrain.tiers import get_resource; print(get_resource('example_skill_pack'))"` prints `{'version': 1}`. Every profile is validated (known preset/attn/mlp/norm/pos/optim/amp, positive sizes); an invalid one skips the whole plugin with a `TIER_PLUGIN_SKIPPED=` line. Note (compatibility change): `low` carries a step-dependent `recipe_by_steps`; an existing plugin that copies it with `replace(low, lr=...)` (or changes `warmup_ratio`/`min_lr_ratio`) is now rejected (`TIER_PLUGIN_SKIPPED=`) and must also pass `recipe_by_steps=()` (otherwise the anchors would silently override the new values).

## Name (decided 2026-12-19)

The product is now called **Nouslet** (Greek *nous*, mind, plus the diminutive *-let*: a small mind). Only user-facing text changed: banners, the Web UI, MCP tool descriptions, the A2A Agent Card name and the pip distribution name (`nouslet`). The Python package (`import minibrain`), the Rust crate and binary (`minibrain-rs`), script and notebook file names, `MINIBRAIN_*` environment variables, the `X-MiniBrain-Token` header and the `minibrain` model id stay as they are, so existing checkpoints, launchers and peer configs keep working. Since 2026-12-21 the chat SFT data (`CHAT_SYSTEM_PROMPT`, the built-in chat bank) and the distillation prompt also say Nouslet; chat models trained before that still call themselves MiniBrain.

## Phones, optimizer and training data (decided 2026-12-19)

- **Phones stay on low in `--tier auto`.** On Android (including Termux) or iOS, `auto` picks `low` whatever the RAM, because a phone app gets about 2 GB while mid's training budget is about 2.9 GB. `--tier mid` by hand still works. `MINIBRAIN_PHONE=1` or `0` overrides the phone check.
- **`--optim adafactor` is opt-in; the tiers stay on AdamW.** It keeps no momentum and a factored second moment, so optimizer state is close to zero instead of AdamW's two floats per weight. `--lr` and the schedule keep their AdamW meaning. Measured on 2026-12-19 (`--tier mid`, 1000 steps, seed 1337, bf16 on a 4-core AMX CPU, 2.2 M tokens of Python source because Korean Wikipedia was not reachable): AdamW val BPB 1.405 at step 1000 (1.422 at step 900), peak RSS 2188 MB, 4500 tok/s; Adafactor at the same lr 1.565 at step 900 (the run was cut off before step 1000), at 3x lr 2.027 at step 1000, peak RSS 2002 MB (-9%), same speed. The memory saving on mid is about 190 MB and the loss is clearly worse, so Adafactor is not worth it there; one seed and one non-Korean corpus only.
- **Distillation data drops secrets and contact details.** `rust/src/distill.rs` (and `posttrain_data.contains_personal_info` / `contains_secret`) skip records with API keys and tokens (now also Hugging Face `hf_`, GitLab `glpat-` and JWTs), e-mail addresses and phone numbers. `scripts/grow_my_models.sh` filters `collected.jsonl` again, so records saved before this change are cleaned too.
- **The model that is sold is our own model on our own data.** Qwen (Ollama / MLX) is a local helper only. Replies from teacher agents (`@claude`, `@ollama`, ...) may grow a personal copy, never the base checkpoint: `grow_my_models.sh --target mid` reads `runs/mid_ko_chat.pt` and writes `runs/mid_ko_chat_personal.pt` and `runs/mid_ko_chat_personal_q8.gguf` (the launchers try that personal GGUF first). Do not publish or sell the personal files.

## Own mid model, first runs (2026-12-21 / 22)

The whole own-model path ran end to end with no Qwen and no teacher-agent data: own BPE, random init, pretrain, SFT, GGUF, `minibrain-rs`. `scripts/train_own_mid.sh` repeats it (defaults are larger than this run: 150k articles, 30k steps).

- **Data:** Korean Wikipedia (`wikimedia/wikipedia` 20231101.ko, one of three parquet shards), 59,362 articles, one article per document, 125 MB of text. BPE vocab 8192 with `--pretok gpt2`. Train 29.4 M tokens; validation is 2% of the articles (1,187 whole articles, 0.59 M tokens), so no article is on both sides.
- **Pretrain:** `--tier mid` (26.35 M params, 8 layers, width 512, ctx 256), AdamW lr 1e-3, 7,000 steps of 4,096 tokens (about one epoch), `--compile`, bf16 on a 4-core Xeon with AMX: 5,940 tok/s, 80 minutes. Val BPB on the full held-out set: **1.331** (3.00 at init; 1.97 at step 500, 1.61 at 2,000, 1.44 at 4,000, 1.34 at 7,000 on the 32k-token eval slice).
- **SFT:** 1,000 steps, batch 8, on 6,120 records: the built-in chat + reasoning templates (`--mode mixed`, 1,200) plus 6,000 Wikipedia definition Q&A (new `--wiki-jsonl`: "X가 뭐야?" answered with the article's own first sentence, from training-split articles only). SFT val loss 3.66 -> 2.23, 6 minutes.
- **Export:** q8_0 28.4 MB, q4_0 15.2 MB. `minibrain-rs` greedy output matched PyTorch greedy word for word on the two prompts compared (q8_0 and q4_0); decode about 340-360 tok/s on 4 threads (AVX2).

What it can and cannot do yet:
- Greetings, self-introduction and the other built-in chat replies come out exactly as trained (they are memorized templates).
- Definition questions get the right shape ("X는 ...이다.") 80% of the time, but the facts are mostly wrong: word-overlap F1 with the true first sentence is 0.065 on 100 articles it saw in pretraining and 0.053 on 100 held-out ones; 0 exact answers. Arithmetic and open small talk fail.
- The cause is scale, not the code: 29 M tokens is about 5% of the usual ~20 tokens per parameter (~530 M tokens) for 26 M parameters. The next step is a longer pretrain on more articles (the script's defaults: 2.5x the articles and 30,000 steps, which is 123 M training tokens; not run yet), then the same SFT.
- One seed, one CPU, one corpus. Weights are not in the repository.

Second run (2026-12-22), 3x the data, chat data renamed to Nouslet:
- **Data:** the same filter on all three parquet shards, 125 MB of text from each: 146,799 articles, 375 MB, 88.2 M train tokens; 2,936 held-out articles (1.80 M tokens).
- **Pretrain:** same recipe, 17,000 steps (69.6 M tokens, 0.8 epoch), 4 h 10 min at 4,620 tok/s (a slower host than the first run). Val BPB on its full held-out set: **1.248**.
- **Same-text comparison:** on 600 held-out articles from shards 0 and 1, which neither run trained on, each model with its own tokenizer: first run 1.409, second run **1.250** BPB (-11%).
- **SFT:** 1,500 steps on 10,500 records (1,500 template chat + reasoning, 9,000 Wikipedia definitions); val loss 3.56 -> 2.33. It now introduces itself as Nouslet. Export sizes are unchanged (q4_0 15.2 MB); `minibrain-rs` decodes about 240 tok/s on that slower host.
- **Knowledge is still not there:** on 124 held-out articles neither model saw, definition answers keep the right shape ~80% of the time and word F1 moves only from 0.081 to 0.095 (1 exact answer each). Lower BPB has not turned into correct facts at 26 M parameters; the larger `high` tier (88 M) or far more data is the next lever.

High tier, first run (2026-12-22): `--tier high` (88.1 M params, 12 layers, width 768, ctx 512, vocab 16384 on the same 146,799 articles: 79.6 M train tokens), 2,700 steps of 16,384 tokens (44 M tokens, 0.55 epoch), about 9 hours of training in total at 1,300-1,340 tok/s (bf16, 4-core AMX CPU), resumed once from the step-250 checkpoint after the machine restarted. Val BPB 1.301 on the 32k eval slice. SFT 750 steps x batch 16 on the same 10,500 records.
- **Same 600 unseen articles:** high **1.243** BPB vs mid (second run) 1.250 and mid (first run) 1.409. At this compute the larger model is only level with mid: 44 M tokens is 0.5 tokens per parameter, far below what 88 M parameters need.
- **Definition Q&A on the 124 unseen articles:** right shape 74% (mid 81%), word F1 0.069 (mid 0.095), 0 exact. Facts are still wrong, so on this CPU the mid second run stays the best model.
- **Export:** q4_0 50.4 MB; `minibrain-rs` about 97 tok/s on 4 threads.
- Saving the high tier's full 1 GB checkpoint (weights plus AdamW state) to the network-mounted project folder failed with `basic_ios::clear: iostream error`; saving to local disk worked.

High tier, Korean plus English Wikipedia (2026-12-22 / 23): continued from the first high run on all of Korean Wikipedia (338,073 articles, the old validation articles left out; 182 M tokens, 750 steps) and then on that text mixed with 108 MB of English Wikipedia (`20231101.en` shards 0 and 20, 47,271 articles), 226.8 M train tokens of which about 20% English, 2,250 steps at lr 3e-4. The Korean tokenizer was kept (`data_prep --tokenizer`), so English costs 2.4 bytes per token against about 4.6 for Korean.
- **Same 600 unseen Korean articles:** **1.163** BPB (first high 1.243, mid second run 1.250). Adding English did not make Korean worse; this run cannot tell how much of the gain comes from the 2.3x larger Korean data and how much from the mix.
- **279 unseen English articles:** 2.27 -> **1.59** BPB.
- **SFT:** the 10,500 Korean records alone give correct Korean greetings and name but broken text for English questions. Adding 2,700 English definition Q&A (new `posttrain_data --wiki-en-jsonl/--wiki-en-examples`: "What is X?" answered with the article's first sentence) and a few English replies about Nouslet, 900 steps: "Who are you?" -> "I'm Nouslet, a small local AI assistant."; English definition answers have the right shape on 75% of 120 articles not in the SFT data (0% before), but the facts are wrong ("Seoul is a municipality in ... Turkey."). On the 124 unseen Korean articles, word F1 stays at 0.07 but the right shape drops from 77% to 67%, so 2,700 English records out of 11,673 cost some Korean format.
- **Export:** q4_0 50.4 MB, the same `minibrain-rs` runtime.

Grounded answers with a local Wikipedia lookup (2026-12-23): an 88 M model cannot hold hundreds of thousands of facts, so the answer is looked up and the model only has to repeat it.
- **Lookup:** `python -m minibrain.wiki_rag build` makes an index of article title -> lead paragraph (375,577 Korean and English articles, 117 MB JSONL). For a question, the longest title written in it (a Korean title may carry a particle: "서울은") picks the article.
- **SFT:** the mixed high base, 1,300 steps on 16,473 records: the 10,500 Korean ones, 1,500 English definitions (down from 2,700), the English replies about Nouslet, and 6,000 records answered from text in the prompt (new `posttrain_data --wiki-context-examples/--wiki-en-context-examples`; half also hold an unrelated article, and 10% hold only an unrelated one and teach "참고 글에는 X에 대한 내용이 없어요.").
- **Copy-only decoding:** `minibrain-rs run --copy-from <text>` (and `wiki_rag.copy_constrained_generate` in PyTorch) lets the model pick only tokens that keep the answer a piece of the found text starting at a passage start, and end it at a sentence end. The model still decides which passage and where to stop; it can no longer misspell what it copies. `python -m minibrain.wiki_rag ask --index ... --model ... --question ...` does lookup plus copy-only answer with the Rust runtime.
- **124 held-out Korean articles (exact first sentence):** no lookup 0 exact (word F1 0.08, right shape 75%, back from 67%); lookup with free decoding 26 exact (F1 0.60; the model misspells names while copying); lookup with copy-only decoding **119 exact (96%, F1 0.97)**. **120 English articles:** no lookup 0 exact (F1 0.24); lookup with copy-only decoding 113 exact (94%).
- **What does the work:** taking the first sentence of the found article with no model at all gets 120 of the 124, so the accuracy comes from the lookup, not from what the model knows. The five misses are titles the lookup does not find (for example "GSLV") and a different person with the same name.
- **Limits:** only "what is X" questions whose subject is an article title. "대한민국의 수도는 어디야?" finds the article on the country and answers with its definition, not the capital. Without a found article the answer still comes from the model's memory and is usually wrong.
- **Only "what is X" questions are looked up** (fixed 2026-12-24): `wiki_rag.is_lookup_question` needs a question cue ("뭐야", "알려줘", "What is ...") and skips questions about the assistant itself. Before, "안녕하세요" and "Who are you?" pulled in the article on a 1981 drama and on a song.

KoBEST and web text (2026-12-23 / 24): KoBEST zero-shot, the first 500 test items of each task (all 397 of SentiNeg), lm-evaluation-harness prompts, mean macro F1 over the five tasks (`scripts/kobest_eval.py`):

| Model | BoolQ | COPA | HellaSwag | SentiNeg | WiC | Mean |
|---|---|---|---|---|---|---|
| mid, second run (26 M, Wikipedia) | 0.348 | 0.460 | 0.369 | 0.342 | 0.334 | 0.371 |
| high, Korean + English Wikipedia (88 M) | 0.348 | 0.490 | 0.360 | 0.332 | 0.334 | 0.373 |
| high + web text, 6,000 more steps (88 M) | 0.348 | 0.506 | 0.408 | 0.448 | 0.334 | **0.409** |
| KoGPT2 base v2 (skt, 125 M, public) | 0.350 | 0.584 | 0.432 | 0.626 | 0.342 | 0.467 |

- **Web text:** one file of FineWeb-2 Korean (`HuggingFaceFW/fineweb-2`, kor_Hang, ODC-By): kept documents of 300 to 20,000 characters that are at least 40% Hangul and hold no e-mail address, phone number or secret (34,450 of 185,398 such documents dropped), 150,948 documents, 600 MB. Mixed with 420 MB of the Korean Wikipedia text and the 108 MB of English: 262.8 M train tokens, about half web. Lines holding any of 6,810 KoBEST test sentences were removed first (4 web lines, 175 in all, mostly Wikipedia paragraphs that BoolQ is built from; earlier models trained on those).
- **Training:** from the Korean + English high, 6,000 steps of 16,384 tokens (98 M tokens, 0.37 epoch), lr 3e-4, about 16.5 hours on the 4-core CPU at 1,450-1,700 tok/s. KoBEST went 0.373 -> 0.378 at 2,000 steps -> 0.405 at 4,000 -> 0.409 at 6,000.
- **Text it never saw:** the 600 held-out Korean Wikipedia articles 1.163 -> 1.133 BPB; the 279 English articles 1.588 -> 1.461.
- **Still behind KoGPT2**, which is larger and trained on far more Korean text; COPA is near chance (0.506) and BoolQ and WiC are the always-same-answer floor for every model here, KoGPT2 included. So there is no "best under 100 M" claim yet.
- **Chat model:** the same SFT as above (1,300 steps on the 16,473 records). With lookup and copy-only decoding: 120 of 124 held-out Korean articles exact (was 119), 114 of 120 English (was 113). Without lookup: 0 exact, right shape 71%.

More web text (2026-12-24 / 25): two more FineWeb-2 Korean files under the same filter (152,591 and 151,795 documents kept, 66,877 with personal details dropped), deduplicated with the first file to 455,334 web documents, plus a new 300 MB Wikipedia sample and 47,271 English documents, 131 KoBEST-overlap lines removed: 492.2 M train tokens, about 80% web. From the web-text high above, 8,000 more steps of 16,384 tokens (131 M tokens), lr 2e-4, about 24 hours on the same CPU. Validation BPB 1.197 -> 1.126.

KoBEST again, this time on every test item (1,404 / 1,000 / 500 / 397 / 1,260):

| Model | BoolQ | COPA | HellaSwag | SentiNeg | WiC | Mean |
|---|---|---|---|---|---|---|
| high + web text (6,000 steps, above) | 0.334 | 0.526 | 0.408 | 0.448 | 0.328 | 0.409 |
| + more web text, 3,000 steps | 0.336 | 0.532 | 0.413 | 0.514 | 0.328 | **0.425** |
| + more web text, 8,000 steps | 0.334 | 0.518 | 0.414 | 0.388 | 0.328 | 0.396 |
| average of the 3,000 / 6,000 / 8,000 weights | | | | | | 0.406 |
| KoGPT2 base v2 (skt, 125 M, public) | 0.341 | 0.593 | 0.432 | 0.626 | 0.331 | 0.465 |

- **Lower BPB did not mean a higher KoBEST.** The 3,000-step weights score best; after that SentiNeg (397 items, the noisiest task) fell from 0.514 to 0.388 while BPB kept improving. BoolQ and WiC stay at the always-same-answer floor for every model, KoGPT2 included, so the gap to KoGPT2 (0.04) is COPA and SentiNeg.
- **Chat model** (same SFT on the 8,000-step weights, validation loss 2.49 vs 2.14 before): with lookup and copy-only decoding 118 of 124 held-out Korean articles exact (was 120) and 110 of 120 English (was 114); without lookup 0 exact. The earlier web-text chat model stays the better one to use.

Educational web text and movie reviews (2026-12-25 / 26): 40 of the 120 files of `minpeter/fineweb-2-edu-korean` (FineWeb-2 Korean documents with an education score of 3 or more; the card names no license, the source is ODC-By), same filter as above (548,157 documents kept, 89,665 with personal details and 34,252 duplicates dropped), plus 194,527 NSMC movie reviews (`e9t/nsmc`, CC0; 21 reviews identical to SentiNeg test sentences dropped), plus a 25% sample of the earlier web mix, 110 KoBEST-overlap lines removed, cut to 2.15 GB to fit in memory: 452.8 M train tokens. From the 3,000-step weights above, 8,000 steps of 16,384 tokens (131 M tokens), lr 2e-4, about 23.5 hours on the 4-core CPU at 1,300-1,850 tok/s. Validation BPB on the new mix 1.154 -> 1.064.

| Model | BoolQ | COPA | HellaSwag | SentiNeg | WiC | Mean |
|---|---|---|---|---|---|---|
| + edu web text and reviews, 2,000 steps | 0.334 | 0.531 | 0.401 | 0.422 | 0.328 | 0.403 |
| + edu web text and reviews, 4,000 steps | 0.334 | 0.533 | **0.439** | 0.485 | 0.328 | **0.424** |
| + edu web text and reviews, 6,000 steps | 0.335 | 0.529 | 0.418 | 0.336 | 0.328 | 0.389 |
| + edu web text and reviews, 8,000 steps | 0.335 | 0.536 | 0.428 | 0.386 | 0.328 | 0.403 |
| average of the 4,000 / 6,000 / 8,000 weights | 0.334 | 0.535 | 0.434 | 0.368 | 0.328 | 0.400 |

- **No new best mean.** The 4,000-step weights tie the earlier 3,000-step weights (0.424 vs 0.425). HellaSwag rose to 0.439, above KoGPT2's 0.432; COPA moved little (0.53 vs KoGPT2 0.59).
- **The movie reviews did not fix SentiNeg.** It still swings between 0.34 and 0.49 from one checkpoint to the next, and at 6,000 steps the model gave almost every item the same answer. SentiNeg has 397 items, so it moves the mean more than any other task.


To train `high` on far more text than this CPU can, `colab/Nouslet_High_Korean_Colab.ipynb` runs on a Colab GPU. By default (`DATA_SOURCE = "web"`) it downloads the 120 files of `minpeter/fineweb-2-edu-korean`, the NSMC reviews, the three Korean Wikipedia shards and two English ones, and `scripts/web_corpus.py` writes up to 6 GB of text as shuffled chunk files: the same filter and personal-detail check as above, deduplicated, with every line holding a KoBEST test string of 12 characters or more dropped (and reviews equal to a SentiNeg test sentence). Each chunk goes through `data_prep` on its own with the starting model's tokenizer, so no step holds more than about 1.2 GB of text in memory, and `scripts/token_cache_pack.py` joins the parts into one compressed copy on Google Drive (about 1.3 B tokens). It stores 2 bytes per token instead of 4, then zlib, about 1.45 bytes per token on this text, so about 1.9 GB instead of 5.2 GB. Each session unpacks it to Colab's local disk, and training memory-maps the 2-byte files (`train.u16.bin`). Training continues from the weights in `MyDrive/Nouslet/high/init/` (the 3,000-step web-text weights score best on KoBEST) for one pass over that cache (batch 16 x accumulation 2 = 16,384 tokens per step, fp16 on T4, bf16 on L4/A100) and resumes from Drive after a disconnect. Cell 3b scores the best checkpoint on the full KoBEST set on the GPU (`scripts/kobest_eval.py --device cuda`); then come the same SFT and the q8_0/q4_0 export. `DATA_SOURCE = "wiki"` keeps the earlier Wikipedia-only recipe. The web path was checked end to end on CPU with one web file and a few steps; GPU speed and the resulting score have not been measured yet.

## Third-party data and models

This repository ships no model weights and no third-party datasets. The built-in `starter` corpus is generated from templates written by the project. Scripts can download things at run time, and those have their own licenses:

- **Wikipedia text** (`--dataset wiki-ko` / `wiki-en`, which call `{lang}.wikipedia.org/w/api.php`, or `--dataset hf --hf-dataset wikimedia/wikipedia`) is CC BY-SA 4.0. You download it yourself; it is not redistributed here.
- **Models downloaded by the Colab scripts differ in license.** According to their model-card metadata at the time of writing (the license texts were not reviewed), Qwen3.5-4B (the default on L4/A100) and Qwen2.5-0.5B/1.5B/7B-Instruct are Apache-2.0, but **Qwen2.5-3B-Instruct, which the script selects automatically on a T4, is under the Qwen Research License (non-commercial research; commercial use may not be allowed)**. This repository's code is Apache-2.0, the models you download follow their own licenses. Check the model card before use, and again for anything you publish or sell.

Details are in [NOTICE](NOTICE). Contributing: [CONTRIBUTING.md](CONTRIBUTING.md). Security reports: [SECURITY.md](SECURITY.md).

---

# Nouslet (구 MiniBrain) — 바닥부터 만드는 현대식 미니 LLM (`PyTorch` + `Apple MLX`)

바닥부터 **Byte-Level BPE 토크나이저**, 현대 트랜스포머 블록(`RMSNorm`, `RoPE`, `SwiGLU`, `GQA`, `Muon`), **바이너리 토큰 캐시(`data_prep`)**, **고정 시간 예산 학습(`--time-budget`)**, 그리고 Upstage 논문 **Solar Delta Attention (`SDA`)** · **Hybrid `SDA+GQA`** · **Top-2 MoE**를 직접 구현해 `VAL_BPB`로 실험하는 저장소입니다.

## 모델 크기 3가지 (티어)

| 티어 | 어떤 기기 | 모델 (Q4 파일 크기) |
|---|---|---|
| **low** | 오래된 폰, 저사양 노트북. CPU 1-2코어, RAM 2-4GB, GPU 필요 없음 | `nano`, 약 200만 파라미터 (약 1.1MB) |
| **mid** | 보통 노트북·PC. RAM 8-16GB, 4코어 이상 또는 Apple M 칩, GPU 필요 없음 | `small`, 약 2,600만 파라미터 (약 14MB) |
| **high** | 램이 넉넉한 PC. RAM 12.5GB 이상, 4코어 이상, GPU는 없어도 되지만 있으면 더 빠름 | `base`, 약 8,800만 파라미터 (약 47MB) |

`--tier auto`를 쓰면 기기에 맞는 티어를 골라 줍니다. 학습된 가중치는 이 저장소에 없으므로 직접 학습해야 합니다. 측정값과 자세한 조건은 맨 위 영문 표에 있습니다.

## 설치와 첫 실행 (CPU)

저장소를 내려받은 폴더에서 실행합니다. 아래 `starter` 말뭉치는 내려받기 없이 만들어지는 작은 연습용이라 동작 확인용으로만 쓰세요.
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # macOS는 pip install torch
pip install -e ".[torch]"
python -m minibrain.data_prep --dataset starter --out data/starter --vocab-size 2048
python -m minibrain.train_torch --tier low --data-dir data/starter --save runs/low_starter.pt
```

학습한 모델을 폰에서 돌리는 방법은 영문 [Run on a phone](#run-on-a-phone-own-model)에 있습니다.

## 이름

제품 이름은 Nouslet이지만 파이썬 패키지(`import minibrain`), 실행 파일(`minibrain-rs`), 환경 변수(`MINIBRAIN_*`), 스크립트·노트북 파일 이름은 예전 이름 그대로입니다. 기존 체크포인트와 설정이 계속 동작하게 하기 위해서입니다. PyPI에 있는 `minibrain`은 관계없는 다른 프로젝트이니 이 저장소에서 설치하세요.

## 아키텍처 구성

| 파일 | 역할 |
|---|---|
| `src/minibrain/cli_common.py` | `torch`/`mlx` 무의존 공용 CLI 파서 및 진행률 코사인 학습률 |
| `src/minibrain/bpe.py` | 증분 페어 인덱스 기반 고속 Byte-Level BPE 토크나이저 (UTF-8 무손실) |
| `src/minibrain/data_prep.py` | `starter` / `local` / `wiki-ko`(`exintro=1&exlimit=20`) / `wiki-en` 말뭉치 수집 및 `uint32` 바이너리 캐시 |
| `src/minibrain/config.py` | `micro` · `nano` · `small` · `base` 프리셋 및 `--attn gqa\|sda\|hybrid`, `--mlp swiglu\|relu\|moe` 설정 |
| `src/minibrain/model_torch.py` | PyTorch `ModernGPT` (`GQA`, Upstage `SolarDeltaAttention`, `Hybrid`, `SwiGLU`, `Top-2 MoE`) |
| `src/minibrain/optim_torch.py` | `AdamW` + 5-step Newton-Schulz 직교화 `MuonAdamW` + 메모리 절약용 `Adafactor`(`--optim adafactor`, 선택 사항) |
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

## 4. 단위 테스트

단위 테스트 실행:
```zsh
~/mini-brain/.venv/bin/pytest -q ~/mini-brain/tests
```

다른 체크아웃이 editable로 설치돼 있으면 엉뚱한 소스가 import될 수 있으니 `PYTHONPATH=src python -m pytest -q`로 실행하거나 새 가상환경에서 이 체크아웃을 `pip install -e .` 하세요.

## 5. 라이선스

Apache License 2.0 (`LICENSE`, `NOTICE`). 코어와 low 티어는 무료·공개이며, mid/high 학습 가중치·프리미엄 스킬·자동 튜닝은 별도 패키지가 `minibrain.tiers` 엔트리포인트로 붙을 수 있습니다(위 영문 "License / Open core" 참조). Wikipedia 등 학습 데이터와 Qwen 모델은 각자의 라이선스를 따르며 이 저장소에 포함되지 않습니다.
