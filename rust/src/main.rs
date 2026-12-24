//! CLI entrypoint for minibrain-rs: inspect, tokenize, and run MiniBrain GGUF models on CPU.

use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use minibrain_rs::bpe_train::{
    format_bpe_json, parse_bpe_json, train_bpe, BpeEncoder, FIRST_MERGE_ID,
};
use minibrain_rs::gguf::GgufFile;
use minibrain_rs::hub::PeerHub;
use minibrain_rs::model::LlamaModel;
use minibrain_rs::quant::simd_backend_name;
use minibrain_rs::sampler::{argmax, sample, CopyConstraint, Rng, SampleConfig};
use minibrain_rs::server::json_escape;
use minibrain_rs::tokenizer::{Tokenizer, Utf8StreamDecoder};

mod cli;
use cli::board::cmd_board;
use cli::chat::cmd_chat;
use cli::peer::{cmd_handoff, cmd_mcp, cmd_orchestrate, cmd_peers, cmd_serve};

pub(crate) fn print_usage() {
    eprintln!(
        "Usage:
  minibrain-rs inspect --model <path>
  minibrain-rs tokenize --model <path> --text <str> [--no-bos] [--add-eos] [--json]
  minibrain-rs run --model <path> [options]
  minibrain-rs chat --model <path> [--peers <peers.json>] [--board <board.json>] [--plan-mode rule|llm|board] [--planner <peer>] [--plan-strict] [--review] [--system default|compact|TEXT] [--raw] [sampling options]
  minibrain-rs serve --model <path> [--peers <peers.json>] [--vault <dir>] [--distill <jsonl>] [--board <board.json>] [--auto-shutdown] [--host 127.0.0.1] [--port 8080] [--raw] [--allow-remote]
  minibrain-rs mcp --model <path> [--peers <peers.json>] [--board <board.json>] [--threads T] [--ctx C] [--seed S] [--raw]
  minibrain-rs peers init [--out minibrain.peers.json] [--force]
  minibrain-rs peers list --peers <peers.json>
  minibrain-rs handoff --model <path> [--peers <peers.json>] --task <str> [--peer <name>] [--capability <cap>] [--context <str>] [--json]
  minibrain-rs orchestrate --model <path> [--peers <peers.json>] --task <str> [--context <str>] [--max-subtasks N] [--sequential] [--plan-mode rule|llm|board] [--planner <peer>] [--plan-strict] [--review] [--board <board.json> [--workers N] [--max-attempts N]] [--json]
  minibrain-rs board add [--board <board.json>] --prompt <str> [--title <str>] [--capability C] [--deps 1,2] [--agent <preferred>] [--group G] [--max-attempts N] [--review]
  minibrain-rs board list [--board <board.json>] [--status pending|running|done|failed] [--group G] [--json]
  minibrain-rs board show [--board <board.json>] --id N
  minibrain-rs board claim [--board <board.json>] --agent <name> [--caps code,research] [--group G] [--lease-sec S]
  minibrain-rs board heartbeat|release [--board <board.json>] --id N --agent <name> [--lease-sec S]
  minibrain-rs board complete [--board <board.json>] --id N --agent <name> (--result <str> | --result-file <path>) [--cost-usd F]
  minibrain-rs board fail [--board <board.json>] --id N --agent <name> --error <str> [--cost-usd F]
  minibrain-rs board requeue [--board <board.json>] --id N [--feedback <str>]
  minibrain-rs board review [--board <board.json>] --id N --agent <name> (--approve | --reject) [--feedback <str>] [--cost-usd F]
  minibrain-rs board scorecard [--board <board.json>] [--json]
  minibrain-rs board work [--board <board.json>] --agent <name> [--caps ..] [--group G] [--model <path>] [--peers <peers.json>] [--once] [--idle-exit-sec S]
  minibrain-rs agent-config --model <path> [--port 8787] [--board <board.json>]
  minibrain-rs bpe-train --input <path> --vocab-size <N> [--min-freq <M>] [--pretok legacy|gpt2] --out <bpe.json>
  minibrain-rs bpe-encode --tokenizer <bpe.json> (--input <path> | --docs-framed <path>) --out <tokens.bin> [--add-bos] [--add-eos]

Options for run / chat:
  --prompt <str>         Prompt string (encoded via GGUF tokenizer, run only)
  --token-ids <csv>      Comma-separated token IDs (instead of --prompt, run only)
  --system <str>         System prompt preset ('default'|'compact') or text (chat only)
  --peers <path>         JSON file describing connected agent peers (cli / mcp / http, zero API keys)
  --raw                  Disable ChatML tags and continue raw text directly (chat/serve)
  --max-tokens <N>       Maximum new tokens to generate (default: 64, chat: 128)
  --temperature <F>      Sampling temperature (0 = greedy, default: 0.8, chat: 0.7)
  --top-k <K>            Top-k cutoff (0 = disabled, default: 40)
  --top-p <P>            Nucleus sampling cutoff (default: 0.95)
  --copy-from <text>     Greedy, copy-only answer: it must be a piece of <text> starting at one of its lines
                         (one looked-up passage per line) and ends at a sentence end (run only)
  --copy-from-file <p>   Same, reading the reference text from a file
  --seed <S>             PRNG seed (default: 42)
  --threads <T>          Worker threads for matvec (default: available CPUs)
  --ctx <C>              Override context length
  --no-bos               Do not prepend BOS token (run only)
  --ignore-eos           Continue past EOS token
  --stats                Print timing and KV cache stats to stderr
  --dump-logits-json     Output JSON with prompt ids, last_logits, argmax, generated_ids (run only)"
    );
}

pub(crate) fn next_arg(args: &[String], i: &mut usize, flag: &str) -> Result<String, String> {
    *i += 1;
    args.get(*i)
        .cloned()
        .ok_or_else(|| format!("missing value after {flag}"))
}

pub(crate) fn parse_usize(val: &str, flag: &str) -> Result<usize, String> {
    val.parse::<usize>()
        .map_err(|_| format!("invalid integer for {flag}: {val:?}"))
}

pub(crate) fn parse_f32(val: &str, flag: &str) -> Result<f32, String> {
    val.parse::<f32>()
        .map_err(|_| format!("invalid float for {flag}: {val:?}"))
}

pub(crate) fn parse_f64(val: &str, flag: &str) -> Result<f64, String> {
    val.parse::<f64>()
        .map_err(|_| format!("invalid float for {flag}: {val:?}"))
}

fn cmd_inspect(args: &[String]) -> Result<(), String> {
    let mut model_path: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" => {
                model_path = Some(PathBuf::from(next_arg(args, &mut i, "--model")?))
            }
            "--help" | "-h" => {
                print_usage();
                return Ok(());
            }
            other => return Err(format!("unknown option for inspect: {other}")),
        }
        i += 1;
    }
    let path = model_path.ok_or_else(|| "--model <path> is required".to_string())?;
    let gguf = GgufFile::open(&path)?;
    let file_bytes = gguf.file_bytes();
    let n_tensors = gguf.tensors.len();
    let model = LlamaModel::from_gguf(gguf, None)?;
    let tok = Tokenizer::from_gguf(model.gguf())?;
    let state = model.new_state();
    let qsum: Vec<String> = model
        .quant_summary()
        .into_iter()
        .map(|(k, v)| format!("{k}:{v}"))
        .collect();

    println!("MODEL_NAME={}", model.cfg.name);
    println!("FILE_BYTES={file_bytes}");
    println!("TENSORS={n_tensors} ({})", qsum.join(", "));
    println!(
        "ARCH=llama vocab={} ctx={} n_layer={} n_embd={} n_head={} n_kv_head={} ffn={} tied={} rope_theta={}",
        model.cfg.vocab_size,
        model.cfg.context_length,
        model.cfg.n_layer,
        model.cfg.n_embd,
        model.cfg.n_head,
        model.cfg.n_kv_head,
        model.cfg.ffn_hidden,
        model.cfg.tied_output,
        model.cfg.rope_theta,
    );
    println!(
        "TOKENIZER pre={} vocab={} bos={} eos={} add_bos={}",
        tok.pre_name,
        tok.vocab_size(),
        tok.bos_id,
        tok.eos_id,
        tok.add_bos_default,
    );
    println!(
        "KV_CACHE_KB={:.1}",
        (state.kv_cache_bytes() as f64) / 1024.0
    );
    println!("SIMD={}", simd_backend_name());
    Ok(())
}

fn cmd_tokenize(args: &[String]) -> Result<(), String> {
    let mut model_path: Option<PathBuf> = None;
    let mut text: Option<String> = None;
    let mut no_bos = false;
    let mut add_eos = false;
    let mut json_out = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" => {
                model_path = Some(PathBuf::from(next_arg(args, &mut i, "--model")?))
            }
            "--text" | "-t" => text = Some(next_arg(args, &mut i, "--text")?),
            "--no-bos" => no_bos = true,
            "--add-eos" => add_eos = true,
            "--json" => json_out = true,
            "--help" | "-h" => {
                print_usage();
                return Ok(());
            }
            other => return Err(format!("unknown option for tokenize: {other}")),
        }
        i += 1;
    }

    let path = model_path.ok_or_else(|| "--model <path> is required".to_string())?;
    let input = text.ok_or_else(|| "--text <str> is required".to_string())?;
    let gguf = GgufFile::open(&path)?;
    let tok = Tokenizer::from_gguf(&gguf)?;
    let add_bos = if no_bos { Some(false) } else { None };
    let ids = tok.encode(&input, add_bos, Some(add_eos));

    if json_out {
        let joined: Vec<String> = ids.iter().map(u32::to_string).collect();
        println!("{{\"ids\":[{}]}}", joined.join(","));
    } else {
        let joined: Vec<String> = ids.iter().map(u32::to_string).collect();
        println!("TOKENS={}", joined.join(","));
    }
    Ok(())
}

fn cmd_run(args: &[String]) -> Result<(), String> {
    let mut model_path: Option<PathBuf> = None;
    let mut prompt: Option<String> = None;
    let mut token_ids_csv: Option<String> = None;
    let mut max_tokens: Option<usize> = None;
    let mut temperature = 0.8_f32;
    let mut top_k = 40_usize;
    let mut top_p = 0.95_f32;
    let mut seed = 42_u64;
    let mut threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let mut ctx_override: Option<usize> = None;
    let mut no_bos = false;
    let mut ignore_eos = false;
    let mut stats = false;
    let mut dump_logits_json = false;
    let mut copy_from: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" => {
                model_path = Some(PathBuf::from(next_arg(args, &mut i, "--model")?))
            }
            "--prompt" | "-p" => prompt = Some(next_arg(args, &mut i, "--prompt")?),
            "--token-ids" => token_ids_csv = Some(next_arg(args, &mut i, "--token-ids")?),
            "--max-tokens" | "-n" => {
                let v = next_arg(args, &mut i, "--max-tokens")?;
                max_tokens = Some(parse_usize(&v, "--max-tokens")?);
            }
            "--temperature" => {
                let v = next_arg(args, &mut i, "--temperature")?;
                temperature = parse_f32(&v, "--temperature")?;
            }
            "--top-k" => {
                let v = next_arg(args, &mut i, "--top-k")?;
                top_k = parse_usize(&v, "--top-k")?;
            }
            "--top-p" => {
                let v = next_arg(args, &mut i, "--top-p")?;
                top_p = parse_f32(&v, "--top-p")?;
            }
            "--seed" => {
                let v = next_arg(args, &mut i, "--seed")?;
                seed = v
                    .parse::<u64>()
                    .map_err(|_| format!("invalid u64 for --seed: {v:?}"))?;
            }
            "--threads" => {
                let v = next_arg(args, &mut i, "--threads")?;
                threads = parse_usize(&v, "--threads")?.max(1);
            }
            "--ctx" => {
                let v = next_arg(args, &mut i, "--ctx")?;
                ctx_override = Some(parse_usize(&v, "--ctx")?);
            }
            "--no-bos" => no_bos = true,
            "--ignore-eos" => ignore_eos = true,
            "--stats" => stats = true,
            "--dump-logits-json" => dump_logits_json = true,
            "--copy-from" => copy_from = Some(next_arg(args, &mut i, "--copy-from")?),
            "--copy-from-file" => {
                let p = next_arg(args, &mut i, "--copy-from-file")?;
                copy_from =
                    Some(fs::read_to_string(&p).map_err(|e| format!("--copy-from-file {p}: {e}"))?);
            }
            "--help" | "-h" => {
                print_usage();
                return Ok(());
            }
            other => return Err(format!("unknown option for run: {other}")),
        }
        i += 1;
    }

    if prompt.is_some() && token_ids_csv.is_some() {
        return Err("pass either --prompt or --token-ids, not both".to_string());
    }

    let path = model_path.ok_or_else(|| "--model <path> is required".to_string())?;
    let t_load = Instant::now();
    let gguf = GgufFile::open(&path)?;
    let model = LlamaModel::from_gguf(gguf, ctx_override)?;
    let tok = Tokenizer::from_gguf(model.gguf())?;
    let mut state = model.new_state();
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let prompt_ids: Vec<u32> = if let Some(csv) = token_ids_csv {
        let mut parsed = Vec::new();
        for part in csv.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let tid = part
                .parse::<u32>()
                .map_err(|_| format!("invalid token id {part:?}"))?;
            parsed.push(tid);
        }
        if parsed.is_empty() {
            return Err("--token-ids must contain at least one token id".to_string());
        }
        parsed
    } else {
        let text = prompt.as_deref().unwrap_or("");
        let add_bos = if no_bos { Some(false) } else { None };
        let mut ids = tok.encode(text, add_bos, Some(false));
        if ids.is_empty() {
            ids.push(tok.bos_id);
        }
        ids
    };

    if prompt_ids.len() > state.max_ctx {
        return Err(format!(
            "prompt length {} exceeds context_length {}",
            prompt_ids.len(),
            state.max_ctx
        ));
    }

    let n_gen = max_tokens.unwrap_or(if dump_logits_json { 0 } else { 64 });
    let scfg = SampleConfig {
        temperature,
        top_k,
        top_p,
    };
    let mut rng = Rng::new(seed);

    let t_prefill = Instant::now();
    for (pos, &tid) in prompt_ids.iter().enumerate() {
        model.forward_token(tid, pos, &mut state, threads)?;
    }
    let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

    let last_logits = state.logits.clone();
    let prompt_argmax = argmax(&last_logits);

    let mut generated_ids: Vec<u32> = Vec::with_capacity(n_gen);
    let mut decoder = Utf8StreamDecoder::new();
    let mut stdout = io::stdout().lock();

    if !dump_logits_json && prompt.is_some() {
        // Only print generated continuation cleanly by default (matching LLM CLI conventions)
        stdout.flush().map_err(|e| e.to_string())?;
    }

    let mut copy = copy_from
        .as_deref()
        .map(|r| CopyConstraint::new(r, "<|im_end|>"));
    let t_decode = Instant::now();
    for step in 0..n_gen {
        let next_id = match copy.as_mut() {
            Some(cc) => match cc.pick(&state.logits, top_k.max(64), |t| tok.token_raw_bytes(t)) {
                Some(t) => t,
                None => break,
            },
            None => sample(&state.logits, &scfg, &mut rng),
        };
        if !ignore_eos && copy.is_none() && next_id == tok.eos_id {
            break;
        }
        let mut hide = false;
        if let Some(cc) = copy.as_mut() {
            if cc.push(tok.token_raw_bytes(next_id)) {
                break;
            }
            hide = cc.ending(); // part of the end mark: not printed
        }
        generated_ids.push(next_id);
        if !dump_logits_json && !hide {
            let chunk = decoder.push_bytes(tok.token_raw_bytes(next_id));
            if !chunk.is_empty() {
                write!(stdout, "{chunk}").map_err(|e| e.to_string())?;
                stdout.flush().map_err(|e| e.to_string())?;
            }
        }
        let next_pos = prompt_ids.len() + step;
        if step + 1 < n_gen {
            if next_pos >= state.max_ctx {
                break;
            }
            model.forward_token(next_id, next_pos, &mut state, threads)?;
        }
    }
    let decode_secs = t_decode.elapsed().as_secs_f64();

    if dump_logits_json {
        let id_str: Vec<String> = prompt_ids.iter().map(u32::to_string).collect();
        let gen_str: Vec<String> = generated_ids.iter().map(u32::to_string).collect();
        let logit_str: Vec<String> = last_logits.iter().map(|v| format!("{v}")).collect();
        writeln!(
            stdout,
            "{{\"ids\":[{}],\"argmax\":{},\"generated_ids\":[{}],\"last_logits\":[{}]}}",
            id_str.join(","),
            prompt_argmax,
            gen_str.join(","),
            logit_str.join(","),
        )
        .map_err(|e| e.to_string())?;
    } else {
        let rem = decoder.flush();
        if !rem.is_empty() {
            write!(stdout, "{rem}").map_err(|e| e.to_string())?;
        }
        writeln!(stdout).map_err(|e| e.to_string())?;
    }

    if stats {
        let tok_s = if decode_secs > 0.0 {
            (generated_ids.len() as f64) / decode_secs
        } else {
            0.0
        };
        eprintln!(
            "LOAD_MS={:.2} PREFILL_MS={:.2} PROMPT_TOKENS={} GENERATED_TOKENS={} DECODE_TOK_PER_SEC={:.2} KV_CACHE_KB={:.1} THREADS={} SIMD={}",
            load_ms,
            prefill_ms,
            prompt_ids.len(),
            generated_ids.len(),
            tok_s,
            (state.kv_cache_bytes() as f64) / 1024.0,
            threads,
            simd_backend_name(),
        );
    }

    Ok(())
}

fn cmd_bpe_train(args: &[String]) -> Result<(), String> {
    let mut input_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut vocab_size: usize = 512;
    let mut min_freq: usize = 2;
    let mut pretok = "legacy".to_string();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" | "-i" => {
                input_path = Some(PathBuf::from(next_arg(args, &mut i, "--input")?))
            }
            "--out" | "-o" => out_path = Some(PathBuf::from(next_arg(args, &mut i, "--out")?)),
            "--vocab-size" => {
                let v = next_arg(args, &mut i, "--vocab-size")?;
                vocab_size = parse_usize(&v, "--vocab-size")?;
            }
            "--min-freq" => {
                let v = next_arg(args, &mut i, "--min-freq")?;
                min_freq = parse_usize(&v, "--min-freq")?;
            }
            "--pretok" => pretok = next_arg(args, &mut i, "--pretok")?,
            "--help" | "-h" => {
                print_usage();
                return Ok(());
            }
            other => return Err(format!("unknown option for bpe-train: {other}")),
        }
        i += 1;
    }

    let in_p = input_path.ok_or_else(|| "--input <path> is required".to_string())?;
    let out_p = out_path.ok_or_else(|| "--out <bpe.json> is required".to_string())?;
    let text = fs::read_to_string(&in_p)
        .map_err(|e| format!("failed reading input {}: {e}", in_p.display()))?;

    let t0 = Instant::now();
    let merges = train_bpe(&text, vocab_size, min_freq, &pretok)?;
    let json = format_bpe_json(&merges, &pretok);
    if let Some(parent) = out_p.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed creating parent dir {}: {e}", parent.display()))?;
        }
    }
    fs::write(&out_p, json.as_bytes())
        .map_err(|e| format!("failed writing {}: {e}", out_p.display()))?;

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let actual_vocab = (FIRST_MERGE_ID as usize) + merges.len();
    println!(
        "MERGES={} VOCAB_SIZE={} PRETOK={} ELAPSED_MS={:.2}",
        merges.len(),
        actual_vocab,
        pretok,
        elapsed_ms
    );
    Ok(())
}

fn cmd_bpe_encode(args: &[String]) -> Result<(), String> {
    let mut tok_path: Option<PathBuf> = None;
    let mut input_path: Option<PathBuf> = None;
    let mut docs_framed_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut add_bos = false;
    let mut add_eos = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--tokenizer" | "-t" => {
                tok_path = Some(PathBuf::from(next_arg(args, &mut i, "--tokenizer")?))
            }
            "--input" | "-i" => {
                input_path = Some(PathBuf::from(next_arg(args, &mut i, "--input")?))
            }
            "--docs-framed" => {
                docs_framed_path = Some(PathBuf::from(next_arg(args, &mut i, "--docs-framed")?))
            }
            "--out" | "-o" => out_path = Some(PathBuf::from(next_arg(args, &mut i, "--out")?)),
            "--add-bos" => add_bos = true,
            "--add-eos" => add_eos = true,
            "--help" | "-h" => {
                print_usage();
                return Ok(());
            }
            other => return Err(format!("unknown option for bpe-encode: {other}")),
        }
        i += 1;
    }

    if input_path.is_some() && docs_framed_path.is_some() {
        return Err("pass either --input or --docs-framed, not both".to_string());
    }
    let tok_p = tok_path.ok_or_else(|| "--tokenizer <bpe.json> is required".to_string())?;
    let out_p = out_path.ok_or_else(|| "--out <tokens.bin> is required".to_string())?;

    let tok_json = fs::read_to_string(&tok_p)
        .map_err(|e| format!("failed reading tokenizer {}: {e}", tok_p.display()))?;
    let (pretok, merges) = parse_bpe_json(&tok_json)?;
    let mut enc = BpeEncoder::new(pretok, &merges)?;

    if let Some(parent) = out_p.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed creating parent dir {}: {e}", parent.display()))?;
        }
    }
    let out_file = File::create(&out_p)
        .map_err(|e| format!("failed creating output {}: {e}", out_p.display()))?;
    let mut writer = BufWriter::with_capacity(1 << 20, out_file);

    let (tokens, target_bytes) = if let Some(framed_p) = docs_framed_path {
        let framed = fs::read(&framed_p)
            .map_err(|e| format!("failed reading framed docs {}: {e}", framed_p.display()))?;
        enc.encode_framed_docs(&framed, &mut writer)?
    } else if let Some(in_p) = input_path {
        let text = fs::read_to_string(&in_p)
            .map_err(|e| format!("failed reading input {}: {e}", in_p.display()))?;
        let mut first_token = None;
        let (nt, mut nb) =
            enc.encode_into_writer(&text, add_bos, add_eos, &mut writer, &mut first_token)?;
        if let Some(ft) = first_token {
            nb = nb.saturating_sub(enc.token_byte_len(ft));
        }
        (nt, nb)
    } else {
        return Err("either --input <path> or --docs-framed <path> is required".to_string());
    };

    writer
        .flush()
        .map_err(|e| format!("failed flushing output {}: {e}", out_p.display()))?;
    println!("TOKENS={tokens} TARGET_BYTES={target_bytes}");
    Ok(())
}

pub(crate) fn load_peers_opt(peers_path: Option<&PathBuf>) -> Result<PeerHub, String> {
    match peers_path {
        Some(p) => PeerHub::from_file(p),
        None => Ok(PeerHub::empty()),
    }
}

fn cmd_agent_config(args: &[String]) -> Result<(), String> {
    let mut model_path: Option<PathBuf> = None;
    let mut board_path: Option<PathBuf> = None;
    let mut port: u16 = 8787;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" => {
                model_path = Some(PathBuf::from(next_arg(args, &mut i, "--model")?))
            }
            "--board" => board_path = Some(PathBuf::from(next_arg(args, &mut i, "--board")?)),
            "--port" => {
                let v = next_arg(args, &mut i, "--port")?;
                port = v
                    .parse::<u16>()
                    .map_err(|_| format!("invalid port for --port: {v:?}"))?;
            }
            "--help" | "-h" => {
                print_usage();
                return Ok(());
            }
            other => return Err(format!("unknown option for agent-config: {other}")),
        }
        i += 1;
    }

    let model = model_path.ok_or_else(|| "--model <path> is required".to_string())?;
    let model_abs = fs::canonicalize(&model).unwrap_or(model);
    let exe = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("minibrain-rs"));
    let exe_str = json_escape(&exe.to_string_lossy());
    let model_str = json_escape(&model_abs.to_string_lossy());
    let base_url = format!("http://127.0.0.1:{port}");
    let (mcp_board_arg, start_board_arg) = match board_path {
        Some(bp) => {
            let bp_abs = fs::canonicalize(&bp).unwrap_or_else(|_| {
                if bp.is_absolute() {
                    bp
                } else {
                    std::env::current_dir().map(|d| d.join(&bp)).unwrap_or(bp)
                }
            });
            let board_str = json_escape(&bp_abs.to_string_lossy());
            (
                format!(", \"--board\", \"{board_str}\""),
                format!(" --board {board_str}"),
            )
        }
        None => (String::new(), String::new()),
    };

    println!(
        "{{\n  \"mcpServers\": {{\n    \"minibrain\": {{\n      \"command\": \"{exe_str}\",\n      \"args\": [\"mcp\", \"--model\", \"{model_str}\"{mcp_board_arg}]\n    }}\n  }},\n  \"openai_compatible\": {{\n    \"start_command\": \"{exe_str} serve --model {model_str}{start_board_arg} --port {port}\",\n    \"base_url\": \"{base_url}/v1\",\n    \"api_key\": \"minibrain-local\",\n    \"model\": \"minibrain\"\n  }},\n  \"a2a_agent_card\": \"{base_url}/.well-known/agent.json\"\n}}"
    );
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        print_usage();
        return ExitCode::from(2);
    }
    let res = match args[1].as_str() {
        "inspect" => cmd_inspect(&args[2..]),
        "tokenize" => cmd_tokenize(&args[2..]),
        "run" => cmd_run(&args[2..]),
        "chat" => cmd_chat(&args[2..]),
        "serve" => cmd_serve(&args[2..]),
        "mcp" => cmd_mcp(&args[2..]),
        "peers" => cmd_peers(&args[2..]),
        "handoff" => cmd_handoff(&args[2..]),
        "orchestrate" => cmd_orchestrate(&args[2..]),
        "board" => cmd_board(&args[2..]),
        "agent-config" => cmd_agent_config(&args[2..]),
        "bpe-train" => cmd_bpe_train(&args[2..]),
        "bpe-encode" => cmd_bpe_encode(&args[2..]),
        "--help" | "-h" => {
            print_usage();
            Ok(())
        }
        other => Err(format!("unknown subcommand {other:?}")),
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("ERROR: {msg}");
            ExitCode::from(1)
        }
    }
}
