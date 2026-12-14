//! CLI entrypoint for minibrain-rs: inspect, tokenize, and run MiniBrain GGUF models on CPU.

use std::fs::{self, File};
use std::io::{self, BufRead, BufWriter, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use minibrain_rs::bpe_train::{
    format_bpe_json, parse_bpe_json, train_bpe, BpeEncoder, FIRST_MERGE_ID,
};
use minibrain_rs::chat::{
    encode_messages_fit, generate_reply, resolve_system_prompt, ChatMessage, GenerateConfig,
    InferenceSession,
};
use minibrain_rs::gguf::GgufFile;
use minibrain_rs::hub::{
    format_handoff_result_json, parse_at_mention, summarize_history, HandoffPacket, PeerHub,
};
use minibrain_rs::mcp::{run_mcp_io, McpConfig};
use minibrain_rs::model::LlamaModel;
use minibrain_rs::orchestrator::{format_orchestration_json, orchestrate, OrchestrateConfig};
use minibrain_rs::quant::simd_backend_name;
use minibrain_rs::sampler::{argmax, sample, Rng, SampleConfig};
use minibrain_rs::server::{json_escape, serve, ServeConfig};
use minibrain_rs::tokenizer::{Tokenizer, Utf8StreamDecoder};

fn print_usage() {
    eprintln!(
        "Usage:
  minibrain-rs inspect --model <path>
  minibrain-rs tokenize --model <path> --text <str> [--no-bos] [--add-eos] [--json]
  minibrain-rs run --model <path> [options]
  minibrain-rs chat --model <path> [--peers <peers.json>] [--system default|compact|TEXT] [--raw] [sampling options]
  minibrain-rs serve --model <path> [--peers <peers.json>] [--vault <dir>] [--auto-shutdown] [--host 127.0.0.1] [--port 8080] [--raw] [--allow-remote]
  minibrain-rs mcp --model <path> [--peers <peers.json>] [--threads T] [--ctx C] [--seed S] [--raw]
  minibrain-rs peers init [--out minibrain.peers.json]
  minibrain-rs peers list --peers <peers.json>
  minibrain-rs handoff --model <path> [--peers <peers.json>] --task <str> [--peer <name>] [--capability <cap>] [--context <str>] [--json]
  minibrain-rs orchestrate --model <path> [--peers <peers.json>] --task <str> [--context <str>] [--max-subtasks N] [--sequential] [--json]
  minibrain-rs agent-config --model <path> [--port 8787]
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
  --seed <S>             PRNG seed (default: 42)
  --threads <T>          Worker threads for matvec (default: available CPUs)
  --ctx <C>              Override context length
  --no-bos               Do not prepend BOS token (run only)
  --ignore-eos           Continue past EOS token
  --stats                Print timing and KV cache stats to stderr
  --dump-logits-json     Output JSON with prompt ids, last_logits, argmax, generated_ids (run only)"
    );
}

fn next_arg(args: &[String], i: &mut usize, flag: &str) -> Result<String, String> {
    *i += 1;
    args.get(*i)
        .cloned()
        .ok_or_else(|| format!("missing value after {flag}"))
}

fn parse_usize(val: &str, flag: &str) -> Result<usize, String> {
    val.parse::<usize>()
        .map_err(|_| format!("invalid integer for {flag}: {val:?}"))
}

fn parse_f32(val: &str, flag: &str) -> Result<f32, String> {
    val.parse::<f32>()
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

    let t_decode = Instant::now();
    for step in 0..n_gen {
        let next_id = sample(&state.logits, &scfg, &mut rng);
        if !ignore_eos && next_id == tok.eos_id {
            break;
        }
        generated_ids.push(next_id);
        if !dump_logits_json {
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

fn load_peers_opt(peers_path: Option<&PathBuf>) -> Result<PeerHub, String> {
    match peers_path {
        Some(p) => PeerHub::from_file(p),
        None => Ok(PeerHub::empty()),
    }
}

fn cmd_chat(args: &[String]) -> Result<(), String> {
    let mut model_path: Option<PathBuf> = None;
    let mut peers_path: Option<PathBuf> = None;
    let mut system_arg: Option<String> = None;
    let mut raw_mode = false;
    let mut max_tokens: usize = 128;
    let mut temperature = 0.7_f32;
    let mut top_k = 40_usize;
    let mut top_p = 0.95_f32;
    let mut seed = 42_u64;
    let mut threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let mut ctx_override: Option<usize> = None;
    let mut ignore_eos = false;
    let mut show_stats = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" => {
                model_path = Some(PathBuf::from(next_arg(args, &mut i, "--model")?))
            }
            "--peers" => peers_path = Some(PathBuf::from(next_arg(args, &mut i, "--peers")?)),
            "--system" => system_arg = Some(next_arg(args, &mut i, "--system")?),
            "--raw" => raw_mode = true,
            "--max-tokens" | "-n" => {
                let v = next_arg(args, &mut i, "--max-tokens")?;
                max_tokens = parse_usize(&v, "--max-tokens")?;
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
            "--ignore-eos" => ignore_eos = true,
            "--stats" => show_stats = true,
            "--help" | "-h" => {
                print_usage();
                return Ok(());
            }
            other => return Err(format!("unknown option for chat: {other}")),
        }
        i += 1;
    }

    let path = model_path.ok_or_else(|| "--model <path> is required".to_string())?;
    let peers = load_peers_opt(peers_path.as_ref())?;
    let system_prompt = match system_arg {
        Some(s) => Some(resolve_system_prompt(&s)?),
        None => None,
    };

    let gguf = GgufFile::open(&path)?;
    let model = LlamaModel::from_gguf(gguf, ctx_override)?;
    let tok = Tokenizer::from_gguf(model.gguf())?;
    let mut session = InferenceSession::new(&model, seed);

    let mut messages: Vec<ChatMessage> = Vec::new();
    if let Some(ref sys) = system_prompt {
        messages.push(ChatMessage {
            role: "system".to_string(),
            content: sys.clone(),
        });
    }

    eprintln!(
        "MiniBrain chat ready: model={} ctx={} simd={} mode={} peers={} (commands: /peers, @peer, /delegate, /reset, /stats, /quit)",
        model.cfg.name,
        model.cfg.context_length,
        simd_backend_name(),
        if raw_mode { "raw" } else { "chatml" },
        peers.peers.len()
    );

    let gcfg = GenerateConfig {
        max_tokens,
        sample: SampleConfig {
            temperature,
            top_k,
            top_p,
        },
        threads,
        raw_mode,
        ignore_eos,
    };

    let stdin = io::stdin();
    let mut reader = stdin.lock();
    let mut stdout = io::stdout().lock();
    let mut last_stats = String::new();
    let mut line = String::new();

    loop {
        write!(stdout, "> ").map_err(|e| e.to_string())?;
        stdout.flush().map_err(|e| e.to_string())?;
        line.clear();
        let n = reader.read_line(&mut line).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed == "/quit" || trimmed == "/exit" {
            break;
        }
        if trimmed == "/reset" {
            messages.clear();
            if let Some(ref sys) = system_prompt {
                messages.push(ChatMessage {
                    role: "system".to_string(),
                    content: sys.clone(),
                });
            }
            session.reset_cache();
            writeln!(stdout, "[session reset]").map_err(|e| e.to_string())?;
            continue;
        }
        if trimmed == "/stats" {
            if last_stats.is_empty() {
                writeln!(stdout, "[no generation yet]").map_err(|e| e.to_string())?;
            } else {
                writeln!(stdout, "{last_stats}").map_err(|e| e.to_string())?;
            }
            continue;
        }
        if trimmed == "/peers" {
            writeln!(stdout, "{}", peers.to_summary_json()).map_err(|e| e.to_string())?;
            continue;
        }

        // Check for `@team <task>`, `/team <task>`, or `/plan <task>` parallel orchestration
        if let Some(team_task) = trimmed
            .strip_prefix("@team ")
            .or_else(|| trimmed.strip_prefix("/team "))
            .or_else(|| trimmed.strip_prefix("/plan "))
        {
            let task = team_task.trim().to_string();
            if task.is_empty() {
                writeln!(stdout, "[usage: @team <complex task>]").map_err(|e| e.to_string())?;
                continue;
            }
            let ctx_summary = summarize_history(&messages, 6, 1200);
            let ocfg = OrchestrateConfig {
                max_subtasks: 4,
                parallel: true,
                source_agent: "minibrain-chat".to_string(),
            };
            let ores = orchestrate(&peers, &task, &ctx_summary, &ocfg, |prompt| {
                let mut local_msgs = messages.clone();
                local_msgs.push(ChatMessage {
                    role: "user".to_string(),
                    content: prompt.to_string(),
                });
                let pids = encode_messages_fit(&tok, &local_msgs, raw_mode, session.state.max_ctx);
                let r = generate_reply(&model, &tok, &mut session, &pids, &gcfg, |_| Ok(()))?;
                Ok(r.text)
            })?;
            let summary_agents: Vec<String> = ores
                .outcomes
                .iter()
                .map(|o| format!("{}({})", o.handled_by, o.capability))
                .collect();
            eprintln!(
                "[team: {} subtasks | {:.0}ms | {}]",
                ores.outcomes.len(),
                ores.total_ms,
                summary_agents.join(" + ")
            );
            writeln!(stdout, "{}", ores.final_reply).map_err(|e| e.to_string())?;
            messages.push(ChatMessage {
                role: "user".to_string(),
                content: task,
            });
            messages.push(ChatMessage {
                role: "assistant".to_string(),
                content: ores.final_reply,
            });
            continue;
        }

        // Check for `@<peer> <task>`, `@auto <task>`, or `/delegate <cap> <task>`
        let delegated: Option<(Option<String>, Option<String>, String)> =
            if let Some((peer, task)) = parse_at_mention(trimmed) {
                if peer.eq_ignore_ascii_case("auto") {
                    Some((None, None, task))
                } else {
                    Some((Some(peer), None, task))
                }
            } else if let Some(rest) = trimmed.strip_prefix("/delegate ") {
                let mut parts = rest.trim().splitn(2, char::is_whitespace);
                let cap = parts.next().unwrap_or("").trim().to_string();
                let task = parts.next().unwrap_or("").trim().to_string();
                if cap.is_empty() || task.is_empty() {
                    writeln!(stdout, "[usage: /delegate <capability> <task>]")
                        .map_err(|e| e.to_string())?;
                    continue;
                }
                Some((None, Some(cap), task))
            } else {
                None
            };

        if let Some((req_peer, req_cap, task)) = delegated {
            let ctx_summary = summarize_history(&messages, 6, 1200);
            let packet = HandoffPacket {
                task: task.clone(),
                context_summary: ctx_summary,
                requested_peer: req_peer,
                target_capability: req_cap,
                source_agent: "minibrain-chat".to_string(),
            };
            let hres = peers.dispatch_with_fallback(&packet, |prompt| {
                let mut local_msgs = messages.clone();
                local_msgs.push(ChatMessage {
                    role: "user".to_string(),
                    content: prompt.to_string(),
                });
                let pids = encode_messages_fit(&tok, &local_msgs, raw_mode, session.state.max_ctx);
                let r = generate_reply(&model, &tok, &mut session, &pids, &gcfg, |_| Ok(()))?;
                Ok(r.text)
            })?;
            eprintln!(
                "[handled by {} | cap={} | fallback={}]",
                hres.handled_by, hres.capability, hres.fallback_used
            );
            writeln!(stdout, "{}", hres.reply).map_err(|e| e.to_string())?;
            messages.push(ChatMessage {
                role: "user".to_string(),
                content: task,
            });
            messages.push(ChatMessage {
                role: "assistant".to_string(),
                content: hres.reply,
            });
            continue;
        }

        messages.push(ChatMessage {
            role: "user".to_string(),
            content: trimmed.to_string(),
        });
        let prompt_ids = encode_messages_fit(&tok, &messages, raw_mode, session.state.max_ctx);
        let res = generate_reply(&model, &tok, &mut session, &prompt_ids, &gcfg, |chunk| {
            write!(stdout, "{chunk}").map_err(|e| e.to_string())?;
            stdout.flush().map_err(|e| e.to_string())
        })?;
        writeln!(stdout).map_err(|e| e.to_string())?;

        messages.push(ChatMessage {
            role: "assistant".to_string(),
            content: res.text,
        });
        let tok_s = if res.decode_ms > 0.0 {
            (res.generated_tokens as f64) / (res.decode_ms / 1000.0)
        } else {
            0.0
        };
        last_stats = format!(
            "PROMPT_TOKENS={} CACHED_PREFIX={} GENERATED_TOKENS={} PREFILL_MS={:.2} DECODE_TOK_PER_SEC={:.2} SIMD={}",
            res.prompt_tokens,
            res.cached_prefix_tokens,
            res.generated_tokens,
            res.prefill_ms,
            tok_s,
            simd_backend_name(),
        );
        if show_stats {
            eprintln!("{last_stats}");
        }
    }
    Ok(())
}

fn cmd_serve(args: &[String]) -> Result<(), String> {
    let mut model_path: Option<PathBuf> = None;
    let mut peers_path: Option<PathBuf> = None;
    let mut vault_dir: Option<PathBuf> = None;
    let mut host = "127.0.0.1".to_string();
    let mut port: u16 = 8080;
    let mut threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let mut ctx_override: Option<usize> = None;
    let mut seed = 42_u64;
    let mut default_raw = false;
    let mut allow_remote = false;
    let mut auto_shutdown = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" => {
                model_path = Some(PathBuf::from(next_arg(args, &mut i, "--model")?))
            }
            "--peers" => peers_path = Some(PathBuf::from(next_arg(args, &mut i, "--peers")?)),
            "--vault" => vault_dir = Some(PathBuf::from(next_arg(args, &mut i, "--vault")?)),
            "--host" => host = next_arg(args, &mut i, "--host")?,
            "--port" => {
                let v = next_arg(args, &mut i, "--port")?;
                port = v
                    .parse::<u16>()
                    .map_err(|_| format!("invalid port for --port: {v:?}"))?;
            }
            "--threads" => {
                let v = next_arg(args, &mut i, "--threads")?;
                threads = parse_usize(&v, "--threads")?.max(1);
            }
            "--ctx" => {
                let v = next_arg(args, &mut i, "--ctx")?;
                ctx_override = Some(parse_usize(&v, "--ctx")?);
            }
            "--seed" => {
                let v = next_arg(args, &mut i, "--seed")?;
                seed = v
                    .parse::<u64>()
                    .map_err(|_| format!("invalid u64 for --seed: {v:?}"))?;
            }
            "--raw" => default_raw = true,
            "--allow-remote" => allow_remote = true,
            "--auto-shutdown" => auto_shutdown = true,
            "--help" | "-h" => {
                print_usage();
                return Ok(());
            }
            other => return Err(format!("unknown option for serve: {other}")),
        }
        i += 1;
    }

    let path = model_path.ok_or_else(|| "--model <path> is required".to_string())?;
    let peers = load_peers_opt(peers_path.as_ref())?;
    let gguf = GgufFile::open(&path)?;
    let model = LlamaModel::from_gguf(gguf, ctx_override)?;
    let tok = Tokenizer::from_gguf(model.gguf())?;

    let cfg = ServeConfig {
        host,
        port,
        threads,
        default_raw,
        allow_remote,
        seed,
        peers,
        vault_dir,
        auto_shutdown,
    };
    serve(&model, &tok, &cfg)
}

fn cmd_mcp(args: &[String]) -> Result<(), String> {
    let mut model_path: Option<PathBuf> = None;
    let mut peers_path: Option<PathBuf> = None;
    let mut threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let mut ctx_override: Option<usize> = None;
    let mut seed = 42_u64;
    let mut default_raw = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" => {
                model_path = Some(PathBuf::from(next_arg(args, &mut i, "--model")?))
            }
            "--peers" => peers_path = Some(PathBuf::from(next_arg(args, &mut i, "--peers")?)),
            "--threads" => {
                let v = next_arg(args, &mut i, "--threads")?;
                threads = parse_usize(&v, "--threads")?.max(1);
            }
            "--ctx" => {
                let v = next_arg(args, &mut i, "--ctx")?;
                ctx_override = Some(parse_usize(&v, "--ctx")?);
            }
            "--seed" => {
                let v = next_arg(args, &mut i, "--seed")?;
                seed = v
                    .parse::<u64>()
                    .map_err(|_| format!("invalid u64 for --seed: {v:?}"))?;
            }
            "--raw" => default_raw = true,
            "--help" | "-h" => {
                print_usage();
                return Ok(());
            }
            other => return Err(format!("unknown option for mcp: {other}")),
        }
        i += 1;
    }

    let path = model_path.ok_or_else(|| "--model <path> is required".to_string())?;
    let peers = load_peers_opt(peers_path.as_ref())?;
    let gguf = GgufFile::open(&path)?;
    let model = LlamaModel::from_gguf(gguf, ctx_override)?;
    let tok = Tokenizer::from_gguf(model.gguf())?;

    let cfg = McpConfig {
        threads,
        default_raw,
        seed,
        peers,
    };
    let stdin = io::stdin();
    let stdout = io::stdout();
    run_mcp_io(stdin.lock(), stdout.lock(), &model, &tok, &cfg)
}

fn cmd_peers(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("peers requires a subcommand: 'init' or 'list'".to_string());
    }
    match args[0].as_str() {
        "init" => {
            let mut out_path = PathBuf::from("minibrain.peers.json");
            let mut force = false;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--out" | "-o" => {
                        out_path = PathBuf::from(next_arg(args, &mut i, "--out")?);
                    }
                    "--force" => force = true,
                    "--help" | "-h" => {
                        print_usage();
                        return Ok(());
                    }
                    other => return Err(format!("unknown option for peers init: {other}")),
                }
                i += 1;
            }
            if out_path.exists() && !force {
                return Err(format!(
                    "{} already exists (pass --force to overwrite)",
                    out_path.display()
                ));
            }
            if let Some(parent) = out_path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent).map_err(|e| {
                        format!("failed creating parent dir {}: {e}", parent.display())
                    })?;
                }
            }
            let template = PeerHub::discover_template_json();
            fs::write(&out_path, template.as_bytes())
                .map_err(|e| format!("failed writing {}: {e}", out_path.display()))?;
            println!("WROTE_PEERS={}", out_path.display());
            Ok(())
        }
        "list" => {
            let mut peers_path = PathBuf::from("minibrain.peers.json");
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--peers" => peers_path = PathBuf::from(next_arg(args, &mut i, "--peers")?),
                    "--help" | "-h" => {
                        print_usage();
                        return Ok(());
                    }
                    other => return Err(format!("unknown option for peers list: {other}")),
                }
                i += 1;
            }
            let hub = PeerHub::from_file(&peers_path)?;
            println!("{}", hub.to_summary_json());
            Ok(())
        }
        "--help" | "-h" => {
            print_usage();
            Ok(())
        }
        other => Err(format!(
            "unknown peers subcommand {other:?} (expected 'init' or 'list')"
        )),
    }
}

fn cmd_handoff(args: &[String]) -> Result<(), String> {
    let mut model_path: Option<PathBuf> = None;
    let mut peers_path: Option<PathBuf> = None;
    let mut task: Option<String> = None;
    let mut peer: Option<String> = None;
    let mut capability: Option<String> = None;
    let mut context = String::new();
    let mut max_tokens: usize = 128;
    let mut temperature = 0.7_f32;
    let mut threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let mut seed = 42_u64;
    let mut json_out = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" => {
                model_path = Some(PathBuf::from(next_arg(args, &mut i, "--model")?))
            }
            "--peers" => peers_path = Some(PathBuf::from(next_arg(args, &mut i, "--peers")?)),
            "--task" | "-t" => task = Some(next_arg(args, &mut i, "--task")?),
            "--peer" => peer = Some(next_arg(args, &mut i, "--peer")?),
            "--capability" | "--cap" => capability = Some(next_arg(args, &mut i, "--capability")?),
            "--context" => context = next_arg(args, &mut i, "--context")?,
            "--max-tokens" | "-n" => {
                let v = next_arg(args, &mut i, "--max-tokens")?;
                max_tokens = parse_usize(&v, "--max-tokens")?;
            }
            "--temperature" => {
                let v = next_arg(args, &mut i, "--temperature")?;
                temperature = parse_f32(&v, "--temperature")?;
            }
            "--threads" => {
                let v = next_arg(args, &mut i, "--threads")?;
                threads = parse_usize(&v, "--threads")?.max(1);
            }
            "--seed" => {
                let v = next_arg(args, &mut i, "--seed")?;
                seed = v
                    .parse::<u64>()
                    .map_err(|_| format!("invalid u64 for --seed: {v:?}"))?;
            }
            "--json" => json_out = true,
            "--help" | "-h" => {
                print_usage();
                return Ok(());
            }
            other => return Err(format!("unknown option for handoff: {other}")),
        }
        i += 1;
    }

    let path = model_path.ok_or_else(|| "--model <path> is required".to_string())?;
    let task_str = task.ok_or_else(|| "--task <str> is required".to_string())?;
    let peers = load_peers_opt(peers_path.as_ref())?;
    let gguf = GgufFile::open(&path)?;
    let model = LlamaModel::from_gguf(gguf, None)?;
    let tok = Tokenizer::from_gguf(model.gguf())?;

    let packet = HandoffPacket {
        task: task_str,
        context_summary: context,
        requested_peer: peer,
        target_capability: capability,
        source_agent: "minibrain-cli".to_string(),
    };

    let hres = peers.dispatch_with_fallback(&packet, |prompt| {
        let mut session = InferenceSession::new(&model, seed);
        let msgs = vec![ChatMessage {
            role: "user".to_string(),
            content: prompt.to_string(),
        }];
        let pids = encode_messages_fit(&tok, &msgs, false, session.state.max_ctx);
        let gcfg = GenerateConfig {
            max_tokens,
            sample: SampleConfig {
                temperature,
                top_k: 40,
                top_p: 0.95,
            },
            threads,
            raw_mode: false,
            ignore_eos: false,
        };
        let r = generate_reply(&model, &tok, &mut session, &pids, &gcfg, |_| Ok(()))?;
        Ok(r.text)
    })?;

    if json_out {
        println!("{}", format_handoff_result_json(&hres));
    } else {
        eprintln!(
            "HANDLED_BY={} CAPABILITY={} FALLBACK={}",
            hres.handled_by, hres.capability, hres.fallback_used
        );
        println!("{}", hres.reply);
    }
    Ok(())
}

fn cmd_orchestrate(args: &[String]) -> Result<(), String> {
    let mut model_path: Option<PathBuf> = None;
    let mut peers_path: Option<PathBuf> = None;
    let mut task: Option<String> = None;
    let mut context = String::new();
    let mut max_subtasks: usize = 4;
    let mut parallel = true;
    let mut max_tokens: usize = 128;
    let mut temperature = 0.7_f32;
    let mut threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let mut seed = 42_u64;
    let mut json_out = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" => {
                model_path = Some(PathBuf::from(next_arg(args, &mut i, "--model")?))
            }
            "--peers" => peers_path = Some(PathBuf::from(next_arg(args, &mut i, "--peers")?)),
            "--task" | "-t" => task = Some(next_arg(args, &mut i, "--task")?),
            "--context" => context = next_arg(args, &mut i, "--context")?,
            "--max-subtasks" => {
                let v = next_arg(args, &mut i, "--max-subtasks")?;
                max_subtasks = parse_usize(&v, "--max-subtasks")?.clamp(1, 8);
            }
            "--sequential" => parallel = false,
            "--max-tokens" | "-n" => {
                let v = next_arg(args, &mut i, "--max-tokens")?;
                max_tokens = parse_usize(&v, "--max-tokens")?;
            }
            "--temperature" => {
                let v = next_arg(args, &mut i, "--temperature")?;
                temperature = parse_f32(&v, "--temperature")?;
            }
            "--threads" => {
                let v = next_arg(args, &mut i, "--threads")?;
                threads = parse_usize(&v, "--threads")?.max(1);
            }
            "--seed" => {
                let v = next_arg(args, &mut i, "--seed")?;
                seed = v
                    .parse::<u64>()
                    .map_err(|_| format!("invalid u64 for --seed: {v:?}"))?;
            }
            "--json" => json_out = true,
            "--help" | "-h" => {
                print_usage();
                return Ok(());
            }
            other => return Err(format!("unknown option for orchestrate: {other}")),
        }
        i += 1;
    }

    let path = model_path.ok_or_else(|| "--model <path> is required".to_string())?;
    let task_str = task.ok_or_else(|| "--task <str> is required".to_string())?;
    let peers = load_peers_opt(peers_path.as_ref())?;
    let gguf = GgufFile::open(&path)?;
    let model = LlamaModel::from_gguf(gguf, None)?;
    let tok = Tokenizer::from_gguf(model.gguf())?;

    let ocfg = OrchestrateConfig {
        max_subtasks,
        parallel,
        source_agent: "minibrain-cli".to_string(),
    };
    let mut session = InferenceSession::new(&model, seed);
    let gcfg = GenerateConfig {
        max_tokens,
        sample: SampleConfig {
            temperature,
            top_k: 40,
            top_p: 0.95,
        },
        threads,
        raw_mode: false,
        ignore_eos: false,
    };

    let ores = orchestrate(&peers, &task_str, &context, &ocfg, |prompt| {
        let msgs = vec![ChatMessage {
            role: "user".to_string(),
            content: prompt.to_string(),
        }];
        let pids = encode_messages_fit(&tok, &msgs, false, session.state.max_ctx);
        let r = generate_reply(&model, &tok, &mut session, &pids, &gcfg, |_| Ok(()))?;
        Ok(r.text)
    })?;

    if json_out {
        println!("{}", format_orchestration_json(&ores));
    } else {
        let agents: Vec<String> = ores
            .outcomes
            .iter()
            .map(|o| format!("{}({})", o.handled_by, o.capability))
            .collect();
        eprintln!(
            "SUBTASKS={} TOTAL_MS={:.1} AGENTS={}",
            ores.outcomes.len(),
            ores.total_ms,
            agents.join(",")
        );
        println!("{}", ores.final_reply);
    }
    Ok(())
}

fn cmd_agent_config(args: &[String]) -> Result<(), String> {
    let mut model_path: Option<PathBuf> = None;
    let mut port: u16 = 8787;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" => {
                model_path = Some(PathBuf::from(next_arg(args, &mut i, "--model")?))
            }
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

    println!(
        "{{\n  \"mcpServers\": {{\n    \"minibrain\": {{\n      \"command\": \"{exe_str}\",\n      \"args\": [\"mcp\", \"--model\", \"{model_str}\"]\n    }}\n  }},\n  \"openai_compatible\": {{\n    \"start_command\": \"{exe_str} serve --model {model_str} --port {port}\",\n    \"base_url\": \"{base_url}/v1\",\n    \"api_key\": \"minibrain-local\",\n    \"model\": \"minibrain\"\n  }},\n  \"a2a_agent_card\": \"{base_url}/.well-known/agent.json\"\n}}"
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
