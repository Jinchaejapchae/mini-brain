use std::fs;
use std::io;
use std::path::PathBuf;

use minibrain_rs::board::TaskBoard;
use minibrain_rs::chat::{
    encode_messages_fit, generate_reply, ChatMessage, GenerateConfig, InferenceSession,
};
use minibrain_rs::gguf::GgufFile;
use minibrain_rs::hub::{format_handoff_result_json, HandoffPacket, PeerHub};
use minibrain_rs::mcp::{run_mcp_io, McpConfig};
use minibrain_rs::model::LlamaModel;
use minibrain_rs::orchestrator::{
    format_board_orchestration_json, format_orchestration_json,
    format_planned_board_orchestration_json, new_group_id, orchestrate, run_plan_on_board,
    BoardOrchestrateConfig, OrchestrateConfig,
};
use minibrain_rs::planner::{plan_with_local_llm, resolve_plan, PlanMode};
use minibrain_rs::sampler::SampleConfig;
use minibrain_rs::server::{serve, ServeConfig};
use minibrain_rs::tokenizer::Tokenizer;

use crate::{load_peers_opt, next_arg, parse_f32, parse_usize, print_usage};

pub(crate) fn cmd_serve(args: &[String]) -> Result<(), String> {
    let mut model_path: Option<PathBuf> = None;
    let mut peers_path: Option<PathBuf> = None;
    let mut vault_dir: Option<PathBuf> = None;
    let mut distill_path: Option<PathBuf> = None;
    let mut board_path: Option<PathBuf> = None;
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
            "--distill" => distill_path = Some(PathBuf::from(next_arg(args, &mut i, "--distill")?)),
            "--board" => board_path = Some(PathBuf::from(next_arg(args, &mut i, "--board")?)),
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
        distill_path,
        board_path,
        auto_shutdown,
    };
    serve(&model, &tok, &cfg)
}

pub(crate) fn cmd_mcp(args: &[String]) -> Result<(), String> {
    let mut model_path: Option<PathBuf> = None;
    let mut peers_path: Option<PathBuf> = None;
    let mut threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let mut ctx_override: Option<usize> = None;
    let mut seed = 42_u64;
    let mut default_raw = false;
    let mut board_path: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" => {
                model_path = Some(PathBuf::from(next_arg(args, &mut i, "--model")?))
            }
            "--peers" => peers_path = Some(PathBuf::from(next_arg(args, &mut i, "--peers")?)),
            "--board" => board_path = Some(PathBuf::from(next_arg(args, &mut i, "--board")?)),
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
        board: board_path,
    };
    let stdin = io::stdin();
    let stdout = io::stdout();
    run_mcp_io(stdin.lock(), stdout.lock(), &model, &tok, &cfg)
}

pub(crate) fn cmd_peers(args: &[String]) -> Result<(), String> {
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

pub(crate) fn cmd_handoff(args: &[String]) -> Result<(), String> {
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

pub(crate) fn cmd_orchestrate(args: &[String]) -> Result<(), String> {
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
    let mut board_path: Option<PathBuf> = None;
    let mut workers: usize = 0;
    let mut max_attempts: u32 = BoardOrchestrateConfig::default().max_attempts;
    let mut plan_mode = PlanMode::Rule;
    let mut planner_peer: Option<String> = None;
    let mut plan_strict = false;
    let mut auto_review = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" => {
                model_path = Some(PathBuf::from(next_arg(args, &mut i, "--model")?))
            }
            "--peers" => peers_path = Some(PathBuf::from(next_arg(args, &mut i, "--peers")?)),
            "--task" | "-t" => task = Some(next_arg(args, &mut i, "--task")?),
            "--context" => context = next_arg(args, &mut i, "--context")?,
            "--board" => board_path = Some(PathBuf::from(next_arg(args, &mut i, "--board")?)),
            "--workers" => {
                let v = next_arg(args, &mut i, "--workers")?;
                workers = parse_usize(&v, "--workers")?.clamp(1, 16);
            }
            "--max-attempts" => {
                let v = next_arg(args, &mut i, "--max-attempts")?;
                max_attempts = parse_usize(&v, "--max-attempts")?.clamp(1, 100) as u32;
            }
            "--max-subtasks" => {
                let v = next_arg(args, &mut i, "--max-subtasks")?;
                max_subtasks = parse_usize(&v, "--max-subtasks")?.clamp(1, 8);
            }
            "--sequential" => parallel = false,
            "--plan-mode" => {
                let v = next_arg(args, &mut i, "--plan-mode")?;
                plan_mode = PlanMode::parse(&v)?;
            }
            "--planner" => planner_peer = Some(next_arg(args, &mut i, "--planner")?),
            "--plan-strict" => plan_strict = true,
            "--review" => auto_review = true,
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

    if plan_mode != PlanMode::Rule || board_path.is_some() || auto_review {
        let board = match &board_path {
            Some(bp) => TaskBoard::open(bp)?,
            None => TaskBoard::in_memory(),
        };
        let group = new_group_id();
        let bcfg = BoardOrchestrateConfig {
            base: ocfg,
            workers,
            max_attempts,
            group: Some(group.clone()),
            auto_review,
            ..BoardOrchestrateConfig::default()
        };
        let resolved = resolve_plan(
            plan_mode,
            &peers,
            &board,
            &group,
            &task_str,
            &context,
            planner_peer.as_deref(),
            plan_strict,
            &bcfg,
            || {
                plan_with_local_llm(
                    &model,
                    &tok,
                    &mut session,
                    &task_str,
                    &context,
                    &gcfg,
                    max_subtasks,
                )
            },
        )?;
        if let Some(ref reason) = resolved.fallback_reason {
            eprintln!("[plan] {reason}; falling back to rule-based decomposition");
        }
        let local = |prompt: &str| -> Result<String, String> {
            let msgs = vec![ChatMessage {
                role: "user".to_string(),
                content: prompt.to_string(),
            }];
            let pids = encode_messages_fit(&tok, &msgs, false, session.state.max_ctx);
            let r = generate_reply(&model, &tok, &mut session, &pids, &gcfg, |_| Ok(()))?;
            Ok(r.text)
        };
        let run = run_plan_on_board(
            &peers,
            &board,
            &task_str,
            &resolved.nodes,
            &context,
            &bcfg,
            local,
        )?;
        if json_out {
            if plan_mode != PlanMode::Rule {
                println!(
                    "{}",
                    format_planned_board_orchestration_json(
                        &run,
                        plan_mode,
                        &resolved.planner,
                        resolved.planning_task_id,
                        resolved.fallback_reason.as_deref(),
                    )
                );
            } else {
                println!("{}", format_board_orchestration_json(&run));
            }
        } else {
            let board_label = board_path
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "<memory>".to_string());
            let planner_part = if plan_mode != PlanMode::Rule {
                let tid_suffix = resolved
                    .planning_task_id
                    .map(|id| format!("#{id}"))
                    .unwrap_or_default();
                format!(" PLANNER={}{tid_suffix}", resolved.planner)
            } else {
                String::new()
            };
            eprintln!(
                "BOARD={board_label} GROUP={}{planner_part} SUBTASKS={} FAILED={} TOTAL_MS={:.1}",
                run.group,
                run.task_ids.len(),
                run.failed.len(),
                run.result.total_ms
            );
            println!("{}", run.result.final_reply);
        }
        return Ok(());
    }

    let local = |prompt: &str| -> Result<String, String> {
        let msgs = vec![ChatMessage {
            role: "user".to_string(),
            content: prompt.to_string(),
        }];
        let pids = encode_messages_fit(&tok, &msgs, false, session.state.max_ctx);
        let r = generate_reply(&model, &tok, &mut session, &pids, &gcfg, |_| Ok(()))?;
        Ok(r.text)
    };

    let ores = orchestrate(&peers, &task_str, &context, &ocfg, local)?;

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
