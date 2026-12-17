use std::io::{self, BufRead, Write};
use std::path::PathBuf;

use minibrain_rs::board::TaskBoard;
use minibrain_rs::chat::{
    encode_messages_fit, generate_reply, resolve_system_prompt, ChatMessage, GenerateConfig,
    InferenceSession,
};
use minibrain_rs::gguf::GgufFile;
use minibrain_rs::hub::{parse_at_mention, summarize_history, HandoffPacket};
use minibrain_rs::model::LlamaModel;
use minibrain_rs::orchestrator::{
    new_group_id, orchestrate, run_plan_on_board, BoardOrchestrateConfig, OrchestrateConfig,
};
use minibrain_rs::planner::{plan_with_local_llm, resolve_plan, PlanMode};
use minibrain_rs::quant::simd_backend_name;
use minibrain_rs::sampler::SampleConfig;
use minibrain_rs::tokenizer::Tokenizer;

use super::board::{format_task_line, write_scorecard_table};
use crate::{load_peers_opt, next_arg, parse_f32, parse_usize, print_usage};

pub(crate) fn cmd_chat(args: &[String]) -> Result<(), String> {
    let mut model_path: Option<PathBuf> = None;
    let mut peers_path: Option<PathBuf> = None;
    let mut board_path: Option<PathBuf> = None;
    let mut plan_mode = PlanMode::Rule;
    let mut planner_peer: Option<String> = None;
    let mut plan_strict = false;
    let mut review = false;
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
            "--board" => board_path = Some(PathBuf::from(next_arg(args, &mut i, "--board")?)),
            "--plan-mode" => {
                let v = next_arg(args, &mut i, "--plan-mode")?;
                plan_mode = PlanMode::parse(&v)?;
            }
            "--planner" => planner_peer = Some(next_arg(args, &mut i, "--planner")?),
            "--plan-strict" => plan_strict = true,
            "--review" => review = true,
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
    let use_planned_board = plan_mode != PlanMode::Rule || board_path.is_some() || review;
    let chat_board = match board_path.as_ref() {
        Some(bp) => Some(TaskBoard::open(bp)?),
        None if use_planned_board => Some(TaskBoard::in_memory()),
        None => None,
    };
    let board_label = board_path
        .as_ref()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "<memory>".to_string());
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
        "MiniBrain chat ready: model={} ctx={} simd={} mode={} peers={} board={} (commands: /peers, /board, @peer, @team, /plan, /delegate, /reset, /stats, /quit)",
        model.cfg.name,
        model.cfg.context_length,
        simd_backend_name(),
        if raw_mode { "raw" } else { "chatml" },
        peers.peers.len(),
        if chat_board.is_some() {
            board_label.as_str()
        } else {
            "off"
        }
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
        if trimmed == "/board" || trimmed == "/board scorecard" || trimmed == "/board score" {
            match chat_board.as_ref() {
                None => {
                    writeln!(
                        stdout,
                        "[board not enabled; pass --board <board.json> or --plan-mode <llm|board>]"
                    )
                    .map_err(|e| e.to_string())?;
                }
                Some(board) if trimmed == "/board" => {
                    let counts = board.counts()?;
                    let tasks = board.list()?;
                    writeln!(
                        stdout,
                        "BOARD={} TOTAL={} PENDING={} READY={} RUNNING={} DONE={} FAILED={}",
                        board_label,
                        counts.total(),
                        counts.pending,
                        counts.ready,
                        counts.running,
                        counts.done,
                        counts.failed
                    )
                    .map_err(|e| e.to_string())?;
                    for t in &tasks {
                        writeln!(stdout, "{}", format_task_line(t)).map_err(|e| e.to_string())?;
                    }
                }
                Some(board) => {
                    let sc = board.scorecard()?;
                    write_scorecard_table(&mut stdout, &sc).map_err(|e| e.to_string())?;
                }
            }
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
            let (ores, plan_tag) = if let Some(board) = chat_board.as_ref() {
                let group = new_group_id();
                let bcfg = BoardOrchestrateConfig {
                    base: ocfg,
                    group: Some(group.clone()),
                    auto_review: review,
                    ..BoardOrchestrateConfig::default()
                };
                let resolved = resolve_plan(
                    plan_mode,
                    &peers,
                    board,
                    &group,
                    &task,
                    &ctx_summary,
                    planner_peer.as_deref(),
                    plan_strict,
                    &bcfg,
                    || {
                        plan_with_local_llm(
                            &model,
                            &tok,
                            &mut session,
                            &task,
                            &ctx_summary,
                            &gcfg,
                            4,
                        )
                    },
                )?;
                if let Some(ref reason) = resolved.fallback_reason {
                    eprintln!("[plan] {reason}; falling back to rule-based decomposition");
                }
                let run = run_plan_on_board(
                    &peers,
                    board,
                    &task,
                    &resolved.nodes,
                    &ctx_summary,
                    &bcfg,
                    |prompt| {
                        let mut local_msgs = messages.clone();
                        local_msgs.push(ChatMessage {
                            role: "user".to_string(),
                            content: prompt.to_string(),
                        });
                        let pids =
                            encode_messages_fit(&tok, &local_msgs, raw_mode, session.state.max_ctx);
                        let r =
                            generate_reply(&model, &tok, &mut session, &pids, &gcfg, |_| Ok(()))?;
                        Ok(r.text)
                    },
                )?;
                let tag = if plan_mode != PlanMode::Rule {
                    let tid = resolved
                        .planning_task_id
                        .map(|id| format!("#{id}"))
                        .unwrap_or_default();
                    format!(" | board={board_label} | planner={}{tid}", resolved.planner)
                } else {
                    format!(" | board={board_label}")
                };
                (run.result, tag)
            } else {
                let res = orchestrate(&peers, &task, &ctx_summary, &ocfg, |prompt| {
                    let mut local_msgs = messages.clone();
                    local_msgs.push(ChatMessage {
                        role: "user".to_string(),
                        content: prompt.to_string(),
                    });
                    let pids =
                        encode_messages_fit(&tok, &local_msgs, raw_mode, session.state.max_ctx);
                    let r = generate_reply(&model, &tok, &mut session, &pids, &gcfg, |_| Ok(()))?;
                    Ok(r.text)
                })?;
                (res, String::new())
            };
            let summary_agents: Vec<String> = ores
                .outcomes
                .iter()
                .map(|o| format!("{}({})", o.handled_by, o.capability))
                .collect();
            eprintln!(
                "[team: {} subtasks | {:.0}ms{} | {}]",
                ores.outcomes.len(),
                ores.total_ms,
                plan_tag,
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
