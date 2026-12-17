use std::fs;
use std::io::{self, Write};
use std::path::PathBuf;
use std::time::Instant;

use minibrain_rs::board::{
    counts_to_json, parse_review_verdict, task_to_json, AgentSpec, CompleteOptions, FailOutcome,
    NewTask, TaskBoard, TaskStatus, DEFAULT_LEASE_MS, DEFAULT_MAX_ATTEMPTS,
};
use minibrain_rs::chat::{
    encode_messages_fit, generate_reply, ChatMessage, GenerateConfig, InferenceSession,
};
use minibrain_rs::cost::estimate_agent_cost_usd;
use minibrain_rs::gguf::GgufFile;
use minibrain_rs::hub::HandoffPacket;
use minibrain_rs::model::LlamaModel;
use minibrain_rs::orchestrator::select_scorecard_peer;
use minibrain_rs::sampler::SampleConfig;
use minibrain_rs::server::json_escape;
use minibrain_rs::tokenizer::Tokenizer;

use crate::{load_peers_opt, next_arg, parse_f64, parse_usize, print_usage};

fn parse_u64_list(val: &str, flag: &str) -> Result<Vec<u64>, String> {
    val.split(',')
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .map(|p| {
            p.trim_start_matches('#')
                .parse::<u64>()
                .map_err(|_| format!("invalid id in {flag}: {p:?}"))
        })
        .collect()
}

fn parse_caps(val: &str) -> Vec<String> {
    val.split(',')
        .map(|c| c.trim().to_ascii_lowercase())
        .filter(|c| !c.is_empty())
        .collect()
}

pub(crate) fn format_task_line(t: &minibrain_rs::board::BoardTask) -> String {
    let deps = if t.deps.is_empty() {
        String::new()
    } else {
        let d: Vec<String> = t.deps.iter().map(|d| format!("#{d}")).collect();
        format!(" after {}", d.join(","))
    };
    let who = t
        .assignee
        .as_deref()
        .map(|a| format!(" @{a}"))
        .unwrap_or_default();
    format!(
        "#{:<4} {:<8} [{}] {}{}{} (attempts {}/{})",
        t.id,
        t.status.as_str(),
        t.capability,
        t.title,
        deps,
        who,
        t.attempts,
        t.max_attempts
    )
}

pub(crate) fn write_scorecard_table(
    w: &mut impl Write,
    sc: &minibrain_rs::cost::AgentScorecard,
) -> io::Result<()> {
    if sc.is_empty() {
        return writeln!(w, "SCORECARD empty (0 entries)");
    }
    writeln!(
        w,
        "{:<20} {:<16} {:>4} {:>4} {:>7} {:>8} {:>9} {:>7}",
        "AGENT", "CAPABILITY", "OK", "FAIL", "RATE", "AVG_MS", "AVG_USD", "SCORE"
    )?;
    for (a, c, s) in sc.iter() {
        writeln!(
            w,
            "{:<20} {:<16} {:>4} {:>4} {:>6.1}% {:>8.1} {:>9.5} {:>7.4}",
            a,
            c,
            s.successes,
            s.failures,
            s.success_rate() * 100.0,
            s.avg_ms(),
            s.avg_cost_usd(),
            s.score()
        )?;
    }
    Ok(())
}

pub(crate) fn cmd_board(args: &[String]) -> Result<(), String> {
    let Some(sub) = args.first() else {
        return Err(
            "board requires a subcommand: add, list, show, claim, heartbeat, release, complete, fail, requeue, review, scorecard, work"
                .to_string(),
        );
    };
    let args = &args[1..];
    let mut board_path = PathBuf::from("minibrain.board.json");
    let mut id: Option<u64> = None;
    let mut agent: Option<String> = None;
    let mut caps: Vec<String> = Vec::new();
    let mut group: Option<String> = None;
    let mut lease_ms = DEFAULT_LEASE_MS;
    let mut title = String::new();
    let mut prompt: Option<String> = None;
    let mut capability = "general".to_string();
    let mut deps: Vec<u64> = Vec::new();
    let mut max_attempts = DEFAULT_MAX_ATTEMPTS;
    let mut needs_review = false;
    let mut status: Option<TaskStatus> = None;
    let mut result: Option<String> = None;
    let mut error: Option<String> = None;
    let mut feedback: Option<String> = None;
    let mut approved: Option<bool> = None;
    let mut cost_usd: Option<f64> = None;
    let mut json_out = false;
    let mut model_path: Option<PathBuf> = None;
    let mut peers_path: Option<PathBuf> = None;
    let mut once = false;
    let mut idle_exit_ms: u64 = 0;
    let mut max_tokens: usize = 128;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--board" => board_path = PathBuf::from(next_arg(args, &mut i, "--board")?),
            "--id" => {
                let v = next_arg(args, &mut i, "--id")?;
                id = Some(
                    v.trim_start_matches('#')
                        .parse::<u64>()
                        .map_err(|_| format!("invalid id for --id: {v:?}"))?,
                );
            }
            "--agent" => agent = Some(next_arg(args, &mut i, "--agent")?),
            "--caps" | "--capabilities" => caps = parse_caps(&next_arg(args, &mut i, "--caps")?),
            "--group" => group = Some(next_arg(args, &mut i, "--group")?),
            "--lease-sec" => {
                let v = next_arg(args, &mut i, "--lease-sec")?;
                lease_ms = (parse_usize(&v, "--lease-sec")?.max(1) as u64) * 1000;
            }
            "--title" => title = next_arg(args, &mut i, "--title")?,
            "--prompt" | "--task" => prompt = Some(next_arg(args, &mut i, "--prompt")?),
            "--capability" => capability = next_arg(args, &mut i, "--capability")?,
            "--deps" => deps = parse_u64_list(&next_arg(args, &mut i, "--deps")?, "--deps")?,
            "--max-attempts" => {
                let v = next_arg(args, &mut i, "--max-attempts")?;
                max_attempts = parse_usize(&v, "--max-attempts")?.clamp(1, 100) as u32;
            }
            "--status" => status = Some(TaskStatus::parse(&next_arg(args, &mut i, "--status")?)?),
            "--result" => result = Some(next_arg(args, &mut i, "--result")?),
            "--result-file" => {
                let p = next_arg(args, &mut i, "--result-file")?;
                result = Some(fs::read_to_string(&p).map_err(|e| format!("cannot read {p}: {e}"))?);
            }
            "--error" => error = Some(next_arg(args, &mut i, "--error")?),
            "--review" => needs_review = true,
            "--feedback" => feedback = Some(next_arg(args, &mut i, "--feedback")?),
            "--approve" => {
                if approved == Some(false) {
                    return Err("cannot pass both --approve and --reject".to_string());
                }
                approved = Some(true);
            }
            "--reject" => {
                if approved == Some(true) {
                    return Err("cannot pass both --approve and --reject".to_string());
                }
                approved = Some(false);
            }
            "--cost-usd" => {
                let v = next_arg(args, &mut i, "--cost-usd")?;
                let c = parse_f64(&v, "--cost-usd")?;
                if !c.is_finite() || c < 0.0 {
                    return Err(format!(
                        "--cost-usd must be a non-negative finite number: {v:?}"
                    ));
                }
                cost_usd = Some(c);
            }
            "--json" => json_out = true,
            "--model" | "-m" => {
                model_path = Some(PathBuf::from(next_arg(args, &mut i, "--model")?))
            }
            "--peers" => peers_path = Some(PathBuf::from(next_arg(args, &mut i, "--peers")?)),
            "--once" => once = true,
            "--idle-exit-sec" => {
                let v = next_arg(args, &mut i, "--idle-exit-sec")?;
                idle_exit_ms = (parse_usize(&v, "--idle-exit-sec")? as u64) * 1000;
            }
            "--max-tokens" | "-n" => {
                let v = next_arg(args, &mut i, "--max-tokens")?;
                max_tokens = parse_usize(&v, "--max-tokens")?;
            }
            "--help" | "-h" => {
                print_usage();
                return Ok(());
            }
            other => return Err(format!("unknown option for board {sub}: {other}")),
        }
        i += 1;
    }

    let board = TaskBoard::open(&board_path)?;
    let need_id = || id.ok_or_else(|| format!("board {sub} requires --id <N>"));
    let need_agent = || {
        agent
            .clone()
            .filter(|a| !a.trim().is_empty())
            .ok_or_else(|| format!("board {sub} requires --agent <name>"))
    };

    match sub.as_str() {
        "add" => {
            let prompt = prompt.ok_or_else(|| "board add requires --prompt <str>".to_string())?;
            let new_id = board.add_task(NewTask {
                group: group.unwrap_or_default(),
                title,
                prompt,
                capability,
                preferred_agent: agent,
                deps,
                max_attempts,
                needs_review,
            })?;
            if json_out {
                println!("{{\"id\":{new_id}}}");
            } else {
                println!("{new_id}");
            }
        }
        "list" => {
            let tasks: Vec<_> = board
                .list()?
                .into_iter()
                .filter(|t| status.is_none_or(|s| t.status == s))
                .filter(|t| group.as_deref().is_none_or(|g| t.group == g))
                .collect();
            let counts = board.counts()?;
            if json_out {
                let items: Vec<String> = tasks.iter().map(task_to_json).collect();
                println!(
                    "{{\"counts\":{},\"tasks\":[{}]}}",
                    counts_to_json(&counts),
                    items.join(",")
                );
            } else {
                println!(
                    "BOARD={} TOTAL={} PENDING={} READY={} RUNNING={} DONE={} FAILED={}",
                    board_path.display(),
                    counts.total(),
                    counts.pending,
                    counts.ready,
                    counts.running,
                    counts.done,
                    counts.failed
                );
                for t in &tasks {
                    println!("{}", format_task_line(t));
                }
            }
        }
        "show" => {
            let t = board
                .get(need_id()?)?
                .ok_or_else(|| format!("no task #{} on the board", id.unwrap_or(0)))?;
            println!("{}", task_to_json(&t));
        }
        "claim" => {
            let me = AgentSpec {
                name: need_agent()?,
                capabilities: caps,
            };
            let claimed = match group.as_deref() {
                Some(g) => board.claim_in_group(&me, g, lease_ms)?,
                None => board.claim(&me, lease_ms)?,
            };
            match claimed {
                Some(t) => {
                    let run_prompt = board.prompt_with_dependency_results(&t)?;
                    println!(
                        "{{\"task\":{},\"run_prompt\":\"{}\"}}",
                        task_to_json(&t),
                        json_escape(&run_prompt)
                    );
                }
                None => println!("{{\"task\":null}}"),
            }
        }
        "heartbeat" => {
            let until = board.heartbeat(need_id()?, &need_agent()?, lease_ms)?;
            println!("{{\"lease_until_ms\":{until}}}");
        }
        "release" => {
            board.release(need_id()?, &need_agent()?)?;
            println!("{{\"status\":\"pending\"}}");
        }
        "complete" => {
            let result = result
                .ok_or_else(|| "board complete requires --result or --result-file".to_string())?;
            let out = board.complete_with(
                need_id()?,
                &need_agent()?,
                &result,
                CompleteOptions {
                    executed_by: None,
                    cost_usd,
                },
            )?;
            let rid = out
                .review_task_id
                .map(|r| r.to_string())
                .unwrap_or_else(|| "null".to_string());
            println!("{{\"status\":\"done\",\"review_task_id\":{rid}}}");
        }
        "fail" => {
            let error = error.unwrap_or_else(|| "failed without details".to_string());
            match board.fail_with(
                need_id()?,
                &need_agent()?,
                &error,
                CompleteOptions {
                    executed_by: None,
                    cost_usd,
                },
            )? {
                FailOutcome::Retrying {
                    attempts,
                    max_attempts,
                } => println!(
                    "{{\"status\":\"pending\",\"attempts\":{attempts},\"max_attempts\":{max_attempts}}}"
                ),
                FailOutcome::Failed { cascaded } => {
                    let ids: Vec<String> = cascaded.iter().map(u64::to_string).collect();
                    println!("{{\"status\":\"failed\",\"cascaded\":[{}]}}", ids.join(","));
                }
            }
        }
        "requeue" => {
            let ids: Vec<String> = board
                .requeue_with_feedback(need_id()?, feedback.as_deref())?
                .iter()
                .map(u64::to_string)
                .collect();
            println!("{{\"requeued\":[{}]}}", ids.join(","));
        }
        "review" => {
            let verdict = approved
                .ok_or_else(|| "board review requires --approve or --reject".to_string())?;
            let out = board.submit_review(
                need_id()?,
                &need_agent()?,
                verdict,
                feedback.as_deref(),
                CompleteOptions {
                    executed_by: None,
                    cost_usd,
                },
            )?;
            let req: Vec<String> = out.requeued.iter().map(u64::to_string).collect();
            println!(
                "{{\"review_task_id\":{},\"target_task_id\":{},\"approved\":{},\"requeued\":[{}]}}",
                out.review_task_id,
                out.target_task_id,
                out.approved,
                req.join(",")
            );
        }
        "scorecard" => {
            let sc = board.scorecard()?;
            if json_out {
                println!("{}", sc.to_json());
            } else {
                let mut stdout = io::stdout().lock();
                write_scorecard_table(&mut stdout, &sc).map_err(|e| e.to_string())?;
            }
        }
        "work" => {
            let me = AgentSpec {
                name: need_agent()?,
                capabilities: caps,
            };
            let peers = load_peers_opt(peers_path.as_ref())?;
            let local_model = match &model_path {
                Some(p) => {
                    let model = LlamaModel::from_gguf(GgufFile::open(p)?, None)?;
                    let tok = Tokenizer::from_gguf(model.gguf())?;
                    Some((model, tok))
                }
                None => None,
            };
            let mut session = local_model
                .as_ref()
                .map(|(m, _)| InferenceSession::new(m, 42));
            let gcfg = GenerateConfig {
                max_tokens,
                sample: SampleConfig {
                    temperature: 0.7,
                    top_k: 40,
                    top_p: 0.95,
                },
                threads: std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(1),
                raw_mode: false,
                ignore_eos: false,
            };
            const MIN_IDLE_POLL_MS: u64 = 25;
            const MAX_IDLE_POLL_MS: u64 = 250;
            let mut processed = 0usize;
            let mut idle_since = Instant::now();
            let mut idle_poll_ms = MIN_IDLE_POLL_MS;
            loop {
                let claimed = match group.as_deref() {
                    Some(g) => board.claim_in_group(&me, g, lease_ms)?,
                    None => board.claim(&me, lease_ms)?,
                };
                let Some(t) = claimed else {
                    let elapsed_ms = idle_since.elapsed().as_millis() as u64;
                    if once || (idle_exit_ms > 0 && elapsed_ms >= idle_exit_ms) {
                        break;
                    }
                    let sleep_ms = if idle_exit_ms > 0 {
                        idle_poll_ms.min(idle_exit_ms.saturating_sub(elapsed_ms).max(1))
                    } else {
                        idle_poll_ms
                    };
                    std::thread::sleep(std::time::Duration::from_millis(sleep_ms));
                    idle_poll_ms = (idle_poll_ms * 2).min(MAX_IDLE_POLL_MS);
                    continue;
                };
                let requested_peer = if t.preferred_agent.is_some() {
                    t.preferred_agent.clone()
                } else {
                    select_scorecard_peer(&peers, &board, &t.capability)?
                };
                let packet = HandoffPacket {
                    task: board.prompt_with_dependency_results(&t)?,
                    context_summary: String::new(),
                    requested_peer,
                    target_capability: Some(t.capability.clone()),
                    source_agent: me.name.clone(),
                };
                let res = peers.dispatch_with_fallback(&packet, |prompt| {
                    let (Some((model, tok)), Some(sess)) = (&local_model, session.as_mut()) else {
                        return Err("no capable peer answered and no --model for local fallback"
                            .to_string());
                    };
                    let msgs = vec![ChatMessage {
                        role: "user".to_string(),
                        content: prompt.to_string(),
                    }];
                    let pids = encode_messages_fit(tok, &msgs, false, sess.state.max_ctx);
                    let r = generate_reply(model, tok, sess, &pids, &gcfg, |_| Ok(()))?;
                    Ok(r.text)
                });
                match res {
                    Ok(r) => {
                        let peer_cfg = peers.peers.iter().find(|p| p.name == r.handled_by);
                        let cost = estimate_agent_cost_usd(peer_cfg, &packet.task, &r.reply);
                        let opts = CompleteOptions {
                            executed_by: Some(&r.handled_by),
                            cost_usd: Some(cost),
                        };
                        if t.review_of.is_some() {
                            let (ok, fb) = parse_review_verdict(&r.reply);
                            let out =
                                board.submit_review(t.id, &me.name, ok, fb.as_deref(), opts)?;
                            eprintln!(
                                "REVIEW #{} -> #{} {} by {}",
                                out.review_task_id,
                                out.target_task_id,
                                if out.approved { "APPROVE" } else { "REJECT" },
                                r.handled_by
                            );
                        } else {
                            let out = board.complete_with(t.id, &me.name, &r.reply, opts)?;
                            if let Some(rid) = out.review_task_id {
                                eprintln!(
                                    "DONE #{} by {} ({}, review #{rid})",
                                    t.id, r.handled_by, t.title
                                );
                            } else {
                                eprintln!("DONE #{} by {} ({})", t.id, r.handled_by, t.title);
                            }
                        }
                    }
                    Err(e) => {
                        let out =
                            board.fail_with(t.id, &me.name, &e, CompleteOptions::default())?;
                        eprintln!("FAIL #{} {:?}: {e}", t.id, out);
                    }
                }
                processed += 1;
                idle_since = Instant::now();
                idle_poll_ms = MIN_IDLE_POLL_MS;
                if once {
                    break;
                }
            }
            println!("{{\"processed\":{processed}}}");
        }
        other => {
            return Err(format!(
                "unknown board subcommand {other:?} (expected add, list, show, claim, heartbeat, release, complete, fail, requeue, review, scorecard, work)"
            ))
        }
    }
    Ok(())
}
