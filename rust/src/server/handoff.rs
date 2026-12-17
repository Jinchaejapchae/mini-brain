use std::io::Write;
use std::net::TcpStream;
use std::path::Path;
use std::sync::Mutex;

use crate::board::TaskBoard;
use crate::chat::{
    encode_messages_fit, generate_reply, ChatMessage, GenerateConfig, InferenceSession,
};
use crate::cost::{
    classify_complexity, compress_context, estimate_tokens, is_volatile_query, normalize_cache_key,
    peer_cost_tier, CachedReply, PeerCostTier, TaskComplexity,
};
use crate::distill::{append_distill_record, format_memory_context, search_distill_memory};
use crate::hub::{format_handoff_result_json, HandoffPacket, HandoffResult, HandoffStreamEvent};
use crate::model::LlamaModel;
use crate::orchestrator::{
    format_orchestration_json, format_planned_board_orchestration_json, new_group_id, orchestrate,
    run_plan_on_board, BoardOrchestrateConfig, OrchestrateConfig,
};
use crate::planner::{plan_with_local_llm, resolve_plan, PlanMode};
use crate::sampler::SampleConfig;
use crate::tokenizer::Tokenizer;

use super::board::{obj_str, write_json_ok};
use super::{json_escape, parse_json, write_json_error, write_response, JsonVal, SharedRuntime};

pub(super) fn record_distill(
    rt: &SharedRuntime,
    dpath: Option<&Path>,
    task: &str,
    reply: &str,
    teacher: &str,
    capability: &str,
) -> bool {
    let Some(dpath) = dpath else {
        return false;
    };
    let _io = rt.distill_io.lock().unwrap_or_else(|e| e.into_inner());
    matches!(
        append_distill_record(dpath, task, reply, teacher, capability),
        Ok(true)
    )
}

pub(super) fn record_orchestration_distill(
    rt: &SharedRuntime,
    dpath: Option<&Path>,
    or: &crate::orchestrator::OrchestrationResult,
) -> usize {
    let Some(dpath) = dpath else {
        return 0;
    };
    let mut added = 0usize;
    {
        let _io = rt.distill_io.lock().unwrap_or_else(|e| e.into_inner());
        for o in &or.outcomes {
            let prompt = or
                .plan
                .iter()
                .find(|st| st.id == o.id)
                .map(|st| st.prompt.as_str())
                .filter(|p| !p.trim().is_empty())
                .unwrap_or(&o.title);
            if matches!(
                append_distill_record(dpath, prompt, &o.reply, &o.handled_by, &o.capability),
                Ok(true)
            ) {
                added += 1;
            }
        }
    }
    if added > 0 {
        let mut m = rt.meta.lock().unwrap_or_else(|e| e.into_inner());
        m.distill_count += added;
    }
    added
}

pub(super) fn parse_grow_target(body: &[u8]) -> Result<String, &'static str> {
    let text = std::str::from_utf8(body).map_err(|_| "invalid UTF-8 body")?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok("mid".to_string());
    }
    let val = parse_json(trimmed).map_err(|_| "invalid JSON body")?;
    let Some(obj) = val.as_obj() else {
        return Err("JSON body must be an object");
    };
    match obj.get("target") {
        None | Some(JsonVal::Null) => Ok("mid".to_string()),
        Some(JsonVal::Str(t)) if matches!(t.as_str(), "mid" | "mlx" | "both") => Ok(t.clone()),
        Some(_) => Err("target must be one of: mid, mlx, both"),
    }
}

pub(super) fn build_force_local_messages(context_summary: &str, task: &str) -> Vec<ChatMessage> {
    let mut msgs = Vec::new();
    let ctx = context_summary.trim();
    if !ctx.is_empty() {
        msgs.push(ChatMessage {
            role: "system".to_string(),
            content: ctx.to_string(),
        });
    }
    msgs.push(ChatMessage {
        role: "user".to_string(),
        content: task.to_string(),
    });
    msgs
}

pub(super) fn handle_handoff(
    stream: &mut TcpStream,
    cors: &str,
    body: &[u8],
    model: &LlamaModel,
    tok: &Tokenizer,
    session: &Mutex<InferenceSession>,
    rt: &SharedRuntime,
) {
    let body_str = match std::str::from_utf8(body) {
        Ok(s) => s,
        Err(_) => {
            write_json_error(stream, 400, "Bad Request", cors, "body must be valid UTF-8");
            return;
        }
    };
    let root = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_json_error(
                stream,
                400,
                "Bad Request",
                cors,
                &format!("invalid JSON: {e}"),
            );
            return;
        }
    };
    let Some(obj) = root.as_obj() else {
        write_json_error(
            stream,
            400,
            "Bad Request",
            cors,
            "JSON root must be an object",
        );
        return;
    };
    let Some(task) = obj.get("task").and_then(JsonVal::as_str) else {
        write_json_error(
            stream,
            400,
            "Bad Request",
            cors,
            "'task' must be a non-empty string",
        );
        return;
    };
    let raw_context = obj
        .get("context")
        .and_then(JsonVal::as_str)
        .unwrap_or("")
        .to_string();
    let requested_peer = obj
        .get("peer")
        .and_then(JsonVal::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(str::to_string);
    let target_capability = obj
        .get("capability")
        .and_then(JsonVal::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(str::to_string);
    let econ = obj.get("econ").and_then(JsonVal::as_bool).unwrap_or(false);
    let want_stream = obj
        .get("stream")
        .and_then(JsonVal::as_bool)
        .unwrap_or(false);
    let think_override = obj.get("think").and_then(JsonVal::as_bool);
    let max_tokens = obj
        .get("max_tokens")
        .and_then(JsonVal::as_f64)
        .map(|v| (v.max(1.0) as usize).min(model.cfg.context_length))
        .unwrap_or(128.min(model.cfg.context_length));
    let temperature = obj
        .get("temperature")
        .and_then(JsonVal::as_f64)
        .map(|v| v.max(0.0) as f32)
        .unwrap_or(0.7);

    let raw_in_tok = estimate_tokens(task) + estimate_tokens(&raw_context);
    let volatile = is_volatile_query(task);
    let mut cache_key = normalize_cache_key(task, &raw_context);
    if think_override == Some(true) {
        cache_key.push_str("||think");
    }

    if want_stream {
        let head = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\n{cors}\r\n"
        );
        if stream.write_all(head.as_bytes()).is_err() || stream.flush().is_err() {
            return;
        }
    }

    // Layer 1: Normalized response cache ($0, 0ms) when econ mode is active and no explicit peer forced.
    if econ && requested_peer.is_none() && !volatile {
        let cached = {
            let mut m = rt.meta.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(hit) = m.cache.get(&cache_key).cloned() {
                let out_tok = estimate_tokens(&hit.reply);
                m.ledger.record("cache", raw_in_tok, 0, out_tok);
                Some(hit)
            } else {
                None
            }
        };
        if let Some(hit) = cached {
            let hr = HandoffResult {
                reply: hit.reply,
                handled_by: format!("cache({})", hit.original_peer),
                capability: hit.capability,
                fallback_used: false,
                attempts: Vec::new(),
            };
            if want_stream {
                let status_ev = format!(
                    "data: {{\"status\":\"{}\"}}\n\n",
                    json_escape(&format!(
                        "⚡ [MiniBrain] 이전 동일 질문 캐시({} · $0 · 0ms)에서 즉시 응답합니다.",
                        hit.original_peer
                    ))
                );
                let delta_ev = format!("data: {{\"delta\":\"{}\"}}\n\n", json_escape(&hr.reply));
                let done_ev = format!(
                    "data: {{\"done\":true,\"result\":{}}}\n\ndata: [DONE]\n\n",
                    format_handoff_result_json(&hr)
                );
                let _ = stream.write_all(status_ev.as_bytes());
                let _ = stream.write_all(delta_ev.as_bytes());
                let _ = stream.write_all(done_ev.as_bytes());
                let _ = stream.flush();
            } else {
                let out = format_handoff_result_json(&hr);
                write_response(
                    stream,
                    200,
                    "OK",
                    "application/json; charset=utf-8",
                    cors,
                    out.as_bytes(),
                );
            }
            return;
        }
    }

    let cfg = rt.cfg_snapshot();

    // Layer 2: Smart context compaction in econ mode (deduplicates repeated lines & caps budget).
    let mut context_summary = if econ {
        compress_context(&raw_context, 600).0
    } else {
        raw_context
    };

    // Instant per-turn memory sharing: recall relevant past specialist answers (even 1 turn ago!)
    // so local models immediately leverage everything other agents just taught.
    let recalled_hits = cfg
        .distill_path
        .as_deref()
        .map(|p| search_distill_memory(p, task, 2))
        .unwrap_or_default();
    if !recalled_hits.is_empty() {
        let mem_block = format_memory_context(&recalled_hits);
        if context_summary.is_empty() {
            context_summary = mem_block;
        } else {
            context_summary = format!("{mem_block}\n\n{context_summary}");
        }
    }
    let sent_in_tok = estimate_tokens(task) + estimate_tokens(&context_summary);

    // Layer 3: Cost-aware cascade routing when econ=true and caller used Auto (no explicit peer).
    let mut routed_peer = requested_peer.clone();
    let mut force_local_only = false;
    if econ && routed_peer.is_none() {
        let complexity = classify_complexity(task, target_capability.as_deref());
        if complexity != TaskComplexity::Complex {
            // Prefer $0 local HTTP/Ollama peer if enabled; otherwise handle Simple tasks locally on MiniBrain.
            let probe_pkt = HandoffPacket {
                task: task.to_string(),
                context_summary: String::new(),
                requested_peer: None,
                target_capability: target_capability.clone(),
                source_agent: model.cfg.name.clone(),
            };
            let local_peer = cfg
                .peers
                .select_candidates(&probe_pkt)
                .1
                .into_iter()
                .find(|p| peer_cost_tier(p) == PeerCostTier::LocalFree)
                .map(|p| p.name.clone());
            if let Some(lp) = local_peer {
                routed_peer = Some(lp);
            } else if complexity == TaskComplexity::Simple {
                force_local_only = true;
            }
        }
    }

    let mut emit_event = |ev: HandoffStreamEvent<'_>| {
        if !want_stream {
            return;
        }
        match ev {
            HandoffStreamEvent::Status(msg) if !msg.is_empty() => {
                let s = format!("data: {{\"status\":\"{}\"}}\n\n", json_escape(msg));
                let _ = stream.write_all(s.as_bytes());
                let _ = stream.flush();
            }
            HandoffStreamEvent::Delta(chunk) if !chunk.is_empty() => {
                let s = format!("data: {{\"delta\":\"{}\"}}\n\n", json_escape(chunk));
                let _ = stream.write_all(s.as_bytes());
                let _ = stream.flush();
            }
            _ => {}
        }
    };

    let res = if force_local_only {
        if recalled_hits.is_empty() {
            emit_event(HandoffStreamEvent::Status(
                "⚡ [MiniBrain] 간단한 질문이라 내장 로컬 MiniBrain($0)이 바로 처리하겠습니다.",
            ));
        } else {
            let notice = format!(
                "⚡ [MiniBrain] 간단한 질문이라 내장 로컬 MiniBrain($0)이 과거 기억 {}건을 참고해 바로 처리하겠습니다.",
                recalled_hits.len()
            );
            emit_event(HandoffStreamEvent::Status(&notice));
        }
        let msgs = build_force_local_messages(&context_summary, task);
        let gcfg = GenerateConfig {
            max_tokens,
            sample: SampleConfig {
                temperature,
                top_k: 40,
                top_p: 0.95,
            },
            threads: cfg.threads,
            raw_mode: cfg.default_raw,
            ignore_eos: false,
        };
        let gen_res = {
            let mut sess = session.lock().unwrap_or_else(|e| e.into_inner());
            let prompt_ids = encode_messages_fit(tok, &msgs, cfg.default_raw, sess.state.max_ctx);
            let r = generate_reply(model, tok, &mut sess, &prompt_ids, &gcfg, |piece| {
                emit_event(HandoffStreamEvent::Delta(piece));
                Ok(())
            });
            rt.record_kv_cache_bytes(sess.state.kv_cache_bytes());
            r
        };
        gen_res.map(|r| HandoffResult {
            reply: r.text,
            handled_by: "local-minibrain".to_string(),
            capability: target_capability.unwrap_or_else(|| "general".to_string()),
            fallback_used: false,
            attempts: Vec::new(),
        })
    } else {
        let pkt = HandoffPacket {
            task: task.to_string(),
            context_summary,
            requested_peer: routed_peer,
            target_capability,
            source_agent: model.cfg.name.clone(),
        };
        cfg.peers.dispatch_with_fallback_streaming(
            &pkt,
            think_override,
            want_stream,
            emit_event,
            |rendered, emit| {
                let msgs = vec![ChatMessage {
                    role: "user".to_string(),
                    content: rendered.to_string(),
                }];
                let gcfg = GenerateConfig {
                    max_tokens,
                    sample: SampleConfig {
                        temperature,
                        top_k: 40,
                        top_p: 0.95,
                    },
                    threads: cfg.threads,
                    raw_mode: cfg.default_raw,
                    ignore_eos: false,
                };
                let mut sess = session.lock().unwrap_or_else(|e| e.into_inner());
                let prompt_ids =
                    encode_messages_fit(tok, &msgs, cfg.default_raw, sess.state.max_ctx);
                let out = generate_reply(model, tok, &mut sess, &prompt_ids, &gcfg, |piece| {
                    emit(HandoffStreamEvent::Delta(piece));
                    Ok(())
                })
                .map(|r| r.text);
                rt.record_kv_cache_bytes(sess.state.kv_cache_bytes());
                out
            },
        )
    };

    match res {
        Ok(hr) => {
            // Layer 4: Record savings telemetry & cache non-volatile replies.
            let is_local_free = hr.handled_by == "local-minibrain"
                || cfg
                    .peers
                    .peers
                    .iter()
                    .find(|p| p.name.eq_ignore_ascii_case(&hr.handled_by))
                    .is_some_and(|p| peer_cost_tier(p) == PeerCostTier::LocalFree);
            let tier = if is_local_free {
                "local-free"
            } else {
                "frontier"
            };
            let out_tok = estimate_tokens(&hr.reply);
            let appended = record_distill(
                rt,
                cfg.distill_path.as_deref(),
                task,
                &hr.reply,
                &hr.handled_by,
                &hr.capability,
            );
            {
                let mut m = rt.meta.lock().unwrap_or_else(|e| e.into_inner());
                m.ledger.record(tier, raw_in_tok, sent_in_tok, out_tok);
                if appended {
                    m.distill_count += 1;
                }
                if econ && !volatile && !hr.reply.trim().is_empty() {
                    m.cache.insert(
                        cache_key,
                        CachedReply {
                            reply: hr.reply.clone(),
                            original_peer: hr.handled_by.clone(),
                            capability: hr.capability.clone(),
                        },
                    );
                }
            }
            if want_stream {
                let done_ev = format!(
                    "data: {{\"done\":true,\"result\":{}}}\n\ndata: [DONE]\n\n",
                    format_handoff_result_json(&hr)
                );
                let _ = stream.write_all(done_ev.as_bytes());
                let _ = stream.flush();
            } else {
                let out = format_handoff_result_json(&hr);
                write_response(
                    stream,
                    200,
                    "OK",
                    "application/json; charset=utf-8",
                    cors,
                    out.as_bytes(),
                );
            }
        }
        Err(e) => {
            if want_stream {
                let err_ev = format!(
                    "data: {{\"error\":\"{}\"}}\n\ndata: [DONE]\n\n",
                    json_escape(&e)
                );
                let _ = stream.write_all(err_ev.as_bytes());
                let _ = stream.flush();
            } else {
                write_json_error(stream, 500, "Internal Server Error", cors, &e);
            }
        }
    }
}

pub(super) fn handle_orchestrate(
    stream: &mut TcpStream,
    cors: &str,
    body: &[u8],
    model: &LlamaModel,
    tok: &Tokenizer,
    session: &Mutex<InferenceSession>,
    rt: &SharedRuntime,
) {
    let cfg = rt.cfg_snapshot();
    let body_str = match std::str::from_utf8(body) {
        Ok(s) => s,
        Err(_) => {
            write_json_error(stream, 400, "Bad Request", cors, "body must be valid UTF-8");
            return;
        }
    };
    let root = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_json_error(
                stream,
                400,
                "Bad Request",
                cors,
                &format!("invalid JSON: {e}"),
            );
            return;
        }
    };
    let Some(obj) = root.as_obj() else {
        write_json_error(
            stream,
            400,
            "Bad Request",
            cors,
            "JSON root must be an object",
        );
        return;
    };
    let Some(task) = obj
        .get("task")
        .and_then(JsonVal::as_str)
        .filter(|s| !s.trim().is_empty())
    else {
        write_json_error(
            stream,
            400,
            "Bad Request",
            cors,
            "'task' must be a non-empty string",
        );
        return;
    };
    let plan_mode = match obj.get("plan_mode") {
        None | Some(JsonVal::Null) => PlanMode::Rule,
        Some(JsonVal::Str(s)) => match PlanMode::parse(s) {
            Ok(m) => m,
            Err(e) => {
                write_json_error(stream, 400, "Bad Request", cors, &e);
                return;
            }
        },
        Some(_) => {
            write_json_error(
                stream,
                400,
                "Bad Request",
                cors,
                "'plan_mode' must be a string ('rule', 'llm', or 'board')",
            );
            return;
        }
    };
    let planner = obj_str(obj, "planner").map(str::to_string);
    let plan_strict = obj
        .get("plan_strict")
        .and_then(JsonVal::as_bool)
        .unwrap_or(false);
    let use_board = obj
        .get("use_board")
        .or_else(|| obj.get("board"))
        .and_then(JsonVal::as_bool)
        .unwrap_or(false);
    let review = obj
        .get("review")
        .and_then(JsonVal::as_bool)
        .unwrap_or(false);
    let workers = obj
        .get("workers")
        .and_then(JsonVal::as_f64)
        .map(|v| (v.max(1.0) as usize).min(16))
        .unwrap_or(0);
    let max_attempts = obj
        .get("max_attempts")
        .and_then(JsonVal::as_f64)
        .map(|v| (v.max(1.0) as u32).min(100))
        .unwrap_or(BoardOrchestrateConfig::default().max_attempts);
    let timeout_ms = obj
        .get("timeout_ms")
        .and_then(JsonVal::as_f64)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|v| v.round() as u64)
        .unwrap_or(0);
    let context_summary = obj
        .get("context")
        .and_then(JsonVal::as_str)
        .unwrap_or("")
        .to_string();
    let max_subtasks = obj
        .get("max_subtasks")
        .and_then(JsonVal::as_f64)
        .map(|v| (v.max(1.0) as usize).min(8))
        .unwrap_or(4);
    let parallel = obj
        .get("parallel")
        .and_then(JsonVal::as_bool)
        .unwrap_or(true);
    let max_tokens = obj
        .get("max_tokens")
        .and_then(JsonVal::as_f64)
        .map(|v| (v.max(1.0) as usize).min(model.cfg.context_length))
        .unwrap_or(128.min(model.cfg.context_length));
    let temperature = obj
        .get("temperature")
        .and_then(JsonVal::as_f64)
        .map(|v| v.max(0.0) as f32)
        .unwrap_or(0.7);

    let ocfg = OrchestrateConfig {
        max_subtasks,
        parallel,
        source_agent: model.cfg.name.clone(),
    };
    let gcfg = GenerateConfig {
        max_tokens,
        sample: SampleConfig {
            temperature,
            top_k: 40,
            top_p: 0.95,
        },
        threads: cfg.threads,
        raw_mode: cfg.default_raw,
        ignore_eos: false,
    };

    if plan_mode == PlanMode::Rule && !use_board && !review {
        let res = orchestrate(&cfg.peers, task, &context_summary, &ocfg, |rendered| {
            let msgs = vec![ChatMessage {
                role: "user".to_string(),
                content: rendered.to_string(),
            }];
            let mut sess = session.lock().unwrap_or_else(|e| e.into_inner());
            let prompt_ids = encode_messages_fit(tok, &msgs, cfg.default_raw, sess.state.max_ctx);
            let out = generate_reply(model, tok, &mut sess, &prompt_ids, &gcfg, |_| Ok(()))
                .map(|r| r.text);
            rt.record_kv_cache_bytes(sess.state.kv_cache_bytes());
            out
        });
        match res {
            Ok(or) => {
                record_orchestration_distill(rt, cfg.distill_path.as_deref(), &or);
                write_json_ok(stream, cors, &format_orchestration_json(&or));
            }
            Err(e) => write_json_error(stream, 500, "Internal Server Error", cors, &e),
        }
        return;
    }

    let board = match cfg.board_path.as_deref() {
        Some(bp) => match TaskBoard::open(bp) {
            Ok(b) => b,
            Err(e) => {
                write_json_error(stream, 500, "Internal Server Error", cors, &e);
                return;
            }
        },
        None => TaskBoard::in_memory(),
    };
    let group = new_group_id();
    let bcfg = BoardOrchestrateConfig {
        base: ocfg,
        workers,
        max_attempts,
        timeout_ms,
        group: Some(group.clone()),
        auto_review: review,
        ..BoardOrchestrateConfig::default()
    };
    let resolved = match resolve_plan(
        plan_mode,
        &cfg.peers,
        &board,
        &group,
        task,
        &context_summary,
        planner.as_deref(),
        plan_strict,
        &bcfg,
        || {
            let mut sess = session.lock().unwrap_or_else(|e| e.into_inner());
            let out = plan_with_local_llm(
                model,
                tok,
                &mut sess,
                task,
                &context_summary,
                &gcfg,
                max_subtasks,
            );
            rt.record_kv_cache_bytes(sess.state.kv_cache_bytes());
            out
        },
    ) {
        Ok(r) => r,
        Err(e) => {
            write_json_error(stream, 500, "Internal Server Error", cors, &e);
            return;
        }
    };
    let run = run_plan_on_board(
        &cfg.peers,
        &board,
        task,
        &resolved.nodes,
        &context_summary,
        &bcfg,
        |rendered| {
            let msgs = vec![ChatMessage {
                role: "user".to_string(),
                content: rendered.to_string(),
            }];
            let mut sess = session.lock().unwrap_or_else(|e| e.into_inner());
            let prompt_ids = encode_messages_fit(tok, &msgs, cfg.default_raw, sess.state.max_ctx);
            let out = generate_reply(model, tok, &mut sess, &prompt_ids, &gcfg, |_| Ok(()))
                .map(|r| r.text);
            rt.record_kv_cache_bytes(sess.state.kv_cache_bytes());
            out
        },
    );
    match run {
        Ok(r) => {
            record_orchestration_distill(rt, cfg.distill_path.as_deref(), &r.result);
            let out = format_planned_board_orchestration_json(
                &r,
                plan_mode,
                &resolved.planner,
                resolved.planning_task_id,
                resolved.fallback_reason.as_deref(),
            );
            write_json_ok(stream, cors, &out);
        }
        Err(e) => write_json_error(stream, 500, "Internal Server Error", cors, &e),
    }
}
