//! Zero-dependency Model Context Protocol (MCP) JSON-RPC 2.0 server over stdio.
//!
//! Lets any MCP-compatible AI agent (Claude Desktop, Claude Code, Cursor, Windsurf,
//! OpenAI Agents SDK, Gemini CLI, etc.) talk directly to a local MiniBrain GGUF model
//! with zero Python/PyTorch dependency.

use std::io::{BufRead, Write};
use std::path::PathBuf;

use crate::board::{
    counts_to_json, task_to_json, AgentSpec, CompleteOptions, FailOutcome, NewTask, TaskBoard,
    TaskStatus, DEFAULT_LEASE_MS, DEFAULT_MAX_ATTEMPTS,
};
use crate::chat::{
    encode_messages_fit, generate_reply, resolve_system_prompt, ChatMessage, GenerateConfig,
    InferenceSession,
};
use crate::hub::{format_handoff_result_json, summarize_history, HandoffPacket, PeerHub};
use crate::model::LlamaModel;
use crate::orchestrator::{
    format_orchestration_json, format_planned_board_orchestration_json, new_group_id, orchestrate,
    run_plan_on_board, BoardOrchestrateConfig, OrchestrateConfig,
};
use crate::planner::{plan_with_local_llm, resolve_plan, PlanMode};
use crate::quant::simd_backend_name;
use crate::sampler::SampleConfig;
use crate::server::{json_escape, parse_json, JsonVal};
use crate::tokenizer::Tokenizer;

pub const MCP_PROTOCOL_VERSION: &str = "2024-11-05";

#[derive(Debug, Clone)]
pub struct McpConfig {
    pub threads: usize,
    pub default_raw: bool,
    pub seed: u64,
    pub peers: PeerHub,
    /// Shared task board file; enables the `minibrain_board_*` tools when set.
    pub board: Option<PathBuf>,
}

fn format_json_id(id: Option<&JsonVal>) -> String {
    match id {
        Some(JsonVal::Num(n)) => {
            if n.fract() == 0.0 && n.is_finite() {
                format!("{}", *n as i64)
            } else {
                format!("{n}")
            }
        }
        Some(JsonVal::Str(s)) => format!("\"{}\"", json_escape(s)),
        _ => "null".to_string(),
    }
}

fn ok_response(id_json: &str, result_json: &str) -> String {
    format!("{{\"jsonrpc\":\"2.0\",\"id\":{id_json},\"result\":{result_json}}}")
}

fn err_response(id_json: &str, code: i32, message: &str) -> String {
    format!(
        "{{\"jsonrpc\":\"2.0\",\"id\":{id_json},\"error\":{{\"code\":{code},\"message\":\"{}\"}}}}",
        json_escape(message)
    )
}

fn tool_text_result(text: &str, is_error: bool) -> String {
    format!(
        "{{\"content\":[{{\"type\":\"text\",\"text\":\"{}\"}}],\"isError\":{}}}",
        json_escape(text),
        if is_error { "true" } else { "false" }
    )
}

const CORE_TOOLS_JSON: &str = concat!(
        "{\"name\":\"minibrain_chat\",",
        "\"description\":\"Send a message to the local MiniBrain GGUF model with incremental KV-cache reuse across turns.\",",
        "\"inputSchema\":{\"type\":\"object\",\"properties\":{",
        "\"message\":{\"type\":\"string\",\"description\":\"User message to send to MiniBrain\"},",
        "\"system\":{\"type\":\"string\",\"description\":\"Optional system prompt ('default', 'compact', or custom text)\"},",
        "\"max_tokens\":{\"type\":\"integer\",\"description\":\"Max tokens to generate (default 128)\"},",
        "\"temperature\":{\"type\":\"number\",\"description\":\"Sampling temperature (0 = greedy, default 0.7)\"},",
        "\"raw\":{\"type\":\"boolean\",\"description\":\"Bypass ChatML markers and continue raw text\"},",
        "\"reset\":{\"type\":\"boolean\",\"description\":\"Clear conversation history and KV cache before this turn\"}",
        "},\"required\":[\"message\"]}},",
        "{\"name\":\"minibrain_complete\",",
        "\"description\":\"Raw text continuation using the local MiniBrain GGUF model.\",",
        "\"inputSchema\":{\"type\":\"object\",\"properties\":{",
        "\"prompt\":{\"type\":\"string\",\"description\":\"Text prompt to continue\"},",
        "\"max_tokens\":{\"type\":\"integer\",\"description\":\"Max tokens to generate (default 64)\"},",
        "\"temperature\":{\"type\":\"number\",\"description\":\"Sampling temperature (0 = greedy, default 0.7)\"}",
        "},\"required\":[\"prompt\"]}},",
        "{\"name\":\"minibrain_handoff\",",
        "\"description\":\"Delegate a subtask to the best-suited configured peer agent (CLI/MCP/HTTP, zero API keys) with automatic failover to local MiniBrain.\",",
        "\"inputSchema\":{\"type\":\"object\",\"properties\":{",
        "\"task\":{\"type\":\"string\",\"description\":\"Subtask to delegate\"},",
        "\"peer\":{\"type\":\"string\",\"description\":\"Optional explicit peer agent name\"},",
        "\"capability\":{\"type\":\"string\",\"description\":\"Optional capability tag (code, research, deep-reasoning, general)\"},",
        "\"context\":{\"type\":\"string\",\"description\":\"Optional extra context (defaults to recent chat history)\"}",
        "},\"required\":[\"task\"]}},",
        "{\"name\":\"minibrain_orchestrate\",",
        "\"description\":\"Decompose a complex task into subtasks, dispatch them in parallel across configured specialist peers (CLI/MCP/HTTP) with failover, and return a unified synthesis.\",",
        "\"inputSchema\":{\"type\":\"object\",\"properties\":{",
        "\"task\":{\"type\":\"string\",\"description\":\"Complex or multi-part task (supports newlines, ';', '[cap]', '@peer')\"},",
        "\"context\":{\"type\":\"string\",\"description\":\"Optional extra context (defaults to recent chat history)\"},",
        "\"max_subtasks\":{\"type\":\"integer\",\"description\":\"Maximum parallel subtasks (1-8, default 4)\"},",
        "\"plan_mode\":{\"type\":\"string\",\"enum\":[\"rule\",\"llm\",\"board\"],\"description\":\"Planning strategy (default 'rule')\"},",
        "\"planner\":{\"type\":\"string\",\"description\":\"Optional preferred peer name for 'board' plan mode\"},",
        "\"plan_strict\":{\"type\":\"boolean\",\"description\":\"Fail instead of falling back to rule decomposition when llm/board planning fails\"},",
        "\"review\":{\"type\":\"boolean\",\"description\":\"Automatically spawn review tasks for completed subtasks (up to 3 rounds)\"},",
        "\"use_board\":{\"type\":\"boolean\",\"description\":\"Execute on the configured task board (or an in-memory board if --board is unset)\"},",
        "\"workers\":{\"type\":\"integer\",\"description\":\"Board worker count (1-16, default auto)\"},",
        "\"max_attempts\":{\"type\":\"integer\",\"description\":\"Maximum attempts per board task (1-100, default 2)\"},",
        "\"timeout_ms\":{\"type\":\"integer\",\"description\":\"Optional overall board timeout in milliseconds (0 = no timeout)\"}",
        "},\"required\":[\"task\"]}},",
        "{\"name\":\"minibrain_tokenize\",",
        "\"description\":\"Encode text into MiniBrain GGUF token IDs and count tokens.\",",
        "\"inputSchema\":{\"type\":\"object\",\"properties\":{",
        "\"text\":{\"type\":\"string\",\"description\":\"Text to tokenize\"},",
        "\"add_bos\":{\"type\":\"boolean\",\"description\":\"Prepend BOS token (default false)\"},",
        "\"add_eos\":{\"type\":\"boolean\",\"description\":\"Append EOS token (default false)\"}",
        "},\"required\":[\"text\"]}},",
        "{\"name\":\"minibrain_model_info\",",
        "\"description\":\"Return architecture, context length, vocabulary size, KV cache size, and active SIMD backend of the loaded MiniBrain model.\",",
        "\"inputSchema\":{\"type\":\"object\",\"properties\":{}}}"
);

const BOARD_TOOLS_JSON: &str = concat!(
        "{\"name\":\"minibrain_board_list\",",
        "\"description\":\"List tasks on the shared MiniBrain task board with per-state counts.\",",
        "\"inputSchema\":{\"type\":\"object\",\"properties\":{",
        "\"status\":{\"type\":\"string\",\"description\":\"Optional filter: pending, running, done, failed\"},",
        "\"group\":{\"type\":\"string\",\"description\":\"Optional group filter\"}",
        "}}},",
        "{\"name\":\"minibrain_board_add\",",
        "\"description\":\"Add a task to the shared task board. It becomes claimable once every dependency is done.\",",
        "\"inputSchema\":{\"type\":\"object\",\"properties\":{",
        "\"prompt\":{\"type\":\"string\",\"description\":\"What the task should do\"},",
        "\"title\":{\"type\":\"string\",\"description\":\"Short title (defaults to the prompt start)\"},",
        "\"capability\":{\"type\":\"string\",\"description\":\"code, research, deep-reasoning, general (default general)\"},",
        "\"deps\":{\"type\":\"array\",\"items\":{\"type\":\"integer\"},\"description\":\"Ids of tasks that must finish first\"},",
        "\"preferred_agent\":{\"type\":\"string\",\"description\":\"Agent that should be offered this task first\"},",
        "\"group\":{\"type\":\"string\",\"description\":\"Optional group name\"},",
        "\"max_attempts\":{\"type\":\"integer\",\"description\":\"Attempts before the task is marked failed (default 3)\"},",
        "\"needs_review\":{\"type\":\"boolean\",\"description\":\"Auto-spawn a capability=review task when this task completes\"}",
        "},\"required\":[\"prompt\"]}},",
        "{\"name\":\"minibrain_board_claim\",",
        "\"description\":\"Atomically claim the next ready task you can do. Returns the task (run_prompt includes results of its dependencies and any review feedback) or null.\",",
        "\"inputSchema\":{\"type\":\"object\",\"properties\":{",
        "\"agent\":{\"type\":\"string\",\"description\":\"Your agent name (used for complete/fail)\"},",
        "\"capabilities\":{\"type\":\"array\",\"items\":{\"type\":\"string\"},\"description\":\"Capabilities you can handle (empty = any)\"},",
        "\"group\":{\"type\":\"string\",\"description\":\"Only claim from this group\"},",
        "\"lease_sec\":{\"type\":\"integer\",\"description\":\"Lease length in seconds (default 600)\"}",
        "},\"required\":[\"agent\"]}},",
        "{\"name\":\"minibrain_board_heartbeat\",",
        "\"description\":\"Extend the lease on a task you are still working on.\",",
        "\"inputSchema\":{\"type\":\"object\",\"properties\":{",
        "\"id\":{\"type\":\"integer\"},\"agent\":{\"type\":\"string\"},",
        "\"lease_sec\":{\"type\":\"integer\",\"description\":\"New lease length in seconds (default 600)\"}",
        "},\"required\":[\"id\",\"agent\"]}},",
        "{\"name\":\"minibrain_board_complete\",",
        "\"description\":\"Report the result of a task you claimed. Returns review_task_id if an auto-review task was spawned.\",",
        "\"inputSchema\":{\"type\":\"object\",\"properties\":{",
        "\"id\":{\"type\":\"integer\"},\"agent\":{\"type\":\"string\"},",
        "\"result\":{\"type\":\"string\",\"description\":\"Task output\"},",
        "\"cost_usd\":{\"type\":\"number\",\"description\":\"Optional estimated USD cost for the scorecard\"}",
        "},\"required\":[\"id\",\"agent\",\"result\"]}},",
        "{\"name\":\"minibrain_board_fail\",",
        "\"description\":\"Report that a claimed task failed. It is retried until its attempts run out.\",",
        "\"inputSchema\":{\"type\":\"object\",\"properties\":{",
        "\"id\":{\"type\":\"integer\"},\"agent\":{\"type\":\"string\"},",
        "\"error\":{\"type\":\"string\",\"description\":\"What went wrong\"},",
        "\"cost_usd\":{\"type\":\"number\",\"description\":\"Optional estimated USD cost for the scorecard\"}",
        "},\"required\":[\"id\",\"agent\",\"error\"]}},",
        "{\"name\":\"minibrain_board_requeue\",",
        "\"description\":\"Requeue a failed or done task back to pending with optional feedback shown on the next run.\",",
        "\"inputSchema\":{\"type\":\"object\",\"properties\":{",
        "\"id\":{\"type\":\"integer\"},",
        "\"feedback\":{\"type\":\"string\",\"description\":\"Optional review feedback attached to the task\"}",
        "},\"required\":[\"id\"]}},",
        "{\"name\":\"minibrain_board_review\",",
        "\"description\":\"Submit a review verdict for a claimed review task. Rejecting atomically requeues the target task with feedback.\",",
        "\"inputSchema\":{\"type\":\"object\",\"properties\":{",
        "\"id\":{\"type\":\"integer\"},\"agent\":{\"type\":\"string\"},",
        "\"approved\":{\"type\":\"boolean\"},",
        "\"feedback\":{\"type\":\"string\",\"description\":\"Optional feedback (required context when rejecting)\"},",
        "\"cost_usd\":{\"type\":\"number\",\"description\":\"Optional estimated USD cost for the scorecard\"}",
        "},\"required\":[\"id\",\"agent\",\"approved\"]}},",
        "{\"name\":\"minibrain_board_scorecard\",",
        "\"description\":\"Return per-(agent, capability) success rate, latency, cost, and routing score from the task board.\",",
        "\"inputSchema\":{\"type\":\"object\",\"properties\":{}}}"
);

fn tools_list_json(board_enabled: bool) -> String {
    if board_enabled {
        format!("{{\"tools\":[{CORE_TOOLS_JSON},{BOARD_TOOLS_JSON}]}}")
    } else {
        format!("{{\"tools\":[{CORE_TOOLS_JSON}]}}")
    }
}

fn arg_str<'a>(args: &'a std::collections::HashMap<String, JsonVal>, key: &str) -> Option<&'a str> {
    args.get(key)
        .and_then(JsonVal::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

fn arg_u64(args: &std::collections::HashMap<String, JsonVal>, key: &str) -> Option<u64> {
    args.get(key)
        .and_then(JsonVal::as_f64)
        .filter(|v| v.is_finite() && *v >= 0.0 && v.fract() == 0.0)
        .map(|v| v as u64)
}

fn arg_cost_usd(args: &std::collections::HashMap<String, JsonVal>) -> Option<f64> {
    args.get("cost_usd")
        .and_then(JsonVal::as_f64)
        .filter(|v| v.is_finite() && *v >= 0.0)
}

fn arg_str_list(args: &std::collections::HashMap<String, JsonVal>, key: &str) -> Vec<String> {
    match args.get(key) {
        Some(JsonVal::Arr(items)) => items
            .iter()
            .filter_map(JsonVal::as_str)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect(),
        Some(JsonVal::Str(s)) => s
            .split(',')
            .map(|p| p.trim().to_string())
            .filter(|p| !p.is_empty())
            .collect(),
        _ => Vec::new(),
    }
}

/// Handle a `minibrain_board_*` tool call. `Ok(None)` means the name is not a board tool.
fn handle_board_tool(
    name: &str,
    args: &std::collections::HashMap<String, JsonVal>,
    board_path: &std::path::Path,
) -> Option<Result<String, String>> {
    if !name.starts_with("minibrain_board_") {
        return None;
    }
    let run = || -> Result<String, String> {
        let board = TaskBoard::open(board_path)?;
        let need_id = || arg_u64(args, "id").ok_or_else(|| format!("{name} requires integer 'id'"));
        let need_agent =
            || arg_str(args, "agent").ok_or_else(|| format!("{name} requires string 'agent'"));
        let lease_ms = arg_u64(args, "lease_sec")
            .map(|s| s.saturating_mul(1000))
            .unwrap_or(DEFAULT_LEASE_MS);
        match name {
            "minibrain_board_list" => {
                let status = match arg_str(args, "status") {
                    Some(s) => Some(TaskStatus::parse(s)?),
                    None => None,
                };
                let group = arg_str(args, "group");
                let items: Vec<String> = board
                    .list()?
                    .iter()
                    .filter(|t| status.is_none_or(|s| t.status == s))
                    .filter(|t| group.is_none_or(|g| t.group == g))
                    .map(task_to_json)
                    .collect();
                Ok(format!(
                    "{{\"counts\":{},\"tasks\":[{}]}}",
                    counts_to_json(&board.counts()?),
                    items.join(",")
                ))
            }
            "minibrain_board_add" => {
                let prompt = arg_str(args, "prompt")
                    .ok_or_else(|| "minibrain_board_add requires string 'prompt'".to_string())?;
                let deps = match args.get("deps") {
                    Some(JsonVal::Arr(items)) => items
                        .iter()
                        .map(|d| match d {
                            JsonVal::Num(n) if *n >= 1.0 && n.fract() == 0.0 => Ok(*n as u64),
                            _ => Err("deps must be positive integers".to_string()),
                        })
                        .collect::<Result<Vec<_>, _>>()?,
                    _ => Vec::new(),
                };
                let id = board.add_task(NewTask {
                    group: arg_str(args, "group").unwrap_or("").to_string(),
                    title: arg_str(args, "title").unwrap_or("").to_string(),
                    prompt: prompt.to_string(),
                    capability: arg_str(args, "capability").unwrap_or("general").to_string(),
                    preferred_agent: arg_str(args, "preferred_agent").map(str::to_string),
                    deps,
                    max_attempts: arg_u64(args, "max_attempts")
                        .map(|v| v.clamp(1, 100) as u32)
                        .unwrap_or(DEFAULT_MAX_ATTEMPTS),
                    needs_review: args
                        .get("needs_review")
                        .and_then(JsonVal::as_bool)
                        .unwrap_or(false),
                })?;
                Ok(format!("{{\"id\":{id}}}"))
            }
            "minibrain_board_claim" => {
                let me = AgentSpec {
                    name: need_agent()?.to_string(),
                    capabilities: arg_str_list(args, "capabilities"),
                };
                let claimed = match arg_str(args, "group") {
                    Some(g) => board.claim_in_group(&me, g, lease_ms)?,
                    None => board.claim(&me, lease_ms)?,
                };
                match claimed {
                    Some(t) => {
                        let run_prompt = board.prompt_with_dependency_results(&t)?;
                        Ok(format!(
                            "{{\"task\":{},\"run_prompt\":\"{}\"}}",
                            task_to_json(&t),
                            json_escape(&run_prompt)
                        ))
                    }
                    None => Ok("{\"task\":null}".to_string()),
                }
            }
            "minibrain_board_heartbeat" => {
                let until = board.heartbeat(need_id()?, need_agent()?, lease_ms)?;
                Ok(format!("{{\"lease_until_ms\":{until}}}"))
            }
            "minibrain_board_complete" => {
                let result = args
                    .get("result")
                    .and_then(JsonVal::as_str)
                    .ok_or_else(|| {
                        "minibrain_board_complete requires string 'result'".to_string()
                    })?;
                let out = board.complete_with(
                    need_id()?,
                    need_agent()?,
                    result,
                    CompleteOptions {
                        executed_by: None,
                        cost_usd: arg_cost_usd(args),
                    },
                )?;
                let rid = out
                    .review_task_id
                    .map(|r| r.to_string())
                    .unwrap_or_else(|| "null".to_string());
                Ok(format!("{{\"status\":\"done\",\"review_task_id\":{rid}}}"))
            }
            "minibrain_board_fail" => {
                let error = arg_str(args, "error").unwrap_or("failed without details");
                let opts = CompleteOptions {
                    executed_by: None,
                    cost_usd: arg_cost_usd(args),
                };
                Ok(match board.fail_with(need_id()?, need_agent()?, error, opts)? {
                    FailOutcome::Retrying {
                        attempts,
                        max_attempts,
                    } => format!(
                        "{{\"status\":\"pending\",\"attempts\":{attempts},\"max_attempts\":{max_attempts}}}"
                    ),
                    FailOutcome::Failed { cascaded } => {
                        let ids: Vec<String> = cascaded.iter().map(u64::to_string).collect();
                        format!(
                            "{{\"status\":\"failed\",\"cascaded\":[{}]}}",
                            ids.join(",")
                        )
                    }
                })
            }
            "minibrain_board_requeue" => {
                let ids: Vec<String> = board
                    .requeue_with_feedback(need_id()?, arg_str(args, "feedback"))?
                    .iter()
                    .map(u64::to_string)
                    .collect();
                Ok(format!("{{\"requeued\":[{}]}}", ids.join(",")))
            }
            "minibrain_board_review" => {
                let approved =
                    args.get("approved")
                        .and_then(JsonVal::as_bool)
                        .ok_or_else(|| {
                            "minibrain_board_review requires boolean 'approved'".to_string()
                        })?;
                let out = board.submit_review(
                    need_id()?,
                    need_agent()?,
                    approved,
                    arg_str(args, "feedback"),
                    CompleteOptions {
                        executed_by: None,
                        cost_usd: arg_cost_usd(args),
                    },
                )?;
                let req: Vec<String> = out.requeued.iter().map(u64::to_string).collect();
                Ok(format!(
                    "{{\"review_task_id\":{},\"target_task_id\":{},\"approved\":{},\"requeued\":[{}]}}",
                    out.review_task_id,
                    out.target_task_id,
                    out.approved,
                    req.join(",")
                ))
            }
            "minibrain_board_scorecard" => Ok(board.scorecard()?.to_json()),
            other => Err(format!("unknown board tool {other:?}")),
        }
    };
    Some(run())
}

fn handle_tool_call(
    params: &std::collections::HashMap<String, JsonVal>,
    model: &LlamaModel,
    tok: &Tokenizer,
    session: &mut InferenceSession,
    history: &mut Vec<ChatMessage>,
    cfg: &McpConfig,
) -> Result<String, (i32, String)> {
    let name = params
        .get("name")
        .and_then(JsonVal::as_str)
        .ok_or_else(|| (-32602, "missing tool 'name'".to_string()))?;
    let empty_map = std::collections::HashMap::new();
    let args = params
        .get("arguments")
        .and_then(JsonVal::as_obj)
        .unwrap_or(&empty_map);

    if let Some(board_path) = cfg.board.as_deref() {
        if let Some(res) = handle_board_tool(name, args, board_path) {
            return Ok(match res {
                Ok(json) => tool_text_result(&json, false),
                Err(e) => tool_text_result(&e, true),
            });
        }
    }

    match name {
        "minibrain_model_info" => {
            let info = format!(
                "{{\"model\":\"{}\",\"arch\":\"llama\",\"vocab_size\":{},\"context_length\":{},\"n_layer\":{},\"n_embd\":{},\"n_head\":{},\"n_kv_head\":{},\"kv_cache_kb\":{:.1},\"simd\":\"{}\",\"history_messages\":{}}}",
                json_escape(&model.cfg.name),
                model.cfg.vocab_size,
                model.cfg.context_length,
                model.cfg.n_layer,
                model.cfg.n_embd,
                model.cfg.n_head,
                model.cfg.n_kv_head,
                (session.state.kv_cache_bytes() as f64) / 1024.0,
                simd_backend_name(),
                history.len(),
            );
            Ok(tool_text_result(&info, false))
        }
        "minibrain_tokenize" => {
            let text = args.get("text").and_then(JsonVal::as_str).ok_or_else(|| {
                (
                    -32602,
                    "minibrain_tokenize requires string 'text'".to_string(),
                )
            })?;
            let add_bos = args
                .get("add_bos")
                .and_then(JsonVal::as_bool)
                .unwrap_or(false);
            let add_eos = args
                .get("add_eos")
                .and_then(JsonVal::as_bool)
                .unwrap_or(false);
            let ids = tok.encode(text, Some(add_bos), Some(add_eos));
            let joined: Vec<String> = ids.iter().map(u32::to_string).collect();
            let payload = format!("{{\"count\":{},\"ids\":[{}]}}", ids.len(), joined.join(","));
            Ok(tool_text_result(&payload, false))
        }
        "minibrain_complete" => {
            let prompt = args
                .get("prompt")
                .and_then(JsonVal::as_str)
                .ok_or_else(|| {
                    (
                        -32602,
                        "minibrain_complete requires string 'prompt'".to_string(),
                    )
                })?;
            let max_tokens = args
                .get("max_tokens")
                .and_then(JsonVal::as_f64)
                .map(|v| (v.max(1.0) as usize).min(model.cfg.context_length))
                .unwrap_or(64.min(model.cfg.context_length));
            let temperature = args
                .get("temperature")
                .and_then(JsonVal::as_f64)
                .map(|v| v.max(0.0) as f32)
                .unwrap_or(0.7);
            let msgs = vec![ChatMessage {
                role: "user".to_string(),
                content: prompt.to_string(),
            }];
            let prompt_ids = encode_messages_fit(tok, &msgs, true, session.state.max_ctx);
            let gcfg = GenerateConfig {
                max_tokens,
                sample: SampleConfig {
                    temperature,
                    top_k: 40,
                    top_p: 0.95,
                },
                threads: cfg.threads,
                raw_mode: true,
                ignore_eos: false,
            };
            match generate_reply(model, tok, session, &prompt_ids, &gcfg, |_| Ok(())) {
                Ok(res) => Ok(tool_text_result(&res.text, false)),
                Err(e) => Ok(tool_text_result(&e, true)),
            }
        }
        "minibrain_chat" => {
            let msg = args
                .get("message")
                .and_then(JsonVal::as_str)
                .ok_or_else(|| {
                    (
                        -32602,
                        "minibrain_chat requires string 'message'".to_string(),
                    )
                })?;
            let reset = args
                .get("reset")
                .and_then(JsonVal::as_bool)
                .unwrap_or(false);
            if reset {
                history.clear();
                session.reset_cache();
            }
            if let Some(sys_raw) = args.get("system").and_then(JsonVal::as_str) {
                let sys_text = match resolve_system_prompt(sys_raw) {
                    Ok(s) => s,
                    Err(e) => return Ok(tool_text_result(&e, true)),
                };
                if history.first().map(|m| m.role.as_str()) == Some("system") {
                    history[0].content = sys_text;
                } else {
                    history.insert(
                        0,
                        ChatMessage {
                            role: "system".to_string(),
                            content: sys_text,
                        },
                    );
                }
            }
            let max_tokens = args
                .get("max_tokens")
                .and_then(JsonVal::as_f64)
                .map(|v| (v.max(1.0) as usize).min(model.cfg.context_length))
                .unwrap_or(128.min(model.cfg.context_length));
            let temperature = args
                .get("temperature")
                .and_then(JsonVal::as_f64)
                .map(|v| v.max(0.0) as f32)
                .unwrap_or(0.7);
            let raw_mode = args
                .get("raw")
                .and_then(JsonVal::as_bool)
                .unwrap_or(cfg.default_raw);

            history.push(ChatMessage {
                role: "user".to_string(),
                content: msg.to_string(),
            });
            let prompt_ids = encode_messages_fit(tok, history, raw_mode, session.state.max_ctx);
            let gcfg = GenerateConfig {
                max_tokens,
                sample: SampleConfig {
                    temperature,
                    top_k: 40,
                    top_p: 0.95,
                },
                threads: cfg.threads,
                raw_mode,
                ignore_eos: false,
            };
            match generate_reply(model, tok, session, &prompt_ids, &gcfg, |_| Ok(())) {
                Ok(res) => {
                    history.push(ChatMessage {
                        role: "assistant".to_string(),
                        content: res.text.clone(),
                    });
                    Ok(tool_text_result(&res.text, false))
                }
                Err(e) => {
                    history.pop();
                    Ok(tool_text_result(&e, true))
                }
            }
        }
        "minibrain_handoff" => {
            let task = args.get("task").and_then(JsonVal::as_str).ok_or_else(|| {
                (
                    -32602,
                    "minibrain_handoff requires string 'task'".to_string(),
                )
            })?;
            let context_summary = args
                .get("context")
                .and_then(JsonVal::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| summarize_history(history, 6, 1200));
            let requested_peer = args
                .get("peer")
                .and_then(JsonVal::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(str::to_string);
            let target_capability = args
                .get("capability")
                .and_then(JsonVal::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(str::to_string);
            let pkt = HandoffPacket {
                task: task.to_string(),
                context_summary,
                requested_peer,
                target_capability,
                source_agent: model.cfg.name.clone(),
            };
            let res = cfg.peers.dispatch_with_fallback(&pkt, |rendered| {
                let msgs = vec![ChatMessage {
                    role: "user".to_string(),
                    content: rendered.to_string(),
                }];
                let prompt_ids =
                    encode_messages_fit(tok, &msgs, cfg.default_raw, session.state.max_ctx);
                let gcfg = GenerateConfig {
                    max_tokens: 128.min(model.cfg.context_length),
                    sample: SampleConfig {
                        temperature: 0.7,
                        top_k: 40,
                        top_p: 0.95,
                    },
                    threads: cfg.threads,
                    raw_mode: cfg.default_raw,
                    ignore_eos: false,
                };
                generate_reply(model, tok, session, &prompt_ids, &gcfg, |_| Ok(())).map(|r| r.text)
            });
            match res {
                Ok(hr) => {
                    history.push(ChatMessage {
                        role: "user".to_string(),
                        content: task.to_string(),
                    });
                    history.push(ChatMessage {
                        role: "assistant".to_string(),
                        content: hr.reply.clone(),
                    });
                    Ok(tool_text_result(&format_handoff_result_json(&hr), false))
                }
                Err(e) => Ok(tool_text_result(&e, true)),
            }
        }
        "minibrain_orchestrate" => {
            let task = args
                .get("task")
                .and_then(JsonVal::as_str)
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| {
                    (
                        -32602,
                        "minibrain_orchestrate requires non-empty string 'task'".to_string(),
                    )
                })?;
            let plan_mode = match args.get("plan_mode") {
                None | Some(JsonVal::Null) => PlanMode::Rule,
                Some(JsonVal::Str(s)) => PlanMode::parse(s).map_err(|e| (-32602, e))?,
                Some(_) => {
                    return Err((
                        -32602,
                        "'plan_mode' must be a string ('rule', 'llm', or 'board')".to_string(),
                    ));
                }
            };
            let planner = arg_str(args, "planner").map(str::to_string);
            let plan_strict = args
                .get("plan_strict")
                .and_then(JsonVal::as_bool)
                .unwrap_or(false);
            let use_board = args
                .get("use_board")
                .or_else(|| args.get("board"))
                .and_then(JsonVal::as_bool)
                .unwrap_or(false);
            let review = args
                .get("review")
                .and_then(JsonVal::as_bool)
                .unwrap_or(false);
            let workers = args
                .get("workers")
                .and_then(JsonVal::as_f64)
                .map(|v| (v.max(1.0) as usize).min(16))
                .unwrap_or(0);
            let max_attempts = args
                .get("max_attempts")
                .and_then(JsonVal::as_f64)
                .map(|v| (v.max(1.0) as u32).min(100))
                .unwrap_or(BoardOrchestrateConfig::default().max_attempts);
            let timeout_ms = args
                .get("timeout_ms")
                .and_then(JsonVal::as_f64)
                .filter(|v| v.is_finite() && *v >= 0.0)
                .map(|v| v.round() as u64)
                .unwrap_or(0);
            let context_summary = args
                .get("context")
                .and_then(JsonVal::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| summarize_history(history, 6, 1200));
            let max_subtasks = args
                .get("max_subtasks")
                .and_then(JsonVal::as_f64)
                .map(|v| (v.max(1.0) as usize).min(8))
                .unwrap_or(4);
            let ocfg = OrchestrateConfig {
                max_subtasks,
                parallel: true,
                source_agent: model.cfg.name.clone(),
            };
            let gcfg = GenerateConfig {
                max_tokens: 128.min(model.cfg.context_length),
                sample: SampleConfig {
                    temperature: 0.7,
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
                    let prompt_ids =
                        encode_messages_fit(tok, &msgs, cfg.default_raw, session.state.max_ctx);
                    generate_reply(model, tok, session, &prompt_ids, &gcfg, |_| Ok(()))
                        .map(|r| r.text)
                });
                return match res {
                    Ok(or) => {
                        history.push(ChatMessage {
                            role: "user".to_string(),
                            content: task.to_string(),
                        });
                        history.push(ChatMessage {
                            role: "assistant".to_string(),
                            content: or.final_reply.clone(),
                        });
                        Ok(tool_text_result(&format_orchestration_json(&or), false))
                    }
                    Err(e) => Ok(tool_text_result(&e, true)),
                };
            }

            let board = match cfg.board.as_deref() {
                Some(bp) => match TaskBoard::open(bp) {
                    Ok(b) => b,
                    Err(e) => return Ok(tool_text_result(&e, true)),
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
                    plan_with_local_llm(
                        model,
                        tok,
                        session,
                        task,
                        &context_summary,
                        &gcfg,
                        max_subtasks,
                    )
                },
            ) {
                Ok(r) => r,
                Err(e) => return Ok(tool_text_result(&e, true)),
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
                    let prompt_ids =
                        encode_messages_fit(tok, &msgs, cfg.default_raw, session.state.max_ctx);
                    generate_reply(model, tok, session, &prompt_ids, &gcfg, |_| Ok(()))
                        .map(|r| r.text)
                },
            );
            match run {
                Ok(r) => {
                    history.push(ChatMessage {
                        role: "user".to_string(),
                        content: task.to_string(),
                    });
                    history.push(ChatMessage {
                        role: "assistant".to_string(),
                        content: r.result.final_reply.clone(),
                    });
                    let out = format_planned_board_orchestration_json(
                        &r,
                        plan_mode,
                        &resolved.planner,
                        resolved.planning_task_id,
                        resolved.fallback_reason.as_deref(),
                    );
                    Ok(tool_text_result(&out, false))
                }
                Err(e) => Ok(tool_text_result(&e, true)),
            }
        }
        other => Err((-32602, format!("unknown tool {other:?}"))),
    }
}

/// Serve MCP JSON-RPC 2.0 requests line-by-line from `reader` and write responses to `writer`.
pub fn run_mcp_io<R: BufRead, W: Write>(
    mut reader: R,
    mut writer: W,
    model: &LlamaModel,
    tok: &Tokenizer,
    cfg: &McpConfig,
) -> Result<(), String> {
    let mut session = InferenceSession::new(model, cfg.seed);
    let mut history: Vec<ChatMessage> = Vec::new();
    let mut line = String::new();

    loop {
        line.clear();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("mcp stdin read error: {e}"))?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let parsed = match parse_json(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let resp = err_response("null", -32700, &format!("parse error: {e}"));
                writeln!(writer, "{resp}").map_err(|e| e.to_string())?;
                writer.flush().map_err(|e| e.to_string())?;
                continue;
            }
        };
        let Some(obj) = parsed.as_obj() else {
            let resp = err_response("null", -32600, "JSON-RPC message must be an object");
            writeln!(writer, "{resp}").map_err(|e| e.to_string())?;
            writer.flush().map_err(|e| e.to_string())?;
            continue;
        };

        let id_val = obj.get("id");
        let is_notification = id_val.is_none();
        let id_json = format_json_id(id_val);
        let method = obj.get("method").and_then(JsonVal::as_str).unwrap_or("");

        if is_notification {
            // Notifications (e.g. notifications/initialized, notifications/cancelled) expect no reply.
            continue;
        }

        let response = match method {
            "initialize" => {
                let init_res = format!(
                    "{{\"protocolVersion\":\"{MCP_PROTOCOL_VERSION}\",\"capabilities\":{{\"tools\":{{}}}},\"serverInfo\":{{\"name\":\"minibrain-rs\",\"version\":\"0.1.0\"}},\"instructions\":\"Local zero-dependency MiniBrain GGUF inference server (model={}, simd={}).\"}}",
                    json_escape(&model.cfg.name),
                    simd_backend_name(),
                );
                ok_response(&id_json, &init_res)
            }
            "ping" => ok_response(&id_json, "{}"),
            "tools/list" => ok_response(&id_json, &tools_list_json(cfg.board.is_some())),
            "tools/call" => {
                let empty = std::collections::HashMap::new();
                let params = obj
                    .get("params")
                    .and_then(JsonVal::as_obj)
                    .unwrap_or(&empty);
                match handle_tool_call(params, model, tok, &mut session, &mut history, cfg) {
                    Ok(res) => ok_response(&id_json, &res),
                    Err((code, msg)) => err_response(&id_json, code, &msg),
                }
            }
            other => err_response(&id_json, -32601, &format!("method not found: {other}")),
        };

        writeln!(writer, "{response}").map_err(|e| e.to_string())?;
        writer.flush().map_err(|e| e.to_string())?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tools_list_schema_is_valid_json() {
        for (board, expected) in [(false, 6), (true, 15)] {
            let parsed = parse_json(&tools_list_json(board)).unwrap();
            let tools = parsed
                .as_obj()
                .unwrap()
                .get("tools")
                .and_then(JsonVal::as_arr)
                .unwrap();
            assert_eq!(tools.len(), expected);
            let orch = tools
                .iter()
                .find(|t| {
                    t.as_obj()
                        .and_then(|o| o.get("name"))
                        .and_then(JsonVal::as_str)
                        == Some("minibrain_orchestrate")
                })
                .and_then(JsonVal::as_obj)
                .unwrap();
            let props = orch
                .get("inputSchema")
                .and_then(JsonVal::as_obj)
                .and_then(|s| s.get("properties"))
                .and_then(JsonVal::as_obj)
                .unwrap();
            for key in [
                "task",
                "plan_mode",
                "planner",
                "plan_strict",
                "review",
                "use_board",
                "workers",
                "max_attempts",
                "timeout_ms",
            ] {
                assert!(props.contains_key(key), "missing schema key {key}");
            }
        }
    }

    #[test]
    fn board_tools_claim_complete_roundtrip() {
        let mut path = std::env::temp_dir();
        path.push(format!("minibrain_mcp_board_{}.json", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let call = |name: &str, args_json: &str| -> Result<JsonVal, String> {
            let args = parse_json(args_json).unwrap();
            let map = args.as_obj().unwrap().clone();
            handle_board_tool(name, &map, &path)
                .expect("board tool")
                .map(|s| parse_json(&s).unwrap())
        };
        call(
            "minibrain_board_add",
            r#"{"prompt":"collect facts","capability":"research"}"#,
        )
        .unwrap();
        call(
            "minibrain_board_add",
            r#"{"prompt":"write code","capability":"code","deps":[1]}"#,
        )
        .unwrap();

        let none = call(
            "minibrain_board_claim",
            r#"{"agent":"coder","capabilities":["code"]}"#,
        )
        .unwrap();
        assert!(matches!(
            none.as_obj().unwrap().get("task"),
            Some(JsonVal::Null)
        ));

        let got = call(
            "minibrain_board_claim",
            r#"{"agent":"r","capabilities":"research"}"#,
        )
        .unwrap();
        let task = got.as_obj().unwrap().get("task").unwrap().as_obj().unwrap();
        assert_eq!(task.get("id").and_then(JsonVal::as_f64), Some(1.0));
        call(
            "minibrain_board_complete",
            r#"{"id":1,"agent":"r","result":"FACTS"}"#,
        )
        .unwrap();
        assert!(call(
            "minibrain_board_complete",
            r#"{"id":1,"agent":"r","result":"again"}"#
        )
        .is_err());

        let got = call(
            "minibrain_board_claim",
            r#"{"agent":"coder","capabilities":["code"]}"#,
        )
        .unwrap();
        let run_prompt = got
            .as_obj()
            .unwrap()
            .get("run_prompt")
            .and_then(JsonVal::as_str)
            .unwrap();
        assert!(run_prompt.contains("FACTS"));
        let failed = call(
            "minibrain_board_fail",
            r#"{"id":2,"agent":"coder","error":"x"}"#,
        )
        .unwrap();
        assert_eq!(
            failed
                .as_obj()
                .unwrap()
                .get("status")
                .and_then(JsonVal::as_str),
            Some("pending")
        );

        let listed = call("minibrain_board_list", r#"{"status":"done"}"#).unwrap();
        let obj = listed.as_obj().unwrap();
        assert_eq!(obj.get("tasks").and_then(JsonVal::as_arr).unwrap().len(), 1);

        // Review spawn -> reject with feedback -> retry -> approve -> scorecard.
        let rev_added = call(
            "minibrain_board_add",
            r#"{"prompt":"ship patch","capability":"code","needs_review":true,"group":"rev"}"#,
        )
        .unwrap();
        let tid = rev_added
            .as_obj()
            .unwrap()
            .get("id")
            .and_then(JsonVal::as_f64)
            .unwrap() as u64;
        call(
            "minibrain_board_claim",
            r#"{"agent":"coder","capabilities":["code"],"group":"rev"}"#,
        )
        .unwrap();
        let done = call(
            "minibrain_board_complete",
            &format!(r#"{{"id":{tid},"agent":"coder","result":"v1","cost_usd":0.001}}"#),
        )
        .unwrap();
        let rid = done
            .as_obj()
            .unwrap()
            .get("review_task_id")
            .and_then(JsonVal::as_f64)
            .unwrap() as u64;
        call(
            "minibrain_board_claim",
            r#"{"agent":"reviewer","capabilities":["review"],"group":"rev"}"#,
        )
        .unwrap();
        let rej = call(
            "minibrain_board_review",
            &format!(r#"{{"id":{rid},"agent":"reviewer","approved":false,"feedback":"add test"}}"#),
        )
        .unwrap();
        assert_eq!(
            rej.as_obj()
                .unwrap()
                .get("approved")
                .and_then(JsonVal::as_bool),
            Some(false)
        );
        let retry = call(
            "minibrain_board_claim",
            r#"{"agent":"coder","capabilities":["code"],"group":"rev"}"#,
        )
        .unwrap();
        assert!(retry
            .as_obj()
            .unwrap()
            .get("run_prompt")
            .and_then(JsonVal::as_str)
            .unwrap()
            .contains("add test"));
        let done2 = call(
            "minibrain_board_complete",
            &format!(r#"{{"id":{tid},"agent":"coder","result":"v2"}}"#),
        )
        .unwrap();
        let rid2 = done2
            .as_obj()
            .unwrap()
            .get("review_task_id")
            .and_then(JsonVal::as_f64)
            .unwrap() as u64;
        call(
            "minibrain_board_claim",
            r#"{"agent":"reviewer","capabilities":["review"],"group":"rev"}"#,
        )
        .unwrap();
        call(
            "minibrain_board_review",
            &format!(r#"{{"id":{rid2},"agent":"reviewer","approved":true}}"#),
        )
        .unwrap();
        let req = call(
            "minibrain_board_requeue",
            &format!(r#"{{"id":{tid},"feedback":"recheck"}}"#),
        )
        .unwrap();
        assert_eq!(
            req.as_obj()
                .unwrap()
                .get("requeued")
                .and_then(JsonVal::as_arr)
                .unwrap()
                .len(),
            1
        );
        let sc = call("minibrain_board_scorecard", "{}").unwrap();
        assert!(!sc
            .as_obj()
            .unwrap()
            .get("entries")
            .and_then(JsonVal::as_arr)
            .unwrap()
            .is_empty());

        assert!(handle_board_tool("minibrain_chat", &Default::default(), &path).is_none());
        let _ = std::fs::remove_file(&path);
    }
}
