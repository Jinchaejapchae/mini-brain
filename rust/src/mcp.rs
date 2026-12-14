//! Zero-dependency Model Context Protocol (MCP) JSON-RPC 2.0 server over stdio.
//!
//! Lets any MCP-compatible AI agent (Claude Desktop, Claude Code, Cursor, Windsurf,
//! OpenAI Agents SDK, Gemini CLI, etc.) talk directly to a local MiniBrain GGUF model
//! with zero Python/PyTorch dependency.

use std::io::{BufRead, Write};

use crate::chat::{
    encode_messages_fit, generate_reply, resolve_system_prompt, ChatMessage, GenerateConfig,
    InferenceSession,
};
use crate::hub::{format_handoff_result_json, summarize_history, HandoffPacket, PeerHub};
use crate::model::LlamaModel;
use crate::orchestrator::{format_orchestration_json, orchestrate, OrchestrateConfig};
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

fn tools_list_json() -> &'static str {
    concat!(
        "{\"tools\":[",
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
        "\"max_subtasks\":{\"type\":\"integer\",\"description\":\"Maximum parallel subtasks (1-8, default 4)\"}",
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
        "\"inputSchema\":{\"type\":\"object\",\"properties\":{}}}",
        "]}"
    )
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
            let task = args.get("task").and_then(JsonVal::as_str).ok_or_else(|| {
                (
                    -32602,
                    "minibrain_orchestrate requires string 'task'".to_string(),
                )
            })?;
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
            let res = orchestrate(&cfg.peers, task, &context_summary, &ocfg, |rendered| {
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
            "tools/list" => ok_response(&id_json, tools_list_json()),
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
        let parsed = parse_json(tools_list_json()).unwrap();
        let tools = parsed
            .as_obj()
            .unwrap()
            .get("tools")
            .and_then(JsonVal::as_arr)
            .unwrap();
        assert_eq!(tools.len(), 6);
    }
}
