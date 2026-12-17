//! Zero-dependency local OpenAI-compatible HTTP server (`GET /`, `/health`, `/v1/models`,
//! `POST /v1/chat/completions` with non-streaming and SSE streaming) for `minibrain-rs serve`.

use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::board::TaskBoard;
use crate::chat::{
    encode_messages_fit, generate_reply, ChatMessage, GenerateConfig, InferenceSession,
};
use crate::cost::{
    classify_complexity, compress_context, estimate_tokens, is_volatile_query, normalize_cache_key,
    peer_cost_tier, CachedReply, PeerCostTier, ResponseCache, SavingsLedger, TaskComplexity,
};
use crate::distill::{
    append_distill_record, count_distill_records, format_memory_context, search_distill_memory,
};
use crate::hub::{
    format_handoff_result_json, HandoffPacket, HandoffResult, HandoffStreamEvent, PeerHub,
};
use crate::model::LlamaModel;
use crate::orchestrator::{
    format_orchestration_json, format_planned_board_orchestration_json, new_group_id, orchestrate,
    run_plan_on_board, BoardOrchestrateConfig, OrchestrateConfig,
};
use crate::planner::{plan_with_local_llm, resolve_plan, PlanMode};
use crate::quant::simd_backend_name;
use crate::sampler::SampleConfig;
use crate::tokenizer::Tokenizer;

const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_BODY_BYTES: usize = 1024 * 1024;

#[derive(Debug, Clone)]
pub struct ServeConfig {
    pub host: String,
    pub port: u16,
    pub threads: usize,
    pub default_raw: bool,
    pub allow_remote: bool,
    pub seed: u64,
    pub peers: PeerHub,
    pub vault_dir: Option<PathBuf>,
    pub distill_path: Option<PathBuf>,
    pub board_path: Option<PathBuf>,
    pub auto_shutdown: bool,
}

pub fn is_loopback_host(host: &str) -> bool {
    matches!(host, "127.0.0.1" | "localhost" | "::1" | "[::1]")
}

mod board;
mod json;

use board::{handle_board_request, obj_str, write_json_ok};
pub use json::{json_escape, parse_json, JsonVal};

struct HttpRequest {
    method: String,
    path: String,
    query: String,
    origin: Option<String>,
    body: Vec<u8>,
}

fn read_http_request(stream: &mut TcpStream) -> Result<HttpRequest, (u16, String)> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(15)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(180)));

    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0_u8; 4096];
    let header_end;
    loop {
        if buf.len() > MAX_HEADER_BYTES {
            return Err((431, "request headers too large".to_string()));
        }
        let n = stream
            .read(&mut tmp)
            .map_err(|e| (400, format!("read error: {e}")))?;
        if n == 0 {
            return Err((400, "empty request".to_string()));
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            header_end = pos + 4;
            break;
        }
    }

    let head_str = std::str::from_utf8(&buf[..header_end])
        .map_err(|_| (400, "invalid UTF-8 in HTTP headers".to_string()))?;
    let mut lines = head_str.split("\r\n");
    let req_line = lines
        .next()
        .ok_or_else(|| (400, "missing request line".to_string()))?;
    let mut parts = req_line.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| (400, "missing HTTP method".to_string()))?
        .to_string();
    let raw_path = parts
        .next()
        .ok_or_else(|| (400, "missing HTTP path".to_string()))?;
    let (path_part, query_part) = raw_path.split_once('?').unwrap_or((raw_path, ""));
    let path = path_part.to_string();
    let query = query_part.to_string();

    let mut content_length = 0_usize;
    let mut origin = None;
    for line in lines {
        if line.is_empty() {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let val = v.trim();
            if kl == "content-length" {
                content_length = val
                    .parse::<usize>()
                    .map_err(|_| (400, "invalid Content-Length".to_string()))?;
            } else if kl == "origin" {
                origin = Some(val.to_string());
            }
        }
    }

    if content_length > MAX_BODY_BYTES {
        return Err((413, "request body exceeds 1 MiB limit".to_string()));
    }

    let mut body = buf[header_end..].to_vec();
    while body.len() < content_length {
        let remaining = content_length - body.len();
        let to_read = remaining.min(tmp.len());
        let n = stream
            .read(&mut tmp[..to_read])
            .map_err(|e| (400, format!("body read error: {e}")))?;
        if n == 0 {
            return Err((400, "truncated request body".to_string()));
        }
        body.extend_from_slice(&tmp[..n]);
    }
    body.truncate(content_length);

    Ok(HttpRequest {
        method,
        path,
        query,
        origin,
        body,
    })
}

fn cors_header(origin: Option<&str>) -> String {
    if let Some(o) = origin {
        if o.starts_with("http://127.0.0.1") || o.starts_with("http://localhost") {
            return format!(
                "Access-Control-Allow-Origin: {o}\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            );
        }
    }
    String::new()
}

fn write_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    content_type: &str,
    cors: &str,
    body: &[u8],
) {
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n{cors}Connection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

fn write_json_error(stream: &mut TcpStream, status: u16, reason: &str, cors: &str, msg: &str) {
    let body = format!("{{\"error\":{{\"message\":\"{}\"}}}}", json_escape(msg));
    write_response(
        stream,
        status,
        reason,
        "application/json; charset=utf-8",
        cors,
        body.as_bytes(),
    );
}

fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn handle_chat_completions(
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

    let mut messages = Vec::new();
    if let Some(arr) = obj.get("messages").and_then(JsonVal::as_arr) {
        for item in arr {
            let Some(mo) = item.as_obj() else {
                write_json_error(
                    stream,
                    400,
                    "Bad Request",
                    cors,
                    "each message must be an object",
                );
                return;
            };
            let role = mo
                .get("role")
                .and_then(JsonVal::as_str)
                .unwrap_or("user")
                .to_string();
            let content = mo
                .get("content")
                .and_then(JsonVal::as_str)
                .unwrap_or("")
                .to_string();
            messages.push(ChatMessage { role, content });
        }
    }
    if messages.is_empty() {
        write_json_error(
            stream,
            400,
            "Bad Request",
            cors,
            "'messages' must be a non-empty array",
        );
        return;
    }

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
    let top_p = obj
        .get("top_p")
        .and_then(JsonVal::as_f64)
        .map(|v| v.clamp(0.0, 1.0) as f32)
        .unwrap_or(0.95);
    let top_k = obj
        .get("top_k")
        .and_then(JsonVal::as_f64)
        .map(|v| v.max(0.0) as usize)
        .unwrap_or(40);
    let do_stream = obj
        .get("stream")
        .and_then(JsonVal::as_bool)
        .unwrap_or(false);
    let raw_mode = obj
        .get("raw")
        .and_then(JsonVal::as_bool)
        .unwrap_or(cfg.default_raw);
    let seed_val = obj.get("seed").and_then(JsonVal::as_f64);

    let gcfg = GenerateConfig {
        max_tokens,
        sample: SampleConfig {
            temperature,
            top_k,
            top_p,
        },
        threads: cfg.threads,
        raw_mode,
        ignore_eos: false,
    };

    let created = unix_secs();
    let model_esc = json_escape(&model.cfg.name);

    if do_stream {
        let head = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\n{cors}Connection: close\r\n\r\n"
        );
        if stream.write_all(head.as_bytes()).is_err() || stream.flush().is_err() {
            return;
        }
        let (cmpl_id, res) = {
            let mut sess = session.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(sv) = seed_val {
                sess.rng = crate::sampler::Rng::new(sv.max(0.0) as u64);
            }
            let prompt_ids = encode_messages_fit(tok, &messages, raw_mode, sess.state.max_ctx);
            let id = format!("chatcmpl-{created}-{}", prompt_ids.len());
            let r = generate_reply(model, tok, &mut sess, &prompt_ids, &gcfg, |chunk| {
                let payload = format!(
                    "data: {{\"id\":\"{id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model_esc}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
                    json_escape(chunk)
                );
                stream
                    .write_all(payload.as_bytes())
                    .and_then(|_| stream.flush())
                    .map_err(|e| e.to_string())
            });
            rt.record_kv_cache_bytes(sess.state.kv_cache_bytes());
            (id, r)
        };
        if let Ok(r) = res {
            let tok_s = if r.decode_ms > 0.0 {
                (r.generated_tokens as f64) / (r.decode_ms / 1000.0)
            } else {
                0.0
            };
            let done_chunk = format!(
                "data: {{\"id\":\"{cmpl_id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model_esc}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{}\"}}],\"minibrain_stats\":{{\"prompt_tokens\":{},\"cached_prefix_tokens\":{},\"generated_tokens\":{},\"prefill_ms\":{:.2},\"decode_ms\":{:.2},\"tok_per_sec\":{:.2},\"simd\":\"{}\"}}}}\n\ndata: [DONE]\n\n",
                r.finish_reason,
                r.prompt_tokens,
                r.cached_prefix_tokens,
                r.generated_tokens,
                r.prefill_ms,
                r.decode_ms,
                tok_s,
                simd_backend_name(),
            );
            let _ = stream.write_all(done_chunk.as_bytes());
            let _ = stream.flush();
        }
    } else {
        let (cmpl_id, res) = {
            let mut sess = session.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(sv) = seed_val {
                sess.rng = crate::sampler::Rng::new(sv.max(0.0) as u64);
            }
            let prompt_ids = encode_messages_fit(tok, &messages, raw_mode, sess.state.max_ctx);
            let id = format!("chatcmpl-{created}-{}", prompt_ids.len());
            let r = generate_reply(model, tok, &mut sess, &prompt_ids, &gcfg, |_| Ok(()));
            rt.record_kv_cache_bytes(sess.state.kv_cache_bytes());
            (id, r)
        };
        match res {
            Ok(r) => {
                let tok_s = if r.decode_ms > 0.0 {
                    (r.generated_tokens as f64) / (r.decode_ms / 1000.0)
                } else {
                    0.0
                };
                let resp = format!(
                    "{{\"id\":\"{cmpl_id}\",\"object\":\"chat.completion\",\"created\":{created},\"model\":\"{model_esc}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"finish_reason\":\"{}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}},\"minibrain_stats\":{{\"cached_prefix_tokens\":{},\"prefill_ms\":{:.2},\"decode_ms\":{:.2},\"tok_per_sec\":{:.2},\"simd\":\"{}\"}}}}",
                    json_escape(&r.text),
                    r.finish_reason,
                    r.prompt_tokens,
                    r.generated_tokens,
                    r.prompt_tokens + r.generated_tokens,
                    r.cached_prefix_tokens,
                    r.prefill_ms,
                    r.decode_ms,
                    tok_s,
                    simd_backend_name(),
                );
                write_response(
                    stream,
                    200,
                    "OK",
                    "application/json; charset=utf-8",
                    cors,
                    resp.as_bytes(),
                );
            }
            Err(e) => write_json_error(stream, 500, "Internal Server Error", cors, &e),
        }
    }
}

fn handle_completions(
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
    let Some(prompt) = obj.get("prompt").and_then(JsonVal::as_str) else {
        write_json_error(
            stream,
            400,
            "Bad Request",
            cors,
            "'prompt' must be a string",
        );
        return;
    };

    let max_tokens = obj
        .get("max_tokens")
        .and_then(JsonVal::as_f64)
        .map(|v| (v.max(1.0) as usize).min(model.cfg.context_length))
        .unwrap_or(64.min(model.cfg.context_length));
    let temperature = obj
        .get("temperature")
        .and_then(JsonVal::as_f64)
        .map(|v| v.max(0.0) as f32)
        .unwrap_or(0.7);
    let top_p = obj
        .get("top_p")
        .and_then(JsonVal::as_f64)
        .map(|v| v.clamp(0.0, 1.0) as f32)
        .unwrap_or(0.95);
    let top_k = obj
        .get("top_k")
        .and_then(JsonVal::as_f64)
        .map(|v| v.max(0.0) as usize)
        .unwrap_or(40);
    let seed_val = obj.get("seed").and_then(JsonVal::as_f64);

    let msgs = vec![ChatMessage {
        role: "user".to_string(),
        content: prompt.to_string(),
    }];
    let gcfg = GenerateConfig {
        max_tokens,
        sample: SampleConfig {
            temperature,
            top_k,
            top_p,
        },
        threads: cfg.threads,
        raw_mode: true,
        ignore_eos: false,
    };

    let created = unix_secs();
    let model_esc = json_escape(&model.cfg.name);

    let (cmpl_id, gen_res) = {
        let mut sess = session.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(sv) = seed_val {
            sess.rng = crate::sampler::Rng::new(sv.max(0.0) as u64);
        }
        let prompt_ids = encode_messages_fit(tok, &msgs, true, sess.state.max_ctx);
        let id = format!("cmpl-{created}-{}", prompt_ids.len());
        let r = generate_reply(model, tok, &mut sess, &prompt_ids, &gcfg, |_| Ok(()));
        rt.record_kv_cache_bytes(sess.state.kv_cache_bytes());
        (id, r)
    };

    match gen_res {
        Ok(r) => {
            let resp = format!(
                "{{\"id\":\"{cmpl_id}\",\"object\":\"text_completion\",\"created\":{created},\"model\":\"{model_esc}\",\"choices\":[{{\"index\":0,\"text\":\"{}\",\"finish_reason\":\"{}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
                json_escape(&r.text),
                r.finish_reason,
                r.prompt_tokens,
                r.generated_tokens,
                r.prompt_tokens + r.generated_tokens,
            );
            write_response(
                stream,
                200,
                "OK",
                "application/json; charset=utf-8",
                cors,
                resp.as_bytes(),
            );
        }
        Err(e) => write_json_error(stream, 500, "Internal Server Error", cors, &e),
    }
}

struct RuntimeMeta {
    cache: ResponseCache,
    ledger: SavingsLedger,
    distill_count: usize,
    shutdown_deadline: Option<Instant>,
}

struct SharedRuntime {
    cfg: RwLock<ServeConfig>,
    meta: Mutex<RuntimeMeta>,
    distill_io: Mutex<()>,
    kv_cache_bytes: AtomicUsize,
    distill_growing: Arc<AtomicBool>,
    distill_status: Arc<Mutex<String>>,
    active_requests: AtomicUsize,
}

impl SharedRuntime {
    fn cfg_snapshot(&self) -> ServeConfig {
        self.cfg.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    fn refresh_distill_count(&self) -> usize {
        let path = self
            .cfg
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .distill_path
            .clone();
        let count = path.as_deref().map(count_distill_records).unwrap_or(0);
        let mut m = self.meta.lock().unwrap_or_else(|e| e.into_inner());
        m.distill_count = count;
        m.distill_count
    }

    fn shutdown_deadline(&self) -> Option<Instant> {
        self.meta
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .shutdown_deadline
    }

    fn set_shutdown_deadline(&self, deadline: Option<Instant>) {
        self.meta
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .shutdown_deadline = deadline;
    }

    fn clear_shutdown_deadline_if_set(&self) {
        let mut m = self.meta.lock().unwrap_or_else(|e| e.into_inner());
        if m.shutdown_deadline.is_some() {
            m.shutdown_deadline = None;
        }
    }

    fn record_kv_cache_bytes(&self, bytes: usize) {
        self.kv_cache_bytes.store(bytes, Ordering::Relaxed);
    }
}

fn parse_grow_target(body: &[u8]) -> Result<String, &'static str> {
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

fn build_force_local_messages(context_summary: &str, task: &str) -> Vec<ChatMessage> {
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

fn handle_handoff(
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
            let local_peer = cfg
                .peers
                .peers
                .iter()
                .filter(|p| p.enabled && peer_cost_tier(p) == PeerCostTier::LocalFree)
                .max_by_key(|p| p.priority)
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
            let appended = if let Some(ref dpath) = cfg.distill_path {
                let _io = rt.distill_io.lock().unwrap_or_else(|e| e.into_inner());
                matches!(
                    append_distill_record(dpath, task, &hr.reply, &hr.handled_by, &hr.capability),
                    Ok(true)
                )
            } else {
                false
            };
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

fn handle_orchestrate(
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
            Ok(or) => write_json_ok(stream, cors, &format_orchestration_json(&or)),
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

fn line_looks_secret(line: &str) -> bool {
    let lower = line.to_ascii_lowercase();
    line.contains("sk-")
        || line.contains("ghp_")
        || line.contains("gho_")
        || line.contains("AIza")
        || line.contains("AKIA")
        || line.contains("BEGIN PRIVATE KEY")
        || line.contains("BEGIN RSA PRIVATE KEY")
        || lower.contains("api_key=")
        || lower.contains("password=")
}

fn collect_md_files(dir: &Path, out: &mut Vec<PathBuf>, limit: usize) {
    if out.len() >= limit {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|x| x.path())).collect();
    paths.sort();
    for p in paths {
        if out.len() >= limit {
            break;
        }
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if name.starts_with('.') {
            continue;
        }
        if p.is_dir() {
            collect_md_files(&p, out, limit);
        } else if p.extension().and_then(|e| e.to_str()) == Some("md") {
            out.push(p);
        }
    }
}

/// Secret-safe recursive Markdown search under `root`, returning `(relative_path, snippet)` pairs.
pub fn search_vault_markdown(root: &Path, query: &str, max_hits: usize) -> Vec<(String, String)> {
    let tokens: Vec<String> = query
        .split_whitespace()
        .map(|t| t.trim().to_ascii_lowercase())
        .filter(|t| !t.is_empty())
        .collect();
    if tokens.is_empty() || !root.is_dir() {
        return Vec::new();
    }
    let mut files = Vec::new();
    collect_md_files(root, &mut files, 200);

    let mut scored: Vec<(usize, String, String)> = Vec::new();
    for path in files {
        let Ok(meta) = fs::metadata(&path) else {
            continue;
        };
        if meta.len() > 256 * 1024 {
            continue;
        }
        let Ok(content) = fs::read_to_string(&path) else {
            continue;
        };
        let rel = path
            .strip_prefix(root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        let rel_lower = rel.to_ascii_lowercase();
        let mut best_score = 0_usize;
        let mut matched_lines: Vec<String> = Vec::new();

        for tok in &tokens {
            if rel_lower.contains(tok) {
                best_score += 3;
            }
        }
        for line in content.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || line_looks_secret(trimmed) {
                continue;
            }
            let lower = trimmed.to_ascii_lowercase();
            let hits = tokens.iter().filter(|t| lower.contains(t.as_str())).count();
            if hits > 0 {
                best_score += hits;
                if matched_lines.len() < 4 {
                    matched_lines.push(trimmed.chars().take(180).collect());
                }
            }
        }
        if best_score > 0 {
            let snippet = if matched_lines.is_empty() {
                content
                    .lines()
                    .map(str::trim)
                    .filter(|l| !l.is_empty() && !line_looks_secret(l))
                    .take(3)
                    .collect::<Vec<_>>()
                    .join(" / ")
            } else {
                matched_lines.join(" | ")
            };
            scored.push((best_score, rel, snippet));
        }
    }
    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    scored
        .into_iter()
        .take(max_hits.clamp(1, 8))
        .map(|(_, rel, snip)| (rel, snip))
        .collect()
}

fn handle_peers_toggle(stream: &mut TcpStream, cors: &str, body: &[u8], rt: &SharedRuntime) {
    let Ok(body_str) = std::str::from_utf8(body) else {
        write_json_error(stream, 400, "Bad Request", cors, "body must be valid UTF-8");
        return;
    };
    let Ok(root) = parse_json(body_str) else {
        write_json_error(stream, 400, "Bad Request", cors, "invalid JSON");
        return;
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
    let Some(name) = obj.get("name").and_then(JsonVal::as_str) else {
        write_json_error(stream, 400, "Bad Request", cors, "'name' must be a string");
        return;
    };
    let Some(enabled) = obj.get("enabled").and_then(JsonVal::as_bool) else {
        write_json_error(
            stream,
            400,
            "Bad Request",
            cors,
            "'enabled' must be a boolean",
        );
        return;
    };
    let out = {
        let mut cfg = rt.cfg.write().unwrap_or_else(|e| e.into_inner());
        let mut found = false;
        for p in &mut cfg.peers.peers {
            if p.name.eq_ignore_ascii_case(name.trim()) {
                p.enabled = enabled;
                found = true;
                break;
            }
        }
        if !found {
            None
        } else {
            Some(cfg.peers.to_summary_json())
        }
    };
    let Some(out) = out else {
        write_json_error(stream, 404, "Not Found", cors, "peer not found");
        return;
    };
    write_response(
        stream,
        200,
        "OK",
        "application/json; charset=utf-8",
        cors,
        out.as_bytes(),
    );
}

fn handle_vault_search(stream: &mut TcpStream, cors: &str, body: &[u8], cfg: &ServeConfig) {
    let Ok(body_str) = std::str::from_utf8(body) else {
        write_json_error(stream, 400, "Bad Request", cors, "body must be valid UTF-8");
        return;
    };
    let Ok(root) = parse_json(body_str) else {
        write_json_error(stream, 400, "Bad Request", cors, "invalid JSON");
        return;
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
    let query = obj
        .get("query")
        .and_then(JsonVal::as_str)
        .unwrap_or("")
        .trim();
    let max_hits = obj
        .get("max_hits")
        .and_then(JsonVal::as_f64)
        .map(|v| (v.max(1.0) as usize).min(8))
        .unwrap_or(3);
    let Some(ref vdir) = cfg.vault_dir else {
        let out = r#"{"vault_enabled":false,"hits":[]}"#;
        write_response(
            stream,
            200,
            "OK",
            "application/json; charset=utf-8",
            cors,
            out.as_bytes(),
        );
        return;
    };
    let hits = search_vault_markdown(vdir, query, max_hits);
    let items: Vec<String> = hits
        .iter()
        .map(|(p, s)| {
            format!(
                "{{\"path\":\"{}\",\"snippet\":\"{}\"}}",
                json_escape(p),
                json_escape(s)
            )
        })
        .collect();
    let out = format!("{{\"vault_enabled\":true,\"hits\":[{}]}}", items.join(","));
    write_response(
        stream,
        200,
        "OK",
        "application/json; charset=utf-8",
        cors,
        out.as_bytes(),
    );
}

fn parse_shutdown_grace_ms(query: &str, body: &[u8]) -> u64 {
    if !query.is_empty() {
        for pair in query.split('&') {
            if let Some(val) = pair.strip_prefix("grace=") {
                if let Ok(ms) = val.parse::<u64>() {
                    return ms.min(15_000);
                }
            }
        }
    }
    if let Ok(s) = std::str::from_utf8(body) {
        if let Ok(v) = parse_json(s) {
            if let Some(ms) = v
                .as_obj()
                .and_then(|o| o.get("grace_ms"))
                .and_then(JsonVal::as_f64)
            {
                return (ms.max(0.0) as u64).min(15_000);
            }
        }
    }
    0
}

fn handle_client(
    mut stream: TcpStream,
    model: &LlamaModel,
    tok: &Tokenizer,
    session: &Mutex<InferenceSession>,
    rt: &SharedRuntime,
) {
    let req = match read_http_request(&mut stream) {
        Ok(r) => r,
        Err((code, msg)) => {
            if msg == "empty request" {
                return;
            }
            let reason = if code == 413 {
                "Payload Too Large"
            } else {
                "Bad Request"
            };
            write_json_error(&mut stream, code, reason, "", &msg);
            return;
        }
    };
    let cors = cors_header(req.origin.as_deref());

    if req.method == "OPTIONS" {
        write_response(&mut stream, 204, "No Content", "text/plain", &cors, b"");
        return;
    }

    let is_shutdown_req = req.method == "POST" && req.path == "/v1/shutdown";
    if !is_shutdown_req {
        // Any normal request (e.g., browser reload GET / or /health) cancels a pending tab-close grace timer.
        rt.clear_shutdown_deadline_if_set();
    }

    if is_shutdown_req {
        let auto_shutdown = rt
            .cfg
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .auto_shutdown;
        if !auto_shutdown {
            write_json_error(
                &mut stream,
                403,
                "Forbidden",
                &cors,
                "auto-shutdown is disabled; start server with --auto-shutdown",
            );
            return;
        }
        let grace_ms = parse_shutdown_grace_ms(&req.query, &req.body);
        rt.set_shutdown_deadline(Some(Instant::now() + Duration::from_millis(grace_ms)));
        let body = format!("{{\"status\":\"shutting_down\",\"grace_ms\":{grace_ms}}}");
        write_response(
            &mut stream,
            200,
            "OK",
            "application/json; charset=utf-8",
            &cors,
            body.as_bytes(),
        );
        return;
    }

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/") => {
            write_response(
                &mut stream,
                200,
                "OK",
                "text/html; charset=utf-8",
                &cors,
                CHAT_UI_HTML.as_bytes(),
            );
        }
        ("GET", "/health") => {
            let distill_count = rt.refresh_distill_count();
            let cfg = rt.cfg_snapshot();
            let kv_bytes = rt.kv_cache_bytes.load(Ordering::Relaxed);
            let body = format!(
                "{{\"status\":\"ok\",\"model\":\"{}\",\"simd\":\"{}\",\"ctx\":{},\"vocab\":{},\"kv_cache_kb\":{:.1},\"default_raw\":{},\"peers_count\":{},\"vault_enabled\":{},\"distill_enabled\":{},\"distill_count\":{},\"board_enabled\":{},\"auto_shutdown\":{}}}",
                json_escape(&model.cfg.name),
                simd_backend_name(),
                model.cfg.context_length,
                model.cfg.vocab_size,
                (kv_bytes as f64) / 1024.0,
                cfg.default_raw,
                cfg.peers.peers.iter().filter(|p| p.enabled).count(),
                cfg.vault_dir.is_some(),
                cfg.distill_path.is_some(),
                distill_count,
                cfg.board_path.is_some(),
                cfg.auto_shutdown,
            );
            write_response(
                &mut stream,
                200,
                "OK",
                "application/json; charset=utf-8",
                &cors,
                body.as_bytes(),
            );
        }
        ("GET", "/v1/savings") => {
            let body = {
                let m = rt.meta.lock().unwrap_or_else(|e| e.into_inner());
                m.ledger.to_json(m.cache.len())
            };
            write_response(
                &mut stream,
                200,
                "OK",
                "application/json; charset=utf-8",
                &cors,
                body.as_bytes(),
            );
        }
        ("GET", "/v1/distill") => {
            let count = rt.refresh_distill_count();
            let distill_path = rt
                .cfg
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .distill_path
                .clone();
            let enabled = distill_path.is_some();
            let path_str = distill_path
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_default();
            let growing = rt.distill_growing.load(Ordering::Relaxed);
            let status = rt
                .distill_status
                .lock()
                .map(|g| g.clone())
                .unwrap_or_default();
            let body = format!(
                "{{\"enabled\":{},\"count\":{},\"growing\":{},\"status\":\"{}\",\"path\":\"{}\"}}",
                enabled,
                count,
                growing,
                json_escape(&status),
                json_escape(&path_str),
            );
            write_response(
                &mut stream,
                200,
                "OK",
                "application/json; charset=utf-8",
                &cors,
                body.as_bytes(),
            );
        }
        ("POST", "/v1/distill/grow") => {
            let Some(dpath) = rt
                .cfg
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .distill_path
                .clone()
            else {
                write_json_error(
                    &mut stream,
                    400,
                    "Bad Request",
                    &cors,
                    "distill is disabled (--distill not set)",
                );
                return;
            };
            let count = rt.refresh_distill_count();
            if count == 0 {
                write_json_error(
                    &mut stream,
                    400,
                    "Bad Request",
                    &cors,
                    "아직 수집된 학습 데이터가 없습니다. 먼저 에이전트와 1회 이상 대화해 주세요.",
                );
                return;
            }
            let target = match parse_grow_target(&req.body) {
                Ok(t) => t,
                Err(msg) => {
                    write_json_error(&mut stream, 400, "Bad Request", &cors, msg);
                    return;
                }
            };
            let script = std::env::var_os("MINIBRAIN_REPO_DIR")
                .map(|r| PathBuf::from(r).join("scripts").join("grow_my_models.sh"))
                .filter(|p| p.is_file())
                .or_else(|| {
                    dpath
                        .parent()
                        .and_then(Path::parent)
                        .and_then(Path::parent)
                        .map(|r| r.join("scripts").join("grow_my_models.sh"))
                        .filter(|p| p.is_file())
                })
                .unwrap_or_else(|| PathBuf::from("scripts/grow_my_models.sh"));
            if !script.is_file() {
                write_json_error(
                    &mut stream,
                    500,
                    "Internal Server Error",
                    &cors,
                    &format!("학습 스크립트를 찾을 수 없습니다: {}", script.display()),
                );
                return;
            }
            if rt
                .distill_growing
                .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
                .is_err()
            {
                let out =
                    r#"{"started":false,"growing":true,"status":"이미 학습이 진행 중입니다."}"#;
                write_response(
                    &mut stream,
                    200,
                    "OK",
                    "application/json; charset=utf-8",
                    &cors,
                    out.as_bytes(),
                );
                return;
            }
            let vault_clone = rt
                .cfg
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .vault_dir
                .clone();
            let flag = Arc::clone(&rt.distill_growing);
            let st = Arc::clone(&rt.distill_status);
            if let Ok(mut g) = st.lock() {
                *g = format!("🌱 학습 중 ({target}, {count}건)...");
            }
            let target_bg = target.clone();
            std::thread::spawn(move || {
                let mut cmd = Command::new("bash");
                cmd.arg(&script)
                    .arg("--target")
                    .arg(&target_bg)
                    .arg("--distill")
                    .arg(&dpath)
                    .arg("--mid-steps")
                    .arg("20")
                    .arg("--mlx-iters")
                    .arg("60");
                if let Some(v) = vault_clone {
                    cmd.arg("--vault").arg(v);
                }
                let msg = match cmd.output() {
                    Ok(out) if out.status.success() => {
                        let restart_hint = match target_bg.as_str() {
                            "mlx" => "@my-mlx 재시작 후 반영",
                            "both" => "서버·@my-mlx 재시작 후 반영",
                            _ => "서버 재시작 후 반영",
                        };
                        format!("✅ 성장 완료 ({target_bg}) · {restart_hint}")
                    }
                    Ok(out) => {
                        let err = String::from_utf8_lossy(&out.stderr);
                        let stdout = String::from_utf8_lossy(&out.stdout);
                        let brief: String = err
                            .lines()
                            .rev()
                            .find(|l| !l.trim().is_empty())
                            .or_else(|| stdout.lines().rev().find(|l| !l.trim().is_empty()))
                            .unwrap_or("실패")
                            .chars()
                            .take(120)
                            .collect();
                        format!("⚠️ 학습 실패 ({target_bg}): {brief}")
                    }
                    Err(e) => format!("⚠️ 실행 오류 ({target_bg}): {e}"),
                };
                if let Ok(mut g) = st.lock() {
                    *g = msg;
                }
                flag.store(false, Ordering::SeqCst);
            });
            let out = format!(
                "{{\"started\":true,\"growing\":true,\"target\":\"{}\",\"status\":\"🌱 백그라운드 학습 시작 ({})\"}}",
                json_escape(&target),
                json_escape(&target),
            );
            write_response(
                &mut stream,
                200,
                "OK",
                "application/json; charset=utf-8",
                &cors,
                out.as_bytes(),
            );
        }
        ("GET", "/.well-known/agent.json") => {
            let cfg = rt.cfg_snapshot();
            let base = format!("http://{}:{}", cfg.host, cfg.port);
            let base_esc = json_escape(&base);
            let model_esc = json_escape(&model.cfg.name);
            let vault_on = cfg.vault_dir.is_some();
            let board_on = cfg.board_path.is_some();
            let body = format!(
                "{{\"name\":\"MiniBrain ({model_esc})\",\"description\":\"Local zero-dependency Rust GGUF LLM agent (OpenAI-compatible HTTP/SSE + MCP stdio + Multi-Agent Handoff & Parallel Orchestrator).\",\"url\":\"{base_esc}\",\"version\":\"0.1.0\",\"capabilities\":{{\"streaming\":true,\"openai_compatible\":true,\"mcp_stdio\":true,\"peer_handoff\":true,\"multi_agent_orchestrator\":true,\"task_board\":{board_on},\"vault_search\":{vault_on},\"cost_cascade\":true}},\"endpoints\":{{\"chat_completions\":\"{base_esc}/v1/chat/completions\",\"completions\":\"{base_esc}/v1/completions\",\"models\":\"{base_esc}/v1/models\",\"peers\":\"{base_esc}/v1/peers\",\"peers_toggle\":\"{base_esc}/v1/peers/toggle\",\"handoff\":\"{base_esc}/v1/handoff\",\"orchestrate\":\"{base_esc}/v1/orchestrate\",\"board\":\"{base_esc}/v1/board\",\"board_scorecard\":\"{base_esc}/v1/board/scorecard\",\"vault_search\":\"{base_esc}/v1/vault/search\",\"savings\":\"{base_esc}/v1/savings\",\"distill\":\"{base_esc}/v1/distill\",\"distill_grow\":\"{base_esc}/v1/distill/grow\",\"health\":\"{base_esc}/health\"}},\"skills\":[{{\"id\":\"chat\",\"name\":\"Local Chat\",\"description\":\"Multi-turn Korean/English chat with incremental KV-cache reuse\"}},{{\"id\":\"complete\",\"name\":\"Text Completion\",\"description\":\"Raw text continuation\"}},{{\"id\":\"handoff\",\"name\":\"Multi-Agent Handoff\",\"description\":\"Delegate subtasks to user-configured local peers with seamless failover\"}},{{\"id\":\"orchestrate\",\"name\":\"Parallel Multi-Agent Orchestrator\",\"description\":\"Decompose complex tasks, fan out in parallel to specialist peers, and synthesize\"}},{{\"id\":\"tokenize\",\"name\":\"Tokenizer\",\"description\":\"Exact GGUF BPE tokenization\"}}]}}"
            );
            write_response(
                &mut stream,
                200,
                "OK",
                "application/json; charset=utf-8",
                &cors,
                body.as_bytes(),
            );
        }
        ("GET", "/v1/peers") => {
            let body = rt
                .cfg
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .peers
                .to_summary_json();
            write_response(
                &mut stream,
                200,
                "OK",
                "application/json; charset=utf-8",
                &cors,
                body.as_bytes(),
            );
        }
        ("POST", "/v1/peers/toggle") => {
            handle_peers_toggle(&mut stream, &cors, &req.body, rt);
        }
        ("POST", "/v1/vault/search") => {
            let cfg = rt.cfg_snapshot();
            handle_vault_search(&mut stream, &cors, &req.body, &cfg);
        }
        ("GET", "/v1/models") => {
            let body = format!(
                "{{\"object\":\"list\",\"data\":[{{\"id\":\"{}\",\"object\":\"model\",\"owned_by\":\"minibrain\"}}]}}",
                json_escape(&model.cfg.name),
            );
            write_response(
                &mut stream,
                200,
                "OK",
                "application/json; charset=utf-8",
                &cors,
                body.as_bytes(),
            );
        }
        ("GET", path) if path.starts_with("/v1/models/") => {
            let req_id = &path["/v1/models/".len()..];
            if req_id == model.cfg.name || req_id == "minibrain" || req_id == "default" {
                let body = format!(
                    "{{\"id\":\"{}\",\"object\":\"model\",\"owned_by\":\"minibrain\"}}",
                    json_escape(&model.cfg.name),
                );
                write_response(
                    &mut stream,
                    200,
                    "OK",
                    "application/json; charset=utf-8",
                    &cors,
                    body.as_bytes(),
                );
            } else {
                write_json_error(&mut stream, 404, "Not Found", &cors, "model not found");
            }
        }
        ("POST", "/v1/chat/completions") => {
            handle_chat_completions(&mut stream, &cors, &req.body, model, tok, session, rt);
            let in_tok = (req.body.len() as u64).div_ceil(3);
            rt.meta
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .ledger
                .record("local-free", in_tok, in_tok, 64);
        }
        ("POST", "/v1/completions") => {
            handle_completions(&mut stream, &cors, &req.body, model, tok, session, rt);
        }
        ("POST", "/v1/handoff") => {
            handle_handoff(&mut stream, &cors, &req.body, model, tok, session, rt);
        }
        ("POST", "/v1/orchestrate") => {
            handle_orchestrate(&mut stream, &cors, &req.body, model, tok, session, rt);
        }
        (method, path) if path == "/v1/board" || path.starts_with("/v1/board/") => {
            let cfg = rt.cfg_snapshot();
            handle_board_request(
                &mut stream,
                &cors,
                method,
                path,
                &req.query,
                &req.body,
                &cfg,
            );
        }
        _ => {
            write_json_error(&mut stream, 404, "Not Found", &cors, "endpoint not found");
        }
    }
}

const MAX_CONCURRENT_REQUESTS: usize = 32;

struct ActiveGuard<'a>(&'a AtomicUsize);

impl Drop for ActiveGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

pub fn serve_with_listener(
    listener: TcpListener,
    model: &LlamaModel,
    tok: &Tokenizer,
    cfg: &ServeConfig,
    stop: &AtomicBool,
) -> Result<(), String> {
    let session = InferenceSession::new(model, cfg.seed);
    let initial_kv = session.state.kv_cache_bytes();
    let session = Mutex::new(session);
    let initial_distill = cfg
        .distill_path
        .as_deref()
        .map(count_distill_records)
        .unwrap_or(0);
    let rt = SharedRuntime {
        cfg: RwLock::new(cfg.clone()),
        meta: Mutex::new(RuntimeMeta {
            cache: ResponseCache::default(),
            ledger: SavingsLedger::default(),
            distill_count: initial_distill,
            shutdown_deadline: None,
        }),
        distill_io: Mutex::new(()),
        kv_cache_bytes: AtomicUsize::new(initial_kv),
        distill_growing: Arc::new(AtomicBool::new(false)),
        distill_status: Arc::new(Mutex::new(String::new())),
        active_requests: AtomicUsize::new(0),
    };
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("failed setting nonblocking listener: {e}"))?;

    std::thread::scope(|scope| {
        while !stop.load(Ordering::Relaxed) {
            if let Some(deadline) = rt.shutdown_deadline() {
                if Instant::now() >= deadline {
                    break;
                }
            }
            match listener.accept() {
                Ok((mut stream, _addr)) => {
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                    let prev = rt.active_requests.fetch_add(1, Ordering::AcqRel);
                    if prev >= MAX_CONCURRENT_REQUESTS {
                        rt.active_requests.fetch_sub(1, Ordering::AcqRel);
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
                        write_json_error(
                            &mut stream,
                            503,
                            "Service Unavailable",
                            "",
                            "too many concurrent requests",
                        );
                        let _ = stream.shutdown(std::net::Shutdown::Write);
                        // Drain already-buffered request bytes without blocking so BSD/macOS
                        // peers receive a clean FIN after the 503 instead of TCP RST.
                        let _ = stream.set_nonblocking(true);
                        let mut discard = [0u8; 4096];
                        let _ = stream.read(&mut discard);
                        continue;
                    }
                    let _ = stream.set_nonblocking(false);
                    let rt_ref = &rt;
                    let sess_ref = &session;
                    let spawned = std::thread::Builder::new().spawn_scoped(scope, move || {
                        let _guard = ActiveGuard(&rt_ref.active_requests);
                        handle_client(stream, model, tok, sess_ref, rt_ref);
                    });
                    if spawned.is_err() {
                        rt.active_requests.fetch_sub(1, Ordering::AcqRel);
                    }
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(15));
                }
                Err(e) => return Err(format!("accept failed: {e}")),
            }
        }
        Ok(())
    })
}

pub fn serve(model: &LlamaModel, tok: &Tokenizer, cfg: &ServeConfig) -> Result<(), String> {
    if !cfg.allow_remote && !is_loopback_host(&cfg.host) {
        return Err(format!(
            "refusing to bind non-loopback host {:?} without --allow-remote",
            cfg.host
        ));
    }
    let bind_addr = format!("{}:{}", cfg.host, cfg.port);
    let listener =
        TcpListener::bind(&bind_addr).map_err(|e| format!("failed to bind {bind_addr}: {e}"))?;
    let local = listener
        .local_addr()
        .map_err(|e| format!("failed reading local_addr: {e}"))?;
    println!(
        "MINIBRAIN_SERVER=http://{}:{} MODEL={} SIMD={} CTX={} THREADS={}",
        local.ip(),
        local.port(),
        model.cfg.name,
        simd_backend_name(),
        model.cfg.context_length,
        cfg.threads,
    );
    let stop = AtomicBool::new(false);
    serve_with_listener(listener, model, tok, cfg, &stop)
}

const CHAT_UI_HTML: &str = include_str!("ui.html");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_parser_handles_korean_escapes_and_surrogates() {
        let raw = r#"{"messages":[{"role":"user","content":"안녕\n\"세계\" \uD83D\uDE80"}],"temperature":0.5,"stream":true,"max_tokens":64}"#;
        let v = parse_json(raw).unwrap();
        let obj = v.as_obj().unwrap();
        assert_eq!(obj.get("stream").and_then(JsonVal::as_bool), Some(true));
        assert_eq!(obj.get("max_tokens").and_then(JsonVal::as_f64), Some(64.0));
        let msgs = obj.get("messages").and_then(JsonVal::as_arr).unwrap();
        let content = msgs[0]
            .as_obj()
            .unwrap()
            .get("content")
            .and_then(JsonVal::as_str)
            .unwrap();
        assert_eq!(content, "안녕\n\"세계\" 🚀");
        assert!(parse_json("{bad}").is_err());
    }

    #[test]
    fn loopback_host_validation() {
        assert!(is_loopback_host("127.0.0.1"));
        assert!(is_loopback_host("localhost"));
        assert!(is_loopback_host("::1"));
        assert!(!is_loopback_host("0.0.0.0"));
        assert!(!is_loopback_host("192.168.1.5"));
    }

    #[test]
    fn parse_grow_target_validates_and_defaults() {
        assert_eq!(parse_grow_target(b"").as_deref(), Ok("mid"));
        assert_eq!(parse_grow_target(b"{}").as_deref(), Ok("mid"));
        assert_eq!(
            parse_grow_target(br#"{"target":null}"#).as_deref(),
            Ok("mid")
        );
        assert_eq!(
            parse_grow_target(br#"{"target":"mid"}"#).as_deref(),
            Ok("mid")
        );
        assert_eq!(
            parse_grow_target(br#"{"target":"mlx"}"#).as_deref(),
            Ok("mlx")
        );
        assert_eq!(
            parse_grow_target(br#"{"target":"both"}"#).as_deref(),
            Ok("both")
        );
        assert!(parse_grow_target(br#"{"target":"unknown"}"#).is_err());
        assert!(parse_grow_target(br#"{"target":123}"#).is_err());
        assert!(parse_grow_target(b"not-json").is_err());
        assert!(parse_grow_target(b"[]").is_err());
    }

    #[test]
    fn force_local_messages_preserve_non_empty_context() {
        let plain = build_force_local_messages("  ", "안녕?");
        assert_eq!(plain.len(), 1);
        assert_eq!(plain[0].role, "user");
        assert_eq!(plain[0].content, "안녕?");

        let with_ctx = build_force_local_messages("[Learned Memory]\n- Q | A", "안녕?");
        assert_eq!(with_ctx.len(), 2);
        assert_eq!(with_ctx[0].role, "system");
        assert!(with_ctx[0].content.contains("Learned Memory"));
        assert_eq!(with_ctx[1].role, "user");
        assert_eq!(with_ctx[1].content, "안녕?");
    }
}
