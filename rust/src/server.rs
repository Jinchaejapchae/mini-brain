//! Zero-dependency local OpenAI-compatible HTTP server (`GET /`, `/health`, `/v1/models`,
//! `POST /v1/chat/completions` with non-streaming and SSE streaming) for `minibrain-rs serve`.

use std::collections::HashMap;
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::board::{
    counts_to_json, task_to_json, validate_plan, AgentSpec, CompleteOptions, FailOutcome, NewTask,
    PlanNode, TaskBoard, TaskStatus, DEFAULT_LEASE_MS, DEFAULT_MAX_ATTEMPTS,
};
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
    format_handoff_result_json, infer_capability, HandoffPacket, HandoffResult, HandoffStreamEvent,
    PeerHub,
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

pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

#[derive(Debug, Clone, PartialEq)]
pub enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(HashMap<String, JsonVal>),
}

impl JsonVal {
    pub fn as_obj(&self) -> Option<&HashMap<String, JsonVal>> {
        match self {
            Self::Obj(m) => Some(m),
            _ => None,
        }
    }

    pub fn as_arr(&self) -> Option<&[JsonVal]> {
        match self {
            Self::Arr(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Num(n) => Some(*n),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            src: s.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.src.len()
            && matches!(self.src[self.pos], b' ' | b'\t' | b'\r' | b'\n')
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn parse_val(&mut self, depth: usize) -> Result<JsonVal, String> {
        if depth > 64 {
            return Err("JSON nesting too deep".to_string());
        }
        self.skip_ws();
        let Some(b) = self.peek() else {
            return Err("unexpected end of JSON".to_string());
        };
        match b {
            b'{' => self.parse_obj(depth + 1),
            b'[' => self.parse_arr(depth + 1),
            b'"' => self.parse_str().map(JsonVal::Str),
            b't' => self.expect_lit(b"true", JsonVal::Bool(true)),
            b'f' => self.expect_lit(b"false", JsonVal::Bool(false)),
            b'n' => self.expect_lit(b"null", JsonVal::Null),
            b'-' | b'0'..=b'9' => self.parse_num(),
            other => Err(format!(
                "unexpected byte {:?} at offset {}",
                other as char, self.pos
            )),
        }
    }

    fn expect_lit(&mut self, lit: &[u8], val: JsonVal) -> Result<JsonVal, String> {
        if self.src[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(format!("invalid JSON literal at offset {}", self.pos))
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.src.len() {
            return Err("truncated \\uXXXX escape".to_string());
        }
        let s = std::str::from_utf8(&self.src[self.pos..self.pos + 4])
            .map_err(|_| "invalid UTF-8 in \\u escape".to_string())?;
        self.pos += 4;
        u16::from_str_radix(s, 16).map_err(|_| format!("invalid hex escape \\u{s}"))
    }

    fn parse_str(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err(format!("expected '\"' at offset {}", self.pos));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.src.len() {
            let b = self.src[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let Some(esc) = self.peek() else {
                    return Err("unterminated escape in JSON string".to_string());
                };
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let u1 = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&u1) {
                            if !self.src[self.pos..].starts_with(b"\\u") {
                                return Err("missing low surrogate in \\u escape".to_string());
                            }
                            self.pos += 2;
                            let u2 = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&u2) {
                                return Err("invalid low surrogate in \\u escape".to_string());
                            }
                            let cp =
                                0x10000 + (((u1 as u32 - 0xD800) << 10) | (u2 as u32 - 0xDC00));
                            let ch = char::from_u32(cp)
                                .ok_or_else(|| "invalid unicode codepoint".to_string())?;
                            out.push(ch);
                        } else {
                            let ch = char::from_u32(u1 as u32)
                                .ok_or_else(|| "invalid unicode codepoint".to_string())?;
                            out.push(ch);
                        }
                    }
                    other => return Err(format!("unknown escape \\{}", other as char)),
                }
            } else {
                let rest = std::str::from_utf8(&self.src[self.pos..])
                    .map_err(|e| format!("invalid UTF-8 in JSON string: {e}"))?;
                let ch = rest.chars().next().unwrap();
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err("unterminated JSON string".to_string())
    }

    fn parse_num(&mut self) -> Result<JsonVal, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while matches!(
            self.peek(),
            Some(b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-')
        ) {
            self.pos += 1;
        }
        let s = std::str::from_utf8(&self.src[start..self.pos])
            .map_err(|_| "invalid number UTF-8".to_string())?;
        let v = s
            .parse::<f64>()
            .map_err(|_| format!("invalid JSON number {s:?}"))?;
        Ok(JsonVal::Num(v))
    }

    fn parse_arr(&mut self, depth: usize) -> Result<JsonVal, String> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_val(depth)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonVal::Arr(items));
                }
                _ => return Err(format!("expected ',' or ']' at offset {}", self.pos)),
            }
        }
    }

    fn parse_obj(&mut self, depth: usize) -> Result<JsonVal, String> {
        self.pos += 1; // '{'
        let mut map = HashMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Obj(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_str()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("expected ':' at offset {}", self.pos));
            }
            self.pos += 1;
            let val = self.parse_val(depth)?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonVal::Obj(map));
                }
                _ => return Err(format!("expected ',' or '}}' at offset {}", self.pos)),
            }
        }
    }
}

pub fn parse_json(s: &str) -> Result<JsonVal, String> {
    let mut p = JsonParser::new(s);
    let val = p.parse_val(0)?;
    p.skip_ws();
    if p.pos != p.src.len() {
        return Err(format!("trailing bytes in JSON at offset {}", p.pos));
    }
    Ok(val)
}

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

fn write_json_ok(stream: &mut TcpStream, cors: &str, body: &str) {
    write_response(
        stream,
        200,
        "OK",
        "application/json; charset=utf-8",
        cors,
        body.as_bytes(),
    );
}

fn write_board_error(stream: &mut TcpStream, cors: &str, err: &str) {
    let (status, reason) = if err.contains("no task #") {
        (404, "Not Found")
    } else if err.contains("lease lost") {
        (409, "Conflict")
    } else if err.contains("cannot ")
        || err.contains("failed to ")
        || err.contains("lock")
        || err.contains("timed out")
    {
        (500, "Internal Server Error")
    } else {
        (400, "Bad Request")
    };
    write_json_error(stream, status, reason, cors, err);
}

fn parse_json_obj_body(body: &[u8], allow_empty: bool) -> Result<HashMap<String, JsonVal>, String> {
    let s = std::str::from_utf8(body).map_err(|_| "body must be valid UTF-8".to_string())?;
    if allow_empty && s.trim().is_empty() {
        return Ok(HashMap::new());
    }
    let root = parse_json(s).map_err(|e| format!("invalid JSON: {e}"))?;
    match root {
        JsonVal::Obj(m) => Ok(m),
        _ => Err("JSON root must be an object".to_string()),
    }
}

fn obj_str<'a>(obj: &'a HashMap<String, JsonVal>, key: &str) -> Option<&'a str> {
    obj.get(key)
        .and_then(JsonVal::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

fn obj_u64(obj: &HashMap<String, JsonVal>, key: &str) -> Option<u64> {
    obj.get(key)
        .and_then(JsonVal::as_f64)
        .filter(|v| v.is_finite() && *v >= 0.0 && v.fract() == 0.0)
        .map(|v| v as u64)
}

fn obj_cost_usd(obj: &HashMap<String, JsonVal>) -> Option<f64> {
    obj.get("cost_usd")
        .and_then(JsonVal::as_f64)
        .filter(|v| v.is_finite() && *v >= 0.0)
}

fn obj_str_list(obj: &HashMap<String, JsonVal>, key: &str) -> Vec<String> {
    match obj.get(key) {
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

fn percent_decode(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                if let Ok(b) = u8::from_str_radix(hex, 16) {
                    out.push(b);
                    i += 3;
                    continue;
                }
            }
        } else if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn query_param(query: &str, key: &str) -> Option<String> {
    for pair in query.split('&') {
        let Some((k, v)) = pair.split_once('=') else {
            continue;
        };
        if k == key {
            let decoded = percent_decode(v);
            let trimmed = decoded.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

fn parse_plan_nodes_array(
    items: &[JsonVal],
    default_review: bool,
) -> Result<Vec<PlanNode>, String> {
    if items.is_empty() {
        return Err("plan must contain at least one task".to_string());
    }
    if items.len() > 64 {
        return Err(format!("plan contains {} tasks (max 64)", items.len()));
    }
    let mut nodes = Vec::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        let Some(obj) = item.as_obj() else {
            return Err(format!("plan task {idx} must be a JSON object"));
        };
        let prompt = obj_str(obj, "prompt")
            .ok_or_else(|| format!("plan task {idx} requires non-empty string 'prompt'"))?
            .to_string();
        let title = obj_str(obj, "title")
            .map(str::to_string)
            .unwrap_or_default();
        let capability = obj_str(obj, "capability")
            .map(str::to_ascii_lowercase)
            .unwrap_or_else(|| infer_capability(&prompt).to_string());
        let preferred_agent = match obj.get("preferred_agent") {
            None | Some(JsonVal::Null) => None,
            Some(JsonVal::Str(s)) if !s.trim().is_empty() => Some(s.trim().to_string()),
            Some(JsonVal::Str(_)) => None,
            Some(_) => {
                return Err(format!(
                    "plan task {idx} 'preferred_agent' must be a string or null"
                ));
            }
        };
        let mut deps = Vec::new();
        if let Some(dv) = obj.get("deps") {
            let Some(arr) = dv.as_arr() else {
                return Err(format!("plan task {idx} 'deps' must be an array"));
            };
            for elem in arr {
                let Some(num) = elem.as_f64() else {
                    return Err(format!("plan task {idx} dependency must be an integer"));
                };
                if !num.is_finite() || num < 0.0 || num.fract() != 0.0 {
                    return Err(format!(
                        "plan task {idx} dependency must be a non-negative integer"
                    ));
                }
                let dep_idx = num as usize;
                if !deps.contains(&dep_idx) {
                    deps.push(dep_idx);
                }
            }
        }
        let needs_review = match obj.get("needs_review") {
            None | Some(JsonVal::Null) => {
                default_review && !capability.eq_ignore_ascii_case("review")
            }
            Some(JsonVal::Bool(b)) => *b,
            Some(_) => {
                return Err(format!("plan task {idx} 'needs_review' must be a boolean"));
            }
        };
        nodes.push(PlanNode {
            title,
            prompt,
            capability,
            preferred_agent,
            deps,
            needs_review,
        });
    }
    validate_plan(&nodes)?;
    Ok(nodes)
}

fn handle_board_request(
    stream: &mut TcpStream,
    cors: &str,
    method: &str,
    path: &str,
    query: &str,
    body: &[u8],
    cfg: &ServeConfig,
) {
    let Some(board_path) = cfg.board_path.as_deref() else {
        write_json_error(
            stream,
            400,
            "Bad Request",
            cors,
            "task board is disabled (--board not set)",
        );
        return;
    };
    let board = match TaskBoard::open(board_path) {
        Ok(b) => b,
        Err(e) => {
            write_board_error(stream, cors, &e);
            return;
        }
    };

    match (method, path) {
        ("GET", "/v1/board") => match board.to_json() {
            Ok(json) => write_json_ok(stream, cors, &json),
            Err(e) => write_board_error(stream, cors, &e),
        },
        ("GET", "/v1/board/scorecard") => match board.scorecard() {
            Ok(sc) => write_json_ok(stream, cors, &sc.to_json()),
            Err(e) => write_board_error(stream, cors, &e),
        },
        ("GET", "/v1/board/tasks") => {
            let status = match query_param(query, "status") {
                Some(s) => match TaskStatus::parse(&s) {
                    Ok(st) => Some(st),
                    Err(e) => {
                        write_json_error(stream, 400, "Bad Request", cors, &e);
                        return;
                    }
                },
                None => None,
            };
            let group = query_param(query, "group");
            let res = (|| -> Result<String, String> {
                let items: Vec<String> = board
                    .list()?
                    .iter()
                    .filter(|t| status.is_none_or(|s| t.status == s))
                    .filter(|t| group.as_deref().is_none_or(|g| t.group == g))
                    .map(task_to_json)
                    .collect();
                Ok(format!(
                    "{{\"counts\":{},\"tasks\":[{}]}}",
                    counts_to_json(&board.counts()?),
                    items.join(",")
                ))
            })();
            match res {
                Ok(json) => write_json_ok(stream, cors, &json),
                Err(e) => write_board_error(stream, cors, &e),
            }
        }
        ("POST", "/v1/board/tasks") => {
            let res = (|| -> Result<String, String> {
                let obj = parse_json_obj_body(body, false)?;
                let prompt = obj_str(&obj, "prompt")
                    .ok_or_else(|| "'prompt' must be a non-empty string".to_string())?;
                let deps = match obj.get("deps") {
                    None | Some(JsonVal::Null) => Vec::new(),
                    Some(JsonVal::Arr(items)) => items
                        .iter()
                        .map(|d| match d {
                            JsonVal::Num(n) if n.is_finite() && *n >= 1.0 && n.fract() == 0.0 => {
                                Ok(*n as u64)
                            }
                            _ => Err("'deps' must be an array of positive integers".to_string()),
                        })
                        .collect::<Result<Vec<_>, _>>()?,
                    Some(_) => return Err("'deps' must be an array".to_string()),
                };
                let id = board.add_task(NewTask {
                    group: obj_str(&obj, "group").unwrap_or("").to_string(),
                    title: obj_str(&obj, "title").unwrap_or("").to_string(),
                    prompt: prompt.to_string(),
                    capability: obj_str(&obj, "capability").unwrap_or("general").to_string(),
                    preferred_agent: obj_str(&obj, "preferred_agent").map(str::to_string),
                    deps,
                    max_attempts: obj_u64(&obj, "max_attempts")
                        .map(|v| v.clamp(1, 100) as u32)
                        .unwrap_or(DEFAULT_MAX_ATTEMPTS),
                    needs_review: obj
                        .get("needs_review")
                        .and_then(JsonVal::as_bool)
                        .unwrap_or(false),
                })?;
                Ok(format!("{{\"id\":{id}}}"))
            })();
            match res {
                Ok(json) => write_json_ok(stream, cors, &json),
                Err(e) => write_board_error(stream, cors, &e),
            }
        }
        ("POST", "/v1/board/plan") => {
            let res = (|| -> Result<String, String> {
                let obj = parse_json_obj_body(body, false)?;
                let items = obj
                    .get("nodes")
                    .or_else(|| obj.get("tasks"))
                    .and_then(JsonVal::as_arr)
                    .ok_or_else(|| "'nodes' (or 'tasks') must be a JSON array".to_string())?;
                let default_review = obj
                    .get("needs_review")
                    .or_else(|| obj.get("review"))
                    .and_then(JsonVal::as_bool)
                    .unwrap_or(false);
                let nodes = parse_plan_nodes_array(items, default_review)?;
                let group = obj_str(&obj, "group")
                    .map(str::to_string)
                    .unwrap_or_else(new_group_id);
                let max_attempts = obj_u64(&obj, "max_attempts")
                    .map(|v| v.clamp(1, 100) as u32)
                    .unwrap_or(DEFAULT_MAX_ATTEMPTS);
                let ids = board.add_plan(&group, &nodes, max_attempts)?;
                let id_s: Vec<String> = ids.iter().map(u64::to_string).collect();
                Ok(format!(
                    "{{\"group\":\"{}\",\"task_ids\":[{}]}}",
                    json_escape(&group),
                    id_s.join(",")
                ))
            })();
            match res {
                Ok(json) => write_json_ok(stream, cors, &json),
                Err(e) => write_board_error(stream, cors, &e),
            }
        }
        ("POST", "/v1/board/claim") => {
            let res = (|| -> Result<String, String> {
                let obj = parse_json_obj_body(body, false)?;
                let agent = obj_str(&obj, "agent")
                    .ok_or_else(|| "'agent' must be a non-empty string".to_string())?;
                let lease_ms = obj_u64(&obj, "lease_sec")
                    .map(|s| s.max(1).saturating_mul(1000))
                    .unwrap_or(DEFAULT_LEASE_MS);
                let me = AgentSpec {
                    name: agent.to_string(),
                    capabilities: obj_str_list(&obj, "capabilities"),
                };
                let claimed = match obj_str(&obj, "group") {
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
            })();
            match res {
                Ok(json) => write_json_ok(stream, cors, &json),
                Err(e) => write_board_error(stream, cors, &e),
            }
        }
        _ => {
            let Some(rest) = path.strip_prefix("/v1/board/tasks/") else {
                write_json_error(stream, 404, "Not Found", cors, "endpoint not found");
                return;
            };
            if !rest.contains('/') {
                let Ok(id) = rest.parse::<u64>() else {
                    write_json_error(stream, 400, "Bad Request", cors, "invalid task id");
                    return;
                };
                if method != "GET" {
                    write_json_error(stream, 405, "Method Not Allowed", cors, "expected GET");
                    return;
                }
                match board.get(id) {
                    Ok(Some(t)) => write_json_ok(stream, cors, &task_to_json(&t)),
                    Ok(None) => write_json_error(
                        stream,
                        404,
                        "Not Found",
                        cors,
                        &format!("no task #{id} on the board"),
                    ),
                    Err(e) => write_board_error(stream, cors, &e),
                }
                return;
            }
            let Some((id_str, action)) = rest.split_once('/') else {
                write_json_error(stream, 404, "Not Found", cors, "endpoint not found");
                return;
            };
            if action.contains('/') {
                write_json_error(stream, 404, "Not Found", cors, "endpoint not found");
                return;
            }
            let Ok(id) = id_str.parse::<u64>() else {
                write_json_error(stream, 400, "Bad Request", cors, "invalid task id");
                return;
            };
            if method != "POST" {
                write_json_error(stream, 405, "Method Not Allowed", cors, "expected POST");
                return;
            }
            let res = (|| -> Result<String, String> {
                let obj = parse_json_obj_body(body, action == "requeue")?;
                let need_agent = || {
                    obj_str(&obj, "agent")
                        .ok_or_else(|| "'agent' must be a non-empty string".to_string())
                };
                let opts = CompleteOptions {
                    executed_by: obj_str(&obj, "executed_by"),
                    cost_usd: obj_cost_usd(&obj),
                };
                match action {
                    "heartbeat" => {
                        let lease_ms = obj_u64(&obj, "lease_sec")
                            .map(|s| s.max(1).saturating_mul(1000))
                            .unwrap_or(DEFAULT_LEASE_MS);
                        let until = board.heartbeat(id, need_agent()?, lease_ms)?;
                        Ok(format!("{{\"lease_until_ms\":{until}}}"))
                    }
                    "release" => {
                        board.release(id, need_agent()?)?;
                        Ok("{\"status\":\"pending\"}".to_string())
                    }
                    "complete" => {
                        let result = obj
                            .get("result")
                            .and_then(JsonVal::as_str)
                            .ok_or_else(|| "'result' must be a string".to_string())?;
                        let out = board.complete_with(id, need_agent()?, result, opts)?;
                        let rid = out
                            .review_task_id
                            .map(|r| r.to_string())
                            .unwrap_or_else(|| "null".to_string());
                        Ok(format!("{{\"status\":\"done\",\"review_task_id\":{rid}}}"))
                    }
                    "fail" => {
                        let error = obj_str(&obj, "error").unwrap_or("failed without details");
                        Ok(match board.fail_with(id, need_agent()?, error, opts)? {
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
                    "requeue" => {
                        let ids: Vec<String> = board
                            .requeue_with_feedback(id, obj_str(&obj, "feedback"))?
                            .iter()
                            .map(u64::to_string)
                            .collect();
                        Ok(format!("{{\"requeued\":[{}]}}", ids.join(",")))
                    }
                    "review" => {
                        let approved = obj
                            .get("approved")
                            .and_then(JsonVal::as_bool)
                            .ok_or_else(|| "'approved' must be a boolean".to_string())?;
                        let out = board.submit_review(
                            id,
                            need_agent()?,
                            approved,
                            obj_str(&obj, "feedback"),
                            opts,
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
                    _ => Err("__NOT_FOUND__".to_string()),
                }
            })();
            match res {
                Ok(json) => write_json_ok(stream, cors, &json),
                Err(e) if e == "__NOT_FOUND__" => {
                    write_json_error(stream, 404, "Not Found", cors, "endpoint not found");
                }
                Err(e) => write_board_error(stream, cors, &e),
            }
        }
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
                        let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
                        write_json_error(
                            &mut stream,
                            503,
                            "Service Unavailable",
                            "",
                            "too many concurrent requests",
                        );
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

const CHAT_UI_HTML: &str = r#"<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MiniBrain Rust Local Chat</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" crossorigin="anonymous">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js" crossorigin="anonymous" onload="if(window.rerenderAllMath)window.rerenderAllMath()"></script>
<style>
  :root{--bg:#0d1117;--panel:#161b22;--border:#30363d;--fg:#e6edf3;--muted:#8b949e;--accent:#58a6ff;--user:#1f3a5f;--bot:#1b222c;--ok:#3fb950}
  *{box-sizing:border-box}
  body{margin:0;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;background:var(--bg);color:var(--fg);display:flex;flex-direction:column;height:100vh;overflow:hidden}
  header{position:relative;padding:10px 16px;background:var(--panel);border-bottom:1px solid var(--border);display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between;z-index:30}
  .brand{font-weight:700;font-size:15px;display:flex;align-items:center;gap:8px;flex-wrap:wrap}
  .pill{font-size:12px;padding:3px 9px;border-radius:999px;background:#21262d;color:var(--muted);border:1px solid var(--border)}
  .pill-btn{cursor:pointer;color:var(--fg)}
  .pill-btn:hover{border-color:var(--accent);color:var(--accent)}
  .pill-ok{color:var(--ok);border-color:#238636}
  .pill-warn{color:#d29922;border-color:#9e6a03}
  .pill-err{color:#f85149;border-color:#da3633}
  .controls{display:flex;gap:10px;align-items:center;font-size:12px;color:var(--muted);flex-wrap:wrap}
  .controls input[type=number]{width:56px;background:var(--bg);color:var(--fg);border:1px solid var(--border);border-radius:6px;padding:3px 6px}
  .btn{background:#21262d;color:var(--fg);border:1px solid var(--border);border-radius:6px;padding:5px 10px;cursor:pointer;font-size:12px}
  .btn:hover{border-color:var(--accent)}
  #peersPanel,#distillPanel,#boardPanel{display:none;position:absolute;top:100%;left:16px;margin-top:6px;min-width:300px;max-width:420px;background:var(--panel);border:1px solid var(--border);border-radius:10px;box-shadow:0 12px 32px rgba(0,0,0,.55);padding:10px 12px;z-index:40}
  #boardPanel{min-width:340px;max-width:520px;max-height:70vh;overflow-y:auto}
  .bp-opts{display:flex;gap:10px;align-items:center;font-size:11.5px;color:var(--muted);padding:6px 0;border-top:1px solid #21262d;border-bottom:1px solid #21262d;margin-bottom:6px;flex-wrap:wrap}
  .bp-opts select{background:var(--bg);color:var(--fg);border:1px solid var(--border);border-radius:6px;padding:2px 6px;font-size:11.5px}
  .bp-tabs{display:flex;gap:6px;margin-bottom:6px}
  .bp-tabs .btn.active{border-color:var(--accent);color:var(--accent)}
  .bp-row{display:flex;flex-direction:column;gap:4px;padding:6px 4px;border-top:1px solid #21262d;font-size:12px}
  .bp-head{display:flex;align-items:center;justify-content:space-between;gap:8px}
  .bp-title{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;flex:1;min-width:0}
  .bp-table{width:100%;border-collapse:collapse;font-size:11.5px;margin-top:4px}
  .bp-table th,.bp-table td{border-bottom:1px solid #21262d;padding:4px 5px;text-align:left}
  .bp-table th{color:var(--muted);font-weight:600}
  .dp-meta{font-size:11px;color:var(--muted);word-break:break-all;margin-bottom:6px}
  .dp-status{font-size:12px;line-height:1.45;padding:6px 8px;border-radius:6px;background:var(--bg);border:1px solid var(--border);margin:6px 0 8px;word-break:break-word}
  .dp-status.ok{color:var(--ok);border-color:#238636}
  .dp-status.err{color:#f85149;border-color:#da3633}
  .dp-actions{display:flex;gap:6px;flex-wrap:wrap}
  .dp-actions .btn{flex:1;min-width:92px}
  .dp-actions .btn:disabled{opacity:.5;cursor:not-allowed}
  .pp-title{font-size:12px;font-weight:700;color:var(--fg);margin-bottom:8px;display:flex;justify-content:space-between;align-items:center}
  .pp-row{display:flex;align-items:center;justify-content:space-between;gap:10px;padding:6px 4px;border-top:1px solid #21262d;font-size:12px}
  .pp-row label{display:flex;align-items:center;gap:7px;cursor:pointer;flex:1;min-width:0}
  .pp-name{color:var(--accent);font-weight:700}
  .pp-caps{color:var(--muted);font-size:11px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  .workspace{flex:1;display:flex;min-height:0;overflow:hidden}
  #sidebar{width:240px;background:var(--panel);border-right:1px solid var(--border);display:flex;flex-direction:column;flex-shrink:0}
  #sidebar.collapsed{display:none}
  .sb-head{padding:10px;border-bottom:1px solid var(--border);display:flex;gap:6px}
  #newChatBtn{flex:1;background:var(--accent);color:#0d1117;font-weight:700;border:none;border-radius:8px;padding:7px 10px;cursor:pointer;font-size:12px}
  #sessionList{flex:1;overflow-y:auto;padding:6px;display:flex;flex-direction:column;gap:4px}
  .sess-item{display:flex;align-items:center;gap:6px;padding:8px 9px;border-radius:8px;cursor:pointer;font-size:12px;color:var(--muted);border:1px solid transparent}
  .sess-item:hover{background:#21262d;color:var(--fg)}
  .sess-item.active{background:#1f3a5f;color:var(--fg);border-color:#2f5c94}
  .sess-title{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  .sess-del{background:none;border:none;color:var(--muted);cursor:pointer;padding:0 4px;font-size:13px;border-radius:4px}
  .sess-del:hover{color:#f85149;background:rgba(248,81,73,.12)}
  .main{flex:1;display:flex;flex-direction:column;min-width:0;min-height:0}
  #log{flex:1;overflow-y:auto;padding:18px;display:flex;flex-direction:column;gap:12px;max-width:860px;width:100%;margin:0 auto}
  .msg{padding:12px 15px;border-radius:12px;line-height:1.62;word-break:break-word;max-width:88%}
  .user{align-self:flex-end;background:var(--user);border:1px solid #2f5c94;white-space:pre-wrap}
  .assistant{align-self:flex-start;background:var(--bot);border:1px solid var(--border)}
  .msg-body p{margin:0 0 8px}
  .msg-body p:last-child{margin-bottom:0}
  .msg-body h1,.msg-body h2,.msg-body h3,.msg-body h4{margin:12px 0 6px;font-weight:700;line-height:1.35;color:#f0f6fc}
  .msg-body h1:first-child,.msg-body h2:first-child,.msg-body h3:first-child{margin-top:0}
  .msg-body h1{font-size:1.22em}.msg-body h2{font-size:1.12em}.msg-body h3{font-size:1.04em}
  .msg-body ul,.msg-body ol{margin:4px 0 8px;padding-left:22px}
  .msg-body li{margin:3px 0}
  .msg-body blockquote{margin:6px 0;padding:5px 12px;border-left:3px solid var(--accent);color:#c9d1d9;background:rgba(88,166,255,.07);border-radius:0 6px 6px 0}
  .msg-body pre{margin:8px 0;padding:10px 12px;background:#0d1117;border:1px solid var(--border);border-radius:8px;overflow-x:auto;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12.5px;line-height:1.5;white-space:pre}
  .msg-body code{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.9em;background:#21262d;padding:1px 5px;border-radius:4px}
  .msg-body pre code{background:none;padding:0;font-size:inherit}
  .msg-body table{border-collapse:collapse;margin:8px 0;font-size:13px;max-width:100%;overflow-x:auto;display:block}
  .msg-body th,.msg-body td{border:1px solid var(--border);padding:6px 10px;text-align:left}
  .msg-body th{background:#21262d;font-weight:700}
  .msg-body hr{border:none;border-top:1px solid var(--border);margin:10px 0}
  .math-block{display:block;overflow-x:auto;text-align:center;margin:10px 0;padding:10px 14px;background:rgba(13,17,23,.65);border:1px solid #26303d;border-radius:8px;font-size:1.08em}
  .math-inline{font-family:"STIX Two Math","Cambria Math","Times New Roman",serif;font-size:1.05em;padding:0 1px}
  .math-fb{font-family:"STIX Two Math","Cambria Math","Times New Roman",serif}
  .m-rm{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;font-style:normal}
  .m-frac{display:inline-flex;flex-direction:column;align-items:center;vertical-align:middle;margin:0 3px;line-height:1.15;font-size:.92em}
  .m-num{border-bottom:1px solid currentColor;padding:0 3px 1px}
  .m-den{padding:1px 3px 0}
  .m-sqrt{border-top:1px solid currentColor;padding:0 2px}
  .katex-display{margin:0!important}
  .think-box{margin:0 0 10px;border:1px solid #2b3544;border-radius:8px;background:rgba(13,17,23,.55);font-size:12.5px}
  .think-box summary{cursor:pointer;padding:6px 10px;color:var(--muted);user-select:none;font-weight:600}
  .think-box summary:hover{color:var(--fg)}
  .think-box[open] summary{border-bottom:1px solid #26303d;color:var(--accent)}
  .think-body{padding:8px 12px;color:#9da7b3;line-height:1.55;max-height:260px;overflow-y:auto}
  .handoff-notice{font-size:12px;color:#79c0ff;background:rgba(56,139,253,.1);border:1px solid rgba(56,139,253,.28);border-radius:8px;padding:6px 10px;margin:0 0 9px;line-height:1.45}
  .proactive-bar{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px}
  .proactive-chip{background:#21262d;color:#c9d1d9;border:1px solid var(--border);border-radius:999px;padding:4px 10px;font-size:11.5px;cursor:pointer;transition:border-color .15s,color .15s}
  .proactive-chip:hover{border-color:var(--accent);color:var(--accent)}
  .meta{font-size:11px;color:var(--muted);margin-top:8px;padding-top:6px;border-top:1px solid rgba(48,54,61,.55)}
  .composer{position:relative;max-width:860px;width:100%;margin:0 auto;background:var(--panel);border-top:1px solid var(--border)}
  #acMenu{display:none;position:absolute;left:16px;right:16px;bottom:100%;margin-bottom:6px;background:var(--panel);border:1px solid var(--border);border-radius:10px;box-shadow:0 8px 24px rgba(0,0,0,.45);max-height:220px;overflow-y:auto;z-index:20}
  .ac-item{display:flex;justify-content:space-between;align-items:center;gap:12px;padding:8px 12px;cursor:pointer;font-size:13px;border-bottom:1px solid #21262d}
  .ac-item:last-child{border-bottom:none}
  .ac-item.active,.ac-item:hover{background:#1f3a5f}
  .ac-name{color:var(--accent);font-weight:700}
  .ac-desc{color:var(--muted);font-size:12px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  form{display:flex;gap:8px;padding:12px 16px;width:100%}
  textarea{flex:1;resize:none;background:var(--bg);color:var(--fg);border:1px solid var(--border);border-radius:10px;padding:10px 12px;font:inherit;min-height:44px;max-height:140px}
  button.send{background:var(--accent);color:#0d1117;font-weight:700;border:none;border-radius:10px;padding:0 18px;cursor:pointer}
  button.send:disabled{opacity:.5;cursor:not-allowed}
  @media (max-width:720px){#sidebar{position:absolute;top:52px;bottom:0;left:0;z-index:25;box-shadow:4px 0 20px rgba(0,0,0,.6)}}
</style>
</head>
<body>
<header>
  <div class="brand">
    <button id="sideBtn" class="btn" type="button" title="대화 기록 열기/닫기">☰</button>
    MiniBrain Rust
    <span id="info" class="pill">loading...</span>
    <button id="peersBadge" class="pill pill-btn" type="button" title="클릭하여 연결된 에이전트 ON/OFF 관리">local only</button>
    <span id="vaultBadge" class="pill" style="display:none">vault</span>
    <span id="savingsBadge" class="pill pill-ok" title="캐시·로컬 우선 캐스케이드로 절감된 누적 비용">💰 절감 대기</span>
    <button id="distillBadge" class="pill pill-btn" type="button" style="display:none" title="매 대화 자동 수집·실시간 기억 공유 중! 클릭하면 학습 상태 확인 및 모델 키우기">📚 학습 0건</button>
    <button id="boardBadge" class="pill pill-btn" type="button" style="display:none" title="공유 작업판 · 작업 목록 · 성적표 · 계획 모드 설정">📋 작업판 0</button>
  </div>
  <div class="controls">
    <label title="켜면 일반 메시지도 최적 에이전트로 자동 라우팅(실패 시 로컬 폴백)"><input id="autoRoute" type="checkbox" checked> Auto</label>
    <label title="비용 절감 캐스케이드: 반복=캐시($0), 일반=로컬/Ollama($0), 고난도만 @claude/@codex 호출"><input id="econMode" type="checkbox" checked> Econ(100×)</label>
    <label title="끄면 로컬(Qwen3/MLX) 고속 응답(3~6× 빠름), 켜면 깊은 <think> 사고 과정 활성화"><input id="thinkMode" type="checkbox"> 🧠 Think</label>
    <label>Temp <input id="temp" type="number" step="0.1" min="0" max="2" value="0.7"></label>
    <label>Max <input id="maxtok" type="number" step="16" min="8" max="2048" value="256"></label>
    <label><input id="raw" type="checkbox"> Raw</label>
    <button id="resetBtn" class="btn" type="button">Reset</button>
    <button id="quitBtn" class="btn" type="button" style="display:none;border-color:#da3633;color:#f85149" title="MiniBrain 로컬 서버를 완전히 종료합니다">종료</button>
  </div>
  <div id="peersPanel" role="dialog" aria-label="에이전트 연결 관리"></div>
  <div id="distillPanel" role="dialog" aria-label="모델 자동 학습 관리"></div>
  <div id="boardPanel" role="dialog" aria-label="공유 작업판 관리">
    <div class="pp-title"><span>공유 작업판</span><span id="boardSummary" class="pill">0건</span></div>
    <div class="bp-opts">
      <label>계획 <select id="planMode"><option value="rule">rule</option><option value="llm">llm</option><option value="board">board</option></select></label>
      <label><input id="reviewMode" type="checkbox"> 자동 검토</label>
      <button id="boardRefreshBtn" class="btn" type="button">새로고침</button>
    </div>
    <div class="bp-tabs">
      <button id="boardTabTasks" class="btn active" type="button">작업</button>
      <button id="boardTabScore" class="btn" type="button">성적표</button>
    </div>
    <div id="boardBody"></div>
  </div>
</header>
<div class="workspace">
  <aside id="sidebar">
    <div class="sb-head"><button id="newChatBtn" type="button">+ 새 대화</button></div>
    <div id="sessionList"></div>
  </aside>
  <div class="main">
    <div id="log"></div>
    <div class="composer">
      <div id="acMenu" role="listbox" aria-label="에이전트 자동완성"></div>
      <form id="f">
        <textarea id="inp" rows="1" placeholder="기본 Auto · @ 자동완성 (@c → @claude/@codex, @team 병렬, @local 직접) · /vault 검색어 | 질문"></textarea>
        <button id="send" class="send" type="submit">전송</button>
      </form>
    </div>
  </div>
</div>
<script>
const SESS_KEY='minibrain-sessions-v1';
const log=document.getElementById('log'),inp=document.getElementById('inp'),send=document.getElementById('send');
const info=document.getElementById('info'),peersBadge=document.getElementById('peersBadge'),vaultBadge=document.getElementById('vaultBadge'),savingsBadge=document.getElementById('savingsBadge'),distillBadge=document.getElementById('distillBadge'),boardBadge=document.getElementById('boardBadge'),quitBtn=document.getElementById('quitBtn');
const peersPanel=document.getElementById('peersPanel'),distillPanel=document.getElementById('distillPanel'),boardPanel=document.getElementById('boardPanel'),boardSummary=document.getElementById('boardSummary'),boardBody=document.getElementById('boardBody'),boardTabTasks=document.getElementById('boardTabTasks'),boardTabScore=document.getElementById('boardTabScore'),boardRefreshBtn=document.getElementById('boardRefreshBtn'),planModeEl=document.getElementById('planMode'),reviewModeEl=document.getElementById('reviewMode'),sidebar=document.getElementById('sidebar'),sessionList=document.getElementById('sessionList');
const autoEl=document.getElementById('autoRoute'),econEl=document.getElementById('econMode'),thinkEl=document.getElementById('thinkMode'),tempEl=document.getElementById('temp'),maxEl=document.getElementById('maxtok'),rawEl=document.getElementById('raw'),acMenu=document.getElementById('acMenu');
let sessions=[],activeId='',history=[],acAll=[],acMatches=[],acIdx=0,peersData=[],distillData=null,vaultEnabled=false,boardEnabled=false,boardTasksData=null,boardScoreData=null,boardTab='tasks',boardPoll=null,teamBusy=false,autoShutdown=false,shutdownSent=false,distillPoll=null;
const builtinTargets=[
  {name:'auto',desc:'자동 선택 (능력별 최적 에이전트 + 폴백)'},
  {name:'team',desc:'병렬 협업 (여러 에이전트 동시 실행 & 통합)'},
  {name:'local',desc:'로컬 MiniBrain 직접 대화 (스트리밍)'}
];
acAll=[...builtinTargets];
const distillTargets=[
  {id:'mid',label:'🌱 MiniBrain 26M',title:'내장 26M GGUF 학습 (20 steps)'},
  {id:'mlx',label:'⚡ @my-mlx',title:'로컬 MLX LoRA 학습 (60 iters)'},
  {id:'both',label:'🚀 둘 다',title:'MiniBrain 26M + @my-mlx 순차 학습'}
];
function renderDistillPanel(){
  if(!distillData||!distillData.enabled)return;
  const d=distillData,count=d.count||0,st=d.status||'';
  distillPanel.innerHTML='';
  const title=document.createElement('div');title.className='pp-title';
  const tLabel=document.createElement('span');tLabel.textContent='내 모델 학습 (자동 증류)';
  const tCnt=document.createElement('span');tCnt.className='pill';tCnt.textContent=`${count}건`;
  title.appendChild(tLabel);title.appendChild(tCnt);distillPanel.appendChild(title);
  if(d.path){
    const meta=document.createElement('div');meta.className='dp-meta';meta.textContent=d.path;
    distillPanel.appendChild(meta);
  }
  const box=document.createElement('div');
  box.className='dp-status'+(st.startsWith('✅')?' ok':st.startsWith('⚠️')?' err':'');
  box.textContent=st||'에이전트와 대화하면 답변이 자동 수집되고 다음 턴부터 즉시 기억에 공유됩니다.';
  distillPanel.appendChild(box);
  const actions=document.createElement('div');actions.className='dp-actions';
  distillTargets.forEach(t=>{
    const b=document.createElement('button');b.type='button';b.className='btn';
    b.textContent=t.label;b.title=t.title;b.disabled=!!d.growing||count===0;
    b.onclick=()=>startDistillGrow(t.id);
    actions.appendChild(b);
  });
  distillPanel.appendChild(actions);
  const note=document.createElement('div');note.className='pp-caps';
  note.style.marginTop='6px';note.style.whiteSpace='normal';
  note.textContent='완료 후 반영하려면 mid는 서버, mlx는 @my-mlx를 재시작해 주세요.';
  distillPanel.appendChild(note);
}
function applyDistillData(d){
  distillData=d;
  if(!d||!d.enabled){
    distillBadge.style.display='none';
    distillPanel.style.display='none';
    if(distillPoll){clearInterval(distillPoll);distillPoll=null;}
    return;
  }
  const count=d.count||0,st=d.status||'';
  distillBadge.style.display='';
  if(d.growing){
    distillBadge.className='pill pill-btn pill-warn';
    distillBadge.textContent=st||'🌱 학습 중...';
    if(!distillPoll)distillPoll=setInterval(refreshSavings,3000);
  }else{
    if(distillPoll){clearInterval(distillPoll);distillPoll=null;}
    if(st.startsWith('⚠️')){
      distillBadge.className='pill pill-btn pill-err';
      distillBadge.textContent=`📚 학습 ${count}건 · ⚠️ 실패`;
    }else if(st.startsWith('✅')){
      distillBadge.className='pill pill-btn pill-ok';
      distillBadge.textContent=`📚 학습 ${count}건 · ✅`;
    }else{
      distillBadge.className='pill pill-btn';
      distillBadge.textContent=`📚 학습 ${count}건${count>0?' · 🌱 키우기':''}`;
    }
  }
  distillBadge.title=`매 대화 실시간 기억 공유 + 자동 수집 (${d.path})${st?' · '+st:''} — 클릭하여 모델 학습 관리`;
  renderDistillPanel();
}
function refreshSavings(){
  fetch('/v1/savings').then(r=>r.json()).then(s=>{
    if(!s.total_requests){savingsBadge.textContent='💰 Econ 대기';return;}
    const mult=s.savings_multiplier>=999?'∞':`${s.savings_multiplier}×`;
    savingsBadge.textContent=`💰 ${s.savings_pct}% 절감 (${mult})`;
    savingsBadge.title=`총 ${s.total_requests}회 · 캐시 ${s.cache_hits} · 로컬무료 ${s.local_free_hits} · 유료 ${s.frontier_calls} · 압축절감 ${s.tokens_saved_compression} tok`;
  }).catch(()=>{});
  fetch('/v1/distill').then(r=>r.json()).then(applyDistillData).catch(()=>{});
}
async function startDistillGrow(target){
  if(distillData){
    distillData={...distillData,growing:true,status:`🌱 학습 시작 중 (${target})...`};
    renderDistillPanel();
  }
  distillBadge.className='pill pill-btn pill-warn';
  distillBadge.textContent=`🌱 학습 시작 중 (${target})...`;
  try{
    const r=await fetch('/v1/distill/grow',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({target})});
    const j=await r.json();
    if(!r.ok||j.error){
      const msg=(j&&j.error&&j.error.message)||`요청 실패 (HTTP ${r.status})`;
      if(distillData){
        applyDistillData({...distillData,growing:false,status:`⚠️ ${msg}`});
      }else{
        refreshSavings();
      }
      return;
    }
    refreshSavings();
  }catch(_){refreshSavings();}
}
distillBadge.onclick=ev=>{
  ev.stopPropagation();
  const open=distillPanel.style.display==='block';
  peersPanel.style.display='none';
  boardPanel.style.display='none';syncBoardPoll();
  distillPanel.style.display=open?'none':'block';
  if(!open){refreshSavings();}
};

function syncBoardPoll(){
  const need=boardEnabled&&(boardPanel.style.display==='block'||teamBusy);
  if(need&&!boardPoll){boardPoll=setInterval(refreshBoard,2000);}
  else if(!need&&boardPoll){clearInterval(boardPoll);boardPoll=null;}
}
function renderBoardPanel(){
  if(!boardEnabled)return;
  const c=(boardTasksData&&boardTasksData.counts)||{total:0,pending:0,ready:0,running:0,done:0,failed:0};
  const total=c.total||0,running=c.running||0,pending=c.pending||0,done=c.done||0,failed=c.failed||0;
  boardBadge.className='pill pill-btn'+(failed>0?' pill-err':(running>0?' pill-warn':(total>0&&done===total?' pill-ok':'')));
  boardBadge.textContent=running>0?`📋 작업판 ${running} 실행중 / ${total}`:(failed>0?`📋 작업판 ${total} (실패 ${failed})`:`📋 작업판 ${total}`);
  boardSummary.textContent=`${total}건 · 실행 ${running} · 대기 ${pending} · 완료 ${done}`+(failed?` · 실패 ${failed}`:'');
  boardTabTasks.classList.toggle('active',boardTab==='tasks');
  boardTabScore.classList.toggle('active',boardTab==='score');
  boardBody.innerHTML='';
  if(boardTab==='score'){
    const entries=((boardScoreData&&boardScoreData.entries)||[]).slice().sort((a,b)=>(b.score||0)-(a.score||0));
    if(!entries.length){
      const empty=document.createElement('div');empty.className='dp-meta';empty.textContent='기록된 성적표가 없습니다.';
      boardBody.appendChild(empty);return;
    }
    const tbl=document.createElement('table');tbl.className='bp-table';
    const thead=document.createElement('thead');const hr=document.createElement('tr');
    ['에이전트','능력','성공/실패','평균ms','점수'].forEach(h=>{const th=document.createElement('th');th.textContent=h;hr.appendChild(th);});
    thead.appendChild(hr);tbl.appendChild(thead);
    const tb=document.createElement('tbody');
    entries.forEach(e=>{
      const tr=document.createElement('tr');
      const vals=[e.agent||'-',e.capability||'-',`${e.successes||0}/${e.failures||0}`,String(Math.round(e.avg_ms||0)),(e.score||0).toFixed(2)];
      vals.forEach(v=>{const td=document.createElement('td');td.textContent=v;tr.appendChild(td);});
      tb.appendChild(tr);
    });
    tbl.appendChild(tb);boardBody.appendChild(tbl);return;
  }
  const tasks=((boardTasksData&&boardTasksData.tasks)||[]).slice().reverse().slice(0,30);
  if(!tasks.length){
    const empty=document.createElement('div');empty.className='dp-meta';empty.textContent='등록된 작업이 없습니다.';
    boardBody.appendChild(empty);return;
  }
  tasks.forEach(t=>{
    const row=document.createElement('div');row.className='bp-row';
    const top=document.createElement('div');top.className='bp-head';
    const ttl=document.createElement('span');ttl.className='bp-title';ttl.textContent=`#${t.id} ${t.title||t.prompt||'(제목 없음)'}`;
    const st=document.createElement('span');
    st.className='pill'+(t.status==='done'?' pill-ok':(t.status==='failed'?' pill-err':(t.status==='running'?' pill-warn':'')));
    st.textContent=t.status||'pending';
    top.appendChild(ttl);top.appendChild(st);row.appendChild(top);
    const sub=document.createElement('div');sub.className='bp-head';
    const meta=document.createElement('span');meta.className='pp-caps';
    meta.textContent=`${t.capability||'general'}${t.assignee?` · @${t.assignee}`:''} · ${t.attempts||0}/${t.max_attempts||1}${t.review_of?` · review #${t.review_of}`:''}`;
    sub.appendChild(meta);
    if(t.status==='done'||t.status==='failed'){
      const rb=document.createElement('button');rb.className='btn';rb.type='button';rb.textContent='재시도';
      rb.onclick=async()=>{
        rb.disabled=true;
        try{await fetch(`/v1/board/tasks/${t.id}/requeue`,{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});}catch(_){}
        refreshBoard();
      };
      sub.appendChild(rb);
    }
    row.appendChild(sub);boardBody.appendChild(row);
  });
}
async function refreshBoard(){
  if(!boardEnabled)return;
  try{
    const [tr,sr]=await Promise.all([fetch('/v1/board/tasks'),fetch('/v1/board/scorecard')]);
    if(tr.ok){boardTasksData=await tr.json();}
    if(sr.ok){boardScoreData=await sr.json();}
    renderBoardPanel();
  }catch(_){}
}

function loadSessions(){
  try{
    const raw=localStorage.getItem(SESS_KEY);
    const parsed=raw?JSON.parse(raw):[];
    if(Array.isArray(parsed)&&parsed.length){sessions=parsed;}
  }catch(_){}
  if(!sessions.length){
    sessions=[{id:'s-'+Date.now(),title:'새 대화',updatedAt:Date.now(),messages:[]}];
  }
  activeId=sessions[0].id;
  syncActiveToDom();
}
function saveSessions(){
  try{localStorage.setItem(SESS_KEY,JSON.stringify(sessions.slice(0,40)));}catch(_){}
}
function getActiveSession(){
  let s=sessions.find(x=>x.id===activeId);
  if(!s){s=sessions[0];activeId=s.id;}
  return s;
}
function renderSessionList(){
  sessionList.innerHTML='';
  sessions.forEach(s=>{
    const row=document.createElement('div');
    row.className='sess-item'+(s.id===activeId?' active':'');
    const title=document.createElement('span');
    title.className='sess-title';
    title.textContent=s.title||'새 대화';
    const del=document.createElement('button');
    del.className='sess-del';
    del.type='button';
    del.textContent='×';
    del.title='대화 삭제';
    del.onclick=ev=>{
      ev.stopPropagation();
      sessions=sessions.filter(x=>x.id!==s.id);
      if(!sessions.length){sessions=[{id:'s-'+Date.now(),title:'새 대화',updatedAt:Date.now(),messages:[]}];}
      if(activeId===s.id){activeId=sessions[0].id;}
      saveSessions();syncActiveToDom();
    };
    row.onclick=()=>{activeId=s.id;syncActiveToDom();};
    row.appendChild(title);row.appendChild(del);
    sessionList.appendChild(row);
  });
}
function escHtml(s){
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}
const TEX_SYM={
  alpha:'α',beta:'β',gamma:'γ',delta:'δ',epsilon:'ε',varepsilon:'ε',zeta:'ζ',eta:'η',theta:'θ',vartheta:'ϑ',
  iota:'ι',kappa:'κ',lambda:'λ',mu:'μ',nu:'ν',xi:'ξ',pi:'π',rho:'ρ',sigma:'σ',tau:'τ',upsilon:'υ',
  phi:'φ',varphi:'φ',chi:'χ',psi:'ψ',omega:'ω',
  Gamma:'Γ',Delta:'Δ',Theta:'Θ',Lambda:'Λ',Xi:'Ξ',Pi:'Π',Sigma:'Σ',Phi:'Φ',Psi:'Ψ',Omega:'Ω',
  infty:'∞',sum:'∑',prod:'∏',int:'∫',oint:'∮',partial:'∂',nabla:'∇',
  pm:'±',mp:'∓',times:'×',cdot:'·',div:'÷',neq:'≠',ne:'≠',le:'≤',leq:'≤',ge:'≥',geq:'≥',
  approx:'≈',equiv:'≡',sim:'∼',simeq:'≃',propto:'∝',
  to:'→',rightarrow:'→',leftarrow:'←',Rightarrow:'⇒',Leftarrow:'⇐',Leftrightarrow:'⇔',iff:'⇔',mapsto:'↦',
  in:'∈',notin:'∉',subset:'⊂',subseteq:'⊆',supset:'⊃',cup:'∪',cap:'∩',emptyset:'∅',
  forall:'∀',exists:'∃',neg:'¬',land:'∧',lor:'∨',
  Re:'Re',Im:'Im',ell:'ℓ',hbar:'ℏ',aleph:'ℵ',dots:'…',ldots:'…',cdots:'⋯',vdots:'⋮',
  langle:'⟨',rangle:'⟩',lfloor:'⌊',rfloor:'⌋',lceil:'⌈',rceil:'⌉'
};
const BB_MAP={C:'ℂ',R:'ℝ',Z:'ℤ',N:'ℕ',Q:'ℚ',P:'ℙ',H:'ℍ',F:'𝔽'};
function takeTexArg(s,pos){
  let i=pos;while(i<s.length&&s[i]===' ')i++;
  if(i>=s.length)return['',i];
  if(s[i]==='{'){
    let d=1,j=i+1;
    while(j<s.length&&d>0){if(s[j]==='\\'){j+=2;continue;}if(s[j]==='{')d++;else if(s[j]==='}')d--;j++;}
    return[s.slice(i+1,j-1),j];
  }
  if(s[i]==='\\'){
    let j=i+1;while(j<s.length&&/[A-Za-z]/.test(s[j]))j++;
    return[s.slice(i,j),j];
  }
  return[s[i],i+1];
}
function latexFallbackHtml(tex){
  let out='',i=0,s=String(tex||'').trim();
  while(i<s.length){
    const ch=s[i];
    if(ch==='\\'){
      if(s[i+1]==='\\'){out+='<br>';i+=2;continue;}
      if(',;:! '.includes(s[i+1]||'')){out+=s[i+1]==='!'?'':'&thinsp;';i+=2;continue;}
      if('{}[]()|%$_&#'.includes(s[i+1]||'')){out+=escHtml(s[i+1]);i+=2;continue;}
      let j=i+1;while(j<s.length&&/[A-Za-z]/.test(s[j]))j++;
      const cmd=s.slice(i+1,j);i=j;
      if(cmd==='frac'||cmd==='dfrac'||cmd==='tfrac'){
        const [a,n1]=takeTexArg(s,i);const [b,n2]=takeTexArg(s,n1);i=n2;
        out+=`<span class="m-frac"><span class="m-num">${latexFallbackHtml(a)}</span><span class="m-den">${latexFallbackHtml(b)}</span></span>`;
      }else if(cmd==='sqrt'){
        const [a,n1]=takeTexArg(s,i);i=n1;
        out+=`√<span class="m-sqrt">${latexFallbackHtml(a)}</span>`;
      }else if(cmd==='text'||cmd==='mathrm'||cmd==='operatorname'||cmd==='textbf'||cmd==='mathbf'){
        const [a,n1]=takeTexArg(s,i);i=n1;
        out+=`<span class="m-rm">${escHtml(a)}</span>`;
      }else if(cmd==='mathbb'){
        const [a,n1]=takeTexArg(s,i);i=n1;
        out+=escHtml(a.split('').map(c=>BB_MAP[c]||c).join(''));
      }else if(cmd==='left'||cmd==='right'||cmd==='displaystyle'||cmd==='limits'||cmd==='nolimits'){
        continue;
      }else if(cmd==='quad'||cmd==='qquad'){
        out+='&emsp;';
      }else if(TEX_SYM[cmd]){
        out+=TEX_SYM[cmd];
      }else{
        out+=escHtml(cmd);
      }
    }else if(ch==='^'||ch==='_'){
      const tag=ch==='^'?'sup':'sub';
      const [a,n1]=takeTexArg(s,i+1);i=n1;
      out+=`<${tag}>${latexFallbackHtml(a)}</${tag}>`;
    }else if(ch==='{'||ch==='}'){
      i++;
    }else{
      out+=escHtml(ch);i++;
    }
  }
  return out;
}
function renderMathHtml(tex,displayMode){
  const clean=String(tex||'').trim();
  const attr=`data-tex="${escHtml(clean)}" data-display="${displayMode?1:0}"`;
  if(window.katex&&typeof window.katex.renderToString==='function'){
    try{
      const rendered=window.katex.renderToString(clean,{displayMode,throwOnError:false});
      return displayMode?`<div class="math-block" ${attr}>${rendered}</div>`:`<span class="math-inline" ${attr}>${rendered}</span>`;
    }catch(_){}
  }
  const fb=`<span class="math-fb">${latexFallbackHtml(clean)}</span>`;
  return displayMode?`<div class="math-block" ${attr}>${fb}</div>`:`<span class="math-inline" ${attr}>${fb}</span>`;
}
window.rerenderAllMath=function(){
  if(!window.katex||typeof window.katex.renderToString!=='function')return;
  document.querySelectorAll('[data-tex]').forEach(el=>{
    const tex=el.getAttribute('data-tex')||'';
    const disp=el.getAttribute('data-display')==='1';
    try{el.innerHTML=window.katex.renderToString(tex,{displayMode:disp,throwOnError:false});}catch(_){}
  });
};
function renderInlineMd(s,slots){
  let t=escHtml(s);
  t=t.replace(/\*\*(.+?)\*\*/g,'<strong>$1</strong>');
  t=t.replace(/~~(.+?)~~/g,'<del>$1</del>');
  t=t.replace(/(^|[^*])\*([^*\n]+?)\*(?!\*)/g,'$1<em>$2</em>');
  t=t.replace(/\x00MB(\d+)\x00/g,(_,idx)=>slots[Number(idx)]||'');
  return t;
}
function renderRichHtml(raw,allowThink){
  if(allowThink===undefined)allowThink=true;
  const slots=[];
  const stash=html=>{const idx=slots.length;slots.push(html);return `\x00MB${idx}\x00`;};
  let s=String(raw||'').replace(/\r\n/g,'\n');
  // 1. Protect fenced code blocks first
  s=s.replace(/```([a-zA-Z0-9_+-]*)\n([\s\S]*?)```/g,(_,lang,code)=>stash(`<pre><code>${escHtml(code.replace(/\n$/,''))}</code></pre>`));
  // 2. Collapsible <think>...</think> reasoning blocks (Qwen3 / DeepSeek-R1 / MLX)
  if(allowThink){
    const hasVisible=s.replace(/<think>[\s\S]*?<\/think>/gi,'').replace(/<think>[\s\S]+$/i,'').replace(/<\/?answer>/gi,'').trim().length>0;
    const mkThink=inner=>{
      const t=String(inner||'').trim();
      if(!t)return '';
      const openAttr=hasVisible?'':' open';
      const label=hasVisible?'💭 사고 과정 보기':'💭 사고 과정 (최종 답변 전 토큰 상한 도달)';
      return '\n'+stash(`<details class="think-box"${openAttr}><summary>${label}</summary><div class="think-body">${renderRichHtml(t,false)}</div></details>`)+'\n';
    };
    s=s.replace(/<think>([\s\S]*?)<\/think>/gi,(_,inner)=>mkThink(inner));
    s=s.replace(/<think>([\s\S]+)$/i,(_,inner)=>mkThink(inner));
    s=s.replace(/<\/?answer>/gi,'');
  }
  // 3. Protect inline code
  s=s.replace(/`([^`\n]+)`/g,(_,code)=>stash(`<code>${escHtml(code)}</code>`));
  // 4. Protect display math: $$...$$ and \[...\]
  s=s.replace(/\$\$([\s\S]+?)\$\$/g,(_,tex)=>'\n'+stash(renderMathHtml(tex,true))+'\n');
  s=s.replace(/\\\[([\s\S]+?)\\\]/g,(_,tex)=>'\n'+stash(renderMathHtml(tex,true))+'\n');
  // 5. Protect inline math: \(...\) and $...$ (supports spaced "$ \zeta(s) $" while preserving currency like "$10에서 $20")
  s=s.replace(/\\\((.+?)\\\)/g,(_,tex)=>stash(renderMathHtml(tex,false)));
  s=s.replace(/(^|[^\\$])\$([^$\n]+?)\$/g,(m,pre,rawTex)=>{
    const tex=rawTex.trim();
    if(!tex)return m;
    const hasMath=/[\\^_=<>]/.test(tex);
    if((/^\s/.test(rawTex)||/\s$/.test(rawTex))&&!hasMath)return m;
    if(/[가-힣]/.test(tex)&&!tex.includes('\\'))return m;
    if(/^\d[\d,.\s]*$/.test(tex))return m;
    return pre+stash(renderMathHtml(tex,false));
  });
  // 6. Block-level Markdown rendering
  const lines=s.split('\n');
  let html='',i=0;
  const isSlotBlock=ln=>/^\s*\x00MB(\d+)\x00\s*$/.test(ln)&&(slots[Number(ln.trim().slice(3,-1))]||'').match(/^<(pre|div|details)\b/);
  while(i<lines.length){
    const ln=lines[i];
    if(!ln.trim()){i++;continue;}
    if(isSlotBlock(ln)){html+=slots[Number(ln.trim().slice(3,-1))];i++;continue;}
    const hm=ln.match(/^(#{1,4})\s+(.+)$/);
    if(hm){const lv=hm[1].length;html+=`<h${lv}>${renderInlineMd(hm[2],slots)}</h${lv}>`;i++;continue;}
    if(/^\s*([-*_])\1{2,}\s*$/.test(ln)){html+='<hr>';i++;continue;}
    if(ln.trim().startsWith('>')){
      const bq=[];
      while(i<lines.length&&lines[i].trim().startsWith('>')){bq.push(lines[i].replace(/^\s*>\s?/,''));i++;}
      html+=`<blockquote>${bq.map(x=>renderInlineMd(x,slots)).join('<br>')}</blockquote>`;
      continue;
    }
    if(ln.includes('|')&&i+1<lines.length&&/^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[i+1])){
      const splitRow=r=>r.trim().replace(/^\|/,'').replace(/\|$/,'').split('|').map(c=>c.trim());
      const head=splitRow(ln);i+=2;
      const bodyRows=[];
      while(i<lines.length&&lines[i].includes('|')&&lines[i].trim()){bodyRows.push(splitRow(lines[i]));i++;}
      html+='<table><thead><tr>'+head.map(c=>`<th>${renderInlineMd(c,slots)}</th>`).join('')+'</tr></thead><tbody>'+bodyRows.map(r=>'<tr>'+r.map(c=>`<td>${renderInlineMd(c,slots)}</td>`).join('')+'</tr>').join('')+'</tbody></table>';
      continue;
    }
    if(/^\s*[-*•]\s+/.test(ln)){
      html+='<ul>';
      while(i<lines.length&&/^\s*[-*•]\s+/.test(lines[i])){html+=`<li>${renderInlineMd(lines[i].replace(/^\s*[-*•]\s+/,''),slots)}</li>`;i++;}
      html+='</ul>';continue;
    }
    if(/^\s*\d+\.\s+/.test(ln)){
      const startNum=parseInt(ln.trim(),10);
      html+=startNum>1?`<ol start="${startNum}">`:'<ol>';
      while(i<lines.length&&/^\s*\d+\.\s+/.test(lines[i])){html+=`<li>${renderInlineMd(lines[i].replace(/^\s*\d+\.\s+/,''),slots)}</li>`;i++;}
      html+='</ol>';continue;
    }
    const para=[];
    while(i<lines.length&&lines[i].trim()&&!isSlotBlock(lines[i])&&!/^(#{1,4})\s+/.test(lines[i])&&!/^\s*([-*•]|\d+\.)\s+/.test(lines[i])&&!lines[i].trim().startsWith('>')&&!/^\s*([-*_])\1{2,}\s*$/.test(lines[i])){
      para.push(lines[i]);i++;
    }
    html+=`<p>${para.map(x=>renderInlineMd(x,slots)).join('<br>')}</p>`;
  }
  return html||`<p>${escHtml(raw)}</p>`;
}
function runProactivePrompt(promptText){
  if(send.disabled)return;
  inp.value=promptText;
  document.getElementById('f').requestSubmit();
}
function buildProactiveActions(task,handledBy,cap){
  const actions=[];
  const q=String(task||'').trim();
  if(!q)return actions;
  const hb=String(handledBy||'').toLowerCase();
  const enabled=(peersData||[]).filter(p=>p.enabled).map(p=>p.name);
  const has=n=>enabled.includes(n);
  const shortQ=q.length>90?q.slice(0,90)+'...':q;
  const isLocal=hb.includes('ollama')||hb.includes('mlx')||hb.includes('local')||hb.startsWith('cache(');
  if(isLocal&&has('claude')&&!hb.includes('claude')){
    actions.push({label:'🤝 @claude에게 심층 검증 맡기기',prompt:`@claude 다음 질문에 대한 이전 답변을 더 깊이 검증하고 보완해줘: ${shortQ}`});
  }
  if(has('ollama-reason')&&!hb.includes('ollama-reason')){
    actions.push({label:'🧠 @ollama-reason 오프라인 추론',prompt:`@ollama-reason ${shortQ}`});
  }
  if(vaultEnabled&&!q.startsWith('/vault')){
    const kw=q.split(/\s+/).slice(0,3).join(' ');
    actions.push({label:'🔎 /vault 내 노트와 교차 확인',prompt:`/vault ${kw} | 내 노트와 연결해서 핵심을 정리해줘`});
  }
  if(enabled.length>=2&&cap!=='team'){
    actions.push({label:'👥 @team 병렬 협업으로 확장',prompt:`@team ${shortQ}`});
  }
  return actions.slice(0,3);
}
function setBotContent(el,text,metaText,noticeText,actions){
  el.innerHTML='';
  if(noticeText){
    const n=document.createElement('div');n.className='handoff-notice';n.textContent=noticeText;
    el.appendChild(n);
  }
  const body=document.createElement('div');body.className='msg-body';
  body.innerHTML=renderRichHtml(text);
  el.appendChild(body);
  if(actions&&actions.length){
    const bar=document.createElement('div');bar.className='proactive-bar';
    actions.forEach(a=>{
      const btn=document.createElement('button');btn.type='button';btn.className='proactive-chip';
      btn.textContent=a.label;
      btn.onclick=()=>runProactivePrompt(a.prompt);
      bar.appendChild(btn);
    });
    el.appendChild(bar);
  }
  if(metaText){
    const m=document.createElement('div');m.className='meta';m.textContent=metaText;
    el.appendChild(m);
  }
  log.scrollTop=log.scrollHeight;
}
function addMsg(role,text,metaText){
  const el=document.createElement('div');el.className='msg '+role;
  if(role==='assistant'&&text){
    setBotContent(el,text,metaText);
  }else{
    el.textContent=text;
    if(metaText){
      const m=document.createElement('div');m.className='meta';m.textContent=metaText;
      el.appendChild(m);
    }
  }
  log.appendChild(el);log.scrollTop=log.scrollHeight;return el;
}
function syncActiveToDom(){
  const s=getActiveSession();
  history=(s.messages||[]).map(m=>({role:m.role,content:m.content}));
  log.innerHTML='';
  (s.messages||[]).forEach(m=>addMsg(m.role,m.display||m.content,m.meta||''));
  renderSessionList();
}
function persistTurn(userDisplay,userContent,replyText,metaText){
  const s=getActiveSession();
  if(!s.messages)s.messages=[];
  s.messages.push({role:'user',content:userContent,display:userDisplay});
  s.messages.push({role:'assistant',content:replyText,meta:metaText||''});
  if(s.title==='새 대화'&&userDisplay){s.title=userDisplay.slice(0,26);}
  s.updatedAt=Date.now();
  sessions=[s,...sessions.filter(x=>x.id!==s.id)];
  saveSessions();renderSessionList();
}
document.getElementById('newChatBtn').onclick=()=>{
  const s={id:'s-'+Date.now(),title:'새 대화',updatedAt:Date.now(),messages:[]};
  sessions.unshift(s);activeId=s.id;saveSessions();syncActiveToDom();inp.focus();
};
document.getElementById('sideBtn').onclick=()=>sidebar.classList.toggle('collapsed');
document.getElementById('resetBtn').onclick=()=>{
  const s=getActiveSession();s.messages=[];s.title='새 대화';history=[];log.innerHTML='';
  saveSessions();renderSessionList();
};
function sendCloseBeacon(){
  if(!autoShutdown||shutdownSent)return;
  shutdownSent=true;
  if(navigator.sendBeacon){navigator.sendBeacon('/v1/shutdown?grace=2500');}
}
window.addEventListener('pagehide',sendCloseBeacon);
window.addEventListener('beforeunload',sendCloseBeacon);
quitBtn.onclick=async()=>{
  shutdownSent=true;
  send.disabled=true;inp.disabled=true;quitBtn.disabled=true;
  try{await fetch('/v1/shutdown?grace=0',{method:'POST'});}catch(_){}
  info.textContent='종료됨';
  addMsg('assistant','MiniBrain 로컬 서버가 완전히 종료되었습니다. 이 창을 닫으셔도 됩니다.');
  setTimeout(()=>{try{window.close();}catch(_){}},250);
};

function applyPeersData(d){
  peersData=d.peers||[];
  const enabled=peersData.filter(p=>p.enabled);
  const on=enabled.map(p=>'@'+p.name);
  peersBadge.textContent=on.length?('peers: '+on.join(', ')):'local only';
  const peerItems=enabled.map(p=>({name:p.name,desc:`${p.kind} · ${(p.capabilities||[]).join(', ')||'general'}`}));
  acAll=[...peerItems,...builtinTargets];
  renderPeersPanel();
}
function renderPeersPanel(){
  peersPanel.innerHTML='';
  const title=document.createElement('div');title.className='pp-title';
  title.textContent='연결된 에이전트 실시간 ON/OFF';
  peersPanel.appendChild(title);
  if(!peersData.length){
    const empty=document.createElement('div');empty.className='pp-caps';
    empty.textContent='설정된 외부 에이전트가 없습니다 (minibrain.peers.json).';
    peersPanel.appendChild(empty);return;
  }
  peersData.forEach(p=>{
    const row=document.createElement('div');row.className='pp-row';
    const lbl=document.createElement('label');
    const cb=document.createElement('input');cb.type='checkbox';cb.checked=!!p.enabled;
    cb.onchange=async()=>{
      cb.disabled=true;
      try{
        const r=await fetch('/v1/peers/toggle',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name:p.name,enabled:cb.checked})});
        if(r.ok){const d=await r.json();applyPeersData(d);}else{cb.checked=!cb.checked;}
      }catch(_){cb.checked=!cb.checked;}
      cb.disabled=false;
    };
    const nm=document.createElement('span');nm.className='pp-name';nm.textContent='@'+p.name;
    const caps=document.createElement('span');caps.className='pp-caps';caps.textContent=`${p.kind} · ${(p.capabilities||[]).join(', ')||'general'}`;
    lbl.appendChild(cb);lbl.appendChild(nm);lbl.appendChild(caps);
    row.appendChild(lbl);peersPanel.appendChild(row);
  });
}
peersBadge.onclick=ev=>{
  ev.stopPropagation();
  distillPanel.style.display='none';
  boardPanel.style.display='none';syncBoardPoll();
  peersPanel.style.display=peersPanel.style.display==='block'?'none':'block';
};
boardBadge.onclick=ev=>{
  ev.stopPropagation();
  peersPanel.style.display='none';
  distillPanel.style.display='none';
  const open=boardPanel.style.display==='block';
  boardPanel.style.display=open?'none':'block';
  syncBoardPoll();
  if(!open){refreshBoard();}
};
boardTabTasks.onclick=()=>{boardTab='tasks';renderBoardPanel();};
boardTabScore.onclick=()=>{boardTab='score';renderBoardPanel();};
boardRefreshBtn.onclick=()=>{refreshBoard();};
document.addEventListener('click',ev=>{
  if(!peersPanel.contains(ev.target)&&ev.target!==peersBadge){peersPanel.style.display='none';}
  if(!distillPanel.contains(ev.target)&&ev.target!==distillBadge){distillPanel.style.display='none';}
  if(!boardPanel.contains(ev.target)&&ev.target!==boardBadge){boardPanel.style.display='none';syncBoardPoll();}
});

fetch('/health').then(r=>r.json()).then(d=>{
  info.textContent=`${d.model} · ${d.simd} · ctx ${d.ctx}`;
  rawEl.checked=!!d.default_raw;
  vaultEnabled=!!d.vault_enabled;
  boardEnabled=!!d.board_enabled;
  autoShutdown=!!d.auto_shutdown;
  if(autoShutdown){quitBtn.style.display='inline-block';}
  if(vaultEnabled){
    vaultBadge.style.display='inline-block';
    vaultBadge.className='pill pill-ok';
    vaultBadge.textContent='vault: on';
    vaultBadge.title='/vault 검색어 | 질문 으로 로컬 Obsidian 메모를 참조할 수 있습니다';
  }
  if(boardEnabled){
    boardBadge.style.display='inline-block';
    refreshBoard();
  }
}).catch(()=>{info.textContent='offline';});
fetch('/v1/peers').then(r=>r.json()).then(applyPeersData).catch(()=>{});
refreshSavings();
loadSessions();

function hideAc(){acMenu.style.display='none';acMatches=[];acIdx=0;}
function renderAc(){
  if(!acMatches.length){hideAc();return;}
  acMenu.innerHTML='';
  acMatches.forEach((item,idx)=>{
    const row=document.createElement('div');
    row.className='ac-item'+(idx===acIdx?' active':'');
    const nm=document.createElement('span');nm.className='ac-name';nm.textContent='@'+item.name;
    const ds=document.createElement('span');ds.className='ac-desc';ds.textContent=item.desc;
    row.appendChild(nm);row.appendChild(ds);
    row.addEventListener('mousedown',ev=>{ev.preventDefault();applyAc(idx);});
    acMenu.appendChild(row);
  });
  acMenu.style.display='block';
}
function applyAc(idx){
  const item=acMatches[idx];if(!item)return;
  const v=inp.value;
  const sp=v.search(/\s/);
  const tail=sp>=0?v.slice(sp):'';
  inp.value='@'+item.name+(tail?tail:' ');
  hideAc();inp.focus();
}
function updateAc(){
  const v=inp.value;
  if(!v.startsWith('@')||/\s/.test(v)){hideAc();return;}
  const q=v.slice(1).toLowerCase();
  acMatches=acAll.filter(x=>x.name.toLowerCase().startsWith(q));
  if(!acMatches.length){hideAc();return;}
  if(acIdx>=acMatches.length)acIdx=0;
  renderAc();
}
inp.addEventListener('input',updateAc);
inp.addEventListener('blur',()=>setTimeout(hideAc,120));
function startWaiting(el,label){
  let sec=0;
  el.textContent=`⏳ ${label}...`;
  const id=setInterval(()=>{sec+=1;el.textContent=`⏳ ${label}... (${sec}초)`;},1000);
  return ()=>clearInterval(id);
}
inp.addEventListener('keydown',e=>{
  if(e.isComposing)return;
  if(acMenu.style.display==='block'&&acMatches.length){
    if(e.key==='ArrowDown'){e.preventDefault();acIdx=(acIdx+1)%acMatches.length;renderAc();return;}
    if(e.key==='ArrowUp'){e.preventDefault();acIdx=(acIdx-1+acMatches.length)%acMatches.length;renderAc();return;}
    if(e.key==='Tab'||(e.key==='Enter'&&!e.shiftKey)){e.preventDefault();applyAc(acIdx);return;}
    if(e.key==='Escape'){e.preventDefault();hideAc();return;}
  }
  if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();document.getElementById('f').requestSubmit();}
});

document.getElementById('f').onsubmit=async e=>{
  e.preventDefault();hideAc();
  const rawText=inp.value.trim();if(!rawText||send.disabled)return;
  inp.value='';send.disabled=true;
  let text=rawText;
  let vaultNote='';
  let ctxSummary=history.slice(-6).map(m=>`${m.role}: ${m.content}`).join('\n');
  addMsg('user',rawText);
  const botEl=addMsg('assistant','');
  let full='',metaText='',stats=null,stopWait=()=>{};
  try{
    if(text.startsWith('/vault ')){
      const rest=text.slice(7).trim();
      const parts=rest.split('|');
      const vq=(parts[0]||'').trim();
      const vTask=(parts[1]||'').trim()||`다음 로컬 볼트 검색 결과를 바탕으로 핵심을 정리해 주세요: ${vq}`;
      stopWait=startWaiting(botEl,`볼트 검색 중 (${vq})`);
      const vr=await fetch('/v1/vault/search',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({query:vq,max_hits:3})});
      const vj=await vr.json();
      stopWait();
      const hits=vj.hits||[];
      if(hits.length){
        const block=hits.map(h=>`[Vault: ${h.path}] ${h.snippet}`).join('\n');
        ctxSummary=(ctxSummary?ctxSummary+'\n':'')+block;
        vaultNote=`vault(${hits.length}): ${hits.map(h=>h.path).join(', ')}`;
      }else{
        vaultNote=vj.vault_enabled?'vault: 일치 노트 없음':'vault: 비활성 (--vault 미지정)';
      }
      text=vTask;
    }
    const isLocalDirect=text.startsWith('@local ');
    const localMsg=isLocalDirect?text.slice(7).trim():text;
    history.push({role:'user',content:localMsg});

    if(text.startsWith('@team ')||text.startsWith('/plan ')){
      stopWait=startWaiting(botEl,'병렬 팀 협업 중');
      const task=text.slice(6).trim();
      const body={task,context:ctxSummary,temperature:parseFloat(tempEl.value||'0.7'),max_tokens:parseInt(maxEl.value||'256',10)};
      const pm=planModeEl?planModeEl.value:'rule';
      if(pm&&pm!=='rule')body.plan_mode=pm;
      if(reviewModeEl&&reviewModeEl.checked)body.review=true;
      teamBusy=true;syncBoardPoll();
      let j={};
      try{
        const res=await fetch('/v1/orchestrate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
        j=await res.json();
      }finally{
        teamBusy=false;syncBoardPoll();if(boardEnabled)refreshBoard();
      }
      stopWait();
      full=j.final_reply||(j.error&&j.error.message)||'';
      history.push({role:'assistant',content:full});
      const who=(j.outcomes||[]).map(o=>`${o.handled_by}(${o.capability})`).join(' + ');
      const fails=(j.outcomes||[]).flatMap(o=>(o.attempts||[]).filter(a=>!a.ok).map(a=>`${a.peer}: ${a.detail}`));
      const planInfo=j.plan_mode?` · plan=${j.plan_mode}${j.planner?`(${j.planner})`:''}${j.plan_fallback?` [fallback: ${j.plan_fallback}]`:''}`:'';
      metaText=`team [${j.subtask_count||0} tasks · ${Math.round(j.total_ms||0)}ms${planInfo}]: ${who}`+(fails.length?` · failover reason: ${fails.join(' | ')}`:'')+(vaultNote?` · ${vaultNote}`:'');
      setBotContent(botEl,full,metaText);
      persistTurn(rawText,localMsg,full,metaText);
      send.disabled=false;inp.focus();return;
    }
    if(!isLocalDirect&&(text.startsWith('@')||autoEl.checked)){
      let target='auto',task=text;
      if(text.startsWith('@')){
        const sp=text.indexOf(' ');
        target=sp>1?text.slice(1,sp).trim():'auto';
        task=sp>1?text.slice(sp+1).trim():text;
      }
      stopWait=startWaiting(botEl,target==='auto'?'에이전트 자동 연결 중':`@${target} 응답 대기 중`);
      const body={task,context:ctxSummary,econ:econEl.checked,stream:true,temperature:parseFloat(tempEl.value||'0.7'),max_tokens:parseInt(maxEl.value||'256',10)};
      if(thinkEl.checked)body.think=true;
      if(target&&target.toLowerCase()!=='auto')body.peer=target;
      const res=await fetch('/v1/handoff',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
      let j={},noticeText='',liveNoticeEl=null,liveTextEl=null;
      const ensureLiveNodes=()=>{
        if(!liveTextEl){
          botEl.innerHTML='';
          liveNoticeEl=document.createElement('div');liveNoticeEl.className='handoff-notice';liveNoticeEl.style.display='none';
          liveTextEl=document.createElement('div');liveTextEl.style.whiteSpace='pre-wrap';
          botEl.appendChild(liveNoticeEl);botEl.appendChild(liveTextEl);
        }
      };
      const ctype=(res.headers.get('content-type')||'').toLowerCase();
      if(ctype.includes('text/event-stream')&&res.body){
        const reader=res.body.getReader(),dec=new TextDecoder();let buf='';
        while(true){
          const {value,done}=await reader.read();if(done)break;
          buf+=dec.decode(value,{stream:true});
          let idx;
          while((idx=buf.indexOf('\n\n'))>=0){
            const line=buf.slice(0,idx).trim();buf=buf.slice(idx+2);
            if(!line.startsWith('data: '))continue;
            const data=line.slice(6);if(data==='[DONE]')continue;
            const ev=JSON.parse(data);
            if(ev.status){
              stopWait();noticeText=ev.status;
              ensureLiveNodes();
              liveNoticeEl.style.display='block';
              liveNoticeEl.textContent=noticeText;
              log.scrollTop=log.scrollHeight;
            }else if(ev.delta){
              stopWait();full+=ev.delta;
              ensureLiveNodes();
              liveTextEl.textContent=full;
              log.scrollTop=log.scrollHeight;
            }else if(ev.done&&ev.result){
              j=ev.result;
            }else if(ev.error){
              j={error:{message:ev.error}};
            }
          }
        }
      }else{
        j=await res.json();
      }
      stopWait();
      full=j.reply||full||(j.error&&j.error.message)||'';
      history.push({role:'assistant',content:full});
      const fails=(j.attempts||[]).filter(a=>!a.ok).map(a=>`${a.peer}: ${a.detail}`);
      metaText=`handled by ${j.handled_by||'local'} · cap=${j.capability||'general'}${j.fallback_used?' · failover':''}`+(fails.length?` (${fails.join(' | ')})`:'')+(vaultNote?` · ${vaultNote}`:'');
      const actions=buildProactiveActions(task,j.handled_by||'local',j.capability||'general');
      setBotContent(botEl,full,metaText,noticeText,actions);
      persistTurn(rawText,localMsg,full,metaText);
      refreshSavings();
      send.disabled=false;inp.focus();return;
    }
    stopWait=startWaiting(botEl,'로컬 MiniBrain 생성 중');
    const localHistory=vaultNote?[{role:'system',content:ctxSummary},...history]:history;
    const res=await fetch('/v1/chat/completions',{
      method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({messages:localHistory,temperature:parseFloat(tempEl.value||'0.7'),max_tokens:parseInt(maxEl.value||'256',10),raw:rawEl.checked,stream:true})
    });
    const reader=res.body.getReader(),dec=new TextDecoder();let buf='';
    while(true){
      const {value,done}=await reader.read();if(done)break;
      buf+=dec.decode(value,{stream:true});
      let idx;
      while((idx=buf.indexOf('\n\n'))>=0){
        const line=buf.slice(0,idx).trim();buf=buf.slice(idx+2);
        if(!line.startsWith('data: '))continue;
        const data=line.slice(6);if(data==='[DONE]')continue;
        const j=JSON.parse(data);
        const delta=j.choices&&j.choices[0]&&j.choices[0].delta&&j.choices[0].delta.content;
        if(delta){stopWait();full+=delta;botEl.textContent=full;log.scrollTop=log.scrollHeight;}
        if(j.minibrain_stats)stats=j.minibrain_stats;
      }
    }
    stopWait();
    history.push({role:'assistant',content:full});
    if(stats){
      metaText=`${stats.generated_tokens} tok · ${stats.tok_per_sec} tok/s · prefill ${stats.prefill_ms}ms (cached ${stats.cached_prefix_tokens}) · ${stats.simd}`+(vaultNote?` · ${vaultNote}`:'');
    }
    setBotContent(botEl,full||'(빈 응답)',metaText);
    persistTurn(rawText,localMsg,full,metaText);
    refreshSavings();
  }catch(err){stopWait();botEl.textContent='Error: '+err;}
  send.disabled=false;inp.focus();
};
</script>
</body>
</html>
"#;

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
