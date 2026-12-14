//! Zero-dependency local OpenAI-compatible HTTP server (`GET /`, `/health`, `/v1/models`,
//! `POST /v1/chat/completions` with non-streaming and SSE streaming) for `minibrain-rs serve`.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::chat::{
    encode_messages_fit, generate_reply, ChatMessage, GenerateConfig, InferenceSession,
};
use crate::hub::{format_handoff_result_json, HandoffPacket, PeerHub};
use crate::model::LlamaModel;
use crate::orchestrator::{format_orchestration_json, orchestrate, OrchestrateConfig};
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
    origin: Option<String>,
    body: Vec<u8>,
}

fn read_http_request(stream: &mut TcpStream) -> Result<HttpRequest, (u16, String)> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(15)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(60)));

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
    let path = raw_path.split('?').next().unwrap_or(raw_path).to_string();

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
    session: &mut InferenceSession,
    cfg: &ServeConfig,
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
    if let Some(seed_val) = obj.get("seed").and_then(JsonVal::as_f64) {
        session.rng = crate::sampler::Rng::new(seed_val.max(0.0) as u64);
    }

    let prompt_ids = encode_messages_fit(tok, &messages, raw_mode, session.state.max_ctx);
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
    let cmpl_id = format!("chatcmpl-{created}-{}", prompt_ids.len());
    let model_esc = json_escape(&model.cfg.name);

    if do_stream {
        let head = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\n{cors}Connection: close\r\n\r\n"
        );
        if stream.write_all(head.as_bytes()).is_err() || stream.flush().is_err() {
            return;
        }
        let res = generate_reply(model, tok, session, &prompt_ids, &gcfg, |chunk| {
            let payload = format!(
                "data: {{\"id\":\"{cmpl_id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model_esc}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
                json_escape(chunk)
            );
            stream
                .write_all(payload.as_bytes())
                .and_then(|_| stream.flush())
                .map_err(|e| e.to_string())
        });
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
        match generate_reply(model, tok, session, &prompt_ids, &gcfg, |_| Ok(())) {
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
    session: &mut InferenceSession,
    cfg: &ServeConfig,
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
    if let Some(seed_val) = obj.get("seed").and_then(JsonVal::as_f64) {
        session.rng = crate::sampler::Rng::new(seed_val.max(0.0) as u64);
    }

    let msgs = vec![ChatMessage {
        role: "user".to_string(),
        content: prompt.to_string(),
    }];
    let prompt_ids = encode_messages_fit(tok, &msgs, true, session.state.max_ctx);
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
    let cmpl_id = format!("cmpl-{created}-{}", prompt_ids.len());
    let model_esc = json_escape(&model.cfg.name);

    match generate_reply(model, tok, session, &prompt_ids, &gcfg, |_| Ok(())) {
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

fn handle_handoff(
    stream: &mut TcpStream,
    cors: &str,
    body: &[u8],
    model: &LlamaModel,
    tok: &Tokenizer,
    session: &mut InferenceSession,
    cfg: &ServeConfig,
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
    let context_summary = obj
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
        let prompt_ids = encode_messages_fit(tok, &msgs, cfg.default_raw, session.state.max_ctx);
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
        generate_reply(model, tok, session, &prompt_ids, &gcfg, |_| Ok(())).map(|r| r.text)
    });

    match res {
        Ok(hr) => {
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
        Err(e) => write_json_error(stream, 500, "Internal Server Error", cors, &e),
    }
}

fn handle_orchestrate(
    stream: &mut TcpStream,
    cors: &str,
    body: &[u8],
    model: &LlamaModel,
    tok: &Tokenizer,
    session: &mut InferenceSession,
    cfg: &ServeConfig,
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
    let res = orchestrate(&cfg.peers, task, &context_summary, &ocfg, |rendered| {
        let msgs = vec![ChatMessage {
            role: "user".to_string(),
            content: rendered.to_string(),
        }];
        let prompt_ids = encode_messages_fit(tok, &msgs, cfg.default_raw, session.state.max_ctx);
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
        generate_reply(model, tok, session, &prompt_ids, &gcfg, |_| Ok(())).map(|r| r.text)
    });

    match res {
        Ok(or) => {
            let out = format_orchestration_json(&or);
            write_response(
                stream,
                200,
                "OK",
                "application/json; charset=utf-8",
                cors,
                out.as_bytes(),
            );
        }
        Err(e) => write_json_error(stream, 500, "Internal Server Error", cors, &e),
    }
}

fn handle_client(
    mut stream: TcpStream,
    model: &LlamaModel,
    tok: &Tokenizer,
    session: &mut InferenceSession,
    cfg: &ServeConfig,
) {
    let req = match read_http_request(&mut stream) {
        Ok(r) => r,
        Err((code, msg)) => {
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
            let body = format!(
                "{{\"status\":\"ok\",\"model\":\"{}\",\"simd\":\"{}\",\"ctx\":{},\"vocab\":{},\"kv_cache_kb\":{:.1},\"default_raw\":{},\"peers_count\":{}}}",
                json_escape(&model.cfg.name),
                simd_backend_name(),
                model.cfg.context_length,
                model.cfg.vocab_size,
                (session.state.kv_cache_bytes() as f64) / 1024.0,
                cfg.default_raw,
                cfg.peers.peers.iter().filter(|p| p.enabled).count(),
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
        ("GET", "/.well-known/agent.json") => {
            let base = format!("http://{}:{}", cfg.host, cfg.port);
            let body = format!(
                "{{\"name\":\"MiniBrain ({})\",\"description\":\"Local zero-dependency Rust GGUF LLM agent (OpenAI-compatible HTTP/SSE + MCP stdio + Multi-Agent Handoff & Parallel Orchestrator).\",\"url\":\"{}\",\"version\":\"0.1.0\",\"capabilities\":{{\"streaming\":true,\"openai_compatible\":true,\"mcp_stdio\":true,\"peer_handoff\":true,\"multi_agent_orchestrator\":true}},\"endpoints\":{{\"chat_completions\":\"{}/v1/chat/completions\",\"completions\":\"{}/v1/completions\",\"models\":\"{}/v1/models\",\"peers\":\"{}/v1/peers\",\"handoff\":\"{}/v1/handoff\",\"orchestrate\":\"{}/v1/orchestrate\",\"health\":\"{}/health\"}},\"skills\":[{{\"id\":\"chat\",\"name\":\"Local Chat\",\"description\":\"Multi-turn Korean/English chat with incremental KV-cache reuse\"}},{{\"id\":\"complete\",\"name\":\"Text Completion\",\"description\":\"Raw text continuation\"}},{{\"id\":\"handoff\",\"name\":\"Multi-Agent Handoff\",\"description\":\"Delegate subtasks to user-configured local peers with seamless failover\"}},{{\"id\":\"orchestrate\",\"name\":\"Parallel Multi-Agent Orchestrator\",\"description\":\"Decompose complex tasks, fan out in parallel to specialist peers, and synthesize\"}},{{\"id\":\"tokenize\",\"name\":\"Tokenizer\",\"description\":\"Exact GGUF BPE tokenization\"}}]}}",
                json_escape(&model.cfg.name),
                json_escape(&base),
                json_escape(&base),
                json_escape(&base),
                json_escape(&base),
                json_escape(&base),
                json_escape(&base),
                json_escape(&base),
                json_escape(&base),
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
            let body = cfg.peers.to_summary_json();
            write_response(
                &mut stream,
                200,
                "OK",
                "application/json; charset=utf-8",
                &cors,
                body.as_bytes(),
            );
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
            handle_chat_completions(&mut stream, &cors, &req.body, model, tok, session, cfg);
        }
        ("POST", "/v1/completions") => {
            handle_completions(&mut stream, &cors, &req.body, model, tok, session, cfg);
        }
        ("POST", "/v1/handoff") => {
            handle_handoff(&mut stream, &cors, &req.body, model, tok, session, cfg);
        }
        ("POST", "/v1/orchestrate") => {
            handle_orchestrate(&mut stream, &cors, &req.body, model, tok, session, cfg);
        }
        _ => {
            write_json_error(&mut stream, 404, "Not Found", &cors, "endpoint not found");
        }
    }
}

pub fn serve_with_listener(
    listener: TcpListener,
    model: &LlamaModel,
    tok: &Tokenizer,
    cfg: &ServeConfig,
    stop: &AtomicBool,
) -> Result<(), String> {
    let mut session = InferenceSession::new(model, cfg.seed);
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("failed setting nonblocking listener: {e}"))?;

    while !stop.load(Ordering::Relaxed) {
        match listener.accept() {
            Ok((stream, _addr)) => {
                let _ = stream.set_nonblocking(false);
                handle_client(stream, model, tok, &mut session, cfg);
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(15));
            }
            Err(e) => return Err(format!("accept failed: {e}")),
        }
    }
    Ok(())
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
<style>
  :root{--bg:#0d1117;--panel:#161b22;--border:#30363d;--fg:#e6edf3;--muted:#8b949e;--accent:#58a6ff;--user:#1f3a5f;--bot:#1b222c}
  *{box-sizing:border-box}
  body{margin:0;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;background:var(--bg);color:var(--fg);display:flex;flex-direction:column;height:100vh}
  header{padding:12px 16px;background:var(--panel);border-bottom:1px solid var(--border);display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between}
  .brand{font-weight:700;font-size:16px;display:flex;align-items:center;gap:8px}
  .pill{font-size:12px;padding:3px 8px;border-radius:999px;background:#21262d;color:var(--muted);border:1px solid var(--border)}
  .controls{display:flex;gap:10px;align-items:center;font-size:12px;color:var(--muted)}
  .controls input[type=number]{width:58px;background:var(--bg);color:var(--fg);border:1px solid var(--border);border-radius:6px;padding:3px 6px}
  .controls button{background:#21262d;color:var(--fg);border:1px solid var(--border);border-radius:6px;padding:5px 10px;cursor:pointer}
  .controls button:hover{border-color:var(--accent)}
  #log{flex:1;overflow-y:auto;padding:18px;display:flex;flex-direction:column;gap:12px;max-width:860px;width:100%;margin:0 auto}
  .msg{padding:11px 14px;border-radius:12px;line-height:1.55;white-space:pre-wrap;word-break:break-word;max-width:85%}
  .user{align-self:flex-end;background:var(--user);border:1px solid #2f5c94}
  .assistant{align-self:flex-start;background:var(--bot);border:1px solid var(--border)}
  .meta{font-size:11px;color:var(--muted);margin-top:6px}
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
</style>
</head>
<body>
<header>
  <div class="brand">MiniBrain Rust <span id="info" class="pill">loading...</span> <span id="peersBadge" class="pill">local only</span></div>
  <div class="controls">
    <label title="켜면 일반 메시지도 최적 에이전트로 자동 라우팅(실패 시 로컬 폴백)"><input id="autoRoute" type="checkbox" checked> Auto</label>
    <label>Temp <input id="temp" type="number" step="0.1" min="0" max="2" value="0.7"></label>
    <label>Max <input id="maxtok" type="number" step="16" min="8" max="512" value="96"></label>
    <label><input id="raw" type="checkbox"> Raw</label>
    <button id="resetBtn" type="button">Reset</button>
  </div>
</header>
<div id="log"></div>
<div class="composer">
  <div id="acMenu" role="listbox" aria-label="에이전트 자동완성"></div>
  <form id="f">
    <textarea id="inp" rows="1" placeholder="기본 Auto 모드 · @ 입력으로 에이전트 자동완성 (@c → @claude/@codex, @team 병렬, @local 직접)"></textarea>
    <button id="send" class="send" type="submit">전송</button>
  </form>
</div>
<script>
const log=document.getElementById('log'),inp=document.getElementById('inp'),send=document.getElementById('send');
const info=document.getElementById('info'),peersBadge=document.getElementById('peersBadge'),autoEl=document.getElementById('autoRoute');
const tempEl=document.getElementById('temp'),maxEl=document.getElementById('maxtok'),rawEl=document.getElementById('raw'),acMenu=document.getElementById('acMenu');
let history=[],acAll=[],acMatches=[],acIdx=0;
const builtinTargets=[
  {name:'auto',desc:'자동 선택 (능력별 최적 에이전트 + 폴백)'},
  {name:'team',desc:'병렬 협업 (여러 에이전트 동시 실행 & 통합)'},
  {name:'local',desc:'로컬 MiniBrain 직접 대화 (스트리밍)'}
];
acAll=[...builtinTargets];
fetch('/health').then(r=>r.json()).then(d=>{
  info.textContent=`${d.model} · ${d.simd} · ctx ${d.ctx}`;
  rawEl.checked=!!d.default_raw;
}).catch(()=>{info.textContent='offline';});
fetch('/v1/peers').then(r=>r.json()).then(d=>{
  const enabled=(d.peers||[]).filter(p=>p.enabled);
  const on=enabled.map(p=>'@'+p.name);
  peersBadge.textContent=on.length?('peers: '+on.join(', ')):'local only';
  const peerItems=enabled.map(p=>({name:p.name,desc:`${p.kind} · ${(p.capabilities||[]).join(', ')||'general'}`}));
  acAll=[...peerItems,...builtinTargets];
}).catch(()=>{});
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
function addMsg(role,text){
  const el=document.createElement('div');el.className='msg '+role;el.textContent=text;
  log.appendChild(el);log.scrollTop=log.scrollHeight;return el;
}
function startWaiting(el,label){
  let sec=0;
  el.textContent=`⏳ ${label}...`;
  const id=setInterval(()=>{sec+=1;el.textContent=`⏳ ${label}... (${sec}초)`;},1000);
  return ()=>clearInterval(id);
}
document.getElementById('resetBtn').onclick=()=>{history=[];log.innerHTML='';};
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
  const text=inp.value.trim();if(!text||send.disabled)return;
  inp.value='';send.disabled=true;
  const ctxSummary=history.slice(-6).map(m=>`${m.role}: ${m.content}`).join('\n');
  const isLocalDirect=text.startsWith('@local ');
  const userVisible=text;
  const localMsg=isLocalDirect?text.slice(7).trim():text;
  history.push({role:'user',content:localMsg});
  addMsg('user',userVisible);
  const botEl=addMsg('assistant','');
  let full='',stats=null,stopWait=()=>{};
  try{
    if(text.startsWith('@team ')||text.startsWith('/plan ')){
      stopWait=startWaiting(botEl,'병렬 팀 협업 중');
      const task=text.slice(6).trim();
      const body={task,context:ctxSummary,temperature:parseFloat(tempEl.value||'0.7'),max_tokens:parseInt(maxEl.value||'96',10)};
      const res=await fetch('/v1/orchestrate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
      const j=await res.json();
      stopWait();
      full=j.final_reply||(j.error&&j.error.message)||'';
      botEl.textContent=full;
      history.push({role:'assistant',content:full});
      const who=(j.outcomes||[]).map(o=>`${o.handled_by}(${o.capability})`).join(' + ');
      const fails=(j.outcomes||[]).flatMap(o=>(o.attempts||[]).filter(a=>!a.ok).map(a=>`${a.peer}: ${a.detail}`));
      const m=document.createElement('div');m.className='meta';
      m.textContent=`team [${j.subtask_count||0} tasks · ${Math.round(j.total_ms||0)}ms]: ${who}`+(fails.length?` · failover reason: ${fails.join(' | ')}`:'');
      botEl.appendChild(m);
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
      const body={task,context:ctxSummary,temperature:parseFloat(tempEl.value||'0.7'),max_tokens:parseInt(maxEl.value||'96',10)};
      if(target&&target.toLowerCase()!=='auto')body.peer=target;
      const res=await fetch('/v1/handoff',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
      const j=await res.json();
      stopWait();
      full=j.reply||(j.error&&j.error.message)||'';
      botEl.textContent=full;
      history.push({role:'assistant',content:full});
      const fails=(j.attempts||[]).filter(a=>!a.ok).map(a=>`${a.peer}: ${a.detail}`);
      const m=document.createElement('div');m.className='meta';
      m.textContent=`handled by ${j.handled_by||'local'} · cap=${j.capability||'general'}${j.fallback_used?' · failover':''}`+(fails.length?` (${fails.join(' | ')})`:'');
      botEl.appendChild(m);
      send.disabled=false;inp.focus();return;
    }
    stopWait=startWaiting(botEl,'로컬 MiniBrain 생성 중');
    const res=await fetch('/v1/chat/completions',{
      method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({messages:history,temperature:parseFloat(tempEl.value||'0.7'),max_tokens:parseInt(maxEl.value||'96',10),raw:rawEl.checked,stream:true})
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
    if(!full)botEl.textContent='(빈 응답)';
    history.push({role:'assistant',content:full});
    if(stats){
      const m=document.createElement('div');m.className='meta';
      m.textContent=`${stats.generated_tokens} tok · ${stats.tok_per_sec} tok/s · prefill ${stats.prefill_ms}ms (cached ${stats.cached_prefix_tokens}) · ${stats.simd}`;
      botEl.appendChild(m);
    }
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
}
