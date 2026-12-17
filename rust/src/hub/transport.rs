use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::process::{Command, Stdio};
use std::time::Duration;

use crate::server::{is_loopback_host, json_escape, parse_json, JsonVal};

use super::PeerConfig;

pub(super) fn truncate_diag(s: &str, max_chars: usize) -> String {
    let single = s.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut out = String::new();
    for (idx, ch) in single.chars().enumerate() {
        if idx >= max_chars {
            out.push_str("...");
            break;
        }
        out.push(ch);
    }
    out
}

pub(super) fn call_cli_peer(peer: &PeerConfig, prompt: &str) -> Result<String, String> {
    let mut cmd = Command::new(&peer.command);
    cmd.env_remove("CLAUDECODE");
    cmd.args(&peer.args);
    if peer.prompt_mode == "arg" {
        cmd.arg(prompt);
        cmd.stdin(Stdio::null());
    } else {
        cmd.stdin(Stdio::piped());
    }
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed spawning cli peer {:?}: {e}", peer.command))?;

    // Feed the prompt from a helper thread while `wait_with_output` drains stdout/stderr, so a
    // peer that prints a lot before reading all of stdin cannot deadlock on full pipes. A peer
    // that exits without reading (all of) its stdin closes the pipe; that broken pipe is not a
    // failure in itself, so the exit status and stdout below decide the outcome.
    let stdin_writer = if peer.prompt_mode != "arg" {
        child.stdin.take().map(|mut stdin| {
            let bytes = prompt.as_bytes().to_vec();
            std::thread::spawn(move || match stdin.write_all(&bytes) {
                Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => Ok(()),
                other => other,
            })
        })
    } else {
        None
    };

    let output = child
        .wait_with_output()
        .map_err(|e| format!("failed waiting for {:?}: {e}", peer.name))?;
    if let Some(writer) = stdin_writer {
        match writer.join() {
            Ok(Ok(())) => {}
            Ok(Err(e)) => return Err(format!("failed writing stdin to {:?}: {e}", peer.name)),
            Err(_) => return Err(format!("stdin writer for {:?} panicked", peer.name)),
        }
    }
    if !output.status.success() {
        let stderr_s = truncate_diag(&String::from_utf8_lossy(&output.stderr), 220);
        let stdout_s = truncate_diag(&String::from_utf8_lossy(&output.stdout), 220);
        let detail = match (stderr_s.is_empty(), stdout_s.is_empty()) {
            (false, false) => format!("{stderr_s} | {stdout_s}"),
            (false, true) => stderr_s,
            (true, false) => stdout_s,
            (true, true) => "no output".to_string(),
        };
        return Err(format!(
            "cli peer {:?} exited with {}: {}",
            peer.name, output.status, detail
        ));
    }
    let text = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if text.is_empty() {
        let stderr_s = truncate_diag(&String::from_utf8_lossy(&output.stderr), 220);
        return Err(format!(
            "cli peer {:?} returned empty stdout{}",
            peer.name,
            if stderr_s.is_empty() {
                String::new()
            } else {
                format!(" (stderr: {stderr_s})")
            }
        ));
    }
    Ok(text)
}

pub(super) fn call_mcp_peer(peer: &PeerConfig, prompt: &str) -> Result<String, String> {
    let mut child = Command::new(&peer.command)
        .args(&peer.args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed spawning mcp peer {:?}: {e}", peer.command))?;

    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| "failed opening mcp stdin".to_string())?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "failed opening mcp stdout".to_string())?;

    let init_req = r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"minibrain-hub","version":"0.1.0"}}}"#;
    let init_note = r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#;
    let call_req = format!(
        "{{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{{\"name\":\"{}\",\"arguments\":{{\"message\":\"{}\",\"prompt\":\"{}\"}}}}}}",
        json_escape(&peer.tool_name),
        json_escape(prompt),
        json_escape(prompt),
    );
    writeln!(stdin, "{init_req}").map_err(|e| e.to_string())?;
    writeln!(stdin, "{init_note}").map_err(|e| e.to_string())?;
    writeln!(stdin, "{call_req}").map_err(|e| e.to_string())?;
    stdin.flush().map_err(|e| e.to_string())?;
    drop(stdin);

    let reader = BufReader::new(stdout);
    let mut call_reply: Option<String> = None;
    for line in reader.lines() {
        let line = line.map_err(|e| format!("mcp stdout read error: {e}"))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(val) = parse_json(trimmed) else {
            continue;
        };
        let Some(obj) = val.as_obj() else {
            continue;
        };
        if obj.get("id").and_then(JsonVal::as_f64) == Some(2.0) {
            if let Some(err_obj) = obj.get("error").and_then(JsonVal::as_obj) {
                let msg = err_obj
                    .get("message")
                    .and_then(JsonVal::as_str)
                    .unwrap_or("mcp tool error");
                let _ = child.wait();
                return Err(format!("mcp peer {:?} error: {msg}", peer.name));
            }
            if let Some(res_obj) = obj.get("result").and_then(JsonVal::as_obj) {
                if res_obj.get("isError").and_then(JsonVal::as_bool) == Some(true) {
                    let _ = child.wait();
                    return Err(format!("mcp peer {:?} reported isError=true", peer.name));
                }
                if let Some(arr) = res_obj.get("content").and_then(JsonVal::as_arr) {
                    let mut joined = String::new();
                    for item in arr {
                        if let Some(txt) = item
                            .as_obj()
                            .and_then(|m| m.get("text"))
                            .and_then(JsonVal::as_str)
                        {
                            joined.push_str(txt);
                        }
                    }
                    call_reply = Some(joined);
                }
            }
            break;
        }
    }
    let _ = child.wait();
    call_reply.ok_or_else(|| format!("mcp peer {:?} returned no tool response", peer.name))
}

pub(super) fn parse_http_url(url: &str) -> Result<(String, u16, String), String> {
    let rest = url
        .strip_prefix("http://")
        .ok_or_else(|| format!("only http:// local URLs are supported, got {url:?}"))?;
    let (host_port, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/v1/chat/completions"),
    };
    let (host, port) = match host_port.rsplit_once(':') {
        Some((h, p)) => {
            let parsed = p
                .parse::<u16>()
                .map_err(|_| format!("invalid port in url {url:?}"))?;
            (h.to_string(), parsed)
        }
        None => (host_port.to_string(), 80),
    };
    Ok((host, port, path.to_string()))
}

pub(super) fn decode_chunked_body(raw: &str) -> String {
    let mut out = String::new();
    let mut rest = raw;
    while let Some((len_line, after_len)) = rest.split_once("\r\n") {
        let hex = len_line.split(';').next().unwrap_or("").trim();
        let Ok(n) = usize::from_str_radix(hex, 16) else {
            return raw.to_string();
        };
        if n == 0 || after_len.len() < n {
            break;
        }
        out.push_str(&after_len[..n]);
        rest = after_len[n..]
            .strip_prefix("\r\n")
            .unwrap_or(&after_len[n..]);
    }
    if out.is_empty() {
        raw.to_string()
    } else {
        out
    }
}

/// Parse Ollama `GET /api/tags` JSON response into installed model tag names.
pub fn parse_ollama_tags_json(raw: &str) -> Vec<String> {
    let Ok(val) = parse_json(raw.trim()) else {
        return Vec::new();
    };
    let Some(models) = val
        .as_obj()
        .and_then(|o| o.get("models"))
        .and_then(JsonVal::as_arr)
    else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for item in models {
        if let Some(name) = item
            .as_obj()
            .and_then(|m| m.get("name"))
            .and_then(JsonVal::as_str)
        {
            let trimmed = name.trim();
            if !trimmed.is_empty() {
                out.push(trimmed.to_string());
            }
        }
    }
    out
}

/// Returns true if an Ollama model tag represents a 7B+ general or reasoning model
/// suitable for local coding, writing, and multi-step answers.
pub fn is_strong_local_model(model: &str) -> bool {
    let lower = model.to_ascii_lowercase();
    lower.starts_with("qwen3")
        || lower.starts_with("deepseek-r1")
        || lower.contains(":7b")
        || lower.contains(":8b")
        || lower.contains(":9b")
        || lower.contains(":12b")
        || lower.contains(":14b")
        || lower.contains(":32b")
        || lower.contains(":70b")
}

/// Pick the strongest all-rounder Ollama model from a list of installed tags.
pub fn select_best_ollama_model(installed: &[String]) -> Option<String> {
    const PREF: &[&str] = &[
        "qwen3:14b",
        "qwen3:8b",
        "qwen3:4b",
        "qwen3:",
        "qwen2.5:14b",
        "qwen2.5:7b",
        "qwen2.5-coder:7b",
        "gemma3:12b",
        "llama3.1:8b",
        "llama3.2:8b",
        "gemma3:4b",
        "deepseek-r1:14b",
        "deepseek-r1:8b",
        "deepseek-r1:7b",
        "qwen2.5:3b",
        "llama3.2:3b",
    ];
    for pref in PREF {
        if let Some(found) = installed.iter().find(|m| {
            let l = m.to_ascii_lowercase();
            l == *pref || l.starts_with(pref)
        }) {
            return Some(found.clone());
        }
    }
    installed.first().cloned()
}

/// Pick an installed local reasoning specialist (e.g. DeepSeek-R1) if present.
pub fn select_ollama_reasoner_model(installed: &[String]) -> Option<String> {
    const PREF: &[&str] = &[
        "deepseek-r1:14b",
        "deepseek-r1:8b",
        "deepseek-r1:7b",
        "deepseek-r1:",
    ];
    for pref in PREF {
        if let Some(found) = installed.iter().find(|m| {
            let l = m.to_ascii_lowercase();
            l == *pref || l.starts_with(pref)
        }) {
            return Some(found.clone());
        }
    }
    None
}

/// Parse OpenAI-compatible `GET /v1/models` JSON response (`{"data":[{"id":"..."}]}`).
pub fn parse_openai_models_json(raw: &str) -> Vec<String> {
    let Ok(val) = parse_json(raw.trim()) else {
        return Vec::new();
    };
    let Some(data) = val
        .as_obj()
        .and_then(|o| o.get("data"))
        .and_then(JsonVal::as_arr)
    else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for item in data {
        if let Some(id) = item
            .as_obj()
            .and_then(|m| m.get("id"))
            .and_then(JsonVal::as_str)
        {
            let trimmed = id.trim();
            if !trimmed.is_empty() {
                out.push(trimmed.to_string());
            }
        }
    }
    out
}

/// Pick the preferred model ID from a local MLX server's `GET /v1/models` list.
/// Prefers fine-tuned `MiniBrain` models first, then local filesystem paths ahead of
/// cached hub repo IDs (e.g. `mlx-community/...`), falling back to the first non-empty ID.
pub fn select_best_mlx_model(ids: &[String]) -> Option<String> {
    let candidates: Vec<&str> = ids
        .iter()
        .map(String::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if let Some(&found) = candidates
        .iter()
        .find(|s| s.to_ascii_lowercase().contains("minibrain"))
    {
        return Some(found.to_string());
    }
    let is_local_path = |s: &str| {
        s.starts_with('/')
            || s.starts_with("./")
            || s.starts_with("../")
            || s.starts_with("runs/")
            || s.contains('\\')
    };
    if let Some(&found) = candidates.iter().find(|&&s| is_local_path(s)) {
        return Some(found.to_string());
    }
    candidates.first().map(|s| (*s).to_string())
}

pub(super) fn probe_loopback_http_get(port: u16, path: &str) -> Option<String> {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(200)).ok()?;
    let _ = stream.set_nodelay(true);
    let io_timeout = Duration::from_millis(350);
    let _ = stream.set_read_timeout(Some(io_timeout));
    let _ = stream.set_write_timeout(Some(io_timeout));
    let req = format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n");
    stream.write_all(req.as_bytes()).ok()?;
    stream.flush().ok()?;
    let mut raw = String::new();
    stream.read_to_string(&mut raw).ok()?;
    let (head, resp_body) = raw.split_once("\r\n\r\n")?;
    if !head.lines().next().unwrap_or("").contains(" 200 ") {
        return None;
    }
    if head
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked")
    {
        Some(decode_chunked_body(resp_body))
    } else {
        Some(resp_body.to_string())
    }
}

pub(super) fn probe_local_ollama_models() -> Vec<String> {
    probe_loopback_http_get(11434, "/api/tags")
        .map(|body| parse_ollama_tags_json(&body))
        .unwrap_or_default()
}

pub(super) fn probe_local_mlx_model() -> Option<String> {
    let body = probe_loopback_http_get(11435, "/v1/models")?;
    let ids = parse_openai_models_json(&body);
    select_best_mlx_model(&ids)
}

fn detect_non_latin_language(text: &str) -> Option<&'static str> {
    if text
        .chars()
        .any(|c| ('\u{AC00}'..='\u{D7A3}').contains(&c) || ('\u{3131}'..='\u{318E}').contains(&c))
    {
        return Some("Korean");
    }
    if text.chars().any(|c| ('\u{3040}'..='\u{30FF}').contains(&c)) {
        return Some("Japanese");
    }
    if text.chars().any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c)) {
        return Some("Chinese");
    }
    None
}

/// Build a concise system instruction ensuring the peer replies in the exact same language
/// as the user's message (Korean, Japanese, Chinese, or any other language).
pub fn language_instruction_for(prompt: &str) -> &'static str {
    match detect_non_latin_language(prompt) {
        Some("Korean") => "Reply clearly in Korean only (한국어로만 명확하고 자연스럽게 답하세요). Do not mix in Japanese, Chinese, or Cyrillic characters unless explicitly asked. If you cannot access the internet, YouTube, or external tools, say so honestly instead of guessing.",
        Some("Japanese") => "Reply clearly in Japanese (日本語で明確かつ自然に答えてください).",
        Some("Chinese") => "Reply clearly in Chinese (请用中文清晰自然地回答).",
        _ => "Reply clearly in the exact same language as the user's message.",
    }
}

/// Extract assistant text from an OpenAI-compatible HTTP chat/completion JSON payload.
/// Preserves optional `reasoning` / `reasoning_content` emitted by local thinking models
/// (Qwen3, DeepSeek-R1) inside `<think>...</think>` blocks for clean collapsible UI rendering.
pub fn extract_http_reply(parsed: &JsonVal) -> Result<String, String> {
    let obj = parsed
        .as_obj()
        .ok_or_else(|| "http peer JSON response not an object".to_string())?;
    if let Some(choices) = obj.get("choices").and_then(JsonVal::as_arr) {
        if let Some(first) = choices.first().and_then(JsonVal::as_obj) {
            if let Some(msg) = first.get("message").and_then(JsonVal::as_obj) {
                let content = msg
                    .get("content")
                    .and_then(JsonVal::as_str)
                    .map(str::trim)
                    .unwrap_or("");
                let reasoning = msg
                    .get("reasoning")
                    .or_else(|| msg.get("reasoning_content"))
                    .and_then(JsonVal::as_str)
                    .map(str::trim)
                    .unwrap_or("");
                if !reasoning.is_empty() && !content.is_empty() && !content.contains("<think>") {
                    return Ok(format!("<think>\n{reasoning}\n</think>\n\n{content}"));
                }
                if !content.is_empty() {
                    return Ok(content.to_string());
                }
                if !reasoning.is_empty() {
                    return Ok(format!("<think>\n{reasoning}\n</think>"));
                }
            }
            if let Some(text) = first.get("text").and_then(JsonVal::as_str) {
                return Ok(text.to_string());
            }
        }
    }
    if let Some(reply) = obj.get("reply").and_then(JsonVal::as_str) {
        return Ok(reply.to_string());
    }
    Err("http peer response missing choices[0].message.content".to_string())
}

const DEFAULT_HTTP_TEMPERATURE: f32 = 0.7;
/// Thinking-mode reviewers (e.g. DeepSeek-R1, Qwen3-thinking) use their recommended 0.6
/// temperature so very low temperatures do not trigger `<think>` repetition loops.
const REVIEW_THINK_TEMPERATURE: f32 = 0.6;
const REVIEW_FAST_TEMPERATURE: f32 = 0.1;
const REVIEW_THINK_MAX_TOKENS: usize = 2048;
const REVIEW_FAST_MAX_TOKENS: usize = 512;
const PLAN_THINK_TEMPERATURE: f32 = 0.6;
const PLAN_FAST_TEMPERATURE: f32 = 0.2;
const PLAN_MAX_TOKENS: usize = 2048;

const REVIEW_SYSTEM_PROMPT_BASE: &str = "You are a strict, concise reviewer. Keep reasoning very brief and follow the exact output format: begin immediately with the uppercase ASCII word APPROVE or REJECT: (no markdown or preamble).";
const PLAN_SYSTEM_PROMPT: &str = "You are a concise task planner. Output ONLY a valid JSON array matching the requested schema (no prose, no markdown fences). Keep reasoning very brief.";

fn extract_review_source_text(prompt: &str) -> &str {
    if let Some((_, after)) = prompt.split_once("Original prompt:\n") {
        if let Some((orig, _)) = after.split_once("\n\nVerification criteria") {
            let trimmed = orig.trim();
            if !trimmed.is_empty() {
                return trimmed;
            }
        }
    }
    prompt
}

fn review_system_prompt_for(prompt: &str, model: &str) -> String {
    let lower_model = model.to_ascii_lowercase();
    // DeepSeek-R1 can loop inside `<think>` when pinned to an explicit non-English language
    // alongside English APPROVE/REJECT rules, so keep the language-neutral hint for it.
    if !lower_model.contains("deepseek-r1") {
        let source = extract_review_source_text(prompt);
        if let Some(lang) = detect_non_latin_language(source) {
            return format!(
                "{REVIEW_SYSTEM_PROMPT_BASE} Write any feedback after the colon strictly in {lang}."
            );
        }
    }
    format!("{REVIEW_SYSTEM_PROMPT_BASE} Write any feedback in the original prompt's language.")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SystemPromptMode {
    Default,
    Review,
    Planning,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct HttpChatOptions {
    pub temperature: f32,
    pub max_tokens_cap: Option<usize>,
    pub reasoning_effort: Option<&'static str>,
    pub prompt_mode: SystemPromptMode,
}

impl HttpChatOptions {
    pub(super) fn default_for(think: bool) -> Self {
        Self {
            temperature: DEFAULT_HTTP_TEMPERATURE,
            max_tokens_cap: None,
            reasoning_effort: (!think).then_some("none"),
            prompt_mode: SystemPromptMode::Default,
        }
    }

    pub(super) fn for_capability(capability: &str, think: bool) -> Self {
        let cap = capability.trim();
        if cap.eq_ignore_ascii_case("review") {
            Self {
                temperature: if think {
                    REVIEW_THINK_TEMPERATURE
                } else {
                    REVIEW_FAST_TEMPERATURE
                },
                max_tokens_cap: Some(if think {
                    REVIEW_THINK_MAX_TOKENS
                } else {
                    REVIEW_FAST_MAX_TOKENS
                }),
                reasoning_effort: Some(if think { "low" } else { "none" }),
                prompt_mode: SystemPromptMode::Review,
            }
        } else if cap.eq_ignore_ascii_case("planning") {
            Self {
                temperature: if think {
                    PLAN_THINK_TEMPERATURE
                } else {
                    PLAN_FAST_TEMPERATURE
                },
                max_tokens_cap: Some(PLAN_MAX_TOKENS),
                reasoning_effort: Some(if think { "low" } else { "none" }),
                prompt_mode: SystemPromptMode::Planning,
            }
        } else {
            Self::default_for(think)
        }
    }
}

/// Build OpenAI-compatible `/v1/chat/completions` JSON request body for a local HTTP peer.
/// When `think == false`, emits `"reasoning_effort":"none"` (Ollama `/v1` API),
/// `"chat_template_kwargs":{"enable_thinking":false}` (MLX/vLLM), and Qwen3 `/no_think`
/// soft marker so local 4B-8B models answer 3-6x faster without hidden reasoning monologues.
pub fn build_http_chat_body(peer: &PeerConfig, prompt: &str, stream: bool, think: bool) -> String {
    build_http_chat_body_with_options(
        peer,
        prompt,
        stream,
        think,
        HttpChatOptions::default_for(think),
    )
}

pub(super) fn build_http_chat_body_with_options(
    peer: &PeerConfig,
    prompt: &str,
    stream: bool,
    think: bool,
    opts: HttpChatOptions,
) -> String {
    let model_field = if peer.model.is_empty() {
        String::new()
    } else {
        format!("\"model\":\"{}\",", json_escape(&peer.model))
    };
    let lower_model = peer.model.to_ascii_lowercase();
    let base_sys = match opts.prompt_mode {
        SystemPromptMode::Review => review_system_prompt_for(prompt, &peer.model),
        SystemPromptMode::Planning => PLAN_SYSTEM_PROMPT.to_string(),
        SystemPromptMode::Default => language_instruction_for(prompt).to_string(),
    };
    let sys_content = if !think && lower_model.contains("qwen3") {
        format!("{base_sys} /no_think")
    } else {
        base_sys
    };
    let messages_json = format!(
        "[{{\"role\":\"system\",\"content\":\"{}\"}},{{\"role\":\"user\",\"content\":\"{}\"}}]",
        json_escape(&sys_content),
        json_escape(prompt)
    );
    let base_max = peer.max_tokens.max(1);
    let max_tokens = match opts.max_tokens_cap {
        Some(cap) => base_max.min(cap.max(1)),
        None => base_max,
    };
    let mut extra_fields = String::new();
    if let Some(effort) = opts.reasoning_effort {
        extra_fields.push_str(&format!(",\"reasoning_effort\":\"{effort}\""));
    }
    if !think {
        extra_fields.push_str(",\"chat_template_kwargs\":{\"enable_thinking\":false}");
    }
    let temperature = opts.temperature;
    format!(
        "{{{model_field}\"messages\":{messages_json},\"stream\":{stream},\"temperature\":{temperature:.1},\"max_tokens\":{max_tokens}{extra_fields}}}"
    )
}

/// Incremental HTTP/1.1 `Transfer-Encoding: chunked` decoder wrapping any `BufRead`.
pub(super) struct ChunkedReader<R: BufRead> {
    inner: R,
    remaining: usize,
    done: bool,
}

impl<R: BufRead> ChunkedReader<R> {
    pub(super) fn new(inner: R) -> Self {
        Self {
            inner,
            remaining: 0,
            done: false,
        }
    }
}

impl<R: BufRead> Read for ChunkedReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.done || buf.is_empty() {
            return Ok(0);
        }
        while self.remaining == 0 {
            let mut size_line = String::new();
            let n = self.inner.read_line(&mut size_line)?;
            if n == 0 {
                self.done = true;
                return Ok(0);
            }
            let trimmed = size_line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let hex = trimmed.split(';').next().unwrap_or("").trim();
            let chunk_len = usize::from_str_radix(hex, 16).map_err(|_| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("invalid chunk size {hex:?}"),
                )
            })?;
            if chunk_len == 0 {
                self.done = true;
                return Ok(0);
            }
            self.remaining = chunk_len;
        }
        let want = buf.len().min(self.remaining);
        let got = self.inner.read(&mut buf[..want])?;
        if got == 0 {
            self.done = true;
            return Ok(0);
        }
        self.remaining -= got;
        if self.remaining == 0 {
            let mut crlf = String::new();
            let _ = self.inner.read_line(&mut crlf);
        }
        Ok(got)
    }
}

/// Extract `(content_delta, reasoning_delta)` from an OpenAI-compatible SSE chunk JSON object.
pub fn extract_sse_delta(parsed: &JsonVal) -> (Option<&str>, Option<&str>) {
    let Some(first) = parsed
        .as_obj()
        .and_then(|o| o.get("choices"))
        .and_then(JsonVal::as_arr)
        .and_then(|a| a.first())
        .and_then(JsonVal::as_obj)
    else {
        return (None, None);
    };
    let Some(delta) = first.get("delta").and_then(JsonVal::as_obj) else {
        return (None, None);
    };
    let content = delta
        .get("content")
        .and_then(JsonVal::as_str)
        .filter(|s| !s.is_empty());
    let reasoning = delta
        .get("reasoning")
        .or_else(|| delta.get("reasoning_content"))
        .and_then(JsonVal::as_str)
        .filter(|s| !s.is_empty());
    (content, reasoning)
}

pub(super) fn send_http_chat_request(
    peer: &PeerConfig,
    prompt: &str,
    stream_req: bool,
    think: bool,
    opts: HttpChatOptions,
) -> Result<TcpStream, String> {
    let (host, port, path) = parse_http_url(&peer.url)?;
    if !peer.allow_remote && !is_loopback_host(&host) {
        return Err(format!(
            "refusing non-loopback http peer {host:?} without allow_remote=true"
        ));
    }
    let addr = format!("{host}:{port}");
    let mut stream = TcpStream::connect(&addr)
        .map_err(|e| format!("failed connecting to http peer {addr}: {e}"))?;
    let _ = stream.set_nodelay(true);
    let timeout = Duration::from_secs(peer.timeout_sec);
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));

    let body = build_http_chat_body_with_options(peer, prompt, stream_req, think, opts);
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: {host}:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("http peer write error: {e}"))?;
    stream
        .flush()
        .map_err(|e| format!("http peer flush error: {e}"))?;
    Ok(stream)
}

pub(super) fn call_http_peer(
    peer: &PeerConfig,
    prompt: &str,
    think: bool,
    opts: HttpChatOptions,
) -> Result<String, String> {
    let mut stream = send_http_chat_request(peer, prompt, false, think, opts)?;
    let mut raw = String::new();
    stream
        .read_to_string(&mut raw)
        .map_err(|e| format!("http peer read error: {e}"))?;

    let (head, resp_body) = raw
        .split_once("\r\n\r\n")
        .ok_or_else(|| "malformed HTTP response from peer".to_string())?;
    let status_line = head.lines().next().unwrap_or("");
    if !status_line.contains(" 200 ") {
        return Err(format!(
            "http peer returned {status_line:?}: {}",
            truncate_diag(resp_body, 180)
        ));
    }

    let is_chunked = head
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked");
    let clean_body = if is_chunked {
        decode_chunked_body(resp_body)
    } else {
        resp_body.to_string()
    };
    let parsed = parse_json(clean_body.trim())?;
    extract_http_reply(&parsed)
}

pub(super) fn read_sse_stream<R: BufRead, F: FnMut(&str)>(
    mut reader: R,
    mut on_delta: F,
) -> Result<String, String> {
    let mut full = String::new();
    let mut in_think = false;
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("http peer stream read error: {e}"))?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        let Some(data) = trimmed.strip_prefix("data:") else {
            continue;
        };
        let payload = data.trim();
        if payload.is_empty() {
            continue;
        }
        if payload == "[DONE]" {
            break;
        }
        let Ok(parsed) = parse_json(payload) else {
            continue;
        };
        let (content, reasoning) = extract_sse_delta(&parsed);
        if let Some(r) = reasoning {
            if !in_think {
                in_think = true;
                full.push_str("<think>\n");
                on_delta("<think>\n");
            }
            full.push_str(r);
            on_delta(r);
        }
        if let Some(c) = content {
            if in_think {
                in_think = false;
                full.push_str("\n</think>\n\n");
                on_delta("\n</think>\n\n");
            }
            full.push_str(c);
            on_delta(c);
        }
    }
    if in_think {
        full.push_str("\n</think>");
        on_delta("\n</think>");
    }
    if full.trim().is_empty() {
        return Err("http peer stream returned empty content".to_string());
    }
    Ok(full)
}

pub(super) fn call_http_peer_streaming<F>(
    peer: &PeerConfig,
    prompt: &str,
    think: bool,
    opts: HttpChatOptions,
    mut on_delta: F,
) -> Result<String, String>
where
    F: FnMut(&str),
{
    let stream = send_http_chat_request(peer, prompt, true, think, opts)?;
    let mut reader = BufReader::new(stream);
    let mut head = String::new();
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("http peer header read error: {e}"))?;
        if n == 0 {
            return Err("malformed HTTP response from peer".to_string());
        }
        if line == "\r\n" || line == "\n" {
            break;
        }
        head.push_str(&line);
    }
    let status_line = head.lines().next().unwrap_or("");
    let lower_head = head.to_ascii_lowercase();
    let is_chunked = lower_head.contains("transfer-encoding: chunked");
    let is_sse = lower_head.contains("text/event-stream");

    if !status_line.contains(" 200 ") {
        let mut err_body = String::new();
        let _ = reader.read_to_string(&mut err_body);
        return Err(format!(
            "http peer returned {status_line:?}: {}",
            truncate_diag(&err_body, 180)
        ));
    }

    if !is_sse {
        let mut body = String::new();
        if is_chunked {
            ChunkedReader::new(reader)
                .read_to_string(&mut body)
                .map_err(|e| format!("http peer chunked read error: {e}"))?;
        } else {
            reader
                .read_to_string(&mut body)
                .map_err(|e| format!("http peer read error: {e}"))?;
        }
        let parsed = parse_json(body.trim())?;
        let reply = extract_http_reply(&parsed)?;
        on_delta(&reply);
        return Ok(reply);
    }

    if is_chunked {
        let chunked = BufReader::new(ChunkedReader::new(reader));
        read_sse_stream(chunked, on_delta)
    } else {
        read_sse_stream(reader, on_delta)
    }
}
