//! Zero-dependency, zero-API-key multi-agent peer hub & capability-based task handoff.
//!
//! Connects MiniBrain to any user-configured local agent channels (`cli` tools already
//! signed in such as Claude Code / Codex CLI / Gemini CLI / Ollama, `mcp` stdio servers,
//! or local OpenAI/A2A `http` endpoints), delegates subtasks with conversation context,
//! and fails over seamlessly to the next capable peer or local MiniBrain if a peer is
//! offline or rate-limited.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Duration;

use crate::chat::ChatMessage;
use crate::server::{is_loopback_host, json_escape, parse_json, JsonVal};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PeerKind {
    Cli,
    Mcp,
    Http,
}

impl PeerKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cli => "cli",
            Self::Mcp => "mcp",
            Self::Http => "http",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "cli" => Ok(Self::Cli),
            "mcp" => Ok(Self::Mcp),
            "http" | "a2a" => Ok(Self::Http),
            other => Err(format!(
                "unsupported peer kind {other:?} (expected 'cli', 'mcp', or 'http')"
            )),
        }
    }
}

#[derive(Debug, Clone)]
pub struct PeerConfig {
    pub name: String,
    pub kind: PeerKind,
    pub capabilities: Vec<String>,
    pub priority: i32,
    pub enabled: bool,
    pub command: String,
    pub args: Vec<String>,
    pub prompt_mode: String, // "stdin" or "arg" (for Cli)
    pub url: String,         // for Http
    pub model: String,       // optional model name for Http (e.g. Ollama/LM Studio)
    pub tool_name: String,   // for Mcp (default: "minibrain_chat")
    pub timeout_sec: u64,
    pub allow_remote: bool,
}

#[derive(Debug, Clone)]
pub struct HandoffPacket {
    pub task: String,
    pub context_summary: String,
    pub requested_peer: Option<String>,
    pub target_capability: Option<String>,
    pub source_agent: String,
}

impl HandoffPacket {
    pub fn render_prompt(&self) -> String {
        if self.context_summary.trim().is_empty() {
            self.task.clone()
        } else {
            format!(
                "[Handoff from {}]\nContext:\n{}\n\nTask:\n{}",
                self.source_agent,
                self.context_summary.trim(),
                self.task.trim()
            )
        }
    }
}

#[derive(Debug, Clone)]
pub struct HandoffAttempt {
    pub peer: String,
    pub ok: bool,
    pub detail: String,
}

#[derive(Debug, Clone)]
pub struct HandoffResult {
    pub reply: String,
    pub handled_by: String,
    pub capability: String,
    pub fallback_used: bool,
    pub attempts: Vec<HandoffAttempt>,
}

#[derive(Debug, Clone, Default)]
pub struct PeerHub {
    pub peers: Vec<PeerConfig>,
}

/// Summarize the most recent turns of a conversation so a delegated peer gets full
/// continuity without blowing up context length.
pub fn summarize_history(messages: &[ChatMessage], max_turns: usize, max_chars: usize) -> String {
    let start = messages.len().saturating_sub(max_turns);
    let mut out = String::new();
    for m in &messages[start..] {
        if m.role == "system" {
            continue;
        }
        let line = format!("{}: {}\n", m.role, m.content.trim());
        if out.len() + line.len() > max_chars && !out.is_empty() {
            break;
        }
        out.push_str(&line);
    }
    out.trim().to_string()
}

/// Lightweight deterministic capability classifier when the caller does not specify one.
pub fn infer_capability(task: &str) -> &'static str {
    let lower = task.to_ascii_lowercase();
    if lower.contains("code")
        || lower.contains("rust")
        || lower.contains("python")
        || lower.contains("bug")
        || lower.contains("refactor")
        || task.contains("코드")
        || task.contains("버그")
        || task.contains("구현")
        || task.contains("리팩")
    {
        return "code";
    }
    if lower.contains("search")
        || lower.contains("research")
        || lower.contains("latest")
        || task.contains("검색")
        || task.contains("조사")
        || task.contains("최신")
    {
        return "research";
    }
    if lower.contains("prove")
        || lower.contains("proof")
        || lower.contains("design")
        || lower.contains("architect")
        || lower.contains("hypothesis")
        || lower.contains("conjecture")
        || lower.contains("theorem")
        || lower.contains("riemann")
        || lower.contains("zeta")
        || lower.contains("equation")
        || lower.contains("calculus")
        || lower.contains("quantum")
        || lower.contains("physics")
        || lower.contains("relativity")
        || lower.contains("algorithm")
        || lower.contains("paradox")
        || lower.contains("philosophy")
        || lower.contains("theory")
        || task.contains("설계")
        || task.contains("분석")
        || task.contains("추론")
        || task.contains("증명")
        || task.contains("가설")
        || task.contains("정리")
        || task.contains("리만")
        || task.contains("제타")
        || task.contains("방정식")
        || task.contains("미적분")
        || task.contains("수학")
        || task.contains("양자")
        || task.contains("물리")
        || task.contains("상대성")
        || task.contains("알고리즘")
        || task.contains("역설")
        || task.contains("철학")
        || task.contains("이론")
        || task.contains("논문")
    {
        return "deep-reasoning";
    }
    "general"
}

/// Parse `@peer_name rest of message` syntax from interactive chat or web UI input.
pub fn parse_at_mention(input: &str) -> Option<(String, String)> {
    let trimmed = input.trim();
    let rest = trimmed.strip_prefix('@')?;
    let mut parts = rest.splitn(2, char::is_whitespace);
    let peer = parts.next()?.trim();
    let task = parts.next()?.trim();
    if peer.is_empty() || task.is_empty() {
        return None;
    }
    Some((peer.to_string(), task.to_string()))
}

fn command_on_path(cmd: &str) -> bool {
    let Some(path_var) = std::env::var_os("PATH") else {
        return false;
    };
    let exts: Vec<&str> = if cfg!(windows) {
        vec!["", ".exe", ".cmd", ".bat"]
    } else {
        vec![""]
    };
    for dir in std::env::split_paths(&path_var) {
        for ext in &exts {
            let candidate = dir.join(format!("{cmd}{ext}"));
            if candidate.is_file() {
                return true;
            }
        }
    }
    false
}

impl PeerHub {
    pub fn empty() -> Self {
        Self { peers: Vec::new() }
    }

    pub fn from_file(path: &Path) -> Result<Self, String> {
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("failed reading peers file {}: {e}", path.display()))?;
        Self::from_json(&raw)
    }

    pub fn from_json(json_str: &str) -> Result<Self, String> {
        let root = parse_json(json_str)?;
        let obj = root
            .as_obj()
            .ok_or_else(|| "peers config root must be a JSON object".to_string())?;
        let arr = obj
            .get("peers")
            .and_then(JsonVal::as_arr)
            .ok_or_else(|| "peers config must contain a 'peers' array".to_string())?;

        let mut peers = Vec::with_capacity(arr.len());
        for item in arr {
            let po = item
                .as_obj()
                .ok_or_else(|| "each peer entry must be a JSON object".to_string())?;
            let name = po
                .get("name")
                .and_then(JsonVal::as_str)
                .ok_or_else(|| "peer entry missing 'name'".to_string())?
                .trim()
                .to_string();
            if name.is_empty() {
                return Err("peer 'name' must not be empty".to_string());
            }
            let kind_str = po
                .get("kind")
                .and_then(JsonVal::as_str)
                .ok_or_else(|| format!("peer {name:?} missing 'kind'"))?;
            let kind = PeerKind::parse(kind_str)?;
            let capabilities = po
                .get("capabilities")
                .and_then(JsonVal::as_arr)
                .map(|a| {
                    a.iter()
                        .filter_map(JsonVal::as_str)
                        .map(|s| s.trim().to_ascii_lowercase())
                        .filter(|s| !s.is_empty())
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default();
            let priority = po
                .get("priority")
                .and_then(JsonVal::as_f64)
                .map(|v| v as i32)
                .unwrap_or(50);
            let enabled = po.get("enabled").and_then(JsonVal::as_bool).unwrap_or(true);
            let command = po
                .get("command")
                .and_then(JsonVal::as_str)
                .unwrap_or("")
                .to_string();
            let args = po
                .get("args")
                .and_then(JsonVal::as_arr)
                .map(|a| {
                    a.iter()
                        .filter_map(JsonVal::as_str)
                        .map(str::to_string)
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default();
            let prompt_mode = po
                .get("prompt_mode")
                .and_then(JsonVal::as_str)
                .unwrap_or("stdin")
                .to_ascii_lowercase();
            let url = po
                .get("url")
                .and_then(JsonVal::as_str)
                .unwrap_or("")
                .to_string();
            let model = po
                .get("model")
                .and_then(JsonVal::as_str)
                .unwrap_or("")
                .to_string();
            let tool_name = po
                .get("tool_name")
                .and_then(JsonVal::as_str)
                .unwrap_or("minibrain_chat")
                .to_string();
            let timeout_sec = po
                .get("timeout_sec")
                .and_then(JsonVal::as_f64)
                .map(|v| (v.max(1.0) as u64).min(600))
                .unwrap_or(60);
            let allow_remote = po
                .get("allow_remote")
                .and_then(JsonVal::as_bool)
                .unwrap_or(false);

            match kind {
                PeerKind::Cli | PeerKind::Mcp if command.is_empty() => {
                    return Err(format!("peer {name:?} ({kind_str}) requires 'command'"));
                }
                PeerKind::Http if url.is_empty() => {
                    return Err(format!("peer {name:?} (http) requires 'url'"));
                }
                _ => {}
            }

            peers.push(PeerConfig {
                name,
                kind,
                capabilities,
                priority,
                enabled,
                command,
                args,
                prompt_mode,
                url,
                model,
                tool_name,
                timeout_sec,
                allow_remote,
            });
        }
        Ok(Self { peers })
    }

    /// Generate a ready-to-use zero-API-key `minibrain.peers.json` detecting installed local CLIs.
    pub fn discover_template_json() -> String {
        let claude_ok = command_on_path("claude");
        let antigravity_ok = command_on_path("agy");
        let codex_ok = command_on_path("codex");
        let gemini_ok = command_on_path("gemini")
            && (std::env::var_os("GEMINI_API_KEY").is_some()
                || std::env::var_os("GOOGLE_CLOUD_PROJECT").is_some());
        let ollama_ok = command_on_path("ollama");

        format!(
            "{{\n  \"peers\": [\n    {{\n      \"name\": \"claude\",\n      \"kind\": \"cli\",\n      \"command\": \"claude\",\n      \"args\": [\"-p\", \"--output-format\", \"text\"],\n      \"prompt_mode\": \"stdin\",\n      \"capabilities\": [\"code\", \"deep-reasoning\", \"writing\"],\n      \"priority\": 90,\n      \"enabled\": {claude_ok}\n    }},\n    {{\n      \"name\": \"antigravity\",\n      \"kind\": \"cli\",\n      \"command\": \"agy\",\n      \"args\": [\"--output-format\", \"text\", \"-p\"],\n      \"prompt_mode\": \"arg\",\n      \"capabilities\": [\"research\", \"deep-reasoning\", \"code\", \"general\"],\n      \"priority\": 88,\n      \"enabled\": {antigravity_ok}\n    }},\n    {{\n      \"name\": \"codex\",\n      \"kind\": \"cli\",\n      \"command\": \"codex\",\n      \"args\": [\"exec\", \"--skip-git-repo-check\"],\n      \"prompt_mode\": \"arg\",\n      \"capabilities\": [\"code\", \"refactor\"],\n      \"priority\": 85,\n      \"enabled\": {codex_ok}\n    }},\n    {{\n      \"name\": \"gemini\",\n      \"kind\": \"cli\",\n      \"command\": \"gemini\",\n      \"args\": [\"-p\"],\n      \"prompt_mode\": \"arg\",\n      \"capabilities\": [\"research\", \"deep-reasoning\", \"general\"],\n      \"priority\": 80,\n      \"enabled\": {gemini_ok}\n    }},\n    {{\n      \"name\": \"ollama\",\n      \"kind\": \"http\",\n      \"url\": \"http://127.0.0.1:11434/v1/chat/completions\",\n      \"model\": \"qwen2.5:3b\",\n      \"capabilities\": [\"general\", \"fast-local\"],\n      \"priority\": 60,\n      \"enabled\": {ollama_ok}\n    }}\n  ]\n}}"
        )
    }

    pub fn to_summary_json(&self) -> String {
        let mut items = Vec::with_capacity(self.peers.len());
        for p in &self.peers {
            let caps: Vec<String> = p
                .capabilities
                .iter()
                .map(|c| format!("\"{}\"", json_escape(c)))
                .collect();
            items.push(format!(
                "{{\"name\":\"{}\",\"kind\":\"{}\",\"capabilities\":[{}],\"priority\":{},\"enabled\":{}}}",
                json_escape(&p.name),
                p.kind.as_str(),
                caps.join(","),
                p.priority,
                p.enabled
            ));
        }
        format!("{{\"peers\":[{}]}}", items.join(","))
    }

    /// Order candidate peers for a handoff packet: explicit peer first, then capability-matched
    /// enabled peers sorted by descending priority.
    pub fn select_candidates(&self, packet: &HandoffPacket) -> (String, Vec<&PeerConfig>) {
        let cap = packet
            .target_capability
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_ascii_lowercase)
            .unwrap_or_else(|| infer_capability(&packet.task).to_string());

        let mut out: Vec<&PeerConfig> = Vec::new();
        if let Some(ref req_name) = packet.requested_peer {
            for p in &self.peers {
                if p.enabled && p.name.eq_ignore_ascii_case(req_name) {
                    out.push(p);
                }
            }
        }

        let mut matched: Vec<&PeerConfig> = self
            .peers
            .iter()
            .filter(|p| {
                p.enabled
                    && !out.iter().any(|x| x.name == p.name)
                    && (p.capabilities.is_empty()
                        || p.capabilities.iter().any(|c| c == &cap || c == "all"))
            })
            .collect();
        matched.sort_by(|a, b| {
            b.priority
                .cmp(&a.priority)
                .then_with(|| a.name.cmp(&b.name))
        });
        out.extend(matched);
        (cap, out)
    }

    /// Try candidate peers in priority order; if all peers fail (or none match), seamlessly
    /// fall back to `local_fallback` so the user's workflow never breaks.
    pub fn dispatch_with_fallback<F>(
        &self,
        packet: &HandoffPacket,
        mut local_fallback: F,
    ) -> Result<HandoffResult, String>
    where
        F: FnMut(&str) -> Result<String, String>,
    {
        let (cap, candidates) = self.select_candidates(packet);
        let rendered = packet.render_prompt();
        let mut attempts = Vec::new();

        for peer in candidates {
            match call_peer(peer, &rendered) {
                Ok(reply) => {
                    let fallback_used = !attempts.is_empty();
                    attempts.push(HandoffAttempt {
                        peer: peer.name.clone(),
                        ok: true,
                        detail: "ok".to_string(),
                    });
                    return Ok(HandoffResult {
                        reply,
                        handled_by: peer.name.clone(),
                        capability: cap,
                        fallback_used,
                        attempts,
                    });
                }
                Err(err) => {
                    attempts.push(HandoffAttempt {
                        peer: peer.name.clone(),
                        ok: false,
                        detail: err,
                    });
                }
            }
        }

        let reply = local_fallback(&rendered)?;
        let fallback_used = !attempts.is_empty();
        attempts.push(HandoffAttempt {
            peer: "local-minibrain".to_string(),
            ok: true,
            detail: "ok".to_string(),
        });
        Ok(HandoffResult {
            reply,
            handled_by: "local-minibrain".to_string(),
            capability: cap,
            fallback_used,
            attempts,
        })
    }
}

fn call_peer(peer: &PeerConfig, prompt: &str) -> Result<String, String> {
    match peer.kind {
        PeerKind::Cli => call_cli_peer(peer, prompt),
        PeerKind::Mcp => call_mcp_peer(peer, prompt),
        PeerKind::Http => call_http_peer(peer, prompt),
    }
}

fn truncate_diag(s: &str, max_chars: usize) -> String {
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

fn call_cli_peer(peer: &PeerConfig, prompt: &str) -> Result<String, String> {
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

    if peer.prompt_mode != "arg" {
        if let Some(mut stdin) = child.stdin.take() {
            stdin
                .write_all(prompt.as_bytes())
                .map_err(|e| format!("failed writing stdin to {:?}: {e}", peer.name))?;
        }
    }

    let output = child
        .wait_with_output()
        .map_err(|e| format!("failed waiting for {:?}: {e}", peer.name))?;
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

fn call_mcp_peer(peer: &PeerConfig, prompt: &str) -> Result<String, String> {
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

fn parse_http_url(url: &str) -> Result<(String, u16, String), String> {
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

fn decode_chunked_body(raw: &str) -> String {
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

/// Build a concise system instruction ensuring the peer replies in the exact same language
/// as the user's message (Korean, Japanese, Chinese, or any other language).
pub fn language_instruction_for(prompt: &str) -> &'static str {
    let has_hangul = prompt
        .chars()
        .any(|c| ('\u{AC00}'..='\u{D7A3}').contains(&c) || ('\u{3131}'..='\u{318E}').contains(&c));
    if has_hangul {
        return "Reply concisely in Korean only (한국어로만 간결하고 자연스럽게 답하세요).";
    }
    let has_kana = prompt
        .chars()
        .any(|c| ('\u{3040}'..='\u{30FF}').contains(&c));
    if has_kana {
        return "Reply concisely in Japanese only (日本語のみで簡潔に答えてください).";
    }
    let has_cjk = prompt
        .chars()
        .any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c));
    if has_cjk {
        return "Reply concisely in Chinese only (请仅用中文简洁回答).";
    }
    "Reply concisely in the exact same language as the user's message."
}

fn call_http_peer(peer: &PeerConfig, prompt: &str) -> Result<String, String> {
    let (host, port, path) = parse_http_url(&peer.url)?;
    if !peer.allow_remote && !is_loopback_host(&host) {
        return Err(format!(
            "refusing non-loopback http peer {host:?} without allow_remote=true"
        ));
    }
    let addr = format!("{host}:{port}");
    let mut stream = TcpStream::connect(&addr)
        .map_err(|e| format!("failed connecting to http peer {addr}: {e}"))?;
    let timeout = Duration::from_secs(peer.timeout_sec);
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));

    let model_field = if peer.model.is_empty() {
        String::new()
    } else {
        format!("\"model\":\"{}\",", json_escape(&peer.model))
    };
    let lang_sys = language_instruction_for(prompt);
    let messages_json = format!(
        "[{{\"role\":\"system\",\"content\":\"{}\"}},{{\"role\":\"user\",\"content\":\"{}\"}}]",
        json_escape(lang_sys),
        json_escape(prompt)
    );
    let body = format!(
        "{{{model_field}\"messages\":{messages_json},\"stream\":false,\"temperature\":0.7,\"max_tokens\":256}}"
    );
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
    let obj = parsed
        .as_obj()
        .ok_or_else(|| "http peer JSON response not an object".to_string())?;
    if let Some(choices) = obj.get("choices").and_then(JsonVal::as_arr) {
        if let Some(first) = choices.first().and_then(JsonVal::as_obj) {
            if let Some(content) = first
                .get("message")
                .and_then(JsonVal::as_obj)
                .and_then(|m| m.get("content"))
                .and_then(JsonVal::as_str)
            {
                return Ok(content.to_string());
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

pub fn format_handoff_result_json(res: &HandoffResult) -> String {
    let attempts_json: Vec<String> = res
        .attempts
        .iter()
        .map(|a| {
            format!(
                "{{\"peer\":\"{}\",\"ok\":{},\"detail\":\"{}\"}}",
                json_escape(&a.peer),
                a.ok,
                json_escape(&a.detail)
            )
        })
        .collect();
    format!(
        "{{\"reply\":\"{}\",\"handled_by\":\"{}\",\"capability\":\"{}\",\"fallback_used\":{},\"attempts\":[{}]}}",
        json_escape(&res.reply),
        json_escape(&res.handled_by),
        json_escape(&res.capability),
        res.fallback_used,
        attempts_json.join(",")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn infer_capability_and_at_mention() {
        assert_eq!(infer_capability("Rust 코드 버그 고쳐줘"), "code");
        assert_eq!(infer_capability("최신 논문 검색해줘"), "research");
        assert_eq!(infer_capability("아키텍처 설계 분석해줘"), "deep-reasoning");
        assert_eq!(infer_capability("안녕 반가워"), "general");

        assert_eq!(
            parse_at_mention("@claude 이 함수 리팩토링해줘"),
            Some(("claude".to_string(), "이 함수 리팩토링해줘".to_string()))
        );
        assert_eq!(parse_at_mention("hello world"), None);
    }

    #[test]
    fn peer_hub_routing_priority_and_failover_to_local() {
        let cfg = r#"{
          "peers": [
            {"name":"broken-primary","kind":"cli","command":"__nonexistent_minibrain_peer_bin__","capabilities":["code"],"priority":100,"enabled":true},
            {"name":"disabled-peer","kind":"cli","command":"echo","capabilities":["code"],"priority":200,"enabled":false},
            {"name":"remote-blocked","kind":"http","url":"http://example.com:8080/v1/chat/completions","capabilities":["code"],"priority":90,"enabled":true}
          ]
        }"#;
        let hub = PeerHub::from_json(cfg).unwrap();
        let pkt = HandoffPacket {
            task: "Rust 코드 검토해줘".to_string(),
            context_summary: "user: 이전 맥락".to_string(),
            requested_peer: None,
            target_capability: None,
            source_agent: "minibrain".to_string(),
        };
        let res = hub
            .dispatch_with_fallback(&pkt, |rendered| {
                assert!(rendered.contains("이전 맥락"));
                Ok("local-ok".to_string())
            })
            .unwrap();
        assert_eq!(res.handled_by, "local-minibrain");
        assert_eq!(res.reply, "local-ok");
        assert!(res.fallback_used);
        assert_eq!(res.capability, "code");
        // broken-primary failed -> remote-blocked refused -> local-minibrain succeeded
        assert_eq!(res.attempts.len(), 3);
        assert!(!res.attempts[0].ok);
        assert!(!res.attempts[1].ok);
        assert!(res.attempts[2].ok);
    }

    #[test]
    fn discover_template_is_valid_peer_hub_json() {
        let tpl = PeerHub::discover_template_json();
        let hub = PeerHub::from_json(&tpl).unwrap();
        assert_eq!(hub.peers.len(), 5);
        assert!(hub
            .peers
            .iter()
            .any(|p| p.name == "antigravity" && p.command == "agy"));
    }

    #[test]
    fn language_instruction_matches_prompt_language() {
        assert!(language_instruction_for("하이").contains("Korean"));
        assert!(language_instruction_for("ㅋㅋㅋ").contains("Korean"));
        assert!(language_instruction_for("こんにちは").contains("Japanese"));
        assert!(language_instruction_for("你好").contains("Chinese"));
        assert!(language_instruction_for("Hello, how are you?").contains("exact same language"));
        assert!(language_instruction_for("Bonjour").contains("exact same language"));
    }
}
