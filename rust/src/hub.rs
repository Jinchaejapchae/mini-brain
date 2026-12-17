//! Zero-dependency, zero-API-key multi-agent peer hub & capability-based task handoff.
//!
//! Connects MiniBrain to any user-configured local agent channels (`cli` tools already
//! signed in such as Claude Code / Codex CLI / Gemini CLI / Ollama, `mcp` stdio servers,
//! or local OpenAI/A2A `http` endpoints), delegates subtasks with conversation context,
//! and fails over seamlessly to the next capable peer or local MiniBrain if a peer is
//! offline or rate-limited.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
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
    pub max_tokens: usize, // for Http (default: 2048 so 8B reasoning models do not truncate)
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

/// Ordered fallback capabilities consulted when no enabled peer directly advertises `cap`
/// (nor `"all"` / empty capabilities). `general`-only peers are excluded so tiny local models
/// are not asked to emit plan JSON or perform code reviews.
pub fn capability_fallbacks(cap: &str) -> &'static [&'static str] {
    match cap.trim().to_ascii_lowercase().as_str() {
        "planning" | "review" => &["deep-reasoning", "code"],
        _ => &[],
    }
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
                .unwrap_or(120);
            let max_tokens = po
                .get("max_tokens")
                .and_then(JsonVal::as_f64)
                .map(|v| (v.max(1.0) as usize).min(16384))
                .unwrap_or(2048);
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
                max_tokens,
                allow_remote,
            });
        }
        Ok(Self { peers })
    }

    /// Generate a ready-to-use zero-API-key `minibrain.peers.json` detecting installed local CLIs,
    /// probing local Ollama (`127.0.0.1:11434/api/tags`), and probing local fine-tuned MLX server
    /// (`127.0.0.1:11435/v1/models`).
    pub fn discover_template_json() -> String {
        let ollama_ok = command_on_path("ollama");
        let installed = if ollama_ok {
            probe_local_ollama_models()
        } else {
            Vec::new()
        };
        let mlx_model = probe_local_mlx_model();
        Self::discover_template_json_with_local(&installed, ollama_ok, mlx_model.as_deref())
    }

    /// Deterministic template builder parameterized by installed Ollama model tags.
    pub fn discover_template_json_with_ollama(installed: &[String], ollama_ok: bool) -> String {
        Self::discover_template_json_with_local(installed, ollama_ok, None)
    }

    /// Deterministic template builder parameterized by installed Ollama tags and optional local MLX peer.
    pub fn discover_template_json_with_local(
        installed: &[String],
        ollama_ok: bool,
        mlx_model: Option<&str>,
    ) -> String {
        let claude_ok = command_on_path("claude");
        let antigravity_ok = command_on_path("agy");
        let codex_ok = command_on_path("codex");
        let gemini_ok = command_on_path("gemini")
            && (std::env::var_os("GEMINI_API_KEY").is_some()
                || std::env::var_os("GOOGLE_CLOUD_PROJECT").is_some());

        let ollama_model =
            select_best_ollama_model(installed).unwrap_or_else(|| "qwen3:8b".to_string());
        let strong = is_strong_local_model(&ollama_model);
        let ollama_caps = if strong {
            "[\"general\", \"fast-local\", \"writing\", \"code\"]"
        } else {
            "[\"general\", \"fast-local\"]"
        };
        let ollama_max_tok = if strong { 2048 } else { 1024 };
        let ollama_timeout = if strong { 120 } else { 90 };

        let mlx_block = mlx_model
            .map(str::trim)
            .filter(|m| !m.is_empty())
            .map(|m| {
                format!(
                    ",\n    {{\n      \"name\": \"my-mlx\",\n      \"kind\": \"http\",\n      \"url\": \"http://127.0.0.1:11435/v1/chat/completions\",\n      \"model\": \"{}\",\n      \"capabilities\": [\"general\", \"fast-local\", \"writing\", \"code\", \"personal\"],\n      \"priority\": 72,\n      \"max_tokens\": 4096,\n      \"timeout_sec\": 180,\n      \"enabled\": true\n    }}",
                    json_escape(m)
                )
            })
            .unwrap_or_default();

        let reasoner_block = select_ollama_reasoner_model(installed)
            .filter(|m| !m.eq_ignore_ascii_case(&ollama_model))
            .map(|rm| {
                format!(
                    ",\n    {{\n      \"name\": \"ollama-reason\",\n      \"kind\": \"http\",\n      \"url\": \"http://127.0.0.1:11434/v1/chat/completions\",\n      \"model\": \"{}\",\n      \"capabilities\": [\"deep-reasoning\", \"planning\", \"review\", \"code\", \"general\"],\n      \"priority\": 65,\n      \"max_tokens\": 4096,\n      \"timeout_sec\": 180,\n      \"enabled\": {ollama_ok}\n    }}",
                    json_escape(&rm)
                )
            })
            .unwrap_or_default();

        format!(
            "{{\n  \"peers\": [\n    {{\n      \"name\": \"claude\",\n      \"kind\": \"cli\",\n      \"command\": \"claude\",\n      \"args\": [\"-p\", \"--output-format\", \"text\"],\n      \"prompt_mode\": \"stdin\",\n      \"capabilities\": [\"code\", \"deep-reasoning\", \"planning\", \"review\", \"writing\"],\n      \"priority\": 90,\n      \"enabled\": {claude_ok}\n    }},\n    {{\n      \"name\": \"antigravity\",\n      \"kind\": \"cli\",\n      \"command\": \"agy\",\n      \"args\": [\"--output-format\", \"text\", \"-p\"],\n      \"prompt_mode\": \"arg\",\n      \"capabilities\": [\"research\", \"deep-reasoning\", \"planning\", \"review\", \"code\", \"general\"],\n      \"priority\": 88,\n      \"enabled\": {antigravity_ok}\n    }},\n    {{\n      \"name\": \"codex\",\n      \"kind\": \"cli\",\n      \"command\": \"codex\",\n      \"args\": [\"exec\", \"--skip-git-repo-check\"],\n      \"prompt_mode\": \"arg\",\n      \"capabilities\": [\"code\", \"refactor\", \"review\"],\n      \"priority\": 85,\n      \"enabled\": {codex_ok}\n    }},\n    {{\n      \"name\": \"gemini\",\n      \"kind\": \"cli\",\n      \"command\": \"gemini\",\n      \"args\": [\"-p\"],\n      \"prompt_mode\": \"arg\",\n      \"capabilities\": [\"research\", \"deep-reasoning\", \"planning\", \"review\", \"general\"],\n      \"priority\": 80,\n      \"enabled\": {gemini_ok}\n    }}{mlx_block},\n    {{\n      \"name\": \"ollama\",\n      \"kind\": \"http\",\n      \"url\": \"http://127.0.0.1:11434/v1/chat/completions\",\n      \"model\": \"{}\",\n      \"capabilities\": {ollama_caps},\n      \"priority\": 60,\n      \"max_tokens\": {ollama_max_tok},\n      \"timeout_sec\": {ollama_timeout},\n      \"enabled\": {ollama_ok}\n    }}{reasoner_block}\n  ]\n}}",
            json_escape(&ollama_model)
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
    /// enabled peers sorted by descending priority. When no enabled peer directly advertises
    /// `planning` or `review` (nor `"all"` / empty capabilities), falls back to
    /// [`capability_fallbacks`] (`deep-reasoning` -> `code`) so existing configs keep routing
    /// to specialist peers instead of falling straight back to the tiny local model.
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

        let is_direct = |p: &PeerConfig| {
            p.capabilities.is_empty() || p.capabilities.iter().any(|c| c == &cap || c == "all")
        };
        let any_direct = self.peers.iter().any(|p| p.enabled && is_direct(p));

        let mut matched: Vec<&PeerConfig> = self
            .peers
            .iter()
            .filter(|p| p.enabled && !out.iter().any(|x| x.name == p.name) && is_direct(p))
            .collect();
        matched.sort_by(|a, b| {
            b.priority
                .cmp(&a.priority)
                .then_with(|| a.name.cmp(&b.name))
        });
        out.extend(matched);

        if !any_direct {
            for &fb in capability_fallbacks(&cap) {
                let mut fb_matched: Vec<&PeerConfig> = self
                    .peers
                    .iter()
                    .filter(|p| {
                        p.enabled
                            && !out.iter().any(|x| x.name == p.name)
                            && p.capabilities.iter().any(|c| c == fb)
                    })
                    .collect();
                fb_matched.sort_by(|a, b| {
                    b.priority
                        .cmp(&a.priority)
                        .then_with(|| a.name.cmp(&b.name))
                });
                out.extend(fb_matched);
            }
        }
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
        self.dispatch_with_fallback_streaming(packet, None, false, |_| {}, |r, _| local_fallback(r))
    }

    /// Streaming variant of `dispatch_with_fallback`: emits proactive handoff status notices
    /// (`HandoffStreamEvent::Status`) before delegating and incremental text chunks
    /// (`HandoffStreamEvent::Delta`) as soon as HTTP peers stream tokens.
    pub fn dispatch_with_fallback_streaming<S, F>(
        &self,
        packet: &HandoffPacket,
        think_override: Option<bool>,
        stream_http: bool,
        mut on_event: S,
        mut local_fallback: F,
    ) -> Result<HandoffResult, String>
    where
        S: FnMut(HandoffStreamEvent<'_>),
        F: FnMut(&str, &mut S) -> Result<String, String>,
    {
        let (cap, candidates) = self.select_candidates(packet);
        let rendered = packet.render_prompt();
        let mut attempts: Vec<HandoffAttempt> = Vec::new();

        for peer in candidates {
            let prev_failed = attempts.last().filter(|a| !a.ok).map(|a| a.peer.as_str());
            let notice = format_handoff_notice(&peer.name, &cap, prev_failed);
            on_event(HandoffStreamEvent::Status(&notice));

            let think = think_override.unwrap_or_else(|| peer_default_think(peer));
            let res = match peer.kind {
                PeerKind::Cli => {
                    let r = call_cli_peer(peer, &rendered);
                    if let Ok(ref txt) = r {
                        on_event(HandoffStreamEvent::Delta(txt));
                    }
                    r
                }
                PeerKind::Mcp => {
                    let r = call_mcp_peer(peer, &rendered);
                    if let Ok(ref txt) = r {
                        on_event(HandoffStreamEvent::Delta(txt));
                    }
                    r
                }
                PeerKind::Http => {
                    if stream_http {
                        call_http_peer_streaming(peer, &rendered, think, |chunk| {
                            on_event(HandoffStreamEvent::Delta(chunk));
                        })
                    } else {
                        let r = call_http_peer(peer, &rendered, think);
                        if let Ok(ref txt) = r {
                            on_event(HandoffStreamEvent::Delta(txt));
                        }
                        r
                    }
                }
            };
            match res {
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

        let prev_failed = attempts.last().filter(|a| !a.ok).map(|a| a.peer.as_str());
        let local_notice = format_handoff_notice("local-minibrain", &cap, prev_failed);
        on_event(HandoffStreamEvent::Status(&local_notice));
        let reply = local_fallback(&rendered, &mut on_event)?;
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

/// Live events emitted during streaming peer handoff.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HandoffStreamEvent<'a> {
    Status(&'a str),
    Delta(&'a str),
}

/// Build a concise, transparent Korean notice telling the user which specialist agent
/// MiniBrain is pulling in (or failing over to) before execution begins.
pub fn format_handoff_notice(
    peer_name: &str,
    capability: &str,
    failed_peer: Option<&str>,
) -> String {
    if let Some(prev) = failed_peer {
        if peer_name == "local-minibrain" {
            return format!(
                "🔄 [MiniBrain] @{prev} 연결이 어려워 내장 로컬 MiniBrain으로 자동 전환해 이어서 처리하겠습니다."
            );
        }
        return format!(
            "🔄 [MiniBrain] @{prev} 연결이 어려워 @{peer_name} 에이전트로 자동 전환해 이어서 처리하겠습니다."
        );
    }
    if peer_name == "local-minibrain" {
        return "⚡ [MiniBrain] 내장 로컬 MiniBrain($0)이 바로 처리하겠습니다.".to_string();
    }
    match capability {
        "deep-reasoning" => format!(
            "🤝 [MiniBrain] 깊은 추론·분석이 필요한 작업이라 @{peer_name} 에이전트를 당겨서 처리하겠습니다."
        ),
        "code" | "refactor" => format!(
            "🤝 [MiniBrain] 코드·개발 작업으로 판단되어 @{peer_name} 에이전트를 당겨서 처리하겠습니다."
        ),
        "research" => format!(
            "🤝 [MiniBrain] 조사·리서치가 필요한 작업이라 @{peer_name} 에이전트를 당겨서 확인하겠습니다."
        ),
        "planning" => format!(
            "🤝 [MiniBrain] 작업 계획 수립이 필요한 작업이라 @{peer_name} 에이전트를 당겨서 진행하겠습니다."
        ),
        "review" => format!(
            "🤝 [MiniBrain] 결과 검토가 필요한 작업이라 @{peer_name} 에이전트에게 리뷰를 맡기겠습니다."
        ),
        "writing" => format!(
            "🤝 [MiniBrain] 문서·작성 작업이라 @{peer_name} 에이전트를 당겨서 정리하겠습니다."
        ),
        _ => format!(
            "⚡ [MiniBrain] 빠른 응답을 위해 @{peer_name} 에이전트를 연결해 처리하겠습니다."
        ),
    }
}

/// Default thinking policy for HTTP peers: dedicated reasoning peers (e.g. `ollama-reason`,
/// `deepseek-r1`, or peers advertising `deep-reasoning`) keep thinking ON; general fast peers
/// (`ollama`, `my-mlx`) default to fast no-think mode for 3-6x lower latency.
pub fn peer_default_think(peer: &PeerConfig) -> bool {
    let lower_name = peer.name.to_ascii_lowercase();
    let lower_model = peer.model.to_ascii_lowercase();
    lower_name.contains("reason")
        || lower_model.contains("deepseek-r1")
        || lower_model.contains("qwq")
        || peer.capabilities.iter().any(|c| c == "deep-reasoning")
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

fn probe_loopback_http_get(port: u16, path: &str) -> Option<String> {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(200)).ok()?;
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

fn probe_local_ollama_models() -> Vec<String> {
    probe_loopback_http_get(11434, "/api/tags")
        .map(|body| parse_ollama_tags_json(&body))
        .unwrap_or_default()
}

fn probe_local_mlx_model() -> Option<String> {
    let body = probe_loopback_http_get(11435, "/v1/models")?;
    parse_openai_models_json(&body).into_iter().next()
}

/// Build a concise system instruction ensuring the peer replies in the exact same language
/// as the user's message (Korean, Japanese, Chinese, or any other language).
pub fn language_instruction_for(prompt: &str) -> &'static str {
    let has_hangul = prompt
        .chars()
        .any(|c| ('\u{AC00}'..='\u{D7A3}').contains(&c) || ('\u{3131}'..='\u{318E}').contains(&c));
    if has_hangul {
        return "Reply clearly in Korean (한국어로 명확하고 자연스럽게 답하세요).";
    }
    let has_kana = prompt
        .chars()
        .any(|c| ('\u{3040}'..='\u{30FF}').contains(&c));
    if has_kana {
        return "Reply clearly in Japanese (日本語で明確かつ自然に答えてください).";
    }
    let has_cjk = prompt
        .chars()
        .any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c));
    if has_cjk {
        return "Reply clearly in Chinese (请用中文清晰自然地回答).";
    }
    "Reply clearly in the exact same language as the user's message."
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

/// Build OpenAI-compatible `/v1/chat/completions` JSON request body for a local HTTP peer.
/// When `think == false`, emits `"reasoning_effort":"none"` (Ollama `/v1` API),
/// `"chat_template_kwargs":{"enable_thinking":false}` (MLX/vLLM), and Qwen3 `/no_think`
/// soft marker so local 4B-8B models answer 3-6x faster without hidden reasoning monologues.
pub fn build_http_chat_body(peer: &PeerConfig, prompt: &str, stream: bool, think: bool) -> String {
    let model_field = if peer.model.is_empty() {
        String::new()
    } else {
        format!("\"model\":\"{}\",", json_escape(&peer.model))
    };
    let lower_model = peer.model.to_ascii_lowercase();
    let lang_sys = language_instruction_for(prompt);
    let sys_content = if !think && lower_model.contains("qwen3") {
        format!("{lang_sys} /no_think")
    } else {
        lang_sys.to_string()
    };
    let messages_json = format!(
        "[{{\"role\":\"system\",\"content\":\"{}\"}},{{\"role\":\"user\",\"content\":\"{}\"}}]",
        json_escape(&sys_content),
        json_escape(prompt)
    );
    let max_tokens = peer.max_tokens.max(1);
    let think_fields = if think {
        String::new()
    } else {
        ",\"reasoning_effort\":\"none\",\"chat_template_kwargs\":{\"enable_thinking\":false}"
            .to_string()
    };
    format!(
        "{{{model_field}\"messages\":{messages_json},\"stream\":{stream},\"temperature\":0.7,\"max_tokens\":{max_tokens}{think_fields}}}"
    )
}

/// Incremental HTTP/1.1 `Transfer-Encoding: chunked` decoder wrapping any `BufRead`.
struct ChunkedReader<R: BufRead> {
    inner: R,
    remaining: usize,
    done: bool,
}

impl<R: BufRead> ChunkedReader<R> {
    fn new(inner: R) -> Self {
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

fn send_http_chat_request(
    peer: &PeerConfig,
    prompt: &str,
    stream_req: bool,
    think: bool,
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
    let timeout = Duration::from_secs(peer.timeout_sec);
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));

    let body = build_http_chat_body(peer, prompt, stream_req, think);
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

fn call_http_peer(peer: &PeerConfig, prompt: &str, think: bool) -> Result<String, String> {
    let mut stream = send_http_chat_request(peer, prompt, false, think)?;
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

fn read_sse_stream<R: BufRead, F: FnMut(&str)>(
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

fn call_http_peer_streaming<F>(
    peer: &PeerConfig,
    prompt: &str,
    think: bool,
    mut on_delta: F,
) -> Result<String, String>
where
    F: FnMut(&str),
{
    let stream = send_http_chat_request(peer, prompt, true, think)?;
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

    #[cfg(unix)]
    #[test]
    fn cli_peer_that_ignores_stdin_still_succeeds() {
        // The peer prints its answer and exits without reading stdin. With a prompt larger than
        // a pipe buffer the write always hits a closed pipe; that must not count as a failure.
        let hub = PeerHub::from_json(
            r#"{"peers":[{"name":"no-read","kind":"cli","command":"sh","args":["-c","printf '[1]'"],"prompt_mode":"stdin","capabilities":["planning"],"priority":90,"enabled":true}]}"#,
        )
        .unwrap();
        let prompt = "x".repeat(1 << 20);
        assert_eq!(call_cli_peer(&hub.peers[0], &prompt).unwrap(), "[1]");
    }

    #[cfg(unix)]
    #[test]
    fn cli_peer_large_output_before_reading_stdin_does_not_deadlock() {
        // Writes 256 KiB to stdout before consuming stdin: with the prompt written on the calling
        // thread first, both pipes would fill and the call would hang.
        let hub = PeerHub::from_json(
            r#"{"peers":[{"name":"chatty","kind":"cli","command":"sh","args":["-c","head -c 262144 /dev/zero | tr '\\0' a; wc -c >/dev/null"],"prompt_mode":"stdin","capabilities":["general"],"priority":90,"enabled":true}]}"#,
        )
        .unwrap();
        let prompt = "y".repeat(1 << 20);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(call_cli_peer(&hub.peers[0], &prompt));
        });
        let out = rx
            .recv_timeout(Duration::from_secs(20))
            .expect("call_cli_peer deadlocked on full pipes")
            .unwrap();
        assert_eq!(out.len(), 262_144);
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
        assert!(hub.peers.len() >= 5);
        assert!(hub
            .peers
            .iter()
            .any(|p| p.name == "antigravity" && p.command == "agy"));
        let ollama = hub.peers.iter().find(|p| p.name == "ollama").unwrap();
        assert!(ollama.max_tokens >= 1024);
    }

    #[test]
    fn ollama_tags_parsing_and_model_selection() {
        let raw =
            r#"{"models":[{"name":"qwen2.5:3b"},{"name":"deepseek-r1:8b"},{"name":"qwen3:8b"}]}"#;
        let tags = parse_ollama_tags_json(raw);
        assert_eq!(tags, vec!["qwen2.5:3b", "deepseek-r1:8b", "qwen3:8b"]);
        assert_eq!(select_best_ollama_model(&tags).as_deref(), Some("qwen3:8b"));
        assert_eq!(
            select_ollama_reasoner_model(&tags).as_deref(),
            Some("deepseek-r1:8b")
        );
        assert!(is_strong_local_model("qwen3:8b"));
        assert!(is_strong_local_model("qwen2.5:7b"));
        assert!(!is_strong_local_model("qwen2.5:3b"));

        let tpl = PeerHub::discover_template_json_with_ollama(&tags, true);
        let hub = PeerHub::from_json(&tpl).unwrap();
        assert_eq!(hub.peers.len(), 6);
        let ollama = hub.peers.iter().find(|p| p.name == "ollama").unwrap();
        assert_eq!(ollama.model, "qwen3:8b");
        assert_eq!(ollama.max_tokens, 2048);
        assert!(ollama.capabilities.iter().any(|c| c == "code"));
        let reasoner = hub
            .peers
            .iter()
            .find(|p| p.name == "ollama-reason")
            .unwrap();
        assert_eq!(reasoner.model, "deepseek-r1:8b");
        assert_eq!(reasoner.max_tokens, 4096);
        assert!(reasoner.capabilities.iter().any(|c| c == "deep-reasoning"));
    }

    #[test]
    fn extract_http_reply_combines_reasoning_and_content() {
        let j = parse_json(
            r#"{"choices":[{"message":{"reasoning":"step 1 -> 2","content":"최종 답은 42입니다."}}]}"#,
        )
        .unwrap();
        let reply = extract_http_reply(&j).unwrap();
        assert!(reply.contains("<think>\nstep 1 -> 2\n</think>"));
        assert!(reply.contains("최종 답은 42입니다."));

        let inline =
            parse_json(r#"{"choices":[{"message":{"content":"<think>내부 추론</think>\n결과"}}]}"#)
                .unwrap();
        assert_eq!(
            extract_http_reply(&inline).unwrap(),
            "<think>내부 추론</think>\n결과"
        );
    }

    #[test]
    fn parse_openai_models_and_discover_my_mlx_peer() {
        let raw = r#"{"object":"list","data":[{"id":"runs/MiniBrain-Qwen3.5-4B-MLX"}]}"#;
        let ids = parse_openai_models_json(raw);
        assert_eq!(ids, vec!["runs/MiniBrain-Qwen3.5-4B-MLX"]);

        let tpl = PeerHub::discover_template_json_with_local(
            &["qwen3:8b".to_string()],
            true,
            ids.first().map(String::as_str),
        );
        let hub = PeerHub::from_json(&tpl).unwrap();
        let mlx = hub.peers.iter().find(|p| p.name == "my-mlx").unwrap();
        let ollama = hub.peers.iter().find(|p| p.name == "ollama").unwrap();
        assert_eq!(mlx.model, "runs/MiniBrain-Qwen3.5-4B-MLX");
        assert_eq!(mlx.url, "http://127.0.0.1:11435/v1/chat/completions");
        assert!(mlx.enabled);
        assert!(mlx.priority > ollama.priority);
        assert!(mlx.capabilities.iter().any(|c| c == "personal"));
    }

    #[test]
    fn fast_nothink_body_and_peer_default_think() {
        let tpl = PeerHub::discover_template_json_with_local(
            &["qwen3:8b".to_string(), "deepseek-r1:8b".to_string()],
            true,
            Some("runs/MiniBrain-Qwen3.5-4B-MLX"),
        );
        let hub = PeerHub::from_json(&tpl).unwrap();
        let ollama = hub.peers.iter().find(|p| p.name == "ollama").unwrap();
        let mlx = hub.peers.iter().find(|p| p.name == "my-mlx").unwrap();
        let reasoner = hub
            .peers
            .iter()
            .find(|p| p.name == "ollama-reason")
            .unwrap();

        assert!(!peer_default_think(ollama));
        assert!(!peer_default_think(mlx));
        assert!(peer_default_think(reasoner));

        let fast_body = build_http_chat_body(ollama, "안녕", true, false);
        assert!(fast_body.contains("\"stream\":true"));
        assert!(fast_body.contains("\"reasoning_effort\":\"none\""));
        assert!(fast_body.contains("\"enable_thinking\":false"));
        assert!(fast_body.contains("/no_think"));

        let think_body = build_http_chat_body(ollama, "리만 가설", true, true);
        assert!(!think_body.contains("reasoning_effort"));
        assert!(!think_body.contains("/no_think"));
    }

    #[test]
    fn chunked_sse_streaming_with_reasoning_and_content() {
        let sse = concat!(
            "data: {\"choices\":[{\"delta\":{\"reasoning\":\"생각1 \"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"reasoning\":\"생각2\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"최종 \"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"답변\"}}]}\n\n",
            "data: [DONE]\n\n"
        );
        // Split SSE payload across arbitrary small HTTP chunks (mid-JSON boundaries).
        let bytes = sse.as_bytes();
        let mut chunked = Vec::new();
        for part in bytes.chunks(17) {
            chunked.extend_from_slice(format!("{:x}\r\n", part.len()).as_bytes());
            chunked.extend_from_slice(part);
            chunked.extend_from_slice(b"\r\n");
        }
        chunked.extend_from_slice(b"0\r\n\r\n");

        let reader = BufReader::new(ChunkedReader::new(std::io::Cursor::new(chunked)));
        let mut streamed = String::new();
        let full = read_sse_stream(reader, |d| streamed.push_str(d)).unwrap();
        assert_eq!(full, "<think>\n생각1 생각2\n</think>\n\n최종 답변");
        assert_eq!(streamed, full);
    }

    #[test]
    fn handoff_notice_covers_delegation_and_failover() {
        let n1 = format_handoff_notice("claude", "deep-reasoning", None);
        assert!(n1.contains("@claude") && n1.contains("당겨서"));
        let n2 = format_handoff_notice("ollama", "general", None);
        assert!(n2.contains("@ollama") && n2.contains("빠른 응답"));
        let n3 = format_handoff_notice("ollama-reason", "deep-reasoning", Some("claude"));
        assert!(
            n3.contains("@claude") && n3.contains("@ollama-reason") && n3.contains("자동 전환")
        );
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

    #[test]
    fn planning_and_review_routing_template_and_fallbacks() {
        let tpl = PeerHub::discover_template_json_with_local(
            &["qwen3:8b".to_string(), "deepseek-r1:14b".to_string()],
            false,
            None,
        );
        let tpl_hub = PeerHub::from_json(&tpl).unwrap();
        let caps_of = |name: &str| -> Vec<String> {
            tpl_hub
                .peers
                .iter()
                .find(|p| p.name == name)
                .map(|p| p.capabilities.clone())
                .unwrap_or_default()
        };
        for name in ["claude", "antigravity", "gemini", "ollama-reason"] {
            let caps = caps_of(name);
            assert!(
                caps.iter().any(|c| c == "planning"),
                "{name} missing planning: {caps:?}"
            );
            assert!(
                caps.iter().any(|c| c == "review"),
                "{name} missing review: {caps:?}"
            );
        }
        assert!(caps_of("codex").iter().any(|c| c == "review"));

        let legacy = PeerHub::from_json(
            r#"{"peers":[
                {"name":"gen","kind":"cli","command":"echo","capabilities":["general"],"priority":95,"enabled":true},
                {"name":"coder","kind":"cli","command":"echo","capabilities":["code"],"priority":70,"enabled":true},
                {"name":"reasoner","kind":"cli","command":"echo","capabilities":["deep-reasoning"],"priority":60,"enabled":true}
            ]}"#,
        )
        .unwrap();
        let names = |hub: &PeerHub, cap: &str| -> Vec<String> {
            let pkt = HandoffPacket {
                task: "work".to_string(),
                context_summary: String::new(),
                requested_peer: None,
                target_capability: Some(cap.to_string()),
                source_agent: "test".to_string(),
            };
            hub.select_candidates(&pkt)
                .1
                .into_iter()
                .map(|p| p.name.clone())
                .collect()
        };
        assert_eq!(names(&legacy, "planning"), vec!["reasoner", "coder"]);
        assert_eq!(names(&legacy, "review"), vec!["reasoner", "coder"]);
        assert!(names(&legacy, "research").is_empty());

        let dedicated = PeerHub::from_json(
            r#"{"peers":[
                {"name":"coder","kind":"cli","command":"echo","capabilities":["code"],"priority":90,"enabled":true},
                {"name":"reasoner","kind":"cli","command":"echo","capabilities":["deep-reasoning"],"priority":80,"enabled":true},
                {"name":"planner","kind":"cli","command":"echo","capabilities":["planning"],"priority":10,"enabled":true}
            ]}"#,
        )
        .unwrap();
        assert_eq!(names(&dedicated, "planning"), vec!["planner"]);
        assert_eq!(names(&dedicated, "review"), vec!["reasoner", "coder"]);

        let pn = format_handoff_notice("claude", "planning", None);
        assert!(pn.contains("@claude") && pn.contains("계획"));
        let rn = format_handoff_notice("codex", "review", None);
        assert!(rn.contains("@codex") && rn.contains("검토"));
    }
}
