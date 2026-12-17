//! Zero-dependency, zero-API-key multi-agent peer hub & capability-based task handoff.
//!
//! Connects MiniBrain to any user-configured local agent channels (`cli` tools already
//! signed in such as Claude Code / Codex CLI / Gemini CLI / Ollama, `mcp` stdio servers,
//! or local OpenAI/A2A `http` endpoints), delegates subtasks with conversation context,
//! and fails over seamlessly to the next capable peer or local MiniBrain if a peer is
//! offline or rate-limited.

use std::fs;
use std::path::Path;

use crate::chat::ChatMessage;
use crate::server::{json_escape, parse_json, JsonVal};

#[cfg(test)]
mod tests;
mod transport;

pub use transport::{
    build_http_chat_body, extract_http_reply, extract_sse_delta, is_strong_local_model,
    language_instruction_for, parse_ollama_tags_json, parse_openai_models_json,
    select_best_mlx_model, select_best_ollama_model, select_ollama_reasoner_model,
};
use transport::{
    call_cli_peer, call_http_peer, call_http_peer_streaming, call_mcp_peer, probe_local_mlx_model,
    probe_local_ollama_models, HttpChatOptions,
};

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
    if lower.contains("write")
        || lower.contains("draft")
        || lower.contains("email")
        || lower.contains("essay")
        || lower.contains("summarize")
        || lower.contains("summary")
        || lower.contains("translate")
        || lower.contains("proofread")
        || task.contains("작성")
        || task.contains("초안")
        || task.contains("요약")
        || task.contains("번역")
        || task.contains("교정")
        || task.contains("이메일")
        || task.contains("메일")
        || task.contains("공지")
        || task.contains("문서화")
        || task.contains("글쓰기")
    {
        return "writing";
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

/// Ordered fallback capabilities appended after direct `cap` matches (for runtime failover,
/// or as primary candidates when no enabled peer directly advertises `cap`, `"all"`, or empty
/// capabilities). `general`-only peers are excluded so tiny local models are not asked to
/// emit plan JSON or perform code reviews.
pub fn capability_fallbacks(cap: &str) -> &'static [&'static str] {
    match cap.trim().to_ascii_lowercase().as_str() {
        "planning" | "review" => &["deep-reasoning", "code", "personal"],
        "code" => &["personal"],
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
        let (installed, mlx_model) = std::thread::scope(|s| {
            let ollama_handle = ollama_ok.then(|| s.spawn(probe_local_ollama_models));
            let mlx_handle = s.spawn(probe_local_mlx_model);
            let installed = ollama_handle
                .and_then(|h| h.join().ok())
                .unwrap_or_default();
            let mlx_model = mlx_handle.join().ok().flatten();
            (installed, mlx_model)
        });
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
        let qwen3_board = is_qwen3_model(&ollama_model);
        let ollama_caps = if qwen3_board {
            "[\"general\", \"fast-local\", \"writing\", \"code\", \"planning\", \"review\"]"
        } else if strong {
            "[\"general\", \"fast-local\", \"writing\", \"code\"]"
        } else {
            "[\"general\", \"fast-local\"]"
        };
        let ollama_priority = if qwen3_board { 68 } else { 60 };
        let ollama_max_tok = if strong { 2048 } else { 1024 };
        let ollama_timeout = if strong { 120 } else { 90 };
        let mlx_caps = if ollama_ok && !installed.is_empty() && strong {
            "[\"general\", \"fast-local\", \"writing\", \"personal\"]"
        } else {
            "[\"general\", \"fast-local\", \"writing\", \"code\", \"personal\"]"
        };

        let mlx_block = mlx_model
            .map(str::trim)
            .filter(|m| !m.is_empty())
            .map(|m| {
                format!(
                    ",\n    {{\n      \"name\": \"my-mlx\",\n      \"kind\": \"http\",\n      \"url\": \"http://127.0.0.1:11435/v1/chat/completions\",\n      \"model\": \"{}\",\n      \"capabilities\": {mlx_caps},\n      \"priority\": 66,\n      \"max_tokens\": 4096,\n      \"timeout_sec\": 180,\n      \"enabled\": true\n    }}",
                    json_escape(m)
                )
            })
            .unwrap_or_default();

        let reasoner_caps = if qwen3_board {
            "[\"deep-reasoning\", \"code\", \"general\"]"
        } else {
            "[\"deep-reasoning\", \"planning\", \"review\", \"code\", \"general\"]"
        };
        let reasoner_block = select_ollama_reasoner_model(installed)
            .filter(|m| !m.eq_ignore_ascii_case(&ollama_model))
            .map(|rm| {
                format!(
                    ",\n    {{\n      \"name\": \"ollama-reason\",\n      \"kind\": \"http\",\n      \"url\": \"http://127.0.0.1:11434/v1/chat/completions\",\n      \"model\": \"{}\",\n      \"capabilities\": {reasoner_caps},\n      \"priority\": 65,\n      \"max_tokens\": 4096,\n      \"timeout_sec\": 180,\n      \"enabled\": {ollama_ok}\n    }}",
                    json_escape(&rm)
                )
            })
            .unwrap_or_default();

        format!(
            "{{\n  \"peers\": [\n    {{\n      \"name\": \"claude\",\n      \"kind\": \"cli\",\n      \"command\": \"claude\",\n      \"args\": [\"-p\", \"--output-format\", \"text\"],\n      \"prompt_mode\": \"stdin\",\n      \"capabilities\": [\"code\", \"deep-reasoning\", \"planning\", \"review\", \"writing\"],\n      \"priority\": 90,\n      \"enabled\": {claude_ok}\n    }},\n    {{\n      \"name\": \"antigravity\",\n      \"kind\": \"cli\",\n      \"command\": \"agy\",\n      \"args\": [\"--output-format\", \"text\", \"-p\"],\n      \"prompt_mode\": \"arg\",\n      \"capabilities\": [\"research\", \"deep-reasoning\", \"planning\", \"review\", \"code\", \"general\"],\n      \"priority\": 88,\n      \"enabled\": {antigravity_ok}\n    }},\n    {{\n      \"name\": \"codex\",\n      \"kind\": \"cli\",\n      \"command\": \"codex\",\n      \"args\": [\"exec\", \"--skip-git-repo-check\"],\n      \"prompt_mode\": \"arg\",\n      \"capabilities\": [\"code\", \"refactor\", \"review\"],\n      \"priority\": 85,\n      \"enabled\": {codex_ok}\n    }},\n    {{\n      \"name\": \"gemini\",\n      \"kind\": \"cli\",\n      \"command\": \"gemini\",\n      \"args\": [\"-p\"],\n      \"prompt_mode\": \"arg\",\n      \"capabilities\": [\"research\", \"deep-reasoning\", \"planning\", \"review\", \"general\"],\n      \"priority\": 80,\n      \"enabled\": {gemini_ok}\n    }}{mlx_block},\n    {{\n      \"name\": \"ollama\",\n      \"kind\": \"http\",\n      \"url\": \"http://127.0.0.1:11434/v1/chat/completions\",\n      \"model\": \"{}\",\n      \"capabilities\": {ollama_caps},\n      \"priority\": {ollama_priority},\n      \"max_tokens\": {ollama_max_tok},\n      \"timeout_sec\": {ollama_timeout},\n      \"enabled\": {ollama_ok}\n    }}{reasoner_block}\n  ]\n}}",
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
    /// enabled peers sorted by descending priority, followed by [`capability_fallbacks`] tiers
    /// (`deep-reasoning` -> `code` -> `personal` for `planning`/`review`, `personal` for `code`,
    /// each tier sorted by priority).
    /// Keeping fallback peers behind direct matches lets direct specialists run first while still
    /// failing over to fallback specialists at runtime instead of dropping straight to the tiny
    /// local model.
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

            let think =
                think_override.unwrap_or_else(|| peer_default_think_for_capability(peer, &cap));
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
                    let http_opts = HttpChatOptions::for_capability(&cap, think);
                    if stream_http {
                        call_http_peer_streaming(peer, &rendered, think, http_opts, |chunk| {
                            on_event(HandoffStreamEvent::Delta(chunk));
                        })
                    } else {
                        let r = call_http_peer(peer, &rendered, think, http_opts);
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

fn is_qwen3_model(model: &str) -> bool {
    model.to_ascii_lowercase().starts_with("qwen3")
}

/// Thinking policy scoped to a resolved capability: `qwen3` defaults to fast no-think for
/// everyday tasks, but enables low-effort thinking on `review` so it catches subtle errors.
fn peer_default_think_for_capability(peer: &PeerConfig, capability: &str) -> bool {
    peer_default_think(peer)
        || (capability.trim().eq_ignore_ascii_case("review") && is_qwen3_model(&peer.model))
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
