//! Zero-dependency local OpenAI-compatible HTTP server (`GET /`, `/health`, `/v1/models`,
//! `POST /v1/chat/completions` with non-streaming and SSE streaming) for `minibrain-rs serve`.

use std::io::Read;
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use crate::chat::InferenceSession;
use crate::cost::{ResponseCache, SavingsLedger};
use crate::distill::count_distill_records;
use crate::hub::PeerHub;
use crate::model::LlamaModel;
use crate::quant::simd_backend_name;
use crate::tokenizer::Tokenizer;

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
mod handoff;
mod http;
mod json;
mod openai;
mod vault;

use board::handle_board_request;
#[cfg(test)]
use handoff::build_force_local_messages;
use handoff::{handle_handoff, handle_orchestrate, parse_grow_target};
use http::{
    check_request_guard, cors_header, generate_ui_token, read_http_request, write_json_error,
    write_response,
};
pub use json::{json_escape, parse_json, JsonVal};
use openai::{handle_chat_completions, handle_completions};
pub use vault::search_vault_markdown;
use vault::{handle_peers_toggle, handle_vault_search};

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
    /// Random per-launch token embedded in the chat page; browser requests must echo it.
    ui_token: String,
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
    let (bind_host, allow_remote) = {
        let cfg = rt.cfg.read().unwrap_or_else(|e| e.into_inner());
        (cfg.host.clone(), cfg.allow_remote)
    };
    if let Err(why) = check_request_guard(&req, &bind_host, allow_remote, &rt.ui_token) {
        // Refused before routing: never runs agents, never touches vault/board/shutdown state.
        write_json_error(&mut stream, 403, "Forbidden", "", why.message());
        return;
    }
    let cors = cors_header(req.origin.as_deref(), req.host.as_deref());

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
            let page = render_chat_ui(&rt.ui_token);
            let headers = format!("{cors}{UI_PAGE_SECURITY_HEADERS}");
            write_response(
                &mut stream,
                200,
                "OK",
                "text/html; charset=utf-8",
                &headers,
                page.as_bytes(),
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
        ui_token: generate_ui_token(),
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
const UI_TOKEN_PLACEHOLDER: &str = "__MINIBRAIN_UI_TOKEN__";
/// The chat page carries the per-launch token, so it must never be framed by another
/// site or cached.
const UI_PAGE_SECURITY_HEADERS: &str = "Cache-Control: no-store\r\nX-Frame-Options: DENY\r\nContent-Security-Policy: frame-ancestors 'none'\r\nReferrer-Policy: no-referrer\r\nX-Content-Type-Options: nosniff\r\n";

fn render_chat_ui(token: &str) -> String {
    CHAT_UI_HTML.replacen(UI_TOKEN_PLACEHOLDER, token, 1)
}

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
