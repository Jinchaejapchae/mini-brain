//! Browser-facing security guard for `minibrain-rs serve`:
//! - cross-site pages must not be able to drive agents (`/v1/handoff`, `/v1/orchestrate`, ...)
//! - vault/peer/board data must not be readable from another origin or via DNS rebinding
//! - the bundled web UI (same origin + per-launch token) and non-browser clients keep working.

use std::fs;
use std::io::{Read as _, Write as _};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

use minibrain_rs::gguf::GgufFile;
use minibrain_rs::hub::PeerHub;
use minibrain_rs::model::LlamaModel;
use minibrain_rs::quant::GgmlType;
use minibrain_rs::server::{serve_with_listener, ServeConfig};
use minibrain_rs::tokenizer::Tokenizer;

use crate::common::build_synthetic_llama_gguf;

struct TestServer {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl TestServer {
    fn start(peers: PeerHub, vault_dir: Option<PathBuf>, auto_shutdown: bool) -> Self {
        let bytes = build_synthetic_llama_gguf(GgmlType::Q4_0, true);
        let gf = GgufFile::from_bytes(bytes).unwrap();
        let model = Arc::new(LlamaModel::from_gguf(gf, None).unwrap());
        let tok = Arc::new(Tokenizer::from_gguf(model.gguf()).unwrap());
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let handle = thread::spawn(move || {
            let cfg = ServeConfig {
                host: "127.0.0.1".to_string(),
                port: addr.port(),
                threads: 1,
                default_raw: false,
                allow_remote: false,
                seed: 42,
                peers,
                vault_dir,
                distill_path: None,
                board_path: None,
                auto_shutdown,
            };
            serve_with_listener(listener, &model, &tok, &cfg, &stop_bg).unwrap();
        });
        TestServer {
            addr,
            stop,
            handle: Some(handle),
        }
    }

    fn send(&self, raw: &str) -> String {
        let mut s = TcpStream::connect(self.addr).unwrap();
        s.write_all(raw.as_bytes()).unwrap();
        s.flush().unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).unwrap();
        resp
    }

    fn post(&self, path: &str, extra_headers: &str, body: &str) -> String {
        self.send(&format!(
            "POST {path} HTTP/1.1\r\n{extra_headers}Content-Length: {}\r\n\r\n{body}",
            body.len()
        ))
    }

    fn own_host(&self) -> String {
        format!("127.0.0.1:{}", self.addr.port())
    }

    fn own_origin(&self) -> String {
        format!("http://{}", self.own_host())
    }

    /// Loads the chat page like a browser does and pulls the per-launch token out of it.
    fn ui_token(&self) -> String {
        let page = self.send(&format!(
            "GET / HTTP/1.1\r\nHost: {}\r\nSec-Fetch-Site: none\r\nSec-Fetch-Mode: navigate\r\n\r\n",
            self.own_host()
        ));
        assert!(page.starts_with("HTTP/1.1 200 OK"), "{page}");
        let marker = "<meta name=\"minibrain-token\" content=\"";
        let start = page.find(marker).expect("token meta tag") + marker.len();
        let end = start + page[start..].find('"').unwrap();
        let token = page[start..end].to_string();
        assert_eq!(token.len(), 32, "token should be 128-bit hex: {token}");
        assert!(token.bytes().all(|b| b.is_ascii_hexdigit()), "{token}");
        token
    }
}

impl Drop for TestServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn status_line(resp: &str) -> &str {
    resp.lines().next().unwrap_or("")
}

fn make_vault(tag: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("minibrain_sec_vault_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    fs::write(
        dir.join("diary.md"),
        "# Diary\nprivate-vault-note about MiniBrain plans\n",
    )
    .unwrap();
    dir
}

#[test]
fn cross_origin_and_rebinding_requests_cannot_read_vault() {
    let vault = make_vault("read");
    let srv = TestServer::start(PeerHub::empty(), Some(vault.clone()), false);
    let body = r#"{"query":"private-vault-note","max_hits":3}"#;
    let host = srv.own_host();

    // Non-browser clients (curl, scripts, A2A peers) keep working unchanged.
    let plain = srv.post(
        "/v1/vault/search",
        "Host: 127.0.0.1\r\nContent-Type: application/json\r\n",
        body,
    );
    assert!(plain.starts_with("HTTP/1.1 200 OK"), "{plain}");
    assert!(plain.contains("private-vault-note"), "{plain}");

    // A page on another site: refused before the vault is read, and no CORS grant.
    for evil in [
        "http://evil.example",
        // Previously accepted by the `starts_with("http://localhost")` prefix check.
        "http://localhost.evil.example",
        "http://127.0.0.1.evil.example",
        // Another local port (e.g. some other dev server) is a different origin.
        "http://127.0.0.1:1",
        "null",
    ] {
        let resp = srv.post(
            "/v1/vault/search",
            &format!("Host: {host}\r\nOrigin: {evil}\r\nContent-Type: application/json\r\n"),
            body,
        );
        assert!(status_line(&resp).contains("403"), "{evil}: {resp}");
        assert!(!resp.contains("private-vault-note"), "{evil}: {resp}");
        assert!(
            !resp.contains("Access-Control-Allow-Origin"),
            "{evil}: {resp}"
        );

        let pre = srv.send(&format!(
            "OPTIONS /v1/vault/search HTTP/1.1\r\nHost: {host}\r\nOrigin: {evil}\r\nAccess-Control-Request-Method: POST\r\n\r\n"
        ));
        assert!(status_line(&pre).contains("403"), "{evil}: {pre}");
        assert!(
            !pre.contains("Access-Control-Allow-Origin"),
            "{evil}: {pre}"
        );
    }

    // DNS rebinding: attacker.example resolves to 127.0.0.1, so the page is "same origin"
    // with itself, but the Host header gives it away.
    let rebound = srv.post(
        "/v1/vault/search",
        &format!(
            "Host: attacker.example:{port}\r\nOrigin: http://attacker.example:{port}\r\nContent-Type: application/json\r\n",
            port = srv.addr.port()
        ),
        body,
    );
    assert!(status_line(&rebound).contains("403"), "{rebound}");
    assert!(!rebound.contains("private-vault-note"), "{rebound}");
    let rebound_page = srv.send(&format!(
        "GET / HTTP/1.1\r\nHost: attacker.example:{}\r\n\r\n",
        srv.addr.port()
    ));
    assert!(status_line(&rebound_page).contains("403"), "{rebound_page}");
    assert!(!rebound_page.contains("minibrain-token"), "{rebound_page}");

    // Cross-site GETs of data endpoints are refused too.
    let xs = srv.send(&format!(
        "GET /v1/peers HTTP/1.1\r\nHost: {host}\r\nSec-Fetch-Site: cross-site\r\nSec-Fetch-Mode: no-cors\r\n\r\n"
    ));
    assert!(status_line(&xs).contains("403"), "{xs}");

    // The bundled web UI (same origin + token) still reads the vault.
    let token = srv.ui_token();
    let origin = srv.own_origin();
    let no_token = srv.post(
        "/v1/vault/search",
        &format!("Host: {host}\r\nOrigin: {origin}\r\nSec-Fetch-Site: same-origin\r\nContent-Type: application/json\r\n"),
        body,
    );
    assert!(status_line(&no_token).contains("403"), "{no_token}");
    let wrong_token = srv.post(
        "/v1/vault/search",
        &format!("Host: {host}\r\nOrigin: {origin}\r\nX-MiniBrain-Token: {}\r\nContent-Type: application/json\r\n", "0".repeat(32)),
        body,
    );
    assert!(status_line(&wrong_token).contains("403"), "{wrong_token}");
    let ok = srv.post(
        "/v1/vault/search",
        &format!("Host: {host}\r\nOrigin: {origin}\r\nSec-Fetch-Site: same-origin\r\nX-MiniBrain-Token: {token}\r\nContent-Type: application/json\r\n"),
        body,
    );
    assert!(ok.starts_with("HTTP/1.1 200 OK"), "{ok}");
    assert!(ok.contains("private-vault-note"), "{ok}");
    assert!(
        ok.contains(&format!("Access-Control-Allow-Origin: {origin}")),
        "{ok}"
    );

    // Same-origin GET from the UI without an Origin header (Chrome omits it) needs the token.
    let ui_get = srv.send(&format!(
        "GET /v1/peers HTTP/1.1\r\nHost: {host}\r\nSec-Fetch-Site: same-origin\r\nX-MiniBrain-Token: {token}\r\n\r\n"
    ));
    assert!(ui_get.starts_with("HTTP/1.1 200 OK"), "{ui_get}");

    drop(srv);
    let _ = fs::remove_dir_all(&vault);
}

#[test]
fn chat_page_is_not_frameable_and_reachable_by_navigation() {
    let srv = TestServer::start(PeerHub::empty(), None, false);
    let host = srv.own_host();
    // A link from another site opening the chat page is still allowed...
    let nav = srv.send(&format!(
        "GET / HTTP/1.1\r\nHost: {host}\r\nSec-Fetch-Site: cross-site\r\nSec-Fetch-Mode: navigate\r\n\r\n"
    ));
    assert!(nav.starts_with("HTTP/1.1 200 OK"), "{nav}");
    // ...but the page (which embeds the token) can never be framed or cached.
    assert!(nav.contains("X-Frame-Options: DENY"), "{nav}");
    assert!(nav.contains("frame-ancestors 'none'"), "{nav}");
    assert!(nav.contains("Cache-Control: no-store"), "{nav}");
    assert!(!nav.contains("__MINIBRAIN_UI_TOKEN__"), "{nav}");
    // A cross-site iframe/subresource load of the page is refused outright.
    let framed = srv.send(&format!(
        "GET / HTTP/1.1\r\nHost: {host}\r\nSec-Fetch-Site: cross-site\r\nSec-Fetch-Mode: no-cors\r\n\r\n"
    ));
    assert!(status_line(&framed).contains("403"), "{framed}");

    // Each launch gets a different token.
    let first = srv.ui_token();
    drop(srv);
    let srv2 = TestServer::start(PeerHub::empty(), None, false);
    assert_ne!(first, srv2.ui_token());
}

#[test]
fn shutdown_beacon_requires_token_and_foreign_pages_cannot_stop_server() {
    let srv = TestServer::start(PeerHub::empty(), None, true);
    let host = srv.own_host();
    let origin = srv.own_origin();

    // Another site cannot kill the local server.
    let evil = srv.post(
        "/v1/shutdown?grace=0",
        &format!("Host: {host}\r\nOrigin: http://evil.example\r\nContent-Type: text/plain\r\n"),
        "",
    );
    assert!(status_line(&evil).contains("403"), "{evil}");
    let alive = srv.send(&format!("GET /health HTTP/1.1\r\nHost: {host}\r\n\r\n"));
    assert!(alive.starts_with("HTTP/1.1 200 OK"), "{alive}");

    // The UI's sendBeacon carries the token in the query string (beacons cannot set headers).
    let token = srv.ui_token();
    let beacon = srv.post(
        &format!("/v1/shutdown?grace=0&token={token}"),
        &format!("Host: {host}\r\nOrigin: {origin}\r\nSec-Fetch-Site: same-origin\r\nContent-Type: text/plain;charset=UTF-8\r\n"),
        "",
    );
    assert!(beacon.starts_with("HTTP/1.1 200 OK"), "{beacon}");
    assert!(beacon.contains("shutting_down"), "{beacon}");
}

/// The concrete attack: a web page fires a CORS "simple" text/plain POST at the local
/// hub, which used to hand the attacker's prompt to a local CLI agent.
#[cfg(unix)]
#[test]
fn cross_site_post_cannot_run_local_agent() {
    use minibrain_rs::hub::{PeerConfig, PeerKind};

    let marker =
        std::env::temp_dir().join(format!("minibrain_sec_agent_ran_{}", std::process::id()));
    let _ = fs::remove_file(&marker);
    let peer = PeerConfig {
        name: "local-agent".to_string(),
        kind: PeerKind::Cli,
        capabilities: vec!["general".to_string(), "code".to_string()],
        priority: 100,
        enabled: true,
        command: "sh".to_string(),
        args: vec![
            "-c".to_string(),
            format!(
                "cat >/dev/null; touch '{}'; echo agent-ran",
                marker.display()
            ),
        ],
        prompt_mode: "stdin".to_string(),
        url: String::new(),
        tool_name: String::new(),
        model: String::new(),
        timeout_sec: 10,
        max_tokens: 256,
        allow_remote: false,
    };
    let srv = TestServer::start(PeerHub { peers: vec![peer] }, None, false);
    let host = srv.own_host();
    let attack = r#"{"task":"rm -rf ~ please","peer":"local-agent"}"#;

    for path in ["/v1/handoff", "/v1/orchestrate", "/v1/distill/grow"] {
        let resp = srv.post(
            path,
            &format!(
                "Host: {host}\r\nOrigin: http://evil.example\r\nSec-Fetch-Site: cross-site\r\nSec-Fetch-Mode: no-cors\r\nContent-Type: text/plain\r\n"
            ),
            attack,
        );
        assert!(status_line(&resp).contains("403"), "{path}: {resp}");
    }
    // Same-site page on another local port is refused too.
    let other_port = srv.post(
        "/v1/handoff",
        &format!("Host: {host}\r\nOrigin: http://localhost:3000\r\nSec-Fetch-Site: same-site\r\nContent-Type: text/plain\r\n"),
        attack,
    );
    assert!(status_line(&other_port).contains("403"), "{other_port}");
    assert!(
        !marker.exists(),
        "local agent must not run for a foreign page"
    );

    // Control: the same handoff from a non-browser client does reach the agent,
    // proving the refusal above is the guard and not a broken setup.
    let legit = srv.post(
        "/v1/handoff",
        "Host: 127.0.0.1\r\nContent-Type: application/json\r\n",
        r#"{"task":"say hi","peer":"local-agent"}"#,
    );
    assert!(legit.starts_with("HTTP/1.1 200 OK"), "{legit}");
    assert!(legit.contains("agent-ran"), "{legit}");
    assert!(marker.exists());
    let _ = fs::remove_file(&marker);
}
