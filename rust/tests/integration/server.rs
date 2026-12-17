use std::fs;

use minibrain_rs::gguf::GgufFile;
use minibrain_rs::model::LlamaModel;
use minibrain_rs::quant::GgmlType;
use minibrain_rs::tokenizer::Tokenizer;

use crate::common::build_synthetic_llama_gguf;

#[test]
fn http_server_endpoints_and_sse_streaming() {
    use std::io::{Read as _, Write as _};
    use std::net::{TcpListener, TcpStream};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::thread;

    use minibrain_rs::hub::PeerHub;
    use minibrain_rs::server::{serve, serve_with_listener, ServeConfig};

    let bytes = build_synthetic_llama_gguf(GgmlType::Q4_0, true);
    let gf = GgufFile::from_bytes(bytes).unwrap();
    let model = Arc::new(LlamaModel::from_gguf(gf, None).unwrap());
    let tok = Arc::new(Tokenizer::from_gguf(model.gguf()).unwrap());

    // Non-loopback host must be refused without allow_remote
    let bad_cfg = ServeConfig {
        host: "0.0.0.0".to_string(),
        port: 0,
        threads: 1,
        default_raw: false,
        allow_remote: false,
        seed: 42,
        peers: PeerHub::empty(),
        vault_dir: None,
        distill_path: None,
        board_path: None,
        auto_shutdown: false,
    };
    assert!(serve(&model, &tok, &bad_cfg).is_err());

    let vault_tmp =
        std::env::temp_dir().join(format!("minibrain_rs_vault_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&vault_tmp);
    fs::create_dir_all(vault_tmp.join("01-Projects")).unwrap();
    let synthetic_secret = ["pass", "word=test-redaction-fixture"].concat();
    fs::write(
        vault_tmp.join("01-Projects/MiniBrain.md"),
        format!("# MiniBrain\nRust ARM64 NEON local inference hub.\n{synthetic_secret}\n"),
    )
    .unwrap();
    let vault_bg = vault_tmp.clone();

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);
    let model_bg = Arc::clone(&model);
    let tok_bg = Arc::clone(&tok);

    let handle = thread::spawn(move || {
        let cfg = ServeConfig {
            host: "127.0.0.1".to_string(),
            port: addr.port(),
            threads: 1,
            default_raw: false,
            allow_remote: false,
            seed: 42,
            peers: PeerHub::empty(),
            vault_dir: Some(vault_bg),
            distill_path: None,
            board_path: None,
            auto_shutdown: false,
        };
        serve_with_listener(listener, &model_bg, &tok_bg, &cfg, &stop_bg).unwrap();
    });

    let send_raw = |raw_req: &str| -> String {
        let mut s = TcpStream::connect(addr).unwrap();
        s.write_all(raw_req.as_bytes()).unwrap();
        s.flush().unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).unwrap();
        resp
    };

    let health = send_raw("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    assert!(health.starts_with("HTTP/1.1 200 OK"), "{health}");
    assert!(health.contains("\"status\":\"ok\""), "{health}");
    assert!(health.contains("\"vault_enabled\":true"), "{health}");

    let models = send_raw("GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    assert!(models.starts_with("HTTP/1.1 200 OK"), "{models}");
    assert!(models.contains("\"synthetic-test\""), "{models}");

    let model_one = send_raw("GET /v1/models/synthetic-test HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    assert!(model_one.starts_with("HTTP/1.1 200 OK"), "{model_one}");
    assert!(model_one.contains("\"synthetic-test\""), "{model_one}");

    let agent_card = send_raw("GET /.well-known/agent.json HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    assert!(agent_card.starts_with("HTTP/1.1 200 OK"), "{agent_card}");
    assert!(agent_card.contains("\"mcp_stdio\":true"), "{agent_card}");
    assert!(
        agent_card.contains("\"openai_compatible\":true"),
        "{agent_card}"
    );
    assert!(agent_card.contains("\"peer_handoff\":true"), "{agent_card}");
    assert!(agent_card.contains("\"vault_search\":true"), "{agent_card}");
    assert!(agent_card.contains("\"distill_grow\":"), "{agent_card}");

    let ui = send_raw("GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    assert!(ui.starts_with("HTTP/1.1 200 OK"), "{ui}");
    assert!(ui.contains("MiniBrain Rust Local Chat"), "{ui}");
    assert!(ui.contains("id=\"acMenu\""), "{ui}");
    assert!(ui.contains("id=\"sidebar\""), "{ui}");
    assert!(ui.contains("id=\"peersPanel\""), "{ui}");
    assert!(ui.contains("id=\"distillPanel\""), "{ui}");
    assert!(ui.contains("katex.min.js"), "{ui}");
    assert!(ui.contains("renderRichHtml"), "{ui}");
    assert!(
        ui.contains("id=\"autoRoute\" type=\"checkbox\" checked"),
        "{ui}"
    );

    let vault_body = r#"{"query":"MiniBrain NEON","max_hits":3}"#;
    let vault_req = format!(
        "POST /v1/vault/search HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        vault_body.len(),
        vault_body
    );
    let vault_resp = send_raw(&vault_req);
    assert!(vault_resp.starts_with("HTTP/1.1 200 OK"), "{vault_resp}");
    assert!(
        vault_resp.contains("01-Projects/MiniBrain.md"),
        "{vault_resp}"
    );
    assert!(vault_resp.contains("Rust ARM64 NEON"), "{vault_resp}");
    assert!(
        !vault_resp.contains("test-redaction-fixture"),
        "secret line must be redacted: {vault_resp}"
    );

    let body_cmpl = r#"{"prompt":"abc","max_tokens":4,"temperature":0}"#;
    let req_cmpl = format!(
        "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body_cmpl.len(),
        body_cmpl
    );
    let resp_cmpl = send_raw(&req_cmpl);
    assert!(resp_cmpl.starts_with("HTTP/1.1 200 OK"), "{resp_cmpl}");
    assert!(
        resp_cmpl.contains("\"object\":\"text_completion\""),
        "{resp_cmpl}"
    );

    let body_nonstream = r#"{"messages":[{"role":"user","content":"abc"}],"max_tokens":5,"temperature":0,"stream":false}"#;
    let req_nonstream = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body_nonstream.len(),
        body_nonstream
    );
    let resp_ns = send_raw(&req_nonstream);
    assert!(resp_ns.starts_with("HTTP/1.1 200 OK"), "{resp_ns}");
    assert!(
        resp_ns.contains("\"object\":\"chat.completion\""),
        "{resp_ns}"
    );
    assert!(resp_ns.contains("\"minibrain_stats\":"), "{resp_ns}");

    let body_stream = r#"{"messages":[{"role":"user","content":"abc"}],"max_tokens":5,"temperature":0,"stream":true}"#;
    let req_stream = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body_stream.len(),
        body_stream
    );
    let resp_s = send_raw(&req_stream);
    assert!(resp_s.starts_with("HTTP/1.1 200 OK"), "{resp_s}");
    assert!(resp_s.contains("text/event-stream"), "{resp_s}");
    assert!(resp_s.contains("chat.completion.chunk"), "{resp_s}");
    assert!(resp_s.contains("data: [DONE]"), "{resp_s}");

    let bad = send_raw(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 5\r\n\r\n{bad}",
    );
    assert!(bad.starts_with("HTTP/1.1 400 Bad Request"), "{bad}");

    stop.store(true, Ordering::Relaxed);
    handle.join().unwrap();
    let _ = fs::remove_dir_all(&vault_tmp);
}

#[test]
fn http_server_auto_shutdown_grace_and_reload_cancel() {
    use std::io::{Read as _, Write as _};
    use std::net::{TcpListener, TcpStream};
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;
    use std::thread;

    use minibrain_rs::hub::PeerHub;
    use minibrain_rs::server::{serve_with_listener, ServeConfig};

    let bytes = build_synthetic_llama_gguf(GgmlType::Q4_0, true);
    let gf = GgufFile::from_bytes(bytes).unwrap();
    let model = Arc::new(LlamaModel::from_gguf(gf, None).unwrap());
    let tok = Arc::new(Tokenizer::from_gguf(model.gguf()).unwrap());

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);
    let model_bg = Arc::clone(&model);
    let tok_bg = Arc::clone(&tok);

    let handle = thread::spawn(move || {
        let cfg = ServeConfig {
            host: "127.0.0.1".to_string(),
            port: addr.port(),
            threads: 1,
            default_raw: false,
            allow_remote: false,
            seed: 42,
            peers: PeerHub::empty(),
            vault_dir: None,
            distill_path: None,
            board_path: None,
            auto_shutdown: true,
        };
        serve_with_listener(listener, &model_bg, &tok_bg, &cfg, &stop_bg).unwrap();
    });

    let send_raw = |raw_req: &str| -> String {
        let mut s = TcpStream::connect(addr).unwrap();
        s.write_all(raw_req.as_bytes()).unwrap();
        s.flush().unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).unwrap();
        resp
    };

    // 1. /health advertises auto_shutdown: true
    let health = send_raw("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    assert!(health.contains("\"auto_shutdown\":true"), "{health}");

    // 2. Schedule shutdown with grace=200ms, then immediately reload (/health) to cancel it
    let sched = send_raw(
        "POST /v1/shutdown?grace=200 HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n\r\n",
    );
    assert!(sched.starts_with("HTTP/1.1 200 OK"), "{sched}");
    let reload = send_raw("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    assert!(reload.starts_with("HTTP/1.1 200 OK"), "{reload}");
    std::thread::sleep(std::time::Duration::from_millis(260));
    let still_alive = send_raw("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    assert!(still_alive.starts_with("HTTP/1.1 200 OK"), "{still_alive}");

    // 3. Schedule shutdown with grace=30ms without reload -> server exits cleanly on its own
    let bye = send_raw(
        "POST /v1/shutdown?grace=30 HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n\r\n",
    );
    assert!(bye.starts_with("HTTP/1.1 200 OK"), "{bye}");
    handle.join().unwrap();
}

#[test]
fn http_server_econ_cascade_cache_and_savings_endpoint() {
    use std::io::{Read as _, Write as _};
    use std::net::{TcpListener, TcpStream};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::thread;

    use minibrain_rs::hub::PeerHub;
    use minibrain_rs::server::{serve_with_listener, ServeConfig};

    let bytes = build_synthetic_llama_gguf(GgmlType::Q4_0, true);
    let gf = GgufFile::from_bytes(bytes).unwrap();
    let model = Arc::new(LlamaModel::from_gguf(gf, None).unwrap());
    let tok = Arc::new(Tokenizer::from_gguf(model.gguf()).unwrap());

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);
    let model_bg = Arc::clone(&model);
    let tok_bg = Arc::clone(&tok);

    let handle = thread::spawn(move || {
        let cfg = ServeConfig {
            host: "127.0.0.1".to_string(),
            port: addr.port(),
            threads: 1,
            default_raw: false,
            allow_remote: false,
            seed: 42,
            peers: PeerHub::empty(),
            vault_dir: None,
            distill_path: None,
            board_path: None,
            auto_shutdown: false,
        };
        serve_with_listener(listener, &model_bg, &tok_bg, &cfg, &stop_bg).unwrap();
    });

    let send_raw = |raw_req: &str| -> String {
        let mut s = TcpStream::connect(addr).unwrap();
        s.write_all(raw_req.as_bytes()).unwrap();
        s.flush().unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).unwrap();
        resp
    };

    // 1. First econ handoff (Simple query -> local-minibrain $0, cached)
    let b1 = r#"{"task":"abc?","context":"user: dup\nuser: dup\n","econ":true,"max_tokens":4,"temperature":0}"#;
    let r1 = send_raw(&format!(
        "POST /v1/handoff HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        b1.len(),
        b1
    ));
    assert!(r1.starts_with("HTTP/1.1 200 OK"), "{r1}");
    assert!(r1.contains("\"handled_by\":\"local-minibrain\""), "{r1}");

    // 2. Second econ handoff with normalized punctuation ("abc!" matches "abc?") -> instant $0 cache hit
    let b2 = r#"{"task":"abc!","context":"user: dup\nuser: dup\n","econ":true,"max_tokens":4,"temperature":0}"#;
    let r2 = send_raw(&format!(
        "POST /v1/handoff HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        b2.len(),
        b2
    ));
    assert!(r2.starts_with("HTTP/1.1 200 OK"), "{r2}");
    assert!(
        r2.contains("\"handled_by\":\"cache(local-minibrain)\""),
        "{r2}"
    );

    // 3. Verify GET /v1/savings reflects cache_hits >= 1, local_free_hits >= 1, savings_pct = 100.00
    let sav = send_raw("GET /v1/savings HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    assert!(sav.starts_with("HTTP/1.1 200 OK"), "{sav}");
    assert!(sav.contains("\"cache_hits\":1"), "{sav}");
    assert!(sav.contains("\"local_free_hits\":1"), "{sav}");
    assert!(sav.contains("\"frontier_calls\":0"), "{sav}");
    assert!(sav.contains("\"savings_pct\":100.00"), "{sav}");

    stop.store(true, Ordering::Relaxed);
    handle.join().unwrap();
}

#[test]
fn http_server_distill_endpoints_and_local_memory_recall() {
    use std::io::{Read as _, Write as _};
    use std::net::{TcpListener, TcpStream};
    use std::path::Path;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::thread;
    use std::time::{Duration, Instant};

    use minibrain_rs::hub::PeerHub;
    use minibrain_rs::server::{serve_with_listener, ServeConfig};

    let bytes = build_synthetic_llama_gguf(GgmlType::Q4_0, true);
    let gf = GgufFile::from_bytes(bytes).unwrap();
    let model = Arc::new(LlamaModel::from_gguf(gf, None).unwrap());
    let tok = Arc::new(Tokenizer::from_gguf(model.gguf()).unwrap());

    let send_to = |addr: std::net::SocketAddr, raw_req: &str| -> String {
        let mut s = TcpStream::connect(addr).unwrap();
        s.write_all(raw_req.as_bytes()).unwrap();
        s.flush().unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).unwrap();
        resp
    };
    let post_json = |addr: std::net::SocketAddr, path: &str, body: &str| -> String {
        send_to(
            addr,
            &format!(
                "POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            ),
        )
    };

    // 1. Disabled distill mode
    {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let (stop_bg, model_bg, tok_bg) = (Arc::clone(&stop), Arc::clone(&model), Arc::clone(&tok));
        let handle = thread::spawn(move || {
            let cfg = ServeConfig {
                host: "127.0.0.1".to_string(),
                port: addr.port(),
                threads: 1,
                default_raw: false,
                allow_remote: false,
                seed: 42,
                peers: PeerHub::empty(),
                vault_dir: None,
                distill_path: None,
                board_path: None,
                auto_shutdown: false,
            };
            serve_with_listener(listener, &model_bg, &tok_bg, &cfg, &stop_bg).unwrap();
        });
        let st = send_to(addr, "GET /v1/distill HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        assert!(st.starts_with("HTTP/1.1 200 OK"), "{st}");
        assert!(st.contains("\"enabled\":false"), "{st}");
        let grow = post_json(addr, "/v1/distill/grow", "{}");
        assert!(grow.starts_with("HTTP/1.1 400 Bad Request"), "{grow}");
        stop.store(true, Ordering::Relaxed);
        handle.join().unwrap();
    }

    // 2. Enabled distill mode with isolated temporary repo layout
    let tmp_root =
        std::env::temp_dir().join(format!("minibrain_distill_srv_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_root);
    let distill_file = tmp_root
        .join("data")
        .join("distill")
        .join("collected.jsonl");

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let (stop_bg, model_bg, tok_bg) = (Arc::clone(&stop), Arc::clone(&model), Arc::clone(&tok));
    let distill_bg = distill_file.clone();
    let handle = thread::spawn(move || {
        let cfg = ServeConfig {
            host: "127.0.0.1".to_string(),
            port: addr.port(),
            threads: 1,
            default_raw: false,
            allow_remote: false,
            seed: 42,
            peers: PeerHub::empty(),
            vault_dir: None,
            distill_path: Some(distill_bg),
            board_path: None,
            auto_shutdown: false,
        };
        serve_with_listener(listener, &model_bg, &tok_bg, &cfg, &stop_bg).unwrap();
    });

    let st0 = send_to(addr, "GET /v1/distill HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    assert!(st0.contains("\"enabled\":true"), "{st0}");
    assert!(st0.contains("\"count\":0"), "{st0}");
    let empty_grow = post_json(addr, "/v1/distill/grow", r#"{"target":"mid"}"#);
    assert!(
        empty_grow.starts_with("HTTP/1.1 400 Bad Request"),
        "{empty_grow}"
    );

    // Write a distill record externally and confirm live count refresh
    fs::create_dir_all(distill_file.parent().unwrap()).unwrap();
    let rec = r#"{"messages":[{"role":"user","content":"abc def?"},{"role":"assistant","content":"abc def is a remembered answer from specialist."}],"teacher":"claude","capability":"general","ts":1}"#;
    fs::write(&distill_file, format!("{rec}\n")).unwrap();

    let st1 = send_to(addr, "GET /v1/distill HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    assert!(st1.contains("\"count\":1"), "{st1}");
    let health = send_to(addr, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    assert!(health.contains("\"distill_count\":1"), "{health}");

    // Invalid target returns 400 without setting growing=true
    let bad = post_json(addr, "/v1/distill/grow", r#"{"target":"bogus"}"#);
    assert!(bad.starts_with("HTTP/1.1 400 Bad Request"), "{bad}");
    let st_after_bad = send_to(addr, "GET /v1/distill HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    assert!(st_after_bad.contains("\"growing\":false"), "{st_after_bad}");

    // force_local_only stream should report recalled teacher memory
    let ho = post_json(
        addr,
        "/v1/handoff",
        r#"{"task":"abc def?","econ":true,"stream":true,"max_tokens":4,"temperature":0}"#,
    );
    assert!(ho.starts_with("HTTP/1.1 200 OK"), "{ho}");
    assert!(ho.contains("과거 기억 1건을 참고해"), "{ho}");
    assert!(ho.contains("\"handled_by\":\"local-minibrain\""), "{ho}");

    // Only test grow script execution when no external repo script overrides our isolated temp tree
    if cfg!(unix)
        && std::env::var_os("MINIBRAIN_REPO_DIR").is_none()
        && !Path::new("scripts/grow_my_models.sh").is_file()
    {
        let missing = post_json(addr, "/v1/distill/grow", r#"{"target":"mid"}"#);
        assert!(
            missing.starts_with("HTTP/1.1 500 Internal Server Error"),
            "{missing}"
        );
        let st_missing = send_to(addr, "GET /v1/distill HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        assert!(st_missing.contains("\"growing\":false"), "{st_missing}");

        let stub = tmp_root.join("scripts").join("grow_my_models.sh");
        fs::create_dir_all(stub.parent().unwrap()).unwrap();
        fs::write(
            &stub,
            "#!/usr/bin/env bash\nif [ \"$2\" = \"mlx\" ]; then echo ok; exit 0; else echo stdout-only-boom; exit 7; fi\n",
        )
        .unwrap();

        let wait_idle = || -> String {
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                let s = send_to(addr, "GET /v1/distill HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
                if s.contains("\"growing\":false") || Instant::now() >= deadline {
                    return s;
                }
                thread::sleep(Duration::from_millis(30));
            }
        };

        let ok_grow = post_json(addr, "/v1/distill/grow", r#"{"target":"mlx"}"#);
        assert!(ok_grow.contains("\"started\":true"), "{ok_grow}");
        assert!(ok_grow.contains("\"target\":\"mlx\""), "{ok_grow}");
        let done_ok = wait_idle();
        assert!(
            done_ok.contains("✅ 성장 완료 (mlx) · @my-mlx 재시작 후 반영"),
            "{done_ok}"
        );

        let fail_grow = post_json(addr, "/v1/distill/grow", r#"{"target":"mid"}"#);
        assert!(fail_grow.contains("\"started\":true"), "{fail_grow}");
        let done_fail = wait_idle();
        assert!(
            done_fail.contains("⚠️ 학습 실패 (mid): stdout-only-boom"),
            "{done_fail}"
        );
    }

    // External deletion resets count to 0
    fs::remove_file(&distill_file).unwrap();
    let st_del = send_to(addr, "GET /v1/distill HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    assert!(st_del.contains("\"count\":0"), "{st_del}");
    let del_grow = post_json(addr, "/v1/distill/grow", r#"{"target":"mid"}"#);
    assert!(
        del_grow.starts_with("HTTP/1.1 400 Bad Request"),
        "{del_grow}"
    );

    stop.store(true, Ordering::Relaxed);
    handle.join().unwrap();
    let _ = fs::remove_dir_all(&tmp_root);
}

#[test]
#[cfg(unix)]
fn http_server_board_review_scorecard_and_orchestrate_plan_mode() {
    use minibrain_rs::hub::PeerHub;
    use minibrain_rs::server::{parse_json, serve_with_listener, JsonVal, ServeConfig};
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::thread;

    let bytes = build_synthetic_llama_gguf(GgmlType::Q4_0, true);
    let gf = GgufFile::from_bytes(bytes).unwrap();
    let model = Arc::new(LlamaModel::from_gguf(gf, None).unwrap());
    let tok = Arc::new(Tokenizer::from_gguf(model.gguf()).unwrap());

    let send_to = |addr: std::net::SocketAddr, raw_req: &str| -> String {
        let mut s = TcpStream::connect(addr).unwrap();
        s.write_all(raw_req.as_bytes()).unwrap();
        s.flush().unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).unwrap();
        resp
    };
    let get = |addr: std::net::SocketAddr, path: &str| -> String {
        send_to(
            addr,
            &format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"),
        )
    };
    let post_json = |addr: std::net::SocketAddr, path: &str, body: &str| -> String {
        send_to(
            addr,
            &format!(
                "POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            ),
        )
    };
    let body_json = |resp: &str| -> JsonVal {
        let (_, body) = resp.split_once("\r\n\r\n").unwrap_or(("", resp));
        parse_json(body).unwrap_or_else(|e| panic!("bad json ({e}): {resp}"))
    };

    // 1. Disabled board mode returns 400 and advertises false.
    {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let (stop_bg, model_bg, tok_bg) = (Arc::clone(&stop), Arc::clone(&model), Arc::clone(&tok));
        let handle = thread::spawn(move || {
            let cfg = ServeConfig {
                host: "127.0.0.1".to_string(),
                port: addr.port(),
                threads: 1,
                default_raw: false,
                allow_remote: false,
                seed: 42,
                peers: PeerHub::empty(),
                vault_dir: None,
                distill_path: None,
                board_path: None,
                auto_shutdown: false,
            };
            serve_with_listener(listener, &model_bg, &tok_bg, &cfg, &stop_bg).unwrap();
        });
        assert!(get(addr, "/v1/board").starts_with("HTTP/1.1 400"));
        assert!(get(addr, "/v1/board/tasks").starts_with("HTTP/1.1 400"));
        let h = get(addr, "/health");
        assert!(h.contains("\"board_enabled\":false"), "{h}");
        let card = get(addr, "/.well-known/agent.json");
        assert!(card.contains("\"task_board\":false"), "{card}");
        stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(addr);
        handle.join().unwrap();
    }

    // 2. Enabled board mode + review + scorecard + POST /v1/orchestrate plan_mode.
    let dir = std::env::temp_dir().join(format!("minibrain_http_board_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let board_path = dir.join("board.json");
    let stub = dir.join("planner.sh");
    fs::write(
        &stub,
        "#!/usr/bin/env bash\nprintf '%s\\n' '[{\"title\":\"s1\",\"prompt\":\"first\",\"capability\":\"research\",\"deps\":[]},{\"title\":\"s2\",\"prompt\":\"second\",\"capability\":\"code\",\"deps\":[0]}]'\n",
    )
    .unwrap();
    let peers = PeerHub::from_json(&format!(
        "{{\"peers\":[{{\"name\":\"stub-planner\",\"kind\":\"cli\",\"command\":\"bash\",\"args\":[\"{}\"],\"prompt_mode\":\"stdin\",\"capabilities\":[\"planning\"],\"priority\":90,\"enabled\":true}}]}}",
        minibrain_rs::server::json_escape(&stub.display().to_string())
    ))
    .unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let (stop_bg, model_bg, tok_bg, bp_bg) = (
        Arc::clone(&stop),
        Arc::clone(&model),
        Arc::clone(&tok),
        board_path.clone(),
    );
    let handle = thread::spawn(move || {
        let cfg = ServeConfig {
            host: "127.0.0.1".to_string(),
            port: addr.port(),
            threads: 1,
            default_raw: false,
            allow_remote: false,
            seed: 42,
            peers,
            vault_dir: None,
            distill_path: None,
            board_path: Some(bp_bg),
            auto_shutdown: false,
        };
        serve_with_listener(listener, &model_bg, &tok_bg, &cfg, &stop_bg).unwrap();
    });

    let h = get(addr, "/health");
    assert!(h.contains("\"board_enabled\":true"), "{h}");
    let card = get(addr, "/.well-known/agent.json");
    assert!(card.contains("\"task_board\":true"), "{card}");
    assert!(card.contains("/v1/board/scorecard"), "{card}");

    // Add task with needs_review, fetch, 404 check.
    let add_r = post_json(
        addr,
        "/v1/board/tasks",
        r#"{"prompt":"impl api","capability":"code","group":"g1","needs_review":true}"#,
    );
    assert!(add_r.starts_with("HTTP/1.1 200"), "{add_r}");
    let t1 = body_json(&add_r)
        .as_obj()
        .unwrap()
        .get("id")
        .and_then(JsonVal::as_f64)
        .unwrap() as u64;
    let list_r = get(addr, "/v1/board/tasks?status=pending&group=g1");
    assert_eq!(
        body_json(&list_r)
            .as_obj()
            .unwrap()
            .get("tasks")
            .and_then(JsonVal::as_arr)
            .unwrap()
            .len(),
        1
    );
    assert!(get(addr, &format!("/v1/board/tasks/{t1}")).contains("\"needs_review\":true"));
    assert!(get(addr, "/v1/board/tasks/99999").starts_with("HTTP/1.1 404"));

    // Claim -> heartbeat -> wrong-agent 409 -> complete (spawns review).
    let cl = post_json(
        addr,
        "/v1/board/claim",
        r#"{"agent":"coder","capabilities":["code"],"group":"g1"}"#,
    );
    assert_eq!(
        body_json(&cl)
            .as_obj()
            .unwrap()
            .get("task")
            .unwrap()
            .as_obj()
            .unwrap()
            .get("id")
            .and_then(JsonVal::as_f64),
        Some(t1 as f64)
    );
    assert!(post_json(
        addr,
        &format!("/v1/board/tasks/{t1}/heartbeat"),
        r#"{"agent":"coder","lease_sec":120}"#,
    )
    .starts_with("HTTP/1.1 200"));
    assert!(post_json(
        addr,
        &format!("/v1/board/tasks/{t1}/complete"),
        r#"{"agent":"intruder","result":"x"}"#,
    )
    .starts_with("HTTP/1.1 409"));
    let c1 = post_json(
        addr,
        &format!("/v1/board/tasks/{t1}/complete"),
        r#"{"agent":"coder","result":"v1","cost_usd":0.002}"#,
    );
    let r1 = body_json(&c1)
        .as_obj()
        .unwrap()
        .get("review_task_id")
        .and_then(JsonVal::as_f64)
        .unwrap() as u64;

    // Review reject -> requeue with feedback -> reclaim sees feedback -> approve.
    let rcl = post_json(
        addr,
        "/v1/board/claim",
        r#"{"agent":"rev","capabilities":["review"],"group":"g1"}"#,
    );
    assert_eq!(
        body_json(&rcl)
            .as_obj()
            .unwrap()
            .get("task")
            .unwrap()
            .as_obj()
            .unwrap()
            .get("id")
            .and_then(JsonVal::as_f64),
        Some(r1 as f64)
    );
    let rej = post_json(
        addr,
        &format!("/v1/board/tasks/{r1}/review"),
        r#"{"agent":"rev","approved":false,"feedback":"check edge case"}"#,
    );
    assert_eq!(
        body_json(&rej)
            .as_obj()
            .unwrap()
            .get("approved")
            .and_then(JsonVal::as_bool),
        Some(false)
    );
    let cl2 = post_json(
        addr,
        "/v1/board/claim",
        r#"{"agent":"coder","capabilities":["code"],"group":"g1"}"#,
    );
    assert!(body_json(&cl2)
        .as_obj()
        .unwrap()
        .get("run_prompt")
        .and_then(JsonVal::as_str)
        .unwrap()
        .contains("check edge case"));
    let c2 = post_json(
        addr,
        &format!("/v1/board/tasks/{t1}/complete"),
        r#"{"agent":"coder","result":"v2"}"#,
    );
    let r2 = body_json(&c2)
        .as_obj()
        .unwrap()
        .get("review_task_id")
        .and_then(JsonVal::as_f64)
        .unwrap() as u64;
    post_json(
        addr,
        "/v1/board/claim",
        r#"{"agent":"rev","capabilities":["review"],"group":"g1"}"#,
    );
    let app = post_json(
        addr,
        &format!("/v1/board/tasks/{r2}/review"),
        r#"{"agent":"rev","approved":true}"#,
    );
    assert_eq!(
        body_json(&app)
            .as_obj()
            .unwrap()
            .get("approved")
            .and_then(JsonVal::as_bool),
        Some(true)
    );

    // Requeue done task -> claim -> release.
    assert!(
        post_json(addr, &format!("/v1/board/tasks/{t1}/requeue"), "").starts_with("HTTP/1.1 200")
    );
    post_json(
        addr,
        "/v1/board/claim",
        r#"{"agent":"coder","capabilities":["code"],"group":"g1"}"#,
    );
    assert!(post_json(
        addr,
        &format!("/v1/board/tasks/{t1}/release"),
        r#"{"agent":"coder"}"#,
    )
    .starts_with("HTTP/1.1 200"));

    // Scorecard & full board snapshot & plan endpoint.
    let sc = body_json(&get(addr, "/v1/board/scorecard"));
    assert!(
        sc.as_obj()
            .unwrap()
            .get("entries")
            .and_then(JsonVal::as_arr)
            .unwrap()
            .len()
            >= 2
    );
    assert_eq!(
        body_json(&get(addr, "/v1/board"))
            .as_obj()
            .unwrap()
            .get("version")
            .and_then(JsonVal::as_f64),
        Some(2.0)
    );
    let pl = post_json(
        addr,
        "/v1/board/plan",
        r#"{"group":"gp","nodes":[{"title":"a","prompt":"pa","deps":[]},{"title":"b","prompt":"pb","deps":[0],"needs_review":true}]}"#,
    );
    assert!(pl.starts_with("HTTP/1.1 200"), "{pl}");
    assert_eq!(
        body_json(&pl)
            .as_obj()
            .unwrap()
            .get("task_ids")
            .and_then(JsonVal::as_arr)
            .unwrap()
            .len(),
        2
    );
    assert!(post_json(
        addr,
        "/v1/board/plan",
        r#"{"nodes":[{"prompt":"a","deps":[0]}]}"#,
    )
    .starts_with("HTTP/1.1 400"));

    // POST /v1/orchestrate validation + plan_mode.
    assert!(post_json(addr, "/v1/orchestrate", r#"{"task":"   "}"#).starts_with("HTTP/1.1 400"));
    assert!(post_json(
        addr,
        "/v1/orchestrate",
        r#"{"task":"hi","plan_mode":"bogus"}"#
    )
    .starts_with("HTTP/1.1 400"));
    let ob = post_json(
        addr,
        "/v1/orchestrate",
        r#"{"task":"plan me","plan_mode":"board","planner":"stub-planner","max_tokens":4,"temperature":0}"#,
    );
    assert!(ob.starts_with("HTTP/1.1 200"), "{ob}");
    let ob_v = body_json(&ob);
    let ob_o = ob_v.as_obj().unwrap();
    assert_eq!(
        ob_o.get("plan_mode").and_then(JsonVal::as_str),
        Some("board")
    );
    assert_eq!(
        ob_o.get("planner").and_then(JsonVal::as_str),
        Some("stub-planner")
    );
    assert!(ob_o
        .get("planning_task_id")
        .and_then(JsonVal::as_f64)
        .is_some());
    assert_eq!(
        ob_o.get("subtask_count").and_then(JsonVal::as_f64),
        Some(2.0)
    );

    let os = post_json(
        addr,
        "/v1/orchestrate",
        r#"{"task":"strict fail","plan_mode":"llm","plan_strict":true,"max_tokens":4,"temperature":0}"#,
    );
    assert!(os.starts_with("HTTP/1.1 500"), "{os}");

    let ofb = post_json(
        addr,
        "/v1/orchestrate",
        r#"{"task":"[research] a ; [code] b","plan_mode":"llm","max_tokens":4,"temperature":0}"#,
    );
    assert!(ofb.starts_with("HTTP/1.1 200"), "{ofb}");
    let ofb_v = body_json(&ofb);
    let ofb_o = ofb_v.as_obj().unwrap();
    assert_eq!(
        ofb_o.get("plan_mode").and_then(JsonVal::as_str),
        Some("llm")
    );
    assert_eq!(
        ofb_o.get("planner").and_then(JsonVal::as_str),
        Some("rule-fallback")
    );
    assert!(ofb_o
        .get("plan_fallback")
        .and_then(JsonVal::as_str)
        .is_some());
    assert_eq!(
        ofb_o.get("subtask_count").and_then(JsonVal::as_f64),
        Some(2.0)
    );

    stop.store(true, Ordering::SeqCst);
    let _ = TcpStream::connect(addr);
    handle.join().unwrap();
    let _ = fs::remove_dir_all(&dir);
}

#[test]
#[cfg(unix)]
fn http_server_concurrent_board_callback_and_ui_markup() {
    use minibrain_rs::hub::PeerHub;
    use minibrain_rs::server::{parse_json, serve_with_listener, JsonVal, ServeConfig};
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::thread;
    use std::time::{Duration, Instant};

    let bytes = build_synthetic_llama_gguf(GgmlType::Q4_0, true);
    let gf = GgufFile::from_bytes(bytes).unwrap();
    let model = Arc::new(LlamaModel::from_gguf(gf, None).unwrap());
    let tok = Arc::new(Tokenizer::from_gguf(model.gguf()).unwrap());

    let dir = std::env::temp_dir().join(format!("minibrain_http_conc_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let board_path = dir.join("board.json");
    let started = dir.join("started");
    let release = dir.join("release");
    let cb_health = dir.join("cb_health.json");
    let cb_tasks = dir.join("cb_tasks.json");

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();

    let stub = dir.join("cb_planner.sh");
    let script = format!(
        "#!/usr/bin/env bash\nset -euo pipefail\ntouch \"{}\"\ncurl -fsS --max-time 5 \"http://127.0.0.1:{}/health\" > \"{}\"\ncurl -fsS --max-time 5 \"http://127.0.0.1:{}/v1/board/tasks\" > \"{}\"\nfor _ in $(seq 1 100); do\n  [ -f \"{}\" ] && break\n  sleep 0.05\ndone\nprintf '%s\\n' '[{{\"title\":\"s1\",\"prompt\":\"first\",\"capability\":\"research\",\"deps\":[]}}]'\n",
        started.display(),
        addr.port(),
        cb_health.display(),
        addr.port(),
        cb_tasks.display(),
        release.display(),
    );
    fs::write(&stub, script).unwrap();

    let peers = PeerHub::from_json(&format!(
        "{{\"peers\":[{{\"name\":\"cb-planner\",\"kind\":\"cli\",\"command\":\"bash\",\"args\":[\"{}\"],\"prompt_mode\":\"stdin\",\"capabilities\":[\"planning\"],\"priority\":90,\"enabled\":true}}]}}",
        minibrain_rs::server::json_escape(&stub.display().to_string())
    ))
    .unwrap();

    let stop = Arc::new(AtomicBool::new(false));
    let (stop_bg, model_bg, tok_bg, bp_bg) = (
        Arc::clone(&stop),
        Arc::clone(&model),
        Arc::clone(&tok),
        board_path.clone(),
    );
    let handle = thread::spawn(move || {
        let cfg = ServeConfig {
            host: "127.0.0.1".to_string(),
            port: addr.port(),
            threads: 1,
            default_raw: false,
            allow_remote: false,
            seed: 42,
            peers,
            vault_dir: None,
            distill_path: None,
            board_path: Some(bp_bg),
            auto_shutdown: false,
        };
        serve_with_listener(listener, &model_bg, &tok_bg, &cfg, &stop_bg).unwrap();
    });

    let send_raw = |raw: &str| -> String {
        let mut s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        s.write_all(raw.as_bytes()).unwrap();
        s.flush().unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).unwrap();
        resp
    };

    let orch_body = r#"{"task":"concurrent callback","plan_mode":"board","planner":"cb-planner","max_tokens":4,"temperature":0}"#;
    let orch_thread = thread::spawn(move || {
        let mut s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(15))).unwrap();
        let req = format!(
            "POST /v1/orchestrate HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{orch_body}",
            orch_body.len()
        );
        s.write_all(req.as_bytes()).unwrap();
        s.flush().unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).unwrap();
        resp
    });

    let deadline = Instant::now() + Duration::from_secs(5);
    while !started.is_file() && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(20));
    }
    assert!(started.is_file(), "stub planner did not start in time");

    // While POST /v1/orchestrate is blocked in cb-planner, /health, /v1/board/tasks, and / must stay responsive.
    let h = send_raw("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    assert!(
        h.starts_with("HTTP/1.1 200") && h.contains("\"board_enabled\":true"),
        "{h}"
    );
    let bt = send_raw("GET /v1/board/tasks HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    assert!(
        bt.starts_with("HTTP/1.1 200") && bt.contains("\"planning\""),
        "{bt}"
    );
    let ui = send_raw("GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    assert!(ui.starts_with("HTTP/1.1 200"), "{ui}");
    for needle in [
        "boardBadge",
        "boardPanel",
        "planMode",
        "reviewMode",
        "boardStatusFilter",
        "boardGroupFilter",
        "boardAddForm",
    ] {
        assert!(ui.contains(needle), "Web UI missing {needle}");
    }

    fs::write(&release, "ok").unwrap();
    let orch_resp = orch_thread.join().unwrap();
    assert!(orch_resp.starts_with("HTTP/1.1 200"), "{orch_resp}");
    let (_, body) = orch_resp.split_once("\r\n\r\n").unwrap();
    let v = parse_json(body).unwrap();
    let o = v.as_obj().unwrap();
    assert_eq!(o.get("plan_mode").and_then(JsonVal::as_str), Some("board"));
    assert_eq!(
        o.get("planner").and_then(JsonVal::as_str),
        Some("cb-planner")
    );

    let cb_h = fs::read_to_string(&cb_health).unwrap();
    assert!(cb_h.contains("\"board_enabled\":true"), "{cb_h}");
    let cb_t = fs::read_to_string(&cb_tasks).unwrap();
    assert!(cb_t.contains("\"tasks\""), "{cb_t}");

    stop.store(true, Ordering::SeqCst);
    let _ = TcpStream::connect(addr);
    handle.join().unwrap();
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn http_server_returns_503_when_concurrency_cap_exceeded() {
    use minibrain_rs::hub::PeerHub;
    use minibrain_rs::server::{parse_json, serve_with_listener, JsonVal, ServeConfig};
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::thread;
    use std::time::{Duration, Instant};

    let bytes = build_synthetic_llama_gguf(GgmlType::Q4_0, true);
    let gf = GgufFile::from_bytes(bytes).unwrap();
    let model = Arc::new(LlamaModel::from_gguf(gf, None).unwrap());
    let tok = Arc::new(Tokenizer::from_gguf(model.gguf()).unwrap());

    let dir = std::env::temp_dir().join(format!("minibrain_http_cap_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let board_path = dir.join("board.json");

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let (stop_bg, model_bg, tok_bg, bp_bg) = (
        Arc::clone(&stop),
        Arc::clone(&model),
        Arc::clone(&tok),
        board_path.clone(),
    );
    let handle = thread::spawn(move || {
        let cfg = ServeConfig {
            host: "127.0.0.1".to_string(),
            port: addr.port(),
            threads: 1,
            default_raw: false,
            allow_remote: false,
            seed: 42,
            peers: PeerHub::empty(),
            vault_dir: None,
            distill_path: None,
            board_path: Some(bp_bg),
            auto_shutdown: false,
        };
        serve_with_listener(listener, &model_bg, &tok_bg, &cfg, &stop_bg).unwrap();
    });

    let send_raw = |raw: &str| -> String {
        let mut s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        s.write_all(raw.as_bytes()).unwrap();
        s.flush().unwrap();
        let mut buf = Vec::new();
        let mut chunk = [0u8; 4096];
        loop {
            match s.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => buf.extend_from_slice(&chunk[..n]),
                Err(ref e)
                    if e.kind() == std::io::ErrorKind::ConnectionReset && !buf.is_empty() =>
                {
                    break;
                }
                Err(e) => panic!("read failed: {e}"),
            }
        }
        String::from_utf8(buf).unwrap()
    };
    let post_json = |path: &str, body: &str| -> String {
        send_raw(&format!(
            "POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        ))
    };

    // 1. Verify 503 when 32 idle connections hold all worker slots.
    let mut idle: Vec<TcpStream> = Vec::with_capacity(32);
    for _ in 0..32 {
        idle.push(TcpStream::connect(addr).unwrap());
    }
    let mut got_503 = String::new();
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        let r = send_raw("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        if r.starts_with("HTTP/1.1 503 Service Unavailable") {
            got_503 = r;
            break;
        }
        thread::sleep(Duration::from_millis(25));
    }
    assert!(
        got_503.starts_with("HTTP/1.1 503 Service Unavailable")
            && got_503.contains("too many concurrent requests"),
        "expected 503 under 32 idle sockets, last: {got_503:?}"
    );

    drop(idle);
    let mut recovered = String::new();
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        let r = send_raw("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        if r.starts_with("HTTP/1.1 200") {
            recovered = r;
            break;
        }
        thread::sleep(Duration::from_millis(25));
    }
    assert!(
        recovered.starts_with("HTTP/1.1 200"),
        "expected 200 after releasing idle sockets, last: {recovered:?}"
    );

    // 2. Verify optional auto_claim on POST /v1/board/tasks/<id>/review.
    let add_r = post_json(
        "/v1/board/tasks",
        r#"{"prompt":"implement feature","capability":"code","needs_review":true}"#,
    );
    assert!(add_r.starts_with("HTTP/1.1 200"), "{add_r}");
    let tid = parse_json(add_r.split_once("\r\n\r\n").unwrap().1)
        .unwrap()
        .as_obj()
        .unwrap()
        .get("id")
        .and_then(JsonVal::as_f64)
        .unwrap() as u64;
    let cl = post_json(
        "/v1/board/claim",
        r#"{"agent":"coder","capabilities":["code"]}"#,
    );
    assert!(cl.starts_with("HTTP/1.1 200"), "{cl}");
    let comp = post_json(
        &format!("/v1/board/tasks/{tid}/complete"),
        r#"{"agent":"coder","result":"done"}"#,
    );
    assert!(comp.starts_with("HTTP/1.1 200"), "{comp}");
    let rid = parse_json(comp.split_once("\r\n\r\n").unwrap().1)
        .unwrap()
        .as_obj()
        .unwrap()
        .get("review_task_id")
        .and_then(JsonVal::as_f64)
        .unwrap() as u64;

    // Without auto_claim, reviewing a pending review task still returns 409 (backward-compatible).
    let no_auto = post_json(
        &format!("/v1/board/tasks/{rid}/review"),
        r#"{"agent":"web-ui","approved":true}"#,
    );
    assert!(no_auto.starts_with("HTTP/1.1 409"), "{no_auto}");

    // With auto_claim: true, pending review task is claimed and approved atomically.
    let with_auto = post_json(
        &format!("/v1/board/tasks/{rid}/review"),
        r#"{"agent":"web-ui","approved":true,"feedback":"lgtm","auto_claim":true}"#,
    );
    assert!(
        with_auto.starts_with("HTTP/1.1 200") && with_auto.contains("\"approved\":true"),
        "{with_auto}"
    );

    // If another agent holds a live lease on a review task, auto_claim returns 409 without stealing it.
    let add2 = post_json(
        "/v1/board/tasks",
        &format!(r#"{{"prompt":"review again","capability":"review","deps":[{tid}]}}"#),
    );
    let rid2 = parse_json(add2.split_once("\r\n\r\n").unwrap().1)
        .unwrap()
        .as_obj()
        .unwrap()
        .get("id")
        .and_then(JsonVal::as_f64)
        .unwrap() as u64;
    let cl2 = post_json(
        "/v1/board/claim",
        r#"{"agent":"other","capabilities":["review"]}"#,
    );
    assert!(cl2.starts_with("HTTP/1.1 200"), "{cl2}");
    let steal = post_json(
        &format!("/v1/board/tasks/{rid2}/review"),
        r#"{"agent":"web-ui","approved":true,"auto_claim":true}"#,
    );
    assert!(steal.starts_with("HTTP/1.1 409"), "{steal}");

    stop.store(true, Ordering::Relaxed);
    let _ = TcpStream::connect(addr);
    handle.join().unwrap();
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn http_server_orchestrate_records_distill() {
    use std::io::{Read as _, Write as _};
    use std::net::{TcpListener, TcpStream};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::thread;
    use std::time::Duration;

    use minibrain_rs::hub::{PeerConfig, PeerHub, PeerKind};
    use minibrain_rs::server::{serve_with_listener, ServeConfig};

    let bytes = build_synthetic_llama_gguf(GgmlType::Q4_0, true);
    let gf = GgufFile::from_bytes(bytes).unwrap();
    let model = Arc::new(LlamaModel::from_gguf(gf, None).unwrap());
    let tok = Arc::new(Tokenizer::from_gguf(model.gguf()).unwrap());

    // Mock OpenAI-compatible HTTP peer returning a clean >= 20-char reply.
    let mock_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let mock_addr = mock_listener.local_addr().unwrap();
    let mock_stop = Arc::new(AtomicBool::new(false));
    let mock_stop_bg = Arc::clone(&mock_stop);
    let mock_reply = "Specialist teacher response recorded from orchestration peer.";
    let mock_handle = thread::spawn(move || {
        while !mock_stop_bg.load(Ordering::Relaxed) {
            let Ok((mut s, _)) = mock_listener.accept() else {
                break;
            };
            if mock_stop_bg.load(Ordering::Relaxed) {
                break;
            }
            let _ = s.set_read_timeout(Some(Duration::from_secs(5)));
            let mut buf = Vec::new();
            let mut tmp = [0u8; 2048];
            let mut header_end = None;
            let mut content_len = 0usize;
            while let Ok(n) = s.read(&mut tmp) {
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&tmp[..n]);
                if header_end.is_none() {
                    if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        header_end = Some(pos + 4);
                        let hdr = String::from_utf8_lossy(&buf[..pos]);
                        for ln in hdr.lines() {
                            if let Some((k, v)) = ln.split_once(':') {
                                if k.eq_ignore_ascii_case("content-length") {
                                    content_len = v.trim().parse().unwrap_or(0);
                                }
                            }
                        }
                    }
                }
                if let Some(he) = header_end {
                    if buf.len() >= he + content_len {
                        break;
                    }
                }
            }
            let body = format!(
                "{{\"choices\":[{{\"message\":{{\"role\":\"assistant\",\"content\":\"{mock_reply}\"}}}}]}}"
            );
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = s.write_all(resp.as_bytes());
            let _ = s.flush();
        }
    });

    let dir = std::env::temp_dir().join(format!("minibrain_orch_distill_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let distill_file = dir.join("collected.jsonl");
    let board_file = dir.join("board.json");

    let hub = PeerHub {
        peers: vec![PeerConfig {
            name: "mock-teacher".to_string(),
            kind: PeerKind::Http,
            capabilities: vec!["research".to_string(), "code".to_string()],
            priority: 90,
            enabled: true,
            command: String::new(),
            args: vec![],
            prompt_mode: "stdin".to_string(),
            url: format!("{}://{}/v1/chat/completions", "http", mock_addr),
            tool_name: String::new(),
            model: "mock-model".to_string(),
            timeout_sec: 10,
            max_tokens: 256,
            allow_remote: false,
        }],
    };

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let (stop_bg, model_bg, tok_bg) = (Arc::clone(&stop), Arc::clone(&model), Arc::clone(&tok));
    let distill_bg = distill_file.clone();
    let board_bg = board_file.clone();
    let handle = thread::spawn(move || {
        let cfg = ServeConfig {
            host: "127.0.0.1".to_string(),
            port: addr.port(),
            threads: 1,
            default_raw: false,
            allow_remote: false,
            seed: 42,
            peers: hub,
            vault_dir: None,
            distill_path: Some(distill_bg),
            board_path: Some(board_bg),
            auto_shutdown: false,
        };
        serve_with_listener(listener, &model_bg, &tok_bg, &cfg, &stop_bg).unwrap();
    });

    let send_to = |raw_req: &str| -> String {
        let mut s = TcpStream::connect(addr).unwrap();
        s.write_all(raw_req.as_bytes()).unwrap();
        s.flush().unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).unwrap();
        resp
    };
    let post_json = |path: &str, body: &str| -> String {
        send_to(&format!(
            "POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        ))
    };

    // 1. Default rule-mode orchestrate records teacher reply.
    let r1 = post_json(
        "/v1/orchestrate",
        r#"{"task":"[research] inspect alpha subsystem","max_tokens":32,"temperature":0}"#,
    );
    assert!(r1.starts_with("HTTP/1.1 200 OK"), "{r1}");

    // 2. Planned-board orchestrate records teacher reply.
    let r2 = post_json(
        "/v1/orchestrate",
        r#"{"task":"[code] implement beta helper","use_board":true,"max_tokens":32,"temperature":0}"#,
    );
    assert!(r2.starts_with("HTTP/1.1 200 OK"), "{r2}");

    let status = send_to("GET /v1/distill HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    assert!(status.starts_with("HTTP/1.1 200 OK"), "{status}");
    assert!(status.contains("\"count\":2"), "{status}");

    let jsonl = fs::read_to_string(&distill_file).unwrap();
    let lines: Vec<&str> = jsonl.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(lines.len(), 2, "jsonl={jsonl}");
    assert!(jsonl.contains(mock_reply), "jsonl={jsonl}");
    assert!(
        jsonl.contains("\"teacher\":\"mock-teacher\""),
        "jsonl={jsonl}"
    );
    assert!(jsonl.contains("inspect alpha subsystem"), "jsonl={jsonl}");
    assert!(jsonl.contains("implement beta helper"), "jsonl={jsonl}");

    stop.store(true, Ordering::Relaxed);
    let _ = TcpStream::connect(addr);
    handle.join().unwrap();
    mock_stop.store(true, Ordering::Relaxed);
    let _ = TcpStream::connect(mock_addr);
    mock_handle.join().unwrap();
    let _ = fs::remove_dir_all(&dir);
}
