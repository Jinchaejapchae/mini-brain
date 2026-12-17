use std::fs;
use std::process::Command;

use minibrain_rs::gguf::GgufFile;
use minibrain_rs::model::LlamaModel;
use minibrain_rs::quant::GgmlType;
use minibrain_rs::tokenizer::Tokenizer;

use crate::common::{build_synthetic_llama_gguf, temp_gguf_path};

#[test]
fn cli_mcp_stdio_roundtrip_and_agent_config() {
    use std::io::Write as _;
    use std::process::Stdio;

    use minibrain_rs::server::parse_json;

    let bin = env!("CARGO_BIN_EXE_minibrain-rs");
    let path = temp_gguf_path("mcp_cli");
    fs::write(&path, build_synthetic_llama_gguf(GgmlType::Q4_0, true)).unwrap();

    // 1. Verify `agent-config` prints valid JSON with mcpServers, openai_compatible, and a2a_agent_card
    let cfg_out = Command::new(bin)
        .args(["agent-config", "--model"])
        .arg(&path)
        .args(["--port", "8787"])
        .output()
        .unwrap();
    assert!(
        cfg_out.status.success(),
        "{}",
        String::from_utf8_lossy(&cfg_out.stderr)
    );
    let cfg_str = String::from_utf8_lossy(&cfg_out.stdout);
    let cfg_json = parse_json(&cfg_str).unwrap();
    let cfg_obj = cfg_json.as_obj().unwrap();
    assert!(cfg_obj.contains_key("mcpServers"));
    assert!(cfg_obj.contains_key("openai_compatible"));
    assert!(cfg_obj.contains_key("a2a_agent_card"));

    // 2. Verify live `minibrain-rs mcp` stdio JSON-RPC 2.0 protocol
    let mut child = Command::new(bin)
        .args(["mcp", "--model"])
        .arg(&path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(
            stdin,
            r#"{{"jsonrpc":"2.0","id":1,"method":"initialize","params":{{"protocolVersion":"2024-11-05","capabilities":{{}},"clientInfo":{{"name":"test","version":"0.1"}}}}}}"#
        )
        .unwrap();
        writeln!(
            stdin,
            r#"{{"jsonrpc":"2.0","method":"notifications/initialized"}}"#
        )
        .unwrap();
        writeln!(stdin, r#"{{"jsonrpc":"2.0","id":2,"method":"ping"}}"#).unwrap();
        writeln!(stdin, r#"{{"jsonrpc":"2.0","id":3,"method":"tools/list"}}"#).unwrap();
        writeln!(
            stdin,
            r#"{{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{{"name":"minibrain_model_info","arguments":{{}}}}}}"#
        )
        .unwrap();
        writeln!(
            stdin,
            r#"{{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{{"name":"minibrain_tokenize","arguments":{{"text":"abc","add_bos":true}}}}}}"#
        )
        .unwrap();
        writeln!(
            stdin,
            r#"{{"jsonrpc":"2.0","id":"chat-1","method":"tools/call","params":{{"name":"minibrain_chat","arguments":{{"message":"abc","max_tokens":4,"temperature":0}}}}}}"#
        )
        .unwrap();
        writeln!(
            stdin,
            r#"{{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{{"name":"minibrain_complete","arguments":{{"prompt":"abc","max_tokens":4,"temperature":0}}}}}}"#
        )
        .unwrap();
        writeln!(
            stdin,
            r#"{{"jsonrpc":"2.0","id":8,"method":"unknown/method"}}"#
        )
        .unwrap();
    }

    let out = child.wait_with_output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stderr={stderr}");

    let lines: Vec<&str> = stdout.lines().filter(|l| !l.trim().is_empty()).collect();
    // 8 requests with ids (notification produces no response)
    assert_eq!(lines.len(), 8, "stdout={stdout}");
    for ln in &lines {
        assert!(parse_json(ln).is_ok(), "invalid JSON-RPC line: {ln}");
    }
    assert!(lines[0].contains("\"protocolVersion\":\"2024-11-05\""));
    assert!(lines[1].contains("\"id\":2") && lines[1].contains("\"result\":{}"));
    assert!(
        lines[2].contains("minibrain_chat")
            && lines[2].contains("minibrain_tokenize")
            && lines[2].contains("minibrain_handoff")
    );
    assert!(lines[3].contains("synthetic-test") && lines[3].contains("\"isError\":false"));
    assert!(lines[4].contains("[256,257,99]"));
    assert!(lines[5].contains("\"id\":\"chat-1\"") && lines[5].contains("\"isError\":false"));
    assert!(lines[6].contains("\"id\":7") && lines[6].contains("\"isError\":false"));
    assert!(lines[7].contains("\"code\":-32601"));

    let _ = fs::remove_file(&path);
}

#[test]
fn hub_mcp_http_and_failover_end_to_end() {
    use std::io::{Read as _, Write as _};
    use std::net::{TcpListener, TcpStream};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::thread;

    use minibrain_rs::hub::{HandoffPacket, PeerConfig, PeerHub, PeerKind};
    use minibrain_rs::server::{parse_json, serve_with_listener, ServeConfig};

    let bin = env!("CARGO_BIN_EXE_minibrain-rs");
    let gguf_path = temp_gguf_path("hub_e2e");
    let gguf_bytes = build_synthetic_llama_gguf(GgmlType::Q4_0, true);
    fs::write(&gguf_path, &gguf_bytes).unwrap();

    // 1. Start a live loopback HTTP peer (a second MiniBrain server)
    let gf = GgufFile::from_bytes(gguf_bytes).unwrap();
    let model = Arc::new(LlamaModel::from_gguf(gf, None).unwrap());
    let tok = Arc::new(Tokenizer::from_gguf(model.gguf()).unwrap());

    let peer_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let peer_addr = peer_listener.local_addr().unwrap();
    let peer_stop = Arc::new(AtomicBool::new(false));
    let peer_stop_bg = Arc::clone(&peer_stop);
    let peer_model_bg = Arc::clone(&model);
    let peer_tok_bg = Arc::clone(&tok);
    let peer_handle = thread::spawn(move || {
        let cfg = ServeConfig {
            host: "127.0.0.1".to_string(),
            port: peer_addr.port(),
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
        serve_with_listener(
            peer_listener,
            &peer_model_bg,
            &peer_tok_bg,
            &cfg,
            &peer_stop_bg,
        )
        .unwrap();
    });

    // 2. Construct a PeerHub with:
    //    - broken-primary (CLI nonexistent binary, priority 100, cap: code)
    //    - self-mcp (live minibrain-rs mcp stdio peer, priority 80, cap: code)
    //    - self-http (live loopback HTTP peer above, priority 70, cap: research)
    let hub = PeerHub {
        peers: vec![
            PeerConfig {
                name: "broken-primary".to_string(),
                kind: PeerKind::Cli,
                capabilities: vec!["code".to_string()],
                priority: 100,
                enabled: true,
                command: "__minibrain_nonexistent_peer_bin__".to_string(),
                args: vec![],
                prompt_mode: "stdin".to_string(),
                url: String::new(),
                tool_name: String::new(),
                model: String::new(),
                timeout_sec: 10,
                max_tokens: 2048,
                allow_remote: false,
            },
            PeerConfig {
                name: "self-mcp".to_string(),
                kind: PeerKind::Mcp,
                capabilities: vec!["code".to_string()],
                priority: 80,
                enabled: true,
                command: bin.to_string(),
                args: vec![
                    "mcp".to_string(),
                    "--model".to_string(),
                    gguf_path.to_string_lossy().to_string(),
                ],
                prompt_mode: "stdin".to_string(),
                url: String::new(),
                tool_name: "minibrain_complete".to_string(),
                model: String::new(),
                timeout_sec: 30,
                max_tokens: 2048,
                allow_remote: false,
            },
            PeerConfig {
                name: "self-http".to_string(),
                kind: PeerKind::Http,
                capabilities: vec!["research".to_string()],
                priority: 70,
                enabled: true,
                command: String::new(),
                args: vec![],
                prompt_mode: "stdin".to_string(),
                url: format!("http://{}/v1/chat/completions", peer_addr),
                tool_name: String::new(),
                model: String::new(),
                timeout_sec: 30,
                max_tokens: 2048,
                allow_remote: false,
            },
        ],
    };

    // 3. Failover test: code task tries broken-primary -> fails -> seamlessly hands off to self-mcp
    let pkt_code = HandoffPacket {
        task: "abc".to_string(),
        context_summary: "user: prev turn".to_string(),
        requested_peer: None,
        target_capability: Some("code".to_string()),
        source_agent: "test".to_string(),
    };
    let res_code = hub
        .dispatch_with_fallback(&pkt_code, |_| Ok("local-fallback".to_string()))
        .unwrap();
    assert_eq!(res_code.handled_by, "self-mcp");
    assert!(res_code.fallback_used, "attempts={:?}", res_code.attempts);
    assert_eq!(res_code.attempts.len(), 2);
    assert!(!res_code.attempts[0].ok);
    assert!(res_code.attempts[1].ok);

    // 4. Direct capability routing to live HTTP peer
    let pkt_res = HandoffPacket {
        task: "abc".to_string(),
        context_summary: String::new(),
        requested_peer: None,
        target_capability: Some("research".to_string()),
        source_agent: "test".to_string(),
    };
    let res_http = hub
        .dispatch_with_fallback(&pkt_res, |_| Ok("local-fallback".to_string()))
        .unwrap();
    assert_eq!(res_http.handled_by, "self-http");
    assert!(!res_http.fallback_used);

    // 5. Fallback to local MiniBrain when no peer matches / all fail
    let pkt_local = HandoffPacket {
        task: "abc".to_string(),
        context_summary: String::new(),
        requested_peer: Some("broken-primary".to_string()),
        target_capability: Some("unmatched-cap".to_string()),
        source_agent: "test".to_string(),
    };
    let res_local = hub
        .dispatch_with_fallback(&pkt_local, |_| Ok("handled-locally".to_string()))
        .unwrap();
    assert_eq!(res_local.handled_by, "local-minibrain");
    assert!(res_local.fallback_used);
    assert_eq!(res_local.reply, "handled-locally");

    // 6. Live Hub HTTP server exposing GET /v1/peers and POST /v1/handoff
    let hub_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let hub_addr = hub_listener.local_addr().unwrap();
    let hub_stop = Arc::new(AtomicBool::new(false));
    let hub_stop_bg = Arc::clone(&hub_stop);
    let hub_model_bg = Arc::clone(&model);
    let hub_tok_bg = Arc::clone(&tok);
    let hub_peers = PeerHub {
        peers: vec![hub.peers[2].clone()],
    };
    let hub_handle = thread::spawn(move || {
        let cfg = ServeConfig {
            host: "127.0.0.1".to_string(),
            port: hub_addr.port(),
            threads: 1,
            default_raw: false,
            allow_remote: false,
            seed: 42,
            peers: hub_peers,
            vault_dir: None,
            distill_path: None,
            board_path: None,
            auto_shutdown: false,
        };
        serve_with_listener(hub_listener, &hub_model_bg, &hub_tok_bg, &cfg, &hub_stop_bg).unwrap();
    });

    let send_hub = |raw_req: &str| -> String {
        let mut s = TcpStream::connect(hub_addr).unwrap();
        s.write_all(raw_req.as_bytes()).unwrap();
        s.flush().unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).unwrap();
        resp
    };

    let peers_resp = send_hub("GET /v1/peers HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    assert!(peers_resp.starts_with("HTTP/1.1 200 OK"), "{peers_resp}");
    assert!(peers_resp.contains("\"self-http\""), "{peers_resp}");

    let toggle_off = r#"{"name":"self-http","enabled":false}"#;
    let toggle_off_req = format!(
        "POST /v1/peers/toggle HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        toggle_off.len(),
        toggle_off
    );
    let toggle_off_resp = send_hub(&toggle_off_req);
    assert!(
        toggle_off_resp.starts_with("HTTP/1.1 200 OK"),
        "{toggle_off_resp}"
    );
    assert!(
        toggle_off_resp.contains("\"enabled\":false"),
        "{toggle_off_resp}"
    );

    let toggle_on = r#"{"name":"self-http","enabled":true}"#;
    let toggle_on_req = format!(
        "POST /v1/peers/toggle HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        toggle_on.len(),
        toggle_on
    );
    let toggle_on_resp = send_hub(&toggle_on_req);
    assert!(
        toggle_on_resp.starts_with("HTTP/1.1 200 OK"),
        "{toggle_on_resp}"
    );
    assert!(
        toggle_on_resp.contains("\"enabled\":true"),
        "{toggle_on_resp}"
    );

    let handoff_body = r#"{"task":"abc","capability":"research"}"#;
    let handoff_req = format!(
        "POST /v1/handoff HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        handoff_body.len(),
        handoff_body
    );
    let handoff_resp = send_hub(&handoff_req);
    assert!(
        handoff_resp.starts_with("HTTP/1.1 200 OK"),
        "{handoff_resp}"
    );
    assert!(
        handoff_resp.contains("\"handled_by\":\"self-http\""),
        "{handoff_resp}"
    );

    hub_stop.store(true, Ordering::Relaxed);
    hub_handle.join().unwrap();
    peer_stop.store(true, Ordering::Relaxed);
    peer_handle.join().unwrap();

    // 7. CLI `peers init` -> `peers list` -> `handoff --json`
    let peers_tmp = std::env::temp_dir().join(format!(
        "minibrain_rs_peers_test_{}.json",
        std::process::id()
    ));
    let _ = fs::remove_file(&peers_tmp);

    let init_out = Command::new(bin)
        .args(["peers", "init", "--out"])
        .arg(&peers_tmp)
        .output()
        .unwrap();
    assert!(
        init_out.status.success(),
        "{}",
        String::from_utf8_lossy(&init_out.stderr)
    );
    assert!(String::from_utf8_lossy(&init_out.stdout).contains("WROTE_PEERS="));

    let list_out = Command::new(bin)
        .args(["peers", "list", "--peers"])
        .arg(&peers_tmp)
        .output()
        .unwrap();
    assert!(
        list_out.status.success(),
        "{}",
        String::from_utf8_lossy(&list_out.stderr)
    );
    let list_str = String::from_utf8_lossy(&list_out.stdout);
    assert!(parse_json(&list_str).is_ok(), "{list_str}");
    assert!(list_str.contains("\"claude\"") && list_str.contains("\"gemini\""));

    let cli_handoff = Command::new(bin)
        .args(["handoff", "--model"])
        .arg(&gguf_path)
        .args([
            "--task",
            "abc",
            "--max-tokens",
            "4",
            "--temperature",
            "0",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        cli_handoff.status.success(),
        "{}",
        String::from_utf8_lossy(&cli_handoff.stderr)
    );
    let handoff_str = String::from_utf8_lossy(&cli_handoff.stdout);
    assert!(parse_json(&handoff_str).is_ok(), "{handoff_str}");
    assert!(
        handoff_str.contains("\"handled_by\":\"local-minibrain\""),
        "{handoff_str}"
    );

    let _ = fs::remove_file(&peers_tmp);
    let _ = fs::remove_file(&gguf_path);
}

#[test]
fn orchestrator_parallel_fanout_http_mcp_and_cli() {
    use std::io::{Read as _, Write as _};
    use std::net::{TcpListener, TcpStream};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::thread;

    use minibrain_rs::hub::{PeerConfig, PeerHub, PeerKind};
    use minibrain_rs::orchestrator::{orchestrate, OrchestrateConfig};
    use minibrain_rs::server::{parse_json, serve_with_listener, ServeConfig};

    let bin = env!("CARGO_BIN_EXE_minibrain-rs");
    let gguf_path = temp_gguf_path("orch_e2e");
    let gguf_bytes = build_synthetic_llama_gguf(GgmlType::Q4_0, true);
    fs::write(&gguf_path, &gguf_bytes).unwrap();

    let gf = GgufFile::from_bytes(gguf_bytes).unwrap();
    let model = Arc::new(LlamaModel::from_gguf(gf, None).unwrap());
    let tok = Arc::new(Tokenizer::from_gguf(model.gguf()).unwrap());

    // Live loopback HTTP peer handling "research"
    let peer_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let peer_addr = peer_listener.local_addr().unwrap();
    let peer_stop = Arc::new(AtomicBool::new(false));
    let peer_stop_bg = Arc::clone(&peer_stop);
    let peer_model_bg = Arc::clone(&model);
    let peer_tok_bg = Arc::clone(&tok);
    let peer_handle = thread::spawn(move || {
        let cfg = ServeConfig {
            host: "127.0.0.1".to_string(),
            port: peer_addr.port(),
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
        serve_with_listener(
            peer_listener,
            &peer_model_bg,
            &peer_tok_bg,
            &cfg,
            &peer_stop_bg,
        )
        .unwrap();
    });

    let hub = PeerHub {
        peers: vec![
            PeerConfig {
                name: "broken-code".to_string(),
                kind: PeerKind::Cli,
                capabilities: vec!["code".to_string()],
                priority: 100,
                enabled: true,
                command: "__minibrain_nonexistent_orch_bin__".to_string(),
                args: vec![],
                prompt_mode: "stdin".to_string(),
                url: String::new(),
                tool_name: String::new(),
                model: String::new(),
                timeout_sec: 10,
                max_tokens: 2048,
                allow_remote: false,
            },
            PeerConfig {
                name: "self-mcp".to_string(),
                kind: PeerKind::Mcp,
                capabilities: vec!["code".to_string()],
                priority: 80,
                enabled: true,
                command: bin.to_string(),
                args: vec![
                    "mcp".to_string(),
                    "--model".to_string(),
                    gguf_path.to_string_lossy().to_string(),
                ],
                prompt_mode: "stdin".to_string(),
                url: String::new(),
                tool_name: "minibrain_complete".to_string(),
                model: String::new(),
                timeout_sec: 30,
                max_tokens: 2048,
                allow_remote: false,
            },
            PeerConfig {
                name: "self-http".to_string(),
                kind: PeerKind::Http,
                capabilities: vec!["research".to_string()],
                priority: 70,
                enabled: true,
                command: String::new(),
                args: vec![],
                prompt_mode: "stdin".to_string(),
                url: format!("http://{}/v1/chat/completions", peer_addr),
                tool_name: String::new(),
                model: String::new(),
                timeout_sec: 30,
                max_tokens: 2048,
                allow_remote: false,
            },
        ],
    };

    // 1. Parallel library orchestration: [research] -> self-http, [code] -> broken-code failover -> self-mcp
    let ocfg = OrchestrateConfig::default();
    let res = orchestrate(
        &hub,
        "[research] abc ; [code] abc",
        "user: previous context",
        &ocfg,
        |_| Ok("local-fallback".to_string()),
    )
    .unwrap();
    assert_eq!(res.outcomes.len(), 2);
    assert_eq!(res.outcomes[0].handled_by, "self-http");
    assert!(!res.outcomes[0].fallback_used);
    assert_eq!(res.outcomes[1].handled_by, "self-mcp");
    assert!(res.outcomes[1].fallback_used);
    assert!(res.final_reply.contains("[1/2]") && res.final_reply.contains("[2/2]"));

    // 2. Live HTTP POST /v1/orchestrate on hub server
    let hub_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let hub_addr = hub_listener.local_addr().unwrap();
    let hub_stop = Arc::new(AtomicBool::new(false));
    let hub_stop_bg = Arc::clone(&hub_stop);
    let hub_model_bg = Arc::clone(&model);
    let hub_tok_bg = Arc::clone(&tok);
    let hub_peers = hub.clone();
    let hub_handle = thread::spawn(move || {
        let cfg = ServeConfig {
            host: "127.0.0.1".to_string(),
            port: hub_addr.port(),
            threads: 1,
            default_raw: false,
            allow_remote: false,
            seed: 42,
            peers: hub_peers,
            vault_dir: None,
            distill_path: None,
            board_path: None,
            auto_shutdown: false,
        };
        serve_with_listener(hub_listener, &hub_model_bg, &hub_tok_bg, &cfg, &hub_stop_bg).unwrap();
    });

    let body = r#"{"task":"[research] abc ; [code] abc","max_tokens":4,"temperature":0}"#;
    let req = format!(
        "POST /v1/orchestrate HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );
    let mut s = TcpStream::connect(hub_addr).unwrap();
    s.write_all(req.as_bytes()).unwrap();
    s.flush().unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    assert!(resp.contains("\"subtask_count\":2"), "{resp}");
    assert!(resp.contains("\"self-http\""), "{resp}");
    assert!(resp.contains("\"self-mcp\""), "{resp}");

    hub_stop.store(true, Ordering::Relaxed);
    hub_handle.join().unwrap();
    peer_stop.store(true, Ordering::Relaxed);
    peer_handle.join().unwrap();

    // 3. CLI `minibrain-rs orchestrate --json` with local MiniBrain fallback
    let cli = Command::new(bin)
        .args(["orchestrate", "--model"])
        .arg(&gguf_path)
        .args([
            "--task",
            "[research] abc ; [code] abc",
            "--max-tokens",
            "4",
            "--temperature",
            "0",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        cli.status.success(),
        "{}",
        String::from_utf8_lossy(&cli.stderr)
    );
    let out_str = String::from_utf8_lossy(&cli.stdout);
    assert!(parse_json(&out_str).is_ok(), "{out_str}");
    assert!(out_str.contains("\"subtask_count\":2"), "{out_str}");
    assert!(
        out_str.contains("\"handled_by\":\"local-minibrain\""),
        "{out_str}"
    );

    let _ = fs::remove_file(&gguf_path);
}
