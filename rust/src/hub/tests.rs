use super::transport::*;
use super::*;
use std::io::BufReader;
#[cfg(unix)]
use std::time::Duration;

#[test]
fn infer_capability_and_at_mention() {
    assert_eq!(infer_capability("Rust 코드 버그 고쳐줘"), "code");
    assert_eq!(infer_capability("Python 함수 작성해줘"), "code");
    assert_eq!(infer_capability("최신 논문 검색해줘"), "research");
    assert_eq!(infer_capability("아키텍처 설계 분석해줘"), "deep-reasoning");
    assert_eq!(infer_capability("점검 공지 작성해줘"), "writing");
    assert_eq!(infer_capability("draft a short email"), "writing");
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
    let raw = r#"{"models":[{"name":"qwen2.5:3b"},{"name":"deepseek-r1:8b"},{"name":"qwen3:8b"}]}"#;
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
    assert_eq!(mlx.priority, 66);
    assert!(ollama.priority > mlx.priority);
    assert!(mlx.capabilities.iter().any(|c| c == "personal"));
}

#[test]
fn select_best_mlx_model_prefers_minibrain_and_local_paths() {
    let base_and_ft = vec![
        "mlx-community/Qwen3.5-4B-MLX-4bit".to_string(),
        "/opt/models/runs/MiniBrain-Qwen3.5-4B-MLX".to_string(),
    ];
    assert_eq!(
        select_best_mlx_model(&base_and_ft).as_deref(),
        Some("/opt/models/runs/MiniBrain-Qwen3.5-4B-MLX")
    );

    let local_and_ft = vec![
        "./runs/custom-mlx".to_string(),
        "/opt/models/runs/MiniBrain-Qwen3.5-4B-MLX".to_string(),
    ];
    assert_eq!(
        select_best_mlx_model(&local_and_ft).as_deref(),
        Some("/opt/models/runs/MiniBrain-Qwen3.5-4B-MLX")
    );

    let base_and_local = vec![
        "mlx-community/Qwen3.5-4B-MLX-4bit".to_string(),
        "./runs/custom-mlx".to_string(),
    ];
    assert_eq!(
        select_best_mlx_model(&base_and_local).as_deref(),
        Some("./runs/custom-mlx")
    );

    let base_only = vec![
        "".to_string(),
        "   ".to_string(),
        "mlx-community/Qwen3.5-4B-MLX-4bit".to_string(),
    ];
    assert_eq!(
        select_best_mlx_model(&base_only).as_deref(),
        Some("mlx-community/Qwen3.5-4B-MLX-4bit")
    );

    assert_eq!(select_best_mlx_model(&[]), None);
    assert_eq!(select_best_mlx_model(&["  ".to_string()]), None);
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
    assert!(think_body.contains("\"temperature\":0.7"));
}

#[test]
fn review_http_chat_body_uses_tuned_temperature_cap_and_system_prompt() {
    let tpl = PeerHub::discover_template_json_with_local(
        &["qwen3:8b".to_string(), "deepseek-r1:8b".to_string()],
        true,
        None,
    );
    let hub = PeerHub::from_json(&tpl).unwrap();
    let ollama = hub.peers.iter().find(|p| p.name == "ollama").unwrap();
    let reasoner = hub
        .peers
        .iter()
        .find(|p| p.name == "ollama-reason")
        .unwrap();

    // Thinking review peer: keeps 0.6 temperature to avoid R1 repetition loops, caps at 2048,
    // emits reasoning_effort=low, and swaps in the concise reviewer system prompt (no Korean clash).
    let rev_think_opts = HttpChatOptions::for_capability("review", true);
    let rev_think_body = build_http_chat_body_with_options(
        reasoner,
        "2+2의 결과를 계산하세요.",
        false,
        true,
        rev_think_opts,
    );
    let parsed_think = parse_json(&rev_think_body).unwrap();
    let obj_t = parsed_think.as_obj().unwrap();
    assert_eq!(
        obj_t.get("temperature").and_then(JsonVal::as_f64),
        Some(0.6)
    );
    assert_eq!(
        obj_t.get("max_tokens").and_then(JsonVal::as_f64),
        Some(2048.0)
    );
    assert_eq!(
        obj_t.get("reasoning_effort").and_then(JsonVal::as_str),
        Some("low")
    );
    assert!(obj_t.get("chat_template_kwargs").is_none());
    let sys_t = obj_t["messages"].as_arr().unwrap()[0].as_obj().unwrap()["content"]
        .as_str()
        .unwrap();
    assert!(sys_t.contains("APPROVE or REJECT:"));
    assert!(!sys_t.contains("Reply clearly in Korean"));
    assert!(!sys_t.contains("strictly in Korean"));
    assert!(sys_t.contains("original prompt's language"));
    assert!(!sys_t.contains("/no_think"));

    // Non-thinking review peer (case-insensitive capability): 0.1 temperature, 512 cap, no-think.
    let rev_fast_opts = HttpChatOptions::for_capability("REVIEW", false);
    let rev_fast_body = build_http_chat_body_with_options(
        ollama,
        "2+2의 결과를 계산하세요.",
        false,
        false,
        rev_fast_opts,
    );
    let parsed_fast = parse_json(&rev_fast_body).unwrap();
    let obj_f = parsed_fast.as_obj().unwrap();
    assert_eq!(
        obj_f.get("temperature").and_then(JsonVal::as_f64),
        Some(0.1)
    );
    assert_eq!(
        obj_f.get("max_tokens").and_then(JsonVal::as_f64),
        Some(512.0)
    );
    assert_eq!(
        obj_f.get("reasoning_effort").and_then(JsonVal::as_str),
        Some("none")
    );
    let sys_f = obj_f["messages"].as_arr().unwrap()[0].as_obj().unwrap()["content"]
        .as_str()
        .unwrap();
    assert!(sys_f.contains("APPROVE or REJECT:"));
    assert!(sys_f.contains("strictly in Korean"));
    assert!(sys_f.ends_with("/no_think"));

    // Mixed review prompt: English Original prompt with Korean candidate must stay language-neutral.
    let mixed_prompt = "### #1 task\nOriginal prompt:\nCompute 2+2.\n\nVerification criteria (fail-closed):\n1. Correctness\n\nCandidate output:\n답은 4입니다.";
    let mixed_body =
        build_http_chat_body_with_options(ollama, mixed_prompt, false, true, rev_think_opts);
    let parsed_mixed = parse_json(&mixed_body).unwrap();
    let sys_m = parsed_mixed.as_obj().unwrap()["messages"].as_arr().unwrap()[0]
        .as_obj()
        .unwrap()["content"]
        .as_str()
        .unwrap();
    assert!(!sys_m.contains("strictly in Korean"));
    assert!(sys_m.contains("original prompt's language"));
    assert!(!sys_m.contains("/no_think"));

    // Japanese Original prompt with thinking enabled: strictly in Japanese, no /no_think.
    let ja_prompt =
        "### #2 task\nOriginal prompt:\n2+2を計算してください。\n\nVerification criteria:\n1. Correctness";
    let ja_body = build_http_chat_body_with_options(ollama, ja_prompt, false, true, rev_think_opts);
    let parsed_ja = parse_json(&ja_body).unwrap();
    let sys_j = parsed_ja.as_obj().unwrap()["messages"].as_arr().unwrap()[0]
        .as_obj()
        .unwrap()["content"]
        .as_str()
        .unwrap();
    assert!(sys_j.contains("strictly in Japanese"));
    assert!(!sys_j.contains("/no_think"));

    // qwen3 auto-enables thinking on review (case-insensitive), staying no-think elsewhere.
    assert!(peer_default_think_for_capability(ollama, "review"));
    assert!(peer_default_think_for_capability(ollama, "REVIEW"));
    assert!(!peer_default_think_for_capability(ollama, "general"));
    assert!(!peer_default_think_for_capability(ollama, "code"));
    assert!(peer_default_think_for_capability(reasoner, "general"));
    let mut mlx = ollama.clone();
    mlx.model = "mlx-community/Qwen3.5-4B-MLX-4bit".to_string();
    assert!(!peer_default_think_for_capability(&mlx, "review"));

    // Smaller peer max_tokens is preserved (never inflated to the review cap).
    let mut tiny = ollama.clone();
    tiny.max_tokens = 256;
    let tiny_body = build_http_chat_body_with_options(&tiny, "check", false, false, rev_fast_opts);
    assert!(tiny_body.contains("\"max_tokens\":256"));

    // Non-review capability retains default 0.7 temperature and full peer max_tokens.
    let code_opts = HttpChatOptions::for_capability("code", true);
    let code_body =
        build_http_chat_body_with_options(reasoner, "리만 가설", false, true, code_opts);
    assert!(code_body.contains("\"temperature\":0.7"));
    assert!(code_body.contains("\"max_tokens\":4096"));
    assert!(!code_body.contains("reasoning_effort"));
    assert!(code_body.contains("Reply clearly in Korean"));
}

#[test]
fn planning_http_chat_body_uses_tuned_options_and_keeps_qwen3_nothink() {
    let tpl = PeerHub::discover_template_json_with_local(
        &["qwen3:8b".to_string(), "deepseek-r1:8b".to_string()],
        true,
        None,
    );
    let hub = PeerHub::from_json(&tpl).unwrap();
    let ollama = hub.peers.iter().find(|p| p.name == "ollama").unwrap();
    let reasoner = hub
        .peers
        .iter()
        .find(|p| p.name == "ollama-reason")
        .unwrap();

    // qwen3 stays no-think on planning (unlike review) and uses temp=0.2 + JSON planner prompt.
    assert!(!peer_default_think_for_capability(ollama, "planning"));
    assert!(!peer_default_think_for_capability(ollama, "PLANNING"));
    let fast_opts = HttpChatOptions::for_capability("planning", false);
    let fast_body =
        build_http_chat_body_with_options(ollama, "작업을 나눠줘", false, false, fast_opts);
    let parsed_f = parse_json(&fast_body).unwrap();
    let obj_f = parsed_f.as_obj().unwrap();
    assert_eq!(
        obj_f.get("temperature").and_then(JsonVal::as_f64),
        Some(0.2)
    );
    assert_eq!(
        obj_f.get("max_tokens").and_then(JsonVal::as_f64),
        Some(2048.0)
    );
    assert_eq!(
        obj_f.get("reasoning_effort").and_then(JsonVal::as_str),
        Some("none")
    );
    assert!(obj_f.get("chat_template_kwargs").is_some());
    let sys_f = obj_f["messages"].as_arr().unwrap()[0].as_obj().unwrap()["content"]
        .as_str()
        .unwrap();
    assert!(sys_f.contains("concise task planner"));
    assert!(sys_f.contains("ONLY a valid JSON array"));
    assert!(!sys_f.contains("Reply clearly in Korean"));
    assert!(sys_f.ends_with("/no_think"));

    // Smaller peer max_tokens is preserved.
    let mut small = ollama.clone();
    small.max_tokens = 512;
    let small_body = build_http_chat_body_with_options(&small, "plan", false, false, fast_opts);
    assert!(small_body.contains("\"max_tokens\":512"));

    // Thinking peer uses temp=0.6, 2048 cap (from 4096), reasoning_effort=low, no /no_think.
    let think_opts = HttpChatOptions::for_capability("PLANNING", true);
    let think_body =
        build_http_chat_body_with_options(reasoner, "작업을 나눠줘", false, true, think_opts);
    let parsed_t = parse_json(&think_body).unwrap();
    let obj_t = parsed_t.as_obj().unwrap();
    assert_eq!(
        obj_t.get("temperature").and_then(JsonVal::as_f64),
        Some(0.6)
    );
    assert_eq!(
        obj_t.get("max_tokens").and_then(JsonVal::as_f64),
        Some(2048.0)
    );
    assert_eq!(
        obj_t.get("reasoning_effort").and_then(JsonVal::as_str),
        Some("low")
    );
    assert!(obj_t.get("chat_template_kwargs").is_none());
    let sys_t = obj_t["messages"].as_arr().unwrap()[0].as_obj().unwrap()["content"]
        .as_str()
        .unwrap();
    assert!(sys_t.contains("concise task planner"));
    assert!(!sys_t.contains("/no_think"));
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
    assert!(n3.contains("@claude") && n3.contains("@ollama-reason") && n3.contains("자동 전환"));
}

#[test]
fn language_instruction_matches_prompt_language() {
    let ko_instr = language_instruction_for("하이");
    assert!(ko_instr.contains("Korean"));
    assert!(ko_instr.contains("Japanese") && ko_instr.contains("honestly"));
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
    for name in ["claude", "antigravity", "gemini"] {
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
    assert!(caps_of("ollama").iter().any(|c| c == "planning"));
    assert!(caps_of("ollama").iter().any(|c| c == "review"));
    assert!(!caps_of("ollama-reason").iter().any(|c| c == "planning"));
    assert!(!caps_of("ollama-reason").iter().any(|c| c == "review"));

    // Non-qwen3 ollama keeps planning and review assigned to ollama-reason.
    let non_qwen_tpl = PeerHub::discover_template_json_with_local(
        &["qwen2.5:7b".to_string(), "deepseek-r1:8b".to_string()],
        true,
        None,
    );
    let non_qwen_hub = PeerHub::from_json(&non_qwen_tpl).unwrap();
    let nq_caps = |name: &str| -> Vec<String> {
        non_qwen_hub
            .peers
            .iter()
            .find(|p| p.name == name)
            .map(|p| p.capabilities.clone())
            .unwrap_or_default()
    };
    let nq_prio = |name: &str| -> i32 {
        non_qwen_hub
            .peers
            .iter()
            .find(|p| p.name == name)
            .map(|p| p.priority)
            .unwrap()
    };
    assert!(!nq_caps("ollama").iter().any(|c| c == "planning"));
    assert!(!nq_caps("ollama").iter().any(|c| c == "review"));
    assert!(nq_caps("ollama-reason").iter().any(|c| c == "planning"));
    assert!(nq_caps("ollama-reason").iter().any(|c| c == "review"));
    assert_eq!(nq_prio("ollama"), 60);
    assert_eq!(nq_prio("ollama-reason"), 65);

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

    // Direct specialist comes first even with lower priority; fallback tiers append behind it
    // for runtime failover while general-only peers remain excluded.
    let dedicated = PeerHub::from_json(
        r#"{"peers":[
            {"name":"gen","kind":"cli","command":"echo","capabilities":["general"],"priority":99,"enabled":true},
            {"name":"coder","kind":"cli","command":"echo","capabilities":["code"],"priority":90,"enabled":true},
            {"name":"reasoner","kind":"cli","command":"echo","capabilities":["deep-reasoning"],"priority":80,"enabled":true},
            {"name":"planner","kind":"cli","command":"echo","capabilities":["planning"],"priority":10,"enabled":true}
        ]}"#,
    )
    .unwrap();
    assert_eq!(
        names(&dedicated, "planning"),
        vec!["planner", "reasoner", "coder"]
    );
    assert_eq!(names(&dedicated, "review"), vec!["reasoner", "coder"]);

    // Local-only qwen3 + reasoner template puts ollama (68) ahead of ollama-reason (65) for
    // planning, review, general, and code (keeping ollama-reason appended for runtime failover)
    // while keeping deep-reasoning on ollama-reason; disabling ollama routes straight to it.
    let mut local_only = tpl_hub.clone();
    for p in &mut local_only.peers {
        p.enabled = p.name == "ollama" || p.name == "ollama-reason";
    }
    assert_eq!(
        names(&local_only, "review"),
        vec!["ollama", "ollama-reason"]
    );
    assert_eq!(
        names(&local_only, "planning"),
        vec!["ollama", "ollama-reason"]
    );
    assert_eq!(
        names(&local_only, "general"),
        vec!["ollama", "ollama-reason"]
    );
    assert_eq!(names(&local_only, "code"), vec!["ollama", "ollama-reason"]);
    assert_eq!(names(&local_only, "deep-reasoning"), vec!["ollama-reason"]);
    assert_eq!(
        local_only
            .peers
            .iter()
            .find(|p| p.name == "ollama")
            .unwrap()
            .priority,
        68
    );
    if let Some(o) = local_only.peers.iter_mut().find(|p| p.name == "ollama") {
        o.enabled = false;
    }
    assert_eq!(names(&local_only, "review"), vec!["ollama-reason"]);
    assert_eq!(names(&local_only, "planning"), vec!["ollama-reason"]);

    // With a strong qwen3 Ollama (68) present, my-mlx (66) sits behind ollama for `general` and
    // `writing` (quality first), stays sole handler for `personal`, and omits direct `code` so
    // `code`/`planning`/`review` route to ollama -> ollama-reason first and fail over to my-mlx.
    let with_mlx_tpl = PeerHub::discover_template_json_with_local(
        &["qwen3:8b".to_string(), "deepseek-r1:8b".to_string()],
        true,
        Some("runs/MiniBrain-Qwen3.5-4B-MLX"),
    );
    let mut with_mlx = PeerHub::from_json(&with_mlx_tpl).unwrap();
    for p in &mut with_mlx.peers {
        p.enabled = matches!(p.name.as_str(), "ollama" | "ollama-reason" | "my-mlx");
    }
    let mlx_peer = with_mlx.peers.iter().find(|p| p.name == "my-mlx").unwrap();
    assert!(!mlx_peer.capabilities.iter().any(|c| c == "code"));
    assert_eq!(
        names(&with_mlx, "general"),
        vec!["ollama", "my-mlx", "ollama-reason"]
    );
    assert_eq!(names(&with_mlx, "writing"), vec!["ollama", "my-mlx"]);
    assert_eq!(names(&with_mlx, "personal"), vec!["my-mlx"]);
    assert_eq!(
        names(&with_mlx, "code"),
        vec!["ollama", "ollama-reason", "my-mlx"]
    );
    assert_eq!(
        names(&with_mlx, "review"),
        vec!["ollama", "ollama-reason", "my-mlx"]
    );
    assert_eq!(
        names(&with_mlx, "planning"),
        vec!["ollama", "ollama-reason", "my-mlx"]
    );

    // Without a strong installed Ollama model, my-mlx retains direct `code` and outranks ollama (60).
    let weak_tpl = PeerHub::discover_template_json_with_local(
        &["qwen2.5:3b".to_string()],
        true,
        Some("runs/MiniBrain-Qwen3.5-4B-MLX"),
    );
    let weak_hub = PeerHub::from_json(&weak_tpl).unwrap();
    let weak_mlx = weak_hub.peers.iter().find(|p| p.name == "my-mlx").unwrap();
    let weak_ollama = weak_hub.peers.iter().find(|p| p.name == "ollama").unwrap();
    assert!(weak_mlx.capabilities.iter().any(|c| c == "code"));
    assert!(weak_mlx.priority > weak_ollama.priority);

    let pn = format_handoff_notice("claude", "planning", None);
    assert!(pn.contains("@claude") && pn.contains("계획"));
    let rn = format_handoff_notice("codex", "review", None);
    assert!(rn.contains("@codex") && rn.contains("검토"));
}

#[cfg(unix)]
#[test]
fn review_fails_over_from_broken_direct_peer_to_fallback_specialist() {
    let hub = PeerHub::from_json(
        r#"{"peers":[
            {"name":"broken-reviewer","kind":"cli","command":"__nonexistent_minibrain_rev__","capabilities":["review"],"priority":90,"enabled":true},
            {"name":"reasoner","kind":"cli","command":"printf","args":["%s","APPROVE"],"prompt_mode":"stdin","capabilities":["deep-reasoning"],"priority":65,"enabled":true}
        ]}"#,
    )
    .unwrap();
    let pkt = HandoffPacket {
        task: "check".to_string(),
        context_summary: String::new(),
        requested_peer: None,
        target_capability: Some("review".to_string()),
        source_agent: "test".to_string(),
    };
    let res = hub
        .dispatch_with_fallback(&pkt, |_| Err("local fallback should not run".to_string()))
        .unwrap();
    assert_eq!(res.handled_by, "reasoner");
    assert_eq!(res.reply, "APPROVE");
    assert!(res.fallback_used);
    assert_eq!(res.attempts.len(), 2);
    assert!(!res.attempts[0].ok);
    assert!(res.attempts[1].ok);
}
