use std::fs;
use std::process::Command;

#[cfg(unix)]
use minibrain_rs::gguf::GgufFile;
#[cfg(unix)]
use minibrain_rs::model::LlamaModel;
use minibrain_rs::quant::GgmlType;
#[cfg(unix)]
use minibrain_rs::tokenizer::Tokenizer;

use crate::common::{build_synthetic_llama_gguf, temp_gguf_path};

#[test]
fn cli_board_cross_process_claims_and_board_orchestrate() {
    use std::process::Stdio;

    use minibrain_rs::server::{parse_json, JsonVal};

    let bin = env!("CARGO_BIN_EXE_minibrain-rs");
    let mut board = std::env::temp_dir();
    board.push(format!(
        "minibrain_rs_test_{}_board.json",
        std::process::id()
    ));
    let _ = fs::remove_file(&board);
    let board_s = board.to_string_lossy().to_string();

    let run = |args: &[&str]| -> (bool, String, String) {
        let out = Command::new(bin)
            .arg("board")
            .args(args)
            .args(["--board", &board_s])
            .output()
            .unwrap();
        (
            out.status.success(),
            String::from_utf8_lossy(&out.stdout).trim().to_string(),
            String::from_utf8_lossy(&out.stderr).to_string(),
        )
    };

    // A dependent pair plus five independent tasks.
    let (ok, first, err) = run(&["add", "--prompt", "research it", "--capability", "research"]);
    assert!(ok, "{err}");
    assert_eq!(first, "1");
    let (ok, _, err) = run(&[
        "add",
        "--prompt",
        "code it",
        "--capability",
        "code",
        "--deps",
        "1",
    ]);
    assert!(ok, "{err}");
    for i in 0..5 {
        let p = format!("bulk {i}");
        assert!(run(&["add", "--prompt", &p]).0);
    }
    let (ok, _, err) = run(&["add", "--prompt", "x", "--deps", "99"]);
    assert!(!ok && err.contains("does not exist"), "{err}");

    // Eight processes race for the six ready tasks: each ready task goes to exactly one.
    let children: Vec<_> = (0..8)
        .map(|w| {
            Command::new(bin)
                .args(["board", "claim", "--board", &board_s, "--agent"])
                .arg(format!("proc{w}"))
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap()
        })
        .collect();
    let mut claimed = Vec::new();
    let mut empty = 0;
    for c in children {
        let out = c.wait_with_output().unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let v = parse_json(String::from_utf8_lossy(&out.stdout).trim()).unwrap();
        match v.as_obj().unwrap().get("task").unwrap() {
            JsonVal::Null => empty += 1,
            t => claimed.push(
                t.as_obj()
                    .unwrap()
                    .get("id")
                    .and_then(JsonVal::as_f64)
                    .unwrap() as u64,
            ),
        }
    }
    claimed.sort_unstable();
    assert_eq!(claimed, vec![1, 3, 4, 5, 6, 7], "task #2 waits for #1");
    assert_eq!(empty, 2);

    // Finish #1 as its owner; the dependent task then carries #1's result.
    let list = run(&["list", "--json", "--status", "running"]).1;
    let tasks = parse_json(&list).unwrap();
    let owner_of_1 = tasks
        .as_obj()
        .unwrap()
        .get("tasks")
        .unwrap()
        .as_arr()
        .unwrap()
        .iter()
        .find(|t| t.as_obj().unwrap().get("id").and_then(JsonVal::as_f64) == Some(1.0))
        .and_then(|t| {
            t.as_obj()
                .unwrap()
                .get("assignee")
                .and_then(JsonVal::as_str)
                .map(str::to_string)
        })
        .unwrap();
    let (ok, _, err) = run(&[
        "complete", "--id", "1", "--agent", "intruder", "--result", "x",
    ]);
    assert!(!ok && err.contains("lease"), "{err}");
    assert!(
        run(&[
            "complete",
            "--id",
            "1",
            "--agent",
            &owner_of_1,
            "--result",
            "FINDINGS"
        ])
        .0
    );

    let (ok, out, err) = run(&["claim", "--agent", "coder", "--caps", "code"]);
    assert!(ok, "{err}");
    assert!(
        out.contains("FINDINGS") && out.contains("\"id\":2"),
        "{out}"
    );
    let (ok, out, _) = run(&["fail", "--id", "2", "--agent", "coder", "--error", "boom"]);
    assert!(ok && out.contains("\"pending\""), "{out}");

    // `work --once` without peers or a model fails its attempt but keeps the queue moving.
    let (ok, out, err) = run(&["work", "--agent", "coder", "--caps", "code", "--once"]);
    assert!(ok, "{err}");
    assert!(out.contains("\"processed\":1"), "{out}");
    assert!(err.contains("FAIL #2"), "{err}");

    let (ok, out, _) = run(&["list"]);
    assert!(
        ok && out.contains("TOTAL=7") && out.contains("DONE=1"),
        "{out}"
    );
    let (ok, out, _) = run(&["show", "--id", "2"]);
    assert!(ok && out.contains("\"attempts\":2"), "{out}");

    // `orchestrate --board` runs the plan through the same board file with the local model.
    let gguf = temp_gguf_path("board_orch");
    fs::write(&gguf, build_synthetic_llama_gguf(GgmlType::F16, true)).unwrap();
    let out = Command::new(bin)
        .args(["orchestrate", "--model"])
        .arg(&gguf)
        .args([
            "--board",
            &board_s,
            "--task",
            "[research] check docs ; [code] write test",
            "--max-tokens",
            "4",
            "--workers",
            "2",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let v = parse_json(String::from_utf8_lossy(&out.stdout).trim()).unwrap();
    let obj = v.as_obj().unwrap();
    assert_eq!(
        obj.get("task_ids").and_then(JsonVal::as_arr).unwrap().len(),
        2
    );
    assert_eq!(
        obj.get("failed").and_then(JsonVal::as_arr).unwrap().len(),
        0
    );
    assert_eq!(
        obj.get("subtask_count").and_then(JsonVal::as_f64),
        Some(2.0)
    );
    let (_, out, _) = run(&["list"]);
    assert!(out.contains("TOTAL=9") && out.contains("DONE=3"), "{out}");

    let _ = fs::remove_file(&gguf);
    let _ = fs::remove_file(&board);
}

#[test]
#[cfg(unix)]
fn cli_orchestrate_plan_mode_board_and_fallback() {
    use minibrain_rs::server::{parse_json, JsonVal};

    let bin = env!("CARGO_BIN_EXE_minibrain-rs");
    let dir = std::env::temp_dir().join(format!("minibrain_plan_cli_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let gguf = dir.join("tiny.gguf");
    fs::write(&gguf, build_synthetic_llama_gguf(GgmlType::F16, true)).unwrap();

    let stub = dir.join("planner.sh");
    fs::write(
        &stub,
        "#!/usr/bin/env bash\nprintf '%s\\n' '[{\"title\":\"s1\",\"prompt\":\"first\",\"capability\":\"research\",\"deps\":[]},{\"title\":\"s2\",\"prompt\":\"second\",\"capability\":\"code\",\"deps\":[0]}]'\n",
    )
    .unwrap();
    let peers = dir.join("peers.json");
    fs::write(
        &peers,
        format!(
            "{{\"peers\":[{{\"name\":\"stub-planner\",\"kind\":\"cli\",\"command\":\"bash\",\"args\":[\"{}\"],\"prompt_mode\":\"stdin\",\"capabilities\":[\"planning\"],\"priority\":90,\"enabled\":true}}]}}",
            minibrain_rs::server::json_escape(&stub.display().to_string())
        ),
    )
    .unwrap();
    let board = dir.join("board.json");

    // 1. --plan-mode board with stub planner peer returning a 2-step DAG.
    let out = Command::new(bin)
        .args(["orchestrate", "--model"])
        .arg(&gguf)
        .arg("--peers")
        .arg(&peers)
        .arg("--board")
        .arg(&board)
        .args([
            "--task",
            "plan me",
            "--plan-mode",
            "board",
            "--planner",
            "stub-planner",
            "--max-tokens",
            "4",
            "--temperature",
            "0",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let v = parse_json(String::from_utf8_lossy(&out.stdout).trim()).unwrap();
    let obj = v.as_obj().unwrap();
    assert_eq!(
        obj.get("subtask_count").and_then(JsonVal::as_f64),
        Some(2.0)
    );
    assert_eq!(
        obj.get("failed").and_then(JsonVal::as_arr).unwrap().len(),
        0
    );

    let list = Command::new(bin)
        .args(["board", "list", "--board"])
        .arg(&board)
        .output()
        .unwrap();
    let list_s = String::from_utf8_lossy(&list.stdout);
    assert!(
        list_s.contains("TOTAL=3") && list_s.contains("DONE=3"),
        "{list_s}"
    );

    // 2. --plan-mode llm --plan-strict fails when synthetic model cannot finish a full plan JSON.
    let strict = Command::new(bin)
        .args(["orchestrate", "--model"])
        .arg(&gguf)
        .args([
            "--task",
            "strict fail",
            "--plan-mode",
            "llm",
            "--plan-strict",
            "--max-tokens",
            "4",
            "--temperature",
            "0",
        ])
        .output()
        .unwrap();
    assert!(!strict.status.success(), "expected strict mode to fail");

    // 3. --plan-mode llm without --plan-strict falls back cleanly to rule-based decomposition.
    let fb = Command::new(bin)
        .args(["orchestrate", "--model"])
        .arg(&gguf)
        .args([
            "--task",
            "[research] a ; [code] b",
            "--plan-mode",
            "llm",
            "--max-tokens",
            "4",
            "--temperature",
            "0",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        fb.status.success(),
        "{}",
        String::from_utf8_lossy(&fb.stderr)
    );
    let fb_v = parse_json(String::from_utf8_lossy(&fb.stdout).trim()).unwrap();
    assert_eq!(
        fb_v.as_obj()
            .unwrap()
            .get("subtask_count")
            .and_then(JsonVal::as_f64),
        Some(2.0)
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn agent_config_board_and_mcp_orchestrate_plan_mode() {
    use minibrain_rs::hub::PeerHub;
    use minibrain_rs::mcp::{run_mcp_io, McpConfig};
    use minibrain_rs::server::{parse_json, JsonVal};
    use std::io::Cursor;

    let bin = env!("CARGO_BIN_EXE_minibrain-rs");
    let dir = std::env::temp_dir().join(format!("minibrain_mcp_pm_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let model_path = dir.join("tiny.gguf");
    let board_path = dir.join("board.json");
    let bytes = build_synthetic_llama_gguf(GgmlType::Q4_0, true);
    fs::write(&model_path, &bytes).unwrap();

    // 1. agent-config without --board omits --board; with --board includes it in both fields.
    let plain = Command::new(bin)
        .args(["agent-config", "--model"])
        .arg(&model_path)
        .args(["--port", "9001"])
        .output()
        .unwrap();
    assert!(plain.status.success());
    let plain_str = String::from_utf8_lossy(&plain.stdout);
    assert!(!plain_str.contains("--board"), "{plain_str}");

    let with_b = Command::new(bin)
        .args(["agent-config", "--model"])
        .arg(&model_path)
        .args(["--port", "9001", "--board"])
        .arg(&board_path)
        .output()
        .unwrap();
    assert!(with_b.status.success());
    let wb_str = String::from_utf8_lossy(&with_b.stdout);
    let wb_json = parse_json(&wb_str).unwrap();
    let args = wb_json
        .as_obj()
        .unwrap()
        .get("mcpServers")
        .and_then(JsonVal::as_obj)
        .unwrap()
        .get("minibrain")
        .and_then(JsonVal::as_obj)
        .unwrap()
        .get("args")
        .and_then(JsonVal::as_arr)
        .unwrap();
    let args_s: Vec<&str> = args.iter().filter_map(JsonVal::as_str).collect();
    assert!(args_s.contains(&"--board"), "{args_s:?}");
    let start_cmd = wb_json
        .as_obj()
        .unwrap()
        .get("openai_compatible")
        .and_then(JsonVal::as_obj)
        .unwrap()
        .get("start_command")
        .and_then(JsonVal::as_str)
        .unwrap();
    assert!(start_cmd.contains("--board "), "{start_cmd}");

    // 2. MCP minibrain_orchestrate: invalid plan_mode, strict error, llm fallback.
    let gf = GgufFile::from_bytes(bytes).unwrap();
    let model = LlamaModel::from_gguf(gf, None).unwrap();
    let tok = Tokenizer::from_gguf(model.gguf()).unwrap();
    let mcfg = McpConfig {
        threads: 1,
        default_raw: false,
        seed: 7,
        peers: PeerHub::default(),
        board: Some(board_path),
    };
    let input = concat!(
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"minibrain_orchestrate\",\"arguments\":{\"task\":\"hi\",\"plan_mode\":\"bogus\"}}}\n",
        "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"minibrain_orchestrate\",\"arguments\":{\"task\":\"hi\",\"plan_mode\":\"llm\",\"plan_strict\":true}}}\n",
        "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"minibrain_orchestrate\",\"arguments\":{\"task\":\"[research] a ; [code] b\",\"plan_mode\":\"llm\"}}}\n"
    );
    let mut out = Vec::new();
    run_mcp_io(Cursor::new(input.as_bytes()), &mut out, &model, &tok, &mcfg).unwrap();
    let out_str = String::from_utf8(out).unwrap();
    let lines: Vec<JsonVal> = out_str
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| parse_json(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 3, "{out_str}");
    assert_eq!(
        lines[0]
            .as_obj()
            .unwrap()
            .get("error")
            .and_then(JsonVal::as_obj)
            .and_then(|e| e.get("code"))
            .and_then(JsonVal::as_f64),
        Some(-32602.0)
    );
    assert_eq!(
        lines[1]
            .as_obj()
            .unwrap()
            .get("result")
            .and_then(JsonVal::as_obj)
            .and_then(|r| r.get("isError"))
            .and_then(JsonVal::as_bool),
        Some(true)
    );
    let r2 = lines[2]
        .as_obj()
        .unwrap()
        .get("result")
        .and_then(JsonVal::as_obj)
        .unwrap();
    assert_eq!(r2.get("isError").and_then(JsonVal::as_bool), Some(false));
    let txt = r2.get("content").and_then(JsonVal::as_arr).unwrap()[0]
        .as_obj()
        .unwrap()
        .get("text")
        .and_then(JsonVal::as_str)
        .unwrap();
    let payload = parse_json(txt).unwrap();
    let po = payload.as_obj().unwrap();
    assert_eq!(po.get("plan_mode").and_then(JsonVal::as_str), Some("llm"));
    assert_eq!(
        po.get("planner").and_then(JsonVal::as_str),
        Some("rule-fallback")
    );
    assert_eq!(po.get("subtask_count").and_then(JsonVal::as_f64), Some(2.0));

    let _ = fs::remove_dir_all(&dir);
}
