use std::fs;
use std::process::Command;

use minibrain_rs::gguf::GgufFile;
use minibrain_rs::model::LlamaModel;
use minibrain_rs::quant::GgmlType;
use minibrain_rs::tokenizer::Tokenizer;

use crate::common::{build_q4_dequantized_f32_gguf, build_synthetic_llama_gguf, temp_gguf_path};

#[test]
fn synthetic_gguf_forward_all_quants_and_threads() {
    use minibrain_rs::quant::dequantize_row_slice;

    let mut f32_logits = Vec::new();
    for (gt, tied) in [
        (GgmlType::F32, true),
        (GgmlType::F32, false),
        (GgmlType::F16, true),
        (GgmlType::Q8_0, true),
        (GgmlType::Q4_0, true),
    ] {
        let bytes = build_synthetic_llama_gguf(gt, tied);
        let gf = GgufFile::from_bytes(bytes).unwrap();
        let model = LlamaModel::from_gguf(gf, None).unwrap();
        let tok = Tokenizer::from_gguf(model.gguf()).unwrap();
        let ids = tok.encode("abc", None, None);
        assert_eq!(ids, vec![256, 257, 99]);
        assert_eq!(tok.decode(&ids), "abc");

        let mut st1 = model.new_state();
        let mut st2 = model.new_state();
        for (pos, &tid) in ids.iter().enumerate() {
            model.forward_token(tid, pos, &mut st1, 1).unwrap();
            model.forward_token(tid, pos, &mut st2, 2).unwrap();
        }
        assert_eq!(st1.logits, st2.logits);
        assert!(st1.logits.iter().all(|v| v.is_finite()));

        if gt == GgmlType::F32 && tied {
            f32_logits = st1.logits.clone();
        } else if tied && !f32_logits.is_empty() {
            if gt == GgmlType::Q4_0 {
                let dot: f32 = st1
                    .logits
                    .iter()
                    .zip(f32_logits.iter())
                    .map(|(a, b)| a * b)
                    .sum();
                let na: f32 = st1.logits.iter().map(|a| a * a).sum::<f32>().sqrt();
                let nb: f32 = f32_logits.iter().map(|b| b * b).sum::<f32>().sqrt();
                let cos = dot / (na * nb).max(1e-12);
                assert!(cos > 0.85, "q4_0 cosine vs f32 too low: {cos}");
            } else {
                let max_diff = st1
                    .logits
                    .iter()
                    .zip(f32_logits.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                let tol = match gt {
                    GgmlType::F16 => 1e-2,
                    GgmlType::Q8_0 => 5e-2,
                    GgmlType::F32 | GgmlType::Q4_0 => 1e-6,
                };
                assert!(
                    max_diff < tol,
                    "{}: max_diff={max_diff} >= {tol}",
                    gt.name()
                );
            }
        }

        // Exact numerical equivalence: Q4_0 / Q8_0 / F16 dot_row MUST match F32 dot of dequantized row
        if gt != GgmlType::F32 {
            let tv = model.gguf().tensor("blk.0.attn_q.weight").unwrap();
            let cols = tv.cols().unwrap();
            let mut deq = vec![0.0_f32; cols];
            let rbytes = gt.row_bytes(cols).unwrap();
            dequantize_row_slice(gt, &tv.bytes[..rbytes], &mut deq);
            let x: Vec<f32> = (0..cols).map(|i| (i as f32) * 0.03 - 0.5).collect();
            let got = minibrain_rs::quant::dot_row(gt, &tv.bytes[..rbytes], &x);
            let want: f32 = deq.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
            assert!(
                (got - want).abs() < 1e-4,
                "{} dot_row vs dequant+f32 diff={}",
                gt.name(),
                (got - want).abs()
            );
        }

        // Context overflow must return Err cleanly
        assert!(model
            .forward_token(256, model.cfg.context_length, &mut st1, 1)
            .is_err());
    }

    // End-to-end full-model parity for Q4_0: running Q4_0 directly must match running an F32 GGUF
    // built from the dequantized Q4_0 weights within < 1e-4 across all logits.
    let q4_gf = GgufFile::from_bytes(build_synthetic_llama_gguf(GgmlType::Q4_0, true)).unwrap();
    let q4_model = LlamaModel::from_gguf(q4_gf, None).unwrap();
    let mut q4_state = q4_model.new_state();
    for (pos, &tid) in [256_u32, 257, 99].iter().enumerate() {
        q4_model.forward_token(tid, pos, &mut q4_state, 1).unwrap();
    }
    let deq_f32_gf = GgufFile::from_bytes(build_q4_dequantized_f32_gguf(&q4_model)).unwrap();
    let deq_model = LlamaModel::from_gguf(deq_f32_gf, None).unwrap();
    let mut deq_state = deq_model.new_state();
    for (pos, &tid) in [256_u32, 257, 99].iter().enumerate() {
        deq_model
            .forward_token(tid, pos, &mut deq_state, 1)
            .unwrap();
    }
    let q4_exact_diff = q4_state
        .logits
        .iter()
        .zip(deq_state.logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        q4_exact_diff < 1e-4,
        "q4_0 vs dequant-f32 exact model diff={q4_exact_diff}"
    );
}

#[test]
fn cli_inspect_tokenize_run_and_error() {
    let bin = env!("CARGO_BIN_EXE_minibrain-rs");
    let path = temp_gguf_path("cli");
    fs::write(&path, build_synthetic_llama_gguf(GgmlType::F16, true)).unwrap();

    let inspect = Command::new(bin)
        .args(["inspect", "--model"])
        .arg(&path)
        .output()
        .unwrap();
    assert!(
        inspect.status.success(),
        "{:?}",
        String::from_utf8_lossy(&inspect.stderr)
    );
    let inspect_out = String::from_utf8_lossy(&inspect.stdout);
    assert!(inspect_out.contains("MODEL_NAME=synthetic-test"));
    assert!(inspect_out.contains("ARCH=llama"));

    let tokenize = Command::new(bin)
        .args(["tokenize", "--model"])
        .arg(&path)
        .args(["--text", "abc", "--json"])
        .output()
        .unwrap();
    assert!(tokenize.status.success());
    assert_eq!(
        String::from_utf8_lossy(&tokenize.stdout).trim(),
        "{\"ids\":[256,257,99]}"
    );

    let run = Command::new(bin)
        .args(["run", "--model"])
        .arg(&path)
        .args([
            "--prompt",
            "abc",
            "--max-tokens",
            "4",
            "--temperature",
            "0",
            "--threads",
            "2",
            "--dump-logits-json",
            "--stats",
        ])
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{:?}",
        String::from_utf8_lossy(&run.stderr)
    );
    let run_out = String::from_utf8_lossy(&run.stdout);
    assert!(run_out.contains("\"ids\":[256,257,99]"));
    assert!(run_out.contains("\"generated_ids\":["));
    let run_err = String::from_utf8_lossy(&run.stderr);
    assert!(run_err.contains("DECODE_TOK_PER_SEC="));

    let missing = Command::new(bin)
        .args(["inspect", "--model", "/nonexistent/minibrain_missing.gguf"])
        .output()
        .unwrap();
    assert!(!missing.status.success());

    let _ = fs::remove_file(&path);
}

#[test]
fn cli_bpe_train_and_encode() {
    let bin = env!("CARGO_BIN_EXE_minibrain-rs");
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("minibrain_rs_bpe_test_{pid}"));
    fs::create_dir_all(&dir).unwrap();

    let corpus_path = dir.join("corpus.txt");
    let tok_path = dir.join("bpe.json");
    let framed_path = dir.join("docs.framed");
    let out_bin = dir.join("tokens.bin");

    let corpus = "작은 모델이 손실을 줄인다. Tiny model lowers loss!\n".repeat(16);
    fs::write(&corpus_path, &corpus).unwrap();

    let train = Command::new(bin)
        .args(["bpe-train", "--input"])
        .arg(&corpus_path)
        .args(["--vocab-size", "320", "--pretok", "gpt2", "--out"])
        .arg(&tok_path)
        .output()
        .unwrap();
    assert!(
        train.status.success(),
        "{:?}",
        String::from_utf8_lossy(&train.stderr)
    );
    let train_out = String::from_utf8_lossy(&train.stdout);
    assert!(train_out.contains("PRETOK=gpt2"));
    assert!(train_out.contains("MERGES="));

    let docs = ["작은 모델이", "Tiny model lowers loss!"];
    let mut framed = Vec::new();
    for d in docs {
        framed.extend_from_slice(&(d.len() as u32).to_le_bytes());
        framed.extend_from_slice(d.as_bytes());
    }
    fs::write(&framed_path, &framed).unwrap();

    let enc = Command::new(bin)
        .args(["bpe-encode", "--tokenizer"])
        .arg(&tok_path)
        .arg("--docs-framed")
        .arg(&framed_path)
        .arg("--out")
        .arg(&out_bin)
        .output()
        .unwrap();
    assert!(
        enc.status.success(),
        "{:?}",
        String::from_utf8_lossy(&enc.stderr)
    );
    let enc_out = String::from_utf8_lossy(&enc.stdout);
    assert!(enc_out.contains("TOKENS="));
    assert!(enc_out.contains(&format!(
        "TARGET_BYTES={}",
        docs[0].len() + 1 + docs[1].len()
    )));
    let bin_bytes = fs::read(&out_bin).unwrap();
    assert!(!bin_bytes.is_empty());
    assert_eq!(bin_bytes.len() % 4, 0);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_chat_interactive_piped() {
    use std::io::Write as _;
    use std::process::Stdio;

    let bin = env!("CARGO_BIN_EXE_minibrain-rs");
    let path = temp_gguf_path("chat_cli");
    fs::write(&path, build_synthetic_llama_gguf(GgmlType::Q4_0, true)).unwrap();

    let mut child = Command::new(bin)
        .args(["chat", "--model"])
        .arg(&path)
        .args([
            "--max-tokens",
            "6",
            "--temperature",
            "0",
            "--ignore-eos",
            "--stats",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(stdin, "abc").unwrap();
        writeln!(stdin, "ab").unwrap();
        writeln!(stdin, "/stats").unwrap();
        writeln!(stdin, "/reset").unwrap();
        writeln!(stdin, "/quit").unwrap();
    }

    let out = child.wait_with_output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stderr={stderr}");
    assert!(stderr.contains("MiniBrain chat ready:"), "stderr={stderr}");
    assert!(stdout.contains("[session reset]"), "stdout={stdout}");
    assert!(stdout.contains("DECODE_TOK_PER_SEC="), "stdout={stdout}");
    // Second turn must reuse a non-zero cached prefix from turn 1.
    let cached_vals: Vec<usize> = stderr
        .lines()
        .filter_map(|ln| {
            ln.split_whitespace()
                .find_map(|tok| tok.strip_prefix("CACHED_PREFIX="))
                .and_then(|v| v.parse::<usize>().ok())
        })
        .collect();
    assert_eq!(cached_vals.len(), 2, "stderr={stderr}");
    assert_eq!(cached_vals[0], 0);
    assert!(
        cached_vals[1] > 0,
        "expected KV-cache prefix reuse on turn 2, got {cached_vals:?}"
    );

    let _ = fs::remove_file(&path);
}

#[test]
fn cli_chat_board_and_plan_mode() {
    use std::io::Write as _;
    use std::process::Stdio;

    let bin = env!("CARGO_BIN_EXE_minibrain-rs");
    let dir = std::env::temp_dir().join(format!("minibrain_chat_board_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let gguf = dir.join("tiny.gguf");
    let board = dir.join("board.json");
    fs::write(&gguf, build_synthetic_llama_gguf(GgmlType::Q4_0, true)).unwrap();

    // Without --board, /board reports that board mode is disabled.
    let mut off_child = Command::new(bin)
        .args(["chat", "--model"])
        .arg(&gguf)
        .args(["--max-tokens", "4", "--temperature", "0"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let stdin = off_child.stdin.as_mut().unwrap();
        writeln!(stdin, "/board").unwrap();
        writeln!(stdin, "/quit").unwrap();
    }
    let off_out = off_child.wait_with_output().unwrap();
    assert!(off_out.status.success());
    let off_stdout = String::from_utf8_lossy(&off_out.stdout);
    assert!(
        off_stdout.contains("[board not enabled;"),
        "off_stdout={off_stdout}"
    );

    // With --board and --plan-mode llm (4 tokens forces rule fallback), /plan writes tasks to board.
    let mut child = Command::new(bin)
        .args(["chat", "--model"])
        .arg(&gguf)
        .arg("--board")
        .arg(&board)
        .args([
            "--plan-mode",
            "llm",
            "--max-tokens",
            "4",
            "--temperature",
            "0",
            "--ignore-eos",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(stdin, "/board").unwrap();
        writeln!(stdin, "/plan [research] first ; [code] second").unwrap();
        writeln!(stdin, "/board").unwrap();
        writeln!(stdin, "/board scorecard").unwrap();
        writeln!(stdin, "/quit").unwrap();
    }
    let out = child.wait_with_output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stderr={stderr}\nstdout={stdout}");
    assert!(board.is_file(), "board file was not created");
    assert!(stdout.contains("TOTAL=0"), "stdout={stdout}");
    assert!(stdout.contains("TOTAL=2"), "stdout={stdout}");
    assert!(stdout.contains("DONE=2"), "stdout={stdout}");
    assert!(
        stdout.contains("SCORECARD empty") || stdout.contains("AGENT"),
        "stdout={stdout}"
    );
    assert!(
        stderr.contains("falling back to rule-based decomposition"),
        "stderr={stderr}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn grammar_constrained_generation_and_plan_prefix_on_synthetic_gguf() {
    use minibrain_rs::chat::{generate_reply_with_grammar, GenerateConfig, InferenceSession};
    use minibrain_rs::grammar::Grammar;
    use minibrain_rs::planner::PLAN_GBNF;
    use minibrain_rs::sampler::SampleConfig;
    use minibrain_rs::server::{parse_json, JsonVal};

    let bytes = build_synthetic_llama_gguf(GgmlType::F16, true);
    let gf = GgufFile::from_bytes(bytes).unwrap();
    let model = LlamaModel::from_gguf(gf, None).unwrap();
    let tok = Tokenizer::from_gguf(model.gguf()).unwrap();
    let prompt_ids = vec![tok.bos_id];

    let g =
        Grammar::parse(r#"root ::= "{\"ok\":" ("true" | "false") ",\"n\":" [0-9] "}""#).unwrap();
    for (seed, temp) in [(1_u64, 0.0_f32), (2, 0.8), (3, 1.5)] {
        let mut session = InferenceSession::new(&model, seed);
        let cfg = GenerateConfig {
            max_tokens: 40,
            sample: SampleConfig {
                temperature: temp,
                top_k: 40,
                top_p: 0.95,
            },
            threads: 1,
            raw_mode: true,
            ignore_eos: true,
        };
        let res = generate_reply_with_grammar(
            &model,
            &tok,
            &mut session,
            &prompt_ids,
            &cfg,
            Some(&g),
            |_| Ok(()),
        )
        .unwrap();
        assert_eq!(res.finish_reason, "stop", "seed={seed} text={:?}", res.text);
        assert!(g.matches_full(&res.text), "seed={seed} text={:?}", res.text);
        let val = parse_json(&res.text).unwrap();
        let obj = val.as_obj().unwrap();
        assert!(obj.get("ok").and_then(JsonVal::as_bool).is_some());
        assert!(obj.get("n").and_then(JsonVal::as_f64).is_some());
    }

    // Even a random-weight model constrained by PLAN_GBNF must begin with valid plan JSON syntax.
    let pg = Grammar::parse(PLAN_GBNF).unwrap();
    let mut session = InferenceSession::new(&model, 9);
    let cfg = GenerateConfig {
        max_tokens: 10,
        sample: SampleConfig {
            temperature: 0.0,
            top_k: 40,
            top_p: 0.95,
        },
        threads: 1,
        raw_mode: true,
        ignore_eos: true,
    };
    let res = generate_reply_with_grammar(
        &model,
        &tok,
        &mut session,
        &prompt_ids,
        &cfg,
        Some(&pg),
        |_| Ok(()),
    )
    .unwrap();
    assert!(
        res.text.starts_with("["),
        "expected PLAN_GBNF prefix starting with '[', got {:?}",
        res.text
    );
    let mut st = pg.start();
    assert!(
        st.advance_bytes(res.text.as_bytes()).is_ok(),
        "PLAN_GBNF rejected generated prefix {:?}",
        res.text
    );
}
