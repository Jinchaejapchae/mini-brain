//! End-to-end integration tests constructing synthetic Llama GGUF v3 binaries in all
//! supported tensor types (F32, F16, Q8_0, Q4_0) and testing library + CLI behavior.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use minibrain_rs::gguf::GgufFile;
use minibrain_rs::model::LlamaModel;
use minibrain_rs::quant::{f32_to_f16, GgmlType};
use minibrain_rs::tokenizer::Tokenizer;

fn build_bytes_to_unicode_strings() -> Vec<String> {
    let mut bs: Vec<u32> = Vec::new();
    for b in b'!'..=b'~' {
        bs.push(b as u32);
    }
    for b in 0xA1_u32..=0xAC {
        bs.push(b);
    }
    for b in 0xAE_u32..=0xFF {
        bs.push(b);
    }
    let mut cs = bs.clone();
    let mut extra = 0_u32;
    for b in 0_u32..256 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + extra);
            extra += 1;
        }
    }
    let mut out = vec![String::new(); 256];
    for (&b, &c) in bs.iter().zip(cs.iter()) {
        out[b as usize] = char::from_u32(c).unwrap().to_string();
    }
    out
}

fn push_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
    push_str(buf, k);
    buf.extend_from_slice(&4_u32.to_le_bytes());
    buf.extend_from_slice(&v.to_le_bytes());
}

fn kv_f32(buf: &mut Vec<u8>, k: &str, v: f32) {
    push_str(buf, k);
    buf.extend_from_slice(&6_u32.to_le_bytes());
    buf.extend_from_slice(&v.to_le_bytes());
}

fn kv_bool(buf: &mut Vec<u8>, k: &str, v: bool) {
    push_str(buf, k);
    buf.extend_from_slice(&7_u32.to_le_bytes());
    buf.push(if v { 1 } else { 0 });
}

fn kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
    push_str(buf, k);
    buf.extend_from_slice(&8_u32.to_le_bytes());
    push_str(buf, v);
}

fn kv_str_array(buf: &mut Vec<u8>, k: &str, items: &[String]) {
    push_str(buf, k);
    buf.extend_from_slice(&9_u32.to_le_bytes());
    buf.extend_from_slice(&8_u32.to_le_bytes());
    buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
    for s in items {
        push_str(buf, s);
    }
}

fn kv_i32_array(buf: &mut Vec<u8>, k: &str, items: &[i32]) {
    push_str(buf, k);
    buf.extend_from_slice(&9_u32.to_le_bytes());
    buf.extend_from_slice(&5_u32.to_le_bytes());
    buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
    for &x in items {
        buf.extend_from_slice(&x.to_le_bytes());
    }
}

fn encode_2d(vals: &[f32], gtype: GgmlType) -> Vec<u8> {
    match gtype {
        GgmlType::F32 => vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        GgmlType::F16 => vals
            .iter()
            .flat_map(|v| f32_to_f16(*v).to_le_bytes())
            .collect(),
        GgmlType::Q8_0 => {
            let mut out = Vec::new();
            for blk in vals.as_chunks::<32>().0 {
                let amax = blk.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
                let d = amax / 127.0;
                out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
                let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                for &v in blk {
                    let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
                    out.push(q as u8);
                }
            }
            out
        }
        GgmlType::Q4_0 => {
            let mut out = Vec::new();
            for blk in vals.as_chunks::<32>().0 {
                let amax = blk.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
                let d = amax / 7.0;
                out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
                let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                for j in 0..16 {
                    let q0 = ((blk[j] * inv).round() as i32 + 8).clamp(0, 15) as u8;
                    let q1 = ((blk[j + 16] * inv).round() as i32 + 8).clamp(0, 15) as u8;
                    out.push(q0 | (q1 << 4));
                }
            }
            out
        }
    }
}

fn det_weights(rows: usize, cols: usize, seed: usize) -> Vec<f32> {
    (0..rows * cols)
        .map(|i| (((((i + seed * 13) * 37) % 101) as f32) - 50.0) * 0.008)
        .collect()
}

fn build_synthetic_llama_gguf(gtype: GgmlType, tied: bool) -> Vec<u8> {
    let vocab_size = 288_usize;
    let ctx = 64_usize;
    let n_embd = 64_usize;
    let n_layer = 2_usize;
    let n_head = 4_usize;
    let n_kv_head = 2_usize;
    let ffn_hidden = 160_usize;
    let kv_dim = (n_embd / n_head) * n_kv_head;

    let b2u = build_bytes_to_unicode_strings();
    let mut tokens = vec![String::new(); vocab_size];
    let mut ttypes = vec![5_i32; vocab_size];
    for i in 0..256 {
        tokens[i] = b2u[i].clone();
        ttypes[i] = 1;
    }
    tokens[256] = "<|endoftext|>".to_string();
    ttypes[256] = 3;
    // One merge: b'a' (97) + b'b' (98) -> 257
    tokens[257] = format!("{}{}", tokens[97], tokens[98]);
    ttypes[257] = 1;
    for (idx, tok) in tokens.iter_mut().enumerate().skip(258) {
        *tok = format!("<|unused_{idx}|>");
    }
    let merges = vec![format!("{} {}", tokens[97], tokens[98])];

    let mut kv_buf = Vec::new();
    kv_str(&mut kv_buf, "general.architecture", "llama");
    kv_str(&mut kv_buf, "general.name", "synthetic-test");
    kv_u32(&mut kv_buf, "llama.context_length", ctx as u32);
    kv_u32(&mut kv_buf, "llama.embedding_length", n_embd as u32);
    kv_u32(&mut kv_buf, "llama.block_count", n_layer as u32);
    kv_u32(&mut kv_buf, "llama.feed_forward_length", ffn_hidden as u32);
    kv_u32(&mut kv_buf, "llama.attention.head_count", n_head as u32);
    kv_u32(
        &mut kv_buf,
        "llama.attention.head_count_kv",
        n_kv_head as u32,
    );
    kv_f32(&mut kv_buf, "llama.attention.layer_norm_rms_epsilon", 1e-6);
    kv_f32(&mut kv_buf, "llama.rope.freq_base", 10000.0);
    kv_u32(
        &mut kv_buf,
        "llama.rope.dimension_count",
        (n_embd / n_head) as u32,
    );
    kv_u32(&mut kv_buf, "llama.vocab_size", vocab_size as u32);
    kv_str(&mut kv_buf, "tokenizer.ggml.model", "gpt2");
    kv_str(&mut kv_buf, "tokenizer.ggml.pre", "gpt-2");
    kv_str_array(&mut kv_buf, "tokenizer.ggml.tokens", &tokens);
    kv_i32_array(&mut kv_buf, "tokenizer.ggml.token_type", &ttypes);
    kv_str_array(&mut kv_buf, "tokenizer.ggml.merges", &merges);
    kv_u32(&mut kv_buf, "tokenizer.ggml.bos_token_id", 256);
    kv_u32(&mut kv_buf, "tokenizer.ggml.eos_token_id", 256);
    kv_bool(&mut kv_buf, "tokenizer.ggml.add_bos_token", true);
    kv_bool(&mut kv_buf, "tokenizer.ggml.add_eos_token", false);
    let n_kv = 21_u64;

    let mut tensors: Vec<(String, Vec<usize>, GgmlType, Vec<u8>)> = Vec::new();
    let add_1d =
        |list: &mut Vec<(String, Vec<usize>, GgmlType, Vec<u8>)>, name: String, len: usize| {
            let ones = vec![1.0_f32; len];
            let raw = ones.iter().flat_map(|v| v.to_le_bytes()).collect();
            list.push((name, vec![len], GgmlType::F32, raw));
        };
    let add_2d = |list: &mut Vec<(String, Vec<usize>, GgmlType, Vec<u8>)>,
                  name: String,
                  rows: usize,
                  cols: usize,
                  seed: usize| {
        let w = det_weights(rows, cols, seed);
        list.push((name, vec![cols, rows], gtype, encode_2d(&w, gtype)));
    };

    add_2d(
        &mut tensors,
        "token_embd.weight".to_string(),
        vocab_size,
        n_embd,
        1,
    );
    add_1d(&mut tensors, "output_norm.weight".to_string(), n_embd);
    if !tied {
        add_2d(
            &mut tensors,
            "output.weight".to_string(),
            vocab_size,
            n_embd,
            2,
        );
    }
    for i in 0..n_layer {
        add_1d(&mut tensors, format!("blk.{i}.attn_norm.weight"), n_embd);
        add_2d(
            &mut tensors,
            format!("blk.{i}.attn_q.weight"),
            n_embd,
            n_embd,
            10 + i,
        );
        add_2d(
            &mut tensors,
            format!("blk.{i}.attn_k.weight"),
            kv_dim,
            n_embd,
            20 + i,
        );
        add_2d(
            &mut tensors,
            format!("blk.{i}.attn_v.weight"),
            kv_dim,
            n_embd,
            30 + i,
        );
        add_2d(
            &mut tensors,
            format!("blk.{i}.attn_output.weight"),
            n_embd,
            n_embd,
            40 + i,
        );
        add_1d(&mut tensors, format!("blk.{i}.ffn_norm.weight"), n_embd);
        add_2d(
            &mut tensors,
            format!("blk.{i}.ffn_gate.weight"),
            ffn_hidden,
            n_embd,
            50 + i,
        );
        add_2d(
            &mut tensors,
            format!("blk.{i}.ffn_down.weight"),
            n_embd,
            ffn_hidden,
            60 + i,
        );
        add_2d(
            &mut tensors,
            format!("blk.{i}.ffn_up.weight"),
            ffn_hidden,
            n_embd,
            70 + i,
        );
    }

    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3_u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&n_kv.to_le_bytes());
    out.extend_from_slice(&kv_buf);

    let mut rel_off = 0_usize;
    for (name, ne, gt, data) in &tensors {
        push_str(&mut out, name);
        out.extend_from_slice(&(ne.len() as u32).to_le_bytes());
        for &d in ne {
            out.extend_from_slice(&(d as u64).to_le_bytes());
        }
        out.extend_from_slice(&(*gt as u32).to_le_bytes());
        out.extend_from_slice(&(rel_off as u64).to_le_bytes());
        rel_off += data.len().div_ceil(32) * 32;
    }
    while out.len() % 32 != 0 {
        out.push(0);
    }
    for (_, _, _, data) in &tensors {
        out.extend_from_slice(data);
        while out.len() % 32 != 0 {
            out.push(0);
        }
    }
    out
}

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

fn build_q4_dequantized_f32_gguf(src: &LlamaModel) -> Vec<u8> {
    use minibrain_rs::quant::dequantize_row_slice;

    let gf = src.gguf();
    let b2u = build_bytes_to_unicode_strings();
    let vocab_size = src.cfg.vocab_size;
    let mut tokens = vec![String::new(); vocab_size];
    let mut ttypes = vec![5_i32; vocab_size];
    for i in 0..256 {
        tokens[i] = b2u[i].clone();
        ttypes[i] = 1;
    }
    tokens[256] = "<|endoftext|>".to_string();
    ttypes[256] = 3;
    tokens[257] = format!("{}{}", tokens[97], tokens[98]);
    ttypes[257] = 1;
    for (idx, tok) in tokens.iter_mut().enumerate().skip(258) {
        *tok = format!("<|unused_{idx}|>");
    }
    let merges = vec![format!("{} {}", tokens[97], tokens[98])];

    let mut kv_buf = Vec::new();
    kv_str(&mut kv_buf, "general.architecture", "llama");
    kv_str(&mut kv_buf, "general.name", "synthetic-test");
    kv_u32(
        &mut kv_buf,
        "llama.context_length",
        src.cfg.context_length as u32,
    );
    kv_u32(&mut kv_buf, "llama.embedding_length", src.cfg.n_embd as u32);
    kv_u32(&mut kv_buf, "llama.block_count", src.cfg.n_layer as u32);
    kv_u32(
        &mut kv_buf,
        "llama.feed_forward_length",
        src.cfg.ffn_hidden as u32,
    );
    kv_u32(
        &mut kv_buf,
        "llama.attention.head_count",
        src.cfg.n_head as u32,
    );
    kv_u32(
        &mut kv_buf,
        "llama.attention.head_count_kv",
        src.cfg.n_kv_head as u32,
    );
    kv_f32(
        &mut kv_buf,
        "llama.attention.layer_norm_rms_epsilon",
        src.cfg.rms_eps,
    );
    kv_f32(&mut kv_buf, "llama.rope.freq_base", src.cfg.rope_theta);
    kv_u32(
        &mut kv_buf,
        "llama.rope.dimension_count",
        src.cfg.rope_dim as u32,
    );
    kv_u32(&mut kv_buf, "llama.vocab_size", vocab_size as u32);
    kv_str(&mut kv_buf, "tokenizer.ggml.model", "gpt2");
    kv_str(&mut kv_buf, "tokenizer.ggml.pre", "gpt-2");
    kv_str_array(&mut kv_buf, "tokenizer.ggml.tokens", &tokens);
    kv_i32_array(&mut kv_buf, "tokenizer.ggml.token_type", &ttypes);
    kv_str_array(&mut kv_buf, "tokenizer.ggml.merges", &merges);
    kv_u32(&mut kv_buf, "tokenizer.ggml.bos_token_id", 256);
    kv_u32(&mut kv_buf, "tokenizer.ggml.eos_token_id", 256);
    kv_bool(&mut kv_buf, "tokenizer.ggml.add_bos_token", true);
    kv_bool(&mut kv_buf, "tokenizer.ggml.add_eos_token", false);
    let n_kv = 21_u64;

    let mut tensors: Vec<(String, Vec<usize>, GgmlType, Vec<u8>)> = Vec::new();
    for name in &gf.tensor_order {
        let tv = gf.tensor(name).unwrap();
        let n_elems: usize = tv.ne.iter().product();
        let mut f32_vals = vec![0.0_f32; n_elems];
        dequantize_row_slice(tv.gtype, tv.bytes, &mut f32_vals);
        let raw = f32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        tensors.push((name.clone(), tv.ne.to_vec(), GgmlType::F32, raw));
    }

    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3_u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&n_kv.to_le_bytes());
    out.extend_from_slice(&kv_buf);
    let mut rel_off = 0_usize;
    for (name, ne, gt, data) in &tensors {
        push_str(&mut out, name);
        out.extend_from_slice(&(ne.len() as u32).to_le_bytes());
        for &d in ne {
            out.extend_from_slice(&(d as u64).to_le_bytes());
        }
        out.extend_from_slice(&(*gt as u32).to_le_bytes());
        out.extend_from_slice(&(rel_off as u64).to_le_bytes());
        rel_off += data.len().div_ceil(32) * 32;
    }
    while out.len() % 32 != 0 {
        out.push(0);
    }
    for (_, _, _, data) in &tensors {
        out.extend_from_slice(data);
        while out.len() % 32 != 0 {
            out.push(0);
        }
    }
    out
}

fn temp_gguf_path(name: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!(
        "minibrain_rs_test_{}_{name}.gguf",
        std::process::id()
    ));
    p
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
    if std::env::var_os("MINIBRAIN_REPO_DIR").is_none()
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

#[test]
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
            stub.display()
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
        stub.display()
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
        stub.display()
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
