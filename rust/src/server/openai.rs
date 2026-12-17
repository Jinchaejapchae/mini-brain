use std::io::Write;
use std::net::TcpStream;
use std::sync::Mutex;

use crate::chat::{
    encode_messages_fit, generate_reply, ChatMessage, GenerateConfig, InferenceSession,
};
use crate::model::LlamaModel;
use crate::quant::simd_backend_name;
use crate::sampler::SampleConfig;
use crate::tokenizer::Tokenizer;

use super::http::unix_secs;
use super::{json_escape, parse_json, write_json_error, write_response, JsonVal, SharedRuntime};

pub(super) fn handle_chat_completions(
    stream: &mut TcpStream,
    cors: &str,
    body: &[u8],
    model: &LlamaModel,
    tok: &Tokenizer,
    session: &Mutex<InferenceSession>,
    rt: &SharedRuntime,
) {
    let cfg = rt.cfg_snapshot();
    let body_str = match std::str::from_utf8(body) {
        Ok(s) => s,
        Err(_) => {
            write_json_error(stream, 400, "Bad Request", cors, "body must be valid UTF-8");
            return;
        }
    };
    let root = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_json_error(
                stream,
                400,
                "Bad Request",
                cors,
                &format!("invalid JSON: {e}"),
            );
            return;
        }
    };
    let Some(obj) = root.as_obj() else {
        write_json_error(
            stream,
            400,
            "Bad Request",
            cors,
            "JSON root must be an object",
        );
        return;
    };

    let mut messages = Vec::new();
    if let Some(arr) = obj.get("messages").and_then(JsonVal::as_arr) {
        for item in arr {
            let Some(mo) = item.as_obj() else {
                write_json_error(
                    stream,
                    400,
                    "Bad Request",
                    cors,
                    "each message must be an object",
                );
                return;
            };
            let role = mo
                .get("role")
                .and_then(JsonVal::as_str)
                .unwrap_or("user")
                .to_string();
            let content = mo
                .get("content")
                .and_then(JsonVal::as_str)
                .unwrap_or("")
                .to_string();
            messages.push(ChatMessage { role, content });
        }
    }
    if messages.is_empty() {
        write_json_error(
            stream,
            400,
            "Bad Request",
            cors,
            "'messages' must be a non-empty array",
        );
        return;
    }

    let max_tokens = obj
        .get("max_tokens")
        .and_then(JsonVal::as_f64)
        .map(|v| (v.max(1.0) as usize).min(model.cfg.context_length))
        .unwrap_or(128.min(model.cfg.context_length));
    let temperature = obj
        .get("temperature")
        .and_then(JsonVal::as_f64)
        .map(|v| v.max(0.0) as f32)
        .unwrap_or(0.7);
    let top_p = obj
        .get("top_p")
        .and_then(JsonVal::as_f64)
        .map(|v| v.clamp(0.0, 1.0) as f32)
        .unwrap_or(0.95);
    let top_k = obj
        .get("top_k")
        .and_then(JsonVal::as_f64)
        .map(|v| v.max(0.0) as usize)
        .unwrap_or(40);
    let do_stream = obj
        .get("stream")
        .and_then(JsonVal::as_bool)
        .unwrap_or(false);
    let raw_mode = obj
        .get("raw")
        .and_then(JsonVal::as_bool)
        .unwrap_or(cfg.default_raw);
    let seed_val = obj.get("seed").and_then(JsonVal::as_f64);

    let gcfg = GenerateConfig {
        max_tokens,
        sample: SampleConfig {
            temperature,
            top_k,
            top_p,
        },
        threads: cfg.threads,
        raw_mode,
        ignore_eos: false,
    };

    let created = unix_secs();
    let model_esc = json_escape(&model.cfg.name);

    if do_stream {
        let head = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\n{cors}Connection: close\r\n\r\n"
        );
        if stream.write_all(head.as_bytes()).is_err() || stream.flush().is_err() {
            return;
        }
        let (cmpl_id, res) = {
            let mut sess = session.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(sv) = seed_val {
                sess.rng = crate::sampler::Rng::new(sv.max(0.0) as u64);
            }
            let prompt_ids = encode_messages_fit(tok, &messages, raw_mode, sess.state.max_ctx);
            let id = format!("chatcmpl-{created}-{}", prompt_ids.len());
            let r = generate_reply(model, tok, &mut sess, &prompt_ids, &gcfg, |chunk| {
                let payload = format!(
                    "data: {{\"id\":\"{id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model_esc}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
                    json_escape(chunk)
                );
                stream
                    .write_all(payload.as_bytes())
                    .and_then(|_| stream.flush())
                    .map_err(|e| e.to_string())
            });
            rt.record_kv_cache_bytes(sess.state.kv_cache_bytes());
            (id, r)
        };
        if let Ok(r) = res {
            let tok_s = if r.decode_ms > 0.0 {
                (r.generated_tokens as f64) / (r.decode_ms / 1000.0)
            } else {
                0.0
            };
            let done_chunk = format!(
                "data: {{\"id\":\"{cmpl_id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model_esc}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{}\"}}],\"minibrain_stats\":{{\"prompt_tokens\":{},\"cached_prefix_tokens\":{},\"generated_tokens\":{},\"prefill_ms\":{:.2},\"decode_ms\":{:.2},\"tok_per_sec\":{:.2},\"simd\":\"{}\"}}}}\n\ndata: [DONE]\n\n",
                r.finish_reason,
                r.prompt_tokens,
                r.cached_prefix_tokens,
                r.generated_tokens,
                r.prefill_ms,
                r.decode_ms,
                tok_s,
                simd_backend_name(),
            );
            let _ = stream.write_all(done_chunk.as_bytes());
            let _ = stream.flush();
        }
    } else {
        let (cmpl_id, res) = {
            let mut sess = session.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(sv) = seed_val {
                sess.rng = crate::sampler::Rng::new(sv.max(0.0) as u64);
            }
            let prompt_ids = encode_messages_fit(tok, &messages, raw_mode, sess.state.max_ctx);
            let id = format!("chatcmpl-{created}-{}", prompt_ids.len());
            let r = generate_reply(model, tok, &mut sess, &prompt_ids, &gcfg, |_| Ok(()));
            rt.record_kv_cache_bytes(sess.state.kv_cache_bytes());
            (id, r)
        };
        match res {
            Ok(r) => {
                let tok_s = if r.decode_ms > 0.0 {
                    (r.generated_tokens as f64) / (r.decode_ms / 1000.0)
                } else {
                    0.0
                };
                let resp = format!(
                    "{{\"id\":\"{cmpl_id}\",\"object\":\"chat.completion\",\"created\":{created},\"model\":\"{model_esc}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"finish_reason\":\"{}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}},\"minibrain_stats\":{{\"cached_prefix_tokens\":{},\"prefill_ms\":{:.2},\"decode_ms\":{:.2},\"tok_per_sec\":{:.2},\"simd\":\"{}\"}}}}",
                    json_escape(&r.text),
                    r.finish_reason,
                    r.prompt_tokens,
                    r.generated_tokens,
                    r.prompt_tokens + r.generated_tokens,
                    r.cached_prefix_tokens,
                    r.prefill_ms,
                    r.decode_ms,
                    tok_s,
                    simd_backend_name(),
                );
                write_response(
                    stream,
                    200,
                    "OK",
                    "application/json; charset=utf-8",
                    cors,
                    resp.as_bytes(),
                );
            }
            Err(e) => write_json_error(stream, 500, "Internal Server Error", cors, &e),
        }
    }
}

pub(super) fn handle_completions(
    stream: &mut TcpStream,
    cors: &str,
    body: &[u8],
    model: &LlamaModel,
    tok: &Tokenizer,
    session: &Mutex<InferenceSession>,
    rt: &SharedRuntime,
) {
    let cfg = rt.cfg_snapshot();
    let body_str = match std::str::from_utf8(body) {
        Ok(s) => s,
        Err(_) => {
            write_json_error(stream, 400, "Bad Request", cors, "body must be valid UTF-8");
            return;
        }
    };
    let root = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_json_error(
                stream,
                400,
                "Bad Request",
                cors,
                &format!("invalid JSON: {e}"),
            );
            return;
        }
    };
    let Some(obj) = root.as_obj() else {
        write_json_error(
            stream,
            400,
            "Bad Request",
            cors,
            "JSON root must be an object",
        );
        return;
    };
    let Some(prompt) = obj.get("prompt").and_then(JsonVal::as_str) else {
        write_json_error(
            stream,
            400,
            "Bad Request",
            cors,
            "'prompt' must be a string",
        );
        return;
    };

    let max_tokens = obj
        .get("max_tokens")
        .and_then(JsonVal::as_f64)
        .map(|v| (v.max(1.0) as usize).min(model.cfg.context_length))
        .unwrap_or(64.min(model.cfg.context_length));
    let temperature = obj
        .get("temperature")
        .and_then(JsonVal::as_f64)
        .map(|v| v.max(0.0) as f32)
        .unwrap_or(0.7);
    let top_p = obj
        .get("top_p")
        .and_then(JsonVal::as_f64)
        .map(|v| v.clamp(0.0, 1.0) as f32)
        .unwrap_or(0.95);
    let top_k = obj
        .get("top_k")
        .and_then(JsonVal::as_f64)
        .map(|v| v.max(0.0) as usize)
        .unwrap_or(40);
    let seed_val = obj.get("seed").and_then(JsonVal::as_f64);

    let msgs = vec![ChatMessage {
        role: "user".to_string(),
        content: prompt.to_string(),
    }];
    let gcfg = GenerateConfig {
        max_tokens,
        sample: SampleConfig {
            temperature,
            top_k,
            top_p,
        },
        threads: cfg.threads,
        raw_mode: true,
        ignore_eos: false,
    };

    let created = unix_secs();
    let model_esc = json_escape(&model.cfg.name);

    let (cmpl_id, gen_res) = {
        let mut sess = session.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(sv) = seed_val {
            sess.rng = crate::sampler::Rng::new(sv.max(0.0) as u64);
        }
        let prompt_ids = encode_messages_fit(tok, &msgs, true, sess.state.max_ctx);
        let id = format!("cmpl-{created}-{}", prompt_ids.len());
        let r = generate_reply(model, tok, &mut sess, &prompt_ids, &gcfg, |_| Ok(()));
        rt.record_kv_cache_bytes(sess.state.kv_cache_bytes());
        (id, r)
    };

    match gen_res {
        Ok(r) => {
            let resp = format!(
                "{{\"id\":\"{cmpl_id}\",\"object\":\"text_completion\",\"created\":{created},\"model\":\"{model_esc}\",\"choices\":[{{\"index\":0,\"text\":\"{}\",\"finish_reason\":\"{}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
                json_escape(&r.text),
                r.finish_reason,
                r.prompt_tokens,
                r.generated_tokens,
                r.prompt_tokens + r.generated_tokens,
            );
            write_response(
                stream,
                200,
                "OK",
                "application/json; charset=utf-8",
                cors,
                resp.as_bytes(),
            );
        }
        Err(e) => write_json_error(stream, 500, "Internal Server Error", cors, &e),
    }
}
