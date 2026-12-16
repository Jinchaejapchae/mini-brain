//! Shared ChatML formatting, stop-sequence streaming filter, and incremental KV-cache
//! generation engine for `minibrain-rs chat` and `minibrain-rs serve`.

use std::sync::Arc;
use std::time::Instant;

use crate::grammar::Grammar;
use crate::model::{LlamaModel, RunState};
use crate::sampler::{sample, Rng, SampleConfig};
use crate::tokenizer::{Tokenizer, Utf8StreamDecoder};

pub const CHATML_END: &str = "<|im_end|>";

pub const DEFAULT_SYSTEM_PROMPT: &str = "당신은 간결하고 정확한 한국어 추론 모델입니다. \
풀이는 <think>...</think> 안에, 검증 가능한 최종 답만 <answer>...</answer> 안에 쓰세요. \
불필요한 인사나 과장된 표현은 쓰지 마세요.";

pub const COMPACT_SYSTEM_PROMPT: &str =
    "추론 도우미. 충돌 시 시스템 우선. 답은 3문장·목록 5개 이내. \
거절은 이유 한 문장+대안 하나. 모르면 추측 말고 확인 필요라 답함. \
풀이는 <think>...</think>, 답은 <answer>...</answer>";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

pub fn resolve_system_prompt(raw: &str) -> Result<String, String> {
    if raw == "default" {
        return Ok(DEFAULT_SYSTEM_PROMPT.to_string());
    }
    if raw == "compact" {
        return Ok(COMPACT_SYSTEM_PROMPT.to_string());
    }
    let lowered = raw.trim().to_ascii_lowercase();
    if lowered == "default" || lowered == "compact" {
        return Err(format!(
            "{raw:?} looks like a preset name; use exactly 'default' or 'compact'"
        ));
    }
    if raw.trim().is_empty() {
        return Err("system prompt must not be empty".to_string());
    }
    if raw.contains("<|im_start|>") || raw.contains(CHATML_END) {
        return Err("system prompt must not contain ChatML markers".to_string());
    }
    Ok(raw.to_string())
}

pub fn format_chatml(messages: &[ChatMessage]) -> String {
    let mut out = String::new();
    for m in messages {
        out.push_str("<|im_start|>");
        out.push_str(&m.role);
        out.push('\n');
        out.push_str(&m.content);
        out.push_str(CHATML_END);
        out.push('\n');
    }
    out.push_str("<|im_start|>assistant\n");
    out
}

pub fn format_raw_prompt(messages: &[ChatMessage]) -> String {
    for m in messages.iter().rev() {
        if m.role == "user" {
            return m.content.clone();
        }
    }
    messages
        .last()
        .map(|m| m.content.clone())
        .unwrap_or_default()
}

/// Incremental UTF-8 safe stop-marker filter (for ASCII stop strings such as `<|im_end|>`).
pub struct StopFilter {
    stop: String,
    pending: String,
    stopped: bool,
}

impl StopFilter {
    pub fn new(stop: Option<&str>) -> Self {
        Self {
            stop: stop.unwrap_or("").to_string(),
            pending: String::new(),
            stopped: false,
        }
    }

    pub fn push(&mut self, chunk: &str) -> (String, bool) {
        if self.stopped {
            return (String::new(), true);
        }
        if self.stop.is_empty() {
            return (chunk.to_string(), false);
        }
        self.pending.push_str(chunk);
        if let Some(idx) = self.pending.find(&self.stop) {
            let emitted = self.pending[..idx].to_string();
            self.pending.clear();
            self.stopped = true;
            return (emitted, true);
        }
        // Keep the longest suffix of `pending` that could be a prefix of `stop`.
        let max_keep = (self.stop.len() - 1).min(self.pending.len());
        let mut keep = 0_usize;
        for k in (1..=max_keep).rev() {
            let start = self.pending.len() - k;
            if self.pending.is_char_boundary(start) && self.stop.starts_with(&self.pending[start..])
            {
                keep = k;
                break;
            }
        }
        let emit_len = self.pending.len() - keep;
        let emitted = self.pending[..emit_len].to_string();
        if emit_len > 0 {
            self.pending.drain(..emit_len);
        }
        (emitted, false)
    }

    pub fn finish(&mut self) -> String {
        if self.stopped {
            return String::new();
        }
        std::mem::take(&mut self.pending)
    }
}

#[derive(Debug, Clone)]
pub struct GenerateConfig {
    pub max_tokens: usize,
    pub sample: SampleConfig,
    pub threads: usize,
    pub raw_mode: bool,
    pub ignore_eos: bool,
}

#[derive(Debug, Clone)]
pub struct GenerateResult {
    pub text: String,
    pub prompt_tokens: usize,
    pub cached_prefix_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub finish_reason: &'static str,
}

/// Encode messages into prompt token IDs that fit within `max_ctx` (leaving room for generation).
pub fn encode_messages_fit(
    tok: &Tokenizer,
    messages: &[ChatMessage],
    raw_mode: bool,
    max_ctx: usize,
) -> Vec<u32> {
    let budget = max_ctx.saturating_sub(1).max(1);
    let mut trimmed = messages.to_vec();

    loop {
        let prompt = if raw_mode {
            format_raw_prompt(&trimmed)
        } else {
            format_chatml(&trimmed)
        };
        let mut ids = tok.encode(&prompt, None, Some(false));
        if ids.is_empty() {
            ids.push(tok.bos_id);
        }
        if ids.len() <= budget {
            return ids;
        }
        // Drop the oldest non-system message if we have more than one non-system turn.
        let non_sys_count = trimmed.iter().filter(|m| m.role != "system").count();
        if non_sys_count > 1 {
            if let Some(pos) = trimmed.iter().position(|m| m.role != "system") {
                trimmed.remove(pos);
                continue;
            }
        }
        // Single turn still exceeds context: keep BOS + trailing tokens.
        if budget == 1 {
            return vec![ids[0]];
        }
        let mut clipped = Vec::with_capacity(budget);
        clipped.push(ids[0]);
        let tail_start = ids.len() - (budget - 1);
        clipped.extend_from_slice(&ids[tail_start..]);
        return clipped;
    }
}

pub struct InferenceSession {
    pub state: RunState,
    pub cached_tokens: Vec<u32>,
    pub rng: Rng,
}

impl InferenceSession {
    pub fn new(model: &LlamaModel, seed: u64) -> Self {
        Self {
            state: model.new_state(),
            cached_tokens: Vec::new(),
            rng: Rng::new(seed),
        }
    }

    pub fn reset_cache(&mut self) {
        self.cached_tokens.clear();
    }
}

pub fn generate_reply<F>(
    model: &LlamaModel,
    tok: &Tokenizer,
    session: &mut InferenceSession,
    prompt_ids: &[u32],
    cfg: &GenerateConfig,
    on_chunk: F,
) -> Result<GenerateResult, String>
where
    F: FnMut(&str) -> Result<(), String>,
{
    generate_reply_with_grammar(model, tok, session, prompt_ids, cfg, None, on_chunk)
}

pub fn generate_reply_with_grammar<F>(
    model: &LlamaModel,
    tok: &Tokenizer,
    session: &mut InferenceSession,
    prompt_ids: &[u32],
    cfg: &GenerateConfig,
    grammar: Option<&Arc<Grammar>>,
    mut on_chunk: F,
) -> Result<GenerateResult, String>
where
    F: FnMut(&str) -> Result<(), String>,
{
    if prompt_ids.is_empty() {
        return Err("prompt_ids must not be empty".to_string());
    }
    if prompt_ids.len() > session.state.max_ctx {
        return Err(format!(
            "prompt length {} exceeds context_length {}",
            prompt_ids.len(),
            session.state.max_ctx
        ));
    }

    // Reuse KV cache for the longest matching prefix, always recomputing at least the last prompt
    // token so `state.logits` reflects the exact end of `prompt_ids`.
    let mut common = 0_usize;
    let max_common = session
        .cached_tokens
        .len()
        .min(prompt_ids.len().saturating_sub(1));
    while common < max_common && session.cached_tokens[common] == prompt_ids[common] {
        common += 1;
    }

    let t_prefill = Instant::now();
    for (pos, &tid) in prompt_ids.iter().enumerate().skip(common) {
        model.forward_token(tid, pos, &mut session.state, cfg.threads)?;
    }
    let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

    session.cached_tokens.clear();
    session.cached_tokens.extend_from_slice(prompt_ids);

    let stop_marker = if cfg.raw_mode { None } else { Some(CHATML_END) };
    let mut stop_filter = StopFilter::new(stop_marker);
    let mut decoder = Utf8StreamDecoder::new();
    let mut full_text = String::new();
    let mut generated_tokens = 0_usize;
    let mut finish_reason: &'static str = "length";
    let mut gstate = grammar.map(Grammar::start);
    let mut masked = if gstate.is_some() {
        vec![0.0_f32; session.state.logits.len()]
    } else {
        Vec::new()
    };

    let t_decode = Instant::now();
    for step in 0..cfg.max_tokens {
        if gstate.as_ref().is_some_and(|gs| gs.is_done()) {
            finish_reason = "stop";
            break;
        }
        let next_id = if let Some(gs) = gstate.as_ref() {
            masked.copy_from_slice(&session.state.logits);
            gs.mask_logits(&mut masked, tok, (!cfg.ignore_eos).then_some(tok.eos_id))?;
            sample(&masked, &cfg.sample, &mut session.rng)
        } else {
            sample(&session.state.logits, &cfg.sample, &mut session.rng)
        };
        if !cfg.ignore_eos && next_id == tok.eos_id {
            finish_reason = "stop";
            break;
        }
        let raw_bytes = tok.token_raw_bytes(next_id);
        if let Some(gs) = gstate.as_mut() {
            gs.advance_bytes(raw_bytes)?;
        }
        generated_tokens += 1;

        let piece = decoder.push_bytes(raw_bytes);
        let (emitted, hit_stop) = stop_filter.push(&piece);
        if !emitted.is_empty() {
            full_text.push_str(&emitted);
            on_chunk(&emitted)?;
        }
        if hit_stop || gstate.as_ref().is_some_and(|gs| gs.is_done()) {
            finish_reason = "stop";
            break;
        }

        let next_pos = prompt_ids.len() + step;
        if step + 1 < cfg.max_tokens {
            if next_pos >= session.state.max_ctx {
                finish_reason = "length";
                break;
            }
            model.forward_token(next_id, next_pos, &mut session.state, cfg.threads)?;
            session.cached_tokens.push(next_id);
        }
    }

    let tail_utf8 = decoder.flush();
    if !tail_utf8.is_empty() {
        let (emitted, hit_stop) = stop_filter.push(&tail_utf8);
        if !emitted.is_empty() {
            full_text.push_str(&emitted);
            on_chunk(&emitted)?;
        }
        if hit_stop {
            finish_reason = "stop";
        }
    }
    let rem = stop_filter.finish();
    if !rem.is_empty() {
        full_text.push_str(&rem);
        on_chunk(&rem)?;
    }

    let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
    Ok(GenerateResult {
        text: full_text,
        prompt_tokens: prompt_ids.len(),
        cached_prefix_tokens: common,
        generated_tokens,
        prefill_ms,
        decode_ms,
        finish_reason,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_filter_handles_split_marker_and_utf8() {
        let mut f = StopFilter::new(Some(CHATML_END));
        let chunks = ["안녕", "하세요<|", "im_", "end|>뒤는무시"];
        let mut out = String::new();
        let mut stopped = false;
        for ch in chunks {
            let (e, s) = f.push(ch);
            out.push_str(&e);
            if s {
                stopped = true;
                break;
            }
        }
        out.push_str(&f.finish());
        assert!(stopped);
        assert_eq!(out, "안녕하세요");
    }

    #[test]
    fn stop_filter_flushes_partial_non_stop_prefix() {
        let mut f = StopFilter::new(Some(CHATML_END));
        let (e1, s1) = f.push("a<|im");
        let (e2, s2) = f.push("_other>");
        let rem = f.finish();
        assert!(!s1 && !s2);
        assert_eq!(format!("{e1}{e2}{rem}"), "a<|im_other>");
    }

    #[test]
    fn resolve_system_prompt_presets_and_validation() {
        assert_eq!(
            resolve_system_prompt("default").unwrap(),
            DEFAULT_SYSTEM_PROMPT
        );
        assert_eq!(
            resolve_system_prompt("compact").unwrap(),
            COMPACT_SYSTEM_PROMPT
        );
        assert!(resolve_system_prompt("Compact").is_err());
        assert!(resolve_system_prompt("   ").is_err());
        assert!(resolve_system_prompt("hi <|im_end|>").is_err());
        assert_eq!(resolve_system_prompt("Custom").unwrap(), "Custom");
    }

    #[test]
    fn format_chatml_matches_posttrain_contract() {
        let msgs = vec![
            ChatMessage {
                role: "system".to_string(),
                content: "SYS".to_string(),
            },
            ChatMessage {
                role: "user".to_string(),
                content: "안녕".to_string(),
            },
        ];
        assert_eq!(
            format_chatml(&msgs),
            "<|im_start|>system\nSYS<|im_end|>\n<|im_start|>user\n안녕<|im_end|>\n<|im_start|>assistant\n"
        );
    }
}
