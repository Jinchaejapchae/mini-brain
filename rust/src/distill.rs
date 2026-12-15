//! Secret-safe knowledge distillation recorder for MiniBrain.
//!
//! Automatically captures high-quality external/teacher agent responses
//! (`@claude`, `@antigravity`, `@codex`, `@ollama`, `@ollama-reason`, etc.)
//! as ChatML JSONL (`{"messages": [...]}`) compatible with both:
//! - Track A: `python -m minibrain.sft_torch` (self-trained MiniBrain GGUF)
//! - Track B: `scripts/finetune_mlx_mac.sh` (local Apple MLX LoRA fine-tuning)

use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::server::json_escape;

const DISTILL_SYSTEM_PROMPT: &str =
    "당신은 로컬에서 동작하는 간결하고 정확한 한국어 AI 비서 MiniBrain입니다.";

/// Deterministic secret scanner guarding local distillation files against accidental credential capture.
pub fn contains_secret(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    const LITERAL_MARKERS: &[&str] = &[
        "-----begin ",
        "private key-----",
        "ghp_",
        "gho_",
        "github_pat_",
        "aiza",
        "akia",
        "xoxb-",
        "xoxp-",
    ];
    if LITERAL_MARKERS.iter().any(|m| lower.contains(m)) {
        return true;
    }
    // Check `sk-` followed by >= 16 ASCII token chars (avoids false positives on ordinary prose).
    for (idx, _) in lower.match_indices("sk-") {
        let rest = &text[idx + 3..];
        let run = rest
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
            .count();
        if run >= 16 {
            return true;
        }
    }
    // Check `Authorization: Bearer <token>` style headers (>= 16 token chars).
    for (idx, _) in lower.match_indices("bearer ") {
        let run = text[idx + 7..]
            .trim_start()
            .chars()
            .take_while(|c| {
                c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | '~' | '+' | '/')
            })
            .count();
        if run >= 16 {
            return true;
        }
    }
    // Check `api_key=`, `secret=`, `password=`, `token=` followed by >= 12 non-space chars.
    // A `_`/`-` suffix on the name is allowed (`secret_access_key=`, `token_v2:`), but a
    // letter is not, so prose such as `tokenizer: ...` is not flagged.
    for key in [
        "api_key", "api-key", "apikey", "secret", "password", "token",
    ] {
        for (idx, _) in lower.match_indices(key) {
            let mut after = &text[idx + key.len()..];
            if after.starts_with(['_', '-']) {
                after = after.trim_start_matches(|c: char| {
                    c.is_ascii_alphanumeric() || c == '_' || c == '-'
                });
            }
            let after = after.trim_start();
            let Some(val_part) = after.strip_prefix('=').or_else(|| after.strip_prefix(':')) else {
                continue;
            };
            let val = val_part.trim_start().trim_start_matches(['"', '\'']);
            let run = val
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
                .count();
            if run >= 12 {
                return true;
            }
        }
    }
    false
}

/// Returns true if a `(handled_by, task, reply)` triple is suitable for knowledge distillation.
pub fn should_distill(handled_by: &str, task: &str, reply: &str) -> bool {
    let teacher = handled_by.trim();
    if teacher.is_empty()
        || teacher.eq_ignore_ascii_case("local-minibrain")
        || teacher.to_ascii_lowercase().starts_with("cache(")
    {
        return false;
    }
    let t = task.trim();
    let r = reply.trim();
    if t.is_empty() || r.chars().count() < 8 {
        return false;
    }
    if contains_secret(t) || contains_secret(r) {
        return false;
    }
    true
}

/// Append one secret-safe ChatML JSONL record to `path`.
/// Returns `Ok(true)` if written, `Ok(false)` if skipped by filter.
pub fn append_distill_record(
    path: &Path,
    task: &str,
    reply: &str,
    teacher: &str,
    capability: &str,
) -> Result<bool, String> {
    if !should_distill(teacher, task, reply) {
        return Ok(false);
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed creating distill dir {}: {e}", parent.display()))?;
        }
    }
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let line = format!(
        "{{\"messages\":[{{\"role\":\"system\",\"content\":\"{}\"}},{{\"role\":\"user\",\"content\":\"{}\"}},{{\"role\":\"assistant\",\"content\":\"{}\"}}],\"teacher\":\"{}\",\"capability\":\"{}\",\"ts\":{}}}",
        json_escape(DISTILL_SYSTEM_PROMPT),
        json_escape(task.trim()),
        json_escape(reply.trim()),
        json_escape(teacher.trim()),
        json_escape(capability.trim()),
        ts,
    );
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| format!("failed opening distill file {}: {e}", path.display()))?;
    writeln!(f, "{line}")
        .map_err(|e| format!("failed writing distill file {}: {e}", path.display()))?;
    Ok(true)
}

/// Count valid non-empty JSONL lines currently stored at `path`.
pub fn count_distill_records(path: &Path) -> usize {
    let Ok(f) = fs::File::open(path) else {
        return 0;
    };
    BufReader::new(f)
        .lines()
        .map_while(Result::ok)
        .filter(|l| !l.trim().is_empty())
        .count()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::parse_json;

    #[test]
    fn secret_scanner_blocks_credentials_and_allows_normal_text() {
        assert!(!contains_secret("리만 가설의 핵심 수식을 설명해줘"));
        assert!(!contains_secret("disk-check and task-runner ok"));
        let fake_sk = ["sk", "-", "0123456789abcdef0123"].concat();
        assert!(contains_secret(&format!("key is {fake_sk}")));
        let fake_pw = ["pass", "word=mySuperSecret1234"].concat();
        assert!(contains_secret(&fake_pw));
        let fake_gh = ["gh", "p_abcdefghijklmnopqrstuvwxyz"].concat();
        assert!(contains_secret(&fake_gh));
        let fake_bearer = ["Authorization: Bear", "er eyJhbGciOiJIUzI1NiJ9.abcdefgh"].concat();
        assert!(contains_secret(&fake_bearer));
        let fake_aws = ["aws_secret", "_access_key = wJalrXUtnFEMI0K7MDENG"].concat();
        assert!(contains_secret(&fake_aws));
        let fake_hdr = ["x-api", "-key: abcdef0123456789"].concat();
        assert!(contains_secret(&fake_hdr));
        assert!(!contains_secret("tokenizer: sentencepiece_unigram_model"));
        assert!(!contains_secret("a bearer of good news arrives"));
    }

    #[test]
    fn distill_filter_skips_local_and_cache_and_writes_valid_chatml_jsonl() {
        assert!(!should_distill(
            "local-minibrain",
            "안녕",
            "안녕하세요 반갑습니다!"
        ));
        assert!(!should_distill(
            "cache(claude)",
            "안녕",
            "안녕하세요 반갑습니다!"
        ));
        assert!(!should_distill("claude", "안녕", "짧음"));
        assert!(should_distill(
            "claude",
            "리만 가설이란?",
            "리만 가설은 리만 제타 함수의 비자명한 영점에 관한 가설입니다."
        ));

        let tmp = std::env::temp_dir().join(format!(
            "minibrain_distill_test_{}.jsonl",
            std::process::id()
        ));
        let _ = fs::remove_file(&tmp);
        let wrote = append_distill_record(
            &tmp,
            "리만 가설이란?",
            "리만 제타 함수의 비자명한 영점의 실수부가 1/2이라는 가설입니다.",
            "claude",
            "deep-reasoning",
        )
        .unwrap();
        assert!(wrote);
        assert_eq!(count_distill_records(&tmp), 1);

        let raw = fs::read_to_string(&tmp).unwrap();
        let parsed = parse_json(raw.trim()).unwrap();
        let obj = parsed.as_obj().unwrap();
        assert_eq!(obj.get("teacher").and_then(|v| v.as_str()), Some("claude"));
        assert_eq!(
            obj.get("messages")
                .and_then(|v| v.as_arr())
                .map(|a| a.len()),
            Some(3)
        );
        let _ = fs::remove_file(&tmp);
    }
}
