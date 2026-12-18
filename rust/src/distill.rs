//! Secret-safe knowledge distillation recorder for MiniBrain.
//!
//! Automatically captures high-quality external/teacher agent responses
//! (`@claude`, `@antigravity`, `@codex`, `@ollama`, `@ollama-reason`, etc.)
//! as ChatML JSONL (`{"messages": [...]}`) compatible with both:
//! - Track A: `python -m minibrain.sft_torch` (self-trained MiniBrain GGUF)
//! - Track B: `scripts/finetune_mlx_mac.sh` (local Apple MLX LoRA fine-tuning)

use std::collections::HashSet;
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::server::{json_escape, parse_json, JsonVal};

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
    // Hugging Face (`hf_` + 30 or more letters/digits) and GitLab (`glpat-` + 20 or more) tokens.
    if has_prefixed_token(text, "hf_", 30, |c| c.is_ascii_alphanumeric())
        || has_prefixed_token(text, "glpat-", 20, |c| {
            c.is_ascii_alphanumeric() || c == '_' || c == '-'
        })
    {
        return true;
    }
    if has_jwt(text) {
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

/// `prefix` (case-insensitive) at a word start, followed by at least `min_len` chars accepted by `ok`.
fn has_prefixed_token(text: &str, prefix: &str, min_len: usize, ok: impl Fn(char) -> bool) -> bool {
    let lower = text.to_ascii_lowercase();
    for (idx, _) in lower.match_indices(prefix) {
        let word_start = text[..idx]
            .chars()
            .next_back()
            .is_none_or(|c| !(c.is_ascii_alphanumeric() || c == '_'));
        if !word_start {
            continue;
        }
        let run = text[idx + prefix.len()..]
            .chars()
            .take_while(|c| ok(*c))
            .count();
        if run >= min_len {
            return true;
        }
    }
    false
}

/// A JSON Web Token: three base64url parts joined by dots, the first starting with `eyJ`.
fn has_jwt(text: &str) -> bool {
    for (idx, _) in text.match_indices("eyJ") {
        let tok: String = text[idx..]
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
            .collect();
        let parts: Vec<&str> = tok.split('.').collect();
        if parts.len() >= 3 && parts[..3].iter().all(|p| p.len() >= 8) {
            return true;
        }
    }
    false
}

/// Personal contact details that must not end up in training data: e-mail addresses and phone
/// numbers (Korean mobile/landline numbers and `+`-prefixed international numbers).
pub fn contains_personal_info(text: &str) -> bool {
    has_email(text) || has_phone_number(text)
}

fn has_email(text: &str) -> bool {
    let b = text.as_bytes();
    for (at, _) in text.match_indices('@') {
        let is_local =
            |c: u8| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_' | b'%' | b'+' | b'-');
        let local = b[..at].iter().rev().take_while(|c| is_local(**c)).count();
        if local == 0 {
            continue;
        }
        let domain: &[u8] = {
            let rest = &b[at + 1..];
            let n = rest
                .iter()
                .take_while(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'-'))
                .count();
            &rest[..n]
        };
        let domain = std::str::from_utf8(domain)
            .unwrap_or("")
            .trim_end_matches('.');
        let labels: Vec<&str> = domain.split('.').collect();
        if labels.len() >= 2
            && labels.iter().all(|l| !l.is_empty())
            && labels
                .last()
                .is_some_and(|tld| tld.len() >= 2 && tld.chars().all(|c| c.is_ascii_alphabetic()))
        {
            return true;
        }
    }
    false
}

/// Reads digit groups joined by single `-`, `.`, ` ` or `)` separators starting at `start`.
/// Returns the groups and the separators, or None when the run touches another digit or letter.
fn digit_groups(b: &[u8], start: usize) -> Option<(Vec<&[u8]>, Vec<u8>)> {
    let mut groups = Vec::new();
    let mut seps = Vec::new();
    let mut i = start;
    loop {
        let s = i;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        if i == s {
            return None;
        }
        groups.push(&b[s..i]);
        if i + 1 < b.len() && matches!(b[i], b'-' | b'.' | b' ' | b')') && b[i + 1].is_ascii_digit()
        {
            seps.push(b[i]);
            i += 1;
            continue;
        }
        if i + 1 < b.len()
            && b[i] == b')'
            && b[i + 1] == b' '
            && b.get(i + 2).is_some_and(|c| c.is_ascii_digit())
        {
            seps.push(b')');
            i += 2;
            continue;
        }
        break;
    }
    if i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
        return None;
    }
    Some((groups, seps))
}

fn has_phone_number(text: &str) -> bool {
    let b = text.as_bytes();
    const MOBILE: &[&[u8]] = &[b"010", b"011", b"016", b"017", b"018", b"019", b"070"];
    for i in 0..b.len() {
        let prev = if i == 0 { None } else { Some(b[i - 1]) };
        let boundary = prev.is_none_or(|c| {
            !(c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-' | b'.' | b'/' | b'+'))
        });
        if b[i] == b'+' && boundary {
            // International: +<country> then at least one more group, 8 to 15 digits in total.
            if let Some((groups, _)) = b
                .get(i + 1)
                .filter(|c| c.is_ascii_digit())
                .and_then(|_| digit_groups(b, i + 1))
            {
                let digits: usize = groups.iter().map(|g| g.len()).sum();
                if groups.len() >= 2 && (8..=15).contains(&digits) {
                    return true;
                }
            }
            continue;
        }
        if b[i] != b'0' || !boundary {
            continue;
        }
        let Some((groups, seps)) = digit_groups(b, i) else {
            continue;
        };
        let mobile = MOBILE.contains(&groups[0]);
        if groups.len() == 1 {
            // 01012345678 written without separators.
            if MOBILE.iter().any(|p| groups[0].starts_with(p))
                && (10..=11).contains(&groups[0].len())
            {
                return true;
            }
            continue;
        }
        if groups.len() != 3 || seps[0] != seps[1] && !(seps[0] == b')') {
            continue;
        }
        let (a, m, l) = (groups[0], groups[1], groups[2]);
        if !(3..=4).contains(&m.len()) || l.len() != 4 {
            continue;
        }
        // Landline area codes: 02, 031-033, 041-044, 051-055, 061-064 (dates like 2026-12-18 never start with 0).
        let landline = a.len() >= 2 && a.len() <= 3 && a[0] == b'0' && matches!(a[1], b'2'..=b'6');
        if mobile || (landline && seps[0] != b'.') {
            return true;
        }
    }
    false
}

fn is_student_peer(teacher: &str) -> bool {
    let t = teacher.trim();
    t.eq_ignore_ascii_case("local-minibrain") || t.eq_ignore_ascii_case("my-mlx")
}

fn has_hangul(s: &str) -> bool {
    s.chars()
        .any(|c| ('\u{AC00}'..='\u{D7A3}').contains(&c) || ('\u{3131}'..='\u{318E}').contains(&c))
}

fn is_kana(c: char) -> bool {
    ('\u{3040}'..='\u{30FF}').contains(&c) || ('\u{FF66}'..='\u{FF9F}').contains(&c)
}

fn is_cyrillic(c: char) -> bool {
    ('\u{0400}'..='\u{04FF}').contains(&c)
}

/// Reject unexpected Japanese kana or Cyrillic leakage in Korean answers unless the prompt itself
/// included or explicitly asked about those scripts (e.g. a translation request).
fn has_unexpected_script_leak(task: &str, visible_reply: &str) -> bool {
    if !has_hangul(task) {
        return false;
    }
    let lower = task.to_ascii_lowercase();
    let allows_jp = task.chars().any(is_kana)
        || task.contains("일본어")
        || task.contains("일어")
        || task.contains("히라가나")
        || task.contains("가타카나")
        || lower.contains("japanese");
    if !allows_jp && visible_reply.chars().any(is_kana) {
        return true;
    }
    let allows_cyr = task.chars().any(is_cyrillic)
        || task.contains("러시아어")
        || task.contains("키릴")
        || lower.contains("russian");
    !allows_cyr && visible_reply.chars().any(is_cyrillic)
}

/// Returns true if a `(handled_by, task, reply)` triple is suitable for knowledge distillation.
pub fn should_distill(handled_by: &str, task: &str, reply: &str) -> bool {
    let teacher = handled_by.trim();
    if teacher.is_empty()
        || is_student_peer(teacher)
        || teacher.to_ascii_lowercase().starts_with("cache(")
    {
        return false;
    }
    let t = task.trim();
    let r = reply.trim();
    let visible = strip_think_blocks(r);
    if t.is_empty() || visible.chars().count() < 8 {
        return false;
    }
    if contains_secret(t) || contains_secret(r) {
        return false;
    }
    if contains_personal_info(t) || contains_personal_info(r) {
        return false;
    }
    if has_unexpected_script_leak(t, &visible) {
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

/// A recalled past teacher Q&A pair shared immediately with local models on the next turn.
#[derive(Debug, Clone)]
pub struct DistillMemoryHit {
    pub teacher: String,
    pub question: String,
    pub answer: String,
    pub score: f64,
}

fn char_bigrams(s: &str) -> HashSet<(char, char)> {
    let chars: Vec<char> = s
        .to_lowercase()
        .chars()
        .filter(|c| c.is_alphanumeric())
        .collect();
    let mut out = HashSet::new();
    for w in chars.windows(2) {
        out.insert((w[0], w[1]));
    }
    out
}

pub(crate) fn strip_think_blocks(text: &str) -> String {
    let mut s = text.to_string();
    loop {
        let lower = s.to_ascii_lowercase();
        let Some(start) = lower.find("<think>") else {
            break;
        };
        if let Some(rel_end) = lower[start + 7..].find("</think>") {
            let end = start + 7 + rel_end + 8;
            s.replace_range(start..end, "");
        } else {
            s.truncate(start);
            break;
        }
    }
    s.trim().to_string()
}

fn clip_chars(s: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for (idx, ch) in s.chars().enumerate() {
        if idx >= max_chars {
            out.push_str("...");
            break;
        }
        out.push(ch);
    }
    out
}

/// Immediately search collected teacher answers (`collected.jsonl`) for relevant knowledge
/// so even a single answer from `@claude` or `@ollama-reason` makes local models smarter
/// on the very next turn (0ms episodic memory sharing).
pub fn search_distill_memory(path: &Path, query: &str, max_hits: usize) -> Vec<DistillMemoryHit> {
    if max_hits == 0 {
        return Vec::new();
    }
    let q_grams = char_bigrams(query);
    if q_grams.is_empty() {
        return Vec::new();
    }
    let Ok(f) = fs::File::open(path) else {
        return Vec::new();
    };

    let mut hits: Vec<DistillMemoryHit> = Vec::new();
    for line in BufReader::new(f).lines().map_while(Result::ok) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(val) = parse_json(trimmed) else {
            continue;
        };
        let Some(obj) = val.as_obj() else {
            continue;
        };
        let teacher = obj
            .get("teacher")
            .and_then(JsonVal::as_str)
            .unwrap_or("teacher")
            .to_string();
        if is_student_peer(&teacher) {
            continue;
        }
        let Some(msgs) = obj.get("messages").and_then(JsonVal::as_arr) else {
            continue;
        };
        let mut q_text = String::new();
        let mut a_text = String::new();
        for m in msgs {
            let Some(mo) = m.as_obj() else {
                continue;
            };
            let role = mo.get("role").and_then(JsonVal::as_str).unwrap_or("");
            let content = mo.get("content").and_then(JsonVal::as_str).unwrap_or("");
            if role == "user" {
                q_text = content.to_string();
            } else if role == "assistant" {
                a_text = content.to_string();
            }
        }
        if q_text.is_empty() || a_text.is_empty() {
            continue;
        }
        let clean_a = strip_think_blocks(&a_text);
        if clean_a.is_empty() || has_unexpected_script_leak(&q_text, &clean_a) {
            continue;
        }
        let cand_q_grams = char_bigrams(&q_text);
        let cand_a_grams = char_bigrams(&clean_a);
        let q_overlap = q_grams.intersection(&cand_q_grams).count();
        let a_overlap = q_grams.intersection(&cand_a_grams).count();
        let q_ratio = (q_overlap as f64) / (q_grams.len() as f64);
        let a_ratio = (a_overlap as f64) / (q_grams.len() as f64);
        let score = q_ratio * 0.75 + a_ratio * 0.25;
        if (q_overlap >= 2 && q_ratio >= 0.34) || (a_overlap >= 3 && score >= 0.38) {
            hits.push(DistillMemoryHit {
                teacher,
                question: clip_chars(&q_text, 100),
                answer: clip_chars(&clean_a, 340),
                score,
            });
        }
    }

    // Prefer highest relevance; break ties by preferring newer entries (later in file).
    hits.reverse();
    hits.sort_by(|a, b| b.score.total_cmp(&a.score));
    hits.truncate(max_hits);
    hits
}

/// Format recalled teacher memory hits as a compact context block for local models.
pub fn format_memory_context(hits: &[DistillMemoryHit]) -> String {
    if hits.is_empty() {
        return String::new();
    }
    let mut out = String::from("[Learned Memory from Specialist Agents]\n");
    for h in hits {
        out.push_str(&format!(
            "- (from @{}) Q: {} | A: {}\n",
            h.teacher, h.question, h.answer
        ));
    }
    out.trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let fake_hf = ["h", "f_", "AbCdEfGhIjKlMnOpQrStUvWxYz01234567"].concat();
        assert!(contains_secret(&fake_hf));
        let fake_gl = ["glp", "at-", "abcDEF0123456789xyzQ"].concat();
        assert!(contains_secret(&fake_gl));
        let fake_jwt = [
            "ey",
            "JhbGciOiJIUzI1NiJ9",
            ".eyJzdWIiOiIxMjM0NTY3ODkwIn0",
            ".dozjgNryP4J3jVmNHl0w5N",
        ]
        .concat();
        assert!(contains_secret(&format!("cookie {fake_jwt}")));
        assert!(!contains_secret("self_hf_loader and the hf_hub module"));
        assert!(!contains_secret("eyJ is how base64 JSON starts"));
    }

    #[test]
    fn personal_info_scanner_blocks_contacts_and_allows_normal_text() {
        assert!(contains_personal_info(
            "메일은 hong.gildong@mail.example.com 로 주세요"
        ));
        assert!(contains_personal_info("연락처 010-1234-5678"));
        assert!(contains_personal_info("연락처 010 1234 5678"));
        assert!(contains_personal_info("연락처 01012345678"));
        assert!(contains_personal_info("회사 02-123-4567"));
        assert!(contains_personal_info("울산 052-123-4567 로 전화"));
        assert!(contains_personal_info("call +1 415 555 0132"));
        assert!(contains_personal_info("+82 10-1234-5678"));
        assert!(!contains_personal_info("@claude 에게 물어봐"));
        assert!(!contains_personal_info(
            "@property 데코레이터와 user@host 표기"
        ));
        assert!(!contains_personal_info(
            "2026-12-18 회의, 버전 0.5.0, 1588-1234"
        ));
        assert!(!contains_personal_info(
            "시드 0123456789 와 3.14159265 와 12,345,678원"
        ));
        assert!(!contains_personal_info("x = 1 + 2, 온도 +25 도"));
        assert!(should_distill(
            "claude",
            "설명해줘",
            "답은 이렇습니다. 자세히 설명하면 길어요."
        ));
        assert!(!should_distill(
            "claude",
            "내 번호 010-1234-5678 저장해",
            "네, 저장했습니다. 다음에 알려드릴게요."
        ));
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
            "<think>내부 생각</think>\n리만 제타 함수의 비자명한 영점의 실수부가 1/2이라는 가설입니다.",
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

        // Instant episodic recall on the very next turn!
        let hits = search_distill_memory(&tmp, "리만 가설 설명해줘", 2);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].teacher, "claude");
        assert!(!hits[0].answer.contains("<think>"));
        assert!(hits[0].answer.contains("1/2"));

        let ctx = format_memory_context(&hits);
        assert!(ctx.contains("from @claude"));

        // Unrelated query should not recall Riemann memory
        let unrelated = search_distill_memory(&tmp, "오늘 점심 메뉴 추천", 2);
        assert!(unrelated.is_empty());

        let _ = fs::remove_file(&tmp);
    }

    #[test]
    fn distill_filter_skips_think_only_and_short_visible_replies() {
        assert!(!should_distill(
            "ollama-reason",
            "리만 가설이란?",
            "<think>아주 긴 내부 사고 과정이지만 최종 답변이 잘려서 없음</think>"
        ));
        assert!(!should_distill(
            "ollama-reason",
            "리만 가설이란?",
            "<think>닫히지 않은 아주 긴 내부 사고 과정"
        ));
        assert!(!should_distill(
            "ollama-reason",
            "리만 가설이란?",
            "<think>아주 긴 내부 사고 과정</think>\n짧음"
        ));
        assert!(should_distill(
            "ollama-reason",
            "리만 가설이란?",
            "<think>짧은 생각</think>\n리만 제타 함수의 영점에 관한 가설입니다."
        ));
        let fake_sk = ["sk", "-", "0123456789abcdef0123"].concat();
        assert!(!should_distill(
            "claude",
            "질문",
            &format!("<think>{fake_sk}</think>\n충분히 긴 일반 답변 텍스트입니다.")
        ));
    }

    #[test]
    fn distill_filter_blocks_student_my_mlx_and_script_leaks() {
        assert!(!should_distill(
            "my-mlx",
            "학습 방법 알려줘",
            "충분히 긴 학생 모델 응답이지만 교사로 저장하면 안 됩니다."
        ));
        assert!(!should_distill(
            "ollama",
            "학습 방법 알려줘",
            "실제 대화나 ロール플레이를 활용해 보세요."
        ));
        assert!(!should_distill(
            "ollama",
            "검토 결과 알려줘",
            "계산에 아рифмет적 오류가 있습니다."
        ));
        assert!(should_distill(
            "ollama",
            "안녕하세요를 일본어로 번역해줘",
            "일본어로는 こんにちは라고 합니다."
        ));

        let tmp = std::env::temp_dir().join(format!(
            "minibrain_distill_poison_{}.jsonl",
            std::process::id()
        ));
        let raw = concat!(
            r#"{"messages":[{"role":"user","content":"학습 방법 알려줘"},{"role":"assistant","content":"널은 조사입니다"}],"teacher":"my-mlx"}"#,
            "\n",
            r#"{"messages":[{"role":"user","content":"학습 방법 알려줘"},{"role":"assistant","content":"ロール플레이로 연습하세요"}],"teacher":"ollama"}"#,
            "\n",
            r#"{"messages":[{"role":"user","content":"학습 방법 알려줘"},{"role":"assistant","content":"양질의 데이터를 모아 재학습하세요."}],"teacher":"claude"}"#,
            "\n"
        );
        fs::write(&tmp, raw).unwrap();
        let hits = search_distill_memory(&tmp, "학습 방법 알려줘", 5);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].teacher, "claude");
        let _ = fs::remove_file(&tmp);
    }
}
