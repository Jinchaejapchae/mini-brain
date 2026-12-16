//! Cost-reduction cascade engine for MiniBrain:
//! 1. Normalized response cache ($0, 0ms for repeated queries)
//! 2. Smart context compaction (deduplication + tight turn budgeting)
//! 3. Complexity-aware cascade routing (Local/Ollama $0 first, Frontier only for complex tasks)
//! 4. Real-time savings ledger (`GET /v1/savings`) measuring baseline vs actual estimated cost.

use std::collections::{BTreeMap, HashSet, VecDeque};

use crate::hub::{infer_capability, PeerConfig, PeerKind};
use crate::server::{json_escape, parse_json, JsonVal};

/// Reference frontier API pricing (USD per 1M tokens) used for savings estimation.
/// Based on typical frontier reasoning/coding tier ($3/1M input, $15/1M output).
pub const FRONTIER_INPUT_USD_PER_M: f64 = 3.0;
pub const FRONTIER_OUTPUT_USD_PER_M: f64 = 15.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PeerCostTier {
    LocalFree,
    FrontierPaid,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskComplexity {
    Simple,
    Medium,
    Complex,
}

impl TaskComplexity {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Simple => "simple",
            Self::Medium => "medium",
            Self::Complex => "complex",
        }
    }
}

/// Classify whether a configured peer is $0 local compute or paid frontier quota.
pub fn peer_cost_tier(peer: &PeerConfig) -> PeerCostTier {
    let lower = peer.name.to_ascii_lowercase();
    if lower == "local-minibrain"
        || lower == "ollama"
        || lower.starts_with("ollama")
        || lower.contains("mlx")
        || lower.contains("local")
        || lower.contains("lmstudio")
        || lower.contains("llama")
    {
        return PeerCostTier::LocalFree;
    }
    if peer.kind == PeerKind::Http && !peer.allow_remote {
        return PeerCostTier::LocalFree;
    }
    PeerCostTier::FrontierPaid
}

/// Classify task complexity to decide whether $0 local/Ollama can handle it
/// or whether frontier escalation is warranted.
pub fn classify_complexity(task: &str, explicit_capability: Option<&str>) -> TaskComplexity {
    let cap = explicit_capability.unwrap_or_else(|| infer_capability(task));
    if matches!(cap, "code" | "deep-reasoning" | "research") {
        return TaskComplexity::Complex;
    }
    let trimmed = task.trim();
    let char_count = trimmed.chars().count();
    let lower = trimmed.to_ascii_lowercase();

    // Complex structural, academic, math, science, or strategy cues
    const COMPLEX_ASCII: &[&str] = &[
        "step by step",
        "compare",
        "tradeoff",
        "derive",
        "lemma",
        "topology",
        "algebra",
        "integral",
        "matrix",
        "entropy",
        "cryptography",
        "mechanism",
        "strategy",
        "economics",
        "explain why",
    ];
    const COMPLEX_KO: &[&str] = &[
        "비교",
        "아키텍처",
        "최적화",
        "증명",
        "반증",
        "수식",
        "공식",
        "소수",
        "적분",
        "미분",
        "확률",
        "통계",
        "행렬",
        "벡터",
        "위상",
        "기하",
        "대수",
        "엔트로피",
        "열역학",
        "화학",
        "유전자",
        "신경망",
        "트랜스포머",
        "암호학",
        "원리",
        "메커니즘",
        "전략",
        "경제학",
        "어떻게 작동",
    ];
    if char_count > 220
        || trimmed.contains("```")
        || COMPLEX_ASCII.iter().any(|k| lower.contains(k))
        || COMPLEX_KO.iter().any(|k| trimmed.contains(k))
    {
        return TaskComplexity::Complex;
    }
    if char_count <= 60 {
        return TaskComplexity::Simple;
    }
    TaskComplexity::Medium
}

/// True when `kw` occurs in `lower` at the start of a word (not preceded by an ASCII
/// letter or digit), so "now" matches "now"/"nowadays" but not "know"/"snow", and
/// "current" matches "currently" but not "concurrent".
fn contains_word_start(lower: &str, kw: &str) -> bool {
    lower.match_indices(kw).any(|(i, _)| {
        !lower[..i]
            .chars()
            .next_back()
            .is_some_and(|c| c.is_ascii_alphanumeric())
    })
}

/// Returns true if a query is time-sensitive and should bypass response caching.
pub fn is_volatile_query(task: &str) -> bool {
    let lower = task.to_ascii_lowercase();
    ["today", "now", "latest", "current", "weather", "price"]
        .iter()
        .any(|kw| contains_word_start(&lower, kw))
        || task.contains("오늘")
        || task.contains("지금")
        || task.contains("현재")
        || task.contains("실시간")
        || task.contains("날씨")
        || task.contains("주가")
}

/// Normalize a task string for cache lookup (case-insensitive ASCII, collapsed whitespace,
/// stripped trailing punctuation so "안녕?" and "안녕!" share a cache entry).
pub fn normalize_cache_key(task: &str, context: &str) -> String {
    let norm_task: String = task
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .trim_end_matches(['?', '!', '.', '~', '。', '？', '！'])
        .to_ascii_lowercase();
    if context.trim().is_empty() {
        norm_task
    } else {
        // Include only the last non-empty context line so short follow-ups stay context-aware.
        let tail = context
            .lines()
            .rev()
            .map(str::trim)
            .find(|l| !l.is_empty())
            .unwrap_or("")
            .chars()
            .take(80)
            .collect::<String>()
            .to_ascii_lowercase();
        format!("{norm_task}||{tail}")
    }
}

/// Compress conversation context by deduplicating repeated lines, collapsing whitespace,
/// truncating oversized turns, and bounding total character budget.
/// Returns `(compressed_context, chars_saved)`.
pub fn compress_context(raw_context: &str, max_chars: usize) -> (String, usize) {
    let orig_chars = raw_context.chars().count();
    if orig_chars == 0 || max_chars == 0 {
        return (String::new(), orig_chars);
    }
    let mut seen = HashSet::new();
    let mut kept_lines: Vec<String> = Vec::new();
    for line in raw_context.lines() {
        let collapsed: String = line.split_whitespace().collect::<Vec<_>>().join(" ");
        if collapsed.is_empty() {
            continue;
        }
        let dedup_key = collapsed.to_ascii_lowercase();
        if !seen.insert(dedup_key) {
            continue;
        }
        let clipped: String = if collapsed.chars().count() > 220 {
            let mut s: String = collapsed.chars().take(217).collect();
            s.push_str("...");
            s
        } else {
            collapsed
        };
        kept_lines.push(clipped);
    }

    // Keep the most recent lines within `max_chars`.
    let mut selected_rev: Vec<String> = Vec::new();
    let mut used = 0_usize;
    for line in kept_lines.into_iter().rev() {
        let l_chars = line.chars().count();
        let sep = usize::from(!selected_rev.is_empty());
        if used + l_chars + sep > max_chars && !selected_rev.is_empty() {
            break;
        }
        used += l_chars + sep;
        selected_rev.push(line);
    }
    selected_rev.reverse();
    let out = selected_rev.join("\n");
    let out_chars = out.chars().count();
    (out, orig_chars.saturating_sub(out_chars))
}

/// Rough token estimate (~3 chars/token for mixed Korean/English).
#[inline]
pub fn estimate_tokens(text: &str) -> u64 {
    let chars = text.chars().count() as u64;
    chars.div_ceil(3)
}

#[inline]
pub fn estimate_frontier_usd(in_tokens: u64, out_tokens: u64) -> f64 {
    (in_tokens as f64) * (FRONTIER_INPUT_USD_PER_M / 1_000_000.0)
        + (out_tokens as f64) * (FRONTIER_OUTPUT_USD_PER_M / 1_000_000.0)
}

#[derive(Debug, Clone)]
pub struct CachedReply {
    pub reply: String,
    pub original_peer: String,
    pub capability: String,
}

#[derive(Debug, Clone)]
pub struct ResponseCache {
    max_entries: usize,
    entries: VecDeque<(String, CachedReply)>,
}

impl Default for ResponseCache {
    fn default() -> Self {
        Self::new(256)
    }
}

impl ResponseCache {
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            entries: VecDeque::new(),
        }
    }

    pub fn get(&self, key: &str) -> Option<&CachedReply> {
        self.entries
            .iter()
            .rev()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }

    pub fn insert(&mut self, key: String, val: CachedReply) {
        if let Some(pos) = self.entries.iter().position(|(k, _)| k == &key) {
            self.entries.remove(pos);
        }
        if self.entries.len() >= self.max_entries {
            self.entries.pop_front();
        }
        self.entries.push_back((key, val));
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[derive(Debug, Clone, Default)]
pub struct SavingsLedger {
    pub total_requests: u64,
    pub cache_hits: u64,
    pub local_free_hits: u64,
    pub frontier_calls: u64,
    pub tokens_saved_compression: u64,
    pub baseline_usd: f64,
    pub actual_usd: f64,
}

impl SavingsLedger {
    /// Record a completed request and update cumulative savings metrics.
    pub fn record(
        &mut self,
        tier: &str,
        raw_input_tokens: u64,
        sent_input_tokens: u64,
        output_tokens: u64,
    ) {
        self.total_requests += 1;
        let comp_saved = raw_input_tokens.saturating_sub(sent_input_tokens);
        self.tokens_saved_compression += comp_saved;

        let base = estimate_frontier_usd(raw_input_tokens.max(1), output_tokens.max(1));
        self.baseline_usd += base;

        match tier {
            "cache" => {
                self.cache_hits += 1;
            }
            "local-free" => {
                self.local_free_hits += 1;
            }
            _ => {
                self.frontier_calls += 1;
                self.actual_usd +=
                    estimate_frontier_usd(sent_input_tokens.max(1), output_tokens.max(1));
            }
        }
    }

    pub fn saved_usd(&self) -> f64 {
        (self.baseline_usd - self.actual_usd).max(0.0)
    }

    pub fn savings_pct(&self) -> f64 {
        if self.baseline_usd <= 0.0 {
            0.0
        } else {
            (self.saved_usd() / self.baseline_usd) * 100.0
        }
    }

    /// Cost reduction multiplier (`baseline / actual`). When `actual == 0` and requests > 0,
    /// reports `999.0` (virtually infinite / $0 spend).
    pub fn savings_multiplier(&self) -> f64 {
        if self.baseline_usd <= 0.0 {
            1.0
        } else if self.actual_usd <= 1e-12 {
            999.0
        } else {
            (self.baseline_usd / self.actual_usd).min(999.0)
        }
    }

    pub fn to_json(&self, cache_entries: usize) -> String {
        format!(
            "{{\"total_requests\":{},\"cache_hits\":{},\"local_free_hits\":{},\"frontier_calls\":{},\"cache_entries\":{},\"tokens_saved_compression\":{},\"baseline_usd\":{:.6},\"actual_usd\":{:.6},\"saved_usd\":{:.6},\"savings_pct\":{:.2},\"savings_multiplier\":{:.1},\"label\":\"{}\"}}",
            self.total_requests,
            self.cache_hits,
            self.local_free_hits,
            self.frontier_calls,
            cache_entries,
            self.tokens_saved_compression,
            self.baseline_usd,
            self.actual_usd,
            self.saved_usd(),
            self.savings_pct(),
            self.savings_multiplier(),
            json_escape(&format!(
                "{:.1}% ({:.1}x)",
                self.savings_pct(),
                self.savings_multiplier()
            )),
        )
    }
}

/// Neutral prior score returned when an `(agent, capability)` pair has no recorded history.
pub const SCORECARD_PRIOR: f64 = 0.5;

/// Cumulative execution metrics for one `(agent, capability)` pair.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AgentCapStats {
    pub successes: u64,
    pub failures: u64,
    pub total_ms: u64,
    pub total_cost_usd: f64,
    pub last_updated_ms: u64,
}

impl AgentCapStats {
    pub fn total(&self) -> u64 {
        self.successes.saturating_add(self.failures)
    }

    pub fn success_rate(&self) -> f64 {
        let n = self.total();
        if n == 0 {
            0.0
        } else {
            (self.successes as f64) / (n as f64)
        }
    }

    pub fn avg_ms(&self) -> f64 {
        let n = self.total();
        if n == 0 {
            0.0
        } else {
            (self.total_ms as f64) / (n as f64)
        }
    }

    pub fn avg_cost_usd(&self) -> f64 {
        let n = self.total();
        if n == 0 {
            0.0
        } else {
            self.total_cost_usd / (n as f64)
        }
    }

    /// Composite routing score in `[0.0, 1.0]`: Laplace-smoothed reliability minus gentle
    /// latency and cost penalties (up to 0.10 each). Unseen pairs return [`SCORECARD_PRIOR`].
    pub fn score(&self) -> f64 {
        let n = self.total();
        if n == 0 {
            return SCORECARD_PRIOR;
        }
        let reliability = ((self.successes as f64) + 1.0) / ((n as f64) + 2.0);
        let avg_ms = self.avg_ms();
        let speed_penalty = 0.10 * (avg_ms / (avg_ms + 10_000.0));
        let avg_cost = self.avg_cost_usd().max(0.0);
        let cost_penalty = 0.10 * (avg_cost / (avg_cost + 0.01));
        (reliability - speed_penalty - cost_penalty).clamp(0.0, 1.0)
    }
}

fn norm_score_key(agent: &str, capability: &str) -> (String, String) {
    (
        agent.trim().to_ascii_lowercase(),
        capability.trim().to_ascii_lowercase(),
    )
}

/// Per-agent, per-capability performance ledger stored alongside [`SavingsLedger`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AgentScorecard {
    entries: BTreeMap<(String, String), AgentCapStats>,
}

impl AgentScorecard {
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn record(
        &mut self,
        agent: &str,
        capability: &str,
        success: bool,
        elapsed_ms: u64,
        cost_usd: f64,
        now_ms: u64,
    ) {
        let (a, c) = norm_score_key(agent, capability);
        if a.is_empty() || c.is_empty() {
            return;
        }
        let cost = if cost_usd.is_finite() && cost_usd >= 0.0 {
            cost_usd
        } else {
            0.0
        };
        let e = self.entries.entry((a, c)).or_default();
        if success {
            e.successes = e.successes.saturating_add(1);
        } else {
            e.failures = e.failures.saturating_add(1);
        }
        e.total_ms = e.total_ms.saturating_add(elapsed_ms);
        e.total_cost_usd += cost;
        e.last_updated_ms = e.last_updated_ms.max(now_ms);
    }

    pub fn get(&self, agent: &str, capability: &str) -> Option<&AgentCapStats> {
        let key = norm_score_key(agent, capability);
        self.entries.get(&key)
    }

    pub fn score(&self, agent: &str, capability: &str) -> f64 {
        self.get(agent, capability)
            .map(AgentCapStats::score)
            .unwrap_or(SCORECARD_PRIOR)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &str, &AgentCapStats)> {
        self.entries
            .iter()
            .map(|((a, c), s)| (a.as_str(), c.as_str(), s))
    }

    /// Return the highest-scoring agent among `candidates` for `capability`, but only when it
    /// strictly beats [`SCORECARD_PRIOR`] (leaving static priority in charge when unseen).
    pub fn best_agent_for(&self, capability: &str, candidates: &[&str]) -> Option<String> {
        let mut best: Option<(u32, String)> = None;
        let prior_q = (SCORECARD_PRIOR * 1_000_000.0).round() as u32;
        for &cand in candidates {
            let q = (self.score(cand, capability) * 1_000_000.0).round() as u32;
            if q <= prior_q {
                continue;
            }
            let replace = match &best {
                None => true,
                Some((bq, bname)) => q > *bq || (q == *bq && cand < bname.as_str()),
            };
            if replace {
                best = Some((q, cand.to_string()));
            }
        }
        best.map(|(_, name)| name)
    }

    pub fn to_json(&self) -> String {
        let items: Vec<String> = self
            .entries
            .iter()
            .map(|((agent, cap), s)| {
                format!(
                    "{{\"agent\":\"{}\",\"capability\":\"{}\",\"successes\":{},\"failures\":{},\"total\":{},\"success_rate\":{:.4},\"total_ms\":{},\"avg_ms\":{:.1},\"total_cost_usd\":{:.6},\"avg_cost_usd\":{:.6},\"score\":{:.4},\"last_updated_ms\":{}}}",
                    json_escape(agent),
                    json_escape(cap),
                    s.successes,
                    s.failures,
                    s.total(),
                    s.success_rate(),
                    s.total_ms,
                    s.avg_ms(),
                    s.total_cost_usd,
                    s.avg_cost_usd(),
                    s.score(),
                    s.last_updated_ms,
                )
            })
            .collect();
        format!("{{\"entries\":[{}]}}", items.join(","))
    }

    pub fn from_json_str(raw: &str) -> Result<Self, String> {
        let v = parse_json(raw)?;
        Self::from_json_val(&v)
    }

    pub fn from_json_val(v: &JsonVal) -> Result<Self, String> {
        let items = match v {
            JsonVal::Null => return Ok(Self::default()),
            JsonVal::Arr(arr) => arr.as_slice(),
            JsonVal::Obj(map) => match map.get("entries") {
                Some(JsonVal::Arr(arr)) => arr.as_slice(),
                None | Some(JsonVal::Null) => return Ok(Self::default()),
                _ => return Err("scorecard 'entries' must be an array".to_string()),
            },
            _ => return Err("scorecard must be a JSON object or array".to_string()),
        };
        let mut sc = Self::default();
        for item in items {
            let m = item
                .as_obj()
                .ok_or_else(|| "scorecard entry must be an object".to_string())?;
            let agent = m
                .get("agent")
                .and_then(JsonVal::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| "scorecard entry missing 'agent'".to_string())?;
            let cap = m
                .get("capability")
                .and_then(JsonVal::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| "scorecard entry missing 'capability'".to_string())?;
            let as_u64 = |k: &str| -> u64 {
                m.get(k)
                    .and_then(JsonVal::as_f64)
                    .filter(|n| n.is_finite() && *n >= 0.0)
                    .map(|n| n.round() as u64)
                    .unwrap_or(0)
            };
            let total_cost_usd = m
                .get("total_cost_usd")
                .and_then(JsonVal::as_f64)
                .filter(|n| n.is_finite() && *n >= 0.0)
                .unwrap_or(0.0);
            let stats = AgentCapStats {
                successes: as_u64("successes"),
                failures: as_u64("failures"),
                total_ms: as_u64("total_ms"),
                total_cost_usd,
                last_updated_ms: as_u64("last_updated_ms"),
            };
            sc.entries.insert(norm_score_key(agent, cap), stats);
        }
        Ok(sc)
    }
}

/// Estimate execution USD cost for an agent reply using `peer_cost_tier` when available.
pub fn estimate_agent_cost_usd(peer: Option<&PeerConfig>, prompt: &str, reply: &str) -> f64 {
    match peer.map(peer_cost_tier) {
        Some(PeerCostTier::FrontierPaid) => {
            estimate_frontier_usd(estimate_tokens(prompt), estimate_tokens(reply))
        }
        Some(PeerCostTier::LocalFree) | None => 0.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complexity_and_volatile_classification() {
        assert_eq!(classify_complexity("안녕", None), TaskComplexity::Simple);
        assert_eq!(
            classify_complexity("파이썬으로 버그 수정해줘", None),
            TaskComplexity::Complex
        );
        assert_eq!(
            classify_complexity("리만 가설 설명해줘", None),
            TaskComplexity::Complex
        );
        assert_eq!(
            classify_complexity("Explain the Riemann hypothesis", None),
            TaskComplexity::Complex
        );
        assert_eq!(
            classify_complexity("양자 얽힘 원리 알려줘", None),
            TaskComplexity::Complex
        );
        assert_eq!(
            classify_complexity("이 문장을 영어로 번역해줘", None),
            TaskComplexity::Simple
        );
        assert!(is_volatile_query("오늘 날씨 어때?"));
        assert!(!is_volatile_query("Rust 소유권이 뭐야?"));
        // ASCII keywords only count at the start of a word.
        assert!(is_volatile_query("What's the weather now?"));
        assert!(is_volatile_query("BTC price today"));
        assert!(is_volatile_query("Is it currently raining?"));
        assert!(is_volatile_query("nowadays, what's popular"));
        assert!(!is_volatile_query("Do you know Rust?"));
        assert!(!is_volatile_query("Why is snow white?"));
        assert!(!is_volatile_query("Explain concurrent programming"));
        assert!(!is_volatile_query("unknown error in my code"));
    }

    #[test]
    fn context_compression_deduplicates_and_bounds() {
        let raw = "user: hello   world\nuser: hello world\nassistant: ".to_string()
            + &"x".repeat(300)
            + "\nuser: final question";
        let (comp, saved) = compress_context(&raw, 260);
        assert!(saved > 50, "expected significant savings, got {saved}");
        assert!(comp.contains("final question"));
        assert!(comp.chars().count() <= 265);
    }

    #[test]
    fn cache_normalization_and_100x_savings_simulation() {
        let mut cache = ResponseCache::new(16);
        let k1 = normalize_cache_key("  안녕?! ", "");
        let k2 = normalize_cache_key("안녕", "");
        assert_eq!(k1, k2);
        cache.insert(
            k1,
            CachedReply {
                reply: "안녕하세요!".to_string(),
                original_peer: "ollama".to_string(),
                capability: "general".to_string(),
            },
        );
        assert!(cache.get(&k2).is_some());

        // Simulate 100 realistic mixed requests:
        // 40 cache hits ($0), 59 local/Ollama ($0), 1 complex frontier call (compressed 3x)
        let mut ledger = SavingsLedger::default();
        for _ in 0..40 {
            ledger.record("cache", 600, 0, 120);
        }
        for _ in 0..59 {
            ledger.record("local-free", 600, 180, 120);
        }
        ledger.record("frontier", 600, 200, 120);

        assert!(
            ledger.savings_multiplier() >= 100.0,
            "expected >= 100x savings, got {:.2}x (pct={:.2}%)",
            ledger.savings_multiplier(),
            ledger.savings_pct()
        );
        assert!(ledger.savings_pct() >= 99.0);
    }

    #[test]
    fn scorecard_tracks_metrics_ranks_and_roundtrips() {
        let mut sc = AgentScorecard::default();
        assert_eq!(sc.score("claude", "code"), SCORECARD_PRIOR);
        assert_eq!(sc.best_agent_for("code", &["claude", "codex"]), None);

        for i in 0..5 {
            sc.record("Claude", "code", true, 200, 0.0, 100 + i);
            sc.record("slow-coder", "code", true, 40_000, 0.02, 100 + i);
        }
        for i in 0..3 {
            sc.record("claude", "research", false, 500, 0.0, 200 + i);
        }

        assert!(sc.score("claude", "code") > sc.score("slow-coder", "code"));
        assert!(sc.score("slow-coder", "code") > SCORECARD_PRIOR);
        assert!(sc.score("claude", "research") < SCORECARD_PRIOR);
        assert_eq!(
            sc.best_agent_for("code", &["slow-coder", "claude"])
                .as_deref(),
            Some("claude")
        );
        assert_eq!(sc.best_agent_for("research", &["claude"]), None);

        let st = sc.get("claude", "code").unwrap();
        assert_eq!((st.successes, st.failures, st.total()), (5, 0, 5));
        assert!((st.avg_ms() - 200.0).abs() < 1e-6);

        let json = sc.to_json();
        let parsed = AgentScorecard::from_json_str(&json).unwrap();
        assert_eq!(parsed, sc);
    }
}
