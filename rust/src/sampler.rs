//! Deterministic PRNG and greedy / top-k / top-p token sampling.

#[derive(Debug, Clone, Copy)]
pub struct SampleConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
}

impl Default for SampleConfig {
    fn default() -> Self {
        Self {
            temperature: 0.8,
            top_k: 40,
            top_p: 0.95,
        }
    }
}

pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        let s = if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        };
        Self { state: s }
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1_u64 << 24) as f32)
    }
}

pub fn argmax(logits: &[f32]) -> u32 {
    let mut best_i = 0_usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

pub fn sample(logits: &[f32], cfg: &SampleConfig, rng: &mut Rng) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    if cfg.temperature <= 0.0 {
        return argmax(logits);
    }

    let inv_temp = 1.0_f32 / cfg.temperature.max(1e-5);
    let mut cands: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .filter(|&(_, &v)| v.is_finite())
        .map(|(i, &v)| (i, v * inv_temp))
        .collect();
    if cands.is_empty() {
        return argmax(logits);
    }

    let keep_k = if cfg.top_k > 0 {
        cfg.top_k.min(cands.len())
    } else {
        cands.len()
    };
    cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    cands.truncate(keep_k);

    let max_logit = cands[0].1;
    let mut prob_sum = 0.0_f32;
    for (_, score) in &mut cands {
        let p = (*score - max_logit).exp();
        *score = p;
        prob_sum += p;
    }
    if prob_sum <= 0.0 || !prob_sum.is_finite() {
        return cands[0].0 as u32;
    }
    for (_, p) in &mut cands {
        *p /= prob_sum;
    }

    if cfg.top_p > 0.0 && cfg.top_p < 1.0 {
        let mut cum = 0.0_f32;
        let mut cutoff = cands.len();
        for (idx, &(_, p)) in cands.iter().enumerate() {
            cum += p;
            if cum >= cfg.top_p {
                cutoff = idx + 1;
                break;
            }
        }
        cands.truncate(cutoff.max(1));
        let norm: f32 = cands.iter().map(|&(_, p)| p).sum();
        if norm > 0.0 {
            for (_, p) in &mut cands {
                *p /= norm;
            }
        }
    }

    let r = rng.next_f32();
    let mut cdf = 0.0_f32;
    for &(id, p) in &cands {
        cdf += p;
        if r < cdf {
            return id as u32;
        }
    }
    cands[cands.len() - 1].0 as u32
}

/// Greedy decoding that may only copy from a reference text (for answers grounded in looked-up articles).
///
/// The answer must stay a contiguous piece of `reference` that starts where one of its lines starts (one
/// passage per line, its first sentence being the definition), and it may end with `end_mark` once it has
/// reached a sentence end. The model's best allowed token wins, first among its `top_k` choices, else over the
/// whole vocabulary, so the model still decides which passage, how far and when to stop, but cannot
/// misspell what it copies. Mirrors `minibrain.wiki_rag.copy_constrained_generate`.
pub struct CopyConstraint {
    reference: Vec<u8>,
    starts: Vec<usize>,
    end_mark: Vec<u8>,
    out: Vec<u8>,
    in_end: Vec<u8>,
}

impl CopyConstraint {
    pub fn new(reference: &str, end_mark: &str) -> Self {
        let reference = reference.as_bytes().to_vec();
        let mut starts = vec![0_usize];
        for (i, &b) in reference.iter().enumerate() {
            if b == b'\n' && i + 1 < reference.len() {
                starts.push(i + 1);
            }
        }
        Self {
            reference,
            starts,
            end_mark: end_mark.as_bytes().to_vec(),
            out: Vec::new(),
            in_end: Vec::new(),
        }
    }

    fn at_sentence_end(&self) -> bool {
        let t = self.out.trim_ascii_end();
        t.ends_with(b".") || t.ends_with("다.".as_bytes()) || t.ends_with("요.".as_bytes())
    }

    fn copies(&self, piece: &[u8]) -> bool {
        self.starts.iter().any(|&st| {
            self.reference.len() >= st + piece.len()
                && &self.reference[st..st + piece.len()] == piece
        })
    }

    fn extends_end(&self, b: &[u8]) -> bool {
        let mut cand = self.in_end.clone();
        cand.extend_from_slice(b);
        self.end_mark.starts_with(&cand)
    }

    /// Whether `token` (its raw bytes) may come next.
    pub fn allowed(&self, token: &[u8]) -> bool {
        if token.is_empty() {
            return false;
        }
        if !self.in_end.is_empty() {
            return self.extends_end(token);
        }
        if self.at_sentence_end() && self.extends_end(token) {
            return true;
        }
        let mut piece = self.out.clone();
        piece.extend_from_slice(token);
        self.copies(&piece)
    }

    /// The best allowed token for these logits, or None when nothing may follow.
    pub fn pick<'a>(
        &self,
        logits: &[f32],
        top_k: usize,
        token_bytes: impl Fn(u32) -> &'a [u8],
    ) -> Option<u32> {
        let mut order: Vec<usize> = (0..logits.len()).collect();
        let k = top_k.clamp(1, logits.len());
        order.select_nth_unstable_by(k - 1, |&a, &b| logits[b].total_cmp(&logits[a]));
        let mut head: Vec<usize> = order[..k].to_vec();
        head.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        if let Some(&t) = head.iter().find(|&&t| self.allowed(token_bytes(t as u32))) {
            return Some(t as u32);
        }
        (0..logits.len())
            .filter(|&t| self.allowed(token_bytes(t as u32)))
            .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
            .map(|t| t as u32)
    }

    /// Record the chosen token; true once the end mark is complete.
    pub fn push(&mut self, token: &[u8]) -> bool {
        let mut piece = self.out.clone();
        piece.extend_from_slice(token);
        if self.in_end.is_empty() && self.copies(&piece) {
            self.out = piece;
            return false;
        }
        self.in_end.extend_from_slice(token);
        self.in_end == self.end_mark
    }

    /// Whether the end mark has started (tokens from here on are not part of the answer).
    pub fn ending(&self) -> bool {
        !self.in_end.is_empty()
    }

    /// The copied answer so far (without the end mark).
    pub fn answer(&self) -> String {
        String::from_utf8_lossy(&self.out).trim().to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_and_deterministic_sampling() {
        let logits = [-1.0, 2.5, 0.5, 2.5];
        let mut rng = Rng::new(42);
        let id = sample(
            &logits,
            &SampleConfig {
                temperature: 0.0,
                top_k: 4,
                top_p: 1.0,
            },
            &mut rng,
        );
        assert_eq!(id, 1);

        let peaked = [0.0, 0.0, 20.0, 0.0];
        let mut rng_a = Rng::new(7);
        let mut rng_b = Rng::new(7);
        let cfg = SampleConfig {
            temperature: 0.8,
            top_k: 3,
            top_p: 0.9,
        };
        let a = sample(&peaked, &cfg, &mut rng_a);
        let b = sample(&peaked, &cfg, &mut rng_b);
        assert_eq!(a, 2);
        assert_eq!(a, b);
    }

    #[test]
    fn copy_constraint_copies_a_line_start_and_stops_at_end_mark() {
        let reference = "폴리에틸렌은 합성수지이다. 가볍다.\n서울은 수도이다.";
        let mut cc = CopyConstraint::new(reference, "<|im_end|>");
        assert!(cc.allowed("폴리".as_bytes()));
        assert!(cc.allowed("서울".as_bytes()));
        assert!(!cc.allowed("합성".as_bytes())); // not where a line starts
        assert!(!cc.allowed(b"<|im_end|>")); // nothing copied yet
        for piece in ["폴리에틸렌은", " 합성수지", "이다."] {
            assert!(cc.allowed(piece.as_bytes()), "{piece}");
            assert!(!cc.push(piece.as_bytes()));
        }
        assert!(!cc.allowed(" 무거".as_bytes()));
        assert!(cc.allowed(" 가볍".as_bytes()));
        assert!(cc.allowed(b"<|im_"));
        assert!(!cc.push(b"<|im_"));
        assert!(!cc.allowed(" 가볍".as_bytes())); // inside the end mark now
        assert!(cc.push(b"end|>"));
        assert_eq!(cc.answer(), "폴리에틸렌은 합성수지이다.");
    }

    #[test]
    fn copy_constraint_pick_prefers_the_best_allowed_token() {
        let toks: Vec<&[u8]> = vec![b"x", "서울".as_bytes(), "폴리".as_bytes(), b""];
        let cc = CopyConstraint::new("폴리에틸렌이다.\n서울이다.", "<|im_end|>");
        let logits = [9.0, 1.0, 2.0, 5.0];
        assert_eq!(cc.pick(&logits, 2, |t| toks[t as usize]), Some(2)); // "x" and "" are not allowed
        assert_eq!(cc.pick(&logits, 1, |t| toks[t as usize]), Some(2)); // falls back to the whole vocabulary
        let none = [1.0, 1.0, 1.0, 1.0];
        let empty = CopyConstraint::new("", "<|im_end|>");
        assert_eq!(empty.pick(&none, 4, |t| toks[t as usize]), None);
    }
}
