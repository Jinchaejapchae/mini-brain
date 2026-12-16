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
}
