//! Llama-architecture transformer inference (RMSNorm, interleaved RoPE, GQA, SwiGLU)
//! operating directly on GGUF tensors (F32, F16, Q8_0, Q4_0) with preallocated KV cache.

use crate::gguf::GgufFile;
use crate::quant::{matvec, read_row_f32, GgmlType};

#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub name: String,
    pub context_length: usize,
    pub n_embd: usize,
    pub n_layer: usize,
    pub ffn_hidden: usize,
    pub n_head: usize,
    pub n_kv_head: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub vocab_size: usize,
    pub tied_output: bool,
}

struct LayerWeights {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    q_name: String,
    k_name: String,
    v_name: String,
    o_name: String,
    gate_name: String,
    up_name: String,
    down_name: String,
}

pub struct RunState {
    pub max_ctx: usize,
    x: Vec<f32>,
    xb: Vec<f32>,
    xb2: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    att: Vec<f32>,
    hb: Vec<f32>,
    hb2: Vec<f32>,
    pub logits: Vec<f32>,
    k_cache: Vec<f32>,
    v_cache: Vec<f32>,
}

impl RunState {
    pub fn kv_cache_bytes(&self) -> usize {
        (self.k_cache.len() + self.v_cache.len()) * std::mem::size_of::<f32>()
    }
}

pub struct LlamaModel {
    pub cfg: ModelConfig,
    gguf: GgufFile,
    output_norm: Vec<f32>,
    layers: Vec<LayerWeights>,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    max_rope_pos: usize,
}

fn check_matrix(
    gguf: &GgufFile,
    name: &str,
    want_rows: usize,
    want_cols: usize,
) -> Result<(), String> {
    let tv = gguf.tensor(name)?;
    let cols = tv.cols()?;
    let rows = tv.rows()?;
    if cols != want_cols || rows != want_rows {
        return Err(format!(
            "tensor '{name}' shape [cols={cols}, rows={rows}] != expected [cols={want_cols}, rows={want_rows}]"
        ));
    }
    Ok(())
}

impl LlamaModel {
    pub fn from_gguf(gguf: GgufFile, ctx_override: Option<usize>) -> Result<Self, String> {
        let arch = gguf.get_str("general.architecture")?;
        if arch != "llama" {
            return Err(format!(
                "unsupported GGUF general.architecture '{arch}' (expected 'llama')"
            ));
        }

        let name = gguf
            .get_str("general.name")
            .unwrap_or("minibrain")
            .to_string();
        let trained_ctx = gguf.get_u32("llama.context_length")? as usize;
        let n_embd = gguf.get_u32("llama.embedding_length")? as usize;
        let n_layer = gguf.get_u32("llama.block_count")? as usize;
        let ffn_hidden = gguf.get_u32("llama.feed_forward_length")? as usize;
        let n_head = gguf.get_u32("llama.attention.head_count")? as usize;
        let n_kv_head = gguf
            .get_u32("llama.attention.head_count_kv")
            .unwrap_or(n_head as u32) as usize;
        let rms_eps = gguf
            .get_f32("llama.attention.layer_norm_rms_epsilon")
            .unwrap_or(1e-6);
        let rope_theta = gguf.get_f32("llama.rope.freq_base").unwrap_or(10000.0);

        if n_head == 0 || !n_embd.is_multiple_of(n_head) {
            return Err(format!("invalid n_embd={n_embd} / n_head={n_head}"));
        }
        let head_dim = n_embd / n_head;
        let rope_dim = gguf
            .get_u32("llama.rope.dimension_count")
            .unwrap_or(head_dim as u32) as usize;
        if rope_dim == 0 || rope_dim > head_dim || !rope_dim.is_multiple_of(2) {
            return Err(format!(
                "invalid rope.dimension_count={rope_dim} for head_dim={head_dim}"
            ));
        }
        if n_kv_head == 0 || !n_head.is_multiple_of(n_kv_head) {
            return Err(format!("invalid n_head={n_head} / n_kv_head={n_kv_head}"));
        }

        let emb = gguf.tensor("token_embd.weight")?;
        let vocab_size = match gguf.get_u32("llama.vocab_size") {
            Ok(v) => v as usize,
            Err(_) => emb.rows()?,
        };
        check_matrix(&gguf, "token_embd.weight", vocab_size, n_embd)?;

        let output_norm_tv = gguf.tensor("output_norm.weight")?;
        if output_norm_tv.cols()? != n_embd {
            return Err(format!(
                "output_norm.weight len {} != n_embd {n_embd}",
                output_norm_tv.cols()?
            ));
        }
        let output_norm = output_norm_tv.as_f32_vec()?;

        let tied_output = !gguf.has_tensor("output.weight");
        if !tied_output {
            check_matrix(&gguf, "output.weight", vocab_size, n_embd)?;
        }

        let mut layers = Vec::with_capacity(n_layer);
        let kv_dim = n_kv_head * head_dim;
        for i in 0..n_layer {
            let attn_norm_tv = gguf.tensor(&format!("blk.{i}.attn_norm.weight"))?;
            if attn_norm_tv.cols()? != n_embd {
                return Err(format!("blk.{i}.attn_norm.weight wrong size"));
            }
            let ffn_norm_tv = gguf.tensor(&format!("blk.{i}.ffn_norm.weight"))?;
            if ffn_norm_tv.cols()? != n_embd {
                return Err(format!("blk.{i}.ffn_norm.weight wrong size"));
            }

            let q_name = format!("blk.{i}.attn_q.weight");
            let k_name = format!("blk.{i}.attn_k.weight");
            let v_name = format!("blk.{i}.attn_v.weight");
            let o_name = format!("blk.{i}.attn_output.weight");
            let gate_name = format!("blk.{i}.ffn_gate.weight");
            let up_name = format!("blk.{i}.ffn_up.weight");
            let down_name = format!("blk.{i}.ffn_down.weight");

            check_matrix(&gguf, &q_name, n_embd, n_embd)?;
            check_matrix(&gguf, &k_name, kv_dim, n_embd)?;
            check_matrix(&gguf, &v_name, kv_dim, n_embd)?;
            check_matrix(&gguf, &o_name, n_embd, n_embd)?;
            check_matrix(&gguf, &gate_name, ffn_hidden, n_embd)?;
            check_matrix(&gguf, &up_name, ffn_hidden, n_embd)?;
            check_matrix(&gguf, &down_name, n_embd, ffn_hidden)?;

            layers.push(LayerWeights {
                attn_norm: attn_norm_tv.as_f32_vec()?,
                ffn_norm: ffn_norm_tv.as_f32_vec()?,
                q_name,
                k_name,
                v_name,
                o_name,
                gate_name,
                up_name,
                down_name,
            });
        }

        let context_length = ctx_override.unwrap_or(trained_ctx).max(1);
        let half = rope_dim / 2;
        let mut inv_freq = Vec::with_capacity(half);
        for i in 0..half {
            inv_freq.push(1.0_f64 / rope_theta.powf((2 * i) as f32 / (rope_dim as f32)) as f64);
        }
        let mut rope_cos = Vec::with_capacity(context_length * half);
        let mut rope_sin = Vec::with_capacity(context_length * half);
        for pos in 0..context_length {
            for &freq in &inv_freq {
                let ang = (pos as f64) * freq;
                rope_cos.push(ang.cos() as f32);
                rope_sin.push(ang.sin() as f32);
            }
        }

        Ok(Self {
            cfg: ModelConfig {
                name,
                context_length,
                n_embd,
                n_layer,
                ffn_hidden,
                n_head,
                n_kv_head,
                head_dim,
                rope_dim,
                rope_theta,
                rms_eps,
                vocab_size,
                tied_output,
            },
            gguf,
            output_norm,
            layers,
            rope_cos,
            rope_sin,
            max_rope_pos: context_length,
        })
    }

    pub fn gguf(&self) -> &GgufFile {
        &self.gguf
    }

    pub fn new_state(&self) -> RunState {
        let c = &self.cfg;
        let kv_dim = c.n_kv_head * c.head_dim;
        let cache_elems = c.n_layer * c.context_length * kv_dim;
        RunState {
            max_ctx: c.context_length,
            x: vec![0.0; c.n_embd],
            xb: vec![0.0; c.n_embd],
            xb2: vec![0.0; c.n_embd],
            q: vec![0.0; c.n_embd],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            att: vec![0.0; c.context_length],
            hb: vec![0.0; c.ffn_hidden],
            hb2: vec![0.0; c.ffn_hidden],
            logits: vec![0.0; c.vocab_size],
            k_cache: vec![0.0; cache_elems],
            v_cache: vec![0.0; cache_elems],
        }
    }

    pub fn quant_summary(&self) -> Vec<(String, usize)> {
        let mut counts: std::collections::BTreeMap<&'static str, usize> =
            std::collections::BTreeMap::new();
        for name in &self.gguf.tensor_order {
            if let Ok(tv) = self.gguf.tensor(name) {
                *counts.entry(tv.gtype.name()).or_insert(0) += 1;
            }
        }
        counts
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect()
    }

    fn tensor_matvec(
        &self,
        name: &str,
        rows: usize,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
        threads: usize,
    ) -> Result<(), String> {
        let tv = self.gguf.tensor(name)?;
        matvec(tv.gtype, tv.bytes, rows, cols, x, out, threads)
    }

    pub fn forward_token<'s>(
        &self,
        token_id: u32,
        pos: usize,
        state: &'s mut RunState,
        threads: usize,
    ) -> Result<&'s [f32], String> {
        let c = &self.cfg;
        if (token_id as usize) >= c.vocab_size {
            return Err(format!(
                "token id {token_id} out of vocabulary range 0..{}",
                c.vocab_size
            ));
        }
        if pos >= state.max_ctx || pos >= self.max_rope_pos {
            return Err(format!(
                "position {pos} exceeds context_length {}",
                state.max_ctx
            ));
        }

        let emb = self.gguf.tensor("token_embd.weight")?;
        read_row_f32(
            emb.gtype,
            emb.bytes,
            token_id as usize,
            c.n_embd,
            &mut state.x,
        )?;

        let kv_dim = c.n_kv_head * c.head_dim;
        let kv_mul = c.n_head / c.n_kv_head;
        let inv_sqrt_hd = 1.0_f32 / (c.head_dim as f32).sqrt();
        let half = c.rope_dim / 2;
        let cos_row = &self.rope_cos[pos * half..(pos + 1) * half];
        let sin_row = &self.rope_sin[pos * half..(pos + 1) * half];
        let layer_kv_stride = state.max_ctx * kv_dim;

        for (li, lw) in self.layers.iter().enumerate() {
            rmsnorm(&mut state.xb, &state.x, &lw.attn_norm, c.rms_eps);

            self.tensor_matvec(
                &lw.q_name,
                c.n_embd,
                c.n_embd,
                &state.xb,
                &mut state.q,
                threads,
            )?;
            self.tensor_matvec(
                &lw.k_name,
                kv_dim,
                c.n_embd,
                &state.xb,
                &mut state.k,
                threads,
            )?;
            self.tensor_matvec(
                &lw.v_name,
                kv_dim,
                c.n_embd,
                &state.xb,
                &mut state.v,
                threads,
            )?;

            apply_rope_interleaved(&mut state.q, c.n_head, c.head_dim, cos_row, sin_row);
            apply_rope_interleaved(&mut state.k, c.n_kv_head, c.head_dim, cos_row, sin_row);

            let cache_base = li * layer_kv_stride;
            let cur_off = cache_base + pos * kv_dim;
            state.k_cache[cur_off..cur_off + kv_dim].copy_from_slice(&state.k);
            state.v_cache[cur_off..cur_off + kv_dim].copy_from_slice(&state.v);

            for h in 0..c.n_head {
                let q_h = &state.q[h * c.head_dim..(h + 1) * c.head_dim];
                let kv_h = h / kv_mul;
                let k_head_off = kv_h * c.head_dim;

                let mut max_score = f32::NEG_INFINITY;
                for t in 0..=pos {
                    let k_off = cache_base + t * kv_dim + k_head_off;
                    let k_t = &state.k_cache[k_off..k_off + c.head_dim];
                    let score = dot_slice(q_h, k_t) * inv_sqrt_hd;
                    state.att[t] = score;
                    if score > max_score {
                        max_score = score;
                    }
                }

                let mut prob_sum = 0.0_f32;
                for slot in &mut state.att[..=pos] {
                    let p = (*slot - max_score).exp();
                    *slot = p;
                    prob_sum += p;
                }
                let inv_sum = 1.0_f32 / prob_sum;
                for slot in &mut state.att[..=pos] {
                    *slot *= inv_sum;
                }

                let out_h = &mut state.xb[h * c.head_dim..(h + 1) * c.head_dim];
                out_h.fill(0.0);
                for t in 0..=pos {
                    let a = state.att[t];
                    let v_off = cache_base + t * kv_dim + k_head_off;
                    let v_t = &state.v_cache[v_off..v_off + c.head_dim];
                    for d in 0..c.head_dim {
                        out_h[d] += a * v_t[d];
                    }
                }
            }

            self.tensor_matvec(
                &lw.o_name,
                c.n_embd,
                c.n_embd,
                &state.xb,
                &mut state.xb2,
                threads,
            )?;
            for i in 0..c.n_embd {
                state.x[i] += state.xb2[i];
            }

            rmsnorm(&mut state.xb, &state.x, &lw.ffn_norm, c.rms_eps);
            self.tensor_matvec(
                &lw.gate_name,
                c.ffn_hidden,
                c.n_embd,
                &state.xb,
                &mut state.hb,
                threads,
            )?;
            self.tensor_matvec(
                &lw.up_name,
                c.ffn_hidden,
                c.n_embd,
                &state.xb,
                &mut state.hb2,
                threads,
            )?;
            for i in 0..c.ffn_hidden {
                let g = state.hb[i];
                let silu = g / (1.0_f32 + (-g).exp());
                state.hb[i] = silu * state.hb2[i];
            }
            self.tensor_matvec(
                &lw.down_name,
                c.n_embd,
                c.ffn_hidden,
                &state.hb,
                &mut state.xb2,
                threads,
            )?;
            for i in 0..c.n_embd {
                state.x[i] += state.xb2[i];
            }
        }

        rmsnorm(&mut state.xb, &state.x, &self.output_norm, c.rms_eps);
        let out_name = if c.tied_output {
            "token_embd.weight"
        } else {
            "output.weight"
        };
        let out_tv = self.gguf.tensor(out_name)?;
        let out_type: GgmlType = out_tv.gtype;
        matvec(
            out_type,
            out_tv.bytes,
            c.vocab_size,
            c.n_embd,
            &state.xb,
            &mut state.logits,
            threads,
        )?;
        Ok(&state.logits)
    }
}

#[inline]
fn rmsnorm(out: &mut [f32], x: &[f32], w: &[f32], eps: f32) {
    let mut ss = 0.0_f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0_f32 / ((ss / (x.len() as f32)) + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv * w[i];
    }
}

#[inline]
fn apply_rope_interleaved(
    vecs: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    cos_row: &[f32],
    sin_row: &[f32],
) {
    let half = cos_row.len();
    for h in 0..n_heads {
        let vh = &mut vecs[h * head_dim..(h + 1) * head_dim];
        for i in 0..half {
            let c = cos_row[i];
            let s = sin_row[i];
            let v0 = vh[2 * i];
            let v1 = vh[2 * i + 1];
            vh[2 * i] = v0 * c - v1 * s;
            vh[2 * i + 1] = v0 * s + v1 * c;
        }
    }
}

#[inline]
fn dot_slice(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0_f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += x * y;
    }
    sum
}
