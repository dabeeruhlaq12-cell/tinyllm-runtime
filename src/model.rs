//! The Llama decoder: embedding, N transformer blocks, final norm, LM head.
//!
//! Each block is
//!
//! ```text
//! h = x + Wo · Attention(RoPE(Wq · norm(x)), RoPE(Wk · norm(x)), Wv · norm(x))
//! y = h + Wdown · (silu(Wgate · norm(h)) ⊙ Wup · norm(h))
//! ```
//!
//! with RMSNorm, rotary position embeddings in the "rotate half" layout used
//! by Hugging Face checkpoints, and grouped-query attention (several query
//! heads share one key/value head).

use crate::config::Config;
use crate::kernels;
use crate::linear::{Linear, WeightFormat};
use crate::safetensors::SafeTensors;
use crate::threadpool::{self, SyncPtr};
use anyhow::{bail, Context, Result};
use std::path::Path;
use std::sync::Arc;

struct Block {
    attn_norm: Vec<f32>,
    wq: Linear,
    wk: Linear,
    wv: Linear,
    wo: Linear,
    ffn_norm: Vec<f32>,
    w_gate: Linear,
    w_up: Linear,
    w_down: Linear,
}

pub struct Model {
    pub config: Config,
    pub format: WeightFormat,
    embed: Arc<[f32]>,
    blocks: Vec<Block>,
    final_norm: Vec<f32>,
    lm_head: Linear,
    /// True when the LM head is the f32 embedding table itself (tied weights).
    head_shares_embed: bool,
    /// cos/sin of position × frequency, `[max_positions][head_dim / 2]`.
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
}

/// Which positions to compute logits for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Logits {
    /// Only the last token: what generation needs.
    Last,
    /// Every token in the batch: what verification needs.
    All,
}

/// Keys and values of every past position, per layer.
pub struct KvCache {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    len: usize,
    capacity: usize,
}

impl KvCache {
    pub fn new(config: &Config, capacity: usize) -> Self {
        let kv_dim = config.n_kv_heads() * config.head_dim();
        let layer = || vec![0.0f32; capacity * kv_dim];
        KvCache {
            k: (0..config.num_hidden_layers).map(|_| layer()).collect(),
            v: (0..config.num_hidden_layers).map(|_| layer()).collect(),
            len: 0,
            capacity,
        }
    }
    /// Number of positions already processed.
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn capacity(&self) -> usize {
        self.capacity
    }
    pub fn clear(&mut self) {
        self.len = 0;
    }
    pub fn nbytes(&self) -> usize {
        self.k.iter().chain(&self.v).map(|l| l.len() * 4).sum()
    }
}

impl Model {
    /// Loads `config.json` and the safetensors weights from `dir`.
    pub fn load(dir: &Path, format: WeightFormat) -> Result<Self> {
        let config = Config::from_file(&dir.join("config.json"))?;
        let st = SafeTensors::open_dir(dir)?;
        Self::from_safetensors(config, &st, format)
    }

    pub fn from_safetensors(
        config: Config,
        st: &SafeTensors,
        format: WeightFormat,
    ) -> Result<Self> {
        let h = config.hidden_size;
        let hd = config.head_dim();
        let q_dim = config.num_attention_heads * hd;
        let kv_dim = config.n_kv_heads() * hd;
        let inter = config.intermediate_size;
        let vocab = config.vocab_size;

        let vec = |name: &str, len: usize| -> Result<Vec<f32>> { Ok(st.get(name, &[len])?.data) };
        let mat = |name: &str, rows: usize, cols: usize| -> Result<Linear> {
            let t = st.get(name, &[rows, cols])?;
            Linear::new(t.data.into(), rows, cols, format).with_context(|| name.to_string())
        };

        let embed: Arc<[f32]> = st
            .get("model.embed_tokens.weight", &[vocab, h])?
            .data
            .into();
        let mut blocks = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let p = format!("model.layers.{i}");
            blocks.push(Block {
                attn_norm: vec(&format!("{p}.input_layernorm.weight"), h)?,
                wq: mat(&format!("{p}.self_attn.q_proj.weight"), q_dim, h)?,
                wk: mat(&format!("{p}.self_attn.k_proj.weight"), kv_dim, h)?,
                wv: mat(&format!("{p}.self_attn.v_proj.weight"), kv_dim, h)?,
                wo: mat(&format!("{p}.self_attn.o_proj.weight"), h, q_dim)?,
                ffn_norm: vec(&format!("{p}.post_attention_layernorm.weight"), h)?,
                w_gate: mat(&format!("{p}.mlp.gate_proj.weight"), inter, h)?,
                w_up: mat(&format!("{p}.mlp.up_proj.weight"), inter, h)?,
                w_down: mat(&format!("{p}.mlp.down_proj.weight"), h, inter)?,
            });
        }
        let final_norm = vec("model.norm.weight", h)?;
        let untied = st.contains("lm_head.weight") && !config.tie_word_embeddings;
        let lm_head = if untied {
            mat("lm_head.weight", vocab, h)?
        } else {
            Linear::new(embed.clone(), vocab, h, format)?
        };
        let head_shares_embed = !untied && format == WeightFormat::F32;

        // Same arithmetic as Hugging Face: inv_freq = 1 / theta^(2i / d) in f32.
        let half = hd / 2;
        let max_pos = config.max_position_embeddings;
        let mut rope_cos = vec![0.0f32; max_pos * half];
        let mut rope_sin = vec![0.0f32; max_pos * half];
        for i in 0..half {
            let inv_freq = 1.0 / config.rope_theta.powf((2 * i) as f32 / hd as f32);
            for pos in 0..max_pos {
                let angle = pos as f32 * inv_freq;
                rope_cos[pos * half + i] = angle.cos();
                rope_sin[pos * half + i] = angle.sin();
            }
        }

        Ok(Model {
            config,
            format,
            embed,
            blocks,
            final_norm,
            lm_head,
            head_shares_embed,
            rope_cos,
            rope_sin,
        })
    }

    /// Bytes held by the weights in their stored format.
    pub fn nbytes(&self) -> usize {
        let norms: usize = self
            .blocks
            .iter()
            .map(|b| (b.attn_norm.len() + b.ffn_norm.len()) * 4)
            .sum();
        let linears: usize = self
            .blocks
            .iter()
            .map(|b| {
                [&b.wq, &b.wk, &b.wv, &b.wo, &b.w_gate, &b.w_up, &b.w_down]
                    .iter()
                    .map(|l| l.nbytes())
                    .sum::<usize>()
            })
            .sum();
        let head = if self.head_shares_embed {
            0
        } else {
            self.lm_head.nbytes()
        };
        self.embed.len() * 4 + norms + linears + head + self.final_norm.len() * 4
    }

    pub fn new_cache(&self, capacity: usize) -> KvCache {
        KvCache::new(
            &self.config,
            capacity.min(self.config.max_position_embeddings),
        )
    }

    /// Runs `tokens` through the model, appending their keys and values to
    /// `cache`, and returns logits (`vocab_size` per requested position).
    pub fn forward(&self, tokens: &[u32], cache: &mut KvCache, logits: Logits) -> Result<Vec<f32>> {
        let cfg = &self.config;
        let n = tokens.len();
        if n == 0 {
            bail!("forward called with no tokens");
        }
        let start = cache.len;
        if start + n > cache.capacity {
            bail!(
                "context is full: {} + {} tokens exceeds {}",
                start,
                n,
                cache.capacity
            );
        }
        let h = cfg.hidden_size;
        let hd = cfg.head_dim();
        let n_heads = cfg.num_attention_heads;
        let n_kv = cfg.n_kv_heads();
        let q_dim = n_heads * hd;
        let kv_dim = n_kv * hd;
        let inter = cfg.intermediate_size;
        let eps = cfg.rms_norm_eps;

        let mut x = vec![0.0f32; n * h];
        for (t, &tok) in tokens.iter().enumerate() {
            let tok = tok as usize;
            if tok >= cfg.vocab_size {
                bail!(
                    "token id {tok} is outside the vocabulary ({})",
                    cfg.vocab_size
                );
            }
            x[t * h..(t + 1) * h].copy_from_slice(&self.embed[tok * h..(tok + 1) * h]);
        }

        let mut xn = vec![0.0f32; n * h];
        let mut q = vec![0.0f32; n * q_dim];
        let mut k = vec![0.0f32; n * kv_dim];
        let mut v = vec![0.0f32; n * kv_dim];
        let mut attn = vec![0.0f32; n * q_dim];
        let mut proj = vec![0.0f32; n * h];
        let mut gate = vec![0.0f32; n * inter];
        let mut up = vec![0.0f32; n * inter];

        for (layer, b) in self.blocks.iter().enumerate() {
            // Attention.
            rms_norm(&x, &b.attn_norm, eps, &mut xn);
            b.wq.forward(&xn, n, &mut q);
            b.wk.forward(&xn, n, &mut k);
            b.wv.forward(&xn, n, &mut v);
            for t in 0..n {
                let pos = start + t;
                for head in q[t * q_dim..(t + 1) * q_dim].chunks_exact_mut(hd) {
                    self.rope(head, pos);
                }
                for head in k[t * kv_dim..(t + 1) * kv_dim].chunks_exact_mut(hd) {
                    self.rope(head, pos);
                }
            }
            cache.k[layer][start * kv_dim..(start + n) * kv_dim].copy_from_slice(&k);
            cache.v[layer][start * kv_dim..(start + n) * kv_dim].copy_from_slice(&v);
            self.attention(&q, &cache.k[layer], &cache.v[layer], start, n, &mut attn);
            b.wo.forward(&attn, n, &mut proj);
            add_in_place(&mut x, &proj);

            // Feed-forward (SwiGLU).
            rms_norm(&x, &b.ffn_norm, eps, &mut xn);
            b.w_gate.forward(&xn, n, &mut gate);
            b.w_up.forward(&xn, n, &mut up);
            for (gi, ui) in gate.iter_mut().zip(&up) {
                *gi = silu(*gi) * ui;
            }
            b.w_down.forward(&gate, n, &mut proj);
            add_in_place(&mut x, &proj);
        }
        cache.len = start + n;

        let rows: &[f32] = match logits {
            Logits::All => &x,
            Logits::Last => &x[(n - 1) * h..],
        };
        let m = rows.len() / h;
        let mut normed = vec![0.0f32; m * h];
        rms_norm(rows, &self.final_norm, eps, &mut normed);
        let mut out = vec![0.0f32; m * cfg.vocab_size];
        self.lm_head.forward(&normed, m, &mut out);
        Ok(out)
    }

    /// Rotates pairs `(i, i + d/2)` of one head by `pos × inv_freq[i]`.
    fn rope(&self, head: &mut [f32], pos: usize) {
        let half = head.len() / 2;
        let cos = &self.rope_cos[pos * half..(pos + 1) * half];
        let sin = &self.rope_sin[pos * half..(pos + 1) * half];
        let (a, b) = head.split_at_mut(half);
        for i in 0..half {
            let (x0, x1) = (a[i], b[i]);
            a[i] = x0 * cos[i] - x1 * sin[i];
            b[i] = x1 * cos[i] + x0 * sin[i];
        }
    }

    /// Causal attention for `n` new queries starting at position `start`,
    /// reading keys and values for positions `0..=start + t` from the cache.
    /// One task per (token, head) pair.
    fn attention(
        &self,
        q: &[f32],
        kc: &[f32],
        vc: &[f32],
        start: usize,
        n: usize,
        out: &mut [f32],
    ) {
        let cfg = &self.config;
        let hd = cfg.head_dim();
        let n_heads = cfg.num_attention_heads;
        let group = n_heads / cfg.n_kv_heads();
        let kv_dim = cfg.n_kv_heads() * hd;
        let scale = 1.0 / (hd as f32).sqrt();
        let k = kernels::kernels();
        debug_assert_eq!(out.len(), n * n_heads * hd);

        let ptr = SyncPtr(out.as_mut_ptr());
        threadpool::global().for_each(n * n_heads, |i| {
            // SAFETY: task i writes only its own head-sized slice of `out`.
            let o = unsafe { std::slice::from_raw_parts_mut(ptr.get().add(i * hd), hd) };
            let (t, head) = (i / n_heads, i % n_heads);
            let kvh = head / group;
            let qh = &q[t * n_heads * hd + head * hd..][..hd];
            let len = start + t + 1;

            let mut scores: Vec<f32> = (0..len)
                .map(|s| (k.dot_f32)(qh, &kc[s * kv_dim + kvh * hd..][..hd]) * scale)
                .collect();
            softmax(&mut scores);

            o.fill(0.0);
            for (s, &p) in scores.iter().enumerate() {
                (k.axpy)(p, &vc[s * kv_dim + kvh * hd..][..hd], o);
            }
        });
    }

    /// Embedding row for a token (used by tests).
    pub fn embedding(&self, token: u32) -> &[f32] {
        let h = self.config.hidden_size;
        &self.embed[token as usize * h..(token as usize + 1) * h]
    }
}

/// `out = x / rms(x) * weight`, row by row, accumulating in f64 so the norm
/// does not depend on summation order.
fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let h = weight.len();
    for (row, o) in x.chunks_exact(h).zip(out.chunks_exact_mut(h)) {
        let ms = row.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / h as f64;
        let inv = 1.0 / ((ms as f32) + eps).sqrt();
        for ((oi, &xi), &wi) in o.iter_mut().zip(row).zip(weight) {
            *oi = (xi * inv) * wi;
        }
    }
}

fn add_in_place(x: &mut [f32], y: &[f32]) {
    for (a, b) in x.iter_mut().zip(y) {
        *a += b;
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Numerically stable softmax in place.
pub fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    let inv = 1.0 / sum;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_sums_to_one_and_survives_large_inputs() {
        let mut v = vec![1000.0, 1001.0, 999.0];
        softmax(&mut v);
        assert!((v.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(v[1] > v[0] && v[0] > v[2]);
    }

    #[test]
    fn rms_norm_unit_weight_gives_unit_rms() {
        let x = vec![3.0, -4.0, 0.0, 5.0];
        let mut out = vec![0.0; 4];
        rms_norm(&x, &[1.0; 4], 0.0, &mut out);
        let rms = (out.iter().map(|v| v * v).sum::<f32>() / 4.0).sqrt();
        assert!((rms - 1.0).abs() < 1e-6);
    }
}
