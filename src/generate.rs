//! The generation loop: batched prompt prefill, then one token at a time.

use crate::model::{KvCache, Logits, Model};
use crate::sampler::{Sampler, SamplerConfig};
use crate::tokenizer::Tokenizer;
use anyhow::Result;
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct GenerateOptions {
    pub max_new_tokens: usize,
    pub sampler: SamplerConfig,
    /// Tokens that end generation (usually the model's EOS ids).
    pub stop_ids: Vec<u32>,
    /// Prompt tokens processed per forward pass.
    pub prefill_batch: usize,
}

#[derive(Debug, Clone, Default)]
pub struct GenerateStats {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_time: Duration,
    pub decode_time: Duration,
}

impl GenerateStats {
    pub fn prefill_tok_per_s(&self) -> f64 {
        self.prompt_tokens as f64 / self.prefill_time.as_secs_f64().max(1e-9)
    }
    /// Decode speed, counting the tokens produced after the first one (the
    /// first comes from the prefill pass).
    pub fn decode_tok_per_s(&self) -> f64 {
        self.generated_tokens.saturating_sub(1) as f64 / self.decode_time.as_secs_f64().max(1e-9)
    }
}

/// Runs the prompt through the model in batches and returns the logits of
/// its last token.
pub fn prefill(
    model: &Model,
    cache: &mut KvCache,
    prompt: &[u32],
    batch: usize,
) -> Result<Vec<f32>> {
    let mut logits = Vec::new();
    for chunk in prompt.chunks(batch.max(1)) {
        logits = model.forward(chunk, cache, Logits::Last)?;
    }
    Ok(logits)
}

/// Generates from `prompt`, calling `on_text` with each new piece of text as
/// soon as it forms complete UTF-8.
pub fn generate(
    model: &Model,
    tokenizer: &Tokenizer,
    prompt: &[u32],
    opts: &GenerateOptions,
    mut on_text: impl FnMut(&str),
) -> Result<(Vec<u32>, GenerateStats)> {
    let capacity = prompt.len() + opts.max_new_tokens;
    let mut cache = model.new_cache(capacity);
    let mut sampler = Sampler::new(opts.sampler.clone());
    let mut stats = GenerateStats {
        prompt_tokens: prompt.len(),
        ..Default::default()
    };

    let t0 = Instant::now();
    let mut logits = prefill(model, &mut cache, prompt, opts.prefill_batch)?;
    stats.prefill_time = t0.elapsed();

    let mut out = Vec::new();
    let mut pending: Vec<u8> = Vec::new();
    let t1 = Instant::now();
    while out.len() < opts.max_new_tokens {
        let next = sampler.sample(&logits);
        out.push(next);
        if opts.stop_ids.contains(&next) {
            break;
        }
        pending.extend(tokenizer.decode_bytes(&[next], true));
        let valid = match std::str::from_utf8(&pending) {
            Ok(_) => pending.len(),
            Err(e) => e.valid_up_to(),
        };
        if valid > 0 {
            on_text(std::str::from_utf8(&pending[..valid]).unwrap());
            pending.drain(..valid);
        }
        if out.len() == opts.max_new_tokens || cache.len() >= cache.capacity() {
            break;
        }
        logits = model.forward(&[next], &mut cache, Logits::Last)?;
    }
    if !pending.is_empty() {
        on_text(&String::from_utf8_lossy(&pending));
    }
    stats.decode_time = t1.elapsed();
    stats.generated_tokens = out.len();
    Ok((out, stats))
}
