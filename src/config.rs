//! Model hyper-parameters, read from a Hugging Face `config.json`.

use anyhow::{bail, Context, Result};
use serde::Deserialize;
use std::path::Path;

/// Architecture parameters for a Llama-family decoder.
///
/// Only the fields the engine uses are parsed. Anything that would change the
/// maths but is not implemented (for example RoPE scaling) is rejected in
/// [`Config::validate`] instead of being silently ignored.
#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    #[serde(default)]
    pub architectures: Vec<String>,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    #[serde(default)]
    pub head_dim: Option<usize>,
    pub vocab_size: usize,
    #[serde(default = "default_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub hidden_act: Option<String>,
    #[serde(default)]
    pub rope_scaling: Option<serde_json::Value>,
    /// Newer `transformers` releases write RoPE settings here instead of in
    /// `rope_theta` / `rope_scaling`.
    #[serde(default)]
    pub rope_parameters: Option<serde_json::Value>,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub mlp_bias: bool,
    #[serde(default)]
    pub bos_token_id: Option<u32>,
    #[serde(default)]
    pub eos_token_id: Option<serde_json::Value>,
}

fn default_eps() -> f32 {
    1e-6
}
fn default_theta() -> f32 {
    10_000.0
}
fn default_max_pos() -> usize {
    2048
}

impl Config {
    pub fn from_file(path: &Path) -> Result<Self> {
        let text =
            std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let mut cfg: Config =
            serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
        cfg.normalise_rope()?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn n_kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    /// Token ids that end generation, as listed in `config.json`.
    pub fn eos_ids(&self) -> Vec<u32> {
        match &self.eos_token_id {
            Some(serde_json::Value::Number(n)) => {
                n.as_u64().map(|v| vec![v as u32]).unwrap_or_default()
            }
            Some(serde_json::Value::Array(a)) => a
                .iter()
                .filter_map(|v| v.as_u64().map(|v| v as u32))
                .collect(),
            _ => Vec::new(),
        }
    }

    /// Folds `rope_parameters` into `rope_theta`, rejecting any RoPE variant
    /// other than the default one.
    fn normalise_rope(&mut self) -> Result<()> {
        if let Some(p) = self.rope_parameters.take().filter(|p| !p.is_null()) {
            let kind = p
                .get("rope_type")
                .and_then(|v| v.as_str())
                .unwrap_or("default");
            if kind != "default" {
                bail!("rope_type {kind:?} is not implemented");
            }
            if let Some(theta) = p.get("rope_theta").and_then(|v| v.as_f64()) {
                self.rope_theta = theta as f32;
            }
        }
        Ok(())
    }

    pub fn validate(&self) -> Result<()> {
        if !self.architectures.is_empty()
            && !self.architectures.iter().any(|a| a == "LlamaForCausalLM")
        {
            bail!(
                "unsupported architecture {:?}; only LlamaForCausalLM is implemented",
                self.architectures
            );
        }
        if let Some(act) = &self.hidden_act {
            if act != "silu" {
                bail!("unsupported activation {act:?}; only silu is implemented");
            }
        }
        if let Some(s) = &self.rope_scaling {
            let default = s.get("rope_type").and_then(|v| v.as_str()) == Some("default");
            if !s.is_null() && !default {
                bail!("rope_scaling {s} is not implemented");
            }
        }
        if self.attention_bias || self.mlp_bias {
            bail!("attention/MLP bias terms are not implemented");
        }
        if !self.num_attention_heads.is_multiple_of(self.n_kv_heads()) {
            bail!(
                "num_attention_heads ({}) must be a multiple of num_key_value_heads ({})",
                self.num_attention_heads,
                self.n_kv_heads()
            );
        }
        if !self.head_dim().is_multiple_of(2) {
            bail!("head_dim must be even for rotary embeddings");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(json: &str) -> Result<Config> {
        let mut c: Config = serde_json::from_str(json)?;
        c.normalise_rope()?;
        c.validate()?;
        Ok(c)
    }

    const BASE: &str = r#""hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
        "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": 100"#;

    #[test]
    fn reads_rope_theta_in_both_layouts() {
        let old = parse(&format!("{{{BASE}, \"rope_theta\": 100000.0}}")).unwrap();
        assert_eq!(old.rope_theta, 100000.0);
        let new = parse(&format!(
            "{{{BASE}, \"rope_parameters\": {{\"rope_theta\": 500000.0, \"rope_type\": \"default\"}}}}"
        ))
        .unwrap();
        assert_eq!(new.rope_theta, 500000.0);
        assert_eq!(new.head_dim(), 16);
        assert_eq!(new.n_kv_heads(), 2);
    }

    #[test]
    fn rejects_unimplemented_rope_variants() {
        let err = parse(&format!(
            "{{{BASE}, \"rope_parameters\": {{\"rope_theta\": 1.0, \"rope_type\": \"llama3\"}}}}"
        ));
        assert!(err.is_err());
    }
}
