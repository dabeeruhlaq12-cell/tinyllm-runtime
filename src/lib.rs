//! # tinyllm
//!
//! A small transformer inference engine for Llama-family models, written from
//! scratch to show what happens beneath an LLM API: tokenisation, attention
//! with a KV cache, block quantisation and SIMD kernels.
//!
//! ```no_run
//! use tinyllm::{Model, Tokenizer, WeightFormat};
//! # fn main() -> anyhow::Result<()> {
//! let dir = std::path::Path::new("models/SmolLM2-135M");
//! let model = Model::load(dir, WeightFormat::Q8_0)?;
//! let tok = Tokenizer::from_file(&dir.join("tokenizer.json"))?;
//! let ids = tok.encode("The capital of France is", false)?;
//! let mut cache = model.new_cache(256);
//! let logits = model.forward(&ids, &mut cache, tinyllm::Logits::Last)?;
//! println!("{}", tok.decode(&[tinyllm::sampler::argmax(&logits)], true));
//! # Ok(()) }
//! ```

pub mod config;
pub mod generate;
pub mod kernels;
pub mod linear;
pub mod model;
pub mod npy;
pub mod profile;
pub mod safetensors;
pub mod sampler;
pub mod threadpool;
pub mod tokenizer;

pub use config::Config;
pub use linear::WeightFormat;
pub use model::{KvCache, Logits, Model};
pub use tokenizer::Tokenizer;
