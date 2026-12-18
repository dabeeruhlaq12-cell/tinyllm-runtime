//! A minimal reader for the [safetensors] format.
//!
//! The format is an 8-byte little-endian header length, a JSON header that maps
//! tensor names to dtype, shape and byte offsets, then the raw tensor bytes.
//! Tensors are converted to `f32` on load; quantisation happens later, in
//! [`crate::quant`].
//!
//! [safetensors]: https://github.com/huggingface/safetensors

use anyhow::{anyhow, bail, Context, Result};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    F32,
    F16,
    BF16,
}

impl Dtype {
    fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "F32" => Dtype::F32,
            "F16" => Dtype::F16,
            "BF16" => Dtype::BF16,
            other => bail!("unsupported safetensors dtype {other}"),
        })
    }
    fn size(self) -> usize {
        match self {
            Dtype::F32 => 4,
            Dtype::F16 | Dtype::BF16 => 2,
        }
    }
}

#[derive(Deserialize)]
struct RawEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

struct Entry {
    file: usize,
    dtype: Dtype,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

/// One or more safetensors files, with every tensor indexed by name.
pub struct SafeTensors {
    files: Vec<Vec<u8>>,
    data_start: Vec<usize>,
    entries: HashMap<String, Entry>,
}

/// A tensor converted to `f32`.
pub struct TensorF32 {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl SafeTensors {
    /// Opens `model.safetensors`, or every shard listed in
    /// `model.safetensors.index.json`, inside `dir`.
    pub fn open_dir(dir: &Path) -> Result<Self> {
        let single = dir.join("model.safetensors");
        let index = dir.join("model.safetensors.index.json");
        let paths: Vec<PathBuf> = if single.exists() {
            vec![single]
        } else if index.exists() {
            #[derive(Deserialize)]
            struct Index {
                weight_map: HashMap<String, String>,
            }
            let idx: Index = serde_json::from_str(&std::fs::read_to_string(&index)?)
                .context("parsing safetensors index")?;
            let mut shards: Vec<String> = idx.weight_map.into_values().collect();
            shards.sort();
            shards.dedup();
            shards.into_iter().map(|s| dir.join(s)).collect()
        } else {
            bail!(
                "no model.safetensors or model.safetensors.index.json in {}",
                dir.display()
            );
        };
        Self::open_files(&paths)
    }

    pub fn open_files(paths: &[PathBuf]) -> Result<Self> {
        let mut st = SafeTensors {
            files: Vec::new(),
            data_start: Vec::new(),
            entries: HashMap::new(),
        };
        for (file_idx, path) in paths.iter().enumerate() {
            let bytes =
                std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
            if bytes.len() < 8 {
                bail!("{} is too small to be a safetensors file", path.display());
            }
            let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
            let data_start = 8usize
                .checked_add(header_len)
                .filter(|&e| e <= bytes.len())
                .ok_or_else(|| anyhow!("{}: header length out of range", path.display()))?;
            let header: HashMap<String, serde_json::Value> =
                serde_json::from_slice(&bytes[8..data_start])
                    .context("parsing safetensors header")?;
            let data_len = bytes.len() - data_start;
            for (name, value) in header {
                if name == "__metadata__" {
                    continue;
                }
                let raw: RawEntry = serde_json::from_value(value)
                    .with_context(|| format!("bad header entry for {name}"))?;
                let dtype = Dtype::parse(&raw.dtype)?;
                let [start, end] = raw.data_offsets;
                let numel: usize = raw.shape.iter().product();
                if end < start || end > data_len || end - start != numel * dtype.size() {
                    bail!("{name}: data offsets do not match its shape and dtype");
                }
                st.entries.insert(
                    name,
                    Entry {
                        file: file_idx,
                        dtype,
                        shape: raw.shape,
                        start,
                        end,
                    },
                );
            }
            st.files.push(bytes);
            st.data_start.push(data_start);
        }
        Ok(st)
    }

    pub fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    /// Loads `name` as `f32`, checking that it has the expected shape.
    pub fn get(&self, name: &str, expected_shape: &[usize]) -> Result<TensorF32> {
        let e = self
            .entries
            .get(name)
            .ok_or_else(|| anyhow!("tensor {name} not found"))?;
        if e.shape != expected_shape {
            bail!(
                "tensor {name}: expected shape {expected_shape:?}, found {:?}",
                e.shape
            );
        }
        let base = self.data_start[e.file];
        let bytes = &self.files[e.file][base + e.start..base + e.end];
        let data = match e.dtype {
            Dtype::F32 => bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect(),
            Dtype::BF16 => bytes
                .chunks_exact(2)
                .map(|b| bf16_to_f32(u16::from_le_bytes([b[0], b[1]])))
                .collect(),
            Dtype::F16 => bytes
                .chunks_exact(2)
                .map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]])))
                .collect(),
        };
        Ok(TensorF32 {
            shape: e.shape.clone(),
            data,
        })
    }
}

/// bfloat16 is the top 16 bits of an IEEE-754 binary32.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// IEEE-754 binary16 to binary32, handling subnormals, infinities and NaN.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x3ff) as u32;
    let out = match (exp, mant) {
        (0, 0) => sign,
        (0, m) => {
            // Subnormal: value = m * 2^-24. Shift m left k times until the
            // implicit bit (bit 10) is set; the value is then 1.f * 2^(-14 - k).
            let mut k = 0u32;
            let mut m = m;
            while m & 0x400 == 0 {
                m <<= 1;
                k += 1;
            }
            sign | ((127 - 14 - k) << 23) | ((m & 0x3ff) << 13)
        }
        (0x1f, 0) => sign | 0x7f80_0000,
        (0x1f, m) => sign | 0x7f80_0000 | (m << 13),
        (e, m) => sign | ((e + 127 - 15) << 23) | (m << 13),
    };
    f32::from_bits(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_conversion_matches_known_values() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24)); // smallest subnormal
        assert_eq!(f16_to_f32(0x03ff), 1023.0 * 2f32.powi(-24)); // largest subnormal
        assert!(f16_to_f32(0x7c00).is_infinite());
        assert!(f16_to_f32(0x7e00).is_nan());
    }

    #[test]
    fn bf16_conversion_is_a_shift() {
        assert_eq!(bf16_to_f32(0x3f80), 1.0);
        assert_eq!(bf16_to_f32(0xc040), -3.0);
    }
}
