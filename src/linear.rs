//! Weight matrices in f32 or block-quantised form, and the matrix multiply
//! used by every linear layer.

use crate::kernels::{self, QK};
use crate::threadpool::{self, SyncPtr};
use anyhow::{bail, Result};
use std::fmt;
use std::str::FromStr;
use std::sync::Arc;

/// How linear-layer weights are stored in memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightFormat {
    F32,
    Q8_0,
    Q4_0,
}

impl FromStr for WeightFormat {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        Ok(match s.to_ascii_lowercase().as_str() {
            "f32" => WeightFormat::F32,
            "q8_0" | "q8" => WeightFormat::Q8_0,
            "q4_0" | "q4" => WeightFormat::Q4_0,
            _ => bail!("unknown weight format {s:?} (expected f32, q8_0 or q4_0)"),
        })
    }
}

impl fmt::Display for WeightFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            WeightFormat::F32 => "f32",
            WeightFormat::Q8_0 => "q8_0",
            WeightFormat::Q4_0 => "q4_0",
        })
    }
}

enum Storage {
    F32(Arc<[f32]>),
    Q8 { qs: Vec<i8>, d: Vec<f32> },
    Q4 { qs: Vec<u8>, d: Vec<f32> },
}

/// A `rows × cols` matrix, row-major. A linear layer computes `y = W x`, so
/// each output element is the dot product of one row with the input.
pub struct Linear {
    pub rows: usize,
    pub cols: usize,
    storage: Storage,
}

/// Rows handed to one task. Small enough to balance load across threads,
/// large enough that scheduling overhead stays negligible.
const ROWS_PER_TASK: usize = 32;

impl Linear {
    pub fn new(data: Arc<[f32]>, rows: usize, cols: usize, format: WeightFormat) -> Result<Self> {
        assert_eq!(data.len(), rows * cols);
        let storage = match format {
            WeightFormat::F32 => Storage::F32(data),
            WeightFormat::Q8_0 | WeightFormat::Q4_0 if !cols.is_multiple_of(QK) => {
                bail!("cannot quantise a matrix with {cols} columns (not a multiple of {QK})")
            }
            WeightFormat::Q8_0 => {
                let mut qs = vec![0i8; rows * cols];
                let mut d = vec![0f32; rows * cols / QK];
                let (pq, pd) = (SyncPtr(qs.as_mut_ptr()), SyncPtr(d.as_mut_ptr()));
                threadpool::global().for_each(rows, |r| {
                    // SAFETY: each task writes only row r of `qs` and `d`.
                    let q = unsafe { std::slice::from_raw_parts_mut(pq.get().add(r * cols), cols) };
                    let d = unsafe {
                        std::slice::from_raw_parts_mut(pd.get().add(r * cols / QK), cols / QK)
                    };
                    kernels::quantize_q8(&data[r * cols..(r + 1) * cols], q, d);
                });
                Storage::Q8 { qs, d }
            }
            WeightFormat::Q4_0 => {
                let mut qs = vec![0u8; rows * cols / 2];
                let mut d = vec![0f32; rows * cols / QK];
                let (pq, pd) = (SyncPtr(qs.as_mut_ptr()), SyncPtr(d.as_mut_ptr()));
                threadpool::global().for_each(rows, |r| {
                    // SAFETY: each task writes only row r of `qs` and `d`.
                    let q = unsafe {
                        std::slice::from_raw_parts_mut(pq.get().add(r * cols / 2), cols / 2)
                    };
                    let d = unsafe {
                        std::slice::from_raw_parts_mut(pd.get().add(r * cols / QK), cols / QK)
                    };
                    kernels::quantize_q4(&data[r * cols..(r + 1) * cols], q, d);
                });
                Storage::Q4 { qs, d }
            }
        };
        Ok(Linear {
            rows,
            cols,
            storage,
        })
    }

    /// Copies row `r` into `out` as f32, dequantising if needed. Used to
    /// look up token embeddings in a (possibly quantised) table.
    pub fn row(&self, r: usize, out: &mut [f32]) {
        let cols = self.cols;
        assert!(r < self.rows && out.len() == cols);
        match &self.storage {
            Storage::F32(w) => out.copy_from_slice(&w[r * cols..(r + 1) * cols]),
            Storage::Q8 { qs, d } => {
                for (i, o) in out.iter_mut().enumerate() {
                    *o = qs[r * cols + i] as f32 * d[(r * cols + i) / QK];
                }
            }
            Storage::Q4 { qs, d } => {
                let nb = cols / QK;
                kernels::dequantize_q4(
                    &qs[r * cols / 2..(r + 1) * cols / 2],
                    &d[r * nb..(r + 1) * nb],
                    out,
                );
            }
        }
    }

    pub fn format(&self) -> WeightFormat {
        match self.storage {
            Storage::F32(_) => WeightFormat::F32,
            Storage::Q8 { .. } => WeightFormat::Q8_0,
            Storage::Q4 { .. } => WeightFormat::Q4_0,
        }
    }

    /// Bytes used by the weights (including block scales).
    pub fn nbytes(&self) -> usize {
        match &self.storage {
            Storage::F32(d) => d.len() * 4,
            Storage::Q8 { qs, d } => qs.len() + d.len() * 4,
            Storage::Q4 { qs, d } => qs.len() + d.len() * 4,
        }
    }

    /// Computes `out[t] = W · x[t]` for `n` input vectors stored back to back.
    ///
    /// Work is split over rows. Each task keeps its rows hot in cache while it
    /// walks over all `n` inputs, so a batched prompt reads each weight from
    /// memory once instead of `n` times.
    pub fn forward(&self, x: &[f32], n: usize, out: &mut [f32]) {
        let (rows, cols) = (self.rows, self.cols);
        assert_eq!(x.len(), n * cols);
        assert_eq!(out.len(), n * rows);
        let k = kernels::kernels();
        let ptr = SyncPtr(out.as_mut_ptr());

        // Quantised weights multiply against quantised activations.
        let (xq, xd) = match self.storage {
            Storage::F32(_) => (Vec::new(), Vec::new()),
            _ => {
                let mut xq = vec![0i8; n * cols];
                let mut xd = vec![0f32; n * cols / QK];
                if n == 1 {
                    kernels::quantize_q8(x, &mut xq, &mut xd);
                } else {
                    let (pq, pd) = (SyncPtr(xq.as_mut_ptr()), SyncPtr(xd.as_mut_ptr()));
                    threadpool::global().for_each(n, |t| {
                        // SAFETY: task t writes only token t's quants and scales.
                        let q =
                            unsafe { std::slice::from_raw_parts_mut(pq.get().add(t * cols), cols) };
                        let d = unsafe {
                            std::slice::from_raw_parts_mut(pd.get().add(t * cols / QK), cols / QK)
                        };
                        kernels::quantize_q8(&x[t * cols..(t + 1) * cols], q, d);
                    });
                }
                (xq, xd)
            }
        };
        let nb = cols / QK;

        let n_tasks = rows.div_ceil(ROWS_PER_TASK);
        threadpool::global().for_each(n_tasks, |task| {
            let r0 = task * ROWS_PER_TASK;
            let r1 = (r0 + ROWS_PER_TASK).min(rows);
            // SAFETY (for both writes below): element (t, r) is written by
            // exactly one task, the one that owns row r, and `out` outlives
            // the parallel loop.
            let write = |t: usize, r: usize, v: f32| unsafe { *ptr.get().add(t * rows + r) = v };

            // Groups of four rows: each weight row is read once per group
            // and stays in L1 cache while we walk over the n inputs.
            let mut r = r0;
            while r + 4 <= r1 {
                let mut o = [0.0f32; 4];
                for t in 0..n {
                    let xs = t * cols..(t + 1) * cols;
                    match &self.storage {
                        Storage::F32(w) => {
                            (k.rows4_f32)(&w[r * cols..(r + 4) * cols], cols, &x[xs], &mut o)
                        }
                        Storage::Q8 { qs, d } => (k.rows4_q8)(
                            &qs[r * cols..(r + 4) * cols],
                            &d[r * nb..(r + 4) * nb],
                            cols,
                            &xq[xs],
                            &xd[t * nb..(t + 1) * nb],
                            &mut o,
                        ),
                        Storage::Q4 { qs, d } => (k.rows4_q4)(
                            &qs[r * cols / 2..(r + 4) * cols / 2],
                            &d[r * nb..(r + 4) * nb],
                            cols,
                            &xq[xs],
                            &xd[t * nb..(t + 1) * nb],
                            &mut o,
                        ),
                    }
                    for (i, &v) in o.iter().enumerate() {
                        write(t, r + i, v);
                    }
                }
                r += 4;
            }
            // Leftover rows, one at a time.
            for r in r..r1 {
                for t in 0..n {
                    let v = match &self.storage {
                        Storage::F32(w) => {
                            (k.dot_f32)(&w[r * cols..(r + 1) * cols], &x[t * cols..(t + 1) * cols])
                        }
                        Storage::Q8 { qs, d } => (k.dot_q8_q8)(
                            &qs[r * cols..(r + 1) * cols],
                            &d[r * nb..(r + 1) * nb],
                            &xq[t * cols..(t + 1) * cols],
                            &xd[t * nb..(t + 1) * nb],
                        ),
                        Storage::Q4 { qs, d } => (k.dot_q4_q8)(
                            &qs[r * cols / 2..(r + 1) * cols / 2],
                            &d[r * nb..(r + 1) * nb],
                            &xq[t * cols..(t + 1) * cols],
                            &xd[t * nb..(t + 1) * nb],
                        ),
                    };
                    write(t, r, v);
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matrix(rows: usize, cols: usize) -> Vec<f32> {
        (0..rows * cols)
            .map(|i| ((i * 7919 % 1000) as f32 / 500.0) - 1.0)
            .collect()
    }

    fn naive(w: &[f32], x: &[f32], rows: usize, cols: usize, n: usize) -> Vec<f32> {
        let mut out = vec![0.0; n * rows];
        for t in 0..n {
            for r in 0..rows {
                out[t * rows + r] = (0..cols).map(|c| w[r * cols + c] * x[t * cols + c]).sum();
            }
        }
        out
    }

    #[test]
    fn f32_forward_matches_naive() {
        let (rows, cols, n) = (37, 64, 3);
        let w = matrix(rows, cols);
        let x: Vec<f32> = matrix(n, cols).iter().map(|v| v * 0.5).collect();
        let lin = Linear::new(w.clone().into(), rows, cols, WeightFormat::F32).unwrap();
        let mut out = vec![0.0; n * rows];
        lin.forward(&x, n, &mut out);
        for (a, b) in out.iter().zip(naive(&w, &x, rows, cols, n)) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }
    }

    #[test]
    fn quantised_forward_is_close_to_f32() {
        let (rows, cols, n) = (40, 256, 2);
        let w = matrix(rows, cols);
        let x = matrix(n, cols);
        let exact = naive(&w, &x, rows, cols, n);
        for (fmt, tol) in [(WeightFormat::Q8_0, 0.02), (WeightFormat::Q4_0, 0.25)] {
            let lin = Linear::new(w.clone().into(), rows, cols, fmt).unwrap();
            let mut out = vec![0.0; n * rows];
            lin.forward(&x, n, &mut out);
            let norm: f32 = exact.iter().map(|v| v * v).sum::<f32>().sqrt();
            let err: f32 = out
                .iter()
                .zip(&exact)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>()
                .sqrt();
            assert!(err / norm < tol, "{fmt}: relative error {}", err / norm);
        }
    }
}
