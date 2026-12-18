//! Compute kernels: dot products and block quantisation.
//!
//! Every kernel has a portable scalar version, which is the reference, plus
//! SIMD versions for x86-64 (AVX2 + FMA) and AArch64 (NEON). The best
//! available set is picked once at run time, so one binary runs on any CPU of
//! its architecture. `TINYLLM_KERNELS=scalar|avx2|avx512vnni|neon` forces a
//! set, which the benchmarks use to measure what each one contributes.
//!
//! Besides single-row dot products there are "four-row" kernels that multiply
//! one input vector by four consecutive weight rows. Loading (and, for
//! quantised formats, preparing) the input once for four rows, and running
//! four independent accumulator chains, is what makes these memory-bound
//! loops fast.
//!
//! ## Quantised formats
//!
//! Both formats follow llama.cpp's `Q8_0` and `Q4_0` block layouts, except
//! that the per-block scale is stored as `f32` rather than `f16`:
//!
//! * **Q8_0**: blocks of 32 values, `x ≈ d · q` with `q ∈ [-127, 127]`.
//! * **Q4_0**: blocks of 32 values, `x ≈ d · (q − 8)` with `q ∈ [0, 15]`,
//!   two values per byte: byte `j` holds element `j` in its low nibble and
//!   element `j + 16` in its high nibble.
//!
//! Quantised matrix-vector products also quantise the activation vector to
//! Q8_0, so the inner loop is an integer dot product.

pub mod scalar;

#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(target_arch = "x86_64")]
mod x86;

use std::sync::OnceLock;

/// Number of values in one quantisation block.
pub const QK: usize = 32;

/// `dot(w_quants, w_scales, x_quants, x_scales)` for a Q8_0 weight row.
pub type DotQ8 = fn(&[i8], &[f32], &[i8], &[f32]) -> f32;
/// `dot(w_quants, w_scales, x_quants, x_scales)` for a Q4_0 weight row.
pub type DotQ4 = fn(&[u8], &[f32], &[i8], &[f32]) -> f32;

/// Four consecutive f32 rows (`4 × cols` values) times one vector.
pub type Rows4F32 = fn(&[f32], usize, &[f32], &mut [f32; 4]);
/// Four consecutive Q8_0 rows (quants, scales) times one Q8_0 vector.
pub type Rows4Q8 = fn(&[i8], &[f32], usize, &[i8], &[f32], &mut [f32; 4]);
/// Four consecutive Q4_0 rows (packed quants, scales) times one Q8_0 vector.
pub type Rows4Q4 = fn(&[u8], &[f32], usize, &[i8], &[f32], &mut [f32; 4]);

/// A set of kernel implementations for one instruction set.
#[derive(Clone, Copy)]
pub struct Kernels {
    pub name: &'static str,
    pub dot_f32: fn(&[f32], &[f32]) -> f32,
    pub dot_q8_q8: DotQ8,
    pub dot_q4_q8: DotQ4,
    pub axpy: fn(f32, &[f32], &mut [f32]),
    pub rows4_f32: Rows4F32,
    pub rows4_q8: Rows4Q8,
    pub rows4_q4: Rows4Q4,
}

static KERNELS: OnceLock<Kernels> = OnceLock::new();

/// The kernel set chosen for this CPU.
pub fn kernels() -> &'static Kernels {
    KERNELS.get_or_init(|| {
        let wanted = std::env::var("TINYLLM_KERNELS").ok();
        let available = available();
        match wanted.as_deref() {
            None | Some("") | Some("auto") => available[0],
            Some(name) => *available.iter().find(|k| k.name == name).unwrap_or_else(|| {
                let names: Vec<_> = available.iter().map(|k| k.name).collect();
                panic!("TINYLLM_KERNELS={name} is not available on this CPU (available: {names:?})")
            }),
        }
    })
}

/// Every kernel set this CPU supports, best first. Scalar is always last.
pub fn available() -> Vec<Kernels> {
    #[allow(unused_mut)]
    let mut v = Vec::new();
    #[cfg(target_arch = "x86_64")]
    v.extend(x86::detect());
    #[cfg(target_arch = "aarch64")]
    v.extend(neon::detect());
    v.push(scalar::KERNELS);
    v
}

#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    (kernels().dot_f32)(a, b)
}

/// `y += a * x`
#[inline]
pub fn axpy(a: f32, x: &[f32], y: &mut [f32]) {
    debug_assert_eq!(x.len(), y.len());
    (kernels().axpy)(a, x, y)
}

/// Rounds to nearest, ties away from zero, like `f32::round`, but without a
/// call into libm (x86-64's baseline instruction set has no rounding
/// instruction, so `round` is a function call there).
#[inline]
fn round_half_away(v: f32) -> i32 {
    (v + 0.5f32.copysign(v)) as i32
}

/// Quantises `x` to Q8_0. `q` has `x.len()` entries and `d` has one scale per
/// block of 32.
pub fn quantize_q8(x: &[f32], q: &mut [i8], d: &mut [f32]) {
    assert_eq!(x.len() % QK, 0);
    for ((xb, qb), db) in x
        .chunks_exact(QK)
        .zip(q.chunks_exact_mut(QK))
        .zip(d.iter_mut())
    {
        let amax = xb.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let scale = amax / 127.0;
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        for (qi, &xi) in qb.iter_mut().zip(xb) {
            *qi = round_half_away(xi * inv) as i8;
        }
        *db = scale;
    }
}

/// Quantises `x` to Q4_0 with llama.cpp's rule: the scale maps the value of
/// largest magnitude to −8, so that value is represented exactly.
pub fn quantize_q4(x: &[f32], q: &mut [u8], d: &mut [f32]) {
    assert_eq!(x.len() % QK, 0);
    for ((xb, qb), db) in x
        .chunks_exact(QK)
        .zip(q.chunks_exact_mut(QK / 2))
        .zip(d.iter_mut())
    {
        let mut amax = 0.0f32;
        let mut max = 0.0f32;
        for &v in xb {
            if v.abs() > amax {
                amax = v.abs();
                max = v;
            }
        }
        let scale = max / -8.0;
        let inv = if scale != 0.0 { 1.0 / scale } else { 0.0 };
        for j in 0..QK / 2 {
            let lo = ((xb[j] * inv + 8.5) as i32).clamp(0, 15) as u8;
            let hi = ((xb[j + QK / 2] * inv + 8.5) as i32).clamp(0, 15) as u8;
            qb[j] = lo | (hi << 4);
        }
        *db = scale;
    }
}

/// Expands Q4_0 back to `f32`; used by tests and for error measurements.
pub fn dequantize_q4(q: &[u8], d: &[f32], out: &mut [f32]) {
    for ((qb, &db), ob) in q.chunks_exact(QK / 2).zip(d).zip(out.chunks_exact_mut(QK)) {
        for j in 0..QK / 2 {
            ob[j] = ((qb[j] & 0x0f) as i32 - 8) as f32 * db;
            ob[j + QK / 2] = ((qb[j] >> 4) as i32 - 8) as f32 * db;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random values in [-1, 1).
    fn rand_vec(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 40) as f32 / (1u64 << 23) as f32 - 1.0
            })
            .collect()
    }

    fn close(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() <= tol * (1.0 + a.abs().max(b.abs()))
    }

    #[test]
    fn simd_dot_f32_matches_scalar() {
        for k in available() {
            for n in [1, 7, 8, 31, 32, 33, 64, 576, 1000, 1536] {
                let a = rand_vec(n, 1);
                let b = rand_vec(n, 2);
                let s = (scalar::KERNELS.dot_f32)(&a, &b);
                let v = (k.dot_f32)(&a, &b);
                assert!(close(s, v, 1e-5), "n={n} scalar={s} {}={v}", k.name);
            }
        }
    }

    #[test]
    fn simd_axpy_matches_scalar() {
        for n in [1, 9, 64, 100] {
            let x = rand_vec(n, 3);
            let mut y1 = rand_vec(n, 4);
            let mut y2 = y1.clone();
            (scalar::KERNELS.axpy)(0.37, &x, &mut y1);
            (available()[0].axpy)(0.37, &x, &mut y2);
            for (a, b) in y1.iter().zip(&y2) {
                assert!(close(*a, *b, 1e-6));
            }
        }
    }

    #[test]
    fn four_row_kernels_match_single_row_scalar_for_every_kernel_set() {
        for k in available() {
            for cols in [32, 64, 576, 1536] {
                let nb = cols / QK;
                let w = rand_vec(4 * cols, 11);
                let x = rand_vec(cols, 12);
                let (mut wq8, mut wd8) = (vec![0i8; 4 * cols], vec![0f32; 4 * nb]);
                let (mut wq4, mut wd4) = (vec![0u8; 2 * cols], vec![0f32; 4 * nb]);
                let (mut xq, mut xd) = (vec![0i8; cols], vec![0f32; nb]);
                quantize_q8(&w, &mut wq8, &mut wd8);
                quantize_q4(&w, &mut wq4, &mut wd4);
                quantize_q8(&x, &mut xq, &mut xd);
                let (mut of, mut o8, mut o4) = ([0f32; 4], [0f32; 4], [0f32; 4]);
                (k.rows4_f32)(&w, cols, &x, &mut of);
                (k.rows4_q8)(&wq8, &wd8, cols, &xq, &xd, &mut o8);
                (k.rows4_q4)(&wq4, &wd4, cols, &xq, &xd, &mut o4);
                for r in 0..4 {
                    let ef = scalar::dot_f32(&w[r * cols..][..cols], &x);
                    let e8 =
                        scalar::dot_q8_q8(&wq8[r * cols..][..cols], &wd8[r * nb..][..nb], &xq, &xd);
                    let e4 = scalar::dot_q4_q8(
                        &wq4[r * cols / 2..][..cols / 2],
                        &wd4[r * nb..][..nb],
                        &xq,
                        &xd,
                    );
                    assert!(
                        close(ef, of[r], 1e-5),
                        "{} f32 cols={cols} row={r}: {ef} vs {}",
                        k.name,
                        of[r]
                    );
                    assert!(
                        close(e8, o8[r], 1e-5),
                        "{} q8 cols={cols} row={r}: {e8} vs {}",
                        k.name,
                        o8[r]
                    );
                    assert!(
                        close(e4, o4[r], 1e-5),
                        "{} q4 cols={cols} row={r}: {e4} vs {}",
                        k.name,
                        o4[r]
                    );
                }
            }
        }
    }

    #[test]
    fn q8_round_trip_error_is_bounded() {
        let x = rand_vec(1024, 5);
        let mut q = vec![0i8; x.len()];
        let mut d = vec![0f32; x.len() / QK];
        quantize_q8(&x, &mut q, &mut d);
        for (i, &xi) in x.iter().enumerate() {
            let back = q[i] as f32 * d[i / QK];
            // Rounding error is at most half a quantisation step.
            assert!((back - xi).abs() <= d[i / QK] * 0.5 + 1e-7);
        }
    }

    #[test]
    fn q4_round_trip_error_is_bounded() {
        let x = rand_vec(1024, 6);
        let mut q = vec![0u8; x.len() / 2];
        let mut d = vec![0f32; x.len() / QK];
        quantize_q4(&x, &mut q, &mut d);
        let mut back = vec![0f32; x.len()];
        dequantize_q4(&q, &d, &mut back);
        for (i, (&xi, &bi)) in x.iter().zip(&back).enumerate() {
            // Half a step, except that +8 steps clamps to +7 (one full step).
            assert!(
                (bi - xi).abs() <= d[i / QK].abs() + 1e-6,
                "i={i} x={xi} back={bi}"
            );
        }
    }

    #[test]
    fn simd_quantised_dots_match_scalar_exactly_up_to_float_order() {
        for k in available() {
            for n in [32, 64, 576, 1536] {
                let w = rand_vec(n, 7);
                let x = rand_vec(n, 8);
                let nb = n / QK;
                let (mut wq8, mut wd8) = (vec![0i8; n], vec![0f32; nb]);
                let (mut wq4, mut wd4) = (vec![0u8; n / 2], vec![0f32; nb]);
                let (mut xq, mut xd) = (vec![0i8; n], vec![0f32; nb]);
                quantize_q8(&w, &mut wq8, &mut wd8);
                quantize_q4(&w, &mut wq4, &mut wd4);
                quantize_q8(&x, &mut xq, &mut xd);
                let s8 = (scalar::KERNELS.dot_q8_q8)(&wq8, &wd8, &xq, &xd);
                let v8 = (k.dot_q8_q8)(&wq8, &wd8, &xq, &xd);
                assert!(close(s8, v8, 1e-5), "q8 n={n}: {s8} vs {v8}");
                let s4 = (scalar::KERNELS.dot_q4_q8)(&wq4, &wd4, &xq, &xd);
                let v4 = (k.dot_q4_q8)(&wq4, &wd4, &xq, &xd);
                assert!(close(s4, v4, 1e-5), "q4 n={n}: {s4} vs {v4}");
                // And the quantised result should approximate the f32 one.
                let exact = (scalar::KERNELS.dot_f32)(&w, &x);
                assert!(
                    (s8 - exact).abs() < 0.05 * (n as f32).sqrt(),
                    "q8 too far from f32"
                );
            }
        }
    }
}
