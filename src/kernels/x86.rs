//! x86-64 kernels using AVX2 and FMA.
//!
//! The quantised dot products use the `maddubs` trick from llama.cpp:
//! `_mm256_maddubs_epi16` multiplies unsigned by signed bytes, so the weight
//! is made non-negative with `sign(w, w) = |w|` and its sign is moved onto the
//! activation with `sign(x, w)`. Products of two values in [-127, 127] summed
//! in pairs fit in `i16` without saturating.

use super::{Kernels, QK};
use std::arch::x86_64::*;

pub fn detect() -> Option<Kernels> {
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        Some(Kernels {
            name: "avx2+fma",
            dot_f32: |a, b| unsafe { dot_f32_avx2(a, b) },
            dot_q8_q8: |wq, wd, xq, xd| unsafe { dot_q8_q8_avx2(wq, wd, xq, xd) },
            dot_q4_q8: |wq, wd, xq, xd| unsafe { dot_q4_q8_avx2(wq, wd, xq, xd) },
            axpy: |a, x, y| unsafe { axpy_avx2(a, x, y) },
        })
    } else {
        None
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum_ps(v: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps::<1>(v);
    let s = _mm_add_ps(lo, hi);
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_movehdup_ps(s));
    _mm_cvtss_f32(s)
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (pa, pb) = (a.as_ptr(), b.as_ptr());
    let mut acc = [_mm256_setzero_ps(); 4];
    let mut i = 0;
    while i + 32 <= n {
        for (k, acc_k) in acc.iter_mut().enumerate() {
            let off = i + 8 * k;
            *acc_k = _mm256_fmadd_ps(
                _mm256_loadu_ps(pa.add(off)),
                _mm256_loadu_ps(pb.add(off)),
                *acc_k,
            );
        }
        i += 32;
    }
    while i + 8 <= n {
        acc[0] = _mm256_fmadd_ps(
            _mm256_loadu_ps(pa.add(i)),
            _mm256_loadu_ps(pb.add(i)),
            acc[0],
        );
        i += 8;
    }
    let v = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
    let mut sum = hsum_ps(v);
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_avx2(a: f32, x: &[f32], y: &mut [f32]) {
    let n = x.len().min(y.len());
    let va = _mm256_set1_ps(a);
    let (px, py) = (x.as_ptr(), y.as_mut_ptr());
    let mut i = 0;
    while i + 8 <= n {
        let r = _mm256_fmadd_ps(va, _mm256_loadu_ps(px.add(i)), _mm256_loadu_ps(py.add(i)));
        _mm256_storeu_ps(py.add(i), r);
        i += 8;
    }
    while i < n {
        y[i] += a * x[i];
        i += 1;
    }
}

/// Signed 8-bit dot product of 32 lanes, returned as eight `i32` partial sums.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_i8x32(w: __m256i, x: __m256i) -> __m256i {
    let aw = _mm256_sign_epi8(w, w);
    let sx = _mm256_sign_epi8(x, w);
    let p16 = _mm256_maddubs_epi16(aw, sx);
    _mm256_madd_epi16(p16, _mm256_set1_epi16(1))
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q8_q8_avx2(wq: &[i8], wd: &[f32], xq: &[i8], xd: &[f32]) -> f32 {
    let nb = wd.len().min(xd.len());
    debug_assert!(wq.len() >= nb * QK && xq.len() >= nb * QK);
    let mut acc = _mm256_setzero_ps();
    for b in 0..nb {
        let w = _mm256_loadu_si256(wq.as_ptr().add(b * QK) as *const __m256i);
        let x = _mm256_loadu_si256(xq.as_ptr().add(b * QK) as *const __m256i);
        let p = _mm256_cvtepi32_ps(dot_i8x32(w, x));
        acc = _mm256_fmadd_ps(_mm256_set1_ps(wd[b] * xd[b]), p, acc);
    }
    hsum_ps(acc)
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4_q8_avx2(wq: &[u8], wd: &[f32], xq: &[i8], xd: &[f32]) -> f32 {
    let nb = wd.len().min(xd.len());
    debug_assert!(wq.len() >= nb * QK / 2 && xq.len() >= nb * QK);
    let mask = _mm_set1_epi8(0x0f);
    let eight = _mm256_set1_epi8(8);
    let mut acc = _mm256_setzero_ps();
    for b in 0..nb {
        let packed = _mm_loadu_si128(wq.as_ptr().add(b * QK / 2) as *const __m128i);
        let lo = _mm_and_si128(packed, mask);
        let hi = _mm_and_si128(_mm_srli_epi16::<4>(packed), mask);
        // Elements 0..16 come from the low nibbles, 16..32 from the high ones.
        let w = _mm256_sub_epi8(_mm256_set_m128i(hi, lo), eight);
        let x = _mm256_loadu_si256(xq.as_ptr().add(b * QK) as *const __m256i);
        let p = _mm256_cvtepi32_ps(dot_i8x32(w, x));
        acc = _mm256_fmadd_ps(_mm256_set1_ps(wd[b] * xd[b]), p, acc);
    }
    hsum_ps(acc)
}
