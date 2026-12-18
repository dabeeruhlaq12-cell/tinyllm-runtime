//! x86-64 kernels: AVX2 + FMA, and AVX-512 VNNI where the CPU has it.
//!
//! Integer dot products need one unsigned operand: `_mm256_maddubs_epi16`
//! (AVX2) and `_mm256_dpbusd_epi32` (VNNI) both multiply unsigned bytes by
//! signed bytes. So the shared input vector is made non-negative, `|x|`, and
//! its sign is moved onto each weight row, `w · sign(x)`. In the four-row
//! kernels `|x|` is computed once per block and reused for all four rows.
//! Products of two values in [-127, 127] summed in pairs fit in `i16`, so
//! `maddubs` never saturates.

use super::{Kernels, QK};
use std::arch::x86_64::*;

/// The x86 kernel sets this CPU supports, best first.
pub fn detect() -> Vec<Kernels> {
    let mut v = Vec::new();
    if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
        return v;
    }
    let avx2 = Kernels {
        name: "avx2",
        dot_f32: |a, b| unsafe { dot_f32_avx2(a, b) },
        dot_q8_q8: |wq, wd, xq, xd| unsafe { dot_q8_q8_avx2(wq, wd, xq, xd) },
        dot_q4_q8: |wq, wd, xq, xd| unsafe { dot_q4_q8_avx2(wq, wd, xq, xd) },
        axpy: |a, x, y| unsafe { axpy_avx2(a, x, y) },
        rows4_f32: |w, cols, x, out| unsafe { rows4_f32_avx2(w, cols, x, out) },
        rows4_q8: |w, wd, cols, xq, xd, out| unsafe { rows4_q8_avx2(w, wd, cols, xq, xd, out) },
        rows4_q4: |w, wd, cols, xq, xd, out| unsafe { rows4_q4_avx2(w, wd, cols, xq, xd, out) },
    };
    if is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512vl")
        && is_x86_feature_detected!("avx512vnni")
    {
        v.push(Kernels {
            name: "avx512vnni",
            rows4_f32: |w, cols, x, out| unsafe { rows4_f32_avx512(w, cols, x, out) },
            rows4_q8: |w, wd, cols, xq, xd, out| unsafe { rows4_q8_vnni(w, wd, cols, xq, xd, out) },
            rows4_q4: |w, wd, cols, xq, xd, out| unsafe { rows4_q4_vnni(w, wd, cols, xq, xd, out) },
            ..avx2
        });
    }
    v.push(avx2);
    v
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

// ---------------------------------------------------------------------------
// Four-row kernels, AVX2.
// ---------------------------------------------------------------------------

#[target_feature(enable = "avx2,fma")]
unsafe fn rows4_f32_avx2(w: &[f32], cols: usize, x: &[f32], out: &mut [f32; 4]) {
    debug_assert!(w.len() >= 4 * cols && x.len() >= cols);
    let (pw, px) = (w.as_ptr(), x.as_ptr());
    let mut acc = [_mm256_setzero_ps(); 4];
    let mut i = 0;
    while i + 8 <= cols {
        let xv = _mm256_loadu_ps(px.add(i));
        for (r, a) in acc.iter_mut().enumerate() {
            *a = _mm256_fmadd_ps(_mm256_loadu_ps(pw.add(r * cols + i)), xv, *a);
        }
        i += 8;
    }
    for r in 0..4 {
        let mut sum = hsum_ps(acc[r]);
        for j in i..cols {
            sum += w[r * cols + j] * x[j];
        }
        out[r] = sum;
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn rows4_q8_avx2(
    w: &[i8],
    wd: &[f32],
    cols: usize,
    xq: &[i8],
    xd: &[f32],
    out: &mut [f32; 4],
) {
    let nb = cols / QK;
    debug_assert!(w.len() >= 4 * cols && wd.len() >= 4 * nb && xq.len() >= cols && xd.len() >= nb);
    let ones = _mm256_set1_epi16(1);
    let mut acc = [_mm256_setzero_ps(); 4];
    for b in 0..nb {
        let x = _mm256_loadu_si256(xq.as_ptr().add(b * QK) as *const __m256i);
        let ax = _mm256_sign_epi8(x, x);
        let dx = *xd.get_unchecked(b);
        for (r, a) in acc.iter_mut().enumerate() {
            let wv = _mm256_loadu_si256(w.as_ptr().add(r * cols + b * QK) as *const __m256i);
            let p = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(wv, x)), ones);
            let scale = _mm256_set1_ps(*wd.get_unchecked(r * nb + b) * dx);
            *a = _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(p), *a);
        }
    }
    for r in 0..4 {
        out[r] = hsum_ps(acc[r]);
    }
}

/// Unpacks one Q4_0 block (16 bytes) to 32 signed bytes in [-8, 7].
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn unpack_q4(p: *const u8) -> __m256i {
    let packed = _mm_loadu_si128(p as *const __m128i);
    let mask = _mm_set1_epi8(0x0f);
    let lo = _mm_and_si128(packed, mask);
    let hi = _mm_and_si128(_mm_srli_epi16::<4>(packed), mask);
    _mm256_sub_epi8(_mm256_set_m128i(hi, lo), _mm256_set1_epi8(8))
}

#[target_feature(enable = "avx2,fma")]
unsafe fn rows4_q4_avx2(
    w: &[u8],
    wd: &[f32],
    cols: usize,
    xq: &[i8],
    xd: &[f32],
    out: &mut [f32; 4],
) {
    let nb = cols / QK;
    debug_assert!(w.len() >= 2 * cols && wd.len() >= 4 * nb && xq.len() >= cols && xd.len() >= nb);
    let ones = _mm256_set1_epi16(1);
    let mut acc = [_mm256_setzero_ps(); 4];
    for b in 0..nb {
        let x = _mm256_loadu_si256(xq.as_ptr().add(b * QK) as *const __m256i);
        let ax = _mm256_sign_epi8(x, x);
        let dx = *xd.get_unchecked(b);
        for (r, a) in acc.iter_mut().enumerate() {
            let wv = unpack_q4(w.as_ptr().add(r * cols / 2 + b * QK / 2));
            let p = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(wv, x)), ones);
            let scale = _mm256_set1_ps(*wd.get_unchecked(r * nb + b) * dx);
            *a = _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(p), *a);
        }
    }
    for r in 0..4 {
        out[r] = hsum_ps(acc[r]);
    }
}

// ---------------------------------------------------------------------------
// Four-row kernels, AVX-512. The integer ones use VNNI's `vpdpbusd`, which
// does the multiply, the pairwise adds and the accumulation in one
// instruction, on 256-bit vectors so that one block of 32 is one register
// and each block keeps its own scale.
// ---------------------------------------------------------------------------

#[target_feature(enable = "avx512f")]
unsafe fn rows4_f32_avx512(w: &[f32], cols: usize, x: &[f32], out: &mut [f32; 4]) {
    debug_assert!(w.len() >= 4 * cols && x.len() >= cols);
    let (pw, px) = (w.as_ptr(), x.as_ptr());
    let mut acc = [_mm512_setzero_ps(); 4];
    let mut i = 0;
    while i + 16 <= cols {
        let xv = _mm512_loadu_ps(px.add(i));
        for (r, a) in acc.iter_mut().enumerate() {
            *a = _mm512_fmadd_ps(_mm512_loadu_ps(pw.add(r * cols + i)), xv, *a);
        }
        i += 16;
    }
    for r in 0..4 {
        let mut sum = _mm512_reduce_add_ps(acc[r]);
        for j in i..cols {
            sum += w[r * cols + j] * x[j];
        }
        out[r] = sum;
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma")]
unsafe fn rows4_q8_vnni(
    w: &[i8],
    wd: &[f32],
    cols: usize,
    xq: &[i8],
    xd: &[f32],
    out: &mut [f32; 4],
) {
    let nb = cols / QK;
    debug_assert!(w.len() >= 4 * cols && wd.len() >= 4 * nb && xq.len() >= cols && xd.len() >= nb);
    let zero = _mm256_setzero_si256();
    let mut acc = [_mm256_setzero_ps(); 4];
    for b in 0..nb {
        let x = _mm256_loadu_si256(xq.as_ptr().add(b * QK) as *const __m256i);
        let ax = _mm256_abs_epi8(x);
        let neg = _mm256_movepi8_mask(x);
        let dx = *xd.get_unchecked(b);
        for (r, a) in acc.iter_mut().enumerate() {
            let wv = _mm256_loadu_si256(w.as_ptr().add(r * cols + b * QK) as *const __m256i);
            let sw = _mm256_mask_sub_epi8(wv, neg, zero, wv);
            let p = _mm256_dpbusd_epi32(zero, ax, sw);
            let scale = _mm256_set1_ps(*wd.get_unchecked(r * nb + b) * dx);
            *a = _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(p), *a);
        }
    }
    for r in 0..4 {
        out[r] = hsum_ps(acc[r]);
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma")]
unsafe fn rows4_q4_vnni(
    w: &[u8],
    wd: &[f32],
    cols: usize,
    xq: &[i8],
    xd: &[f32],
    out: &mut [f32; 4],
) {
    let nb = cols / QK;
    debug_assert!(w.len() >= 2 * cols && wd.len() >= 4 * nb && xq.len() >= cols && xd.len() >= nb);
    let zero = _mm256_setzero_si256();
    let mut acc = [_mm256_setzero_ps(); 4];
    for b in 0..nb {
        let x = _mm256_loadu_si256(xq.as_ptr().add(b * QK) as *const __m256i);
        let ax = _mm256_abs_epi8(x);
        let neg = _mm256_movepi8_mask(x);
        let dx = *xd.get_unchecked(b);
        for (r, a) in acc.iter_mut().enumerate() {
            let wv = unpack_q4(w.as_ptr().add(r * cols / 2 + b * QK / 2));
            let sw = _mm256_mask_sub_epi8(wv, neg, zero, wv);
            let p = _mm256_dpbusd_epi32(zero, ax, sw);
            let scale = _mm256_set1_ps(*wd.get_unchecked(r * nb + b) * dx);
            *a = _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(p), *a);
        }
    }
    for r in 0..4 {
        out[r] = hsum_ps(acc[r]);
    }
}
