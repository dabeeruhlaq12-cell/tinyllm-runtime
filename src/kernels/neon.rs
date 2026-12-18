//! AArch64 kernels using NEON, which every AArch64 CPU has.
//!
//! Integer dot products widen with `vmull_s8` and accumulate pairwise with
//! `vpadalq_s16`, which works without the optional `dotprod` extension.

use super::{Kernels, QK};
use std::arch::aarch64::*;

pub fn detect() -> Option<Kernels> {
    Some(Kernels {
        name: "neon",
        dot_f32: |a, b| unsafe { dot_f32_neon(a, b) },
        dot_q8_q8: |wq, wd, xq, xd| unsafe { dot_q8_q8_neon(wq, wd, xq, xd) },
        dot_q4_q8: |wq, wd, xq, xd| unsafe { dot_q4_q8_neon(wq, wd, xq, xd) },
        axpy: |a, x, y| unsafe { axpy_neon(a, x, y) },
        rows4_f32: |w, cols, x, out| {
            for (r, o) in out.iter_mut().enumerate() {
                *o = unsafe { dot_f32_neon(&w[r * cols..(r + 1) * cols], x) };
            }
        },
        rows4_q8: |w, wd, cols, xq, xd, out| {
            let nb = cols / QK;
            for (r, o) in out.iter_mut().enumerate() {
                *o = unsafe {
                    dot_q8_q8_neon(
                        &w[r * cols..(r + 1) * cols],
                        &wd[r * nb..(r + 1) * nb],
                        xq,
                        xd,
                    )
                };
            }
        },
        rows4_q4: |w, wd, cols, xq, xd, out| {
            let nb = cols / QK;
            for (r, o) in out.iter_mut().enumerate() {
                *o = unsafe {
                    dot_q4_q8_neon(
                        &w[r * cols / 2..(r + 1) * cols / 2],
                        &wd[r * nb..(r + 1) * nb],
                        xq,
                        xd,
                    )
                };
            }
        },
    })
}

#[target_feature(enable = "neon")]
unsafe fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (pa, pb) = (a.as_ptr(), b.as_ptr());
    let mut acc = [vdupq_n_f32(0.0); 4];
    let mut i = 0;
    while i + 16 <= n {
        for (k, acc_k) in acc.iter_mut().enumerate() {
            let off = i + 4 * k;
            *acc_k = vfmaq_f32(*acc_k, vld1q_f32(pa.add(off)), vld1q_f32(pb.add(off)));
        }
        i += 16;
    }
    while i + 4 <= n {
        acc[0] = vfmaq_f32(acc[0], vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
        i += 4;
    }
    let v = vaddq_f32(vaddq_f32(acc[0], acc[1]), vaddq_f32(acc[2], acc[3]));
    let mut sum = vaddvq_f32(v);
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

#[target_feature(enable = "neon")]
unsafe fn axpy_neon(a: f32, x: &[f32], y: &mut [f32]) {
    let n = x.len().min(y.len());
    let va = vdupq_n_f32(a);
    let (px, py) = (x.as_ptr(), y.as_mut_ptr());
    let mut i = 0;
    while i + 4 <= n {
        vst1q_f32(
            py.add(i),
            vfmaq_f32(vld1q_f32(py.add(i)), va, vld1q_f32(px.add(i))),
        );
        i += 4;
    }
    while i < n {
        y[i] += a * x[i];
        i += 1;
    }
}

/// Dot product of two 16-lane `i8` vectors, as four `i32` partial sums.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn dot_i8x16(acc: int32x4_t, w: int8x16_t, x: int8x16_t) -> int32x4_t {
    let p0 = vmull_s8(vget_low_s8(w), vget_low_s8(x));
    let p1 = vmull_s8(vget_high_s8(w), vget_high_s8(x));
    vpadalq_s16(vpadalq_s16(acc, p0), p1)
}

#[target_feature(enable = "neon")]
unsafe fn dot_q8_q8_neon(wq: &[i8], wd: &[f32], xq: &[i8], xd: &[f32]) -> f32 {
    let nb = wd.len().min(xd.len());
    let mut sum = 0.0f32;
    for b in 0..nb {
        let (pw, px) = (wq.as_ptr().add(b * QK), xq.as_ptr().add(b * QK));
        let mut acc = vdupq_n_s32(0);
        acc = dot_i8x16(acc, vld1q_s8(pw), vld1q_s8(px));
        acc = dot_i8x16(acc, vld1q_s8(pw.add(16)), vld1q_s8(px.add(16)));
        sum += vaddvq_s32(acc) as f32 * wd[b] * xd[b];
    }
    sum
}

#[target_feature(enable = "neon")]
unsafe fn dot_q4_q8_neon(wq: &[u8], wd: &[f32], xq: &[i8], xd: &[f32]) -> f32 {
    let nb = wd.len().min(xd.len());
    let mask = vdupq_n_u8(0x0f);
    let eight = vdupq_n_s8(8);
    let mut sum = 0.0f32;
    for b in 0..nb {
        let packed = vld1q_u8(wq.as_ptr().add(b * QK / 2));
        let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask)), eight);
        let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(packed)), eight);
        let px = xq.as_ptr().add(b * QK);
        let mut acc = vdupq_n_s32(0);
        acc = dot_i8x16(acc, lo, vld1q_s8(px));
        acc = dot_i8x16(acc, hi, vld1q_s8(px.add(16)));
        sum += vaddvq_s32(acc) as f32 * wd[b] * xd[b];
    }
    sum
}
