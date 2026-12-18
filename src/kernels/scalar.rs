//! Portable reference kernels. Every SIMD kernel is tested against these.

use super::{Kernels, QK};

pub const KERNELS: Kernels = Kernels {
    name: "scalar",
    dot_f32,
    dot_q8_q8,
    dot_q4_q8,
    axpy,
    rows4_f32,
    rows4_q8,
    rows4_q4,
};

pub fn rows4_f32(w: &[f32], cols: usize, x: &[f32], out: &mut [f32; 4]) {
    for (r, o) in out.iter_mut().enumerate() {
        *o = dot_f32(&w[r * cols..(r + 1) * cols], x);
    }
}

pub fn rows4_q8(w: &[i8], wd: &[f32], cols: usize, xq: &[i8], xd: &[f32], out: &mut [f32; 4]) {
    let nb = cols / QK;
    for (r, o) in out.iter_mut().enumerate() {
        *o = dot_q8_q8(
            &w[r * cols..(r + 1) * cols],
            &wd[r * nb..(r + 1) * nb],
            xq,
            xd,
        );
    }
}

pub fn rows4_q4(w: &[u8], wd: &[f32], cols: usize, xq: &[i8], xd: &[f32], out: &mut [f32; 4]) {
    let nb = cols / QK;
    for (r, o) in out.iter_mut().enumerate() {
        *o = dot_q4_q8(
            &w[r * cols / 2..(r + 1) * cols / 2],
            &wd[r * nb..(r + 1) * nb],
            xq,
            xd,
        );
    }
}

pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    // Eight independent partial sums let the compiler keep several
    // multiply-adds in flight without changing the result much.
    let mut acc = [0.0f32; 8];
    let chunks = a.len() / 8 * 8;
    for (ca, cb) in a[..chunks].chunks_exact(8).zip(b[..chunks].chunks_exact(8)) {
        for i in 0..8 {
            acc[i] += ca[i] * cb[i];
        }
    }
    let mut sum: f32 = acc.iter().sum();
    for i in chunks..a.len() {
        sum += a[i] * b[i];
    }
    sum
}

pub fn axpy(a: f32, x: &[f32], y: &mut [f32]) {
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi += a * xi;
    }
}

pub fn dot_q8_q8(wq: &[i8], wd: &[f32], xq: &[i8], xd: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (b, (wb, xb)) in wq.chunks_exact(QK).zip(xq.chunks_exact(QK)).enumerate() {
        let mut isum = 0i32;
        for i in 0..QK {
            isum += wb[i] as i32 * xb[i] as i32;
        }
        sum += isum as f32 * wd[b] * xd[b];
    }
    sum
}

pub fn dot_q4_q8(wq: &[u8], wd: &[f32], xq: &[i8], xd: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (b, (wb, xb)) in wq.chunks_exact(QK / 2).zip(xq.chunks_exact(QK)).enumerate() {
        let mut isum = 0i32;
        for j in 0..QK / 2 {
            let lo = (wb[j] & 0x0f) as i32 - 8;
            let hi = (wb[j] >> 4) as i32 - 8;
            isum += lo * xb[j] as i32 + hi * xb[j + QK / 2] as i32;
        }
        sum += isum as f32 * wd[b] * xd[b];
    }
    sum
}
