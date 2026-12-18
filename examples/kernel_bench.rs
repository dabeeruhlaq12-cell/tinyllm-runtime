//! Times one linear layer in each weight format, to separate kernel speed
//! from the rest of the forward pass. Run with
//! `cargo run --release --example kernel_bench`.

use std::time::Instant;
use tinyllm::linear::{Linear, WeightFormat};

fn main() {
    let threads: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    tinyllm::threadpool::init(Some(threads));
    println!(
        "kernels: {}, threads: {threads}",
        tinyllm::kernels::kernels().name
    );
    let pool = tinyllm::threadpool::global();
    let iters = 20_000;
    let t = Instant::now();
    for _ in 0..iters {
        pool.for_each(threads * 4, |i| {
            std::hint::black_box(i);
        });
    }
    println!(
        "empty parallel loop: {:.2} us",
        t.elapsed().as_secs_f64() / iters as f64 * 1e6
    );
    for &(rows, cols) in &[(1536usize, 576usize), (576, 1536), (49152, 576)] {
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| ((i * 2654435761) % 1000) as f32 / 1000.0 - 0.5)
            .collect();
        let x: Vec<f32> = (0..cols).map(|i| (i % 17) as f32 / 17.0 - 0.5).collect();
        for fmt in [WeightFormat::F32, WeightFormat::Q8_0, WeightFormat::Q4_0] {
            let lin = Linear::new(w.clone().into(), rows, cols, fmt).unwrap();
            let mut out = vec![0.0; rows];
            for _ in 0..3 {
                lin.forward(&x, 1, &mut out);
            }
            let iters = 200;
            let t = Instant::now();
            for _ in 0..iters {
                lin.forward(&x, 1, &mut out);
            }
            let s = t.elapsed().as_secs_f64() / iters as f64;
            println!(
                "{rows:>6} x {cols:<5} {fmt:<5} {:>8.1} us  {:>6.1} GB/s  {:>6.2} GMAC/s",
                s * 1e6,
                lin.nbytes() as f64 / s / 1e9,
                (rows * cols) as f64 / s / 1e9
            );
        }
    }
}
