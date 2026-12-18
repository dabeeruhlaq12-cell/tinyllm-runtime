//! Optional per-operation timing, enabled with `TINYLLM_PROFILE=1`.
//!
//! Each forward pass adds the time spent in each kind of operation to a
//! global counter; `report()` prints the totals. When disabled, the cost is
//! one relaxed atomic load per operation.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

#[derive(Clone, Copy, Debug)]
pub enum Op {
    Embed,
    Norm,
    Qkv,
    Rope,
    Attention,
    AttnOut,
    FfnUp,
    FfnAct,
    FfnDown,
    LmHead,
}

const OPS: [Op; 10] = [
    Op::Embed,
    Op::Norm,
    Op::Qkv,
    Op::Rope,
    Op::Attention,
    Op::AttnOut,
    Op::FfnUp,
    Op::FfnAct,
    Op::FfnDown,
    Op::LmHead,
];

static TOTALS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
static ENABLED: OnceLock<AtomicBool> = OnceLock::new();

pub fn enabled() -> bool {
    ENABLED
        .get_or_init(|| AtomicBool::new(std::env::var("TINYLLM_PROFILE").is_ok_and(|v| v == "1")))
        .load(Ordering::Relaxed)
}

/// Runs `f`, adding its wall time to `op` when profiling is on.
#[inline]
pub fn time<R>(op: Op, f: impl FnOnce() -> R) -> R {
    if !enabled() {
        return f();
    }
    let t = Instant::now();
    let r = f();
    TOTALS[op as usize].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    r
}

pub fn reset() {
    for t in &TOTALS {
        t.store(0, Ordering::Relaxed);
    }
}

/// A table of time per operation, largest first.
pub fn report() -> String {
    let mut rows: Vec<(Op, u64)> = OPS
        .iter()
        .map(|&op| (op, TOTALS[op as usize].load(Ordering::Relaxed)))
        .collect();
    let total: u64 = rows.iter().map(|r| r.1).sum::<u64>().max(1);
    rows.sort_by_key(|r| std::cmp::Reverse(r.1));
    let mut s = String::from("operation      time (ms)   share\n");
    for (op, ns) in rows {
        s += &format!(
            "{:<12} {:>11.2} {:>6.1}%\n",
            format!("{op:?}"),
            ns as f64 / 1e6,
            100.0 * ns as f64 / total as f64
        );
    }
    s
}
