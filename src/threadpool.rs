//! A small thread pool built for the decode loop.
//!
//! Generating one token runs a few hundred parallel loops that each take tens
//! of microseconds. A general-purpose pool that puts idle threads to sleep
//! pays a wake-up of similar size on every loop, which dominated decode time
//! in this engine. Here, idle workers spin for a short while before sleeping,
//! so back-to-back loops start immediately, and work is handed out in chunks
//! from a shared atomic counter, so a slow or preempted core does not hold up
//! the others.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// How long an idle worker spins before it sleeps.
const SPIN_TIME: Duration = Duration::from_millis(5);

type Job<'a> = &'a (dyn Fn(usize) + Sync);

struct Shared {
    /// The current job, valid while `pending > 0`. Stored as a raw fat pointer
    /// because the closure only lives for the duration of `Pool::for_each`.
    job: UnsafeCell<Option<*const (dyn Fn(usize) + Sync)>>,
    n_tasks: AtomicUsize,
    next_task: AtomicUsize,
    /// Workers that have not yet finished the current job.
    pending: AtomicUsize,
    /// Incremented for every new job; workers watch it.
    epoch: AtomicUsize,
    shutdown: AtomicBool,
    sleep_lock: Mutex<()>,
    wake: Condvar,
}

// SAFETY: `job` is written only by the thread that owns the pool, while no
// worker is reading it (between jobs), and read by workers only after they
// observe the new epoch with Acquire ordering.
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

pub struct Pool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
    /// Serialises callers, so two threads cannot submit jobs at once.
    submit: Mutex<()>,
}

impl Pool {
    /// A pool with `threads` threads in total: the caller plus `threads - 1`
    /// workers.
    pub fn new(threads: usize) -> Self {
        let shared = Arc::new(Shared {
            job: UnsafeCell::new(None),
            n_tasks: AtomicUsize::new(0),
            next_task: AtomicUsize::new(0),
            pending: AtomicUsize::new(0),
            epoch: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            sleep_lock: Mutex::new(()),
            wake: Condvar::new(),
        });
        let workers = (1..threads.max(1))
            .map(|i| {
                let s = shared.clone();
                std::thread::Builder::new()
                    .name(format!("tinyllm-{i}"))
                    .spawn(move || worker(&s))
                    .expect("spawning worker thread")
            })
            .collect();
        Pool {
            shared,
            workers,
            submit: Mutex::new(()),
        }
    }

    pub fn threads(&self) -> usize {
        self.workers.len() + 1
    }

    /// Calls `f(task)` for every `task` in `0..n_tasks`, spread over all
    /// threads, and returns when every call has finished.
    pub fn for_each(&self, n_tasks: usize, f: impl Fn(usize) + Sync) {
        if n_tasks == 0 {
            return;
        }
        if self.workers.is_empty() || n_tasks == 1 {
            (0..n_tasks).for_each(f);
            return;
        }
        let _guard = self.submit.lock().unwrap();
        let s = &*self.shared;
        let job: Job = &f;
        // SAFETY: no worker reads `job` now: `pending` is 0 from the last job.
        // The pointer is cleared before this function returns, and every
        // worker is done with it by then (we wait for `pending == 0`).
        unsafe {
            let ptr: *const (dyn Fn(usize) + Sync + '_) = job;
            *s.job.get() = Some(std::mem::transmute::<
                *const (dyn Fn(usize) + Sync + '_),
                *const (dyn Fn(usize) + Sync + 'static),
            >(ptr));
        }
        s.n_tasks.store(n_tasks, Ordering::Relaxed);
        s.next_task.store(0, Ordering::Relaxed);
        s.pending.store(self.workers.len(), Ordering::Relaxed);
        s.epoch.fetch_add(1, Ordering::Release);
        {
            let _l = s.sleep_lock.lock().unwrap();
            s.wake.notify_all();
        }

        run_tasks(s, job);
        while s.pending.load(Ordering::Acquire) != 0 {
            std::hint::spin_loop();
        }
        unsafe { *s.job.get() = None };
    }
}

fn run_tasks(s: &Shared, job: Job) {
    let n = s.n_tasks.load(Ordering::Relaxed);
    loop {
        let t = s.next_task.fetch_add(1, Ordering::Relaxed);
        if t >= n {
            break;
        }
        job(t);
    }
}

fn worker(s: &Shared) {
    let mut seen = 0usize;
    loop {
        // Wait for a new epoch: spin first, then sleep.
        let start = Instant::now();
        let mut spins = 0u32;
        loop {
            if s.shutdown.load(Ordering::Acquire) {
                return;
            }
            let e = s.epoch.load(Ordering::Acquire);
            if e != seen {
                seen = e;
                break;
            }
            spins += 1;
            if spins.is_multiple_of(1024) && start.elapsed() > SPIN_TIME {
                let guard = s.sleep_lock.lock().unwrap();
                if s.epoch.load(Ordering::Acquire) == seen && !s.shutdown.load(Ordering::Acquire) {
                    let _g = s
                        .wake
                        .wait_timeout(guard, Duration::from_millis(100))
                        .unwrap();
                }
                continue;
            }
            std::hint::spin_loop();
        }
        // SAFETY: the epoch was published after `job` was set (Release/Acquire),
        // and the submitter waits for `pending` to reach 0 before clearing it.
        let job = unsafe { (*s.job.get()).map(|p| &*p) };
        if let Some(job) = job {
            run_tasks(s, job);
        }
        s.pending.fetch_sub(1, Ordering::Release);
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        {
            let _l = self.shared.sleep_lock.lock().unwrap();
            self.shared.wake.notify_all();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

static GLOBAL: OnceLock<Pool> = OnceLock::new();

/// Sets the number of threads for the global pool. Only the first call has an
/// effect; returns the number of threads actually in use.
pub fn init(threads: Option<usize>) -> usize {
    GLOBAL
        .get_or_init(|| {
            let n = threads.unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(1)
            });
            Pool::new(n)
        })
        .threads()
}

/// The global pool, created with all available cores on first use.
pub fn global() -> &'static Pool {
    init(None);
    GLOBAL.get().unwrap()
}

/// Raw pointer for tasks that write disjoint parts of one buffer.
#[derive(Clone, Copy)]
pub struct SyncPtr<T>(pub *mut T);
unsafe impl<T> Send for SyncPtr<T> {}
unsafe impl<T> Sync for SyncPtr<T> {}

impl<T> SyncPtr<T> {
    /// Returns the pointer. Going through a method makes closures capture the
    /// whole (`Sync`) wrapper rather than the raw pointer field.
    #[inline]
    pub fn get(self) -> *mut T {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    #[test]
    fn runs_every_task_exactly_once() {
        let pool = Pool::new(4);
        for n in [1, 2, 3, 17, 1000] {
            let hits: Vec<AtomicU64> = (0..n).map(|_| AtomicU64::new(0)).collect();
            pool.for_each(n, |t| {
                hits[t].fetch_add(1, Ordering::Relaxed);
            });
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
        }
    }

    #[test]
    fn many_small_jobs_in_a_row() {
        let pool = Pool::new(3);
        let total = AtomicU64::new(0);
        for _ in 0..2000 {
            pool.for_each(8, |t| {
                total.fetch_add(t as u64, Ordering::Relaxed);
            });
        }
        assert_eq!(total.load(Ordering::Relaxed), 2000 * 28);
    }

    #[test]
    fn workers_wake_after_sleeping() {
        let pool = Pool::new(2);
        std::thread::sleep(SPIN_TIME * 3);
        let total = AtomicU64::new(0);
        pool.for_each(100, |t| {
            total.fetch_add(t as u64, Ordering::Relaxed);
        });
        assert_eq!(total.load(Ordering::Relaxed), 4950);
    }
}
