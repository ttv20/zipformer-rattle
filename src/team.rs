//! Threads that share the work of one chunk. They live only while it is computed, and take small tasks
//! from one counter, so a fast core takes more of them than a slow one.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::{AcqRel, Acquire, Relaxed, Release}};

/// A task's number, and which thread runs it: 0 for the caller's.
type Job<'a> = &'a (dyn Fn(usize, usize) + Sync);

pub struct Team {
    pub threads: usize,
    job: UnsafeCell<Option<Job<'static>>>,
    /// How many tasks there are, those that nobody took yet, and those that are done.
    all: AtomicUsize,
    left: AtomicUsize,
    done: AtomicUsize,
    over: AtomicBool,
    /// The cores that the other threads may use, as bits, or 0 for all.
    fast: u64,
}

// SAFETY: `job` changes only in `run`, which one thread calls, and only while no task is left or runs.
// The others read it only once they took a task.
unsafe impl Sync for Team {}
unsafe impl Send for Team {}

impl Default for Team {
    fn default() -> Team {
        Team::new(1)
    }
}

impl Team {
    /// A build for WebAssembly without shared memory has no threads, so there it is always one.
    pub fn new(threads: usize) -> Team {
        Team {
            threads: if cfg!(all(target_arch = "wasm32", not(target_feature = "atomics"))) { 1 } else { threads.clamp(1, 8) },
            job: UnsafeCell::new(None),
            all: AtomicUsize::new(0),
            left: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            over: AtomicBool::new(false),
            fast: if threads > 1 { cores::fast() } else { 0 },
        }
    }

    /// Runs `f` with the other threads around. Without this, `run` still works, on one thread.
    pub fn gather<T>(&self, f: impl FnOnce() -> T) -> T {
        if self.threads == 1 {
            return f();
        }
        self.over.store(false, Release);
        std::thread::scope(|s| {
            for me in 1..self.threads {
                s.spawn(move || self.help(me));
            }
            let result = f();
            self.over.store(true, Release);
            result
        })
    }

    /// Runs `f` for each of `n` tasks, and returns when all are done. Tasks don't call this, and one
    /// thread at a time does.
    pub fn run(&self, n: usize, f: Job) {
        if self.threads == 1 || n <= 1 {
            for i in 0..n {
                f(i, 0);
            }
            return;
        }
        // SAFETY: no task is left, so nobody reads `job`, and `f` outlives the tasks, which end below.
        unsafe { *self.job.get() = Some(core::mem::transmute::<Job, Job<'static>>(f)) };
        self.all.store(n, Relaxed);
        self.done.store(0, Relaxed);
        self.left.store(n, Release);
        while self.take(0) {}
        wait(|| self.done.load(Acquire) == n);
    }

    /// Runs one task, if any is left.
    fn take(&self, me: usize) -> bool {
        let mut left = self.left.load(Acquire);
        while left > 0 {
            match self.left.compare_exchange_weak(left, left - 1, AcqRel, Acquire) {
                Ok(_) => {
                    // SAFETY: `run` waits for this task, so the job stays.
                    if let Some(f) = unsafe { *self.job.get() } {
                        // In order, so that the last one, often a smaller one, is what the others wait for.
                        f(self.all.load(Relaxed) - left, me);
                    }
                    self.done.fetch_add(1, Release);
                    return true;
                }
                Err(now) => left = now,
            }
        }
        false
    }

    fn help(&self, me: usize) {
        cores::stay(self.fast);
        while !self.over.load(Acquire) {
            wait(|| self.left.load(Relaxed) > 0 || self.over.load(Relaxed));
            while self.take(me) {}
        }
    }
}

/// A phone starts a new thread on a slow core, where one task takes as long as four elsewhere, and the
/// caller waits for it.
#[cfg(all(target_arch = "aarch64", any(target_os = "linux", target_os = "android")))]
mod cores {
    unsafe extern "C" {
        fn sched_setaffinity(pid: i32, size: usize, mask: *const u64) -> i32;
    }

    /// The cores whose top speed isn't the lowest, or 0 if they are all alike or unknown.
    pub fn fast() -> u64 {
        let speed = |i: usize| -> Option<u64> {
            let path = format!("/sys/devices/system/cpu/cpu{}/cpufreq/cpuinfo_max_freq", i);
            std::fs::read_to_string(path).ok()?.trim().parse().ok()
        };
        let all: Vec<u64> = (0..64).map_while(speed).collect();
        let least = all.iter().copied().min().unwrap_or(0);
        all.iter().enumerate().filter(|(_, v)| **v > least).fold(0, |mask, (i, _)| mask | 1 << i)
    }

    /// Keeps this thread on these cores. If the system refuses, it runs anywhere.
    pub fn stay(mask: u64) {
        if mask != 0 {
            // SAFETY: the mask is 8 bytes, and 0 is this thread.
            unsafe { sched_setaffinity(0, 8, &mask) };
        }
    }
}

#[cfg(not(all(target_arch = "aarch64", any(target_os = "linux", target_os = "android"))))]
mod cores {
    pub fn fast() -> u64 {
        0
    }

    pub fn stay(_mask: u64) {}
}

/// Spins, as what it waits for takes microseconds, but lets others run if it takes longer.
fn wait(ready: impl Fn() -> bool) {
    let mut turns = 0u32;
    while !ready() {
        turns = turns.wrapping_add(1);
        if turns % 4096 == 0 { std::thread::yield_now() } else { core::hint::spin_loop() }
    }
}

/// A slice whose parts different tasks write.
pub struct Shared<T>(*mut T, usize);

// SAFETY: `part` asks its callers to keep the parts apart.
unsafe impl<T: Send> Sync for Shared<T> {}

impl<T> Shared<T> {
    pub fn new(x: &mut [T]) -> Shared<T> {
        Shared(x.as_mut_ptr(), x.len())
    }

    /// # Safety
    /// The slice is still borrowed for this, and no two tasks hold the same number of it.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn part(&self, from: usize, n: usize) -> &mut [T] {
        assert!(from <= self.1 && n <= self.1 - from);
        unsafe { std::slice::from_raw_parts_mut(self.0.add(from), n) }
    }

    /// Where number `from` is, for tasks whose numbers alternate.
    pub fn at(&self, from: usize) -> *mut T {
        assert!(from <= self.1);
        self.0.wrapping_add(from)
    }
}
