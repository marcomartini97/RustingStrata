//! Shared scheduling policy, selected before each engine load like the expert tail limit.
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

const DEFAULT: u8 = 2;
static MODE: AtomicU8 = AtomicU8::new(DEFAULT);

pub fn configure(value: Option<bool>) {
    MODE.store(value.map_or(DEFAULT, u8::from), Relaxed);
}

pub(crate) fn enabled() -> bool {
    MODE.load(Relaxed) != 0
}

pub(crate) fn nemo_enabled() -> bool {
    match MODE.load(Relaxed) {
        DEFAULT => true,
        value => value != 0,
    }
}

pub(crate) fn join<A: Send, B: Send>(
    first: impl FnOnce() -> A + Send,
    second: impl FnOnce() -> B + Send,
) -> (A, B) {
    if enabled() {
        rayon::join(first, second)
    } else {
        (first(), second())
    }
}

/// `gpu` on a thread of its own, since it may wait for the GPU, while `cpu` has the whole pool. Without `both`, one after
/// the other. Returns what `gpu` does and the seconds `cpu` took.
pub(crate) fn beside<T: Send>(both: bool, gpu: impl FnOnce() -> anyhow::Result<T> + Send, cpu: impl FnOnce()) -> anyhow::Result<(T, f32)> {
    let timed = || { let t = std::time::Instant::now(); cpu(); t.elapsed().as_secs_f32() };
    if !both { let y = gpu()?; return Ok((y, timed())); }
    std::thread::scope(|s| {
        let gpu = s.spawn(gpu);
        let secs = timed();
        Ok((gpu.join().expect("the GPU's thread")?, secs))
    })
}
