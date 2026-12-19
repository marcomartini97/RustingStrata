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
        DEFAULT => std::env::var("STRATA_NEMO_OVERLAP").as_deref() != Ok("0"),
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
