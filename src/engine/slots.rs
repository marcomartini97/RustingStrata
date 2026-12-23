//! `--parallel`: several sequences on the same weights. A model says how to make one more; how many fit, and which request
//! runs on which, is decided here and in `sched`.
use super::kv::Sequence;
use crate::deepseek::mat::dev;

/// A sequence that can have others next to it on the same weights.
pub trait Forks: Sequence + Sized {
    /// Another, empty sequence. For a model that is `Clone`: [`copy`].
    fn fork(&self) -> Self;
    /// Before the first fork: turns off what only a lone sequence can do, and allocates what all of them share.
    fn before_forks(&mut self, _n: usize) {}
    /// The VRAM that each sequence keeps on this card. What gives way when VRAM is short does not count.
    fn vram_on(&self, _card: usize) -> usize { 0 }
}

/// A fork of a model whose fields are all either shared (`Arc`) or its own.
pub fn copy<T: Sequence + Clone>(m: &T) -> T { let mut s = m.clone(); s.clear(); s }

/// VRAM that stays free for the caches that come and go.
const ROOM: usize = 256 << 20;

/// Sequences of `each` bytes that fit in `free`, after `ROOM`.
fn fit(free: usize, each: usize) -> usize { free.saturating_sub(ROOM).checked_div(each).unwrap_or(usize::MAX) }

/// Up to `n` forks of `m`, as many as fit next to it.
pub fn forks<T: Forks>(m: &mut T, n: usize) -> Vec<T> {
    if n == 0 { return vec![]; }
    m.before_forks(n);
    let mut all = n + 1;
    if let Some(dev) = dev::get() {
        let free: Vec<Option<usize>> = dev.lock().unwrap().parts.iter().map(|p| p.be.mem_info().ok().map(|i| i.0)).collect();
        let experts = crate::experts::served();
        for (card, free) in free.into_iter().enumerate() {
            let Some(free) = free else { continue };
            // They may take up to half of the VRAM that experts fill.
            all = all.min(fit(free + experts.as_ref().map_or(0, |c| c.vram_on(card)) / 2, m.vram_on(card)));
        }
    }
    (1..all).map(|_| m.fork()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sequences_fit_after_the_room_for_caches() {
        assert_eq!(fit(ROOM + 600, 100), 6);
        assert_eq!(fit(ROOM - 1, 100), 0);
        assert_eq!(fit(ROOM - 1, 0), usize::MAX); // a card without state limits nothing
    }
}
