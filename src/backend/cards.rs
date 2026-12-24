//! The cards of `--device`. A model gets one `Backend` a card and never asks which GPU is behind it.
//!
//! A GPU that is listed more than once (`--device 0,0`) stands in for as many cards: each has its share of the memory, and
//! panics when it is given memory of another one, which on two real GPUs would be a crash or a wrong result. That is a
//! weak test of a layer split on a machine with one GPU: it cannot show how fast one is, nor what only a second driver
//! context would.
use super::{Backend, Buf, GpuTensor, HcFused};
use std::{collections::BTreeMap, sync::Mutex};

/// Opens every device of a `--device` list, all or none.
pub fn open_all(kind: Option<&str>, devices: &[usize]) -> anyhow::Result<Vec<Box<dyn Backend>>> {
    super::check_devices(kind, devices)?;
    let mut said = vec![];
    devices.iter().enumerate().map(|(card, &d)| {
        let be = super::open(kind, d)?;
        let of = devices.iter().filter(|&&x| x == d).count();
        if of == 1 { return Ok(be); }
        if !said.contains(&d) { said.push(d); crate::say!("GPU {d} stands in for {of} cards: only for testing a split"); }
        Ok(Box::new(StandIn { be, card, of }) as Box<dyn Backend>)
    }).collect()
}

/// One of the `of` cards that a GPU stands in for.
pub(super) struct StandIn { pub(super) be: Box<dyn Backend>, card: usize, of: usize }

/// The card of every range of memory that stand-ins allocated: its end and the card, by its start.
static OWNERS: Mutex<BTreeMap<u64, (u64, usize)>> = Mutex::new(BTreeMap::new());

impl StandIn {
    fn owns(&self, b: &Buf) {
        let (at, end) = (b.addr(), b.addr() + b.len() as u64);
        // Not on the device: small numbers would pass for addresses in it.
        if at == 0 { return; }
        let mut o = OWNERS.lock().unwrap_or_else(|e| e.into_inner());
        // A view of memory it has.
        if o.range(..=at).next_back().is_some_and(|(_, r)| r.1 == self.card && end <= r.0) { return; }
        // Whatever was there before has been freed.
        let old: Vec<u64> = o.range(..end).rev().take_while(|(_, r)| r.0 > at).map(|(&a, _)| a).collect();
        for a in old { o.remove(&a); }
        if end > at { o.insert(at, (end, self.card)); }
    }
    fn check(&self, op: &str, at: u64) {
        let owner = OWNERS.lock().unwrap_or_else(|e| e.into_inner()).range(..=at).next_back().filter(|(_, r)| at < r.0).map(|(&a, r)| (at - a, r.0 - a, r.1));
        if let Some((off, len, o)) = owner && o != self.card { panic!("{op} on card {} got memory of card {o} (byte {off} of {len})", self.card); }
    }
}

/// An argument: the memory it names is looked at for the types below, by inherent methods that go before the trait's.
pub(super) struct Arg<'a, T: ?Sized>(pub(super) &'a T);
pub(super) trait Plain { fn look(&self, _: &StandIn, _: &str) {} }
impl<T: ?Sized> Plain for Arg<'_, T> {}
impl Arg<'_, u64> { pub(super) fn look(&self, c: &StandIn, op: &str) { c.check(op, *self.0); } }
impl Arg<'_, &Buf> { pub(super) fn look(&self, c: &StandIn, op: &str) { c.check(op, self.0.addr()); } }
impl Arg<'_, &GpuTensor> { pub(super) fn look(&self, c: &StandIn, op: &str) { c.check(op, self.0.ptr); } }
impl Arg<'_, &[u64]> {
    /// The tiles of `gemm_grouped` alternate with their rows.
    pub(super) fn look(&self, c: &StandIn, op: &str) { for &a in self.0.iter().step_by(if op == "gemm_grouped" { 2 } else { 1 }) { c.check(op, a); } }
}
impl Arg<'_, &HcFused<'_>> {
    pub(super) fn look(&self, c: &StandIn, op: &str) {
        let h = self.0;
        for a in [h.r, h.pre.map_or(0, |p| p.0), h.cnt, h.norm, h.xn, h.xq, h.part, h.inj, h.h, h.hq, h.down.ptr, h.inject.ptr, h.up.ptr] { c.check(op, a); }
    }
}

/// A result: new memory belongs to the card, and the card has its share of the GPU's.
pub(super) struct Got<T>(pub(super) T);
pub(super) trait Other<T> { fn seen(self, _: &StandIn) -> T; }
impl<T> Other<T> for Got<T> { fn seen(self, _: &StandIn) -> T { self.0 } }
impl Got<anyhow::Result<Buf>> { pub(super) fn seen(self, c: &StandIn) -> anyhow::Result<Buf> { self.0.inspect(|b| c.owns(b)) } }
impl Got<anyhow::Result<GpuTensor>> { pub(super) fn seen(self, c: &StandIn) -> anyhow::Result<GpuTensor> { self.0.inspect(|t| c.owns(&t._buf)) } }
impl Got<anyhow::Result<Option<Buf>>> { pub(super) fn seen(self, c: &StandIn) -> anyhow::Result<Option<Buf>> { self.0.inspect(|b| if let Some(b) = b { c.owns(b) }) } }
impl Got<anyhow::Result<(Buf, *mut u32)>> { pub(super) fn seen(self, c: &StandIn) -> anyhow::Result<(Buf, *mut u32)> { self.0.inspect(|b| c.owns(&b.0)) } }
/// `share`: a second handle of the same card.
impl Got<anyhow::Result<Box<dyn Backend>>> {
    pub(super) fn seen(self, c: &StandIn) -> anyhow::Result<Box<dyn Backend>> { Ok(Box::new(StandIn { be: self.0?, card: c.card, of: c.of })) }
}
/// `mem_info`.
impl Got<anyhow::Result<(usize, usize)>> { pub(super) fn seen(self, c: &StandIn) -> anyhow::Result<(usize, usize)> { self.0.map(|(free, total)| (free / c.of, total / c.of)) } }

/// Defines the trait `Backend`, and every method of it for a stand-in.
macro_rules! backend {
    ($(#[$a:meta])* pub trait Backend: Send { $($t:tt)* }) => {
        $(#[$a])* pub trait Backend: Send { $($t)* }
        const _: () = {
            use cards::{Arg, Got, StandIn};
            #[allow(unused_imports)]
            use cards::{Other as _, Plain as _};
            #[allow(clippy::too_many_arguments)]
            impl Backend for StandIn { cards::through! { $($t)* } }
        };
    };
}
macro_rules! through {
    () => {};
    ($(#[$m:meta])* fn $n:ident(&self $(, $a:ident: $t:ty)* $(,)?) $(-> $r:ty)?; $($rest:tt)*) => {
        fn $n(&self $(, $a: $t)*) $(-> $r)? { $(Arg(&$a).look(self, stringify!($n));)* Got(self.be.$n($($a),*)).seen(self) }
        cards::through! { $($rest)* }
    };
    ($(#[$m:meta])* fn $n:ident(&self $(, $a:ident: $t:ty)* $(,)?) $(-> $r:ty)? { $($b:tt)* } $($rest:tt)*) => {
        cards::through! { fn $n(&self $(, $a: $t)*) $(-> $r)?; $($rest)* }
    };
}
pub(super) use {backend, through};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stand_in_refuses_memory_of_another_card() {
        let card = |card| StandIn { be: crate::experts::slots::tests::copy_stub(|_, _| Ok(())), card, of: 2 };
        let (a, b) = (card(0), card(1));
        let at = 0x7000_0000_0000;
        a.owns(&Buf::new(at, 64, ()));
        b.owns(&Buf::new(at + 64, 64, ()));
        a.check("op", at + 63);
        b.check("op", at + 64);
        b.check("op", 12); // a number, not an address
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| b.check("op", at + 8))).is_err());
        // The first range was freed and is now part of one of the other card.
        b.owns(&Buf::new(at + 32, 32, ()));
        b.check("op", at + 40);
        a.check("op", at + 8);
    }
}
