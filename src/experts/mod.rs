//! The routed experts of a model between VRAM, RAM and disk. A model says where its experts are (`Stack`), which ones each
//! chunk picked and when a chunk starts and ends; which expert lives where is decided here, the same way for all of them:
//! `usage` ranks them, `vram` swaps the most used ones into the free VRAM, `host` keeps the next ones in RAM when the
//! model is larger than that, `ahead` lets the GPU pick a token's experts without waiting for the CPU, and `tune` finds the side that runs the missing ones faster.
//! `ungated` and `card` run experts of two matrices on the CPU and on a GPU.
pub(crate) mod ahead;
pub(crate) mod card;
pub(crate) mod dispatch;
pub(crate) mod host;
pub(crate) mod pages;
pub mod slots;
pub(crate) mod tune;
pub(crate) mod ungated;
pub(crate) mod usage;
pub(crate) mod vram;

use crate::{tensor::mat::{Mat, dev}, files::gguf::Gguf};
use anyhow::{Context, Result};
use std::sync::{Arc, Mutex, MutexGuard, Weak, atomic::{AtomicUsize, Ordering::Relaxed}};

/// An expert: its layer and its number.
pub(crate) type Id = (usize, usize);
/// The tensor ids of an expert's matrices in VRAM, in the order of `Stack::mats`; `NONE` past the last one.
pub(crate) type Ids = [u32; 3];
pub(crate) const NONE: u32 = u32::MAX;

/// Which experts of a layer are in VRAM.
pub(crate) struct Table {
    pub exps: Vec<Option<Ids>>,
    pub loaded: usize,
    /// Counts the changes of `exps`.
    pub version: u64,
}
impl Table {
    pub(crate) fn new(n_expert: usize) -> Arc<Mutex<Self>> { Arc::new(Mutex::new(Table { exps: vec![None; n_expert], loaded: 0, version: 0 })) }
}

/// The experts of one layer: up to three matrices that each stack all of them.
pub(crate) struct Stack<'a> { pub layer: usize, pub card: usize, pub mats: Vec<Mat<'a>>, pub table: Arc<Mutex<Table>> }

impl<'a> Stack<'a> {
    /// The matrices of expert `e` whose RAM is freed while a slot holds them. The up slice of an EXL3 expert spans all
    /// but the last scales of down.
    fn held(&self, e: usize, n_expert: usize) -> impl Iterator<Item = &'a [u8]> {
        let n = if self.mats[0].ty == crate::quant::GgmlType::EXL3 { 1 } else { self.mats.len() };
        self.mats[..n].iter().map(move |m| m.expert_host(e, n_expert).data)
    }
    /// Before the CPU reads `experts`: load those from the file whose RAM was freed.
    pub(crate) fn in_ram(&self, experts: impl IntoIterator<Item = usize>, n_expert: usize) -> Result<()> {
        if !crate::files::weights::gave_back() { return Ok(()); }
        for e in experts { for b in self.held(e, n_expert) { crate::files::weights::put_back(b)?; } }
        Ok(())
    }
    fn bytes(&self, n_expert: usize) -> usize {
        if self.mats[0].ty == crate::quant::GgmlType::EXL3 { return self.mats[0].data.len() / n_expert; }
        self.mats.iter().map(|m| m.expert_host(0, n_expert).data.len()).sum()
    }
}

/// What a model decides about its cache.
pub(crate) struct Plan {
    pub name: &'static str,
    /// The GPU can run these experts from slots.
    pub vram: bool,
    /// The model reads the experts it misses through `Cache::fetch` or `Cache::host`.
    pub host: bool,
    /// An expert in VRAM needs no copy in RAM: every CPU path of the model asks for it first (`Stack::in_ram`).
    pub free_ram: bool,
    /// Bytes of VRAM the model still allocates after it is loaded.
    pub state: usize,
    /// Go on with the usage of earlier runs, and save this one's.
    pub remember: bool,
}

/// Copies `Cache::fetch` made, which stay while this lives.
#[derive(Default)]
pub(crate) struct Fetched<'c> { at: std::collections::HashMap<usize, &'c [u8]>, _pins: Option<host::Pins<'c>> }
impl Fetched<'_> {
    pub(crate) fn of<'s, 'm: 's>(&'s self, m: Mat<'m>) -> Mat<'s> {
        let mut m: Mat<'s> = m;
        if let Some(d) = self.at.get(&(m.data.as_ptr() as usize)) { m.data = d; }
        m
    }
}

pub(crate) struct Cache {
    name: &'static str,
    n_expert: usize,
    /// By layer.
    stacks: Vec<Option<Stack<'static>>>,
    pub(crate) usage: Mutex<usage::Usage>,
    pub(crate) vram: Option<Mutex<vram::Vram>>,
    pub(crate) host: Option<Arc<host::HostCache>>,
    /// Picks served by VRAM, and the others, since the start.
    hits: [AtomicUsize; 2],
    /// Held while GPU work that uses the slots is under way.
    guard: Arc<Mutex<()>>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> { m.lock().unwrap_or_else(|e| e.into_inner()) }

impl Cache {
    /// The cache for the experts of `stacks` in a model of `n_layer` layers. It keeps pointers into `g`'s mapping, so it
    /// has to go before the file does, like the model that owns it. None when all of them are always in reach anyway.
    pub(crate) fn new(g: &Gguf, plan: Plan, n_layer: usize, n_expert: usize, stacks: Vec<Stack>, guard: Arc<Mutex<()>>) -> Option<Arc<Self>> {
        if stacks.is_empty() || n_expert == 0 { return None; }
        let lens: Vec<usize> = stacks.iter().flat_map(|s| s.mats.iter().flat_map(|m| (0..n_expert).map(|e| m.expert_host(e, n_expert).data.len()))).collect();
        let host = plan.host.then(|| host::HostCache::for_model(g, &lens, plan.name)).flatten().map(Arc::new);
        Self::with_host(Some(g), plan, n_layer, n_expert, stacks, guard, host)
    }

    pub(crate) fn with_host(file: Option<&Gguf>, plan: Plan, n_layer: usize, n_expert: usize, stacks: Vec<Stack>, guard: Arc<Mutex<()>>, host: Option<Arc<host::HostCache>>) -> Option<Arc<Self>> {
        // SAFETY: slices of the mapped file, which outlives the model and so this cache.
        let stacks: Vec<Stack<'static>> = unsafe { std::mem::transmute::<Vec<Stack<'_>>, Vec<Stack<'static>>>(stacks) };
        let mut by_layer: Vec<Option<Stack<'static>>> = (0..n_layer).map(|_| None).collect();
        let copy = |s: &Stack<'static>| Stack { layer: s.layer, card: s.card, mats: s.mats.clone(), table: Arc::clone(&s.table) };
        for s in stacks { let il = s.layer; by_layer[il] = Some(s); }
        let bytes: Vec<usize> = by_layer.iter().map(|s| s.as_ref().map_or(0, |s| s.bytes(n_expert))).collect();
        let vram = plan.vram.then(dev::get).flatten().and_then(|d| {
            let fits = by_layer.iter().map(|s| s.as_ref().filter(|s| s.mats.iter().all(|m| crate::backend::upload_type(m.ty) == m.ty)).map(copy)).collect();
            vram::Vram::new(&lock(d), fits, n_expert, plan.state, plan.free_ram)
        });
        let ram = match &host {
            Some(h) => h.capacity() / 10 * 9,
            None if crate::files::weights::fits_ram() => 0,
            // A soft target for the page cache: room stays for the OS, scratch, K/V and experts not seen yet.
            None => (crate::files::weights::ram_budget().unwrap_or(0) as usize).saturating_sub(6 << 30) / 4 * 3,
        };
        if vram.is_none() && ram == 0 { return None; }
        let file = file.filter(|_| plan.remember && !crate::settings::get().fixed_experts);
        let c = Arc::new(Cache { name: plan.name, n_expert, stacks: by_layer, usage: Mutex::new(usage::Usage::new(file, bytes, n_expert, ram, vram.is_some())),
            vram: vram.map(Mutex::new), host, hits: Default::default(), guard });
        *lock(&SERVED) = Arc::downgrade(&c);
        Some(c)
    }

    /// Give the free VRAM to experts and the RAM tier to the next ones, the most used of earlier runs first.
    pub(crate) fn open(self: &Arc<Self>) {
        let t = std::time::Instant::now();
        if let (Some(v), Some(d)) = (&self.vram, dev::get()) {
            let (mut v, mut d, mut u) = (lock(v), lock(d), lock(&self.usage));
            d.expert_cache = Arc::downgrade(self);
            if let Err(e) = v.place(&mut d, &u, self.host.as_deref(), usize::MAX, usize::MAX) { crate::say!("{}: experts in VRAM: {e:#}", self.name); }
            if self.host.is_none() { v.free_proven(&u, true); }
            let (count, bytes) = v.usage();
            u.set_vram(bytes);
            crate::say!("{}: {} MiB of VRAM for routed experts, {count} of the most used loaded in {:.1} s", self.name, bytes >> 20, t.elapsed().as_secs_f64());
        }
        if let Some(h) = &self.host {
            let u = lock(&self.usage);
            h.warm(u.warm().filter_map(|(il, e)| self.stacks[il].as_ref().map(|s| (s, e)))
                .flat_map(|(s, e)| s.mats.iter().map(move |m| { let d = m.expert_host(e, self.n_expert).data; (d.as_ptr() as usize, d.len()) })));
        }
    }

    /// Before a chunk of `n` tokens: give VRAM back when K/V and scratch may need it.
    pub(crate) fn before(&self, n: usize) -> Result<()> {
        let (Some(v), Some(d)) = (&self.vram, dev::get()) else { return Ok(()) };
        // Asking the driver for free memory every token would be waste: decoding only grows slowly.
        if n < 32 && !lock(&self.usage).soon() { return Ok(()); }
        let (mut v, mut d) = (lock(v), lock(d));
        v.make_room(&mut d, &lock(&self.usage), n).with_context(|| format!("{} expert slots", self.name))
    }

    /// `picks`: the experts that `n` tokens picked in layer `il`, one item a use.
    pub(crate) fn routed(&self, il: usize, n: usize, picks: impl IntoIterator<Item = usize>) {
        let table = self.stack(il).map(|s| lock(&s.table));
        let (mut hit, mut all) = (0, 0);
        lock(&self.usage).observe(il, n, picks.into_iter().inspect(|&e| {
            all += 1;
            hit += table.as_ref().is_some_and(|t| t.exps[e].is_some()) as usize;
        }));
        self.hits[0].fetch_add(hit, Relaxed);
        self.hits[1].fetch_add(all - hit, Relaxed);
    }

    /// After a chunk of `n` tokens, with no GPU work left: let the experts in VRAM and RAM follow the routing.
    pub(crate) fn after(&self, n: usize) -> Result<()> {
        if crate::settings::get().fixed_experts || !lock(&self.usage).advance(n) { return Ok(()); }
        if let (Some(v), Some(d)) = (&self.vram, dev::get()) {
            let (mut v, mut d, mut u) = (lock(v), lock(d), lock(&self.usage));
            let swaps = v.swaps_after(n);
            v.place(&mut d, &u, self.host.as_deref(), swaps, 1).with_context(|| format!("{} expert slots", self.name))?;
            u.set_vram(v.usage().1);
        }
        let moves = lock(&self.usage).age();
        // The host cache, when present, decides what stays in RAM itself.
        if self.host.is_none() {
            use rayon::prelude::*;
            let data = |&(il, e): &Id| self.stacks[il].as_ref().unwrap().mats.iter().map(move |m| m.expert_host(e, self.n_expert).data);
            moves.warm.par_iter().for_each(|i| data(i).for_each(|d| { pages::prefetch(d); }));
            moves.cool.par_iter().for_each(|i| data(i).for_each(pages::cool));
        }
        Ok(())
    }

    /// Make the bytes of these experts readable in RAM, for the CPU or for a copy to the GPU: from the host cache, or
    /// from the file when their RAM was freed. `keep[i]`: expert `i` is likely needed again.
    pub(crate) fn fetch(&self, il: usize, experts: &[usize], keep: &[bool]) -> Result<Fetched<'_>> {
        let Some(s) = self.stack(il) else { return Ok(Fetched::default()) };
        let Some(h) = &self.host else { s.in_ram(experts.iter().copied(), self.n_expert)?; return Ok(Fetched::default()) };
        let k = s.mats.len();
        let data: Vec<&[u8]> = experts.iter().flat_map(|&e| s.mats.iter().map(move |m| m.expert_host(e, self.n_expert).data)).collect();
        let keep: Vec<bool> = keep.iter().flat_map(|&b| std::iter::repeat_n(b, k)).collect();
        let (copies, pins) = h.fetch(&data, &keep);
        pins.wait();
        Ok(Fetched { at: data.iter().zip(copies).map(|(d, c)| (d.as_ptr() as usize, c.0)).collect(), _pins: Some(pins) })
    }

    pub(crate) fn in_ram(&self, il: usize, experts: impl IntoIterator<Item = usize>) -> Result<()> {
        self.stack(il).map_or(Ok(()), |s| s.in_ram(experts, self.n_expert))
    }

    /// Whether the expert belongs in RAM.
    pub(crate) fn hot(&self, il: usize, e: usize) -> bool { lock(&self.usage).hot(il, e) }
    pub(crate) fn stack(&self, il: usize) -> Option<&Stack<'static>> { self.stacks[il].as_ref() }
    /// After a reply: free the RAM of experts that stay in VRAM, and save the routing statistics for the next start.
    pub(crate) fn rest(&self) {
        if let (Some(v), None) = (&self.vram, &self.host) { lock(v).free_proven(&lock(&self.usage), false); }
        self.save();
    }
    /// Save the routing statistics for the next start.
    pub(crate) fn save(&self) { lock(&self.usage).save(); }
    /// Hold this while the GPU works with the slots.
    pub(crate) fn working(&self) -> MutexGuard<'_, ()> { lock(&self.guard) }

    /// Bytes of GPU `card` that experts fill now.
    pub(crate) fn vram_on(&self, card: usize) -> usize { self.vram.as_ref().map_or(0, |v| lock(v).bytes_on(card)) }
    /// Free `bytes` on GPU `card` for state that found no room. Nothing when the slots are being changed right now.
    pub(crate) fn yield_to(&self, d: &mut dev::Dev, card: usize, bytes: usize) {
        let (Some(v), Ok(free)) = (&self.vram, d.parts[card].be.mem_info()) else { return };
        if let Ok(mut v) = v.try_lock() {
            let r = v.shrink(d, self.usage.try_lock().ok().as_deref(), free.0 + bytes);
            if let Err(e) = r { crate::say!("{}: no VRAM freed: {e:#}", self.name); }
        }
    }

    pub(crate) fn stats(&self) -> crate::engine::ExpertStats {
        let total = self.stacks.iter().flatten().count() * self.n_expert;
        let (resident, swaps) = self.vram.as_ref().map_or((0, 0), |v| { let v = lock(v); (v.usage().0, v.swaps) });
        let [hits, misses] = [0, 1].map(|i| self.hits[i].load(Relaxed));
        crate::engine::ExpertStats { hits, misses, swaps, resident, total, cached: self.vram.is_some(), all_fast: resident == total, ..Default::default() }
    }
}

impl Drop for Cache {
    fn drop(&mut self) { self.save(); }
}

/// The experts of the served model, for the image encoder, which has a GPU context of its own.
static SERVED: Mutex<Weak<Cache>> = Mutex::new(Weak::new());
pub(crate) fn served() -> Option<Arc<Cache>> { lock(&SERVED).upgrade() }

/// Keeps VRAM free for an image until dropped. The experts then grow back.
pub(crate) struct ImageRoom(Option<Arc<Cache>>);

pub(crate) fn image_room() -> ImageRoom {
    let Some(c) = served().filter(|c| c.vram.is_some()) else { return ImageRoom(None) };
    {
        // Between two chunks: no queued work uses the slots.
        let _idle = c.working();
        let mut v = lock(c.vram.as_ref().unwrap());
        v.hold(true);
        if let Some(d) = dev::get() && let Err(e) = v.shrink(&mut lock(d), None, vram::IMAGE_ROOM) {
            crate::say!("{}: no VRAM freed for the image: {e:#}", c.name);
        }
    }
    ImageRoom(Some(c))
}

impl Drop for ImageRoom {
    fn drop(&mut self) { if let Some(c) = &self.0 { lock(c.vram.as_ref().unwrap()).hold(false); } }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::GgmlType;

    /// Experts of three matrices in two layers, more than the slots hold: the used ones take the slots, whole, lookups
    /// find them there, and the slots give their room back.
    #[test]
    #[ignore = "run alone with a GPU"]
    fn used_experts_take_the_slots_and_give_them_back() {
        let (rows, cols, n) = (64usize, 256usize, 60usize);
        let len = rows * cols * 4;
        let bytes: Vec<u8> = (0..6 * n * len).map(|i| (i * 31 + i / 977) as u8 & 0x3f).collect();
        let stack = |k: usize| Mat { data: &bytes[k * n * len..(k + 1) * n * len], ty: GgmlType::F32, rows: rows * n, cols, scale: 1.0, cpu: false, gpu: None, expert_stride: 0, nvfp4_scale_off: None };
        let all = [[stack(0), stack(1), stack(2)], [stack(3), stack(4), stack(5)]];
        const ROOM: usize = 32;
        crate::settings::update(|s| s.gpu = Some(true));
        {
            let mut d = lock(dev::get().expect("a GPU"));
            d.parts.truncate(1);
            let left = d.part_budget_left(0);
            d.parts[0].budget -= left - 3 * ROOM * len;
        }
        crate::settings::update(|s| s.testing.weight_budget = Some(1));
        let stacks = all.iter().enumerate().map(|(layer, m)| Stack { layer, card: 0, mats: m.to_vec(), table: Table::new(n) }).collect();
        let plan = Plan { name: "test", vram: true, host: false, free_ram: true, state: 0, remember: false };
        let c = Cache::with_host(None, plan, 2, n, stacks, Default::default(), None).unwrap();
        crate::settings::update(|s| s.testing.weight_budget = None);
        c.open();
        assert_eq!(c.stats().resident, ROOM, "the free slots are not filled");
        let hit = |il: usize, e: usize| all[il].iter().filter(|m| m.expert_opt(e, n, false).gpu.is_some()).count();
        // The text uses ten experts of each layer, then ten others.
        for from in [50, 20] {
            for _ in 0..400 { for il in 0..2 { c.routed(il, 1, from..from + 10); } c.after(1).unwrap(); }
            for il in 0..2 { assert!((from..from + 10).all(|e| hit(il, e) == 3), "used experts have no slots"); }
            assert!((0..n).all(|e| hit(0, e) % 3 == 0), "an expert is in VRAM in part");
            lock(c.vram.as_ref().unwrap()).check(&lock(dev::get().unwrap())).unwrap();
        }
        let s = c.stats();
        assert!(s.resident == ROOM && s.hits > s.misses, "{s:?}");
        // State without room gets that of the slots.
        let used = lock(c.vram.as_ref().unwrap()).usage().1;
        let mut d = lock(dev::get().unwrap());
        d.release(0, used);
        drop(d);
        assert_eq!(c.stats().resident, 0);
        assert!((0..n).all(|e| hit(0, e) == 0 && hit(1, e) == 0));
    }
}
