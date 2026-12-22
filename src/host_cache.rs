//! A host-memory cache of routed expert matrices for models larger than RAM
//! (DeepSeek's own forward pass and the CPU expert worker of the others).
//!
//! The kernel's page cache is a poor cache for this access pattern. On a
//! 64 GB desktop decoding a 132 GB DeepSeek, about 53 GB of expert pages
//! stayed cached, yet the drive reads matched an LRU of only 20-28 GB:
//! readahead pages enter reclaim's coldest generation, and pages touched
//! only through the mapping are aged late. Here a matrix that misses VRAM
//! is copied into anonymous memory with direct reads (no second copy in the
//! page cache), and a plain LRU in each size class decides what stays.
//!
//! Reads run on a dedicated pool, in 512 KiB steps, so the CPU kernels can
//! start on the cached experts while the missing ones arrive: a slot's
//! `pending` count reaches zero once all of its bytes are in place.
//!
//! The cache serves bytes only. Device keys, routing and results still use
//! the mapped tensors, so a copy is interchangeable with the file's bytes.
use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Arc, Condvar, Mutex};

const PAGE: usize = 4096;
const NONE: u32 = u32::MAX;
/// Reads in steps of this size keep many requests in flight per matrix.
const STEP: usize = 512 << 10;

struct Source { start: usize, len: usize, direct: Option<File>, file: File }

struct Pool { base: memmap2::MmapMut, slot: usize, count: usize }

impl Drop for Pool {
    fn drop(&mut self) { crate::weights::forget_anon(&self.base); }
}

/// The LRU of one pool: slot links, most recent at `head`.
struct Lru {
    key: Vec<usize>,
    pins: Vec<u32>,
    prev: Vec<u32>,
    next: Vec<u32>,
    head: u32,
    tail: u32,
    used: u32,
}

impl Lru {
    fn new(count: usize) -> Self {
        Lru { key: vec![0; count], pins: vec![0; count], prev: vec![NONE; count], next: vec![NONE; count], head: NONE, tail: NONE, used: 0 }
    }

    fn unlink(&mut self, s: u32) {
        let (p, n) = (self.prev[s as usize], self.next[s as usize]);
        if p == NONE { self.head = n } else { self.next[p as usize] = n }
        if n == NONE { self.tail = p } else { self.prev[n as usize] = p }
        self.prev[s as usize] = NONE;
        self.next[s as usize] = NONE;
    }

    fn push_front(&mut self, s: u32) {
        self.next[s as usize] = self.head;
        self.prev[s as usize] = NONE;
        if self.head != NONE { self.prev[self.head as usize] = s; }
        self.head = s;
        if self.tail == NONE { self.tail = s; }
    }

    fn linked(&self, s: u32) -> bool { self.head == s || self.prev[s as usize] != NONE }

    /// Make `s` the next slot to reuse.
    fn demote(&mut self, s: u32) {
        if self.linked(s) { self.unlink(s); }
        self.prev[s as usize] = self.tail;
        self.next[s as usize] = NONE;
        if self.tail != NONE { self.next[self.tail as usize] = s; }
        self.tail = s;
        if self.head == NONE { self.head = s; }
    }

    fn touch(&mut self, s: u32) {
        if self.head != s { self.unlink(s); self.push_front(s); }
    }

    /// A never used slot, else the least recent one nobody holds or fills.
    fn take(&mut self, busy: impl Fn(u32) -> bool) -> Option<u32> {
        if (self.used as usize) < self.key.len() {
            self.used += 1;
            return Some(self.used - 1);
        }
        let mut s = self.tail;
        while s != NONE && (self.pins[s as usize] > 0 || busy(s)) { s = self.prev[s as usize]; }
        (s != NONE).then_some(s)
    }
}

/// One step of a slot's fill: `len` bytes from `off` in source `src` to `dst`.
struct Chunk { pool: u8, slot: u32, src: u32, off: usize, len: usize, dst: usize }

/// Reads a dispatched layer waits for, then warming (`warm`).
#[derive(Default)]
struct Queue { urgent: VecDeque<Chunk>, warm: VecDeque<Chunk> }

/// The cache proper, shared with its read pool.
pub(crate) struct Cache {
    sources: Vec<Source>,
    pools: Vec<Pool>,
    state: Mutex<State>,
    /// Per pool and slot, steps not yet in place.
    pending: Vec<Box<[AtomicU32]>>,
    queue: Mutex<Queue>,
    wake: Condvar,
    closed: AtomicBool,
    threads: usize,
    /// Matrices to read while nothing else is queued (`warm`), as (address, length).
    warm: Mutex<VecDeque<(usize, usize)>>,
    read: AtomicU64,
    copied: AtomicU64,
    pub(crate) hits: AtomicU64,
    pub(crate) misses: AtomicU64,
    /// Milliseconds since `epoch` at the last fetch.
    last: AtomicU64,
    /// Forward passes running (`busy`).
    active: AtomicU32,
    epoch: std::time::Instant,
    verify: bool,
}

impl Cache {
    fn run(&self) {
        loop {
            let job = {
                let mut q = self.queue.lock().unwrap();
                loop {
                    if self.closed.load(Relaxed) { return; }
                    if let Some(job) = q.urgent.pop_front().or_else(|| q.warm.pop_front()) { break job; }
                    // Idle: queue the next matrix to warm, if any, unless a
                    // request is running (it would compete for the drive).
                    let quiet = self.active.load(Relaxed) == 0 && self.epoch.elapsed().as_millis() as u64 >= self.last.load(Relaxed) + 500;
                    let next = if quiet { self.warm.lock().unwrap().pop_front() } else { None };
                    if next.is_none() && !quiet && !self.warm.lock().unwrap().is_empty() {
                        q = self.wake.wait_timeout(q, std::time::Duration::from_millis(100)).unwrap().0;
                        continue;
                    }
                    if let Some((a, n)) = next {
                        drop(q);
                        // SAFETY: an address from `warm`, within the mapping (only used as a key and source offset).
                        let m = unsafe { std::slice::from_raw_parts(a as *const u8, n) };
                        self.request(&[m], None);
                        q = self.queue.lock().unwrap();
                        continue;
                    }
                    q = self.wake.wait(q).unwrap();
                }
            };
            self.fill(&job);
            self.pending[job.pool as usize][job.slot as usize].fetch_sub(1, Release);
        }
    }

    fn fill(&self, c: &Chunk) {
        let src = &self.sources[c.src as usize];
        // The mapping may end inside the last page.
        let n = c.len.min(src.len - c.off);
        // SAFETY: the slot is unpinned only after `pending` reaches zero, and
        // the cache joins this pool before unmapping its slots.
        let dst = unsafe { std::slice::from_raw_parts_mut(c.dst as *mut u8, c.len) };
        // SAFETY: the mapping outlives the model and so this pool.
        let from = unsafe { std::slice::from_raw_parts((src.start + c.off) as *const u8, n) };
        if cached(from) == Some(true) {
            dst[..n].copy_from_slice(from);
            self.copied.fetch_add(n as u64, Relaxed);
            crate::weights::drop_cached(from);
        } else if read_all(src.direct.as_ref().unwrap_or(&src.file), dst, c.off as u64, src.len - c.off) {
            self.read.fetch_add(n as u64, Relaxed);
        } else {
            // A failed direct read falls back to the page cache.
            dst[..n].copy_from_slice(from);
        }
        if self.verify { assert!(dst[..n] == *from, "host cache copy differs from the file"); }
    }
}

struct State { map: HashMap<usize, (u8, u32)>, lru: Vec<Lru> }

/// The cache and its read pool, joined on drop.
pub(crate) struct HostCache { cache: Arc<Cache>, threads: Vec<std::thread::JoinHandle<()>> }

impl std::ops::Deref for HostCache {
    type Target = Cache;
    fn deref(&self) -> &Cache { &self.cache }
}

/// Bytes of all live caches (`live`).
static LIVE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Bytes of all live host expert caches, which other RAM users leave to them (`ngram_cache`).
pub(crate) fn live() -> usize { LIVE.load(Relaxed) }

impl Drop for HostCache {
    fn drop(&mut self) {
        LIVE.fetch_sub(self.cache.capacity(), Relaxed);
        {
            let _q = self.cache.queue.lock().unwrap();
            self.cache.closed.store(true, Relaxed);
        }
        self.cache.wake.notify_all();
        for t in self.threads.drain(..) { let _ = t.join(); }
    }
}

/// Copies handed out by `fetch`: none is reused until this is dropped.
pub(crate) struct Pins<'c> { cache: &'c Cache, slots: Vec<(u8, u32)> }

impl Pins<'_> {
    /// Wait until every pinned copy is complete.
    pub(crate) fn wait(&self) {
        for &(p, s) in &self.slots { wait(&self.cache.pending[p as usize][s as usize]); }
    }
}

impl Drop for Pins<'_> {
    fn drop(&mut self) {
        if self.slots.is_empty() { return; }
        // A copy may still be in flight when the caller gave up on it.
        self.wait();
        let mut st = self.cache.state.lock().unwrap();
        for &(p, s) in &self.slots { st.lru[p as usize].pins[s as usize] -= 1; }
    }
}

/// Spin briefly, then yield, until `pending` is zero.
pub(crate) fn wait(pending: &AtomicU32) {
    let mut spins = 0u32;
    while pending.load(Acquire) != 0 {
        spins += 1;
        if spins < 128 { std::hint::spin_loop() } else { std::thread::yield_now() }
    }
}

/// A matrix from `fetch`: its bytes and, while they are still arriving, the count to wait on.
pub(crate) type Copy<'m> = (&'m [u8], Option<&'m AtomicU32>);

impl HostCache {
    /// The cache for a model larger than RAM whose routed matrices have the
    /// given lengths (one entry per matrix): available RAM less
    /// STRATA_HOST_RESERVE_MIB (6 GiB), or STRATA_HOST_CACHE_MIB.
    /// None when the model fits in RAM, with less than 1 GiB to give, or
    /// under STRATA_HOST_CACHE=0. `what` names the model in the log line.
    pub(crate) fn for_model(g: &crate::gguf::Gguf, lens: &[usize], what: &str) -> Option<Self> {
        if crate::weights::fits_ram() || std::env::var("STRATA_HOST_CACHE").as_deref() == Ok("0") || lens.is_empty() { return None; }
        let mib = |key: &str| std::env::var(key).ok().and_then(|v| v.parse::<usize>().ok()).map(|v| v << 20);
        // Another live cache (a draft model's, or a model being replaced) has not touched all of its memory yet.
        let bytes = match mib("STRATA_HOST_CACHE_MIB") {
            Some(b) => b,
            None => (crate::weights::ram_budget()? as usize).saturating_sub(mib("STRATA_HOST_RESERVE_MIB").unwrap_or(6 << 30))
                .saturating_sub(LIVE.load(Relaxed)),
        };
        // Too little RAM for a useful cache: keep the page cache path.
        if bytes < 1 << 30 && std::env::var_os("STRATA_HOST_CACHE_MIB").is_none() { return None; }
        let cache = Self::new(g, lens, bytes)?;
        crate::say!("{what} host expert cache: {} MiB of {} MiB routed experts{}", cache.capacity() >> 20,
            lens.iter().sum::<usize>() >> 20, if cache.direct() { ", direct reads" } else { "" });
        Some(cache)
    }

    /// A cache of `bytes` for matrices of the given lengths, each class
    /// sized by its share of `lens` (one entry per matrix in the model).
    pub(crate) fn new(g: &crate::gguf::Gguf, lens: &[usize], bytes: usize) -> Option<Self> {
        let mut sources = Vec::new();
        for (start, len, path) in g.file_spans() {
            let file = File::open(&path).ok()?;
            sources.push(Source { start, len, direct: open_direct(&path), file });
        }
        sources.sort_by_key(|s| s.start);
        let mut classes = std::collections::BTreeMap::<usize, usize>::new();
        for &l in lens { *classes.entry(slot_for(l)).or_default() += 1; }
        let total = classes.iter().map(|(s, c)| s * c).sum::<usize>();
        if total == 0 { return None; }
        let mut pools = Vec::new();
        for (&slot, &count) in &classes {
            let share = (bytes as f64 * (slot * count) as f64 / total as f64) as usize;
            let count = (share / slot).min(count);
            if count == 0 { continue; }
            let base = memmap2::MmapOptions::new().len(count * slot).map_anon().ok()?;
            #[cfg(target_os = "linux")]
            let _ = base.advise(memmap2::Advice::HugePage);
            // `weights::cold` and `drop_cached` must not free these pages.
            crate::weights::anon(&base, None);
            pools.push(Pool { base, slot, count });
        }
        if pools.is_empty() { return None; }
        let lru = pools.iter().map(|p| Lru::new(p.count)).collect();
        let n = std::env::var("STRATA_READ_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(16usize).max(1);
        let cache = Arc::new(Cache {
            sources, pending: pools.iter().map(|p| (0..p.count).map(|_| AtomicU32::new(0)).collect()).collect(), pools,
            state: Mutex::new(State { map: HashMap::new(), lru }),
            queue: Mutex::new(Queue::default()), wake: Condvar::new(), closed: AtomicBool::new(false), threads: n,
            warm: Mutex::new(VecDeque::new()), read: AtomicU64::new(0), copied: AtomicU64::new(0),
            hits: AtomicU64::new(0), misses: AtomicU64::new(0), last: AtomicU64::new(0), active: AtomicU32::new(0), epoch: std::time::Instant::now(),
            verify: std::env::var_os("STRATA_HOST_VERIFY").is_some(),
        });
        let threads = (0..n).filter_map(|i| {
            let cache = cache.clone();
            std::thread::Builder::new().name(format!("strata-read-{i}")).spawn(move || cache.run()).ok()
        }).collect::<Vec<_>>();
        if threads.is_empty() { return None; }
        LIVE.fetch_add(cache.capacity(), Relaxed);
        Some(HostCache { cache, threads })
    }
}

impl Cache {
    pub(crate) fn capacity(&self) -> usize { self.pools.iter().map(|p| p.count * p.slot).sum() }

    pub(crate) fn direct(&self) -> bool { self.sources.iter().all(|s| s.direct.is_some()) }

    /// Bytes read from the drive and copied from the page cache so far.
    pub(crate) fn traffic(&self) -> (u64, u64) { (self.read.load(Relaxed), self.copied.load(Relaxed)) }

    /// Mark a forward pass as running until the guard drops: no warming meanwhile.
    pub(crate) fn busy(&self) -> impl Drop + '_ {
        struct Busy<'c>(&'c Cache);
        impl Drop for Busy<'_> {
            fn drop(&mut self) {
                self.0.last.store(self.0.epoch.elapsed().as_millis() as u64, Relaxed);
                self.0.active.fetch_sub(1, Relaxed);
                self.0.wake.notify_one();
            }
        }
        self.active.fetch_add(1, Relaxed);
        Busy(self)
    }

    /// Make the copies of these matrices (mapped addresses) the next to evict: a VRAM copy now serves them, and a
    /// second copy here would take the room of an expert only RAM can hold. Kept until then, should VRAM drop them.
    pub(crate) fn demote(&self, keys: impl Iterator<Item = usize>) {
        let mut st = self.state.lock().unwrap();
        let st = &mut *st;
        for key in keys {
            if let Some(&(p, s)) = st.map.get(&key) { st.lru[p as usize].demote(s); }
        }
    }

    /// Read `mats` (address, length) in this order whenever no request runs, never dropping them.
    pub(crate) fn warm(&self, mats: impl Iterator<Item = (usize, usize)>) {
        self.warm.lock().unwrap().extend(mats);
        self.wake.notify_all();
    }

    fn pool_for(&self, len: usize) -> Option<u8> {
        let need = slot_for(len);
        self.pools.iter().position(|p| p.slot == need).map(|i| i as u8)
    }

    fn base(&self, p: u8, s: u32) -> usize {
        let pool = &self.pools[p as usize];
        pool.base.as_ptr() as usize + s as usize * pool.slot
    }

    fn bytes(&self, p: u8, s: u32, addr: usize, len: usize) -> &[u8] {
        // SAFETY: a pinned slot holds the bytes of `addr` until unpinned;
        // the slot lies inside the mapping and `slot_for(len)` covers it.
        unsafe { std::slice::from_raw_parts((self.base(p, s) + addr % PAGE) as *const u8, len) }
    }

    /// Copies of `mats` (mapped matrices), with the count to wait on for
    /// each one still being read. Missing ones are queued in the given
    /// order, ahead of warming; warming ones are promoted. A matrix whose
    /// `keep` is false (used by few tokens of a long prompt) is cached as
    /// the next to evict, so one prompt cannot flush the experts decode
    /// keeps using. A matrix the cache cannot hold comes back as given.
    pub(crate) fn fetch<'m>(&'m self, mats: &[&'m [u8]], keep: &[bool]) -> (Vec<Copy<'m>>, Pins<'m>) {
        let mut pins = Pins { cache: self, slots: Vec::with_capacity(mats.len()) };
        self.last.store(self.epoch.elapsed().as_millis() as u64, Relaxed);
        let out = self.request(mats, Some((&mut pins, keep)));
        (out, pins)
    }

    /// `fetch`, or without pins a warming read.
    fn request<'m>(&'m self, mats: &[&'m [u8]], mut pins: Option<(&mut Pins<'m>, &[bool])>) -> Vec<Copy<'m>> {
        let mut out: Vec<Copy> = mats.iter().map(|&m| (m, None)).collect();
        let mut jobs = Vec::new();
        let mut promote = Vec::new();
        let shared = self;
        let mut st = self.state.lock().unwrap();
        for (i, m) in mats.iter().enumerate() {
            let key = m.as_ptr() as usize;
            if let Some(&(p, s)) = st.map.get(&key) {
                // Warming does not make an entry recent.
                let Some((pins, keep)) = pins.as_mut() else { continue };
                let lru = &mut st.lru[p as usize];
                if keep[i] { lru.touch(s); }
                let pending = &shared.pending[p as usize][s as usize];
                lru.pins[s as usize] += 1;
                pins.slots.push((p, s));
                if pending.load(Acquire) != 0 { promote.push((p, s)); }
                out[i] = (self.bytes(p, s, key, m.len()), (pending.load(Acquire) != 0).then_some(pending));
                self.hits.fetch_add(1, Relaxed);
                continue;
            }
            if pins.is_some() { self.misses.fetch_add(1, Relaxed); }
            let Some(src) = shared.sources.iter().position(|f| key >= f.start && key + m.len() <= f.start + f.len) else { continue };
            let Some(p) = self.pool_for(m.len()) else { continue };
            // Warming fills free slots only, never evicting what requests used.
            if pins.is_none() && st.lru[p as usize].used as usize >= self.pools[p as usize].count { continue; }
            let busy = |s: u32| shared.pending[p as usize][s as usize].load(Acquire) != 0;
            let Some(s) = st.lru[p as usize].take(busy) else { continue };
            let lru = &mut st.lru[p as usize];
            let old = std::mem::replace(&mut lru.key[s as usize], key);
            if lru.linked(s) { lru.unlink(s); }
            if pins.as_ref().is_none_or(|(_, keep)| keep[i]) { lru.push_front(s); } else { lru.demote(s); }
            if old != 0 { st.map.remove(&old); }
            st.map.insert(key, (p, s));
            let off = key - shared.sources[src].start;
            let (a0, a1) = (off / PAGE * PAGE, (off + m.len()).next_multiple_of(PAGE));
            let base = self.base(p, s);
            let steps = (a1 - a0).div_ceil(STEP);
            let pending = &shared.pending[p as usize][s as usize];
            pending.store(steps as u32, Release);
            for k in 0..steps {
                let at = k * STEP;
                jobs.push(Chunk { pool: p, slot: s, src: src as u32, off: a0 + at, len: STEP.min(a1 - a0 - at), dst: base + at });
            }
            if let Some((pins, _)) = pins.as_mut() {
                st.lru[p as usize].pins[s as usize] += 1;
                pins.slots.push((p, s));
                out[i] = (self.bytes(p, s, key, m.len()), Some(pending));
            }
        }
        let n = jobs.len();
        {
            let mut q = shared.queue.lock().unwrap();
            if pins.is_some() {
                // Promote the warming reads now needed.
                if !promote.is_empty() {
                    let (now, later): (VecDeque<_>, VecDeque<_>) = std::mem::take(&mut q.warm).into_iter().partition(|c| promote.contains(&(c.pool, c.slot)));
                    q.urgent.extend(now);
                    q.warm = later;
                }
                q.urgent.extend(jobs);
            } else { q.warm.extend(jobs); }
        }
        drop(st);
        if n >= self.threads { shared.wake.notify_all(); } else { for _ in 0..n { shared.wake.notify_one(); } }
        out
    }
}

/// Whether every page of `data` is in the page cache, without requesting any.
#[cfg(target_os = "linux")]
fn cached(data: &[u8]) -> Option<bool> {
    unsafe extern "C" { fn mincore(addr: *mut std::ffi::c_void, len: usize, vec: *mut u8) -> i32; }
    let a = data.as_ptr() as usize;
    let (mut start, end) = (a / PAGE * PAGE, a + data.len());
    let mut flags = [0u8; 1024];
    while start < end {
        let bytes = (end - start).min(PAGE * flags.len());
        // SAFETY: mincore only reads page metadata; `start` is page aligned and
        // `flags` has a byte for each page it covers.
        if unsafe { mincore(start as *mut std::ffi::c_void, bytes, flags.as_mut_ptr()) } != 0 { return None; }
        if flags[..bytes.div_ceil(PAGE)].iter().any(|&v| v & 1 == 0) { return Some(false); }
        start += bytes;
    }
    Some(true)
}

#[cfg(not(target_os = "linux"))]
fn cached(_: &[u8]) -> Option<bool> { None }

/// Slot bytes for a matrix of `len` bytes at any offset within its page.
fn slot_for(len: usize) -> usize { (len + PAGE - 1).next_multiple_of(PAGE) }

/// Read `dst` from `off`, stopping early only at the end of the file (`left` bytes after `off`).
fn read_all(f: &File, dst: &mut [u8], off: u64, left: usize) -> bool {
    use std::os::unix::fs::FileExt;
    let want = dst.len().min(left);
    let mut done = 0;
    while done < want {
        match f.read_at(&mut dst[done..], off + done as u64) {
            Ok(0) => break,
            Ok(n) => done += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => return false,
        }
    }
    done >= want
}

#[cfg(target_os = "linux")]
fn open_direct(path: &std::path::Path) -> Option<File> {
    use std::os::unix::fs::OpenOptionsExt;
    #[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
    const O_DIRECT: i32 = 0o200000;
    #[cfg(not(any(target_arch = "aarch64", target_arch = "arm")))]
    const O_DIRECT: i32 = 0o40000;
    std::fs::OpenOptions::new().read(true).custom_flags(O_DIRECT).open(path).ok()
}

#[cfg(not(target_os = "linux"))]
fn open_direct(_: &std::path::Path) -> Option<File> { None }

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lru_reuses_the_oldest_slot_nobody_holds() {
        let mut l = Lru::new(3);
        for _ in 0..3 { let s = l.take(|_| false).unwrap(); l.push_front(s); }
        // Order (recent first): 2 1 0.
        l.touch(0);
        // 0 2 1: the oldest is 1, unless held or still filling.
        l.pins[1] = 1;
        assert_eq!(l.take(|_| false), Some(2));
        l.pins[1] = 0;
        assert_eq!(l.take(|s| s == 1), Some(2));
        assert_eq!(l.take(|_| false), Some(1));
        l.pins = vec![1; 3];
        assert_eq!(l.take(|_| false), None);
    }
}
