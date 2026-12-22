//! A RAM tier for a file-backed n-gram table (qwen4exp's per-layer embedding, `per_layer_token_embd`), with the
//! lowest priority of anything in memory.
//!
//! The table is 41 GB of hashed n-gram rows, 16 rows of 256 bytes a token, scattered over the whole file. On a
//! compressed btrfs volume each cold row costs a 128 KiB extent read and decompress: a cold table took 45% off
//! prefill and 13% off decode. The tier works in chunks of 128 KiB (one extent). Which chunks is decided by a
//! frequency LUT: per chunk, a decayed count of the rows read from it, saved between runs. Trained on one text and
//! read by another, chunks making up 73% of the table served 87-90% of the row reads (73% in file order).
//!
//! Lowest priority: chunks are read only while no row has been asked for 500 ms and no forward pass runs, as many as
//! the RAM left over above a reserve (`STRATA_NGRAM_RESERVE_MIB`, 14 GiB) allows, and reading stops as soon as it
//! pushes other memory out to swap. By default the chunks go to the kernel's file cache, least used first so the most
//! used are the newest, and rows are read through the map: the kernel reclaims them before anything else. With
//! `STRATA_NGRAM_TIER=anon` they are copied into anonymous memory, given back least used first when memory comes
//! back from swap or the reserve runs low. On a 64 GB CachyOS desktop (zram, swappiness 150) that mode prefilled
//! 32k tokens from a cold table 63% faster but made the kernel compress other memory, and decode lost up to 9%; the
//! file cache mode prefilled 35% faster with no swapping and no decode loss.
use std::fs::File;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::{Duration, Instant};

/// Bytes a chunk: one compressed btrfs extent, and a whole number of 256-byte rows.
const CHUNK: usize = 128 << 10;
const NONE: u32 = u32::MAX;
/// Quiet time before reading chunks.
const IDLE: Duration = Duration::from_millis(500);
/// Score kept per fold (once an idle period). The saved scores are the LUT.
const KEEP: f32 = 0.97;
/// A chunk replaces a resident one only when this much more used.
const SWAP: f32 = 1.25;

struct State {
    /// Per slot, the chunk it holds (NONE when free).
    owner: Vec<u32>,
    /// Slots whose memory was never used or was given back.
    free: Vec<u32>,
}

struct Inner {
    /// Mapped address of the table's first byte, and the table's length.
    base: usize,
    len: usize,
    /// The table's file, and the file offset of chunk 0 (the table start rounded down to `CHUNK`).
    file: File,
    origin: u64,
    /// `base` - (table start - `origin`): the mapped address of chunk 0's first byte (may precede the table).
    start: usize,
    chunks: usize,
    slots: memmap2::MmapMut,
    /// Per chunk, its slot or NONE. Readers load it under `swap.read()`; a chunk leaves only under `swap.write()`.
    slot_of: Box<[AtomicU32]>,
    swap: RwLock<()>,
    state: Mutex<State>,
    /// Per chunk, rows read since the last fold.
    hits: Box<[AtomicU32]>,
    lut: Mutex<Lut>,
    reserve: u64,
    /// Milliseconds since `epoch` at the last row read or `busy` end.
    last: AtomicU64,
    /// Forward passes running (`busy`).
    active: AtomicU32,
    /// File cache mode (the default; `STRATA_NGRAM_TIER=anon` copies chunks into anonymous memory instead): chunks
    /// are read into the kernel's file cache in LUT order and rows are read through the map.
    page: bool,
    /// Bytes the tier may hold: lowered when the system swaps with the tier full, raised again slowly (`yield_swap`).
    cap: std::sync::atomic::AtomicUsize,
    epoch: Instant,
    closed: AtomicBool,
    wake: Condvar,
    idle: Mutex<()>,
    /// Nothing left to read or swap at the last pass.
    settled: AtomicBool,
    ram_rows: AtomicU64,
    map_rows: AtomicU64,
}

struct Lut { score: Vec<f32>, file: Option<PathBuf>, dirty: bool, saved: Instant }

impl Lut {
    fn save(&mut self) {
        let Some(path) = &self.file else { return };
        if !self.dirty { return; }
        let bytes = self.score.iter().flat_map(|s| s.to_le_bytes()).collect::<Vec<u8>>();
        let tmp = path.with_extension("tmp");
        let done = std::fs::create_dir_all(path.parent().unwrap()).and_then(|_| std::fs::write(&tmp, bytes)).and_then(|_| std::fs::rename(&tmp, path));
        if let Err(e) = done { crate::say!("cannot save the n-gram LUT {}: {e}", path.display()); self.file = None; }
        self.dirty = false;
        self.saved = Instant::now();
    }
}

/// The RAM tier and its reader thread, joined on drop (which saves the LUT).
pub struct NgramCache { inner: Arc<Inner>, thread: Option<std::thread::JoinHandle<()>> }

impl Drop for Inner {
    fn drop(&mut self) { crate::weights::forget_anon(&self.slots); }
}

impl Drop for NgramCache {
    fn drop(&mut self) {
        self.inner.closed.store(true, Relaxed);
        self.inner.wake.notify_all();
        if let Some(t) = self.thread.take() { let _ = t.join(); }
        self.inner.lut.lock().unwrap().save();
    }
}

/// Rows read under one hold of the tier: chunks cannot leave meanwhile.
pub struct Rows<'c> { inner: &'c Inner, _hold: std::sync::RwLockReadGuard<'c, ()> }

impl Rows<'_> {
    /// The `n` bytes at `addr` (inside the mapped table) from RAM, when their chunk is there. Counts the read.
    #[inline]
    pub fn get(&self, addr: usize, n: usize) -> Option<&[u8]> {
        let i = self.inner;
        let off = addr.checked_sub(i.start)?;
        let c = off / CHUNK;
        if c >= i.chunks { return None; }
        i.hits[c].fetch_add(1, Relaxed);
        let s = i.slot_of[c].load(Acquire);
        // A row across a chunk boundary is read through the map.
        if s == NONE || (off + n - 1) / CHUNK != c {
            i.map_rows.fetch_add(1, Relaxed);
            return None;
        }
        i.ram_rows.fetch_add(1, Relaxed);
        // SAFETY: slot `s` holds chunk `c` (published with Release after its bytes were written) and cannot be
        // reused while this hold of `swap` lasts.
        Some(unsafe { std::slice::from_raw_parts(i.slots.as_ptr().add(s as usize * CHUNK + off % CHUNK), n) })
    }

    /// Whether the chunk of `addr` is in RAM (no count).
    pub fn has(&self, addr: usize) -> bool {
        let i = self.inner;
        addr.checked_sub(i.start).map(|o| o / CHUNK).is_some_and(|c| c < i.chunks && i.slot_of[c].load(Relaxed) != NONE)
    }
}

impl NgramCache {
    /// The tier for the mapped table `data`, which starts at byte `at` of `path`. None under STRATA_NGRAM_CACHE=0,
    /// or with too little RAM left over for a useful tier (under 1 GiB).
    pub fn new(data: &[u8], path: &std::path::Path, at: u64, lut: Option<PathBuf>) -> Option<Self> {
        if std::env::var("STRATA_NGRAM_CACHE").as_deref() == Ok("0") || data.is_empty() { return None; }
        let mib = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<u64>().ok()).map(|v| v << 20);
        // 6 GiB left the kernel reclaiming the table's missed pages during decode (60 against 64.5 tok/s with no tier);
        // 14 GiB decoded at 67.4-67.9 with 81% of row reads from RAM on a 64 GB desktop.
        let reserve = mib("STRATA_NGRAM_RESERVE_MIB").unwrap_or(14 << 30);
        let origin = at / CHUNK as u64 * CHUNK as u64;
        let lead = (at - origin) as usize;
        let chunks = (lead + data.len()).div_ceil(CHUNK);
        // Address space for the whole table: only the slots used take memory.
        let room = (crate::memory::available_ram()? as usize).saturating_sub(reserve as usize + crate::host_cache::live());
        if room < 1 << 30 && mib("STRATA_NGRAM_RESERVE_MIB").is_none() { return None; }
        // The file cache by default: with zram and a high swappiness (CachyOS), anonymous chunks made the kernel
        // compress other memory, the model's own copy included, and decode lost up to 9%.
        let page = std::env::var("STRATA_NGRAM_TIER").as_deref() != Ok("anon");
        let count = if page { 1 } else { chunks.min(mib("STRATA_NGRAM_CACHE_MIB").map_or(chunks, |b| (b as usize / CHUNK).max(1))) };
        let slots = memmap2::MmapOptions::new().len(count * CHUNK).map_anon().ok()?;
        let file = File::open(path).ok()?;
        let mut score = vec![0f32; chunks];
        let restored = lut.as_ref().and_then(|p| std::fs::read(p).ok()).filter(|b| b.len() == 4 * chunks);
        if let Some(b) = &restored {
            for (s, x) in score.iter_mut().zip(b.chunks_exact(4)) { *s = f32::from_le_bytes(x.try_into().unwrap()); }
        }
        let ranked = score.iter().filter(|&&s| s > 0.0).count();
        crate::say!("n-gram table RAM tier: up to {} MiB of {} MiB while idle, {}", (count * CHUNK).min(room) >> 20, data.len() >> 20,
            if restored.is_some() { format!("LUT ranks {ranked} of {chunks} chunks") } else { "no LUT yet (file order first)".into() });
        let inner = Arc::new(Inner {
            base: data.as_ptr() as usize, len: data.len(), file, origin, start: data.as_ptr() as usize - lead, chunks, slots,
            slot_of: (0..chunks).map(|_| AtomicU32::new(NONE)).collect(), swap: RwLock::new(()),
            state: Mutex::new(State { owner: vec![NONE; count], free: (0..count as u32).rev().collect() }),
            hits: (0..chunks).map(|_| AtomicU32::new(0)).collect(),
            lut: Mutex::new(Lut { score, file: lut, dirty: false, saved: Instant::now() }),
            reserve, last: AtomicU64::new(0), active: AtomicU32::new(0), page, cap: std::sync::atomic::AtomicUsize::new(usize::MAX), epoch: Instant::now(), closed: AtomicBool::new(false), wake: Condvar::new(),
            idle: Mutex::new(()), settled: AtomicBool::new(false), ram_rows: AtomicU64::new(0), map_rows: AtomicU64::new(0),
        });
        crate::weights::anon(&inner.slots, None);
        let worker = inner.clone();
        let thread = std::thread::Builder::new().name("strata-ngram".into()).spawn(move || worker.run()).ok()?;
        Some(NgramCache { inner, thread: Some(thread) })
    }

    /// Hold the tier for a batch of row reads, and mark the table in use (no chunk reads for a while).
    #[inline]
    pub fn rows(&self) -> Rows<'_> {
        let i = &*self.inner;
        i.last.store(i.epoch.elapsed().as_millis() as u64 + 1, Relaxed);
        Rows { inner: i, _hold: i.swap.read().unwrap_or_else(|e| e.into_inner()) }
    }

    /// Mark a forward pass as running until the guard drops: a prompt's GPU work can go longer than the idle time
    /// between its row reads, and no chunk is read meanwhile.
    pub fn busy(&self) -> impl Drop + '_ {
        struct Busy<'c>(&'c Inner);
        impl Drop for Busy<'_> {
            fn drop(&mut self) {
                self.0.last.store(self.0.now() + 1, Relaxed);
                self.0.active.fetch_sub(1, Relaxed);
            }
        }
        self.inner.active.fetch_add(1, Relaxed);
        Busy(&self.inner)
    }

    /// Bytes held in RAM (in file cache mode: the table's cached pages), and rows read from RAM and through the
    /// map so far.
    pub fn stats(&self) -> (usize, u64, u64) {
        let i = &*self.inner;
        let used = if i.page { (0..i.chunks).filter(|&c| i.cached(c)).count() * CHUNK }
            else { i.state.lock().unwrap().owner.iter().filter(|&&c| c != NONE).count() * CHUNK };
        (used, i.ram_rows.load(Relaxed), i.map_rows.load(Relaxed))
    }

    /// Wait until the tier has read what RAM allows (or `limit` passed): benchmarks of a server that idled.
    pub fn settle(&self, limit: Duration) {
        let t = Instant::now();
        while !self.inner.settled.load(Acquire) && t.elapsed() < limit { std::thread::sleep(Duration::from_millis(100)); }
    }
}

impl Inner {
    fn now(&self) -> u64 { self.epoch.elapsed().as_millis() as u64 }

    fn quiet(&self) -> bool { self.active.load(Relaxed) == 0 && self.now() >= self.last.load(Relaxed) + IDLE.as_millis() as u64 }

    /// Bytes other memory can still take before it presses on the reserve.
    fn headroom(&self) -> i64 {
        crate::memory::available_ram().map_or(0, |a| a as i64) - self.reserve as i64 - crate::host_cache::live() as i64
    }

    fn held(&self) -> usize { self.state.lock().unwrap().owner.iter().filter(|&&c| c != NONE).count() * CHUNK }

    /// Pages read back in from swap mean memory pushed out is needed again: with zram and a high swappiness the
    /// kernel compresses the model's own copy before it drops file pages, and decode then waits on it. Give back
    /// 512 MiB and hold less from now on; a minute without swap-ins lets the tier grow by 1 GiB again.
    fn yield_swap(&self, swapped_in: u64, calm: &mut Instant) {
        // Pages a 200 ms tick: over ~25 MB/s.
        if swapped_in > 1280 && self.held() > 0 {
            let keep = self.held().saturating_sub(512 << 20);
            self.cap.store(keep, Relaxed);
            self.shrink(512 << 20);
            *calm = Instant::now();
            crate::detail!("n-gram RAM tier: memory comes back from swap, holding at most {} MiB", keep >> 20);
        } else if calm.elapsed() >= Duration::from_secs(60) && self.cap.load(Relaxed) != usize::MAX {
            self.cap.store(self.cap.load(Relaxed).saturating_add(1 << 30), Relaxed);
            *calm = Instant::now();
        }
    }

    fn run(&self) {
        let mut pass = 0u64;
        let (mut swaps, mut calm) = (swap_pages(), Instant::now());
        loop {
            {
                let g = self.idle.lock().unwrap();
                let _ = self.wake.wait_timeout(g, Duration::from_millis(200)).unwrap();
            }
            if self.closed.load(Relaxed) { return; }
            let now = swap_pages();
            self.yield_swap(now[0].saturating_sub(swaps[0]), &mut calm);
            swaps = now;
            // Give memory back first, idle or not.
            let room = self.headroom();
            if room < -(self.reserve as i64) / 2 { self.shrink((-room) as usize); }
            if !self.quiet() { continue; }
            pass += 1;
            // Rank again only after new reads (or a pass that stopped early).
            if self.fold(pass) || !self.settled.load(Acquire) { self.fill(); }
        }
    }

    /// Add the reads since the last pass to the scores, decaying them once per busy period; save the LUT now and
    /// then. Whether anything was read.
    fn fold(&self, pass: u64) -> bool {
        let hits: Vec<u32> = self.hits.iter().map(|h| h.swap(0, Relaxed)).collect();
        let any = hits.iter().any(|&h| h > 0);
        let mut lut = self.lut.lock().unwrap();
        if any {
            for (s, h) in lut.score.iter_mut().zip(hits) { *s = *s * KEEP + h as f32; }
            lut.dirty = true;
        }
        if lut.dirty && (pass == 1 || lut.saved.elapsed() >= Duration::from_secs(60)) { lut.save(); }
        any
    }

    /// Read the highest ranked chunks missing from RAM while idle and memory allows, replacing less used ones once
    /// the slots run out. Reads go in parallel batches (a compressed extent is decompressed by the reading thread).
    /// Whether every page of chunk `c` (within the table) is in the file cache.
    fn cached(&self, c: usize) -> bool {
        unsafe extern "C" { fn mincore(addr: *mut std::ffi::c_void, len: usize, vec: *mut u8) -> i32; }
        let a = (self.start + c * CHUNK).max(self.base);
        let e = (self.start + (c + 1) * CHUNK).min(self.base + self.len);
        let a0 = a & !4095;
        let mut flags = [0u8; CHUNK / 4096 + 1];
        let n = (e - a0).div_ceil(4096);
        // SAFETY: mincore only reads page metadata of the mapped table.
        unsafe { mincore(a0 as *mut _, e - a0, flags.as_mut_ptr()) == 0 && flags[..n].iter().all(|&f| f & 1 == 1) }
    }

    /// File cache mode: read the chunks the LUT ranks highest, as many as RAM above the reserve holds, least used
    /// first so that the most used are the newest in the kernel's LRU. Only chunks not cached already are read.
    fn fill_page(&self) {
        let budget = (self.headroom().max(0) as usize + self.reserve as usize).saturating_sub(self.reserve as usize) / CHUNK;
        let order: Vec<u32> = {
            let lut = self.lut.lock().unwrap();
            let mut order: Vec<u32> = (0..self.chunks as u32).collect();
            order.sort_by(|a, b| lut.score[*b as usize].total_cmp(&lut.score[*a as usize]).then(a.cmp(b)));
            order.truncate(budget.min(self.chunks));
            order.reverse();
            order
        };
        let (t, mut read) = (Instant::now(), 0usize);
        for batch in order.chunks(1024) {
            if self.closed.load(Relaxed) || !self.quiet() { return; }
            let (b0, s0) = (Instant::now(), swap_pages());
            let ok = std::sync::atomic::AtomicUsize::new(0);
            std::thread::scope(|sc| {
                for part in batch.chunks(batch.len().div_ceil(8).max(1)) {
                    let ok = &ok;
                    sc.spawn(move || {
                        use std::os::unix::fs::FileExt;
                        // A read, not a populate: pages mapped into this process are harder for the kernel to
                        // reclaim, and with them mapped the system swapped (176-301 MiB a run against 12-14).
                        let mut buf = vec![0u8; CHUNK];
                        for &c in part {
                            if self.cached(c as usize) { continue; }
                            let off = self.origin + (c as usize * CHUNK) as u64;
                            if self.file.read_at(&mut buf, off).is_ok() { ok.fetch_add(1, Relaxed); }
                        }
                    });
                }
            });
            read += ok.into_inner() * CHUNK;
            if swap_pages()[1].saturating_sub(s0[1]) as f64 > 6400.0 * b0.elapsed().as_secs_f64().max(0.2) { break; }
        }
        if read > 0 { crate::detail!("n-gram file cache: read {} MiB in {:.1} s", read >> 20, t.elapsed().as_secs_f64()); }
        self.settled.store(true, Release);
    }

    fn fill(&self) {
        if self.page { return self.fill_page(); }
        let (order, mut victims) = {
            let lut = self.lut.lock().unwrap();
            let by = |a: &u32, b: &u32| lut.score[*b as usize].total_cmp(&lut.score[*a as usize]).then(a.cmp(b));
            let mut order: Vec<u32> = (0..self.chunks as u32).collect();
            order.sort_by(by);
            // Resident chunks, most used first: `pop` takes the least used.
            let mut v: Vec<u32> = self.state.lock().unwrap().owner.iter().copied().filter(|&c| c != NONE).collect();
            v.sort_by(by);
            (order, v)
        };
        let score = |c: u32| self.lut.lock().unwrap().score[c as usize];
        let (t, mut read) = (Instant::now(), 0usize);
        let mut room = self.headroom().min(self.cap.load(Relaxed).saturating_sub(self.held()).min(i64::MAX as usize) as i64);
        let mut next = order.into_iter().filter(|&c| self.slot_of[c as usize].load(Relaxed) == NONE);
        let mut done = false;
        while !done {
            if self.closed.load(Relaxed) || !self.quiet() { return; }
            // A batch of (chunk, slot): free slots while memory allows, then swaps for clearly more used chunks.
            let mut batch = Vec::with_capacity(256);
            while batch.len() < 256 {
                let Some(c) = next.next() else { done = true; break };
                let free = if room > CHUNK as i64 { self.state.lock().unwrap().free.pop() } else { None };
                let slot = match free {
                    Some(s) => { room -= CHUNK as i64; s }
                    None => {
                        let Some(v) = victims.pop() else { done = true; break };
                        if score(c) <= SWAP * score(v) + 1.0 { done = true; break; }
                        match self.evict(v) { Some(s) => s, None => continue }
                    }
                };
                batch.push((c, slot));
            }
            let (b0, s0) = (Instant::now(), swap_pages());
            let ok = std::sync::atomic::AtomicUsize::new(0);
            std::thread::scope(|sc| {
                for part in batch.chunks(batch.len().div_ceil(8).max(1)) {
                    let ok = &ok;
                    sc.spawn(move || {
                        let mut buf = vec![0u8; CHUNK];
                        for &(c, slot) in part {
                            if self.load(c, slot, &mut buf) { ok.fetch_add(1, Relaxed); } else { self.state.lock().unwrap().free.push(slot); }
                        }
                    });
                }
            });
            read += ok.into_inner() * CHUNK;
            room = room.min(self.headroom());
            // The reads push other memory out to swap (over ~25 MB/s): stop, the rest of RAM is someone's.
            if swap_pages()[1].saturating_sub(s0[1]) as f64 > 6400.0 * b0.elapsed().as_secs_f64().max(0.2) { done = true; }
        }
        if read > 0 {
            crate::detail!("n-gram RAM tier: read {} MiB in {:.1} s", read >> 20, t.elapsed().as_secs_f64());
        }
        self.settled.store(true, Release);
    }

    /// Read chunk `c` into the free slot `slot` and publish it. The file's cached pages of it are dropped: the
    /// copy here replaces them.
    fn load(&self, c: u32, slot: u32, buf: &mut [u8]) -> bool {
        use std::os::unix::fs::FileExt;
        let off = self.origin + (c as usize * CHUNK) as u64;
        // Bytes of the table in this chunk: the first chunk may start before it, the last ends with it.
        let end = (self.base + self.len - self.start).min((c as usize + 1) * CHUNK) - c as usize * CHUNK;
        let mut n = 0;
        while n < end {
            match self.file.read_at(&mut buf[n..end], off + n as u64) {
                Ok(0) => return false,
                Ok(k) => n += k,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(_) => return false,
            }
        }
        // SAFETY: a free slot is published to no reader; it lies inside `slots`.
        let dst = unsafe { std::slice::from_raw_parts_mut(self.slots.as_ptr().add(slot as usize * CHUNK) as *mut u8, CHUNK) };
        dst[..end].copy_from_slice(&buf[..end]);
        self.state.lock().unwrap().owner[slot as usize] = c;
        self.slot_of[c as usize].store(slot, Release);
        drop_file_pages(&self.file, off, end);
        true
    }

    /// Take chunk `c` out of RAM; its slot, still holding memory, for reuse.
    fn evict(&self, c: u32) -> Option<u32> {
        let _w = self.swap.write().unwrap_or_else(|e| e.into_inner());
        let s = self.slot_of[c as usize].swap(NONE, Release);
        if s == NONE { return None; }
        self.state.lock().unwrap().owner[s as usize] = NONE;
        Some(s)
    }

    /// Give back at least `bytes`, least used chunks first.
    fn shrink(&self, bytes: usize) {
        let mut resident: Vec<u32> = self.state.lock().unwrap().owner.iter().copied().filter(|&c| c != NONE).collect();
        {
            let lut = self.lut.lock().unwrap();
            resident.sort_by(|&a, &b| lut.score[a as usize].total_cmp(&lut.score[b as usize]).then(b.cmp(&a)));
        }
        let mut freed = 0;
        for c in resident {
            if freed >= bytes { break; }
            let Some(s) = self.evict(c) else { continue };
            let at = self.slots.as_ptr() as usize + s as usize * CHUNK;
            #[cfg(unix)]
            unsafe {
                unsafe extern "C" { fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32; }
                madvise(at as *mut _, CHUNK, 4); // MADV_DONTNEED: the memory goes back now
            }
            self.state.lock().unwrap().free.push(s);
            freed += CHUNK;
        }
        if freed > 0 { crate::detail!("n-gram RAM tier: gave back {} MiB to other memory", freed >> 20); }
    }
}

/// Pages swapped in and out so far (`/proc/vmstat`), 0 when unknown.
fn swap_pages() -> [u64; 2] {
    let mut v = [0; 2];
    if let Ok(t) = std::fs::read_to_string("/proc/vmstat") {
        for l in t.lines() {
            let (i, rest) = match l.split_once(' ') { Some(("pswpin", r)) => (0, r), Some(("pswpout", r)) => (1, r), _ => continue };
            v[i] = rest.trim().parse().unwrap_or(0);
        }
    }
    v
}

#[cfg(target_os = "linux")]
fn drop_file_pages(f: &File, off: u64, len: usize) {
    use std::os::fd::AsRawFd;
    unsafe extern "C" { fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32; }
    // POSIX_FADV_DONTNEED
    unsafe { posix_fadvise(f.as_raw_fd(), off as i64, len as i64, 4) };
}

#[cfg(not(target_os = "linux"))]
fn drop_file_pages(_: &File, _: u64, _: usize) {}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rows come back with the file's bytes from RAM once idle, the LUT orders what is read and is saved, and
    /// rows of chunks left out are left to the map.
    #[test]
    fn idle_fill_serves_the_file_bytes_by_rank() {
        let dir = std::env::temp_dir().join(format!("strata-ngram-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("table.bin");
        // A table at an unaligned offset over 4.5 chunks.
        let at = 1000usize;
        let bytes: Vec<u8> = (0..at + CHUNK * 9 / 2).map(|i| (i * 7 % 251) as u8).collect();
        std::fs::write(&path, &bytes).unwrap();
        let map = unsafe { memmap2::Mmap::map(&File::open(&path).unwrap()).unwrap() };
        let data = &map[at..];
        let lut = dir.join("lut.f32");
        // Rank chunk 3 first, then 1; two slots.
        std::fs::write(&lut, [0f32, 5.0, 0.0, 9.0, 0.0].iter().flat_map(|s| s.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        unsafe { std::env::set_var("STRATA_NGRAM_RESERVE_MIB", "0") };
        unsafe { std::env::set_var("STRATA_NGRAM_TIER", "anon") };
        unsafe { std::env::set_var("STRATA_NGRAM_CACHE_MIB", "0") };
        let c = NgramCache::new(data, &path, at as u64, Some(lut.clone())).unwrap();
        unsafe { std::env::remove_var("STRATA_NGRAM_RESERVE_MIB") };
        unsafe { std::env::remove_var("STRATA_NGRAM_CACHE_MIB") };
        unsafe { std::env::remove_var("STRATA_NGRAM_TIER") };
        // One slot (STRATA_NGRAM_CACHE_MIB=0 rounds up to a chunk): chunk 3 only.
        c.settle(Duration::from_secs(10));
        let row = |file_off: usize| { let r = c.rows(); r.get(map.as_ptr() as usize + file_off, 256).map(|b| b.to_vec()) };
        assert_eq!(row(3 * CHUNK + 512).as_deref(), Some(&bytes[3 * CHUNK + 512..3 * CHUNK + 768]));
        assert_eq!(row(CHUNK + 512), None);
        assert_eq!(row(4 * CHUNK + 100).as_deref().map(|b| b.len()), None);
        // A row across a chunk boundary goes to the map.
        assert_eq!(row(4 * CHUNK - 100), None);
        // Many reads of chunk 1 make it replace chunk 3 at the next idle pass.
        { let r = c.rows(); for _ in 0..100 { r.get(map.as_ptr() as usize + CHUNK + 4, 256); } }
        std::thread::sleep(IDLE + Duration::from_millis(500));
        c.settle(Duration::from_secs(10));
        assert_eq!(row(CHUNK + 512).as_deref(), Some(&bytes[CHUNK + 512..CHUNK + 768]));
        assert_eq!(row(3 * CHUNK + 512), None);
        drop(c);
        let saved = std::fs::read(&lut).unwrap();
        assert!(f32::from_le_bytes(saved[4..8].try_into().unwrap()) > 100.0);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
