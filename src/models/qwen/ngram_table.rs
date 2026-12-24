//! Keeps the most used parts of a file-backed n-gram table (qwen4exp's per-layer embedding, `per_layer_token_embd`)
//! in the kernel's file cache, with the lowest priority of anything in memory.
//!
//! The table is 41 GB of hashed n-gram rows, 16 rows of 256 bytes a token, scattered over the whole file. On a
//! compressed btrfs volume each cold row costs a 128 KiB extent read and decompress: a cold table took 45% off
//! prefill and 13% off decode. The table is read in chunks of 128 KiB (one extent), ranked by a decayed count of the
//! rows read from each, saved between runs. Trained on one text and read by another, chunks making up 73% of the
//! table served 87-90% of the row reads (73% in file order).
//!
//! Chunks are read only while no row has been asked for 500 ms and no forward pass runs, as many as the RAM above
//! `RESERVE` holds, and reading stops as soon as it pushes other memory out to swap. The least used go first, so the
//! most used are the newest; rows are read through the map, and the kernel reclaims these pages before anything else.
use std::fs::File;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// Bytes a chunk: one compressed btrfs extent, and a whole number of 256-byte rows.
const CHUNK: usize = 128 << 10;
/// Quiet time before reading chunks.
const IDLE: Duration = Duration::from_millis(500);
/// Score kept per fold (once an idle period). The saved scores are the LUT.
const KEEP: f32 = 0.97;
/// RAM left to everything else. 6 GiB left the kernel reclaiming the table's missed pages during decode (60 against
/// 64.5 tok/s without this cache); 14 GiB decoded at 67.4-67.9.
const RESERVE: usize = 14 << 30;

#[cfg_attr(not(unix), allow(dead_code))]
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
    /// Per chunk, rows read since the last fold.
    hits: Box<[AtomicU32]>,
    lut: Mutex<Lut>,
    reserve: usize,
    /// Milliseconds since `epoch` at the last row read or `busy` end.
    last: AtomicU64,
    /// Forward passes running (`busy`).
    active: AtomicU32,
    epoch: Instant,
    closed: AtomicBool,
    wake: Condvar,
    idle: Mutex<()>,
    /// Nothing left to read at the last pass.
    settled: AtomicBool,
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

/// The cache and its reader thread, joined on drop (which saves the LUT).
pub struct NgramCache { inner: Arc<Inner>, thread: Option<std::thread::JoinHandle<()>> }

impl Drop for NgramCache {
    fn drop(&mut self) {
        self.inner.closed.store(true, Relaxed);
        self.inner.wake.notify_all();
        if let Some(t) = self.thread.take() { let _ = t.join(); }
        self.inner.lut.lock().unwrap().save();
    }
}

impl NgramCache {
    /// For the mapped table `data`, which starts at byte `at` of `path`. None with too little RAM left over to be of
    /// use (under 1 GiB), and on Windows, which does not say what its file cache holds: idle time would read it all again.
    pub fn new(data: &[u8], path: &std::path::Path, at: u64, lut: Option<PathBuf>) -> Option<Self> {
        if !cfg!(unix) { return None; }
        let room = (crate::cpu::memory::available_ram()? as usize).saturating_sub(RESERVE + crate::experts::host::live());
        if data.is_empty() || room < 1 << 30 { return None; }
        Self::with_reserve(data, path, at, lut, RESERVE)
    }

    fn with_reserve(data: &[u8], path: &std::path::Path, at: u64, lut: Option<PathBuf>, reserve: usize) -> Option<Self> {
        let origin = at / CHUNK as u64 * CHUNK as u64;
        let lead = (at - origin) as usize;
        let chunks = (lead + data.len()).div_ceil(CHUNK);
        let file = File::open(path).ok()?;
        let mut score = vec![0f32; chunks];
        let restored = lut.as_ref().and_then(|p| std::fs::read(p).ok()).filter(|b| b.len() == 4 * chunks);
        if let Some(b) = &restored {
            for (s, x) in score.iter_mut().zip(b.chunks_exact(4)) { *s = f32::from_le_bytes(x.try_into().unwrap()); }
        }
        let ranked = score.iter().filter(|&&s| s > 0.0).count();
        crate::say!("n-gram table: {} MiB, read into the file cache while idle, {}", data.len() >> 20,
            if restored.is_some() { format!("{ranked} of {chunks} chunks ranked") } else { "no ranking yet (file order first)".into() });
        let inner = Arc::new(Inner {
            base: data.as_ptr() as usize, len: data.len(), file, origin, start: data.as_ptr() as usize - lead, chunks,
            hits: (0..chunks).map(|_| AtomicU32::new(0)).collect(),
            lut: Mutex::new(Lut { score, file: lut, dirty: false, saved: Instant::now() }),
            reserve, last: AtomicU64::new(0), active: AtomicU32::new(0), epoch: Instant::now(), closed: AtomicBool::new(false),
            wake: Condvar::new(), idle: Mutex::new(()), settled: AtomicBool::new(false),
        });
        let worker = inner.clone();
        let thread = std::thread::Builder::new().name("strata-ngram".into()).spawn(move || worker.run()).ok()?;
        Some(NgramCache { inner, thread: Some(thread) })
    }

    /// Count a read of the row at `addr` (inside the mapped table), and mark the table in use: no chunk is read for a
    /// while.
    #[inline]
    pub fn note(&self, addr: usize) {
        let i = &*self.inner;
        i.last.store(i.now() + 1, Relaxed);
        if let Some(h) = addr.checked_sub(i.start).and_then(|o| i.hits.get(o / CHUNK)) { h.fetch_add(1, Relaxed); }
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

    /// Bytes of the table in the file cache.
    pub fn cached(&self) -> usize { (0..self.inner.chunks).filter(|&c| self.inner.cached(c)).count() * CHUNK }
}

impl Inner {
    fn now(&self) -> u64 { self.epoch.elapsed().as_millis() as u64 }

    fn quiet(&self) -> bool { self.active.load(Relaxed) == 0 && self.now() >= self.last.load(Relaxed) + IDLE.as_millis() as u64 }

    /// Bytes to read before the reserve is touched.
    fn headroom(&self) -> usize {
        crate::cpu::memory::available_ram().map_or(0, |a| a as usize).saturating_sub(self.reserve + crate::experts::host::live())
    }

    fn run(&self) {
        let mut pass = 0u64;
        loop {
            {
                let g = self.idle.lock().unwrap();
                let _ = self.wake.wait_timeout(g, Duration::from_millis(200)).unwrap();
            }
            if self.closed.load(Relaxed) { return; }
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

    /// Whether every page of chunk `c` (within the table) is in the file cache.
    #[cfg(unix)]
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
    #[cfg(not(unix))]
    fn cached(&self, _: usize) -> bool { false }

    /// Read the chunks the LUT ranks highest, as many as fit, the least used first. Only chunks not cached already are
    /// read, in parallel batches (a compressed extent is decompressed by the reading thread).
    fn fill(&self) {
        let budget = self.headroom() / CHUNK;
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
                        // A read, not a populate: pages mapped into this process are harder for the kernel to
                        // reclaim, and with them mapped the system swapped (176-301 MiB a run against 12-14).
                        let mut buf = vec![0u8; CHUNK];
                        for &c in part {
                            if self.cached(c as usize) { continue; }
                            let off = self.origin + (c as usize * CHUNK) as u64;
                            if crate::files::gguf::read_at(&self.file, &mut buf, off).is_ok() { ok.fetch_add(1, Relaxed); }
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Row reads rank the chunks, the ranking is saved and read again, and an idle cache reads the table.
    #[test]
    fn reads_rank_the_chunks_and_idle_time_caches_them() {
        let dir = std::env::temp_dir().join(format!("strata-ngram-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("table.bin");
        // A table at an unaligned offset over 4.5 chunks.
        let at = 1000usize;
        std::fs::write(&path, vec![7u8; at + CHUNK * 9 / 2]).unwrap();
        let map = unsafe { memmap2::Mmap::map(&File::open(&path).unwrap()).unwrap() };
        let lut = dir.join("lut.f32");
        let c = NgramCache::with_reserve(&map[at..], &path, at as u64, Some(lut.clone()), 0).unwrap();
        for _ in 0..100 { c.note(map.as_ptr() as usize + CHUNK + 4); }
        c.note(map.as_ptr() as usize + 3 * CHUNK + 512);
        std::thread::sleep(IDLE);
        let t = Instant::now();
        while !c.inner.settled.load(Acquire) { assert!(t.elapsed() < Duration::from_secs(10)); std::thread::sleep(Duration::from_millis(50)); }
        assert_eq!(c.cached(), 5 * CHUNK);
        drop(c);
        let saved: Vec<f32> = std::fs::read(&lut).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        assert_eq!(saved, [0.0, 100.0, 0.0, 1.0, 0.0]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
