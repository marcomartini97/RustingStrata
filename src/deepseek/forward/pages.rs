//! Hints for read-only file-backed expert slices. They never alter model
//! bytes. An unavailable hint simply leaves the normal fault path in place.

#[cfg(target_os = "linux")]
mod linux {
    use std::{ffi::c_void, sync::LazyLock};

    unsafe extern "C" {
        fn getpagesize() -> i32;
        fn mincore(addr: *mut c_void, len: usize, vec: *mut u8) -> i32;
        fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
    }

    static PAGE: LazyLock<usize> = LazyLock::new(|| unsafe { getpagesize() as usize });

    // A matrix can be partly resident, especially after reclaim. Sampling
    // only its first page leaves long gaps that fault in the dot products.
    pub(super) fn prefetch(data: &[u8]) -> Option<bool> { scan(data.as_ptr() as usize, data.len()) }

    /// Whether every page of `data` is cached, without requesting any.
    pub(super) fn cached(data: &[u8]) -> Option<bool> {
        let page = *PAGE;
        let a = data.as_ptr() as usize;
        let (mut start, end) = (a / page * page, a + data.len());
        let mut flags = [0u8; 1024];
        while start < end {
            let bytes = (end - start).min(page * flags.len());
            // SAFETY: as in `scan`.
            if unsafe { mincore(start as *mut c_void, bytes, flags.as_mut_ptr()) } != 0 { return None; }
            if flags[..bytes.div_ceil(page)].iter().any(|&v| v & 1 == 0) { return Some(false); }
            start += bytes;
        }
        Some(true)
    }

    fn scan(a: usize, len: usize) -> Option<bool> {
        use rayon::prelude::*;
        let page = *PAGE;
        let mut start = a / page * page;
        let end = a + len;
        let mut flags = [0u8; 1024];
        let mut all = true;
        while start < end {
            let bytes = (end - start).min(page * flags.len());
            // SAFETY: mincore only inspects page metadata. The start is
            // page aligned and flags has one byte per covered page.
            if unsafe { mincore(start as *mut c_void, bytes, flags.as_mut_ptr()) } != 0 {
                request(a, len);
                return None;
            }
            let flags = &flags[..bytes.div_ceil(page)];
            if flags.iter().any(|&v| v & 1 == 0) {
                all = false;
                super::MISSING.fetch_add(flags.iter().filter(|&&v| v & 1 == 0).count() as u64 * page as u64, std::sync::atomic::Ordering::Relaxed);
                // A typical decode layer has only a few misses. Spread
                // the missing ranges across workers, and avoid submitting
                // the already resident prefix and suffix of each range.
                let pages = ((512 << 10) / page).max(1);
                let queue = |(i, part): (usize, &[u8])| {
                    if let Some(first) = part.iter().position(|v| v & 1 == 0) {
                        let base = start + i * pages * page;
                        let last = part.iter().rposition(|v| v & 1 == 0).unwrap();
                        let lo = (base + first * page).max(a);
                        let hi = (base + (last + 1) * page).min(end);
                        request(lo, hi - lo);
                    }
                };
                flags.par_chunks(pages).enumerate().for_each(queue);
            }
            start += bytes;
        }
        Some(all)
    }

    fn advise_inner(data: &[u8], advice: i32) {
        let a = data.as_ptr() as usize;
        let start = a.next_multiple_of(*PAGE);
        let end = (a + data.len()) / *PAGE * *PAGE;
        if end > start {
            // SAFETY: COLD and RANDOM are hints. Neither discards data.
            // Only include pages entirely contained in this tensor.
            unsafe { madvise(start as *mut c_void, end - start, advice) };
        }
    }

    pub(super) fn cool(data: &[u8]) { advise_inner(data, 20); } // MADV_COLD
    pub(super) fn random_access(data: &[u8]) { advise_inner(data, 1); } // MADV_RANDOM

    fn request(a: usize, len: usize) {
        const WILLNEED: i32 = 3;
        let start = a / *PAGE * *PAGE;
        // SAFETY: WILLNEED gives a read-ahead hint without mutating bytes.
        unsafe { madvise(start as *mut c_void, a + len - start, WILLNEED) };
    }
}

/// Bytes of expert pages found missing when their reads were requested (STRATA_DS_PROF).
pub(super) static MISSING: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Return whether the entire matrix was already cached, when known.
pub(super) fn prefetch(data: &[u8]) -> Option<bool> {
    #[cfg(target_os = "linux")]
    {
        linux::prefetch(data)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = data;
        None
    }
}

/// Whether all of `data` is in the page cache, when known. Requests nothing.
pub(super) fn cached(data: &[u8]) -> Option<bool> {
    #[cfg(target_os = "linux")]
    {
        linux::cached(data)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = data;
        None
    }
}

pub(super) fn cool(data: &[u8]) {
    #[cfg(target_os = "linux")]
    linux::cool(data);
    #[cfg(not(target_os = "linux"))]
    let _ = data;
}

pub(super) fn random_access(data: &[u8]) {
    #[cfg(target_os = "linux")]
    linux::random_access(data);
    #[cfg(not(target_os = "linux"))]
    let _ = data;
}
