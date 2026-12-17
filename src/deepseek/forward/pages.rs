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
    pub(super) fn ready(data: &[u8]) -> Option<bool> {
        let page = *PAGE;
        let a = data.as_ptr() as usize;
        let mut start = a / page * page;
        let end = a + data.len();
        let mut flags = [0u8; 1024];
        while start < end {
            let bytes = (end - start).min(page * flags.len());
            // SAFETY: mincore only inspects page metadata. The start is
            // page aligned and flags has one byte per covered page.
            if unsafe { mincore(start as *mut c_void, bytes, flags.as_mut_ptr()) } != 0 { return None; }
            if flags[..bytes.div_ceil(page)].iter().any(|&v| v & 1 == 0) { return Some(false); }
            start += bytes;
        }
        Some(true)
    }

    pub(super) fn cool(data: &[u8]) {
        const COLD: i32 = 20;
        let a = data.as_ptr() as usize;
        let start = a.next_multiple_of(*PAGE);
        let end = (a + data.len()) / *PAGE * *PAGE;
        if end > start {
            // SAFETY: COLD only lowers reclaim priority. Never discard
            // anonymous pages or include pages shared with a neighbor.
            unsafe { madvise(start as *mut c_void, end - start, COLD) };
        }
    }

    pub(super) fn request(data: &[u8]) {
        const WILLNEED: i32 = 3;
        let a = data.as_ptr() as usize;
        let start = a / *PAGE * *PAGE;
        // SAFETY: WILLNEED gives a read-ahead hint without mutating bytes.
        unsafe { madvise(start as *mut c_void, a + data.len() - start, WILLNEED) };
    }
}

/// Return whether the entire matrix was already cached, when known.
pub(super) fn prefetch(data: &[u8]) -> Option<bool> {
    #[cfg(target_os = "linux")]
    {
        let ready = linux::ready(data);
        if ready != Some(true) { linux::request(data); }
        ready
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
