//! An input vector as int8 with a scale per 32 values, which every integer kernel multiplies with.
use crate::dev::*;
use cuda_device::{kernel, thread, warp};

/// Quantizes `x[0, n)` into `q` (n bytes) and `d` (n / 32 scales) with the whole block, 8 values a thread; `n` is a
/// multiple of 32. The caller synchronizes.
#[inline(always)]
pub unsafe fn quantize<const PARTIAL: bool>(x: *const f32, n: usize, q: *mut u8, d: *mut f32) {
    let step = 8 * thread::blockDim_x() as usize;
    let mut i = 8 * thread::threadIdx_x() as usize;
    let mut i0 = 0;
    while i0 < n {
        // The lanes of a warp past n sit out in whole groups of 4.
        let m = if PARTIAL { warp::ballot(i < n) } else { u32::MAX };
        if i < n {
            unsafe {
                let p = x.add(i) as *const u8;
                let (a, c) = (ld128(p).map(f32::from_bits), ld128(p.add(16)).map(f32::from_bits));
                let v = [a[0], a[1], a[2], a[3], c[0], c[1], c[2], c[3]];
                let mut mx = v[0].abs().max(v[1].abs()).max(v[2].abs().max(v[3].abs())).max(v[4].abs().max(v[5].abs()).max(v[6].abs().max(v[7].abs())));
                mx = mx.max(warp::shuffle_xor_f32_sync(m, mx, 1));
                mx = mx.max(warp::shuffle_xor_f32_sync(m, mx, 2));
                let id = if mx > 0.0 { 127.0 / mx } else { 0.0 };
                let b = |v: f32| rint(v * id) as u32 & 255;
                let lo = b(v[0]) | (b(v[1]) << 8) | (b(v[2]) << 16) | (b(v[3]) << 24);
                let hi = b(v[4]) | (b(v[5]) << 8) | (b(v[6]) << 16) | (b(v[7]) << 24);
                *(q.add(i) as *mut u64) = lo as u64 | ((hi as u64) << 32);
                if thread::threadIdx_x() & 3 == 0 { *d.add(i >> 5) = mx / 127.0; }
            }
        }
        i += step;
        i0 += step;
    }
}

/// Row t (block t) of the inputs into `out`: all int8 rows, then all scales.
#[kernel(unchecked_indexing)]
pub unsafe fn quant_xq(x: *const f32, xs: i32, n: i32, out: *mut u8) {
    let (t, n) = (thread::blockIdx_x() as usize, n as usize);
    unsafe {
        let d = out.add(thread::gridDim_x() as usize * n) as *mut f32;
        quantize::<true>(x.add(t * xs as usize), n, out.add(t * n), d.add(t * (n / 32)));
    }
}
