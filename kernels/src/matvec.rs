//! y = W x for quantized W: one warp a row, x as int8.
use crate::{dev::*, format::*, quantize::quantize};
use cuda_device::{DynamicSharedArray, kernel, ptx_asm, shared::cvta_generic_to_shared_u32, thread};

/// Where a kernel finds the quantized x: global memory, or the block's shared memory.
trait Input {
    unsafe fn bytes(self, at: usize) -> (u32, u32);
    unsafe fn scale(self, at: usize) -> f32;
}
#[derive(Clone, Copy)]
struct Global { q: *const u8, d: *const u8 }
#[derive(Clone, Copy)]
struct Shared { q: u32, d: u32 }
impl Shared {
    /// The block's dynamic shared memory: n bytes, then the scales. It starts after the static part.
    #[inline(always)]
    fn new(n: usize) -> Shared {
        let q = unsafe { cvta_generic_to_shared_u32(DynamicSharedArray::<u8, 16>::get()) };
        Shared { q, d: q + n as u32 }
    }
}

impl Input for Global {
    #[inline(always)]
    unsafe fn bytes(self, at: usize) -> (u32, u32) { unsafe { ld64(self.q.add(at)) } }
    #[inline(always)]
    unsafe fn scale(self, at: usize) -> f32 { f32::from_bits(unsafe { ld32(self.d.add(4 * at)) }) }
}
impl Input for Shared {
    #[inline(always)]
    unsafe fn bytes(self, at: usize) -> (u32, u32) {
        let v: u64;
        unsafe { ptx_asm!("ld.shared.b64 %0, [%1];", out("=l") v, in("r") self.q + at as u32) };
        (v as u32, (v >> 32) as u32)
    }
    #[inline(always)]
    unsafe fn scale(self, at: usize) -> f32 {
        let v: u32;
        unsafe { ptx_asm!("ld.shared.b32 %0, [%1];", out("=r") v, in("r") self.d + 4 * at as u32) };
        f32::from_bits(v)
    }
}

/// One row times x. The reads of AHEAD super-blocks go out before the first of them is decoded.
#[inline(always)]
unsafe fn row<F: Format, I: Input + Copy, const AHEAD: usize, const PARTIAL: bool>(w: *const u8, x: I, cols: usize) -> f32 {
    let lane = lane();
    let mut acc = 0.0f32;
    let add = |acc: f32, r: F::Raw, s: usize| -> f32 {
        let e = F::decode(r, lane);
        let (q, dx) = unsafe { (x.bytes(256 * s + 8 * lane), x.scale(8 * s + (lane >> 2))) };
        let acc = acc + e.scale * dx * dot8(e.lo, e.hi, q) as f32;
        if F::MIN { acc - e.min * dx * dot8(0x01010101, 0x01010101, q) as f32 } else { acc }
    };
    let n = cols >> 8;
    let mut s = 0;
    unsafe {
        if AHEAD == 4 {
            while s + 4 <= n {
                let p = w.add(s * F::BYTES);
                let r = (F::load(p, lane), F::load(p.add(F::BYTES), lane), F::load(p.add(2 * F::BYTES), lane), F::load(p.add(3 * F::BYTES), lane));
                acc = add(acc, r.0, s);
                acc = add(acc, r.1, s + 1);
                acc = add(acc, r.2, s + 2);
                acc = add(acc, r.3, s + 3);
                s += 4;
            }
        }
        if AHEAD >= 2 {
            while s + 2 <= n {
                let p = w.add(s * F::BYTES);
                let r = (F::load(p, lane), F::load(p.add(F::BYTES), lane));
                acc = add(acc, r.0, s);
                acc = add(acc, r.1, s + 1);
                s += 2;
            }
        }
        while s < n {
            acc = add(acc, F::load(w.add(s * F::BYTES), lane), s);
            s += 1;
        }
        if PARTIAL && cols & 255 > 8 * lane { acc = add(acc, F::load(w.add(n * F::BYTES), lane), n); }
    }
    warp_sum(acc)
}

/// Rows of the matrix at `w` for this warp: `rpw` rows, a block's warps interleaved.
#[inline(always)]
unsafe fn rows_of<F: Format, I: Input + Copy, const AHEAD: usize, const PARTIAL: bool>(w: *const u8, x: I, y: *mut f32, rows: usize, cols: usize, rpw: usize, sc: f32) {
    let nw = warps();
    let first = thread::blockIdx_x() as usize * nw * rpw;
    let end = if first + nw * rpw < rows { first + nw * rpw } else { rows };
    let bytes = cols * F::BYTES / 256;
    let mut r = first + warp_id();
    while r < end {
        let v = unsafe { row::<F, I, AHEAD, PARTIAL>(w.add(r * bytes), x, cols) };
        if lane() == 0 { unsafe { *y.add(r) = v * sc } }
        r += nw;
    }
}

/// Arguments as the `gemv_*` kernels of kernels.cu: grid.z = 2 also runs a second matrix (`w2`, `y2` byte offsets).
#[inline(always)]
unsafe fn gemv<F: Format, const PARTIAL: bool>(w: *const u8, x: *const f32, y: *mut f32, rows: i32, cols: i32, rpw: i32, xq: *const u8, w2: i64, y2: i64, rows2: i32, sc1: f32, sc2: f32) {
    let (z, n) = (thread::blockIdx_z() as usize, cols as usize);
    unsafe {
        F::prepare();
        let w = w.offset(z as isize * w2 as isize);
        let y = (y as *mut u8).offset(z as isize * y2 as isize) as *mut f32;
        let (rows, sc) = if z != 0 { (rows2 as usize, sc2) } else { (rows as usize, sc1) };
        if xq.is_null() {
            let q = DynamicSharedArray::<u8, 16>::get();
            quantize::<PARTIAL>(x, n, q, q.add(n) as *mut f32);
            thread::sync_threads();
            rows_of::<F, Shared, 2, PARTIAL>(w, Shared::new(n), y, rows, n, rpw as usize, sc);
        } else {
            if F::TABLES { thread::sync_threads(); }
            rows_of::<F, Global, 2, PARTIAL>(w, Global { q: xq, d: xq.add(n) }, y, rows, n, rpw as usize, sc);
        }
    }
}

/// Block column k takes expert `ids[k]` (none if negative) with input k / xg. Arguments as `moe_gemv_*`.
#[inline(always)]
unsafe fn moe_gemv<F: Format, const PARTIAL: bool>(w: *const u8, ids: *const i32, stride: i64, x: *const f32, x_stride: i32, xg: i32, y: *mut f32, rows: i32, cols: i32, rpw: i32, w2: i64, y2: i64, xq: *const u8) {
    let (z, k) = (thread::blockIdx_z() as isize, thread::blockIdx_y() as usize);
    let (rows, n, xg) = (rows as usize, cols as usize, xg as usize);
    unsafe {
        let e = *ids.add(k);
        if e < 0 { return; }
        F::prepare();
        let w = w.offset(e as isize * stride as isize + z * w2 as isize);
        let y = ((y as *mut u8).offset(z * y2 as isize) as *mut f32).add(k * rows);
        let t = (k as u32 / xg as u32) as usize;
        if xq.is_null() {
            let q = DynamicSharedArray::<u8, 16>::get();
            quantize::<PARTIAL>(x.add(t * x_stride as usize), n, q, q.add(n) as *mut f32);
            thread::sync_threads();
            rows_of::<F, Shared, 2, PARTIAL>(w, Shared::new(n), y, rows, n, rpw as usize, 1.0);
        } else {
            if F::TABLES { thread::sync_threads(); }
            let nt = (thread::gridDim_y() / xg as u32) as usize;
            rows_of::<F, Global, 2, PARTIAL>(w, Global { q: xq.add(t * n), d: xq.add(nt * n + t * (n >> 5) * 4) }, y, rows, n, rpw as usize, 1.0);
        }
    }
}

macro_rules! kernels {
    ($($f:ty, $partial:literal: $gemv:ident $moe:ident;)*) => {$(
        #[kernel(unchecked_indexing)]
        pub unsafe fn $gemv(w: *const u8, x: *const f32, y: *mut f32, rows: i32, cols: i32, rpw: i32, xq: *const u8, w2: i64, y2: i64, rows2: i32, sc1: f32, sc2: f32) {
            unsafe { gemv::<$f, $partial>(w, x, y, rows, cols, rpw, xq, w2, y2, rows2, sc1, sc2) }
        }
        #[kernel(unchecked_indexing)]
        pub unsafe fn $moe(w: *const u8, ids: *const i32, stride: i64, x: *const f32, x_stride: i32, xg: i32, y: *mut f32, rows: i32, cols: i32, rpw: i32, w2: i64, y2: i64, xq: *const u8) {
            unsafe { moe_gemv::<$f, $partial>(w, ids, stride, x, x_stride, xg, y, rows, cols, rpw, w2, y2, xq) }
        }
    )*};
}
kernels! {
    Q8_0, false: gemv_q8_0 moe_gemv_q8_0;
    Q8_0, true: gemv_q8_0_p moe_gemv_q8_0_p;
    Q4K, false: gemv_q4_k moe_gemv_q4_k;
    Q4K, true: gemv_q4_k_p moe_gemv_q4_k_p;
    Q5K, false: gemv_q5_k moe_gemv_q5_k;
    Q5K, true: gemv_q5_k_p moe_gemv_q5_k_p;
    Q6K, false: gemv_q6_k moe_gemv_q6_k;
    Q6K, true: gemv_q6_k_p moe_gemv_q6_k_p;
    IQ3XXS, false: gemv_iq3_xxs moe_gemv_iq3_xxs;
    IQ3XXS, true: gemv_iq3_xxs_p moe_gemv_iq3_xxs_p;
}
