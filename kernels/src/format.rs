//! Weight formats. A super-block holds 256 weights of a row and a lane reads 8 of them. `load` only issues the reads,
//! `decode` only computes, so a driver can keep several super-blocks in flight.
use crate::dev::*;
use cuda_device::{ConstantMemory, SharedArray, constant, thread};

/// 8 weights as signed bytes `lo`, `hi`: weight = scale * q - min.
#[derive(Clone, Copy)]
pub struct Eight { pub lo: u32, pub hi: u32, pub scale: f32, pub min: f32 }

pub trait Format {
    /// Bytes of 256 weights.
    const BYTES: usize;
    /// Whether `min` is used.
    const MIN: bool = false;
    type Raw: Copy;
    /// Whether `prepare` fills shared memory; the kernel then synchronizes before the first `decode`.
    const TABLES: bool = false;
    #[inline(always)]
    unsafe fn prepare() {}
    unsafe fn load(b: *const u8, lane: usize) -> Self::Raw;
    fn decode(r: Self::Raw, lane: usize) -> Eight;
}

/// Eight blocks of 34 bytes: an f16 scale, then 32 bytes.
pub struct Q8_0;
impl Format for Q8_0 {
    const BYTES: usize = 272;
    type Raw = [u32; 5];
    #[inline(always)]
    unsafe fn load(b: *const u8, lane: usize) -> [u32; 5] {
        unsafe {
            let p = b.add(34 * (lane >> 2));
            let q = p.add(2 + 8 * (lane & 3));
            [ld16(p), ld16(q), ld16(q.add(2)), ld16(q.add(4)), ld16(q.add(6))]
        }
    }
    #[inline(always)]
    fn decode(r: [u32; 5], _: usize) -> Eight { Eight { lo: r[1] | (r[2] << 16), hi: r[3] | (r[4] << 16), scale: h2f(r[0]), min: 0.0 } }
}

/// The scale and min of 32-block `j` from the 16 bytes that open a Q4_K or Q5_K super-block.
#[inline(always)]
fn scale_min(h: [u32; 4], j: usize) -> (f32, f32) {
    let sh = 8 * (j as u32 & 3);
    let (a, c, e) = ((h[1] >> sh) & 255, (h[2] >> sh) & 255, (h[3] >> sh) & 255);
    let s = if j < 4 { a & 63 } else { (e & 15) | ((a >> 6) << 4) };
    let m = if j < 4 { c & 63 } else { (e >> 4) | ((c >> 6) << 4) };
    (h2f(h[0]) * s as i32 as f32, h2f(h[0] >> 16) * m as i32 as f32)
}

pub struct Q4K;
impl Format for Q4K {
    const BYTES: usize = 144;
    const MIN: bool = true;
    type Raw = ([u32; 4], (u32, u32));
    #[inline(always)]
    unsafe fn load(b: *const u8, lane: usize) -> Self::Raw {
        unsafe { (ld128(b), ld64(b.add(16 + 32 * (lane >> 3) + 8 * (lane & 3)))) }
    }
    #[inline(always)]
    fn decode((h, q): Self::Raw, lane: usize) -> Eight {
        let (scale, min) = scale_min(h, lane >> 2);
        let sh = lane as u32 & 4;
        Eight { lo: (q.0 >> sh) & 0x0F0F0F0F, hi: (q.1 >> sh) & 0x0F0F0F0F, scale, min }
    }
}

pub struct Q5K;
impl Format for Q5K {
    const BYTES: usize = 176;
    const MIN: bool = true;
    type Raw = ([u32; 4], (u32, u32), (u32, u32));
    #[inline(always)]
    unsafe fn load(b: *const u8, lane: usize) -> Self::Raw {
        let l = 8 * (lane & 3);
        unsafe { (ld128(b), ld64(b.add(16 + l)), ld64(b.add(48 + 32 * (lane >> 3) + l))) }
    }
    #[inline(always)]
    fn decode((h, t, q): Self::Raw, lane: usize) -> Eight {
        let j = lane >> 2;
        let (scale, min) = scale_min(h, j);
        let (sh, bit) = (lane as u32 & 4, j as u32);
        Eight {
            lo: ((q.0 >> sh) & 0x0F0F0F0F) | (((t.0 >> bit) & 0x01010101) << 4),
            hi: ((q.1 >> sh) & 0x0F0F0F0F) | (((t.1 >> bit) & 0x01010101) << 4),
            scale, min,
        }
    }
}

/// 210 bytes, 2-byte aligned.
pub struct Q6K;
impl Format for Q6K {
    const BYTES: usize = 210;
    type Raw = ([u32; 4], [u32; 4], i32, u32);
    #[inline(always)]
    unsafe fn load(b: *const u8, lane: usize) -> Self::Raw {
        // Half n, block qt of it, 8 weights at 8 * l in the block.
        let (n, qt, l) = (lane >> 4, (lane >> 2) & 3, 8 * (lane & 3));
        unsafe {
            (ld64a2(b.add(64 * n + 32 * (qt & 1) + l)), ld64a2(b.add(128 + 32 * n + l)), ldi8(b.add(192 + 8 * n + 2 * qt + (l >> 4))), ld16(b.add(208)))
        }
    }
    #[inline(always)]
    fn decode((ql, qh, s, d): Self::Raw, lane: usize) -> Eight {
        let qt = (lane as u32 >> 2) & 3;
        let (l, h) = (unshift(ql), unshift(qh));
        // Six bits a weight, less 32 in each byte.
        let q = |l: u32, h: u32| {
            let v = ((l >> (4 * (qt >> 1))) & 0x0F0F0F0F) | (((h >> (2 * qt)) & 0x03030303) << 4);
            ((v | 0x80808080) - 0x20202020) ^ 0x80808080
        };
        Eight { lo: q(l.0, h.0), hi: q(l.1, h.1), scale: h2f(d) * s as f32, min: 0.0 }
    }
}

/// The IQ3_XXS codebook. cuda-oxide emits tables as zeros: the host fills it when it loads the module.
#[constant]
static IQ3XXS_GRID: ConstantMemory<[u32; 256]> = ConstantMemory::UNINIT;
/// The codebook in shared memory, which serves a warp's scattered reads in fewer passes.
static mut GRID: SharedArray<u32, 256> = SharedArray::UNINIT;

/// 98 bytes, 2-byte aligned: 8 weights are two codebook entries and 7 sign bits, whose parity is the 8th.
pub struct IQ3XXS;
impl Format for IQ3XXS {
    const BYTES: usize = 98;
    const TABLES: bool = true;
    type Raw = [u32; 4];
    #[inline(always)]
    unsafe fn prepare() {
        let mut i = thread::threadIdx_x() as usize;
        while i < 256 {
            unsafe { *(*(&raw mut GRID)).as_mut_ptr().add(i) = IQ3XXS_GRID.get_ref()[i] };
            i += thread::blockDim_x() as usize;
        }
    }
    #[inline(always)]
    unsafe fn load(b: *const u8, lane: usize) -> [u32; 4] {
        let (j, l) = (lane >> 2, lane & 3);
        unsafe { [ld16(b), ld16(b.add(66 + 4 * j)), ld16(b.add(68 + 4 * j)), ld16(b.add(2 + 8 * j + 2 * l))] }
    }
    #[inline(always)]
    fn decode(r: [u32; 4], lane: usize) -> Eight {
        let aux = r[1] | (r[2] << 16);
        let s = (aux >> (7 * (lane as u32 & 3))) & 127;
        let s = s | ((s.count_ones() & 1) << 7);
        let grid = |i: u32| unsafe { *(*(&raw const GRID)).as_ptr().add(i as usize & 255) };
        // Negates the bytes with a sign bit; no codebook byte is 0, so nothing carries.
        let signed = |g: u32, s: u32| {
            let n = (s & 15).wrapping_mul(0x00204081) & 0x01010101;
            (g ^ (n * 255)) + n
        };
        Eight { lo: signed(grid(r[3]), s), hi: signed(grid(r[3] >> 8), s >> 4), scale: h2f(r[0]) * (0.5 + (aux >> 28) as i32 as f32) * 0.5, min: 0.0 }
    }
}
