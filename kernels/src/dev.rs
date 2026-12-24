//! The few device operations the kernels share: typed loads, conversions and warp reductions.
use cuda_device::{convert, dotprod, ptx_asm, thread, warp};

pub fn lane() -> usize { (thread::threadIdx_x() & 31) as usize }
pub fn warps() -> usize { (thread::blockDim_x() >> 5) as usize }
pub fn warp_id() -> usize { (thread::threadIdx_x() >> 5) as usize }

/// Loads of memory no kernel writes while it runs (weights, inputs): `.nc` lets the compiler order them freely.
#[inline(always)]
pub unsafe fn ld16(p: *const u8) -> u32 {
    let v: u16;
    unsafe { ptx_asm!("ld.global.nc.u16 %0, [%1];", out("=h") v, in("l") p as u64) };
    v as u32
}
#[inline(always)]
pub unsafe fn ld32(p: *const u8) -> u32 {
    let v: u32;
    unsafe { ptx_asm!("ld.global.nc.u32 %0, [%1];", out("=r") v, in("l") p as u64) };
    v
}
#[inline(always)]
pub unsafe fn ld64(p: *const u8) -> (u32, u32) {
    let v: u64;
    unsafe { ptx_asm!("ld.global.nc.u64 %0, [%1];", out("=l") v, in("l") p as u64) };
    (v as u32, (v >> 32) as u32)
}
/// 16 bytes at a 16-byte aligned address.
#[inline(always)]
pub unsafe fn ld128(p: *const u8) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    unsafe { ptx_asm!("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];", out("=r") a, out("=r") b, out("=r") c, out("=r") d, in("l") p as u64) };
    [a, b, c, d]
}
/// 8 bytes at a 2-byte aligned address, as the three words around them; `unshift` puts them together.
#[inline(always)]
pub unsafe fn ld64a2(p: *const u8) -> [u32; 4] {
    let off = p as usize & 3;
    unsafe {
        let a = p.sub(off);
        [ld32(a), ld32(a.add(4)), ld32(a.add(if off != 0 { 8 } else { 4 })), 8 * off as u32]
    }
}
#[inline(always)]
pub fn unshift(r: [u32; 4]) -> (u32, u32) {
    let f = |lo: u32, hi: u32| ((lo as u64 | ((hi as u64) << 32)) >> r[3]) as u32;
    (f(r[0], r[1]), f(r[1], r[2]))
}
#[inline(always)]
pub unsafe fn ldi8(p: *const u8) -> i32 {
    let v: i32;
    unsafe { ptx_asm!("ld.global.nc.s8 %0, [%1];", out("=r") v, in("l") p as u64) };
    v
}

#[inline(always)]
pub fn h2f(h: u32) -> f32 { convert::cvt_f32_f16x2_lo(h & 0xffff) }

/// Nearest integer, ties to even.
#[inline(always)]
pub fn rint(x: f32) -> i32 {
    let v: i32;
    unsafe { ptx_asm!("cvt.rni.s32.f32 %0, %1;", out("=r") v, in("f") x, options(register_only)) };
    v
}

#[inline(always)]
pub fn dot8(lo: u32, hi: u32, x: (u32, u32)) -> i32 { dotprod::dp4a_s32(lo, x.0, dotprod::dp4a_s32(hi, x.1, 0)) }

/// The sum over a full warp, in the order of kernels.cu's warp_sum.
#[inline(always)]
pub fn warp_sum(mut v: f32) -> f32 {
    v += warp::shuffle_xor_f32(v, 16);
    v += warp::shuffle_xor_f32(v, 8);
    v += warp::shuffle_xor_f32(v, 4);
    v += warp::shuffle_xor_f32(v, 2);
    v + warp::shuffle_xor_f32(v, 1)
}
