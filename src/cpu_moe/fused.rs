//! The fused NemoChonk expert (`up`, activation, `down`) in 256-bit vectors for every format with integer codes: each
//! weight is decoded once for all the tokens of a job. `iq_moe` has faster AVX-512 kernels for four of the formats.
use super::{Q8K, mxfp4::SCALES};
use crate::quant::{GgmlType, KVALUES_FP4, tables::*};
use rayon::prelude::*;
use std::arch::x86_64::*;

/// Most tokens of one pass over the weights.
pub(crate) const MAX_TOKENS: usize = 64;
/// Up to this many tokens are multiplied one by one with each decoded row; more go in tiles of eight.
const MAX_FLAT: usize = 5;
/// Rows whose decoded weights a tile pass holds at once.
const ROWS: usize = 4;

/// 256 activations of one token, 0..=255.
#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct Act { q: [u8; 256], sums: [i16; 16], d: f32 }

/// 256 activations of eight tokens: runs of four bytes a token, as the dot products read them. `sums` has their sums
/// over 16 for the formats with offsets.
#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct Tile { q: [[[[u8; 4]; 8]; 8]; 8], sums: [[f32; 8]; 16], d: [f32; 8] }

/// 256 decoded weights: `sc * w + off`, with a scale and an offset for every 16 of them.
#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct Weights { w: [[i8; 32]; 8], sc: [[f32; 2]; 8], off: [[f32; 2]; 8] }

const NO_WEIGHTS: Weights = Weights { w: [[0; 32]; 8], sc: [[0.; 2]; 8], off: [[0.; 2]; 8] };
const NO_TILE: Tile = Tile { q: [[[[0; 4]; 8]; 8]; 8], sums: [[0.; 8]; 16], d: [0.; 8] };
const NO_ACT: Act = Act { q: [0; 256], sums: [0; 16], d: 0. };

#[derive(Default)]
pub(crate) struct Scratch { up: Vec<Tile>, down: Vec<Tile>, strip: Vec<[[f32; 8]; 256]>, acts: Vec<Act>, flat: Vec<f32> }

/// One format of expert weights.
trait Dec {
    /// Bytes of 256 weights.
    const BYTES: usize;
    /// Whether each half of a run of 32 weights has its own scale.
    const HALVES: bool = false;
    const OFFSET: bool = false;
    /// Whether a code can be beyond +-64, so that two products with a byte overflow 16 bits.
    const WIDE: bool = false;
    /// Tokens of an expert from which decoding its weights once beats `int_dot` for each token (measured with AVX2).
    const FROM: usize = 2;
    unsafe fn block(b: &[u8], out: &mut Weights);
}

#[inline(always)]
fn rd32(b: &[u8], o: usize) -> u32 { u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) }

#[inline(always)]
unsafe fn half(b: &[u8]) -> f32 {
    unsafe { _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(u16::from_le_bytes([b[0], b[1]]) as i32))) }
}

/// The sign bits of a run's four groups, from their fields of seven bits one after another: the eighth of a group is
/// the parity of its seven.
#[inline(always)]
fn signs28(a: u32) -> u32 {
    #[cfg(target_feature = "bmi2")]
    // SAFETY: the build has BMI2.
    let x = unsafe { _pdep_u32(a, 0x7f7f7f7f) };
    #[cfg(not(target_feature = "bmi2"))]
    let x = (a & 0x7f) | (a & 0x3f80) << 1 | (a & 0x1fc000) << 2 | (a & 0xfe00000) << 3;
    let p = x ^ (x >> 4);
    let p = p ^ (p >> 2);
    x | ((p ^ (p >> 1)) & 0x01010101) << 7
}

/// `grid`, negated where the bit of a weight is set.
#[inline(always)]
unsafe fn signed(grid: __m256i, bits: u32) -> __m256i {
    unsafe {
        let each = _mm256_shuffle_epi8(_mm256_set1_epi32(bits as i32),
            _mm256_setr_epi64x(0, 0x0101010101010101, 0x0202020202020202, 0x0303030303030303));
        let bit = _mm256_set1_epi64x(0x8040201008040201u64 as i64);
        let neg = _mm256_cmpeq_epi8(_mm256_and_si256(each, bit), bit);
        _mm256_sub_epi8(_mm256_xor_si256(grid, neg), neg)
    }
}

struct Iq2Xxs;
impl Dec for Iq2Xxs {
    const BYTES: usize = 66;
    #[inline(always)]
    unsafe fn block(b: &[u8], out: &mut Weights) {
        unsafe {
            let d = half(b) * 0.125;
            for j in 0..8 {
                let (o, a) = (2 + 8 * j, rd32(b, 6 + 8 * j));
                let g = |i: usize| IQ2XXS_GRID[b[o + i] as usize] as i64;
                store(&mut out.w[j], signed(_mm256_setr_epi64x(g(0), g(1), g(2), g(3)), signs28(a)));
                out.sc[j] = [d * (2 * (a >> 28) + 1) as f32; 2];
            }
        }
    }
}

struct Iq3Xxs;
impl Dec for Iq3Xxs {
    const BYTES: usize = 98;
    #[inline(always)]
    unsafe fn block(b: &[u8], out: &mut Weights) {
        unsafe {
            let d = half(b) * 0.25;
            for j in 0..8 {
                let (o, a) = (2 + 8 * j, rd32(b, 66 + 4 * j));
                let g = |i: usize| IQ3XXS_GRID[b[o + i] as usize] as i32;
                let grid = _mm256_setr_epi32(g(0), g(1), g(2), g(3), g(4), g(5), g(6), g(7));
                store(&mut out.w[j], signed(grid, signs28(a)));
                out.sc[j] = [d * (2 * (a >> 28) + 1) as f32; 2];
            }
        }
    }
}

struct Iq2Xs;
impl Dec for Iq2Xs {
    const BYTES: usize = 74;
    const HALVES: bool = true;
    #[inline(always)]
    unsafe fn block(b: &[u8], out: &mut Weights) {
        unsafe {
            let d = half(b) * 0.125;
            for j in 0..8 {
                let v = u64::from_le_bytes(b[2 + 8 * j..10 + 8 * j].try_into().unwrap());
                let g = |i: usize| IQ2XS_GRID[(v >> (16 * i)) as usize & 511] as i64;
                #[cfg(target_feature = "bmi2")]
                let bits = _pext_u64(v, 0xfe00_fe00_fe00_fe00) as u32;
                #[cfg(not(target_feature = "bmi2"))]
                let bits = (0..4).fold(0, |a, i| a | ((v >> (16 * i + 9)) as u32 & 127) << (7 * i));
                store(&mut out.w[j], signed(_mm256_setr_epi64x(g(0), g(1), g(2), g(3)), signs28(bits)));
                let s = b[66 + j];
                out.sc[j] = [d * (2 * (s & 15) + 1) as f32, d * (2 * (s >> 4) + 1) as f32];
            }
        }
    }
}

struct Mxfp4;
impl Dec for Mxfp4 {
    const BYTES: usize = 136;
    const FROM: usize = 1;
    #[inline(always)]
    unsafe fn block(b: &[u8], out: &mut Weights) {
        unsafe {
            let lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(KVALUES_FP4.as_ptr().cast()));
            for (j, b) in b.chunks_exact(17).enumerate() {
                let codes = _mm_loadu_si128(b[1..].as_ptr().cast());
                let both = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16::<4>(codes), codes), _mm256_set1_epi8(15));
                store(&mut out.w[j], _mm256_shuffle_epi8(lut, both));
                out.sc[j] = [SCALES[b[0] as usize]; 2];
            }
        }
    }
}

/// 32 codes of four bits: the low halves of 16 bytes, then the high ones.
#[inline(always)]
unsafe fn nibbles(b: &[u8]) -> __m256i {
    unsafe {
        let v = _mm_loadu_si128(b[..16].as_ptr().cast());
        _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16::<4>(v), v), _mm256_set1_epi8(15))
    }
}

/// Bits `at..` of 32 bytes, masked.
#[inline(always)]
unsafe fn bits(b: &[u8], at: usize, mask: i8) -> __m256i {
    unsafe { _mm256_and_si256(_mm256_srl_epi16(_mm256_loadu_si256(b[..32].as_ptr().cast()), _mm_cvtsi32_si128(at as i32)), _mm256_set1_epi8(mask)) }
}

struct Q8_0;
impl Dec for Q8_0 {
    const BYTES: usize = 272;
    const FROM: usize = 1;
    const WIDE: bool = true;
    #[inline(always)]
    unsafe fn block(b: &[u8], out: &mut Weights) {
        for (j, b) in b.chunks_exact(34).enumerate() {
            unsafe {
                store(&mut out.w[j], _mm256_loadu_si256(b[2..34].as_ptr().cast()));
                out.sc[j] = [half(b); 2];
            }
        }
    }
}

struct Q4_0;
impl Dec for Q4_0 {
    const BYTES: usize = 144;
    const FROM: usize = 3;
    #[inline(always)]
    unsafe fn block(b: &[u8], out: &mut Weights) {
        for (j, b) in b.chunks_exact(18).enumerate() {
            unsafe {
                store(&mut out.w[j], _mm256_sub_epi8(nibbles(&b[2..]), _mm256_set1_epi8(8)));
                out.sc[j] = [half(b); 2];
            }
        }
    }
}

struct Iq4Nl;
impl Dec for Iq4Nl {
    const BYTES: usize = 144;
    const FROM: usize = 3;
    const WIDE: bool = true;
    #[inline(always)]
    unsafe fn block(b: &[u8], out: &mut Weights) {
        for (j, b) in b.chunks_exact(18).enumerate() {
            unsafe {
                let lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(KVALUES_IQ4NL.as_ptr().cast()));
                store(&mut out.w[j], _mm256_shuffle_epi8(lut, nibbles(&b[2..])));
                out.sc[j] = [half(b); 2];
            }
        }
    }
}

struct Iq4Xs;
impl Dec for Iq4Xs {
    const BYTES: usize = 136;
    const FROM: usize = 3;
    const WIDE: bool = true;
    #[inline(always)]
    unsafe fn block(b: &[u8], out: &mut Weights) {
        unsafe {
            let lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(KVALUES_IQ4NL.as_ptr().cast()));
            let (d, high) = (half(b), u16::from_le_bytes([b[2], b[3]]) as i32);
            for j in 0..8 {
                store(&mut out.w[j], _mm256_shuffle_epi8(lut, nibbles(&b[8 + 16 * j..])));
                let s = (b[4 + j / 2] as i32 >> (4 * (j % 2))) & 15 | ((high >> (2 * j)) & 3) << 4;
                out.sc[j] = [d * (s - 32) as f32; 2];
            }
        }
    }
}

struct Q4K;
impl Dec for Q4K {
    const BYTES: usize = 144;
    const FROM: usize = 4;
    const OFFSET: bool = true;
    #[inline(always)]
    unsafe fn block(b: &[u8], out: &mut Weights) {
        unsafe {
            for j in 0..8 { store(&mut out.w[j], bits(&b[16 + 32 * (j / 2)..], 4 * (j % 2), 15)); }
            scales_k4(b, out);
        }
    }
}

struct Q5K;
impl Dec for Q5K {
    const BYTES: usize = 176;
    const FROM: usize = 3;
    const OFFSET: bool = true;
    #[inline(always)]
    unsafe fn block(b: &[u8], out: &mut Weights) {
        unsafe {
            for j in 0..8 {
                let high = _mm256_slli_epi16::<4>(bits(&b[16..], j, 1));
                store(&mut out.w[j], _mm256_or_si256(bits(&b[48 + 32 * (j / 2)..], 4 * (j % 2), 15), high));
            }
            scales_k4(b, out);
        }
    }
}

/// Scales and offsets of a Q4_K or Q5_K block.
#[inline(always)]
unsafe fn scales_k4(b: &[u8], out: &mut Weights) {
    let (d, min) = unsafe { (half(b), half(&b[2..])) };
    for j in 0..8 {
        let (s, m) = crate::quant::scale_min_k4(j, &b[4..16]);
        out.sc[j] = [d * s as f32; 2];
        out.off[j] = [-min * m as f32; 2];
    }
}

struct Q6K;
impl Dec for Q6K {
    const BYTES: usize = 210;
    const HALVES: bool = true;
    #[inline(always)]
    unsafe fn block(b: &[u8], out: &mut Weights) {
        unsafe {
            let d = half(&b[208..]);
            for j in 0..8 {
                let (n, k) = (j / 4, j % 4);
                let high = _mm256_slli_epi16::<4>(bits(&b[128 + 32 * n..], 2 * k, 3));
                let v = _mm256_or_si256(bits(&b[64 * n + 32 * (k % 2)..], 4 * (k / 2), 15), high);
                store(&mut out.w[j], _mm256_sub_epi8(v, _mm256_set1_epi8(32)));
                out.sc[j] = [d * b[192 + 2 * j] as i8 as f32, d * b[193 + 2 * j] as i8 as f32];
            }
        }
    }
}

struct Q3K;
impl Dec for Q3K {
    const BYTES: usize = 110;
    const FROM: usize = 3;
    const HALVES: bool = true;
    #[inline(always)]
    unsafe fn block(b: &[u8], out: &mut Weights) {
        unsafe {
            let (d, s) = (half(&b[108..]), crate::quant::q3k_scales(b));
            for j in 0..8 {
                let high = _mm256_slli_epi16::<2>(bits(b, j, 1));
                let v = _mm256_or_si256(bits(&b[32 + 32 * (j / 4)..], 2 * (j % 4), 3), high);
                store(&mut out.w[j], _mm256_sub_epi8(v, _mm256_set1_epi8(4)));
                out.sc[j] = [d * (s[2 * j] as i32 - 32) as f32, d * (s[2 * j + 1] as i32 - 32) as f32];
            }
        }
    }
}

struct Q2K;
impl Dec for Q2K {
    const BYTES: usize = 84;
    const FROM: usize = 4;
    const HALVES: bool = true;
    const OFFSET: bool = true;
    #[inline(always)]
    unsafe fn block(b: &[u8], out: &mut Weights) {
        unsafe {
            let (d, min) = (half(&b[80..]), half(&b[82..]));
            for j in 0..8 {
                store(&mut out.w[j], bits(&b[16 + 32 * (j / 4)..], 2 * (j % 4), 3));
                let s = [b[2 * j], b[2 * j + 1]];
                out.sc[j] = s.map(|s| d * (s & 15) as f32);
                out.off[j] = s.map(|s| -min * (s >> 4) as f32);
            }
        }
    }
}

struct Iq3S;
impl Dec for Iq3S {
    const BYTES: usize = 110;
    #[inline(always)]
    unsafe fn block(b: &[u8], out: &mut Weights) {
        unsafe {
            let d = half(b);
            for j in 0..8 {
                let (o, high) = (2 + 8 * j, b[66 + j] as usize);
                let g = |i: usize| IQ3S_GRID[b[o + i] as usize | (high << (8 - i)) & 256] as i32;
                let grid = _mm256_setr_epi32(g(0), g(1), g(2), g(3), g(4), g(5), g(6), g(7));
                store(&mut out.w[j], signed(grid, rd32(b, 74 + 4 * j)));
                out.sc[j] = [d * (1 + 2 * ((b[106 + j / 2] >> (4 * (j % 2))) & 15)) as f32; 2];
            }
        }
    }
}

struct Iq2S;
impl Dec for Iq2S {
    const BYTES: usize = 82;
    const HALVES: bool = true;
    #[inline(always)]
    unsafe fn block(b: &[u8], out: &mut Weights) {
        unsafe {
            let d = half(b) * 0.125;
            for j in 0..8 {
                let (o, high) = (2 + 4 * j, b[66 + j] as usize);
                let g = |i: usize| IQ2S_GRID[b[o + i] as usize | (high << (8 - 2 * i)) & 0x300] as i64;
                store(&mut out.w[j], signed(_mm256_setr_epi64x(g(0), g(1), g(2), g(3)), rd32(b, 34 + 4 * j)));
                let s = b[74 + j];
                out.sc[j] = [d * (2 * (s & 15) + 1) as f32, d * (2 * (s >> 4) + 1) as f32];
            }
        }
    }
}

/// `8 * grid + delta` of four groups, whose grid entries are -1, 0 and 1.
#[inline(always)]
unsafe fn ternary_grid(at: [usize; 4], delta: __m256i) -> __m256i {
    unsafe {
        let g = _mm256_setr_epi64x(IQ1S_GRID[at[0]] as i64, IQ1S_GRID[at[1]] as i64, IQ1S_GRID[at[2]] as i64, IQ1S_GRID[at[3]] as i64);
        _mm256_add_epi8(_mm256_and_si256(_mm256_slli_epi16::<3>(g), _mm256_set1_epi8(-8)), delta)
    }
}

struct Iq1S;
impl Dec for Iq1S {
    const BYTES: usize = 50;
    #[inline(always)]
    unsafe fn block(b: &[u8], out: &mut Weights) {
        unsafe {
            let d = half(b) * 0.125;
            for j in 0..8 {
                let h = u16::from_le_bytes([b[34 + 2 * j], b[35 + 2 * j]]) as usize;
                let at = std::array::from_fn(|l| b[2 + 4 * j + l] as usize | ((h >> (3 * l)) & 7) << 8);
                store(&mut out.w[j], ternary_grid(at, _mm256_set1_epi8(if h & 0x8000 != 0 { -1 } else { 1 })));
                out.sc[j] = [d * (2 * ((h >> 12) & 7) + 1) as f32; 2];
            }
        }
    }
}

struct Iq1M;
impl Dec for Iq1M {
    const BYTES: usize = 56;
    const HALVES: bool = true;
    #[inline(always)]
    unsafe fn block(b: &[u8], out: &mut Weights) {
        unsafe {
            let sc: [usize; 4] = std::array::from_fn(|i| u16::from_le_bytes([b[48 + 2 * i], b[49 + 2 * i]]) as usize);
            let d = ((sc[0] >> 12) | ((sc[1] >> 8) & 0xF0) | ((sc[2] >> 4) & 0xF00) | (sc[3] & 0xF000)) as u16;
            let d = half(&d.to_le_bytes()) * 0.125;
            for j in 0..8 {
                let h = b[32 + 2 * j] as usize | (b[33 + 2 * j] as usize) << 8;
                let at = std::array::from_fn(|l| b[4 * j + l] as usize | ((h >> (4 * l)) & 7) << 8);
                let delta = |l: usize| if h >> (4 * l) & 8 != 0 { -1i64 } else { 0x0101010101010101 };
                store(&mut out.w[j], ternary_grid(at, _mm256_setr_epi64x(delta(0), delta(1), delta(2), delta(3))));
                let s = sc[j / 2] >> (6 * (j % 2));
                out.sc[j] = [d * (2 * (s & 7) + 1) as f32, d * (2 * ((s >> 3) & 7) + 1) as f32];
            }
        }
    }
}

/// The rarer formats, through the decoders of `crate::quant`.
macro_rules! general {
    ($($name:ident: $unpack:ident, halves $halves:literal, offset $offset:literal, from $from:literal;)*) => { $(
        struct $name;
        impl Dec for $name {
            const BYTES: usize = 256 / GgmlType::$name.block_elems() * GgmlType::$name.block_bytes();
            const FROM: usize = $from;
            const HALVES: bool = $halves;
            const OFFSET: bool = $offset;
            #[inline(always)]
            unsafe fn block(b: &[u8], out: &mut Weights) {
                for (k, b) in b.chunks_exact(GgmlType::$name.block_bytes()).enumerate() {
                    crate::quant::$unpack(b, |i, q, d, m| {
                        let i = k * GgmlType::$name.block_elems() + i;
                        out.w[i / 32][i % 32] = q as i8;
                        if i % 16 == 0 { (out.sc[i / 32][i % 32 / 16], out.off[i / 32][i % 32 / 16]) = (d, m); }
                    });
                }
            }
        }
    )* };
}
general! {
    Q4_1: unpack_q4_1, halves false, offset true, from 12;
    Q5_0: unpack_q5_0, halves false, offset false, from 16;
    Q5_1: unpack_q5_1, halves false, offset true, from 14;
    Q1_0: unpack_q1_0, halves false, offset false, from 4;
    Q2_0: unpack_q2_0, halves false, offset false, from 26;
    PQ2_0: unpack_q2_0, halves false, offset false, from 4;
    TQ1_0: unpack_tq1_0, halves false, offset false, from 38;
    NVFP4: unpack_nvfp4, halves true, offset false, from 20;
}

/// The ternary formats with one scale a block.
macro_rules! ternary {
    ($($name:ident: $unpack:ident;)*) => { $(
        struct $name;
        impl Dec for $name {
            const BYTES: usize = 256 / GgmlType::$name.block_elems() * GgmlType::$name.block_bytes();
            const FROM: usize = 32;
            #[inline(always)]
            unsafe fn block(b: &[u8], out: &mut Weights) {
                for (k, b) in b.chunks_exact(GgmlType::$name.block_bytes()).enumerate() {
                    let mut codes = [0; GgmlType::$name.block_elems()];
                    let (d, _) = crate::quant::$unpack(b, &mut codes);
                    for (i, q) in codes.into_iter().enumerate() {
                        let i = k * GgmlType::$name.block_elems() + i;
                        out.w[i / 32][i % 32] = q as i8 - 1;
                        out.sc[i / 32] = [d; 2];
                    }
                }
            }
        }
    )* };
}
ternary! { TQ2_0: unpack_tq2_0; PTQ1_0: unpack_ptq1_0; PTQ1R: unpack_ptq1r; }

/// `$go!(decoder)` for the format `$ty`, `$none` for one without integer codes.
macro_rules! by_format {
    ($ty:expr, $go:ident, $none:expr) => {
        match $ty {
            GgmlType::IQ2XXS => $go!(Iq2Xxs), GgmlType::IQ2XS => $go!(Iq2Xs), GgmlType::IQ2S => $go!(Iq2S),
            GgmlType::IQ3XXS => $go!(Iq3Xxs), GgmlType::IQ3S => $go!(Iq3S), GgmlType::IQ4XS => $go!(Iq4Xs),
            GgmlType::IQ4NL => $go!(Iq4Nl), GgmlType::MXFP4 => $go!(Mxfp4), GgmlType::NVFP4 => $go!(NVFP4),
            GgmlType::Q2K => $go!(Q2K), GgmlType::Q3K => $go!(Q3K), GgmlType::Q4K => $go!(Q4K), GgmlType::Q5K => $go!(Q5K),
            GgmlType::Q6K => $go!(Q6K), GgmlType::Q8_0 => $go!(Q8_0), GgmlType::Q4_0 => $go!(Q4_0), GgmlType::Q4_1 => $go!(Q4_1),
            GgmlType::Q5_0 => $go!(Q5_0), GgmlType::Q5_1 => $go!(Q5_1), GgmlType::Q1_0 => $go!(Q1_0), GgmlType::Q2_0 => $go!(Q2_0),
            GgmlType::PQ2_0 => $go!(PQ2_0), GgmlType::TQ1_0 => $go!(TQ1_0), GgmlType::TQ2_0 => $go!(TQ2_0),
            GgmlType::PTQ1_0 => $go!(PTQ1_0), GgmlType::PTQ1R => $go!(PTQ1R), GgmlType::IQ1S => $go!(Iq1S), GgmlType::IQ1M => $go!(Iq1M),
            _ => $none,
        }
    };
}

/// Whether experts of this format run here: all but the float and trellis ones.
pub(crate) fn supports(ty: GgmlType) -> bool {
    macro_rules! yes { ($d:ty) => { <$d>::BYTES > 0 } }
    by_format!(ty, yes, false)
}

/// `Dec::FROM`.
fn from(ty: GgmlType) -> usize {
    macro_rules! from { ($d:ty) => { <$d>::FROM } }
    by_format!(ty, from, usize::MAX)
}

/// Whether the sums of the activations are needed.
fn offsets(ty: GgmlType) -> bool {
    macro_rules! is { ($d:ty) => { <$d>::OFFSET } }
    by_format!(ty, is, false)
}

#[inline(always)]
unsafe fn store(to: &mut [i8; 32], v: __m256i) { unsafe { _mm256_storeu_si256(to.as_mut_ptr().cast(), v) } }

/// `acc` plus the sums of four products of the unsigned bytes `u` and the signed bytes `s`. Without VNNI, bytes of
/// `s` (or `u`) beyond 64 need `WIDE`, as two products then leave 16 bits.
#[inline(always)]
unsafe fn dot<const WIDE: bool>(acc: __m256i, u: __m256i, s: __m256i) -> __m256i {
    #[cfg(target_feature = "avxvnni")]
    unsafe { _mm256_dpbusd_avx_epi32(acc, u, s) }
    #[cfg(all(not(target_feature = "avxvnni"), target_feature = "avx512vnni", target_feature = "avx512vl"))]
    unsafe { _mm256_dpbusd_epi32(acc, u, s) }
    #[cfg(not(any(target_feature = "avxvnni", all(target_feature = "avx512vnni", target_feature = "avx512vl"))))]
    unsafe { dot_avx2::<WIDE>(acc, u, s) }
}

#[inline(always)]
#[allow(dead_code)] // unused with VNNI, except by the test
unsafe fn dot_avx2<const WIDE: bool>(acc: __m256i, u: __m256i, s: __m256i) -> __m256i {
    unsafe {
        let p = if WIDE {
            let even = _mm256_madd_epi16(_mm256_and_si256(u, _mm256_set1_epi16(255)), _mm256_srai_epi16::<8>(_mm256_slli_epi16::<8>(s)));
            _mm256_add_epi32(even, _mm256_madd_epi16(_mm256_srli_epi16::<8>(u), _mm256_srai_epi16::<8>(s)))
        } else {
            _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1))
        };
        _mm256_add_epi32(acc, p)
    }
}

#[inline(always)]
unsafe fn hsum(v: __m256) -> f32 {
    unsafe {
        let a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let b = _mm_add_ps(a, _mm_movehl_ps(a, a));
        _mm_cvtss_f32(_mm_add_ss(b, _mm_shuffle_ps::<1>(b, b)))
    }
}

/// `16 * tanh(x / 16)` squared for positive `x`, else 0 (`mxfp4::activate16` in eight lanes).
#[inline(always)]
unsafe fn activate8(x: __m256) -> __m256 {
    unsafe {
        let k = |v: f32| _mm256_set1_ps(v);
        let z = _mm256_max_ps(_mm256_mul_ps(x, k(-0.125)), k(-18.));
        let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(z, k(1.4426950408889634)));
        let r = _mm256_fnmadd_ps(n, k(1.428606765330187e-6), _mm256_fnmadd_ps(n, k(0.693145751953125), z));
        let mut p = k(1.3888889e-3);
        for c in [8.333333e-3, 4.1666668e-2, 1.6666667e-1, 0.5, 1., 1.] { p = _mm256_fmadd_ps(p, r, k(c)); }
        let pow2 = _mm256_slli_epi32::<23>(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)));
        let e = _mm256_mul_ps(p, _mm256_castsi256_ps(pow2));
        let a = _mm256_mul_ps(k(16.), _mm256_div_ps(_mm256_sub_ps(k(1.), e), _mm256_add_ps(k(1.), e)));
        _mm256_and_ps(_mm256_mul_ps(a, a), _mm256_cmp_ps::<_CMP_GT_OQ>(x, _mm256_setzero_ps()))
    }
}

/// Activates 256 values and scales them to bytes.
#[inline(always)]
unsafe fn activate_quant(a: &[f32], out: &mut Act) {
    unsafe {
        let mut v = [_mm256_setzero_ps(); 32];
        let mut top = _mm256_setzero_ps();
        for (v, a) in v.iter_mut().zip(a.chunks_exact(8)) {
            *v = activate8(_mm256_loadu_ps(a.as_ptr()));
            top = _mm256_max_ps(top, *v);
        }
        let mut lanes = [0f32; 8];
        _mm256_storeu_ps(lanes.as_mut_ptr(), top);
        let top = lanes.into_iter().fold(0., f32::max);
        out.d = top / 255.;
        let inv = _mm256_set1_ps(if top > 0. { 255. / top } else { 0. });
        let int = |i: usize| _mm256_cvtps_epi32(_mm256_mul_ps(v[i], inv));
        for (i, q) in out.q.chunks_exact_mut(32).enumerate() {
            let lo = _mm256_packus_epi32(int(4 * i), int(4 * i + 1));
            let hi = _mm256_packus_epi32(int(4 * i + 2), int(4 * i + 3));
            let q8 = _mm256_permutevar8x32_epi32(_mm256_packus_epi16(lo, hi), _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
            _mm256_storeu_si256(q.as_mut_ptr().cast(), q8);
        }
        for (s, q) in out.sums.iter_mut().zip(out.q.chunks_exact(16)) { *s = q.iter().map(|&q| q as i16).sum(); }
    }
}

/// The activations of a few tokens, either signed (the expert's input) or not (between its matrices).
trait Flat: Copy + Sync {
    const SIGNED: bool;
    /// The bytes of a block, its scale, and the sums over 16.
    fn at(&self, block: usize) -> (*const u8, f32, &[i16; 16]);
}
impl Flat for &[Q8K] {
    const SIGNED: bool = true;
    #[inline(always)]
    fn at(&self, block: usize) -> (*const u8, f32, &[i16; 16]) { let b = &self[block]; (b.qs.as_ptr().cast(), b.d, &b.bs) }
}
impl Flat for &[Act] {
    const SIGNED: bool = false;
    #[inline(always)]
    fn at(&self, block: usize) -> (*const u8, f32, &[i16; 16]) { let b = &self[block]; (b.q.as_ptr(), b.d, &b.sums) }
}

/// Rows of a matrix times `N` tokens: `out[token * pitch + row]`.
#[inline(always)]
unsafe fn flat_n<D: Dec, X: Flat, const N: usize>(data: &[u8], stride: usize, blocks: usize, xs: &[X], scale: f32, out: &mut [f32], pitch: usize) {
    unsafe {
        let mut w = NO_WEIGHTS;
        for (r, row) in data.chunks_exact(stride).enumerate() {
            let mut acc = [_mm256_setzero_ps(); N];
            for (i, b) in row[..blocks * D::BYTES].chunks_exact(D::BYTES).enumerate() {
                _mm_prefetch::<_MM_HINT_T0>(b.as_ptr().wrapping_add(512).cast());
                _mm_prefetch::<_MM_HINT_T0>(b.as_ptr().wrapping_add(576).cast());
                D::block(b, &mut w);
                let x: [_; N] = std::array::from_fn(|u| xs[u].at(i));
                let mut sum = [_mm256_setzero_ps(); N];
                for j in 0..8 {
                    let v = _mm256_load_si256(w.w[j].as_ptr().cast());
                    let size = _mm256_abs_epi8(v);
                    let sc = if D::HALVES { _mm256_set_m128(_mm_set1_ps(w.sc[j][1]), _mm_set1_ps(w.sc[j][0])) } else { _mm256_set1_ps(w.sc[j][0]) };
                    for u in 0..N {
                        let q = _mm256_loadu_si256(x[u].0.add(32 * j).cast());
                        let zero = _mm256_setzero_si256();
                        let p = match (X::SIGNED, D::WIDE) {
                            (true, false) => dot::<false>(zero, size, _mm256_sign_epi8(q, v)),
                            (true, true) => dot::<true>(zero, size, _mm256_sign_epi8(q, v)),
                            (false, false) => dot::<false>(zero, q, v),
                            (false, true) => dot::<true>(zero, q, v),
                        };
                        sum[u] = _mm256_fmadd_ps(sc, _mm256_cvtepi32_ps(p), sum[u]);
                    }
                }
                if D::OFFSET {
                    for u in 0..N {
                        for h in 0..2 {
                            let sums = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(x[u].2.as_ptr().add(8 * h).cast())));
                            sum[u] = _mm256_fmadd_ps(sums, _mm256_loadu_ps(w.off.as_ptr().cast::<f32>().add(8 * h)), sum[u]);
                        }
                    }
                }
                for u in 0..N { acc[u] = _mm256_fmadd_ps(sum[u], _mm256_set1_ps(x[u].1), acc[u]); }
            }
            for u in 0..N { out[u * pitch + r] = scale * hsum(acc[u]); }
        }
    }
}

/// `ROWS` rows times tiles of eight tokens. `signed` inputs are stored with 128 added, which `bias` takes back.
#[inline(always)]
unsafe fn tiles4<D: Dec, const SIGNED: bool>(rows: &[u8], stride: usize, blocks: usize, tiles: &[Tile], out: &mut [[[f32; 8]; ROWS]]) {
    unsafe {
        let mut sums = [[_mm256_setzero_ps(); ROWS]; MAX_TOKENS / 8];
        let mut w = [NO_WEIGHTS; ROWS];
        let mut bias = [[[0i32; 2]; ROWS]; 8];
        for g in 0..blocks {
            for r in 0..ROWS {
                let b = &rows[r * stride + g * D::BYTES..][..D::BYTES];
                _mm_prefetch::<_MM_HINT_T0>(b.as_ptr().wrapping_add(256).cast());
                _mm_prefetch::<_MM_HINT_T0>(b.as_ptr().wrapping_add(320).cast());
                D::block(b, &mut w[r]);
                if !SIGNED { continue; }
                for j in 0..8 {
                    let s = dot::<false>(_mm256_setzero_si256(), _mm256_set1_epi8(1), _mm256_load_si256(w[r].w[j].as_ptr().cast()));
                    let s = _mm256_hadd_epi32(s, s);
                    let s = _mm256_hadd_epi32(s, s);
                    let lo = _mm_cvtsi128_si32(_mm256_castsi256_si128(s));
                    let hi = _mm_cvtsi128_si32(_mm256_extracti128_si256::<1>(s));
                    bias[j][r] = if D::HALVES { [-128 * lo, -128 * hi] } else { [-128 * (lo + hi); 2] };
                }
            }
            // Two tiles a pass keep eight sums in flight.
            macro_rules! pass { ($t:expr, $n:literal) => {{
                let x: [&Tile; $n] = std::array::from_fn(|i| &tiles[($t + i) * blocks + g]);
                let mut sum = [[_mm256_setzero_ps(); ROWS]; $n];
                for j in 0..8 {
                    for h in 0..1 + D::HALVES as usize {
                        let runs = if D::HALVES { 4 * h..4 * h + 4 } else { 0..8 };
                        let start: [_; ROWS] = std::array::from_fn(|r| if SIGNED { _mm256_set1_epi32(bias[j][r][h]) } else { _mm256_setzero_si256() });
                        let mut acc = [start; $n];
                        for k in runs {
                            let q: [_; $n] = std::array::from_fn(|i| _mm256_load_si256(x[i].q[j][k].as_ptr().cast()));
                            for r in 0..ROWS {
                                let v = _mm256_set1_epi32(w[r].w[j].as_ptr().cast::<i32>().add(k).read_unaligned());
                                for i in 0..$n { acc[i][r] = if D::WIDE { dot::<true>(acc[i][r], q[i], v) } else { dot::<false>(acc[i][r], q[i], v) }; }
                            }
                        }
                        for r in 0..ROWS {
                            let sc = _mm256_set1_ps(w[r].sc[j][h]);
                            for i in 0..$n { sum[i][r] = _mm256_fmadd_ps(sc, _mm256_cvtepi32_ps(acc[i][r]), sum[i][r]); }
                        }
                    }
                }
                if D::OFFSET {
                    for h in 0..16 {
                        for i in 0..$n {
                            let sums = _mm256_loadu_ps(x[i].sums[h].as_ptr());
                            for r in 0..ROWS { sum[i][r] = _mm256_fmadd_ps(_mm256_set1_ps(w[r].off[h / 2][h % 2]), sums, sum[i][r]); }
                        }
                    }
                }
                for i in 0..$n {
                    let d = _mm256_load_ps(x[i].d.as_ptr());
                    for r in 0..ROWS { sums[$t + i][r] = _mm256_fmadd_ps(sum[i][r], d, sums[$t + i][r]); }
                }
            }} }
            let mut t = 0;
            while t + 2 <= out.len() { pass!(t, 2); t += 2; }
            if t < out.len() { pass!(t, 1); }
        }
        for (out, sums) in out.iter_mut().zip(sums) {
            for (out, s) in out.iter_mut().zip(sums) { _mm256_storeu_ps(out.as_mut_ptr(), s); }
        }
    }
}

fn flat<X: Flat>(ty: GgmlType, data: &[u8], stride: usize, blocks: usize, xs: &[X], scale: f32, out: &mut [f32], pitch: usize) {
    assert!(data.len() / stride <= pitch && out.len() >= xs.len() * pitch && blocks * ty.row_bytes(256) <= stride);
    macro_rules! go { ($d:ty) => {
        // SAFETY: this module is only compiled for CPUs with its features, and the sizes were checked above.
        unsafe { match xs.len() {
            1 => flat_n::<$d, X, 1>(data, stride, blocks, xs, scale, out, pitch),
            2 => flat_n::<$d, X, 2>(data, stride, blocks, xs, scale, out, pitch),
            3 => flat_n::<$d, X, 3>(data, stride, blocks, xs, scale, out, pitch),
            4 => flat_n::<$d, X, 4>(data, stride, blocks, xs, scale, out, pitch),
            5 => flat_n::<$d, X, 5>(data, stride, blocks, xs, scale, out, pitch),
            n => unreachable!("{n} tokens"),
        } }
    } }
    by_format!(ty, go, unreachable!("{ty:?} experts"))
}

fn tiled<const SIGNED: bool>(ty: GgmlType, rows: &[u8], stride: usize, blocks: usize, tiles: &[Tile], out: &mut [[[f32; 8]; ROWS]]) {
    assert!(rows.len() == ROWS * stride && blocks * ty.row_bytes(256) <= stride && out.len() <= MAX_TOKENS / 8 && tiles.len() >= out.len() * blocks);
    // SAFETY: as in `flat`.
    macro_rules! go { ($d:ty) => { unsafe { tiles4::<$d, SIGNED>(rows, stride, blocks, tiles, out) } } }
    by_format!(ty, go, unreachable!("{ty:?} experts"))
}

/// One expert for any number of tokens (`inputs`, each of `lat` values): `out[token * lat..]`.
pub(crate) fn run(
    (up_ty, up, up_scale): (GgmlType, &[u8], f32), (down_ty, down, down_scale): (GgmlType, &[u8], f32),
    (lat, ff): (usize, usize), inputs: &[&[Q8K]], scratch: &mut Scratch, out: &mut [f32],
) {
    if inputs.len() > MAX_TOKENS {
        for (xs, out) in inputs.chunks(MAX_TOKENS).zip(out.chunks_mut(MAX_TOKENS * lat)) {
            run((up_ty, up, up_scale), (down_ty, down, down_scale), (lat, ff), xs, scratch, out);
        }
        return;
    }
    let (n, up_stride, down_stride) = (inputs.len(), up.len() / ff, down.len() / lat);
    let (lat_g, ff_g) = (lat / 256, ff / 256);
    assert!((1..=MAX_TOKENS).contains(&n) && lat % 256 == 0 && ff % 256 == 0 && out.len() == n * lat && inputs.iter().all(|x| x.len() >= lat_g));
    if n < from(up_ty).max(from(down_ty)) && let (Some(up_dot), Some(down_dot)) = (super::int_dot(up_ty), super::int_dot(down_ty)) {
        scratch.flat.resize(ff.max(scratch.flat.len()), 0.);
        for (x, y) in inputs.iter().zip(out.chunks_exact_mut(lat)) {
            let a = &mut scratch.flat[..ff];
            for (a, w) in a.iter_mut().zip(up.chunks_exact(up_stride)) { *a = up_scale * up_dot(w, x); }
            for a in a.chunks_exact_mut(8) {
                // SAFETY: eight values, and the module's CPU features.
                unsafe { _mm256_storeu_ps(a.as_mut_ptr(), activate8(_mm256_loadu_ps(a.as_ptr()))) };
            }
            let a = super::quantize_q8k(a);
            for (y, w) in y.iter_mut().zip(down.chunks_exact(down_stride)) { *y = down_scale * down_dot(w, &a); }
        }
        return;
    }
    if n <= MAX_FLAT {
        scratch.acts.resize((n * ff_g).max(scratch.acts.len()), NO_ACT);
        scratch.flat.resize((n * 256).max(scratch.flat.len()), 0.);
        for (g, w) in up.chunks_exact(256 * up_stride).enumerate() {
            flat(up_ty, w, up_stride, lat_g, inputs, up_scale, &mut scratch.flat, 256);
            for (u, a) in scratch.flat.chunks_exact(256).take(n).enumerate() {
                // SAFETY: as in `flat`.
                unsafe { activate_quant(a, &mut scratch.acts[u * ff_g + g]) };
            }
        }
        let xs: [&[Act]; MAX_FLAT] = std::array::from_fn(|u| if u < n { &scratch.acts[u * ff_g..][..ff_g] } else { &[] });
        flat(down_ty, down, down_stride, ff_g, &xs[..n], down_scale, out, lat);
        return;
    }
    let nt = n.div_ceil(8);
    scratch.up.resize((nt * lat_g).max(scratch.up.len()), NO_TILE);
    scratch.down.resize((nt * ff_g).max(scratch.down.len()), NO_TILE);
    scratch.strip.resize(nt.max(scratch.strip.len()), [[0.; 8]; 256]);
    for (xs, tiles) in inputs.chunks(8).zip(scratch.up.chunks_exact_mut(lat_g)) {
        for (g, tile) in tiles.iter_mut().enumerate() {
            (tile.d, tile.sums) = ([0.; 8], [[0.; 8]; 16]);
            for (u, x) in xs.iter().enumerate() {
                tile.d[u] = x[g].d;
                if offsets(up_ty) { for h in 0..16 { tile.sums[h][u] = x[g].bs[h] as f32; } }
                for (i, q) in x[g].qs.as_chunks::<4>().0.iter().enumerate() { tile.q[i / 8][i % 8][u] = q.map(|v| v as u8 ^ 0x80); }
            }
        }
    }
    let mut vals = [[[0f32; 8]; ROWS]; MAX_TOKENS / 8];
    for (g, w) in up.chunks_exact(256 * up_stride).enumerate() {
        // SAFETY: as in `flat`; the loads and stores are of arrays of eight values.
        unsafe {
            let mut top = [_mm256_setzero_ps(); MAX_TOKENS / 8];
            for (r0, w) in w.chunks_exact(ROWS * up_stride).enumerate() {
                tiled::<true>(up_ty, w, up_stride, lat_g, &scratch.up, &mut vals[..nt]);
                for t in 0..nt {
                    for r in 0..ROWS {
                        let a = activate8(_mm256_mul_ps(_mm256_loadu_ps(vals[t][r].as_ptr()), _mm256_set1_ps(up_scale)));
                        top[t] = _mm256_max_ps(top[t], a);
                        _mm256_storeu_ps(scratch.strip[t][r0 * ROWS + r].as_mut_ptr(), a);
                    }
                }
            }
            for t in 0..nt {
                let tile = &mut scratch.down[t * ff_g + g];
                let some = _mm256_cmp_ps::<_CMP_GT_OQ>(top[t], _mm256_setzero_ps());
                let inv = _mm256_and_ps(some, _mm256_div_ps(_mm256_set1_ps(255.), top[t]));
                _mm256_store_ps(tile.d.as_mut_ptr(), _mm256_div_ps(top[t], _mm256_set1_ps(255.)));
                for (i, v) in scratch.strip[t].as_chunks::<4>().0.iter().enumerate() {
                    let q = |b: usize| _mm256_min_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(v[b].as_ptr()), inv)), _mm256_set1_epi32(255));
                    let q = [q(0), q(1), q(2), q(3)];
                    if offsets(down_ty) {
                        if i % 4 == 0 { tile.sums[i / 4] = [0.; 8]; }
                        let sum = _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_add_epi32(q[0], q[1]), _mm256_add_epi32(q[2], q[3])));
                        let to = tile.sums[i / 4].as_mut_ptr();
                        _mm256_storeu_ps(to, _mm256_add_ps(_mm256_loadu_ps(to), sum));
                    }
                    let lo = _mm256_or_si256(q[0], _mm256_slli_epi32::<8>(q[1]));
                    let hi = _mm256_or_si256(_mm256_slli_epi32::<16>(q[2]), _mm256_slli_epi32::<24>(q[3]));
                    _mm256_storeu_si256(tile.q[i / 8][i % 8].as_mut_ptr().cast(), _mm256_or_si256(lo, hi));
                }
            }
        }
    }
    for (r0, w) in down.chunks_exact(ROWS * down_stride).enumerate() {
        tiled::<false>(down_ty, w, down_stride, ff_g, &scratch.down, &mut vals[..nt]);
        for (u, y) in out.chunks_exact_mut(lat).enumerate() {
            for r in 0..ROWS { y[r0 * ROWS + r] = down_scale * vals[u / 8][r][u % 8]; }
        }
    }
}

/// One token through several experts, their rows shared among the threads: `lat` values an expert. None where the
/// general integer dot is faster.
pub(crate) fn decode(up_ty: GgmlType, down_ty: GgmlType, x: &[f32], ff: usize, weights: &[(&[u8], f32, &[u8], f32)]) -> Option<Vec<f32>> {
    let lat = x.len();
    if from(up_ty).max(from(down_ty)) > 1 { return None; }
    let (up_stride, down_stride) = (up_ty.row_bytes(lat as u64), down_ty.row_bytes(ff as u64));
    if lat == 0 || ff == 0 || lat % 256 != 0 || ff % 256 != 0
        || weights.iter().any(|&(u, _, d, _)| u.len() != ff * up_stride || d.len() != lat * down_stride) { return None; }
    let input = super::quantize_q8k(x);
    let mut out = vec![0f32; weights.len() * lat];
    out.par_chunks_exact_mut(lat).zip(weights).for_each(|(y, &(up, us, down, ds))| {
        let hidden: Vec<Act> = up.par_chunks_exact(256 * up_stride).map(|w| {
            let (mut a, mut act) = ([0f32; 256], NO_ACT);
            flat(up_ty, w, up_stride, lat / 256, &[&input[..]], us, &mut a, 256);
            // SAFETY: as in `flat`.
            unsafe { activate_quant(&a, &mut act) };
            act
        }).collect();
        y.par_chunks_exact_mut(32).zip(down.par_chunks_exact(32 * down_stride))
            .for_each(|(y, w)| flat(down_ty, w, down_stride, ff / 256, &[&hidden[..]], ds, y, 32));
    });
    Some(out)
}

/// A matrix of random codes with sensible scales.
#[cfg(test)]
pub(crate) fn sample(ty: GgmlType, rows: usize, cols: usize) -> Vec<u8> {
    let mut seed = 7u64;
    let mut byte = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (seed >> 40) as u8 };
    let mut data: Vec<u8> = (0..rows * ty.row_bytes(cols as u64)).map(|_| byte()).collect();
    // Plain scales where random ones could be infinite or tiny.
    let half_at: &[usize] = match ty {
        GgmlType::Q2K => &[80, 82], GgmlType::Q3K => &[108], GgmlType::Q6K => &[208], GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q4_1 | GgmlType::Q5_1 => &[0, 2],
        GgmlType::TQ1_0 => &[52], GgmlType::TQ2_0 => &[64], GgmlType::PTQ1_0 => &[26], GgmlType::PTQ1R => &[32],
        GgmlType::MXFP4 | GgmlType::NVFP4 | GgmlType::IQ1M => &[], _ => &[0],
    };
    for b in data.chunks_exact_mut(ty.block_bytes()) {
        for &at in half_at { b[at..at + 2].copy_from_slice(&half::f16::from_f32(0.01 + at as f32 * 1e-4).to_le_bytes()); }
        match ty {
            GgmlType::MXFP4 => b[0] = 120,
            GgmlType::NVFP4 => b[..4].copy_from_slice(&[60, 65, 58, 70]),
            GgmlType::IQ1M => for (i, v) in [0x4, 0x1, 0xe, 0x1].into_iter().enumerate() { b[49 + 2 * i] = b[49 + 2 * i] & 15 | v << 4; },
            _ => {}
        }
    }
    data
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [GgmlType; 28] = [
        GgmlType::IQ2XXS, GgmlType::IQ2XS, GgmlType::IQ2S, GgmlType::IQ3XXS, GgmlType::IQ3S, GgmlType::IQ4XS, GgmlType::IQ4NL,
        GgmlType::MXFP4, GgmlType::NVFP4, GgmlType::Q2K, GgmlType::Q3K, GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K,
        GgmlType::Q8_0, GgmlType::Q4_0, GgmlType::Q4_1, GgmlType::Q5_0, GgmlType::Q5_1, GgmlType::Q1_0, GgmlType::Q2_0,
        GgmlType::PQ2_0, GgmlType::TQ1_0, GgmlType::TQ2_0, GgmlType::PTQ1_0, GgmlType::PTQ1R, GgmlType::IQ1S, GgmlType::IQ1M,
    ];

    /// Every decoder gives the weights of `dequant_row`, and both matrix products those of the plain sums.
    #[test]
    fn every_format_matches_its_reference() {
        let (cols, rows) = (512, 8);
        for ty in ALL {
            assert!(supports(ty));
            let stride = ty.row_bytes(cols as u64);
            let data = sample(ty, rows, cols);
            let mut plain = vec![0f32; rows * cols];
            for (y, b) in plain.chunks_exact_mut(cols).zip(data.chunks_exact(stride)) { crate::quant::dequant_row(ty, b, y); }
            macro_rules! decode { ($d:ty) => { for (b, want) in data.chunks_exact(stride).flat_map(|r| r.chunks_exact(<$d>::BYTES)).zip(plain.chunks_exact(256)) {
                let mut w = NO_WEIGHTS;
                // SAFETY: a whole block.
                unsafe { <$d>::block(b, &mut w) };
                for (i, want) in want.iter().enumerate() {
                    let (j, h) = (i / 32, i % 32 / 16);
                    let got = w.sc[j][h] * w.w[j][i % 32] as f32 + w.off[j][h];
                    assert!((got - want).abs() <= 1e-5 * want.abs().max(1e-2), "{ty:?} weight {i}: {got} {want}");
                }
            } } }
            by_format!(ty, decode, unreachable!());
            for n in [1, 3, 6, 17] {
                let x: Vec<Vec<f32>> = (0..n).map(|t| (0..cols).map(|i| ((i * 7 + t * 31) as f32 * 0.37).sin()).collect()).collect();
                let q: Vec<Vec<Q8K>> = x.iter().map(|x| super::super::quantize_q8k(x)).collect();
                let refs: Vec<&[Q8K]> = q.iter().map(Vec::as_slice).collect();
                let acts: Vec<Vec<Act>> = x.iter().map(|x| x.chunks_exact(256).map(|x| {
                    let (mut a, x) = (NO_ACT, x.iter().map(|v| 8. * v).collect::<Vec<_>>());
                    unsafe { activate_quant(&x, &mut a) };
                    a
                }).collect()).collect();
                let (mut signed, mut unsigned) = (vec![0f32; n * rows], vec![0f32; n * rows]);
                if n <= MAX_FLAT {
                    flat(ty, &data, stride, cols / 256, &refs, 1., &mut signed, rows);
                    flat(ty, &data, stride, cols / 256, &acts.iter().map(Vec::as_slice).collect::<Vec<_>>(), 1., &mut unsigned, rows);
                } else {
                    let tiles = |f: &dyn Fn(usize, usize, usize) -> (u8, f32, f32)| -> Vec<Tile> { (0..n.div_ceil(8) * 2).map(|k| {
                        let mut t = NO_TILE;
                        for u in 0..8 { for i in 0..256 {
                            let tok = k / 2 * 8 + u;
                            if tok >= n { continue; }
                            let (q, v, d) = f(tok, k % 2, i);
                            t.q[i / 32][i % 32 / 4][u][i % 4] = q;
                            t.sums[i / 16][u] += v;
                            t.d[u] = d;
                        } }
                        t
                    }).collect() };
                    let up = tiles(&|t, g, i| { let b = &q[t][g]; (b.qs[i] as u8 ^ 0x80, b.qs[i] as f32, b.d) });
                    let down = tiles(&|t, g, i| { let a = &acts[t][g]; (a.q[i], a.q[i] as f32, a.d) });
                    let mut vals = vec![[[0f32; 8]; ROWS]; n.div_ceil(8)];
                    for r0 in 0..rows / ROWS {
                        let w = &data[r0 * ROWS * stride..][..ROWS * stride];
                        for (tiles, out, sign) in [(&up, &mut signed, true), (&down, &mut unsigned, false)] {
                            if sign { tiled::<true>(ty, w, stride, 2, tiles, &mut vals) } else { tiled::<false>(ty, w, stride, 2, tiles, &mut vals) }
                            for t in 0..n { for r in 0..ROWS { out[t * rows + r0 * ROWS + r] = vals[t / 8][r][t % 8]; } }
                        }
                    }
                }
                for t in 0..n {
                    for (r, w) in plain.chunks_exact(cols).enumerate() {
                        let sum = |x: &dyn Fn(usize) -> f32| -> (f32, f32) { w.iter().enumerate().fold((0., 0.), |(a, b), (i, w)| (a + w * x(i), b + (w * x(i)).abs())) };
                        for (what, got, (want, size)) in [
                            ("signed", signed[t * rows + r], sum(&|i| q[t][i / 256].qs[i % 256] as f32 * q[t][i / 256].d)),
                            ("unsigned", unsigned[t * rows + r], sum(&|i| acts[t][i / 256].q[i % 256] as f32 * acts[t][i / 256].d)),
                        ] {
                            assert!((got - want).abs() <= 1e-4 * size.max(1e-3), "{ty:?} {what} n={n} token {t} row {r}: {got} {want}");
                        }
                    }
                }
            }
        }
    }

    /// The products without VNNI, at the largest values each kind may see.
    #[test]
    fn products_do_not_overflow() {
        unsafe {
            let sum = |v: __m256i| { let mut o = [0i32; 8]; _mm256_storeu_si256(o.as_mut_ptr().cast(), v); o[3] };
            let z = _mm256_setzero_si256();
            for s in [-64i8, 64, 1] { assert_eq!(sum(dot_avx2::<false>(z, _mm256_set1_epi8(-1), _mm256_set1_epi8(s))), 4 * 255 * s as i32); }
            for s in [-128i8, 127, -1] { assert_eq!(sum(dot_avx2::<true>(z, _mm256_set1_epi8(-1), _mm256_set1_epi8(s))), 4 * 255 * s as i32); }
        }
    }

    /// Time of an expert per number of tokens, on one thread, beside the general integer dot (`cargo test -- --ignored`).
    #[test]
    #[ignore]
    fn bench() {
        let (lat, ff) = (768, 4096);
        let x: Vec<f32> = (0..lat).map(|i| (i as f32 * 0.91).sin()).collect();
        let xq = super::super::quantize_q8k(&x);
        let aq = super::super::quantize_q8k(&(0..ff).map(|i| (i as f32 * 0.33).sin().abs()).collect::<Vec<_>>());
        for (u, d) in [(GgmlType::IQ3XXS, GgmlType::IQ2XS), (GgmlType::MXFP4, GgmlType::IQ2XXS)].into_iter().chain(ALL.map(|t| (t, t))) {
            let data = |ty: GgmlType, rows: usize, cols: usize| (0..rows * ty.row_bytes(cols as u64)).map(|i| (i * 37 + i / 251) as u8 & 0x3f).collect::<Vec<u8>>();
            let (up, down) = (data(u, ff, lat), data(d, lat, ff));
            let time = |f: &mut dyn FnMut()| { f(); let t = std::time::Instant::now(); for _ in 0..20 { f() } t.elapsed().as_secs_f64() * 5e4 };
            let old = time(&mut || for (ty, m, q, rows) in [(u, &up, &xq, ff), (d, &down, &aq, lat)] {
                let dot = super::super::int_dot(ty).unwrap();
                for r in m.chunks_exact(m.len() / rows) { std::hint::black_box(dot(r, q)); }
            });
            eprint!("{u:?} {d:?}: a token by itself {old:.0} us;");
            let mut scratch = Scratch::default();
            for n in [1, 2, 3, 4, 8, 15, 16, 32] {
                let (xs, mut out) = (vec![&xq[..]; n], vec![0.; n * lat]);
                let us = time(&mut || run((u, &up, 1.), (d, &down, 1.), (lat, ff), &xs, &mut scratch, &mut out));
                eprint!(" {n}: {us:.0}");
            }
            eprintln!();
        }
    }
}
