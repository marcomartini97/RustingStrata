//! Fast CPU routed-expert path: activations quantized to Q8_K blocks, integer dot products per weight type
//! (ported from llama.cpp `ggml_vec_dot_*_q8_K_generic`, MIT License, ggml authors). Types without an integer
//! kernel fall back to f32 dequantization.

use crate::models::qwen::host::Model;
use crate::cpu::ops;
use crate::quant::{GgmlType, tables::*};
use crate::files::weights::Tensor;
use half::f16;
use rayon::prelude::*;

#[cfg(target_feature = "avx2")]
pub(crate) mod packed;
// Without AVX-512 VNNI the fused kernels are compiled out and their helpers have no callers.
#[cfg_attr(not(all(target_feature = "avx512f", target_feature = "avx512bw", target_feature = "avx512vnni")), allow(dead_code))]
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
pub(crate) mod mxfp4;
#[cfg_attr(not(all(target_feature = "avx512f", target_feature = "avx512bw", target_feature = "avx512vnni")), allow(dead_code))]
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
pub(crate) mod iq_moe;
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c"))]
pub(crate) mod fused;

/// `bs` holds the sums of the 16 groups of 16 `qs`, for the min terms of Q2_K and Q4_K.
#[derive(Clone)]
/// On AVX2 align the activation loads and use the padding for the eight sums of 32
/// that the interleaved Q4_K kernel needs on every output tile.
#[cfg_attr(target_feature = "avx2", repr(C, align(32)))]
pub struct Q8K {
    qs: [i8; 256],
    bs: [i16; 16],
    d: f32,
    #[cfg(target_feature = "avx2")]
    pairs: [i32; 4],
}

impl Q8K {
    const ZERO: Self = Self {
        d: 0.0, qs: [0; 256], bs: [0; 16],
        #[cfg(target_feature = "avx2")] pairs: [0; 4],
    };
}

/// Signs of IQ2/IQ3 sub-blocks as ±1 bytes, indexed by the 7-bit sign field.
static SIGNS: [[i8; 8]; 128] = {
    let mut t = [[1i8; 8]; 128];
    let mut i = 0;
    while i < 128 {
        let mut j = 0;
        while j < 8 { if KSIGNS_IQ2XS[i] & (1 << j) != 0 { t[i][j] = -1; } j += 1; }
        i += 1;
    }
    t
};

/// Quantizes `x` in blocks of 256; a short last block is zero-padded (Q2_0 rows can hold 64 * k values).
pub fn quantize_q8k(x: &[f32]) -> Vec<Q8K> {
    x.chunks(256).map(quantize_q8k_block).collect()
}

pub(crate) fn quantize_q8k_block(b: &[f32]) -> Q8K {
    let mut pad;
    let b: &[f32; 256] = if let Ok(block) = b.try_into() { block } else {
        pad = [0.0; 256];
        pad[..b.len()].copy_from_slice(b);
        &pad
    };
    // The first value of largest magnitude.
    #[cfg(target_feature = "avx2")]
    let max = avx2::signed_peak(b);
    #[cfg(not(target_feature = "avx2"))]
    let max = {
        let amax = b.iter().fold(0f32, |m, &v| m.max(v.abs()));
        if amax == 0.0 { 0.0 } else { *b.iter().find(|v| v.abs() == amax).unwrap() }
    };
    if max == 0.0 { return Q8K::ZERO; }
    let is = -127.0 / max;
    let mut qs = [0i8; 256];
    #[cfg(target_feature = "avx2")]
    avx2::quant_block(is, b, &mut qs);
    #[cfg(not(target_feature = "avx2"))]
    for (q, &v) in qs.iter_mut().zip(b) { *q = ((is * v).round_ties_even() as i32).min(127) as i8; }
    #[cfg(target_feature = "avx2")]
    let bs = avx2::group_sums(&qs);
    #[cfg(not(target_feature = "avx2"))]
    let bs = std::array::from_fn(|i| qs[i * 16..i * 16 + 16].iter().map(|&v| v as i16).sum());
    #[cfg(target_feature = "avx2")]
    let pairs = std::array::from_fn(|q| {
        let [a, b, c, d] = bs.as_chunks::<4>().0[q];
        (a + b) as u16 as i32 | ((c + d) as i32) << 16
    });
    Q8K { d: 1.0 / is, qs, bs, #[cfg(target_feature = "avx2")] pairs }
}

fn d16(b: &[u8]) -> f32 { f16::from_le_bytes([b[0], b[1]]).to_f32() }

#[inline]
#[cfg(any(test, not(target_feature = "avx2")))]
fn dot8(g: [u8; 8], s: &[i8; 8], q: &[i8]) -> i32 {
    (0..8).map(|j| g[j] as i32 * s[j] as i32 * q[j] as i32).sum()
}

#[cfg(any(test, not(target_feature = "avx2")))]
fn dot_iq2xs(row: &[u8], xq: &[Q8K]) -> f32 {
    let mut sumf = 0.0;
    for (b, y) in row.chunks_exact(74).zip(xq) {
        let sc = &b[66..74];
        let mut bsum = 0i32;
        for ib in 0..8 {
            let mut s = [0i32; 2];
            for l in 0..4 {
                let o = 2 + 2 * (4 * ib + l);
                let q = u16::from_le_bytes([b[o], b[o + 1]]);
                s[l / 2] += dot8(IQ2XS_GRID[(q & 511) as usize].to_le_bytes(), &SIGNS[(q >> 9) as usize], &y.qs[32 * ib + 8 * l..]);
            }
            bsum += s[0] * (2 * (sc[ib] & 0xF) as i32 + 1) + s[1] * (2 * (sc[ib] >> 4) as i32 + 1);
        }
        sumf += d16(b) * y.d * bsum as f32;
    }
    0.125 * sumf
}

#[cfg(any(test, not(target_feature = "avx2")))]
fn dot_iq2xxs(row: &[u8], xq: &[Q8K]) -> f32 {
    let mut sumf = 0.0;
    for (b, y) in row.chunks_exact(66).zip(xq) {
        let mut bsum = 0i32;
        for ib in 0..8 {
            let aux = u32::from_le_bytes(b[6 + 8 * ib..10 + 8 * ib].try_into().unwrap());
            let s: i32 = (0..4).map(|l| dot8(IQ2XXS_GRID[b[2 + 8 * ib + l] as usize].to_le_bytes(), &SIGNS[((aux >> (7 * l)) & 127) as usize], &y.qs[32 * ib + 8 * l..])).sum();
            bsum += s * (2 * (aux >> 28) as i32 + 1);
        }
        sumf += d16(b) * y.d * bsum as f32;
    }
    0.125 * sumf
}

#[cfg(any(test, not(target_feature = "avx2")))]
fn dot_iq2s(row: &[u8], xq: &[Q8K]) -> f32 {
    let mut sumf = 0.0;
    for (b, y) in row.chunks_exact(82).zip(xq) {
        let (qs, signs, qh, sc) = (&b[2..34], &b[34..66], &b[66..74], &b[74..82]);
        let mut bsum = 0i32;
        for ib in 0..8 {
            let s: [i32; 2] = std::array::from_fn(|h| (2 * h..2 * h + 2).map(|l| {
                let g = IQ2S_GRID[qs[4 * ib + l] as usize | ((qh[ib] as usize) << (8 - 2 * l) & 0x300)].to_le_bytes();
                let sg: [i8; 8] = std::array::from_fn(|j| 1 - 2 * (signs[4 * ib + l] >> j & 1) as i8);
                dot8(g, &sg, &y.qs[32 * ib + 8 * l..])
            }).sum());
            bsum += s[0] * (2 * (sc[ib] & 0xF) as i32 + 1) + s[1] * (2 * (sc[ib] >> 4) as i32 + 1);
        }
        sumf += d16(b) * y.d * bsum as f32;
    }
    0.125 * sumf
}

/// Dot of 8 IQ1 grid values (-1, 0, 1) with `q`.
#[cfg(any(test, not(target_feature = "avx2")))]
fn dot1(g: u64, q: &[i8]) -> i32 { g.to_le_bytes().iter().zip(&q[..8]).map(|(&a, &b)| a as i8 as i32 * b as i32).sum() }

#[cfg(any(test, not(target_feature = "avx2")))]
fn dot_iq1s(row: &[u8], xq: &[Q8K]) -> f32 {
    let mut sumf = 0.0;
    for (b, y) in row.chunks_exact(50).zip(xq) {
        let (mut s, mut s1) = (0i32, 0i32);
        for ib in 0..8 {
            let qh = u16::from_le_bytes([b[34 + 2 * ib], b[35 + 2 * ib]]) as usize;
            let ls = 2 * ((qh >> 12) & 7) as i32 + 1;
            s += ls * (0..4).map(|l| dot1(IQ1S_GRID[b[2 + 4 * ib + l] as usize | ((qh >> (3 * l)) & 7) << 8], &y.qs[32 * ib + 8 * l..])).sum::<i32>();
            s1 += ls * if qh & 0x8000 != 0 { -1 } else { 1 } * (y.bs[2 * ib] + y.bs[2 * ib + 1]) as i32;
        }
        sumf += d16(b) * y.d * (s as f32 + 0.125 * s1 as f32);
    }
    sumf
}

/// IQ1_M block scale: the top 4 bits of the four scale words.
fn iq1m_d(b: &[u8]) -> f32 {
    let sc = |i: usize| u16::from_le_bytes([b[48 + 2 * i], b[49 + 2 * i]]);
    f16::from_bits((sc(0) >> 12) | ((sc(1) >> 8) & 0xF0) | ((sc(2) >> 4) & 0xF00) | (sc(3) & 0xF000)).to_f32()
}

/// Scale of values 16 * (2 * ib + h)..+16 of an IQ1_M block.
#[cfg(any(test, not(target_feature = "avx2")))]
fn iq1m_ls(b: &[u8], ib: usize, h: usize) -> i32 {
    2 * ((u16::from_le_bytes([b[48 + ib / 2 * 2], b[49 + ib / 2 * 2]]) >> (6 * (ib % 2) + 3 * h)) & 7) as i32 + 1
}

#[cfg(any(test, not(target_feature = "avx2")))]
fn dot_iq1m(row: &[u8], xq: &[Q8K]) -> f32 {
    let mut sumf = 0.0;
    for (b, y) in row.chunks_exact(56).zip(xq) {
        let (mut s1, mut s2) = (0i32, 0i32);
        for ib in 0..8 {
            for l in 0..4 {
                let qh = b[32 + 2 * ib + l / 2] as usize >> (4 * (l % 2));
                let q = &y.qs[32 * ib + 8 * l..32 * ib + 8 * l + 8];
                let ls = iq1m_ls(b, ib, l / 2);
                s1 += ls * dot1(IQ1S_GRID[b[4 * ib + l] as usize | (qh & 7) << 8], q);
                s2 += ls * if qh & 8 != 0 { -1 } else { 1 } * q.iter().map(|&v| v as i32).sum::<i32>();
            }
        }
        sumf += iq1m_d(b) * y.d * (s1 as f32 + 0.125 * s2 as f32);
    }
    sumf
}

#[cfg(any(test, not(target_feature = "avx2")))]
fn dot_iq3xxs(row: &[u8], xq: &[Q8K]) -> f32 {
    let mut sumf = 0.0;
    for (b, y) in row.chunks_exact(98).zip(xq) {
        let (qs, gas) = (&b[2..66], &b[66..98]);
        let mut bsum = 0i32;
        for ib in 0..8 {
            let aux = u32::from_le_bytes(gas[4 * ib..4 * ib + 4].try_into().unwrap());
            let mut s = 0i32;
            for l in 0..4 {
                let g1 = IQ3XXS_GRID[qs[8 * ib + 2 * l] as usize].to_le_bytes();
                let g2 = IQ3XXS_GRID[qs[8 * ib + 2 * l + 1] as usize].to_le_bytes();
                let g = [g1[0], g1[1], g1[2], g1[3], g2[0], g2[1], g2[2], g2[3]];
                s += dot8(g, &SIGNS[((aux >> (7 * l)) & 127) as usize], &y.qs[32 * ib + 8 * l..]);
            }
            bsum += s * (2 * (aux >> 28) as i32 + 1);
        }
        sumf += d16(b) * y.d * bsum as f32;
    }
    0.25 * sumf
}

#[cfg(any(test, not(target_feature = "avx2")))]
fn dot_iq3s(row: &[u8], xq: &[Q8K]) -> f32 {
    let mut sumf = 0.0;
    for (b, y) in row.chunks_exact(110).zip(xq) {
        let (qs, qh, signs, sc) = (&b[2..66], &b[66..74], &b[74..106], &b[106..110]);
        let mut bsum = 0i32;
        for ib in 0..8 {
            let mut s = 0i32;
            for l in 0..4 {
                let g = |k: usize, sh: usize| IQ3S_GRID[(qs[8 * ib + 2 * l + k] as usize) | ((qh[ib] as usize) << sh & 256)].to_le_bytes();
                let (g1, g2) = (g(0, 8 - 2 * l), g(1, 7 - 2 * l));
                let g = [g1[0], g1[1], g1[2], g1[3], g2[0], g2[1], g2[2], g2[3]];
                let sg: [i8; 8] = std::array::from_fn(|j| if signs[4 * ib + l] >> j & 1 != 0 { -1 } else { 1 });
                s += dot8(g, &sg, &y.qs[32 * ib + 8 * l..]);
            }
            bsum += s * (2 * (sc[ib / 2] >> (4 * (ib % 2)) & 0xF) as i32 + 1);
        }
        sumf += d16(b) * y.d * bsum as f32;
    }
    sumf
}

#[cfg(any(test, not(target_feature = "avx2")))]
fn dot_iq4xs(row: &[u8], xq: &[Q8K]) -> f32 {
    let mut sumf = 0.0;
    for (b, y) in row.chunks_exact(136).zip(xq) {
        let dd = d16(b) * y.d;
        let sh = u16::from_le_bytes([b[2], b[3]]);
        let (sl, qs) = (&b[4..8], &b[8..136]);
        for ib in 0..8 {
            let ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) as i32 | ((((sh >> (2 * ib)) & 3) as i32) << 4);
            let q8 = &y.qs[32 * ib..32 * ib + 32];
            let s: i32 = (0..16).map(|j| {
                let q = qs[16 * ib + j];
                q8[j] as i32 * KVALUES_IQ4NL[(q & 0xF) as usize] as i32 + q8[j + 16] as i32 * KVALUES_IQ4NL[(q >> 4) as usize] as i32
            }).sum();
            sumf += dd * (ls - 32) as f32 * s as f32;
        }
    }
    sumf
}

/// IQ4_NL: 32 values d * KVALUES_IQ4NL[q] per block, eight blocks per Q8_K block.
#[cfg(any(test, not(target_feature = "avx2")))]
fn dot_iq4nl(row: &[u8], xq: &[Q8K]) -> f32 {
    row.chunks_exact(18).enumerate().map(|(i, b)| {
        let (y, o) = (&xq[i / 8], i % 8 * 32);
        let s: i32 = (0..16).map(|j| {
            let q = b[2 + j];
            KVALUES_IQ4NL[(q & 0xF) as usize] as i32 * y.qs[o + j] as i32 + KVALUES_IQ4NL[(q >> 4) as usize] as i32 * y.qs[o + j + 16] as i32
        }).sum();
        d16(b) * y.d * s as f32
    }).sum()
}

/// NVFP4: 64 values per block in four sub-blocks of 16, each with its own UE4M3 scale; four blocks per Q8_K block.
#[cfg(any(test, not(target_feature = "avx2")))]
fn dot_nvfp4(row: &[u8], xq: &[Q8K]) -> f32 {
    row.chunks_exact(36).enumerate().map(|(i, b)| {
        let (y, o) = (&xq[i / 4], i % 4 * 64);
        (0..4).map(|s| {
            let q8 = &y.qs[o + 16 * s..];
            let v: i32 = (0..8).map(|j| {
                let q = b[4 + 8 * s + j];
                crate::quant::KVALUES_FP4[(q & 0xF) as usize] as i32 * q8[j] as i32 + crate::quant::KVALUES_FP4[(q >> 4) as usize] as i32 * q8[j + 8] as i32
            }).sum();
            crate::quant::ue4m3(b[s]) * y.d * v as f32
        }).sum::<f32>()
    }).sum()
}

/// Sum over the 16 groups of 16 of `sc(group) * (a · q)`, written so the compiler vectorizes it.
#[inline(always)]
#[cfg(any(test, not(target_feature = "avx2")))]
fn grouped(a: &[i8; 256], q: &[i8; 256], sc: impl Fn(usize) -> i32) -> i32 {
    (0..16).map(|j| sc(j) * (16 * j..16 * j + 16).map(|i| a[i] as i32 * q[i] as i32).sum::<i32>()).sum()
}

#[cfg(any(test, not(target_feature = "avx2")))]
fn dot_q2k(row: &[u8], xq: &[Q8K]) -> f32 {
    let mut sumf = 0.0;
    for (b, y) in row.chunks_exact(84).zip(xq) {
        let sc = &b[0..16];
        let mut a = [0i8; 256];
        for i in 0..256 { a[i] = (b[16 + 32 * (i / 128) + i % 32] >> (2 * (i / 32 % 4)) & 3) as i8; }
        let s = grouped(&a, &y.qs, |j| (sc[j] & 0xF) as i32);
        let m: i32 = (0..16).map(|j| (sc[j] >> 4) as i32 * y.bs[j] as i32).sum();
        sumf += y.d * d16(&b[80..]) * s as f32 - y.d * d16(&b[82..]) * m as f32;
    }
    sumf
}

#[cfg(any(test, not(target_feature = "avx2")))]
fn dot_q3k(row: &[u8], xq: &[Q8K]) -> f32 {
    let mut sumf = 0.0;
    for (b, y) in row.chunks_exact(110).zip(xq) {
        let (hm, sc) = (&b[0..32], crate::quant::q3k_scales(b));
        let mut a = [0i8; 256];
        for i in 0..256 {
            let k = i / 32 % 4 + 4 * (i / 128);
            a[i] = (b[32 + 32 * (i / 128) + i % 32] >> (2 * (k % 4)) & 3) as i8 - if hm[i % 32] >> k & 1 != 0 { 0 } else { 4 };
        }
        sumf += d16(&b[108..]) * y.d * grouped(&a, &y.qs, |j| sc[j] as i32 - 32) as f32;
    }
    sumf
}

/// Q2_0: 64 values (q - 1) * d with q in 0..4, four to a byte; four blocks per Q8_K block.
#[cfg(any(test, not(target_feature = "avx2")))]
fn dot_q2_0(row: &[u8], xq: &[Q8K]) -> f32 {
    row.chunks_exact(18).enumerate().map(|(i, b)| {
        let (y, o) = (&xq[i / 4], i % 4 * 64);
        let s: i32 = (0..64).map(|j| (b[2 + j / 4] >> (2 * (j % 4)) & 3) as i32 * y.qs[o + j] as i32).sum();
        let m: i32 = y.bs[o / 16..o / 16 + 4].iter().map(|&v| v as i32).sum();
        d16(b) * y.d * (s - m) as f32
    }).sum()
}

/// TQ1_0: five base-3 trits per byte in qs, four in qh; values -1, 0, 1 times d.
#[cfg(any(test, not(target_feature = "avx2")))]
fn dot_tq1_0(row: &[u8], xq: &[Q8K]) -> f32 {
    let mut sumf = 0.0;
    for (b, y) in row.chunks_exact(54).zip(xq) {
        let trit = |v: u8, n: usize| { const POW3: [u8; 5] = [1, 3, 9, 27, 81]; ((v.wrapping_mul(POW3[n]) as u16 * 3) >> 8) as i32 - 1 };
        let mut s = 0i32;
        for n in 0..5 { for m in 0..32 { s += trit(b[m], n) * y.qs[32 * n + m] as i32; } }
        for n in 0..5 { for m in 0..16 { s += trit(b[32 + m], n) * y.qs[160 + 16 * n + m] as i32; } }
        for n in 0..4 { for j in 0..4 { s += trit(b[48 + j], n) * y.qs[240 + 4 * n + j] as i32; } }
        sumf += d16(&b[52..]) * y.d * s as f32;
    }
    sumf
}

type AffineDot<const N: usize> = fn(&[u8], [&[Q8K]; N]) -> [f32; N];

/// Layout metadata selects the coefficient group width. Each decoder writes signed
/// integer codes and one scale and offset per group, without requantizing the weights.
macro_rules! affine_layouts {
    ($uniform:ident, $grouped:ident, $ty:expr) => {
        match $ty {
            GgmlType::PTQ1_0 => $uniform!(PTQ1_0, unpack_ptq1_0),
            GgmlType::PTQ1R => $uniform!(PTQ1R, unpack_ptq1r),
            GgmlType::TQ2_0 => $uniform!(TQ2_0, unpack_tq2_0),
            GgmlType::Q1_0 => $grouped!(Q1_0, 128, unpack_q1_0),
            GgmlType::PQ2_0 => $grouped!(PQ2_0, 128, unpack_q2_0),
            GgmlType::Q8_1 => $grouped!(Q8_1, 32, unpack_q8_1),
            GgmlType::Q8K => $grouped!(Q8K, 256, unpack_q8k),
            GgmlType::MXFP4 => $grouped!(MXFP4, 32, unpack_mxfp4),
            GgmlType::TQ1_0 => $grouped!(TQ1_0, 256, unpack_tq1_0),
            GgmlType::Q2_0 => $grouped!(Q2_0, 64, unpack_q2_0),
            GgmlType::Q2K => $grouped!(Q2K, 16, unpack_q2k),
            GgmlType::Q3K => $grouped!(Q3K, 16, unpack_q3k),
            GgmlType::Q4_0 => $grouped!(Q4_0, 32, unpack_q4_0),
            GgmlType::Q4_1 => $grouped!(Q4_1, 32, unpack_q4_1),
            GgmlType::Q4K => $grouped!(Q4K, 32, unpack_q4k),
            GgmlType::Q5_0 => $grouped!(Q5_0, 32, unpack_q5_0),
            GgmlType::Q5_1 => $grouped!(Q5_1, 32, unpack_q5_1),
            GgmlType::Q5K => $grouped!(Q5K, 32, unpack_q5k),
            GgmlType::Q6K => $grouped!(Q6K, 16, unpack_q6k),
            GgmlType::Q8_0 => $grouped!(Q8_0, 32, unpack_q8_0),
            GgmlType::IQ1S => $grouped!(IQ1S, 32, unpack_iq1s),
            GgmlType::IQ1M => $grouped!(IQ1M, 8, unpack_iq1m),
            GgmlType::IQ2XXS => $grouped!(IQ2XXS, 32, unpack_iq2xxs),
            GgmlType::IQ2XS => $grouped!(IQ2XS, 16, unpack_iq2xs),
            GgmlType::IQ2S => $grouped!(IQ2S, 16, unpack_iq2s),
            GgmlType::IQ3XXS => $grouped!(IQ3XXS, 32, unpack_iq3xxs),
            GgmlType::IQ3S => $grouped!(IQ3S, 32, unpack_iq3s),
            GgmlType::IQ4NL => $grouped!(IQ4NL, 32, unpack_iq4nl),
            GgmlType::IQ4XS => $grouped!(IQ4XS, 32, unpack_iq4xs),
            GgmlType::NVFP4 => $grouped!(NVFP4, 16, unpack_nvfp4),
            _ => None,
        }
    };
}

pub(crate) fn affine_block_elems(ty: GgmlType) -> Option<usize> {
    if !shared_int_by_default(ty) && !prefer_shared_int() {
        return None;
    }
    macro_rules! size {
        ($kind:ident, $($args:tt)*) => { Some(GgmlType::$kind.block_elems()) };
    }
    affine_layouts!(size, size, ty)
}

fn affine_dot1<const SIMD: bool>(ty: GgmlType) -> Option<fn(&[u8], &[Q8K]) -> f32> {
    #[cfg(target_feature = "avx2")]
    if SIMD && ty == GgmlType::MXFP4 { return Some(|row, x| avx2::dotn_mxfp4(row, [x])[0]); }
    macro_rules! uniform {
        ($kind:ident, $unpack:ident) => {
            Some(|row, x| affine_dot::<1, { GgmlType::$kind.block_bytes() }, { GgmlType::$kind.block_elems() }, SIMD>(row, [x], crate::quant::$unpack)[0])
        };
    }
    macro_rules! grouped {
        ($kind:ident, $group:literal, $unpack:ident) => {
            Some(|row, x| grouped_affine_dot::<1, { GgmlType::$kind.block_bytes() }, { GgmlType::$kind.block_elems() }, $group, SIMD>(
                row, [x], |b, codes, coeff| crate::quant::$unpack(b, |i, q, d, m| {
                    codes[i] = q;
                    if i % $group == 0 { coeff[i / $group] = (d, m); }
                    debug_assert_eq!(coeff[i / $group].0.to_bits(), d.to_bits());
                    debug_assert_eq!(coeff[i / $group].1.to_bits(), m.to_bits());
                }),
            )[0])
        };
    }
    affine_layouts!(uniform, grouped, ty)
}

fn affine_kernel<const N: usize, const SIMD: bool>(ty: GgmlType) -> Option<AffineDot<N>> {
    #[cfg(target_feature = "avx2")]
    if SIMD && ty == GgmlType::MXFP4 { return Some(avx2::dotn_mxfp4); }
    macro_rules! uniform {
        ($kind:ident, $unpack:ident) => {
            Some(|row, xs| affine_dot::<N, { GgmlType::$kind.block_bytes() }, { GgmlType::$kind.block_elems() }, SIMD>(row, xs, crate::quant::$unpack))
        };
    }
    macro_rules! grouped {
        ($kind:ident, $group:literal, $unpack:ident) => {
            Some(|row, xs| grouped_affine_dot::<N, { GgmlType::$kind.block_bytes() }, { GgmlType::$kind.block_elems() }, $group, SIMD>(
                row, xs, |b, codes, coeff| crate::quant::$unpack(b, |i, q, d, m| {
                    codes[i] = q;
                    if i % $group == 0 { coeff[i / $group] = (d, m); }
                    debug_assert_eq!(coeff[i / $group].0.to_bits(), d.to_bits());
                    debug_assert_eq!(coeff[i / $group].1.to_bits(), m.to_bits());
                }),
            ))
        };
    }
    affine_layouts!(uniform, grouped, ty)
}

#[inline(always)]
fn grouped_affine_dot<const N: usize, const BYTES: usize, const ELEMS: usize, const GROUP: usize, const SIMD: bool>(
    row: &[u8], xs: [&[Q8K]; N], unpack: impl Fn(&[u8], &mut [i16; ELEMS], &mut [(f32, f32); 32]),
) -> [f32; N] {
    const { assert!(ELEMS > 0 && 256 % ELEMS == 0 && ELEMS % GROUP == 0 && GROUP >= 8); }
    let mut out = [0.0; N];
    let mut codes = [0; ELEMS];
    let mut coeff = [(0.0, 0.0); 32];
    for (i, block) in row.chunks_exact(BYTES).enumerate() {
        unpack(block, &mut codes, &mut coeff);
        let start = i % (256 / ELEMS) * ELEMS;
        for (sum, x) in out.iter_mut().zip(xs) {
            let x = &x[i / (256 / ELEMS)];
            let mut block_sum = 0.0;
            for (g, (w, &(scale, offset))) in codes.chunks_exact(GROUP).zip(&coeff).enumerate() {
                let first = start + g * GROUP;
                let q = &x.qs[first..first + GROUP];
                #[cfg(target_feature = "avx2")]
                let dot = if SIMD { avx2::signed_codes_dot(w, q) } else { signed_codes_dot(w, q) };
                #[cfg(not(target_feature = "avx2"))]
                let dot = signed_codes_dot(w, q);
                let bias = if offset == 0.0 {
                    0.0
                } else {
                    let sum: i32 = if GROUP % 16 == 0 {
                        x.bs[first / 16..(first + GROUP) / 16].iter().map(|&v| v as i32).sum()
                    } else {
                        q.iter().map(|&v| v as i32).sum()
                    };
                    offset * sum as f32
                };
                block_sum += scale * dot as f32 + bias;
            }
            *sum += x.d * block_sum;
        }
    }
    out
}

#[inline(always)]
fn signed_codes_dot(w: &[i16], q: &[i8]) -> i32 {
    w.iter().zip(q).map(|(&w, &q)| w as i32 * q as i32).sum()
}

#[inline(always)]
fn affine_dot<const N: usize, const BYTES: usize, const ELEMS: usize, const SIMD: bool>(
    row: &[u8], xs: [&[Q8K]; N], unpack: impl Fn(&[u8], &mut [u8; ELEMS]) -> (f32, f32),
) -> [f32; N] {
    const { assert!(ELEMS > 0 && 256 % ELEMS == 0 && ELEMS % 16 == 0); }
    let mut out = [0.0; N];
    let mut codes = [0; ELEMS];
    for (i, block) in row.chunks_exact(BYTES).enumerate() {
        let (scale, offset) = unpack(block, &mut codes);
        let start = i % (256 / ELEMS) * ELEMS;
        for (sum, x) in out.iter_mut().zip(xs) {
            let x = &x[i / (256 / ELEMS)];
            let q: &[i8; ELEMS] = x.qs[start..start + ELEMS].try_into().unwrap();
            let dot = affine_codes_dot::<ELEMS, SIMD>(&codes, q);
            let bias_sum: i32 = x.bs[start / 16..(start + ELEMS) / 16].iter().map(|&v| v as i32).sum();
            *sum += x.d * (scale * dot as f32 + offset * bias_sum as f32);
        }
    }
    out
}

#[inline(always)]
fn affine_codes_dot<const N: usize, const SIMD: bool>(codes: &[u8; N], q: &[i8; N]) -> i32 {
    #[cfg(target_feature = "avx2")]
    if SIMD && N % 32 == 0 { return avx2::affine_codes_dot(codes, q); }

    let mut sums = [0i32; 16];
    for (codes, q) in codes.chunks_exact(16).zip(q.chunks_exact(16)) {
        for i in 0..16 { sums[i] += codes[i] as i32 * q[i] as i32; }
    }
    sums.iter().sum()
}

/// Q4_0 (`T` = 2, 18 bytes), Q4_1 (3, 20), Q5_0 (6, 22), Q5_1 (7, 24): block bytes, offset of the 32 high bits
/// (0 = none) and of the 16 bytes of nibbles.
const fn q4_layout(t: u8) -> (usize, usize, usize) { match t { 2 => (18, 0, 2), 3 => (20, 0, 4), 6 => (22, 2, 6), _ => (24, 4, 8) } }
/// The block's m in value = d * q + m (q the unsigned 4- or 5-bit code): its own for Q4_1 / Q5_1, -8 d or -16 d for
/// Q4_0 / Q5_0.
fn q4_min(t: u8, b: &[u8]) -> f32 { match t { 3 | 7 => d16(&b[2..]), 2 => -8.0 * d16(b), _ => -16.0 * d16(b) } }

/// Q4_0, Q4_1, Q5_0, Q5_1 (`q4_layout`): 32 values d * q + m per block, eight blocks per Q8_K block.
#[cfg(any(test, not(target_feature = "avx2")))]
fn dot_q4<const T: u8>(row: &[u8], xq: &[Q8K]) -> f32 {
    let (bb, oh, oq) = q4_layout(T);
    row.chunks_exact(bb).enumerate().map(|(i, b)| {
        let (y, o) = (&xq[i / 8], i % 8 * 32);
        let (qh, qs) = if oh > 0 { (u32::from_le_bytes(b[oh..oh + 4].try_into().unwrap()), &b[oq..oq + 16]) } else { (0, &b[oq..oq + 16]) };
        let s: i32 = (0..16).map(|j| {
            let (l, h) = ((qs[j] & 0xF) as i32 | ((qh >> j) & 1) as i32 * 16, (qs[j] >> 4) as i32 | ((qh >> (j + 16)) & 1) as i32 * 16);
            l * y.qs[o + j] as i32 + h * y.qs[o + j + 16] as i32
        }).sum();
        y.d * (d16(b) * s as f32 + q4_min(T, b) * (y.bs[o / 16] as i32 + y.bs[o / 16 + 1] as i32) as f32)
    }).sum()
}

/// Q8_0: 32 values d * q per block, eight blocks per Q8_K block.
#[cfg(any(test, not(target_feature = "avx2")))]
fn dot_q8_0(row: &[u8], xq: &[Q8K]) -> f32 {
    row.chunks_exact(34).enumerate().map(|(i, b)| {
        let (y, o) = (&xq[i / 8], i % 8 * 32);
        let s: i32 = (0..32).map(|j| b[2 + j] as i8 as i32 * y.qs[o + j] as i32).sum();
        d16(b) * y.d * s as f32
    }).sum()
}

#[cfg(any(test, not(target_feature = "avx2")))]
fn dot_q4k(row: &[u8], xq: &[Q8K]) -> f32 {
    let mut sumf = 0.0;
    for (b, y) in row.chunks_exact(144).zip(xq) {
        let sm: [(u8, u8); 8] = std::array::from_fn(|j| crate::quant::scale_min_k4(j, &b[4..16]));
        let mut a = [0i8; 256];
        for i in 0..256 { a[i] = (b[16 + 32 * (i / 64) + i % 32] >> (4 * (i / 32 % 2)) & 0xF) as i8; }
        let s = grouped(&a, &y.qs, |j| sm[j / 2].0 as i32);
        let m: i32 = (0..8).map(|j| sm[j].1 as i32 * (y.bs[2 * j] + y.bs[2 * j + 1]) as i32).sum();
        sumf += d16(b) * y.d * s as f32 - d16(&b[2..]) * y.d * m as f32;
    }
    sumf
}

/// Q5_K: Q4_K plus a fifth bit per value from `qh` (bit 2 * (i / 64) + i / 32 % 2 of byte i % 32).
#[cfg(any(test, not(target_feature = "avx2")))]
fn dot_q5k(row: &[u8], xq: &[Q8K]) -> f32 {
    let mut sumf = 0.0;
    for (b, y) in row.chunks_exact(176).zip(xq) {
        let sm: [(u8, u8); 8] = std::array::from_fn(|j| crate::quant::scale_min_k4(j, &b[4..16]));
        let mut a = [0i8; 256];
        for j in 0..4 {
            for l in 0..32 {
                let (q, h) = (b[48 + 32 * j + l], b[16 + l] >> (2 * j));
                a[64 * j + l] = (q & 0xF | (h & 1) << 4) as i8;
                a[64 * j + 32 + l] = (q >> 4 | (h & 2) << 3) as i8;
            }
        }
        let s = grouped(&a, &y.qs, |j| sm[j / 2].0 as i32);
        let m: i32 = (0..8).map(|j| sm[j].1 as i32 * (y.bs[2 * j] + y.bs[2 * j + 1]) as i32).sum();
        sumf += d16(b) * y.d * s as f32 - d16(&b[2..]) * y.d * m as f32;
    }
    sumf
}

#[cfg(any(test, not(target_feature = "avx2")))]
fn dot_q6k(row: &[u8], xq: &[Q8K]) -> f32 {
    let mut sumf = 0.0;
    for (b, y) in row.chunks_exact(210).zip(xq) {
        let mut a = [0i8; 256];
        for n in 0..2 {
            let (ql, qh, a) = (&b[64 * n..], &b[128 + 32 * n..], &mut a[128 * n..]);
            for l in 0..32 {
                a[l] = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i8 - 32;
                a[l + 32] = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i8 - 32;
                a[l + 64] = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 - 32;
                a[l + 96] = ((ql[l + 32] >> 4) | ((qh[l] >> 6) << 4)) as i8 - 32;
            }
        }
        let s: i32 = (0..16).map(|j| b[192 + j] as i8 as i32 * (16 * j..16 * j + 16).map(|i| a[i] as i32 * y.qs[i] as i32).sum::<i32>()).sum();
        sumf += d16(&b[208..]) * y.d * s as f32;
    }
    sumf
}

/// e^z for 16 values within [-88, 88].
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
#[inline(always)]
pub(crate) unsafe fn exp16(z: std::arch::x86_64::__m512) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    unsafe {
        let n = _mm512_roundscale_ps::<0>(_mm512_mul_ps(z, _mm512_set1_ps(1.4426950408889634)));
        let r = _mm512_fnmadd_ps(
            n,
            _mm512_set1_ps(1.428606765330187e-6),
            _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693145751953125), z),
        );
        let mut p = _mm512_set1_ps(1.3888889e-3);
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.333333e-3));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1666668e-2));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666667e-1));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0));
        let ni = _mm512_cvtps_epi32(n);
        let pow2 = _mm512_castsi512_ps(_mm512_slli_epi32::<23>(_mm512_add_epi32(
            ni,
            _mm512_set1_epi32(127),
        )));
        _mm512_mul_ps(p, pow2)
    }
}

/// SSSE3 versions of `dot_q4k`, `dot_q5k` and `dot_q6k` for builds without AVX2 (x86-64 CPUs from before Haswell), with
/// `N` activations per row: each block is decoded once for all of them. pmaddubsw/pmaddwd sums are exact integers, and
/// the float steps are those of the scalar kernels in their order, so every result has their bits. Picked where those
/// kernels would be. Tests build it wherever SSSE3 is enabled: `target-cpu=native` on such a CPU, and x86-64-v2 or
/// later (so x86-64-v3 builds too).
#[cfg(all(target_arch = "x86_64", target_feature = "ssse3", any(test, not(target_feature = "avx2"))))]
mod ssse3;

/// AVX2 versions of the kernels above (llama.cpp `arch/x86/quants.c`).
#[cfg(target_feature = "avx2")]
mod avx2;

/// A trellis row (blocks of B bytes for 128 values, `quant::tq_points`) times x, in f32: the codebook is not on an
/// int8 grid, so these types have no Q8_K kernel. Eight partial sums per block, where `Tensor::matvec` adds in order.
fn dot_tq<const B: usize>(row: &[u8], x: &[f32]) -> f32 {
    let (st, mut sum) = (&**crate::quant::TQ_STATES, 0f32);
    for (b, xb) in row.chunks_exact(B).zip(x.chunks_exact(128)) {
        let (qs, mut acc) = (&b[2..B], [0f32; 8]);
        for (t, xs) in xb.chunks_exact(8).enumerate() {
            let (u, v) = (&st[crate::quant::tq_state(qs, 2 * t)], &st[crate::quant::tq_state(qs, 2 * t + 1)]);
            let w = [u[0], u[1], u[2], u[3], v[0], v[1], v[2], v[3]];
            for i in 0..8 { acc[i] += w[i] * xs[i]; }
        }
        sum += d16(b) * acc.iter().sum::<f32>();
    }
    sum
}

/// Signed OCP FP8 E4M3 row times x via the 256-entry `F8_E4M3_LUT` (no intermediate dequant buffer).
fn dot_f8_e4m3(row: &[u8], x: &[f32]) -> f32 {
    let lut = &crate::quant::F8_E4M3_LUT;
    let mut acc = [0.0f32; 8];
    let mut r = row.chunks_exact(8);
    let mut xv = x.chunks_exact(8);
    for (rb, xb) in r.by_ref().zip(xv.by_ref()) {
        for i in 0..8 { acc[i] += lut[rb[i] as usize] * xb[i]; }
    }
    let mut sum: f32 = acc.iter().sum();
    for (&b, &v) in r.remainder().iter().zip(xv.remainder()) {
        sum += lut[b as usize] * v;
    }
    sum
}

/// MXFP8 row (blocks of an E8M0 scale and 32 E4M3 bytes) times x: eight partial sums a block through the E4M3 LUT,
/// then the block's power-of-two scale.
fn dot_mxfp8(row: &[u8], x: &[f32]) -> f32 {
    let lut = &crate::quant::F8_E4M3_LUT;
    let mut sum = 0f32;
    for (b, xb) in row.chunks_exact(33).zip(x.chunks_exact(32)) {
        let mut acc = [0f32; 8];
        for (q, xs) in b[1..].chunks_exact(8).zip(xb.chunks_exact(8)) {
            for i in 0..8 { acc[i] += lut[q[i] as usize] * xs[i]; }
        }
        sum += crate::quant::e8m0_to_f32(b[0]) * acc.iter().sum::<f32>();
    }
    sum
}

/// The f32 kernel of a type that has no integer one but is too slow through `Tensor::row`.
pub fn float_dot(ty: GgmlType) -> Option<fn(&[u8], &[f32]) -> f32> {
    match ty {
        GgmlType::F8E4M3 => Some(dot_f8_e4m3),
        GgmlType::MXFP8 => Some(dot_mxfp8),
        GgmlType::TQ2T => Some(dot_tq::<34>),
        GgmlType::TQK6 => Some(dot_tq::<26>),
        GgmlType::TQK7 => Some(dot_tq::<30>),
        _ => None,
    }
}

/// SSSE3 versions of the shared integer path (`grouped_affine_dot`) for builds without AVX2, where that path is the
/// default. They compute what it computes, in its order: the integer codes and each group's (scale, offset) as the
/// type's `crate::quant::unpack_*` gives them, the group's integer dot (pmaddubsw/pmaddwd, exact), the bias from the
/// activation sums, `block_sum += scale * dot + bias` group by group and `sum += d * block_sum` block by block. So every
/// result has the shared path's bits, and the default output does not change.
#[cfg(all(target_arch = "x86_64", target_feature = "ssse3", any(test, not(target_feature = "avx2"))))]
mod shared_ssse3;

/// Without AVX2 every integer type runs on the shared kernels.
pub(crate) const fn prefer_shared_int() -> bool { !cfg!(target_feature = "avx2") }

pub fn int_dot(ty: GgmlType) -> Option<fn(&[u8], &[Q8K]) -> f32> {
    if prefer_shared_int() {
        #[cfg(target_feature = "avx2")]
        if let Some(dot) = affine_dot1::<true>(ty) { return Some(dot); }
        // The same path with SSSE3 where there is no AVX2 (its bits).
        #[cfg(all(target_arch = "x86_64", target_feature = "ssse3", not(target_feature = "avx2")))]
        match ty {
            GgmlType::Q4K => return Some(shared_ssse3::dot_q4k), GgmlType::IQ2XXS => return Some(shared_ssse3::dot_iq2xxs),
            GgmlType::Q8_0 => return Some(shared_ssse3::dot_q8_0),
            GgmlType::IQ1S => return Some(shared_ssse3::dot_iq1s), GgmlType::IQ1M => return Some(shared_ssse3::dot_iq1m),
            GgmlType::Q5K => return Some(shared_ssse3::dot_q5k), GgmlType::Q6K => return Some(shared_ssse3::dot_q6k),
            GgmlType::IQ4NL => return Some(shared_ssse3::dot_iq4nl), GgmlType::IQ4XS => return Some(shared_ssse3::dot_iq4xs),
            GgmlType::Q4_0 => return Some(shared_ssse3::dot_q4::<false, false>), GgmlType::Q4_1 => return Some(shared_ssse3::dot_q4::<false, true>),
            GgmlType::Q5_0 => return Some(shared_ssse3::dot_q4::<true, false>), GgmlType::Q5_1 => return Some(shared_ssse3::dot_q4::<true, true>),
            GgmlType::Q2_0 => return Some(shared_ssse3::dot_q2_0),
            GgmlType::IQ2XS => return Some(shared_ssse3::dot_iq2xs), GgmlType::IQ2S => return Some(shared_ssse3::dot_iq2s),
            GgmlType::IQ3XXS => return Some(shared_ssse3::dot_iq3xxs), GgmlType::IQ3S => return Some(shared_ssse3::dot_iq3s),
            GgmlType::Q2K => return Some(shared_ssse3::dot_q2k), GgmlType::Q3K => return Some(shared_ssse3::dot_q3k), _ => {}
        }
        if let Some(dot) = affine_dot1::<false>(ty) { return Some(dot); }
    }
    #[cfg(target_feature = "avx2")]
    // Same bits as dot_tq_i; picked at run time, so a binary built without AVX-512 still uses it where it exists.
    if avx2::has_avx512_tq() {
        match ty {
            GgmlType::TQK6 => return Some(avx2::dot_tq_v::<26>),
            GgmlType::TQK7 => return Some(avx2::dot_tq_v::<30>),
            _ => {}
        }
    }
    #[cfg(target_feature = "avx2")]
    match ty {
        GgmlType::TQ2T => return Some(avx2::dot_tq_i::<34>),
        GgmlType::TQK6 => return Some(avx2::dot_tq_i::<26>),
        GgmlType::TQK7 => return Some(avx2::dot_tq_i::<30>),
        _ => {}
    }
    #[cfg(target_feature = "avx2")]
    if avx2::z::has() {
        match ty {
            GgmlType::IQ2XXS => return Some(avx2::z::dot_iq2xxs),
            GgmlType::IQ2XS => return Some(avx2::z::dot_iq2xs),
            GgmlType::IQ3XXS => return Some(avx2::z::dot_iq3xxs),
            _ => {}
        }
    }
    #[cfg(target_feature = "avx2")]
    {
        if ty == GgmlType::MXFP4 { return Some(avx2::dot_mxfp4); }
        return match ty { GgmlType::IQ2XS => Some(avx2::dot_iq2xs), GgmlType::IQ3XXS => Some(avx2::dot_iq3xxs), GgmlType::IQ4XS => Some(avx2::dot_iq4xs), GgmlType::IQ4NL => Some(avx2::dot_iq4nl), GgmlType::IQ3S => Some(avx2::dot_iq3s), GgmlType::Q6K => Some(avx2::dot_q6k), GgmlType::Q5K => Some(avx2::dot_q5k), GgmlType::Q8_0 => Some(avx2::dot_q8_0), GgmlType::IQ2XXS => Some(avx2::dot_iq2xxs), GgmlType::IQ2S => Some(avx2::dot_iq2s), GgmlType::IQ1S => Some(avx2::dot_iq1s), GgmlType::IQ1M => Some(avx2::dot_iq1m), GgmlType::Q2K => Some(avx2::dot_q2k), GgmlType::Q3K => Some(avx2::dot_q3k), GgmlType::Q4K => Some(avx2::dot_q4k), GgmlType::Q2_0 => Some(avx2::dot_q2_0), GgmlType::TQ1_0 => Some(avx2::dot_tq1_0), GgmlType::PTQ1_0 => Some(avx2::dot_ptq1_0), GgmlType::PTQ1R => Some(avx2::dot_ptq1r), GgmlType::NVFP4 => Some(avx2::dot_nvfp4), GgmlType::Q4_0 => Some(avx2::dot_q4::<2>), GgmlType::Q4_1 => Some(avx2::dot_q4::<3>), GgmlType::Q5_0 => Some(avx2::dot_q4::<6>), GgmlType::Q5_1 => Some(avx2::dot_q4::<7>), _ => affine_dot1::<true>(ty) };
    }
    #[cfg(not(target_feature = "avx2"))]
    {
    #[cfg(all(target_arch = "x86_64", target_feature = "ssse3", not(target_feature = "avx2")))]
    match ty {
        GgmlType::Q4K => return Some(ssse3::dot_q4k), GgmlType::Q5K => return Some(ssse3::dot_q5k),
        GgmlType::Q6K => return Some(ssse3::dot_q6k), GgmlType::IQ4NL => return Some(ssse3::dot_iq4nl),
        GgmlType::IQ4XS => return Some(ssse3::dot_iq4xs), GgmlType::IQ2XXS => return Some(ssse3::dot_iq2xxs),
        GgmlType::IQ2XS => return Some(ssse3::dot_iq2xs), GgmlType::IQ3XXS => return Some(ssse3::dot_iq3xxs),
        GgmlType::IQ3S => return Some(ssse3::dot_iq3s), GgmlType::IQ2S => return Some(ssse3::dot_iq2s), GgmlType::Q2_0 => return Some(ssse3::dot_q2_0), _ => {}
    }
    match ty { GgmlType::IQ2XS => Some(dot_iq2xs), GgmlType::IQ3XXS => Some(dot_iq3xxs), GgmlType::IQ4XS => Some(dot_iq4xs), GgmlType::IQ4NL => Some(dot_iq4nl), GgmlType::IQ3S => Some(dot_iq3s), GgmlType::Q6K => Some(dot_q6k), GgmlType::Q5K => Some(dot_q5k), GgmlType::Q8_0 => Some(dot_q8_0), GgmlType::IQ2XXS => Some(dot_iq2xxs), GgmlType::IQ2S => Some(dot_iq2s), GgmlType::IQ1S => Some(dot_iq1s), GgmlType::IQ1M => Some(dot_iq1m), GgmlType::Q2K => Some(dot_q2k), GgmlType::Q3K => Some(dot_q3k), GgmlType::Q4K => Some(dot_q4k), GgmlType::Q2_0 => Some(dot_q2_0), GgmlType::TQ1_0 => Some(dot_tq1_0), GgmlType::NVFP4 => Some(dot_nvfp4), GgmlType::Q4_0 => Some(dot_q4::<2>), GgmlType::Q4_1 => Some(dot_q4::<3>), GgmlType::Q5_0 => Some(dot_q4::<6>), GgmlType::Q5_1 => Some(dot_q4::<7>), _ => affine_dot1::<false>(ty) }
    }
}

fn shared_int_by_default(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::PTQ1_0 | GgmlType::PTQ1R | GgmlType::TQ2_0 | GgmlType::Q1_0 | GgmlType::PQ2_0 | GgmlType::Q8_1 | GgmlType::Q8K | GgmlType::MXFP4)
}

fn default_affine4<const SIMD: bool>(ty: GgmlType) -> Option<AffineDot<4>> {
    shared_int_by_default(ty).then(|| affine_kernel::<4, SIMD>(ty)).flatten()
}

/// Four dots of one row at once, with the bits of `int_dot`'s kernel: the row is read and decoded once, and the
/// four sums do not wait for each other. None where no such kernel exists; the caller then uses `int_dot`.
pub fn int_dot4(ty: GgmlType) -> Option<fn(&[u8], [&[Q8K]; 4]) -> [f32; 4]> {
    if prefer_shared_int() {
        #[cfg(target_feature = "avx2")]
        if let Some(dot) = affine_kernel::<4, true>(ty) { return Some(dot); }
        #[cfg(all(target_arch = "x86_64", target_feature = "ssse3", not(target_feature = "avx2")))]
        match ty {
            GgmlType::Q4K => return Some(shared_ssse3::dot4_q4k), GgmlType::IQ2XXS => return Some(shared_ssse3::dot4_iq2xxs),
            GgmlType::Q8_0 => return Some(shared_ssse3::dot4_q8_0),
            GgmlType::IQ1S => return Some(shared_ssse3::dot4_iq1s), GgmlType::IQ1M => return Some(shared_ssse3::dot4_iq1m),
            GgmlType::Q5K => return Some(shared_ssse3::dot4_q5k), GgmlType::Q6K => return Some(shared_ssse3::dot4_q6k),
            GgmlType::IQ4NL => return Some(shared_ssse3::dot4_iq4nl), GgmlType::IQ4XS => return Some(shared_ssse3::dot4_iq4xs),
            GgmlType::Q4_0 => return Some(shared_ssse3::dot4_q4::<false, false>), GgmlType::Q4_1 => return Some(shared_ssse3::dot4_q4::<false, true>),
            GgmlType::Q5_0 => return Some(shared_ssse3::dot4_q4::<true, false>), GgmlType::Q5_1 => return Some(shared_ssse3::dot4_q4::<true, true>),
            GgmlType::Q2_0 => return Some(shared_ssse3::dot4_q2_0),
            GgmlType::IQ2XS => return Some(shared_ssse3::dot4_iq2xs), GgmlType::IQ2S => return Some(shared_ssse3::dot4_iq2s),
            GgmlType::IQ3XXS => return Some(shared_ssse3::dot4_iq3xxs), GgmlType::IQ3S => return Some(shared_ssse3::dot4_iq3s),
            GgmlType::Q2K => return Some(shared_ssse3::dot4_q2k), GgmlType::Q3K => return Some(shared_ssse3::dot4_q3k), _ => {}
        }
        if let Some(dot) = affine_kernel::<4, false>(ty) { return Some(dot); }
    }
    #[cfg(target_feature = "avx2")]
    {
        // Same kernels with AVX-512VL/VNNI codegen where the CPU has it (a no-op in a native build that already has it).
        let vl = avx2::has_avx512_vl();
        if vl && avx2::z::has() {
            match ty {
                GgmlType::IQ2XXS => return Some(avx2::z::dot4_iq2xxs), GgmlType::IQ2XS => return Some(avx2::z::dot4_iq2xs), GgmlType::IQ2S => return Some(avx2::z::dot4_iq2s),
                GgmlType::IQ3XXS => return Some(avx2::z::dot4_iq3xxs), GgmlType::IQ3S => return Some(avx2::z::dot4_iq3s), _ => {}
            }
        }
        macro_rules! k { ($f:ident) => { Some(if vl { avx2::vl::$f } else { avx2::$f }) } }
        return match ty { GgmlType::Q8_0 => k!(dot4_q8_0), GgmlType::IQ4NL => k!(dot4_iq4nl), GgmlType::Q5K => k!(dot4_q5k), GgmlType::Q6K => k!(dot4_q6k), GgmlType::Q4K => k!(dot4_q4k), GgmlType::Q2K => k!(dot4_q2k), GgmlType::Q3K => k!(dot4_q3k), GgmlType::IQ2XXS => k!(dot4_iq2xxs), GgmlType::IQ2XS => k!(dot4_iq2xs), GgmlType::IQ2S => k!(dot4_iq2s), GgmlType::IQ3XXS => k!(dot4_iq3xxs), GgmlType::IQ3S => k!(dot4_iq3s), GgmlType::IQ1S => k!(dot4_iq1s), GgmlType::IQ1M => k!(dot4_iq1m), GgmlType::Q2_0 => k!(dot4_q2_0), GgmlType::IQ4XS => k!(dot4_iq4xs), GgmlType::PTQ1_0 => Some(avx2::dot4_ptq1_0), GgmlType::PTQ1R => Some(avx2::dot4_ptq1r), _ => default_affine4::<true>(ty) };
    }
    #[cfg(not(target_feature = "avx2"))]
    {
    #[cfg(all(target_arch = "x86_64", target_feature = "ssse3", not(target_feature = "avx2")))]
    match ty {
        GgmlType::Q4K => return Some(ssse3::dot4_q4k), GgmlType::Q5K => return Some(ssse3::dot4_q5k),
        GgmlType::Q6K => return Some(ssse3::dot4_q6k), GgmlType::IQ4NL => return Some(ssse3::dot4_iq4nl),
        GgmlType::IQ4XS => return Some(ssse3::dot4_iq4xs), GgmlType::IQ2XXS => return Some(ssse3::dot4_iq2xxs),
        GgmlType::IQ2XS => return Some(ssse3::dot4_iq2xs), GgmlType::IQ3XXS => return Some(ssse3::dot4_iq3xxs),
        GgmlType::IQ3S => return Some(ssse3::dot4_iq3s), GgmlType::IQ2S => return Some(ssse3::dot4_iq2s), GgmlType::Q2_0 => return Some(ssse3::dot4_q2_0), _ => {}
    }
    default_affine4::<false>(ty)
    }
}

/// Eight dots of one row at once, with `int_dot`'s bits (see `int_dot4`): the grid types, whose decoding costs more
/// than the products, so a batch of tokens (prompt experts on the CPU) decodes each block an eighth as often. Needs
/// AVX-512VL for the registers; None elsewhere.
pub fn int_dot8(ty: GgmlType) -> Option<fn(&[u8], [&[Q8K]; 8]) -> [f32; 8]> {
    #[cfg(target_feature = "avx2")]
    if !prefer_shared_int() && avx2::has_avx512_vl() {
        if avx2::z::has() {
            return match ty {
                GgmlType::IQ2XXS => Some(avx2::z::dot8_iq2xxs), GgmlType::IQ2XS => Some(avx2::z::dot8_iq2xs), GgmlType::IQ2S => Some(avx2::z::dot8_iq2s),
                GgmlType::IQ3XXS => Some(avx2::z::dot8_iq3xxs), GgmlType::IQ3S => Some(avx2::z::dot8_iq3s),
                GgmlType::Q2_0 => Some(avx2::vl::dot8_q2_0), GgmlType::IQ4NL => Some(avx2::vl::dot8_iq4nl), _ => None,
            };
        }
        return match ty {
            GgmlType::IQ2XXS => Some(avx2::vl::dot8_iq2xxs), GgmlType::IQ2XS => Some(avx2::vl::dot8_iq2xs), GgmlType::IQ2S => Some(avx2::vl::dot8_iq2s),
            GgmlType::IQ3XXS => Some(avx2::vl::dot8_iq3xxs), GgmlType::IQ3S => Some(avx2::vl::dot8_iq3s),
            GgmlType::Q2_0 => Some(avx2::vl::dot8_q2_0), GgmlType::IQ4NL => Some(avx2::vl::dot8_iq4nl), _ => None,
        };
    }
    let _ = ty;
    None
}

/// `int_dot8` for activations flipped by `flip` (the AVX-512 grid kernels' `dotn_off`), where there is one.
pub fn int_dot8_off(ty: GgmlType) -> Option<fn(&[u8], [&[Q8K]; 8]) -> [f32; 8]> {
    #[cfg(target_feature = "avx2")]
    if int_dot8(ty).is_some() && avx2::z::has() {
        return match ty {
            GgmlType::IQ2XXS => Some(avx2::z::dot8o_iq2xxs), GgmlType::IQ2XS => Some(avx2::z::dot8o_iq2xs), GgmlType::IQ2S => Some(avx2::z::dot8o_iq2s),
            GgmlType::IQ3XXS => Some(avx2::z::dot8o_iq3xxs), GgmlType::IQ3S => Some(avx2::z::dot8o_iq3s), _ => None,
        };
    }
    let _ = ty;
    None
}

/// `int_dot8_off`'s kernels for sixteen activations.
pub fn int_dot16_off(ty: GgmlType) -> Option<fn(&[u8], [&[Q8K]; 16]) -> [f32; 16]> {
    #[cfg(target_feature = "avx2")]
    if int_dot8_off(ty).is_some() {
        return match ty {
            GgmlType::IQ2XXS => Some(avx2::z::dot16o_iq2xxs), GgmlType::IQ2XS => Some(avx2::z::dot16o_iq2xs), GgmlType::IQ2S => Some(avx2::z::dot16o_iq2s),
            GgmlType::IQ3XXS => Some(avx2::z::dot16o_iq3xxs), GgmlType::IQ3S => Some(avx2::z::dot16o_iq3s), _ => None,
        };
    }
    let _ = ty;
    None
}

/// Sixteen activations a row read for the short down rows of Q2_0 and IQ4_NL (prompt experts on the CPU), with the
/// bits of `int_dot`.
pub fn int_dot16(ty: GgmlType) -> Option<fn(&[u8], [&[Q8K]; 16]) -> [f32; 16]> {
    #[cfg(target_feature = "avx2")]
    if int_dot8(ty).is_some() {
        return match ty { GgmlType::Q2_0 => Some(avx2::vl::dot16_q2_0), GgmlType::IQ4NL => Some(avx2::vl::dot16_iq4nl), _ => None };
    }
    let _ = ty;
    None
}

/// The activation with 128 added to each value (bytes xor 0x80), as `int_dot8_off`'s kernels read it.
pub fn flip(x: &Q8K) -> Q8K { Q8K { qs: x.qs.map(|q| q ^ -128), ..*x } }

/// Bytes of one Q4_K block of 8 rows in a `repack_q4k_x8` tile: d[8] and dmin[8] as f32 (64), the scales and then
/// the mins as [sub-block][row] bytes (128), and the 128 quant bytes of each row as 32 runs of 4 bytes, run k of
/// rows 0..8 together (1024).
pub const X8_BLOCK: usize = 1216;

/// Bytes of one Q5_K block of 8 rows in a `repack_q5k_x8` tile: the Q4_K header (192), `qh` as 8 runs of 4 bytes of
/// the 8 rows (256), and `qs` as 32 runs (1024).
pub const Q5_X8_BLOCK: usize = 1472;

/// Bytes of one Q6_K (or Q3_K) block of 8 rows in a `repack_q6k_x8` tile: d[8] as f32 (32), the scales as
/// [group][row] (128), the codes as 64 runs of 4 bytes of the 8 rows (2048).
pub const Q6_X8_BLOCK: usize = 2208;

/// Bytes of one Q2_K block of 8 rows: the Q6_K layout, then dmin[8] as f32 (32) and the mins as [group][row] (128).
pub const Q2_X8_BLOCK: usize = 2368;

/// Bytes of one Q8_0 block (32 columns) of 8 rows: d[8] as f32 (32), the values as 8 runs of 4 bytes of the 8 rows.
pub const Q8_X8_BLOCK: usize = 288;

/// Q4_K, Q6_K, Q3_K, Q2_K or Q8_0 (`ty`) rows of `w` (`rb` bytes each, a multiple of 8 rows) times every activation of
/// `xq`, scaled by `sc`: `o[r * n + t]`, n = `xq.len()`. Each 8 rows are repacked into an L1/L2-sized tile and then
/// read once for all the activations, so the repack costs no resident memory. The bits of the scalar dot per (row,
/// activation), which are also those of `int_dot` and `int_dot4`. VNNI `vpdpbusd` where the CPU has AVX-512VL/VNNI,
/// also in a binary built for x86-64-v3.
pub fn rows_x8(ty: GgmlType, w: &[u8], rb: usize, xq: &[Vec<Q8K>], sc: f32, o: &mut [f32]) -> bool {
    #[cfg(target_feature = "avx2")]
    return if avx2::has_avx512_vl() { avx2::vl::rows_x8(ty, w, rb, xq, sc, o) } else { avx2::rows_x8::<false>(ty, w, rb, xq, sc, o) };
    #[cfg(not(target_feature = "avx2"))]
    { let _ = (ty, w, rb, xq, sc, o); false }
}

/// y = t · x for every row, using the integer kernel when the type has one.
pub fn matvec(t: &Tensor, x: &[f32], y: &mut [f32]) {
    let rb = t.data.len() / t.rows;
    if let Some(dot) = float_dot(t.ty) {
        return y.par_chunks_mut(32).enumerate().for_each(|(c, ys)| {
            for (k, v) in ys.iter_mut().enumerate() { let r = c * 32 + k; *v = dot(&t.data[r * rb..(r + 1) * rb], x) * t.scale; }
        });
    }
    let Some(dot) = int_dot(t.ty) else { return t.matvec(x, y) };
    matvec_q8k(t, &quantize_q8k(x), y, dot);
}

/// PTQ1_0R takes the AVX2 tiles (`avx2::ptq1r_tile`) when `int_dot` gives their kernel; they have its bits.
#[cfg(target_feature = "avx2")]
fn ptq1r_tiles(ty: GgmlType) -> bool {
    ty == GgmlType::PTQ1R && !prefer_shared_int()
}

#[cfg(target_feature = "avx2")]
#[inline(always)]
fn uses_avx2_dot(dot: fn(&[u8], &[Q8K]) -> f32, target: fn(&[u8], &[Q8K]) -> f32) -> bool {
    std::ptr::fn_addr_eq(dot, target)
}

pub(crate) fn matvec_q8k(t: &Tensor, xq: &[Q8K], y: &mut [f32], dot: fn(&[u8], &[Q8K]) -> f32) {
    let rb = t.ty.row_bytes(t.cols as u64);
    #[cfg(target_feature = "avx2")]
    if t.ty == GgmlType::Q8_0 && rb == xq.len() * 272 && uses_avx2_dot(dot, avx2::dot_q8_0) {
        return y.par_chunks_mut(32).enumerate().for_each(|(c, ys)| {
            let mut k = 0;
            while k + 4 <= ys.len() {
                let r = c * 32 + k;
                let v = avx2::q8_rows4(&t.data[r * rb..(r + 4) * rb], rb, xq);
                for j in 0..4 { ys[k + j] = v[j] * t.scale; }
                k += 4;
            }
            for k in k..ys.len() {
                let r = c * 32 + k;
                ys[k] = dot(&t.data[r * rb..(r + 1) * rb], xq) * t.scale;
            }
        });
    }
    #[cfg(target_feature = "avx2")]
    if ptq1r_tiles(t.ty) {
        // Eight rows a tile: the activation is read once for the eight.
        return y.par_chunks_mut(32).enumerate().for_each(|(c, ys)| {
            let row = |k: usize| &t.data[(c * 32 + k) * rb..(c * 32 + k + 1) * rb];
            let mut k = 0;
            while k + 8 <= ys.len() {
                let v = avx2::ptq1r_tile::<8, 1>(std::array::from_fn(|j| row(k + j)), [xq]);
                for j in 0..8 { ys[k + j] = v[j][0] * t.scale; }
                k += 8;
            }
            for k in k..ys.len() { ys[k] = dot(row(k), xq) * t.scale; }
        });
    }
    y.par_chunks_mut(32).enumerate().for_each(|(c, ys)| {
        for (k, v) in ys.iter_mut().enumerate() {
            let r = c * 32 + k;
            *v = dot(&t.data[r * rb..(r + 1) * rb], xq) * t.scale;
        }
    });
}

/// Qwen4 expert batches on AVX2. Decode a grid once for eight activations or
/// for a two- or three-token tail, preserving the single-activation reduction.
fn grouped_iq_dot<const N: usize>(ty: GgmlType) -> Option<AffineDot<N>> {
    #[cfg(target_feature = "avx2")]
    if !prefer_shared_int() && !avx2::has_avx512_vl()
    {
        return match ty {
            GgmlType::IQ1S => Some(avx2::dotn_iq1s),
            GgmlType::IQ1M => Some(avx2::dotn_iq1m),
            GgmlType::IQ2XXS => Some(avx2::dotn_iq2xxs),
            GgmlType::IQ2XS => Some(avx2::dotn_iq2xs),
            _ => None,
        };
    }
    let _ = ty;
    None
}

/// `matvec_q8k` of each activation in `xq`: out[j] = t · x_j, with its bits.
/// Grouping activations shares the block unpack and the table reads.
pub(crate) fn matmul_q8k(t: &Tensor, xq: &[Vec<Q8K>], dot: fn(&[u8], &[Q8K]) -> f32) -> Vec<Vec<f32>> {
    const ROWS: usize = 32;
    let (rb, n, dot4) = (t.ty.row_bytes(t.cols as u64), xq.len(), int_dot4(t.ty));
    let mut out = vec![0f32; t.rows * n]; // [row][activation]
    #[cfg(target_feature = "avx2")]
    if ptq1r_tiles(t.ty) {
        // Tiles of 2 rows by 4 activations: each row block is unpacked once for four, each activation read once for two.
        // (Walking the columns in L1-sized slices, the sums carried between them, measured no faster on an i5-8365U.)
        out.par_chunks_mut(ROWS * n).enumerate().for_each(|(c, ys)| {
            let row = |r: usize| &t.data[(c * ROWS + r) * rb..(c * ROWS + r + 1) * rb];
            let nr = ys.len() / n;
            let mut j = 0;
            while j + 4 <= n {
                let xs = [&xq[j][..], &xq[j + 1], &xq[j + 2], &xq[j + 3]];
                let mut r = 0;
                while r + 2 <= nr {
                    let v = avx2::ptq1r_tile::<2, 4>([row(r), row(r + 1)], xs);
                    for (i, v) in v.iter().enumerate() { for k in 0..4 { ys[(r + i) * n + j + k] = v[k] * t.scale; } }
                    r += 2;
                }
                if r < nr {
                    let v = avx2::ptq1r_tile::<1, 4>([row(r)], xs);
                    for k in 0..4 { ys[r * n + j + k] = v[0][k] * t.scale; }
                }
                j += 4;
            }
            for j in j..n { for r in 0..nr { ys[r * n + j] = dot(row(r), &xq[j]) * t.scale; } }
        });
        return (0..n).map(|j| (0..t.rows).map(|r| out[r * n + j]).collect()).collect();
    }
    let dot8 = if n >= 8 { grouped_iq_dot::<8>(t.ty) } else { None };
    let dot2 = if n % 4 == 2 { grouped_iq_dot::<2>(t.ty) } else { None };
    let dot3 = if n % 4 == 3 { grouped_iq_dot::<3>(t.ty) } else { None };
    // Q8_0 benefits earlier because the four-input row dot otherwise repeats
    // the scale conversion for every activation. Pack only complete row tiles.
    #[cfg(target_feature = "avx2")]
    let tiled = t.rows.is_multiple_of(8) && !prefer_shared_int() && match t.ty {
        GgmlType::Q4K => n >= 16,
        GgmlType::Q5K | GgmlType::Q6K | GgmlType::Q8_0 => n >= 8,
        _ => false,
    };
    out.par_chunks_mut(ROWS * n).enumerate().for_each(|(c, ys)| {
        #[cfg(target_feature = "avx2")]
        if tiled && rows_x8(t.ty, &t.data[c * ROWS * rb..], rb, xq, t.scale, ys) { return; }
        let row = |r: usize| &t.data[(c * ROWS + r) * rb..(c * ROWS + r + 1) * rb];
        let mut j = 0;
        macro_rules! group {
            ($dot:expr, $width:literal) => {{
                let xs = std::array::from_fn(|k| xq[j + k].as_slice());
                for r in 0..ys.len() / n {
                    let v = $dot(row(r), xs);
                    for k in 0..$width { ys[r * n + j + k] = v[k] * t.scale; }
                }
                j += $width;
            }};
        }
        if let Some(d4) = dot4 {
            if let Some(d8) = dot8 { while j + 8 <= n { group!(d8, 8); } }
            while j + 4 <= n { group!(d4, 4); }
            if let Some(d3) = dot3 { group!(d3, 3); }
            if let Some(d2) = dot2 { group!(d2, 2); }
        }
        for j in j..n {
            let nr = ys.len() / n;
            #[cfg(target_feature = "avx2")]
            let mut r = 0;
            #[cfg(not(target_feature = "avx2"))]
            let r = 0;
            #[cfg(target_feature = "avx2")]
            if t.ty == GgmlType::Q8_0 && rb == xq[j].len() * 272 && uses_avx2_dot(dot, avx2::dot_q8_0) {
                while r + 4 <= nr {
                    let r0 = c * ROWS + r;
                    let v = avx2::q8_rows4(&t.data[r0 * rb..(r0 + 4) * rb], rb, &xq[j]);
                    for k in 0..4 { ys[(r + k) * n + j] = v[k] * t.scale; }
                    r += 4;
                }
            }
            for r in r..nr {
                ys[r * n + j] = dot(row(r), &xq[j]) * t.scale;
            }
        }
    });
    (0..n).map(|j| (0..t.rows).map(|r| out[r * n + j]).collect()).collect()
}

/// Rows `out.len()` of a batch of matrices: out[i] = mats[i / rows] row (i % rows) · x of that matrix, where
/// matrix j uses xs[j * xs.len() / mats.len()] (one x for all, or one each), so a shared x is quantized once.
fn batch_rows(mats: &[Tensor], xs: &[&[f32]], out: &mut [f32]) {
    let rows = out.len() / mats.len();
    let (dot, fdot) = (int_dot(mats[0].ty), float_dot(mats[0].ty));
    let xq: Vec<Vec<Q8K>> = if dot.is_some() { xs.iter().map(|x| quantize_q8k(x)).collect() } else { vec![] };
    // Q2_0 experts benefit from fewer Rayon tasks on AVX2. Keep enough chunks to occupy the pool,
    // including when only one expert misses; other formats keep their existing granularity.
    let batch = if mats[0].ty == GgmlType::Q2_0 && cfg!(target_feature = "avx2")
        && out.len() / 64 >= rayon::current_num_threads() { 64 } else { 16 };
    let row = |i: usize, buf: &mut Vec<f32>| -> f32 {
        let (t, r, x) = (&mats[i / rows], i % rows, i / rows * xs.len() / mats.len());
        let rb = t.data.len() / t.rows;
        match (dot, fdot) {
            (Some(d), _) => d(&t.data[r * rb..(r + 1) * rb], &xq[x]) * t.scale,
            (_, Some(d)) => d(&t.data[r * rb..(r + 1) * rb], xs[x]) * t.scale,
            _ => { t.row(r, buf); buf.iter().zip(xs[x]).map(|(a, b)| a * b).sum() }
        }
    };
    // Every thread of the pool takes the next chunk from one counter: the same chunks as a parallel iterator, without
    // its work stealing (crossbeam's epoch and deques took ~25% of the CPU expert time of Qwen3.8-Flash-Next decode).
    if dot.is_some() {
        let next = std::sync::atomic::AtomicUsize::new(0);
        let (n, op) = (out.len(), SendPtr(out.as_mut_ptr()));
        let batch = batch * 4;
        on_pool(|| {
            let op = op;
            let mut buf = Vec::new();
            loop {
                let c = next.fetch_add(batch, std::sync::atomic::Ordering::Relaxed);
                if c >= n { break; }
                for i in c..(c + batch).min(n) { unsafe { *op.0.add(i) = row(i, &mut buf); } }
            }
        });
        return;
    }
    out.par_chunks_mut(batch).enumerate().for_each_init(|| if dot.is_none() { vec![0f32; mats[0].cols] } else { Vec::new() }, |buf, (c, ys)| {
        for (k, v) in ys.iter_mut().enumerate() { *v = row(c * batch + k, buf); }
    });
}

/// `batch_rows` for matrices that each read several inputs: matrix i takes inputs `xs[j]` for j in `mats[i].1`.
/// Outputs are in row order, with the inputs in group order within each row. Reusing the weight row
/// preserves the arithmetic of `batch_rows`.
fn group_rows(mats: &[(Tensor, &[usize])], xs: &[Vec<f32>], out: &mut [f32]) {
    let ty = mats[0].0.ty;
    let dot = int_dot(ty);
    let xq: Vec<Vec<Q8K>> = if dot.is_some() {
        xs.par_iter().map(|x| quantize_q8k(x)).collect()
    } else {
        Vec::new()
    };
    let dot4 = int_dot4(ty);
    let dot8 = int_dot8(ty);
    let fdot = float_dot(ty);
    let mut parts = Vec::with_capacity(mats.len());
    let mut rest = out;
    for (t, g) in mats {
        let (a, b) = rest.split_at_mut(t.rows * g.len());
        parts.push((t, *g, a));
        rest = b;
    }
    parts.into_par_iter().for_each(|(t, g, o)| {
        let rb = t.row_bytes();
        let Some(dot) = dot else {
            // Keep the expert row in scratch while all its routed tokens consume it.
            o.par_chunks_mut(16 * g.len()).enumerate().for_each_init(
                || if fdot.is_none() { vec![0.0; t.cols] } else { Vec::new() },
                |row, (c, outputs)| {
                    for (r, ys) in outputs.chunks_exact_mut(g.len()).enumerate() {
                        let r = c * 16 + r;
                        if let Some(fdot) = fdot {
                            let w = &t.data[r * rb..(r + 1) * rb];
                            for (y, &i) in ys.iter_mut().zip(g) { *y = fdot(w, &xs[i]) * t.scale; }
                        } else {
                            t.row(r, row);
                            for (y, &i) in ys.iter_mut().zip(g) { *y = row.iter().zip(&xs[i]).map(|(a, b)| a * b).sum(); }
                        }
                    }
                },
            );
            return;
        };
        o.par_chunks_mut(16 * g.len()).enumerate().for_each(|(c, o)| {
            for (k, o) in o.chunks_exact_mut(g.len()).enumerate() {
                let r = c * 16 + k;
                let w = &t.data[r * rb..(r + 1) * rb];
                let mut j = 0;
                if let Some(dot8) = dot8 {
                    while j + 8 <= g.len() {
                        let v = dot8(w, std::array::from_fn(|i| &xq[g[j + i]][..]));
                        for i in 0..8 { o[j + i] = v[i] * t.scale; }
                        j += 8;
                    }
                }
                if let Some(dot4) = dot4 {
                    while j + 4 <= g.len() {
                        let v = dot4(w, [&xq[g[j]], &xq[g[j + 1]], &xq[g[j + 2]], &xq[g[j + 3]]]);
                        for i in 0..4 { o[j + i] = v[i] * t.scale; }
                        j += 4;
                    }
                }
                for j in j..g.len() { o[j] = dot(w, &xq[g[j]]) * t.scale; }
            }
        });
    });
}

/// Weighted sum of the given routed experts of layer `il` applied to `h` (no router, no shared expert).
pub fn experts(m: &Model, il: usize, h: &[f32], sel: &[(usize, f32)]) -> Vec<f32> {
    let c = &m.cfg;
    let mut y = vec![0f32; c.n_embd];
    if sel.is_empty() { return y; }
    let t = |s: &str| m.w.layer(il, s).unwrap_or_else(|e| panic!("{e:#}"));
    let (gate, up, down) = (t("ffn_gate_exps.weight"), t("ffn_up_exps.weight"), t("ffn_down_exps.weight"));
    let (n, ff, k) = (c.n_expert, c.n_ff_exp, sel.len());
    // Gate and up of every expert in one parallel pass (gate and up share a type in all supported files).
    let gu: Vec<Tensor> = sel.iter().flat_map(|&(e, _)| [gate.expert(e, n), up.expert(e, n)]).collect();
    let mut a = vec![0f32; 2 * k * ff];
    // Gyro files: the routed experts read rotated inputs (`config::Hadamard`); the LoRA delta below reads `acts`.
    let rot = c.hadamard.as_ref();
    let hr = rot.map(|r| r.rotated(h));
    let h = hr.as_deref().unwrap_or(h);
    if gate.ty == up.ty {
        batch_rows(&gu, &[h], &mut a);
    } else {
        for (i, t) in gu.iter().enumerate() { matvec(t, h, &mut a[i * ff..(i + 1) * ff]); }
    }
    let acts: Vec<Vec<f32>> = a.chunks_exact(2 * ff).map(|g| (0..ff).map(|i| ops::silu(g[i]) * g[ff + i]).collect()).collect();
    let racts: Option<Vec<Vec<f32>>> = rot.map(|r| acts.iter().map(|a| r.rotated(a)).collect());
    let ds: Vec<Tensor> = sel.iter().map(|&(e, _)| down.expert(e, n)).collect();
    let mut o = vec![0f32; k * c.n_embd];
    batch_rows(&ds, &racts.as_ref().unwrap_or(&acts).iter().map(|v| v.as_slice()).collect::<Vec<_>>(), &mut o);
    for (j, &(e, _)) in sel.iter().enumerate() {
        m.lora_delta(&format!("blk.{il}.ffn_down_exps.weight"), &acts[j], &mut o[j * c.n_embd..(j + 1) * c.n_embd], Some(e));
    }
    for (oj, &(_, w)) in o.chunks_exact(c.n_embd).zip(sel) {
        for (yy, oo) in y.iter_mut().zip(oj) { *yy += w * oo; }
    }
    y
}

struct SendPtr<T>(*mut T);
impl<T> Copy for SendPtr<T> {}
impl<T> Clone for SendPtr<T> { fn clone(&self) -> Self { *self } }
unsafe impl<T: Send> Send for SendPtr<T> {}
unsafe impl<T: Send> Sync for SendPtr<T> {}

/// Whether the fused CPU experts support layer `il` (integer kernels for gate, up and down, no rotation).
pub fn fused_experts_supported(m: &Model, il: usize) -> bool {
    let t = |s: &str| m.w.layer(il, s).ok();
    let (Some(g), Some(u), Some(d)) = (t("ffn_gate_exps.weight"), t("ffn_up_exps.weight"), t("ffn_down_exps.weight")) else { return false };
    m.cfg.hadamard.is_none() && g.ty == u.ty && float_dot(g.ty).is_none() && float_dot(d.ty).is_none()
        && int_dot(g.ty).is_some() && int_dot(d.ty).is_some()
}

/// Claim a chunk from any ready expert, favoring the last expert this worker visited for locality.
fn claim_down(chunks: &[std::sync::atomic::AtomicUsize], cursor: &mut usize, per_expert: usize) -> Option<(usize, usize)> {
    use std::sync::atomic::Ordering::{Acquire, Relaxed};
    let mut spins = 0u32;
    loop {
        let mut pending = false;
        for expert in (*cursor..chunks.len()).chain(0..*cursor) {
            let count = &chunks[expert];
            let mut left = count.load(Acquire);
            while left != 0 && left != usize::MAX {
                match count.compare_exchange_weak(left, left - 1, Relaxed, Relaxed) {
                    Ok(_) => {
                        *cursor = expert;
                        return Some((expert, per_expert - left));
                    }
                    Err(actual) => left = actual,
                }
            }
            pending |= left == usize::MAX;
        }
        if !pending { return None; }
        // The thread finishing that expert's gate/up may have lost its core (more pool threads than free cores):
        // after a short spin, give the core back instead of holding it for a whole time slice.
        spins += 1;
        if spins < 256 { std::hint::spin_loop() } else { std::thread::yield_now() }
    }
}

/// Run `f` on the pool threads that come for it. `rayon::broadcast` waits until every pool thread has run it, so one
/// thread without a core (all logical CPUs in the pool, the thread driving the GPU spinning beside them) stalls the
/// whole layer for a time slice; here the threads that come take the work and a late one finds none left.
/// A pool with a logical CPU to spare (`--threads` below the CPU count) keeps `broadcast`: it wakes every thread at
/// once, where the parallel iterator wakes them one steal at a time and a short layer ends on fewer threads.
fn on_pool(f: impl Fn() + Sync) {
    static CPUS: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| std::thread::available_parallelism().map_or(0, |n| n.get()));
    let n = rayon::current_num_threads();
    if n < *CPUS { rayon::broadcast(|_| f()); } else { (0..n).into_par_iter().for_each(|_| f()); }
}

/// `experts` in one dispatch with no barrier between gate/up and down: the pool takes gate/up row chunks in
/// expert order from one counter; the thread that finishes an expert's last gate/up chunk makes its SwiGLU input
/// and publishes its down chunks. Workers can take those chunks while other experts finish gate/up.
/// The same dots, inputs and sums as `experts`: the same bits.
pub fn experts_fused(m: &Model, il: usize, h: &[f32], sel: &[(usize, f32)]) -> Vec<f32> {
    DecodeExpertScratch::new().run(m, il, h, sel).to_vec()
}

/// A layer of compatible gate, up and down expert banks. The native
/// model path supplies validated banks directly. Other model families
/// can opt into the same integer kernels after checking their layouts.
#[derive(Clone, Copy)]
pub(crate) struct ExpertBanks<'a> {
    gate: Tensor<'a>, up: Tensor<'a>, down: Tensor<'a>,
    count: usize,
    clamp: f32,
    /// Per expert, copies of its gate, up and down bytes to read instead of the banks (a host cache).
    local: Option<&'a [Option<Local<'a>>]>,
}

/// A copy of one expert's gate, up and down bytes. While a matrix is still
/// being read its count is nonzero; the kernels wait for zero before use.
#[derive(Clone, Copy)]
pub(crate) struct Local<'a> {
    pub(crate) data: [&'a [u8]; 3],
    pub(crate) pending: [Option<&'a std::sync::atomic::AtomicU32>; 3],
}

impl Local<'_> {
    fn ready(&self, which: std::ops::Range<usize>) -> bool {
        self.pending[which].iter().flatten().all(|p| p.load(std::sync::atomic::Ordering::Acquire) == 0)
    }

    fn wait(&self, which: std::ops::Range<usize>) {
        let mut spins = 0u32;
        while !self.ready(which.clone()) {
            spins += 1;
            if spins < 128 { std::hint::spin_loop() } else { std::thread::yield_now() }
        }
    }
}

impl<'a> ExpertBanks<'a> {
    fn model(m: &'a Model, il: usize) -> Self {
        let t = |s: &str| m.w.layer(il, s).unwrap_or_else(|e| panic!("{e:#}"));
        Self { gate: t("ffn_gate_exps.weight"), up: t("ffn_up_exps.weight"), down: t("ffn_down_exps.weight"),
               count: m.cfg.n_expert, clamp: 0.0, local: None }
    }

    pub(crate) fn checked([gate, up, down]: [Tensor<'a>; 3], count: usize, clamp: f32) -> Option<Self> {
        if count == 0 || gate.cols == 0 || down.cols == 0 || gate.ty != up.ty || gate.cols != up.cols
            || gate.rows != up.rows || down.cols.checked_mul(count)? != gate.rows || gate.cols.checked_mul(count)? != down.rows {
            return None;
        }
        for t in [gate, up, down] {
            if !t.cols.is_multiple_of(t.ty.block_elems()) || t.data.len() != t.rows.checked_mul(t.row_bytes())?
                || int_dot(t.ty).is_none() || float_dot(t.ty).is_some() { return None; }
        }
        Some(Self { gate, up, down, count, clamp, local: None })
    }

    /// These banks, reading expert `e` from `local[e]` when set. Each copy
    /// must have exactly the bytes of that expert's slice of each bank.
    pub(crate) fn with_local<'b>(self, local: &'b [Option<Local<'b>>]) -> ExpertBanks<'b> where 'a: 'b {
        assert_eq!(local.len(), self.count);
        for (e, l) in local.iter().enumerate() {
            if let Some(l) = l {
                for (t, d) in [self.gate, self.up, self.down].iter().zip(l.data) { assert_eq!(t.expert(e, self.count).data.len(), d.len()); }
            }
        }
        ExpertBanks { local: Some(local), ..self }
    }

    /// Gate, up and down of expert `e`.
    #[inline]
    fn matrices(&self, e: usize) -> [Tensor<'a>; 3] {
        let n = self.count;
        let mut m = [self.gate.expert(e, n), self.up.expert(e, n), self.down.expert(e, n)];
        if let Some(Some(l)) = self.local.map(|l| &l[e]) {
            for (t, d) in m.iter_mut().zip(l.data) { t.data = d; }
        }
        m
    }

    /// Whether gate and up of expert `e` can be read now.
    fn gate_up_ready(&self, e: usize) -> bool { self.local.and_then(|l| l[e]).is_none_or(|l| l.ready(0..2)) }

    /// Wait until matrices `which` (0 gate, 1 up, 2 down) of expert `e` are in place.
    #[inline]
    fn wait(&self, e: usize, which: std::ops::Range<usize>) {
        if let Some(Some(l)) = self.local.map(|l| &l[e]) { l.wait(which); }
    }

    /// Work order over `experts`: those ready now first, else as given.
    fn ready_first(&self, experts: impl Iterator<Item = usize>) -> Vec<usize> {
        let mut order: Vec<(bool, usize)> = experts.enumerate().map(|(j, e)| (!self.gate_up_ready(e), j)).collect();
        if self.local.is_some() { order.sort(); }
        order.into_iter().map(|(_, j)| j).collect()
    }

    #[inline]
    fn activate(self, gate: f32, up: f32) -> f32 {
        if self.clamp > 1e-6 {
            ops::silu(gate.min(self.clamp)) * up.clamp(-self.clamp, self.clamp)
        } else { ops::silu(gate) * up }
    }

    // DeepSeek calls this from a Rayon join, concurrently with copies and
    // kernels on the GPU. A broadcast would wait for that GPU worker.
    fn workers(joined: bool, f: impl Fn() + Sync) {
        if joined {
            (0..rayon::current_num_threads()).into_par_iter().for_each(|_| f());
        } else { on_pool(f); }
    }
}

/// Host cache copies (`Model::host_cache`) of the routed experts (id, tokens routed to it) of layer `il` that missed
/// VRAM, for `ExpertBanks::with_local`, and the pins that keep them. Reads are queued gate and up of every expert
/// first, then the downs. Of a prompt (`nt` over 16 tokens) only the experts at least twice as popular as average
/// among its tokens are kept as recent, so one prompt cannot flush the experts decode keeps using. None without a cache.
fn host_copies<'m>(m: &'m Model, il: usize, experts: impl Iterator<Item = (usize, usize)>, nt: usize)
    -> Option<(Vec<Option<Local<'m>>>, crate::experts::host::Pins<'m>)> {
    let host = m.host_cache()?;
    let (n, used) = (m.cfg.n_expert, m.cfg.n_expert_used.max(1));
    let banks = ExpertBanks::model(m, il);
    let experts = experts.collect::<Vec<_>>();
    let mut local = experts.iter().map(|&(e, _)| Local { data: banks.matrices(e).map(|t| t.data), pending: [None; 3] }).collect::<Vec<_>>();
    let mut at = (0..experts.len()).flat_map(|i| (0..3).map(move |j| (i, j))).collect::<Vec<_>>();
    at.sort_by_key(|&(i, j)| (j == 2, i));
    let data = at.iter().map(|&(i, j)| local[i].data[j]).collect::<Vec<_>>();
    let keep = at.iter().map(|&(i, _)| nt <= 16 || experts[i].1 * n >= 2 * nt * used).collect::<Vec<_>>();
    let (copies, pins) = host.fetch(&data, &keep);
    for (&(i, j), (d, p)) in at.iter().zip(copies) {
        local[i].data[j] = d;
        local[i].pending[j] = p;
    }
    let mut table = vec![None; n];
    for (&(e, _), l) in experts.iter().zip(local) { table[e] = Some(l); }
    Some((table, pins))
}

/// Buffers owned by one decode worker and reused across MoE layers.
pub struct DecodeExpertScratch {
    gate_up: Vec<f32>,
    output: Vec<f32>,
    combined: Vec<f32>,
    input: Vec<Q8K>,
    #[cfg(target_feature = "avx2")]
    input_iq4xs: Vec<avx2::Iq4XsQ8>,
    activation: Vec<Q8K>,
    left: Vec<std::sync::atomic::AtomicUsize>,
    down_chunks: Vec<std::sync::atomic::AtomicUsize>,
}

impl DecodeExpertScratch {
    pub fn new() -> Self {
        Self {
            gate_up: Vec::new(), output: Vec::new(), combined: Vec::new(),
            input: Vec::new(),
            #[cfg(target_feature = "avx2")]
            input_iq4xs: Vec::new(),
            activation: Vec::new(), left: Vec::new(), down_chunks: Vec::new(),
        }
    }

    pub fn run(&mut self, m: &Model, il: usize, h: &[f32], sel: &[(usize, f32)]) -> &[f32] {
        if sel.is_empty() {
            self.combined.resize(m.cfg.n_embd, 0.0);
            self.combined.fill(0.0);
            return &self.combined;
        }
        let copies = host_copies(m, il, sel.iter().map(|&(e, _)| (e, 1)), 1);
        let banks = ExpertBanks::model(m, il);
        match &copies {
            Some((local, _)) => self.run_inner(banks.with_local(local), h, sel, Some((m, il))),
            None => self.run_inner(banks, h, sel, Some((m, il))),
        }
    }

    pub(crate) fn run_banks(&mut self, banks: ExpertBanks, h: &[f32], sel: &[(usize, f32)]) -> &[f32] {
        assert_eq!(h.len(), banks.gate.cols);
        assert!(sel.iter().all(|&(i, _)| i < banks.count));
        self.run_inner(banks, h, sel, None)
    }

    fn run_inner(&mut self, banks: ExpertBanks, h: &[f32], sel: &[(usize, f32)], model: Option<(&Model, usize)>) -> &[f32] {
        use std::sync::atomic::{AtomicUsize, Ordering::{Relaxed, Release, AcqRel}};
        let ExpertBanks { gate, down, .. } = banks;
        let (ff, ne, k) = (down.cols, gate.cols, sel.len());
        self.combined.resize(ne, 0.0);
        self.combined.fill(0.0);
        if k == 0 { return &self.combined; }
        let (dg, dd) = (int_dot(gate.ty).unwrap(), int_dot(down.ty).unwrap());
        self.input.clear();
        self.input.extend(h.chunks(256).map(quantize_q8k_block));
        let xq = &self.input;
        let (gu_rows, down_rows) = (128usize, 128usize);
        let (ga, da) = ((2 * ff).div_ceil(gu_rows), ne.div_ceil(down_rows));
        let blocks = ff.div_ceil(256);
        self.gate_up.resize(self.gate_up.len().max(2 * k * ff), 0.0);
        self.output.resize(self.output.len().max(k * ne), 0.0);
        self.activation.resize_with(self.activation.len().max(k * blocks), || Q8K::ZERO);
        self.left.resize_with(self.left.len().max(k), || AtomicUsize::new(0));
        self.down_chunks.resize_with(self.down_chunks.len().max(k), || AtomicUsize::new(0));
        let (left, down_chunks) = (&self.left[..k], &self.down_chunks[..k]);
        for counter in left { counter.store(ga, Relaxed); }
        for counter in down_chunks { counter.store(usize::MAX, Relaxed); }
        let (ap, op, aq) = (SendPtr(self.gate_up.as_mut_ptr()), SendPtr(self.output.as_mut_ptr()), SendPtr(self.activation.as_mut_ptr()));
        let next_a = AtomicUsize::new(0);
        let (rbg, rbd) = (gate.row_bytes(), down.row_bytes());
        #[cfg(target_feature = "avx2")]
        let use_iq4xs = gate.ty == GgmlType::IQ4XS && uses_avx2_dot(dg, avx2::dot_iq4xs);
        #[cfg(target_feature = "avx2")]
        let xq_iq4xs: Option<&[avx2::Iq4XsQ8]> = if use_iq4xs {
            avx2::pack_iq4xs_q8k_into(xq, &mut self.input_iq4xs);
            Some(&self.input_iq4xs)
        } else { None };
        #[cfg(target_feature = "avx2")]
        let use_q4k_down = down.ty == GgmlType::Q4K && uses_avx2_dot(dd, avx2::dot_q4k);
        // Copies still being read go last; the sum below keeps the router's order.
        let order = banks.ready_first(sel.iter().map(|s| s.0));
        ExpertBanks::workers(model.is_none(), || {
            let (ap, op, aq) = (ap, op, aq);
            loop {
                let i = next_a.fetch_add(1, Relaxed);
                if i >= k * ga { break; }
                let (j, ch) = (order[i / ga], i % ga);
                let e = sel[j].0;
                banks.wait(e, 0..2);
                let [ge, ue, _] = banks.matrices(e);
                let r_start = ch * gu_rows;
                let r_end = ((ch + 1) * gu_rows).min(2 * ff);
                #[cfg(target_feature = "avx2")]
                if let Some(xqp) = xq_iq4xs {
                    let mut r = r_start;
                    while r < r_end {
                        let (t, rr, lim) = if r < ff { (&ge, r, r_end.min(ff) - r) } else { (&ue, r - ff, r_end - r) };
                        let mut k2 = 0;
                        while k2 + 2 <= lim {
                            let off0 = (rr + k2) * rbg;
                            let off1 = off0 + rbg;
                            let [v0, v1] = avx2::dot2_iq4xs_packed(&t.data[off0..off0 + rbg], &t.data[off1..off1 + rbg], xqp);
                            unsafe {
                                *ap.0.add(2 * j * ff + r + k2) = v0 * t.scale;
                                *ap.0.add(2 * j * ff + r + k2 + 1) = v1 * t.scale;
                            }
                            k2 += 2;
                        }
                        if k2 < lim {
                            let off = (rr + k2) * rbg;
                            unsafe { *ap.0.add(2 * j * ff + r + k2) = avx2::dot_iq4xs_packed(&t.data[off..off + rbg], xqp) * t.scale; }
                        }
                        r += lim;
                    }
                } else {
                    for r in r_start..r_end {
                        // rows 0..ff are gate, ff..2ff up: a[2 j ff + r] as in `experts`
                        let (t, rr) = if r < ff { (&ge, r) } else { (&ue, r - ff) };
                        unsafe { *ap.0.add(2 * j * ff + r) = dg(&t.data[rr * rbg..(rr + 1) * rbg], xq) * t.scale; }
                    }
                }
                #[cfg(not(target_feature = "avx2"))]
                for r in r_start..r_end {
                    let (t, rr) = if r < ff { (&ge, r) } else { (&ue, r - ff) };
                    unsafe { *ap.0.add(2 * j * ff + r) = dg(&t.data[rr * rbg..(rr + 1) * rbg], xq) * t.scale; }
                }
                if left[j].fetch_sub(1, AcqRel) == 1 {
                    let g = unsafe { std::slice::from_raw_parts(ap.0.add(2 * j * ff), 2 * ff) };
                    // Only the last gate/up task writes this expert's activation. The release
                    // below publishes the complete slice to all its down tasks.
                    let act = unsafe { std::slice::from_raw_parts_mut(aq.0.add(j * blocks), blocks) };
                    let (gate, up) = g.split_at(ff);
                    for ((gate, up), dst) in gate.chunks(256).zip(up.chunks(256)).zip(act) {
                        let mut values = [0.0; 256];
                        for ((v, &g), &u) in values.iter_mut().zip(gate).zip(up) { *v = banks.activate(g, u); }
                        *dst = quantize_q8k_block(&values[..gate.len()]);
                    }
                    down_chunks[j].store(da, Release);
                }
            }
            let mut cursor = 0;
            while let Some((j, ch)) = claim_down(down_chunks, &mut cursor, da) {
                banks.wait(sel[j].0, 2..3);
                let [_, _, de] = banks.matrices(sel[j].0);
                let x = unsafe { std::slice::from_raw_parts(aq.0.add(j * blocks), blocks) };
                let r_start = ch * down_rows;
                let r_end = ((ch + 1) * down_rows).min(ne);
                #[cfg(target_feature = "avx2")]
                if use_q4k_down {
                    let mut r = r_start;
                    while r + 2 <= r_end {
                        let off0 = r * rbd;
                        let off1 = off0 + rbd;
                        let [v0, v1] = avx2::dot2_rows_q4k(&de.data[off0..off0 + rbd], &de.data[off1..off1 + rbd], x);
                        unsafe {
                            *op.0.add(j * ne + r) = v0 * de.scale;
                            *op.0.add(j * ne + r + 1) = v1 * de.scale;
                        }
                        r += 2;
                    }
                    if r < r_end {
                        unsafe { *op.0.add(j * ne + r) = dd(&de.data[r * rbd..(r + 1) * rbd], x) * de.scale; }
                    }
                } else {
                    for r in r_start..r_end { unsafe { *op.0.add(j * ne + r) = dd(&de.data[r * rbd..(r + 1) * rbd], x) * de.scale; } }
                }
                #[cfg(not(target_feature = "avx2"))]
                for r in r_start..r_end { unsafe { *op.0.add(j * ne + r) = dd(&de.data[r * rbd..(r + 1) * rbd], x) * de.scale; } }
            }
        });
        if let Some((m, il)) = model && !m.loras.is_empty() {
            let name = format!("blk.{il}.ffn_down_exps.weight");
            for (j, &(e, _)) in sel.iter().enumerate() {
                let g = &self.gate_up[2 * j * ff..2 * (j + 1) * ff];
                let act: Vec<f32> = (0..ff).map(|i| ops::silu(g[i]) * g[ff + i]).collect();
                m.lora_delta(&name, &act, &mut self.output[j * ne..(j + 1) * ne], Some(e));
            }
        }
        for (oj, &(_, w)) in self.output.chunks_exact(ne).zip(sel) {
            for (yy, oo) in self.combined.iter_mut().zip(oj) { *yy += w * oo; }
        }
        &self.combined
    }
}

/// Dot one weight row with `len` activations produced by `xq_at(j)`, preserving each individual dot's bits.
#[inline(always)]
fn row_group_with<'a>(
    w: &[u8], len: usize, xq_at: impl Fn(usize) -> &'a [Q8K], o: &mut [f32], scale: f32,
    dot: fn(&[u8], &[Q8K]) -> f32, dot4: Option<fn(&[u8], [&[Q8K]; 4]) -> [f32; 4]>, dot8: Option<fn(&[u8], [&[Q8K]; 8]) -> [f32; 8]>,
    off: Option<(fn(&[u8], [&[Q8K]; 16]) -> [f32; 16], fn(&[u8], [&[Q8K]; 8]) -> [f32; 8], &[Vec<Q8K>], &[usize])>,
    d16: Option<fn(&[u8], [&[Q8K]; 16]) -> [f32; 16]>,
) {
    let mut j = 0;
    if let Some((d16o, d8o, xf, g)) = off {
        while j + 16 <= len {
            let v = d16o(w, std::array::from_fn(|i| &xf[g[j + i]][..]));
            for i in 0..16 { o[j + i] = v[i] * scale; }
            j += 16;
        }
        // A single dot is cheaper for one token. For 10–15, one padded sixteen-token call
        // decodes the weights once. Nine tokens use eight and one.
        let tail = len - j;
        if tail >= 10 {
            let v = d16o(w, std::array::from_fn(|i| &xf[g[j + i.min(tail - 1)]][..]));
            for i in 0..tail { o[j + i] = v[i] * scale; }
        } else if tail >= 2 {
            let used = tail.min(8);
            let v = d8o(w, std::array::from_fn(|i| &xf[g[j + i.min(used - 1)]][..]));
            for i in 0..used { o[j + i] = v[i] * scale; }
            j += used;
        }
        if len - j == 1 { o[j] = dot(w, xq_at(j)) * scale; }
        return;
    }
    if let Some(dot16) = d16 {
        while j + 16 <= len {
            let v = dot16(w, std::array::from_fn(|i| xq_at(j + i)));
            for i in 0..16 { o[j + i] = v[i] * scale; }
            j += 16;
        }
    }
    if let Some(dot8) = dot8 {
        while j + 8 <= len {
            let v = dot8(w, std::array::from_fn(|i| xq_at(j + i)));
            for i in 0..8 { o[j + i] = v[i] * scale; }
            j += 8;
        }
    }
    if let Some(dot4) = dot4 {
        while j + 4 <= len {
            let v = dot4(w, [xq_at(j), xq_at(j + 1), xq_at(j + 2), xq_at(j + 3)]);
            for i in 0..4 { o[j + i] = v[i] * scale; }
            j += 4;
        }
    }
    for j in j..len { o[j] = dot(w, xq_at(j)) * scale; }
}

/// Dot one weight row with the group's activations, preserving each individual dot's bits.
#[inline]
fn row_group(w: &[u8], g: &[usize], xq: &[Vec<Q8K>], o: &mut [f32], scale: f32,
             dot: fn(&[u8], &[Q8K]) -> f32, dot4: Option<fn(&[u8], [&[Q8K]; 4]) -> [f32; 4]>, dot8: Option<fn(&[u8], [&[Q8K]; 8]) -> [f32; 8]>,
             off: Option<(fn(&[u8], [&[Q8K]; 16]) -> [f32; 16], fn(&[u8], [&[Q8K]; 8]) -> [f32; 8], &[Vec<Q8K>])>,
             d16: Option<fn(&[u8], [&[Q8K]; 16]) -> [f32; 16]>) {
    row_group_with(w, g.len(), |j| &xq[g[j]], o, scale, dot, dot4, dot8, off.map(|(a, b, xf)| (a, b, xf, g)), d16);
}

/// `expert_rows` (the grouped path, integer kernels) in one dispatch, as `experts_fused` does one token: gate/up chunks
/// of each expert's rows for all its tokens in expert order from one counter; the thread that finishes an expert's
/// last chunk makes the SwiGLU inputs of its tokens, which opens that expert's down chunks. The same kernels in the
/// same order per row as `group_rows`: the bits of `expert_rows`. None where it does not apply.
pub fn expert_rows_fused(m: &Model, il: usize, hs: &[Vec<f32>], pairs: &[(usize, usize, f32)]) -> Option<Vec<f32>> {
    if pairs.is_empty() || !fused_experts_supported(m, il) {
        return None;
    }
    let mut scratch = MultiExpertScratch::new();
    scratch.run_fused_pairs(m, il, hs, pairs);
    let (ff, ne, k) = (m.cfg.n_ff_exp, m.cfg.n_embd, pairs.len());
    // Back to pair order: pair p is input j of group g, its row r at down_out[ne * at + r * gl + j].
    let mut o = vec![0f32; k * ne];
    if k <= 32 {
        for (o, &(at, gl, j)) in o.chunks_exact_mut(ne).zip(&scratch.loc[..k]) {
            for (r, v) in o.iter_mut().enumerate() { *v = scratch.down_out[ne * at + r * gl + j]; }
        }
    } else {
        let dtmp = &scratch.down_out;
        o.par_chunks_mut(ne).zip(&scratch.loc[..k]).for_each(|(o, &(at, gl, j))| {
            for (r, v) in o.iter_mut().enumerate() { *v = dtmp[ne * at + r * gl + j]; }
        });
    }
    if !m.loras.is_empty() {
        let name = format!("blk.{il}.ffn_down_exps.weight");
        for (oj, (&(at, gl, j), &(_, e, _))) in o.chunks_exact_mut(ne).zip(scratch.loc[..k].iter().zip(pairs)) {
            let act: Vec<f32> = (0..ff).map(|i| ops::silu(scratch.gate_up[2 * ff * at + i * gl + j]) * scratch.gate_up[2 * ff * at + ff * gl + i * gl + j]).collect();
            m.lora_delta(&name, &act, oj, Some(e));
        }
    }
    Some(o)
}

/// Reusable scratch buffers for multi-token verify (`nt > 1`) CPU expert execution in `CpuWorker`.
/// Shares the exact fused compute core with `expert_rows_fused` while reusing heap buffers across
/// layers and fusing the final weighted scatter into `ys` (bit-identical to `experts_multi`).
pub struct MultiExpertScratch {
    pairs: Vec<(usize, usize, f32)>,
    order: Vec<usize>,
    g_exp: Vec<usize>,
    g_start: Vec<usize>,
    g_len: Vec<usize>,
    toks_flat: Vec<usize>,
    loc: Vec<(usize, usize, usize)>,
    gate_up: Vec<f32>,
    down_out: Vec<f32>,
    ys: Vec<f32>,
    xq: Vec<Vec<Q8K>>,
    xqf: Vec<Vec<Q8K>>,
    #[cfg(target_feature = "avx2")]
    xq_iq4xs: Vec<Vec<avx2::Iq4XsQ8>>,
    activation: Vec<Q8K>,
    left: Vec<std::sync::atomic::AtomicUsize>,
    down_chunks: Vec<std::sync::atomic::AtomicUsize>,
}

impl MultiExpertScratch {
    pub fn new() -> Self {
        Self {
            pairs: Vec::new(), order: Vec::new(), g_exp: Vec::new(), g_start: Vec::new(), g_len: Vec::new(),
            toks_flat: Vec::new(), loc: Vec::new(), gate_up: Vec::new(), down_out: Vec::new(), ys: Vec::new(),
            xq: Vec::new(), xqf: Vec::new(),
            #[cfg(target_feature = "avx2")]
            xq_iq4xs: Vec::new(),
            activation: Vec::new(), left: Vec::new(), down_chunks: Vec::new(),
        }
    }

    /// Execute the grouped fused gate/up -> SwiGLU+Q8K -> down pass for `pairs` into `self.gate_up`,
    /// `self.down_out`, and `self.loc[..pairs.len()]`. Shared by `expert_rows_fused` and `Self::run`.
    fn run_fused_pairs(&mut self, m: &Model, il: usize, hs: &[Vec<f32>], pairs: &[(usize, usize, f32)]) {
        let mut counts = std::collections::BTreeMap::<usize, usize>::new();
        for &(_, e, _) in pairs { *counts.entry(e).or_default() += 1; }
        let copies = host_copies(m, il, counts.into_iter(), hs.len());
        let banks = ExpertBanks::model(m, il);
        match &copies {
            Some((local, _)) => self.run_bank_pairs(banks.with_local(local), hs, pairs, false),
            None => self.run_bank_pairs(banks, hs, pairs, false),
        }
    }

    /// One group per expert, preserving its original token order. Keep
    /// the row transpose here so the caller can still mix CPU and device
    /// contributions in the router's order.
    pub(crate) fn grouped_banks(&mut self, banks: ExpertBanks, hs: &[Vec<f32>], pairs: &[(usize, usize, f32)]) -> Vec<(usize, Vec<f32>)> {
        if pairs.is_empty() { return vec![]; }
        assert!(hs.iter().all(|h| h.len() == banks.gate.cols));
        assert!(pairs.iter().all(|&(t, e, _)| t < hs.len() && e < banks.count));
        self.run_bank_pairs(banks, hs, pairs, true);
        let width = banks.gate.cols;
        self.g_exp.par_iter().enumerate().map(|(i, &e)| {
            let (at, n) = (self.g_start[i], self.g_len[i]);
            let rows = &self.down_out[width * at..width * (at + n)];
            let mut out = vec![0.0; rows.len()];
            for (j, dst) in out.chunks_exact_mut(width).enumerate() {
                for (v, &x) in dst.iter_mut().zip(rows[j..].iter().step_by(n)) { *v = x; }
            }
            (e, out)
        }).collect()
    }

    fn run_bank_pairs(&mut self, banks: ExpertBanks, hs: &[Vec<f32>], pairs: &[(usize, usize, f32)], joined: bool) {
        use std::sync::atomic::{AtomicUsize, Ordering::{Relaxed, Release, AcqRel}};
        let ExpertBanks { gate, down, .. } = banks;
        let (ff, ne, k) = (down.cols, gate.cols, pairs.len());

        self.order.clear();
        self.order.extend(0..k);
        self.order.sort_by_key(|&p| pairs[p].1);

        self.g_exp.clear();
        self.g_start.clear();
        self.g_len.clear();
        self.toks_flat.clear();
        self.loc.resize(k, (0, 0, 0));
        let mut idx = 0;
        let mut at = 0;
        while idx < k {
            let exp = pairs[self.order[idx]].1;
            let mut end = idx + 1;
            while end < k && pairs[self.order[end]].1 == exp { end += 1; }
            let gl = end - idx;
            self.g_exp.push(exp);
            self.g_start.push(at);
            self.g_len.push(gl);
            for j in 0..gl {
                let p = self.order[idx + j];
                self.toks_flat.push(pairs[p].0);
                self.loc[p] = (at, gl, j);
            }
            at += gl;
            idx = end;
        }
        let ng = self.g_exp.len();

        if self.xq.len() < hs.len() { self.xq.resize_with(hs.len(), Vec::new); }
        if hs.len() <= 4 {
            for (dst, h) in self.xq.iter_mut().zip(hs.iter()) {
                dst.clear();
                dst.extend(h.chunks(256).map(quantize_q8k_block));
            }
        } else {
            self.xq[..hs.len()].par_iter_mut().zip(hs.par_iter()).for_each(|(dst, h)| {
                dst.clear();
                dst.extend(h.chunks(256).map(quantize_q8k_block));
            });
        }

        let (dg, dg4, dg8) = (int_dot(gate.ty).unwrap(), int_dot4(gate.ty), int_dot8(gate.ty));
        let dgo = int_dot16_off(gate.ty).zip(int_dot8_off(gate.ty));
        if dgo.is_some() {
            if self.xqf.len() < hs.len() { self.xqf.resize_with(hs.len(), Vec::new); }
            if hs.len() <= 4 {
                for (dst, x) in self.xqf.iter_mut().zip(self.xq.iter().take(hs.len())) {
                    dst.clear();
                    dst.extend(x.iter().map(flip));
                }
            } else {
                self.xqf[..hs.len()].par_iter_mut().zip(self.xq[..hs.len()].par_iter()).for_each(|(dst, x)| {
                    dst.clear();
                    dst.extend(x.iter().map(flip));
                });
            }
        }
        let (dd, dd4, dd8, dd16) = (int_dot(down.ty).unwrap(), int_dot4(down.ty), int_dot8(down.ty), int_dot16(down.ty));

        #[cfg(target_feature = "avx2")]
        let use_iq4xs = gate.ty == GgmlType::IQ4XS && uses_avx2_dot(dg, avx2::dot_iq4xs);
        #[cfg(target_feature = "avx2")]
        let pack_iq4xs = use_iq4xs && self.g_len.iter().any(|&gl| gl == 1);
        #[cfg(target_feature = "avx2")]
        if pack_iq4xs {
            if self.xq_iq4xs.len() < hs.len() { self.xq_iq4xs.resize_with(hs.len(), Vec::new); }
            for (dst, x) in self.xq_iq4xs.iter_mut().zip(self.xq.iter().take(hs.len())) {
                avx2::pack_iq4xs_q8k_into(x, dst);
            }
        }
        #[cfg(target_feature = "avx2")]
        let use_q4k_down = down.ty == GgmlType::Q4K && uses_avx2_dot(dd, avx2::dot_q4k);

        let ch_gu: usize = if hs.len() <= 4 { 128 } else { 32 };
        let ch_dn: usize = if hs.len() <= 4 { 128 } else { 32 };
        let (ga, da) = ((2 * ff).div_ceil(ch_gu), ne.div_ceil(ch_dn));
        let act_blocks = ff.div_ceil(256);

        self.gate_up.resize(self.gate_up.len().max(2 * k * ff), 0.0);
        self.down_out.resize(self.down_out.len().max(k * ne), 0.0);
        self.activation.resize_with(self.activation.len().max(k * act_blocks), || Q8K::ZERO);
        self.left.resize_with(self.left.len().max(ng), || AtomicUsize::new(0));
        self.down_chunks.resize_with(self.down_chunks.len().max(ng), || AtomicUsize::new(0));
        let (left, down_chunks) = (&self.left[..ng], &self.down_chunks[..ng]);
        for c_l in left { c_l.store(ga, Relaxed); }
        for c_d in down_chunks { c_d.store(usize::MAX, Relaxed); }

        let (tp, dp, aq) = (SendPtr(self.gate_up.as_mut_ptr()), SendPtr(self.down_out.as_mut_ptr()), SendPtr(self.activation.as_mut_ptr()));
        let next_a = AtomicUsize::new(0);
        let (rbg, rbd) = (gate.row_bytes(), down.row_bytes());
        let (g_exp, g_start, g_len, toks_flat) = (&self.g_exp, &self.g_start, &self.g_len, &self.toks_flat);
        let xq = &self.xq[..hs.len()];
        let xqf_slice = if dgo.is_some() { &self.xqf[..hs.len()] } else { &[] };
        #[cfg(target_feature = "avx2")]
        let xq_iq4xs = if pack_iq4xs { &self.xq_iq4xs[..hs.len()] } else { &[] };

        let order = banks.ready_first(g_exp.iter().copied());
        ExpertBanks::workers(joined, || {
            let (tp, dp, aq) = (tp, dp, aq);
            loop {
                let i = next_a.fetch_add(1, Relaxed);
                if i >= ng * ga { break; }
                let (gi, ch) = (order[i / ga], i % ga);
                let (e, at, gl) = (g_exp[gi], g_start[gi], g_len[gi]);
                let gtoks = &toks_flat[at..at + gl];
                banks.wait(e, 0..2);
                let [ge, ue, _] = banks.matrices(e);
                let r_start = ch * ch_gu;
                let r_end = ((ch + 1) * ch_gu).min(2 * ff);

                #[cfg(target_feature = "avx2")]
                if use_iq4xs && gl <= 4 {
                    if gl == 1 {
                        let x0 = &xq_iq4xs[gtoks[0]];
                        let mut r = r_start;
                        while r < r_end {
                            let (t, rr, lim) = if r < ff { (&ge, r, r_end.min(ff) - r) } else { (&ue, r - ff, r_end - r) };
                            let mut k2 = 0;
                            while k2 + 2 <= lim {
                                let off0 = (rr + k2) * rbg;
                                let off1 = off0 + rbg;
                                let [v0, v1] = avx2::dot2_iq4xs_packed(&t.data[off0..off0 + rbg], &t.data[off1..off1 + rbg], x0);
                                unsafe {
                                    *tp.0.add(2 * ff * at + r + k2) = v0 * t.scale;
                                    *tp.0.add(2 * ff * at + r + k2 + 1) = v1 * t.scale;
                                }
                                k2 += 2;
                            }
                            if k2 < lim {
                                let off = (rr + k2) * rbg;
                                unsafe { *tp.0.add(2 * ff * at + r + k2) = avx2::dot_iq4xs_packed(&t.data[off..off + rbg], x0) * t.scale; }
                            }
                            r += lim;
                        }
                    } else if gl == 2 {
                        let xs = [&xq[gtoks[0]][..], &xq[gtoks[1]][..]];
                        for r in r_start..r_end {
                            let (t, rr) = if r < ff { (&ge, r) } else { (&ue, r - ff) };
                            let v = avx2::dot_iq4xs_n(&t.data[rr * rbg..(rr + 1) * rbg], xs);
                            unsafe {
                                let o = tp.0.add(2 * ff * at + r * 2);
                                *o = v[0] * t.scale;
                                *o.add(1) = v[1] * t.scale;
                            }
                        }
                    } else if gl == 3 {
                        let xs = [&xq[gtoks[0]][..], &xq[gtoks[1]][..], &xq[gtoks[2]][..]];
                        for r in r_start..r_end {
                            let (t, rr) = if r < ff { (&ge, r) } else { (&ue, r - ff) };
                            let v = avx2::dot_iq4xs_n(&t.data[rr * rbg..(rr + 1) * rbg], xs);
                            unsafe {
                                let o = tp.0.add(2 * ff * at + r * 3);
                                *o = v[0] * t.scale;
                                *o.add(1) = v[1] * t.scale;
                                *o.add(2) = v[2] * t.scale;
                            }
                        }
                    } else {
                        let xs = [&xq[gtoks[0]][..], &xq[gtoks[1]][..], &xq[gtoks[2]][..], &xq[gtoks[3]][..]];
                        for r in r_start..r_end {
                            let (t, rr) = if r < ff { (&ge, r) } else { (&ue, r - ff) };
                            let v = avx2::dot_iq4xs_n(&t.data[rr * rbg..(rr + 1) * rbg], xs);
                            unsafe {
                                let o = tp.0.add(2 * ff * at + r * 4);
                                for j in 0..4 { *o.add(j) = v[j] * t.scale; }
                            }
                        }
                    }
                } else {
                    for r in r_start..r_end {
                        let (t, rr) = if r < ff { (&ge, r) } else { (&ue, r - ff) };
                        let o = unsafe { std::slice::from_raw_parts_mut(tp.0.add(2 * ff * at + r * gl), gl) };
                        row_group(&t.data[rr * rbg..(rr + 1) * rbg], gtoks, xq, o, t.scale, dg, dg4, dg8, dgo.map(|(a, b)| (a, b, xqf_slice)), None);
                    }
                }
                #[cfg(not(target_feature = "avx2"))]
                for r in r_start..r_end {
                    let (t, rr) = if r < ff { (&ge, r) } else { (&ue, r - ff) };
                    let o = unsafe { std::slice::from_raw_parts_mut(tp.0.add(2 * ff * at + r * gl), gl) };
                    row_group(&t.data[rr * rbg..(rr + 1) * rbg], gtoks, xq, o, t.scale, dg, dg4, dg8, dgo.map(|(a, b)| (a, b, xqf_slice)), None);
                }

                if left[gi].fetch_sub(1, AcqRel) == 1 {
                    let b = unsafe { std::slice::from_raw_parts(tp.0.add(2 * ff * at), 2 * ff * gl) };
                    for j in 0..gl {
                        let dst_act = unsafe { std::slice::from_raw_parts_mut(aq.0.add((at + j) * act_blocks), act_blocks) };
                        for (bi, dst) in dst_act.iter_mut().enumerate() {
                            let i0 = bi * 256;
                            let len = (ff - i0).min(256);
                            let mut values = [0.0f32; 256];
                            for ii in 0..len {
                                let row_i = i0 + ii;
                                values[ii] = banks.activate(b[row_i * gl + j], b[(ff + row_i) * gl + j]);
                            }
                            *dst = quantize_q8k_block(&values[..len]);
                        }
                    }
                    down_chunks[gi].store(da, Release);
                }
            }
            let mut cursor = 0;
            while let Some((gi, ch)) = claim_down(down_chunks, &mut cursor, da) {
                let (e, at, gl) = (g_exp[gi], g_start[gi], g_len[gi]);
                banks.wait(e, 2..3);
                let [_, _, de] = banks.matrices(e);
                let act = unsafe { std::slice::from_raw_parts(aq.0.add(at * act_blocks), gl * act_blocks) };
                let r_start = ch * ch_dn;
                let r_end = ((ch + 1) * ch_dn).min(ne);

                #[cfg(target_feature = "avx2")]
                if use_q4k_down && gl <= 4 {
                    if gl == 1 {
                        let x0 = &act[..act_blocks];
                        let mut r = r_start;
                        while r + 2 <= r_end {
                            let off0 = r * rbd;
                            let off1 = off0 + rbd;
                            let [v0, v1] = avx2::dot2_rows_q4k(&de.data[off0..off0 + rbd], &de.data[off1..off1 + rbd], x0);
                            unsafe {
                                *dp.0.add(ne * at + r) = v0 * de.scale;
                                *dp.0.add(ne * at + r + 1) = v1 * de.scale;
                            }
                            r += 2;
                        }
                        if r < r_end {
                            unsafe { *dp.0.add(ne * at + r) = dd(&de.data[r * rbd..(r + 1) * rbd], x0) * de.scale; }
                        }
                    } else if gl == 2 {
                        let x2 = [&act[..act_blocks], &act[act_blocks..2 * act_blocks]];
                        for r in r_start..r_end {
                            let v = avx2::dot2_q4k(&de.data[r * rbd..(r + 1) * rbd], x2);
                            unsafe {
                                let o = dp.0.add(ne * at + r * 2);
                                *o = v[0] * de.scale;
                                *o.add(1) = v[1] * de.scale;
                            }
                        }
                    } else if gl == 3 {
                        let x3 = [&act[..act_blocks], &act[act_blocks..2 * act_blocks], &act[2 * act_blocks..3 * act_blocks]];
                        for r in r_start..r_end {
                            let v = avx2::dot3_q4k(&de.data[r * rbd..(r + 1) * rbd], x3);
                            unsafe {
                                let o = dp.0.add(ne * at + r * 3);
                                *o = v[0] * de.scale;
                                *o.add(1) = v[1] * de.scale;
                                *o.add(2) = v[2] * de.scale;
                            }
                        }
                    } else {
                        let x4 = [
                            &act[..act_blocks],
                            &act[act_blocks..2 * act_blocks],
                            &act[2 * act_blocks..3 * act_blocks],
                            &act[3 * act_blocks..4 * act_blocks],
                        ];
                        for r in r_start..r_end {
                            let v = avx2::dot4_q4k(&de.data[r * rbd..(r + 1) * rbd], x4);
                            unsafe {
                                let o = dp.0.add(ne * at + r * 4);
                                for j in 0..4 { *o.add(j) = v[j] * de.scale; }
                            }
                        }
                    }
                } else {
                    for r in r_start..r_end {
                        let o = unsafe { std::slice::from_raw_parts_mut(dp.0.add(ne * at + r * gl), gl) };
                        row_group_with(&de.data[r * rbd..(r + 1) * rbd], gl, |j| &act[j * act_blocks..(j + 1) * act_blocks], o, de.scale, dd, dd4, dd8, None, dd16);
                    }
                }
                #[cfg(not(target_feature = "avx2"))]
                for r in r_start..r_end {
                    let o = unsafe { std::slice::from_raw_parts_mut(dp.0.add(ne * at + r * gl), gl) };
                    row_group_with(&de.data[r * rbd..(r + 1) * rbd], gl, |j| &act[j * act_blocks..(j + 1) * act_blocks], o, de.scale, dd, dd4, dd8, None, dd16);
                }
            }
        });
    }

    /// Run fused multi-token verify for layer `il`, returning flat `[hs.len() * n_embd]` weighted sums.
    /// Returns `None` when the fused path does not apply (caller falls back to `experts_multi`).
    pub fn run(&mut self, m: &Model, il: usize, hs: &[Vec<f32>], sels: &[Vec<(usize, f32)>]) -> Option<&[f32]> {
        let ne = m.cfg.n_embd;
        if hs.is_empty() || !fused_experts_supported(m, il) || !m.loras.is_empty()
            {
            return None;
        }
        self.ys.resize(hs.len() * ne, 0.0);
        self.ys.fill(0.0);
        let mut pairs = std::mem::take(&mut self.pairs);
        pairs.clear();
        for (t, s) in sels.iter().enumerate() {
            for &(e, w) in s { pairs.push((t, e, w)); }
        }
        let k = pairs.len();
        if k == 0 {
            self.pairs = pairs;
            return Some(&self.ys[..hs.len() * ne]);
        }
        self.run_fused_pairs(m, il, hs, &pairs);
        // Fused scatter + weighted accumulation directly into `self.ys` in exact `pairs` order (bit-exact with `experts_multi`).
        for (&(t_idx, _, w), &(at, gl, j)) in pairs.iter().zip(&self.loc[..k]) {
            let dst = &mut self.ys[t_idx * ne..(t_idx + 1) * ne];
            let src = &self.down_out[ne * at..ne * (at + gl)];
            if gl == 1 {
                for (yy, &oo) in dst.iter_mut().zip(src.iter()) { *yy += w * oo; }
            } else {
                for (r, yy) in dst.iter_mut().enumerate() { *yy += w * src[r * gl + j]; }
            }
        }
        self.pairs = pairs;
        Some(&self.ys[..hs.len() * ne])
    }
}

/// `experts` for several tokens of one layer (a verify batch): ys[t] = `experts(m, il, &hs[t], &sels[t])`, bit for bit.
/// All tokens share the two parallel passes of `experts` (gate and up, then down), so a batch costs no more passes
/// than one token: a pass per expert costs more in thread wake-ups than the experts two tokens share save.
pub fn experts_multi(m: &Model, il: usize, hs: &[Vec<f32>], sels: &[Vec<(usize, f32)>]) -> Vec<Vec<f32>> {
    let c = &m.cfg;
    let mut ys = vec![vec![0f32; c.n_embd]; hs.len()];
    // (token, expert, weight) of every routed expert, in token and router order.
    let pairs: Vec<(usize, usize, f32)> = sels.iter().enumerate().flat_map(|(t, s)| s.iter().map(move |&(e, w)| (t, e, w))).collect();
    let o = expert_rows(m, il, hs, &pairs);
    for (oj, &(t, _, w)) in o.chunks_exact(c.n_embd).zip(&pairs) {
        for (yy, oo) in ys[t].iter_mut().zip(oj.iter()) { *yy += w * oo; }
    }
    ys
}

/// The output of each (token, expert, _) pair of layer `il`, unweighted, as rows of n_embd in pair order: the experts
/// of every pair in the two parallel passes of `experts_multi`.
pub fn expert_rows(m: &Model, il: usize, hs: &[Vec<f32>], pairs: &[(usize, usize, f32)]) -> Vec<f32> {
    if let Some(o) = expert_rows_fused(m, il, hs, pairs) { return o; }
    expert_rows_two_pass(m, il, hs, pairs)
}

pub fn expert_rows_two_pass(m: &Model, il: usize, hs: &[Vec<f32>], pairs: &[(usize, usize, f32)]) -> Vec<f32> {
    let c = &m.cfg;
    if pairs.is_empty() { return vec![]; }
    let t = |s: &str| m.w.layer(il, s).unwrap_or_else(|e| panic!("{e:#}"));
    let (gate, up, down) = (t("ffn_gate_exps.weight"), t("ffn_up_exps.weight"), t("ffn_down_exps.weight"));
    let (n, ff, k) = (c.n_expert, c.n_ff_exp, pairs.len());
    let gu: Vec<Tensor> = pairs.iter().flat_map(|&(_, e, _)| [gate.expert(e, n), up.expert(e, n)]).collect();
    // Gyro files: the routed experts read rotated inputs (`config::Hadamard`); the LoRA delta below reads `acts`.
    let rot = c.hadamard.as_ref();
    let hr: Option<Vec<Vec<f32>>> = rot.map(|r| hs.iter().map(|h| r.rotated(h)).collect());
    let hs = hr.as_deref().unwrap_or(hs);
    // The pairs of one expert share its weight rows, including formats with only a decoder.
    if gate.ty == up.ty {
        let mut order: Vec<usize> = (0..k).collect();
        order.sort_by_key(|&p| pairs[p].1);
        let groups: Vec<&[usize]> = order.chunk_by(|&a, &b| pairs[a].1 == pairs[b].1).collect();
        let toks: Vec<Vec<usize>> = groups.iter().map(|g| g.iter().map(|&p| pairs[p].0).collect()).collect();
        let gu: Vec<(Tensor, &[usize])> = groups.iter().zip(&toks).flat_map(|(g, t)| { let e = pairs[g[0]].1; [(gate.expert(e, n), t.as_slice()), (up.expert(e, n), t.as_slice())] }).collect();
        // Pair p is input j of group g: (group start in units of rows, group size, j).
        let mut loc = vec![(0, 0, 0); k];
        let mut at = 0;
        for g in &groups {
            for (j, &p) in g.iter().enumerate() { loc[p] = (at, g.len(), j); }
            at += g.len();
        }
        let mut tmp = vec![0f32; 2 * k * ff];
        group_rows(&gu, hs, &mut tmp);
        // tmp: per group, gate then up, ff rows each of the group's inputs.
        let acts: Vec<Vec<f32>> = loc.par_iter().map(|&(at, gl, j)| {
            let (g, u) = (&tmp[2 * ff * at..], &tmp[2 * ff * at + ff * gl..]);
            (0..ff).map(|i| ops::silu(g[i * gl + j]) * u[i * gl + j]).collect()
        }).collect();
        let racts: Option<Vec<Vec<f32>>> = rot.map(|r| acts.iter().map(|a| r.rotated(a)).collect());
        let ds: Vec<(Tensor, &[usize])> = groups.iter().map(|g| (down.expert(pairs[g[0]].1, n), *g)).collect();
        let ne = c.n_embd;
        let mut tmp = vec![0f32; k * ne];
        group_rows(&ds, racts.as_ref().unwrap_or(&acts), &mut tmp);
        let mut o = vec![0f32; k * ne];
        o.par_chunks_mut(ne).zip(&loc).for_each(|(o, &(at, gl, j))| {
            for (r, v) in o.iter_mut().enumerate() { *v = tmp[ne * at + r * gl + j]; }
        });
        for (j, (oj, &(_, e, _))) in o.chunks_exact_mut(ne).zip(pairs).enumerate() {
            m.lora_delta(&format!("blk.{il}.ffn_down_exps.weight"), &acts[j], oj, Some(e));
        }
        return o;
    }
    let xs: Vec<&[f32]> = pairs.iter().map(|&(t, ..)| hs[t].as_slice()).collect();
    let mut a = vec![0f32; 2 * k * ff];
    if gate.ty == up.ty {
        batch_rows(&gu, &xs, &mut a);
    } else {
        for (i, t) in gu.iter().enumerate() { matvec(t, xs[i / 2], &mut a[i * ff..(i + 1) * ff]); }
    }
    let acts: Vec<Vec<f32>> = a.chunks_exact(2 * ff).map(|g| (0..ff).map(|i| ops::silu(g[i]) * g[ff + i]).collect()).collect();
    let racts: Option<Vec<Vec<f32>>> = rot.map(|r| acts.iter().map(|a| r.rotated(a)).collect());
    let ds: Vec<Tensor> = pairs.iter().map(|&(_, e, _)| down.expert(e, n)).collect();
    let mut o = vec![0f32; k * c.n_embd];
    batch_rows(&ds, &racts.as_ref().unwrap_or(&acts).iter().map(|v| v.as_slice()).collect::<Vec<_>>(), &mut o);
    for (j, (oj, &(_, e, _))) in o.chunks_exact_mut(c.n_embd).zip(pairs).enumerate() {
        m.lora_delta(&format!("blk.{il}.ffn_down_exps.weight"), &acts[j], oj, Some(e));
    }
    o
}

#[cfg(test)]
mod tests;

