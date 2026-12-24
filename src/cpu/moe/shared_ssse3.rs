use super::ssse3::{hsum, ld, q8};
use super::{Q8K, IQ1S_GRID, IQ2XXS_GRID, IQ2XS_GRID, IQ2S_GRID, IQ3XXS_GRID, IQ3S_GRID, KSIGNS_IQ2XS, KVALUES_IQ4NL};
use std::arch::x86_64::*;

fn h(b: &[u8], o: usize) -> f32 { half::f16::from_le_bytes([b[o], b[o + 1]]).to_f32() }
/// Unsigned codes times activations, pair sums to i32 (pmaddubsw then pmaddwd with ones). Codes here are at most
/// 128 and activations at most 127 in magnitude, so nothing saturates.
#[inline(always)]
unsafe fn udot(w: __m128i, q: __m128i) -> __m128i { unsafe { _mm_madd_epi16(_mm_maddubs_epi16(w, q), _mm_set1_epi16(1)) } }
/// One group of `grouped_affine_dot`: its bias and its term, added to `block_sum` in that path's order.
#[inline(always)]
fn group(block_sum: &mut f32, scale: f32, offset: f32, dot: i32, xsum: i32) {
    let bias = if offset == 0.0 { 0.0 } else { offset * xsum as f32 };
    *block_sum += scale * dot as f32 + bias;
}

/// Q4_K (`unpack_q4k`, groups of 32): codes 0..15, scale d * s, offset -(dmin * m).
#[inline(always)]
fn dotn_q4k<const N: usize>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
    let mut out = [0.0f32; N];
    unsafe {
        let m4 = _mm_set1_epi8(0xF);
        for (i, b) in row.chunks_exact(144).enumerate() {
            let (d, min, sc) = (h(b, 0), h(b, 2), &b[4..16]);
            let mut coeff = [(0f32, 0f32); 8];
            for j in 0..4 {
                let (s1, m1) = crate::quant::scale_min_k4(2 * j, sc);
                let (s2, m2) = crate::quant::scale_min_k4(2 * j + 1, sc);
                let (d1, m1, d2, m2) = (d * s1 as f32, min * m1 as f32, d * s2 as f32, min * m2 as f32);
                coeff[2 * j] = (d1, -m1);
                coeff[2 * j + 1] = (d2, -m2);
            }
            let codes: [[__m128i; 2]; 8] = std::array::from_fn(|g| {
                let (j, hi) = (g / 2, g % 2 == 1);
                let v = |k: usize| { let q = ld(b, 16 + 32 * j + 16 * k); if hi { _mm_and_si128(_mm_srli_epi16(q, 4), m4) } else { _mm_and_si128(q, m4) } };
                [v(0), v(1)]
            });
            for (o, x) in out.iter_mut().zip(xs) {
                let y = &x[i];
                let mut block_sum = 0.0f32;
                for g in 0..8 {
                    let dot = hsum(_mm_add_epi32(udot(codes[g][0], q8(y, 32 * g)), udot(codes[g][1], q8(y, 32 * g + 16))));
                    group(&mut block_sum, coeff[g].0, coeff[g].1, dot, y.bs[2 * g] as i32 + y.bs[2 * g + 1] as i32);
                }
                *o += y.d * block_sum;
            }
        }
    }
    out
}

/// IQ2_XXS (`unpack_iq2xxs`, groups of 32): codes grid * sign, scale d * (0.5 + s) * 0.25, offset 0. The grid
/// values are unsigned; their signs go onto the activations (psignb), which keeps every product.
#[inline(always)]
fn dotn_iq2xxs<const N: usize>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
    let mut out = [0.0f32; N];
    unsafe {
        let bit = _mm_set_epi8(-128, 64, 32, 16, 8, 4, 2, 1, -128, 64, 32, 16, 8, 4, 2, 1);
        let one = _mm_set1_epi8(1);
        for (i, b) in row.chunks_exact(66).enumerate() {
            let d = h(b, 0);
            let mut grid = [[_mm_setzero_si128(); 2]; 8];
            let mut sgn = [[_mm_setzero_si128(); 2]; 8];
            let mut scale = [0f32; 8];
            for ib in 0..8 {
                let (qs, aux) = (&b[2 + 8 * ib..6 + 8 * ib], u32::from_le_bytes(b[6 + 8 * ib..10 + 8 * ib].try_into().unwrap()));
                scale[ib] = d * (0.5 + (aux >> 28) as f32) * 0.25;
                for k in 0..2 {
                    let (l0, l1) = (2 * k, 2 * k + 1);
                    grid[ib][k] = _mm_set_epi64x(IQ2XXS_GRID[qs[l1] as usize] as i64, IQ2XXS_GRID[qs[l0] as usize] as i64);
                    let (s0, s1) = (KSIGNS_IQ2XS[((aux >> (7 * l0)) & 127) as usize], KSIGNS_IQ2XS[((aux >> (7 * l1)) & 127) as usize]);
                    let sb = _mm_set_epi8(s1 as i8, s1 as i8, s1 as i8, s1 as i8, s1 as i8, s1 as i8, s1 as i8, s1 as i8,
                                          s0 as i8, s0 as i8, s0 as i8, s0 as i8, s0 as i8, s0 as i8, s0 as i8, s0 as i8);
                    // -1 where the sign bit is set, else 1.
                    sgn[ib][k] = _mm_or_si128(_mm_cmpeq_epi8(_mm_and_si128(sb, bit), bit), one);
                }
            }
            for (o, x) in out.iter_mut().zip(xs) {
                let y = &x[i];
                let mut block_sum = 0.0f32;
                for ib in 0..8 {
                    let dot = hsum(_mm_add_epi32(udot(grid[ib][0], _mm_sign_epi8(q8(y, 32 * ib), sgn[ib][0])),
                                                 udot(grid[ib][1], _mm_sign_epi8(q8(y, 32 * ib + 16), sgn[ib][1]))));
                    group(&mut block_sum, scale[ib], 0.0, dot, 0);
                }
                *o += y.d * block_sum;
            }
        }
    }
    out
}

/// Q8_0 (`unpack_q8_0`, one group of 32 a block, 8 blocks a Q8_K block): signed codes, scale d, offset 0.
/// pmaddubsw takes |w| and the activations with w's sign: |w| at most 128, activations at most 127.
#[inline(always)]
fn dotn_q8_0<const N: usize>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
    let mut out = [0.0f32; N];
    unsafe {
        for (i, b) in row.chunks_exact(34).enumerate() {
            let d = h(b, 0);
            let w = [ld(b, 2), ld(b, 18)];
            let aw = [_mm_abs_epi8(w[0]), _mm_abs_epi8(w[1])];
            for (o, x) in out.iter_mut().zip(xs) {
                let (y, start) = (&x[i / 8], i % 8 * 32);
                let dot = hsum(_mm_add_epi32(udot(aw[0], _mm_sign_epi8(q8(y, start), w[0])), udot(aw[1], _mm_sign_epi8(q8(y, start + 16), w[1]))));
                let mut block_sum = 0.0f32;
                group(&mut block_sum, d, 0.0, dot, 0);
                *o += y.d * block_sum;
            }
        }
    }
    out
}

/// Sums of 16 activations times signs in {-1, 0, 1} (`g`), as four i32 lanes of four elements each.
#[inline(always)]
unsafe fn signed_sum4(q: __m128i, g: __m128i) -> __m128i { unsafe {
    _mm_madd_epi16(_mm_maddubs_epi16(_mm_set1_epi8(1), _mm_sign_epi8(q, g)), _mm_set1_epi16(1))
} }

/// IQ1_S (`unpack_iq1s`, groups of 32): codes 8 * g + delta with g in {-1, 0, 1} and one delta (±1) a group,
/// scale d * (2 s + 1) * 0.125, offset 0. A group's dot is 8 Σ g q + delta Σ q, the same integer.
#[inline(always)]
fn dotn_iq1s<const N: usize>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
    let mut out = [0.0f32; N];
    unsafe {
        for (i, b) in row.chunks_exact(50).enumerate() {
            let d = h(b, 0);
            let (mut g, mut scale, mut delta) = ([[_mm_setzero_si128(); 2]; 8], [0f32; 8], [0i32; 8]);
            for ib in 0..8 {
                let qh = u16::from_le_bytes([b[34 + 2 * ib], b[35 + 2 * ib]]) as usize;
                let dl = d * (2 * ((qh >> 12) & 7) + 1) as f32;
                scale[ib] = dl * 0.125;
                delta[ib] = if qh & 0x8000 != 0 { -1 } else { 1 };
                let gi = |l: usize| IQ1S_GRID[b[2 + 4 * ib + l] as usize | (((qh >> (3 * l)) & 7) << 8)] as i64;
                g[ib] = [_mm_set_epi64x(gi(1), gi(0)), _mm_set_epi64x(gi(3), gi(2))];
            }
            for (o, x) in out.iter_mut().zip(xs) {
                let y = &x[i];
                let mut block_sum = 0.0f32;
                for ib in 0..8 {
                    let s = hsum(_mm_add_epi32(signed_sum4(q8(y, 32 * ib), g[ib][0]), signed_sum4(q8(y, 32 * ib + 16), g[ib][1])));
                    let dot = 8 * s + delta[ib] * (y.bs[2 * ib] as i32 + y.bs[2 * ib + 1] as i32);
                    group(&mut block_sum, scale[ib], 0.0, dot, 0);
                }
                *o += y.d * block_sum;
            }
        }
    }
    out
}

/// IQ1_M (`unpack_iq1m`, groups of 8): codes 8 * g + delta with a delta (±1) a group, scale d * (2 s + 1) * 0.125
/// (one s for each pair of groups), offset 0.
#[inline(always)]
fn dotn_iq1m<const N: usize>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
    let mut out = [0.0f32; N];
    unsafe {
        for (i, b) in row.chunks_exact(56).enumerate() {
            let sc: [usize; 4] = std::array::from_fn(|k| u16::from_le_bytes([b[48 + 2 * k], b[49 + 2 * k]]) as usize);
            let d = half::f16::from_bits(((sc[0] >> 12) | ((sc[1] >> 8) & 0xF0) | ((sc[2] >> 4) & 0xF00) | (sc[3] & 0xF000)) as u16).to_f32();
            let (mut g, mut scale, mut delta) = ([[_mm_setzero_si128(); 2]; 8], [0f32; 32], [0i32; 32]);
            for ib in 0..8 {
                let mut gi = [0i64; 4];
                for l in 0..4 {
                    let dl = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3 * (l / 2))) & 7) + 1) as f32;
                    let qh = b[32 + 2 * ib + l / 2] as usize >> (4 * (l % 2));
                    gi[l] = IQ1S_GRID[b[4 * ib + l] as usize | ((qh & 7) << 8)] as i64;
                    scale[4 * ib + l] = dl * 0.125;
                    delta[4 * ib + l] = if qh & 8 != 0 { -1 } else { 1 };
                }
                g[ib] = [_mm_set_epi64x(gi[1], gi[0]), _mm_set_epi64x(gi[3], gi[2])];
            }
            // delta as i32 lanes per group (psignd), four groups of one 32-value sub-block a vector.
            let dsg: [__m128i; 8] = std::array::from_fn(|ib| _mm_loadu_si128(delta[4 * ib..4 * ib + 4].as_ptr() as *const __m128i));
            for (o, x) in out.iter_mut().zip(xs) {
                let y = &x[i];
                let mut block_sum = 0.0f32;
                let one = _mm_set1_epi8(1);
                for ib in 0..8 {
                    let (qa, qb) = (q8(y, 32 * ib), q8(y, 32 * ib + 16));
                    // Per group of 8: Σ g q and Σ q (phaddd joins the lane pairs), then 8 Σ g q + delta Σ q.
                    let s = _mm_hadd_epi32(signed_sum4(qa, g[ib][0]), signed_sum4(qb, g[ib][1]));
                    let t = _mm_hadd_epi32(signed_sum4(qa, one), signed_sum4(qb, one));
                    let dots = _mm_add_epi32(_mm_slli_epi32(s, 3), _mm_sign_epi32(t, dsg[ib]));
                    let mut dv = [0i32; 4];
                    _mm_storeu_si128(dv.as_mut_ptr() as *mut __m128i, dots);
                    for l in 0..4 { group(&mut block_sum, scale[4 * ib + l], 0.0, dv[l], 0); }
                }
                *o += y.d * block_sum;
            }
        }
    }
    out
}

/// Signed codes `v` times activations: |v| through pmaddubsw, v's sign on the activations (|v| <= 128,
/// activations within ±127).
#[inline(always)]
unsafe fn sdot(v: __m128i, q: __m128i) -> __m128i { unsafe { udot(_mm_abs_epi8(v), _mm_sign_epi8(q, v)) } }

/// Q5_K (`unpack_q5k`, groups of 32): 5-bit codes (low nibble, high bit from qh), scale d * s, offset -(dmin * m).
#[inline(always)]
fn dotn_q5k<const N: usize>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
    let mut out = [0.0f32; N];
    unsafe {
        let (m4, v16) = (_mm_set1_epi8(0xF), _mm_set1_epi8(16));
        for (i, b) in row.chunks_exact(176).enumerate() {
            let (d, min, sc) = (h(b, 0), h(b, 2), &b[4..16]);
            let mut coeff = [(0f32, 0f32); 8];
            for j in 0..4 {
                let (s1, m1) = crate::quant::scale_min_k4(2 * j, sc);
                let (s2, m2) = crate::quant::scale_min_k4(2 * j + 1, sc);
                let (d1, m1, d2, m2) = (d * s1 as f32, min * m1 as f32, d * s2 as f32, min * m2 as f32);
                coeff[2 * j] = (d1, -m1);
                coeff[2 * j + 1] = (d2, -m2);
            }
            let qh = [ld(b, 16), ld(b, 32)];
            let codes: [[__m128i; 2]; 8] = std::array::from_fn(|g| {
                let (j, hi) = (g / 2, g % 2 == 1);
                let bitv = _mm_set1_epi8((1u8 << (2 * j + hi as usize)) as i8);
                std::array::from_fn(|k| {
                    let q = ld(b, 48 + 32 * j + 16 * k);
                    let nib = if hi { _mm_and_si128(_mm_srli_epi16(q, 4), m4) } else { _mm_and_si128(q, m4) };
                    _mm_or_si128(nib, _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh[k], bitv), bitv), v16))
                })
            });
            for (o, x) in out.iter_mut().zip(xs) {
                let y = &x[i];
                let mut block_sum = 0.0f32;
                for g in 0..8 {
                    let dot = hsum(_mm_add_epi32(udot(codes[g][0], q8(y, 32 * g)), udot(codes[g][1], q8(y, 32 * g + 16))));
                    group(&mut block_sum, coeff[g].0, coeff[g].1, dot, y.bs[2 * g] as i32 + y.bs[2 * g + 1] as i32);
                }
                *o += y.d * block_sum;
            }
        }
    }
    out
}

/// Q6_K (`unpack_q6k`, groups of 16): codes q - 32 (q 6-bit), scale d * sc (i8), offset 0. A group's dot is
/// Σ q x - 32 Σ x, the same integer.
#[inline(always)]
fn dotn_q6k<const N: usize>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
    let mut out = [0.0f32; N];
    unsafe {
        let (m4, m3) = (_mm_set1_epi8(0xF), _mm_set1_epi8(3));
        for (i, b) in row.chunks_exact(210).enumerate() {
            let d = h(b, 208);
            // Codes in element order, 16 a vector: half n, then the four 32-value runs (q1..q4), two vectors each.
            let mut codes = [_mm_setzero_si128(); 16];
            let mut scale = [0f32; 16];
            for n in 0..2 {
                for k in 0..2 {
                    let (l0, l1) = (ld(b, 64 * n + 16 * k), ld(b, 64 * n + 32 + 16 * k));
                    let qh = ld(b, 128 + 32 * n + 16 * k);
                    let hb = |sh: i32| _mm_slli_epi16(_mm_and_si128(_mm_srl_epi16(qh, _mm_cvtsi32_si128(sh)), m3), 4);
                    codes[8 * n + k] = _mm_or_si128(_mm_and_si128(l0, m4), hb(0));
                    codes[8 * n + 2 + k] = _mm_or_si128(_mm_and_si128(l1, m4), hb(2));
                    codes[8 * n + 4 + k] = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(l0, 4), m4), hb(4));
                    codes[8 * n + 6 + k] = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(l1, 4), m4), hb(6));
                }
                for r in 0..4 { for k in 0..2 { scale[8 * n + 2 * r + k] = d * b[192 + 8 * n + k + 2 * r] as i8 as f32; } }
            }
            for (o, x) in out.iter_mut().zip(xs) {
                let y = &x[i];
                let mut block_sum = 0.0f32;
                for g in 0..16 {
                    let dot = hsum(udot(codes[g], q8(y, 16 * g))) - 32 * y.bs[g] as i32;
                    group(&mut block_sum, scale[g], 0.0, dot, 0);
                }
                *o += y.d * block_sum;
            }
        }
    }
    out
}

/// IQ4_NL (`unpack_iq4nl`, one group of 32 a block) and IQ4_XS (`unpack_iq4xs`, groups of 32 with scale
/// d * (ls - 32)): codes KVALUES_IQ4NL[nibble], looked up with pshufb.
#[inline(always)]
fn kv16(tab: __m128i, q: __m128i, hi: bool) -> __m128i { unsafe {
    let m4 = _mm_set1_epi8(0xF);
    _mm_shuffle_epi8(tab, if hi { _mm_and_si128(_mm_srli_epi16(q, 4), m4) } else { _mm_and_si128(q, m4) })
} }
#[inline(always)]
fn dotn_iq4nl<const N: usize>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
    let mut out = [0.0f32; N];
    unsafe {
        let tab = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
        for (i, b) in row.chunks_exact(18).enumerate() {
            let (d, q) = (h(b, 0), ld(b, 2));
            let (lo, hi) = (kv16(tab, q, false), kv16(tab, q, true));
            for (o, x) in out.iter_mut().zip(xs) {
                let (y, start) = (&x[i / 8], i % 8 * 32);
                let dot = hsum(_mm_add_epi32(sdot(lo, q8(y, start)), sdot(hi, q8(y, start + 16))));
                let mut block_sum = 0.0f32;
                group(&mut block_sum, d, 0.0, dot, 0);
                *o += y.d * block_sum;
            }
        }
    }
    out
}
#[inline(always)]
fn dotn_iq4xs<const N: usize>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
    let mut out = [0.0f32; N];
    unsafe {
        let tab = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
        for (i, b) in row.chunks_exact(136).enumerate() {
            let d = h(b, 0);
            let sh = u16::from_le_bytes([b[2], b[3]]);
            let scale: [f32; 8] = std::array::from_fn(|ib| {
                let ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) as i32 | ((((sh >> (2 * ib)) & 3) as i32) << 4);
                d * (ls - 32) as f32
            });
            let codes: [[__m128i; 2]; 8] = std::array::from_fn(|ib| { let q = ld(b, 8 + 16 * ib); [kv16(tab, q, false), kv16(tab, q, true)] });
            for (o, x) in out.iter_mut().zip(xs) {
                let y = &x[i];
                let mut block_sum = 0.0f32;
                for ib in 0..8 {
                    let dot = hsum(_mm_add_epi32(sdot(codes[ib][0], q8(y, 32 * ib)), sdot(codes[ib][1], q8(y, 32 * ib + 16))));
                    group(&mut block_sum, scale[ib], 0.0, dot, 0);
                }
                *o += y.d * block_sum;
            }
        }
    }
    out
}

/// Q4_0, Q4_1, Q5_0 and Q5_1 (`unpack_q4`, one group of 32 a block): codes q - zero (zero 8 or 16 for _0, 0 for
/// _1), scale d, offset 0 or the block's m. The _0 dot is Σ q x - zero Σ x, the same integer.
#[inline(always)]
fn dotn_q4<const N: usize, const HIGH: bool, const OFFSET: bool>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
    let start = if OFFSET { 4 } else { 2 };
    let bb = start + if HIGH { 4 } else { 0 } + 16;
    let zero = if OFFSET { 0 } else if HIGH { 16 } else { 8 };
    let mut out = [0.0f32; N];
    unsafe {
        let (m4, v16) = (_mm_set1_epi8(0xF), _mm_set1_epi8(16));
        let bit = _mm_set_epi8(-128, 64, 32, 16, 8, 4, 2, 1, -128, 64, 32, 16, 8, 4, 2, 1);
        for (i, b) in row.chunks_exact(bb).enumerate() {
            let d = h(b, 0);
            let offset = if OFFSET { h(b, 2) } else { 0.0 };
            let q = ld(b, bb - 16);
            let (mut lo, mut hi) = (_mm_and_si128(q, m4), _mm_and_si128(_mm_srli_epi16(q, 4), m4));
            if HIGH {
                let qh = _mm_cvtsi32_si128(i32::from_le_bytes(b[start..start + 4].try_into().unwrap()));
                let set = |sel: __m128i| _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(_mm_shuffle_epi8(qh, sel), bit), bit), v16);
                lo = _mm_or_si128(lo, set(_mm_set_epi8(1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0)));
                hi = _mm_or_si128(hi, set(_mm_set_epi8(3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2)));
            }
            for (o, x) in out.iter_mut().zip(xs) {
                let (y, s0) = (&x[i / 8], i % 8 * 32);
                let xsum = y.bs[s0 / 16] as i32 + y.bs[s0 / 16 + 1] as i32;
                let dot = hsum(_mm_add_epi32(udot(lo, q8(y, s0)), udot(hi, q8(y, s0 + 16)))) - zero * xsum;
                let mut block_sum = 0.0f32;
                group(&mut block_sum, d, offset, dot, xsum);
                *o += y.d * block_sum;
            }
        }
    }
    out
}

/// Q2_0 (`unpack_q2_0`, one group of 64 a block): codes q - 1 (q 2-bit, four a byte), scale d, offset 0.
#[inline(always)]
fn dotn_q2_0<const N: usize>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
    let mut out = [0.0f32; N];
    unsafe {
        let m3 = _mm_set1_epi8(3);
        for (i, b) in row.chunks_exact(18).enumerate() {
            let d = h(b, 0);
            let bits = ld(b, 2);
            let c: [__m128i; 4] = std::array::from_fn(|f| _mm_and_si128(_mm_srl_epi16(bits, _mm_cvtsi32_si128(2 * f as i32)), m3));
            let (a, bb) = (_mm_unpacklo_epi8(c[0], c[1]), _mm_unpacklo_epi8(c[2], c[3]));
            let (e, g) = (_mm_unpackhi_epi8(c[0], c[1]), _mm_unpackhi_epi8(c[2], c[3]));
            let w = [_mm_unpacklo_epi16(a, bb), _mm_unpackhi_epi16(a, bb), _mm_unpacklo_epi16(e, g), _mm_unpackhi_epi16(e, g)];
            for (o, x) in out.iter_mut().zip(xs) {
                let (y, s0) = (&x[i / 4], i % 4 * 64);
                let mut acc = _mm_setzero_si128();
                for (k, &w) in w.iter().enumerate() { acc = _mm_add_epi32(acc, udot(w, q8(y, s0 + 16 * k))); }
                let xsum: i32 = y.bs[s0 / 16..s0 / 16 + 4].iter().map(|&v| v as i32).sum();
                let mut block_sum = 0.0f32;
                group(&mut block_sum, d, 0.0, hsum(acc) - xsum, 0);
                *o += y.d * block_sum;
            }
        }
    }
    out
}

/// ±1 bytes from two sign masks: lanes 0..8 take bits 0..8 of `s0`, lanes 8..16 those of `s1` (-1 where set).
#[inline(always)]
unsafe fn signs(s0: u8, s1: u8) -> __m128i { unsafe {
    let bit = _mm_set_epi8(-128, 64, 32, 16, 8, 4, 2, 1, -128, 64, 32, 16, 8, 4, 2, 1);
    let v = _mm_unpacklo_epi64(_mm_set1_epi8(s0 as i8), _mm_set1_epi8(s1 as i8));
    _mm_or_si128(_mm_cmpeq_epi8(_mm_and_si128(v, bit), bit), _mm_set1_epi8(1))
} }
/// Grid values (unsigned) times activations carrying the codes' signs: Σ grid * sign * q.
#[inline(always)]
unsafe fn gdot(grid: __m128i, sg: __m128i, q: __m128i) -> __m128i { unsafe { udot(grid, _mm_sign_epi8(q, sg)) } }

/// IQ2_XS (`unpack_iq2xs`, groups of 16) and IQ2_S (`unpack_iq2s`, groups of 16): codes grid * sign, scale
/// d * (0.5 + s) * 0.25, offset 0.
#[inline(always)]
fn dotn_iq2xs<const N: usize, const S: bool>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
    let bb = if S { 82 } else { 74 };
    let mut out = [0.0f32; N];
    unsafe {
        for (i, b) in row.chunks_exact(bb).enumerate() {
            let d = h(b, 0);
            let scales = if S { &b[74..82] } else { &b[66..74] };
            let mut scale = [0f32; 16];
            let (mut grid, mut sg) = ([_mm_setzero_si128(); 16], [_mm_setzero_si128(); 16]);
            for ib in 0..8 {
                scale[2 * ib] = d * (0.5 + (scales[ib] & 0xF) as f32) * 0.25;
                scale[2 * ib + 1] = d * (0.5 + (scales[ib] >> 4) as f32) * 0.25;
                let mut gv = [0u64; 4];
                let mut sv = [0u8; 4];
                for l in 0..4 {
                    if S {
                        gv[l] = IQ2S_GRID[b[2 + 4 * ib + l] as usize | ((b[66 + ib] as usize) << (8 - 2 * l) & 0x300)];
                        sv[l] = b[34 + 4 * ib + l];
                    } else {
                        let o = 2 + 2 * (4 * ib + l);
                        let q = u16::from_le_bytes([b[o], b[o + 1]]);
                        gv[l] = IQ2XS_GRID[(q & 511) as usize];
                        sv[l] = KSIGNS_IQ2XS[(q >> 9) as usize];
                    }
                }
                for k in 0..2 {
                    grid[2 * ib + k] = _mm_set_epi64x(gv[2 * k + 1] as i64, gv[2 * k] as i64);
                    sg[2 * ib + k] = signs(sv[2 * k], sv[2 * k + 1]);
                }
            }
            for (o, x) in out.iter_mut().zip(xs) {
                let y = &x[i];
                let mut block_sum = 0.0f32;
                for g in 0..16 {
                    group(&mut block_sum, scale[g], 0.0, hsum(gdot(grid[g], sg[g], q8(y, 16 * g))), 0);
                }
                *o += y.d * block_sum;
            }
        }
    }
    out
}

/// IQ3_XXS (`unpack_iq3xxs`, groups of 32, scale d * (0.5 + s) * 0.5) and IQ3_S (`unpack_iq3s`, groups of 32,
/// scale d * (1 + 2 s)): codes grid * sign, eight values a (two 4-value grid entries, one sign byte).
#[inline(always)]
fn dotn_iq3<const N: usize, const S: bool>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
    let bb = if S { 110 } else { 98 };
    let mut out = [0.0f32; N];
    unsafe {
        for (i, b) in row.chunks_exact(bb).enumerate() {
            let d = h(b, 0);
            let mut scale = [0f32; 8];
            let (mut grid, mut sg) = ([[_mm_setzero_si128(); 2]; 8], [[_mm_setzero_si128(); 2]; 8]);
            for ib in 0..8 {
                let mut gv = [0u64; 4];
                let mut sv = [0u8; 4];
                if S {
                    scale[ib] = d * (1 + 2 * ((b[106 + ib / 2] >> (4 * (ib % 2))) & 0xF) as i32) as f32;
                    let hb = b[66 + ib] as usize;
                    for l in 0..4 {
                        let g1 = IQ3S_GRID[b[2 + 8 * ib + 2 * l] as usize | ((hb << (8 - 2 * l)) & 256)] as u64;
                        let g2 = IQ3S_GRID[b[2 + 8 * ib + 2 * l + 1] as usize | ((hb << (7 - 2 * l)) & 256)] as u64;
                        gv[l] = g1 | g2 << 32;
                        sv[l] = b[74 + 4 * ib + l];
                    }
                } else {
                    let aux = u32::from_le_bytes(b[66 + 4 * ib..70 + 4 * ib].try_into().unwrap());
                    scale[ib] = d * (0.5 + (aux >> 28) as f32) * 0.5;
                    for l in 0..4 {
                        let g1 = IQ3XXS_GRID[b[2 + 8 * ib + 2 * l] as usize] as u64;
                        let g2 = IQ3XXS_GRID[b[2 + 8 * ib + 2 * l + 1] as usize] as u64;
                        gv[l] = g1 | g2 << 32;
                        sv[l] = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                    }
                }
                for k in 0..2 {
                    grid[ib][k] = _mm_set_epi64x(gv[2 * k + 1] as i64, gv[2 * k] as i64);
                    sg[ib][k] = signs(sv[2 * k], sv[2 * k + 1]);
                }
            }
            for (o, x) in out.iter_mut().zip(xs) {
                let y = &x[i];
                let mut block_sum = 0.0f32;
                for ib in 0..8 {
                    let dot = hsum(_mm_add_epi32(gdot(grid[ib][0], sg[ib][0], q8(y, 32 * ib)), gdot(grid[ib][1], sg[ib][1], q8(y, 32 * ib + 16))));
                    group(&mut block_sum, scale[ib], 0.0, dot, 0);
                }
                *o += y.d * block_sum;
            }
        }
    }
    out
}

/// Q2_K (`unpack_q2k`, groups of 16): 2-bit codes, scale d * (s & 15), offset -(dmin * (s >> 4)).
/// Q3_K (`unpack_q3k`, groups of 16): codes q2 + 4 hbit - 4, scale d * (s - 32), offset 0; the dot is
/// Σ (q2 + 4 hbit) q - 4 Σ q, the same integer.
#[inline(always)]
fn dotn_q23k<const N: usize, const K3: bool>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
    let bb = if K3 { 110 } else { 84 };
    let mut out = [0.0f32; N];
    unsafe {
        let (m3, v4) = (_mm_set1_epi8(3), _mm_set1_epi8(4));
        for (i, b) in row.chunks_exact(bb).enumerate() {
            let mut coeff = [(0f32, 0f32); 16];
            let mut codes = [_mm_setzero_si128(); 16];
            if K3 {
                let (d_all, sc) = (h(b, 108), crate::quant::q3k_scales(b));
                for (g, c) in coeff.iter_mut().enumerate() { *c = (d_all * (sc[g] as i32 - 32) as f32, 0.0); }
            } else {
                let (d, min) = (h(b, 80), h(b, 82));
                for (g, c) in coeff.iter_mut().enumerate() { let s = b[g]; *c = (d * (s & 0xF) as f32, -(min * (s >> 4) as f32)); }
            }
            let qo = if K3 { 32 } else { 16 };
            let hm = if K3 { [ld(b, 0), ld(b, 16)] } else { [_mm_setzero_si128(); 2] };
            for n in 0..2 {
                for (si, shift) in [0, 2, 4, 6].into_iter().enumerate() {
                    for half in 0..2 {
                        let g = 8 * n + 2 * si + half;
                        let q = _mm_and_si128(_mm_srl_epi16(ld(b, qo + 32 * n + 16 * half), _mm_cvtsi32_si128(shift)), m3);
                        codes[g] = if K3 {
                            let mbit = _mm_set1_epi8((1u8 << (4 * n + si)) as i8);
                            _mm_or_si128(q, _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(hm[half], mbit), mbit), v4))
                        } else { q };
                    }
                }
            }
            for (o, x) in out.iter_mut().zip(xs) {
                let y = &x[i];
                let mut block_sum = 0.0f32;
                for g in 0..16 {
                    let xs16 = y.bs[g] as i32;
                    let dot = hsum(udot(codes[g], q8(y, 16 * g))) - if K3 { 4 * xs16 } else { 0 };
                    group(&mut block_sum, coeff[g].0, coeff[g].1, dot, xs16);
                }
                *o += y.d * block_sum;
            }
        }
    }
    out
}

pub fn dot_iq2xs(row: &[u8], xq: &[Q8K]) -> f32 { dotn_iq2xs::<1, false>(row, [xq])[0] }
pub fn dot4_iq2xs(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq2xs::<4, false>(row, xq) }
pub fn dot_iq2s(row: &[u8], xq: &[Q8K]) -> f32 { dotn_iq2xs::<1, true>(row, [xq])[0] }
pub fn dot4_iq2s(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq2xs::<4, true>(row, xq) }
pub fn dot_iq3xxs(row: &[u8], xq: &[Q8K]) -> f32 { dotn_iq3::<1, false>(row, [xq])[0] }
pub fn dot4_iq3xxs(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq3::<4, false>(row, xq) }
pub fn dot_iq3s(row: &[u8], xq: &[Q8K]) -> f32 { dotn_iq3::<1, true>(row, [xq])[0] }
pub fn dot4_iq3s(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq3::<4, true>(row, xq) }
pub fn dot_q2k(row: &[u8], xq: &[Q8K]) -> f32 { dotn_q23k::<1, false>(row, [xq])[0] }
pub fn dot4_q2k(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_q23k::<4, false>(row, xq) }
pub fn dot_q3k(row: &[u8], xq: &[Q8K]) -> f32 { dotn_q23k::<1, true>(row, [xq])[0] }
pub fn dot4_q3k(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_q23k::<4, true>(row, xq) }

pub fn dot_q5k(row: &[u8], xq: &[Q8K]) -> f32 { dotn_q5k::<1>(row, [xq])[0] }
pub fn dot4_q5k(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_q5k::<4>(row, xq) }
pub fn dot_q6k(row: &[u8], xq: &[Q8K]) -> f32 { dotn_q6k::<1>(row, [xq])[0] }
pub fn dot4_q6k(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_q6k::<4>(row, xq) }
pub fn dot_iq4nl(row: &[u8], xq: &[Q8K]) -> f32 { dotn_iq4nl::<1>(row, [xq])[0] }
pub fn dot4_iq4nl(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq4nl::<4>(row, xq) }
pub fn dot_iq4xs(row: &[u8], xq: &[Q8K]) -> f32 { dotn_iq4xs::<1>(row, [xq])[0] }
pub fn dot4_iq4xs(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq4xs::<4>(row, xq) }
pub fn dot_q4<const H: bool, const O: bool>(row: &[u8], xq: &[Q8K]) -> f32 { dotn_q4::<1, H, O>(row, [xq])[0] }
pub fn dot4_q4<const H: bool, const O: bool>(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_q4::<4, H, O>(row, xq) }
pub fn dot_q2_0(row: &[u8], xq: &[Q8K]) -> f32 { dotn_q2_0::<1>(row, [xq])[0] }
pub fn dot4_q2_0(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_q2_0::<4>(row, xq) }

pub fn dot_iq1s(row: &[u8], xq: &[Q8K]) -> f32 { dotn_iq1s::<1>(row, [xq])[0] }
pub fn dot4_iq1s(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq1s::<4>(row, xq) }
pub fn dot_iq1m(row: &[u8], xq: &[Q8K]) -> f32 { dotn_iq1m::<1>(row, [xq])[0] }
pub fn dot4_iq1m(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq1m::<4>(row, xq) }
pub fn dot_q4k(row: &[u8], xq: &[Q8K]) -> f32 { dotn_q4k::<1>(row, [xq])[0] }
pub fn dot4_q4k(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_q4k::<4>(row, xq) }
pub fn dot_iq2xxs(row: &[u8], xq: &[Q8K]) -> f32 { dotn_iq2xxs::<1>(row, [xq])[0] }
pub fn dot4_iq2xxs(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq2xxs::<4>(row, xq) }
pub fn dot_q8_0(row: &[u8], xq: &[Q8K]) -> f32 { dotn_q8_0::<1>(row, [xq])[0] }
pub fn dot4_q8_0(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_q8_0::<4>(row, xq) }
