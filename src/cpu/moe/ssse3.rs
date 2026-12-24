use super::{d16, Q8K};
use std::arch::x86_64::*;

#[inline(always)]
pub(super) unsafe fn ld(b: &[u8], o: usize) -> __m128i { unsafe { _mm_loadu_si128(b[o..o + 16].as_ptr() as *const __m128i) } }
#[inline(always)]
pub(super) unsafe fn q8(y: &Q8K, o: usize) -> __m128i { unsafe { _mm_loadu_si128(y.qs[o..o + 16].as_ptr() as *const __m128i) } }
#[inline(always)]
pub(super) unsafe fn hsum(v: __m128i) -> i32 { unsafe {
    let v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0b01_00_11_10));
    _mm_cvtsi128_si32(_mm_add_epi32(v, _mm_shuffle_epi32(v, 0b10_11_00_01)))
} }
/// 16 unsigned codes (at most 63) times 16 activations, times `sc` (i16 lanes): four i32 lanes. The pair sums of
/// pmaddubsw stay below 2 * 63 * 128, so they never saturate.
#[inline(always)]
unsafe fn udot16(w: __m128i, q: __m128i, sc: __m128i) -> __m128i { unsafe { _mm_madd_epi16(_mm_maddubs_epi16(w, q), sc) } }
/// Bits k (and k + 1 when `mask` is 3) of each byte of `qh`, moved to bit 4.
#[inline(always)]
unsafe fn high(qh: __m128i, k: i32, mask: __m128i) -> __m128i { unsafe {
    _mm_slli_epi16(_mm_and_si128(_mm_srl_epi16(qh, _mm_cvtsi32_si128(k)), mask), 4)
} }

/// Q4_K (`HIGH` false) and Q5_K (`HIGH` true): 144 or 176 bytes a block.
#[inline(always)]
fn dotn_q45k<const N: usize, const HIGH: bool>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
    let (bb, qs) = if HIGH { (176, 48) } else { (144, 16) };
    let mut sumf = [0.0f32; N];
    unsafe {
        let (m4, one) = (_mm_set1_epi8(0xF), _mm_set1_epi8(1));
        for (i, b) in row.chunks_exact(bb).enumerate() {
            let sm: [(u8, u8); 8] = std::array::from_fn(|j| crate::quant::scale_min_k4(j, &b[4..16]));
            let qh = if HIGH { [ld(b, 16), ld(b, 32)] } else { [_mm_setzero_si128(); 2] };
            let mut acc = [_mm_setzero_si128(); N];
            for j in 0..4 {
                let (s0, s1) = (_mm_set1_epi16(sm[2 * j].0 as i16), _mm_set1_epi16(sm[2 * j + 1].0 as i16));
                for h in 0..2 {
                    let bits = ld(b, qs + 32 * j + 16 * h);
                    let mut lo = _mm_and_si128(bits, m4);
                    let mut hi = _mm_and_si128(_mm_srli_epi16(bits, 4), m4);
                    if HIGH {
                        lo = _mm_or_si128(lo, high(qh[h], 2 * j as i32, one));
                        hi = _mm_or_si128(hi, high(qh[h], 2 * j as i32 + 1, one));
                    }
                    for (a, x) in acc.iter_mut().zip(xs) {
                        *a = _mm_add_epi32(*a, udot16(lo, q8(&x[i], 64 * j + 16 * h), s0));
                        *a = _mm_add_epi32(*a, udot16(hi, q8(&x[i], 64 * j + 32 + 16 * h), s1));
                    }
                }
            }
            for ((f, a), x) in sumf.iter_mut().zip(acc).zip(xs) {
                let y = &x[i];
                let s = hsum(a);
                let m: i32 = (0..8).map(|j| sm[j].1 as i32 * (y.bs[2 * j] + y.bs[2 * j + 1]) as i32).sum();
                *f += d16(b) * y.d * s as f32 - d16(&b[2..]) * y.d * m as f32;
            }
        }
    }
    sumf
}

#[inline(always)]
fn dotn_q6k<const N: usize>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
    let mut sumf = [0.0f32; N];
    unsafe {
        let (m4, m2) = (_mm_set1_epi8(0xF), _mm_set1_epi8(3));
        for (i, b) in row.chunks_exact(210).enumerate() {
            let mut acc = [_mm_setzero_si128(); N];
            let mut off = [0i32; N];
            for n in 0..2 {
                for h in 0..2 {
                    let (l0, l1, qh) = (ld(b, 64 * n + 16 * h), ld(b, 64 * n + 32 + 16 * h), ld(b, 128 + 32 * n + 16 * h));
                    // Codes 0..63 (the scalar kernel's value + 32) of values 128 n + 32 k + 16 h ..+16.
                    let w = [
                        _mm_or_si128(_mm_and_si128(l0, m4), high(qh, 0, m2)),
                        _mm_or_si128(_mm_and_si128(l1, m4), high(qh, 2, m2)),
                        _mm_or_si128(_mm_and_si128(_mm_srli_epi16(l0, 4), m4), high(qh, 4, m2)),
                        _mm_or_si128(_mm_and_si128(_mm_srli_epi16(l1, 4), m4), high(qh, 6, m2)),
                    ];
                    for (k, w) in w.into_iter().enumerate() {
                        let e = 128 * n + 32 * k + 16 * h;
                        let sc = b[192 + e / 16] as i8 as i16;
                        let scv = _mm_set1_epi16(sc);
                        for ((a, o), x) in acc.iter_mut().zip(off.iter_mut()).zip(xs) {
                            *a = _mm_add_epi32(*a, udot16(w, q8(&x[i], e), scv));
                            *o += 32 * sc as i32 * x[i].bs[e / 16] as i32;
                        }
                    }
                }
            }
            for (((f, a), o), x) in sumf.iter_mut().zip(acc).zip(off).zip(xs) {
                *f += d16(&b[208..]) * x[i].d * (hsum(a) - o) as f32;
            }
        }
    }
    sumf
}

pub fn dot_q4k(row: &[u8], xq: &[Q8K]) -> f32 { dotn_q45k::<1, false>(row, [xq])[0] }
pub fn dot_q5k(row: &[u8], xq: &[Q8K]) -> f32 { dotn_q45k::<1, true>(row, [xq])[0] }
pub fn dot_q6k(row: &[u8], xq: &[Q8K]) -> f32 { dotn_q6k::<1>(row, [xq])[0] }
pub fn dot4_q4k(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_q45k::<4, false>(row, xq) }
pub fn dot4_q5k(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_q45k::<4, true>(row, xq) }
pub fn dot4_q6k(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_q6k::<4>(row, xq) }

// IQ types. The products are formed as |w| times the activation with w's sign (pmaddubsw takes one unsigned
// operand): grid values are at most 62 and |KVALUES_IQ4NL| at most 127, so the pair sums stay below 2 * 127 * 127.

/// Sum of 16 signed weights `w` times 16 activations `q`, times `sc`, as four i32 lanes.
#[inline(always)]
unsafe fn sdot16(w: __m128i, q: __m128i, sc: __m128i) -> __m128i { unsafe {
    _mm_madd_epi16(_mm_maddubs_epi16(_mm_abs_epi8(w), _mm_sign_epi8(q, w)), sc)
} }
/// Sum of 16 unsigned grid values `g` with ±1 signs `s`, times 16 activations `q`, times `sc`.
#[inline(always)]
unsafe fn gdot16(g: __m128i, s: __m128i, q: __m128i, sc: __m128i) -> __m128i { unsafe {
    _mm_madd_epi16(_mm_maddubs_epi16(g, _mm_sign_epi8(q, s)), sc)
} }
#[inline(always)]
fn signs8(k: usize) -> i64 { i64::from_le_bytes(super::SIGNS[k].map(|v| v as u8)) }
#[inline(always)]
unsafe fn pair(lo: u64, hi: u64) -> __m128i { unsafe { _mm_set_epi64x(hi as i64, lo as i64) } }

#[inline(always)]
fn dotn_iq4nl<const N: usize>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
    // `dot_iq4nl` adds its blocks with `Iterator::sum`, which starts from -0.0.
    let mut sumf = [-0.0f32; N];
    unsafe {
        let (kv, m4, one) = (_mm_loadu_si128(super::KVALUES_IQ4NL.as_ptr() as *const __m128i), _mm_set1_epi8(0xF), _mm_set1_epi16(1));
        for (i, b) in row.chunks_exact(18).enumerate() {
            let bits = ld(b, 2);
            let (lo, hi) = (_mm_shuffle_epi8(kv, _mm_and_si128(bits, m4)), _mm_shuffle_epi8(kv, _mm_and_si128(_mm_srli_epi16(bits, 4), m4)));
            for (f, x) in sumf.iter_mut().zip(xs) {
                let (y, o) = (&x[i / 8], i % 8 * 32);
                let s = hsum(_mm_add_epi32(sdot16(lo, q8(y, o), one), sdot16(hi, q8(y, o + 16), one)));
                *f += d16(b) * y.d * s as f32;
            }
        }
    }
    sumf
}

#[inline(always)]
fn dotn_iq4xs<const N: usize>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
    let mut sumf = [0.0f32; N];
    unsafe {
        let (kv, m4, one) = (_mm_loadu_si128(super::KVALUES_IQ4NL.as_ptr() as *const __m128i), _mm_set1_epi8(0xF), _mm_set1_epi16(1));
        for (i, b) in row.chunks_exact(136).enumerate() {
            let d = d16(b);
            let sh = u16::from_le_bytes([b[2], b[3]]);
            for ib in 0..8 {
                let ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) as i32 | ((((sh >> (2 * ib)) & 3) as i32) << 4);
                let bits = ld(b, 8 + 16 * ib);
                let (lo, hi) = (_mm_shuffle_epi8(kv, _mm_and_si128(bits, m4)), _mm_shuffle_epi8(kv, _mm_and_si128(_mm_srli_epi16(bits, 4), m4)));
                for (f, x) in sumf.iter_mut().zip(xs) {
                    let y = &x[i];
                    let s = hsum(_mm_add_epi32(sdot16(lo, q8(y, 32 * ib), one), sdot16(hi, q8(y, 32 * ib + 16), one)));
                    *f += d * y.d * (ls - 32) as f32 * s as f32;
                }
            }
        }
    }
    sumf
}

#[inline(always)]
fn dotn_iq2xxs<const N: usize>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
    let mut sumf = [0.0f32; N];
    unsafe {
        for (i, b) in row.chunks_exact(66).enumerate() {
            let mut acc = [_mm_setzero_si128(); N];
            for ib in 0..8 {
                let aux = u32::from_le_bytes(b[6 + 8 * ib..10 + 8 * ib].try_into().unwrap());
                let sc = _mm_set1_epi16((2 * (aux >> 28) + 1) as i16);
                let gs: [(__m128i, __m128i); 2] = std::array::from_fn(|h| {
                    let (l0, l1) = (2 * h, 2 * h + 1);
                    (pair(super::IQ2XXS_GRID[b[2 + 8 * ib + l0] as usize], super::IQ2XXS_GRID[b[2 + 8 * ib + l1] as usize]),
                     _mm_set_epi64x(signs8(((aux >> (7 * l1)) & 127) as usize), signs8(((aux >> (7 * l0)) & 127) as usize)))
                });
                for (a, x) in acc.iter_mut().zip(xs) {
                    for (h, &(g, sg)) in gs.iter().enumerate() { *a = _mm_add_epi32(*a, gdot16(g, sg, q8(&x[i], 32 * ib + 16 * h), sc)); }
                }
            }
            for ((f, a), x) in sumf.iter_mut().zip(acc).zip(xs) { *f += d16(b) * x[i].d * hsum(a) as f32; }
        }
    }
    sumf.map(|f| 0.125 * f)
}

#[inline(always)]
fn dotn_iq2xs<const N: usize>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
    let mut sumf = [0.0f32; N];
    unsafe {
        for (i, b) in row.chunks_exact(74).enumerate() {
            let mut acc = [_mm_setzero_si128(); N];
            for ib in 0..8 {
                let sc = b[66 + ib];
                let gs: [(__m128i, __m128i, __m128i); 2] = std::array::from_fn(|h| {
                    let q = |l: usize| { let o = 2 + 2 * (4 * ib + l); u16::from_le_bytes([b[o], b[o + 1]]) };
                    let (q0, q1) = (q(2 * h), q(2 * h + 1));
                    (pair(super::IQ2XS_GRID[(q0 & 511) as usize], super::IQ2XS_GRID[(q1 & 511) as usize]),
                     _mm_set_epi64x(signs8((q1 >> 9) as usize), signs8((q0 >> 9) as usize)),
                     _mm_set1_epi16((2 * (if h == 0 { sc & 0xF } else { sc >> 4 }) + 1) as i16))
                });
                for (a, x) in acc.iter_mut().zip(xs) {
                    for (h, &(g, sg, s)) in gs.iter().enumerate() { *a = _mm_add_epi32(*a, gdot16(g, sg, q8(&x[i], 32 * ib + 16 * h), s)); }
                }
            }
            for ((f, a), x) in sumf.iter_mut().zip(acc).zip(xs) { *f += d16(b) * x[i].d * hsum(a) as f32; }
        }
    }
    sumf.map(|f| 0.125 * f)
}

#[inline(always)]
fn dotn_iq3xxs<const N: usize>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
    let mut sumf = [0.0f32; N];
    unsafe {
        for (i, b) in row.chunks_exact(98).enumerate() {
            let (qs, gas) = (&b[2..66], &b[66..98]);
            let mut acc = [_mm_setzero_si128(); N];
            for ib in 0..8 {
                let aux = u32::from_le_bytes(gas[4 * ib..4 * ib + 4].try_into().unwrap());
                let sc = _mm_set1_epi16((2 * (aux >> 28) + 1) as i16);
                let gs: [(__m128i, __m128i); 2] = std::array::from_fn(|h| {
                    let g = |k: usize| super::IQ3XXS_GRID[qs[8 * ib + 4 * h + k] as usize] as i32;
                    let (l0, l1) = (2 * h, 2 * h + 1);
                    (_mm_set_epi32(g(3), g(2), g(1), g(0)),
                     _mm_set_epi64x(signs8(((aux >> (7 * l1)) & 127) as usize), signs8(((aux >> (7 * l0)) & 127) as usize)))
                });
                for (a, x) in acc.iter_mut().zip(xs) {
                    for (h, &(g, sg)) in gs.iter().enumerate() { *a = _mm_add_epi32(*a, gdot16(g, sg, q8(&x[i], 32 * ib + 16 * h), sc)); }
                }
            }
            for ((f, a), x) in sumf.iter_mut().zip(acc).zip(xs) { *f += d16(b) * x[i].d * hsum(a) as f32; }
        }
    }
    sumf.map(|f| 0.25 * f)
}

/// ±1 bytes from the bits of two sign bytes (bit j of `lo` for lanes 0..8, of `hi` for lanes 8..16; set is -1).
#[inline(always)]
unsafe fn bit_signs(lo: u8, hi: u8) -> __m128i { unsafe {
    let bits = _mm_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
    let v = _mm_shuffle_epi8(_mm_cvtsi32_si128(lo as i32 | (hi as i32) << 8), _mm_set_epi64x(0x0101_0101_0101_0101, 0));
    _mm_or_si128(_mm_cmpeq_epi8(_mm_and_si128(v, bits), bits), _mm_set1_epi8(1))
} }

#[inline(always)]
fn dotn_q2_0<const N: usize>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
    // `dot_q2_0` adds its blocks with `Iterator::sum`, which starts from -0.0.
    let mut sumf = [-0.0f32; N];
    unsafe {
        let (m3, one) = (_mm_set1_epi8(3), _mm_set1_epi16(1));
        for (i, b) in row.chunks_exact(18).enumerate() {
            // Byte k holds values 4k..4k+4: split the four 2-bit fields, then interleave them back into order.
            let bits = ld(b, 2);
            let c: [__m128i; 4] = std::array::from_fn(|f| _mm_and_si128(_mm_srl_epi16(bits, _mm_cvtsi32_si128(2 * f as i32)), m3));
            let (a, bb) = (_mm_unpacklo_epi8(c[0], c[1]), _mm_unpacklo_epi8(c[2], c[3]));
            let (e, g) = (_mm_unpackhi_epi8(c[0], c[1]), _mm_unpackhi_epi8(c[2], c[3]));
            let w = [_mm_unpacklo_epi16(a, bb), _mm_unpackhi_epi16(a, bb), _mm_unpacklo_epi16(e, g), _mm_unpackhi_epi16(e, g)];
            for (f, x) in sumf.iter_mut().zip(xs) {
                let (y, o) = (&x[i / 4], i % 4 * 64);
                let mut acc = _mm_setzero_si128();
                for (k, &w) in w.iter().enumerate() { acc = _mm_add_epi32(acc, udot16(w, q8(y, o + 16 * k), one)); }
                let m: i32 = y.bs[o / 16..o / 16 + 4].iter().map(|&v| v as i32).sum();
                *f += d16(b) * y.d * (hsum(acc) - m) as f32;
            }
        }
    }
    sumf
}

#[inline(always)]
fn dotn_iq3s<const N: usize>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
    let mut sumf = [0.0f32; N];
    unsafe {
        for (i, b) in row.chunks_exact(110).enumerate() {
            let (qs, qh, signs, sc) = (&b[2..66], &b[66..74], &b[74..106], &b[106..110]);
            let mut acc = [_mm_setzero_si128(); N];
            for ib in 0..8 {
                let scv = _mm_set1_epi16((2 * (sc[ib / 2] >> (4 * (ib % 2)) & 0xF) + 1) as i16);
                let gs: [(__m128i, __m128i); 2] = std::array::from_fn(|h| {
                    let g = |l: usize, k: usize, sh: usize| super::IQ3S_GRID[(qs[8 * ib + 2 * l + k] as usize) | ((qh[ib] as usize) << sh & 256)] as i32;
                    let (l0, l1) = (2 * h, 2 * h + 1);
                    (_mm_set_epi32(g(l1, 1, 7 - 2 * l1), g(l1, 0, 8 - 2 * l1), g(l0, 1, 7 - 2 * l0), g(l0, 0, 8 - 2 * l0)),
                     bit_signs(signs[4 * ib + l0], signs[4 * ib + l1]))
                });
                for (a, x) in acc.iter_mut().zip(xs) {
                    for (h, &(g, sg)) in gs.iter().enumerate() { *a = _mm_add_epi32(*a, gdot16(g, sg, q8(&x[i], 32 * ib + 16 * h), scv)); }
                }
            }
            for ((f, a), x) in sumf.iter_mut().zip(acc).zip(xs) { *f += d16(b) * x[i].d * hsum(a) as f32; }
        }
    }
    sumf
}

#[inline(always)]
fn dotn_iq2s<const N: usize>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
    let mut sumf = [0.0f32; N];
    unsafe {
        for (i, b) in row.chunks_exact(82).enumerate() {
            let (qs, signs, qh, sc) = (&b[2..34], &b[34..66], &b[66..74], &b[74..82]);
            let mut acc = [_mm_setzero_si128(); N];
            for ib in 0..8 {
                let gs: [(__m128i, __m128i, __m128i); 2] = std::array::from_fn(|h| {
                    let g = |l: usize| super::IQ2S_GRID[qs[4 * ib + l] as usize | ((qh[ib] as usize) << (8 - 2 * l) & 0x300)];
                    let (l0, l1) = (2 * h, 2 * h + 1);
                    (pair(g(l0), g(l1)), bit_signs(signs[4 * ib + l0], signs[4 * ib + l1]),
                     _mm_set1_epi16((2 * (if h == 0 { sc[ib] & 0xF } else { sc[ib] >> 4 }) + 1) as i16))
                });
                for (a, x) in acc.iter_mut().zip(xs) {
                    for (h, &(g, sg, s)) in gs.iter().enumerate() { *a = _mm_add_epi32(*a, gdot16(g, sg, q8(&x[i], 32 * ib + 16 * h), s)); }
                }
            }
            for ((f, a), x) in sumf.iter_mut().zip(acc).zip(xs) { *f += d16(b) * x[i].d * hsum(a) as f32; }
        }
    }
    sumf.map(|f| 0.125 * f)
}

pub fn dot_q2_0(row: &[u8], xq: &[Q8K]) -> f32 { dotn_q2_0::<1>(row, [xq])[0] }
pub fn dot_iq3s(row: &[u8], xq: &[Q8K]) -> f32 { dotn_iq3s::<1>(row, [xq])[0] }
pub fn dot_iq2s(row: &[u8], xq: &[Q8K]) -> f32 { dotn_iq2s::<1>(row, [xq])[0] }
pub fn dot4_q2_0(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_q2_0::<4>(row, xq) }
pub fn dot4_iq3s(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq3s::<4>(row, xq) }
pub fn dot4_iq2s(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq2s::<4>(row, xq) }
pub fn dot_iq4nl(row: &[u8], xq: &[Q8K]) -> f32 { dotn_iq4nl::<1>(row, [xq])[0] }
pub fn dot_iq4xs(row: &[u8], xq: &[Q8K]) -> f32 { dotn_iq4xs::<1>(row, [xq])[0] }
pub fn dot_iq2xxs(row: &[u8], xq: &[Q8K]) -> f32 { dotn_iq2xxs::<1>(row, [xq])[0] }
pub fn dot_iq2xs(row: &[u8], xq: &[Q8K]) -> f32 { dotn_iq2xs::<1>(row, [xq])[0] }
pub fn dot_iq3xxs(row: &[u8], xq: &[Q8K]) -> f32 { dotn_iq3xxs::<1>(row, [xq])[0] }
pub fn dot4_iq4nl(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq4nl::<4>(row, xq) }
pub fn dot4_iq4xs(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq4xs::<4>(row, xq) }
pub fn dot4_iq2xxs(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq2xxs::<4>(row, xq) }
pub fn dot4_iq2xs(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq2xs::<4>(row, xq) }
pub fn dot4_iq3xxs(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq3xxs::<4>(row, xq) }
