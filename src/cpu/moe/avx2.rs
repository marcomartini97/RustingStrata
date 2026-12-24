use super::{Q8K, SIGNS, d16, iq1m_d};
use crate::quant::GgmlType;
use crate::quant::tables::*;
use std::arch::x86_64::*;

// Decode both nibbles by shuffle once for all N tokens. Move the activation
// sign to the weights so that -128 stays representable as unsigned 128.
pub(super) fn dotn_mxfp4<const N: usize>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
    let mut out = [0.0; N];
    // Eight 17-byte blocks per Q8K. Each load skips the exponent byte.
    unsafe {
        let lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(crate::quant::KVALUES_FP4.as_ptr().cast()));
        for (i, b) in row.chunks(136).enumerate() {
            let decode = |j: usize| {
                let packed = _mm_loadu_si128(b[j * 17 + 1..][..16].as_ptr().cast());
                let codes = _mm256_set_m128i(_mm_srli_epi16::<4>(packed), packed);
                _mm256_shuffle_epi8(lut, _mm256_and_si256(codes, _mm256_set1_epi8(15)))
            };
            let dot = |w, y: &Q8K, j: usize| {
                let q = _mm256_loadu_si256(y.qs[j * 32..][..32].as_ptr().cast());
                let pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(q), _mm256_sign_epi8(w, q));
                _mm256_madd_epi16(pairs, _mm256_set1_epi16(1))
            };
            if b.len() < 136 {
                for j in 0..b.len() / 17 {
                    let w = decode(j);
                    let d = crate::quant::mxfp4_scale(b[j * 17]);
                    for (sum, x) in out.iter_mut().zip(xs) {
                        *sum += x[i].d * (d * hsum_i32(dot(w, &x[i], j)) as f32);
                    }
                }
                break;
            }
            let w: [_; 8] = std::array::from_fn(decode);
            let scales: [_; 8] = std::array::from_fn(|j| crate::quant::mxfp4_scale(b[j * 17]));
            let d = _mm256_loadu_ps(scales.as_ptr());
            for (sum, x) in out.iter_mut().zip(xs) {
                let y = &x[i];
                let dots = hsum8(std::array::from_fn(|j| dot(w[j], y, j)));
                let v = _mm256_mul_ps(_mm256_set1_ps(y.d), _mm256_mul_ps(d, _mm256_cvtepi32_ps(dots)));
                // Preserve the scalar order across all blocks.
                let mut terms = [0.0; 8];
                _mm256_storeu_ps(terms.as_mut_ptr(), v);
                for t in terms { *sum += t; }
            }
        }
    }
    out
}

#[inline(always)]
unsafe fn hsum(v: __m256) -> f32 { unsafe {
    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)))
} }
/// Largest magnitude with the sign of the *first* matching element.
/// The running maximum is the second MAXPS operand to ignore NaNs.
#[inline(always)]
pub(super) fn signed_peak(b: &[f32; 256]) -> f32 {
    unsafe {
        let sign = _mm256_set1_ps(-0.0);
        let mut acc = [_mm256_setzero_ps(); 4];
        for block in b.chunks_exact(32) {
            for j in 0..4 {
                let a = _mm256_andnot_ps(sign, _mm256_loadu_ps(block.as_ptr().add(8 * j)));
                acc[j] = _mm256_max_ps(a, acc[j]);
            }
        }
        let hi = _mm256_max_ps(_mm256_max_ps(acc[0], acc[1]), _mm256_max_ps(acc[2], acc[3]));
        let hi = _mm_max_ps(_mm256_castps256_ps128(hi), _mm256_extractf128_ps::<1>(hi));
        let hi = _mm_max_ps(hi, _mm_movehl_ps(hi, hi));
        let amax = _mm_cvtss_f32(_mm_max_ss(hi, _mm_movehdup_ps(hi)));
        if amax == 0.0 { return 0.0; }
        for block in b.chunks_exact(8) {
            let v = _mm256_andnot_ps(sign, _mm256_loadu_ps(block.as_ptr()));
            let matched = _mm256_cmp_ps::<_CMP_EQ_OQ>(v, _mm256_set1_ps(amax));
            let mask = _mm256_movemask_ps(matched);
            if mask != 0 { return block[mask.trailing_zeros() as usize]; }
        }
        unreachable!()
    }
}

/// The two 128-bit lanes hold sums of the even and odd 16-byte groups,
/// respectively. Interleave them once after the horizontal reductions.
#[inline(always)]
pub(super) fn group_sums(q: &[i8; 256]) -> [i16; 16] {
    unsafe {
        let group = |i: usize| {
            let x = _mm256_loadu_si256(q.as_ptr().add(i * 32).cast());
            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi8(1), x), _mm256_set1_epi16(1))
        };
        let four = |i: usize| _mm256_hadd_epi32(
            _mm256_hadd_epi32(group(i), group(i + 1)),
            _mm256_hadd_epi32(group(i + 2), group(i + 3)),
        );
        let packed = _mm256_packs_epi32(four(0), four(4));
        let even = _mm256_castsi256_si128(packed);
        let odd = _mm256_extracti128_si256::<1>(packed);
        let mut out = [0i16; 16];
        _mm_storeu_si128(out.as_mut_ptr().cast(), _mm_unpacklo_epi16(even, odd));
        _mm_storeu_si128(out.as_mut_ptr().add(8).cast(), _mm_unpackhi_epi16(even, odd));
        out
    }
}

/// qs = round(is * b), as the scalar path (|is * b| <= 127, so the saturating packs equal its min(127)).
pub fn quant_block(is: f32, b: &[f32], qs: &mut [i8; 256]) { unsafe {
    let s = _mm256_set1_ps(is);
    let q = |i: usize| _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(s, _mm256_loadu_ps(b[i..i + 8].as_ptr())), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for j in (0..256).step_by(32) {
        let p = _mm256_packs_epi16(_mm256_packs_epi32(q(j), q(j + 8)), _mm256_packs_epi32(q(j + 16), q(j + 24)));
        _mm256_storeu_si256(qs[j..j + 32].as_mut_ptr() as *mut __m256i, _mm256_permutevar8x32_epi32(p, perm));
    }
} }
// LLVM can turn four independent table reads into vpgatherqq/dq. On the i5-8365U that took
// more cycles than the rest of the expert FFN combined. Keep the 8-byte loads separate and
// still do all the arithmetic on 32 values at once. The AVX-512 kernels have their own loads.
#[inline(always)]
fn lookup<T: Copy>(entry: &T) -> T {
    // SAFETY: the reference points to an initialized, properly aligned entry of an immutable table.
    unsafe { std::ptr::read_volatile(entry) }
}

#[inline(always)]
fn sg(i: usize) -> i64 { unsafe { std::mem::transmute::<[i8; 8], i64>(lookup(&SIGNS[i])) } }

pub fn dot_iq2xs(row: &[u8], xq: &[Q8K]) -> f32 { dotn_iq2xs(row, [xq])[0] }
#[inline(always)]
pub fn dot4_iq2xs(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq2xs(row, xq) }
/// `N` dots of one row (see `super::int_dot4`): each block is decoded once for all activations.
#[inline(always)]
pub(super) fn dotn_iq2xs<const N: usize>(row: &[u8], xq: [&[Q8K]; N]) -> [f32; N] {
    unsafe {
        let mut acc = [_mm256_setzero_ps(); N];
        for (i, b) in row.chunks_exact(74).enumerate() {
            let mut sumi = [_mm256_setzero_si256(); N];
            for ib in 0..8 {
                let v = u64::from_le_bytes(b[2 + 8 * ib..10 + 8 * ib].try_into().unwrap());
                let (q0, q1, q2, q3) = (v as u16, (v >> 16) as u16, (v >> 32) as u16, (v >> 48) as u16);
                let g = |q: u16| lookup(&IQ2XS_GRID[(q & 511) as usize]) as i64;
                let grid = _mm256_set_epi64x(g(q3), g(q2), g(q1), g(q0));
                let signs = _mm256_set_epi64x(sg((q3 >> 9) as usize), sg((q2 >> 9) as usize), sg((q1 >> 9) as usize), sg((q0 >> 9) as usize));
                let sc = b[66 + ib];
                let ls = _mm256_set_m128i(_mm_set1_epi16(2 * (sc >> 4) as i16 + 1), _mm_set1_epi16(2 * (sc & 0xF) as i16 + 1));
                for k in 0..N {
                    let dot = _mm256_maddubs_epi16(grid, _mm256_sign_epi8(q8(&xq[k][i], 32 * ib), signs));
                    sumi[k] = _mm256_add_epi32(sumi[k], _mm256_madd_epi16(dot, ls));
                }
            }
            for k in 0..N { acc[k] = _mm256_fmadd_ps(ds(b, xq[k][i].d), _mm256_cvtepi32_ps(sumi[k]), acc[k]); }
        }
        acc.map(|a| 0.125 * hsum(a))
    }
}

pub fn dot_iq3xxs(row: &[u8], xq: &[Q8K]) -> f32 { dotn_iq3xxs(row, [xq])[0] }
#[inline(always)]
pub fn dot4_iq3xxs(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq3xxs(row, xq) }
#[inline(always)]
fn dotn_iq3xxs<const N: usize>(row: &[u8], xq: [&[Q8K]; N]) -> [f32; N] {
    unsafe {
        let mut acc = [_mm256_setzero_ps(); N];
        for (i, b) in row.chunks_exact(98).enumerate() {
            let (qs, gas) = (&b[2..66], &b[66..98]);
            let mut sumi = [_mm256_setzero_si256(); N];
            for ib in 0..8 {
                let v = u64::from_le_bytes(qs[8 * ib..8 * ib + 8].try_into().unwrap());
                let g = |i: usize| IQ3XXS_GRID[(v >> (8 * i)) as u8 as usize] as i32;
                let grid = _mm256_set_epi32(g(7), g(6), g(5), g(4), g(3), g(2), g(1), g(0));
                let aux = u32::from_le_bytes(gas[4 * ib..4 * ib + 4].try_into().unwrap());
                let s = |l: u32| sg(((aux >> (7 * l)) & 127) as usize);
                let signs = _mm256_set_epi64x(s(3), s(2), s(1), s(0));
                let ls = _mm256_set1_epi16(2 * (aux >> 28) as i16 + 1);
                for k in 0..N {
                    let dot = _mm256_maddubs_epi16(grid, _mm256_sign_epi8(q8(&xq[k][i], 32 * ib), signs));
                    sumi[k] = _mm256_add_epi32(sumi[k], _mm256_madd_epi16(dot, ls));
                }
            }
            for k in 0..N { acc[k] = _mm256_fmadd_ps(ds(b, xq[k][i].d), _mm256_cvtepi32_ps(sumi[k]), acc[k]); }
        }
        acc.map(|a| 0.25 * hsum(a))
    }
}

pub fn dot_iq3s(row: &[u8], xq: &[Q8K]) -> f32 { dotn_iq3s(row, [xq])[0] }
#[inline(always)]
pub fn dot4_iq3s(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq3s(row, xq) }
#[inline(always)]
fn dotn_iq3s<const N: usize>(row: &[u8], xq: [&[Q8K]; N]) -> [f32; N] {
    unsafe {
        // Byte k of a lane picks sign byte k / 8, then bit k % 8 (llama.cpp k_mask1 / k_mask2).
        let m1 = _mm256_set_epi64x(0x0303030303030303, 0x0202020202020202, 0x0101010101010101, 0);
        let m2 = _mm256_set1_epi64x(0x8040201008040201u64 as i64);
        let shl = _mm256_set_epi32(1, 2, 3, 4, 5, 6, 7, 8);
        let mut acc = [_mm256_setzero_ps(); N];
        for (i, b) in row.chunks_exact(110).enumerate() {
            let (qs, qh) = (&b[2..66], &b[66..74]);
            let mut sumi = [_mm256_setzero_si256(); N];
            for ib in 0..8 {
                let lo = _mm256_cvtepu8_epi32(_mm_loadl_epi64(qs[8 * ib..].as_ptr() as *const __m128i));
                let hi = _mm256_and_si256(_mm256_sllv_epi32(_mm256_set1_epi32(qh[ib] as i32), shl), _mm256_set1_epi32(256));
                let grid = _mm256_i32gather_epi32(IQ3S_GRID.as_ptr() as *const i32, _mm256_or_si256(lo, hi), 4);
                let sb = i32::from_le_bytes(b[74 + 4 * ib..78 + 4 * ib].try_into().unwrap());
                let s = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(sb), m1), m2), m2);
                let ls = _mm256_set1_epi16(2 * (b[106 + ib / 2] >> (4 * (ib % 2)) & 0xF) as i16 + 1);
                for k in 0..N {
                    let dot = _mm256_maddubs_epi16(grid, _mm256_sub_epi8(_mm256_xor_si256(s, q8(&xq[k][i], 32 * ib)), s));
                    sumi[k] = _mm256_add_epi32(sumi[k], _mm256_madd_epi16(dot, ls));
                }
            }
            for k in 0..N { acc[k] = _mm256_fmadd_ps(ds(b, xq[k][i].d), _mm256_cvtepi32_ps(sumi[k]), acc[k]); }
        }
        acc.map(|a| hsum(a))
    }
}

/// Unpack all 8 signed IQ4_XS sub-block scales (`ls - 32` in `-32..=31`) as `[i16; 8]`,
/// allowing `vpbroadcastw ymm, m16` on load ports 2/3 (zero Port-5 shuffle pressure).
#[inline(always)]
unsafe fn iq4xs_scales_arr(b: &[u8]) -> [i16; 8] { unsafe {
    let sl = u32::from_le_bytes(b[4..8].try_into().unwrap());
    let sh = u16::from_le_bytes([b[2], b[3]]);
    #[cfg(target_feature = "bmi2")]
    let sc8 = {
        let lo = _pdep_u64(sl as u64, 0x0F0F_0F0F_0F0F_0F0F);
        let hi = _pdep_u64(sh as u64, 0x3030_3030_3030_3030);
        _mm_cvtsi64_si128((lo | hi) as i64)
    };
    #[cfg(not(target_feature = "bmi2"))]
    let sc8 = {
        let mut tmp = [0u8; 8];
        for ib in 0..8 {
            tmp[ib] = (((sl >> (4 * ib)) & 0xF) | (((sh as u32 >> (2 * ib)) & 3) << 4)) as u8;
        }
        _mm_loadl_epi64(tmp.as_ptr() as *const __m128i)
    };
    let sc16 = _mm_sub_epi16(_mm_cvtepu8_epi16(sc8), _mm_set1_epi16(32));
    let mut out = [0i16; 8];
    _mm_storeu_si128(out.as_mut_ptr() as *mut __m128i, sc16);
    out
} }

/// Unpack all 8 signed IQ4_XS sub-block scales (`ls - 32` in `-32..=31`) into an XMM of 8 `i16` values,
/// broadcast to both 128-bit lanes of a YMM so a single `vpshufb` selects any pair `[s_{2p} x8 | s_{2p+1} x8]`.
#[inline(always)]
unsafe fn iq4xs_scales(b: &[u8]) -> __m256i { unsafe {
    let arr = iq4xs_scales_arr(b);
    _mm256_broadcastsi128_si256(_mm_loadu_si128(arr.as_ptr() as *const __m128i))
} }

#[inline(always)]
unsafe fn iq4xs_pair_mask(p: i8) -> __m256i { unsafe {
    let a = 4 * p;
    let b = a + 1;
    let c = a + 2;
    let d = a + 3;
    _mm256_setr_epi8(
        a, b, a, b, a, b, a, b, a, b, a, b, a, b, a, b,
        c, d, c, d, c, d, c, d, c, d, c, d, c, d, c, d,
    )
} }

/// Combine `(sumi_lo = [even_lo | odd_lo], sumi_hi = [even_hi | odd_hi])` into
/// `[even_lo + odd_lo | even_hi + odd_hi]`, matching the per-subblock lane layout
/// (low nibbles in lanes 0..4, high nibbles in lanes 4..8) so the float FMA + hsum is bit-exact.
#[inline(always)]
unsafe fn iq4xs_merge_lanes(sumi_lo: __m256i, sumi_hi: __m256i) -> __m256i { unsafe {
    let even = _mm256_permute2x128_si256::<0x20>(sumi_lo, sumi_hi);
    let odd = _mm256_permute2x128_si256::<0x31>(sumi_lo, sumi_hi);
    _mm256_add_epi32(even, odd)
} }

/// Pair-packed Q8_K block for `IQ4_XS`: each 64-element pair is laid out as
/// `[ib0[0..16], ib1[0..16], ib0[16..32], ib1[16..32]]` so `q_lo` and `q_hi` are plain 256-bit loads
/// with zero cross-lane `vinserti128` inside the hot row loop.
#[repr(align(32))]
pub(crate) struct Iq4XsQ8 {
    pub qs: [i8; 256],
    pub d: f32,
}

pub(crate) fn pack_iq4xs_q8k_into(xq: &[Q8K], dst: &mut Vec<Iq4XsQ8>) {
    dst.clear();
    dst.reserve(xq.len());
    for y in xq {
        let mut qs = [0i8; 256];
        for p in 0..4 {
            let s = 64 * p;
            qs[s..s + 16].copy_from_slice(&y.qs[s..s + 16]);
            qs[s + 16..s + 32].copy_from_slice(&y.qs[s + 32..s + 48]);
            qs[s + 32..s + 48].copy_from_slice(&y.qs[s + 16..s + 32]);
            qs[s + 48..s + 64].copy_from_slice(&y.qs[s + 48..s + 64]);
        }
        dst.push(Iq4XsQ8 { qs, d: y.d });
    }
}

#[cfg(test)]
pub(crate) fn pack_iq4xs_q8k(xq: &[Q8K]) -> Vec<Iq4XsQ8> {
    let mut out = Vec::with_capacity(xq.len());
    pack_iq4xs_q8k_into(xq, &mut out);
    out
}

#[inline(always)]
pub(crate) fn dot_iq4xs_packed(row: &[u8], xq: &[Iq4XsQ8]) -> f32 {
    unsafe {
        let values = _mm256_broadcastsi128_si256(_mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i));
        let m4 = _mm256_set1_epi8(0xF);
        let pm = [iq4xs_pair_mask(0), iq4xs_pair_mask(1), iq4xs_pair_mask(2), iq4xs_pair_mask(3)];
        let mut acc = _mm256_setzero_ps();
        for (b, y) in row.chunks_exact(136).zip(xq) {
            let sc_all = iq4xs_scales(b);
            let (mut sumi_lo, mut sumi_hi) = (_mm256_setzero_si256(), _mm256_setzero_si256());
            let qp = y.qs.as_ptr();
            for p in 0..4 {
                let bits = _mm256_loadu_si256(b.as_ptr().add(8 + 32 * p) as *const __m256i);
                let w_lo = _mm256_shuffle_epi8(values, _mm256_and_si256(bits, m4));
                let w_hi = _mm256_shuffle_epi8(values, _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4));
                let q_lo = _mm256_loadu_si256(qp.add(64 * p) as *const __m256i);
                let q_hi = _mm256_loadu_si256(qp.add(64 * p + 32) as *const __m256i);
                let p16_lo = _mm256_maddubs_epi16(_mm256_abs_epi8(w_lo), _mm256_sign_epi8(q_lo, w_lo));
                let p16_hi = _mm256_maddubs_epi16(_mm256_abs_epi8(w_hi), _mm256_sign_epi8(q_hi, w_hi));
                let sc = _mm256_shuffle_epi8(sc_all, pm[p]);
                sumi_lo = _mm256_add_epi32(sumi_lo, _mm256_madd_epi16(p16_lo, sc));
                sumi_hi = _mm256_add_epi32(sumi_hi, _mm256_madd_epi16(p16_hi, sc));
            }
            let sumi = iq4xs_merge_lanes(sumi_lo, sumi_hi);
            acc = _mm256_fmadd_ps(ds(b, y.d), _mm256_cvtepi32_ps(sumi), acc);
        }
        hsum(acc)
    }
}

/// Two rows of `IQ4_XS` against the same pair-packed `Q8K` activation.
#[inline(always)]
pub(crate) fn dot2_iq4xs_packed(row0: &[u8], row1: &[u8], xq: &[Iq4XsQ8]) -> [f32; 2] {
    unsafe {
        let values = _mm256_broadcastsi128_si256(_mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i));
        let m4 = _mm256_set1_epi8(0xF);
        let pm = [iq4xs_pair_mask(0), iq4xs_pair_mask(1), iq4xs_pair_mask(2), iq4xs_pair_mask(3)];
        let (mut acc0, mut acc1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        let nb = (row0.len() / 136).min(row1.len() / 136).min(xq.len());
        let (p0, p1) = (row0.as_ptr(), row1.as_ptr());
        for (bi, ((b0, b1), y)) in row0.chunks_exact(136).zip(row1.chunks_exact(136)).zip(xq).take(nb).enumerate() {
            if bi + 1 < nb {
                let next_off = (bi + 1) * 136;
                _mm_prefetch(p0.add(next_off) as *const i8, _MM_HINT_T0);
                _mm_prefetch(p0.add(next_off + 64) as *const i8, _MM_HINT_T0);
                _mm_prefetch(p1.add(next_off) as *const i8, _MM_HINT_T0);
                _mm_prefetch(p1.add(next_off + 64) as *const i8, _MM_HINT_T0);
            }
            let sc0_all = iq4xs_scales(b0);
            let sc1_all = iq4xs_scales(b1);
            let (mut sumi0_lo, mut sumi0_hi) = (_mm256_setzero_si256(), _mm256_setzero_si256());
            let (mut sumi1_lo, mut sumi1_hi) = (_mm256_setzero_si256(), _mm256_setzero_si256());
            let qp = y.qs.as_ptr();
            for p in 0..4 {
                let q_lo = _mm256_loadu_si256(qp.add(64 * p) as *const __m256i);
                let q_hi = _mm256_loadu_si256(qp.add(64 * p + 32) as *const __m256i);
                let mask = pm[p];

                let bits0 = _mm256_loadu_si256(b0.as_ptr().add(8 + 32 * p) as *const __m256i);
                let w0_lo = _mm256_shuffle_epi8(values, _mm256_and_si256(bits0, m4));
                let w0_hi = _mm256_shuffle_epi8(values, _mm256_and_si256(_mm256_srli_epi16(bits0, 4), m4));
                let p0_lo = _mm256_maddubs_epi16(_mm256_abs_epi8(w0_lo), _mm256_sign_epi8(q_lo, w0_lo));
                let p0_hi = _mm256_maddubs_epi16(_mm256_abs_epi8(w0_hi), _mm256_sign_epi8(q_hi, w0_hi));
                let sc0 = _mm256_shuffle_epi8(sc0_all, mask);
                sumi0_lo = _mm256_add_epi32(sumi0_lo, _mm256_madd_epi16(p0_lo, sc0));
                sumi0_hi = _mm256_add_epi32(sumi0_hi, _mm256_madd_epi16(p0_hi, sc0));

                let bits1 = _mm256_loadu_si256(b1.as_ptr().add(8 + 32 * p) as *const __m256i);
                let w1_lo = _mm256_shuffle_epi8(values, _mm256_and_si256(bits1, m4));
                let w1_hi = _mm256_shuffle_epi8(values, _mm256_and_si256(_mm256_srli_epi16(bits1, 4), m4));
                let p1_lo = _mm256_maddubs_epi16(_mm256_abs_epi8(w1_lo), _mm256_sign_epi8(q_lo, w1_lo));
                let p1_hi = _mm256_maddubs_epi16(_mm256_abs_epi8(w1_hi), _mm256_sign_epi8(q_hi, w1_hi));
                let sc1 = _mm256_shuffle_epi8(sc1_all, mask);
                sumi1_lo = _mm256_add_epi32(sumi1_lo, _mm256_madd_epi16(p1_lo, sc1));
                sumi1_hi = _mm256_add_epi32(sumi1_hi, _mm256_madd_epi16(p1_hi, sc1));
            }
            acc0 = _mm256_fmadd_ps(ds(b0, y.d), _mm256_cvtepi32_ps(iq4xs_merge_lanes(sumi0_lo, sumi0_hi)), acc0);
            acc1 = _mm256_fmadd_ps(ds(b1, y.d), _mm256_cvtepi32_ps(iq4xs_merge_lanes(sumi1_lo, sumi1_hi)), acc1);
        }
        [hsum(acc0), hsum(acc1)]
    }
}

/// One `IQ4_XS` row against `T` plain `Q8K` activations: decodes each 64-element pair once with 256-bit
/// `vpshufb`, permutes `[ib0_lo | ib0_hi]` and `[ib1_lo | ib1_hi]` once across all `T` tokens so activations
/// load as contiguous 256-bit `vmovdqu` (zero `vinserti128`, zero packing) and each token keeps a single
/// `sumi` accumulator in `main`'s exact lane order (zero register spills up to `T = 4`, bit-identical to `main`).
#[inline(always)]
pub(crate) fn dot_iq4xs_n<const T: usize>(row: &[u8], xq: [&[Q8K]; T]) -> [f32; T] {
    unsafe {
        let values = _mm256_broadcastsi128_si256(_mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i));
        let m4 = _mm256_set1_epi8(0xF);
        let mut acc = [_mm256_setzero_ps(); T];
        let nb = xq.iter().map(|x| x.len()).min().unwrap_or(0).min(row.len() / 136);
        let rp = row.as_ptr();
        for (i, b) in row.chunks_exact(136).take(nb).enumerate() {
            if T > 1 && i + 1 < nb {
                let next_off = (i + 1) * 136;
                _mm_prefetch(rp.add(next_off) as *const i8, _MM_HINT_T0);
                _mm_prefetch(rp.add(next_off + 64) as *const i8, _MM_HINT_T0);
            }
            let sc = iq4xs_scales_arr(b);
            let mut sumi = [_mm256_setzero_si256(); T];
            for p in 0..4 {
                let bits = _mm256_loadu_si256(b.as_ptr().add(8 + 32 * p) as *const __m256i);
                let w_lo = _mm256_shuffle_epi8(values, _mm256_and_si256(bits, m4));
                let w_hi = _mm256_shuffle_epi8(values, _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4));
                let w0 = _mm256_permute2x128_si256::<0x20>(w_lo, w_hi);
                let w1 = _mm256_permute2x128_si256::<0x31>(w_lo, w_hi);
                {
                    let aw0 = _mm256_abs_epi8(w0);
                    let sc0 = _mm256_set1_epi16(*sc.get_unchecked(2 * p));
                    for k in 0..T {
                        let q0 = _mm256_loadu_si256(xq[k].get_unchecked(i).qs.as_ptr().add(64 * p) as *const __m256i);
                        let p16 = _mm256_maddubs_epi16(aw0, _mm256_sign_epi8(q0, w0));
                        sumi[k] = _mm256_add_epi32(sumi[k], _mm256_madd_epi16(p16, sc0));
                    }
                }
                {
                    let aw1 = _mm256_abs_epi8(w1);
                    let sc1 = _mm256_set1_epi16(*sc.get_unchecked(2 * p + 1));
                    for k in 0..T {
                        let q1 = _mm256_loadu_si256(xq[k].get_unchecked(i).qs.as_ptr().add(64 * p + 32) as *const __m256i);
                        let p16 = _mm256_maddubs_epi16(aw1, _mm256_sign_epi8(q1, w1));
                        sumi[k] = _mm256_add_epi32(sumi[k], _mm256_madd_epi16(p16, sc1));
                    }
                }
            }
            for k in 0..T {
                acc[k] = _mm256_fmadd_ps(ds(b, xq[k].get_unchecked(i).d), _mm256_cvtepi32_ps(sumi[k]), acc[k]);
            }
        }
        std::array::from_fn(|k| hsum(acc[k]))
    }
}

pub fn dot_iq4xs(row: &[u8], xq: &[Q8K]) -> f32 {
    dot_iq4xs_n(row, [xq])[0]
}

/// `dot_iq4xs` of one row with four activations (see `super::int_dot4`).
#[inline(always)]
pub fn dot4_iq4xs(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] {
    dot_iq4xs_n(row, xq)
}

#[inline(always)]
pub(super) fn signed_codes_dot(w: &[i16], q: &[i8]) -> i32 {
    unsafe {
        let mut sum = _mm256_setzero_si256();
        let (mut w, mut q) = (w.chunks_exact(16), q.chunks_exact(16));
        for (w, q) in w.by_ref().zip(q.by_ref()) {
            let w = _mm256_loadu_si256(w.as_ptr().cast());
            let q = _mm256_cvtepi8_epi16(_mm_loadu_si128(q.as_ptr().cast()));
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(w, q));
        }
        hsum_i32(sum) + super::signed_codes_dot(w.remainder(), q.remainder())
    }
}

#[inline(always)]
pub(super) fn affine_codes_dot<const N: usize>(codes: &[u8; N], q: &[i8; N]) -> i32 {
    unsafe {
        let ones = _mm256_set1_epi16(1);
        let mut sum = _mm256_setzero_si256();
        for (w, x) in codes.chunks_exact(32).zip(q.chunks_exact(32)) {
            let w = _mm256_loadu_si256(w.as_ptr().cast());
            let x = _mm256_loadu_si256(x.as_ptr().cast());
            // Codes <= 127 keep each signed pair within i16, even for an activation of -128.
            let pairs = _mm256_maddubs_epi16(w, x);
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(pairs, ones));
        }
        hsum_i32(sum)
    }
}

pub fn dot_ptq1_0(row: &[u8], xq: &[Q8K]) -> f32 { ptq1_0(row, [xq])[0] }

pub fn dot4_ptq1_0(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { ptq1_0(row, xq) }

pub fn dot_ptq1r(row: &[u8], xq: &[Q8K]) -> f32 { ptq1r_tile::<1, 1>([row], [xq])[0][0] }

pub fn dot4_ptq1r(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { ptq1r_tile::<1, 4>([row], xq)[0] }

/// PTQ1_0R (`quant::repack_ptq1_0`) rows times activations, `R * A` <= 8 products at once. Crumb l of a block's 32
/// code bytes is its elements 32 l.., so a group is a shift and a mask, and its codes 0..2 (value + 1) are the
/// unsigned operand of `maddubs`; the block's activation sum (eight Q8_K sub-block sums) is taken off in i16 to
/// remove the offset (each lane stays within 4 * 2 * 2 * 127 + 16 * 127, inside i16). Every product is the exact
/// integer dot of each block, scaled by d * y.d and added with one fma in block order: the same bits for any
/// tile shape, so decode (8 rows by 1), prefill (2 by 4), `int_dot` and `int_dot4` agree.
#[inline(always)]
pub fn ptq1r_tile<const R: usize, const A: usize>(rows: [&[u8]; R], xs: [&[Q8K]; A]) -> [[f32; A]; R] {
    unsafe {
        let (m3, ones, zero) = (_mm256_set1_epi8(3), _mm256_set1_epi16(1), _mm256_setzero_si256());
        let mut accv = _mm256_setzero_ps();
        let mut accs = [[0f32; A]; R];
        for i in 0..rows[0].len() / 34 {
            let (half, offset) = (i / 2, 128 * (i % 2));
            let mut sums = [[zero; A]; R];
            for g in 0..4 {
                // The code bytes are loaded again for each group (from L1): eight tiles of them do not fit the
                // registers beside the sums.
                let w: [__m256i; R] = std::array::from_fn(|r| _mm256_and_si256(_mm256_srl_epi16(
                    _mm256_loadu_si256(rows[r].as_ptr().add(34 * i).cast()), _mm_cvtsi32_si128(2 * g as i32)), m3));
                for a in 0..A {
                    let x = q8(&xs[a][half], offset + 32 * g);
                    for r in 0..R { sums[r][a] = _mm256_add_epi16(sums[r][a], _mm256_maddubs_epi16(w[r], x)); }
                }
            }
            let bs: [__m256i; A] = std::array::from_fn(|a| _mm256_zextsi128_si256(_mm_loadu_si128(xs[a][half].bs.as_ptr().add(offset / 16).cast())));
            let dots: [[__m256i; A]; R] = std::array::from_fn(|r| std::array::from_fn(|a| _mm256_madd_epi16(_mm256_sub_epi16(sums[r][a], bs[a]), ones)));
            let d: [f32; R] = std::array::from_fn(|r| d16(&rows[r][34 * i + 32..]));
            if R * A == 8 {
                let t = hsum8(std::array::from_fn(|k| dots[k / A][k % A]));
                let sc: [f32; 8] = std::array::from_fn(|k| d[k / A] * xs[k % A][half].d);
                let sc = _mm256_setr_ps(sc[0], sc[1], sc[2], sc[3], sc[4], sc[5], sc[6], sc[7]);
                accv = _mm256_fmadd_ps(sc, _mm256_cvtepi32_ps(t), accv);
            } else {
                for r in 0..R {
                    for a in 0..A { accs[r][a] = (d[r] * xs[a][half].d).mul_add(hsum_i32(dots[r][a]) as f32, accs[r][a]); }
                }
            }
        }
        if R * A == 8 {
            let mut lanes = [0f32; 8];
            _mm256_storeu_ps(lanes.as_mut_ptr(), accv);
            for (k, v) in lanes.into_iter().enumerate() { accs[k / A][k % A] = v; }
        }
        accs
    }
}

/// The four vectors follow the PTQ1_0 file's interleaved trit layout. Each 16-bit
/// multiplier selects a power of three for two packed bytes. Masking after the
/// multiply isolates the low byte, independently of the adjacent byte.
#[inline(always)]
fn ptq1_0<const N: usize>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
    unsafe {
        let powers = |lo, hi| _mm256_set_m128i(_mm_set1_epi16(hi), _mm_set1_epi16(lo));
        let c0 = powers(1, 3);
        let c1 = powers(9, 27);
        let c2 = _mm256_set_m128i(_mm_set_epi64x(0x0003000300030003, 0x0001000100010001), _mm_set1_epi16(81));
        let c3 = _mm256_setr_epi16(9, 9, 9, 9, 27, 27, 27, 27, 81, 81, 81, 81, 1, 3, 9, 27);
        let tail = _mm_setr_epi8(4, 5, 6, 7, 8, 9, 10, 11, 4, 5, 6, 7, 8, 9, 10, 11);
        let last = _mm_setr_epi8(4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 12, 13, 12, 13, 12, 13);
        let ones = _mm256_set1_epi8(1);
        let byte_mask = _mm256_set1_epi16(255);
        let trits = |packed, pow| {
            let even = _mm256_and_si256(_mm256_mullo_epi16(packed, pow), byte_mask);
            let odd = _mm256_slli_epi16::<8>(_mm256_mullo_epi16(_mm256_srli_epi16::<8>(packed), pow));
            let biased = _mm256_xor_si256(_mm256_or_si256(even, odd), _mm256_set1_epi8(-128));
            _mm256_sub_epi8(_mm256_set1_epi8(-1), _mm256_add_epi8(
                _mm256_cmpgt_epi8(biased, _mm256_set1_epi8(-43)),
                _mm256_cmpgt_epi8(biased, _mm256_set1_epi8(42)),
            ))
        };
        let mut acc = [_mm256_setzero_ps(); N];
        for (i, b) in row.chunks_exact(28).enumerate() {
            let head = _mm_loadu_si128(b.as_ptr().cast());
            let end = _mm_loadu_si128(b.as_ptr().add(12).cast());
            let repeated = _mm256_broadcastsi128_si256(head);
            let weights = [
                trits(repeated, c0),
                trits(repeated, c1),
                trits(_mm256_set_m128i(_mm_shuffle_epi8(end, tail), head), c2),
                trits(_mm256_set_m128i(_mm_shuffle_epi8(end, last), _mm_shuffle_epi8(end, tail)), c3),
            ];
            let d = d16(&b[26..]);
            for (acc, x) in acc.iter_mut().zip(xs) {
                let y = &x[i / 2];
                let offset = 128 * (i % 2);
                let mut sum = _mm256_setzero_si256();
                for (g, w) in weights.into_iter().enumerate() {
                    let signed = _mm256_sign_epi8(q8(y, offset + 32 * g), w);
                    sum = _mm256_add_epi16(sum, _mm256_maddubs_epi16(ones, signed));
                }
                let dot = _mm256_madd_epi16(sum, _mm256_set1_epi16(1));
                *acc = _mm256_fmadd_ps(_mm256_set1_ps(d * y.d), _mm256_cvtepi32_ps(dot), *acc);
            }
        }
        acc.map(|v| hsum(v))
    }
}

/// Ternary `TQ1_0` (54 bytes = 256 trits in `{-1, 0, +1}`, f16 `d`): unpack `u_n = trit + 1` in `{0, 1, 2}`
/// via `(3 * (v * 3^n mod 256)) >> 8` (`> 85` and `> 170`), dot against signed `Q8K` with `_mm256_maddubs_epi16`,
/// and subtract `y.bs` once per block to account for the `-1` offset.
pub fn dot_tq1_0(row: &[u8], xq: &[Q8K]) -> f32 {
    unsafe {
        let flip = _mm256_set1_epi8(-128i8);
        let th1 = _mm256_set1_epi8(-43i8);
        let th2 = _mm256_set1_epi8(42i8);
        let zero = _mm256_setzero_si256();
        let ones16 = _mm256_set1_epi16(1);
        let trits_u = |q: __m256i| -> __m256i {
            let qb = _mm256_xor_si256(q, flip);
            _mm256_sub_epi8(zero, _mm256_add_epi8(_mm256_cmpgt_epi8(qb, th1), _mm256_cmpgt_epi8(qb, th2)))
        };
        let mul3 = |q: __m256i| _mm256_add_epi8(_mm256_add_epi8(q, q), q);
        let mul3_128 = |q: __m128i| _mm_add_epi8(_mm_add_epi8(q, q), q);
        let mut acc = _mm256_setzero_ps();
        for (b, y) in row.chunks_exact(54).zip(xq) {
            let mut sum16 = zero;
            let mut q0 = ld(b, 0);
            for n in 0..5 {
                sum16 = _mm256_add_epi16(sum16, _mm256_maddubs_epi16(trits_u(q0), q8(y, 32 * n)));
                if n < 4 { q0 = mul3(q0); }
            }
            let q1_0 = _mm_loadu_si128(b.as_ptr().add(32) as *const __m128i);
            let p01 = _mm256_set_m128i(mul3_128(q1_0), q1_0);
            sum16 = _mm256_add_epi16(sum16, _mm256_maddubs_epi16(trits_u(p01), q8(y, 160)));
            let p23 = mul3(mul3(p01));
            sum16 = _mm256_add_epi16(sum16, _mm256_maddubs_epi16(trits_u(p23), q8(y, 192)));
            let q1_4 = mul3_128(_mm256_extracti128_si256::<1>(p23));
            let bm = |m: u8| u32::from_le_bytes([b[48].wrapping_mul(m), b[49].wrapping_mul(m), b[50].wrapping_mul(m), b[51].wrapping_mul(m)]) as i32;
            let qh = _mm_set_epi32(bm(27), bm(9), bm(3), bm(1));
            let p4h = _mm256_set_m128i(qh, q1_4);
            sum16 = _mm256_add_epi16(sum16, _mm256_maddubs_epi16(trits_u(p4h), q8(y, 224)));
            let bs = _mm256_loadu_si256(y.bs.as_ptr() as *const __m256i);
            let sum32 = _mm256_madd_epi16(_mm256_sub_epi16(sum16, bs), ones16);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d16(&b[52..]) * y.d), _mm256_cvtepi32_ps(sum32), acc);
        }
        hsum(acc)
    }
}

// Eight MX blocks share a Q8_K activation scale. Keep the integer reductions
// and scale products in vectors, then add blocks in the reference order.
pub fn dot_mxfp4(row: &[u8], xq: &[Q8K]) -> f32 {
    let mut sum = 0.0;
    unsafe {
        let lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(crate::quant::KVALUES_FP4.as_ptr().cast()));
        let dot = |b: &[u8], q| {
            let packed = _mm_loadu_si128(b[1..17].as_ptr().cast());
            let codes = _mm256_set_m128i(_mm_srli_epi16::<4>(packed), packed);
            let w = _mm256_shuffle_epi8(lut, _mm256_and_si256(codes, _mm256_set1_epi8(15)));
            let (a, b) = (_mm256_abs_epi8(w), _mm256_sign_epi8(q, w));
            #[cfg(all(target_feature = "avx512vl", target_feature = "avx512vnni"))]
            { _mm256_dpbusd_epi32(_mm256_setzero_si256(), a, b) }
            #[cfg(not(all(target_feature = "avx512vl", target_feature = "avx512vnni")))]
            { _mm256_madd_epi16(_mm256_maddubs_epi16(a, b), _mm256_set1_epi16(1)) }
        };
        for (i, b) in row.chunks(136).enumerate() {
            let x = &xq[i];
            if b.len() == 136 {
                let dots = hsum8(std::array::from_fn(|j| dot(&b[17*j..], q8(x, 32*j))));
                let exps: [i32; 8] = std::array::from_fn(|j| b[17*j] as i32);
                let e = _mm256_loadu_si256(exps.as_ptr().cast());
                let normal = _mm256_slli_epi32::<23>(_mm256_sub_epi32(e, _mm256_set1_epi32(1)));
                let tiny = _mm256_sllv_epi32(_mm256_set1_epi32(0x0020_0000), e);
                let scales = _mm256_castsi256_ps(_mm256_blendv_epi8(normal, tiny, _mm256_cmpgt_epi32(_mm256_set1_epi32(2), e)));
                let vals = _mm256_mul_ps(_mm256_set1_ps(x.d), _mm256_mul_ps(scales, _mm256_cvtepi32_ps(dots)));
                let mut tmp = [0f32; 8];
                _mm256_storeu_ps(tmp.as_mut_ptr(), vals);
                for v in tmp { sum += v; }
            } else {
                for (j, t) in b.chunks_exact(17).enumerate() {
                    sum += x.d * (crate::quant::mxfp4_scale(t[0]) * hsum_i32(dot(t, q8(x, j*32))) as f32);
                }
            }
        }
    }
    sum
}

/// NVFP4 (see `super::dot_nvfp4`): 64 values per 36-byte block across 4 sub-blocks of 16, processed two sub-blocks
/// (32 values) per AVX2 step with `_mm_shuffle_epi8` + `_mm256_maddubs_epi16`.
pub fn dot_nvfp4(row: &[u8], xq: &[Q8K]) -> f32 {
    unsafe {
        let values = _mm_loadu_si128(crate::quant::KVALUES_FP4.as_ptr() as *const __m128i);
        let (m4, ones) = (_mm_set1_epi8(0xF), _mm256_set1_epi16(1));
        let mut acc = _mm256_setzero_ps();
        for (i, b) in row.chunks_exact(36).enumerate() {
            let (y, o) = (&xq[i / 4], (i % 4) * 64);
            for h in 0..2 {
                let s0 = 2 * h;
                let bits0 = _mm_loadl_epi64(b.as_ptr().add(4 + 8 * s0) as *const __m128i);
                let bits1 = _mm_loadl_epi64(b.as_ptr().add(12 + 8 * s0) as *const __m128i);
                let w0 = _mm_unpacklo_epi64(
                    _mm_shuffle_epi8(values, _mm_and_si128(bits0, m4)),
                    _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(bits0, 4), m4)),
                );
                let w1 = _mm_unpacklo_epi64(
                    _mm_shuffle_epi8(values, _mm_and_si128(bits1, m4)),
                    _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(bits1, 4), m4)),
                );
                let w = _mm256_set_m128i(w1, w0);
                let p16 = _mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(q8(y, o + 32 * h), w));
                let p32 = _mm256_madd_epi16(p16, ones);
                let d = _mm256_set_m128(
                    _mm_set1_ps(crate::quant::ue4m3(b[s0 + 1]) * y.d),
                    _mm_set1_ps(crate::quant::ue4m3(b[s0]) * y.d),
                );
                acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(p32), acc);
            }
        }
        hsum(acc)
    }
}

/// IQ4_NL (see `super::dot_iq4nl`): two 32-value blocks per step so the two lookups and FMAs overlap.
pub fn dot_iq4nl(row: &[u8], xq: &[Q8K]) -> f32 {
    unsafe {
        let values = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
        let (m4, ones) = (_mm_set1_epi8(0xF), _mm256_set1_epi16(1));
        let (mut acc0, mut acc1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        let blk = |b: &[u8], y: &Q8K, o: usize| {
            let bits = _mm_loadu_si128(b.as_ptr().add(2) as *const __m128i);
            let w = _mm256_set_m128i(_mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(bits, 4), m4)),
                                     _mm_shuffle_epi8(values, _mm_and_si128(bits, m4)));
            let p16 = _mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(q8(y, o), w));
            (_mm256_cvtepi32_ps(_mm256_madd_epi16(p16, ones)), ds(b, y.d))
        };
        let mut it = row.chunks_exact(36).enumerate();
        for (i, b2) in &mut it {
            let (y, o) = (&xq[2 * i / 8], 2 * i % 8 * 32);
            let (s0, d0) = blk(&b2[..18], y, o);
            let (s1, d1) = blk(&b2[18..], y, o + 32);
            acc0 = _mm256_fmadd_ps(d0, s0, acc0);
            acc1 = _mm256_fmadd_ps(d1, s1, acc1);
        }
        let n = row.len() / 18;
        if n % 2 == 1 {
            let i = n - 1;
            let (s, d) = blk(&row[18 * i..18 * i + 18], &xq[i / 8], i % 8 * 32);
            acc0 = _mm256_fmadd_ps(d, s, acc0);
        }
        hsum(_mm256_add_ps(acc0, acc1))
    }
}

/// `dot_iq4nl` of one row with four activations (see `super::int_dot4`).
#[inline(always)]
pub fn dot4_iq4nl(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq4nl(row, xq) }
#[inline(always)] pub fn dot8_iq4nl(row: &[u8], xq: [&[Q8K]; 8]) -> [f32; 8] { dotn_iq4nl(row, xq) }
#[inline(always)] pub fn dot16_iq4nl(row: &[u8], xq: [&[Q8K]; 16]) -> [f32; 16] { dotn_iq4nl(row, xq) }
#[inline(always)]
fn dotn_iq4nl<const N: usize>(row: &[u8], xq: [&[Q8K]; N]) -> [f32; N] {
    unsafe {
        let values = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
        let (m4, ones) = (_mm_set1_epi8(0xF), _mm256_set1_epi16(1));
        // Sums of the even and of the odd blocks, as the two accumulators of `dot_iq4nl`.
        let (mut even, mut odd) = ([_mm256_setzero_ps(); N], [_mm256_setzero_ps(); N]);
        let blk = |b: &[u8], i: usize, acc: &mut [__m256; N]| {
            let bits = _mm_loadu_si128(b.as_ptr().add(2) as *const __m128i);
            let w = _mm256_set_m128i(_mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(bits, 4), m4)),
                                     _mm_shuffle_epi8(values, _mm_and_si128(bits, m4)));
            let aw = _mm256_sign_epi8(w, w);
            for k in 0..N {
                let y = &xq[k][i / 8];
                let p16 = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(q8(y, i % 8 * 32), w));
                acc[k] = _mm256_fmadd_ps(ds(b, y.d), _mm256_cvtepi32_ps(_mm256_madd_epi16(p16, ones)), acc[k]);
            }
        };
        let mut it = row.chunks_exact(36).enumerate();
        for (i, b2) in &mut it {
            blk(&b2[..18], 2 * i, &mut even);
            blk(&b2[18..], 2 * i + 1, &mut odd);
        }
        let n = row.len() / 18;
        if n % 2 == 1 { blk(&row[18 * (n - 1)..18 * n], n - 1, &mut even); }
        std::array::from_fn(|k| hsum(_mm256_add_ps(even[k], odd[k])))
    }
}

/// Pair sums `p` (16 i16) times `lo` (first 8, values 0..16) and `hi` (last 8), summed into 8 i32.
#[inline(always)]
unsafe fn udot_scale(p: __m256i, lo: i32, hi: i32) -> __m256i { unsafe {
    _mm256_madd_epi16(p, _mm256_set_m128i(_mm_set1_epi16(hi as i16), _mm_set1_epi16(lo as i16)))
} }
/// `(w · q8)` per 16 values times `lo` (first 16) and `hi` (last 16), for 32 weights in 0..=127.
#[inline(always)]
unsafe fn udot32(w: __m256i, q8: __m256i, lo: i32, hi: i32) -> __m256i { unsafe { udot_scale(_mm256_maddubs_epi16(w, q8), lo, hi) } }
/// `(w · q8)` times a uniform scale `s` across all 32 values.
#[inline(always)]
unsafe fn udot32_1(w: __m256i, q8: __m256i, s: i32) -> __m256i { unsafe {
    _mm256_madd_epi16(_mm256_maddubs_epi16(w, q8), _mm256_set1_epi16(s as i16))
} }
/// Unpack the 8 (scale, min) pairs of a Q4_K / Q5_K block in 3 u32 loads (exact bits of `scale_min_k4`).
#[inline(always)]
fn unpack_k4_sm(sc_bytes: &[u8]) -> (u64, u64) {
    let u0 = u32::from_le_bytes(sc_bytes[0..4].try_into().unwrap());
    let u1 = u32::from_le_bytes(sc_bytes[4..8].try_into().unwrap());
    let u2 = u32::from_le_bytes(sc_bytes[8..12].try_into().unwrap());
    let (k1, k2, k3) = (0x3f3f3f3fu32, 0x0f0f0f0fu32, 0x03030303u32);
    let sc = (u0 & k1) as u64 | (((u2 & k2) | (((u0 >> 6) & k3) << 4)) as u64) << 32;
    let mn = (u1 & k1) as u64 | ((((u2 >> 4) & k2) | (((u1 >> 6) & k3) << 4)) as u64) << 32;
    (sc, mn)
}
/// Exact integer sum `sum_{j=0..8} mn[j] * (y.bs[2j] + y.bs[2j+1])` via AVX2 `vpmaddwd`.
#[inline(always)]
unsafe fn k4_min_dot(mn: u64, y: &Q8K) -> i32 { unsafe {
    let m8 = _mm_cvtsi64_si128(mn as i64);
    let dup = _mm_unpacklo_epi8(m8, m8);
    let m16 = _mm256_cvtepu8_epi16(dup);
    let bs = _mm256_loadu_si256(y.bs.as_ptr() as *const __m256i);
    hsum_i32(_mm256_madd_epi16(m16, bs))
} }
/// Eight copies of `d16(b) * d`, the same bits. A scalar f16 load compiles to `vpinsrw` into a register that the
/// accumulator may hold, and then each block waits for the block before it; a broadcast has no such input.
#[inline(always)]
unsafe fn ds(b: &[u8], d: f32) -> __m256 { unsafe {
    #[cfg(target_feature = "f16c")]
    return _mm256_mul_ps(_mm256_cvtph_ps(_mm_set1_epi16(i16::from_le_bytes([b[0], b[1]]))), _mm256_set1_ps(d));
    #[cfg(not(target_feature = "f16c"))]
    _mm256_set1_ps(d16(b) * d)
} }
#[inline(always)]
unsafe fn q8(y: &Q8K, i: usize) -> __m256i { unsafe { _mm256_loadu_si256(y.qs.as_ptr().add(i) as *const __m256i) } }
#[inline(always)]
unsafe fn ld(b: &[u8], i: usize) -> __m256i { unsafe { _mm256_loadu_si256(b[i..i + 32].as_ptr() as *const __m256i) } }
/// Crumb `k` (bits 2k, 2k+1) of every byte.
#[inline(always)]
unsafe fn crumb(v: __m256i, k: usize) -> __m256i { unsafe {
    _mm256_and_si256(_mm256_srl_epi16(v, _mm_cvtsi32_si128(2 * k as i32)), _mm256_set1_epi8(3))
} }
/// Compile-time immediate version of `crumb` (eliminates variable XMM shift).
#[inline(always)]
unsafe fn crumb_c<const K: i32>(v: __m256i) -> __m256i { unsafe {
    let shifted = match K {
        0 => v,
        1 => _mm256_srli_epi16(v, 2),
        2 => _mm256_srli_epi16(v, 4),
        _ => _mm256_srli_epi16(v, 6),
    };
    _mm256_and_si256(shifted, _mm256_set1_epi8(3))
} }

pub fn dot_iq2xxs(row: &[u8], xq: &[Q8K]) -> f32 {
    unsafe {
        let mut acc = _mm256_setzero_ps();
        for (b, y) in row.chunks_exact(66).zip(xq) {
            let mut sumi = _mm256_setzero_si256();
            for ib in 0..8 {
                let g = |l: usize| lookup(&IQ2XXS_GRID[b[2 + 8 * ib + l] as usize]) as i64;
                let aux = u32::from_le_bytes(b[6 + 8 * ib..10 + 8 * ib].try_into().unwrap());
                let s = |l: u32| sg(((aux >> (7 * l)) & 127) as usize);
                let grid = _mm256_set_epi64x(g(3), g(2), g(1), g(0));
                let dot = _mm256_maddubs_epi16(grid, _mm256_sign_epi8(q8(y, 32 * ib), _mm256_set_epi64x(s(3), s(2), s(1), s(0))));
                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(dot, _mm256_set1_epi16(2 * (aux >> 28) as i16 + 1)));
            }
            acc = _mm256_fmadd_ps(ds(b, y.d), _mm256_cvtepi32_ps(sumi), acc);
        }
        0.125 * hsum(acc)
    }
}

/// `dot_iq2xxs` of one row with four activations (see `super::int_dot4`): the grid, signs and scale once.
#[inline(always)]
pub fn dot4_iq2xxs(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq2xxs(row, xq) }
/// Eight activations a row read (`super::int_dot8`), the same sums as one at a time.
#[inline(always)] pub fn dot8_iq2xxs(row: &[u8], xq: [&[Q8K]; 8]) -> [f32; 8] { dotn_iq2xxs(row, xq) }
#[inline(always)] pub fn dot8_iq2xs(row: &[u8], xq: [&[Q8K]; 8]) -> [f32; 8] { dotn_iq2xs(row, xq) }
#[inline(always)] pub fn dot8_iq2s(row: &[u8], xq: [&[Q8K]; 8]) -> [f32; 8] { dotn_iq2s(row, xq) }
#[inline(always)] pub fn dot8_iq3xxs(row: &[u8], xq: [&[Q8K]; 8]) -> [f32; 8] { dotn_iq3xxs(row, xq) }
#[inline(always)] pub fn dot8_iq3s(row: &[u8], xq: [&[Q8K]; 8]) -> [f32; 8] { dotn_iq3s(row, xq) }
#[inline(always)]
pub(super) fn dotn_iq2xxs<const N: usize>(row: &[u8], xq: [&[Q8K]; N]) -> [f32; N] {
    unsafe {
        let mut acc = [_mm256_setzero_ps(); N];
        for (i, b) in row.chunks_exact(66).enumerate() {
            let mut sumi = [_mm256_setzero_si256(); N];
            for ib in 0..8 {
                let g = |l: usize| lookup(&IQ2XXS_GRID[b[2 + 8 * ib + l] as usize]) as i64;
                let aux = u32::from_le_bytes(b[6 + 8 * ib..10 + 8 * ib].try_into().unwrap());
                let s = |l: u32| sg(((aux >> (7 * l)) & 127) as usize);
                let grid = _mm256_set_epi64x(g(3), g(2), g(1), g(0));
                let signs = _mm256_set_epi64x(s(3), s(2), s(1), s(0));
                let sc = _mm256_set1_epi16(2 * (aux >> 28) as i16 + 1);
                for k in 0..N {
                    let dot = _mm256_maddubs_epi16(grid, _mm256_sign_epi8(q8(&xq[k][i], 32 * ib), signs));
                    sumi[k] = _mm256_add_epi32(sumi[k], _mm256_madd_epi16(dot, sc));
                }
            }
            for k in 0..N { acc[k] = _mm256_fmadd_ps(ds(b, xq[k][i].d), _mm256_cvtepi32_ps(sumi[k]), acc[k]); }
        }
        acc.map(|a| 0.125 * hsum(a))
    }
}

pub fn dot_iq2s(row: &[u8], xq: &[Q8K]) -> f32 { dotn_iq2s(row, [xq])[0] }
#[inline(always)]
pub fn dot4_iq2s(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq2s(row, xq) }
#[inline(always)]
fn dotn_iq2s<const N: usize>(row: &[u8], xq: [&[Q8K]; N]) -> [f32; N] {
    unsafe {
        // As in dot_iq3s: byte k of a lane picks sign byte k / 8, then bit k % 8.
        let m1 = _mm256_set_epi64x(0x0303030303030303, 0x0202020202020202, 0x0101010101010101, 0);
        let m2 = _mm256_set1_epi64x(0x8040201008040201u64 as i64);
        // Grid index high bits: word p of the 32 indices takes qh[p / 4] << (8 - 2 * (p % 4)) & 0x300.
        let hq0 = _mm256_set_epi64x(0x8003800380038003u64 as i64, 0x8002800280028002u64 as i64, 0x8001800180018001u64 as i64, 0x8000800080008000u64 as i64);
        let hq1 = _mm256_add_epi16(hq0, _mm256_set1_epi16(4));
        let hmul = _mm256_set1_epi64x(0x0004_0010_0040_0100);
        let h3 = _mm256_set1_epi16(0x300);
        // Scale words: the low lane takes byte 2 ib of the 16 block scales, the high lane byte 2 ib + 1.
        let sm0 = _mm256_set_epi64x(0x8001800180018001u64 as i64, 0x8001800180018001u64 as i64, 0x8000800080008000u64 as i64, 0x8000800080008000u64 as i64);
        let (sstep, n15) = (_mm256_set1_epi16(2), _mm_set1_epi8(15));
        let mut acc = [_mm256_setzero_ps(); N];
        for (i, b) in row.chunks_exact(82).enumerate() {
            let qh = _mm256_broadcastsi128_si256(_mm_loadl_epi64(b[66..74].as_ptr() as *const __m128i));
            let mut idx = [0u16; 32];
            for (h, hq) in [hq0, hq1].into_iter().enumerate() {
                let lo = _mm256_cvtepu8_epi16(_mm_loadu_si128(b[2 + 16 * h..18 + 16 * h].as_ptr() as *const __m128i));
                let hi = _mm256_and_si256(_mm256_mullo_epi16(_mm256_shuffle_epi8(qh, hq), hmul), h3);
                _mm256_storeu_si256(idx[16 * h..].as_mut_ptr() as *mut __m256i, _mm256_or_si256(lo, hi));
            }
            let sc = _mm_loadl_epi64(b[74..82].as_ptr() as *const __m128i);
            let sc = _mm_unpacklo_epi8(_mm_and_si128(sc, n15), _mm_and_si128(_mm_srli_epi16(sc, 4), n15));
            let sc = _mm256_broadcastsi128_si256(_mm_add_epi8(_mm_add_epi8(sc, sc), _mm_set1_epi8(1)));
            let (mut sm, mut sumi) = (sm0, [_mm256_setzero_si256(); N]);
            for ib in 0..8 {
                let g = |l: usize| IQ2S_GRID[idx[4 * ib + l] as usize & 1023] as i64;
                let grid = _mm256_set_epi64x(g(3), g(2), g(1), g(0));
                let sb = i32::from_le_bytes(b[34 + 4 * ib..38 + 4 * ib].try_into().unwrap());
                let s = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(sb), m1), m2), m2);
                let ls = _mm256_shuffle_epi8(sc, sm);
                for k in 0..N {
                    let dot = _mm256_maddubs_epi16(grid, _mm256_sub_epi8(_mm256_xor_si256(s, q8(&xq[k][i], 32 * ib)), s));
                    sumi[k] = _mm256_add_epi32(sumi[k], _mm256_madd_epi16(dot, ls));
                }
                sm = _mm256_add_epi16(sm, sstep);
            }
            for k in 0..N { acc[k] = _mm256_fmadd_ps(ds(b, xq[k][i].d), _mm256_cvtepi32_ps(sumi[k]), acc[k]); }
        }
        acc.map(|a| 0.125 * hsum(a))
    }
}

/// Form four 11-bit (S) or 12-bit (M, includes the delta sign) table indices.
/// On native Intel builds two PDEP instructions put the fields in four u16 lanes.
/// Keep the shift path on AMD targets, where earlier CPUs implement PDEP in microcode.
#[inline(always)]
fn iq1_indices<const BITS: usize>(low: &[u8], high: usize) -> [usize; 4] {
    let mask = (1 << BITS) - 1;
    #[cfg(all(target_feature = "bmi2", not(target_feature = "sse4a")))]
    {
        let bytes = u32::from_le_bytes(low[..4].try_into().unwrap());
        let lanes = 0x0001_0001_0001_0001u64;
        // SAFETY: this branch is compiled only with BMI2 enabled.
        let packed = unsafe {
            _pdep_u64(bytes as u64, 255 * lanes) | _pdep_u64(high as u64, (mask as u64 * lanes) << 8)
        };
        std::array::from_fn(|j| (packed >> (16 * j)) as usize & ((mask << 8) | 255))
    }
    #[cfg(not(all(target_feature = "bmi2", not(target_feature = "sse4a"))))]
    std::array::from_fn(|j| low[j] as usize | ((high >> (BITS * j)) & mask) << 8)
}

pub fn dot_iq1s(row: &[u8], xq: &[Q8K]) -> f32 { dotn_iq1s(row, [xq])[0] }
#[inline(always)]
pub fn dot4_iq1s(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq1s(row, xq) }
#[inline(always)]
pub(super) fn dotn_iq1s<const N: usize>(row: &[u8], xq: [&[Q8K]; N]) -> [f32; N] {
    unsafe {
        let mut acc = [_mm256_setzero_ps(); N];
        let mut sumf = [0f32; N];
        for (i, b) in row.chunks_exact(50).enumerate() {
            let mut sumi = [_mm256_setzero_si256(); N];
            for ib in 0..8 {
                let qh = u16::from_le_bytes([b[34 + 2 * ib], b[35 + 2 * ib]]) as usize;
                let idx = iq1_indices::<3>(&b[2 + 4 * ib..], qh);
                let g = |l: usize| lookup(&IQ1S_GRID[idx[l]]) as i64;
                let scale = 2 * ((qh >> 12) & 7) as i16 + 1;
                let grid = _mm256_set_epi64x(g(3), g(2), g(1), g(0));
                for k in 0..N {
                    // Grid values are -1, 0, 1. The sign instruction also zeroes a
                    // zero weight. For batches, accumulate scaled pairs in i16:
                    // 8 groups * 2 values * 127 * 15 = 30480 at most.
                    let x = _mm256_sign_epi8(q8(&xq[k][i], 32 * ib), grid);
                    if N == 1 {
                        let p = _mm256_maddubs_epi16(_mm256_sign_epi8(grid, grid), x);
                        sumi[k] = _mm256_add_epi32(sumi[k], _mm256_madd_epi16(p, _mm256_set1_epi16(scale)));
                    } else {
                        let p = _mm256_maddubs_epi16(_mm256_set1_epi8(scale as i8), x);
                        sumi[k] = _mm256_add_epi16(sumi[k], p);
                    }
                }
            }
            // Delta term: sum of ±scale (sign in bit 15 of qh) times each 32 values' q8 sum.
            let qh = _mm_loadu_si128(b[34..50].as_ptr() as *const __m128i);
            let ls = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh, 12), _mm_set1_epi16(7)), 1), _mm_set1_epi16(1));
            let ls = _mm_sign_epi16(ls, _mm_or_si128(qh, _mm_set1_epi16(1)));
            let (l0, l1) = (_mm_unpacklo_epi16(ls, ls), _mm_unpackhi_epi16(ls, ls));
            for k in 0..N {
                let y = &xq[k][i];
                let bs = |i: usize| _mm_loadu_si128(y.bs[8 * i..].as_ptr() as *const __m128i);
                let s = _mm_add_epi32(_mm_madd_epi16(l0, bs(0)), _mm_madd_epi16(l1, bs(1)));
                let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b01_00_11_10));
                let s1 = _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_shuffle_epi32(s, 0b10_11_00_01)));
                if N > 1 { sumi[k] = _mm256_madd_epi16(sumi[k], _mm256_set1_epi16(1)); }
                acc[k] = _mm256_fmadd_ps(ds(b, y.d), _mm256_cvtepi32_ps(sumi[k]), acc[k]);
                sumf[k] += d16(b) * y.d * 0.125 * s1 as f32;
            }
        }
        std::array::from_fn(|k| hsum(acc[k]) + sumf[k])
    }
}

/// IQ1_M weights plus 9 (8 * grid + 8, plus 2 when the delta is +1), indexed by the 8 grid bits, then 3 high grid
/// bits and the delta sign bit (a qh nibble).
static IQ1M_W: std::sync::LazyLock<Box<[u64; 4096]>> = std::sync::LazyLock::new(|| {
    let mut t = Box::new([0u64; 4096]);
    for (i, w) in t.iter_mut().enumerate() {
        let d = if i & 2048 != 0 { 8 } else { 10 };
        *w = u64::from_le_bytes(IQ1S_GRID[i & 2047].to_le_bytes().map(|g| (8 * g as i8 + d) as u8));
    }
    t
});

pub fn dot_iq1m(row: &[u8], xq: &[Q8K]) -> f32 { dotn_iq1m(row, [xq])[0] }
#[inline(always)]
pub fn dot4_iq1m(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq1m(row, xq) }
#[inline(always)]
pub(super) fn dotn_iq1m<const N: usize>(row: &[u8], xq: [&[Q8K]; N]) -> [f32; N] {
    unsafe {
        let t = &**IQ1M_W;
        let mut acc = [_mm256_setzero_ps(); N];
        for (i, b) in row.chunks_exact(56).enumerate() {
            // Weights 8 * grid + delta (-9..=9), so one 0.125 at the end gives grid + delta / 8. The table holds
            // them plus 9 (unsigned for maddubs). The 9 * q8 that adds is taken off once per block from the
            // activations' 16-value sums: the integer totals are the same.
            let sc = u64::from_le_bytes(b[48..56].try_into().unwrap());
            let ls: [i16; 16] = std::array::from_fn(|i| 2 * ((sc >> (16 * (i / 4) + 3 * (i % 4))) & 7) as i16 + 1);
            let lsall = _mm256_loadu_si256(ls.as_ptr() as *const __m256i);
            let mut sumi: [__m256i; N] = std::array::from_fn(|k| {
                let off = _mm256_madd_epi16(lsall, _mm256_loadu_si256(xq[k][i].bs.as_ptr() as *const __m256i));
                _mm256_sub_epi32(_mm256_setzero_si256(), _mm256_add_epi32(_mm256_slli_epi32(off, 3), off))
            });
            for ib in 0..8 {
                let lsv = _mm256_set_m128i(_mm_set1_epi16(ls[2 * ib + 1]), _mm_set1_epi16(ls[2 * ib]));
                let qh = u16::from_le_bytes([b[32 + 2 * ib], b[33 + 2 * ib]]) as usize;
                let idx = iq1_indices::<4>(&b[4 * ib..], qh);
                let g = |l: usize| lookup(&t[idx[l]]) as i64;
                let grid = _mm256_set_epi64x(g(3), g(2), g(1), g(0));
                for k in 0..N {
                    let q = q8(&xq[k][i], 32 * ib);
                    sumi[k] = _mm256_add_epi32(sumi[k], _mm256_madd_epi16(_mm256_maddubs_epi16(grid, q), lsv));
                }
            }
            let d = iq1m_d(b);
            for k in 0..N { acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(d * xq[k][i].d), _mm256_cvtepi32_ps(sumi[k]), acc[k]); }
        }
        acc.map(|a| 0.125 * hsum(a))
    }
}

pub fn dot_q2k(row: &[u8], xq: &[Q8K]) -> f32 {
    unsafe {
        let mut sumf = 0f32;
        for (b, y) in row.chunks_exact(84).zip(xq) {
            let sc = &b[0..16];
            let mut sumi = _mm256_setzero_si256();
            for n in 0..2 {
                let bits = ld(b, 16 + 32 * n);
                for k in 0..4 {
                    let g = 8 * n + 2 * k;
                    sumi = _mm256_add_epi32(sumi, udot32(crumb(bits, k), q8(y, 32 * (4 * n + k)), (sc[g] & 0xF) as i32, (sc[g + 1] & 0xF) as i32));
                }
            }
            let mins = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(_mm_loadu_si128(sc.as_ptr() as *const __m128i), 4), _mm_set1_epi8(0xF)));
            let m = _mm256_madd_epi16(mins, _mm256_loadu_si256(y.bs.as_ptr() as *const __m256i));
            sumf += y.d * d16(&b[80..]) * hsum_i32(sumi) as f32 - y.d * d16(&b[82..]) * hsum_i32(m) as f32;
        }
        sumf
    }
}

/// `dot_q2k` of one row with four activations (see `super::int_dot4`).
#[inline(always)]
pub fn dot4_q2k(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] {
    unsafe {
        let mut sumf = [0f32; 4];
        for (i, b) in row.chunks_exact(84).enumerate() {
            let sc = &b[0..16];
            let mut sumi = [_mm256_setzero_si256(); 4];
            for n in 0..2 {
                let bits = ld(b, 16 + 32 * n);
                for kk in 0..4 {
                    let g = 8 * n + 2 * kk;
                    let w = crumb(bits, kk);
                    for k in 0..4 {
                        sumi[k] = _mm256_add_epi32(sumi[k], udot32(w, q8(&xq[k][i], 32 * (4 * n + kk)), (sc[g] & 0xF) as i32, (sc[g + 1] & 0xF) as i32));
                    }
                }
            }
            let mins = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(_mm_loadu_si128(sc.as_ptr() as *const __m128i), 4), _mm_set1_epi8(0xF)));
            let (d, dm) = (d16(&b[80..]), d16(&b[82..]));
            let m: [__m256i; 4] = std::array::from_fn(|k| _mm256_madd_epi16(mins, _mm256_loadu_si256(xq[k][i].bs.as_ptr() as *const __m256i)));
            let h: [i32; 8] = std::mem::transmute(hsum8([sumi[0], sumi[1], sumi[2], sumi[3], m[0], m[1], m[2], m[3]]));
            for k in 0..4 { let y = &xq[k][i]; sumf[k] += y.d * d * h[k] as f32 - y.d * dm * h[4 + k] as f32; }
        }
        sumf
    }
}

/// `dot_q3k` of one row with four activations (see `super::int_dot4`).
#[inline(always)]
pub fn dot4_q3k(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] {
    unsafe {
        let mut sumf = [0f32; 4];
        for (i, b) in row.chunks_exact(110).enumerate() {
            let (hm, sc) = (ld(b, 0), crate::quant::q3k_scales(b));
            let mut sumi = [_mm256_setzero_si256(); 4];
            for n in 0..2 {
                let bits = ld(b, 32 + 32 * n);
                for kk4 in 0..4 {
                    let kk = 4 * n + kk4;
                    let mask = _mm256_set1_epi8(1 << kk);
                    let low = _mm256_cmpeq_epi8(_mm256_and_si256(hm, mask), _mm256_setzero_si256());
                    let w = _mm256_sub_epi8(crumb(bits, kk4), _mm256_and_si256(low, _mm256_set1_epi8(4)));
                    let aw = _mm256_sign_epi8(w, w);
                    let s = _mm256_set_m128i(_mm_set1_epi16(sc[2 * kk + 1] as i16 - 32), _mm_set1_epi16(sc[2 * kk] as i16 - 32));
                    for k in 0..4 {
                        let p = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(q8(&xq[k][i], 32 * kk), w));
                        sumi[k] = _mm256_add_epi32(sumi[k], _mm256_madd_epi16(p, s));
                    }
                }
            }
            let d = d16(&b[108..]);
            let z = _mm256_setzero_si256();
            let h: [i32; 8] = std::mem::transmute(hsum8([sumi[0], sumi[1], sumi[2], sumi[3], z, z, z, z]));
            for k in 0..4 { sumf[k] += d * xq[k][i].d * h[k] as f32; }
        }
        sumf
    }
}

pub fn dot_q3k(row: &[u8], xq: &[Q8K]) -> f32 {
    unsafe {
        let mut sumf = 0f32;
        for (b, y) in row.chunks_exact(110).zip(xq) {
            let (hm, sc) = (ld(b, 0), crate::quant::q3k_scales(b));
            let mut sumi = _mm256_setzero_si256();
            for n in 0..2 {
                let bits = ld(b, 32 + 32 * n);
                for k in 0..4 {
                    let kk = 4 * n + k;
                    // Weight = crumb - 4 where the high bit is clear; signs moved onto q8 for maddubs.
                    let mask = _mm256_set1_epi8(1 << kk);
                    let low = _mm256_cmpeq_epi8(_mm256_and_si256(hm, mask), _mm256_setzero_si256());
                    let w = _mm256_sub_epi8(crumb(bits, k), _mm256_and_si256(low, _mm256_set1_epi8(4)));
                    let p = _mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(q8(y, 32 * kk), w));
                    let s = _mm256_set_m128i(_mm_set1_epi16(sc[2 * kk + 1] as i16 - 32), _mm_set1_epi16(sc[2 * kk] as i16 - 32));
                    sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(p, s));
                }
            }
            sumf += d16(&b[108..]) * y.d * hsum_i32(sumi) as f32;
        }
        sumf
    }
}

/// The 64 crumbs of a Q2_0 block in element order, as two vectors of 32 bytes.
#[cfg(all(target_feature = "avx512vbmi", target_feature = "avx512vl"))]
#[inline(always)]
unsafe fn q2_0_crumbs(b: &[u8]) -> (__m256i, __m256i) { unsafe {
    // Output byte i of qword t takes bits 16 t + 2 i of the source qword: element 8 t + i of 32.
    let ctl = _mm256_set_epi64x(0x3e3c3a3836343230, 0x2e2c2a2826242220, 0x1e1c1a1816141210, 0x0e0c0a0806040200);
    let h = |o: usize| _mm256_and_si256(_mm256_multishift_epi64_epi8(ctl, _mm256_set1_epi64x(i64::from_le_bytes(b[o..o + 8].try_into().unwrap()))), _mm256_set1_epi8(3));
    (h(2), h(10))
} }
#[cfg(not(all(target_feature = "avx512vbmi", target_feature = "avx512vl")))]
#[inline(always)]
unsafe fn q2_0_crumbs(b: &[u8]) -> (__m256i, __m256i) { unsafe {
    let v = _mm_loadu_si128(b[2..18].as_ptr() as *const __m128i);
    let c = |k: i32| _mm_and_si128(_mm_srl_epi16(v, _mm_cvtsi32_si128(2 * k)), _mm_set1_epi8(3));
    let (c0, c1, c2, c3) = (c(0), c(1), c(2), c(3));
    // Re-interleave the crumbs into element order: byte k holds elements 4k..4k+3.
    let (lo01, lo23) = (_mm_unpacklo_epi8(c0, c1), _mm_unpacklo_epi8(c2, c3));
    let (hi01, hi23) = (_mm_unpackhi_epi8(c0, c1), _mm_unpackhi_epi8(c2, c3));
    (_mm256_set_m128i(_mm_unpackhi_epi16(lo01, lo23), _mm_unpacklo_epi16(lo01, lo23)),
     _mm256_set_m128i(_mm_unpackhi_epi16(hi01, hi23), _mm_unpacklo_epi16(hi01, hi23)))
} }
pub fn dot_q2_0(row: &[u8], xq: &[Q8K]) -> f32 {
    unsafe {
        let (mut acc, mut sumf) = (_mm256_setzero_ps(), 0f32);
        let ones = _mm256_set1_epi16(1);
        for (sb, y) in row.chunks(72).zip(xq) {
            // The sums of y over each 64 values, in lanes 0, 1, 4 and 5.
            let bs = _mm256_madd_epi16(_mm256_loadu_si256(y.bs.as_ptr() as *const __m256i), ones);
            let mut m = [0f32; 8];
            _mm256_storeu_ps(m.as_mut_ptr(), _mm256_cvtepi32_ps(_mm256_hadd_epi32(bs, bs)));
            for (j, b) in sb.chunks_exact(18).enumerate() {
                let (w0, w1) = q2_0_crumbs(b);
                let p = _mm256_add_epi16(_mm256_maddubs_epi16(w0, q8(y, 64 * j)), _mm256_maddubs_epi16(w1, q8(y, 64 * j + 32)));
                let d = d16(b) * y.d;
                acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_madd_epi16(p, ones)), acc);
                sumf -= d * m[j + j / 2 * 2];
            }
        }
        hsum(acc) + sumf
    }
}

/// `dot_q2_0` of one row with four activations (see `super::int_dot4`): each block's crumbs are decoded once,
/// and every lane runs `dot_q2_0`'s operations in its order.
pub fn dot4_q2_0(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_q2_0(row, xq) }
#[inline(always)] pub fn dot8_q2_0(row: &[u8], xq: [&[Q8K]; 8]) -> [f32; 8] { dotn_q2_0(row, xq) }
#[inline(always)] pub fn dot16_q2_0(row: &[u8], xq: [&[Q8K]; 16]) -> [f32; 16] { dotn_q2_0(row, xq) }
#[inline(always)]
fn dotn_q2_0<const N: usize>(row: &[u8], xq: [&[Q8K]; N]) -> [f32; N] {
    unsafe {
        let (mut acc, mut sumf) = ([_mm256_setzero_ps(); N], [0f32; N]);
        let ones = _mm256_set1_epi16(1);
        for (i, sb) in row.chunks(72).enumerate() {
            let m: [[f32; 8]; N] = std::array::from_fn(|k| {
                let bs = _mm256_madd_epi16(_mm256_loadu_si256(xq[k][i].bs.as_ptr() as *const __m256i), ones);
                let mut m = [0f32; 8];
                _mm256_storeu_ps(m.as_mut_ptr(), _mm256_cvtepi32_ps(_mm256_hadd_epi32(bs, bs)));
                m
            });
            for (j, b) in sb.chunks_exact(18).enumerate() {
                let (w0, w1) = q2_0_crumbs(b);
                let db = d16(b);
                for k in 0..N {
                    let y = &xq[k][i];
                    let p = _mm256_add_epi16(_mm256_maddubs_epi16(w0, q8(y, 64 * j)), _mm256_maddubs_epi16(w1, q8(y, 64 * j + 32)));
                    let d = db * y.d;
                    acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_madd_epi16(p, ones)), acc[k]);
                    sumf[k] -= d * m[k][j + j / 2 * 2];
                }
            }
        }
        std::array::from_fn(|k| hsum(acc[k]) + sumf[k])
    }
}

/// Q4_0, Q4_1, Q5_0, Q5_1 (scalar `dot_q4`).
pub fn dot_q4<const T: u8>(row: &[u8], xq: &[Q8K]) -> f32 {
    let (bb, oh, oq) = super::q4_layout(T);
    unsafe {
        let (m4, ones, mut acc, mut sumf) = (_mm_set1_epi8(0xF), _mm256_set1_epi16(1), _mm256_setzero_ps(), 0f32);
        for (i, b) in row.chunks_exact(bb).enumerate() {
            let (y, o) = (&xq[i / 8], i % 8 * 32);
            let q = _mm_loadu_si128(b[oq..oq + 16].as_ptr() as *const __m128i);
            let mut w = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q, 4), m4), _mm_and_si128(q, m4));
            if oh > 0 {  // bit j of qh as 16 in byte j (llama.cpp bytes_from_bits_32)
                let qh = i32::from_le_bytes(b[oh..oh + 4].try_into().unwrap());
                let sh = _mm256_shuffle_epi8(_mm256_set1_epi32(qh), _mm256_set_epi64x(0x0303030303030303, 0x0202020202020202, 0x0101010101010101, 0));
                let set = _mm256_cmpeq_epi8(_mm256_or_si256(sh, _mm256_set1_epi64x(0x7fbfdfeff7fbfdfe)), _mm256_set1_epi64x(-1));
                w = _mm256_or_si256(w, _mm256_and_si256(set, _mm256_set1_epi8(16)));
            }
            let s = _mm256_madd_epi16(_mm256_maddubs_epi16(w, q8(y, o)), ones);
            acc = _mm256_fmadd_ps(ds(b, y.d), _mm256_cvtepi32_ps(s), acc);
            sumf += super::q4_min(T, b) * y.d * (y.bs[o / 16] as i32 + y.bs[o / 16 + 1] as i32) as f32;
        }
        hsum(acc) + sumf
    }
}

/// Horizontal sum of eight i32.
#[inline(always)]
unsafe fn hsum_i32(v: __m256i) -> i32 { unsafe {
    let s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
    let s = _mm_add_epi32(s, _mm_unpackhi_epi64(s, s));
    _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_shuffle_epi32::<1>(s)))
} }

/// Lane j: the sum of the eight i32 of `v[j]` (exact, as eight `hsum_i32`).
#[inline(always)]
unsafe fn hsum8(v: [__m256i; 8]) -> __m256i { unsafe {
    let a = _mm256_hadd_epi32(_mm256_hadd_epi32(v[0], v[1]), _mm256_hadd_epi32(v[2], v[3]));
    let b = _mm256_hadd_epi32(_mm256_hadd_epi32(v[4], v[5]), _mm256_hadd_epi32(v[6], v[7]));
    _mm256_add_epi32(_mm256_permute2x128_si256::<0x20>(a, b), _mm256_permute2x128_si256::<0x31>(a, b))
} }

/// Q8_0 times activation `y` over the blocks (up to 8, one Q8_K block) at `b`, added to `sumf` in the steps of
/// the scalar `dot_q8_0`: d16 * y.d * sum per block, in order.
#[inline(always)]
unsafe fn q8_0_8(b: &[u8], y: &Q8K, sumf: &mut f32) { unsafe {
    let ones = _mm256_set1_epi16(1);
    let s = |j: usize| {
        let w = _mm256_loadu_si256(b[34 * j + 2..].as_ptr() as *const __m256i);
        _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(q8(y, 32 * j), w)), ones)
    };
    if b.len() < 272 {
        for j in 0..b.len() / 34 { *sumf += d16(&b[34 * j..]) * y.d * hsum_i32(s(j)) as f32; }
        return;
    }
    // Convert all eight block scales with one F16C instruction.
    #[cfg(target_feature = "f16c")]
    let scales = {
        let h = |i: usize| i16::from_le_bytes([b[34 * i], b[34 * i + 1]]);
        _mm256_cvtph_ps(_mm_setr_epi16(h(0), h(1), h(2), h(3), h(4), h(5), h(6), h(7)))
    };
    #[cfg(not(target_feature = "f16c"))]
    let scales = _mm256_setr_ps(d16(b), d16(&b[34..]), d16(&b[68..]), d16(&b[102..]), d16(&b[136..]), d16(&b[170..]), d16(&b[204..]), d16(&b[238..]));
    let d = _mm256_mul_ps(scales, _mm256_set1_ps(y.d));
    for v in std::mem::transmute::<__m256, [f32; 8]>(_mm256_mul_ps(d, _mm256_cvtepi32_ps(hsum8(std::array::from_fn(s))))) { *sumf += v; }
} }

/// Two `Q4_K` rows against the same `Q8K` activation, sharing activation loads and bit-identical to `dot_q4k`.
#[inline(always)]
pub(crate) fn dot2_rows_q4k(row0: &[u8], row1: &[u8], xq: &[Q8K]) -> [f32; 2] {
    unsafe {
        let m4 = _mm256_set1_epi8(0xF);
        let (mut sumf0, mut sumf1) = (0f32, 0f32);
        let nb = (row0.len() / 144).min(row1.len() / 144).min(xq.len());
        let (p0, p1) = (row0.as_ptr(), row1.as_ptr());
        for (i, ((b0, b1), y)) in row0.chunks_exact(144).zip(row1.chunks_exact(144)).zip(xq).take(nb).enumerate() {
            if i + 1 < nb {
                let next_off = (i + 1) * 144;
                _mm_prefetch(p0.add(next_off) as *const i8, _MM_HINT_T0);
                _mm_prefetch(p0.add(next_off + 64) as *const i8, _MM_HINT_T0);
                _mm_prefetch(p1.add(next_off) as *const i8, _MM_HINT_T0);
                _mm_prefetch(p1.add(next_off + 64) as *const i8, _MM_HINT_T0);
            }
            let (sc0, mn0) = unpack_k4_sm(&b0[4..16]);
            let (sc1, mn1) = unpack_k4_sm(&b1[4..16]);
            let (mut sumi0, mut sumi1) = (_mm256_setzero_si256(), _mm256_setzero_si256());
            for j in 0..4 {
                let q0 = q8(y, 64 * j);
                let q1 = q8(y, 64 * j + 32);

                let bits0 = ld(b0, 16 + 32 * j);
                let s00 = ((sc0 >> (16 * j)) & 0xFF) as i32;
                let s01 = ((sc0 >> (16 * j + 8)) & 0xFF) as i32;
                let (w00, w01) = (_mm256_and_si256(bits0, m4), _mm256_and_si256(_mm256_srli_epi16(bits0, 4), m4));
                sumi0 = _mm256_add_epi32(sumi0, udot32_1(w00, q0, s00));
                sumi0 = _mm256_add_epi32(sumi0, udot32_1(w01, q1, s01));

                let bits1 = ld(b1, 16 + 32 * j);
                let s10 = ((sc1 >> (16 * j)) & 0xFF) as i32;
                let s11 = ((sc1 >> (16 * j + 8)) & 0xFF) as i32;
                let (w10, w11) = (_mm256_and_si256(bits1, m4), _mm256_and_si256(_mm256_srli_epi16(bits1, 4), m4));
                sumi1 = _mm256_add_epi32(sumi1, udot32_1(w10, q0, s10));
                sumi1 = _mm256_add_epi32(sumi1, udot32_1(w11, q1, s11));
            }
            let (d0, dm0) = (d16(b0), d16(&b0[2..]));
            let (d1, dm1) = (d16(b1), d16(&b1[2..]));
            sumf0 += d0 * y.d * hsum_i32(sumi0) as f32 - dm0 * y.d * k4_min_dot(mn0, y) as f32;
            sumf1 += d1 * y.d * hsum_i32(sumi1) as f32 - dm1 * y.d * k4_min_dot(mn1, y) as f32;
        }
        [sumf0, sumf1]
    }
}

/// The eight 6-bit scales and minima in the Q4_K/Q5_K header (see `scale_min_k4`).
/// Both 128-bit lanes get the scales as bytes. Each minimum is repeated as two i16
/// values, one for each of the two Q8_K sums that belong to its group of 32.
#[inline(always)]
unsafe fn scales_mins(b: &[u8]) -> (__m256i, __m256i) { unsafe {
    let v = _mm_loadu_si128(b[..16].as_ptr().cast());
    let lo = _mm_srli_si128::<4>(v);  // first four scales, first four minima
    let hi = _mm_srli_si128::<12>(v); // low four bits of the remaining scales and minima
    let nibbles = _mm_and_si128(_mm_unpacklo_epi32(hi, _mm_srli_epi16::<4>(hi)), _mm_set1_epi8(15));
    let high = _mm_or_si128(nibbles, _mm_and_si128(_mm_srli_epi16::<2>(lo), _mm_set1_epi8(48)));
    let v = _mm_unpacklo_epi32(_mm_and_si128(lo, _mm_set1_epi8(63)), high);
    (_mm256_broadcastsi128_si256(v), _mm256_cvtepu8_epi16(_mm_unpackhi_epi8(v, v)))
} }

#[test]
fn unpacked_indices_and_scales_match_gguf() {
    let low = [0x00, 0x7f, 0x80, 0xff];
    for high in 0..=u16::MAX as usize {
        assert_eq!(iq1_indices::<3>(&low, high),
            std::array::from_fn(|i| low[i] as usize | ((high >> (3 * i)) & 7) << 8));
        assert_eq!(iq1_indices::<4>(&low, high),
            std::array::from_fn(|i| low[i] as usize | ((high >> (4 * i)) & 15) << 8));
    }
    // Check the placement of each bit in the packed header, including the high two bits.
    for bit in 0..128 {
        let header = (1u128 << bit).to_le_bytes();
        let (scales, mins): ([u8; 32], [i16; 16]) = unsafe {
            let (s, m) = scales_mins(&header);
            (std::mem::transmute(s), std::mem::transmute(m))
        };
        for j in 0..8 {
            let (s, m) = crate::quant::scale_min_k4(j, &header[4..]);
            assert_eq!((scales[j], scales[16 + j]), (s, s));
            assert_eq!((mins[2 * j], mins[2 * j + 1]), (m as i16, m as i16));
        }
    }
}

/// The single-row and four-activation dots share the block unpack. Preserve the float
/// operations of each type: Q4_K reduces to one integer per block, Q5_K accumulates
/// eight lanes with FMA and subtracts the minima separately.
#[inline(always)]
fn dotn_q45k<const N: usize, const HIGH: bool>(row: &[u8], xq: [&[Q8K]; N]) -> [f32; N] {
    unsafe {
        let m4 = _mm256_set1_epi8(15);
        let mut sumf = [0f32; N];
        let qs = if HIGH { 48 } else { 16 };
        let nb = xq.iter().map(|x| x.len()).min().unwrap_or(0);
        for (i, b) in row.chunks_exact(qs + 128).take(nb).enumerate() {
            let (sc, mn) = scales_mins(b);
            let mut sumi = [_mm256_setzero_si256(); N];
            let high = if HIGH { ld(b, 16) } else { _mm256_setzero_si256() };
            for j in 0..4 {
                let bits = ld(b, qs + 32 * j);
                let mut w0 = _mm256_and_si256(bits, m4);
                let mut w1 = _mm256_and_si256(_mm256_srli_epi16::<4>(bits), m4);
                if HIGH {
                    let top = |k: usize| {
                        let mask = _mm256_set1_epi8((1u8 << k) as i8);
                        _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(high, mask), mask), _mm256_set1_epi8(16))
                    };
                    w0 = _mm256_or_si256(w0, top(2 * j));
                    w1 = _mm256_or_si256(w1, top(2 * j + 1));
                }
                // Select one scale byte for each pair sum, zeroing the high byte.
                let scale = |k: usize| _mm256_shuffle_epi8(sc, _mm256_set1_epi16(k as i16 | i16::MIN));
                let (s0, s1) = (scale(2 * j), scale(2 * j + 1));
                for k in 0..N {
                    let y = &xq[k][i];
                    let a = _mm256_madd_epi16(_mm256_maddubs_epi16(w0, q8(y, 64 * j)), s0);
                    let b = _mm256_madd_epi16(_mm256_maddubs_epi16(w1, q8(y, 64 * j + 32)), s1);
                    sumi[k] = _mm256_add_epi32(sumi[k], _mm256_add_epi32(a, b));
                }
            }
            let (d, dm) = (d16(b), d16(&b[2..]));
            for k in 0..N {
                let y = &xq[k][i];
                let m = hsum_i32(_mm256_madd_epi16(mn, _mm256_loadu_si256(y.bs.as_ptr().cast())));
                sumf[k] += d * y.d * hsum_i32(sumi[k]) as f32 - dm * y.d * m as f32;
            }
        }
        sumf
    }
}

#[inline(always)]
pub(crate) fn dot2_q4k(row: &[u8], xq: [&[Q8K]; 2]) -> [f32; 2] { dotn_q45k::<2, false>(row, xq) }

#[inline(always)]
pub(crate) fn dot3_q4k(row: &[u8], xq: [&[Q8K]; 3]) -> [f32; 3] { dotn_q45k::<3, false>(row, xq) }

pub fn dot_q4k(row: &[u8], xq: &[Q8K]) -> f32 { dotn_q45k::<1, false>(row, [xq])[0] }
pub fn dot_q5k(row: &[u8], xq: &[Q8K]) -> f32 { dotn_q45k::<1, true>(row, [xq])[0] }
#[inline(always)]
pub fn dot4_q4k(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_q45k::<4, false>(row, xq) }
#[inline(always)]
pub fn dot4_q5k(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_q45k::<4, true>(row, xq) }

/// Eight bytes at `p` as eight i32 lanes.
#[inline(always)]
unsafe fn lanes(p: *const u8) -> __m256i { unsafe { _mm256_cvtepu8_epi32(_mm_loadl_epi64(p as *const __m128i)) } }

/// Row `r` of a tile's header, from the first 16 bytes of its Q4_K or Q5_K block: d, dmin, the 8 scales and the 8 mins.
#[inline(always)]
fn header_x8(b: &[u8], r: usize, t: &mut [u8]) {
    let (k1, k2, k3) = (0x3f3f3f3fu32, 0x0f0f0f0fu32, 0x03030303u32);
    t[4 * r..4 * r + 4].copy_from_slice(&d16(b).to_le_bytes());
    t[32 + 4 * r..36 + 4 * r].copy_from_slice(&d16(&b[2..]).to_le_bytes());
    // The 8 scales and 8 mins of `scale_min_k4`, four at a time (llama.cpp's utmp masks).
    let u = |o: usize| u32::from_le_bytes(b[4 + o..8 + o].try_into().unwrap());
    let (u0, u1, u2) = (u(0), u(4), u(8));
    let sc = (u0 & k1) as u64 | (((u2 & k2) | ((u0 >> 6) & k3) << 4) as u64) << 32;
    let mn = (u1 & k1) as u64 | ((((u2 >> 4) & k2) | ((u1 >> 6) & k3) << 4) as u64) << 32;
    for s in 0..8 { t[64 + 8 * s + r] = (sc >> (8 * s)) as u8; t[128 + 8 * s + r] = (mn >> (8 * s)) as u8; }
}

/// Interleaves 8 Q4_K rows of `rb` bytes from `w` into `tile` (`super::X8_BLOCK` per block of 256 columns).
pub fn repack_q4k_x8(w: &[u8], rb: usize, tile: &mut [u8]) {
    for (i, t) in tile.chunks_exact_mut(super::X8_BLOCK).enumerate() {
        let b: [&[u8]; 8] = std::array::from_fn(|r| &w[r * rb + 144 * i..][..144]);
        for r in 0..8 { header_x8(b[r], r, t); }
        // The 4-byte runs: an 8x8 transpose of 32-bit lanes per 32 bytes of the 8 rows.
        unsafe {
            for c in 0..4 { runs8(std::array::from_fn(|r| ld(b[r], 16 + 32 * c)), t.as_mut_ptr().add(192 + 256 * c)); }
        }
    }
}

/// Interleaves 8 Q5_K rows of `rb` bytes from `w` into `tile` (`super::Q5_X8_BLOCK` per block of 256 columns):
/// the Q4_K header (192), `qh` as 8 runs of 4 bytes of the 8 rows (256), and `qs` as 32 runs (1024).
pub fn repack_q5k_x8(w: &[u8], rb: usize, tile: &mut [u8]) {
    for (i, t) in tile.chunks_exact_mut(super::Q5_X8_BLOCK).enumerate() {
        let b: [&[u8]; 8] = std::array::from_fn(|r| &w[r * rb + 176 * i..][..176]);
        for r in 0..8 { header_x8(b[r], r, t); }
        unsafe {
            runs8(std::array::from_fn(|r| ld(b[r], 16)), t.as_mut_ptr().add(192));
            for c in 0..4 { runs8(std::array::from_fn(|r| ld(b[r], 48 + 32 * c)), t.as_mut_ptr().add(448 + 256 * c)); }
        }
    }
}

/// 32 bytes of each of 8 rows as 8 runs of 4 bytes at `o`: run k (32 bytes at o + 32k) holds bytes 4k..4k+4 of
/// rows 0..8 in row order (an 8x8 transpose of 32-bit lanes).
#[inline(always)]
unsafe fn runs8(v: [__m256i; 8], o: *mut u8) { unsafe {
    let t0: [__m256i; 4] = std::array::from_fn(|h| _mm256_unpacklo_epi32(v[2 * h], v[2 * h + 1]));
    let t1: [__m256i; 4] = std::array::from_fn(|h| _mm256_unpackhi_epi32(v[2 * h], v[2 * h + 1]));
    let u = [_mm256_unpacklo_epi64(t0[0], t0[1]), _mm256_unpackhi_epi64(t0[0], t0[1]), _mm256_unpacklo_epi64(t1[0], t1[1]), _mm256_unpackhi_epi64(t1[0], t1[1]),
        _mm256_unpacklo_epi64(t0[2], t0[3]), _mm256_unpackhi_epi64(t0[2], t0[3]), _mm256_unpacklo_epi64(t1[2], t1[3]), _mm256_unpackhi_epi64(t1[2], t1[3])];
    for k in 0..4 {
        _mm256_storeu_si256(o.add(32 * k) as *mut __m256i, _mm256_permute2x128_si256::<0x20>(u[k], u[k + 4]));
        _mm256_storeu_si256(o.add(32 * k + 128) as *mut __m256i, _mm256_permute2x128_si256::<0x31>(u[k], u[k + 4]));
    }
} }

/// Interleaves 8 Q6_K rows of `rb` bytes from `w` into `tile` (`super::Q6_X8_BLOCK` per block of 256 columns):
/// d[8] as f32 (32), the 16 scales as [group][row] bytes (128), and the 256 unsigned 6-bit codes of each row in
/// value order as 64 runs of 4 bytes, run k of rows 0..8 together (2048). A weight is d * scale * (code - 32).
pub fn repack_q6k_x8(w: &[u8], rb: usize, tile: &mut [u8]) {
    for (i, t) in tile.chunks_exact_mut(super::Q6_X8_BLOCK).enumerate() {
        let b: [&[u8]; 8] = std::array::from_fn(|r| &w[r * rb + 210 * i..][..210]);
        for r in 0..8 {
            t[4 * r..4 * r + 4].copy_from_slice(&d16(&b[r][208..]).to_le_bytes());
            for g in 0..16 { t[32 + 8 * g + r] = b[r][192 + g]; }
        }
        // The codes as `dot_q6k` builds them: vector 4n + k holds values 128n + 32k .. +32.
        unsafe {
            let m4 = _mm256_set1_epi8(0xF);
            for n in 0..2 {
                for k in 0..4 {
                    let code = |r: usize| {
                        let lo = ld(b[r], 64 * n + 32 * (k % 2));
                        let lo = if k < 2 { _mm256_and_si256(lo, m4) } else { _mm256_and_si256(_mm256_srli_epi16(lo, 4), m4) };
                        _mm256_or_si256(lo, _mm256_slli_epi16(crumb(ld(b[r], 128 + 32 * n), k), 4))
                    };
                    runs8(std::array::from_fn(code), t.as_mut_ptr().add(160 + 256 * (4 * n + k)));
                }
            }
        }
    }
}

/// 8 Q3_K rows in the layout of `repack_q6k_x8`: d[8], the 16 scales less 32 as signed bytes, and the codes plus
/// 4 (0..8), so a weight is d * scale * (code - 4), as in `dot_q3k`.
pub fn repack_q3k_x8(w: &[u8], rb: usize, tile: &mut [u8]) {
    for (i, t) in tile.chunks_exact_mut(super::Q6_X8_BLOCK).enumerate() {
        let b: [&[u8]; 8] = std::array::from_fn(|r| &w[r * rb + 110 * i..][..110]);
        for r in 0..8 {
            t[4 * r..4 * r + 4].copy_from_slice(&d16(&b[r][108..]).to_le_bytes());
            let sc = crate::quant::q3k_scales(b[r]);
            for g in 0..16 { t[32 + 8 * g + r] = (sc[g] as i32 - 32) as i8 as u8; }
        }
        unsafe {
            for v in 0..8 {
                // Values 32v..32v+32: crumb v % 4 of the bytes at 32 + 32(v / 4), plus 4 where bit v of the mask is set.
                let code = |r: usize| {
                    let hi = _mm256_and_si256(_mm256_srl_epi16(ld(b[r], 0), _mm_cvtsi32_si128(v as i32)), _mm256_set1_epi8(1));
                    _mm256_or_si256(crumb(ld(b[r], 32 + 32 * (v / 4)), v % 4), _mm256_slli_epi16(hi, 2))
                };
                runs8(std::array::from_fn(code), t.as_mut_ptr().add(160 + 256 * v));
            }
        }
    }
}

/// 8 Q2_K rows in a `super::Q2_X8_BLOCK` tile: the layout of `repack_q6k_x8` with the 4-bit scales and the codes
/// (0..4), then dmin[8] as f32 (2208) and the 16 mins as [group][row] bytes (2240), as in `dot_q2k`.
pub fn repack_q2k_x8(w: &[u8], rb: usize, tile: &mut [u8]) {
    for (i, t) in tile.chunks_exact_mut(super::Q2_X8_BLOCK).enumerate() {
        let b: [&[u8]; 8] = std::array::from_fn(|r| &w[r * rb + 84 * i..][..84]);
        for r in 0..8 {
            t[4 * r..4 * r + 4].copy_from_slice(&d16(&b[r][80..]).to_le_bytes());
            t[2208 + 4 * r..2212 + 4 * r].copy_from_slice(&d16(&b[r][82..]).to_le_bytes());
            for g in 0..16 { t[32 + 8 * g + r] = b[r][g] & 0xF; t[2240 + 8 * g + r] = b[r][g] >> 4; }
        }
        unsafe {
            for v in 0..8 { runs8(std::array::from_fn(|r| crumb(ld(b[r], 16 + 32 * (v / 4)), v % 4)), t.as_mut_ptr().add(160 + 256 * v)); }
        }
    }
}

/// The low 16 bits of the i32 lanes of `lo` and `hi` as one i16 pair a lane, for `_mm256_madd_epi16`.
#[inline(always)]
unsafe fn pair16(lo: __m256i, hi: __m256i) -> __m256i { unsafe { _mm256_or_si256(_mm256_and_si256(lo, _mm256_set1_epi32(0xFFFF)), _mm256_slli_epi32(hi, 16)) } }

/// The 16-group k-quants (Q6_K, Q3_K, Q2_K) times `T` activations for the 8 rows of a tile of `BB` bytes a block
/// (`repack_q6k_x8`, `repack_q3k_x8`, `repack_q2k_x8`), as `q4k_x8`: lane r collects row r. A weight is
/// d * scale * (code - OFF), less dmin * min where the block holds mins (Q2_K). Per row the integer sums and float
/// steps are those of the scalar dot, so the bits are the same. `V`: VNNI `vpdpbusd` (only in a caller with
/// AVX-512VL/VNNI), else maddubs.
#[inline(always)]
pub fn k16_x8<const T: usize, const V: bool, const OFF: i32, const BB: usize>(tile: &[u8], xq: [&[Q8K]; T]) -> [[f32; 8]; T] {
    unsafe {
        let mut acc = [_mm256_setzero_ps(); T];
        for (i, t) in tile.chunks_exact(BB).enumerate() {
            let p = t.as_ptr();
            let mut isum = [_mm256_setzero_si256(); T];
            for g in 0..16 {
                // Group g: 16 values in 4 runs; codes <= 63 times q8 <= 128, two pairs a lane, stay within i16.
                let sc_g = _mm256_cvtepi8_epi32(_mm_loadl_epi64(p.add(32 + 8 * g) as *const __m128i));
                let w: [__m256i; 4] = std::array::from_fn(|k| _mm256_loadu_si256(p.add(160 + 32 * (4 * g + k)) as *const __m256i));
                let s2 = pair16(sc_g, sc_g);
                for u in 0..T {
                    let q = xq[u][i].qs.as_ptr().add(16 * g);
                    let qb = |k: usize| _mm256_set1_epi32((q.add(4 * k) as *const i32).read_unaligned());
                    if V {
                        let mut a = _mm256_dpbusd_epi32(_mm256_setzero_si256(), w[0], qb(0));
                        for k in 1..4 { a = _mm256_dpbusd_epi32(a, w[k], qb(k)); }
                        isum[u] = _mm256_add_epi32(isum[u], _mm256_mullo_epi32(a, sc_g));
                    } else {
                        let a = _mm256_add_epi16(_mm256_maddubs_epi16(w[0], qb(0)), _mm256_maddubs_epi16(w[1], qb(1)));
                        let b = _mm256_add_epi16(_mm256_maddubs_epi16(w[2], qb(2)), _mm256_maddubs_epi16(w[3], qb(3)));
                        isum[u] = _mm256_add_epi32(isum[u], _mm256_add_epi32(_mm256_madd_epi16(a, s2), _mm256_madd_epi16(b, s2)));
                    }
                }
            }
            let d = _mm256_loadu_ps(p as *const f32);
            // Scales (and Q2_K mins) of groups 2q and 2q+1 as i16 pairs, against the pairs of activation group sums.
            let sc_at = |g: usize| _mm256_cvtepi8_epi32(_mm_loadl_epi64(p.add(32 + 8 * g) as *const __m128i));
            let sp: [__m256i; 8] = std::array::from_fn(|q| if OFF != 0 { pair16(sc_at(2 * q), sc_at(2 * q + 1)) } else { _mm256_setzero_si256() });
            let mins = BB > super::Q6_X8_BLOCK;
            let mp: [__m256i; 8] = std::array::from_fn(|q| if mins { pair16(lanes(p.add(2240 + 16 * q)), lanes(p.add(2248 + 16 * q))) } else { _mm256_setzero_si256() });
            for u in 0..T {
                let y = &xq[u][i];
                let bp = |q: usize| _mm256_set1_epi32(y.bs[2 * q] as u16 as i32 | (y.bs[2 * q + 1] as i32) << 16);
                let mut s = isum[u];
                if OFF != 0 {
                    // The -OFF offset: OFF times the sum over groups of scale times activation group sum.
                    let mut m = _mm256_setzero_si256();
                    for q in 0..8 { m = _mm256_add_epi32(m, _mm256_madd_epi16(sp[q], bp(q))); }
                    let off_m = if OFF == 32 { _mm256_slli_epi32::<5>(m) } else { _mm256_mullo_epi32(m, _mm256_set1_epi32(OFF)) };
                    s = _mm256_sub_epi32(s, off_m);
                }
                let yd = _mm256_set1_ps(y.d);
                let mut v = _mm256_mul_ps(_mm256_mul_ps(d, yd), _mm256_cvtepi32_ps(s));
                if mins {
                    let mut m = _mm256_setzero_si256();
                    for q in 0..8 { m = _mm256_add_epi32(m, _mm256_madd_epi16(mp[q], bp(q))); }
                    v = _mm256_sub_ps(v, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(p.add(2208) as *const f32), yd), _mm256_cvtepi32_ps(m)));
                }
                acc[u] = _mm256_add_ps(acc[u], v);
            }
        }
        std::array::from_fn(|u| std::mem::transmute::<__m256, [f32; 8]>(acc[u]))
    }
}

/// Q4_K times `T` activations for the 8 rows of a `repack_q4k_x8` tile: one 32-byte load serves 8 rows,
/// each activation run of 4 bytes is broadcast, and the i32 lane r collects row r (llama.cpp's
/// `ggml_gemm_q4_K_8x8_q8_K` idea). Per row the integer sums and float steps are those of the scalar `dot_q4k`,
/// so the bits are the same. `V` as in `k16_x8`.
#[inline(always)]
pub fn q4k_x8<const T: usize, const V: bool>(tile: &[u8], xq: [&[Q8K]; T]) -> [[f32; 8]; T] {
    unsafe {
        let m4 = _mm256_set1_epi8(0xF);
        let mut acc = [_mm256_setzero_ps(); T];
        for (i, t) in tile.chunks_exact(super::X8_BLOCK).enumerate() {
            let p = t.as_ptr();
            let mut isum = [_mm256_setzero_si256(); T];
            for j in 0..4 {
                // Sub-blocks 2j (low nibbles) and 2j+1 (high nibbles): 8 products of 4 a lane stay within i16.
                let (mut a0, mut a1) = ([_mm256_setzero_si256(); T], [_mm256_setzero_si256(); T]);
                for k in 0..8 {
                    let w = _mm256_loadu_si256(p.add(192 + 32 * (8 * j + k)) as *const __m256i);
                    let (w0, w1) = (_mm256_and_si256(w, m4), _mm256_and_si256(_mm256_srli_epi16(w, 4), m4));
                    for u in 0..T {
                        let q = xq[u][i].qs.as_ptr();
                        let q0 = _mm256_set1_epi32((q.add(64 * j + 4 * k) as *const i32).read_unaligned());
                        let q1 = _mm256_set1_epi32((q.add(64 * j + 32 + 4 * k) as *const i32).read_unaligned());
                        if V { a0[u] = _mm256_dpbusd_epi32(a0[u], w0, q0); a1[u] = _mm256_dpbusd_epi32(a1[u], w1, q1); }
                        else { a0[u] = _mm256_add_epi16(a0[u], _mm256_maddubs_epi16(w0, q0)); a1[u] = _mm256_add_epi16(a1[u], _mm256_maddubs_epi16(w1, q1)); }
                    }
                }
                let (s0, s1) = (lanes(p.add(64 + 16 * j)), lanes(p.add(72 + 16 * j)));
                if V {
                    for u in 0..T { isum[u] = _mm256_add_epi32(isum[u], _mm256_add_epi32(_mm256_mullo_epi32(a0[u], s0), _mm256_mullo_epi32(a1[u], s1))); }
                } else {
                    // maddubs leaves i16 pairs: each i32 lane takes the scale in both halves.
                    let (s0, s1) = (pair16(s0, s0), pair16(s1, s1));
                    for u in 0..T { isum[u] = _mm256_add_epi32(isum[u], _mm256_add_epi32(_mm256_madd_epi16(a0[u], s0), _mm256_madd_epi16(a1[u], s1))); }
                }
            }
            add_scaled_x8(p, i, &xq, &isum, &mut acc);
        }
        std::array::from_fn(|u| std::mem::transmute::<__m256, [f32; 8]>(acc[u]))
    }
}

/// The end of a Q4_K or Q5_K block: `acc` += d * scaled code sums - dmin * scaled activation sums, for 8 rows.
#[inline(always)]
unsafe fn add_scaled_x8<const T: usize>(p: *const u8, i: usize, xq: &[&[Q8K]; T], isum: &[__m256i; T], acc: &mut [__m256; T]) {
    unsafe {
        let (d, dm) = (_mm256_loadu_ps(p as *const f32), _mm256_loadu_ps(p.add(32) as *const f32));
        // Lane r: the mins of sub-blocks 2q and 2q+1 as an i16 pair.
        let mp: [__m256i; 4] = std::array::from_fn(|q| _mm256_or_si256(lanes(p.add(128 + 16 * q)), _mm256_slli_epi32(lanes(p.add(136 + 16 * q)), 16)));
        for u in 0..T {
            let y = &xq[u][i];
            let mut ms = _mm256_setzero_si256();
            for q in 0..4 {
                ms = _mm256_add_epi32(ms, _mm256_madd_epi16(mp[q], _mm256_set1_epi32(y.pairs[q])));
            }
            let yd = _mm256_set1_ps(y.d);
            let v = _mm256_sub_ps(_mm256_mul_ps(_mm256_mul_ps(d, yd), _mm256_cvtepi32_ps(isum[u])), _mm256_mul_ps(_mm256_mul_ps(dm, yd), _mm256_cvtepi32_ps(ms)));
            acc[u] = _mm256_add_ps(acc[u], v);
        }
    }
}

/// Q5_K times `T` activations for the 8 rows of a `repack_q5k_x8` tile, as `q4k_x8`. Each 4-run half sums at most
/// 4 * 31 * 127 * 2 = 31496 in i16 (no overflow since Q8_K never holds -128), matching scalar `dot_q5k` bit for bit.
#[inline(always)]
pub fn q5k_x8<const T: usize, const V: bool>(tile: &[u8], xq: [&[Q8K]; T]) -> [[f32; 8]; T] {
    unsafe {
        let m4 = _mm256_set1_epi8(0xF);
        let b4 = _mm256_set1_epi8(16);
        let mut acc = [_mm256_setzero_ps(); T];
        for (i, t) in tile.chunks_exact(super::Q5_X8_BLOCK).enumerate() {
            let p = t.as_ptr();
            let mut isum = [_mm256_setzero_si256(); T];
            for j in 0..4 {
                let mask0 = _mm256_set1_epi8((1u8 << (2 * j)) as i8);
                let mask1 = _mm256_set1_epi8((1u8 << (2 * j + 1)) as i8);
                let (s0, s1) = (lanes(p.add(64 + 16 * j)), lanes(p.add(72 + 16 * j)));
                let (s0_16, s1_16) = (pair16(s0, s0), pair16(s1, s1));
                for half in 0..2 {
                    let (mut a0, mut a1) = ([_mm256_setzero_si256(); T], [_mm256_setzero_si256(); T]);
                    for k in 4 * half..4 * half + 4 {
                        let qh = _mm256_loadu_si256(p.add(192 + 32 * k) as *const __m256i);
                        let w = _mm256_loadu_si256(p.add(448 + 32 * (8 * j + k)) as *const __m256i);
                        let h0 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, mask0), mask0), b4);
                        let h1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, mask1), mask1), b4);
                        let w0 = _mm256_or_si256(_mm256_and_si256(w, m4), h0);
                        let w1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(w, 4), m4), h1);
                        for u in 0..T {
                            let q = xq[u][i].qs.as_ptr();
                            let q0 = _mm256_set1_epi32((q.add(64 * j + 4 * k) as *const i32).read_unaligned());
                            let q1 = _mm256_set1_epi32((q.add(64 * j + 32 + 4 * k) as *const i32).read_unaligned());
                            if V { a0[u] = _mm256_dpbusd_epi32(a0[u], w0, q0); a1[u] = _mm256_dpbusd_epi32(a1[u], w1, q1); }
                            else { a0[u] = _mm256_add_epi16(a0[u], _mm256_maddubs_epi16(w0, q0)); a1[u] = _mm256_add_epi16(a1[u], _mm256_maddubs_epi16(w1, q1)); }
                        }
                    }
                    if V {
                        for u in 0..T { isum[u] = _mm256_add_epi32(isum[u], _mm256_add_epi32(_mm256_mullo_epi32(a0[u], s0), _mm256_mullo_epi32(a1[u], s1))); }
                    } else {
                        for u in 0..T { isum[u] = _mm256_add_epi32(isum[u], _mm256_add_epi32(_mm256_madd_epi16(a0[u], s0_16), _mm256_madd_epi16(a1[u], s1_16))); }
                    }
                }
            }
            add_scaled_x8(p, i, &xq, &isum, &mut acc);
        }
        std::array::from_fn(|u| std::mem::transmute::<__m256, [f32; 8]>(acc[u]))
    }
}

/// Interleaves 8 Q8_0 rows into `tile` (`super::Q8_X8_BLOCK` per block of 32 columns): d[8] as f32 (32) and the
/// 32 values of each row as 8 runs of 4 bytes, run k of rows 0..8 together (256).
pub fn repack_q8_0_x8(w: &[u8], rb: usize, tile: &mut [u8]) {
    for (i, t) in tile.chunks_exact_mut(super::Q8_X8_BLOCK).enumerate() {
        let b: [&[u8]; 8] = std::array::from_fn(|r| &w[r * rb + 34 * i..][..34]);
        for r in 0..8 { t[4 * r..4 * r + 4].copy_from_slice(&d16(b[r]).to_le_bytes()); }
        unsafe { runs8(std::array::from_fn(|r| ld(b[r], 2)), t.as_mut_ptr().add(32)); }
    }
}

/// Q8_0 times `T` activations for the 8 rows of a `repack_q8_0_x8` tile, as `q4k_x8`; the bits of the scalar
/// `dot_q8_0` per row. With VNNI the weights go in as w + 128 (unsigned) and 128 times the activation sum comes
/// off; maddubs takes |w| and moves w's sign onto the activation instead.
#[inline(always)]
pub fn q8_0_x8<const T: usize, const V: bool>(tile: &[u8], xq: [&[Q8K]; T]) -> [[f32; 8]; T] {
    unsafe {
        let mut acc = [_mm256_setzero_ps(); T];
        for (i, t) in tile.chunks_exact(super::Q8_X8_BLOCK).enumerate() {
            let (p, j, o) = (t.as_ptr(), i / 8, i % 8 * 32);
            let mut s = [_mm256_setzero_si256(); T];
            for k in 0..8 {
                let w = _mm256_loadu_si256(p.add(32 + 32 * k) as *const __m256i);
                let qb = |u: usize| _mm256_set1_epi32((xq[u][j].qs.as_ptr().add(o + 4 * k) as *const i32).read_unaligned());
                if V {
                    let uw = _mm256_xor_si256(w, _mm256_set1_epi8(-128));
                    for u in 0..T { s[u] = _mm256_dpbusd_epi32(s[u], uw, qb(u)); }
                } else {
                    let aw = _mm256_sign_epi8(w, w);
                    for u in 0..T { s[u] = _mm256_add_epi32(s[u], _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(qb(u), w)), _mm256_set1_epi16(1))); }
                }
            }
            let d = _mm256_loadu_ps(p as *const f32);
            for u in 0..T {
                let y = &xq[u][j];
                let s = if V { _mm256_sub_epi32(s[u], _mm256_set1_epi32(128 * (y.bs[o / 16] as i32 + y.bs[o / 16 + 1] as i32))) } else { s[u] };
                acc[u] = _mm256_add_ps(acc[u], _mm256_mul_ps(_mm256_mul_ps(d, _mm256_set1_ps(y.d)), _mm256_cvtepi32_ps(s)));
            }
        }
        std::array::from_fn(|u| std::mem::transmute::<__m256, [f32; 8]>(acc[u]))
    }
}

/// One packed tile times all the activations. On AVX2 three Q4_K inputs leave
/// room for both nibble accumulators without spilling as many registers.
#[inline(always)]
pub(super) fn tile_mm<'a, const N: usize>(
    tile: &[u8], xq: &'a [Vec<Q8K>], scale: f32, out: &mut [f32],
    batch: impl Fn(&[u8], [&'a [Q8K]; N]) -> [[f32; 8]; N],
    single: impl Fn(&[u8], [&'a [Q8K]; 1]) -> [[f32; 8]; 1],
) {
    let n = xq.len();
    let mut put = |t: usize, v: [f32; 8]| for (r, v) in v.into_iter().enumerate() { out[r * n + t] = v * scale; };
    let mut t = 0;
    while t + N <= n {
        let v = batch(tile, std::array::from_fn(|i| xq[t + i].as_slice()));
        for (u, v) in v.into_iter().enumerate() { put(t + u, v); }
        t += N;
    }
    for t in t..n { put(t, single(tile, [&xq[t]])[0]); }
}

/// `super::rows_x8` for Q4_K, Q6_K, Q3_K, Q2_K and Q8_0 (false for another type); `V` as in `k16_x8`.
#[inline(always)]
pub fn rows_x8<const V: bool>(ty: GgmlType, w: &[u8], rb: usize, xq: &[Vec<Q8K>], sc: f32, o: &mut [f32]) -> bool {
    macro_rules! go { ($repack:path, $bb:expr, $tb:expr, $kern:ident, $n:literal $(, $g:expr)*) => {{
        let n = xq.len();
        let len = rb / $bb * $tb;
        let mut buf = vec![0u8; len + 31];
        let offset = buf.as_ptr().align_offset(32);
        let tile = &mut buf[offset..offset + len];
        for (g, o) in o.chunks_exact_mut(8 * n).enumerate() {
            $repack(&w[8 * g * rb..8 * (g + 1) * rb], rb, tile);
            tile_mm(tile, xq, sc, o, $kern::<$n, V $(, {$g})*>, $kern::<1, V $(, {$g})*>);
        }
        true
    }}; }
    use super::{Q2_X8_BLOCK, Q5_X8_BLOCK, Q6_X8_BLOCK, Q8_X8_BLOCK, X8_BLOCK};
    match ty {
        GgmlType::Q4K if !V => go!(repack_q4k_x8, 144, X8_BLOCK, q4k_x8, 3),
        GgmlType::Q4K => go!(repack_q4k_x8, 144, X8_BLOCK, q4k_x8, 4),
        GgmlType::Q5K if !V => go!(repack_q5k_x8, 176, Q5_X8_BLOCK, q5k_x8, 3),
        GgmlType::Q5K => go!(repack_q5k_x8, 176, Q5_X8_BLOCK, q5k_x8, 4),
        GgmlType::Q6K => go!(repack_q6k_x8, 210, Q6_X8_BLOCK, k16_x8, 4, 32, Q6_X8_BLOCK),
        GgmlType::Q3K => go!(repack_q3k_x8, 110, Q6_X8_BLOCK, k16_x8, 4, 4, Q6_X8_BLOCK),
        GgmlType::Q2K => go!(repack_q2k_x8, 84, Q2_X8_BLOCK, k16_x8, 4, 0, Q2_X8_BLOCK),
        GgmlType::Q8_0 => go!(repack_q8_0_x8, 34, Q8_X8_BLOCK, q8_0_x8, 4),
        _ => false,
    }
}

/// Q8_0 (scalar `dot_q8_0`): |w| times q8 with w's sign, as maddubs needs an unsigned first operand.
pub fn dot_q8_0(row: &[u8], xq: &[Q8K]) -> f32 {
    let mut sumf = 0f32;
    for (b, y) in row.chunks(272).zip(xq) { unsafe { q8_0_8(b, y, &mut sumf) } }
    sumf
}

/// Each lane of the result is the exact integer dot for one 32-element
/// Q8_0 block. Horizontal operations in AVX2 stay within 128-bit halves.
#[inline(always)]
unsafe fn sum_q8x4(v: [__m256i; 4]) -> __m128 {
    unsafe {
        let s = _mm256_hadd_epi32(_mm256_hadd_epi32(v[0], v[1]), _mm256_hadd_epi32(v[2], v[3]));
        _mm_cvtepi32_ps(_mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s)))
    }
}

#[inline(always)]
unsafe fn q8_products(w: __m256i, q: __m256i) -> __m256i {
    unsafe {
        let p = _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(q, w));
        _mm256_madd_epi16(p, _mm256_set1_epi16(1))
    }
}

/// Parallelize four independent row sums. Within each row keep the
/// block scales, products and sequential floating-point adds unchanged.
#[inline(always)]
pub(crate) fn q8_rows4(w: &[u8], rb: usize, xq: &[Q8K]) -> [f32; 4] {
    assert_eq!(w.len(), 4 * rb);
    assert_eq!(rb, 272 * xq.len());
    unsafe {
        let mut acc = _mm_setzero_ps();
        for (i, y) in xq.iter().enumerate() {
            for j in 0..8 {
                let block = w.as_ptr().add(i * 272 + j * 34);
                let scales = |r: usize| (block.add(r * rb) as *const i16).read_unaligned();
                #[cfg(target_feature = "f16c")]
                let d = _mm_cvtph_ps(_mm_setr_epi16(scales(0), scales(1), scales(2), scales(3), 0, 0, 0, 0));
                #[cfg(not(target_feature = "f16c"))]
                let d = _mm_setr_ps(
                    half::f16::from_bits(scales(0) as u16).to_f32(), half::f16::from_bits(scales(1) as u16).to_f32(),
                    half::f16::from_bits(scales(2) as u16).to_f32(), half::f16::from_bits(scales(3) as u16).to_f32());
                let q = q8(y, j * 32);
                let s = sum_q8x4(std::array::from_fn(|r| {
                    q8_products(_mm256_loadu_si256(block.add(r * rb + 2).cast()), q)
                }));
                acc = _mm_add_ps(acc, _mm_mul_ps(_mm_mul_ps(d, _mm_set1_ps(y.d)), s));
            }
        }
        let mut out = [0.0; 4];
        _mm_storeu_ps(out.as_mut_ptr(), acc);
        out
    }
}

/// `dot_q8_0` of one row with four activations (see `super::int_dot4`).
#[inline(always)]
pub fn dot4_q8_0(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] {
    unsafe {
        let mut acc = _mm_setzero_ps();
        for (i, b) in row.chunks(272).enumerate() {
            let ys = xq.map(|x| &x[i]);
            let scales = _mm_setr_ps(ys[0].d, ys[1].d, ys[2].d, ys[3].d);
            for (j, block) in b.chunks_exact(34).enumerate() {
                let w = _mm256_loadu_si256(block.as_ptr().add(2).cast());
                let s = sum_q8x4(std::array::from_fn(|r| q8_products(w, q8(ys[r], j * 32))));
                let d = _mm_mul_ps(_mm_set1_ps(d16(block)), scales);
                acc = _mm_add_ps(acc, _mm_mul_ps(d, s));
            }
        }
        let mut out = [0.0; 4];
        _mm_storeu_ps(out.as_mut_ptr(), acc);
        out
    }
}

/// `dot_q6k` of one row with `N` activations: vectorized scale broadcast and group-sum offset.
#[inline(always)]
fn dotn_q6k<const N: usize>(row: &[u8], xq: [&[Q8K]; N]) -> [f32; N] {
    unsafe {
        let m4 = _mm256_set1_epi8(0xF);
        let mut sumf = [0f32; N];
        for (i, b) in row.chunks_exact(210).enumerate() {
            let sc_bytes = _mm_loadu_si128(b[192..208].as_ptr() as *const __m128i);
            let sc16 = _mm256_cvtepi8_epi16(sc_bytes);
            let mut sumi = [_mm256_setzero_si256(); N];
            for n in 0..2 {
                let (la, lb, qh) = (ld(b, 64 * n), ld(b, 64 * n + 32), ld(b, 128 + 32 * n));
                let w = [
                    _mm256_or_si256(_mm256_and_si256(la, m4), _mm256_slli_epi16(crumb_c::<0>(qh), 4)),
                    _mm256_or_si256(_mm256_and_si256(lb, m4), _mm256_slli_epi16(crumb_c::<1>(qh), 4)),
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(la, 4), m4), _mm256_slli_epi16(crumb_c::<2>(qh), 4)),
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lb, 4), m4), _mm256_slli_epi16(crumb_c::<3>(qh), 4)),
                ];
                for (kk, w) in w.into_iter().enumerate() {
                    let g = 8 * n + 2 * kk;
                    let s = _mm256_set_m128i(
                        _mm_set1_epi16(b[192 + g + 1] as i8 as i16),
                        _mm_set1_epi16(b[192 + g] as i8 as i16),
                    );
                    for k in 0..N {
                        let p = _mm256_maddubs_epi16(w, q8(&xq[k][i], 128 * n + 32 * kk));
                        sumi[k] = _mm256_add_epi32(sumi[k], _mm256_madd_epi16(p, s));
                    }
                }
            }
            let d6 = d16(&b[208..]);
            for k in 0..N {
                let y = &xq[k][i];
                let bs16 = _mm256_loadu_si256(y.bs.as_ptr() as *const __m256i);
                let m = hsum_i32(_mm256_madd_epi16(sc16, bs16));
                sumf[k] += d6 * y.d * (hsum_i32(sumi[k]) - 32 * m) as f32;
            }
        }
        sumf
    }
}

/// `dot_q6k` of one row with four activations (see `super::int_dot4`).
#[inline(always)]
pub fn dot4_q6k(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_q6k(row, xq) }

/// Q6_K with unsigned 6-bit codes (maddubs needs an unsigned first operand); the -32 offset comes off through
/// the Q8_K group sums. Each block is added in the scalar `dot_q6k`'s order, so this, `dot4_q6k` and the 8-row
/// prefill kernel `q6k_x8` give the same bits.
pub fn dot_q6k(row: &[u8], xq: &[Q8K]) -> f32 { dotn_q6k(row, [xq])[0] }

/// A trellis row (blocks of B bytes for 128 values) times Q8_K activations: the int16 codebook of
/// `quant::TQ_STATES_I16`, one 8-byte table row per state, `_mm256_madd_epi16` against the sign-extended
/// activations. Two trellis blocks share one Q8_K block. Not the bits of the f32 kernel.
pub fn dot_tq_i<const B: usize>(row: &[u8], xq: &[Q8K]) -> f32 {
    unsafe {
        let tab = crate::quant::TQ_STATES_I16.as_ptr() as *const i64;
        let rows4 = |s: [usize; 4]| _mm256_setr_epi64x(*tab.add(s[0]), *tab.add(s[1]), *tab.add(s[2]), *tab.add(s[3]));
        let mut acc = _mm256_setzero_ps();
        for (i, b) in row.chunks_exact(B).enumerate() {
            let (qs, y) = (&b[2..B], &xq[i / 2]);
            let a = y.qs.as_ptr().add(128 * (i % 2));
            let buf = crate::quant::tq_stream(qs);
            let st = |t: usize| crate::quant::tq_state_in(&buf, qs, t);
            let mut sum = _mm256_setzero_si256();
            for m in 0..8 {
                let w = rows4([0, 1, 2, 3].map(|k| st(4 * m + k)));
                let x = _mm256_cvtepi8_epi16(_mm_loadu_si128(a.add(16 * m) as *const __m128i));
                sum = _mm256_add_epi32(sum, _mm256_madd_epi16(w, x));
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d16(b) * y.d), _mm256_cvtepi32_ps(sum), acc);
        }
        hsum(acc) * (1.0 / 8192.0)
    }
}

/// Byte indices and shifts of the 32 states of a TQK block of n = B - 2 stream bytes: state t is the u32 at byte
/// off >> 3 (wrapping at n, as `tq_stream`), shifted by off & 7, with off = (31 - t) * n / 4.
const fn tq_lanes(n: usize) -> ([[u8; 64]; 2], [[u32; 16]; 2]) {
    let (mut idx, mut sh) = ([[0u8; 64]; 2], [[0u32; 16]; 2]);
    let mut t = 0;
    while t < 32 {
        let off = (31 - t) * (n / 4);
        let mut j = 0;
        while j < 4 { idx[t / 16][4 * (t % 16) + j] = ((off / 8 + j) % n) as u8; j += 1; }
        sh[t / 16][t % 16] = (off % 8) as u32;
        t += 1;
    }
    (idx, sh)
}

/// `dot_tq_i` for TQK6/TQK7 (B = 26, 30) with AVX-512: a VBMI byte permute and a shift give 16 states at once,
/// and `vpdpwssd` sums 32 products of 8 table rows. Lanes l and l + 8 of its 512-bit sum add up to lane l of
/// `dot_tq_i`'s and the float steps are the same, so the result is the same bits. 7600X, one thread, best of 15:
/// 16.4 -> 12.6 ns a block (TQK6), 16.3 -> 12.7 (TQK7); a gather for the 8 table rows took 12.9.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi")]
unsafe fn dot_tq_v512<const B: usize>(row: &[u8], xq: &[Q8K]) -> f32 { unsafe {
    let (idx, sh) = const { tq_lanes(B - 2) };
    let tab = crate::quant::TQ_STATES_I16.as_ptr() as *const i64;
    let (i0, i1) = (_mm512_loadu_si512(idx[0].as_ptr() as *const _), _mm512_loadu_si512(idx[1].as_ptr() as *const _));
    let (h0, h1) = (_mm512_loadu_si512(sh[0].as_ptr() as *const _), _mm512_loadu_si512(sh[1].as_ptr() as *const _));
    let (m15, keep) = (_mm512_set1_epi32(0x7fff), (1u64 << (B - 2)) - 1);
    let mut acc = _mm256_setzero_ps();
    let mut st = [0u32; 32];
    for (i, b) in row.chunks_exact(B).enumerate() {
        let y = &xq[i / 2];
        let a = y.qs.as_ptr().add(128 * (i % 2));
        let v = _mm512_maskz_loadu_epi8(keep, b.as_ptr().add(2) as *const i8);
        _mm512_storeu_si512(st.as_mut_ptr() as *mut _, _mm512_and_si512(_mm512_srlv_epi32(_mm512_permutexvar_epi8(i0, v), h0), m15));
        _mm512_storeu_si512(st.as_mut_ptr().add(16) as *mut _, _mm512_and_si512(_mm512_srlv_epi32(_mm512_permutexvar_epi8(i1, v), h1), m15));
        let mut sum = _mm512_setzero_si512();
        for g in 0..4 {
            let r = |k: usize| *tab.add(st[8 * g + k] as usize);
            let w = _mm512_setr_epi64(r(0), r(1), r(2), r(3), r(4), r(5), r(6), r(7));
            let x = _mm512_cvtepi8_epi16(_mm256_loadu_si256(a.add(32 * g) as *const __m256i));
            sum = _mm512_dpwssd_epi32(sum, w, x);
        }
        let sum = _mm256_add_epi32(_mm512_castsi512_si256(sum), _mm512_extracti64x4_epi64::<1>(sum));
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d16(b) * y.d), _mm256_cvtepi32_ps(sum), acc);
    }
    hsum(acc) * (1.0 / 8192.0)
} }

/// `dot_tq_v512`; only for a CPU with its features (`int_dot` checks).
pub fn dot_tq_v<const B: usize>(row: &[u8], xq: &[Q8K]) -> f32 { unsafe { dot_tq_v512::<B>(row, xq) } }

pub fn has_avx512_tq() -> bool {
    is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl")
        && is_x86_feature_detected!("avx512vnni") && is_x86_feature_detected!("avx512vbmi")
}

/// The four-activation kernels above compiled again with AVX-512VL/VNNI, picked at run time (`super::int_dot4`).
/// The source and the order of the sums are the same, so are the bits; the compiler gets 32 vector registers,
/// vpdpwssd and vpternlog, which makes prefill up to 1.4x faster on Zen 4 in a binary built for x86-64-v3.
pub mod vl {
    use super::*;
    macro_rules! vl4 { ($($f:ident)*) => { $(
        pub fn $f(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] {
            #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
            unsafe fn k(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { super::$f(row, xq) }
            unsafe { k(row, xq) }
        }
    )* } }
    macro_rules! vl8 { ($($f:ident)*) => { $(
        pub fn $f(row: &[u8], xq: [&[Q8K]; 8]) -> [f32; 8] {
            #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
            unsafe fn k(row: &[u8], xq: [&[Q8K]; 8]) -> [f32; 8] { super::$f(row, xq) }
            unsafe { k(row, xq) }
        }
    )* } }
    vl8!(dot8_iq2xxs dot8_iq2xs dot8_iq2s dot8_iq3xxs dot8_iq3s dot8_q2_0 dot8_iq4nl);
    macro_rules! vl16 { ($($f:ident)*) => { $(
        pub fn $f(row: &[u8], xq: [&[Q8K]; 16]) -> [f32; 16] {
            #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
            unsafe fn k(row: &[u8], xq: [&[Q8K]; 16]) -> [f32; 16] { super::$f(row, xq) }
            unsafe { k(row, xq) }
        }
    )* } }
    vl16!(dot16_q2_0 dot16_iq4nl);
    vl4!(dot4_q8_0 dot4_iq4nl dot4_q5k dot4_q6k dot4_q4k dot4_q2k dot4_q3k dot4_iq2xxs dot4_iq2xs dot4_iq2s dot4_iq3xxs dot4_iq3s dot4_iq1s dot4_iq1m dot4_q2_0 dot4_iq4xs);

    /// The 8-row prefill tiles with VNNI `vpdpbusd`.
    pub fn rows_x8(ty: GgmlType, w: &[u8], rb: usize, xq: &[Vec<Q8K>], sc: f32, o: &mut [f32]) -> bool {
        #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
        unsafe fn k(ty: GgmlType, w: &[u8], rb: usize, xq: &[Vec<Q8K>], sc: f32, o: &mut [f32]) -> bool { super::rows_x8::<true>(ty, w, rb, xq, sc, o) }
        unsafe { k(ty, w, rb, xq, sc, o) }
    }
}

pub fn has_avx512_vl() -> bool {
    is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl")
        && is_x86_feature_detected!("avx512vnni")
}

/// AVX-512 single-activation dots of the grid types whose signs are a 7-bit field plus its parity (IQ2_XXS,
/// IQ2_XS, IQ3_XXS): two sub-blocks (64 weights) per step, the grid by a gather, the signs as a byte mask made
/// with `pdep` (KSIGNS_IQ2XS[i] is i with its parity in bit 7) instead of a table load per 8 weights, and
/// `vpdpbusd`. Each superblock ends with the eight integer lane sums of the AVX2 kernel (lane j: bytes 4j..4j+3
/// of every sub-block, times its scale), which then take the same float steps, so the bits are the AVX2 kernel's.
/// Picked at run time (`super::int_dot`) where the CPU has AVX-512 VNNI and BMI2.
pub mod z {
    use super::*;

    pub fn has() -> bool { super::has_avx512_vl() && is_x86_feature_detected!("bmi2") }

    /// Sign masks of 8-weight groups: byte l of `bits7` is the 7-bit field of group l; bit 7 becomes its parity.
    #[inline(always)]
    fn with_parity(bits7: u64) -> u64 {
        let mut p = bits7 ^ (bits7 >> 4);
        p ^= p >> 2;
        p ^= p >> 1;
        bits7 | ((p & 0x0101010101010101) << 7)
    }

    /// The eight 32-bit lanes of the AVX2 kernel's `sumi`: lanes j and j + 8 of `v` added.
    #[inline(always)]
    unsafe fn fold(v: __m512i) -> __m256i { unsafe { _mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64::<1>(v)) } }

    #[inline(always)]
    unsafe fn q8z(y: &Q8K, i: usize) -> __m512i { unsafe { _mm512_loadu_si512(y.qs.as_ptr().add(i) as *const _) } }

    #[inline(always)]
    fn rd32(b: &[u8], o: usize) -> u32 { u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) }

    /// Scales of two sub-blocks, one for each 32 weights (lanes 0..7, 8..15).
    #[inline(always)]
    unsafe fn ls2(a: i32, b: i32) -> __m512i { unsafe { _mm512_inserti64x4::<1>(_mm512_set1_epi32(a), _mm256_set1_epi32(b)) } }
    /// Scales of two sub-blocks, one for each 16 weights (bytes `s0`, `s1`: low then high nibble).
    #[inline(always)]
    unsafe fn ls4(s0: i32, s1: i32) -> __m512i { unsafe {
        let (a, c, e, f) = (2 * (s0 & 15) + 1, 2 * (s0 >> 4) + 1, 2 * (s1 & 15) + 1, 2 * (s1 >> 4) + 1);
        _mm512_setr_epi32(a, a, a, a, c, c, c, c, e, e, e, e, f, f, f, f)
    } }

    // Decoders: the grid bytes, the sign mask and the scales of sub-blocks ib and ib + 1 of super-block b.
    #[inline(always)]
    unsafe fn dec_iq2xxs(b: &[u8], ib: usize) -> (__m512i, u64, __m512i) { unsafe {
        let (a0, a1) = (rd32(b, 6 + 8 * ib), rd32(b, 14 + 8 * ib));
        // Eight table loads: measured a little faster than a gather for this type.
        let gt = |i: usize| IQ2XXS_GRID[b[2 + 8 * ib + i] as usize] as i64;
        let grid = _mm512_set_epi64(gt(11), gt(10), gt(9), gt(8), gt(3), gt(2), gt(1), gt(0));
        let m = with_parity(_pdep_u32(a0 & 0x0fff_ffff, 0x7f7f_7f7f) as u64 | (_pdep_u32(a1 & 0x0fff_ffff, 0x7f7f_7f7f) as u64) << 32);
        (grid, m, ls2(2 * (a0 >> 28) as i32 + 1, 2 * (a1 >> 28) as i32 + 1))
    } }
    #[inline(always)]
    unsafe fn dec_iq2xs(b: &[u8], ib: usize) -> (__m512i, u64, __m512i) { unsafe {
        // The eight u16 of sub-blocks ib and ib + 1: 9-bit grid index, 7-bit sign field.
        let v = _mm_loadu_si128(b.as_ptr().add(2 + 8 * ib) as *const __m128i);
        let grid = _mm512_i64gather_epi64::<8>(_mm512_cvtepu16_epi64(_mm_and_si128(v, _mm_set1_epi16(511))), IQ2XS_GRID.as_ptr() as *const _);
        let s7 = _mm_packus_epi16(_mm_and_si128(_mm_srli_epi16::<9>(v), _mm_set1_epi16(127)), _mm_setzero_si128());
        (grid, with_parity(_mm_cvtsi128_si64(s7) as u64), ls4(b[66 + ib] as i32, b[67 + ib] as i32))
    } }
    #[inline(always)]
    unsafe fn dec_iq3xxs(b: &[u8], ib: usize) -> (__m512i, u64, __m512i) { unsafe {
        let idx = _mm512_cvtepu8_epi32(_mm_loadu_si128(b.as_ptr().add(2 + 8 * ib) as *const __m128i));
        let grid = _mm512_i32gather_epi32::<4>(idx, IQ3XXS_GRID.as_ptr() as *const _);
        let (a0, a1) = (rd32(b, 66 + 4 * ib), rd32(b, 70 + 4 * ib));
        let m = with_parity(_pdep_u32(a0 & 0x0fff_ffff, 0x7f7f_7f7f) as u64 | (_pdep_u32(a1 & 0x0fff_ffff, 0x7f7f_7f7f) as u64) << 32);
        (grid, m, ls2(2 * (a0 >> 28) as i32 + 1, 2 * (a1 >> 28) as i32 + 1))
    } }
    // IQ3_S and IQ2_S keep their sign bits as bytes: the mask is the 8 bytes of two sub-blocks as they are.
    #[inline(always)]
    unsafe fn dec_iq3s(b: &[u8], ib: usize) -> (__m512i, u64, __m512i) { unsafe {
        let lo = _mm512_cvtepu8_epi32(_mm_loadu_si128(b.as_ptr().add(2 + 8 * ib) as *const __m128i));
        let idx = _mm512_mask_or_epi32(lo, b[66 + ib] as u16 | (b[67 + ib] as u16) << 8, lo, _mm512_set1_epi32(256));
        let grid = _mm512_i32gather_epi32::<4>(idx, IQ3S_GRID.as_ptr() as *const _);
        let m = u64::from_le_bytes(b[74 + 4 * ib..82 + 4 * ib].try_into().unwrap());
        let sc = b[106 + ib / 2] as i32;
        (grid, m, ls2(2 * (sc & 15) + 1, 2 * (sc >> 4) + 1))
    } }
    #[inline(always)]
    unsafe fn dec_iq2s(b: &[u8], ib: usize) -> (__m512i, u64, __m512i) { unsafe {
        // Index of group l: its qs byte, plus bits 2l, 2l + 1 of its sub-block's qh byte as bits 8, 9.
        let lo = _mm512_cvtepu8_epi64(_mm_cvtsi64_si128(i64::from_le_bytes(b[2 + 4 * ib..10 + 4 * ib].try_into().unwrap())));
        let qh = _mm512_inserti64x4::<1>(_mm512_set1_epi64(b[66 + ib] as i64), _mm256_set1_epi64x(b[67 + ib] as i64));
        let hi = _mm512_and_si512(_mm512_srlv_epi64(qh, _mm512_setr_epi64(0, 2, 4, 6, 0, 2, 4, 6)), _mm512_set1_epi64(3));
        let grid = _mm512_i64gather_epi64::<8>(_mm512_or_si512(lo, _mm512_slli_epi64::<8>(hi)), IQ2S_GRID.as_ptr() as *const _);
        let m = u64::from_le_bytes(b[34 + 4 * ib..42 + 4 * ib].try_into().unwrap());
        (grid, m, ls4(b[74 + ib] as i32, b[75 + ib] as i32))
    } }

    /// N dots of one row: each pair of sub-blocks decoded once, then per activation a masked negate, `vpdpbusd`
    /// and the scales; each super-block ends with the AVX2 kernel's eight lane sums (`fold`), so its bits.
    #[inline(always)]
    unsafe fn dotn<const N: usize, const BB: usize>(row: &[u8], xq: [&[Q8K]; N], fin: f32, dec: unsafe fn(&[u8], usize) -> (__m512i, u64, __m512i)) -> [f32; N] { unsafe {
        let mut acc = [_mm256_setzero_ps(); N];
        let zero = _mm512_setzero_si512();
        for (i, b) in row.chunks_exact(BB).enumerate() {
            let mut sumi = [_mm512_setzero_si512(); N];
            for ib in (0..8).step_by(2) {
                let (grid, m, ls) = dec(b, ib);
                for k in 0..N {
                    let q = q8z(&xq[k][i], 32 * ib);
                    let p = _mm512_dpbusd_epi32(zero, grid, _mm512_mask_sub_epi8(q, m, zero, q));
                    sumi[k] = _mm512_add_epi32(sumi[k], _mm512_mullo_epi32(p, ls));
                }
            }
            for k in 0..N { acc[k] = _mm256_fmadd_ps(ds(b, xq[k][i].d), _mm256_cvtepi32_ps(fold(sumi[k])), acc[k]); }
        }
        acc.map(|a| fin * hsum(a))
    } }

    /// `dotn` for activations stored with 128 added (`flip`, bytes xor 0x80): the signs go into the weights once a
    /// block (`w`) instead of into every activation, and `vpdpbusd` takes the activation as its unsigned operand.
    /// The 128 * sum(w) that adds is the same for every activation, so it is made once a block and taken off: the
    /// integer sums, and so the bits, of `dotn`. One instruction fewer an activation and 64 weights.
    #[inline(always)]
    unsafe fn dotn_off<const N: usize, const BB: usize>(row: &[u8], xq: [&[Q8K]; N], fin: f32, dec: unsafe fn(&[u8], usize) -> (__m512i, u64, __m512i)) -> [f32; N] { unsafe {
        let mut acc = [_mm256_setzero_ps(); N];
        let (zero, c128) = (_mm512_setzero_si512(), _mm512_set1_epi8(-128));
        for (i, b) in row.chunks_exact(BB).enumerate() {
            let mut sumi = [_mm512_setzero_si512(); N];
            let mut corr = _mm512_setzero_si512();
            for ib in (0..8).step_by(2) {
                let (grid, m, ls) = dec(b, ib);
                let w = _mm512_mask_sub_epi8(grid, m, zero, grid);
                corr = _mm512_add_epi32(corr, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, c128, w), ls));
                for k in 0..N {
                    let p = _mm512_dpbusd_epi32(zero, q8z(&xq[k][i], 32 * ib), w);
                    sumi[k] = _mm512_add_epi32(sumi[k], _mm512_mullo_epi32(p, ls));
                }
            }
            for k in 0..N { acc[k] = _mm256_fmadd_ps(ds(b, xq[k][i].d), _mm256_cvtepi32_ps(fold(_mm512_sub_epi32(sumi[k], corr))), acc[k]); }
        }
        acc.map(|a| fin * hsum(a))
    } }

    macro_rules! zko { ($name:ident, $n:literal, $bb:literal, $fin:literal, $dec:ident) => {
        pub fn $name(row: &[u8], xq: [&[Q8K]; $n]) -> [f32; $n] {
            #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,bmi2")]
            unsafe fn k(row: &[u8], xq: [&[Q8K]; $n]) -> [f32; $n] { unsafe { dotn_off::<$n, $bb>(row, xq, $fin, $dec) } }
            unsafe { k(row, xq) }
        }
    } }
    zko!(dot8o_iq2xxs, 8, 66, 0.125, dec_iq2xxs); zko!(dot8o_iq2xs, 8, 74, 0.125, dec_iq2xs); zko!(dot8o_iq3xxs, 8, 98, 0.25, dec_iq3xxs);
    zko!(dot8o_iq3s, 8, 110, 1.0, dec_iq3s); zko!(dot8o_iq2s, 8, 82, 0.125, dec_iq2s);
    zko!(dot16o_iq2xxs, 16, 66, 0.125, dec_iq2xxs); zko!(dot16o_iq2xs, 16, 74, 0.125, dec_iq2xs); zko!(dot16o_iq3xxs, 16, 98, 0.25, dec_iq3xxs);
    zko!(dot16o_iq3s, 16, 110, 1.0, dec_iq3s); zko!(dot16o_iq2s, 16, 82, 0.125, dec_iq2s);

    macro_rules! zk { ($name:ident, $n:literal, $bb:literal, $fin:literal, $dec:ident) => {
        pub fn $name(row: &[u8], xq: [&[Q8K]; $n]) -> [f32; $n] {
            #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,bmi2")]
            unsafe fn k(row: &[u8], xq: [&[Q8K]; $n]) -> [f32; $n] { unsafe { dotn::<$n, $bb>(row, xq, $fin, $dec) } }
            unsafe { k(row, xq) }
        }
    } }
    zk!(dot4_iq2xxs, 4, 66, 0.125, dec_iq2xxs); zk!(dot8_iq2xxs, 8, 66, 0.125, dec_iq2xxs);
    zk!(dot4_iq2xs, 4, 74, 0.125, dec_iq2xs); zk!(dot8_iq2xs, 8, 74, 0.125, dec_iq2xs);
    zk!(dot4_iq3xxs, 4, 98, 0.25, dec_iq3xxs); zk!(dot8_iq3xxs, 8, 98, 0.25, dec_iq3xxs);
    zk!(dot4_iq3s, 4, 110, 1.0, dec_iq3s); zk!(dot8_iq3s, 8, 110, 1.0, dec_iq3s);
    zk!(dot4_iq2s, 4, 82, 0.125, dec_iq2s); zk!(dot8_iq2s, 8, 82, 0.125, dec_iq2s);
    zk!(dot1_iq2xxs, 1, 66, 0.125, dec_iq2xxs); zk!(dot1_iq2xs, 1, 74, 0.125, dec_iq2xs); zk!(dot1_iq3xxs, 1, 98, 0.25, dec_iq3xxs);
    // Single-token IQ3_S and IQ2_S: slower than the AVX2 kernels (sign bytes are cheap there); kept for the bit test.
    #[cfg(test)] zk!(dot1_iq3s, 1, 110, 1.0, dec_iq3s);
    #[cfg(test)] zk!(dot1_iq2s, 1, 82, 0.125, dec_iq2s);
    pub fn dot_iq2xxs(row: &[u8], xq: &[Q8K]) -> f32 { dot1_iq2xxs(row, [xq])[0] }
    pub fn dot_iq2xs(row: &[u8], xq: &[Q8K]) -> f32 { dot1_iq2xs(row, [xq])[0] }
    pub fn dot_iq3xxs(row: &[u8], xq: &[Q8K]) -> f32 { dot1_iq3xxs(row, [xq])[0] }
    #[cfg(test)] pub fn dot_iq3s(row: &[u8], xq: &[Q8K]) -> f32 { dot1_iq3s(row, [xq])[0] }
    #[cfg(test)] pub fn dot_iq2s(row: &[u8], xq: &[Q8K]) -> f32 { dot1_iq2s(row, [xq])[0] }
}
