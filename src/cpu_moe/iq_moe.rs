//! Fused AVX-512 VNNI prefill and decode kernels for mixed MXFP4 / IQ3_XXS / IQ2_XS / IQ2_XXS
//! NemoChonk routed experts.
use super::mxfp4;
#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni"
))]
use super::mxfp4::{
    ExpertScratch, Group16U, MAX_FUSED, MAX_HORIZ, Packed, activate_slice, activate16,
    decode_tile, decode_tile_horiz_packed, decode_tile_horiz_q8k, dot_dynamic_r4, pack_block,
    pack_rows,
};
#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni"
))]
use super::{Q8K, avx2, quantize_q8k, quantize_q8k_block};
use crate::quant::GgmlType;
#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni"
))]
use crate::quant::tables::*;
#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni"
))]
use rayon::prelude::*;
use std::arch::x86_64::*;

pub(crate) fn supports_fused(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::MXFP4 | GgmlType::IQ3XXS | GgmlType::IQ2XS | GgmlType::IQ2XXS
    )
}

#[inline(always)]
fn rd32(b: &[u8], o: usize) -> u32 {
    unsafe { std::ptr::read_unaligned(b.as_ptr().add(o).cast::<u32>()) }
}

/// Sign masks of 8-weight groups: byte l of `bits7` is the 7-bit field of group l; bit 7 becomes its parity.
#[inline(always)]
fn with_parity(bits7: u64) -> u64 {
    let mut p = bits7 ^ (bits7 >> 4);
    p ^= p >> 2;
    p ^= p >> 1;
    bits7 | ((p & 0x0101_0101_0101_0101) << 7)
}

/// Hardware F16C f16 -> f32 conversion (avoids software bit-fiddling in `half::f16::to_f32`).
#[inline(always)]
unsafe fn d16_fast(b: &[u8]) -> f32 {
    #[cfg(target_feature = "f16c")]
    unsafe {
        let h = i16::from_le_bytes([*b.get_unchecked(0), *b.get_unchecked(1)]);
        _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(h)))
    }
    #[cfg(not(target_feature = "f16c"))]
    {
        d16(b)
    }
}

/// Broadcast `d16(b) * xd` into 8 f32 lanes using F16C.
#[cfg(all(target_feature = "avx2", target_feature = "f16c"))]
#[inline(always)]
unsafe fn ds256(b: &[u8], xd: f32) -> __m256 {
    unsafe {
        let h = i16::from_le_bytes([*b.get_unchecked(0), *b.get_unchecked(1)]);
        _mm256_mul_ps(_mm256_cvtph_ps(_mm_set1_epi16(h)), _mm256_set1_ps(xd))
    }
}

/// Non-negative signed 8-bit quantized 256-value block (`qs` in `0..=127`, so `-qs` fits in `i8`
/// without overflow, allowing sign-negation of `q` to run in parallel with weight gather!).
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct PosQ8Block {
    qs: [i8; 256],
    d: f32,
}

#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni"
))]
#[inline(always)]
unsafe fn quantize_pos_i8_256(a: &[f32; 256]) -> PosQ8Block {
    unsafe {
        let mut m0 = _mm512_loadu_ps(a.as_ptr());
        let mut m1 = _mm512_loadu_ps(a.as_ptr().add(16));
        let mut m2 = _mm512_loadu_ps(a.as_ptr().add(32));
        let mut m3 = _mm512_loadu_ps(a.as_ptr().add(48));
        for k in (64..256).step_by(64) {
            m0 = _mm512_max_ps(m0, _mm512_loadu_ps(a.as_ptr().add(k)));
            m1 = _mm512_max_ps(m1, _mm512_loadu_ps(a.as_ptr().add(k + 16)));
            m2 = _mm512_max_ps(m2, _mm512_loadu_ps(a.as_ptr().add(k + 32)));
            m3 = _mm512_max_ps(m3, _mm512_loadu_ps(a.as_ptr().add(k + 48)));
        }
        let amax = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_max_ps(m0, m1), _mm512_max_ps(m2, m3)));
        if amax <= 0.0 {
            return PosQ8Block {
                qs: [0; 256],
                d: 0.0,
            };
        }
        let d = amax * (1.0 / 127.0);
        let inv = _mm512_set1_ps(127.0 / amax);
        let mut qs = [0i8; 256];
        for k in (0..256).step_by(16) {
            let v = _mm512_mul_ps(_mm512_loadu_ps(a.as_ptr().add(k)), inv);
            let q = _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(v));
            _mm_storeu_si128(qs.as_mut_ptr().add(k).cast(), q);
        }
        PosQ8Block { qs, d }
    }
}

// ================================================================================================
// Monomorphized AVX-512 sub-block decoders (zero indirect-call overhead!)
// ================================================================================================

#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni",
    target_feature = "bmi2"
))]
#[inline(always)]
unsafe fn ls2_512(a: i32, b: i32) -> __m512i {
    unsafe { _mm512_inserti64x4::<1>(_mm512_set1_epi32(a), _mm256_set1_epi32(b)) }
}

#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni",
    target_feature = "bmi2"
))]
#[inline(always)]
unsafe fn ls4_512(s0: i32, s1: i32) -> __m512i {
    unsafe {
        let (a, c, e, f) = (
            2 * (s0 & 15) + 1,
            2 * (s0 >> 4) + 1,
            2 * (s1 & 15) + 1,
            2 * (s1 >> 4) + 1,
        );
        _mm512_setr_epi32(a, a, a, a, c, c, c, c, e, e, e, e, f, f, f, f)
    }
}

#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni",
    target_feature = "bmi2"
))]
trait IqDec {
    const BB: usize;
    const FIN: f32;
    /// Decode sub-blocks `ib` and `ib + 1` (64 weights) -> `(grid, sign_mask, ls_vec, s0, s1)`.
    /// For 32-weight scale types (`IQ2_XXS`, `IQ3_XXS`), `s0` and `s1` are `2*sc + 1`.
    /// For 16-weight scale types (`IQ2_XS`), `s0` and `s1` are raw scale bytes `b[66 + ib], b[67 + ib]`.
    unsafe fn dec_pair(b: &[u8], ib: usize) -> (__m512i, u64, __m512i, i32, i32);
}

#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni",
    target_feature = "bmi2"
))]
struct DecIq2Xxs;
#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni",
    target_feature = "bmi2"
))]
impl IqDec for DecIq2Xxs {
    const BB: usize = 66;
    const FIN: f32 = 0.125;
    #[inline(always)]
    unsafe fn dec_pair(b: &[u8], ib: usize) -> (__m512i, u64, __m512i, i32, i32) {
        unsafe {
            let i0 = rd32(b, 2 + 8 * ib) as i32;
            let i1 = rd32(b, 10 + 8 * ib) as i32;
            let idx = _mm256_cvtepu8_epi32(_mm_set_epi32(0, 0, i1, i0));
            let grid = _mm512_i32gather_epi64::<8>(idx, IQ2XXS_GRID.as_ptr().cast());
            let (a0, a1) = (rd32(b, 6 + 8 * ib), rd32(b, 14 + 8 * ib));
            let packed56 = (a0 & 0x0fff_ffff) as u64 | (((a1 & 0x0fff_ffff) as u64) << 28);
            let m = with_parity(_pdep_u64(packed56, 0x7f7f_7f7f_7f7f_7f7f));
            let s0 = 2 * (a0 >> 28) as i32 + 1;
            let s1 = 2 * (a1 >> 28) as i32 + 1;
            (grid, m, ls2_512(s0, s1), s0, s1)
        }
    }
}

#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni",
    target_feature = "bmi2"
))]
struct DecIq3Xxs;
#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni",
    target_feature = "bmi2"
))]
impl IqDec for DecIq3Xxs {
    const BB: usize = 98;
    const FIN: f32 = 0.25;
    #[inline(always)]
    unsafe fn dec_pair(b: &[u8], ib: usize) -> (__m512i, u64, __m512i, i32, i32) {
        unsafe {
            let idx = _mm512_cvtepu8_epi32(_mm_loadu_si128(b.as_ptr().add(2 + 8 * ib).cast()));
            let grid = _mm512_i32gather_epi32::<4>(idx, IQ3XXS_GRID.as_ptr().cast());
            let (a0, a1) = (rd32(b, 66 + 4 * ib), rd32(b, 70 + 4 * ib));
            let packed56 = (a0 & 0x0fff_ffff) as u64 | (((a1 & 0x0fff_ffff) as u64) << 28);
            let m = with_parity(_pdep_u64(packed56, 0x7f7f_7f7f_7f7f_7f7f));
            let s0 = 2 * (a0 >> 28) as i32 + 1;
            let s1 = 2 * (a1 >> 28) as i32 + 1;
            (grid, m, ls2_512(s0, s1), s0, s1)
        }
    }
}

#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni",
    target_feature = "bmi2"
))]
struct DecIq2Xs;
#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni",
    target_feature = "bmi2"
))]
impl IqDec for DecIq2Xs {
    const BB: usize = 74;
    const FIN: f32 = 0.125;
    #[inline(always)]
    unsafe fn dec_pair(b: &[u8], ib: usize) -> (__m512i, u64, __m512i, i32, i32) {
        unsafe {
            let v = _mm_loadu_si128(b.as_ptr().add(2 + 8 * ib).cast());
            let grid = _mm512_i64gather_epi64::<8>(
                _mm512_cvtepu16_epi64(_mm_and_si128(v, _mm_set1_epi16(511))),
                IQ2XS_GRID.as_ptr().cast(),
            );
            let s7 = _mm_packus_epi16(_mm_srli_epi16::<9>(v), _mm_setzero_si128());
            let m = with_parity(_mm_cvtsi128_si64(s7) as u64);
            let s0 = *b.get_unchecked(66 + ib) as i32;
            let s1 = *b.get_unchecked(67 + ib) as i32;
            (grid, m, ls4_512(s0, s1), s0, s1)
        }
    }
}

// ================================================================================================
// Fused AVX-512 VNNI Prefill: 4 rows x up to MAX_FUSED (128) tokens per superblock pass
// ================================================================================================

#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni",
    target_feature = "bmi2"
))]
#[inline(always)]
unsafe fn dot_dynamic_r4_iq32<D: IqDec, const WITH_BIAS: bool>(
    rows: &[u8],
    stride: usize,
    tiles: &[&[Group16U]],
    out: &mut [[[f32; 16]; 4]],
) {
    unsafe {
        let zero = _mm512_setzero_si512();
        let c128 = _mm512_set1_epi8(-128i8);
        let nt = tiles.len();
        let ng = tiles[0].len();
        debug_assert!(nt <= MAX_FUSED / 16);
        debug_assert!(rows.len() == 4 * stride && ng * D::BB <= stride);
        let mut sums = [[_mm512_setzero_ps(); 4]; MAX_FUSED / 16];
        let mut wbuf = [[[0i32; 8]; 4]; 8];
        let mut scs = [[0f32; 4]; 8];
        let mut wbias = [[0i32; 4]; 8];

        for g in 0..ng {
            if g + 2 < ng {
                let off = (g + 2) * D::BB;
                for r in 0..4 {
                    let p = rows.as_ptr().add(r * stride + off);
                    _mm_prefetch::<_MM_HINT_T0>(p.cast());
                    _mm_prefetch::<_MM_HINT_T0>(p.add(64).cast());
                }
            }
            for r in 0..4 {
                let b = &rows[r * stride + g * D::BB..][..D::BB];
                let d_fin = d16_fast(b) * D::FIN;
                for ib in (0..8).step_by(2) {
                    let (grid, m, _ls, ls0, ls1) = D::dec_pair(b, ib);
                    let w = _mm512_mask_sub_epi8(grid, m, zero, grid);
                    _mm256_storeu_si256(wbuf[ib][r].as_mut_ptr().cast(), _mm512_castsi512_si256(w));
                    _mm256_storeu_si256(
                        wbuf[ib + 1][r].as_mut_ptr().cast(),
                        _mm512_extracti64x4_epi64::<1>(w),
                    );
                    scs[ib][r] = d_fin * ls0 as f32;
                    scs[ib + 1][r] = d_fin * ls1 as f32;
                    if WITH_BIAS {
                        let sad = _mm512_sad_epu8(_mm512_xor_si512(w, c128), zero);
                        let halves = _mm512_add_epi64(sad, _mm512_shuffle_i64x2::<0xb1>(sad, sad));
                        let sums64 = _mm512_add_epi64(halves, _mm512_shuffle_epi32::<0x4e>(halves));
                        wbias[ib][r] =
                            524_288 - (_mm_cvtsi128_si32(_mm512_castsi512_si128(sums64)) << 7);
                        wbias[ib + 1][r] = 524_288
                            - (_mm_cvtsi128_si32(_mm512_extracti32x4_epi32::<2>(sums64)) << 7);
                    }
                }
            }
            let mut t = 0;
            while t + 1 < nt {
                let g0 = &tiles[t][g];
                let g1 = &tiles[t + 1][g];
                let mut gs0 = [_mm512_setzero_ps(); 4];
                let mut gs1 = [_mm512_setzero_ps(); 4];
                for j in 0..8 {
                    let mut d0 = if WITH_BIAS {
                        wbias[j].map(|b| _mm512_set1_epi32(b))
                    } else {
                        [zero; 4]
                    };
                    let mut d1 = d0;
                    for k in 0..8 {
                        let q0 = _mm512_load_si512(g0.q[j][k].as_ptr().cast());
                        let q1 = _mm512_load_si512(g1.q[j][k].as_ptr().cast());
                        for r in 0..4 {
                            let w = _mm512_set1_epi32(wbuf[j][r][k]);
                            d0[r] = _mm512_dpbusd_epi32(d0[r], q0, w);
                            d1[r] = _mm512_dpbusd_epi32(d1[r], q1, w);
                        }
                    }
                    for r in 0..4 {
                        let sc = _mm512_set1_ps(scs[j][r]);
                        gs0[r] = _mm512_fmadd_ps(sc, _mm512_cvtepi32_ps(d0[r]), gs0[r]);
                        gs1[r] = _mm512_fmadd_ps(sc, _mm512_cvtepi32_ps(d1[r]), gs1[r]);
                    }
                }
                let xd0 = _mm512_load_ps(g0.scale.as_ptr());
                let xd1 = _mm512_load_ps(g1.scale.as_ptr());
                for r in 0..4 {
                    sums[t][r] = _mm512_fmadd_ps(gs0[r], xd0, sums[t][r]);
                    sums[t + 1][r] = _mm512_fmadd_ps(gs1[r], xd1, sums[t + 1][r]);
                }
                t += 2;
            }
            if t < nt {
                let g0 = &tiles[t][g];
                let mut gs0 = [_mm512_setzero_ps(); 4];
                for j in 0..8 {
                    let mut d0 = if WITH_BIAS {
                        wbias[j].map(|b| _mm512_set1_epi32(b))
                    } else {
                        [zero; 4]
                    };
                    for k in 0..8 {
                        let q0 = _mm512_load_si512(g0.q[j][k].as_ptr().cast());
                        for r in 0..4 {
                            d0[r] = _mm512_dpbusd_epi32(
                                d0[r],
                                q0,
                                _mm512_set1_epi32(wbuf[j][r][k]),
                            );
                        }
                    }
                    for r in 0..4 {
                        gs0[r] = _mm512_fmadd_ps(
                            _mm512_set1_ps(scs[j][r]),
                            _mm512_cvtepi32_ps(d0[r]),
                            gs0[r],
                        );
                    }
                }
                let xd0 = _mm512_load_ps(g0.scale.as_ptr());
                for r in 0..4 {
                    sums[t][r] = _mm512_fmadd_ps(gs0[r], xd0, sums[t][r]);
                }
            }
        }
        for t in 0..nt {
            for r in 0..4 {
                out[t][r] = std::mem::transmute(sums[t][r]);
            }
        }
    }
}

#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni",
    target_feature = "bmi2"
))]
#[inline(always)]
unsafe fn dot_dynamic_r4_iq2xs<const WITH_BIAS: bool>(
    rows: &[u8],
    stride: usize,
    tiles: &[&[Group16U]],
    out: &mut [[[f32; 16]; 4]],
) {
    unsafe {
        let zero = _mm512_setzero_si512();
        let c128 = _mm512_set1_epi8(-128i8);
        let nt = tiles.len();
        let ng = tiles[0].len();
        debug_assert!(nt <= MAX_FUSED / 16);
        debug_assert!(rows.len() == 4 * stride && ng * DecIq2Xs::BB <= stride);
        let mut sums = [[_mm512_setzero_ps(); 4]; MAX_FUSED / 16];
        let mut wbuf = [[[0i32; 8]; 4]; 8];
        let mut scs_lo = [[0f32; 4]; 8];
        let mut scs_hi = [[0f32; 4]; 8];
        let mut wbias_lo = [[0i32; 4]; 8];
        let mut wbias_hi = [[0i32; 4]; 8];

        for g in 0..ng {
            if g + 2 < ng {
                let off = (g + 2) * DecIq2Xs::BB;
                for r in 0..4 {
                    let p = rows.as_ptr().add(r * stride + off);
                    _mm_prefetch::<_MM_HINT_T0>(p.cast());
                    _mm_prefetch::<_MM_HINT_T0>(p.add(64).cast());
                }
            }
            for r in 0..4 {
                let b = &rows[r * stride + g * DecIq2Xs::BB..][..DecIq2Xs::BB];
                let d_fin = d16_fast(b) * DecIq2Xs::FIN;
                for ib in (0..8).step_by(2) {
                    let (grid, m, _ls, s0, s1) = DecIq2Xs::dec_pair(b, ib);
                    let w = _mm512_mask_sub_epi8(grid, m, zero, grid);
                    _mm256_storeu_si256(wbuf[ib][r].as_mut_ptr().cast(), _mm512_castsi512_si256(w));
                    _mm256_storeu_si256(
                        wbuf[ib + 1][r].as_mut_ptr().cast(),
                        _mm512_extracti64x4_epi64::<1>(w),
                    );
                    scs_lo[ib][r] = d_fin * (2 * (s0 & 15) + 1) as f32;
                    scs_hi[ib][r] = d_fin * (2 * (s0 >> 4) + 1) as f32;
                    scs_lo[ib + 1][r] = d_fin * (2 * (s1 & 15) + 1) as f32;
                    scs_hi[ib + 1][r] = d_fin * (2 * (s1 >> 4) + 1) as f32;
                    if WITH_BIAS {
                        let sad = _mm512_sad_epu8(_mm512_xor_si512(w, c128), zero);
                        let pairs = _mm512_add_epi64(sad, _mm512_shuffle_epi32::<0x4e>(sad));
                        wbias_lo[ib][r] =
                            262_144 - (_mm_cvtsi128_si32(_mm512_castsi512_si128(pairs)) << 7);
                        wbias_hi[ib][r] = 262_144
                            - (_mm_cvtsi128_si32(_mm512_extracti32x4_epi32::<1>(pairs)) << 7);
                        wbias_lo[ib + 1][r] = 262_144
                            - (_mm_cvtsi128_si32(_mm512_extracti32x4_epi32::<2>(pairs)) << 7);
                        wbias_hi[ib + 1][r] = 262_144
                            - (_mm_cvtsi128_si32(_mm512_extracti32x4_epi32::<3>(pairs)) << 7);
                    }
                }
            }
            let mut t = 0;
            while t + 1 < nt {
                let g0 = &tiles[t][g];
                let g1 = &tiles[t + 1][g];
                let mut gs0 = [_mm512_setzero_ps(); 4];
                let mut gs1 = [_mm512_setzero_ps(); 4];
                for j in 0..8 {
                    let mut d0 = if WITH_BIAS {
                        wbias_lo[j].map(|b| _mm512_set1_epi32(b))
                    } else {
                        [zero; 4]
                    };
                    let mut d1 = d0;
                    for k in 0..4 {
                        let q0 = _mm512_load_si512(g0.q[j][k].as_ptr().cast());
                        let q1 = _mm512_load_si512(g1.q[j][k].as_ptr().cast());
                        for r in 0..4 {
                            let w = _mm512_set1_epi32(wbuf[j][r][k]);
                            d0[r] = _mm512_dpbusd_epi32(d0[r], q0, w);
                            d1[r] = _mm512_dpbusd_epi32(d1[r], q1, w);
                        }
                    }
                    for r in 0..4 {
                        let sc = _mm512_set1_ps(scs_lo[j][r]);
                        gs0[r] = _mm512_fmadd_ps(sc, _mm512_cvtepi32_ps(d0[r]), gs0[r]);
                        gs1[r] = _mm512_fmadd_ps(sc, _mm512_cvtepi32_ps(d1[r]), gs1[r]);
                    }
                    let mut d0 = if WITH_BIAS {
                        wbias_hi[j].map(|b| _mm512_set1_epi32(b))
                    } else {
                        [zero; 4]
                    };
                    let mut d1 = d0;
                    for k in 4..8 {
                        let q0 = _mm512_load_si512(g0.q[j][k].as_ptr().cast());
                        let q1 = _mm512_load_si512(g1.q[j][k].as_ptr().cast());
                        for r in 0..4 {
                            let w = _mm512_set1_epi32(wbuf[j][r][k]);
                            d0[r] = _mm512_dpbusd_epi32(d0[r], q0, w);
                            d1[r] = _mm512_dpbusd_epi32(d1[r], q1, w);
                        }
                    }
                    for r in 0..4 {
                        let sc = _mm512_set1_ps(scs_hi[j][r]);
                        gs0[r] = _mm512_fmadd_ps(sc, _mm512_cvtepi32_ps(d0[r]), gs0[r]);
                        gs1[r] = _mm512_fmadd_ps(sc, _mm512_cvtepi32_ps(d1[r]), gs1[r]);
                    }
                }
                let xd0 = _mm512_load_ps(g0.scale.as_ptr());
                let xd1 = _mm512_load_ps(g1.scale.as_ptr());
                for r in 0..4 {
                    sums[t][r] = _mm512_fmadd_ps(gs0[r], xd0, sums[t][r]);
                    sums[t + 1][r] = _mm512_fmadd_ps(gs1[r], xd1, sums[t + 1][r]);
                }
                t += 2;
            }
            if t < nt {
                let g0 = &tiles[t][g];
                let mut gs0 = [_mm512_setzero_ps(); 4];
                for j in 0..8 {
                    let mut d0 = if WITH_BIAS {
                        wbias_lo[j].map(|b| _mm512_set1_epi32(b))
                    } else {
                        [zero; 4]
                    };
                    for k in 0..4 {
                        let q0 = _mm512_load_si512(g0.q[j][k].as_ptr().cast());
                        for r in 0..4 {
                            d0[r] = _mm512_dpbusd_epi32(d0[r], q0, _mm512_set1_epi32(wbuf[j][r][k]));
                        }
                    }
                    for r in 0..4 {
                        gs0[r] = _mm512_fmadd_ps(_mm512_set1_ps(scs_lo[j][r]), _mm512_cvtepi32_ps(d0[r]), gs0[r]);
                    }
                    let mut d0 = if WITH_BIAS {
                        wbias_hi[j].map(|b| _mm512_set1_epi32(b))
                    } else {
                        [zero; 4]
                    };
                    for k in 4..8 {
                        let q0 = _mm512_load_si512(g0.q[j][k].as_ptr().cast());
                        for r in 0..4 {
                            d0[r] = _mm512_dpbusd_epi32(d0[r], q0, _mm512_set1_epi32(wbuf[j][r][k]));
                        }
                    }
                    for r in 0..4 {
                        gs0[r] = _mm512_fmadd_ps(_mm512_set1_ps(scs_hi[j][r]), _mm512_cvtepi32_ps(d0[r]), gs0[r]);
                    }
                }
                let xd0 = _mm512_load_ps(g0.scale.as_ptr());
                for r in 0..4 {
                    sums[t][r] = _mm512_fmadd_ps(gs0[r], xd0, sums[t][r]);
                }
            }
        }
        for t in 0..nt {
            for r in 0..4 {
                out[t][r] = std::mem::transmute(sums[t][r]);
            }
        }
    }
}

#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni",
    target_feature = "bmi2"
))]
#[inline(always)]
unsafe fn dot_dynamic_r4_typed<const WITH_BIAS: bool>(
    ty: GgmlType,
    rows: &[u8],
    stride: usize,
    tiles: &[&[Group16U]],
    out: &mut [[[f32; 16]; 4]],
) {
    unsafe {
        match ty {
            GgmlType::MXFP4 => dot_dynamic_r4::<WITH_BIAS>(rows, stride, tiles, out),
            GgmlType::IQ3XXS => dot_dynamic_r4_iq32::<DecIq3Xxs, WITH_BIAS>(rows, stride, tiles, out),
            GgmlType::IQ2XXS => dot_dynamic_r4_iq32::<DecIq2Xxs, WITH_BIAS>(rows, stride, tiles, out),
            GgmlType::IQ2XS => dot_dynamic_r4_iq2xs::<WITH_BIAS>(rows, stride, tiles, out),
            _ => unreachable!("unsupported fused quant type {:?}", ty),
        }
    }
}

/// Run one routed expert's full `up -> activate -> quantize(u8) -> down` pass for up to
/// `MAX_FUSED` (128) tokens in one DRAM pass over each weight matrix, supporting any combination
/// of `MXFP4`, `IQ3_XXS`, `IQ2_XS`, and `IQ2_XXS`.
#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni",
    target_feature = "bmi2"
))]
pub(crate) fn run_expert_fused_any(
    up_ty: GgmlType,
    up: &[u8],
    up_scale: f32,
    down_ty: GgmlType,
    down: &[u8],
    down_scale: f32,
    lat: usize,
    ff: usize,
    inputs: &[&[Q8K]],
    scratch: &mut ExpertScratch,
    out: &mut [f32],
) {
    if up_ty == GgmlType::MXFP4 && down_ty == GgmlType::MXFP4 {
        mxfp4::run_expert_fused(up, up_scale, down, down_scale, lat, ff, inputs, scratch, out);
        return;
    }
    let n_tok = inputs.len();
    debug_assert!(n_tok >= 1 && n_tok <= MAX_FUSED);
    let up_stride = up.len() / ff;
    let down_stride = down.len() / lat;
    if n_tok <= MAX_HORIZ {
        let lat_g = lat / 256;
        let ff_g = ff / 256;
        if down_ty != GgmlType::MXFP4 && ff_g <= 16 && (up_ty != GgmlType::MXFP4 || lat_g <= 4) {
            // L1D-hot 256-row strip pipeline: `up(256 rows) -> activate -> quantize_pos_i8_256`
            // keeps the 8 KiB activation strip entirely inside L1D with zero heap allocations!
            let mut up_buf: [[std::mem::MaybeUninit<Q8K>; 4]; MAX_HORIZ] =
                unsafe { std::mem::MaybeUninit::uninit().assume_init() };
            let mut up_refs: [&[Q8K]; MAX_HORIZ] = [&[]; MAX_HORIZ];
            let use_mxfp4_up = up_ty == GgmlType::MXFP4 && avx2::has_avx512_tq();
            if use_mxfp4_up {
                for u in 0..n_tok {
                    for i in 0..lat_g {
                        let mut b = inputs[u][i].clone();
                        pack_block(&mut b);
                        up_buf[u][i].write(b);
                    }
                    up_refs[u] = unsafe {
                        std::slice::from_raw_parts(up_buf[u].as_ptr().cast::<Q8K>(), lat_g)
                    };
                }
            }
            let mut pos_buf = [[PosQ8Block { qs: [0; 256], d: 0.0 }; 16]; MAX_HORIZ];
            let mut strip = [0f32; MAX_HORIZ * 256];
            let strip_s = &mut strip[..n_tok * 256];
            for g in 0..ff_g {
                let w = &up[g * 256 * up_stride..(g + 1) * 256 * up_stride];
                if use_mxfp4_up {
                    unsafe {
                        decode_tile_horiz_packed(
                            w,
                            up_stride,
                            &up_refs[..n_tok],
                            up_scale,
                            strip_s,
                            256,
                        );
                    }
                } else {
                    unsafe {
                        decode_tile_q8k_horiz(up_ty, w, up_stride, inputs, up_scale, strip_s, 256);
                    }
                }
                activate_slice(strip_s);
                for u in 0..n_tok {
                    pos_buf[u][g] = unsafe {
                        quantize_pos_i8_256(
                            strip_s[u * 256..(u + 1) * 256].try_into().unwrap(),
                        )
                    };
                }
            }
            let mut pos_refs: [&[PosQ8Block]; MAX_HORIZ] = [&[]; MAX_HORIZ];
            for u in 0..n_tok {
                pos_refs[u] = &pos_buf[u][..ff_g];
            }
            unsafe {
                decode_tile_pos_horiz(
                    down_ty,
                    down,
                    down_stride,
                    &pos_refs[..n_tok],
                    down_scale,
                    out,
                    lat,
                );
            }
            return;
        }
        let a = &mut scratch.small[..n_tok * ff];
        if up_ty == GgmlType::MXFP4 && avx2::has_avx512_tq() {
            unsafe { decode_tile_horiz_q8k(up, up_stride, inputs, up_scale, a, ff) };
        } else {
            unsafe { decode_tile_q8k_horiz(up_ty, up, up_stride, inputs, up_scale, a, ff) };
        }
        activate_slice(a);
        if down_ty == GgmlType::MXFP4 && avx2::has_avx512_tq() {
            let mut aq = quantize_q8k(a);
            aq.iter_mut().for_each(pack_block);
            let mut refs: [&[Q8K]; MAX_HORIZ] = [&[]; MAX_HORIZ];
            for u in 0..n_tok {
                refs[u] = &aq[u * ff_g..(u + 1) * ff_g];
            }
            unsafe {
                decode_tile_horiz_packed(down, down_stride, &refs[..n_tok], down_scale, out, lat)
            };
        } else {
            let aq = quantize_q8k(a);
            let mut refs: [&[Q8K]; MAX_HORIZ] = [&[]; MAX_HORIZ];
            for u in 0..n_tok {
                refs[u] = &aq[u * ff_g..(u + 1) * ff_g];
            }
            unsafe {
                decode_tile_q8k_horiz(down_ty, down, down_stride, &refs[..n_tok], down_scale, out, lat)
            };
        }
        return;
    }
    let nt = n_tok.div_ceil(16);
    let lat_g = lat / 256;
    let ff_g = ff / 256;
    for (t, chunk) in inputs.chunks(16).enumerate() {
        for g in 0..lat_g {
            let dst = &mut scratch.up_tiles[t][g];
            if chunk.len() < 16 {
                dst.scale = [0.; 16];
                for j in 0..8 {
                    for k in 0..8 {
                        dst.q[j][k] = [[0x80; 4]; 16];
                    }
                }
            }
            for (u, input) in chunk.iter().enumerate() {
                let x = &input[g];
                dst.scale[u] = x.d;
                for j in 0..8 {
                    for k in 0..8 {
                        let p = j * 32 + k * 4;
                        dst.q[j][k][u] = [
                            (x.qs[p] as u8) ^ 0x80,
                            (x.qs[p + 1] as u8) ^ 0x80,
                            (x.qs[p + 2] as u8) ^ 0x80,
                            (x.qs[p + 3] as u8) ^ 0x80,
                        ];
                    }
                }
            }
        }
    }
    let mut up_refs_buf: [&[Group16U]; MAX_FUSED / 16] = [&[]; MAX_FUSED / 16];
    for t in 0..nt {
        up_refs_buf[t] = scratch.up_tiles[t].as_slice();
    }
    let up_refs = &up_refs_buf[..nt];
    let mut vals = [[[0f32; 16]; 4]; MAX_FUSED / 16];
    unsafe {
        let v_up_scale = _mm512_set1_ps(up_scale);
        let zero = _mm512_setzero_ps();
        let inv255 = _mm512_set1_ps(1.0 / 255.0);
        let c255 = _mm512_set1_ps(255.0);
        for g in 0..ff_g {
            let row_base = g * 256;
            let mut amax = [zero; MAX_FUSED / 16];
            for r0 in (0..256).step_by(4) {
                let w = &up[(row_base + r0) * up_stride..(row_base + r0 + 4) * up_stride];
                dot_dynamic_r4_typed::<true>(up_ty, w, up_stride, up_refs, &mut vals[..nt]);
                for t in 0..nt {
                    for r in 0..4 {
                        let v = _mm512_mul_ps(_mm512_loadu_ps(vals[t][r].as_ptr()), v_up_scale);
                        let a = activate16(v);
                        amax[t] = _mm512_max_ps(amax[t], a);
                        _mm512_storeu_ps(scratch.strip[t][r0 + r].as_mut_ptr(), a);
                    }
                }
            }
            for t in 0..nt {
                let grp = &mut scratch.down_tiles[t][g];
                let pos = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(amax[t], zero);
                let scale = _mm512_mul_ps(amax[t], inv255);
                let inv = _mm512_maskz_div_ps(pos, c255, amax[t]);
                _mm512_store_ps(grp.scale.as_mut_ptr(), scale);
                let c255i = _mm512_set1_epi32(255);
                for j in 0..8 {
                    for k in 0..8 {
                        let rb = j * 32 + k * 4;
                        let q0 = _mm512_min_epi32(
                            _mm512_cvtps_epi32(_mm512_mul_ps(
                                _mm512_loadu_ps(scratch.strip[t][rb].as_ptr()),
                                inv,
                            )),
                            c255i,
                        );
                        let q1 = _mm512_min_epi32(
                            _mm512_cvtps_epi32(_mm512_mul_ps(
                                _mm512_loadu_ps(scratch.strip[t][rb + 1].as_ptr()),
                                inv,
                            )),
                            c255i,
                        );
                        let q2 = _mm512_min_epi32(
                            _mm512_cvtps_epi32(_mm512_mul_ps(
                                _mm512_loadu_ps(scratch.strip[t][rb + 2].as_ptr()),
                                inv,
                            )),
                            c255i,
                        );
                        let q3 = _mm512_min_epi32(
                            _mm512_cvtps_epi32(_mm512_mul_ps(
                                _mm512_loadu_ps(scratch.strip[t][rb + 3].as_ptr()),
                                inv,
                            )),
                            c255i,
                        );
                        let packed = _mm512_or_si512(
                            _mm512_or_si512(q0, _mm512_slli_epi32::<8>(q1)),
                            _mm512_or_si512(
                                _mm512_slli_epi32::<16>(q2),
                                _mm512_slli_epi32::<24>(q3),
                            ),
                        );
                        _mm512_store_si512(grp.q[j][k].as_mut_ptr().cast(), packed);
                    }
                }
            }
        }
        let mut down_refs_buf: [&[Group16U]; MAX_FUSED / 16] = [&[]; MAX_FUSED / 16];
        for t in 0..nt {
            down_refs_buf[t] = scratch.down_tiles[t].as_slice();
        }
        let down_refs = &down_refs_buf[..nt];
        for r0 in (0..lat).step_by(4) {
            let w = &down[r0 * down_stride..(r0 + 4) * down_stride];
            dot_dynamic_r4_typed::<false>(down_ty, w, down_stride, down_refs, &mut vals[..nt]);
            for t in 0..nt {
                let base = t * 16;
                let cnt = n_tok.saturating_sub(base).min(16);
                for r in 0..4 {
                    for u in 0..cnt {
                        out[(base + u) * lat + r0 + r] = vals[t][r][u] * down_scale;
                    }
                }
            }
        }
    }
}

// ================================================================================================
// Monomorphized R-row AVX-512 Single-Token Decode Kernels for IQ2_XXS, IQ2_XS, IQ3_XXS
// ================================================================================================

#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni",
    target_feature = "bmi2"
))]
#[inline(always)]
unsafe fn fold512(v: __m512i) -> __m256i {
    unsafe { _mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64::<1>(v)) }
}

#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni",
    target_feature = "bmi2"
))]
#[inline(always)]
unsafe fn hsum256(v: __m256) -> f32 {
    unsafe {
        let a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let b = _mm_add_ps(a, _mm_movehl_ps(a, a));
        _mm_cvtss_f32(_mm_add_ss(b, _mm_shuffle_ps::<1>(b, b)))
    }
}

#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni",
    target_feature = "bmi2"
))]
#[inline(always)]
unsafe fn dot1_iq_blocks<D: IqDec, const ALIGNED: bool>(
    row: &[u8],
    qs_stride: usize,
    qs_base: *const i8,
    d_base: *const f32,
    d_stride: usize,
    nsb: usize,
    fin_scale: f32,
) -> f32 {
    unsafe {
        let zero = _mm512_setzero_si512();
        let mut acc = _mm256_setzero_ps();
        let mut bp = row.as_ptr();
        for i in 0..nsb {
            let b = std::slice::from_raw_parts(bp, D::BB);
            let qp = qs_base.add(i * qs_stride);
            let xd = *d_base.add(i * d_stride);
            let mut sumi = zero;
            for ib in (0..8).step_by(2) {
                let (grid, m, ls, _, _) = D::dec_pair(b, ib);
                let q = if ALIGNED {
                    _mm512_load_si512(qp.add(32 * ib).cast())
                } else {
                    _mm512_loadu_si512(qp.add(32 * ib).cast())
                };
                let qn = _mm512_mask_sub_epi8(q, m, zero, q);
                let p = _mm512_dpbusd_epi32(zero, grid, qn);
                sumi = _mm512_add_epi32(sumi, _mm512_mullo_epi32(p, ls));
            }
            #[cfg(target_feature = "f16c")]
            let sc = ds256(b, xd);
            #[cfg(not(target_feature = "f16c"))]
            let sc = _mm256_set1_ps(d16_fast(b) * xd);
            acc = _mm256_fmadd_ps(sc, _mm256_cvtepi32_ps(fold512(sumi)), acc);
            bp = bp.add(D::BB);
        }
        hsum256(acc) * fin_scale
    }
}

#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni",
    target_feature = "bmi2"
))]
#[inline(always)]
unsafe fn dot2_iq_blocks<D: IqDec, const ALIGNED: bool>(
    data: &[u8],
    stride: usize,
    qs_stride: usize,
    qs_base: *const i8,
    d_base: *const f32,
    d_stride: usize,
    nsb: usize,
    fin_scale: f32,
) -> [f32; 2] {
    unsafe {
        let zero = _mm512_setzero_si512();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut bp0 = data.as_ptr();
        let mut bp1 = bp0.add(stride);
        for i in 0..nsb {
            let b0 = std::slice::from_raw_parts(bp0, D::BB);
            let b1 = std::slice::from_raw_parts(bp1, D::BB);
            let qp = qs_base.add(i * qs_stride);
            let xd = *d_base.add(i * d_stride);
            let mut sumi0 = zero;
            let mut sumi1 = zero;
            for ib in (0..8).step_by(2) {
                let q = if ALIGNED {
                    _mm512_load_si512(qp.add(32 * ib).cast())
                } else {
                    _mm512_loadu_si512(qp.add(32 * ib).cast())
                };
                let (g0, m0, ls0, _, _) = D::dec_pair(b0, ib);
                let (g1, m1, ls1, _, _) = D::dec_pair(b1, ib);
                let p0 = _mm512_dpbusd_epi32(zero, g0, _mm512_mask_sub_epi8(q, m0, zero, q));
                let p1 = _mm512_dpbusd_epi32(zero, g1, _mm512_mask_sub_epi8(q, m1, zero, q));
                sumi0 = _mm512_add_epi32(sumi0, _mm512_mullo_epi32(p0, ls0));
                sumi1 = _mm512_add_epi32(sumi1, _mm512_mullo_epi32(p1, ls1));
            }
            #[cfg(target_feature = "f16c")]
            {
                acc0 = _mm256_fmadd_ps(ds256(b0, xd), _mm256_cvtepi32_ps(fold512(sumi0)), acc0);
                acc1 = _mm256_fmadd_ps(ds256(b1, xd), _mm256_cvtepi32_ps(fold512(sumi1)), acc1);
            }
            #[cfg(not(target_feature = "f16c"))]
            {
                acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d16_fast(b0) * xd), _mm256_cvtepi32_ps(fold512(sumi0)), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d16_fast(b1) * xd), _mm256_cvtepi32_ps(fold512(sumi1)), acc1);
            }
            bp0 = bp0.add(D::BB);
            bp1 = bp1.add(D::BB);
        }
        [hsum256(acc0) * fin_scale, hsum256(acc1) * fin_scale]
    }
}

#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni",
    target_feature = "bmi2"
))]
#[inline(always)]
unsafe fn dot_tile_q8k_impl<D: IqDec, const TWO_ROW: bool>(
    data: &[u8],
    stride: usize,
    xq: &[Q8K],
    scale: f32,
    dst: &mut [f32],
) {
    unsafe {
        let fs = D::FIN * scale;
        let qs_stride = std::mem::size_of::<Q8K>();
        let d_stride = std::mem::size_of::<Q8K>() / std::mem::size_of::<f32>();
        let qs_base = xq[0].qs.as_ptr();
        let d_base = &xq[0].d as *const f32;
        let nsb = xq.len();
        if TWO_ROW {
            let mut chunks = dst.chunks_exact_mut(2);
            let mut w = data;
            for g in &mut chunks {
                let (two, rest) = w.split_at(2 * stride);
                g.copy_from_slice(&dot2_iq_blocks::<D, false>(
                    two, stride, qs_stride, qs_base, d_base, d_stride, nsb, fs,
                ));
                w = rest;
            }
            for (v, row) in chunks.into_remainder().iter_mut().zip(w.chunks_exact(stride)) {
                *v = dot1_iq_blocks::<D, false>(row, qs_stride, qs_base, d_base, d_stride, nsb, fs);
            }
        } else {
            for (v, row) in dst.iter_mut().zip(data.chunks_exact(stride)) {
                *v = dot1_iq_blocks::<D, false>(row, qs_stride, qs_base, d_base, d_stride, nsb, fs);
            }
        }
    }
}

#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni",
    target_feature = "bmi2"
))]
#[inline(always)]
unsafe fn dot_tile_pos_impl<D: IqDec, const TWO_ROW: bool>(
    data: &[u8],
    stride: usize,
    xp: &[PosQ8Block],
    scale: f32,
    dst: &mut [f32],
) {
    unsafe {
        let fs = D::FIN * scale;
        let qs_stride = std::mem::size_of::<PosQ8Block>();
        let d_stride = std::mem::size_of::<PosQ8Block>() / std::mem::size_of::<f32>();
        let qs_base = xp[0].qs.as_ptr();
        let d_base = &xp[0].d as *const f32;
        let nsb = xp.len();
        if TWO_ROW {
            let mut chunks = dst.chunks_exact_mut(2);
            let mut w = data;
            for g in &mut chunks {
                let (two, rest) = w.split_at(2 * stride);
                g.copy_from_slice(&dot2_iq_blocks::<D, true>(
                    two, stride, qs_stride, qs_base, d_base, d_stride, nsb, fs,
                ));
                w = rest;
            }
            for (v, row) in chunks.into_remainder().iter_mut().zip(w.chunks_exact(stride)) {
                *v = dot1_iq_blocks::<D, true>(row, qs_stride, qs_base, d_base, d_stride, nsb, fs);
            }
        } else {
            for (v, row) in dst.iter_mut().zip(data.chunks_exact(stride)) {
                *v = dot1_iq_blocks::<D, true>(row, qs_stride, qs_base, d_base, d_stride, nsb, fs);
            }
        }
    }
}

#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni",
    target_feature = "bmi2"
))]
unsafe fn decode_tile_q8k(
    ty: GgmlType,
    data: &[u8],
    stride: usize,
    xq: &[Q8K],
    scale: f32,
    dst: &mut [f32],
) {
    unsafe {
        match ty {
            GgmlType::IQ3XXS => dot_tile_q8k_impl::<DecIq3Xxs, false>(data, stride, xq, scale, dst),
            GgmlType::IQ2XXS => dot_tile_q8k_impl::<DecIq2Xxs, false>(data, stride, xq, scale, dst),
            GgmlType::IQ2XS => dot_tile_q8k_impl::<DecIq2Xs, false>(data, stride, xq, scale, dst),
            GgmlType::MXFP4 => {
                for (v, row) in dst.iter_mut().zip(data.chunks_exact(stride)) {
                    *v = avx2::dot_mxfp4(row, xq) * scale;
                }
            }
            _ => unreachable!("unsupported quant type {:?}", ty),
        }
    }
}

#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni",
    target_feature = "bmi2"
))]
#[inline(always)]
unsafe fn dot_iq_horiz_n<D: IqDec, const N: usize, const ALIGNED: bool>(
    data: &[u8],
    stride: usize,
    qs_stride: usize,
    qs_bases: [*const i8; N],
    d_bases: [*const f32; N],
    d_stride: usize,
    nsb: usize,
    scale: f32,
    out: &mut [f32],
    rows: usize,
) {
    unsafe {
        let zero = _mm512_setzero_si512();
        let fs = D::FIN * scale;
        let out_ptr = out.as_mut_ptr();
        for (r, row) in data.chunks_exact(stride).enumerate() {
            let mut acc = [_mm256_setzero_ps(); N];
            let mut bp = row.as_ptr();
            for i in 0..nsb {
                let b = std::slice::from_raw_parts(bp, D::BB);
                let mut sumi = [zero; N];
                for ib in (0..8).step_by(2) {
                    let (grid, m, ls, _, _) = D::dec_pair(b, ib);
                    for u in 0..N {
                        let qp = qs_bases[u].add(i * qs_stride + 32 * ib);
                        let q = if ALIGNED {
                            _mm512_load_si512(qp.cast())
                        } else {
                            _mm512_loadu_si512(qp.cast())
                        };
                        let qn = _mm512_mask_sub_epi8(q, m, zero, q);
                        let p = _mm512_dpbusd_epi32(zero, grid, qn);
                        sumi[u] = _mm512_add_epi32(sumi[u], _mm512_mullo_epi32(p, ls));
                    }
                }
                #[cfg(target_feature = "f16c")]
                let wd = {
                    let h = i16::from_le_bytes([*b.get_unchecked(0), *b.get_unchecked(1)]);
                    _mm256_cvtph_ps(_mm_set1_epi16(h))
                };
                #[cfg(not(target_feature = "f16c"))]
                let wd = _mm256_set1_ps(d16_fast(b));
                for u in 0..N {
                    let xd = *d_bases[u].add(i * d_stride);
                    let sc = _mm256_mul_ps(wd, _mm256_set1_ps(xd));
                    acc[u] = _mm256_fmadd_ps(sc, _mm256_cvtepi32_ps(fold512(sumi[u])), acc[u]);
                }
                bp = bp.add(D::BB);
            }
            for u in 0..N {
                *out_ptr.add(u * rows + r) = hsum256(acc[u]) * fs;
            }
        }
    }
}

#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni",
    target_feature = "bmi2"
))]
unsafe fn decode_tile_q8k_horiz(
    ty: GgmlType,
    data: &[u8],
    stride: usize,
    xs: &[&[Q8K]],
    scale: f32,
    out: &mut [f32],
    rows: usize,
) {
    let qs_stride = std::mem::size_of::<Q8K>();
    let d_stride = std::mem::size_of::<Q8K>() / std::mem::size_of::<f32>();
    let nsb = xs[0].len();
    macro_rules! dispatch_n {
        ($D:ty) => {{
            macro_rules! go {
                ($n:expr) => {{
                    let mut qs = [std::ptr::null::<i8>(); $n];
                    let mut ds = [std::ptr::null::<f32>(); $n];
                    for u in 0..$n {
                        qs[u] = xs[u][0].qs.as_ptr();
                        ds[u] = &xs[u][0].d as *const f32;
                    }
                    dot_iq_horiz_n::<$D, $n, false>(data, stride, qs_stride, qs, ds, d_stride, nsb, scale, out, rows);
                }};
            }
            match xs.len() {
                1 => go!(1),
                2 => go!(2),
                3 => go!(3),
                4 => go!(4),
                5 => go!(5),
                6 => go!(6),
                7 => go!(7),
                8 => go!(8),
                _ => unreachable!(),
            }
        }};
    }
    unsafe {
        match ty {
            GgmlType::IQ3XXS => dispatch_n!(DecIq3Xxs),
            GgmlType::IQ2XXS => dispatch_n!(DecIq2Xxs),
            GgmlType::IQ2XS => dispatch_n!(DecIq2Xs),
            GgmlType::MXFP4 => {
                for (u, x) in xs.iter().enumerate() {
                    for (r, row) in data.chunks_exact(stride).enumerate() {
                        out[u * rows + r] = avx2::dot_mxfp4(row, x) * scale;
                    }
                }
            }
            _ => unreachable!("unsupported quant type {:?}", ty),
        }
    }
}

#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni",
    target_feature = "bmi2"
))]
unsafe fn decode_tile_pos_horiz(
    ty: GgmlType,
    data: &[u8],
    stride: usize,
    xs: &[&[PosQ8Block]],
    scale: f32,
    out: &mut [f32],
    rows: usize,
) {
    let qs_stride = std::mem::size_of::<PosQ8Block>();
    let d_stride = std::mem::size_of::<PosQ8Block>() / std::mem::size_of::<f32>();
    let nsb = xs[0].len();
    macro_rules! dispatch_n {
        ($D:ty) => {{
            macro_rules! go {
                ($n:expr) => {{
                    let mut qs = [std::ptr::null::<i8>(); $n];
                    let mut ds = [std::ptr::null::<f32>(); $n];
                    for u in 0..$n {
                        qs[u] = xs[u][0].qs.as_ptr();
                        ds[u] = &xs[u][0].d as *const f32;
                    }
                    dot_iq_horiz_n::<$D, $n, true>(data, stride, qs_stride, qs, ds, d_stride, nsb, scale, out, rows);
                }};
            }
            match xs.len() {
                1 => go!(1),
                2 => go!(2),
                3 => go!(3),
                4 => go!(4),
                5 => go!(5),
                6 => go!(6),
                7 => go!(7),
                8 => go!(8),
                _ => unreachable!(),
            }
        }};
    }
    unsafe {
        match ty {
            GgmlType::IQ3XXS => dispatch_n!(DecIq3Xxs),
            GgmlType::IQ2XXS => dispatch_n!(DecIq2Xxs),
            GgmlType::IQ2XS => dispatch_n!(DecIq2Xs),
            _ => unreachable!("unsupported pos decode type {:?}", ty),
        }
    }
}

#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni",
    target_feature = "bmi2"
))]
unsafe fn decode_tile_pos(
    ty: GgmlType,
    data: &[u8],
    stride: usize,
    xp: &[PosQ8Block],
    scale: f32,
    dst: &mut [f32],
) {
    unsafe {
        match ty {
            GgmlType::IQ3XXS => dot_tile_pos_impl::<DecIq3Xxs, false>(data, stride, xp, scale, dst),
            GgmlType::IQ2XXS => dot_tile_pos_impl::<DecIq2Xxs, false>(data, stride, xp, scale, dst),
            GgmlType::IQ2XS => dot_tile_pos_impl::<DecIq2Xs, false>(data, stride, xp, scale, dst),
            _ => unreachable!("unsupported pos decode type {:?}", ty),
        }
    }
}

/// Fused single-token decode across a set of routed experts for any combination of
/// `MXFP4`, `IQ3_XXS`, `IQ2_XS`, and `IQ2_XXS`.
pub(crate) fn decode_experts_any(
    up_ty: GgmlType,
    down_ty: GgmlType,
    x: &[f32],
    ff: usize,
    weights: &[(&[u8], f32, &[u8], f32)],
) -> Option<Vec<f32>> {
    if up_ty == GgmlType::MXFP4 && down_ty == GgmlType::MXFP4 {
        return mxfp4::decode_experts(x, ff, weights);
    }
    #[cfg(not(all(
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vnni",
        target_feature = "bmi2"
    )))]
    {
        let _ = (up_ty, down_ty, x, ff, weights);
        return None;
    }
    #[cfg(all(
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vnni",
        target_feature = "bmi2"
    ))]
    {
        let lat = x.len();
        if !supports_fused(up_ty)
            || !supports_fused(down_ty)
            || lat == 0
            || ff == 0
            || lat % 256 != 0
            || ff % 256 != 0
            || std::env::var_os("STRATA_SCALAR").is_some()
            || std::env::var_os("STRATA_CPU_REF").is_some()
        {
            return None;
        }
        if (up_ty == GgmlType::MXFP4 || down_ty == GgmlType::MXFP4) && !avx2::has_avx512_tq() {
            return None;
        }
        let up_stride = up_ty.row_bytes(lat as u64);
        let down_stride = down_ty.row_bytes(ff as u64);
        if weights
            .iter()
            .any(|&(u, _, d, _)| u.len() != ff * up_stride || d.len() != lat * down_stride)
        {
            return None;
        }
        enum UpInput {
            Mxfp4(Packed),
            Q8(Vec<Q8K>),
        }
        let input = if up_ty == GgmlType::MXFP4 {
            UpInput::Mxfp4(pack_rows(x))
        } else {
            UpInput::Q8(quantize_q8k(x))
        };
        let mut out = vec![0.0f32; weights.len() * lat];
        out.par_chunks_exact_mut(lat)
            .zip(weights)
            .for_each(|(y, &(up, us, down, ds))| {
                if down_ty == GgmlType::MXFP4 {
                    let blocks: Vec<Q8K> = up
                        .par_chunks_exact(256 * up_stride)
                        .map(|w| {
                            let mut a = [0.0f32; 256];
                            match &input {
                                UpInput::Mxfp4(p) => unsafe {
                                    decode_tile(w, up_stride, p, us, &mut a);
                                },
                                UpInput::Q8(q) => unsafe {
                                    decode_tile_q8k(up_ty, w, up_stride, q, us, &mut a);
                                },
                            }
                            activate_slice(&mut a);
                            let mut block = quantize_q8k_block(&a);
                            pack_block(&mut block);
                            block
                        })
                        .collect();
                    let hidden = Packed(blocks);
                    y.par_chunks_exact_mut(32)
                        .zip(down.par_chunks_exact(32 * down_stride))
                        .for_each(|(dst, w)| unsafe {
                            decode_tile(w, down_stride, &hidden, ds, dst);
                        });
                } else {
                    let n_blk = ff / 256;
                    if n_blk <= 16 {
                        let mut hidden = [PosQ8Block { qs: [0; 256], d: 0.0 }; 16];
                        hidden[..n_blk]
                            .par_iter_mut()
                            .zip(up.par_chunks_exact(256 * up_stride))
                            .for_each(|(dst_blk, w)| {
                                let mut a = [0.0f32; 256];
                                match &input {
                                    UpInput::Mxfp4(p) => unsafe {
                                        decode_tile(w, up_stride, p, us, &mut a);
                                    },
                                    UpInput::Q8(q) => unsafe {
                                        decode_tile_q8k(up_ty, w, up_stride, q, us, &mut a);
                                    },
                                }
                                activate_slice(&mut a);
                                *dst_blk = unsafe { quantize_pos_i8_256(&a) };
                            });
                        let hslice = &hidden[..n_blk];
                        y.par_chunks_exact_mut(32)
                            .zip(down.par_chunks_exact(32 * down_stride))
                            .for_each(|(dst, w)| unsafe {
                                decode_tile_pos(down_ty, w, down_stride, hslice, ds, dst);
                            });
                    } else {
                        let hidden: Vec<PosQ8Block> = up
                            .par_chunks_exact(256 * up_stride)
                            .map(|w| {
                                let mut a = [0.0f32; 256];
                                match &input {
                                    UpInput::Mxfp4(p) => unsafe {
                                        decode_tile(w, up_stride, p, us, &mut a);
                                    },
                                    UpInput::Q8(q) => unsafe {
                                        decode_tile_q8k(up_ty, w, up_stride, q, us, &mut a);
                                    },
                                }
                                activate_slice(&mut a);
                                unsafe { quantize_pos_i8_256(&a) }
                            })
                            .collect();
                        y.par_chunks_exact_mut(32)
                            .zip(down.par_chunks_exact(32 * down_stride))
                            .for_each(|(dst, w)| unsafe {
                                decode_tile_pos(down_ty, w, down_stride, &hidden, ds, dst);
                            });
                    }
                }
            });
        Some(out)
    }
}

#[cfg(all(
    test,
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni",
    target_feature = "bmi2"
))]
mod tests {
    use super::*;

    fn make_weights(ty: GgmlType, rows: usize, cols: usize, seed0: u64) -> Vec<u8> {
        let stride = ty.row_bytes(cols as u64);
        let bb = ty.block_bytes();
        let mut data = vec![0u8; rows * stride];
        let mut s = seed0;
        for b in data.chunks_exact_mut(bb) {
            for v in b.iter_mut() {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *v = (s >> 32) as u8;
            }
            match ty {
                GgmlType::MXFP4 => b[0] = 116 + ((s >> 40) % 10) as u8,
                GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ3XXS => {
                    let d = half::f16::from_f32(0.002 + ((s >> 40) % 7) as f32 * 0.0005);
                    b[0..2].copy_from_slice(&d.to_le_bytes());
                }
                _ => {}
            }
        }
        data
    }

    fn exact_expert(
        up_ty: GgmlType,
        up: &[u8],
        us: f32,
        down_ty: GgmlType,
        down: &[u8],
        ds: f32,
        lat: usize,
        ff: usize,
        xs: &[Vec<f32>],
    ) -> Vec<f32> {
        let up_stride = up_ty.row_bytes(lat as u64);
        let down_stride = down_ty.row_bytes(ff as u64);
        let mut up_f = vec![0f32; ff * lat];
        for r in 0..ff {
            crate::quant::dequant_row(up_ty, &up[r * up_stride..(r + 1) * up_stride], &mut up_f[r * lat..(r + 1) * lat]);
        }
        let mut down_f = vec![0f32; lat * ff];
        for r in 0..lat {
            crate::quant::dequant_row(down_ty, &down[r * down_stride..(r + 1) * down_stride], &mut down_f[r * ff..(r + 1) * ff]);
        }
        let mut out = vec![0f32; xs.len() * lat];
        for (t, x) in xs.iter().enumerate() {
            let mut a = vec![0f32; ff];
            for r in 0..ff {
                let s: f32 = up_f[r * lat..(r + 1) * lat].iter().zip(x).map(|(w, v)| w * v).sum();
                let v = s * us;
                a[r] = if v > 0.0 { (16.0 * (v / 16.0).tanh()).powi(2) } else { 0.0 };
            }
            for r in 0..lat {
                let s: f32 = down_f[r * ff..(r + 1) * ff].iter().zip(&a).map(|(w, v)| w * v).sum();
                out[t * lat + r] = s * ds;
            }
        }
        out
    }

    fn rms_rel(a: &[f32], b: &[f32]) -> f32 {
        let err: f32 = a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum();
        let norm: f32 = b.iter().map(|x| x * x).sum();
        (err / norm.max(1e-12)).sqrt()
    }

    #[test]
    fn fused_iq_prefill_and_decode_match_exact() {
        let (lat, ff) = (256, 512);
        let xs: Vec<Vec<f32>> = (0..35)
            .map(|t| (0..lat).map(|j| ((j * 3 + 7 * t) as f32 * 0.17).sin() * 2.5).collect())
            .collect();
        let xq: Vec<Vec<Q8K>> = xs.iter().map(|x| quantize_q8k(x)).collect();
        let refs: Vec<&[Q8K]> = xq.iter().map(Vec::as_slice).collect();
        let pairs = [
            (GgmlType::MXFP4, GgmlType::IQ2XS),
            (GgmlType::MXFP4, GgmlType::IQ2XXS),
            (GgmlType::MXFP4, GgmlType::IQ3XXS),
            (GgmlType::IQ3XXS, GgmlType::IQ2XS),
            (GgmlType::IQ3XXS, GgmlType::IQ2XXS),
            (GgmlType::IQ2XS, GgmlType::IQ2XS),
            (GgmlType::IQ2XXS, GgmlType::IQ3XXS),
        ];
        let mut scratch = ExpertScratch::new(lat, ff);
        for (idx, &(up_ty, down_ty)) in pairs.iter().enumerate() {
            let up = make_weights(up_ty, ff, lat, 101 + idx as u64 * 17);
            let down = make_weights(down_ty, lat, ff, 907 + idx as u64 * 31);
            let exact = exact_expert(up_ty, &up, 0.85, down_ty, &down, 1.15, lat, ff, &xs);
            for n in [1, 2, 3, 5, 8, 9, 15, 16, 17, 32, 35] {
                let mut got = vec![0f32; n * lat];
                run_expert_fused_any(
                    up_ty, &up, 0.85, down_ty, &down, 1.15, lat, ff, &refs[..n], &mut scratch, &mut got,
                );
                let rel = rms_rel(&got, &exact[..n * lat]);
                assert!(
                    rel < 0.015,
                    "prefill ({up_ty:?},{down_ty:?}) n={n}: rel RMS = {rel}"
                );
            }
            let dec = decode_experts_any(
                up_ty,
                down_ty,
                &xs[0],
                ff,
                &[(&up, 0.85, &down, 1.15), (&up, 0.85, &down, 1.15)],
            )
            .expect("decode_experts_any");
            let rel0 = rms_rel(&dec[..lat], &exact[..lat]);
            let rel1 = rms_rel(&dec[lat..], &exact[..lat]);
            assert!(rel0 < 0.015 && rel1 < 0.015, "decode ({up_ty:?},{down_ty:?}): rel={rel0}/{rel1}");
        }
    }

    #[test]
    fn decode_tile_q8k_matches_avx2_z() {
        let cols = 768;
        let rows = 36;
        let x: Vec<f32> = (0..cols).map(|i| ((i * 11) as f32 * 0.13).cos() * 3.0).collect();
        let xq = quantize_q8k(&x);
        for ty in [GgmlType::IQ2XXS, GgmlType::IQ2XS, GgmlType::IQ3XXS] {
            let w = make_weights(ty, rows, cols, 777);
            let stride = ty.row_bytes(cols as u64);
            let mut got = vec![0f32; rows];
            unsafe { decode_tile_q8k(ty, &w, stride, &xq, 0.75, &mut got) };
            let dot = crate::cpu_moe::int_dot(ty).unwrap();
            for (r, &g) in got.iter().enumerate() {
                let want = dot(&w[r * stride..(r + 1) * stride], &xq) * 0.75;
                assert!((g - want).abs() <= 1e-4 * want.abs().max(1.0), "{ty:?} r={r}: got={g} want={want}");
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_iq_kernels() {
        use std::time::Instant;
        let (lat, ff) = (768, 4096);
        let x: Vec<f32> = (0..lat).map(|i| ((i * 7) as f32 * 0.13).sin()).collect();
        let xq = quantize_q8k(&x);
        let a_f: Vec<f32> = (0..ff).map(|i| ((i * 3) as f32 * 0.11).sin().abs()).collect();
        let aq = quantize_q8k(&a_f);
        let ap: Vec<PosQ8Block> = a_f.chunks_exact(256).map(|c| unsafe { quantize_pos_i8_256(c.try_into().unwrap()) }).collect();

        // Compare 1-row vs 2-row monomorphized pos decode vs avx2::z
        macro_rules! bench_ty {
            ($ty:expr, $D:ty) => {{
                let w = make_weights($ty, lat, ff, 42);
                let stride = $ty.row_bytes(ff as u64);
                let dot1 = crate::cpu_moe::int_dot($ty).unwrap();
                let mut out = vec![0f32; lat];
                let iters = 300;
                let qs_stride = std::mem::size_of::<PosQ8Block>();
                let d_stride = qs_stride / std::mem::size_of::<f32>();
                let qs_base = ap[0].qs.as_ptr();
                let d_base = &ap[0].d as *const f32;
                let nsb = ap.len();
                let t0 = Instant::now();
                for _ in 0..iters {
                    for (o, r) in out.iter_mut().zip(w.chunks_exact(stride)) { *o = dot1(r, &aq); }
                }
                let ms_old = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
                let t1 = Instant::now();
                for _ in 0..iters {
                    for (o, r) in out.iter_mut().zip(w.chunks_exact(stride)) {
                        *o = unsafe { dot1_iq_blocks::<$D, true>(r, qs_stride, qs_base, d_base, d_stride, nsb, <$D>::FIN) };
                    }
                }
                let ms_r1 = t1.elapsed().as_secs_f64() * 1e3 / iters as f64;
                let t2 = Instant::now();
                for _ in 0..iters {
                    for (g, r) in out.chunks_exact_mut(2).zip(w.chunks_exact(2 * stride)) {
                        g.copy_from_slice(&unsafe { dot2_iq_blocks::<$D, true>(r, stride, qs_stride, qs_base, d_base, d_stride, nsb, <$D>::FIN) });
                    }
                }
                let ms_r2 = t2.elapsed().as_secs_f64() * 1e3 / iters as f64;
                eprintln!(
                    "1-thread down {:?}: avx2::z={ms_old:.3}ms  R1={ms_r1:.3}ms ({:.2}x)  R2={ms_r2:.3}ms ({:.2}x)",
                    $ty, ms_old / ms_r1, ms_old / ms_r2
                );
            }};
        }
        bench_ty!(GgmlType::IQ2XXS, DecIq2Xxs);
        bench_ty!(GgmlType::IQ2XS, DecIq2Xs);
        bench_ty!(GgmlType::IQ3XXS, DecIq3Xxs);

        // Multi-thread fused decode (7 experts)
        for (up_ty, down_ty) in [
            (GgmlType::MXFP4, GgmlType::MXFP4),
            (GgmlType::MXFP4, GgmlType::IQ2XS),
            (GgmlType::MXFP4, GgmlType::IQ2XXS),
            (GgmlType::MXFP4, GgmlType::IQ3XXS),
            (GgmlType::IQ3XXS, GgmlType::IQ2XS),
            (GgmlType::IQ3XXS, GgmlType::IQ2XXS),
        ] {
            let ups: Vec<_> = (0..7).map(|i| make_weights(up_ty, ff, lat, 100 + i)).collect();
            let downs: Vec<_> = (0..7).map(|i| make_weights(down_ty, lat, ff, 200 + i)).collect();
            let specs: Vec<_> = ups.iter().zip(&downs).map(|(u, d)| (u.as_slice(), 1.0f32, d.as_slice(), 1.0f32)).collect();
            let _ = decode_experts_any(up_ty, down_ty, &x, ff, &specs);
            let iters = 150;
            let t0 = Instant::now();
            for _ in 0..iters {
                let _ = decode_experts_any(up_ty, down_ty, &x, ff, &specs);
            }
            let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            eprintln!("decode_experts_any 7 exps ({up_ty:?}, {down_ty:?}): {us:.1} us/layer -> 28 layers = {:.2} ms", us * 28.0 / 1000.0);
        }

        // Single-thread fused prefill (64 tokens, 1 expert)
        let xqs: Vec<&[Q8K]> = vec![xq.as_slice(); 64];
        let mut scratch = ExpertScratch::new(lat, ff);
        let mut out = vec![0f32; 64 * lat];
        for (up_ty, down_ty) in [
            (GgmlType::MXFP4, GgmlType::MXFP4),
            (GgmlType::MXFP4, GgmlType::IQ2XS),
            (GgmlType::MXFP4, GgmlType::IQ2XXS),
            (GgmlType::MXFP4, GgmlType::IQ3XXS),
            (GgmlType::IQ3XXS, GgmlType::IQ2XS),
        ] {
            let up = make_weights(up_ty, ff, lat, 300);
            let down = make_weights(down_ty, lat, ff, 400);
            for &ntok in &[2usize, 4, 6, 8, 10, 12, 16, 32] {
                run_expert_fused_any(up_ty, &up, 1.0, down_ty, &down, 1.0, lat, ff, &xqs[..ntok], &mut scratch, &mut out[..ntok * lat]);
                let iters = 40;
                let t0 = Instant::now();
                for _ in 0..iters {
                    run_expert_fused_any(up_ty, &up, 1.0, down_ty, &down, 1.0, lat, ff, &xqs[..ntok], &mut scratch, &mut out[..ntok * lat]);
                }
                let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
                eprint!(" n={ntok}:{us:.0}us");
            }
            eprintln!("  ({up_ty:?}, {down_ty:?}) 1-thread hot");
        }

        // Cold-DRAM 16-thread fused prefill (256 distinct experts = ~600 MiB)
        let pool = rayon::ThreadPoolBuilder::new().num_threads(16).build().unwrap();
        let n_exp = 256usize;
        for (up_ty, down_ty) in [
            (GgmlType::MXFP4, GgmlType::IQ2XS),
            (GgmlType::MXFP4, GgmlType::IQ3XXS),
            (GgmlType::IQ3XXS, GgmlType::IQ2XS),
        ] {
            let up_sz = ff * up_ty.row_bytes(lat as u64);
            let dn_sz = lat * down_ty.row_bytes(ff as u64);
            let mut ups = vec![0x55u8; n_exp * up_sz];
            let mut dns = vec![0x55u8; n_exp * dn_sz];
            // Touch pages
            for i in (0..ups.len()).step_by(4096) { ups[i] = 120; }
            for i in (0..dns.len()).step_by(4096) { dns[i] = 120; }
            let total_gib = (ups.len() + dns.len()) as f64 / (1024.0 * 1024.0 * 1024.0);
            for &ntok in &[4usize, 8, 10, 12, 16] {
                let t0 = Instant::now();
                pool.install(|| {
                    (0..n_exp).into_par_iter().for_each_init(
                        || (ExpertScratch::new(lat, ff), vec![0f32; ntok * lat]),
                        |(sc, o), e| {
                            let u = &ups[e * up_sz..(e + 1) * up_sz];
                            let d = &dns[e * dn_sz..(e + 1) * dn_sz];
                            run_expert_fused_any(up_ty, u, 1.0, down_ty, d, 1.0, lat, ff, &xqs[..ntok], sc, o);
                        },
                    );
                });
                let dt = t0.elapsed().as_secs_f64();
                eprint!(" n={ntok}:{:.1}ms({:.1}GiB/s)", dt * 1e3, total_gib / dt);
            }
            eprintln!("  ({up_ty:?}, {down_ty:?}) 16t cold ({total_gib:.2}GiB)");
        }
    }
}
