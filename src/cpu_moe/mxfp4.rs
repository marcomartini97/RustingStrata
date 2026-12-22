//! MXFP4 prefill and decode host kernels.
//! Prefill fuses up-projection, soft-capped squared ReLU, unsigned activation quantization and
//! down-projection in one pass over each weight matrix; `rows()` transposes single/small-batch
//! activations for AVX-512 VBMI+VNNI decode (4 output rows per activation).
use super::{Q8K, avx2, quantize_q8k};
use rayon::prelude::*;
use std::arch::x86_64::*;

#[cfg(any(
    test,
    not(all(
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vnni"
    ))
))]
#[repr(C, align(64))]
struct Block<const T: usize> {
    // Eight runs of four activation bytes per token, in VNNI lane order.
    q: [[[i8; 4]; T]; 8],
    bias: [i32; T],
    scale: [f32; T],
}

#[cfg(any(
    test,
    not(all(
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vnni"
    ))
))]
fn pack<const T: usize>(inputs: &[&[Q8K]], blocks: usize) -> Vec<Block<T>> {
    (0..blocks)
        .map(|i| {
            let mut b = Block {
                q: [[[0; 4]; T]; 8],
                bias: [0; T],
                scale: [0.; T],
            };
            for (u, input) in inputs.iter().enumerate() {
                let x = &input[i / 8];
                let j = i % 8;
                for k in 0..8 {
                    let p = j * 32 + k * 4;
                    b.q[k][u].copy_from_slice(&x.qs[p..p + 4]);
                }
                // dpbusd takes unsigned weights. Shift the table by 12, then undo the shift exactly.
                b.bias[u] = -12 * (x.bs[2 * j] as i32 + x.bs[2 * j + 1] as i32);
                b.scale[u] = x.d;
            }
            b
        })
        .collect()
}

const SCALES: [f32; 256] = {
    let mut scales = [0.; 256];
    let mut i = 0;
    while i < 256 {
        scales[i] = crate::quant::mxfp4_scale(i as u8);
        i += 1;
    }
    scales
};

#[cfg(any(
    test,
    not(all(
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vnni"
    ))
))]
pub(crate) const TILE: usize = if cfg!(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni"
)) {
    16
} else {
    8
};

#[cfg(any(
    test,
    not(all(
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vnni"
    ))
))]
#[inline(always)]
fn dot8(row: &[u8], x: &[Block<8>]) -> [f32; 8] {
    unsafe {
        let lut = _mm256_add_epi8(
            _mm256_set1_epi8(12),
            _mm256_broadcastsi128_si256(_mm_loadu_si128(crate::quant::KVALUES_FP4.as_ptr().cast())),
        );
        let mut acc = _mm256_setzero_ps();
        for (w, b) in row.chunks_exact(17).zip(x) {
            let packed = _mm256_broadcastsi128_si256(_mm_loadu_si128(w[1..].as_ptr().cast()));
            let mut d = [
                _mm256_load_si256(b.bias.as_ptr().cast()),
                _mm256_setzero_si256(),
            ];
            for (half, bits) in [packed, _mm256_srli_epi16::<4>(packed)]
                .into_iter()
                .enumerate()
            {
                let v = _mm256_shuffle_epi8(lut, _mm256_and_si256(bits, _mm256_set1_epi8(15)));
                let words = [
                    _mm256_shuffle_epi32::<0>(v),
                    _mm256_shuffle_epi32::<85>(v),
                    _mm256_shuffle_epi32::<170>(v),
                    _mm256_shuffle_epi32::<255>(v),
                ];
                for (j, a) in words.into_iter().enumerate() {
                    let q = _mm256_load_si256(b.q[4 * half + j].as_ptr().cast());
                    #[cfg(all(target_feature = "avx512vl", target_feature = "avx512vnni"))]
                    {
                        d[half] = _mm256_dpbusd_epi32(d[half], a, q);
                    }
                    #[cfg(not(all(target_feature = "avx512vl", target_feature = "avx512vnni")))]
                    {
                        d[half] = _mm256_add_epi32(
                            d[half],
                            _mm256_madd_epi16(_mm256_maddubs_epi16(a, q), _mm256_set1_epi16(1)),
                        );
                    }
                }
            }
            let scale = _mm256_set1_ps(SCALES[w[0] as usize]);
            let value = _mm256_mul_ps(scale, _mm256_cvtepi32_ps(_mm256_add_epi32(d[0], d[1])));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(value, _mm256_load_ps(b.scale.as_ptr())));
        }
        std::mem::transmute(acc)
    }
}

#[cfg(all(
    test,
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni"
))]
#[inline(always)]
fn dot16<const R: usize>(rows: &[u8], stride: usize, x: &[Block<16>]) -> [[f32; 16]; R] {
    unsafe {
        let lut = _mm512_add_epi8(
            _mm512_set1_epi8(12),
            _mm512_broadcast_i32x4(_mm_loadu_si128(crate::quant::KVALUES_FP4.as_ptr().cast())),
        );
        assert_eq!(rows.len(), R * stride);
        assert!(x.len() <= stride / 17);
        let mut sums = [_mm512_setzero_ps(); R];
        for (i, b) in x.iter().enumerate() {
            // The input holds R full rows of stride bytes and at least x.len() blocks per row.
            let ws = rows.as_ptr().add(17 * i);
            for (r, acc) in sums.iter_mut().enumerate() {
                let w = std::slice::from_raw_parts(ws.add(r * stride), 17);
                let packed = _mm512_broadcast_i32x4(_mm_loadu_si128(w[1..].as_ptr().cast()));
                let mut d = [
                    _mm512_load_si512(b.bias.as_ptr().cast()),
                    _mm512_setzero_si512(),
                ];
                for (half, bits) in [packed, _mm512_srli_epi16::<4>(packed)]
                    .into_iter()
                    .enumerate()
                {
                    let v = _mm512_shuffle_epi8(lut, _mm512_and_si512(bits, _mm512_set1_epi8(15)));
                    let words = [
                        _mm512_shuffle_epi32::<0>(v),
                        _mm512_shuffle_epi32::<85>(v),
                        _mm512_shuffle_epi32::<170>(v),
                        _mm512_shuffle_epi32::<255>(v),
                    ];
                    for (j, a) in words.into_iter().enumerate() {
                        let q = _mm512_load_si512(b.q[4 * half + j].as_ptr().cast());
                        d[half] = _mm512_dpbusd_epi32(d[half], a, q);
                    }
                }
                let scale = _mm512_set1_ps(SCALES[w[0] as usize]);
                let value = _mm512_mul_ps(scale, _mm512_cvtepi32_ps(_mm512_add_epi32(d[0], d[1])));
                *acc = _mm512_add_ps(*acc, _mm512_mul_ps(value, _mm512_load_ps(b.scale.as_ptr())));
            }
        }
        sums.map(|v| std::mem::transmute(v))
    }
}

/// Project a run of tokens through one expert, returning token-major rows.
#[cfg(any(
    test,
    not(all(
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vnni"
    ))
))]
pub(crate) fn project(data: &[u8], rows: usize, scale: f32, inputs: &[&[Q8K]], out: &mut [f32]) {
    let stride = data.len() / rows;
    for (xs, dst) in inputs.chunks(TILE).zip(out.chunks_mut(rows * TILE)) {
        #[cfg(all(
            test,
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vnni"
        ))]
        if xs.len() > 8 {
            let blocks = pack(xs, stride / 17);
            // The down projection's activation tile exceeds L1. Share it across two output rows.
            if stride >= 1024 && rows % 2 == 0 {
                for (r, w) in data.chunks_exact(2 * stride).enumerate() {
                    let [a, b] = dot16(w, stride, &blocks);
                    for u in 0..xs.len() {
                        dst[u * rows + 2 * r] = a[u] * scale;
                        dst[u * rows + 2 * r + 1] = b[u] * scale;
                    }
                }
            } else {
                for (r, w) in data.chunks_exact(stride).enumerate() {
                    let [d] = dot16(w, stride, &blocks);
                    for u in 0..xs.len() {
                        dst[u * rows + r] = d[u] * scale;
                    }
                }
            }
            continue;
        }
        if xs.len() <= 2 {
            for (x, y) in xs.iter().zip(dst.chunks_exact_mut(rows)) {
                for (w, o) in data.chunks_exact(stride).zip(y) {
                    *o = avx2::dot_mxfp4(w, x) * scale;
                }
            }
        } else {
            let blocks = pack(xs, stride / 17);
            for (r, w) in data.chunks_exact(stride).enumerate() {
                let d = dot8(w, &blocks);
                for u in 0..xs.len() {
                    dst[u * rows + r] = d[u] * scale;
                }
            }
        }
    }
}

#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni"
))]
pub(crate) const MAX_FUSED: usize = 128;

#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni"
))]
pub(super) const MAX_HORIZ: usize = 8;

#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni"
))]
#[repr(C, align(64))]
#[derive(Clone)]
pub(super) struct Group16U {
    pub(super) q: [[[[u8; 4]; 16]; 8]; 8],
    pub(super) scale: [f32; 16],
}

#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni"
))]
pub(crate) struct ExpertScratch {
    pub(super) up_tiles: Vec<Vec<Group16U>>,
    pub(super) down_tiles: Vec<Vec<Group16U>>,
    pub(super) strip: Vec<[[f32; 16]; 256]>,
    pub(super) small: Vec<f32>,
}

#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni"
))]
impl ExpertScratch {
    pub(crate) fn new(lat: usize, ff: usize) -> Self {
        let max_tiles = MAX_FUSED / 16;
        let zero_grp = Group16U {
            q: [[[[0; 4]; 16]; 8]; 8],
            scale: [0.; 16],
        };
        Self {
            up_tiles: vec![vec![zero_grp.clone(); lat / 256]; max_tiles],
            down_tiles: vec![vec![zero_grp; ff / 256]; max_tiles],
            strip: vec![[[0.; 16]; 256]; max_tiles],
            small: vec![0.; MAX_HORIZ * ff],
        }
    }
}

/// Fast AVX-512 soft-capped squared ReLU: `x > 0 ? (16 * tanh(x / 16))^2 : 0`.
/// Max relative error vs libm `tanh` is < 2e-6 across all finite inputs.
#[cfg(target_feature = "avx512f")]
#[inline(always)]
pub(super) unsafe fn activate16(x: __m512) -> __m512 {
    unsafe {
        let zero = _mm512_setzero_ps();
        let pos = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(x, zero);
        // Clamp z = -2 * (x / 16) = -0.125 * x into [-18, 0] (tanh(9) == 1.0 in f32).
        let z = _mm512_max_ps(
            _mm512_mul_ps(x, _mm512_set1_ps(-0.125)),
            _mm512_set1_ps(-18.0),
        );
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
        let e = _mm512_mul_ps(p, pow2);
        let one = _mm512_set1_ps(1.0);
        let num = _mm512_sub_ps(one, e);
        let den = _mm512_add_ps(one, e);
        let r0 = _mm512_rcp14_ps(den);
        let inv = _mm512_mul_ps(r0, _mm512_fnmadd_ps(den, r0, _mm512_set1_ps(2.0)));
        let a = _mm512_mul_ps(_mm512_set1_ps(16.0), _mm512_mul_ps(num, inv));
        _mm512_maskz_mov_ps(pos, _mm512_mul_ps(a, a))
    }
}

pub(crate) fn activate_slice(x: &mut [f32]) {
    #[cfg(target_feature = "avx512f")]
    {
        let mut chunks = x.chunks_exact_mut(16);
        for c in &mut chunks {
            unsafe {
                let v = _mm512_loadu_ps(c.as_ptr());
                _mm512_storeu_ps(c.as_mut_ptr(), activate16(v));
            }
        }
        for v in chunks.into_remainder() {
            *v = if *v > 0. {
                (16. * (*v / 16.).tanh()).powi(2)
            } else {
                0.
            };
        }
        return;
    }
    #[cfg(not(target_feature = "avx512f"))]
    for v in x {
        *v = if *v > 0. {
            (16. * (*v / 16.).tanh()).powi(2)
        } else {
            0.
        };
    }
}

#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni"
))]
#[inline(always)]
pub(super) unsafe fn dot_dynamic_r4<const WITH_BIAS: bool>(
    rows: &[u8],
    stride: usize,
    tiles: &[&[Group16U]],
    out: &mut [[[f32; 16]; 4]],
) {
    unsafe {
        let lut =
            _mm512_broadcast_i32x4(_mm_loadu_si128(crate::quant::KVALUES_FP4.as_ptr().cast()));
        let mask = _mm512_set1_epi8(15);
        let nt = tiles.len();
        let ng = tiles[0].len();
        debug_assert!(nt <= MAX_FUSED / 16);
        debug_assert!(rows.len() == 4 * stride && ng * 136 <= stride);
        let mut sums = [[_mm512_setzero_ps(); 4]; MAX_FUSED / 16];
        let mut wbuf = [[[0i32; 8]; 4]; 8];
        let mut wbias = [[0i32; 4]; 8];
        let mut scs = [[0f32; 4]; 8];

        for g in 0..ng {
            if g + 2 < ng {
                let off = (g + 2) * 136;
                for r in 0..4 {
                    let p = rows.as_ptr().add(r * stride + off);
                    _mm_prefetch::<_MM_HINT_T0>(p.cast());
                    _mm_prefetch::<_MM_HINT_T0>(p.add(64).cast());
                    _mm_prefetch::<_MM_HINT_T0>(p.add(128).cast());
                }
            }
            for j in 0..8 {
                let ws = rows.as_ptr().add(17 * (g * 8 + j));
                // Basalt-style paired MXFP4 decode. Pair rows instead of adjacent
                // blocks so each half feeds the same 16-token activation tile.
                for r in [0, 2] {
                    let p = ws.add(r * stride);
                    let q = p.add(stride);
                    scs[j][r] = SCALES[*p as usize];
                    scs[j][r + 1] = SCALES[*q as usize];
                    let pair = _mm256_set_m128i(
                        _mm_loadu_si128(q.add(1).cast()),
                        _mm_loadu_si128(p.add(1).cast()),
                    );
                    let raw = _mm512_permutexvar_epi64(
                        _mm512_set_epi64(3, 2, 3, 2, 1, 0, 1, 0),
                        _mm512_castsi256_si512(pair),
                    );
                    let codes = _mm512_mask_srli_epi16::<4>(raw, 0xff00ff00, raw);
                    let weights = _mm512_shuffle_epi8(lut, _mm512_and_si512(codes, mask));
                    _mm512_storeu_si512(wbuf[j].as_mut_ptr().add(r).cast(), weights);
                    if WITH_BIAS {
                        // Each half has four sums of eight unsigned shifted weights.
                        let sad = _mm512_sad_epu8(
                            _mm512_add_epi8(weights, _mm512_set1_epi8(12)),
                            _mm512_setzero_si512(),
                        );
                        let halves = _mm512_add_epi64(sad, _mm512_shuffle_i64x2::<0xb1>(sad, sad));
                        let sums = _mm512_add_epi64(halves, _mm512_shuffle_epi32::<0x4e>(halves));
                        wbias[j][r] =
                            49152 - (_mm_cvtsi128_si32(_mm512_castsi512_si128(sums)) << 7);
                        wbias[j][r + 1] =
                            49152 - (_mm_cvtsi128_si32(_mm512_extracti32x4_epi32::<2>(sums)) << 7);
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
                    let mut d0 = [_mm512_setzero_si512(); 4];
                    let mut d1 = [_mm512_setzero_si512(); 4];
                    if WITH_BIAS {
                        for r in 0..4 {
                            let vb = _mm512_set1_epi32(wbias[j][r]);
                            d0[r] = vb;
                            d1[r] = vb;
                        }
                    }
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
                    let mut d0 = [_mm512_setzero_si512(); 4];
                    if WITH_BIAS {
                        for r in 0..4 {
                            d0[r] = _mm512_set1_epi32(wbias[j][r]);
                        }
                    }
                    for k in 0..8 {
                        let q0 = _mm512_load_si512(g0.q[j][k].as_ptr().cast());
                        for r in 0..4 {
                            d0[r] =
                                _mm512_dpbusd_epi32(d0[r], q0, _mm512_set1_epi32(wbuf[j][r][k]));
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

/// Run one MXFP4 expert's full `up -> activate -> quantize(u8) -> down` pass for up to
/// `MAX_FUSED` (128) tokens in one DRAM pass over each weight matrix.
#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni"
))]
/// One expert for a batch of tokens in tiles of 16: `up`, the activation and its quantization, `down`. `up4` and `down4`
/// multiply four rows of their matrix's format with the tiles (`up` with the bias of signed inputs).
#[inline(always)]
pub(super) fn run_tiles(
    (up, up_scale): (&[u8], f32),
    (down, down_scale): (&[u8], f32),
    (lat, ff): (usize, usize),
    inputs: &[&[Q8K]],
    scratch: &mut ExpertScratch,
    out: &mut [f32],
    up4: impl Fn(&[u8], &[&[Group16U]], &mut [[[f32; 16]; 4]]),
    down4: impl Fn(&[u8], &[&[Group16U]], &mut [[[f32; 16]; 4]]),
) {
    let (n_tok, up_stride, down_stride) = (inputs.len(), up.len() / ff, down.len() / lat);
    let nt = n_tok.div_ceil(16);
    let lat_g = lat / 256;
    let ff_g = ff / 256;
    // Pack up inputs (Q8K signed i8 -> unsigned i8 ^ 0x80) into reusable scratch tiles.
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
                up4(w, up_refs, &mut vals[..nt]);
                for t in 0..nt {
                    for r in 0..4 {
                        let v = _mm512_mul_ps(_mm512_loadu_ps(vals[t][r].as_ptr()), v_up_scale);
                        let a = activate16(v);
                        amax[t] = _mm512_max_ps(amax[t], a);
                        _mm512_storeu_ps(scratch.strip[t][r0 + r].as_mut_ptr(), a);
                    }
                }
            }
            // Quantize non-negative activations directly into down's u8 [0..=255] tiles (zero bias!).
            for t in 0..nt {
                let grp = &mut scratch.down_tiles[t][g];
                let pos = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(amax[t], zero);
                let scale = _mm512_mul_ps(amax[t], inv255);
                let inv = _mm512_maskz_div_ps(pos, c255, amax[t]);
                _mm512_store_ps(grp.scale.as_mut_ptr(), scale);
                for j in 0..8 {
                    for k in 0..8 {
                        let rb = j * 32 + k * 4;
                        let c255i = _mm512_set1_epi32(255);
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
            down4(w, down_refs, &mut vals[..nt]);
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

#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vnni"
))]
pub(crate) fn run_expert_fused(
    up: &[u8],
    up_scale: f32,
    down: &[u8],
    down_scale: f32,
    lat: usize,
    ff: usize,
    inputs: &[&[Q8K]],
    scratch: &mut ExpertScratch,
    out: &mut [f32],
) {
    let n_tok = inputs.len();
    debug_assert!(n_tok >= 1 && n_tok <= MAX_FUSED);
    let up_stride = up.len() / ff;
    let down_stride = down.len() / lat;
    if n_tok <= MAX_HORIZ && avx2::has_avx512_tq() {
        let lat_g = lat / 256;
        let ff_g = ff / 256;
        if lat_g <= 4 && ff_g <= 16 {
            let mut up_buf: [[std::mem::MaybeUninit<Q8K>; 4]; MAX_HORIZ] =
                unsafe { std::mem::MaybeUninit::uninit().assume_init() };
            for u in 0..n_tok {
                for i in 0..lat_g {
                    let mut b = inputs[u][i].clone();
                    pack_block(&mut b);
                    up_buf[u][i].write(b);
                }
            }
            let mut up_refs: [&[Q8K]; MAX_HORIZ] = [&[]; MAX_HORIZ];
            for u in 0..n_tok {
                up_refs[u] =
                    unsafe { std::slice::from_raw_parts(up_buf[u].as_ptr().cast::<Q8K>(), lat_g) };
            }
            let mut down_buf: [[std::mem::MaybeUninit<Q8K>; 16]; MAX_HORIZ] =
                unsafe { std::mem::MaybeUninit::uninit().assume_init() };
            let mut strip = [0f32; MAX_HORIZ * 256];
            let strip_s = &mut strip[..n_tok * 256];
            for g in 0..ff_g {
                let w = &up[g * 256 * up_stride..(g + 1) * 256 * up_stride];
                unsafe {
                    decode_tile_horiz_packed(w, up_stride, &up_refs[..n_tok], up_scale, strip_s, 256)
                };
                activate_slice(strip_s);
                for u in 0..n_tok {
                    let mut b = super::quantize_q8k_block(&strip_s[u * 256..(u + 1) * 256]);
                    pack_block(&mut b);
                    down_buf[u][g].write(b);
                }
            }
            let mut down_refs: [&[Q8K]; MAX_HORIZ] = [&[]; MAX_HORIZ];
            for u in 0..n_tok {
                down_refs[u] = unsafe {
                    std::slice::from_raw_parts(down_buf[u].as_ptr().cast::<Q8K>(), ff_g)
                };
            }
            unsafe {
                decode_tile_horiz_packed(
                    down,
                    down_stride,
                    &down_refs[..n_tok],
                    down_scale,
                    out,
                    lat,
                );
            }
        } else {
            let a = &mut scratch.small[..n_tok * ff];
            unsafe { decode_tile_horiz_q8k(up, up_stride, inputs, up_scale, a, ff) };
            activate_slice(a);
            let mut aq = super::quantize_q8k(a);
            aq.iter_mut().for_each(pack_block);
            let mut refs: [&[Q8K]; MAX_HORIZ] = [&[]; MAX_HORIZ];
            for u in 0..n_tok {
                refs[u] = &aq[u * ff_g..(u + 1) * ff_g];
            }
            unsafe {
                decode_tile_horiz_packed(down, down_stride, &refs[..n_tok], down_scale, out, lat)
            };
        }
        return;
    }
    if n_tok <= 2 {
        let a = &mut scratch.small[..n_tok * ff];
        for (x, y) in inputs.iter().zip(a.chunks_exact_mut(ff)) {
            for (w, o) in up.chunks_exact(up_stride).zip(y) {
                *o = avx2::dot_mxfp4(w, x) * up_scale;
            }
        }
        activate_slice(a);
        let aq = super::quantize_q8k(a);
        for (x, y) in aq.chunks_exact(ff / 256).zip(out.chunks_exact_mut(lat)) {
            for (w, o) in down.chunks_exact(down_stride).zip(y) {
                *o = avx2::dot_mxfp4(w, x) * down_scale;
            }
        }
        return;
    }
    run_tiles((up, up_scale), (down, down_scale), (lat, ff), inputs, scratch, out,
        |w, x, y| unsafe { dot_dynamic_r4::<true>(w, up_stride, x, y) },
        |w, x, y| unsafe { dot_dynamic_r4::<false>(w, down_stride, x, y) });
}

#[test]
fn shared_weights_preserve_every_token_and_partial_tile() {
    for cols in [768, 4096] {
        let mut weights: Vec<_> = (0..6 * cols / 32 * 17)
            .map(|i| (i * 37 + i / 5) as u8)
            .collect();
        for (i, b) in weights.chunks_exact_mut(17).enumerate() {
            b[0] = [0, 1, 118, 123, 128, 121][i % 6];
        }
        let x: Vec<_> = (0..17)
            .map(|t| {
                super::quantize_q8k(
                    &(0..cols)
                        .map(|j| ((j + 5 * t) as f32 * 0.13).cos())
                        .collect::<Vec<_>>(),
                )
            })
            .collect();
        let refs: Vec<_> = x.iter().map(Vec::as_slice).collect();
        for n in 1..=refs.len() {
            let mut got = vec![0.; n * 6];
            project(&weights, 6, 0.75, &refs[..n], &mut got);
            for (y, x) in got.chunks_exact(6).zip(&refs) {
                for (a, w) in y.iter().zip(weights.chunks_exact(cols / 32 * 17)) {
                    assert_eq!(*a, avx2::dot_mxfp4(w, x) * 0.75);
                }
            }
        }
    }
}

#[test]
fn fused_expert_and_activate_match_reference() {
    let mut vals: Vec<f32> = (-200..=1000).map(|i| i as f32 * 0.25).collect();
    let want: Vec<f32> = vals
        .iter()
        .map(|&v| {
            if v > 0. {
                (16. * (v / 16.).tanh()).powi(2)
            } else {
                0.
            }
        })
        .collect();
    activate_slice(&mut vals);
    for (g, w) in vals.iter().zip(&want) {
        let err = (g - w).abs();
        assert!(
            err <= 1e-4 + 1e-5 * w.abs(),
            "activate mismatch: got {g}, want {w}"
        );
    }
    #[cfg(all(
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vnni"
    ))]
    {
        let (lat, ff) = (256, 512);
        let mut up: Vec<u8> = (0..ff * lat / 32 * 17)
            .map(|i| (i * 37 + i / 5) as u8)
            .collect();
        let mut down: Vec<u8> = (0..lat * ff / 32 * 17)
            .map(|i| (i * 53 + i / 7) as u8)
            .collect();
        for buf in [&mut up, &mut down] {
            for (i, b) in buf.chunks_exact_mut(17).enumerate() {
                b[0] = [118, 121, 123, 125, 119, 122][i % 6];
            }
        }
        let x: Vec<_> = (0..35)
            .map(|t| {
                super::quantize_q8k(
                    &(0..lat)
                        .map(|j| ((j * 3 + 7 * t) as f32 * 0.17).sin() * 2.5)
                        .collect::<Vec<_>>(),
                )
            })
            .collect();
        let refs: Vec<_> = x.iter().map(Vec::as_slice).collect();
        let mut scratch = ExpertScratch::new(lat, ff);
        for n in [1, 2, 3, 8, 15, 16, 17, 32, 35] {
            let mut got = vec![0.; n * lat];
            run_expert_fused(
                &up,
                0.85,
                &down,
                1.15,
                lat,
                ff,
                &refs[..n],
                &mut scratch,
                &mut got,
            );
            let mut want_a = vec![0.; n * ff];
            project(&up, ff, 0.85, &refs[..n], &mut want_a);
            for v in &mut want_a {
                *v = if *v > 0. {
                    (16. * (*v / 16.).tanh()).powi(2)
                } else {
                    0.
                };
            }
            let aq = super::quantize_q8k(&want_a);
            let acts: Vec<_> = aq.chunks_exact(ff / 256).collect();
            let mut want_out = vec![0.; n * lat];
            project(&down, lat, 1.15, &acts, &mut want_out);
            // Also compute exact f32 down-projection over unquantized activations!
            let mut exact_out = vec![0.; n * lat];
            let mut wrow = vec![0f32; ff];
            for r in 0..lat {
                crate::quant::dequant_row(
                    crate::quant::GgmlType::MXFP4,
                    &down[r * (ff / 32 * 17)..(r + 1) * (ff / 32 * 17)],
                    &mut wrow,
                );
                for t in 0..n {
                    let s: f32 = wrow
                        .iter()
                        .zip(&want_a[t * ff..(t + 1) * ff])
                        .map(|(a, b)| a * b)
                        .sum();
                    exact_out[t * lat + r] = s * 1.15;
                }
            }
            let rms_rel = |a: &[f32], b: &[f32]| {
                let err: f32 = a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum();
                let norm: f32 = b.iter().map(|x| x * x).sum();
                (err / norm.max(1e-12)).sqrt()
            };
            let rel_fused = rms_rel(&got, &exact_out);
            let rel_q8k = rms_rel(&want_out, &exact_out);
            eprintln!("n={n}: fused vs exact={rel_fused:.6}, q8k vs exact={rel_q8k:.6}");
            assert!(
                rel_fused <= rel_q8k + 1e-4 && rel_fused < 0.015,
                "n={n} fused RMS {rel_fused} > q8k {rel_q8k}"
            );
        }
    }
}

pub(super) struct Packed(pub(super) Vec<Q8K>);

pub(super) fn pack_block(block: &mut Q8K) {
    let q = block.qs;
    // Four vectors, each holding the same eight positions from all eight blocks.
    for (j, dst) in block.qs.chunks_exact_mut(64).enumerate() {
        for (lane, src) in dst.chunks_exact_mut(8).zip(q.chunks_exact(32)) {
            lane.copy_from_slice(&src[j * 8..][..8]);
        }
    }
}

pub(super) fn pack_rows(x: &[f32]) -> Packed {
    let mut blocks = quantize_q8k(x);
    blocks.iter_mut().for_each(pack_block);
    Packed(blocks)
}

/// One token, one shared input. Produce complete Q8_K blocks directly in the
/// up pass so activation and packing need neither a full buffer nor a barrier.
pub(crate) fn decode_experts(
    x: &[f32], ff: usize, weights: &[(&[u8], f32, &[u8], f32)],
) -> Option<Vec<f32>> {
    let lat = x.len();
    if lat == 0 || ff == 0 || lat % 256 != 0 || ff % 256 != 0
        || !avx2::has_avx512_tq()
    {
        return None;
    }
    let up_stride = lat / 32 * 17;
    let down_stride = ff / 32 * 17;
    if weights.iter().any(|&(u, _, d, _)| u.len() != ff * up_stride || d.len() != lat * down_stride) {
        return None;
    }
    let input = pack_rows(x);
    let mut out = vec![0.; weights.len() * lat];
    out.par_chunks_exact_mut(lat).zip(weights).for_each(|(y, &(up, us, down, ds))| {
        // Each expert may start its down pass as soon as its own blocks are ready.
        let blocks = up.par_chunks_exact(256 * up_stride).map(|w| {
            let mut a = [0.; 256];
            // SAFETY: exact row strides, complete 256-column groups and feature check above.
            unsafe { decode_tile(w, up_stride, &input, us, &mut a) };
            activate_slice(&mut a);
            let mut block = super::quantize_q8k_block(&a);
            pack_block(&mut block);
            block
        }).collect();
        let hidden = Packed(blocks);
        y.par_chunks_exact_mut(32).zip(down.par_chunks_exact(32 * down_stride))
            .for_each(|(dst, w)| {
                // SAFETY: same invariants as the up pass, with ff input columns.
                unsafe { decode_tile(w, down_stride, &hidden, ds, dst) };
            });
    });
    Some(out)
}

/// Called only for a host matrix eligible for integer dots. Leave short final
/// Q8K blocks and CPUs without VBMI/VNNI on the general path.
pub(crate) fn rows(data: &[u8], rows: usize, cols: usize, scale: f32, xs: &[&[f32]]) -> Option<Vec<f32>> {
    if cols == 0
        || cols % 256 != 0
        || xs.is_empty()
        || !avx2::has_avx512_tq()
        || xs.iter().any(|x| x.len() != cols)
    {
        return None;
    }
    let stride = cols / 32 * 17;
    let data = &data[..rows * stride];
    let n = xs.len();
    if rows == 0 {
        return Some(Vec::new());
    }
    let mut out = vec![0.0; rows * n];
    // SAFETY: has_avx512_tq checks the target features before dispatch.
    if let [x] = xs {
        let input = pack_rows(x);
        out.par_chunks_mut(32).enumerate().for_each(|(tile, dst)| {
            let start = tile * 32 * stride;
            unsafe {
                decode_tile(&data[start..], stride, &input, scale, dst);
            }
        });
        return Some(out);
    }
    let inputs: Vec<_> = xs.iter().map(|x| pack_rows(x)).collect();
    out.par_chunks_mut(32 * n).enumerate().for_each(|(tile, dst)| {
        let start = tile * 32 * stride;
        unsafe {
            prefill_tile(&data[start..], stride, &inputs, scale, dst);
        }
    });
    let mut tokens = vec![0.0; out.len()];
    tokens.par_chunks_mut(rows).enumerate().for_each(|(t, dst)| {
        for (v, row) in dst.iter_mut().zip(out.chunks_exact(n)) {
            *v = row[t];
        }
    });
    Some(tokens)
}

/// Multi-matrix single-token MXFP4 decode in one Rayon pass using AVX-512 VBMI+VNNI (`decode_tile`,
/// 4 output rows per activation). Matches `avx2::dot_mxfp4` bit-for-bit.
pub(crate) fn decode_many(
    jobs: &[(usize, &[u8], usize, usize, f32, usize)],
    xs: &[&[f32]],
    total_rows: usize,
    shared: bool,
) -> Option<Vec<f32>> {
    if jobs.is_empty()
        || !avx2::has_avx512_tq()
        || jobs.iter().any(|&(_, _, _, cols, _, _)| cols == 0 || cols % 256 != 0)
    {
        return None;
    }
    let packed: Vec<Packed> = if shared {
        vec![pack_rows(xs[0])]
    } else {
        xs.par_iter().map(|x| pack_rows(x)).collect()
    };
    let mut y = vec![0.0f32; total_rows];
    const ROWS: usize = 32;
    y.par_chunks_mut(ROWS).enumerate().for_each(|(c, mut dst)| {
        let mut r = c * ROWS;
        while !dst.is_empty() {
            let i = jobs.partition_point(|&(start, ..)| start <= r) - 1;
            let (start, data, rows, cols, scale, input) = jobs[i];
            let j = r - start;
            let count = dst.len().min(rows - j);
            let (run, rest) = dst.split_at_mut(count);
            let stride = cols / 32 * 17;
            // SAFETY: has_avx512_tq checked above before dispatch.
            unsafe {
                decode_tile(&data[j * stride..(j + count) * stride], stride, &packed[input], scale, run);
            }
            dst = rest;
            r += count;
        }
    });
    Some(y)
}

// Keep the runtime feature boundary outside the decode loop so the compiler
// can reuse the shuffle constants across all rows of a tile.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi")]
pub(super) unsafe fn decode_tile(data: &[u8], stride: usize, input: &Packed, scale: f32, dst: &mut [f32]) {
    // Keep four independent sums in flight. All four rows reuse the same
    // activation bytes and block sums without reassociating the float adds.
    let mut chunks = dst.chunks_exact_mut(4);
    let mut weights = data;
    for group in &mut chunks {
        let (four, rest) = weights.split_at(4 * stride);
        let sums = unsafe { dot::<4, 1>(four, stride, [input]) };
        for (v, [sum]) in group.iter_mut().zip(sums) {
            *v = sum * scale;
        }
        weights = rest;
    }
    for (v, row) in chunks.into_remainder().iter_mut().zip(weights.chunks_exact(stride)) {
        *v = unsafe { dot::<1, 1>(row, stride, [input])[0][0] } * scale;
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi")]
unsafe fn dot_horiz_n<const N: usize>(
    data: &[u8],
    stride: usize,
    xs: &[&[Q8K]],
    scale: f32,
    out: &mut [f32],
    rows: usize,
) {
    debug_assert_eq!(xs.len(), N);
    debug_assert_eq!(out.len(), N * rows);
    let nsb = stride / 136;
    let mut ptrs = [std::ptr::null::<Q8K>(); N];
    for u in 0..N {
        ptrs[u] = xs[u].as_ptr();
    }
    let out_ptr = out.as_mut_ptr();
    unsafe {
        let lut = _mm512_add_epi8(
            _mm512_set1_epi8(16),
            _mm512_broadcast_i32x4(_mm_loadu_si128(crate::quant::KVALUES_FP4.as_ptr().cast())),
        );
        let idx: [u8; 64] =
            std::array::from_fn(|i| (i % 8 + 17 * ((i / 8) % 4) + 1 + 64 * (i / 32)) as u8);
        let ix = _mm512_loadu_si512(idx.as_ptr().cast());
        let ix2 = _mm512_add_epi8(ix, _mm512_set1_epi8(4));
        let sel = _mm512_setr_epi64(0x7362514033221100, 0, 0, 0, 0, 0, 0, 0);
        let c16 = _mm256_set1_epi16(16);
        let z512 = _mm512_setzero_si512();
        for (r, row) in data.chunks_exact(stride).enumerate() {
            let chunks = row.as_chunks::<136>().0;
            let mut acc = [_mm256_setzero_ps(); N];
            for i in 0..nsb {
                let b = &chunks[i];
                let left = _mm512_loadu_si512(b.as_ptr().cast());
                let right = _mm512_loadu_si512(b[68..].as_ptr().cast());
                let a = _mm512_permutex2var_epi8(left, ix, right);
                let b1 = _mm512_permutex2var_epi8(
                    _mm512_loadu_si512(b[4..].as_ptr().cast()),
                    ix2,
                    _mm512_loadu_si512(b[72..].as_ptr().cast()),
                );
                let w0 = _mm512_permutexvar_epi8(a, lut);
                let w1 = _mm512_permutexvar_epi8(b1, lut);
                let w2 = _mm512_permutexvar_epi8(_mm512_srli_epi16::<4>(a), lut);
                let w3 = _mm512_permutexvar_epi8(_mm512_srli_epi16::<4>(b1), lut);
                let e = _mm256_cvtepu8_epi32(_mm512_castsi512_si128(
                    _mm512_permutex2var_epi8(left, sel, right),
                ));
                let normal = _mm256_slli_epi32::<23>(_mm256_sub_epi32(e, _mm256_set1_epi32(1)));
                let small = _mm256_sllv_epi32(_mm256_set1_epi32(0x0020_0000), e);
                let d = _mm256_castsi256_ps(_mm256_blendv_epi8(
                    normal,
                    small,
                    _mm256_cmpgt_epi32(_mm256_set1_epi32(2), e),
                ));
                for u in 0..N {
                    let y = &*ptrs[u].add(i);
                    let t0 = _mm512_dpbusd_epi32(z512, w0, _mm512_loadu_si512(y.qs.as_ptr().cast()));
                    let t0 = _mm512_dpbusd_epi32(t0, w1, _mm512_loadu_si512(y.qs.as_ptr().add(64).cast()));
                    let t1 = _mm512_dpbusd_epi32(z512, w2, _mm512_loadu_si512(y.qs.as_ptr().add(128).cast()));
                    let t1 = _mm512_dpbusd_epi32(t1, w3, _mm512_loadu_si512(y.qs.as_ptr().add(192).cast()));
                    let t = _mm512_add_epi32(t0, t1);
                    let dots = _mm256_add_epi32(
                        _mm512_cvtepi64_epi32(t),
                        _mm512_cvtepi64_epi32(_mm512_srli_epi64::<32>(t)),
                    );
                    let corr = _mm256_madd_epi16(_mm256_loadu_si256(y.bs.as_ptr().cast()), c16);
                    let sc = _mm256_mul_ps(_mm256_set1_ps(y.d), d);
                    acc[u] = _mm256_fmadd_ps(sc, _mm256_cvtepi32_ps(_mm256_sub_epi32(dots, corr)), acc[u]);
                }
            }
            for u in 0..N {
                let v = acc[u];
                let a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
                let b = _mm_add_ps(a, _mm_movehl_ps(a, a));
                let s = _mm_cvtss_f32(_mm_add_ss(b, _mm_shuffle_ps::<1>(b, b)));
                *out_ptr.add(u * rows + r) = s * scale;
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi")]
pub(super) unsafe fn decode_tile_horiz_packed(
    data: &[u8],
    stride: usize,
    xs: &[&[Q8K]],
    scale: f32,
    out: &mut [f32],
    rows: usize,
) {
    unsafe {
        match xs.len() {
            1 => dot_horiz_n::<1>(data, stride, xs, scale, out, rows),
            2 => dot_horiz_n::<2>(data, stride, xs, scale, out, rows),
            3 => dot_horiz_n::<3>(data, stride, xs, scale, out, rows),
            4 => dot_horiz_n::<4>(data, stride, xs, scale, out, rows),
            5 => dot_horiz_n::<5>(data, stride, xs, scale, out, rows),
            6 => dot_horiz_n::<6>(data, stride, xs, scale, out, rows),
            7 => dot_horiz_n::<7>(data, stride, xs, scale, out, rows),
            8 => dot_horiz_n::<8>(data, stride, xs, scale, out, rows),
            _ => unreachable!(),
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi")]
pub(super) unsafe fn decode_tile_horiz_q8k(
    data: &[u8],
    stride: usize,
    xs: &[&[Q8K]],
    scale: f32,
    out: &mut [f32],
    rows: usize,
) {
    let n = xs.len();
    let nsb = xs[0].len();
    if nsb <= 4 && n <= 8 {
        let mut buf: [[std::mem::MaybeUninit<Q8K>; 4]; 8] =
            unsafe { std::mem::MaybeUninit::uninit().assume_init() };
        for u in 0..n {
            for i in 0..nsb {
                let mut b = xs[u][i].clone();
                pack_block(&mut b);
                buf[u][i].write(b);
            }
        }
        let mut refs: [&[Q8K]; 8] = [&[]; 8];
        for u in 0..n {
            refs[u] = unsafe { std::slice::from_raw_parts(buf[u].as_ptr().cast::<Q8K>(), nsb) };
        }
        unsafe { decode_tile_horiz_packed(data, stride, &refs[..n], scale, out, rows) };
    } else {
        let mut flat = Vec::with_capacity(n * nsb);
        for &x in xs {
            for b in x {
                let mut b = b.clone();
                pack_block(&mut b);
                flat.push(b);
            }
        }
        let mut refs: [&[Q8K]; 8] = [&[]; 8];
        for u in 0..n {
            refs[u] = &flat[u * nsb..(u + 1) * nsb];
        }
        unsafe { decode_tile_horiz_packed(data, stride, &refs[..n], scale, out, rows) };
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi")]
unsafe fn prefill_tile(data: &[u8], stride: usize, inputs: &[Packed], scale: f32, dst: &mut [f32]) {
    for (ys, row) in dst.chunks_exact_mut(inputs.len()).zip(data.chunks_exact(stride)) {
        for (x, y) in inputs.chunks(4).zip(ys.chunks_mut(4)) {
            unsafe {
                match x {
                    [a, b, c, d] => y.copy_from_slice(&dot::<1, 4>(row, stride, [a, b, c, d])[0]),
                    [a, b, c] => y.copy_from_slice(&dot::<1, 3>(row, stride, [a, b, c])[0]),
                    [a, b] => y.copy_from_slice(&dot::<1, 2>(row, stride, [a, b])[0]),
                    [a] => y[0] = dot::<1, 1>(row, stride, [a])[0][0],
                    _ => unreachable!(),
                }
            }
            for v in y {
                *v *= scale;
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi")]
#[inline]
unsafe fn dot<const R: usize, const N: usize>(data: &[u8], stride: usize, xs: [&Packed; N]) -> [[f32; N]; R] {
    let mut rows = [&[][..]; R];
    for (r, row) in rows.iter_mut().enumerate() {
        *row = data[r * stride..][..stride].as_chunks::<136>().0;
    }
    let mut out = [[0.0; N]; R];
    // SAFETY: each weight slice has 136 bytes (last load at 72), qs has
    // four 64-byte vectors and bs has 16 i16 sums. All loads are unaligned.
    unsafe {
        // VNNI takes unsigned weights. Bias by 16 and subtract 16 times the original
        // activation sums below. The repeated table makes only the low nibble significant.
        let lut = _mm512_add_epi8(
            _mm512_set1_epi8(16),
            _mm512_broadcast_i32x4(_mm_loadu_si128(crate::quant::KVALUES_FP4.as_ptr().cast())),
        );
        // Each half contains four 17-byte blocks. Gather the first eight code bytes
        // from each, skipping its exponent. For the next eight, move the loads
        // and indices forward by four each to stay inside the 136-byte group.
        let idx: [u8; 64] = std::array::from_fn(|i| (i % 8 + 17 * ((i / 8) % 4) + 1 + 64 * (i / 32)) as u8);
        let ix = _mm512_loadu_si512(idx.as_ptr().cast());
        let ix2 = _mm512_add_epi8(ix, _mm512_set1_epi8(4));
        // Exponent offsets 0,17,34,51 in each of the two source vectors.
        let sel = _mm512_setr_epi64(0x7362514033221100, 0, 0, 0, 0, 0, 0, 0);
        for i in 0..stride / 136 {
            for (row, sums) in rows.iter().zip(&mut out) {
                let b = &row[i];
                let left = _mm512_loadu_si512(b.as_ptr().cast());
                let right = _mm512_loadu_si512(b[68..].as_ptr().cast());
                let a = _mm512_permutex2var_epi8(left, ix, right);
                let b1 = _mm512_permutex2var_epi8(
                    _mm512_loadu_si512(b[4..].as_ptr().cast()),
                    ix2,
                    _mm512_loadu_si512(b[72..].as_ptr().cast()),
                );
                let unpack = |p| _mm512_permutexvar_epi8(p, lut);
                let w = [
                    unpack(a),
                    unpack(b1),
                    unpack(_mm512_srli_epi16::<4>(a)),
                    unpack(_mm512_srli_epi16::<4>(b1)),
                ];
                let e = _mm256_cvtepu8_epi32(_mm512_castsi512_si128(_mm512_permutex2var_epi8(left, sel, right)));
                // mxfp4_scale, including the two subnormal exponents.
                let normal = _mm256_slli_epi32::<23>(_mm256_sub_epi32(e, _mm256_set1_epi32(1)));
                let small = _mm256_sllv_epi32(_mm256_set1_epi32(0x0020_0000), e);
                let d = _mm256_castsi256_ps(_mm256_blendv_epi8(
                    normal,
                    small,
                    _mm256_cmpgt_epi32(_mm256_set1_epi32(2), e),
                ));
                for (sum, x) in sums.iter_mut().zip(xs) {
                    let y = &x.0[i];
                    let dot =
                        |j: usize, t| _mm512_dpbusd_epi32(t, w[j], _mm512_loadu_si512(y.qs[j * 64..].as_ptr().cast()));
                    let z = _mm512_setzero_si512();
                    let t = _mm512_add_epi32(dot(1, dot(0, z)), dot(3, dot(2, z)));
                    let dots = _mm256_add_epi32(
                        _mm512_cvtepi64_epi32(t),
                        _mm512_cvtepi64_epi32(_mm512_srli_epi64::<32>(t)),
                    );
                    let corr = _mm256_madd_epi16(_mm256_loadu_si256(y.bs.as_ptr().cast()), _mm256_set1_epi16(16));
                    let v = _mm256_mul_ps(
                        _mm256_set1_ps(y.d),
                        _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_sub_epi32(dots, corr))),
                    );
                    // Add the scaled block results in the same order as the scalar kernel.
                    let mut terms = [0.0; 8];
                    _mm256_storeu_ps(terms.as_mut_ptr(), v);
                    for t in terms {
                        *sum += t;
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_experts_match_original_including_tail_tiles() {
        if !avx2::has_avx512_tq() {
            return;
        }
        let reference = super::super::affine_dot1::<false>(crate::quant::GgmlType::MXFP4).unwrap();
        for cols in [256, 768, 4096] {
            let stride = cols / 32 * 17;
            let mut data = vec![0; 35 * stride];
            let mut state = 17u64;
            for b in data.chunks_exact_mut(17) {
                for q in &mut b[1..] {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    *q = (state >> 32) as u8;
                }
                b[0] = 110 + (state % 20) as u8;
            }
            for (i, b) in data[..stride].chunks_exact_mut(17).enumerate() {
                b[0] = (i % 3) as u8;
            }
            let xs: Vec<Vec<f32>> = (0..9)
                .map(|t| {
                    (0..cols)
                        .map(|i| {
                            if t == 8 {
                                0.0
                            } else {
                                ((i * 37 + t * 13) % 251) as f32 - 125.0
                            }
                        })
                        .collect()
                })
                .collect();
            let refs: Vec<_> = xs.iter().map(Vec::as_slice).collect();
            let mut want = Vec::new();
            for x in &xs {
                let q = quantize_q8k(x);
                for r in data.chunks_exact(stride) {
                    want.push((reference(r, &q) * 0.8125).to_bits());
                }
            }
            for n in 1..=9 {
                let got = rows(&data, 35, cols, 0.8125, &refs[..n]).unwrap();
                assert_eq!(
                    got.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
                    want[..35 * n],
                    "cols={cols}, n={n}"
                );
            }
        }
    }

    #[test]
    fn partial_blocks_fall_back() {
        assert!(rows(&[0; 17], 1, 32, 1.0, &[&[0.0; 32]]).is_none());
    }
}

#[test]
fn decode_experts_matches_separate_projections() {
    if !avx2::has_avx512_tq() {
        return;
    }
    let (lat, ff) = (768, 4096);
    let x: Vec<_> = (0..lat).map(|i| (i as f32 * 0.17).cos()).collect();
    let mut weights = vec![0u8; lat * ff / 32 * 17];
    for (i, b) in weights.chunks_exact_mut(17).enumerate() {
        b[0] = 116 + (i % 7) as u8;
        for (j, v) in b[1..].iter_mut().enumerate() {
            *v = (i * 13 + j * 7) as u8;
        }
    }
    let w = weights.as_slice();
    let specs = [(w, 0.75, w, 1.), (w, 1., w, 0.5)];
    let got = decode_experts(&x, ff, &specs).unwrap();
    for (row, &(u, us, d, ds)) in got.chunks_exact(lat).zip(&specs) {
        let mut a = decode_many(&[(0, u, ff, lat, us, 0)], &[&x], ff, true).unwrap();
        activate_slice(&mut a);
        let y = decode_many(&[(0, d, lat, ff, ds, 0)], &[&a], lat, false).unwrap();
        assert_eq!(row, y);
    }
}
