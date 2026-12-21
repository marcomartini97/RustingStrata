//! EXL3 (`mul1` trellis + 128-wide Sylvester-Hadamard) decoder and zero-copy matvec/matmul.
//!
//! Format reference (`abliter8-ai/basalt` `tools/convert/exl3.py`, `tests/kernels/exl3_reference.hpp`):
//! - Type IDs: `EXL3_TYPE_BASE + k2` (`160 + k2`), where `k2` is bitrate in half-bit units:
//!   valid `k2 ∈ {2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16}` (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0 bpw).
//! - A matrix of `n_in` (`cols`) inputs and `n_out` (`rows`) outputs (`n_in % 128 == 0`, `n_out % 128 == 0`)
//!   is stored in Basalt packs output-tile-major as:
//!   - `trellis`: `[n_out / 16, n_in / 16, 4 * k2]` little-endian `u32` words (`16 * k2` bytes per 16×16 tile).
//!   - `suh`: `f16[n_in]` input sign-and-scale vector.
//!   - `svh`: `f16[n_out]` output sign-and-scale vector.
//! - Exact linear operator: `y = svh * H_128(inner_rm @ H_128(suh * x))`, where `inner_rm` is `[n_out, n_in]`.

use std::sync::LazyLock;

use anyhow::{bail, ensure};
use half::f16;
use rayon::prelude::*;

pub const EXL3_TYPE_BASE: u32 = 160;
pub const HAD: usize = 128;
const MUL1_MULT: u32 = 0x83DC_D12D;

/// Check whether `k2` (bitrate in half-bit units) is a valid EXL3 rate.
pub const fn is_valid_k2(k2: u8) -> bool {
    matches!(k2, 2 | 3 | 4 | 5 | 6 | 7 | 8 | 10 | 12 | 14 | 16)
}

/// Convert a Basalt `type_id` (`162..=176`) into its EXL3 half-bit rate `k2`, if valid.
pub const fn k2_from_type_id(ty: u32) -> Option<u8> {
    if ty <= EXL3_TYPE_BASE || ty > EXL3_TYPE_BASE + 16 {
        return None;
    }
    let k2 = (ty - EXL3_TYPE_BASE) as u8;
    if is_valid_k2(k2) { Some(k2) } else { None }
}

/// Trellis byte size for an `[n_out, n_in]` matrix at half-bit rate `k2`.
pub const fn trellis_bytes(n_in: usize, n_out: usize, k2: u8) -> usize {
    (n_in / 16) * (n_out / 16) * 16 * (k2 as usize)
}

/// Total dense EXL3 tensor byte size (`trellis + suh + svh`).
pub const fn dense_bytes(n_in: usize, n_out: usize, k2: u8) -> usize {
    trellis_bytes(n_in, n_out, k2) + 2 * (n_in + n_out)
}

/// Descriptor for one zero-copy EXL3 matrix slice embedded inside a larger mmapped blob.
#[derive(Clone, Copy, Debug)]
pub struct Exl3Slice {
    pub k2: u8,
    /// Offset of `trellis` relative to the start of the `Mat::data` slice (always 0 for direct slices).
    pub trellis_off: usize,
    pub trellis_len: usize,
    /// Offset of `suh` (`n_in` f16 values) relative to the start of `Mat::data`.
    pub suh_off: usize,
    /// Offset of `svh` (`n_out` f16 values) relative to the start of `Mat::data`.
    pub svh_off: usize,
}

/// Per-expert EXL3 layout entry stored for a 3-D expert tensor (`[cols, rows, n_expert]`).
#[derive(Clone, Copy, Debug)]
pub struct Exl3ExpertSlot {
    /// Byte range `[slice_start .. slice_end)` relative to the 3-D tensor's `data` base pointer.
    pub slice_start: usize,
    pub slice_end: usize,
    pub spec: Exl3Slice,
}

/// Exact 65536-entry `mul1` codebook matching `exl3.py::mul1_table()`.
static MUL1_TABLE: LazyLock<Box<[f32; 65536]>> = LazyLock::new(|| {
    let k_inv = f16::from_bits(0x1EEE).to_f64();
    let k_bias = f16::from_bits(0xC931).to_f64();
    let mut tbl = vec![0.0f32; 65536].into_boxed_slice();
    for (s, dst) in tbl.iter_mut().enumerate() {
        let x = (s as u32).wrapping_mul(MUL1_MULT);
        let bsum = (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + ((x >> 24) & 0xFF);
        let v = (1024.0 + bsum as f64) * k_inv + k_bias;
        *dst = f16::from_f64(v).to_f32();
    }
    tbl.try_into().unwrap()
});

/// Precomputed per-tile bit-extraction plan for one `k2` rate, already indexed by tile output-major
/// `(c * 16 + r)` where `c` is output row within tile (0..16) and `r` is input col within tile (0..16).
struct TilePlan {
    nw: usize,
    /// Word index of high bits for element `c * 16 + r`.
    hi: [u8; 256],
    /// Right shift for high word.
    sh: [u8; 256],
    /// Word index of low bits when `sh > 16` (else 0xFF).
    lo: [u8; 256],
    /// Left shift (`32 - sh`) when `sh > 16`.
    sh2: [u8; 256],
}

fn build_perm() -> [usize; 256] {
    let mut p = [0usize; 256];
    for t in 0..32 {
        let r0 = (t % 4) * 2;
        let c0 = t / 4;
        let coords = [
            (r0, c0), (r0 + 1, c0), (r0 + 8, c0), (r0 + 9, c0),
            (r0, c0 + 8), (r0 + 1, c0 + 8), (r0 + 8, c0 + 8), (r0 + 9, c0 + 8),
        ];
        for (j, (r, c)) in coords.into_iter().enumerate() {
            p[t * 8 + j] = r * 16 + c;
        }
    }
    p
}

fn build_tile_plan(k2: usize) -> TilePlan {
    let perm = build_perm();
    let nw = 4 * k2;
    let mut hi = [0u8; 256];
    let mut sh = [0u8; 256];
    let mut lo = [0xFFu8; 256];
    let mut sh2 = [0u8; 256];

    for t in 0..256 {
        let e = if k2 % 2 == 0 {
            (t + 1) * (k2 / 2)
        } else {
            let ka = k2 / 2;
            ((t + 1) / 2) * k2 + if t % 2 == 0 { ka } else { 0 }
        };
        let h_idx = (e - 1) / 32;
        let s = (h_idx + 1) * 32 - e;
        // perm[t] = r * 16 + c (r = input 0..16, c = output 0..16).
        // Store indexed by output-major `c * 16 + r` so row-major inner_rm[c][r] reads linearly!
        let prc = perm[t];
        let r = prc / 16;
        let c = prc % 16;
        let dst = c * 16 + r;
        hi[dst] = h_idx as u8;
        sh[dst] = s as u8;
        if s > 16 {
            lo[dst] = ((h_idx + nw - 1) % nw) as u8;
            sh2[dst] = (32 - s) as u8;
        }
    }

    TilePlan { nw, hi, sh, lo, sh2 }
}

static PLANS: LazyLock<[Option<TilePlan>; 17]> = LazyLock::new(|| {
    std::array::from_fn(|k2| is_valid_k2(k2 as u8).then(|| build_tile_plan(k2)))
});

#[inline]
fn plan_for(k2: u8) -> &'static TilePlan {
    PLANS[k2 as usize].as_ref().expect("validated EXL3 k2 rate")
}

/// Unpack one 16×16 EXL3 tile (`4 * k2` little-endian `u32` words) into `out[c * 16 + r]`
/// (`c` = output row 0..16, `r` = input col 0..16).
#[inline]
pub fn unpack_tile(tile_bytes: &[u8], k2: u8, out: &mut [f32; 256]) {
    let plan = plan_for(k2);
    let tbl = &*MUL1_TABLE;
    let mut w = [0u32; 64]; // max nw = 4 * 16 = 64
    for i in 0..plan.nw {
        let o = i * 4;
        w[i] = u32::from_le_bytes([tile_bytes[o], tile_bytes[o + 1], tile_bytes[o + 2], tile_bytes[o + 3]]);
    }
    for i in 0..256 {
        let mut st = w[plan.hi[i] as usize] >> plan.sh[i];
        let lo_idx = plan.lo[i];
        if lo_idx != 0xFF {
            st |= w[lo_idx as usize] << plan.sh2[i];
        }
        out[i] = tbl[(st & 0xFFFF) as usize];
    }
}

/// Normalized 128-wide Sylvester-Hadamard transform in-place (`H_128 / sqrt(128)` per 128-element block).
#[inline]
pub fn fwht128_inplace(x: &mut [f32]) {
    debug_assert_eq!(x.len() % HAD, 0);
    let inv_sqrt = (1.0f32 / (HAD as f32)).sqrt();
    for blk in x.chunks_exact_mut(HAD) {
        let mut len = 1usize;
        while len < HAD {
            let step = len << 1;
            let mut i = 0;
            while i < HAD {
                for j in i..i + len {
                    let a = blk[j];
                    let b = blk[j + len];
                    blk[j] = a + b;
                    blk[j + len] = a - b;
                }
                i += step;
            }
            len = step;
        }
        for v in blk.iter_mut() {
            *v *= inv_sqrt;
        }
    }
}

#[inline]
fn read_f16(bytes: &[u8], i: usize) -> f32 {
    f16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]).to_f32()
}

/// Zero-copy EXL3 matrix-vector product directly from mmapped `trellis` + `suh` + `svh`:
/// `y = scale * svh * H_128(inner_rm @ H_128(suh * x))`.
pub fn matvec(
    spec: Exl3Slice,
    data: &[u8],
    cols: usize,
    rows: usize,
    x: &[f32],
    y: &mut [f32],
    scale: f32,
) {
    debug_assert_eq!(x.len(), cols);
    debug_assert_eq!(y.len(), rows);
    debug_assert_eq!(cols % HAD, 0);
    debug_assert_eq!(rows % HAD, 0);

    let trellis = &data[spec.trellis_off..spec.trellis_off + spec.trellis_len];
    let suh = &data[spec.suh_off..spec.suh_off + 2 * cols];
    let svh = &data[spec.svh_off..spec.svh_off + 2 * rows];

    let mut xr = vec![0.0f32; cols];
    for i in 0..cols {
        xr[i] = x[i] * read_f16(suh, i);
    }
    fwht128_inplace(&mut xr);

    let kt = cols / 16;
    let tile_b = 16 * (spec.k2 as usize);
    let row_tile_bytes = kt * tile_b;
    let k2 = spec.k2;

    // Parallel over 128-row output bands (each band is 8 output tiles = 128 rows, independent for H_128!).
    y.par_chunks_exact_mut(HAD).enumerate().for_each(|(band, y_band)| {
        let mut tile = [0.0f32; 256];
        for sub_ot in 0..8 {
            let ot = band * 8 + sub_ot;
            let row_tiles = &trellis[ot * row_tile_bytes..(ot + 1) * row_tile_bytes];
            let mut acc = [0.0f32; 16];
            for it in 0..kt {
                unpack_tile(&row_tiles[it * tile_b..(it + 1) * tile_b], k2, &mut tile);
                let x_sub = &xr[it * 16..(it + 1) * 16];
                for c in 0..16 {
                    let row = &tile[c * 16..(c + 1) * 16];
                    let mut s = 0.0f32;
                    for r in 0..16 {
                        s += row[r] * x_sub[r];
                    }
                    acc[c] += s;
                }
            }
            y_band[sub_ot * 16..(sub_ot + 1) * 16].copy_from_slice(&acc);
        }
        fwht128_inplace(y_band);
        let r0 = band * HAD;
        for i in 0..HAD {
            y_band[i] *= read_f16(svh, r0 + i) * scale;
        }
    });
}

/// Zero-copy batched EXL3 matrix-matrix product (`n_tokens` tokens, decoding each tile once across all tokens).
pub fn matmul(
    spec: Exl3Slice,
    data: &[u8],
    cols: usize,
    rows: usize,
    x: &[f32],
    n_tokens: usize,
    out: &mut [f32],
    scale: f32,
) {
    if n_tokens == 0 {
        return;
    }
    if n_tokens == 1 {
        return matvec(spec, data, cols, rows, x, out, scale);
    }
    debug_assert_eq!(x.len(), n_tokens * cols);
    debug_assert_eq!(out.len(), n_tokens * rows);

    let trellis = &data[spec.trellis_off..spec.trellis_off + spec.trellis_len];
    let suh = &data[spec.suh_off..spec.suh_off + 2 * cols];
    let svh = &data[spec.svh_off..spec.svh_off + 2 * rows];

    let mut xr = vec![0.0f32; n_tokens * cols];
    for t in 0..n_tokens {
        let src = &x[t * cols..(t + 1) * cols];
        let dst = &mut xr[t * cols..(t + 1) * cols];
        for i in 0..cols {
            dst[i] = src[i] * read_f16(suh, i);
        }
        fwht128_inplace(dst);
    }

    let kt = cols / 16;
    let tile_b = 16 * (spec.k2 as usize);
    let row_tile_bytes = kt * tile_b;
    let k2 = spec.k2;
    let n_bands = rows / HAD;

    let mut band_outs = vec![0.0f32; n_bands * n_tokens * HAD];
    band_outs
        .par_chunks_exact_mut(n_tokens * HAD)
        .enumerate()
        .for_each(|(band, b_out)| {
            let mut tile = [0.0f32; 256];
            for sub_ot in 0..8 {
                let ot = band * 8 + sub_ot;
                let row_tiles = &trellis[ot * row_tile_bytes..(ot + 1) * row_tile_bytes];
                for it in 0..kt {
                    unpack_tile(&row_tiles[it * tile_b..(it + 1) * tile_b], k2, &mut tile);
                    for t in 0..n_tokens {
                        let x_sub = &xr[t * cols + it * 16..t * cols + (it + 1) * 16];
                        let y_sub = &mut b_out[t * HAD + sub_ot * 16..t * HAD + (sub_ot + 1) * 16];
                        for c in 0..16 {
                            let row = &tile[c * 16..(c + 1) * 16];
                            let mut s = 0.0f32;
                            for r in 0..16 {
                                s += row[r] * x_sub[r];
                            }
                            y_sub[c] += s;
                        }
                    }
                }
            }
            let r0 = band * HAD;
            for t in 0..n_tokens {
                let y_band = &mut b_out[t * HAD..(t + 1) * HAD];
                fwht128_inplace(y_band);
                for i in 0..HAD {
                    y_band[i] *= read_f16(svh, r0 + i) * scale;
                }
            }
        });

    for t in 0..n_tokens {
        let dst = &mut out[t * rows..(t + 1) * rows];
        for band in 0..n_bands {
            let src = &band_outs[(band * n_tokens + t) * HAD..(band * n_tokens + t + 1) * HAD];
            dst[band * HAD..(band + 1) * HAD].copy_from_slice(src);
        }
    }
}

/// Unpack one 128-row band (`band * 128 .. (band + 1) * 128`) of a dense EXL3 matrix into `[128, cols]` f32 weights:
/// `W_rm = diag(svh) @ H_128_out @ inner_rm @ H_128_in @ diag(suh)`.
fn unpack_band_f32(
    trellis: &[u8],
    suh: &[u8],
    svh: &[u8],
    k2: u8,
    cols: usize,
    band: usize,
    slab: &mut [f32],
) {
    debug_assert_eq!(slab.len(), HAD * cols);
    let kt = cols / 16;
    let tile_b = 16 * (k2 as usize);
    let row_tile_bytes = kt * tile_b;
    let mut tile = [0.0f32; 256];

    // 1. Decode 8 × kt tiles into slab[r * cols + c] (r in 0..128, c in 0..cols).
    for sub_ot in 0..8 {
        let ot = band * 8 + sub_ot;
        let row_tiles = &trellis[ot * row_tile_bytes..(ot + 1) * row_tile_bytes];
        for it in 0..kt {
            unpack_tile(&row_tiles[it * tile_b..(it + 1) * tile_b], k2, &mut tile);
            for c in 0..16 {
                let dst = &mut slab[(sub_ot * 16 + c) * cols + it * 16..][..16];
                dst.copy_from_slice(&tile[c * 16..(c + 1) * 16]);
            }
        }
    }

    // 2. Apply H_128 along input axis (`cols`) and scale columns by `suh`.
    let suh_f: Vec<f32> = (0..cols).map(|i| read_f16(suh, i)).collect();
    for r in 0..HAD {
        let row = &mut slab[r * cols..(r + 1) * cols];
        fwht128_inplace(row);
        for (v, &s) in row.iter_mut().zip(&suh_f) {
            *v *= s;
        }
    }

    // 3. Apply H_128 along output axis (`128` rows of this band) and scale rows by `svh`.
    let r0 = band * HAD;
    let svh_f: [f32; HAD] = std::array::from_fn(|i| read_f16(svh, r0 + i));
    let mut col_buf = [0.0f32; HAD];
    for c in 0..cols {
        for r in 0..HAD {
            col_buf[r] = slab[r * cols + c];
        }
        fwht128_inplace(&mut col_buf);
        for r in 0..HAD {
            slab[r * cols + c] = col_buf[r] * svh_f[r];
        }
    }
}

/// Unpack a full dense EXL3 matrix (`[trellis | suh | svh]`) in parallel 128-row bands directly into `Q8_0`
/// (34 bytes per 32 values), keeping peak temporary RAM to ~1.5 MB per Rayon thread.
pub fn unpack_dense_to_q8_0(src: &[u8], k2: u8, cols: usize, rows: usize) -> anyhow::Result<Vec<u8>> {
    ensure!(is_valid_k2(k2), "unsupported EXL3 k2={k2}");
    ensure!(cols % HAD == 0 && rows % HAD == 0, "EXL3 dense matrix dims {rows}x{cols} must be multiples of {HAD}");
    let tr_len = trellis_bytes(cols, rows, k2);
    let need = tr_len + 2 * (cols + rows);
    ensure!(src.len() >= need, "EXL3 dense tensor truncated ({} < {need})", src.len());

    let trellis = &src[..tr_len];
    let suh = &src[tr_len..tr_len + 2 * cols];
    let svh = &src[tr_len + 2 * cols..need];

    let row_q8_bytes = (cols / 32) * 34;
    let band_q8_bytes = HAD * row_q8_bytes;
    let mut out = vec![0u8; rows * row_q8_bytes];

    out.par_chunks_exact_mut(band_q8_bytes)
        .enumerate()
        .for_each_init(|| vec![0.0f32; HAD * cols], |slab, (band, dst_band)| {
            unpack_band_f32(trellis, suh, svh, k2, cols, band, slab);
            crate::strata_fmt::sk::quantize_q8_0(slab, dst_band);
        });

    Ok(out)
}

/// Unpack a full dense EXL3 matrix into row-major `f32[rows * cols]` (for testing / small matrices).
pub fn unpack_dense_to_f32(src: &[u8], k2: u8, cols: usize, rows: usize) -> anyhow::Result<Vec<f32>> {
    if !is_valid_k2(k2) {
        bail!("unsupported EXL3 k2={k2}");
    }
    ensure!(cols % HAD == 0 && rows % HAD == 0, "EXL3 dims {rows}x{cols} must be multiples of {HAD}");
    let tr_len = trellis_bytes(cols, rows, k2);
    let need = tr_len + 2 * (cols + rows);
    ensure!(src.len() >= need, "EXL3 tensor truncated ({} < {need})", src.len());
    let trellis = &src[..tr_len];
    let suh = &src[tr_len..tr_len + 2 * cols];
    let svh = &src[tr_len + 2 * cols..need];

    let mut out = vec![0.0f32; rows * cols];
    out.par_chunks_exact_mut(HAD * cols)
        .enumerate()
        .for_each(|(band, dst)| {
            unpack_band_f32(trellis, suh, svh, k2, cols, band, dst);
        });
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(state: &mut u64) -> u32 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*state >> 32) as u32
    }

    #[test]
    fn fwht128_is_self_inverse() {
        let orig: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.137).sin()).collect();
        let mut x = orig.clone();
        fwht128_inplace(&mut x);
        fwht128_inplace(&mut x);
        for (a, b) in orig.iter().zip(&x) {
            assert!((a - b).abs() < 1e-5, "{a} != {b}");
        }
    }

    #[test]
    fn mul1_table_matches_exact_formula() {
        let tbl = &*MUL1_TABLE;
        // State 0 -> x = 0 -> bsum = 0 -> f16(1024 * f16(0x1EEE) + f16(0xC931))
        let k_inv = f16::from_bits(0x1EEE).to_f64();
        let k_bias = f16::from_bits(0xC931).to_f64();
        assert_eq!(tbl[0], f16::from_f64(1024.0 * k_inv + k_bias).to_f32());
        // Spot check state 1: 0x83DCD12D -> bytes 0x2D + 0xD1 + 0xDC + 0x83 = 45 + 209 + 220 + 131 = 605
        assert_eq!(tbl[1], f16::from_f64((1024.0 + 605.0) * k_inv + k_bias).to_f32());
    }

    #[test]
    fn matvec_matmul_and_q8_unpack_match_reference_across_all_rates() {
        let (cols, rows) = (256usize, 128usize);
        let mut seed = 0xCAFE_BABEu64;
        for &k2 in &[2u8, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16] {
            let tr_len = trellis_bytes(cols, rows, k2);
            let mut blob = vec![0u8; tr_len + 2 * (cols + rows)];
            for b in &mut blob[..tr_len] {
                *b = (lcg(&mut seed) & 0xFF) as u8;
            }
            for i in 0..cols {
                let s = ((lcg(&mut seed) % 200) as f32 / 100.0 - 1.0) * 0.05;
                blob[tr_len + 2 * i..tr_len + 2 * i + 2].copy_from_slice(&f16::from_f32(s).to_le_bytes());
            }
            for i in 0..rows {
                let s = 0.5 + (lcg(&mut seed) % 100) as f32 / 100.0;
                let off = tr_len + 2 * cols + 2 * i;
                blob[off..off + 2].copy_from_slice(&f16::from_f32(s).to_le_bytes());
            }

            let w_ref = unpack_dense_to_f32(&blob, k2, cols, rows).unwrap();
            let x: Vec<f32> = (0..3 * cols).map(|i| ((i as f32) * 0.31).cos()).collect();

            // Reference matmul y_ref = W_ref @ x
            let mut y_ref = vec![0.0f32; 3 * rows];
            for t in 0..3 {
                for r in 0..rows {
                    let mut s = 0.0f32;
                    for c in 0..cols {
                        s += w_ref[r * cols + c] * x[t * cols + c];
                    }
                    y_ref[t * rows + r] = s;
                }
            }

            let spec = Exl3Slice {
                k2,
                trellis_off: 0,
                trellis_len: tr_len,
                suh_off: tr_len,
                svh_off: tr_len + 2 * cols,
            };

            // 1. On-the-fly single-token matvec
            let mut y_mv = vec![0.0f32; rows];
            matvec(spec, &blob, cols, rows, &x[..cols], &mut y_mv, 1.0);
            let max_err_mv = y_mv.iter().zip(&y_ref[..rows]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_err_mv < 1e-4, "k2={k2}: matvec max_err={max_err_mv}");

            // 2. On-the-fly batched matmul
            let mut y_mm = vec![0.0f32; 3 * rows];
            matmul(spec, &blob, cols, rows, &x, 3, &mut y_mm, 1.0);
            let max_err_mm = y_mm.iter().zip(&y_ref).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_err_mm < 1e-4, "k2={k2}: matmul max_err={max_err_mm}");

            // 3. Dense Q8_0 unpack accuracy
            let q8 = unpack_dense_to_q8_0(&blob, k2, cols, rows).unwrap();
            let mut row_f = vec![0.0f32; cols];
            let rb = (cols / 32) * 34;
            let mut max_q8_err = 0.0f32;
            for r in 0..rows {
                crate::quant::dequant_row(crate::quant::GgmlType::Q8_0, &q8[r * rb..(r + 1) * rb], &mut row_f);
                let dot: f32 = row_f.iter().zip(&x[..cols]).map(|(a, b)| a * b).sum();
                max_q8_err = max_q8_err.max((dot - y_ref[r]).abs());
            }
            assert!(max_q8_err < 2e-2, "k2={k2}: q8 max_err={max_q8_err}");
        }
    }

    #[test]
    fn remote_live_pack_parity_when_fixture_dir_set() {
        let Ok(dir) = std::env::var("STRATA_EXL3_PARITY_DIR") else { return };
        let dir = std::path::Path::new(&dir);
        let read_f32 = |p: &std::path::Path| -> Vec<f32> {
            std::fs::read(p).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
        };

        // 1. Live experts 0 (EXL3_K4 = 2.0 bpw) and 20 (EXL3_K5 = 2.5 bpw half-integer) from 2.18bpw.basalt
        let (latent, ff) = (768usize, 4096usize);
        let x: Vec<f32> = (0..latent).map(|i| ((i as f32) * 0.17).sin()).collect();
        for (eid, k2) in [(0usize, 4u8), (20, 5)] {
            let blob = std::fs::read(dir.join(format!("real_expert_{eid}_k{k2}.bin"))).unwrap();
            let yu_ref = read_f32(&dir.join(format!("ref_expert_{eid}_yu.f32")));
            let yd_ref = read_f32(&dir.join(format!("ref_expert_{eid}_yd.f32")));
            let up_tr = trellis_bytes(latent, ff, k2);
            let dn_tr = trellis_bytes(ff, latent, k2);
            let up_spec = Exl3Slice {
                k2,
                trellis_off: 0,
                trellis_len: up_tr,
                suh_off: up_tr + dn_tr,
                svh_off: up_tr + dn_tr + 2 * latent,
            };
            let dn_spec = Exl3Slice {
                k2,
                trellis_off: up_tr,
                trellis_len: dn_tr,
                suh_off: up_tr + dn_tr + 2 * latent + 2 * ff,
                svh_off: up_tr + dn_tr + 2 * latent + 4 * ff,
            };
            let mut yu = vec![0.0f32; ff];
            let mut yd = vec![0.0f32; latent];
            matvec(up_spec, &blob, latent, ff, &x, &mut yu, 1.0);
            matvec(dn_spec, &blob, ff, latent, &yu, &mut yd, 1.0);
            let err_u = yu.iter().zip(&yu_ref).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let err_d = yd.iter().zip(&yd_ref).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(err_u < 1e-4, "live expert {eid} (K{k2}) up max_err={err_u}");
            assert!(err_d < 1e-4, "live expert {eid} (K{k2}) down max_err={err_d}");
        }

        // 2. Live dense blk.0.gdp_out (EXL3_K12 = 6.0 bpw, 1536 -> 3072)
        let dense_blob = std::fs::read(dir.join("real_gdp_out_k12.bin")).unwrap();
        let y_ref = read_f32(&dir.join("ref_gdp_out_y.f32"));
        let (n_in, n_out, k2) = (1536usize, 3072usize, 12u8);
        let xd: Vec<f32> = (0..n_in).map(|i| ((i as f32) * 0.13).cos()).collect();
        let tr_len = trellis_bytes(n_in, n_out, k2);
        let spec = Exl3Slice { k2, trellis_off: 0, trellis_len: tr_len, suh_off: tr_len, svh_off: tr_len + 2 * n_in };
        let mut y_mv = vec![0.0f32; n_out];
        matvec(spec, &dense_blob, n_in, n_out, &xd, &mut y_mv, 1.0);
        let err_mv = y_mv.iter().zip(&y_ref).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(err_mv < 1e-4, "live dense gdp_out EXL3_K12 matvec max_err={err_mv}");

        let q8 = unpack_dense_to_q8_0(&dense_blob, k2, n_in, n_out).unwrap();
        let rb = (n_in / 32) * 34;
        let mut row_f = vec![0.0f32; n_in];
        let mut max_q8 = 0.0f32;
        for r in 0..n_out {
            crate::quant::dequant_row(crate::quant::GgmlType::Q8_0, &q8[r * rb..(r + 1) * rb], &mut row_f);
            let dot: f32 = row_f.iter().zip(&xd).map(|(a, b)| a * b).sum();
            max_q8 = max_q8.max((dot - y_ref[r]).abs());
        }
        assert!(max_q8 < 5e-2, "live dense gdp_out Q8_0 max_err={max_q8}");
    }
}
