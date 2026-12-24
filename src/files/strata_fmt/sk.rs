//! Strata Quant (`.strata` v1.0/v1.1) `S_K` codecs, `Q8_ROW`, 64-wide Block-Hadamard (`fwht64`),
//! and conversion helpers to native GGML `Q8_0` / `Q4_0` rows.
//!
//! Matches `Niko1221/Strata` `tools/squant/codecs.py` bit-for-bit:
//!   Super-block = 256 weights = 4 sub-groups of 64 weights, 6-byte header (`f16 D`, `u8 u[4]`):
//!   - `code_id = 0` `S1.25`: 48 B  (6 B hdr + 40 B 4D-lattice 5-bit indices + 2 B fine nibble scales)
//!   - `code_id = 1` `S1.5` : 58 B  (6 B hdr + 52 B base-3 ternary, 5 trits/byte)
//!   - `code_id = 2` `S2_K` : 70 B  (6 B hdr + 64 B 2-bit symmetric half-integer `q - 1.5`)
//!   - `code_id = 3` `S3_K` : 102 B (6 B hdr + 64 B lo2 + 32 B hi1, `q - 3.5`)
//!   - `code_id = 4` `S4_K` : 134 B (6 B hdr + 128 B 4-bit nibbles, `q - 7.5`)
//!   - `code_id = 5` `S5_K` : 166 B (6 B hdr + 128 B lo4 + 32 B hi1, `q - 15.5`)
//!   - `code_id = 6` `S6_K` : 198 B (6 B hdr + 128 B lo4 + 64 B hi2, `q - 31.5`)
//!   - `code_id = 8` `S8_K` : 262 B (6 B hdr + 256 B signed `i8` in `[-127, 127]`)

use anyhow::{Context, bail};
use half::f16;

pub const QK_S: usize = 256;
pub const SUB_G: usize = 64;
pub const NUM_SUB: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SkCode {
    S125,
    S15,
    S2K,
    S3K,
    S4K,
    S5K,
    S6K,
    S8K,
}

impl SkCode {
    pub fn from_id(id: u8) -> anyhow::Result<Self> {
        Ok(match id {
            0 => Self::S125,
            1 => Self::S15,
            2 => Self::S2K,
            3 => Self::S3K,
            4 => Self::S4K,
            5 => Self::S5K,
            6 => Self::S6K,
            8 => Self::S8K,
            _ => bail!("unknown .strata S_K code_id {id}"),
        })
    }

    pub fn from_name(s: &str) -> Option<Self> {
        Some(match s {
            "S1.25" => Self::S125,
            "S1.5" => Self::S15,
            "S2_K" => Self::S2K,
            "S3_K" => Self::S3K,
            "S4_K" => Self::S4K,
            "S5_K" => Self::S5K,
            "S6_K" => Self::S6K,
            "S8_K" => Self::S8K,
            _ => return None,
        })
    }

    pub const fn id(self) -> u8 {
        match self {
            Self::S125 => 0,
            Self::S15 => 1,
            Self::S2K => 2,
            Self::S3K => 3,
            Self::S4K => 4,
            Self::S5K => 5,
            Self::S6K => 6,
            Self::S8K => 8,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::S125 => "S1.25",
            Self::S15 => "S1.5",
            Self::S2K => "S2_K",
            Self::S3K => "S3_K",
            Self::S4K => "S4_K",
            Self::S5K => "S5_K",
            Self::S6K => "S6_K",
            Self::S8K => "S8_K",
        }
    }

    pub const fn superblock_bytes(self) -> usize {
        match self {
            Self::S125 => 48,
            Self::S15 => 58,
            Self::S2K => 70,
            Self::S3K => 102,
            Self::S4K => 134,
            Self::S5K => 166,
            Self::S6K => 198,
            Self::S8K => 262,
        }
    }

    pub fn row_bytes(self, cols: usize) -> usize {
        debug_assert_eq!(cols % QK_S, 0);
        (cols / QK_S) * self.superblock_bytes()
    }
}

/// 32-entry 4D signed lattice codebook for `S1.25` (exact match to `S125_CODEBOOK` in `codecs.py`).
pub const S125_CODEBOOK: [[i8; 4]; 32] = [
    [-1, -1, -1, -1], [-1, -1, -1, 1], [-1, -1, 1, -1], [-1, -1, 1, 1],
    [-1, 1, -1, -1], [-1, 1, -1, 1], [-1, 1, 1, -1], [-1, 1, 1, 1],
    [1, -1, -1, -1], [1, -1, -1, 1], [1, -1, 1, -1], [1, -1, 1, 1],
    [1, 1, -1, -1], [1, 1, -1, 1], [1, 1, 1, -1], [1, 1, 1, 1],
    [2, 0, 0, 0], [-2, 0, 0, 0], [0, 2, 0, 0], [0, -2, 0, 0],
    [0, 0, 2, 0], [0, 0, -2, 0], [0, 0, 0, 2], [0, 0, 0, -2],
    [0, 0, 0, 0], [2, 2, 0, 0], [-2, -2, 0, 0], [0, 0, 2, 2],
    [0, 0, -2, -2], [2, -2, 0, 0], [0, 0, 2, -2], [2, 0, 2, 0],
];

/// Exact 4 KiB-aligned `(body_bytes, dn_offset)` for a `[n_latent, n_inter]` LatentMoE expert.
pub fn expert_body_bytes(gu: SkCode, dn: SkCode, n_latent: usize, n_inter: usize) -> (usize, usize) {
    assert!(n_latent % QK_S == 0 && n_inter % QK_S == 0);
    let sb_gu = (2 * n_inter * n_latent) / QK_S;
    let sb_dn = (n_latent * n_inter) / QK_S;
    let sq_xd_dn_bytes = n_inter * 2;
    let dn_offset = sq_xd_dn_bytes + sb_gu * gu.superblock_bytes();
    let raw_total = dn_offset + sb_dn * dn.superblock_bytes();
    ((raw_total + 4095) & !4095, dn_offset)
}

/// In-place normalized 64-wide Walsh-Hadamard transform (`H64 / 8.0`, self-inverse) on each 64-element block.
pub fn fwht64_inplace(x: &mut [f32]) {
    debug_assert_eq!(x.len() % 64, 0);
    for blk in x.chunks_exact_mut(64) {
        let mut h = 1usize;
        while h < 64 {
            let step = h * 2;
            for i in (0..64).step_by(step) {
                for j in i..i + h {
                    let a = blk[j];
                    let b = blk[j + h];
                    blk[j] = a + b;
                    blk[j + h] = a - b;
                }
            }
            h = step;
        }
        for v in blk.iter_mut() {
            *v *= 0.125; // 1 / sqrt(64)
        }
    }
}

#[inline]
fn unpack_header(blk: &[u8]) -> [f32; NUM_SUB] {
    let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
    [
        d * (blk[2] as f32 / 255.0),
        d * (blk[3] as f32 / 255.0),
        d * (blk[4] as f32 / 255.0),
        d * (blk[5] as f32 / 255.0),
    ]
}

/// Decode one `S_K` super-block (256 weights) into `dst`.
pub fn decode_sk_block(code: SkCode, blk: &[u8], dst: &mut [f32]) {
    debug_assert_eq!(blk.len(), code.superblock_bytes());
    debug_assert_eq!(dst.len(), QK_S);
    let eff = unpack_header(blk);
    let pl = &blk[6..];
    match code {
        SkCode::S8K => {
            for (g, &s) in eff.iter().enumerate() {
                let base = g * SUB_G;
                for i in 0..SUB_G {
                    dst[base + i] = (pl[base + i] as i8) as f32 * s;
                }
            }
        }
        SkCode::S2K => {
            for i in 0..64 {
                let b = pl[i];
                let idx = i * 4;
                for j in 0..4 {
                    let k = idx + j;
                    let q = ((b >> (2 * j)) & 0x03) as f32;
                    dst[k] = (q - 1.5) * eff[k / SUB_G];
                }
            }
        }
        SkCode::S3K => {
            let (p_lo, p_hi) = pl.split_at(64);
            for k in 0..QK_S {
                let lo = (p_lo[k / 4] >> (2 * (k & 3))) & 0x03;
                let hi = (p_hi[k / 8] >> (k & 7)) & 0x01;
                let q = (lo | (hi << 2)) as f32;
                dst[k] = (q - 3.5) * eff[k / SUB_G];
            }
        }
        SkCode::S4K => {
            for i in 0..128 {
                let b = pl[i];
                let k0 = i * 2;
                dst[k0] = ((b & 0x0F) as f32 - 7.5) * eff[k0 / SUB_G];
                dst[k0 + 1] = (((b >> 4) & 0x0F) as f32 - 7.5) * eff[(k0 + 1) / SUB_G];
            }
        }
        SkCode::S5K => {
            let (p_lo, p_hi) = pl.split_at(128);
            for k in 0..QK_S {
                let lo = (p_lo[k / 2] >> (4 * (k & 1))) & 0x0F;
                let hi = (p_hi[k / 8] >> (k & 7)) & 0x01;
                let q = (lo | (hi << 4)) as f32;
                dst[k] = (q - 15.5) * eff[k / SUB_G];
            }
        }
        SkCode::S6K => {
            let (p_lo, p_hi) = pl.split_at(128);
            for k in 0..QK_S {
                let lo = (p_lo[k / 2] >> (4 * (k & 1))) & 0x0F;
                let hi = (p_hi[k / 4] >> (2 * (k & 3))) & 0x03;
                let q = (lo | (hi << 4)) as f32;
                dst[k] = (q - 31.5) * eff[k / SUB_G];
            }
        }
        SkCode::S15 => {
            for (bi, &byte) in pl.iter().enumerate() {
                let mut x = if byte < 243 { byte as i32 } else { 0 };
                let base = bi * 5;
                for j in 0..5 {
                    let k = base + j;
                    if k < QK_S {
                        let trit = (x % 3) - 1;
                        dst[k] = trit as f32 * eff[k / SUB_G];
                    }
                    x /= 3;
                }
            }
        }
        SkCode::S125 => {
            let fb = &pl[40..42];
            let fine = [
                0.5 + (fb[0] & 0x0F) as f32 / 15.0,
                0.5 + ((fb[0] >> 4) & 0x0F) as f32 / 15.0,
                0.5 + (fb[1] & 0x0F) as f32 / 15.0,
                0.5 + ((fb[1] >> 4) & 0x0F) as f32 / 15.0,
            ];
            let scales = [eff[0] * fine[0], eff[1] * fine[1], eff[2] * fine[2], eff[3] * fine[3]];
            for grp in 0..8 {
                let p = &pl[grp * 5..(grp + 1) * 5];
                let mut bits = 0u64;
                for b in 0..5 {
                    bits |= (p[b] as u64) << (8 * b);
                }
                for j in 0..8 {
                    let idx = ((bits >> (5 * j)) & 0x1F) as usize;
                    let vec4 = S125_CODEBOOK[idx];
                    let base = (grp * 8 + j) * 4;
                    let s = scales[base / SUB_G];
                    for d in 0..4 {
                        dst[base + d] = vec4[d] as f32 * s;
                    }
                }
            }
        }
    }
}

/// Decode a contiguous `S_K` buffer (multiple of 256 elements) to `f32`.
pub fn decode_sk_row(code: SkCode, src: &[u8], dst: &mut [f32]) -> anyhow::Result<()> {
    anyhow::ensure!(dst.len() % QK_S == 0, "S_K row width {} is not a multiple of {QK_S}", dst.len());
    let sb = code.superblock_bytes();
    let want = (dst.len() / QK_S) * sb;
    anyhow::ensure!(src.len() == want, "{}: expected {want} bytes, got {}", code.name(), src.len());
    for (blk, out) in src.chunks_exact(sb).zip(dst.chunks_exact_mut(QK_S)) {
        decode_sk_block(code, blk, out);
    }
    Ok(())
}

/// Decode a `Q8_ROW` tensor (`[rows]` f32 scales followed by `[rows][cols]` signed i8 codes) into `f32`.
pub fn decode_q8_row(src: &[u8], rows: usize, cols: usize) -> anyhow::Result<Vec<f32>> {
    let scale_bytes = rows.checked_mul(4).context("Q8_ROW scale size overflow")?;
    let code_bytes = rows.checked_mul(cols).context("Q8_ROW code size overflow")?;
    let want = scale_bytes.checked_add(code_bytes).context("Q8_ROW total size overflow")?;
    anyhow::ensure!(src.len() == want, "Q8_ROW: expected {want} bytes for [{rows}, {cols}], got {}", src.len());
    let mut out = vec![0f32; rows * cols];
    let (scales, codes) = src.split_at(scale_bytes);
    for r in 0..rows {
        let s = f32::from_le_bytes(scales[r * 4..r * 4 + 4].try_into().unwrap());
        let dst = &mut out[r * cols..(r + 1) * cols];
        let q = &codes[r * cols..(r + 1) * cols];
        for (o, &v) in dst.iter_mut().zip(q) {
            *o = (v as i8) as f32 * s;
        }
    }
    Ok(out)
}

/// Quantize a slice of `f32` (multiple of 32) into GGML `Q8_0` blocks (34 bytes per 32 values).
pub fn quantize_q8_0(vals: &[f32], out: &mut [u8]) {
    debug_assert_eq!(vals.len() % 32, 0);
    debug_assert_eq!(out.len(), (vals.len() / 32) * 34);
    for (src, dst) in vals.chunks_exact(32).zip(out.chunks_exact_mut(34)) {
        let amax = src.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let d = amax / 127.0;
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        dst[..2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
        for (q, &v) in dst[2..].iter_mut().zip(src) {
            *q = (v * inv).round().clamp(-127.0, 127.0) as i8 as u8;
        }
    }
}

/// Quantize a slice of `f32` (multiple of 32) into GGML `Q4_0` blocks (18 bytes per 32 values).
pub fn quantize_q4_0(vals: &[f32], out: &mut [u8]) {
    debug_assert_eq!(vals.len() % 32, 0);
    debug_assert_eq!(out.len(), (vals.len() / 32) * 18);
    for (src, dst) in vals.chunks_exact(32).zip(out.chunks_exact_mut(18)) {
        let mut amax = 0.0f32;
        let mut max_v = 0.0f32;
        for &v in src {
            if v.abs() > amax {
                amax = v.abs();
                max_v = v;
            }
        }
        let d = max_v / -8.0;
        let inv = if d != 0.0 { 1.0 / d } else { 0.0 };
        dst[..2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
        for j in 0..16 {
            let x0 = ((src[j] * inv + 8.5).floor() as i32).clamp(0, 15) as u8;
            let x1 = ((src[j + 16] * inv + 8.5).floor() as i32).clamp(0, 15) as u8;
            dst[2 + j] = x0 | (x1 << 4);
        }
    }
}

/// Encode `f32` values (multiple of 256) into `S_K` bytes (matches `encode_sk` in `codecs.py`, for testing).
#[cfg(test)]
pub fn encode_sk_test(vals: &[f32], code: SkCode) -> Vec<u8> {
    assert_eq!(vals.len() % QK_S, 0);
    let n_sb = vals.len() / QK_S;
    let sb = code.superblock_bytes();
    let mut out = vec![0u8; n_sb * sb];
    for (bi, (src, dst)) in vals.chunks_exact(QK_S).zip(out.chunks_exact_mut(sb)).enumerate() {
        let _ = bi;
        let sub_scale = |max_q: f32| -> (f16, [u8; 4], [f32; 4]) {
            let mut amax = [0f32; 4];
            for g in 0..4 {
                amax[g] = src[g * 64..(g + 1) * 64].iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            }
            let amax_sb = amax.iter().copied().fold(0.0f32, f32::max);
            let d = f16::from_f32(amax_sb / max_q);
            let d_f32 = d.to_f32();
            let mut u = [0u8; 4];
            let mut eff = [0f32; 4];
            for g in 0..4 {
                let mut ug = if amax_sb > 0.0 { (amax[g] / amax_sb * 255.0).round().clamp(0.0, 255.0) as u8 } else { 0 };
                if amax[g] > 0.0 && ug == 0 { ug = 1; }
                u[g] = ug;
                eff[g] = d_f32 * (ug as f32 / 255.0);
            }
            (d, u, eff)
        };
        let write_hdr = |dst: &mut [u8], d: f16, u: [u8; 4]| {
            dst[..2].copy_from_slice(&d.to_le_bytes());
            dst[2..6].copy_from_slice(&u);
        };
        match code {
            SkCode::S8K => {
                let (d, u, eff) = sub_scale(127.0);
                write_hdr(dst, d, u);
                for k in 0..QK_S {
                    let s = eff[k / 64];
                    let q = if s > 0.0 { (src[k] / s).round().clamp(-127.0, 127.0) as i8 } else { 0 };
                    dst[6 + k] = q as u8;
                }
            }
            SkCode::S2K | SkCode::S3K | SkCode::S4K | SkCode::S5K | SkCode::S6K => {
                let bits: u32 = match code {
                    SkCode::S2K => 2, SkCode::S3K => 3, SkCode::S4K => 4, SkCode::S5K => 5, SkCode::S6K => 6,
                    _ => unreachable!(),
                };
                let levels = (1u32 << bits) as f32;
                let half = (levels - 1.0) * 0.5;
                let (d, u, eff) = sub_scale(half);
                write_hdr(dst, d, u);
                let mut qs = [0u8; QK_S];
                for k in 0..QK_S {
                    let s = eff[k / 64];
                    let q = if s > 0.0 { (src[k] / s + half + 0.5).floor().clamp(0.0, levels - 1.0) as u8 } else { 0 };
                    qs[k] = q;
                }
                let pl = &mut dst[6..];
                match bits {
                    2 => for i in 0..64 {
                        pl[i] = qs[4 * i] | (qs[4 * i + 1] << 2) | (qs[4 * i + 2] << 4) | (qs[4 * i + 3] << 6);
                    },
                    3 => {
                        for i in 0..64 {
                            pl[i] = (qs[4 * i] & 3) | ((qs[4 * i + 1] & 3) << 2) | ((qs[4 * i + 2] & 3) << 4) | ((qs[4 * i + 3] & 3) << 6);
                        }
                        for i in 0..32 {
                            let mut b = 0u8;
                            for j in 0..8 { b |= ((qs[8 * i + j] >> 2) & 1) << j; }
                            pl[64 + i] = b;
                        }
                    }
                    4 => for i in 0..128 { pl[i] = (qs[2 * i] & 0xF) | ((qs[2 * i + 1] & 0xF) << 4); },
                    5 => {
                        for i in 0..128 { pl[i] = (qs[2 * i] & 0xF) | ((qs[2 * i + 1] & 0xF) << 4); }
                        for i in 0..32 {
                            let mut b = 0u8;
                            for j in 0..8 { b |= ((qs[8 * i + j] >> 4) & 1) << j; }
                            pl[128 + i] = b;
                        }
                    }
                    6 => {
                        for i in 0..128 { pl[i] = (qs[2 * i] & 0xF) | ((qs[2 * i + 1] & 0xF) << 4); }
                        for i in 0..64 {
                            pl[128 + i] = ((qs[4 * i] >> 4) & 3) | (((qs[4 * i + 1] >> 4) & 3) << 2) | (((qs[4 * i + 2] >> 4) & 3) << 4) | (((qs[4 * i + 3] >> 4) & 3) << 6);
                        }
                    }
                    _ => unreachable!(),
                }
            }
            SkCode::S15 => {
                let (d, u, eff) = sub_scale(1.0);
                write_hdr(dst, d, u);
                let mut trits = [1u8; 260];
                for k in 0..QK_S {
                    let s = eff[k / 64];
                    let q = if s > 0.0 { (src[k] / s).round().clamp(-1.0, 1.0) as i8 } else { 0 };
                    trits[k] = (q + 1) as u8;
                }
                let pow3 = [1u8, 3, 9, 27, 81];
                for i in 0..52 {
                    let mut v = 0u8;
                    for j in 0..5 { v += trits[5 * i + j] * pow3[j]; }
                    dst[6 + i] = v;
                }
            }
            SkCode::S125 => {
                let (d, u, eff) = sub_scale(2.0);
                write_hdr(dst, d, u);
                let mut idxs = [0u8; 64];
                for g4 in 0..64 {
                    let s = eff[g4 / 16];
                    let mut best = 0usize;
                    let mut best_err = f32::INFINITY;
                    for (ci, cb) in S125_CODEBOOK.iter().enumerate() {
                        let mut err = 0f32;
                        for j in 0..4 {
                            let diff = src[g4 * 4 + j] - cb[j] as f32 * s;
                            err += diff * diff;
                        }
                        if err < best_err { best_err = err; best = ci; }
                    }
                    idxs[g4] = best as u8;
                }
                let pl = &mut dst[6..];
                for grp in 0..8 {
                    let mut bits = 0u64;
                    for j in 0..8 { bits |= (idxs[grp * 8 + j] as u64) << (5 * j); }
                    for b in 0..5 { pl[grp * 5 + b] = ((bits >> (8 * b)) & 0xFF) as u8; }
                }
                // Fine multiplier 1.0 => (1.0 - 0.5) * 15 = 7.5 => 8 (~1.033) or 7 (~0.967)
                pl[40] = 0x77;
                pl[41] = 0x77;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expert_body_sizes_match_strata_spec() {
        let cases = [
            (SkCode::S125, SkCode::S125, 1_331_200usize),
            (SkCode::S15, SkCode::S15, 1_609_728),
            (SkCode::S2K, SkCode::S2K, 1_941_504),
            (SkCode::S2K, SkCode::S3K, 2_236_416),
            (SkCode::S3K, SkCode::S3K, 2_826_240),
            (SkCode::S3K, SkCode::S4K, 3_121_152),
            (SkCode::S4K, SkCode::S4K, 3_710_976),
            (SkCode::S4K, SkCode::S5K, 4_005_888),
            (SkCode::S5K, SkCode::S6K, 4_890_624),
            (SkCode::S6K, SkCode::S8K, 6_070_272),
        ];
        for (gu, dn, want) in cases {
            let (got, _) = expert_body_bytes(gu, dn, 1536, 1536);
            assert_eq!(got, want, "{gu:?}+{dn:?}");
        }
    }

    #[test]
    fn fwht64_is_self_inverse() {
        let orig: Vec<f32> = (0..128).map(|i| (i as f32 * 0.13).sin()).collect();
        let mut x = orig.clone();
        fwht64_inplace(&mut x);
        fwht64_inplace(&mut x);
        for (a, b) in orig.iter().zip(&x) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
    }

    #[test]
    fn all_sk_codecs_decode_accurately() {
        let vals: Vec<f32> = (0..512).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.02).collect();
        for (code, min_corr) in [
            (SkCode::S8K, 0.9999f32),
            (SkCode::S6K, 0.9995),
            (SkCode::S5K, 0.998),
            (SkCode::S4K, 0.99),
            (SkCode::S3K, 0.96),
            (SkCode::S2K, 0.85),
            (SkCode::S15, 0.75),
            (SkCode::S125, 0.70),
        ] {
            let enc = encode_sk_test(&vals, code);
            let mut dec = vec![0f32; vals.len()];
            decode_sk_row(code, &enc, &mut dec).unwrap();
            let dot: f32 = vals.iter().zip(&dec).map(|(a, b)| a * b).sum();
            let na: f32 = vals.iter().map(|a| a * a).sum::<f32>().sqrt();
            let nb: f32 = dec.iter().map(|b| b * b).sum::<f32>().sqrt();
            let corr = dot / (na * nb);
            assert!(corr >= min_corr, "{code:?}: corr {corr} < {min_corr}");
        }
    }
}
