//! Optional resident copies of the hot Qwen4, LFM3, and Nanbeige projections in the eight-row CPU layout.
//! The file mapping stays intact. The OS can reclaim the original pages as they go cold.
use super::{avx2, GgmlType, Q5_X8_BLOCK, Q6_X8_BLOCK, Q8K, Q8_X8_BLOCK, Tensor, X8_BLOCK};
use crate::weights::Weights;
use rayon::prelude::*;
use std::collections::HashMap;

#[derive(Default)]
pub(crate) struct Cache {
    // Include the view shape. A fused matrix and the first projection share a base address.
    matrices: HashMap<(usize, usize, usize), Matrix>,
    pub(crate) bytes: usize,
}

impl Cache {
    pub(crate) fn load(w: &Weights, layers: usize) -> Self {
        let mb = std::env::var("STRATA_CPU_PACK_MB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
        let mut cache = Self::default();
        if mb == 0 || super::prefer_shared_int() || avx2::has_avx512_vl()
            || std::env::var_os("STRATA_SCALAR").is_some() || std::env::var_os("STRATA_AVX512").is_some()
            || std::env::var("STRATA_Q4K_X8").as_deref() == Ok("0") { return cache; }
        let budget = mb.saturating_mul(1 << 20);
        let start = std::time::Instant::now();
        let mut add = |t: Tensor| {
            let key = (t.data.as_ptr() as usize, t.rows, t.cols);
            if cache.matrices.contains_key(&key) { return; }
            if let Some(matrix) = Matrix::pack(t, budget - cache.bytes) {
                cache.bytes += matrix.data.len();
                cache.matrices.insert(key, matrix);
            }
        };
        // Pack per-layer projections first (looped models read them multiple times per token), then the output head.
        // Leave the large, sparsely accessed expert and embedding tables in the file.
        for il in 0..layers {
            for name in [
                "attn_qkv.weight", "attn_gate.weight", "ssm_out.weight", "ssm_beta.weight", "ssm_alpha.weight",
                "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                "hc_attn_down.weight", "hc_attn_up.weight", "hc_ffn_down.weight", "hc_ffn_up.weight",
                // Dense models (LFM3, Nanbeige): short convolutions and FFNs are most of the bytes a token reads.
                "shortconv.in_proj.weight", "shortconv.out_proj.weight",
                "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
            ] {
                if let Ok(t) = w.layer(il, name) { add(t); }
            }
        }
        for name in ["output.weight", "output_hc_down.weight", "output_hc_up.weight"] {
            if let Ok(t) = w.get(name) { add(t); }
        }
        if cache.bytes > 0 {
            crate::say!("fast CPU: packed {} MiB of dense weights in {:.2} s", cache.bytes >> 20, start.elapsed().as_secs_f32());
        }
        cache
    }

    pub(crate) fn get(&self, t: &Tensor) -> Option<&Matrix> {
        if self.matrices.is_empty() || !matches!(t.ty, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Q8_0) { return None; }
        self.matrices.get(&(t.data.as_ptr() as usize, t.rows, t.cols)).filter(|m| m.ty == t.ty)
    }
}

pub(crate) struct Matrix {
    ty: GgmlType,
    tile: usize,
    data: Vec<u8>,
}

impl Matrix {
    pub(crate) fn pack(t: Tensor, budget: usize) -> Option<Self> {
        if t.cols == 0 || t.rows == 0 || t.rows % 8 != 0 || t.cols % 256 != 0 { return None; }
        let (tile, pack) = match t.ty {
            GgmlType::Q4K => (t.cols / 256 * X8_BLOCK, avx2::repack_q4k_x8 as fn(&[u8], usize, &mut [u8])),
            GgmlType::Q5K => (t.cols / 256 * Q5_X8_BLOCK, avx2::repack_q5k_x8 as fn(&[u8], usize, &mut [u8])),
            GgmlType::Q6K => (t.cols / 256 * Q6_X8_BLOCK, avx2::repack_q6k_x8 as fn(&[u8], usize, &mut [u8])),
            GgmlType::Q8_0 => (t.cols / 32 * Q8_X8_BLOCK, avx2::repack_q8_0_x8 as fn(&[u8], usize, &mut [u8])),
            _ => return None,
        };
        // All tile strides are multiples of 32. Align the first one so vector
        // loads never straddle a cache line. Include the padding in the cap.
        let bytes = tile.checked_mul(t.rows / 8)?.checked_add(31)?;
        if bytes > budget { return None; }
        let rb = t.row_bytes();
        if t.data.len() < rb.checked_mul(t.rows)? { return None; }
        let mut data = Vec::new();
        data.try_reserve_exact(bytes).ok()?;
        data.resize(bytes, 0);
        let start = data.as_ptr().align_offset(32);
        data[start..start + bytes - 31].par_chunks_mut(tile).zip(t.data.par_chunks_exact(8 * rb))
            .for_each(|(out, rows)| pack(rows, rb, out));
        Some(Self { ty: t.ty, tile, data })
    }

    fn tiles(&self) -> &[u8] {
        let start = self.data.as_ptr().align_offset(32);
        &self.data[start..start + self.data.len() - 31]
    }

    pub(crate) fn mv(&self, x: &[Q8K], scale: f32, out: &mut [f32]) {
        out.par_chunks_mut(32).zip(self.tiles().par_chunks(4 * self.tile)).for_each(|(ys, tiles)| {
            for (dst, tile) in ys.chunks_exact_mut(8).zip(tiles.chunks_exact(self.tile)) {
                let [v] = match self.ty {
                    GgmlType::Q4K => avx2::q4k_x8::<1, false>(tile, [x]),
                    GgmlType::Q5K => avx2::q5k_x8::<1, false>(tile, [x]),
                    GgmlType::Q6K => avx2::k16_x8::<1, false, 32, Q6_X8_BLOCK>(tile, [x]),
                    GgmlType::Q8_0 => avx2::q8_0_x8::<1, false>(tile, [x]),
                    _ => unreachable!(),
                };
                for (y, val) in dst.iter_mut().zip(v) { *y = val * scale; }
            }
        });
    }

    pub(crate) fn mm(&self, xs: &[Vec<Q8K>], scale: f32) -> Vec<Vec<f32>> {
        let tiles = self.tiles();
        let rows = tiles.len() / self.tile * 8;
        let n = xs.len();
        let mut out = vec![0.0; rows * n];
        out.par_chunks_mut(8 * n).zip(tiles.par_chunks(self.tile)).for_each(|(ys, tile)| {
            match self.ty {
                GgmlType::Q4K => avx2::tile_mm(tile, xs, scale, ys, avx2::q4k_x8::<3, false>, avx2::q4k_x8::<1, false>),
                GgmlType::Q5K => avx2::tile_mm(tile, xs, scale, ys, avx2::q5k_x8::<3, false>, avx2::q5k_x8::<1, false>),
                GgmlType::Q6K => avx2::tile_mm(tile, xs, scale, ys, avx2::k16_x8::<4, false, 32, Q6_X8_BLOCK>, avx2::k16_x8::<1, false, 32, Q6_X8_BLOCK>),
                GgmlType::Q8_0 => avx2::tile_mm(tile, xs, scale, ys, avx2::q8_0_x8::<4, false>, avx2::q8_0_x8::<1, false>),
                _ => unreachable!(),
            }
        });
        (0..n).into_par_iter().map(|j| (0..rows).map(|r| out[r * n + j]).collect()).collect()
    }
}

#[test]
fn packed_views_respect_budget_and_match_row_dots() {
    let rows = 40;
    for (ty, cols) in [(GgmlType::Q4K, 256), (GgmlType::Q4K, 2048), (GgmlType::Q5K, 512), (GgmlType::Q6K, 512), (GgmlType::Q8_0, 8192)] {
        let rb = ty.row_bytes(cols as u64);
        let mut bytes: Vec<_> = (0..rb * rows).map(|i| (i * 73 + i / 97) as u8).collect();
        for (i, b) in bytes.chunks_exact_mut(ty.block_bytes()).enumerate() {
            if ty == GgmlType::Q6K {
                b[209] = 0x20 + (i % 24) as u8;
            } else {
                b[1] = 0x20 + (i % 24) as u8;
                if matches!(ty, GgmlType::Q4K | GgmlType::Q5K) { b[3] = 0x26; }
            }
        }
        let t = Tensor { ty, cols, rows, data: &bytes, scale: 0.75 };
        let packed = Matrix::pack(t, usize::MAX).unwrap();
        assert_eq!(packed.tiles().as_ptr().align_offset(32), 0);
        assert!(Matrix::pack(t, packed.data.len() - 1).is_none());
        assert!(Matrix::pack(Tensor { rows: 4, ..t }, usize::MAX).is_none());
        let xs: Vec<_> = (0..7).map(|j| super::quantize_q8k(&(0..cols)
            .map(|i| ((i * 31 + 17 * j) % 97) as f32 * 0.3 - 10.0).collect::<Vec<_>>())).collect();
        let batch = packed.mm(&xs, t.scale);
        let dot = match ty {
            GgmlType::Q4K => super::dot_q4k,
            GgmlType::Q5K => super::dot_q5k,
            GgmlType::Q6K => super::dot_q6k,
            _ => super::dot_q8_0,
        };
        for (j, x) in xs.iter().enumerate() {
            let mut y = vec![0.0; rows];
            packed.mv(x, t.scale, &mut y);
            for (r, row) in bytes.chunks_exact(rb).enumerate() {
                let expected = (dot(row, x) * t.scale).to_bits();
                assert_eq!((y[r].to_bits(), batch[j][r].to_bits()), (expected, expected), "{ty:?} {r} {j}");
            }
        }
    }
}
