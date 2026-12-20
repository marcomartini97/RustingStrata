//! Contiguous MQA rows. Gather the selected positions once for all sixteen query heads.
//! Turbo4 keeps the cache and attention in the rotated basis, like the Qwen kernels.
use crate::kv_turbo::{dequantize4, quantize4, rotate_forward, rotate_inverse};
use half::{f16, slice::HalfFloatSliceExt};
use rayon::prelude::*;

pub(super) enum Cache {
    Half(Vec<f16>),
    Q8(Vec<([i8; 32], f32)>),
    // Shared with CUDA: 128 rotated coordinates per block, followed by the f32 norm.
    Turbo(Vec<[u8; 68]>),
}
impl Cache {
    pub fn new(key: &str) -> anyhow::Result<Self> {
        let mode = std::env::var(key)
            .or_else(|_| std::env::var("STRATA_KV"))
            .unwrap_or_else(|_| "f16".into());
        Ok(match mode.as_str() {
            "f16" => Self::Half(vec![]),
            "q8" => Self::Q8(vec![]),
            "turbo4" => Self::Turbo(vec![]),
            _ => anyhow::bail!("unsupported NemoChonk KV type {mode}, choose f16, q8 or turbo4"),
        })
    }
    pub fn clear(&mut self) {
        match self {
            Self::Half(a) => a.clear(),
            Self::Q8(a) => a.clear(),
            Self::Turbo(a) => a.clear(),
        }
    }
    pub fn push(&mut self, x: &[f32]) {
        debug_assert_eq!(x.len(), 256);
        match self {
            Self::Half(a) => {
                let n = a.len();
                a.resize(n + 256, f16::ZERO);
                a[n..].convert_from_f32_slice(x);
            }
            Self::Q8(a) => {
                for group in x.chunks_exact(32) {
                    let scale = group.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.;
                    let inv = if scale == 0. { 0. } else { scale.recip() };
                    a.push((
                        std::array::from_fn(|i| (group[i] * inv).round_ties_even() as i8),
                        scale,
                    ));
                }
            }
            Self::Turbo(a) => {
                for group in x.chunks_exact(128) {
                    a.push(pack_turbo(group));
                }
            }
        }
    }
    pub(super) fn append_kv(keys: &mut Self, values: &mut Self, qkv: &[f32]) {
        let n = qkv.len() / 4608;
        if n >= 32
            && let (Self::Turbo(k), Self::Turbo(v)) = (&mut *keys, &mut *values)
        {
            let start = k.len();
            debug_assert_eq!(start, v.len());
            k.resize(start + 2 * n, [0; 68]);
            v.resize(start + 2 * n, [0; 68]);
            k[start..]
                .par_chunks_exact_mut(2)
                .zip(v[start..].par_chunks_exact_mut(2))
                .zip(qkv.par_chunks_exact(4608))
                .with_min_len(8)
                .for_each(|((k, v), z)| {
                    for (dst, src) in k.iter_mut().chain(v).zip(z[4096..].chunks_exact(128)) {
                        *dst = pack_turbo(src);
                    }
                });
            return;
        }
        for z in qkv.chunks_exact(4608) {
            keys.push(&z[4096..4352]);
            values.push(&z[4352..]);
        }
    }

    pub fn rotate(&self, x: &mut [f32], inverse: bool) {
        if matches!(self, Self::Turbo(_)) {
            for block in x.chunks_exact_mut(128) {
                let b = block.try_into().unwrap();
                if inverse {
                    rotate_inverse(b)
                } else {
                    rotate_forward(b)
                }
            }
        }
    }
    pub fn gather(&self, ids: &[usize], out: &mut Vec<f32>) {
        out.resize(ids.len() * 256, 0.);
        out.par_chunks_exact_mut(256)
            .with_min_len(32)
            .zip(ids)
            .for_each(|(o, &i)| self.unpack(i, o));
    }

    fn unpack(&self, i: usize, o: &mut [f32]) {
        match self {
            Self::Half(a) => a[i * 256..][..256].convert_to_f32_slice(o),
            Self::Q8(a) => {
                for (dst, (q, scale)) in o.chunks_exact_mut(32).zip(&a[i * 8..]) {
                    for (v, &code) in dst.iter_mut().zip(q) {
                        *v = code as f32 * scale;
                    }
                }
            }
            Self::Turbo(a) => {
                for (dst, block) in o.chunks_exact_mut(128).zip(&a[i * 2..]) {
                    let scale = f32::from_le_bytes(block[64..].try_into().unwrap());
                    dst.copy_from_slice(&dequantize4(block[..64].try_into().unwrap(), scale));
                }
            }
        }
    }

    // Split the history across workers. Reuse each unpacked key immediately
    // across all heads, keeping the softmax and V reductions in token order.
    pub(super) fn scores(&self, ids: &[usize], queries: &[f32]) -> Vec<[f32; 16]> {
        assert_eq!(queries.len(), 4096);
        ids.par_iter()
            .with_min_len(8)
            .map(|&i| {
                let mut key = [0.; 256];
                self.unpack(i, &mut key);
                std::array::from_fn(|h| super::dot(&queries[h * 256..][..256], &key) / 16.)
            })
            .collect()
    }
}

#[test]
fn sparse_gather_preserves_order_and_rotation() {
    for (mut c, tol) in [
        (Cache::Half(vec![]), 0.001),
        (Cache::Q8(vec![]), 0.01),
        (Cache::Turbo(vec![]), 0.14),
    ] {
        let x: Vec<_> = (0..256).map(|i| (i as f32 * 0.361).sin()).collect();
        c.push(&[0.; 256]);
        c.push(&x);
        let mut y = vec![];
        c.gather(&[1, 0, 1], &mut y);
        assert_eq!(&y[..256], &y[512..]);
        let queries: Vec<_> = (0..4096).map(|i| (i as f32 * 0.19).cos()).collect();
        let scores = c.scores(&[1, 0, 1], &queries);
        for (row, key) in scores.iter().zip(y.chunks_exact(256)) {
            for (&score, q) in row.iter().zip(queries.chunks_exact(256)) {
                assert_eq!(score, super::dot(q, key) / 16.);
            }
        }
        c.rotate(&mut y, true);
        assert!(y[256..512].iter().all(|&v| v == 0.));
        let err = x.iter().zip(&y).map(|(a, b)| (a - b).powi(2)).sum::<f32>();
        assert!((err / super::dot(&x, &x)).sqrt() < tol);
        c.clear();
        c.push(&[0.; 256]);
        c.gather(&[0], &mut y);
        assert_eq!(y, vec![0.; 256]);
    }
}

fn pack_turbo(group: &[f32]) -> [u8; 68] {
    let mut g: [f32; 128] = group.try_into().unwrap();
    let norm = super::dot(&g, &g).sqrt();
    rotate_forward(&mut g);
    let (codes, scale) = if norm == 0. {
        ([0; 64], 0.)
    } else {
        quantize4(&g, norm)
    };
    let mut block = [0; 68];
    block[..64].copy_from_slice(&codes);
    block[64..].copy_from_slice(&scale.to_le_bytes());
    block
}

#[test]
fn parallel_append_preserves_prefix_and_block_order() {
    let qkv: Vec<_> = (0..35 * 4608).map(|i| (i as f32 * 0.007).sin()).collect();
    let mut keys = Cache::Turbo(vec![]);
    let mut values = Cache::Turbo(vec![]);
    Cache::append_kv(&mut keys, &mut values, &qkv[..4608]);
    Cache::append_kv(&mut keys, &mut values, &qkv[4608..]);
    for (got, offset) in [(keys, 4096), (values, 4352)] {
        let mut want = Cache::Turbo(vec![]);
        for z in qkv.chunks_exact(4608) {
            want.push(&z[offset..][..256]);
        }
        let (Cache::Turbo(got), Cache::Turbo(want)) = (got, want) else {
            unreachable!()
        };
        assert_eq!(got, want);
    }
}
