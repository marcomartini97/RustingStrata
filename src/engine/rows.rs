//! The K or V rows of a sequence in host memory, in one of the `--kv` formats. A model's attention reads them with `unpack`,
//! or gives the bytes to a kernel.
use crate::{engine::kv::Parts, quant::kv_turbo::{dequantize4, quantize4, rotate_forward, rotate_inverse}, cpu::ops::dot};
use half::{f16, slice::HalfFloatSliceExt};
use rayon::prelude::*;

/// 32 values and their scale, as the GPU reads them.
#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct Q8([i8; 32], f32);

/// 128 rotated values in 4 bits, followed by their norm as f32, as the GPU reads them.
pub(crate) type Turbo4 = [u8; 68];

/// Rows of `W` values, a multiple of 128.
#[derive(Clone)]
pub(crate) enum KvRows<const W: usize> { Half(Vec<f16>), Q8(Vec<Q8>), Turbo(Vec<Turbo4>) }

impl<const W: usize> KvRows<W> {
    /// `mode`: a value of `--kv`.
    pub fn new(mode: &str) -> anyhow::Result<Self> {
        Ok(match mode {
            "f16" => Self::Half(vec![]),
            "q8" => Self::Q8(vec![]),
            "turbo4" => Self::Turbo(vec![]),
            _ => anyhow::bail!("this model does not take the KV type {mode}, choose f16, q8 or turbo4"),
        })
    }
    /// All rows as bytes, and their format for `Backend::kv_rows_pack` and the attention kernels: 0 f16, 1 turbo4, 2 q8.
    pub fn rows(&self) -> (&[u8], i32) {
        fn bytes<T: Copy>(v: &[T]) -> &[u8] { unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), size_of_val(v)) } }
        match self {
            Self::Half(a) => (bytes(a), 0),
            Self::Turbo(a) => (bytes(a), 1),
            Self::Q8(a) => (bytes(a), 2),
        }
    }
    pub fn truncate(&mut self, tokens: usize) {
        match self {
            Self::Half(a) => a.truncate(tokens * W),
            Self::Q8(a) => a.truncate(tokens * (W / 32)),
            Self::Turbo(a) => a.truncate(tokens * (W / 128)),
        }
    }
    pub fn holds(&mut self, p: &mut Parts) {
        match self {
            Self::Half(a) => p.grows(a),
            Self::Q8(a) => p.grows(a),
            Self::Turbo(a) => p.grows(a),
        }
    }
    /// Appends a row.
    pub fn push(&mut self, x: &[f32]) {
        debug_assert_eq!(x.len(), W);
        match self {
            Self::Half(a) => {
                let n = a.len();
                a.resize(n + W, f16::ZERO);
                a[n..].convert_from_f32_slice(x);
            }
            Self::Q8(a) => a.extend(x.chunks_exact(32).map(|group| {
                let scale = group.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.;
                let inv = if scale == 0. { 0. } else { scale.recip() };
                Q8(std::array::from_fn(|i| (group[i] * inv).round_ties_even() as i8), scale)
            })),
            Self::Turbo(a) => a.extend(x.chunks_exact(128).map(pack_turbo)),
        }
    }
    /// Appends the `W` values from column `at` on of each row of `x`, which has `stride` columns. Packing many turbo4 rows
    /// is worth all cores.
    pub fn append(&mut self, x: &[f32], stride: usize, at: usize) {
        let n = x.len() / stride;
        if let Self::Turbo(a) = self && n >= 32 {
            let start = a.len();
            a.resize(start + n * (W / 128), [0; 68]);
            a[start..].par_chunks_exact_mut(W / 128).zip(x.par_chunks_exact(stride)).with_min_len(8)
                .for_each(|(dst, x)| for (d, group) in dst.iter_mut().zip(x[at..].chunks_exact(128)) { *d = pack_turbo(group); });
            return;
        }
        for x in x.chunks_exact(stride) { self.push(&x[at..][..W]); }
    }

    /// Turbo4 rows are stored rotated, 128 values at a time: turns queries into that basis, or sums of rows back.
    pub fn rotate(&self, x: &mut [f32], inverse: bool) {
        if !matches!(self, Self::Turbo(_)) { return; }
        for block in x.chunks_exact_mut(128) {
            let b = block.try_into().unwrap();
            if inverse { rotate_inverse(b) } else { rotate_forward(b) }
        }
    }

    /// Row `i`, rotated if the rows are.
    pub fn unpack(&self, i: usize, o: &mut [f32]) {
        match self {
            Self::Half(a) => a[i * W..][..W].convert_to_f32_slice(o),
            Self::Q8(a) => {
                for (dst, Q8(q, scale)) in o.chunks_exact_mut(32).zip(&a[i * (W / 32)..]) {
                    for (v, &code) in dst.iter_mut().zip(q) { *v = code as f32 * scale; }
                }
            }
            Self::Turbo(a) => {
                for (dst, block) in o.chunks_exact_mut(128).zip(&a[i * (W / 128)..]) {
                    let scale = f32::from_le_bytes(block[64..].try_into().unwrap());
                    dst.copy_from_slice(&dequantize4(block[..64].try_into().unwrap(), scale));
                }
            }
        }
    }
}

fn pack_turbo(group: &[f32]) -> Turbo4 {
    let mut g: [f32; 128] = group.try_into().unwrap();
    let norm = dot(&g, &g).sqrt();
    rotate_forward(&mut g);
    let (codes, scale) = if norm == 0. { ([0; 64], 0.) } else { quantize4(&g, norm) };
    let mut block = [0; 68];
    block[..64].copy_from_slice(&codes);
    block[64..].copy_from_slice(&scale.to_le_bytes());
    block
}

#[cfg(test)]
mod tests {
    use super::*;
    const W: usize = 256;

    /// A row comes back as it was within what its format can hold, also after others and after a cut.
    #[test]
    fn rows_come_back() {
        for (mode, tol) in [("f16", 0.001), ("q8", 0.01), ("turbo4", 0.14)] {
            let mut c = KvRows::<W>::new(mode).unwrap();
            let x: Vec<f32> = (0..W).map(|i| (i as f32 * 0.361).sin()).collect();
            c.push(&[0.; W]);
            c.push(&x);
            let mut y = vec![0.; W];
            c.unpack(1, &mut y);
            c.rotate(&mut y, true);
            let err = x.iter().zip(&y).map(|(a, b)| (a - b).powi(2)).sum::<f32>();
            assert!((err / dot(&x, &x)).sqrt() < tol, "{mode}");
            c.unpack(0, &mut y);
            assert_eq!(y, [0.; W]);
            c.truncate(1);
            c.push(&x);
            c.unpack(1, &mut y);
            c.rotate(&mut y, true);
            assert!((x.iter().zip(&y).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / dot(&x, &x)).sqrt() < tol, "{mode} after a cut");
            c.truncate(0);
            assert!(c.rows().0.is_empty());
        }
    }

    #[test]
    fn many_rows_are_packed_like_single_ones() {
        const STRIDE: usize = 700;
        let x: Vec<f32> = (0..35 * STRIDE).map(|i| (i as f32 * 0.007).sin()).collect();
        for mode in ["f16", "q8", "turbo4"] {
            let (mut got, mut want) = (KvRows::<W>::new(mode).unwrap(), KvRows::<W>::new(mode).unwrap());
            got.append(&x[..STRIDE], STRIDE, 300);
            got.append(&x[STRIDE..], STRIDE, 300);
            for z in x.chunks_exact(STRIDE) { want.push(&z[300..][..W]); }
            assert!(got.rows() == want.rows(), "{mode}");
        }
    }
}
