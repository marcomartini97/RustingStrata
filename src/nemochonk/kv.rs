//! Contiguous MQA rows. Gather the selected positions once for all sixteen query heads.
//! Turbo4 keeps the cache and attention in the rotated basis, like the Qwen kernels.
use crate::kv_turbo::{dequantize4, quantize4, rotate_forward, rotate_inverse};
use half::{f16, slice::HalfFloatSliceExt};
use rayon::prelude::*;

/// Shared with CUDA.
#[derive(Clone, Copy)]
#[repr(C)]
pub(super) struct Q8([i8; 32], f32);

#[derive(Clone)]
pub(super) enum Cache {
    Half(Vec<f16>),
    Q8(Vec<Q8>),
    // Shared with CUDA: 128 rotated coordinates per block, followed by the f32 norm.
    Turbo(Vec<[u8; 68]>),
}
impl Cache {
    pub fn new(mode: &str) -> anyhow::Result<Self> {
        Ok(match mode {
            "f16" => Self::Half(vec![]),
            "q8" => Self::Q8(vec![]),
            "turbo4" => Self::Turbo(vec![]),
            _ => anyhow::bail!("unsupported NemoChonk KV type {mode}, choose f16, q8 or turbo4"),
        })
    }
    /// All rows as `nemo_attn_sel` reads them, and its `mode`.
    pub(super) fn rows(&self) -> (&[u8], i32) {
        fn bytes<T: Copy>(v: &[T]) -> &[u8] { unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), size_of_val(v)) } }
        match self {
            Self::Half(a) => (bytes(a), 0),
            Self::Turbo(a) => (bytes(a), 1),
            Self::Q8(a) => (bytes(a), 2),
        }
    }
    pub fn truncate(&mut self, tokens: usize) {
        match self {
            Self::Half(a) => a.truncate(tokens * 256),
            Self::Q8(a) => a.truncate(tokens * 8),
            Self::Turbo(a) => a.truncate(tokens * 2),
        }
    }
    pub fn holds(&mut self, p: &mut crate::engine::kv::Parts) {
        match self {
            Self::Half(a) => p.grows(a),
            Self::Q8(a) => p.grows(a),
            Self::Turbo(a) => p.grows(a),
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
                    a.push(Q8(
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

    pub(super) fn append_kv_split(keys: &mut Self, values: &mut Self, k_raw: &[f32], v_raw: &[f32]) {
        let n = k_raw.len() / 256;
        debug_assert_eq!(k_raw.len(), n * 256);
        debug_assert_eq!(v_raw.len(), n * 256);
        if let (Self::Turbo(k), Self::Turbo(v)) = (&mut *keys, &mut *values) {
            let start = k.len();
            debug_assert_eq!(start, v.len());
            k.resize(start + 2 * n, [0; 68]);
            v.resize(start + 2 * n, [0; 68]);
            for (dst, src) in k[start..].iter_mut().zip(k_raw.chunks_exact(128)) {
                *dst = pack_turbo(src);
            }
            for (dst, src) in v[start..].iter_mut().zip(v_raw.chunks_exact(128)) {
                *dst = pack_turbo(src);
            }
            return;
        }
        for (kr, vr) in k_raw.chunks_exact(256).zip(v_raw.chunks_exact(256)) {
            keys.push(kr);
            values.push(vr);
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
    #[cfg(test)]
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
                for (dst, Q8(q, scale)) in o.chunks_exact_mut(32).zip(&a[i * 8..]) {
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
    #[cfg(test)]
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

    /// Single-pass L1-tiled Flash-Attention decode for MQA (16 query heads, 1 KV head, hd=256).
    /// Eliminates the 2 MiB `values` gather buffer and 32 MiB L3 traffic per layer.
    pub(super) fn flash_decode(
        keys: &Self,
        values: &Self,
        ids: &[usize],
        queries: &[f32],
        out: &mut [f32],
    ) {
        debug_assert_eq!(queries.len(), 4096);
        debug_assert_eq!(out.len(), 4096);
        if ids.is_empty() {
            out.fill(0.0);
            return;
        }
        const MAX_CHUNK: usize = 128;
        let n_chunks = ids.len().div_ceil(MAX_CHUNK).max(1);
        let chunk_len = ids.len().div_ceil(n_chunks).min(MAX_CHUNK);
        // For small history (<= 128), run single-threaded directly in L1 without Rayon overhead.
        if ids.len() <= MAX_CHUNK {
            let mut m = [f32::NEG_INFINITY; 16];
            let mut l = [0.0f32; 16];
            let mut acc = [0.0f32; 4096];
            flash_chunk(keys, values, ids, queries, &mut m, &mut l, &mut acc);
            for h in 0..16 {
                let inv = if l[h] > 0.0 { l[h].recip() } else { 0.0 };
                let src = &acc[h * 256..(h + 1) * 256];
                let dst = &mut out[h * 256..(h + 1) * 256];
                for (d, &s) in dst.iter_mut().zip(src) {
                    *d = s * inv;
                }
            }
            return;
        }
        struct Partial {
            m: [f32; 16],
            l: [f32; 16],
            acc: [f32; 4096],
        }
        let partials: Vec<Partial> = ids
            .par_chunks(chunk_len)
            .map(|chunk| {
                let mut m = [f32::NEG_INFINITY; 16];
                let mut l = [0.0f32; 16];
                let mut acc = [0.0f32; 4096];
                flash_chunk(keys, values, chunk, queries, &mut m, &mut l, &mut acc);
                Partial { m, l, acc }
            })
            .collect();
        // Merge the <= 16 partials per head.
        for h in 0..16 {
            let mut mg = f32::NEG_INFINITY;
            for p in &partials {
                mg = mg.max(p.m[h]);
            }
            let mut lg = 0.0f32;
            let dst = &mut out[h * 256..(h + 1) * 256];
            dst.fill(0.0);
            for p in &partials {
                let s = (p.m[h] - mg).exp();
                lg += p.l[h] * s;
                let src = &p.acc[h * 256..(h + 1) * 256];
                axpy_256(dst, src, s);
            }
            let inv = if lg > 0.0 { lg.recip() } else { 0.0 };
            for v in dst.iter_mut() {
                *v *= inv;
            }
        }
    }
}

#[inline(always)]
fn axpy_256(dst: &mut [f32], src: &[f32], w: f32) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    unsafe {
        use std::arch::x86_64::*;
        let vw = _mm512_set1_ps(w);
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        for k in 0..16 {
            let d = _mm512_loadu_ps(dp.add(k * 16));
            let s = _mm512_loadu_ps(sp.add(k * 16));
            _mm512_storeu_ps(dp.add(k * 16), _mm512_fmadd_ps(vw, s, d));
        }
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
    for (d, &s) in dst.iter_mut().zip(src) {
        *d += w * s;
    }
}

#[inline(always)]
fn dot16_heads_256(queries: &[f32], key: &[f32; 256]) -> [f32; 16] {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    unsafe {
        use std::arch::x86_64::*;
        let kp = key.as_ptr();
        let qp = queries.as_ptr();
        let mut out = [0.0f32; 16];
        // Process 4 heads at a time so each 64-byte slice of `key` is loaded once per 4 heads.
        for hb in (0..16).step_by(4) {
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut a2 = _mm512_setzero_ps();
            let mut a3 = _mm512_setzero_ps();
            let q0 = qp.add(hb * 256);
            let q1 = qp.add((hb + 1) * 256);
            let q2 = qp.add((hb + 2) * 256);
            let q3 = qp.add((hb + 3) * 256);
            for k in (0..256).step_by(16) {
                let kv = _mm512_loadu_ps(kp.add(k));
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(q0.add(k)), kv, a0);
                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(q1.add(k)), kv, a1);
                a2 = _mm512_fmadd_ps(_mm512_loadu_ps(q2.add(k)), kv, a2);
                a3 = _mm512_fmadd_ps(_mm512_loadu_ps(q3.add(k)), kv, a3);
            }
            out[hb] = _mm512_reduce_add_ps(a0) * 0.0625;
            out[hb + 1] = _mm512_reduce_add_ps(a1) * 0.0625;
            out[hb + 2] = _mm512_reduce_add_ps(a2) * 0.0625;
            out[hb + 3] = _mm512_reduce_add_ps(a3) * 0.0625;
        }
        return out;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
    std::array::from_fn(|h| super::dot(&queries[h * 256..][..256], key) * 0.0625)
}

fn flash_chunk(
    keys: &Cache,
    values: &Cache,
    chunk: &[usize],
    queries: &[f32],
    m: &mut [f32; 16],
    l: &mut [f32; 16],
    acc: &mut [f32],
) {
    let n = chunk.len();
    debug_assert!(n <= 128);
    let mut scores = [[0.0f32; 128]; 16];
    let mut key = [0.0f32; 256];
    for (p, &id) in chunk.iter().enumerate() {
        keys.unpack(id, &mut key);
        let s = dot16_heads_256(queries, &key);
        for h in 0..16 {
            scores[h][p] = s[h];
        }
    }
    for h in 0..16 {
        let row = &mut scores[h][..n];
        let mut mx = f32::NEG_INFINITY;
        for &v in row.iter() {
            if v > mx {
                mx = v;
            }
        }
        let mut sum = 0.0f32;
        for v in row.iter_mut() {
            let e = (*v - mx).exp();
            *v = e;
            sum += e;
        }
        m[h] = mx;
        l[h] = sum;
    }
    let mut val = [0.0f32; 256];
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    unsafe {
        use std::arch::x86_64::*;
        let ap = acc.as_mut_ptr();
        for (p, &id) in chunk.iter().enumerate() {
            values.unpack(id, &mut val);
            // Keep the entire 256-float value row in 16 ZMM registers across all 16 heads.
            let v: [__m512; 16] = std::array::from_fn(|k| _mm512_loadu_ps(val.as_ptr().add(k * 16)));
            for h in 0..16 {
                let w = scores[h][p];
                if w == 0.0 {
                    continue;
                }
                let vw = _mm512_set1_ps(w);
                let dst = ap.add(h * 256);
                for k in 0..16 {
                    let cur = _mm512_loadu_ps(dst.add(k * 16));
                    _mm512_storeu_ps(dst.add(k * 16), _mm512_fmadd_ps(vw, v[k], cur));
                }
            }
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
    for (p, &id) in chunk.iter().enumerate() {
        values.unpack(id, &mut val);
        for h in 0..16 {
            let w = scores[h][p];
            if w != 0.0 {
                axpy_256(&mut acc[h * 256..(h + 1) * 256], &val, w);
            }
        }
    }
}

#[test]
fn flash_decode_matches_reference() {
    for (mut ks, mut vs) in [
        (Cache::Half(vec![]), Cache::Half(vec![])),
        (Cache::Q8(vec![]), Cache::Q8(vec![])),
        (Cache::Turbo(vec![]), Cache::Turbo(vec![])),
    ] {
        for i in 0..300 {
            let k: [f32; 256] = std::array::from_fn(|j| ((i * 17 + j * 3) as f32 * 0.07).sin());
            let v: [f32; 256] = std::array::from_fn(|j| ((i * 11 + j * 5) as f32 * 0.09).cos());
            ks.push(&k);
            vs.push(&v);
        }
        let mut q: Vec<f32> = (0..4096).map(|i| (i as f32 * 0.13).sin()).collect();
        ks.rotate(&mut q, false);
        let ids: Vec<usize> = (0..257).map(|i| (i * 7) % 300).collect();
        let rows = ks.scores(&ids, &q);
        let mut vals = vec![];
        vs.gather(&ids, &mut vals);
        let mut want = vec![0.0f32; 4096];
        for h in 0..16 {
            let mut s: Vec<f32> = rows.iter().map(|r| r[h]).collect();
            crate::ops::softmax(&mut s);
            for (v, w) in vals.chunks_exact(256).zip(s) {
                for (a, b) in want[h * 256..(h + 1) * 256].iter_mut().zip(v) {
                    *a += w * b;
                }
            }
        }
        let mut got = vec![0.0f32; 4096];
        Cache::flash_decode(&ks, &vs, &ids, &q, &mut got);
        for (a, b) in want.iter().zip(&got) {
            assert!((a - b).abs() < 1e-5, "flash_decode mismatch: want {a} vs got {b}");
        }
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
        c.truncate(0);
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
