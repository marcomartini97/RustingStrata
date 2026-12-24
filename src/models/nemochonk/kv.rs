//! Attention over selected rows on the CPU: 16 query heads of 256 values share one K/V head, so each row is unpacked once for
//! all of them. The rows are `engine::rows`; turbo4 ones stay in their rotated basis, like the Qwen kernels.
use crate::engine::rows::KvRows;
use rayon::prelude::*;

pub(super) type Cache = KvRows<256>;

/// Single-pass L1-tiled Flash-Attention decode for MQA (16 query heads, 1 KV head, hd=256).
/// Eliminates the 2 MiB `values` gather buffer and 32 MiB L3 traffic per layer.
pub(super) fn flash_decode(
    keys: &Cache,
    values: &Cache,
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
    std::array::from_fn(|h| crate::cpu::ops::dot(&queries[h * 256..][..256], key) * 0.0625)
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
        let rows: Vec<[f32; 16]> = gather(&ks, &ids).chunks_exact(256).map(|k| std::array::from_fn(|h| crate::cpu::ops::dot(&q[h * 256..][..256], k) / 16.)).collect();
        let vals = gather(&vs, &ids);
        let mut want = vec![0.0f32; 4096];
        for h in 0..16 {
            let mut s: Vec<f32> = rows.iter().map(|r| r[h]).collect();
            crate::cpu::ops::softmax(&mut s);
            for (v, w) in vals.chunks_exact(256).zip(s) {
                for (a, b) in want[h * 256..(h + 1) * 256].iter_mut().zip(v) {
                    *a += w * b;
                }
            }
        }
        let mut got = vec![0.0f32; 4096];
        flash_decode(&ks, &vs, &ids, &q, &mut got);
        for (a, b) in want.iter().zip(&got) {
            assert!((a - b).abs() < 1e-5, "flash_decode mismatch: want {a} vs got {b}");
        }
    }
}

// The rows of `ids` and the scores of all heads, one by one.
#[cfg(test)]
fn gather(c: &Cache, ids: &[usize]) -> Vec<f32> { ids.iter().flat_map(|&i| { let mut o = vec![0.; 256]; c.unpack(i, &mut o); o }).collect() }
