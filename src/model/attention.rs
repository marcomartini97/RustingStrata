//! CPU attention over the selected cache positions, after normalization and RoPE.
use crate::ops;
use rayon::prelude::*;

// Qwen4 has eight queries per KV head, Nanbeige six, LFM3 four.
const HEADS: usize = 4;
const DIM: usize = 256;
const SMALL_DIM: usize = 128;
const CELLS: usize = 8;

/// Vectorize across independent heads and positions, keeping every sum in
/// dimension order. Only the small query block needs transposing.
fn queries<const D: usize>(q: &[f32]) -> [[f32; HEADS]; D] {
    std::array::from_fn(|j| std::array::from_fn(|h| q[h * D + j]))
}

#[inline(always)]
fn dots<const D: usize>(q: &[[f32; HEADS]; D], keys: [&[f32; D]; CELLS]) -> [[f32; HEADS]; CELLS] {
    let mut scores = [[0.0; HEADS]; CELLS];
    for j in 0..D {
        for t in 0..CELLS {
            for h in 0..HEADS { scores[t][h] += q[j][h] * keys[t][j]; }
        }
    }
    scores
}

/// Vectorize across the eight cache positions (one AVX2 register per head), keeping every sum
/// in exact dimension order for bit-identical results with any query group size `H`.
#[inline(always)]
fn dots_h<const H: usize, const D: usize>(qs: &[f32], keys: [&[f32; D]; CELLS]) -> [[f32; CELLS]; H] {
    let mut scores = [[0.0; CELLS]; H];
    for j in 0..D {
        let kj: [f32; CELLS] = std::array::from_fn(|t| keys[t][j]);
        for h in 0..H {
            let qjh = qs[h * D + j];
            for t in 0..CELLS { scores[h][t] += qjh * kj[t]; }
        }
    }
    scores
}

pub(super) fn index_score(q: &[f32], key: &[f32]) -> f32 {
    q.chunks_exact(key.len()).map(|qh| qh.iter().zip(key).map(|(a, b)| a * b).sum::<f32>().max(0.0)).sum::<f32>()
        / (key.len() as f32).sqrt()
}

/// Score the completed QSA pools. The last row of each one holds its normalized,
/// rotated key. Qwen4's four indexer heads share the attention dot kernel.
pub(super) fn index_scores(q: &[f32], ik: &[f32], d: usize, scores: &mut [f32]) {
    const INDEX_DIM: usize = 128;
    let key = |b: usize| {
        let end = (b + 1) * super::QSA_POOL * d;
        &ik[end - d..end]
    };
    if d == INDEX_DIM && q.len() == HEADS * INDEX_DIM {
        let qt = queries::<INDEX_DIM>(q);
        let (blocks, tail) = scores.as_chunks_mut::<CELLS>();
        blocks.par_iter_mut().enumerate().with_min_len(8).for_each(|(i, out)| {
            let keys = std::array::from_fn(|j| key(i * CELLS + j).try_into().unwrap());
            for (s, heads) in out.iter_mut().zip(dots(&qt, keys)) {
                *s = heads.into_iter().map(|x| x.max(0.0)).sum::<f32>() / (INDEX_DIM as f32).sqrt();
            }
        });
        for (i, s) in tail.iter_mut().enumerate() { *s = index_score(q, key(blocks.len() * CELLS + i)); }
    } else {
        scores.par_iter_mut().enumerate().with_min_len(64).for_each(|(b, s)| *s = index_score(q, key(b)));
    }
}

pub(super) fn mix(
    q: &[f32], k: &[f32], v: &[f32], nkv: usize, hd: usize,
    cells: &[usize], sinks: &[f32],
) -> Vec<f32> {
    let group = q.len() / hd / nkv;
    let scale = 1.0 / (hd as f32).sqrt();
    if cells.len() >= 2 * CELLS {
        if group == 8 && hd == DIM && cells.len() >= 256 && rayon::current_num_threads() > 4 {
            return mix_qwen4(q, k, v, nkv, cells, sinks, scale);
        }
        // Qwen4 heads are 256 wide (group 8), Nanbeige 128 (group 6), LFM3 128 (group 4).
        if group.is_multiple_of(4) {
            match hd {
                DIM => return mix_tiled::<4, DIM>(q, k, v, nkv, group, cells, sinks, scale),
                SMALL_DIM => return mix_tiled::<4, SMALL_DIM>(q, k, v, nkv, group, cells, sinks, scale),
                _ => {}
            }
        } else if group.is_multiple_of(6) {
            match hd {
                DIM => return mix_tiled::<6, DIM>(q, k, v, nkv, group, cells, sinks, scale),
                SMALL_DIM => return mix_tiled::<6, SMALL_DIM>(q, k, v, nkv, group, cells, sinks, scale),
                _ => {}
            }
        } else if group.is_multiple_of(2) {
            match hd {
                DIM => return mix_tiled::<2, DIM>(q, k, v, nkv, group, cells, sinks, scale),
                SMALL_DIM => return mix_tiled::<2, SMALL_DIM>(q, k, v, nkv, group, cells, sinks, scale),
                _ => {}
            }
        }
    }
    let mut out = vec![0.0; q.len()];
    if nkv >= 4 {
        out.par_chunks_mut(group * hd).enumerate().for_each(|(g, out_g)| {
            let mut sc = vec![0.0; cells.len()];
            for (h, oh) in out_g.chunks_exact_mut(hd).enumerate() {
                let i = g * group + h;
                let qh = &q[i * hd..(i + 1) * hd];
                for (&t, s) in cells.iter().zip(&mut sc) {
                    let kt = &k[(t * nkv + g) * hd..(t * nkv + g + 1) * hd];
                    *s = qh.iter().zip(kt).map(|(a, b)| a * b).sum::<f32>() * scale;
                }
                ops::softmax_sink(&mut sc, sinks.get(i).copied());
                for (&t, p) in cells.iter().zip(&sc) {
                    let vt = &v[(t * nkv + g) * hd..(t * nkv + g + 1) * hd];
                    for (o, vv) in oh.iter_mut().zip(vt) { *o += p * vv; }
                }
            }
        });
        return out;
    }
    mix_plain(q, k, v, nkv, hd, cells, sinks, out)
}

/// One head after another.
#[allow(clippy::too_many_arguments)]
fn mix_plain(q: &[f32], k: &[f32], v: &[f32], nkv: usize, hd: usize, cells: &[usize], sinks: &[f32], mut out: Vec<f32>) -> Vec<f32> {
    let (group, scale) = (q.len() / hd / nkv, 1.0 / (hd as f32).sqrt());
    let mut sc = vec![0.0; cells.len()];
    for (i, oh) in out.chunks_exact_mut(hd).enumerate() {
        let g = i / group;
        let qh = &q[i * hd..(i + 1) * hd];
        for (&t, s) in cells.iter().zip(&mut sc) {
            let kt = &k[(t * nkv + g) * hd..(t * nkv + g + 1) * hd];
            *s = qh.iter().zip(kt).map(|(a, b)| a * b).sum::<f32>() * scale;
        }
        ops::softmax_sink(&mut sc, sinks.get(i).copied());
        for (&t, p) in cells.iter().zip(&sc) {
            let vt = &v[(t * nkv + g) * hd..(t * nkv + g + 1) * hd];
            for (o, vv) in oh.iter_mut().zip(vt) { *o += p * vv; }
        }
    }
    out
}

// Split selected positions across workers even when there are only two KV heads.
// A tile shares each key across all eight queries. Keep the two reductions in
// cell order so parallel scheduling cannot change the logits.
fn mix_qwen4(
    q: &[f32], k: &[f32], v: &[f32], nkv: usize,
    cells: &[usize], sinks: &[f32], scale: f32,
) -> Vec<f32> {
    const H: usize = 8;
    let (blocks, tail) = cells.as_chunks::<CELLS>();
    let tiles: Vec<_> = (0..nkv * blocks.len()).into_par_iter().with_min_len(4).map(|i| {
        let g = i / blocks.len();
        let keys = blocks[i % blocks.len()].map(|t| {
            k[(t * nkv + g) * DIM..][..DIM].try_into().unwrap()
        });
        dots_h::<H, DIM>(&q[g * H * DIM..], keys)
    }).collect();
    let mut out = vec![0.; q.len()];
    out.par_chunks_exact_mut(DIM).enumerate().for_each(|(h, y)| {
        let g = h / H;
        let mut scores = Vec::with_capacity(cells.len());
        for tile in &tiles[g * blocks.len()..][..blocks.len()] {
            scores.extend(tile[h % H].map(|s| s * scale));
        }
        let query = &q[h * DIM..][..DIM];
        for &t in tail {
            let key = &k[(t * nkv + g) * DIM..][..DIM];
            scores.push(query.iter().zip(key).map(|(a, b)| a * b).sum::<f32>() * scale);
        }
        ops::softmax_sink(&mut scores, sinks.get(h).copied());
        for (&t, p) in cells.iter().zip(scores) {
            let value = &v[(t * nkv + g) * DIM..][..DIM];
            for (o, x) in y.iter_mut().zip(value) { *o += p * x; }
        }
    });
    out
}

/// `mix` for heads `D` wide, `H` query heads of one KV group per task. Same sums in the same order.
#[allow(clippy::too_many_arguments)]
fn mix_tiled<const H: usize, const D: usize>(
    q: &[f32], k: &[f32], v: &[f32], nkv: usize, group: usize,
    cells: &[usize], sinks: &[f32], scale: f32,
) -> Vec<f32> {
    let mut out = vec![0.0; q.len()];
    out.par_chunks_mut(H * D).enumerate().for_each(|(i, ys)| {
        let start = i * H;
        let g = start / group;
        let row = |t: usize| (t * nkv + g) * D..(t * nkv + g + 1) * D;
        let key = |t| -> &[f32; D] { k[row(t)].try_into().unwrap() };
        let mut sc = vec![0.0; H * cells.len()];
        let qs = &q[start * D..(start + H) * D];
        let (blocks, tail) = cells.as_chunks::<CELLS>();
        for (b, block) in blocks.iter().enumerate() {
            let scores = dots_h::<H, D>(qs, block.map(key));
            for h in 0..H {
                for t in 0..CELLS { sc[h * cells.len() + b * CELLS + t] = scores[h][t] * scale; }
            }
        }
        for (h, s) in sc.chunks_exact_mut(cells.len()).enumerate() {
            let qh = &qs[h * D..(h + 1) * D];
            for (&t, x) in tail.iter().zip(&mut s[blocks.len() * CELLS..]) {
                *x = qh.iter().zip(key(t)).map(|(a, b)| a * b).sum::<f32>() * scale;
            }
            ops::softmax_sink(s, sinks.get(start + h).copied());
        }
        // Read each value once for all `H` heads, in the original cell order; vectorize across `D`.
        let mut accum = [[0.0; D]; H];
        for (j, &t) in cells.iter().enumerate() {
            let vt: &[f32; D] = v[row(t)].try_into().unwrap();
            for h in 0..H {
                let p = sc[h * cells.len() + j];
                for d in 0..D { accum[h][d] += p * vt[d]; }
            }
        }
        ys.copy_from_slice(accum.as_flattened());
    });
    out
}

#[test]
fn pooled_scores_keep_reference_bits() {
    for (d, heads) in [(128, 4), (128, 8), (64, 4)] {
        let mut seed = 41_u32;
        let mut random = |n| (0..n).map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed as i32 as f32 * 2e-10
        }).collect::<Vec<_>>();
        let q = random(d * heads);
        let stride = super::QSA_POOL * d;
        let ik = random(525 * stride);
        for n in [3, 8, 17, 512, 525] {
            let mut out = vec![0.0; n];
            index_scores(&q, &ik, d, &mut out);
            for (s, pool) in out.iter().zip(ik.chunks_exact(stride)) {
                assert_eq!(s.to_bits(), index_score(&q, &pool[stride - d..]).to_bits());
            }
        }
    }
}

#[test]
fn grouped_attention_keeps_reference_bits() {
    let mut seed = 42u32;
    let mut random = |n| (0..n).map(|_| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed as i32 as f32 * 2e-10
    }).collect::<Vec<_>>();
    for d in [DIM, SMALL_DIM] {
        for (nkv, group) in [(2, 8), (4, 6), (2, 2)] {
            let (q, k, v, sinks) = (random(nkv * group * d), random(640 * nkv * d), random(640 * nkv * d), random(nkv * group));
            for n in [4, 15, 16, 17, 23, 24, 256, 263] {
                let cells = (0..n).map(|i| (i / 4) * 9 + i % 4).collect::<Vec<_>>();
                for sink in [&sinks[..], &[]] {
                    let plain = mix_plain(&q, &k, &v, nkv, d, &cells, sink, vec![0.0; q.len()]);
                    assert!(mix(&q, &k, &v, nkv, d, &cells, sink).iter().map(|x| x.to_bits()).eq(plain.iter().map(|x| x.to_bits())),
                        "d={d} nkv={nkv} group={group} n={n}");
                }
            }
        }
    }
}
