//! CPU gated DeltaNet convolution and state updates.

use crate::cpu::ops;
use rayon::prelude::*;

const TILE: usize = 32;

/// Causal depthwise convolution, then SiLU when `silu` (DeltaNet; LFM3's short convolution has none). Every window
/// can read the original history and the projected tokens directly. Shift the history just once after the batch.
pub(super) fn convolve(history: &mut [f32], w: &[f32], rows: &[Vec<f32>], width: usize, silu: bool) -> Vec<Vec<f32>> {
    let channels = rows[0].len();
    debug_assert_eq!(history.len(), (width - 1) * channels);
    debug_assert_eq!(w.len(), width * channels);
    let inputs: Vec<_> = history.chunks_exact(channels).chain(rows.iter().map(Vec::as_slice)).collect();
    let out = inputs.par_windows(width).map(|window| {
        let mut y = vec![0.0; channels];
        for (k, row) in window.iter().enumerate() {
            for ((v, &x), coeff) in y.iter_mut().zip(*row).zip(w.chunks_exact(width)) { *v += x * coeff[k]; }
        }
        if silu { for v in &mut y { *v = ops::silu(*v); } }
        y
    }).collect();
    let keep = rows.len().min(width - 1);
    history.copy_within(keep * channels.., 0);
    for (dst, row) in history.chunks_exact_mut(channels).rev().zip(rows.iter().rev()) {
        dst.copy_from_slice(row);
    }
    out
}

/// One recurrence of a head whose value width is no multiple of a tile, a key row per value.
#[allow(clippy::too_many_arguments)]
fn update_rows(state: &mut [f32], q: &[f32], k: &[f32], v: &[f32], beta: f32, decay: f32, scale: f32, out: &mut [f32]) {
    let dk = k.len();
    for x in state.iter_mut() { *x *= decay; }
    for ((row, &value), o) in state.chunks_exact_mut(dk).zip(v).zip(out) {
        let sk: f32 = row.iter().zip(k).map(|(a, b)| a * b).sum();
        let d = beta * (value - sk);
        for (r, kk) in row.iter_mut().zip(k) { *r += d * kk; }
        *o = row.iter().zip(q).map(|(a, b)| a * b).sum::<f32>() * scale;
    }
}

pub(super) fn update(
    state: &mut [f32], q: &[f32], k: &[f32], v: &[f32],
    beta: f32, decay: f32, scale: f32, out: &mut [f32],
) {
    let dk = k.len();
    debug_assert_eq!(q.len(), dk);
    debug_assert_eq!(v.len(), out.len());
    debug_assert_eq!(state.len(), dk * v.len());
    if !v.len().is_multiple_of(TILE) {
        return update_rows(state, q, k, v, beta, decay, scale, out);
    }

    // [value tile][key][value in tile]. The state starts at zero, so it never needs
    // transposing. A tile is 16 KiB for 128 keys. It stays in L1 for both passes.
    // Vectorize over independent values, keeping each dot in the reference key order.
    for ((tile, values), output) in state.chunks_exact_mut(dk * TILE)
        .zip(v.chunks_exact(TILE)).zip(out.chunks_exact_mut(TILE))
    {
        let mut d = [0f32; TILE];
        for (row, &key) in tile.chunks_exact_mut(TILE).zip(k) {
            for j in 0..TILE {
                row[j] *= decay;
                d[j] += row[j] * key;
            }
        }
        for j in 0..TILE { d[j] = beta * (values[j] - d[j]); }
        let mut y = [0f32; TILE];
        for ((row, &key), &query) in tile.chunks_exact_mut(TILE).zip(k).zip(q) {
            for j in 0..TILE {
                row[j] += d[j] * key;
                y[j] += row[j] * query;
            }
        }
        for j in 0..TILE { output[j] = y[j] * scale; }
    }
}

#[test]
fn convolution_windows_match_one_step_at_a_time() {
    let channels = 13;
    for (width, silu) in [(1, true), (2, true), (4, true), (7, true), (4, false), (7, false)] {
        let weights = (0..width * channels).map(|i| (i as f32 - 24.0) * 0.0123).collect::<Vec<_>>();
        let mut history = vec![0.0; (width - 1) * channels];
        let mut reference = history.clone();
        let mut pos = 0;
        for n in [1, 2, 17, 3, 1] {
            let rows = (pos..pos+n).map(|t| (0..channels).map(|j| ((17*t+j) % 31) as f32 * 0.1).collect()).collect::<Vec<_>>();
            pos += n;
            let got = convolve(&mut history, &weights, &rows, width, silu);
            assert_eq!(got.len(), n);
            for (row, actual) in rows.iter().zip(got) {
                for ch in 0..channels {
                    let mut acc = 0.0;
                    for j in 0..width-1 { acc += reference[j * channels + ch] * weights[ch * width + j]; }
                    acc += row[ch] * weights[ch * width + width - 1];
                    assert_eq!(actual[ch].to_bits(), if silu { ops::silu(acc) } else { acc }.to_bits());
                }
                if width > 1 {
                    reference.copy_within(channels.., 0);
                    reference[(width - 2) * channels..].copy_from_slice(row);
                }
            }
            assert_eq!(history, reference);
        }
    }
}

#[test]
fn tiled_state_matches_every_reference_step() {
    for (dk, dv) in [(128, 128), (64, 96), (17, 32), (8, 15)] {
        let mut a = vec![0.0; dk * dv];
        let mut b = a.clone();
        let mut seed = 42u32;
        let mut values = |n| (0..n).map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed as i32 as f32 * 5e-11
        }).collect::<Vec<_>>();
        for t in 0..17 {
            let (q, k, v) = (values(dk), values(dk), values(dv));
            let mut reference = vec![0.0; dv];
            let mut tiled = vec![0.0; dv];
            let beta = 0.4 + t as f32 * 0.03;
            let scale = 1.0 / (dk as f32).sqrt();
            update_rows(&mut a, &q, &k, &v, beta, 0.97, scale, &mut reference);
            update(&mut b, &q, &k, &v, beta, 0.97, scale, &mut tiled);
            for j in 0..dv {
                assert_eq!(reference[j].to_bits(), tiled[j].to_bits());
                for i in 0..dk {
                    let at = if dv % TILE == 0 { (j / TILE * dk + i) * TILE + j % TILE } else { j * dk + i };
                    assert_eq!(a[j * dk + i].to_bits(), b[at].to_bits());
                }
            }
        }
    }
}
