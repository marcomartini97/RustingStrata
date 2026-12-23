//! Encoders of the K-quant formats, for weights made smaller at load (`Gguf::shrink_dense`). The search for each block's
//! scale and offset is llama.cpp's without an importance matrix.
use super::GgmlType;
use half::f16;
use rayon::prelude::*;

const QK: usize = 256;

/// `rows` in `ty` (Q4_K, Q5_K or Q6_K), from matrices of `cols` (a multiple of 256) values read by `read(row, out)`.
pub fn encode(ty: GgmlType, rows: usize, cols: usize, read: impl Fn(usize, &mut [f32]) + Sync) -> Vec<u8> {
    let (stride, block) = (ty.row_bytes(cols as u64), ty.row_bytes(QK as u64));
    assert!(cols.is_multiple_of(QK) && cols > 0);
    let mut out = vec![0u8; rows * stride];
    out.par_chunks_exact_mut(stride).enumerate().with_min_len(16).for_each_init(|| vec![0f32; cols], |x, (r, out)| {
        read(r, x);
        for (x, b) in x.chunks_exact(QK).zip(out.chunks_exact_mut(block)) {
            let x: &[f32; QK] = x.try_into().unwrap();
            match ty {
                GgmlType::Q4K => affine::<15>(x, b),
                GgmlType::Q5K => affine::<31>(x, b),
                GgmlType::Q6K => q6k(x, b),
                _ => unreachable!("no encoder for {ty:?}"),
            }
        }
    });
    out
}

/// Scale and (positive) offset with `x ~ scale * code - offset`, codes 0..=MAX, by weighted least squares.
fn fit<const MAX: usize>(x: &[f32; 32]) -> (f32, f32) {
    let av = (x.iter().map(|v| v * v).sum::<f32>() / 32.0).sqrt();
    let w = x.map(|v| av + v.abs());
    let (lo, hi) = x.iter().fold((0f32, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
    if hi <= lo { return (0.0, -lo); }
    let (sw, sx) = x.iter().zip(&w).fold((0f32, 0f32), |(a, b), (x, w)| (a + w, b + w * x));
    let max = MAX as f32;
    let error = |scale: f32, min: f32, inv: f32, from: f32| x.iter().zip(&w).map(|(x, w)| {
        let l = (inv * (x - from)).round_ties_even().clamp(0.0, max);
        w * (scale * l + min - x).powi(2)
    }).sum::<f32>();
    let mut best = ((hi - lo) / max, lo);
    let mut err = error(best.0, lo, max / (hi - lo), lo);
    let (from, steps) = if MAX == 15 { (-1.0, 20) } else { (-0.5, 15) };
    for i in 0..=steps {
        let inv = (from + 0.1 * i as f32 + max) / (hi - lo);
        let (mut sl, mut sl2, mut sxl) = (0f32, 0f32, 0f32);
        for (x, w) in x.iter().zip(&w) {
            let l = (inv * (x - lo)).round_ties_even().clamp(0.0, max);
            sl += w * l; sl2 += w * l * l; sxl += w * l * x;
        }
        let det = sw * sl2 - sl * sl;
        if det <= 0.0 { continue; }
        let (mut scale, mut min) = ((sw * sxl - sx * sl) / det, (sl2 * sx - sl * sxl) / det);
        if min > 0.0 { (scale, min) = (sxl / sl2, 0.0); }
        let e = error(scale, min, inv, lo);
        if e < err { (err, best) = (e, (scale, min)); }
    }
    (best.0, -best.1)
}

/// Q4_K (MAX 15) and Q5_K (MAX 31): eight blocks of 32, each with a 6-bit scale and offset.
fn affine<const MAX: usize>(x: &[f32; QK], b: &mut [u8]) {
    let fits: [(f32, f32); 8] = std::array::from_fn(|j| fit::<MAX>(x[32 * j..][..32].try_into().unwrap()));
    let top = fits.iter().fold((0f32, 0f32), |a, f| (a.0.max(f.0), a.1.max(f.1)));
    let six = |v: f32, top: f32| if top > 0.0 { (63.0 * v / top).round_ties_even().clamp(0.0, 63.0) as u8 } else { 0 };
    let (d, m) = (f16::from_f32(top.0 / 63.0), f16::from_f32(top.1 / 63.0));
    b.fill(0);
    b[..2].copy_from_slice(&d.to_le_bytes());
    b[2..4].copy_from_slice(&m.to_le_bytes());
    let at = if MAX == 15 { 16 } else { 48 };
    for (j, f) in fits.iter().enumerate() {
        let (s, o) = (six(f.0, top.0), six(f.1, top.1));
        let sc = &mut b[4..16];
        if j < 4 {
            sc[j] |= s;
            sc[j + 4] |= o;
        } else {
            sc[j + 4] = (s & 15) | (o & 15) << 4;
            sc[j - 4] |= (s >> 4) << 6;
            sc[j] |= (o >> 4) << 6;
        }
        let (scale, offset) = (d.to_f32() * s as f32, m.to_f32() * o as f32);
        for (i, &v) in x[32 * j..][..32].iter().enumerate() {
            let l = if scale > 0.0 { ((v + offset) / scale).round_ties_even().clamp(0.0, MAX as f32) as u8 } else { 0 };
            b[at + 32 * (j / 2) + i] |= (l & 15) << (4 * (j % 2));
            if MAX == 31 { b[16 + i] |= (l >> 4) << j; }
        }
    }
}

/// Q6_K: sixteen blocks of 16 with an 8-bit scale, codes -32..=31.
fn q6k(x: &[f32; QK], b: &mut [u8]) {
    let scales: [f32; 16] = std::array::from_fn(|j| {
        let x = &x[16 * j..][..16];
        let max = x.iter().fold(0f32, |m, &v| if v.abs() > m.abs() { v } else { m });
        if max.abs() < 1e-15 { return 0.0; }
        let (mut best, mut gain) = (0.0, 0.0);
        for i in -9..=9 {
            let inv = -(32.0 + 0.1 * i as f32) / max;
            let (mut xl, mut l2) = (0f32, 0f32);
            for &v in x {
                let (l, w) = ((inv * v).round_ties_even().clamp(-32.0, 31.0), v * v);
                xl += w * v * l;
                l2 += w * l * l;
            }
            if l2 > 0.0 && xl * xl > gain * l2 { (best, gain) = (xl / l2, xl * xl / l2); }
        }
        best
    });
    b.fill(0);
    let max = scales.iter().fold(0f32, |m, &v| if v.abs() > m.abs() { v } else { m });
    if max == 0.0 { return; }
    let d = f16::from_f32(max / -128.0);
    b[208..210].copy_from_slice(&d.to_le_bytes());
    for (j, s) in scales.iter().enumerate() {
        let s = (-128.0 * s / max).round_ties_even().min(127.0);
        b[192 + j] = s as i8 as u8;
        let scale = d.to_f32() * s;
        for i in 16 * j..16 * j + 16 {
            let l = if scale != 0.0 { ((x[i] / scale).round_ties_even().clamp(-32.0, 31.0) + 32.0) as u8 } else { 32 };
            let (half, k) = (i / 128, i % 128);
            b[64 * half + k % 64] |= (l & 15) << (4 * (k / 64));
            b[128 + 32 * half + k % 32] |= (l >> 4) << (2 * (k / 32));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encoded_weights_decode_close_to_the_source() {
        let (rows, cols) = (40, 512);
        let mut seed = 9u64;
        // Bell-shaped values with a different size a row, one row of zeros and one without negatives.
        let mut x: Vec<f32> = (0..rows * cols).map(|i| {
            let s: f32 = (0..6).map(|_| { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (seed >> 40) as f32 / (1 << 24) as f32 - 0.5 }).sum();
            s * 0.01 * (1 + i / cols) as f32
        }).collect();
        x[..cols].fill(0.0);
        for v in &mut x[cols..2 * cols] { *v = v.abs(); }
        for (ty, limit) in [(GgmlType::Q4K, 0.075), (GgmlType::Q5K, 0.04), (GgmlType::Q6K, 0.02)] {
            let b = encode(ty, rows, cols, |r, y| y.copy_from_slice(&x[r * cols..][..cols]));
            let stride = ty.row_bytes(cols as u64);
            for r in 0..rows {
                let (mut y, x) = (vec![0f32; cols], &x[r * cols..][..cols]);
                super::super::dequant_row(ty, &b[r * stride..][..stride], &mut y);
                let err: f32 = x.iter().zip(&y).map(|(a, b)| (a - b).powi(2)).sum();
                let norm: f32 = x.iter().map(|a| a * a).sum();
                assert!(err.sqrt() <= limit * norm.sqrt(), "{ty:?} row {r}: {}", (err / norm).sqrt());
            }
        }
    }
}
