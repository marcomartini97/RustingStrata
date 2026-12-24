//! Products of f16 rows and f32 vectors on the CPU: a weight is widened once for up to three tokens.
use half::f16;

/// Sum of the eight values, as a tree.
#[cfg(all(target_feature = "f16c", target_feature = "fma"))]
#[inline(always)]
fn hsum(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    // SAFETY: the features are those of the build.
    unsafe {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)))
    }
}

/// `p[j * n + row]` += `scale` times the dot of f16 row `row` of `w` (`n` rows) with row j of `x`.
/// One to three rows of `x` take the same sums in the same order, so a token gets the same bits alone or in a chunk.
pub(crate) fn dots_h(p: &mut [f32], scale: f32, w: &[f16], x: &[f32], n: usize) {
    let hd = w.len() / n;
    #[cfg(all(target_feature = "f16c", target_feature = "fma"))]
    if hd % 32 == 0 && x.len() % hd == 0 && p.len() == x.len() / hd * n {
        match x.len() / hd {
            1 => return dots_k::<1>(p, scale, w, x, n),
            2 => return dots_k::<2>(p, scale, w, x, n),
            3 => return dots_k::<3>(p, scale, w, x, n),
            _ => {}
        }
    }
    for (a, w) in w.chunks_exact(hd).enumerate() {
        for (j, x) in x.chunks_exact(hd).enumerate() { p[j * n + a] += scale * dot_h(w, x); }
    }
}

/// `dots_h` for `K` rows of `x`: a weight is widened once for `K` products, and the sums stay in registers.
#[cfg(all(target_feature = "f16c", target_feature = "fma"))]
fn dots_k<const K: usize>(p: &mut [f32], scale: f32, w: &[f16], x: &[f32], n: usize) {
    use std::arch::x86_64::*;
    let hd = w.len() / n;
    assert!(x.len() == K * hd && p.len() == K * n && hd % 32 == 0);
    for a in 0..n {
        unsafe {
            let mut acc = [[_mm256_setzero_ps(); 4]; K];
            for c in (0..hd).step_by(32) {
                for b in 0..4 {
                    let k = _mm256_cvtph_ps(_mm_loadu_si128(w.as_ptr().add(a * hd + c + 8 * b).cast()));
                    for j in 0..K { acc[j][b] = _mm256_fmadd_ps(k, _mm256_loadu_ps(x.as_ptr().add(j * hd + c + 8 * b)), acc[j][b]); }
                }
            }
            for j in 0..K { p[j * n + a] += scale * hsum(_mm256_add_ps(_mm256_add_ps(acc[j][0], acc[j][1]), _mm256_add_ps(acc[j][2], acc[j][3]))); }
        }
    }
}

/// Dot of f16 weights and f32 values. Inkling 2's loop controllers are 113 MB of F32 in the file and every token reads them
/// twice, at the speed of the memory: as f16 they take half the time (their values stay within 5e-4 relative).
pub(crate) fn dot_h(w: &[f16], x: &[f32]) -> f32 {
    #[cfg(all(target_feature = "f16c", target_feature = "fma"))]
    {
        use std::arch::x86_64::*;
        let (cw, cx) = (w.chunks_exact(32), x.chunks_exact(32));
        let tail: f32 = cw.remainder().iter().zip(cx.remainder()).map(|(w, x)| w.to_f32() * x).sum();
        // Four sums: one would wait on its own multiply-add.
        let mut acc = [unsafe { _mm256_setzero_ps() }; 4];
        for (w, x) in cw.zip(cx) {
            for i in 0..4 {
                // SAFETY: both chunks hold 32 values, and the features are those of the build.
                acc[i] = unsafe { _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(w.as_ptr().add(8 * i).cast())), _mm256_loadu_ps(x.as_ptr().add(8 * i)), acc[i]) };
            }
        }
        let s: [f32; 8] = unsafe { std::mem::transmute(_mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]))) };
        s.iter().sum::<f32>() + tail
    }
    #[cfg(not(all(target_feature = "f16c", target_feature = "fma")))]
    w.iter().zip(x).map(|(w, x)| w.to_f32() * x).sum()
}

/// o += p * w, for f16 w.
pub(crate) fn axpy_h(o: &mut [f32], p: f32, w: &[f16]) {
    #[cfg(all(target_feature = "f16c", target_feature = "fma"))]
    {
        use std::arch::x86_64::*;
        let (co, cw) = (o.chunks_exact_mut(8), w.chunks_exact(8));
        let tail = cw.remainder();
        for (o, w) in co.zip(cw) {
            // SAFETY: both chunks hold 8 values, and the features are those of the build.
            unsafe { _mm256_storeu_ps(o.as_mut_ptr(), _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(w.as_ptr().cast())), _mm256_set1_ps(p), _mm256_loadu_ps(o.as_ptr()))) };
        }
        let at = o.len() - tail.len();
        for (o, w) in o[at..].iter_mut().zip(tail) { *o += p * w.to_f32(); }
    }
    #[cfg(not(all(target_feature = "f16c", target_feature = "fma")))]
    for (o, w) in o.iter_mut().zip(w) { *o += p * w.to_f32(); }
}

/// Row j of `o` += the sum over the `n` f16 rows of `w` of `p[j * n + row]` times that row. One to three rows of
/// `o` take the same sums in the same order.
pub(crate) fn mix_h(o: &mut [f32], p: &[f32], w: &[f16], n: usize) {
    let hd = w.len() / n;
    #[cfg(all(target_feature = "f16c", target_feature = "fma"))]
    if hd % 32 == 0 && o.len() % hd == 0 && p.len() == o.len() / hd * n {
        match o.len() / hd {
            1 => return mix_k::<1>(o, p, w, n),
            2 => return mix_k::<2>(o, p, w, n),
            3 => return mix_k::<3>(o, p, w, n),
            _ => {}
        }
    }
    for (a, w) in w.chunks_exact(hd).enumerate() {
        for (j, o) in o.chunks_exact_mut(hd).enumerate() { axpy_h(o, p[j * n + a], w); }
    }
}

/// `mix_h` for `K` rows of `o`, 32 columns at a time in registers.
#[cfg(all(target_feature = "f16c", target_feature = "fma"))]
fn mix_k<const K: usize>(o: &mut [f32], p: &[f32], w: &[f16], n: usize) {
    use std::arch::x86_64::*;
    let hd = w.len() / n;
    assert!(o.len() == K * hd && p.len() == K * n && hd % 32 == 0);
    for c in (0..hd).step_by(32) {
        unsafe {
            let mut acc = [[_mm256_setzero_ps(); 4]; K];
            for j in 0..K { for b in 0..4 { acc[j][b] = _mm256_loadu_ps(o.as_ptr().add(j * hd + c + 8 * b)); } }
            for a in 0..n {
                let pj: [__m256; K] = std::array::from_fn(|j| _mm256_broadcast_ss(&p[j * n + a]));
                for b in 0..4 {
                    let v = _mm256_cvtph_ps(_mm_loadu_si128(w.as_ptr().add(a * hd + c + 8 * b).cast()));
                    for j in 0..K { acc[j][b] = _mm256_fmadd_ps(v, pj[j], acc[j][b]); }
                }
            }
            for j in 0..K { for b in 0..4 { _mm256_storeu_ps(o.as_mut_ptr().add(j * hd + c + 8 * b), acc[j][b]); } }
        }
    }
}
