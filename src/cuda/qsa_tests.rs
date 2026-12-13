//! Run with STRATA_KV=q8 cargo test --lib cuda::qsa_tests -- --ignored --nocapture
use super::*;
use crate::backend::{Backend, Buf};

const HD: usize = 256;
const NH: usize = 16;
const NKV: usize = 2;
const TOP: usize = 512;
const STRIDE: usize = 1 + 4 * TOP + 4;

fn floats(g: &dyn Backend, x: &[f32]) -> anyhow::Result<Buf> {
    let b = g.zeros::<f32>(x.len())?;
    g.put(x, &b, 0)?;
    Ok(b)
}

/// Pooled keys as the kernels read them: fp16 where the cubin has QSA_HALF.
fn pool_buf(g: &dyn Backend, x: &[f32]) -> anyhow::Result<Buf> {
    if g.qsa_pool_bytes() == 4 { return floats(g, x); }
    let h: Vec<u16> = x.iter().map(|&v| half::f16::from_f32(v).to_bits()).collect();
    let b = g.zeros::<u16>(h.len())?;
    g.put(&h, &b, 0)?;
    Ok(b)
}

fn random(n: usize, mut state: u32) -> Vec<f32> {
    (0..n).map(|_| {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 8) as f32 * (1.0 / 8388608.0) - 1.0
    }).collect()
}

// ±max in each 32-value block gives an exactly representable scale in every supported cache.
fn kv(n: usize, seed: u32, mode: u32) -> Vec<f32> {
    let max: f32 = match mode { 1 => 127.0 / 128.0, 2 => 7.0 / 8.0, _ => 0.75 };
    let mut x = random(n, seed);
    for b in x.chunks_exact_mut(32) {
        for v in b.iter_mut() { *v = max.copysign(*v); }
        b[0] = max;
        b[1] = -max;
    }
    x
}

#[test]
#[ignore = "CUDA device"]
fn gather_matches_causal_reference() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    let g: &dyn Backend = &gpu;
    for (pos, t) in [(0usize, 3usize), (2046, 9), (4093, 5)] {
        let q = random(t * NH * HD, 17);
        let gate = random(2 * q.len(), 23);
        let nq = floats(g, &q)?;
        let ng = floats(g, &gate)?;
        let n = (pos + t) * NKV * HD;
        let k = kv(n, 29, gpu.kv_k_mode);
        let v = kv(n, 39, gpu.kv_v_mode);
        let dk = floats(g, &k)?;
        let dv = floats(g, &v)?;
        let kc = g.zeros::<u16>(g.kv_words(n, HD))?;
        let vc = g.zeros::<u16>(g.kv_words_v(n, HD))?;
        let step = g.zeros::<i32>(2)?;
        g.kv_store(dk.addr(), dv.addr(), kc.addr(), vc.addr(), NKV * HD, pos + t, step.addr(), HD)?;
        g.put(&[pos as i32], &step, 0)?;
        let mut sel = vec![0i32; t * STRIDE];
        for (r, s) in sel.chunks_exact_mut(STRIDE).enumerate() {
            let nb = (pos + r + 1) / 4;
            if nb <= TOP { s[0] = -1; continue; }
            let cells = (0..TOP).flat_map(|i| (0..4).map(move |d| 4 * (i * nb / TOP) + d))
                .chain(4 * nb..=pos + r);
            for (i, p) in cells.enumerate() { s[0] += 1; s[i + 1] = p as i32; }
        }
        let list = g.zeros::<i32>(sel.len())?;
        g.put(&sel, &list, 0)?;
        let out = g.zeros::<f32>(q.len())?;
        let scale = 1.0 / (HD as f32).sqrt();
        g.attn_prefill_gather(nq.addr(), kc.addr(), vc.addr(), ng.addr(), out.addr(), step.addr(), t, NH, NKV,
                              HD, scale, list.addr(), STRIDE)?;
        let got = g.get::<f32>(&out, 0, q.len())?;
        let mut max_err = 0.0f64;
        for (r, s) in sel.chunks_exact(STRIDE).enumerate() {
            let len = if s[0] < 0 { pos + r + 1 } else { s[0] as usize };
            for h in 0..NH {
                let b = (r * NH + h) * HD;
                let mut sum = [0.0f64; HD];
                let mut norm = 0.0f64;
                for i in 0..len {
                    let p = if s[0] < 0 { i } else { s[i + 1] as usize };
                    let j = (p * NKV + h / (NH / NKV)) * HD;
                    let dot: f64 = (0..HD).map(|d| q[b + d] as f64 * k[j + d] as f64).sum();
                    let weight = (dot * scale as f64).exp();
                    norm += weight;
                    for d in 0..HD { sum[d] += weight * v[j + d] as f64; }
                }
                for d in 0..HD {
                    let want = sum[d] / norm / (1.0 + (-gate[2 * b + HD + d] as f64).exp());
                    assert!(got[b + d].is_finite());
                    max_err = max_err.max((got[b + d] as f64 - want).abs());
                }
            }
        }
        eprintln!("gather pos {pos}, {t} rows, max absolute error {max_err:e}");
        assert!(max_err < 1e-5);
    }
    Ok(())
}

#[test]
#[ignore = "CUDA device"]
fn selection_matches_sorted_scores() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    let g: &dyn Backend = &gpu;
    let (nbs, rows) = (65536usize, 64usize);
    let pool = pool_buf(g, &random(nbs * 128, 19))?;
    let score = g.zeros::<f32>(rows * nbs)?;
    let list = g.zeros::<i32>(rows * STRIDE)?;
    let step = g.zeros::<i32>(2)?;
    for (pos, count, ties, offset) in [(2046usize, 17usize, false, 64usize), (262144 - rows, rows, false, 128),
                                        (262144 - 3, 3, true, 0), (262143, 1, false, 0)] {
        let queries = if ties { vec![0.0; count * 512] } else { random(count * 512, 97) };
        let q = floats(g, &queries)?;
        g.put(&[(pos - offset) as i32], &step, 0)?;
        g.qsa_select(q.addr(), pool.addr(), score.addr(), list.addr(), 0, step.addr(), offset, count, nbs, TOP, STRIDE, 0, 0, false)?;
        let scores = g.get::<f32>(&score, 0, count * nbs)?;
        let got = g.get::<i32>(&list, 0, count * STRIDE)?;
        gpu.qsa_score_launch(false, q.addr(), pool.addr(), score.addr(), step.addr(), offset, count, nbs, TOP)?;
        let reference = g.get::<f32>(&score, 0, count * nbs)?;
        let mut max_err = 0.0f32;
        for r in 0..count {
            let nb = (pos + r + 1) / 4;
            let s = &got[r * STRIDE..][..STRIDE];
            if nb <= TOP { assert_eq!(s[0], -1); continue; }
            for i in r * nbs..r * nbs + nb {
                assert!(scores[i].is_finite());
                max_err = max_err.max((scores[i] - reference[i]).abs());
            }
            let mut ids: Vec<_> = (0..nb).collect();
            ids.select_nth_unstable_by_key(TOP, |&i| (std::cmp::Reverse(scores[r * nbs + i].to_bits()), i));
            ids.truncate(TOP);
            ids.sort_unstable();
            let want: Vec<_> = ids.iter().flat_map(|&i| 4 * i..4 * i + 4)
                .chain(4 * nb..=pos + r).map(|i| i as i32).collect();
            assert_eq!(s[0] as usize, want.len());
            assert_eq!(&s[1..=want.len()], want.as_slice(), "row {r} at {pos}");
        }
        eprintln!("scores pos {pos}, {count} rows, max absolute error {max_err:e}");
        assert!(max_err < 1e-5);
    }
    Ok(())
}

// Isolate the depth-dependent pieces of one Qwen4 attention layer. The end-to-end
// benchmark still has to run the model to account for the expert and DeltaNet work.
#[test]
#[ignore = "CUDA timing, uses a 256k cache"]
fn profile_at_depth() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    let g: &dyn Backend = &gpu;
    let (nbs, rows) = (65536usize, 64usize);
    let pool = pool_buf(g, &random(nbs * 128, 19))?;
    let query = floats(g, &random(rows * 512, 97))?;
    let score = g.zeros::<f32>(rows * nbs)?;
    let list = g.zeros::<i32>(rows * STRIDE)?;
    let step = g.zeros::<i32>(2)?;
    let q = floats(g, &random(rows * NH * HD, 81))?;
    let gate = floats(g, &random(rows * NH * HD * 2, 123))?;
    let n = 4 * nbs * NKV * HD;
    let kc = g.zeros::<u16>(g.kv_words(n, HD))?;
    let vc = g.zeros::<u16>(g.kv_words_v(n, HD))?;
    let out = g.zeros::<f32>(rows * NH * HD)?;
    let mw = (nbs + 1).div_ceil(32);
    let mask = g.zeros::<u32>(rows * mw)?;
    let measure = |f: &dyn Fn() -> anyhow::Result<()>| -> anyhow::Result<f64> {
        f()?;
        g.sync()?;
        let t = std::time::Instant::now();
        for _ in 0..10 { f()?; }
        g.sync()?;
        Ok(t.elapsed().as_secs_f64() * 1e5)
    };
    for depth in [4096, 8192, 16384, 32768, 65536, 131072, 262144] {
        g.put(&[depth - rows as i32], &step, 0)?;
        let score_time = measure(&|| gpu.qsa_score_launch(true, query.addr(), pool.addr(), score.addr(), step.addr(), 0, rows, nbs, TOP))?;
        let select = |count, masked| g.qsa_select(query.addr(), pool.addr(), score.addr(), if masked { 0 } else { list.addr() },
            if masked { mask.addr() } else { 0 }, step.addr(), 0, count, nbs, TOP, if masked { 0 } else { STRIDE }, if masked { mw } else { 0 }, 0, false);
        let decode_time = measure(&|| select(1, false))?;
        let decode_score = measure(&|| gpu.qsa_score_launch(false, query.addr(), pool.addr(), score.addr(), step.addr(), rows - 1, 1, nbs, TOP))?;
        let index = measure(&|| select(rows, false))?;
        let gather = measure(&|| g.attn_prefill_gather(q.addr(), kc.addr(), vc.addr(), gate.addr(), out.addr(), step.addr(), rows, NH, NKV,
                                                      HD, 0.0625, list.addr(), STRIDE))?;
        select(rows, true)?;
        let sweep = measure(&|| g.attn_prefill_m(q.addr(), kc.addr(), vc.addr(), gate.addr(), out.addr(), step.addr(), rows, NH, NKV,
                                                HD, 0.0625, mask.addr(), mw, 0, 0))?;
        eprintln!("depth {depth:6}: decode index {decode_time:8.1} us (score {decode_score:6.1} us), {rows} queries: score {score_time:8.1} us, index {index:8.1} us, gather {gather:8.1} us, sweep {sweep:8.1} us");
    }
    Ok(())
}

#[test]
#[ignore = "RTX Turing with cuBLAS"]
fn dense_projections_match_fused() -> anyhow::Result<()> {
    use crate::backend::{GEMM_BM, GpuTensor};
    use crate::quant::GgmlType::*;
    let gpu = Gpu::new(0)?;
    let g: &dyn Backend = &gpu;
    g.prepare_qwen4_prefill();
    let dense = gpu.dense_tc.get().unwrap().as_ref().expect("cuBLAS prefill enabled");
    // Padded input/output strides and a second, partial, input panel.
    let (n, rows, cols) = (2079usize, 2048usize, 4096usize);
    let (xs, ys) = (cols + 16, rows + 8);
    let x = floats(g, &random(n * xs, 913))?;
    let out = g.zeros::<f32>(n * ys)?;
    let reference = g.zeros::<f32>(n * ys)?;
    for ty in super::dense_turing::TYPES {
        let bytes = ty.block_bytes();
        let mut state = 0xcafeu32;
        let mut data = vec![0u8; rows * cols / ty.block_elems() * bytes];
        for b in data.chunks_exact_mut(bytes) {
            for v in b.iter_mut() {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                *v = (state >> 24) as u8;
            }
            // Small, exactly representable scales (2^-12).
            let d = 0x0c00u16.to_le_bytes();
            let at = if ty == Q6K { bytes - 2 } else { 0 };
            b[at..at + 2].copy_from_slice(&d);
            if matches!(ty, Q4K | Q5K) { b[2..4].copy_from_slice(&d); }
        }
        let weights = g.zeros::<u8>(data.len())?;
        g.put(&data, &weights, 0)?;
        let w = GpuTensor::new(ty, rows, cols, weights);
        assert!(dense.supports(&gpu, &w, n, x.addr(), xs, ys, 0));
        assert!(!dense.supports(&gpu, &w, n, x.addr(), xs, ys, 1));
        assert!(!dense.supports(&gpu, &w, 1, x.addr(), xs, ys, 0));
        g.gemm_dense(&w, n, x.addr(), xs, out.addr(), ys, 0)?;
        gpu.gemm_raw(ty, rows, cols, 0, n.div_ceil(GEMM_BM), w.ptr, n, x.addr(), xs, n, 0, reference.addr(), ys, 0, 1.0)?;
        let a = g.get::<f32>(&out, 0, n * ys)?;
        let b = g.get::<f32>(&reference, 0, n * ys)?;
        let mut max_err = 0.0f32;
        for (&v, &r) in a.iter().zip(&b) {
            assert!(v.is_finite() && r.is_finite());
            max_err = max_err.max((v - r).abs() / (1.0 + r.abs()));
        }
        eprintln!("{} projection, max scaled error {max_err:e}", ty.name());
        assert!(max_err < 5e-4);
    }
    Ok(())
}

/// Q8_0 rows x cols with random int8 values and scales of 2^-7 .. 2^-6.
fn q8_0(g: &dyn Backend, rows: usize, cols: usize, seed: u32) -> anyhow::Result<crate::backend::GpuTensor> {
    let mut state = seed;
    let mut data = vec![0u8; rows * cols / 32 * 34];
    for b in data.chunks_exact_mut(34) {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        b[..2].copy_from_slice(&(0x2000u16 + ((state >> 20) as u16 & 0x3ff)).to_le_bytes());
        for v in b[2..].iter_mut() {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            *v = (state >> 24) as u8;
        }
    }
    let w = g.zeros::<u8>(data.len())?;
    g.put(&data, &w, 0)?;
    Ok(crate::backend::GpuTensor::new(crate::quant::GgmlType::Q8_0, rows, cols, w))
}

#[test]
#[ignore = "RTX Turing"]
fn hc_read_fused_matches_kernels() -> anyhow::Result<()> {
    use crate::backend::HcFused;
    let gpu = Gpu::new(0)?;
    let g: &dyn Backend = &gpu;
    let (n, hc, rank) = (2048usize, 4usize, 256usize);
    let d = hc * n;
    let (down, inject, up) = (q8_0(g, rank, d, 7)?, q8_0(g, hc, d, 11)?, q8_0(g, d, rank, 13)?);
    let norm = floats(g, &random(d, 17).iter().map(|v| 1.0 + 0.5 * v).collect::<Vec<_>>())?;
    for nt in 1..=4usize {
        for pre in [false, true] {
            let r0 = random(nt * d, 23 + nt as u32);
            let out0 = random(nt * n, 29 + nt as u32);
            let inj0 = random(nt * hc, 31 + nt as u32);
            let run = |fused: bool| -> anyhow::Result<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<u8>, Vec<f32>)> {
                let (r, out, inj) = (floats(g, &r0)?, floats(g, &out0)?, floats(g, &inj0)?);
                let (xn, lo, hg, h) = (g.zeros::<f32>(nt * d)?, g.zeros::<f32>(nt * rank)?, g.zeros::<f32>(nt * d)?, g.zeros::<f32>(nt * n)?);
                let (hq, xq, part, cnt) = (g.zeros::<u8>(nt * n * 9 / 8)?, g.zeros::<u8>(nt * d * 9 / 8)?, g.zeros::<f32>(nt * 8 * (rank + hc))?, g.zeros::<u32>(nt)?);
                let p = pre.then_some((out.addr(), true));
                if fused {
                    let f = HcFused { r: r.addr(), pre: p, cnt: cnt.addr(), norm: norm.addr(), xn: xn.addr(), xq: xq.addr(), part: part.addr(),
                        down: &down, inject: &inject, up: &up, inj: inj.addr(), h: h.addr(), hq: hq.addr(), n, hc, nt, eps: 1e-6 };
                    assert!(g.hc_read_fused(&f)?, "fused path refused");
                } else {
                    match p {
                        Some((o, clear)) => g.hc_write_norm(r.addr(), o, inj.addr(), norm.addr(), xn.addr(), n, hc, nt, clear, 1e-6, cnt.addr(), 0)?,
                        None => g.rms_norm_streams(r.addr(), norm.addr(), xn.addr(), n, hc, nt, 1e-6, 0)?,
                    }
                    g.gemvq2(&down, &inject, xn.addr(), d, 0, lo.addr(), inj.addr(), nt)?;
                    g.hc_silu(lo.addr(), 1.0 / hc as f32, nt * rank)?;
                    if nt == 1 { g.gemv(&up, lo.addr(), hg.addr())?; } else { g.gemvn(&up, lo.addr(), rank, hg.addr(), d, nt)?; }
                    g.hc_mix_q(xn.addr(), hg.addr(), h.addr(), n, hc, nt, hq.addr())?;
                }
                g.sync()?;
                Ok((g.get::<f32>(&r, 0, nt * d)?, g.get::<f32>(&xn, 0, nt * d)?, g.get::<f32>(&inj, 0, nt * hc)?, g.get::<f32>(&h, 0, nt * n)?,
                    g.get::<u8>(&hq, 0, nt * n * 9 / 8)?, g.get::<f32>(&out, 0, nt * n)?))
            };
            let (a, b) = (run(true)?, run(false)?);
            assert_eq!(a.0, b.0, "stacks after the write");
            assert_eq!(a.1, b.1, "normalized stacks");
            assert_eq!(a.5, b.5, "cleared output");
            let err = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(p, q)| (p - q).abs()).fold(0.0f32, f32::max)
                / y.iter().map(|v| v.abs()).fold(1e-30f32, f32::max);
            let (e_inj, e_h) = (err(&a.2, &b.2), err(&a.3, &b.3));
            let deq = |q: &[u8]| -> Vec<f32> {
                let sc: Vec<f32> = q[nt * n..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                (0..nt * n).map(|i| q[i] as i8 as f32 * sc[i / 32]).collect()
            };
            let e_hq = err(&deq(&a.4), &deq(&b.4));
            let flips = a.4[..nt * n].iter().zip(&b.4[..nt * n]).filter(|(x, y)| x != y).count();
            eprintln!("nt {nt} pre {pre}: inj {e_inj:.2e}, h {e_h:.2e}, hq {e_hq:.2e} ({flips} of {} int8 differ)", nt * n);
            assert!(e_inj < 1e-5 && e_h < 2e-3 && e_hq < 2e-2, "fused hyper-connection read drifted");
        }
    }
    Ok(())
}

#[test]
#[ignore = "RTX Turing"]
fn hc_read_fused_timing() -> anyhow::Result<()> {
    use crate::backend::HcFused;
    let gpu = Gpu::new(0)?;
    let g: &dyn Backend = &gpu;
    let (n, hc, rank) = (2048usize, 4usize, 256usize);
    let d = hc * n;
    // 80 layers' worth of distinct matrices, as decode reads them (no L2 reuse between calls).
    let mats: Vec<_> = (0..80u32).map(|i| Ok((q8_0(g, rank, d, 7 + i)?, q8_0(g, hc, d, 1000 + i)?, q8_0(g, d, rank, 2000 + i)?))).collect::<anyhow::Result<_>>()?;
    let norm = floats(g, &vec![1.0; d])?;
    for nt in [1usize, 2] {
        let (r, out, inj) = (floats(g, &random(nt * d, 3))?, floats(g, &random(nt * n, 5))?, floats(g, &random(nt * hc, 9))?);
        let (xn, lo, hg, h) = (g.zeros::<f32>(nt * d)?, g.zeros::<f32>(nt * rank)?, g.zeros::<f32>(nt * d)?, g.zeros::<f32>(nt * n)?);
        let (hq, xq, part, cnt) = (g.zeros::<u8>(nt * n * 9 / 8)?, g.zeros::<u8>(nt * d * 9 / 8)?, g.zeros::<f32>(nt * 8 * (rank + hc))?, g.zeros::<u32>(nt)?);
        let time = |f: &dyn Fn(usize) -> anyhow::Result<()>| -> anyhow::Result<f64> {
            for i in 0..80 { f(i)?; }
            g.sync()?;
            let t = std::time::Instant::now();
            for _ in 0..5 { for i in 0..80 { f(i)?; } }
            g.sync()?;
            Ok(t.elapsed().as_secs_f64() * 1e6 / 400.0)
        };
        let fused = time(&|i| {
            let (down, inject, up) = &mats[i];
            let f = HcFused { r: r.addr(), pre: Some((out.addr(), false)), cnt: cnt.addr(), norm: norm.addr(), xn: xn.addr(), xq: xq.addr(), part: part.addr(),
                down, inject, up, inj: inj.addr(), h: h.addr(), hq: hq.addr(), n, hc, nt, eps: 1e-6 };
            g.hc_read_fused(&f).map(|_| ())
        })?;
        let wn = time(&|_| g.hc_write_norm(r.addr(), out.addr(), inj.addr(), norm.addr(), xn.addr(), n, hc, nt, false, 1e-6, cnt.addr(), 0))?;
        let down_old = time(&|i| g.gemvq2(&mats[i].0, &mats[i].1, xn.addr(), d, 0, lo.addr(), inj.addr(), nt))?;
        let silu = time(&|_| g.hc_silu(lo.addr(), 0.25, nt * rank))?;
        let up_old = time(&|i| if nt == 1 { g.gemv(&mats[i].2, lo.addr(), hg.addr()) } else { g.gemvn(&mats[i].2, lo.addr(), rank, hg.addr(), d, nt) })?;
        let mix = time(&|_| g.hc_mix_q(xn.addr(), hg.addr(), h.addr(), n, hc, nt, hq.addr()))?;
        let (rows, xqa, pa) = (rank + hc, xq.addr(), part.addr());
        let down_new = time(&|i| {
            let (dn, ij, _) = &mats[i];
            launch!(gpu, "hc_down_q8", super::cfg((rows.div_ceil(8) as u32, 8), 256, 0), dn.ptr, ij.ptr, rank as i32, rows as i32, d as i32, xqa, nt as i32, 1.0f32, pa);
            Ok(())
        })?;
        let up_new = time(&|i| {
            launch!(gpu, "hc_up_mix_q8", super::cfg(((n / 32) as u32, 1), 256, 0), pa, rows as i32, mats[i].2.ptr, 1.0f32, xn.addr(), h.addr(), hq.addr(), inj.addr(), n as i32, 0.25f32, nt as i32);
            Ok(())
        })?;
        eprintln!("nt {nt}: new down {down_new:.1} us, new up+mix {up_new:.1} us");
        eprintln!("nt {nt}: fused {fused:.1} us | separate: write_norm {wn:.1} + down/inject {down_old:.1} + silu {silu:.1} + up {up_old:.1} + mix {mix:.1} = {:.1} us",
                  wn + down_old + silu + up_old + mix);
    }
    Ok(())
}
