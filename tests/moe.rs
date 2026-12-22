//! The shared mixture-of-experts layer against plain f32 math: one token, a few (the decode path) and a prompt chunk,
//! with both activations and a shared expert of the routed ones' width or another. `STRATA_TEST_GPU=cuda` runs it
//! with a VRAM cache.
mod common;
use rusting_strata::{deepseek::mat::Mat, engine::moe::{Act, Balance, Experts, Ffn, Moe, route_sigmoid}, quant::GgmlType};

const NL: usize = 64;
const NF: usize = 96;
const NE: usize = 12;
const USED: usize = 4;

fn rnd(n: usize, seed: &mut u32) -> Vec<f32> {
    (0..n).map(|_| { *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); (*seed >> 8) as f32 / (1 << 23) as f32 - 1.0 }).collect()
}
fn mat(rows: usize, cols: usize, seed: &mut u32) -> Mat<'static> {
    let data: &'static [u8] = rnd(rows * cols, seed).iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>().leak();
    Mat { data, ty: GgmlType::F32, rows, cols, cpu: false, gpu: None, scale: 1.0, expert_stride: 0, nvfp4_scale_off: None }
}
fn mul(m: &Mat, from: usize, rows: usize, x: &[f32]) -> Vec<f32> {
    let w = |i: usize| f32::from_le_bytes(m.data[4 * i..4 * i + 4].try_into().unwrap());
    (from..from + rows).map(|r| (0..m.cols).map(|c| w(r * m.cols + c) * x[c]).sum()).collect()
}
fn plain(f: &Ffn, e: usize, nf: usize, x: &[f32], act: Act) -> Vec<f32> {
    let (g, u) = (mul(&f.gate, e * nf, nf, x), mul(&f.up, e * nf, nf, x));
    mul(&f.down, e * NL, NL, &g.iter().zip(&u).map(|(g, u)| act.of(*g, *u)).collect::<Vec<_>>())
}

#[test]
fn matches_plain_math() {
    let _gpu = common::gpu_lock();
    let on = common::test_gpu().is_some();
    let mut seed = 7;
    for wide in [NF, 160] {
        let ffn = |n: usize, nf: usize, s: &mut u32| Ffn { gate: mat(n * nf, NL, s), up: mat(n * nf, NL, s), down: mat(n * NL, nf, s) };
        let moe = Moe { router: mat(NE, NL, &mut seed), bias: rnd(NE, &mut seed), experts: Experts { all: ffn(NE, NF, &mut seed), n: NE }, shared: Some(ffn(1, wide, &mut seed)) };
        let bal = Balance::uncached(1);
        for acts in [(Act::SwiGlu(0.0), Act::SwiGlu(0.0)), (Act::SwiGlu(2.0), Act::SwiGlu(2.0)), (Act::SwiGlu(2.0), Act::SwiGlu(0.0)), (Act::Situ(4.0, 25.0), Act::Situ(4.0, 25.0))] {
            // Twice: the second round finds experts in VRAM.
            for nt in [1, 3, 40, 1, 3, 40] {
                let x = rnd(nt * NL, &mut seed);
                let xs: Vec<&[f32]> = x.chunks_exact(NL).collect();
                let route = |l: &[f32], b: &[f32]| route_sigmoid(l, b, USED, true, 1.5);
                let got = moe.run(0, &bal, &xs, acts, route, |p| assert_eq!(p.len(), nt));
                for (t, x) in xs.iter().enumerate() {
                    let mut want = plain(moe.shared.as_ref().unwrap(), 0, wide, x, acts.1);
                    for (e, w) in route(&mul(&moe.router, 0, NE, x), &moe.bias) {
                        for (a, b) in want.iter_mut().zip(plain(&moe.experts.all, e, NF, x, acts.0)) { *a += w * b; }
                    }
                    let (d, n) = want.iter().zip(&got[t * NL..]).fold((0f32, 0f32), |s, (a, b)| (s.0 + (a - b).powi(2), s.1 + a * a));
                    assert!((d / n).sqrt() < 2e-3, "{acts:?} shared {wide} tokens {nt} at {t}: off by {}", (d / n).sqrt());
                }
            }
        }
    }
    eprintln!("ran on {}", if on { "the GPU" } else { "the CPU" });
}
