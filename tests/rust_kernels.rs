//! The kernels written in Rust (`kernels/`) against the kernels.cu ones they stand in for.
mod common;
use common::{down, up};
use rusting_strata::backend::{Backend, GpuTensor, cuda::Gpu};
use rusting_strata::quant::GgmlType;
use std::time::Instant;

const TYPES: [GgmlType; 5] = [GgmlType::Q8_0, GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K, GgmlType::IQ3XXS];

fn cards() -> Option<(Gpu, Gpu)> {
    if !common::backends().iter().any(|(k, _)| *k == "cuda") { return None; }
    let (old, mut new) = (Gpu::with_vector_width(0, Some(1)).unwrap(), Gpu::with_vector_width(0, Some(1)).unwrap());
    if let Err(e) = new.use_rust_kernels() { eprintln!("SKIP: {e:#}"); return None; }
    Some((old, new))
}

fn floats(n: usize) -> Vec<f32> { (0..n).map(|i| ((i as f32 * 0.7548777).fract() - 0.5) * 2.0).collect() }

/// Random bytes with sane f16 scales, the same on both cards.
fn weights(ty: GgmlType, rows: usize, cols: usize) -> Vec<u8> {
    let mut s = 0x9E3779B97F4A7C15u64;
    let mut b: Vec<u8> = (0..rows * cols / ty.block_elems() * ty.block_bytes()).map(|_| { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s as u8 }).collect();
    for c in b.chunks_mut(ty.block_bytes()) {
        // The f16 scales, near 0.01.
        let at: &[usize] = match ty { GgmlType::Q4K | GgmlType::Q5K => &[1, 3], GgmlType::Q6K => &[209], _ => &[1] };
        for &i in at { c[i] = 0x20 | (c[i] & 3); }
    }
    b
}

fn tensor(g: &Gpu, ty: GgmlType, rows: usize, cols: usize, w: &[u8]) -> GpuTensor {
    let b = g.alloc(w.len()).unwrap();
    g.htod(w, &b, 0).unwrap();
    GpuTensor::new(ty, rows, cols, b)
}

#[test]
fn same_results() {
    let _gpu = common::gpu_lock();
    let Some((old, new)) = cards() else { return };
    let mut worst = 0.0f32;
    for ty in TYPES {
        for (rows, cols) in [(1, 256), (33, 768), (257, 1024), (2048, 2048), (4096, 768), (8200, 512), (768, 3072), (100, 2560), (64, 6400)]
            .into_iter().chain((ty == GgmlType::Q8_0).then_some([(40, 32), (65, 800), (300, 1184)]).into_iter().flatten()) {
            let w = weights(ty, rows, cols);
            let x = floats(cols);
            let run = |g: &Gpu| {
                let (t, x) = (tensor(g, ty, rows, cols, &w), up(g, &x));
                let (y, y2, y3) = (up(g, &vec![7.0f32; rows + 1]), up(g, &vec![7.0f32; rows + 1]), up(g, &vec![7.0f32; rows + 1]));
                let xq = g.alloc(cols + cols / 8).unwrap();
                g.quant_xq(x.addr(), cols, cols, 1, xq.addr()).unwrap();
                g.gemvq(&t, x.addr(), cols, 0, y.addr(), rows, 1).unwrap();
                g.gemvq(&t, x.addr(), cols, xq.addr(), y2.addr(), rows, 1).unwrap();
                // The pair launch: the matrix and its first half.
                let h = tensor(g, ty, rows.div_ceil(2), cols, &w[..w.len() / rows * rows.div_ceil(2)]);
                g.gemvq2(&t, &h, x.addr(), cols, xq.addr(), y2.addr(), y3.addr(), 1).unwrap();
                let mut q = vec![0u8; cols + cols / 8];
                g.sync().unwrap();
                g.dtoh(&xq, 0, &mut q).unwrap();
                (q, [down::<f32>(g, &y), down::<f32>(g, &y2), down::<f32>(g, &y3)])
            };
            let (a, b) = (run(&old), run(&new));
            assert_eq!(a.0, b.0, "quantized x, {cols} columns");
            for (a, b) in a.1.iter().zip(&b.1) {
                assert_eq!(b[rows], 7.0, "{} {rows}x{cols}: wrote past the end", ty.name());
                let mx = a[..rows].iter().fold(0.0f32, |m, v| m.max(v.abs()));
                let d = a.iter().zip(b).fold(0.0f32, |m, (a, b)| m.max((a - b).abs())) / mx;
                assert!(d < 1e-5 && mx > 0.0, "{} {rows}x{cols}: off by {d}", ty.name());
                worst = worst.max(d);
            }
        }
    }
    eprintln!("largest relative difference {worst:e}");
}

/// Experts: pairs of matrices, ids with a gap, one input or one each, quantized by the kernel or before it.
#[test]
fn same_experts() {
    let _gpu = common::gpu_lock();
    let Some((old, new)) = cards() else { return };
    for ty in TYPES {
        for (rows, cols) in [(1024, 2048), (2048, 1024), (640, 2560), (3072, 768), (768, 3072), (2048, 512)] {
            let (n, k) = (6, 8);
            let w = weights(ty, 2 * n * rows, cols);
            let stride = w.len() / (2 * n);
            for xg in [1usize, 4, 8] {
                let nx = k / xg;
                let run = |g: &Gpu| {
                    let b = g.alloc(w.len()).unwrap();
                    g.htod(&w, &b, 0).unwrap();
                    let (ids, x) = (up(g, &[3i32, 0, 5, -1, 2, 2, 1, 4]), up(g, &floats(nx * cols)));
                    let xq = g.alloc(nx * (cols + cols / 8)).unwrap();
                    g.quant_xq(x.addr(), cols, cols, nx, xq.addr()).unwrap();
                    [0, xq.addr()].map(|xq| {
                        let y = up(g, &vec![7.0f32; 2 * k * rows]);
                        g.moe_gemv(ty, rows, cols, b.addr(), stride, ids.addr(), k, x.addr(), cols, xg, y.addr(), Some(((n * stride) as i64, (4 * k * rows) as i64)), xq).unwrap();
                        g.sync().unwrap();
                        down::<f32>(g, &y)
                    })
                };
                let (a, b) = (run(&old), run(&new));
                assert!(a == b, "{} {rows}x{cols}, {nx} inputs", ty.name());
                assert!(a[0] == a[1] && a[0][3 * rows] == 7.0 && a[0][0] != 7.0);
            }
        }
    }
}

/// Prints the time of each launch, old and new, in turns.
#[test]
#[ignore]
fn speed() {
    let _gpu = common::gpu_lock();
    let Some((old, new)) = cards() else { return };
    let us = |g: &Gpu, f: &dyn Fn(&Gpu)| {
        let n = 200;
        let t = Instant::now();
        for _ in 0..n { f(g); }
        g.sync().unwrap();
        t.elapsed().as_secs_f64() * 1e6 / n as f64
    };
    for ty in TYPES {
        for (rows, cols) in [(768, 768), (3072, 768), (768, 3072), (2048, 2048), (4096, 4096), (131072, 768)] {
            let w = weights(ty, rows, cols);
            let setup = |g: &Gpu| {
                let (t, x, y, xq) = (tensor(g, ty, rows, cols, &w), up(g, &floats(cols)), up(g, &vec![0.0f32; rows]), g.alloc(cols + cols / 8).unwrap());
                g.quant_xq(x.addr(), cols, cols, 1, xq.addr()).unwrap();
                (t, x, y, xq)
            };
            let (a, b) = (setup(&old), setup(&new));
            let mut line = format!("{:<5} {rows:>6} x {cols:<5}", ty.name());
            for given in [false, true] {
                let run = |g: &Gpu, (t, x, y, xq): &(GpuTensor, _, _, _)| {
                    let (x, y, xq): (&rusting_strata::backend::Buf, &rusting_strata::backend::Buf, &rusting_strata::backend::Buf) = (x, y, xq);
                    g.gemvq(t, x.addr(), cols, if given { xq.addr() } else { 0 }, y.addr(), rows, 1).unwrap()
                };
                let (mut o, mut n) = (vec![], vec![]);
                for _ in 0..9 {
                    o.push(us(&old, &|g| run(g, &a)));
                    n.push(us(&new, &|g| run(g, &b)));
                }
                o.sort_by(f64::total_cmp);
                n.sort_by(f64::total_cmp);
                line += &format!(" | {} {:7.2} -> {:7.2} us ({:3.0} -> {:3.0} GB/s, x{:.2})", if given { "xq" } else { "x " }, o[4], n[4],
                    w.len() as f64 / o[4] / 1e3, w.len() as f64 / n[4] / 1e3, o[4] / n[4]);
            }
            eprintln!("{line}");
        }
        // 8 experts, gate and up in one launch, then down.
        for (rows, cols, pair) in [(1024, 2048, true), (2048, 1024, false), (3072, 768, true), (768, 3072, false)] {
            let (n, k) = (16, 8);
            let w = weights(ty, 2 * n * rows, cols);
            let stride = w.len() / (2 * n);
            let setup = |g: &Gpu| {
                let b = g.alloc(w.len()).unwrap();
                g.htod(&w, &b, 0).unwrap();
                let xq = g.alloc(cols + cols / 8).unwrap();
                let x = up(g, &floats(cols));
                g.quant_xq(x.addr(), cols, cols, 1, xq.addr()).unwrap();
                (b, x, up(g, &[3i32, 0, 5, 15, 9, 2, 1, 4]), g.alloc(8 * k * rows).unwrap(), xq)
            };
            let (a, b) = (setup(&old), setup(&new));
            let run = |g: &Gpu, s: &(rusting_strata::backend::Buf, rusting_strata::backend::Buf, rusting_strata::backend::Buf, rusting_strata::backend::Buf, rusting_strata::backend::Buf)|
                g.moe_gemv(ty, rows, cols, s.0.addr(), stride, s.2.addr(), k, s.1.addr(), cols, k, s.3.addr(), pair.then_some(((n * stride) as i64, (4 * k * rows) as i64)), s.4.addr()).unwrap();
            let (mut o, mut m) = (vec![], vec![]);
            for _ in 0..9 {
                o.push(us(&old, &|g| run(g, &a)));
                m.push(us(&new, &|g| run(g, &b)));
            }
            o.sort_by(f64::total_cmp);
            m.sort_by(f64::total_cmp);
            let bytes = (stride * k * if pair { 2 } else { 1 }) as f64;
            eprintln!("{:<7} experts {rows:>4} x {cols:<4} {:7.2} -> {:7.2} us ({:3.0} -> {:3.0} GB/s, x{:.2})", ty.name(), o[4], m[4], bytes / o[4] / 1e3, bytes / m[4] / 1e3, o[4] / m[4]);
        }
    }
}
