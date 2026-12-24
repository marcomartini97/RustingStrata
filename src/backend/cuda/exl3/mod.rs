//! Dense EXL3 matrices multiplied from their trellis, without a dequantized copy (`exl3.cu`).
//!
//! A product is three launches: the input transform, the product with the trellis' own fp16 weights, and the output
//! transform in place. Few activations use fp32 inputs and `__dp4a` decoding; a prompt uses fp16 tensor cores, as the
//! other weight types do, with one power of two a row so that no transformed activation leaves fp16's range.
use super::*;
use cudarc::driver::CudaModule;

/// Activations a `exl3_gemm` launch takes, which bounds the scratch buffer.
const CHUNK: usize = 512;
/// From this many activations the tensor cores are faster than `exl3_rows` (measured on an RTX 2080 SUPER).
const GEMM_MIN: usize = 9;

pub(super) struct Exl3 {
    scale: CudaFunction,
    input: CudaFunction,
    /// By rate, in half bits.
    rows: [Option<CudaFunction>; 17],
    out: CudaFunction,
    out_ids: CudaFunction,
    /// By rate; none before sm_75.
    gemm: [Option<CudaFunction>; 17],
    module: Arc<CudaModule>,
    tensor_cores: bool,
    experts: std::sync::OnceLock<Result<experts::Kernels, String>>,
    /// The transformed activations, one buffer a stream (`Gpu::st` alternates between two inside `batch`).
    scratch: std::sync::Mutex<[Option<Buf>; 2]>,
}

macro_rules! run {
    ($st:expr, $f:expr, $x:expr, $y:expr, $threads:expr, $($a:expr),+ $(,)?) => {{
        let mut b = $st.launch_builder(&$f);
        $( let v = $a; b.arg(&v); )+
        // SAFETY: the arguments follow the kernel's signature in exl3.cu, and the caller's buffers hold the shapes checked in `mul`.
        unsafe { b.launch(cfg(($x as u32, $y as u32), $threads, 0)) }.with_context(|| concat!("launch exl3 ", stringify!($f)))?;
    }};
}

pub(crate) mod experts; // after `run!`

/// The kernels `name_K2` by rate.
fn rates(m: &Arc<CudaModule>, name: &str) -> anyhow::Result<[Option<CudaFunction>; 17]> {
    let mut f = std::array::from_fn(|_| None);
    for k in (2..=16).filter(|&k| crate::quant::exl3::is_valid_k2(k)) { f[k as usize] = Some(m.load_function(&format!("{name}_{k}"))?); }
    Ok(f)
}

impl Exl3 {
    fn new(g: &Gpu) -> anyhow::Result<Self> {
        let cc = g.ctx.compute_capability()?;
        anyhow::ensure!(cc >= (6, 1), "native EXL3 needs dp4a (sm_61)");
        let m = g.ctx.load_module(ptx(include_str!("../exl3.cu"), &format!("sm_{}{}", cc.0, cc.1), cc)?)?;
        Ok(Self {
            scale: m.load_function("exl3_scale")?,
            input: m.load_function("exl3_in")?,
            rows: rates(&m, "exl3_rows")?,
            out: m.load_function("exl3_out")?,
            out_ids: m.load_function("exl3_out_ids")?,
            gemm: if cc >= (7, 5) { rates(&m, "exl3_gemm")? } else { std::array::from_fn(|_| None) },
            tensor_cores: cc >= (7, 5),
            module: m,
            experts: Default::default(),
            scratch: Default::default(),
        })
    }

    pub(super) fn get(g: &Gpu) -> anyhow::Result<&Self> {
        let r = g.exl3.get_or_init(|| Self::new(g).map_err(|e| {
            crate::say!("CUDA: EXL3 projections stay on the CPU ({e:#})");
            format!("{e:#}")
        }));
        r.as_ref().map_err(|e| anyhow::anyhow!("{e}"))
    }

    fn experts(&self) -> anyhow::Result<&experts::Kernels> {
        self.experts.get_or_init(|| experts::Kernels::new(&self.module, self.tensor_cores).map_err(|e| format!("{e:#}")))
            .as_ref().map_err(|e| anyhow::anyhow!("{e}"))
    }

    /// The stream of one whole product and its scratch buffer of at least `bytes`.
    fn stream<'a>(&self, g: &'a Gpu, bytes: usize) -> anyhow::Result<(&'a Arc<CudaStream>, Buf)> {
        let st = g.st();
        let mut s = self.scratch.lock().unwrap();
        let s = &mut s[!Arc::ptr_eq(st, &g.stream) as usize];
        if s.as_ref().is_none_or(|b| b.len() < bytes) {
            anyhow::ensure!(!g.capturing.load(Relaxed), "EXL3 scratch grows inside a graph");
            *s = Some(g.alloc(bytes)?);
        }
        Ok((st, s.clone().unwrap()))
    }

    /// y[t] = W x[t] for `n` activations.
    pub(super) fn mul(&self, g: &Gpu, w: &GpuTensor, n: usize, x: u64, xs: usize, y: u64, ys: usize) -> anyhow::Result<()> {
        let s = w.exl3.context("EXL3 tensor without its layout")?;
        let (rows, cols) = (w.rows, w.cols);
        anyhow::ensure!(xs >= cols && ys >= rows || n <= 1, "EXL3 product: strides {xs}, {ys} below {cols}, {rows}");
        let [h, gr] = s.groups;
        let few = self.rows[s.k2 as usize].as_ref().context("EXL3 rate")?;
        let gemm = self.gemm[s.k2 as usize].as_ref().filter(|_| n >= GEMM_MIN);
        let step = if gemm.is_some() { CHUNK } else { 4 };
        let (sc_at, need) = if gemm.is_some() { let a = 2 * step.min(n) * cols; (a, a + 4 * step.min(n)) } else { (0, 4 * step.min(n) * cols) };
        let (st, scr) = self.stream(g, need)?;
        let (suh, svh) = (w.ptr + s.suh_off as u64, w.ptr + s.svh_off as u64);
        for t in (0..n).step_by(step) {
            let m = step.min(n - t);
            let (x, y) = (x + 4 * (t * xs) as u64, y + 4 * (t * ys) as u64);
            if let Some(f) = gemm {
                let sc = scr.addr() + sc_at as u64;
                run!(st, self.scale, m, 1, 256, x, xs as i32, suh, sc, cols as i32);
                run!(st, self.input, cols / 128, m, 128, x, xs as i32, suh, scr.addr(), sc, cols as i32);
                run!(st, f, rows / 64, m.div_ceil(128), 256, w.ptr, scr.addr(), sc, y, ys as i32, m as i32, cols as i32, rows as i32,
                     h as i32, gr as i32);
            } else {
                run!(st, self.input, cols / 128, m, 128, x, xs as i32, suh, scr.addr(), 0u64, cols as i32);
                run!(st, few, rows / 16, 1, 64, w.ptr, scr.addr(), y, ys as i32, m as i32, cols as i32, rows as i32,
                     h as i32, gr as i32, 0u64);
            }
            run!(st, self.out, rows / 128, m, 128, y, ys as i32, svh, w.scale, rows as i32, h as i32, gr as i32);
        }
        Ok(())
    }

    /// `Backend::gemv_rows_n`: rows `ids[0..n_ids]` of the products. Each row costs its 128-row band.
    pub(super) fn mul_ids(&self, g: &Gpu, w: &GpuTensor, x: u64, xs: usize, ids: u64, n_ids: usize, y: u64, nt: usize) -> anyhow::Result<()> {
        let s = w.exl3.context("EXL3 tensor without its layout")?;
        anyhow::ensure!(s.groups[1] <= 1, "EXL3 row selection of a permuted matrix");
        let few = self.rows[s.k2 as usize].as_ref().context("EXL3 rate")?;
        let (cols, bs) = (w.cols, 128 * n_ids);
        let xt = 16 * cols;
        let (st, scr) = self.stream(g, xt + 16 * bs)?;
        let band = scr.addr() + xt as u64;
        for t in (0..nt).step_by(4) {
            let m = (nt - t).min(4);
            run!(st, self.input, cols / 128, m, 128, x + 4 * (t * xs) as u64, xs as i32, w.ptr + s.suh_off as u64, scr.addr(), 0u64, cols as i32);
            run!(st, few, 8 * n_ids, 1, 64, w.ptr, scr.addr(), band, bs as i32, m as i32, cols as i32, w.rows as i32, 1i32, 1i32, ids);
            run!(st, self.out_ids, n_ids, m, 128, band, bs as i32, y + 4 * (t * n_ids) as u64, n_ids as i32, w.ptr + s.svh_off as u64, w.scale, ids);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::exl3::{Exl3Slice, dense_bytes, matmul_scalar, trellis_bytes};

    fn rng(s: &mut u64) -> u32 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*s >> 32) as u32
    }

    /// A random trellis (every bit pattern is one) with `suh` and `svh` of both signs and uneven sizes.
    fn blob(cols: usize, rows: usize, k2: u8, s: &mut u64) -> Vec<u8> {
        let mut b: Vec<u8> = (0..trellis_bytes(cols, rows, k2) / 4).flat_map(|_| rng(s).to_le_bytes()).collect();
        for i in 0..cols + rows {
            let m = (0.5 + (rng(s) % 1000) as f32 / 700.0) * if i < cols { 1.0 } else { 0.02 };
            b.extend(half::f16::from_f32(if rng(s) & 1 == 0 { m } else { -m }).to_le_bytes());
        }
        assert_eq!(b.len(), dense_bytes(cols, rows, k2));
        b
    }

    fn tensor(g: &Gpu, b: &[u8], cols: usize, rows: usize, spec: Exl3Slice) -> GpuTensor {
        let buf = g.alloc(b.len()).unwrap();
        g.htod(b, &buf, 0).unwrap();
        let mut w = GpuTensor::new(GgmlType::EXL3, rows, cols, buf).with_scale(1.5);
        w.exl3 = Some(spec);
        w
    }

    /// RMS error over RMS value, the worst row.
    fn worst(y: &[f32], want: &[f32], rows: usize) -> f64 {
        y.chunks(rows).zip(want.chunks(rows)).map(|(a, b)| {
            let (e, n) = a.iter().zip(b).fold((0f64, 0f64), |(e, n), (a, b)| (e + (*a as f64 - *b as f64).powi(2), n + (*b as f64).powi(2)));
            (e / n).sqrt()
        }).fold(0.0, |a: f64, e| if e.is_nan() { f64::INFINITY } else { a.max(e) })
    }

    /// Every rate, both product kernels and row groups inside, equal to and across a Hadamard band, against the CPU.
    #[test]
    fn products_match_cpu() {
        let Ok(g) = Gpu::new(0) else { return };
        let be: &dyn Backend = &g;
        let m = match Exl3::get(&g) { Ok(m) => m, Err(_) => return };
        let s = &mut 7u64;
        for k2 in [2u8, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16] {
            for (cols, rows, groups) in [(256, 384, [1, 1]), (384, 1536, [4, 3]), (128, 1152, [6, 3])] {
                let b = blob(cols, rows, k2, s);
                let spec = Exl3Slice::dense(cols, rows, b.len(), groups).unwrap();
                assert_eq!(spec.k2, k2);
                let w = tensor(&g, &b, cols, rows, spec);
                // Strides wider than the rows, and one activation 2^20 times the others: outside fp16 unscaled.
                for n in [1usize, 3, 4, 7, GEMM_MIN, 130, CHUNK + 5] {
                    let (xs, ys) = if n == 1 { (cols, rows) } else { (cols + 64, rows + 32) };
                    let mut x: Vec<f32> = (0..n * xs).map(|_| (rng(s) % 4001) as f32 / 1000.0 - 2.0).collect();
                    if n > 1 { for v in &mut x[xs..xs + cols] { *v *= 1048576.0; } }
                    let packed: Vec<f32> = x.chunks(xs).flat_map(|r| &r[..cols]).copied().collect();
                    let mut want = vec![0f32; n * rows];
                    matmul_scalar(spec, &b, cols, rows, &packed, n, &mut want, 1.5, |_| {});
                    let (xb, yb) = (be.zeros::<f32>(x.len()).unwrap(), be.zeros::<f32>(n * ys).unwrap());
                    be.put(&x, &xb, 0).unwrap();
                    m.mul(&g, &w, n, xb.addr(), xs, yb.addr(), ys).unwrap();
                    let y: Vec<f32> = be.get::<f32>(&yb, 0, n * ys).unwrap().chunks(ys).flat_map(|r| r[..rows].to_vec()).collect();
                    let (e, lim) = (worst(&y, &want, rows), if n >= GEMM_MIN && m.gemm[k2 as usize].is_some() { 1e-3 } else { 2e-6 });
                    assert!(e < lim, "k2 {k2} {rows}x{cols} groups {groups:?} n {n}: relative error {e:e}");
                }
            }
        }
    }

    #[test]
    fn selected_rows_match_the_product() {
        let Ok(g) = Gpu::new(0) else { return };
        let be: &dyn Backend = &g;
        let m = match Exl3::get(&g) { Ok(m) => m, Err(_) => return };
        let (cols, rows, n, s) = (384usize, 1024usize, 5usize, &mut 11u64);
        let b = blob(cols, rows, 12, s);
        let spec = Exl3Slice::dense(cols, rows, b.len(), [1, 1]).unwrap();
        let w = tensor(&g, &b, cols, rows, spec);
        let ids = [0u32, 1, 127, 128, 700, 701, 1023];
        let x: Vec<f32> = (0..n * cols).map(|_| (rng(s) % 4001) as f32 / 1000.0 - 2.0).collect();
        let mut full = vec![0f32; n * rows];
        matmul_scalar(spec, &b, cols, rows, &x, n, &mut full, 1.5, |_| {});
        let want: Vec<f32> = full.chunks(rows).flat_map(|r| ids.map(|i| r[i as usize])).collect();
        let (xb, ib, yb) = (be.zeros::<f32>(x.len()).unwrap(), be.zeros::<u32>(ids.len()).unwrap(), be.zeros::<f32>(n * ids.len()).unwrap());
        be.put(&x, &xb, 0).unwrap();
        be.put(&ids, &ib, 0).unwrap();
        g.gemv_rows_n(&w, xb.addr(), cols, 0, ib.addr(), ids.len(), yb.addr(), n).unwrap();
        let e = worst(&be.get::<f32>(&yb, 0, n * ids.len()).unwrap(), &want, ids.len());
        assert!(e < 2e-6, "relative error {e:e}");
        let _ = m;
    }

    /// Time of the native products beside Q8_0's, at the shapes and rates of the NemoChonk Nano pack.
    #[test]
    #[ignore = "timing, run alone"]
    fn speed() {
        let g = Gpu::new(0).unwrap();
        let be: &dyn Backend = &g;
        let m = Exl3::get(&g).unwrap();
        let s = &mut 3u64;
        for (cols, rows, k2) in [(3072usize, 3072usize, 8u8), (3072, 9216, 10), (3072, 1536, 10), (1536, 3072, 12), (4096, 3072, 10), (12288, 3072, 10)] {
            let b = blob(cols, rows, k2, s);
            let w = tensor(&g, &b, cols, rows, Exl3Slice::dense(cols, rows, b.len(), [1, 1]).unwrap());
            let q = crate::quant::exl3::unpack_dense_to_q8_0(&b, k2, cols, rows).unwrap();
            let qb = g.alloc(q.len()).unwrap();
            g.htod(&q, &qb, 0).unwrap();
            let q = GpuTensor::new(GgmlType::Q8_0, rows, cols, qb);
            let mut line = format!("{cols:>5} -> {rows:>5} K{:<3}", k2 as f32 / 2.0);
            for n in [1usize, 2, 4, 8, 16, 32, 128, 512] {
                let (x, y) = (be.zeros::<f32>(n * cols).unwrap(), be.zeros::<f32>(n * rows).unwrap());
                let time = |f: &dyn Fn()| {
                    f();
                    g.sync().unwrap();
                    let (reps, t) = (if n > 32 { 8 } else { 40 }, std::time::Instant::now());
                    for _ in 0..reps { f(); }
                    g.sync().unwrap();
                    t.elapsed().as_secs_f64() * 1e6 / reps as f64
                };
                let e = time(&|| m.mul(&g, &w, n, x.addr(), cols, y.addr(), rows).unwrap());
                let q8 = time(&|| if n <= 4 { g.gemvn(&q, x.addr(), cols, y.addr(), rows, n).unwrap() } else { g.gemm_dense(&q, n, x.addr(), cols, y.addr(), rows, 0).unwrap() });
                line += &format!(" | n{n} {e:.0}/{q8:.0}");
            }
            eprintln!("{line}   (us, EXL3/Q8_0)");
        }
    }
}
