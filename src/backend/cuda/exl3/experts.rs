//! Routed experts of NemoChonk's EXL3 packs: many (expert, token) pairs a launch, from slots anywhere in VRAM.
use super::*;
use crate::quant::exl3::{Exl3Slice, trellis_bytes};

/// Width of the latent an expert reads and writes, and of its hidden layer (as in exl3.cu).
const LAT: usize = 768;
const FF: usize = 4096;
/// Tokens a product block takes: few with fp32 inputs, or many on the tensor cores.
const FEW: usize = 4;
const MANY: usize = 128;
/// Expert addresses are passed as distances from the lowest one in these units.
const UNIT: u64 = 16;
/// Scratch floats a pair takes: the latent, the hidden row, its halves and a scale.
pub(crate) const SCRATCH: usize = LAT + FF + FF / 2 + 1;

/// One expert in VRAM at `at`, with the rates of its projections and the tokens and weights it runs for.
pub(crate) struct Job {
    pub at: u64,
    pub k2: [u8; 2],
    pub pairs: Vec<(usize, f32)>,
}

pub(super) struct Kernels {
    scale: CudaFunction,
    input: CudaFunction,
    act: CudaFunction,
    half: CudaFunction,
    reduce: CudaFunction,
    /// By rate. `many` is empty before sm_75.
    few: [Option<CudaFunction>; 17],
    many: [Option<CudaFunction>; 17],
}

/// Descriptors of an expert stored as `[up | down | up's scales | down's scales]`, the layout the kernels read. `up`
/// spans everything but down's scales, `down` starts at its trellis.
pub(crate) fn layout(up: &[u8], down: &[u8]) -> Option<[Exl3Slice; 2]> {
    let (a, b) = (crate::files::gguf::exl3_slice(up)?, crate::files::gguf::exl3_slice(down)?);
    (a.trellis_off == 0
        && b.trellis_off == 0
        && a.trellis_len == trellis_bytes(LAT, FF, a.k2)
        && b.trellis_len == trellis_bytes(FF, LAT, b.k2)
        && a.suh_off == a.trellis_len + b.trellis_len
        && a.svh_off == a.suh_off + 2 * LAT
        && b.suh_off == b.trellis_len + 2 * (LAT + FF)
        && b.svh_off == b.suh_off + 2 * FF
        && up.len() == a.svh_off + 2 * FF
        && down.len() == b.svh_off + 2 * LAT)
        .then_some([a, b])
}

/// Runs of whole jobs with at most `rows` pairs (one job alone may have more).
fn parts(jobs: &[Job], rows: usize) -> Vec<(usize, usize)> {
    let mut v: Vec<(usize, usize)> = Vec::new();
    let mut held = 0;
    for (i, j) in jobs.iter().enumerate() {
        match v.last_mut() {
            Some(p) if held + j.pairs.len() <= rows => { p.1 = i + 1; held += j.pairs.len(); }
            _ => { v.push((i, i + 1)); held = j.pairs.len(); }
        }
    }
    v
}

/// Pairs the scratch has to hold for `jobs` when they run in parts of at most `rows`.
pub(crate) fn scratch_rows(jobs: &[Job], rows: usize) -> usize { rows.min(jobs.iter().map(|j| j.pairs.len()).sum()).max(jobs.iter().map(|j| j.pairs.len()).max().unwrap_or(0)) }

/// Experts of the same rates that run on the same kernels: ranges of groups and pairs.
struct Run { k2: [u8; 2], many: bool, groups: (usize, usize), pairs: (usize, usize) }

impl Kernels {
    pub(super) fn new(m: &Arc<CudaModule>, many: bool) -> anyhow::Result<Self> {
        Ok(Self {
            scale: m.load_function("exl_scale")?,
            input: m.load_function("exl_in")?,
            act: m.load_function("exl_act")?,
            half: m.load_function("exl_half")?,
            reduce: m.load_function("exl_reduce")?,
            few: rates(m, "exl_few")?,
            many: if many { rates(m, "exl_many")? } else { std::array::from_fn(|_| None) },
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run(&self, g: &Gpu, meta: &mut Buf, work: u64, latent: u64, out: u64, n: usize, jobs: &mut [Job], rows: usize, clear: bool) -> anyhow::Result<()> {
        let be: &dyn Backend = g;
        if clear { be.memset(&Buf::new(out, 4 * n * LAT, ()))?; }
        let Some(base) = jobs.iter().map(|j| j.at).min() else { return Ok(()) };
        let is_many = |j: &Job| j.pairs.len() >= GEMM_MIN && j.k2.iter().all(|&k| self.many[k as usize].is_some());
        jobs.sort_by_key(|j| (is_many(j), j.k2, j.at));
        let held = scratch_rows(jobs, rows);
        // By part: [groups | pairs | first pair of each token | pairs by token].
        let mut words: Vec<u32> = Vec::new();
        let mut plan = Vec::new();
        for (a, b) in parts(jobs, rows) {
            let (mut groups, mut pairs) = (Vec::new(), Vec::new());
            let mut start = vec![0u32; n + 1];
            let mut runs: Vec<Run> = Vec::new();
            for j in &jobs[a..b] {
                anyhow::ensure!((j.at - base) % UNIT == 0, "expert slots not aligned");
                let (off, many) = (u32::try_from((j.at - base) / UNIT)?, is_many(j));
                let (g0, p0) = (groups.len() / 6, pairs.len() / 3);
                for set in j.pairs.chunks(if many { MANY } else { FEW }) {
                    let g = (groups.len() / 6) as u32;
                    groups.extend([off, j.k2[0] as u32, j.k2[1] as u32, (pairs.len() / 3) as u32, set.len() as u32, 0]);
                    for &(t, w) in set {
                        anyhow::ensure!(t < n, "EXL3 route out of range");
                        pairs.extend([g, t as u32, w.to_bits()]);
                        start[t + 1] += 1;
                    }
                }
                let (g1, p1) = (groups.len() / 6, pairs.len() / 3);
                match runs.last_mut() {
                    Some(r) if r.k2 == j.k2 && r.many == many => { r.groups.1 = g1; r.pairs.1 = p1; }
                    _ => runs.push(Run { k2: j.k2, many, groups: (g0, g1), pairs: (p0, p1) }),
                }
            }
            for t in 0..n { start[t + 1] += start[t]; }
            let mut next = start.clone();
            let mut order = vec![0u32; pairs.len() / 3];
            for (q, p) in pairs.chunks_exact(3).enumerate() {
                order[next[p[1] as usize] as usize] = q as u32;
                next[p[1] as usize] += 1;
            }
            plan.push((words.len(), groups.len() / 6, order.len(), runs));
            for v in [groups, pairs, start, order] { words.extend(v); }
        }
        if meta.len() < 4 * words.len() {
            *meta = Buf::new(0, 0, ());
            *meta = g.alloc(4 * words.len().next_multiple_of(1024))?;
        }
        be.put(&words, meta, 0)?;
        let st = g.st();
        // The latent (halves use the first half), the hidden row, its halves and the scales.
        let x = work;
        let h = x + (4 * held * LAT) as u64;
        let hx = h + (4 * held * FF) as u64;
        let sc = hx + (2 * held * FF) as u64;
        for (at, n_groups, n_pairs, runs) in plan {
            let word = |i: usize| meta.addr() + 4 * (at + i) as u64;
            let (gs, ps) = (word(0), word(6 * n_groups));
            for r in runs {
                let (g0, gn) = (r.groups.0 as i32, r.groups.1 - r.groups.0);
                let (p0, pn) = (r.pairs.0 as i32, r.pairs.1 - r.pairs.0);
                let product = if r.many { &self.many } else { &self.few };
                let f = r.k2.map(|k| product[k as usize].as_ref());
                let (up, down) = (f[0].context("EXL3 rate")?, f[1].context("EXL3 rate")?);
                if r.many {
                    // Halves indexed by pair, inside this run's own rows: those before hold finished products.
                    let x16 = x + (2 * r.pairs.0 * LAT) as u64;
                    run!(st, self.scale, pn, 1, 256, base, gs, ps, p0, latent, sc, 0i32);
                    run!(st, self.input, LAT / 128, pn, 128, base, gs, ps, p0, latent, x16, sc);
                    run!(st, up, FF / 64, gn, 256, base, gs, g0, x16, sc, h, 0i32);
                    run!(st, self.act, FF / 128, pn, 128, base, gs, ps, p0, h, 1i32);
                    run!(st, self.scale, pn, 1, 256, base, gs, ps, p0, h, sc, 1i32);
                    run!(st, self.half, FF / 128, pn, 128, p0, h, hx, sc);
                    run!(st, down, LAT / 64, gn, 256, base, gs, g0, hx, sc, x, 1i32);
                } else {
                    run!(st, self.input, LAT / 128, pn, 128, base, gs, ps, p0, latent, x, 0u64);
                    run!(st, up, FF / 16, gn, 64, base, gs, g0, x, h, 0i32);
                    run!(st, self.act, FF / 128, pn, 128, base, gs, ps, p0, h, 0i32);
                    run!(st, down, LAT / 16, gn, 64, base, gs, g0, h, x, 1i32);
                }
            }
            run!(st, self.reduce, LAT / 128, n, 128, base, gs, ps, x, out, word(6 * n_groups + 3 * n_pairs), word(6 * n_groups + 3 * n_pairs + n + 1));
        }
        Ok(())
    }
}

/// Compile and load the kernels.
pub(crate) fn prepare(g: &Gpu) -> anyhow::Result<()> { Exl3::get(g)?.experts().map(|_| ()) }

/// Queue `out[t] = sum of weight * expert(latent[t])` for `n` tokens. `work` holds `SCRATCH` floats for each of
/// `scratch_rows(jobs, rows)` pairs; `meta` grows as needed. Without `clear`, adds to `out`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run(g: &Gpu, meta: &mut Buf, work: u64, latent: u64, out: u64, n: usize, jobs: &mut [Job], rows: usize, clear: bool) -> anyhow::Result<()> {
    Exl3::get(g)?.experts()?.run(g, meta, work, latent, out, n, jobs, rows, clear)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::exl3::matmul_scalar;

    /// Experts of several rates for one token up to more than a block takes, in one part and in many, against the CPU.
    #[test]
    fn mixed_groups_match_cpu() {
        let Ok(g) = Gpu::new(0) else { return };
        if Exl3::get(&g).is_err() { return; }
        let be: &dyn Backend = &g;
        let mut s = 5u64;
        let mut rng = || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (s >> 32) as u32 };
        let n = 150;
        let latent: Vec<f32> = (0..n * LAT).map(|_| (rng() % 4001) as f32 / 1000.0 - 2.0).collect();
        let shapes = [([4u8, 4u8], 1usize), ([4, 4], 40), ([5, 5], 3), ([4, 5], 9), ([6, 4], 8), ([5, 5], 150), ([4, 4], 5), ([6, 6], 12)];
        let (mut want, mut jobs, mut slots) = (vec![0f32; n * LAT], vec![], vec![]);
        for (k2, count) in shapes {
            let (a, b) = (trellis_bytes(LAT, FF, k2[0]), trellis_bytes(FF, LAT, k2[1]));
            let mut blob: Vec<u8> = (0..(a + b) / 4).flat_map(|_| rng().to_le_bytes()).collect();
            for i in 0..2 * (LAT + FF) {
                let v = (0.5 + (rng() % 1000) as f32 / 1000.0) * if i < LAT || (LAT + FF..LAT + 2 * FF).contains(&i) { 1.0 } else { 0.02 };
                blob.extend(half::f16::from_f32(if rng() & 1 == 0 { v } else { -v }).to_le_bytes());
            }
            let up = Exl3Slice { k2: k2[0], trellis_off: 0, trellis_len: a, suh_off: a + b, svh_off: a + b + 2 * LAT, groups: [1, 1] };
            let down = Exl3Slice { k2: k2[1], trellis_off: a, trellis_len: b, suh_off: a + b + 2 * (LAT + FF), svh_off: a + b + 2 * (LAT + 2 * FF), groups: [1, 1] };
            let first = rng() as usize % (n - count + 1);
            let pairs: Vec<(usize, f32)> = (first..first + count).map(|t| (t, 0.05 + (rng() % 100) as f32 / 200.0)).collect();
            let mut h = vec![0f32; count * FF];
            matmul_scalar(up, &blob, LAT, FF, &latent[first * LAT..(first + count) * LAT], count, &mut h, 1.0, |_| {});
            for v in &mut h { let t = 16.0 * (v.max(0.0) / 16.0).tanh(); *v = t * t; }
            let mut y = vec![0f32; count * LAT];
            matmul_scalar(down, &blob, FF, LAT, &h, count, &mut y, 1.0, |_| {});
            for (&(t, w), y) in pairs.iter().zip(y.chunks_exact(LAT)) { for (o, v) in want[t * LAT..].iter_mut().zip(y) { *o += w * v; } }
            let slot = g.alloc(blob.len()).unwrap();
            g.htod(&blob, &slot, 0).unwrap();
            jobs.push((slot.addr(), k2, pairs));
            slots.push(slot);
        }
        let (x, out) = (be.zeros::<f32>(latent.len()).unwrap(), be.zeros::<f32>(want.len()).unwrap());
        be.put(&latent, &x, 0).unwrap();
        for rows in [4096, 60, 1] {
            let mut jobs: Vec<Job> = jobs.iter().map(|j| Job { at: j.0, k2: j.1, pairs: j.2.clone() }).collect();
            let work = g.alloc(4 * scratch_rows(&jobs, rows) * SCRATCH).unwrap();
            run(&g, &mut Buf::new(0, 0, ()), work.addr(), x.addr(), out.addr(), n, &mut jobs, rows, true).unwrap();
            let got = be.get::<f32>(&out, 0, want.len()).unwrap();
            for t in 0..n {
                let (a, b) = (&got[t * LAT..(t + 1) * LAT], &want[t * LAT..(t + 1) * LAT]);
                let (e, m) = a.iter().zip(b).fold((0f64, 0f64), |(e, m), (a, b)| (e + (*a as f64 - *b as f64).powi(2), m + (*b as f64).powi(2)));
                assert!(e.sqrt() <= 2e-3 * m.sqrt(), "parts of {rows}, token {t}: relative error {:e}", (e / m).sqrt());
            }
        }
    }

    /// Time of a token's experts, whole and by stage, at the pack's most common rate.
    #[test]
    #[ignore = "timing, run alone"]
    fn speed() {
        let g = Gpu::new(0).unwrap();
        let be: &dyn Backend = &g;
        let len = 2 * trellis_bytes(LAT, FF, 4) + 4 * (LAT + FF);
        let slots = g.alloc(64 * len.next_multiple_of(256)).unwrap();
        let junk: Vec<u8> = (0..slots.len()).map(|i| (i * 2654435761usize >> 13) as u8 & 0x3f).collect();
        g.htod(&junk, &slots, 0).unwrap();
        let (mut meta, work) = (Buf::new(0, 0, ()), g.alloc(4 * 4096 * SCRATCH).unwrap());
        let (latent, out) = (be.zeros::<f32>(2048 * LAT).unwrap(), be.zeros::<f32>(2048 * LAT).unwrap());
        for (experts, pairs) in [(1usize, 1usize), (3, 1), (6, 1), (10, 1), (20, 2), (60, 8), (60, 9), (60, 40), (30, 128)] {
            let jobs = || -> Vec<Job> { (0..experts).map(|e| Job { at: slots.addr() + (e * len.next_multiple_of(256)) as u64, k2: [4, 4], pairs: (0..pairs).map(|t| (t, 0.1)).collect() }).collect() };
            let mut line = format!("{experts:>3} experts, {pairs:>3} tokens:");
            for only in [None, Some("in"), Some("up"), Some("act"), Some("down"), Some("reduce"), Some("none")] {
                unsafe { match only { Some(o) => std::env::set_var("ONLY", o), None => std::env::remove_var("ONLY") } }
                let mut go = || run(&g, &mut meta, work.addr(), latent.addr(), out.addr(), pairs, &mut jobs(), 4096, true).unwrap();
                go();
                g.sync().unwrap();
                let t = std::time::Instant::now();
                for _ in 0..100 { go(); }
                g.sync().unwrap();
                line += &format!(" {} {:.0}", only.unwrap_or("all"), t.elapsed().as_secs_f64() * 1e4);
            }
            eprintln!("{line} us");
        }
    }
}
