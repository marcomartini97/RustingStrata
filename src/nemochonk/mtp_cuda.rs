//! CUDA-only resources for a speculative window. The target's head and
//! recurrent state remain owned by the normal model.
use super::*;
use crate::{
    backend::{Backend, Buf, GpuTensor},
    cuda::{Gpu, cfg},
    quant::GgmlType,
};
use cudarc::driver::{CudaFunction, PushKernelArg};

macro_rules! launch {
    ($gpu:expr, $f:expr, $x:expr, $y:expr, $nt:expr, $($arg:expr),+ $(,)?) => {{
        let mut b=$gpu.stream.launch_builder(&$f);
        $(let arg=$arg; b.arg(&arg);)+
        // SAFETY: arguments have the layout in nemo_mtp.cu. All buffers
        // belong to this card and stay live on its ordered main stream.
        unsafe { b.launch(cfg(($x as u32,$y as u32),$nt,0)) }?;
    }}
}

struct Screen {
    head: GpuTensor,
    codes: Buf,
    scales: Buf,
    input: Buf,
    quant: Buf,
    scores: Buf,
    ids: Buf,
    score: CudaFunction,
}

impl Screen {
    /// `host`: the head's bytes, from which an EXL3 head is fitted (its trellis has no blocks to fit).
    fn new(gpu: &Gpu, head: &GpuTensor, host: &[u8], fit: CudaFunction, score: CudaFunction) -> Result<Self> {
        ensure!(
            matches!(head.ty, GgmlType::Q8_0 | GgmlType::EXL3)
                && head.cols == D
                && head.rows >= 64
                && head.rows % 2 == 0
                && head.rows <= i32::MAX as usize / (D / 32 * 34)
                && head.scale > 0.,
            "unsupported output projection"
        );
        let groups = head.rows * (D / 32);
        let codes = gpu.alloc(groups * 8)?;
        let scales = gpu.alloc(groups * 2)?;
        let input = gpu.alloc(4 * D)?;
        let quant = gpu.alloc(D + D / 8)?;
        let scores = gpu.alloc(4 * head.rows)?;
        let ids = gpu.alloc(4 * 64)?;
        let fit_rows = |q8: u64, first: usize, rows: usize| -> Result<()> {
            let (at, n) = (first * (D / 32), rows * (D / 32));
            launch!(
                gpu,
                fit,
                n.div_ceil(128),
                1,
                128,
                q8,
                codes.addr() + 8 * at as u64,
                scales.addr() + 2 * at as u64,
                n as i32
            );
            Ok(())
        };
        if head.ty == GgmlType::Q8_0 {
            fit_rows(head.ptr, 0, head.rows)?;
        } else {
            let s = crate::gguf::exl3_slice(host).context("EXL3 head descriptor")?;
            let part = 128 * 128;
            let q8 = gpu.alloc(part.min(head.rows) * (D / 32 * 34))?;
            for first in (0..head.rows).step_by(part) {
                let rows = part.min(head.rows - first);
                let bands = first / 128..(first + rows) / 128;
                let w = crate::exl3::unpack_bands_to_q8_0(host, s.k2, D, head.rows, bands)?;
                gpu.htod(&w, &q8, 0)?;
                fit_rows(q8.addr(), first, rows)?;
            }
            gpu.sync()?;
        }
        Ok(Self {
            head: head.clone(),
            codes,
            scales,
            input,
            quant,
            scores,
            ids,
            score,
        })
    }

    fn pick(&self, gpu: &Gpu, h: &[f32]) -> Result<u32> {
        ensure!(h.len() == D, "draft head input size");
        let be: &dyn Backend = gpu;
        be.put(h, &self.input, 0)?;
        gpu.quant_xq(self.input.addr(), D, D, 1, self.quant.addr())?;
        let n = self.head.rows;
        launch!(
            gpu,
            self.score,
            n.div_ceil(4),
            1,
            128,
            self.codes.addr(),
            self.scales.addr(),
            self.quant.addr(),
            self.scores.addr(),
            n as i32
        );
        // The backend's top-k limit is 32. Screen two vocabulary halves
        // independently, then score all 64 candidates with the target Q8 head.
        let top = gpu
            .topk_rows(self.scores.addr(), n / 2, 2, 32)?
            .context("draft shortlist unavailable")?;
        let mut ids = [0u32; 64];
        for (i, (id, _)) in top.into_iter().enumerate() {
            ids[i] = id + (i / 32 * n / 2) as u32;
        }
        ids.sort_unstable();
        be.put(&ids, &self.ids, 0)?;
        gpu.gemv_rows_n(
            &self.head,
            self.input.addr(),
            D,
            self.quant.addr(),
            self.ids.addr(),
            64,
            self.scores.addr(),
            1,
        )?;
        let exact = be.get::<f32>(&self.scores, 0, 64)?;
        Ok(ids[ops::argmax(&exact)])
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum VerifyMode {
    Off,
    Hybrid,
    All,
}

struct Verify {
    input: CudaFunction,
    project: CudaFunction,
    mid: CudaFunction,
    reduce: CudaFunction,
    weights: Buf,
    groups: Buf,
    pairs: Buf,
    x: Buf,
    y: Buf,
    max_pairs: usize,
    mode: VerifyMode,
}

pub(super) struct Card {
    screen: Option<Screen>,
    verify: Option<Verify>,
}

impl Card {
    fn new(gpu: &Gpu, head: Option<(&GpuTensor, &[u8])>, pairs: usize, mode: VerifyMode) -> Result<Self> {
        let cc = gpu.ctx.compute_capability()?;
        ensure!(cc >= (6, 1), "MTP CUDA requires dp4a");
        let arch = format!("sm_{}{}", cc.0, cc.1);
        let module = gpu.ctx.load_module(crate::cuda::ptx(
            include_str!("../cuda/nemo_mtp.cu"),
            &arch,
            cc,
        )?)?;
        let screen = head
            .map(|(head, host)| {
                Screen::new(
                    gpu,
                    head,
                    host,
                    module.load_function("fit_head")?,
                    module.load_function("screen_head")?,
                )
            })
            .transpose()
            .unwrap_or_else(|e| {
                crate::say!("NemoChonk: full draft head ({e:#})");
                None
            });
        let verify = if pairs == 0 || mode == VerifyMode::Off {
            None
        } else {
            // Reserve enough for the common K4-K6 experts. Wider layers
            // grow this staging buffer only if their actual selection needs it.
            let bytes = 2 * crate::exl3::dense_bytes(LAT, FF, 6) * pairs;
            let make = || -> Result<Verify> {
                Ok(Verify {
                    input: module.load_function("exl_input")?,
                    project: module.load_function("exl_project")?,
                    mid: module.load_function("exl_mid")?,
                    reduce: module.load_function("exl_reduce")?,
                    weights: gpu.alloc(bytes)?,
                    groups: gpu.alloc(24 * pairs)?,
                    pairs: gpu.alloc(12 * pairs)?,
                    x: gpu.alloc(4 * pairs * LAT)?,
                    y: gpu.alloc(4 * pairs * FF)?,
                    max_pairs: pairs,
                    mode,
                })
            };
            make()
                .map_err(|e| crate::say!("NemoChonk: CPU verification experts ({e:#})"))
                .ok()
        };
        Ok(Self { screen, verify })
    }

    pub(super) fn load(output: &Mat, layers: &[Layer], pairs: usize) -> Vec<Option<Self>> {
        let Some(mtx) = mat::dev::get() else {
            return vec![];
        };
        let dev = mtx.lock().unwrap();
        // On PCIe 3.0 x16 + 16-core AVX-512, streaming EXL3 experts through the
        // pageable staging ring (~7 GB/s effective) is slower than CPU EXL3 decode
        // (~14 GB/s from DDR5) at depths 1-2 and only breaks even in hybrid mode
        // at depth 3. Keep the 2-bit draft head active by default and GPU/hybrid
        // EXL3 verification opt-in.
        let mode = match std::env::var("STRATA_NEMO_MTP_GPU_EXPERTS").as_deref() {
            Ok("1" | "hybrid") => VerifyMode::Hybrid,
            Ok("all") => VerifyMode::All,
            _ => VerifyMode::Off,
        };
        let has_exl = layers.iter().any(|l| {
            l.ffn
                .as_ref()
                .and_then(|f| f.moe.as_ref())
                .is_some_and(|m| m.up.ty == GgmlType::EXL3)
        });
        let exl_mode = if has_exl { mode } else { VerifyMode::Off };
        dev.parts
            .iter()
            .enumerate()
            .map(|(i, part)| {
                let gpu = part.be.cuda_gpu()?;
                let head = dev
                    .resident_on(output, i)
                    .then(|| (dev.tensor(output.gpu.unwrap()), output.data))
                    .filter(|(w, _)| matches!(w.ty, GgmlType::Q8_0 | GgmlType::EXL3));
                if exl_mode == VerifyMode::Off && head.is_none() {
                    return None;
                }
                let card = Self::new(gpu, head, pairs, exl_mode)
                    .map_err(|e| {
                        crate::say!("NemoChonk: CUDA MTP acceleration unavailable ({e:#})")
                    })
                    .ok()?;
                if card.screen.is_some() {
                    crate::say!("NemoChonk: GPU {i} 2-bit draft head with 64-row {} rescore", output.ty.name());
                }
                if let Some(v) = &card.verify {
                    let kind = match v.mode {
                        VerifyMode::All => "all-GPU",
                        VerifyMode::Hybrid => "hybrid CPU+GPU",
                        VerifyMode::Off => unreachable!(),
                    };
                    crate::say!("NemoChonk: GPU {i} EXL3 verification experts ({kind})");
                }
                Some(card)
            })
            .collect()
    }

    pub(super) fn verify_mode(&self) -> VerifyMode {
        self.verify.as_ref().map_or(VerifyMode::Off, |v| v.mode)
    }

    pub(super) fn max_pairs(&self) -> usize {
        self.verify.as_ref().map_or(0, |v| v.max_pairs)
    }

    pub(super) fn pick(cards: &mut [Option<Self>], h: &[f32]) -> Option<u32> {
        let (i, card) = cards.iter_mut().enumerate().find_map(|(i, c)| {
            let c = c.as_mut()?;
            c.screen.is_some().then_some((i, c))
        })?;
        let dev = mat::dev::get()?.lock().unwrap();
        match card.screen.as_ref()?.pick(dev.parts[i].be.cuda_gpu()?, h) {
            Ok(id) => Some(id),
            Err(e) => {
                crate::say!("NemoChonk: falling back to full draft head ({e:#})");
                card.screen = None;
                None
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn verify(
        &mut self,
        be: &dyn Backend,
        m: &Moe,
        io: &Buf,
        out: &Buf,
        n: usize,
        routes: &[(usize, usize, f32)],
        cfg: &Config,
    ) -> bool {
        let Some(v) = &mut self.verify else {
            return false;
        };
        let Some(gpu) = be.cuda_gpu() else {
            return false;
        };
        if let Err(e) = v.run(gpu, m, io, out, n, routes, cfg) {
            crate::say!("NemoChonk: falling back to CPU EXL3 experts ({e:#})");
            self.verify = None;
            return false;
        }
        true
    }
}

impl Verify {
    #[allow(clippy::too_many_arguments)]
    fn run(
        &mut self,
        gpu: &Gpu,
        m: &Moe,
        io: &Buf,
        out: &Buf,
        n: usize,
        routes: &[(usize, usize, f32)],
        cfg: &Config,
    ) -> Result<()> {
        let p = routes.len();
        ensure!(
            n > 0
                && p > 0
                && p <= self.max_pairs
                && io.len() >= 4 * n * (cfg.n_expert + LAT)
                && out.len() >= 4 * n * LAT,
            "invalid EXL3 window"
        );
        // Group active routes by unique expert so each trellis tile is loaded and
        // decoded once across all token pairs sharing that expert (up to 4 per group).
        let mut by_exp: Vec<Option<usize>> = vec![None; cfg.n_expert];
        let mut staged: Vec<(u32, u32, u32, Vec<(usize, f32)>)> = Vec::new();
        let mut copies: Vec<(usize, &[u8])> = Vec::new();
        let mut bytes = 0usize;
        for &(tok, e, weight) in routes {
            ensure!(tok < n && e < cfg.n_expert, "EXL3 route out of range");
            let idx = if let Some(idx) = by_exp[e] {
                idx
            } else {
                let u = m.up.expert_host(e, cfg.n_expert);
                let d = m.down.expert_host(e, cfg.n_expert);
                let a = crate::gguf::exl3_slice(u.data).context("up descriptor")?;
                let b = crate::gguf::exl3_slice(d.data).context("down descriptor")?;
                // Up contains both trellises followed by up's scales. Down
                // ends with the remaining scales. Copy each unique blob once,
                // merging into one transfer when contiguous in memory.
                ensure!(
                    a.trellis_off == 0
                        && b.trellis_off == 0
                        && a.trellis_len == crate::exl3::trellis_bytes(LAT, FF, a.k2)
                        && b.trellis_len == crate::exl3::trellis_bytes(FF, LAT, b.k2)
                        && a.suh_off == a.trellis_len + b.trellis_len
                        && a.svh_off == a.suh_off + 2 * LAT
                        && b.suh_off == b.trellis_len + 2 * (LAT + FF)
                        && b.svh_off == b.suh_off + 2 * FF
                        && u.data.len() == a.svh_off + 2 * FF
                        && d.data.len() == b.svh_off + 2 * LAT,
                    "invalid EXL3 expert layout"
                );
                let off = u32::try_from(bytes)?;
                let d_tail = &d.data[b.suh_off..];
                if std::ptr::eq(u.data.as_ptr().wrapping_add(u.data.len()), d_tail.as_ptr()) {
                    // SAFETY: both slices lie within the same contiguous mapped/arena expert slab.
                    let combined = unsafe {
                        std::slice::from_raw_parts(u.data.as_ptr(), u.data.len() + d_tail.len())
                    };
                    copies.push((bytes, combined));
                    bytes += combined.len();
                } else {
                    copies.push((bytes, u.data));
                    bytes += u.data.len();
                    copies.push((bytes, d_tail));
                    bytes += d_tail.len();
                }
                let idx = staged.len();
                staged.push((off, a.k2 as u32, b.k2 as u32, Vec::with_capacity(n)));
                by_exp[e] = Some(idx);
                idx
            };
            staged[idx].3.push((tok, weight));
        }

        let mut groups_u32 = Vec::with_capacity(staged.len() * 6);
        let mut pairs_u32 = Vec::with_capacity(p * 3);
        let mut first = 0u32;
        let mut n_groups = 0usize;
        for (off, ku, kd, members) in staged {
            for chunk in members.chunks(4) {
                let g_idx = n_groups as u32;
                let count = chunk.len() as u32;
                groups_u32.extend([off, ku, kd, first, count, 0u32]);
                for &(tok, weight) in chunk {
                    pairs_u32.extend([g_idx, tok as u32, weight.to_bits()]);
                }
                first += count;
                n_groups += 1;
            }
        }
        if groups_u32.len() * 4 > self.groups.len() {
            self.groups = gpu.alloc(groups_u32.len() * 4)?;
        }
        if self.weights.len() < bytes {
            self.weights = gpu.alloc(bytes)?;
        }
        let be: &dyn Backend = gpu;
        for (off, slice) in copies {
            be.htod(slice, &self.weights, off)?;
        }
        be.put(&groups_u32, &self.groups, 0)?;
        be.put(&pairs_u32, &self.pairs, 0)?;
        let w = self.weights.addr();
        let g = self.groups.addr();
        let pr = self.pairs.addr();
        let x = self.x.addr();
        let y = self.y.addr();
        let latent = io.addr() + (4 * n * cfg.n_expert) as u64;
        launch!(gpu, self.input, LAT / 128, p, 128, w, g, pr, latent, x);
        launch!(gpu, self.project, FF / 16, n_groups, 128, w, g, x, y, 0i32);
        launch!(gpu, self.mid, FF / 128, p, 128, w, g, pr, y);
        launch!(gpu, self.project, LAT / 16, n_groups, 128, w, g, y, x, 1i32);
        launch!(
            gpu,
            self.reduce,
            LAT / 128,
            n,
            128,
            w,
            g,
            pr,
            x,
            out.addr(),
            p as i32
        );
        Ok(())
    }
}

#[cfg(test)]
pub(super) fn check_checkpoint(model: &mut Model<'_>) -> Result<()> {
    let cards = &mut model.mtp.as_mut().unwrap().cards;
    let card = cards[0].as_mut().context("test needs CUDA on one GPU")?;
    let screen = card.screen.as_ref().context("missing Q8 screen")?;
    let dev = mat::dev::get().unwrap().lock().unwrap();
    let be = &*dev.parts[0].be;
    let gpu = be.cuda_gpu().unwrap();
    // Keep testing the CUDA EXL3 verifier even when STRATA_NEMO_MTP_GPU_EXPERTS defaults off.
    let mut temp_card;
    let v = if let Some(v) = card.verify.as_mut() {
        v
    } else {
        temp_card = Card::new(gpu, None, model.cfg.n_used * 4, VerifyMode::Hybrid)?;
        temp_card.verify.as_mut().context("missing EXL3 verifier")?
    };
    // A row's own direction gives a high-margin nearest neighbour.
    for id in [1234, model.output.rows - 100] {
        let mut h = vec![0.; D];
        model.output.row_into(id, &mut h);
        let picked = screen.pick(gpu, &h)?;
        let logits = be.alloc(4 * model.output.rows)?;
        gpu.gemv(&screen.head, screen.input.addr(), logits.addr())?;
        let reference = be.get::<f32>(&logits, 0, model.output.rows)?;
        assert_eq!(picked as usize, ops::argmax(&reference));
    }
    let m = model
        .layers
        .iter()
        .find_map(|l| l.ffn.as_ref()?.moe.as_ref())
        .unwrap();
    let cfg = &model.cfg;
    let mut ids = Vec::new();
    for k in [4, 5, 6] {
        if let Some(id) = (0..cfg.n_expert).find(|&e| {
            crate::gguf::exl3_slice(m.up.expert_host(e, cfg.n_expert).data)
                .unwrap()
                .k2
                == k
        }) {
            ids.push(id);
        }
    }
    assert!(!ids.is_empty());
    let x: Vec<_> = (0..2 * LAT).map(|i| (i as f32 * 0.71).sin()).collect();
    let io = be.alloc(8 * (cfg.n_expert + LAT))?;
    let out = be.alloc(8 * LAT)?;
    let check_routes =
        |v: &mut Verify, routes: &[(usize, usize, f32)], label: &str| -> Result<()> {
            be.put(&x, &io, 2 * cfg.n_expert)?;
            v.run(gpu, m, &io, &out, 2, routes, cfg)?;
            let got = be.get::<f32>(&out, 0, 2 * LAT)?;
            let mut want = vec![0.; 2 * LAT];
            for &(tok, e, w) in routes {
                let base = tok * LAT;
                let mut a = rows(&m.up.expert_host(e, cfg.n_expert), &x[base..base + LAT]);
                activate(&mut a);
                let b = rows(&m.down.expert_host(e, cfg.n_expert), &a);
                for j in 0..LAT {
                    want[base + j] += b[j] * w;
                }
            }
            let denom = dot(&want, &want);
            let err = got
                .iter()
                .zip(&want)
                .map(|(x, y)| (x - y).powi(2))
                .sum::<f32>()
                / denom;
            eprintln!("EXL3 {label} relative RMS error {}", err.sqrt());
            assert!(err.sqrt() < 1e-4, "{label} RMS error {}", err.sqrt());
            Ok(())
        };
    // Full-GPU window with shared experts across both tokens (exercises count > 1).
    let full_routes: Vec<_> = (0..2 * cfg.n_used)
        .map(|i| (i / cfg.n_used, ids[i % ids.len()], (i + 1) as f32 * 0.01))
        .collect();
    check_routes(v, &full_routes, "full-gpu")?;
    // Partial/hybrid window: only token 0 has GPU experts; token 1 must be exact 0.0.
    let partial_routes: Vec<_> = (0..2.min(ids.len()))
        .map(|i| (0usize, ids[i], (i + 1) as f32 * 0.03))
        .collect();
    be.put(&x, &io, 2 * cfg.n_expert)?;
    v.run(gpu, m, &io, &out, 2, &partial_routes, cfg)?;
    let got_partial = be.get::<f32>(&out, 0, 2 * LAT)?;
    let mut want0 = vec![0.; LAT];
    for &(_, e, w) in &partial_routes {
        let mut a = rows(&m.up.expert_host(e, cfg.n_expert), &x[..LAT]);
        activate(&mut a);
        let b = rows(&m.down.expert_host(e, cfg.n_expert), &a);
        for j in 0..LAT {
            want0[j] += b[j] * w;
        }
    }
    let err0 = got_partial[..LAT]
        .iter()
        .zip(&want0)
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f32>()
        / dot(&want0, &want0);
    eprintln!("EXL3 hybrid token-0 relative RMS error {}", err0.sqrt());
    assert!(err0.sqrt() < 1e-4);
    assert!(
        got_partial[LAT..].iter().all(|&v| v == 0.0),
        "token 1 with no GPU experts must be exact 0.0"
    );
    Ok(())
}
