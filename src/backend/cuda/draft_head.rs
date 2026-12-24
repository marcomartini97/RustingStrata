//! Picks a draft token with a 2-bit copy of a model's output layer: the best 64 rows by it are scored with the real one.
//! For draft heads that share the output layer of their model.
use crate::{backend::{Backend, Buf, GpuTensor, cuda::{Gpu, cfg}}, tensor::mat::{self, Mat}, cpu::ops, quant::GgmlType};
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaFunction, PushKernelArg};

macro_rules! launch {
    ($gpu:expr, $f:expr, $x:expr, $y:expr, $nt:expr, $($arg:expr),+ $(,)?) => {{
        let mut b=$gpu.stream.launch_builder(&$f);
        $(let arg=$arg; b.arg(&arg);)+
        // SAFETY: arguments have the layout in draft_head.cu. All buffers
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
                && head.cols.is_multiple_of(32)
                && head.rows >= 64
                && head.rows % 2 == 0
                && head.rows <= i32::MAX as usize / (head.cols / 32 * 34)
                && head.scale > 0.,
            "unsupported output projection"
        );
        let d = head.cols;
        let groups = head.rows * (d / 32);
        let codes = gpu.alloc(groups * 8)?;
        let scales = gpu.alloc(groups * 2)?;
        let input = gpu.alloc(4 * d)?;
        let quant = gpu.alloc(d + d / 8)?;
        let scores = gpu.alloc(4 * head.rows)?;
        let ids = gpu.alloc(4 * 64)?;
        let fit_rows = |q8: u64, first: usize, rows: usize| -> Result<()> {
            let (at, n) = (first * (d / 32), rows * (d / 32));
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
            let s = crate::files::gguf::exl3_slice(host).context("EXL3 head descriptor")?;
            let part = 128 * 128;
            let q8 = gpu.alloc(part.min(head.rows) * (d / 32 * 34))?;
            for first in (0..head.rows).step_by(part) {
                let rows = part.min(head.rows - first);
                let bands = first / 128..(first + rows) / 128;
                let w = crate::quant::exl3::unpack_bands_to_q8_0(host, s.k2, d, head.rows, bands)?;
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
        let d = self.head.cols;
        ensure!(h.len() == d, "draft head input size");
        let be: &dyn Backend = gpu;
        be.put(h, &self.input, 0)?;
        gpu.quant_xq(self.input.addr(), d, d, 1, self.quant.addr())?;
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
            d,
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

/// The output layer of a model on one of its GPUs.
pub(crate) struct Head { card: usize, screen: Option<Screen> }

impl Head {
    fn new(gpu: &Gpu, head: &GpuTensor, host: &[u8]) -> Result<Screen> {
        let cc = gpu.ctx.compute_capability()?;
        ensure!(cc >= (6, 1), "it requires dp4a");
        let code = format!("#define GROUPS {}\n{}", head.cols / 32, include_str!("draft_head.cu"));
        let module = gpu.ctx.load_module(crate::backend::cuda::ptx(&code, &format!("sm_{}{}", cc.0, cc.1), cc)?)?;
        Screen::new(gpu, head, host, module.load_function("fit_head")?, module.load_function("screen_head")?)
    }

    /// None where `output` is not on a CUDA GPU in a format this takes: every row is then scored for each draft.
    pub(crate) fn load(output: &Mat) -> Option<Self> {
        let dev = mat::dev::get()?.lock().unwrap();
        let card = dev.resident_part(output)?;
        let head = Some(dev.tensor(output.gpu?)).filter(|w| matches!(w.ty, GgmlType::Q8_0 | GgmlType::EXL3))?;
        let screen = Self::new(dev.parts[card].be.cuda_gpu()?, head, output.data)
            .map_err(|e| crate::say!("drafts score the full output layer ({e:#})")).ok()?;
        crate::say!("drafts use a 2-bit output layer on GPU {card}, with 64 rows scored again in {}", output.ty.name());
        Some(Self { card, screen: Some(screen) })
    }

    /// The likeliest token after the hidden row `h`.
    pub(crate) fn pick(&mut self, h: &[f32]) -> Option<u32> {
        let dev = mat::dev::get()?.lock().unwrap();
        match self.screen.as_ref()?.pick(dev.parts[self.card].be.cuda_gpu()?, h) {
            Ok(id) => Some(id),
            Err(e) => {
                crate::say!("drafts score the full output layer from now on ({e:#})");
                self.screen = None;
                None
            }
        }
    }

    /// A row's own direction gives a nearest neighbour with a high margin.
    #[cfg(test)]
    pub(crate) fn check(&self, output: &Mat) -> Result<()> {
        let screen = self.screen.as_ref().context("missing screen")?;
        let dev = mat::dev::get().unwrap().lock().unwrap();
        let be = &*dev.parts[self.card].be;
        let gpu = be.cuda_gpu().unwrap();
        for id in [1234, output.rows - 100] {
            let mut h = vec![0.; output.cols];
            output.row_into(id, &mut h);
            let picked = screen.pick(gpu, &h)?;
            let logits = be.alloc(4 * output.rows)?;
            gpu.gemv(&screen.head, screen.input.addr(), logits.addr())?;
            assert_eq!(picked as usize, ops::argmax(&be.get::<f32>(&logits, 0, output.rows)?));
        }
        Ok(())
    }
}
