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

pub(super) struct Card {
    screen: Option<Screen>,
}

impl Card {
    fn new(gpu: &Gpu, head: Option<(&GpuTensor, &[u8])>) -> Result<Self> {
        let cc = gpu.ctx.compute_capability()?;
        ensure!(cc >= (6, 1), "MTP CUDA requires dp4a");
        let arch = format!("sm_{}{}", cc.0, cc.1);
        let module = gpu.ctx.load_module(crate::cuda::ptx(include_str!("../cuda/nemo_mtp.cu"), &arch, cc)?)?;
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
        Ok(Self { screen })
    }

    pub(super) fn load(output: &Mat) -> Vec<Option<Self>> {
        let Some(mtx) = mat::dev::get() else {
            return vec![];
        };
        let dev = mtx.lock().unwrap();
        dev.parts
            .iter()
            .enumerate()
            .map(|(i, part)| {
                let gpu = part.be.cuda_gpu()?;
                let head = dev
                    .resident_on(output, i)
                    .then(|| (dev.tensor(output.gpu.unwrap()), output.data))
                    .filter(|(w, _)| matches!(w.ty, GgmlType::Q8_0 | GgmlType::EXL3));
                if head.is_none() {
                    return None;
                }
                let card = Self::new(gpu, head)
                    .map_err(|e| {
                        crate::say!("NemoChonk: CUDA MTP acceleration unavailable ({e:#})")
                    })
                    .ok()?;
                if card.screen.is_some() {
                    crate::say!("NemoChonk: GPU {i} 2-bit draft head with 64-row {} rescore", output.ty.name());
                }
                Some(card)
            })
            .collect()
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
}

#[cfg(test)]
pub(super) fn check_checkpoint(model: &mut Model<'_>) -> Result<()> {
    let cards = &mut model.mtp.as_mut().unwrap().cards;
    let card = cards[0].as_mut().context("test needs CUDA on one GPU")?;
    let screen = card.screen.as_ref().context("missing Q8 screen")?;
    let dev = mat::dev::get().unwrap().lock().unwrap();
    let be = &*dev.parts[0].be;
    let gpu = be.cuda_gpu().unwrap();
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
    Ok(())
}
