//! Keep Nano's recurrent state on CUDA or Vulkan when every projection of the layer is resident.
//! Only the normalized input and projected output cross PCIe per layer.
use crate::cuda::exl3::experts;
use super::*;
use crate::experts::ahead::{self, Ahead, Shape};
use crate::{
    backend::{Backend, Buf},
    deepseek::mat::dev,
};

const STATE: usize = H * K * V;
const HISTORY: usize = 3 * C;
const CONV: usize = 4 * C;
const DT: usize = CONV;
const A: usize = DT + H;
const NORM: usize = A + H;

pub(super) struct Resident {
    part: usize,
    current: Buf,
    next: Buf,
    weights: Buf,
    /// The states after each token but the last of a short pass, to go back to when drafts are wrong, and how many tokens
    /// the pass had that left them.
    steps: Vec<Buf>,
    stepped: usize,
}

fn transpose(src: &[f32], dst: &mut [f32], to_gpu: bool) {
    for h in 0..H {
        for k in 0..K {
            for v in 0..V {
                let cpu = (h * K + k) * V + v;
                let gpu = (h * V + v) * K + k;
                if to_gpu {
                    dst[gpu] = src[cpu];
                } else {
                    dst[cpu] = src[gpu];
                }
            }
        }
    }
}

fn is_quant_gemv_ty(ty: crate::quant::GgmlType) -> bool {
    !ty.float_x() && !matches!(ty, crate::quant::GgmlType::F16 | crate::quant::GgmlType::EXL3)
}

/// VRAM on a Delta layer for each draft that is checked.
pub(super) const STEP_BYTES: usize = 4 * (STATE + HISTORY);

/// VRAM of one slot's `Resident` on a Delta layer.
pub(super) const SLOT_LAYER_BYTES: usize = 4 * (2 * (STATE + HISTORY) + NORM + H * V);

fn delta_scratch(n: usize) -> [usize; 6] {
    [C, C, H * V, H, 3 * H, H * V].map(|w| 4 * n * w)
}

impl Resident {
    // One projection window swaps these buffers exactly once, including
    // the convolution history.
    pub(super) fn undo_window(&mut self) {
        std::mem::swap(&mut self.current, &mut self.next);
        self.stepped = 0;
    }
    /// Room to go back into a pass of `n` tokens.
    pub(super) fn keep_steps(&mut self, dev: &dev::Dev, n: usize) -> Result<()> {
        while self.steps.len() + 1 < n { self.steps.push(dev.parts[self.part].be.alloc(STEP_BYTES)?); }
        Ok(())
    }
    /// Whether the last pass had `n` tokens and left the states between them.
    pub(super) fn stepped(&self, n: usize) -> bool { self.stepped == n }
    /// Go back to the state after the first `n` tokens of the last pass.
    pub(super) fn back_to(&mut self, dev: &dev::Dev, n: usize) -> Result<()> {
        self.stepped = 0;
        dev.parts[self.part].be.dtod(&self.steps[n - 1], 0, &self.current, 0, STEP_BYTES)
    }

    fn new(part: usize, be: &dyn Backend, d: &Delta) -> Result<Self> {
        let current = be.alloc(4 * (STATE + HISTORY))?;
        let next = be.alloc(current.len())?;
        let weights = be.alloc(4 * (NORM + H * V))?;
        let mut state = vec![0.; STATE];
        transpose(&d.state, &mut state, true);
        be.put(&state, &current, 0)?;
        be.put(&d.history, &current, STATE)?;
        for (offset, values) in [(0, &d.conv), (DT, &d.dt), (A, &d.a), (NORM, &d.norm)] {
            be.put(values, &weights, offset)?;
        }
        Ok(Self {
            part,
            current,
            next,
            weights,
            steps: vec![],
            stepped: 0,
        })
    }
    fn restore(&self, be: &dyn Backend, state: &mut [f32], history: &mut [f32]) -> Result<()> {
        let raw = be.get::<f32>(&self.current, 0, STATE + HISTORY)?;
        transpose(&raw[..STATE], state, false);
        history.copy_from_slice(&raw[STATE..]);
        Ok(())
    }
    fn forward(&mut self, dev: &dev::Dev, ms: [Mat; 7], x: &[f32]) -> Result<Vec<f32>> {
        let part = &dev.parts[self.part];
        let be = &*part.be;
        let n = x.len() / D;
        // The last projection runs after every input consumer. Reuse its
        // staging space, but keep the previous state until readback succeeds.
        let mut sizes = delta_scratch(n).to_vec();
        sizes.push(4 * n * D);
        let (b, o) = dev::sections(part, &sizes).context("Nano GPU scratch")?;
        let io = b.addr() + o[6] as u64;
        be.put(x, &b, o[6] / 4)?;
        self.project_chunk(dev, ms, io, io, n, &b, &o)?;
        let y = be.get(&b, o[6] / 4, n * D)?;
        self.turn(n);
        Ok(y)
    }

    fn forward_dev(
        &mut self,
        dev: &dev::Dev,
        ms: [Mat; 7],
        x_addr: u64,
        y_addr: u64,
        n: usize,
    ) -> Result<()> {
        let (b, o) = dev::sections(&dev.parts[self.part], &delta_scratch(n)).context("Nano GPU scratch")?;
        self.project_chunk(dev, ms, x_addr, y_addr, n, &b, &o)?;
        self.turn(n);
        Ok(())
    }
    /// What `next` was computed into is the state, after a pass of `n` tokens.
    fn turn(&mut self, n: usize) {
        std::mem::swap(&mut self.current, &mut self.next);
        self.stepped = if self.steps_through(n) { n } else { 0 };
    }
    fn steps_through(&self, n: usize) -> bool { n > 1 && n <= self.steps.len() + 1 }

    fn project_chunk(
        &self,
        dev: &dev::Dev,
        ms: [Mat; 7],
        x_addr: u64,
        y_addr: u64,
        n: usize,
        b: &Buf,
        o: &[usize],
    ) -> Result<()> {
        let be = &*dev.parts[self.part].be;
        let at = |i: usize| b.addr() + o[i] as u64;
        let weight = |i: usize| self.weights.addr() + 4 * i as u64;
        if n == 1 && be.name() == "cuda" && ms[..6].iter().all(|m| is_quant_gemv_ty(m.ty)) {
            // `at(1)` is unused until `nemo_conv_next`; reuse it for the shared quantized input `xq`.
            let xq = at(1);
            be.quant_xq(x_addr, D, D, 1, xq)?;
            be.gemvq2(
                dev.tensor(ms[1].gpu.unwrap()),
                dev.tensor(ms[2].gpu.unwrap()),
                x_addr,
                D,
                xq,
                at(0) + (4 * H * K) as u64,
                at(0) + (4 * 4 * H * K) as u64,
                1,
            )?;
            be.gemvq2(
                dev.tensor(ms[0].gpu.unwrap()),
                dev.tensor(ms[3].gpu.unwrap()),
                x_addr,
                D,
                xq,
                at(0),
                at(2),
                1,
            )?;
            be.gemvq2(
                dev.tensor(ms[5].gpu.unwrap()),
                dev.tensor(ms[4].gpu.unwrap()),
                x_addr,
                D,
                xq,
                at(4),
                at(3),
                1,
            )?;
        } else {
            for (i, &m) in ms[..6].iter().enumerate() {
                let (addr, stride) = match i {
                    0 => (at(0), C),
                    1 => (at(0) + (4 * H * K) as u64, C),
                    2 => (at(0) + (4 * 4 * H * K) as u64, C),
                    _ => (at(i - 1), m.rows),
                };
                dev::project(be, dev.tensor(m.gpu.unwrap()), n, x_addr, D, addr, stride)?;
            }
        }
        if self.steps_through(n) && matches!(be.name(), "cuda" | "hip" | "vulkan") {
            let mut from = &self.current;
            for t in 0..n {
                let to = self.steps.get(t).filter(|_| t + 1 < n).unwrap_or(&self.next);
                let row = |i: usize, w: usize| at(i) + (4 * t * w) as u64;
                be.nemo_conv_next(row(0, C), from.addr() + (4 * STATE) as u64, to.addr() + (4 * STATE) as u64, weight(0), row(1, C), 1)?;
                be.nemo_delta(row(1, C), from.addr(), to.addr(), row(3, H), row(4, 3 * H), weight(DT), weight(A), row(2, H * V), weight(NORM), row(5, H * V), 1)?;
                from = to;
            }
            return dev::project(be, dev.tensor(ms[6].gpu.unwrap()), n, at(5), H * V, y_addr, D);
        }
        let next_history = self.next.addr() + (4 * STATE) as u64;
        // The fused kernel maps tokens to grid.y (at most 65,535).
        if matches!(be.name(), "cuda" | "hip" | "vulkan") && n <= u16::MAX as usize {
            be.nemo_conv_next(
                at(0),
                self.current.addr() + (4 * STATE) as u64,
                next_history,
                weight(0),
                at(1),
                n,
            )?;
        } else {
            // The generic convolution shifts its history in place.
            be.dtod(&self.current, 4 * STATE, &self.next, 4 * STATE, 4 * HISTORY)?;
            be.conv_seq(at(0), next_history, weight(0), at(1), C, 4, n, 0, 0)?;
            be.l2_norm(at(1), K, 4 * H, C, n * 4 * H, 1e-6)?;
        }
        be.nemo_delta(
            at(1),
            self.current.addr(),
            self.next.addr(),
            at(3),
            at(4),
            weight(DT),
            weight(A),
            at(2),
            weight(NORM),
            at(5),
            n,
        )?;
        dev::project(
            be,
            dev.tensor(ms[6].gpu.unwrap()),
            n,
            at(5),
            H * V,
            y_addr,
            D,
        )?;
        Ok(())
    }
}

impl Delta<'_> {
    pub(super) fn gpu_dev(
        &mut self,
        dev: &dev::Dev,
        qkv: [Mat; 3],
        out: Mat,
        x_addr: u64,
        y_addr: u64,
        n: usize,
    ) -> Result<()> {
        anyhow::ensure!(!self.disabled, "GPU delta disabled");
        let ms = [
            qkv[0], qkv[1], qkv[2], self.gate, self.alpha, self.beta, out,
        ];
        let card = dev
            .resident_part(&ms[0])
            .context("delta weights not on GPU")?;
        anyhow::ensure!(
            ms.iter().all(|m| dev.resident_on(m, card)),
            "delta weights split across GPUs"
        );
        let be = &*dev.parts[card].be;
        if self.resident.as_ref().is_none_or(|r| r.part != card) {
            *self.resident = Some(Resident::new(card, be, self)?);
        }
        self.resident
            .as_mut()
            .unwrap()
            .forward_dev(dev, ms, x_addr, y_addr, n)
    }

    /// Batched decode across `deltas.len()` independent sequences: runs all 6 input projections
    /// and the output projection ONCE across all `B` tokens, and steps each sequence's independent
    /// GPU recurrent state asynchronously in between (zero extra weight reads).
    pub(super) fn gpu_dev_batch(
        deltas: &mut [&mut Delta<'_>],
        dev: &dev::Dev,
        qkv: [Mat; 3],
        out: Mat,
        x_addr: u64,
        y_addr: u64,
    ) -> Result<()> {
        let n = deltas.len();
        anyhow::ensure!(n > 0, "empty delta batch");
        anyhow::ensure!(deltas.iter().all(|d| !d.disabled), "GPU delta disabled");
        let ms = [
            qkv[0],
            qkv[1],
            qkv[2],
            deltas[0].gate,
            deltas[0].alpha,
            deltas[0].beta,
            out,
        ];
        let card = dev
            .resident_part(&ms[0])
            .context("delta weights not on GPU")?;
        anyhow::ensure!(
            ms.iter().all(|m| dev.resident_on(m, card)),
            "delta weights split across GPUs"
        );
        let part = &dev.parts[card];
        let be = &*part.be;
        let (b, o) = dev::sections(part, &delta_scratch(n)).context("Nano GPU batch scratch")?;
        let at = |i: usize| b.addr() + o[i] as u64;
        for (i, &m) in ms[..6].iter().enumerate() {
            let (addr, stride) = match i {
                0 => (at(0), C),
                1 => (at(0) + (4 * H * K) as u64, C),
                2 => (at(0) + (4 * 4 * H * K) as u64, C),
                _ => (at(i - 1), m.rows),
            };
            dev::project(be, dev.tensor(m.gpu.unwrap()), n, x_addr, D, addr, stride)?;
        }
        for (t, d) in deltas.iter_mut().enumerate() {
            if d.resident.as_ref().is_none_or(|r| r.part != card) {
                *d.resident = Some(Resident::new(card, be, d)?);
            }
            let r = d.resident.as_mut().unwrap();
            let weight = |i: usize| r.weights.addr() + 4 * i as u64;
            let qkv_t = at(0) + (4 * t * C) as u64;
            let conv_t = at(1) + (4 * t * C) as u64;
            let gate_t = at(2) + (4 * t * H * V) as u64;
            let alpha_t = at(3) + (4 * t * H) as u64;
            let beta_t = at(4) + (4 * t * 3 * H) as u64;
            let out_t = at(5) + (4 * t * H * V) as u64;
            let next_history = r.next.addr() + (4 * STATE) as u64;
            if matches!(be.name(), "cuda" | "hip" | "vulkan") {
                be.nemo_conv_next(
                    qkv_t,
                    r.current.addr() + (4 * STATE) as u64,
                    next_history,
                    weight(0),
                    conv_t,
                    1,
                )?;
            } else {
                be.dtod(&r.current, 4 * STATE, &r.next, 4 * STATE, 4 * HISTORY)?;
                be.conv_seq(qkv_t, next_history, weight(0), conv_t, C, 4, 1, 0, 0)?;
                be.l2_norm(conv_t, K, 4 * H, C, 4 * H, 1e-6)?;
            }
            be.nemo_delta(
                conv_t,
                r.current.addr(),
                r.next.addr(),
                alpha_t,
                beta_t,
                weight(DT),
                weight(A),
                gate_t,
                weight(NORM),
                out_t,
                1,
            )?;
            std::mem::swap(&mut r.current, &mut r.next);
        }
        dev::project(
            be,
            dev.tensor(ms[6].gpu.unwrap()),
            n,
            at(5),
            H * V,
            y_addr,
            D,
        )?;
        Ok(())
    }
    pub(super) fn gpu(&mut self, qkv: [Mat; 3], out: Mat, x: &[f32]) -> Option<Vec<f32>> {
        if self.disabled {
            return None;
        }
        let ms = [
            qkv[0], qkv[1], qkv[2], self.gate, self.alpha, self.beta, out,
        ];
        if ms.iter().any(|m| m.gpu.is_none()) {
            return None;
        }
        let dev = dev::get()?.lock().unwrap();
        let card = dev.resident_part(&ms[0])?;
        let be = &*dev.parts[card].be;
        if !matches!(be.name(), "cuda" | "hip" | "vulkan")
            || !ms.iter().all(|m| dev.resident_on(m, card))
        {
            return None;
        }
        if self.resident.as_ref().is_none_or(|r| r.part != card) {
            *self.resident = Resident::new(card, be, self).ok();
            if self.resident.is_none() {
                self.disabled = true;
                return None;
            }
        }
        match self.resident.as_mut()?.forward(&dev, ms, x) {
            Ok(y) => Some(y),
            Err(e) => {
                crate::say!("NemoChonk GPU recurrence failed ({e:#}), switching layer to CPU");
                self.resident
                    .take()?
                    .restore(be, &mut self.state, &mut self.history)
                    .expect("restore NemoChonk state");
                self.disabled = true;
                None
            }
        }
    }
}

// Compare the entire resident path, including strided Q/K/V projections, against
// the same GPU matrices with host recurrence, both across and within chunks.
#[test]
#[ignore = "run alone with CUDA, HIP or Vulkan"]
fn gpu_chain_matches_host_recurrence() -> Result<()> {
    use crate::quant::GgmlType;
    let dev = dev::get().context("GPU unavailable")?;
    let mut data = vec![0u8; GgmlType::Q8_0.row_bytes(D as u64) * 3 * H * K];
    let mut seed = 43u32;
    for b in data.chunks_exact_mut(34) {
        b[..2].copy_from_slice(&half::f16::from_f32(0.00015).to_le_bytes());
        for x in &mut b[2..] {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *x = (seed >> 24) as u8;
        }
    }
    let make = |cols: usize, rows: usize, offset: usize| -> Result<Mat<'_>> {
        let ty = GgmlType::Q8_0;
        let bytes = &data[offset..][..rows * ty.row_bytes(cols as u64)];
        let gpu = dev
            .lock()
            .unwrap()
            .upload(bytes, ty, rows, cols, 1.)
            .context("GPU upload")?;
        Ok(Mat {
            cols,
            rows,
            ty,
            data: bytes,
            cpu: false,
            scale: 1.,
            gpu: Some(gpu),
            expert_stride: 0,
            nvfp4_scale_off: None,
        })
    };
    let qkv = [
        make(D, H * K, 34)?,
        make(D, 3 * H * K, 0)?,
        make(D, 3 * H * V, 68)?,
    ];
    let output = make(H * V, D, 102)?;
    let aux = [make(D, H * V, 136)?, make(D, H, 170)?, make(D, 3 * H, 204)?];
    let new = || Delta {
        gate: aux[0],
        alpha: aux[1],
        beta: aux[2],
        a: vec![-0.3; H],
        dt: vec![-0.7; H],
        norm: vec![0.9; H * V],
        conv: [0.1, -0.2, 0.3, 1.].repeat(C),
        history: vec![0.; HISTORY],
        state: vec![0.; STATE],
        resident: OnCard::default(),
        disabled: false,
    };
    let (mut host, mut gpu) = (new(), new());
    for n in [8, 1, 3, 1] {
        let x: Vec<_> = (0..n * D).map(|i| (i as f32 * 0.1).sin()).collect();
        let parts = qkv.map(|m| rows(&m, &x));
        let mut z = Vec::new();
        for t in 0..n {
            for (m, p) in qkv.iter().zip(&parts) {
                z.extend_from_slice(&p[t * m.rows..][..m.rows]);
            }
        }
        let expected = rows(&output, &host.run(z, &x));
        let actual = gpu
            .gpu(qkv, output, &x)
            .context("GPU recurrence unavailable")?;
        let rel = expected
            .iter()
            .zip(&actual)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f32>()
            / dot(&expected, &expected);
        eprintln!("Nano GPU chain {n} tokens relative RMS {}", rel.sqrt());
        ensure!(rel.sqrt() < 0.015, "GPU recurrence mismatch");
    }
    gpu.resident.take().unwrap().restore(
        &*dev.lock().unwrap().parts[0].be,
        &mut gpu.state,
        &mut gpu.history,
    )?;
    for (a, b) in [(&gpu.state, &host.state), (&gpu.history, &host.history)] {
        let max = a
            .iter()
            .zip(b)
            .map(|(u, v)| (u - v).abs())
            .fold(0., f32::max);
        ensure!(max < 0.001, "GPU state mismatch {max}");
    }
    Ok(())
}

/// Exercise real Nano weights independently of the synthetic GPU test. The complete
/// path uses the output projection after the three updates and the recurrent gate.
#[test]
#[ignore = "set STRATA_NEMO_MODEL with CUDA or Vulkan"]
fn checkpoint_first_recurrent_layer() -> Result<()> {
    let path = std::env::var("STRATA_NEMO_MODEL")?;
    let g = Gguf::open(path.as_ref())?;
    let mut m = Model::new(&g)?;
    let l = &mut m.layers[0];
    let Mixer::Delta(d) = &mut l.mixer else {
        anyhow::bail!("expected initial recurrent layer")
    };
    let mut x = vec![0.; D];
    let mut streams = vec![];
    for id in [1, 3, 2000, 4, 3000, 4000, 5000, 6000] {
        m.emb.row_into(id, &mut x);
        streams.extend(x.iter().map(|&v| [v; 3]));
    }
    let input = l.res.read.apply(&streams);
    let gpu = d
        .gpu(l.qkv, l.output, &input)
        .context("first layer needs GPU residency")?;
    let pieces = l.qkv.map(|m| rows(&m, &input));
    let mut z = Vec::new();
    for t in 0..8 {
        for (m, p) in l.qkv.iter().zip(&pieces) {
            z.extend_from_slice(&p[t * m.rows..][..m.rows]);
        }
    }
    let expected = rows(&l.output, &d.run(z, &input));
    let rel = expected
        .iter()
        .zip(&gpu)
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f32>()
        / dot(&expected, &expected);
    eprintln!("first Nano layer relative RMS {}", rel.sqrt());
    ensure!(rel.sqrt() < 0.015, "GPU recurrence mismatch");
    Ok(())
}

/// Only the causal prefix is contiguous. Mirror its K/V and index rows on
/// the host for sparse selection and for continuing after a device fallback.
pub(super) struct Prefix {
    part: usize,
    k: Buf,
    v: Buf,
    len: usize,
    capacity: usize,
}

impl Delta<'_> {
    /// The state in VRAM, when that is the current one, to the host.
    pub(super) fn fetch(&mut self) -> Result<()> {
        let Some(r) = &*self.resident else { return Ok(()) };
        let dev = dev::get().context("no GPU")?.lock().unwrap();
        r.restore(&*dev.parts[r.part].be, &mut self.state, &mut self.history)
    }
}

/// Floats of a layer in `PipePart::norms`.
const NORMS: usize = 2 * D + 2 * K;

/// Queries, output, position and partial sums of `Attention::prefix_pass`.
fn prefix_scratch(n: usize) -> [usize; 4] {
    [n * 4096, n * 4096, 2, if n == 1 { 16 * crate::backend::ATT_SPLITS * 258 } else { 0 }].map(|v| v * 4)
}

/// `GpuPipe::attend_on`: new rows, normalized input, indexer queries and weights, norm weights, picks, counts, output,
/// parts, codes of both inputs.
fn sparse_scratch(n: usize, top: usize) -> [usize; 11] {
    let f = |v: usize| 4 * v;
    let parts = if n == 1 { f(16 * crate::backend::NEMO_ATTN_SPLITS * 258) } else { 0 };
    [f(n * (512 + K)), f(n * D), f(n * 4 * K), f(n * 4), f(2 * D), f(n * top), f(n), f(n * 4096), parts, D + D / 8, D + D / 8]
}

impl Attention<'_> {
    /// From the input `x` of `n` tokens: the queries `q`, the new K, V and raw index rows, and at 2 and 3 of
    /// `sparse_scratch` what picks the rows to attend to. `norm`: `qn`, then `qb`.
    #[allow(clippy::too_many_arguments)]
    fn sparse_inputs(&self, dev: &dev::Dev, be: &dyn Backend, [wq, wk, wv]: [Mat; 3], x: u64, q: u64, [k, v, ik]: [u64; 3], norm: u64, at: &dyn Fn(usize) -> u64, n: usize) -> Result<()> {
        let t = |m: Mat| dev.tensor(m.gpu.unwrap());
        be.vit_norm(x, at(1), norm, norm + 4 * D as u64, n, D, 1e-6)?;
        if n == 1 && [wq, wk, wv, self.ik, self.iq, self.proj].iter().all(|m| is_quant_gemv_ty(m.ty)) {
            be.quant_xq(x, D, D, 1, at(9))?;
            be.quant_xq(at(1), D, D, 1, at(10))?;
            be.gemvq2(t(wq), t(wk), x, D, at(9), q, k, 1)?;
            be.gemvq2(t(wv), t(self.ik), x, D, at(9), v, ik, 1)?;
            be.gemvq(t(self.proj), x, D, at(9), at(3), 4, 1)?;
            be.gemvq(t(self.iq), at(1), D, at(10), at(2), 4 * K, 1)?;
        } else {
            for (m, from, to) in [(wq, x, q), (wk, x, k), (wv, x, v), (self.ik, x, ik), (self.proj, x, at(3)), (self.iq, at(1), at(2))] {
                dev::project(be, t(m), n, from, D, to, m.rows)?;
            }
        }
        if self.keys.rows().1 == 1 { be.tq_wht_128(q, n * 32, false)?; }
        Ok(())
    }

    /// Where the index, K and V rows of a long text are in VRAM, when they are all there and `n` more have room.
    fn sparse_rows(&self, dev: &dev::Dev, card: usize, top: usize, n: usize) -> Option<[u64; 3]> {
        let base = self.index.len() / K;
        let mode = self.keys.rows().1;
        // The kernel that packs a row does f16 and q8.
        if base < top || mode == 1 || mode != self.values.rows().1 || ![self.iq, self.proj, self.ik].iter().all(|m| dev.resident_on(m, card)) { return None; }
        let row = self.keys.rows().0.len() / base;
        self.mirror.as_ref()?.room(dev, self as *const Self as usize, [4 * K, row, row], base, n)
    }

    /// `GpuPipe::attend_on` for a few tokens without the host, which gets the new rows from `rows` later. `norms`: `qn`,
    /// `qb`, `kn` and `kb`; `count`: the rows each token attends to, on the card.
    #[allow(clippy::too_many_arguments)]
    fn sparse_pass(&self, dev: &dev::Dev, card: usize, qkv: [Mat; 3], out: Mat, [x, y, q]: [u64; 3], rows: u64, norms: u64, count: u64, top: usize, n: usize) -> Result<()> {
        let [index, k, v] = self.sparse_rows(dev, card, top, n).context("the K/V rows are not in VRAM")?;
        let part = &dev.parts[card];
        let be = &*part.be;
        let (b, o) = dev::sections(part, &sparse_scratch(n, top)).context("sparse attention scratch")?;
        let at = |i: usize| b.addr() + o[i] as u64;
        let (base, (host, mode)) = (self.index.len() / K, self.keys.rows());
        let f = |v: usize| 4 * v as u64;
        let ik = rows + f(n * 512);
        self.sparse_inputs(dev, be, qkv, x, q, [rows, rows + f(n * 256), ik], norms, &at, n)?;
        be.kv_rows_pack(rows, k + host.len() as u64, v + host.len() as u64, n * 256, mode)?;
        be.vit_norm(ik, index + f(base * K), norms + f(2 * D), norms + f(2 * D + K), n, K, 1e-6)?;
        dev.idx_topk_dev(card, index, base + n, at(2), at(3), 4, K, base, n, top, at(5)).context("picking the rows to attend to")?;
        be.nemo_attn_sel(q, k, v, at(5), count, at(7), if n == 1 { at(8) } else { 0 }, n, top, mode)?;
        dev::project(be, dev.tensor(out.gpu.unwrap()), n, at(7), 4096, y, D)
    }

    pub(super) fn truncate(&mut self, tokens: usize) {
        self.index.truncate(tokens * K);
        self.keys.truncate(tokens);
        self.values.truncate(tokens);
        self.cut_prefix(tokens);
    }
    pub(super) fn holds(&mut self, p: &mut Parts) { p.grows(&mut self.index); self.keys.holds(p); self.values.holds(p); }
    /// The rows of the first `tokens` in VRAM are still right.
    pub(super) fn cut_prefix(&mut self, tokens: usize) {
        if tokens == 0 { (*self.prefix, *self.mirror) = (None, None); }
        if let Some(m) = &mut *self.mirror { m.cut(tokens); }
        if let Some(p) = &mut *self.prefix { p.len = p.len.min(tokens); }
    }

    pub(super) fn staged(&self, n: usize, top: usize) -> bool {
        self.index.len() / K + n > top
            || matches!(self.keys, kv::Cache::Turbo(_))
            || matches!(self.values, kv::Cache::Turbo(_))
    }

    /// The host cache stays packed. Rotate each query once before the CUDA
    /// gather and undo the value transform once after the weighted sum.
    pub(super) fn turbo_attention(
        &self,
        qkv: &[f32],
        base: usize,
        top: usize,
        selections: &[Vec<usize>],
    ) -> Option<Vec<f32>> {
        let (kv::Cache::Turbo(k), kv::Cache::Turbo(v)) = (&self.keys, &self.values) else {
            return None;
        };
        let nt = qkv.len() / 4608;
        if nt < 32 || !matches!(mat::dev_info(), Some(("cuda", ..))) {
            return None;
        }
        let ns = top.min(base + nt);
        let dense = top.saturating_sub(base).min(nt);
        let mut ids = vec![0u32; nt * ns];
        let counts: Vec<i32> = (0..nt).map(|t| (base + t + 1).min(ns) as i32).collect();
        ids.par_chunks_exact_mut(ns)
            .enumerate()
            .with_min_len(16)
            .for_each(|(t, row)| {
                let count = (base + t + 1).min(ns);
                if t < dense {
                    for (i, dst) in row[..count].iter_mut().enumerate() {
                        *dst = i as u32;
                    }
                } else {
                    for (dst, &id) in row.iter_mut().zip(&selections[t - dense]) {
                        *dst = id as u32;
                    }
                }
            });
        let mut q = vec![0f32; nt * 4096];
        q.par_chunks_exact_mut(4096)
            .zip(qkv.par_chunks_exact(4608))
            .with_min_len(8)
            .for_each(|(dst, z)| {
                dst.copy_from_slice(&z[..4096]);
                self.keys.rotate(dst, false);
            });
        let card = self.ik.gpu.map(dev::gpu_of).unwrap_or(0);
        let mut y = turbo_cuda_on(card, &q, k, v, &ids, &counts)?;
        y.par_chunks_exact_mut(4096)
            .with_min_len(8)
            .for_each(|x| self.values.rotate(x, true));
        Some(y)
    }

    pub(super) fn gpu(
        &mut self,
        qkv: [Mat; 3],
        out: Mat,
        x: &[f32],
        top: usize,
    ) -> Option<Vec<f32>> {
        let n = x.len() / D;
        let base = self.index.len() / K;
        if base + n > top
            || matches!(self.keys, kv::Cache::Turbo(_))
            || matches!(self.values, kv::Cache::Turbo(_))
        {
            *self.prefix = None;
            return None;
        }
        let ms = [qkv[0], qkv[1], qkv[2], self.ik, out];
        if ms.iter().any(|m| m.gpu.is_none()) || self.prefix.as_ref().map_or(0, |p| p.len) != base {
            return None;
        }
        let dev = dev::get()?.lock().unwrap();
        let card = dev.resident_part(&ms[0])?;
        let part = &dev.parts[card];
        let be = &*part.be;
        if !matches!(be.name(), "cuda" | "hip" | "vulkan")
            || !ms.iter().all(|m| dev.resident_on(m, card))
        {
            return None;
        }
        if self.prefix.as_ref().is_none_or(|p| p.part != card) {
            // The preview selects at most 2048 positions. Bound allocations even for a malformed header.
            let capacity = top.min(2048);
            *self.prefix = Some(Prefix {
                part: card,
                k: be.alloc(2 * be.kv_words(capacity * 256, 256)).ok()?,
                v: be.alloc(2 * be.kv_words_v(capacity * 256, 256)).ok()?,
                len: 0,
                capacity,
            });
        }
        let prefix = self.prefix.as_mut()?;
        if base + n > prefix.capacity {
            return None;
        }
        let partial = if n == 1 {
            16 * crate::backend::ATT_SPLITS * 258
        } else {
            0
        };
        // Read K, V, index and projected output in one transfer.
        let sizes = [
            n * D,
            n * 4096,
            n * 4096,
            2,
            partial,
            n * 256,
            n * 256,
            n * K,
            n * D,
        ]
        .map(|v| v * 4);
        let (b, o) = dev::sections(part, &sizes)?;
        let at = |i: usize| b.addr() + o[i] as u64;
        be.put(x, &b, 0).ok()?;
        be.put(&[base as i32, 0], &b, o[3] / 4).ok()?;
        for (m, j) in ms[..4].iter().zip([1, 5, 6, 7]) {
            dev::project(be, dev.tensor(m.gpu?), n, at(0), D, at(j), m.rows).ok()?;
        }
        let (k, v) = (prefix.k.addr(), prefix.v.addr());
        be.kv_store(at(5), at(6), k, v, 256, n, at(3), 256).ok()?;
        if n == 1 {
            be.attn_decode(at(1), k, v, 0, at(2), at(4), at(3), 16, 1, 256, 1. / 16., 1)
                .ok()?;
        } else {
            be.attn_prefill(at(1), k, v, 0, at(2), at(3), n, 16, 1, 256, 1. / 16.)
                .ok()?;
        }
        dev::project(be, dev.tensor(out.gpu?), n, at(2), 4096, at(8), D).ok()?;
        let mut data = be.get::<f32>(&b, o[5] / 4, n * (512 + K + D)).ok()?;
        for t in 0..n {
            self.keys.push(&data[t * 256..][..256]);
            self.values.push(&data[(n + t) * 256..][..256]);
        }
        let idx = &mut data[n * 512..][..n * K];
        for row in idx.chunks_exact_mut(K) {
            layer_norm(row, &self.kn, &self.kb);
        }
        self.index.extend_from_slice(idx);
        prefix.len += n;
        Some(data.split_off(n * (512 + K)))
    }

    /// Device-resident attention prefix pass: reads `x_addr`, writes `y_addr`, stages `[k|v|ik]` into `kvi_addr`
    /// without synchronizing so CPU experts can overlap before `finish_kvi` mirrors them on host.
    pub(super) fn gpu_dev(
        &mut self,
        dev: &dev::Dev,
        qkv: [Mat; 3],
        out: Mat,
        x_addr: u64,
        y_addr: u64,
        kvi_addr: u64,
        n: usize,
        top: usize,
    ) -> Result<()> {
        let base = self.index.len() / K;
        anyhow::ensure!(
            base + n <= top
                && !matches!(self.keys, kv::Cache::Turbo(_))
                && !matches!(self.values, kv::Cache::Turbo(_)),
            "attention prefix ineligible"
        );
        let ms = [qkv[0], qkv[1], qkv[2], self.ik, out];
        let card = dev
            .resident_part(&ms[0])
            .context("attention weights not on GPU")?;
        anyhow::ensure!(
            ms.iter().all(|m| dev.resident_on(m, card))
                && self.prefix.as_ref().map_or(0, |p| p.len) == base,
            "attention weights or prefix mismatch"
        );
        let part = &dev.parts[card];
        let be = &*part.be;
        if self.prefix.as_ref().is_none_or(|p| p.part != card) {
            let capacity = top.min(2048);
            *self.prefix = Some(Prefix {
                part: card,
                k: be.alloc(2 * be.kv_words(capacity * 256, 256))?,
                v: be.alloc(2 * be.kv_words_v(capacity * 256, 256))?,
                len: 0,
                capacity,
            });
        }
        let prefix = self.prefix.as_mut().unwrap();
        anyhow::ensure!(base + n <= prefix.capacity, "prefix capacity exceeded");
        let (b, o) = dev::sections(part, &prefix_scratch(n)).context("attn dev scratch")?;
        let at = |i: usize| b.addr() + o[i] as u64;
        be.put(&[base as i32, 0], &b, o[2] / 4)?;
        self.prefix_pass(dev, qkv, out, x_addr, y_addr, kvi_addr, at(2), n)
    }

    /// The launches of `gpu_dev`, whose first position is at `p0`.
    #[allow(clippy::too_many_arguments)]
    fn prefix_pass(&self, dev: &dev::Dev, qkv: [Mat; 3], out: Mat, x_addr: u64, y_addr: u64, kvi_addr: u64, p0: u64, n: usize) -> Result<()> {
        let prefix = self.prefix.as_ref().context("no attention prefix")?;
        let part = &dev.parts[prefix.part];
        let be = &*part.be;
        let (b, o) = dev::sections(part, &prefix_scratch(n)).context("attn dev scratch")?;
        let at = |i: usize| b.addr() + o[i] as u64;
        let k_addr = kvi_addr;
        let v_addr = kvi_addr + (4 * n * 256) as u64;
        let ik_addr = kvi_addr + (4 * n * 512) as u64;
        dev::project(
            be,
            dev.tensor(qkv[0].gpu.unwrap()),
            n,
            x_addr,
            D,
            at(0),
            4096,
        )?;
        dev::project(
            be,
            dev.tensor(qkv[1].gpu.unwrap()),
            n,
            x_addr,
            D,
            k_addr,
            256,
        )?;
        dev::project(
            be,
            dev.tensor(qkv[2].gpu.unwrap()),
            n,
            x_addr,
            D,
            v_addr,
            256,
        )?;
        dev::project(
            be,
            dev.tensor(self.ik.gpu.unwrap()),
            n,
            x_addr,
            D,
            ik_addr,
            K,
        )?;
        let (k, v) = (prefix.k.addr(), prefix.v.addr());
        be.kv_store(k_addr, v_addr, k, v, 256, n, p0, 256)?;
        if n == 1 {
            be.attn_decode(at(0), k, v, 0, at(1), at(3), p0, 16, 1, 256, 1. / 16., 1)?;
        } else {
            be.attn_prefill(at(0), k, v, 0, at(1), p0, n, 16, 1, 256, 1. / 16.)?;
        }
        dev::project(be, dev.tensor(out.gpu.unwrap()), n, at(1), 4096, y_addr, D)?;
        Ok(())
    }

    pub(super) fn finish_kvi(&mut self, be: &dyn Backend, kvi: &Buf, n: usize) -> Result<()> {
        self.keep_rows(be.get::<f32>(kvi, 0, n * (512 + K))?, n);
        Ok(())
    }
    /// The rows of `n` tokens that were queued ahead, to the host. The card has them already, in the prefix of a short text or
    /// the mirror of a long one.
    pub(super) fn keep_queued(&mut self, rows: &[f32], n: usize) {
        if self.prefix.is_none() && let Some(m) = self.mirror.as_mut() { m.wrote(n); }
        self.keep_rows(rows.to_vec(), n);
    }
    /// The new K, V and index rows of `n` tokens, which `prefix_pass` left in `kvi`, to the host.
    fn keep_rows(&mut self, mut data: Vec<f32>, n: usize) {
        for t in 0..n {
            self.keys.push(&data[t * 256..][..256]);
            self.values.push(&data[(n + t) * 256..][..256]);
        }
        let idx = &mut data[n * 512..][..n * K];
        for row in idx.chunks_exact_mut(K) {
            layer_norm(row, &self.kn, &self.kb);
        }
        self.index.extend_from_slice(idx);
        if let Some(p) = self.prefix.as_mut() {
            p.len += n;
        }
    }
}

#[test]
#[ignore = "set STRATA_NEMO_MODEL with CUDA or Vulkan"]
fn checkpoint_attention_prefix_matches_host() -> Result<()> {
    crate::engine::use_gpu();
    let path = std::env::var("STRATA_NEMO_MODEL")?;
    let g = Gguf::open(path.as_ref())?;
    let mut m = Model::new(&g)?;
    let l = m
        .layers
        .iter_mut()
        .find(|l| matches!(l.mixer, Mixer::Attention(_)))
        .context("no attention layer")?;
    let Mixer::Attention(a) = &mut l.mixer else {
        unreachable!()
    };
    let mut x = vec![0.; D];
    let mut streams = vec![];
    for id in [1, 3, 2000, 4, 3000, 4000, 5000, 6000, 42] {
        m.emb.row_into(id, &mut x);
        streams.extend(x.iter().map(|&v| [v; 3]));
    }
    let input = l.res.read.apply(&streams);
    let mut gpu = vec![];
    for chunk in input.chunks(8 * D) {
        gpu.push(
            a.gpu(l.qkv, l.output, chunk, 9)
                .context("first attention layer needs GPU residency")?,
        );
    }
    assert_eq!(a.index.len(), 9 * K);
    assert!(a.gpu(l.qkv, l.output, &input[..D], 9).is_none());
    assert!(a.prefix.is_none());
    let index = std::mem::take(&mut a.index);
    a.keys.truncate(0);
    a.values.truncate(0);
    for (chunk, got) in input.chunks(8 * D).zip(gpu) {
        let parts = l.qkv.map(|m| rows(&m, chunk));
        let mut z = Vec::new();
        for t in 0..chunk.len() / D {
            for (p, m) in parts.iter().zip(&l.qkv) {
                z.extend_from_slice(&p[t * m.rows..][..m.rows]);
            }
        }
        let y = rows(&l.output, &a.run(z, chunk, 9));
        let e = got
            .iter()
            .zip(&y)
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f32>();
        let r = (e / y.iter().map(|v| v * v).sum::<f32>()).sqrt();
        eprintln!("attention relative RMS {r}");
        assert!(r < 0.015);
    }
    assert_eq!(index, a.index);
    Ok(())
}

// Keep the wide intermediate on device for both dense and shared FFNs.
impl Ffn<'_> {
    pub(super) fn gpu(&self, x: &[f32]) -> Option<Vec<f32>> {
        let up = self.up.gpu?;
        let down = self.down.gpu?;
        let dev = dev::get()?.lock().unwrap();
        let card = dev.resident_part(&self.up)?;
        let part = &dev.parts[card];
        let be = &*part.be;
        if !matches!(be.name(), "cuda" | "hip" | "vulkan")
            || !dev.resident_on(&self.down, card)
        {
            return None;
        }
        let n = x.len() / D;
        let width = self.up.rows;
        let (b, o) = dev::sections(part, &[4 * n * D, 4 * n * width, 4 * n * D])?;
        let at = |i: usize| b.addr() + o[i] as u64;
        be.put(x, &b, 0).ok()?;
        dev::project(be, dev.tensor(up), n, at(0), D, at(1), width).ok()?;
        be.nemo_act(at(1), n * width).ok()?;
        dev::project(be, dev.tensor(down), n, at(1), width, at(2), D).ok()?;
        be.get::<f32>(&b, o[2] / 4, n * D).ok()
    }

    pub(super) fn gpu_dev(&self, dev: &dev::Dev, x_addr: u64, y_addr: u64, n: usize) -> Result<()> {
        let up = self.up.gpu.context("ffn up not on GPU")?;
        let down = self.down.gpu.context("ffn down not on GPU")?;
        let card = dev
            .resident_part(&self.up)
            .context("ffn up not resident on GPU")?;
        anyhow::ensure!(
            dev.resident_on(&self.down, card),
            "ffn up/down split across GPUs"
        );
        let part = &dev.parts[card];
        let be = &*part.be;
        let width = self.up.rows;
        let (b, o) = dev::sections(part, &[4 * n * width]).context("ffn dev scratch")?;
        let mid = b.addr() + o[0] as u64;
        dev::project(be, dev.tensor(up), n, x_addr, D, mid, width)?;
        be.nemo_act(mid, n * width)?;
        dev::project(be, dev.tensor(down), n, mid, width, y_addr, D)?;
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct HcReadOff {
    w: usize,
    norm: usize,
}
#[derive(Clone, Copy)]
struct HcResOff {
    read: HcReadOff,
    mix: usize,
    write: usize,
}
#[derive(Clone, Copy)]
struct LayerHc {
    attn: HcResOff,
    ffn: Option<HcResOff>,
    moe: Option<HcReadOff>,
    moe_norm: Option<usize>,
}

struct PipePart {
    hc: Buf,
    cap: usize,
    s: Buf,
    // Same stream, ordered lifetimes: (mixer input, router input) ->
    // (mixer input, mixer output) -> (FFN input, shared output) ->
    // (expanded routed output, shared output).
    x: Buf,
    y: Buf,
    io: Buf,
    kvi: Buf,
    /// By layer: the weights of the norms of a sparse attention layer.
    norms: Buf,
    attn_q: Buf,
    exp_stage: Buf,
    exp_work: Buf,
    exp_meta: Buf,
    /// The model has routed EXL3 experts and this GPU runs them.
    exl3: bool,
}

impl PipePart {
    /// Adds the mixer's output (`y`) to the streams, then runs the dense FFN on them, whose output is added too when
    /// `add_ffn` (it stays in `y` otherwise).
    fn add_mixer(&self, dev: &dev::Dev, be: &dyn crate::backend::Backend, hc: LayerHc, ffn: Option<&Ffn>, add_ffn: bool, n: usize) -> Result<()> {
        let (s, x, y, at) = (self.s.addr(), self.x.addr(), self.y.addr(), |o| self.hc_addr(o));
        let (Some(f), Some(fhc)) = (ffn, hc.ffn) else {
            return be.nemo_hc_add(s, y, 0, at(hc.attn.mix), at(hc.attn.write), n * D);
        };
        be.nemo_hc_add_read(s, y, at(hc.attn.mix), at(hc.attn.write), at(fhc.read.w), at(fhc.read.norm), x, n)?;
        f.gpu_dev(dev, x, y, n)?;
        if add_ffn { be.nemo_hc_add(s, y, 0, at(fhc.mix), at(fhc.write), n * D)?; }
        Ok(())
    }

    /// The staging buffer of experts that are not in VRAM.
    fn stage(&mut self, be: &dyn crate::backend::Backend) -> Result<()> {
        if self.exp_stage.len() < 3 * STAGE_SLOT { self.exp_stage = be.alloc(3 * STAGE_SLOT)?; }
        Ok(())
    }
}

impl PipePart {
    fn hc_addr(&self, off: usize) -> u64 {
        self.hc.addr() + (4 * off) as u64
    }
}

/// Keeps the 3-stream hyper-connection state `s` and working activations resident on CUDA across
/// all 40 layers (on one GPU or split across multiple GPUs by `layer_card`), eliminating
/// intermediate PCIe transfers within each GPU and allowing async GPU `main_branch` execution
/// while all CPU cores run routed experts.
pub(super) struct GpuPipe {
    layer_card: Vec<usize>,
    layers: Vec<LayerHc>,
    head: HcReadOff,
    parts: Vec<Option<PipePart>>,
    /// None before the first token; then the queue-ahead state, if the model and the GPU take it.
    ahead: Option<Option<Ahead>>,
}

/// Hidden rows of GPU experts computed at once in a prompt chunk (64 MiB).
const ACT_ROWS: usize = 4096;

fn exl3_job(dev: &dev::Dev, (up, down): (u32, u32), pairs: Vec<(usize, f32)>) -> experts::Job {
    let t = dev.tensor(up);
    experts::Job { at: t.ptr, k2: [t, dev.tensor(down)].map(|t| t.exl3.map_or(0, |e| e.k2)), pairs }
}

/// Experts missing from VRAM are copied into three slots of this size, one filling while another one runs. Each holds 4
/// MXFP4 or 6 to 10 smaller experts.
const STAGE_SLOT: usize = 16 << 20;

/// An expert of a decoded token on the GPU: its weights in VRAM, or in RAM to be copied first.
pub(super) enum DecodeExpert<'a> { Slot(u32, u32), Copy(super::Mat<'a>, super::Mat<'a>) }

/// Bytes an EXL3 expert takes in the staging buffer.
fn exl3_bytes(up: &[u8], down: &[u8]) -> usize {
    crate::gguf::exl3_slice(down).map_or(usize::MAX / 2, |d| up.len() + down.len() - d.suh_off).next_multiple_of(256)
}

/// Copy an EXL3 expert to byte `at` of `stage`, beside the kernels or in order with them.
fn copy_exl3(be: &dyn crate::backend::Backend, stage: &Buf, at: usize, up: &[u8], down: &[u8], pairs: Vec<(usize, f32)>, beside: bool) -> Result<experts::Job> {
    let [a, b] = experts::layout(up, down).context("EXL3 expert layout")?;
    for (part, off) in [(up, at), (&down[b.suh_off..], at + up.len())] {
        if beside { be.htod_side(part, stage, off)? } else { be.htod(part, stage, off)? }
    }
    Ok(experts::Job { at: stage.addr() + at as u64, k2: [a.k2, b.k2], pairs })
}

/// One expert assigned to the GPU for a prompt chunk.
pub(super) struct GpuExpertJob<'a> {
    pub(super) pairs: Vec<(usize, usize, f32)>,
    pub(super) resident: Option<(u32, u32)>,
    pub(super) up_data: &'a [u8],
    pub(super) down_data: &'a [u8],
}

impl GpuPipe {
    pub(super) fn try_new(layers: &[Layer], head: &Read, layer_card: &[usize]) -> Option<Self> {
        if layer_card.len() != layers.len() || layers.is_empty() {
            return None;
        }
        let dev = dev::get()?.lock().unwrap();
        let n_parts = dev.parts.len();
        if n_parts == 0 || layer_card.iter().any(|&c| c >= n_parts) {
            return None;
        }
        let mut active = vec![false; n_parts];
        for &c in layer_card {
            if dev.parts[c].be.name() != "cuda" {
                return None;
            }
            active[c] = true;
        }
        let mut flat = Vec::new();
        fn push(flat: &mut Vec<f32>, v: &[f32]) -> usize {
            let off = flat.len();
            flat.extend_from_slice(v);
            off
        }
        fn push_read(flat: &mut Vec<f32>, r: &Read) -> HcReadOff {
            HcReadOff {
                w: push(flat, &r.w),
                norm: push(flat, &r.norm),
            }
        }
        fn push_res(flat: &mut Vec<f32>, r: &Residual) -> HcResOff {
            HcResOff {
                read: push_read(flat, &r.read),
                mix: push(flat, &r.mix),
                write: push(flat, &r.write),
            }
        }
        let mut lhc = Vec::with_capacity(layers.len());
        for l in layers {
            let attn = push_res(&mut flat, &l.res);
            let ffn = l.ffn.as_ref().map(|f| push_res(&mut flat, &f.res));
            let moe = l
                .ffn
                .as_ref()
                .and_then(|f| f.moe.as_ref())
                .map(|m| push_read(&mut flat, &m.read));
            let moe_norm = l
                .ffn
                .as_ref()
                .and_then(|f| f.moe.as_ref())
                .map(|m| push(&mut flat, &m.norm));
            lhc.push(LayerHc {
                attn,
                ffn,
                moe,
                moe_norm,
            });
        }
        let head_off = push_read(&mut flat, head);
        let has_exl3 = layers.iter().filter_map(|l| l.ffn.as_ref()?.moe.as_ref())
            .any(|m| m.up.ty == crate::quant::GgmlType::EXL3);
        let empty = Buf::new(0, 0, ());
        let mut parts = Vec::with_capacity(n_parts);
        for (card, &used) in active.iter().enumerate() {
            if !used {
                parts.push(None);
                continue;
            }
            let be = &*dev.parts[card].be;
            let hc = be.alloc(4 * flat.len()).ok()?;
            be.put(&flat, &hc, 0).ok()?;
            let exl3 = has_exl3 && be.cuda_gpu().is_some_and(|gpu| {
                experts::prepare(gpu).map_err(|e| crate::say!("NemoChonk: EXL3 experts stay on the CPU ({e:#})")).is_ok()
            });
            parts.push(Some(PipePart {
                hc,
                cap: 0,
                s: empty.clone(),
                x: empty.clone(),
                y: empty.clone(),
                io: empty.clone(),
                kvi: empty.clone(),
                norms: empty.clone(),
                attn_q: empty.clone(),
                exp_stage: empty.clone(),
                exp_work: empty.clone(),
                exp_meta: empty.clone(),
                exl3,
            }));
        }
        Some(Self {
            layer_card: layer_card.to_vec(),
            layers: lhc,
            head: head_off,
            parts,
            ahead: None,
        })
    }


    pub(super) fn card_of(&self, il: usize) -> usize {
        self.layer_card[il]
    }

    pub(super) fn first_card(&self) -> usize {
        self.layer_card.first().copied().unwrap_or(0)
    }

    pub(super) fn last_card(&self) -> usize {
        self.layer_card.last().copied().unwrap_or(0)
    }

    pub(super) fn kvi_buf(&self, il: usize) -> &Buf {
        &self.parts[self.layer_card[il]].as_ref().unwrap().kvi
    }

    pub(super) fn layer_eligible(
        &self,
        dev: &dev::Dev,
        il: usize,
        l: &Layer,
        n: usize,
        top: usize,
    ) -> bool {
        let card = self.layer_card[il];
        let on_card = |m: &Mat| dev.resident_on(m, card);
        if !l.qkv.iter().all(on_card) || !on_card(&l.output) {
            return false;
        }
        match &l.mixer {
            Mixer::Delta(d) => {
                if d.disabled || !on_card(&d.gate) || !on_card(&d.alpha) || !on_card(&d.beta) {
                    return false;
                }
            }
            Mixer::Attention(a) => {
                let base = a.index.len() / K;
                if (!a.staged(n, top) && a.prefix.as_ref().map_or(0, |p| p.len) != base)
                    || !on_card(&a.ik)
                {
                    return false;
                }
            }
        }
        if let Some(f) = &l.ffn {
            if !on_card(&f.up) || !on_card(&f.down) {
                return false;
            }
            if let Some(m) = &f.moe
                && (!on_card(&m.router) || !on_card(&m.compress) || !on_card(&m.expand))
            {
                return false;
            }
        }
        true
    }

    pub(super) fn ensure(&mut self, dev: &dev::Dev, n: usize, n_expert: usize) -> Result<()> {
        let max_scr = delta_scratch(n);
        for (card, slot) in self.parts.iter_mut().enumerate() {
            let Some(pp) = slot.as_mut() else { continue };
            let part = &dev.parts[card];
            let be = &*part.be;
            // Pre-size part.scr to the largest per-layer temporary (Delta) so async launches never reallocate it.
            dev::sections(part, &max_scr).context("pre-size GPU scratch")?;
            if n <= pp.cap {
                continue;
            }
            pp.s = be.alloc(4 * n * D * 3)?;
            pp.x = be.alloc(4 * n * D)?;
            pp.y = be.alloc(4 * n * D)?;
            pp.io = be.alloc(4 * n * (n_expert + LAT))?;
            pp.kvi = be.alloc(4 * n * (512 + K))?;
            if n >= 32 {
                pp.attn_q = be.alloc(4 * n * 4096)?;
            }
            pp.cap = n;
        }
        Ok(())
    }

    /// Allocate the expert scratch of a prompt chunk of `n` tokens with `k` experts each.
    pub(super) fn reserve_experts(&mut self, dev: &dev::Dev, n: usize, k: usize) -> Result<()> {
        for (card, slot) in self.parts.iter_mut().enumerate() {
            let Some(pp) = slot.as_mut() else { continue };
            let rows = ACT_ROWS.min(n * k);
            let work = if pp.exl3 { rows * experts::SCRATCH } else { rows * FF + n * k * LAT };
            let need = 4 * (n * LAT + work).next_multiple_of(1024);
            if pp.exp_work.len() < need {
                pp.exp_work = Buf::new(0, 0, ());
                pp.exp_work = dev.parts[card].be.alloc(need)?;
            }
            pp.stage(&*dev.parts[card].be)?;
        }
        Ok(())
    }

    pub(super) fn init_streams(&self, dev: &dev::Dev, emb_flat: &[f32], n: usize) -> Result<()> {
        let card = self.first_card();
        let pp = self.parts[card].as_ref().unwrap();
        let be = &*dev.parts[card].be;
        be.put(emb_flat, &pp.x, 0)?;
        be.nemo_hc_init(pp.x.addr(), pp.s.addr(), n * D)
    }

    /// Copy the 3-stream hyper-connection state `s` across GPUs when consecutive layers live on different cards.
    pub(super) fn transfer_streams(
        &self,
        dev: &dev::Dev,
        from: usize,
        to: usize,
        n: usize,
    ) -> Result<()> {
        if from == to {
            return Ok(());
        }
        let src = self.parts[from].as_ref().unwrap();
        let dst = self.parts[to].as_ref().unwrap();
        let host = dev.parts[from].be.get::<f32>(&src.s, 0, n * D * 3)?;
        dev.parts[to].be.put(&host, &dst.s, 0)
    }

    /// The state for `queue_layer`, ready for `n` tokens.
    pub(super) fn ahead(&mut self, dev: &dev::Dev, layers: &[Layer], cfg: &Config, n: usize) -> Result<Option<Ahead>> {
        let ahead = match self.ahead.take() {
            Some(a) => a,
            None => self.new_ahead(dev, layers, cfg).unwrap_or_else(|e| {
                crate::detail!("NemoChonk: the CPU picks the experts ({e:#})");
                None
            }),
        };
        let Some(mut a) = ahead else { self.ahead = Some(None); return Ok(None) };
        // Growing the scratch waits for the GPU, so that has to happen before anything is queued.
        for part in &dev.parts { for s in [&prefix_scratch(n)[..], &sparse_scratch(n, cfg.top), &delta_scratch(n)] { dev::sections(part, s).context("scratch of the queued layers")?; } }
        let base = layers.iter().find_map(|l| match &l.mixer { Mixer::Attention(a) => Some(a.index.len() / K), _ => None }).unwrap_or(0);
        // The first position, 0, and how many rows each token of a long text attends to.
        let mut words = [0; ahead::WORDS];
        words[0] = base as i32;
        for (t, w) in words[2..].iter_mut().enumerate() { *w = (base + t + 1).min(cfg.top) as i32; }
        a.begin(dev, n, words)?;
        Ok(Some(a))
    }
    fn new_ahead(&mut self, dev: &dev::Dev, layers: &[Layer], cfg: &Config) -> Result<Option<Ahead>> {
        if cfg.logit_bias { return Ok(None); }
        for (c, p) in self.parts.iter_mut().enumerate() {
            let Some(p) = p else { continue };
            let be = &dev.parts[c].be;
            p.norms = be.alloc(4 * layers.len() * NORMS)?;
            for (il, l) in layers.iter().enumerate() {
                if let Mixer::Attention(a) = &l.mixer { be.put(&[&a.qn[..], &a.qb, &a.kn, &a.kb].concat(), &p.norms, il * NORMS)?; }
            }
        }
        let fits = |m: &Mat| gpu_expert_ty(m.ty) && m.ty != crate::quant::GgmlType::EXL3 && m.scale == 1.0;
        let shape = Shape { input: LAT, hidden: FF, output: LAT, n_expert: cfg.n_expert, n_used: cfg.n_used, scale: cfg.scale };
        Ahead::new(dev, shape, 512 + K, layers.iter().zip(&self.layer_card).map(|(l, &card)| {
            let m = l.ffn.as_ref()?.moe.as_ref().filter(|m| fits(&m.up) && fits(&m.down))?;
            Some(crate::experts::ahead::Layer { card, bias: &m.bias, table: m.gpu_exps.clone() })
        }).collect())
    }
    /// Whether all of layer `il` can be queued: its state is on the card already.
    pub(super) fn queues(&self, dev: &dev::Dev, a: &Ahead, il: usize, l: &Layer, top: usize, n: usize) -> bool {
        let card = self.layer_card[il];
        a.takes(il) && match &l.mixer {
            Mixer::Delta(_) => self.flows(il, l),
            Mixer::Attention(at) => {
                let base = at.index.len() / K;
                if at.staged(n, top) { return at.prefix.is_none() && self.parts[card].as_ref().unwrap().attn_q.len() >= 4 * n * 4096 && at.sparse_rows(dev, card, top, n).is_some(); }
                at.prefix.as_ref().is_some_and(|p| p.part == card && p.len == base && base + n <= p.capacity)
            }
        }
    }
    /// Whether the mixer of layer `il` runs without a word from the CPU.
    pub(super) fn flows(&self, il: usize, l: &Layer) -> bool {
        matches!(&l.mixer, Mixer::Delta(d) if !d.disabled && d.resident.as_ref().is_some_and(|r| r.part == self.layer_card[il]))
    }
    /// Hits and misses of the last token that was queued ahead.
    #[cfg(test)]
    pub(super) fn queued(&self) -> Option<(usize, usize)> { self.ahead.as_ref()?.as_ref().map(|a| (a.hits, a.misses)) }
    pub(super) fn keep_ahead(&mut self, a: Ahead) { self.ahead = Some(Some(a)); }

    /// Queue all of a layer with experts for `n` tokens, without waiting for anything. False when all queued ones have to
    /// be served first (see `Ahead::queue`).
    pub(super) fn queue_layer(&self, dev: &dev::Dev, a: &mut Ahead, il: usize, l: &mut Layer, cfg: &Config, n: usize) -> Result<bool> {
        let card = self.layer_card[il];
        let (pp, be, hc) = (self.parts[card].as_ref().unwrap(), &*dev.parts[card].be, self.layers[il]);
        let ffn = l.ffn.as_ref();
        let m = ffn.unwrap().moe.as_ref().unwrap();
        let (logits, latent) = (pp.io.addr(), pp.io.addr() + (4 * n * cfg.n_expert) as u64);
        let mut at: Vec<u64> = [&pp.hc, &pp.s, &pp.x, &pp.y, &pp.io].map(|b| b.addr()).to_vec();
        let layer = |a: &Ahead, mix: &dyn Fn() -> Result<()>| -> Result<()> {
            self.router_input(dev, il, m, n, cfg.n_expert)?;
            a.route(be, il, logits, latent)?;
            mix()?;
            pp.add_mixer(dev, be, hc, ffn, false, n)?;
            let sum = a.experts(be, il, latent, |h, len| be.nemo_act(h, len))?;
            be.rms_norm_q(sum, LAT, pp.hc_addr(hc.moe_norm.unwrap()), pp.io.addr(), LAT, LAT, n, EPS, 0, 0)?;
            self.add_moe(dev, il, m, n)
        };
        let (x, y) = (pp.x.addr(), pp.y.addr());
        let d = match &mut l.mixer {
            Mixer::Delta(d) => d,
            Mixer::Attention(t) if t.staged(n, cfg.top) => {
                // The kernels take the number of rows as an argument, so there is nothing to record.
                let (rows, norms) = (a.row(il), pp.norms.addr() + (4 * il * NORMS) as u64);
                let io = [x, y, pp.attn_q.addr()];
                let queued = a.launch(il, |a| layer(a, &|| t.sparse_pass(dev, card, l.qkv, l.output, io, rows, norms, a.word(il, 2), cfg.top, n)))?;
                if queued { a.leaves_row(il); }
                return Ok(queued);
            }
            Mixer::Attention(t) => {
                let p = t.prefix.as_ref().context("no attention prefix")?;
                let scratch = dev::sections(&dev.parts[card], &prefix_scratch(n)).context("attn dev scratch")?.0;
                at.extend([p.k.addr(), p.v.addr(), scratch.addr()]);
                let rows = a.row(il);
                let queued = a.queue(be, il, &at, |a| layer(a, &|| t.prefix_pass(dev, l.qkv, l.output, x, y, rows, a.word(il, 0), n)))?;
                if queued { a.leaves_row(il); }
                return Ok(queued);
            }
        };
        let ms = [l.qkv[0], l.qkv[1], l.qkv[2], d.gate, d.alpha, d.beta, l.output];
        ensure!(ms.iter().all(|m| dev.resident_on(m, card)), "delta weights split across GPUs");
        let r = d.resident.as_mut().context("no recurrent state on the GPU")?;
        let (scratch, o) = dev::sections(&dev.parts[card], &delta_scratch(n)).context("Nano GPU scratch")?;
        at.extend([&r.weights, &r.current, &r.next, &scratch].map(|b| b.addr()));
        at.extend(r.steps.iter().take(n - 1).map(|b| b.addr()));
        let queued = a.queue(be, il, &at, |a| layer(a, &|| r.project_chunk(dev, ms, x, y, n, &scratch, &o)))?;
        if queued { r.turn(n); }
        Ok(queued)
    }

    /// The router's logits and the experts' input of layer `il`, into `io`; the mixer's input into `x`.
    fn router_input(&self, dev: &dev::Dev, il: usize, m: &Moe, n: usize, n_expert: usize) -> Result<()> {
        let card = self.layer_card[il];
        let pp = self.parts[card].as_ref().unwrap();
        let be = &*dev.parts[card].be;
        let hc = self.layers[il];
        let moe_r = hc.moe.unwrap();
        be.nemo_hc_pair(
            pp.s.addr(),
            pp.hc_addr(hc.attn.read.w),
            pp.hc_addr(hc.attn.read.norm),
            pp.x.addr(),
            pp.hc_addr(moe_r.w),
            pp.hc_addr(moe_r.norm),
            pp.y.addr(),
            n,
        )?;
        let logits_addr = pp.io.addr();
        let latent_addr = pp.io.addr() + (4 * n * n_expert) as u64;
        dev::project(
            be,
            dev.tensor(m.router.gpu.unwrap()),
            n,
            pp.y.addr(),
            D,
            logits_addr,
            n_expert,
        )?;
        dev::project(
            be,
            dev.tensor(m.compress.gpu.unwrap()),
            n,
            pp.y.addr(),
            D,
            latent_addr,
            LAT,
        )
    }

    pub(super) fn prep_moe_into(
        &self,
        dev: &dev::Dev,
        il: usize,
        m: &Moe,
        n: usize,
        n_expert: usize,
        overlap_delta: Option<(&mut Delta, [Mat; 3], Mat, Option<&Ffn>)>,
        logits_out: &mut Vec<f32>,
        latent_out: &mut Vec<f32>,
    ) -> Result<bool> {
        let card = self.layer_card[il];
        let pp = self.parts[card].as_ref().unwrap();
        let be = &*dev.parts[card].be;
        let hc = self.layers[il];
        self.router_input(dev, il, m, n, n_expert)?;
        let total = n * (n_expert + LAT);
        let n_log = n * n_expert;
        let n_lat = n * LAT;
        if (n >= 32 || n == 1 && overlap_delta.is_some())
            && let Some(read) = be.begin_prefill_read(&pp.io, 0, total)?
        {
            // Pinned D2H of `pp.io` is now queued on a forked stream right after `compress`.
            // Immediately queue Delta + shared FFN on the main stream so GPU never drains while
            // `pp.io` transfers to host!
            let ran_main = if let Some((d, qkv_weights, output, ffn)) = overlap_delta {
                d.gpu_dev(dev, qkv_weights, output, pp.x.addr(), pp.y.addr(), n)?;
                pp.add_mixer(dev, be, hc, ffn, false, n)?;
                true
            } else {
                false
            };
            let rows = read.rows()?;
            logits_out.resize(n_log, 0.0);
            latent_out.resize(n_lat, 0.0);
            logits_out.copy_from_slice(&rows[..n_log]);
            latent_out.copy_from_slice(&rows[n_log..total]);
            return Ok(ran_main);
        }
        let both = be.get::<f32>(&pp.io, 0, total)?;
        logits_out.resize(n_log, 0.0);
        latent_out.resize(n_lat, 0.0);
        logits_out.copy_from_slice(&both[..n_log]);
        latent_out.copy_from_slice(&both[n_log..total]);
        Ok(false)
    }

    /// Enqueue mixer + residual + FFN on GPU on the dense path, staging sparse queries on host.
    /// Returns true if an Attention layer wrote `kvi` and needs `finish_kvi` readback.
    pub(super) fn enqueue_main(
        &self,
        dev_mtx: &std::sync::Mutex<dev::Dev>,
        il: usize,
        mixer: &mut Mixer,
        qkv_weights: [Mat; 3],
        output: Mat,
        ffn: Option<&Ffn>,
        n: usize,
        top: usize,
        apply_ffn_res: bool,
    ) -> Result<bool> {
        let card = self.layer_card[il];
        let pp = self.parts[card].as_ref().unwrap();
        let guard = dev_mtx.lock().unwrap();
        let be = &*guard.parts[card].be;
        let hc = self.layers[il];
        // prep_moe already produced the mixer input for routed layers.
        if hc.moe.is_none() {
            be.nemo_hc_read(
                pp.s.addr(),
                pp.hc_addr(hc.attn.read.w),
                pp.hc_addr(hc.attn.read.norm),
                pp.x.addr(),
                n,
                D,
            )?;
        }
        // Sparse attention calls matrix helpers that take the device lock themselves.
        // Leave the residual streams on device across the sparse layer.
        let staged = matches!(&*mixer, Mixer::Attention(a) if a.staged(n, top));
        let guard = if staged {
            let Mixer::Attention(a) = mixer else {
                unreachable!()
            };
            *a.prefix = None;
            let need_sparse = a.index.len() / K + n > top;
            let fuse_proj = need_sparse && guard.resident_on(&a.proj, card);
            if be.name() == "cuda"
                && pp.attn_q.len() >= 4 * n * 4096
                && a.keys.rows().1 == a.values.rows().1
                && !a.mirror.as_ref().is_some_and(|m| m.full())
                && [a.iq, a.proj].iter().all(|m| guard.resident_on(m, card))
            {
                self.attend_on(dev_mtx, guard, card, a, qkv_weights, output, n, top)?
            } else {
            // Keep the mixer input on device for all projections (including indexer.proj when sparse).
            // Read the concatenated result once, before releasing the shared scratch.
            let words = n * (4608 + K + if fuse_proj { 4 } else { 0 });
            let xq_bytes = if n == 1 && be.name() == "cuda" {
                D + (D / 32) * 4
            } else {
                0
            };
            let (scratch, so) = dev::sections(&guard.parts[card], &[4 * words, xq_bytes])
                .context("staged QKV")?;
            if n == 1
                && be.name() == "cuda"
                && qkv_weights.iter().all(|m| is_quant_gemv_ty(m.ty))
                && is_quant_gemv_ty(a.ik.ty)
            {
                let xq = scratch.addr() + so[1] as u64;
                be.quant_xq(pp.x.addr(), D, D, 1, xq)?;
                be.gemvq2(
                    guard.tensor(qkv_weights[0].gpu.unwrap()),
                    guard.tensor(qkv_weights[1].gpu.unwrap()),
                    pp.x.addr(),
                    D,
                    xq,
                    scratch.addr(),
                    scratch.addr() + (4 * 4096) as u64,
                    1,
                )?;
                be.gemvq2(
                    guard.tensor(qkv_weights[2].gpu.unwrap()),
                    guard.tensor(a.ik.gpu.unwrap()),
                    pp.x.addr(),
                    D,
                    xq,
                    scratch.addr() + (4 * 4352) as u64,
                    scratch.addr() + (4 * 4608) as u64,
                    1,
                )?;
                if fuse_proj {
                    let pt = guard.tensor(a.proj.gpu.unwrap());
                    let pdst = scratch.addr() + (4 * (4608 + K)) as u64;
                    if is_quant_gemv_ty(a.proj.ty) {
                        be.gemvq(pt, pp.x.addr(), D, xq, pdst, 4, 1)?;
                    } else {
                        be.gemv(pt, pp.x.addr(), pdst)?;
                    }
                }
            } else {
                let mut off = 0;
                for m in qkv_weights.into_iter().chain([a.ik]) {
                    dev::project(
                        be,
                        guard.tensor(m.gpu.unwrap()),
                        n,
                        pp.x.addr(),
                        D,
                        scratch.addr() + (4 * off) as u64,
                        m.rows,
                    )?;
                    off += n * m.rows;
                }
                if fuse_proj {
                    dev::project(
                        be,
                        guard.tensor(a.proj.gpu.unwrap()),
                        n,
                        pp.x.addr(),
                        D,
                        scratch.addr() + (4 * off) as u64,
                        a.proj.rows,
                    )?;
                    off += n * a.proj.rows;
                }
                debug_assert_eq!(off, words);
            }
            let mut parts = be.get::<f32>(&scratch, 0, words)?;
            let proj_w = if fuse_proj {
                Some(parts.split_off(n * (4608 + K)))
            } else {
                None
            };
            let idx = parts.split_off(n * 4608);
            // Only sparse rows consume the original input for query normalization.
            let x = if need_sparse {
                be.get::<f32>(&pp.x, 0, n * D)?
            } else {
                Vec::new()
            };
            drop(scratch);
            drop(guard);
            let qkv = if n == 1 {
                parts
            } else {
                let mut qkv = vec![0.; n * 4608];
                qkv.par_chunks_exact_mut(4608)
                    .enumerate()
                    .for_each(|(t, row)| {
                        let mut offset = 0;
                        for m in qkv_weights {
                            let start = n * offset + t * m.rows;
                            row[offset..offset + m.rows]
                                .copy_from_slice(&parts[start..start + m.rows]);
                            offset += m.rows;
                        }
                    });
                qkv
            };
            let attn = a.run_projected(qkv, &x, top, idx, proj_w);
            let guard = dev_mtx.lock().unwrap();
            let part = &guard.parts[card];
            let (scratch, _) =
                dev::sections(part, &[4 * attn.len()]).context("attention output")?;
            part.be.put(&attn, &scratch, 0)?;
            dev::project(
                &*part.be,
                guard.tensor(output.gpu.unwrap()),
                n,
                scratch.addr(),
                4096,
                pp.y.addr(),
                D,
            )?;
            guard
            }
        } else {
            guard
        };
        let dev = &*guard;
        let be = &*dev.parts[card].be;
        let is_attn = match mixer {
            Mixer::Delta(d) => {
                d.gpu_dev(dev, qkv_weights, output, pp.x.addr(), pp.y.addr(), n)?;
                false
            }
            Mixer::Attention(_) if staged => false,
            Mixer::Attention(a) => {
                a.gpu_dev(
                    dev,
                    qkv_weights,
                    output,
                    pp.x.addr(),
                    pp.y.addr(),
                    pp.kvi.addr(),
                    n,
                    top,
                )?;
                true
            }
        };
        pp.add_mixer(dev, be, hc, ffn, apply_ffn_res, n)?;
        Ok(is_attn)
    }

    /// Attention over a selected history without leaving the GPU: `pp.x` to `pp.y`. The host packs the new rows, which
    /// takes the only readback, and the rows it holds are mirrored in VRAM.
    #[allow(clippy::too_many_arguments)]
    fn attend_on<'d>(
        &self,
        dev_mtx: &'d std::sync::Mutex<dev::Dev>,
        mut guard: std::sync::MutexGuard<'d, dev::Dev>,
        card: usize,
        a: &mut Attention<'_>,
        [wq, wk, wv]: [Mat; 3],
        output: Mat,
        n: usize,
        top: usize,
    ) -> Result<std::sync::MutexGuard<'d, dev::Dev>> {
        let pp = self.parts[card].as_ref().unwrap();
        let base = a.index.len() / K;
        let (x, q) = (pp.x.addr(), pp.attn_q.addr());
        let f = |v: usize| 4 * v;
        let (b, o) = dev::sections(&guard.parts[card], &sparse_scratch(n, top)).context("sparse attention scratch")?;
        let at = |i: usize| b.addr() + o[i] as u64;
        let (k, v, ik) = (at(0), at(0) + f(n * 256) as u64, at(0) + f(n * 512) as u64);
        let mode = a.keys.rows().1;
        let new = {
            let dev = &*guard;
            let be = &*dev.parts[card].be;
            be.put(&a.qn, &b, o[4] / 4)?;
            be.put(&a.qb, &b, o[4] / 4 + D)?;
            a.sparse_inputs(dev, be, [wq, wk, wv], x, q, [k, v, ik], at(4), &at, n)?;
            be.get::<f32>(&b, o[0] / 4, n * (512 + K))?
        };
        let (kv, idx) = new.split_at(n * 512);
        a.append(&kv[..n * 256], &kv[n * 256..], idx.to_vec());
        let key = &*a as *const _ as usize;
        let mut mirror = a.mirror.take().unwrap_or_default();
        let index = unsafe { std::slice::from_raw_parts(a.index.as_ptr().cast::<u8>(), size_of_val(&a.index[..])) };
        let placed = mirror.sync(&mut guard, card, key, [index, a.keys.rows().0, a.values.rows().0], base, base + n)
            .and_then(|[i, k, v]| guard.idx_topk_dev(card, i, base + n, at(2), at(3), 4, K, base, n, top, at(5)).map(|_| (k, v)));
        *a.mirror = Some(mirror);
        let Some((k, v)) = placed else {
            // The host has everything it needs to go on alone.
            crate::detail!("NemoChonk: no VRAM for the K/V of a long text, its attention runs on the CPU");
            let be = &*guard.parts[card].be;
            if mode == 1 { be.tq_wht_128(q, n * 32, true)?; }
            let q = be.get::<f32>(&pp.attn_q, 0, n * 4096)?;
            let x = be.get::<f32>(&pp.x, 0, n * D)?;
            drop(b);
            drop(guard);
            let mut qkv = vec![0.; n * 4608];
            for (z, q) in qkv.chunks_exact_mut(4608).zip(q.chunks_exact(4096)) { z[..4096].copy_from_slice(q); }
            let y = a.attend(qkv, &x, top, base, None);
            let guard = dev_mtx.lock().unwrap();
            let be = &*guard.parts[card].be;
            be.put(&y, &pp.attn_q, 0)?;
            dev::project(be, guard.tensor(output.gpu.unwrap()), n, pp.attn_q.addr(), 4096, pp.y.addr(), D)?;
            return Ok(guard);
        };
        let be = &*guard.parts[card].be;
        let counts: Vec<i32> = (0..n).map(|t| (base + t + 1).min(top) as i32).collect();
        be.put(&counts, &b, o[6] / 4)?;
        be.nemo_attn_sel(q, k, v, at(5), at(6), at(7), if n == 1 { at(8) } else { 0 }, n, top, mode)?;
        if mode == 1 { be.tq_wht_128(at(7), n * 32, true)?; }
        dev::project(be, guard.tensor(output.gpu.unwrap()), n, at(7), 4096, pp.y.addr(), D)?;
        Ok(guard)
    }

    pub(super) fn finish_attn_kvi(&self, dev: &dev::Dev, il: usize, l: &mut Layer, n: usize) -> Result<()> {
        if let Mixer::Attention(a) = &mut l.mixer {
            let card = self.layer_card[il];
            let pp = self.parts[card].as_ref().unwrap();
            a.finish_kvi(&*dev.parts[card].be, &pp.kvi, n)?;
        }
        Ok(())
    }

    /// Expand the experts' normalized sum in `io`, and add it with the shared FFN's output in `y` to the streams.
    fn add_moe(&self, dev: &dev::Dev, il: usize, m: &Moe, n: usize) -> Result<()> {
        let card = self.layer_card[il];
        let pp = self.parts[card].as_ref().unwrap();
        let be = &*dev.parts[card].be;
        let fhc = self.layers[il].ffn.unwrap();
        dev::project(
            be,
            dev.tensor(m.expand.gpu.unwrap()),
            n,
            pp.io.addr(),
            LAT,
            pp.x.addr(),
            D,
        )?;
        be.nemo_hc_add(
            pp.s.addr(),
            pp.y.addr(),
            pp.x.addr(),
            pp.hc_addr(fhc.mix),
            pp.hc_addr(fhc.write),
            n * D,
        )
    }

    pub(super) fn finish_moe(
        &self,
        dev: &dev::Dev,
        il: usize,
        m: &Moe,
        routed_latent: &[f32],
        n: usize,
        gpu_combine_norm: Option<bool>,
    ) -> Result<()> {
        let card = self.layer_card[il];
        let pp = self.parts[card].as_ref().unwrap();
        let be = &*dev.parts[card].be;
        let hc = self.layers[il];
        if !routed_latent.is_empty() {
            be.put(routed_latent, &pp.io, 0)?;
        } else {
            debug_assert_eq!(gpu_combine_norm, Some(false));
        }
        if let Some(has_gpu_y) = gpu_combine_norm {
            let norm_addr = pp.hc_addr(hc.moe_norm.unwrap());
            let res = if has_gpu_y { pp.exp_work.addr() } else { 0 };
            be.rms_norm_q(
                pp.io.addr(),
                LAT,
                norm_addr,
                pp.io.addr(),
                LAT,
                LAT,
                n,
                EPS,
                0,
                res,
            )?;
        }
        self.add_moe(dev, il, m, n)
    }

    pub(super) fn finish_last(&self, dev: &dev::Dev, n: usize) -> Result<Vec<f32>> {
        let card = self.last_card();
        let pp = self.parts[card].as_ref().unwrap();
        let be = &*dev.parts[card].be;
        let last_s = pp.s.addr() + (4 * (n - 1) * D * 3) as u64;
        be.nemo_hc_read(
            last_s,
            pp.hc_addr(self.head.w),
            pp.hc_addr(self.head.norm),
            pp.x.addr(),
            1,
            D,
        )?;
        be.get::<f32>(&pp.x, 0, D)
    }

    /// Read all `n` normalized head hidden vectors `[n * D]` from `pp.s` (for batched decode).
    pub(super) fn finish_all(&self, dev: &dev::Dev, n: usize) -> Result<Vec<f32>> {
        let card = self.last_card();
        let pp = self.parts[card].as_ref().unwrap();
        let be = &*dev.parts[card].be;
        be.nemo_hc_read(
            pp.s.addr(),
            pp.hc_addr(self.head.w),
            pp.hc_addr(self.head.norm),
            pp.x.addr(),
            n,
            D,
        )?;
        be.get::<f32>(&pp.x, 0, n * D)
    }

    /// Batched `enqueue_main` for `B = mixers.len()` independent decode sequences sharing weights
    /// on layer `il`: batches all QKV/indexer/output/shared-FFN projections ONCE across all `B`
    /// tokens, stepping each sequence's Delta recurrence on GPU or Attention KV lookup in parallel
    /// across CPU cores.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn enqueue_main_batch(
        &self,
        dev_mtx: &std::sync::Mutex<dev::Dev>,
        il: usize,
        mixers: &mut [&mut Mixer<'_>],
        qkv_weights: [Mat; 3],
        output: Mat,
        ffn: Option<&Ffn>,
        top: usize,
        apply_ffn_res: bool,
    ) -> Result<()> {
        let n = mixers.len();
        let card = self.layer_card[il];
        let pp = self.parts[card].as_ref().unwrap();
        let hc = self.layers[il];
        let guard = dev_mtx.lock().unwrap();
        let be = &*guard.parts[card].be;
        if hc.moe.is_none() {
            be.nemo_hc_read(
                pp.s.addr(),
                pp.hc_addr(hc.attn.read.w),
                pp.hc_addr(hc.attn.read.norm),
                pp.x.addr(),
                n,
                D,
            )?;
        }
        let guard = if matches!(mixers[0], Mixer::Delta(_)) {
            let mut deltas: Vec<&mut Delta<'_>> = mixers
                .iter_mut()
                .map(|m| match m {
                    Mixer::Delta(d) => d,
                    Mixer::Attention(_) => unreachable!(),
                })
                .collect();
            Delta::gpu_dev_batch(&mut deltas, &guard, qkv_weights, output, pp.x.addr(), pp.y.addr())?;
            guard
        } else {
            let mut attns: Vec<&mut Attention<'_>> = mixers
                .iter_mut()
                .map(|m| match m {
                    Mixer::Attention(a) => a,
                    Mixer::Delta(_) => unreachable!(),
                })
                .collect();
            for a in &mut attns {
                *a.prefix = None;
            }
            let need_sparse = attns.iter().any(|a| a.index.len() / K + 1 > top);
            let ik = attns[0].ik;
            let proj = attns[0].proj;
            let fuse_proj = need_sparse && guard.resident_on(&proj, card);
            let words = n * (4608 + K + if fuse_proj { 4 } else { 0 });
            let (scratch, _) =
                dev::sections(&guard.parts[card], &[4 * words]).context("batch staged QKV")?;
            let mut off = 0;
            for m in qkv_weights.into_iter().chain([ik]) {
                dev::project(
                    be,
                    guard.tensor(m.gpu.unwrap()),
                    n,
                    pp.x.addr(),
                    D,
                    scratch.addr() + (4 * off) as u64,
                    m.rows,
                )?;
                off += n * m.rows;
            }
            if fuse_proj {
                dev::project(
                    be,
                    guard.tensor(proj.gpu.unwrap()),
                    n,
                    pp.x.addr(),
                    D,
                    scratch.addr() + (4 * off) as u64,
                    proj.rows,
                )?;
                off += n * proj.rows;
            }
            debug_assert_eq!(off, words);
            let mut parts = be.get::<f32>(&scratch, 0, words)?;
            let proj_w = if fuse_proj {
                Some(parts.split_off(n * (4608 + K)))
            } else {
                None
            };
            let idx = parts.split_off(n * 4608);
            let x_all = if need_sparse {
                be.get::<f32>(&pp.x, 0, n * D)?
            } else {
                Vec::new()
            };
            drop(scratch);
            drop(guard);

            // Unpack per-sequence QKV rows and run all B independent KV lookups in parallel!
            let per_seq: Vec<Vec<f32>> = attns
                .into_par_iter()
                .enumerate()
                .map(|(t, a)| {
                    let mut qkv_t = Vec::with_capacity(4608);
                    let mut offset = 0;
                    for m in qkv_weights {
                        let start = n * offset + t * m.rows;
                        qkv_t.extend_from_slice(&parts[start..start + m.rows]);
                        offset += m.rows;
                    }
                    let idx_t = idx[t * K..(t + 1) * K].to_vec();
                    let x_t = if need_sparse {
                        &x_all[t * D..(t + 1) * D]
                    } else {
                        &[]
                    };
                    let proj_t = proj_w.as_ref().map(|p| p[t * 4..(t + 1) * 4].to_vec());
                    a.run_projected(qkv_t, x_t, top, idx_t, proj_t)
                })
                .collect();
            let mut attn_flat = Vec::with_capacity(n * 4096);
            for row in per_seq {
                attn_flat.extend_from_slice(&row);
            }
            let guard = dev_mtx.lock().unwrap();
            let part = &guard.parts[card];
            let (scratch, _) =
                dev::sections(part, &[4 * attn_flat.len()]).context("batch attn output")?;
            part.be.put(&attn_flat, &scratch, 0)?;
            dev::project(
                &*part.be,
                guard.tensor(output.gpu.unwrap()),
                n,
                scratch.addr(),
                4096,
                pp.y.addr(),
                D,
            )?;
            guard
        };
        let dev = &*guard;
        let be = &*dev.parts[card].be;
        pp.add_mixer(dev, be, hc, ffn, apply_ffn_res, n)?;
        Ok(())
    }

    /// Queue a subset of routed experts for a prompt chunk on layer `il`'s GPU, reading `latent`
    /// already present in `pp.io` (zero activation H2D!) and leaving the per-token weighted sum
    /// `[n * LAT]` in `pp.exp_work` (zero D2H and zero stream sync — `finish_moe` fuses the
    /// addition with CPU experts and `rms_norm` directly on GPU).
    /// Returns `true` if `pp.exp_work` contains GPU expert outputs.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_experts_chunk_async(
        &mut self,
        dev: &dev::Dev,
        il: usize,
        up_ty: crate::quant::GgmlType,
        down_ty: crate::quant::GgmlType,
        jobs: &[GpuExpertJob<'_>],
        n: usize,
        n_expert: usize,
        k: usize,
    ) -> Result<bool> {
        use crate::backend::GEMM_BM;
        if jobs.is_empty() {
            return Ok(false);
        }
        if up_ty == crate::quant::GgmlType::EXL3 { self.run_exl3_chunk(dev, il, jobs, n, n_expert)?; return Ok(true); }
        let card = self.layer_card[il];
        let pp = self.parts[card].as_mut().unwrap();
        let be = &*dev.parts[card].be;
        let latent_addr = pp.io.addr() + (4 * n * n_expert) as u64;
        let np: usize = jobs.iter().map(|j| j.pairs.len()).sum();

        // Order resident experts first, then streamed experts packed into 3 staging slots.
        let mut order: Vec<usize> = (0..jobs.len()).collect();
        order.sort_by_key(|&i| jobs[i].resident.is_none());

        let exp_bytes = |j: &GpuExpertJob| {
            j.up_data.len().next_multiple_of(256) + j.down_data.len().next_multiple_of(256)
        };
        let has_streamed = jobs.iter().any(|j| j.resident.is_none());
        let mut groups: Vec<(usize, usize)> = Vec::new();
        let mut copies: Vec<Vec<(&[u8], usize)>> = Vec::new();
        let mut ptrs = vec![(0u64, 0u64); jobs.len()];

        if has_streamed {
            pp.stage(be)?;
            let slot = STAGE_SLOT;
            let sb = pp.exp_stage.addr();
            let mut fill = slot;
            for (o, &i) in order.iter().enumerate() {
                if let Some((ug, dg)) = jobs[i].resident {
                    ptrs[i] = (dev.tensor(ug).ptr, dev.tensor(dg).ptr);
                    continue;
                }
                let need = exp_bytes(&jobs[i]);
                anyhow::ensure!(need <= slot, "expert exceeds staging slot");
                if fill + need > slot {
                    groups.push((o, o));
                    copies.push(vec![]);
                    fill = 0;
                }
                let g = groups.len() - 1;
                groups[g].1 = o + 1;
                let base = (g % 3) * slot + fill;
                let ulen = jobs[i].up_data.len().next_multiple_of(256);
                ptrs[i] = (sb + base as u64, sb + (base + ulen) as u64);
                copies[g].push((jobs[i].up_data, base));
                copies[g].push((jobs[i].down_data, base + ulen));
                fill += need;
            }
        } else {
            for &i in &order {
                let (ug, dg) = jobs[i].resident.unwrap();
                ptrs[i] = (dev.tensor(ug).ptr, dev.tensor(dg).ptr);
            }
        }

        // Build GEMM tile tables (up tiles then down tiles) using range-local row offsets so `act`
        // only needs space for the largest group (not all `np` pairs) and `down` only quantizes
        // that group's rows.
        let mut pair_at = vec![0usize; jobs.len() + 1];
        for (o, &i) in order.iter().enumerate() {
            pair_at[o + 1] = pair_at[o] + jobs[i].pairs.len();
        }
        // The hidden rows (FF floats each) are the big scratch: experts in VRAM run in parts of at most `ACT_ROWS`.
        let n_res = groups.first().map_or(jobs.len(), |g| g.0);
        let mut parts: Vec<(usize, usize)> = Vec::new();
        for o in 0..n_res {
            match parts.last_mut() {
                Some(p) if pair_at[o + 1] - pair_at[p.0] <= ACT_ROWS => p.1 = o + 1,
                _ => parts.push((o, o + 1)),
            }
        }
        let mut base_p = vec![0usize; jobs.len()];
        let mut max_act = 0;
        for &(a, b) in parts.iter().chain(&groups) {
            base_p[a..b].fill(pair_at[a]);
            max_act = max_act.max(pair_at[b] - pair_at[a]);
        }
        let mut tiles: Vec<u64> = Vec::new();
        let mut tile_at = vec![0usize; jobs.len() + 1];
        for side in 0..2 {
            for (o, &i) in order.iter().enumerate() {
                let ps = &jobs[i].pairs;
                if side == 0 {
                    tile_at[o] = tiles.len() / 2;
                }
                let ptr = if side == 0 { ptrs[i].0 } else { ptrs[i].1 };
                let m_local = pair_at[o] - base_p[o];
                for at in (0..ps.len()).step_by(GEMM_BM) {
                    let len = GEMM_BM.min(ps.len() - at);
                    tiles.extend([ptr, (m_local + at) as u64 | ((len as u64) << 32)]);
                }
            }
            if side == 0 {
                tile_at[jobs.len()] = tiles.len() / 2;
            }
        }
        let n_tiles = tiles.len() / 4;
        let mut xrow = Vec::with_capacity(np);
        let mut wts = vec![0f32; n * k];
        let mut inv = vec![0i32; n * k];
        for &i in &order {
            for &(t, slot_j, w) in &jobs[i].pairs {
                wts[t * k + slot_j] = w;
                inv[t * k + slot_j] = xrow.len() as i32;
                xrow.push(t as i32);
            }
        }

        // Upload metadata into reusable `exp_meta` (u32 words: tiles, xrow, wts, inv).
        let ints = 2 * tiles.len();
        let meta_words = ints + np + 2 * n * k;
        if pp.exp_meta.len() < 4 * meta_words {
            pp.exp_meta = be.alloc(4 * meta_words.next_multiple_of(1024))?;
        }
        be.put(&tiles, &pp.exp_meta, 0)?;
        be.put(&xrow, &pp.exp_meta, ints)?;
        be.put(&wts, &pp.exp_meta, ints + np)?;
        be.put(&inv, &pp.exp_meta, ints + np + n * k)?;

        // Workspace: [sum (n*LAT) | act (max_act*FF) | down (np*LAT)].
        let work_floats = n * LAT + max_act * FF + np * LAT;
        if pp.exp_work.len() < 4 * work_floats {
            pp.exp_work = Buf::new(0, 0, ());
            pp.exp_work = be.alloc(4 * work_floats.next_multiple_of(1024))?;
        }
        be.memset(&Buf::new(pp.exp_work.addr(), 4 * n * LAT, ()))?;
        let ia = |w: usize| pp.exp_meta.addr() + (4 * w) as u64;
        let ya = |f: usize| pp.exp_work.addr() + (4 * f) as u64;
        let act_off = n * LAT;
        let down_off = n * LAT + max_act * FF;

        let run_range = |a: usize, b: usize| -> Result<()> {
            if a >= b {
                return Ok(());
            }
            let (t0, nn) = (tile_at[a], tile_at[b] - tile_at[a]);
            let (p0, pn) = (pair_at[a], pair_at[b] - pair_at[a]);
            if nn == 0 {
                return Ok(());
            }
            be.gemm(
                up_ty,
                FF,
                LAT,
                ia(4 * t0),
                nn,
                latent_addr,
                LAT,
                n,
                ia(ints + p0),
                ya(act_off),
                FF,
                0,
            )?;
            be.nemo_act(ya(act_off), pn * FF)?;
            be.gemm(
                down_ty,
                LAT,
                FF,
                ia(4 * (n_tiles + t0)),
                nn,
                ya(act_off),
                FF,
                pn,
                0,
                ya(down_off + p0 * LAT),
                LAT,
                0,
            )?;
            Ok(())
        };

        let run_resident = || parts.iter().try_for_each(|&(a, b)| run_range(a, b));
        if groups.is_empty() {
            run_resident()?;
        } else {
            let ng = groups.len();
            let sb = &pp.exp_stage;
            for st in 0..ng + 2 {
                be.beside(&mut || {
                    if st == 1 {
                        run_resident()?;
                    }
                    if st >= 2 {
                        run_range(groups[st - 2].0, groups[st - 2].1)?;
                    }
                    if st < ng {
                        for &(data, off) in &copies[st] {
                            be.htod(data, sb, off)?;
                        }
                    }
                    Ok(())
                })?;
            }
            be.beside_join()?;
        }

        be.moe_combine_seq(
            pp.exp_work.addr(),
            ya(down_off),
            ia(ints + np),
            ia(ints + np + n * k),
            k,
            0,
            0,
            LAT,
            n,
        )?;
        Ok(true)
    }

    /// The weighted sums of a prompt chunk's experts, for latents from the host.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn chunk_experts_of(&mut self, dev: &dev::Dev, il: usize, ty: (crate::quant::GgmlType, crate::quant::GgmlType), latent: &[f32], jobs: &[GpuExpertJob<'_>], n: usize, n_expert: usize, k: usize) -> Result<Vec<f32>> {
        let card = self.layer_card[il];
        let be = &*dev.parts[card].be;
        self.ensure(dev, n, n_expert)?;
        be.put(latent, &self.parts[card].as_ref().unwrap().io, n * n_expert)?;
        self.run_experts_chunk_async(dev, il, ty.0, ty.1, jobs, n, n_expert, k)?;
        be.get(&self.parts[card].as_ref().unwrap().exp_work, 0, n * LAT)
    }

    /// The weighted sum `launch_experts_decode` leaves on the GPU, for a latent from the host.
    #[cfg(test)]
    pub(super) fn decode_experts_of(&mut self, dev: &dev::Dev, il: usize, latent: &[f32], experts: &[(DecodeExpert<'_>, f32)], n_expert: usize) -> Result<Vec<f32>> {
        let card = self.layer_card[il];
        let be = &*dev.parts[card].be;
        be.put(latent, &self.parts[card].as_ref().unwrap().io, n_expert)?;
        self.launch_experts_decode(dev, il, experts, n_expert)?;
        be.get(&self.parts[card].as_ref().unwrap().exp_work, 0, LAT)
    }

    /// EXL3 experts of a prompt chunk: those in VRAM first, then the others in groups, each copied while the one before
    /// it runs.
    fn run_exl3_chunk(&mut self, dev: &dev::Dev, il: usize, jobs: &[GpuExpertJob<'_>], n: usize, n_expert: usize) -> Result<()> {
        let pairs = |j: &GpuExpertJob| j.pairs.iter().map(|&(t, _, w)| (t, w)).collect::<Vec<_>>();
        // Allocated before the mark below: a new buffer may be memory that queued work still reads.
        let card = self.layer_card[il];
        if jobs.iter().any(|j| j.resident.is_none()) { self.parts[card].as_mut().unwrap().stage(&*dev.parts[card].be)?; }
        // Room for the largest group: the sums must stay in place from the first one on.
        let rows = jobs.iter().map(|j| j.pairs.len());
        let rows = ACT_ROWS.min(rows.clone().sum()).max(rows.max().unwrap_or(0));
        let need = 4 * (n * LAT + rows * experts::SCRATCH);
        let pp = self.parts[self.layer_card[il]].as_mut().unwrap();
        if pp.exp_work.len() < need {
            pp.exp_work = Buf::new(0, 0, ());
            pp.exp_work = dev.parts[self.layer_card[il]].be.alloc(need.next_multiple_of(4096))?;
        }
        // The layer before may still read the staging buffer.
        let before = dev.parts[self.layer_card[il]].be.main_mark()?;
        let here = jobs.iter().filter_map(|j| Some(exl3_job(dev, j.resident?, pairs(j)))).collect();
        self.launch_exl3(dev, il, here, n, n_expert, true)?;
        let card = self.layer_card[il];
        let be = &*dev.parts[card].be;
        let mut away = jobs.iter().filter(|j| j.resident.is_none()).peekable();
        if away.peek().is_none() { return Ok(()); }
        let stage = self.parts[card].as_ref().unwrap().exp_stage.clone();
        let mut done = [before; 3];
        for g in (0..3).cycle() {
            if away.peek().is_none() { break; }
            be.side_waits(done[g])?;
            let (mut at, end, mut group) = (g * STAGE_SLOT, (g + 1) * STAGE_SLOT, Vec::new());
            while let Some(j) = away.next_if(|j| at + exl3_bytes(j.up_data, j.down_data) <= end) {
                group.push(copy_exl3(be, &stage, at, j.up_data, j.down_data, pairs(j), true)?);
                at += exl3_bytes(j.up_data, j.down_data);
            }
            anyhow::ensure!(!group.is_empty(), "expert exceeds staging slot");
            be.main_waits(be.side_mark()?)?;
            self.launch_exl3(dev, il, group, n, n_expert, false)?;
            done[g] = be.main_mark()?;
        }
        Ok(())
    }

    /// Whether every GPU of the model runs routed EXL3 experts.
    pub(super) fn runs_exl3(&self) -> bool { self.parts.iter().flatten().all(|p| p.exl3) }

    /// Queue EXL3 experts in VRAM for `n` tokens. The weighted sums start `exp_work`, as for the other types; without
    /// `clear` they are added to those there.
    fn launch_exl3(&mut self, dev: &dev::Dev, il: usize, mut jobs: Vec<experts::Job>, n: usize, n_expert: usize, clear: bool) -> Result<()> {
        let card = self.layer_card[il];
        let pp = self.parts[card].as_mut().unwrap();
        let gpu = dev.parts[card].be.cuda_gpu().context("EXL3 experts need CUDA")?;
        // [sum | scratch of the pairs]
        let need = 4 * (n * LAT + experts::scratch_rows(&jobs, ACT_ROWS) * experts::SCRATCH);
        if pp.exp_work.len() < need {
            anyhow::ensure!(clear, "EXL3 scratch too small for a later group");
            pp.exp_work = Buf::new(0, 0, ());
            pp.exp_work = gpu.alloc(need.next_multiple_of(4096))?;
        }
        let (sum, latent) = (pp.exp_work.addr(), pp.io.addr() + (4 * n * n_expert) as u64);
        experts::run(gpu, &mut pp.exp_meta, sum + (4 * n * LAT) as u64, latent, sum, n, &mut jobs, ACT_ROWS, clear)
    }

    /// Queue routed experts of a decoded token on layer `il`'s GPU, after copying those not in VRAM, reading `latent` in `pp.io`.
    /// Their weighted sum stays at the start of `exp_work` for `finish_moe`, so nothing is read back.
    pub(super) fn launch_experts_decode(
        &mut self,
        dev: &dev::Dev,
        il: usize,
        experts: &[(DecodeExpert<'_>, f32)],
        n_expert: usize,
    ) -> Result<()> {
        if experts.is_empty() {
            return Ok(());
        }
        let card = self.layer_card[il];
        let be = &*dev.parts[card].be;
        if experts.iter().any(|x| matches!(x.0, DecodeExpert::Copy(..))) { self.parts[card].as_mut().unwrap().stage(be)?; }
        let stage = self.parts[card].as_ref().unwrap().exp_stage.clone();
        let mut at = 0;
        let mut place = |bytes: usize| -> Result<usize> {
            anyhow::ensure!(at + bytes <= stage.len(), "experts exceed the staging buffer");
            at += bytes;
            Ok(at - bytes)
        };
        let exl3 = match &experts[0].0 { DecodeExpert::Slot(up, _) => dev.tensor(*up).ty, DecodeExpert::Copy(up, _) => up.ty } == crate::quant::GgmlType::EXL3;
        if exl3 {
            let mut jobs = Vec::with_capacity(experts.len());
            for (x, w) in experts {
                jobs.push(match x {
                    DecodeExpert::Slot(up, down) => exl3_job(dev, (*up, *down), vec![(0, *w)]),
                    DecodeExpert::Copy(up, down) => copy_exl3(be, &stage, place(exl3_bytes(up.data, down.data))?, up.data, down.data, vec![(0, *w)], false)?,
                });
            }
            return self.launch_exl3(dev, il, jobs, 1, n_expert, true);
        }
        let mut ptrs = Vec::with_capacity(experts.len());
        for (x, _) in experts {
            ptrs.push(match x {
                DecodeExpert::Slot(up, down) => [dev.tensor(*up).ptr, dev.tensor(*down).ptr],
                DecodeExpert::Copy(up, down) => {
                    let mut p = [0; 2];
                    for (p, m) in p.iter_mut().zip([up, down]) {
                        let off = place(m.data.len().next_multiple_of(256))?;
                        be.htod(m.data, &stage, off)?;
                        *p = stage.addr() + off as u64;
                    }
                    p
                }
            });
        }
        let types = match &experts[0].0 {
            DecodeExpert::Slot(up, down) => [dev.tensor(*up).ty, dev.tensor(*down).ty],
            DecodeExpert::Copy(up, down) => [up.ty, down.ty],
        };
        let pp = self.parts[card].as_mut().unwrap();
        let k = experts.len();
        let latent = pp.io.addr() + (4 * n_expert) as u64;
        // [sum | down outputs | hidden rows | their int8 copy with scales | int8 latent with scales]
        let quantized = |n: usize| (n + n / 8).div_ceil(4);
        let at = [LAT, k * LAT, k * FF, quantized(k * FF), quantized(LAT)];
        let need: usize = at.iter().sum();
        if pp.exp_work.len() < 4 * need {
            pp.exp_work = be.alloc(4 * need.next_multiple_of(1024))?;
        }
        if pp.exp_meta.len() < 16 * k {
            pp.exp_meta = be.alloc(4096.max(16 * k))?;
        }
        let part = |i: usize| pp.exp_work.addr() + 4 * at[..i].iter().sum::<usize>() as u64;
        let (sum, down, act, act_q, latent_q) = (pp.exp_work.addr(), part(1), part(2), part(3), part(4));
        // One launch per projection for all experts: slots start at multiples of 256 bytes, so their distance from the
        // lowest one in those units serves as the expert number.
        const UNIT: u64 = 256;
        let side = |i: usize| -> Result<(u64, Vec<i32>)> {
            let at: Vec<u64> = ptrs.iter().map(|p| p[i]).collect();
            let base = *at.iter().min().unwrap();
            anyhow::ensure!(at.iter().all(|a| (a - base) % UNIT == 0 && (a - base) / UNIT <= i32::MAX as u64), "expert slots not aligned");
            Ok((base, at.iter().map(|a| ((a - base) / UNIT) as i32).collect()))
        };
        let (up_base, mut meta) = side(0)?;
        let (down_base, down_ids) = side(1)?;
        meta.extend(down_ids);
        meta.extend(0..k as i32);
        meta.extend(experts.iter().map(|x| x.1.to_bits() as i32));
        be.put(&meta, &pp.exp_meta, 0)?;
        let m = |i: usize| pp.exp_meta.addr() + (4 * i * k) as u64;
        be.quant_xq(latent, LAT, LAT, 1, latent_q)?;
        be.moe_gemv(types[0], FF, LAT, up_base, UNIT as usize, m(0), k, latent, LAT, k, act, None, latent_q)?;
        be.nemo_act(act, k * FF)?;
        be.quant_xq(act, FF, FF, k, act_q)?;
        be.moe_gemv(types[1], LAT, FF, down_base, UNIT as usize, m(1), k, act, FF, 1, down, None, act_q)?;
        be.memset(&Buf::new(sum, 4 * LAT, ()))?;
        be.moe_combine_seq(sum, down, m(3), m(2), k, 0, 0, LAT, 1)
    }
}

/// The products of an expert on the GPU, for one token and for a prompt's tiles, in every format that `gpu_expert_ty` takes.
#[test]
#[ignore = "run alone with CUDA"]
fn cuda_expert_formats_match_cpu() -> Result<()> {
    use crate::quant::GgmlType::*;
    crate::settings::update(|s| { (s.gpu, s.backend) = (Some(true), Some("cuda".into())); });
    let dev_mtx = dev::get().context("GPU unavailable")?;
    anyhow::ensure!(dev_mtx.lock().unwrap().parts[0].be.name() == "cuda", "CUDA only");
    let (nrows, cols) = (256, 768);
    for ty in [MXFP4, NVFP4, IQ1S, IQ1M, IQ2XXS, IQ2XS, IQ2S, IQ3XXS, IQ3S, IQ4XS, IQ4NL, Q2K, Q3K, Q4K, Q5K, Q6K, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1,
        Q2_0, TQ1_0, TQ2_0, PTQ1_0] {
        ensure!(super::gpu_expert_ty(ty), "{ty:?}");
        let w = crate::cpu_moe::fused::sample(ty, nrows, cols);
        let mut plain = vec![0f32; nrows * cols];
        for (y, b) in plain.chunks_exact_mut(cols).zip(w.chunks_exact(ty.row_bytes(cols as u64))) { crate::quant::dequant_row(ty, b, y); }
        let mut dev = dev_mtx.lock().unwrap();
        let id = dev.upload_on(0, &w, ty, nrows, cols, 1.0).with_context(|| format!("{ty:?} upload"))?;
        let (ptr, m) = (dev.tensor(id).ptr, Mat { data: &w, ty, rows: nrows, cols, scale: 1.0, cpu: false, gpu: Some(id), expert_stride: 0, nvfp4_scale_off: None });
        drop(dev);
        for n in [1, 3, 48] {
            let x: Vec<f32> = (0..n * cols).map(|i| ((i * 19 % 97) as f32 - 48.0) / 30.0).collect();
            let want: Vec<f32> = x.chunks_exact(cols).flat_map(|x| plain.chunks_exact(cols).map(|w| w.iter().zip(x).map(|(a, b)| a * b).sum::<f32>()).collect::<Vec<_>>()).collect();
            let check = |what: &str, got: &[f32]| -> Result<()> {
                let err: f32 = got.iter().zip(&want).map(|(a, b)| (a - b).powi(2)).sum();
                let rel = (err / want.iter().map(|a| a * a).sum::<f32>().max(1e-12)).sqrt();
                ensure!(rel < 0.015, "{ty:?} {what} n={n}: {rel}");
                Ok(())
            };
            check("rows", &rows(&m, &x))?;
            if n > 1 { continue; }
            let dev = dev_mtx.lock().unwrap();
            let be = &*dev.parts[0].be;
            // As `launch_experts_decode`: the expert as slot 0, reading int8 activations.
            let (xb, xq, yb, slot) = (be.alloc(4 * cols)?, be.alloc(4 * cols)?, be.alloc(4 * nrows)?, be.alloc(16)?);
            be.put(&x, &xb, 0)?;
            be.put(&[0i32], &slot, 0)?;
            be.quant_xq(xb.addr(), cols, cols, 1, xq.addr())?;
            be.moe_gemv(ty, nrows, cols, ptr, 256, slot.addr(), 1, xb.addr(), cols, 1, yb.addr(), None, xq.addr())?;
            check("moe_gemv", &be.get(&yb, 0, nrows)?)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "set STRATA_NEMO_MODEL with CUDA or Vulkan"]
fn checkpoint_ffn_matches_host_activation() -> Result<()> {
    let path = std::env::var("STRATA_NEMO_MODEL")?;
    let g = Gguf::open(path.as_ref())?;
    let m = Model::new(&g)?;
    for shared in [false, true] {
        let f = m
            .layers
            .iter()
            .filter_map(|l| l.ffn.as_ref())
            .find(|f| f.moe.is_some() == shared)
            .context("missing FFN")?;
        for n in [1, 3, 32] {
            let input: Vec<_> = (0..n * D)
                .map(|i| ((i * 271 % 101) as f32 - 50.) / 40.)
                .collect();
            let got = f.gpu(&input).context("FFN needs GPU residency")?;
            let mut a = rows(&f.up, &input);
            activate(&mut a);
            let want = rows(&f.down, &a);
            assert_eq!(got.len(), want.len());
            let err = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f32>();
            let rel = (err / want.iter().map(|a| a * a).sum::<f32>()).sqrt();
            eprintln!("shared={shared} n={n} relative RMS {rel}");
            assert!(rel < 0.015);
        }
    }
    Ok(())
}

#[cfg(test)]
fn turbo_cuda(
    q: &[f32],
    k: &[[u8; 68]],
    v: &[[u8; 68]],
    ids: &[u32],
    counts: &[i32],
) -> Option<Vec<f32>> {
    turbo_cuda_on(0, q, k, v, ids, counts)
}

fn turbo_cuda_on(
    card: usize,
    q: &[f32],
    k: &[[u8; 68]],
    v: &[[u8; 68]],
    ids: &[u32],
    counts: &[i32],
) -> Option<Vec<f32>> {
    let dev = dev::get()?.lock().unwrap();
    let part = dev.parts.get(card).or_else(|| dev.parts.first())?;
    let be = &*part.be;
    if be.name() != "cuda" {
        return None;
    }
    let nt = counts.len();
    let (b, offsets) = dev::sections(
        part,
        &[
            4 * q.len(),
            68 * k.len(),
            68 * v.len(),
            4 * ids.len(),
            4 * nt,
            4 * q.len(),
        ],
    )?;
    be.put(q, &b, 0).ok()?;
    be.put(k.as_flattened(), &b, offsets[1]).ok()?;
    be.put(v.as_flattened(), &b, offsets[2]).ok()?;
    be.put(ids, &b, offsets[3] / 4).ok()?;
    be.put(counts, &b, offsets[4] / 4).ok()?;
    let at = |i: usize| b.addr() + offsets[i] as u64;
    be.nemo_attn_sel(at(0), at(1), at(2), at(3), at(4), at(5), 0, nt, ids.len() / nt, 1)
        .ok()?;
    be.get(&b, offsets[5] / 4, q.len()).ok()
}

#[test]
#[ignore = "run alone with CUDA"]
fn packed_turbo4_attention_matches_host() {
    crate::engine::use_gpu();
    let mut keys = kv::Cache::Turbo(vec![]);
    let mut values = kv::Cache::Turbo(vec![]);
    for i in 0..23 {
        keys.push(&std::array::from_fn::<_, 256, _>(|j| {
            ((i * 13 + j) as f32 * 0.13).sin()
        }));
        values.push(&std::array::from_fn::<_, 256, _>(|j| {
            ((i * 7 + j) as f32 * 0.17).cos()
        }));
    }
    let mut q: Vec<_> = (0..8192).map(|i| (i as f32 * 0.07).cos()).collect();
    // Verify GPU `tq_wht_128` forward and inverse rotations match CPU `kv_turbo`.
    {
        let dev = dev::get().unwrap().lock().unwrap();
        let be = &*dev.parts[0].be;
        let buf = be.alloc(4 * q.len()).unwrap();
        be.put(&q, &buf, 0).unwrap();
        be.tq_wht_128(buf.addr(), q.len() / 128, false).unwrap();
        let gpu_fwd = be.get::<f32>(&buf, 0, q.len()).unwrap();
        let mut cpu_fwd = q.clone();
        keys.rotate(&mut cpu_fwd, false);
        for (a, b) in cpu_fwd.iter().zip(&gpu_fwd) {
            assert!((a - b).abs() < 1e-5, "tq_wht_128 fwd mismatch: {a} vs {b}");
        }
        be.tq_wht_128(buf.addr(), q.len() / 128, true).unwrap();
        let gpu_inv = be.get::<f32>(&buf, 0, q.len()).unwrap();
        for (a, b) in q.iter().zip(&gpu_inv) {
            assert!((a - b).abs() < 1e-5, "tq_wht_128 inv mismatch: {a} vs {b}");
        }
    }
    keys.rotate(&mut q, false);
    let ids: Vec<u32> = (0..34).map(|i| i * 7 % 23).collect();
    let counts = [9, 17];
    let (kv::Cache::Turbo(k), kv::Cache::Turbo(v)) = (&keys, &values) else {
        unreachable!()
    };
    let mut got = turbo_cuda(&q, k, v, &ids, &counts).unwrap();
    values.rotate(&mut got, true);
    for (h, query) in q.chunks_exact(256).enumerate() {
        let t = h / 16;
        let selected: Vec<_> = ids[t * 17..][..counts[t] as usize]
            .iter()
            .map(|&x| x as usize)
            .collect();
        let (mut ks, mut vs) = (vec![], vec![]);
        keys.gather(&selected, &mut ks);
        values.gather(&selected, &mut vs);
        let mut scores: Vec<_> = ks.chunks_exact(256).map(|x| dot(query, x) / 16.).collect();
        ops::softmax(&mut scores);
        let mut expected = [0.; 256];
        for (row, weight) in vs.chunks_exact(256).zip(scores) {
            for (dst, x) in expected.iter_mut().zip(row) {
                *dst += weight * x;
            }
        }
        values.rotate(&mut expected, true);
        for (a, b) in expected.iter().zip(&got[h * 256..]) {
            assert!((a - b).abs() < 2e-3, "{a} vs {b}");
        }
    }
}

#[test]
#[ignore = "run alone with CUDA"]
fn four_head_decode_scores_match_prefill() -> Result<()> {
    let dev = dev::get().context("GPU unavailable")?.lock().unwrap();
    let be = &*dev.parts[0].be;
    ensure!(be.name() == "cuda", "CUDA only");
    let nk = 2113;
    let input = |n: usize, scale: f32| -> Result<Buf> {
        let b = be.alloc(4 * n)?;
        let data: Vec<_> = (0..n).map(|i| (i as f32 * scale).sin()).collect();
        be.put(&data, &b, 0)?;
        Ok(b)
    };
    let q = input(5 * 4 * K, 0.19)?;
    let w = input(5 * 4, 0.41)?;
    let k = input(nk * K, 0.07)?;
    let scores = be.alloc(5 * nk * 4)?;
    let run = |n| -> Result<Vec<f32>> {
        be.idx_score_range(
            q.addr(),
            w.addr(),
            k.addr(),
            scores.addr(),
            n,
            nk,
            4,
            K,
            nk - 1,
            1,
        )?;
        be.get(&scores, 0, nk * n)
    };
    let reference = run(5)?;
    for n in [1, 4] {
        assert_eq!(run(n)?, reference[..nk * n]);
    }
    Ok(())
}

#[test]
#[ignore = "run alone with CUDA, HIP or Vulkan"]
fn fused_streams_and_conv_match_separate_kernels() -> Result<()> {
    let dev = dev::get().context("GPU unavailable")?.lock().unwrap();
    let be = &*dev.parts[0].be;
    let input = |n: usize, seed: usize| -> Result<Buf> {
        let data: Vec<f32> = (0..n)
            .map(|i| (((i * seed + 11) % 991) as f32 - 495.) / 512.)
            .collect();
        let b = be.alloc(4 * n)?;
        be.put(&data, &b, 0)?;
        Ok(b)
    };
    let same = |a: &Buf, b: &Buf, n: usize| -> Result<()> {
        let x = be.get::<f32>(a, 0, n)?;
        let y = be.get::<f32>(b, 0, n)?;
        for (i, (&a, &b)) in x.iter().zip(&y).enumerate() {
            ensure!(
                a.is_finite() && a.to_bits() == b.to_bits(),
                "mismatch at {i}: {a} vs {b}"
            );
        }
        Ok(())
    };
    let (w, mw, norm, mn) = (input(3, 83)?, input(3, 741)?, input(D, 13)?, input(D, 19)?);
    let (mix, write, conv) = (input(9, 799)?, input(3, 327)?, input(4 * C, 901)?);
    for n in [1, 2, 3, 17] {
        if be.name() == "cuda" {
            let (s, reference) = (input(n * D * 3, 51)?, input(n * D * 3, 51)?);
            let (x, u, y, r) = (
                be.alloc(n * D * 4)?,
                be.alloc(n * D * 4)?,
                input(n * D, 113)?,
                be.alloc(n * D * 4)?,
            );
            be.nemo_hc_pair(
                s.addr(),
                w.addr(),
                norm.addr(),
                x.addr(),
                mw.addr(),
                mn.addr(),
                u.addr(),
                n,
            )?;
            for (out, weights, norms) in [(&x, &w, &norm), (&u, &mw, &mn)] {
                be.nemo_hc_read(
                    reference.addr(),
                    weights.addr(),
                    norms.addr(),
                    r.addr(),
                    n,
                    D,
                )?;
                same(out, &r, n * D)?;
            }
            be.nemo_hc_add_read(
                s.addr(),
                y.addr(),
                mix.addr(),
                write.addr(),
                w.addr(),
                norm.addr(),
                x.addr(),
                n,
            )?;
            be.nemo_hc_add(
                reference.addr(),
                y.addr(),
                0,
                mix.addr(),
                write.addr(),
                n * D,
            )?;
            be.nemo_hc_read(reference.addr(), w.addr(), norm.addr(), r.addr(), n, D)?;
            same(&s, &reference, n * D * 3)?;
            same(&x, &r, n * D)?;
        }
        let (qkv, old, history) = (input(n * C, 551)?, input(HISTORY, 7)?, input(HISTORY, 7)?);
        let (next, z, want) = (
            be.alloc(4 * HISTORY)?,
            be.alloc(4 * n * C)?,
            be.alloc(4 * n * C)?,
        );
        be.nemo_conv_next(
            qkv.addr(),
            old.addr(),
            next.addr(),
            conv.addr(),
            z.addr(),
            n,
        )?;
        same(&old, &history, HISTORY)?;
        be.conv_seq(
            qkv.addr(),
            history.addr(),
            conv.addr(),
            want.addr(),
            C,
            4,
            n,
            0,
            0,
        )?;
        be.l2_norm(want.addr(), K, 4 * H, C, n * 4 * H, 1e-6)?;
        same(&next, &history, HISTORY)?;
        same(&z, &want, n * C)?;
    }
    Ok(())
}

/// `nemo_attn_sel` in each cache format, for one query cut into blocks and for several, against the host.
#[test]
#[ignore = "run alone with CUDA"]
fn selected_attention_matches_host() {
    crate::engine::use_gpu();
    let noise = |seed: usize, n: usize| -> Vec<f32> {
        (0..n).map(|i| ((i * 7919 + seed * 104_729) % 2003) as f32 / 1001. - 1.).collect()
    };
    const ROWS: usize = 700;
    for kv in ["f16", "q8", "turbo4"] {
        let (mut keys, mut values) = (kv::Cache::new(kv).unwrap(), kv::Cache::new(kv).unwrap());
        for i in 0..ROWS {
            keys.push(&noise(i, 256));
            values.push(&noise(i + ROWS, 256));
        }
        // A row packed on the card is the host's.
        if kv != "turbo4" {
            let dev = dev::get().unwrap().lock().unwrap();
            let be = &*dev.parts[0].be;
            let ((k, mode), (v, _)) = (keys.rows(), values.rows());
            let (row, n) = (k.len() / ROWS, k.len());
            let [x, kb, vb] = [2048, row, row].map(|n| be.alloc(n).unwrap());
            be.put(&[noise(ROWS - 1, 256), noise(2 * ROWS - 1, 256)].concat(), &x, 0).unwrap();
            be.kv_rows_pack(x.addr(), kb.addr(), vb.addr(), 256, mode).unwrap();
            for (b, want) in [(&kb, &k[n - row..]), (&vb, &v[n - row..])] {
                let got = be.get::<u8>(b, 0, row).unwrap();
                let off = got.iter().zip(want).filter(|(a, b)| a != b).count();
                assert!(off <= 8, "{kv}: {off} of {row} bytes differ");
            }
        }
        for nt in [1, 3, 40] {
            // Fewer keys than blocks, a last block that is short, and all of them.
            for some in [5, 613, ROWS] {
                let q = noise(nt + some, nt * 4096);
                let counts: Vec<i32> = (0..nt).map(|t| (some - t.min(4)) as i32).collect();
                let ids: Vec<u32> = (0..nt).flat_map(|t| (0..some).map(move |i| ((i * 3 + t) % ROWS) as u32)).collect();
                let got = {
                    let dev = dev::get().unwrap().lock().unwrap();
                    let be = &*dev.parts[0].be;
                    let ((k, mode), (v, _)) = (keys.rows(), values.rows());
                    let [qb, kb, vb, ib, cb, ob, pb] = [4 * q.len(), k.len(), v.len(), 4 * ids.len(), 4 * nt, 4 * q.len(),
                        4 * 16 * crate::backend::NEMO_ATTN_SPLITS * 258].map(|n| be.alloc(n).unwrap());
                    be.put(&q, &qb, 0).unwrap();
                    be.put(k, &kb, 0).unwrap();
                    be.put(v, &vb, 0).unwrap();
                    be.put(&ids, &ib, 0).unwrap();
                    be.put(&counts, &cb, 0).unwrap();
                    if mode == 1 { be.tq_wht_128(qb.addr(), 32 * nt, false).unwrap(); }
                    let part = if nt == 1 { pb.addr() } else { 0 };
                    be.nemo_attn_sel(qb.addr(), kb.addr(), vb.addr(), ib.addr(), cb.addr(), ob.addr(), part, nt, some, mode).unwrap();
                    if mode == 1 { be.tq_wht_128(ob.addr(), 32 * nt, true).unwrap(); }
                    be.get::<f32>(&ob, 0, q.len()).unwrap()
                };
                for t in 0..nt {
                    let list: Vec<usize> = ids[t * some..][..counts[t] as usize].iter().map(|&i| i as usize).collect();
                    let mut query = q[t * 4096..][..4096].to_vec();
                    let mut want = vec![0.; 4096];
                    keys.rotate(&mut query, false);
                    kv::Cache::flash_decode(&keys, &values, &list, &query, &mut want);
                    values.rotate(&mut want, true);
                    let diff: f32 = got[t * 4096..][..4096].iter().zip(&want).map(|(a, b)| (a - b).powi(2)).sum();
                    let rel = (diff / super::dot(&want, &want)).sqrt();
                    assert!(rel < 4e-3, "{kv}, {nt} queries over {some} keys, query {t}: relative RMS {rel}");
                }
            }
        }
    }
}
