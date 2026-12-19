//! Keep Nano's recurrent state on CUDA or Vulkan when every projection of the layer is resident.
//! Only the normalized input and projected output cross PCIe per layer.
use super::*;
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
    current: Buf,
    next: Buf,
    weights: Buf,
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

impl Resident {
    fn new(be: &dyn Backend, d: &Delta) -> Result<Self> {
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
            current,
            next,
            weights,
        })
    }
    fn restore(&self, be: &dyn Backend, state: &mut [f32], history: &mut [f32]) -> Result<()> {
        let raw = be.get::<f32>(&self.current, 0, STATE + HISTORY)?;
        transpose(&raw[..STATE], state, false);
        history.copy_from_slice(&raw[STATE..]);
        Ok(())
    }
    fn forward(&mut self, dev: &dev::Dev, ms: [Mat; 7], x: &[f32]) -> Result<Vec<f32>> {
        let part = &dev.parts[0];
        let be = &*part.be;
        let n = x.len() / D;
        let sizes = [D, C, C, H * V, H, 3 * H, H * V, D].map(|w| 4 * n * w);
        let (b, o) = dev::sections(part, &sizes).context("Nano GPU scratch")?;
        let at = |i: usize| b.addr() + o[i] as u64;
        let weight = |i: usize| self.weights.addr() + 4 * i as u64;
        be.put(x, &b, 0)?;
        for (i, &m) in ms[..6].iter().enumerate() {
            let (addr, stride) = match i {
                0 => (at(1), C),
                1 => (at(1) + (4 * H * K) as u64, C),
                2 => (at(1) + (4 * 4 * H * K) as u64, C),
                _ => (at(i), m.rows),
            };
            dev::project(be, dev.tensor(m.gpu.unwrap()), n, at(0), D, addr, stride)?;
        }
        // The convolution mutates its history in place. Copy only those three rows.
        be.dtod(&self.current, 4 * STATE, &self.next, 4 * STATE, 4 * HISTORY)?;
        be.conv_seq(
            at(1),
            self.next.addr() + (4 * STATE) as u64,
            weight(0),
            at(2),
            C,
            4,
            n,
            0,
            0,
        )?;
        be.l2_norm(at(2), K, 4 * H, C, n * 4 * H, 1e-6)?;
        be.nemo_delta(
            at(2),
            self.current.addr(),
            self.next.addr(),
            at(4),
            at(5),
            weight(DT),
            weight(A),
            at(3),
            weight(NORM),
            at(6),
            n,
        )?;
        dev::project(
            be,
            dev.tensor(ms[6].gpu.unwrap()),
            n,
            at(6),
            H * V,
            at(7),
            D,
        )?;
        let y = be.get(&b, o[7] / 4, n * D)?;
        std::mem::swap(&mut self.current, &mut self.next);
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
        let part = &dev.parts[0];
        let be = &*part.be;
        let sizes = [C, C, H * V, H, 3 * H, H * V].map(|w| 4 * n * w);
        let (b, o) = dev::sections(part, &sizes).context("Nano GPU scratch")?;
        let at = |i: usize| b.addr() + o[i] as u64;
        let weight = |i: usize| self.weights.addr() + 4 * i as u64;
        for (i, &m) in ms[..6].iter().enumerate() {
            let (addr, stride) = match i {
                0 => (at(0), C),
                1 => (at(0) + (4 * H * K) as u64, C),
                2 => (at(0) + (4 * 4 * H * K) as u64, C),
                _ => (at(i - 1), m.rows),
            };
            dev::project(be, dev.tensor(m.gpu.unwrap()), n, x_addr, D, addr, stride)?;
        }
        be.dtod(&self.current, 4 * STATE, &self.next, 4 * STATE, 4 * HISTORY)?;
        be.conv_seq(
            at(0),
            self.next.addr() + (4 * STATE) as u64,
            weight(0),
            at(1),
            C,
            4,
            n,
            0,
            0,
        )?;
        be.l2_norm(at(1), K, 4 * H, C, n * 4 * H, 1e-6)?;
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
        std::mem::swap(&mut self.current, &mut self.next);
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
        anyhow::ensure!(
            ms.iter().all(|m| m.gpu.is_some() && dev.on_first(m)),
            "delta weights not on GPU 0"
        );
        let be = &*dev.parts[0].be;
        if self.resident.is_none() {
            self.resident = Some(Resident::new(be, self)?);
        }
        self.resident
            .as_mut()
            .unwrap()
            .forward_dev(dev, ms, x_addr, y_addr, n)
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
        let be = &*dev.parts[0].be;
        if !matches!(be.name(), "cuda" | "vulkan") || !ms.iter().all(|m| dev.on_first(m)) {
            return None;
        }
        if self.resident.is_none() {
            self.resident = Resident::new(be, self).ok();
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
#[ignore = "run alone with STRATA_DS_GPU=1 and CUDA or Vulkan"]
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
        resident: None,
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
#[ignore = "set STRATA_NEMO_MODEL and STRATA_DS_GPU=1 with CUDA or Vulkan"]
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
    k: Buf,
    v: Buf,
    len: usize,
    capacity: usize,
}

impl Attention<'_> {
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
            self.prefix = None;
            return None;
        }
        let ms = [qkv[0], qkv[1], qkv[2], self.ik, out];
        if ms.iter().any(|m| m.gpu.is_none()) || self.prefix.as_ref().map_or(0, |p| p.len) != base {
            return None;
        }
        let dev = dev::get()?.lock().unwrap();
        let part = &dev.parts[0];
        let be = &*part.be;
        if !matches!(be.name(), "cuda" | "vulkan") || !ms.iter().all(|m| dev.on_first(m)) {
            return None;
        }
        if self.prefix.is_none() {
            // The preview selects at most 2048 positions. Bound allocations even for a malformed header.
            let capacity = top.min(2048);
            self.prefix = Some(Prefix {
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
        anyhow::ensure!(
            ms.iter().all(|m| m.gpu.is_some() && dev.on_first(m))
                && self.prefix.as_ref().map_or(0, |p| p.len) == base,
            "attention weights or prefix mismatch"
        );
        let part = &dev.parts[0];
        let be = &*part.be;
        if self.prefix.is_none() {
            let capacity = top.min(2048);
            self.prefix = Some(Prefix {
                k: be.alloc(2 * be.kv_words(capacity * 256, 256))?,
                v: be.alloc(2 * be.kv_words_v(capacity * 256, 256))?,
                len: 0,
                capacity,
            });
        }
        let prefix = self.prefix.as_mut().unwrap();
        anyhow::ensure!(base + n <= prefix.capacity, "prefix capacity exceeded");
        let partial = if n == 1 {
            16 * crate::backend::ATT_SPLITS * 258
        } else {
            0
        };
        let sizes = [n * 4096, n * 4096, 2, partial].map(|v| v * 4);
        let (b, o) = dev::sections(part, &sizes).context("attn dev scratch")?;
        let at = |i: usize| b.addr() + o[i] as u64;
        let k_addr = kvi_addr;
        let v_addr = kvi_addr + (4 * n * 256) as u64;
        let ik_addr = kvi_addr + (4 * n * 512) as u64;
        be.put(&[base as i32, 0], &b, o[2] / 4)?;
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
        be.kv_store(k_addr, v_addr, k, v, 256, n, at(2), 256)?;
        if n == 1 {
            be.attn_decode(at(0), k, v, 0, at(1), at(3), at(2), 16, 1, 256, 1. / 16., 1)?;
        } else {
            be.attn_prefill(at(0), k, v, 0, at(1), at(2), n, 16, 1, 256, 1. / 16.)?;
        }
        dev::project(be, dev.tensor(out.gpu.unwrap()), n, at(1), 4096, y_addr, D)?;
        Ok(())
    }

    pub(super) fn finish_kvi(&mut self, be: &dyn Backend, kvi: &Buf, n: usize) -> Result<()> {
        let mut data = be.get::<f32>(kvi, 0, n * (512 + K))?;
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
        Ok(())
    }
}

#[test]
#[ignore = "set STRATA_NEMO_MODEL and STRATA_DS_GPU=1 with CUDA or Vulkan"]
fn checkpoint_attention_prefix_matches_host() -> Result<()> {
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
    a.keys.clear();
    a.values.clear();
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
        let part = &dev.parts[0];
        let be = &*part.be;
        if !matches!(be.name(), "cuda" | "vulkan")
            || !dev.on_first(&self.up)
            || !dev.on_first(&self.down)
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
        anyhow::ensure!(
            dev.on_first(&self.up) && dev.on_first(&self.down),
            "ffn not on GPU 0"
        );
        let part = &dev.parts[0];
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
}

/// Keeps the 3-stream hyper-connection state `s` and working activations resident on GPU 0 (CUDA)
/// across all 40 layers, eliminating intermediate PCIe transfers and allowing async GPU `main_branch`
/// execution while all 16 CPU cores run routed experts.
pub(super) struct GpuPipe {
    hc: Buf,
    layers: Vec<LayerHc>,
    head: HcReadOff,
    cap: usize,
    s: Buf,
    x: Buf,
    u: Buf,
    y: Buf,
    shared: Buf,
    routed: Buf,
    io: Buf,
    pub(super) kvi: Buf,
    exp_stage: Buf,
    exp_stage_slot: usize,
    exp_work: Buf,
    exp_meta: Buf,
}

/// One expert assigned to the GPU for a prompt chunk.
pub(super) struct GpuExpertJob<'a> {
    pub(super) pairs: Vec<(usize, usize, f32)>,
    pub(super) resident: Option<(u32, u32)>,
    pub(super) up_data: &'a [u8],
    pub(super) down_data: &'a [u8],
}

impl GpuPipe {
    pub(super) fn try_new(layers: &[Layer], head: &Read) -> Option<Self> {
        if std::env::var("STRATA_NEMO_GPU_PIPE").as_deref() == Ok("0") {
            return None;
        }
        let dev = dev::get()?.lock().unwrap();
        let part = dev.parts.first()?;
        if part.be.name() != "cuda" {
            return None;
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
            lhc.push(LayerHc { attn, ffn, moe });
        }
        let head_off = push_read(&mut flat, head);
        let hc = part.be.alloc(4 * flat.len()).ok()?;
        part.be.put(&flat, &hc, 0).ok()?;
        let empty = Buf::new(0, 0, ());
        Some(Self {
            hc,
            layers: lhc,
            head: head_off,
            cap: 0,
            s: empty.clone(),
            x: empty.clone(),
            u: empty.clone(),
            y: empty.clone(),
            shared: empty.clone(),
            routed: empty.clone(),
            io: empty.clone(),
            kvi: empty.clone(),
            exp_stage: empty.clone(),
            exp_stage_slot: 0,
            exp_work: empty.clone(),
            exp_meta: empty,
        })
    }

    pub(super) fn layer_eligible(&self, dev: &dev::Dev, l: &Layer, n: usize, top: usize) -> bool {
        let on0 = |m: &Mat| m.gpu.is_some() && dev.on_first(m);
        if !l.qkv.iter().all(on0) || !on0(&l.output) {
            return false;
        }
        match &l.mixer {
            Mixer::Delta(d) => {
                if d.disabled || !on0(&d.gate) || !on0(&d.alpha) || !on0(&d.beta) {
                    return false;
                }
            }
            Mixer::Attention(a) => {
                let base = a.index.len() / K;
                if base + n > top
                    || matches!(a.keys, kv::Cache::Turbo(_))
                    || matches!(a.values, kv::Cache::Turbo(_))
                    || !on0(&a.ik)
                    || a.prefix.as_ref().map_or(0, |p| p.len) != base
                {
                    return false;
                }
            }
        }
        if let Some(f) = &l.ffn {
            if !on0(&f.up) || !on0(&f.down) {
                return false;
            }
            if let Some(m) = &f.moe
                && (!on0(&m.router) || !on0(&m.compress) || !on0(&m.expand))
            {
                return false;
            }
        }
        true
    }

    pub(super) fn ensure(&mut self, dev: &dev::Dev, n: usize, n_expert: usize) -> Result<()> {
        let part = &dev.parts[0];
        let be = &*part.be;
        // Pre-size part.scr to the largest per-layer temporary (Delta) so async launches never reallocate it.
        let max_scr = [C, C, H * V, H, 3 * H, H * V].map(|w| 4 * n * w);
        dev::sections(part, &max_scr).context("pre-size GPU scratch")?;
        if n <= self.cap {
            return Ok(());
        }
        self.s = be.alloc(4 * n * D * 3)?;
        self.x = be.alloc(4 * n * D)?;
        self.u = be.alloc(4 * n * D)?;
        self.y = be.alloc(4 * n * D)?;
        self.shared = be.alloc(4 * n * D)?;
        self.routed = be.alloc(4 * n * D)?;
        self.io = be.alloc(4 * n * (n_expert + LAT))?;
        self.kvi = be.alloc(4 * n * (512 + K))?;
        self.cap = n;
        Ok(())
    }

    fn hc_addr(&self, off: usize) -> u64 {
        self.hc.addr() + (4 * off) as u64
    }

    pub(super) fn init_streams(&self, be: &dyn Backend, emb_flat: &[f32], n: usize) -> Result<()> {
        be.put(emb_flat, &self.x, 0)?;
        be.nemo_hc_init(self.x.addr(), self.s.addr(), n * D)
    }

    pub(super) fn prep_moe(
        &self,
        dev: &dev::Dev,
        il: usize,
        m: &Moe,
        n: usize,
        n_expert: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let be = &*dev.parts[0].be;
        let hc = self.layers[il];
        let moe_r = hc.moe.unwrap();
        be.nemo_hc_read(
            self.s.addr(),
            self.hc_addr(moe_r.w),
            self.hc_addr(moe_r.norm),
            self.u.addr(),
            n,
            D,
        )?;
        let logits_addr = self.io.addr();
        let latent_addr = self.io.addr() + (4 * n * n_expert) as u64;
        dev::project(
            be,
            dev.tensor(m.router.gpu.unwrap()),
            n,
            self.u.addr(),
            D,
            logits_addr,
            n_expert,
        )?;
        dev::project(
            be,
            dev.tensor(m.compress.gpu.unwrap()),
            n,
            self.u.addr(),
            D,
            latent_addr,
            LAT,
        )?;
        let mut both = be.get::<f32>(&self.io, 0, n * (n_expert + LAT))?;
        let latent = both.split_off(n * n_expert);
        Ok((both, latent))
    }

    /// Enqueue mixer + residual + FFN on GPU asynchronously (zero sync, zero PCIe).
    /// Returns true if an Attention layer wrote `kvi` and needs `finish_kvi` readback.
    pub(super) fn enqueue_main(
        &self,
        dev: &dev::Dev,
        il: usize,
        l: &mut Layer,
        n: usize,
        top: usize,
        apply_ffn_res: bool,
    ) -> Result<bool> {
        let be = &*dev.parts[0].be;
        let hc = self.layers[il];
        be.nemo_hc_read(
            self.s.addr(),
            self.hc_addr(hc.attn.read.w),
            self.hc_addr(hc.attn.read.norm),
            self.x.addr(),
            n,
            D,
        )?;
        let is_attn = match &mut l.mixer {
            Mixer::Delta(d) => {
                d.gpu_dev(dev, l.qkv, l.output, self.x.addr(), self.y.addr(), n)?;
                false
            }
            Mixer::Attention(a) => {
                a.gpu_dev(
                    dev,
                    l.qkv,
                    l.output,
                    self.x.addr(),
                    self.y.addr(),
                    self.kvi.addr(),
                    n,
                    top,
                )?;
                true
            }
        };
        be.nemo_hc_add(
            self.s.addr(),
            self.y.addr(),
            0,
            self.hc_addr(hc.attn.mix),
            self.hc_addr(hc.attn.write),
            n * D,
        )?;
        if let (Some(f), Some(fhc)) = (&l.ffn, hc.ffn) {
            be.nemo_hc_read(
                self.s.addr(),
                self.hc_addr(fhc.read.w),
                self.hc_addr(fhc.read.norm),
                self.u.addr(),
                n,
                D,
            )?;
            f.gpu_dev(dev, self.u.addr(), self.shared.addr(), n)?;
            if apply_ffn_res {
                be.nemo_hc_add(
                    self.s.addr(),
                    self.shared.addr(),
                    0,
                    self.hc_addr(fhc.mix),
                    self.hc_addr(fhc.write),
                    n * D,
                )?;
            }
        }
        Ok(is_attn)
    }

    pub(super) fn finish_attn_kvi(&self, be: &dyn Backend, l: &mut Layer, n: usize) -> Result<()> {
        if let Mixer::Attention(a) = &mut l.mixer {
            a.finish_kvi(be, &self.kvi, n)?;
        }
        Ok(())
    }

    pub(super) fn finish_moe(
        &self,
        dev: &dev::Dev,
        il: usize,
        m: &Moe,
        routed_latent: &[f32],
        n: usize,
    ) -> Result<()> {
        let be = &*dev.parts[0].be;
        let fhc = self.layers[il].ffn.unwrap();
        be.put(routed_latent, &self.io, 0)?;
        dev::project(
            be,
            dev.tensor(m.expand.gpu.unwrap()),
            n,
            self.io.addr(),
            LAT,
            self.routed.addr(),
            D,
        )?;
        be.nemo_hc_add(
            self.s.addr(),
            self.shared.addr(),
            self.routed.addr(),
            self.hc_addr(fhc.mix),
            self.hc_addr(fhc.write),
            n * D,
        )
    }

    pub(super) fn finish_last(&self, dev: &dev::Dev, n: usize) -> Result<Vec<f32>> {
        let be = &*dev.parts[0].be;
        let last_s = self.s.addr() + (4 * (n - 1) * D * 3) as u64;
        be.nemo_hc_read(
            last_s,
            self.hc_addr(self.head.w),
            self.hc_addr(self.head.norm),
            self.x.addr(),
            1,
            D,
        )?;
        be.get::<f32>(&self.x, 0, D)
    }

    /// Run a subset of MXFP4 routed experts for a prompt chunk on GPU 0, reading `latent` already
    /// present in `self.io` (zero activation H2D!). Resident experts run directly from VRAM;
    /// non-resident heavy experts stream through three staging slots overlapped via `be.beside`.
    /// Returns per-token weighted sum `[n * LAT]` of the GPU experts.
    pub(super) fn run_experts_chunk(
        &mut self,
        dev: &dev::Dev,
        jobs: &[GpuExpertJob<'_>],
        n: usize,
        n_expert: usize,
        k: usize,
    ) -> Result<Vec<f32>> {
        use crate::backend::GEMM_BM;
        use crate::quant::GgmlType;
        if jobs.is_empty() {
            return Ok(vec![0.; n * LAT]);
        }
        let be = &*dev.parts[0].be;
        let latent_addr = self.io.addr() + (4 * n * n_expert) as u64;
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
            // 3 slots of 16 MiB (each holds 4 MXFP4 experts = 13.4 MiB) -> 48 MiB total.
            const SLOT_BYTES: usize = 16 << 20;
            if self.exp_stage.len() < 3 * SLOT_BYTES {
                self.exp_stage = be.alloc(3 * SLOT_BYTES)?;
                self.exp_stage_slot = SLOT_BYTES;
            }
            let slot = self.exp_stage_slot;
            let sb = self.exp_stage.addr();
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
        let mut base_p = vec![0usize; jobs.len()];
        let max_act = if groups.is_empty() {
            np
        } else {
            let mut m = pair_at[groups[0].0];
            for &(a, b) in &groups {
                let p0 = pair_at[a];
                for slot in &mut base_p[a..b] {
                    *slot = p0;
                }
                m = m.max(pair_at[b] - p0);
            }
            m
        };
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
        if self.exp_meta.len() < 4 * meta_words {
            self.exp_meta = be.alloc(4 * meta_words.next_multiple_of(1024))?;
        }
        be.put(&tiles, &self.exp_meta, 0)?;
        be.put(&xrow, &self.exp_meta, ints)?;
        be.put(&wts, &self.exp_meta, ints + np)?;
        be.put(&inv, &self.exp_meta, ints + np + n * k)?;

        // Workspace: [sum (n*LAT) | act (max_act*FF) | down (np*LAT)].
        let work_floats = n * LAT + max_act * FF + np * LAT;
        if self.exp_work.len() < 4 * work_floats {
            self.exp_work = be.alloc(4 * work_floats.next_multiple_of(1024))?;
        }
        be.memset(&Buf::new(self.exp_work.addr(), 4 * n * LAT, ()))?;
        let ia = |w: usize| self.exp_meta.addr() + (4 * w) as u64;
        let ya = |f: usize| self.exp_work.addr() + (4 * f) as u64;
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
                GgmlType::MXFP4,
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
                GgmlType::MXFP4,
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

        if groups.is_empty() {
            run_range(0, jobs.len())?;
        } else {
            let ng = groups.len();
            let sb = &self.exp_stage;
            for st in 0..ng + 2 {
                be.beside(&mut || {
                    if st == 1 {
                        run_range(0, groups[0].0)?;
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
            self.exp_work.addr(),
            ya(down_off),
            ia(ints + np),
            ia(ints + np + n * k),
            k,
            0,
            0,
            LAT,
            n,
        )?;
        be.get::<f32>(&self.exp_work, 0, n * LAT)
    }

    /// Run resident MXFP4 experts for a single decode token (`n == 1`) directly on GPU 0,
    /// reading `latent` already in `self.io` (zero weight copy, zero activation H2D!).
    pub(super) fn run_experts_decode(
        &mut self,
        dev: &dev::Dev,
        resident: &[(u32, u32)],
        n_expert: usize,
    ) -> Result<Vec<f32>> {
        if resident.is_empty() {
            return Ok(Vec::new());
        }
        let be = &*dev.parts[0].be;
        let k = resident.len();
        let latent_addr = self.io.addr() + (4 * n_expert) as u64;
        let need = k * (FF + LAT);
        if self.exp_work.len() < 4 * need {
            self.exp_work = be.alloc(4 * need.next_multiple_of(1024))?;
        }
        let act = self.exp_work.addr();
        let down = act + (4 * k * FF) as u64;
        for (i, &(ug, _)) in resident.iter().enumerate() {
            be.gemv(dev.tensor(ug), latent_addr, act + (4 * i * FF) as u64)?;
        }
        be.nemo_act(act, k * FF)?;
        for (i, &(_, dg)) in resident.iter().enumerate() {
            be.gemv(
                dev.tensor(dg),
                act + (4 * i * FF) as u64,
                down + (4 * i * LAT) as u64,
            )?;
        }
        be.get::<f32>(&self.exp_work, k * FF, k * LAT)
    }
}

#[test]
#[ignore = "run alone with STRATA_DS_GPU=1 and CUDA"]
fn cuda_mxfp4_gemv_and_gemm_match_cpu() -> Result<()> {
    use crate::quant::GgmlType;
    let dev_mtx = dev::get().context("GPU unavailable")?;
    let mut dev = dev_mtx.lock().unwrap();
    anyhow::ensure!(dev.parts[0].be.name() == "cuda", "CUDA only");
    let (nrows, cols) = (256, 768);
    let stride = GgmlType::MXFP4.row_bytes(cols as u64);
    let mut w: Vec<u8> = (0..nrows * stride)
        .map(|i| (i * 37 + i / 5) as u8)
        .collect();
    for (i, b) in w.chunks_exact_mut(17).enumerate() {
        b[0] = [118, 121, 123, 125, 119, 122][i % 6];
    }
    let id = dev
        .upload_on(0, &w, GgmlType::MXFP4, nrows, cols, 1.0)
        .context("MXFP4 upload")?;
    let m_gpu = Mat {
        data: &w,
        ty: GgmlType::MXFP4,
        rows: nrows,
        cols,
        scale: 1.0,
        cpu: false,
        gpu: Some(id),
    };
    let m_cpu = Mat { gpu: None, ..m_gpu };
    drop(dev);
    for n in [1, 3, 16, 48] {
        let x: Vec<f32> = (0..n * cols)
            .map(|i| ((i * 19 % 97) as f32 - 48.0) / 30.0)
            .collect();
        let got = rows(&m_gpu, &x);
        let want = rows(&m_cpu, &x);
        let err: f32 = got.iter().zip(&want).map(|(a, b)| (a - b).powi(2)).sum();
        let norm: f32 = want.iter().map(|a| a * a).sum();
        let rel = (err / norm.max(1e-12)).sqrt();
        eprintln!("CUDA MXFP4 n={n}: rel RMS = {rel:.6}");
        ensure!(rel < 0.015, "CUDA MXFP4 mismatch at n={n}: {rel}");
    }
    Ok(())
}

#[test]
#[ignore = "set STRATA_NEMO_MODEL and STRATA_DS_GPU=1 with CUDA or Vulkan"]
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
