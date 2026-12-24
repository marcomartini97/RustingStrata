//! Quantised matrix view over the GGUF mmap with an f32 matvec (slow reference path).
use crate::files::gguf::{Gguf, TensorInfo};
use crate::quant::{GgmlType, dequant_row};
use rayon::prelude::*;
use std::sync::{LazyLock, Mutex};

/// A cached, append-only set of f16 or Turbo4 key rows. A sliding window may
/// overwrite up to two contiguous runs in the already uploaded prefix.
pub(crate) struct KeyRows<'a> {
    pub key: usize,
    pub sent: usize,
    pub data: &'a [u16],
    pub turbo4: bool,
    pub overwritten: [std::ops::Range<usize>; 2],
}

impl<'a> KeyRows<'a> {
    fn append(key: usize, sent: usize, data: &'a [u16]) -> Self {
        Self { key, sent, data, turbo4: false, overwritten: [0..0, 0..0] }
    }

    fn logical_len(&self, w: usize, vd: usize) -> Option<usize> {
        if w < vd || (self.turbo4 && !vd.is_multiple_of(128)) { return None; }
        let stride = key_words(w, vd, self.turbo4);
        if stride == 0 || !self.data.len().is_multiple_of(stride) { return None; }
        (self.data.len() / stride).checked_mul(w)
    }
}

/// Stored u16 words per latent vector. Turbo4 needs 32 words of codes and
/// one corrected norm per group. A separate sink row holds one f16 per head.
pub(crate) fn key_words(w: usize, vd: usize, turbo4: bool) -> usize {
    if turbo4 { (vd / 128 * 33).max(w - vd) } else { w }
}

/// Traffic of the selected routed matrices. Count each logical lookup
/// once, independent of profiling, retries and the number of GPU streams.
#[derive(Clone, Copy, Debug, Default)]
pub struct ExpertTraffic {
    pub hits: u64,
    pub misses: u64,
    pub swaps: u64,
    pub bytes: u64,
    pub cpu_bytes: u64,
    pub upload_bytes: u64,
    /// Host requests fully resident at lookup, or missing at least one
    /// page. Unmeasured requests are in neither counter.
    pub ram_hits: u64,
    pub cold: u64,
}

impl std::ops::AddAssign for ExpertTraffic {
    fn add_assign(&mut self, rhs: Self) {
        self.hits += rhs.hits;
        self.misses += rhs.misses;
        self.swaps += rhs.swaps;
        self.bytes += rhs.bytes;
        self.cpu_bytes += rhs.cpu_bytes;
        self.upload_bytes += rhs.upload_bytes;
        self.ram_hits += rhs.ram_hits;
        self.cold += rhs.cold;
    }
}

pub fn take_ds_traffic() -> ExpertTraffic {
    dev::get().map(|d| std::mem::take(&mut d.lock().unwrap().traffic)).unwrap_or_default()
}

pub fn device_ids() -> Vec<usize> {
    dev::get().map(|d| d.lock().unwrap().parts.iter().map(|p| p.device).collect()).unwrap_or_default()
}

/// Optional GPU offload of the non-expert matvecs. Weights stay resident in VRAM; the activation is
/// copied up and the result down per call, so everything else in the forward stays the CPU reference code.
/// --backend (cuda or vulkan; unset: CUDA if it loads, else Vulkan) and --device (such as 0,1) pick the GPUs; with several,
/// the weights fill them in order and the expert budget is divided in proportion to free VRAM.
pub(crate) mod dev;
/// Matvecs of several matrices on one activation (xs = 0) or on consecutive slices x[i*xs..] (xs > 0); outputs concatenated.
/// One GPU round trip when the matrices share a GPU (staged experts included). Otherwise each runs on its own, as
/// `Mat::matvec`.
pub fn matvec_many(ms: &[Mat], x: &[f32], xs: usize) -> Vec<f32> {
    if let Some(y) = matvec_many_opt(ms, x, xs) { return y; }
    if xs > 0 && ms.len() > 1 {
        let slices: Vec<&[f32]> = (0..ms.len()).map(|i| &x[i * xs..i * xs + ms[i].cols]).collect();
        if let Some(y) = matvec_many_cpu(ms, &slices) { return y; }
    }
    let mut y = vec![0f32; ms.iter().map(|m| m.rows).sum()];
    if xs == 0 && ms.len() > 1 && !crate::settings::get().testing.exact {
        let mut int_ms: Vec<(usize, usize, Mat, usize, fn(&[u8], &[crate::cpu::moe::Q8K]) -> f32)> = Vec::new();
        let mut other: Vec<(usize, Mat)> = Vec::new();
        let (mut off, mut int_total) = (0, 0);
        for &m in ms {
            if m.gpu.is_none() && m.cols == x.len() && (m.cpu || m.rows >= 512) && m.cols % m.ty.block_elems() == 0
                && let Some(dot) = crate::cpu::moe::int_dot(m.ty)
            {
                let rb = m.ty.row_bytes(m.cols as u64);
                int_ms.push((int_total, off, m, rb, dot));
                int_total += m.rows;
            } else {
                other.push((off, m));
            }
            off += m.rows;
        }
        if int_ms.len() > 1 {
            let xq = crate::cpu::moe::quantize_q8k(x);
            let mut tmp = vec![0f32; int_total];
            tmp.par_chunks_mut(32).enumerate().for_each(|(c, ys)| {
                for (k, o) in ys.iter_mut().enumerate() {
                    let r = c * 32 + k;
                    let i = int_ms.partition_point(|(s, ..)| *s <= r) - 1;
                    let (s, _, m, rb, dot) = int_ms[i];
                    *o = dot(&m.data[(r - s) * rb..(r - s + 1) * rb], &xq) * m.scale;
                }
            });
            for (s, dst_off, m, ..) in &int_ms {
                y[*dst_off..*dst_off + m.rows].copy_from_slice(&tmp[*s..*s + m.rows]);
            }
            for (dst_off, m) in other {
                m.matvec(x, &mut y[dst_off..dst_off + m.rows]);
            }
            return y;
        }
    }
    let mut off = 0;
    for (i, m) in ms.iter().enumerate() {
        m.matvec(&x[i * xs..i * xs + m.cols], &mut y[off..off + m.rows]);
        off += m.rows;
    }
    y
}

/// Host integer dot of several matrices sharing ONE activation `x`, in a single `quantize_q8k` + single Rayon pass.
/// Supports mixed `GgmlType`s across `ms` as long as every matrix is host-only and has an integer dot kernel.
pub fn matvec_many_cpu_shared(ms: &[Mat], x: &[f32]) -> Option<Vec<f32>> {
    matvec_int_jobs(ms, &[x], true)
}

/// Host integer dot of several matrices, one activation each, in a single Rayon pass: the rows of all matrices, in
/// order. Supports mixed `GgmlType`s. None when a matrix is on the GPU or `Mat::matvec` would not take the integer dot.
pub fn matvec_many_cpu(ms: &[Mat], xs: &[&[f32]]) -> Option<Vec<f32>> {
    if ms.len() != xs.len() { return None; }
    matvec_int_jobs(ms, xs, false)
}

fn matvec_int_jobs(ms: &[Mat], xs: &[&[f32]], shared: bool) -> Option<Vec<f32>> {
    if ms.is_empty() || crate::settings::get().testing.exact { return None; }
    if ms.iter().all(|m| m.ty == GgmlType::EXL3 && m.gpu.is_none()) {
        // Zero-copy EXL3 batch path: group identical expert matrices so prefill unpacks each tile once across tokens!
        let total: usize = ms.iter().map(|m| m.rows).sum();
        let mut out = vec![0.0f32; total];
        let mut offs = Vec::with_capacity(ms.len());
        let mut cur = 0usize;
        for m in ms {
            offs.push(cur);
            cur += m.rows;
        }
        let mut groups: std::collections::BTreeMap<(usize, usize), Vec<usize>> = std::collections::BTreeMap::new();
        for (i, m) in ms.iter().enumerate() {
            groups.entry((m.data.as_ptr() as usize, m.data.len())).or_default().push(i);
        }
        let group_results: Vec<(Vec<usize>, Vec<f32>)> = groups
            .into_values()
            .collect::<Vec<_>>()
            .into_par_iter()
            .map(|idxs| {
                let m = &ms[idxs[0]];
                let spec = crate::files::gguf::exl3_slice(m.data).expect("EXL3 slice descriptor missing");
                let mut x_cat = Vec::with_capacity(idxs.len() * m.cols);
                for &idx in &idxs {
                    let inp = if shared { 0 } else { idx };
                    x_cat.extend_from_slice(xs[inp]);
                }
                let mut y_cat = vec![0.0f32; idxs.len() * m.rows];
                crate::quant::exl3::matmul(spec, m.data, m.cols, m.rows, &x_cat, idxs.len(), &mut y_cat, m.scale);
                (idxs, y_cat)
            })
            .collect();
        for (idxs, y_cat) in group_results {
            let rows = ms[idxs[0]].rows;
            for (k, idx) in idxs.into_iter().enumerate() {
                let o = offs[idx];
                out[o..o + rows].copy_from_slice(&y_cat[k * rows..(k + 1) * rows]);
            }
        }
        return Some(out);
    }
    let mut jobs = Vec::with_capacity(ms.len());
    let mut off = 0;
    for (i, m) in ms.iter().enumerate() {
        let input = if shared { 0 } else { i };
        if m.gpu.is_some() || m.cols == 0 || m.cols != xs[input].len() || (!m.cpu && m.rows < 512) || m.cols % m.ty.block_elems() != 0 {
            return None;
        }
        let dot = crate::cpu::moe::int_dot(m.ty)?;
        jobs.push((off, m, m.ty.row_bytes(m.cols as u64), dot, input));
        off += m.rows;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    if ms.iter().all(|m| m.ty == GgmlType::MXFP4 && m.cols % 256 == 0) {
        let mjobs: Vec<_> = jobs.iter().map(|&(start, m, _, _, input)| (start, m.data, m.rows, m.cols, m.scale, input)).collect();
        if let Some(y) = crate::cpu::moe::mxfp4::decode_many(&mjobs, xs, off, shared) {
            return Some(y);
        }
    }
    let xq = if shared { vec![crate::cpu::moe::quantize_q8k(xs[0])] }
        else { xs.par_iter().map(|x| crate::cpu::moe::quantize_q8k(x)).collect() };
    let mut y = vec![0f32; off];
    // Locate the matrix once per run. A chunk may span several small
    // matrices or start immediately after any number of zero-length jobs.
    const ROWS: usize = 32;
    y.par_chunks_mut(ROWS).enumerate().for_each(|(c, mut dst)| {
        let mut r = c * ROWS;
        while !dst.is_empty() {
            let i = jobs.partition_point(|(start, ..)| *start <= r) - 1;
            let (start, m, rb, dot, input) = jobs[i];
            let j = r - start;
            let count = dst.len().min(m.rows - j);
            let (run, rest) = dst.split_at_mut(count);
            let q = &xq[input];
            let weights = &m.data[j * rb..(j + count) * rb];
            for (out, w) in run.iter_mut().zip(weights.chunks_exact(rb)) {
                *out = dot(w, q) * m.scale;
            }
            dst = rest;
            r += count;
        }
    });
    Some(y)
}

/// The batched path of `matvec_many`, or None when the matrices cannot share one GPU batch (or batching is off).
pub fn matvec_many_opt(ms: &[Mat], x: &[f32], xs: usize) -> Option<Vec<f32>> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| true) { return None; }
    dev::get().and_then(|d| d.lock().unwrap().batch_mats(ms, x, xs))
}

/// `Dev::situ_experts`, or None where it does not apply.
/// `Dev::situ_chunk` on the open GPU path (None without one).
pub fn situ_chunk(gus: &[Mat], downs: &[Mat], gs: &[f32], pairs: &[Vec<(usize, usize, f32)>], x: &[f32], k: usize, beta: f32, lb: f32) -> Option<Vec<f32>> {
    dev::get().and_then(|d| d.lock().unwrap().situ_chunk(gus, downs, gs, pairs, x, k, beta, lb))
}
/// `Dev::swiglu_chunk` on the open GPU path (None without one).
pub fn swiglu_chunk(gates: &[Mat], ups: &[Mat], downs: &[Mat], pairs: &[Vec<(usize, usize, f32)>], x: &[f32], k: usize, lim: f32) -> Option<Vec<f32>> {
    dev::get().and_then(|d| d.lock().unwrap().swiglu_chunk(gates, ups, downs, pairs, x, k, lim))
}
/// `Dev::relu2_chunk` on the open GPU path (None without one).
pub fn relu2_chunk(ups: &[Mat], downs: &[Mat], pairs: &[Vec<(usize, usize, f32)>], x: &[f32], k: usize, lim: f32) -> Option<Vec<f32>> {
    dev::get().and_then(|d| d.lock().unwrap().relu2_chunk(ups, downs, pairs, x, k, lim))
}
pub fn situ_experts(gus: &[Mat], downs: &[Mat], gs: &[f32], x: &[f32], beta: f32, lb: f32) -> Option<Vec<f32>> {
    dev::get().and_then(|d| d.lock().unwrap().situ_experts(gus, downs, gs, x, beta, lb))
}
pub fn swiglu_experts(gs: &[Mat], us: &[Mat], downs: &[Mat], x: &[f32], nt: usize, lim: f32) -> Option<Vec<f32>> {
    dev::get()?.lock().unwrap().swiglu_experts(gs, us, downs, x, nt, lim)
}
pub fn situ_experts_split(gs: &[Mat], us: &[Mat], downs: &[Mat], x: &[f32], beta: f32, lb: f32) -> Option<Vec<f32>> {
    dev::get().and_then(|d| d.lock().unwrap().situ_experts_split(gs, us, downs, x, beta, lb))
}

/// W x[t] for each row of `xs` (all rows of one matrix). Batches on the GPU when the weight is resident.
pub fn matvec_rows(m: &Mat, xs: &[&[f32]]) -> Vec<f32> {
    // A host matrix does not take the device lock: its rows run while another thread holds the device.
    if let Some(y) = dev::get().filter(|_| m.gpu.is_some()).and_then(|d| d.lock().unwrap().rows(m, xs)) { return y; }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    if m.ty == GgmlType::MXFP4 && m.gpu.is_none() && m.int_dot().is_some()
        && let Some(y) = crate::cpu::moe::mxfp4::rows(m.data, m.rows, m.cols, m.scale, xs) { return y; }
    let (n, mut y) = (xs.len(), vec![0f32; xs.len() * m.rows]);
    if m.ty == GgmlType::EXL3 && n > 1 && (m.gpu.is_none() || dev::get().is_none()) {
        let spec = crate::files::gguf::exl3_slice(m.data).expect("EXL3 matrix missing slice descriptor");
        crate::quant::exl3::matmul(spec, m.data, m.cols, m.rows, &xs.concat(), n, &mut y, m.scale);
        return y;
    }
    // On the CPU each weight row is read once for all the activations: the dots of `matvec`, in another order.
    if let Some(dot) = m.int_dot().filter(|_| n > 1 && (m.gpu.is_none() || dev::get().is_none()) && xs.iter().all(|x| x.len() == m.cols)) {
        let rb = m.ty.row_bytes(m.cols as u64);
        let xq: Vec<_> = xs.par_iter().map(|x| crate::cpu::moe::quantize_q8k(x)).collect();
        let mut by_row = vec![0f32; m.rows * n];
        let dot4 = crate::cpu::moe::int_dot4(m.ty);
        let dot8 = if n >= 8 { crate::cpu::moe::int_dot8(m.ty) } else { None };
        let sc = m.scale;
        // Q6_K, Q3_K and Q2_K: the one-row 4-activation kernels win below 8 activations (measured at 4, DeepSeek-V3 shapes,
        // 12 threads: Q6_K 30.4 against 43.6 ms, Q2_K 16.0 against 22.5 ms).
        let x8 = m.rows % 8 == 0 && match m.ty { GgmlType::Q4K | GgmlType::Q8_0 => true, GgmlType::Q6K | GgmlType::Q3K | GgmlType::Q2K => n >= 8, _ => false };
        by_row.par_chunks_mut(32 * n).enumerate().for_each(|(c, o)| {
            if x8 && crate::cpu::moe::rows_x8(m.ty, &m.data[c * 32 * rb..][..o.len() / n * rb], rb, &xq, sc, o) { return; }
            for (k, o) in o.chunks_exact_mut(n).enumerate() {
                let w = &m.data[(c * 32 + k) * rb..(c * 32 + k + 1) * rb];
                let mut t = 0;
                if let Some(dot8) = dot8 {
                    while t + 8 <= n {
                        let v = dot8(w, std::array::from_fn(|j| xq[t + j].as_slice()));
                        for j in 0..8 { o[t + j] = v[j] * sc; }
                        t += 8;
                    }
                }
                if let Some(dot4) = dot4 {
                    while t + 4 <= n {
                        let v4 = dot4(w, [&xq[t], &xq[t + 1], &xq[t + 2], &xq[t + 3]]);
                        for j in 0..4 { o[t + j] = v4[j] * sc; }
                        t += 4;
                    }
                }
                // Short expert batches frequently end in two or three rows. Decode the
                // IQ grid once and discard the padded lanes.
                if n - t >= 2 && matches!(m.ty, GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ2S)
                    && let Some(dot4) = dot4 {
                    let v = dot4(w, std::array::from_fn(|j| xq[(t + j).min(n - 1)].as_slice()));
                    for j in 0..n - t { o[t + j] = v[j] * sc; }
                } else {
                    for j in t..n { o[j] = dot(w, &xq[j]) * sc; }
                }
            }
        });
        y.par_chunks_mut(m.rows).enumerate().for_each(|(t, y)| {
            for (r, v) in y.iter_mut().enumerate() { *v = by_row[r * n + t]; }
        });
        return y;
    }
    for (i, x) in xs.iter().enumerate() {
        m.matvec(x, &mut y[i * m.rows..(i + 1) * m.rows]);
    }
    y
}

/// `matvec_rows` of several matrices on one chunk of `n` tokens: matrix i reads input set `ms[i].1` of `x` (set after
/// set, a row a token). Outputs concatenated. On the GPU the sets go up once and the outputs come back in one copy.
pub fn matvec_rows_sets(ms: &[(Mat, usize)], x: &[f32], n: usize) -> Vec<f32> {
    if let Some(y) = dev::get().filter(|_| ms.iter().all(|m| m.0.gpu.is_some())).and_then(|d| d.lock().unwrap().rows_sets(ms, x, n, false)) { return y; }
    let w = n * ms[0].0.cols;
    ms.iter().flat_map(|(m, j)| matvec_rows(m, &x[j * w..(j + 1) * w].chunks_exact(m.cols).collect::<Vec<_>>())).collect()
}

/// `matvec_rows` for several matrices: job i runs its matrix on its own `n` rows of `x` (after job i-1's rows);
/// outputs concatenated. On the GPU each run of jobs that fits the scratch buffers is one round trip.
pub fn matvec_rows_many(jobs: &[(Mat, usize)], x: &[f32]) -> Vec<f32> {
    let size = |j: &(Mat, usize)| (j.1 * j.0.cols, j.1 * j.0.rows);
    let mut y = Vec::with_capacity(jobs.iter().map(|j| size(j).1).sum());
    let (mut i, mut at) = (0, 0);
    while i < jobs.len() {
        let (mut j, mut nx, mut ny) = (i + 1, size(&jobs[i]).0, size(&jobs[i]).1);
        while j < jobs.len() && nx + size(&jobs[j]).0 <= dev::SCRATCH && ny + size(&jobs[j]).1 <= dev::SCRATCH {
            nx += size(&jobs[j]).0;
            ny += size(&jobs[j]).1;
            j += 1;
        }
        match dev::get().and_then(|d| d.lock().unwrap().rows_many(&jobs[i..j], &x[at..at + nx])) {
            Some(r) => y.extend(r),
            None => {
                let mut o = at;
                for (m, n) in &jobs[i..j] {
                    y.extend(matvec_rows(m, &x[o..o + n * m.cols].chunks_exact(m.cols).collect::<Vec<_>>()));
                    o += n * m.cols;
                }
            }
        }
        (i, at) = (j, at + nx);
    }
    y
}
/// Expert cache lookups since the last PROF print: [hit, miss].
/// GPU readbacks (each one waits for the queue): the round trips --profile reports.
pub static RELU2_T: [std::sync::atomic::AtomicU64; 3] = [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];
pub static TRIPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn trip() { TRIPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed); }
pub static EX_LOOKUPS: [std::sync::atomic::AtomicU64; 2] = [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];
pub fn gpu_bytes() -> usize { dev::get().map_or(0, |d| d.lock().unwrap().bytes()) }

/// The GPU of `m` (0 when it is on none): where the rest of its layer should run.
pub(crate) fn card(m: &Mat) -> usize { m.gpu.filter(|&i| i != dev::STAGED).map_or(0, dev::gpu_of) }
/// Expert-budget bytes not yet used (0 without a GPU).
pub fn budget_left() -> usize { dev::get().map_or(0, |d| d.lock().unwrap().budget_left()) }
/// Memory of a model that the first GPU copies from directly, for as long as this lives.
pub(crate) struct Locked(Vec<(usize, usize)>);

/// Page-lock whole spans (address, length) of anonymous memory. None when any of them cannot be.
pub(crate) fn lock_host(spans: Vec<(usize, usize)>) -> Option<Locked> {
    let dev = dev::get()?;
    let mut held = Locked(vec![]);
    for (start, len) in spans {
        // SAFETY: the caller's model owns the span and outlives the lock.
        let span = unsafe { std::slice::from_raw_parts(start as *const u8, len) };
        if !dev.lock().unwrap().parts[0].be.pin_host_rw(span).unwrap_or(false) { return None; }
        held.0.push((start, len));
    }
    (!held.0.is_empty()).then_some(held)
}

impl Drop for Locked {
    fn drop(&mut self) {
        let Some(dev) = dev::get() else { return };
        let dev = dev.lock().unwrap_or_else(|e| e.into_inner());
        let _ = dev.parts[0].be.sync();
        for &(start, len) in &self.0 {
            // SAFETY: as in `lock_host`.
            dev.parts[0].be.unpin_host(unsafe { std::slice::from_raw_parts(start as *const u8, len) });
        }
    }
}

/// Page-lock `data` (a range of the mapped model file) for the first GPU's DMA (`Backend::pin_host`), so staged
/// copies from it skip the pinned ring. False without a GPU or when the backend cannot.
pub fn pin_host(data: &[u8]) -> bool {
    dev::get().is_some_and(|d| d.lock().unwrap().parts.first().is_some_and(|p| p.be.pin_host(data).unwrap_or(false)))
}
pub(crate) fn plan_deepseek(groups: &[(usize, usize, Option<usize>)]) {
    if let Some(d) = dev::get() { d.lock().unwrap().plan_deepseek(groups); }
}

/// (backend, resident expert slots, bytes of all uploaded weights) when the GPU path is open.
pub fn dev_info() -> Option<(&'static str, usize, usize)> {
    dev::get().map(|d| d.lock().unwrap().info())
}
/// `Dev::attn_rows` on the open GPU path (None without one).
pub fn attn_rows(d: usize, q: &[f32], k: &[u16], v: &[u16], base: usize, nt: usize, nh: usize, nkv: usize, hd: usize, win: usize) -> Option<Vec<f32>> {
    dev::get().and_then(|g| g.lock().unwrap().attn_rows(d, q, k, v, base, nt, nh, nkv, hd, win))
}
/// `Dev::attn_sel` on GPU `d`. None without a GPU or when the backend has no such kernel.
pub fn attn_sel(d: usize, q: &[f32], k: &[u16], v: &[u16], idx: &[u32], cnt: &[i32], nt: usize, nh: usize, nkv: usize, hd: usize) -> Option<Vec<f32>> {
    dev::get().and_then(|g| g.lock().unwrap().attn_sel(d, q, k, v, idx, cnt, nt, nh, nkv, hd))
}
/// `Dev::gdn_scan` on GPU `d`. None without a GPU.
pub fn gdn_scan(d: usize, qkv: &[f32], beta: &[f32], alpha: &[f32], w: &[f32], dtb: &[f32], a: &[f32], conv: &mut [f32], s: &mut [f32], nk: usize, dk: usize, dv: usize, eps: f32) -> Option<Vec<f32>> {
    dev::get().and_then(|g| g.lock().unwrap().gdn_scan(d, qkv, beta, alpha, w, dtb, a, conv, s, nk, dk, dv, eps))
}
/// `Dev::idx_score` on GPU `d`. None without a GPU or when the backend has no such kernel.
pub fn idx_score(d: usize, key: usize, new: usize, ik: &[f32], q: &[f32], w: &[f32], nh: usize, hd: usize) -> Option<Vec<f32>> {
    dev::get().and_then(|g| g.lock().unwrap().idx_score(d, key, new, ik, q, w, nh, hd))
}
#[allow(clippy::too_many_arguments)]
pub fn gdn_prompt(key: usize, fresh: bool, back: bool, ms: &[Mat; 5], x: &[f32], w: &[f32], dtb: &[f32], a: &[f32], norm: &[f32], conv: &mut [f32], s: &mut [f32], nk: usize, dk: usize, eps: f32) -> Option<Vec<f32>> {
    dev::get()?.lock().unwrap().gdn_prompt(key, fresh, back, ms, x, w, dtb, a, norm, conv, s, nk, dk, eps)
}
pub fn gdn_rollback(key: usize, n: usize) -> bool {
    dev::get().is_some_and(|d| d.lock().unwrap().gdn_rollback(key, n))
}
pub fn gdn_fetch(key: usize, conv: &mut [f32], s: &mut [f32]) -> bool {
    dev::get().is_some_and(|d| d.lock().unwrap().gdn_fetch(key, conv, s))
}
pub fn mla_prompt(key: usize, new: usize, q: &[f32], kc: &[u16], sel: Option<(&[u32], usize)>, cnt: &[i32], kb: &[Mat], vb: &[Mat], hd: usize, scale: f32) -> Option<Vec<f32>> {
    dev::get()?.lock().unwrap().mla_prompt(key, new, q, kc, sel, cnt, kb, vb, hd, scale)
}
/// `Dev::mla_attn_on` on the open GPU path.
pub fn mla_attn_on(d: usize, key: usize, new: usize, q: &[f32], kc: &[u16], sel: Option<(&[u32], usize)>, cnt: &[i32], nh: usize, hd: usize, vd: usize) -> Option<Vec<f32>> {
    mla_cached_on(d, KeyRows::append(key, new, kc), q, sel, cnt, nh, hd, vd)
}
pub(crate) fn mla_cached_on(d: usize, keys: KeyRows<'_>, q: &[f32], sel: Option<(&[u32], usize)>, cnt: &[i32], nh: usize, hd: usize, vd: usize) -> Option<Vec<f32>> {
    dev::get()?.lock().unwrap().mla_attn_on(d, keys, q, sel, cnt, nh, hd, vd)
}
/// `Dev::ds_attn_on` on the open GPU path.
/// The shapes come from the GGUF: launch only when they agree (`chain_ok`), else None and the CPU path runs.
pub fn ds_attn_on(d: usize, key: usize, new: usize, kc: &[u16], idx: &[u32], qr: &[f32], wq_b: &Mat, wo_a: &[Mat], wo_b: &Mat, cs: &[f32], nh: usize, hd: usize, w: usize, vd: usize, scale: f32) -> Option<Vec<f32>> {
    ds_attn_chunk_on(d, KeyRows::append(key, new, kc), idx, &[idx.len() as i32], qr, wq_b, wo_a, wo_b, cs, nh, hd, w, vd, scale)
}

pub(crate) fn ds_attn_chunk_on(d: usize, keys: KeyRows<'_>, idx: &[u32], cnt: &[i32], qr: &[f32], wq_b: &Mat, wo_a: &[Mat], wo_b: &Mat, cs: &[f32], nh: usize, hd: usize, w: usize, vd: usize, scale: f32) -> Option<Vec<f32>> {
    let sh = |m: &Mat| (m.rows, m.cols);
    let nt = cnt.len();
    if nt == 0 || cs.len() % nt != 0 || qr.len() % nt != 0 || idx.len() % nt != 0 ||
        cnt.iter().any(|&v| v < 1 || v as usize > idx.len() / nt) ||
        !chain_ok(nh, hd, w, vd, cs.len() / nt, qr.len() / nt, sh(wq_b), &wo_a.iter().map(sh).collect::<Vec<_>>(), sh(wo_b), keys.logical_len(w, vd)?, idx) { return None; }
    dev::get()?.lock().unwrap().ds_attn_on(d, keys, idx, cnt, qr, wq_b, wo_a, wo_b, cs, nh, w, vd, scale)
}
/// Whether the shapes of `ds_attn_on` are ones its kernels index safely: (rows, cols) of wq_b, each wo_a group and
/// wo_b; `n_rot` rope dims (even, at most `hd`); key rows of `w` = at least `vd` + `nh` halves, `vd` >= `hd`; every
/// `idx` a row of `kc_len` halves.
pub fn chain_ok(nh: usize, hd: usize, w: usize, vd: usize, n_rot: usize, qr: usize, wq_b: (usize, usize), wo_a: &[(usize, usize)],
                wo_b: (usize, usize), kc_len: usize, idx: &[u32]) -> bool {
    let og = wo_a.len();
    if nh == 0 || hd == 0 || og == 0 || n_rot > hd || n_rot % 2 != 0 || hd > vd || vd + nh > w || (nh * hd) % og != 0 { return false; }
    let (gsz, r) = (nh * hd / og, wo_a[0].0);
    wq_b == (nh * hd, qr) && wo_a.iter().all(|&g| g == (r, gsz)) && wo_b.1 == og * r && !idx.is_empty()
        && kc_len % w == 0 && idx.iter().all(|&i| (i as usize) < kc_len / w)
}
/// `Dev::pick`: move the plain weights on to the next GPU unless `len` more bytes fit on the current one (a whole
/// layer before loading it, so its matrices share a GPU).
pub fn dev_pick(len: usize) { if let Some(d) = dev::get() { d.lock().unwrap().pick(len); } }
/// Bytes of the model's matrices on each GPU.
pub fn dev_bytes() -> Vec<usize> { dev::get().map_or(vec![], |d| d.lock().unwrap().parts.iter().map(|p| p.bytes).collect()) }
/// `dev::free`, for a server that changes models.
pub fn dev_free() { dev::free() }
/// `dev::set_margin`: the VRAM each device keeps free beyond the weight budget (`--vram-margin`, in bytes, in
/// `--device` order).
pub fn dev_set_margin(margins: &[usize]) { dev::set_margin(margins) }
/// `dev::set_margin` from a per-device margin list (`--vram-margin`, MB), for every model on the `tensor::mat` path.
pub fn dev_set_margin_mb(margins: &[usize]) { dev::set_margin(&margins.iter().map(|mb| mb << 20).collect::<Vec<_>>()) }
/// The largest per-device `--vram-margin`, for the buffers a forward allocates after the weight budget (Inkling 2's
/// expert pool leaves that much free on GPU 0).
pub fn dev_margin() -> usize { dev::max_margin() }
/// `dev::set_reserve`: VRAM in bytes each device keeps free beyond the weight budget and the margin, for the buffers
/// allocated after the budget fills (K/V, state, prompt scratch). Set before the GPUs open; 0 (the default) leaves
/// the budget as the fraction alone sizes it.
pub fn dev_set_reserve(bytes: usize) { dev::set_reserve(bytes) }
/// The reserve an architecture needs from `--ctx` and its prefill chunk, in bytes: the buffers that the weight budget
/// does not cover (K/V, state, prompt scratch), as a `fixed + per_chunk_token * chunk + per_ctx_token * ctx` form.
/// Gemma 4, Kolibri and Raon have measured constants; the others return 0 until a model is at hand to measure on.
pub fn reserve_for(arch: &str, ctx: usize, chunk: usize) -> usize {
    // Measured as the process's own VRAM (DRM fdinfo) less a full weight budget, on Vulkan, with about a quarter on
    // top. The other architectures have no model to measure on yet and keep 0, which is the
    // fraction's room alone.
    const KIB: usize = 1 << 10;
    const MIB: usize = 1 << 20;
    let (fixed, per_chunk_token, per_ctx_token): (usize, usize, usize) = match arch {
        // 83 MiB at chunk 256, 134 MiB at chunk 1024; the same at 2k, 8k and 16k tokens (K/V lives on the host).
        "gemma4" => (80 * MIB, 80 * KIB, 0),
        "glm5-next" => (0, 0, 0),
        "deepseek41" => (0, 0, 0),
        crate::models::hy4::ARCH => (0, 0, 0),
        // 332 MiB at --ctx 8192, 370 MiB at --ctx 16384, both at its default chunk of 1024. A larger chunk used less
        // VRAM (a step moved to the CPU), so no chunk term is measured: the fixed part covers the default chunk.
        crate::models::kolibri::ARCH => (370 * MIB, 0, 6 * KIB),
        crate::models::gigachat4::ARCH => (0, 0, 0),
        // 104 MiB at chunk 256, 174 MiB at chunk 1024; the same at 2k and 8k tokens.
        crate::models::raon::ARCH => (100 * MIB, 116 * KIB, 0),
        // Inkling 2 keeps its own reserve in `inkling2::forward` (the pool floor); this one stays 0.
        _ => (0, 0, 0),
    };
    fixed + per_chunk_token * chunk + per_ctx_token * ctx
}
/// Backend name, joined device name(s) and summed (used, total) bytes of VRAM across active GPUs, for the server's side panel.
pub fn dev_stats() -> Option<(&'static str, String, Option<(u64, u64)>)> {
    dev::get().map(|d| {
        let g = d.lock().unwrap();
        let name = g.parts[0].be.name();
        let device = g.parts.iter().map(|p| p.be.device()).collect::<Vec<_>>().join(" + ");
        let mut used = 0u64;
        let mut total = 0u64;
        let mut any = false;
        for p in &g.parts {
            if let Ok((f, t)) = p.be.mem_info() {
                used += (t - f) as u64;
                total += t as u64;
                any = true;
            }
        }
        (name, device, any.then_some((used, total)))
    })
}

/// Row-major weight: `rows` rows of `cols` elements (ggml dims[0] = cols, dims[1] = rows).
/// A 3-D expert tensor is addressed with `expert(e)`.
#[derive(Clone, Copy)]
pub struct Mat<'a> {
    pub data: &'a [u8],
    pub ty: GgmlType,
    pub rows: usize,
    pub cols: usize,
    /// Routed-expert tensor: llama.cpp runs these on the CPU (Q8_K activations); the rest runs on CUDA (Q8_1 blocks of 32).
    pub cpu: bool,
    /// Index of the VRAM copy.
    pub gpu: Option<u32>,
    /// Multiplier of every value: the scalar F32 `<stem>.scale` of the file, else 1. A per-expert `.scale` (one value
    /// per expert) is not read here: the forward that owns the experts applies it (`inkling2::forward`).
    pub scale: f32,
    /// Byte stride between consecutive experts for interleaved `.basalt` 3-D expert tensors (0 = contiguous).
    pub expert_stride: usize,
    /// Optional byte offset from an expert's slice start to its FP32 NVFP4 global scale.
    pub nvfp4_scale_off: Option<usize>,
}

impl<'a> Mat<'a> {
    pub fn load(g: &'a Gguf, name: &str) -> anyhow::Result<Self> {
        let mut m = Self::load_host(g, name)?;
        if !m.cpu && crate::files::gguf::is_matrix(&g.tensors[name].dims) && m.cols % 32 == 0 && let Some(d) = dev::get() {
            let mut d = d.lock().unwrap();
            let card = crate::engine::split::card(&mut d, g, name)?;
            m.gpu = d.upload_near(card, m.data, m.ty, m.rows, m.cols, m.scale);
        }
        Ok(m)
    }

    /// A validated dense projection, including GGUF matrices padded with trailing singleton axes.
    pub(crate) fn load_dense_budgeted(g: &'a Gguf, name: &str) -> anyhow::Result<Self> {
        let mut m = Self::load_host(g, name)?;
        if m.cols % 32 == 0 && let Some(d) = dev::get() {
            let mut d = d.lock().unwrap();
            if m.data.len() <= d.budget_left() {
                m.gpu = d.upload(m.data, m.ty, m.rows, m.cols, m.scale);
            }
        }
        Ok(m)
    }

    /// Like `load_dense_budgeted`, pinned to a specific GPU `part` for multi-GPU layer splits.
    pub(crate) fn load_dense_budgeted_on(g: &'a Gguf, name: &str, part: usize) -> anyhow::Result<Self> {
        let mut m = Self::load_host(g, name)?;
        if m.cols % 32 == 0 && let Some(d) = dev::get() {
            let mut d = d.lock().unwrap();
            if part < d.parts.len() && m.data.len() <= d.part_budget_left(part) {
                m.gpu = d.upload_on(part, m.data, m.ty, m.rows, m.cols, m.scale);
            }
        }
        Ok(m)
    }

    /// Load a tensor strictly on the host mmap (never uploaded to VRAM, e.g. `token_embd.weight` read only via `row_into`).
    pub fn load_host(g: &'a Gguf, name: &str) -> anyhow::Result<Self> {
        let t: &TensorInfo = g.tensors.get(name).ok_or_else(|| anyhow::anyhow!("missing tensor {name}"))?;
        let ty = GgmlType::from_u32(t.ty)?;
        let cols = t.dims[0] as usize;
        let rows = t.dims[1..].iter().product::<u64>() as usize;
        let cpu = name.contains("_exps");
        let data = g.bytes(t);
        let scale = name.strip_suffix(".weight").and_then(|stem| g.tensors.get(&format!("{stem}.scale")))
            .filter(|st| st.ty == 0).and_then(|st| g.bytes(st).try_into().ok()).map_or(1.0, f32::from_le_bytes);
        Ok(Mat { data, ty, rows, cols, cpu, gpu: None, scale, expert_stride: t.expert_stride, nvfp4_scale_off: t.nvfp4_scale_off })
    }

    /// Like `load` for a matrix used as `n` row groups (grouped output projection): each group gets its own VRAM copy.
    pub fn load_groups(g: &'a Gguf, name: &str, n: usize) -> anyhow::Result<Self> {
        // From the host: `load` would upload the whole matrix too, a second copy no one reads.
        let mut m = Self::load_host(g, name)?;
        if m.cols % 32 == 0 && let Some(d) = dev::get() {
            let (gr, rb) = (m.rows / n, m.ty.row_bytes(m.cols as u64));
            let mut d = d.lock().unwrap();
            let card = crate::engine::split::card(&mut d, g, name)?;
            let gpu = d.near(card, m.data.len());  // the groups get consecutive ids on one GPU
            let ids: Vec<_> = (0..n).map(|i| d.upload_on(gpu, &m.data[i * gr * rb..(i + 1) * gr * rb], m.ty, gr, m.cols, m.scale)).collect();
            if ids.iter().all(|i| i.is_some()) { m.gpu = ids[0]; }
        }
        Ok(m)
    }

    /// Row group `i` of `n` (see `load_groups`).
    pub fn group(&self, i: usize, n: usize) -> Mat<'a> {
        let rows = self.rows / n;
        let sz = rows * self.ty.row_bytes(self.cols as u64);
        Mat { data: &self.data[i * sz..(i + 1) * sz], rows, gpu: self.gpu.map(|b| b + i as u32), ..*self }
    }

    /// A tensor read from the mapped file only, row by row or on the CPU: never uploaded.
    pub fn host(g: &'a Gguf, name: &str) -> anyhow::Result<Self> {
        let t = g.tensors.get(name).ok_or_else(|| anyhow::anyhow!("missing tensor {name}"))?;
        let rows = t.dims[1..].iter().product::<u64>() as usize;
        Ok(Mat { data: g.bytes(t), ty: GgmlType::from_u32(t.ty)?, rows, cols: t.dims[0] as usize, cpu: false, gpu: None, scale: 1.0, expert_stride: t.expert_stride, nvfp4_scale_off: t.nvfp4_scale_off })
    }

    /// Slice of a [cols, rows, n_expert] tensor for expert e.
    pub fn expert(&self, e: usize, n_expert: usize) -> Mat<'a> {
        self.expert_opt(e, n_expert, true)
    }

    /// `expert` that never overwrites a VRAM slot when `evict` is false: an expert that is not resident and has no
    /// free room comes back host-only, for the CPU.
    pub fn expert_opt(&self, e: usize, n_expert: usize, evict: bool) -> Mat<'a> {
        self.expert_opt_in(e, n_expert, evict, self, 0)
    }

    /// `expert_opt` where the GPU is chosen per `key` (a layer's gate_up tensor) instead of per tensor, so the gate_up
    /// and down experts of a layer share a GPU: `extra` is the bytes of the other tensors of the group.
    pub fn expert_opt_in(&self, e: usize, n_expert: usize, evict: bool, key: &Mat<'a>, extra: usize) -> Mat<'a> {
        let mut m = self.expert_host(e, n_expert);
        let group = (key.data.as_ptr() as usize, key.data.len() + extra);
        m.gpu = dev::get().and_then(|d| d.lock().unwrap().expert_grouped(group, m.data, m.ty, m.rows, m.cols, m.scale, evict));
        m
    }

    /// This matrix copied to the GPU for each use (no VRAM cache slot). Unchanged without a GPU.
    pub fn staged(mut self) -> Self {
        if dev::get().is_some() { self.gpu = Some(dev::STAGED); }
        self
    }

    /// Expert e read from the mapped file, without a VRAM cache lookup.
    pub fn expert_host(&self, e: usize, n_expert: usize) -> Mat<'a> {
        let rows = self.rows / n_expert;
        if self.ty == GgmlType::EXL3 {
            let slot = crate::files::gguf::exl3_expert_slot(self.data, e).expect("EXL3 expert slot out of range");
            return Mat {
                data: &self.data[slot.slice_start..slot.slice_end],
                ty: self.ty,
                rows,
                cols: self.cols,
                cpu: self.cpu,
                gpu: None,
                scale: self.scale,
                expert_stride: 0,
                nvfp4_scale_off: None,
            };
        }
        let sz = rows * self.ty.row_bytes(self.cols as u64);
        if self.expert_stride == 0 {
            return Mat { data: &self.data[e * sz..(e + 1) * sz], ty: self.ty, rows, cols: self.cols, cpu: self.cpu, gpu: None, scale: self.scale, expert_stride: 0, nvfp4_scale_off: None };
        }
        let off = e * self.expert_stride;
        let scale = match self.nvfp4_scale_off {
            Some(so) => self.scale * f32::from_le_bytes(self.data[off + so..off + so + 4].try_into().unwrap()),
            None => self.scale,
        };
        Mat { data: &self.data[off..off + sz], ty: self.ty, rows, cols: self.cols, cpu: self.cpu, gpu: None, scale, expert_stride: 0, nvfp4_scale_off: None }
    }

    /// Whether this matrix has no VRAM copy and must be read from the mapped file (CPU or staged expert).
    pub fn host_only(&self) -> bool { self.gpu.is_none() || self.gpu == Some(dev::STAGED) }

    /// Ask the kernel to read expert e's pages now (madvise WILLNEED), so all selected experts of a layer queue on the SSD together.
    /// One madvise reads at most one readahead window of its range (256 KB on the desktop, a quarter of a GigaChat 4
    /// expert matrix); the rest comes in a page fault at a time. `prefetch_expert_whole` asks for all of it.
    pub fn prefetch_expert(&self, e: usize, n_expert: usize) { self.prefetch(e, n_expert, false) }

    /// `prefetch_expert` of the whole matrix, in `weights::will_need` steps: a cold GigaChat 4 prompt chunk took 12.3
    /// to 13.4 s instead of 18.9 to 19.7. A decode step calls it too often for that (its decode lost 5%).
    pub fn prefetch_expert_whole(&self, e: usize, n_expert: usize) { self.prefetch(e, n_expert, true) }

    #[cfg(target_os = "linux")]
    fn prefetch(&self, e: usize, n_expert: usize, whole: bool) {
        // A model that fits in RAM is read into the page cache at start (`weights::preload`) and stays there: once
        // those reads are queued the call would only cost its page-table walk, about 4 us per expert matrix.
        if crate::files::weights::preloaded() { return; }
        let (off, sz) = if self.ty == GgmlType::EXL3 {
            let Some(slot) = crate::files::gguf::exl3_expert_slot(self.data, e) else { return };
            (slot.slice_start, slot.slice_end - slot.slice_start)
        } else {
            let sz = self.rows / n_expert * self.ty.row_bytes(self.cols as u64);
            let stride = if self.expert_stride > 0 { self.expert_stride } else { sz };
            (e * stride, sz)
        };
        // An expert with a VRAM slot runs from there: its host pages are not needed, and reading them would push
        // other experts out of the page cache.
        if dev::get().is_some_and(|d| d.lock().unwrap().resident(&self.data[off..])) { return; }
        let a = self.data[off..].as_ptr() as usize;
        if whole { return crate::files::weights::will_need(a, sz); }
        unsafe extern "C" { fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32; }
        let start = a & !4095;
        unsafe { madvise(start as *mut std::ffi::c_void, a + sz - start, 3) };
    }
    /// No madvise outside Linux (the MSVC linker has no such symbol, issue #21): the pages are read when touched.
    #[cfg(not(target_os = "linux"))]
    fn prefetch(&self, _e: usize, _n_expert: usize, _whole: bool) {}

    pub fn row_into(&self, r: usize, out: &mut [f32]) {
        let rb = self.ty.row_bytes(self.cols as u64);
        dequant_row(self.ty, &self.data[r * rb..(r + 1) * rb], out);
        if self.scale != 1.0 {
            for v in out.iter_mut() { *v *= self.scale; }
        }
    }

    /// y = W x. The integer dot of the CPU path, when this matrix uses it. Integer Q8_K dots are several times faster
    /// than dequantising each row, and match llama.cpp's CPU path.
    fn int_dot(&self) -> Option<fn(&[u8], &[crate::cpu::moe::Q8K]) -> f32> {
        if (self.cpu || self.rows >= 512) && self.cols % self.ty.block_elems() == 0 && !crate::settings::get().testing.exact {
            crate::cpu::moe::int_dot(self.ty)
        } else {
            None
        }
    }

    pub fn matvec(&self, x: &[f32], y: &mut [f32]) {
        assert_eq!(x.len(), self.cols);
        assert_eq!(y.len(), self.rows);
        if let (Some(i), Some(d)) = (self.gpu, dev::get()) {
            return d.lock().unwrap().gemv(i, x, y, (i == dev::STAGED).then_some((self.data, self.ty, self.rows, self.cols, self.scale)));
        }
        if self.ty == GgmlType::EXL3 {
            let spec = crate::files::gguf::exl3_slice(self.data).expect("EXL3 matrix missing slice descriptor");
            crate::quant::exl3::matvec(spec, self.data, self.cols, self.rows, x, y, self.scale);
            return;
        }
        let rb = self.ty.row_bytes(self.cols as u64);
        let sc = self.scale;
        if let Some(dot) = self.int_dot() {
            let xq = crate::cpu::moe::quantize_q8k(x);
            y.par_chunks_mut(32).enumerate().for_each(|(c, ys)| {
                for (k, o) in ys.iter_mut().enumerate() {
                    let r = c * 32 + k;
                    *o = dot(&self.data[r * rb..(r + 1) * rb], &xq) * sc;
                }
            });
            return;
        }
        if self.ty == GgmlType::F32 {
            let calc = |(r, o): (usize, &mut f32)| {
                let bytes = &self.data[r * rb..(r + 1) * rb];
                let mut s = 0.0f32;
                for (chunk, &xv) in bytes.chunks_exact(4).zip(x) {
                    s += f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) * xv;
                }
                *o = s * sc;
            };
            if self.rows <= 64 {
                y.iter_mut().enumerate().for_each(calc);
            } else {
                y.par_iter_mut().enumerate().for_each(calc);
            }
            return;
        }
        let xq = q8_roundtrip(self.ty, self.cpu, x);
        let x = &xq[..];
        y.par_iter_mut().enumerate().for_each_init(
            || vec![0f32; self.cols],
            |tmp, (r, o)| {
                dequant_row(self.ty, &self.data[r * rb..(r + 1) * rb], tmp);
                *o = tmp.iter().zip(x).map(|(a, b)| a * b).sum::<f32>() * sc;
            },
        );
    }
}

/// ggml quantises the activation to Q8_K (k-quants, IQ1/IQ2) or Q8_0 (Q8_0, IQ4_NL) before a quantised dot.
/// Reproduce that rounding so the f32 reference tracks llama.cpp; other types see the activation unchanged.
fn q8_roundtrip(ty: GgmlType, cpu: bool, x: &[f32]) -> Vec<f32> {
    use GgmlType::*;
    let mut out = x.to_vec();
    match ty {
        Q5K | IQ1M | IQ2XXS | IQ2XS | IQ2S if cpu => {
            for b in out.chunks_exact_mut(256) {
                let (mut amax, mut max) = (0f32, 0f32);
                for &v in b.iter() {
                    if v.abs() > amax { amax = v.abs(); max = v; }
                }
                if amax == 0.0 { b.fill(0.0); continue; }
                let iscale = -127.0 / max;
                for v in b.iter_mut() { *v = (iscale * *v).round_ties_even().min(127.0) / iscale; }
            }
        }
        Q5K | IQ1M | IQ2XXS | IQ2XS | IQ2S | Q8_0 | IQ4NL => {
            for b in out.chunks_exact_mut(32) {
                let amax = b.iter().fold(0f32, |m, v| m.max(v.abs()));
                let d = amax / 127.0;
                if d == 0.0 { continue; }
                let dh = half::f16::from_f32(d).to_f32();
                for v in b.iter_mut() { *v = (*v / d).round() * dh; }
            }
        }
        _ => {}
    }
    out
}

/// Small F32/BF16 tensor fully dequantised.
pub fn vec_f32(g: &Gguf, name: &str) -> anyhow::Result<Vec<f32>> {
    let m = Mat::load(g, name)?;
    let mut v = vec![0f32; m.rows * m.cols];
    for r in 0..m.rows {
        m.row_into(r, &mut v[r * m.cols..(r + 1) * m.cols]);
    }
    Ok(v)
}

