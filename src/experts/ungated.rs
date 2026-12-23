//! Experts of two matrices without a gate, `down(act(up x))` with a soft-capped squared ReLU between them: the router, the
//! CPU's kernels, and how the experts that some tokens picked are divided between the GPU and the CPU. `card` runs the
//! GPU's part of a chunk, and `ahead` the layers whose experts the GPU picks itself.
//!
//! A model says how large its experts are (`Shape`) and what it does with their weighted sum.
use super::{Cache, Ids, Stack, Table, card, tune};
use crate::{cpu_moe::iq_moe, deepseek::mat::{self, Mat}, ops, quant::GgmlType};
use rayon::prelude::*;
use std::sync::{Arc, Mutex, atomic::AtomicU32};

/// The sizes of a layer's experts and how they are picked: by `sigmoid(logit) + bias`, and weighted by the normalized
/// sigmoids times `scale`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Shape {
    /// Columns of up, rows of up, rows of down.
    pub input: usize,
    pub hidden: usize,
    pub output: usize,
    pub n_expert: usize,
    pub n_used: usize,
    pub scale: f32,
    /// The bias is added to the logit instead of its sigmoid.
    pub logit_bias: bool,
}

/// `(16 tanh(x / 16))^2` where x is positive, else 0. `Backend::nemo_act` is the same on a GPU.
pub(crate) fn activate(x: &mut [f32]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    crate::cpu_moe::mxfp4::activate_slice(x);
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    for v in x { *v = if *v > 0. { (16. * (*v / 16.).tanh()).powi(2) } else { 0. }; }
}

/// Formats whose experts the GPU can run: the EXL3 ones, and those with GPU kernels that read int8 activations.
pub(crate) fn on_gpu(ty: GgmlType) -> bool {
    use GgmlType::*;
    matches!(ty, MXFP4 | NVFP4 | IQ1S | IQ1M | IQ2XXS | IQ2XS | IQ2S | IQ3XXS | IQ3S | IQ4XS | IQ4NL | Q2K | Q3K | Q4K | Q5K | Q6K
        | Q8_0 | Q4_0 | Q4_1 | Q5_0 | Q5_1 | Q2_0 | TQ1_0 | TQ2_0 | PTQ1_0 | EXL3)
}

/// The routed experts of a layer: each matrix stacks all of them.
#[derive(Clone)]
pub(crate) struct Experts<'a> {
    pub shape: Shape,
    pub up: Mat<'a>,
    pub down: Mat<'a>,
    /// Added when picking.
    pub bias: Vec<f32>,
    /// Which experts are in VRAM.
    pub table: Arc<Mutex<Table>>,
    /// The matrices are mapped from the file, not in an arena.
    pub mapped: bool,
}

/// One use of an expert: its number and weight. Those of a token follow each other.
pub(crate) type Pick = (usize, f32);

/// Experts' matrices in the RAM cache, some still being read from disk.
struct Copies<'c>(&'c [(&'c [u8], Option<&'c AtomicU32>)]);
impl Copies<'_> {
    /// Matrix `i`, once it is there.
    fn get<'a>(&self, i: usize) -> &'a [u8] {
        let (data, pending) = self.0[i];
        if let Some(p) = pending { super::host::wait(p); }
        // SAFETY: `rows` pins the copies until it returns, and no matrix over them outlives it.
        unsafe { std::slice::from_raw_parts(data.as_ptr(), data.len()) }
    }
}

/// Which experts a chunk uses and where they run.
pub(crate) struct Split<'a> {
    /// Those on the GPU.
    pub jobs: Vec<card::Job<'a>>,
    /// The picks the CPU runs, grouped by expert.
    pub cpu: Vec<usize>,
    /// Experts among `jobs` that are not in VRAM, and those the CPU runs.
    pub copied: usize,
    pub cpu_experts: usize,
}
impl Split<'_> {
    /// Uses of experts on the GPU.
    pub fn gpu_picks(&self) -> usize { self.jobs.iter().map(|j| j.pairs.len()).sum() }
}

impl<'a> Experts<'a> {
    /// Expert `e`: up and down, in host memory.
    pub fn get(&self, e: usize) -> [Mat<'a>; 2] { [self.up, self.down].map(|m| m.expert_host(e, self.shape.n_expert)) }
    pub fn types(&self) -> [GgmlType; 2] { [self.up.ty, self.down.ty] }
    pub fn exl3(&self) -> bool { self.up.ty == GgmlType::EXL3 }
    /// MiB of one expert.
    pub fn mib(&self) -> f32 { self.get(0).iter().map(|m| m.data.len()).sum::<usize>() as f32 / (1 << 20) as f32 }
    /// The GPU has kernels for these experts.
    pub fn on_gpu(&self) -> bool { on_gpu(self.up.ty) && on_gpu(self.down.ty) && self.up.scale == 1.0 && self.down.scale == 1.0 }
    /// Experts in VRAM.
    pub fn loaded(&self) -> usize { super::lock(&self.table).loaded }
    pub fn stack(&self, layer: usize, card: usize) -> Stack<'a> { Stack { layer, card, mats: vec![self.up, self.down], table: Arc::clone(&self.table) } }

    /// The CPU, or a copy to the GPU, is about to read these experts. One whose RAM was freed for its VRAM copy is read from the file again.
    pub fn need_ram(&self, experts: impl IntoIterator<Item = usize>) {
        if !crate::weights::gave_back() { return; }
        let mut seen = vec![false; self.shape.n_expert];
        self.stack(0, 0).in_ram(experts.into_iter().filter(|&e| !std::mem::replace(&mut seen[e], true)), self.shape.n_expert).expect("experts freed from RAM");
    }

    /// The picks of the tokens whose router logits are the rows of `logits`.
    pub fn route(&self, logits: &[f32], picks: &mut Vec<Pick>) {
        let s = &self.shape;
        let n = logits.len() / s.n_expert;
        picks.clear();
        picks.resize(n * s.n_used, (0, 0.));
        picks.par_chunks_exact_mut(s.n_used).zip(logits.par_chunks_exact(s.n_expert)).with_min_len(if n < 16 { 16 } else { 8 })
            .for_each(|(dst, l)| route_into(l, &self.bias, s, dst));
    }

    /// Divide the experts in `picks`: those in VRAM and those that `copy` chooses go to the GPU. `copy` gets the uses of
    /// each expert and which are in VRAM.
    pub fn split(&self, picks: &[Pick], copy: impl FnOnce(&[usize], &[bool]) -> Vec<usize>) -> Split<'a> {
        let (n, k) = (self.shape.n_expert, self.shape.n_used);
        let mut count = vec![0usize; n];
        for p in picks { count[p.0] += 1; }
        let held: Vec<Option<Ids>> = super::lock(&self.table).exps.iter().take(n).copied().collect();
        let resident: Vec<bool> = held.iter().map(Option::is_some).collect();
        let copied = copy(&count, &resident);
        self.need_ram(copied.iter().copied());
        let mut on_gpu = resident;
        for &e in &copied { on_gpu[e] = true; }
        let mut s = Split { jobs: vec![], cpu: vec![], copied: copied.len(), cpu_experts: 0 };
        // Of an expert on the GPU its job, of another one where its next pick goes.
        let mut at = vec![0usize; n];
        let mut total = 0;
        for e in (0..n).filter(|&e| count[e] > 0) {
            if on_gpu[e] {
                at[e] = s.jobs.len();
                let [up, down] = self.get(e);
                s.jobs.push(card::Job { pairs: Vec::with_capacity(count[e]), resident: held[e].map(|i| [i[0], i[1]]), data: [up.data, down.data] });
            } else {
                at[e] = total;
                total += count[e];
                s.cpu_experts += 1;
            }
        }
        s.cpu.resize(total, 0);
        for (i, &(e, w)) in picks.iter().enumerate() {
            if on_gpu[e] { s.jobs[at[e]].pairs.push((i / k, i % k, w)); } else { s.cpu[at[e]] = i; at[e] += 1; }
        }
        s
    }

    /// Divide the experts of one token: those in VRAM go to the GPU, and all but `cpu_share` of the others, which are copied
    /// there first. Returns the GPU's with their weights, which of `picks` the CPU runs, and how many are copied.
    pub fn split_token(&self, picks: &[Pick], cpu_share: f64) -> (Vec<(card::Held<'a>, f32)>, Vec<usize>, usize) {
        let (mut gpu, mut cpu) = (vec![], vec![]);
        for (i, &(e, w)) in picks.iter().enumerate() {
            match super::lock(&self.table).exps[e] {
                Some([up, down, _]) => gpu.push((card::Held::Slot([up, down]), w)),
                None => cpu.push(i),
            }
        }
        let copied = ((1. - cpu_share) * cpu.len() as f64).round() as usize;
        self.need_ram(cpu[..copied].iter().map(|&i| picks[i].0));
        gpu.extend(cpu.drain(..copied).map(|i| (card::Held::Copy(self.get(picks[i].0)), picks[i].1)));
        (gpu, cpu, copied)
    }

    /// All experts of the tokens in `x` on the CPU: their weighted sums, a row for each token.
    pub fn run(&self, logits: &[f32], x: &[f32], il: usize, cache: Option<&Cache>, scratch: &mut Vec<f32>) -> Vec<f32> {
        let s = &self.shape;
        let n = x.len() / s.input;
        let mut picks = vec![];
        self.route(logits, &mut picks);
        if let Some(c) = cache { c.routed(il, n, picks.iter().map(|p| p.0)); }
        // By expert, in the order of the tokens.
        let mut order: Vec<usize> = (0..picks.len()).collect();
        if n > 1 {
            let mut at = vec![0usize; s.n_expert + 1];
            for p in &picks { at[p.0 + 1] += 1; }
            for e in 0..s.n_expert { at[e + 1] += at[e]; }
            for (i, p) in picks.iter().enumerate() { order[at[p.0]] = i; at[p.0] += 1; }
        }
        let mut y = vec![0.; n * s.output];
        self.add_rows(x, &picks, &order, Reads { il, cache, all: true }, scratch, &mut y);
        y
    }

    /// Adds the weighted outputs of the picks in `order` (grouped by expert) to `y`, a row for each token of `x`.
    pub fn add_rows(&self, x: &[f32], picks: &[Pick], order: &[usize], from: Reads, scratch: &mut Vec<f32>, y: &mut [f32]) {
        if order.is_empty() { return; }
        let (k, w) = (self.shape.n_used, self.shape.output);
        let rows = self.rows(x, picks, order, from, scratch);
        let mut row_of = vec![usize::MAX; picks.len()];
        for (j, &i) in order.iter().enumerate() { row_of[i] = j; }
        // In the order of the token's picks, whatever ran first: the sum must not depend on that.
        y.par_chunks_exact_mut(w).enumerate().with_min_len(if x.len() < 16 * self.shape.input { 16 } else { 4 }).for_each(|(t, o)| {
            for i in (t * k..(t + 1) * k).filter(|&i| row_of[i] != usize::MAX) {
                for (v, a) in o.iter_mut().zip(&rows[row_of[i] * w..]) { *v += picks[i].1 * a; }
            }
        });
    }

    /// Outputs of the picks in `order` (grouped by expert) on the CPU, one row each.
    pub fn rows<'b>(&self, x: &[f32], picks: &[Pick], order: &[usize], from: Reads, out: &'b mut Vec<f32>) -> &'b [f32] {
        let s = &self.shape;
        let len = order.len() * s.output;
        let host = from.cache.and_then(|c| c.host.as_deref());
        let runs = || order.chunk_by(|&a, &b| picks[a].0 == picks[b].0);
        self.need_ram(runs().map(|r| picks[r[0]].0));
        let one = x.len() == s.input;
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        if one && host.is_none() && let Some(y) = self.decode(x, order.iter().map(|&i| picks[i].0)) {
            *out = y;
            return &out[..len];
        }
        // Both matrices of every distinct expert: all `up`, then all `down`. Held until this function returns.
        let cached = host.map(|h| {
            let few = x.len() <= 8 * s.input;
            let keep: Vec<bool> = runs().map(|r| few || from.all && r.len() > 1 || from.cache.is_some_and(|c| c.hot(from.il, picks[r[0]].0))).collect();
            let data: Vec<_> = [0, 1].iter().flat_map(|&side| runs().map(move |r| self.get(picks[r[0]].0)[side].data)).collect();
            h.fetch(&data, &keep.repeat(2))
        });
        let copies = cached.as_ref().map(|(c, _)| Copies(c));
        if from.all && self.mapped && host.is_none() && !crate::weights::preloaded() {
            runs().collect::<Vec<_>>().par_iter().for_each(|r| for m in [self.up, self.down] { m.prefetch_expert_whole(picks[r[0]].0, s.n_expert); });
        }
        if self.grouped(x, picks, order, copies.as_ref(), out) { return &out[..len]; }
        // By position in `order`, the matrix of its expert.
        let gather = |side: usize| -> Vec<Mat<'a>> {
            runs().enumerate().flat_map(|(at, r)| {
                let mut m = self.get(picks[r[0]].0)[side];
                if let Some(c) = &copies { m.data = c.get(side * c.0.len() / 2 + at); }
                std::iter::repeat_n(m, r.len())
            }).collect()
        };
        let up = gather(0);
        let mut a = if one {
            mat::matvec_many_cpu_shared(&up, x).unwrap_or_else(|| mat::matvec_many(&up, x, 0))
        } else {
            let xs: Vec<_> = order.iter().map(|&i| &x[i / s.n_used * s.input..][..s.input]).collect();
            mat::matvec_many_cpu(&up, &xs).unwrap_or_else(|| up.iter().zip(xs).flat_map(|(m, x)| { let mut y = vec![0.; m.rows]; m.matvec(x, &mut y); y }).collect())
        };
        a.par_chunks_mut(s.hidden).for_each(activate);
        let down = gather(1);
        *out = mat::matvec_many_cpu(&down, &a.chunks_exact(s.hidden).collect::<Vec<_>>()).unwrap_or_else(|| mat::matvec_many(&down, &a, s.hidden));
        &out[..len]
    }

    /// The experts of one token, each on several cores.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    fn decode(&self, x: &[f32], ids: impl Iterator<Item = usize>) -> Option<Vec<f32>> {
        if !iq_moe::supports_fused(self.up.ty) || !iq_moe::supports_fused(self.down.ty) { return None; }
        let weights: Vec<_> = ids.map(|e| { let [up, down] = self.get(e); (up.data, up.scale, down.data, down.scale) }).collect();
        iq_moe::decode_experts_any(self.up.ty, self.down.ty, x, self.shape.hidden, &weights)
    }

    /// `rows` for several tokens: a task takes some tokens of one expert through both matrices while that expert and its
    /// activations are in the core's cache. False where no kernel does that.
    fn grouped(&self, x: &[f32], picks: &[Pick], order: &[usize], copies: Option<&Copies>, out: &mut Vec<f32>) -> bool {
        if self.exl3() && self.down.ty == self.up.ty { return self.grouped_exl3(x, picks, order, copies.is_some(), out); }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c")))]
        return false;
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", target_feature = "f16c"))]
        {
            use crate::cpu_moe::Q8K;
            use iq_moe::{MAX_JOB, Scratch, TILE};
            let s = &self.shape;
            // An input row is whole Q8_K blocks.
            const BLOCK: usize = 256;
            if x.len() < 2 * s.input || !s.input.is_multiple_of(BLOCK) || !iq_moe::supports_fused(self.up.ty) || !iq_moe::supports_fused(self.down.ty) { return false; }
            let blocks = s.input / BLOCK;
            let q: Vec<_> = x.par_chunks_exact(BLOCK).with_min_len(24).map(crate::cpu_moe::quantize_q8k_block).collect();
            // Split very hot experts evenly up to MAX_JOB, so that DRAM reads stay minimal without one thread left with a
            // long tail. Only the last job of an expert should pay for a partial SIMD tile.
            let cut = |run: usize| run.div_ceil(run.div_ceil(MAX_JOB)).next_multiple_of(TILE).min(MAX_JOB);
            thread_local! { static SCRATCH: std::cell::RefCell<Option<((usize, usize), Scratch)>> = const { std::cell::RefCell::new(None) }; }
            let size = (s.input, s.hidden);
            each_job(picks, order, s.output, cut, out, |jobs| SCRATCH.with_borrow_mut(|scratch| {
                if scratch.as_ref().is_none_or(|x| x.0 != size) { *scratch = Some((size, Scratch::new(s.input, s.hidden))); }
                let scratch = &mut scratch.as_mut().unwrap().1;
                let mut xs: [&[Q8K]; MAX_JOB] = [&[]; MAX_JOB];
                while let Some(job) = jobs() {
                    let [mut up, mut down] = self.get(picks[job.ids[0]].0);
                    if let Some(c) = copies { (up.data, down.data) = (c.get(job.nth), c.get(c.0.len() / 2 + job.nth)); }
                    for (x, &i) in xs.iter_mut().zip(job.ids) { *x = &q[i / s.n_used * blocks..][..blocks]; }
                    iq_moe::run_expert((up.ty, up.data, up.scale), (down.ty, down.data, down.scale), size, &xs[..job.ids.len()], scratch, job.out);
                }
                true
            }))
        }
    }

    /// `grouped` for EXL3 experts. Short batches have too few jobs for that and split every matrix instead.
    fn grouped_exl3(&self, x: &[f32], picks: &[Pick], order: &[usize], cached: bool, out: &mut Vec<f32>) -> bool {
        use crate::exl3::{ExpertScratch, expert};
        let s = &self.shape;
        // More tokens a job decode a tile less often; 48 hidden rows of 4096 floats are what an L2 of 1 MB holds.
        const TOKENS: usize = 48;
        if cached || x.len() < 16 * s.input { return false; }
        let cut = |run: usize| run.div_ceil(run.div_ceil(TOKENS)).next_multiple_of(12).min(TOKENS);
        thread_local! { static SCRATCH: std::cell::RefCell<ExpertScratch> = std::cell::RefCell::default(); }
        each_job(picks, order, s.output, cut, out, |jobs| SCRATCH.with_borrow_mut(|scratch| {
            while let Some(job) = jobs() {
                let [up, down] = self.get(picks[job.ids[0]].0);
                let (Some(u), Some(d)) = (crate::gguf::exl3_slice(up.data), crate::gguf::exl3_slice(down.data)) else { return false };
                let xs: Vec<_> = job.ids.iter().map(|&i| &x[i / s.n_used * s.input..][..s.input]).collect();
                if !expert((u, up.data, up.scale), (d, down.data, down.scale), s.input, s.hidden, &xs, activate, scratch, job.out) { return false; }
            }
            true
        }))
    }
}

/// Where the CPU's experts of layer `il` are read from. `all`: they are all that the chunk uses, so they are worth a
/// read-ahead, and one used twice a place in the RAM cache.
#[derive(Clone, Copy)]
pub(crate) struct Reads<'c> { pub il: usize, pub cache: Option<&'c Cache>, pub all: bool }

/// Some picks of the `nth` expert, and their output rows.
struct Task<'t> { ids: &'t [usize], nth: usize, out: &'t mut [f32] }

/// Cuts the runs of one expert in `order` into tasks of `cut(run length)` picks, whose rows of `width` values go to `out`
/// in that order, and lets every core take tasks, the longest first: that leaves no core with a long tail. False when a
/// core gave up.
fn each_job<'o>(picks: &[Pick], order: &'o [usize], width: usize, cut: impl Fn(usize) -> usize, out: &'o mut Vec<f32>, work: impl Fn(&mut dyn FnMut() -> Option<Task<'o>>) -> bool + Sync) -> bool {
    let need = order.len() * width;
    if out.len() < need { out.resize(need, 0.); }
    let (mut rest, mut jobs) = (&mut out[..need], vec![]);
    for (nth, run) in order.chunk_by(|&a, &b| picks[a].0 == picks[b].0).enumerate() {
        for ids in run.chunks(cut(run.len())) {
            let (out, tail) = rest.split_at_mut(ids.len() * width);
            rest = tail;
            jobs.push(Task { ids, nth, out });
        }
    }
    jobs.sort_unstable_by_key(|j| std::cmp::Reverse(j.ids.len()));
    let next = Mutex::new(jobs.into_iter());
    rayon::broadcast(|_| work(&mut || super::lock(&next).next())).into_iter().all(|ok| ok)
}

/// Which of the missing experts a prompt chunk copies to the GPU: as many as `rates` say, else the CPU keeps `share` of
/// their uses. `attention`: the GPU also runs the layer's attention, for which only `rates` know the cost.
pub(crate) fn to_copy(count: &[usize], resident: &[bool], rates: Option<&tune::Fit>, share: f64, mib: f32, attention: bool) -> Vec<usize> {
    let Some(f) = rates else { return if attention && share > 0.0 { vec![] } else { heaviest(count, resident, share) } };
    let mut missing: Vec<usize> = (0..count.len()).filter(|&e| count[e] > 0 && !resident[e]).collect();
    missing.sort_unstable_by_key(|&e| (std::cmp::Reverse(count[e]), e));
    let there = count.iter().zip(resident).filter(|x| *x.1).map(|x| x.0).sum();
    missing.truncate(f.copies(missing.iter().map(|&e| count[e]), there, mib, attention));
    missing
}

/// The most used missing experts, until their uses best match what the CPU's share leaves of all uses of missing ones.
pub(crate) fn heaviest(count: &[usize], resident: &[bool], cpu_share: f64) -> Vec<usize> {
    let gpu = 1.0 - cpu_share.clamp(0.0, 1.0);
    let mut missing: Vec<usize> = (0..count.len()).filter(|&e| count[e] > 0 && !resident[e]).collect();
    if gpu <= 0.0 { return vec![]; }
    if gpu >= 1.0 { return missing; }
    let target = (missing.iter().map(|&e| count[e]).sum::<usize>() as f64 * gpu).round() as usize;
    missing.sort_unstable_by_key(|&e| (std::cmp::Reverse(count[e]), e));
    let (mut sum, mut n) = (0, 0);
    for &e in &missing {
        if sum >= target || sum > 0 && (sum + count[e]).saturating_sub(target) > target - sum { break; }
        sum += count[e];
        n += 1;
    }
    missing.truncate(n);
    missing
}

/// `v` at rank `at` or better among the `top` values, which are in descending order.
#[inline(always)]
fn insert(top: &mut [(f32, usize)], v: f32, i: usize, mut at: usize) {
    while at > 0 && v.total_cmp(&top[at - 1].0).is_gt() { top[at] = top[at - 1]; at -= 1; }
    top[at] = (v, i);
}

/// The experts of the token with these router logits and their weights, best first.
pub(crate) fn route_into(logits: &[f32], bias: &[f32], s: &Shape, dst: &mut [Pick]) {
    let k = s.n_used;
    debug_assert_eq!(dst.len(), k);
    // Invalid scores come last, also the negative NaNs that total_cmp puts below -infinity.
    let valid = |v: f32| if v.is_nan() { f32::NEG_INFINITY } else { v };
    let mut few = [(0f32, 0usize); 16];
    let mut many = vec![];
    let top = if k <= 16 { &mut few[..k] } else { many.resize(k, (0., 0)); &mut many[..] };
    let n = logits.len().min(bias.len());
    #[cfg_attr(not(all(target_arch = "x86_64", target_feature = "avx512f")), allow(unused_mut))]
    let mut i = 0;
    // Only filled places are compared with.
    let place = |top: &mut [(f32, usize)], v: f32, i: usize| if i < k || v.total_cmp(&top[k - 1].0).is_gt() { insert(top, v, i, i.min(k - 1)); };
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    if n >= 16 && k <= 16 {
        use std::arch::x86_64::*;
        // SAFETY: AVX-512 is there, and 16 values are left from each `i`.
        unsafe {
            let score = |i: usize| {
                let l = _mm512_loadu_ps(logits.as_ptr().add(i));
                _mm512_add_ps(if s.logit_bias { l } else { sigmoid16(l) }, _mm512_loadu_ps(bias.as_ptr().add(i)))
            };
            let mut v = [0f32; 16];
            _mm512_storeu_ps(v.as_mut_ptr(), score(0));
            for (j, &v) in v.iter().enumerate() { place(top, valid(v), j); }
            i = 16;
            while i + 16 <= n {
                let x = score(i);
                let mut better = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(x, _mm512_set1_ps(top[k - 1].0));
                if better != 0 { _mm512_storeu_ps(v.as_mut_ptr(), x); }
                while better != 0 {
                    let j = better.trailing_zeros() as usize;
                    better &= better - 1;
                    place(top, v[j], i + j);
                }
                i += 16;
            }
        }
    }
    for j in i..n { place(top, valid((if s.logit_bias { logits[j] } else { ops::sigmoid(logits[j]) }) + bias[j]), j); }
    let mut sum = 0f32;
    for (d, t) in dst.iter_mut().zip(&*top) {
        *d = (t.1, ops::sigmoid(logits[t.1]).max(0.));
        sum += d.1;
    }
    if sum == 0. {
        static WARN: std::sync::Once = std::sync::Once::new();
        WARN.call_once(|| crate::say!("warning: the router has no usable weights, using equal ones. Check the model and the backend for activations that are not finite"));
        for d in dst { d.1 = s.scale / k as f32; }
        return;
    }
    let scale = s.scale / sum.max(1e-20);
    for d in dst { d.1 *= scale; }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
#[inline(always)]
unsafe fn sigmoid16(x: std::arch::x86_64::__m512) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    unsafe {
        // Clamp -x into [-88, 88] so exp(-x) never overflows/underflows to NaN.
        let z = _mm512_min_ps(
            _mm512_max_ps(_mm512_sub_ps(_mm512_setzero_ps(), x), _mm512_set1_ps(-88.0)),
            _mm512_set1_ps(88.0),
        );
        let n = _mm512_roundscale_ps::<0>(_mm512_mul_ps(z, _mm512_set1_ps(1.4426950408889634)));
        let r = _mm512_fnmadd_ps(
            n,
            _mm512_set1_ps(1.428606765330187e-6),
            _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693145751953125), z),
        );
        let mut p = _mm512_set1_ps(1.3888889e-3);
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.333333e-3));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1666668e-2));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666667e-1));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0));
        let ni = _mm512_cvtps_epi32(n);
        let pow2 = _mm512_castsi512_ps(_mm512_slli_epi32::<23>(_mm512_add_epi32(
            ni,
            _mm512_set1_epi32(127),
        )));
        let e = _mm512_mul_ps(p, pow2);
        let den = _mm512_add_ps(_mm512_set1_ps(1.0), e);
        let r0 = _mm512_rcp14_ps(den);
        let inv = _mm512_mul_ps(r0, _mm512_fnmadd_ps(den, r0, _mm512_set1_ps(2.0)));
        // Preserve NaN if x was NaN so downstream NaN handling matches scalar sigmoid.
        let ok = _mm512_cmp_ps_mask::<_CMP_ORD_Q>(x, x);
        _mm512_mask_blend_ps(ok, x, inv)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn route(logits: &[f32], bias: &[f32], s: &Shape) -> Vec<Pick> {
        let mut dst = vec![(usize::MAX, 0.); s.n_used];
        route_into(logits, bias, s, &mut dst);
        dst
    }
    const SHAPE: Shape = Shape { input: 0, hidden: 0, output: 0, n_expert: 3, n_used: 2, scale: 3., logit_bias: false };

    #[test]
    fn router_bias_selects_but_does_not_weight() {
        let l = [0., 3f32.ln(), -3f32.ln()];
        let b = [0., 0., 0.6];
        let r = route(&l, &b, &SHAPE);
        assert_eq!([r[0].0, r[1].0], [2, 1]);
        assert!((r[0].1 - 0.75).abs() < 1e-6 && (r[1].1 - 2.25).abs() < 1e-6);
        assert_eq!(route(&l, &b, &Shape { logit_bias: true, ..SHAPE })[1].0, 0);
    }

    #[test]
    fn router_fills_all_slots_even_with_invalid_scores() {
        for logit_bias in [true, false] {
            let s = Shape { n_expert: 512, n_used: 8, logit_bias, ..SHAPE };
            for invalid in [f32::NEG_INFINITY, -f32::NAN, f32::NAN] {
                let mut logits = [invalid; 512];
                for (i, &(id, w)) in route(&logits, &[0.; 512], &s).iter().enumerate() { assert_eq!((id, w), (i, 3. / 8.)); }
                logits[511] = 1.;
                let dst = route(&logits, &[0.; 512], &s);
                assert_eq!(dst[0].0, 511);
                assert!((dst[0].1 - 3.).abs() < 1e-6);
                assert!(dst[1..].iter().all(|&(i, w)| i < 511 && w == 0.));
            }
        }
    }

    #[test]
    fn squared_relu_soft_caps_before_squaring() {
        let mut a = [-3., 0., 16., 1000.];
        activate(&mut a);
        assert_eq!(&a[..2], &[0., 0.]);
        assert!((a[2] - 148.48657).abs() < 0.001);
        assert_eq!(a[3], 256.);
    }

    #[test]
    fn the_heaviest_missing_experts_are_copied() {
        // Expert 0 is in VRAM and 5 is not used. The others have 100 uses.
        let count = [50, 40, 30, 20, 10, 0];
        let resident = [true, false, false, false, false, false];
        for (share, want) in [(1.0, &[][..]), (0.0, &[1, 2, 3, 4]), (0.6, &[1]), (0.3, &[1, 2])] {
            assert_eq!(heaviest(&count, &resident, share), want, "{share} on the CPU");
        }
    }

    /// 40 tokens whose 8 experts are partly in VRAM and partly copied: every pick ends up in one place, and the CPU's
    /// part adds up to the same sums as all of it, whatever the order.
    #[test]
    fn a_split_covers_every_pick_once() {
        let shape = Shape { input: 256, hidden: 256, output: 256, n_expert: 8, n_used: 3, scale: 1.5, logit_bias: false };
        let ty = GgmlType::Q4K;
        let w = crate::cpu_moe::fused::sample(ty, 256 * 8, 256);
        let m = Mat { data: &w, ty, rows: 256 * 8, cols: 256, scale: 1., cpu: false, gpu: None, expert_stride: 0, nvfp4_scale_off: None };
        let x = Experts { shape, up: m, down: m, bias: vec![0.; 8], table: Table::new(8), mapped: false };
        { let mut t = x.table.lock().unwrap(); (t.exps[2], t.exps[7], t.loaded) = (Some([4, 5, 0]), Some([6, 7, 0]), 2); }
        let n = 40;
        let logits: Vec<f32> = (0..n * 8).map(|i| ((i * 37 % 101) as f32 - 50.) / 25.).collect();
        let input: Vec<f32> = (0..n * 256).map(|i| ((i * 19 % 97) as f32 - 48.) / 30.).collect();
        let mut picks = vec![];
        x.route(&logits, &mut picks);
        let s = x.split(&picks, |count, resident| heaviest(count, resident, 0.5));
        assert!(s.copied > 0 && s.cpu_experts > 0);
        let mut seen: Vec<usize> = s.jobs.iter().flat_map(|j| &j.pairs).map(|&(t, j, w)| { assert_eq!(picks[t * 3 + j].1, w); t * 3 + j }).chain(s.cpu.iter().copied()).collect();
        assert_eq!(s.gpu_picks() + s.cpu.len(), picks.len());
        seen.sort_unstable();
        assert!(seen.iter().copied().eq(0..picks.len()));
        assert_eq!(s.jobs.iter().filter(|j| j.resident.is_none()).count(), s.copied);

        let (mut out, mut parts) = (vec![], vec![0.; n * 256]);
        let from = Reads { il: 0, cache: None, all: false };
        let theirs: Vec<usize> = (0..8).flat_map(|e| (0..picks.len()).map(move |i| (e, i))).filter(|&(e, i)| picks[i].0 == e && !s.cpu.contains(&i)).map(|p| p.1).collect();
        for order in [&s.cpu, &theirs] { x.add_rows(&input, &picks, order, from, &mut out, &mut parts); }
        let all = x.run(&logits, &input, 0, None, &mut out);
        let top = all.iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!(top > 0. && all.iter().zip(&parts).all(|(a, b)| (a - b).abs() <= 1e-4 * top));
    }

    #[test]
    fn a_token_copies_what_the_cpu_does_not_keep() {
        let shape = Shape { input: 32, hidden: 32, output: 32, n_expert: 8, n_used: 5, ..SHAPE };
        let w = vec![0u8; 8 * 32 * 32 * 4];
        let m = Mat { data: &w, ty: GgmlType::F32, rows: 256, cols: 32, scale: 1., cpu: false, gpu: None, expert_stride: 0, nvfp4_scale_off: None };
        let x = Experts { shape, up: m, down: m, bias: vec![], table: Table::new(8), mapped: false };
        x.table.lock().unwrap().exps[3] = Some([8, 9, 0]);
        let picks: Vec<Pick> = [1, 3, 4, 6, 7].map(|e| (e, e as f32)).to_vec();
        for (share, copied, cpu) in [(1., 0, &[0, 2, 3, 4][..]), (0.5, 2, &[3, 4]), (0., 4, &[])] {
            let (gpu, rest, n) = x.split_token(&picks, share);
            assert_eq!((n, &rest[..]), (copied, cpu));
            assert_eq!(gpu.len(), 1 + copied);
            assert!(matches!(gpu[0], (card::Held::Slot([8, 9]), 3.)));
        }
    }
}
