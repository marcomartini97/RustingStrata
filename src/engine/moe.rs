//! The feed-forward layers the architectures share: a gated FFN and a mixture of such experts, with the split of the
//! routed experts between VRAM and the CPU. A model says how it routes, which activation it uses and what its shared
//! expert is; the rest (cache lookups, staging, the CPU/GPU balance, summing) is here.
use crate::tensor::mat::{self, Mat, matvec_many, matvec_many_cpu, matvec_many_cpu_shared, matvec_many_opt, matvec_rows, matvec_rows_many};
use crate::tensor::ops::swiglu_clamp;
use crate::{experts::{tune::{Cost, Share}, Cache, Fetched, Plan, Stack, Table}, files::gguf::Gguf, cpu::ops::{sigmoid, silu, situ_glu}};
use anyhow::Result;
use rayon::prelude::*;
use std::{cell::Cell, collections::BTreeMap, sync::{Arc, Mutex, MutexGuard}, time::Instant};

/// How a gate row and an up row combine.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Act {
    /// `silu(gate) * up`, clamped like ggml's `swiglu_clamp` when the limit is above 0.
    SwiGlu(f32),
    /// Raon's SiTU-GLU: (gate beta, linear beta).
    Situ(f32, f32),
}

impl Act {
    pub fn of(self, g: f32, u: f32) -> f32 {
        match self {
            Act::SwiGlu(lim) if lim > 1e-6 => swiglu_clamp(g, u, lim),
            Act::SwiGlu(_) => silu(g) * u,
            Act::Situ(gb, lb) => situ_glu(g, u, gb, lb),
        }
    }
    fn rows(self, g: &[f32], u: &[f32]) -> Vec<f32> { g.iter().zip(u).map(|(g, u)| self.of(*g, *u)).collect() }
    /// The experts of `nt` tokens in one GPU round trip, [expert][token][rows]; None where no kernel does it.
    fn experts(self, g: &[Mat], u: &[Mat], d: &[Mat], x: &[f32], nt: usize) -> Option<Vec<f32>> {
        match self {
            Act::SwiGlu(lim) => mat::swiglu_experts(g, u, d, x, nt, lim),
            Act::Situ(gb, lb) if nt == 1 => mat::situ_experts_split(g, u, d, x, gb, lb),
            Act::Situ(..) => None,
        }
    }
}

/// `down(act(gate x, up x))`.
#[derive(Clone, Copy)]
pub struct Ffn<'a> { pub gate: Mat<'a>, pub up: Mat<'a>, pub down: Mat<'a> }

impl<'a> Ffn<'a> {
    /// The matrices `{names[0]}.weight`, ... of layer `il`.
    pub fn load(g: &'a Gguf, il: usize, names: [&str; 3]) -> Result<Self> {
        let m = |n: &str| Mat::load(g, &format!("blk.{il}.{n}.weight"));
        Ok(Ffn { gate: m(names[0])?, up: m(names[1])?, down: m(names[2])? })
    }

    /// Each row of `xs` through the FFN: [t][down rows].
    pub fn run(&self, xs: &[&[f32]], act: Act) -> Vec<f32> {
        if let [x] = xs {
            if self.gate.gpu.is_some() && let Some(y) = act.experts(&[self.gate], &[self.up], &[self.down], x, 1) { return y; }
            let y = matvec_many(&[self.gate, self.up], x, 0);
            return self.down_of(&y[..self.gate.rows], &y[self.gate.rows..], act);
        }
        self.down_of(&matvec_rows(&self.gate, xs), &matvec_rows(&self.up, xs), act)
    }

    /// The rest of `run` once the gate and up rows are known.
    pub fn down_of(&self, g: &[f32], u: &[f32], act: Act) -> Vec<f32> {
        matvec_rows(&self.down, &act.rows(g, u).chunks_exact(self.gate.rows).collect::<Vec<_>>())
    }
}

/// The experts one token picked and their weights, best first.
pub type Picks = Vec<(usize, f32)>;

/// Sigmoid router: the bias only picks (ties to the lower index), the weight is the probability, divided by the sum of
/// the picked ones when `norm` (clamped to the smallest F16, as ggml does), times `scale`.
pub fn route_sigmoid(logits: &[f32], bias: &[f32], n_used: usize, norm: bool, scale: f32) -> Picks {
    let probs: Vec<f32> = logits.iter().map(|&l| sigmoid(l)).collect();
    let mut idx: Vec<usize> = (0..probs.len()).collect();
    idx.sort_by(|&a, &b| (probs[b] + bias[b]).total_cmp(&(probs[a] + bias[a])).then(a.cmp(&b)));
    idx.truncate(n_used);
    let sum = idx.iter().map(|&i| probs[i]).sum::<f32>().max(6.103515625e-5);
    idx.into_iter().map(|i| (i, if norm { probs[i] / sum } else { probs[i] } * scale)).collect()
}

/// The CPU's share of the experts missing from VRAM, for the decode steps and for the prompt chunks. `--cpu-frac` fixes it; 0 (also `--fixed-experts`) runs every expert on the GPU, the same numerics on every run.
#[derive(Clone)]
pub struct Balance {
    step: Share,
    chunk: Share,
    /// Which experts are in VRAM and RAM.
    cache: Option<Arc<Cache>>,
    /// The layer that ran last and the tokens of its chunk.
    last: Cell<Option<(usize, usize)>>,
}

impl Balance {
    /// `host`: the model reads its missing experts with `fetch`, so a RAM tier can hold them. `experts`: by layer, the matrices that stack its experts and the GPU the rest of the layer is on.
    pub(crate) fn new<'a>(g: &Gguf, name: &'static str, host: bool, n_layer: usize, n_expert: usize, experts: impl Iterator<Item = (usize, Option<usize>, Vec<Mat<'a>>)>) -> Self {
        let experts: Vec<_> = experts.collect();
        let cards = mat::dev::spread(&experts.iter().map(|e| e.1).collect::<Vec<_>>());
        // The kernels for whole EXL3 experts are NemoChonk's.
        let vram = experts.iter().all(|e| e.2.iter().all(|m| m.ty != crate::quant::GgmlType::EXL3));
        let stacks = experts.into_iter().zip(cards).map(|((layer, _, mats), card)| Stack { layer, card, mats, table: Table::new(n_expert) }).collect();
        let plan = Plan { name, vram, host, free_ram: true, state: mat::dev::reserve(), remember: true };
        let cache = Cache::new(g, plan, n_layer, n_expert, stacks, Arc::new(Mutex::new(())));
        if let Some(c) = &cache { c.open(); }
        Balance { cache, ..Self::uncached(n_layer) }
    }

    /// For experts that stay where they are.
    pub fn uncached(n_layer: usize) -> Self { Balance { step: Share::new("decoding", 0.5, 8 * n_layer), chunk: Share::new("prompts", 0.5, n_layer), cache: None, last: Cell::new(None) } }

    /// Before layer `il` looks for the experts that `nt` tokens picked: counts them and, when a new chunk begins, lets
    /// the cache follow the last one. No slot changes while the result lives.
    pub(crate) fn begin(&self, il: usize, nt: usize, picks: impl IntoIterator<Item = usize>) -> Option<MutexGuard<'_, ()>> {
        let c = self.cache.as_ref()?;
        let working = c.working();
        let last = self.last.replace(Some((il, nt)));
        if last.is_none_or(|(l, _)| il <= l) {
            // Without room the cache stays as it is, and what needed the room says so.
            let r = last.map_or(Ok(()), |(_, n)| c.after(n)).and_then(|_| c.before(nt));
            if let Err(e) = r { crate::say!("warning: {e:#}"); }
        }
        c.routed(il, nt, picks);
        Some(working)
    }

    /// How many of `missing` experts the CPU takes in this layer, and whether that is fixed.
    pub(crate) fn on_cpu(&self, nt: usize, missing: usize) -> (usize, bool) {
        let (share, fixed) = self.share(nt).get();
        ((share * missing as f32).round() as usize, fixed)
    }
    /// The seconds each side of a layer took, whose missing experts have `uses` in the chunk.
    pub(crate) fn took(&self, nt: usize, uses: usize, gpu: f32, cpu: f32) {
        // The rest of a prompt costs more per use than a full chunk.
        if nt > STEP && nt < 64 { return; }
        self.share(nt).took(Cost { secs: gpu.max(cpu), units: uses as f32, gpu, cpu })
    }
    fn share(&self, nt: usize) -> &Share { if nt <= STEP { &self.step } else { &self.chunk } }

    /// The bytes of experts outside VRAM. `uses`: tokens that picked each.
    pub(crate) fn fetch(&self, il: usize, nt: usize, experts: &[(usize, usize)]) -> Fetched<'_> {
        let Some(c) = &self.cache else { return Fetched::default() };
        let ids: Vec<usize> = experts.iter().map(|e| e.0).collect();
        // One long prompt must not push out what decoding keeps using.
        let keep: Vec<bool> = experts.iter().map(|&(e, uses)| nt <= 8 || uses > 1 || c.hot(il, e)).collect();
        c.fetch(il, &ids, &keep).expect("experts freed from RAM")
    }
    /// Without a RAM tier: experts whose RAM was freed are read from the file again.
    pub(crate) fn in_ram(&self, il: usize, experts: impl IntoIterator<Item = usize>) {
        if let Some(c) = &self.cache { c.in_ram(il, experts).expect("experts freed from RAM"); }
    }
    /// The page cache is all the RAM tier there is.
    fn mapped(&self) -> bool { self.cache.as_ref().is_none_or(|c| c.host.is_none()) }
}

/// Up to this many tokens take the path of a decode step.
const STEP: usize = 4;

/// The end of a `--profile` line: the VRAM cache's hits since the last one and the shares.
impl std::fmt::Display for Balance {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        use std::sync::atomic::Ordering::Relaxed;
        let ex = &mat::EX_LOOKUPS;
        write!(f, "expert cache hit {} miss {}, cpu share {:.2} (prompt chunks {:.2})", ex[0].swap(0, Relaxed), ex[1].swap(0, Relaxed), self.step.now(), self.chunk.now())
    }
}

/// The routed experts of a layer: each matrix stacks `n` of them.
#[derive(Clone, Copy)]
pub struct Experts<'a> { pub all: Ffn<'a>, pub n: usize }

/// One expert at work: its number (None: the shared one, weight 1 for every token) and its matrices.
type Job<'a> = (Option<usize>, Ffn<'a>);

impl<'a> Experts<'a> {
    pub fn load(g: &'a Gguf, il: usize, n: usize) -> Result<Self> {
        Ok(Experts { all: Ffn::load(g, il, ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"])?, n })
    }
    fn mats(&self) -> [&Mat<'a>; 3] { [&self.all.gate, &self.all.up, &self.all.down] }
    fn each(&self, f: impl Fn(&Mat<'a>) -> Mat<'a>) -> Ffn<'a> { Ffn { gate: f(&self.all.gate), up: f(&self.all.up), down: f(&self.all.down) } }
    /// Expert `e`, in VRAM when it has a slot there.
    pub fn get(&self, e: usize) -> Ffn<'a> { self.each(|m| m.expert_opt(e, self.n, false)) }
    /// Ask for the pages of expert `e` now, so that all of a layer queue on the drive together.
    pub fn prefetch(&self, e: usize) { for m in self.mats() { m.prefetch_expert(e, self.n); } }
    /// Bytes of one expert.
    pub fn bytes(&self) -> usize { self.mats().iter().map(|m| m.data.len()).sum::<usize>() / self.n }

    /// Weighted sum of the experts each token picked, [t][down rows], and whether `shared` is in it: it rides along on
    /// the GPU when there is one. 1 to 4 tokens take the decode path, more the one of a prompt chunk.
    pub fn run(&self, il: usize, bal: &Balance, picks: &[Picks], xs: &[&[f32]], act: Act, shared: Option<&Ffn<'a>>) -> (Vec<f32>, bool) {
        let (nt, nl) = (xs.len(), self.all.down.rows / self.n);
        let step = nt <= STEP;
        // Per expert, the (token, rank in the token's selection, weight) of its uses.
        let mut uses: BTreeMap<usize, Vec<(usize, usize, f32)>> = BTreeMap::new();
        for (t, p) in picks.iter().enumerate() { for (k, &(e, w)) in p.iter().enumerate() { uses.entry(e).or_default().push((t, k, w)); } }
        let ids: Vec<usize> = uses.keys().copied().collect();
        let _working = bal.begin(il, nt, picks.iter().flatten().map(|p| p.0));
        if bal.mapped() {
            if step { for &e in &ids { self.prefetch(e); } }
            // In parallel: a read-ahead call waits for the drive's queue.
            else { ids.par_iter().for_each(|&e| for m in self.mats() { m.prefetch_expert_whole(e, self.n); }); }
        }

        let found: Vec<(usize, Ffn)> = ids.iter().map(|&e| (e, self.get(e))).collect();
        // A hit has its three matrices in VRAM (each has its own slot).
        let hit = |f: &Ffn| [&f.gate, &f.up, &f.down].iter().all(|m| m.gpu.is_some());
        // The CPU takes the misses with the fewest tokens: its time grows with them, the GPU's is mostly the copy.
        let mut miss: Vec<usize> = found.iter().filter(|f| !hit(&f.1)).map(|f| f.0).collect();
        let n_miss = miss.len();
        miss.sort_by_key(|e| uses[e].len());
        let fetched = bal.fetch(il, nt, &miss.iter().map(|&e| (e, uses[&e].len())).collect::<Vec<_>>());
        let (n_cpu, fixed) = bal.on_cpu(nt, n_miss);
        let missing = miss.iter().map(|e| uses[e].len()).sum();
        miss.truncate(n_cpu);
        let (cpu, gpu): (Vec<_>, Vec<_>) = found.into_iter().partition(|f| miss.contains(&f.0));
        let cpu: Vec<Job> = cpu.into_iter().map(|(e, _)| (Some(e), self.each(|m| fetched.of(m.expert_host(e, self.n))))).collect();
        let ride = shared.filter(|_| mat::dev_info().is_some());

        let on_gpu = || {
            let t = Instant::now();
            // The upload of a miss is part of the GPU's time.
            let there = |m: Mat<'a>| if m.gpu.is_some() { m } else { fetched.of(m).staged() };
            let jobs: Vec<Job> = gpu.iter().map(|&(e, f)| (Some(e), Ffn { gate: there(f.gate), up: there(f.up), down: there(f.down) }))
                .chain(ride.map(|s| (None, *s))).collect();
            (if step { sum_step(&jobs, &uses, xs, act, nl) } else { sum_chunk(&jobs, &uses, picks, xs, act, nl) }, t.elapsed().as_secs_f32())
        };
        let on_cpu = || {
            let t = Instant::now();
            (if nt == 1 { weighted_sum(&weighted(&cpu, &uses, 0), xs[0], act, nl) } else { sum_host(&cpu, &uses, xs, act, nl) }, t.elapsed().as_secs_f32())
        };
        let ((mut mix, tg), (b, tc)) = crate::engine::overlap::join(on_gpu, on_cpu);
        for (a, b) in mix.iter_mut().zip(&b) { *a += b; }
        if !fixed && n_miss > 0 { bal.took(nt, missing, tg, tc); }
        (mix, ride.is_some())
    }
}

type Uses = BTreeMap<usize, Vec<(usize, usize, f32)>>;

/// The experts of `jobs` that token `t` uses, with its weights.
fn weighted<'a>(jobs: &[Job<'a>], uses: &Uses, t: usize) -> Vec<(Ffn<'a>, f32)> {
    jobs.iter().filter_map(|(e, f)| match e {
        None => Some((*f, 1.0)),
        Some(e) => uses[e].iter().find(|u| u.0 == t).map(|u| (*f, u.2)),
    }).collect()
}

/// `mix += w * y`
fn add(mix: &mut [f32], w: f32, y: &[f32]) { for (m, v) in mix.iter_mut().zip(y) { *m += w * v; } }

/// Weighted sum of the listed experts for one token: two batched round trips when they share a GPU, two passes of the
/// CPU pool when the integer kernels take them, else each matrix where it lives.
pub fn weighted_sum(list: &[(Ffn, f32)], x: &[f32], act: Act, nl: usize) -> Vec<f32> {
    let mut mix = vec![0f32; nl];
    let Some(first) = list.first() else { return mix };
    let nf = first.0.gate.rows;
    let gu: Vec<Mat> = list.iter().flat_map(|(f, _)| [f.gate, f.up]).collect();
    let downs: Vec<Mat> = list.iter().map(|(f, _)| f.down).collect();
    let mid = |y: Vec<f32>| -> Vec<f32> { y.chunks_exact(2 * nf).flat_map(|c| act.rows(&c[..nf], &c[nf..])).collect() };
    let dy = if gu.iter().chain(&downs).all(|m| m.gpu.is_some()) {
        matvec_many_opt(&gu, x, 0).and_then(|y| matvec_many_opt(&downs, &mid(y), nf))
    } else {
        matvec_many_cpu_shared(&gu, x).and_then(|y| { let a = mid(y); matvec_many_cpu(&downs, &a.chunks_exact(nf).collect::<Vec<_>>()) })
    };
    match dy {
        Some(dy) => for ((_, w), d) in list.iter().zip(dy.chunks_exact(nl)) { add(&mut mix, *w, d); },
        None => for (f, w) in list { add(&mut mix, *w, &f.run(&[x], act)); },
    }
    mix
}

/// Experts on the GPU for 1 to 4 tokens.
fn sum_step(jobs: &[Job], uses: &Uses, xs: &[&[f32]], act: Act, nl: usize) -> Vec<f32> {
    let nt = xs.len();
    let mut mix = vec![0f32; nt * nl];
    if jobs.is_empty() { return mix; }
    let (g, u, d): (Vec<Mat>, Vec<Mat>, Vec<Mat>) = (jobs.iter().map(|j| j.1.gate).collect(), jobs.iter().map(|j| j.1.up).collect(), jobs.iter().map(|j| j.1.down).collect());
    let same = g.iter().all(|m| m.rows == g[0].rows);
    if let Some(dy) = same.then(|| act.experts(&g, &u, &d, &xs.concat(), nt)).flatten() {
        for (t, m) in mix.chunks_exact_mut(nl).enumerate() {
            for ((e, _), dy) in jobs.iter().zip(dy.chunks_exact(nt * nl)) {
                let w = match e { None => Some(1.0), Some(e) => uses[e].iter().find(|u| u.0 == t).map(|u| u.2) };
                if let Some(w) = w { add(m, w, &dy[t * nl..(t + 1) * nl]); }
            }
        }
        return mix;
    }
    // A shared expert of another width cannot share the batch.
    let (own, other): (Vec<Job>, Vec<Job>) = jobs.iter().partition(|j| j.1.gate.rows == g[0].rows);
    for (t, m) in mix.chunks_exact_mut(nl).enumerate() {
        for js in [&own, &other] { add(m, 1.0, &weighted_sum(&weighted(js, uses, t), xs[t], act, nl)); }
    }
    mix
}

/// Experts on the CPU: each weight row is read once for all the tokens of its expert.
fn sum_host(jobs: &[Job], uses: &Uses, xs: &[&[f32]], act: Act, nl: usize) -> Vec<f32> {
    let ys: Vec<Vec<f32>> = jobs.par_iter().map(|(e, f)| f.run(&uses[&e.unwrap()].iter().map(|u| xs[u.0]).collect::<Vec<_>>(), act)).collect();
    let mut mix = vec![0f32; xs.len() * nl];
    for ((e, _), y) in jobs.iter().zip(&ys) {
        for (&(t, _, w), y) in uses[&e.unwrap()].iter().zip(y.chunks_exact(nl)) { add(&mut mix[t * nl..(t + 1) * nl], w, y); }
    }
    mix
}

/// Experts on the GPU for a prompt chunk: one round trip that returns the weighted sums, else two for all of them.
fn sum_chunk(jobs: &[Job], uses: &Uses, picks: &[Picks], xs: &[&[f32]], act: Act, nl: usize) -> Vec<f32> {
    let mut mix = vec![0f32; xs.len() * nl];
    if jobs.is_empty() { return mix; }
    // The shared expert is one more of every token, after the ones it picked.
    let k = picks.iter().map(Vec::len).max().unwrap_or(0);
    let pairs: Vec<Vec<(usize, usize, f32)>> = jobs.iter().map(|(e, _)| e.map_or_else(|| (0..xs.len()).map(|t| (t, k, 1.0)).collect(), |e| uses[&e].clone())).collect();
    let (g, u, d): (Vec<Mat>, Vec<Mat>, Vec<Mat>) = (jobs.iter().map(|j| j.1.gate).collect(), jobs.iter().map(|j| j.1.up).collect(), jobs.iter().map(|j| j.1.down).collect());
    if let Act::SwiGlu(lim) = act && let Some(y) = mat::swiglu_chunk(&g, &u, &d, &pairs, &xs.concat(), k + 1, lim) { return y; }
    let mut x = vec![];
    for p in &pairs { for _ in 0..2 { for u in p { x.extend_from_slice(xs[u.0]); } } }
    let y = matvec_rows_many(&jobs.iter().zip(&pairs).flat_map(|((_, f), p)| [(f.gate, p.len()), (f.up, p.len())]).collect::<Vec<_>>(), &x);
    let (mut a, mut at) = (Vec::with_capacity(y.len() / 2), 0);
    for ((_, f), p) in jobs.iter().zip(&pairs) {
        let n = p.len() * f.gate.rows;
        a.extend(act.rows(&y[at..at + n], &y[at + n..at + 2 * n]));
        at += 2 * n;
    }
    let y = matvec_rows_many(&d.iter().zip(&pairs).map(|(d, p)| (*d, p.len())).collect::<Vec<_>>(), &a);
    for (&(t, _, w), y) in pairs.iter().flatten().zip(y.chunks_exact(nl)) { add(&mut mix[t * nl..(t + 1) * nl], w, y); }
    mix
}

/// A mixture-of-experts layer whose router, routed experts and shared expert all read the same input.
pub struct Moe<'a> { pub router: Mat<'a>, pub bias: Vec<f32>, pub experts: Experts<'a>, pub shared: Option<Ffn<'a>> }

impl<'a> Moe<'a> {
    pub fn load(g: &'a Gguf, il: usize, n: usize) -> Result<Self> {
        Ok(Moe {
            router: Mat::load(g, &format!("blk.{il}.ffn_gate_inp.weight"))?,
            bias: mat::vec_f32(g, &format!("blk.{il}.exp_probs_b.bias"))?,
            experts: Experts::load(g, il, n)?,
            shared: g.tensors.contains_key(&format!("blk.{il}.ffn_gate_shexp.weight")).then(|| Ffn::load(g, il, ["ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"])).transpose()?,
        })
    }

    pub(crate) fn stack(&self, il: usize) -> (usize, Option<usize>, Vec<Mat<'a>>) {
        let card = self.router.gpu.filter(|&i| i != mat::dev::STAGED).map(mat::dev::gpu_of);
        (il, card, self.experts.mats().map(|m| *m).to_vec())
    }

    /// The layer on each row of `xs`. `route` picks a token's experts from its logits and the bias, and `seen` gets the
    /// picks before the experts run; `acts`: the activation of the routed experts and of the shared one. A tensor dump
    /// keeps the two apart.
    pub fn run(&self, il: usize, bal: &Balance, xs: &[&[f32]], acts: (Act, Act), route: impl Fn(&[f32], &[f32]) -> Picks + Sync, seen: impl FnOnce(&[Picks])) -> Vec<f32> {
        let tr = |name: &str, v: &[f32]| if xs.len() == 1 { crate::settings::record(name, il as i32, v) };
        let nl = self.experts.all.down.rows / self.experts.n;
        // The shared expert can ride with the routed ones when they have the same activation; else a decode step
        // computes its gate and up with the router's logits.
        let ride = self.shared.as_ref().filter(|_| acts.0 == acts.1 && !crate::settings::recording() && mat::dev_info().is_some());
        let early = self.shared.as_ref().filter(|_| ride.is_none() && xs.len() == 1);
        let y = match early {
            Some(s) => matvec_many(&[self.router, s.gate, s.up], xs[0], 0),
            None if xs.len() == 1 => matvec_many(&[self.router], xs[0], 0),
            None => matvec_rows(&self.router, xs),
        };
        let (logits, gu) = y.split_at(xs.len() * self.router.rows);
        tr("ffn_moe_logits", logits);
        let picks: Vec<Picks> = logits.par_chunks_exact(self.router.rows).map(|l| route(l, &self.bias)).collect();
        seen(&picks);
        let (mut mix, has_shared) = self.experts.run(il, bal, &picks, xs, acts.0, ride);
        tr("ffn_moe_out", &mix);
        if let Some(s) = self.shared.as_ref().filter(|_| !has_shared) {
            let y = if early.is_some() { s.down_of(&gu[..s.gate.rows], &gu[s.gate.rows..], acts.1) } else { s.run(xs, acts.1) };
            tr("ffn_shexp", &y);
            debug_assert_eq!(y.len(), xs.len() * nl);
            add(&mut mix, 1.0, &y);
        }
        mix
    }
}

/// The feed-forward block of a layer.
pub enum Block<'a> { Dense(Ffn<'a>), Moe(Moe<'a>) }

impl<'a> Block<'a> {
    pub fn load(g: &'a Gguf, il: usize, dense: bool, n_expert: usize) -> Result<Self> {
        Ok(if dense { Block::Dense(Ffn::load(g, il, ["ffn_gate", "ffn_up", "ffn_down"])?) } else { Block::Moe(Moe::load(g, il, n_expert)?) })
    }
    /// The layer's experts for `Balance::new`.
    pub(crate) fn stack(&self, il: usize) -> Option<(usize, Option<usize>, Vec<Mat<'a>>)> { self.moe().map(|m| m.stack(il)) }
    pub fn moe(&self) -> Option<&Moe<'a>> { match self { Block::Moe(m) => Some(m), Block::Dense(_) => None } }
    /// The block on each row of `xs`; `acts`: the activation of the routed experts, and of the shared or dense FFN.
    pub fn run(&self, il: usize, bal: &Balance, xs: &[Vec<f32>], acts: (Act, Act), route: impl Fn(&[f32], &[f32]) -> Picks + Sync, seen: impl FnOnce(&[Picks])) -> Vec<f32> {
        let xs: Vec<&[f32]> = xs.iter().map(Vec::as_slice).collect();
        match self {
            Block::Dense(f) => f.run(&xs, acts.1),
            Block::Moe(m) => m.run(il, bal, &xs, acts, route, seen),
        }
    }
}
