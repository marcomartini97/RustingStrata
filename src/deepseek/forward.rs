//! DeepSeek-V4.1 layer-major prefill and decode, with shared compressed
//! keys and per-query sparse selections for CSA and HCA.
mod index;
mod kv;
mod moe;
mod pages;
mod placement;
pub(crate) use placement::HostLookup;
use kv::Gkv;
use super::mat::{Mat, matvec_many, matvec_rows, matvec_rows_many, vec_f32};
use super::ops::*;
use super::host_prefill as host;
use super::{AttnKind, DsConfig};
use crate::gguf::Gguf;
use anyhow::Result;
use std::sync::{Arc, Mutex};

// Opt-in shape evidence contains positions and dimensions only.
fn shape(pos: usize, layer: usize, op: &str, rows: usize, width: usize) {
    static LOG: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var_os("STRATA_DS_SHAPES").is_some());
    if *LOG { eprintln!("DS_SHAPE {pos} {layer} {op} {rows} {width}"); }
}

struct Hcw<'a> {
    f: Mat<'a>,
    base: Vec<f32>,
    scale: Vec<f32>,
}

struct CompW<'a> {
    kv: Mat<'a>,
    gate: Option<Mat<'a>>,
    norm: Vec<f32>,
    index_k: Mat<'a>,
    index_norm: Vec<f32>,
}

struct Layer<'a> {
    attn_norm: Vec<f32>,
    sinks: Vec<f32>,
    q_a_norm: Vec<f32>,
    kv_a_norm: Vec<f32>,
    wq_a: Mat<'a>,
    wq_b: Mat<'a>,
    wkv: Mat<'a>,
    wo_a: Mat<'a>,
    wo_b: Mat<'a>,
    hc_attn: Hcw<'a>,
    hc_ffn: Hcw<'a>,
    ffn_norm: Vec<f32>,
    gate_inp: Mat<'a>,
    bias: Vec<f32>,
    vision_bias: Option<Vec<f32>>,
    gexps: Mat<'a>,
    uexps: Mat<'a>,
    dexps: Mat<'a>,
    banks: Option<crate::cpu_moe::ExpertBanks<'a>>,
    gsh: Mat<'a>,
    ush: Mat<'a>,
    dsh: Mat<'a>,
    comp: Option<CompW<'a>>,
    index: Option<index::Query<'a>>,
    engram: Option<(Mat<'a>, Vec<f32>)>,
    rope: Rope,
}

#[derive(Default)]
struct Cache {
    raw: std::collections::VecDeque<kv::Key>,
    comp: Vec<kv::Key>,
    pend_v: Vec<f32>,
    pend_s: Vec<f32>,
    index: index::Index,
}

impl Cache {
    /// CSA combines two rows. Keep only the first across chunk boundaries
    /// and reuse its allocation for the result. HCA needs no pooling.
    fn pool_pair(&mut self, values: &[f32], gates: &[f32]) -> Option<&[f32]> {
        if self.pend_s.is_empty() {
            self.pend_v.clear();
            self.pend_v.extend_from_slice(values);
            self.pend_s.extend_from_slice(gates);
            return None;
        }
        for ((v, &x), (&a, &b)) in self.pend_v.iter_mut().zip(values).zip(self.pend_s.iter().zip(gates)) {
            let max = a.max(b);
            let (u, w) = ((a - max).exp(), (b - max).exp());
            let sum = u + w;
            *v = u / sum * *v + w / sum * x;
        }
        self.pend_s.clear();
        Some(&self.pend_v)
    }
}

// Source layers can feed attention on several cards. Replicate each row once per reader.
fn readers(card: &[usize], sources: &[i32], device: usize) -> Vec<bool> {
    let mut reads = vec![false; card.len()];
    for (&d, &src) in card.iter().zip(sources) {
        if d == device && src >= 0 { reads[src as usize] = true; }
    }
    reads
}

fn auto_chunk(pos: usize, window: usize, top_k: usize, min: usize, max: usize) -> usize {
    // Selection caps each attention list even at maximum context.
    let width = pos.saturating_add(max).min(top_k).saturating_add(window).saturating_add(1);
    ((64 << 20) / size_of::<u32>() / width).clamp(min, max)
}

#[test]
fn prefill_scales_with_history() {
    assert_eq!(auto_chunk(0, 128, 512, 16, 512), 512);
    assert_eq!(auto_chunk(131072, 128, 512, 16, 512), 512);
    assert_eq!(auto_chunk(1048576, 128, 1048576, 16, 512), 16);
}

#[cfg(test)]
fn retain_window<T>(rows: &mut Vec<T>, window: usize) {
    rows.drain(..rows.len().saturating_sub(window));
}

// At chunk entry the previous window is still present. Positions in RoPE and
// compressor state stay absolute even after old raw keys are discarded.
fn raw_range(start: usize, pos: usize, window: usize) -> std::ops::Range<usize> {
    let base = start.saturating_sub(window);
    (pos + 1).saturating_sub(window) - base..pos + 1 - base
}
/// Image marker for prefill_images. Outside the vocabulary so an image also breaks the next text n-gram.
pub const IMAGE: u32 = u32::MAX;

pub struct DsModel<'a> {
    pub cfg: DsConfig,
    pub chunk: Option<usize>,
    turbo4: bool,
    tok_embd: Mat<'a>,
    out_norm: Vec<f32>,
    out_w: Mat<'a>,
    engram_tab: Option<Mat<'a>>,
    layers: Arc<[Layer<'a>]>,
    // Expert handles must stay valid through the whole FFN. Attention can
    // also evict experts when growing device KV, so both take this lock.
    expert_guard: Arc<Mutex<()>>,
    decode_cpu: Mutex<crate::cpu_moe::DecodeExpertScratch>,
    prefill_cpu: Mutex<crate::cpu_moe::MultiExpertScratch>,
    cache: Vec<Cache>,
    /// The keys on each GPU (`mla_attn`), a layer's on the GPU of its matrices; empty: attention on the CPU (no
    /// GPU, or `STRATA_DS_CPU_ATTN`).
    gkv: Vec<Box<Gkv>>,
    /// The GPU of each layer's attention.
    card: Vec<usize>,
    pub toks: Vec<u32>,
    pub trace: bool,
    /// The share of the VRAM-cache misses the CPU computes (`share`), tuned each layer by `balance`.
    cpu_share: [std::cell::Cell<f32>; 2],
    fixed_share: Option<f32>,
    // When the routed cache cannot hold a single decode step, give
    // each layer a share and avoid cycling those slots on every token.
    small_cache: Option<usize>,
    lookup: Option<Arc<Mutex<placement::Lookup>>>,
    /// Host copies of the routed experts that miss VRAM, when the model exceeds RAM (`host`).
    host: Option<Arc<crate::host_cache::HostCache>>,
    /// Earlier points of the sequence to continue from after it went further (`mark`, `resume`).
    snaps: Vec<kv::Snap>,
    host_ws: host::Workspace,
    prefill_chain_enabled: bool,
}

fn act(gate: f32, up: f32, limit: f32) -> f32 {
    if limit > 1e-6 { swiglu_clamp(gate, up, limit) } else { gate / (1.0 + (-gate).exp()) * up }
}

impl<'a> DsModel<'a> {
    pub fn new(g: &'a Gguf) -> Result<Self> { Self::load(g, false) }

    /// Interactive and served sessions can reuse aggregate routing counts.
    /// Benchmarks and direct library users start fresh unless opted in.
    pub fn for_inference(g: &'a Gguf) -> Result<Self> { Self::load(g, true) }

    fn load(g: &'a Gguf, remember: bool) -> Result<Self> {
        let cfg = DsConfig::from_gguf(g)?;
        let mode = crate::cuda::kv_mode();
        let turbo4 = mode == 4;
        anyhow::ensure!(!turbo4 || cfg.head_dim % 128 == 0, "DeepSeek Turbo4 requires head_dim divisible by 128");
        if !matches!(mode, 0 | 4) {
            crate::say!("DeepSeek has a shared key/value row. Only f16 and turbo4 are supported, using the default cache.");
        }
        let rope_for = |k: AttnKind| match k {
            AttnKind::Window => Rope::new(cfg.rope_base, 1.0, 0.0, cfg.n_rot, 0, cfg.yarn_beta_fast, cfg.yarn_beta_slow),
            _ => Rope::new(cfg.compress_rope_base, 1.0 / cfg.yarn_factor, 1.0, cfg.n_rot, cfg.yarn_orig_ctx as u32, cfg.yarn_beta_fast, cfg.yarn_beta_slow),
        };
        let mut sizes = vec![0; cfg.n_layer];
        for (name, tensor) in &g.tensors {
            if tensor.dims.len() != 2 || name.contains("_exps") { continue; }
            if let Some(il) = name.strip_prefix("blk.").and_then(|s| s.split('.').next()?.parse::<usize>().ok()) {
                if let Some(size) = sizes.get_mut(il) { *size += g.bytes(tensor).len(); }
            }
        }
        super::mat::dev::init(Some(&sizes));
        let mut layers = vec![];
        for (il, size) in sizes.into_iter().enumerate() {
            super::mat::dev_pick(size);
            let m = |n: &str| Mat::load(g, &format!("blk.{il}.{n}"));
            let v = |n: &str| vec_f32(g, &format!("blk.{il}.{n}"));
            let hcw = |s: &str| -> Result<Hcw> { Ok(Hcw { f: m(&format!("hc_{s}_fn.weight"))?, base: v(&format!("hc_{s}_base.weight"))?, scale: v(&format!("hc_{s}_scale.weight"))? }) };
            let comp = if cfg.kv_src[il] == il as i32 {
                Some(CompW {
                    kv: m("attn_compressor_kv.weight")?,
                    gate: if cfg.attn[il] == AttnKind::Csa { Some(m("attn_compressor_gate.weight")?) } else { None },
                    norm: v("attn_compressor_norm.weight")?,
                    index_k: m("indexer.attn_k.weight")?,
                    index_norm: v("indexer.k_norm.weight")?,
                })
            } else { None };
            let index = if cfg.topk_src[il] == il as i32 {
                Some(index::Query { q: m("indexer.attn_q_b.weight")?, weights: m("indexer.proj.weight")? })
            } else { None };
            let engram = if cfg.engram_index(il).is_some() { Some((m("engram_kv.weight")?, v("engram_gate.weight")?)) } else { None };
            let gexps = m("ffn_gate_exps.weight")?;
            let uexps = m("ffn_up_exps.weight")?;
            let dexps = m("ffn_down_exps.weight")?;
            let banks = if g.moe.no_fused || std::env::var_os("STRATA_CPU_REF").is_some() { None } else {
                let ts = [gexps, uexps, dexps].map(|m| crate::weights::Tensor {
                    ty: m.ty, rows: m.rows, cols: m.cols, data: m.data, scale: m.scale,
                });
                crate::cpu_moe::ExpertBanks::checked(ts, cfg.n_expert, cfg.clamp_exp[il])
            };
            layers.push(Layer {
                attn_norm: v("attn_norm.weight")?, sinks: v("attn_sinks.weight")?, q_a_norm: v("attn_q_a_norm.weight")?, kv_a_norm: v("attn_kv_a_norm.weight")?,
                wq_a: m("attn_q_a.weight")?, wq_b: m("attn_q_b.weight")?, wkv: m("attn_kv.weight")?, wo_a: Mat::load_groups(g, &format!("blk.{il}.attn_output_a.weight"), cfg.o_groups)?, wo_b: m("attn_output_b.weight")?,
                hc_attn: hcw("attn")?, hc_ffn: hcw("ffn")?, ffn_norm: v("ffn_norm.weight")?, gate_inp: m("ffn_gate_inp.weight")?, bias: v("exp_probs_b.bias")?,
                vision_bias: g.tensors.contains_key(&format!("blk.{il}.exp_probs_b_vl.bias"))
                    .then(|| v("exp_probs_b_vl.bias")).transpose()?,
                gexps, uexps, dexps, banks,
                gsh: m("ffn_gate_shexp.weight")?, ush: m("ffn_up_shexp.weight")?, dsh: m("ffn_down_shexp.weight")?,
                comp, index, engram, rope: rope_for(cfg.attn[il]),
            });
        }
        let engram_tab = if cfg.engram.is_some() { Some(Mat::load_host(g, "per_layer_token_embd.weight")?) } else { None };
        // A token reads a few scattered rows of this table: MADV_RANDOM, so a page fault reads its page and not a
        // readahead window around it (as the n-gram table in `model.rs`). Nothing when the model fits in RAM.
        // A separate n-gram shard is excluded from the weight budget and
        // may remain on disk even when every expert fits in RAM.
        if let Some(t) = &engram_tab { pages::random_access(t.data); }
        let n = cfg.n_layer;
        let vd = cfg.head_dim.next_multiple_of(64);
        let card: Vec<usize> = layers.iter().map(|l| match l.wq_b.gpu { Some(i) if i != super::mat::dev::STAGED => super::mat::dev::gpu_of(i), _ => 0 }).collect();
        let on = super::mat::dev_info().is_some() && std::env::var_os("STRATA_DS_CPU_ATTN").is_none() && vd <= 512 && cfg.n_head % 4 == 0;
        let gkv = (0..if on { card.iter().max().map_or(1, |c| c + 1) } else { 0 })
            .map(|d| Box::new(Gkv::new(readers(&card, &cfg.kv_src, d), vd, vd + cfg.n_head, turbo4))).collect();
        let mut m = DsModel {
            tok_embd: Mat::load_host(g, "token_embd.weight")?, out_norm: vec_f32(g, "output_norm.weight")?, out_w: Mat::load(g, "output.weight")?,
            engram_tab, layers: layers.into(), expert_guard: Arc::default(), cache: (0..n).map(|_| Cache::default()).collect(), toks: vec![], trace: std::env::var("STRATA_DS_TRACE").is_ok(), cfg,
            decode_cpu: Mutex::new(crate::cpu_moe::DecodeExpertScratch::new()),
            prefill_cpu: Mutex::new(crate::cpu_moe::MultiExpertScratch::new()),
            chunk: None, turbo4, small_cache: None, lookup: None, host: None, cpu_share: [0.5, 0.5].map(std::cell::Cell::new), gkv, card, snaps: vec![],
            fixed_share: std::env::var("STRATA_DS_CPU_SHARE").ok().and_then(|s| s.parse::<f32>().ok())
                .map(|s| s.clamp(0.0, 1.0)).or(std::env::var_os("STRATA_FIXED_EXPERTS").map(|_| 0.0)),
            host_ws: Default::default(),
            prefill_chain_enabled: on && !turbo4 && host::enabled("STRATA_DS_PREFILL_CHAIN")
                && super::mat::dev::get().is_some_and(|g| g.lock().unwrap().chain_enabled()),
        };
        let groups: Vec<_> = m.layers.iter().map(|l| {
            let local = l.gsh.gpu.filter(|&id| id != super::mat::dev::STAGED).map(super::mat::dev::gpu_of);
            (l.gexps.data.as_ptr() as usize, l.gexps.data.len() + l.uexps.data.len() + l.dexps.data.len(), local)
        }).collect();
        super::mat::plan_deepseek(&groups);
        let budget = super::mat::budget_left();
        m.lookup = placement::Lookup::for_model(g, &m.layers, m.cfg.n_expert, budget, remember);
        m.prime_lookup();
        m.host = m.host_cache(g);
        m.warm_host();
        let active = groups.iter().map(|g| g.1 / m.cfg.n_expert * m.cfg.n_used).sum::<usize>();
        if budget < active && super::mat::dev_info().is_some() && std::env::var_os("STRATA_DS_LFU").is_none()
            && std::env::var_os("STRATA_DS_LRU").is_none() {
            m.small_cache = Some(budget);
            for share in &m.cpu_share { share.set(0.8); }
            crate::say!("DeepSeek routed experts: {} MiB cache for {} MiB per step, reserving slots across layers", budget >> 20, active >> 20);
            // With a fast host and one undersized card, streaming a cold
            // expert over PCIe competes with the CPU for the same pages.
            // Leave VRAM hits and shared experts on that card. Keep the
            // adaptive split on multiple cards and slower host paths.
            #[cfg(target_arch = "x86_64")]
            if m.fixed_share.is_none() && !crate::weights::fits_ram()
                && m.layers.iter().all(|l| l.banks.is_some())
                && std::arch::is_x86_feature_detected!("avx512vnni")
                && rayon::current_num_threads() >= 16 && super::mat::device_ids().len() == 1 {
                m.fixed_share = Some(1.0);
                crate::say!("DeepSeek routed experts: using the fused CPU kernels for VRAM misses (STRATA_DS_CPU_SHARE to override)");
            }
        }
        if turbo4 {
            crate::say!("DeepSeek KV: turbo4, {} bytes per shared key/value row", m.kv_row_bytes());
        }
        Ok(m)
    }

    /// The host expert cache (`HostCache::for_model`).
    fn host_cache(&self, g: &Gguf) -> Option<Arc<crate::host_cache::HostCache>> {
        let n = self.cfg.n_expert;
        let lens = self.layers.iter().flat_map(|l| [l.gexps, l.uexps, l.dexps].map(|m| m.data.len() / n))
            .flat_map(|len| std::iter::repeat_n(len, n)).collect::<Vec<_>>();
        crate::host_cache::HostCache::for_model(g, &lens, "DeepSeek").map(Arc::new)
    }

    /// Share the mmap and uploaded matrices, never the KV rows or their device
    /// cache keys (the stable address of each boxed Gkv).
    pub fn new_slot(&self) -> Self {
        let n = self.cfg.n_layer;
        Self {
            cfg: self.cfg.clone(), chunk: self.chunk, turbo4: self.turbo4, tok_embd: self.tok_embd,
            out_norm: self.out_norm.clone(), out_w: self.out_w, engram_tab: self.engram_tab,
            decode_cpu: Mutex::new(crate::cpu_moe::DecodeExpertScratch::new()),
            prefill_cpu: Mutex::new(crate::cpu_moe::MultiExpertScratch::new()),
            layers: self.layers.clone(), expert_guard: self.expert_guard.clone(),
            cache: (0..n).map(|_| Cache::default()).collect(), toks: vec![],
            trace: self.trace, small_cache: self.small_cache, lookup: self.lookup.clone(), host: self.host.clone(), cpu_share: self.cpu_share.clone(), fixed_share: self.fixed_share, card: self.card.clone(), snaps: vec![],
            host_ws: Default::default(), prefill_chain_enabled: self.prefill_chain_enabled,
            gkv: self.gkv.iter().map(|g| Box::new(Gkv::new(g.reads.clone(), g.vd, g.w, g.turbo4))).collect(),
        }
    }

    /// Actual attention cache format, independent of the requested device.
    pub fn kv_format(&self) -> &'static str {
        if self.turbo4 { "turbo4" } else if self.gkv.is_empty() { "f32" } else { "f16" }
    }

    pub fn kv_row_bytes(&self) -> usize {
        if self.gkv.is_empty() && !self.turbo4 { return 4 * self.cfg.head_dim; }
        let vd = self.cfg.head_dim.next_multiple_of(64);
        2 * super::mat::key_words(vd + self.cfg.n_head, vd, self.turbo4)
    }

    /// The GPU of each layer's attention (its key rows live there).
    pub fn attn_cards(&self) -> &[usize] { &self.card }

    /// Forget the whole sequence (new conversation).
    pub fn reset(&mut self) {
        self.cache.iter_mut().for_each(|c| *c = Cache::default());
        for g in &mut self.gkv { g.reset(); }
        self.toks.clear();
        self.snaps.clear();
    }

    fn tr(&self, name: &str, il: i32, v: &[f32]) {
        if let Ok(dir) = std::env::var("STRATA_DS_DUMP") {
            use std::io::Write;
            let fname = if il < 0 { format!("{dir}/{name}.f32") } else { format!("{dir}/{name}-{il}.f32") };
            let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::OpenOptions::new().create(true).append(true).open(fname).unwrap().write_all(&bytes).unwrap();
        }
        if self.trace {
            let n = v.len();
            let f = |i: usize| format!("{:12.4}", v[i]);
            eprintln!("TRACE {name}-{il} [{} {} {} ... {} {} {}] sum={:.6}", f(0), f(1), f(2), f(n - 3), f(n - 2), f(n - 1), v.iter().sum::<f32>());
        }
    }

    /// The hashed Engram table rows of the token at `pos` (layer slot `e`): the input of `engram_kv`.
    fn engram_rows(en: &super::EngramConfig, tab: Mat, tokens: &[u32], e: usize, pos: usize, rows: &mut [f32], parallel: bool) {
        use rayon::prelude::*;
        let (ng, nh) = (en.ngram, en.heads_per_ngram);
        let ncol = (ng - 1) * nh;
        let cid = |t: u32| -> i64 { en.token_map.get(t as usize).map_or(-1, |&c| c as i64) };
        let pad = en.token_map[en.pad_id] as u64;
        let mut blocked = false;
        let mut rolling = 0u64;
        let mut ids = Vec::with_capacity(ncol);
        for o in 0..ng {
            let c = pos.checked_sub(o).map_or(-1, |i| cid(tokens[i]));
            blocked |= c < 0;
            let token = if blocked { pad } else { c as u64 };
            rolling ^= token.wrapping_mul(en.multipliers[e * ng + o]);
            if o == 0 { continue; }
            for h in 0..nh {
                let col = (o - 1) * nh + h;
                let id = rolling % en.primes[e * ncol + col] + en.offsets[e * ncol + col];
                ids.push(id as usize);
            }
        }
        let read = |(row, id): (&mut [f32], usize)| tab.row_into(id, row);
        if parallel {
            rows.par_chunks_exact_mut(en.head_dim).zip(ids).for_each(read);
        } else {
            rows.chunks_exact_mut(en.head_dim).zip(ids).for_each(read);
        }
    }

    /// Add the gated Engram value `kv` (`engram_kv` of the token's rows) to the streams `x`.
    fn engram_apply(&self, il: usize, kv: &[f32], x: &mut [f32]) {
        let gatew = &self.layers[il].engram.as_ref().unwrap().1;
        let n = self.cfg.n_embd;
        let (mut xn, mut kn) = (vec![0f32; n], vec![0f32; n]);
        for s in 0..4 {
            rms_norm(&x[s * n..(s + 1) * n], self.cfg.eps, &mut xn);
            rms_norm(&kv[s * n..(s + 1) * n], self.cfg.eps, &mut kn);
            let dot = (0..n).map(|j| xn[j] * kn[j] * gatew[s * n + j]).sum::<f32>() / (n as f32).sqrt();
            let g = 1.0 / (1.0 + (-(dot.signum() * dot.abs().max(1e-6).sqrt())).exp());
            for j in 0..n {
                x[s * n + j] += kv[4 * n + j] * g;
            }
        }
    }

    /// The mix reads the four streams, while the projections all read the
    /// same normalized collapse. Pack both inputs once and batch the jobs.
    fn hc_mix(&self, h: &Hcw<'a>, xs: &[Vec<f32>], extra: &[Mat<'a>], nrms: &[Vec<f32>]) -> (Vec<Hc>, Vec<Vec<f32>>) {
        use super::mat::dev;
        use rayon::prelude::*;
        let (nt, sw, n) = (xs.len(), h.f.cols, self.cfg.n_embd);
        let mats = std::iter::once(h.f).chain(extra.iter().copied()).collect::<Vec<_>>();
        let mut ys = mats.iter().map(|m| Vec::with_capacity(nt * m.rows)).collect::<Vec<_>>();
        let gpu = mats.iter().all(|m| m.gpu.is_some()).then(dev::get).flatten();
        let stride = (sw + n).max(mats.iter().map(|m| m.rows).sum());
        let cap = (dev::SCRATCH / stride).max(1);
        let tile = if nt > cap && cap >= 32 { cap / 32 * 32 } else { nt.min(cap) };
        let mut x = Vec::with_capacity(tile * (sw + n));
        for (streams, normalized) in xs.chunks(tile).zip(nrms.chunks(tile)) {
            let count = streams.len();
            x.clear();
            x.resize(count * sw, 0.0);
            let eps = self.cfg.eps;
            if count * sw >= 65536 {
                x.par_chunks_exact_mut(sw).zip(streams).for_each(|(o, stream)| rms_norm(stream, eps, o));
            } else {
                for (o, stream) in x.chunks_exact_mut(sw).zip(streams) { rms_norm(stream, eps, o); }
            }
            if let Some(dev) = gpu {
                for row in normalized { x.extend_from_slice(row); }
                let jobs = mats.iter().enumerate().map(|(i, &m)| (m, count, if i == 0 { 0 } else { sw * count })).collect::<Vec<_>>();
                let tg = std::time::Instant::now();
                let projected = dev.lock().unwrap().rows_at(&jobs, &x);
                prof(8, tg);
                if let Some(y) = projected {
                    let mut at = 0;
                    for (dst, m) in ys.iter_mut().zip(&mats) {
                        dst.extend_from_slice(&y[at..at + count * m.rows]);
                        at += count * m.rows;
                    }
                    continue;
                }
            }
            ys[0].extend(matvec_rows(&h.f, &x[..sw * count].chunks_exact(sw).collect::<Vec<_>>()));
            let shared = normalized.iter().map(Vec::as_slice).collect::<Vec<_>>();
            for (dst, m) in ys[1..].iter_mut().zip(extra) { dst.extend(matvec_rows(m, &shared)); }
        }
        let mixes = ys.remove(0);
        let (eps, iters) = (self.cfg.hc_eps, self.cfg.hc_iters);
        let coefficients = |m: &[f32]| hc_coeffs(m, &h.scale, &h.base, eps, iters);
        let mix = if nt >= 32 { mixes.par_chunks_exact(24).map(coefficients).collect() }
            else { mixes.chunks_exact(24).map(coefficients).collect() };
        (mix, ys)
    }

    /// The matrices that read attention's normed row: wq_a, wkv and the compressor's kv and gate.
    fn first(&self, il: usize) -> Vec<Mat<'a>> {
        let l = &self.layers[il];
        let mut first = vec![l.wq_a, l.wkv];
        if let Some(cw) = &l.comp { first.push(cw.kv); first.extend(cw.gate); }
        first
    }

    /// Attention of layer `il` for `nt` tokens at `p0..`, given `ys`, the matrices of `first` on their normed rows:
    /// their outputs, token after token.
    fn attention(&mut self, il: usize, p0: usize, x: &[Vec<f32>], ys: Vec<Vec<f32>>, angles: &[f32]) -> Vec<f32> {
        use rayon::prelude::*;
        let nt = x.len();
        let profile = nt > 1 && std::env::var_os("STRATA_DS_PROF").is_some();
        let mut last = profile.then(std::time::Instant::now);
        let mut elapsed = || last.as_mut().map_or(0.0, |t| {
            let now = std::time::Instant::now();
            let ms = (now - *t).as_secs_f64() * 1e3;
            *t = now;
            ms
        });
        let cfg = &self.cfg;
        let (nh, hd, ql) = (cfg.n_head, cfg.head_dim, cfg.q_lora);
        let l = &self.layers[il];
        let rot = cfg.n_rot;
        let cs = |t: usize| &angles[t * rot..(t + 1) * rot];
        shape(p0, il, "q_norm", nt, ql);
        shape(p0, il, "kv_norm", nt, hd);
        if l.comp.is_some() {
            shape(p0, il, "compressor", ys[2].len() / hd, hd);
            if let Some(gate) = ys.get(3) { shape(p0, il, "compressor_gate", gate.len() / hd, hd); }
        }
        // hc_mix already returns contiguous token rows for each projection.
        let mut qr = vec![0.0; nt * ql];
        for (src, dst) in ys[0].chunks_exact(ql).zip(qr.chunks_exact_mut(ql)) {
            rms_norm_w(src, &l.q_a_norm, cfg.eps, dst);
        }
        if nt == 1 { self.tr("qr_norm", il as i32, &qr); }

        // The cache, token after token: the raw row, and on source layers the compressor's pending rows.
        let src = cfg.kv_src[il].max(0) as usize;
        let ratio = match cfg.attn[il] { AttnKind::Window => 0, AttnKind::Csa => 2, AttnKind::Hca => 1 };
        let previous = self.cache[il].comp.len();
        // Keep only the retained sliding window before appending this chunk so `raw_range(p0, ..)` matches even when grouped chunks visit a layer consecutively.
        let keep = self.cfg.window;
        let cur_raw = self.cache[il].raw.len();
        if cur_raw > keep { self.cache[il].raw.drain(..cur_raw - keep); }
        let t_attn = std::time::Instant::now();
        for (t, kv0_pre) in ys[1].chunks_exact(hd).enumerate() {
            let mut kv = vec![0f32; hd];
            rms_norm_w(&kv0_pre[..hd], &self.layers[il].kv_a_norm, self.cfg.eps, &mut kv);
            self.layers[il].rope.apply_row(&mut kv, cs(t), false);
            if nt == 1 { self.tr("kv", il as i32, &kv); }
            if let Some(cw) = &self.layers[il].comp {
                let values = &ys[2][t * hd..(t + 1) * hd];
                let c = &mut self.cache[il];
                let g = c.comp.len();
                let comp = if cw.gate.is_some() {
                    c.pool_pair(values, &ys[3][t * hd..(t + 1) * hd])
                } else { Some(values) };
                if let Some(comp) = comp {
                    let mut row = vec![0f32; hd];
                    rms_norm_w(comp, &cw.norm, self.cfg.eps, &mut row);
                    if nt == 1 { self.tr("comp_latent", il as i32, &row); }
                    self.cache[il].index.pending.extend_from_slice(&row);
                    // A pair split across batches starts before this angle table.
                    if let Some(t0) = (g * ratio).checked_sub(p0) {
                        l.rope.apply_row(&mut row, cs(t0), false);
                    } else {
                        l.rope.apply(&mut row, g * ratio, false);
                    }
                    let row = kv::Key::new(row, self.turbo4);
                    for g in &mut self.gkv {
                        if g.reads[il] { g.append(il, &row); }
                    }
                    self.cache[il].comp.push(row);
                }
            }
            let kv = kv::Key::new(kv, self.turbo4);
            if let Some(g) = self.gkv.get_mut(self.card[il]) { g.raw(il, p0 + t, &kv); }
            self.cache[il].raw.push_back(kv);
        }
        if l.comp.is_some() { shape(p0, il, "compressor_norm", self.cache[il].comp.len() - previous, hd); }
        if l.index.is_some() { self.index(il, p0, ratio, x, &qr, angles); }
        prof(10, t_attn);
        let keys = (p0 + nt).min(self.cfg.window) + (p0 + nt).checked_div(ratio).unwrap_or(0).min(self.cache[src].comp.len());
        shape(p0, il, "key_list_with_sink", nt, 1 + keys);
        shape(p0, il, "attention", qr.len() / ql, nh * hd);
        let optimize = nt > 1 && !self.trace && std::env::var_os("STRATA_DS_DUMP").is_none();
        if self.prefill_chain_enabled && optimize && nt == 512 {
            let result = self.prefill_chain(il, p0, &qr);
            if host::enabled("STRATA_DS_PROF") {
                eprintln!("DS_PREFILL_CHAIN {p0} {il} {nt} {}", result.is_some() as u8);
            }
            if let Some(y) = result {
                shape(p0, il, "wo_a", nt, nh * hd / self.cfg.o_groups);
                shape(p0, il, "wo_b", nt, self.layers[il].wo_b.cols);
                return y;
            }
        }
        let fast = optimize && !self.turbo4 && host::enabled("STRATA_DS_PREFILL_HOST");
        if fast && !self.gkv.is_empty() {
            let cfg = &self.cfg;
            let l = &self.layers[il];
            let nr = l.rope.n_dims;
            let cs_host = host::coefficients(&l.rope, p0, nt);
            let d = self.card[il];
            let groups: Vec<_> = (0..cfg.o_groups).map(|g| l.wo_a.group(g, cfg.o_groups)).collect();
            if let Some((idx, ns, cnt)) = self.key_lists(il, p0, nt) {
                let g = &mut self.gkv[d];
                let result = self.host_ws.project(d, &**g as *const Gkv as usize, g.sent, &g.rows,
                    &idx, ns, &cnt, &qr, l.wq_b, &groups, nh, hd, g.w, g.vd, nr, &cs_host);
                if host::enabled("STRATA_DS_PROF") {
                    eprintln!("DS_HOST_PREFILL {p0} {il} {nt} {}", result.is_some() as u8);
                }
                if let Some(oa) = result {
                    g.uploaded();
                    shape(p0, il, "wo_a", nt, nh * hd / cfg.o_groups);
                    shape(p0, il, "wo_b", nt, l.wo_b.cols);
                    return rows(&[l.wo_b], &oa.chunks_exact(l.wo_b.cols).collect::<Vec<_>>()).swap_remove(0);
                }
            }
        }
        // Keep the expanded queries and heads on the attention GPU.
        if !self.trace && std::env::var_os("STRATA_DS_DUMP").is_none() && let Some(y) = self.attn_chain(il, p0, &qr, angles) {
            shape(p0, il, "wo_a", nt, nh * hd / self.cfg.o_groups);
            shape(p0, il, "wo_b", nt, self.layers[il].wo_b.cols);
            return y;
        }
        let l = &self.layers[il];
        let prep_ms = elapsed();
        let mut q = rows(&[l.wq_b], &qr.chunks_exact(ql).collect::<Vec<_>>()).swap_remove(0);
        if nt > 1 {
            q.par_chunks_exact_mut(nh * hd).enumerate().for_each(|(t, qt)| {
                for h in qt.chunks_exact_mut(hd) { l.rope.apply_row(h, cs(t), false); }
            });
        } else {
            for h in q.chunks_exact_mut(hd) { l.rope.apply_row(h, cs(0), false); }
        }
        if nt == 1 { self.tr("q", il as i32, &q); }
        let query_ms = elapsed();
        let gpu = self.attn_gpu(il, p0, &q);
        let device_ms = elapsed();
        let path = if gpu.is_some() { "gpu" } else if self.gkv.is_empty() { "cpu" } else { "cpu-fallback" };

        let cfg = &self.cfg;
        let l = &self.layers[il];
        let (raw, comp) = (&self.cache[il].raw, &self.cache[src].comp);
        let selection = usize::try_from(cfg.topk_src[il]).ok().map(|i| &self.cache[i].index);
        let scale = 1.0 / (hd as f32).sqrt();
        // Token t sees the raw rows of its window and the compressed rows complete by its position (src <= il, so
        // the source layer has already run this chunk). Every (token, head) is independent: spread over the cores.
        let mut out = vec![0f32; nt * nh * hd];
        if let Some(y) = gpu {
            out.par_chunks_mut(hd).enumerate().for_each(|(i, o)| {
                o.copy_from_slice(&y[i * (y.len() / (nt * nh))..][..hd]);
                l.rope.apply_row(o, cs(i / nh), true);
            });
        } else {
            // Unpack a row once for all heads and queries. After sparse selection
            // there is no need to expand the entire compressed history.
            let raw = raw.iter().map(kv::Key::unpack).collect::<Vec<_>>();
            let mut unpacked = std::collections::HashMap::new();
            if self.turbo4 && ratio != 0 {
                for t in 0..nt {
                    let mut add = |j: usize| { unpacked.entry(j).or_insert_with(|| comp[j].unpack()); };
                    if let Some(ids) = selection.and_then(|ix| ix.selected(t)) {
                        for &j in ids { add(j as usize); }
                    } else {
                        for j in 0..(p0 + t + 1) / ratio { add(j); }
                    }
                }
            }
            out.par_chunks_mut(hd).enumerate().for_each(|(i, o)| {
                let (t, h) = (i / nh, i % nh);
                let pos = p0 + t;
                let range = raw_range(p0, pos, cfg.window);
                let ncomp = if ratio == 0 { 0 } else { ((pos + 1) / ratio).min(comp.len()) };
                let ids = selection.and_then(|ix| ix.selected(t));
                let n = ids.map_or(ncomp, <[u32]>::len);
                let keys = raw[range].iter().map(|k| k.as_ref()).chain((0..n).map(|j| {
                    let j = ids.map_or(j, |v| v[j] as usize);
                    match &comp[j] {
                        kv::Key::Plain(key) => key.as_slice(),
                        kv::Key::Turbo4(_) => unpacked[&j].as_ref(),
                    }
                }));
                let qh = &q[i * hd..(i + 1) * hd];
                let mut sc: Vec<f32> = keys.clone().map(|k| k.iter().zip(qh).map(|(a, b)| a * b).sum::<f32>() * scale).collect();
                let mx = sc.iter().cloned().fold(l.sinks[h], f32::max);
                let mut z = (l.sinks[h] - mx).exp();
                for s in sc.iter_mut() { *s = (*s - mx).exp(); z += *s; }
                for (s, k) in sc.iter().zip(keys) {
                    for j in 0..hd { o[j] += s / z * k[j]; }
                }
                l.rope.apply_row(o, cs(t), true);
            });
        }
        let host_ms = elapsed();
        if nt == 1 { self.tr("attn_derope", il as i32, &out); }
        let og = cfg.o_groups;
        let gsz = nh * hd / og;
        let subs: Vec<_> = (0..og).map(|g| l.wo_a.group(g, og)).collect();
        let oa = if nt == 1 {
            matvec_many(&subs, &out, gsz)
        } else if fast {
            let mut x = vec![0.; out.len()];
            host::transpose(&out, &mut x, nt, og, gsz);
            let y = matvec_rows_many(&subs.iter().map(|m| (*m, nt)).collect::<Vec<_>>(), &x);
            let mut oa = vec![0.; y.len()];
            host::transpose(&y, &mut oa, og, nt, subs[0].rows);
            oa
        } else {
            // Group g reads its slice of every token's heads; the outputs come back group-major.
            let x: Vec<f32> = (0..og).flat_map(|g| out.chunks_exact(nh * hd).flat_map(move |o| o[g * gsz..(g + 1) * gsz].iter().copied())).collect();
            let y = matvec_rows_many(&subs.iter().map(|m| (*m, nt)).collect::<Vec<_>>(), &x);
            let r = subs[0].rows;
            (0..nt).flat_map(|t| (0..og).flat_map(move |g| (g * nt + t) * r..(g * nt + t + 1) * r)).map(|i| y[i]).collect()
        };
        shape(p0, il, "wo_a", out.len() / (nh * hd), gsz);
        shape(p0, il, "wo_b", oa.len() / l.wo_b.cols, l.wo_b.cols);
        if nt == 1 { self.tr("attn_wo_a", il as i32, &oa); }
        let output = rows(&[l.wo_b], &oa.chunks_exact(l.wo_b.cols).collect::<Vec<_>>()).swap_remove(0);
        if profile {
            // Wall time, including copies. The host stage includes attention itself on CPU fallback.
            eprintln!("DS_ATTN pos={p0} layer={il} nt={nt} path={path} ms prep={prep_ms:.2} query_rope={query_ms:.2} gpu_with_copies={device_ms:.2} host_derope={host_ms:.2} output={:.2}", elapsed());
        }
        output
    }

    /// Attention of layer `il` on the GPU (`mla_attn`) for the roped queries `q` of the tokens at `p0..`, their keys
    /// already in the caches: [token][head][vd], before the de-rope. None without GPU attention or on failure.
    fn attn_gpu(&mut self, il: usize, p0: usize, q: &[f32]) -> Option<Vec<f32>> {
        let cfg = &self.cfg;
        let d = self.card[il];
        let (nh, hd) = (cfg.n_head, cfg.head_dim);
        let nt = q.len() / (nh * hd);
        let (idx, ns, cnt) = self.key_lists(il, p0, nt)?;
        let g = self.gkv.get_mut(d)?;
        let (w, vd) = (g.w, g.vd);
        let scale = 1.0 / (hd as f32).sqrt();
        let mut qg = vec![0f32; nt * nh * w];
        for (i, d) in qg.chunks_exact_mut(w).enumerate() {
            for (d, v) in d.iter_mut().zip(&q[i * hd..(i + 1) * hd]) { *d = v * scale; }
            d[vd + i % nh] = 1.0;
        }
        // Only the device call can grow KV and evict an in-flight expert.
        let _lock = (Arc::strong_count(&self.expert_guard) > 1).then(|| self.expert_guard.lock().unwrap());
        let y = super::mat::mla_cached_on(d, g.view(il, p0, nt), &qg, Some((&idx, ns)), &cnt, nh, w, vd);
        if y.is_some() { g.uploaded(); } else { g.invalidate(); }
        y
    }

    fn prefill_chain(&mut self, il: usize, p0: usize, qr: &[f32]) -> Option<Vec<f32>> {
        let (idx, ns, cnt) = self.key_lists(il, p0, 512)?;
        let d = self.card[il];
        let l = &self.layers[il];
        let og = self.cfg.o_groups;
        let groups: Vec<_> = (0..og).map(|i| l.wo_a.group(i, og)).collect();
        let cs = host::coefficients(&l.rope, p0, 512);
        let g = self.gkv.get_mut(d)?;
        let y = super::mat::dev::get()?.lock().unwrap().prefill_chain(d,
            &**g as *const Gkv as usize, g.sent, &g.rows, &idx, ns, &cnt, qr,
            l.wq_b, &groups, l.wo_b, &cs, l.rope.n_dims, self.cfg.n_head,
            self.cfg.head_dim, g.w, g.vd)?;
        g.uploaded();
        Some(y)
    }

    /// wq_b through wo_b, tiled on the GPU. The keys are already in the caches.
    fn attn_chain(&mut self, il: usize, p0: usize, qr: &[f32], cs: &[f32]) -> Option<Vec<f32>> {
        let (idx, _, cnt) = self.key_lists(il, p0, qr.len() / self.cfg.q_lora)?;
        let (d, nh, hd) = (self.card[il], self.cfg.n_head, self.cfg.head_dim);
        let l = &self.layers[il];
        let subs: Vec<_> = (0..self.cfg.o_groups).map(|g| l.wo_a.group(g, self.cfg.o_groups)).collect();
        let g = &mut self.gkv[d];
        // Only the device call can grow KV and evict an in-flight expert.
        let _lock = (Arc::strong_count(&self.expert_guard) > 1).then(|| self.expert_guard.lock().unwrap());
        let tg = std::time::Instant::now();
        let y = super::mat::ds_attn_chunk_on(d, g.view(il, p0, cnt.len()), &idx, &cnt, qr, &l.wq_b, &subs, &l.wo_b, cs, nh, hd, g.w, g.vd, 1.0 / (hd as f32).sqrt());
        prof(9, tg);
        let y = y?;
        g.uploaded();
        Some(y)
    }

    /// Each of the `nt` tokens at `p0..` its key rows in layer `il`'s GPU rows (as in `attention`: the sink, its
    /// window's raw rows, the compressed rows complete by its position), padded to `ns` each, and their counts.
    fn key_lists(&self, il: usize, p0: usize, nt: usize) -> Option<(Vec<u32>, usize, Vec<i32>)> {
        let cfg = &self.cfg;
        let g = self.gkv.get(self.card[il])?;
        let src = cfg.kv_src[il].max(0) as usize;
        let ratio = match cfg.attn[il] { AttnKind::Window => 0, AttnKind::Csa => 2, AttnKind::Hca => 1 };
        let selection = usize::try_from(cfg.topk_src[il]).ok().map(|i| &self.cache[i].index);
        // A sparse selection can have fewer than top_k eligible positions
        // in a partial block. The unpruned causal prefix gives an upper bound.
        let counts = |pos| {
            let range = raw_range(p0, pos, cfg.window);
            let nc = if ratio == 0 { 0 } else { ((pos + 1) / ratio).min(g.comp[src].len()) };
            (range, nc)
        };
        let (last, nc) = counts(p0 + nt.checked_sub(1)?);
        let ns = 1 + last.len() + nc.min(cfg.idx_top_k);
        let mut idx = Vec::with_capacity(nt.checked_mul(ns)?);
        let mut cnt = Vec::with_capacity(nt);
        for t in 0..nt {
            let (range, nc) = counts(p0 + t);
            let ids = selection.and_then(|ix| ix.selected(t));
            cnt.push((1 + range.len() + ids.map_or(nc, <[u32]>::len)) as i32);
            idx.push(il as u32);
            g.window_ids(il, p0 + t + 1, range.len(), &mut idx);
            if let Some(ids) = ids { idx.extend(ids.iter().map(|&i| g.comp[src][i as usize])); }
            else { idx.extend_from_slice(&g.comp[src][..nc]); }
            idx.resize((t + 1) * ns, 0);
        }
        Some((idx, ns, cnt))
    }

    pub(super) fn supports_images(&self) -> bool {
        self.layers.iter().all(|l| l.vision_bias.as_ref().is_some_and(|b| b.len() == self.cfg.n_expert))
    }

    fn router_bias(&self, il: usize, token: u32) -> &[f32] {
        let l = &self.layers[il];
        if token == IMAGE { l.vision_bias.as_deref().unwrap() } else { &l.bias }
    }

    /// Feed one token at the next position; returns logits.
    pub fn step(&mut self, tok: u32) -> Vec<f32> { self.forward(&[tok], 1, true, &mut std::iter::empty(), &mut []) }

    /// Effective prefill limit, including environment overrides and automatic
    /// sizing. The sparse index limits lists independently of context length.
    pub fn chunk_limit(&self, pos: usize) -> usize {
        let dump = self.trace || std::env::var_os("STRATA_DS_DUMP").is_some();
        let size = |key| std::env::var(key).ok().and_then(|v| v.parse::<usize>().ok());
        if let Some(n) = self.chunk.or_else(|| size("STRATA_DS_CHUNK")).or(dump.then_some(1)) { return n.max(1); }
        let max = size("STRATA_CHUNK_MAX").unwrap_or(512).max(1);
        let min = size("STRATA_CHUNK_MIN").unwrap_or(16).clamp(1, max);
        auto_chunk(pos, self.cfg.window, self.cfg.idx_top_k, min, max)
    }

    /// Feed prompt tokens; logits of the last one. All chunks run layer-major (with `STRATA_DS_PREFILL_GROUP=N`
    /// visiting N chunks per layer when CPU-only or all misses run on GPU).
    pub fn prefill(&mut self, toks: &[u32]) -> Vec<f32> {
        self.prefill_rows(toks, &[])
    }

    /// Feed one projection row per IMAGE position, in prompt order, including delimiters and newlines.
    pub fn prefill_images(&mut self, toks: &[u32], images: &[Vec<f32>]) -> Result<Vec<f32>> {
        anyhow::ensure!(toks.iter().filter(|&&id| id == IMAGE).count() == images.len(), "image token count mismatch");
        anyhow::ensure!(images.is_empty() || self.supports_images(), "missing DeepSeek vision routing bias");
        anyhow::ensure!(images.iter().all(|row| row.len() == self.cfg.n_embd), "wrong DeepSeek image embedding width");
        Ok(self.prefill_rows(toks, images))
    }

    /// The final hidden row is already available in the last prompt batch.
    /// Project just that row instead of visiting all layers again in decode.
    fn prefill_rows(&mut self, mut toks: &[u32], images: &[Vec<f32>]) -> Vec<f32> {
        if toks.is_empty() { return vec![]; }
        let mut features = images.iter().map(Vec::as_slice);
        let dump = self.trace || std::env::var_os("STRATA_DS_DUMP").is_some();
        let group = std::env::var("STRATA_DS_PREFILL_GROUP").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1);
        let use_grouped = group > 1 && !dump && std::env::var_os("STRATA_DS_FORCE_TOPK").is_none()
            && (super::mat::dev_info().is_none() || self.fixed_share == Some(0.0));
        if use_grouped {
            let chunk = self.chunk_limit(self.toks.len());
            let mut group = if chunk > 1 || super::mat::dev_info().is_none() { group } else { 1 };
            let split = group > 1 && toks.len() > chunk && super::mat::dev_info().is_some();
            let mut snapshot = None;
            if split {
                let min_bytes = self.layers.iter().flat_map(|l| [l.gexps, l.uexps, l.dexps])
                    .map(|m| m.data.len() / self.cfg.n_expert).min().unwrap_or(0);
                match super::mat::dev::snapshot(min_bytes) {
                    Ok(saved) => snapshot = saved,
                    Err(()) => group = 1,
                }
            }
            // A single-row tail uses the decode kernels: finish any grouped work
            // and restore expert slots before running it.
            let tail = usize::from(snapshot.is_some() && toks.len() > 1 && toks.len() % chunk == 1);
            let (body, tail) = toks.split_at(toks.len() - tail);
            let count = if snapshot.is_some() { body.len().div_ceil(chunk) * self.cfg.n_layer } else { 0 };
            let mut order = vec![Vec::new(); count];
            let mut offset = 0;
            let stride = chunk.saturating_mul(group);
            let n_batches = body.len().div_ceil(stride);
            let mut logits = vec![];
            for (bi, batch) in body.chunks(stride).enumerate() {
                if batch.len() == 1 { self.host_ws.finish(); }
                let want = tail.is_empty() && bi + 1 == n_batches;
                logits = self.forward(batch, chunk, want, &mut features, &mut order[offset..]);
                if snapshot.is_some() { offset += batch.len().div_ceil(chunk) * self.cfg.n_layer; }
                crate::term::prefilled(batch.len());
            }
            self.host_ws.finish();
            if let Some(saved) = snapshot {
                let stacks: Vec<_> = self.layers.iter().map(|l| [l.gexps, l.uexps, l.dexps]).collect();
                super::mat::dev::restore_order(saved, &stacks, self.cfg.n_expert, &order);
            }
            if !tail.is_empty() {
                logits = self.forward(tail, 1, true, &mut features, &mut []);
                crate::term::prefilled(1);
            }
            debug_assert!(features.next().is_none());
            return logits;
        }
        while !toks.is_empty() {
            let chunk = self.chunk_limit(self.toks.len());
            let (batch, rest) = toks.split_at(chunk.min(toks.len()));
            if batch.len() == 1 { self.host_ws.finish(); }
            let logits = self.forward(batch, batch.len(), rest.is_empty(), &mut features, &mut []);
            crate::term::prefilled(batch.len());
            if rest.is_empty() {
                self.host_ws.finish();
                debug_assert!(features.next().is_none());
                return logits;
            }
            toks = rest;
        }
        vec![]
    }

    /// Layer-major pass over consecutive tokens; the logits of the last one when `want`. One token is a decode step.
    fn forward<'b>(&mut self, toks: &[u32], chunk: usize, want: bool, features: &mut dyn Iterator<Item = &'b [f32]>, order: &mut [Vec<usize>]) -> Vec<f32> {
        let t_all = std::time::Instant::now();
        let host = self.host.clone();
        let _busy = host.as_ref().map(|h| h.busy());
        // A prompt's reads of the next layer's experts, started while this layer computes.
        let mut ahead = None;
        let (n, nt, p0) = (self.cfg.n_embd, toks.len(), self.toks.len());
        debug_assert!(nt != 1 || self.host_ws.is_empty());
        self.toks.extend_from_slice(toks);
        let shared = Arc::strong_count(&self.expert_guard) > 1 && super::mat::dev::get().is_some();
        self.prepare_kv(p0, nt);
        let mut xs = Vec::with_capacity(nt);
        for (i, block) in toks.chunks(chunk).enumerate() {
            shape(p0 + i * chunk, self.cfg.n_layer, "embed", block.len(), 4 * n);
            xs.extend(block.iter().map(|&t| {
                let mut x = vec![0f32; 4 * n];
                if t == IMAGE { x[..n].copy_from_slice(features.next().unwrap()); }
                else { self.tok_embd.row_into(t as usize, &mut x[..n]); }
                x.copy_within(..n, n);
                x.copy_within(..2*n, 2*n);
                x
            }));
        }
        if nt == 1 { self.tr("hc_init", -1, &xs[0]); }
        // Each token's collapse weights of the previous sublayer.
        let mut pre = vec![[1.0f32, 0.0, 0.0, 0.0]; nt];
        let norm = |x: &[f32], w: &[f32], eps: f32| { let mut o = vec![0f32; x.len()]; rms_norm_w(x, w, eps, &mut o); o };
        let collapse = |x: &[f32], w: &[f32; 4]| { let mut o = vec![0f32; n]; hc_collapse(x, w, &mut o); o };
        // Window and compressed layers use two distinct RoPE parameter sets.
        let mut scratch = vec![0.0; 4 * n];
        let dump = nt == 1 && (self.trace || std::env::var_os("STRATA_DS_DUMP").is_some());
        let text: Vec<usize> = (0..nt).filter(|&i| toks[i] != IMAGE).collect();
        let starts = (0..nt).step_by(chunk);
        for (il, start) in (0..self.cfg.n_layer).flat_map(|il| starts.clone().map(move |i| (il, i))) {
            let end = start.saturating_add(chunk).min(nt);
            let (p0, nt) = (p0 + start, end - start);
            let (toks, xs, pre) = (&toks[start..end], &mut xs[start..end], &mut pre[start..end]);
            let eps = self.cfg.eps;
            if let Some(e) = self.cfg.engram_index(il)
                && let text = &text[text.partition_point(|&i| i < start)..text.partition_point(|&i| i < end)]
                && !text.is_empty()
            {
                let t = std::time::Instant::now();
                use rayon::prelude::*;
                let kvw = self.layers[il].engram.as_ref().unwrap().0;
                let (en, tab, tokens) = (self.cfg.engram.as_ref().unwrap(), self.engram_tab.unwrap(), &self.toks);
                let mut rs = vec![0.0; text.len() * kvw.cols];
                let parallel = text.len() == 1;
                let fill = |(i, r)| Self::engram_rows(en, tab, tokens, e, p0 + (text[i] - start), r, parallel);
                if text.len() == 1 { fill((0, &mut rs[..])); }
                else { rs.par_chunks_mut(kvw.cols).enumerate().for_each(fill); }
                shape(p0, il, "engram", rs.len() / kvw.cols, kvw.cols);
                let kv = rows(&[kvw], &rs.chunks_exact(kvw.cols).collect::<Vec<_>>()).swap_remove(0);
                for (&i, kv) in text.iter().zip(kv.chunks_exact(kvw.rows)) { self.engram_apply(il, kv, &mut xs[i - start]); }
                prof(6, t);
                if nt == 1 { self.tr("engram_out", il as i32, &xs[0]); }
            }
            if nt == 1 { self.tr("layer_inp", il as i32, &xs[0]); }
            let th = std::time::Instant::now();
            shape(p0, il, "hc_attn_pre", xs.len(), n);
            if dump { self.tr("hc_attn_pre", il as i32, &collapse(&xs[0], &pre[0])); }
            let nrms = pre_norm(xs, pre, &self.layers[il].attn_norm, eps);
            shape(p0, il, "attn_norm", nrms.len(), n);
            shape(p0, il, "hc_attn_rms", xs.len(), 4 * n);
            shape(p0, il, "hc_attn_mix", xs.len(), 4 * n);
            if nt == 1 { self.tr("attn_norm", il as i32, &nrms[0]); }
            let (a, ys) = self.hc_mix(&self.layers[il].hc_attn, xs, &self.first(il), &nrms);
            prof(5, th);
            let ta = std::time::Instant::now();
            let cs = self.layers[il].rope.table(p0, nt);
            let att = self.attention(il, p0, &nrms, ys, &cs);
            PROF[2].fetch_add(ta.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
            if nt == 1 { self.tr("attn_out", il as i32, &att); }
            let th = std::time::Instant::now();
            shape(p0, il, "hc_attn_post", att.len() / n, 4 * n);
            post_all(xs, &att, &a, &mut scratch);
            if nt == 1 { self.tr("hc_attn_post", il as i32, &xs[0]); }
            let pres = a.iter().map(|a| a.pre).collect::<Vec<_>>();
            shape(p0, il, "hc_ffn_pre", xs.len(), n);
            if dump { self.tr("hc_ffn_pre", il as i32, &collapse(&xs[0], &pres[0])); }
            let nrms = pre_norm(xs, &pres, &self.layers[il].ffn_norm, eps);
            shape(p0, il, "ffn_norm", nrms.len(), n);
            shape(p0, il, "hc_ffn_rms", xs.len(), 4 * n);
            shape(p0, il, "hc_ffn_mix", xs.len(), 4 * n);
            if nt == 1 { self.tr("ffn_norm", il as i32, &nrms[0]); }
            // The router reads the normed row with the hyper-connection mix: one round trip.
            let (f, mut lg) = self.hc_mix(&self.layers[il].hc_ffn, xs, &[self.layers[il].gate_inp], &nrms);
            prof(5, th);
            let lg = lg.swap_remove(0);
            shape(p0, il, "router", lg.len() / self.cfg.n_expert, self.cfg.n_expert);
            let lock = shared.then(|| self.expert_guard.lock().unwrap());
            let ff = if nt == 1 { self.ffn(il, toks[0], &nrms[0], &lg) }
                else { self.ffn_batch(il, toks, &nrms, &lg, host.as_deref(), &mut ahead, order.get_mut(start / chunk * self.cfg.n_layer + il)) };
            if il + 1 == self.cfg.n_layer { self.place_experts(nt); }
            drop(lock);
            if nt == 1 { self.tr("ffn_out", il as i32, &ff); }
            let th = std::time::Instant::now();
            shape(p0, il, "hc_ffn_post", ff.len() / n, 4 * n);
            post_all(xs, &ff, &f, &mut scratch);
            for (p, f) in pre.iter_mut().zip(&f) { *p = f.pre; }
            prof(5, th);
            if nt == 1 { self.tr("l_out", il as i32, &xs[0]); }
        }
        let th = std::time::Instant::now();
        let logits = if want {
            let cur = collapse(&xs[nt - 1], &pre[nt - 1]);
            if nt == 1 { self.tr("hc_out", -1, &cur); }
            let nrm = norm(&cur, &self.out_norm, self.cfg.eps);
            if nt == 1 { self.tr("result_norm", -1, &nrm); }
            let mut logits = vec![0f32; self.cfg.n_vocab];
            shape(p0, self.cfg.n_layer, "hc_out", 1, cur.len());
            shape(p0, self.cfg.n_layer, "result_norm", 1, nrm.len());
            shape(p0, self.cfg.n_layer, "head", 1, logits.len());
            self.out_w.matvec(&nrm, &mut logits);
            if nt == 1 { self.tr("result_output", -1, &logits); }
            logits
        } else { vec![] };
        prof(7, th);
        if std::env::var_os("STRATA_DS_PROF").is_some() {
            use std::sync::atomic::Ordering::Relaxed;
            let g = |i: usize| PROF[i].swap(0, Relaxed) as f64 / 1e3;
            if let Some(d) = super::mat::dev::get() {
                d.lock().unwrap().profile_parts(if self.gkv.is_empty() { &[] } else { &self.card });
            }
            if nt == 1 && p0 % 16 == 15 && std::env::var_os("STRATA_KPROF").is_some() { crate::cuda::kprof_flush(); }
            eprintln!("detail ms: mix-gpu {:.1} attn-gpu {:.1} attn-host {:.1} experts-gpu {:.1} experts-cpu {:.1} copies-wait {:.1}; experts on cpu {} staged {}",
                g(8), g(9), g(10), g(11), g(13), g(12), PROF[14].swap(0, Relaxed), PROF[15].swap(0, Relaxed));
            if let Some(h) = &self.host {
                let (read, copied) = h.traffic();
                eprintln!("host cache: {} MiB read, {} MiB copied from the page cache in total", read >> 20, copied >> 20);
            }
            let rb = std::fs::read_to_string("/proc/self/io").ok().and_then(|t| t.lines().find_map(|l| l.strip_prefix("read_bytes: ")?.trim().parse::<u64>().ok())).unwrap_or(0);
            eprintln!("{nt} tok at {p0}: missing_MB {} disk_read_MB {} prof ms: route {:.1} experts {:.1} shexp {:.1} attn {:.1} hc {:.1} engram {:.1} head {:.1} gpu-round-trips {} vram-expert-lookups hit {} miss {} total {:.1}",
                pages::MISSING.swap(0, Relaxed) >> 20, rb >> 20, g(0), g(1), g(4), g(2), g(5), g(6), g(7), super::mat::TRIPS.swap(0, Relaxed),
                super::mat::EX_LOOKUPS[0].swap(0, Relaxed), super::mat::EX_LOOKUPS[1].swap(0, Relaxed), t_all.elapsed().as_secs_f64() * 1e3);
        }
        logits
    }

}

/// Prompts spread the per-token hyper-connection work over the Rayon pool; each row is computed alone, so the bits
/// match the serial loop.
const HC_PAR: usize = 32;

/// Each token's collapse of its streams `xs` by its weights `pre`, RMS-normed by `w` with `eps`: the normed rows.
fn pre_norm(xs: &[Vec<f32>], pre: &[[f32; 4]], w: &[f32], eps: f32) -> Vec<Vec<f32>> {
    use rayon::prelude::*;
    let one = |(x, p): (&Vec<f32>, &[f32; 4])| {
        let mut c = vec![0f32; w.len()];
        hc_collapse(x, p, &mut c);
        let mut o = vec![0f32; c.len()];
        rms_norm_w(&c, w, eps, &mut o);
        o
    };
    if xs.len() >= HC_PAR { xs.par_iter().zip(pre).map(one).collect() } else { xs.iter().zip(pre).map(one).collect() }
}

/// Replace each token's streams in `xs` by hc_post of its sublayer output row of `out` with its `hc`.
fn post_all(xs: &mut [Vec<f32>], out: &[f32], hc: &[Hc], scratch: &mut Vec<f32>) {
    use rayon::prelude::*;
    let n = scratch.len() / 4;
    if xs.len() >= HC_PAR {
        xs.par_iter_mut().zip(out.par_chunks_exact(n)).zip(hc).for_each(|((x, o), h)| {
            let mut next = vec![0f32; x.len()];
            hc_post(o, x, h, &mut next);
            *x = next;
        });
    } else {
        for ((x, o), h) in xs.iter_mut().zip(out.chunks_exact(n)).zip(hc) {
            hc_post(o, x, h, scratch);
            std::mem::swap(x, scratch);
        }
    }
}

/// Each matrix of `ms` on every row of `xs`: [matrix][token][rows]. One token is one `matvec_many` (one GPU round
/// trip, the decode kernels); more go through `matvec_rows`.
fn rows(ms: &[Mat], xs: &[&[f32]]) -> Vec<Vec<f32>> {
    if xs.len() == 1 {
        let y = matvec_many(ms, xs[0], 0);
        let mut at = 0;
        return ms.iter().map(|m| { at += m.rows; y[at - m.rows..at].to_vec() }).collect();
    }
    ms.iter().map(|m| matvec_rows(m, xs)).collect()
}

/// A (clamped) SwiGLU FFN on each row of `x`: [token][down rows].
fn swiglu_rows(gate: &Mat, up: &Mat, down: &Mat, x: &[&[f32]], lim: f32) -> Vec<f32> {
    let (gy, uy) = (matvec_rows(gate, x), matvec_rows(up, x));
    let a: Vec<f32> = gy.iter().zip(&uy).map(|(g, u)| act(*g, *u, lim)).collect();
    matvec_rows(down, &a.chunks_exact(gate.rows).collect::<Vec<_>>())
}


/// Add the microseconds since `t` to timer `i` of STRATA_DS_PROF.
fn prof(i: usize, t: std::time::Instant) { PROF[i].fetch_add(t.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed); }

/// STRATA_DS_PROF timers (us): route, experts, attention, VRAM hits x1000, shared expert, hyper-connections, Engram, head;
/// then GPU calls of the hyper-connection mixes, of the attention chain, the attention's host work before it, and
/// the routed experts' GPU side, the prompt's wait for host cache copies, the routed experts' host side, and the
/// counts of host and staged routed experts.
static PROF: [std::sync::atomic::AtomicU64; 16] = [const { std::sync::atomic::AtomicU64::new(0) }; 16];

#[test]
fn split_compressed_sources() {
    let cards = [0, 0, 1, 1, 2];
    let src = [-1, 1, 1, 3, 3];
    assert_eq!(readers(&cards, &src, 0), [false, true, false, false, false]);
    assert_eq!(readers(&cards, &src, 1), [false, true, false, true, false]);
    assert_eq!(readers(&cards, &src, 2), [false, false, false, true, false]);
}

#[test]
fn chunked_windows_match_full_history() {
    for window in [1, 3, 128] {
        let mut rows = vec![];
        let mut start = 0;
        for n in [1, 3, 256, 1, 1, 7] {
            retain_window(&mut rows, window);
            rows.extend(start..start+n);
            for pos in start..start+n {
                let range = raw_range(start, pos, window);
                assert_eq!(rows[range], ((pos+1).saturating_sub(window)..=pos).collect::<Vec<_>>());
            }
            start += n;
        }
    }
}

#[test]
fn compressor_pairs_reuse_storage_without_mixing_rows() {
    let mut cache = Cache::default();
    for offset in [0.0, 10.0, -20.0] {
        let v = [1.0 + offset, -2.0, 3.0];
        let x = [-5.0, 6.0 + offset, 7.0];
        let a = [1000.0f32, 1.0, -2.0];
        let b = [-1000.0f32, 1.0, 0.5];
        assert!(cache.pool_pair(&v, &a).is_none());
        let row = cache.pool_pair(&x, &b).unwrap();
        for j in 0..row.len() {
            let max = a[j].max(b[j]);
            let weights = [a[j], b[j]].map(|g| (g - max).exp());
            let z: f32 = weights.iter().sum();
            let expected: f32 = weights.iter().zip([v[j], x[j]]).map(|(w, y)| w / z * y).sum();
            assert_eq!(row[j].to_bits(), expected.to_bits());
        }
    }
}

#[test]
fn engram_stops_at_unmapped_tokens_and_pads_short_history() {
    let en = super::EngramConfig {
        layers: vec![0], ngram: 3, heads_per_ngram: 1, head_dim: 1,
        multipliers: vec![1, 2, 4], offsets: vec![0, 16], primes: vec![13, 13],
        pad_id: 0, token_map: vec![0, 1, 2, -1],
    };
    let data: Vec<_> = (0..32).flat_map(|i| (i as f32).to_le_bytes()).collect();
    let tab = Mat { data: &data, ty: crate::quant::GgmlType::F32, rows: 32, cols: 1, cpu: true, gpu: None, scale: 1., expert_stride: 0, nvfp4_scale_off: None };
    let mut out = [0.; 2];
    let tokens = [1, 2, 1, 3, 2];
    for (pos, expected) in [[1., 17.], [0., 16.], [5., 17.], [0., 16.], [2., 18.]].into_iter().enumerate() {
        for parallel in [false, true] {
            DsModel::engram_rows(&en, tab, &tokens, 0, pos, &mut out, parallel);
            assert_eq!(out, expected);
        }
    }
}

#[test]
fn parallel_hyper_connections_keep_serial_bits() {
    let n = 64;
    for nt in [1, HC_PAR - 1, HC_PAR + 7] {
        let xs: Vec<Vec<f32>> = (0..nt).map(|t| (0..4 * n).map(|j| ((t * 31 + j * 17) % 101) as f32 * 0.02 - 1.0).collect()).collect();
        let pre: Vec<[f32; 4]> = (0..nt).map(|t| [0.1 + t as f32 * 0.01, -0.3, 0.7, 0.2]).collect();
        let w: Vec<f32> = (0..n).map(|j| 0.5 + j as f32 * 0.01).collect();
        let got = pre_norm(&xs, &pre, &w, 1e-6);
        for ((x, p), g) in xs.iter().zip(&pre).zip(&got) {
            let (mut c, mut o) = (vec![0f32; n], vec![0f32; n]);
            hc_collapse(x, p, &mut c);
            rms_norm_w(&c, &w, 1e-6, &mut o);
            assert_eq!(&o, g);
        }
        let hc: Vec<Hc> = (0..nt).map(|t| Hc { pre: [0.0; 4], post: [0.3, -0.1, 0.5, t as f32 * 0.01], comb: std::array::from_fn(|i| i as f32 * 0.05 - 0.4) }).collect();
        let out: Vec<f32> = (0..nt * n).map(|i| (i % 13) as f32 * 0.1).collect();
        let mut want = xs.clone();
        let mut scratch = vec![0f32; 4 * n];
        for ((x, o), h) in want.iter_mut().zip(out.chunks_exact(n)).zip(&hc) {
            hc_post(o, x, h, &mut scratch);
            std::mem::swap(x, &mut scratch);
        }
        let mut got = xs.clone();
        post_all(&mut got, &out, &hc, &mut scratch);
        assert_eq!(got, want, "{nt} tokens");
    }
}
