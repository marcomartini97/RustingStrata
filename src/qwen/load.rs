//! Loading: which device, how many slots, which drafter and which chunk, from the options and the calibration file.
use crate::engine::ExpertStats;
use crate::{backend, detail, gguf::Gguf, gpu_model::{GpuModel, rpc::Remote}, model::{Model, State}, options::*, say, settings, tokenizer::Tokenizer};
use super::cpu::Cache;
use anyhow::Context;
use std::path::{Path, PathBuf};

/// A loaded model: on the GPU, or its CPU state and prompt cache.
pub enum Loaded<'a> { Cpu(Box<State>, Cache), Gpu(Box<GpuModel<'a>>) }

impl Engine {
    pub fn runner<'a>(&mut self, m: &'a Model<'a>, model: &Path) -> anyhow::Result<Loaded<'a>> {
        crate::overlap::configure(self.overlap);
        if let Some(cap) = self.ram_cap() {
            let used = m.ram_estimate() as u64;
            anyhow::ensure!(used <= cap, "model needs ~{} MB of host RAM (baked tensors, LoRA), over the {} MB cap; lower --ram-margin or raise --max-ram", used >> 20, cap >> 20);
            let want = (self.cache_ram as u64) << 20;
            let room = cap - used;
            if want > room {
                say!("RAM cap: clamping --cache-ram from {} MB to {} MB", self.cache_ram, room >> 20);
                self.cache_ram = (room >> 20) as usize;
            }
        }
        let open = || backend::open_all(self.backend.as_deref(), &self.device);
        let bk = match self.gpu.then(open).transpose() {
            Err(e) if self.cpu_fallback => { say!("no GPU backend ({e:#}), running on the CPU"); None }
            r => r?,
        };
        let path = calibration_path(model, bk.as_ref().map_or("cuda", |b| b[0].name()), &self.device);
        let calibrating = self.calibration_run;
        let mut v = if calibrating { serde_json::Value::Null } else { read_calibration(model, &path, true) };
        if let Some(gpu) = bk.as_ref().map(|b| b[0].device()).filter(|gpu| !calibration_fits(&v, gpu)) {
            say!("warning: {} was measured on {}, not on {gpu}: ignored", path.display(), v["gpu"]);
            v = serde_json::Value::Null;
        }
        if !v.is_null() { say!("calibration: {}", path.display()); }
        else if bk.is_some() && !calibrating { say!("note: not calibrated on this machine, the defaults are used. Run `rustingstrata calibrate --model {}` once to tune them.", model.display()); }
        let get = |k: &str| v[k].as_u64().map(|x| x as usize);
        if let Some(dp) = &self.draft_model {
            anyhow::ensure!(dp.exists(), "draft model path does not exist: {}", dp.display());
            say!("draft model socket: registered candidate {}", dp.display());
        }
        let mut ngram_cfg = self.ngram_config()?;
        ngram_cfg.n_vocab = m.cfg.n_vocab;
        if m.cfg.arch == "minicpm5_moe" {
            anyhow::ensure!(
                self.mtp_model.is_none()
                    && (m.cfg.dflash.is_some() || self.draft_model.is_none()),
                "MiniCPM5 speculative decoding supports only a DFlash draft model (--draft-model with a DFlash file); MTP and standalone draft models are not implemented for it");
        }
        // No --chunk and no calibrated chunk: dynamic.
        let auto_given = self.chunk == Some(ChunkArg::Dynamic) || (self.chunk.is_none() && get("chunk").is_none());
        let auto_chunk = self.chunk.is_none() || self.chunk == Some(ChunkArg::Dynamic);
        let (mtp_given, short_given, threads_given) = (self.mtp.is_some(), self.short.is_some(), self.threads.is_some());
        let mut mtp_cal = false;
        self.chunk = Some(match self.chunk {
            Some(c) => c,
            None => get("chunk").map_or(ChunkArg::Dynamic, ChunkArg::Fixed),
        });
        // The draft count was measured with this draft file (`calibrate --mtp-model/--draft-model`), or with none.
        let aux = self.aux_model_path().and_then(|p| p.file_name()).map(|n| n.to_string_lossy().into_owned());
        let cal_mtp = get("mtp").filter(|_| v["aux"].as_str() == aux.as_deref());
        if aux.is_some() && self.mtp.is_none() { self.mtp = cal_mtp; mtp_cal = cal_mtp.is_some(); }
        if let Some(df) = &m.cfg.dflash {
            if self.mtp.is_none() {
                self.mtp = Some(df.block_size.saturating_sub(1).max(1));
            }
        } else if m.draft_model.is_some() && self.mtp.is_none() {
            self.mtp = Some(4);
        } else if (self.mtp_model.is_some() || self.draft_model.is_some()) && !self.mtp_auto && self.mtp.is_none() {
            self.mtp = Some(1);
        } else if ngram_cfg.is_enabled() && self.mtp.is_none() {
            self.mtp = Some(0);
        } else if self.mtp.is_none() {
            self.mtp = Some(cal_mtp.unwrap_or(0));
            mtp_cal = cal_mtp.is_some();
        }
        let short = self.short.unwrap_or_else(|| get("short").unwrap_or(32));
        let cal_cpu_frac = v["cpu_frac"].as_f64().filter(|f| f.is_finite() && (0.0..=1.0).contains(f));
        let cpu_frac_given = self.cpu_frac.is_some();
        let eff_cpu_frac = self.cpu_frac.or(cal_cpu_frac);
        // The global pool can be built once; a model loaded later by `serve` keeps the first one's threads.
        // GPU expert work is memory-bound, so SMT siblings only add contention (6 threads beat 12 on the reference
        // 6-core/12-thread Ryzen). `--fast-cpu` is memory-bound the same way (Qwen4-35B-A3B IQ4_XS on a 16-core/32-thread
        // Ryzen 9 7945HX: 14.5 tok/s on 16 threads, 11.8 on 32). The F32 reference keeps every logical core.
        let fast_cpu = self.fast_cpu && !self.gpu;
        let threads = self.worker_threads(&v, bk.is_some() || fast_cpu);
        // Every tuning value and where it came from, so a run says what it uses.
        let settings = |e: &Self, chunk: usize, mtp: usize| {
            let kv = match kv_types(&e.kv) {
                Ok((k, v)) if k == v => k,
                Ok((k, v)) => format!("{k}/{v}"),
                Err(_) => e.kv.clone(),
            };
            let split = if m.cfg.n_expert > 0 && (e.prefill_cpu || eff_cpu_frac.is_some()) {
                format!(", cpu-frac {} ({})",
                    eff_cpu_frac.map_or_else(|| "auto".into(), format_cpu_frac),
                    setting_source("cpu-frac", cpu_frac_given, cal_cpu_frac.is_some()))
            } else { String::new() };
            say!("settings: ctx {}, kv {}, chunk {chunk} ({}), mtp {mtp} ({}), short {short} ({}), threads {} ({}){split}, cache-ram {} MB",
            e.ctx, kv, setting_source("chunk", !auto_chunk || auto_given, get("chunk").is_some()), setting_source("mtp", mtp_given, mtp_cal),
            setting_source("short", short_given, get("short").is_some()),
            threads.map_or("all".into(), |n| n.to_string()), setting_source("threads", threads_given, get("threads").is_some()), e.cache_ram);
        };
        if !fast_cpu && let Some(n) = threads { global_pool(n); }
        let aux_heads = m.cfg.n_nextn.max(usize::from(m.cfg.dflash.is_some() || m.draft_model.is_some()));
        let Some(bk) = bk else {
            let (notes, _, mtp) = resolve_flags(false, self.parallel, self.mtp(), aux_heads)?;
            for n in notes { say!("{n}"); }
            self.mtp = Some(mtp);
            let mode = if fast_cpu { "fast CPU" } else { "CPU reference" };
            say!("settings: {mode}, ctx {}, kv f32, chunk {}, threads {}, cache-ram {} MB",
                self.ctx, m.cpu_prefill_chunk(), rayon::current_num_threads(), if fast_cpu { self.cache_ram } else { 0 });
            let budget = if fast_cpu { self.cache_ram.saturating_mul(1 << 20) } else { 0 };
            return Ok(Loaded::Cpu(Box::new(State::new(&m.cfg)), Cache::new(budget)));
        };
        // The GPU forwards know DeltaNet and attention layers only.
        anyhow::ensure!(!m.cfg.layers.contains(&crate::config::LayerKind::Conv),
            "{} has short-convolution layers, which run on the CPU only: drop --gpu (use --fast-cpu)", m.cfg.arch);
        anyhow::ensure!(m.cfg.arch != "nanbeige",
            "nanbeige runs on the CPU only: drop --gpu (use --fast-cpu)");
        let (notes, parallel, mtp) = resolve_flags(true, self.parallel, self.mtp(), aux_heads)?;
        for n in notes { say!("{n}"); }
        (self.parallel, self.mtp) = (parallel, Some(mtp));
        // Under --parallel the slots share a step's experts, so one request's skips would depend on the others'.
        if self.tail_skip > 0 && parallel > 1 {
            say!("--tail-skip {} and --parallel {parallel}: not supported together, running every expert", self.tail_skip);
        }
        crate::cpu_worker::set_tail_skip(if parallel > 1 { 0 } else { self.tail_skip });
        // Before the first weight is uploaded: fail if a pipeline these weight types need does not fit the device's
        // shared memory (Vulkan; a no-op elsewhere). No pipeline or model buffer exists yet.
        let mut types = crate::gpu_model::gpu_weight_types(&m.w.g);
        if let Some(dm) = &m.draft_model {
            for t in crate::gpu_model::gpu_weight_types(&dm.w.g) {
                if !types.contains(&t) {
                    types.push(t);
                }
            }
        }
        for b in &bk { b.preflight(&types, false)?; }
        crate::backend::set_margin_floor(self.margin_given());
        let margins = vram_margins(&self.margin_spec(), &self.device)?.into_iter().map(|mb| mb << 20).collect::<Vec<_>>();
        let snapshots = (ngram_cfg.is_enabled() || m.cfg.dflash.is_some() || m.draft_model.is_some()) && self.parallel <= 1;
        settings::update(|s| s.draft_snapshots = snapshots);
        let mut mtp = mtp;
        let (ns, k) = if self.parallel > 1 { (self.parallel, 0) } else { (1, mtp) };
        // `--rpc`: the workers load the first layers, this machine the rest. Once: a local retry below keeps them.
        let (remotes, start, split) = if self.rpc.is_empty() {
            // The layer split: `--split`, else the one `calibrate` measured as fastest for these devices, else by free VRAM.
            let split = match split_arg(self.split.as_deref(), self.device.len())? {
                Some(s) => Some(s),
                None => calibrated_split(&v, &self.device, &bk.iter().map(|b| b.device()).collect::<Vec<_>>()),
            };
            (vec![], 0, split)
        } else {
            anyhow::ensure!(self.parallel <= 1, "--parallel does not work with --rpc");
            anyhow::ensure!(!auto_given, "--chunk dynamic does not work with --rpc");
            anyhow::ensure!(self.prompt_cache.is_none(), "--prompt-cache does not work with --rpc");
            self.rpc_load(m, &bk, k)?
        };
        let mut auto = auto_given.then(|| (auto_min_chunk(self.ctx), auto_max_chunk().max(auto_min_chunk(self.ctx))));
        let mut bk = Some(bk);
        let mut g = loop {
            match GpuModel::load_split_from(m, bk.take().unwrap(), self.ctx, self.chunk(), &margins, split.as_deref(), k, ns, auto, start) {
                // The prefill scratch grows with the chunk: when the default or calibrated chunk runs VRAM out or
                // leaves it under the margin, halve it (down to 512) and load again on freshly opened devices.
                Err(e) if auto_chunk && vram_short(&e) => {
                    let mut retried = false;
                    if let Some((min, max)) = auto.as_mut() {
                        let next = ((*max / 2) / 256 * 256).max(*min);
                        if next < *max {
                            say!("prefill buffer for {max} tokens leaves too little VRAM, loading again with {next}: {e:#}");
                            *max = next;
                            retried = true;
                        }
                    }
                    if !retried && self.load_chunk(m, ns) > 512 {
                        let half = self.load_chunk(m, ns) / 2;
                        say!("prefill chunk {} leaves too little VRAM, loading again with {half} (--chunk sets it)", self.load_chunk(m, ns));
                        self.chunk = Some(ChunkArg::Fixed(half));
                        auto = None;
                        retried = true;
                    }
                    if !retried { break Err(e).context(LOAD_HINT)? }
                    bk = Some(backend::open_all(self.backend.as_deref(), &self.device)?);
                }
                r => break r.context(LOAD_HINT)?,
            }
        };
        match (auto_given, g.pf_chunk_bounds()) {
            (true, Some((min, max))) => say!("prefill chunk: dynamic, {min} tokens at rest and up to {max} for a prompt"),
            (true, None) => say!("prefill chunk: dynamic was dropped, this load runs a {} token chunk", g.pf_chunk()),
            _ => {}
        }
        if !remotes.is_empty() {
            let line = remotes.iter().map(|(r, _, _)| format!("{}-{} on {}", r.range.start, r.range.end - 1, r.addr)).collect::<Vec<_>>().join(", ");
            say!("layers {line}, {start}-{} on this machine", m.cfg.n_layer - 1);
            let k = g.set_rpc(remotes);
            if k < mtp { mtp = k; self.mtp = Some(mtp); }
        }
        let post_capped = cap_default_mtp(mtp, mtp_given, mtp_cal, g.has_offloaded_experts());
        if post_capped < g.k {
            let actual = g.cap_k(post_capped);
            say!("--mtp: capping default {mtp} to {actual} (partially offloaded MoE; pass --mtp {mtp} to override)");
            mtp = actual;
            self.mtp = Some(mtp);
        }
        if ngram_cfg.is_enabled() && self.parallel <= 1 {
            let tok = Tokenizer::from_gguf(&m.w.g).ok();
            g.ngram = Some(crate::ngram::NgramDrafter::new(ngram_cfg, tok.as_ref())?);
        }
        // ponytail: no host copies of saved states with --rpc, the workers cannot take them back.
        if !self.rpc.is_empty() { self.cache_ram = 0; }
        settings(self, self.chunk(), mtp);
        g.short = short;
        if let Some(f) = eff_cpu_frac { g.set_fixed_cpu_frac(Some(f)); }
        g.cache_ram = self.cache_ram << 20;
        if let Some(p) = &self.prompt_cache {
            if g.cache_ram == 0 {
                g.cache_ram = 2048 << 20;
            }
            let path = prompt_cache_path(p, model);
            if let Err(e) = g.load_prompt_cache(&path) {
                say!("warning: could not load prompt cache {}: {e:#}", path.display());
            }
        }
        Ok(Loaded::Gpu(Box::new(g)))
    }

    /// Connect to the `--rpc` workers and load the first layers on them, split with the local devices `bk` by
    /// `--split` (workers first) or by free VRAM. Returns the workers with their rollback snapshots and draft length,
    /// the first local layer, and the local devices' shares.
    #[allow(clippy::type_complexity)]
    pub fn rpc_load(&self, m: &Model<'_>, bk: &[Box<dyn backend::Backend>], k: usize) -> anyhow::Result<(Vec<(Remote, usize, usize)>, usize, Option<Vec<f64>>)> {
        crate::gpu_model::rpc::refuse(m)?;
        let hash = m.w.g.header_hash();
        let mut conns = vec![];
        for a in &self.rpc {
            let mut r = Remote::connect(a)?;
            let h = r.hello()?;
            crate::gpu_model::rpc::check_model(a, &h, hash)?;
            detail!("worker {a}: {} {} ({}), {} MB free", h.backend, h.device, h.n_layer, h.free_vram >> 20);
            conns.push((r, h.free_vram as f64));
        }
        let n = self.rpc.len() + bk.len();
        let share = match split_arg(self.split.as_deref(), n)? {
            Some(s) => s,
            None => conns.iter().map(|c| Ok(c.1)).chain(bk.iter().map(|b| Ok(b.mem_info()?.0 as f64))).collect::<anyhow::Result<Vec<_>>>()?,
        };
        let ends = crate::gpu_model::split_ends(&share, m.cfg.n_layer);
        let start = ends[self.rpc.len()];
        anyhow::ensure!(start < m.cfg.n_layer, "this machine gets no layers (see --split)");
        let (kk, kv) = kv_types(&self.kv)?;
        let snap = crate::settings::get().draft_snapshots;
        let mut out = vec![];
        for (i, (mut r, _)) in conns.into_iter().enumerate() {
            let range = ends[i]..ends[i + 1];
            anyhow::ensure!(!range.is_empty(), "worker {} gets no layers (see --split)", r.addr);
            let (nsnap, rk) = r.load(range, self.ctx, self.chunk(), k, &format!("{kk}/{kv}"), self.llama_numerics, snap)?;
            out.push((r, nsnap, rk));
        }
        Ok((out, start, (bk.len() > 1).then(|| share[self.rpc.len()..].to_vec())))
    }

    /// The chunk a load of `m` starts from (see `GpuModel::load_part`): `--chunk dynamic` rests at its minimum when
    /// the model gets the arena, and loads the fixed chunk the loader substitutes when it does not.
    pub fn load_chunk(&self, m: &Model, ns: usize) -> usize {
        match self.chunk {
            Some(ChunkArg::Dynamic) if !GpuModel::arena_possible(m, ns) => auto_min_chunk(self.ctx).max(4096.min(self.ctx)),
            _ => self.chunk(),
        }
    }

    pub fn load_inference_model<'a>(&self, g: &'a Gguf, aux: Option<&'a Gguf>) -> anyhow::Result<Model<'a>> {
        let gpu_rt_lora = self.gpu
            && self.backend.as_deref().is_none_or(|b| b == "cuda")
            && !crate::cuda::device_uuids().is_empty();
        if gpu_rt_lora {
            Model::load_for_gpu(g, aux, &self.lora_specs())
        } else {
            Model::load_with_matvec(g, aux, &self.lora_specs(), self.fast_cpu && !self.gpu)
        }
    }

    pub fn lora_specs(&self) -> Vec<(String, f32)> {
        self.lora.iter().map(|s| {
            if let Some(idx) = s.rfind(':') {
                if let Ok(scale) = s[idx+1..].parse::<f32>() {
                    return (s[..idx].to_string(), scale);
                }
            }
            (s.clone(), 1.0)
        }).collect()
    }
}

/// Whether a load failed for VRAM: the driver's out-of-memory error (CUDA, HIP, Vulkan) or `GpuModel::load`'s check
/// that the loaded model leaves the margin free.
pub fn vram_short(e: &anyhow::Error) -> bool {
    let s = format!("{e:#}").to_lowercase();
    ["out_of_memory", "out of memory", "outofmemory", "out_of_device_memory", "of vram free, under the"].iter().any(|k| s.contains(k))
}

pub fn cap_default_mtp(mtp: usize, mtp_given: bool, mtp_cal: bool, offloaded_moe: bool) -> usize {
    if !mtp_given && !mtp_cal && offloaded_moe { mtp.min(PARTIAL_MOE_DEFAULT_MTP) } else { mtp }
}

/// Settle the flag combinations that cannot all take effect: an invalid request (`--parallel` outside 1..=255) is an
/// error; a feature that cannot run is turned off with one message naming the flag and the reason. `parallel` 0 means
/// "not set" (commands other than `serve`), treated as one slot. Returns the notices, the slots in effect and the MTP
/// drafts in effect.
pub fn resolve_flags(gpu: bool, parallel: usize, mtp: usize, n_nextn: usize) -> anyhow::Result<(Vec<String>, usize, usize)> {
    let p = parallel.max(1);
    anyhow::ensure!((1..=255).contains(&p), "--parallel {parallel}: 1 to 255 slots");
    let mut notes = vec![];
    if !gpu {
        if p > 1 { notes.push(format!("--parallel {p}: requires --gpu (the CPU answers one request at a time)")); }
        if mtp > 0 { notes.push(format!("--mtp {mtp}: requires --gpu: decoding without drafts")); }
        return Ok((notes, p, 0));
    }
    if p > 1 && mtp > 0 {
        notes.push(format!("--parallel {p} and --mtp {mtp}: not supported together, decoding without MTP drafts"));
        return Ok((notes, p, 0));
    }
    let why = if mtp == 0 { None }
        else if n_nextn == 0 { Some("this model has no MTP head") }
        else { None };
    let mut k = mtp;
    if let Some(why) = why { notes.push(format!("--mtp {mtp}: {why}: decoding without drafts")); k = 0; }
    Ok((notes, p, k))
}

/// Resolve `--mtp-model` / `--draft-model` (`.gguf` file, HF `.safetensors` file, or directory containing either
/// `model.gguf`/`model-dflash-q8_0.gguf` or `model.safetensors` + `config.json`) and open it as a companion GGUF.
/// If `.gguf` is missing and `.safetensors` +
/// `config.json` are present, converts natively in Rust.
pub fn open_mtp_gguf(path: Option<&Path>) -> anyhow::Result<Option<Gguf>> {
    let Some(p) = path else { return Ok(None) };
    if p.is_file()
        && let Ok(head) = Gguf::head(p)
        && let Some((ref part_path, off, len)) = head.embedded_drafter
    {
        return Ok(Some(Gguf::open_embedded_gguf(part_path, off, len)?));
    }
    let cfg_probe = if p.is_dir() {
        p.join("config.json")
    } else if p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
        p.with_file_name("config.json")
    } else {
        PathBuf::new()
    };
    let is_dflash = cfg_probe.exists() && crate::gguf::is_dflash_config(&cfg_probe);
    let gguf_name = if is_dflash {
        "model-dflash-q4_0.gguf"
    } else {
        "model.gguf"
    };
    let (mut gguf, st_cfg) = if p.is_dir() {
        (p.join(gguf_name), Some((p.join("model.safetensors"), p.join("config.json"))))
    } else if p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
        let out = if is_dflash { p.with_file_name(gguf_name) } else { p.with_extension("gguf") };
        (out, Some((p.to_path_buf(), p.with_file_name("config.json"))))
    } else if p.extension().and_then(|e| e.to_str()) == Some("bin") {
        (p.with_file_name("model.gguf"), None)
    } else {
        (p.to_path_buf(), None)
    };
    if p.is_dir() && !gguf.exists() && !p.join("model.safetensors").exists() {
        // A directory with shards picks the first shard, not `…-00001-of-00004`'s neighbours: `found.sort()` puts
        // `…-00002-…` first once there are ten or more shards.
        if let Ok(rd) = std::fs::read_dir(p) {
            let mut found: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|f| f.extension().and_then(|e| e.to_str()) == Some("gguf"))
                .collect();
            found.sort();
            let sharded = |f: &PathBuf| f.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.contains("-of-"));
            match found.iter().position(sharded) {
                Some(i) => gguf = found.swap_remove(i),
                None => { if let Some(first) = found.into_iter().next() { gguf = first; } }
            }
        }
    }
    if let Some((st, cfg)) = st_cfg
        && (!gguf.exists())
        && st.exists()
        && cfg.exists()
    {
        if is_dflash {
            say!("note: native Rust DFlash conversion {} -> {}", st.display(), gguf.display());
            crate::gguf::convert_safetensors_dflash_to_gguf(&st, &cfg, &gguf, 40)?;
        } else {
            say!("note: native Rust EAGLE3 conversion {} -> {}", st.display(), gguf.display());
            crate::gguf::convert_safetensors_eagle3_to_gguf(&st, &cfg, &gguf, 48)?;
        }
    }
    anyhow::ensure!(
        gguf.exists(),
        "{}: not found (for PyTorch .bin EAGLE3 checkpoints, convert first via tools/convert_eagle3_to_gguf.py)",
        gguf.display()
    );
    Ok(Some(Gguf::open(&gguf)?))
}

pub const LOAD_HINT: &str = "loading the model onto the GPU failed (if VRAM ran out: lower --ctx, add --kv q8, or close programs using VRAM)";

/// Default speculative draft cap when routed MoE experts are partially offloaded: verifying 4 tokens (1 + 3 drafts)
/// avoids the ~2x host expert miss jump seen at 8 tokens (1 + 7 drafts) on CUDA while keeping explicit `--mtp` and
/// calibrated values intact (applies to MTP, DFlash, and standalone draft models).
pub const PARTIAL_MOE_DEFAULT_MTP: usize = 3;

/// The label of the model's drafts in the statistics.
pub fn draft_kind(g: &GpuModel) -> &'static str {
    use crate::serve::DraftModel::*;
    let model = if g.has_dflash() { DFlash } else if g.has_ext_draft() { External } else { Mtp };
    crate::serve::draft_kind(model, crate::serve::ngram_enabled(g.ngram.as_ref()))
}

impl GpuModel<'_> {
    /// The expert cache's counters over all cards.
    pub fn expert_stats(&self) -> ExpertStats {
        let mut s = ExpertStats { all_fast: true, ..Default::default() };
        for p in self.parts() {
            (s.hits, s.misses, s.bytes_per_token) = (s.hits + p.hits, s.misses + p.misses, s.bytes_per_token + p.expert_bytes_per_token());
            let Some(c) = &p.cache else { continue };
            (s.swaps, s.resident, s.total) = (s.swaps + c.swaps, s.resident + c.resident_count(), s.total + c.total_experts());
            (s.cached, s.all_fast) = (true, s.all_fast && p.expert_fast_path());
        }
        s
    }

    /// At the end of a run: its totals, the prompt cache and which experts were used.
    pub fn save_stats(&mut self) -> anyhow::Result<()> {
        let sum = |f: &dyn Fn(&GpuModel) -> usize| self.parts().map(f).sum::<usize>();
        let st = self.expert_stats();
        if st.cached { say!("expert hit rate {:.1}% ({} misses), cache swaps {}", 100.0 * st.hits as f64 / (st.hits + st.misses).max(1) as f64, st.misses, st.swaps); }
        let (tokens, stalls) = (sum(&|p| p.tokens), sum(&|p| p.resumed.get()));
        let busy: f64 = self.parts().map(|p| p.cpu_time.as_secs_f64()).sum();
        // Stalls are a problem the user can act on, so a run that had some says so.
        if stalls > 0 || crate::term::verbose() { say!("worker busy {:.1} µs/token, worker stalls {stalls}", if tokens > 0 { 1e6 * busy / tokens as f64 } else { 0.0 }); }
        crate::detail!("mailbox traffic: {} GPU writes, {} host routing reads (fast path {}, {}/{} experts resident)", sum(&|p| p.mailbox_writes.get()), sum(&|p| p.mailbox_reads.get()),
            if st.cached && st.all_fast { "on" } else { "off" }, st.resident, st.total);
        for (i, p) in self.parts().enumerate().filter(|_| self.parts().count() > 1) {
            crate::detail!("device {i}: {:.2} s forward, {:.2} s copy to the next device", p.split_time.0.as_secs_f64(), p.split_time.1.as_secs_f64());
        }
        if let Err(e) = self.sync_saved_to_prompt_cache() { say!("warning: could not save prompt cache: {e:#}"); }
        for p in self.parts() { if let Some(c) = &p.cache { c.save_profile()?; } }
        Ok(())
    }
}
