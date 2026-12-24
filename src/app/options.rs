//! The options every command that runs a model takes, and what follows from them before one is loaded.
use crate::{backend, files::gguf::Gguf, models::kazet, cpu::{memory, ops::{Sampler, seed}}, say, server::http, settings, vision, with_arch};
use anyhow::Context;
use clap::Args;
use serde_json::json;
use std::{collections::BTreeMap, io::Read, path::{Path, PathBuf}, time::Duration};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChunkArg { Dynamic, Fixed(usize) }

impl std::str::FromStr for ChunkArg {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if s.eq_ignore_ascii_case("dynamic") { return Ok(ChunkArg::Dynamic); }
        s.parse::<usize>().map(ChunkArg::Fixed).map_err(|_| format!("`{s}`: expected a token count or `dynamic`"))
    }
}

#[derive(Args, Clone)]
pub struct Engine {
    /// Render the inline progress panel and live metrics instead of the default timestamped speed logs.
    #[arg(long)]
    pub pretty: bool,
    /// Inline status refresh interval (100ms..=5s; default 500ms).
    #[arg(long, value_parser = parse_status_interval)]
    pub status_interval: Option<Duration>,
    /// Show a Braille graph of recent prefill and decode speed. Requires --pretty.
    #[arg(long, requires = "pretty")]
    pub graph: bool,
    /// The default where a GPU works: fails instead of falling back to the CPU. Taken for older scripts.
    #[arg(long, hide = true)]
    pub gpu: bool,
    /// Copy the weights into anonymous RAM when they fit with 4 GiB to spare, pinned for CUDA when possible; `off`
    /// keeps them mapped from the file. A separate n-gram table always stays mapped.
    #[arg(long, value_name = "on|off", hide_possible_values = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, default_value = "on", overrides_with = "arena")]
    pub arena: bool,
    /// Pin CPU expert workers to physical cores and reserve the first core for the GPU driver thread (Linux).
    /// NemoChonk also locks its experts in RAM, so that the GPU copies them directly; those in VRAM then keep their RAM.
    #[arg(long)]
    pub pin: bool,
    /// Fix the CPU's share of the experts missing from VRAM, between 0 and 1. By default it finds the fastest one by itself.
    #[arg(long, value_parser = parse_cpu_frac)]
    pub cpu_frac: Option<f64>,
    /// Let CUDA compute one expert from pinned host RAM when at least N experts miss VRAM. Requires --arena. Default 0 disables it.
    #[arg(long, default_value_t = 0, value_name = "N", value_parser = parse_host_share)]
    pub host_share: i32,
    /// GPU context length (KV cache size) in tokens. Kaze-T1, Inkling 2, Hy4, GLM, DeepSeek and Gemma 4: the prompt plus reply
    /// limit, the model's trained context when not given (their caches grow with the text).
    #[arg(long, default_value_t = 4096, overrides_with = "ctx")]
    pub ctx: usize,
    /// Prefill chunk in tokens (GPU; 0 = token by token; `dynamic` = the prompt's own buffer in the expert arena)
    /// [default: calibrated, else dynamic].
    #[arg(long)]
    pub chunk: Option<ChunkArg>,
    /// VRAM left free on each device, in MB [default: 512 for the expert slots]. Given, it is also a floor every later
    /// allocation keeps; not given, the engine sizes its buffers as before. One value applies to every device; `512,256`
    /// gives one per device in `--device` order, and `0:512,1:256` gives one per GPU index.
    #[arg(long, value_delimiter = ',')]
    pub vram_margin: Vec<String>,
    /// Speculative decoding with the model's MTP draft head, N drafts per step (GPU; sampling keeps its distribution, greedy output can differ at a near tie)
    /// [default: 0 for NemoChonk, otherwise calibrated, else 0].
    #[arg(long, value_name = "N", default_missing_value = "1", num_args = 0..=1)]
    pub mtp: Option<usize>,
    /// Standalone MTP draft head GGUF (e.g. ~/models-local/mtp-Q8_0.gguf).
    #[arg(long)]
    pub mtp_model: Option<PathBuf>,
    /// External speculative draft model GGUF socket (e.g. future DFlash/EAGLE draft).
    #[arg(long)]
    pub draft_model: Option<PathBuf>,
    /// Drafts copied from earlier text, comma-separated: none, suffix, ngram-simple, ngram-map-k, ngram-map-k4v,
    /// ngram-mod, ngram-cache (combines with --mtp/--mtp-model/--draft-model). `auto`: NemoChonk copies while that is
    /// faster, other models do not.
    #[arg(long, default_value = "auto")]
    pub spec_type: String,
    /// Maximum number of speculative draft tokens verified per step (1..=16).
    #[arg(long, default_value_t = 16)]
    pub spec_draft_n_max: usize,
    /// N-gram lookup key length in tokens (for ngram-simple, ngram-map-k, ngram-map-k4v, ngram-mod).
    #[arg(long, default_value_t = 12)]
    pub spec_ngram_size_n: usize,
    /// N-gram draft window length in tokens (for ngram-simple, ngram-map-k, ngram-map-k4v).
    #[arg(long, default_value_t = 48)]
    pub spec_ngram_size_m: usize,
    /// Minimum hit count before drafting (for ngram-map-k, ngram-map-k4v).
    #[arg(long, default_value_t = 1)]
    pub spec_ngram_min_hits: u16,
    /// Static lookup cache file (llama.cpp binary ngram cache or UTF-8 text scaffold corpus).
    #[arg(long)]
    pub lookup_cache_static: Option<PathBuf>,
    /// Dynamic lookup cache file loaded at startup and updated/saved across requests.
    #[arg(long)]
    pub lookup_cache_dynamic: Option<PathBuf>,
    /// Persistent disk cache file or directory for KV and recurrent prefix states (Warm Start across requests,
    /// model switches and restarts). A directory stores one `<model>-<hash>.stratapc` file per model; a non-existent
    /// directory path must end with `/`.
    #[arg(long, value_name = "PATH")]
    pub prompt_cache: Option<PathBuf>,
    /// Sampling temperature; 0 is greedy [default: the GGUF's `general.sampling.temp`, else 0].
    #[arg(long, value_parser = range(0.0, f32::MAX, false))]
    pub temp: Option<f32>,
    /// Sampling temperature while the model is inside `<think>` (unset: `--temp`). A request may override it.
    #[arg(long, value_parser = range(0.0, f32::MAX, false))]
    pub think_temp: Option<f32>,
    /// Sampling temperature after `</think>` (unset: `--temp`). A request may override it.
    #[arg(long, value_parser = range(0.0, f32::MAX, false))]
    pub answer_temp: Option<f32>,
    /// Sample only from the K most likely tokens (0 = all) [default: the GGUF's `general.sampling.top_k`, else 0].
    #[arg(long)]
    pub top_k: Option<usize>,
    /// Top-p [default: the GGUF's `general.sampling.top_p`, else 1].
    #[arg(long, value_parser = range(0.0, 1.0, true))]
    pub top_p: Option<f32>,
    /// Drop the tokens whose probability is below this times the best one's (llama.cpp min-p; 0 = off)
    /// [default: the GGUF's `general.sampling.min_p`, else 0].
    #[arg(long, value_parser = range(0.0, 1.0, false))]
    pub min_p: Option<f32>,
    /// Default presence penalty (OpenAI `presence_penalty`); needs --temp > 0. Qwen recommends 1.5 against loops.
    #[arg(long, default_value_t = 0.0, value_parser = range(-2.0, 2.0, false), allow_negative_numbers = true)]
    pub presence_penalty: f32,
    /// Default frequency penalty (OpenAI `frequency_penalty`); needs --temp > 0.
    #[arg(long, default_value_t = 0.0, value_parser = range(-2.0, 2.0, false), allow_negative_numbers = true)]
    pub frequency_penalty: f32,
    /// Repeat penalty (llama.cpp `repeat_penalty`; 1 = off, 1.1 is a usual value) on the tokens among the last
    /// --penalty-last-n of the reply. Needs --temp > 0 [default: the GGUF's `general.sampling.penalty_repeat`, else 1].
    #[arg(long, value_parser = range(0.0, 5.0, true))]
    pub repeat_penalty: Option<f32>,
    /// How many of the reply's last tokens the repeat, presence and frequency penalties look at (0 = off, -1 = the whole reply)
    /// [default: the GGUF's `general.sampling.penalty_last_n`, else 64].
    #[arg(long, allow_negative_numbers = true)]
    pub penalty_last_n: Option<i32>,
    /// DRY multiplier (0 = off; 0.8 is the usual value): penalizes a token that would repeat a sequence the reply
    /// already wrote, more the longer the repeat. Stops paragraph loops that a presence penalty does not. Needs --temp > 0.
    #[arg(long, default_value_t = 0.0, value_parser = range(0.0, 5.0, false))]
    pub dry_multiplier: f32,
    #[arg(long, default_value_t = 1.75, value_parser = range(1.0, 4.0, true))]
    pub dry_base: f32,
    /// Repeats up to this many tokens long are free.
    #[arg(long, default_value_t = 2)]
    pub dry_allowed_length: usize,
    /// Random seed for sampling [default: from the clock].
    #[arg(long)]
    pub seed: Option<u64>,
    /// `serve`: ignore the sampling fields of requests (temperature, top_k, top_p, min_p, the penalties, DRY), so the
    /// flags above hold for clients that send their own and cannot be told not to.
    #[arg(long)]
    pub force_sampling: bool,
    /// CPU threads for expert work [default: calibrated, else physical cores (Linux, Windows, macOS)].
    #[arg(long)]
    pub threads: Option<usize>,
    /// Match llama.cpp's CPU numerics on the GPU (q8_K activations, f32 prefill attention, f16 decode attention
    /// accumulator) for parity runs; attention gets much slower.
    #[arg(long)]
    pub llama_numerics: bool,
    /// Enable verbose developer output.
    #[arg(long)]
    pub verbose: bool,
    /// Print how long each part of prefill and decode takes.
    #[arg(long)]
    pub profile: bool,
    /// Also time every GPU operation on its own. The GPU then waits after each, so everything else looks slower.
    #[arg(long)]
    pub profile_kernels: bool,
    /// Lock the experts the GPU streams into RAM, so memory pressure cannot push them back to disk (Linux).
    #[arg(long)]
    pub mlock: bool,
    /// VRAM for expert slots, in MB [default: what is free].
    #[arg(long, value_name = "MB")]
    pub expert_mb: Option<usize>,
    /// Let the GPU read the experts from the mapped model file instead of copying them to slots (integrated GPUs).
    #[arg(long)]
    pub map_experts: bool,
    /// CUDA kernel set to use instead of the card's own: generic, ada, blackwell, or rust (the matrix-vector kernels of `kernels/`).
    #[arg(long, value_name = "SET", hide_possible_values = true, value_parser = ["generic", "ada", "blackwell", "rust"])]
    pub cuda_kernels: Option<String>,
    /// Fewest and most tokens an image may take [default: the projector's].
    #[arg(long, value_name = "N")]
    pub image_min_tokens: Option<usize>,
    #[arg(long, value_name = "N")]
    pub image_max_tokens: Option<usize>,
    /// Append every layer's output to files in this folder, to compare with a reference.
    #[arg(long, hide = true, value_name = "DIR")]
    pub dump: Option<PathBuf>,
    /// Print a digest of every layer's output.
    #[arg(long, hide = true)]
    pub trace: bool,
    /// A measurement `calibrate` started: reads no calibration file and reports a lost GPU by exit status.
    #[arg(long, hide = true)]
    pub calibration_run: bool,
    /// Place experts in layer order and never move them, ignoring and keeping the routing profile, so parity runs
    /// repeat exactly.
    #[arg(long)]
    pub fixed_experts: bool,
    /// NemoChonk on CUDA: let the GPU pick each token's experts and queue whole layers, with the CPU running only the
    /// experts missing from VRAM (default on). Use --gpu-picks off to let the CPU pick them
    #[arg(long, value_name = "on|off", hide_possible_values = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set)]
    pub gpu_picks: Option<bool>,
    /// Run independent CPU and GPU work concurrently (default on). Use --overlap off to serialize it.
    #[arg(long, value_name = "on|off", hide_possible_values = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set)]
    pub overlap: Option<bool>,
    /// How to hold the dense EXL3 projections of a NemoChonk Nano .basalt pack: `native` computes them from the trellis
    /// (less VRAM; CUDA or CPU), `q8_0` converts them at load (faster decode) [default: native on CUDA, otherwise q8_0]
    #[arg(long, value_name = "native|q8_0", hide_possible_values = true, value_parser = ["native", "q8_0"])]
    pub exl3_dense: Option<String>,
    /// Convert the model's 8-bit (Q8_0) dense weights to a smaller format at load: faster decode where VRAM bandwidth is
    /// the limit, and more VRAM for experts, for some quality. Experts and embeddings keep their format [default: off]
    #[arg(long, value_name = "q6_k|q5_k|q4_k", hide_possible_values = true, value_parser = ["q6_k", "q5_k", "q4_k"])]
    pub dense_quant: Option<String>,
    /// Decode faster on a card that holds few experts by not running some of them: an expert outside VRAM that a token
    /// ranks at R or lower among its picks (0-based, by routed weight; in a verify window, every token that picked
    /// it) is neither read nor computed, and its weight is dropped. Experts in VRAM and prompts are unchanged, but the
    /// answers differ from the model's (PolyStrata's route tail skip). 0 is off; main engine and Inkling 2 (there not
    /// with `--fixed-experts`), not with `--parallel`.
    #[arg(long, default_value_t = 0, value_name = "R")]
    pub tail_skip: usize,
    /// Qwen3.8 Flash-Next: the GGUF that holds the n-gram table (`per_layer_token_embd`), for a model file without it
    /// (`-noPLE`) or to use another quant of the table. Without it, a model with no table takes the one file next to
    /// it whose name has "PLE" in it. Also the shard of a split model that is in another folder. With
    /// a table from `--ple`, one missing shard of a split model (the one that held the old table) is skipped.
    #[arg(long)]
    pub ple: Option<PathBuf>,
    /// Host RAM left free for the OS, in MB. The cap is `total RAM - margin` and bounds memory the process owns
    /// (baked tensors, LoRA factors, `--cache-ram`); the mmapped model is evictable page cache and is not counted.
    #[arg(long, default_value_t = 512)]
    pub ram_margin: usize,
    /// Absolute host RAM cap in MB; overrides `--ram-margin`. 0 uses the margin.
    #[arg(long, default_value_t = 0)]
    pub max_ram: usize,
    /// Host memory in MB for parked GPU conversations or fast CPU text chat checkpoints. 0 keeps none.
    #[arg(long, default_value_t = 4096)]
    pub cache_ram: usize,
    /// GGUF LoRA adapter(s) to apply at runtime as "path:scale" (repeatable; CPU and GPU).
    #[arg(long, value_name = "PATH:SCALE", action = clap::ArgAction::Append)]
    pub lora: Vec<String>,
    /// Keep the think block of earlier replies in the prompt (Qwen3.5/3.6 templates' `preserve_thinking`; a request
    /// can set it in `chat_template_kwargs`). The template drops it from replies before the last user message, so
    /// each new user message changes the earlier text and the whole conversation is prefilled again; with this, a
    /// coding agent's long history stays cached across user messages. `--preserve-thinking false` follows the
    /// template's default.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub preserve_thinking: bool,
    /// Let the model think before answering (chat and `serve`); `--think false` turns it off. A request's `chat_template_kwargs.enable_thinking` overrides it in `serve`.
    #[arg(long = "think", default_value_t = true, action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    pub think_default: bool,
    /// A Jinja chat template file to build the prompt with instead of the model's (chat and `serve`), as llama.cpp's
    /// `--chat-template-file`. Tool calls and thinking still follow the model's own format.
    #[arg(long, value_name = "FILE")]
    pub chat_template: Option<PathBuf>,
    /// Build the prompt with the model's own chat template as written, through the Jinja engine, instead of the
    /// built-in renderer (chat and `serve`).
    #[arg(long)]
    pub jinja: bool,
    /// Cap tokens inside `<think>` in `chat` and `serve`, then insert the template’s closing `</think>` tag (0 = unlimited). A request's `thinking_budget` overrides it.
    #[arg(long, default_value_t = 0)]
    pub thinking_budget: usize,
    /// `serve`: the reasoning effort of a request that names none, as its `reasoning_effort`: none, off, minimal,
    /// low, medium, high, xhigh, max, or a number from 0 to 0.99 (Inkling 2). A request's own value wins. `chat` of
    /// NemoChonk Nano reads it too.
    #[arg(long, value_parser = parse_effort)]
    pub reasoning_effort: Option<String>,
    /// KV cache format (GPU): f16, q8 (q8_0, half KV memory), q4 (q4_0, quarter KV memory), or q2 (2-bit affine,
    /// 5.3x smaller KV memory for 512k-1M ctx; numerics differ from f16). A "K-V" pair like f16-q8 sets the two
    /// cache types independently.
    #[arg(long, default_value = "f16", value_parser = parse_kv_arg, overrides_with = "kv")]
    pub kv: String,
    /// KV cache in host RAM: `all` for every attention layer, or N for the layers from block N on (counted from 0).
    /// The VRAM it frees holds expert slots.
    #[arg(long, value_name = "all|N", value_parser = parse_kv_host)]
    pub kv_host: Option<String>,
    /// Where to run: cuda, vulkan, hip or cpu [default: cuda if it loads, else vulkan, else cpu]. Experts that do not fit in VRAM run on the CPU.
    #[arg(long, value_parser = ["cuda", "vulkan", "hip", "cpu"])]
    pub backend: Option<String>,
    /// GPU index, or several separated by commas (such as 0,1) to split the layers over those GPUs in proportion to
    /// their free VRAM.
    #[arg(long, default_value = "0", value_delimiter = ',')]
    pub device: Vec<usize>,
    /// Share of the layers per device of a `--device 0,1` split, in `--device` order (such as 30,70 to give a card
    /// on a slow PCIe link fewer layers) [default: in proportion to free VRAM].
    #[arg(long)]
    pub split: Option<String>,
    /// Run the first layers on RustingStrata workers at HOST:PORT.
    #[arg(long, value_delimiter = ',')]
    pub rpc: Vec<String>,
    /// Secret that `--rpc` and `rpc-worker` share, or `@FILE` to read it from a file.
    #[arg(long, value_name = "KEY|@FILE")]
    pub rpc_key: Option<String>,
    /// Prompts shorter than this skip the batched prefill [default: from `strata calibrate`, else 32].
    #[arg(long)]
    pub short: Option<usize>,
    /// Sequences in GPU memory at once (`serve --parallel`).
    #[arg(skip)]
    pub parallel: usize,
    /// `mtp_model` was found next to the model, not given: drafts stay at the calibrated count, else 0.
    #[arg(skip)]
    pub mtp_auto: bool,
    /// Multimodal projector (mmproj) GGUF used by `--image` (default: an `mmproj*.gguf` next to the model; `none`
    /// loads no projector).
    #[arg(long)]
    pub mmproj: Option<PathBuf>,
    /// `serve`: the projector and n-gram table the page chose for a model, by model file (`Engine::set_aux`).
    #[arg(skip)]
    pub aux: BTreeMap<PathBuf, (Option<PathBuf>, Option<PathBuf>)>,
    /// The sampling values the loaded GGUF's `general.sampling.*` supplied (`Sampling`, set before its sampler is
    /// built); empty for a model that has none or a command with no GGUF.
    #[arg(skip)]
    pub sampling: crate::text::sampling::Sampling,
}

impl Default for Engine {
    /// The options of a command line that gives none.
    fn default() -> Self {
        let c = Engine::augment_args(clap::Command::new("").no_binary_name(true));
        <Engine as clap::FromArgMatches>::from_arg_matches(&c.get_matches_from(Vec::<String>::new())).expect("no option is required")
    }
}

impl Engine {
    pub fn status_options(&self) -> anyhow::Result<(Duration, bool, bool)> {
        let interval = configured_status_interval(self.status_interval, self.pretty);
        Ok((interval, self.pretty, self.graph))
    }

    /// `--exl3-dense`, or its default for the backend.
    pub fn exl3_native(&self) -> anyhow::Result<bool> {
        // Without `--backend`, the first of CUDA and Vulkan that loads.
        let cuda = || self.backend.as_deref().map_or_else(crate::backend::cuda::present, |b| b == "cuda");
        match self.exl3_dense.as_deref() {
            Some("native") => {
                anyhow::ensure!(!self.gpu() || cuda(), "--exl3-dense native needs CUDA or the CPU; use q8_0 on this backend");
                Ok(true)
            }
            Some(_) => Ok(false),
            None => Ok(self.gpu() && cuda()),
        }
    }

    /// Opens the model of a command that generates text, with what its calibration and its file set.
    pub fn open(&mut self, path: &Path) -> anyhow::Result<Gguf> { self.open_with(path, false) }
    /// `open` with the page-cache preload left for later (`Gguf::start_deferred_preload`).
    pub fn open_deferred(&mut self, path: &Path) -> anyhow::Result<Gguf> { self.open_with(path, crate::files::gguf::preload_defer_in_serve()) }
    fn open_with(&mut self, path: &Path, defer: bool) -> anyhow::Result<Gguf> {
        self.own_calib(path);
        let g = self.open_model_with_defer(path, defer)?;
        self.take_sampling(&g);
        self.own_warn(&g);
        Ok(g)
    }

    /// Right before the load, with `--ctx` final: the VRAM reserve and the thread pool, which `GpuModel` sets up itself.
    pub fn before_load(&self, g: &Gguf) {
        if crate::models::qwen::runs(g.arch_name()) { return; }
        self.own_reserve(g);
        self.ds_threads();
    }

    pub fn open_model(&mut self, path: &Path) -> anyhow::Result<Gguf> {
        self.open_model_with_defer(path, false)
    }

    pub fn open_model_with_defer(&mut self, path: &Path, defer_preload: bool) -> anyhow::Result<Gguf> {
        let mut g = Gguf::open_with_moe_options(path, crate::files::gguf::MoeOptions {
            arena: self.arena, pin: self.pin,
            cpu_frac: self.cpu_frac, host_share: self.host_share,
            defer_preload,
            nemo_drafts: if self.parallel > 1 { 0 } else { self.mtp.unwrap_or(0).min(3) },
            exl3_dense: self.exl3_native()?,
        })?;
        if let Some(q) = &self.dense_quant {
            g.shrink_dense(match q.as_str() { "q6_k" => 14, "q5_k" => 13, _ => 12 })?;
        }
        if kazet::is(&g) {
            self.ctx = crate::ctx_limit(kazet::WINDOW);
            anyhow::ensure!(self.rpc.is_empty() && self.aux_model_path().is_none() && self.lora.is_empty()
                && self.mtp.unwrap_or(0) == 0, "Kaze-T1 does not support RPC, speculative decoding or LoRA");
            self.to_cpu("Kaze-T1");
            return Ok(g);
        }
        // The GPU forwards know DeltaNet and attention layers only.
        if matches!(g.arch_name(), "lfm3" | "nanbeige") { let name = g.arch_name().to_string(); self.to_cpu(&name); }
        if !self.rpc.is_empty() && g.get("general.architecture").ok().and_then(|v| v.as_str()).is_some_and(|a| !crate::models::qwen::runs(a)) {
            anyhow::bail!("--rpc needs a Qwen-family model");
        }
        // A model without an MTP head takes an embedded `.basalt` drafter or the head file next to it,
        // unless a draft file is given or `--mtp 0`.
        if self.gpu() && self.aux_model_path().is_none() && self.mtp != Some(0) && g.embedded_drafter.is_some() {
            say!("MTP/draft head: embedded in {}", path.display());
            self.mtp_model = Some(path.to_path_buf());
            self.mtp_auto = true;
        } else if self.gpu() && self.aux_model_path().is_none() && self.mtp != Some(0) && !model_has_mtp(&g, false)
            && g.get("general.architecture").ok().and_then(|v| v.as_str()).is_some_and(|a| crate::models::qwen::runs(a))
            && let Some(p) = find_mtp_head(path, &g) {
            say!("MTP head: {}", p.display());
            self.mtp_model = Some(p);
            self.mtp_auto = true;
        }
        if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some(crate::models::nemochonk::ARCH) {
            self.ds_threads();
            self.nemo_mtp(path, &mut g)?;
        }
        // PTQ1 repacking and tokenization can start Rayon before runner gets control.
        if !self.gpu() && g.get("general.architecture").ok().and_then(|v| v.as_str())
            .is_some_and(|arch| crate::models::qwen::runs(arch)) {
            let path_cal = calibration_path(path, "cuda", &self.device);
            let cal = read_calibration(path, &path_cal, false);  // `runner` reads it again and says why it is ignored
            if let Some(n) = self.worker_threads(&cal, true) { global_pool(n); }
        }
        Ok(g)
    }

    /// The MTP head of a NemoChonk file that has none: `--mtp-model`, else with `--mtp N` the only `.basalt` pack next
    /// to the model whose head fits.
    pub fn nemo_mtp(&self, path: &Path, g: &mut Gguf) -> anyhow::Result<()> {
        // `--mtp-model` alone drafts one token, as on the main engine.
        let drafts = self.mtp.unwrap_or(self.mtp_model.is_some() as usize).min(3);
        if !self.gpu() || self.parallel > 1 || drafts == 0 { return Ok(()); }
        if !g.has_nemo_mtp() {
            let Some(p) = self.mtp_model.clone().or_else(|| find_nemo_mtp(path, g)) else { return Ok(()) };
            g.attach_nemo_mtp(&p)?;
            say!("MTP head: {}", p.display());
        }
        g.moe.nemo_drafts = drafts;
        Ok(())
    }

    pub fn worker_threads(&self, cal: &serde_json::Value, memory_bound: bool) -> Option<usize> {
        // `threads` 0 in a calibration file means unset.
        self.threads.or_else(|| cal["threads"].as_u64().map(|n| n as usize).filter(|&n| n > 0))
            .or_else(|| if memory_bound { physical_cores() } else { None })
    }

    /// The n-gram table for `model`: the page's choice for it, else `--ple` (a `--router` section's `ple`).
    pub fn ple_for(&self, model: &Path) -> Option<&Path> {
        self.aux.get(model).and_then(|a| a.1.as_deref()).or(self.ple.as_deref())
    }

    /// The projector for `model`: the page's choice for it, else `--mmproj`, else an `mmproj*.gguf` next to it, else
    /// the model itself when it embeds the vision tower; `none` gives none.
    pub fn mmproj_for(&self, model: &Path) -> Option<PathBuf> {
        match self.aux.get(model).and_then(|a| a.0.as_ref()).or(self.mmproj.as_ref()) {
            Some(p) if p.as_os_str() == "none" => None,
            Some(p) => Some(p.clone()),
            None => vision::find_sibling(model).or_else(|| vision::embedded(model)),
        }
    }

    /// Whether `--vram-margin` was given (or sent by `/api/load`). The floor and the reserves only apply then; a run
    /// without it keeps the 512 MB of slot margin and budgets it had before them.
    pub fn margin_given(&self) -> bool { !self.vram_margin.is_empty() }

    /// The `--vram-margin` value as the engine reads it: the 512 MB default when the flag was not given.
    pub fn margin_spec(&self) -> Vec<String> {
        if self.margin_given() { self.vram_margin.clone() } else { vec!["512".into()] }
    }

    /// Update the vision encoder's GPU target and VRAM margin (the first `--device` and its margin, or 0 when
    /// `--vram-margin` was not given). 
    pub fn vision_gpu(&self) -> anyhow::Result<()> {
        if self.gpu() {
            // The vision encoder's GPU is the first `--device`, and keeps that device's margin free: it opens its own
            // backend instance, which nothing else sets the margin on.
            let mb = if self.margin_given() { vram_margins(&self.vram_margin, &self.device)? } else { vec![0] };
            vision::use_gpu(self.backend.clone(), self.device.first().copied().unwrap_or(0), mb.first().copied().unwrap_or(0) << 20);
        }
        Ok(())
    }

    /// Publish these options for the code below the command line. Before every load, as it also takes back what the
    /// last model's calibration and engine set. `device_given`: `--device` was named (also by `--preset`, `--router`
    /// or the page), as DeepSeek otherwise runs on every CUDA device.
    pub fn apply(&self, device_given: bool) -> anyhow::Result<()> {
        self.vision_gpu()?;
        let cpu = self.on_cpu();
        anyhow::ensure!(!(self.gpu && cpu), "--gpu and --backend {} contradict each other", self.backend.as_deref().unwrap_or_default());
        if self.device.len() > 1 { split_arg(self.split.as_deref(), self.device.len())?; }
        if let Some(d) = &self.dump { std::fs::create_dir_all(d).with_context(|| format!("--dump {}", d.display()))?; }
        let kv = kv_types(&self.kv)?;
        let rpc_key = self.rpc_key.as_deref().map(secret).transpose()?.unwrap_or_default();
        settings::update(|s| {
            s.gpu = cpu.then_some(false);
            s.backend = self.backend.clone().filter(|_| !cpu);
            s.devices = if device_given || self.device != [0] { self.device.clone() } else { vec![] };
            s.split = self.split.clone();
            s.chunk = self.ds_chunk();
            s.cpu_frac = self.cpu_frac;
            s.fixed_experts = self.fixed_experts;
            s.expert_mb = self.expert_mb;
            s.map_experts = self.map_experts;
            s.kv = Some(kv);
            s.kv_host = self.kv_host.clone();
            s.llama_numerics = self.llama_numerics;
            s.mlock = self.mlock;
            s.verbose |= self.verbose;
            s.profile = self.profile;
            s.profile_kernels = self.profile_kernels;
            s.gpu_picks = self.gpu_picks.unwrap_or(true);
            s.dump = self.dump.clone();
            s.trace = self.trace;
            s.image_min_tokens = self.image_min_tokens;
            s.image_max_tokens = self.image_max_tokens;
            s.rpc_key = rpc_key;
            s.cuda_kernels = self.cuda_kernels.clone();
            s.place = Default::default();
        });
        self.own_margin()
    }

    /// `--backend` names the CPU.
    fn on_cpu(&self) -> bool { self.backend.as_deref() == Some("cpu") }
    /// The model runs on a GPU: the one named, else whichever works.
    pub fn gpu(&self) -> bool { !self.on_cpu() && (self.gpu || self.backend.is_some() || backend::any()) }
    /// Models without a GPU forward.
    fn to_cpu(&mut self, name: &str) {
        if self.on_cpu() { return; }
        if self.gpu() { say!("{name} runs on the CPU"); }
        (self.gpu, self.backend) = (false, Some("cpu".into()));
    }

    /// `apply` for a command that loads one model.
    pub fn apply_args(&self) -> anyhow::Result<()> { self.apply(DEVICE_GIVEN.load(std::sync::atomic::Ordering::Relaxed)) }

    /// DeepSeek's rayon pool: `--threads`, else one thread a physical core. The CPU computes the experts VRAM
    /// misses, memory-bound work that SMT siblings only slow (as on the main engine). Before the first rayon use.
    pub fn ds_threads(&self) {
        if let Some(n) = self.threads.or_else(physical_cores) { global_pool(n); }
    }

    /// `--vram-margin` for the models that keep their VRAM state in `tensor::mat` (DeepSeek, GLM, Gemma 4, Hy4,
    /// Kolibri, GigaChat 4, Raon and Inkling 2). Given: the weight budget leaves that much of every device free and
    /// every later allocation keeps it free (`Backend::set_vram_margin`). Not given: no margin and no floor, and
    /// `own_reserve` hands Inkling 2 and GigaChat 4, the two that always took it, the 512 MB default. Before the model
    /// opens the GPUs, so the budget is computed with it. The main engine's `GpuModel` takes the flag through
    /// `load_split_margins`. Also sets `--tail-skip`, which Inkling 2's CPU worker reads (it answers one request at a
    /// time).
    pub fn own_margin(&self) -> anyhow::Result<()> {
        crate::engine::overlap::configure(self.overlap);
        crate::backend::set_margin_floor(self.margin_given());
        let mb = if self.margin_given() { vram_margins(&self.vram_margin, &self.device)? } else { vec![] };
        crate::tensor::mat::dev_set_margin_mb(&mb);
        crate::cpu::worker::set_tail_skip(self.tail_skip);
        Ok(())
    }

    /// The VRAM a model's own forward needs beyond its weight budget and `--vram-margin`: the K/V cache, the state and
    /// the prompt scratch, which are allocated after the budget fills. `tensor::mat::reserve_for` turns `--ctx` and
    /// the prefill chunk into a size; 0 for the architectures without a measurement. Only when `--vram-margin` was
    /// given: without it the budget is the fraction's, as before the floor. Called where the architecture is known,
    /// before its forward opens the GPUs.
    pub fn own_reserve(&self, g: &Gguf) {
        let Some(arch) = g.get("general.architecture").ok().and_then(|v| v.as_str()) else { return };
        if crate::models::qwen::runs(arch) { return; }
        if !self.margin_given() {
            // Inkling 2 and GigaChat 4 always sized their pool and budget with the 512 MB default; the others had none.
            if crate::models::inkling2::is_arch(arch) || arch == crate::models::gigachat4::ARCH {
                if let Ok(mb) = vram_margins(&self.margin_spec(), &self.device) { crate::tensor::mat::dev_set_margin_mb(&mb); }
            }
            return;
        }
        // What the engines read: `--ctx` through `crate::ctx_limit`, else the trained context (Hy4 and Raon default to
        // 32768 when the file does not say).
        let trained = g.meta.get(&format!("{arch}.context_length")).and_then(|v| v.as_u64()).map(|v| v as usize)
            .unwrap_or(if arch == crate::models::hy4::ARCH || arch == crate::models::raon::ARCH { 32768 } else { self.ctx });
        let ctx = crate::ctx_limit(trained);
        crate::tensor::mat::dev_set_reserve(crate::tensor::mat::reserve_for(arch, ctx, own_chunk(arch)));
    }

    /// Take the calibrated chunk and CPU share of a model `Engine::runner` does not load. After `apply`; what the
    /// command line names wins.
    pub fn own_calib(&self, model: &Path) {
        if self.calibration_run { return; }
        // The header only: a full open maps the other shards and `--ple` and says so, and `open_model` says it again.
        let Some(arch) = Gguf::arch(model) else { return };
        if crate::models::qwen::runs(arch.as_str()) { return; }
        // A CPU-only DeepSeek or NemoChonk run has no GPU chunk or CPU/GPU split to calibrate. Avoid opening a device
        // and compiling its kernels just to look for a calibration file.
        if (arch == "deepseek41" || arch == crate::models::nemochonk::ARCH)
            && settings::get().gpu == Some(false) { return; }
        // Like `runner`, look up the file under the backend that really opened: with no --backend, CUDA may fall
        // back to Vulkan, and `calibrate` writes the file under that name.
        let Some(&d) = self.device.first() else { return };
        let Ok(b) = backend::open(self.backend.as_deref(), d) else { return };
        let path = calibration_path(model, b.name(), &self.device);
        let Ok(bytes) = std::fs::read(&path) else { return };
        let Ok(v) = serde_json::from_slice::<serde_json::Value>(&bytes) else { return };
        let gpu = b.device();
        if !calibration_fits(&v, &gpu) { return; }
        if v["bytes"].as_u64().is_some_and(|n| std::fs::metadata(model).is_ok_and(|m| m.len() != n)) { return; }
        settings::update(|s| {
            if s.chunk.is_none() { s.chunk = v["chunk"].as_u64().map(|n| n as usize).filter(|n| (1..=1 << 20).contains(n)); }
        });
    }

    /// Fills settings not given on the command line from the model's calibration file, else built-in defaults.
    pub fn ram_cap(&self) -> Option<u64> { memory::ram_cap((self.ram_margin as u64) << 20, (self.max_ram as u64) << 20) }
    /// A copy with the load options of an `/api/load` body applied (`ctx`, `kv`, `cache_ram`, `vram_margin`, `mtp`,
    /// `chunk`); a field that is absent or null keeps its value. `vram_margin` takes a number of MB for every device,
    /// as before, or the flag's per-device string (`512,256`, `0:512,1:256`).
    pub fn with(&self, v: &serde_json::Value) -> anyhow::Result<Engine> {
        let num = |k: &str, lo: u64, hi: u64| -> anyhow::Result<Option<usize>> {
            if v[k].is_null() { return Ok(None); }
            let n = v[k].as_u64().filter(|n| (lo..=hi).contains(n)).with_context(|| format!("{k} must be a whole number from {lo} to {hi}"))?;
            Ok(Some(n as usize))
        };
        let mut e = self.clone();
        if let Some(n) = num("ctx", 256, 1 << 20)? { e.ctx = n; }
        if let Some(n) = num("cache_ram", 0, 1 << 20)? { e.cache_ram = n; }
        if let Some(n) = num("mtp", 0, 8)? { e.mtp = Some(n); }
        if v["chunk"].as_str().is_some_and(|s| s.eq_ignore_ascii_case("dynamic")) { e.chunk = Some(ChunkArg::Dynamic); } else if let Some(n) = num("chunk", 0, 1 << 20)? { e.chunk = Some(ChunkArg::Fixed(n)); }
        // 0 is the server's own; `serve` puts `--threads` back for it.
        if let Some(n) = num("threads", 0, 1024)? { e.threads = (n > 0).then_some(n); }
        if let Some(n) = num("parallel", 1, 255)? {
            // A load with several slots turned MTP off (`resolve_flags`); with one slot again it takes its default back.
            if e.parallel > 1 && n == 1 && v["mtp"].is_null() { e.mtp = None; }
            e.parallel = n;
        }
        if !v["device"].is_null() {
            // As `--device` takes it: `0` or `0,1`.
            e.device = v["device"].as_str().and_then(|s| s.split(',').map(|d| d.trim().parse().ok()).collect::<Option<Vec<usize>>>())
                .context("device must be GPU indexes separated by commas, such as 0 or 0,1")?;
        }
        // After `device`: a per-device margin is checked against the devices this load will use, whether it came from
        // this request or was carried over from an earlier one; a carried `--split` is checked against the new count.
        if let Some(spec) = load_margin(&v["vram_margin"], &e.device)? {
            e.vram_margin = spec;
        } else if !v["device"].is_null() && e.margin_given() {
            vram_margins(&e.vram_margin, &e.device)?;
        }
        if !v["device"].is_null() { let _ = split_arg(e.split.as_deref(), e.device.len())?; }
        if !v["kv"].is_null() {
            e.kv = v["kv"].as_str().filter(|k| kv_types(k).is_ok()).context("kv must be one of the --kv values, such as f16, q8, q5, q4, q2 or turbo4")?.into();
        }
        if !v["status_interval"].is_null() {
            e.status_interval = Some(parse_status_interval(v["status_interval"].as_str().context("status_interval must be a duration string")?).map_err(anyhow::Error::msg)?);
        }
        if !v["pretty"].is_null() { e.pretty = v["pretty"].as_bool().context("pretty must be true or false")?; }
        if !v["graph"].is_null() {
            e.graph = v["graph"].as_bool().context("graph must be true or false")?;
        } else if !v["status_graph"].is_null() {
            // Accept the old key in API load bodies for existing clients.
            e.graph = v["status_graph"].as_bool().context("status_graph must be true or false")?;
        }
        Ok(e)
    }

    /// The `mmproj` and `ple` of an `/api/load` body, kept for `model` only: a GGUF file by its full path, `""` for
    /// the server's default (the flag, else a file next to the model) and, for `mmproj`, `"none"`.
    pub fn set_aux(&mut self, v: &serde_json::Value, model: &Path) -> anyhow::Result<()> {
        let mut a = self.aux.get(model).cloned().unwrap_or_default();
        for (k, slot) in [("mmproj", &mut a.0), ("ple", &mut a.1)] {
            if v[k].is_null() { continue; }
            let s = v[k].as_str().with_context(|| format!("{k} must be a path"))?.trim();
            *slot = match s {
                "" => None,
                "none" if k == "mmproj" => Some("none".into()),
                _ => { let p = PathBuf::from(s); gguf_file(&p)?; Some(p) }
            };
        }
        if a == (None, None) { self.aux.remove(model); } else { self.aux.insert(model.to_path_buf(), a); }
        Ok(())
    }


    pub fn ngram_config(&self) -> anyhow::Result<crate::engine::ngram::NgramConfig> {
        let types = crate::engine::ngram::SpecType::parse_list(&self.spec_type)?;
        anyhow::ensure!((1..=crate::cpu::worker::TMAX - 1).contains(&self.spec_draft_n_max),
            "--spec-draft-n-max {}: must be between 1 and {}", self.spec_draft_n_max, crate::cpu::worker::TMAX - 1);
        Ok(crate::engine::ngram::NgramConfig {
            types,
            auto: self.spec_type == "auto",
            draft_max: self.spec_draft_n_max,
            size_n: self.spec_ngram_size_n.max(1),
            size_m: self.spec_ngram_size_m.max(1),
            min_hits: self.spec_ngram_min_hits.max(1),
            mod_n_match: self.spec_ngram_size_n.max(1),
            mod_n_min: 2,
            lookup_cache_static: self.lookup_cache_static.clone(),
            lookup_cache_dynamic: self.lookup_cache_dynamic.clone(),
            n_vocab: 0,
        })
    }
    pub fn sampler(&self) -> Sampler {
        let d = self.sampling_flags().resolve(&self.sampling).defaults;
        Sampler { temp: d.temp, top_k: d.top_k, top_p: d.top_p, min_p: d.min_p, rng: seed(self.seed), think_temp: self.think_temp, answer_temp: self.answer_temp,
            presence: self.presence_penalty, frequency: self.frequency_penalty, repeat: d.repeat,
            last_n: d.last_n, dry_mult: self.dry_multiplier,
            dry_base: self.dry_base, dry_allowed: self.dry_allowed_length, ..Sampler::greedy() }
    }
    /// The sampling flags that were given, for `Sampling::resolve` (the ones that were not keep `None`).
    pub fn sampling_flags(&self) -> crate::text::sampling::Sampling {
        crate::text::sampling::Sampling { temp: self.temp, top_k: self.top_k, top_p: self.top_p, min_p: self.min_p,
            repeat: self.repeat_penalty, last_n: self.penalty_last_n }
    }
    /// Take the sampling defaults of a loaded GGUF (`general.sampling.*`) for the samplers built from here on, and
    /// say so once. A GGUF that sets no temperature stays greedy unless a flag says otherwise (a note with
    /// `--verbose`).
    pub fn take_sampling(&mut self, g: &Gguf) {
        self.sampling = crate::text::sampling::Sampling::from_meta(&g.meta);
        if let Some(line) = self.sampling.describe() { say!("{line}"); }
        if let Some(line) = self.sampling_flags().resolve(&self.sampling).warning { crate::detail!("{line}"); }
    }
    /// What a model of `engine` is loaded with.
    pub fn own_opts(&self, model: &Path) -> anyhow::Result<crate::engine::Opts> {
        Ok(crate::engine::Opts {
            sampler: self.sampler(), seed: self.seed, think: self.think_default, effort: self.reasoning_effort.clone(), thinking_budget: self.thinking_budget,
            mmproj: self.mmproj_for(model), draft_model: self.draft_model.clone(), ngram: self.ngram_config()?, mtp: self.mtp(),
            chunk: self.ds_chunk(), ctx: 0, parallel: self.parallel.max(1), serving: false, flags: std::sync::Arc::new(self.clone()), model: model.to_path_buf(),
        })
    }


    pub fn ds_chunk(&self) -> Option<usize> {
        match self.chunk { Some(ChunkArg::Fixed(n)) => Some(n), _ => None }
    }

    pub fn chunk(&self) -> usize {
        match self.chunk { Some(ChunkArg::Fixed(n)) => n, Some(ChunkArg::Dynamic) | None => auto_min_chunk(self.ctx) }
    }
    pub fn mtp(&self) -> usize { self.mtp.unwrap_or(0) }
    pub fn aux_model_path(&self) -> Option<&Path> { self.draft_model.as_deref().or(self.mtp_model.as_deref()) }

    pub fn calib_aux(&self) -> Option<(&'static str, PathBuf)> {
        self.draft_model.clone().map(|p| ("--draft-model", p))
            .or_else(|| self.mtp_model.clone().map(|p| ("--mtp-model", p)))
    }


    /// `--spec-type` names a drafter.
    fn copies(&self) -> bool { !matches!(self.spec_type.as_str(), "none" | "auto") }

    /// Says which draft options do nothing for a model outside the main engine (`engine::runs`).
    pub fn own_warn(&self, g: &Gguf) {
        let Some(arch) = g.get("general.architecture").ok().and_then(|v| v.as_str()) else { return };
        if crate::models::qwen::runs(arch) { return; }
        if !self.lora.is_empty() { say!("warning: '{arch}' models do not apply LoRA adapters: --lora is ignored"); }
        let mtp = self.mtp.is_some_and(|n| n > 0) || self.mtp_model.is_some();
        if arch == crate::models::nemochonk::ARCH && g.nemo_mtp().is_some() {
            if self.parallel > 1 || self.mtp.is_some_and(|n| n > 3) {
                say!("NemoChonk: using {} drafts (up to 3, single slot only)", g.moe.nemo_drafts);
            }
            if self.draft_model.is_some() { say!("NemoChonk takes no --draft-model: ignored"); }
            if self.mtp_model.is_some() && g.has_nemo_mtp() {
                say!("NemoChonk: this file has its own MTP head, ignoring --mtp-model");
            }
            return;
        }
        // NemoChonk drafts with its MTP head and with n-grams (`--spec-type`).
        if arch == crate::models::nemochonk::ARCH && !mtp {
            if self.draft_model.is_some() { say!("warning: '{arch}' models take no --draft-model: ignored"); }
            return;
        }
        if arch == crate::models::nemochonk::ARCH && mtp {
            let why = if self.parallel > 1 { "MTP needs a single slot (--parallel 1)" }
                else if !self.gpu() { "MTP needs a GPU" }
                else if self.mtp == Some(0) { "--mtp 0" }
                else { "this file has no MTP head and no single .basalt pack with one is next to it: give the pack with --mtp-model" };
            say!("warning: NemoChonk decodes without drafts: {why}");
            return;
        }
        // GigaChat 4 drafts one token a step with the MTP block of its own file.
        if arch == crate::models::gigachat4::ARCH {
            if self.mtp.is_some_and(|n| n > 1) { say!("warning: '{arch}' models draft one MTP token a step: --mtp counts as 1"); }
            if self.mtp_model.is_some() || self.draft_model.is_some() || self.copies() {
                say!("warning: '{arch}' models draft only with the MTP block of the file: --mtp-model, --draft-model and --spec-type are ignored");
            }
            return;
        }
        // Muse Glimmer drafts with its bundled DFlash2 file (`--draft-model`); it has no MTP head or n-grams.
        if arch == crate::models::muse_glimmer::ARCH {
            if mtp { say!("warning: '{arch}' models have no MTP drafts: --mtp and --mtp-model are ignored"); }
            if self.copies() { say!("warning: '{arch}' models do not support --spec-type: ignored"); }
            return;
        }
        // Inkling 2 drafts with a DSpark file (`--draft-model`) and with n-grams (`--spec-type`); it has no MTP head.
        if crate::models::inkling2::is_arch(arch) {
            if mtp { say!("warning: '{arch}' models have no MTP drafts: --mtp and --mtp-model are ignored"); }
        } else if mtp || self.draft_model.is_some() || self.copies() {
            say!("warning: '{arch}' models decode without drafts: --mtp, --mtp-model, --draft-model and --spec-type are ignored");
        }
    }
}

/// A clap parser for a sampling number in `lo..=hi` (`lo` excluded when `open`), the ranges `serve` checks per
/// request: a repeat penalty of 0 or a min-p above 1 otherwise ends every reply in "NaN or infinite logits".
pub fn range(lo: f32, hi: f32, open: bool) -> impl Fn(&str) -> Result<f32, String> + Clone + Send + Sync + 'static {
    move |s| {
        let f: f32 = s.parse().map_err(|e| format!("{e}"))?;
        let ok = f.is_finite() && (if open { f > lo } else { f >= lo }) && f <= hi;
        if ok { Ok(f) } else if hi == f32::MAX { Err(format!("must be a number >= {lo}")) } else { Err(format!("must be a number in {}{lo}, {hi}]", if open { "(" } else { "[" })) }
    }
}

pub fn auto_min_chunk(ctx: usize) -> usize {
    256.min(ctx.max(64))
}

pub fn auto_max_chunk() -> usize {
    16384
}

/// Resolve the independent K and V cache types. `--kv` supplies both unless `--k`/`--v` override a half.
pub fn parse_kv_arg(s: &str) -> Result<String, String> {
    let valid = |x: &str| matches!(x, "f16" | "q8" | "q5" | "q4" | "q2" | "turbo4" | "turbo3" | "turbo2" | "4" | "3" | "2");
    if valid(s) || s.split_once('-').is_some_and(|(a, b)| valid(a) && valid(b)) { Ok(s.to_string()) }
    else { Err(format!("unsupported --kv {s} (f16, q8, q5, q4, q2, turbo4/3/2 or a pair like f16-q8)")) }
}

pub fn parse_kv_host(s: &str) -> Result<String, String> {
    if s == "all" || s.parse::<usize>().is_ok() { Ok(s.to_string()) }
    else { Err(format!("--kv-host must be `all` or a block number from 0, not {s}")) }
}

pub fn kv_types(kv: &str) -> anyhow::Result<(String, String)> {
    let canon = |s: &str| match s { "4" => "turbo4", "3" => "turbo3", "2" => "turbo2", other => other }.to_string();
    let valid = |s: &str| matches!(s, "f16" | "q8" | "q5" | "q4" | "q2" | "turbo4" | "turbo3" | "turbo2");
    let (k, v) = kv.split_once('-').unwrap_or((kv, kv));
    let (k, v) = (canon(k), canon(v));
    anyhow::ensure!(valid(&k) && valid(&v), "unsupported KV combination K={k}, V={v}");
    Ok((k, v))
}

/// A secret option: `@FILE` stands for the first line of the file.
pub fn secret(v: &str) -> anyhow::Result<String> {
    let v = match v.strip_prefix('@') {
        Some(f) => std::fs::read_to_string(f).with_context(|| format!("reading {f}"))?.lines().next().unwrap_or("").trim().to_string(),
        None => v.to_string(),
    };
    anyhow::ensure!(!v.is_empty(), "empty key");
    Ok(v)
}

pub fn parse_cpu_frac(value: &str) -> Result<f64, String> {
    value.parse().ok().filter(|v| (0.0..=1.0).contains(v))
        .ok_or_else(|| "CPU fraction must be between 0 and 1".into())
}

pub fn format_cpu_frac(v: f64) -> String {
    let r = (v * 100.0).round() / 100.0;
    if r == 0.0 { "0".into() }
    else if (r - 1.0).abs() < 1e-9 { "1".into() }
    else { format!("{r:.2}").trim_end_matches('0').trim_end_matches('.').to_string() }
}

/// `--reasoning-effort`: a level name, or Inkling 2's number from 0 to 0.99 (what a request may send).
pub fn parse_effort(value: &str) -> Result<String, String> {
    const NAMES: [&str; 8] = ["none", "off", "minimal", "low", "medium", "high", "xhigh", "max"];
    let v = value.trim();
    if NAMES.contains(&v) || v.parse::<f32>().is_ok_and(|n| (0.0..=0.99).contains(&n)) { return Ok(v.to_string()); }
    Err(format!("reasoning effort must be one of {} or a number from 0 to 0.99", NAMES.join(", ")))
}

pub fn parse_host_share(value: &str) -> Result<i32, String> {
    value.parse().ok().filter(|&n| n == 0 || n >= 2)
        .ok_or_else(|| "host share must be 0 or at least 2".into())
}

pub fn configured_status_interval(cli: Option<Duration>, pretty: bool) -> Duration {
    // The plain speed lines keep the 2 s step they had before the panel.
    cli.unwrap_or(Duration::from_millis(if pretty { 500 } else { 2000 }))
}

pub fn parse_status_interval(s: &str) -> Result<Duration, String> {
    let (number, unit) = if let Some(v) = s.strip_suffix("ms") { (v, "ms") }
        else if let Some(v) = s.strip_suffix('s') { (v, "s") }
        else { return Err(format!("invalid status interval {s:?}: use milliseconds (e.g. 250ms) or seconds (e.g. 1s)")); };
    let n: u64 = number.parse().map_err(|_| format!("invalid status interval {s:?}: expected a positive duration"))?;
    let ms = if unit == "s" { n.checked_mul(1000).ok_or_else(|| "status interval is too large".to_string())? } else { n };
    if !(100..=5000).contains(&ms) { return Err(format!("status interval must be from 100ms to 5s; got {s:?}")); }
    Ok(Duration::from_millis(ms))
}

/// `/api/load`'s `vram_margin` option as a `--vram-margin` spec: a number for every device, or one of the flag's
/// per-device strings (`512,256`, `0:512,1:256`). `None` when absent or null, so the value stays.
pub fn load_margin(v: &serde_json::Value, devices: &[usize]) -> anyhow::Result<Option<Vec<String>>> {
    if v.is_null() { return Ok(None); }
    let spec = match v {
        serde_json::Value::Number(n) => {
            let mb = n.as_u64().context("vram_margin must be a whole number of MB from 0 to 1048576, or a string like `512,256` or `0:512,1:256`")?;
            anyhow::ensure!(mb <= 1 << 20, "vram_margin must be a whole number of MB from 0 to 1048576, or a string like `512,256` or `0:512,1:256`");
            vec![mb.to_string()]
        }
        serde_json::Value::String(s) => {
            let parts: Vec<String> = s.split(',').map(|p| p.trim().to_string()).collect();
            // An empty entry (`512,,256`, `512,`) is a typo; dropping it would load with other margins than were sent.
            anyhow::ensure!(parts.iter().all(|p| !p.is_empty()), "vram_margin `{s}` has an empty entry");
            parts
        }
        _ => anyhow::bail!("vram_margin must be a whole number of MB, or a string like `512,256` or `0:512,1:256`"),
    };
    anyhow::ensure!(!spec.is_empty(), "vram_margin: no value");
    // The same parser the flag uses, against the server's devices, so a bad value is refused when it is sent rather
    // than when the model loads.
    vram_margins(&spec, devices)?;
    Ok(Some(spec))
}

/// Per-device VRAM margins in MB from `--vram-margin`: one value for every device, one per device like `512,256`,
/// or one per GPU index like `0:512,1:256`. The result is in the order of `devices`.
pub fn vram_margins(spec: &[String], devices: &[usize]) -> anyhow::Result<Vec<usize>> {
    let parse = |s: &str| -> anyhow::Result<(Option<usize>, usize)> {
        let (idx, mb) = match s.split_once(':') {
            Some((i, m)) => (Some(i.trim().parse().with_context(|| format!("--vram-margin {s}: `{}` is not a GPU index", i.trim()))?), m),
            None => (None, s),
        };
        let mb = mb.trim().parse().with_context(|| format!("--vram-margin {s}: `{}` is not a value in MB", mb.trim()))?;
        Ok((idx, mb))
    };
    let vals = spec.iter().map(|s| parse(s)).collect::<anyhow::Result<Vec<_>>>()?;
    anyhow::ensure!(!vals.is_empty(), "--vram-margin needs at least one value");
    if vals.len() == 1 && vals[0].0.is_none() {
        return Ok(vec![vals[0].1; devices.len()]);
    }
    if vals.iter().all(|v| v.0.is_none()) {
        anyhow::ensure!(vals.len() == devices.len(), "--vram-margin {}: {} value(s) for {} device(s) (give one value, \
            or one per device in --device order)", spec.join(","), vals.len(), devices.len());
        return Ok(vals.into_iter().map(|v| v.1).collect());
    }
    anyhow::ensure!(vals.iter().all(|v| v.0.is_some()), "--vram-margin {}: mixing `IDX:MB` and plain MB values", spec.join(","));
    let mut out = vec![0; devices.len()];
    let mut seen = vec![false; devices.len()];
    for (idx, mb) in vals {
        let idx = idx.unwrap();
        let pos = devices.iter().position(|&d| d == idx)
            .with_context(|| format!("--vram-margin: GPU {idx} is not in --device"))?;
        anyhow::ensure!(!seen[pos], "--vram-margin: GPU {idx} is given twice");
        seen[pos] = true;
        out[pos] = mb;
    }
    if let Some(pos) = seen.iter().position(|&s| !s) {
        anyhow::bail!("--vram-margin: no value for GPU {} (give every device one)", devices[pos]);
    }
    Ok(out)
}

/// Sizes rayon's global pool, which can be built once. Not from inside the pool of a `serve` load with the page's
/// `threads`: that size is for that load only.
pub fn global_pool(n: usize) {
    if rayon::current_thread_index().is_none() { let _ = rayon::ThreadPoolBuilder::new().num_threads(n).build_global(); }
}

/// Physical cores, not SMT siblings: the CPU expert workers are memory-bound, and oversubscribing them with the
/// hyperthreads slows the CPU/GPU token loop. Linux reads the CPU topology, Windows asks for its processor cores,
/// macOS reads hw.physicalcpu; other platforms keep every logical CPU.
pub fn physical_cores() -> Option<usize> {
    #[allow(unused_mut, unused_assignments)]
    let mut groups = 0;
    #[cfg(target_os = "linux")]
    { groups = cpu_topology_groups(std::path::Path::new("/sys/devices/system/cpu")); }
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetLogicalProcessorInformationEx(relation: u32, buf: *mut u8, len: *mut u32) -> i32;
        }
        const RELATION_PROCESSOR_CORE: u32 = 0;
        let mut len = 0u32;
        unsafe { GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, std::ptr::null_mut(), &mut len) };
        let mut buf = vec![0u8; len as usize];
        if len > 0 && unsafe { GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, buf.as_mut_ptr(), &mut len) } != 0 {
            groups = count_info_records(&buf[..(len as usize).min(buf.len())]);
        }
    }
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn sysctlbyname(name: *const std::ffi::c_char, oldp: *mut std::ffi::c_void, oldlenp: *mut usize,
                            newp: *mut std::ffi::c_void, newlen: usize) -> std::ffi::c_int;
        }
        let (mut cores, mut len) = (0i32, size_of::<i32>());
        // SAFETY: `cores` is an i32 and `len` its size, as hw.physicalcpu wants.
        let ok = unsafe { sysctlbyname(c"hw.physicalcpu".as_ptr(), (&raw mut cores).cast(), &mut len, std::ptr::null_mut(), 0) };
        if ok == 0 && cores > 0 { groups = cores as usize; }
    }
    let avail = std::thread::available_parallelism().map_or(0, |n| n.get());
    (groups > 0).then(|| if avail > 0 { groups.min(avail) } else { groups })
}

/// Records in a `GetLogicalProcessorInformationEx` buffer: each starts with its relationship and its size (two u32).
#[cfg_attr(not(windows), allow(dead_code))]
pub fn count_info_records(buf: &[u8]) -> usize {
    let (mut off, mut n) = (0, 0);
    while let Some(size) = buf.get(off + 4..off + 8).map(|b| u32::from_ne_bytes(b.try_into().unwrap()) as usize) {
        if size < 8 { break; }
        off += size;
        n += 1;
    }
    n
}

/// The layer shares of `--split` for `n` devices (`None`: not given, or one
/// device).
pub fn split_arg(flag: Option<&str>, n: usize) -> anyhow::Result<Option<Vec<f64>>> {
    let Some(s) = flag.filter(|s| !s.is_empty() && n > 1) else { return Ok(None) };
    crate::engine::split::shares(s, n).map(Some)
}

/// Calibration file for `model` on `backend` and `devices`; CUDA keeps the original name, and a run on several
/// devices has its own file (`-dev0-1`), so it does not replace the one-GPU calibration.
pub fn calibration_path(model: &Path, backend: &str, devices: &[usize]) -> PathBuf {
    let stem = model.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
    let mut sfx = if backend == "cuda" { String::new() } else { format!("-{backend}") };
    if devices.len() > 1 { sfx += &format!("-dev{}", devices.iter().map(|d| d.to_string()).collect::<Vec<_>>().join("-")); }
    crate::experts::slots::cache_dir().join(format!("strata-{stem}{sfx}.json"))
}

pub fn sanitize_cache_stem(raw: &str) -> String {
    const MAX_BYTES: usize = 120;
    let mut out = String::with_capacity(raw.len().min(MAX_BYTES));
    for ch in raw.chars() {
        let safe = if ch.is_control() || matches!(ch, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*') {
            '_'
        } else {
            ch
        };
        if out.len() + safe.len_utf8() > MAX_BYTES {
            break;
        }
        out.push(safe);
    }
    let trimmed = out.trim_matches(|c: char| c == '.' || c.is_whitespace());
    if trimmed.is_empty() {
        "model".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Resolve `--prompt-cache PATH` for `model`: an existing directory or a path ending in a directory separator holds one
/// `<model>-<hash>.stratapc` file per model path (issue #327); any other path stays a single file.
pub fn prompt_cache_path(cache: &Path, model: &Path) -> PathBuf {
    let is_dir = cache.is_dir() || {
        let bytes = cache.as_os_str().as_encoded_bytes();
        bytes.ends_with(b"/") || (cfg!(windows) && bytes.ends_with(b"\\"))
    };
    if !is_dir {
        return cache.to_path_buf();
    }
    let safe = sanitize_cache_stem(&stem(model));
    let id_path = std::fs::canonicalize(model).unwrap_or_else(|_| model.to_path_buf());
    let hash = crate::files::gguf::fnv1a64(id_path.as_os_str().as_encoded_bytes());
    cache.join(format!("{safe}-{hash:016x}.stratapc"))
}

/// The calibration file at `path`, or null when it was measured on another file with the model's name (`warn` says so).
pub fn read_calibration(model: &Path, path: &Path, warn: bool) -> serde_json::Value {
    let v: serde_json::Value = std::fs::read(path).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
    if let Some(n) = v["bytes"].as_u64().filter(|&n| std::fs::metadata(model).is_ok_and(|m| m.len() != n)) {
        if warn { say!("warning: {} was measured on another file with this name ({n} bytes): ignored", path.display()); }
        return serde_json::Value::Null;
    }
    v
}

/// The layers per device that `calibrate` chose, if file `v` has them for these devices: the same GPU indices and
/// names (`Backend::device`) in the same `--device` order.
pub fn calibrated_split(v: &serde_json::Value, devices: &[usize], gpus: &[String]) -> Option<Vec<f64>> {
    let s = &v["split"];
    if s["devices"] != json!(devices) || s["gpus"] != json!(gpus) { return None; }
    let l: Vec<f64> = s["layers"].as_array()?.iter().filter_map(|x| x.as_f64()).filter(|&x| x > 0.0).collect();
    (l.len() == devices.len()).then_some(l)
}

/// Whether calibration file `v` may be used on `gpu` (`Backend::device`). A file names the GPU it was measured on;
/// one without a name (written before that was recorded, or the driver gave none) is accepted.
pub fn calibration_fits(v: &serde_json::Value, gpu: &str) -> bool {
    v["gpu"].as_str().is_none_or(|g| g.is_empty() || gpu.is_empty() || g == gpu)
}

/// Where a tuning value came from, for `settings_line`.
pub fn setting_source(key: &str, given: bool, calibrated: bool) -> &'static str {
    if given { if PRESET.get().is_some_and(|(_, k)| k.iter().any(|k| k == key)) { "preset" } else { "flag" } }
    else if calibrated { "calibration" } else { "default" }
}

/// Checks a path `/api/load` was given: a full path to a GGUF file. Only the first four bytes are read, so a caller
/// learns no more than whether a path is a GGUF file.
pub fn gguf_file(p: &Path) -> anyhow::Result<()> {
    anyhow::ensure!(p.is_absolute(), "{}: give the full path of the file", p.display());
    let mut magic = [0; 4];
    std::fs::File::open(p).and_then(|mut f| f.read_exact(&mut magic)).with_context(|| p.display().to_string())?;
    anyhow::ensure!(&magic == b"GGUF", "{}: not a GGUF file", p.display());
    Ok(())
}

/// Whether the model has a draft head: an MTP head in the file, a DFlash/EAGLE3 head, or an auxiliary draft.
pub fn model_has_mtp(g: &Gguf, aux: bool) -> bool {
    if aux { return true; }
    let arch = g.get("general.architecture").ok().and_then(|v| v.as_str()).unwrap_or("");
    let nextn = g.get(&format!("{arch}.nextn_predict_layers")).ok().and_then(|v| v.as_u64()).unwrap_or(0);
    nextn > 0 || g.meta.keys().any(|k| k.starts_with("dflash.") || k.starts_with("eagle3."))
}

/// An MTP head GGUF (`Gguf::is_mtp_head`) next to `model` that fits its architecture and width: `mtp-<model file
/// name>` first, else the only head in the folder. Several heads and none named for the model: none is taken.
pub fn find_mtp_head(model: &Path, g: &Gguf) -> Option<PathBuf> {
    let arch = g.get("general.architecture").ok()?.as_str()?;
    let key = |h: &Gguf, k: &str| h.get(&format!("{arch}.{k}")).ok().and_then(|v| v.as_u64());
    let fits = |h: &Gguf| h.is_mtp_head() && h.get("general.architecture").ok().and_then(|v| v.as_str()).is_none_or(|a| a == arch)
        && match (key(h, "embedding_length"), key(g, "embedding_length")) { (Some(a), Some(b)) => a == b, _ => true };
    let dir = model.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let mut found: Vec<PathBuf> = std::fs::read_dir(dir).ok()?.flatten().map(|e| e.path())
        .filter(|p| p.file_name() != model.file_name() && p.extension().is_some_and(|x| x.eq_ignore_ascii_case("gguf")))
        .filter(|p| Gguf::head(p).is_ok_and(|h| fits(&h)))
        .collect();
    found.sort();
    pick_mtp_head(model, found)
}

/// The Mistral 5 `.basalt` pack next to `model` whose MTP head fits it, when there is exactly one (or one named
/// `mtp-<model>`). A later part of a split pack does not open on its own.
pub fn find_nemo_mtp(model: &Path, g: &Gguf) -> Option<PathBuf> {
    let dir = model.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let mut found: Vec<PathBuf> = std::fs::read_dir(dir).ok()?.flatten().map(|e| e.path())
        .filter(|p| p.file_name() != model.file_name() && p.extension().is_some_and(|x| x.eq_ignore_ascii_case("basalt")))
        .filter(|p| Gguf::head(p).is_ok_and(|h| g.nemo_mtp_fits(&h).is_ok()))
        .collect();
    found.sort();
    pick_mtp_head(model, found)
}

/// `find_mtp_head`'s choice among the heads `found` next to `model`.
pub fn pick_mtp_head(model: &Path, mut found: Vec<PathBuf>) -> Option<PathBuf> {
    let want = format!("mtp-{}", model.file_name()?.to_str()?).to_lowercase();
    match found.iter().position(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.to_lowercase() == want)) {
        Some(i) => Some(found.swap_remove(i)),
        None if found.len() == 1 => found.pop(),
        None => None,
    }
}

/// The prefill chunk a model of `engine` runs with: the one set (a calibration sets it too), else its default.
/// `Engine::own_reserve` sizes the room that chunk's prompt scratch needs.
pub fn own_chunk(arch: &str) -> usize { with_arch!(arch, A => crate::engine::chunk(<A as crate::engine::Arch>::CHUNK)).unwrap_or(0) }

/// Loads `model`, answers `w` (the /api/load request that asked for it) and serves until another model is asked
/// for or `--auto-unload` ends it. The model and its GPU memory are freed on return.
/// A model file's name without `.gguf`: its name in `/v1/models` and in the replies unless `--alias` gives one.
pub fn stem(p: &Path) -> String { model_name(p.file_name().and_then(|n| n.to_str()).unwrap_or("strata.gguf")) }

/// A model file's name as the server shows it: without `.gguf`/`.basalt`/`.strata` and without the `-00001-of-0000N`
/// or `-01` of a split/multi-part model's first shard (issue #210).
pub fn model_name(file: &str) -> String {
    if let Some((stem, _)) = http::shard(file) {
        return stem.to_string();
    }
    file.strip_suffix(".gguf")
        .or_else(|| file.strip_suffix(".basalt"))
        .or_else(|| file.strip_suffix(".strata"))
        .unwrap_or(file)
        .to_string()
}

/// Distinct `thread_siblings_list` values under `dir` (one per physical core).
#[cfg(target_os = "linux")]
pub fn cpu_topology_groups(dir: &std::path::Path) -> usize {
    let groups: std::collections::BTreeSet<String> = std::fs::read_dir(dir).into_iter().flatten()
        .flatten()
        .filter_map(|e| {
            let name = e.file_name();
            let n = name.to_str()?.strip_prefix("cpu")?;
            if n.is_empty() || !n.bytes().all(|b| b.is_ascii_digit()) { return None; }
            std::fs::read_to_string(e.path().join("topology/thread_siblings_list")).ok().map(|s| s.trim().to_string())
        })
        .collect();
    groups.len()
}

/// `--preset FILE` of any command, and the flags it set that the command line did not (`settings_line`).
pub static PRESET: std::sync::OnceLock<(PathBuf, Vec<String>)> = std::sync::OnceLock::new();

/// Whether `--device` was explicitly set by the command line, `--preset`, or `--router` top-level flags.
pub static DEVICE_GIVEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
