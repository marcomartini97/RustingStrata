//! What the command line decided, for the code below it. `main` fills this once from its options (and again when the
//! server loads another model); nothing in the program reads its configuration from the environment.
use std::path::PathBuf;
use std::sync::{Arc, RwLock};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Settings {
    /// Whether to use a GPU: None until an engine or the user decides.
    pub gpu: Option<bool>,
    pub backend: Option<String>,
    /// `--device`, empty when not given.
    pub devices: Vec<usize>,
    pub split: Option<String>,
    /// Prompt tokens read at once.
    pub chunk: Option<usize>,
    /// Share of the experts missing from VRAM that the CPU computes.
    pub cpu_frac: Option<f64>,
    /// Experts stay where they were first placed.
    pub fixed_experts: bool,
    /// MB of VRAM for the main engine's experts instead of what is free.
    pub expert_mb: Option<usize>,
    /// The GPU reads the experts from the mapped model file.
    pub map_experts: bool,
    /// K and V cache formats, `f16` when not given.
    pub kv: Option<(String, String)>,
    pub kv_host: Option<String>,
    pub llama_numerics: bool,
    /// Keep a snapshot of the recurrent state for drafts that are taken back.
    pub draft_snapshots: bool,
    pub ple: Option<PathBuf>,
    pub mlock: bool,
    pub verbose: bool,
    /// Print where the time goes.
    pub profile: bool,
    /// Time every GPU operation on its own, which slows the rest down.
    pub profile_kernels: bool,
    /// The GPU picks a decoded token's experts (`--gpu-picks`).
    pub gpu_picks: bool,
    /// Write every layer's output here, for comparisons with a reference.
    pub dump: Option<PathBuf>,
    /// Print a digest of every layer's output.
    pub trace: bool,
    pub update_check: Option<bool>,
    pub private_image_urls: bool,
    pub image_min_tokens: Option<usize>,
    pub image_max_tokens: Option<usize>,
    pub sandbox_image: Option<String>,
    pub sandbox_net: bool,
    /// Shared secret of `--rpc` and `rpc-worker`.
    pub rpc_key: String,
    /// `generic`, `ada`, `blackwell` or `rust` instead of what the card is.
    pub cuda_kernels: Option<String>,
    /// How the running architecture places its weights (`engine::place`).
    pub place: crate::engine::Place,
    pub testing: Testing,
}

/// Situations the tests put the engines in, which no option reaches.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Testing {
    /// Bytes of VRAM for weights and experts on each card.
    pub weight_budget: Option<usize>,
    /// Bytes of plain weights a card takes before the next one gets them.
    pub room: Option<usize>,
    /// Dequantize every row instead of taking the integer kernels: the CPU reference.
    pub exact: bool,
    /// Attention stays on the CPU.
    pub cpu_attn: bool,
    /// Directory of expert ids that replace the router's choice.
    pub routes: Option<PathBuf>,
    /// How long an MCP server may take to answer.
    pub mcp_timeout: Option<std::time::Duration>,
}

static NOW: RwLock<Option<Arc<Settings>>> = RwLock::new(None);

pub fn get() -> Arc<Settings> {
    if let Some(s) = &*NOW.read().unwrap_or_else(|e| e.into_inner()) { return s.clone(); }
    Arc::default()
}

pub fn update(f: impl FnOnce(&mut Settings)) {
    let mut now = NOW.write().unwrap_or_else(|e| e.into_inner());
    let mut s = now.as_deref().cloned().unwrap_or_default();
    f(&mut s);
    *now = Some(Arc::new(s));
}

pub fn profile() -> bool { get().profile }

/// The K and V cache formats.
pub fn kv() -> (String, String) { get().kv.clone().unwrap_or_else(|| ("f16".into(), "f16".into())) }

/// `--cpu-frac`: the CPU's share of the experts missing from VRAM. With `--fixed-experts` alone it stays where it starts.
pub fn cpu_share() -> Option<f32> { get().cpu_frac.map(|v| v as f32) }

/// Whether layer outputs are recorded, which needs every token computed on its own.
pub fn recording() -> bool { let s = get(); s.trace || s.dump.is_some() }

/// Record one layer output: appended to a file under `dump`, a digest of it on stderr with `trace`.
pub fn record(name: &str, il: i32, v: &[f32]) {
    let s = get();
    let name = if il < 0 { name.to_string() } else { format!("{name}-{il}") };
    if let Some(dir) = &s.dump {
        use std::io::Write;
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::OpenOptions::new().create(true).append(true).open(dir.join(format!("{name}.f32"))).unwrap().write_all(&bytes).unwrap();
    }
    if s.trace {
        let edge = |r: &[f32]| r.iter().map(|x| format!("{x:12.4}")).collect::<Vec<_>>().join(" ");
        let k = v.len().min(3);
        eprintln!("TRACE {name} [{} ... {}] sum={:.6}", edge(&v[..k]), edge(&v[v.len() - k..]), v.iter().sum::<f32>());
    }
}
