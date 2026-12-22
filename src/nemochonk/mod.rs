//! NemoChonk Nano 95B. Dimensions fixed to the preview checkpoint, validated before inference.
pub mod chat;
mod device;
pub mod forward {
    pub use super::{IMAGE, Model as NemoModel, N_EMBD};
}
mod kv;
mod mtp;
mod mtp_cuda;
mod tune;
mod vram;
use crate::{
    deepseek::forward::HostLookup,
    deepseek::mat::{self, Mat},
    gguf::Gguf,
    host_cache::HostCache,
    ops,
};
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use std::sync::OnceLock;
use std::sync::atomic::Ordering;
pub const CHUNK: usize = 2048;
pub const ARCH: &str = "nemochonk";
/// Sentinel token id for an image embedding row passed through `prefill_images`.
pub const IMAGE: u32 = u32::MAX;
const D: usize = 3072;
pub const N_EMBD: usize = D;
const H: usize = 24;
const K: usize = 128;
const V: usize = 64;
const C: usize = H * (K + 3 * (K + V));
const LAT: usize = 768;
const FF: usize = 4096;
const EPS: f32 = 1e-5;

#[derive(Clone)]
pub struct Config {
    pub n_layer: usize,
    pub n_expert: usize,
    pub n_used: usize,
    pub n_ctx: usize,
    scale: f32,
    logit_bias: bool,
    top: usize,
}
#[derive(Clone)]
struct Read {
    w: Vec<f32>,
    norm: Vec<f32>,
}
#[derive(Clone)]
struct Residual {
    read: Read,
    mix: Vec<f32>,
    write: Vec<f32>,
}
struct Delta<'a> {
    resident: Option<device::Resident>,
    disabled: bool,
    gate: Mat<'a>,
    alpha: Mat<'a>,
    beta: Mat<'a>,
    a: Vec<f32>,
    dt: Vec<f32>,
    norm: Vec<f32>,
    conv: Vec<f32>,
    history: Vec<f32>,
    state: Vec<f32>,
}
struct Attention<'a> {
    prefix: Option<device::Prefix>,
    ik: Mat<'a>,
    iq: Mat<'a>,
    proj: Mat<'a>,
    kn: Vec<f32>,
    kb: Vec<f32>,
    qn: Vec<f32>,
    qb: Vec<f32>,
    index: Vec<f32>,
    keys: kv::Cache,
    values: kv::Cache,
}
enum Mixer<'a> {
    Delta(Delta<'a>),
    Attention(Attention<'a>),
}
struct GpuExpTable {
    exps: Vec<Option<(u32, u32)>>,
    loaded: usize,
}
struct Moe<'a> {
    mapped: bool,
    read: Read,
    router: Mat<'a>,
    bias: Vec<f32>,
    compress: Mat<'a>,
    expand: Mat<'a>,
    norm: Vec<f32>,
    up: Mat<'a>,
    down: Mat<'a>,
    gpu_exps: std::sync::Arc<std::sync::Mutex<GpuExpTable>>,
}
struct Ffn<'a> {
    res: Residual,
    up: Mat<'a>,
    down: Mat<'a>,
    moe: Option<Moe<'a>>,
}
struct Layer<'a> {
    res: Residual,
    qkv: [Mat<'a>; 3],
    output: Mat<'a>,
    mixer: Mixer<'a>,
    ffn: Option<Ffn<'a>>,
}
pub struct Model<'a> {
    mtp: Option<mtp::Drafter<'a>>,
    pub cfg: Config,
    pub toks: Vec<u32>,
    emb: Mat<'a>,
    head: Read,
    output: Mat<'a>,
    layers: Vec<Layer<'a>>,
    layer_card: Vec<usize>,
    host: Option<std::sync::Arc<HostCache>>,
    /// Routing statistics behind both expert tiers, VRAM and the host cache; shared by the slots.
    lookup: Option<std::sync::Arc<std::sync::Mutex<HostLookup>>>,
    vram: Option<std::sync::Arc<std::sync::Mutex<vram::Vram>>>,
    overlap: bool,
    pool: Option<std::sync::Arc<rayon::ThreadPool>>,
    pipe: Option<std::sync::Arc<std::sync::Mutex<device::GpuPipe>>>,
    gpu_guard: std::sync::Arc<std::sync::Mutex<()>>,
    expert_out: Vec<f32>,
    tune: std::sync::Arc<std::sync::Mutex<tune::Tuning>>,
    cpu_frac: Option<f64>,
}

/// Slots of `each` bytes that fit in `free` bytes of VRAM after `first` bytes for everything else.
fn slots_in(free: usize, first: usize, each: usize) -> usize {
    free.saturating_sub(first).checked_div(each).unwrap_or(usize::MAX)
}

/// Assign each of `n_layer` layers to a GPU index in `0..budgets.len()`, honoring an explicit
/// `--split` / `STRATA_SPLIT` spec when given, else splitting proportionally to per-GPU budgets.
pub(crate) fn plan_layer_cards(
    n_layer: usize,
    budgets: &[usize],
    split_spec: Option<&str>,
) -> Result<Vec<usize>> {
    if budgets.len() <= 1 || n_layer == 0 {
        return Ok(vec![0; n_layer]);
    }
    let shares: Vec<f64> = match split_spec.map(str::trim).filter(|s| !s.is_empty()) {
        Some(spec) => crate::gpu_model::split_shares(spec, budgets.len())?,
        None => budgets.iter().map(|&b| b.max(1) as f64).collect(),
    };
    let ends = crate::gpu_model::split_ends(&shares, n_layer);
    let mut cards = Vec::with_capacity(n_layer);
    for card in 0..budgets.len() {
        let start = ends[card].min(n_layer);
        let end = ends[card + 1].min(n_layer);
        for _ in start..end {
            cards.push(card);
        }
    }
    while cards.len() < n_layer {
        cards.push(budgets.len() - 1);
    }
    Ok(cards)
}

impl Drop for Model<'_> {
    fn drop(&mut self) {
        self.save_lookup();
    }
}

fn shape(g: &Gguf, name: &str, dims: &[usize]) -> Result<()> {
    let t = g
        .tensors
        .get(name)
        .with_context(|| format!("missing {name}"))?;
    ensure!(
        t.dims.len() >= dims.len()
            && t.dims
                .iter()
                .enumerate()
                .all(|(i, &n)| n as usize == dims.get(i).copied().unwrap_or(1)),
        "{name}: expected {dims:?}, got {:?}",
        t.dims
    );
    Ok(())
}
impl<'a> Model<'a> {
    pub fn new(g: &'a Gguf) -> Result<Self> {
        ensure!(
            g.get("general.architecture")?.as_str() == Some(ARCH),
            "expected {ARCH}"
        );
        // An earlier model over the same file may have left experts in VRAM only.
        for (start, _) in g.anon_spans() { crate::weights::put_back_all(start)?; }
        let field = |k: &str| g.get(&format!("{ARCH}.{k}"));
        let num = |k: &str| -> Result<usize> {
            Ok(field(k)?.as_u64().with_context(|| k.to_string())? as usize)
        };
        for (k, v) in [
            ("block_count", 40),
            ("embedding_length", D),
            ("hyper_connection.count", 3),
            ("ssm.group_count", H),
            ("ssm.state_size", K),
            ("ssm.inner_size", H * V),
            ("ssm.conv_kernel", 4),
            ("attention.head_count", 16),
            ("attention.key_length", 256),
            ("attention.value_length", 256),
            ("attention.indexer.head_count", 4),
            ("attention.indexer.key_length", 128),
            ("moe_latent_size", LAT),
            ("expert_count", 512),
            ("expert_shared_count", 1),
            ("expert_weights_norm", 1),
            ("expert_gating_func", 2),
        ] {
            ensure!(num(k)? == v, "unsupported NemoChonk {k}, expected {v}");
        }
        for (k, expected) in [
            ("attention.layer_norm_rms_epsilon", EPS),
            ("attention.layer_norm_epsilon", 1e-6),
        ] {
            ensure!(
                field(k)?.as_f32() == Some(expected),
                "unsupported NemoChonk {k}"
            );
        }
        ensure!(
            g.meta
                .get("nemochonk.ssm.decay_min")
                .and_then(|v| v.as_f32())
                .unwrap_or_default()
                == 0.,
            "unsupported NemoChonk decay clamp"
        );
        let n_block = num("block_count")?;
        let n_mtp = g
            .get(&format!("{ARCH}.nextn_predict_layers"))
            .ok()
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        ensure!(n_mtp < n_block, "{n_mtp} MTP blocks of {n_block}");
        let cfg = Config {
            n_layer: n_block - n_mtp,
            n_expert: num("expert_count")?,
            n_used: num("expert_used_count")?,
            n_ctx: crate::ctx_limit(num("context_length")?),
            scale: field("expert_weights_scale")?
                .as_f32()
                .context("expert scale")?,
            logit_bias: match field("router_bias_space")?.as_str() {
                Some("score") => false,
                Some("logit") => true,
                _ => anyhow::bail!("unsupported router bias space"),
            },
            top: num("attention.indexer.top_k")?,
        };
        ensure!(
            (1..=cfg.n_expert).contains(&cfg.n_used)
                && cfg.top > 0
                && cfg.n_ctx > 0
                && cfg.scale.is_finite(),
            "invalid NemoChonk routing parameters"
        );
        let vocab = num("vocab_size")?;
        ensure!(
            vocab > 0
                && g.meta
                    .get("tokenizer.ggml.tokens")
                    .and_then(|v| v.as_arr())
                    .map_or(g.hf_tokenizer_json.is_some(), |t| t.len() == vocab),
            "NemoChonk vocabulary size mismatch"
        );
        for name in ["token_embd.weight", "output.weight"] {
            shape(g, name, &[D, vocab])?;
        }
        // On a small card the sparse indices and attention scratch of a long text need the rest.
        if std::env::var_os("STRATA_DS_GPU_FRACTION").is_none() { unsafe { std::env::set_var("STRATA_DS_GPU_FRACTION", "0.7,0.9") } }
        let budgets: Vec<usize> = crate::deepseek::mat::dev::get()
            .map(|d| d.lock().unwrap().part_budgets())
            .unwrap_or_default();
        let split_env = std::env::var("STRATA_SPLIT").ok();
        let layer_card = plan_layer_cards(cfg.n_layer, &budgets, split_env.as_deref())?;
        if budgets.len() > 1 {
            let mut summary = Vec::new();
            for c in 0..budgets.len() {
                let first = layer_card.iter().position(|&x| x == c);
                let last = layer_card.iter().rposition(|&x| x == c);
                if let (Some(a), Some(b)) = (first, last) {
                    summary.push(format!("GPU {c} [{a}..={b}] ({} layers)", b - a + 1));
                }
            }
            crate::say!(
                "nemochonk: tensor split across {} GPUs: {}",
                budgets.len(),
                summary.join(", ")
            );
        }
        let emb = Mat::load_host(g, "token_embd.weight")?;
        let last_card = layer_card.last().copied().unwrap_or(0);
        let mut output = Mat::load_dense_budgeted_on(g, "output.weight", last_card)?;
        if output.gpu.is_none() && budgets.len() > 1 {
            output = Mat::load_dense_budgeted(g, "output.weight")?;
        }
        let vector = |name: &str, n: usize| -> Result<Vec<f32>> {
            shape(g, name, &[n])?;
            mat::vec_f32(g, name)
        };
        let head = Read {
            w: vector("hc_head_read.weight", 3)?,
            norm: vector("output_norm.weight", D)?,
        };
        let mapped = g.anon_spans().is_empty();
        let mut layers = Vec::new();
        for i in 0..cfg.n_layer {
            let card = layer_card[i];
            let at = |k: &str| -> Result<usize> {
                Ok(field(k)?
                    .as_arr()
                    .and_then(|a| a.get(i))
                    .and_then(|v| v.as_u64())
                    .with_context(|| format!("{k}[{i}]"))? as usize)
            };
            let name = |s: &str| format!("blk.{i}.{s}");
            let weight = |s: &str| name(&format!("{s}.weight"));
            let m = |s: &str, x, y| -> Result<Mat<'a>> {
                let n = weight(s);
                shape(g, &n, &[x, y])?;
                Mat::load_dense_budgeted_on(g, &n, card)
            };
            let v = |s: &str, n| vector(&weight(s), n);
            let res = |s: &str| -> Result<Residual> {
                let mix = weight(&format!("hc_{s}_mix"));
                shape(g, &mix, &[3, 3])?;
                Ok(Residual {
                    read: Read {
                        w: v(&format!("hc_{s}_read"), 3)?,
                        norm: v(&format!("{s}_norm"), D)?,
                    },
                    mix: mat::vec_f32(g, &mix)?,
                    write: v(&format!("hc_{s}_write"), 3)?,
                })
            };
            let (mixer, q, k, val, out) = match at("attention.head_count_kv")? {
                0 => (
                    Mixer::Delta(Delta {
                        resident: None,
                        disabled: std::env::var("STRATA_NEMO_GPU_DELTA").as_deref() == Ok("0"),
                        gate: m("attn_gate", D, H * V)?,
                        alpha: m("ssm_alpha", D, H)?,
                        beta: m("ssm_beta", D, 3 * H)?,
                        a: v("ssm_a", H)?,
                        dt: vector(&name("ssm_dt.bias"), H)?,
                        norm: v("ssm_norm", H * V)?,
                        conv: {
                            let n = weight("ssm_conv1d");
                            shape(g, &n, &[4, C])?;
                            mat::vec_f32(g, &n)?
                        },
                        history: vec![0.; 3 * C],
                        state: vec![0.; H * K * V],
                    }),
                    H * K,
                    3 * H * K,
                    3 * H * V,
                    H * V,
                ),
                1 => (
                    Mixer::Attention(Attention {
                        prefix: None,
                        ik: m("indexer.attn_k", D, K)?,
                        iq: m("indexer.attn_q_b", D, 4 * K)?,
                        proj: m("indexer.proj", D, 4)?,
                        kn: v("indexer.k_norm", K)?,
                        kb: vector(&name("indexer.k_norm.bias"), K)?,
                        qn: v("indexer.q_norm", D)?,
                        qb: vector(&name("indexer.q_norm.bias"), D)?,
                        index: vec![],
                        keys: kv::Cache::new("STRATA_KV_K")?,
                        values: kv::Cache::new("STRATA_KV_V")?,
                    }),
                    4096,
                    256,
                    256,
                    4096,
                ),
                _ => anyhow::bail!("unsupported KV count at layer {i}"),
            };
            let ffn = match (
                at("feed_forward_length")?,
                at("expert_feed_forward_length")?,
            ) {
                (0, 0) => None,
                (12288, 0) => Some(Ffn {
                    res: res("ffn")?,
                    up: m("ffn_up", D, 12288)?,
                    down: m("ffn_down", 12288, D)?,
                    moe: None,
                }),
                (0, FF) => {
                    let expert = |s: &str, x, y| -> Result<Mat<'a>> {
                        let n = weight(s);
                        shape(g, &n, &[x, y, cfg.n_expert])?;
                        Mat::load_host(g, &n)
                    };
                    let moe = Moe {
                        mapped,
                        read: Read {
                            w: v("hc_moe_read", 3)?,
                            norm: v("ffn_pre_exp_norm", D)?,
                        },
                        router: m("ffn_gate_inp", D, cfg.n_expert)?,
                        bias: vector(&name("exp_probs_b.bias"), cfg.n_expert)?,
                        compress: m("ffn_latent_down", D, LAT)?,
                        expand: m("ffn_latent_up", LAT, D)?,
                        norm: v("ffn_routed_norm", LAT)?,
                        up: expert("ffn_up_exps", LAT, FF)?,
                        down: expert("ffn_down_exps", FF, LAT)?,
                        gpu_exps: std::sync::Arc::new(std::sync::Mutex::new(GpuExpTable {
                            exps: vec![None; cfg.n_expert],
                            loaded: 0,
                        })),
                    };
                    Some(Ffn {
                        res: res("ffn")?,
                        up: m("ffn_up_shexp", D, FF)?,
                        down: m("ffn_down_shexp", FF, D)?,
                        moe: Some(moe),
                    })
                }
                _ => anyhow::bail!("unsupported FFN at layer {i}"),
            };
            layers.push(Layer {
                res: res("attn")?,
                qkv: [m("attn_q", D, q)?, m("attn_k", D, k)?, m("attn_v", D, val)?],
                output: m("attn_output", out, D)?,
                mixer,
                ffn,
            });
        }
        let lens = layers
            .iter()
            .filter_map(|l| l.ffn.as_ref()?.moe.as_ref())
            .flat_map(|m| [
                m.up.expert_host(0, cfg.n_expert).data.len(),
                m.down.expert_host(0, cfg.n_expert).data.len(),
            ])
            .flat_map(|bytes| std::iter::repeat_n(bytes, cfg.n_expert))
            .collect::<Vec<_>>();
        // An anonymous arena already owns the weights, even with page-cache preload off.
        let host = if mapped {
            HostCache::for_model(g, &lens, "NemoChonk").map(std::sync::Arc::new)
        } else {
            None
        };
        #[cfg(target_os = "linux")]
        let pool = if g.moe.pin {
            crate::cpu_worker::physical_pool()?.map(std::sync::Arc::new)
        } else {
            None
        };
        #[cfg(not(target_os = "linux"))]
        let pool = None;
        let pipe = device::GpuPipe::try_new(&layers, &head, &layer_card)
            .map(|p| std::sync::Arc::new(std::sync::Mutex::new(p)));
        // Before the hot experts, which take all of the weight budget that is left.
        let mtp = match g.nemo_mtp().filter(|_| g.moe.nemo_drafts > 0) {
            Some(_) if pipe.is_none() => {
                crate::say!("warning: NemoChonk decodes without drafts: MTP needs every target layer on a CUDA GPU");
                None
            }
            Some(head) => {
                let d = mtp::Drafter::load(head, g.moe.nemo_drafts, &cfg, last_card, &output, &layers)?;
                crate::say!("NemoChonk: MTP enabled (up to {} drafts)", g.moe.nemo_drafts);
                Some(d)
            }
            None => None,
        };
        // Routed experts take the VRAM that is left (CUDA only), see `vram`.
        let per_layer = std::env::var("STRATA_NEMO_GPU_EXPS").ok().and_then(|s| s.parse::<usize>().ok());
        let vram = (pipe.is_some() && per_layer != Some(0))
            .then(|| vram::Vram::new(&layers, &layer_card, cfg.n_expert, per_layer, pipe.as_ref().is_some_and(|p| p.lock().unwrap().runs_exl3()), mtp.is_none()))
            .flatten()
            .map(|v| std::sync::Arc::new(std::sync::Mutex::new(v)));
        let env_cpu_frac = |k: &str| {
            std::env::var(k)
                .ok()
                .and_then(|v| v.trim().parse::<f64>().ok())
                .filter(|v| v.is_finite() && (0.0..=1.0).contains(v))
        };
        let cpu_frac = g
            .moe
            .cpu_frac
            .filter(|v| v.is_finite() && (0.0..=1.0).contains(v))
            .or_else(|| env_cpu_frac("STRATA_CPU_FRAC"))
            .or_else(|| env_cpu_frac("STRATA_DS_CPU_SHARE"));
        Ok(Self {
            mtp,
            pool,
            pipe,
            gpu_guard: std::sync::Arc::new(std::sync::Mutex::new(())),
            expert_out: Vec::new(),
            cpu_frac,
            tune: Default::default(),
            host,
            lookup: None,
            vram,
            overlap: crate::overlap::nemo_enabled(),
            cfg,
            toks: Vec::new(),
            emb,
            output,
            head,
            layers,
            layer_card,
        })
    }
}

fn gpu_expert_ty(ty: crate::quant::GgmlType) -> bool {
    use crate::quant::GgmlType;
    matches!(
        ty,
        GgmlType::MXFP4
            | GgmlType::IQ3XXS
            | GgmlType::IQ2XS
            | GgmlType::IQ2XXS
            | GgmlType::IQ3S
            | GgmlType::IQ2S
            | GgmlType::IQ4XS
            | GgmlType::IQ4NL
            | GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K
            | GgmlType::Q8_0
            | GgmlType::EXL3
    )
}

fn nemo_prof_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("STRATA_NEMO_PROF").as_deref() == Ok("1"))
}

/// The product with the weights as stored, in f32: the reference for the quantized kernels.
#[cfg(test)]
fn exact(w: &Mat, x: &[f32]) -> Vec<f32> {
    if let Some(s) = crate::gguf::exl3_slice(w.data) {
        let mut y = vec![0.; w.rows];
        crate::exl3::matmul_scalar(s, w.data, w.cols, w.rows, x, 1, &mut y, w.scale, |_| {});
        return y;
    }
    let mut row = vec![0.; w.cols];
    (0..w.rows).map(|i| { w.row_into(i, &mut row); dot(&row, x) }).collect()
}

fn rows(m: &Mat, x: &[f32]) -> Vec<f32> {
    if x.len() == m.cols {
        let mut y = vec![0.; m.rows];
        m.matvec(x, &mut y);
        y
    } else {
        mat::matvec_rows(m, &x.chunks_exact(m.cols).collect::<Vec<_>>())
    }
}

#[inline]
fn dot(x: &[f32], y: &[f32]) -> f32 {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    if x.len() >= 64 && x.len() % 64 == 0 && y.len() >= x.len() {
        unsafe {
            use std::arch::x86_64::*;
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut a2 = _mm512_setzero_ps();
            let mut a3 = _mm512_setzero_ps();
            let xp = x.as_ptr();
            let yp = y.as_ptr();
            let mut i = 0;
            while i < x.len() {
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(xp.add(i)), _mm512_loadu_ps(yp.add(i)), a0);
                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(xp.add(i + 16)), _mm512_loadu_ps(yp.add(i + 16)), a1);
                a2 = _mm512_fmadd_ps(_mm512_loadu_ps(xp.add(i + 32)), _mm512_loadu_ps(yp.add(i + 32)), a2);
                a3 = _mm512_fmadd_ps(_mm512_loadu_ps(xp.add(i + 48)), _mm512_loadu_ps(yp.add(i + 48)), a3);
                i += 64;
            }
            return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)));
        }
    }
    let mut lanes = [0.; 8];
    for (a, b) in x.chunks_exact(8).zip(y.chunks_exact(8)) {
        for i in 0..8 {
            lanes[i] += a[i] * b[i];
        }
    }
    lanes.iter().sum()
}
fn rms(x: &mut [f32], w: &[f32]) {
    let scale = (dot(x, x) / x.len() as f32 + EPS).sqrt().recip();
    for (a, b) in x.iter_mut().zip(w) {
        *a *= scale * b;
    }
}
fn layer_norm(x: &mut [f32], w: &[f32], b: &[f32]) {
    let mean = x.iter().sum::<f32>() / x.len() as f32;
    for a in &mut *x {
        *a -= mean;
    }
    let scale = (dot(x, x) / x.len() as f32 + 1e-6).sqrt().recip();
    for ((a, w), b) in x.iter_mut().zip(w).zip(b) {
        *a = *a * scale * w + b;
    }
}
fn mix(s: &[f32; 3], w: &[f32]) -> f32 {
    s[0] * w[0] + s[1] * w[1] + s[2] * w[2]
}
impl Read {
    fn apply(&self, s: &[[f32; 3]]) -> Vec<f32> {
        let width = self.norm.len();
        if s.len() == width {
            let mut y: Vec<_> = s.iter().map(|x| mix(x, &self.w)).collect();
            rms(&mut y, &self.norm);
            return y;
        }
        let mut y = vec![0.; s.len()];
        y.par_chunks_mut(width)
            .zip(s.par_chunks(width))
            .with_min_len(4)
            .for_each(|(dst, src)| {
                for (v, x) in dst.iter_mut().zip(src) {
                    *v = mix(x, &self.w);
                }
                rms(dst, &self.norm);
            });
        y
    }
    /// Read two projections from the same 3-stream tensor `s` in a single memory pass.
    fn apply_pair(&self, other: &Read, s: &[[f32; 3]]) -> (Vec<f32>, Vec<f32>) {
        let width = self.norm.len();
        debug_assert_eq!(width, other.norm.len());
        if s.len() == width {
            let mut a = vec![0.; width];
            let mut b = vec![0.; width];
            for ((va, vb), x) in a.iter_mut().zip(&mut b).zip(s) {
                *va = mix(x, &self.w);
                *vb = mix(x, &other.w);
            }
            rms(&mut a, &self.norm);
            rms(&mut b, &other.norm);
            return (a, b);
        }
        let mut a = vec![0.; s.len()];
        let mut b = vec![0.; s.len()];
        a.par_chunks_mut(width)
            .zip(b.par_chunks_mut(width))
            .zip(s.par_chunks(width))
            .with_min_len(4)
            .for_each(|((da, db), src)| {
                for ((va, vb), x) in da.iter_mut().zip(db.iter_mut()).zip(src) {
                    *va = mix(x, &self.w);
                    *vb = mix(x, &other.w);
                }
                rms(da, &self.norm);
                rms(db, &other.norm);
            });
        (a, b)
    }
}
impl Residual {
    fn add(&self, s: &mut [[f32; 3]], y: &[f32]) {
        if y.len() >= 8 * D {
            s.par_chunks_mut(4 * D)
                .zip(y.par_chunks(4 * D))
                .for_each(|(dst, src)| self.add_rows(dst, src));
        } else {
            self.add_rows(s, y);
        }
    }
    fn add_sum(&self, s: &mut [[f32; 3]], y: &[f32], z: &[f32]) {
        if y.len() >= 8 * D {
            s.par_chunks_mut(4 * D)
                .zip(y.par_chunks(4 * D))
                .zip(z.par_chunks(4 * D))
                .for_each(|((dst, a), b)| self.add_sum_rows(dst, a, b));
        } else {
            self.add_sum_rows(s, y, z);
        }
    }
    fn add_rows(&self, s: &mut [[f32; 3]], y: &[f32]) {
        let w: &[f32; 9] = self.mix.as_slice().try_into().unwrap();
        let write: &[f32; 3] = self.write.as_slice().try_into().unwrap();
        for (x, &u) in s.iter_mut().zip(y) {
            let old = *x;
            for j in 0..3 {
                x[j] = mix(&old, &w[3 * j..]) + write[j] * u;
            }
        }
    }
    fn add_sum_rows(&self, s: &mut [[f32; 3]], y: &[f32], z: &[f32]) {
        let w: &[f32; 9] = self.mix.as_slice().try_into().unwrap();
        let write: &[f32; 3] = self.write.as_slice().try_into().unwrap();
        for ((x, &a), &b) in s.iter_mut().zip(y).zip(z) {
            let old = *x;
            let u = a + b;
            for j in 0..3 {
                x[j] = mix(&old, &w[3 * j..]) + write[j] * u;
            }
        }
    }
}

fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}
// Store the rectangular K x V state, with adjacent values updated together.
fn delta(state: &mut [f32], decay: f32, beta: f32, key: &[f32], value: &[f32]) {
    let mut err = [0.; V];
    for (row, &k) in state.chunks_exact_mut(V).zip(key) {
        for j in 0..V {
            row[j] *= decay;
            err[j] += row[j] * k;
        }
    }
    for j in 0..V {
        err[j] = beta * (value[j] - err[j]);
    }
    for (row, &k) in state.chunks_exact_mut(V).zip(key) {
        for j in 0..V {
            row[j] += k * err[j];
        }
    }
}
impl Delta<'_> {
    fn run(&mut self, mut qkv: Vec<f32>, x: &[f32]) -> Vec<f32> {
        let aux = if x.len() == D {
            mat::matvec_many(&[self.gate, self.alpha, self.beta], x, 0)
        } else {
            mat::matvec_rows_sets(
                &[(self.gate, 0), (self.alpha, 0), (self.beta, 0)],
                x,
                x.len() / D,
            )
        };
        let (gate, rest) = aux.split_at(x.len() / D * H * V);
        let (alpha, beta) = rest.split_at(x.len() / D * H);
        for z in qkv.chunks_exact_mut(C) {
            for (i, u) in z.iter_mut().enumerate() {
                let w = &self.conv[4 * i..];
                let a = w[0] * self.history[i]
                    + w[1] * self.history[C + i]
                    + w[2] * self.history[2 * C + i]
                    + w[3] * *u;
                self.history[i] = self.history[C + i];
                self.history[C + i] = self.history[2 * C + i];
                self.history[2 * C + i] = *u;
                *u = a * sigmoid(a);
            }
            for vec in z[..4 * H * K].chunks_exact_mut(K) {
                let inv = dot(vec, vec).sqrt().max(1e-6).recip();
                for a in vec {
                    *a *= inv;
                }
            }
        }
        let n = x.len() / D;
        // Advance all tokens for a head while its state is hot.
        let mut by_head = vec![0.; n * H * V];
        self.state
            .par_chunks_mut(K * V)
            .zip(by_head.par_chunks_mut(n * V))
            .enumerate()
            .for_each(|(h, (state, ys))| {
                for (t, y) in ys.chunks_exact_mut(V).enumerate() {
                    let z = &qkv[t * C..];
                    let a = alpha[t * H + h] + self.dt[h];
                    let decay = (self.a[h] * (a.max(0.) + (-a.abs()).exp().ln_1p())).exp();
                    for r in 0..3 {
                        let p = r * H + h;
                        delta(
                            state,
                            if r == 0 { decay } else { 1. },
                            sigmoid(beta[t * 3 * H + p]),
                            &z[(H + p) * K..][..K],
                            &z[4 * H * K + p * V..][..V],
                        );
                    }
                    for (row, &q) in state.chunks_exact(V).zip(&z[h * K..]) {
                        for j in 0..V {
                            y[j] += q * row[j];
                        }
                    }
                    for (a, &g) in y.iter_mut().zip(&gate[(t * H + h) * V..]) {
                        *a *= g * sigmoid(g) / (K as f32).sqrt();
                    }
                    rms(y, &self.norm[h * V..]);
                }
            });
        let mut out = vec![0.; n * H * V];
        for (i, y) in out.chunks_exact_mut(V).enumerate() {
            let p = (i % H * n + i / H) * V;
            y.copy_from_slice(&by_head[p..p + V]);
        }
        out
    }
}

impl Attention<'_> {
    fn select_sparse(
        &self,
        x: &[f32],
        base: usize,
        nt: usize,
        dense: usize,
        top: usize,
        proj_w: Option<Vec<f32>>,
    ) -> Vec<Vec<usize>> {
        let mut selections = Vec::new();
        if dense >= nt {
            return selections;
        }
        let long = &x[dense * D..];
        let mut norm = long.to_vec();
        if nt - dense >= 16 {
            norm.par_chunks_exact_mut(D)
                .with_min_len(8)
                .for_each(|u| layer_norm(u, &self.qn, &self.qb));
        } else {
            for u in norm.chunks_exact_mut(D) {
                layer_norm(u, &self.qn, &self.qb);
            }
        }
        let q = rows(&self.iq, &norm);
        let w = match proj_w {
            Some(pw) => pw[dense * 4..].to_vec(),
            None => rows(&self.proj, long),
        };
        let key = self as *const _ as usize;
        let start = if base <= top { 0 } else { base };
        let nk = base + nt;
        let tile = (mat::dev::SCRATCH / nk).max(1);
        for lo in (0..nt - dense).step_by(tile) {
            let hi = (lo + tile).min(nt - dense);
            let first = base + dense + lo;
            let new = if lo == 0 { start } else { nk };
            let qt = &q[lo * 4 * K..hi * 4 * K];
            let wt = &w[lo * 4..hi * 4];
            if let Some(ids) = mat::dev::get().and_then(|d| {
                d.lock().unwrap().idx_topk_on(
                    0,
                    key,
                    new,
                    &self.index,
                    qt,
                    wt,
                    4,
                    K,
                    first,
                    1,
                    top,
                    1,
                    0,
                    &[],
                )
            }) {
                if hi - lo >= 16 {
                    selections.par_extend(ids.par_chunks_exact(top).with_min_len(8).map(|row| {
                        let mut ids: Vec<_> = row.iter().map(|&i| i as usize).collect();
                        ids.sort_unstable();
                        ids
                    }));
                } else {
                    selections.extend(ids.chunks_exact(top).map(|row| {
                        let mut ids: Vec<_> = row.iter().map(|&i| i as usize).collect();
                        ids.sort_unstable();
                        ids
                    }));
                }
                continue;
            }
            let scores = mat::dev::get().and_then(|d| {
                d.lock()
                    .unwrap()
                    .idx_score_on(0, key, new, &self.index, qt, wt, 4, K, first, 1)
            });
            let batch: Vec<_> = (lo..hi)
                .into_par_iter()
                .map(|t| {
                    let n = base + dense + t + 1;
                    let mut ids = if let Some(scores) = &scores {
                        ops::top_indices(&scores[(t - lo) * nk..][..n], top)
                    } else {
                        let q = &q[t * 4 * K..][..4 * K];
                        let w = &w[t * 4..][..4];
                        let scores: Vec<f32> = self.index[..n * K]
                            .par_chunks_exact(K)
                            .map(|k| {
                                q.chunks_exact(K)
                                    .zip(w)
                                    .map(|(h, a)| dot(h, k).max(0.) * a)
                                    .sum()
                            })
                            .collect();
                        ops::top_indices(&scores, top)
                    };
                    ids.sort_unstable();
                    ids
                })
                .collect();
            selections.extend(batch);
        }
        selections
    }

    /// Update Turbo4 KV + indexer caches from split K/V slices (leaving Q and attention output on
    /// GPU) and return `(ids, counts, ns)` for `nemo_attn_turbo4`.
    pub(super) fn prepare_turbo_ids(
        &mut self,
        k_raw: &[f32],
        v_raw: &[f32],
        x: &[f32],
        top: usize,
        mut idx: Vec<f32>,
        proj_w: Option<Vec<f32>>,
    ) -> (Vec<u32>, Vec<i32>, usize) {
        for k in idx.chunks_exact_mut(K) {
            layer_norm(k, &self.kn, &self.kb);
        }
        let base = self.index.len() / K;
        let nt = k_raw.len() / 256;
        debug_assert_eq!(idx.len(), nt * K);
        self.index.extend(idx);
        kv::Cache::append_kv_split(&mut self.keys, &mut self.values, k_raw, v_raw);
        let dense = top.saturating_sub(base).min(nt);
        let selections = self.select_sparse(x, base, nt, dense, top, proj_w);
        let ns = top.min(base + nt);
        let mut ids = vec![0u32; nt * ns];
        let counts: Vec<i32> = (0..nt).map(|t| (base + t + 1).min(ns) as i32).collect();
        for (t, row) in ids.chunks_exact_mut(ns).enumerate() {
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
        }
        (ids, counts, ns)
    }

    fn run(&mut self, qkv: Vec<f32>, x: &[f32], top: usize) -> Vec<f32> {
        self.run_projected(qkv, x, top, rows(&self.ik, x), None)
    }

    fn run_projected(
        &mut self,
        qkv: Vec<f32>,
        x: &[f32],
        top: usize,
        mut idx: Vec<f32>,
        proj_w: Option<Vec<f32>>,
    ) -> Vec<f32> {
        for k in idx.chunks_exact_mut(K) {
            layer_norm(k, &self.kn, &self.kb);
        }
        let base = self.index.len() / K;
        let nt = qkv.len() / 4608;
        debug_assert_eq!(idx.len(), nt * K);
        self.index.extend(idx);
        kv::Cache::append_kv(&mut self.keys, &mut self.values, &qkv);
        // Before the indexer can exclude a position the whole chunk is ordinary causal MQA.
        if nt > 1
            && base + nt <= top
            && let (kv::Cache::Half(k), kv::Cache::Half(v)) = (&self.keys, &self.values)
            && mat::dev_info().is_some()
        {
            use half::slice::HalfFloatSliceExt;
            let q: Vec<_> = qkv
                .chunks_exact(4608)
                .flat_map(|z| z[..4096].iter().copied())
                .collect();
            if let Some(y) = mat::attn_rows(
                &q,
                k.reinterpret_cast(),
                v.reinterpret_cast(),
                base,
                nt,
                16,
                1,
                256,
                0,
            ) {
                return y;
            }
        }
        let dense = top.saturating_sub(base).min(nt);
        let mut selections = Vec::new();
        if dense < nt {
            let long = &x[dense * D..];
            let mut norm = long.to_vec();
            if nt - dense >= 16 {
                norm.par_chunks_exact_mut(D)
                    .with_min_len(8)
                    .for_each(|u| layer_norm(u, &self.qn, &self.qb));
            } else {
                for u in norm.chunks_exact_mut(D) {
                    layer_norm(u, &self.qn, &self.qb);
                }
            }
            let q = rows(&self.iq, &norm);
            let w = match proj_w {
                Some(pw) => pw[dense * 4..].to_vec(),
                None => rows(&self.proj, long),
            };
            // The layer address is stable across appends. A reset must invalidate the device
            // prefix even when the first 2048 tokens never called the indexer.
            let key = self as *const _ as usize;
            let start = if base <= top { 0 } else { base };
            // Bound score scratch at long contexts and return only selected positions.
            let nk = base + nt;
            let tile = (mat::dev::SCRATCH / nk).max(1);
            for lo in (0..nt - dense).step_by(tile) {
                let hi = (lo + tile).min(nt - dense);
                let first = base + dense + lo;
                let new = if lo == 0 { start } else { nk };
                let qt = &q[lo * 4 * K..hi * 4 * K];
                let wt = &w[lo * 4..hi * 4];
                if let Some(ids) = mat::dev::get().and_then(|d| {
                    d.lock().unwrap().idx_topk_on(
                        0,
                        key,
                        new,
                        &self.index,
                        qt,
                        wt,
                        4,
                        K,
                        first,
                        1,
                        top,
                        1,
                        0,
                        &[],
                    )
                }) {
                    if hi - lo >= 16 {
                        selections.par_extend(ids.par_chunks_exact(top).with_min_len(8).map(|row| {
                            let mut ids: Vec<_> = row.iter().map(|&i| i as usize).collect();
                            ids.sort_unstable();
                            ids
                        }));
                    } else {
                        selections.extend(ids.chunks_exact(top).map(|row| {
                            let mut ids: Vec<_> = row.iter().map(|&i| i as usize).collect();
                            ids.sort_unstable();
                            ids
                        }));
                    }
                    continue;
                }
                let scores = mat::dev::get().and_then(|d| {
                    d.lock()
                        .unwrap()
                        .idx_score_on(0, key, new, &self.index, qt, wt, 4, K, first, 1)
                });
                let batch: Vec<_> = (lo..hi)
                    .into_par_iter()
                    .map(|t| {
                        let n = base + dense + t + 1;
                        let mut ids = if let Some(scores) = &scores {
                            ops::top_indices(&scores[(t - lo) * nk..][..n], top)
                        } else {
                            let q = &q[t * 4 * K..][..4 * K];
                            let w = &w[t * 4..][..4];
                            let scores: Vec<f32> = self.index[..n * K]
                                .par_chunks_exact(K)
                                .map(|k| {
                                    q.chunks_exact(K)
                                        .zip(w)
                                        .map(|(h, a)| dot(h, k).max(0.) * a)
                                        .sum()
                                })
                                .collect();
                            ops::top_indices(&scores, top)
                        };
                        ids.sort_unstable();
                        ids
                    })
                    .collect();
                selections.extend(batch);
            }
            if dense == 0
                && nt >= 32
                && let (kv::Cache::Half(k), kv::Cache::Half(v)) = (&self.keys, &self.values)
                && matches!(mat::dev_info(), Some(("cuda" | "hip", ..)))
            {
                use half::slice::HalfFloatSliceExt;
                let queries: Vec<_> = qkv
                    .chunks_exact(4608)
                    .flat_map(|z| z[..4096].iter().copied())
                    .collect();
                let ids: Vec<_> = selections.iter().flatten().map(|&i| i as u32).collect();
                if let Some(y) = mat::attn_sel(
                    &queries,
                    k.reinterpret_cast(),
                    v.reinterpret_cast(),
                    &ids,
                    &vec![top as i32; nt],
                    nt,
                    16,
                    1,
                    256,
                ) {
                    return y;
                }
            }
        }
        if let Some(y) = self.turbo_attention(&qkv, base, top, &selections) {
            return y;
        }
        let mut out = vec![0.; nt * 4096];
        let mut qkv = qkv;
        let prefix: Vec<_> = (0..base + dense)
            .take(if dense > 0 { top } else { 0 })
            .collect();
        for (t, (z, y)) in qkv
            .chunks_exact_mut(4608)
            .zip(out.chunks_exact_mut(4096))
            .enumerate()
        {
            let ids = if t < dense {
                &prefix[..base + t + 1]
            } else {
                &selections[t - dense][..]
            };
            self.keys.rotate(&mut z[..4096], false);
            kv::Cache::flash_decode(&self.keys, &self.values, ids, &z[..4096], y);
            self.values.rotate(y, true);
        }
        out
    }
}

fn activate(x: &mut [f32]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        crate::cpu_moe::mxfp4::activate_slice(x);
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    for v in x {
        *v = if *v > 0. {
            (16. * (*v / 16.).tanh()).powi(2)
        } else {
            0.
        };
    }
}
fn explicit_gpu_stream_cfg() -> Option<(usize, usize)> {
    static CFG: OnceLock<Option<(usize, usize)>> = OnceLock::new();
    *CFG.get_or_init(|| {
        let v = std::env::var("STRATA_NEMO_GPU_STREAM").ok()?;
        let parts: Vec<usize> = v.split(',').filter_map(|s| s.trim().parse().ok()).collect();
        Some(match parts[..] {
            [0] => (0, usize::MAX),
            [cap] => (cap, 36),
            [cap, min] => (cap, min),
            _ => (16, 36),
        })
    })
}

/// Choose which non-resident active experts stream to GPU 0 during a prompt chunk.
///
/// Priority:
/// 1. Explicit `STRATA_NEMO_GPU_STREAM` override `(cap, min_tokens)`.
/// 2. Fixed `cpu_frac` in `0.0..=1.0` (`--cpu-frac`, calibration, `STRATA_CPU_FRAC` / `STRATA_DS_CPU_SHARE`):
///    selects the heaviest non-resident experts until cumulative routed pairs best match
///    `(1.0 - cpu_frac) * total_non_resident_pairs`.
/// 3. Default (`None` / `auto`): up to 16 heaviest non-resident experts with at least 36 tokens.
fn select_gpu_stream_experts(
    count: &[usize],
    resident: &[bool],
    cpu_frac: Option<f64>,
    explicit: Option<(usize, usize)>,
) -> Vec<usize> {
    if let Some((cap, min_tok)) = explicit {
        if cap == 0 {
            return Vec::new();
        }
        let mut cands: Vec<(usize, usize)> = count
            .iter()
            .enumerate()
            .filter(|&(e, &c)| c >= min_tok && !resident[e])
            .map(|(e, &c)| (e, c))
            .collect();
        if cands.len() > cap {
            cands.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            cands.truncate(cap);
        }
        return cands.into_iter().map(|(e, _)| e).collect();
    }
    let Some(frac) = cpu_frac.filter(|v| v.is_finite()) else {
        return select_gpu_stream_experts(count, resident, None, Some((16, 36)));
    };
    let gpu_frac = (1.0 - frac.clamp(0.0, 1.0)).clamp(0.0, 1.0);
    if gpu_frac <= 0.0 {
        return Vec::new();
    }
    let mut cands: Vec<(usize, usize)> = count
        .iter()
        .enumerate()
        .filter(|&(e, &c)| c > 0 && !resident[e])
        .map(|(e, &c)| (e, c))
        .collect();
    let total_pairs: usize = cands.iter().map(|&(_, c)| c).sum();
    if total_pairs == 0 {
        return Vec::new();
    }
    if gpu_frac >= 1.0 {
        return cands.into_iter().map(|(e, _)| e).collect();
    }
    cands.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let target = (total_pairs as f64 * gpu_frac).round() as usize;
    let mut picked = Vec::new();
    let mut acc = 0usize;
    for (e, c) in cands {
        if acc >= target {
            break;
        }
        if acc > 0 && (acc + c).saturating_sub(target) > target.saturating_sub(acc) {
            break;
        }
        picked.push(e);
        acc += c;
    }
    picked
}

/// Choose a small set of non-resident routed experts to stream to GPU during batched decode
/// (`B >= 2`) so the remaining CPU experts fit into fewer full `n_threads`-wide waves and the
/// heaviest shared experts (`count >= 2`) run on GPU in parallel with CPU `Moe::grouped`.
fn select_batch_gpu_stream_experts(
    count: &[usize],
    resident: &[bool],
    n_threads: usize,
    cpu_frac: Option<f64>,
    explicit: Option<(usize, usize)>,
) -> Vec<usize> {
    if n_threads == 0 {
        return Vec::new();
    }
    if let Some((cap, min_tok)) = explicit {
        if cap == 0 {
            return Vec::new();
        }
        let mut cands: Vec<(usize, usize)> = count
            .iter()
            .enumerate()
            .filter(|&(e, &c)| c >= min_tok && !resident[e])
            .map(|(e, &c)| (e, c))
            .collect();
        cands.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        cands.truncate(cap);
        return cands.into_iter().map(|(e, _)| e).collect();
    }
    if cpu_frac.is_some_and(|f| f >= 1.0) {
        return Vec::new();
    }
    let mut cands: Vec<(usize, usize)> = count
        .iter()
        .enumerate()
        .filter(|&(e, &c)| c > 0 && !resident[e])
        .map(|(e, &c)| (e, c))
        .collect();
    let cpu_u = cands.len();
    if cpu_u <= n_threads {
        return Vec::new();
    }
    let waves = cpu_u / n_threads;
    let rem = cpu_u % n_threads;
    if rem == 0 {
        return Vec::new();
    }
    // Only trim a small straggler tail so PCIe H2D stays hidden behind `waves` full CPU waves.
    let max_trim = if let Some(frac) = cpu_frac.filter(|v| v.is_finite()) {
        let gpu_frac = (1.0 - frac.clamp(0.0, 1.0)).clamp(0.0, 1.0);
        ((cpu_u as f64 * gpu_frac).round() as usize).min(cpu_u)
    } else {
        (waves * 3).min(6)
    };
    if rem > max_trim {
        return Vec::new();
    }
    // Offload highest-count shared experts first to save multiple dot products per weight copy
    // and remove the heaviest multi-token stragglers from CPU waves.
    cands.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    cands.truncate(rem);
    cands.into_iter().map(|(e, _)| e).collect()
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

fn route_into(logits: &[f32], bias: &[f32], cfg: &Config, dst: &mut [(usize, f32)]) {
    let k = cfg.n_used;
    debug_assert_eq!(dst.len(), k);
    // Rank invalid scores last, including negative NaNs (which total_cmp
    // places below -infinity). Only compare against populated slots.
    let rank = |l: f32, b: f32| {
        let v = (if cfg.logit_bias { l } else { sigmoid(l) }) + b;
        if v.is_nan() { f32::NEG_INFINITY } else { v }
    };
    if k <= 16 {
        let mut top = [(0f32, 0usize); 16];
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
        {
            let n = logits.len().min(bias.len());
            let mut i = 0usize;
            if n >= 16 && k <= 16 {
                use std::arch::x86_64::*;
                unsafe {
                    // Populate initial top-k from the first 16 entries.
                    let l0 = _mm512_loadu_ps(logits.as_ptr());
                    let b0 = _mm512_loadu_ps(bias.as_ptr());
                    let v0 = _mm512_add_ps(if cfg.logit_bias { l0 } else { sigmoid16(l0) }, b0);
                    let mut tmp = [0f32; 16];
                    _mm512_storeu_ps(tmp.as_mut_ptr(), v0);
                    for j in 0..16 {
                        let v = if tmp[j].is_nan() { f32::NEG_INFINITY } else { tmp[j] };
                        if j < k || v.total_cmp(&top[k - 1].0).is_gt() {
                            let mut pos = j.min(k - 1);
                            while pos > 0 && v.total_cmp(&top[pos - 1].0).is_gt() {
                                top[pos] = top[pos - 1];
                                pos -= 1;
                            }
                            top[pos] = (v, j);
                        }
                    }
                    i = 16;
                    let mut thresh = _mm512_set1_ps(top[k - 1].0);
                    while i + 16 <= n {
                        let lv = _mm512_loadu_ps(logits.as_ptr().add(i));
                        let bv = _mm512_loadu_ps(bias.as_ptr().add(i));
                        let vv = _mm512_add_ps(if cfg.logit_bias { lv } else { sigmoid16(lv) }, bv);
                        let mut mask = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(vv, thresh);
                        if mask != 0 {
                            _mm512_storeu_ps(tmp.as_mut_ptr(), vv);
                            while mask != 0 {
                                let lane = mask.trailing_zeros() as usize;
                                mask &= mask - 1;
                                let v = tmp[lane];
                                if v.total_cmp(&top[k - 1].0).is_gt() {
                                    let mut pos = k - 1;
                                    while pos > 0 && v.total_cmp(&top[pos - 1].0).is_gt() {
                                        top[pos] = top[pos - 1];
                                        pos -= 1;
                                    }
                                    top[pos] = (v, i + lane);
                                }
                            }
                            thresh = _mm512_set1_ps(top[k - 1].0);
                        }
                        i += 16;
                    }
                }
            }
            for j in i..n {
                let v = rank(logits[j], bias[j]);
                if j < k || v.total_cmp(&top[k - 1].0).is_gt() {
                    let mut pos = j.min(k - 1);
                    while pos > 0 && v.total_cmp(&top[pos - 1].0).is_gt() {
                        top[pos] = top[pos - 1];
                        pos -= 1;
                    }
                    top[pos] = (v, j);
                }
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
        for (i, (&l, &b)) in logits.iter().zip(bias).enumerate() {
            let v = rank(l, b);
            if i < k || v.total_cmp(&top[k - 1].0).is_gt() {
                let mut pos = i.min(k - 1);
                while pos > 0 && v.total_cmp(&top[pos - 1].0).is_gt() {
                    top[pos] = top[pos - 1];
                    pos -= 1;
                }
                top[pos] = (v, i);
            }
        }
        let mut sum = 0f32;
        for j in 0..k {
            let s = sigmoid(logits[top[j].1]).max(0.);
            dst[j] = (top[j].1, s);
            sum += s;
        }
        if sum == 0. {
            static WARN: std::sync::Once = std::sync::Once::new();
            WARN.call_once(|| eprintln!("NemoChonk: router has no usable weights, using equal weights. Check model and backend for non-finite activations."));
            for (_, w) in dst {
                *w = cfg.scale / k as f32;
            }
            return;
        }
        let scale = cfg.scale / sum.max(1e-20);
        for (_, w) in dst.iter_mut() {
            *w *= scale;
        }
        return;
    }
    let r = route(logits, bias, cfg);
    dst.copy_from_slice(&r);
}
#[cfg_attr(not(test), allow(dead_code))]
fn route(logits: &[f32], bias: &[f32], cfg: &Config) -> Vec<(usize, f32)> {
    let rank: Vec<_> = logits
        .iter()
        .zip(bias)
        .map(|(&l, b)| (if cfg.logit_bias { l } else { sigmoid(l) }) + b)
        .collect();
    let ids = ops::top_k(&rank, cfg.n_used);
    let sum = ids
        .iter()
        .map(|&i| sigmoid(logits[i]))
        .sum::<f32>()
        .max(1e-20);
    ids.into_iter()
        .map(|i| (i, sigmoid(logits[i]) * cfg.scale / sum))
        .collect()
}
impl<'a> Moe<'a> {
    fn project_inputs(&self, x: &[f32], cfg: &Config) -> (Vec<f32>, Vec<f32>) {
        let n = x.len() / D;
        if n == 1 && self.router.gpu.is_some() && self.compress.gpu.is_some() {
            let mut y = mat::matvec_many(&[self.router, self.compress], x, 0);
            let latent = y.split_off(cfg.n_expert);
            (y, latent)
        } else if n > 4 && self.router.gpu.is_some() && self.compress.gpu.is_some() {
            let mut y = mat::matvec_rows_sets(&[(self.router, 0), (self.compress, 0)], x, n);
            let latent = y.split_off(n * cfg.n_expert);
            (y, latent)
        } else {
            (rows(&self.router, x), rows(&self.compress, x))
        }
    }

    /// `grouped` for EXL3 experts: a job is an expert with some of its tokens, so that the activations between its
    /// matrices stay in one core's cache. Short batches have too few jobs for that and split every matrix instead.
    fn grouped_exl3(
        &self,
        latent: &[f32],
        routes: &[(usize, f32)],
        order: &[usize],
        cfg: &Config,
        cached: bool,
        out_buf: &mut Vec<f32>,
    ) -> bool {
        use crate::exl3::{ExpertScratch, expert};
        // More tokens a job decode a tile less often; 48 rows of FF floats are what an L2 of 1 MB holds.
        const TOKENS: usize = 48;
        if cached || latent.len() < 16 * LAT || std::env::var("STRATA_NEMO_GROUPED").as_deref() == Ok("0") {
            return false;
        }
        let need = order.len() * LAT;
        if out_buf.len() < need {
            out_buf.resize(need, 0.);
        }
        let mut rest = &mut out_buf[..need];
        let mut jobs = Vec::new();
        for run in order.chunk_by(|&a, &b| routes[a].0 == routes[b].0) {
            let len = run.len().div_ceil(run.len().div_ceil(TOKENS)).next_multiple_of(12).min(TOKENS);
            for ids in run.chunks(len) {
                let (dst, tail) = rest.split_at_mut(ids.len() * LAT);
                rest = tail;
                jobs.push((ids, dst));
            }
        }
        jobs.sort_unstable_by_key(|(ids, _)| std::cmp::Reverse(ids.len()));
        thread_local! {
            static SCRATCH: std::cell::RefCell<ExpertScratch> = std::cell::RefCell::default();
        }
        let next = std::sync::Mutex::new(jobs.into_iter());
        rayon::broadcast(|_| {
            SCRATCH.with_borrow_mut(|scratch| {
                loop {
                    let Some((ids, dst)) = next.lock().unwrap().next() else { return true };
                    let e = routes[ids[0]].0;
                    let (up, down) = (self.up.expert_host(e, cfg.n_expert), self.down.expert_host(e, cfg.n_expert));
                    let (Some(u), Some(d)) = (crate::gguf::exl3_slice(up.data), crate::gguf::exl3_slice(down.data)) else {
                        return false;
                    };
                    let xs: Vec<_> = ids.iter().map(|&i| &latent[(i / cfg.n_used) * LAT..][..LAT]).collect();
                    if !expert((u, up.data, up.scale), (d, down.data, down.scale), LAT, FF, &xs, activate, scratch, dst) {
                        return false;
                    }
                }
            })
        })
        .into_iter()
        .all(|ok| ok)
    }

    // When the model fits in RAM, a task owns one tile of tokens of one expert.
    // Finish both projections while that expert and its activations are hot.
    fn grouped(
        &self,
        latent: &[f32],
        routes: &[(usize, f32)],
        order: &[usize],
        cfg: &Config,
        cached: bool,
        out_buf: &mut Vec<f32>,
    ) -> bool {
        if self.up.ty == crate::quant::GgmlType::EXL3 && self.down.ty == self.up.ty {
            return self.grouped_exl3(latent, routes, order, cfg, cached, out_buf);
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            let _ = (latent, routes, order, cfg, cached, out_buf);
            false
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            let supported = if cfg!(all(
                target_feature = "avx512f",
                target_feature = "avx512bw",
                target_feature = "avx512vnni",
                target_feature = "bmi2"
            )) {
                crate::cpu_moe::iq_moe::supports_fused(self.up.ty)
                    && crate::cpu_moe::iq_moe::supports_fused(self.down.ty)
            } else {
                use crate::quant::GgmlType;
                self.up.ty == GgmlType::MXFP4 && self.down.ty == GgmlType::MXFP4
            };
            let min_tok = if cfg!(all(
                target_feature = "avx512f",
                target_feature = "avx512bw",
                target_feature = "avx512vnni",
                target_feature = "bmi2"
            )) {
                2
            } else {
                32
            };
            if latent.len() < min_tok * LAT
                || cached
                || !supported
                || std::env::var_os("STRATA_CPU_REF").is_some()
                || std::env::var_os("STRATA_SCALAR").is_some()
                || std::env::var("STRATA_NEMO_GROUPED").as_deref() == Ok("0")
            {
                return false;
            }
            // Keep the three Q8_K blocks per token contiguous across the batch.
            let q: Vec<_> = latent
                .par_chunks_exact(256)
                .with_min_len(24)
                .map(crate::cpu_moe::quantize_q8k_block)
                .collect();
            let input = |i: usize| {
                let start = (i / cfg.n_used) * (LAT / 256);
                &q[start..start + LAT / 256]
            };
            let need = order.len() * LAT;
            if out_buf.len() < need {
                out_buf.resize(need, 0.);
            }
            let out = &mut out_buf[..need];
            #[cfg(all(
                target_feature = "avx512f",
                target_feature = "avx512bw",
                target_feature = "avx512vnni"
            ))]
            {
                #[cfg(not(target_feature = "bmi2"))]
                use crate::cpu_moe::mxfp4::run_expert_fused;
                use crate::cpu_moe::mxfp4::{ExpertScratch, MAX_FUSED};
                let mut jobs: Vec<(&[usize], usize)> = Vec::new();
                let mut off = 0usize;
                for run in order.chunk_by(|&a, &b| routes[a].0 == routes[b].0) {
                    // Split very hot experts evenly up to MAX_FUSED so DRAM reads stay minimal
                    // without creating a single-thread straggler tail.
                    let pieces = run.len().div_ceil(MAX_FUSED);
                    // Only the last job should pay for a partial SIMD tile.
                    let chunk_len = run.len().div_ceil(pieces).next_multiple_of(16);
                    for ids in run.chunks(chunk_len) {
                        jobs.push((ids, off));
                        off += ids.len() * LAT;
                    }
                }
                // Longest-processing-time first with an atomic work queue eliminates both
                // tail imbalance and Rayon binary-split skew.
                jobs.sort_unstable_by(|a, b| b.0.len().cmp(&a.0.len()));
                thread_local! {
                    static SCRATCH: std::cell::RefCell<ExpertScratch> =
                        std::cell::RefCell::new(ExpertScratch::new(LAT, FF));
                }
                #[derive(Clone, Copy)]
                struct OutPtr(*mut f32);
                unsafe impl Send for OutPtr {}
                unsafe impl Sync for OutPtr {}
                let out_ptr = OutPtr(out.as_mut_ptr());
                let next = std::sync::atomic::AtomicUsize::new(0);
                rayon::broadcast(|_| {
                    let out_ptr = out_ptr;
                    SCRATCH.with(|cell| {
                        let mut scratch = cell.borrow_mut();
                        let mut xs_buf: [&[crate::cpu_moe::Q8K]; MAX_FUSED] = [&[]; MAX_FUSED];
                        loop {
                            let idx = next.fetch_add(1, Ordering::Relaxed);
                            let Some(&(ids, dst_off)) = jobs.get(idx) else {
                                break;
                            };
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(
                                    out_ptr.0.add(dst_off),
                                    ids.len() * LAT,
                                )
                            };
                            let e = routes[ids[0]].0;
                            let up = self.up.expert_host(e, cfg.n_expert);
                            let down = self.down.expert_host(e, cfg.n_expert);
                            for (k, &i) in ids.iter().enumerate() {
                                xs_buf[k] = input(i);
                            }
                            let xs = &xs_buf[..ids.len()];
                            #[cfg(target_feature = "bmi2")]
                            crate::cpu_moe::iq_moe::run_expert_fused_any(
                                up.ty,
                                up.data,
                                up.scale,
                                down.ty,
                                down.data,
                                down.scale,
                                LAT,
                                FF,
                                xs,
                                &mut scratch,
                                dst,
                            );
                            #[cfg(not(target_feature = "bmi2"))]
                            run_expert_fused(
                                up.data,
                                up.scale,
                                down.data,
                                down.scale,
                                LAT,
                                FF,
                                xs,
                                &mut scratch,
                                dst,
                            );
                        }
                    });
                });
                return true;
            }
            #[cfg(not(all(
                target_feature = "avx512f",
                target_feature = "avx512bw",
                target_feature = "avx512vnni"
            )))]
            {
                use crate::cpu_moe::mxfp4::{TILE, project};
                let mut rest = out;
                let mut jobs = Vec::new();
                for run in order.chunk_by(|&a, &b| routes[a].0 == routes[b].0) {
                    for ids in run.chunks(TILE) {
                        let (dst, tail) = rest.split_at_mut(ids.len() * LAT);
                        rest = tail;
                        jobs.push((ids, dst));
                    }
                }
                jobs.into_par_iter().for_each_init(
                    || vec![0.; TILE * FF],
                    |scratch, (ids, dst)| {
                        let e = routes[ids[0]].0;
                        let up = self.up.expert_host(e, cfg.n_expert);
                        let down = self.down.expert_host(e, cfg.n_expert);
                        let xs: Vec<_> = ids.iter().map(|&i| input(i)).collect();
                        let a = &mut scratch[..ids.len() * FF];
                        project(up.data, FF, up.scale, &xs, a);
                        activate(a);
                        let aq = crate::cpu_moe::quantize_q8k(a);
                        let acts: Vec<_> = aq.chunks_exact(FF / 256).collect();
                        project(down.data, LAT, down.scale, &acts, dst);
                    },
                );
                true
            }
        }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    fn decode_experts(
        &self,
        x: &[f32],
        cfg: &Config,
        ids: impl Iterator<Item = usize>,
    ) -> Option<Vec<f32>> {
        if !crate::cpu_moe::iq_moe::supports_fused(self.up.ty)
            || !crate::cpu_moe::iq_moe::supports_fused(self.down.ty)
        {
            return None;
        }
        let weights: Vec<_> = ids
            .map(|id| {
                let up = self.up.expert_host(id, cfg.n_expert);
                let down = self.down.expert_host(id, cfg.n_expert);
                (up.data, up.scale, down.data, down.scale)
            })
            .collect();
        crate::cpu_moe::iq_moe::decode_experts_any(self.up.ty, self.down.ty, x, FF, &weights)
    }

    /// The CPU is about to read these experts. One whose RAM was freed for its VRAM copy is read from the file again.
    fn need_ram(&self, experts: impl Iterator<Item = usize>, cfg: &Config) {
        if !crate::weights::gave_back() { return; }
        let mut seen = [false; 512];
        vram::in_ram(self, experts.filter(|&e| !std::mem::replace(&mut seen[e], true)), cfg.n_expert)
            .expect("NemoChonk experts freed from RAM");
    }

    fn run_cpu(
        &self,
        logits: &[f32],
        latent: &[f32],
        cfg: &Config,
        host: Option<&HostCache>,
        il: usize,
        lookup: Option<&std::sync::Mutex<HostLookup>>,
        out_buf: &mut Vec<f32>,
    ) -> Vec<f32> {
        let n_tok = latent.len() / LAT;

        // Allocation-free parallel token routing for chunks, sequential for decode.
        let mut routes = vec![(0usize, 0f32); n_tok * cfg.n_used];
        if n_tok >= 16 {
            routes
                .par_chunks_exact_mut(cfg.n_used)
                .zip(logits.par_chunks_exact(cfg.n_expert))
                .with_min_len(8)
                .for_each(|(dst, l)| route_into(l, &self.bias, cfg, dst));
        } else {
            for (dst, l) in routes
                .chunks_exact_mut(cfg.n_used)
                .zip(logits.chunks_exact(cfg.n_expert))
            {
                route_into(l, &self.bias, cfg, dst);
            }
        }
        if let Some(table) = lookup {
            table.lock().unwrap().observe(il, n_tok, &routes);
        }
        self.need_ram(routes.iter().map(|r| r.0), cfg);
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        if n_tok == 1
            && host.is_none()
            && let Some(outputs) = self.decode_experts(latent, cfg, routes.iter().map(|r| r.0))
        {
            let mut y = vec![0.; LAT];
            for ((_, w), row) in routes.iter().zip(outputs.chunks_exact(LAT)) {
                for (v, a) in y.iter_mut().zip(row) {
                    *v += w * a;
                }
            }
            rms(&mut y, &self.norm);
            return y;
        }
        // O(N) counting sort by expert id, preserving original order within each expert.
        let mut count = [0usize; 512];
        let count_slice = &mut count[..cfg.n_expert];
        for &(e, _) in &routes {
            count_slice[e] += 1;
        }
        let mut experts = Vec::with_capacity(cfg.n_expert);
        let mut slot = [0usize; 512];
        let mut offsets = [0usize; 512];
        let mut off = 0usize;
        for e in 0..cfg.n_expert {
            let c = count_slice[e];
            if c > 0 {
                slot[e] = experts.len();
                experts.push(e);
                offsets[e] = off;
                off += c;
            }
        }
        let mut order = vec![0usize; routes.len()];
        if n_tok > 1 {
            let mut cur = offsets;
            for (i, &(e, _)) in routes.iter().enumerate() {
                order[cur[e]] = i;
                cur[e] += 1;
            }
        } else {
            for (i, o) in order.iter_mut().enumerate() {
                *o = i;
            }
        }
        let cached = host.map(|cache| {
            let mut data = Vec::with_capacity(experts.len() * 2);
            let mut keep = Vec::with_capacity(data.capacity());
            for m in [self.up, self.down] {
                for &e in &experts {
                    data.push(m.expert_host(e, cfg.n_expert).data);
                    keep.push(
                        n_tok <= 8
                            || count_slice[e] > 1
                            || lookup.is_some_and(|t| t.lock().unwrap().hot(il, e)),
                    );
                }
            }
            cache.fetch(&data, &keep)
        });
        if self.mapped && cached.is_none() && !crate::weights::preloaded() {
            experts.par_iter().for_each(|&e| {
                self.up.prefetch_expert_whole(e, cfg.n_expert);
                self.down.prefetch_expert_whole(e, cfg.n_expert);
            });
        }
        let mut y = vec![0.; latent.len()];
        let gather = |m: Mat<'a>, offset: usize| {
            order
                .iter()
                .map(|&i| {
                    let e = routes[i].0;
                    let mut a = m.expert_host(e, cfg.n_expert);
                    if let Some((copies, _)) = &cached {
                        let (data, pending) = copies[offset + slot[e]];
                        if let Some(p) = pending {
                            crate::host_cache::wait(p);
                        }
                        a.data = data;
                    }
                    a
                })
                .collect::<Vec<_>>()
        };
        let fallback_b;
        let b: &[f32] = if self.grouped(latent, &routes, &order, cfg, cached.is_some(), out_buf) {
            &out_buf[..order.len() * LAT]
        } else {
            let mut a = if latent.len() == LAT {
                let up = gather(self.up, 0);
                mat::matvec_many_cpu_shared(&up, latent)
                    .unwrap_or_else(|| mat::matvec_many(&up, latent, 0))
            } else {
                let up = gather(self.up, 0);
                let inputs: Vec<_> = order
                    .iter()
                    .map(|&i| &latent[(i / cfg.n_used) * LAT..][..LAT])
                    .collect();
                mat::matvec_many_cpu(&up, &inputs).unwrap_or_else(|| {
                    up.iter()
                        .zip(inputs)
                        .flat_map(|(m, x)| rows(m, x))
                        .collect()
                })
            };
            a.par_chunks_mut(FF).for_each(activate);
            let down = gather(self.down, experts.len());
            let inputs = a.chunks_exact(FF).collect::<Vec<_>>();
            fallback_b = mat::matvec_many_cpu(&down, &inputs)
                .unwrap_or_else(|| mat::matvec_many(&down, &a, FF));
            &fallback_b
        };
        let mut inverse = vec![0; order.len()];
        for (j, i) in order.into_iter().enumerate() {
            inverse[i] = j;
        }
        // A token's accumulation order must be independent of worker count.
        let reduce = |(t, o): (usize, &mut [f32])| {
            for i in t * cfg.n_used..(t + 1) * cfg.n_used {
                let w = routes[i].1;
                for (v, a) in o.iter_mut().zip(&b[inverse[i] * LAT..]) {
                    *v += w * a;
                }
            }
            rms(o, &self.norm);
        };
        if y.len() >= 16 * LAT {
            y.par_chunks_exact_mut(LAT)
                .enumerate()
                .with_min_len(4)
                .for_each(reduce);
        } else {
            y.chunks_exact_mut(LAT).enumerate().for_each(reduce);
        }
        y
    }

    /// Outputs of the routes in `order` (grouped by expert) on the CPU, one row each, for a chunk whose other experts
    /// run on the GPU. With a host cache the experts are read through it.
    #[allow(clippy::too_many_arguments)]
    fn cpu_rows<'b>(
        &self,
        latent: &[f32],
        routes: &[(usize, f32)],
        order: &[usize],
        cfg: &Config,
        host: Option<&HostCache>,
        lookup: Option<&std::sync::Mutex<HostLookup>>,
        il: usize,
        out: &'b mut Vec<f32>,
    ) -> &'b [f32] {
        let len = order.len() * LAT;
        self.need_ram(order.chunk_by(|&a, &b| routes[a].0 == routes[b].0).map(|r| routes[r[0]].0), cfg);
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        if latent.len() == LAT
            && host.is_none()
            && let Some(y) = self.decode_experts(latent, cfg, order.iter().map(|&i| routes[i].0))
        {
            *out = y;
            return &out[..len];
        }
        if self.grouped(latent, routes, order, cfg, host.is_some(), out) {
            return &out[..len];
        }
        // By position in `order`, the number of its expert among the distinct ones.
        let mut experts: Vec<usize> = Vec::new();
        let at: Vec<usize> = order.iter().map(|&i| {
            let e = routes[i].0;
            if experts.last() != Some(&e) { experts.push(e); }
            experts.len() - 1
        }).collect();
        let cached = host.map(|cache| {
            let table = lookup.map(|t| t.lock().unwrap());
            let few = latent.len() <= 8 * LAT;
            let keep: Vec<bool> = experts.iter().map(|&e| few || table.as_ref().is_some_and(|t| t.hot(il, e))).collect();
            let data: Vec<_> = [self.up, self.down].iter()
                .flat_map(|m| experts.iter().map(|&e| m.expert_host(e, cfg.n_expert).data)).collect();
            cache.fetch(&data, &keep.repeat(2))
        });
        let gather = |m: Mat<'a>, side: usize| -> Vec<Mat<'a>> {
            order.iter().zip(&at).map(|(&i, &k)| {
                let mut a = m.expert_host(routes[i].0, cfg.n_expert);
                if let Some((copies, _)) = &cached {
                    let (data, pending) = copies[side * experts.len() + k];
                    if let Some(p) = pending { crate::host_cache::wait(p); }
                    // SAFETY: `cached` pins the copy until this function returns, and no matrix outlives it.
                    a.data = unsafe { std::slice::from_raw_parts(data.as_ptr(), data.len()) };
                }
                a
            }).collect()
        };
        let up = gather(self.up, 0);
        let inputs: Vec<_> = order.iter().map(|&i| &latent[(i / cfg.n_used) * LAT..][..LAT]).collect();
        let mut a = mat::matvec_many_cpu(&up, &inputs)
            .unwrap_or_else(|| up.iter().zip(inputs).flat_map(|(w, x)| rows(w, x)).collect());
        a.par_chunks_mut(FF).for_each(activate);
        let down = gather(self.down, 1);
        let inputs: Vec<_> = a.chunks_exact(FF).collect();
        *out = mat::matvec_many_cpu(&down, &inputs).unwrap_or_else(|| mat::matvec_many(&down, &a, FF));
        &out[..len]
    }
}
impl<'a> Model<'a> {
    pub fn for_inference(g: &'a Gguf) -> Result<Model<'a>> {
        let mut m = Model::new(g)?;
        m.warn_off_card();
        m.warm_host(g);
        Ok(m)
    }

    /// Create an independent sequence slot sharing all immutable weights, GPU uploads, transient
    /// `GpuPipe` scratch, `HostCache`, and hot-expert residency table, with fresh recurrent Delta
    /// states and Attention KV caches for `--parallel` serving.
    pub fn new_slot(&self) -> Self {
        let layers = self
            .layers
            .iter()
            .map(|l| {
                let mixer = match &l.mixer {
                    Mixer::Delta(d) => Mixer::Delta(Delta {
                        resident: None,
                        disabled: d.disabled,
                        gate: d.gate,
                        alpha: d.alpha,
                        beta: d.beta,
                        a: d.a.clone(),
                        dt: d.dt.clone(),
                        norm: d.norm.clone(),
                        conv: d.conv.clone(),
                        history: vec![0.; 3 * C],
                        state: vec![0.; H * K * V],
                    }),
                    Mixer::Attention(a) => Mixer::Attention(Attention {
                        prefix: None,
                        ik: a.ik,
                        iq: a.iq,
                        proj: a.proj,
                        kn: a.kn.clone(),
                        kb: a.kb.clone(),
                        qn: a.qn.clone(),
                        qb: a.qb.clone(),
                        index: Vec::new(),
                        keys: a.keys.new_empty(),
                        values: a.values.new_empty(),
                    }),
                };
                let ffn = l.ffn.as_ref().map(|f| Ffn {
                    res: f.res.clone(),
                    up: f.up,
                    down: f.down,
                    moe: f.moe.as_ref().map(|m| Moe {
                        mapped: m.mapped,
                        read: m.read.clone(),
                        router: m.router,
                        bias: m.bias.clone(),
                        compress: m.compress,
                        expand: m.expand,
                        norm: m.norm.clone(),
                        up: m.up,
                        down: m.down,
                        gpu_exps: std::sync::Arc::clone(&m.gpu_exps),
                    }),
                });
                Layer {
                    res: l.res.clone(),
                    qkv: l.qkv,
                    output: l.output,
                    mixer,
                    ffn,
                }
            })
            .collect();
        Self {
            cfg: self.cfg.clone(),
            toks: Vec::new(),
            emb: self.emb,
            head: self.head.clone(),
            output: self.output,
            layers,
            layer_card: self.layer_card.clone(),
            host: self.host.clone(),
            lookup: self.lookup.clone(),
            vram: self.vram.clone(),
            overlap: self.overlap,
            pool: self.pool.clone(),
            pipe: self.pipe.clone(),
            gpu_guard: std::sync::Arc::clone(&self.gpu_guard),
            expert_out: Vec::new(),
            mtp: None,
            cpu_frac: self.cpu_frac,
            tune: self.tune.clone(),
        }
    }

    /// How many of `want` slots fit in VRAM. A slot keeps its recurrent state on the card of each Delta layer, outside
    /// the weight budget. The hot experts still to be loaded and the scratch of a whole prompt chunk come first.
    pub fn fit_slots(&self, want: usize) -> usize {
        // For the caches that come and go: the indexer keys and staged attention, which fall back to the CPU.
        const ROOM: usize = 256 << 20;
        let (Some(pipe), Some(dev)) = (&self.pipe, mat::dev::get()) else { return want };
        let chunk = self.chunk_size(); // takes the device lock itself
        let (mut pipe, dev) = (pipe.lock().unwrap(), dev.lock().unwrap());
        // On failure the prompt path runs without the pipe, and the free VRAM read below is what is left.
        let _ = pipe.ensure(&dev, chunk, self.cfg.n_expert);
        let mut fit = want;
        for (card, part) in dev.parts.iter().enumerate() {
            let on_card = || self.layers.iter().zip(&self.layer_card).filter(|&(_, &c)| c == card).map(|(l, _)| l);
            let deltas = on_card().filter(|l| matches!(l.mixer, Mixer::Delta(_))).count();
            let Ok((free, _)) = part.be.mem_info() else { continue };
            // Slots may take up to half of the VRAM that experts fill.
            let experts = self.vram.as_ref().map_or(0, |v| v.lock().unwrap().bytes_on(card));
            fit = fit.min(slots_in(free + experts / 2, ROOM, deltas * device::SLOT_LAYER_BYTES));
        }
        fit.max(1)
    }

    /// Layers with a dense matrix that is not on their card. One of them is enough to turn the GPU pipe off.
    fn layers_off_card(&self) -> Vec<usize> {
        let Some(dev) = mat::dev::get() else { return vec![] };
        let dev = dev.lock().unwrap();
        self.layers.iter().zip(&self.layer_card).enumerate().filter(|(_, (l, card))| {
            let on = |m: &Mat| dev.resident_on(m, **card);
            let mixer = match &l.mixer {
                Mixer::Delta(d) => on(&d.gate) && on(&d.alpha) && on(&d.beta),
                Mixer::Attention(a) => on(&a.ik),
            };
            let ffn = l.ffn.as_ref().is_none_or(|f| on(&f.up) && on(&f.down)
                && f.moe.as_ref().is_none_or(|m| on(&m.router) && on(&m.compress) && on(&m.expand)));
            !(mixer && ffn && l.qkv.iter().all(on) && on(&l.output))
        }).map(|(i, _)| i).collect()
    }

    fn warn_off_card(&self) {
        let off = self.layers_off_card();
        if self.pipe.is_none() || off.is_empty() { return; }
        let mut cards: Vec<_> = off.iter().map(|&i| self.layer_card[i]).collect();
        cards.dedup();
        let hint = if self.layer_card.iter().any(|&c| c != self.layer_card[0]) { "change --split to give those GPUs fewer layers, or " } else { "" };
        crate::say!("warning: the weights of {} of {} layers do not all fit in the weight budget of GPU {cards:?}: every layer \
            takes a slower path. To avoid it, {hint}raise STRATA_DS_GPU_FRACTION", off.len(), self.layers.len());
    }

    /// Number of leading tokens of `ids` this sequence can reuse without resetting (recurrent state
    /// cannot be rolled back mid-sequence, so reuse requires `self.toks` to be a strict prefix of `ids`).
    pub fn reusable(&self, ids: &[u32]) -> usize {
        if !self.toks.is_empty() && self.toks.len() < ids.len() && ids.starts_with(&self.toks) {
            self.toks.len()
        } else {
            0
        }
    }

    /// GPU index assigned to each layer (`0..n_layer`).
    pub fn layer_cards(&self) -> &[usize] {
        &self.layer_card
    }

    fn warm_host(&mut self, g: &Gguf) {
        if self.host.is_none() && self.vram.is_none() { return; }
        let n = self.cfg.n_expert;
        let moe = |l: &Layer<'_>| {
            l.ffn.as_ref().and_then(|f| f.moe.as_ref()).map_or(0, |m| {
                if m.up.ty == crate::quant::GgmlType::EXL3 {
                    m.up.data.len() / n
                } else {
                    m.up.expert_host(0, n).data.len() + m.down.expert_host(0, n).data.len()
                }
            })
        };
        let ram = self.host.as_ref().map_or(0, |h| h.capacity());
        self.lookup = HostLookup::new(g, self.layers.iter().map(moe).collect(), n, ram, self.vram.is_some())
            .map(|t| std::sync::Arc::new(std::sync::Mutex::new(t)));
        if let Err(e) = self.fill_vram() { crate::say!("NemoChonk: experts in VRAM: {e:#}"); }
        if let (Some(table), Some(host)) = (&self.lookup, &self.host)
            && std::env::var_os("STRATA_DS_NOPREFETCH").is_none()
        {
            let table = table.lock().unwrap();
            host.warm(
                table
                    .warm()
                    .filter_map(|(i, e)| {
                        let m = self.layers[i].ffn.as_ref()?.moe.as_ref()?;
                        Some([m.up, m.down].map(|w| {
                            let data = w.expert_host(e, n).data;
                            (data.as_ptr() as usize, data.len())
                        }))
                    })
                    .flatten(),
            );
        }
    }

    /// Give the free VRAM to experts, the most used ones of earlier runs first. Without any the slots fill as experts
    /// are used.
    fn fill_vram(&self) -> Result<()> {
        let (Some(vram), Some(table), Some(dev), Some(pipe)) = (&self.vram, &self.lookup, mat::dev::get(), &self.pipe) else { return Ok(()) };
        let t = std::time::Instant::now();
        let chunk = self.chunk_size(); // takes the device lock itself
        let mut dev = dev.lock().unwrap();
        // The scratch of a full prompt chunk comes first.
        {
            let mut pipe = pipe.lock().unwrap();
            let _ = pipe.ensure(&dev, chunk, self.cfg.n_expert);
            let _ = pipe.reserve_experts(&dev, chunk, self.cfg.n_used);
        }
        let (mut vram, mut table) = (vram.lock().unwrap(), table.lock().unwrap());
        vram.place(&mut dev, &self.layers, &table, self.host.as_deref(), usize::MAX, usize::MAX)?;
        let (count, bytes) = vram.usage();
        table.set_vram(bytes);
        crate::say!("NemoChonk: {} MiB of VRAM for routed experts, {count} of the most used loaded in {:.1} s", bytes >> 20, t.elapsed().as_secs_f64());
        vram::serve(self.vram.as_ref().unwrap(), &self.gpu_guard);
        Ok(())
    }

    /// Before a chunk of `n` tokens: give VRAM back when K/V and scratch may need it.
    fn make_expert_room(&self, n: usize) -> Result<()> {
        let (Some(vram), Some(table), Some(dev)) = (&self.vram, &self.lookup, mat::dev::get()) else { return Ok(()) };
        // Asking the driver for free memory every token would be waste: decoding only grows slowly.
        if n < 32 && !table.lock().unwrap().soon() { return Ok(()); }
        vram.lock().unwrap().make_room(&mut dev.lock().unwrap(), &table.lock().unwrap(), n)
            .context("NemoChonk expert slots")
    }

    /// After a chunk of `n` tokens, with no GPU work left: let the experts in VRAM and RAM follow the routing.
    fn place_experts(&self, n: usize) -> Result<()> {
        let Some(table) = &self.lookup else { return Ok(()) };
        if !table.lock().unwrap().advance(n) { return Ok(()); }
        if let (Some(vram), Some(dev)) = (&self.vram, mat::dev::get()) {
            let mut vram = vram.lock().unwrap();
            let mut dev = dev.lock().unwrap();
            let mut table = table.lock().unwrap();
            vram.place(&mut dev, &self.layers, &table, self.host.as_deref(), vram::swaps_after(n), 1)
                .context("NemoChonk expert slots")?;
            table.set_vram(vram.usage().1);
        }
        table.lock().unwrap().age();
        Ok(())
    }

    /// Save the routing statistics for the next start.
    pub fn save_lookup(&self) {
        if let Some(table) = &self.lookup { table.lock().unwrap_or_else(|e| e.into_inner()).save(); }
    }

    pub fn reset(&mut self) {
        if let Some(d) = &mut self.mtp { d.reset(); }
        self.toks.clear();
        for l in &mut self.layers {
            match &mut l.mixer {
                Mixer::Delta(d) => {
                    d.resident = None;
                    d.history.fill(0.);
                    d.state.fill(0.);
                }
                Mixer::Attention(a) => {
                    a.prefix = None;
                    a.index.clear();
                    a.keys.clear();
                    a.values.clear();
                }
            }
        }
    }
    pub fn step(&mut self, id: u32) -> Vec<f32> {
        self.try_step(id).expect("NemoChonk step")
    }

    /// `step`, with a GPU failure as an error. The layers before the failure have already moved on, so the sequence
    /// is reset: its next prompt is read from the start.
    pub fn try_step(&mut self, id: u32) -> Result<Vec<f32>> {
        let r = self.step_inner(id);
        if r.is_err() { self.reset(); }
        r
    }

    fn step_inner(&mut self, id: u32) -> Result<Vec<f32>> {
        if self.mtp.is_some() {
            return if let Some(pool) = self.pool.clone() {
                pool.install(|| self.speculative_step(id))
            } else {
                self.speculative_step(id)
            };
        }
        self.toks.push(id);
        if let Some(pool) = self.pool.clone() {
            pool.install(|| self.forward(&[id], &[], false))
        } else {
            self.forward(&[id], &[], false)
        }
    }

    /// True batched decode across `B = slots.len()` independent sequences simultaneously:
    /// reads every dense projection, shared FFN, router/latent, and `lm_head` weight ONCE for
    /// all `B` tokens on GPU, steps each sequence's Delta recurrence and Attention KV cache
    /// independently, and deduplicates shared routed experts across all `B` sequences on CPU+GPU.
    /// A GPU failure leaves the sequences at different layers, so an error resets every slot of the batch.
    pub fn step_batch(slots: &mut [&mut Self], ids: &[u32]) -> Result<Vec<Vec<f32>>> {
        assert_eq!(slots.len(), ids.len());
        let n = slots.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        if n == 1 {
            return Ok(vec![slots[0].try_step(ids[0])?]);
        }
        let pool = slots[0].pool.clone();
        let mut run = || -> Result<Option<Vec<Vec<f32>>>> {
            let gpu_guard = std::sync::Arc::clone(&slots[0].gpu_guard);
            let _slot_lock = gpu_guard.lock().unwrap();
            slots[0].make_expert_room(1)?;
            let t = std::time::Instant::now();
            let Some(got) = Self::forward_batch_gpu_pipe(slots, ids)? else { return Ok(None) };
            if slots[0].host.is_none() && slots[0].cpu_frac.is_none_or(|f| f > 0. && f < 1.) { slots[0].tune.lock().unwrap().decoded(n, t.elapsed().as_secs_f32() * 1e3); }
            slots[0].place_experts(1)?;
            for (s, &id) in slots.iter_mut().zip(ids) {
                s.toks.push(id);
            }
            Ok(Some(got))
        };
        let batched = if let Some(pool) = pool {
            pool.install(run)
        } else {
            run()
        };
        let out = match batched {
            Ok(Some(out)) => return Ok(out),
            Ok(None) => slots.iter_mut().zip(ids).map(|(s, &id)| s.try_step(id)).collect(),
            Err(e) => Err(e),
        };
        if out.is_err() {
            for s in slots.iter_mut() { s.reset(); }
        }
        out
    }

    fn forward_batch_gpu_pipe(slots: &mut [&mut Self], ids: &[u32]) -> Result<Option<Vec<Vec<f32>>>> {
        let n = slots.len();
        let cfg = slots[0].cfg.clone();
        let emb = slots[0].emb;
        let output = slots[0].output;
        let overlap = slots[0].overlap;
        let host = slots[0].host.clone();
        let lookup = slots[0].lookup.clone();
        let (Some(pipe_mtx), Some(dev_mtx)) = (slots[0].pipe.clone(), crate::deepseek::mat::dev::get()) else {
            return Ok(None);
        };
        let mut pipe_guard = pipe_mtx.lock().unwrap();
        let pipe: &mut device::GpuPipe = &mut *pipe_guard;

        let mut emb_flat = vec![0f32; n * D];
        for (&id, dst) in ids.iter().zip(emb_flat.chunks_exact_mut(D)) {
            emb.row_into(id as usize, dst);
        }

        {
            let dev = dev_mtx.lock().unwrap();
            // Verify every layer's dense weights are resident on its assigned GPU and Delta is enabled.
            for (il, l) in slots[0].layers.iter().enumerate() {
                let card = pipe.card_of(il);
                let on_card = |m: &Mat| dev.resident_on(m, card);
                if !l.qkv.iter().all(on_card) || !on_card(&l.output) {
                    return Ok(None);
                }
                match &l.mixer {
                    Mixer::Delta(d) => {
                        if d.disabled || !on_card(&d.gate) || !on_card(&d.alpha) || !on_card(&d.beta) {
                            return Ok(None);
                        }
                        if slots.iter().any(|s| matches!(&s.layers[il].mixer, Mixer::Delta(sd) if sd.disabled)) {
                            return Ok(None);
                        }
                    }
                    Mixer::Attention(a) => {
                        if !on_card(&a.ik) {
                            return Ok(None);
                        }
                    }
                }
                if let Some(f) = &l.ffn {
                    if !on_card(&f.up) || !on_card(&f.down) {
                        return Ok(None);
                    }
                    if let Some(m) = &f.moe
                        && (!on_card(&m.router) || !on_card(&m.compress) || !on_card(&m.expand))
                    {
                        return Ok(None);
                    }
                }
            }
            if pipe.ensure(&dev, n, cfg.n_expert).is_err() {
                return Ok(None);
            }
            if pipe.init_streams(&dev, &emb_flat, n).is_err() {
                return Ok(None);
            }
        }

        let _busy = host.as_ref().map(|h| h.busy());
        let prof = nemo_prof_enabled();
        let t_all = prof.then(std::time::Instant::now);
        let mut p_prep = 0.0f64;
        let mut p_main = 0.0f64;
        let mut p_moe_wall = 0.0f64;
        let mut p_moe_cpu = 0.0f64;
        let mut p_moe_gpu = 0.0f64;
        let mut p_finish = 0.0f64;
        let mut p_res_exps = 0usize;
        let mut p_stream_exps = 0usize;
        let mut p_cpu_exps = 0usize;
        let explicit_stream = explicit_gpu_stream_cfg();
        // Opt-in: live RTX 2080 SUPER measurements showed PCIe-streamed straggler experts
        // slower than leaving them on CPU (B=2 0.88x, B=4 1.10x vs 1.12x / 1.40x).
        let batch_stream_on = std::env::var("STRATA_NEMO_BATCH_STREAM").as_deref() == Ok("1");
        let cpu_frac = slots[0].cpu_frac;
        let tune = std::sync::Arc::clone(&slots[0].tune);
        let stream_all = tune.lock().unwrap().streams(cpu_frac, true);
        let n_threads = rayon::current_num_threads();
        let mut logits = Vec::new();
        let mut latent = Vec::new();
        let mut cpu_y = Vec::new();
        let mut routes_buf: Vec<(usize, f32)> = Vec::new();
        let mut inverse_buf: Vec<usize> = Vec::new();
        let mut exp_out = Vec::new();
        let mut prev_card = pipe.first_card();
        let n_layer = slots[0].layers.len();

        for il in 0..n_layer {
            let card = pipe.card_of(il);
            if card != prev_card {
                let dev = dev_mtx.lock().unwrap();
                pipe.transfer_streams(&dev, prev_card, card, n)
                    .context("NemoChonk batch multi-GPU stream transfer")?;
                prev_card = card;
            }
            let has_moe = slots[0].layers[il]
                .ffn
                .as_ref()
                .and_then(|f| f.moe.as_ref())
                .is_some();
            let qkv = slots[0].layers[il].qkv;
            let l_out = slots[0].layers[il].output;

            if has_moe {
                {
                    let t0 = prof.then(std::time::Instant::now);
                    let dev = dev_mtx.lock().unwrap();
                    let m = slots[0].layers[il].ffn.as_ref().unwrap().moe.as_ref().unwrap();
                    pipe.prep_moe_into(
                        &dev,
                        il,
                        m,
                        n,
                        cfg.n_expert,
                        None,
                        &mut logits,
                        &mut latent,
                    )
                    .context("NemoChonk batch prep_moe")?;
                    if let Some(t) = t0 {
                        p_prep += t.elapsed().as_secs_f64() * 1e3;
                    }
                }
                {
                    let t0 = prof.then(std::time::Instant::now);
                    let (first, rest) = slots.split_first_mut().unwrap();
                    let Layer { mixer, ffn, .. } = &mut first.layers[il];
                    let ffn_ref = ffn.as_ref();
                    let mut mixers: Vec<&mut Mixer<'_>> = Vec::with_capacity(n);
                    mixers.push(mixer);
                    for s in rest.iter_mut() {
                        mixers.push(&mut s.layers[il].mixer);
                    }
                    pipe.enqueue_main_batch(
                        dev_mtx,
                        il,
                        &mut mixers,
                        qkv,
                        l_out,
                        ffn_ref,
                        cfg.top,
                        false,
                    )
                    .context("NemoChonk batch enqueue_main")?;
                    if !overlap {
                        dev_mtx.lock().unwrap().parts[card]
                            .be
                            .sync()
                            .context("NemoChonk batch GPU sync")?;
                    }
                    if let Some(t) = t0 {
                        p_main += t.elapsed().as_secs_f64() * 1e3;
                    }
                }

                let m_ref = slots[0].layers[il].ffn.as_ref().unwrap().moe.as_ref().unwrap();
                let exp_loaded = m_ref.gpu_exps.lock().unwrap().loaded;
                let stream_enabled = batch_stream_on
                    && match explicit_stream {
                        Some((cap, _)) => cap > 0,
                        None => cpu_frac.is_none_or(|f| f < 1.0),
                    };
                let stream_enabled = (stream_enabled || stream_all) && host.is_none()
                    && (m_ref.up.ty != crate::quant::GgmlType::EXL3 || pipe.runs_exl3());
                let use_gpu_hybrid = (exp_loaded > 0 || stream_enabled)
                    && gpu_expert_ty(m_ref.up.ty)
                    && gpu_expert_ty(m_ref.down.ty)
                    && m_ref.up.scale == 1.0
                    && m_ref.down.scale == 1.0;

                let routed_owned: Vec<f32>;
                let mut gpu_combine_norm: Option<bool> = None;
                let t_moe = prof.then(std::time::Instant::now);
                let routed_latent: &[f32] = if use_gpu_hybrid {
                    routes_buf.resize(n * cfg.n_used, (0usize, 0f32));
                    let routes = &mut routes_buf[..n * cfg.n_used];
                    for (dst, row) in routes
                        .chunks_exact_mut(cfg.n_used)
                        .zip(logits.chunks_exact(cfg.n_expert))
                    {
                        route_into(row, &m_ref.bias, &cfg, dst);
                    }
                    // Tokens of different sequences: each counts like a decoded one.
                    if let Some(t) = &lookup { t.lock().unwrap().observe(il, 1, routes); }
                    let mut count = [0usize; 512];
                    let count_slice = &mut count[..cfg.n_expert];
                    for &(e, _) in routes.iter() {
                        count_slice[e] += 1;
                    }
                    let mut resident = [false; 512];
                    let mut on_gpu = [false; 512];
                    let mut res_ids = [None; 512];
                    {
                        let tbl = m_ref.gpu_exps.lock().unwrap();
                        for e in 0..cfg.n_expert {
                            if let Some(gids) = tbl.exps[e] {
                                resident[e] = true;
                                res_ids[e] = Some(gids);
                                if count_slice[e] > 0 {
                                    on_gpu[e] = true;
                                    p_res_exps += 1;
                                }
                            }
                        }
                    }
                    if stream_enabled {
                        let streamed = if stream_all {
                            (0..cfg.n_expert).filter(|&e| count_slice[e] > 0 && !resident[e]).collect()
                        } else {
                            select_batch_gpu_stream_experts(
                            count_slice,
                            &resident[..cfg.n_expert],
                            n_threads,
                            cpu_frac,
                            explicit_stream,
                        )
                        };
                        m_ref.need_ram(streamed.iter().copied(), &cfg);
                        p_stream_exps += streamed.len();
                        for e in streamed {
                            on_gpu[e] = true;
                        }
                    }
                    let mut gpu_slot = [usize::MAX; 512];
                    let mut gpu_jobs: Vec<device::GpuExpertJob<'_>> = Vec::new();
                    let mut cpu_offsets = [0usize; 512];
                    let mut cpu_total = 0usize;
                    for e in 0..cfg.n_expert {
                        let c = count_slice[e];
                        if c == 0 {
                            continue;
                        }
                        if on_gpu[e] {
                            gpu_slot[e] = gpu_jobs.len();
                            let up = m_ref.up.expert_host(e, cfg.n_expert);
                            let down = m_ref.down.expert_host(e, cfg.n_expert);
                            gpu_jobs.push(device::GpuExpertJob {
                                pairs: Vec::with_capacity(c),
                                resident: res_ids[e],
                                up_data: up.data,
                                down_data: down.data,
                            });
                        } else {
                            p_cpu_exps += 1;
                            cpu_offsets[e] = cpu_total;
                            cpu_total += c;
                        }
                    }
                    let mut cpu_order = vec![0usize; cpu_total];
                    let mut cur = cpu_offsets;
                    for (i, &(e, w)) in routes.iter().enumerate() {
                        if on_gpu[e] {
                            gpu_jobs[gpu_slot[e]]
                                .pairs
                                .push((i / cfg.n_used, i % cfg.n_used, w));
                        } else {
                            cpu_order[cur[e]] = i;
                            cur[e] += 1;
                        }
                    }
                    let has_streamed = gpu_jobs.iter().any(|j| j.resident.is_none());
                    cpu_y.resize(n * LAT, 0.0);
                    cpu_y.fill(0.0);
                    inverse_buf.resize(routes.len(), usize::MAX);
                    inverse_buf.fill(usize::MAX);
                    let mut cpu_ms = 0.0f64;
                    let mut run_cpu = || {
                        let tc = prof.then(std::time::Instant::now);
                        if cpu_order.is_empty() {
                            return;
                        }
                        let b = m_ref.cpu_rows(&latent, routes, &cpu_order, &cfg, host.as_deref(), lookup.as_deref(), il, &mut exp_out);
                        let inverse = &mut inverse_buf[..routes.len()];
                        for (j, &i) in cpu_order.iter().enumerate() {
                            inverse[i] = j;
                        }
                        for (t, o) in cpu_y.chunks_exact_mut(LAT).enumerate() {
                            for i in t * cfg.n_used..(t + 1) * cfg.n_used {
                                let j = inverse[i];
                                if j != usize::MAX {
                                    let w = routes[i].1;
                                    for (v, a) in o.iter_mut().zip(&b[j * LAT..]) {
                                        *v += w * a;
                                    }
                                }
                            }
                        }
                        if let Some(t) = tc {
                            cpu_ms = t.elapsed().as_secs_f64() * 1e3;
                        }
                    };
                    let mut gpu_ms = 0.0f64;
                    let mut run_gpu = || -> Result<bool> {
                        if gpu_jobs.is_empty() {
                            return Ok(false);
                        }
                        let tg = prof.then(std::time::Instant::now);
                        let dev = dev_mtx.lock().unwrap();
                        let ok = pipe
                            .run_experts_chunk_async(
                                &dev,
                                il,
                                m_ref.up.ty,
                                m_ref.down.ty,
                                &gpu_jobs,
                                n,
                                cfg.n_expert,
                                cfg.n_used,
                            )
                            .context("NemoChonk batch GPU experts")?;
                        if let Some(t) = tg {
                            gpu_ms = t.elapsed().as_secs_f64() * 1e3;
                        }
                        Ok(ok)
                    };
                    // Resident-only GPU jobs enqueue asynchronously without blocking; only spawn
                    // a helper thread when PCIe H2D streaming (`has_streamed`) runs in parallel.
                    let has_gpu_y = if overlap && has_streamed {
                        std::thread::scope(|s| {
                            let gh = s.spawn(run_gpu);
                            run_cpu();
                            gh.join().expect("GPU batch expert thread")
                        })?
                    } else {
                        let g = run_gpu()?;
                        run_cpu();
                        g
                    };
                    p_moe_cpu += cpu_ms;
                    p_moe_gpu += gpu_ms;
                    gpu_combine_norm = Some(has_gpu_y);
                    &cpu_y[..n * LAT]
                } else {
                    routed_owned = m_ref.run_cpu(
                        &logits,
                        &latent,
                        &cfg,
                        host.as_deref(),
                        il,
                        lookup.as_deref(),
                        &mut exp_out,
                    );
                    &routed_owned
                };
                if let Some(t) = t_moe {
                    p_moe_wall += t.elapsed().as_secs_f64() * 1e3;
                }

                {
                    let tf = prof.then(std::time::Instant::now);
                    let dev = dev_mtx.lock().unwrap();
                    pipe.finish_moe(&dev, il, m_ref, routed_latent, n, gpu_combine_norm)
                        .context("NemoChonk batch finish_moe")?;
                    if let Some(t) = tf {
                        p_finish += t.elapsed().as_secs_f64() * 1e3;
                    }
                }
            } else {
                let (first, rest) = slots.split_first_mut().unwrap();
                let Layer { mixer, ffn, .. } = &mut first.layers[il];
                let ffn_ref = ffn.as_ref();
                let mut mixers: Vec<&mut Mixer<'_>> = Vec::with_capacity(n);
                mixers.push(mixer);
                for s in rest.iter_mut() {
                    mixers.push(&mut s.layers[il].mixer);
                }
                pipe.enqueue_main_batch(
                    dev_mtx,
                    il,
                    &mut mixers,
                    qkv,
                    l_out,
                    ffn_ref,
                    cfg.top,
                    true,
                )
                .context("NemoChonk batch non_moe")?;
            }
        }

        let last_all = {
            let dev = dev_mtx.lock().unwrap();
            pipe.finish_all(&dev, n).context("NemoChonk batch finish_all")?
        };
        drop(pipe_guard);
        let logits_all = rows(&output, &last_all);
        if let Some(t) = t_all {
            static BATCH_COUNT: std::sync::atomic::AtomicUsize =
                std::sync::atomic::AtomicUsize::new(0);
            if BATCH_COUNT.fetch_add(1, Ordering::Relaxed) % 32 == 15 {
                eprintln!(
                    "[nemo-prof batch B={n}] total={:.2}ms prep={:.2} main={:.2} moe_wall={:.2} (cpu={:.2} gpu={:.2} res={p_res_exps} stream={p_stream_exps} cpu_e={p_cpu_exps}) finish={:.2}",
                    t.elapsed().as_secs_f64() * 1e3,
                    p_prep,
                    p_main,
                    p_moe_wall,
                    p_moe_cpu,
                    p_moe_gpu,
                    p_finish,
                );
            }
        }
        let vocab = output.rows;
        Ok(Some(
            logits_all
                .chunks_exact(vocab)
                .map(|r| r.to_vec())
                .collect(),
        ))
    }
    pub fn prefill(&mut self, ids: &[u32]) -> Vec<f32> {
        self.prefill_images(ids, &[])
            .expect("NemoChonk prefill")
    }
    /// Feed prompt tokens with pre-encoded image embedding rows at each `IMAGE` sentinel (works on both GPU and CPU).
    pub fn prefill_images(&mut self, ids: &[u32], images: &[Vec<f32>]) -> Result<Vec<f32>> {
        ensure!(
            ids.iter().filter(|&&id| id == IMAGE).count() == images.len(),
            "image token count mismatch"
        );
        ensure!(
            images.iter().all(|row| row.len() == D),
            "wrong NemoChonk image embedding width (expected {D})"
        );
        if ids.is_empty() {
            return Ok(vec![]);
        }
        let run = |m: &mut Self| -> Result<Vec<f32>> {
            m.settle()?;
            m.toks.extend_from_slice(ids);
            m.forward(ids, images, true)
        };
        let logits = if let Some(pool) = self.pool.clone() {
            pool.install(|| run(self))
        } else {
            run(self)
        };
        if logits.is_err() { self.reset(); }
        logits
    }
    /// Limit simultaneous cold expert pins when the checkpoint exceeds host memory.
    pub fn chunk_size(&self) -> usize {
        if let Some(n) = std::env::var("STRATA_NEMO_CHUNK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0)
        {
            return n;
        }
        let gpu = mat::dev_info();
        if self.host.is_some() && !matches!(gpu, Some(("cuda", ..))) {
            64
        } else if matches!(gpu, Some(("vulkan", ..))) {
            // Vulkan guarantees 65,535 workgroups per axis. L2 normalization
            // dispatches 96 per token and the convolution needs 66 per token.
            512
        } else {
            CHUNK
        }
    }
    /// A chunk of `n` tokens started at `t`: learn from its time where the experts missing from VRAM run best.
    fn tune_split(&self, n: usize, first: bool, t: std::time::Instant) {
        // Nothing to choose with a host cache or an override.
        if self.host.is_some() || explicit_gpu_stream_cfg().is_some() || self.mtp.is_some() || self.cpu_frac.is_some_and(|f| f <= 0. || f >= 1.) { return; }
        let ms = t.elapsed().as_secs_f32() * 1e3;
        let mut tune = self.tune.lock().unwrap();
        if n == 1 { tune.decoded(1, ms); } else if self.cpu_frac.is_none() && 2 * n >= self.chunk_size() { tune.read(first, n, ms); }
    }

    fn forward(&mut self, ids: &[u32], images: &[Vec<f32>], report_prefill: bool) -> Result<Vec<f32>> {
        let mut last = vec![];
        let mut t_chunks = 0;
        let mut features = images.iter();
        let gpu_guard = std::sync::Arc::clone(&self.gpu_guard);
        let shared_slots = std::sync::Arc::strong_count(&gpu_guard) > 1;
        for chunk in ids.chunks(self.chunk_size()) {
            let n = chunk.len();
            let mut emb_flat = vec![0.; n * D];
            for (&id, dst) in chunk.iter().zip(emb_flat.chunks_exact_mut(D)) {
                if id == IMAGE {
                    dst.copy_from_slice(features.next().unwrap());
                } else {
                    self.emb.row_into(id as usize, dst);
                }
            }
            // Serialize one forward chunk across parallel slots so shared transient GPU scratch
            // and `GpuPipe` buffers stay race-free while concurrent requests interleave per chunk
            // during prefill and per token during decode.
            let _slot_lock = shared_slots.then(|| gpu_guard.lock().unwrap());
            self.make_expert_room(n)?;
            // The first chunk of a text costs less than later ones: attention is still short.
            let first = self.toks.len() <= ids.len() && t_chunks == 0;
            t_chunks += 1;
            let t = std::time::Instant::now();
            if let Some(got) = self.forward_gpu_pipe(&emb_flat, n, false, first)? {
                self.tune_split(n, first, t);
                self.place_experts(n)?;
                if report_prefill {
                    crate::term::prefilled(n);
                }
                if let Some(d) = &mut self.mtp {
                    d.history(&emb_flat, &got);
                    last = got[got.len()-D..].to_vec();
                } else {
                    last = got;
                }
                continue;
            }
            let _busy = self.host.as_ref().map(|h| h.busy());
            let mut s = Vec::with_capacity(n * D);
            for &v in &emb_flat {
                s.push([v; 3]);
            }
            for (il, l) in self.layers.iter_mut().enumerate() {
                let moe = l.ffn.as_ref().and_then(|f| f.moe.as_ref());
                // Both schedules need the routed input before the mixer updates the streams.
                let (x, shortcut) = if let Some(m) = moe {
                    let (x, u) = l.res.read.apply_pair(&m.read, &s);
                    let (logits, latent) = m.project_inputs(&u, &self.cfg);
                    (x, Some((m, logits, latent)))
                } else {
                    (l.res.read.apply(&s), None)
                };
                let mut main_branch = || {
                    let gpu = match &mut l.mixer {
                        Mixer::Delta(d) => d.gpu(l.qkv, l.output, &x),
                        Mixer::Attention(a) => a.gpu(l.qkv, l.output, &x, self.cfg.top),
                    };
                    if let Some(y) = gpu {
                        l.res.add(&mut s, &y);
                    } else {
                        let qkv = if chunk.len() == 1 {
                            mat::matvec_many(&l.qkv, &x, 0)
                        } else {
                            let parts = l.qkv.map(|m| rows(&m, &x));
                            let mut all = Vec::new();
                            for t in 0..chunk.len() {
                                for (p, m) in parts.iter().zip(&l.qkv) {
                                    all.extend_from_slice(&p[t * m.rows..][..m.rows]);
                                }
                            }
                            all
                        };
                        let y = match &mut l.mixer {
                            Mixer::Delta(d) => d.run(qkv, &x),
                            Mixer::Attention(a) => a.run(qkv, &x, self.cfg.top),
                        };
                        l.res.add(&mut s, &rows(&l.output, &y));
                    }
                    l.ffn.as_ref().map(|f| {
                        let input = f.res.read.apply(&s);
                        f.gpu(&input).unwrap_or_else(|| {
                            let mut a = rows(&f.up, &input);
                            activate(&mut a);
                            rows(&f.down, &a)
                        })
                    })
                };
                let (shared, routed_latent) = if let Some((m, logits, latent)) = shortcut {
                    let mut experts = || {
                        Some(m.run_cpu(
                            &logits,
                            &latent,
                            &self.cfg,
                            self.host.as_deref(),
                            il,
                            self.lookup.as_deref(),
                            &mut self.expert_out,
                        ))
                    };
                    if self.overlap {
                        let (routed, shared) = rayon::join(experts, main_branch);
                        (shared, routed)
                    } else {
                        (main_branch(), experts())
                    }
                } else {
                    (main_branch(), None)
                };
                let routed = routed_latent.map(|yl| {
                    let m = l.ffn.as_ref().unwrap().moe.as_ref().unwrap();
                    rows(&m.expand, &yl)
                });
                if let (Some(f), Some(y)) = (&l.ffn, shared) {
                    if let Some(z) = routed {
                        f.res.add_sum(&mut s, &y, &z);
                    } else {
                        f.res.add(&mut s, &y);
                    }
                }
            }
            self.place_experts(n)?;
            if report_prefill {
                crate::term::prefilled(n);
            }
            if let Some(d) = &mut self.mtp {
                let hidden = self.head.apply(&s);
                d.history(&emb_flat, &hidden);
                last = hidden[hidden.len()-D..].to_vec();
            } else {
                last = self.head.apply(&s[s.len() - D..]);
            }
        }
        let t_out = nemo_prof_enabled().then(std::time::Instant::now);
        let out = rows(&self.output, &last);
        if let Some(t) = t_out {
            static OUT_COUNT: std::sync::atomic::AtomicUsize =
                std::sync::atomic::AtomicUsize::new(0);
            if ids.len() == 1 && OUT_COUNT.fetch_add(1, Ordering::Relaxed) % 32 == 15 {
                eprintln!(
                    "[nemo-prof n=1] output_head={:.2}ms",
                    t.elapsed().as_secs_f64() * 1e3
                );
            }
        }
        Ok(out)
    }

    fn forward_gpu_pipe(&mut self, emb_flat: &[f32], n: usize, verifying: bool, first: bool) -> Result<Option<Vec<f32>>> {
        let prof = nemo_prof_enabled();
        let t_all = prof.then(std::time::Instant::now);
        let mut p_prep = 0.0f64;
        let mut p_main_delta = 0.0f64;
        let mut p_main_attn = 0.0f64;
        let mut p_moe_wall = 0.0f64;
        let mut p_moe_cpu = 0.0f64;
        let mut p_moe_gpu = 0.0f64;
        let mut p_finish = 0.0f64;
        let mut p_non_moe = 0.0f64;
        let mut p_gpu_hits = 0usize;
        let mut p_cpu_misses = 0usize;
        let _busy = self.host.as_ref().map(|h| h.busy());
        let (Some(pipe_mtx), Some(dev_mtx)) = (self.pipe.as_ref(), crate::deepseek::mat::dev::get()) else {
            return Ok(None);
        };
        let mut pipe_guard = pipe_mtx.lock().unwrap();
        let pipe: &mut device::GpuPipe = &mut *pipe_guard;
        {
            let dev = dev_mtx.lock().unwrap();
            if !self
                .layers
                .iter()
                .enumerate()
                .all(|(il, l)| pipe.layer_eligible(&dev, il, l, n, self.cfg.top))
            {
                return Ok(None);
            }
            if pipe.ensure(&dev, n, self.cfg.n_expert).is_err() {
                return Ok(None);
            }
            if pipe.init_streams(&dev, emb_flat, n).is_err() {
                return Ok(None);
            }
        }
        let share = self.tune.lock().unwrap().share(self.cpu_frac, first);
        let stream_decode = n == 1 && self.host.is_none() && self.tune.lock().unwrap().streams(self.cpu_frac, false);
        let out_of_order_env = std::env::var("STRATA_NEMO_OOO").ok();
        let out_of_order_decode = self.overlap && out_of_order_env.as_deref() == Some("1");
        let out_of_order_prefill = self.overlap && out_of_order_env.as_deref() != Some("0");
        let mut logits = Vec::new();
        let mut latent = Vec::new();
        let mut cpu_y = Vec::new();
        let mut routes_buf: Vec<(usize, f32)> = Vec::new();
        let mut inverse_buf: Vec<usize> = Vec::new();
        let mut prev_card = pipe.first_card();
        for (il, l) in self.layers.iter_mut().enumerate() {
            let card = pipe.card_of(il);
            if card != prev_card {
                let dev = dev_mtx.lock().unwrap();
                pipe.transfer_streams(&dev, prev_card, card, n)
                    .context("NemoChonk multi-GPU stream transfer")?;
                prev_card = card;
            }
            let has_moe = l.ffn.as_ref().and_then(|f| f.moe.as_ref()).is_some();
            if has_moe {
                let explicit_stream = explicit_gpu_stream_cfg();
                let stream_enabled = match explicit_stream {
                    Some((cap, _)) => cap > 0,
                    None => self.cpu_frac.is_none_or(|f| f < 1.0),
                };
                // Streaming an expert reads it from the mapping, past the host cache; and few rows do not pay for a copy.
                let exl3 = l.ffn.as_ref().unwrap().moe.as_ref().unwrap().up.ty == crate::quant::GgmlType::EXL3;
                let stream_enabled = stream_enabled && self.host.is_none() && n >= 32 && (!exl3 || pipe.runs_exl3());
                let exp_loaded = l.ffn.as_ref().unwrap().moe.as_ref().unwrap().gpu_exps.lock().unwrap().loaded;
                let use_hybrid_chunk = n >= 2 && {
                    let m = l.ffn.as_ref().unwrap().moe.as_ref().unwrap();
                    gpu_expert_ty(m.up.ty)
                        && gpu_expert_ty(m.down.ty)
                        && m.up.scale == 1.0
                        && m.down.scale == 1.0
                        && (exp_loaded > 0 || stream_enabled)
                };
                let use_hybrid_decode = n == 1 && exp_loaded > 0;
                // Staged attention during prefill (n >= 32) runs heavy GPU indexer + Turbo4
                // kernels; overlap it with CPU experts by default. Decode stays opt-in.
                let defer_main = ((out_of_order_prefill && use_hybrid_chunk && n >= 32)
                    || (out_of_order_decode && use_hybrid_decode))
                    && matches!(&l.mixer, Mixer::Attention(a) if a.staged(n, self.cfg.top));
                let is_attn_layer = matches!(&l.mixer, Mixer::Attention(_));
                let is_attn = {
                    let t0 = prof.then(std::time::Instant::now);
                    let dev = dev_mtx.lock().unwrap();
                    let m = l.ffn.as_ref().unwrap().moe.as_ref().unwrap();
                    let overlap_delta = if !defer_main && self.overlap {
                        if let Mixer::Delta(d) = &mut l.mixer {
                            Some((d, l.qkv, l.output, l.ffn.as_ref()))
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    let ran_main = pipe
                        .prep_moe_into(
                            &dev,
                            il,
                            m,
                            n,
                            self.cfg.n_expert,
                            overlap_delta,
                            &mut logits,
                            &mut latent,
                        )
                        .context("NemoChonk GPU prep_moe")?;
                    drop(dev);
                    if let Some(t) = t0 {
                        p_prep += t.elapsed().as_secs_f64() * 1e3;
                    }
                    let t1 = prof.then(std::time::Instant::now);
                    let is_attn = !defer_main
                        && !ran_main
                        && pipe
                            .enqueue_main(
                                dev_mtx,
                                il,
                                &mut l.mixer,
                                l.qkv,
                                l.output,
                                l.ffn.as_ref(),
                                n,
                                self.cfg.top,
                                false,
                            )
                            .context("NemoChonk GPU enqueue_main")?;
                    if !self.overlap {
                        dev_mtx.lock().unwrap().parts[card]
                            .be
                            .sync()
                            .context("NemoChonk GPU sync")?;
                    }
                    if let Some(t) = t1 {
                        let ms = t.elapsed().as_secs_f64() * 1e3;
                        if is_attn_layer {
                            p_main_attn += ms;
                        } else {
                            p_main_delta += ms;
                        }
                    }
                    is_attn
                };
                let mut attn_done = false;
                let mut gpu_combine_norm: Option<bool> = None;
                let routed_owned: Vec<f32>;
                let t_moe = prof.then(std::time::Instant::now);
                let m = l.ffn.as_ref().unwrap().moe.as_ref().unwrap();
                let exl_mode = self
                    .mtp
                    .as_ref()
                    .and_then(|d| d.cards.get(card))
                    .and_then(Option::as_ref)
                    .map_or(mtp_cuda::VerifyMode::Off, |a| a.verify_mode());
                let max_pairs = self
                    .mtp
                    .as_ref()
                    .and_then(|d| d.cards.get(card))
                    .and_then(Option::as_ref)
                    .map_or(0, |a| a.max_pairs());
                let verify_exl = (verifying || self.mtp.is_some())
                    && n >= 2
                    && exl_mode != mtp_cuda::VerifyMode::Off
                    && n * self.cfg.n_used <= max_pairs
                    && m.up.ty == crate::quant::GgmlType::EXL3
                    && m.down.ty == m.up.ty
                    && m.up.scale == 1.0
                    && m.down.scale == 1.0;
                if use_hybrid_chunk || verify_exl {
                    routes_buf.resize(n * self.cfg.n_used, (0usize, 0f32));
                    routes_buf
                        .par_chunks_exact_mut(self.cfg.n_used)
                        .zip(logits.par_chunks_exact(self.cfg.n_expert))
                        .with_min_len(8)
                        .for_each(|(dst, row)| route_into(row, &m.bias, &self.cfg, dst));
                }
                let routed_latent: &[f32] = if verify_exl {
                    let routes = &routes_buf[..n * self.cfg.n_used];
                    let mut count = [0usize; 512];
                    let count_slice = &mut count[..self.cfg.n_expert];
                    for &(e, _) in routes {
                        count_slice[e] += 1;
                    }
                    let mut active: Vec<(usize, usize)> = count_slice
                        .iter()
                        .enumerate()
                        .filter_map(|(e, &c)| (c > 0).then_some((e, c)))
                        .collect();
                    active.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
                    let gpu_n = if exl_mode == mtp_cuda::VerifyMode::All {
                        active.len()
                    } else {
                        let cpu_f = self.cpu_frac.unwrap_or(0.62);
                        (((1.0 - cpu_f) * active.len() as f64).round() as usize)
                            .min(active.len())
                    };
                    let mut on_gpu = [false; 512];
                    for &(e, _) in &active[..gpu_n] {
                        on_gpu[e] = true;
                    }
                    let mut gpu_routes: Vec<(usize, usize, f32)> = Vec::new();
                    let mut cpu_order: Vec<usize> = Vec::new();
                    for (i, &(e, w)) in routes.iter().enumerate() {
                        if on_gpu[e] {
                            gpu_routes.push((i / self.cfg.n_used, e, w));
                        } else {
                            cpu_order.push(i);
                        }
                    }
                    cpu_order.sort_unstable_by_key(|&i| routes[i].0);
                    let (host, lookup) = (self.host.as_deref(), self.lookup.as_deref());
                    if !gpu_routes.is_empty() && let Some(t) = lookup { t.lock().unwrap().observe(il, n, routes); }
                    let cfg_ref = &self.cfg;
                    let m_ref = l.ffn.as_ref().unwrap().moe.as_ref().unwrap();
                    let accel = self
                        .mtp
                        .as_mut()
                        .and_then(|d| d.cards.get_mut(card))
                        .and_then(Option::as_mut)
                        .unwrap();
                    if gpu_routes.is_empty() {
                        routed_owned = m_ref.run_cpu(
                            &logits,
                            &latent,
                            cfg_ref,
                            self.host.as_deref(),
                            il,
                            self.lookup.as_deref(),
                            &mut self.expert_out,
                        );
                        &routed_owned
                    } else if cpu_order.is_empty() {
                        let ok = {
                            let dev = dev_mtx.lock().unwrap();
                            let (io, _) = pipe
                                .moe_verify_bufs(&dev, card, 0)
                                .context("NemoChonk GPU moe_verify_bufs")?;
                            accel.verify(
                                &*dev.parts[card].be,
                                m_ref,
                                io,
                                io,
                                n,
                                &gpu_routes,
                                cfg_ref,
                            )
                        };
                        if ok {
                            p_gpu_hits += gpu_routes.len();
                            gpu_combine_norm = Some(false);
                            &[]
                        } else {
                            routed_owned = m_ref.run_cpu(
                                &logits,
                                &latent,
                                cfg_ref,
                                self.host.as_deref(),
                                il,
                                self.lookup.as_deref(),
                                &mut self.expert_out,
                            );
                            &routed_owned
                        }
                    } else {
                        let (io_buf, out_buf) = {
                            let dev = dev_mtx.lock().unwrap();
                            pipe.moe_verify_bufs(&dev, card, n * LAT)
                                .context("NemoChonk GPU moe_verify_bufs")?
                        };
                        let exp_out = &mut self.expert_out;
                        cpu_y.resize(n * LAT, 0.0);
                        cpu_y.fill(0.0);
                        inverse_buf.resize(routes.len(), usize::MAX);
                        inverse_buf.fill(usize::MAX);
                        let mut run_gpu_verify = || -> (bool, f64) {
                            let t0 = prof.then(std::time::Instant::now);
                            let dev = dev_mtx.lock().unwrap();
                            let ok = accel.verify(
                                &*dev.parts[card].be,
                                m_ref,
                                io_buf,
                                out_buf,
                                n,
                                &gpu_routes,
                                cfg_ref,
                            );
                            let ms = t0.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
                            (ok, ms)
                        };
                        let mut run_cpu_verify = || -> f64 {
                            let t0 = prof.then(std::time::Instant::now);
                            let b = m_ref.cpu_rows(&latent, routes, &cpu_order, cfg_ref, host, lookup, il, exp_out);
                            let inverse = &mut inverse_buf[..routes.len()];
                            for (j, &i) in cpu_order.iter().enumerate() {
                                inverse[i] = j;
                            }
                            cpu_y
                                .par_chunks_exact_mut(LAT)
                                .enumerate()
                                .with_min_len(4)
                                .for_each(|(t, o)| {
                                    for i in t * cfg_ref.n_used..(t + 1) * cfg_ref.n_used {
                                        let j = inverse[i];
                                        if j != usize::MAX {
                                            let w = routes[i].1;
                                            for (v, a) in o.iter_mut().zip(&b[j * LAT..]) {
                                                *v += w * a;
                                            }
                                        }
                                    }
                                });
                            t0.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3)
                        };
                        let ((ok, gms), cms) = if self.overlap {
                            std::thread::scope(|s| {
                                let gh = s.spawn(run_gpu_verify);
                                let cms = run_cpu_verify();
                                (gh.join().expect("GPU EXL3 verify thread"), cms)
                            })
                        } else {
                            let g = run_gpu_verify();
                            let cms = run_cpu_verify();
                            (g, cms)
                        };
                        p_moe_gpu += gms;
                        p_moe_cpu += cms;
                        if ok {
                            p_gpu_hits += gpu_routes.len();
                            p_cpu_misses += cpu_order.len();
                            gpu_combine_norm = Some(true);
                            &cpu_y[..n * LAT]
                        } else {
                            routed_owned = m_ref.run_cpu(
                                &logits,
                                &latent,
                                cfg_ref,
                                self.host.as_deref(),
                                il,
                                self.lookup.as_deref(),
                                &mut self.expert_out,
                            );
                            &routed_owned
                        }
                    }
                } else if use_hybrid_chunk {
                    let routes = &mut routes_buf[..n * self.cfg.n_used];
                    let mut count = [0usize; 512];
                    let count_slice = &mut count[..self.cfg.n_expert];
                    for &(e, _) in routes.iter() {
                        count_slice[e] += 1;
                    }
                    let (host, lookup) = (self.host.as_deref(), self.lookup.as_deref());
                    if let Some(t) = lookup { t.lock().unwrap().observe(il, n, routes); }
                    // Partition active experts: resident VRAM experts + selected streamed experts -> GPU.
                    // On deferred attention layers, GPU is already running staged attention + zero-copy
                    // resident experts, so skip PCIe-streamed experts to keep CPU and GPU balanced, unless the CPU is
                    // to get none.
                    let mut resident = [false; 512];
                    let mut on_gpu = [false; 512];
                    let mut res_ids = [None; 512];
                    {
                        let tbl = m.gpu_exps.lock().unwrap();
                        for e in 0..self.cfg.n_expert {
                            if let Some(ids) = tbl.exps[e] {
                                resident[e] = true;
                                res_ids[e] = Some(ids);
                                if count_slice[e] > 0 {
                                    on_gpu[e] = true;
                                }
                            }
                        }
                    }
                    if stream_enabled && (!defer_main || share <= 0.0) {
                        let picked = select_gpu_stream_experts(
                            count_slice,
                            &resident[..self.cfg.n_expert],
                            Some(share),
                            explicit_stream,
                        );
                        m.need_ram(picked.iter().copied(), &self.cfg);
                        for e in picked { on_gpu[e] = true; }
                    }
                    // Build GPU job list and CPU O(N) counting-sorted order.
                    let mut gpu_slot = [usize::MAX; 512];
                    let mut gpu_jobs: Vec<device::GpuExpertJob<'_>> = Vec::new();
                    let mut cpu_offsets = [0usize; 512];
                    let mut cpu_total = 0usize;
                    for e in 0..self.cfg.n_expert {
                        let c = count_slice[e];
                        if c == 0 {
                            continue;
                        }
                        if on_gpu[e] {
                            gpu_slot[e] = gpu_jobs.len();
                            let up = m.up.expert_host(e, self.cfg.n_expert);
                            let down = m.down.expert_host(e, self.cfg.n_expert);
                            gpu_jobs.push(device::GpuExpertJob {
                                pairs: Vec::with_capacity(c),
                                resident: res_ids[e],
                                up_data: up.data,
                                down_data: down.data,
                            });
                        } else {
                            cpu_offsets[e] = cpu_total;
                            cpu_total += c;
                        }
                    }
                    let mut cpu_order = vec![0usize; cpu_total];
                    let mut cur = cpu_offsets;
                    for (i, &(e, w)) in routes.iter().enumerate() {
                        if on_gpu[e] {
                            gpu_jobs[gpu_slot[e]].pairs.push((
                                i / self.cfg.n_used,
                                i % self.cfg.n_used,
                                w,
                            ));
                        } else {
                            cpu_order[cur[e]] = i;
                            cur[e] += 1;
                        }
                    }
                    let mixer = &mut l.mixer;
                    let ffn = l.ffn.as_ref();
                    let m_ref = ffn.unwrap().moe.as_ref().unwrap();
                    let cfg_ref = &self.cfg;
                    let exp_out = &mut self.expert_out;
                    let overlap = self.overlap;
                    cpu_y.resize(n * LAT, 0.0);
                    cpu_y.fill(0.0);
                    inverse_buf.resize(routes.len(), usize::MAX);
                    inverse_buf.fill(usize::MAX);
                    let mut run_cpu_part = || {
                        if cpu_order.is_empty() {
                            return;
                        }
                        let b = m_ref.cpu_rows(&latent, routes, &cpu_order, cfg_ref, host, lookup, il, exp_out);
                        let inverse = &mut inverse_buf[..routes.len()];
                        for (j, &i) in cpu_order.iter().enumerate() {
                            inverse[i] = j;
                        }
                        cpu_y
                            .par_chunks_exact_mut(LAT)
                            .enumerate()
                            .with_min_len(4)
                            .for_each(|(t, o)| {
                                for i in t * cfg_ref.n_used..(t + 1) * cfg_ref.n_used {
                                    let j = inverse[i];
                                    if j != usize::MAX {
                                        let w = routes[i].1;
                                        for (v, a) in o.iter_mut().zip(&b[j * LAT..]) {
                                            *v += w * a;
                                        }
                                    }
                                }
                            });
                    };
                    let gpu_pairs: usize = gpu_jobs.iter().map(|j| j.pairs.len()).sum();
                    p_gpu_hits += gpu_pairs;
                    p_cpu_misses += cpu_order.len();
                    let mut run_gpu_part = || -> Result<(bool, f64)> {
                        let t0 = prof.then(std::time::Instant::now);
                        let is_attn = is_attn
                            || (defer_main
                                && pipe
                                    .enqueue_main(
                                        dev_mtx,
                                        il,
                                        mixer,
                                        l.qkv,
                                        l.output,
                                        ffn,
                                        n,
                                        cfg_ref.top,
                                        false,
                                    )
                                    .context("NemoChonk staged attention")?);
                        let dev = dev_mtx.lock().unwrap();
                        if is_attn && let Mixer::Attention(a) = mixer {
                            a.finish_kvi(&*dev.parts[card].be, pipe.kvi_buf(il), n)
                                .context("NemoChonk GPU finish_attn_kvi")?;
                        }
                        let has_gpu_y = pipe
                            .run_experts_chunk_async(
                                &dev,
                                il,
                                m_ref.up.ty,
                                m_ref.down.ty,
                                &gpu_jobs,
                                n,
                                cfg_ref.n_expert,
                                cfg_ref.n_used,
                            )
                            .context("NemoChonk GPU run_experts_chunk_async")?;
                        let ms = t0.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
                        Ok((has_gpu_y, ms))
                    };
                    let ((has_gpu_y, gms), cms) =
                        if overlap && (defer_main || !gpu_jobs.is_empty()) {
                            std::thread::scope(|s| -> Result<_> {
                                let gh = s.spawn(run_gpu_part);
                                let tc = prof.then(std::time::Instant::now);
                                run_cpu_part();
                                let cms = tc.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
                                Ok((gh.join().expect("GPU expert thread")?, cms))
                            })?
                        } else {
                            let gy = run_gpu_part()?;
                            let tc = prof.then(std::time::Instant::now);
                            run_cpu_part();
                            let cms = tc.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
                            (gy, cms)
                        };
                    p_moe_cpu += cms;
                    p_moe_gpu += gms;
                    attn_done = true;
                    gpu_combine_norm = Some(has_gpu_y);
                    &cpu_y[..n * LAT]
                } else if use_hybrid_decode {
                    let mixer = &mut l.mixer;
                    let ffn = l.ffn.as_ref();
                    let m_ref = ffn.unwrap().moe.as_ref().unwrap();
                    let cfg_ref = &self.cfg;
                    let mut routes = vec![(0usize, 0f32); cfg_ref.n_used];
                    route_into(&logits, &m_ref.bias, cfg_ref, &mut routes);
                    let (host, lookup) = (self.host.as_deref(), self.lookup.as_deref());
                    if let Some(t) = lookup { t.lock().unwrap().observe(il, 1, &routes); }
                    let mut gpu_ids = Vec::new();
                    let mut cpu_slots = Vec::new();
                    {
                        let tbl = m_ref.gpu_exps.lock().unwrap();
                        for (j, &(e, w)) in routes.iter().enumerate() {
                            match tbl.exps[e] {
                                Some((up, down)) => gpu_ids.push((device::DecodeExpert::Slot(up, down), w)),
                                None => cpu_slots.push(j),
                            }
                        }
                    }
                    p_gpu_hits += gpu_ids.len();
                    p_cpu_misses += cpu_slots.len();
                    if stream_decode {
                        m_ref.need_ram(cpu_slots.iter().map(|&j| routes[j].0), cfg_ref);
                        gpu_ids.extend(cpu_slots.drain(..).map(|j| {
                            let (e, w) = routes[j];
                            (device::DecodeExpert::Copy(m_ref.up.expert_host(e, cfg_ref.n_expert), m_ref.down.expert_host(e, cfg_ref.n_expert)), w)
                        }));
                    }
                    let exp_out = &mut self.expert_out;
                    let mut run_cpu_dec = || -> (Vec<f32>, f64) {
                        let t0 = prof.then(std::time::Instant::now);
                        let mut y = vec![0.; LAT];
                        if !cpu_slots.is_empty() {
                            let b = m_ref.cpu_rows(&latent, &routes, &cpu_slots, cfg_ref, host, lookup, il, exp_out);
                            for (&j, row) in cpu_slots.iter().zip(b.chunks_exact(LAT)) {
                                for (v, &a) in y.iter_mut().zip(row) {
                                    *v += routes[j].1 * a;
                                }
                            }
                        }
                        (y, t0.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3))
                    };
                    let mut run_gpu_dec = || -> Result<f64> {
                        let t0 = prof.then(std::time::Instant::now);
                        let is_attn = is_attn
                            || (defer_main
                                && pipe
                                    .enqueue_main(
                                        dev_mtx,
                                        il,
                                        mixer,
                                        l.qkv,
                                        l.output,
                                        ffn,
                                        n,
                                        cfg_ref.top,
                                        false,
                                    )
                                    .context("NemoChonk staged attention")?);
                        let dev = dev_mtx.lock().unwrap();
                        if is_attn && let Mixer::Attention(a) = mixer {
                            a.finish_kvi(&*dev.parts[card].be, pipe.kvi_buf(il), n)
                                .context("NemoChonk GPU finish_attn_kvi")?;
                        }
                        pipe.launch_experts_decode(&dev, il, &gpu_ids, cfg_ref.n_expert)
                            .context("NemoChonk GPU launch_experts_decode")?;
                        Ok(t0.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3))
                    };
                    // Queueing takes the GPU experts no CPU time to speak of. Staged attention does, so it runs beside
                    // the CPU experts.
                    let ((cpu_out, cms), gms) = if self.overlap && defer_main && !cpu_slots.is_empty() {
                        let (co, go) = rayon::join(&mut run_cpu_dec, run_gpu_dec);
                        (co, go?)
                    } else {
                        let go = run_gpu_dec()?;
                        (run_cpu_dec(), go)
                    };
                    p_moe_cpu += cms;
                    p_moe_gpu += gms;
                    attn_done = true;
                    gpu_combine_norm = Some(!gpu_ids.is_empty());
                    routed_owned = cpu_out;
                    &routed_owned
                } else {
                    let m = l.ffn.as_ref().unwrap().moe.as_ref().unwrap();
                    routed_owned = m.run_cpu(
                        &logits,
                        &latent,
                        &self.cfg,
                        self.host.as_deref(),
                        il,
                        self.lookup.as_deref(),
                        &mut self.expert_out,
                    );
                    &routed_owned
                };
                if let Some(t) = t_moe {
                    p_moe_wall += t.elapsed().as_secs_f64() * 1e3;
                }
                {
                    let tf = prof.then(std::time::Instant::now);
                    let dev = dev_mtx.lock().unwrap();
                    if is_attn && !attn_done {
                        pipe.finish_attn_kvi(&dev, il, l, n)
                            .context("NemoChonk GPU finish_attn_kvi")?;
                    }
                    let m = l.ffn.as_ref().unwrap().moe.as_ref().unwrap();
                    pipe.finish_moe(&dev, il, m, &routed_latent, n, gpu_combine_norm)
                        .context("NemoChonk GPU finish_moe")?;
                    if let Some(t) = tf {
                        p_finish += t.elapsed().as_secs_f64() * 1e3;
                    }
                }
            } else {
                let tn = prof.then(std::time::Instant::now);
                let is_attn = pipe
                    .enqueue_main(
                        dev_mtx,
                        il,
                        &mut l.mixer,
                        l.qkv,
                        l.output,
                        l.ffn.as_ref(),
                        n,
                        self.cfg.top,
                        true,
                    )
                    .context("NemoChonk GPU non_moe")?;
                if is_attn {
                    let dev = dev_mtx.lock().unwrap();
                    pipe.finish_attn_kvi(&dev, il, l, n)
                        .context("NemoChonk GPU finish_attn_kvi")?;
                }
                if let Some(t) = tn {
                    p_non_moe += t.elapsed().as_secs_f64() * 1e3;
                }
            }
        }
        let dev = dev_mtx.lock().unwrap();
        let last = if self.mtp.is_some() {
            pipe.finish_all(&dev, n)
        } else {
            pipe.finish_last(&dev, n)
        }.context("NemoChonk GPU head")?;
        if let Some(t) = t_all {
            static DEC_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let show = n > 1 || DEC_COUNT.fetch_add(1, Ordering::Relaxed) % 32 == 15;
            if show {
                let tot = t.elapsed().as_secs_f64() * 1e3;
                eprintln!(
                    "[nemo-prof n={n}] total={tot:.2}ms prep={p_prep:.2} delta={p_main_delta:.2} attn={p_main_attn:.2} moe_wall={p_moe_wall:.2} (cpu={p_moe_cpu:.2} gpu={p_moe_gpu:.2}) finish={p_finish:.2} non_moe={p_non_moe:.2} gpu_hits={p_gpu_hits} cpu_miss={p_cpu_misses}"
                );
            }
        }
        Ok(Some(last))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delta_decays_once_then_applies_three_ordered_updates() {
        let mut state = vec![2.; K * V];
        let mut key = [0.; K];
        key[0] = 1.;
        delta(&mut state, 0.5, 0.5, &key, &[5.; V]);
        delta(&mut state, 1., 0.25, &key, &[7.; V]);
        key.swap(0, 1);
        delta(&mut state, 1., 1., &key, &[-2.; V]);
        assert_eq!(&state[..V], &[4.; V]);
        assert_eq!(&state[V..2 * V], &[-2.; V]);
        assert!(state[2 * V..].iter().all(|&x| x == 1.));
    }

    #[test]
    fn residual_reads_all_streams_before_writing() {
        let r = Residual {
            read: Read {
                w: vec![0.; 3],
                norm: vec![],
            },
            mix: vec![0., 1., 0., 0., 0., 1., 1., 0., 0.],
            write: vec![1., 0., -1.],
        };
        let mut s = [[1., 2., 3.], [4., 5., 6.]];
        r.add(&mut s, &[2., -3.]);
        assert_eq!(s, [[4., 3., -1.], [2., 6., 7.]]);
    }

    #[test]
    fn batched_streams_match_individual_tokens() {
        let r = Residual {
            read: Read {
                w: vec![0.2, 0.3, 0.5],
                norm: vec![1.2; D],
            },
            mix: vec![0., 1., 0., 0., 0., 1., 1., 0., 0.],
            write: vec![1., 0.5, -1.],
        };
        let mut batch: Vec<_> = (0..19 * D)
            .map(|i| [(i % 17) as f32, (i % 37) as f32, -1.])
            .collect();
        let mut tokens = batch.clone();
        let y = r.read.apply(&batch);
        r.add(&mut batch, &y);
        for (s, want) in tokens.chunks_mut(D).zip(y.chunks(D)) {
            let x = r.read.apply(s);
            assert_eq!(x, want);
            r.add(s, &x);
        }
        assert_eq!(batch, tokens);
    }

    #[test]
    fn router_bias_selects_but_does_not_weight() {
        let mut cfg = Config {
            n_layer: 1,
            n_ctx: 1,
            n_expert: 3,
            n_used: 2,
            scale: 3.,
            logit_bias: false,
            top: 2,
        };
        let l = [0., 3f32.ln(), -3f32.ln()];
        let b = [0., 0., 0.6];
        let r = route(&l, &b, &cfg);
        assert_eq!([r[0].0, r[1].0], [2, 1]);
        assert!((r[0].1 - 0.75).abs() < 1e-6 && (r[1].1 - 2.25).abs() < 1e-6);
        cfg.logit_bias = true;
        assert_eq!(route(&l, &b, &cfg)[1].0, 0);
    }

    #[test]
    fn router_fills_all_slots_even_with_invalid_scores() {
        let mut cfg = Config {
            n_layer: 1,
            n_ctx: 1,
            n_expert: 512,
            n_used: 8,
            scale: 3.,
            logit_bias: true,
            top: 2,
        };
        let bias = [0.; 512];
        for mode in [true, false] {
            cfg.logit_bias = mode;
            for invalid in [f32::NEG_INFINITY, -f32::NAN, f32::NAN] {
                let mut logits = [invalid; 512];
                let mut dst = [(usize::MAX, 0.); 8];
                route_into(&logits, &bias, &cfg, &mut dst);
                for (i, &(id, w)) in dst.iter().enumerate() {
                    assert_eq!((id, w), (i, 3. / 8.));
                }
                logits[511] = 1.;
                route_into(&logits, &bias, &cfg, &mut dst);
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
    fn attention_is_causal_and_indexer_only_sees_prefix() {
        use crate::quant::GgmlType;
        let buf = vec![0u8; 4 * D * 4 * K];
        let mat = |rows| Mat {
            data: &buf[..4 * D * rows],
            ty: GgmlType::F32,
            cols: D,
            rows,
            scale: 1.,
            cpu: false,
            gpu: None,
            expert_stride: 0,
            nvfp4_scale_off: None,
        };
        let mut a = Attention {
            prefix: None,
            ik: mat(K),
            iq: mat(4 * K),
            proj: mat(4),
            kn: vec![1.; K],
            kb: vec![0.; K],
            qn: vec![1.; D],
            qb: vec![0.; D],
            index: vec![],
            keys: kv::Cache::Half(vec![]),
            values: kv::Cache::Half(vec![]),
        };
        let mut z = vec![0.; 3 * 4608];
        for (i, p) in z.chunks_exact_mut(4608).enumerate() {
            p[4352..].fill(i as f32 * 2.);
        }
        let y = a.run(z, &vec![0.; 3 * D], 2);
        // All indexer scores tie: the first two positions are retained.
        assert_eq!([y[0], y[4096], y[8192]], [0., 1., 1.]);
    }

    #[test]
    fn gpu_stream_selection_respects_cpu_frac_and_overrides() {
        // Non-resident counts: e1=40, e2=30, e3=20, e4=10 (total=100); e0=50 is resident; e5=0 unused.
        let count = [50, 40, 30, 20, 10, 0];
        let resident = [true, false, false, false, false, false];
        // cpu_frac = 1.0 -> all misses on CPU (0 streamed).
        assert!(select_gpu_stream_experts(&count, &resident, Some(1.0), None).is_empty());
        // cpu_frac = 0.0 -> all active non-resident experts streamed to GPU.
        assert_eq!(
            select_gpu_stream_experts(&count, &resident, Some(0.0), None),
            vec![1, 2, 3, 4]
        );
        // cpu_frac = 0.6 -> target 40 GPU pairs -> heaviest expert e1 (40).
        assert_eq!(
            select_gpu_stream_experts(&count, &resident, Some(0.6), None),
            vec![1]
        );
        // cpu_frac = 0.3 -> target 70 GPU pairs -> e1 (40) + e2 (30).
        assert_eq!(
            select_gpu_stream_experts(&count, &resident, Some(0.3), None),
            vec![1, 2]
        );
        // Default (None / auto): >= 36 tokens -> only e1 (40).
        assert_eq!(
            select_gpu_stream_experts(&count, &resident, None, None),
            vec![1]
        );
        // Explicit override wins over cpu_frac.
        assert_eq!(
            select_gpu_stream_experts(&count, &resident, Some(1.0), Some((2, 20))),
            vec![1, 2]
        );
        assert!(select_gpu_stream_experts(&count, &resident, Some(0.0), Some((0, 1))).is_empty());
    }

    #[test]
    #[ignore = "set STRATA_NEMO_MODEL to the first Nano shard"]
    fn checkpoint_tokenizer() -> Result<()> {
        let path = std::env::var("STRATA_NEMO_MODEL")?;
        let g = Gguf::head(path.as_ref())?;
        let tok = crate::tokenizer::Tokenizer::from_gguf(&g)?;
        let ids = tok.encode_special("[INST]1234567[/INST]", true)?;
        assert_eq!(ids[..2], [1, 3]);
        assert_eq!(ids.last(), Some(&4));
        let mut digits = vec![];
        for s in ["1", "234", "567"] {
            digits.extend(tok.encode(s)?);
        }
        assert_eq!(&ids[2..ids.len() - 1], digits);
        assert_eq!(tok.decode(&ids[2..ids.len() - 1])?, "1234567");
        Ok(())
    }

    #[test]
    #[ignore = "set STRATA_NEMO_MODEL to a complete two-shard Nano checkpoint"]
    fn checkpoint_overlap_matches_serial() -> Result<()> {
        let path = std::env::var("STRATA_NEMO_MODEL")?;
        let g = Gguf::open(path.as_ref())?;
        let mut m = Model::new(&g)?;
        let mut run = |overlap| {
            m.reset();
            m.overlap = overlap;
            (m.prefill(&[1, 3, 2000]), m.step(42))
        };
        let parallel = run(true);
        let serial = run(false);
        for (a, b) in [(parallel.0, serial.0), (parallel.1, serial.1)] {
            assert!(!a.is_empty() && a.len() == b.len());
            assert!(a.iter().zip(b).all(|(&x, y)| x.is_finite() && x == y));
        }
        Ok(())
    }

    #[test]
    #[ignore = "set STRATA_NEMO_MODEL to a complete two-shard Nano checkpoint"]
    fn checkpoint_prefill_matches_steps() -> Result<()> {
        let path = std::env::var("STRATA_NEMO_MODEL")?;
        let g = Gguf::open(path.as_ref())?;
        let mut m = Model::new(&g)?;
        let ids = [1, 3, 2000];
        let batch = m.prefill(&ids);
        m.reset();
        let mut single = vec![];
        for id in ids {
            single = m.step(id);
        }
        assert!(batch.iter().chain(&single).all(|x| x.is_finite()));
        assert_eq!(ops::argmax(&batch), ops::argmax(&single));
        let err = batch
            .iter()
            .zip(single)
            .map(|(x, y)| (x - y).abs())
            .fold(0., f32::max);
        assert!(err < 0.05, "max logit difference {err}");
        Ok(())
    }

    #[test]
    fn slots_fit_after_everything_else() {
        assert_eq!(slots_in(1000, 400, 100), 6);
        assert_eq!(slots_in(300, 400, 100), 0);
        assert_eq!(slots_in(300, 400, 0), usize::MAX); // a card without recurrent layers limits nothing
    }

    /// Batched decode on the real weights: a sequence must not depend on what it shares the batch with, and must stay
    /// as close to its own steps as the same tokens read as one prompt do (other kernels, other rounding). With
    /// `STRATA_DS_DEVICES=0,0` (one GPU opened twice) and `STRATA_DS_GPU_FRACTION=0.38` the layers are split and the
    /// streams cross between the two parts.
    #[test]
    #[ignore = "set STRATA_NEMO_GGUF, STRATA_DS_GPU=1, STRATA_DS_BACKEND=cuda and STRATA_NEMO_GPU_EXPS=0"]
    fn checkpoint_step_batch_matches_solo() -> Result<()> {
        let g = Gguf::open(std::env::var("STRATA_NEMO_GGUF")?.as_ref())?;
        let tok = crate::tokenizer::Tokenizer::from_gguf(&g)?;
        let mut a = Model::new(&g)?;
        assert!(a.layers_off_card().is_empty(), "the weights do not fit: the batched path would not run");
        assert_eq!(a.fit_slots(2), 2);
        let mut b = a.new_slot();
        let texts = ["The lighthouse keeper climbed the stairs every evening and lit the lamp before the ships",
            "A hash map stores each key in a bucket. To find a key, it computes the hash of the key and then looks"];
        let ids: Vec<Vec<u32>> = texts.iter().map(|t| tok.encode(t)).collect::<Result<_>>()?;
        let err = |x: &[f32], w: &[f32]| (x.iter().zip(w).map(|(x, y)| (x - y).powi(2)).sum::<f32>() / dot(w, w)).sqrt();
        const N: usize = 4;
        let (mut solo, mut noise) = (vec![], 0f32);
        for p in &ids {
            let at = p.len() - N;
            a.reset();
            a.prefill(&p[..at]);
            let steps: Vec<_> = p[at..].iter().map(|&t| a.step(t)).collect();
            for (k, w) in steps.iter().enumerate() {
                a.reset();
                let e = err(&a.prefill(&p[..=at + k]), w);
                eprintln!("prompt against steps: relative RMS {e}");
                noise = noise.max(e);
            }
            solo.push(steps);
        }
        // Rows of the batch (x, y), step by step.
        let mut pair = |x: usize, y: usize| -> Result<Vec<Vec<Vec<f32>>>> {
            let at = [x, y].map(|i| ids[i].len() - N);
            a.reset();
            b.reset();
            a.prefill(&ids[x][..at[0]]);
            b.prefill(&ids[y][..at[1]]);
            (0..N).map(|k| Model::step_batch(&mut [&mut a, &mut b], &[ids[x][at[0] + k], ids[y][at[1] + k]])).collect()
        };
        let (mixed, twin, swapped) = (pair(0, 1)?, pair(0, 0)?, pair(1, 0)?);
        for k in 0..N {
            eprintln!("step {k}: twin {} swapped {}", err(&mixed[k][0], &twin[k][0]), err(&mixed[k][0], &swapped[k][1]));
            ensure!(mixed[k][0] == twin[k][0] && twin[k][0] == twin[k][1], "a row depends on its partner in the batch");
            ensure!(mixed[k][0] == swapped[k][1] && mixed[k][1] == swapped[k][0], "a row depends on its place in the batch");
            for i in 0..2 {
                let e = err(&mixed[k][i], &solo[i][k]);
                eprintln!("step {k} row {i}: batch against solo, relative RMS {e}");
                ensure!(e <= 2. * noise, "the batched step is further from a step alone than rounding explains");
            }
        }
        Ok(())
    }

    /// Experts that move in and out of VRAM between tokens leave the results alone: every slot holds what the tables
    /// say after each step, and the logits are as close to a run without any as rounding allows.
    #[test]
    #[ignore = "set STRATA_NEMO_GGUF, STRATA_DS_GPU=1, STRATA_DS_BACKEND=cuda, STRATA_DS_LUT_PROFILE=0 and STRATA_NEMO_GPU_EXPS=8"]
    fn checkpoint_experts_follow_the_routing() -> Result<()> {
        let path = std::env::var("STRATA_NEMO_GGUF")?;
        let g = Gguf::open_with_moe_options(path.as_ref(), crate::gguf::MoeOptions { arena: true, exl3_dense: true, ..Default::default() })?;
        let tok = crate::tokenizer::Tokenizer::from_gguf(&g)?;
        let mut m = Model::for_inference(&g)?;
        let vram = m.vram.clone().context("no VRAM for experts")?;
        let check = |m: &Model| vram.lock().unwrap().check(&mat::dev::get().unwrap().lock().unwrap(), &m.layers);
        let ids = tok.encode("The lighthouse keeper climbed the stairs every evening and lit the lamp before the ships \
            came home. fn main() { let mut map = HashMap::new(); map.insert(1, 2); } Il gatto dorme sul tetto mentre \
            piove, e nessuno lo sveglia prima che la cena sia pronta in tavola.")?;
        let err = |x: &[f32], w: &[f32]| (x.iter().zip(w).map(|(x, y)| (x - y).powi(2)).sum::<f32>() / dot(w, w)).sqrt();
        const START: usize = 34;
        let run = |m: &mut Model, checked: bool| -> Result<Vec<Vec<f32>>> {
            m.reset();
            m.prefill(&ids[..START]);
            if checked { check(m)?; }
            ids[START..].iter().enumerate().map(|(i, &t)| {
                let y = m.try_step(t)?;
                if checked && i % 8 == 7 { check(m)?; }
                Ok(y)
            }).collect()
        };
        let hot = [run(&mut m, true)?, run(&mut m, true)?];
        let (count, bytes) = vram.lock().unwrap().usage();
        eprintln!("{count} experts in {} MiB, {} copies", bytes >> 20, vram.lock().unwrap().swaps);
        ensure!(count > 100 && vram.lock().unwrap().swaps > count + 100, "too few experts were replaced to test it");
        // The experts themselves, on the CPU and on the GPU, against the same sum without any rounding of the input.
        {
            let dev = mat::dev::get().unwrap().lock().unwrap();
            let mut pipe = m.pipe.as_ref().unwrap().lock().unwrap();
            let mut worst = [0f32; 2];
            for (il, l) in m.layers.iter().enumerate() {
                let Some(x) = l.ffn.as_ref().and_then(|f| f.moe.as_ref()) else { continue };
                let held: Vec<_> = x.gpu_exps.lock().unwrap().exps.iter().enumerate().filter_map(|(e, i)| Some((e, (*i)?))).take(10).collect();
                if held.is_empty() { continue; }
                let latent: Vec<f32> = (0..LAT).map(|i| ((i * 37 + il * 11) % 101) as f32 / 50. - 1.).collect();
                let routes: Vec<(usize, f32)> = held.iter().enumerate().map(|(j, h)| (h.0, 0.05 + 0.02 * j as f32)).collect();
                vram::in_ram(x, held.iter().map(|h| h.0), m.cfg.n_expert)?;
                let mut want = vec![0f32; LAT];
                for &(e, w) in &routes {
                    let mut a = exact(&x.up.expert_host(e, m.cfg.n_expert), &latent);
                    activate(&mut a);
                    for (o, v) in want.iter_mut().zip(exact(&x.down.expert_host(e, m.cfg.n_expert), &a)) { *o += w * v; }
                }
                let order: Vec<usize> = (0..routes.len()).collect();
                let mut out = vec![];
                let mut cpu = vec![0f32; LAT];
                for (y, r) in x.cpu_rows(&latent, &routes, &order, &m.cfg, None, None, il, &mut out).chunks_exact(LAT).zip(&routes) {
                    for (o, v) in cpu.iter_mut().zip(y) { *o += r.1 * v; }
                }
                // Every other one copied from RAM, as for an expert that is not in VRAM.
                let on: Vec<_> = held.iter().zip(&routes).enumerate().map(|(j, (h, r))| (if j % 2 == 0 {
                    device::DecodeExpert::Slot(h.1.0, h.1.1)
                } else {
                    device::DecodeExpert::Copy(x.up.expert_host(h.0, m.cfg.n_expert), x.down.expert_host(h.0, m.cfg.n_expert))
                }, r.1)).collect();
                let gpu = pipe.decode_experts_of(&dev, il, &latent, &on, m.cfg.n_expert)?;
                for (w, y) in worst.iter_mut().zip([&cpu, &gpu]) { *w = w.max(err(y, &want)); }
                // A prompt chunk: most experts are copied, some for many tokens, some for a few.
                let (n, k) = (96, m.cfg.n_used);
                let latent: Vec<f32> = (0..n * LAT).map(|i| ((i * 37 + il * 11 + i / 97) % 101) as f32 / 50. - 1.).collect();
                let route = |t: usize, j: usize| (match j { 0 => held[t % held.len()].0, 1 => 7, _ => (t / 3 * k * 5 + j * 29) % m.cfg.n_expert }, 0.02 + 0.01 * j as f32);
                let routes: Vec<_> = (0..n * k).map(|i| route(i / k, i % k)).collect();
                vram::in_ram(x, routes.iter().map(|r| r.0), m.cfg.n_expert)?;
                let mut jobs: Vec<device::GpuExpertJob> = vec![];
                let mut want = vec![0f32; n * LAT];
                let mut seen = vec![usize::MAX; m.cfg.n_expert];
                for (i, &(e, w)) in routes.iter().enumerate() {
                    let (up, down) = (x.up.expert_host(e, m.cfg.n_expert), x.down.expert_host(e, m.cfg.n_expert));
                    if seen[e] == usize::MAX {
                        seen[e] = jobs.len();
                        jobs.push(device::GpuExpertJob { pairs: vec![], resident: x.gpu_exps.lock().unwrap().exps[e], up_data: up.data, down_data: down.data });
                    }
                    jobs[seen[e]].pairs.push((i / k, i % k, w));
                }
                if il % 9 == 3 {
                    let parts: Vec<Vec<f32>> = routes.par_iter().enumerate().map(|(i, &(e, w))| {
                        let mut a = exact(&x.up.expert_host(e, m.cfg.n_expert), &latent[i / k * LAT..][..LAT]);
                        activate(&mut a);
                        exact(&x.down.expert_host(e, m.cfg.n_expert), &a).iter().map(|v| v * w).collect()
                    }).collect();
                    for (i, y) in parts.iter().enumerate() { for (o, v) in want[i / k * LAT..].iter_mut().zip(y) { *o += v; } }
                    let got = pipe.chunk_experts_of(&dev, il, (x.up.ty, x.down.ty), &latent, &jobs, n, m.cfg.n_expert, k)?;
                    let e = got.chunks_exact(LAT).zip(want.chunks_exact(LAT)).map(|(a, b)| err(a, b)).fold(0f32, f32::max);
                    eprintln!("layer {il}: chunk of {n} tokens, {} experts, {} copied: worst relative RMS {e}", jobs.len(), jobs.iter().filter(|j| j.resident.is_none()).count());
                    ensure!(e <= 0.03, "a prompt chunk's experts are wrong on the GPU");
                }
            }
            eprintln!("one layer's experts against exact inputs, worst relative RMS: CPU {} GPU {}", worst[0], worst[1]);
            ensure!(worst[1] > 0. && worst[1] <= 1.25 * worst[0], "experts are less exact in VRAM");
        }
        // Run once more, so that experts are in VRAM only, then take them out: their bytes in RAM are the file's.
        run(&mut m, false)?;
        let held: Vec<(usize, usize)> = m.layers.iter().enumerate().filter_map(|(il, l)| Some((il, l.ffn.as_ref()?.moe.as_ref()?)))
            .flat_map(|(il, x)| x.gpu_exps.lock().unwrap().exps.iter().enumerate().filter(|x| x.1.is_some()).map(|x| (il, x.0)).collect::<Vec<_>>()).collect();
        let bytes = |il: usize, e: usize| {
            let x = m.layers[il].ffn.as_ref().unwrap().moe.as_ref().unwrap();
            [x.up, x.down].map(|w| w.expert_host(e, m.cfg.n_expert).data)
        };
        vram.lock().unwrap().free_again();
        let gone = held.iter().filter(|&&(il, e)| bytes(il, e)[0][8192..16384].iter().all(|&b| b == 0)).count();
        eprintln!("{gone} of {} experts in VRAM only", held.len());
        ensure!(gone == held.len() || g.anon_spans().is_empty(), "experts in VRAM kept their RAM");
        vram.lock().unwrap().empty(&mut mat::dev::get().unwrap().lock().unwrap())?;
        check(&m)?;
        assert_eq!(vram.lock().unwrap().usage(), (0, 0));
        for &(il, e) in &held { vram::in_ram(m.layers[il].ffn.as_ref().unwrap().moe.as_ref().unwrap(), [e], m.cfg.n_expert)?; }
        for (start, len) in g.anon_spans() {
            use std::os::unix::fs::FileExt;
            let file = std::fs::File::open(&path)?;
            for b in held.iter().flat_map(|&(il, e)| bytes(il, e)) {
                let at = b.as_ptr() as usize - start;
                ensure!(at + b.len() <= len, "one file expected");
                let mut want = vec![0; b.len()];
                file.read_exact_at(&mut want, at as u64)?;
                ensure!(want == b, "an expert came back from VRAM changed");
            }
        }
        // The reference runs every expert on the CPU.
        m.cpu_frac = Some(1.);
        let cold = run(&mut m, false)?;
        assert_eq!(vram.lock().unwrap().usage(), (0, 0));
        if m.layers.iter().filter_map(|l| l.ffn.as_ref()?.moe.as_ref()).any(|x| x.up.ty == crate::quant::GgmlType::EXL3) {
            // The CPU rounds these experts far more than the GPU does, which `noise` does not show: both against exact ones.
            crate::exl3::EXACT.store(true, Ordering::Relaxed);
            let want = run(&mut m, false)?;
            crate::exl3::EXACT.store(false, Ordering::Relaxed);
            let off = |r: &[Vec<f32>]| r.iter().zip(&want).map(|(x, w)| err(x, w)).sum::<f32>() / want.len() as f32;
            let (on, cpu) = ([off(&hot[0]), off(&hot[1])], off(&cold));
            eprintln!("per token {:.3?}", hot[0].iter().zip(&want).map(|(x, w)| err(x, w)).collect::<Vec<_>>());
            eprintln!("mean relative RMS from exact experts: in VRAM {on:?}, on the CPU {cpu}");
            ensure!(on.iter().all(|e| *e <= 1.1 * cpu), "VRAM experts change the logits by more than rounding");
            return Ok(());
        }
        // How far rounding alone takes the logits: the same tokens read as a prompt.
        let mut noise = 0f32;
        for at in START..ids.len() {
            m.reset();
            noise = noise.max(err(&m.prefill(&ids[..=at]), &cold[at - START]));
        }
        for h in &hot {
            let e: Vec<f32> = h.iter().zip(&cold).map(|(x, w)| err(x, w)).collect();
            let same = h.iter().zip(&cold).filter(|(x, w)| ops::argmax(x) == ops::argmax(w)).count();
            let mean = e.iter().sum::<f32>() / e.len() as f32;
            // Where two experts are about equally likely, rounding picks another one and that token alone jumps.
            let mut sorted = e.clone();
            sorted.sort_by(|a, b| b.total_cmp(a));
            eprintln!("relative RMS mean {mean} worst {:?}, prompt against steps {noise}; same first choice {same} of {}", &sorted[..2], e.len());
            ensure!(mean <= noise && sorted[1] <= 2. * noise, "VRAM experts change the logits by more than rounding");
        }
        Ok(())
    }

    #[test]
    fn plan_layer_cards_handles_single_proportional_and_explicit_splits() {
        // Single GPU or CPU-only -> all layers on 0.
        assert_eq!(plan_layer_cards(40, &[], None).unwrap(), vec![0; 40]);
        assert_eq!(plan_layer_cards(40, &[8 << 30], None).unwrap(), vec![0; 40]);

        // Two equal GPUs -> 20 / 20 split.
        let eq = plan_layer_cards(40, &[8 << 30, 8 << 30], None).unwrap();
        assert_eq!(eq.iter().filter(|&&c| c == 0).count(), 20);
        assert_eq!(eq.iter().filter(|&&c| c == 1).count(), 20);
        assert!(eq[..20].iter().all(|&c| c == 0) && eq[20..].iter().all(|&c| c == 1));

        // Explicit --split 30,70 -> 12 / 28 split.
        let sp = plan_layer_cards(40, &[8 << 30, 8 << 30], Some("30,70")).unwrap();
        assert_eq!(sp.iter().filter(|&&c| c == 0).count(), 12);
        assert_eq!(sp.iter().filter(|&&c| c == 1).count(), 28);
        assert!(sp[..12].iter().all(|&c| c == 0) && sp[12..].iter().all(|&c| c == 1));

        // Proportional to unequal VRAM budgets (1:3 -> 10 / 30).
        let un = plan_layer_cards(40, &[4 << 30, 12 << 30], None).unwrap();
        assert_eq!(un.iter().filter(|&&c| c == 0).count(), 10);
        assert_eq!(un.iter().filter(|&&c| c == 1).count(), 30);

        // Three GPUs with explicit 1,2,1 -> 10 / 20 / 10.
        let three = plan_layer_cards(40, &[8 << 30; 3], Some("1,2,1")).unwrap();
        assert_eq!(three.iter().filter(|&&c| c == 0).count(), 10);
        assert_eq!(three.iter().filter(|&&c| c == 1).count(), 20);
        assert_eq!(three.iter().filter(|&&c| c == 2).count(), 10);

        // Wrong count of split shares must fail.
        assert!(plan_layer_cards(40, &[8 << 30; 2], Some("30,30,40")).is_err());
    }

    #[test]
    fn new_slot_isolates_sequence_state_and_shares_gpu_experts() {
        use crate::quant::GgmlType;
        let zeros = vec![0u8; 4 * D * 4];
        let dummy = |rows, cols| Mat {
            data: &zeros[..],
            ty: GgmlType::F32,
            rows,
            cols,
            cpu: true,
            gpu: None,
            scale: 1.0,
            expert_stride: 0,
            nvfp4_scale_off: None,
        };
        let exp_tbl = std::sync::Arc::new(std::sync::Mutex::new(GpuExpTable {
            exps: vec![None; 4],
            loaded: 0,
        }));
        let m0 = Model {
            cfg: Config {
                n_layer: 2,
                n_expert: 4,
                n_used: 2,
                n_ctx: 128,
                scale: 1.0,
                logit_bias: false,
                top: 64,
            },
            toks: vec![1, 2, 3],
            emb: dummy(4, D),
            head: Read { w: vec![1.; 3], norm: vec![1.; D] },
            output: dummy(4, D),
            layers: vec![
                Layer {
                    res: Residual { read: Read { w: vec![1.; 3], norm: vec![1.; D] }, mix: vec![0.; 9], write: vec![1.; 3] },
                    qkv: [dummy(4, 4), dummy(4, 4), dummy(4, 4)],
                    output: dummy(4, 4),
                    mixer: Mixer::Delta(Delta {
                        resident: None,
                        disabled: false,
                        gate: dummy(4, 4),
                        alpha: dummy(4, 4),
                        beta: dummy(4, 4),
                        a: vec![0.; H],
                        dt: vec![0.; H],
                        norm: vec![1.; H * V],
                        conv: vec![0.; 4 * C],
                        history: vec![7.; 3 * C],
                        state: vec![9.; H * K * V],
                    }),
                    ffn: None,
                },
                Layer {
                    res: Residual { read: Read { w: vec![1.; 3], norm: vec![1.; D] }, mix: vec![0.; 9], write: vec![1.; 3] },
                    qkv: [dummy(4, 4), dummy(4, 4), dummy(4, 4)],
                    output: dummy(4, 4),
                    mixer: Mixer::Attention(Attention {
                        prefix: None,
                        ik: dummy(4, 4),
                        iq: dummy(4, 4),
                        proj: dummy(4, 4),
                        kn: vec![1.; K],
                        kb: vec![0.; K],
                        qn: vec![1.; D],
                        qb: vec![0.; D],
                        index: vec![3.; K],
                        keys: kv::Cache::Turbo(vec![[1u8; 68]]),
                        values: kv::Cache::Turbo(vec![[2u8; 68]]),
                    }),
                    ffn: Some(Ffn {
                        res: Residual { read: Read { w: vec![1.; 3], norm: vec![1.; D] }, mix: vec![0.; 9], write: vec![1.; 3] },
                        up: dummy(4, 4),
                        down: dummy(4, 4),
                        moe: Some(Moe {
                            mapped: false,
                            read: Read { w: vec![1.; 3], norm: vec![1.; D] },
                            router: dummy(4, 4),
                            bias: vec![0.; 4],
                            compress: dummy(4, 4),
                            expand: dummy(4, 4),
                            norm: vec![1.; LAT],
                            up: dummy(4, 4),
                            down: dummy(4, 4),
                            gpu_exps: std::sync::Arc::clone(&exp_tbl),
                        }),
                    }),
                },
            ],
            layer_card: vec![0, 1],
            host: None,
            lookup: None,
            vram: None,
            overlap: true,
            pool: None,
            pipe: None,
            gpu_guard: std::sync::Arc::new(std::sync::Mutex::new(())),
            expert_out: vec![5.; 16],
            mtp: None,
            tune: Default::default(),
            cpu_frac: Some(0.6),
        };

        assert_eq!(m0.reusable(&[1, 2, 3, 4]), 3);
        assert_eq!(m0.reusable(&[1, 2, 3]), 0);
        assert_eq!(m0.reusable(&[1, 2, 9, 4]), 0);
        assert_eq!(m0.layer_cards(), &[0, 1]);

        let m1 = m0.new_slot();
        assert!(m1.toks.is_empty());
        assert!(m1.expert_out.is_empty());
        assert_eq!(m1.layer_cards(), &[0, 1]);
        assert_eq!(std::sync::Arc::strong_count(&m0.gpu_guard), 2);
        // Delta state and Attention caches must start zeroed/empty in the new slot.
        let Mixer::Delta(d1) = &m1.layers[0].mixer else { panic!("expected Delta") };
        assert!(d1.state.iter().all(|&v| v == 0.) && d1.history.iter().all(|&v| v == 0.));
        let Mixer::Attention(a1) = &m1.layers[1].mixer else { panic!("expected Attention") };
        assert!(a1.index.is_empty());
        assert!(matches!(&a1.keys, kv::Cache::Turbo(v) if v.is_empty()));
        // Shared GPU expert residency table points to the same Arc.
        let m1_exp = m1.layers[1].ffn.as_ref().unwrap().moe.as_ref().unwrap();
        assert!(std::sync::Arc::ptr_eq(&exp_tbl, &m1_exp.gpu_exps));
    }

    #[test]
    fn select_batch_gpu_stream_experts_trims_straggler_waves_highest_count_first() {
        let mut count = [0usize; 64];
        let mut resident = [false; 64];
        // 18 non-resident active experts on 16 threads -> trim 2 highest-count shared experts.
        for e in 0..18 {
            count[e] = 1;
        }
        count[5] = 2;
        count[12] = 3;
        resident[20] = true;
        count[20] = 4; // already resident: must not be returned
        assert_eq!(
            select_batch_gpu_stream_experts(&count, &resident, 16, None, None),
            vec![12, 5]
        );

        // Exact wave multiple (16) -> no streaming needed.
        count[16] = 0;
        count[17] = 0;
        assert!(select_batch_gpu_stream_experts(&count, &resident, 16, None, None).is_empty());

        // 36 non-resident active experts on 16 threads -> trim 4 highest-count experts (36 -> 32).
        for e in 0..36 {
            count[e] = 1;
        }
        count[2] = 4;
        count[9] = 3;
        count[20] = 4; // resident
        count[25] = 2;
        count[31] = 2;
        // Total non-resident = 35 (e=20 is resident) -> 35 % 16 = 3 trimmed.
        assert_eq!(
            select_batch_gpu_stream_experts(&count, &resident, 16, None, None),
            vec![2, 9, 25]
        );

        // Large remainder (28 on 16 threads -> rem=12 > max_trim=3) -> keep on CPU.
        let mut count2 = [0usize; 64];
        for e in 0..28 {
            count2[e] = 1;
        }
        assert!(select_batch_gpu_stream_experts(&count2, &[false; 64], 16, None, None).is_empty());

        // cpu_frac = 1.0 disables GPU streaming completely.
        assert!(
            select_batch_gpu_stream_experts(&count, &resident, 16, Some(1.0), None).is_empty()
        );
    }
}
