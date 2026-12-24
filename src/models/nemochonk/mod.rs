//! NemoChonk Nano 95B. Dimensions fixed to the preview checkpoint, validated before inference.
pub mod chat;
pub use chat::NemoChonk;
mod device;
mod pass;
pub mod forward {
    pub use super::{IMAGE, Model as NemoModel, N_EMBD};
}
mod kv;
mod mtp;
use crate::engine::hybrid::{Hybrid, Hidden};
use crate::engine::kv::{Kv, OnCard, Parts, Sequence};
use crate::{tensor::mat::{self, Mat}, files::gguf::Gguf, experts::{Cache, Plan, Table, host::HostCache, tune, ungated::{Experts, Reads, Shape, activate}},
    cpu::ops::{self, dot, sigmoid}};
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
    pub n_vocab: usize,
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
#[derive(Clone)]
struct Delta<'a> {
    resident: OnCard<device::Resident>,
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
#[derive(Clone)]
struct Attention<'a> {
    prefix: OnCard<device::Prefix>,
    /// Of a long text: the index, K and V rows.
    mirror: OnCard<crate::engine::kv::CardRows<3>>,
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
#[derive(Clone)]
enum Mixer<'a> {
    Delta(Delta<'a>),
    Attention(Attention<'a>),
}
#[derive(Clone)]
struct Moe<'a> {
    read: Read,
    router: Mat<'a>,
    compress: Mat<'a>,
    expand: Mat<'a>,
    norm: Vec<f32>,
    experts: Experts<'a>,
}
#[derive(Clone)]
struct Ffn<'a> {
    res: Residual,
    up: Mat<'a>,
    down: Mat<'a>,
    moe: Option<Moe<'a>>,
}
#[derive(Clone)]
struct Layer<'a> {
    res: Residual,
    qkv: [Mat<'a>; 3],
    output: Mat<'a>,
    mixer: Mixer<'a>,
    ffn: Option<Ffn<'a>>,
}
pub struct Model<'a> {
    mtp: Option<mtp::Drafter<'a>>,
    /// Drafts from the text itself, for a lone sequence without the MTP head.
    /// What drafts with `mtp`, or without a model.
    pub(super) drafter: crate::engine::draft::Drafter,
    pub cfg: Config,
    pub kv: Kv,
    emb: Mat<'a>,
    head: Read,
    output: Mat<'a>,
    layers: Vec<Layer<'a>>,
    layer_card: Vec<usize>,
    host: Option<std::sync::Arc<HostCache>>,
    /// Which experts are in VRAM and in RAM; shared by the slots.
    experts: Option<std::sync::Arc<Cache>>,
    /// `--pin`: the GPU copies experts straight from the arena.
    locked: Option<std::sync::Arc<mat::Locked>>,
    overlap: bool,
    pool: Option<std::sync::Arc<rayon::ThreadPool>>,
    pipe: Option<std::sync::Arc<std::sync::Mutex<device::GpuPipe>>>,
    gpu_guard: std::sync::Arc<std::sync::Mutex<()>>,
    expert_out: Vec<f32>,
    /// Which side runs the experts that VRAM lacks.
    tuner: tune::Tuner,
}

impl Sequence for Model<'_> {
    fn kv(&self) -> &Kv { &self.kv }
    fn kv_mut(&mut self) -> &mut Kv { &mut self.kv }
    fn holds(&mut self, p: &mut Parts) {
        for l in &mut self.layers {
            match &mut l.mixer {
                Mixer::Delta(d) => {
                    if p.saving() && let Err(e) = d.fetch() { crate::say!("NemoChonk state: {e:#}"); p.fail(); }
                    p.state(&mut d.state);
                    p.state(&mut d.history);
                }
                Mixer::Attention(a) => a.holds(p),
            }
        }
        if let Some(d) = &mut self.mtp { d.holds(p); }
    }
    fn moved(&mut self) {
        let n = self.kv.toks.len();
        for l in &mut self.layers {
            match &mut l.mixer { Mixer::Delta(d) => *d.resident = None, Mixer::Attention(a) => a.cut_prefix(n) }
        }
        if let Some(d) = &mut self.mtp { d.moved(); }
    }
}

impl crate::engine::slots::Forks for Model<'_> {
    fn fork(&self) -> Self { self.new_slot() }
    /// The scratch of a whole prompt chunk comes before the sequences.
    fn before_forks(&mut self, _n: usize) {
        let (Some(pipe), Some(dev)) = (&self.pipe, mat::dev::get()) else { return };
        let chunk = self.chunk_size(); // takes the device lock itself
        let (mut pipe, dev) = (pipe.lock().unwrap(), dev.lock().unwrap());
        // On failure the prompt path runs without the pipe, and the free VRAM is what is left.
        let _ = pipe.ensure(&dev, chunk, self.cfg.n_expert);
    }
    /// The recurrent state of each Delta layer. The indexer keys and staged attention fall back to the CPU.
    fn vram_on(&self, card: usize) -> usize {
        let deltas = self.layers.iter().zip(&self.layer_card).filter(|(l, c)| **c == card && matches!(l.mixer, Mixer::Delta(_)));
        if self.pipe.is_some() { deltas.count() * device::SLOT_LAYER_BYTES } else { 0 }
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
        for (start, _) in g.anon_spans() { crate::files::weights::put_back_all(start)?; }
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
            n_vocab: num("vocab_size")?,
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
        let vocab = cfg.n_vocab;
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
        crate::settings::update(|s| { s.place.share.get_or_insert("0.7,0.9"); });
        let mut layer_card = match mat::dev::get() { Some(d) => crate::engine::split::cards(&mut d.lock().unwrap(), g)?.to_vec(), None => vec![] };
        layer_card.resize(cfg.n_layer, 0);
        let emb = Mat::load_host(g, "token_embd.weight")?;
        let last_card = layer_card.last().copied().unwrap_or(0);
        let mut output = Mat::load_dense_budgeted_on(g, "output.weight", last_card)?;
        if output.gpu.is_none() && last_card > 0 {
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
                        resident: OnCard::default(),
                        disabled: false,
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
                        prefix: OnCard::default(),
                        mirror: OnCard::default(),
                        ik: m("indexer.attn_k", D, K)?,
                        iq: m("indexer.attn_q_b", D, 4 * K)?,
                        proj: m("indexer.proj", D, 4)?,
                        kn: v("indexer.k_norm", K)?,
                        kb: vector(&name("indexer.k_norm.bias"), K)?,
                        qn: v("indexer.q_norm", D)?,
                        qb: vector(&name("indexer.q_norm.bias"), D)?,
                        index: vec![],
                        keys: kv::Cache::new(&crate::settings::kv().0)?,
                        values: kv::Cache::new(&crate::settings::kv().1)?,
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
                        read: Read {
                            w: v("hc_moe_read", 3)?,
                            norm: v("ffn_pre_exp_norm", D)?,
                        },
                        router: m("ffn_gate_inp", D, cfg.n_expert)?,
                        compress: m("ffn_latent_down", D, LAT)?,
                        expand: m("ffn_latent_up", LAT, D)?,
                        norm: v("ffn_routed_norm", LAT)?,
                        experts: Experts {
                            shape: cfg.experts(),
                            up: expert("ffn_up_exps", LAT, FF)?,
                            down: expert("ffn_down_exps", FF, LAT)?,
                            bias: vector(&name("exp_probs_b.bias"), cfg.n_expert)?,
                            table: Table::new(cfg.n_expert),
                            mapped,
                        },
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
            .flat_map(|m| m.experts.get(0).map(|m| m.data.len()))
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
            crate::cpu::worker::physical_pool()?.map(std::sync::Arc::new)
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
                let d = mtp::Drafter::load(head, g.moe.nemo_drafts, &cfg, last_card, &output)?;
                crate::say!("NemoChonk: MTP enabled (up to {} drafts)", g.moe.nemo_drafts);
                Some(d)
            }
            None => None,
        };
        let cpu_frac = g
            .moe
            .cpu_frac
            .filter(|v| v.is_finite() && (0.0..=1.0).contains(v))
            .or(crate::settings::get().cpu_frac);
        Ok(Self {
            drafter: mtp.as_ref().map(|d: &mtp::Drafter| crate::engine::draft::Drafter::head(crate::engine::draft::Heads::new(crate::engine::draft::Kind::Mtp, d.depth))).unwrap_or_default(),
            mtp,
            pool,
            pipe,
            gpu_guard: std::sync::Arc::new(std::sync::Mutex::new(())),
            expert_out: Vec::new(),
            tuner: tune::Tuner::new(0.62, cpu_frac.map(|f| f as f32)),
            host,
            experts: None,
            locked: None,
            overlap: crate::engine::overlap::nemo_enabled(),
            cfg,
            kv: Kv::default(),
            emb,
            output,
            head,
            layers,
            layer_card,
        })
    }
}

impl Config {
    fn experts(&self) -> Shape {
        Shape { input: LAT, hidden: FF, output: LAT, n_expert: self.n_expert, n_used: self.n_used, scale: self.scale, logit_bias: self.logit_bias }
    }
}

fn nemo_prof_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::settings::profile())
}

/// The product with the weights as stored, in f32: the reference for the quantized kernels.
#[cfg(test)]
fn exact(w: &Mat, x: &[f32]) -> Vec<f32> {
    if let Some(s) = crate::files::gguf::exl3_slice(w.data) {
        let mut y = vec![0.; w.rows];
        crate::quant::exl3::matmul_scalar(s, w.data, w.cols, w.rows, x, 1, &mut y, w.scale, |_| {});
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

fn rms(x: &mut [f32], w: &[f32]) { ops::rms_norm_mut(x, w, EPS) }
fn layer_norm(x: &mut [f32], w: &[f32], b: &[f32]) { ops::layer_norm_mut(x, w, b, 1e-6) }

/// The layers of `n` tokens that `experts::ahead` queues.
struct Queue<'q, 'a> {
    n: usize,
    pipe: &'q device::GpuPipe,
    dev: &'q std::sync::Mutex<mat::dev::Dev>,
    layers: &'q mut [Layer<'a>],
    cfg: &'q Config,
    lookup: Option<&'q Cache>,
    out: &'q mut Vec<f32>,
}
impl crate::experts::ahead::Layers for Queue<'_, '_> {
    fn queue(&mut self, a: &mut crate::experts::ahead::Ahead, il: usize) -> Result<bool> {
        self.pipe.queue_layer(&self.dev.lock().unwrap(), a, il, &mut self.layers[il], self.cfg, self.n)
    }
    fn picked(&mut self, il: usize, picks: &[(usize, f32)]) {
        if let Some(t) = self.lookup { t.routed(il, 1, picks.iter().map(|p| p.0)); }
    }
    fn missed(&mut self, q: crate::experts::ahead::Ask) -> Vec<f32> {
        let m = self.layers[q.layer].ffn.as_ref().unwrap().moe.as_ref().unwrap();
        m.experts.rows(q.input, q.picks, q.missed, Reads { il: q.layer, cache: self.lookup, all: false }, self.out).to_vec()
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
    /// The positions each token from `dense` on attends, ascending: the indexer's `top` best of those before it.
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
                    .idx_score_on(mat::card(&self.ik), key, new, &self.index, qt, wt, 4, K, first, 1)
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

    /// Append the rows of some tokens, K and V apart.
    pub(super) fn append(&mut self, k: &[f32], v: &[f32], mut idx: Vec<f32>) {
        for k in idx.chunks_exact_mut(K) {
            layer_norm(k, &self.kn, &self.kb);
        }
        self.index.extend(idx);
        self.keys.append(k, 256, 0);
        self.values.append(v, 256, 0);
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
        self.keys.append(&qkv, 4608, 4096);
        self.values.append(&qkv, 4608, 4352);
        self.attend(qkv, x, top, base, proj_w)
    }

    /// The attention of the tokens from `base` on, whose rows are in the caches already.
    pub(super) fn attend(&self, qkv: Vec<f32>, x: &[f32], top: usize, base: usize, proj_w: Option<Vec<f32>>) -> Vec<f32> {
        let nt = qkv.len() / 4608;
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
                mat::card(&self.ik),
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
        let selections = self.select_sparse(x, base, nt, dense, top, proj_w);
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
                mat::card(&self.ik),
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
            kv::flash_decode(&self.keys, &self.values, ids, &z[..4096], y);
            self.values.rotate(y, true);
        }
        out
    }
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

    /// The normalized sums of all experts, on the CPU.
    fn run_cpu(&self, logits: &[f32], latent: &[f32], il: usize, cache: Option<&Cache>, scratch: &mut Vec<f32>) -> Vec<f32> {
        let mut y = self.experts.run(logits, latent, il, cache, scratch);
        y.par_chunks_exact_mut(LAT).with_min_len(16).for_each(|o| rms(o, &self.norm));
        y
    }
}

impl<'a> Layer<'a> {
    /// The matrices the GPU path needs on the layer's card: all but the experts and what picks the rows of a long text.
    fn dense(&self) -> impl Iterator<Item = &Mat<'a>> {
        let mixer = match &self.mixer { Mixer::Delta(d) => vec![&d.gate, &d.alpha, &d.beta], Mixer::Attention(a) => vec![&a.ik] };
        let ffn = self.ffn.iter().flat_map(|f| [&f.up, &f.down].into_iter().chain(f.moe.iter().flat_map(|m| [&m.router, &m.compress, &m.expand])));
        self.qkv.iter().chain([&self.output]).chain(mixer).chain(ffn)
    }
    fn on_card(&self, dev: &mat::dev::Dev, card: usize) -> bool { self.dense().all(|m| dev.resident_on(m, card)) }
}

impl<'a> Model<'a> {
    pub fn for_inference(g: &'a Gguf) -> Result<Model<'a>> {
        let mut m = Model::new(g)?;
        m.warn_off_card();
        m.cache_experts(g);
        Ok(m)
    }

    /// Create an independent sequence slot sharing all immutable weights, GPU uploads, transient
    /// `GpuPipe` scratch, `HostCache`, and hot-expert residency table, with fresh recurrent Delta
    /// states and Attention KV caches for `--parallel` serving.
    pub fn new_slot(&self) -> Self {
        let mut s = Self {
            cfg: self.cfg.clone(),
            kv: Kv::default(),
            emb: self.emb,
            head: self.head.clone(),
            output: self.output,
            layers: self.layers.clone(),
            layer_card: self.layer_card.clone(),
            host: self.host.clone(),
            experts: self.experts.clone(),
            locked: self.locked.clone(),
            overlap: self.overlap,
            pool: self.pool.clone(),
            pipe: self.pipe.clone(),
            gpu_guard: std::sync::Arc::clone(&self.gpu_guard),
            expert_out: Vec::new(),
            mtp: None,
            drafter: Default::default(),
            tuner: self.tuner.clone(),
        };
        s.clear();
        s
    }

    /// Layers with a dense matrix that is not on their card. One of them is enough to turn the GPU pipe off.
    fn layers_off_card(&self) -> Vec<usize> {
        let Some(dev) = mat::dev::get() else { return vec![] };
        let dev = dev.lock().unwrap();
        self.layers.iter().zip(&self.layer_card).enumerate().filter(|(_, (l, card))| !l.on_card(&dev, **card)).map(|(i, _)| i).collect()
    }

    fn warn_off_card(&self) {
        let off = self.layers_off_card();
        if self.pipe.is_none() || off.is_empty() { return; }
        let mut cards: Vec<_> = off.iter().map(|&i| self.layer_card[i]).collect();
        cards.dedup();
        let hint = if self.layer_card.iter().any(|&c| c != self.layer_card[0]) { "change --split to give those GPUs fewer layers, or " } else { "" };
        crate::say!("warning: the weights of {} of {} layers do not all fit in the weight budget of GPU {cards:?}: every layer \
            takes a slower path. To avoid it, {hint}lower --vram-margin", off.len(), self.layers.len());
    }

    /// GPU index assigned to each layer (`0..n_layer`).
    pub fn layer_cards(&self) -> &[usize] {
        &self.layer_card
    }

    /// VRAM for the states that wrong drafts go back to.
    fn step_bytes(&self) -> usize {
        let Some(h) = self.drafter.heads.as_ref().filter(|_| self.pipe.is_some()) else { return 0 };
        self.layers.iter().filter(|l| matches!(l.mixer, Mixer::Delta(_))).count() * h.most() * device::STEP_BYTES
    }

    /// Routed experts take the VRAM that is left (CUDA only) and, in a model larger than RAM, the host cache.
    fn cache_experts(&mut self, g: &Gguf) {
        let moes: Vec<_> = self.layers.iter().enumerate().filter_map(|(il, l)| Some((il, &l.ffn.as_ref()?.moe.as_ref()?.experts))).collect();
        let exl3 = moes.iter().any(|(_, x)| x.exl3());
        // Either both matrices of an expert are EXL3 or none.
        let fits = |x: &Experts| x.on_gpu() && x.exl3() == (x.down.ty == crate::quant::GgmlType::EXL3);
        let vram = moes.iter().all(|(_, x)| fits(x)) && self.pipe.as_ref().is_some_and(|p| !exl3 || p.lock().unwrap().runs_exl3());
        let stacks = moes.iter().map(|(il, x)| x.stack(*il, self.layer_card[*il])).collect();
        if vram && g.moe.pin && g.anon_spans().is_empty() {
            crate::say!("NemoChonk: --pin does not speed up the copies to the GPU here: that needs the model in the arena (--arena on, and enough free RAM)");
        } else if vram && g.moe.pin && self.host.is_none() {
            let t = std::time::Instant::now();
            self.locked = mat::lock_host(g.anon_spans()).map(std::sync::Arc::new);
            if self.locked.is_some() { crate::say!("NemoChonk: RAM locked for direct copies to the GPU in {:.1} s", t.elapsed().as_secs_f32()); }
        }
        // The drafter reads the target's experts on the CPU, and locked pages cannot be freed.
        let plan = Plan { name: "NemoChonk", vram, host: true, free_ram: self.mtp.is_none() && self.locked.is_none(), state: self.step_bytes(), remember: true };
        self.experts = Cache::with_host(Some(g), plan, self.layers.len(), self.cfg.n_expert, stacks, self.gpu_guard.clone(), self.host.clone());
        let Some(cache) = &self.experts else { return };
        // The scratch of a full prompt chunk comes first.
        if let (true, Some(pipe)) = (vram, &self.pipe) {
            let chunk = self.chunk_size(); // takes the device lock itself
            if let Some(dev) = mat::dev::get() {
                let (dev, mut pipe) = (dev.lock().unwrap(), pipe.lock().unwrap());
                let _ = pipe.ensure(&dev, chunk, self.cfg.n_expert);
                let _ = pipe.reserve_experts(&dev, &self.cfg.experts(), chunk);
            }
        }
        cache.open();
    }

    pub fn step(&mut self, id: u32) -> Vec<f32> {
        self.try_step(id).expect("NemoChonk step")
    }

    /// `step`, with a GPU failure as an error. The layers before the failure have already moved on, so the sequence
    /// is reset: its next prompt is read from the start.
    pub fn try_step(&mut self, id: u32) -> Result<Vec<f32>> {
        let r = self.step_inner(id);
        if r.is_err() { self.clear(); }
        r
    }

    /// True batched decode across `B = slots.len()` independent sequences simultaneously:
    /// reads every dense projection, shared FFN, router/latent, and `lm_head` weight ONCE for
    /// all `B` tokens on GPU, steps each sequence's Delta recurrence and Attention KV cache
    /// independently, and deduplicates shared routed experts across all `B` sequences on CPU+GPU.
    /// A GPU failure leaves the sequences at different layers, so an error resets every slot of the batch.
    pub fn step_batch(slots: &mut [&mut Self], ids: &[u32]) -> Result<Vec<Vec<f32>>> {
        crate::engine::hybrid::decode(slots, ids)
    }

    pub fn prefill(&mut self, ids: &[u32]) -> Vec<f32> {
        self.prefill_images(ids, &[])
            .expect("NemoChonk prefill")
    }
    /// Feed prompt tokens with pre-encoded image embedding rows at each `IMAGE` sentinel (works on both GPU and CPU).
    pub fn prefill_images(&mut self, ids: &[u32], images: &[Vec<f32>]) -> Result<Vec<f32>> {
        self.read_images(ids, images)
    }
    /// Limit simultaneous cold expert pins when the checkpoint exceeds host memory.
    pub fn chunk_size(&self) -> usize {
        let gpu = mat::dev_info();
        crate::engine::chunk(if self.host.is_some() && !matches!(gpu, Some(("cuda", ..))) {
            64
        } else if matches!(gpu, Some(("vulkan", ..))) {
            // Vulkan guarantees 65,535 workgroups per axis. L2 normalization
            // dispatches 96 per token and the convolution needs 66 per token.
            512
        } else {
            CHUNK
        })
    }
}

impl Hybrid for Model<'_> {
    const IMAGE: u32 = IMAGE;
    fn guard(&self) -> std::sync::Arc<std::sync::Mutex<()>> { self.gpu_guard.clone() }
    fn pool(&self) -> Option<std::sync::Arc<rayon::ThreadPool>> { self.pool.clone() }
    fn cache(&self) -> Option<&Cache> { self.experts.as_deref() }
    fn tuner(&self) -> Option<&tune::Tuner> { self.host.is_none().then_some(&self.tuner) }
    fn embedding(&self, id: u32, dst: &mut [f32]) { self.emb.row_into(id as usize, dst); }
    fn needs_history(&self) -> bool { self.mtp.is_some() }
    fn history(&mut self, emb: &[f32], hidden: &[f32]) {
        if let Some(d) = &mut self.mtp { d.history(emb, hidden); }
    }
    fn device_rows(slots: &mut [&mut Self], emb: &[f32], n: usize, first: bool, all: bool) -> Result<Option<Hidden>> {
        Self::gpu_rows(slots, emb, n, first, all)
    }
    fn project(&self, hidden: &[f32], tokens: usize) -> Vec<f32> {
        let t_out = nemo_prof_enabled().then(std::time::Instant::now);
        let out = rows(&self.output, hidden);
        if let Some(t) = t_out {
            static OUT_COUNT: std::sync::atomic::AtomicUsize =
                std::sync::atomic::AtomicUsize::new(0);
            if tokens == 1 && OUT_COUNT.fetch_add(1, Ordering::Relaxed) % 32 == 15 {
                eprintln!(
                    "[nemo-prof n=1] output_head={:.2}ms",
                    t.elapsed().as_secs_f64() * 1e3
                );
            }
        }
        out
    }

    fn host_rows(&mut self, emb_flat: &[f32], n: usize, all: bool) -> Vec<f32> {
        let _busy = self.host.as_ref().map(|h| h.busy());
        let mut s = Vec::with_capacity(n * D);
        for &v in emb_flat {
            s.push([v; 3]);
        }
        crate::engine::forward::host(0..self.layers.len(), |il| {
            let l = &mut self.layers[il];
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
                    let qkv = if n == 1 {
                        mat::matvec_many(&l.qkv, &x, 0)
                    } else {
                        let parts = l.qkv.map(|m| rows(&m, &x));
                        let mut all = Vec::new();
                        for t in 0..n {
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
                let mut experts = || Some(m.run_cpu(&logits, &latent, il, self.experts.as_deref(), &mut self.expert_out));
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
        });
        self.head.apply(if all { &s } else { &s[s.len() - D..] })
    }
}

#[cfg(test)]
mod tests;
