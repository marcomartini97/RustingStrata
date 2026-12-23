//! NemoChonk Nano 95B. Dimensions fixed to the preview checkpoint, validated before inference.
pub mod chat;
pub use chat::NemoChonk;
mod device;
pub mod forward {
    pub use super::{IMAGE, Model as NemoModel, N_EMBD};
}
mod kv;
mod mtp;
use crate::engine::kv::{Kv, OnCard, Parts, Sequence};
use crate::{
    deepseek::mat::{self, Mat},
    gguf::Gguf,
    experts::{Cache, Plan, Table, host::HostCache, tune, ungated::{self, Experts, Reads, Shape, activate}},
    ops::{self, dot, sigmoid},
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
    pub(super) heads: Option<crate::engine::draft::Heads>,
    pub(super) ngrams: Option<crate::engine::draft::Ngrams>,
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
    /// Seconds the GPU and the CPU spent on the experts of the last prompt chunk.
    sides: (f32, f32),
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
            heads: mtp.as_ref().map(|d: &mtp::Drafter| crate::engine::draft::Heads::new(d.depth)),
            ngrams: None,
            mtp,
            pool,
            pipe,
            gpu_guard: std::sync::Arc::new(std::sync::Mutex::new(())),
            expert_out: Vec::new(),
            tuner: tune::Tuner::new(0.62, cpu_frac.map(|f| f as f32)),
            sides: (0., 0.),
            host,
            experts: None,
            locked: None,
            overlap: crate::overlap::nemo_enabled(),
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
            heads: None,
            ngrams: None,
            tuner: self.tuner.clone(),
            sides: (0., 0.),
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
        let Some(h) = self.heads.as_ref().filter(|_| self.pipe.is_some()) else { return 0 };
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

    fn make_expert_room(&self, n: usize) -> Result<()> { self.experts.as_ref().map_or(Ok(()), |c| c.before(n)) }
    fn place_experts(&self, n: usize) -> Result<()> { self.experts.as_ref().map_or(Ok(()), |c| c.after(n)) }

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

    fn step_inner(&mut self, id: u32) -> Result<Vec<f32>> {
        self.kv.toks.push(id);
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
            if slots[0].host.is_none() { slots[0].tuner.took_together(tune::Cost { secs: t.elapsed().as_secs_f32(), units: n as f32, ..Default::default() }); }
            slots[0].place_experts(1)?;
            for (s, &id) in slots.iter_mut().zip(ids) {
                s.kv.toks.push(id);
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
            for s in slots.iter_mut() { s.clear(); }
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
        let lookup = slots[0].experts.clone();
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
                if !l.on_card(&dev, pipe.card_of(il)) || slots.iter().any(|s| matches!(&s.layers[il].mixer, Mixer::Delta(d) if d.disabled)) {
                    return Ok(None);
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
        let share = slots[0].tuner.together() as f64;
        let mut logits = Vec::new();
        let mut latent = Vec::new();
        let mut picks = Vec::new();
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

                let m = slots[0].layers[il].ffn.as_ref().unwrap().moe.as_ref().unwrap();
                let x = &m.experts;
                let copies = share < 1. && host.is_none() && (!x.exl3() || pipe.runs_exl3());
                // None: `routed` is the normalized sum of all experts.
                let mut on_gpu: Option<bool> = None;
                let t_moe = prof.then(std::time::Instant::now);
                let routed = if (copies || x.loaded() > 0) && x.on_gpu() {
                    x.route(&logits, &mut picks);
                    // Tokens of different sequences: each counts like a decoded one.
                    if let Some(t) = &lookup { t.routed(il, 1, picks.iter().map(|r| r.0)); }
                    let split = x.split(&picks, |count, resident| if copies { ungated::heaviest(count, resident, share) } else { vec![] });
                    p_res_exps += split.jobs.len() - split.copied;
                    p_stream_exps += split.copied;
                    p_cpu_exps += split.cpu_experts;
                    let mut y = vec![0.; n * LAT];
                    let mut gpu_ms = 0.0f64;
                    // Experts in VRAM are only queued. Copies take the thread's time.
                    let (any, cpu) = crate::overlap::beside(overlap && split.copied > 0, || {
                        let t = std::time::Instant::now();
                        let any = pipe.run_experts(&dev_mtx.lock().unwrap(), il, x, &split.jobs, n).context("NemoChonk batch GPU experts")?;
                        gpu_ms = t.elapsed().as_secs_f64() * 1e3;
                        Ok(any)
                    }, || x.add_rows(&latent, &picks, &split.cpu, Reads { il, cache: lookup.as_deref(), all: false }, &mut exp_out, &mut y))?;
                    p_moe_cpu += cpu as f64 * 1e3;
                    p_moe_gpu += gpu_ms;
                    on_gpu = Some(any);
                    y
                } else {
                    m.run_cpu(&logits, &latent, il, lookup.as_deref(), &mut exp_out)
                };
                if let Some(t) = t_moe {
                    p_moe_wall += t.elapsed().as_secs_f64() * 1e3;
                }

                {
                    let tf = prof.then(std::time::Instant::now);
                    let dev = dev_mtx.lock().unwrap();
                    pipe.finish_moe(&dev, il, m, &routed, n, on_gpu)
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
            m.kv.toks.extend_from_slice(ids);
            m.forward(ids, images, true)
        };
        let logits = if let Some(pool) = self.pool.clone() {
            pool.install(|| run(self))
        } else {
            run(self)
        };
        if logits.is_err() { self.clear(); }
        logits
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
    /// A chunk of `n` tokens started at `t`: learn from its time where the experts missing from VRAM run best. `sides`:
    /// the seconds the GPU and the CPU spent on experts.
    fn learn_share(&self, n: usize, first: bool, t: std::time::Instant, sides: (f32, f32)) {
        // Nothing to choose with a host cache or an override.
        if self.host.is_some() || self.mtp.is_some() { return; }
        self.tuner.took(n, first, self.chunk_size(), tune::Cost { secs: t.elapsed().as_secs_f32(), units: n as f32, gpu: sides.0, cpu: sides.1 });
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
            let first = self.kv.toks.len() <= ids.len() && t_chunks == 0;
            t_chunks += 1;
            let t = std::time::Instant::now();
            if let Some(got) = self.forward_gpu_pipe(&emb_flat, n, first, self.mtp.is_some())? {
                let sides = std::mem::take(&mut self.sides);
                self.learn_share(n, first, t, sides);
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

    /// `all`: the hidden rows of all `n` tokens, not just the last.
    fn forward_gpu_pipe(&mut self, emb_flat: &[f32], n: usize, first: bool, all: bool) -> Result<Option<Vec<f32>>> {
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
        let (share, fixed) = self.tuner.share(n, first);
        let share = share as f64;
        let rates = if fixed { None } else { self.tuner.fit() };
        let mut timers = Vec::new();
        let out_of_order_prefill = self.overlap;
        let mut logits = Vec::new();
        let mut latent = Vec::new();
        let mut picks = Vec::new();
        let mut prev_card = pipe.first_card();
        // With a share of 0 the experts that VRAM lacks are copied to the GPU, which takes the CPU's picks.
        let mut ahead = if n <= crate::experts::ahead::TOKENS && self.overlap && share > 0.0 && crate::settings::get().gpu_picks {
            pipe.ahead(&dev_mtx.lock().unwrap(), &self.layers, &self.cfg, n)?
        } else { None };
        macro_rules! queue { () => { Queue {
            n, pipe: &*pipe, dev: dev_mtx, layers: &mut self.layers, cfg: &self.cfg,
            lookup: self.experts.as_deref(), out: &mut self.expert_out,
        } } }
        for il in 0..self.layers.len() {
            let card = pipe.card_of(il);
            if card == prev_card && let Some(a) = ahead.as_mut().filter(|a| pipe.queues(&dev_mtx.lock().unwrap(), a, il, &self.layers[il], self.cfg.top, n)) {
                a.layer(il, &mut queue!()).context("NemoChonk queued layer")?;
                continue;
            }
            let t0 = prof.then(std::time::Instant::now);
            // A layer that only launches need not wait for the ones before.
            let l = &self.layers[il];
            let waits = card != prev_card || l.ffn.as_ref().is_some_and(|f| f.moe.is_some()) || !pipe.flows(il, l);
            if let Some(a) = &mut ahead { a.serve(waits, &mut queue!())?; }
            if let Some(t) = t0 { p_moe_wall += t.elapsed().as_secs_f64() * 1e3; }
            let l = &mut self.layers[il];
            if card != prev_card {
                let dev = dev_mtx.lock().unwrap();
                pipe.transfer_streams(&dev, prev_card, card, n)
                    .context("NemoChonk multi-GPU stream transfer")?;
                prev_card = card;
            }
            let has_moe = l.ffn.as_ref().and_then(|f| f.moe.as_ref()).is_some();
            if has_moe {
                let x = &l.ffn.as_ref().unwrap().moe.as_ref().unwrap().experts;
                // Copying an expert reads it from the mapping, past the host cache; and few rows do not pay for a copy.
                let copies = self.tuner.user.is_none_or(|f| f < 1.0) && self.host.is_none() && n >= 32 && (!x.exl3() || pipe.runs_exl3());
                let loaded = x.loaded() > 0;
                let use_hybrid_chunk = n >= 2 && x.on_gpu() && (loaded || copies);
                let use_hybrid_decode = n == 1 && loaded;
                // Staged attention during prefill (n >= 32) runs heavy GPU indexer + Turbo4
                // kernels; overlap it with CPU experts by default.
                let defer_main = out_of_order_prefill && use_hybrid_chunk && n >= 32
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
                // None: `routed` is the normalized sum of all experts.
                let mut on_gpu: Option<bool> = None;
                let t_moe = prof.then(std::time::Instant::now);
                let (mixer, ffn) = (&mut l.mixer, l.ffn.as_ref());
                let m = ffn.unwrap().moe.as_ref().unwrap();
                let x = &m.experts;
                let lookup = self.experts.as_deref();
                let reads = Reads { il, cache: lookup, all: false };
                // What is left of the mixer beside the CPU's experts.
                let attention = |pipe: &device::GpuPipe, mixer: &mut Mixer| -> Result<()> {
                    let wrote = is_attn || defer_main && pipe.enqueue_main(dev_mtx, il, mixer, l.qkv, l.output, ffn, n, self.cfg.top, false).context("NemoChonk staged attention")?;
                    if wrote && let Mixer::Attention(a) = mixer {
                        a.finish_kvi(&*dev_mtx.lock().unwrap().parts[card].be, pipe.kvi_buf(il), n).context("NemoChonk GPU finish_attn_kvi")?;
                    }
                    Ok(())
                };
                let routed = if use_hybrid_chunk {
                    x.route(&logits, &mut picks);
                    if let Some(t) = lookup { t.routed(il, n, picks.iter().map(|r| r.0)); }
                    // On deferred attention layers the GPU also runs the staged attention. Before it is known what
                    // that takes they get no copies, unless the CPU is to get no experts.
                    let mib = x.mib();
                    let split = x.split(&picks, |count, resident| if copies { ungated::to_copy(count, resident, rates.as_ref(), share, mib, defer_main) } else { vec![] });
                    let mut y = vec![0.; n * LAT];
                    p_gpu_hits += split.gpu_picks();
                    p_cpu_misses += split.cpu.len();
                    let gpu = || -> Result<(bool, f64, Option<Box<dyn crate::backend::DeviceTimer>>)> {
                        let t0 = std::time::Instant::now();
                        let start = || if copies && !fixed && (defer_main || !split.jobs.is_empty()) { dev_mtx.lock().unwrap().parts[card].be.device_timer() } else { Ok(None) };
                        // Deferred attention counts as the GPU's work here. The readback of one that already ran does not.
                        let deferred = if defer_main { start()? } else { None };
                        attention(pipe, mixer)?;
                        let mut timer = if defer_main { deferred } else { start()? };
                        let any = pipe.run_experts(&dev_mtx.lock().unwrap(), il, x, &split.jobs, n).context("NemoChonk GPU experts")?;
                        let ms = t0.elapsed().as_secs_f64() * 1e3;
                        if let Some(t) = &mut timer { t.stop()?; }
                        Ok((any, ms, timer))
                    };
                    let cpu = || x.add_rows(&latent, &picks, &split.cpu, reads, &mut self.expert_out, &mut y);
                    let ((any, gms, timer), cpu_secs) = crate::overlap::beside(self.overlap && (defer_main || !split.jobs.is_empty()), gpu, cpu)?;
                    if let Some(t) = timer {
                        timers.push((t, tune::Ran {
                            cpu_secs, cpu_work: split.cpu.len() as f32 * mib,
                            gpu_secs: 0., gpu_work: split.gpu_picks() as f32 * mib, copied: split.copied as f32 * mib, attention: defer_main,
                        }));
                    }
                    p_moe_cpu += cpu_secs as f64 * 1e3;
                    p_moe_gpu += gms;
                    attn_done = true;
                    on_gpu = Some(any);
                    y
                } else if use_hybrid_decode {
                    x.route(&logits, &mut picks);
                    if let Some(t) = lookup { t.routed(il, 1, picks.iter().map(|r| r.0)); }
                    let (held, missed, copied) = x.split_token(&picks, if self.host.is_none() { share } else { 1. });
                    p_gpu_hits += held.len() - copied;
                    p_cpu_misses += missed.len() + copied;
                    let mut y = vec![0.; LAT];
                    // Queueing takes the GPU experts no CPU time to speak of.
                    let t0 = std::time::Instant::now();
                    attention(pipe, mixer)?;
                    pipe.run_token(&dev_mtx.lock().unwrap(), il, x, &held).context("NemoChonk GPU experts")?;
                    p_moe_gpu += t0.elapsed().as_secs_f64() * 1e3;
                    let t0 = std::time::Instant::now();
                    x.add_rows(&latent, &picks, &missed, reads, &mut self.expert_out, &mut y);
                    p_moe_cpu += t0.elapsed().as_secs_f64() * 1e3;
                    attn_done = true;
                    on_gpu = Some(!held.is_empty());
                    y
                } else {
                    m.run_cpu(&logits, &latent, il, lookup, &mut self.expert_out)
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
                    pipe.finish_moe(&dev, il, m, &routed, n, on_gpu)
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
        let t0 = prof.then(std::time::Instant::now);
        if let Some(a) = &mut ahead { a.serve(true, &mut queue!())?; }
        if let Some(t) = t0 { p_moe_wall += t.elapsed().as_secs_f64() * 1e3; }
        if let Some(a) = &ahead {
            p_gpu_hits += a.hits;
            p_cpu_misses += a.misses;
            p_moe_cpu += a.cpu_ms;
            p_prep += a.queue_ms;
        }
        let dev = dev_mtx.lock().unwrap();
        let last = if all {
            pipe.finish_all(&dev, n)
        } else {
            pipe.finish_last(&dev, n)
        }.context("NemoChonk GPU head")?;
        if let Some(mut a) = ahead {
            a.rows(&dev, |il, row| if let Mixer::Attention(t) = &mut self.layers[il].mixer { t.keep_queued(row, n); }).context("NemoChonk K/V rows")?;
            pipe.keep_ahead(a);
        }
        if !timers.is_empty() {
            let mut ran = Vec::with_capacity(timers.len());
            for (t, r) in timers { ran.push(tune::Ran { gpu_secs: t.elapsed()?.as_secs_f32(), ..r }); }
            self.sides = ran.iter().fold((0., 0.), |(g, c), r| (g + r.gpu_secs, c + r.cpu_secs));
            self.tuner.learn(&ran);
        }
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
    use crate::experts::card;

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
            prefix: OnCard::default(),
            mirror: OnCard::default(),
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
        crate::engine::use_gpu();
        let path = std::env::var("STRATA_NEMO_MODEL")?;
        let g = Gguf::open(path.as_ref())?;
        let mut m = Model::new(&g)?;
        let mut run = |overlap| {
            m.clear();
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
        crate::engine::use_gpu();
        let path = std::env::var("STRATA_NEMO_MODEL")?;
        let g = Gguf::open(path.as_ref())?;
        let mut m = Model::new(&g)?;
        let ids = [1, 3, 2000];
        let batch = m.prefill(&ids);
        m.clear();
        let mut single = vec![];
        for id in ids {
            single = m.step(id);
        }
        assert!(batch.iter().chain(&single).all(|x| x.is_finite()));
        assert_eq!(ops::argmax(&batch), ops::argmax(&single));
        let err = batch.iter().zip(&single).map(|(x, y)| (x - y).abs()).fold(0., f32::max);
        if mat::dev_info().is_none() {
            assert!(err < 0.05, "max logit difference {err}");
            return Ok(());
        }
        // On a GPU, attention reads several tokens with another kernel than one (f16 inputs on tensor cores), and the int8
        // inputs of later layers amplify that. An RTX 2080 gives a divergence of 0.0075 here, and 0.008 between steps whose
        // embeddings differ by one part in a million.
        let log_p = |l: &[f32]| -> Vec<f64> {
            let top = l.iter().copied().fold(f32::MIN, f32::max) as f64;
            let sum = l.iter().map(|&x| (x as f64 - top).exp()).sum::<f64>().ln();
            l.iter().map(|&x| x as f64 - top - sum).collect()
        };
        let kl: f64 = log_p(&single).iter().zip(log_p(&batch)).map(|(p, q)| p.exp() * (p - q)).sum();
        eprintln!("max logit difference {err}, KL divergence {kl:.4}");
        assert!(kl < 0.02, "KL divergence {kl}, max logit difference {err}");
        Ok(())
    }

    /// `--gpu-picks` only moves the choice of the experts: every token must come out as when the CPU picks them.
    #[test]
    #[ignore = "set STRATA_NEMO_GGUF and run alone with a GPU"]
    fn checkpoint_gpu_picks_match_cpu_picks() -> Result<()> {
        crate::engine::use_gpu();
        crate::settings::update(|s| s.gpu_picks = true);
        let g = Gguf::open(std::env::var("STRATA_NEMO_GGUF")?.as_ref())?;
        let tok = crate::tokenizer::Tokenizer::from_gguf(&g)?;
        let mut m = Model::for_inference(&g)?;
        let ids = tok.encode("The lighthouse keeper climbed the stairs every evening and lit the lamp before the ships came home. \
            fn main() { let mut map = HashMap::new(); map.insert(1, 2); } Il gatto dorme sul tetto mentre piove, e nessuno lo \
            sveglia prima che la cena sia pronta in tavola, neppure quando arrivano gli ospiti dalla campagna.")?;
        // Experts change places between queued tokens.
        let vram = m.experts.clone().context("no expert cache")?;
        let vram = vram.vram.as_ref().context("no VRAM for experts")?;
        let before = vram.lock().unwrap().swaps;
        for i in 0..160 { m.try_step((i * 31 + 7) * 97 % 60_000)?; }
        assert!(vram.lock().unwrap().swaps > before, "no expert moved");
        crate::settings::update(|s| s.fixed_experts = true);
        let moe = m.layers.iter().filter(|l| l.ffn.as_ref().is_some_and(|f| f.moe.is_some())).count();
        let long: Vec<u32> = ids.iter().cycle().enumerate().map(|(i, &t)| if i % 7 == 3 { (i as u32 * 97 + 13) % 60_000 } else { t }).take(m.cfg.top - 8).chain(ids[..40].iter().copied()).collect();
        // The second text passes the length from which attention picks its rows.
        for (what, ids, start) in [("short", &ids, 40), ("long", &long, m.cfg.top - 8)] {
            // The first long text takes VRAM from the experts for its K/V rows; those that leave round differently.
            m.clear();
            m.prefill(&ids[..start]);
            for &t in &ids[start..] { m.step(t); }
            let mut runs = vec![];
            for on in [true, true, false, false] {
                crate::settings::update(|s| s.gpu_picks = on);
                m.clear();
                m.prefill(&ids[..start]);
                let mut all = 0;
                runs.push(ids[start..].iter().map(|&t| {
                    let y = m.step(t);
                    let (hits, misses) = m.pipe.as_ref().unwrap().lock().unwrap().queued().unwrap();
                    all += (hits + misses == moe * m.cfg.n_used) as usize;
                    y
                }).collect::<Vec<_>>());
                // The first token of a text and the first long one still take the CPU's path in places.
                assert!(!on || all + 2 >= ids.len() - start, "{what}: every layer was queued for only {all} tokens");
            }
            // Activations are rounded to 8 bits in every layer: weights off by a millionth already move the logits by 1% to 4%.
            let rel = |a: &[f32], b: &[f32]| (a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / dot(a, a)).sqrt();
            let pairs = || runs[2].iter().zip(&runs[1]);
            let mean = pairs().map(|(c, g)| rel(c, g)).sum::<f32>() / runs[2].len() as f32;
            let same = pairs().filter(|(c, g)| ops::argmax(c) == ops::argmax(g)).count();
            eprintln!("{what}: mean difference {mean}, {same} of {} tokens the same", runs[2].len());
            assert!(mean < 0.05 && same * 10 >= runs[2].len() * 9, "{what}: mean difference {mean}, {same} of {} tokens the same", runs[2].len());
            let first = |a: &[Vec<f32>], b: &[Vec<f32>]| a.iter().zip(b).position(|(a, b)| a != b);
            eprintln!("{what}: repeats differ from token {:?} (GPU picks), {:?} (CPU picks)", first(&runs[0], &runs[1]), first(&runs[2], &runs[3]));
            assert!(runs[0] == runs[1], "{what}: queued layers repeat exactly");
        }
        Ok(())
    }

    /// Batched decode on the real weights: a sequence must not depend on what it shares the batch with, and must stay
    /// as close to its own steps as the same tokens read as one prompt do (other kernels, other rounding).
    #[test]
    #[ignore = "set STRATA_NEMO_GGUF and run alone with a GPU"]
    fn checkpoint_step_batch_matches_solo() -> Result<()> {
        // The CPU's share would change between the runs that are compared, and with it their rounding.
        crate::settings::update(|s| s.fixed_experts = true);
        crate::engine::use_gpu();
        let g = Gguf::open(std::env::var("STRATA_NEMO_GGUF")?.as_ref())?;
        let tok = crate::tokenizer::Tokenizer::from_gguf(&g)?;
        let mut a = Model::new(&g)?;
        assert!(a.layers_off_card().is_empty(), "the weights do not fit: the batched path would not run");
        assert_eq!(crate::engine::slots::forks(&mut a, 1).len(), 1);
        let mut b = a.new_slot();
        let texts = ["The lighthouse keeper climbed the stairs every evening and lit the lamp before the ships",
            "A hash map stores each key in a bucket. To find a key, it computes the hash of the key and then looks"];
        let ids: Vec<Vec<u32>> = texts.iter().map(|t| tok.encode(t)).collect::<Result<_>>()?;
        let err = |x: &[f32], w: &[f32]| (x.iter().zip(w).map(|(x, y)| (x - y).powi(2)).sum::<f32>() / dot(w, w)).sqrt();
        const N: usize = 4;
        let (mut solo, mut noise) = (vec![], 0f32);
        for p in &ids {
            let at = p.len() - N;
            a.clear();
            a.prefill(&p[..at]);
            let steps: Vec<_> = p[at..].iter().map(|&t| a.step(t)).collect();
            for (k, w) in steps.iter().enumerate() {
                a.clear();
                let e = err(&a.prefill(&p[..=at + k]), w);
                eprintln!("prompt against steps: relative RMS {e}");
                noise = noise.max(e);
            }
            solo.push(steps);
        }
        // Rows of the batch (x, y), step by step.
        let mut pair = |x: usize, y: usize| -> Result<Vec<Vec<Vec<f32>>>> {
            let at = [x, y].map(|i| ids[i].len() - N);
            a.clear();
            b.clear();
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
    #[ignore = "set STRATA_NEMO_GGUF and run alone with a GPU"]
    fn checkpoint_experts_follow_the_routing() -> Result<()> {
        crate::engine::use_gpu();
        let path = std::env::var("STRATA_NEMO_GGUF")?;
        let g = Gguf::open_with_moe_options(path.as_ref(), crate::gguf::MoeOptions { arena: true, exl3_dense: true, ..Default::default() })?;
        let tok = crate::tokenizer::Tokenizer::from_gguf(&g)?;
        let mut m = Model::for_inference(&g)?;
        let cache = m.experts.clone().context("no expert cache")?;
        let vram = cache.vram.as_ref().context("no VRAM for experts")?;
        let check = |m: &Model| { let _ = m; vram.lock().unwrap().check(&mat::dev::get().unwrap().lock().unwrap()) };
        let ids = tok.encode("The lighthouse keeper climbed the stairs every evening and lit the lamp before the ships \
            came home. fn main() { let mut map = HashMap::new(); map.insert(1, 2); } Il gatto dorme sul tetto mentre \
            piove, e nessuno lo sveglia prima che la cena sia pronta in tavola.")?;
        let err = |x: &[f32], w: &[f32]| (x.iter().zip(w).map(|(x, y)| (x - y).powi(2)).sum::<f32>() / dot(w, w)).sqrt();
        const START: usize = 34;
        // Another text in between, whose experts take the place of the first ones.
        let other: Vec<u32> = ids.iter().rev().map(|&t| (t * 31 + 7) % 60_000).cycle().take(160).collect();
        let run = |m: &mut Model, checked: bool| -> Result<Vec<Vec<f32>>> {
            m.clear();
            m.prefill(&ids[..START]);
            if checked { check(m)?; }
            ids[START..].iter().enumerate().map(|(i, &t)| {
                let y = m.try_step(t)?;
                if checked && i % 8 == 7 { check(m)?; }
                Ok(y)
            }).collect()
        };
        let first = run(&mut m, true)?;
        m.clear();
        for (i, &t) in other.iter().enumerate() { m.try_step(t)?; if i % 32 == 31 { check(&m)?; } }
        let hot = [first, run(&mut m, true)?];
        let (count, bytes) = vram.lock().unwrap().usage();
        eprintln!("{count} experts in {} MiB, {} copies", bytes >> 20, vram.lock().unwrap().swaps);
        ensure!(count > 100 && vram.lock().unwrap().swaps > count + 100, "too few experts were replaced to test it");
        // The experts themselves, on the CPU and on the GPU, against the same sum without any rounding of the input.
        {
            let dev = mat::dev::get().unwrap().lock().unwrap();
            let mut pipe = m.pipe.as_ref().unwrap().lock().unwrap();
            let mut worst = [0f32; 2];
            for (il, l) in m.layers.iter().enumerate() {
                let Some(x) = l.ffn.as_ref().and_then(|f| f.moe.as_ref()).map(|m| &m.experts) else { continue };
                let held: Vec<_> = x.table.lock().unwrap().exps.iter().enumerate().filter_map(|(e, i)| Some((e, (*i)?)).map(|(e, i)| (e, [i[0], i[1]]))).take(10).collect();
                if held.is_empty() { continue; }
                let latent: Vec<f32> = (0..LAT).map(|i| ((i * 37 + il * 11) % 101) as f32 / 50. - 1.).collect();
                let routes: Vec<(usize, f32)> = held.iter().enumerate().map(|(j, h)| (h.0, 0.05 + 0.02 * j as f32)).collect();
                x.stack(il, 0).in_ram(held.iter().map(|h| h.0), m.cfg.n_expert)?;
                let mut want = vec![0f32; LAT];
                for &(e, w) in &routes {
                    let mut a = exact(&x.up.expert_host(e, m.cfg.n_expert), &latent);
                    activate(&mut a);
                    for (o, v) in want.iter_mut().zip(exact(&x.down.expert_host(e, m.cfg.n_expert), &a)) { *o += w * v; }
                }
                let order: Vec<usize> = (0..routes.len()).collect();
                let x = &Experts { shape: Shape { n_used: routes.len(), ..x.shape }, ..x.clone() };
                let mut out = vec![];
                let mut cpu = vec![0f32; LAT];
                x.add_rows(&latent, &routes, &order, Reads { il, cache: None, all: false }, &mut out, &mut cpu);
                // Every other one copied from RAM, as for an expert that is not in VRAM.
                let on: Vec<_> = held.iter().zip(&routes).enumerate().map(|(j, (h, r))| (if j % 2 == 0 {
                    card::Held::Slot(h.1)
                } else {
                    card::Held::Copy(x.get(h.0))
                }, r.1)).collect();
                let gpu = pipe.sums_of(&dev, il, x, &latent, |p| p.run_token(&dev, il, x, &on))?;
                for (w, y) in worst.iter_mut().zip([&cpu, &gpu]) { *w = w.max(err(y, &want)); }
                // A prompt chunk: most experts are copied, some for many tokens, some for a few.
                let (n, k) = (96, m.cfg.n_used);
                let latent: Vec<f32> = (0..n * LAT).map(|i| ((i * 37 + il * 11 + i / 97) % 101) as f32 / 50. - 1.).collect();
                let route = |t: usize, j: usize| (match j { 0 => held[t % held.len()].0, 1 => 7, _ => (t / 3 * k * 5 + j * 29) % m.cfg.n_expert }, 0.02 + 0.01 * j as f32);
                let routes: Vec<_> = (0..n * k).map(|i| route(i / k, i % k)).collect();
                x.stack(il, 0).in_ram(routes.iter().map(|r| r.0), m.cfg.n_expert)?;
                let x = &m.layers[il].ffn.as_ref().unwrap().moe.as_ref().unwrap().experts;
                let jobs = x.split(&routes, |count, on| ungated::heaviest(count, on, 0.)).jobs;
                let mut want = vec![0f32; n * LAT];
                if il % 9 == 3 {
                    let parts: Vec<Vec<f32>> = routes.par_iter().enumerate().map(|(i, &(e, w))| {
                        let mut a = exact(&x.up.expert_host(e, m.cfg.n_expert), &latent[i / k * LAT..][..LAT]);
                        activate(&mut a);
                        exact(&x.down.expert_host(e, m.cfg.n_expert), &a).iter().map(|v| v * w).collect()
                    }).collect();
                    for (i, y) in parts.iter().enumerate() { for (o, v) in want[i / k * LAT..].iter_mut().zip(y) { *o += v; } }
                    let got = pipe.sums_of(&dev, il, x, &latent, |p| p.run_experts(&dev, il, x, &jobs, n).map(drop))?;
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
        let held: Vec<(usize, usize)> = m.layers.iter().enumerate().filter_map(|(il, l)| Some((il, &l.ffn.as_ref()?.moe.as_ref()?.experts)))
            .flat_map(|(il, x)| x.table.lock().unwrap().exps.iter().enumerate().filter(|x| x.1.is_some()).map(|x| (il, x.0)).collect::<Vec<_>>()).collect();
        let bytes = |il: usize, e: usize| {
            m.layers[il].ffn.as_ref().unwrap().moe.as_ref().unwrap().experts.get(e).map(|w| w.data)
        };
        vram.lock().unwrap().free_again();
        let gone = held.iter().filter(|&&(il, e)| bytes(il, e)[0][8192..16384].iter().all(|&b| b == 0)).count();
        eprintln!("{gone} of {} experts in VRAM only", held.len());
        ensure!(gone == held.len() || g.anon_spans().is_empty(), "experts in VRAM kept their RAM");
        vram.lock().unwrap().empty(&mut mat::dev::get().unwrap().lock().unwrap())?;
        check(&m)?;
        assert_eq!(vram.lock().unwrap().usage(), (0, 0));
        for &(il, e) in &held { cache.in_ram(il, [e])?; }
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
        m.tuner.user = Some(1.);
        let cold = run(&mut m, false)?;
        assert_eq!(vram.lock().unwrap().usage(), (0, 0));
        if m.layers.iter().filter_map(|l| l.ffn.as_ref()?.moe.as_ref()).any(|x| x.experts.exl3()) {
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
            m.clear();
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
        let exp_tbl = Table::new(256);
        let m0 = Model {
            cfg: Config {
                n_layer: 2,
                n_vocab: 0,
                n_expert: 4,
                n_used: 2,
                n_ctx: 128,
                scale: 1.0,
                logit_bias: false,
                top: 64,
            },
            kv: Kv::of(vec![1, 2, 3]),
            emb: dummy(4, D),
            head: Read { w: vec![1.; 3], norm: vec![1.; D] },
            output: dummy(4, D),
            layers: vec![
                Layer {
                    res: Residual { read: Read { w: vec![1.; 3], norm: vec![1.; D] }, mix: vec![0.; 9], write: vec![1.; 3] },
                    qkv: [dummy(4, 4), dummy(4, 4), dummy(4, 4)],
                    output: dummy(4, 4),
                    mixer: Mixer::Delta(Delta {
                        resident: OnCard::default(),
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
                        prefix: OnCard::default(),
                        mirror: OnCard::default(),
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
                            read: Read { w: vec![1.; 3], norm: vec![1.; D] },
                            router: dummy(4, 4),
                            compress: dummy(4, 4),
                            expand: dummy(4, 4),
                            norm: vec![1.; LAT],
                            experts: Experts {
                                shape: Shape { input: 4, hidden: 4, output: 4, n_expert: 4, n_used: 1, scale: 1., logit_bias: false },
                                up: dummy(4, 4),
                                down: dummy(4, 4),
                                bias: vec![0.; 4],
                                table: std::sync::Arc::clone(&exp_tbl),
                                mapped: false,
                            },
                        }),
                    }),
                },
            ],
            layer_card: vec![0, 1],
            host: None,
            experts: None,
            locked: None,
            overlap: true,
            pool: None,
            pipe: None,
            gpu_guard: std::sync::Arc::new(std::sync::Mutex::new(())),
            expert_out: vec![5.; 16],
            mtp: None,
            heads: None,
            ngrams: None,
            tuner: tune::Tuner::new(0.62, Some(0.6)),
            sides: (0., 0.),
        };

        assert_eq!(m0.reusable(&[1, 2, 3, 4]), 3);
        assert_eq!(m0.reusable(&[1, 2, 3]), 0);
        assert_eq!(m0.reusable(&[1, 2, 9, 4]), 0);
        assert_eq!(m0.layer_cards(), &[0, 1]);

        let m1 = m0.new_slot();
        assert!(m1.kv.toks.is_empty());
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
        assert!(std::sync::Arc::ptr_eq(&exp_tbl, &m1_exp.experts.table));
    }
}
