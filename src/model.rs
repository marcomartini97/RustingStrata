//! CPU reference forward and the optional integer matvec and batched prefill paths.

use crate::config::{DFlashConfig, Eagle3Config, LayerKind, ModelConfig};
use crate::gguf::Gguf;
use crate::ops;
use crate::cpu_moe::{self, Q8K};

use std::cell::OnceCell;
use rayon::prelude::*;
use crate::weights::{Tensor, Weights};
use anyhow::Context;
use std::collections::HashMap;
use std::path::Path;

mod attention;
mod delta;
#[cfg(all(test, target_arch = "x86_64", target_feature = "avx2"))]
mod delta_avx2;

/// Dense LoRA targets that the CUDA GPU path applies at run time (`lora_rows`) instead of baking F32 copies.
pub fn gpu_runtime_lora_target(name: &str) -> bool {
    name.ends_with(".attn_output.weight")
        || name.ends_with(".ssm_out.weight")
        || name.ends_with(".ffn_down_shexp.weight")
        || name.ends_with(".ffn_down.weight")
        || name.ends_with(".ple_value.weight")
}

#[derive(Clone)]
pub struct LoraEntry {
    pub rank: usize,
    pub in_dim: usize,
    pub out_dim: usize,
    pub n_expert: usize,
    pub a: Vec<Vec<f32>>,
    pub b: Vec<Vec<f32>>,
}

#[derive(Clone)]
pub struct Lora {
    pub scale: f32,
    pub alpha: f32,
    pub entries: HashMap<String, LoraEntry>,
}

pub struct Model<'a> {
    pub cfg: ModelConfig,
    pub w: Weights<'a>,
    pub loras: Vec<Lora>,
    pub draft_model: Option<Box<Model<'a>>>,
    ple: Option<Ple>,
    fast_matvec: bool,
    #[cfg(target_feature = "avx2")]
    packed: cpu_moe::packed::Cache,
    /// Fast CPU path: LoRA deltas added at run time instead of baked, keyed by the base tensor's data address.
    lora_rt: HashMap<usize, Vec<RtLora>>,
    /// LFM3 `rope_freqs`: per-pair divisors of the full-attention RoPE angles (1e30 leaves a pair unrotated, which
    /// is how the file encodes partial rotation). Empty for the other architectures.
    rope_freqs: Vec<f32>,
    /// Precomputed 1-D RoPE inverse frequencies `base^(-2i / n_rot)` for `i in 0..n_rot/2`.
    rope_inv_freq: Vec<f64>,
    /// Host copies of the routed experts the fused CPU kernels read, when the model exceeds RAM (`host_cache`).
    host: std::sync::OnceLock<Option<crate::host_cache::HostCache>>,
    /// RAM tier of a file-backed PLE n-gram table (`ngram_cache`).
    ngram: std::sync::OnceLock<Option<crate::ngram_cache::NgramCache>>,
}

/// One adapter on one matrix: y += mult * B (A x), with A `rank` x `in` and B `out` x `rank` (row-major).
struct RtLora { mult: f32, rank: usize, a: Vec<f32>, b: Vec<f32> }

/// Select with an optional ranking bias; the selected weights always use the unbiased probabilities.
fn select_experts(p: &[f32], bias: Option<&[f32]>, k: usize, extra_scale: f32) -> Vec<(usize, f32)> {
    let top = match bias {
        Some(bias) => {
            assert_eq!(bias.len(), p.len(), "router bias length");
            let selection: Vec<_> = p.iter().zip(bias).map(|(v, b)| v + b).collect();
            ops::top_k(&selection, k)
        }
        None => ops::top_k(p, k),
    };
    let sum = top.iter().map(|&e| p[e]).sum::<f32>().max(6.103515625e-5);
    let mut scale = 1.0 / sum;
    if extra_scale != 0.0 { scale *= extra_scale; }
    top.into_iter().map(|e| (e, p[e] * scale)).collect()
}

impl Model<'_> {
    /// The host expert cache of a MoE model larger than RAM (`HostCache::for_model`), made on first use. It holds
    /// the routed experts of the layers the fused CPU kernels run (`cpu_moe::fused_experts_supported`).
    pub(crate) fn host_cache(&self) -> Option<&crate::host_cache::HostCache> {
        self.host.get_or_init(|| {
            let (c, n) = (&self.cfg, self.cfg.n_expert);
            if n == 0 || self.w.g.moe.no_fused { return None; }
            let lens = (0..=c.n_layer).filter(|&il| c.is_moe_layer(il) && cpu_moe::fused_experts_supported(self, il))
                .flat_map(|il| ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"].map(|s| self.w.layer(il, s).map_or(0, |t| t.data.len() / n)))
                .filter(|&len| len > 0).flat_map(|len| std::iter::repeat_n(len, n)).collect::<Vec<_>>();
            crate::host_cache::HostCache::for_model(self.w.g, &lens, "MoE")
        }).as_ref()
    }

    /// The RAM tier of the PLE n-gram table (`ngram_cache::NgramCache`), made on first use: when the model has a
    /// file-backed table. Its LUT is saved beside the expert profiles.
    pub fn ngram_cache(&self) -> Option<&crate::ngram_cache::NgramCache> {
        self.ngram.get_or_init(|| {
            self.ple.as_ref()?;
            let name = "per_layer_token_embd.weight";
            let t = self.w.get(name).ok()?;
            let (path, at) = [Some(self.w.g), self.w.aux_g].into_iter().flatten()
                .find_map(|g| g.tensors.get(name).map(|i| g.file_of(i)).filter(|(p, at)| {
                    // The mapped bytes must be this file's: a table read into memory (`--arena`) needs no tier.
                    std::fs::metadata(p).is_ok_and(|m| m.len() >= at + t.data.len() as u64)
                }))?;
            if self.w.g.anon_spans().iter().any(|&(a, n)| { let b = t.data.as_ptr() as usize; b < a + n && a < b + t.data.len() }) { return None; }
            let lut = crate::expert_cache::cache_dir().join(format!("ngram-{}-{}x{}.f32", self.cfg.arch, t.rows, t.cols));
            crate::ngram_cache::NgramCache::new(t.data, path, at, Some(lut))
        }).as_ref()
    }

    /// Use `cache` as the host expert cache (tests: a model that fits in RAM never makes one).
    #[cfg(test)]
    pub(crate) fn set_host_cache(&self, cache: crate::host_cache::HostCache) {
        assert!(self.host.set(Some(cache)).is_ok(), "host cache already set");
    }

    /// Host memory this process owns outright: baked/synthesized tensors and LoRA factors. The mmapped GGUF is
    /// evictable page cache and is not counted, so models larger than RAM still load.
    pub fn ram_estimate(&self) -> usize {
        let lora: usize = self.loras.iter().flat_map(|l| l.entries.values())
            .map(|e| (e.a.iter().map(|v| v.len()).sum::<usize>() + e.b.iter().map(|v| v.len()).sum::<usize>()) * 4).sum();
        let dm = self.draft_model.as_ref().map_or(0, |d| d.ram_estimate());
        let total = self.w.built.values().map(|t| t.data.len()).sum::<usize>() + lora + dm;
        #[cfg(target_feature = "avx2")]
        let total = total + self.packed.bytes;
        total
    }
}

/// qwen4exp per-layer embedding (PLE): n-gram hash constants from the GGUF.
/// Tokens per `ple_page_batches` batch.
pub(crate) const PLE_AHEAD_BATCH: usize = 256;

struct Ple { mult: Vec<u64>, off: Vec<u64>, vocab: Vec<u64>, eos: i64, heads_per_ngram: usize, direct: Option<crate::weights::DirectRows> }

// PLE geometry, checked against the GGUF at load: n-grams up to 3 tokens, `heads_per_ngram` hash heads per n-gram order,
// a 4-tap causal conv dilated by the n-gram size, so it reads rows t-9, t-6, t-3, t.
const PLE_NGRAM: usize = 3;
const PLE_KERNEL: usize = 4;
const PLE_HIST: usize = (PLE_KERNEL - 1) * PLE_NGRAM;
/// QSA: cells per pooled indexer key.
const QSA_POOL: usize = 4;

pub enum LayerState {
    /// conv: last (ssm_conv - 1) inputs per channel, oldest first; s: dt_rank x head_v x head_k (empty for an LFM3
    /// short convolution).
    /// Fast CPU keeps each head in value tiles (see `delta`); resume a state with the model that filled it.
    Recurrent { conv: Vec<f32>, s: Vec<f32> },
    /// k, v: pos x n_head_kv x head_dim; ik: pos x idx_head_dim QSA keys (empty without an indexer).
    /// Fast CPU stores the pooled key in the last row of each complete indexer block.
    Attn { k: Vec<f32>, v: Vec<f32>, ik: Vec<f32> },
}

pub struct State {
    pub layers: Vec<LayerState>,
    pub pos: usize,
    /// M-RoPE positions for the next token: `[t, y, x, z]`. Text tokens use `pos` in all four slots.
    pub rope_pos: [i32; 4],
    /// qwen4exp PLE: the last PLE_HIST normalized rows (hc * n_embd each, oldest first), and the two previous
    /// tokens (newest first, -1 for none) for the n-gram hash.
    pub ple_hist: Vec<f32>,
    pub ple_prev: [i64; 2],
}

impl State {
    pub fn new(c: &ModelConfig) -> State {
        let channels = c.ssm_d_inner + 2 * c.ssm_n_group * c.ssm_d_state;
        let layers = c.layers.iter()
            .map(|k| match k {
                LayerKind::Delta => LayerState::Recurrent {
                    conv: vec![0.0; (c.ssm_conv - 1) * channels],
                    s: vec![0.0; c.ssm_dt_rank * c.ssm_dv() * c.ssm_d_state],
                },
                LayerKind::Attn => LayerState::Attn { k: Vec::new(), v: Vec::new(), ik: Vec::new() },
                // LFM3 short convolution: the last (conv_l - 1) gated inputs; no recurrent matrix.
                LayerKind::Conv => LayerState::Recurrent { conv: vec![0.0; (c.conv_l - 1) * c.n_embd], s: Vec::new() },
            })
            .collect();
        let ple = if c.n_embd_ple > 0 { PLE_HIST * c.hc_n * c.n_embd } else { 0 };
        State { layers, pos: 0, rope_pos: [0; 4], ple_hist: vec![0.0; ple], ple_prev: [-1, -1] }
    }
}

/// MTP draft state: the KV cache of the nextn block.
pub struct Mtp { pub kv: LayerState, pub pos: usize }

impl Default for Mtp {
    fn default() -> Mtp { Mtp { kv: LayerState::Attn { k: Vec::new(), v: Vec::new(), ik: Vec::new() }, pos: 0 } }
}

impl<'a> Model<'a> {
    fn integer_kernel(&self, t: &Tensor) -> Option<fn(&[u8], &[Q8K]) -> f32> {
        let block = cpu_moe::affine_block_elems(t.ty).unwrap_or(256);
        if self.fast_matvec && t.cols % block == 0 { cpu_moe::int_dot(t.ty) } else { None }
    }

    fn mv(&self, t: &Tensor, x: &[f32]) -> Vec<f32> {
        self.mv_cached(t, x, &OnceCell::new())
    }

    fn mv_cached(&self, t: &Tensor, x: &[f32], activation: &OnceCell<Vec<Q8K>>) -> Vec<f32> {
        assert_eq!(t.cols, x.len());
        let mut y = vec![0.0; t.rows];
        self.mv_base(t, x, activation, &mut y);
        self.lora_add(t, x, &mut y);
        y
    }

    fn mv_base(&self, t: &Tensor, x: &[f32], activation: &OnceCell<Vec<Q8K>>, y: &mut [f32]) {
        if let Some(dot) = self.integer_kernel(t) {
            let xq = activation.get_or_init(|| cpu_moe::quantize_q8k(x));
            #[cfg(target_feature = "avx2")]
            if let Some(p) = self.packed.get(t) { return p.mv(xq, t.scale, y); }
            cpu_moe::matvec_q8k(t, xq, y, dot);
        } else if self.fast_matvec {
            t.matmul(x, 1, y);
        } else {
            t.matvec(x, y);
        }
    }

    /// `mv` of each row of `xs`, with its bits; matrices on the same input share `xq`, its quantization.
    fn mm(&self, t: &Tensor, xs: &[Vec<f32>], xq: &OnceCell<Vec<Vec<Q8K>>>) -> Vec<Vec<f32>> {
        if !self.fast_matvec || xs.len() <= 1 {
            return xs.iter().map(|x| self.mv(t, x)).collect();
        }
        let mut ys = self.mm_base(t, xs, xq);
        for (x, y) in xs.iter().zip(&mut ys) { self.lora_add(t, x, y); }
        ys
    }

    fn mm_base(&self, t: &Tensor, xs: &[Vec<f32>], xq: &OnceCell<Vec<Vec<Q8K>>>) -> Vec<Vec<f32>> {
        if let Some(dot) = self.integer_kernel(t) {
            let xq = xq.get_or_init(|| xs.par_iter().map(|x| cpu_moe::quantize_q8k(x)).collect());
            #[cfg(target_feature = "avx2")]
            if let Some(p) = self.packed.get(t) { return p.mm(xq, t.scale); }
            cpu_moe::matmul_q8k(t, xq, dot)
        } else {
            // Any format with a row decoder can batch here. Decode each row only once.
            let input: Vec<f32> = xs.iter().flatten().copied().collect();
            let mut out = vec![0.0; xs.len() * t.rows];
            t.matmul(&input, xs.len(), &mut out);
            out.chunks_exact(t.rows).map(<[f32]>::to_vec).collect()
        }
    }

    /// Multiple PLE layers update one history ring in token order. Keep those models and mHC on the step path.
    fn batched_prefill(&self) -> bool {
        self.cfg.mhc_streams == 0 && (self.ple.is_none() ||
            (0..self.cfg.n_layer).filter(|&il| self.w.layer(il, "ple_key.weight").is_ok()).nth(1).is_none())
    }

    /// Maximum CPU batch size in tokens. Zero denotes the step-only path.
    pub fn cpu_prefill_chunk(&self) -> usize {
        if !self.batched_prefill() { return 0; }
        std::env::var("STRATA_CPU_PREFILL_CHUNK").ok().and_then(|v| v.parse().ok()).filter(|&n: &usize| n > 0).unwrap_or(32)
    }

    /// Actual allocation for persistent CPU projection tiles, after the memory limit.
    pub fn cpu_packed_bytes(&self) -> usize {
        #[cfg(target_feature = "avx2")]
        { self.packed.bytes }
        #[cfg(not(target_feature = "avx2"))]
        { 0 }
    }

    /// Feed `tokens` as `step` would one at a time and return the logits after the last one, with the same bits and
    /// the same state. Where `batched_prefill` holds, each layer runs a chunk of tokens at once: every matrix reads
    /// its rows once for the chunk, and only the recurrence and the attention over the cache go token by token.
    /// `done(n)` after every n tokens fed.
    pub fn prefill(&self, st: &mut State, tokens: &[u32], done: &mut dyn FnMut(usize)) -> Vec<f32> {
        self.prefill_inner(st, tokens, done, true)
    }

    /// Advance to a checkpoint inside a longer prompt. Skip the vocabulary projection
    /// when the next token is already known.
    pub fn prefill_prefix(&self, st: &mut State, tokens: &[u32], done: &mut dyn FnMut(usize)) {
        self.prefill_inner(st, tokens, done, false);
    }

    fn prefill_inner(&self, st: &mut State, tokens: &[u32], done: &mut dyn FnMut(usize), logits: bool) -> Vec<f32> {
        if tokens.is_empty() { return Vec::new(); }
        let chunk = self.cpu_prefill_chunk();
        if (tokens.len() == 1 && logits) || chunk == 0 {
            return tokens.iter().map(|&t| { let l = self.step(st, t); done(1); l }).last().unwrap_or_default();
        }
        if self.cfg.hc_n > 0 {
            let last = self.prefill_hc(st, tokens, chunk, done);
            if !logits { return Vec::new(); }
            let (h, _) = self.hc_read(&last, "output_hc_");
            return self.mv(&self.w.get("output.weight").unwrap(), &h);
        }
        let mut last = Vec::new();
        for ts in tokens.chunks(chunk) {
            let mut xs: Vec<Vec<f32>> = ts.iter().map(|&t| self.embed(t)).collect();
            let rope: Vec<[i32; 4]> = (0..ts.len() as i32).map(|i| if i == 0 { st.rope_pos } else { [st.rope_pos[0] + i; 4] }).collect();
            for il in 0..self.cfg.n_layer {
                self.block_batch(il, &mut xs, &mut st.layers[il], st.pos, &rope);
                if self.should_loop_norm(il) { self.apply_loop_norm_batch(&mut xs); }
            }
            st.pos += ts.len();
            st.rope_pos = [rope[ts.len() - 1][0] + 1; 4];
            last = xs.pop().unwrap();
            done(ts.len());
        }
        if !logits { return Vec::new(); }
        self.head(&last, &Self::values(self.w.get("output_norm.weight").unwrap()))
    }

    /// Feed input rows `xs` (token embeddings or image features) at the explicit RoPE positions `rope`, as
    /// `step_embed` would one at a time, and return the logits after the last one. `ids` are the tokens the rows stand
    /// for (qwen4exp PLE reads them). Chunked like `prefill` where `cpu_prefill_chunk` allows it.
    pub fn prefill_rows(&self, st: &mut State, xs: Vec<Vec<f32>>, rope: &[[i32; 4]], ids: &[u32]) -> Vec<f32> {
        assert!(xs.len() == rope.len() && xs.len() == ids.len(), "prefill_rows: {} rows, {} positions, {} ids", xs.len(), rope.len(), ids.len());
        let chunk = self.cpu_prefill_chunk();
        if chunk == 0 || xs.len() <= 1 || self.cfg.hc_n > 0 || self.ple.is_some() {
            let mut logits = Vec::new();
            for ((x, &r), &id) in xs.into_iter().zip(rope).zip(ids) { logits = self.step_embed(st, x, r, id); }
            return logits;
        }
        let mut last = Vec::new();
        let mut xs = xs.into_iter();
        for rs in rope.chunks(chunk) {
            let mut batch: Vec<Vec<f32>> = xs.by_ref().take(rs.len()).collect();
            for il in 0..self.cfg.n_layer {
                self.block_batch(il, &mut batch, &mut st.layers[il], st.pos, rs);
                if self.should_loop_norm(il) { self.apply_loop_norm_batch(&mut batch); }
            }
            st.pos += rs.len();
            last = batch.pop().unwrap();
        }
        st.rope_pos = [rope[rope.len() - 1][0] + 1; 4];
        self.head(&last, &Self::values(self.w.get("output_norm.weight").unwrap()))
    }

    /// `block` of the tokens `xs` at positions `pos`, `pos + 1`, ... (RoPE positions `rope`).
    fn block_batch(&self, il: usize, xs: &mut [Vec<f32>], ls: &mut LayerState, pos: usize, rope: &[[i32; 4]]) {
        let c = &self.cfg;
        let norm = |w: &str, xs: &[Vec<f32>]| {
            let w = self.f(il, w);
            xs.iter().map(|x| { let mut h = vec![0f32; c.n_embd]; ops::rms_norm(x, &w, c.eps, &mut h); h }).collect::<Vec<_>>()
        };
        let sandwich = self.sandwich();
        let hs = norm("attn_norm.weight", xs);
        let mut mix = self.mixer_batch(il, &hs, ls, pos, rope);
        if sandwich { mix = norm("post_attention_norm.weight", &mix); }
        for (x, m) in xs.iter_mut().zip(&mix) { for (a, b) in x.iter_mut().zip(m) { *a += b; } }
        let hs = norm(if sandwich { "ffn_norm.weight" } else { "post_attention_norm.weight" }, xs);
        let mut ffn = self.ffn_layer_batch(il, &hs);
        if sandwich { ffn = norm("post_ffw_norm.weight", &ffn); }
        for (x, f) in xs.iter_mut().zip(&ffn) { for (a, b) in x.iter_mut().zip(f) { *a += b; } }
    }

    /// `deltanet` or `attention` of the normed inputs `hs` at positions `pos`, `pos + 1`, ...: the matrices once for
    /// the chunk, the recurrence, the QSA selection and the attention over the cache token by token.
    fn mixer_batch(&self, il: usize, hs: &[Vec<f32>], ls: &mut LayerState, pos: usize, rope: &[[i32; 4]]) -> Vec<Vec<f32>> {
        if self.cfg.layers[il] == LayerKind::Conv {
            let LayerState::Recurrent { conv, .. } = ls else { unreachable!("a short convolution keeps a conv state") };
            return self.shortconv(il, hs, conv);
        }
        let hr = self.dense_rot_batch(il, hs);
        let (qh, qr) = (OnceCell::new(), OnceCell::new());
        match ls {
            LayerState::Recurrent { conv, s } => {
                let qkv = self.mm(&self.t(il, "attn_qkv.weight"), &hr, &qr);
                let z = self.mm(&self.t(il, "attn_gate.weight"), &hr, &qr);
                let beta = self.mm(&self.t(il, "ssm_beta.weight"), hs, &qh);
                let alpha = self.mm(&self.t(il, "ssm_alpha.weight"), hs, &qh);
                let out = self.deltanet_mix_batch(il, &qkv, &z, &beta, &alpha, conv, s);
                self.mm(&self.t(il, "ssm_out.weight"), &out, &OnceCell::new())
            }
            LayerState::Attn { k, v, ik } => {
                let sel = self.qsa_batch(il, hs, ik, pos, rope, &qh);
                let qg = self.mm(&self.t(il, "attn_q.weight"), &hr, &qr);
                let kraw = self.mm(&self.t(il, "attn_k.weight"), &hr, &qr);
                let vv = self.mm(&self.t(il, "attn_v.weight"), &hr, &qr);
                let mut out: Vec<_> = sel.into_iter().enumerate().map(|(t, cells)| {
                    let cells = cells.unwrap_or_else(|| self.cells(il, pos + t));
                    self.attn_mix(il, &qg[t], &kraw[t], &vv[t], k, v, &cells, pos + t, rope[t])
                }).collect();
                if matches!(self.cfg.arch.as_str(), "minicpm5_moe" | "lfm3") {
                    for (y, gate) in out.iter_mut().zip(self.mm(&self.t(il, "attn_gate.weight"), &hr, &qr)) {
                        self.output_gate(y, &gate);
                    }
                }
                self.mm(&self.t(il, "attn_output.weight"), &self.dense_rot_batch(il, &out), &OnceCell::new())
            }
        }
    }

    /// The FFN half of a layer (`moe` or `dense_ffn`) for each of `hs`.
    fn ffn_layer_batch(&self, il: usize, hs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        if self.cfg.is_moe_layer(il) { return self.moe_batch(il, hs); }
        self.ffn_batch(il, &self.t(il, "ffn_gate.weight"), &self.t(il, "ffn_up.weight"), &self.t(il, "ffn_down.weight"), "ffn_down.weight", None, hs)
    }

    /// `ffn` of each of `hs`, every matrix read once for all of them.
    fn ffn_batch(&self, il: usize, gate: &Tensor, up: &Tensor, down: &Tensor, down_name: &str, expert: Option<usize>, hs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let rot = self.rot(il).filter(|r| r.dense || down_name == "ffn_down_exps.weight");
        let hr: Vec<Vec<f32>>;
        let hin = match rot { Some(r) => { hr = hs.iter().map(|h| r.rotated(h)).collect(); &hr[..] } None => hs };
        let q = OnceCell::new();
        let mut a = self.mm(gate, hin, &q);
        let u = self.mm(up, hin, &q);
        if self.fast_matvec && a.len() > 1 {
            a.par_iter_mut().zip(&u).for_each(|(at, ut)| {
                for (x, &u) in at.iter_mut().zip(ut) { *x = ops::silu(*x) * u; }
            });
        } else {
            for (at, ut) in a.iter_mut().zip(&u) {
                for (x, &u) in at.iter_mut().zip(ut) { *x = ops::silu(*x) * u; }
            }
        }
        let mut y = match rot {
            Some(r) => self.mm(down, &a.iter().map(|x| r.rotated(x)).collect::<Vec<_>>(), &OnceCell::new()),
            None => self.mm(down, &a, &OnceCell::new()),
        };
        if !self.loras.is_empty() && down_name == "ffn_down_exps.weight" {
            let name = format!("blk.{il}.{down_name}");
            for (at, yt) in a.iter().zip(&mut y) { self.lora_delta(&name, at, yt, expert); }
        }
        y
    }

    /// `moe` of each of `hs`. The tokens are grouped by expert, so an expert's rows are read once for every token of
    /// the chunk that routes to it; each token's sum keeps its route's order, so the bits are those of `moe`.
    fn moe_batch(&self, il: usize, hs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        if !self.fast_matvec || hs.len() <= 1 { return hs.iter().map(|h| self.moe(il, h)).collect(); }
        let c = &self.cfg;
        let q = OnceCell::new();
        let routes: Vec<Vec<(usize, f32)>> = self.mm(&self.t(il, "ffn_gate_inp.weight"), hs, &q).into_iter()
            .map(|p| self.route_layer_logits(il, p)).collect();
        let n = c.n_expert;
        let mut by_expert = vec![Vec::new(); n];
        // Record each token's row in its experts' batches, in the order used by the scalar reduction.
        let routes: Vec<Vec<_>> = routes.into_iter().enumerate().map(|(t, route)| {
            route.into_iter().map(|(e, weight)| {
                let row = by_expert[e].len();
                by_expert[e].push(t);
                (e, row, weight)
            }).collect()
        }).collect();
        let (gate, up, down) = (self.t(il, "ffn_gate_exps.weight"), self.t(il, "ffn_up_exps.weight"), self.t(il, "ffn_down_exps.weight"));
        let routed = || by_expert.par_iter().enumerate().map(|(e, ts)| {
            if ts.is_empty() { return Vec::new(); }
            let xs: Vec<Vec<f32>> = ts.iter().map(|&t| hs[t].clone()).collect();
            self.ffn_batch(il, &gate.expert(e, n), &up.expert(e, n), &down.expert(e, n), "ffn_down_exps.weight", Some(e), &xs)
        }).collect::<Vec<_>>();
        let shared = || self.w.layer(il, "ffn_up_shexp.weight").ok().map(|_| {
            let s: Vec<f32> = match self.w.layer(il, "ffn_gate_inp_shexp.weight") {
                Ok(sg) => self.mm(&sg, hs, &OnceCell::new()).into_iter().map(|v| ops::sigmoid(v[0])).collect(),
                Err(_) => vec![1.0; hs.len()],
            };
            (s, self.ffn_batch(il, &self.t(il, "ffn_gate_shexp.weight"), &self.t(il, "ffn_up_shexp.weight"), &self.t(il, "ffn_down_shexp.weight"), "ffn_down_shexp.weight", Some(0), hs))
        });
        let (outs, sh) = rayon::join(routed, shared);
        let mut ys: Vec<Vec<f32>> = routes.into_iter().map(|route| {
            let mut y = vec![0f32; c.n_embd];
            for (e, row, weight) in route {
                for (a, b) in y.iter_mut().zip(&outs[e][row]) { *a += weight * b; }
            }
            y
        }).collect();
        if let Some((s, o)) = sh {
            for ((y, s), o) in ys.iter_mut().zip(s).zip(o) { for (a, b) in y.iter_mut().zip(o) { *a += s * b; } }
        }
        ys
    }

    /// qwen4exp `prefill`: `step_embed_hc` a chunk of tokens at a time. Return the last stack before the head.
    fn prefill_hc(&self, st: &mut State, tokens: &[u32], chunk: usize, done: &mut dyn FnMut(usize)) -> Vec<f32> {
        let c = &self.cfg;
        let mut last = Vec::new();
        for ts in tokens.chunks(chunk) {
            let rope: Vec<[i32; 4]> = (0..ts.len() as i32).map(|i| if i == 0 { st.rope_pos } else { [st.rope_pos[0] + i; 4] }).collect();
            let mut rs: Vec<Vec<f32>> = ts.iter().map(|&t| self.embed(t).repeat(c.hc_n)).collect();
            // Hash in token order, then overlap the independent random reads from the PLE shard.
            let rows: Vec<_> = ts.iter().map(|&t| self.ple_rows(&mut st.ple_prev, t)).collect();
            let embs: Vec<Vec<f32>> = rows.par_iter().map(|r| self.ple_embedding(r)).collect();
            for il in 0..c.n_layer {
                if self.w.layer(il, "ple_key.weight").is_ok() {
                    let q = OnceCell::new();
                    let keys = self.mm(&self.t(il, "ple_key.weight"), &embs, &q);
                    let values = self.mm(&self.t(il, "ple_value.weight"), &embs, &q);
                    for ((r, k), v) in rs.iter_mut().zip(&keys).zip(&values) { self.ple_mix(il, r, k, v, &mut st.ple_hist); }
                }
                let (h, inj) = self.hc_read_batch(&rs, &format!("blk.{il}.hc_attn_"));
                let mix = self.mixer_batch(il, &h, &mut st.layers[il], st.pos, &rope);
                for ((r, m), j) in rs.iter_mut().zip(&mix).zip(&inj) { Self::hc_write(r, m, j); }
                let (h, inj) = self.hc_read_batch(&rs, &format!("blk.{il}.hc_ffn_"));
                let ffn = self.ffn_layer_batch(il, &h);
                for ((r, f), j) in rs.iter_mut().zip(&ffn).zip(&inj) { Self::hc_write(r, f, j); }
            }
            st.pos += ts.len();
            st.rope_pos = [rope[ts.len() - 1][0] + 1; 4];
            last = rs.pop().unwrap();
            done(ts.len());
        }
        last
    }

    pub fn load(g: &'a Gguf) -> anyhow::Result<Model<'a>> { Self::load_with_lora(g, &[]) }
    pub fn load_with_lora(g: &'a Gguf, loras: &[(String, f32)]) -> anyhow::Result<Model<'a>> {
        Self::load_with_aux(g, None, loras)
    }
    pub fn load_with_aux(g: &'a Gguf, aux: Option<&'a Gguf>, loras: &[(String, f32)]) -> anyhow::Result<Model<'a>> {
        Self::load_with_matvec(g, aux, loras, false)
    }

    pub fn load_with_matvec(g: &'a Gguf, aux: Option<&'a Gguf>, loras: &[(String, f32)], fast_matvec: bool) -> anyhow::Result<Model<'a>> {
        Self::load_inner(g, aux, loras, fast_matvec, false)
    }

    /// Load for CUDA GPU inference: leaves `gpu_runtime_lora_target` dense weights quantized so the GPU applies their
    /// LoRA deltas at run time instead of baking F32 copies (saving VRAM and memory bandwidth).
    pub fn load_for_gpu(g: &'a Gguf, aux: Option<&'a Gguf>, loras: &[(String, f32)]) -> anyhow::Result<Model<'a>> {
        Self::load_inner(g, aux, loras, false, true)
    }

    fn load_inner(g: &'a Gguf, aux: Option<&'a Gguf>, loras: &[(String, f32)], fast_matvec: bool, gpu_rt_lora: bool) -> anyhow::Result<Model<'a>> {
        let mut cfg = ModelConfig::from_gguf(g)?;
        // A DFlash draft given on the command line replaces the target's own MTP head; without this the draft was
        // ignored without a word for a target GGUF that carries one.
        let is_dflash_gguf = aux.is_some_and(|ag| {
            ag.tensors.contains_key("dflash.fc.weight")
                || (ag.meta.get("general.architecture").and_then(|v| v.as_str()) == Some("dflash")
                    && ag.tensors.contains_key("fc.weight"))
        });
        if cfg.n_nextn > 0 && is_dflash_gguf {
            crate::say!("note: DFlash draft model given: the target's own MTP head is not used");
            cfg.n_nextn = 0;
        }
        let is_standalone_draft = aux.is_some_and(|ag| {
            !ag.tensors.contains_key("fc.weight")
                && !ag.tensors.contains_key("dflash.fc.weight")
                && !ag.tensors.contains_key(&format!("blk.{}.nextn.eh_proj.weight", cfg.n_layer))
                && ag.tensors.contains_key("token_embd.weight")
                && ModelConfig::from_gguf(ag).is_ok()
        });
        let mut w = Weights::new_with_aux(g, if is_standalone_draft { None } else { aux })?;
        // Tensor::scale is scalar. Ignoring a separate scale for each expert corrupts both CPU and GPU output.
        for file in std::iter::once(g).chain(w.aux_g) {
            for scale in file.tensors.values().filter(|t| t.name.ends_with("_exps.scale") && t.dims.iter().any(|&d| d > 1)) {
                let weight = format!("{}.weight", scale.name.trim_end_matches(".scale"));
                if file.tensors.get(&weight).is_some_and(|t| t.ty == 40) {
                    anyhow::bail!("unsupported NVFP4 per-expert scales in {} ({:?}). Use a different quantization for this model", scale.name, scale.dims);
                }
            }
        }
        // PTQ1_0 rows are copied to the 2-bit PTQ1_0R layout, whose AVX2 tiles decode Ternary Bonsai 27B at 1.7 tok/s
        // instead of 0.7 on an i5-8365U. The copy takes 34/28 of the file's bytes in RAM; STRATA_PTQ1_REPACK=0 keeps
        // the file's layout.
        if fast_matvec && cfg!(target_feature = "avx2") && std::env::var_os("STRATA_SCALAR").is_none()
            && std::env::var("STRATA_PTQ1_REPACK").as_deref() != Ok("0") {
            let t0 = std::time::Instant::now();
            let n = w.repack_ptq1_0();
            if n > 0 { crate::say!("ptq1_0: repacked {} MB for the CPU kernels in {:.1} s", n >> 20, t0.elapsed().as_secs_f32()); }
        }
        let mut draft_model = None;
        if is_standalone_draft {
            let ag = aux.unwrap();
            let dm = Self::load_with_matvec(ag, None, &[], fast_matvec)?;
            anyhow::ensure!(
                dm.cfg.n_vocab == cfg.n_vocab,
                "standalone draft model vocab ({}) != target vocab ({})",
                dm.cfg.n_vocab,
                cfg.n_vocab
            );
            crate::say!(
                "note: loaded standalone external draft model (arch={}, layers={}, embd={}, vocab={})",
                dm.cfg.arch, dm.cfg.n_layer, dm.cfg.n_embd, dm.cfg.n_vocab
            );
            draft_model = Some(Box::new(dm));
        } else if cfg.n_nextn == 0 {
            if let Some(ag) = aux.filter(|_| !is_dflash_gguf && w.layer(cfg.n_layer, "eagle3.fc.weight").is_ok()) {
                let il = cfg.n_layer;
                let wq = w.layer(il, "attn_q.weight")?;
                let wk = w.layer(il, "attn_k.weight")?;
                let gate = w.layer(il, "ffn_gate.weight")?;
                let out = w.layer(il, "eagle3.output.weight")?;
                let n_head = ag.meta.get("eagle3.attention.head_count").and_then(|v| v.as_u64()).map(|v| v as usize).unwrap_or(cfg.n_head);
                let head_dim = wq.rows / n_head.max(1);
                let n_head_kv = (wk.rows / head_dim.max(1)).max(1);
                let n_ff = gate.rows;
                let draft_vocab = out.rows;
                let n_rot = ag.meta.get("eagle3.rope.dimension_count").and_then(|v| v.as_u64()).map(|v| v as usize).unwrap_or(head_dim);
                let rope_base = ag.meta.get("eagle3.rope.freq_base").and_then(|v| v.as_f32()).unwrap_or(cfg.rope_base);
                let eps = ag.meta.get("eagle3.attention.layer_norm_rms_epsilon").and_then(|v| v.as_f32()).unwrap_or(cfg.eps);
                let norm_before_residual = matches!(ag.meta.get("eagle3.norm_before_residual"), Some(crate::gguf::Value::Bool(true)));
                let rope_neox = !matches!(ag.meta.get("eagle3.rope.neox"), Some(crate::gguf::Value::Bool(false)));
                let extract_layers = match ag.meta.get("eagle3.target_layers").or_else(|| ag.meta.get("eagle3.extract_layers")).and_then(|v| v.as_arr()) {
                    Some(arr) if arr.len() == 3 => {
                        let mut ls = [0usize; 3];
                        for (i, v) in arr.iter().enumerate() {
                            ls[i] = v.as_u64().context("bad eagle3 extract layer")? as usize;
                        }
                        ls
                    }
                    _ => [2, cfg.n_layer / 2, cfg.n_layer.saturating_sub(3)],
                };
                let d2t = if let Some(t) = ag.tensors.get("d2t") {
                    let n = t.dims[0] as usize;
                    anyhow::ensure!(n == draft_vocab, "d2t len {n} != draft_vocab {draft_vocab}");
                    let mut ids: Vec<i32> = match t.ty {
                        26 => ag.raw_bytes(t, 4 * n)?.chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect(),
                        27 => ag.raw_bytes(t, 8 * n)?.chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap()) as i32).collect(),
                        ty => anyhow::bail!("unsupported EAGLE3 d2t tensor type {ty}"),
                    };
                    if ids.windows(2).any(|w| w[0] >= w[1]) {
                        for (i, v) in ids.iter_mut().enumerate() { *v += i as i32; }
                    }
                    ids
                } else {
                    (0..draft_vocab as i32).collect()
                };
                cfg.n_nextn = 1;
                cfg.eagle3 = Some(Eagle3Config {
                    extract_layers, n_ff, n_head, n_head_kv, head_dim, n_rot, rope_base, eps,
                    draft_vocab, norm_before_residual, rope_neox, d2t,
                });
                crate::say!(
                    "note: loaded standalone EAGLE3 draft head (extract_layers={extract_layers:?}, heads={n_head}x{head_dim}, kv={n_head_kv}, ff={n_ff}, draft_vocab={draft_vocab})"
                );
            } else if is_dflash_gguf {
                let ag = aux.unwrap();
                let is_llamacpp_dflash = !ag.tensors.contains_key("dflash.fc.weight");
                let u = |k: &str| ag.meta.get(k).and_then(|v| v.as_u64()).map(|v| v as usize);
                let f = |k: &str| ag.meta.get(k).and_then(|v| v.as_f32());
                let n_layer = u("dflash.block_count").context("dflash.block_count")?;
                let block_size = u("dflash.block_size").unwrap_or(16).max(2);
                let mask_token_id = u("dflash.mask_token_id")
                    .or_else(|| u("tokenizer.ggml.mask_token_id"))
                    .context("dflash.mask_token_id")? as u32;
                let n_embd = u("dflash.embedding_length").unwrap_or(cfg.n_embd);
                let n_ff = u("dflash.feed_forward_length").context("dflash.feed_forward_length")?;
                let n_head = u("dflash.attention.head_count").unwrap_or(cfg.n_head);
                let n_head_kv = u("dflash.attention.head_count_kv").unwrap_or(cfg.n_head_kv);
                let head_dim = u("dflash.attention.key_length").unwrap_or(n_embd / n_head.max(1));
                let n_rot = u("dflash.rope.dimension_count").unwrap_or(head_dim);
                let rope_base = f("dflash.rope.freq_base").unwrap_or(cfg.rope_base);
                let eps = f("dflash.attention.layer_norm_rms_epsilon").unwrap_or(cfg.eps);
                let sliding_window = u("dflash.attention.sliding_window").unwrap_or(0);
                let input_embedding_scale = f("dflash.input_embedding_scale").unwrap_or(1.0);
                // llama.cpp's converter writes the same value as `dflash.logit_scale`.
                let output_multiplier = f("dflash.output_multiplier").or_else(|| f("dflash.logit_scale")).unwrap_or(1.0);
                let conv_kernel_size = u("dflash.conv_kernel_size").unwrap_or(0);
                let conv_group_size = u("dflash.conv_group_size").unwrap_or(0);
                let selector_rank = u("dflash.selector_rank").unwrap_or(0);
                let selector_top_k = u("dflash.selector_top_k").unwrap_or(0);
                let sample_from_anchor = !matches!(ag.meta.get("dflash.sample_from_anchor"), Some(crate::gguf::Value::Bool(false)));
                let target_layer_ids = ag.meta.get("dflash.target_layers").and_then(|v| v.as_arr())
                    .context("dflash.target_layers")?
                    .iter().map(|v| {
                        let x = v.as_u64().context("bad dflash target layer")? as usize;
                        Ok(if is_llamacpp_dflash { x.checked_sub(1).context("1-indexed dflash target layer 0")? } else { x })
                    }).collect::<anyhow::Result<Vec<_>>>()?;
                anyhow::ensure!(target_layer_ids.iter().all(|&id| id < cfg.n_layer), "dflash target_layer_ids out of range for {} layers: {target_layer_ids:?}", cfg.n_layer);
                let layer_swa = ag.meta.get("dflash.attention.sliding_window_pattern").and_then(|v| v.as_arr())
                    .filter(|a| a.len() >= n_layer)
                    .map(|a| a[..n_layer].iter().map(|v| v.as_u64().unwrap_or(0) != 0).collect())
                    .unwrap_or_else(|| vec![false; n_layer]);
                cfg.dflash = Some(DFlashConfig {
                    target_layer_ids: target_layer_ids.clone(),
                    block_size,
                    mask_token_id,
                    n_layer,
                    n_embd,
                    n_ff,
                    n_head,
                    n_head_kv,
                    head_dim,
                    n_rot,
                    rope_base,
                    eps,
                    sliding_window,
                    layer_swa,
                    input_embedding_scale,
                    output_multiplier,
                    conv_kernel_size,
                    conv_group_size,
                    selector_rank,
                    selector_top_k,
                    sample_from_anchor,
                });
                crate::say!(
                    "note: loaded standalone DFlash{} draft model (layers={n_layer}, block={block_size}, mask={mask_token_id}, target_layers={target_layer_ids:?}, heads={n_head}x{head_dim}, kv={n_head_kv}, ff={n_ff})",
                    if selector_rank > 0 { "2" } else { "" }
                );
            } else if aux.is_some_and(|ag| ag.tensors.contains_key(&format!("blk.{}.nextn.eh_proj.weight", cfg.n_layer))) {
                cfg.n_nextn = 1;
                crate::say!("note: loaded standalone MTP draft head from companion GGUF (layer {})", cfg.n_layer);
            }
        }
        if !w.validate(cfg.n_layer)? && cfg.n_nextn > 0 {
            crate::say!("note: the MTP (nextn) layer has a quant type this engine does not support; loading without MTP");
            cfg.n_nextn = 0;
        }
        let emb_t = w.get("token_embd.weight")?;
        if fast_matvec && matches!(cfg.arch.as_str(), "qwen4exp" | "nanbeige")
            && w.get("output.weight").is_ok_and(|t| t.data.as_ptr() != emb_t.data.as_ptr())
        {
            // Only one embedding row per token. Avoid paging in the full 273 MiB
            // table at startup when the dense output projection has separate weights.
            crate::weights::random_access(emb_t.data);
        } else {
            // Pre-touch mapped embeddings so put_embed() does not stall on SSD page faults.
            let mut touch = 0u8;
            for off in (0..emb_t.data.len()).step_by(4096) {
                touch ^= unsafe { std::ptr::read_volatile(&emb_t.data[off]) };
            }
            std::hint::black_box(touch);
        }
        let ple = if cfg.n_embd_ple > 0 {
            let p = |k: &str| format!("{}.ple.{k}", cfg.arch);
            let arr = |k: &str| -> anyhow::Result<Vec<u64>> {
                g.get(&p(k))?.as_arr().with_context(|| p(k))?.iter().map(|v| v.as_u64().with_context(|| p(k))).collect()
            };
            let int = |k: &str| -> anyhow::Result<u64> { g.get(&p(k))?.as_u64().with_context(|| p(k)) };
            let heads_per_ngram = int("heads_per_ngram")? as usize;
            anyhow::ensure!(int("ngram_size")? == PLE_NGRAM as u64 && heads_per_ngram > 0
                && int("conv_kernel")? == PLE_KERNEL as u64, "unsupported PLE geometry");
            let t = w.get("per_layer_token_embd.weight")?;
            // The table is left out of `fits_ram` and is not preloaded, so it is read row by row from the drive even
            // when the rest fits: without MADV_RANDOM each 4 KB row fault read a read-ahead window around it.
            // STRATA_PLE_RANDOM=0 keeps the old rule (only when the model does not fit).
            if std::env::var("STRATA_PLE_RANDOM").map_or(true, |v| v != "0") && std::env::var_os("STRATA_PRELOAD_PLE").is_none() {
                crate::weights::random_access_always(t.data);
            } else {
                crate::weights::random_access(t.data);
            }
            let direct = g.tensors.get("per_layer_token_embd.weight").and_then(|i| {
                let (f, at) = g.file_of(i);
                crate::weights::DirectRows::open(f, at, t.row_bytes())
            });
            let ple = Ple { mult: arr("layer_multipliers")?, off: arr("head_offsets")?, vocab: arr("head_vocab_sizes")?, eos: int("eos_token_id")? as i64, heads_per_ngram, direct };
            let heads = (PLE_NGRAM - 1) * heads_per_ngram;
            anyhow::ensure!(ple.mult.len() == PLE_NGRAM && ple.off.len() == heads && ple.vocab.len() == heads
                && ple.vocab.iter().all(|&v| v > 0) && heads * cfg.n_embd_ple == cfg.n_embd, "bad PLE metadata");
            // A table from `--ple` can be made for another model: every row a token can ask for must be in it.
            let need = ple.off.iter().zip(&ple.vocab).map(|(o, v)| o.saturating_add(*v)).max().unwrap_or(0);
            anyhow::ensure!(t.cols == cfg.n_embd_ple && t.rows as u64 >= need,
                "the n-gram table is {} x {}, this model needs {} x {need} (wrong --ple file?)", t.cols, t.rows, cfg.n_embd_ple);
            Some(ple)
        } else {
            w.get("output_norm.weight")?;
            None
        };
        let rope_freqs = if cfg.arch == "lfm3" {
            match w.get("rope_freqs.weight") {
                Ok(t) => {
                    let v = Self::values(t).into_owned();
                    anyhow::ensure!(v.len() == cfg.n_rot / 2, "rope_freqs has {} entries for {} rotary dimensions", v.len(), cfg.n_rot);
                    v
                }
                Err(_) => vec![1.0; cfg.n_rot / 2],
            }
        } else { Vec::new() };
        let rope_inv_freq: Vec<f64> = (0..cfg.n_rot / 2)
            .map(|i| (cfg.rope_base as f64).powf(-2.0 * i as f64 / cfg.n_rot as f64))
            .collect();
        #[cfg(target_feature = "avx2")]
        let packed = if fast_matvec && matches!(cfg.arch.as_str(), "qwen4exp" | "lfm3" | "nanbeige") {
            cpu_moe::packed::Cache::load(&w, cfg.n_layer)
        } else { Default::default() };
        let mut m = Model { cfg, w, loras: Vec::new(), draft_model, ple, fast_matvec,
            #[cfg(target_feature = "avx2")] packed, lora_rt: HashMap::new(), rope_freqs, rope_inv_freq, host: Default::default(), ngram: Default::default() };
        m.apply_lora_inner(loras, gpu_rt_lora && m.cfg.hadamard.is_none())?;
        Ok(m)
    }

    pub fn apply_lora(&mut self, specs: &[(String, f32)]) -> anyhow::Result<()> {
        self.apply_lora_inner(specs, false)
    }

    fn apply_lora_inner(&mut self, specs: &[(String, f32)], skip_gpu_rt_bake: bool) -> anyhow::Result<()> {
        // Load everything before touching the current overlays, so a bad adapter leaves the model unchanged.
        let loras: Vec<Lora> = specs.iter().map(|(path, scale)| load_lora(path, *scale)).collect::<anyhow::Result<_>>()?;
        // Routed-expert adapters are not baked (`bake_lora` checks the others): they index activations and the
        // residual row by their own dimensions at inference, so these must be the base tensor's.
        let ne = self.cfg.n_expert.max(1);
        for (name, e) in loras.iter().flat_map(|l| &l.entries).filter(|(n, _)| n.ends_with("ffn_down_exps.weight")) {
            let Ok(base) = self.w.get(name) else { continue };
            anyhow::ensure!(e.in_dim == base.cols && e.out_dim * ne == base.rows && (e.n_expert == 1 || e.n_expert == ne),
                "lora: target {name} is {}x{} with {ne} experts, adapter is {}x{} with {}", base.rows / ne, base.cols, e.out_dim, e.in_dim, e.n_expert);
        }
        // Token embedding adapters are applied per lookup in `embed_into` rather than baked into an F32 vocab table.
        for e in loras.iter().filter_map(|l| l.entries.get("token_embd.weight")) {
            let Ok(base) = self.w.get("token_embd.weight") else { continue };
            anyhow::ensure!(e.n_expert == 1 && e.in_dim == base.rows && e.out_dim == base.cols,
                "lora: target token_embd.weight is {}x{}, adapter is {}x{} with {} experts", base.rows, base.cols, e.in_dim, e.out_dim, e.n_expert);
        }
        self.w.clear_baked();
        self.lora_rt.clear();
        self.loras = loras;
        // Baking makes each target an F32 copy, which the fast CPU path then reads through the float kernel (Ternary
        // Bonsai with a 48-site rank-1 adapter: about 2 GB a token, 1 tok/s). There the delta is added at run time
        // to the quantized product instead; the CUDA GPU path likewise keeps its dense output targets quantized.
        if !self.fast_matvec {
            if skip_gpu_rt_bake {
                let n_rt = self.loras.iter().flat_map(|l| l.entries.keys()).filter(|n| gpu_runtime_lora_target(n)).count();
                if n_rt > 0 { crate::say!("lora: {n_rt} dense tensors will take their deltas at run time on the GPU"); }
            }
            return self.w.bake_lora_with(&self.loras, skip_gpu_rt_bake);
        }
        for lora in &self.loras {
            for (name, e) in &lora.entries {
                if name == "token_embd.weight" || name.ends_with("ffn_down_exps.weight") { continue; }
                let Ok(base) = self.w.get(name) else { crate::say!("lora: target {name} not found, skipping"); continue };
                if e.n_expert != 1 || base.cols != e.in_dim || base.rows != e.out_dim {
                    crate::say!("lora: target {name} is {}x{}, adapter is {}x{} with {} experts; skipping", base.rows, base.cols, e.out_dim, e.in_dim, e.n_expert);
                    continue;
                }
                let mult = if lora.alpha > 0.0 { lora.scale * lora.alpha / e.rank as f32 } else { lora.scale };
                if let Some(prefix) = name.strip_suffix(".attn_qkv_gate.weight")
                    && let (Ok(qkv), Ok(gate)) = (self.w.get(&format!("{prefix}.attn_qkv.weight")), self.w.get(&format!("{prefix}.attn_gate.weight")))
                    && qkv.rows + gate.rows == e.out_dim
                {
                    let split = qkv.rows * e.rank;
                    self.lora_rt.entry(qkv.data.as_ptr() as usize).or_default()
                        .push(RtLora { mult, rank: e.rank, a: e.a[0].clone(), b: e.b[0][..split].to_vec() });
                    self.lora_rt.entry(gate.data.as_ptr() as usize).or_default()
                        .push(RtLora { mult, rank: e.rank, a: e.a[0].clone(), b: e.b[0][split..].to_vec() });
                } else {
                    self.lora_rt.entry(base.data.as_ptr() as usize).or_default()
                        .push(RtLora { mult, rank: e.rank, a: e.a[0].clone(), b: e.b[0].clone() });
                }
            }
        }
        if !self.lora_rt.is_empty() { crate::say!("lora: {} tensors take their deltas at run time", self.lora_rt.len()); }
        Ok(())
    }

    /// Adds the run-time LoRA deltas of `t` (`lora_rt`) for input `x` (the input `t` reads) to `y`. The same sums as
    /// the baked weights, W + mult B A, in another order.
    fn lora_add(&self, t: &Tensor, x: &[f32], y: &mut [f32]) {
        let Some(ls) = self.lora_rt.get(&(t.data.as_ptr() as usize)) else { return };
        for l in ls {
            for r in 0..l.rank {
                let s = l.mult * l.a[r * x.len()..(r + 1) * x.len()].iter().zip(x).map(|(a, b)| a * b).sum::<f32>();
                for (o, yv) in y.iter_mut().enumerate() { *yv += s * l.b[o * l.rank + r]; }
            }
        }
    }

    pub fn lora_delta(&self, name: &str, x: &[f32], y: &mut [f32], expert: Option<usize>) {
        for lora in &self.loras {
            if let Some(e) = lora.entries.get(name) {
                let ei = if e.n_expert == 1 { 0 } else { expert.unwrap_or(0) };
                if ei >= e.n_expert && e.n_expert > 1 { continue; }
                let a = &e.a[ei];
                let b = &e.b[ei];
                let rank = e.rank;
                let in_dim = e.in_dim;
                let out_dim = e.out_dim;
                for r in 0..rank {
                    let mut s = 0f32;
                    for i in 0..in_dim {
                        if i < x.len() { s += a[r * in_dim + i] * x[i]; }
                    }
                    let coef = if lora.alpha > 0.0 { lora.scale * lora.alpha / rank as f32 * s } else { lora.scale * s };
                    for o in 0..out_dim {
                        if o < y.len() { y[o] += coef * b[o * rank + r]; }
                    }
                }
            }
        }
    }

    fn t(&self, il: usize, suffix: &str) -> Tensor<'a> {
        self.w.layer(il, suffix).unwrap_or_else(|e| panic!("{e:#}"))
    }
    /// The tensor as floats: an F32 tensor in place (the mapped file aligns tensor data), others dequantized. Called
    /// per token and layer, so the in-place read matters (a copy of `ssm_conv1d` per token was 10% of a CPU prefill).
    fn f(&self, il: usize, suffix: &str) -> std::borrow::Cow<'a, [f32]> {
        Self::values(self.t(il, suffix))
    }

    fn values(t: Tensor<'a>) -> std::borrow::Cow<'a, [f32]> {
        if let Some(values) = t.as_f32() { return values.into(); }
        t.to_f32().into()
    }

    pub fn embed(&self, token: u32) -> Vec<f32> {
        let mut x = vec![0f32; self.cfg.n_embd];
        self.embed_into(token, &mut x);
        x
    }

    pub fn embed_into(&self, token: u32, out: &mut [f32]) {
        debug_assert_eq!(out.len(), self.cfg.n_embd);
        let idx = (token as usize).min(self.cfg.n_vocab.saturating_sub(1));
        self.w.get("token_embd.weight").unwrap().row(idx, out);
        if let Some(r) = self.cfg.hadamard.as_ref().filter(|r| r.dense) { r.unrotate(out); }
        self.lora_embed(idx, out);
    }

    fn lora_embed(&self, idx: usize, out: &mut [f32]) {
        for lora in &self.loras {
            let Some(e) = lora.entries.get("token_embd.weight") else { continue };
            if idx >= e.in_dim { continue; }
            let mult = if lora.alpha > 0.0 { lora.scale * lora.alpha / e.rank as f32 } else { lora.scale };
            let a = &e.a[0][idx * e.rank..(idx + 1) * e.rank];
            let b = &e.b[0];
            for r in 0..e.rank {
                let coef = mult * a[r];
                if coef == 0.0 { continue; }
                for (o, yv) in out.iter_mut().enumerate().take(e.out_dim) {
                    *yv += coef * b[o * e.rank + r];
                }
            }
        }
    }

    /// Run one token; returns logits over the vocabulary.
    pub fn step(&self, st: &mut State, token: u32) -> Vec<f32> { self.step_h(st, token).0 }

    /// Run one token; returns logits and the last hidden state (before output_norm).
    pub fn step_h(&self, st: &mut State, token: u32) -> (Vec<f32>, Vec<f32>) {
        let rope_pos = st.rope_pos;
        self.step_embed_h(st, self.embed(token), rope_pos, token)
    }

    /// Feed a precomputed input embedding at explicit M-RoPE positions. `token` is used only by qwen4exp's PLE;
    /// pass the placeholder id for image tokens. The KV row still advances by one.
    pub fn step_embed(&self, st: &mut State, x: Vec<f32>, rope_pos: [i32; 4], token: u32) -> Vec<f32> {
        self.step_embed_h(st, x, rope_pos, token).0
    }

    pub fn step_embed_h(&self, st: &mut State, mut x: Vec<f32>, rope_pos: [i32; 4], token: u32) -> (Vec<f32>, Vec<f32>) {
        if self.cfg.hc_n > 0 { return self.step_embed_hc(st, x, rope_pos, token); }
        if self.cfg.mhc_streams > 0 { return self.step_embed_mhc(st, x, rope_pos); }
        let kv_pos = st.pos;
        for il in 0..self.cfg.n_layer {
            self.block(il, &mut x, &mut st.layers[il], kv_pos, rope_pos);
            if self.should_loop_norm(il) { self.apply_loop_norm(&mut x); }
        }
        st.pos += 1;
        st.rope_pos = [rope_pos[0] + 1; 4];
        (self.head(&x, &Self::values(self.w.get("output_norm.weight").unwrap())), x)
    }

    fn should_loop_norm(&self, il: usize) -> bool {
        let e = self.cfg.loop_norm_every;
        e > 0 && (il + 1).is_multiple_of(e) && il + 1 < self.cfg.n_layer
    }

    fn apply_loop_norm(&self, x: &mut [f32]) {
        let w = Self::values(self.w.get("output_norm.weight").unwrap());
        let mut out = vec![0f32; x.len()];
        ops::rms_norm(x, &w, self.cfg.eps, &mut out);
        x.copy_from_slice(&out);
    }

    fn apply_loop_norm_batch(&self, xs: &mut [Vec<f32>]) {
        let w = Self::values(self.w.get("output_norm.weight").unwrap());
        let mut buf = vec![0f32; self.cfg.n_embd];
        for x in xs {
            ops::rms_norm(x, &w, self.cfg.eps, &mut buf);
            x.copy_from_slice(&buf);
        }
    }

    /// SenseNova-Loop (`sensenova_loop`): shared-weight looped layers with manifold-constrained hyper-connections (mHC)
    /// and 20-step log-space Sinkhorn-Knopp doubly-stochastic stream mixing.
    fn step_embed_mhc(&self, st: &mut State, mut x: Vec<f32>, rope_pos: [i32; 4]) -> (Vec<f32>, Vec<f32>) {
        let c = &self.cfg;
        let kv_pos = st.pos;
        let s = c.mhc_streams;
        let mut r = Vec::new();
        for il in 0..c.n_layer {
            let mk = c.mhc_layer_kinds.get(il).copied().unwrap_or(0);
            if mk == 0 {
                self.block(il, &mut x, &mut st.layers[il], kv_pos, rope_pos);
                continue;
            }
            if mk & 1 != 0 {
                r = x.repeat(s);
            }
            let (mut branch, post, mix) = self.mhc_route(il, "mhc_attn", &r, s);
            let mut h = vec![0f32; c.n_embd];
            ops::rms_norm(&branch, &self.f(il, "attn_norm.weight"), c.eps, &mut h);
            let attn_out = match &mut st.layers[il] {
                LayerState::Recurrent { conv, s: dstate } => self.deltanet(il, &h, conv, dstate),
                LayerState::Attn { k, v, ik } => self.attention(il, &h, k, v, ik, kv_pos, rope_pos),
            };
            Self::mhc_merge(&mut r, &attn_out, &post, &mix, s);
            let (branch_f, post_f, mix_f) = self.mhc_route(il, "mhc_ffn", &r, s);
            branch = branch_f;
            ops::rms_norm(&branch, &self.f(il, "post_attention_norm.weight"), c.eps, &mut h);
            let ffn_out = if c.is_moe_layer(il) { self.moe(il, &h) } else { self.dense_ffn(il, &h) };
            Self::mhc_merge(&mut r, &ffn_out, &post_f, &mix_f, s);
            if mk & 2 != 0 {
                let inv_s = 1.0 / s as f32;
                for i in 0..c.n_embd {
                    let mut sum = 0.0f32;
                    for sc in 0..s { sum += r[sc * c.n_embd + i]; }
                    x[i] = sum * inv_s;
                }
            }
        }
        st.pos += 1;
        st.rope_pos = [rope_pos[0] + 1; 4];
        (self.head(&x, &self.w.get("output_norm.weight").unwrap().to_f32()), x)
    }

    fn mhc_route(&self, il: usize, prefix: &str, r: &[f32], streams: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let n = self.cfg.n_embd;
        let sq_mean = r.iter().map(|&v| v * v).sum::<f32>() / (r.len().max(1) as f32);
        let scale = 1.0 / (sq_mean + 1e-6).sqrt();
        let norm: Vec<f32> = r.iter().map(|&v| v * scale).collect();
        let w = self.t(il, &format!("{prefix}.weight"));
        let b = self.f(il, &format!("{prefix}.bias"));
        let mut logits = self.mv(&w, &norm);
        for (l, &bi) in logits.iter_mut().zip(b.iter()) { *l += bi; }
        let pre: Vec<f32> = logits[..streams].iter().map(|&v| ops::sigmoid(v)).collect();
        let post: Vec<f32> = logits[streams..2 * streams].iter().map(|&v| 2.0 * ops::sigmoid(v)).collect();
        let mix = if logits.len() <= 2 * streams {
            let mut id = vec![0.0f32; streams * streams];
            for i in 0..streams { id[i * streams + i] = 1.0; }
            id
        } else {
            let mut m = logits[2 * streams..2 * streams + streams * streams].to_vec();
            for _ in 0..20 {
                for r0 in 0..streams {
                    let row = &mut m[r0 * streams..(r0 + 1) * streams];
                    let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let lse = mx + row.iter().map(|&v| (v - mx).exp()).sum::<f32>().ln();
                    for v in row.iter_mut() { *v -= lse; }
                }
                for c0 in 0..streams {
                    let mut mx = f32::NEG_INFINITY;
                    for r0 in 0..streams { mx = mx.max(m[r0 * streams + c0]); }
                    let mut se = 0.0f32;
                    for r0 in 0..streams { se += (m[r0 * streams + c0] - mx).exp(); }
                    let lse = mx + se.ln();
                    for r0 in 0..streams { m[r0 * streams + c0] -= lse; }
                }
            }
            m.into_iter().map(f32::exp).collect()
        };
        let mut branch = vec![0.0f32; n];
        for (sc, &p) in pre.iter().enumerate() {
            for (bi, &rv) in branch.iter_mut().zip(&r[sc * n..(sc + 1) * n]) {
                *bi += p * rv;
            }
        }
        (branch, post, mix)
    }

    fn mhc_merge(r: &mut [f32], branch: &[f32], post: &[f32], mix: &[f32], streams: usize) {
        let n = branch.len();
        let old = r.to_vec();
        for r0 in 0..streams {
            let p = post[r0];
            let dst = &mut r[r0 * n..(r0 + 1) * n];
            for i in 0..n {
                let mut acc = p * branch[i];
                for c0 in 0..streams {
                    acc += mix[r0 * streams + c0] * old[c0 * n + i];
                }
                dst[i] = acc;
            }
        }
    }

    /// qwen4exp: the residual is a stack of hc_n streams (hyper-connections). Every half-layer reads the stack
    /// down to one vector, runs its block and writes the output back into every stream with a per-stream weight.
    /// Layers holding `ple_key` first add the per-layer n-gram embedding (PLE) to the stack. Returns the logits
    /// and the stack before the head's read (the MTP draft input). Mirrors original Strata's `Engine::enqueue` (llama.cpp qwen4exp.cpp).
    fn step_embed_hc(&self, st: &mut State, x: Vec<f32>, rope_pos: [i32; 4], token: u32) -> (Vec<f32>, Vec<f32>) {
        let c = &self.cfg;
        let mut r = x.repeat(c.hc_n);
        let emb = self.ple_embed(&mut st.ple_prev, token);
        for il in 0..c.n_layer {
            if self.w.layer(il, "ple_key.weight").is_ok() { self.ple(il, &mut r, &emb, &mut st.ple_hist); }
            let (h, inj) = self.hc_read(&r, &format!("blk.{il}.hc_attn_"));
            let mix = match &mut st.layers[il] {
                LayerState::Recurrent { conv, s } => self.deltanet(il, &h, conv, s),
                LayerState::Attn { k, v, ik } => self.attention(il, &h, k, v, ik, st.pos, rope_pos),
            };
            Self::hc_write(&mut r, &mix, &inj);
            let (h, inj) = self.hc_read(&r, &format!("blk.{il}.hc_ffn_"));
            let ffn = if c.is_moe_layer(il) { self.moe(il, &h) } else { self.dense_ffn(il, &h) };
            Self::hc_write(&mut r, &ffn, &inj);
        }
        st.pos += 1;
        st.rope_pos = [rope_pos[0] + 1; 4];
        let (h, _) = self.hc_read(&r, "output_hc_");
        (self.mv(&self.w.get("output.weight").unwrap(), &h), r)
    }

    /// Hyper-connection read (`build_hc_mix`) of the stack `r` with the tensors `{p}norm/down/up/inject.weight`:
    /// xn = per-stream RMSNorm(r), lo = silu(down·xn / hc), mixed = mean over streams of xn ⊙ sigmoid(up·lo),
    /// inject = inject·xn (empty when there is no inject tensor, as in the head).
    fn hc_read(&self, r: &[f32], p: &str) -> (Vec<f32>, Vec<f32>) {
        let hc = self.cfg.hc_n as f32;
        let t = |s: &str| self.w.get(&format!("{p}{s}.weight"));
        let mut xn = vec![0f32; r.len()];
        self.gnorm(r, &Self::values(t("norm").unwrap()), &mut xn);
        let q = OnceCell::new();
        let lo: Vec<f32> = self.mv_cached(&t("down").unwrap(), &xn, &q).into_iter().map(|v| ops::silu(v / hc)).collect();
        let mixed = self.hc_mix(&xn, &self.mv(&t("up").unwrap(), &lo));
        (mixed, t("inject").map(|w| self.mv_cached(&w, &xn, &q)).unwrap_or_default())
    }

    fn hc_mix(&self, xn: &[f32], gates: &[f32]) -> Vec<f32> {
        let (n, hc) = (self.cfg.n_embd, self.cfg.hc_n as f32);
        let mut mixed = vec![0f32; n];
        for (xs, gs) in xn.chunks_exact(n).zip(gates.chunks_exact(n)) {
            for ((m, &x), &g) in mixed.iter_mut().zip(xs).zip(gs) { *m += x * ops::sigmoid(g) / hc; }
        }
        mixed
    }

    /// `hc_read` of each stack of `rs`, every matrix read once for all of them.
    fn hc_read_batch(&self, rs: &[Vec<f32>], p: &str) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let hc = self.cfg.hc_n as f32;
        let t = |s: &str| self.w.get(&format!("{p}{s}.weight"));
        let norm = Self::values(t("norm").unwrap());
        let xns: Vec<Vec<f32>> = rs.par_iter().map(|r| { let mut xn = vec![0f32; r.len()]; self.gnorm(r, &norm, &mut xn); xn }).collect();
        let q = OnceCell::new();
        let lo: Vec<Vec<f32>> = self.mm(&t("down").unwrap(), &xns, &q).into_iter()
            .map(|l| l.into_iter().map(|v| ops::silu(v / hc)).collect()).collect();
        let mixed = self.mm(&t("up").unwrap(), &lo, &OnceCell::new()).into_par_iter()
            .zip(&xns).map(|(g, xn)| self.hc_mix(xn, &g)).collect();
        let inj = match t("inject") { Ok(w) => self.mm(&w, &xns, &q), Err(_) => vec![Vec::new(); rs.len()] };
        (mixed, inj)
    }

    /// Hyper-connection write (`build_hc_combine`): stream c += out * 2 sigmoid(inject[c] / hc).
    fn hc_write(r: &mut [f32], out: &[f32], inj: &[f32]) {
        let hc = inj.len() as f32;
        for (rc, &j) in r.chunks_exact_mut(out.len()).zip(inj) {
            let w = 2.0 * ops::sigmoid(j / hc);
            for (a, b) in rc.iter_mut().zip(out) { *a += b * w; }
        }
    }

    /// Per-stream RMSNorm of an hc_n x n_embd stack with an hc_n x n_embd gamma.
    fn gnorm(&self, x: &[f32], w: &[f32], out: &mut [f32]) {
        let n = self.cfg.n_embd;
        for ((xc, wc), oc) in x.chunks_exact(n).zip(w.chunks_exact(n)).zip(out.chunks_exact_mut(n)) {
            ops::rms_norm(xc, wc, self.cfg.eps, oc);
        }
    }

    /// The PLE table rows of `token`: its 2- and 3-grams hashed (XOR of token x multiplier, mod each head's vocab,
    /// plus the head's offset), 8 heads per order. EOS or the sequence start cut the context: that position and
    /// every older one read as EOS. Advances `prev` (the last two tokens, -1 before the start).
    /// ponytail: image tokens are not mapped to `ple.image_token_id` (text only).
    pub fn ple_rows(&self, prev: &mut [i64; 2], token: u32) -> Vec<u64> {
        let Some(p) = &self.ple else { return Vec::new() };
        let mut ctx = [token as i64; PLE_NGRAM];
        let mut cut = false;
        for s in 1..PLE_NGRAM {
            let t = prev[s - 1];
            cut = cut || t < 0 || t == p.eos;
            ctx[s] = if cut { p.eos } else { t };
        }
        *prev = [token as i64, prev[0]];
        let mut rows = Vec::with_capacity(p.vocab.len());
        for n in 2..=PLE_NGRAM {
            let mut m = (ctx[0] as u64).wrapping_mul(p.mult[0]);
            for j in 1..n { m ^= (ctx[j] as u64).wrapping_mul(p.mult[j]); }
            for h in (n - 2) * p.heads_per_ngram..(n - 1) * p.heads_per_ngram { rows.push(m % p.vocab[h] + p.off[h]); }
        }
        rows
    }

    /// The PLE input of `token`: its 16 table rows, head after head (empty for models without PLE).
    pub fn ple_embed(&self, prev: &mut [i64; 2], token: u32) -> Vec<f32> {
        self.ple_embedding(&self.ple_rows(prev, token))
    }

    fn ple_embedding(&self, rows: &[u64]) -> Vec<f32> {
        if rows.is_empty() { return Vec::new() }
        // Queue every row's pages before the first read: on a page-cache miss the drive then serves the token's rows
        // together instead of one fault at a time (decode: 16 serial faults took up to 1.8 ms a token on an NVMe
        // drive, in front of the GPU's pass). Rows already cached cost a page-cache lookup.
        if self.ple.as_ref().is_some_and(|p| p.direct.is_none()) && rows.len() > 1 {
            let t = self.w.get("per_layer_token_embd.weight").unwrap();
            let rb = t.row_bytes();
            let tier = self.ngram_cache().map(|c| c.rows());
            for &r in rows {
                if let Some(b) = t.data.get(r as usize * rb..(r as usize + 1) * rb)
                    && !tier.as_ref().is_some_and(|c| c.has(b.as_ptr() as usize)) { crate::weights::will_need(b.as_ptr() as usize, rb); }
            }
        }
        let mut emb = vec![0f32; self.cfg.n_embd];
        self.ple_read(rows, &mut emb);
        emb
    }

    /// Hash in sequence order, then read independent n-gram rows concurrently. Even a short
    /// verification block can touch dozens of unrelated pages in the mapped table.
    pub(crate) fn ple_batch(&self, prev: &mut [i64; 2], tokens: &[u32]) -> Vec<f32> {
        use rayon::prelude::*;
        if let [t] = tokens { return self.ple_embed(prev, *t); }
        let rows: Vec<u64> = tokens.iter().flat_map(|&t| self.ple_rows(prev, t)).collect();
        let d = self.cfg.n_embd_ple;
        let mut pe = vec![0f32; rows.len() * d];
        let group = if tokens.len() <= 8 { 4 } else { self.cfg.n_embd / d };
        pe.par_chunks_mut(group * d).zip(rows.par_chunks(group)).for_each(|(o, rs)| self.ple_read(rs, o));
        pe
    }

    /// The mapped pages (address, 4096) of the PLE rows `tokens` read after `prev` (`ple_rows`; `prev` is a copy,
    /// the caller's is not advanced), for `weights::Prefetch`. Empty without a mapped table: `DirectRows` reads
    /// past the page cache.
    pub fn ple_pages(&self, mut prev: [i64; 2], tokens: &[u32]) -> Vec<(usize, usize)> {
        if !self.ple.as_ref().is_some_and(|p| p.direct.is_none()) { return Vec::new() }
        let Ok(table) = self.w.get("per_layer_token_embd.weight") else { return Vec::new() };
        let (base, rb) = (table.data.as_ptr() as usize, table.row_bytes());
        let tier = self.ngram_cache().map(|c| c.rows());
        let mut pages: Vec<usize> = tokens.iter().flat_map(|&tk| self.ple_rows(&mut prev, tk))
            .filter_map(|r| {
                let a = base + r as usize * rb;
                (!tier.as_ref().is_some_and(|c| c.has(a))).then_some([a & !4095, (a + rb - 1) & !4095])
            }).flatten().collect();
        pages.sort_unstable();
        pages.dedup();
        pages.into_iter().map(|a| (a, 4096)).collect()
    }

    /// `ple_pages` for each `PLE_AHEAD_BATCH` tokens of a prompt that starts after `prev`, in order, each batch
    /// continuing from the history the one before left (as `ple_batch` does on the chunks). Lazy, so the first
    /// batch can be queued before the rest is hashed.
    pub fn ple_page_batches<'s>(&'s self, mut prev: [i64; 2], tokens: &'s [u32]) -> impl Iterator<Item = Vec<(usize, usize)>> + 's {
        tokens.chunks(PLE_AHEAD_BATCH).map(move |ch| {
            let pages = self.ple_pages(prev, ch);
            for &tk in ch { self.ple_rows(&mut prev, tk); }
            pages
        })
    }

    pub fn ple_read(&self, rows: &[u64], out: &mut [f32]) {
        let (table, d) = (self.w.get("per_layer_token_embd.weight").unwrap(), self.cfg.n_embd_ple);
        debug_assert_eq!(out.len(), rows.len() * d, "ple_read: {} rows into {} values", rows.len(), out.len());
        let direct = self.ple.as_ref().and_then(|p| p.direct.as_ref());
        // Rows in the RAM tier first (`ngram_cache`), the rest from the drive.
        let tier = self.ngram_cache().map(|c| c.rows());
        let rb = table.row_bytes();
        let mut buf = Vec::new();
        for (r, e) in rows.iter().zip(out.chunks_exact_mut(d)) {
            let at = table.data.as_ptr() as usize + *r as usize * rb;
            if let Some(b) = tier.as_ref().filter(|_| (*r as usize + 1) * rb <= table.data.len()).and_then(|c| c.get(at, rb)) {
                table.row_of(b, e);
                continue;
            }
            match direct.map(|f| f.read(*r as usize, &mut buf)) {
                Some(Ok(b)) => table.row_of(b, e),
                Some(Err(err)) => { crate::say!("PLE row {r}: {err}; read through the map"); table.row(*r as usize, e) }
                None => table.row(*r as usize, e),
            }
        }
    }

    /// The PLE block (`build_ple`) on the stack `r`: a per-stream gate from key·query scales the value, and the
    /// normalized gated rows feed a causal conv dilated by the n-gram size. r += gated + silu(conv).
    fn ple(&self, il: usize, r: &mut [f32], emb: &[f32], hist: &mut [f32]) {
        let q = OnceCell::new();
        let key = self.mv_cached(&self.t(il, "ple_key.weight"), emb, &q);
        let value = self.mv_cached(&self.t(il, "ple_value.weight"), emb, &q);
        self.ple_mix(il, r, &key, &value, hist);
    }

    /// `ple` after its two projections of the embedding: `key_raw` = ple_key · emb, `value` = ple_value · emb.
    fn ple_mix(&self, il: usize, r: &mut [f32], key_raw: &[f32], value: &[f32], hist: &mut [f32]) {
        let (n, d) = (self.cfg.n_embd, r.len());
        let mut key = vec![0f32; d];
        self.gnorm(key_raw, &self.f(il, "ple_norm_key.weight"), &mut key);
        let mut query = vec![0f32; d];
        self.gnorm(r, &self.f(il, "ple_norm_query.weight"), &mut query);
        let mut gated = vec![0f32; d];
        for (c, gc) in gated.chunks_exact_mut(n).enumerate() {
            let s = key[c * n..(c + 1) * n].iter().zip(&query[c * n..(c + 1) * n]).map(|(a, b)| a * b).sum::<f32>() / (n as f32).sqrt();
            let sign = if s > 0.0 { 1.0 } else if s < 0.0 { -1.0 } else { 0.0 };
            let gate = ops::sigmoid(sign * s.abs().max(1e-6).sqrt());
            for (o, v) in gc.iter_mut().zip(value) { *o = v * gate; }
        }
        let mut norm = vec![0f32; d];
        self.gnorm(&gated, &self.f(il, "ple_norm_conv.weight"), &mut norm);
        let kw = self.f(il, "ple_conv1d.weight"); // [channel][tap]
        let hist_ref: &[f32] = &*hist;
        r.par_chunks_mut(1024).enumerate().for_each(|(c, dst)| {
            let base = c * 1024;
            for (off, ro) in dst.iter_mut().enumerate() {
                let i = base + off;
                let mut acc = kw[i * PLE_KERNEL + PLE_KERNEL - 1] * norm[i];
                for k in 0..PLE_KERNEL - 1 { acc += kw[i * PLE_KERNEL + k] * hist_ref[k * PLE_NGRAM * d + i]; }
                *ro += gated[i] + ops::silu(acc);
            }
        });
        hist.copy_within(d.., 0);
        hist[(PLE_HIST - 1) * d..].copy_from_slice(&norm);
    }

    /// One decoder block (mixer and FFN, each with residual) on x at position `pos`.
    fn block(&self, il: usize, x: &mut [f32], ls: &mut LayerState, pos: usize, rope_pos: [i32; 4]) {
        let c = &self.cfg;
        let mut h = vec![0f32; c.n_embd];
        ops::rms_norm(x, &self.f(il, "attn_norm.weight"), c.eps, &mut h);
        let sandwich = self.sandwich();
        let post = |y: Vec<f32>, w: &str| {
            if !sandwich { return y; }
            let mut out = vec![0f32; y.len()];
            ops::rms_norm(&y, &self.f(il, w), c.eps, &mut out);
            out
        };
        let mix = match ls {
            LayerState::Recurrent { conv, .. } if c.layers[il] == LayerKind::Conv => self.shortconv(il, std::slice::from_ref(&h), conv).pop().unwrap(),
            LayerState::Recurrent { conv, s } => self.deltanet(il, &h, conv, s),
            LayerState::Attn { k, v, ik } => self.attention(il, &h, k, v, ik, pos, rope_pos),
        };
        for (a, b) in x.iter_mut().zip(&post(mix, "post_attention_norm.weight")) { *a += b; }
        ops::rms_norm(x, &self.f(il, if sandwich { "ffn_norm.weight" } else { "post_attention_norm.weight" }), c.eps, &mut h);
        let ffn = if c.is_moe_layer(il) { self.moe(il, &h) } else { self.dense_ffn(il, &h) };
        for (a, b) in x.iter_mut().zip(&post(ffn, "post_ffw_norm.weight")) { *a += b; }
    }

    /// Logits of the output head on rms_norm(x) with weights `norm`.
    fn head(&self, x: &[f32], norm: &[f32]) -> Vec<f32> {
        let mut h = vec![0f32; self.cfg.n_embd];
        ops::rms_norm(x, norm, self.cfg.eps, &mut h);
        let head = self.w.get("output.weight").or_else(|_| self.w.get("token_embd.weight")).unwrap();
        // A dense rotated file's head is rotated, for the trunk and the MTP draft alike.
        let h = match self.cfg.hadamard.as_ref().filter(|r| r.dense) { Some(r) => r.rotated(&h), None => h };
        self.mv(&head, &h)
    }

    /// The rotation (`config::Hadamard`) the matrices of block `il` read: none in the MTP draft block of a dense file,
    /// which is stored plain (see the check in `Hadamard::from_gguf`).
    fn rot(&self, il: usize) -> Option<&crate::config::Hadamard> {
        self.cfg.hadamard.as_ref().filter(|r| !r.dense || il < self.cfg.n_layer)
    }

    /// The input of a matrix of block `il` of a rotated dense file (`config::Hadamard::dense`) as that matrix reads it.
    fn dense_rot<'x>(&self, il: usize, x: &'x [f32]) -> std::borrow::Cow<'x, [f32]> {
        match self.rot(il).filter(|r| r.dense) { Some(r) => r.rotated(x).into(), None => x.into() }
    }

    fn dense_rot_batch<'x>(&self, il: usize, xs: &'x [Vec<f32>]) -> std::borrow::Cow<'x, [Vec<f32>]> {
        match self.rot(il).filter(|r| r.dense) {
            Some(r) => xs.iter().map(|x| r.rotated(x)).collect::<Vec<_>>().into(),
            None => xs.into(),
        }
    }

    /// MTP draft (`nextn` block, stored as layer n_layer): logits for the token after `token`, from `hid`, the main
    /// model's last hidden state at the position that predicted `token`. Input is eh_proj [enorm(embed), hnorm(hid)].
    pub fn mtp_step(&self, ms: &mut Mtp, hid: &[f32], token: u32) -> (Vec<f32>, Vec<f32>) {
        let (c, il) = (&self.cfg, self.cfg.n_layer);
        let n = c.n_embd;
        if c.hc_n > 0 { return self.mtp_step_hc(ms, hid, token); }
        let mut eh = vec![0f32; 2 * n];
        ops::rms_norm(&self.embed(token), &self.f(il, "nextn.enorm.weight"), c.eps, &mut eh[..n]);
        ops::rms_norm(hid, &self.f(il, "nextn.hnorm.weight"), c.eps, &mut eh[n..]);
        let mut x = self.mv(&self.t(il, "nextn.eh_proj.weight"), &eh);
        let rope_pos = [ms.pos as i32; 4];
        self.block(il, &mut x, &mut ms.kv, ms.pos, rope_pos);
        ms.pos += 1;
        (self.head(&x, &self.f(il, "nextn.shared_head_norm.weight")), x)
    }

    fn project_streams(&self, proj: &Tensor, e: &[f32], hn: &[f32]) -> Vec<f32> {
        let n = e.len();
        assert_eq!(proj.cols, 2 * n);
        let mut out = vec![0.0; hn.len() / n * proj.rows];
        let kernel = self.integer_kernel(proj);
        // Only whole Q8_K blocks are independent of the following stream's values.
        let shared = if kernel.is_some() { n / 256 * 256 } else { 0 };
        let mut blocks = cpu_moe::quantize_q8k(&e[..shared]);
        let mut tail = vec![0.0; proj.cols - shared];
        tail[..n - shared].copy_from_slice(&e[shared..]);
        for (h, y) in hn.chunks_exact(n).zip(out.chunks_exact_mut(proj.rows)) {
            tail[n - shared..].copy_from_slice(h);
            if let Some(dot) = kernel {
                blocks.truncate(shared / 256);
                blocks.extend(cpu_moe::quantize_q8k(&tail));
                cpu_moe::matvec_q8k(proj, &blocks, y, dot);
            } else if self.fast_matvec {
                proj.matmul(&tail, 1, y);
            } else {
                proj.matvec(&tail, y);
            }
        }
        out
    }

    /// qwen4exp draft step (llama.cpp `graph_mtp`): `hid` is the hc_n x n_embd stack. Every stream is projected
    /// on its own from [enorm(embed), hnorm(stream)], then the nextn block runs as a hyper-connection layer with
    /// plain attention (no PLE, no QSA). Returns the logits and the new stack, which is `hid` of the next draft.
    fn mtp_step_hc(&self, ms: &mut Mtp, hid: &[f32], token: u32) -> (Vec<f32>, Vec<f32>) {
        let (c, il) = (&self.cfg, self.cfg.n_layer);
        let n = c.n_embd;
        let mut e = vec![0f32; n];
        ops::rms_norm(&self.embed(token), &self.f(il, "nextn.enorm.weight"), c.eps, &mut e);
        let mut hn = vec![0f32; hid.len()];
        self.gnorm(hid, &self.f(il, "nextn.hnorm.weight"), &mut hn);
        let proj = self.t(il, "nextn.eh_proj.weight");
        let mut r = self.project_streams(&proj, &e, &hn);
        let (h, inj) = self.hc_read(&r, &format!("blk.{il}.hc_attn_"));
        let LayerState::Attn { k, v, ik } = &mut ms.kv else { unreachable!("the nextn block is an attention layer") };
        Self::hc_write(&mut r, &self.attention(il, &h, k, v, ik, ms.pos, [ms.pos as i32; 4]), &inj);
        let (h, inj) = self.hc_read(&r, &format!("blk.{il}.hc_ffn_"));
        Self::hc_write(&mut r, &self.moe(il, &h), &inj);
        ms.pos += 1;
        let (h, _) = self.hc_read(&r, &format!("blk.{il}.nextn.hc_head_"));
        (self.mv(&self.w.get("output.weight").unwrap(), &h), r)
    }

    /// LFM3 normalizes each mixer and FFN output before its residual add, and the FFN reads `ffn_norm`.
    fn sandwich(&self) -> bool { self.cfg.arch == "lfm3" }

    /// The sigmoid output gate of an attention layer: one value per channel (MiniCPM5) or per head (LFM3).
    fn output_gate(&self, out: &mut [f32], gate: &[f32]) {
        let width = out.len() / gate.len();
        for (oh, &g) in out.chunks_exact_mut(width).zip(gate) {
            let g = ops::sigmoid(g);
            for o in oh { *o *= g; }
        }
    }

    /// LFM3 gated short convolution of the normed inputs `hs`: `in_proj` to [B | C | x], a causal depthwise
    /// convolution of B * x over `conv_l` tokens (no activation), C times that, then `out_proj`. `conv` keeps the
    /// last `conv_l - 1` products, oldest first.
    fn shortconv(&self, il: usize, hs: &[Vec<f32>], conv: &mut [f32]) -> Vec<Vec<f32>> {
        let n = self.cfg.n_embd;
        let bcx = self.mm(&self.t(il, "shortconv.in_proj.weight"), hs, &OnceCell::new());
        let bx: Vec<Vec<f32>> = bcx.iter().map(|r| r[..n].iter().zip(&r[2 * n..]).map(|(b, x)| b * x).collect()).collect();
        let mut ys = delta::convolve(conv, &self.f(il, "shortconv.conv.weight"), &bx, self.cfg.conv_l, false);
        for (y, r) in ys.iter_mut().zip(&bcx) {
            for (v, c) in y.iter_mut().zip(&r[n..2 * n]) { *v *= c; }
        }
        self.mm(&self.t(il, "shortconv.out_proj.weight"), &ys, &OnceCell::new())
    }

    fn deltanet(&self, il: usize, h: &[f32], conv: &mut [f32], s: &mut [f32]) -> Vec<f32> {
        let hr = self.dense_rot(il, h);
        let (qr, qh) = (OnceCell::new(), OnceCell::new());
        let qkv = self.mv_cached(&self.t(il, "attn_qkv.weight"), &hr, &qr);
        let z = self.mv_cached(&self.t(il, "attn_gate.weight"), &hr, &qr);
        let beta = self.mv_cached(&self.t(il, "ssm_beta.weight"), h, &qh);
        let alpha = self.mv_cached(&self.t(il, "ssm_alpha.weight"), h, &qh);
        let out = self.deltanet_mix(il, &[qkv], &[z], &[beta], &[alpha], conv, s);
        self.mv(&self.t(il, "ssm_out.weight"), &out[0])
    }

    /// Convolution, recurrence, norm and gate, advancing `conv` and `s`. A worker
    /// walks the tokens in order for its head while the state is still in cache.
    fn deltanet_mix(&self, il: usize, qkv: &[Vec<f32>], z: &[Vec<f32>], beta: &[Vec<f32>], alpha: &[Vec<f32>],
                    conv: &mut [f32], s: &mut [f32]) -> Vec<Vec<f32>> {
        let c = &self.cfg;
        let (dk, nk, nv) = (c.ssm_d_state, c.ssm_n_group, c.ssm_dt_rank);
        let (dv, nt) = (c.ssm_dv(), qkv.len());
        let mut ys = delta::convolve(conv, &self.f(il, "ssm_conv1d.weight"), qkv, c.ssm_conv, true);
        ys.par_iter_mut().for_each(|y| {
            for hd in y[..2 * nk * dk].chunks_exact_mut(dk) { ops::l2_norm(hd, c.eps); }
        });
        let (dt_bias, a) = (self.f(il, "ssm_dt.bias"), self.f(il, "ssm_a"));
        let norm_w = self.f(il, "ssm_norm.weight");
        let scale = 1.0 / (dk as f32).sqrt();
        let mut heads = vec![0f32; nv * nt * dv];
        // qwen4exp gates with sigmoid(z), the others with silu(z)
        let gate = if c.arch == "qwen4exp" { ops::sigmoid } else { ops::silu };
        heads.par_chunks_mut(nt * dv).zip(s.par_chunks_mut(dv * dk)).enumerate().for_each(|(vh, (head, sm))| {
            let kh = if c.k_interleave { vh / (nv / nk) } else { vh % nk };
            let mut o = vec![0f32; dv];
            for (t, oh) in head.chunks_exact_mut(dv).enumerate() {
                let (q, rest) = ys[t].split_at(nk * dk);
                let (k, v) = rest.split_at(nk * dk);
                let g = ops::softplus(alpha[t][vh] + dt_bias[vh]) * a[vh];
                let keys = kh * dk..(kh + 1) * dk;
                let values = vh * dv..(vh + 1) * dv;
                delta::update(sm, &q[keys.clone()], &k[keys], &v[values.clone()], ops::sigmoid(beta[t][vh]),
                    g.exp(), scale, &mut o, self.fast_matvec);
                ops::rms_norm(&o, &norm_w, c.eps, oh);
                for (x, zz) in oh.iter_mut().zip(&z[t][values]) { *x *= gate(*zz); }
            }
        });
        let mut out = if nt == 1 { vec![heads] } else {
            (0..nt).into_par_iter().map(|t| {
                let mut row = Vec::with_capacity(nv * dv);
                for h in heads.chunks_exact(nt * dv) { row.extend_from_slice(&h[t * dv..(t + 1) * dv]); }
                row
            }).collect()
        };
        if let Some(r) = self.rot(il).filter(|r| r.dense) {
            for row in &mut out { r.rotate_ssm_out(row, nk, nv); }
        }
        out
    }

    /// Batched `deltanet_mix` over a chunk of tokens with bit-identical state and outputs.
    /// Runs conv+SiLU across independent heads in parallel (updating `conv` once at the end),
    /// then advances each value head across all tokens in the chunk so its state stays hot in L2.
    fn deltanet_mix_batch(
        &self, il: usize, qkv: &[Vec<f32>], z: &[Vec<f32>], beta: &[Vec<f32>], alpha: &[Vec<f32>],
        conv: &mut [f32], s: &mut [f32],
    ) -> Vec<Vec<f32>> {
        let nt = qkv.len();
        let c = &self.cfg;
        let (dk, nk, nv) = (c.ssm_d_state, c.ssm_n_group, c.ssm_dt_rank);
        let dv = c.ssm_dv();
        let channels = c.ssm_d_inner + 2 * nk * dk;
        let kw = c.ssm_conv;
        let v_base = 2 * nk * dk;
        if nt <= 1 || kw < 2 || v_base + nv * dv != channels {
            return self.deltanet_mix(il, qkv, z, beta, alpha, conv, s);
        }
        let hist = kw - 1;
        let (dt_bias, a) = (self.f(il, "ssm_dt.bias"), self.f(il, "ssm_a"));
        let betas: Vec<Vec<f32>> = beta.iter().map(|bt| bt.iter().map(|&b| ops::sigmoid(b)).collect()).collect();
        let decays: Vec<Vec<f32>> = alpha.iter().map(|at| {
            at.iter().enumerate().map(|(i, &al)| (ops::softplus(al + dt_bias[i]) * a[i]).exp()).collect()
        }).collect();

        let w = self.f(il, "ssm_conv1d.weight");
        let conv_ref: &[f32] = &*conv;
        let conv_head = |ch0: usize, dim: usize, l2: bool| -> Vec<f32> {
            let mut buf = vec![0f32; nt * dim];
            for t in 0..nt {
                let dst = &mut buf[t * dim..(t + 1) * dim];
                for d in 0..dim {
                    let ch = ch0 + d;
                    let wc = &w[ch * kw..(ch + 1) * kw];
                    let mut acc = 0.0f32;
                    for k in 0..hist {
                        let prev = if t + k < hist { conv_ref[(t + k) * channels + ch] } else { qkv[t + k - hist][ch] };
                        acc += prev * wc[k];
                    }
                    acc += qkv[t][ch] * wc[hist];
                    dst[d] = ops::silu(acc);
                }
                if l2 { ops::l2_norm(dst, c.eps); }
            }
            buf
        };

        let qk_heads: Vec<Vec<f32>> = (0..2 * nk).into_par_iter().map(|idx| conv_head(idx * dk, dk, true)).collect();
        let (q_heads, k_heads) = qk_heads.split_at(nk);

        let norm_w = self.f(il, "ssm_norm.weight");
        let scale = 1.0 / (dk as f32).sqrt();
        let gate = if c.arch == "qwen4exp" { ops::sigmoid } else { ops::silu };

        let head_outs: Vec<Vec<f32>> = s.par_chunks_mut(dv * dk).enumerate().map(|(vh, sm)| {
            let v_buf = conv_head(v_base + vh * dv, dv, false);
            let kh = if c.k_interleave { vh / (nv / nk) } else { vh % nk };
            let (qh_all, kh_all) = (&q_heads[kh], &k_heads[kh]);
            let mut hout = vec![0f32; nt * dv];
            let mut o_vec = vec![0f32; dv];
            for t in 0..nt {
                let qh = &qh_all[t * dk..(t + 1) * dk];
                let khv = &kh_all[t * dk..(t + 1) * dk];
                let vv = &v_buf[t * dv..(t + 1) * dv];
                let oh = &mut hout[t * dv..(t + 1) * dv];
                let decay = decays[t][vh];
                let bt = betas[t][vh];
                delta::update(sm, qh, khv, vv, bt, decay, scale, &mut o_vec, self.fast_matvec);
                ops::rms_norm(&o_vec, &norm_w, c.eps, oh);
                for (x, zz) in oh.iter_mut().zip(&z[t][vh * dv..(vh + 1) * dv]) { *x *= gate(*zz); }
            }
            hout
        }).collect();

        if nt >= hist {
            for k in 0..hist {
                conv[k * channels..(k + 1) * channels].copy_from_slice(&qkv[nt - hist + k]);
            }
        } else {
            conv.copy_within(nt * channels.., 0);
            for t in 0..nt {
                conv[(hist - nt + t) * channels..(hist - nt + t + 1) * channels].copy_from_slice(&qkv[t]);
            }
        }

        let rot = self.rot(il).filter(|r| r.dense);
        (0..nt).map(|t| {
            let mut out = vec![0f32; nv * dv];
            for vh in 0..nv {
                out[vh * dv..(vh + 1) * dv].copy_from_slice(&head_outs[vh][t * dv..(t + 1) * dv]);
            }
            if let Some(r) = rot { r.rotate_ssm_out(&mut out, nk, nv); }
            out
        }).collect()
    }

    /// RoPE for one head: 1-D when the model has no M-RoPE sections, otherwise `[t, y, x, z]`.
    fn rope(&self, x: &mut [f32], kv_pos: usize, rope_pos: [i32; 4]) {
        if self.cfg.rope_norm {
            return ops::rope_norm(x, self.cfg.n_rot, kv_pos, self.cfg.rope_base);
        }
        match self.cfg.mrope_sections {
            Some(sections) => ops::rope_mrope(x, self.cfg.n_rot, rope_pos, sections, self.cfg.rope_base),
            None => ops::rope_neox(x, self.cfg.n_rot, kv_pos, self.cfg.rope_base),
        }
    }

    /// `rope` of attention layer `il`. LFM3's sliding-window layers use their own base; its full-attention layers
    /// divide each angle by `rope_freqs`.
    fn rope_layer(&self, il: usize, x: &mut [f32], kv_pos: usize, rope_pos: [i32; 4]) {
        let c = &self.cfg;
        if c.arch != "lfm3" { return self.rope(x, kv_pos, rope_pos); }
        if c.swa.get(il).copied().unwrap_or(false) {
            ops::rope_neox(x, c.n_rot, kv_pos, c.rope_base_swa);
        } else {
            ops::rope_neox_factors(x, c.n_rot, kv_pos, c.rope_base, &self.rope_freqs);
        }
    }

    /// QSA (qwen4exp sparse attention): the cells row `pos` attends to, or None for all of them. Keys are pooled
    /// in blocks of QSA_POOL cells: mean of the raw indexer keys, RMS-normed and rotated to the block's first
    /// position. Each complete block scores sum over heads of relu(q_h . k) / sqrt(head_dim); the top
    /// idx_top_k / QSA_POOL blocks (ties to the lower block) and the incomplete tail block are kept. Dense while
    /// there are no more complete blocks than that. Mirrors llama.cpp qwen4exp.cpp `build_qsa_sel`.
    fn qsa(&self, il: usize, h: &[f32], ik: &mut Vec<f32>, pos: usize, rope_pos: [i32; 4]) -> Option<Vec<usize>> {
        let c = &self.cfg;
        if c.idx_top_k == 0 || il >= c.n_layer || self.w.layer(il, "indexer.k_proj.weight").is_err() { return None; }
        self.qsa_append(il, ik, &self.mv(&self.t(il, "indexer.k_proj.weight"), h), pos);
        if (pos + 1) / QSA_POOL <= c.idx_top_k / QSA_POOL { return None; }
        Some(self.qsa_select(il, &self.mv(&self.t(il, "indexer.q_proj.weight"), h), ik, pos, rope_pos))
    }

    /// `qsa` of each of `hs` at positions `pos`, `pos + 1`, ...: the indexer projections once for the chunk, each
    /// token's key appended before its own selection. `q` holds the quantized `hs`.
    fn qsa_batch(&self, il: usize, hs: &[Vec<f32>], ik: &mut Vec<f32>, pos: usize, rope: &[[i32; 4]], q: &OnceCell<Vec<Vec<Q8K>>>) -> Vec<Option<Vec<usize>>> {
        let c = &self.cfg;
        if c.idx_top_k == 0 || il >= c.n_layer || self.w.layer(il, "indexer.k_proj.weight").is_err() { return vec![None; hs.len()]; }
        let kp = self.mm(&self.t(il, "indexer.k_proj.weight"), hs, q);
        let top = c.idx_top_k / QSA_POOL;
        let qp = if (pos + hs.len()) / QSA_POOL > top { self.mm(&self.t(il, "indexer.q_proj.weight"), hs, q) } else { Vec::new() };
        kp.iter().enumerate().map(|(t, k)| {
            self.qsa_append(il, ik, k, pos + t);
            ((pos + t + 1) / QSA_POOL > top).then(|| self.qsa_select(il, &qp[t], ik, pos + t, rope[t]))
        }).collect()
    }

    // Every future query uses the same pooled, normalized, rotated key. Write it once
    // when the fourth row arrives. Only that new row changes, so rewinding to a partial
    // block by truncating the vector leaves all of its original keys intact.
    fn qsa_append(&self, il: usize, ik: &mut Vec<f32>, key: &[f32], pos: usize) {
        ik.extend_from_slice(key);
        if self.fast_matvec && (pos + 1).is_multiple_of(QSA_POOL) {
            let d = self.cfg.idx_head_dim;
            let start = pos + 1 - QSA_POOL;
            let mut mean = vec![0.0; d];
            Self::qsa_mean(&ik[start * d..], &mut mean);
            let pooled = &mut ik[pos * d..];
            ops::rms_norm(&mean, &self.f(il, "indexer.k_norm.weight"), self.cfg.eps, pooled);
            self.rope(pooled, start, [start as i32; 4]);
        }
    }

    fn qsa_mean(block: &[f32], mean: &mut [f32]) {
        debug_assert_eq!(block.len(), QSA_POOL * mean.len());
        mean.fill(0.0);
        for key in block.chunks_exact(mean.len()) {
            for (m, x) in mean.iter_mut().zip(key) { *m += x / QSA_POOL as f32; }
        }
    }

    /// The QSA cells of row `pos` from its raw indexer query `qr`, once there are more complete blocks than the top.
    fn qsa_select(&self, il: usize, qr: &[f32], ik: &[f32], pos: usize, rope_pos: [i32; 4]) -> Vec<usize> {
        let c = &self.cfg;
        let (nh, d) = (c.idx_n_head, c.idx_head_dim);
        let (nb, top) = ((pos + 1) / QSA_POOL, c.idx_top_k / QSA_POOL);
        let qn = self.f(il, "indexer.q_norm.weight");
        let mut q = vec![0f32; nh * d];
        for i in 0..nh {
            ops::rms_norm(&qr[i * d..(i + 1) * d], &qn, c.eps, &mut q[i * d..(i + 1) * d]);
            self.rope(&mut q[i * d..(i + 1) * d], pos, rope_pos);
        }
        let mut score = vec![0f32; nb];
        if self.fast_matvec {
            attention::index_scores(&q, ik, d, &mut score);
        } else {
            let kn = self.f(il, "indexer.k_norm.weight");
            let (mut mean, mut k) = (vec![0f32; d], vec![0f32; d]);
            for (b, s) in score.iter_mut().enumerate() {
                let start = b * QSA_POOL;
                Self::qsa_mean(&ik[start * d..(start + QSA_POOL) * d], &mut mean);
                ops::rms_norm(&mean, &kn, c.eps, &mut k);
                self.rope(&mut k, start, [start as i32; 4]);
                *s = attention::index_score(&q, &k);
            }
        }
        let mut blocks = ops::top_indices(&score, top);
        blocks.sort_unstable();
        blocks.iter().flat_map(|b| b * QSA_POOL..(b + 1) * QSA_POOL).chain(nb * QSA_POOL..pos + 1).collect()
    }

    fn attention(&self, il: usize, h: &[f32], kc: &mut Vec<f32>, vc: &mut Vec<f32>, ik: &mut Vec<f32>, pos: usize, rope_pos: [i32; 4])
        -> Vec<f32> {
        let cells = self.qsa(il, h, ik, pos, rope_pos).unwrap_or_else(|| self.cells(il, pos));
        let h = &*self.dense_rot(il, h);
        let q = OnceCell::new();
        let qg = self.mv_cached(&self.t(il, "attn_q.weight"), h, &q);
        let kraw = self.mv_cached(&self.t(il, "attn_k.weight"), h, &q);
        let v = self.mv_cached(&self.t(il, "attn_v.weight"), h, &q);
        let mut out = self.attn_mix(il, &qg, &kraw, &v, kc, vc, &cells, pos, rope_pos);
        if matches!(self.cfg.arch.as_str(), "minicpm5_moe" | "lfm3") {
            self.output_gate(&mut out, &self.mv_cached(&self.t(il, "attn_gate.weight"), h, &q));
        }
        self.mv(&self.t(il, "attn_output.weight"), &self.dense_rot(il, &out))
    }

    /// The cache cells row `pos` attends to without QSA: all up to it, or the window of a sliding-window layer.
    fn cells(&self, il: usize, pos: usize) -> Vec<usize> {
        let c = &self.cfg;
        if c.swa.get(il).copied().unwrap_or(false) { ((pos + 1).saturating_sub(c.n_swa)..=pos).collect() } else { (0..pos + 1).collect() }
    }

    /// The token's part of `attention` between its projections and `attn_output`: q/k norms and RoPE, the cache
    /// append, attention over `cells` and the output gate. Returns the input of `attn_output` before `dense_rot`.
    fn attn_mix(&self, il: usize, qg: &[f32], kraw: &[f32], v: &[f32], kc: &mut Vec<f32>, vc: &mut Vec<f32>, cells: &[usize], pos: usize, rope_pos: [i32; 4]) -> Vec<f32> {
        let c = &self.cfg;
        let use_rope = c.rope_layer.get(il).copied().unwrap_or(true);
        let sinks = if c.attn_sinks { self.f(il, "attn_sinks.weight") } else { Default::default() };
        let (hd, nh, nkv) = (c.head_dim, c.n_head, c.n_head_kv);
        let qs = if c.q_gate { 2 * hd } else { hd };  // per-head row of attn_q: query, then the gate if any
        let norms = if matches!(c.arch.as_str(), "minicpm5_moe" | "nanbeige") { None } else { Some((self.f(il, "attn_q_norm.weight"), self.f(il, "attn_k_norm.weight"))) };
        // Precompute (cos, sin) once for all Q and K heads at this position on 1-D RoPE models.
        let rope_cs = if use_rope && c.mrope_sections.is_none() && c.arch != "lfm3" {
            let p = pos as f64;
            let mut cos = Vec::with_capacity(self.rope_inv_freq.len());
            let mut sin = Vec::with_capacity(self.rope_inv_freq.len());
            for &freq in &self.rope_inv_freq {
                let (s, cv) = (p * freq).sin_cos();
                cos.push(cv as f32);
                sin.push(s as f32);
            }
            Some((cos, sin))
        } else {
            None
        };
        let mut q = vec![0f32; nh * hd];
        for i in 0..nh {
            let qh = &mut q[i * hd..(i + 1) * hd];
            if let Some((qn, _)) = &norms { ops::rms_norm(&qg[i * qs..i * qs + hd], qn, c.eps, qh); }
            else { qh.copy_from_slice(&qg[i * qs..i * qs + hd]); }
            if let Some((cos, sin)) = &rope_cs {
                if c.rope_norm { ops::rope_norm_cs(qh, cos, sin); } else { ops::rope_neox_cs(qh, cos, sin); }
            } else if use_rope {
                self.rope_layer(il, qh, pos, rope_pos);
            }
        }
        let mut k = vec![0f32; nkv * hd];
        for i in 0..nkv {
            let kh = &mut k[i * hd..(i + 1) * hd];
            if let Some((_, kn)) = &norms { ops::rms_norm(&kraw[i * hd..(i + 1) * hd], kn, c.eps, kh); }
            else { kh.copy_from_slice(&kraw[i * hd..(i + 1) * hd]); }
            if let Some((cos, sin)) = &rope_cs {
                if c.rope_norm { ops::rope_norm_cs(kh, cos, sin); } else { ops::rope_neox_cs(kh, cos, sin); }
            } else if use_rope {
                self.rope_layer(il, kh, pos, rope_pos);
            }
        }
        kc.extend_from_slice(&k);
        vc.extend_from_slice(v);
        let mut out = attention::mix(&q, kc, vc, nkv, hd, cells, &sinks, self.fast_matvec);
        if c.q_gate {
            for (i, oh) in out.chunks_exact_mut(hd).enumerate() {
                let gate = &qg[i * qs + hd..(i + 1) * qs];
                for (o, gg) in oh.iter_mut().zip(gate) { *o *= ops::sigmoid(*gg); }
            }
        }
        out
    }

    fn ffn(&self, il: usize, gate: &Tensor, up: &Tensor, down: &Tensor, down_name: &str, expert: Option<usize>, h: &[f32]) -> Vec<f32> {
        // A routed expert of a Gyro file reads rotated inputs (`config::Hadamard`); the LoRA delta reads the plain ones.
        // The shared expert (also called with an expert index) reads plain inputs.
        let rot = self.rot(il).filter(|r| r.dense || down_name == "ffn_down_exps.weight");
        let hr = rot.map(|r| r.rotated(h));
        let h = hr.as_deref().unwrap_or(h);
        let activation = OnceCell::new();
        let mut a = self.mv_cached(gate, h, &activation);
        let u = self.mv_cached(up, h, &activation);
        if self.fast_matvec && a.len() >= 4096 {
            a.par_chunks_mut(1024).zip(u.par_chunks(1024)).for_each(|(ac, uc)| {
                for (x, &uv) in ac.iter_mut().zip(uc) { *x = ops::silu(*x) * uv; }
            });
        } else {
            for (x, uv) in a.iter_mut().zip(u) { *x = ops::silu(*x) * uv; }
        }
        let mut y = match rot { Some(r) => self.mv(down, &r.rotated(&a)), None => self.mv(down, &a) };
        if !self.loras.is_empty() && down_name == "ffn_down_exps.weight" {
            self.lora_delta(&format!("blk.{il}.{down_name}"), &a, &mut y, expert);
        }
        y
    }

    fn dense_ffn(&self, il: usize, h: &[f32]) -> Vec<f32> {
        self.ffn(il, &self.t(il, "ffn_gate.weight"), &self.t(il, "ffn_up.weight"), &self.t(il, "ffn_down.weight"), "ffn_down.weight", None, h)
    }

    fn moe(&self, il: usize, h: &[f32]) -> Vec<f32> {
        if self.w.layer(il, "ffn_up_shexp.weight").is_err() { return self.routed_experts(il, h); }
        let shared = || {
            // Flint's shared expert is always on; Qwen's has a sigmoid gate.
            let s = match self.w.layer(il, "ffn_gate_inp_shexp.weight") {
                Ok(sg) => ops::sigmoid(self.mv(&sg, h)[0]),
                Err(_) => 1.0,
            };
            (s, self.ffn(il, &self.t(il, "ffn_gate_shexp.weight"), &self.t(il, "ffn_up_shexp.weight"), &self.t(il, "ffn_down_shexp.weight"), "ffn_down_shexp.weight", Some(0), h))
        };
        // The shared expert runs beside the routed ones (it is as small as one of them).
        let (mut y, (s, o)) = rayon::join(|| self.routed_experts(il, h), shared);
        for (a, b) in y.iter_mut().zip(o) { *a += s * b; }
        y
    }

    /// Router scores, top-k and normalized weights: (expert, weight) pairs.
    pub fn route(&self, il: usize, h: &[f32]) -> Vec<(usize, f32)> {
        self.route_layer_logits(il, self.mv(&self.t(il, "ffn_gate_inp.weight"), h))
    }

    /// `route` from the router's output `p`.
    fn route_logits(&self, mut p: Vec<f32>) -> Vec<(usize, f32)> {
        let c = &self.cfg;
        if c.router_sigmoid {
            for v in &mut p { *v = ops::sigmoid(*v); }
        } else {
            ops::softmax(&mut p);
        }
        select_experts(&p, None, c.n_expert_used, c.expert_weights_scale)
    }

    /// MiniCPM5's selection bias is stored separately for each layer.
    fn route_layer_logits(&self, il: usize, mut p: Vec<f32>) -> Vec<(usize, f32)> {
        let c = &self.cfg;
        if c.arch != "minicpm5_moe" { return self.route_logits(p); }
        for v in &mut p { *v = ops::sigmoid(*v); }
        let bias = self.f(il, "exp_probs_b.bias");
        select_experts(&p, Some(&bias), c.n_expert_used, c.expert_weights_scale)
    }

    /// Router, top-k and the weighted sum of routed experts (no shared expert).
    pub fn routed_experts(&self, il: usize, h: &[f32]) -> Vec<f32> {
        let (gate, up, down) = (self.t(il, "ffn_gate_exps.weight"), self.t(il, "ffn_up_exps.weight"), self.t(il, "ffn_down_exps.weight"));
        let n = self.cfg.n_expert;
        let mut y = vec![0f32; self.cfg.n_embd];
        let route = self.route(il, h);
        let expert = |&(e, _): &(usize, f32)| self.ffn(il, &gate.expert(e, n), &up.expert(e, n), &down.expert(e, n), "ffn_down_exps.weight", Some(e), h);
        // One expert's matvecs are too small to keep every core busy (512 rows on Qwen4), so the experts run side by
        // side. Each output is the same either way and the sum keeps the route's order: same bits.
        let outs: Vec<Vec<f32>> = route.par_iter().map(expert).collect();
        for ((_, w), o) in route.iter().zip(outs) {
            for (a, b) in y.iter_mut().zip(o) { *a += w * b; }
        }
        y
    }
}


pub fn load_lora(path: &str, scale: f32) -> anyhow::Result<Lora> {
    use crate::quant::GgmlType;
    use crate::weights::Tensor;
    anyhow::ensure!(scale.is_finite(), "lora: {path}: scale must be finite");
    let g = Gguf::open(Path::new(path))?;
    let alpha = g.meta.get("adapter.lora.alpha")
        .or_else(|| g.meta.get("adapter.lora_alpha"))
        .and_then(|v| v.as_f32())
        .unwrap_or(0.0);
    let mut bases = std::collections::BTreeSet::new();
    for name in g.tensors.keys() {
        if let Some(b) = name.strip_suffix(".lora_a") { bases.insert(b.to_string()); }
        if let Some(b) = name.strip_suffix(".lora_b") { bases.insert(b.to_string()); }
    }
    let mut entries = HashMap::new();
    for base in bases {
        let a_info = g.tensors.get(&format!("{base}.lora_a")).context("missing lora_a")?;
        let b_info = g.tensors.get(&format!("{base}.lora_b")).context("missing lora_b")?;
        let a_t = Tensor { ty: GgmlType::from_u32(a_info.ty)?, cols: a_info.dims[0] as usize, rows: a_info.dims[1..].iter().product::<u64>() as usize, data: g.bytes(a_info), scale: 1.0 };
        let b_t = Tensor { ty: GgmlType::from_u32(b_info.ty)?, cols: b_info.dims[0] as usize, rows: b_info.dims[1..].iter().product::<u64>() as usize, data: g.bytes(b_info), scale: 1.0 };
        let a_flat = a_t.to_f32();
        let b_flat = b_t.to_f32();
        let a_dims = &a_info.dims;
        let b_dims = &b_info.dims;
        anyhow::ensure!(a_dims.len() >= 2 && b_dims.len() >= 2, "lora: {base}: rank or dimensions missing");
        let n_expert = *a_dims.get(2).unwrap_or(&1) as usize;
        anyhow::ensure!(*b_dims.get(2).unwrap_or(&1) as usize == n_expert, "lora: {base}: expert count differs between lora_a and lora_b");
        // Embedding LoRAs in GGUF store lora_a as [rank, n_vocab] (row-indexed by token id) and lora_b as [rank, n_embd].
        if base == "token_embd.weight" && a_dims[0] == b_dims[0] {
            let rank = a_dims[0] as usize;
            let n_vocab = a_dims[1] as usize;
            let n_embd = b_dims[1] as usize;
            anyhow::ensure!(rank > 0 && n_vocab > 0 && n_embd > 0 && n_expert == 1, "lora: {base}: invalid embedding adapter dimensions");
            anyhow::ensure!(a_flat.len() >= n_vocab * rank, "lora: {base}: truncated lora_a");
            anyhow::ensure!(b_flat.len() >= n_embd * rank, "lora: {base}: truncated lora_b");
            entries.insert(base, LoraEntry {
                rank, in_dim: n_vocab, out_dim: n_embd, n_expert: 1,
                a: vec![a_flat[..n_vocab * rank].to_vec()],
                b: vec![b_flat[..n_embd * rank].to_vec()],
            });
            continue;
        }
        let in_dim = a_dims[0] as usize;
        let rank = a_dims[1] as usize;
        let out_dim = b_dims[1] as usize;
        anyhow::ensure!(rank > 0 && in_dim > 0 && out_dim > 0 && n_expert > 0, "lora: {base}: empty dimension");
        anyhow::ensure!(b_dims[0] as usize == rank, "lora: {base}: lora_b rank {} != lora_a rank {rank}", b_dims[0]);
        anyhow::ensure!(a_flat.len() >= n_expert * rank * in_dim, "lora: {base}: truncated lora_a");
        anyhow::ensure!(b_flat.len() >= n_expert * out_dim * rank, "lora: {base}: truncated lora_b");
        let mut a_experts = vec![vec![0f32; rank * in_dim]; n_expert];
        let mut b_experts = vec![vec![0f32; out_dim * rank]; n_expert];
        for e in 0..n_expert {
            for r in 0..rank {
                for i in 0..in_dim {
                    a_experts[e][r * in_dim + i] = a_flat[(r + e * rank) * in_dim + i];
                }
                for o in 0..out_dim {
                    b_experts[e][o * rank + r] = b_flat[(o + e * out_dim) * rank + r];
                }
            }
        }
        entries.insert(base, LoraEntry { rank, in_dim, out_dim, n_expert, a: a_experts, b: b_experts });
    }
    Ok(Lora { scale, alpha, entries })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::make_qwen3;

    #[test]
    fn qwen4_pooled_keys_match_raw_indexer_after_rewind() {
        let Some(path) = std::env::var_os("STRATA_QWEN4") else { return };
        let g = Gguf::open(path.as_ref()).unwrap();
        let mut m = Model::load_with_matvec(&g, None, &[], true).unwrap();
        m.cfg.idx_top_k = 8;
        let il = (0..m.cfg.n_layer).find(|&il| m.w.layer(il, "indexer.k_proj.weight").is_ok()).unwrap();
        let d = m.cfg.idx_head_dim;
        let (mut raw, mut cache) = (Vec::new(), Vec::new());
        let mut seed = 42u32;
        let mut random = |n| (0..n).map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed as i32 as f32 * 2e-10
        }).collect::<Vec<_>>();
        for from in [0, 15, 14, 13, 12] {
            raw.truncate(from * d);
            cache.truncate(from * d);
            for pos in from..27 {
                let key = random(d);
                raw.extend_from_slice(&key);
                m.qsa_append(il, &mut cache, &key, pos);
                if pos < 11 { continue; }
                let q = random(m.cfg.idx_n_head * d);
                let rope = [pos as i32; 4];
                let fast = m.qsa_select(il, &q, &cache, pos, rope);
                m.fast_matvec = false;
                let reference = m.qsa_select(il, &q, &raw, pos, rope);
                m.fast_matvec = true;
                assert_eq!(fast, reference, "rewind to {from}, position {pos}");
            }
        }
    }

    #[test]
    fn minicpm5_selection_bias_does_not_change_expert_weights() {
        let route = select_experts(&[0.1, 0.8, 0.4], Some(&[1.0, 0.0, -0.2]), 2, 3.66);
        assert_eq!(route.iter().map(|(i, _)| *i).collect::<Vec<_>>(), vec![0, 1]);
        assert!((route[0].1 - 3.66 * 0.1 / 0.9).abs() < 1e-6);
        assert!((route[1].1 - 3.66 * 0.8 / 0.9).abs() < 1e-6);
        let plain = select_experts(&[0.1, 0.8, 0.4], None, 2, 0.0);
        assert_eq!(plain.iter().map(|(i, _)| *i).collect::<Vec<_>>(), vec![1, 2]);
    }

    /// A tiny qwen3 with a zero Q8_0 n-gram table of 200000 rows (34 bytes each, so rows straddle pages) and PLE
    /// metadata in two heads (one per order): the rows of a token depend on the two tokens before it.
    fn ple_model(tag: &str) -> (std::path::PathBuf, Gguf) {
        let path = std::env::temp_dir().join(format!("strata-ple-pages-{}-{tag}.gguf", std::process::id()));
        crate::testutil::make_qwen3_ple_table(&path, 200_000);
        (path.clone(), Gguf::open(&path).unwrap())
    }

    fn with_ple(g: &Gguf) -> Model<'_> {
        let mut m = Model::load(g).unwrap();
        m.cfg.n_embd_ple = 32;
        m.ple = Some(Ple { mult: vec![7919, 104_729, 1_299_709], off: vec![0, 100_000], vocab: vec![99_991, 99_989], eos: 3, heads_per_ngram: 1, direct: None });
        m
    }

    fn pages_of(m: &Model, rows: &[u64]) -> Vec<(usize, usize)> {
        let t = m.w.get("per_layer_token_embd.weight").unwrap();
        let (base, rb) = (t.data.as_ptr() as usize, t.row_bytes());
        let mut p: Vec<usize> = rows.iter().flat_map(|&r| { let a = base + r as usize * rb; [a & !4095, (a + rb - 1) & !4095] }).collect();
        p.sort_unstable();
        p.dedup();
        p.into_iter().map(|a| (a, 4096)).collect()
    }

    /// A row that starts in one page and ends in the next is read ahead as both pages.
    #[test]
    fn ple_pages_covers_both_pages_of_a_row_across_a_boundary() {
        let (path, g) = ple_model("boundary");
        let m = with_ple(&g);
        let t = m.w.get("per_layer_token_embd.weight").unwrap();
        let (base, rb) = (t.data.as_ptr() as usize, t.row_bytes());
        assert_eq!(rb, 34);
        let straddles = |r: u64| { let a = base + r as usize * rb; a & !4095 != (a + rb - 1) & !4095 };
        let mut found = 0;
        for tk in 0..2000u32 {
            let mut prev = [-1i64; 2];
            let rows = m.ple_rows(&mut prev, tk);
            let pages = m.ple_pages([-1; 2], &[tk]);
            for &r in &rows {
                let a = base + r as usize * rb;
                assert!(pages.contains(&(a & !4095, 4096)), "token {tk} row {r}: first page missing");
                assert!(pages.contains(&((a + rb - 1) & !4095, 4096)), "token {tk} row {r}: last page missing");
                found += straddles(r) as usize;
            }
            assert!(pages.windows(2).all(|w| w[0].0 < w[1].0), "sorted and unique");
        }
        assert!(found > 0, "no token read a row across a page boundary: the fixture does not test it");
        std::fs::remove_file(path).ok();
    }

    /// A 300-token prompt split at the 256-token batch: the second batch hashes with the history `ple_batch`
    /// leaves after the first, not with a fresh sequence start.
    #[test]
    fn ple_page_batches_continue_the_history_across_the_batch_boundary() {
        let (path, g) = ple_model("split");
        let m = with_ple(&g);
        let tokens: Vec<u32> = (0..300u32).map(|i| (i * 37 + 11) % 61).collect();
        assert_eq!(PLE_AHEAD_BATCH, 256);
        let batches: Vec<_> = m.ple_page_batches([-1; 2], &tokens).collect();
        assert_eq!(batches.len(), 2);

        // The reference: ple_batch over the whole prompt in the same two pieces, rows hashed one token at a time.
        let mut prev = [-1i64; 2];
        let pe = m.ple_batch(&mut prev, &tokens[..PLE_AHEAD_BATCH]);
        assert_eq!(pe.len(), PLE_AHEAD_BATCH * m.cfg.n_embd);
        let mut ref_prev = [-1i64; 2];
        let first: Vec<u64> = tokens[..PLE_AHEAD_BATCH].iter().flat_map(|&t| m.ple_rows(&mut ref_prev, t)).collect();
        assert_eq!(prev, ref_prev, "ple_batch leaves the same history");
        let second: Vec<u64> = tokens[PLE_AHEAD_BATCH..].iter().flat_map(|&t| m.ple_rows(&mut prev, t)).collect();
        assert_eq!(batches[0], pages_of(&m, &first));
        assert_eq!(batches[1], pages_of(&m, &second));

        // The history matters: starting the second batch fresh reads other rows.
        let fresh: Vec<u64> = { let mut p = [-1i64; 2]; tokens[PLE_AHEAD_BATCH..].iter().flat_map(|&t| m.ple_rows(&mut p, t)).collect() };
        assert_ne!(second, fresh);
        assert_ne!(batches[1], pages_of(&m, &fresh));
        // One batch over the whole prompt reads the union.
        let mut all: Vec<_> = batches.concat();
        all.sort_unstable();
        all.dedup();
        let mut p = [-1i64; 2];
        let whole: Vec<u64> = tokens.iter().flat_map(|&t| m.ple_rows(&mut p, t)).collect();
        assert_eq!(all, pages_of(&m, &whole));
        std::fs::remove_file(path).ok();
    }

    fn w_str(b: &mut Vec<u8>, s: &str) { b.extend((s.len() as u64).to_le_bytes()); b.extend(s.as_bytes()); }

    fn tiny_adapter(tag: &str) -> std::path::PathBuf {
        let a: Vec<f32> = (0..8).map(|i| i as f32).collect();
        let w: Vec<f32> = (0..6).map(|i| 10.0 + i as f32).collect();
        adapter_file(tag, "blk.0.ffn_down_exps.weight", 4, 2, 3, &a, &w)
    }

    fn adapter_file(tag: &str, target: &str, in_dim: u64, rank: u64, out_dim: u64, a: &[f32], w: &[f32]) -> std::path::PathBuf {
        let (mut b, mut off) = (Vec::new(), 0u64);
        b.extend(b"GGUF");
        b.extend(3u32.to_le_bytes());
        b.extend(2u64.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        w_str(&mut b, "adapter.lora.alpha");
        b.extend(6u32.to_le_bytes());
        b.extend(2.0f32.to_le_bytes());
        for (name, dims) in [(format!("{target}.lora_a"), [in_dim, rank, 1]), (format!("{target}.lora_b"), [rank, out_dim, 1])] {
            w_str(&mut b, &name);
            b.extend(3u32.to_le_bytes());
            for d in dims { b.extend(d.to_le_bytes()); }
            b.extend(0u32.to_le_bytes());  // F32
            b.extend(off.to_le_bytes());
            off += (dims[0] * dims[1] * dims[2] * 4).next_multiple_of(32);
        }
        while b.len() % 32 != 0 { b.push(0); }
        for t in [a, w] {
            b.extend(t.iter().flat_map(|f| f.to_le_bytes()));
            while b.len() % 32 != 0 { b.push(0); }
        }
        let p = std::env::temp_dir().join(format!("strata-lora-{}-{tag}.gguf", std::process::id()));
        std::fs::write(&p, &b).unwrap();
        p
    }

    /// A dense target is baked as W + m * B * A (needs `STRATA_MODEL`).
    #[test]
    fn dense_lora_is_baked() {
        let Some(m) = std::env::var_os("STRATA_MODEL").filter(|m| Path::new(m).exists()) else { return };
        let g = Gguf::open(Path::new(&m)).unwrap();
        // The first block that has it: the default model's blk.0 is DeltaNet, which has ssm_out instead.
        let name = &(0..g.tensors.len()).map(|i| format!("blk.{i}.attn_output.weight")).find(|n| g.tensors.contains_key(n)).unwrap();
        let (base, out_dim, in_dim) = { let m0 = Model::load(&g).unwrap(); let t = m0.w.get(name).unwrap(); (t.to_f32(), t.rows, t.cols) };
        let rank = 3;
        let a: Vec<f32> = (0..rank * in_dim).map(|i| ((i * 7 % 13) as f32 - 6.0) * 1e-3).collect();
        let b: Vec<f32> = (0..out_dim * rank).map(|i| ((i * 5 % 11) as f32 - 5.0) * 1e-2).collect();
        let p = adapter_file("dense", name, in_dim as u64, rank as u64, out_dim as u64, &a, &b);
        let lm = Model::load_with_lora(&g, &[(p.to_str().unwrap().to_string(), 0.5)]);
        std::fs::remove_file(&p).ok();
        let lm = lm.unwrap();
        let got = lm.w.get(name).unwrap().to_f32();
        // alpha 2, scale 0.5, rank 3
        let mult = 0.5 * 2.0 / rank as f32;
        for o in (0..out_dim).step_by(97) {
            for i in (0..in_dim).step_by(31) {
                let d: f32 = (0..rank).map(|r| b[o * rank + r] * a[r * in_dim + i]).sum();
                let want = base[o * in_dim + i] + mult * d;
                assert!((got[o * in_dim + i] - want).abs() <= 1e-5 * want.abs().max(1.0), "{o},{i}: {} vs {want}", got[o * in_dim + i]);
            }
        }
    }

    #[test]
    fn load_lora_adapter() {
        let p = tiny_adapter("parse");
        let l = load_lora(p.to_str().unwrap(), 0.5).unwrap();
        std::fs::remove_file(&p).ok();
        assert_eq!((l.scale, l.alpha), (0.5, 2.0));
        let e = &l.entries["blk.0.ffn_down_exps.weight"];
        assert_eq!((e.rank, e.in_dim, e.out_dim, e.n_expert), (2, 4, 3, 1));
        assert_eq!(e.a[0], (0..8).map(|i| i as f32).collect::<Vec<_>>());
        assert_eq!(e.b[0], (0..6).map(|i| 10.0 + i as f32).collect::<Vec<_>>());
    }

    fn embd_adapter_file(tag: &str, alpha_key: &str, alpha: f32, rank: u64, n_vocab: u64, n_embd: u64, a: &[f32], b_vals: &[f32]) -> std::path::PathBuf {
        let (mut buf, mut off) = (Vec::new(), 0u64);
        buf.extend(b"GGUF");
        buf.extend(3u32.to_le_bytes());
        buf.extend(2u64.to_le_bytes());
        buf.extend(1u64.to_le_bytes());
        w_str(&mut buf, alpha_key);
        buf.extend(6u32.to_le_bytes());
        buf.extend(alpha.to_le_bytes());
        for (name, dims) in [
            ("token_embd.weight.lora_a", [rank, n_vocab]),
            ("token_embd.weight.lora_b", [rank, n_embd]),
        ] {
            w_str(&mut buf, name);
            buf.extend(2u32.to_le_bytes());
            for d in dims { buf.extend(d.to_le_bytes()); }
            buf.extend(0u32.to_le_bytes()); // F32
            buf.extend(off.to_le_bytes());
            off += (dims[0] * dims[1] * 4).next_multiple_of(32);
        }
        while buf.len() % 32 != 0 { buf.push(0); }
        for t in [a, b_vals] {
            buf.extend(t.iter().flat_map(|f| f.to_le_bytes()));
            while buf.len() % 32 != 0 { buf.push(0); }
        }
        let p = std::env::temp_dir().join(format!("strata-lora-{}-{tag}.gguf", std::process::id()));
        std::fs::write(&p, &buf).unwrap();
        p
    }

    #[test]
    fn token_embd_lora_loads_and_applies_at_lookup() {
        let mp = std::env::temp_dir().join(format!("strata-embd-lora-model-{}.gguf", std::process::id()));
        make_qwen3(&mp, 0);
        let g = Gguf::open(&mp).unwrap();
        let base = Model::load(&g).unwrap();
        let (n_vocab, n_embd, rank) = (base.cfg.n_vocab, base.cfg.n_embd, 2usize);
        let a: Vec<f32> = (0..n_vocab * rank).map(|i| ((i * 3 % 11) as f32 - 5.0) * 0.1).collect();
        let b: Vec<f32> = (0..n_embd * rank).map(|i| ((i * 5 % 13) as f32 - 6.0) * 0.1).collect();
        let p = embd_adapter_file("embd", "adapter.lora_alpha", 4.0, rank as u64, n_vocab as u64, n_embd as u64, &a, &b);
        let spec = [(p.to_str().unwrap().to_string(), 0.5f32)];
        let m_baked = Model::load_with_matvec(&g, None, &spec, false).unwrap();
        let m_fast = Model::load_with_matvec(&g, None, &spec, true).unwrap();
        std::fs::remove_file(&p).ok();

        assert_eq!(m_baked.loras[0].alpha, 4.0);
        assert!(!m_baked.w.lora_baked.contains("token_embd.weight"), "token_embd.weight must not be baked into F32");
        let mult = 0.5 * 4.0 / rank as f32;
        for tok in [0u32, 3, (n_vocab - 1) as u32] {
            let e0 = base.embed(tok);
            let e_baked = m_baked.embed(tok);
            let e_fast = m_fast.embed(tok);
            assert_eq!(e_baked, e_fast);
            for o in 0..n_embd {
                let delta: f32 = (0..rank).map(|r| a[tok as usize * rank + r] * b[o * rank + r]).sum();
                let want = e0[o] + mult * delta;
                assert!((e_baked[o] - want).abs() < 1e-6, "tok {tok} dim {o}: {} vs {want}", e_baked[o]);
            }
        }
        drop((base, m_baked, m_fast));
        drop(g);
        std::fs::remove_file(&mp).ok();
    }

    #[test]
    fn token_embd_lora_dimensions_are_checked() {
        let mp = std::env::temp_dir().join(format!("strata-embd-lora-bad-{}.gguf", std::process::id()));
        make_qwen3(&mp, 0);
        let g = Gguf::open(&mp).unwrap();
        let p = embd_adapter_file("embd-bad", "adapter.lora.alpha", 1.0, 1, 3, 5, &[0.0; 3], &[0.0; 5]);
        let r = Model::load_with_lora(&g, &[(p.to_str().unwrap().to_string(), 1.0)]);
        std::fs::remove_file(&p).ok();
        let e = format!("{:#}", r.err().expect("mismatched token_embd LoRA must be refused"));
        assert!(e.contains("token_embd.weight") && e.contains("adapter is 3x5"), "{e}");
        drop(g);
        std::fs::remove_file(&mp).ok();
    }

    /// A routed-expert adapter whose dimensions are not the base tensor's is refused (needs `STRATA_MODEL`, a MoE model).
    #[test]
    fn routed_expert_lora_dimensions_are_checked() {
        let Some(m) = std::env::var_os("STRATA_MODEL").filter(|m| Path::new(m).exists()) else { return };
        let g = Gguf::open(Path::new(&m)).unwrap();
        if !g.tensors.contains_key("blk.0.ffn_down_exps.weight") { return; }
        let p = tiny_adapter("dims");
        let r = Model::load_with_lora(&g, &[(p.to_str().unwrap().to_string(), 1.0)]);
        std::fs::remove_file(&p).ok();
        let e = format!("{:#}", r.err().expect("a 3x4 adapter on the expert down matrix must be refused"));
        assert!(e.contains("blk.0.ffn_down_exps.weight") && e.contains("adapter is 3x4"), "{e}");
    }

    #[test]
    fn load_eagle3_aux_config() {
        let (mut hdr, mut off) = (Vec::new(), 0u64);
        let push_tensor = |h: &mut Vec<u8>, body: &mut Vec<u8>, off: &mut u64, name: &str, dims: &[u64], ty: u32, data: &[u8]| {
            w_str(h, name);
            h.extend((dims.len() as u32).to_le_bytes());
            for &d in dims { h.extend(d.to_le_bytes()); }
            h.extend(ty.to_le_bytes());
            h.extend((*off).to_le_bytes());
            body.extend_from_slice(data);
            let pad = (32 - data.len() % 32) % 32;
            body.extend(std::iter::repeat_n(0u8, pad));
            *off += (data.len() + pad) as u64;
        };
        let mut body = Vec::new();
        let mut kvs = Vec::new();
        let add_u32 = |b: &mut Vec<u8>, k: &str, v: u32| { w_str(b, k); b.extend(4u32.to_le_bytes()); b.extend(v.to_le_bytes()); };
        let add_f32 = |b: &mut Vec<u8>, k: &str, v: f32| { w_str(b, k); b.extend(6u32.to_le_bytes()); b.extend(v.to_le_bytes()); };
        let add_str = |b: &mut Vec<u8>, k: &str, v: &str| { w_str(b, k); b.extend(8u32.to_le_bytes()); w_str(b, v); };
        // Build tiny target GGUF (`qwen3moe` with 1 layer, embd=4, n_vocab=8, nh=2, nkv=1, hd=2)
        add_str(&mut kvs, "general.architecture", "qwen3moe");
        add_u32(&mut kvs, "qwen3moe.block_count", 1);
        add_u32(&mut kvs, "qwen3moe.embedding_length", 4);
        add_u32(&mut kvs, "qwen3moe.attention.head_count", 2);
        add_u32(&mut kvs, "qwen3moe.attention.head_count_kv", 1);
        add_f32(&mut kvs, "qwen3moe.attention.layer_norm_rms_epsilon", 1e-6);
        let z4 = vec![0u8; 4 * 4];
        let z4x8 = vec![0u8; 32 * 4];
        push_tensor(&mut hdr, &mut body, &mut off, "token_embd.weight", &[4, 8], 0, &z4x8);
        push_tensor(&mut hdr, &mut body, &mut off, "output_norm.weight", &[4], 0, &z4);
        push_tensor(&mut hdr, &mut body, &mut off, "blk.0.attn_norm.weight", &[4], 0, &z4);
        let mut tgt = Vec::new();
        tgt.extend(b"GGUF");
        tgt.extend(3u32.to_le_bytes());
        tgt.extend(3u64.to_le_bytes());
        tgt.extend(6u64.to_le_bytes());
        tgt.extend(kvs);
        tgt.extend(hdr);
        while tgt.len() % 32 != 0 { tgt.push(0); }
        tgt.extend(body);

        // Build tiny EAGLE3 aux GGUF (`draft_vocab=3`, draft `heads=2x4`, `kv=1`, `ff=6`, `d2t` relative `[0, 0, 5]` -> abs `[0, 1, 7]`)
        let (mut ahdr, mut abody, mut aoff) = (Vec::new(), Vec::new(), 0u64);
        let mut akvs = Vec::new();
        add_str(&mut akvs, "general.architecture", "eagle3");
        add_u32(&mut akvs, "eagle3.attention.head_count", 2);
        add_f32(&mut akvs, "eagle3.rope.freq_base", 1000000.0);
        w_str(&mut akvs, "eagle3.target_layers");
        akvs.extend(9u32.to_le_bytes());
        akvs.extend(5u32.to_le_bytes());
        akvs.extend(3u64.to_le_bytes());
        for v in [0i32, 0, 0] { akvs.extend(v.to_le_bytes()); }
        let fc_d = vec![0u8; 12 * 4 * 4];
        let norm_d = vec![0u8; 4 * 4];
        let qk_d = vec![0u8; 8 * 8 * 4];
        let kv_d = vec![0u8; 8 * 4 * 4];
        let o_d = vec![0u8; 8 * 4 * 4];
        let ff_d = vec![0u8; 4 * 6 * 4];
        let out_d = vec![0u8; 4 * 3 * 4];
        let d2t_d: Vec<u8> = [0i64, 0, 5].into_iter().flat_map(|v| v.to_le_bytes()).collect();
        push_tensor(&mut ahdr, &mut abody, &mut aoff, "fc.weight", &[12, 4], 0, &fc_d);
        push_tensor(&mut ahdr, &mut abody, &mut aoff, "output.weight", &[4, 3], 0, &out_d);
        push_tensor(&mut ahdr, &mut abody, &mut aoff, "output_norm.weight", &[4], 0, &norm_d);
        push_tensor(&mut ahdr, &mut abody, &mut aoff, "blk.0.attn_norm.weight", &[4], 0, &norm_d);
        push_tensor(&mut ahdr, &mut abody, &mut aoff, "blk.0.attn_norm_2.weight", &[4], 0, &norm_d);
        push_tensor(&mut ahdr, &mut abody, &mut aoff, "blk.0.ffn_norm.weight", &[4], 0, &norm_d);
        push_tensor(&mut ahdr, &mut abody, &mut aoff, "blk.0.attn_q.weight", &[8, 8], 0, &qk_d);
        push_tensor(&mut ahdr, &mut abody, &mut aoff, "blk.0.attn_k.weight", &[8, 4], 0, &kv_d);
        push_tensor(&mut ahdr, &mut abody, &mut aoff, "blk.0.attn_v.weight", &[8, 4], 0, &kv_d);
        push_tensor(&mut ahdr, &mut abody, &mut aoff, "blk.0.attn_output.weight", &[8, 4], 0, &o_d);
        push_tensor(&mut ahdr, &mut abody, &mut aoff, "blk.0.ffn_gate.weight", &[4, 6], 0, &ff_d);
        push_tensor(&mut ahdr, &mut abody, &mut aoff, "blk.0.ffn_up.weight", &[4, 6], 0, &ff_d);
        push_tensor(&mut ahdr, &mut abody, &mut aoff, "blk.0.ffn_down.weight", &[6, 4], 0, &ff_d);
        push_tensor(&mut ahdr, &mut abody, &mut aoff, "d2t", &[3], 27, &d2t_d);
        let mut aux = Vec::new();
        aux.extend(b"GGUF");
        aux.extend(3u32.to_le_bytes());
        aux.extend(14u64.to_le_bytes());
        aux.extend(4u64.to_le_bytes());
        aux.extend(akvs);
        aux.extend(ahdr);
        while aux.len() % 32 != 0 { aux.push(0); }
        aux.extend(abody);

        let pt = std::env::temp_dir().join(format!("strata-e3-tgt-{}.gguf", std::process::id()));
        let pa = std::env::temp_dir().join(format!("strata-e3-aux-{}.gguf", std::process::id()));
        std::fs::write(&pt, &tgt).unwrap();
        std::fs::write(&pa, &aux).unwrap();
        let gt = Gguf::open(&pt).unwrap();
        let ga = Gguf::open(&pa).unwrap();
        let m = Model::load_with_aux(&gt, Some(&ga), &[]).unwrap();
        std::fs::remove_file(&pt).ok();
        std::fs::remove_file(&pa).ok();
        let ec = m.cfg.eagle3.as_ref().expect("eagle3 config loaded");
        assert_eq!(m.cfg.n_nextn, 1);
        assert_eq!((ec.n_head, ec.head_dim, ec.n_head_kv, ec.n_ff, ec.draft_vocab), (2, 4, 1, 6, 3));
        assert_eq!(ec.d2t, vec![0, 1, 7]);
    }

    #[test]
    fn eagle3_safetensors_auto_converts_and_loads() {
        let dir = std::env::temp_dir().join(format!("strata-e3-st-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        // Build tiny target GGUF (`qwen3moe` 1 layer, embd=4, n_vocab=8, nh=2, nkv=1, hd=2)
        let (mut hdr, mut body, mut off) = (Vec::new(), Vec::new(), 0u64);
        let push_tensor = |h: &mut Vec<u8>, b: &mut Vec<u8>, o: &mut u64, name: &str, dims: &[u64], ty: u32, data: &[u8]| {
            w_str(h, name);
            h.extend((dims.len() as u32).to_le_bytes());
            for &d in dims { h.extend(d.to_le_bytes()); }
            h.extend(ty.to_le_bytes());
            h.extend((*o).to_le_bytes());
            b.extend_from_slice(data);
            let pad = (32 - data.len() % 32) % 32;
            b.extend(std::iter::repeat_n(0u8, pad));
            *o += (data.len() + pad) as u64;
        };
        let mut kvs = Vec::new();
        let add_u32 = |b: &mut Vec<u8>, k: &str, v: u32| { w_str(b, k); b.extend(4u32.to_le_bytes()); b.extend(v.to_le_bytes()); };
        let add_f32 = |b: &mut Vec<u8>, k: &str, v: f32| { w_str(b, k); b.extend(6u32.to_le_bytes()); b.extend(v.to_le_bytes()); };
        let add_str = |b: &mut Vec<u8>, k: &str, v: &str| { w_str(b, k); b.extend(8u32.to_le_bytes()); w_str(b, v); };
        add_str(&mut kvs, "general.architecture", "qwen3moe");
        add_u32(&mut kvs, "qwen3moe.block_count", 1);
        add_u32(&mut kvs, "qwen3moe.embedding_length", 4);
        add_u32(&mut kvs, "qwen3moe.attention.head_count", 2);
        add_u32(&mut kvs, "qwen3moe.attention.head_count_kv", 1);
        add_f32(&mut kvs, "qwen3moe.attention.layer_norm_rms_epsilon", 1e-6);
        let z4 = vec![0u8; 4 * 4];
        let z4x8 = vec![0u8; 32 * 4];
        push_tensor(&mut hdr, &mut body, &mut off, "token_embd.weight", &[4, 8], 0, &z4x8);
        push_tensor(&mut hdr, &mut body, &mut off, "output_norm.weight", &[4], 0, &z4);
        push_tensor(&mut hdr, &mut body, &mut off, "blk.0.attn_norm.weight", &[4], 0, &z4);
        let mut tgt = Vec::new();
        tgt.extend(b"GGUF");
        tgt.extend(3u32.to_le_bytes());
        tgt.extend(3u64.to_le_bytes());
        tgt.extend(6u64.to_le_bytes());
        tgt.extend(kvs);
        tgt.extend(hdr);
        while tgt.len() % 32 != 0 { tgt.push(0); }
        tgt.extend(body);
        let pt = dir.join("target.gguf");
        std::fs::write(&pt, &tgt).unwrap();

        // Build synthetic HuggingFace EAGLE3 `config.json` + `model.safetensors`
        let cfg_path = dir.join("config.json");
        std::fs::write(
            &cfg_path,
            r#"{
                "hidden_size": 4,
                "intermediate_size": 6,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 4,
                "rms_norm_eps": 1e-6,
                "rope_theta": 1000000.0,
                "norm_before_residual": false,
                "draft_vocab_size": 3,
                "eagle_aux_hidden_state_layer_ids": [0, 0, 0]
            }"#,
        ).unwrap();

        let d2t_bytes: Vec<u8> = [0i64, 0, 5].into_iter().flat_map(|v| v.to_le_bytes()).collect();
        let st_specs: Vec<(&str, &str, Vec<u64>, Vec<u8>)> = vec![
            ("fc.weight", "BF16", vec![4, 12], vec![0u8; 4 * 12 * 2]),
            ("midlayer.input_layernorm.weight", "BF16", vec![4], vec![0u8; 4 * 2]),
            ("midlayer.hidden_norm.weight", "F32", vec![4], vec![0u8; 4 * 4]),
            ("midlayer.self_attn.q_proj.weight", "BF16", vec![8, 8], vec![0u8; 8 * 8 * 2]),
            ("midlayer.self_attn.k_proj.weight", "BF16", vec![4, 8], vec![0u8; 4 * 8 * 2]),
            ("midlayer.self_attn.v_proj.weight", "BF16", vec![4, 8], vec![0u8; 4 * 8 * 2]),
            ("midlayer.self_attn.o_proj.weight", "BF16", vec![4, 8], vec![0u8; 4 * 8 * 2]),
            ("midlayer.post_attention_layernorm.weight", "F32", vec![4], vec![0u8; 4 * 4]),
            ("midlayer.mlp.gate_proj.weight", "BF16", vec![6, 4], vec![0u8; 6 * 4 * 2]),
            ("midlayer.mlp.up_proj.weight", "BF16", vec![6, 4], vec![0u8; 6 * 4 * 2]),
            ("midlayer.mlp.down_proj.weight", "BF16", vec![4, 6], vec![0u8; 4 * 6 * 2]),
            ("norm.weight", "F32", vec![4], vec![0u8; 4 * 4]),
            ("lm_head.weight", "BF16", vec![3, 4], vec![0u8; 3 * 4 * 2]),
            ("d2t", "I64", vec![3], d2t_bytes),
        ];
        let mut st_hdr = serde_json::Map::new();
        let mut st_body = Vec::new();
        for (name, dt, shape, data) in st_specs {
            let start = st_body.len();
            st_body.extend_from_slice(&data);
            let end = st_body.len();
            st_hdr.insert(
                name.to_string(),
                serde_json::json!({"dtype": dt, "shape": shape, "data_offsets": [start, end]}),
            );
        }
        let hdr_bytes = serde_json::to_vec(&st_hdr).unwrap();
        let mut st_file = Vec::with_capacity(8 + hdr_bytes.len() + st_body.len());
        st_file.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        st_file.extend_from_slice(&hdr_bytes);
        st_file.extend_from_slice(&st_body);
        let st_path = dir.join("model.safetensors");
        std::fs::write(&st_path, &st_file).unwrap();

        let aux_gguf = dir.join("model.gguf");
        crate::gguf::convert_safetensors_eagle3_to_gguf(&st_path, &cfg_path, &aux_gguf, 48).unwrap();

        let gt = Gguf::open(&pt).unwrap();
        let ga = Gguf::open(&aux_gguf).unwrap();
        let m = Model::load_with_aux(&gt, Some(&ga), &[]).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        let ec = m.cfg.eagle3.as_ref().expect("eagle3 config loaded from converted safetensors");
        assert_eq!(m.cfg.n_nextn, 1);
        assert_eq!((ec.n_head, ec.head_dim, ec.n_head_kv, ec.n_ff, ec.draft_vocab), (2, 4, 1, 6, 3));
        assert_eq!(ec.d2t, vec![0, 1, 7]);
    }

    #[test]
    fn dflash_safetensors_auto_converts_and_loads() {
        let dir = std::env::temp_dir().join(format!("strata_dflash_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mut kvs = Vec::new();
        let w_s = |b: &mut Vec<u8>, s: &str| { b.extend((s.len() as u64).to_le_bytes()); b.extend(s.as_bytes()); };
        let w_kv = |b: &mut Vec<u8>, k: &str, t: u32, p: &[u8]| { w_s(b, k); b.extend(t.to_le_bytes()); b.extend(p); };
        let s = |b: &mut Vec<u8>, k: &str, v: &str| { let mut p = Vec::new(); w_s(&mut p, v); w_kv(b, k, 8, &p); };
        s(&mut kvs, "general.architecture", "qwen3");
        w_kv(&mut kvs, "qwen3.block_count", 4, &1u32.to_le_bytes());
        w_kv(&mut kvs, "qwen3.embedding_length", 4, &32u32.to_le_bytes());
        w_kv(&mut kvs, "qwen3.attention.head_count", 4, &2u32.to_le_bytes());
        w_kv(&mut kvs, "qwen3.attention.head_count_kv", 4, &1u32.to_le_bytes());
        w_kv(&mut kvs, "qwen3.attention.key_length", 4, &16u32.to_le_bytes());
        w_kv(&mut kvs, "qwen3.attention.layer_norm_rms_epsilon", 6, &1e-6f32.to_le_bytes());
        let mut hdr = Vec::new();
        let mut body = Vec::new();
        for (name, dims, nb) in [
            ("token_embd.weight", vec![32u64, 4], 32 * 4 * 4),
            ("output_norm.weight", vec![32u64], 32 * 4),
            ("output.weight", vec![32u64, 4], 32 * 4 * 4),
        ] {
            w_s(&mut hdr, name);
            hdr.extend((dims.len() as u32).to_le_bytes());
            for d in dims { hdr.extend(d.to_le_bytes()); }
            hdr.extend(0u32.to_le_bytes());
            hdr.extend((body.len() as u64).to_le_bytes());
            body.resize(body.len() + nb, 0);
            while body.len() % 32 != 0 { body.push(0); }
        }
        let mut tgt = Vec::new();
        tgt.extend(b"GGUF");
        tgt.extend(3u32.to_le_bytes());
        tgt.extend(3u64.to_le_bytes());
        tgt.extend(7u64.to_le_bytes());
        tgt.extend(kvs);
        tgt.extend(hdr);
        while tgt.len() % 32 != 0 { tgt.push(0); }
        tgt.extend(body);
        let pt = dir.join("target.gguf");
        std::fs::write(&pt, &tgt).unwrap();

        let cfg_path = dir.join("config.json");
        std::fs::write(
            &cfg_path,
            r#"{
                "architectures": ["DFlashDraftModel"],
                "dflash_config": { "block_size": 16, "mask_token_id": 2, "target_layer_ids": [0] },
                "hidden_size": 32,
                "intermediate_size": 32,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 16,
                "layer_types": ["sliding_attention", "full_attention"],
                "sliding_window": 4096,
                "rms_norm_eps": 1e-6,
                "rope_parameters": { "rope_theta": 10000000.0 }
            }"#,
        ).unwrap();

        let mut st_specs: Vec<(String, &str, Vec<u64>, Vec<u8>)> = vec![
            ("fc.weight".into(), "BF16", vec![32, 32], vec![0u8; 32 * 32 * 2]),
            ("hidden_norm.weight".into(), "BF16", vec![32], vec![0u8; 32 * 2]),
            ("norm.weight".into(), "BF16", vec![32], vec![0u8; 32 * 2]),
        ];
        for il in 0..2 {
            st_specs.push((format!("layers.{il}.input_layernorm.weight"), "BF16", vec![32], vec![0u8; 32 * 2]));
            st_specs.push((format!("layers.{il}.post_attention_layernorm.weight"), "BF16", vec![32], vec![0u8; 32 * 2]));
            st_specs.push((format!("layers.{il}.self_attn.q_norm.weight"), "BF16", vec![16], vec![0u8; 16 * 2]));
            st_specs.push((format!("layers.{il}.self_attn.k_norm.weight"), "BF16", vec![16], vec![0u8; 16 * 2]));
            st_specs.push((format!("layers.{il}.self_attn.q_proj.weight"), "BF16", vec![32, 32], vec![0u8; 32 * 32 * 2]));
            st_specs.push((format!("layers.{il}.self_attn.k_proj.weight"), "BF16", vec![16, 32], vec![0u8; 16 * 32 * 2]));
            st_specs.push((format!("layers.{il}.self_attn.v_proj.weight"), "BF16", vec![16, 32], vec![0u8; 16 * 32 * 2]));
            st_specs.push((format!("layers.{il}.self_attn.o_proj.weight"), "BF16", vec![32, 32], vec![0u8; 32 * 32 * 2]));
            st_specs.push((format!("layers.{il}.mlp.gate_proj.weight"), "BF16", vec![32, 32], vec![0u8; 32 * 32 * 2]));
            st_specs.push((format!("layers.{il}.mlp.up_proj.weight"), "BF16", vec![32, 32], vec![0u8; 32 * 32 * 2]));
            st_specs.push((format!("layers.{il}.mlp.down_proj.weight"), "BF16", vec![32, 32], vec![0u8; 32 * 32 * 2]));
        }
        let mut st_hdr = serde_json::Map::new();
        let mut st_body = Vec::new();
        for (name, dt, shape, data) in st_specs {
            let start = st_body.len();
            st_body.extend_from_slice(&data);
            st_hdr.insert(name, serde_json::json!({"dtype": dt, "shape": shape, "data_offsets": [start, st_body.len()]}));
        }
        let hdr_bytes = serde_json::to_vec(&st_hdr).unwrap();
        let mut st_file = Vec::with_capacity(8 + hdr_bytes.len() + st_body.len());
        st_file.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        st_file.extend_from_slice(&hdr_bytes);
        st_file.extend_from_slice(&st_body);
        let st_path = dir.join("model.safetensors");
        std::fs::write(&st_path, &st_file).unwrap();

        let aux_gguf = dir.join("model-dflash-q8_0.gguf");
        crate::gguf::convert_safetensors_dflash_to_gguf(&st_path, &cfg_path, &aux_gguf, 1).unwrap();
        let gt = Gguf::open(&pt).unwrap();
        let ga = Gguf::open(&aux_gguf).unwrap();
        let m = Model::load_with_aux(&gt, Some(&ga), &[]).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        let df = m.cfg.dflash.as_ref().expect("dflash config loaded");
        assert_eq!(m.cfg.n_nextn, 0);
        assert_eq!((df.n_layer, df.block_size, df.mask_token_id, df.n_embd, df.n_ff, df.n_head, df.n_head_kv, df.head_dim, df.sliding_window), (2, 16, 2, 32, 32, 2, 1, 16, 4096));
        assert_eq!(df.target_layer_ids, vec![0]);
        assert_eq!(df.layer_swa, vec![true, false]);
        // Metadata that disagrees with the tensors is refused before any GPU buffer is sized from it.
        crate::gpu_model::dflash_check(&m, df, "cuda").unwrap();
        for bad in [
            crate::config::DFlashConfig { n_ff: 16, ..df.clone() },
            crate::config::DFlashConfig { head_dim: 8, n_rot: 8, ..df.clone() },
            crate::config::DFlashConfig { n_embd: 16, ..df.clone() },
            crate::config::DFlashConfig { conv_kernel_size: 3, ..df.clone() },
            crate::config::DFlashConfig { mask_token_id: u32::MAX, ..df.clone() },
        ] {
            assert!(crate::gpu_model::dflash_check(&m, &bad, "cuda").is_err());
        }
    }

    #[test]
    fn load_llamacpp_dflash2_aux_gguf() {
        let dir = std::env::temp_dir().join(format!("rusting_strata_llamacpp_dflash_{}", std::process::id()));
        std::fs::remove_dir_all(&dir).ok();
        std::fs::create_dir_all(&dir).unwrap();

        let w_str = |b: &mut Vec<u8>, s: &str| {
            b.extend((s.len() as u64).to_le_bytes());
            b.extend(s.as_bytes());
        };
        let add_str = |b: &mut Vec<u8>, k: &str, v: &str| {
            w_str(b, k);
            b.extend(8u32.to_le_bytes()); // STRING
            w_str(b, v);
        };
        let add_u32 = |b: &mut Vec<u8>, k: &str, v: u32| {
            w_str(b, k);
            b.extend(4u32.to_le_bytes()); // UINT32
            b.extend(v.to_le_bytes());
        };
        let add_f32 = |b: &mut Vec<u8>, k: &str, v: f32| {
            w_str(b, k);
            b.extend(6u32.to_le_bytes()); // FLOAT32
            b.extend(v.to_le_bytes());
        };

        let pack_gguf = |kvs: Vec<u8>, nkv: u64, tensors: &[(&str, &[u64])]| -> Vec<u8> {
            let mut hdr = Vec::new();
            let mut body = Vec::new();
            for (name, dims) in tensors {
                let nb = 4 * dims.iter().product::<u64>() as usize;
                hdr.extend((name.len() as u64).to_le_bytes());
                hdr.extend(name.as_bytes());
                hdr.extend((dims.len() as u32).to_le_bytes());
                for d in *dims { hdr.extend(d.to_le_bytes()); }
                hdr.extend(0u32.to_le_bytes()); // F32
                hdr.extend((body.len() as u64).to_le_bytes());
                body.resize(body.len() + nb, 0);
                while body.len() % 32 != 0 { body.push(0); }
            }
            let mut out = Vec::new();
            out.extend(b"GGUF");
            out.extend(3u32.to_le_bytes());
            out.extend((tensors.len() as u64).to_le_bytes());
            out.extend(nkv.to_le_bytes());
            out.extend(kvs);
            out.extend(hdr);
            while out.len() % 32 != 0 { out.push(0); }
            out.extend(body);
            out
        };

        let mut tkvs = Vec::new();
        add_str(&mut tkvs, "general.architecture", "qwen3");
        add_u32(&mut tkvs, "qwen3.block_count", 2);
        add_u32(&mut tkvs, "qwen3.embedding_length", 32);
        add_u32(&mut tkvs, "qwen3.feed_forward_length", 32);
        add_u32(&mut tkvs, "qwen3.attention.head_count", 2);
        add_u32(&mut tkvs, "qwen3.attention.head_count_kv", 1);
        add_u32(&mut tkvs, "qwen3.attention.key_length", 16);
        add_f32(&mut tkvs, "qwen3.attention.layer_norm_rms_epsilon", 1e-6);
        let pt = dir.join("target.gguf");
        std::fs::write(&pt, pack_gguf(tkvs, 8, &[
            ("token_embd.weight", &[32, 64]),
            ("output_norm.weight", &[32]),
            ("output.weight", &[32, 64]),
        ])).unwrap();

        let mut akvs = Vec::new();
        add_str(&mut akvs, "general.architecture", "dflash");
        add_u32(&mut akvs, "dflash.block_count", 1);
        add_u32(&mut akvs, "dflash.block_size", 8);
        add_u32(&mut akvs, "dflash.embedding_length", 32);
        add_u32(&mut akvs, "dflash.feed_forward_length", 32);
        add_u32(&mut akvs, "dflash.attention.head_count", 2);
        add_u32(&mut akvs, "dflash.attention.head_count_kv", 1);
        add_u32(&mut akvs, "dflash.attention.key_length", 16);
        add_u32(&mut akvs, "dflash.attention.sliding_window", 2048);
        add_u32(&mut akvs, "dflash.conv_kernel_size", 2);
        add_u32(&mut akvs, "dflash.conv_group_size", 4);
        add_u32(&mut akvs, "dflash.selector_rank", 8);
        add_u32(&mut akvs, "dflash.selector_top_k", 4);
        add_u32(&mut akvs, "tokenizer.ggml.mask_token_id", 42);
        w_str(&mut akvs, "dflash.target_layers");
        akvs.extend(9u32.to_le_bytes()); // ARRAY
        akvs.extend(4u32.to_le_bytes()); // UINT32
        akvs.extend(2u64.to_le_bytes());
        akvs.extend(1u32.to_le_bytes());
        akvs.extend(2u32.to_le_bytes());

        let aux_gguf = dir.join("dflash2-llamacpp.gguf");
        std::fs::write(&aux_gguf, pack_gguf(akvs, 15, &[
            ("fc.weight", &[64, 32]),
            ("enc.output_norm.weight", &[32]),
            ("output_norm.weight", &[32]),
            ("selector_hidden.weight", &[32, 8]),
            ("selector_predecessor.weight", &[8, 64]),
            ("selector_successor.weight", &[8, 64]),
            ("blk.0.attn_conv_base", &[32, 2, 2]),
            ("blk.0.attn_conv_proj.weight", &[32, 32]),
            ("blk.0.ffn_conv_base", &[32, 2, 2]),
            ("blk.0.ffn_conv_proj.weight", &[32, 32]),
            ("blk.0.attn_norm.weight", &[32]),
            ("blk.0.ffn_norm.weight", &[32]),
            ("blk.0.attn_q_norm.weight", &[16]),
            ("blk.0.attn_k_norm.weight", &[16]),
            ("blk.0.attn_q.weight", &[32, 32]),
            ("blk.0.attn_k.weight", &[32, 16]),
            ("blk.0.attn_v.weight", &[32, 16]),
            ("blk.0.attn_output.weight", &[32, 32]),
            ("blk.0.ffn_gate.weight", &[32, 32]),
            ("blk.0.ffn_up.weight", &[32, 32]),
            ("blk.0.ffn_down.weight", &[32, 32]),
        ])).unwrap();

        let gt = Gguf::open(&pt).unwrap();
        let ga = Gguf::open(&aux_gguf).unwrap();
        let mut m = Model::load_with_aux(&gt, Some(&ga), &[]).unwrap();

        assert!(m.cfg.eagle3.is_none());
        assert_eq!(m.cfg.n_nextn, 0);
        let df = m.cfg.dflash.as_ref().expect("llamacpp dflash2 config loaded");
        assert_eq!(df.mask_token_id, 42);
        assert_eq!(df.target_layer_ids, vec![0, 1]);
        crate::gpu_model::dflash_check(&m, df, "cuda").unwrap();

        let name = "dflash.blk.0.ffn_gate.weight";
        let gate = m.w.get(name).unwrap();
        m.w.built.insert(name.into(), Tensor { ty: crate::quant::GgmlType::MXFP8, ..gate });
        let err = crate::gpu_model::dflash_check(&m, df, "hip").unwrap_err().to_string();
        assert!(err.contains(name) && err.contains("MXFP8"), "{err}");
        m.w.built.insert(name.into(), Tensor { ty: crate::quant::GgmlType::Q8K, ..gate });
        let err = crate::gpu_model::dflash_check(&m, df, "cuda").unwrap_err().to_string();
        assert!(err.contains(name) && err.contains("Q8_K"), "{err}");

        // Same llama.cpp unprefixed DFlash2 draft must also override a target carrying a built-in MTP head (n_nextn > 0).
        let mut mtp_kvs = Vec::new();
        add_str(&mut mtp_kvs, "general.architecture", "qwen3");
        add_u32(&mut mtp_kvs, "qwen3.block_count", 3);
        add_u32(&mut mtp_kvs, "qwen3.nextn_predict_layers", 1);
        add_u32(&mut mtp_kvs, "qwen3.embedding_length", 32);
        add_u32(&mut mtp_kvs, "qwen3.feed_forward_length", 32);
        add_u32(&mut mtp_kvs, "qwen3.attention.head_count", 2);
        add_u32(&mut mtp_kvs, "qwen3.attention.head_count_kv", 1);
        add_u32(&mut mtp_kvs, "qwen3.attention.key_length", 16);
        add_f32(&mut mtp_kvs, "qwen3.attention.layer_norm_rms_epsilon", 1e-6);
        let pt_mtp = dir.join("target-mtp.gguf");
        std::fs::write(&pt_mtp, pack_gguf(mtp_kvs, 9, &[
            ("token_embd.weight", &[32, 64]),
            ("output_norm.weight", &[32]),
            ("output.weight", &[32, 64]),
        ])).unwrap();
        let gt_mtp = Gguf::open(&pt_mtp).unwrap();
        let m_mtp = Model::load_with_aux(&gt_mtp, Some(&ga), &[]).unwrap();

        assert_eq!(m_mtp.cfg.n_nextn, 0);
        assert!(m_mtp.cfg.dflash.is_some(), "llamacpp dflash2 must replace target MTP head");

        // An aux GGUF tagged general.architecture="dflash" without fc.weight (e.g. DSpark / incomplete file)
        // must not disable the target's built-in MTP head.
        let mut nofc_kvs = Vec::new();
        add_str(&mut nofc_kvs, "general.architecture", "dflash");
        let aux_nofc = dir.join("dflash-no-fc.gguf");
        std::fs::write(&aux_nofc, pack_gguf(nofc_kvs, 1, &[
            ("dspark_fuse.weight", &[32, 32]),
        ])).unwrap();
        let ga_nofc = Gguf::open(&aux_nofc).unwrap();
        let m_nofc = Model::load_with_aux(&gt_mtp, Some(&ga_nofc), &[]).unwrap();
        std::fs::remove_dir_all(&dir).ok();

        assert_eq!(m_nofc.cfg.n_nextn, 1, "aux without fc.weight must keep target MTP head");
        assert!(m_nofc.cfg.dflash.is_none());
    }

    #[test]
    fn sensenova_loop_mhc_cpu_matches_gpu() {
        if crate::cuda::kv_mode() != 0 { eprintln!("skipping: quantized KV caches change the numerics"); return; }
        let dir = std::env::temp_dir().join(format!("strata_snloop_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mut kvs = Vec::new();
        let w_s = |b: &mut Vec<u8>, s: &str| { b.extend((s.len() as u64).to_le_bytes()); b.extend(s.as_bytes()); };
        let w_kv = |b: &mut Vec<u8>, k: &str, t: u32, p: &[u8]| { w_s(b, k); b.extend(t.to_le_bytes()); b.extend(p); };
        let s = |b: &mut Vec<u8>, k: &str, v: &str| { let mut p = Vec::new(); w_s(&mut p, v); w_kv(b, k, 8, &p); };
        s(&mut kvs, "general.architecture", "sensenova_loop");
        w_kv(&mut kvs, "sensenova_loop.block_count", 4, &4u32.to_le_bytes());
        w_kv(&mut kvs, "sensenova_loop.embedding_length", 4, &64u32.to_le_bytes());
        w_kv(&mut kvs, "sensenova_loop.feed_forward_length", 4, &64u32.to_le_bytes());
        w_kv(&mut kvs, "sensenova_loop.attention.head_count", 4, &1u32.to_le_bytes());
        w_kv(&mut kvs, "sensenova_loop.attention.head_count_kv", 4, &1u32.to_le_bytes());
        w_kv(&mut kvs, "sensenova_loop.attention.key_length", 4, &64u32.to_le_bytes());
        w_kv(&mut kvs, "sensenova_loop.attention.layer_norm_rms_epsilon", 6, &1e-6f32.to_le_bytes());
        w_kv(&mut kvs, "sensenova_loop.mhc.streams", 4, &2u32.to_le_bytes());
        // recurrent_layers = [false, false, false, false]
        w_s(&mut kvs, "sensenova_loop.attention.recurrent_layers");
        kvs.extend(9u32.to_le_bytes());
        kvs.extend(7u32.to_le_bytes());
        kvs.extend(4u64.to_le_bytes());
        kvs.extend([0u8, 0, 0, 0]);
        // mhc.layer_kinds = [1 (enter), 2 (leave), 1 (enter visit 2), 2 (leave visit 2)]
        w_s(&mut kvs, "sensenova_loop.mhc.layer_kinds");
        kvs.extend(9u32.to_le_bytes());
        kvs.extend(4u32.to_le_bytes());
        kvs.extend(4u64.to_le_bytes());
        for v in [1u32, 2, 1, 2] { kvs.extend(v.to_le_bytes()); }

        let mut hdr = Vec::new();
        let mut body = Vec::new();
        let mut seed = 1usize;
        let mut add_t = |name: &str, dims: &[u64], scale: f32| {
            w_s(&mut hdr, name);
            hdr.extend((dims.len() as u32).to_le_bytes());
            for &d in dims { hdr.extend(d.to_le_bytes()); }
            hdr.extend(0u32.to_le_bytes()); // F32
            hdr.extend((body.len() as u64).to_le_bytes());
            let n: usize = dims.iter().product::<u64>() as usize;
            for i in 0..n {
                let v = if scale == 0.0 {
                    1.0f32
                } else {
                    (((seed * 31 + i * 17 + 7) % 97) as f32 - 48.0) * scale
                };
                body.extend_from_slice(&v.to_le_bytes());
            }
            seed += 1;
            while body.len() % 32 != 0 { body.push(0); }
        };
        add_t("token_embd.weight", &[64, 8], 0.02);
        add_t("output_norm.weight", &[64], 0.0);
        add_t("output.weight", &[64, 8], 0.02);
        // Only physical layers 0 and 1 are stored in the GGUF; virtual layers 2 and 3 loop over 0 and 1!
        for il in 0..2 {
            add_t(&format!("blk.{il}.attn_norm.weight"), &[64], 0.0);
            add_t(&format!("blk.{il}.post_attention_norm.weight"), &[64], 0.0);
            add_t(&format!("blk.{il}.attn_q_norm.weight"), &[64], 0.0);
            add_t(&format!("blk.{il}.attn_k_norm.weight"), &[64], 0.0);
            add_t(&format!("blk.{il}.attn_q.weight"), &[64, 128], 0.01); // q_gate = true -> 2 * n_head * head_dim = 128
            add_t(&format!("blk.{il}.attn_k.weight"), &[64, 64], 0.01);
            add_t(&format!("blk.{il}.attn_v.weight"), &[64, 64], 0.01);
            add_t(&format!("blk.{il}.attn_output.weight"), &[64, 64], 0.01);
            add_t(&format!("blk.{il}.ffn_gate.weight"), &[64, 64], 0.01);
            add_t(&format!("blk.{il}.ffn_up.weight"), &[64, 64], 0.01);
            add_t(&format!("blk.{il}.ffn_down.weight"), &[64, 64], 0.01);
            add_t(&format!("blk.{il}.mhc_attn.weight"), &[128, 8], 0.01);
            add_t(&format!("blk.{il}.mhc_attn.bias"), &[8], 0.01);
            add_t(&format!("blk.{il}.mhc_ffn.weight"), &[128, 8], 0.01);
            add_t(&format!("blk.{il}.mhc_ffn.bias"), &[8], 0.01);
        }
        let n_tensors = 3 + 2 * 15;
        let mut gg = Vec::new();
        gg.extend(b"GGUF");
        gg.extend(3u32.to_le_bytes());
        gg.extend((n_tensors as u64).to_le_bytes());
        gg.extend(11u64.to_le_bytes());
        gg.extend(kvs);
        gg.extend(hdr);
        while gg.len() % 32 != 0 { gg.push(0); }
        gg.extend(body);
        let p = dir.join("snloop.gguf");
        std::fs::write(&p, &gg).unwrap();

        let g = Gguf::open(&p).unwrap();
        let m = Model::load(&g).unwrap();
        assert_eq!(m.cfg.phys_layer, vec![0, 1, 0, 1]);
        assert_eq!(m.cfg.mhc_streams, 2);

        let mut st = State::new(&m.cfg);
        let mut cpu_logits = Vec::new();
        for &tok in &[1u32, 3, 2, 4] {
            cpu_logits = m.step(&mut st, tok);
        }

        if let Ok(bk) = crate::backend::open(None, 0) {
            let mut gm = crate::gpu_model::GpuModel::load(&m, bk, 64, 0, 0, 0).unwrap();
            let mut gpu_logits = Vec::new();
            for &tok in &[1u32, 3, 2, 4] {
                gpu_logits = gm.step(tok).unwrap();
            }
            let max_err = cpu_logits.iter().zip(&gpu_logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            crate::say!("sensenova_loop decode vs cpu max_err = {max_err}");
            assert!(max_err < 1e-2, "sensenova_loop CPU vs GPU decode max_err = {max_err} (cpu={cpu_logits:?}, gpu={gpu_logits:?})");

            if let Ok(bk2) = crate::backend::open(None, 0) {
                let mut gm_pf = crate::gpu_model::GpuModel::load(&m, bk2, 64, 64, 0, 0).unwrap();
                gm_pf.short = 2;
                let pf_logits = gm_pf.prefill(&[1u32, 3, 2, 4]).unwrap();
                let max_err_pf = cpu_logits.iter().zip(&pf_logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                let max_err_gpu = gpu_logits.iter().zip(&pf_logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                crate::say!("sensenova_loop prefill vs cpu max_err = {max_err_pf}, prefill vs gpu_decode max_err = {max_err_gpu}");
                assert!(max_err_pf < 1e-2, "sensenova_loop CPU vs GPU chunked prefill max_err = {max_err_pf} (cpu={cpu_logits:?}, pf={pf_logits:?})");
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The fast CPU path adds a LoRA's delta at run time (`lora_add`), once per product in `mv` and in `mm`, as
    /// the baked weights would: W x + mult B (A x).
    #[test]
    fn runtime_lora_adds_the_baked_delta() {
        let path = std::env::temp_dir().join(format!("strata_runtime_lora_{}.gguf", std::process::id()));
        make_qwen3(&path, 0);
        let g = Gguf::open(&path).unwrap();
        let (a, b): (Vec<f32>, Vec<f32>) = ((0..128).map(|i| ((i * 7 % 13) as f32 - 6.0) * 0.05).collect(), (0..128).map(|i| ((i * 5 % 11) as f32 - 5.0) * 0.03).collect());
        let adapter = adapter_file("runtime_lora", "blk.0.ffn_down.weight", 64, 2, 64, &a, &b);
        let spec = [(adapter.display().to_string(), 1.0)];
        let (rt, plain) = (Model::load_with_matvec(&g, None, &spec, true).unwrap(), Model::load_with_matvec(&g, None, &[], true).unwrap());
        assert!(rt.w.lora_baked.is_empty() && rt.lora_rt.len() == 1, "the fast path must not bake");
        let mut baked = Model::load_with_matvec(&g, None, &spec, false).unwrap();
        assert!(baked.lora_rt.is_empty() && !baked.w.lora_baked.is_empty());
        baked.fast_matvec = true;
        let x: Vec<f32> = (0..64).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.01).collect();
        let (t, tp, tb) = (rt.t(0, "ffn_down.weight"), plain.t(0, "ffn_down.weight"), baked.t(0, "ffn_down.weight"));
        let want: Vec<f32> = baked.mv(&tb, &x).iter().zip(plain.mv(&tp, &x)).map(|(b, p)| b - p).collect();
        let xs = vec![x.clone(), x.clone()];
        for got in [rt.mv(&t, &x), rt.mm(&t, &xs, &OnceCell::new()).remove(1)] {
            let got: Vec<f32> = got.iter().zip(plain.mv(&tp, &x)).map(|(r, p)| r - p).collect();
            let d = got.iter().zip(&want).map(|(g, w)| (g - w).abs()).fold(0f32, f32::max);
            assert!(want.iter().any(|w| w.abs() > 1e-3) && d < 1e-4, "delta off by {d}: {got:?} vs {want:?}");
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn nvfp4_per_expert_scales_fail_at_load() {
        use crate::gguf::TensorInfo;
        let path = std::env::temp_dir().join(format!("strata_nvfp4_scales_{}.gguf", std::process::id()));
        make_qwen3(&path, 0);
        let mut g = Gguf::open(&path).unwrap();
        let scale = "blk.0.ffn_gate_exps.scale";
        let weight = "blk.0.ffn_gate_exps.weight";
        for (name, ty, dims) in [(weight, 40, vec![64, 1, 256]), (scale, 0, vec![256])] {
            g.tensors.insert(name.into(), TensorInfo { name: name.into(), dims, ty, offset: 0, file: 0, expert_stride: 0, nvfp4_scale_off: None });
        }
        let err = Model::load(&g).err().unwrap().to_string();
        assert!(err.contains("NVFP4") && err.contains(scale), "{err}");
        g.tensors.get_mut(scale).unwrap().dims = vec![1];
        Model::load(&g).unwrap();
        drop(g);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn cpu_projection_modes() {
        use crate::quant::GgmlType::{F16, F32, Q8_0};
        let path = std::env::temp_dir().join(format!("strata_cpu_projection_{}.gguf", std::process::id()));
        make_qwen3(&path, 0);
        let g = Gguf::open(&path).unwrap();
        let adapter = tiny_adapter("cpu_projection");
        let model = Model::load_with_matvec(&g, Some(&g), &[(adapter.display().to_string(), 1.0)], true).unwrap();
        assert!(model.fast_matvec && model.draft_model.as_ref().unwrap().fast_matvec);
        assert_eq!(model.loras.len(), 1);
        assert!(!Model::load(&g).unwrap().fast_matvec);
        for (ty, cols) in [(F32, 256), (F16, 30), (Q8_0, 96), (Q8_0, 256), (Q8_0, 512), (Q8_0, 768)] {
            let rows = 8;
            let mut data = vec![0; rows * ty.row_bytes(cols as u64)];
            match ty {
                Q8_0 => for (i, b) in data.chunks_exact_mut(34).enumerate() {
                    b[..2].copy_from_slice(&half::f16::from_f32(0.025).to_le_bytes());
                    for (j, q) in b[2..].iter_mut().enumerate() { *q = ((i * 19 + j * 13) % 89) as u8; }
                },
                F16 => for b in data.chunks_exact_mut(2) { b.copy_from_slice(&half::f16::ONE.to_le_bytes()); },
                F32 => for b in data.chunks_exact_mut(4) { b.copy_from_slice(&1f32.to_le_bytes()); },
                _ => unreachable!(),
            }
            let t = Tensor { ty, cols, rows, data: &data, scale: 0.75 };
            let x: Vec<f32> = (0..cols).map(|i| ((i * 31 % 193) as f32 - 90.0) / 97.0).collect();
            let cache = OnceCell::new();
            let got = model.mv_cached(&t, &x, &cache);
            let mut reference = vec![0.0; rows];
            t.matvec(&x, &mut reference);
            // The integer path where `mv_cached` takes it: Q8_0 in whole 256-column blocks with AVX2, and in its own
            // 32-value blocks where the shared integer path is the default (no AVX2).
            if model.integer_kernel(&t).is_some() {
                assert!(cache.get().is_some());
                let up = Tensor { scale: 1.25, ..t };
                assert_eq!(model.mv_cached(&up, &x, &cache), model.mv(&up, &x));
                let peak = reference.iter().copied().map(f32::abs).fold(0.0, f32::max);
                for (a, b) in got.iter().zip(&reference) { assert!((a - b).abs() < 0.01 * peak); }
            } else {
                assert!(cache.get().is_none());
                for (a, b) in got.iter().zip(&reference) {
                    assert!((a - b).abs() <= 1e-5 * b.abs().max(1.0), "{ty:?}: {a} vs {b}");
                }
                let xs = vec![x.clone(), x.iter().rev().copied().collect()];
                let quantized = OnceCell::new();
                let batched = model.mm(&t, &xs, &quantized);
                assert!(quantized.get().is_none());
                for (y, x) in batched.iter().zip(&xs) {
                    assert_eq!(*y, model.mv(&t, x));
                }
            }
            let (e, h) = x.split_at(cols / 2);
            let streams = [h, e].concat();
            let expected = [model.mv(&t, &x), model.mv(&t, &[e, e].concat())].concat();
            assert_eq!(model.project_streams(&t, e, &streams), expected);
        }
        std::fs::remove_file(adapter).unwrap();
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn standalone_external_draft_model_spec_step_matches_greedy() {
        let dir = std::env::temp_dir().join(format!("strata_extdraft_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let pt = dir.join("target.gguf");
        let pd = dir.join("draft.gguf");
        make_qwen3(&pt, 0);
        make_qwen3(&pd, 0);

        let gt = Gguf::open(&pt).unwrap();
        let gd = Gguf::open(&pd).unwrap();
        let m = Model::load_with_aux(&gt, Some(&gd), &[]).unwrap();
        assert!(m.draft_model.is_some());

        if let Ok(bk1) = crate::backend::open(None, 0)
            && let Ok(bk2) = crate::backend::open(None, 0)
        {
            let mut gm_base = crate::gpu_model::GpuModel::load(&m, bk1, 64, 0, 0, 0).unwrap();
            let mut gm_spec = crate::gpu_model::GpuModel::load(&m, bk2, 64, 0, 0, 3).unwrap();
            assert!(gm_spec.has_ext_draft());

            let l_base = gm_base.prefill(&[1, 2]).unwrap();
            let l_spec = gm_spec.prefill(&[1, 2]).unwrap();
            let mut next_b = crate::ops::argmax(&l_base) as u32;
            let mut next_s = crate::ops::argmax(&l_spec) as u32;
            assert_eq!(next_b, next_s);

            let mut base_toks = Vec::new();
            for _ in 0..8 {
                base_toks.push(next_b);
                next_b = gm_base.step_greedy(next_b).unwrap();
            }
            let mut spec_toks = Vec::new();
            let mut smp = crate::ops::Sampler::greedy();
            let mut row = 0;
            while spec_toks.len() < 8 {
                let (toks, nx, rw) = gm_spec.spec_step(next_s, row, &mut smp).unwrap();
                spec_toks.extend_from_slice(&toks);
                next_s = nx;
                row = rw;
            }
            spec_toks.truncate(8);
            assert_eq!(base_toks, spec_toks);

            // Now test when external draft model has different weights (forces rejections and state rollbacks).
            let rejection_draft = dir.join("draft-rejection.gguf");
            make_qwen3(&rejection_draft, 42);
            let gd2 = Gguf::open(&rejection_draft).unwrap();
            let m2 = Model::load_with_aux(&gt, Some(&gd2), &[]).unwrap();
            if let Ok(bk3) = crate::backend::open(None, 0) {
                let mut gm_diff = crate::gpu_model::GpuModel::load(&m2, bk3, 64, 0, 0, 3).unwrap();
                let l_diff = gm_diff.prefill(&[1, 2]).unwrap();
                let mut next_d = crate::ops::argmax(&l_diff) as u32;
                let mut diff_toks = Vec::new();
                let mut row_d = 0;
                while diff_toks.len() < 8 {
                    let (toks, nx, rw) = gm_diff.spec_step(next_d, row_d, &mut smp).unwrap();
                    diff_toks.extend_from_slice(&toks);
                    next_d = nx;
                    row_d = rw;
                }
                diff_toks.truncate(8);
                assert_eq!(base_toks, diff_toks);
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }
}
