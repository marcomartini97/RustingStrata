//! CPU reference forward and the optional integer matvec and batched prefill paths.

use crate::files::config::{DFlashConfig, Eagle3Config, LayerKind, ModelConfig};
use crate::files::gguf::Gguf;
use crate::cpu::ops;
use crate::cpu::moe::{self, Q8K};

use std::cell::OnceCell;
use rayon::prelude::*;
use crate::files::lora::{Lora, gpu_runtime_lora_target, load_lora};
use crate::files::weights::{Tensor, Weights};
use anyhow::Context;
use std::collections::HashMap;

mod attention;
mod delta;
#[cfg(all(test, target_arch = "x86_64", target_feature = "avx2"))]
mod delta_avx2;

pub struct Model<'a> {
    pub cfg: ModelConfig,
    pub w: Weights<'a>,
    pub loras: Vec<Lora>,
    pub draft_model: Option<Box<Model<'a>>>,
    ple: Option<Ple>,
    /// Runs on the CPU, whose matrix products take integer dots with quantized activations.
    int_dots: bool,
    #[cfg(target_feature = "avx2")]
    packed: moe::packed::Cache,
    /// On the CPU, LoRA deltas added at run time instead of baked, keyed by the base tensor's data address.
    lora_rt: HashMap<usize, Vec<RtLora>>,
    /// LFM3 `rope_freqs`: per-pair divisors of the full-attention RoPE angles (1e30 leaves a pair unrotated, which
    /// is how the file encodes partial rotation). Empty for the other architectures.
    rope_freqs: Vec<f32>,
    /// Precomputed 1-D RoPE inverse frequencies `base^(-2i / n_rot)` for `i in 0..n_rot/2`.
    rope_inv_freq: Vec<f64>,
    /// Host copies of the routed experts the fused CPU kernels read, when the model exceeds RAM (`host_cache`).
    host: std::sync::OnceLock<Option<crate::experts::host::HostCache>>,
    /// File cache of a file-backed PLE n-gram table (`models::qwen::ngram_table`).
    ngram: std::sync::OnceLock<Option<crate::models::qwen::ngram_table::NgramCache>>,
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
    /// the routed experts of the layers the fused CPU kernels run (`moe::fused_experts_supported`).
    pub(crate) fn host_cache(&self) -> Option<&crate::experts::host::HostCache> {
        self.host.get_or_init(|| {
            let (c, n) = (&self.cfg, self.cfg.n_expert);
            if n == 0 { return None; }
            let lens = (0..=c.n_layer).filter(|&il| c.is_moe_layer(il) && moe::fused_experts_supported(self, il))
                .flat_map(|il| ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"].map(|s| self.w.layer(il, s).map_or(0, |t| t.data.len() / n)))
                .filter(|&len| len > 0).flat_map(|len| std::iter::repeat_n(len, n)).collect::<Vec<_>>();
            crate::experts::host::HostCache::for_model(self.w.g, &lens, "MoE")
        }).as_ref()
    }

    /// The file cache of the PLE n-gram table (`ngram_table::NgramCache`), made on first use: when the model has a
    /// file-backed table. Its LUT is saved beside the expert profiles.
    pub fn ngram_cache(&self) -> Option<&crate::models::qwen::ngram_table::NgramCache> {
        self.ngram.get_or_init(|| {
            self.ple.as_ref()?;
            let name = "per_layer_token_embd.weight";
            let t = self.w.get(name).ok()?;
            let (path, at) = [Some(self.w.g), self.w.aux_g].into_iter().flatten()
                .find_map(|g| g.tensors.get(name).map(|i| g.file_of(i)).filter(|(p, at)| {
                    // The mapped bytes must be this file's: a table read into memory (`--arena`) needs none.
                    std::fs::metadata(p).is_ok_and(|m| m.len() >= at + t.data.len() as u64)
                }))?;
            if self.w.g.anon_spans().iter().any(|&(a, n)| { let b = t.data.as_ptr() as usize; b < a + n && a < b + t.data.len() }) { return None; }
            let lut = crate::experts::slots::cache_dir().join(format!("ngram-{}-{}x{}.f32", self.cfg.arch, t.rows, t.cols));
            crate::models::qwen::ngram_table::NgramCache::new(t.data, path, at, Some(lut))
        }).as_ref()
    }

    /// Use `cache` as the host expert cache (tests: a model that fits in RAM never makes one).
    #[cfg(test)]
    pub(crate) fn set_host_cache(&self, cache: crate::experts::host::HostCache) {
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

struct Ple { mult: Vec<u64>, off: Vec<u64>, vocab: Vec<u64>, eos: i64, heads_per_ngram: usize, direct: Option<crate::files::weights::DirectRows> }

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
    /// Each head is kept in value tiles (see `delta`); resume a state with the model that filled it.
    Recurrent { conv: Vec<f32>, s: Vec<f32> },
    /// k, v: pos x n_head_kv x head_dim; ik: pos x idx_head_dim QSA keys (empty without an indexer).
    /// The pooled key is in the last row of each complete indexer block.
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
        let block = moe::affine_block_elems(t.ty).unwrap_or(256);
        if self.int_dots && t.cols % block == 0 { moe::int_dot(t.ty) } else { None }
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
            let xq = activation.get_or_init(|| moe::quantize_q8k(x));
            #[cfg(target_feature = "avx2")]
            if let Some(p) = self.packed.get(t) { return p.mv(xq, t.scale, y); }
            moe::matvec_q8k(t, xq, y, dot);
        } else {
            t.matmul(x, 1, y);
        }
    }

    /// `mv` of each row of `xs`, with its bits; matrices on the same input share `xq`, its quantization.
    fn mm(&self, t: &Tensor, xs: &[Vec<f32>], xq: &OnceCell<Vec<Vec<Q8K>>>) -> Vec<Vec<f32>> {
        if xs.len() <= 1 {
            return xs.iter().map(|x| self.mv(t, x)).collect();
        }
        let mut ys = self.mm_base(t, xs, xq);
        for (x, y) in xs.iter().zip(&mut ys) { self.lora_add(t, x, y); }
        ys
    }

    fn mm_base(&self, t: &Tensor, xs: &[Vec<f32>], xq: &OnceCell<Vec<Vec<Q8K>>>) -> Vec<Vec<f32>> {
        if let Some(dot) = self.integer_kernel(t) {
            let xq = xq.get_or_init(|| xs.par_iter().map(|x| moe::quantize_q8k(x)).collect());
            #[cfg(target_feature = "avx2")]
            if let Some(p) = self.packed.get(t) { return p.mm(xq, t.scale); }
            moe::matmul_q8k(t, xq, dot)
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
        32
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
        let last = crate::engine::forward::prompt(tokens, chunk, crate::engine::forward::Tail::Inline, |ts, _| {
            let xs = ts.iter().map(|&t| self.embed(t)).collect();
            let rope: Vec<_> = (0..ts.len() as i32).map(|i| if i == 0 { st.rope_pos } else { [st.rope_pos[0] + i; 4] }).collect();
            let last = self.prompt_rows(st, xs, &rope);
            done(ts.len());
            last
        });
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
        let mut xs = xs.into_iter();
        let last = crate::engine::forward::prompt(rope, chunk, crate::engine::forward::Tail::Inline, |rs, _| {
            self.prompt_rows(st, xs.by_ref().take(rs.len()).collect(), rs)
        });
        self.head(&last, &Self::values(self.w.get("output_norm.weight").unwrap()))
    }

    fn prompt_rows(&self, st: &mut State, mut xs: Vec<Vec<f32>>, rope: &[[i32; 4]]) -> Vec<f32> {
        crate::engine::forward::host(0..self.cfg.n_layer, |il| {
            self.block_batch(il, &mut xs, &mut st.layers[il], st.pos, rope);
            if self.should_loop_norm(il) { self.apply_loop_norm_batch(&mut xs); }
        });
        st.pos += xs.len();
        st.rope_pos = [rope[rope.len() - 1][0] + 1; 4];
        xs.pop().unwrap()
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
        if a.len() > 1 {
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
        if hs.len() <= 1 { return hs.iter().map(|h| self.moe(il, h)).collect(); }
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
        crate::engine::forward::prompt(tokens, chunk, crate::engine::forward::Tail::Inline, |ts, _| {
            let rope: Vec<[i32; 4]> = (0..ts.len() as i32).map(|i| if i == 0 { st.rope_pos } else { [st.rope_pos[0] + i; 4] }).collect();
            let mut rs: Vec<Vec<f32>> = ts.iter().map(|&t| self.embed(t).repeat(c.hc_n)).collect();
            // Hash in token order, then overlap the independent random reads from the PLE shard.
            let rows: Vec<_> = ts.iter().map(|&t| self.ple_rows(&mut st.ple_prev, t)).collect();
            let embs: Vec<Vec<f32>> = rows.par_iter().map(|r| self.ple_embedding(r)).collect();
            crate::engine::forward::host(0..c.n_layer, |il| {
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
            });
            st.pos += ts.len();
            st.rope_pos = [rope[ts.len() - 1][0] + 1; 4];
            done(ts.len());
            rs.pop().unwrap()
        })
    }

    /// A model that runs on the CPU, with an optional file of draft heads and LoRA adapters.
    pub fn load(g: &'a Gguf, aux: Option<&'a Gguf>, loras: &[(String, f32)]) -> anyhow::Result<Model<'a>> {
        Self::load_inner(g, aux, loras, true, false)
    }

    /// The weights for a GPU forward: `gpu_runtime_lora_target` dense weights stay quantized so the GPU applies their
    /// LoRA deltas at run time instead of baking F32 copies (saving VRAM and memory bandwidth).
    pub fn load_for_gpu(g: &'a Gguf, aux: Option<&'a Gguf>, loras: &[(String, f32)]) -> anyhow::Result<Model<'a>> {
        Self::load_inner(g, aux, loras, false, true)
    }

    /// Computes without quantized activations and with baked adapters: what tests compare a forward with.
    #[doc(hidden)]
    pub fn exact(g: &'a Gguf) -> anyhow::Result<Model<'a>> { Self::exact_with(g, None, &[]) }
    #[doc(hidden)]
    pub fn exact_with(g: &'a Gguf, aux: Option<&'a Gguf>, loras: &[(String, f32)]) -> anyhow::Result<Model<'a>> {
        Self::load_inner(g, aux, loras, false, false)
    }

    fn load_inner(g: &'a Gguf, aux: Option<&'a Gguf>, loras: &[(String, f32)], int_dots: bool, gpu_rt_lora: bool) -> anyhow::Result<Model<'a>> {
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
        // instead of 0.7 on an i5-8365U. The copy takes 34/28 of the file's bytes in RAM.
        if int_dots && cfg!(target_feature = "avx2") {
            let t0 = std::time::Instant::now();
            let n = w.repack_ptq1_0();
            if n > 0 { crate::say!("ptq1_0: repacked {} MB for the CPU kernels in {:.1} s", n >> 20, t0.elapsed().as_secs_f32()); }
        }
        let mut draft_model = None;
        if is_standalone_draft {
            let ag = aux.unwrap();
            let dm = Self::load_inner(ag, None, &[], int_dots, false)?;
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
                let norm_before_residual = matches!(ag.meta.get("eagle3.norm_before_residual"), Some(crate::files::gguf::Value::Bool(true)));
                let rope_neox = !matches!(ag.meta.get("eagle3.rope.neox"), Some(crate::files::gguf::Value::Bool(false)));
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
                let sample_from_anchor = !matches!(ag.meta.get("dflash.sample_from_anchor"), Some(crate::files::gguf::Value::Bool(false)));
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
        if int_dots && matches!(cfg.arch.as_str(), "qwen4exp" | "nanbeige")
            && w.get("output.weight").is_ok_and(|t| t.data.as_ptr() != emb_t.data.as_ptr())
        {
            // Only one embedding row per token. Avoid paging in the full 273 MiB
            // table at startup when the dense output projection has separate weights.
            crate::files::weights::random_access(emb_t.data);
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
            crate::files::weights::random_access_always(t.data);
            let direct = g.tensors.get("per_layer_token_embd.weight").and_then(|i| {
                let (f, at) = g.file_of(i);
                crate::files::weights::DirectRows::open(f, at, t.row_bytes())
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
        let packed = if int_dots && matches!(cfg.arch.as_str(), "qwen4exp" | "lfm3" | "nanbeige") {
            moe::packed::Cache::load(&w, cfg.n_layer)
        } else { Default::default() };
        let mut m = Model { cfg, w, loras: Vec::new(), draft_model, ple, int_dots,
            #[cfg(target_feature = "avx2")] packed, lora_rt: HashMap::new(), rope_freqs, rope_inv_freq, host: Default::default(), ngram: Default::default() };
        m.apply_lora_inner(loras, gpu_rt_lora && m.cfg.hadamard.is_none())?;
        Ok(m)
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
        if !self.int_dots {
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
        crate::engine::forward::host(0..self.cfg.n_layer, |il| {
            self.block(il, &mut x, &mut st.layers[il], kv_pos, rope_pos);
            if self.should_loop_norm(il) { self.apply_loop_norm(&mut x); }
        });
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
        crate::engine::forward::host(0..c.n_layer, |il| {
            let mk = c.mhc_layer_kinds.get(il).copied().unwrap_or(0);
            if mk == 0 {
                self.block(il, &mut x, &mut st.layers[il], kv_pos, rope_pos);
                return;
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
        });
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
        crate::engine::forward::host(0..c.n_layer, |il| {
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
        });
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
            for &r in rows {
                if let Some(b) = t.data.get(r as usize * rb..(r as usize + 1) * rb) { crate::files::weights::will_need(b.as_ptr() as usize, rb); }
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
        let mut pages: Vec<usize> = tokens.iter().flat_map(|&tk| self.ple_rows(&mut prev, tk))
            .flat_map(|r| { let a = base + r as usize * rb; [a & !4095, (a + rb - 1) & !4095] }).collect();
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
        let cache = self.ngram_cache();
        let rb = table.row_bytes();
        let mut buf = Vec::new();
        for (r, e) in rows.iter().zip(out.chunks_exact_mut(d)) {
            let at = table.data.as_ptr() as usize + *r as usize * rb;
            if let Some(c) = cache { c.note(at); }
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
    fn rot(&self, il: usize) -> Option<&crate::files::config::Hadamard> {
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
        let mut blocks = moe::quantize_q8k(&e[..shared]);
        let mut tail = vec![0.0; proj.cols - shared];
        tail[..n - shared].copy_from_slice(&e[shared..]);
        for (h, y) in hn.chunks_exact(n).zip(out.chunks_exact_mut(proj.rows)) {
            tail[n - shared..].copy_from_slice(h);
            if let Some(dot) = kernel {
                blocks.truncate(shared / 256);
                blocks.extend(moe::quantize_q8k(&tail));
                moe::matvec_q8k(proj, &blocks, y, dot);
            } else {
                proj.matmul(&tail, 1, y);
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
                    g.exp(), scale, &mut o);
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
                delta::update(sm, qh, khv, vv, bt, decay, scale, &mut o_vec);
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
        if (pos + 1).is_multiple_of(QSA_POOL) {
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
        attention::index_scores(&q, ik, d, &mut score);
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
        let mut out = attention::mix(&q, kc, vc, nkv, hd, cells, &sinks);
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
        if a.len() >= 4096 {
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


#[cfg(test)]
mod tests;
