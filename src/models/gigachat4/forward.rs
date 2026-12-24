//! GigaChat 4 forward, mirroring llama.cpp `src/models/gigachat4.cpp` (trace names are its callback names, so
//! `--dump` output lines up with `llama-eval-callback`). Decode is one token at a time; prefill runs a chunk
//! of prompt tokens layer by layer, so a routed expert is read once for all the tokens that picked it.
//! With `MTP` on, the file's MTP block drafts one token a decode step and the trunk checks it with the step's own
//! token (`engine::draft`).
use crate::engine::{Drafted, draft::{Head, Heads, Kind, Target, Verify, run}, kv::{Kv, Parts, Sequence}};
use super::GigaChat4Config;
use crate::tensor::mat::{Mat, matvec_many, matvec_rows, matvec_rows_many, vec_f32};
use crate::tensor::ops::{Rope, rms_norm, rms_norm_w};
use crate::files::gguf::Gguf;
use crate::engine::moe::{Act, Balance, Block, route_sigmoid};
use crate::cpu::ops::{Sampler, sigmoid, silu, top_n};
use crate::tensor::half_rows::{dots_h, mix_h};
use anyhow::Result;
use half::f16;
use half::slice::HalfFloatSliceExt;
use rayon::prelude::*;

/// RMS norm with a learned low-rank sigmoid gate (llama.cpp `build_gated_norm`): w * rms(x) * sigmoid(down silu(up
/// rms)) * 2.
#[derive(Clone)]
struct GNorm {
    w: Vec<f32>,
    /// [rank][n], and the down map [n][rank] stored transposed, [rank][n], so its sums run over n in SIMD lanes
    up: Vec<f32>,
    down: Vec<f32>,
}

impl GNorm {
    fn load(g: &Gguf, name: &str) -> Result<Self> {
        let (w, up, d) = (vec_f32(g, &format!("{name}.weight"))?, vec_f32(g, &format!("{name}_gate_up.weight"))?, vec_f32(g, &format!("{name}_gate_down.weight"))?);
        let r = up.len() / w.len();
        let down = (0..r).flat_map(|k| d.iter().skip(k).step_by(r).copied()).collect();
        Ok(GNorm { w, up, down })
    }

    fn apply(&self, x: &[f32], eps: f32) -> Vec<f32> {
        let n = x.len();
        let mut cur = vec![0f32; n];
        rms_norm_w(x, &self.w, eps, &mut cur);
        let h: Vec<f32> = self.up.chunks_exact(n).map(|r| silu(crate::files::weights::dot(r, &cur))).collect();
        // The gate sums over the rank in order, as a dot of each row would.
        let mut acc = vec![0f32; n];
        for (r, &hk) in self.down.chunks_exact(n).zip(&h) {
            for (a, d) in acc.iter_mut().zip(r) { *a += d * hk; }
        }
        for (c, a) in cur.iter_mut().zip(&acc) { *c *= 2.0 * sigmoid(*a); }
        cur
    }
}

struct Gdn<'a> {
    qkv: Mat<'a>,
    z: Mat<'a>,
    alpha: Mat<'a>,
    beta: Mat<'a>,
    a: Vec<f32>,
    dt_bias: Vec<f32>,
    conv: Vec<f32>,
    norm: Vec<f32>,
    out: Mat<'a>,
}

struct Indexer<'a> {
    q_b: Mat<'a>,
    k: Mat<'a>,
    k_norm: Vec<f32>,
    proj: Mat<'a>,
}

struct Mla<'a> {
    gate: Mat<'a>,
    q_a: Mat<'a>,
    q_a_norm: GNorm,
    q_b: Mat<'a>,
    kv_a: Mat<'a>,
    kv_a_norm: GNorm,
    k_b: Vec<Mat<'a>>,
    v_b: Vec<Mat<'a>>,
    out: Mat<'a>,
    ix: Option<Indexer<'a>>,
}

enum Mixer<'a> {
    Gdn(Gdn<'a>),
    Mla(Mla<'a>),
}

struct Layer<'a> {
    attn_norm: GNorm,
    post_attn_norm: GNorm,
    ffn_norm: GNorm,
    post_ffw_norm: GNorm,
    mixer: Mixer<'a>,
    ffn: Block<'a>,
}

/// The MTP block (llama.cpp `graph_mtp`): the embedding of token t and the normed trunk row of token t - 1, joined by
/// `eh_proj`, go through one more MLA layer (`layers[n_layer]`, dense FFN) and a head of their own; its greedy token
/// is the guess at token t + 1.
#[derive(Clone)]
struct Mtp<'a> {
    eh_proj: Mat<'a>,
    enorm: GNorm,
    hnorm: GNorm,
    head_norm: GNorm,
    embed: Mat<'a>,
    head: Mat<'a>,
    /// The normed trunk rows h[m - 1..] not yet fed to the block (h[-1] is zeros); `m` is the rows in its cache.
    hs: Vec<Vec<f32>>,
    m: usize,
    /// The normed rows of the last `verify`.
    read: Vec<Vec<f32>>,
}

/// Per-layer cache: DeltaNet conv rows and state, or the MLA latent rows [kv_cmpr, k_pe] (f16, as llama.cpp keeps
/// them) and the indexer keys.
#[derive(Clone, Default)]
struct State {
    conv: Vec<f32>,
    s: Vec<f32>,
    /// `conv` and `s` live on the GPU (`gdn_prompt`); the host copies are stale.
    on_card: bool,
    kv: Vec<f16>,
    ik: Vec<f32>,
}

#[derive(Clone)]
pub struct GigaChat4Model<'a> {
    pub cfg: GigaChat4Config,
    tok_embd: Mat<'a>,
    out_norm: GNorm,
    out_w: Mat<'a>,
    layers: std::sync::Arc<Vec<Layer<'a>>>,
    state: Vec<State>,
    rope: Rope,
    balance: Balance,
    /// Loaded with `MTP` on, and dropped when a draft cannot be rolled back.
    mtp: Option<Mtp<'a>>,
    pub heads: Option<Heads>,
    pub kv: Kv,
    pub trace: bool,
}

/// `x / sqrt(sum x² + eps)` (llama.cpp `build_gdn_l2_norm`).
fn l2_norm(x: &mut [f32], eps: f32) {
    let s = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
    for v in x { *v *= s; }
}

/// NeoX RoPE of the first `2 * rope.n_dims / 2` dims of `x` (pairs i, i + n_dims/2), the rest unrotated.
fn rope_neox(rope: &Rope, x: &mut [f32], pos: usize) {
    let h = rope.n_dims / 2;
    for i in 0..h {
        let (c, s) = rope.cs(pos as f32, i);
        let (a, b) = (x[i], x[i + h]);
        x[i] = a * c - b * s;
        x[i + h] = a * s + b * c;
    }
}

/// `m` on each row of `xs`, row-major: one GPU round trip for a single token.
fn rows(ms: &[Mat], xs: &[&[f32]]) -> Vec<Vec<f32>> {
    if xs.len() == 1 {
        let y = matvec_many(ms, xs[0], 0);
        let mut at = 0;
        return ms.iter().map(|m| { at += m.rows; y[at - m.rows..at].to_vec() }).collect();
    }
    ms.iter().map(|m| matvec_rows(m, xs)).collect()
}

impl crate::engine::slots::Forks for GigaChat4Model<'_> {
    fn fork(&self) -> Self { crate::engine::slots::copy(self) }
}

impl Sequence for GigaChat4Model<'_> {
    fn kv(&self) -> &Kv { &self.kv }
    fn kv_mut(&mut self) -> &mut Kv { &mut self.kv }
    fn holds(&mut self, p: &mut Parts) {
        for (il, st) in self.state.iter_mut().enumerate() {
            let key = st as *const State as usize + 2;
            if p.saving() && st.on_card && !crate::tensor::mat::gdn_fetch(key, &mut st.conv, &mut st.s) { p.fail(); }
            if il < self.cfg.n_layer && self.cfg.recurrent[il] { p.state(&mut st.conv); p.state(&mut st.s); }
            p.grows(&mut st.kv);
            p.grows(&mut st.ik);
        }
        if let Some(mt) = &mut self.mtp { p.rolls(&mut mt.hs); p.rolls(&mut mt.m); }
    }
    fn moved(&mut self) {
        for st in &mut self.state { st.on_card = false; }
        if let Some(mt) = self.mtp.as_mut().filter(|_| self.kv.toks.is_empty()) { mt.hs = vec![vec![0.0; self.cfg.n_embd]]; }
    }
}

impl<'a> GigaChat4Model<'a> {
    pub fn new(g: &'a Gguf) -> Result<Self> {
        // More of the expert cache in VRAM: 95% of free VRAM on a card with 8 GB or more free (decode +10% on a
        // 12 GB card), the 80% default below that so a smaller card keeps room to stage experts.
        crate::settings::update(|s| { s.place.share.get_or_insert("0.8,0.95"); });
        let cfg = GigaChat4Config::from_gguf(g)?;
        // The K/V rows and indexer keys of the MLA layers and the prefill scratch live outside the expert budget.
        // Without room for them at --ctx the expert cache fills VRAM and long prompts fall back to CPU attention
        // (prefill dropped from ~400 to ~50 tok/s past 13-33k tokens on a 12 GB card). Before the first Mat::load opens the GPU.
        let mla = cfg.recurrent[..cfg.n_layer].iter().filter(|r| !**r).count() + 1;
        let kv = mla * cfg.n_ctx * (2 * (cfg.kv_lora + cfg.n_rot) + 4 * cfg.idx_head_dim);
        let scratch = 4 * 1024 * cfg.n_ctx + (256 << 20);
        // A `--vram-margin` that was given is held free by the backend, so these buffers come on top of it; without one
        // it only sized the budget, and the larger of the two stands.
        let own = kv * 5 / 4 + scratch;
        let margin = crate::tensor::mat::dev_margin();
        crate::tensor::mat::dev_set_margin(&[if crate::backend::margin_floor() { margin + own } else { margin.max(own) }]);
        let nextn = |n: &str| format!("blk.{}.nextn.{n}", cfg.n_layer);
        let dump = crate::settings::get().trace || crate::settings::get().dump.is_some();
        let with_mtp = super::MTP.load(std::sync::atomic::Ordering::Relaxed) && !dump && g.tensors.contains_key(&nextn("eh_proj.weight"));
        let mut layers = Vec::with_capacity(cfg.n_layer + 1);
        for il in 0..cfg.n_layer + with_mtp as usize {
            // The MTP block's layer is MLA with a dense FFN.
            let last = il == cfg.n_layer;
            let name = |n: &str| format!("blk.{il}.{n}");
            let m = |n: &str| Mat::load(g, &name(&format!("{n}.weight")));
            let v = |n: &str| vec_f32(g, &name(n));
            let gn = |n: &str| GNorm::load(g, &name(n));
            let mixer = if !last && cfg.recurrent[il] {
                Mixer::Gdn(Gdn {
                    qkv: m("attn_qkv")?, z: m("attn_gate")?, alpha: m("ssm_alpha")?, beta: m("ssm_beta")?,
                    a: v("ssm_a")?, dt_bias: v("ssm_dt.bias")?, conv: v("ssm_conv1d.weight")?, norm: v("ssm_norm.weight")?, out: m("ssm_out")?,
                })
            } else {
                // One VRAM copy a head (`Mat::load` leaves a 3-D tensor on the host).
                let nh = cfg.n_head;
                let (k_b, v_b) = (Mat::load_groups(g, &name("attn_k_b.weight"), nh)?, Mat::load_groups(g, &name("attn_v_b.weight"), nh)?);
                Mixer::Mla(Mla {
                    gate: m("attn_gate")?, q_a: m("attn_q_a")?, q_a_norm: gn("attn_q_a_norm")?, q_b: m("attn_q_b")?,
                    kv_a: m("attn_kv_a_mqa")?, kv_a_norm: gn("attn_kv_a_norm")?,
                    k_b: (0..nh).map(|h| k_b.group(h, nh)).collect(), v_b: (0..nh).map(|h| v_b.group(h, nh)).collect(),
                    out: m("attn_output")?,
                    ix: match g.tensors.contains_key(&name("indexer.attn_q_b.weight")) {
                        true => Some(Indexer { q_b: m("indexer.attn_q_b")?, k: m("indexer.attn_k")?, k_norm: v("indexer.k_norm.weight")?, proj: m("indexer.proj")? }),
                        false => None,
                    },
                })
            };
            let ffn = Block::load(g, il, last || il < cfg.n_dense, cfg.n_expert)?;
            layers.push(Layer { attn_norm: gn("attn_norm")?, post_attn_norm: gn("post_attention_norm")?, ffn_norm: gn("ffn_norm")?, post_ffw_norm: gn("post_ffw_norm")?, mixer, ffn });
        }
        let ext = if cfg.rope_scale > 1.0 { 1.0 } else { 0.0 };
        let rope = Rope::new(cfg.rope_base, 1.0 / cfg.rope_scale, ext, cfg.n_rot, cfg.rope_ctx_orig, cfg.beta_fast, cfg.beta_slow);
        let mtp = with_mtp.then(|| -> Result<Mtp<'a>> {
            Ok(Mtp {
                eh_proj: Mat::load(g, &nextn("eh_proj.weight"))?,
                enorm: GNorm::load(g, &nextn("enorm"))?, hnorm: GNorm::load(g, &nextn("hnorm"))?, head_norm: GNorm::load(g, &nextn("shared_head_norm"))?,
                embed: Mat::host(g, &nextn("embed_tokens.weight"))?,
                head: Mat::load(g, &nextn("shared_head_head.weight"))?,
                hs: vec![], m: 0, read: vec![],
            })
        }).transpose()?;
        let out_w = Mat::load(g, "output.weight")?;
        let balance = Balance::new(g, "GigaChat 4", true, layers.len(), cfg.n_expert, layers.iter().enumerate().filter_map(|(il, l)| l.ffn.stack(il)));
        let mut m = GigaChat4Model {
            tok_embd: Mat::host(g, "token_embd.weight")?,
            out_norm: GNorm::load(g, "output_norm")?,
            out_w,
            state: (0..layers.len()).map(|il| if il < cfg.n_layer && cfg.recurrent[il] {
                let channels = cfg.ssm_d_inner + 2 * cfg.ssm_n_group * cfg.ssm_d_state;
                State { conv: vec![0.0; (cfg.ssm_conv - 1) * channels], s: vec![0.0; cfg.ssm_d_inner * cfg.ssm_d_state], ..Default::default() }
            } else { State::default() }).collect(),
            rope,
            balance,
            mtp,
            heads: Some(Heads::new(Kind::Mtp, 1)),
            layers: std::sync::Arc::new(layers),
            cfg,
            kv: Kv::default(),
            trace: crate::settings::get().trace,
        };
        m.moved();
        Ok(m)
    }


    fn tr(&self, name: &str, il: i32, v: &[f32]) { crate::settings::record(name, il, v) }

    /// Gated DeltaNet of the consecutive tokens `hs` (llama.cpp `build_layer_attn_linear`), before `ssm_out`'s norm.
    fn gdn(&mut self, il: usize, hs: &[&[f32]]) -> Vec<f32> {
        let c = &self.cfg;
        let Mixer::Gdn(w) = &self.layers[il].mixer else { unreachable!() };
        let (dk, nk, nv, kw, eps) = (c.ssm_d_state, c.ssm_n_group, c.ssm_dt_rank, c.ssm_conv, c.eps);
        let dv = c.ssm_d_inner / nv;
        let channels = c.ssm_d_inner + 2 * nk * dk;
        let st = &mut self.state[il];
        // The whole layer on the GPU, its state kept there (the gate's factor 2 goes into the norm weights).
        if !self.trace {
            let key = st as *const State as usize + 2;
            let x: Vec<f32> = hs.concat();
            let norm: Vec<f32> = w.norm.iter().map(|v| 2.0 * v).collect();
            if let Some(y) = crate::tensor::mat::gdn_prompt(key, !st.on_card, false, &[w.qkv, w.z, w.beta, w.alpha, w.out], &x, &w.conv, &w.dt_bias, &w.a, &norm, &mut st.conv, &mut st.s, nk, dk, eps) {
                st.on_card = true;
                return y;
            }
            // ponytail: a failure after the scan started leaves a half-updated card state; it only fails on allocation.
            if st.on_card { st.on_card = !crate::tensor::mat::gdn_fetch(key, &mut st.conv, &mut st.s); }
        }
        let p = rows(&[w.qkv, w.z, w.beta, w.alpha], hs);
        let mut out = vec![0f32; hs.len() * nv * dv];
        let scale = 1.0 / (dk as f32).sqrt();
        // A prompt chunk scans on the GPU; the norm and gate stay here.
        if hs.len() > 1 && !self.trace {
            if let Some(o) = crate::tensor::mat::gdn_scan(crate::tensor::mat::card(&w.out), &p[0], &p[2], &p[3], &w.conv, &w.dt_bias, &w.a, &mut st.conv, &mut st.s, nk, dk, dv, eps) {
                out.par_chunks_exact_mut(dv).zip(o.par_chunks_exact(dv)).enumerate().for_each(|(i, (oh, o))| {
                    rms_norm_w(o, &w.norm, eps, oh);
                    for (x, zz) in oh.iter_mut().zip(&p[1][i * dv..(i + 1) * dv]) { *x *= 2.0 * sigmoid(*zz); }
                });
                return matvec_rows(&w.out, &out.chunks_exact(nv * dv).collect::<Vec<_>>());
            }
        }
        for t in 0..hs.len() {
            let qkv = &p[0][t * channels..(t + 1) * channels];
            let z = &p[1][t * nv * dv..(t + 1) * nv * dv];
            let beta: Vec<f32> = p[2][t * nv..(t + 1) * nv].iter().map(|&b| sigmoid(b)).collect();
            let g: Vec<f32> = p[3][t * nv..(t + 1) * nv].iter().enumerate().map(|(i, &al)| crate::cpu::ops::softplus(al + w.dt_bias[i]) * w.a[i]).collect();
            // Causal depthwise conv over [state..., current], then SiLU.
            let mut y = vec![0f32; channels];
            for ch in 0..channels {
                let mut acc = qkv[ch] * w.conv[ch * kw + kw - 1];
                for k in 0..kw - 1 { acc += st.conv[k * channels + ch] * w.conv[ch * kw + k]; }
                y[ch] = silu(acc);
            }
            st.conv.copy_within(channels.., 0);
            st.conv[(kw - 2) * channels..].copy_from_slice(qkv);
            let (q, rest) = y.split_at_mut(nk * dk);
            let (k, v) = rest.split_at_mut(nk * dk);
            for h in q.chunks_exact_mut(dk).chain(k.chunks_exact_mut(dk)) { l2_norm(h, eps); }
            let (q, k, v) = (&*q, &*k, &*v);
            let o = &mut out[t * nv * dv..(t + 1) * nv * dv];
            st.s.par_chunks_exact_mut(dv * dk).zip(o.par_chunks_exact_mut(dv)).enumerate().for_each(|(vh, (sm, oh))| {
                // v-head vh reads k-head vh / (nv / nk) (ggml repeats each k-head for consecutive v-heads)
                let kh = vh / (nv / nk);
                let (qh, khv, vv) = (&q[kh * dk..(kh + 1) * dk], &k[kh * dk..(kh + 1) * dk], &v[vh * dv..(vh + 1) * dv]);
                let decay = g[vh].exp();
                let mut o = vec![0f32; dv];
                for j in 0..dv {
                    let row = &mut sm[j * dk..(j + 1) * dk];
                    for x in row.iter_mut() { *x *= decay; }
                    let sk: f32 = row.iter().zip(khv).map(|(a, b)| a * b).sum();
                    let d = beta[vh] * (vv[j] - sk);
                    for (r, kk) in row.iter_mut().zip(khv) { *r += d * kk; }
                    o[j] = row.iter().zip(qh).map(|(a, b)| a * b).sum::<f32>() * scale;
                }
                rms_norm_w(&o, &w.norm, eps, oh);
                for (x, zz) in oh.iter_mut().zip(&z[vh * dv..(vh + 1) * dv]) { *x *= 2.0 * sigmoid(*zz); }
            });
        }
        matvec_rows(&w.out, &out.chunks_exact(nv * dv).collect::<Vec<_>>())
    }

    /// The positions a query at `pos` attends by the lightning indexer, or None for all of them.
    fn select(&self, il: usize, iq: &[f32], iw: &[f32], pos: usize) -> Option<Vec<u32>> {
        let c = &self.cfg;
        if pos < c.idx_top_k { return None; }
        let (hd, ik) = (c.idx_head_dim, &self.state[il].ik);
        let scored: Vec<(f32, u32)> = (0..=pos as u32).into_par_iter().map(|j| {
            let kj = &ik[j as usize * hd..][..hd];
            (iq.chunks_exact(hd).zip(iw).map(|(q, w)| q.iter().zip(kj).map(|(a, b)| a * b).sum::<f32>().max(0.0) * w).sum(), j)
        }).collect();
        let mut sel = top_n(scored, c.idx_top_k);
        sel.sort_unstable();
        Some(sel)
    }

    /// MLA attention of the consecutive tokens `hs` from position `p0` (llama.cpp `build_layer_attn_mla`).
    fn mla(&mut self, il: usize, hs: &[&[f32]], p0: usize) -> Vec<f32> {
        let c = &self.cfg;
        let Mixer::Mla(w) = &self.layers[il].mixer else { unreachable!() };
        let (nt, nh, kd, kl, nr, eps) = (hs.len(), c.n_head, c.k_mla, c.kv_lora, c.n_rot, c.eps);
        let (row, vd) = (kl + nr, c.v_mla);
        let mut ms = vec![w.gate, w.q_a, w.kv_a];
        if let Some(ix) = &w.ix { ms.extend([ix.k, ix.proj]); }
        let p = rows(&ms, hs);
        let alpha_q = (c.n_embd as f32 / c.q_lora as f32).sqrt();
        let alpha_kv = (c.n_embd as f32 / kl as f32).sqrt();
        let qr: Vec<f32> = p[1].par_chunks_exact(c.q_lora).flat_map_iter(|x| w.q_a_norm.apply(x, eps).into_iter().map(|v| v * alpha_q)).collect();
        let qrs: Vec<&[f32]> = qr.chunks_exact(c.q_lora).collect();
        // one decode token past the indexer's window: its indexer query rides with q (one round trip)
        let long: Vec<usize> = (0..nt).filter(|&t| w.ix.is_some() && p0 + t >= c.idx_top_k).collect();
        let (mut q, mut iq) = match &w.ix {
            Some(ix) if nt == 1 && long.len() == 1 => { let mut r = rows(&[w.q_b, ix.q_b], &qrs); let iq = r.pop(); (r.pop().unwrap(), iq) }
            _ => (matvec_rows(&w.q_b, &qrs), None),
        };
        if nt == 1 { self.tr("q", il as i32, &q); }
        let rope = &self.rope;
        let kvs: Vec<f16> = p[2].par_chunks_exact(row).enumerate().flat_map_iter(|(t, kv)| {
            let mut k_pe = kv[kl..].to_vec();
            rope.apply(&mut k_pe, p0 + t, false);
            let lat: Vec<f32> = w.kv_a_norm.apply(&kv[..kl], eps).into_iter().map(|v| v * alpha_kv).collect();
            lat.into_iter().chain(k_pe).map(f16::from_f32).collect::<Vec<_>>()
        }).collect();
        self.state[il].kv.extend(kvs);
        q.par_chunks_exact_mut(nh * kd).enumerate().for_each(|(t, qt)| {
            for h in qt.chunks_exact_mut(kd) { rope.apply(h, p0 + t, false); }
        });
        // indexer keys of these tokens, then each query's selection
        let mut sels: Vec<Option<Vec<u32>>> = vec![None; nt];
        if let Some(ix) = &w.ix {
            let hd = c.idx_head_dim;
            for t in 0..nt {
                let mut ik = vec![0f32; hd];
                rms_norm(&p[3][t * hd..(t + 1) * hd], 1e-6, &mut ik);
                for (x, n) in ik.iter_mut().zip(&ix.k_norm) { *x *= n; }
                rope_neox(&self.rope, &mut ik, p0 + t);
                self.state[il].ik.extend_from_slice(&ik);
            }
            if !long.is_empty() {
                let mut iq = iq.take().unwrap_or_else(|| matvec_rows(&ix.q_b, &long.iter().map(|&t| qrs[t]).collect::<Vec<_>>()));
                let sc = 1.0 / ((hd * c.idx_n_head) as f32).sqrt();
                let nq = c.idx_n_head * hd;
                let rope = &self.rope;
                iq.par_chunks_exact_mut(nq).zip(&long).for_each(|(q, &t)| {
                    for h in q.chunks_exact_mut(hd) { rope_neox(rope, h, p0 + t); }
                });
                let iw: Vec<f32> = long.iter().flat_map(|&t| &p[4][t * c.idx_n_head..(t + 1) * c.idx_n_head]).map(|v| v * sc).collect();
                // On the GPU: the scores of every query over all the keys, then each query's top keys among its own.
                let ik = &self.state[il].ik;
                let key = &self.state[il] as *const _ as usize + 1;
                let gpu = (!self.trace).then(|| crate::tensor::mat::idx_score(crate::tensor::mat::card(&ix.q_b), key, p0, ik, &iq, &iw, c.idx_n_head, hd)).flatten();
                if let Some(scores) = gpu {
                    let nk = ik.len() / hd;
                    let got: Vec<Vec<u32>> = long.par_iter().enumerate().map(|(i, &t)| {
                        let mut sel = top_n(scores[i * nk..i * nk + p0 + t + 1].iter().copied().zip(0u32..).collect(), c.idx_top_k);
                        sel.sort_unstable();
                        sel
                    }).collect();
                    for (&t, s) in long.iter().zip(got) { sels[t] = Some(s); }
                } else {
                    for (i, &t) in long.iter().enumerate() {
                        sels[t] = self.select(il, &iq[i * nq..(i + 1) * nq], &iw[i * c.idx_n_head..(i + 1) * c.idx_n_head], p0 + t);
                    }
                }
            }
        }
        let mscale = c.mscale();
        let scale = mscale * mscale / (kd as f32).sqrt();
        let gpu = !self.trace;
        // Each query's key list for `mla_attn`: its selection, or all its positions when the prompt has a selection.
        let lists = || {
            let ns = sels.iter().enumerate().map(|(t, s)| s.as_ref().map_or(p0 + t + 1, |s| s.len())).max().unwrap();
            let mut idx = vec![0u32; nt * ns];
            let cnt: Vec<i32> = sels.iter().zip(idx.chunks_exact_mut(ns)).enumerate().map(|(t, (s, r))| match s {
                Some(s) => { r[..s.len()].copy_from_slice(s); s.len() as i32 }
                None => { for (i, x) in r[..p0 + t + 1].iter_mut().enumerate() { *x = i as u32; } (p0 + t + 1) as i32 }
            }).collect();
            (idx, ns, cnt)
        };
        let all = sels.iter().all(|s| s.is_none());
        let causal = || (0..nt).map(|t| (p0 + t + 1) as i32).collect::<Vec<i32>>();
        // Absorption, attention and the value maps in one GPU round trip.
        let fused = gpu.then(|| {
            let key = &self.state[il] as *const _ as usize;
            let kc: &[u16] = self.state[il].kv[..(p0 + nt) * row].reinterpret_cast();
            if all { return crate::tensor::mat::mla_prompt(key, p0, &q, kc, None, &causal(), &w.k_b, &w.v_b, row, scale); }
            let (idx, ns, cnt) = lists();
            crate::tensor::mat::mla_prompt(key, p0, &q, kc, Some((&idx, ns)), &cnt, &w.k_b, &w.v_b, row, scale)
        }).flatten();
        let mut heads = match fused {
            Some(h) => h,
            None => self.mla_heads(il, &q, &sels, p0, scale, gpu, &lists, &causal),
        };
        if nt == 1 { self.tr("attn_pregate", il as i32, &heads); }
        heads.par_chunks_mut(4096).zip(p[0].par_chunks(4096)).for_each(|(h, g)| for (x, g) in h.iter_mut().zip(g) { *x *= sigmoid(*g); });
        matvec_rows(&w.out, &heads.chunks_exact(nh * vd).collect::<Vec<_>>())
    }

    /// The heads [t][head][vd] of an MLA layer, step by step: absorbed queries, attention (GPU or CPU), value maps.
    #[allow(clippy::too_many_arguments)]
    fn mla_heads(&self, il: usize, q: &[f32], sels: &[Option<Vec<u32>>], p0: usize, scale: f32, gpu: bool, lists: &dyn Fn() -> (Vec<u32>, usize, Vec<i32>), causal: &dyn Fn() -> Vec<i32>) -> Vec<f32> {
        let c = &self.cfg;
        let Mixer::Mla(w) = &self.layers[il].mixer else { unreachable!() };
        let (nt, nh, kd, kl, nr) = (sels.len(), c.n_head, c.k_mla, c.kv_lora, c.n_rot);
        let (nope, row, vd) = (kd - nr, kl + nr, c.v_mla);
        // Absorbed query per head: [k_b q_nope (kl), q_pe (nr)]
        // All heads in one batch (head after head, each on its nt rows).
        let mut qc = vec![0f32; nt * nh * row];
        let x: Vec<f32> = (0..nh).flat_map(|h| (0..nt).flat_map(move |t| (t * nh + h) * kd..(t * nh + h) * kd + nope)).map(|i| q[i]).collect();
        let ys = matvec_rows_many(&w.k_b.iter().map(|m| (*m, nt)).collect::<Vec<_>>(), &x);
        for h in 0..nh {
            let y = &ys[h * nt * kl..(h + 1) * nt * kl];
            for t in 0..nt {
                let dst = &mut qc[(t * nh + h) * row..][..row];
                dst[..kl].copy_from_slice(&y[t * kl..(t + 1) * kl]);
                dst[kl..].copy_from_slice(&q[(t * nh + h) * kd + nope..][..nr]);
            }
        }
        if nt == 1 { self.tr("Qcur", il as i32, &qc); }
        let cache = &self.state[il].kv;
        // On the GPU (`mla_attn`, the queries pre-scaled): each query brings its list of keys when one has a selection.
        let key = &self.state[il] as *const _ as usize;
        let on_gpu = gpu.then(|| {
            let q: Vec<f32> = qc.iter().map(|v| v * scale).collect();
            let kc: &[u16] = cache[..(p0 + nt) * row].reinterpret_cast();
            if sels.iter().all(|s| s.is_none()) { return crate::tensor::mat::mla_attn_on(crate::tensor::mat::card(&w.k_b[0]), key, p0, &q, kc, None, &causal(), nh, row, kl); }
            let (idx, ns, cnt) = lists();
            crate::tensor::mat::mla_attn_on(crate::tensor::mat::card(&w.k_b[0]), key, p0, &q, kc, Some((&idx, ns)), &cnt, nh, row, kl)
        }).flatten();
        // Else one task per token and group of 4 heads; V is the first kl dims of each row.
        const G: usize = 4;
        let ast = if on_gpu.is_some() { kl } else { row };
        let att = on_gpu.unwrap_or_else(|| {
        let mut att = vec![0f32; nt * nh * row];
        att.par_chunks_mut(G * row).enumerate().for_each(|(i, o)| {
            let t = i * G / nh;
            let pos = p0 + t;
            let gathered: Vec<f16>;
            let k: &[f16] = match &sels[t] {
                Some(sel) => { gathered = sel.iter().flat_map(|&p| &cache[p as usize * row..][..row]).copied().collect(); &gathered }
                None => &cache[..(pos + 1) * row],
            };
            let nk = k.len() / row;
            let qh = &qc[i * G * row..][..o.len()];
            let mut p = vec![0f32; o.len() / row * nk];
            dots_h(&mut p, scale, k, qh, nk);
            for p in p.chunks_exact_mut(nk) {
                let mx = p.iter().cloned().fold(f32::MIN, f32::max);
                let mut z = 0f32;
                for s in p.iter_mut() { *s = (*s - mx).exp(); z += *s; }
                for s in p.iter_mut() { *s /= z; }
            }
            mix_h(o, &p, k, nk);
        });
        att
        });
        let mut heads = vec![0f32; nt * nh * vd];
        let x: Vec<f32> = (0..nh).flat_map(|h| (0..nt).flat_map(move |t| (t * nh + h) * ast..(t * nh + h) * ast + kl)).map(|i| att[i]).collect();
        let ys = matvec_rows_many(&w.v_b.iter().map(|m| (*m, nt)).collect::<Vec<_>>(), &x);
        for h in 0..nh {
            let y = &ys[h * nt * vd..(h + 1) * nt * vd];
            for t in 0..nt { heads[(t * nh + h) * vd..][..vd].copy_from_slice(&y[t * vd..(t + 1) * vd]); }
        }
        heads
    }

    /// The (gate, up) clamps of layer `il`: routed experts, shared expert / dense FFN.
    fn clamps(&self, il: usize) -> (f32, f32) {
        // The MTP block's FFN is a plain SwiGLU (the clamp arrays have an entry for it all the same).
        if il >= self.cfg.n_layer { return (0.0, 0.0); }
        (self.cfg.clamp_exp.get(il).copied().unwrap_or(0.0), self.cfg.clamp_shexp.get(il).copied().unwrap_or(0.0))
    }

    pub fn step(&mut self, tok: u32) -> Vec<f32> {
        self.forward(&[tok], true)
    }

    /// Reads `toks`; the logits of the last one.
    pub fn prefill(&mut self, toks: &[u32]) -> Vec<f32> {
        crate::engine::in_chunks(self, toks, 1024, |m, c, last| m.forward(c, last))
    }

    /// Layer-major pass over consecutive tokens; the logits of the last one when `want`.
    fn forward(&mut self, toks: &[u32], want: bool) -> Vec<f32> {
        let xs = self.trunk(toks);
        let eps = self.cfg.eps;
        if self.mtp.is_none() {
            return if want { self.head(&self.out_norm.apply(&xs[xs.len() - 1], eps)) } else { vec![] };
        }
        // The MTP block reads every normed row; it runs once a few have gathered (a draft takes the rest).
        let hn: Vec<Vec<f32>> = xs.par_iter().map(|x| self.out_norm.apply(x, eps)).collect();
        let logits = if want { self.head(&hn[hn.len() - 1]) } else { vec![] };
        let mt = self.mtp.as_mut().unwrap();
        mt.hs.extend(hn);
        if mt.hs.len() > 3 { self.feed(); }
        logits
    }

    /// The trunk over consecutive tokens, layer by layer: the rows after the last layer, before the output norm.
    fn trunk(&mut self, toks: &[u32]) -> Vec<Vec<f32>> {
        let t0 = std::time::Instant::now();
        let nt = toks.len();
        let p0 = self.kv.toks.len();
        self.kv.toks.extend_from_slice(toks);
        let mut xs = crate::engine::forward::embeddings(&self.tok_embd, toks, 1);
        let mut tm = [0f64; 3];
        crate::engine::forward::host(0..self.cfg.n_layer, |il| {
            for (a, b) in tm.iter_mut().zip(self.layer(il, &mut xs, p0)) { *a += b; }
        });
        if crate::settings::profile() {
            eprintln!("PROF {nt} at {p0}: {:.0} ms (attn {:.0} of it mla {:.0}, ffn {:.0}), {}",
                t0.elapsed().as_secs_f64() * 1e3, tm[0] * 1e3, tm[1] * 1e3, tm[2] * 1e3, self.balance);
        }
        xs
    }

    /// Layer `il` on the rows `xs` of consecutive tokens from position `p0`, in place. Returns the seconds of the
    /// attention (with its norms and residual), of the MLA in it, and of the FFN.
    fn layer(&mut self, il: usize, xs: &mut [Vec<f32>], p0: usize) -> [f64; 3] {
        let (n, nt, eps) = (self.cfg.n_embd, xs.len(), self.cfg.eps);
        let t = std::time::Instant::now();
        let mut t_mla = 0.0;
        let hs: Vec<Vec<f32>> = xs.par_iter().map(|x| self.layers[il].attn_norm.apply(x, eps)).collect();
        if nt == 1 { self.tr("attn_norm", il as i32, &hs[0]); }
        let hr: Vec<&[f32]> = hs.iter().map(|h| h.as_slice()).collect();
        let att = if matches!(self.layers[il].mixer, Mixer::Gdn(_)) { self.gdn(il, &hr) } else { let t = std::time::Instant::now(); let a = self.mla(il, &hr, p0); t_mla = t.elapsed().as_secs_f64(); a };
        if nt == 1 { self.tr("attn_out", il as i32, &att); }
        xs.par_iter_mut().zip(att.par_chunks_exact(n)).for_each(|(x, a)| {
            for (x, a) in x.iter_mut().zip(self.layers[il].post_attn_norm.apply(a, eps)) { *x += a; }
        });
        if nt == 1 { self.tr("attn_residual", il as i32, &xs[0]); }
        let t_attn = t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        let hs: Vec<Vec<f32>> = xs.par_iter().map(|x| self.layers[il].ffn_norm.apply(x, eps)).collect();
        if nt == 1 { self.tr("ffn_norm", il as i32, &hs[0]); }
        let ((lim, lim_sh), cfg) = (self.clamps(il), &self.cfg);
        let f = self.layers[il].ffn.run(il, &self.balance, &hs, (Act::SwiGlu(lim), Act::SwiGlu(lim_sh)),
            |l, bias| route_sigmoid(l, bias, cfg.n_used, cfg.expert_norm, cfg.expert_scale), |_| ());
        if nt == 1 { self.tr("ffn_out", il as i32, &f); }
        xs.par_iter_mut().zip(f.par_chunks_exact(n)).for_each(|(x, a)| {
            for (x, a) in x.iter_mut().zip(self.layers[il].post_ffw_norm.apply(a, eps)) { *x += a; }
        });
        if nt == 1 { self.tr("l_out", il as i32, &xs[0]); }
        [t_attn, t_mla, t.elapsed().as_secs_f64()]
    }

    /// The soft-capped logits of a row after the output norm.
    fn head(&self, cur: &[f32]) -> Vec<f32> {
        self.tr("result_norm", -1, cur);
        let mut logits = vec![0f32; self.out_w.rows];
        self.out_w.matvec(cur, &mut logits);
        let cap = self.cfg.softcap;
        if cap > 0.0 { for l in logits.iter_mut() { *l = (*l / cap).tanh() * cap; } }
        self.tr("result_output", -1, &logits);
        logits
    }

    /// Whether drafts can be made and taken back: the MTP block is loaded and every DeltaNet layer has its matrices in VRAM
    /// of the first GPU (else `gdn_prompt` keeps no state to step back to).
    pub fn mtp_ready(&self) -> bool {
        use crate::tensor::mat::dev::{STAGED, gpu_of};
        let first = |m: &Mat<'a>| m.gpu.is_some_and(|i| i != STAGED && gpu_of(i) == 0);
        self.mtp.is_some() && self.layers.iter().all(|l| match &l.mixer {
            Mixer::Gdn(w) => [w.qkv, w.z, w.beta, w.alpha, w.out].iter().all(first),
            Mixer::Mla(_) => true,
        })
    }

    /// Feed the MTP block every gathered row but the last (that one waits for its next token).
    fn feed(&mut self) {
        let mt = self.mtp.as_mut().unwrap();
        let mut hs = std::mem::take(&mut mt.hs);
        let last = hs.pop().unwrap();
        let toks = self.kv.toks[mt.m..].to_vec();
        self.mtp_run(&hs, &toks, false);
        self.mtp.as_mut().unwrap().hs.push(last);
    }

    /// The MTP block on positions m.. (row h[t - 1] and token t each); the head's logits of the last when `want`.
    fn mtp_run(&mut self, hs: &[Vec<f32>], toks: &[u32], want: bool) -> Vec<f32> {
        assert_eq!(hs.len(), toks.len());
        let (n, eps, il) = (self.cfg.n_embd, self.cfg.eps, self.cfg.n_layer);
        let Some(mt) = &self.mtp else { return vec![] };
        let cat: Vec<Vec<f32>> = hs.par_iter().zip(toks.par_iter()).map(|(h, &t)| {
            let mut e = vec![0f32; n];
            mt.embed.row_into(t as usize, &mut e);
            let mut x = mt.enorm.apply(&e, eps);
            x.extend(mt.hnorm.apply(h, eps));
            x
        }).collect();
        let y = matvec_rows(&mt.eh_proj, &cat.iter().map(|c| c.as_slice()).collect::<Vec<_>>());
        let p0 = mt.m;
        let mut xs: Vec<Vec<f32>> = y.chunks_exact(n).map(|r| r.to_vec()).collect();
        self.layer(il, &mut xs, p0);
        let mt = self.mtp.as_mut().unwrap();
        mt.m += toks.len();
        if !want { return vec![]; }
        let cur = mt.head_norm.apply(&xs[xs.len() - 1], eps);
        let mut logits = vec![0f32; mt.head.rows];
        mt.head.matvec(&cur, &mut logits);
        logits
    }

    /// The caches again from the first `p` tokens, with MTP off from now on (a draft could not be taken back).
    /// Returns the logits after the last.
    fn rebuild(&mut self, p: usize) -> Vec<f32> {
        crate::say!("warning: gigachat4: an MTP draft could not be rolled back; decoding without MTP");
        let toks = self.kv.toks[..p].to_vec();
        self.mtp = None;
        self.clear();
        self.prefill(&toks)
    }
}

impl Target for GigaChat4Model<'_> {
    fn toks(&self) -> &[u32] { &self.kv.toks }
    fn most(&self) -> usize { 2 }
    fn check(&mut self, id: u32, draft: &[u32], eos: &[u32], smp: &mut Sampler) -> Result<(usize, Drafted)> { run(self, id, draft, eos, smp) }
}

impl Verify for GigaChat4Model<'_> {
    fn verify(&mut self, toks: &[u32]) -> Result<Vec<Vec<f32>>> {
        let (p, eps) = (self.kv.toks.len(), self.cfg.eps);
        let xs = self.trunk(toks);
        // A DeltaNet state steps back only on the card (`gdn_prompt` keeps the state after the first token).
        if toks.len() > 1 && (0..self.cfg.n_layer).any(|il| self.cfg.recurrent[il] && !self.state[il].on_card) { return Ok(vec![self.rebuild(p + 1)]); }
        let hn: Vec<Vec<f32>> = xs.par_iter().map(|x| self.out_norm.apply(x, eps)).collect();
        let logits = hn.iter().map(|h| self.head(h)).collect();
        if let Some(mt) = &mut self.mtp { mt.read = hn; }
        Ok(logits)
    }
    fn keep(&mut self, read: &[u32], n: usize) -> Result<()> {
        let mut hn = self.mtp.as_mut().map_or(vec![], |mt| std::mem::take(&mut mt.read));
        if n < read.len() {
            let len = self.kv.toks.len() - read.len() + n;
            self.kv.toks.truncate(len);
            hn.truncate(n);
            let (row, hd) = (self.cfg.kv_lora + self.cfg.n_rot, self.cfg.idx_head_dim);
            let mut ok = true;
            for il in 0..self.cfg.n_layer {
                let st = &mut self.state[il];
                if self.cfg.recurrent[il] {
                    ok &= crate::tensor::mat::gdn_rollback(&*st as *const State as usize + 2, st.s.len() + st.conv.len());
                } else {
                    // The card copies follow the host rows (`rows_on_card` uploads from the first new one).
                    st.kv.truncate(len * row);
                    st.ik.truncate(len * hd);
                }
            }
            if !ok { self.rebuild(len); return Ok(()); }
        }
        if let Some(mt) = &mut self.mtp { mt.hs.extend(hn); if mt.hs.len() > 3 { self.feed(); } }
        Ok(())
    }
}

impl Head for GigaChat4Model<'_> {
    /// The MTP block's greedy guess at the token after `id`.
    fn propose(&mut self, id: u32, _: usize, _: &mut Sampler) -> Result<Vec<u32>> {
        let mt = self.mtp.as_mut().unwrap();
        let hs = std::mem::take(&mut mt.hs);
        let mut toks = self.kv.toks[mt.m..].to_vec();
        toks.push(id);
        let mut logits = self.mtp_run(&hs, &toks, true);
        Ok(vec![crate::text::grammar::greedy(&mut None, &mut logits)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gated_norm_and_l2() {
        // rank 1: up = [1, 0], down = [[0], [1]]; x = [3, 4] → rms = sqrt(12.5)
        let g = GNorm { w: vec![1.0, 1.0], up: vec![1.0, 0.0], down: vec![0.0, 1.0] };
        let y = g.apply(&[3.0, 4.0], 0.0);
        let r = 12.5f32.sqrt();
        let (c0, c1) = (3.0 / r, 4.0 / r);
        let h = silu(c0);
        assert!((y[0] - c0 * 2.0 * 0.5).abs() < 1e-6 && (y[1] - c1 * 2.0 * sigmoid(h)).abs() < 1e-6, "{y:?}");
        let mut v = [3.0, 4.0];
        l2_norm(&mut v, 0.0);
        assert!((v[0] - 0.6).abs() < 1e-6 && (v[1] - 0.8).abs() < 1e-6);
    }

    #[test]
    fn neox_rope_rotates_the_first_dims() {
        let rope = Rope::new(10000.0, 1.0, 0.0, 4, 4096, 32.0, 1.0);
        let mut x = [1.0, 2.0, 0.0, 0.0, 7.0, 8.0];
        rope_neox(&rope, &mut x, 1);
        assert!((x[0] - 1f32.cos()).abs() < 1e-6 && (x[2] - 1f32.sin()).abs() < 1e-6);
        assert!((x[1] - 2.0 * 0.01f32.cos()).abs() < 1e-6 && (x[3] - 2.0 * 0.01f32.sin()).abs() < 1e-6);
        assert_eq!(x[4..], [7.0, 8.0]);
    }

    #[test]
    fn top_n_ties_to_the_lower_index() {
        assert_eq!(top_n(vec![(1.0, 0), (2.0, 1), (2.0, 2), (0.5, 3)], 2), [1, 2]);
        assert_eq!(top_n(vec![(1.0, 0), (1.0, 1), (1.0, 2)], 2), [0, 1]);
    }

    #[test]
    fn routing_normalises_then_scales() {
        let r = route_sigmoid(&[0.0, 0.0, 10.0], &[1.0, 0.0, 0.0], 2, true, 2.5);
        assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), [0, 2]);
        assert!((r[0].1 + r[1].1 - 2.5).abs() < 1e-6);
        assert!((Act::SwiGlu(10.0).of(20.0, 20.0) - crate::tensor::ops::swiglu_clamp(10.0, 10.0, 10.0)).abs() < 1e-6);
    }
}
