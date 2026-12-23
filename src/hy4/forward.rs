//! Hy4-flash forward, mirroring llama.cpp `src/models/hy-v4-flash.cpp` (trace names are its callback names, so
//! `--dump` output lines up with `llama-eval-callback`). Decode is one token at a time; prefill runs a chunk
//! of prompt tokens layer by layer, so a routed expert is read once for all the tokens that picked it.
//! ponytail: the attention scores and the Engram projection of a chunk still run on the CPU one position at a time;
//! a GPU kernel for the scores is the next step when prompt speed matters more.
use crate::engine::kv::{Kv, Parts, Sequence};
use super::Hy4Config;
use crate::deepseek::mat::{Mat, matvec_many, matvec_rows, vec_f32};
use crate::deepseek::ops::{Rope, hc_collapse, rms_norm, rms_norm_w};
use crate::engine::moe::{Act, Balance, Ffn, Moe, route_sigmoid};
use crate::gguf::Gguf;
use crate::ops::sigmoid;
use crate::weights::dot;
use anyhow::Result;
use rayon::prelude::*;

/// Epsilon of every Engram norm (FLT_EPSILON).
const ENGRAM_EPS: f32 = 1.1920929e-7;

#[derive(Clone)]
struct Hcw<'a> {
    f: Mat<'a>,
    base: Vec<f32>,
    scale: Vec<f32>,
}

struct Engram<'a> {
    gate: Vec<f32>,
    hc_scale: Vec<f32>,
    kv: Mat<'a>,
    kv_b: Vec<f32>,
    lookup_norm: Vec<f32>,
    pre_gamma: Vec<f32>,
}

enum FfnBlock<'a> {
    Dense(Ffn<'a>),
    /// The router and the shared expert read the full-width input, the routed experts the latent one of `down`.
    Moe { moe: Moe<'a>, down: Mat<'a>, up: Mat<'a> },
}

/// kpool indexer of a sparse layer: picks the groups of earlier positions the layer attends.
struct Indexer<'a> {
    k: Mat<'a>,
    k_norm: Vec<f32>,
    value: Mat<'a>,
    gate: Mat<'a>,
    /// [kpool][key width]
    ape: Vec<f32>,
    comp_norm: Vec<f32>,
    q_b: Mat<'a>,
    proj: Mat<'a>,
}

struct Layer<'a> {
    idx: Option<Indexer<'a>>,
    hc_attn: Hcw<'a>,
    hc_ffn: Hcw<'a>,
    attn_norm: Vec<f32>,
    q_a: Mat<'a>,
    q_a_norm: Vec<f32>,
    q_b: Mat<'a>,
    kv_a: Mat<'a>,
    kv_a_norm: Vec<f32>,
    /// Per-head [kv_rank x nope] and [val_len x kv_rank] (row groups, see `Mat::load_groups`).
    k_b: Mat<'a>,
    v_b: Mat<'a>,
    sinks: Vec<f32>,
    gate: Mat<'a>,
    out: Mat<'a>,
    post_attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    post_ffw_norm: Vec<f32>,
    ffn: FfnBlock<'a>,
    engram: Option<Engram<'a>>,
    rope: Rope,
    nh: usize,
    swa: bool,
}

#[derive(Clone)]
pub struct Hy4Model<'a> {
    pub cfg: Hy4Config,
    tok_embd: Mat<'a>,
    out_hc: Hcw<'a>,
    out_norm: Vec<f32>,
    out_w: Mat<'a>,
    engram_tab: Option<Mat<'a>>,
    layers: std::sync::Arc<Vec<Layer<'a>>>,
    /// Per layer: one row of kv_rank + n_rot floats per position (normed compressed KV, then the rotated key part).
    keys: Vec<Vec<f32>>,
    /// Per indexer layer: value|gate rows of the open group, and the pooled keys of the complete groups.
    idx_open: Vec<Vec<f32>>,
    idx_pools: Vec<Vec<f32>>,
    /// Share of a layer's VRAM-cache misses that the CPU computes while the GPU runs the rest (see `ffn`).
    balance: Balance,
    pub kv: Kv,
    pub trace: bool,
}

/// One head's softmax mix of the compressed value rows of `keys`, for the query parts `qa` (against the compressed row)
/// and `qp` (rotary). The sink only takes probability mass: it is in the denominator and has no value.
fn head_mix(keys: &[&[f32]], qa: &[f32], qp: &[f32], sink: f32, scale: f32, o: &mut [f32]) {
    let kr = qa.len();
    let mut sc: Vec<f32> = keys.iter().map(|k| (dot(&k[..kr], qa) + dot(&k[kr..], qp)) * scale).collect();
    let mx = sc.iter().cloned().fold(sink, f32::max);
    let mut z = (sink - mx).exp();
    for s in sc.iter_mut() {
        *s = (*s - mx).exp();
        z += *s;
    }
    for (s, k) in sc.iter().zip(keys) {
        let p = s / z;
        for (o, k) in o.iter_mut().zip(&k[..kr]) { *o += p * k; }
    }
}

/// The key rows position `pos` attends: the indexer's groups plus its own open group, or every row from `w0`.
fn key_rows<'k>(all: &'k [f32], sel: Option<&[usize]>, pos: usize, w0: usize, kp: usize, kw: usize) -> Vec<&'k [f32]> {
    match sel {
        Some(groups) => groups.iter().flat_map(|&g| g * kp..(g + 1) * kp).chain(pos / kp * kp..=pos).map(|t| &all[t * kw..(t + 1) * kw]).collect(),
        None => all.chunks_exact(kw).take(pos + 1).skip(w0).collect(),
    }
}

/// The shared key/value row of a position from its `kv_a` projection: normed compressed KV, then the rotated key part.
fn key_row(l: &Layer, kv: &[f32], pos: usize, kr: usize, eps: f32) -> Vec<f32> {
    let mut krow = vec![0f32; kv.len()];
    rms_norm_w(&kv[..kr], &l.kv_a_norm, eps, &mut krow[..kr]);
    krow[kr..].copy_from_slice(&kv[kr..]);
    l.rope.apply(&mut krow, pos, false);
    krow
}

/// llama.cpp `build_kpool_select` for one position: caches the position's indexer value and gate (`vg`), and returns
/// the complete groups of `kpool` earlier positions the layer keeps (None: all of them fit). The group of `pos` itself
/// is always attended. A group's pooled key is the gate-softmax mix of its members' values, rotated to its first
/// position. `qw` gives the position's unrotated indexer query and head weights; it is asked only for a selection.
#[allow(clippy::too_many_arguments)]
fn kpool_select(ix: &Indexer, rope: &Rope, cfg: &Hy4Config, open: &mut Vec<f32>, pools: &mut Vec<f32>, vg: &[f32], pos: usize, qw: impl FnOnce() -> (Vec<f32>, Vec<f32>)) -> Option<Vec<usize>> {
    let (n, kp) = (ix.k_norm.len(), cfg.kpool);
    open.extend_from_slice(vg);
    let sel = (pools.len() / n > cfg.idx_top).then(|| {
        let (mut q, w) = qw();
        for qh in q.chunks_exact_mut(n) { rope.apply(qh, pos, false); }
        // The reference scales the score by 1/sqrt(n * nh), which does not change the order.
        let mut score: Vec<(f32, usize)> = pools.par_chunks(n).enumerate()
            .map(|(p, pk)| (q.chunks_exact(n).zip(&w).map(|(qh, w)| w * dot(qh, pk).max(0.0)).sum(), p)).collect();
        score.select_nth_unstable_by(cfg.idx_top - 1, |a, b| b.0.total_cmp(&a.0));
        score[..cfg.idx_top].iter().map(|s| s.1).collect()
    });
    if open.len() == kp * 2 * n {
        let mut pk = vec![0f32; n];
        for (d, o) in pk.iter_mut().enumerate() {
            let lg: Vec<f32> = (0..kp).map(|m| open[m * 2 * n + n + d] + ix.ape[m * n + d]).collect();
            let mx = lg.iter().cloned().fold(f32::MIN, f32::max);
            let z: f32 = lg.iter().map(|l| (l - mx).exp()).sum();
            *o = (0..kp).map(|m| (lg[m] - mx).exp() / z * open[m * 2 * n + d]).sum();
        }
        let mut out = vec![0f32; n];
        rms_norm_w(&pk, &ix.comp_norm, cfg.eps, &mut out);
        rope.apply(&mut out, pos + 1 - kp, false);
        pools.extend(out);
        open.clear();
    }
    sel
}

impl crate::engine::slots::Forks for Hy4Model<'_> {
    fn fork(&self) -> Self { crate::engine::slots::copy(self) }
}

impl Sequence for Hy4Model<'_> {
    fn kv(&self) -> &Kv { &self.kv }
    fn kv_mut(&mut self) -> &mut Kv { &mut self.kv }
    fn holds(&mut self, p: &mut Parts) {
        for k in &mut self.keys { p.grows(k); }
        for o in &mut self.idx_open { p.rolls(o); }
        for k in &mut self.idx_pools { p.grows(k); }
    }
}

impl<'a> Hy4Model<'a> {
    pub fn new(g: &'a Gguf) -> Result<Self> {
        let cfg = Hy4Config::from_gguf(g)?;
        let hcw = |p: &str| -> Result<Hcw<'a>> {
            Ok(Hcw { f: Mat::load(g, &format!("{p}_fn.weight"))?, base: vec_f32(g, &format!("{p}_base.weight"))?, scale: vec_f32(g, &format!("{p}_scale.weight"))? })
        };
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let m = |n: &str| Mat::load(g, &format!("blk.{il}.{n}.weight"));
            let v = |n: &str| vec_f32(g, &format!("blk.{il}.{n}.weight"));
            let nh = cfg.n_head[il];
            let ffn = if il < cfg.n_dense {
                FfnBlock::Dense(Ffn::load(g, il, ["ffn_gate", "ffn_up", "ffn_down"])?)
            } else {
                FfnBlock::Moe { moe: Moe::load(g, il, cfg.n_expert)?, down: m("ffn_routed_down")?, up: m("ffn_routed_up")? }
            };
            let engram = if cfg.engram_index(il).is_some() {
                Some(Engram { gate: v("engram_gate")?, hc_scale: v("engram_hc_scale")?, kv: m("engram_kv")?, kv_b: v("engram_kv_b")?, lookup_norm: v("engram_lookup_norm")?, pre_gamma: v("engram_pre_gamma")? })
            } else {
                None
            };
            let base = if cfg.swa[il] { cfg.rope_base_swa } else { cfg.rope_base };
            let idx = if cfg.kpool > 0 && g.tensors.contains_key(&format!("blk.{il}.indexer.attn_k.weight")) {
                anyhow::ensure!(!cfg.swa[il], "layer {il}: a sliding-window layer cannot own an indexer");
                Some(Indexer { k: m("indexer.attn_k")?, k_norm: v("indexer.k_norm")?, value: m("indexer_compressor_value")?, gate: m("indexer_compressor_gate")?,
                    ape: v("indexer_compressor_ape")?, comp_norm: v("indexer_compressor_norm")?, q_b: m("indexer.attn_q_b")?, proj: m("indexer.proj")? })
            } else {
                None
            };
            layers.push(Layer {
                idx,
                hc_attn: hcw(&format!("blk.{il}.hc_attn"))?,
                hc_ffn: hcw(&format!("blk.{il}.hc_ffn"))?,
                attn_norm: v("attn_norm")?,
                q_a: m("attn_q_a")?,
                q_a_norm: v("attn_q_a_norm")?,
                q_b: m("attn_q_b")?,
                kv_a: m("attn_kv_a_mqa")?,
                kv_a_norm: v("attn_kv_a_norm")?,
                k_b: Mat::load_groups(g, &format!("blk.{il}.attn_k_b.weight"), nh)?,
                v_b: Mat::load_groups(g, &format!("blk.{il}.attn_v_b.weight"), nh)?,
                sinks: v("attn_sinks")?,
                gate: m("attn_gate")?,
                out: m("attn_output")?,
                post_attn_norm: v("post_attention_norm")?,
                ffn_norm: v("ffn_norm")?,
                post_ffw_norm: v("post_ffw_norm")?,
                ffn,
                engram,
                rope: Rope::new(base, 1.0, 0.0, cfg.n_rot, 0, 0.0, 0.0),
                nh,
                swa: cfg.swa[il],
            });
        }
        let out_w = Mat::load(g, "output.weight")?;
        let balance = Balance::new(g, "Hy4", true, cfg.n_layer, cfg.n_expert, layers.iter().enumerate().filter_map(|(il, l)| match &l.ffn { FfnBlock::Moe { moe, .. } => Some(moe.stack(il)), _ => None }));
        Ok(Hy4Model {
            tok_embd: Mat::host(g, "token_embd.weight")?,
            out_hc: hcw("output_hc")?,
            out_norm: vec_f32(g, "output_norm.weight")?,
            out_w,
            engram_tab: if cfg.engram.is_some() { Some(Mat::host(g, "per_layer_token_embd.weight")?) } else { None },
            keys: vec![vec![]; cfg.n_layer],
            idx_open: vec![vec![]; cfg.n_layer],
            idx_pools: vec![vec![]; cfg.n_layer],
            balance,
            layers: std::sync::Arc::new(layers),
            cfg,
            kv: Kv::default(),
            trace: crate::settings::get().trace,
        })
    }


    fn tr(&self, name: &str, il: i32, v: &[f32]) { crate::settings::record(name, il, v) }

    /// Hyper-connection mixes of the 4 streams: `w.f` on the RMS-normed flat state.
    fn hc_mixes(&self, x: &[f32], w: &Hcw) -> Vec<f32> {
        let mut flat = vec![0f32; x.len()];
        rms_norm(x, self.cfg.eps, &mut flat);
        let mut mixes = vec![0f32; w.f.rows];
        w.f.matvec(&flat, &mut mixes);
        mixes
    }

    /// Reduce weights of a sublayer or of the output head (`pre`).
    fn hc_pre(&self, mixes: &[f32], w: &Hcw) -> [f32; 4] {
        std::array::from_fn(|i| sigmoid(mixes[i] * w.scale[0] + w.base[i]) + self.cfg.hc_eps)
    }

    /// Reduced input of a sublayer and the per-stream gates its output is written back with.
    fn hc_in(&self, il: usize, x: &[f32], w: &Hcw, cur: &mut [f32]) -> [f32; 4] {
        self.hc_in_m(il, x, w, &self.hc_mixes(x, w), cur)
    }

    /// `hc_in` for every token of a prefill chunk, with the sublayer's input norm applied: (inputs, gates).
    fn hc_in_rows(&self, il: usize, xs: &[Vec<f32>], w: &Hcw, norm: &[f32]) -> (Vec<Vec<f32>>, Vec<[f32; 4]>) {
        let flats: Vec<Vec<f32>> = xs.iter().map(|x| {
            let mut f = vec![0f32; x.len()];
            rms_norm(x, self.cfg.eps, &mut f);
            f
        }).collect();
        let mixes = matvec_rows(&w.f, &flats.iter().map(|f| f.as_slice()).collect::<Vec<_>>());
        let mut cur = vec![0f32; norm.len()];
        xs.iter().zip(mixes.chunks_exact(w.f.rows)).map(|(x, m)| {
            let post = self.hc_in_m(il, x, w, m, &mut cur);
            let mut h = vec![0f32; norm.len()];
            rms_norm_w(&cur, norm, self.cfg.eps, &mut h);
            (h, post)
        }).unzip()
    }

    fn hc_in_m(&self, il: usize, x: &[f32], w: &Hcw, mixes: &[f32], cur: &mut [f32]) -> [f32; 4] {
        self.tr("hc_mixes", il as i32, mixes);
        let pre = self.hc_pre(mixes, w);
        self.tr("hc_pre", il as i32, &pre);
        let post: [f32; 4] = std::array::from_fn(|i| sigmoid(mixes[4 + i] * w.scale[1] + w.base[4 + i]) * self.cfg.hc_mag + self.cfg.hc_eps);
        self.tr("hc_post_gate", il as i32, &post);
        hc_collapse(x, &pre, cur);
        post
    }

    /// `attention` for the consecutive positions from `p0` of a prefill chunk: each projection is one GPU call for the
    /// whole chunk instead of one per position.
    fn attention_batch(&mut self, il: usize, curs: &[Vec<f32>], p0: usize) -> Vec<Vec<f32>> {
        let (cfg, l) = (&self.cfg, &self.layers[il]);
        let (nh, kl, kr, nr, eps, nt) = (l.nh, cfg.key_len, cfg.kv_rank, cfg.n_rot, cfg.eps, curs.len());
        let (nope, kw, nq) = (kl - nr, kr + nr, l.q_a.rows);
        let xs: Vec<&[f32]> = curs.iter().map(|c| c.as_slice()).collect();
        let rows = |m: &Mat, x: &[f32], w: usize| matvec_rows(m, &x.chunks_exact(w).collect::<Vec<_>>());
        let normed = |x: &[f32], w: &[f32]| -> Vec<f32> {
            let mut y = vec![0f32; x.len()];
            for (a, b) in x.chunks_exact(w.len()).zip(y.chunks_exact_mut(w.len())) { rms_norm_w(a, w, eps, b); }
            y
        };
        // A matrix of `nh` row groups applied to every token's [nh][w] input (a group reads the first `cols` of its
        // `w`), token-major: one call per head for a long chunk, one per token for a short one.
        let grouped = |m: &Mat<'a>, x: &[f32], w: usize| -> Vec<f32> {
            let gs: Vec<Mat> = (0..nh).map(|h| m.group(h, nh)).collect();
            if nt < nh { return x.chunks_exact(nh * w).flat_map(|xt| matvec_many(&gs, xt, w)).collect(); }
            let r = gs[0].rows;
            let mut y = vec![0f32; nt * nh * r];
            for (h, g) in gs.iter().enumerate() {
                let yh = matvec_rows(g, &x.chunks_exact(nh * w).map(|xt| &xt[h * w..][..g.cols]).collect::<Vec<_>>());
                for (t, yt) in yh.chunks_exact(r).enumerate() { y[(t * nh + h) * r..][..r].copy_from_slice(yt); }
            }
            y
        };
        let qr = normed(&matvec_rows(&l.q_a, &xs), &l.q_a_norm);
        let mut q = rows(&l.q_b, &qr, nq);
        for (t, qt) in q.chunks_exact_mut(nh * kl).enumerate() {
            for qh in qt.chunks_exact_mut(kl) { l.rope.apply(qh, p0 + t, false); }
        }
        for (t, kv) in matvec_rows(&l.kv_a, &xs).chunks_exact(kw).enumerate() {
            self.keys[il].extend(key_row(l, kv, p0 + t, kr, eps));
        }
        let sels: Vec<Option<Vec<usize>>> = match &l.idx {
            Some(ix) => {
                let (n, nw) = (ix.k_norm.len(), ix.proj.rows);
                let ik = normed(&matvec_rows(&ix.k, &xs), &ix.k_norm);
                let (v, g) = (rows(&ix.value, &ik, n), rows(&ix.gate, &ik, n));
                // The query side is needed only once more than `idx_top` groups are complete.
                let ask = self.idx_pools[il].len() / n + nt / cfg.kpool + 1 > cfg.idx_top;
                let (iq, iw) = if ask { (rows(&ix.q_b, &qr, nq), matvec_rows(&ix.proj, &xs)) } else { (vec![], vec![]) };
                (0..nt).map(|t| {
                    let vg = [&v[t * n..(t + 1) * n], &g[t * n..(t + 1) * n]].concat();
                    kpool_select(ix, &l.rope, cfg, &mut self.idx_open[il], &mut self.idx_pools[il], &vg, p0 + t,
                        || (iq[t * nw * n..(t + 1) * nw * n].to_vec(), iw[t * nw..(t + 1) * nw].to_vec()))
                }).collect()
            }
            None => vec![None; nt],
        };
        let qn = grouped(&l.k_b, &q, kl);
        let (scale, all) = (1.0 / (kl as f32).sqrt(), &self.keys[il]);
        let keys: Vec<Vec<&[f32]>> = (0..nt).map(|t| {
            let w0 = if l.swa { (p0 + t + 1).saturating_sub(cfg.n_swa) } else { 0 };
            key_rows(all, sels[t].as_deref(), p0 + t, w0, cfg.kpool, kw)
        }).collect();
        let mut att = vec![0f32; nt * nh * kr];
        att.par_chunks_mut(kr).enumerate().for_each(|(i, o)| {
            head_mix(&keys[i / nh], &qn[i * kr..(i + 1) * kr], &q[i * kl + nope..(i + 1) * kl], l.sinks[i % nh], scale, o);
        });
        let mut a = grouped(&l.v_b, &att, kr);
        for (a, g) in a.iter_mut().zip(&matvec_rows(&l.gate, &xs)) { *a *= sigmoid(*g); }
        let o = rows(&l.out, &a, a.len() / nt);
        normed(&o, &l.post_attn_norm).chunks_exact(l.out.rows).map(|r| r.to_vec()).collect()
    }

    fn engram(&self, il: usize, e: usize, pos: usize, x: &mut [f32]) {
        let (en, l, tab) = (self.cfg.engram.as_ref().unwrap(), self.layers[il].engram.as_ref().unwrap(), self.engram_tab.as_ref().unwrap());
        let n = self.cfg.n_embd;
        let cid = |t: u32| -> i64 { en.token_map.get(t as usize).map_or(-1, |&c| c as i64) };
        let c0 = cid(self.kv.toks[pos]);
        // A token without a compressed id gets no Engram signal at all.
        if c0 >= 0 {
            let (ng, nh, hd) = (en.ngram, en.heads_per_ngram, en.head_dim);
            let ncol = (ng - 1) * nh;
            // Context tokens before the sequence start or without a compressed id read as the pad id.
            let mut toks = vec![en.token_map[en.pad_id] as u64; ng];
            toks[0] = c0 as u64;
            for s in 1..ng.min(pos + 1) {
                let c = cid(self.kv.toks[pos - s]);
                if c >= 0 { toks[s] = c as u64; }
            }
            let mult = &en.multipliers[e * ng..];
            let mut rolling = toks[0].wrapping_mul(mult[0]);
            let mut rows = vec![0f32; ncol * hd];
            for o in 1..ng {
                rolling ^= toks[o].wrapping_mul(mult[o]);
                for h in 0..nh {
                    let col = (o - 1) * nh + h;
                    let id = rolling % en.primes[e * ncol + col] + en.offsets[e * ncol + col];
                    tab.row_into(id as usize, &mut rows[col * hd..(col + 1) * hd]);
                }
            }
            self.tr("engram_rows", il as i32, &rows);
            let mut r = vec![0f32; ncol * hd];
            for c in 0..ncol {
                let s = c * hd..(c + 1) * hd;
                rms_norm_w(&rows[s.clone()], &l.lookup_norm[s.clone()], ENGRAM_EPS, &mut r[s]);
            }
            self.tr("engram_rows_normed", il as i32, &r);
            // 4 keys (one per stream) then the value.
            let mut kv = vec![0f32; l.kv.rows];
            l.kv.matvec(&r, &mut kv);
            for (a, b) in kv.iter_mut().zip(&l.kv_b) { *a += b; }
            self.tr("engram_kv", il as i32, &kv);
            let mut signal = vec![0f32; n];
            rms_norm_w(&kv[4 * n..], &l.pre_gamma, ENGRAM_EPS, &mut signal);
            let (mut xn, mut kn) = (vec![0f32; n], vec![0f32; n]);
            for s in 0..4 {
                rms_norm(&x[s * n..(s + 1) * n], ENGRAM_EPS, &mut xn);
                rms_norm(&kv[s * n..(s + 1) * n], ENGRAM_EPS, &mut kn);
                let d = (0..n).map(|j| xn[j] * kn[j] * l.gate[s * n + j]).sum::<f32>() / (n as f32).sqrt();
                let gate = sigmoid(d.signum() * d.abs().max(1e-6).sqrt());
                for j in 0..n { x[s * n + j] += signal[j] * (gate + l.hc_scale[s * n + j]); }
            }
        }
        self.tr("engram_out", il as i32, x);
    }

    fn attention(&mut self, il: usize, cur: &[f32], pos: usize) -> Vec<f32> {
        let (cfg, l) = (&self.cfg, &self.layers[il]);
        let (nh, kl, kr, nr, eps) = (l.nh, cfg.key_len, cfg.kv_rank, cfg.n_rot, cfg.eps);
        let (nope, kw) = (kl - nr, kr + nr);
        // The three projections of the normed input share one GPU round trip.
        let y = matvec_many(&[l.q_a, l.kv_a, l.gate], cur, 0);
        let (qa, rest) = y.split_at(l.q_a.rows);
        let (kv, gate) = rest.split_at(kw);
        let mut qr = vec![0f32; qa.len()];
        rms_norm_w(qa, &l.q_a_norm, eps, &mut qr);
        self.tr("q_resid", il as i32, &qr);
        // Per head: `nope` no-position dims, then `nr` rotary dims.
        let mut q = vec![0f32; nh * kl];
        l.q_b.matvec(&qr, &mut q);
        for qh in q.chunks_exact_mut(kl) { l.rope.apply(qh, pos, false); }
        // One shared key/value row per position: normed compressed KV, then the rotated key part.
        let krow = key_row(l, kv, pos, kr, eps);
        self.tr("kv_cmpr", il as i32, &krow[..kr]);
        self.tr("k_pe", il as i32, &krow[kr..]);
        self.keys[il].extend_from_slice(&krow);
        // Absorb k_b into the query, so scores are taken against the compressed row directly.
        let kb: Vec<Mat> = (0..nh).map(|h| l.k_b.group(h, nh)).collect();
        let qn = matvec_many(&kb, &q, kl);
        let w0 = if l.swa { (pos + 1).saturating_sub(cfg.n_swa) } else { 0 };
        let sel = l.idx.as_ref().and_then(|ix| {
            let n = ix.k_norm.len();
            let (mut k, mut ik) = (vec![0f32; n], vec![0f32; n]);
            ix.k.matvec(cur, &mut k);
            rms_norm_w(&k, &ix.k_norm, eps, &mut ik);
            let vg = matvec_many(&[ix.value, ix.gate], &ik, 0);
            kpool_select(ix, &l.rope, cfg, &mut self.idx_open[il], &mut self.idx_pools[il], &vg, pos, || {
                let (mut q, mut w) = (vec![0f32; ix.q_b.rows], vec![0f32; ix.proj.rows]);
                ix.q_b.matvec(&qr, &mut q);
                ix.proj.matvec(cur, &mut w);
                (q, w)
            })
        });
        if let Some(groups) = &sel { self.tr("indexer_sel", il as i32, &groups.iter().map(|&g| g as f32).collect::<Vec<_>>()); }
        let keys = key_rows(&self.keys[il], sel.as_deref(), pos, w0, cfg.kpool, kw);
        let scale = 1.0 / (kl as f32).sqrt();
        let mut att = vec![0f32; nh * kr];
        att.par_chunks_mut(kr).enumerate().for_each(|(h, o)| {
            head_mix(&keys, &qn[h * kr..(h + 1) * kr], &q[h * kl + nope..(h + 1) * kl], l.sinks[h], scale, o);
        });
        let vb: Vec<Mat> = (0..nh).map(|h| l.v_b.group(h, nh)).collect();
        let mut a = matvec_many(&vb, &att, kr);
        self.tr("attn_kqv", il as i32, &a);
        for (a, g) in a.iter_mut().zip(gate) { *a *= sigmoid(*g); }
        self.tr("attn_gated", il as i32, &a);
        let mut o = vec![0f32; l.out.rows];
        l.out.matvec(&a, &mut o);
        let mut out = vec![0f32; o.len()];
        rms_norm_w(&o, &l.post_attn_norm, eps, &mut out);
        self.tr("attn_out", il as i32, &out);
        out
    }

    /// The feed-forward block on each row of `curs`: [t][n_embd].
    fn ffn(&self, il: usize, curs: &[Vec<f32>]) -> Vec<f32> {
        let (cfg, plain) = (&self.cfg, Act::SwiGlu(0.0));
        let xs: Vec<&[f32]> = curs.iter().map(Vec::as_slice).collect();
        let (moe, down, up) = match &self.layers[il].ffn {
            FfnBlock::Dense(f) => return f.run(&xs, plain),
            FfnBlock::Moe { moe, down, up } => (moe, down, up),
        };
        let shared = moe.shared.as_ref().expect("Hy4 has a shared expert");
        let ms = [moe.router, *down, shared.gate, shared.up];
        // One round trip for a decode step; [matrix][t][rows].
        let y: Vec<Vec<f32>> = if let [x] = xs[..] {
            let (y, mut at) = (matvec_many(&ms, x, 0), 0);
            ms.iter().map(|m| { at += m.rows; y[at - m.rows..at].to_vec() }).collect()
        } else { ms.iter().map(|m| matvec_rows(m, &xs)).collect() };
        let tr = |name: &str, v: &[f32]| if xs.len() == 1 { self.tr(name, il as i32, v) };
        tr("ffn_moe_logits", &y[0]);
        let picks: Vec<_> = y[0].chunks_exact(cfg.n_expert).map(|l| route_sigmoid(l, &moe.bias, cfg.n_used, cfg.exp_norm, cfg.exp_scale)).collect();
        let latent: Vec<&[f32]> = y[1].chunks_exact(down.rows).collect();
        let (mix, _) = moe.experts.run(il, &self.balance, &picks, &latent, Act::SwiGlu(cfg.clamp_exp[il]), None);
        tr("ffn_moe_out", &mix);
        let mut out = matvec_rows(up, &mix.chunks_exact(up.cols).collect::<Vec<_>>());
        tr("ffn_moe_up", &out);
        let sh = shared.down_of(&y[2], &y[3], plain);
        tr("ffn_shexp", &sh);
        for (a, b) in out.iter_mut().zip(&sh) { *a += b; }
        out
    }

    /// Layer-major pass over a chunk of prompt tokens (no logits).
    fn prefill_chunk(&mut self, toks: &[u32]) {
        let t0 = std::time::Instant::now();
        let n = self.cfg.n_embd;
        let p0 = self.kv.toks.len();
        self.kv.toks.extend_from_slice(toks);
        let mut xs: Vec<Vec<f32>> = toks.iter().map(|&t| {
            let mut emb = vec![0f32; n];
            self.tok_embd.row_into(t as usize, &mut emb);
            emb.repeat(4)
        }).collect();
        let mut cur = vec![0f32; n];
        let add = |x: &mut [f32], y: &[f32], post: &[f32; 4]| {
            for s in 0..4 {
                for j in 0..n { x[s * n + j] += y[j] * post[s]; }
            }
        };
        let (mut t_attn, mut t_ffn) = (0f64, 0f64);
        for il in 0..self.cfg.n_layer {
            let t = std::time::Instant::now();
            if let Some(e) = self.cfg.engram_index(il) {
                for (i, x) in xs.iter_mut().enumerate() { self.engram(il, e, p0 + i, x); }
            }
            let (hs, posts) = self.hc_in_rows(il, &xs, &self.layers[il].hc_attn, &self.layers[il].attn_norm);
            for ((x, post), y) in xs.iter_mut().zip(&posts).zip(self.attention_batch(il, &hs, p0)) { add(x, &y, post); }
            t_attn += t.elapsed().as_secs_f64();
            let t = std::time::Instant::now();
            let (hs, posts) = self.hc_in_rows(il, &xs, &self.layers[il].hc_ffn, &self.layers[il].ffn_norm);
            for ((x, post), f) in xs.iter_mut().zip(&posts).zip(self.ffn(il, &hs).chunks_exact(n)) {
                rms_norm_w(f, &self.layers[il].post_ffw_norm, self.cfg.eps, &mut cur);
                add(x, &cur, post);
            }
            t_ffn += t.elapsed().as_secs_f64();
        }
        if crate::settings::profile() {
            eprintln!("PROF chunk of {} at {p0}: {:.0} ms (attn {:.0}, ffn {:.0}), {}",
                toks.len(), t0.elapsed().as_secs_f64() * 1e3, t_attn * 1e3, t_ffn * 1e3, self.balance);
        }
    }

    pub fn step(&mut self, tok: u32) -> Vec<f32> {
        self.step_opt(tok, true)
    }

    /// Reads `toks`; the logits of the last one.
    pub fn prefill(&mut self, toks: &[u32]) -> Vec<f32> {
        crate::engine::in_chunks(self, toks, 1024, |m, c, last| match c {
            [t] => m.step_opt(*t, last),
            _ => { m.prefill_chunk(c); vec![] }
        })
    }

    fn step_opt(&mut self, tok: u32, want: bool) -> Vec<f32> {
        let t0 = std::time::Instant::now();
        let n = self.cfg.n_embd;
        let pos = self.kv.toks.len();
        self.kv.toks.push(tok);
        let mut emb = vec![0f32; n];
        self.tok_embd.row_into(tok as usize, &mut emb);
        let mut x = emb.repeat(4);
        self.tr("hc_init", -1, &x);
        let (mut cur, mut h) = (vec![0f32; n], vec![0f32; n]);
        let (mut t_attn, mut t_ffn) = (0f64, 0f64);
        for il in 0..self.cfg.n_layer {
            if let Some(e) = self.cfg.engram_index(il) { self.engram(il, e, pos, &mut x); }
            let t = std::time::Instant::now();
            let post = self.hc_in(il, &x, &self.layers[il].hc_attn, &mut cur);
            rms_norm_w(&cur, &self.layers[il].attn_norm, self.cfg.eps, &mut h);
            self.tr("attn_norm", il as i32, &h);
            let att = self.attention(il, &h, pos);
            for s in 0..4 {
                for j in 0..n { x[s * n + j] += att[j] * post[s]; }
            }
            self.tr("hc_attn_out", il as i32, &x);
            t_attn += t.elapsed().as_secs_f64();
            let t = std::time::Instant::now();
            let post = self.hc_in(il, &x, &self.layers[il].hc_ffn, &mut cur);
            rms_norm_w(&cur, &self.layers[il].ffn_norm, self.cfg.eps, &mut h);
            self.tr("ffn_norm", il as i32, &h);
            let f = self.ffn(il, std::slice::from_ref(&h));
            rms_norm_w(&f, &self.layers[il].post_ffw_norm, self.cfg.eps, &mut cur);
            self.tr("ffn_out", il as i32, &cur);
            for s in 0..4 {
                for j in 0..n { x[s * n + j] += cur[j] * post[s]; }
            }
            self.tr("l_out", il as i32, &x);
            t_ffn += t.elapsed().as_secs_f64();
        }
        let mut logits = vec![];
        if want {
            let mixes = self.hc_mixes(&x, &self.out_hc);
            self.tr("hc_head_mixes", -1, &mixes);
            let pre = self.hc_pre(&mixes, &self.out_hc);
            self.tr("hc_head_pre", -1, &pre);
            hc_collapse(&x, &pre, &mut cur);
            self.tr("hc_head", -1, &cur);
            rms_norm_w(&cur, &self.out_norm, self.cfg.eps, &mut h);
            self.tr("result_norm", -1, &h);
            logits = vec![0f32; self.out_w.rows];
            self.out_w.matvec(&h, &mut logits);
        }
        if crate::settings::profile() {
            eprintln!("PROF pos {pos}: {:.0} ms (attn {:.0}, ffn {:.0}), {}",
                t0.elapsed().as_secs_f64() * 1e3, t_attn * 1e3, t_ffn * 1e3, self.balance);
        }
        logits
    }
}
