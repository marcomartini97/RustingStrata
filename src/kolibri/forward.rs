//! Kolibri 1.1 forward, mirroring llama.cpp `src/models/kolibri1.cpp` (trace names are its callback names, so
//! `--dump` output lines up with `llama-eval-callback`). Decode is one token at a time; prefill runs a chunk
//! of prompt tokens layer by layer, so a routed expert is read once for all the tokens that picked it.
//! ponytail: attention scores and the indexer run on the CPU; a GPU kernel is the next step for prompt speed.
use crate::engine::kv::{Kv, Parts, Sequence};
use super::{KolibriConfig, N_RECENT, N_SINK};
use crate::deepseek::mat::{Mat, matvec_many, matvec_rows, vec_f32};
use crate::deepseek::ops::rms_norm_w;
use crate::gguf::Gguf;
use crate::engine::moe::{Act, Balance, Block};
use crate::ops::{sigmoid, top_n};
use crate::inkling2::forward::{dot_h, dots_h, mix_h};
use anyhow::Result;
use half::f16;
use half::slice::HalfFloatSliceExt;
use rayon::prelude::*;

struct Layer<'a> {
    attn_norm: Vec<f32>,
    q: Mat<'a>,
    q_norm: Vec<f32>,
    /// K and V projections and the K norm; None on a layer that reads the K/V of another layer.
    kv: Option<(Mat<'a>, Mat<'a>, Vec<f32>)>,
    out: Mat<'a>,
    post_attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    post_ffw_norm: Vec<f32>,
    ffn: Block<'a>,
}

#[derive(Clone)]
pub struct KolibriModel<'a> {
    pub cfg: KolibriConfig,
    tok_embd: Mat<'a>,
    out_norm: Vec<f32>,
    out_w: Mat<'a>,
    layers: std::sync::Arc<Vec<Layer<'a>>>,
    /// Per layer with its own K/V and per K/V head: one f16 row of `head_dim` per position from `first[il]` on, as
    /// llama.cpp keeps them. Sliding layers: K rotated; sparse layers: K and V rounded to NVFP4.
    k: Vec<Vec<Vec<f16>>>,
    v: Vec<Vec<Vec<f16>>>,
    /// Position of row 0 (a sliding layer drops the rows no later query sees).
    first: Vec<usize>,
    /// Per sparse layer with its own K/V: the rounded mean routing key of each complete block of positions.
    blocks: Vec<Vec<f32>>,
    /// Share of a layer's VRAM-cache misses that the CPU computes while the GPU runs the rest (see `ffn`).
    balance: Balance,
    pub kv: Kv,
    pub trace: bool,
}

/// The E4M3 value nearest to `x` > 0 (ties to even), as ggml encodes and decodes the NVFP4 block scale.
fn e4m3(x: f32) -> f32 {
    if x >= 448.0 { return 448.0; }
    if x < 0.015625 { return (x * 512.0).round_ties_even() / 512.0; }
    let b = x.to_bits();
    let frac = f32::from_bits((b & 0x7f_ffff) | 0x3f80_0000) - 1.0;
    ((1.0 + (frac * 8.0).round_ties_even() / 8.0) * 2f32.powi((b >> 23) as i32 - 127)).min(448.0)
}

/// Nearest E2M1 value, ties to even, saturated at 6.
fn e2m1(x: f32) -> f32 {
    let a = x.abs();
    let r: f32 = if a <= 0.25 { 0.0 } else if a < 0.75 { 0.5 } else if a <= 1.25 { 1.0 } else if a < 1.75 { 1.5 }
        else if a <= 2.5 { 2.0 } else if a < 3.5 { 3.0 } else if a <= 5.0 { 4.0 } else { 6.0 };
    r.copysign(x)
}

/// ggml `round_nvfp4`: every block of 16 values becomes E2M1 values times one E4M3 scale.
pub(crate) fn round_nvfp4(x: &mut [f32]) {
    for g in x.chunks_exact_mut(16) {
        let amax = g.iter().fold(0f32, |m, v| m.max(v.abs()));
        let scale = e4m3((amax / 6.0).max(0.001953125));
        for v in g { *v = e2m1(*v / scale) * scale; }
    }
}

/// (cos, sin) of a position's rotations, with ggml's running product for the angle.
fn rope_tab(pos: usize, n: usize, base: f32) -> Vec<(f32, f32)> {
    let scale = base.powf(-2.0 / n as f32);
    let mut theta = pos as f32;
    (0..n / 2).map(|_| {
        let cs = (theta.cos(), theta.sin());
        theta *= scale;
        cs
    }).collect()
}

/// NeoX RoPE of one head: dimension i pairs with i + n/2.
fn rope(x: &mut [f32], tab: &[(f32, f32)]) {
    let h = tab.len();
    for (i, &(c, s)) in tab.iter().enumerate() {
        let (a, b) = (x[i], x[i + h]);
        x[i] = a * c - b * s;
        x[i + h] = a * s + b * c;
    }
}

/// The routed experts of one token, best first: the bias only picks, the weight is the sigmoid of the logit.
fn route(logits: &[f32], bias: &[f32], n_used: usize) -> Vec<(usize, f32)> {
    let mut sel: Vec<usize> = (0..logits.len()).collect();
    sel.sort_by(|&a, &b| (logits[b] + bias[b]).total_cmp(&(logits[a] + bias[a])).then(a.cmp(&b)));
    sel.truncate(n_used);
    sel.into_iter().map(|e| (e, sigmoid(logits[e]))).collect()
}

/// The positions a sparse query at `pos` attends, ascending, or None for all of them. `score` rates a position's
/// routing key and `block_score` a block's mean key. A query attends its first `N_SINK` and last `N_RECENT`
/// positions and the `top_k` best of the candidates between them. On an indexer layer the candidates of a long
/// context are narrowed to the `pool_blocks` best complete blocks first; `pool` carries them to the sparse layers
/// that follow (None: every candidate).
fn select(cfg: &KolibriConfig, indexer: bool, pos: usize, pool: &mut Option<Vec<u32>>, score: impl Fn(u32) -> f32 + Sync, block_score: impl Fn(u32) -> f32 + Sync) -> Option<Vec<u32>> {
    if pos < N_SINK + N_RECENT + cfg.top_k { return None; }
    let last = (pos - N_RECENT) as u32;
    if indexer {
        let live = (pos + 1) / cfg.block;
        *pool = (live > cfg.pool_blocks).then(|| {
            let mut b = top_n((0..live as u32).into_par_iter().map(|j| (block_score(j), j)).collect(), cfg.pool_blocks);
            b.sort_unstable();
            b.into_iter().flat_map(|j| j * cfg.block as u32..(j + 1) * cfg.block as u32).filter(|&p| p >= N_SINK as u32 && p <= last).collect()
        });
    }
    let scored: Vec<(f32, u32)> = match pool {
        Some(p) if p.len() <= cfg.top_k => p.iter().map(|&c| (0.0, c)).collect(),
        Some(p) => p.par_iter().map(|&c| (score(c), c)).collect(),
        None => (N_SINK as u32..=last).into_par_iter().map(|c| (score(c), c)).collect(),
    };
    let mut picks = top_n(scored, cfg.top_k);
    picks.sort_unstable();
    Some((0..N_SINK as u32).chain(picks).chain(last + 1..=pos as u32).collect())
}

/// Softmax attention of `n` query heads `q` over the f16 key rows `k` with values `v`, into `o` (zeroed).
fn head_group(q: &[f32], k: &[f16], v: &[f16], hd: usize, scale: f32, o: &mut [f32]) {
    let (nk, n) = (k.len() / hd, q.len() / hd);
    let mut p = vec![0f32; n * nk];
    dots_h(&mut p, scale, k, q, nk);
    for p in p.chunks_exact_mut(nk) {
        let mx = p.iter().cloned().fold(f32::MIN, f32::max);
        let mut z = 0f32;
        for s in p.iter_mut() {
            *s = (*s - mx).exp();
            z += *s;
        }
        for s in p.iter_mut() { *s /= z; }
    }
    mix_h(o, &p, v, nk);
}

impl crate::engine::slots::Forks for KolibriModel<'_> {
    fn fork(&self) -> Self { crate::engine::slots::copy(self) }
}

impl Sequence for KolibriModel<'_> {
    fn kv(&self) -> &Kv { &self.kv }
    fn kv_mut(&mut self) -> &mut Kv { &mut self.kv }
    fn holds(&mut self, p: &mut Parts) {
        let (hd, keep) = (self.cfg.head_dim, self.cfg.n_swa);
        for il in 0..self.k.len() {
            if self.cfg.swa[il] { p.window(&mut self.first[il], keep, hd, self.k[il].iter_mut().chain(&mut self.v[il])); }
            else { p.grows_each(&mut self.k[il]); p.grows_each(&mut self.v[il]); }
            p.grows(&mut self.blocks[il]);
        }
    }
}

impl<'a> KolibriModel<'a> {
    pub fn new(g: &'a Gguf) -> Result<Self> {
        let cfg = KolibriConfig::from_gguf(g)?;
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let m = |n: &str| Mat::load(g, &format!("blk.{il}.{n}.weight"));
            let v = |n: &str| vec_f32(g, &format!("blk.{il}.{n}.weight"));
            let ffn = Block::load(g, il, il < cfg.n_dense, cfg.n_expert)?;
            layers.push(Layer {
                attn_norm: v("attn_norm")?,
                q: m("attn_q")?,
                q_norm: v("attn_q_norm")?,
                kv: if cfg.kv_src[il] == il { Some((m("attn_k")?, m("attn_v")?, v("attn_k_norm")?)) } else { None },
                out: m("attn_output")?,
                post_attn_norm: v("post_attention_norm")?,
                ffn_norm: v("ffn_norm")?,
                post_ffw_norm: v("post_ffw_norm")?,
                ffn,
            });
        }
        let per_head = vec![vec![vec![]; cfg.n_head_kv]; cfg.n_layer];
        let out_w = Mat::load(g, "output.weight")?;
        let balance = Balance::new(g, "Kolibri", true, cfg.n_layer, cfg.n_expert, layers.iter().enumerate().filter_map(|(il, l)| l.ffn.stack(il)));
        Ok(KolibriModel {
            tok_embd: Mat::host(g, "token_embd.weight")?,
            out_norm: vec_f32(g, "output_norm.weight")?,
            out_w,
            k: per_head.clone(),
            v: per_head,
            first: vec![0; cfg.n_layer],
            blocks: vec![vec![]; cfg.n_layer],
            balance,
            layers: std::sync::Arc::new(layers),
            cfg,
            kv: Kv::default(),
            trace: crate::settings::get().trace,
        })
    }


    fn tr(&self, name: &str, il: i32, v: &[f32]) { crate::settings::record(name, il, v) }

    /// Attention output (before its norm) of the consecutive positions from `p0`. `pools` holds each position's key
    /// pool from the last indexer layer.
    fn attention(&mut self, il: usize, curs: &[Vec<f32>], p0: usize, pools: &mut [Option<Vec<u32>>]) -> Vec<f32> {
        let cfg = &self.cfg;
        let l = &self.layers[il];
        let (nh, nkv, hd, eps, nt, swa, src) = (cfg.n_head, cfg.n_head_kv, cfg.head_dim, cfg.eps, curs.len(), cfg.swa[il], cfg.kv_src[il]);
        let xs: Vec<&[f32]> = curs.iter().map(|c| c.as_slice()).collect();
        // One token: the projections share a GPU round trip.
        let mats: Vec<Mat> = std::iter::once(l.q).chain(l.kv.iter().flat_map(|kv| [kv.0, kv.1])).collect();
        let mut proj: Vec<Vec<f32>> = if nt == 1 {
            let y = matvec_many(&mats, xs[0], 0);
            let mut at = 0;
            mats.iter().map(|m| { at += m.rows; y[at - m.rows..at].to_vec() }).collect()
        } else {
            mats.iter().map(|m| matvec_rows(m, &xs)).collect()
        };
        let tabs: Vec<Vec<(f32, f32)>> = if swa { (0..nt).map(|t| rope_tab(p0 + t, hd, cfg.rope_base)).collect() } else { vec![] };
        let mut q = std::mem::take(&mut proj[0]);
        let norm_heads = |x: &mut [f32], w: &[f32], per_tok: usize| {
            let mut y = vec![0f32; hd];
            for (i, h) in x.chunks_exact_mut(hd).enumerate() {
                rms_norm_w(h, w, eps, &mut y);
                h.copy_from_slice(&y);
                if swa { rope(h, &tabs[i / per_tok]); }
            }
        };
        if let Some((_, _, k_norm)) = &l.kv {
            let (mut k, mut v) = (std::mem::take(&mut proj[1]), std::mem::take(&mut proj[2]));
            norm_heads(&mut k, k_norm, nkv);
            if nt == 1 { self.tr(if swa { "Kcur_rope" } else { "Kcur_normed" }, il as i32, &k); }
            if !swa {
                round_nvfp4(&mut k);
                round_nvfp4(&mut v);
                if nt == 1 {
                    self.tr("Kcur_nvfp4", il as i32, &k);
                    self.tr("Vcur_nvfp4", il as i32, &v);
                }
            }
            for (rows, store) in [(&k, &mut self.k[il]), (&v, &mut self.v[il])] {
                for (i, h) in rows.chunks_exact(hd).enumerate() { store[i % nkv].extend(h.iter().map(|&x| f16::from_f32(x))); }
            }
            if !swa {
                // The mean routing key of every block that is complete now, summed member by member as ggml does.
                let (k0, bs) = (&self.k[il][0], cfg.block);
                for j in self.blocks[il].len() / hd..k0.len() / hd / bs {
                    let mut mean = vec![0f32; hd];
                    for row in k0[j * bs * hd..(j + 1) * bs * hd].chunks_exact(hd) {
                        for (m, x) in mean.iter_mut().zip(row) { *m += x.to_f32(); }
                    }
                    for m in &mut mean { *m *= 1.0 / bs as f32; }
                    round_nvfp4(&mut mean);
                    self.blocks[il].extend(mean);
                }
            }
        }
        norm_heads(&mut q, &l.q_norm, nh);
        if nt == 1 { self.tr(if swa { "Qcur_rope" } else { "Qcur_normed" }, il as i32, &q); }
        let (ks, vs, first, blocks) = (&self.k[src], &self.v[src], self.first[src], &self.blocks[src]);
        let (per, scale) = (nh / nkv, 1.0 / (hd as f32).sqrt());
        // Sparse layers: the keys each query attends (None: all of them).
        let sels: Vec<Option<Vec<u32>>> = if swa { vec![None; nt] } else {
            let w = 1.0 / (per as f32 * (hd as f32).sqrt());
            pools.par_iter_mut().enumerate().map(|(t, pool)| {
                let rated = |key: &[f16], qr: &Vec<f32>| qr.chunks_exact(hd).map(|qh| dot_h(key, qh).max(0.0) * w).sum::<f32>();
                let route_q = || { let mut r = q[t * nh * hd..][..per * hd].to_vec(); round_nvfp4(&mut r); r };
                // Made only when the context is longer than the keys a query attends.
                let r = std::sync::OnceLock::new();
                select(cfg, cfg.indexer[il], p0 + t, pool,
                    |c| rated(&ks[0][c as usize * hd..][..hd], r.get_or_init(route_q)),
                    |j| { let key: Vec<f16> = blocks[j as usize * hd..][..hd].iter().map(|&x| f16::from_f32(x)).collect(); rated(&key, r.get_or_init(route_q)) })
            }).collect()
        };
        if nt == 1 && let Some(s) = &sels[0] { self.tr("kq_sel", il as i32, &s.iter().map(|&p| p as f32).collect::<Vec<_>>()); }
        // A chunk whose queries all see a run of consecutive keys (a sliding layer, or a sparse one before it selects) runs on the GPU.
        let gpu = nt > 4;
        // Rows `from..` of a K or V store as the GPU cache: the K/V heads of a position side by side.
        let rows = |hs: &Vec<Vec<f16>>, from: usize| -> Vec<u16> {
            let mut o = Vec::with_capacity((p0 + nt - from) * nkv * hd);
            for r in from - first..p0 + nt - first {
                for h in hs { o.extend_from_slice(h[r * hd..(r + 1) * hd].reinterpret_cast()); }
            }
            o
        };
        if gpu && sels.iter().all(|s| s.is_none()) {
            let from = if swa { (p0 + 1).saturating_sub(cfg.n_swa).max(first) } else { 0 };
            if let Some(att) = crate::deepseek::mat::attn_rows(crate::deepseek::mat::card(&l.out), &q, &rows(ks, from), &rows(vs, from), p0 - from, nt, nh, nkv, hd, if swa { cfg.n_swa } else { 0 }) {
                return matvec_rows(&l.out, &att.chunks_exact(nh * hd).collect::<Vec<_>>());
            }
        }
        // A sparse chunk with selections: each query brings its list of keys (all the earlier ones when it has none).
        if gpu && !swa {
            let ns = sels.iter().enumerate().map(|(t, s)| s.as_ref().map_or(p0 + t + 1, |s| s.len())).max().unwrap();
            let mut idx = vec![0u32; nt * ns];
            let cnt: Vec<i32> = sels.iter().zip(idx.chunks_exact_mut(ns)).enumerate().map(|(t, (s, row))| match s {
                Some(s) => { row[..s.len()].copy_from_slice(s); s.len() as i32 }
                None => { for (i, x) in row[..p0 + t + 1].iter_mut().enumerate() { *x = i as u32; } (p0 + t + 1) as i32 }
            }).collect();
            if let Some(att) = crate::deepseek::mat::attn_sel(crate::deepseek::mat::card(&l.out), &q, &rows(ks, first), &rows(vs, first), &idx, &cnt, nt, nh, nkv, hd) {
                return matvec_rows(&l.out, &att.chunks_exact(nh * hd).collect::<Vec<_>>());
            }
        }
        // One task per token and K/V head; the query heads of a K/V head go three at a time (`dots_h`).
        let group = if per % 3 == 0 { 3 } else { 1 };
        let mut att = vec![0f32; nt * nh * hd];
        att.par_chunks_mut(per * hd).enumerate().for_each(|(i, o)| {
            let (t, g) = (i / nkv, i % nkv);
            let pos = p0 + t;
            let (gk, gv): (Vec<f16>, Vec<f16>);
            let (k, v) = match &sels[t] {
                Some(sel) => {
                    let gather = |rows: &[f16]| sel.iter().flat_map(|&p| &rows[p as usize * hd..][..hd]).copied().collect();
                    (gk, gv) = (gather(&ks[g]), gather(&vs[g]));
                    (&gk[..], &gv[..])
                }
                None => {
                    let from = if swa { (pos + 1).saturating_sub(cfg.n_swa).max(first) } else { 0 };
                    let r = (from - first) * hd..(pos + 1 - first) * hd;
                    (&ks[g][r.clone()], &vs[g][r])
                }
            };
            let qt = &q[i * per * hd..(i + 1) * per * hd];
            for (qh, o) in qt.chunks(group * hd).zip(o.chunks_mut(group * hd)) { head_group(qh, k, v, hd, scale, o); }
        });
        if nt == 1 { self.tr("kqv_out", il as i32, &att); }
        matvec_rows(&l.out, &att.chunks_exact(nh * hd).collect::<Vec<_>>())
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
        let t0 = std::time::Instant::now();
        let (n, nt, eps) = (self.cfg.n_embd, toks.len(), self.cfg.eps);
        let p0 = self.kv.toks.len();
        self.kv.toks.extend_from_slice(toks);
        let mut xs: Vec<Vec<f32>> = toks.iter().map(|&t| {
            let mut emb = vec![0f32; n];
            self.tok_embd.row_into(t as usize, &mut emb);
            emb
        }).collect();
        let normed = |xs: &[Vec<f32>], w: &[f32]| -> Vec<Vec<f32>> {
            xs.iter().map(|x| { let mut h = vec![0f32; n]; rms_norm_w(x, w, eps, &mut h); h }).collect()
        };
        let mut pools: Vec<Option<Vec<u32>>> = vec![None; nt];
        let mut cur = vec![0f32; n];
        let (mut t_attn, mut t_ffn) = (0f64, 0f64);
        for il in 0..self.cfg.n_layer {
            let t = std::time::Instant::now();
            let hs = normed(&xs, &self.layers[il].attn_norm);
            if nt == 1 { self.tr("attn_norm", il as i32, &hs[0]); }
            let att = self.attention(il, &hs, p0, &mut pools);
            if nt == 1 { self.tr("attn_out", il as i32, &att); }
            for (x, a) in xs.iter_mut().zip(att.chunks_exact(n)) {
                rms_norm_w(a, &self.layers[il].post_attn_norm, eps, &mut cur);
                for j in 0..n { x[j] += cur[j]; }
            }
            if nt == 1 { self.tr("ffn_inp", il as i32, &xs[0]); }
            t_attn += t.elapsed().as_secs_f64();
            let t = std::time::Instant::now();
            let hs = normed(&xs, &self.layers[il].ffn_norm);
            if nt == 1 { self.tr("ffn_norm", il as i32, &hs[0]); }
            let act = Act::SwiGlu(0.0);
            let f = self.layers[il].ffn.run(il, &self.balance, &hs, (act, act), |l, bias| route(l, bias, self.cfg.n_used), |_| ());
            for (x, f) in xs.iter_mut().zip(f.chunks_exact(n)) {
                rms_norm_w(f, &self.layers[il].post_ffw_norm, eps, &mut cur);
                for j in 0..n { x[j] += cur[j]; }
            }
            if nt == 1 { self.tr("l_out", il as i32, &xs[0]); } else if self.trace { self.tr("l_out", il as i32, &xs.concat()); }
            t_ffn += t.elapsed().as_secs_f64();
        }
        // A sliding layer keeps the rows its window still reaches.
        let (hd, keep) = (self.cfg.head_dim, self.cfg.n_swa);
        for il in (0..self.cfg.n_layer).filter(|&il| self.cfg.swa[il]) {
            let rows = self.k[il][0].len() / hd;
            if rows > 4 * keep {
                for h in self.k[il].iter_mut().chain(&mut self.v[il]) { h.drain(..(rows - keep) * hd); }
                self.first[il] += rows - keep;
            }
        }
        let mut logits = vec![];
        if want {
            rms_norm_w(&xs[nt - 1], &self.out_norm, eps, &mut cur);
            self.tr("result_norm", -1, &cur);
            logits = vec![0f32; self.out_w.rows];
            self.out_w.matvec(&cur, &mut logits);
        }
        if crate::settings::profile() {
            eprintln!("PROF {nt} at {p0}: {:.0} ms (attn {:.0}, ffn {:.0}), {}",
                t0.elapsed().as_secs_f64() * 1e3, t_attn * 1e3, t_ffn * 1e3, self.balance);
        }
        logits
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvfp4_rounding_follows_ggml() {
        // Scales: the subnormal floor, a tie in the mantissa (to even), a carry into the exponent, saturation.
        for (x, want) in [(0.001953125, 0.001953125), (0.01, 5.0 / 512.0), (1.0625, 1.0), (1.1875, 1.25), (1.96875, 2.0), (1000.0, 448.0), (0.3, 0.3125)] {
            assert_eq!(e4m3(x), want, "e4m3({x})");
        }
        for (x, want) in [(0.25, 0.0), (0.26, 0.5), (-0.75, -1.0), (1.25, 1.0), (1.75, 2.0), (2.5, 2.0), (3.5, 4.0), (5.0, 4.0), (5.1, 6.0), (-9.0, -6.0)] {
            assert_eq!(e2m1(x), want, "e2m1({x})");
        }
        // amax 6 gives scale 1: the values round on the E2M1 grid; a block of zeros stays zero.
        let mut x = [6.0, -5.1, 3.4, 0.7, 0.2, 1.3, 2.6, -1.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        round_nvfp4(&mut x);
        assert_eq!(x[..8], [6.0, -6.0, 3.0, 0.5, 0.0, 1.5, 3.0, -1.5]);
        assert!(x[8..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn rope_is_neox() {
        let mut x = [1.0, 2.0, 0.0, 0.0];
        rope(&mut x, &rope_tab(1, 4, 10000.0));
        let (c1, s1) = (0.01f32.cos(), 0.01f32.sin());
        assert!((x[0] - 1f32.cos()).abs() < 1e-6 && (x[2] - 1f32.sin()).abs() < 1e-6);
        assert!((x[1] - 2.0 * c1).abs() < 1e-6 && (x[3] - 2.0 * s1).abs() < 1e-6);
    }

    /// The GPU chunk attention against `head_group` on the same f16 rows, with a window and keys from before the
    /// chunk. Skips without a GPU.
    #[test]
    fn gpu_window_attention_matches_cpu() {
        let (nt, nh, nkv, hd, win, base) = (40usize, 6usize, 2usize, 128usize, 7usize, 5usize);
        let mut seed = 1u32;
        let mut rnd = |n: usize| -> Vec<f32> { (0..n).map(|_| { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); (seed >> 8) as f32 / (1 << 23) as f32 - 1.0 }).collect() };
        let (q, k, v) = (rnd(nt * nh * hd), rnd((base + nt) * nkv * hd), rnd((base + nt) * nkv * hd));
        let bits = |x: &[f32]| -> Vec<u16> { x.iter().map(|&x| f16::from_f32(x).to_bits()).collect() };
        let Some(got) = crate::deepseek::mat::attn_rows(0, &q, &bits(&k), &bits(&v), base, nt, nh, nkv, hd, win) else { eprintln!("no GPU attention, skipping"); return };
        let (per, scale) = (nh / nkv, 1.0 / (hd as f32).sqrt());
        let mut worst = 0f32;
        for t in 0..nt {
            for h in 0..nh {
                let g = h / per;
                let rows = |x: &[f32]| -> Vec<f16> { ((base + t + 1).saturating_sub(win)..=base + t).flat_map(|p| x[(p * nkv + g) * hd..][..hd].iter().map(|&x| f16::from_f32(x))).collect() };
                let mut o = vec![0f32; hd];
                head_group(&q[(t * nh + h) * hd..][..hd], &rows(&k), &rows(&v), hd, scale, &mut o);
                for (a, b) in o.iter().zip(&got[(t * nh + h) * hd..][..hd]) { worst = worst.max((a - b).abs()); }
            }
        }
        assert!(worst < 5e-3, "GPU window attention differs from the CPU by {worst}");
    }

    /// The GPU attention over key lists against `head_group` on the gathered rows: lists of different lengths, one
    /// shorter than a tile of 32 keys. Skips without a GPU.
    #[test]
    fn gpu_list_attention_matches_cpu() {
        let (nt, nh, nkv, hd, np) = (9usize, 6usize, 2usize, 128usize, 300usize);
        let mut seed = 7u32;
        let mut next = || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); seed >> 8 };
        let mut rnd = |n: usize| -> Vec<f32> { (0..n).map(|_| next() as f32 / (1 << 23) as f32 - 1.0).collect() };
        let (q, k, v) = (rnd(nt * nh * hd), rnd(np * nkv * hd), rnd(np * nkv * hd));
        let lens = [1usize, 5, 31, 32, 33, 64, 100, 257, 300];
        let ns = 300;
        let mut idx = vec![0u32; nt * ns];
        for (t, row) in idx.chunks_exact_mut(ns).enumerate() {
            for (i, x) in row[..lens[t]].iter_mut().enumerate() { *x = ((i * 37 + t * 11) % np) as u32; }
        }
        let cnt: Vec<i32> = lens.iter().map(|&n| n as i32).collect();
        let bits = |x: &[f32]| -> Vec<u16> { x.iter().map(|&x| f16::from_f32(x).to_bits()).collect() };
        let Some(got) = crate::deepseek::mat::attn_sel(0, &q, &bits(&k), &bits(&v), &idx, &cnt, nt, nh, nkv, hd) else { eprintln!("no GPU attention, skipping"); return };
        let (per, scale) = (nh / nkv, 1.0 / (hd as f32).sqrt());
        let mut worst = 0f32;
        for t in 0..nt {
            for h in 0..nh {
                let g = h / per;
                let rows = |x: &[f32]| -> Vec<f16> { idx[t * ns..][..lens[t]].iter().flat_map(|&p| x[(p as usize * nkv + g) * hd..][..hd].iter().map(|&x| f16::from_f32(x))).collect() };
                let mut o = vec![0f32; hd];
                head_group(&q[(t * nh + h) * hd..][..hd], &rows(&k), &rows(&v), hd, scale, &mut o);
                for (a, b) in o.iter().zip(&got[(t * nh + h) * hd..][..hd]) { worst = worst.max((a - b).abs()); }
            }
        }
        assert!(worst < 1e-4, "GPU list attention differs from the CPU by {worst}");
    }

    fn cfg(top_k: usize, pool_blocks: usize) -> KolibriConfig {
        KolibriConfig { n_layer: 1, n_ctx: 0, n_embd: 0, n_vocab: 0, n_head: 0, n_head_kv: 0, head_dim: 0, rope_base: 0.0, eps: 0.0, n_expert: 0, n_used: 0,
            n_dense: 0, swa: vec![], n_swa: 0, indexer: vec![], kv_src: vec![], top_k, block: 16, pool_blocks }
    }

    #[test]
    fn sparse_selection() {
        let c = cfg(4, 3);
        let none = |_: u32| -> f32 { panic!("not scored") };
        // Short context: every key, nothing is scored.
        assert_eq!(select(&c, true, 139, &mut None, none, none), None);
        // Sinks, the 4 best candidates (ties: the lower position), the recent keys. Candidates are 8..=22 here.
        let score = |p: u32| if p == 22 || p == 9 { 2.0 } else if p == 21 { -1.0 } else { 1.0 };
        let mut pool = None;
        let sel = select(&cfg(4, 9), true, 150, &mut pool, score, none).unwrap();
        assert_eq!(pool, None);
        assert_eq!(sel[..12], [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 22]);
        assert_eq!(sel[12..], (23..=150).collect::<Vec<u32>>()[..]);
        // Long context: 13 complete blocks at position 208; the 3 best blocks (1, 3 and, by the tie, 0) hold the pool.
        let block = |j: u32| if j == 3 || j == 1 { 5.0 } else if j == 12 { -1.0 } else { 0.0 };
        let sel = select(&c, true, 208, &mut pool, |p| p as f32, block).unwrap();
        let want: Vec<u32> = (8..32).chain(48..64).collect();
        assert_eq!(pool.as_deref(), Some(&want[..]));
        assert_eq!(sel[8..12], [60, 61, 62, 63]);
        // A sparse layer that is not an indexer selects from the pool it is given.
        let sel = select(&c, false, 208, &mut pool, |p| -(p as f32), none).unwrap();
        assert_eq!(sel[8..12], [8, 9, 10, 11]);
        assert_eq!(sel.len(), 8 + 4 + 128);
    }

    #[test]
    fn routing_adds_the_bias_only_to_pick() {
        let r = route(&[0.0, 2.0, 1.0, 1.0], &[5.0, 0.0, 0.0, 0.0], 3);
        assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), [0, 1, 2]);
        assert_eq!(r[0].1, 0.5);
    }
}
