//! Slow single-token CPU reference forward for GLM-5.3-Flash (mirrors llama.cpp glm5-next.cpp).
//! Not implemented: the k-pool indexer top-k (it selects everything while the context is <= idx_top_k tokens, so
//! longer contexts are rejected) and the NextN/MTP block.
use super::{GlmConfig, LayerKind};
use crate::deepseek::mat::{Mat, matvec_many, vec_f32};
use crate::deepseek::ops::*;
use crate::engine::moe::{Act, Balance, Block, route_sigmoid};
use crate::gguf::Gguf;
use crate::ops::{l2_norm, sigmoid, silu};
use anyhow::Result;
use rayon::prelude::*;

struct Hcw<'a> {
    f: Mat<'a>,
    base: Vec<f32>,
    scale: Vec<f32>,
}

struct Kda<'a> {
    wq: Mat<'a>,
    wk: Mat<'a>,
    wv: Mat<'a>,
    wo: Mat<'a>,
    /// depthwise conv taps, [channel * conv_k + tap]
    conv: [Vec<f32>; 3],
    dt_b: Vec<f32>,
    a: Vec<f32>,
    beta: Mat<'a>,
    f_a: Mat<'a>,
    f_b: Mat<'a>,
    g_a: Mat<'a>,
    g_b: Mat<'a>,
    norm: Vec<f32>,
}

struct Dsa<'a> {
    q_a: Mat<'a>,
    q_a_norm: Vec<f32>,
    q_b: Mat<'a>,
    kv_a: Mat<'a>,
    kv_a_norm: Vec<f32>,
    k_b: Mat<'a>,
    v_b: Mat<'a>,
    wo: Mat<'a>,
    /// k-pool indexer
    ix_k: Mat<'a>,
    ix_qb: Mat<'a>,
    ix_proj: Mat<'a>,
    ix_gate: Mat<'a>,
    ix_kn_w: Vec<f32>,
    ix_kn_b: Vec<f32>,
    /// [kpool][head_dim]
    ix_ape: Vec<f32>,
}

enum Mixer<'a> {
    Kda(Kda<'a>),
    Dsa(Dsa<'a>),
}

struct Layer<'a> {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    hc_attn: Hcw<'a>,
    hc_ffn: Hcw<'a>,
    mixer: Mixer<'a>,
    ffn: Block<'a>,
}

/// Recurrent / cached state of one layer.
#[derive(Default)]
struct State {
    /// KDA: last conv_k-1 projected inputs for q, k, v; [3][tap][channel].
    conv: Vec<f32>,
    /// KDA: [head][key channel][value channel]
    s: Vec<f32>,
    /// DSA: latent rows
    lat: Vec<Vec<f32>>,
    /// DSA indexer: per-position normed key and pool gate [pos][dim], and pooled keys of the complete pools [pool][dim]
    ik: Vec<f32>,
    ig: Vec<f32>,
    pooled: Vec<f32>,
}

pub struct GlmModel<'a> {
    pub cfg: GlmConfig,
    tok_embd: Mat<'a>,
    out_norm: Vec<f32>,
    out_w: Mat<'a>,
    layers: Vec<Layer<'a>>,
    state: Vec<State>,
    pub toks: Vec<u32>,
    pub trace: bool,
    balance: Balance,
    /// Experts routed in the previous token, per layer, to read the next layer's likely pages while this one computes.
    last_routes: std::cell::RefCell<Vec<Vec<usize>>>,
    /// Routed-expert counts [layer * n_expert + expert], from the prompt, used to preload the decode hot set.
    route_counts: std::cell::RefCell<Vec<u32>>,
}

/// Context limit. Beyond `idx_top_k` the k-pool indexer selects rows; that path is checked against llama.cpp up to
/// ~3.6k tokens. The KV cache grows with the sequence, so RAM is the real bound.
pub fn max_ctx(cfg: &GlmConfig) -> usize {
    crate::ctx_limit(cfg.n_ctx_train)
}

impl<'a> GlmModel<'a> {
    pub fn new(g: &'a Gguf) -> Result<Self> {
        let cfg = GlmConfig::from_gguf(g)?;
        let mut layers = vec![];
        for il in 0..cfg.n_layer {
            let m = |n: &str| Mat::load(g, &format!("blk.{il}.{n}"));
            let v = |n: &str| vec_f32(g, &format!("blk.{il}.{n}"));
            let hcw = |s: &str| -> Result<Hcw> { Ok(Hcw { f: m(&format!("hc_{s}_fn.weight"))?, base: v(&format!("hc_{s}_base.weight"))?, scale: v(&format!("hc_{s}_scale.weight"))? }) };
            let mixer = match cfg.kind[il] {
                LayerKind::Kda => Mixer::Kda(Kda {
                    wq: m("attn_q.weight")?, wk: m("attn_k.weight")?, wv: m("attn_v.weight")?, wo: m("attn_output.weight")?,
                    conv: [v("ssm_conv1d_q.weight")?, v("ssm_conv1d_k.weight")?, v("ssm_conv1d_v.weight")?],
                    dt_b: v("ssm_dt.bias")?, a: v("ssm_a")?, beta: m("ssm_beta.weight")?,
                    f_a: m("ssm_f_a.weight")?, f_b: m("ssm_f_b.weight")?, g_a: m("ssm_g_a.weight")?, g_b: m("ssm_g_b.weight")?, norm: v("ssm_norm.weight")?,
                }),
                LayerKind::Dsa => Mixer::Dsa(Dsa {
                    q_a: m("attn_q_a.weight")?, q_a_norm: v("attn_q_a_norm.weight")?, q_b: m("attn_q_b.weight")?,
                    kv_a: m("attn_kv_a_mqa.weight")?, kv_a_norm: v("attn_kv_a_norm.weight")?,
                    k_b: m("attn_k_b.weight")?, v_b: m("attn_v_b.weight")?, wo: m("attn_output.weight")?,
                    ix_k: m("indexer.attn_k.weight")?, ix_qb: m("indexer.attn_q_b.weight")?, ix_proj: m("indexer.proj.weight")?, ix_gate: m("indexer_compressor_gate.weight")?,
                    ix_kn_w: v("indexer.k_norm.weight")?, ix_kn_b: v("indexer.k_norm.bias")?, ix_ape: v("indexer_compressor_ape.weight")?,
                }),
            };
            let ffn = Block::load(g, il, il < cfg.n_dense, cfg.n_expert)?;
            layers.push(Layer { attn_norm: v("attn_norm.weight")?, ffn_norm: v("ffn_norm.weight")?, hc_attn: hcw("attn")?, hc_ffn: hcw("ffn")?, mixer, ffn });
        }
        let n = cfg.n_layer;
        Ok(GlmModel {
            tok_embd: Mat::load(g, "token_embd.weight")?, out_norm: vec_f32(g, "output_norm.weight")?, out_w: Mat::load(g, "output.weight")?,
            layers, state: (0..n).map(|_| State::default()).collect(), toks: vec![], trace: crate::settings::get().trace,
            balance: Balance::new(n), last_routes: std::cell::RefCell::new(vec![vec![]; n]), route_counts: std::cell::RefCell::new(vec![0; n * cfg.n_expert]), cfg,
        })
    }

    /// Forget the whole sequence (new conversation).
    pub fn reset(&mut self) {
        self.state.iter_mut().for_each(|s| *s = State::default());
        self.toks.clear();
        self.last_routes.borrow_mut().iter_mut().for_each(Vec::clear);
        self.route_counts.borrow_mut().fill(0);
    }

    /// Put the prompt's hottest experts in VRAM before decoding. The prompt's routing predicts the reply's; filling
    /// the cache coldest-first leaves the hottest experts resident when decoding starts.
    fn preload_hot(&self) {
        let Some(m) = self.layers.iter().find_map(|l| l.ffn.moe()) else { return };
        let n = self.cfg.n_expert;
        let slot = m.experts.bytes();
        let resident = crate::deepseek::mat::dev_info().map_or(0, |i| i.1) / 3;
        let cap = (crate::deepseek::mat::budget_left() / slot.max(1)).max(resident).min(4096);
        if cap == 0 { return; }
        let host_cap: usize = 1500;
        if crate::settings::profile() { eprintln!("PRELOAD cap {cap} host {host_cap}"); }
        let counts = self.route_counts.borrow();
        let mut hot: Vec<(u32, usize)> = counts.iter().enumerate().filter(|(_, c)| **c > 0).map(|(i, c)| (*c, i)).collect();
        hot.sort_unstable();
        let vram_from = hot.len().saturating_sub(cap);
        let host_from = vram_from.saturating_sub(host_cap);
        for (idx, (_, i)) in hot.into_iter().enumerate() {
            if idx < host_from { continue; }
            let (il, e) = (i / n, i % n);
            let Some(m) = self.layers[il].ffn.moe() else { continue };
            if idx >= vram_from { m.experts.get(e, true); } else { m.experts.prefetch(e); }
        }
    }

    fn tr(&self, name: &str, il: i32, v: &[f32]) { crate::settings::record(name, il, v) }

    fn hc_mix(&self, h: &Hcw, x: &[f32]) -> Hc {
        let mut xn = vec![0f32; x.len()];
        rms_norm(x, self.cfg.eps, &mut xn);
        let mut mixes = vec![0f32; 24];
        h.f.matvec(&xn, &mut mixes);
        hc_coeffs(&mixes, &h.scale, &h.base, self.cfg.hc_eps, self.cfg.hc_iters)
    }

    /// Kimi Delta Attention for one token.
    fn kda(&mut self, il: usize, cur: &[f32]) -> Vec<f32> {
        let cfg = &self.cfg;
        let Mixer::Kda(w) = &self.layers[il].mixer else { unreachable!() };
        let (nh, hd, ck) = (cfg.n_head, cfg.kda_head_dim, cfg.conv_k);
        let di = nh * hd;
        let st = &mut self.state[il];
        if st.conv.is_empty() {
            st.conv = vec![0.0; 3 * (ck - 1) * di];
            st.s = vec![0.0; nh * hd * hd];
        }
        // All six projections read `cur`: one GPU round trip instead of six.
        let proj = matvec_many(&[w.wq, w.wk, w.wv, w.f_a, w.g_a, w.beta], cur, 0);
        let (o_fa, o_ga, o_b) = (3 * di, 3 * di + hd, 3 * di + 2 * hd);
        let mut qkv = [proj[0..di].to_vec(), proj[di..2 * di].to_vec(), proj[2 * di..3 * di].to_vec()];
        for (i, p) in qkv.iter_mut().enumerate() {
            let raw = std::mem::take(p);
            let mut out = vec![0f32; di];
            let hist = &mut st.conv[i * (ck - 1) * di..(i + 1) * (ck - 1) * di];
            for c in 0..di {
                let mut acc = 0.0;
                for t in 0..ck - 1 {
                    acc += w.conv[i][c * ck + t] * hist[t * di + c];
                }
                acc += w.conv[i][c * ck + ck - 1] * raw[c];
                out[c] = silu(acc);
            }
            hist.copy_within(di.., 0);
            hist[(ck - 2) * di..].copy_from_slice(&raw);
            *p = out;
        }
        let [mut q, mut k, v] = qkv;
        for h in 0..nh {
            l2_norm(&mut q[h * hd..(h + 1) * hd], 1e-6);
            l2_norm(&mut k[h * hd..(h + 1) * hd], 1e-6);
        }
        self.tr("kda_q_conv", il as i32, &q);
        // decay gate g = lower_bound * sigmoid(-(g1 * A)), per key channel
        let mut fg = matvec_many(&[w.f_b, w.g_b], &[&proj[o_fa..o_fa + hd], &proj[o_ga..o_ga + hd]].concat(), hd);
        let (g1, g2) = fg.split_at_mut(di);
        let lb = cfg.gate_lower_bound;
        for c in 0..di {
            g1[c] = lb * sigmoid(-((g1[c] + w.dt_b[c]) * w.a[c / hd]));
        }
        let mut beta: Vec<f32> = proj[o_b..o_b + nh].to_vec();
        beta.iter_mut().for_each(|b| *b = sigmoid(*b));
        // recurrence per head: S = diag(exp(g)) S; S += k (beta (v - S^T k))^T; o = S^T q / sqrt(hd)
        let scale = 1.0 / (hd as f32).sqrt();
        let mut o = vec![0f32; di];
        let s = &mut self.state[il].s;
        s.par_chunks_mut(hd * hd).zip(o.par_chunks_mut(hd)).enumerate().for_each(|(h, (sh, oh))| {
            let (qh, kh, vh, gh) = (&q[h * hd..(h + 1) * hd], &k[h * hd..(h + 1) * hd], &v[h * hd..(h + 1) * hd], &g1[h * hd..(h + 1) * hd]);
            let mut kv = vec![0f32; hd];
            for i in 0..hd {
                let e = gh[i].exp();
                for j in 0..hd {
                    sh[i * hd + j] *= e;
                    kv[j] += sh[i * hd + j] * kh[i];
                }
            }
            let d: Vec<f32> = (0..hd).map(|j| (vh[j] - kv[j]) * beta[h]).collect();
            for i in 0..hd {
                for j in 0..hd {
                    sh[i * hd + j] += kh[i] * d[j];
                    oh[j] += sh[i * hd + j] * qh[i];
                }
            }
            oh.iter_mut().for_each(|v| *v *= scale);
        });
        self.tr("kda_scan_out", il as i32, &o);
        // output gate: rms_norm(o) * sigmoid(g_b(g_a x))
        let mut gated = vec![0f32; di];
        for h in 0..nh {
            rms_norm_w(&o[h * hd..(h + 1) * hd], &w.norm, cfg.eps, &mut gated[h * hd..(h + 1) * hd]);
        }
        for c in 0..di {
            gated[c] *= sigmoid(g2[c]);
        }
        let mut res = vec![0f32; cfg.n_embd];
        w.wo.matvec(&gated, &mut res);
        res
    }

    /// Nope MLA with absorbed K/V over the latent cache. All previous tokens are visible (context <= idx_top_k).
    fn dsa(&mut self, il: usize, cur: &[f32]) -> Vec<f32> {
        let cfg = &self.cfg;
        let Mixer::Dsa(w) = &self.layers[il].mixer else { unreachable!() };
        let (nh, kd, kl) = (cfg.n_head, cfg.k_mla, cfg.kv_lora);
        // q_a, kv_a and the two indexer projections all read `cur`: one GPU round trip instead of four.
        let (hd, nih, kp) = (cfg.idx_head_dim, cfg.idx_n_head, cfg.kpool);
        let proj = matvec_many(&[w.q_a, w.kv_a, w.ix_k, w.ix_gate], cur, 0);
        let (o_kv, o_ik, o_ig) = (cfg.q_lora, cfg.q_lora + kl, cfg.q_lora + kl + hd);
        let qa = &proj[..cfg.q_lora];
        let mut qr = vec![0f32; cfg.q_lora];
        rms_norm_w(qa, &w.q_a_norm, cfg.eps, &mut qr);
        let mut q = vec![0f32; nh * kd];
        w.q_b.matvec(&qr, &mut q);
        let kv = &proj[o_kv..o_kv + kl];
        let mut lat = vec![0f32; kl];
        rms_norm_w(kv, &w.kv_a_norm, cfg.eps, &mut lat);
        self.tr("kv_cmpr", il as i32, &lat);
        // indexer key (layer norm) and pool gate of this position
        let mut ik = proj[o_ik..o_ik + hd].to_vec();
        let mean = ik.iter().sum::<f32>() / hd as f32;
        let var = ik.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / hd as f32;
        let inv = 1.0 / (var + cfg.kda_eps).sqrt();
        ik.iter_mut().enumerate().for_each(|(i, v)| *v = (*v - mean) * inv * w.ix_kn_w[i] + w.ix_kn_b[i]);
        let ig = &proj[o_ig..o_ig + hd];
        let st = &mut self.state[il];
        st.lat.push(lat);
        st.ik.extend_from_slice(&ik);
        st.ig.extend_from_slice(&ig);
        let pos = st.lat.len() - 1;
        if (pos + 1) % kp == 0 {
            // pooled key = sum over the pool of softmax_k(gate + ape) * key, per dimension
            let b0 = (pos + 1 - kp) * hd;
            for d in 0..hd {
                let l: Vec<f32> = (0..kp).map(|k| st.ig[b0 + k * hd + d] + w.ix_ape[k * hd + d]).collect();
                let mx = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let e: Vec<f32> = l.iter().map(|x| (x - mx).exp()).collect();
                let z: f32 = e.iter().sum();
                st.pooled.push((0..kp).map(|k| e[k] / z * st.ik[b0 + k * hd + d]).sum());
            }
        }
        // sparse selection: only beyond idx_top_k rows; the top idx_top_k/kpool pools by indexer score plus the incomplete tail
        let rows: Vec<usize> = if pos < cfg.idx_top_k {
            (0..=pos).collect()
        } else {
            let mut iq = vec![0f32; nih * hd];
            w.ix_qb.matvec(&qr, &mut iq);
            let mut wt = vec![0f32; nih];
            w.ix_proj.matvec(cur, &mut wt);
            let sc = 1.0 / ((hd * nih) as f32).sqrt();
            let nv = (pos + 1) / kp;
            let pooled = &st.pooled;
            let score: Vec<f32> = (0..nv)
                .into_par_iter()
                .map(|j| (0..nih).map(|h| iq[h * hd..(h + 1) * hd].iter().zip(&pooled[j * hd..(j + 1) * hd]).map(|(a, b)| a * b).sum::<f32>().max(0.0) * wt[h] * sc).sum())
                .collect();
            let mut order: Vec<usize> = (0..nv).collect();
            order.sort_by(|&a, &b| score[b].partial_cmp(&score[a]).unwrap().then(a.cmp(&b)));
            order.truncate(cfg.idx_top_k / kp);
            order.sort_unstable();
            order.iter().flat_map(|&j| j * kp..(j + 1) * kp).chain(nv * kp..=pos).collect()
        };
        let cache = &st.lat;
        let scale = 1.0 / (kd as f32).sqrt();
        let kb: Vec<Mat> = (0..nh).map(|h| w.k_b.group(h, nh)).collect();
        let qabs = matvec_many(&kb, &q, kd);
        let accs: Vec<Vec<f32>> = (0..nh)
            .into_par_iter()
            .map(|h| {
                let qa = &qabs[h * kl..(h + 1) * kl];
                let mut sc: Vec<f32> = rows.iter().map(|&i| cache[i].iter().zip(qa).map(|(a, b)| a * b).sum::<f32>() * scale).collect();
                let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut z = 0.0;
                for s in sc.iter_mut() {
                    *s = (*s - mx).exp();
                    z += *s;
                }
                let mut acc = vec![0f32; kl];
                for (s, &i) in sc.iter().zip(&rows) {
                    let (p, r) = (s / z, &cache[i]);
                    for j in 0..kl {
                        acc[j] += p * r[j];
                    }
                }
                acc
            })
            .collect();
        let vb: Vec<Mat> = (0..nh).map(|h| w.v_b.group(h, nh)).collect();
        let accs_flat: Vec<f32> = accs.iter().flatten().copied().collect();
        let out = matvec_many(&vb, &accs_flat, kl);
        let mut res = vec![0f32; cfg.n_embd];
        w.wo.matvec(&out, &mut res);
        res
    }

    /// The feed-forward block on each row of `xs`: [t][n_embd].
    fn ffn(&self, il: usize, xs: &[Vec<f32>]) -> Vec<f32> {
        let (cfg, step) = (&self.cfg, xs.len() == 1);
        // A decode step reads the pages of the experts the last token picked in the next layers while this one computes.
        if step && self.layers[il].ffn.moe().is_some() {
            let routes = self.last_routes.borrow();
            for j in il + 1..=il + crate::settings::get().place.prefetch.unwrap_or(1) {
                let Some(m) = self.layers.get(j).and_then(|l| l.ffn.moe()) else { continue };
                for &e in &routes[j] { m.experts.prefetch(e); }
            }
        }
        self.layers[il].ffn.run(il, &self.balance, xs, (Act::SwiGlu(cfg.clamp_exp[il]), Act::SwiGlu(0.0)),
            |l, bias| route_sigmoid(l, bias, cfg.n_used, cfg.weights_norm, cfg.weights_scale),
            |picks| {
                let mut counts = self.route_counts.borrow_mut();
                for &(e, _) in picks.iter().flatten() { counts[il * cfg.n_expert + e] += 1; }
                if step { self.last_routes.borrow_mut()[il] = picks[0].iter().map(|s| s.0).collect(); }
            })
    }

    /// Layer-major pass over a chunk of prompt tokens (no logits).
    fn prefill_chunk(&mut self, toks: &[u32]) {
        let n = self.cfg.n_embd;
        assert!(self.toks.len() + toks.len() <= max_ctx(&self.cfg), "GLM context is limited to {} tokens ", max_ctx(&self.cfg));
        self.toks.extend_from_slice(toks);
        let mut xs: Vec<Vec<f32>> = toks
            .iter()
            .map(|&t| {
                let mut emb = vec![0f32; n];
                self.tok_embd.row_into(t as usize, &mut emb);
                (0..4).flat_map(|_| emb.iter().cloned()).collect()
            })
            .collect();
        let (mut cur, mut nrm) = (vec![0f32; n], vec![0f32; n]);
        let t0 = std::time::Instant::now();
        for il in 0..self.cfg.n_layer {
            for x in xs.iter_mut() {
                let a = self.hc_mix(&self.layers[il].hc_attn, x);
                hc_collapse(x, &a.pre, &mut cur);
                rms_norm_w(&cur, &self.layers[il].attn_norm, self.cfg.eps, &mut nrm);
                let att = match self.cfg.kind[il] {
                    LayerKind::Kda => self.kda(il, &nrm),
                    LayerKind::Dsa => self.dsa(il, &nrm),
                };
                let mut x2 = vec![0f32; 4 * n];
                hc_post(&att, x, &a, &mut x2);
                *x = x2;
            }
            let mut fs = vec![];
            let mut nrms = vec![];
            for x in xs.iter() {
                let f = self.hc_mix(&self.layers[il].hc_ffn, x);
                hc_collapse(x, &f.pre, &mut cur);
                rms_norm_w(&cur, &self.layers[il].ffn_norm, self.cfg.eps, &mut nrm);
                nrms.push(nrm.clone());
                fs.push(f);
            }
            let ffs = self.ffn(il, &nrms);
            for ((x, f), ff) in xs.iter_mut().zip(&fs).zip(ffs.chunks_exact(n)) {
                let mut x2 = vec![0f32; 4 * n];
                hc_post(ff, x, f, &mut x2);
                *x = x2;
            }
        }
        if crate::settings::profile() {
            eprintln!("PROF chunk {} toks, now {} total {:.0}ms", toks.len(), self.toks.len(), t0.elapsed().as_secs_f64() * 1e3);
        }
    }

    /// Feed one token at the next position; returns logits.
    pub fn step(&mut self, tok: u32) -> Vec<f32> {
        self.step_opt(tok, true)
    }

    /// Reads `toks`; the logits of the last one.
    pub fn prefill(&mut self, toks: &[u32]) -> Vec<f32> {
        let out = crate::engine::in_chunks(self, toks, 512, |m, c, last| match c {
            [t] => m.step_opt(*t, last),
            _ => { m.prefill_chunk(c); vec![] }
        });
        self.preload_hot();
        out
    }

    fn step_opt(&mut self, tok: u32, want: bool) -> Vec<f32> {
        let n = self.cfg.n_embd;
        assert!(self.toks.len() < max_ctx(&self.cfg), "GLM context is limited to {} tokens ", max_ctx(&self.cfg));
        self.toks.push(tok);
        let mut emb = vec![0f32; n];
        self.tok_embd.row_into(tok as usize, &mut emb);
        let mut x: Vec<f32> = (0..4).flat_map(|_| emb.iter().cloned()).collect();
        self.tr("hc_init", -1, &x);
        let (mut cur, mut nrm) = (vec![0f32; n], vec![0f32; n]);
        let (mut prof, tstep) = ([0f64; 2], std::time::Instant::now());
        for il in 0..self.cfg.n_layer {
            let a = self.hc_mix(&self.layers[il].hc_attn, &x);
            hc_collapse(&x, &a.pre, &mut cur);
            self.tr("hc_attn_pre", il as i32, &cur);
            rms_norm_w(&cur, &self.layers[il].attn_norm, self.cfg.eps, &mut nrm);
            self.tr("attn_norm", il as i32, &nrm);
            let t0 = std::time::Instant::now();
            let att = match self.cfg.kind[il] {
                LayerKind::Kda => self.kda(il, &nrm),
                LayerKind::Dsa => self.dsa(il, &nrm),
            };
            prof[0] += t0.elapsed().as_secs_f64();
            self.tr("attn_out", il as i32, &att);
            let mut x2 = vec![0f32; 4 * n];
            hc_post(&att, &x, &a, &mut x2);
            x = x2;
            self.tr("hc_attn_post", il as i32, &x);
            let f = self.hc_mix(&self.layers[il].hc_ffn, &x);
            hc_collapse(&x, &f.pre, &mut cur);
            self.tr("hc_ffn_pre", il as i32, &cur);
            rms_norm_w(&cur, &self.layers[il].ffn_norm, self.cfg.eps, &mut nrm);
            self.tr("ffn_norm", il as i32, &nrm);
            let t1 = std::time::Instant::now();
            let ff = self.ffn(il, std::slice::from_ref(&nrm));
            prof[1] += t1.elapsed().as_secs_f64();
            self.tr("ffn_out", il as i32, &ff);
            let mut x2 = vec![0f32; 4 * n];
            hc_post(&ff, &x, &f, &mut x2);
            x = x2;
            self.tr("l_out", il as i32, &x);
        }
        if crate::settings::profile() {
            let l = &crate::deepseek::mat::EX_LOOKUPS;
            let (h, m) = (l[0].swap(0, std::sync::atomic::Ordering::Relaxed), l[1].swap(0, std::sync::atomic::Ordering::Relaxed));
            let di = crate::deepseek::mat::dev_info();
            eprintln!("PROF tok{} total {:.0}ms attn {:.0}ms ffn {:.0}ms expert-cache hit {h} miss {m} gpu {di:?}", self.toks.len(), tstep.elapsed().as_secs_f64() * 1e3, prof[0] * 1e3, prof[1] * 1e3);
        }
        if !want {
            return vec![];
        }
        hc_collapse(&x, &[0.25; 4], &mut cur);
        self.tr("hc_head", -1, &cur);
        rms_norm_w(&cur, &self.out_norm, self.cfg.eps, &mut nrm);
        self.tr("result_norm", -1, &nrm);
        let mut logits = vec![0f32; self.cfg.n_vocab];
        self.out_w.matvec(&nrm, &mut logits);
        self.tr("result_output", -1, &logits);
        logits
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn router_picks_by_bias_weights_by_prob() {
        let mut logits = vec![-5.0; 8];
        logits[2] = 2.0;
        logits[6] = 1.0;
        let mut bias = vec![0.0; 8];
        bias[4] = 5.0;
        let r = route_sigmoid(&logits, &bias, 3, true, 2.5);
        assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), vec![4, 2, 6]);
        assert!((r.iter().map(|x| x.1).sum::<f32>() - 2.5).abs() < 1e-5);
        assert!(r[0].1 < r[1].1); // expert 4 won on bias only, its prob is tiny
    }

    #[test]
    fn l2_norm_unit_and_floor() {
        let mut v = vec![3.0, 4.0];
        l2_norm(&mut v, 1e-6);
        assert!((v[0] - 0.6).abs() < 1e-6 && (v[1] - 0.8).abs() < 1e-6);
        let mut z = vec![0.0; 4];
        l2_norm(&mut z, 1e-6);
        assert_eq!(z, vec![0.0; 4]);
    }
}
