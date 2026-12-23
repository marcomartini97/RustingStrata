//! Inline Mistral 5 MTP. Only the target sampler commits tokens. A window
//! stays provisional until each proposed token matches the sampler's pick.
use super::*;

struct Window {
    ids: Vec<u32>,
    used: usize,
    hidden: Vec<f32>,
}

pub(super) struct Drafter<'a> {
    pub(super) cards: Vec<Option<mtp_cuda::Card>>,
    depth: usize,
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    norm: Vec<f32>,
    eh: Mat<'a>,
    attn_norm: Vec<f32>,
    attn: Attention<'a>,
    qkv: [Mat<'a>; 3],
    out: Mat<'a>,
    moe: Moe<'a>,
    ffn_norm: Vec<f32>,
    up: Mat<'a>,
    down: Mat<'a>,
    last: Vec<f32>,
    pending: Option<Window>,
    proposed: usize,
    accepted: usize,
}

impl<'a> Drafter<'a> {
    /// `g`: the file with the `mtp.*` tensors, the target's own or a companion.
    pub(super) fn load(
        g: &'a Gguf,
        drafts: usize,
        cfg: &Config,
        card: usize,
        output: &Mat,
    ) -> Result<Self> {
        let v = |key: &str, n| {
            let name = format!("mtp.{key}");
            shape(g, &name, &[n])?;
            mat::vec_f32(g, &name)
        };
        let m = |key: &str, x, y| {
            let name = format!("mtp.{key}");
            shape(g, &name, &[x, y])?;
            Mat::load_dense_budgeted_on(g, &name, card)
        };
        let expert = |role: &str, x, y| {
            let name = format!("blk.{}.ffn_{role}_exps.weight", cfg.n_layer);
            shape(g, &name, &[x, y, cfg.n_expert])?;
            Mat::load_host(g, &name)
        };
        let depth = drafts.min(3).min(
            g.meta
                .get("mistral5.nextn_depth")
                .and_then(|v| v.as_u64())
                .unwrap_or(1) as usize,
        );
        Ok(Self {
            depth,
            cards: mtp_cuda::Card::load(output),
            enorm: v("enorm", D)?,
            hnorm: v("hnorm", D)?,
            norm: v("norm", D)?,
            eh: m("eh_proj", 2 * D, D)?,
            attn_norm: v("attn_norm", D)?,
            attn: Attention {
                prefix: OnCard::default(),
                mirror: OnCard::default(),
                ik: m("ik", D, K)?,
                iq: m("idx_q", D, 4 * K)?,
                proj: m("proj", D, 4)?,
                kn: v("idx_k_norm", K)?,
                kb: v("idx_k_norm_b", K)?,
                qn: v("idx_q_norm", D)?,
                qb: v("idx_q_norm_b", D)?,
                index: vec![],
                keys: kv::Cache::Half(vec![]),
                values: kv::Cache::Half(vec![]),
            },
            qkv: [m("q", D, 4096)?, m("k", D, 256)?, m("v", D, 256)?],
            out: m("attn_out", 4096, D)?,
            moe: Moe {
                mapped: g.anon_spans().is_empty(),
                read: Read {
                    w: vec![],
                    norm: v("moe_norm", D)?,
                },
                router: m("moe_router", D, cfg.n_expert)?,
                bias: v("moe_router_bias", cfg.n_expert)?,
                compress: m("moe_lat_down", D, LAT)?,
                expand: m("moe_lat_up", LAT, D)?,
                norm: v("moe_lat_norm", LAT)?,
                up: expert("up", LAT, FF)?,
                down: expert("down", FF, LAT)?,
                gpu_exps: super::Table::new(cfg.n_expert),
            },
            ffn_norm: v("ffn_norm", D)?,
            up: m("shexp_up", D, FF)?,
            down: m("shexp_down", FF, D)?,
            last: vec![],
            pending: None,
            proposed: 0,
            accepted: 0,
        })
    }

    pub(super) fn pending(&self) -> bool { self.pending.is_some() }
    pub(super) fn holds(&mut self, p: &mut Parts) { p.rolls(&mut self.last); self.attn.holds(p); }
    pub(super) fn moved(&mut self, tokens: usize) {
        self.pending = None;
        if tokens == 0 { (self.proposed, self.accepted) = (0, 0); }
    }

    fn input(&self, e: &[f32], h: &[f32], dst: &mut [f32]) {
        let (a, b) = dst.split_at_mut(D);
        a.copy_from_slice(e);
        b.copy_from_slice(h);
        rms(a, &self.enorm);
        rms(b, &self.hnorm);
    }

    // Cache position p pairs target hidden[p] with embedding[p+1].
    // Only K, V and index keys are required for already known tokens.
    pub(super) fn history(&mut self, emb: &[f32], hidden: &[f32]) {
        let start = if self.last.is_empty() { D } else { 0 };
        let mut eh = vec![0.; 2 * (emb.len() - start)];
        for (i, dst) in eh.chunks_exact_mut(2 * D).enumerate() {
            let p = start + i * D;
            let h = if p == 0 {
                &self.last[..]
            } else {
                &hidden[p - D..p]
            };
            self.input(&emb[p..p + D], h, dst);
        }
        self.last.clear();
        self.last.extend_from_slice(&hidden[hidden.len() - D..]);
        if eh.is_empty() {
            return;
        }
        let mut x = rows(&self.eh, &eh);
        for r in x.chunks_exact_mut(D) {
            rms(r, &self.attn_norm)
        }
        let a = &mut self.attn;
        let mut idx = rows(&a.ik, &x);
        for r in idx.chunks_exact_mut(K) {
            layer_norm(r, &a.kn, &a.kb)
        }
        a.index.extend(idx);
        kv::Cache::append_kv_split(
            &mut a.keys,
            &mut a.values,
            &rows(&self.qkv[1], &x),
            &rows(&self.qkv[2], &x),
        );
    }

    fn predict(&mut self, emb: &[f32], h: &[f32], cfg: &Config) -> Vec<f32> {
        let mut eh = vec![0.; 2 * D];
        self.input(emb, h, &mut eh);
        let x = rows(&self.eh, &eh);
        let mut u = x.clone();
        rms(&mut u, &self.moe.read.norm);
        let (logits, latent) = self.moe.project_inputs(&u, cfg);
        let mut a = x.clone();
        rms(&mut a, &self.attn_norm);
        let qkv = self.qkv.iter().flat_map(|w| rows(w, &a)).collect();
        let mut res = rows(&self.out, &self.attn.run(qkv, &a, cfg.top));
        for (r, v) in res.iter_mut().zip(x) {
            *r += v
        }
        let mut shared = res.clone();
        rms(&mut shared, &self.ffn_norm);
        let mut y = rows(&self.up, &shared);
        activate(&mut y);
        let shared = rows(&self.down, &y);
        let z = self.moe.run_cpu(
            &logits,
            &latent,
            cfg,
            None,
            cfg.n_layer,
            None,
            &mut Vec::new(),
        );
        let routed = rows(&self.moe.expand, &z);
        for i in 0..D {
            res[i] += shared[i] + routed[i]
        }
        rms(&mut res, &self.norm);
        res
    }
}

impl Model<'_> {
    pub fn draft_stats(&self) -> Option<(&'static str, usize, usize)> {
        self.mtp
            .as_ref()
            .filter(|d| d.proposed > 0)
            .map(|d| ("MTP", d.proposed, d.accepted))
            .or_else(|| self.ngrams.as_ref().map(|n| ("n-gram", n.drafts.0, n.drafts.1)))
    }

    // A speculative forward uses exactly one GPU window. Each recurrent
    // layer still owns the previous state in its other buffer. Restore it
    // and replay only committed tokens before extending a rejected prefix.
    fn undo(&mut self, used: usize) {
        let base = self.kv.toks.len() - used;
        self.kv.toks.truncate(base);
        for l in &mut self.layers {
            match &mut l.mixer {
                Mixer::Delta(d) => d.resident.as_mut().unwrap().undo_window(),
                Mixer::Attention(a) => a.truncate(base),
            }
        }
    }

    pub(super) fn settle(&mut self) -> Result<()> {
        if let Some(w) = self.mtp.as_mut().and_then(|d| d.pending.take()) {
            self.undo(w.used);
            self.kv.toks.extend_from_slice(&w.ids[..w.used]);
            self.forward(&w.ids[..w.used], &[], false)?;
        }
        Ok(())
    }

    pub(super) fn speculative_step(&mut self, id: u32) -> Result<Vec<f32>> {
        let d = self.mtp.as_mut().unwrap();
        if let Some(mut w) = d.pending.take() {
            if w.ids[w.used] == id {
                self.kv.toks.push(id);
                d.accepted += 1;
                let logits = rows(&self.output, &w.hidden[w.used * D..][..D]);
                w.used += 1;
                if w.used == w.ids.len() {
                    let mut e = vec![0.; w.used * D];
                    for (&t, row) in w.ids.iter().zip(e.chunks_exact_mut(D)) {
                        self.emb.row_into(t as usize, row)
                    }
                    d.history(&e, &w.hidden);
                } else {
                    d.pending = Some(w)
                }
                return Ok(logits);
            }
            self.undo(w.used);
            w.ids.truncate(w.used);
            w.ids.push(id);
            self.kv.toks.extend_from_slice(&w.ids);
            return self.forward(&w.ids, &[], false);
        }
        let count = d
            .depth
            .min(self.cfg.n_ctx.saturating_sub(self.kv.toks.len() + 1));
        if count > 0 && !d.last.is_empty() {
            let mut ids = vec![id];
            let mut emb = vec![0.; (count + 1) * D];
            self.emb.row_into(id as usize, &mut emb[..D]);
            let mut h = d.last.clone();
            let base = d.attn.index.len() / K;
            for j in 0..count {
                h = d.predict(&emb[j * D..][..D], &h, &self.cfg);
                let next = mtp_cuda::Card::pick(&mut d.cards, &h)
                    .unwrap_or_else(|| ops::argmax(&rows(&self.output, &h)) as u32);
                ids.push(next);
                self.emb
                    .row_into(next as usize, &mut emb[(j + 1) * D..][..D]);
            }
            // Draft states are never committed. History uses target rows only.
            d.attn.truncate(base);
            self.make_expert_room(ids.len())?;
            if let Some(hidden) = self.forward_gpu_pipe(&emb, ids.len(), false, true)? {
                self.place_experts(ids.len())?;
                let d = self.mtp.as_mut().unwrap();
                d.proposed += count;
                let logits = rows(&self.output, &hidden[..D]);
                d.pending = Some(Window {
                    ids,
                    used: 1,
                    hidden,
                });
                self.kv.toks.push(id);
                return Ok(logits);
            }
        }
        self.kv.toks.push(id);
        self.forward(&[id], &[], false)
    }
}

impl crate::engine::draft::Verify for Model<'_> {
    fn toks(&self) -> &[u32] { &self.kv.toks }
    fn most(&self) -> usize { 8 }
    fn verify(&mut self, toks: &[u32]) -> Result<Vec<Vec<f32>>> {
        let mut emb = vec![0.; toks.len() * D];
        for (&t, row) in toks.iter().zip(emb.chunks_exact_mut(D)) { self.emb.row_into(t as usize, row) }
        self.make_expert_room(toks.len())?;
        let run = |m: &mut Self| m.forward_gpu_pipe(&emb, toks.len(), false, true);
        let hidden = match self.pool.clone() { Some(p) => p.install(|| run(self)), None => run(self) }?;
        // Off the GPU there is nothing to go back to: one token at a time.
        let Some(hidden) = hidden else { return Ok(vec![self.step_inner(toks[0])?]) };
        self.kv.toks.extend_from_slice(toks);
        self.place_experts(toks.len())?;
        Ok(rows(&self.output, &hidden).chunks_exact(self.cfg.n_vocab).map(<[f32]>::to_vec).collect())
    }
    fn keep(&mut self, read: &[u32], n: usize) -> Result<()> {
        if n == read.len() { return Ok(()); }
        self.undo(read.len());
        self.kv.toks.extend_from_slice(&read[..n]);
        match self.pool.clone() { Some(p) => p.install(|| self.forward(&read[..n], &[], false)), None => self.forward(&read[..n], &[], false) }.map(drop)
    }
}

#[test]
#[ignore = "set STRATA_NEMO_MODEL and run alone with a GPU"]
fn checkpoint_reject_and_resume() -> Result<()> {
    crate::engine::use_gpu();
    // With `STRATA_NEMO_GGUF`, that file is the target and the pack only gives its head.
    let pack = std::env::var("STRATA_NEMO_MODEL")?;
    let gguf = std::env::var("STRATA_NEMO_GGUF").ok();
    let mut g = Gguf::open_with_moe_options(
        gguf.as_ref().unwrap_or(&pack).as_ref(),
        crate::gguf::MoeOptions {
            arena: true,
            nemo_drafts: 3,
            ..Default::default()
        },
    )?;
    if gguf.is_some() {
        g.attach_nemo_mtp(pack.as_ref())?;
    }
    let mut m = Model::new(&g)?;
    if gguf.is_none() {
        mtp_cuda::check_checkpoint(&mut m)?;
    }
    let prefix = [1, 3, 2000, 4];
    for accepted in 0..=3 {
        m.clear();
        let first = ops::argmax(&m.prefill(&prefix)) as u32;
        let mut logits = m.step(first);
        let mut ids = m
            .mtp
            .as_ref()
            .unwrap()
            .pending
            .as_ref()
            .unwrap()
            .ids
            .clone();
        assert_eq!(ids.len(), 4);
        for &id in &ids[1..=accepted] {
            logits = m.step(id);
        }
        if accepted < 3 {
            ids.truncate(accepted + 2);
            let id = ids.last_mut().unwrap();
            *id = if *id == 42 { 43 } else { 42 };
            logits = m.step(*id);
        }
        assert_eq!(m.draft_stats(), Some(("MTP", 3, accepted)));
        assert_eq!(
            m.mtp.as_ref().unwrap().attn.index.len() / K,
            prefix.len() + ids.len() - 1
        );
        assert!(logits.iter().all(|v| v.is_finite()));
        m.clear();
        m.prefill(&prefix);
        let reference = m.prefill(&ids);
        if accepted < 3 {
            assert_eq!(logits, reference, "accepted {accepted}");
        } else {
            // Different reduction orders in CUDA and CPU experts.
            let cos = dot(&logits, &reference)
                / (dot(&logits, &logits) * dot(&reference, &reference)).sqrt();
            eprintln!("verified window vs CPU logits cosine {cos}");
            assert!(cos > 0.999);
        }
    }
    // A request can end partway through a verified window.
    m.clear();
    m.prefill(&prefix);
    m.step(42);
    let resumed = m.prefill(&[43]);
    m.clear();
    m.prefill(&prefix);
    m.prefill(&[42]);
    assert_eq!(resumed, m.prefill(&[43]));
    Ok(())
}

/// `STRATA_NEMO_GGUF` drafts with the head of the pack in `STRATA_NEMO_MODEL`: the header checks, the shapes and the
/// bytes of a head opened on its own. Reads no target weights, so it runs next to a loaded model.
#[test]
#[ignore = "set STRATA_NEMO_GGUF to a NemoChonk GGUF without an MTP head and STRATA_NEMO_MODEL to a Mistral 5 Basalt pack"]
fn companion_head_fits() -> Result<()> {
    let mut g = Gguf::head(std::env::var("STRATA_NEMO_GGUF")?.as_ref())?;
    assert!(g.nemo_mtp().is_none());
    g.attach_nemo_mtp(std::env::var("STRATA_NEMO_MODEL")?.as_ref())?;
    let h = g.nemo_mtp().unwrap();
    let bytes: usize = h.tensors.values().map(|t| h.bytes(t).len()).sum();
    eprintln!("{} tensors, {} MiB", h.tensors.len(), bytes >> 20);
    for (name, t) in &h.tensors {
        eprintln!("{name} {:?} type {}", t.dims, t.ty);
    }
    for (name, dims) in [
        ("mtp.eh_proj", [2 * D, D]),
        ("mtp.q", [D, 4096]),
        ("mtp.attn_out", [4096, D]),
        ("mtp.shexp_up", [D, FF]),
        ("mtp.moe_lat_down", [D, LAT]),
    ] {
        shape(h, name, &dims)?;
    }
    shape(h, "blk.40.ffn_up_exps.weight", &[LAT, FF, 512])?;
    assert!(mat::vec_f32(h, "mtp.norm")?.iter().all(|v| v.is_finite() && *v != 0.));
    Ok(())
}

/// Drafts that are read and taken back leave the sequence as if they had never been there.
#[test]
#[ignore = "set STRATA_NEMO_GGUF and run alone with a GPU"]
fn checkpoint_drafts_go_back() -> Result<()> {
    crate::engine::use_gpu();
    use crate::engine::draft::Verify;
    let g = Gguf::open_with_moe_options(std::env::var("STRATA_NEMO_GGUF")?.as_ref(), crate::gguf::MoeOptions { arena: true, exl3_dense: true, ..Default::default() })?;
    let tok = crate::tokenizer::Tokenizer::from_gguf(&g)?;
    let mut m = Model::for_inference(&g)?;
    let ids = tok.encode("The lighthouse keeper climbed the stairs every evening and lit the lamp before the ships came home. \
        Then the keeper wrote the hour in the book and went to sleep until the morning bell.")?;
    let (start, end) = (20, 30);
    let err = |x: &[f32], w: &[f32]| (x.iter().zip(w).map(|(x, y)| (x - y).powi(2)).sum::<f32>() / dot(w, w)).sqrt();
    let plain = |m: &mut Model| -> Result<Vec<Vec<f32>>> { m.clear(); m.prefill(&ids[..start]); ids[start..end].iter().map(|&t| m.try_step(t)).collect() };
    let want = plain(&mut m)?;
    // How far apart two plain runs are, whose experts are not in the same places.
    let noise = plain(&mut m)?.iter().zip(&want).map(|(a, b)| err(a, b)).fold(0., f32::max);
    for right in 0..=4 {
        m.clear();
        m.prefill(&ids[..start]);
        let mut toks = ids[start..start + 5].to_vec();
        for t in &mut toks[right + 1..] { *t = 1000 + *t % 1000; }
        let got = m.verify(&toks)?;
        assert_eq!(got.len(), 5, "not read in one pass");
        m.keep(&toks, right + 1)?;
        assert_eq!(m.kv.toks, ids[..start + right + 1]);
        let after: Vec<Vec<f32>> = ids[start + right + 1..end].iter().map(|&t| m.try_step(t)).collect::<Result<_>>()?;
        let e: Vec<f32> = got[..=right].iter().chain(&after).zip(&want).map(|(a, b)| err(a, b)).collect();
        eprintln!("{right} of 4 drafts right: errors {e:.4?}, between plain runs {noise:.4}");
        assert!(e.iter().all(|&e| e < 0.1), "the state did not come back");
    }
    Ok(())
}
