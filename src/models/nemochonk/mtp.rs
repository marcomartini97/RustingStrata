//! Mistral 5's MTP head, and how this model reads drafts and takes them back. `engine::draft` does the rest.
use super::*;
use crate::{cpu::ops::Sampler, engine::{Drafted, draft::{Head, Target, Verify, run}}};

pub(super) struct Drafter<'a> {
    pub(super) screen: Option<crate::backend::cuda::draft_head::Head>,
    pub(super) depth: usize,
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
    /// Embeddings and hidden rows of the last `verify`: the head has yet to see those that stay.
    read: Option<(Vec<f32>, Vec<f32>)>,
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
            screen: crate::backend::cuda::draft_head::Head::load(output),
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
                read: Read {
                    w: vec![],
                    norm: v("moe_norm", D)?,
                },
                router: m("moe_router", D, cfg.n_expert)?,
                compress: m("moe_lat_down", D, LAT)?,
                expand: m("moe_lat_up", LAT, D)?,
                norm: v("moe_lat_norm", LAT)?,
                experts: Experts {
                    shape: cfg.experts(),
                    up: expert("up", LAT, FF)?,
                    down: expert("down", FF, LAT)?,
                    bias: v("moe_router_bias", cfg.n_expert)?,
                    table: Table::new(cfg.n_expert),
                    mapped: g.anon_spans().is_empty(),
                },
            },
            ffn_norm: v("ffn_norm", D)?,
            up: m("shexp_up", D, FF)?,
            down: m("shexp_down", FF, D)?,
            last: vec![],
            read: None,
        })
    }

    pub(super) fn holds(&mut self, p: &mut Parts) { p.rolls(&mut self.last); self.attn.holds(p); }
    pub(super) fn moved(&mut self) { self.read = None; }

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
        a.keys.append(&rows(&self.qkv[1], &x), 256, 0);
        a.values.append(&rows(&self.qkv[2], &x), 256, 0);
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
        let z = self.moe.run_cpu(&logits, &latent, cfg.n_layer, None, &mut vec![]);
        let routed = rows(&self.moe.expand, &z);
        for i in 0..D {
            res[i] += shared[i] + routed[i]
        }
        rms(&mut res, &self.norm);
        res
    }
}

impl Model<'_> {
    /// Back to before the last pass, of `n` tokens on the GPU. Each recurrent layer still has that state in its other
    /// buffer.
    fn undo(&mut self, n: usize) {
        let base = self.kv.toks.len() - n;
        self.kv.toks.truncate(base);
        for l in &mut self.layers {
            match &mut l.mixer {
                Mixer::Delta(d) => d.resident.as_mut().unwrap().state.undo(),
                Mixer::Attention(a) => a.truncate(base),
            }
        }
    }

    /// Room for the states between the `n` tokens of the next pass. Without it a wrong draft costs another pass.
    fn keep_steps(&mut self, n: usize) {
        let Some(dev) = mat::dev::get() else { return };
        let dev = dev.lock().unwrap();
        for l in &mut self.layers {
            if let Mixer::Delta(d) = &mut l.mixer && let Some(r) = &mut *d.resident && r.keep_steps(&dev, n).is_err() { return; }
        }
    }

    /// Back to the first `n` of the `read` tokens of the last pass, if all recurrent layers kept that state.
    fn step_back(&mut self, read: usize, n: usize) -> Result<bool> {
        let kept = |l: &Layer| match &l.mixer { Mixer::Delta(d) => d.resident.as_ref().is_some_and(|r| r.state.stepped(read)), _ => true };
        let Some(dev) = mat::dev::get().filter(|_| self.layers.iter().all(kept)) else { return Ok(false) };
        let dev = dev.lock().unwrap();
        let len = self.kv.toks.len() - read + n;
        self.kv.toks.truncate(len);
        for l in &mut self.layers {
            match &mut l.mixer {
                Mixer::Delta(d) => d.resident.as_mut().unwrap().back_to(&dev, n)?,
                Mixer::Attention(a) => a.truncate(len),
            }
        }
        Ok(true)
    }
}

impl Target for Model<'_> {
    fn toks(&self) -> &[u32] { &self.kv.toks }
    fn most(&self) -> usize { 8 }
    fn check(&mut self, id: u32, draft: &[u32], eos: &[u32], smp: &mut Sampler) -> Result<(usize, Drafted)> { run(self, id, draft, eos, smp) }
}

impl Verify for Model<'_> {
    fn verify(&mut self, toks: &[u32]) -> Result<Vec<Vec<f32>>> {
        let mut emb = vec![0.; toks.len() * D];
        for (&t, row) in toks.iter().zip(emb.chunks_exact_mut(D)) { self.emb.row_into(t as usize, row) }
        self.make_expert_room(toks.len())?;
        self.keep_steps(toks.len());
        // Off the GPU there is nothing to go back to: one token at a time.
        let Some(Hidden { rows: hidden, .. }) = self.pooled(|m| Self::device_rows(&mut [m], &emb, toks.len(), false, true))? else { return Ok(vec![self.step_inner(toks[0])?]) };
        self.kv.toks.extend_from_slice(toks);
        self.place_experts(toks.len())?;
        let logits = rows(&self.output, &hidden).chunks_exact(self.cfg.n_vocab).map(<[f32]>::to_vec).collect();
        if let Some(d) = &mut self.mtp { d.read = Some((emb, hidden)); }
        Ok(logits)
    }
    fn keep(&mut self, read: &[u32], n: usize) -> Result<()> {
        let seen = self.mtp.as_mut().and_then(|d| d.read.take());
        if n < read.len() && !self.step_back(read.len(), n)? {
            self.undo(read.len());
            self.kv.toks.extend_from_slice(&read[..n]);
            // Shows the head these tokens too.
            return self.pooled(|m| m.forward(&read[..n], &[], false)).map(drop);
        }
        if let Some((emb, hidden)) = seen { self.pooled(|m| m.mtp.as_mut().unwrap().history(&emb[..n * D], &hidden[..n * D])); }
        Ok(())
    }
}

impl Head for Model<'_> {
    fn propose(&mut self, id: u32, n: usize, _: &mut Sampler) -> Result<Vec<u32>> {
        let n = n.min(self.cfg.n_ctx.saturating_sub(self.kv.toks.len() + 1));
        Ok(self.pooled(|m| {
            let d = m.mtp.as_mut().unwrap();
            let (mut h, mut next, base) = (d.last.clone(), id, d.attn.index.len() / K);
            let mut emb = vec![0.; D];
            let ids = (0..if h.is_empty() { 0 } else { n }).map(|_| {
                m.emb.row_into(next as usize, &mut emb);
                h = d.predict(&emb, &h, &m.cfg);
                next = d.screen.as_mut().and_then(|s| s.pick(&h)).unwrap_or_else(|| ops::argmax(&rows(&m.output, &h)) as u32);
                next
            }).collect();
            // The head reads the tokens that stay again, after the target's rows.
            d.attn.truncate(base);
            ids
        }))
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
        crate::files::gguf::MoeOptions {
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
        m.mtp.as_ref().unwrap().screen.as_ref().context("no fast draft head")?.check(&m.output)?;
    }
    let tok = crate::text::tokenizer::Tokenizer::from_gguf(&g)?;
    let prefix = tok.encode("The lighthouse keeper climbed the stairs every evening and lit the lamp before the ships came")?;
    let err = |x: &[f32], w: &[f32]| (x.iter().zip(w).map(|(x, y)| (x - y).powi(2)).sum::<f32>() / dot(w, w)).sqrt();
    for right in 0..=3 {
        m.clear();
        let first = ops::argmax(&m.prefill(&prefix)) as u32;
        let draft = m.propose(first, 3, &mut Sampler::greedy())?;
        assert_eq!(draft.len(), 3);
        let like = prefix[3];
        // As if the sampler had taken the first `right` of them.
        let read: Vec<u32> = std::iter::once(first).chain(draft).collect();
        let got = m.verify(&read)?;
        assert_eq!(got.len(), 4, "not read in one pass");
        m.keep(&read, right + 1)?;
        let text = [&prefix[..], &read[..=right], &[like]].concat();
        assert_eq!(m.mtp.as_ref().unwrap().attn.index.len() / K, text.len() - 2);
        let after = m.try_step(like)?;
        // The head has seen the same rows as in plain steps, and drafts the same.
        let next = m.propose(prefix[4], 1, &mut Sampler::greedy())?;
        m.clear();
        m.prefill(&prefix);
        let mut plain: Vec<Vec<f32>> = text[prefix.len()..].iter().map(|&t| m.try_step(t)).collect::<Result<_>>()?;
        let last = plain.pop().unwrap();
        let e: Vec<f32> = got.iter().zip(&plain).map(|(a, b)| err(a, b)).chain([err(&after, &last)]).collect();
        eprintln!("{right} of 3 drafts kept: errors {e:.4?}, next draft {next:?}, after plain steps {:?}", m.propose(prefix[4], 1, &mut Sampler::greedy())?);
        assert!(e.iter().all(|&e| e < 0.2), "{right} kept");
    }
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
    let g = Gguf::open_with_moe_options(std::env::var("STRATA_NEMO_GGUF")?.as_ref(), crate::files::gguf::MoeOptions { arena: true, exl3_dense: true, ..Default::default() })?;
    let tok = crate::text::tokenizer::Tokenizer::from_gguf(&g)?;
    let mut m = Model::for_inference(&g)?;
    let ids = tok.encode("The lighthouse keeper climbed the stairs every evening and lit the lamp before the ships came home. \
        Then the keeper wrote the hour in the book and went to sleep until the morning bell.")?;
    let (start, end) = (20, 30);
    let err = |x: &[f32], w: &[f32]| (x.iter().zip(w).map(|(x, y)| (x - y).powi(2)).sum::<f32>() / dot(w, w)).sqrt();
    let plain = |m: &mut Model| -> Result<Vec<Vec<f32>>> { m.clear(); m.prefill(&ids[..start]); ids[start..end].iter().map(|&t| m.try_step(t)).collect() };
    let want = plain(&mut m)?;
    // How far apart two plain runs are, whose experts are not in the same places.
    let noise = plain(&mut m)?.iter().zip(&want).map(|(a, b)| err(a, b)).fold(0., f32::max);
    // Up to `ahead::TOKENS` are queued, more take the path of a prompt.
    for (drafts, right) in (1..=4).flat_map(|d| (0..=d).map(move |r| (d, r))) {
        m.clear();
        m.prefill(&ids[..start]);
        let mut toks = ids[start..=start + drafts].to_vec();
        for t in &mut toks[right + 1..] { *t = 1000 + *t % 1000; }
        let got = m.verify(&toks)?;
        assert_eq!(got.len(), drafts + 1, "not read in one pass");
        let queued = m.pipe.as_ref().unwrap().lock().unwrap().queued().map(|(h, x)| h + x);
        // The first pass sets up what the next ones find.
        if drafts < crate::experts::ahead::TOKENS && right > 0 { assert_eq!(queued, Some(28 * 10 * (drafts + 1)), "not queued"); }
        let stepped = m.layers.iter().all(|l| !matches!(&l.mixer, Mixer::Delta(d) if !d.resident.as_ref().unwrap().state.stepped(drafts + 1)));
        assert!(stepped, "no states to go back to");
        m.keep(&toks, right + 1)?;
        assert_eq!(m.kv.toks, ids[..start + right + 1]);
        let after: Vec<Vec<f32>> = ids[start + right + 1..end].iter().map(|&t| m.try_step(t)).collect::<Result<_>>()?;
        let e: Vec<f32> = got[..=right].iter().chain(&after).zip(&want).map(|(a, b)| err(a, b)).collect();
        // The same tokens without the queue.
        m.clear();
        m.prefill(&ids[..start]);
        crate::settings::update(|s| s.gpu_picks = false);
        let old = m.verify(&toks)?;
        crate::settings::update(|s| s.gpu_picks = true);
        let old: Vec<f32> = old[..=right].iter().zip(&want).map(|(a, b)| err(a, b)).collect();
        eprintln!("{right} of {drafts} drafts right: errors {e:.4?}, without the queue {old:.4?}, between plain runs {noise:.4}");
        assert!(e.iter().all(|&e| e < noise.max(0.05) * 2.), "the state did not come back");
    }
    Ok(())
}
