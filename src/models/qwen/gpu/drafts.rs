//! Drafts on the GPU: the guesses of a head in the file (MTP, EAGLE3), of DFlash or of a second model, and the pass that
//! checks them. What is drafted, how much of it and when is up to `engine::draft`.
use super::*;
use crate::engine::{Drafted, draft::{self, Head, Target}};

/// Guesses that wait for their `check`.
#[derive(Default)]
pub(super) struct Proposed {
    toks: Vec<u32>,
    /// What each was drawn from, for a drafter that samples.
    dists: Vec<Vec<(usize, f32)>>,
    /// The position of the token before them in the draft head.
    at: Option<usize>,
}

/// The model during a reply: `toks` were read, and `row` is the hidden row of the last one.
pub struct Turn<'m, 'a> { pub g: &'m mut GpuModel<'a>, pub toks: &'m [u32], pub row: usize }

impl Target for Turn<'_, '_> {
    fn toks(&self) -> &[u32] { self.toks }
    fn most(&self) -> usize { 1 + self.g.draft_room() }
    fn check(&mut self, id: u32, draft: &[u32], eos: &[u32], smp: &mut Sampler) -> anyhow::Result<(usize, Drafted)> {
        // An end token is picked, never read.
        let draft = &draft[..draft.iter().position(|t| eos.contains(t)).unwrap_or(draft.len())];
        let (n, next) = self.g.check(id, draft, self.row, smp)?;
        self.row = n;
        Ok((n, Drafted { toks: draft[..n].iter().copied().chain([next]).collect(), logits: None }))
    }
}

impl Head for Turn<'_, '_> {
    fn propose(&mut self, id: u32, n: usize, smp: &mut Sampler) -> anyhow::Result<Vec<u32>> { self.g.propose(id, self.row, n, smp) }
    /// DFlash guesses a whole block at once: only a long and sure copy is better.
    fn yields(&self, len: usize, order: usize) -> bool { !self.g.has_dflash() || len >= 14 && order >= 8 }
}

impl GpuModel<'_> {
    /// Most drafts one `check` can take.
    fn draft_room(&self) -> usize {
        let t = self.tail();
        let head = t.mtp.is_some() || t.dflash.is_some() || t.ext_draft.is_some();
        // Without a head, tokens past the snapshots of a recurrent state are read again (`rollback_tokens`).
        let most = if self.has_delta() && (head || self.nsnap == 0) { self.nsnap } else { self.tmax() - 1 };
        self.ctx.saturating_sub(self.pos + 1).min(most)
    }

    /// At most `n` guesses at what follows `t`, which `check` reads next. `row`: the hidden row of the token before it.
    pub fn propose(&mut self, t: u32, row: usize, n: usize, smp: &mut Sampler) -> anyhow::Result<Vec<u32>> {
        let n = n.min(self.draft_room());
        self.proposed = None;
        if n == 0 { return Ok(vec![]); }
        let p = if self.has_dflash() || self.has_ext_draft() {
            // Their positions are those of a text without images.
            if self.rope_offset != 0 { return Ok(vec![]); }
            if self.has_dflash() { self.dflash_propose(t, n, smp)? } else { self.model_proposes(t, n, smp)? }
        } else if self.tail().mtp.is_some() {
            let (at, first, read) = self.head_reads(t, row, true)?;
            let mut toks = vec![first];
            for i in 1..n {
                // The hidden row of the last token the head read.
                let last = if i == 1 { read - 1 } else { 0 };
                let hid = self.tail().mtp.as_ref().unwrap().x.addr() + 4 * (last * self.row_width()) as u64;
                toks.push(self.mtp_run(&toks[i - 1..i], hid, true)?);
            }
            Proposed { toks, at: Some(at), ..Default::default() }
        } else { return Ok(vec![]) };
        let toks = p.toks.clone();
        self.proposed = Some(p);
        Ok(toks)
    }

    /// Reads `t` and `draft` and keeps what the model would have picked itself: how many of `draft`, and the token after.
    pub fn check(&mut self, t: u32, draft: &[u32], row: usize, smp: &mut Sampler) -> anyhow::Result<(usize, u32)> {
        let made = self.proposed.take();
        let at = match &made {
            Some(p) => p.at,
            // The head reads `t` before the pass overwrites the hidden rows it needs.
            None if self.tail().mtp.is_some() => Some(self.head_reads(t, row, false)?.0),
            None => None,
        };
        let start = self.pos;
        let toks: Vec<u32> = std::iter::once(t).chain(draft.iter().copied()).collect();
        let (n, next) = self.pick(&toks, made.as_ref().map_or(&[], |p| &p.dists), smp)?;
        if n < draft.len() { self.rollback_tokens(start, n + 1, &toks)?; }
        self.settle(t, &draft[..n], at, made)?;
        Ok((n, next))
    }

    /// Runs `toks`, a token and its drafts: how many drafts the sampler takes, and what follows them. `dists`: what the
    /// drafts were drawn from, if they were.
    fn pick(&mut self, toks: &[u32], dists: &[Vec<(usize, f32)>], smp: &mut Sampler) -> anyhow::Result<(usize, u32)> {
        let m = toks.len() - 1;
        if smp.is_greedy() { return self.verify_greedy(toks, |am| draft::agreed(&toks[1..], &[], |i, d| am[i] == d)); }
        if smp.temp > 0.0 && dists.is_empty() { return self.verify_spec_sampled(toks, smp); }
        let l = self.verify(toks)?;
        if smp.temp <= 0.0 {
            let (n, next) = draft::check(&toks[1..], &l, &[], smp);
            return Ok((n, match next { Some(x) => x, None => smp.pick(&l[n])? as u32 }));
        }
        for n in 0..m {
            if let Some(x) = smp.accept_dist(&l[n], toks[n + 1] as usize, &dists[n])? { return Ok((n, x as u32)); }
        }
        Ok((m, smp.pick(&l[m])? as u32))
    }

    /// What drafts is where the model is: `t` and its drafts `kept` were read. `at`: where the draft head read `t`.
    pub(super) fn settle(&mut self, t: u32, kept: &[u32], at: Option<usize>, made: Option<Proposed>) -> anyhow::Result<()> {
        if made.is_some() && self.has_dflash() { self.dflash_resize(made.as_ref().unwrap().toks.len(), kept.len()); }
        let text = self.rope_offset == 0;
        let tail = self.tail_mut();
        // The head's entries past `t` were made from its own hidden states: the next call redoes them from main rows.
        if let (Some(h), Some(at)) = (tail.mtp.as_mut(), at) { (h.pos, h.pend) = (at + 1, kept.to_vec()); }
        let Some(ed) = tail.ext_draft.as_mut() else { return Ok(()) };
        match made {
            Some(p) if p.toks.len() > 1 && kept.len() == p.toks.len() => {
                let (last, read) = kept.split_last().unwrap();
                ed.saved_ids.extend_from_slice(read);
                ed.save_state()?;
                tail.ext_draft_pend = vec![*last];
            }
            Some(p) => {
                if p.toks.len() > 1 { ed.restore_state()?; }
                tail.ext_draft_pend = kept.to_vec();
            }
            None if text => { tail.ext_draft_pend.push(t); tail.ext_draft_pend.extend_from_slice(kept); }
            None => {}
        }
        Ok(())
    }

    /// The draft head reads the drafts taken last and `t`, from the main model's hidden rows up to `row`: the position
    /// of `t` in it, with `guess` the token it expects next, and how many it read.
    pub(super) fn head_reads(&mut self, t: u32, row: usize, guess: bool) -> anyhow::Result<(usize, u32, usize)> {
        let h = self.tail_mut().mtp.as_mut().unwrap();
        let mut toks = std::mem::take(&mut h.pend);
        if toks.len() != row { toks.clear(); }
        toks.push(t);
        let at = h.pos + toks.len() - 1;
        let hid = self.row_ptr(row + 1 - toks.len());
        Ok((at, self.mtp_run(&toks, hid, guess)?, toks.len()))
    }

    /// A second model (`--draft-model`) reads what it has not seen yet and `t`, and goes on by itself.
    fn model_proposes(&mut self, t: u32, n: usize, smp: &mut Sampler) -> anyhow::Result<Proposed> {
        let tail = self.tail_mut();
        let mut pend = std::mem::take(&mut tail.ext_draft_pend);
        pend.push(t);
        let ed = tail.ext_draft.as_mut().unwrap();
        let mut p = Proposed::default();
        let (&last, before) = pend.split_last().unwrap();
        let together = pend.len() <= ed.tmax();
        if !together { for &x in before { ed.step_greedy(x)?; } }
        let mut next = |ed: &mut GpuModel, read: &[u32], p: &mut Proposed| -> anyhow::Result<()> {
            p.toks.push(if smp.temp <= 0.0 { ed.verify_greedy(read, |_| read.len() - 1)?.1 } else {
                let l = if read.len() == 1 { ed.step(read[0])? } else { ed.verify(read)?.pop().unwrap() };
                let (x, dist) = smp.draft_dist(&l)?;
                p.dists.push(dist);
                x
            });
            Ok(())
        };
        next(ed, if together { &pend } else { std::slice::from_ref(&last) }, &mut p)?;
        ed.saved_ids.extend_from_slice(&pend);
        ed.save_state()?;
        for i in 1..n { let x = p.toks[i - 1]; next(ed, &[x], &mut p)?; }
        Ok(p)
    }

    /// DFlash guesses a block of tokens in one pass.
    fn dflash_propose(&mut self, t: u32, n: usize, smp: &mut Sampler) -> anyhow::Result<Proposed> {
        let k_eff = self.tail().dflash.as_ref().map_or(1, |df| df.cur_block.get().clamp(2, df.cfg.block_size) - 1).min(n);
        self.dflash_commit_ctx()?;
        let start = self.pos;
        let b_len = k_eff + 1;

        let (mask_id, emb_scale, out_mult) = {
            let df = self.tail().dflash.as_ref().unwrap();
            (df.cfg.mask_token_id, df.cfg.input_embedding_scale, df.cfg.output_multiplier)
        };
        let t_emb = self.m.embed(t);
        let mask_emb = self.m.embed(mask_id);
        let mut x_host = Vec::with_capacity(b_len * t_emb.len());
        if (emb_scale - 1.0).abs() < 1e-6 {
            x_host.extend_from_slice(&t_emb);
            for _ in 0..k_eff { x_host.extend_from_slice(&mask_emb); }
        } else {
            for &v in &t_emb { x_host.push(v * emb_scale); }
            for _ in 0..k_eff {
                for &v in &mask_emb { x_host.push(v * emb_scale); }
            }
        }
        let swa_steps: Vec<i32> = (0..b_len).flat_map(|i| [(start + i) as i32, 0]).collect();
        let full_pos = (start + b_len - 1) as i32;
        let full_steps: Vec<i32> = (0..b_len).flat_map(|_| [full_pos, 0]).collect();
        let gq_swa = gq_min(start, b_len);
        let gq_full = gq_min(start + b_len - 1, 1);
        let greedy = smp.temp <= 0.0;
        let use_short = greedy && self.tail().dflash.as_ref().is_some_and(|df| df.use_short.get() && df.short.is_some());

        {
            let tail = self.tail();
            let df = tail.dflash.as_ref().unwrap();
            tail.gpu.put(&x_host, &df.x, 0)?;
            tail.gpu.put(&swa_steps, &df.step_swa, 0)?;
            tail.gpu.put(&full_steps, &df.step_full, 0)?;
            let key = 0xDFB0_0000_0000_0000u64
                | (b_len as u64)
                | ((gq_swa == 0) as u64) << 8
                | ((gq_full == 0) as u64) << 9
                | (u64::from(greedy)) << 10
                | (u64::from(use_short)) << 11
                | ((tail.cur as u64) << 16);
            if !tail.lora_host {
                tail.gpu.graph(key, &mut || tail.dflash_block_forward(b_len, gq_swa, gq_full, greedy))?;
            } else {
                tail.dflash_block_forward(b_len, gq_swa, gq_full, greedy)?;
            }
        }

        let n_voc = self.m.cfg.n_vocab;
        let mut toks = Vec::with_capacity(b_len);
        toks.push(t);
        let mut q_dists = Vec::new();
        if let Some(sel) = &self.tail().dflash.as_ref().unwrap().selector {
            let tail = self.tail();
            let short_ids = if use_short { tail.dflash.as_ref().and_then(|d| d.short.as_ref()).map(|s| s.ids.as_slice()) } else { None };
            let row_len = short_ids.map_or(n_voc, |ids| ids.len());
            let k_top = sel.top_k.min(row_len).max(1);
            let gpu_topk = tail.gpu.topk_rows(tail.logits.addr(), row_len, k_eff, k_top)?;
            let h_proj = tail.gpu.get::<f32>(&sel.h_proj, 0, k_eff * sel.rank)?;
            let (sel_toks, sel_qdists) = if let Some(topk) = gpu_topk
                .filter(|t| t.len() == k_eff * k_top && t.iter().all(|&(idx, _)| (idx as usize) < row_len))
            {
                sel.select_path_topk(t, k_eff, &topk, k_top, short_ids, &h_proj, out_mult, smp)?
            } else {
                let raw_logits = tail.gpu.get::<f32>(&tail.logits, 0, k_eff * row_len)?;
                sel.select_path(t, k_eff, &raw_logits, row_len, short_ids, &h_proj, out_mult, smp)?
            };
            toks.extend_from_slice(&sel_toks);
            q_dists = sel_qdists;
        } else if greedy {
            let tail = self.tail();
            let mk = tail.dflash.as_ref().and_then(|d| d.markov.as_ref());
            let short_ids = if use_short { tail.dflash.as_ref().and_then(|d| d.short.as_ref()).map(|s| s.ids.as_slice()) } else { None };
            if let Some(mk) = mk {
                let mut prev = t;
                let mut row = vec![0f32; mk.rank];
                for i in 0..k_eff {
                    let rb = mk.w1_ty.row_bytes(mk.rank as u64);
                    let off = prev as usize * rb;
                    crate::quant::dequant_row(mk.w1_ty, &mk.w1_raw[off..off + rb], &mut row);
                    tail.gpu.put(&row, &mk.w1buf, 0)?;
                    tail.gpu.gemvq(&mk.w2, mk.w1buf.addr(), mk.rank, 0, mk.bias.addr(), n_voc, 1)?;
                    let row_ptr = tail.logits.addr() + (i * n_voc * 4) as u64;
                    tail.gpu.add(row_ptr, mk.bias.addr(), n_voc)?;
                    tail.gpu.argmax_rows(row_ptr, n_voc, 1, mk.amax.addr())?;
                    let idx = tail.gpu.get::<i32>(&mk.amax, 0, 1)?[0] as u32;
                    toks.push(idx);
                    prev = idx;
                }
            } else {
                let am = tail.gpu.get::<i32>(&tail.amax, 0, k_eff)?;
                for x in am {
                    toks.push(short_ids.map_or(x as u32, |ids| ids[x as usize]));
                }
            }
        } else {
                // Sampling path: markov correction is not applied (greedy-only limitation).
                // Rejection sampling still preserves losslessness, but acceptance will be below
                // the author's greedy measurements when --temp > 0 on a DSpark file.
                let tail = self.tail();
                let mut raw = tail.gpu.get::<f32>(&tail.logits, 0, k_eff * n_voc)?;
                if (out_mult - 1.0).abs() > 1e-6 {
                    for v in &mut raw { *v *= out_mult; }
                }
                q_dists.reserve(k_eff);
                for row in raw.chunks_exact(n_voc) {
                    let (d_i, q_i) = smp.draft_dist(row)?;
                    toks.push(d_i);
                    q_dists.push(q_i);
                }
        }

        toks.remove(0);
        Ok(Proposed { toks, dists: q_dists, at: None })
    }

    /// The size of the next block, after `n` of `made` guesses were right.
    fn dflash_resize(&self, made: usize, n: usize) {
        let Some(df) = &self.tail().dflash else { return };
        let cur = df.cur_block.get().min(df.cfg.block_size);  // not clamp(8, ..): a block size under 8 would panic
        if df.cfg.block_size == 8 && df.selector.is_some() && self.k > 1 && self.has_offloaded_experts() {
            let (block, streak) = dflash_probe(cur, df.low_streak.get(), n);
            df.cur_block.set(block);
            df.low_streak.set(streak);
        } else if cur <= 8 {
            if n >= 6 || n == made {
                df.cur_block.set(12.min(df.cfg.block_size));
            }
            df.low_streak.set(0);
        } else if cur <= 12 {
            if n >= 9 || n == made {
                df.cur_block.set(16.min(df.cfg.block_size));
                df.low_streak.set(0);
            } else if n <= 4 {
                let s = df.low_streak.get() + 1;
                if s >= 2 {
                    df.cur_block.set(8.min(df.cfg.block_size));
                    df.low_streak.set(0);
                } else {
                    df.low_streak.set(s);
                }
            } else {
                df.low_streak.set(0);
            }
        } else if n <= 5 {
            let s = df.low_streak.get() + 1;
            if s >= 2 {
                df.cur_block.set(12.min(df.cfg.block_size));
                df.low_streak.set(0);
            } else {
                df.low_streak.set(s);
            }
        } else {
            df.low_streak.set(0);
        }
    }
}
