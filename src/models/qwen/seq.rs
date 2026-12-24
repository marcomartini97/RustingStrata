//! One token sequence: a slot of a `GpuModel` that all sequences share, or the state of the CPU model.
use crate::engine::kv::Sequence as _;
use super::{cpu::Text, load::Loaded};
use crate::{engine::{draft::{Drafter, Heads, Kind, Target as _}, Ask, Drafted, Drafts, ExpertStats, Mark, Model, Next, Opts, Prompt, Room, Rows, SlotOp, Want}, files::gguf::Gguf,
    models::qwen::{gpu::{Ahead, GpuModel, KvNoRoom, Turn, slots::Slots as Gpu}, host}, cpu::ops::Sampler, text::tokenizer::Tokenizer, vision};
use anyhow::{Result, ensure};
use std::sync::{Arc, Mutex, MutexGuard};

enum Run<'a> { Gpu(Mutex<Gpu<'a>>), Cpu(Mutex<Box<Text>>) }

/// The weights and what runs on them. `run` borrows `model`, so it is dropped first.
struct Core<'a> { run: std::mem::ManuallyDrop<Run<'a>>, model: *mut host::Model<'a>, slots: usize, multi: bool, mtp: bool }

// SAFETY: `model` is only read after the load, and `run` is behind a lock.
unsafe impl Send for Core<'_> {}
unsafe impl Sync for Core<'_> {}

impl Drop for Core<'_> {
    fn drop(&mut self) {
        if let Run::Gpu(g) = &*self.run && let Err(e) = g.lock().unwrap_or_else(|e| e.into_inner()).g.save_stats() { crate::say!("{e:#}"); }
        // SAFETY: neither is used again, `run` goes before the model it borrows, and `model` came from `Box::into_raw`.
        unsafe {
            std::mem::ManuallyDrop::drop(&mut self.run);
            drop(Box::from_raw(self.model));
        }
    }
}

pub struct Seq<'a> {
    core: Arc<Core<'a>>,
    tok: &'a Tokenizer,
    slot: usize,
    ctx: usize,
    dims: (usize, usize),
    /// The rows read, as a prefix cache knows them (an image's first row carries its hash).
    keys: Vec<u32>,
    /// The keys of the prompt being read and the ends of its stretches; empty for tokens that come without `open`.
    want: Vec<u32>,
    cuts: Vec<usize>,
    owner: u64,
    ahead: Option<Ahead>,
    /// The end of the stretch that `prepare` made room for.
    ready: usize,
    image: Option<vision::Prompt>,
    /// The tokens of the reply that were read, and the hidden row of the last one.
    fed: Vec<u32>,
    row: usize,
    drafter: Drafter,
}

/// `p` with the M-RoPE positions of its rows, and the keys of its rows.
fn placed(p: &Prompt) -> (vision::Prompt, Vec<u32>) {
    let mut v = vision::Prompt { ids: p.ids.clone(), ..Default::default() };
    let (mut at, mut hashes) = (0i32, vec![]);
    let text = |v: &mut vision::Prompt, to: usize, at: &mut i32| while v.positions.len() < to { v.positions.push([*at; 4]); *at += 1; };
    for (i, &(start, w, h)) in p.grids.iter().enumerate() {
        text(&mut v, start, &mut at);
        v.positions.extend((0..w * h).map(|k| [at, at + (k / w) as i32, at + (k % w) as i32, 0]));
        v.images.push(vision::ImageSpan { start, width: w, height: h });
        at += w.max(h) as i32;
        // The frames of a video share its hash.
        let of = p.images.iter().rposition(|x| x.0 <= start).unwrap_or(0);
        let first = p.grids.iter().position(|g| g.0 >= p.images[of].0).unwrap_or(i);
        hashes.push(p.images[of].1.wrapping_add((i - first) as u64 * 0x9e37_79b9_7f4a_7c15));
    }
    text(&mut v, p.ids.len(), &mut at);
    v.next_position = at;
    let keys = v.cache_keys(&hashes);
    (v, keys)
}

/// How many tokens of a reply the next turn's history repeats: templates trim its trailing whitespace.
fn kept(fed: &[u32], n: usize, fed_end: bool, tok: &Tokenizer) -> usize {
    if fed_end { return (n + 1).min(fed.len()); }
    let mut k = n.min(fed.len());
    while k > 0 && tok.decode(&fed[..k]).is_ok_and(|s| s.ends_with(char::is_whitespace)) { k -= 1; }
    k
}

/// What `g` drafts with, besides copies.
fn heads(g: &GpuModel) -> Option<Heads> {
    if g.has_dflash() { Some(Heads::own(Kind::DFlash, g.k)) }
    else if g.has_ext_draft() { Some(Heads::new(Kind::External, g.k)) }
    else { g.has_head().then(|| Heads::new(Kind::Mtp, g.k)) }
}

impl<'a> Seq<'a> {
    pub fn load(g: &'a Gguf, tok: &'a Tokenizer, o: &Opts) -> Result<Seq<'a>> {
        let mut flags = (*o.flags).clone();
        if o.ctx > 0 { flags.ctx = flags.ctx.max(o.ctx); }
        let aux = match super::load::open_mtp_gguf(flags.aux_model_path())? { Some(a) => Some(g.keep_companion(a)), None => None };
        let model = Box::into_raw(Box::new(flags.load_inference_model(g, aux)?));
        // SAFETY: `model` lives until `Core` drops it, after `run`.
        let m: &'a host::Model<'a> = unsafe { &*model };
        let run = match flags.runner(m, &o.model) {
            Ok(Loaded::Gpu(g)) => {
                Run::Gpu(Mutex::new(Gpu::new(g)))
            }
            Ok(Loaded::Cpu(t)) => Run::Cpu(Mutex::new(t)),
            // SAFETY: nothing borrows it any more.
            Err(e) => { drop(unsafe { Box::from_raw(model) }); return Err(e); }
        };
        let mut s = Seq::first(run, model, flags.mtp() > 0, flags.ctx, tok);
        // Snapshots to go back to are kept for one sequence.
        if s.core.slots == 1 && !matches!(&*s.core.run, Run::Cpu(_)) {
            let mut d = Drafter::default();
            if s.core.mtp { d.heads = s.gpu().and_then(|g| heads(&g.g)); }
            // Copies are not on by themselves: their snapshots take VRAM.
            d.copy(&crate::engine::ngram::NgramConfig { auto: false, ..flags.ngram_config()? }, s.dims.0, Some(tok))?;
            s.drafter = d;
        }
        Ok(s)
    }

    /// The first sequence of the loaded `run`, which borrows `model`.
    fn first(run: Run<'a>, model: *mut host::Model<'a>, mtp: bool, ctx: usize, tok: &'a Tokenizer) -> Seq<'a> {
        let (slots, multi, ctx) = match &run {
            Run::Gpu(g) => { let g = &g.lock().unwrap().g; (g.slots(), g.parts().count() > 1, g.ctx()) }
            Run::Cpu(_) => (1, false, ctx),
        };
        let core = Core { run: std::mem::ManuallyDrop::new(run), model, slots, multi, mtp };
        // SAFETY: `core` keeps it alive.
        let c = unsafe { &(*model).cfg };
        let dims = (c.n_vocab, c.n_embd);
        Seq::on(Arc::new(core), tok, 0, ctx, dims)
    }

    fn on(core: Arc<Core<'a>>, tok: &'a Tokenizer, slot: usize, ctx: usize, dims: (usize, usize)) -> Seq<'a> {
        Seq { core, tok, slot, ctx, dims, keys: vec![], want: vec![], cuts: vec![], owner: 0, ahead: None, ready: 0, image: None, fed: vec![], row: 0, drafter: Drafter::default() }
    }

    fn model(&self) -> &host::Model<'a> {
        // SAFETY: alive as long as `core`, and never written.
        unsafe { &*self.core.model }
    }

    /// The GPU model with this sequence's slot current; `None` on the CPU.
    fn gpu(&self) -> Option<MutexGuard<'_, Gpu<'a>>> {
        let Run::Gpu(g) = &*self.core.run else { return None };
        let mut g = g.lock().unwrap_or_else(|e| e.into_inner());
        g.g.use_slot(self.slot);
        g.g.owner = self.owner;
        Some(g)
    }

    fn cpu(&self) -> MutexGuard<'_, Box<Text>> {
        let Run::Cpu(c) = &*self.core.run else { unreachable!("asked for the CPU state of a GPU model") };
        c.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn read(&mut self, ids: &[u32], rows: Rows) -> Result<Vec<f32>> {
        let (a, b) = (self.keys.len(), self.keys.len() + ids.len());
        let ends = self.cuts.contains(&b);
        let ahead = self.ahead.is_some();
        let embs: Vec<&[Vec<f32>]> = match (&self.image, rows.prompt()) {
            (Some(v), Some(p)) => { let mut at = 0; v.images.iter().map(|s| { let r = &p.rows[at..at + s.n_tokens()]; at += s.n_tokens(); r }).collect() }
            _ => vec![],
        };
        let logits = if let Some(mut g) = self.gpu() {
            let g = &mut g.g;
            if let Some(v) = &self.image { g.prefill_image_range(v, &embs, a, b, &mut |_| Ok(()))? }
            else if self.want.is_empty() { g.prefill(ids)? }
            else if self.core.multi { g.prefill_with(ids, &mut |_| Ok(()))? }
            else if !ahead { g.stretch_steps(ids)? }
            else { g.stretch_read(ids)?; if ends { g.stretch_close()? } else { vec![] } }
        } else {
            let (mut t, m) = (self.cpu(), self.model());
            let st = &mut t.st;
            let l = match &self.image {
                Some(v) => vision::feed_prompt_part(m, st, v, &embs, a..b)?,
                None => rayon::scope(|_| m.prefill(st, ids, &mut crate::app::term::prefilled)),
            };
            t.fed(if self.want.is_empty() { ids } else { &self.want[a..b] });
            l
        };
        if self.want.is_empty() { self.keys.extend(ids); } else { self.keys.extend(&self.want[a..b]); }
        if ends { self.ahead = None; }
        Ok(logits)
    }

    /// The reply's next `toks` were read.
    fn fed(&mut self, toks: &[u32]) { self.keys.extend(toks); self.fed.extend(toks); }

    fn is_space(&self, toks: &[u32]) -> bool { self.tok.decode(toks).is_ok_and(|s| !s.is_empty() && s.trim().is_empty()) }
}

impl<'a> Model for Seq<'a> {
    const SAVES: bool = true;
    fn toks(&self) -> &[u32] { &self.keys }
    fn ctx(&self) -> usize { self.ctx }
    fn dims(&self) -> (usize, usize) { self.dims }
    fn reset(&mut self) {
        (self.ahead, self.image) = (None, None);
        for v in [&mut self.keys, &mut self.want, &mut self.fed] { v.clear(); }
        self.cuts.clear();
        self.row = 0;
        if let Some(mut g) = self.gpu() {
            let _ = g.g.pf_end();
            if let Err(e) = g.g.reset() { crate::say!("reset of slot {}: {e:#}", self.slot); }
            g.set_busy(self.slot, None);
            return;
        }
        self.cpu().clear();
    }
    fn chunk(&self) -> usize {
        if self.core.multi { return usize::MAX; }
        match self.gpu() {
            Some(g) => g.g.stretch_chunk().max(32),
            // The CPU reads the rows of an image prompt in one go.
            None if self.image.is_some() => usize::MAX,
            None => self.model().cpu_prefill_chunk(),
        }
    }
    fn prefill(&mut self, ids: &[u32], rows: Rows) -> Result<Vec<f32>> { self.read(ids, rows) }

    fn saved(&self, w: &Want) -> usize {
        let keys = if w.prompt.grids.is_empty() { None } else { Some(placed(w.prompt).1) };
        let keys = keys.as_deref().unwrap_or(&w.prompt.ids);
        let Some(g) = self.gpu() else { return 0 };
        let (saved, owner) = g.g.slot_saved(self.slot);
        if owner == w.owner && keys[..w.keep].starts_with(saved) { saved.len() } else { 0 }
    }
    fn open(&mut self, w: &Want) -> Result<(usize, Option<Vec<f32>>)> {
        ensure!(w.sys <= w.keep && w.keep < w.prompt.ids.len(), "marks {} and {} in a prompt of {} tokens", w.sys, w.keep, w.prompt.ids.len());
        self.owner = w.owner;
        (self.image, self.want) = if w.prompt.grids.is_empty() { (None, w.prompt.ids.clone()) } else { let (v, k) = placed(w.prompt); (Some(v), k) };
        self.cuts = vec![w.sys, w.keep, w.prompt.ids.len()];
        (self.fed, self.row, self.ahead, self.ready) = (vec![], 0, None, 0);
        let (n, ready) = if let Some(mut g) = self.gpu() {
            g.set_busy(self.slot, Some(false));
            (g.g.prompt_open(&self.want, w.keep, self.image.is_some())?, None)
        } else {
            self.cpu().open(w.owner, &self.want)
        };
        self.keys = self.want[..n].to_vec();
        Ok((n, ready))
    }
    /// Buffers and K/V for the stretch up to the next mark. Idle slots and then running ones give way.
    fn prepare(&mut self) -> Result<bool> {
        if self.image.is_some() || self.core.multi || self.keys.len() < self.ready { return Ok(true); }
        let Some(&end) = self.cuts.iter().find(|&&c| c > self.keys.len()) else { return Ok(true) };
        self.ahead = None;
        let ahead = {
            let Some(mut g) = self.gpu() else { return Ok(true) };
            loop {
                g.g.use_slot(self.slot);
                match g.g.stretch_open(&self.want[self.keys.len()..end]) {
                    Err(e) if e.is::<KvNoRoom>() => if !g.make_room(self.slot)? { return Ok(false); },
                    r => break r?,
                }
            }
        };
        (self.ahead, self.ready) = (ahead, end);
        Ok(true)
    }
    fn chunk_shared(&self) -> usize { self.chunk() }
    fn mark(&mut self, at: Mark) -> Result<()> {
        let next = self.image.as_ref().map(|v| v.next_position);
        if let Some(mut g) = self.gpu() {
            match at {
                Mark::Start => {}
                Mark::System => g.g.prompt_mark(&self.keys, true)?,
                Mark::History => g.g.prompt_mark(&self.keys, false)?,
                Mark::End(_) => { g.g.prompt_done(&self.keys, next)?; g.set_busy(self.slot, Some(true)); }
            }
        } else {
            match at { Mark::System => self.cpu().mark(None), Mark::End(l) => self.cpu().mark(Some(l)), _ => {} }
        }
        Ok(())
    }

    fn step(&mut self, id: u32) -> Result<Vec<f32>> {
        // Another slot may hold the VRAM of this one's K/V.
        if self.core.slots > 1 {
            let mut got = Seq::step_batch(&mut [&mut *self], &[Ask { id, greedy: false }])?;
            return match got.pop() { Some(Next::Logits(l)) => Ok(l), Some(Next::Failed(e)) => Err(e), _ => anyhow::bail!("slot {} did not run", self.slot) };
        }
        let mut row = self.row;
        let logits = if let Some(mut g) = self.gpu() { g.g.force_tokens(&[id], &mut row)? } else {
            let mut t = self.cpu();
            // Stay on the Rayon pool across layers: submitting each matrix from here would park and wake this thread
            // hundreds of times a token.
            let (m, st) = (self.model(), &mut t.st);
            let l = rayon::scope(|_| m.step(st, id));
            t.fed(&[id]);
            l
        };
        self.row = row;
        self.fed(&[id]);
        Ok(logits)
    }
    fn draft(&mut self, id: u32, room: usize, eos: &[u32], smp: &mut Sampler) -> Result<Option<Drafted>> {
        if self.core.slots > 1 { return Ok(None); }
        // Near the token limit whitespace may end the reply, and the next turn's history trims it: keep the state before
        // it, as the last drafts may not reach back that far.
        let mark = room <= 16 && !self.fed.is_empty() && self.is_space(&[id]) && (self.core.mtp || !self.drafter.copies())
            && !self.tok.decode(&self.fed[self.fed.len().saturating_sub(4)..])?.ends_with(char::is_whitespace);
        let mut d = std::mem::take(&mut self.drafter);
        let got = self.gpu().map(|mut g| -> Result<_> {
            if mark { g.g.mark_reply(self.fed.len(), self.row)?; }
            let mut t = Turn { g: &mut g.g, toks: &self.keys, row: self.row };
            let x = match d.draft(&mut t, id, room, eos, smp)? {
                // The pick on the GPU: only the token is copied back, not the logits.
                None if d.heads.is_some() || d.copies() || smp.is_greedy() => Some(t.check(id, &[], eos, smp)?.1),
                x => x,
            };
            Ok((x, t.row))
        });
        self.drafter = d;
        let Some((Some(x), row)) = got.transpose()? else { return Ok(None) };
        self.row = row;
        // The last one is picked, not read.
        self.fed(&[id]);
        self.fed(&x.toks[..x.toks.len() - 1]);
        Ok(Some(x))
    }
    fn drafts(&self) -> Drafts { self.drafter.drafts() }
    fn slots(&mut self, n: usize) -> Vec<Self> {
        (1..self.core.slots.min(n + 1)).map(|i| Seq::on(self.core.clone(), self.tok, i, self.ctx, self.dims)).collect()
    }
    fn step_batch(slots: &mut [&mut Self], asks: &[Ask]) -> Result<Vec<Next>> {
        crate::engine::forward::batch(slots, asks, |slots, asks| {
            let ids: Vec<usize> = slots.iter().map(|s| s.slot).collect();
            let Some(mut g) = slots[0].gpu() else { anyhow::bail!("the CPU runs one sequence") };
            g.step(&ids, asks).map(Some)
        }, |_, _| unreachable!(), |s, a, n| {
            if matches!(n, Next::Logits(_) | Next::Token(_)) { s.fed(&[a.id]); }
        })
    }
    /// Models with a batched forward read the prompts that fit in one of it.
    fn read_batch(slots: &mut [&mut Self], wants: &[Want]) -> Result<Vec<Vec<f32>>> {
        let got = {
            let Some(mut g) = slots[0].gpu() else { return Ok(vec![]) };
            let (cap, mut room) = (g.g.batch_cap(), g.g.batch_rows_max());
            let n = slots.iter().zip(wants).take(cap).take_while(|(s, w)| {
                let rows = w.prompt.ids.len() - s.keys.len();
                let fits = w.prompt.grids.is_empty() && rows <= room;
                room = room.saturating_sub(rows);
                fits
            }).count();
            if n < 2 { return Ok(vec![]); }
            let jobs: Vec<_> = slots.iter().zip(wants).take(n).map(|(s, w)| (s.slot, w.owner, &w.prompt.ids[..], w.sys, w.keep)).collect();
            let got = g.g.prefill_slots(&jobs, &mut |_| Ok(()));
            if got.is_ok() { for j in &jobs { g.set_busy(j.0, Some(true)); } }
            (got, n)
        };
        match got {
            (Ok(all), n) => {
                for (s, w) in slots.iter_mut().zip(wants).take(n) { s.keys = w.prompt.ids.clone(); }
                Ok(all.into_iter().map(|(l, _)| l).collect())
            }
            // The slots are empty now, and each prompt makes its own room.
            (Err(e), n) => { for s in &mut slots[..n] { (s.keys, s.ready) = (vec![], 0); } if e.is::<KvNoRoom>() { Ok(vec![]) } else { Err(e) } }
        }
    }
    fn finished(&mut self, n: usize, by_model: bool) {
        let fed = std::mem::take(&mut self.fed);
        let stopped = self.ahead.take().is_some();
        let _ = self.drafter.save();
        let Some(mut g) = self.gpu() else { return };
        if stopped { let _ = g.g.pf_end(); }
        g.set_busy(self.slot, None);
        if self.core.slots > 1 || fed.is_empty() { return; }
        let keep = kept(&fed, n, by_model && fed.len() > n, self.tok);
        if let Err(e) = g.g.keep_reply(&fed, self.row, fed.len() - keep) { crate::say!("reply cache: {e:#}"); }
    }
    fn experts(&self) -> Option<(usize, usize, usize)> {
        let c = &self.model().cfg;
        c.is_moe().then_some((c.n_layer, c.n_expert, 0))
    }
    fn expert_stats(&self) -> Option<ExpertStats> { self.gpu().map(|g| g.g.expert_stats()) }
    fn device(&self) -> (String, String, Option<(u64, u64)>) {
        let Some(g) = self.gpu() else { return ("cpu".into(), String::new(), None) };
        let vram = g.g.parts().try_fold((0, 0), |a, p| p.gpu.mem_info().ok().map(|(f, t)| (a.0 + (t - f) as u64, a.1 + t as u64)));
        (g.g.gpu.name().into(), g.g.parts().map(|p| p.gpu.device()).collect::<Vec<_>>().join(" + "), vram)
    }
    /// The encoder runs beside the other slots when it fits; else the expert cache lends the VRAM, and they wait.
    fn encoder_room<'m>(&self) -> Room<'m> where Self: 'm {
        let core = self.core.clone();
        Box::new(move |need, f| {
            if let Run::Gpu(g) = &*core.run && need > 0 {
                let mut g = g.lock().unwrap_or_else(|e| e.into_inner());
                if core.slots == 1 || g.g.gpu.mem_info()?.0 < need { return g.g.with_vram_room(need, f); }
            }
            f()
        })
    }
    fn slot_file(&mut self, op: &SlotOp, owner: u64) -> Option<Result<serde_json::Value>> {
        let s = self.slot;
        let r = {
            let mut g = self.gpu()?;
            let t = std::time::Instant::now();
            let ms = || t.elapsed().as_secs_f64() * 1e3;
            let name = |p: &std::path::Path| p.file_name().unwrap_or_default().to_string_lossy().into_owned();
            match op {
                SlotOp::Save(p) => g.g.save_slot(s, p).map(|(n, bytes)| serde_json::json!({"filename": name(p), "n_saved": n, "n_written": bytes, "timings": {"save_ms": ms()}})),
                SlotOp::Restore(p) => g.g.restore_slot(s, p, owner)
                    .map(|n| serde_json::json!({"filename": name(p), "n_restored": n, "n_read": std::fs::metadata(p).map_or(0, |m| m.len()), "timings": {"restore_ms": ms()}})),
                SlotOp::Erase => g.g.erase_slot(s).map(|n| serde_json::json!({"n_erased": n})),
            }
        };
        let saved = self.gpu().map(|g| g.g.slot_saved(s).0.to_vec()).unwrap_or_default();
        self.keys = saved;
        Some(r)
    }
    fn reserve_vram(&mut self, bytes: Option<usize>) -> Option<Result<serde_json::Value>> { Some(self.gpu()?.g.vram_reserve(bytes)) }
    fn describe(&self) -> String { let c = &self.model().cfg; format!("{}: {} layers, {} experts ({} used)", c.arch, c.n_layer, c.n_expert, c.n_expert_used) }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// `n` sequences on `g`.
    fn seqs<'a>(g: GpuModel<'a>, m: host::Model<'a>, tok: &'a Tokenizer, n: usize) -> Vec<Seq<'a>> {
        let model = Box::into_raw(Box::new(m));
        let mut s = Seq::first(Run::Gpu(Mutex::new(Gpu::new(Box::new(g)))), model, false, 0, tok);
        let mut all = s.slots(n - 1);
        all.insert(0, s);
        all
    }

    /// Prompts read together give the logits of prompts read alone, and so does the step after them.
    #[test]
    fn cuda_prompts_read_together_match_prompts_read_alone() {
        if !crate::backend::cuda::present() { return; }
        let path = crate::models::qwen::gpu::tiny_qwen3("read_batch");
        let mut g = Gguf::open(&path.0).unwrap();
        g.hf_tokenizer_json = Some(br#"{"version":"1.0","added_tokens":[],"model":{"type":"WordLevel","vocab":{"a":0},"unk_token":"a"}}"#.to_vec());
        let g: &Gguf = Box::leak(Box::new(g));
        let tok: &Tokenizer = Box::leak(Box::new(Tokenizer::from_gguf(g).unwrap()));
        let prompts: Vec<Prompt> = (0..5u32).map(|i| { let mut p = Prompt::default(); p.ids = (0..9 + 7 * i).map(|k| (k * k + i * 5 + 1) % 16).collect(); p }).collect();
        let want = |i: usize| Want { prompt: &prompts[i], owner: 1, sys: 2, keep: 5 + i };
        let run = |together: bool| {
            // `Seq` owns the model it runs on; the GPU part borrows a second, leaked copy.
            let m: &'static host::Model<'static> = Box::leak(Box::new(host::Model::exact(g).unwrap()));
            let gm = GpuModel::load_slots(m, crate::backend::open(Some("cuda"), 0).unwrap(), 128, 64, 0, 5).unwrap();
            assert!(gm.batch_cap() >= 5);
            let mut s = seqs(gm, host::Model::exact(g).unwrap(), tok, 5);
            for (i, x) in s.iter_mut().enumerate() { assert_eq!(x.open(&want(i)).unwrap().0, 0); x.mark(Mark::Start).unwrap(); }
            let mut all: Vec<Vec<f32>> = vec![];
            if together {
                let wants: Vec<Want> = (0..5).map(want).collect();
                all = Seq::read_batch(&mut s.iter_mut().collect::<Vec<_>>(), &wants).unwrap();
                assert!(all.len() >= 2, "{} read together", all.len());
            }
            for i in all.len()..5 {
                let (mut pos, w) = (0, want(i));
                all.push(loop {
                    assert!(s[i].prepare().unwrap());
                    let (p, l) = crate::engine::read_part(&mut s[i], &w, pos, 64).unwrap();
                    pos = p;
                    if let Some(l) = l { break l; }
                });
            }
            for x in &mut s { all.push(x.step(3).unwrap()); }
            all
        };
        let (a, b) = (run(true), run(false));
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            let d = x.iter().zip(y).fold(0f32, |d, (x, y)| d.max((x - y).abs()));
            let range = y.iter().fold(0f32, |m, x| m.max(x.abs()));
            assert!(range > 1e-3 && d <= 1e-3 * range.max(1.0), "row {i}: {d} of {range}");
        }
    }
}
