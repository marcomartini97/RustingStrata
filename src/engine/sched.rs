//! Continuous batching: requests wait in a queue, take an idle sequence, read their prompts a chunk at a time in turn and
//! decode together. There is no thread of its own: one of the waiting requests runs the next tick.
use super::{Model, Part, prompt::Prompt, steer::{Decoder, Took}};
use crate::{serve::{SlotSnapshot, Stats, StepFailed}, tokenizer::Tokenizer};
use anyhow::Result;
use std::{collections::VecDeque, sync::{Arc, Mutex, atomic::{AtomicBool, AtomicU64, Ordering::Relaxed}, mpsc::Sender}};

/// What a request hears of its reply.
pub enum Event {
    Read { cached: usize, read: usize },
    Prefilled { cached: usize, secs: f64 },
    Pieces(Vec<(Part, String)>),
    Done { completion: usize, by_model: bool, drafts: super::Drafts },
    Failed(anyhow::Error),
}

pub struct Request {
    pub owner: u64,
    pub prompt: Prompt,
    pub max: usize,
    pub decoder: Decoder,
    pub effort: (Option<String>, bool),
    pub cancel: Arc<AtomicBool>,
    pub tx: Sender<Event>,
}

/// A sequence, the client whose tokens it holds, the images among them and when it last answered.
struct Slot<M> { model: M, owner: Option<u64>, images: Vec<(usize, u64)>, used: u64, busy: bool }

struct Reading { slot: usize, r: Request, keep: usize, pos: usize, ready: Option<Vec<f32>>, t0: std::time::Instant }

struct Decoding { slot: usize, last: u32, r: Request, drafts: (usize, usize) }

struct State<M> { slots: Vec<Slot<M>>, reading: VecDeque<Reading>, active: Vec<Decoding> }

struct Queue { incoming: VecDeque<Request>, leader: bool }

pub struct Sched<M> { queue: Mutex<Queue>, state: Mutex<State<M>>, clock: AtomicU64, stats: Arc<Mutex<Stats>> }

/// Gives the turn back, also when a tick panics.
struct Lead<'s, M>(&'s Sched<M>);
impl<M> Drop for Lead<'_, M> {
    fn drop(&mut self) { self.0.queue.lock().unwrap().leader = false; }
}

/// The idle slot (`None`: busy) for `owner`, from each one's owner, the prompt tokens it would save and when it last answered:
/// the one that saves the most, else the least recently used, so other conversations keep their caches.
fn pick(idle: &[Option<(Option<u64>, usize, u64)>], owner: u64) -> Option<usize> {
    idle.iter().enumerate().filter_map(|(i, s)| s.map(|(o, reuse, used)| (i, if o == Some(owner) { reuse } else { 0 }, used)))
        .max_by(|a, b| a.1.cmp(&b.1).then(b.2.cmp(&a.2))).map(|(i, ..)| i)
}

/// While other replies wait for their next token, a prompt is read in chunks of at most this.
const SHORT_CHUNK: usize = 512;

impl<M: Model> Sched<M> {
    pub fn new(models: Vec<M>, stats: Arc<Mutex<Stats>>) -> Self {
        stats.lock().unwrap().slot_list = models.iter().enumerate().map(|(id, m)| SlotSnapshot {
            id, n_ctx: m.ctx(), is_processing: false, n_prompt_tokens: 0, n_prompt_tokens_processed: 0,
            n_ctx_processed: 0, n_cache_tokens: 0, owner: 0, search_start: 0, n_evaluated_tokens: 0,
        }).collect();
        let slots = models.into_iter().map(|model| Slot { model, owner: None, images: vec![], used: 0, busy: false }).collect();
        Sched {
            queue: Mutex::new(Queue { incoming: VecDeque::new(), leader: false }),
            state: Mutex::new(State { slots, reading: VecDeque::new(), active: vec![] }),
            clock: AtomicU64::new(0),
            stats,
        }
    }

    pub fn push(&self, r: Request) { self.queue.lock().unwrap().incoming.push_back(r); }

    /// Runs one tick through `run`, unless another request is at it.
    pub fn lead(&self, tok: &Tokenizer, run: impl FnOnce(&mut dyn FnMut())) -> bool {
        if std::mem::replace(&mut self.queue.lock().unwrap().leader, true) { return false; }
        let _lead = Lead(self);
        run(&mut || self.tick(tok));
        true
    }

    fn on_slot(&self, id: usize, f: impl FnOnce(&mut Stats, usize)) { f(&mut self.stats.lock().unwrap(), id) }

    fn release(&self, st: &mut State<M>, id: usize, reset: bool) {
        let s = &mut st.slots[id];
        if reset { s.model.reset(); s.images.clear(); }
        s.model.finished();
        s.used = self.clock.fetch_add(1, Relaxed) + 1;
        s.busy = false;
        let n = s.model.toks().len();
        self.on_slot(id, |x, id| {
            let s = &mut x.slot_list[id];
            (s.is_processing, s.n_cache_tokens, s.n_ctx_processed) = (false, n, n);
        });
    }

    fn done(&self, st: &mut State<M>, d: Decoding, by_model: bool) {
        let drafts = st.slots[d.slot].model.drafts().and_then(|(kind, p, a)| crate::serve::draft_delta(kind, d.drafts, (p, a)));
        let _ = d.r.tx.send(Event::Done { completion: d.r.decoder.n, by_model, drafts });
        self.release(st, d.slot, false);
    }

    fn admit(&self, st: &mut State<M>) {
        while st.slots.iter().any(|s| !s.busy) {
            let Some(r) = self.queue.lock().unwrap().incoming.pop_front() else { return };
            if r.cancel.load(Relaxed) { continue; }
            let reuse = |s: &Slot<M>| {
                let n = s.model.reusable(&r.prompt.ids);
                if r.prompt.same_images(n, &s.images) { n } else { 0 }
            };
            let idle: Vec<_> = st.slots.iter().map(|s| (!s.busy).then(|| (s.owner, reuse(s), s.used))).collect();
            let id = pick(&idle, r.owner).unwrap();
            let s = &mut st.slots[id];
            s.busy = true;
            // Before the look at what can stay: another effort can empty the sequence.
            s.model.set_effort(r.effort.0.as_deref(), r.effort.1);
            let mine = s.owner == Some(r.owner) && reuse(s) > 0;
            let (keep, ready) = if mine { s.model.resume(&r.prompt.ids) } else { s.model.reset(); (0, None) };
            if ready.is_none() { s.model.mark(None); }
            (s.owner, s.images) = (Some(r.owner), r.prompt.images.clone());
            let fresh = r.prompt.ids.len() - keep;
            crate::term::add_prefill_total(fresh);
            crate::term::add_prefill_cached(keep);
            self.on_slot(id, |x, id| {
                x.start_prefill(fresh);
                x.slot_list[id].begin(r.owner, fresh);
                x.slot_list[id].n_cache_tokens = keep;
            });
            let _ = r.tx.send(Event::Read { cached: keep, read: 0 });
            st.reading.push_back(Reading { slot: id, keep, pos: keep, ready, r, t0: std::time::Instant::now() });
        }
    }

    /// One chunk of one prompt, so that new requests, other prompts and cancels wait for a chunk at most.
    fn read(&self, st: &mut State<M>, tok: &Tokenizer) {
        let Some(mut j) = st.reading.pop_front() else { return };
        // What a cancelled prompt has read so far stays: a retry continues from there.
        if j.r.cancel.load(Relaxed) { return self.release(st, j.slot, false); }
        let m = &mut st.slots[j.slot].model;
        let total = j.r.prompt.ids.len();
        let mut logits = match j.ready.take() {
            Some(l) => { j.pos = total; l }
            None => {
                let chunk = if st.active.is_empty() { m.chunk() } else { m.chunk().min(SHORT_CHUNK) }.max(1);
                let end = j.pos.saturating_add(chunk).min(total);
                let (ids, rows) = (&j.r.prompt.ids[j.pos..end], j.r.prompt.rows(j.pos, end));
                let read = if end < total { m.prefill_part(ids, rows).map(|()| vec![]) } else { m.prefill(ids, rows) };
                match read {
                    Ok(l) => { j.pos = end; if end == total { m.mark(Some(&l)); } l }
                    Err(e) => {
                        let _ = j.r.tx.send(Event::Failed(e.context(StepFailed)));
                        return self.release(st, j.slot, true);
                    }
                }
            }
        };
        let read = j.pos - j.keep;
        self.on_slot(j.slot, |x, id| { x.slot_list[id].advance(read); x.slot_list[id].n_cache_tokens = j.pos; });
        let _ = j.r.tx.send(Event::Read { cached: j.keep, read });
        if j.pos < total { return st.reading.push_back(j); }
        let secs = j.t0.elapsed().as_secs_f64();
        self.on_slot(j.slot, |x, _| x.finish_prefill(read, secs));
        let _ = j.r.tx.send(Event::Prefilled { cached: j.keep, secs });
        let drafts = m.drafts().map_or((0, 0), |d| (d.1, d.2));
        let d = Decoding { slot: j.slot, last: 0, r: j.r, drafts };
        if d.r.max == 0 { return self.done(st, d, false); }
        self.took(st, tok, d, |d, out| d.r.decoder.pick(tok, &mut logits, out));
    }

    /// Takes a token of `d` with `f`; `d` goes on in `active` unless its reply is over.
    fn took(&self, st: &mut State<M>, tok: &Tokenizer, mut d: Decoding, f: impl FnOnce(&mut Decoding, &mut super::reply::Sink) -> Took) -> bool {
        let mut pieces = vec![];
        let n = d.r.decoder.n;
        let took = f(&mut d, &mut |p, s: &str| { pieces.push((p, s.to_string())); true });
        self.stats.lock().unwrap().live_tokens += d.r.decoder.n - n;
        let over = !matches!(took, Took::Token(_)) || d.r.decoder.n >= d.r.max || d.r.cancel.load(Relaxed);
        if over { d.r.decoder.finish(tok, &mut |p, s: &str| { pieces.push((p, s.to_string())); true }); }
        let gone = d.r.tx.send(Event::Pieces(pieces)).is_err();
        if over || gone { self.done(st, d, matches!(took, Took::End)); return false; }
        if let Took::Token(t) = took { d.last = t; }
        st.active.push(d);
        true
    }

    /// A step of all replies at once, or of a lone one with drafts.
    fn step(&self, st: &mut State<M>, tok: &Tokenizer) {
        for i in (0..st.active.len()).rev() {
            if st.active[i].r.cancel.load(Relaxed) { let d = st.active.swap_remove(i); self.done(st, d, false); }
        }
        let mut active = std::mem::take(&mut st.active);
        if active.is_empty() { return; }
        let stepped: Result<Vec<Vec<f32>>> = if let [d] = &mut active[..] {
            let m = &mut st.slots[d.slot].model;
            match d.r.decoder.draft(m, d.last, d.r.max - d.r.decoder.n) {
                Ok(Some(x)) => {
                    let mut d = active.pop().unwrap();
                    for t in x.toks {
                        if !self.took(st, tok, d, |d, out| d.r.decoder.take(tok, t, out)) { return; }
                        d = st.active.pop().unwrap();
                    }
                    match x.logits {
                        Some(mut l) => { self.took(st, tok, d, |d, out| d.r.decoder.pick(tok, &mut l, out)); }
                        None => st.active.push(d),
                    }
                    return;
                }
                Ok(None) => m.step(d.last).map(|l| vec![l]),
                Err(e) => Err(e),
            }
        } else {
            active.sort_by_key(|d| d.slot);
            let ids: Vec<u32> = active.iter().map(|d| d.last).collect();
            let mut models: Vec<&mut M> = st.slots.iter_mut().enumerate()
                .filter(|(i, _)| active.binary_search_by_key(i, |d| d.slot).is_ok()).map(|(_, s)| &mut s.model).collect();
            M::step_batch(&mut models, &ids)
        };
        match stepped {
            Ok(all) => for (d, mut l) in active.into_iter().zip(all) { self.took(st, tok, d, |d, out| d.r.decoder.pick(tok, &mut l, out)); },
            // These sequences are lost. The queued requests and the prompts being read go on.
            Err(e) => {
                crate::say!("a decode step of {} requests failed: {e:#}", active.len());
                for d in active {
                    let _ = d.r.tx.send(Event::Failed(crate::serve::copy_err(&e).context(StepFailed)));
                    self.release(st, d.slot, true);
                }
            }
        }
    }

    fn tick(&self, tok: &Tokenizer) {
        let mut st = self.state.lock().unwrap();
        self.admit(&mut st);
        self.read(&mut st, tok);
        self.step(&mut st, tok);
    }
}

#[test]
fn pick_most_reuse_else_least_recent() {
    assert_eq!(pick(&[Some((Some(7), 2, 5)), Some((Some(7), 3, 1)), None], 7), Some(1));
    // Another owner's cache is worth nothing: the oldest is replaced.
    assert_eq!(pick(&[Some((Some(7), 2, 5)), Some((Some(8), 3, 1))], 9), Some(1));
    assert_eq!(pick(&[Some((Some(7), 0, 5)), Some((None, 0, 0)), Some((Some(7), 0, 3))], 7), Some(1));
    assert_eq!(pick(&[None, None], 7), None);
}
