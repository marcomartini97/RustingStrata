//! Continuous batching: requests wait in a queue, take an idle sequence, read their prompts a chunk at a time in turn and
//! decode together. There is no thread of its own: one of the waiting requests runs the next tick.
use super::{Ask, Mark, Model, Next, Part, Want, run::read_part, prompt::Prompt, steer::{Decoder, Took}};
use crate::{server::http::{SlotSnapshot, Stats, StepFailed}, text::tokenizer::Tokenizer};
use anyhow::Result;
use std::{collections::VecDeque, sync::{Arc, Mutex, atomic::{AtomicBool, AtomicU64, Ordering::Relaxed}, mpsc::Sender}, time::{Duration, Instant}};

/// What a request hears of its reply.
pub enum Event {
    Read { cached: usize, read: usize },
    Prefilled { cached: usize, secs: f64 },
    Pieces(Vec<(Part, String)>),
    Done { completion: usize, by_model: bool, drafts: super::Drafts, experts: Option<(usize, usize)> },
    Failed(anyhow::Error),
}

pub struct Request {
    pub owner: u64,
    pub prompt: Prompt,
    /// Tokens of the system prompt and of the history (`Want`).
    pub sys: usize,
    pub keep: usize,
    pub max: usize,
    pub decoder: Decoder,
    pub effort: (Option<String>, bool),
    pub cancel: Arc<AtomicBool>,
    pub tx: Sender<Event>,
}

/// A sequence, the client whose tokens it holds, the images among them and when it last answered.
struct Slot<M> { model: M, owner: Option<u64>, images: Vec<(usize, u64)>, used: u64, busy: bool }

struct Reading { slot: usize, r: Request, keep: usize, pos: usize, ready: Option<Vec<f32>>, t0: Instant, base: Base }

/// The model's counters when a request began: expert hits and misses, drafts proposed and accepted.
#[derive(Clone, Copy)]
struct Base { experts: Option<(usize, usize)>, drafts: (usize, usize) }

impl Base {
    fn of(m: &impl Model) -> Base {
        Base { experts: m.expert_stats().filter(|s| s.cached).map(|s| (s.hits, s.misses)), drafts: m.drafts().map_or((0, 0), |d| (d.1, d.2)) }
    }
}

struct Decoding { slot: usize, last: u32, r: Request, base: Base }

/// `owed`: the time prompts took from the running replies, which decode for as long before the next chunk.
struct State<M> { slots: Vec<Slot<M>>, reading: VecDeque<Reading>, active: Vec<Decoding>, owed: Duration }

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

/// The waiting request, by its owner, that goes next: the first of the client with the fewest `running`.
fn turn(waiting: impl Iterator<Item = u64>, running: impl Fn(u64) -> usize) -> Option<usize> {
    waiting.enumerate().min_by_key(|&(_, o)| running(o)).map(|(i, _)| i)
}

impl<M: Model> Sched<M> {
    pub fn new(models: Vec<M>, stats: Arc<Mutex<Stats>>) -> Self {
        stats.lock().unwrap().slot_list = models.iter().enumerate().map(|(id, m)| SlotSnapshot {
            id, n_ctx: m.ctx(), is_processing: false, n_prompt_tokens: 0, n_prompt_tokens_processed: 0,
            n_ctx_processed: 0, n_cache_tokens: 0, owner: 0, search_start: 0, n_evaluated_tokens: 0,
        }).collect();
        let slots = models.into_iter().map(|model| Slot { model, owner: None, images: vec![], used: 0, busy: false }).collect();
        Sched {
            queue: Mutex::new(Queue { incoming: VecDeque::new(), leader: false }),
            state: Mutex::new(State { slots, reading: VecDeque::new(), active: vec![], owed: Duration::ZERO }),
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

    /// Runs `f` on the idle sequence `id` between two ticks.
    pub fn on_idle<R>(&self, id: usize, f: impl FnOnce(&mut M) -> R) -> Result<R> {
        let mut st = self.state.lock().unwrap();
        let s = st.slots.get_mut(id).ok_or_else(|| anyhow::anyhow!("no slot {id}"))?;
        anyhow::ensure!(!s.busy, "slot {id} is busy");
        let r = f(&mut s.model);
        let (n, owner) = (s.model.toks().len(), s.owner.unwrap_or(0));
        self.on_slot(id, |x, id| { let s = &mut x.slot_list[id]; (s.n_cache_tokens, s.n_ctx_processed, s.owner) = (n, n, owner); });
        Ok(r)
    }

    /// Runs `f` on the first sequence, busy or not, for what they all share.
    pub fn shared<R>(&self, f: impl FnOnce(&mut M) -> R) -> R { f(&mut self.state.lock().unwrap().slots[0].model) }

    fn on_slot(&self, id: usize, f: impl FnOnce(&mut Stats, usize)) { f(&mut self.stats.lock().unwrap(), id) }

    fn release(&self, st: &mut State<M>, id: usize, reset: bool, reply: (usize, bool)) {
        let s = &mut st.slots[id];
        if reset { s.model.reset(); s.images.clear(); }
        s.model.finished(reply.0, reply.1);
        s.used = self.clock.fetch_add(1, Relaxed) + 1;
        s.busy = false;
        let n = s.model.toks().len();
        self.on_slot(id, |x, id| {
            let s = &mut x.slot_list[id];
            (s.is_processing, s.n_cache_tokens, s.n_ctx_processed) = (false, n, n);
            x.busy = x.busy.saturating_sub(1);
            x.finish_request();
        });
    }

    fn done(&self, st: &mut State<M>, d: Decoding, by_model: bool) {
        let m = &st.slots[d.slot].model;
        let drafts = m.drafts().and_then(|(kind, p, a)| crate::server::http::draft_delta(kind, d.base.drafts, (p, a)));
        let experts = d.base.experts.zip(Base::of(m).experts).map(|(a, b)| (b.0 - a.0, b.1 - a.1)).filter(|e| e.0 + e.1 > 0);
        let _ = d.r.tx.send(Event::Done { completion: d.r.decoder.n, by_model, drafts, experts });
        self.release(st, d.slot, false, (d.r.decoder.n, by_model));
    }

    fn admit(&self, st: &mut State<M>) {
        while st.slots.iter().any(|s| !s.busy) {
            let r = {
                let q = &mut self.queue.lock().unwrap().incoming;
                q.retain(|r| !r.cancel.load(Relaxed));
                let running = |o| st.slots.iter().filter(|s| s.busy && s.owner == Some(o)).count();
                let Some(i) = turn(q.iter().map(|r| r.owner), running) else { return };
                q.remove(i).unwrap()
            };
            let want = Want { prompt: &r.prompt, owner: r.owner, sys: r.sys, keep: r.keep };
            let reuse = |s: &Slot<M>| {
                if M::SAVES { return s.model.saved(&want); }
                let n = s.model.reusable(&r.prompt.ids);
                if r.prompt.same_images(n, &s.images) { n } else { 0 }
            };
            let idle: Vec<_> = st.slots.iter().map(|s| (!s.busy).then(|| (if M::SAVES { Some(r.owner) } else { s.owner }, reuse(s), s.used))).collect();
            let id = pick(&idle, r.owner).unwrap();
            let s = &mut st.slots[id];
            s.busy = true;
            // Before the look at what can stay: another effort can empty the sequence.
            s.model.set_effort(r.effort.0.as_deref(), r.effort.1);
            let mine = M::SAVES || s.owner == Some(r.owner) && reuse(s) > 0;
            let opened = if mine { s.model.open(&want) } else { s.model.reset(); Ok((0, None)) };
            let opened = opened.and_then(|o| if o.1.is_none() { s.model.mark(Mark::Start).map(|()| o) } else { Ok(o) });
            s.owner = Some(r.owner);
            let (keep, ready) = match opened {
                Ok(o) => o,
                Err(e) => {
                    self.stats.lock().unwrap().busy += 1; // `release` takes it back
                    let _ = r.tx.send(Event::Failed(e.context(StepFailed))); self.release(st, id, true, (0, false)); continue; }
            };
            s.images = r.prompt.images.clone();
            let base = Base::of(&s.model);
            let fresh = r.prompt.ids.len() - keep;
            crate::app::term::add_prefill_total(fresh);
            crate::app::term::add_prefill_cached(keep);
            self.on_slot(id, |x, id| {
                if x.busy == 0 { x.live_tokens = 0; }
                x.busy += 1;
                x.start_prefill(fresh);
                x.slot_list[id].begin(r.owner, fresh);
                x.slot_list[id].n_cache_tokens = keep;
            });
            let _ = r.tx.send(Event::Read { cached: keep, read: 0 });
            st.reading.push_back(Reading { slot: id, keep, pos: keep, ready, r, base, t0: Instant::now() });
        }
    }

    /// The new prompts that the model reads together.
    fn read_batch(&self, st: &mut State<M>, tok: &Tokenizer) {
        let new: Vec<usize> = (0..st.reading.len()).filter(|&i| {
            let j = &st.reading[i];
            j.ready.is_none() && j.pos == j.keep && !j.r.cancel.load(Relaxed)
        }).collect();
        if new.len() < 2 { return; }
        let t = Instant::now();
        let mut models: Vec<Option<&mut M>> = st.slots.iter_mut().map(|s| Some(&mut s.model)).collect();
        let mut models: Vec<&mut M> = new.iter().map(|&i| models[st.reading[i].slot].take().unwrap()).collect();
        let wants: Vec<Want> = new.iter().map(|&i| { let r = &st.reading[i].r; Want { prompt: &r.prompt, owner: r.owner, sys: r.sys, keep: r.keep } }).collect();
        let read = M::read_batch(&mut models, &wants);
        for (m, &i) in models.iter().zip(&new) { st.reading[i].pos = m.toks().len(); }
        let logits = read.unwrap_or_else(|e| { crate::say!("reading {} prompts together: {e:#}; one by one instead", new.len()); vec![] });
        if logits.is_empty() { return; }
        if !st.active.is_empty() { st.owed = t.elapsed(); }
        let done: Vec<Reading> = new[..logits.len()].iter().rev().map(|&i| st.reading.remove(i).unwrap()).collect();
        for (j, l) in done.into_iter().rev().zip(logits) { self.was_read(st, tok, j, l); }
    }

    /// One chunk of one prompt, so that new requests, other prompts and cancels wait for a chunk at most.
    fn read(&self, st: &mut State<M>, tok: &Tokenizer) {
        let Some(mut j) = st.reading.pop_front() else { return };
        // What a cancelled prompt has read so far stays: a retry continues from there.
        if j.r.cancel.load(Relaxed) { return self.release(st, j.slot, false, (0, false)); }
        let (t, waiting) = (Instant::now(), !st.active.is_empty());
        let m = &mut st.slots[j.slot].model;
        let total = j.r.prompt.ids.len();
        let logits = match j.ready.take() {
            Some(l) => { j.pos = total; l }
            None => {
                let want = Want { prompt: &j.r.prompt, owner: j.r.owner, sys: j.r.sys, keep: j.r.keep };
                let read = match m.prepare() {
                    Ok(true) => read_part(m, &want, j.pos, if waiting { m.chunk_shared() } else { m.chunk() }),
                    // It goes on when one of the others is done.
                    Ok(false) if waiting || !st.reading.is_empty() => return st.reading.push_back(j),
                    Ok(false) => Err(anyhow::anyhow!("no VRAM for the K/V of this prompt")),
                    Err(e) => Err(e),
                };
                match read {
                    Ok((end, l)) => { j.pos = end; l.unwrap_or_default() }
                    Err(e) => {
                        let _ = j.r.tx.send(Event::Failed(e.context(StepFailed)));
                        return self.release(st, j.slot, true, (0, false));
                    }
                }
            }
        };
        if waiting { st.owed = t.elapsed(); }
        let read = j.pos - j.keep;
        self.on_slot(j.slot, |x, id| { x.slot_list[id].advance(read); x.slot_list[id].n_cache_tokens = j.pos; });
        let _ = j.r.tx.send(Event::Read { cached: j.keep, read });
        if j.pos < total { return st.reading.push_back(j); }
        self.was_read(st, tok, j, logits);
    }

    /// The reply to the prompt `j` begins.
    fn was_read(&self, st: &mut State<M>, tok: &Tokenizer, j: Reading, mut logits: Vec<f32>) {
        let read = j.r.prompt.ids.len() - j.keep;
        let secs = j.t0.elapsed().as_secs_f64();
        self.on_slot(j.slot, |x, _| x.finish_prefill(read, secs));
        let _ = j.r.tx.send(Event::Prefilled { cached: j.keep, secs });
        let d = Decoding { slot: j.slot, last: 0, r: j.r, base: j.base };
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
        let stepped: Result<Vec<Next>> = if let [d] = &mut active[..] {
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
                Ok(None) => m.step(d.last).map(|l| vec![Next::Logits(l)]),
                Err(e) => Err(e),
            }
        } else {
            active.sort_by_key(|d| d.slot);
            let asks: Vec<Ask> = active.iter().map(|d| Ask { id: d.last, greedy: d.r.decoder.greedy() }).collect();
            let mut models: Vec<&mut M> = st.slots.iter_mut().enumerate()
                .filter(|(i, _)| active.binary_search_by_key(i, |d| d.slot).is_ok()).map(|(_, s)| &mut s.model).collect();
            M::step_batch(&mut models, &asks)
        };
        match stepped {
            Ok(all) => for (d, next) in active.into_iter().zip(all) {
                if matches!(next, Next::Wait) { st.active.push(d); continue; }
                if let Next::Failed(e) = next {
                    let _ = d.r.tx.send(Event::Failed(e.context(StepFailed)));
                    self.release(st, d.slot, true, (0, false));
                    continue;
                }
                self.took(st, tok, d, |d, out| match next {
                    Next::Logits(mut l) => d.r.decoder.pick(tok, &mut l, out),
                    Next::Token(t) => d.r.decoder.take(tok, t, out),
                    Next::Wait | Next::Failed(_) => unreachable!(),
                });
            },
            // These sequences are lost. The queued requests and the prompts being read go on.
            Err(e) => {
                crate::say!("a decode step of {} requests failed: {e:#}", active.len());
                for d in active {
                    let _ = d.r.tx.send(Event::Failed(crate::server::http::copy_err(&e).context(StepFailed)));
                    self.release(st, d.slot, true, (0, false));
                }
            }
        }
    }

    fn tick(&self, tok: &Tokenizer) {
        let mut st = self.state.lock().unwrap();
        self.admit(&mut st);
        if st.active.is_empty() || st.owed.is_zero() { st.owed = Duration::ZERO; self.read_batch(&mut st, tok); if st.owed.is_zero() { self.read(&mut st, tok); } }
        let t = Instant::now();
        self.step(&mut st, tok);
        st.owed = st.owed.saturating_sub(t.elapsed());
    }
}

#[test]
fn the_client_with_the_fewest_replies_goes_next() {
    let running = |o| [2, 0, 1][o as usize];
    assert_eq!(turn([0, 2, 1, 1].into_iter(), running), Some(2));
    assert_eq!(turn([0, 0].into_iter(), running), Some(0));
    assert_eq!(turn([].into_iter(), running), None);
}

#[test]
fn pick_most_reuse_else_least_recent() {
    assert_eq!(pick(&[Some((Some(7), 2, 5)), Some((Some(7), 3, 1)), None], 7), Some(1));
    // Another owner's cache is worth nothing: the oldest is replaced.
    assert_eq!(pick(&[Some((Some(7), 2, 5)), Some((Some(8), 3, 1))], 9), Some(1));
    assert_eq!(pick(&[Some((Some(7), 0, 5)), Some((None, 0, 0)), Some((Some(7), 0, 3))], 7), Some(1));
    assert_eq!(pick(&[None, None], 7), None);
}
