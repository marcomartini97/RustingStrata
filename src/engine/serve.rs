//! The chat endpoint: one handler a sequence, all on one [`Sched`].
use super::{Arch, Calls, Model, Opts, Part, Turn, prompt::Images, sched::{Event, Request, Sched}, steer::{Decoder, Steer}};
use crate::{chat::Hold, gguf::Gguf, ops::Sampler, serve::{ChatRequest, Done, Stats}, tokenizer::Tokenizer};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::{io::Write, net::TcpStream, sync::{Arc, Mutex, atomic::{AtomicBool, AtomicU64, Ordering::Relaxed}, mpsc::RecvTimeoutError}, time::{Duration, Instant}};

/// Answers one chat request at a time.
pub type Worker<'a> = Box<dyn FnMut(&mut TcpStream, &ChatRequest) -> Result<Done> + Send + 'a>;

/// The request's sampling fields over the server's sampler, its seed (else the server's, else the clock) and grammar.
/// `name` keys the cache of DRY's breaker tokens.
pub(super) fn request_sampler(smp: &Sampler, q: &ChatRequest, tok: &Tokenizer, name: &str, seed: Option<u64>) -> Result<Sampler> {
    let mut smp = smp.clone();
    fn set<T: Copy>(to: &mut T, from: Option<T>) { if let Some(v) = from { *to = v; } }
    set(&mut smp.temp, q.temperature);
    if q.think_temperature.is_some() { smp.think_temp = q.think_temperature; }
    if q.answer_temperature.is_some() { smp.answer_temp = q.answer_temperature; }
    set(&mut smp.top_k, q.top_k);
    set(&mut smp.top_p, q.top_p);
    set(&mut smp.min_p, q.min_p);
    set(&mut smp.presence, q.presence_penalty);
    set(&mut smp.frequency, q.frequency_penalty);
    set(&mut smp.repeat, q.repeat_penalty);
    set(&mut smp.last_n, q.penalty_last_n);
    set(&mut smp.dry_mult, q.dry_multiplier);
    set(&mut smp.dry_base, q.dry_base);
    set(&mut smp.dry_allowed, q.dry_allowed_length);
    if smp.dry_mult > 0.0 { smp.dry_breakers = crate::ops::dry_breakers(tok, name); }
    smp.rng = crate::ops::seed(q.seed.or(seed));
    smp.limit = crate::grammar::Constraint::new(q, tok)?;
    Ok(smp)
}

/// Collects a reply and sends what may go out.
struct Out<'c> { c: &'c mut TcpStream, name: &'c str, stream: bool, hold: Hold, reasoning: String, bodies: Vec<String>, alive: Instant }

impl Out<'_> {
    fn chunk(&self, delta: Value, fin: Option<&str>) -> Value {
        json!({"object": "chat.completion.chunk", "model": self.name, "choices": [{"index": 0, "delta": delta, "finish_reason": fin}]})
    }
    fn send(&mut self, v: Value) -> bool { self.alive = Instant::now(); write!(self.c, "data: {v}\n\n").is_ok() }
    fn delta(&mut self, key: &str, s: &str) -> bool { let v = self.chunk(json!({key: s}), None); self.send(v) }
    /// The client is still there (a quiet stream gets its keepalive).
    fn there(&mut self) -> bool { if self.stream { crate::serve::held(self.c, &mut self.alive) } else { !crate::serve::gone(self.c) } }

    /// False when the reply should end.
    fn piece(&mut self, p: Part, s: &str) -> bool {
        match p {
            Part::Think => { self.reasoning += s; if self.stream { self.delta("reasoning_content", s) } else { true } }
            Part::Call => {
                if s.is_empty() { self.bodies.push(String::new()); } else if let Some(b) = self.bodies.last_mut() { *b += s; }
                self.there()
            }
            Part::Text => {
                let t = self.hold.push(s).to_string();
                (if t.is_empty() || !self.stream { self.there() } else { self.delta("content", &t) }) && !self.hold.stopped
            }
        }
    }
}

/// The tool calls of a finished reply and the text around them; the flag: the token limit cut the last call off.
fn find_calls<A: Arch>(a: &A, o: &mut Out, q: &ChatRequest, capped: bool) -> (Option<Calls>, Option<String>, bool) {
    if !q.tool_calls || q.tools.is_empty() { return (None, None, false); }
    let one = |mut c: Calls| { if !q.parallel_tool_calls { c.truncate(1); } c };
    if o.bodies.is_empty() {
        return a.calls(&o.hold.text, &q.tools).map_or((None, None, false), |(text, c)| (Some(one(c)), Some(text), false));
    }
    let mut cut = false;
    if capped && a.body_calls(&o.bodies[o.bodies.len() - 1..], &q.tools).is_none() { o.bodies.pop(); cut = true; }
    (a.body_calls(&o.bodies, &q.tools).filter(|c| !c.is_empty()).map(one), None, cut)
}

/// The tokens of a request's prompt; `grids` gives the size of each image in tokens without encoding it.
pub fn prompt_tokens<A: Arch>(a: &A, tok: &Tokenizer, q: &ChatRequest, think: bool, grids: impl FnOnce(&[String]) -> Result<Vec<(usize, usize)>>) -> Result<usize> {
    let t = Turn { msgs: &q.messages, tools: &q.tools, think: q.think.unwrap_or(think), think_set: q.think.is_some(), effort: q.reasoning_effort.as_deref(), preserve: q.preserve_thinking };
    let mut n = 0;
    for part in a.render(&t)?.split(crate::chat::IMAGE_MARK) { n += tok.encode(part)?.len(); }
    let images: Vec<String> = q.messages.iter().flat_map(|m| m.images.iter().cloned()).collect();
    if images.is_empty() { return Ok(n); }
    let around = a.image_tokens(tok).ok_or_else(|| anyhow::anyhow!("this model takes no images"))??;
    let around = around.before.is_some() as usize + around.after.is_some() as usize;
    Ok(n + grids(&images)?.iter().map(|(x, y)| x * y + around).sum::<usize>())
}

fn answer<A: Arch>(a: &A, sched: &Sched<A::Model<'_>>, images: &Images, o: &Opts, tok: &Tokenizer, name: &str, ctx: usize, vision: bool, id: u64,
    c: &mut TcpStream, q: &ChatRequest) -> Result<Done> {
    ensure!(A::TOOLS || q.tools.is_empty() && !q.messages.iter().any(|m| m.role == "tool"), "this model takes no tools");
    let smp = request_sampler(&o.sampler, q, tok, name, o.seed)?;
    let effort = q.reasoning_effort.as_deref().or(o.effort.as_deref());
    let think = q.think.unwrap_or(o.think);
    let text = a.render(&Turn { msgs: &q.messages, tools: &q.tools, think, think_set: q.think.is_some(), effort, preserve: q.preserve_thinking })?;
    let sources: Vec<&str> = q.messages.iter().flat_map(|m| m.images.iter().map(String::as_str)).collect();
    ensure!(sources.is_empty() || vision, "these weights take no images");
    let prompt = images.prompt(a, tok, &text, &sources, ctx, false)?;
    let total = prompt.ids.len();
    let max = q.max_tokens.unwrap_or(usize::MAX).min(ctx - total);
    let (eos, budget) = (a.stops(tok), q.thinking_budget.unwrap_or_else(|| a.budget(q, o.thinking_budget, max)));
    let mut steer = Steer::for_request(a.marks(tok), eos.clone(), budget, tok, q)?;
    steer.think_open = a.opens_think(&text, &q.messages);
    let decoder = Decoder::new(a, tok, smp, steer, eos);

    let t = Instant::now();
    if q.stream && !q.head_sent { let _ = write!(c, "{}", crate::serve::sse_head(c)); }
    let cancel = Arc::new(AtomicBool::new(false));
    let (tx, rx) = std::sync::mpsc::channel();
    sched.push(Request { owner: q.owner, prompt, max, decoder, effort: (effort.map(str::to_string), think), cancel: cancel.clone(), tx });

    let hold = Hold::new(q.tool_calls && !q.tools.is_empty() && !a.call_tag().is_empty(), q.stop.clone()).tagged(a.call_tag());
    let mut out = Out { c, name, stream: q.stream, hold, reasoning: String::new(), bodies: vec![], alive: Instant::now() };
    let (mut cached, mut prefill_s) = (0, 0.0);
    // Hears `ev`; the end of the reply when it is over.
    let mut hear = |ev: Event, out: &mut Out| -> Option<Result<(usize, bool, super::Drafts)>> {
        match ev {
            Event::Read { cached, read } => if q.stream && q.return_progress {
                let mut v = out.chunk(json!({"role": "assistant", "content": null}), None);
                v["prompt_progress"] = json!({"total": total, "cache": cached, "processed": cached + read, "time_ms": t.elapsed().as_millis() as u64});
                if !out.send(v) { cancel.store(true, Relaxed); }
            },
            Event::Prefilled { cached: k, secs } => (cached, prefill_s) = (k, secs),
            Event::Pieces(p) => {
                // After a stop string or for a client that left, the rest is not wanted.
                if !cancel.load(Relaxed) && !p.iter().all(|(p, s)| out.piece(*p, s)) { cancel.store(true, Relaxed); }
            }
            Event::Done { completion, by_model, drafts } => return Some(Ok((completion, by_model, drafts))),
            Event::Failed(e) => return Some(Err(e)),
        }
        None
    };
    let end = 'reply: loop {
        while let Ok(ev) = rx.try_recv() { if let Some(end) = hear(ev, &mut out) { break 'reply end; } }
        // Every request looks after its own client, also the one that runs the ticks.
        if !cancel.load(Relaxed) && (crate::serve::gone(out.c) || !out.there()) { cancel.store(true, Relaxed); }
        // A tick can hold a whole prompt chunk, which takes long on a slow CPU.
        if sched.lead(tok, |tick| crate::serve::alive(out.c, q.stream, tick)) { continue; }
        match rx.recv_timeout(Duration::from_millis(1)) {
            Ok(ev) => if let Some(end) = hear(ev, &mut out) { break end; },
            Err(RecvTimeoutError::Timeout) => {}
            // Cancelled before it had a sequence.
            Err(RecvTimeoutError::Disconnected) => break Ok((0, false, None)),
        }
    };
    let (completion, by_model, drafts) = end?;

    let stopped = by_model || out.hold.stopped;
    let (calls, text, cut) = find_calls(a, &mut out, q, !stopped);
    // Call markup that is no call after all is text.
    let mut tail = String::new();
    if calls.is_none() && !out.bodies.is_empty() {
        let mark = a.marks(tok).call.and_then(|t| tok.decode(&[t]).ok()).unwrap_or_default();
        let b: String = out.bodies.iter().map(|b| format!("{mark}{b}")).collect();
        tail += out.hold.push(&b);
    }
    tail += match &text { Some(t) => out.hold.rest_of(t), None => out.hold.rest() };
    let finish = if calls.is_some() && !cut { "tool_calls" } else if stopped { "stop" } else { "length" };
    let calls: Option<Vec<Value>> = calls.map(|c| c.into_iter().enumerate().map(|(k, (f, args))| {
        let mut v = json!({"id": format!("call_{id}_{k}"), "type": "function", "function": {"name": f, "arguments": args}});
        if q.stream { v["index"] = k.into(); }
        v
    }).collect());
    let d = Done { prompt: total, cached, completion, prefill_s, finish, drafts };
    let timings = d.timings(t);
    let usage = json!({"prompt_tokens": total, "completion_tokens": completion, "total_tokens": total + completion, "prompt_tokens_details": {"cached_tokens": cached}});
    if q.stream {
        if !tail.is_empty() { out.delta("content", &tail); }
        if let Some(x) = calls { let v = out.chunk(json!({"tool_calls": x}), None); out.send(v); }
        let mut last = out.chunk(json!({}), Some(finish));
        last["usage"] = usage.clone();
        last["timings"] = timings;
        out.send(last);
        if q.include_usage { out.send(json!({"object": "chat.completion.chunk", "model": name, "choices": [], "usage": usage})); }
        let _ = write!(out.c, "data: [DONE]\n\n");
    } else {
        let content = match &text { Some(t) => t, None if calls.is_some() => out.hold.text.trim_end(), None => &out.hold.text };
        let mut message = json!({"role": "assistant", "content": if content.is_empty() && calls.is_some() { None } else { Some(content) }});
        if let Some(x) = calls { message["tool_calls"] = x.into(); }
        if !out.reasoning.is_empty() { message["reasoning_content"] = std::mem::take(&mut out.reasoning).into(); }
        let b = json!({"object": "chat.completion", "model": name, "choices": [{"index": 0, "message": message, "finish_reason": finish}], "usage": usage, "timings": timings});
        crate::serve::send(out.c, "200 OK", "application/json", &b.to_string());
    }
    Ok(d)
}

/// Loads the model and returns a handler for each sequence that fits (`o.parallel` at most).
pub fn workers<'a, A: Arch>(g: &'a Gguf, tok: &'a Tokenizer, name: &'a str, o: Opts, stats: Arc<Mutex<Stats>>) -> Result<Vec<Worker<'a>>> {
    let a = A::open(g, &o)?;
    let mut m = A::load(g, tok, &o)?;
    crate::serve::warm_up(tok, |ids| { let _ = m.prefill(ids, Default::default()); m.reset(); })?;
    let (ctx, vision) = (m.ctx(), A::takes_images(&m));
    let images = Images::new(o.mmproj.clone(), m.dims().1);
    images.check::<A>()?;
    let want = o.parallel.max(1);
    let mut models = m.slots(want - 1);
    models.push(m);
    let n = models.len();
    if n < want { crate::say!("--parallel {want} lowered to {n}: {}", if n == 1 { "this model answers one request at a time, or no more fit" } else { "no more sequences fit in VRAM" }); }
    let shared = Arc::new((a, Sched::new(models, stats), images, o, AtomicU64::new(0)));
    Ok((0..n).map(|_| {
        let shared = shared.clone();
        Box::new(move |c: &mut TcpStream, q: &ChatRequest| {
            let (a, sched, images, o, count) = &*shared;
            answer(a, sched, images, o, tok, name, ctx, vision, count.fetch_add(1, Relaxed) + 1, c, q)
        }) as Worker<'a>
    }).collect())
}
