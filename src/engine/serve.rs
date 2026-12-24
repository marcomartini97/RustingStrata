//! The chat endpoints: every request waits on its own thread for the one [`Sched`] of the model.
use super::{Arch, Calls, Model, Opts, Part, Turn, prompt::Images, sched::{Event, Request, Sched}, steer::{Decoder, Steer}};
use crate::{text::{chat::Hold, tokenizer::Tokenizer}, files::gguf::Gguf, cpu::ops::Sampler, server::http::{ChatRequest, Done, Stats}};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::{io::Write, net::TcpStream, path::PathBuf, sync::{Arc, Mutex, atomic::{AtomicBool, Ordering::Relaxed}, mpsc::{RecvTimeoutError, TryRecvError}}, time::{Duration, Instant}};

/// What `POST /slots/{id}` does with a sequence's state.
pub enum SlotOp { Save(PathBuf), Restore(PathBuf), Erase }

/// A loaded model that answers a server's requests, each on a thread of its own.
pub trait Host: Send + Sync {
    /// Sequences that run at once.
    fn slots(&self) -> usize;
    fn ctx(&self) -> usize;
    /// Prompt tokens read at once.
    fn chunk(&self) -> usize;
    fn efforts(&self) -> &[String];
    /// Writes the whole reply to `q`, whose number is `id`. An error before the head of the response is written is the
    /// caller's to send (`ChatRequest::head_sent`).
    fn chat(&self, c: &mut TcpStream, q: &ChatRequest, id: usize) -> Result<Done>;
    /// The tokens of the request's prompt.
    fn count(&self, q: &ChatRequest) -> Result<usize>;
    fn slot_file(&self, id: usize, op: &SlotOp, owner: u64) -> Option<Result<Value>>;
    fn reserve_vram(&self, bytes: Option<usize>) -> Option<Result<Value>>;
    /// The device and its counters now, for the server's statistics.
    fn publish(&self);
}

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
    if smp.dry_mult > 0.0 { smp.dry_breakers = crate::cpu::ops::dry_breakers(tok, name); }
    smp.rng = crate::cpu::ops::seed(q.seed.or(seed));
    smp.limit = crate::text::grammar::Constraint::new(q, tok)?;
    smp.tool_tags = tok.token_id("<tool_call>").zip(tok.token_id("</tool_call>")).map(|(a, b)| (a as usize, b as usize));
    Ok(smp)
}

/// The content blocks of a Messages API stream: reasoning and text, each block closed when the other starts.
#[derive(Default)]
struct Blocks { open: Option<bool>, next: usize }

fn sse(w: &mut impl Write, v: Value) -> bool { write!(w, "event: {}\ndata: {v}\n\n", v["type"].as_str().unwrap_or_default()).is_ok() }

impl Blocks {
    fn piece(&mut self, w: &mut impl Write, thinking: bool, t: &str) -> bool {
        if self.open != Some(thinking) {
            if !self.close(w) { return false; }
            let block = if thinking { json!({"type": "thinking", "thinking": "", "signature": ""}) } else { json!({"type": "text", "text": ""}) };
            if !sse(w, json!({"type": "content_block_start", "index": self.next, "content_block": block})) { return false; }
            self.open = Some(thinking);
        }
        let delta = if thinking { json!({"type": "thinking_delta", "thinking": t}) } else { json!({"type": "text_delta", "text": t}) };
        sse(w, json!({"type": "content_block_delta", "index": self.next, "delta": delta}))
    }

    fn close(&mut self, w: &mut impl Write) -> bool {
        let Some(thinking) = self.open.take() else { return true };
        if thinking { sse(w, json!({"type": "content_block_delta", "index": self.next, "delta": {"type": "signature_delta", "signature": ""}})); }
        self.next += 1;
        sse(w, json!({"type": "content_block_stop", "index": self.next - 1}))
    }

    fn tool(&mut self, w: &mut impl Write, mut call: Value) -> bool {
        let input = std::mem::replace(&mut call["input"], json!({})).to_string();
        let i = self.next;
        self.next += 1;
        sse(w, json!({"type": "content_block_start", "index": i, "content_block": call}))
            && sse(w, json!({"type": "content_block_delta", "index": i, "delta": {"type": "input_json_delta", "partial_json": input}}))
            && sse(w, json!({"type": "content_block_stop", "index": i}))
    }
}

/// What a stream has to add for `calls`: the head of each new one, and what its arguments have past `sent`. Arguments
/// that do not start with what was sent add nothing.
fn call_deltas(calls: &Calls, sent: &mut Vec<String>, id: usize) -> Vec<Value> {
    let mut v = vec![];
    for (k, (f, a)) in calls.iter().enumerate() {
        if k == sent.len() {
            v.push(json!({"index": k, "id": format!("call_{id}_{k}"), "type": "function", "function": {"name": f, "arguments": ""}}));
            sent.push(String::new());
        }
        if let Some(more) = a.strip_prefix(sent[k].as_str()).filter(|m| !m.is_empty()) {
            v.push(json!({"index": k, "function": {"arguments": more}}));
            sent[k] = a.clone();
        }
    }
    v
}

/// Collects a reply and sends what may go out.
struct Out<'c> {
    c: &'c mut TcpStream,
    name: &'c str,
    id: usize,
    created: u64,
    stream: bool,
    /// The stream is one of the Messages API.
    blocks: Option<Blocks>,
    hold: Hold,
    reasoning: String,
    bodies: Vec<String>,
    /// The arguments of the calls that were sent.
    sent: Vec<String>,
    alive: Instant,
}

impl Out<'_> {
    fn chunk(&self, delta: Value, fin: Option<&str>) -> Value {
        json!({"id": format!("chatcmpl-{}", self.id), "object": "chat.completion.chunk", "created": self.created, "model": self.name,
            "choices": [{"index": 0, "delta": delta, "finish_reason": fin}]})
    }
    fn send(&mut self, v: Value) -> bool { self.alive = Instant::now(); write!(self.c, "data: {v}\n\n").is_ok() }
    /// The client is still there (a quiet stream gets its keepalive).
    fn there(&mut self) -> bool { if self.stream { crate::server::http::held(self.c, &mut self.alive) } else { !crate::server::http::gone(self.c) } }

    fn say(&mut self, thinking: bool, s: &str) -> bool {
        self.alive = Instant::now();
        if let Some(b) = &mut self.blocks { return b.piece(self.c, thinking, s); }
        let v = self.chunk(json!({if thinking { "reasoning_content" } else { "content" }: s}), None);
        self.send(v)
    }

    fn calls(&mut self, calls: &Calls) -> bool {
        call_deltas(calls, &mut self.sent, self.id).into_iter().all(|d| { let v = self.chunk(json!({"tool_calls": [d]}), None); self.send(v) })
    }

    /// The prompt was read.
    fn start(&mut self, total: usize, cached: usize) -> bool {
        if self.blocks.is_some() {
            return sse(self.c, json!({"type": "message_start", "message": {"id": format!("msg_{}", self.id), "type": "message", "role": "assistant",
                "model": self.name, "content": [], "stop_reason": null, "stop_sequence": null,
                "usage": {"input_tokens": total - cached, "cache_read_input_tokens": cached, "output_tokens": 0}}}));
        }
        let v = self.chunk(json!({"role": "assistant", "content": ""}), None);
        self.send(v)
    }

    /// False when the reply should end.
    fn piece(&mut self, p: Part, s: &str) -> bool {
        match p {
            Part::Think => { self.reasoning += s; if self.stream { self.say(true, s) } else { true } }
            Part::Call => {
                if s.is_empty() { self.bodies.push(String::new()); } else if let Some(b) = self.bodies.last_mut() { *b += s; }
                self.there()
            }
            Part::Text => {
                let t = self.hold.push(s).to_string();
                (if t.is_empty() || !self.stream { self.there() } else { self.say(false, &t) }) && !self.hold.stopped
            }
        }
    }
}

/// The tool calls of a finished reply and the text around them; the flag: the reply broke off (`capped`) in a later call.
fn find_calls<A: Arch>(a: &A, o: &mut Out, q: &ChatRequest, capped: bool) -> (Option<Calls>, Option<String>, bool) {
    if !q.tool_calls || q.tools.is_empty() { return (None, None, false); }
    let one = |mut c: Calls| { if !q.parallel_tool_calls { c.truncate(1); } c };
    if o.bodies.is_empty() {
        if let Some((text, c)) = a.calls(&o.hold.text, &q.tools) { return (Some(one(c)), Some(text), false); }
        return a.finished_calls(&o.hold.text, &q.tools).map_or((None, None, false), |(text, c)| (Some(one(c)), Some(text), capped));
    }
    let mut cut = false;
    if capped && a.body_calls(&o.bodies[o.bodies.len() - 1..], &q.tools).is_none() { o.bodies.pop(); cut = true; }
    (a.body_calls(&o.bodies, &q.tools).filter(|c| !c.is_empty()).map(one), None, cut)
}

struct Served<'a, A: Arch> {
    a: A,
    sched: Sched<A::Model<'a>>,
    images: Images<'a>,
    o: Opts,
    tok: &'a Tokenizer,
    name: &'a str,
    stats: Arc<Mutex<Stats>>,
    slots: usize,
    ctx: usize,
    chunk: usize,
    vision: bool,
    efforts: Vec<String>,
}

impl<A: Arch> Served<'_, A> {
    fn turn<'q>(&'q self, q: &'q ChatRequest) -> Turn<'q> {
        let effort = q.reasoning_effort.as_deref().or(self.o.effort.as_deref());
        Turn { msgs: &q.messages, tools: &q.tools, think: q.think.unwrap_or(self.o.think), think_set: q.think.is_some(), effort, preserve: q.preserve_thinking }
    }

    fn reply(&self, out: &mut Out, q: &ChatRequest) -> Result<Done> {
        let Served { a, sched, images, o, tok, ctx, .. } = self;
        let ctx = *ctx;
        ensure!(A::TOOLS || q.tools.is_empty() && !q.messages.iter().any(|m| m.role == "tool"), "this model takes no tools");
        let smp = request_sampler(&o.sampler, q, tok, self.name, o.seed)?;
        let turn = self.turn(q);
        let text = a.render(&turn)?;
        let sources: Vec<&str> = q.messages.iter().flat_map(|m| m.images.iter().map(String::as_str)).collect();
        ensure!(sources.is_empty() || self.vision, "these weights take no images");
        let (system, history) = a.stable(&turn)?;
        // Each of these takes about 30 ms at 64K tokens.
        let ids = |s: &str| -> Result<Vec<u32>> {
            let n = s.matches(crate::text::chat::IMAGE_MARK).count();
            if s.is_empty() || n > sources.len() { return Ok(vec![]); }
            images.ids(a, tok, s, &sources[..n], ctx).or(Ok(vec![]))
        };
        let (prompt, (sys, keep)) = if system.is_empty() && history.is_empty() { (images.prompt(a, tok, &text, &sources, ctx, false)?, (vec![], vec![])) } else {
            let (p, marks) = rayon::join(|| images.prompt(a, tok, &text, &sources, ctx, false), || rayon::join(|| ids(&system), || ids(&history)));
            (p?, (marks.0?, marks.1?))
        };
        let keep = if history.is_empty() { prompt.ids.len() } else { prompt.starts_with(&keep) };
        let sys = prompt.starts_with(&sys).min(keep);
        let total = prompt.ids.len();
        let max = q.max_tokens.unwrap_or(usize::MAX).min(ctx - total);
        let (eos, budget) = (a.stops(tok), q.thinking_budget.unwrap_or_else(|| a.budget(q, o.thinking_budget, max)));
        let mut steer = Steer::for_request(a.marks(tok), eos.clone(), budget, tok, q)?;
        steer.think_open = a.opens_think(&text, &q.messages);
        crate::detail!("request {}: {total} prompt tokens ({sys} system, {keep} history), temp {} top_k {} top_p {} min_p {} repeat {}/{} presence {} frequency {} dry {}",
            out.id, smp.temp, smp.top_k, smp.top_p, smp.min_p, smp.repeat, smp.last_n, smp.presence, smp.frequency, smp.dry_mult);
        let decoder = Decoder::new(a, tok, smp, steer, eos);

        if q.stream && !q.head_sent.swap(true, Relaxed) { let _ = write!(out.c, "{}", crate::server::http::sse_head(out.c)); }
        let cancel = Arc::new(AtomicBool::new(false));
        let (tx, rx) = std::sync::mpsc::channel();
        let effort = (turn.effort.map(str::to_string), turn.think);
        sched.push(Request { owner: q.owner, prompt, sys, keep, max, decoder, effort, cancel: cancel.clone(), tx });

        out.hold = Hold::new(q.tool_calls && !q.tools.is_empty() && !a.call_tag().is_empty(), q.stop.clone()).tagged(a.call_tag());
        // When the model took the request (it may wait before that), and when it had read the prompt.
        let (mut began, mut read) = (None, None);
        let (mut cached, mut prefill_s) = (0, 0.0);
        // Hears `ev`; the end of the reply when it is over.
        let mut hear = |ev: Event, out: &mut Out| -> Option<Result<Ended>> {
            match ev {
                Event::Read { cached, read } => {
                    let t = *began.get_or_insert_with(Instant::now);
                    if q.stream && q.return_progress && out.blocks.is_none() {
                        let mut v = out.chunk(json!({"role": "assistant", "content": null}), None);
                        v["prompt_progress"] = json!({"total": total, "cache": cached, "processed": cached + read, "time_ms": t.elapsed().as_millis() as u64});
                        if !out.send(v) { cancel.store(true, Relaxed); }
                    }
                }
                Event::Prefilled { cached: k, secs } => {
                    (cached, prefill_s, read) = (k, secs, Some(Instant::now()));
                    if q.stream && !out.start(total, k) { cancel.store(true, Relaxed); }
                }
                Event::Pieces(p) => {
                    // After a stop string or for a client that left, the rest is not wanted.
                    if cancel.load(Relaxed) { return None; }
                    let mut go = p.iter().all(|(p, s)| out.piece(*p, s));
                    if go && q.stream && out.blocks.is_none() && q.tool_calls && !out.hold.rest().is_empty() {
                        let mut calls = a.partial_calls(&out.hold.text, &q.tools);
                        if !q.parallel_tool_calls { calls.truncate(1); }
                        go = out.calls(&calls);
                    }
                    if !go { cancel.store(true, Relaxed); }
                }
                Event::Done { completion, by_model, drafts, experts } => return Some(Ok(Ended { completion, by_model, drafts, experts })),
                Event::Failed(e) => return Some(Err(e)),
            }
            None
        };
        let end = 'reply: loop {
            loop {
                match rx.try_recv() {
                    Ok(ev) => if let Some(end) = hear(ev, out) { break 'reply end; },
                    Err(TryRecvError::Empty) => break,
                    // Cancelled before it had a sequence.
                    Err(TryRecvError::Disconnected) => break 'reply Ok(Ended::default()),
                }
            }
            // Every request looks after its own client, also the one that runs the ticks.
            if !cancel.load(Relaxed) && (crate::server::http::gone(out.c) || !out.there()) { cancel.store(true, Relaxed); }
            // A tick can hold a whole prompt chunk, which takes long on a slow CPU.
            if sched.lead(tok, |tick| crate::server::http::alive(out.c, q.stream, tick)) { continue; }
            match rx.recv_timeout(Duration::from_millis(1)) {
                Ok(ev) => if let Some(end) = hear(ev, out) { break end; },
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => break Ok(Ended::default()),
            }
        };
        let end = end?;
        let decode_s = read.map_or(0.0, |t| t.elapsed().as_secs_f64());
        let mut d = Done { prompt: total, system: sys, cached, completion: end.completion, prefill_s, decode_s, finish: "cut", drafts: end.drafts, experts: end.experts };
        if !out.hold.stopped && crate::server::http::gone(out.c) { return Ok(d); }
        self.finish(out, q, &mut d, end.by_model);
        Ok(d)
    }

    /// The end of a reply, or all of one that is no stream.
    fn finish(&self, out: &mut Out, q: &ChatRequest, d: &mut Done, by_model: bool) {
        let stopped = by_model || out.hold.stopped;
        let (calls, text, cut) = find_calls(&self.a, out, q, !stopped);
        // Call markup that is no call after all is text.
        let mut tail = String::new();
        if calls.is_none() && !out.bodies.is_empty() {
            let mark = self.a.marks(self.tok).call.and_then(|t| self.tok.decode(&[t]).ok()).unwrap_or_default();
            let b: String = out.bodies.iter().map(|b| format!("{mark}{b}")).collect();
            tail += out.hold.push(&b);
        }
        tail += match &text { Some(t) => out.hold.rest_of(t), None => out.hold.rest() };
        let called = calls.is_some() && !cut;
        d.finish = if called { "tool_calls" } else if stopped { "stop" } else { "length" };
        let timings = d.timings();
        let (total, cached, completion, id) = (d.prompt, d.cached, d.completion, out.id);
        let whole = |calls: &Option<Calls>| match &text { Some(t) => t.clone(), None if calls.is_some() => out.hold.text.trim_end().into(), None => out.hold.text.clone() };
        let json_reply = |c: &mut TcpStream, v: Value| crate::server::http::send(c, "200 OK", "application/json", &v.to_string());

        if q.messages_api {
            let sequence = if called { None } else { out.hold.stop_sequence().map(String::from) };
            let reason = if called { "tool_use" } else if sequence.is_some() { "stop_sequence" } else if stopped { "end_turn" } else { "max_tokens" };
            let usage = json!({"input_tokens": total - cached, "cache_read_input_tokens": cached, "cache_creation_input_tokens": 0, "output_tokens": completion});
            let uses = calls.iter().flatten().enumerate().map(|(k, (f, a))| json!({"type": "tool_use", "id": format!("toolu_{id}_{k}"), "name": f,
                "input": serde_json::from_str::<Value>(a).unwrap_or(json!({}))}));
            if let Some(mut b) = out.blocks.take() {
                if !tail.is_empty() { b.piece(out.c, false, &tail); }
                b.close(out.c);
                for u in uses { b.tool(out.c, u); }
                sse(out.c, json!({"type": "message_delta", "delta": {"stop_reason": reason, "stop_sequence": sequence}, "usage": {"output_tokens": completion}, "timings": timings}));
                sse(out.c, json!({"type": "message_stop"}));
                return;
            }
            let (text, mut content) = (whole(&calls), vec![]);
            if !out.reasoning.is_empty() { content.push(json!({"type": "thinking", "thinking": out.reasoning, "signature": ""})); }
            if !text.is_empty() { content.push(json!({"type": "text", "text": text})); }
            content.extend(uses);
            return json_reply(out.c, json!({"id": format!("msg_{id}"), "type": "message", "role": "assistant", "model": self.name, "content": content,
                "stop_reason": reason, "stop_sequence": sequence, "usage": usage, "timings": timings}));
        }

        let usage = json!({"prompt_tokens": total, "completion_tokens": completion, "total_tokens": total + completion, "prompt_tokens_details": {"cached_tokens": cached}});
        if q.stream {
            if !tail.is_empty() { out.say(false, &tail); }
            if let Some(c) = &calls { out.calls(c); }
            let mut last = out.chunk(json!({}), Some(d.finish));
            last["usage"] = usage.clone();
            last["timings"] = timings;
            out.send(last);
            if q.include_usage {
                let mut v = out.chunk(json!({}), None);
                (v["choices"], v["usage"]) = (json!([]), usage);
                out.send(v);
            }
            let _ = write!(out.c, "data: [DONE]\n\n");
            return;
        }
        let content = whole(&calls);
        let mut message = json!({"role": "assistant", "content": if content.is_empty() && calls.is_some() { None } else { Some(content) }});
        if let Some(c) = calls {
            message["tool_calls"] = c.iter().enumerate().map(|(k, (f, a))| json!({"id": format!("call_{id}_{k}"), "type": "function", "function": {"name": f, "arguments": a}})).collect();
        }
        if !out.reasoning.is_empty() { message["reasoning_content"] = std::mem::take(&mut out.reasoning).into(); }
        json_reply(out.c, json!({"id": format!("chatcmpl-{id}"), "object": "chat.completion", "created": out.created, "model": self.name,
            "choices": [{"index": 0, "message": message, "finish_reason": d.finish}], "usage": usage, "timings": timings}));
    }
}

#[derive(Default)]
struct Ended { completion: usize, by_model: bool, drafts: super::Drafts, experts: Option<(usize, usize)> }

impl<A: Arch> Host for Served<'_, A> {
    fn slots(&self) -> usize { self.slots }
    fn ctx(&self) -> usize { self.ctx }
    fn chunk(&self) -> usize { self.chunk }
    fn efforts(&self) -> &[String] { &self.efforts }

    fn chat(&self, c: &mut TcpStream, q: &ChatRequest, id: usize) -> Result<Done> {
        let created = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        let mut out = Out { c, name: self.name, id, created, stream: q.stream, blocks: (q.stream && q.messages_api).then(Blocks::default), hold: Hold::default(),
            reasoning: String::new(), bodies: vec![], sent: vec![], alive: Instant::now() };
        let r = self.reply(&mut out, q);
        self.publish();
        r
    }

    fn count(&self, q: &ChatRequest) -> Result<usize> {
        let sources: Vec<&str> = q.messages.iter().flat_map(|m| m.images.iter().map(String::as_str)).collect();
        self.images.count(&self.a, self.tok, &self.a.render(&self.turn(q))?, &sources, self.ctx)
    }

    fn slot_file(&self, id: usize, op: &SlotOp, owner: u64) -> Option<Result<Value>> {
        self.sched.on_idle(id, |m| m.slot_file(op, owner)).unwrap_or_else(|e| Some(Err(e)))
            .map(|r| r.map(|mut v| { v["id_slot"] = id.into(); v }))
    }

    fn reserve_vram(&self, bytes: Option<usize>) -> Option<Result<Value>> { self.sched.shared(|m| m.reserve_vram(bytes)) }

    fn publish(&self) {
        let ((backend, device, vram), experts) = self.sched.shared(|m| (m.device(), m.expert_stats().filter(|s| s.cached)));
        let mut s = self.stats.lock().unwrap();
        (s.backend, s.device, s.vram) = (backend, device, vram);
        s.experts = experts.map(|e| (e.hits as u64, e.misses as u64));
    }
}

/// Reads a text and writes a few tokens before the first request. A model larger than free RAM otherwise reads its CPU
/// experts off the drive one page fault at a time during that request, and the CPU's share of the experts missing from
/// VRAM is still a guess: more rounds follow while it finds better ones, for a few seconds.
fn warm_up<M: Model>(tok: &Tokenizer, m: &mut M) -> Result<()> {
    const LIMIT: std::time::Duration = std::time::Duration::from_secs(4);
    let text = "The river town woke before dawn. Fishermen checked their nets, bakers lit ovens, and a clockmaker argued with his apprentice about gears, tides and the price of brass. ";
    let t = Instant::now();
    let mut ids = tok.encode(&text.repeat(16))?;
    ids.truncate(512.min(m.ctx() / 2));
    let _ = m.prefill(&ids, Default::default());
    m.reset();
    // As many tokens as take about a second, for chunks of the size real prompts have.
    let speed = ids.len() as f32 / t.elapsed().as_secs_f32();
    let (mut n, long) = (ids.len(), (speed as usize).clamp(512, 4096).min(m.ctx().saturating_sub(65)));
    if m.expert_stats().is_some_and(|s| s.cached && !s.all_fast) && long >= 512 {
        let ids: Vec<u32> = ids.iter().copied().cycle().take(long).collect();
        // Made-up text says nothing about what is used.
        let _quiet = crate::experts::usage::Quiet::new();
        loop {
            let before = crate::experts::tune::tried();
            let mut next = m.prefill(&ids, Default::default());
            n += long;
            for _ in 0..32 {
                let Ok(l) = &next else { break };
                next = m.step(crate::cpu::ops::argmax(l) as u32);
            }
            m.reset();
            if next.is_err() || crate::experts::tune::tried() == before || t.elapsed() > LIMIT { break; }
        }
    }
    crate::say!("warm-up: {n} tokens in {:.1} s", t.elapsed().as_secs_f32());
    Ok(())
}

/// Loads the model for a server, with as many sequences as fit (`o.parallel` at most).
pub fn host<'a, A: Arch>(g: &'a Gguf, tok: &'a Tokenizer, name: &'a str, mut o: Opts, stats: Arc<Mutex<Stats>>) -> Result<Arc<dyn Host + 'a>> {
    o.serving = true;
    let a = A::open(g, &o)?;
    let mut m = A::load(g, tok, &o)?;
    warm_up(tok, &mut m)?;
    let (ctx, chunk, vision) = (m.ctx(), m.chunk().min(m.ctx()), A::takes_images(&m));
    let images = Images::new(o.mmproj.clone(), &m);
    images.check::<A>()?;
    let want = o.parallel.max(1);
    let mut models = m.slots(want - 1);
    models.insert(0, m);
    let slots = models.len();
    if slots < want { crate::say!("--parallel {want} lowered to {slots}: {}", if slots == 1 { "this model answers one request at a time, or no more fit" } else { "no more sequences fit in VRAM" }); }
    let efforts = a.efforts(g);
    let host = Served { a, sched: Sched::new(models, stats.clone()), images, o, tok, name, stats, slots, ctx, chunk, vision, efforts };
    host.publish();
    Ok(Arc::new(host))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The events of a Messages API stream, one line each.
    fn events(out: &[u8]) -> Vec<String> {
        String::from_utf8_lossy(out).split("\n\n").filter_map(|e| e.lines().find_map(|l| l.strip_prefix("data: "))).map(|d| {
            let e: Value = serde_json::from_str(d).unwrap();
            let (i, d) = (&e["index"], &e["delta"]);
            match e["type"].as_str().unwrap() {
                "content_block_start" => format!("start {i} {}", e["content_block"]["type"].as_str().unwrap()),
                "content_block_stop" => format!("stop {i}"),
                _ => format!("{i} {} {}", d["type"].as_str().unwrap(), ["thinking", "text", "partial_json"].iter().find_map(|k| d[k].as_str()).unwrap_or("")),
            }
        }).collect()
    }

    #[test]
    fn messages_stream_blocks() {
        let (mut w, mut b) = (vec![], Blocks::default());
        for (think, t) in [(true, "Let me"), (true, " think."), (false, "It is"), (false, " 4.")] { assert!(b.piece(&mut w, think, t)); }
        b.close(&mut w);
        b.tool(&mut w, json!({"type": "tool_use", "id": "x", "name": "f", "input": {"a": 1}}));
        assert_eq!(events(&w), ["start 0 thinking", "0 thinking_delta Let me", "0 thinking_delta  think.", "0 signature_delta ", "stop 0",
            "start 1 text", "1 text_delta It is", "1 text_delta  4.", "stop 1", "start 2 tool_use", r#"2 input_json_delta {"a":1}"#, "stop 2"]);
        // Reasoning that the token limit cut off still ends its block.
        let (mut w, mut b) = (vec![], Blocks::default());
        b.piece(&mut w, true, "still");
        b.close(&mut w);
        assert_eq!(events(&w), ["start 0 thinking", "0 thinking_delta still", "0 signature_delta ", "stop 0"]);
    }

    #[test]
    fn call_arguments_stream_as_they_grow() {
        let c = |a: &[&str]| a.iter().map(|a| ("f".to_string(), a.to_string())).collect::<Calls>();
        let mut sent = vec![];
        assert_eq!(call_deltas(&c(&["{\"a"]), &mut sent, 7), [json!({"index": 0, "id": "call_7_0", "type": "function", "function": {"name": "f", "arguments": ""}}),
            json!({"index": 0, "function": {"arguments": "{\"a"}})]);
        assert!(call_deltas(&c(&["{\"a"]), &mut sent, 7).is_empty());
        let d = call_deltas(&c(&["{\"a\":1}", "{}"]), &mut sent, 7);
        assert_eq!((d.len(), &d[0]), (3, &json!({"index": 0, "function": {"arguments": "\":1}"}})));
        assert!(call_deltas(&c(&["{\"b", "{}"]), &mut sent, 7).is_empty(), "what was sent cannot change");
    }
}
