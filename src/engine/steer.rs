//! What a reply is held to besides sampling: the thinking budget, a required tool call and the request's grammar.
use super::{Arch, Part, Reply, reply::Sink};
use crate::{cpu::ops::Sampler, server::http::ChatRequest, text::tokenizer::Tokenizer};
use anyhow::{Context, Result};
use std::collections::VecDeque;

/// The tokens that structure a reply, as far as the architecture has single tokens for them.
#[derive(Default)]
pub struct Marks {
    /// Opens the reasoning, and all that ends it.
    pub open: Option<u32>,
    pub close: Vec<u32>,
    /// The token that ends it, when `close` has more.
    pub end: Option<u32>,
    /// Starts a tool call, and its arguments after the name. Without them `tool_choice` cannot be enforced.
    pub call: Option<u32>,
    pub args: Option<u32>,
}

/// Forces the end of the reasoning after `budget` tokens (0: no limit); a tool call for `tool_choice` "required" or a
/// named function (for a named one also its name, right after the reasoning or at once without one, the end of the
/// reply held off until then, and the first call's arguments held to a JSON object, the function's schema when
/// named); and no tool call for "none".
#[derive(Default)]
pub struct Steer {
    budget: usize,
    think_n: usize,
    call: Option<Vec<u32>>,
    args: Option<crate::text::grammar::Constraint>,
    ban: Option<u32>,
    queue: VecDeque<u32>,
    marks: Marks,
    eos: Vec<u32>,
    /// The reply starts inside the reasoning.
    pub think_open: bool,
}

impl Steer {
    pub fn new(marks: Marks, eos: Vec<u32>, budget: usize) -> Self { Steer { budget, marks, eos, ..Default::default() } }

    /// `new` with the request's `tool_choice`.
    pub fn for_request(marks: Marks, eos: Vec<u32>, budget: usize, tok: &Tokenizer, q: &ChatRequest) -> Result<Self> {
        let mut s = Steer::new(marks, eos, budget);
        let Some(first) = s.marks.call else { return Ok(s) };
        if !q.tool_calls || q.tools.is_empty() { s.ban = Some(first); return Ok(s); }
        if !q.tool_required { return Ok(s); }
        let mut call = vec![first];
        let mut schema = None;
        if let Some(name) = &q.tool_name {
            let f = q.tools.iter().map(|t| t.get("function")).find(|f| f.get("name").as_str() == Some(name.as_str()))
                .with_context(|| format!("tool_choice names {name:?}, which is not among the tools"))?;
            call.extend(tok.encode(name)?);
            call.extend(s.marks.args);
            schema = Some(f.get("parameters").tool_args()).filter(|p| p.contains("\"properties\""));
        }
        let rf = match schema {
            Some(p) => format!(r#"{{"type": "json_schema", "json_schema": {{"schema": {p}}}}}"#),
            None => r#"{"type": "json_object"}"#.into(),
        };
        let g = crate::text::grammar::response_format(&serde_json::from_str(&rf)?)?.context("tool arguments grammar")?;
        s.args = crate::text::grammar::Constraint::of(&[], Some(std::sync::Arc::new(g)), tok)?;
        s.call = Some(call);
        Ok(s)
    }

    /// The token to force at step `i` of the reply, now in `part`; bans what may not come next in `logits`.
    fn next(&mut self, i: usize, part: Part, logits: &mut [f32]) -> Option<u32> {
        if let Some(b) = self.ban { logits[b as usize] = f32::NEG_INFINITY; }
        // A forced call starts the reply unless the reasoning comes first: the first token opens one or the other,
        // whichever the sampler picks (`took` queues the rest of the call).
        if i == 0 && !self.think_open && let Some(&first) = self.call.as_ref().and_then(|c| c.first()) {
            for (t, l) in logits.iter_mut().enumerate() { if t as u32 != first && Some(t as u32) != self.marks.open { *l = f32::NEG_INFINITY; } }
        }
        if self.call.is_some() { for &e in &self.eos { logits[e as usize] = f32::NEG_INFINITY; } }
        if self.budget > 0 && part == Part::Think && self.think_n >= self.budget && self.queue.is_empty() { self.queue.extend(&self.marks.close); }
        self.queue.pop_front()
    }

    /// Token `t` moved the reply from part `was` to `now`.
    fn took(&mut self, t: u32, was: Part, now: Part, smp: &mut Sampler) {
        if was == Part::Think && now == Part::Think { self.think_n += 1; }
        if was == Part::Think && now == Part::Text && let Some(c) = self.call.take() { self.queue.extend(c); }
        // the forced call's first token opened the reply or ended the reasoning: its name and arguments follow
        if was != Part::Call && now == Part::Call && let Some(c) = self.call.take() { self.queue.extend(c.into_iter().skip(1)); }
        // the model calls by itself
        if now == Part::Call { self.call = None; }
        if now == Part::Call && Some(t) == self.marks.args && let Some(a) = self.args.take() { smp.limit = Some(a); }
    }

    /// How many tokens may come at once without a look at each, now in `part`.
    /// `bans`: the ban is seen to elsewhere.
    fn free(&self, part: Part, bans: bool) -> usize {
        if !self.queue.is_empty() || self.call.is_some() || self.args.is_some() || self.ban.is_some() && !bans { return 0; }
        if self.budget > 0 && part == Part::Think { self.budget.saturating_sub(self.think_n) } else { usize::MAX }
    }
}

/// What became of a step of a reply.
pub enum Took { Token(u32), End, Stopped }

/// A reply in progress: picks its tokens and splits them.
pub struct Decoder { pub(super) smp: Sampler, steer: Steer, reply: Box<dyn Reply>, eos: Vec<u32>, temp: f32, pub n: usize }

impl Decoder {
    pub fn new<A: Arch>(a: &A, tok: &Tokenizer, mut smp: Sampler, steer: Steer, eos: Vec<u32>) -> Decoder {
        // A grammar holds for the answer: from the end of the reasoning on when there is some, which the token the
        // sampler takes first decides.
        if let Some(c) = smp.limit.as_mut() {
            c.eos.extend(&eos);
            if let Some(close) = steer.marks.end.or(match steer.marks.close[..] { [t] => Some(t), _ => None }) {
                if steer.think_open { c.after_think(close) } else if let Some(open) = steer.marks.open { c.may_think(open, close) }
            }
        }
        let temp = smp.temp;
        Decoder { reply: a.reply(tok, steer.think_open), smp, steer, eos, temp, n: 0 }
    }

    /// For a continuation that is shown as it comes, its special tokens included.
    pub fn raw(smp: Sampler, eos: Vec<u32>) -> Decoder {
        Decoder { reply: Box::new(super::TagReply::new(None, false)), temp: smp.temp, smp, steer: Steer::default(), eos, n: 0 }
    }

    /// The next token of the reply, from `logits`.
    pub fn pick(&mut self, tok: &Tokenizer, logits: &mut [f32], out: &mut Sink) -> Took {
        let part = self.reply.part();
        if self.smp.think_temp.is_some() || self.smp.answer_temp.is_some() { self.smp.temp = self.smp.phase_temp(part == Part::Think, self.temp); }
        let t = match self.steer.next(self.n, part, logits) {
            Some(t) => { self.smp.note(t as usize); t }
            None => self.smp.pick(logits).unwrap_or_else(|_| crate::cpu::ops::argmax(logits)) as u32,
        };
        self.take(tok, t, out)
    }

    /// Takes `t` as the next token.
    pub fn take(&mut self, tok: &Tokenizer, t: u32, out: &mut Sink) -> Took {
        if self.eos.contains(&t) { return Took::End; }
        self.n += 1;
        crate::app::term::decoded(1);
        let was = self.reply.part();
        if !self.reply.push(tok, t, out) { return Took::Stopped; }
        self.steer.took(t, was, self.reply.part(), &mut self.smp);
        Took::Token(t)
    }

    /// The next token is simply the likeliest one.
    pub fn greedy(&self) -> bool {
        let s = &self.smp;
        s.temp <= 0.0 && s.limit.is_none() && s.think_temp.is_none() && s.answer_temp.is_none() && self.steer.free(self.reply.part(), false) > 0 && !s.penalizes()
    }

    pub fn finish(&mut self, tok: &Tokenizer, out: &mut Sink) { self.reply.finish(tok, out); }

    /// Reads `id` with drafts, when the model has some and nothing checks every token.
    pub fn draft<M: super::Model>(&mut self, m: &mut M, id: u32, room: usize) -> Result<Option<super::Drafted>> {
        let room = room.min(self.steer.free(self.reply.part(), M::BANS));
        if room < 2 || self.smp.limit.is_some() || self.smp.think_temp.is_some() || self.smp.answer_temp.is_some() { return Ok(None); }
        self.smp.ban = self.steer.ban;
        m.draft(id, room, &self.eos, &mut self.smp)
    }

    /// The sampler's random state, for the next reply of a chat.
    pub fn rng(&self) -> u64 { self.smp.rng }
}
