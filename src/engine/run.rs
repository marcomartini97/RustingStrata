//! `rustingstrata generate`, `chat` and `score`.
use super::{Arch, Drafts, ExpertStats, Mark, Model, Opts, Part, Steer, Turn, Want, prompt::{Images, LOCAL_VIDEO, with_images}, reply::Sink, steer::{Decoder, Took}};
use crate::{text::{chat::Msg, tokenizer::Tokenizer}, files::gguf::Gguf};
use anyhow::{Result, ensure};
use std::{io::{BufRead, Write}, path::PathBuf, time::Instant};

/// How a reply ended. `unread` is a last token that is in the reply and not in the sequence.
pub struct Ended { pub by_model: bool, pub unread: Option<u32> }

/// Up to `n` tokens after `logits`.
pub fn decode<M: Model>(m: &mut M, tok: &Tokenizer, d: &mut Decoder, mut logits: Vec<f32>, n: usize, out: &mut Sink) -> Result<Ended> {
    let end = |by_model, unread| Ok(Ended { by_model, unread });
    if n == 0 { return end(false, None); }
    loop {
        let mut last = match d.pick(tok, &mut logits, out) {
            Took::Token(t) if d.n >= n => return end(false, Some(t)),
            Took::Token(t) => t,
            Took::End => return end(true, None),
            Took::Stopped => return end(false, None),
        };
        // Drafts, for as long as the model picks the token after them itself.
        logits = loop {
            let Some(x) = d.draft(m, last, n - d.n)? else { break m.step(last)? };
            let read = x.logits.is_some();
            for (i, &t) in x.toks.iter().enumerate() {
                match d.take(tok, t, out) {
                    Took::Token(_) if d.n >= n => return end(false, (!read && i + 1 == x.toks.len()).then_some(t)),
                    Took::Token(_) => last = t,
                    Took::End => return end(true, None),
                    Took::Stopped => return end(false, None),
                }
            }
            if let Some(l) = x.logits { break l; }
        };
    }
}

/// Reads the prompt from `pos` on: at most `chunk` tokens, up to the next point where the state may be kept. Returns the
/// new position, with the logits at the end of the prompt.
pub(crate) fn read_part<M: Model>(m: &mut M, w: &Want, pos: usize, chunk: usize) -> Result<(usize, Option<Vec<f32>>)> {
    let total = w.prompt.ids.len();
    let stop = [w.sys, w.keep].into_iter().filter(|&p| p > pos).min().unwrap_or(total);
    let end = pos.saturating_add(chunk.max(1)).min(stop).min(total);
    let (ids, rows) = (&w.prompt.ids[pos..end], w.prompt.rows(pos, end));
    if end == total {
        let l = m.prefill(ids, rows)?;
        m.mark(Mark::End(&l))?;
        return Ok((end, Some(l)));
    }
    m.prefill_part(ids, rows)?;
    if end == w.keep { m.mark(Mark::History)?; } else if end == w.sys { m.mark(Mark::System)?; }
    Ok((end, None))
}

/// Makes the sequence the prompt `w`, from what it holds of it. Returns the logits.
fn read<M: Model>(m: &mut M, w: &Want) -> Result<Vec<f32>> {
    let (mut pos, ready) = m.open(w)?;
    crate::app::term::add_prefill_total(w.prompt.ids.len() - pos);
    if let Some(l) = ready { return Ok(l); }
    m.mark(Mark::Start)?;
    loop {
        ensure!(m.prepare()?, "no VRAM for the K/V of this prompt");
        let (end, l) = read_part(m, w, pos, m.chunk())?;
        pos = end;
        if let Some(l) = l { return Ok(l); }
    }
}

fn show(s: &str) -> bool {
    print!("{s}");
    std::io::stdout().flush().is_ok()
}

/// The status line of a reply: speeds, and what its expert cache and drafts did since `was`.
fn say_reply(m: &impl Model, prompt: usize, read_s: f64, n: usize, reply_s: f64, was: (Option<ExpertStats>, Drafts)) {
    let mut s = String::new();
    if prompt > 0 { s += &format!("prompt {prompt} tok {:.2} tok/s | ", prompt as f64 / read_s.max(1e-9)); }
    s += &format!("reply {n} tok {:.2} tok/s", n as f64 / reply_s.max(1e-9));
    let was_e = was.0.unwrap_or_default();
    if let Some(e) = m.expert_stats().filter(|e| e.cached && e.hits + e.misses > was_e.hits + was_e.misses) {
        let (h, k) = (e.hits - was_e.hits, e.misses - was_e.misses);
        s += &format!(", expert hit rate {:.1}%", 100.0 * h as f64 / (h + k) as f64);
    }
    let d0 = was.1.map_or((0, 0), |d| (d.1, d.2));
    s += &crate::server::http::format_drafts_suffix(m.drafts().and_then(|(k, p, a)| crate::server::http::draft_delta(k, d0, (p, a))));
    crate::say!("{s}");
}

/// Images and the video of the command line, for the first message.
pub struct Attached<'q> { pub images: &'q [String], pub video: Option<PathBuf> }

impl Attached<'_> {
    fn sources(&self) -> Vec<String> { self.images.iter().cloned().chain(self.video.iter().map(|_| LOCAL_VIDEO.to_string())).collect() }
    /// `text` with `mark` where each of them goes.
    fn place(&self, text: &str, mark: &str) -> String {
        let text = with_images(text, self.images.len(), mark);
        if self.video.is_none() { text } else if text.contains("<video>") { text.replacen("<video>", mark, 1) } else { format!("{mark}{text}") }
    }
    fn check<A: Arch>(&self, m: &A::Model<'_>) -> Result<()> {
        ensure!(self.images.is_empty() || self.video.is_none(), "--video and --image cannot be combined");
        ensure!(self.video.is_none() || A::VIDEO, "this model takes no video");
        ensure!(self.images.is_empty() && self.video.is_none() || A::takes_images(m), "these weights take no images");
        Ok(())
    }
}

/// Raw prompt (no template), prints the continuation.
pub fn generate<A: Arch>(g: &Gguf, prompt: &str, n: usize, with: Attached, o: Opts) -> Result<()> {
    let tok = Tokenizer::from_gguf(g)?;
    let a = A::open(g, &o)?;
    let mut m = A::load(g, &tok, &o)?;
    with.check::<A>(&m)?;
    let (ctx, sources) = (m.ctx(), with.sources());
    let mut enc = Images::new(o.mmproj, &m);
    enc.video = with.video.clone();
    let p = enc.prompt(&a, &tok, &with.place(prompt, &a.raw_image()), &sources.iter().map(String::as_str).collect::<Vec<_>>(), ctx, true)?;
    let t = Instant::now();
    let total = p.ids.len();
    let logits = read(&mut m, &Want { prompt: &p, owner: 0, sys: 0, keep: 0 })?;
    let (read_s, was, t) = (t.elapsed().as_secs_f64(), (m.expert_stats(), m.drafts()), Instant::now());
    let mut d = Decoder::raw(o.sampler, a.stops(&tok));
    let mut out = |_, s: &str| show(s);
    let room = n.min(ctx - total);
    let by_model = decode(&mut m, &tok, &mut d, logits, room, &mut out)?.by_model;
    d.finish(&tok, &mut out);
    println!();
    if d.n == room && room < n { crate::say!("stopped: the context is full at {ctx} tokens; raise --ctx"); }
    say_reply(&m, total, read_s, d.n, t.elapsed().as_secs_f64(), was);
    m.finished(d.n, by_model);
    Ok(())
}

/// The text that continues a chat after a reply: its end, the next user turn and the start of the reply to that. The
/// template itself says so, with a stand-in for the reply. `None` when it does not print the reply as it is.
fn next_turn<A: Arch>(a: &A, line: &str, o: &Opts) -> Result<Option<String>> {
    const REPLY: &str = "\u{1}";
    let msgs = [Msg::new("user", "."), Msg::new("assistant", REPLY), Msg::new("user", line)];
    let s = a.render(&turn(&msgs, o))?;
    Ok(s.rsplit_once(REPLY).map(|(_, after)| after.to_string()))
}

fn turn<'q>(msgs: &'q [Msg], o: &'q Opts) -> Turn<'q> {
    Turn { msgs, tools: &[], think: o.think, think_set: true, effort: o.effort.as_deref(), preserve: None }
}

/// Interactive chat. A model that keeps states of its own gets the whole conversation each turn, as from a server's client.
/// In any other the sequence holds it, reasoning included, and a turn adds only its own text. When the context is
/// full the oldest exchanges go.
pub fn chat<A: Arch>(g: &Gguf, system: Option<String>, n: usize, with: Attached, mut o: Opts) -> Result<()> {
    let tok = Tokenizer::from_gguf(g)?;
    let a = A::open(g, &o)?;
    let mut m = A::load(g, &tok, &o)?;
    m.set_effort(o.effort.as_deref(), o.think);
    let ctx = m.ctx();
    with.check::<A>(&m)?;
    let mut enc = Images::new(o.mmproj.take(), &m);
    enc.video = with.video.clone();
    let eos = a.stops(&tok);
    let mut history: Vec<Msg> = system.iter().map(|s| Msg::new("system", s)).collect();
    let first = history.len();
    // Exchanges that stay: the one with the images.
    let pinned = if with.sources().is_empty() { 0 } else { 2 };
    // Tokens a reply should find free.
    let reserve = n.min(ctx / 4).max(1);
    let mut unread = None;
    loop {
        print!("{}", crate::app::term::prompt());
        std::io::stdout().flush()?;
        let mut line = String::new();
        if std::io::stdin().lock().read_line(&mut line)? == 0 { break; }
        let line = line.trim_end();
        if line.is_empty() { continue; }
        let mut msg = Msg::new("user", line);
        if history.len() == first {
            msg.content = with.place(line, crate::text::chat::IMAGE_MARK);
            msg.images = with.sources();
        }
        history.push(msg);
        let more = if <A::Model<'_> as Model>::SAVES || m.toks().is_empty() { None } else { next_turn(&a, line, &o)? };
        if let Some(text) = &more {
            let mut p = enc.prompt(&a, &tok, text, &[], usize::MAX / 2, false)?;
            // The model may have written the end of its turn itself; a last token it has not read goes first.
            if let Some(t) = unread { p.ids.insert(0, t); } else if m.toks().last() == p.ids.first() { p.ids.remove(0); }
            if m.toks().len() + p.ids.len() + reserve <= ctx {
                let logits = { crate::app::term::add_prefill_total(p.ids.len()); m.prefill(&p.ids, Default::default())? };
                let open = a.opens_think(text, &history);
                unread = reply(&mut m, &a, &tok, &eos, &mut o, logits, open, n, &mut history)?;
                continue;
            }
        }
        // The whole conversation, with fewer of its oldest exchanges until a reply fits.
        let mut dropped = 0;
        let ready = loop {
            let t = turn(&history, &o);
            let sources: Vec<&str> = history.iter().flat_map(|m| &m.images).map(String::as_str).collect();
            let text = a.render(&t)?;
            let p = enc.prompt(&a, &tok, &text, &sources, usize::MAX / 2, false)?;
            if p.ids.len() + reserve <= ctx {
                let (sys, keep) = a.stable(&t)?;
                let mark = |s: &str| -> Result<usize> {
                    let k = s.matches(crate::text::chat::IMAGE_MARK).count();
                    Ok(if s.is_empty() { 0 } else { p.starts_with(&enc.ids(&a, &tok, s, &sources[..k], usize::MAX / 2)?) })
                };
                let keep = if keep.is_empty() { p.ids.len() } else { mark(&keep)? };
                break Some((mark(&sys)?.min(keep), keep, text, p));
            }
            let from = first + pinned;
            if history.len() < from + 3 { break None; }
            history.drain(from..from + 2);
            dropped += 1;
        };
        if dropped > 0 { crate::say!("context: dropped the {dropped} oldest exchanges to stay within --ctx {ctx}"); }
        let Some((sys, keep, text, p)) = ready else {
            println!("this message is too long for --ctx {ctx}; raise --ctx");
            history.pop();
            continue;
        };
        let logits = read(&mut m, &Want { prompt: &p, owner: 0, sys, keep })?;
        let open = a.opens_think(&text, &history);
        unread = reply(&mut m, &a, &tok, &eos, &mut o, logits, open, n, &mut history)?;
    }
    Ok(())
}

/// Prints a reply and adds it to `history`; a last token that is not in the sequence comes back.
#[allow(clippy::too_many_arguments)]
fn reply<A: Arch>(m: &mut A::Model<'_>, a: &A, tok: &Tokenizer, eos: &[u32], o: &mut Opts, logits: Vec<f32>, open: bool, n: usize, history: &mut Vec<Msg>) -> Result<Option<u32>> {
    let mut steer = Steer::new(a.marks(tok), eos.to_vec(), o.thinking_budget);
    steer.think_open = open;
    // The penalties count this reply only.
    let mut d = Decoder::new(a, tok, o.sampler.clone(), steer, eos.to_vec());
    let (mut last, mut answer, color) = (Part::Text, String::new(), crate::app::term::out());
    let mut out = |p: Part, s: &str| {
        if p != last {
            print!("{}", match (last, p) {
                (_, Part::Think) => if color { "\x1b[2m[" } else { "[" },
                (Part::Think, _) => if color { "]\x1b[0m\n" } else { "]\n" },
                _ => "\n",
            });
            last = p;
        }
        if p == Part::Text { answer += s; }
        show(s)
    };
    let (was, t) = ((m.expert_stats(), m.drafts()), Instant::now());
    let room = n.min(m.ctx() - m.toks().len());
    let ended = decode(m, tok, &mut d, logits, room, &mut out)?;
    d.finish(tok, &mut out);
    o.sampler.rng = d.rng();
    println!("{}", if last != Part::Think { "" } else if color { "]\x1b[0m" } else { "]" });
    say_reply(m, 0, 0.0, d.n, t.elapsed().as_secs_f64(), was);
    history.push(Msg::new("assistant", &answer));
    m.finished(d.n, ended.by_model);
    Ok(ended.unread)
}

/// Reads a greedy reply of `n` tokens, past any end token, for `bench`.
pub fn greedy<M: Model>(m: &mut M, tok: &Tokenizer, logits: Vec<f32>, n: usize) -> Result<usize> {
    let mut d = Decoder::raw(crate::cpu::ops::Sampler::greedy(), vec![]);
    if let Some(t) = decode(m, tok, &mut d, logits, n, &mut |_, _| true)?.unread { m.step(t)?; }
    Ok(d.n)
}
