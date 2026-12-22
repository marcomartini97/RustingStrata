//! `rustingstrata generate`, `chat` and `score`.
use super::{Arch, Model, Opts, Part, Steer, Turn, prompt::{Images, with_images}, reply::Sink, steer::{Decoder, Took}};
use crate::{chat::Msg, gguf::Gguf, tokenizer::Tokenizer};
use anyhow::{Result, ensure};
use std::io::{BufRead, Write};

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

fn show(s: &str) -> bool {
    print!("{s}");
    std::io::stdout().flush().is_ok()
}

fn say_drafts(m: &impl Model) {
    if let Some((kind, p, a)) = m.drafts() && p > 0 { crate::say!("\n{kind} drafts accepted {a}/{p} ({:.1}%)", 100.0 * a as f64 / p as f64); }
}

/// Raw prompt (no template), prints the continuation.
pub fn generate<A: Arch>(g: &Gguf, prompt: &str, n: usize, images: &[String], o: Opts) -> Result<()> {
    let tok = Tokenizer::from_gguf(g)?;
    let a = A::open(g, &o)?;
    let mut m = A::load(g, &tok, &o)?;
    let ctx = m.ctx();
    let sources: Vec<&str> = images.iter().map(String::as_str).collect();
    ensure!(sources.is_empty() || A::takes_images(&m), "these weights take no images");
    let p = Images::new(o.mmproj, m.dims().1).prompt(&a, &tok, &with_images(prompt, images.len(), &a.raw_image()), &sources, ctx, true)?;
    crate::term::add_prefill_total(p.ids.len());
    let logits = m.prefill(&p.ids, p.rows(0, p.ids.len()))?;
    let eos = a.stops(&tok);
    let mut d = Decoder::raw(o.sampler, eos);
    let mut out = |_, s: &str| show(s);
    decode(&mut m, &tok, &mut d, logits, n.min(ctx - p.ids.len()), &mut out)?;
    d.finish(&tok, &mut out);
    say_drafts(&m);
    println!();
    m.finished();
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

/// Interactive chat. The sequence holds the whole conversation, reasoning included, so each turn adds only its own text.
pub fn chat<A: Arch>(g: &Gguf, system: Option<String>, n: usize, images: &[String], mut o: Opts) -> Result<()> {
    let tok = Tokenizer::from_gguf(g)?;
    let a = A::open(g, &o)?;
    let mut m = A::load(g, &tok, &o)?;
    m.set_effort(o.effort.as_deref(), o.think);
    let ctx = m.ctx();
    ensure!(images.is_empty() || A::takes_images(&m), "these weights take no images");
    let enc = Images::new(o.mmproj.take(), m.dims().1);
    let eos = a.stops(&tok);
    let mut history: Vec<Msg> = system.iter().map(|s| Msg::new("system", s)).collect();
    let mut unread = None;
    loop {
        print!("{}", crate::term::prompt());
        std::io::stdout().flush()?;
        let mut line = String::new();
        if std::io::stdin().lock().read_line(&mut line)? == 0 { break; }
        let line = line.trim_end();
        if line.is_empty() { continue; }
        let first = m.toks().is_empty();
        let mut msg = Msg::new("user", line);
        if first {
            msg.content = with_images(line, images.len(), crate::chat::IMAGE_MARK);
            msg.images = images.to_vec();
        }
        history.push(msg);
        let next = if first { None } else { next_turn(&a, line, &o)? };
        let whole = next.is_none();
        let text = match next { Some(t) => t, None => a.render(&turn(&history, &o))? };
        let think_open = a.opens_think(&text, &history);
        let sources: Vec<&str> = if whole { history.iter().flat_map(|m| &m.images).map(String::as_str).collect() } else { vec![] };
        let mut p = enc.prompt(&a, &tok, &text, &sources, usize::MAX / 2, false)?;
        let logits = if whole {
            if p.ids.len() >= ctx { println!("context is full ({ctx} tokens); restart the chat"); break; }
            let (keep, ready) = m.resume(&p.ids);
            crate::term::add_prefill_total(p.ids.len() - keep);
            match ready { Some(l) => l, None => m.prefill(&p.ids[keep..], p.rows(keep, p.ids.len()))? }
        } else {
            // The model may have written the end of its turn itself; a last token it has not read goes first.
            if let Some(t) = unread { p.ids.insert(0, t); } else if m.toks().last() == p.ids.first() { p.ids.remove(0); }
            if m.toks().len() + p.ids.len() >= ctx { println!("context is full ({ctx} tokens); restart the chat"); break; }
            crate::term::add_prefill_total(p.ids.len());
            m.prefill(&p.ids, Default::default())?
        };
        let mut steer = Steer::new(a.marks(&tok), eos.clone(), o.thinking_budget);
        steer.think_open = think_open;
        // The penalties count this reply only.
        let mut d = Decoder::new(&a, &tok, o.sampler.clone(), steer, eos.clone());
        let (mut last, mut answer, color) = (Part::Text, String::new(), crate::term::out());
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
        let room = n.min(ctx - m.toks().len());
        let ended = decode(&mut m, &tok, &mut d, logits, room, &mut out)?;
        d.finish(&tok, &mut out);
        unread = ended.unread;
        o.sampler.rng = d.rng();
        println!("{}", if last != Part::Think { "" } else if color { "]\x1b[0m" } else { "]" });
        history.push(Msg::new("assistant", &answer));
        m.finished();
    }
    Ok(())
}

/// The number of tokens of a greedy reply of at most `n`, each of them read, for `bench`.
pub fn greedy<M: Model>(m: &mut M, tok: &Tokenizer, logits: Vec<f32>, eos: &[u32], n: usize) -> Result<usize> {
    let mut d = Decoder::raw(crate::ops::Sampler::greedy(), eos.to_vec());
    if let Some(t) = decode(m, tok, &mut d, logits, n, &mut |_, _| true)?.unread { m.step(t)?; }
    Ok(d.n)
}
