//! `rustingstrata chat` for DeepSeek-V4.1: greedy, CUDA for the matvecs and expert staging, KV kept across turns.
use super::forward::DsModel;
use crate::{chat::{Msg, Template}, gguf::{Gguf, Value}, tokenizer::Tokenizer};
use std::io::{BufRead, Write};

pub fn gpu_defaults() {
    // GPU on by default. The expert cache is sized from free VRAM unless STRATA_DS_GPU_EXPERTS says otherwise.
    if std::env::var_os("STRATA_DS_GPU").is_none() { unsafe { std::env::set_var("STRATA_DS_GPU", "1") } }
}

/// `gpu_defaults` for DeepSeek itself: without `--device` (STRATA_DS_DEVICES unset) it runs on every CUDA device, as
/// `rustingstrata interface` does, so a second card adds VRAM for the expert cache instead of sitting idle.
pub fn ds_defaults() {
    gpu_defaults();
    let cuda = std::env::var("STRATA_DS_BACKEND").map_or(true, |b| b == "cuda");
    if cuda && std::env::var_os("STRATA_DS_DEVICES").is_none() {
        let n = crate::cuda::device_uuids().len();
        if let Some(v) = default_devices(n) { unsafe { std::env::set_var("STRATA_DS_DEVICES", v) } }
    }
}

/// STRATA_DS_DEVICES for `n` CUDA devices: all of them, or None (the default device 0) for fewer than two.
fn default_devices(n: usize) -> Option<String> {
    (n > 1).then(|| (0..n).map(|d| d.to_string()).collect::<Vec<_>>().join(","))
}

#[test]
fn every_cuda_device_by_default() {
    assert_eq!(default_devices(0), None);
    assert_eq!(default_devices(1), None);
    assert_eq!(default_devices(2).as_deref(), Some("0,1"));
    assert_eq!(default_devices(4).as_deref(), Some("0,1,2,3"));
}

/// Decode bytes once. Only an incomplete UTF-8 suffix crosses a token
/// boundary. Invalid sequences follow String::from_utf8_lossy.
#[derive(Default)]
struct Pieces {
    pending: Vec<u8>,
    ready: String,
}

impl Pieces {
    fn push(&mut self, bytes: &[u8]) -> &str {
        self.pending.extend_from_slice(bytes);
        self.ready.clear();
        let mut rest = self.pending.as_slice();
        loop {
            match std::str::from_utf8(rest) {
                Ok(s) => {
                    self.ready.push_str(s);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let (valid, tail) = rest.split_at(e.valid_up_to());
                    self.ready.push_str(std::str::from_utf8(valid).unwrap());
                    let Some(bad) = e.error_len() else {
                        let used = self.pending.len() - tail.len();
                        self.pending.drain(..used);
                        break;
                    };
                    self.ready.push(char::REPLACEMENT_CHARACTER);
                    rest = &tail[bad..];
                }
            }
        }
        &self.ready
    }

    fn finish(&mut self) -> &'static str {
        if self.pending.is_empty() { return ""; }
        self.pending.clear();
        "\u{fffd}"
    }
}

#[test]
fn decode_partial_characters_and_invalid_bytes() {
    for data in ["中🙂aé<｜Assistant｜>".as_bytes(), &[240, 159, 146, 97, 255, 224, 169], &[195, 188, 240]] {
        for size in 1..=data.len() {
            let mut pieces = Pieces::default();
            let mut out = String::new();
            for chunk in data.chunks(size) {
                out.push_str(pieces.push(chunk));
                assert!(pieces.pending.len() < 4);
            }
            out.push_str(pieces.finish());
            assert_eq!(out, String::from_utf8_lossy(data));
            assert_eq!(pieces.finish(), "");
        }
    }
}

/// Greedy CLI output. Return the final token if it was printed at the
/// generation limit but has not yet been consumed by the model.
fn print_reply(m: &mut DsModel, tok: &Tokenizer, ids: &[u32], n: usize) -> anyhow::Result<Option<u32>> {
    anyhow::ensure!(!ids.is_empty(), "cannot encode an empty prompt");
    let eos = tok.eos_ids();
    let mut logits = m.prefill(ids);
    let mut pieces = Pieces::default();
    let mut pending = None;
    for i in 0..n {
        let next = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
        if eos.contains(&next) { break; }
        crate::term::decoded(1);
        let text = pieces.push(&tok.decode_piece(next));
        if !text.is_empty() {
            print!("{text}");
            std::io::stdout().flush()?;
        }
        if i + 1 < n { logits = m.step(next); } else { pending = Some(next); }
    }
    println!("{}", pieces.finish());
    Ok(pending)
}

/// `rustingstrata generate`: raw prompt (no template), greedy, prints the continuation.
pub fn generate(g: &Gguf, prompt: &str, n: usize, chunk: Option<usize>) -> anyhow::Result<()> {
    ds_defaults();
    let tok = Tokenizer::from_gguf(g)?;
    let mut m = DsModel::new(g)?;
    m.chunk = chunk;
    print_reply(&mut m, &tok, &tok.encode(prompt)?, n)?;
    Ok(())
}

pub fn chat(g: &Gguf, system: Option<String>, n: usize, think: bool, chunk: Option<usize>) -> anyhow::Result<()> {
    ds_defaults();
    let tok = Tokenizer::from_gguf(g)?;
    let mut m = DsModel::new(g)?;
    m.chunk = chunk;
    let mut pending = None;
    let tpl = Template::Ds;
    let mut first = true;
    let stdin = std::io::stdin();
    loop {
        print!("{}", crate::term::prompt());
        std::io::stdout().flush()?;
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 { break; }
        let line = line.trim_end();
        if line.is_empty() { continue; }
        // First turn: the full template. Later turns: the cache already holds everything up to the reply, so append only
        // the end-of-sentence token and the next user turn (earlier think blocks stay in the cache).
        let text = if first {
            let mut msgs: Vec<Msg> = system.iter().map(|s| Msg::new("system", s)).collect();
            msgs.push(Msg::new("user", line));
            tpl.render(&msgs, &[], think, false, true)
        } else {
            format!("<｜end▁of▁sentence｜><｜User｜>{line}<｜Assistant｜>{}", if think { "<think>" } else { "</think>" })
        };
        first = false;
        let mut ids = tok.encode(&text)?;
        if let Some(last) = pending.take() { ids.insert(0, last); }
        pending = print_reply(&mut m, &tok, &ids, n)?;
    }
    Ok(())
}

/// Prompt plus reply limit per request: `--ctx`, else `STRATA_DS_CTX`, else the model's trained context.
fn ctx_limit(g: &Gguf) -> usize {
    let arch = g.meta.get("general.architecture").and_then(Value::as_str).unwrap_or_default();
    crate::ctx_limit(std::env::var("STRATA_DS_CTX").ok().and_then(|v| v.parse().ok())
        .or_else(|| g.meta.get(&format!("{arch}.context_length")).and_then(Value::as_u64).map(|v| v as usize)).unwrap_or(usize::MAX))
}

/// Single-sequence entry point for library callers.
pub fn serve<'a>(g: &'a Gguf, tok: &'a Tokenizer, name: &'a str, chunk: Option<usize>) -> anyhow::Result<crate::serve::Own<'a>> {
    Ok(workers(g, tok, name, chunk, 1, Default::default())?.pop().unwrap())
}

pub type Worker<'a> = Box<dyn FnMut(&mut std::net::TcpStream, &crate::serve::ChatRequest)
    -> anyhow::Result<crate::serve::Done> + Send + 'a>;

/// A cached sequence: its model, the owner of its tokens and when it last answered.
struct Seq<'a> { model: DsModel<'a>, owner: Option<u64>, used: u64 }

/// The idle sequence (`None` while taken) to answer `ids` for `owner`: the one whose cached tokens are the longest
/// prefix of `ids`, else the least recently used one, so other conversations keep their caches.
fn pick(idle: &[Option<(Option<u64>, &[u32], u64)>], owner: u64, ids: &[u32]) -> Option<usize> {
    let reuse = |o: Option<u64>, toks: &[u32]| if o == Some(owner) && toks.len() < ids.len() && ids.starts_with(toks) { toks.len() } else { 0 };
    idle.iter().enumerate().filter_map(|(i, s)| s.map(|(o, toks, used)| (i, reuse(o, toks), used)))
        .max_by(|a, b| a.1.cmp(&b.1).then(b.2.cmp(&a.2))).map(|(i, ..)| i)
}

#[test]
fn pick_longest_cached_prefix_else_least_recent() {
    let (a, b): (&[u32], &[u32]) = (&[1, 2], &[1, 2, 3]);
    let ids = [1, 2, 3, 4];
    assert_eq!(pick(&[Some((Some(7), a, 5)), Some((Some(7), b, 1)), None], 7, &ids), Some(1));
    // Another owner's cache, or a sequence that diverges, is worth nothing: the oldest is replaced.
    assert_eq!(pick(&[Some((Some(7), a, 5)), Some((Some(8), b, 1))], 9, &ids), Some(1));
    assert_eq!(pick(&[Some((Some(7), &[1, 5], 5)), Some((None, &[], 0)), Some((Some(7), b, 3))], 7, &[9]), Some(1));
    // A prompt equal to the cached one is prefilled from scratch, so it falls back to the least recent.
    assert_eq!(pick(&[Some((Some(7), b, 2)), Some((Some(7), &[], 3))], 7, b), Some(0));
    assert_eq!(pick(&[None, None], 7, &ids), None);
}

/// Build the weights once. The sequences are shared by the workers: each request takes the idle sequence that
/// already holds the longest prefix of its prompt, so a conversation keeps its cache whichever worker answers it.
pub fn workers<'a>(g: &'a Gguf, tok: &'a Tokenizer, name: &'a str, chunk: Option<usize>,
    count: usize, stats: std::sync::Arc<std::sync::Mutex<crate::serve::Stats>>) -> anyhow::Result<Vec<Worker<'a>>> {
    use std::sync::{Arc, Mutex, atomic::{AtomicU64, Ordering::Relaxed}};
    ds_defaults();
    let mut m = DsModel::new(g)?;
    m.chunk = chunk;
    crate::serve::warm_up(tok, |ids| { m.prefill(ids); m.reset(); })?;
    let ctx = ctx_limit(g);
    stats.lock().unwrap().slot_list = (0..count).map(|id| crate::serve::SlotSnapshot {
        id, n_ctx: ctx, is_processing: false, n_ctx_processed: 0, n_cache_tokens: 0,
        owner: 0, search_start: 0, n_evaluated_tokens: 0,
    }).collect();
    let mut slots: Vec<_> = (1..count).map(|_| m.new_slot()).collect();
    slots.push(m);
    let pool = Arc::new(Mutex::new(slots.into_iter().map(|model| Some(Seq { model, owner: None, used: 0 })).collect::<Vec<_>>()));
    let clock = Arc::new(AtomicU64::new(0));
    Ok((0..count).map(|_| {
        let (stats, pool, clock) = (stats.clone(), pool.clone(), clock.clone());
        Box::new(move |c: &mut std::net::TcpStream, q: &crate::serve::ChatRequest| {
            use anyhow::Context;
            let ids = tok.encode(&Template::Ds.render(&q.messages, &q.tools, q.think.unwrap_or(false), q.preserve_thinking.unwrap_or(true), true))
                .ok().filter(|i| !i.is_empty()).context("cannot encode prompt")?;
            let (id, mut seq) = {
                let mut p = pool.lock().unwrap();
                let idle: Vec<_> = p.iter().map(|s| s.as_ref().map(|s| (s.owner, s.model.toks.as_slice(), s.used))).collect();
                let id = pick(&idle, q.owner, &ids).context("no idle DeepSeek sequence")?;
                (id, p[id].take().unwrap())
            };
            if seq.owner != Some(q.owner) { seq.model.reset(); seq.owner = Some(q.owner); }
            let mut model = seq.model;
            {
                let mut st = stats.lock().unwrap();
                let slot = &mut st.slot_list[id];
                slot.owner = q.owner;
                slot.is_processing = true;
                slot.n_cache_tokens = model.toks.len();
                slot.n_ctx_processed = model.toks.len();
            }
            let result = respond(&mut model, tok, name, ctx, c, q, &ids);
            if result.is_err() { model.reset(); }
            {
                let mut st = stats.lock().unwrap();
                let slot = &mut st.slot_list[id];
                slot.is_processing = false;
                slot.n_cache_tokens = model.toks.len();
                slot.n_ctx_processed = model.toks.len();
            }
            pool.lock().unwrap()[id] = Some(Seq { model, owner: seq.owner, used: clock.fetch_add(1, Relaxed) + 1 });
            result
        }) as Worker<'a>
    }).collect())
}

fn respond(m: &mut DsModel, tok: &Tokenizer, name: &str, ctx: usize,
    c: &mut std::net::TcpStream, q: &crate::serve::ChatRequest, ids: &[u32]) -> anyhow::Result<crate::serve::Done> {
    use serde_json::json;
    let eos = tok.eos_ids();
    let mut lim = crate::grammar::Constraint::new(q, tok)?;
    anyhow::ensure!(ids.len() <= ctx, "{}", crate::serve::too_long(ids.len(), ctx));
    let t = std::time::Instant::now();
    let keep = if m.toks.len() < ids.len() && ids.starts_with(&m.toks) { m.toks.len() } else { m.reset(); 0 };
    if q.stream && !q.head_sent { let _ = write!(c, "{}", crate::serve::sse_head(c)); }
    let mut logits = crate::serve::alive(c, q.stream, || m.prefill(&ids[keep..]));
    let prefill_s = t.elapsed().as_secs_f64();
    let n = q.max_tokens.unwrap_or(usize::MAX).min(ctx - ids.len());
    let chunk = |d: serde_json::Value, fin: Option<&str>| json!({"object": "chat.completion.chunk", "model": name, "choices": [{"index": 0, "delta": d, "finish_reason": fin}]});
    let tools = q.tool_calls && !q.tools.is_empty();
    let mut hold = crate::chat::Hold::new(tools, q.stop.clone()).tagged(Template::Ds.call_tag());
    let (mut completion, mut pieces, mut done) = (0, Pieces::default(), "length");
    let mut alive = std::time::Instant::now();
    for i in 0..n {
        let next = crate::grammar::greedy(&mut lim, &mut logits);
        if eos.contains(&next) { done = "stop"; break; }
        completion += 1;
        crate::term::decoded(1);
        let t = hold.push(pieces.push(&tok.decode_piece(next)));
        if q.stream && !(if t.is_empty() { crate::serve::held(c, &mut alive) } else { write!(c, "data: {}\n\n", chunk(json!({"content": t}), None)).is_ok() }) { break; }
        if hold.stopped { break; }
        if i + 1 < n { logits = m.step(next); }
    }
    let tail = hold.push(pieces.finish());
    if q.stream && !tail.is_empty() { let _ = write!(c, "data: {}\n\n", chunk(json!({"content": tail}), None)); }
    let calls = if tools { Template::Ds.parse_calls(&hold.text, &q.tools) } else { None };
    let done = if calls.is_some() { "tool_calls" } else if hold.stopped { "stop" } else { done };
    let calls_json = |(content, calls): &(String, Vec<(String, String)>), stream: bool| {
        let c: Vec<_> = calls.iter().enumerate().map(|(k, (f, a))| {
            let mut c = json!({"id": format!("call_{k}"), "type": "function", "function": {"name": f, "arguments": a}});
            if stream { c["index"] = k.into(); }
            c
        }).collect();
        if stream { json!({"tool_calls": c}) } else { json!({"role": "assistant", "content": if content.is_empty() { None } else { Some(content) }, "tool_calls": c}) }
    };
    let d = crate::serve::Done { prompt: ids.len(), cached: keep, completion, prefill_s, finish: done, drafts: None };
    let timings = d.timings(t);
    let usage = json!({"prompt_tokens": ids.len(), "completion_tokens": completion, "total_tokens": ids.len() + completion, "prompt_tokens_details": {"cached_tokens": keep}});
    if q.stream {
        match &calls {
            Some(x) => { let _ = write!(c, "data: {}\n\n", chunk(calls_json(x, true), None)); }
            None if !hold.rest().is_empty() => { let _ = write!(c, "data: {}\n\n", chunk(json!({"content": hold.rest()}), None)); }
            None => {}
        }
        let mut last = chunk(json!({}), Some(done));
        last["usage"] = usage;
        last["timings"] = timings;
        let _ = write!(c, "data: {last}\n\ndata: [DONE]\n\n");
    }
    else {
        let message = match &calls { Some(x) => calls_json(x, false), None => json!({"role": "assistant", "content": hold.text}) };
        let b = json!({"object": "chat.completion", "model": name, "choices": [{"index": 0, "message": message, "finish_reason": done}],
            "usage": usage, "timings": timings});
        crate::serve::send(c, "200 OK", "application/json", &b.to_string());
    }
    Ok(d)
}
