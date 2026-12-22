//! `rustingstrata generate|chat|serve` for NemoChonk Nano: the engine's sampler, the thinking budget and the
//! template's reasoning effort; the projections and resident experts on the GPU when it is open, the K/V and the
//! recurrent state kept across requests while the new prompt extends them.
//! Tool calls (`[TOOL_CALLS]name[ARGS]{..}`) go out as OpenAI `tool_calls`, `tool_choice` is enforced; images use a
//! Pixtral `--mmproj` on GPU or CPU.
use super::forward::{IMAGE, N_EMBD, NemoModel};
use crate::{chat::{IMAGE_MARK, Json, Msg}, gguf::Gguf, ops::Sampler, tokenizer::Tokenizer};
use anyhow::{Context, Result, bail, ensure};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

const THINK: &str = "[THINK]";
const THINK_END: &str = "[/THINK]";
const EOS_TEXT: &str = "</s>";
const CALLS: &str = "[TOOL_CALLS]";
const ARGS: &str = "[ARGS]";
const IMG_END: &str = "[IMG_END]";

pub use crate::deepseek::chat::gpu_defaults;

/// The levels the template knows; it raises on any other (`effort` maps the API's levels onto these).
pub const EFFORTS: [&str; 3] = ["low", "high", "max"];

/// The template's `reasoning_effort` (low, high or max; default high) for a request's thinking switch and effort: the
/// API's level names in any case, and numbers from 0 to 1 in thirds. The template has no level without reasoning:
/// "none" and thinking off give low. A value it cannot place gives the default.
pub fn effort(think: Option<bool>, requested: Option<&str>) -> &'static str {
    if think == Some(false) { return "low"; }
    let Some(r) = requested else { return "high" };
    match r.to_ascii_lowercase().as_str() {
        "none" | "off" | "minimal" | "low" => "low",
        "medium" | "high" => "high",
        "xhigh" | "max" => "max",
        x => match x.parse::<f32>() {
            Ok(f) if (0.0..1.0 / 3.0).contains(&f) => "low",
            Ok(f) if (2.0 / 3.0..=1.0).contains(&f) => "max",
            _ => "high",
        },
    }
}

/// Jinja's `tojson` as llama.cpp and jinja2 print it for this template: `", "` and `": "`, non-ASCII kept, numbers
/// as written (`Json::dump` prints floats as `%g`, which would change call arguments the model wrote).
fn dump(j: &Json) -> String {
    match j {
        Json::Num(n) => n.to_string(),
        Json::Arr(a) => format!("[{}]", a.iter().map(dump).collect::<Vec<_>>().join(", ")),
        Json::Obj(o) => format!("{{{}}}", o.iter().map(|(k, v)| format!("{}: {}", serde_json::to_string(k).unwrap(), dump(v))).collect::<Vec<_>>().join(", ")),
        j => j.dump(),
    }
}

/// The GGUF's chat template as llama.cpp renders it (its Ministral 3 handler: a message's `reasoning_content` becomes a
/// thinking block before its text), BOS included; it has no generation prompt: the reply follows `[/INST]` or
/// `[/TOOL_RESULTS]` directly. An assistant message last is a start of the reply the model continues (llama.cpp's
/// continuation: its thinking block, empty or not, then its text, no `</s>`; with reasoning and no text the thinking
/// block stays open, so the model goes on reasoning). Content given as parts is joined without a separator, as the
/// template loops over them. A system message after the first is written where it stands, as Mistral's instruct
/// tokenizer does and Basalt with it (the GGUF's template refuses one); those before the first other message all precede
/// the tools and settings. An effort the template does not know is refused, as the template raises on it.
// ponytail: the template's role-alternation check is not enforced.
pub fn render(msgs: &[Msg], tools: &[Json], effort: &str) -> Result<String> {
    ensure!(EFFORTS.contains(&effort), "reasoning_effort should be one of low, high, max, got {effort:?}");
    let text = msg_text;
    let think = |m: &Msg| m.reasoning.as_deref().filter(|r| !r.is_empty()).map_or(String::new(), |r| format!("{THINK}{r}{THINK_END}"));
    let mut s = String::from("<s>");
    let system = |m: &Msg| -> Result<String> {
        ensure!(m.images.is_empty(), "images are not supported in system messages for nemochonk");
        Ok(format!("[SYSTEM_PROMPT]{}{}[/SYSTEM_PROMPT]", think(m), text(m)))
    };
    let lead = msgs.iter().take_while(|m| m.role == "system").count();
    for m in &msgs[..lead] { s += &system(m)?; }
    if !tools.is_empty() { s += &format!("[AVAILABLE_TOOLS]{}[/AVAILABLE_TOOLS]", dump(&Json::Arr(tools.to_vec()))); }
    s += &settings(effort);
    let rest = &msgs[lead..];
    for (i, m) in rest.iter().enumerate() {
        match m.role.as_str() {
            "user" => s += &format!("[INST]{}[/INST]", msg_media_text(m, true)),
            "assistant" if i + 1 == rest.len() && m.calls.is_empty() => {
                ensure!(m.images.is_empty(), "images are not supported in assistant messages for nemochonk");
                let r = m.reasoning.as_deref().unwrap_or("");
                s += &if continues_thinking(msgs) { format!("{THINK}{r}") } else { format!("{THINK}{r}{THINK_END}{}", text(m)) };
            }
            "assistant" => {
                ensure!(m.images.is_empty(), "images are not supported in assistant messages for nemochonk");
                ensure!(!text(m).is_empty() || m.reasoning.as_deref().is_some_and(|r| !r.is_empty()) || !m.calls.is_empty(),
                    "an assistant message needs content, reasoning or tool calls");
                s += &think(m);
                s += &text(m);
                for c in &m.calls { s += &format!("{CALLS}{}{ARGS}{}", c.name, dump(&c.args)); }
                s += EOS_TEXT;
            }
            "tool" => s += &format!("[TOOL_RESULTS]{}[/TOOL_RESULTS]", msg_media_text(m, false)),
            "system" => s += &system(m)?,
            role => bail!("expected user, assistant, tool or system messages, got {role:?}"),
        }
    }
    Ok(s)
}

/// The calls of a reply, one `name[ARGS]{json}` body each (the text after each `[TOOL_CALLS]` token): (name,
/// arguments) each. None when a body has no `[ARGS]`, names a tool outside `tools` (all names allowed when empty), or
/// its arguments are not a JSON object; only the first call when `parallel` is false.
pub fn parse_calls(bodies: &[String], tools: &[Json], parallel: bool) -> Option<Vec<(String, String)>> {
    let known = |n: &str| tools.is_empty() || tools.iter().any(|t| t.get("function").get("name").as_str() == Some(n));
    let calls: Option<Vec<_>> = bodies.iter().take(if parallel { usize::MAX } else { 1 }).map(|b| {
        let (name, args) = b.split_once(ARGS)?;
        let (name, args) = (name.trim(), args.trim());
        (known(name) && serde_json::from_str::<serde_json::Value>(args).is_ok_and(|v| v.is_object())).then(|| (name.to_string(), args.to_string()))
    }).collect();
    calls.filter(|c| !c.is_empty())
}

/// `parse_calls` of a finished reply. `capped`: the token limit ended it, so a last call that is not whole is dropped
/// from `bodies` instead of voiding the finished calls before it or going out as text (as Basalt's Mistral 5 parser).
/// The bool says so: such a reply finishes with "length", as the main engine's does.
fn reply_calls(bodies: &mut Vec<String>, tools: &[Json], parallel: bool, capped: bool) -> (Option<Vec<(String, String)>>, bool) {
    let whole = |b: &String| b.split_once(ARGS).is_some_and(|(_, a)| serde_json::from_str::<serde_json::Value>(a.trim()).is_ok_and(|v| v.is_object()));
    let cut = capped && bodies.last().is_some_and(|b| !whole(b));
    if cut { bodies.pop(); }
    (parse_calls(bodies, tools, parallel), cut)
}

/// A message's text as the template sees it: its text parts joined without a separator, else its content.
fn msg_text(m: &Msg) -> String { m.texts.as_ref().map_or_else(|| m.content.clone(), |t| t.concat()) }

/// Like `msg_text`, preserving `IMAGE_MARK` placeholders for user/tool messages with images. Matches the GGUF's
/// Mistral v15 template: no `\n` separators around image marks, and a single trailing image on a user turn with
/// text moves to the front of `[INST]`.
fn msg_media_text(m: &Msg, is_user: bool) -> String {
    if m.images.is_empty() { return msg_text(m); }
    let mut s = if m.content.contains(IMAGE_MARK) {
        // `Msg::from_json` joins content parts with `\n`; strip separators directly adjacent to IMAGE_MARK.
        let mut out = String::with_capacity(m.content.len());
        let parts: Vec<&str> = m.content.split(IMAGE_MARK).collect();
        for (i, part) in parts.iter().enumerate() {
            let mut p = *part;
            if i > 0 { p = p.strip_prefix('\n').unwrap_or(p); }
            if i + 1 < parts.len() { p = p.strip_suffix('\n').unwrap_or(p); }
            if i > 0 { out.push_str(IMAGE_MARK); }
            out.push_str(p);
        }
        out
    } else {
        format!("{}{}", IMAGE_MARK.repeat(m.images.len()), msg_text(m))
    };
    if is_user && m.images.len() == 1 && s.ends_with(IMAGE_MARK) && s.len() > IMAGE_MARK.len() {
        s.truncate(s.len() - IMAGE_MARK.len());
        s.insert_str(0, IMAGE_MARK);
    }
    s
}

fn with_images(text: &str, count: usize) -> String {
    if count == 0 { return text.into(); }
    if text.contains("<image>") { return text.replace("<image>", IMAGE_MARK); }
    format!("{}{text}", IMAGE_MARK.repeat(count))
}

fn encode_prompt_images(
    tok: &Tokenizer,
    text: &str,
    images: &[&str],
    mmproj: Option<&Path>,
    ctx: usize,
    raw_special: bool,
    mut cache: Option<&mut std::collections::HashMap<u64, Vec<Vec<f32>>>>,
) -> Result<(Vec<u32>, Vec<Vec<f32>>)> {
    let enc = |s: &str, bos: bool| -> Result<Vec<u32>> {
        if raw_special { tok.encode_special(s, bos) } else { tok.encode(s) }
    };
    if images.is_empty() {
        let ids = enc(text, raw_special)?;
        ensure!(ids.len() < ctx, "{}", crate::serve::too_long(ids.len(), ctx));
        return Ok((ids, vec![]));
    }
    ensure!(text.matches(IMAGE_MARK).count() == images.len(), "image placeholder count differs from the number of images");
    let mut projector: Option<crate::vision::VisionProjector> = None;
    let img_end_ids = tok.encode(IMG_END)?;
    ensure!(img_end_ids.len() == 1, "tokenizer has no single {IMG_END} token");
    let img_end_id = img_end_ids[0];
    let hashes = image_hashes(images);
    let mut parts = text.split(IMAGE_MARK);
    let mut ids = enc(parts.next().unwrap(), raw_special)?;
    let mut features = Vec::new();
    for ((src, &key), rest) in images.iter().zip(&hashes).zip(parts) {
        ensure!(crate::chat::video_source(src).is_none(), "video input is not supported for nemochonk");
        let tail = tok.encode(rest)?;
        let cached = cache.as_deref().and_then(|c| c.get(&key).cloned());
        let block = if let Some(b) = cached {
            let total = ids.len() + b.len() + 1 + tail.len();
            ensure!(total < ctx, "{}", crate::serve::too_long(total, ctx));
            b
        } else {
            let p = match &mut projector {
                Some(p) => p,
                None => {
                    let p = crate::vision::VisionProjector::open(mmproj.context("NemoChonk image input needs a pixtral --mmproj")?)?;
                    ensure!(p.cfg().kind == crate::vision::ProjectorKind::Pixtral, "expected a pixtral projector, got {}", p.cfg().projector_type);
                    crate::vision::validate_projection(p.cfg(), N_EMBD)?;
                    projector.insert(p)
                }
            };
            let img = crate::vision::load_image(src)?;
            let (n_img, _) = p.count_tokens(img.width() as usize, img.height() as usize)?;
            let total = ids.len() + n_img + 1 + tail.len();
            ensure!(total < ctx, "{}", crate::serve::too_long(total, ctx));
            let room = super::vram::image_room();
            let (block, _, _) = crate::vision::encode_image(p, &img)?;
            drop(room);
            if let Some(c) = cache.as_deref_mut() {
                if c.len() >= 4 { c.clear(); }
                c.insert(key, block.clone());
            }
            block
        };
        ids.extend(std::iter::repeat_n(IMAGE, block.len()));
        features.extend(block);
        ids.push(img_end_id);
        ids.extend(tail);
    }
    Ok((ids, features))
}

/// The encoded images that the `--parallel` slots share. One image is encoded at a time (the encoder's VRAM), and only
/// a request with an image that is not cached waits for that.
#[derive(Default)]
struct ImageCache {
    blocks: std::sync::Mutex<std::collections::HashMap<u64, Vec<Vec<f32>>>>,
    encoding: std::sync::Mutex<()>,
}

impl ImageCache {
    fn prompt(&self, tok: &Tokenizer, text: &str, images: &[&str], mmproj: Option<&Path>, ctx: usize) -> Result<(Vec<u32>, Vec<Vec<f32>>)> {
        if images.is_empty() { return encode_prompt_images(tok, text, images, mmproj, ctx, false, None); }
        // A panic in an encode leaves both locks usable: the map is only written with finished blocks.
        let blocks = || self.blocks.lock().unwrap_or_else(|e| e.into_inner());
        let hashes = image_hashes(images);
        let cached = || -> std::collections::HashMap<_, _> {
            let b = blocks();
            hashes.iter().filter_map(|h| Some((*h, b.get(h)?.clone()))).collect()
        };
        let mut mine = cached();
        let _encoding = if hashes.iter().all(|h| mine.contains_key(h)) { None } else {
            let g = self.encoding.lock().unwrap_or_else(|e| e.into_inner());
            mine = cached(); // the request before this one may have had the same image
            Some(g)
        };
        let out = encode_prompt_images(tok, text, images, mmproj, ctx, false, Some(&mut mine))?;
        let mut b = blocks();
        for (h, block) in mine {
            if b.contains_key(&h) { continue; }
            if b.len() >= 4 { b.clear(); }
            b.insert(h, block);
        }
        Ok(out)
    }
}

fn image_hashes(images: &[&str]) -> Vec<u64> {
    use std::hash::{Hash, Hasher};
    images.iter().map(|s| {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        s.hash(&mut h);
        h.finish()
    }).collect()
}

/// The prompt ends inside a thinking block: the last message is the assistant's, with reasoning and no text or calls
/// (llama.cpp's reasoning continuation).
pub fn continues_thinking(msgs: &[Msg]) -> bool {
    msgs.last().is_some_and(|m| m.role == "assistant" && m.calls.is_empty() && m.reasoning.as_deref().is_some_and(|r| !r.is_empty()) && msg_text(m).is_empty())
}

fn settings(effort: &str) -> String { format!("[MODEL_SETTINGS]{{\"reasoning_effort\": \"{effort}\"}}[/MODEL_SETTINGS]") }

/// What a reply token belongs to: the reasoning (`[THINK]` as the reply's first token to `[/THINK]`), the answer, or
/// the tool calls (from the first `[TOOL_CALLS]` token on).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Part { Think, Text, Call }

/// Splits reply tokens into parts and text pieces, as llama.cpp's Ministral 3 parser: `[THINK]` as the first token
/// opens the reasoning, `[/THINK]` closes it, each `[TOOL_CALLS]` token starts a call (an empty piece of the call part;
/// the call's text follows). Other markers are text. The text of each part is decoded as a whole, so a piece never
/// ends inside a character. The whitespace right after `[/THINK]` is dropped.
struct Parts { marks: [Option<u32>; 3], part: Part, buf: Vec<u32>, shown: usize, first: bool, lead: bool }

impl Parts {
    fn new(tok: &Tokenizer) -> Self {
        Parts { marks: [THINK, THINK_END, CALLS].map(|t| tok.token_id(t)), part: Part::Text, buf: vec![], shown: 0, first: true, lead: false }
    }

    /// Takes token `t`; false when `piece` asked to stop.
    fn push(&mut self, tok: &Tokenizer, t: u32, piece: &mut impl FnMut(Part, &str) -> bool) -> bool {
        let first = std::mem::take(&mut self.first);
        let to = match self.marks.iter().position(|&m| m == Some(t)) {
            Some(0) if first => Some(Part::Think),
            Some(1) if self.part == Part::Think => Some(Part::Text),
            Some(2) => Some(Part::Call),
            _ => None,
        };
        if let Some(p) = to {
            (self.part, self.shown, self.lead) = (p, 0, p == Part::Text);
            self.buf.clear();
            return p != Part::Call || piece(p, "");
        }
        self.buf.push(t);
        let s = tok.decode(&self.buf).unwrap_or_default();
        if !s.ends_with('\u{FFFD}') && s.len() > self.shown && s.is_char_boundary(self.shown) {
            let mut p = &s[self.shown..];
            if self.lead { p = p.trim_start(); self.lead = p.is_empty(); }
            if !p.is_empty() && !piece(self.part, p) { return false; }
            self.shown = s.len();
        }
        true
    }
}

/// What `decode` forces on top of sampling: the thinking budget (`[/THINK]` after `budget` reasoning tokens, 0: no
/// limit), a tool call for `tool_choice` "required" or a named function (`[TOOL_CALLS]`, for a named one also its name
/// and `[ARGS]`, right after the think block or at once without one, EOS held off until then, and the first call's
/// arguments held to a JSON object, the function's parameter schema when named), and no tool call for "none"
/// (`[TOOL_CALLS]` banned).
#[derive(Default)]
pub struct Steer {
    budget: usize,
    think_n: usize,
    call: Option<Vec<u32>>,
    args: Option<crate::grammar::Constraint>,
    ban: Option<u32>,
    queue: std::collections::VecDeque<u32>,
    /// [THINK], [/THINK], [ARGS]
    ids: [Option<u32>; 3],
    eos: Vec<u32>,
    /// The prompt ends inside a thinking block (an assistant message last with reasoning and no text): the reply
    /// starts in the reasoning.
    pub think_open: bool,
}

impl Steer {
    pub fn new(tok: &Tokenizer, budget: usize) -> Self {
        Steer { budget, ids: [THINK, THINK_END, ARGS].map(|t| tok.token_id(t)), eos: tok.eos_ids(), ..Default::default() }
    }

    /// `new` with the request's `thinking_budget` (else `budget`) and `tool_choice`.
    pub fn for_request(tok: &Tokenizer, q: &crate::serve::ChatRequest, budget: usize) -> Result<Self> {
        let mut s = Steer::new(tok, q.thinking_budget.unwrap_or(budget));
        let calls = tok.token_id(CALLS);
        if !q.tool_calls || q.tools.is_empty() { s.ban = calls; }
        if !q.tool_calls || !q.tool_required || q.tools.is_empty() { return Ok(s); }
        let mut call: Vec<u32> = calls.into_iter().collect();
        let mut schema = None;
        if let Some(name) = &q.tool_name {
            let f = q.tools.iter().map(|t| t.get("function")).find(|f| f.get("name").as_str() == Some(name.as_str()))
                .with_context(|| format!("tool_choice names {name:?}, which is not among the tools"))?;
            call.extend(tok.encode(name)?);
            call.extend(s.ids[2]);
            schema = Some(dump(f.get("parameters"))).filter(|p| p.contains("\"properties\""));
        }
        let rf = match schema {
            Some(p) => format!(r#"{{"type": "json_schema", "json_schema": {{"schema": {p}}}}}"#),
            None => r#"{"type": "json_object"}"#.into(),
        };
        let g = crate::grammar::response_format(&serde_json::from_str(&rf)?)?.context("tool arguments grammar")?;
        s.args = crate::grammar::Constraint::of(&[], Some(std::sync::Arc::new(g)), tok)?;
        s.call = Some(call);
        Ok(s)
    }

    /// The token to force at step `i` of the reply, now in `part`; bans what may not come next in `logits`.
    fn next(&mut self, i: usize, part: Part, logits: &mut [f32]) -> Option<u32> {
        if let Some(b) = self.ban { logits[b as usize] = f32::NEG_INFINITY; }
        // A forced call starts the reply unless a think block comes first: the first token is [THINK] or the call's
        // [TOOL_CALLS], whichever the sampler picks (`took` queues the rest of the call).
        if i == 0 && !self.think_open && let Some(c) = &self.call && let Some(&first) = c.first() {
            for (t, l) in logits.iter_mut().enumerate() { if t as u32 != first && Some(t as u32) != self.ids[0] { *l = f32::NEG_INFINITY; } }
        }
        if self.call.is_some() { for &e in &self.eos { logits[e as usize] = f32::NEG_INFINITY; } }
        if self.budget > 0 && part == Part::Think && self.think_n >= self.budget && self.queue.is_empty() { self.queue.extend(self.ids[1]); }
        self.queue.pop_front()
    }

    /// Token `t` moved the reply from part `was` to `now`.
    fn took(&mut self, t: u32, was: Part, now: Part, smp: &mut Sampler) {
        if was == Part::Think && now == Part::Think { self.think_n += 1; }
        if was == Part::Think && now == Part::Text && let Some(c) = self.call.take() { self.queue.extend(c); }
        // the forced call's [TOOL_CALLS] opened the reply or ended the reasoning: its name and [ARGS] follow
        if was != Part::Call && now == Part::Call && let Some(c) = self.call.take() { self.queue.extend(c.into_iter().skip(1)); }
        // the model calls by itself
        if now == Part::Call { self.call = None; }
        if now == Part::Call && Some(t) == self.ids[2] && let Some(a) = self.args.take() { smp.limit = Some(a); }
    }
}

/// A grammar (`response_format`) holds for the answer: the first token may open a think block, and then the grammar
/// holds from its end on; any other first token is the grammar's. Decided on the token the sampler takes, not the argmax.
/// `think_open`: the reply starts inside a think block, and the grammar holds from its end on.
fn think_or_grammar(smp: &mut Sampler, tok: &Tokenizer, think_open: bool) {
    if let (Some(c), Some(open), Some(close)) = (smp.limit.as_mut(), tok.token_id(THINK), tok.token_id(THINK_END)) {
        if think_open { c.after_think(close) } else { c.may_think(open, close) }
    }
}

/// Samples up to `n` tokens after `logits`, stepping each through the model, with what `steer` forces; `piece` gets
/// each new piece of text with its part (see `Parts`) and returns false to stop. Returns the tokens and whether the
/// model ended the reply itself (EOS).
fn decode(m: &mut NemoModel, tok: &Tokenizer, smp: &mut Sampler, steer: &mut Steer, mut logits: Vec<f32>, n: usize, stats: Option<&std::sync::Mutex<crate::serve::Stats>>, mut piece: impl FnMut(Part, &str) -> bool) -> (Vec<u32>, bool) {
    let eos = tok.eos_ids();
    let base = smp.temp;
    let (mut parts, mut out) = (Parts::new(tok), vec![]);
    if steer.think_open { (parts.part, parts.first) = (Part::Think, false); }
    think_or_grammar(smp, tok, steer.think_open);
    for i in 0..n {
        if smp.think_temp.is_some() || smp.answer_temp.is_some() { smp.temp = smp.phase_temp(parts.part == Part::Think, base); }
        let next = match steer.next(i, parts.part, &mut logits) {
            Some(t) => { smp.note(t as usize); t }
            None => smp.pick(&logits).unwrap_or_else(|_| crate::ops::argmax(&logits)) as u32,
        };
        if eos.contains(&next) { return (out, true); }
        out.push(next);
        crate::term::decoded(1);
        if let Some(stats) = stats { stats.lock().unwrap().live_tokens += 1; }
        let was = parts.part;
        if !parts.push(tok, next, &mut piece) { return (out, false); }
        steer.took(next, was, parts.part, smp);
        if i + 1 < n { logits = m.step(next); }
    }
    (out, false)
}

fn show(s: &str) -> bool {
    print!("{s}");
    std::io::stdout().flush().is_ok()
}

/// `rustingstrata generate`: raw prompt (no template, BOS in front), sampled with `smp`, prints the continuation.
pub fn generate(g: &Gguf, prompt: &str, n: usize, smp: Sampler) -> Result<()> {
    generate_images(g, prompt, n, smp, &[], None)
}

/// `rustingstrata generate` with optional `--image` inputs encoded through a Pixtral `--mmproj` (on GPU or CPU).
pub fn generate_images(g: &Gguf, prompt: &str, n: usize, mut smp: Sampler, images: &[String], mmproj: Option<&Path>) -> Result<()> {
    gpu_defaults();
    let tok = Tokenizer::from_gguf(g)?;
    let max_ctx = crate::ctx_limit(
        g.get(&format!("{}.context_length", super::ARCH))?.as_u64().context("nemochonk.context_length")? as usize,
    );
    let prompt_text = with_images(prompt, images.len());
    let imgs: Vec<&str> = images.iter().map(String::as_str).collect();
    // Encode images before uploading the 95B text model so the vision encoder gets full GPU headroom on CLI runs.
    let (ids, features) = encode_prompt_images(&tok, &prompt_text, &imgs, mmproj, max_ctx, true, None)?;
    let mut m = NemoModel::for_inference(g)?;
    if std::env::var_os("STRATA_DS_TRACE").is_some() { crate::say!("prompt tokens: {ids:?}"); }
    crate::term::add_prefill_total(ids.len());
    let logits = m.prefill_images(&ids, &features)?;
    // A raw prompt: the text of every part is printed, the marker tokens ([THINK] first, [/THINK], [TOOL_CALLS]) are not.
    let (out, _) = decode(&mut m, &tok, &mut smp, &mut Steer::default(), logits, n.min(max_ctx - ids.len()), None, |_, s| show(s));
    if std::env::var_os("STRATA_DS_TRACE").is_some() { crate::say!("\noutput tokens: {out:?}"); }
    println!();
    Ok(())
}

/// `rustingstrata chat`: the first turn renders the template, later turns add the end of the reply and the next user
/// turn to the cache. Reasoning prints dimmed in brackets; `budget` caps it.
pub fn chat(g: &Gguf, system: Option<String>, n: usize, effort: &str, smp: Sampler, budget: usize) -> Result<()> {
    chat_images(g, system, n, effort, smp, budget, &[], None)
}

/// `rustingstrata chat` with optional `--image` inputs attached to the first user turn.
pub fn chat_images(g: &Gguf, system: Option<String>, n: usize, effort: &str, smp: Sampler, budget: usize, images: &[String], mmproj: Option<&Path>) -> Result<()> {
    gpu_defaults();
    let tok = Tokenizer::from_gguf(g)?;
    let mut m = NemoModel::for_inference(g)?;
    let max_ctx = m.cfg.n_ctx;
    let mut rng = smp.rng;
    let mut pending_images = images;
    let stdin = std::io::stdin();
    loop {
        print!("{}", crate::term::prompt());
        std::io::stdout().flush()?;
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 { break; }
        let line = line.trim_end();
        if line.is_empty() { continue; }
        let turn_images = std::mem::take(&mut pending_images);
        let imgs: Vec<&str> = turn_images.iter().map(String::as_str).collect();
        // First turn: the full template. Later turns: the cache holds everything up to the reply (thinking included),
        // so only the end token and the next user turn go in.
        let text = if m.toks.is_empty() {
            let mut user = Msg::new("user", &with_images(line, turn_images.len()));
            user.images = turn_images.to_vec();
            let msgs: Vec<Msg> = system.iter().map(|s| Msg::new("system", s)).chain([user]).collect();
            render(&msgs, &[], effort)?
        } else {
            format!("{EOS_TEXT}[INST]{line}[/INST]")
        };
        let (ids, features) = encode_prompt_images(&tok, &text, &imgs, mmproj, max_ctx.saturating_sub(m.toks.len()), false, None)?;
        if m.toks.len() + ids.len() >= max_ctx {
            println!("context is full ({max_ctx} tokens); restart the chat");
            break;
        }
        crate::term::add_prefill_total(ids.len());
        let logits = m.prefill_images(&ids, &features)?;
        let left = max_ctx - m.toks.len();
        // A fresh sampler a turn (the penalties count this reply only), the random state going on from the last one.
        let (mut turn, mut last) = (Sampler { rng, ..smp.clone() }, Part::Text);
        decode(&mut m, &tok, &mut turn, &mut Steer::new(&tok, budget), logits, n.min(left), None, |p, s| {
            if p != last {
                let on = crate::term::out();
                print!("{}", match (last, p) {
                    (_, Part::Think) => if on { "\x1b[2m[" } else { "[" },
                    (Part::Think, _) => if on { "]\x1b[0m\n" } else { "]\n" },
                    _ => "\n",
                });
                last = p;
            }
            show(s)
        });
        rng = turn.rng;
        if last == Part::Think { print!("{}", if crate::term::out() { "]\x1b[0m" } else { "]" }); }
        println!();
    }
    Ok(())
}

/// The request's sampling fields over the server's sampler `smp`, and its grammar. As the main engine's server: the
/// random state starts from the request's `seed`, else the server's `seed`, else the clock, so requests without one
/// differ; DRY gets the model's breaker tokens (`name` keys their cache).
fn request_sampler(smp: &Sampler, q: &crate::serve::ChatRequest, tok: &Tokenizer, name: &str, seed: Option<u64>) -> Result<Sampler> {
    let mut smp = smp.clone();
    if let Some(t) = q.temperature { smp.temp = t; }
    if let Some(t) = q.think_temperature { smp.think_temp = Some(t); }
    if let Some(t) = q.answer_temperature { smp.answer_temp = Some(t); }
    if let Some(k) = q.top_k { smp.top_k = k; }
    if let Some(p) = q.top_p { smp.top_p = p; }
    if let Some(p) = q.min_p { smp.min_p = p; }
    if let Some(p) = q.presence_penalty { smp.presence = p; }
    if let Some(f) = q.frequency_penalty { smp.frequency = f; }
    if let Some(r) = q.repeat_penalty { smp.repeat = r; }
    if let Some(n) = q.penalty_last_n { smp.last_n = n; }
    if let Some(d) = q.dry_multiplier { smp.dry_mult = d; }
    if let Some(d) = q.dry_base { smp.dry_base = d; }
    if let Some(d) = q.dry_allowed_length { smp.dry_allowed = d; }
    if smp.dry_mult > 0.0 { smp.dry_breakers = crate::ops::dry_breakers(tok, name); }
    smp.rng = crate::ops::seed(q.seed.or(seed));
    smp.limit = crate::grammar::Constraint::new(q, tok)?;
    Ok(smp)
}

// On rereads the model can spend the whole reply reconsidering a transcription.
// Reserve answer space for short replies too, accounting for both THINK markers.
fn followup_budget(q: &crate::serve::ChatRequest, server: usize, cap: usize, n: usize) -> usize {
    let Some((last, history)) = q.messages.split_last() else { return server };
    if server != 0 || cap == 0 || last.role != "user" || !history.iter().any(|m| !m.images.is_empty()) {
        return server;
    }
    cap.min((n.saturating_sub(2) / 2).max(1))
}

/// A cached sequence slot for `--parallel` serving: its model state, owner, cached image hashes,
/// and last-used logical timestamp.
struct Seq<'a> {
    model: NemoModel<'a>,
    owner: Option<u64>,
    cached_imgs: Vec<u64>,
    used: u64,
}

/// Pick the best idle sequence slot (`None` while taken) for `owner`: prefer the same owner with
/// the largest reusable prompt prefix, else fall back to the least recently used idle slot so
/// other conversations keep their warm caches.
fn pick(idle: &[Option<(Option<u64>, usize, u64)>], owner: u64) -> Option<usize> {
    idle.iter()
        .enumerate()
        .filter_map(|(i, s)| s.map(|(o, reuse, used)| (i, if o == Some(owner) { reuse } else { 0 }, used)))
        .max_by(|a, b| a.1.cmp(&b.1).then(b.2.cmp(&a.2)))
        .map(|(i, ..)| i)
}

/// Single-sequence entry point for `rustingstrata serve` (delegates to `workers` with `count = 1`).
#[allow(clippy::too_many_arguments)]
pub fn serve<'a>(
    g: &'a Gguf,
    tok: &'a Tokenizer,
    name: &'a str,
    smp: Sampler,
    seed: Option<u64>,
    budget: usize,
    think_default: bool,
    mmproj: Option<PathBuf>,
    stats: std::sync::Arc<std::sync::Mutex<crate::serve::Stats>>,
) -> Result<crate::serve::Own<'a>> {
    Ok(workers(g, tok, name, smp, seed, budget, think_default, mmproj, 1, stats)?.pop().unwrap())
}

pub type Worker<'a> = crate::deepseek::chat::Worker<'a>;

/// Event emitted from the continuous-batching engine to a request's HTTP/SSE worker thread.
enum BatchEvent {
    PrefillDone { cached: usize, prefill_s: f64 },
    Pieces { pieces: Vec<(Part, String)> },
    Done { completion: usize, stopped: bool },
    Err(anyhow::Error),
}

struct PendingReq {
    owner: u64,
    ids: Vec<u32>,
    features: Vec<Vec<f32>>,
    hashes: Vec<u64>,
    has_imgs: bool,
    max_tokens: usize,
    smp: Sampler,
    steer: Steer,
    cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
    tx: std::sync::mpsc::Sender<BatchEvent>,
}

struct PrefillJob {
    slot_id: usize,
    owner: u64,
    ids: Vec<u32>,
    features: Vec<Vec<f32>>,
    keep: usize,
    pos: usize,
    feat_pos: usize,
    t0: std::time::Instant,
    max_tokens: usize,
    smp: Sampler,
    steer: Steer,
    cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
    tx: std::sync::mpsc::Sender<BatchEvent>,
}

struct ActiveDecode {
    slot_id: usize,
    pending_tok: u32,
    generated: usize,
    max_tokens: usize,
    base_temp: f32,
    smp: Sampler,
    steer: Steer,
    parts: Parts,
    cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
    tx: std::sync::mpsc::Sender<BatchEvent>,
}

struct QueueState {
    incoming: std::collections::VecDeque<PendingReq>,
    leader: bool,
}

struct EngineState<'a> {
    slots: Vec<Seq<'a>>,
    slot_busy: Vec<bool>,
    prefilling: std::collections::VecDeque<PrefillJob>,
    active: Vec<ActiveDecode>,
}

struct Batcher<'a> {
    queue: std::sync::Mutex<QueueState>,
    cv: std::sync::Condvar,
    engine: std::sync::Mutex<EngineState<'a>>,
    clock: std::sync::atomic::AtomicU64,
    eos: Vec<u32>,
}

impl<'a> Batcher<'a> {
    fn new(slots: Vec<Seq<'a>>, eos: Vec<u32>) -> Self {
        let n = slots.len();
        Self {
            queue: std::sync::Mutex::new(QueueState {
                incoming: std::collections::VecDeque::new(),
                leader: false,
            }),
            cv: std::sync::Condvar::new(),
            engine: std::sync::Mutex::new(EngineState {
                slots,
                slot_busy: vec![false; n],
                prefilling: std::collections::VecDeque::new(),
                active: Vec::new(),
            }),
            clock: std::sync::atomic::AtomicU64::new(0),
            eos,
        }
    }

    fn finish_slot(
        &self,
        eng: &mut EngineState<'a>,
        slot_id: usize,
        reset: bool,
        stats: &std::sync::Mutex<crate::serve::Stats>,
    ) {
        use std::sync::atomic::Ordering::Relaxed;
        if reset {
            eng.slots[slot_id].model.reset();
            eng.slots[slot_id].cached_imgs.clear();
        }
        let n_toks = eng.slots[slot_id].model.toks.len();
        eng.slots[slot_id].used = self.clock.fetch_add(1, Relaxed) + 1;
        eng.slot_busy[slot_id] = false;
        let mut st = stats.lock().unwrap();
        if let Some(slot) = st.slot_list.get_mut(slot_id) {
            slot.is_processing = false;
            slot.n_cache_tokens = n_toks;
            slot.n_ctx_processed = n_toks;
        }
    }

    fn emit_sampled(
        &self,
        tok: &Tokenizer,
        logits: &mut [f32],
        step_idx: usize,
        base_temp: f32,
        smp: &mut Sampler,
        steer: &mut Steer,
        parts: &mut Parts,
        tx: &std::sync::mpsc::Sender<BatchEvent>,
        stats: &std::sync::Mutex<crate::serve::Stats>,
    ) -> Result<Option<u32>, ()> {
        if smp.think_temp.is_some() || smp.answer_temp.is_some() {
            smp.temp = smp.phase_temp(parts.part == Part::Think, base_temp);
        }
        let next = match steer.next(step_idx, parts.part, logits) {
            Some(t) => {
                smp.note(t as usize);
                t
            }
            None => smp
                .pick(logits)
                .unwrap_or_else(|_| crate::ops::argmax(logits)) as u32,
        };
        if self.eos.contains(&next) {
            return Ok(None);
        }
        crate::term::decoded(1);
        stats.lock().unwrap().live_tokens += 1;
        let was = parts.part;
        let mut pieces = Vec::new();
        parts.push(tok, next, &mut |p, s: &str| {
            pieces.push((p, s.to_string()));
            true
        });
        steer.took(next, was, parts.part, smp);
        if tx.send(BatchEvent::Pieces { pieces }).is_err() {
            return Err(());
        }
        Ok(Some(next))
    }

    /// Execute one scheduler tick: admit waiting requests into idle slots, advance one prefill
    /// chunk (if any), and run one batched `step_batch` decode step across all active sequences.
    fn run_one_tick(&self, tok: &Tokenizer, stats: &std::sync::Mutex<crate::serve::Stats>) {
        use std::sync::atomic::Ordering::Relaxed;
        let mut eng = self.engine.lock().unwrap();

        // 1. Admit incoming requests whenever an idle slot is available.
        loop {
            let has_idle = eng.slot_busy.iter().any(|&b| !b);
            if !has_idle {
                break;
            }
            let next_req = self.queue.lock().unwrap().incoming.pop_front();
            let Some(req) = next_req else { break };
            if req.cancel.load(Relaxed) {
                continue;
            }
            let idle: Vec<_> = eng
                .slots
                .iter()
                .zip(&eng.slot_busy)
                .map(|(s, &busy)| {
                    if busy {
                        None
                    } else {
                        let same_imgs = req.hashes.starts_with(&s.cached_imgs)
                            && (!req.has_imgs || req.hashes == s.cached_imgs);
                        let reuse = if same_imgs { s.model.reusable(&req.ids) } else { 0 };
                        Some((s.owner, reuse, s.used))
                    }
                })
                .collect();
            let Some(slot_id) = pick(&idle, req.owner) else {
                self.queue.lock().unwrap().incoming.push_front(req);
                break;
            };
            eng.slot_busy[slot_id] = true;
            let seq = &mut eng.slots[slot_id];
            let same_owner = seq.owner == Some(req.owner);
            let same_imgs = req.hashes.starts_with(&seq.cached_imgs)
                && (!req.has_imgs || req.hashes == seq.cached_imgs);
            let keep = if same_owner && same_imgs && seq.model.reusable(&req.ids) > 0 {
                seq.model.toks.len()
            } else {
                seq.model.reset();
                seq.cached_imgs.clear();
                seq.owner = Some(req.owner);
                0
            };
            let skip_feats = req.ids[..keep].iter().filter(|&&id| id == IMAGE).count();
            seq.cached_imgs = req.hashes;
            let fresh = req.ids.len() - keep;
            crate::term::add_prefill_total(fresh);
            crate::term::add_prefill_cached(keep);
            {
                let mut st = stats.lock().unwrap();
                st.start_prefill(fresh);
                if let Some(slot) = st.slot_list.get_mut(slot_id) {
                    slot.begin(req.owner, fresh);
                    slot.n_cache_tokens = keep;
                }
            }
            eng.prefilling.push_back(PrefillJob {
                slot_id,
                owner: req.owner,
                ids: req.ids,
                features: req.features,
                keep,
                pos: keep,
                feat_pos: skip_feats,
                t0: std::time::Instant::now(),
                max_tokens: req.max_tokens,
                smp: req.smp,
                steer: req.steer,
                cancel: req.cancel,
                tx: req.tx,
            });
        }

        // 2. Advance one prefill job by one chunk (full chunk if idle, nimble 512-tok chunk if
        //    other sequences are actively decoding so streaming latency stays low).
        if let Some(mut job) = eng.prefilling.pop_front() {
            if job.cancel.load(Relaxed) {
                self.finish_slot(&mut eng, job.slot_id, true, stats);
            } else {
                let step_chunk = if eng.active.is_empty() {
                    eng.slots[job.slot_id].model.chunk_size()
                } else {
                    eng.slots[job.slot_id].model.chunk_size().min(512)
                };
                let end = (job.pos + step_chunk).min(job.ids.len());
                let slice = &job.ids[job.pos..end];
                let n_img = slice.iter().filter(|&&id| id == IMAGE).count();
                let feat_slice = &job.features[job.feat_pos..job.feat_pos + n_img];
                let res = eng.slots[job.slot_id].model.prefill_images(slice, feat_slice);
                match res {
                    Err(e) => {
                        let _ = job.tx.send(BatchEvent::Err(e.context(crate::serve::StepFailed)));
                        self.finish_slot(&mut eng, job.slot_id, true, stats);
                    }
                    Ok(mut logits) => {
                        let done_n = end - job.pos;
                        job.pos = end;
                        job.feat_pos += n_img;
                        {
                            let mut st = stats.lock().unwrap();
                            if let Some(slot) = st.slot_list.get_mut(job.slot_id) {
                                slot.advance(done_n);
                                slot.n_cache_tokens = job.pos;
                            }
                        }
                        if job.pos < job.ids.len() {
                            eng.prefilling.push_back(job);
                        } else {
                            let prefill_s = job.t0.elapsed().as_secs_f64();
                            let fresh = job.ids.len() - job.keep;
                            {
                                let mut st = stats.lock().unwrap();
                                st.finish_prefill(fresh, prefill_s);
                                if let Some(slot) = st.slot_list.get_mut(job.slot_id) {
                                    slot.owner = job.owner;
                                    slot.n_cache_tokens = job.ids.len();
                                }
                            }
                            let _ = job.tx.send(BatchEvent::PrefillDone {
                                cached: job.keep,
                                prefill_s,
                            });
                            if job.max_tokens == 0 {
                                let _ = job.tx.send(BatchEvent::Done {
                                    completion: 0,
                                    stopped: false,
                                });
                                self.finish_slot(&mut eng, job.slot_id, false, stats);
                            } else {
                                let base_temp = job.smp.temp;
                                let mut parts = Parts::new(tok);
                                if job.steer.think_open {
                                    (parts.part, parts.first) = (Part::Think, false);
                                }
                                think_or_grammar(&mut job.smp, tok, job.steer.think_open);
                                match self.emit_sampled(
                                    tok,
                                    &mut logits,
                                    0,
                                    base_temp,
                                    &mut job.smp,
                                    &mut job.steer,
                                    &mut parts,
                                    &job.tx,
                                    stats,
                                ) {
                                    Ok(None) => {
                                        let _ = job.tx.send(BatchEvent::Done {
                                            completion: 0,
                                            stopped: true,
                                        });
                                        self.finish_slot(&mut eng, job.slot_id, false, stats);
                                    }
                                    Err(()) => {
                                        self.finish_slot(&mut eng, job.slot_id, false, stats);
                                    }
                                    Ok(Some(first_tok)) => {
                                        if job.max_tokens <= 1 {
                                            let _ = job.tx.send(BatchEvent::Done {
                                                completion: 1,
                                                stopped: false,
                                            });
                                            self.finish_slot(&mut eng, job.slot_id, false, stats);
                                        } else {
                                            eng.active.push(ActiveDecode {
                                                slot_id: job.slot_id,
                                                pending_tok: first_tok,
                                                generated: 1,
                                                max_tokens: job.max_tokens,
                                                base_temp,
                                                smp: job.smp,
                                                steer: job.steer,
                                                parts,
                                                cancel: job.cancel,
                                                tx: job.tx,
                                            });
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 3. Drop any cancelled active decode slots BEFORE stepping.
        let mut i = 0;
        while i < eng.active.len() {
            if eng.active[i].cancel.load(Relaxed) {
                let done = eng.active.swap_remove(i);
                let _ = done.tx.send(BatchEvent::Done {
                    completion: done.generated,
                    stopped: false,
                });
                self.finish_slot(&mut eng, done.slot_id, false, stats);
            } else {
                i += 1;
            }
        }

        // 4. Step ALL active decode sequences TOGETHER in one batched forward pass!
        if !eng.active.is_empty() {
            let active_ids: Vec<usize> = eng.active.iter().map(|a| a.slot_id).collect();
            let toks: Vec<u32> = eng.active.iter().map(|a| a.pending_tok).collect();
            let stepped: Result<Vec<Vec<f32>>> = if active_ids.len() == 1 {
                eng.slots[active_ids[0]].model.try_step(toks[0]).map(|l| vec![l])
            } else {
                // Collect distinct `&mut NemoModel` references for all active slots (each slot_id is unique).
                let mut ptrs: Vec<*mut NemoModel<'a>> = active_ids
                    .iter()
                    .map(|&sid| &mut eng.slots[sid].model as *mut NemoModel<'a>)
                    .collect();
                // SAFETY: every active request owns a distinct `slot_id` (`slot_busy` guarantees uniqueness).
                let mut refs: Vec<&mut NemoModel<'a>> = ptrs
                    .iter_mut()
                    .map(|&mut p| unsafe { &mut *p })
                    .collect();
                NemoModel::step_batch(&mut refs, &toks)
            };
            let mut logits_batch = match stepped {
                Ok(l) => l,
                // The step reset these slots. Their requests fail, the queued and prefilling ones go on.
                Err(e) => {
                    crate::say!("NemoChonk: a decode step of {} requests failed: {e:#}", active_ids.len());
                    for act in std::mem::take(&mut eng.active) {
                        let _ = act.tx.send(BatchEvent::Err(crate::serve::copy_err(&e).context(crate::serve::StepFailed)));
                        self.finish_slot(&mut eng, act.slot_id, true, stats);
                    }
                    return;
                }
            };

            let mut retired: Vec<usize> = Vec::new();
            let mut keep_active = Vec::with_capacity(eng.active.len());
            for (mut act, mut logits) in eng.active.drain(..).zip(logits_batch.drain(..)) {
                let step_idx = act.generated;
                match self.emit_sampled(
                    tok,
                    &mut logits,
                    step_idx,
                    act.base_temp,
                    &mut act.smp,
                    &mut act.steer,
                    &mut act.parts,
                    &act.tx,
                    stats,
                ) {
                    Ok(None) => {
                        let _ = act.tx.send(BatchEvent::Done {
                            completion: act.generated,
                            stopped: true,
                        });
                        retired.push(act.slot_id);
                    }
                    Err(()) => {
                        retired.push(act.slot_id);
                    }
                    Ok(Some(next_tok)) => {
                        act.generated += 1;
                        if act.generated >= act.max_tokens || act.cancel.load(Relaxed) {
                            let _ = act.tx.send(BatchEvent::Done {
                                completion: act.generated,
                                stopped: false,
                            });
                            retired.push(act.slot_id);
                        } else {
                            act.pending_tok = next_tok;
                            keep_active.push(act);
                        }
                    }
                }
            }
            eng.active = keep_active;
            for sid in retired {
                self.finish_slot(&mut eng, sid, false, stats);
            }
        }
    }
}

/// Build the weights once and create `count` concurrent sequence workers for `rustingstrata serve --parallel`.
/// For `count == 1`, runs directly on a single sequence with zero scheduling overhead.
/// For `count > 1`, uses a lock-free leader-follower continuous batcher that coalesces all active
/// decoding sequences into a single batched GPU+CPU `NemoModel::step_batch` forward pass per token!
#[allow(clippy::too_many_arguments)]
pub fn workers<'a>(
    g: &'a Gguf,
    tok: &'a Tokenizer,
    name: &'a str,
    smp: Sampler,
    seed: Option<u64>,
    budget: usize,
    think_default: bool,
    mmproj: Option<PathBuf>,
    count: usize,
    stats: std::sync::Arc<std::sync::Mutex<crate::serve::Stats>>,
) -> Result<Vec<Worker<'a>>> {
    use serde_json::json;
    use std::sync::{Arc, atomic::{AtomicBool, AtomicU64, Ordering::Relaxed}};
    let count = count.max(1);
    gpu_defaults();
    let mut m = NemoModel::for_inference(g)?;
    crate::serve::warm_up(tok, |ids| { m.prefill(ids); m.reset(); })?;
    let max_ctx = m.cfg.n_ctx;
    let fit = if count > 1 { m.fit_slots(count) } else { 1 };
    if fit < count { crate::say!("NemoChonk: --parallel {count} lowered to {fit}, the slots that fit in VRAM"); }
    let count = fit;
    stats.lock().unwrap().slot_list = (0..count)
        .map(|id| crate::serve::SlotSnapshot {
            id,
            n_ctx: max_ctx,
            is_processing: false,
            n_prompt_tokens: 0,
            n_prompt_tokens_processed: 0,
            n_ctx_processed: 0,
            n_cache_tokens: 0,
            owner: 0,
            search_start: 0,
            n_evaluated_tokens: 0,
        })
        .collect();
    let image_cap = std::env::var("STRATA_NEMO_IMAGE_FOLLOWUP_BUDGET")
        .ok()
        .map(|s| s.parse::<usize>())
        .transpose()
        .context("invalid STRATA_NEMO_IMAGE_FOLLOWUP_BUDGET")?
        .unwrap_or(512);

    // Single-slot direct fast path (`--parallel 1`).
    if count == 1 {
        let mut seq = 0u64;
        let mut cached_imgs: Vec<u64> = Vec::new();
        let mut img_cache: std::collections::HashMap<u64, Vec<Vec<f32>>> = std::collections::HashMap::new();
        return Ok(vec![Box::new(move |c: &mut std::net::TcpStream, q: &crate::serve::ChatRequest| {
            let mut smp = request_sampler(&smp, q, tok, name, seed)?;
            let text = render(&q.messages, &q.tools, effort(q.think.or(Some(think_default)), q.reasoning_effort.as_deref()))?;
            seq += 1;
            let imgs: Vec<&str> = q.messages.iter().flat_map(|msg| msg.images.iter().map(String::as_str)).collect();
            let hashes = image_hashes(&imgs);
            let (ids, features) = encode_prompt_images(tok, &text, &imgs, mmproj.as_deref(), max_ctx, false, Some(&mut img_cache))?;
            ensure!(!ids.is_empty(), "cannot encode prompt");
            let n = q.max_tokens.unwrap_or(usize::MAX).min(max_ctx - ids.len());
            let mut steer = Steer::for_request(tok, q, followup_budget(q, budget, image_cap, n))?;
            steer.think_open = continues_thinking(&q.messages);
            let t = std::time::Instant::now();
            let same_imgs = hashes.starts_with(&cached_imgs) && (imgs.is_empty() || hashes == cached_imgs);
            let keep = if same_imgs && m.reusable(&ids) > 0 {
                m.toks.len()
            } else {
                m.reset();
                cached_imgs.clear();
                0
            };
            let skip_feats = ids[..keep].iter().filter(|&&id| id == IMAGE).count();
            cached_imgs = hashes;
            let fresh = ids.len() - keep;
            crate::term::add_prefill_total(fresh);
            crate::term::add_prefill_cached(keep);
            {
                let mut st = stats.lock().unwrap();
                st.start_prefill(fresh);
                if let Some(slot) = st.slot_list.first_mut() {
                    slot.begin(q.owner, fresh);
                    slot.n_cache_tokens = keep;
                }
            }
            if q.stream && !q.head_sent { let _ = write!(c, "{}", crate::serve::sse_head(c)); }
            let logits = crate::serve::alive_prompt(c, q, name, ids.len(), || { crate::term::reused(keep); m.prefill_images(&ids[keep..], &features[skip_feats..]).map_err(|e| e.context(crate::serve::StepFailed)) })?;
            let prefill_s = t.elapsed().as_secs_f64();
            {
                let mut st = stats.lock().unwrap();
                st.finish_prefill(fresh, prefill_s);
                if let Some(slot) = st.slot_list.first_mut() {
                    slot.advance(fresh);
                    slot.n_cache_tokens = ids.len();
                }
            }
            let chunk = |d: serde_json::Value, fin: Option<&str>| json!({"object": "chat.completion.chunk", "model": name, "choices": [{"index": 0, "delta": d, "finish_reason": fin}]});
            let mut hold = crate::chat::Hold::new(false, q.stop.clone());
            let mut alive = std::time::Instant::now();
            let tools = q.tool_calls && !q.tools.is_empty();
            let (mut reasoning, mut bodies) = (String::new(), Vec::<String>::new());
            let before = m.draft_stats().unwrap_or(("MTP", 0, 0));
            let (out, stopped) = decode(&mut m, tok, &mut smp, &mut steer, logits, n, Some(&*stats), |p, s| match p {
                Part::Think => {
                    reasoning += s;
                    if q.stream { write!(c, "data: {}\n\n", chunk(json!({"reasoning_content": s}), None)).is_ok() } else { !crate::serve::gone(c) }
                }
                Part::Call => {
                    if s.is_empty() { bodies.push(String::new()); } else { *bodies.last_mut().unwrap() += s; }
                    if q.stream { crate::serve::held(c, &mut alive) } else { !crate::serve::gone(c) }
                }
                Part::Text => {
                    let t = hold.push(s);
                    (if !q.stream { !crate::serve::gone(c) } else if t.is_empty() { crate::serve::held(c, &mut alive) } else { write!(c, "data: {}\n\n", chunk(json!({"content": t}), None)).is_ok() }) && !hold.stopped
                }
            });
            {
                let mut st = stats.lock().unwrap();
                if let Some(slot) = st.slot_list.first_mut() {
                    slot.is_processing = false;
                    slot.n_cache_tokens = m.toks.len();
                    slot.n_ctx_processed = m.toks.len();
                }
            }
            let (calls, cut) = if tools { reply_calls(&mut bodies, &q.tools, q.parallel_tool_calls, !stopped && !hold.stopped) } else { (None, false) };
            let mut tail = String::new();
            if calls.is_none() && !bodies.is_empty() { tail += hold.push(&bodies.iter().map(|b| format!("{CALLS}{b}")).collect::<String>()); }
            tail += hold.rest();
            let done = if calls.is_some() && !cut { "tool_calls" } else if stopped || hold.stopped { "stop" } else { "length" };
            let calls_json = |calls: &[(String, String)], stream: bool| -> Vec<serde_json::Value> {
                calls.iter().enumerate().map(|(k, (f, a))| {
                    let mut c = json!({"id": format!("call_{seq}_{k}"), "type": "function", "function": {"name": f, "arguments": a}});
                    if stream { c["index"] = k.into(); }
                    c
                }).collect()
            };
            let d = crate::serve::Done { prompt: ids.len(), cached: keep, completion: out.len(), prefill_s, finish: done, drafts: m.draft_stats().map(|(kind, p, a)| (kind, p - before.1, a - before.2)) };
            let timings = d.timings(t);
            let usage = json!({"prompt_tokens": ids.len(), "completion_tokens": out.len(), "total_tokens": ids.len() + out.len(), "prompt_tokens_details": {"cached_tokens": keep}});
            if q.stream {
                if !tail.is_empty() { let _ = write!(c, "data: {}\n\n", chunk(json!({"content": tail}), None)); }
                if let Some(x) = &calls { let _ = write!(c, "data: {}\n\n", chunk(json!({"tool_calls": calls_json(x, true)}), None)); }
                let mut last = chunk(json!({}), Some(done));
                last["usage"] = usage.clone();
                last["timings"] = timings;
                let _ = write!(c, "data: {last}\n\n");
                if q.include_usage { let _ = write!(c, "data: {}\n\n", json!({"object": "chat.completion.chunk", "model": name, "choices": [], "usage": usage})); }
                let _ = write!(c, "data: [DONE]\n\n");
            } else {
                let content = if calls.is_some() { hold.text.trim_end() } else { hold.text.as_str() };
                let mut message = json!({"role": "assistant", "content": if content.is_empty() && calls.is_some() { None } else { Some(content) }});
                if let Some(x) = &calls { message["tool_calls"] = calls_json(x, false).into(); }
                if !reasoning.is_empty() { message["reasoning_content"] = reasoning.into(); }
                let b = json!({"object": "chat.completion", "model": name, "choices": [{"index": 0, "message": message, "finish_reason": done}], "usage": usage, "timings": timings});
                crate::serve::send(c, "200 OK", "application/json", &b.to_string());
            }
            Ok(d)
        }) as Worker<'a>]);
    }

    // Multi-slot continuous-batching path (`--parallel N`, N >= 2).
    let mut slots: Vec<Seq<'a>> = (1..count)
        .map(|_| Seq { model: m.new_slot(), owner: None, cached_imgs: Vec::new(), used: 0 })
        .collect();
    slots.push(Seq { model: m, owner: None, cached_imgs: Vec::new(), used: 0 });
    let batcher = Arc::new(Batcher::new(slots, tok.eos_ids()));
    let seq_counter = Arc::new(AtomicU64::new(0));
    let img_cache = Arc::new(ImageCache::default());

    struct LeaderGuard<'b, 'a>(&'b Batcher<'a>);
    impl Drop for LeaderGuard<'_, '_> {
        fn drop(&mut self) {
            let mut q = self.0.queue.lock().unwrap();
            q.leader = false;
            self.0.cv.notify_all();
        }
    }

    Ok((0..count)
        .map(|_| {
            let smp = smp.clone();
            let mmproj = mmproj.clone();
            let (stats, batcher, seq_counter, img_cache) = (
                stats.clone(),
                batcher.clone(),
                seq_counter.clone(),
                img_cache.clone(),
            );
            Box::new(move |c: &mut std::net::TcpStream, q: &crate::serve::ChatRequest| {
                let smp = request_sampler(&smp, q, tok, name, seed)?;
                let text = render(&q.messages, &q.tools, effort(q.think.or(Some(think_default)), q.reasoning_effort.as_deref()))?;
                let seq_num = seq_counter.fetch_add(1, Relaxed) + 1;
                let imgs: Vec<&str> = q.messages.iter().flat_map(|msg| msg.images.iter().map(String::as_str)).collect();
                let hashes = image_hashes(&imgs);
                let has_imgs = !imgs.is_empty();
                let (ids, features) = img_cache.prompt(tok, &text, &imgs, mmproj.as_deref(), max_ctx)?;
                ensure!(!ids.is_empty(), "cannot encode prompt");
                let prompt_len = ids.len();
                let n = q.max_tokens.unwrap_or(usize::MAX).min(max_ctx - prompt_len);
                let mut steer = Steer::for_request(tok, q, followup_budget(q, budget, image_cap, n))?;
                steer.think_open = continues_thinking(&q.messages);
                let t = std::time::Instant::now();
                if q.stream && !q.head_sent { let _ = write!(c, "{}", crate::serve::sse_head(c)); }

                let cancel = Arc::new(AtomicBool::new(false));
                let (tx, rx) = std::sync::mpsc::channel::<BatchEvent>();
                {
                    let mut qs = batcher.queue.lock().unwrap();
                    qs.incoming.push_back(PendingReq {
                        owner: q.owner,
                        ids,
                        features,
                        hashes,
                        has_imgs,
                        max_tokens: n,
                        smp,
                        steer,
                        cancel: cancel.clone(),
                        tx,
                    });
                    batcher.cv.notify_all();
                }

                let chunk = |d: serde_json::Value, fin: Option<&str>| {
                    json!({"object": "chat.completion.chunk", "model": name, "choices": [{"index": 0, "delta": d, "finish_reason": fin}]})
                };
                let mut hold = crate::chat::Hold::new(false, q.stop.clone());
                let mut alive = std::time::Instant::now();
                let tools = q.tool_calls && !q.tools.is_empty();
                let (mut reasoning, mut bodies) = (String::new(), Vec::<String>::new());
                let mut keep = 0usize;
                let mut prefill_s = 0.0f64;
                let mut completion = 0usize;
                let mut stopped = false;
                let mut finished = false;
                let mut failed: Option<anyhow::Error> = None;

                let mut process = |ev: BatchEvent, c: &mut std::net::TcpStream, alive: &mut std::time::Instant| -> bool {
                    match ev {
                        BatchEvent::PrefillDone { cached, prefill_s: ps } => {
                            keep = cached;
                            prefill_s = ps;
                            false
                        }
                        BatchEvent::Pieces { pieces } => {
                            let mut ok = true;
                            for (p, s) in pieces {
                                match p {
                                    Part::Think => {
                                        reasoning += &s;
                                        if q.stream && write!(c, "data: {}\n\n", chunk(json!({"reasoning_content": s}), None)).is_err() {
                                            ok = false;
                                        }
                                    }
                                    Part::Call => {
                                        if s.is_empty() { bodies.push(String::new()); } else { *bodies.last_mut().unwrap() += &s; }
                                        if q.stream && !crate::serve::held(c, alive) { ok = false; }
                                    }
                                    Part::Text => {
                                        let t_out = hold.push(&s);
                                        if q.stream {
                                            let wrote = if t_out.is_empty() {
                                                crate::serve::held(c, alive)
                                            } else {
                                                write!(c, "data: {}\n\n", chunk(json!({"content": t_out}), None)).is_ok()
                                            };
                                            if !wrote { ok = false; }
                                        }
                                        if hold.stopped { ok = false; }
                                    }
                                }
                                if !ok { break; }
                            }
                            if !ok {
                                cancel.store(true, Relaxed);
                            }
                            false
                        }
                        BatchEvent::Done { completion: comp, stopped: st } => {
                            completion = comp;
                            stopped = st;
                            true
                        }
                        BatchEvent::Err(e) => {
                            failed = Some(e);
                            true
                        }
                    }
                };

                while !finished {
                    loop {
                        match rx.try_recv() {
                            Ok(ev) => finished = process(ev, c, &mut alive),
                            Err(std::sync::mpsc::TryRecvError::Empty) => break,
                            // Cancelled before its first token: the scheduler dropped the request.
                            Err(std::sync::mpsc::TryRecvError::Disconnected) => finished = true,
                        }
                        if finished { break; }
                    }
                    if finished { break; }
                    // Every request looks after its own client, also the one that runs the ticks.
                    if !cancel.load(Relaxed) && (crate::serve::gone(c) || q.stream && !crate::serve::held(c, &mut alive)) {
                        cancel.store(true, Relaxed);
                    }
                    let became_leader = {
                        let mut qs = batcher.queue.lock().unwrap();
                        if !qs.leader {
                            qs.leader = true;
                            true
                        } else {
                            false
                        }
                    };
                    if became_leader {
                        let _guard = LeaderGuard(&batcher);
                        // A tick can hold a whole prompt chunk, which takes long on a slow CPU.
                        crate::serve::alive(c, q.stream, || batcher.run_one_tick(tok, &stats));
                    } else {
                        match rx.recv_timeout(std::time::Duration::from_millis(1)) {
                            Ok(ev) => {
                                if process(ev, c, &mut alive) {
                                    finished = true;
                                }
                            }
                            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
                        }
                    }
                }
                if let Some(e) = failed { return Err(e); }

                let (calls, cut) = if tools { reply_calls(&mut bodies, &q.tools, q.parallel_tool_calls, !stopped && !hold.stopped) } else { (None, false) };
                let mut tail = String::new();
                if calls.is_none() && !bodies.is_empty() {
                    tail += hold.push(&bodies.iter().map(|b| format!("{CALLS}{b}")).collect::<String>());
                }
                tail += hold.rest();
                let done = if calls.is_some() && !cut { "tool_calls" } else if stopped || hold.stopped { "stop" } else { "length" };
                let calls_json = |calls: &[(String, String)], stream: bool| -> Vec<serde_json::Value> {
                    calls.iter().enumerate().map(|(k, (f, a))| {
                        let mut c = json!({"id": format!("call_{seq_num}_{k}"), "type": "function", "function": {"name": f, "arguments": a}});
                        if stream { c["index"] = k.into(); }
                        c
                    }).collect()
                };
                let d = crate::serve::Done { prompt: prompt_len, cached: keep, completion, prefill_s, finish: done, drafts: None };
                let timings = d.timings(t);
                let usage = json!({"prompt_tokens": prompt_len, "completion_tokens": completion, "total_tokens": prompt_len + completion, "prompt_tokens_details": {"cached_tokens": keep}});
                if q.stream {
                    if !tail.is_empty() { let _ = write!(c, "data: {}\n\n", chunk(json!({"content": tail}), None)); }
                    if let Some(x) = &calls { let _ = write!(c, "data: {}\n\n", chunk(json!({"tool_calls": calls_json(x, true)}), None)); }
                    let mut last = chunk(json!({}), Some(done));
                    last["usage"] = usage.clone();
                    last["timings"] = timings;
                    let _ = write!(c, "data: {last}\n\n");
                    if q.include_usage { let _ = write!(c, "data: {}\n\n", json!({"object": "chat.completion.chunk", "model": name, "choices": [], "usage": usage})); }
                    let _ = write!(c, "data: [DONE]\n\n");
                } else {
                    let content = if calls.is_some() { hold.text.trim_end() } else { hold.text.as_str() };
                    let mut message = json!({"role": "assistant", "content": if content.is_empty() && calls.is_some() { None } else { Some(content) }});
                    if let Some(x) = &calls { message["tool_calls"] = calls_json(x, false).into(); }
                    if !reasoning.is_empty() { message["reasoning_content"] = reasoning.into(); }
                    let b = json!({"object": "chat.completion", "model": name, "choices": [{"index": 0, "message": message, "finish_reason": done}], "usage": usage, "timings": timings});
                    crate::serve::send(c, "200 OK", "application/json", &b.to_string());
                }
                Ok(d)
            }) as Worker<'a>
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    // The strings below come from rendering the GGUF's `tokenizer.chat_template` with jinja2
    // (`bos_token` `<s>`, `eos_token` `</s>`).
    #[test]
    fn template_matches_the_gguf() {
        let m = |r: &str, c: &str| Msg::new(r, c);
        let r = |msgs: &[Msg], e: &str| render(msgs, &[], e).unwrap();
        assert_eq!(r(&[m("user", "hi")], "low"),
            "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]hi[/INST]");
        assert_eq!(r(&[m("system", "S"), m("user", "hi")], "low"),
            "<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]hi[/INST]");
        assert_eq!(r(&[m("system", "S"), m("user", "q"), m("assistant", "a"), m("user", "q2")], "low"),
            "<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]q[/INST]a</s>[INST]q2[/INST]");
        for e in ["low", "high", "max"] {
            assert_eq!(r(&[m("user", "hi")], e), format!("<s>[MODEL_SETTINGS]{{\"reasoning_effort\": \"{e}\"}}[/MODEL_SETTINGS][INST]hi[/INST]"));
        }
        // The template raises on any other level (`effort` maps the API's levels first).
        for e in ["medium", "none", "xhigh", ""] {
            assert!(render(&[m("user", "hi")], &[], e).is_err(), "{e:?}");
        }
        // Here the template raises too; `render` follows Mistral's instruct tokenizer (see its doc).
        assert!(r(&[m("user", "a"), m("system", "b")], "low").ends_with("[INST]a[/INST][SYSTEM_PROMPT]b[/SYSTEM_PROMPT]"));
        let mut img = m("user", "a");
        img.images.push("x".into());
        assert_eq!(render(&[img], &[], "low").unwrap(),
            format!("<s>[MODEL_SETTINGS]{{\"reasoning_effort\": \"low\"}}[/MODEL_SETTINGS][INST]{IMAGE_MARK}a[/INST]"));
        let mut trailing = m("user", &format!("describe\n{IMAGE_MARK}"));
        trailing.images.push("x".into());
        assert_eq!(render(&[trailing], &[], "low").unwrap(),
            format!("<s>[MODEL_SETTINGS]{{\"reasoning_effort\": \"low\"}}[/MODEL_SETTINGS][INST]{IMAGE_MARK}describe[/INST]"));
        let mut sys_img = m("system", "s");
        sys_img.images.push("x".into());
        assert!(render(&[sys_img, m("user", "a")], &[], "low").is_err());
    }

    #[test]
    fn effort_levels() {
        assert_eq!(effort(None, None), "high");
        assert_eq!(effort(Some(false), None), "low");
        assert_eq!(effort(Some(true), None), "high");
        assert_eq!(effort(Some(true), Some("max")), "max");
        assert_eq!(effort(Some(false), Some("max")), "low");
        assert_eq!(effort(None, Some("LOW")), "low");
        assert_eq!(effort(Some(true), Some("medium")), "high");
        assert_eq!(effort(None, Some("none")), "low");
        assert_eq!(effort(None, Some("xhigh")), "max");
        assert_eq!(effort(None, Some("0.1")), "low");
        assert_eq!(effort(None, Some("0.5")), "high");
        assert_eq!(effort(None, Some("0.9")), "max");
        assert_eq!(effort(None, Some("foo")), "high");
    }

    /// The full tekken vocabulary: the GGUF of `STRATA_TEST_TEKKEN_GGUF`, else the IQ2_M one in `~/models`; None (and a
    /// line saying the test was skipped) when it is not on this machine.
    fn tekken_full(test: &str) -> Option<Tokenizer> {
        let path = std::env::var_os("STRATA_TEST_TEKKEN_GGUF").map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::PathBuf::from(std::env::var("HOME").unwrap_or_default()).join("models/NemoChonk-Nano-IQ2_M/NemoChonk-Nano-IQ2_M.gguf"));
        if !path.exists() {
            // Past the test harness's capture, so a plain `cargo test` shows it.
            let _ = writeln!(std::io::stderr(), "SKIPPED {test}: needs the full tekken vocabulary, {} not found (set STRATA_TEST_TEKKEN_GGUF to a NemoChonk Nano GGUF)", path.display());
            return None;
        }
        Some(Tokenizer::from_gguf(&Gguf::open(&path).unwrap()).unwrap())
    }

    /// The tokenizer for the tests: `tests/fixtures/tekken-tokenizer.gguf` (`tools/gen_tekken_fixture.py`), the control
    /// tokens at their real ids and the ordinary ones the tests' strings need; `STRATA_TEST_TEKKEN_GGUF` names a full
    /// GGUF to run them with instead.
    pub(super) fn tekken() -> Tokenizer {
        let path = std::env::var_os("STRATA_TEST_TEKKEN_GGUF").map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tekken-tokenizer.gguf"));
        Tokenizer::from_gguf(&Gguf::open(&path).unwrap()).unwrap()
    }

    /// The fixture splits the tests' strings into the same pieces as the full vocabulary (its ordinary ids differ).
    #[test]
    fn fixture_tokenizes_as_the_full_vocabulary() {
        let fix = Tokenizer::from_gguf(&Gguf::open(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tekken-tokenizer.gguf")).unwrap()).unwrap();
        for t in [THINK, THINK_END, "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[MODEL_SETTINGS]"] {
            assert!(fix.token_id(t).is_some_and(|id| id < 1000), "{t}");
        }
        let Some(full) = tekken_full("fixture_tokenizes_as_the_full_vocabulary") else { return };
        let pieces = |tok: &Tokenizer, s: &str| tok.encode(s).unwrap().iter().map(|&t| tok.decode(&[t]).unwrap()).collect::<Vec<_>>();
        let rendered = render(&[Msg::new("system", "S"), Msg::new("user", "q"), Msg::new("assistant", "a"), Msg::new("user", "q2")], &[], "low").unwrap();
        for s in ["[THINK]Der Nutzer fragt: 2+2 😀[/THINK]\nDas ist 4.", "plain answer", "a [THINK]b", " a b c d e f", &rendered] {
            assert_eq!(pieces(&fix, s), pieces(&full, s), "{s:?}");
            assert_eq!(fix.encode(s).unwrap().iter().filter(|&&t| t < 1000).collect::<Vec<_>>(), full.encode(s).unwrap().iter().filter(|&&t| t < 1000).collect::<Vec<_>>());
        }
    }

    /// The parts of a reply's tokens in order, a new entry at each part change.
    fn split(tok: &Tokenizer, text: &str) -> Vec<(Part, String)> {
        let mut got: Vec<(Part, String)> = vec![];
        let mut parts = Parts::new(tok);
        for t in tok.encode(text).unwrap() {
            parts.push(tok, t, &mut |p, s| {
                match got.last_mut() { Some((q, x)) if *q == p && !s.is_empty() => *x += s, _ => got.push((p, s.to_string())) }
                true
            });
        }
        got
    }

    #[test]
    fn reasoning_is_split_from_the_answer() {
        let tok = tekken();
        assert_eq!(split(&tok, "[THINK]Der Nutzer fragt: 2+2 😀[/THINK]\nDas ist 4."), [(Part::Think, "Der Nutzer fragt: 2+2 😀".into()), (Part::Text, "Das ist 4.".into())]);
        assert_eq!(split(&tok, "plain answer"), [(Part::Text, "plain answer".into())]);
        // [THINK] later than the first token is text
        assert_eq!(split(&tok, "a [THINK]b"), [(Part::Text, "a [THINK]b".into())]);
    }

    fn msgs(j: &str) -> Vec<Msg> {
        match serde_json::from_str::<Json>(j).unwrap() { Json::Arr(a) => a.iter().map(|m| Msg::from_json(m).unwrap()).collect(), _ => unreachable!() }
    }
    fn tools(j: &str) -> Vec<Json> {
        match serde_json::from_str::<Json>(j).unwrap() { Json::Arr(a) => a.iter().map(|t| crate::chat::tool_def(t).unwrap()).collect(), _ => unreachable!() }
    }

    /// The prompts of llama-server's `/apply-template` (`--jinja`, the GGUF's template, its Ministral 3 handler) for the
    /// same messages, with the BOS it adds when it tokenizes.
    #[test]
    fn template_matches_llama_cpp() {
        assert_eq!(render(&msgs(r#"[{"role":"user","content":"Hallo, wie geht's?"}]"#), &[], "high").unwrap(),
            r#"<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Hallo, wie geht's?[/INST]"#);
        let m = msgs(r#"[{"role":"system","content":"S"},{"role":"user","content":"q1"},{"role":"assistant","content":"a1","reasoning_content":"r1"},{"role":"user","content":"q2"},{"role":"assistant","content":"a2"},{"role":"user","content":"q3"}]"#);
        assert_eq!(render(&m, &[], "max").unwrap(),
            r#"<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "max"}[/MODEL_SETTINGS][INST]q1[/INST][THINK]r1[/THINK]a1</s>[INST]q2[/INST]a2</s>[INST]q3[/INST]"#);
        let m = msgs(r#"[{"role":"user","content":"Wetter in Berlin?"},{"role":"assistant","content":"","reasoning_content":"need tool","tool_calls":[{"id":"call_0","type":"function","function":{"name":"get_weather","arguments":"{\"city\": \"Berlin\", \"days\": 2}"}}]},{"role":"tool","tool_call_id":"call_0","content":"sonnig, 5 Grad"},{"role":"assistant","content":"Sonnig, 5 Grad."},{"role":"user","content":"und morgen?"}]"#);
        let t = tools(r#"[{"type":"function","function":{"name":"get_weather","description":"Weather <now> & 'later' für Städte","parameters":{"type":"object","properties":{"city":{"type":"string","description":"City"},"days":{"type":"integer","minimum":1,"default":1}},"required":["city"]}}},{"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{}}}}]"#);
        assert_eq!(render(&m, &t, "high").unwrap(), r#"<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "get_weather", "description": "Weather <now> & 'later' für Städte", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City"}, "days": {"type": "integer", "minimum": 1, "default": 1}}, "required": ["city"]}}}, {"type": "function", "function": {"name": "ping", "description": "", "parameters": {"type": "object", "properties": {}}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Wetter in Berlin?[/INST][THINK]need tool[/THINK][TOOL_CALLS]get_weather[ARGS]{"city": "Berlin", "days": 2}</s>[TOOL_RESULTS]sonnig, 5 Grad[/TOOL_RESULTS]Sonnig, 5 Grad.</s>[INST]und morgen?[/INST]"#);
        let m = msgs(r#"[{"role":"user","content":"a"},{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{\"x\":1,\"y\":[1.5,\"z\"]}"}},{"id":"c2","type":"function","function":{"name":"g","arguments":"{}"}}]},{"role":"tool","tool_call_id":"c1","content":"r1"},{"role":"tool","tool_call_id":"c2","content":"r2"}]"#);
        let t = tools(r#"[{"type":"function","function":{"name":"f","description":"F","parameters":{"type":"object","properties":{"x":{"type":"number"}}}}},{"type":"function","function":{"name":"g","description":"G","parameters":{}}}]"#);
        assert_eq!(render(&m, &t, "high").unwrap(), r#"<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "f", "description": "F", "parameters": {"type": "object", "properties": {"x": {"type": "number"}}}}}, {"type": "function", "function": {"name": "g", "description": "G", "parameters": {}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]a[/INST][TOOL_CALLS]f[ARGS]{"x": 1, "y": [1.5, "z"]}[TOOL_CALLS]g[ARGS]{}</s>[TOOL_RESULTS]r1[/TOOL_RESULTS][TOOL_RESULTS]r2[/TOOL_RESULTS]"#);
        // an empty reasoning_content adds no thinking block
        let m = msgs(r#"[{"role":"system","content":"Ä <x> & \"q\""},{"role":"user","content":"hi"},{"role":"assistant","content":"ok","reasoning_content":""},{"role":"user","content":"again"}]"#);
        assert_eq!(render(&m, &[], "high").unwrap(), r#"<s>[SYSTEM_PROMPT]Ä <x> & "q"[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]hi[/INST]ok</s>[INST]again[/INST]"#);
        // an earlier answer with reasoning and no text keeps its thinking block (llama.cpp)
        let m = msgs(r#"[{"role":"user","content":"q"},{"role":"assistant","content":"","reasoning_content":"r"},{"role":"user","content":"q2"}]"#);
        assert!(render(&m, &[], "high").unwrap().ends_with("[INST]q[/INST][THINK]r[/THINK]</s>[INST]q2[/INST]"));
        assert!(render(&msgs(r#"[{"role":"user","content":"q"},{"role":"assistant","content":""},{"role":"user","content":"q2"}]"#), &[], "high").is_err());
        // an assistant message last is continued: its reasoning alone stays open, with text the block is closed
        let m = msgs(r#"[{"role":"user","content":"q"},{"role":"assistant","content":"","reasoning_content":"r"}]"#);
        assert!(render(&m, &[], "high").unwrap().ends_with("[INST]q[/INST][THINK]r") && continues_thinking(&m));
        let m = msgs(r#"[{"role":"user","content":"q"},{"role":"assistant","content":"a","reasoning_content":"r"}]"#);
        assert!(render(&m, &[], "high").unwrap().ends_with("[INST]q[/INST][THINK]r[/THINK]a") && !continues_thinking(&m));
        let m = msgs(r#"[{"role":"user","content":"q"},{"role":"assistant","content":"a"}]"#);
        assert!(render(&m, &[], "high").unwrap().ends_with("[INST]q[/INST][THINK][/THINK]a"));
        // system messages after the first: the leading ones before the settings, a later one where it stands
        let m = msgs(r#"[{"role":"system","content":"A"},{"role":"system","content":"B"},{"role":"user","content":"q"},{"role":"system","content":"C"}]"#);
        assert_eq!(render(&m, &[], "high").unwrap(), r#"<s>[SYSTEM_PROMPT]A[/SYSTEM_PROMPT][SYSTEM_PROMPT]B[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]q[/INST][SYSTEM_PROMPT]C[/SYSTEM_PROMPT]"#);
        // the calls of a Msg built in code
        let mut a = Msg::new("assistant", "");
        a.calls = vec![crate::chat::Call { name: "f".into(), args: serde_json::from_str("{}").unwrap() }];
        assert!(render(&[Msg::new("user", "u"), a], &[], "high").unwrap().ends_with("[INST]u[/INST][TOOL_CALLS]f[ARGS]{}</s>"));
    }

    /// Content given as a list of parts: the template joins their texts without a separator (llama-server
    /// `/apply-template` on the same messages); the prompt's tokens (its `/tokenize` of that prompt with the BOS: 80).
    #[test]
    fn parts_and_count() {
        let body = r#"{"messages":[{"role":"system","content":[{"type":"text","text":"Sei kurz."},{"type":"text","text":" Antworte auf Deutsch."}]},{"role":"user","content":[{"type":"text","text":"Wie spät"},{"type":"text","text":" ist es?"}]}],"tools":[{"type":"function","function":{"name":"clock","description":"Uhrzeit","parameters":{"type":"object","properties":{"tz":{"type":"string"}}}}}]}"#;
        let q = crate::serve::chat_request(body.as_bytes()).unwrap();
        assert_eq!(render(&q.messages, &q.tools, "high").unwrap(), r#"<s>[SYSTEM_PROMPT]Sei kurz. Antworte auf Deutsch.[/SYSTEM_PROMPT][AVAILABLE_TOOLS][{"type": "function", "function": {"name": "clock", "description": "Uhrzeit", "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Wie spät ist es?[/INST]"#);
        let m = msgs(r#"[{"role":"user","content":"a"},{"role":"assistant","content":[{"type":"text","text":"x"},{"type":"text","text":"y"}]},{"role":"user","content":"q"}]"#);
        assert!(render(&m, &[], "high").unwrap().ends_with("[INST]a[/INST]xy</s>[INST]q[/INST]"));
        let tok = tekken();
        assert_eq!(tok.encode(&render(&q.messages, &q.tools, "high").unwrap()).unwrap().len(), 80);
    }

    #[test]
    fn tool_call_parts() {
        let tok = tekken();
        let r = split(&tok, r#"[THINK]need weather[/THINK][TOOL_CALLS]get_weather[ARGS]{"city": "München"}[TOOL_CALLS]ping[ARGS]{}"#);
        assert_eq!(r, [(Part::Think, "need weather".into()), (Part::Call, r#"get_weather[ARGS]{"city": "München"}"#.into()), (Part::Call, "ping[ARGS]{}".into())]);
        let bodies: Vec<String> = r[1..].iter().map(|x| x.1.clone()).collect();
        assert_eq!(parse_calls(&bodies, &[], true), Some(vec![("get_weather".into(), r#"{"city": "München"}"#.into()), ("ping".into(), "{}".into())]));
        // [TOOL_CALLS] also ends the reasoning
        assert_eq!(split(&tok, "[THINK]r[TOOL_CALLS]f[ARGS]{}"), [(Part::Think, "r".into()), (Part::Call, "f[ARGS]{}".into())]);
    }

    #[test]
    fn tool_calls_parse() {
        let b = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let tools = tools(r#"[{"type":"function","function":{"name":"get_weather","parameters":{}}},{"type":"function","function":{"name":"g","parameters":{}}}]"#);
        assert_eq!(parse_calls(&b(&[r#"get_weather[ARGS]{"city": "Berlin"}"#]), &tools, true), Some(vec![("get_weather".into(), r#"{"city": "Berlin"}"#.into())]));
        // a [TOOL_CALLS] inside a string is text: the calls are split at the token, not here
        assert_eq!(parse_calls(&b(&[r#"get_weather[ARGS]{"city": "[TOOL_CALLS]x"} "#, "g[ARGS]{}"]), &tools, true),
            Some(vec![("get_weather".into(), r#"{"city": "[TOOL_CALLS]x"}"#.into()), ("g".into(), "{}".into())]));
        assert_eq!(parse_calls(&b(&["get_weather[ARGS]{}", "g[ARGS]{}"]), &tools, false), Some(vec![("get_weather".into(), "{}".into())]));
        assert_eq!(parse_calls(&b(&[r#"get_weather[ARGS]{"x": "#]), &tools, true), None);
        assert_eq!(parse_calls(&b(&["get_weather[ARGS][1, 2]"]), &tools, true), None);
        assert_eq!(parse_calls(&b(&["unknown[ARGS]{}"]), &tools, true), None);
        assert_eq!(parse_calls(&b(&["[ARGS]{}"]), &tools, true), None);
        assert_eq!(parse_calls(&b(&["get_weather{}"]), &tools, true), None);
        assert_eq!(parse_calls(&[], &tools, true), None);
        // The token limit inside a call drops that call alone; the same text at a stop is the model's own and stays.
        let whole = r#"g[ARGS]{"x": 1}"#;
        for cut in ["", "get_wea", "get_weather[ARGS]", r#"get_weather[ARGS]{"city": "Ber"#] {
            let mut one = b(&[cut]);
            assert_eq!((reply_calls(&mut one, &tools, true, true), one.len()), ((None, true), 0), "{cut:?}");
            let mut two = b(&[whole, cut]);
            assert_eq!(reply_calls(&mut two, &tools, true, true), (Some(vec![("g".into(), r#"{"x": 1}"#.into())]), true), "{cut:?}");
            let mut stop = b(&[whole, cut]);
            assert_eq!((reply_calls(&mut stop, &tools, true, false), stop.len()), ((None, false), 2), "{cut:?}");
        }
        assert!(matches!(reply_calls(&mut b(&[whole]), &tools, true, true), (Some(_), false)), "a call that is whole at the limit stays");
    }

    /// `decode`'s forcing without a model: the "model" prefers `script[i]` at step i (logit 10, the rest 0).
    fn steered(tok: &Tokenizer, steer: &mut Steer, smp: &mut Sampler, script: &[u32]) -> Vec<u32> {
        let mut parts = Parts::new(tok);
        if steer.think_open { (parts.part, parts.first) = (Part::Think, false); }
        let mut out = vec![];
        for (i, &want) in script.iter().enumerate() {
            let mut logits = vec![0f32; tok.vocab_size()];
            logits[want as usize] = 10.0;
            let t = match steer.next(i, parts.part, &mut logits) {
                Some(t) => { smp.note(t as usize); t }
                None => smp.pick(&logits).unwrap() as u32,
            };
            out.push(t);
            let was = parts.part;
            parts.push(tok, t, &mut |_, _| true);
            steer.took(t, was, parts.part, smp);
        }
        out
    }

    #[test]
    fn image_followup_reserves_answer_space() {
        let tok = tekken();
        let mut q = crate::serve::chat_request(br#"{"messages":[{"role":"user","content":"describe"}]}"#).unwrap();
        q.messages[0].images.push("image".into());
        assert_eq!(followup_budget(&q, 0, 512, 650), 0);
        q.messages.push(Msg::new("assistant", "a card"));
        assert_eq!(followup_budget(&q, 0, 512, 650), 0);
        q.messages.push(Msg::new("user", "read it again"));
        assert_eq!(followup_budget(&q, 0, 512, 650), 324);
        assert_eq!(followup_budget(&q, 0, 512, 4096), 512);
        assert_eq!(followup_budget(&q, 0, 0, 650), 0);
        assert_eq!(followup_budget(&q, 900, 512, 4096), 900);
        let default = followup_budget(&q, 0, 512, 10);
        let mut st = Steer::for_request(&tok, &q, default).unwrap();
        let mut script = vec![tok.encode(" a").unwrap()[0]; 10];
        script[0] = tok.token_id(THINK).unwrap();
        let out = steered(&tok, &mut st, &mut Sampler::greedy(), &script);
        assert_eq!(out[5], tok.token_id(THINK_END).unwrap());
        assert_eq!(out[6..], script[6..]);
        for requested in [0, 12] {
            q.thinking_budget = Some(requested);
            assert_eq!(Steer::for_request(&tok, &q, default).unwrap().budget, requested);
        }
        q.messages[0].images.clear();
        assert_eq!(followup_budget(&q, 0, 512, 650), 0);
    }

    #[test]
    fn budget_and_tool_choice() {
        let tok = tekken();
        let id = |t: &str| tok.token_id(t).unwrap();
        let (think, end, calls, args, eos) = (id(THINK), id(THINK_END), id(CALLS), id(ARGS), 2);
        let words = tok.encode(" a b c d e f").unwrap();
        // the budget: three reasoning tokens, then [/THINK] forced and the answer goes on
        let script: Vec<u32> = [think].into_iter().chain(words.iter().copied()).collect();
        let out = steered(&tok, &mut Steer::new(&tok, 3), &mut Sampler::greedy(), &script);
        assert_eq!(out[..5], [think, words[0], words[1], words[2], end]);
        assert_eq!(out[5..], script[5..]);
        let req = |extra: &str| crate::serve::chat_request(format!(r#"{{"messages":[{{"role":"user","content":"x"}}],"tools":[{{"type":"function","function":{{"name":"get_weather","parameters":{{"type":"object","properties":{{"city":{{"type":"string"}}}},"required":["city"]}}}}}},{{"type":"function","function":{{"name":"ping","parameters":{{}}}}}}]{extra}}}"#).as_bytes()).unwrap();
        // a named function: after the think block its call starts, EOS held off before
        let q = req(r#","tool_choice":{"type":"function","function":{"name":"get_weather"}}"#);
        let mut smp = Sampler::greedy();
        let mut st = Steer::for_request(&tok, &q, 0).unwrap();
        let script: Vec<u32> = [think, words[0], eos, end].into_iter().chain(std::iter::repeat_n(words[1], 8)).collect();
        let out = steered(&tok, &mut st, &mut smp, &script);
        let name = tok.encode("get_weather").unwrap();
        assert_eq!(out[..2], [think, words[0]]);
        assert_ne!(out[2], eos, "EOS before the forced call");
        let at = out.iter().position(|&t| t == calls).expect("a call");
        assert_eq!(out[at + 1..at + 1 + name.len()], name[..]);
        assert_eq!(out[at + 1 + name.len()], args);
        // the arguments follow the function's schema: the grammar is in place, and a word is not a JSON object
        assert!(smp.limit.is_some());
        let mut st = Steer::for_request(&tok, &q, 0).unwrap();
        let mut smp = Sampler::greedy();
        let script: Vec<u32> = [words[0]].into_iter().chain(std::iter::repeat_n(words[1], 3 + name.len())).collect();
        let out = steered(&tok, &mut st, &mut smp, &script);
        assert_eq!(out[0], calls, "no think block: the call starts at once");
        assert_ne!(*out.last().unwrap(), words[1], "the grammar refuses a word as arguments");
        assert!(tok.decode(&out[1 + name.len() + 1..]).unwrap().trim_start().starts_with("{"));
        // "required": [TOOL_CALLS] forced, the name is the model's
        let q = req(r#","tool_choice":"required""#);
        let out = steered(&tok, &mut Steer::for_request(&tok, &q, 0).unwrap(), &mut Sampler::greedy(), &[words[0], words[1]]);
        assert_eq!(out, [calls, words[1]]);
        // "none": the model cannot start a call; "auto": it may
        let q = req(r#","tool_choice":"none""#);
        assert_ne!(steered(&tok, &mut Steer::for_request(&tok, &q, 0).unwrap(), &mut Sampler::greedy(), &[calls])[0], calls);
        let q = req("");
        assert_eq!(steered(&tok, &mut Steer::for_request(&tok, &q, 0).unwrap(), &mut Sampler::greedy(), &[calls])[0], calls);
        // a sampler that does not take the argmax at step 0 (here a penalty on [THINK]) still starts the forced call,
        // and the reply does not run on with EOS banned
        let q = req(r#","tool_choice":{"type":"function","function":{"name":"get_weather"}}"#);
        let mut smp = Sampler::greedy();
        (smp.presence, smp.hist) = (20.0, vec![think as usize]);
        let script: Vec<u32> = [think].into_iter().chain(std::iter::repeat_n(words[1], 3 + name.len())).collect();
        let out = steered(&tok, &mut Steer::for_request(&tok, &q, 0).unwrap(), &mut smp, &script);
        assert_eq!(out[0], calls, "the sampler's pick at step 0 is the call");
        assert_eq!(out[1..1 + name.len()], name[..]);
        assert_eq!(out[1 + name.len()], args);
        // [TOOL_CALLS] right in the reasoning, without [/THINK]: the named call's name and [ARGS] still follow
        let mut smp = Sampler::greedy();
        let script: Vec<u32> = [think, words[0], calls].into_iter().chain(std::iter::repeat_n(words[1], 3 + name.len())).collect();
        let out = steered(&tok, &mut Steer::for_request(&tok, &q, 0).unwrap(), &mut smp, &script);
        assert_eq!(out[..3], [think, words[0], calls]);
        assert_eq!(out[3..3 + name.len()], name[..]);
        assert_eq!(out[3 + name.len()], args);
        assert!(smp.limit.is_some(), "the arguments' grammar is in place");
        assert_ne!(*out.last().unwrap(), words[1], "the grammar refuses a word as arguments");
        // a continued reasoning: no call before the think block ends
        let mut st = Steer::for_request(&tok, &q, 0).unwrap();
        st.think_open = true;
        let out = steered(&tok, &mut st, &mut Sampler::greedy(), &[words[0], words[1]]);
        assert_eq!(out, [words[0], words[1]]);
        // a name outside the tools is an error
        assert!(Steer::for_request(&tok, &req(r#","tool_choice":{"type":"function","function":{"name":"nope"}}"#), 0).is_err());
    }

    /// A grammar is decided on the first token the sampler takes, not on the argmax: a penalty on the argmax makes
    /// them differ.
    #[test]
    fn grammar_follows_the_sampled_first_token() {
        let tok = tekken();
        let think = tok.token_id(THINK).unwrap();
        let word = tok.encode(" a b c d e f").unwrap()[0];
        let q = crate::serve::chat_request(br#"{"messages":[{"role":"user","content":"x"}],"response_format":{"type":"json_object"}}"#).unwrap();
        let mut logits = vec![0f32; tok.vocab_size()];
        // argmax [THINK], penalised: the sampler takes another token, and the grammar holds for it and from then on
        (logits[think as usize], logits[word as usize]) = (10.0, 5.0);
        let mut smp = request_sampler(&Sampler::greedy(), &q, &tok, "nemochonk", None).unwrap();
        (smp.presence, smp.hist) = (20.0, vec![think as usize]);
        think_or_grammar(&mut smp, &tok, false);
        let t = smp.pick(&logits).unwrap() as u32;
        assert!(t != think && t != word, "the grammar refuses a word as the start of a JSON object");
        assert!(tok.decode(&[t]).unwrap().trim_start().starts_with('{'));
        let c = smp.limit.as_ref().unwrap();
        assert!(!c.waiting() && !c.allows(think));
        // argmax a word, penalised: the sampler takes [THINK], and the grammar waits for [/THINK]
        (logits[think as usize], logits[word as usize]) = (9.0, 10.0);
        let mut smp = request_sampler(&Sampler::greedy(), &q, &tok, "nemochonk", None).unwrap();
        (smp.presence, smp.hist) = (20.0, vec![word as usize]);
        think_or_grammar(&mut smp, &tok, false);
        assert_eq!(smp.pick(&logits).unwrap() as u32, think);
        let c = smp.limit.as_ref().unwrap();
        assert!(c.waiting() && c.allows(word));
    }

    /// As the main engine's server: DRY gets the breaker tokens, and the random state starts from the request's seed,
    /// else the server's, else the clock.
    #[test]
    fn request_sampler_as_the_main_engine() {
        let tok = tekken();
        let req = |extra: &str| crate::serve::chat_request(format!(r#"{{"messages":[{{"role":"user","content":"x"}}]{extra}}}"#).as_bytes()).unwrap();
        let smp = request_sampler(&Sampler::greedy(), &req(r#","dry_multiplier":0.8"#), &tok, "nemochonk-test", None).unwrap();
        let nl = tok.encode("\n").unwrap();
        assert_eq!(smp.dry_breakers.len(), tok.vocab_size());
        assert!(smp.dry_breakers[nl[0] as usize] && !smp.dry_breakers[tok.encode(" a").unwrap()[0] as usize]);
        assert!(request_sampler(&Sampler::greedy(), &req(""), &tok, "nemochonk-test", None).unwrap().dry_breakers.is_empty());
        let rng = |extra: &str, seed: Option<u64>| request_sampler(&Sampler::greedy(), &req(extra), &tok, "nemochonk-test", seed).unwrap().rng;
        assert_ne!(rng("", None), rng("", None), "two requests without a seed draw the same");
        assert_eq!(rng("", Some(5)), rng("", Some(5)));
        assert_eq!(rng(r#","seed":7"#, Some(5)), crate::ops::seed(Some(7)));
    }

    /// The prompt of the GGUF's template tokenizes to what llama.cpp gives (ids from `llama-tokenize --ids`, one BOS
    /// from the `<s>` of the template). Needs the full vocabulary: skipped without it.
    #[test]
    fn rendered_prompt_tokenizes_with_one_bos() {
        let Some(tok) = tekken_full("rendered_prompt_tokenizes_with_one_bos") else { return };
        let text = render(&[Msg::new("system", "You are helpful."), Msg::new("user", "Hi")], &[], "low").unwrap();
        assert_eq!(tok.encode(&text).unwrap(), [1, 17, 8683, 1907, 30469, 1046, 18, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 2358, 23665, 37, 3, 25415, 4]);
    }

    #[test]
    fn pick_prefers_same_owner_prefix_then_lru() {
        // Longest reusable prefix for same owner wins.
        assert_eq!(pick(&[Some((Some(7), 20, 5)), Some((Some(7), 30, 1)), None], 7), Some(1));
        // Another owner's cached prefix is ignored; LRU idle slot is chosen instead.
        assert_eq!(pick(&[Some((Some(7), 50, 5)), Some((Some(8), 100, 1))], 9), Some(1));
        // Zero reuse falls back to least-recently-used slot (timestamp 0 unused beats 3 and 5).
        assert_eq!(pick(&[Some((Some(7), 0, 5)), Some((None, 0, 0)), Some((Some(7), 0, 3))], 7), Some(1));
        // All slots busy -> None.
        assert_eq!(pick(&[None, None], 7), None);
    }
}
