//! NemoChonk Nano on the shared engine: its template and effort levels, `[TOOL_CALLS]name[ARGS]{..}` calls and Pixtral images.
use super::forward::{IMAGE, NemoModel};
use crate::{chat::{IMAGE_MARK, Json, Msg}, engine::{self, Arch, Calls, Drafted, Drafts, ImageTokens, Marks, Opts, Part, Reply, Rows, Sink, Turn}, gguf::Gguf, ops::Sampler, tokenizer::Tokenizer};
use anyhow::{Context, Result, bail, ensure};

#[derive(Default)]
pub struct NemoChonk;

impl engine::Model for NemoModel<'_> {
    engine::sequence!(self, forks);
    fn ctx(&self) -> usize { self.cfg.n_ctx }
    fn dims(&self) -> (usize, usize) { (self.cfg.n_vocab, super::forward::N_EMBD) }
    fn prefill(&mut self, ids: &[u32], rows: Rows) -> Result<Vec<f32>> {
        let r = self.prefill_images(ids, rows.list());
        if r.is_err() { self.reset(); }
        r
    }
    /// With `--mtp`, drafts and checks inside: most steps return what an earlier one computed.
    fn step(&mut self, id: u32) -> Result<Vec<f32>> { self.try_step(id) }
    const BANS: bool = true;
    fn draft(&mut self, id: u32, room: usize, eos: &[u32], smp: &mut Sampler) -> Result<Option<Drafted>> {
        let r = if let Some(mut h) = self.heads.take() {
            let r = h.draft(self, id, room, eos, smp);
            self.heads = Some(h);
            r
        } else {
            let Some(mut n) = self.ngrams.take() else { return Ok(None) };
            let r = n.draft(self, id, room, eos, smp);
            self.ngrams = Some(n);
            r
        };
        if r.is_err() { self.reset(); }
        r
    }
    fn drafts(&self) -> Drafts {
        let mtp = self.heads.as_ref().map(|h| ("MTP", h.drafts.0, h.drafts.1));
        mtp.or_else(|| self.ngrams.as_ref().map(|n| ("n-gram", n.drafts.0, n.drafts.1)))
    }
    fn chunk(&self) -> usize { self.chunk_size() }
    fn step_batch(slots: &mut [&mut Self], asks: &[engine::Ask]) -> Result<Vec<engine::Next>> {
        let ids: Vec<u32> = asks.iter().map(|a| a.id).collect();
        Ok(Self::step_batch(slots, &ids)?.into_iter().map(engine::Next::Logits).collect())
    }
    fn describe(&self) -> String { format!("nemochonk: {} layers, {} experts ({} used)", self.cfg.n_layer, self.cfg.n_expert, self.cfg.n_used) }
}

impl Arch for NemoChonk {
    fn efforts(&self, _g: &Gguf) -> Vec<String> { crate::engine::levels("low high max") }
    type Model<'a> = NemoModel<'a>;
    const NAMES: &'static [&'static str] = &[super::ARCH];
    const CHUNK: usize = super::CHUNK;
    const RAW_BOS: bool = true;
    fn load<'a>(g: &'a Gguf, tok: &'a Tokenizer, o: &Opts) -> Result<NemoModel<'a>> {
        engine::use_gpu();
        let mut m = NemoModel::for_inference(g)?;
        if g.moe.nemo_drafts == 0 { m.ngrams = engine::draft::Ngrams::new(&o.ngram, m.cfg.n_vocab, tok)?; }
        Ok(m)
    }
    fn render(&self, t: &Turn) -> Result<String> { render(t.msgs, t.tools, effort(Some(t.think), t.effort)) }
    fn body_calls(&self, bodies: &[String], tools: &[Json]) -> Option<Calls> { parse_calls(bodies, tools) }
    fn reply(&self, tok: &Tokenizer, open: bool) -> Box<dyn Reply> { Box::new(Parts::new(tok, open)) }
    fn opens_think(&self, _: &str, msgs: &[Msg]) -> bool { continues_thinking(msgs) }
    fn marks(&self, tok: &Tokenizer) -> Marks {
        let id = |t| tok.token_id(t);
        Marks { open: id(THINK), close: id(THINK_END).into_iter().collect(), call: id(CALLS), args: id(ARGS), ..Default::default() }
    }
    fn image_tokens(&self, tok: &Tokenizer) -> Option<Result<ImageTokens>> {
        Some(tok.token_id(IMG_END).with_context(|| format!("tokenizer has no {IMG_END}")).map(|t| ImageTokens { before: None, soft: IMAGE, after: Some(t) }))
    }
    fn projector(kind: crate::vision::ProjectorKind) -> bool { kind == crate::vision::ProjectorKind::Pixtral }
    fn budget(&self, q: &crate::serve::ChatRequest, server: usize, n: usize) -> usize { followup_budget(q, server, n) }
}

pub(crate) const THINK: &str = "[THINK]";
pub(crate) const THINK_END: &str = "[/THINK]";
const EOS_TEXT: &str = "</s>";
pub(crate) const CALLS: &str = "[TOOL_CALLS]";
pub(crate) const ARGS: &str = "[ARGS]";
const IMG_END: &str = "[IMG_END]";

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
/// its arguments are not a JSON object.
pub fn parse_calls(bodies: &[String], tools: &[Json]) -> Option<Vec<(String, String)>> {
    let known = |n: &str| tools.is_empty() || tools.iter().any(|t| t.get("function").get("name").as_str() == Some(n));
    let calls: Option<Vec<_>> = bodies.iter().map(|b| {
        let (name, args) = b.split_once(ARGS)?;
        let (name, args) = (name.trim(), args.trim());
        (known(name) && serde_json::from_str::<serde_json::Value>(args).is_ok_and(|v| v.is_object())).then(|| (name.to_string(), args.to_string()))
    }).collect();
    calls.filter(|c| !c.is_empty())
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

/// The prompt ends inside a thinking block: the last message is the assistant's, with reasoning and no text or calls
/// (llama.cpp's reasoning continuation).
pub fn continues_thinking(msgs: &[Msg]) -> bool {
    msgs.last().is_some_and(|m| m.role == "assistant" && m.calls.is_empty() && m.reasoning.as_deref().is_some_and(|r| !r.is_empty()) && msg_text(m).is_empty())
}

fn settings(effort: &str) -> String { format!("[MODEL_SETTINGS]{{\"reasoning_effort\": \"{effort}\"}}[/MODEL_SETTINGS]") }

/// Splits reply tokens into parts and text pieces, as llama.cpp's Ministral 3 parser: `[THINK]` as the first token
/// opens the reasoning, `[/THINK]` closes it, each `[TOOL_CALLS]` token starts a call (an empty piece of the call part;
/// the call's text follows). Other markers are text. The text of each part is decoded as a whole, so a piece never
/// ends inside a character. The whitespace right after `[/THINK]` is dropped.
struct Parts { marks: [Option<u32>; 3], part: Part, buf: Vec<u32>, shown: usize, first: bool, lead: bool }

impl Parts {
    fn new(tok: &Tokenizer, open: bool) -> Self {
        Parts { marks: [THINK, THINK_END, CALLS].map(|t| tok.token_id(t)), part: if open { Part::Think } else { Part::Text }, buf: vec![], shown: 0, first: !open, lead: false }
    }
}

impl Reply for Parts {
    fn part(&self) -> Part { self.part }

    fn push(&mut self, tok: &Tokenizer, t: u32, piece: &mut Sink) -> bool {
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

/// Most tokens of reasoning about an image that was already answered on, when nothing else sets a limit.
const FOLLOWUP_BUDGET: usize = 512;

// On rereads the model can spend the whole reply reconsidering a transcription.
// Reserve answer space for short replies too, accounting for both THINK markers.
fn followup_budget(q: &crate::serve::ChatRequest, server: usize, n: usize) -> usize {
    let Some((last, history)) = q.messages.split_last() else { return server };
    if server != 0 || last.role != "user" || !history.iter().any(|m| !m.images.is_empty()) {
        return server;
    }
    FOLLOWUP_BUDGET.min((n.saturating_sub(2) / 2).max(1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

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
        let mut parts = Parts::new(tok, false);
        for t in tok.encode(text).unwrap() {
            parts.push(tok, t, &mut |p, s: &str| {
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
        assert_eq!(parse_calls(&bodies, &[]), Some(vec![("get_weather".into(), r#"{"city": "München"}"#.into()), ("ping".into(), "{}".into())]));
        // [TOOL_CALLS] also ends the reasoning
        assert_eq!(split(&tok, "[THINK]r[TOOL_CALLS]f[ARGS]{}"), [(Part::Think, "r".into()), (Part::Call, "f[ARGS]{}".into())]);
    }

    #[test]
    fn tool_calls_parse() {
        let b = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let tools = tools(r#"[{"type":"function","function":{"name":"get_weather","parameters":{}}},{"type":"function","function":{"name":"g","parameters":{}}}]"#);
        assert_eq!(parse_calls(&b(&[r#"get_weather[ARGS]{"city": "Berlin"}"#]), &tools), Some(vec![("get_weather".into(), r#"{"city": "Berlin"}"#.into())]));
        // a [TOOL_CALLS] inside a string is text: the calls are split at the token, not here
        assert_eq!(parse_calls(&b(&[r#"get_weather[ARGS]{"city": "[TOOL_CALLS]x"} "#, "g[ARGS]{}"]), &tools),
            Some(vec![("get_weather".into(), r#"{"city": "[TOOL_CALLS]x"}"#.into()), ("g".into(), "{}".into())]));
        assert_eq!(parse_calls(&b(&[r#"get_weather[ARGS]{"x": "#]), &tools), None);
        assert_eq!(parse_calls(&b(&["get_weather[ARGS][1, 2]"]), &tools), None);
        assert_eq!(parse_calls(&b(&["unknown[ARGS]{}"]), &tools), None);
        assert_eq!(parse_calls(&b(&["[ARGS]{}"]), &tools), None);
        assert_eq!(parse_calls(&b(&["get_weather{}"]), &tools), None);
        assert_eq!(parse_calls(&[], &tools), None);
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
    fn image_followup_reserves_answer_space() {
        let mut q = crate::serve::chat_request(br#"{"messages":[{"role":"user","content":"describe"}]}"#).unwrap();
        q.messages[0].images.push("image".into());
        assert_eq!(followup_budget(&q, 0, 650), 0);
        q.messages.push(Msg::new("assistant", "a card"));
        assert_eq!(followup_budget(&q, 0, 650), 0);
        q.messages.push(Msg::new("user", "read it again"));
        assert_eq!(followup_budget(&q, 0, 650), 324);
        assert_eq!(followup_budget(&q, 0, 4096), 512);
        assert_eq!(followup_budget(&q, 900, 4096), 900);
        q.messages[0].images.clear();
        assert_eq!(followup_budget(&q, 0, 650), 0);
    }
}
