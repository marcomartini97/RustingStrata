//! Inkling 2 on the shared engine. A reply is a list of blocks, each `<|message_model|>`, a content token, the body and
//! `<|end_message|>`; the model writes the block headers itself, so the prompt has no generation prefix.
use super::forward::{Checkpoint, Inkling2Model};
use crate::{chat::{IMAGE_MARK, Json, Msg}, engine::{self, Arch, Calls, Drafted, Drafts, ImageTokens, Marks, Opts, Part, Place, Reply, Rows, Sink, Turn}, gguf::Gguf, ops::Sampler, serve::DraftModel, tokenizer::Tokenizer};
use anyhow::{Context, bail};

#[derive(Default)]
pub struct Inkling2;

/// The model with its state at the end of the last prompt, to which a regenerated or edited reply goes back.
pub struct Seq<'a> { pub m: Inkling2Model<'a>, turn: Option<(Checkpoint, Vec<f32>)> }

impl engine::Model for Seq<'_> {
    fn toks(&self) -> &[u32] { &self.m.toks }
    fn ctx(&self) -> usize { self.m.max_ctx }
    fn dims(&self) -> (usize, usize) { (self.m.cfg.n_vocab, self.m.cfg.n_embd) }
    fn chunk(&self) -> usize { engine::chunk(Inkling2::CHUNK) }
    fn reset(&mut self) { self.m.reset(); self.turn = None; }
    fn prefill(&mut self, ids: &[u32], rows: Rows) -> anyhow::Result<Vec<f32>> { Ok(self.m.prefill_embds(&rows.seq(ids))) }
    fn step(&mut self, id: u32) -> anyhow::Result<Vec<f32>> { Ok(self.m.step(id)) }
    fn reusable(&self, ids: &[u32]) -> usize {
        let t = &self.m.toks;
        if t.len() < ids.len() && ids.starts_with(t) { return t.len(); }
        self.turn.as_ref().filter(|(c, _)| ids.starts_with(&c.toks)).map_or(0, |(c, _)| c.toks.len())
    }
    fn resume(&mut self, ids: &[u32]) -> (usize, Option<Vec<f32>>) {
        let n = self.reusable(ids);
        if n == 0 { self.reset(); }
        if n == 0 || n == self.m.toks.len() && n < ids.len() && ids.starts_with(&self.m.toks) { return (n, None); }
        let (c, l) = self.turn.as_ref().unwrap();
        self.m.restore(c);
        (n, (n == ids.len()).then(|| l.clone()))
    }
    fn mark(&mut self, at: engine::Mark) -> anyhow::Result<()> {
        if let engine::Mark::End(l) = at { self.turn = Some((self.m.checkpoint(), l.to_vec())); }
        Ok(())
    }
    fn draft(&mut self, id: u32, room: usize, eos: &[u32], smp: &mut Sampler) -> anyhow::Result<Option<Drafted>> {
        Ok(self.m.has_spec().then(|| Drafted { toks: self.m.spec_step(id, room, eos, smp), logits: None }))
    }
    fn drafts(&self) -> Drafts {
        let model = if self.m.dspark.is_some() { DraftModel::Dspark } else { DraftModel::None };
        Some((crate::serve::draft_kind(model, crate::serve::ngram_enabled(self.m.ngram.as_ref())), self.m.drafts.0, self.m.drafts.1))
    }
    fn experts(&self) -> Option<(usize, usize, usize)> { Some((self.m.cfg.n_layer, self.m.cfg.n_expert, self.m.slab_layers())) }
    fn describe(&self) -> String {
        let c = &self.m.cfg;
        format!("inkling2: {} layers ({} layer runs a token), {} experts ({} used)", c.n_layer, c.n_slot(), c.n_expert, c.n_used)
    }
}

impl Arch for Inkling2 {
    fn efforts(&self, _g: &Gguf) -> Vec<String> { crate::engine::levels("none minimal low medium high xhigh") }
    type Model<'a> = Seq<'a>;
    const NAMES: &'static [&'static str] = &[super::ARCH, super::ARCH_RUNS];
    const CHUNK: usize = 2048;
    fn load<'a>(g: &'a Gguf, tok: &'a Tokenizer, o: &Opts) -> anyhow::Result<Seq<'a>> {
        // With several GPUs the plain weights stay on GPU 0, where the device decode state lives.
        engine::place(Place { share: Some("0.6,0.9"), plain_first: true, ..Default::default() });
        // Before the model, so its weights count in the VRAM budget.
        let dspark = o.draft_model.as_deref().map(super::dspark::DsparkDrafter::open).transpose()?;
        let mut m = Inkling2Model::new_with_ctx(g, o.ctx)?;
        m.dspark = dspark;
        // DSpark drafts 3 unless --spec-draft-n-max says otherwise (16 is its default): a `--spec-type` alone must not
        // lengthen them, 8-row verifies cost a bandwidth-bound iGPU more than the extra drafts return (#154).
        m.spec_draft_max = if o.ngram.draft_max != 16 { o.ngram.draft_max } else { 3 };
        if o.ngram.is_enabled() {
            let mut cfg = o.ngram.clone();
            cfg.n_vocab = m.cfg.n_vocab;
            m.ngram = Some(crate::ngram::NgramDrafter::new(cfg, Some(tok))?);
        }
        Ok(Seq { m, turn: None })
    }
    fn render(&self, t: &Turn) -> anyhow::Result<String> {
        Ok(render_with_effort(t.msgs, t.tools, &parse_effort(t.effort, t.think_set.then_some(t.think), t.think)?))
    }
    fn raw_image(&self) -> String { format!("{USER}{IMAGE}{IMAGE_MARK}{END}") }
    fn body_calls(&self, bodies: &[String], _: &[Json]) -> Option<Calls> {
        let c: Calls = bodies.iter().filter_map(|b| parse_call(b)).collect();
        (!c.is_empty()).then_some(c)
    }
    fn reply(&self, tok: &Tokenizer, _: bool) -> Box<dyn Reply> {
        let id = |t| tok.token_id(t);
        Box::new(Blocks { model: id(MODEL), end: id(END), kinds: [(id(TEXT), Part::Text), (id(THINKING), Part::Think), (id(INVOKE), Part::Call)],
            part: Some(Part::Text), pieces: Default::default() })
    }
    fn opens_think(&self, _: &str, _: &[Msg]) -> bool { false }
    fn marks(&self, tok: &Tokenizer) -> Marks { Marks { close: tok.encode(&format!("{END}{MODEL}{TEXT}")).unwrap_or_default(), ..Default::default() } }
    fn image_tokens(&self, tok: &Tokenizer) -> Option<anyhow::Result<ImageTokens>> {
        Some(tok.token_id(IMAGE_PAD).with_context(|| format!("tokenizer has no {IMAGE_PAD}")).map(|t| ImageTokens { before: None, soft: t, after: None }))
    }
    fn projector(kind: crate::vision::ProjectorKind) -> bool { kind == crate::vision::ProjectorKind::Inkling2V }
}

/// Splits the blocks of a reply. `part` is None inside a block header (the tool name of a call); text outside a block is answer.
struct Blocks { model: Option<u32>, end: Option<u32>, kinds: [(Option<u32>, Part); 3], part: Option<Part>, pieces: engine::Pieces }

impl Reply for Blocks {
    fn part(&self) -> Part { self.part.unwrap_or(Part::Text) }
    fn push(&mut self, tok: &Tokenizer, t: u32, out: &mut Sink) -> bool {
        let to = if Some(t) == self.model { Some(None) } else if Some(t) == self.end { Some(Some(Part::Text)) } else {
            self.kinds.iter().find(|k| k.0 == Some(t)).map(|k| Some(k.1))
        };
        if let Some(p) = to {
            (self.part, self.pieces) = (p, Default::default());
            return p != Some(Part::Call) || out(Part::Call, "");
        }
        let Some(p) = self.part else { return true };
        let s = self.pieces.push(&tok.decode_piece(t));
        s.is_empty() || out(p, s)
    }
}

const USER: &str = "<|message_user|>";
const MODEL: &str = "<|message_model|>";
const SYSTEM: &str = "<|message_system|>";
const TOOL: &str = "<|message_tool|>";
const TEXT: &str = "<|content_text|>";
const IMAGE: &str = "<|content_image|>";
const IMAGE_PAD: &str = "<|unused_200054|>";
const THINKING: &str = "<|content_thinking|>";
const INVOKE: &str = "<|content_invoke_tool_json|>";
const END: &str = "<|end_message|>";
/// Ends an assistant turn. The model stops on it, so a later prompt adds it after the kept reply.
const DONE: &str = "<|content_model_end_sampling|>";

/// The template's `tojson(sort_keys=true, separators=(",", ":"))`.
// ponytail: also sorts the keys inside a tool call's argument values (the template sorts only the top level).
fn compact(j: &Json) -> String {
    serde_json::from_str::<serde_json::Value>(&j.dump()).map_or_else(|_| j.dump(), |v| v.to_string())
}

/// Map an effort level string or float (`none|minimal|low|medium|high|xhigh|max` or `0.0..=0.99`)
/// and optional `think` boolean to the GGUF template's effort string (`"0"`, `"0.1"`, `"0.2"`, `"0.7"`, `"0.9"`, `"0.99"`).
pub fn parse_effort(effort: Option<&str>, think: Option<bool>, default_think: bool) -> anyhow::Result<String> {
    if think == Some(false) && effort.is_none() {
        return Ok("0".into());
    }
    let Some(raw) = effort.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(if think.unwrap_or(default_think) { "0.9".into() } else { "0".into() });
    };
    let num: f32 = match raw {
        "none" => 0.0,
        "minimal" => 0.1,
        "low" => 0.2,
        "medium" => 0.7,
        "high" => 0.9,
        "xhigh" | "max" => 0.99,
        other => other.parse::<f32>().map_err(|_| anyhow::anyhow!("Unknown reasoning_effort: {other}"))?,
    };
    if !(0.0..=0.99).contains(&num) {
        bail!("reasoning_effort must be in [0.0, 0.99]");
    }
    Ok(if num == 0.0 { "0".into() } else { format!("{num}") })
}

/// The GGUF's chat template. `think` picks the effort line: 0.9 (the template's default, "high") or 0 ("none").
pub fn render(msgs: &[Msg], tools: &[Json], think: bool) -> String {
    render_with_effort(msgs, tools, if think { "0.9" } else { "0" })
}

/// The GGUF's chat template with an explicit validated `Thinking effort level: <effort>` string.
pub fn render_with_effort(msgs: &[Msg], tools: &[Json], effort_level: &str) -> String {
    let mut s = String::new();
    if !tools.is_empty() {
        let specs: Vec<String> = tools.iter().map(|t| {
            let f = t.get("function");
            format!(r#"{{"description":{},"name":{},"parameters":{},"type":"function"}}"#, compact(f.get("description")), compact(f.get("name")), compact(f.get("parameters")))
        }).collect();
        s += &format!("{SYSTEM}tool_declare<|content_xml|>[{}]{END}", specs.join(","));
    }
    // The effort line goes before the first message that is not a system message.
    let effort = format!("{SYSTEM}{TEXT}Thinking effort level: {effort_level}{END}");
    let mut effort_done = false;
    let mut called = vec![].into_iter();
    for m in msgs {
        if !effort_done && m.role != "system" {
            s += &effort;
            effort_done = true;
        }
        match m.role.as_str() {
            "assistant" => {
                let reasoning = m.reasoning.as_deref().filter(|r| !r.is_empty());
                if let Some(r) = reasoning { s += &format!("{MODEL}{THINKING}{r}{END}"); }
                if !m.content.is_empty() || (m.calls.is_empty() && reasoning.is_none()) { s += &format!("{MODEL}{TEXT}{}{END}", m.content); }
                for c in &m.calls {
                    s += &format!("{MODEL}{}{INVOKE}{{\"name\":{},\"args\":{}}}{END}", c.name, compact(&Json::Str(c.name.clone())), compact(&c.args));
                }
                s += DONE;
                called = m.calls.iter().map(|c| c.name.as_str()).collect::<Vec<_>>().into_iter();
            }
            "tool" => {
                let prefix = format!("{TOOL}{}", called.next().unwrap_or(""));
                render_user_or_tool(&mut s, &prefix, &m.content, m.images.len());
            }
            "system" => s += &format!("{SYSTEM}{TEXT}{}{END}", m.content),
            _ => render_user_or_tool(&mut s, USER, &m.content, m.images.len()),
        }
    }
    if !effort_done { s += &effort; }
    s
}

/// Render a user or tool message, splitting any image marks (`chat::IMAGE_MARK`) or `m.images` into
/// `<|message_user|><|content_image|>..<|end_message|>` blocks per the GGUF Jinja template.
fn render_user_or_tool(s: &mut String, rtok: &str, content: &str, n_images: usize) {
    if content.contains(IMAGE_MARK) {
        let parts: Vec<&str> = content.split(IMAGE_MARK).collect();
        for (i, part) in parts.iter().enumerate() {
            if i > 0 { *s += &format!("{rtok}{IMAGE}{IMAGE_MARK}{END}"); }
            if !part.is_empty() || (parts.len() == 1 && n_images == 0) {
                *s += &format!("{rtok}{TEXT}{part}{END}");
            }
        }
    } else {
        for _ in 0..n_images {
            *s += &format!("{rtok}{IMAGE}{IMAGE_MARK}{END}");
        }
        if !content.is_empty() || n_images == 0 {
            *s += &format!("{rtok}{TEXT}{content}{END}");
        }
    }
}

/// Name and JSON arguments of a call block body, `{"name":..,"args":{..}}`.
pub fn parse_call(body: &str) -> Option<(String, String)> {
    let v: serde_json::Value = serde_json::from_str(body.trim()).ok()?;
    Some((v["name"].as_str()?.to_string(), v.get("args").map_or("{}".into(), |a| a.to_string())))
}

#[test]
fn template_and_calls() {
    use crate::chat::Call;
    assert_eq!(render(&[Msg::new("system", "be brief"), Msg::new("user", "hi")], &[], true),
        "<|message_system|><|content_text|>be brief<|end_message|>\
         <|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>\
         <|message_user|><|content_text|>hi<|end_message|>");
    let obj = |v: &str| -> Json { serde_json::from_str(v).unwrap() };
    let tool = obj(r#"{"type":"function","function":{"name":"get","description":"weather","parameters":{"type":"object","properties":{}}}}"#);
    let mut call = Msg::new("assistant", "");
    call.reasoning = Some("plan".into());
    call.calls = vec![Call { name: "get".into(), args: obj(r#"{"n":3,"city":"Kyiv"}"#) }];
    assert_eq!(render(&[Msg::new("user", "hi"), call, Msg::new("tool", "sun")], &[tool], false),
        "<|message_system|>tool_declare<|content_xml|>[{\"description\":\"weather\",\"name\":\"get\",\"parameters\":{\"properties\":{},\"type\":\"object\"},\"type\":\"function\"}]<|end_message|>\
         <|message_system|><|content_text|>Thinking effort level: 0<|end_message|>\
         <|message_user|><|content_text|>hi<|end_message|>\
         <|message_model|><|content_thinking|>plan<|end_message|>\
         <|message_model|>get<|content_invoke_tool_json|>{\"name\":\"get\",\"args\":{\"city\":\"Kyiv\",\"n\":3}}<|end_message|><|content_model_end_sampling|>\
         <|message_tool|>get<|content_text|>sun<|end_message|>");
    assert_eq!(parse_call(r#"{"name":"get","args":{"city":"Kyiv","n":3}}"#), Some(("get".into(), r#"{"city":"Kyiv","n":3}"#.into())));
    for (inp, want) in [
        (Some("none"), "0"),
        (Some("minimal"), "0.1"),
        (Some("low"), "0.2"),
        (Some("medium"), "0.7"),
        (Some("high"), "0.9"),
        (Some("xhigh"), "0.99"),
        (Some("max"), "0.99"),
        (Some("0.45"), "0.45"),
        (Some("0"), "0"),
        (None, "0.9"),
    ] {
        assert_eq!(parse_effort(inp, None, true).unwrap(), want);
    }
    assert_eq!(parse_effort(None, Some(false), true).unwrap(), "0");
    assert!(parse_effort(Some("1.0"), None, true).is_err());
    assert!(parse_effort(Some("-0.1"), None, true).is_err());
    assert!(parse_effort(Some("turbo"), None, true).is_err());
    assert_eq!(
        render_with_effort(&[Msg::new("user", "hi")], &[], "0.7"),
        "<|message_system|><|content_text|>Thinking effort level: 0.7<|end_message|><|message_user|><|content_text|>hi<|end_message|>"
    );
}
