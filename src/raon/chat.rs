//! KRAFTON Raon-1 mini on the shared engine: its template and tool calls, and its drafts.
use crate::engine::kv::{Kv, Parts, Sequence};
use super::{ARCH, forward::RaonModel};
use crate::{chat::{Json, Msg}, engine::{self, Arch, Calls, Drafted, Drafts, Opts, Rows, Turn, dflash::{Drafter, Target}}, gguf::Gguf, ops::Sampler, tokenizer::Tokenizer};

const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";
const THINK_OPEN: &str = "<think>\n";
const THINK_EMPTY: &str = "<think></think>\n\n";
const THINK_END: &str = "</think>";
const CALL_TAG: &str = "<tool_call>";

#[derive(Default)]
pub struct Raon;

/// The model with its drafter; without one, the drafts are what followed the same tokens earlier in the text.
pub struct Seq<'a> { m: RaonModel<'a>, dflash: Option<Drafter>, suffix: (usize, usize) }

impl Target for RaonModel<'_> {
    fn embed_tok(&self, tok: u32, out: &mut [f32]) { Self::embed_tok(self, tok, out) }
    fn lm_head_rows(&self, xs: &[&[f32]]) -> Vec<f32> { Self::lm_head_rows(self, xs) }
    fn take_feats(&mut self) -> Vec<Vec<f32>> { self.take_pending_feats() }
    fn verify(&mut self, id: u32, draft: &[u32], eos: &[u32]) -> (Vec<u32>, Vec<f32>) { self.verify_greedy(id, draft, eos) }
}

/// What the drafter remembers goes back with the model.
impl Sequence for Seq<'_> {
    fn kv(&self) -> &Kv { &self.m.kv }
    fn kv_mut(&mut self) -> &mut Kv { &mut self.m.kv }
    fn holds(&mut self, p: &mut Parts) { self.m.holds(p); if let Some(d) = &mut self.dflash { d.holds(p); } }
    fn moved(&mut self) { self.m.moved(); }
}

impl engine::slots::Forks for Seq<'_> {
    fn fork(&self) -> Self { Seq { m: self.m.fork(), dflash: None, suffix: (0, 0) } }
    fn before_forks(&mut self, n: usize) {
        if self.dflash.take().is_some() { crate::say!("note: --parallel {} turns the DFlash drafts of raon1 off", n + 1); }
    }
}

impl engine::Model for Seq<'_> {
    engine::sequence!(self, forks);
    fn ctx(&self) -> usize { self.m.cfg.n_ctx }
    fn dims(&self) -> (usize, usize) { (self.m.cfg.n_vocab, self.m.cfg.n_embd) }
    fn chunk(&self) -> usize { engine::chunk(Raon::CHUNK) }
    fn prefill(&mut self, ids: &[u32], _: Rows) -> anyhow::Result<Vec<f32>> {
        let l = self.m.prefill(ids);
        if let Some(d) = &mut self.dflash { d.follow(&mut self.m); }
        Ok(l)
    }
    fn step(&mut self, id: u32) -> anyhow::Result<Vec<f32>> { Ok(self.m.step(id)) }
    fn draft(&mut self, id: u32, room: usize, eos: &[u32], smp: &mut Sampler) -> anyhow::Result<Option<Drafted>> {
        if !smp.is_greedy() { return Ok(None); }
        if let Some(d) = &mut self.dflash { return Ok(d.draft(&mut self.m, id, room, eos)); }
        let (draft, order) = crate::ngram::suffix_draft_with_order(&self.m.kv.toks, id, room.min(3), eos);
        if draft.len() < 2 || order < 3 { return Ok(None); }
        let (toks, logits) = self.m.verify_greedy(id, &draft, eos);
        self.suffix.0 += draft.len();
        self.suffix.1 += toks.len();
        Ok(Some(Drafted { toks, logits: Some(logits) }))
    }
    fn drafts(&self) -> Drafts {
        Some(match &self.dflash { Some(d) => ("DFlash", d.drafts.0, d.drafts.1), None => ("speculative ngram", self.suffix.0, self.suffix.1) })
    }
    fn set_effort(&mut self, effort: Option<&str>, think: bool) {
        self.m.set_effort(effort, think);
        if self.m.kv.toks.is_empty() { self.clear(); }
    }
    fn experts(&self) -> Option<(usize, usize, usize)> { Some((self.m.cfg.n_layer, self.m.cfg.n_expert, 0)) }
    fn describe(&self) -> String { format!("raon1: {} layers, {} experts ({} used)", self.m.cfg.n_layer, self.m.cfg.n_expert, self.m.cfg.n_used) }
}

impl Arch for Raon {
    fn efforts(&self, g: &Gguf) -> Vec<String> { 
        // The GGUF's steering levels, with RaonConfig's default when it names none.
        let mut v = crate::engine::levels("none");
        if g.meta.contains_key("raon1.reasoning_effort.alpha") {
            let named: Vec<String> = g.meta.get("raon1.reasoning_effort.names").and_then(|v| v.as_arr()).into_iter().flatten().filter_map(|v| v.as_str().map(str::to_string)).collect();
            for l in if named.is_empty() { crate::engine::levels("low medium high") } else { named } { if !v.contains(&l) { v.push(l); } }
        } else { v.push("high".into()); }
        v
    }
    type Model<'a> = Seq<'a>;
    const NAMES: &'static [&'static str] = &[ARCH];
    const CHUNK: usize = 256;
    fn call_tag(&self) -> &'static str { CALL_TAG }
    fn load<'a>(g: &'a Gguf, _: &'a Tokenizer, o: &Opts) -> anyhow::Result<Seq<'a>> {
        engine::use_gpu();
        let dflash = o.draft_model.as_deref().map(|p| Drafter::open(p, 2048)).transpose()?;
        let mut m = RaonModel::new(g)?;
        if let Some(d) = &dflash { m.set_capture_layers(d.layers()); }
        Ok(Seq { m, dflash, suffix: (0, 0) })
    }
    fn render(&self, t: &Turn) -> anyhow::Result<String> { Ok(render(t.msgs, t.tools, t.think, t.preserve)) }
    fn calls(&self, text: &str, _: &[Json]) -> Option<(String, Calls)> { parse_calls(text) }
}

/// Render messages + optional tools using KRAFTON Raon-1 mini's ChatML SFT template.
pub fn render(msgs: &[Msg], tools: &[Json], think: bool, preserve: Option<bool>) -> String {
    let truncate_history = preserve.map(|p| !p).unwrap_or(false);
    let mut s = String::new();
    let has_tools = !tools.is_empty();
    let first_sys = msgs.first().is_some_and(|m| m.role == "system");

    if has_tools {
        s += &format!("{IM_START}system\n# Tools\n\nYou have access to the following functions:\n\n<tools>");
        for t in tools {
            s += "\n";
            s += &t.dump();
        }
        s += "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n\
              <tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n\
              <parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n\
              </parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n\
              - Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n\
              - Required parameters MUST be specified\n\
              - You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n\
              - If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n\
              </IMPORTANT>";
        if first_sys {
            let c = msgs[0].content.trim();
            if !c.is_empty() {
                s += "\n\n";
                s += c;
            }
        }
        s += &format!("{IM_END}\n");
    } else if first_sys {
        s += &format!("{IM_START}system\n{}{IM_END}\n", msgs[0].content.trim());
    }

    let mut last_query_idx = msgs.len().saturating_sub(1);
    for (i, m) in msgs.iter().enumerate().rev() {
        if m.role == "user" {
            let c = m.content.trim();
            if !(c.starts_with("<tool_response>") && c.ends_with("</tool_response>")) {
                last_query_idx = i;
                break;
            }
        }
    }

    for (i, m) in msgs.iter().enumerate() {
        let content = m.content.trim();
        match m.role.as_str() {
            "system" => {
                if i > 0 {
                    s += &format!("{IM_START}system\n{content}{IM_END}\n");
                }
            }
            "user" => {
                s += &format!("{IM_START}user\n{content}{IM_END}\n");
            }
            "assistant" => {
                let (reasoning, body) = if let Some(r) = &m.reasoning {
                    (r.as_str(), content)
                } else if content.starts_with("<think>") && content.contains(THINK_END) {
                    let (a, b) = content.split_once(THINK_END).unwrap();
                    (a[7..].trim_matches('\n'), b.trim_start_matches('\n'))
                } else {
                    ("", content)
                };
                s += &format!("{IM_START}assistant\n");
                let keep_r = !truncate_history || i > last_query_idx;
                if keep_r && !reasoning.trim().is_empty() {
                    s += &format!("<think>\n{}\n</think>\n\n", reasoning.trim());
                } else {
                    s += THINK_EMPTY;
                }
                s += body;
                for (ci, c) in m.calls.iter().enumerate() {
                    if ci == 0 {
                        if !body.trim().is_empty() { s += "\n\n"; }
                    } else {
                        s += "\n";
                    }
                    s += &format!("<tool_call>\n<function={}>\n", c.name);
                    if let Json::Obj(args) = &c.args {
                        for (k, v) in args {
                            let val = v.as_str().map_or_else(|| v.dump(), str::to_string);
                            s += &format!("<parameter={k}>\n{val}\n</parameter>\n");
                        }
                    }
                    s += "</function>\n</tool_call>";
                }
                s += &format!("{IM_END}\n");
            }
            "tool" => {
                let prev_tool = i > 0 && msgs[i - 1].role == "tool";
                let next_tool = msgs.get(i + 1).is_some_and(|x| x.role == "tool");
                if !prev_tool { s += &format!("{IM_START}user"); }
                s += &format!("\n<tool_response>\n{content}\n</tool_response>");
                if !next_tool { s += &format!("{IM_END}\n"); }
            }
            _ => {}
        }
    }

    s += &format!("{IM_START}assistant\n");
    s += if think { THINK_OPEN } else { THINK_EMPTY };
    s
}

/// Parse `<tool_call><function=name><parameter=k>v</parameter></function></tool_call>` blocks.
pub fn parse_calls(text: &str) -> Option<(String, Vec<(String, String)>)> {
    crate::chat::parse_after_think(text, "<think>", THINK_END, |from| {
        let start = from + text[from..].find(CALL_TAG)?;
        let mut rest = &text[start..];
        let mut calls = Vec::new();
        let mut valid_start = None;
        let mut valid_end = start;
        while !rest.trim_start().is_empty() {
            let trimmed = rest.trim_start();
            let block_start = text.len() - trimmed.len();
            let after_open = trimmed.strip_prefix(CALL_TAG)?;
            let (inner, tail) = after_open.split_once("</tool_call>")?;
            let block_end = text.len() - tail.len();
            rest = tail;
            let Some(after_fn) = inner.trim_start().strip_prefix("<function=") else { continue; };
            let Some((name, fn_rest)) = after_fn.split_once('>') else { continue; };
            let name = name.trim();
            if !crate::chat::valid_tool_name(name) { continue; }
            let Some((body, fn_tail)) = fn_rest.split_once("</function>") else { continue; };
            if !fn_tail.trim().is_empty() { continue; }
            let mut args = serde_json::Map::new();
            let mut p_rest = body;
            let mut ok = true;
            while !p_rest.trim_start().is_empty() {
                let Some(after_p) = p_rest.trim_start().strip_prefix("<parameter=") else { ok = false; break; };
                let Some((k, vrest)) = after_p.split_once('>') else { ok = false; break; };
                let k = k.trim();
                if k.is_empty() { ok = false; break; }
                let Some((val, next_p)) = vrest.split_once("</parameter>") else { ok = false; break; };
                let val = val.trim();
                args.insert(k.to_string(), serde_json::from_str(val).unwrap_or_else(|_| val.into()));
                p_rest = next_p;
            }
            if !ok { continue; }
            valid_start.get_or_insert(block_start);
            valid_end = block_end;
            calls.push((name.to_string(), serde_json::Value::Object(args).to_string()));
        }
        valid_start.map(|vs| (vs, valid_end, (text[from..start].trim().to_string(), calls)))
    })
}

#[test]
fn template_and_calls() {
    let user = [Msg::new("user", "hi")];
    assert_eq!(render(&user, &[], false, None), "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think></think>\n\n");
    assert_eq!(render(&user, &[], true, None), "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n");
    let reply = "<think>\nplan\n</think>\n\nok\n\n<tool_call>\n<function=get>\n<parameter=city>\nSeoul\n</parameter>\n<parameter=n>\n3\n</parameter>\n</function>\n</tool_call>";
    assert_eq!(parse_calls(reply), Some(("ok".into(), vec![("get".into(), r#"{"city":"Seoul","n":3}"#.into())])));
    // One malformed tool_call block must not discard valid sibling blocks.
    let mixed = "<tool_call>malformed</tool_call>\n<tool_call>\n<function=ping>\n</function>\n</tool_call>";
    assert_eq!(parse_calls(mixed), Some(("".into(), vec![("ping".into(), "{}".into())])));
    // Multi-turn history with think=true preserves reasoning block properly.
    let hist = [Msg::new("user", "hi"), Msg::new("assistant", "<think>\nplan\n</think>\n\nhello"), Msg::new("user", "next")];
    let rendered = render(&hist, &[], true, Some(false));
    assert!(rendered.contains("<|im_start|>assistant\n<think></think>\n\nhello<|im_end|>\n"));
}
