//! Kolibri 1.1 on the shared engine: its template and tool calls.
use super::{ARCH, forward::KolibriModel};
use crate::{text::{chat::{Json, Msg}, tokenizer::Tokenizer}, engine::{self, Arch, Calls, Opts, Rows, Turn}, files::gguf::Gguf};

const END: &str = "<|im_end|>\n";
const THINK_END: &str = "</think>";
const CALL: &str = "<tool_call>";
const CALL_END: &str = "</tool_call>";

#[derive(Default)]
pub struct Kolibri;

impl engine::Model for KolibriModel<'_> {
    engine::basics!("kolibri1", 1024);
    fn prefill(&mut self, ids: &[u32], _: Rows) -> anyhow::Result<Vec<f32>> { Ok(Self::prefill(self, ids)) }
    fn step(&mut self, id: u32) -> anyhow::Result<Vec<f32>> { Ok(Self::step(self, id)) }
}

impl Arch for Kolibri {
    fn efforts(&self, _g: &Gguf) -> Vec<String> { crate::engine::levels("none low medium high") }
    type Model<'a> = KolibriModel<'a>;
    const NAMES: &'static [&'static str] = &[ARCH];
    fn call_tag(&self) -> &'static str { CALL }
    fn load<'a>(g: &'a Gguf, _: &'a Tokenizer, _: &Opts) -> anyhow::Result<KolibriModel<'a>> { engine::use_gpu(); KolibriModel::new(g) }
    fn render(&self, t: &Turn) -> anyhow::Result<String> {
        Ok(render(t.msgs, t.tools, effort(Some(t.think), t.effort), t.preserve.unwrap_or(false)))
    }
    fn calls(&self, text: &str, _: &[Json]) -> Option<(String, Calls)> { parse_calls(text) }
}

/// The template's reasoning effort: `reasoning_effort` when given, else "none" when thinking is switched off, else high.
pub fn effort(think: Option<bool>, effort: Option<&str>) -> &str {
    effort.unwrap_or(if think == Some(false) { "none" } else { "high" })
}

/// The GGUF's chat template with `add_generation_prompt`. `effort` is its `reasoning_effort` ("none" disables
/// thinking); `preserve` is its `preserve_thinking`.
pub fn render(msgs: &[Msg], tools: &[Json], effort: &str, preserve: bool) -> String {
    let sentence = match effort {
        "none" => "Reasoning is disabled. Proceed straight to answering according to the user's instructions.",
        "minimal" | "low" => "Reasoning effort is set to low. Think briefly through only the essential steps in the user's language, then proceed directly to the answer.",
        "medium" => "Reasoning effort is set to medium. Think through the task methodically in the user's language, check key assumptions, and provide a well-supported answer.",
        _ => "Reasoning effort is set to high. Think carefully through the task in the user's language, validate key assumptions, consider plausible alternatives, and prioritize correctness and clarity.",
    };
    let mut s = String::from("<|im_start|>system\n");
    if let Some(m) = msgs.first().filter(|m| m.role == "system") { s += &format!("{}\n\n", m.content); }
    s += &format!("# Reasoning effort\n\n{sentence}");
    if !tools.is_empty() {
        s += "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>";
        for t in tools { s += &format!("\n{}", t.dump()); }
        s += "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>";
    }
    s += END;
    // Replies after the last real user turn keep their thinking.
    let last_query = msgs.iter().rposition(|m| m.role == "user" && !(m.content.starts_with("<tool_response>") && m.content.ends_with("</tool_response>"))).unwrap_or(msgs.len().saturating_sub(1));
    for (i, m) in msgs.iter().enumerate() {
        match m.role.as_str() {
            "system" if i == 0 => {}
            "assistant" => {
                let (mut content, mut reasoning) = (m.content.as_str(), m.reasoning.as_deref());
                if reasoning.is_none() && let Some((r, c)) = content.rsplit_once(THINK_END) {
                    reasoning = Some(r.trim_end_matches('\n').rsplit("<think>").next().unwrap_or(""));
                    content = c;
                }
                s += "<|im_start|>assistant\n";
                if i > last_query || preserve {
                    s += &format!("<think>\n{}\n</think>\n\n", reasoning.filter(|r| !r.trim().is_empty()).map_or("", |r| r.trim_matches('\n')));
                }
                let content = content.trim_start_matches('\n');
                s += content;
                for (k, c) in m.calls.iter().enumerate() {
                    if k > 0 || !content.is_empty() { s += "\n"; }
                    s += &format!("{CALL}\n{{\"name\": \"{}\", \"arguments\": {}}}\n{CALL_END}", c.name, c.args.dump());
                }
                s += END;
            }
            "tool" => {
                // Consecutive tool messages share one user turn.
                if i == 0 || msgs[i - 1].role != "tool" { s += "<|im_start|>user"; }
                s += &format!("\n<tool_response>\n{}\n</tool_response>", m.content);
                if msgs.get(i + 1).is_none_or(|x| x.role != "tool") { s += END; }
            }
            role => s += &format!("<|im_start|>{role}\n{}{END}", m.content),
        }
    }
    s += "<|im_start|>assistant\n";
    if effort == "none" { s += "<think>\n\n</think>\n\n"; }
    s
}

/// The tool calls of a reply: the text before the first call and (name, JSON arguments) per call. The thinking part
/// is skipped, so a tag inside it is not a call.
pub fn parse_calls(text: &str) -> Option<(String, Vec<(String, String)>)> {
    crate::text::chat::parse_after_think(text, "<think>", THINK_END, |from| {
        let start = from + text[from..].find(CALL)?;
        let mut rest = &text[start..];
        let mut calls = vec![];
        let mut end = start;
        loop {
            rest = rest.trim_start();
            if rest.is_empty() { break; }
            let after_open = rest.strip_prefix(CALL)?;
            let mut de = serde_json::Deserializer::from_str(after_open).into_iter::<serde_json::Value>();
            let v = de.next()?.ok()?;
            let after_close = after_open[de.byte_offset()..].trim_start().strip_prefix(CALL_END)?;
            let name = v.get("name")?.as_str()?.trim();
            if name.is_empty() { return None; }
            let args = match v.get("arguments")? {
                serde_json::Value::String(s) => {
                    let parsed: serde_json::Value = serde_json::from_str(s).ok()?;
                    if !parsed.is_object() { return None; }
                    parsed.to_string()
                }
                a if a.is_object() => a.to_string(),
                _ => return None,
            };
            end = text.len() - after_close.len();
            calls.push((name.to_string(), args));
            rest = after_close;
        }
        (!calls.is_empty()).then(|| (start, end, (text[from..start].trim().to_string(), calls)))
    })
}

#[test]
fn template_and_calls() {
    let user = [Msg::new("user", "hi")];
    assert_eq!(render(&user, &[], "none", false),
        "<|im_start|>system\n# Reasoning effort\n\nReasoning is disabled. Proceed straight to answering according to the user's instructions.<|im_end|>\n\
         <|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    // A reply before the last user turn loses its thinking; a tool round after it keeps the think block.
    let mut a = Msg::new("assistant", "<think>\nplan\n</think>\n\nok");
    let mut msgs = vec![Msg::new("system", "S"), Msg::new("user", "q"), a.clone(), Msg::new("user", "q2")];
    let r = render(&msgs, &[], "low", false);
    assert!(r.starts_with("<|im_start|>system\nS\n\n# Reasoning effort\n\nReasoning effort is set to low."), "{r}");
    assert!(r.ends_with("<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\nok<|im_end|>\n<|im_start|>user\nq2<|im_end|>\n<|im_start|>assistant\n"), "{r}");
    a.calls = vec![crate::text::chat::Call { name: "get".into(), args: serde_json::from_str(r#"{"city": "Kyiv"}"#).unwrap() }];
    msgs.extend([a, Msg::new("tool", "sun"), Msg::new("tool", "rain")]);
    assert!(render(&msgs, &[], "high", false).ends_with("<|im_start|>assistant\n<think>\nplan\n</think>\n\nok\n<tool_call>\n{\"name\": \"get\", \"arguments\": {\"city\": \"Kyiv\"}}\n</tool_call><|im_end|>\n\
         <|im_start|>user\n<tool_response>\nsun\n</tool_response>\n<tool_response>\nrain\n</tool_response><|im_end|>\n<|im_start|>assistant\n"));
    let reply = "<think>\n<tool_call> no\n</think>\n\nok\n<tool_call>\n{\"name\": \"get\", \"arguments\": {\"city\": \"Kyiv\", \"n\": 3}}\n</tool_call>\n<tool_call>\n{\"name\": \"b\", \"arguments\": {}}\n</tool_call>";
    assert_eq!(parse_calls(reply), Some(("ok".into(), vec![("get".into(), r#"{"city":"Kyiv","n":3}"#.into()), ("b".into(), "{}".into())])));
}
