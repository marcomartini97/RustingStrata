//! Hy4-flash on the shared engine: its template and tool calls.
use super::{ARCH, forward::Hy4Model};
use crate::{text::{chat::{Json, Msg}, tokenizer::Tokenizer}, engine::{self, Arch, Calls, Opts, Rows, Tags, Turn}, files::gguf::Gguf};

const START: &str = "<｜hy_start:opensource｜>";
const MID: &str = "<｜hy_middle:opensource｜>";
const END: &str = "<｜hy_end:opensource｜>";
const THINK: &str = "<think:opensource>";
const THINK_END: &str = "</think:opensource>";
const CALLS: &str = "<tool_calls:opensource>";
const CALLS_END: &str = "</tool_calls:opensource>";
const CALL: &str = "<tool_call:opensource>";
const CALL_END: &str = "</tool_call:opensource>";
const KEY: &str = "<arg_key:opensource>";
const KEY_END: &str = "</arg_key:opensource>";
const VAL: &str = "<arg_value:opensource>";
const VAL_END: &str = "</arg_value:opensource>";

#[derive(Default)]
pub struct Hy4;

impl engine::Model for Hy4Model<'_> {
    engine::basics!("hy_v4_flash", 1024);
    fn prefill(&mut self, ids: &[u32], _: Rows) -> anyhow::Result<Vec<f32>> { Ok(Self::prefill(self, ids)) }
    fn step(&mut self, id: u32) -> anyhow::Result<Vec<f32>> { Ok(Self::step(self, id)) }
}

impl Arch for Hy4 {
    type Model<'a> = Hy4Model<'a>;
    const NAMES: &'static [&'static str] = &[ARCH];
    fn call_tag(&self) -> &'static str { CALLS }
    fn load<'a>(g: &'a Gguf, _: &'a Tokenizer, _: &Opts) -> anyhow::Result<Hy4Model<'a>> { engine::use_gpu(); Hy4Model::new(g) }
    fn render(&self, t: &Turn) -> anyhow::Result<String> { Ok(render(t.msgs, t.tools, t.think, t.preserve)) }
    fn calls(&self, text: &str, _: &[Json]) -> Option<(String, Calls)> { parse_calls(text) }
    fn think_tags(&self) -> Option<Tags> { Some(Tags { open: THINK, close: THINK_END }) }
}

/// The GGUF's chat template with `add_generation_prompt`. `think` picks `reasoning_effort` high or no_think;
/// `preserve` is the template's `preserved_thinking` (on when tools are given, unless said otherwise).
// ponytail: tool responses keep the message order (the template reorders them by call id); no image/video parts.
pub fn render(msgs: &[Msg], tools: &[Json], think: bool, preserve: Option<bool>) -> String {
    let preserve = preserve.unwrap_or(!tools.is_empty());
    let mode = format!("<｜reasoning_mode:opensource｜>reasoning_effort:{}", if think { "high" } else { "no_think" });
    let tools_prompt = || {
        format!("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{}\n</tools>\n\n\
            For function call returns, you should first print {CALLS}\nFor each function call, you should return object like:\n\
            {CALL}{{function-name}}{KEY}{{arg-key-1}}{KEY_END}{VAL}{{arg-value-1}}{VAL_END}{KEY}{{arg-key-2}}{KEY_END}{VAL}{{arg-value-2}}{VAL_END}...{CALL_END}\n\
            At the end of function call returns, you should print {CALLS_END}",
            tools.iter().map(|t| t.get("function").dump()).collect::<Vec<_>>().join("\n"))
    };
    let mut s = String::new();
    if msgs.first().is_none_or(|m| m.role != "system") {
        s += &format!("{START}system{MID}{}{mode}{END}", if tools.is_empty() { String::new() } else { tools_prompt() });
    }
    let last_user = msgs.iter().rposition(|m| m.role == "user");
    for (i, m) in msgs.iter().enumerate() {
        // Consecutive tool messages share one turn.
        let (tool, prev_tool, next_tool) = (m.role == "tool", i > 0 && msgs[i - 1].role == "tool", msgs.get(i + 1).is_some_and(|x| x.role == "tool"));
        if !(tool && prev_tool) { s += &format!("{START}{}{MID}", m.role); }
        match m.role.as_str() {
            "system" if i == 0 => {
                if !tools.is_empty() {
                    s += &tools_prompt();
                    if !m.content.is_empty() { s += "\n\n"; }
                }
                s += &m.content;
                s += &mode;
            }
            "assistant" => {
                let r = m.reasoning.as_deref().filter(|r| !r.is_empty() && think && (preserve || last_user.is_none_or(|u| i > u))).unwrap_or("");
                s += &format!("{THINK}{r}{THINK_END}{}", m.content);
                if !m.calls.is_empty() {
                    s += CALLS;
                    for c in &m.calls {
                        s += &format!("{CALL}{}", c.name);
                        if let Json::Obj(args) = &c.args {
                            for (k, v) in args {
                                s += &format!("{KEY}{k}{KEY_END}{VAL}{}{VAL_END}", v.as_str().map_or_else(|| v.dump(), str::to_string));
                            }
                        }
                        s += CALL_END;
                    }
                    s += CALLS_END;
                }
            }
            "tool" => s += &format!("<tool_response:opensource>{}</tool_response:opensource>", m.content),
            _ => s += &m.content,
        }
        if !(tool && next_tool) { s += END; }
    }
    if msgs.last().is_none_or(|m| m.role != "assistant") {
        s += &format!("{START}assistant{MID}{THINK}{}", if think { "" } else { THINK_END });
    }
    s
}

/// The tool calls of a reply: the text before the call block and (name, JSON arguments) per call. An argument is
/// JSON when it parses as JSON, else a string. The thinking part is skipped, so a tag inside it is not a call.
pub fn parse_calls(text: &str) -> Option<(String, Vec<(String, String)>)> {
    crate::text::chat::parse_after_think(text, THINK, THINK_END, |from| {
        let start = from + text[from..].find(CALLS)?;
        let (body, tail) = text[start + CALLS.len()..].split_once(CALLS_END)?;
        if !tail.trim().is_empty() { return None; }
        let end = text.len() - tail.len();
        let mut rest = body;
        let mut calls = vec![];
        loop {
            rest = rest.trim_start();
            if rest.is_empty() { break; }
            let (c, next) = rest.strip_prefix(CALL)?.split_once(CALL_END)?;
            rest = next;
            let at = c.find(KEY).unwrap_or(c.len());
            let name = c[..at].trim();
            if !crate::text::chat::valid_tool_name(name) { return None; }
            let mut a = &c[at..];
            let mut args = serde_json::Map::new();
            while !a.trim_start().is_empty() {
                let (k, x) = a.trim_start().strip_prefix(KEY)?.split_once(KEY_END)?;
                let (v, x) = x.trim_start().strip_prefix(VAL)?.split_once(VAL_END)?;
                a = x;
                args.insert(k.to_string(), serde_json::from_str(v).unwrap_or_else(|_| v.into()));
            }
            calls.push((name.to_string(), serde_json::Value::Object(args).to_string()));
        }
        (!calls.is_empty()).then(|| (start, end, (text[from..start].trim().to_string(), calls)))
    })
}

#[test]
fn template_and_calls() {
    let user = [Msg::new("user", "hi")];
    assert_eq!(render(&user, &[], false, None),
        "<｜hy_start:opensource｜>system<｜hy_middle:opensource｜><｜reasoning_mode:opensource｜>reasoning_effort:no_think<｜hy_end:opensource｜>\
         <｜hy_start:opensource｜>user<｜hy_middle:opensource｜>hi<｜hy_end:opensource｜>\
         <｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource></think:opensource>");
    let reply = "<think:opensource>plan</think:opensource>ok<tool_calls:opensource><tool_call:opensource>get<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Kyiv</arg_value:opensource><arg_key:opensource>n</arg_key:opensource><arg_value:opensource>3</arg_value:opensource></tool_call:opensource></tool_calls:opensource>";
    assert_eq!(parse_calls(reply), Some(("ok".into(), vec![("get".into(), r#"{"city":"Kyiv","n":3}"#.into())])));
}
