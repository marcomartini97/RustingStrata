//! Muse Glimmer 1.5 (`muse-glimmer`): dense 30B transformer with SWA `[L,L,L,G]` attention, gated attention,
//! QK-norm, NORM RoPE on the local layers only, post-norms, logit scaling and tanh softcap.
//! Separate CPU/CUDA-matvec forward (mirrors llama.cpp `muse-glimmer.cpp`), ViT-G/14 perception encoder for images
//! (`muse-glimmer-1.5` projector) and the bundled DFlash2 drafter (`--draft-model`).
pub mod forward;

use crate::engine::kv::{Kv, Parts, Sequence};
use crate::{chat::{Json, Msg, IMAGE_MARK}, engine::{self, Arch, Calls, Drafted, Drafts, ImageTokens, Marks, Opts, Part, Reply, Rows, Sink, Turn, dflash::{Drafter, Target}}, gguf::Gguf, ops::Sampler, tokenizer::Tokenizer};
use anyhow::{Context, Result, bail};

pub const ARCH: &str = "muse-glimmer";

const BOS: &str = "<|begin_of_text|>";
const START: &str = "<|start|>";
const MESSAGE: &str = "<|message|>";
const EOM: &str = "<|eom|>";
const EOT: &str = "<|eot|>";
const IMAGE_START: &str = "<|image_start|>";
const IMAGE_END: &str = "<|image_end|>";
const PATCH: &str = "<|patch|>";

#[derive(Default)]
pub struct Muse;

/// The model with its drafter.
pub struct Seq<'a> { m: forward::MuseModel<'a>, dflash: Option<Drafter> }

impl Target for forward::MuseModel<'_> {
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
    fn fork(&self) -> Self { Seq { m: self.m.fork(), dflash: None } }
    fn before_forks(&mut self, n: usize) {
        if self.dflash.take().is_some() {
            crate::say!("note: --parallel {} turns the DFlash drafts of muse-glimmer off", n + 1);
            self.m.set_capture_layers(vec![]);
        }
    }
}

impl engine::Model for Seq<'_> {
    engine::sequence!(self, forks);
    fn ctx(&self) -> usize { self.m.cfg.n_ctx }
    fn dims(&self) -> (usize, usize) { (self.m.cfg.n_vocab, self.m.cfg.n_embd) }
    fn chunk(&self) -> usize { engine::chunk(Muse::CHUNK) }
    fn prefill(&mut self, ids: &[u32], rows: Rows) -> Result<Vec<f32>> {
        let d = &mut self.dflash;
        Ok(self.m.prefill_seq_with(&rows.seq(ids), |m| if let Some(d) = d { d.follow(m) }))
    }
    fn prefill_part(&mut self, ids: &[u32], rows: Rows) -> Result<()> {
        self.m.prefill_part(&rows.seq(ids));
        if let Some(d) = &mut self.dflash { d.follow(&mut self.m); }
        Ok(())
    }
    fn step(&mut self, id: u32) -> Result<Vec<f32>> { Ok(self.m.step(id)) }
    fn draft(&mut self, id: u32, room: usize, eos: &[u32], smp: &mut Sampler) -> Result<Option<Drafted>> {
        Ok(match &mut self.dflash { Some(d) if smp.is_greedy() => d.draft(&mut self.m, id, room, eos), _ => None })
    }
    fn drafts(&self) -> Drafts { self.dflash.as_ref().map(|d| ("DFlash", d.drafts.0, d.drafts.1)) }
    fn step_batch(slots: &mut [&mut Self], asks: &[engine::Ask]) -> Result<Vec<engine::Next>> {
        let ids: Vec<u32> = asks.iter().map(|a| a.id).collect();
        let logits = forward::MuseModel::step_batch(&mut slots.iter_mut().map(|s| &mut s.m).collect::<Vec<_>>(), &ids);
        Ok(logits.into_iter().map(engine::Next::Logits).collect())
    }
    fn describe(&self) -> String {
        let c = &self.m.cfg;
        format!("muse-glimmer: {} layers, {} heads ({} kv), hidden {}", c.n_layer, c.n_head, c.n_head_kv, c.n_embd)
    }
}

impl Arch for Muse {
    fn efforts(&self, _g: &Gguf) -> Vec<String> { crate::engine::levels("none low medium high xhigh") }
    type Model<'a> = Seq<'a>;
    const NAMES: &'static [&'static str] = &[ARCH];
    const CHUNK: usize = 256;
    const RAW_BOS: bool = true;
    fn load<'a>(g: &'a Gguf, _: &'a Tokenizer, o: &Opts) -> Result<Seq<'a>> {
        engine::use_gpu();
        let mut m = forward::MuseModel::new(g)?;
        m.cfg.n_ctx = m.cfg.n_ctx.max(o.ctx);
        let dflash = o.draft_model.as_deref().map(|p| Drafter::open(p, 0)).transpose()?;
        if let Some(d) = &dflash { m.set_capture_layers(d.layers()); }
        Ok(Seq { m, dflash })
    }
    fn render(&self, t: &Turn) -> Result<String> { Ok(render(t.msgs, t.tools, effort_for(Some(t.think), t.effort))) }
    fn body_calls(&self, bodies: &[String], _: &[Json]) -> Option<Calls> {
        bodies.iter().map(|b| b.split_once('\n').map(|(n, a)| (n.to_string(), a.to_string()))).collect()
    }
    fn reply(&self, _: &Tokenizer, _: bool) -> Box<dyn Reply> { Box::new(Atem(vec![])) }
    fn opens_think(&self, _: &str, _: &[Msg]) -> bool { false }
    fn marks(&self, _: &Tokenizer) -> Marks { Marks::default() }
    fn image_tokens(&self, tok: &Tokenizer) -> Option<Result<ImageTokens>> {
        let id = |t: &str| tok.token_id(t).with_context(|| format!("tokenizer has no {t}"));
        Some((|| { let before = id(IMAGE_START)?; Ok(ImageTokens { before: Some(before), soft: tok.token_id(PATCH).unwrap_or(before), after: Some(id(IMAGE_END)?) }) })())
    }
    fn projector(kind: crate::vision::ProjectorKind) -> bool { kind == crate::vision::ProjectorKind::MuseGlimmer }
}

/// What a segment of the reply is shows only at the next one, so the reply is split at its end.
struct Atem(Vec<u32>);

impl Reply for Atem {
    fn part(&self) -> Part { Part::Text }
    fn push(&mut self, _: &Tokenizer, t: u32, out: &mut Sink) -> bool { self.0.push(t); out(Part::Text, "") }
    fn finish(&mut self, tok: &Tokenizer, out: &mut Sink) {
        let r = parse_reply(&tok.decode(&self.0).unwrap_or_default(), true);
        if !r.reasoning.is_empty() && !out(Part::Think, &r.reasoning) { return; }
        if !r.content.is_empty() && !out(Part::Text, &r.content) { return; }
        for (name, args) in r.calls { if !out(Part::Call, "") || !out(Part::Call, &format!("{name}\n{}", args.tool_args())) { return; } }
    }
}

fn escape(s: &str) -> String {
    s.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>")
}
fn escape_header(s: &str) -> String { escape(s).replace('\r', " ").replace('\n', " ") }
fn escape_attr(s: &str) -> String {
    escape_header(s).replace('&', "&amp;").replace('"', "&quot;").replace('\'', "&#39;").replace('<', "&lt;").replace('>', "&gt;")
}

/// Current UTC date as `YYYY-MM-DD` (the template's `strftime_now('%Y-%m-%d')`).
fn today() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()) as i64;
    let z = secs.div_euclid(86_400) + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = mp + if mp < 10 { 3 } else { -9 };
    let y = y + if m <= 2 { 1 } else { 0 };
    format!("{y:04}-{m:02}-{d:02}")
}

fn render_content(content: &str, n_images: usize) -> String {
    let marks = content.matches(IMAGE_MARK).count();
    let mut s = String::new();
    if marks == 0 {
        if n_images > 0 { s.push_str(&IMAGE_MARK.repeat(n_images)); }
        s.push_str(&escape(content));
        return s;
    }
    let parts: Vec<&str> = content.split(IMAGE_MARK).collect();
    for (i, part) in parts.iter().enumerate() {
        if i > 0 { s.push_str(IMAGE_MARK); }
        // `Msg::from_json` joins typed content parts with newlines; llama.cpp does not add
        // newlines around media markers, so drop the separators directly touching one.
        let mut p = *part;
        if i > 0 { p = p.strip_prefix('\n').unwrap_or(p); }
        if i + 1 < parts.len() { p = p.strip_suffix('\n').unwrap_or(p); }
        s.push_str(&escape(p));
    }
    s
}

fn json_str(s: &str) -> String { Json::Str(s.to_string()).dump() }

fn fn_line(name: &str, f: &Json, deferred: bool) -> String {
    let desc = f.get("description").as_str().unwrap_or("");
    let p = f.get("parameters");
    if deferred {
        let desc = format!("{} [deferred: use tool_search to load full schema]", if desc.is_empty() { String::new() } else { format!("{desc} ") });
        return format!("\n{{\"name\": {}, \"description\": {}, \"defer_loading\": true}}", escape(&json_str(name)), escape(&json_str(&desc)));
    }
    let pj = match p {
        Json::Obj(o) => {
            let v = Json::Obj(o.clone());
            let has_ap = o.iter().any(|(k, _)| k == "additionalProperties");
            if o.is_empty() {
                "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}".to_string()
            } else if !has_ap {
                let mut s = v.dump();
                s.pop();
                format!("{s}, \"additionalProperties\": false}}")
            } else {
                v.dump()
            }
        }
        Json::Null => "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}".to_string(),
        other => other.dump(),
    };
    format!("\n{{\"name\": {}, \"description\": {}, \"parameters\": {}}}", escape(&json_str(name)), escape(&json_str(desc)), escape(&pj))
}

fn render_tool_defs(tools: &[Json]) -> String {
    let mut s = String::new();
    s.push_str("In this environment you have access to a set of tools you can use to answer the user's question.\n\n");
    s.push_str("You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n");
    s.push_str("<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n");
    s.push_str("String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n");
    s.push_str("Here are the functions available in JSONSchema format:\n");
    let (mut meta, mut fns) = (String::new(), String::new());
    let mut loose = false;
    for tool in tools {
        if tool.get("type").as_str() == Some("namespace") {
            let ns_deferred = matches!(tool.get("defer_loading"), Json::Bool(true));
            let ns_desc = tool.get("description").as_str().unwrap_or("");
            let members: &[Json] = match tool.get("tools") { Json::Arr(a) => a.as_slice(), _ => &[] };
            let (mut t, mut f) = (false, false);
            for m in members {
                let mfn = if matches!(m.get("function"), Json::Obj(_)) { m.get("function") } else { m };
                match mfn.get("defer_loading") {
                    Json::Bool(false) => f = true,
                    _ => t = true,
                }
            }
            let ns_desc = if ns_deferred {
                format!("{}[deferred: use tool_search to discover functions]", if ns_desc.is_empty() { String::new() } else { format!("{ns_desc} ") })
            } else { ns_desc.to_string() };
            if ns_deferred {
                meta += &format!("\n{{\"name\": {}, \"description\": {}, \"has_deferred_functions\": true}}", escape(&json_str(tool.get("name").as_str().unwrap_or(""))), escape(&json_str(&ns_desc)));
            } else {
                meta += &format!("\n{{\"name\": {}, \"description\": {}}}", escape(&json_str(tool.get("name").as_str().unwrap_or(""))), escape(&json_str(&ns_desc)));
            }
            for m in members {
                let mfn = if matches!(m.get("function"), Json::Obj(_)) { m.get("function") } else { m };
                let d = mfn.get("defer_loading");
                let eager = t && f && matches!(d, Json::Bool(false));
                if !ns_deferred || eager {
                    let name = format!("{}.{}", tool.get("name").as_str().unwrap_or(""), mfn.get("name").as_str().unwrap_or(""));
                    let deferred = if ns_deferred { !eager } else { matches!(d, Json::Bool(true)) };
                    fns += &fn_line(&name, mfn, deferred);
                }
            }
        } else {
            let f = if matches!(tool.get("function"), Json::Obj(_)) { tool.get("function") } else { tool };
            if !loose {
                meta += "\n{\"name\": \"\", \"description\": \"\"}";
                loose = true;
            }
            fns += &fn_line(f.get("name").as_str().unwrap_or(""), f, matches!(f.get("defer_loading"), Json::Bool(true)));
        }
    }
    s.push_str("// Tool metadata");
    s.push_str(&meta);
    s.push_str("\n// Function schemas");
    s.push_str(&fns);
    s.push_str("\n\n");
    s.push_str("Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n");
    s.push_str("(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n");
    s.push_str("to=example_tool_name_1.example_function_name_1\n\n");
    s.push_str("<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n");
    s.push_str("<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n");
    s.push_str("</atem:invoke>\n</atem:function_calls>\n\n");
    s.push_str("to=example_tool_name_2.example_function_name_2\n\n");
    s.push_str("<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n");
    s.push_str("<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines</atem:parameter>\n");
    s.push_str("<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n");
    s.push_str("</atem:invoke>\n</atem:function_calls>\n\n");
    s.push_str("Tool Use Constraints:\n");
    s.push_str("You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.");
    s
}

fn render_valid_recipients(tools: &[Json]) -> String {
    let mut s = String::from("Use the appropriate recipient for each message:\n\n");
    s.push_str("- \"self\": private reasoning and tool planning.\n");
    s.push_str("- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n");
    let mut recipients = vec!["\"self\"".to_string(), "\"commentary\"".to_string()];
    if !tools.is_empty() {
        let mut names: Vec<String> = Vec::new();
        let mut first = false;
        for tool in tools {
            if tool.get("type").as_str() == Some("namespace") {
                names.push(format!("{}.*", tool.get("name").as_str().unwrap_or("")));
            } else if !first {
                let f = if matches!(tool.get("function"), Json::Obj(_)) { tool.get("function") } else { tool };
                let name = f.get("name").as_str().unwrap_or("");
                first = true;
                names.push(format!("[func_name] (e.g., {name})"));
            }
        }
        names.sort();
        names.dedup();
        for n in &names { recipients.push(format!("\"{}\"", escape_header(n))); }
        s.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    recipients.push("\"user\"".into());
    s.push_str("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n");
    s.push_str(&format!("\n# Valid recipients: {}.", recipients.join(", ")));
    s
}

fn render_atem(name: &str, args: &Json) -> String {
    let mut s = format!("<atem:function_calls>\n<atem:invoke name=\"{}\">\n", escape_attr(name));
    if let Json::Obj(o) = args {
        for (k, v) in o {
            s += &format!("<atem:parameter name=\"{}\">", escape_attr(k));
            match v {
                Json::Bool(b) => s.push_str(if *b { "true" } else { "false" }),
                Json::Null => s.push_str("null"),
                Json::Arr(_) | Json::Obj(_) => s.push_str(&escape(&v.dump())),
                Json::Str(x) => s.push_str(&escape(x)),
                Json::Num(_) => s.push_str(&escape(&v.dump())),
            }
            s += "</atem:parameter>\n";
        }
    }
    s += "</atem:invoke>\n</atem:function_calls>";
    s
}

fn effort_value(effort: &str) -> Result<(&'static str, u32)> {
    Ok(match effort {
        "low" => ("low", 8),
        "medium" => ("medium", 32),
        "high" => ("high", 256),
        "xhigh" | "max" => ("xhigh", 512),
        other => bail!("Unsupported reasoning_effort: {other}. Expected one of: low, medium, high, xhigh."),
    })
}

/// Render the GGUF's Muse Glimmer chat template (no generation-only `think` toggling beyond the effort level).
pub fn render(msgs: &[Msg], tools: &[Json], effort: &str) -> String {
    let (_, effort_n) = effort_value(effort).unwrap_or(("xhigh", 512));
    let mut s = String::from(BOS);
    let first_sys = msgs.first().is_some_and(|m| m.role == "system" || m.role == "developer");
    let instructions = if first_sys {
        let c = render_content(&msgs[0].content, msgs[0].images.len());
        c.replace("Reasoning effort", "Reasoning strength")
            .replace("Reasoning Effort", "Reasoning Strength")
            .replace("reasoning effort", "reasoning strength")
            .replace("REASONING EFFORT", "REASONING STRENGTH")
    } else { String::new() };
    let rest = if first_sys { &msgs[1..] } else { msgs };
    let mut parts = vec![
        "You are an open source large language model trained by Meta Superintelligence Labs".to_string(),
        "Knowledge cutoff: 2026-02-28.".to_string(),
        format!("Current date: {}.", today()),
    ];
    if !instructions.is_empty() { parts.push(instructions.clone()); }
    if !tools.is_empty() { parts.push(render_tool_defs(tools).trim().to_string()); }
    if !instructions.to_lowercase().contains("reasoning strength:") {
        parts.push(format!("Reasoning strength: {effort_n}."));
    }
    parts.push(render_valid_recipients(tools));
    s += START; s += "system"; s += MESSAGE;
    s += &parts.join("\n\n");
    s += EOT;

    let mut tool_names: std::collections::VecDeque<String> = Default::default();
    for (i, m) in rest.iter().enumerate() {
        let next_same = rest.get(i + 1).is_some_and(|n| n.role == m.role);
        let end_token = if next_same { EOM } else { EOT };
        match m.role.as_str() {
            "system" | "developer" => {
                s += START; s += &m.role; s += MESSAGE;
                s += &render_content(&m.content, m.images.len());
                s += EOT;
            }
            "user" => {
                s += START; s += "user"; s += MESSAGE;
                s += &render_content(&m.content, m.images.len());
                s += EOT;
            }
            "tool" => {
                let name = tool_names.pop_front().unwrap_or_else(|| "tool".into());
                s += START; s += "tool "; s += &escape_header(&name); s += MESSAGE;
                s += &format!("<tool_output name=\"{}\">\n", escape_attr(&name));
                s += &render_content(&m.content, m.images.len());
                s += "\n</tool_output>"; s += EOT;
            }
            "assistant" => {
                let reasoning = m.reasoning.as_deref().unwrap_or("");
                let body = render_content(&m.content, m.images.len());
                if !reasoning.is_empty() {
                    s += START; s += "assistant to=self"; s += MESSAGE;
                    s += &escape(reasoning); s += EOM;
                }
                if !m.calls.is_empty() {
                    if !body.is_empty() {
                        s += START; s += "assistant to=commentary"; s += MESSAGE;
                        s += &body; s += EOM;
                    }
                    for (ci, c) in m.calls.iter().enumerate() {
                        s += START; s += "assistant to="; s += &escape_header(&c.name); s += MESSAGE;
                        s += &render_atem(&c.name, &c.args);
                        s += if ci + 1 == m.calls.len() { end_token } else { EOM };
                        tool_names.push_back(c.name.clone());
                    }
                } else if !body.is_empty() || reasoning.is_empty() {
                    s += START; s += "assistant to=user"; s += MESSAGE;
                    s += &body; s += EOT;
                }
            }
            _ => {}
        }
    }
    s += START; s += "assistant";
    s
}

/// Reasoning effort for a request/CLI flag. Muse's levels are low/medium/high/xhigh; `none` maps to low.
pub fn effort_for(think: Option<bool>, requested: Option<&str>) -> &'static str {
    let e = requested.map(str::trim).filter(|s| !s.is_empty());
    match e {
        Some("low") | Some("minimal") | Some("none") | Some("off") => "low",
        Some("medium") => "medium",
        Some("high") => "high",
        Some("xhigh") | Some("max") => "xhigh",
        Some(other) => other.parse::<f32>().map_or("xhigh", |n| if n < 0.2 { "low" } else if n < 0.5 { "medium" } else if n < 0.8 { "high" } else { "xhigh" }),
        None => match think {
            Some(false) => "low",
            _ => "xhigh",
        },
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Reply parsing
// ---------------------------------------------------------------------------------------------------------------

#[derive(Debug, Default, Clone)]
pub struct ParsedReply {
    pub reasoning: String,
    pub content: String,
    pub calls: Vec<(String, Json)>,
}

fn unescape_xml(s: &str) -> String {
    s.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&#39;", "'").replace("&amp;", "&")
}

fn parse_atem_calls(body: &str, fallback: &str) -> Vec<(String, Json)> {
    let mut calls = Vec::new();
    let mut rest = body;
    while let Some(p) = rest.find("<atem:invoke") {
        let after = &rest[p + "<atem:invoke".len()..];
        let Some(eq) = after.find("name=\"") else { rest = after; continue };
        let name_start = eq + 6;
        let Some(endq) = after[name_start..].find('"') else { break };
        let mut name = unescape_xml(&after[name_start..name_start + endq]);
        if name.is_empty() { name = fallback.to_string(); }
        let Some(gt) = after[name_start + endq..].find('>') else { break };
        let body_start = name_start + endq + gt + 1;
        let (inner, after_invoke) = match after[body_start..].find("</atem:invoke>") {
            Some(e) => (&after[body_start..body_start + e], &after[body_start + e + "</atem:invoke>".len()..]),
            None => (&after[body_start..], ""),
        };
        let mut args: Vec<(String, Json)> = Vec::new();
        let mut r = inner;
        while let Some(pp) = r.find("<atem:parameter") {
            let a = &r[pp + "<atem:parameter".len()..];
            let Some(peq) = a.find("name=\"") else { r = a; continue };
            let ns = peq + 6;
            let Some(neq) = a[ns..].find('"') else { break };
            let key = unescape_xml(&a[ns..ns + neq]);
            let Some(pgt) = a[ns + neq..].find('>') else { break };
            let vstart = ns + neq + pgt + 1;
            let (val, next) = match a[vstart..].find("</atem:parameter>") {
                Some(e) => (&a[vstart..vstart + e], &a[vstart + e + "</atem:parameter>".len()..]),
                None => (&a[vstart..], ""),
            };
            let jv = match serde_json::from_str::<serde_json::Value>(val) {
                Ok(serde_json::Value::String(s)) => Json::Str(s),
                Ok(v) => serde_json::from_str::<Json>(&v.to_string()).unwrap_or_else(|_| Json::Str(val.to_string())),
                Err(_) => Json::Str(val.to_string()),
            };
            args.push((key, jv));
            r = next;
        }
        calls.push((name, Json::Obj(args)));
        rest = after_invoke;
    }
    calls
}

/// Parse a Muse Glimmer ATEM reply (`to=self` reasoning, `to=user`/`to=commentary` content, `to=<tool>` tool calls).
pub fn parse_reply(text: &str, tools_allowed: bool) -> ParsedReply {
    let mut out = ParsedReply::default();
    let mut i = 0usize;
    while i < text.len() {
        let Some(rel) = text[i..].find(MESSAGE) else { break };
        let mpos = i + rel;
        let header = &text[i..mpos];
        let recip = if let Some(rp) = header.rfind(" to=") {
            &header[rp + 4..]
        } else if let Some(rest) = header.trim_start().strip_prefix("to=") {
            // The first header can start with to= and no leading space.
            rest
        } else {
            // A header with no recipient (bare <|start|>assistant or assistant) is a final reply to the user,
            // as in llama.cpp where " to=user" is optional.
            let h = header.trim();
            let h = h.strip_prefix(START).map_or(h, str::trim);
            if !(h.is_empty() || h == "assistant") { i = mpos + MESSAGE.len(); continue }
            // Only the last segment of a turn is the final reply; an earlier bare segment is reasoning.
            if text[mpos + MESSAGE.len()..].contains(MESSAGE) { "self" } else { "user" }
        };
        let recip_raw = recip.trim();
        // Tolerate a stray retained <start|assistant prefix before the recipient.
        let recip = recip_raw.rsplit_once(START).map_or(recip_raw, |x| x.1);
        let recip = recip.strip_prefix("assistant").map_or(recip, str::trim);
        let recip = recip.trim();
        let start = mpos + MESSAGE.len();
        let mut end = text.len();
        let mut next_i = text.len();
        for (tag, _) in [(EOM, 0), (EOT, 0), (START, 0)] {
            if let Some(p) = text[start..].find(tag) {
                let abs = start + p;
                if abs < end { end = abs; next_i = abs + tag.len(); }
            }
        }
        let body = &text[start..end];
        match recip {
            "self" => out.reasoning.push_str(body),
            "user" | "commentary" => out.content.push_str(body),
            other => {
                let calls = parse_atem_calls(body, other);
                if !calls.is_empty() {
                    if tools_allowed { out.calls.extend(calls); }
                    else { out.content.push_str(body); }
                } else if !body.is_empty() {
                    out.content.push_str(body);
                }
            }
        }
        i = next_i;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_system_and_user_turns() {
        let p = render(&[Msg::new("user", "hi")], &[], "high");
        assert!(p.starts_with(BOS));
        assert!(p.contains("<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs"));
        assert!(p.contains("Reasoning strength: 256."));
        assert!(p.contains("# Valid recipients: \"self\", \"commentary\", \"user\"."));
        assert!(p.contains("<|start|>user<|message|>hi<|eot|>"));
        assert!(p.ends_with("<|start|>assistant"));
    }

    #[test]
    fn renders_image_marker_without_extra_newlines() {
        let m = Msg::new("user", &format!("look\n{IMAGE_MARK}\ncloser"));
        let p = render(&[m], &[], "low");
        assert!(p.contains(&format!("look{IMAGE_MARK}closer")));
    }

    #[test]
    fn parses_reasoning_content_and_tool_call() {
        let raw = " to=self<|message|>plan<|eom|><|start|>assistant to=user<|message|>hi<|eot|>";
        let p = parse_reply(raw, false);
        assert_eq!((p.reasoning.as_str(), p.content.as_str()), ("plan", "hi"));
        let raw = " to=write<|message|><atem:function_calls>\n<atem:invoke name=\"write\">\n<atem:parameter name=\"path\">a.txt</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>";
        let p = parse_reply(raw, true);
        assert_eq!(p.calls.len(), 1);
        assert_eq!(p.calls[0].0, "write");
    }

    #[test]
    fn parses_bare_assistant_final_reply_as_content() {
        let raw = " to=self<|message|>plan<|eom|><|start|>assistant<|message|>Sliding window attention is local.<|eot|>";
        let p = parse_reply(raw, false);
        assert_eq!((p.reasoning.as_str(), p.content.as_str()), ("plan", "Sliding window attention is local."));
        let raw = " to=self<|message|>plan<|eom|>assistant<|message|>hi<|eot|>";
        let p = parse_reply(raw, false);
        assert_eq!((p.reasoning.as_str(), p.content.as_str()), ("plan", "hi"));
        let p = parse_reply("<|message|>hi<|eot|>", false);
        assert_eq!((p.reasoning.as_str(), p.content.as_str()), ("", "hi"));
        // A multi-turn reply can open with a bare <|message|> reasoning segment.
        let raw = "<|message|>plan<|eom|><|start|>assistant<|message|>Mistral 7B uses it.<|eot|>";
        let p = parse_reply(raw, false);
        assert_eq!((p.reasoning.as_str(), p.content.as_str()), ("plan", "Mistral 7B uses it."));
    }

    #[test]
    fn parses_unspaced_recipient_at_header_start() {
        let raw = r#"to=self<|message|>plan<|eom|><|start|>assistant to=commentary<|message|>checking<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>
<atem:invoke name="get_weather">
<atem:parameter name="city">Denver</atem:parameter>
</atem:invoke>
</atem:function_calls><|eot|>"#;
        let p = parse_reply(raw, true);
        assert_eq!((p.reasoning.as_str(), p.content.as_str()), ("plan", "checking"));
        assert_eq!(p.calls.len(), 1);
        assert_eq!(p.calls[0].0, "get_weather");
        assert_eq!(p.calls[0].1.dump(), r#"{"city": "Denver"}"#);
    }

    #[test]
    fn keeps_existing_recipients_and_skips_unknown_bare_headers() {
        let raw = " to=self<|message|>plan<|eom|><|start|>assistant to=user<|message|>hi<|eot|>";
        let p = parse_reply(raw, false);
        assert_eq!((p.reasoning.as_str(), p.content.as_str()), ("plan", "hi"));
        let raw = " to=self<|message|>plan<|eom|><|start|>assistant to=commentary<|message|>note<|eot|>";
        let p = parse_reply(raw, false);
        assert_eq!((p.reasoning.as_str(), p.content.as_str()), ("plan", "note"));
        let p = parse_reply("<|start|>user<|message|>not a reply<|eot|>", false);
        assert_eq!((p.reasoning.as_str(), p.content.as_str()), ("", ""));
    }
}
