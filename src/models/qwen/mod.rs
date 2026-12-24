//! The Qwen family and the other models that run on `GpuModel`, or on the CPU on `model::Model`.
pub mod cpu;
pub mod gpu;
pub mod host;
pub mod load;
mod ngram_table;
mod seq;

pub use seq::Seq;

use crate::{text::{chat::{Jinja, Json, Template}, tokenizer::Tokenizer}, engine::{Arch, Calls, Frame, ImageTokens, Marks, Media, Opts, Turn, levels},
    files::gguf::Gguf};
use anyhow::{Context, Result};

/// The chat template is the file's own: a built-in one of its family, or with `--jinja` / `--chat-template` the source.
pub struct Qwen { tpl: Template, jinja: Option<Jinja>, preserve: bool }

impl Default for Qwen {
    fn default() -> Self { Qwen { tpl: Template::detect(None), jinja: None, preserve: true } }
}

impl Qwen {
    fn text(&self, t: &Turn, n: usize, generate: bool) -> Result<String> {
        let (tpl, think) = self.tpl.with_effort(t.effort, t.think_set.then_some(t.think));
        let (think, preserve) = (think.unwrap_or(t.think), t.preserve.unwrap_or(self.preserve));
        if generate { return Ok(tpl.generation_prompt(self.jinja.as_ref(), t.msgs, t.tools, think, preserve)?.1); }
        tpl.prompt(self.jinja.as_ref(), &t.msgs[..n], t.tools, think, preserve, false)
    }
}

/// Whether `arch` runs on `GpuModel`, which places its own weights and reads its own calibration; the other models keep
/// theirs in `tensor::mat`.
pub fn runs(arch: &str) -> bool { Qwen::NAMES.contains(&arch) }

impl Arch for Qwen {
    type Model<'a> = Seq<'a>;
    const NAMES: &'static [&'static str] = &["qwen3", "qwen3moe", "qwen3next", "qwen35", "qwen35moe", "qwen4exp", "flint", "sensenova_loop",
        "minicpm5_moe", "lfm3", "nanbeige"];
    const CHUNK: usize = 4096;
    const VIDEO: bool = true;

    fn open(g: &Gguf, o: &Opts) -> Result<Self> {
        let (tpl, jinja) = crate::text::chat::template_of(g, o.flags.chat_template.as_deref(), o.flags.jinja)?;
        Ok(Qwen { tpl, jinja, preserve: o.flags.preserve_thinking })
    }
    fn load<'a>(g: &'a Gguf, tok: &'a Tokenizer, o: &Opts) -> Result<Seq<'a>> { Seq::load(g, tok, o) }
    fn check(g: &Gguf) -> Result<String> {
        let c = crate::files::config::ModelConfig::from_gguf(g)?;
        let moe = (0..c.n_layer).filter(|&il| c.is_moe_layer(il)).count();
        Ok(format!("{}: {} layers ({moe} with experts), {} experts ({} used)", c.arch, c.n_layer, c.n_expert, c.n_expert_used))
    }
    fn render(&self, t: &Turn) -> Result<String> { self.text(t, t.msgs.len(), true) }
    fn stable(&self, t: &Turn) -> Result<(String, String)> {
        let system = t.msgs.iter().take_while(|m| m.role == "system").count();
        // A template can open every chat with a text of its own (Qwen4), and some refuse a chat without a user turn.
        let sys = self.text(t, system, false).unwrap_or_default();
        Ok((sys, self.text(t, t.msgs.len(), false)?))
    }
    fn call_tag(&self) -> &'static str { self.tpl.call_tag() }
    fn calls(&self, text: &str, tools: &[Json]) -> Option<(String, Calls)> { self.tpl.parse_calls(text, tools) }
    fn finished_calls(&self, text: &str, tools: &[Json]) -> Option<(String, Calls)> { self.tpl.finished_calls(text, tools) }
    fn partial_calls(&self, text: &str, tools: &[Json]) -> Calls { self.tpl.partial_calls(text, tools) }
    fn efforts(&self, _g: &Gguf) -> Vec<String> { levels(if matches!(self.tpl, Template::Qwen4 { .. }) { "off low high xhigh" } else { "none high" }) }
    /// Pairs of frames, each a grid of its own after its time.
    fn video(p: &crate::vision::VisionProjector, src: &crate::vision::VideoSource, _ctx: usize) -> Result<Media> {
        let v = crate::vision::encode_video(p, src)?;
        Ok(Media { lead: String::new(), frames: v.groups.into_iter().map(|g| Frame { before: g.stamp, rows: g.embeddings, grid: (g.nx, g.ny), after: String::new() }).collect() })
    }
    fn marks(&self, tok: &Tokenizer) -> Marks {
        let close = if self.tpl.think_close_newlines() { "\n</think>\n\n" } else { "</think>" };
        Marks { open: tok.token_id("<think>"), end: tok.token_id("</think>"), close: tok.encode(close).unwrap_or_default(), ..Default::default() }
    }
    fn image_tokens(&self, tok: &Tokenizer) -> Option<Result<ImageTokens>> {
        let id = |t: &str| tok.token_id(t).with_context(|| format!("tokenizer has no {t}"));
        // Qwen-VL calls the placeholder <|image_pad|>, LFM3-VL <|image|>.
        let soft = || id("<|image_pad|>").or_else(|_| id("<|image|>"));
        Some((|| Ok(ImageTokens { before: Some(id("<|vision_start|>")?), soft: soft()?, after: Some(id("<|vision_end|>")?) }))())
    }
}
