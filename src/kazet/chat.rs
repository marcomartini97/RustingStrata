//! Kaze-T1, a small text model for the CPU, with the shared engine.
use super::{ARCH, KazeT, MAX_CTX, VOCAB};
use crate::{chat::{Jinja, Template}, engine::{self, Arch, Opts, Rows, Turn}, gguf::Gguf, tokenizer::Tokenizer};
use anyhow::{Result, ensure};

/// Its prompts come from the file's own template.
#[derive(Default)]
pub struct Kaze { tpl: Option<(Template, Option<Jinja>)> }

impl engine::Model for KazeT<'_> {
    fn toks(&self) -> &[u32] { self.tokens() }
    fn ctx(&self) -> usize { self.limit() }
    fn dims(&self) -> (usize, usize) { (VOCAB, 0) }
    fn reset(&mut self) { KazeT::reset(self) }
    fn prefill(&mut self, ids: &[u32], _: Rows) -> Result<Vec<f32>> {
        self.prefill_with(ids, crate::term::prefilled).inspect_err(|_| self.reset())
    }
    fn step(&mut self, id: u32) -> Result<Vec<f32>> { KazeT::prefill(self, &[id]) }
    fn describe(&self) -> String { format!("Kaze-T1: vocabulary of {VOCAB}, up to {MAX_CTX} tokens") }
}

impl Arch for Kaze {
    type Model<'a> = KazeT<'a>;
    const NAMES: &'static [&'static str] = &[ARCH];
    const TOOLS: bool = false;

    fn open(g: &Gguf, o: &Opts) -> Result<Self> { Ok(Kaze { tpl: Some(crate::chat::template_of(g, o.flags.chat_template.as_deref(), true)?) }) }
    fn load<'a>(g: &'a Gguf, _: &'a Tokenizer, o: &Opts) -> Result<KazeT<'a>> { KazeT::new(g, if o.ctx > 0 { o.ctx } else { o.flags.ctx }.clamp(1, MAX_CTX)) }
    fn efforts(&self, _g: &Gguf) -> Vec<String> { engine::levels("none") }
    fn render(&self, t: &Turn) -> Result<String> {
        ensure!(self.tpl.is_some(), "no chat template");
        let (tpl, jinja) = self.tpl.as_ref().unwrap();
        Ok(tpl.generation_prompt(jinja.as_ref(), t.msgs, t.tools, t.think, true)?.1)
    }
}
