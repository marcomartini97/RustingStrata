//! The one driver of every model that has its own forward: `generate`, `chat`, `serve`, `score` and `bench` work on
//! the two traits here. A new architecture implements [`Model`] (its sequence state) and [`Arch`] (how it is loaded and how
//! its text looks) and gets sampling, grammars, tools, images, prefix reuse, drafts and `--parallel` from this module.
//! Everything with a default body is optional: override it only where the architecture needs or gains something.
pub mod dflash;
pub mod moe;
mod prompt;
mod reply;
mod run;
mod sched;
mod serve;
mod steer;
#[cfg(test)]
mod tests;

pub use prompt::{ImageTokens, Images, Prompt, Rows};
pub use reply::{Part, Pieces, Reply, Sink, TagReply, Tags};
pub use run::{chat, decode, generate, greedy};
pub use serve::{Worker, prompt_tokens, workers};
pub use steer::{Marks, Steer};

use crate::{chat::{Json, Msg}, gguf::Gguf, ops::Sampler, tokenizer::Tokenizer};
use anyhow::Result;
use std::path::PathBuf;

/// What the command line sets for a run; an architecture reads what it supports in [`Arch::load`].
#[derive(Clone)]
pub struct Opts {
    pub sampler: Sampler,
    /// Seed of requests that bring none (else the clock).
    pub seed: Option<u64>,
    pub think: bool,
    pub effort: Option<String>,
    /// Most tokens of reasoning in a reply (0: no limit).
    pub thinking_budget: usize,
    pub mmproj: Option<PathBuf>,
    pub draft_model: Option<PathBuf>,
    pub ngram: crate::ngram::NgramConfig,
    /// Tokens the model's own draft head proposes a step (0: off).
    pub mtp: usize,
    /// Prompt tokens read at once, when set.
    pub chunk: Option<usize>,
    /// Context to load for, when it must differ from the model's own limit (0: that limit).
    pub ctx: usize,
    /// Sequences that will run at once.
    pub parallel: usize,
}

impl Default for Opts {
    fn default() -> Self {
        Opts { sampler: Sampler::greedy(), seed: None, think: true, effort: None, thinking_budget: 0, mmproj: None, draft_model: None,
            ngram: Default::default(), mtp: 0, chunk: None, ctx: 0, parallel: 1 }
    }
}

/// Tokens that went through [`Model::draft`]: `toks` follow the token given to it. With `logits`, all of `toks` are in the
/// sequence and these are the logits after the last one; without, the model has picked the last one itself and
/// not read it yet.
pub struct Drafted { pub toks: Vec<u32>, pub logits: Option<Vec<f32>> }

/// Drafts proposed and accepted since the load, with their label.
pub type Drafts = Option<(&'static str, usize, usize)>;

/// One token sequence of a loaded model: its caches and the weights they share with the other sequences.
pub trait Model: Send + Sized {
    /// The tokens in the sequence.
    fn toks(&self) -> &[u32];
    /// Most tokens a sequence can hold.
    fn ctx(&self) -> usize;
    /// Vocabulary size and embedding width.
    fn dims(&self) -> (usize, usize);
    fn reset(&mut self);
    /// Reads `ids`; `rows` are the embeddings of the soft (image) tokens among them, in order. Returns the logits after
    /// the last token. An error leaves the sequence empty.
    fn prefill(&mut self, ids: &[u32], rows: Rows) -> Result<Vec<f32>>;
    fn step(&mut self, id: u32) -> Result<Vec<f32>>;

    /// Prompt tokens after which `prefill` can stop and other work can run.
    fn chunk(&self) -> usize { 512 }
    /// The same as `prefill` for a part of a prompt that is not its end: the logits are not needed.
    fn prefill_part(&mut self, ids: &[u32], rows: Rows) -> Result<()> { self.prefill(ids, rows).map(drop) }
    /// How many tokens of `ids` `resume` would keep.
    fn reusable(&self, ids: &[u32]) -> usize {
        let t = self.toks();
        if t.len() < ids.len() && ids.starts_with(t) { t.len() } else { 0 }
    }
    /// Makes the sequence the longest prefix of `ids` it can go back to, and returns its length; with the logits
    /// after it when that is all of `ids`.
    fn resume(&mut self, ids: &[u32]) -> (usize, Option<Vec<f32>>) {
        let n = self.reusable(ids);
        if n == 0 { self.reset(); }
        (n, None)
    }
    /// The sequence is at the start of a turn, or with `logits` at the end of its prompt: a point `resume` may want.
    fn mark(&mut self, _logits: Option<&[f32]>) {}
    /// Reads `id` and drafts after it, at most `room` tokens in all. `None`: nothing to draft, nothing was read.
    fn draft(&mut self, _id: u32, _room: usize, _eos: &[u32], _smp: &mut Sampler) -> Result<Option<Drafted>> { Ok(None) }
    fn drafts(&self) -> Drafts { None }
    /// Up to `n` more sequences on the same weights, as many as fit. None: one request at a time.
    fn slots(&mut self, _n: usize) -> Vec<Self> { vec![] }
    /// `step` for several sequences. An error leaves all of them empty.
    fn step_batch(slots: &mut [&mut Self], ids: &[u32]) -> Result<Vec<Vec<f32>>> {
        let r = slots.iter_mut().zip(ids).map(|(m, &t)| m.step(t)).collect();
        if Result::is_err(&r) { for m in slots { m.reset(); } }
        r
    }
    /// A reply ended: the moment to save statistics.
    fn finished(&mut self) {}
    /// The request's effort, for models that take it outside the prompt.
    fn set_effort(&mut self, _effort: Option<&str>, _think: bool) {}
    /// Layers with experts, experts a layer and experts in slabs that the expert cache does not count, for `bench`.
    fn experts(&self) -> Option<(usize, usize, usize)> { None }
    /// What `check` says of the model.
    fn describe(&self) -> String;
}

/// What a prompt is rendered from.
pub struct Turn<'q> {
    pub msgs: &'q [Msg],
    pub tools: &'q [Json],
    pub think: bool,
    /// The request said so itself (`think` is the server's default otherwise).
    pub think_set: bool,
    pub effort: Option<&'q str>,
    pub preserve: Option<bool>,
}

/// Tool calls as (name, JSON arguments).
pub type Calls = Vec<(String, String)>;

/// An architecture: loading, prompt text and reply text.
pub trait Arch: Default + Send + Sync + 'static {
    type Model<'a>: Model + 'a;
    /// The `general.architecture` names it answers to.
    const NAMES: &'static [&'static str];
    /// A raw prompt (`generate`) starts with BOS and may hold special tokens.
    const RAW_BOS: bool = false;
    /// The tag that starts the tool calls of a reply, which is not sent as text. Empty: the reply splitter finds them.
    fn call_tag(&self) -> &'static str { "" }
    /// Prompt tokens the forward reads at once unless the user says otherwise.
    const CHUNK: usize = 1024;
    const TOOLS: bool = true;
    const VIDEO: bool = false;

    /// What the text of this file needs besides the architecture's name, such as its own template.
    fn open(_g: &Gguf, _o: &Opts) -> Result<Self> { Ok(Self::default()) }
    fn load<'a>(g: &'a Gguf, tok: &Tokenizer, o: &Opts) -> Result<Self::Model<'a>>;
    /// The chat template. Each image is `chat::IMAGE_MARK` in the text.
    fn render(&self, t: &Turn) -> Result<String>;
    /// What stands for an image in a raw prompt, with the tokens the template puts around one.
    fn raw_image(&self) -> String { crate::chat::IMAGE_MARK.into() }
    /// `rustingstrata check`: every tensor is there. For weights too large to load just for that, override it.
    fn check(g: &Gguf) -> Result<String> { Ok(Self::load(g, &Tokenizer::from_gguf(g)?, &Opts::default())?.describe()) }
    /// The calls in the reply's text and the text before them.
    fn calls(&self, _text: &str, _tools: &[Json]) -> Option<(String, Calls)> { None }
    /// Calls from the bodies a splitter collected (`Part::Call`).
    fn body_calls(&self, _bodies: &[String], _tools: &[Json]) -> Option<Calls> { None }
    /// The tags around the reasoning in reply text.
    fn think_tags(&self) -> Option<Tags> { Some(Tags { open: "<think>", close: "</think>" }) }
    /// Splits a reply into reasoning, text and calls; `open`: the reply starts inside the reasoning.
    fn reply(&self, _tok: &Tokenizer, open: bool) -> Box<dyn Reply> { Box::new(TagReply::new(self.think_tags(), open)) }
    /// The prompt ends inside the reasoning.
    fn opens_think(&self, prompt: &str, _msgs: &[Msg]) -> bool {
        self.think_tags().is_some_and(|t| prompt.trim_end().ends_with(t.open))
    }
    /// The tokens a thinking budget, a forced call or a grammar needs.
    fn marks(&self, tok: &Tokenizer) -> Marks {
        Marks { close: self.think_tags().and_then(|t| tok.encode(t.close).ok()).unwrap_or_default(), ..Default::default() }
    }
    fn stops(&self, tok: &Tokenizer) -> Vec<u32> { tok.eos_ids() }
    /// The tokens of an image in a prompt. None: no image input.
    fn image_tokens(&self, _tok: &Tokenizer) -> Option<Result<ImageTokens>> { None }
    /// The projector `--mmproj` must be.
    fn projector(_kind: crate::vision::ProjectorKind) -> bool { true }
    /// Held while an image is encoded, for the VRAM it needs.
    fn encoder_room() -> Option<Box<dyn std::any::Any>> { None }
    /// The model can take images at all (weights that lack the routing for them cannot).
    fn takes_images(_m: &Self::Model<'_>) -> bool { true }
    /// The thinking budget of a request that sets none, for a reply of at most `n` tokens.
    fn budget(&self, _q: &crate::serve::ChatRequest, server: usize, _n: usize) -> usize { server }
}

/// Runs `$body` with `$A` as the [`Arch`] named `$arch` (`general.architecture`): `Some` of its value, or `None` for a model of
/// the main engine. This list is the only place that names the architectures.
#[macro_export]
macro_rules! with_arch {
    ($arch:expr, $A:ident => $body:expr) => {
        $crate::with_arch!(@ $arch, $A => $body,
            $crate::deepseek::DeepSeek, $crate::gemma4::Gemma4, $crate::glm::Glm, $crate::hy4::Hy4, $crate::kolibri::Kolibri,
            $crate::gigachat4::GigaChat4, $crate::inkling2::Inkling2, $crate::raon::Raon, $crate::nemochonk::NemoChonk, $crate::muse_glimmer::Muse)
    };
    (@ $arch:expr, $A:ident => $body:expr, $($t:ty),+) => {{
        let arch: &str = $arch;
        $(if <$t as $crate::engine::Arch>::NAMES.contains(&arch) { type $A = $t; Some($body) } else)+ { None }
    }};
}

/// Whether `arch` runs on this module and not on the main engine.
pub fn runs(arch: &str) -> bool { with_arch!(arch, A => { let _ = A::NAMES; }).is_some() }

/// The parts of [`Model`] that are the same for a forward with `cfg.{n_ctx, n_vocab, n_embd, n_layer, n_expert, n_used}`,
/// `toks` and `reset`.
#[macro_export]
macro_rules! model_basics {
    ($name:literal, $chunk:expr) => {
        fn toks(&self) -> &[u32] { &self.toks }
        fn ctx(&self) -> usize { self.cfg.n_ctx }
        fn dims(&self) -> (usize, usize) { (self.cfg.n_vocab, self.cfg.n_embd) }
        fn reset(&mut self) { Self::reset(self) }
        fn chunk(&self) -> usize { $crate::engine::chunk($chunk) }
        fn experts(&self) -> Option<(usize, usize, usize)> { Some((self.cfg.n_layer, self.cfg.n_expert, 0)) }
        fn describe(&self) -> String {
            format!("{}: {} layers, {} experts ({} used)", $name, self.cfg.n_layer, self.cfg.n_expert, self.cfg.n_used)
        }
    };
}
pub use crate::model_basics as basics;

/// Prompt tokens a forward reads at once: the user's choice, else `default`, or 1 while layer outputs are recorded.
pub fn chunk(default: usize) -> usize {
    crate::settings::get().chunk.filter(|&n| n > 0).unwrap_or(if crate::settings::recording() { 1 } else { default })
}

/// The logits after `ids`: `feed(m, chunk, last)` reads them in chunks of `chunk(default)`, the last token on its own with
/// `last` set, which asks for its logits. A chunk reads each routed expert once, so where RAM does not hold the
/// experts a larger one means less disk traffic a token.
pub fn in_chunks<M>(m: &mut M, ids: &[u32], default: usize, mut feed: impl FnMut(&mut M, &[u32], bool) -> Vec<f32>) -> Vec<f32> {
    let Some(end) = ids.len().checked_sub(1) else { return vec![] };
    for c in ids[..end].chunks(chunk(default)) { feed(m, c, false); crate::term::prefilled(c.len()); }
    feed(m, &ids[end..], true)
}

/// How an architecture wants `deepseek::mat` to use the GPUs.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Place {
    /// Share of the free VRAM for weights and experts, one for each card or one for all.
    pub share: Option<&'static str>,
    /// Experts stay where they were first put.
    pub fixed: bool,
    /// Layers whose expert pages are read ahead from the file.
    pub prefetch: Option<usize>,
    /// The weights that are not experts stay on the first card.
    pub plain_first: bool,
}

pub fn use_gpu() { place(Place::default()) }

/// How this architecture uses the GPU, unless the user keeps it off the GPU.
pub fn place(p: Place) {
    crate::settings::update(|s| { s.gpu.get_or_insert(true); s.place = p; });
}
