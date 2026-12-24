//! The one driver of every model that has its own forward: `generate`, `chat`, `serve`, `score` and `bench` work on
//! the two traits here. A new architecture implements [`Model`] (its sequence state) and [`Arch`] (how it is loaded and how
//! its text looks) and gets sampling, grammars, tools, images, prefix reuse, drafts and `--parallel` from this module.
//! Everything with a default body is optional: override it only where the architecture needs or gains something.
pub mod dflash;
pub mod draft;
pub(crate) mod forward;
pub(crate) mod hybrid;
pub mod kv;
pub mod moe;
pub mod ngram;
pub mod overlap;
mod prompt;
mod reply;
pub(crate) mod rows;
mod run;
mod sched;
mod serve;
pub mod slots;
pub mod split;
mod steer;
#[cfg(test)]
mod tests;

pub use prompt::{Frame, ImageTokens, Images, Media, Prompt, Rows};
pub use reply::{Part, Pieces, Reply, Sink, TagReply, Tags};
#[cfg(test)]
pub(crate) use run::read_part;
pub use run::{Attached, chat, decode, generate, greedy};
pub use serve::{Host, SlotOp, host};
pub use steer::{Marks, Steer};

use crate::{text::{chat::{Json, Msg}, tokenizer::Tokenizer}, files::gguf::Gguf, cpu::ops::Sampler};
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
    pub ngram: crate::engine::ngram::NgramConfig,
    /// Tokens the model's own draft head proposes a step (0: off).
    pub mtp: usize,
    /// Prompt tokens read at once, when set.
    pub chunk: Option<usize>,
    /// Context to load for, when it must differ from the model's own limit (0: that limit).
    pub ctx: usize,
    /// Sequences that will run at once.
    pub parallel: usize,
    /// The model answers a server's requests.
    pub serving: bool,
    /// Every option of the command and the model's file, for a loader with more to choose.
    pub flags: std::sync::Arc<crate::app::options::Engine>,
    pub model: PathBuf,
}

impl Default for Opts {
    fn default() -> Self {
        Opts { sampler: Sampler::greedy(), seed: None, think: true, effort: None, thinking_budget: 0, mmproj: None, draft_model: None,
            ngram: Default::default(), mtp: 0, chunk: None, ctx: 0, parallel: 1,
            serving: false, flags: Default::default(), model: PathBuf::new() }
    }
}

/// Tokens that went through [`Model::draft`]: `toks` follow the token given to it. With `logits`, all of `toks` are in the
/// sequence and these are the logits after the last one; without, the model has picked the last one itself and
/// not read it yet.
pub struct Drafted { pub toks: Vec<u32>, pub logits: Option<Vec<f32>> }

/// Drafts proposed and accepted since the load, with their label.
pub type Drafts = Option<(&'static str, usize, usize)>;

/// A prompt that a sequence is about to read. The first `sys` tokens are the system prompt and the first `keep` the
/// history, which the next turn repeats (0: not known); neither ends inside an image.
#[derive(Clone, Copy)]
pub struct Want<'p> { pub prompt: &'p Prompt, pub owner: u64, pub sys: usize, pub keep: usize }

/// Where a sequence is in its prompt: points a later prompt may come back to.
#[derive(Clone, Copy)]
pub enum Mark<'l> { Start, System, History, End(&'l [f32]) }

/// A sequence's next token for [`Model::step_batch`]; `greedy`: only the likeliest token after it is wanted.
#[derive(Clone, Copy)]
pub struct Ask { pub id: u32, pub greedy: bool }

/// What follows a token: the logits, or the likeliest token for a greedy [`Ask`].
/// `Wait`: this sequence did not run and is asked again. `Failed`: this one alone is lost.
pub enum Next { Logits(Vec<f32>), Token(u32), Wait, Failed(anyhow::Error) }

/// Runs an image encode with (if it can) that many bytes of VRAM free.
pub type Room<'m> = Box<dyn Fn(usize, &mut dyn FnMut() -> Result<()>) -> Result<()> + Send + Sync + 'm>;

/// The expert cache's counters since the load.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ExpertStats {
    pub hits: usize,
    pub misses: usize,
    pub swaps: usize,
    pub resident: usize,
    pub total: usize,
    pub bytes_per_token: usize,
    /// There is an expert cache.
    pub cached: bool,
    /// It holds every expert, and the forward knows.
    pub all_fast: bool,
}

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
    /// The model keeps states of several conversations and knows their owners and images itself. Otherwise a sequence is
    /// reused only for the client and the images it was filled with.
    const SAVES: bool = false;
    /// `reusable` for a prompt with its owner and marks.
    fn saved(&self, w: &Want) -> usize { self.reusable(&w.prompt.ids) }
    /// `resume` for a prompt with its owner and marks. An error leaves the sequence empty.
    fn open(&mut self, w: &Want) -> Result<(usize, Option<Vec<f32>>)> { Ok(self.resume(&w.prompt.ids)) }
    /// The sequence is at a point that `open` may want again.
    fn mark(&mut self, _at: Mark) -> Result<()> { Ok(()) }
    /// Makes room for the next part of the prompt that `open` began. False: there is none until another sequence ends.
    fn prepare(&mut self) -> Result<bool> { Ok(true) }
    /// `chunk` while other replies wait for their next token.
    fn chunk_shared(&self) -> usize { self.chunk().min(512) }
    /// `draft` never takes `Sampler::ban`, as `draft::run` sees to. Without it such a reply gets no drafts.
    const BANS: bool = false;
    /// Reads `id` and drafts after it, at most `room` tokens in all. `None`: nothing to draft, nothing was read.
    fn draft(&mut self, _id: u32, _room: usize, _eos: &[u32], _smp: &mut Sampler) -> Result<Option<Drafted>> { Ok(None) }
    fn drafts(&self) -> Drafts { None }
    /// Up to `n` more sequences on the same weights, as many as fit. None: one request at a time.
    fn slots(&mut self, _n: usize) -> Vec<Self> { vec![] }
    /// `step` for several sequences. An error leaves all of them empty.
    fn step_batch(slots: &mut [&mut Self], asks: &[Ask]) -> Result<Vec<Next>> {
        forward::batch(slots, asks, |_, _| Ok(None), |m, a| m.step(a.id).map(Next::Logits), |_, _, _| {})
    }
    /// Reads the first few of these whole prompts, opened and not yet read, together where that is faster than one by one.
    /// Returns the logits of those it read, none if it reads none: `toks` tells what a sequence still holds then.
    fn read_batch(_slots: &mut [&mut Self], _wants: &[Want]) -> Result<Vec<Vec<f32>>> { Ok(vec![]) }
    /// A reply of `n` tokens ended, `by_model` with its end token: the moment to keep its state and save statistics.
    fn finished(&mut self, _n: usize, _by_model: bool) { if let Some(c) = crate::experts::served() { c.rest(); } }
    /// The request's effort, for models that take it outside the prompt.
    fn set_effort(&mut self, _effort: Option<&str>, _think: bool) {}
    /// Layers with experts, experts a layer and experts in slabs that the expert cache does not count, for `bench`.
    fn experts(&self) -> Option<(usize, usize, usize)> { None }
    fn expert_stats(&self) -> Option<ExpertStats> { crate::experts::served().map(|c| c.stats()) }
    /// The backend, the name of the card or cards and their VRAM in use and in total.
    fn device(&self) -> (String, String, Option<(u64, u64)>) {
        crate::tensor::mat::dev_stats().map_or(("cpu".into(), String::new(), None), |(b, d, v)| (b.into(), d, v))
    }
    /// What image encodes run in.
    fn encoder_room<'m>(&self) -> Room<'m> where Self: 'm { Box::new(|_, f| { let _room = crate::experts::image_room(); f() }) }
    /// Saves, restores or erases the sequence's state for `owner`. `None`: it cannot.
    fn slot_file(&mut self, _op: &SlotOp, _owner: u64) -> Option<Result<serde_json::Value>> { None }
    /// Leaves this many bytes of VRAM to other programs (`None`: takes them back). `None`: it cannot.
    fn reserve_vram(&mut self, _bytes: Option<usize>) -> Option<Result<serde_json::Value>> { None }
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
    fn load<'a>(g: &'a Gguf, tok: &'a Tokenizer, o: &Opts) -> Result<Self::Model<'a>>;
    /// The chat template. Each image is `chat::IMAGE_MARK` in the text.
    fn render(&self, t: &Turn) -> Result<String>;
    /// The parts of that text that other chats and the next turn repeat: the system prompt, and all but the start of the
    /// reply. Empty where not known. A model marks its state there. By default the first is what two chats with other
    /// questions share, when it is long enough to be worth a mark.
    fn stable(&self, t: &Turn) -> Result<(String, String)> {
        let system = t.msgs.iter().take_while(|m| m.role == "system" || m.role == "developer").count();
        let ask = |q: &str| self.render(&Turn { msgs: &[&t.msgs[..system], &[Msg::new("user", q)]].concat(), ..*t }).unwrap_or_default();
        let (mut a, b) = (ask("A"), ask("B"));
        let same = a.char_indices().zip(b.chars()).find(|((_, x), y)| x != y).map_or(0, |((i, _), _)| i);
        a.truncate(if same < 256 { 0 } else { same });
        Ok((a, String::new()))
    }
    /// What stands for an image in a raw prompt, with the tokens the template puts around one.
    fn raw_image(&self) -> String { crate::text::chat::IMAGE_MARK.into() }
    /// `rustingstrata check`: every tensor is there. For weights too large to load just for that, override it.
    fn check(g: &Gguf) -> Result<String> { let tok = Tokenizer::from_gguf(g)?;
        let m = Self::load(g, &tok, &Opts::default())?;
        Ok(m.describe()) }
    /// The calls in the reply's text and the text before them.
    fn calls(&self, _text: &str, _tools: &[Json]) -> Option<(String, Calls)> { None }
    /// Of a reply that broke off inside a later call: the finished ones.
    fn finished_calls(&self, _text: &str, _tools: &[Json]) -> Option<(String, Calls)> { None }
    /// The calls of a reply that is still being written, each with a prefix of its arguments, for a stream.
    fn partial_calls(&self, _text: &str, _tools: &[Json]) -> Calls { vec![] }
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
    /// A video for a prompt of at most `ctx` tokens.
    fn video(p: &crate::vision::VisionProjector, src: &crate::vision::VideoSource, ctx: usize) -> Result<Media> { prompt::frames(p, src, ctx) }
    /// The model can take images at all (weights that lack the routing for them cannot).
    fn takes_images(_m: &Self::Model<'_>) -> bool { true }
    /// The `reasoning_effort` levels that make a difference, the one without thinking first and the default or highest last.
    fn efforts(&self, _g: &Gguf) -> Vec<String> { levels("none high") }
    /// The thinking budget of a request that sets none, for a reply of at most `n` tokens.
    fn budget(&self, _q: &crate::server::http::ChatRequest, server: usize, _n: usize) -> usize { server }
}

/// A list of effort levels.
pub fn levels(s: &str) -> Vec<String> { s.split(' ').map(String::from).collect() }

/// Runs `$body` with `$A` as the [`Arch`] named `$arch` (`general.architecture`): `Some` of its value, or `None` for an unknown
/// one. This list is the only place that names the architectures.
#[macro_export]
macro_rules! with_arch {
    ($arch:expr, $A:ident => $body:expr) => {
        $crate::with_arch!(@ $arch, $A => $body,
            $crate::models::deepseek::DeepSeek, $crate::models::gemma4::Gemma4, $crate::models::glm::Glm, $crate::models::hy4::Hy4, $crate::models::kolibri::Kolibri,
            $crate::models::gigachat4::GigaChat4, $crate::models::inkling2::Inkling2, $crate::models::raon::Raon, $crate::models::nemochonk::NemoChonk, $crate::models::muse_glimmer::Muse, $crate::models::qwen::Qwen, $crate::models::kazet::Kaze)
    };
    (@ $arch:expr, $A:ident => $body:expr, $($t:ty),+) => {{
        let arch: &str = $arch;
        $(if <$t as $crate::engine::Arch>::NAMES.contains(&arch) { type $A = $t; Some($body) } else)+ { None }
    }};
}

/// Whether there is an architecture of this name.
pub fn runs(arch: &str) -> bool { with_arch!(arch, A => { let _ = A::NAMES; }).is_some() }

/// The parts of [`Model`] that are the same for a forward with `cfg.{n_ctx, n_vocab, n_embd, n_layer, n_expert, n_used}`,
/// that is a [`kv::Sequence`].
#[macro_export]
macro_rules! model_basics {
    ($name:literal, $chunk:expr) => {
        $crate::engine_sequence!(self, forks);
        fn ctx(&self) -> usize { self.cfg.n_ctx }
        fn dims(&self) -> (usize, usize) { (self.cfg.n_vocab, self.cfg.n_embd) }
        fn chunk(&self) -> usize { $crate::engine::chunk($chunk) }
        fn experts(&self) -> Option<(usize, usize, usize)> { Some((self.cfg.n_layer, self.cfg.n_expert, 0)) }
        fn describe(&self) -> String {
            format!("{}: {} layers, {} experts ({} used)", $name, self.cfg.n_layer, self.cfg.n_expert, self.cfg.n_used)
        }
    };
}
pub use crate::model_basics as basics;
pub use kv::sequence;

/// Prompt tokens a forward reads at once: the user's choice, else `default`, or 1 while layer outputs are recorded.
pub fn chunk(default: usize) -> usize {
    crate::settings::get().chunk.filter(|&n| n > 0).unwrap_or(if crate::settings::recording() { 1 } else { default })
}

/// The logits after `ids`: `feed(m, chunk, last)` reads them in chunks of `chunk(default)`, the last token on its own with
/// `last` set, which asks for its logits. A chunk reads each routed expert once, so where RAM does not hold the
/// experts a larger one means less disk traffic a token.
pub fn in_chunks<M>(m: &mut M, ids: &[u32], default: usize, mut feed: impl FnMut(&mut M, &[u32], bool) -> Vec<f32>) -> Vec<f32> {
    forward::prompt(ids, chunk(default), forward::Tail::Separate, |c, part| {
        let out = feed(m, c, part.last);
        if !part.last { crate::app::term::prefilled(c.len()); }
        out
    })
}

/// How an architecture wants `tensor::mat` to use the GPUs.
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
