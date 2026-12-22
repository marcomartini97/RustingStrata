//! Gemma 4: sliding-window + full attention, dense FFN beside routed experts (or dense-only when the model has
//! no router), final logit softcapping. CPU reference forward mirroring llama.cpp `gemma4.cpp`; matvecs go to the
//! GPU unless the CPU is asked for (see `Gemma4::load`).
use crate::{engine::{self, Arch, ImageTokens, Opts, Place, Rows, Tags, Turn}, gguf::Gguf, tokenizer::Tokenizer};
use anyhow::{Context, ensure};

pub mod forward;

pub struct Gemma4Config {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_vocab: usize,
    /// per layer (the E models double it in their later layers)
    pub n_ff: Vec<usize>,
    pub n_expert: usize,
    pub n_used: usize,
    pub n_ff_exp: usize,
    pub eps: f32,
    pub softcap: f32,
    pub window: usize,
    pub n_ctx_train: usize,
    /// per layer: sliding-window layer?
    pub swa: Vec<bool>,
    pub n_kv: Vec<usize>,
    pub hd_swa: usize,
    pub hd_full: usize,
    pub base_swa: f32,
    pub base_full: f32,
    /// layers from this one on reuse the K/V of an earlier layer (`kv_src`); `n_layer` when none do
    pub kv_from: usize,
    /// width of each layer's slice of the per-layer embeddings (E2B/E4B), 0 when the model has none
    pub n_embd_pl: usize,
}

impl Gemma4Config {
    pub fn from_gguf(g: &Gguf) -> anyhow::Result<Gemma4Config> {
        let arch = g.get("general.architecture")?.as_str().unwrap_or("");
        ensure!(arch == "gemma4", "architecture '{arch}' is not gemma4");
        let k = |s: &str| format!("gemma4.{s}");
        let u = |s: &str| -> anyhow::Result<usize> { Ok(g.get(&k(s))?.as_u64().with_context(|| k(s))? as usize) };
        let f = |s: &str| -> anyhow::Result<f32> { g.get(&k(s))?.as_f32().with_context(|| k(s)) };
        let n_layer = u("block_count")?;
        // a per-layer array, or one value for every layer (the E models store head_count_kv and the 26B
        // feed_forward_length that way)
        let arr = |s: &str| -> anyhow::Result<Vec<usize>> {
            let v = g.get(&k(s))?;
            match v.as_arr() {
                Some(a) => a.iter().map(|v| v.as_u64().map(|x| x as usize).with_context(|| k(s))).collect(),
                None => Ok(vec![v.as_u64().with_context(|| k(s))? as usize; n_layer]),
            }
        };
        let swa: Vec<bool> = arr("attention.sliding_window_pattern")?.into_iter().map(|b| b != 0).collect();
        let n_kv = arr("attention.head_count_kv")?;
        let n_ff = arr("feed_forward_length")?;
        ensure!(swa.len() == n_layer && n_kv.len() == n_layer && n_ff.len() == n_layer, "per-layer arrays do not match block_count");
        let shared = u("attention.shared_kv_layers").unwrap_or(0);
        ensure!(shared == 0 || shared + 2 <= n_layer, "{shared} shared-KV layers of {n_layer}");
        let kv_from = n_layer - shared;
        let emb = g.tensors.get("token_embd.weight").context("missing token_embd.weight")?;
        Ok(Gemma4Config {
            n_layer,
            n_embd: u("embedding_length")?,
            n_head: u("attention.head_count")?,
            n_vocab: emb.dims[1] as usize,
            n_ff,
            n_expert: u("expert_count").unwrap_or(0),
            n_used: u("expert_used_count").unwrap_or(0),
            n_ff_exp: u("expert_feed_forward_length").unwrap_or(0),
            eps: f("attention.layer_norm_rms_epsilon")?,
            softcap: f("final_logit_softcapping").unwrap_or(0.0),
            window: u("attention.sliding_window")?,
            n_ctx_train: u("context_length")?,
            swa,
            n_kv,
            hd_swa: u("attention.key_length_swa")?,
            hd_full: u("attention.key_length")?,
            base_swa: f("rope.freq_base_swa")?,
            base_full: f("rope.freq_base")?,
            kv_from,
            n_embd_pl: u("embedding_length_per_layer_input").unwrap_or(0),
        })
    }
    pub fn hd(&self, il: usize) -> usize { if self.swa[il] { self.hd_swa } else { self.hd_full } }
    /// The layer whose K/V cache layer `il` attends to: its own, or for a shared-KV layer the last layer of the
    /// same kind (sliding or full) before them, as llama.cpp maps them.
    pub fn kv_src(&self, il: usize) -> usize {
        if il < self.kv_from { il } else { self.kv_from - if self.swa[il] { 2 } else { 1 } }
    }
}

/// Gemma 4 chat template for plain text messages: `<bos>` is added by the caller. Roles: system, user,
/// assistant (rendered as `model`). Matches the model's `tokenizer.chat_template` for no tools.
pub fn chat_prompt(msgs: &[(&str, &str)], think: bool) -> String {
    let mut s = String::new();
    let first_system = msgs.first().is_some_and(|(r, _)| *r == "system" || *r == "developer");
    if think || first_system {
        s.push_str("<|turn>system\n");
        if think { s.push_str("<|think|>\n"); }
        if first_system { s.push_str(msgs[0].1.trim()); }
        s.push_str("<turn|>\n");
    }
    for (role, text) in if first_system { &msgs[1..] } else { msgs } {
        let r = if *role == "assistant" { "model" } else { role };
        let text = if r == "model" { strip_thinking(text) } else { text.trim().to_string() };
        s.push_str(&format!("<|turn>{r}\n{text}<turn|>\n"));
    }
    s.push_str("<|turn>model\n");
    if !think { s.push_str("<|channel>thought\n<channel|>"); }
    s
}

/// Remove thinking blocks from an assistant message before it is fed back, like the template's `strip_thinking`.
fn strip_thinking(text: &str) -> String {
    let mut out = String::new();
    for part in text.split("<channel|>") {
        if let Some((before, _)) = part.split_once("<|channel>") { out.push_str(before); } else { out.push_str(part); }
    }
    out.trim().to_string()
}

#[derive(Default)]
pub struct Gemma4;

impl engine::Model for forward::Gemma4Model<'_> {
    fn toks(&self) -> &[u32] { &self.toks }
    fn ctx(&self) -> usize { crate::ctx_limit(self.cfg.n_ctx_train) }
    fn dims(&self) -> (usize, usize) { (self.cfg.n_vocab, self.cfg.n_embd) }
    fn chunk(&self) -> usize { engine::chunk(Gemma4::CHUNK) }
    fn reset(&mut self) { Self::reset(self) }
    fn prefill(&mut self, ids: &[u32], rows: Rows) -> anyhow::Result<Vec<f32>> { Ok(self.prefill_seq(&rows.seq(ids))) }
    fn step(&mut self, id: u32) -> anyhow::Result<Vec<f32>> { Ok(Self::step(self, id)) }
    fn experts(&self) -> Option<(usize, usize, usize)> { Some((self.cfg.n_layer, self.cfg.n_expert, 0)) }
    fn describe(&self) -> String { format!("gemma4: {} layers, {} experts ({} used)", self.cfg.n_layer, self.cfg.n_expert, self.cfg.n_used) }
}

impl Arch for Gemma4 {
    type Model<'a> = forward::Gemma4Model<'a>;
    const NAMES: &'static [&'static str] = &["gemma4"];
    const CHUNK: usize = 256;
    const RAW_BOS: bool = true;
    const TOOLS: bool = false;
    const VIDEO: bool = true;
    fn load<'a>(g: &'a Gguf, _: &'a Tokenizer, _: &Opts) -> anyhow::Result<forward::Gemma4Model<'a>> {
        engine::place(Place { share: Some("0.9"), fixed: true, ..Default::default() });
        forward::Gemma4Model::new(g)
    }
    fn render(&self, t: &Turn) -> anyhow::Result<String> {
        let view: Vec<(&str, &str)> = t.msgs.iter().map(|m| (m.role.as_str(), m.content.as_str())).collect();
        Ok(format!("<bos>{}", chat_prompt(&view, t.think)))
    }
    fn think_tags(&self) -> Option<Tags> { Some(Tags { open: "<|channel>thought\n", close: "<channel|>" }) }
    fn stops(&self, tok: &Tokenizer) -> Vec<u32> {
        let mut e = tok.eos_ids();
        if let Some(t) = tok.token_id("<turn|>") && !e.contains(&t) { e.push(t); }
        e
    }
    /// The soft tokens are fed as the projector's embeddings, unscaled, at ordinary positions, as in llama.cpp.
    fn image_tokens(&self, tok: &Tokenizer) -> Option<anyhow::Result<ImageTokens>> {
        let id = |t: &str| tok.token_id(t).with_context(|| format!("tokenizer has no {t}"));
        Some((|| Ok(ImageTokens { before: Some(id("<|image>")?), soft: id("<|image|>")?, after: Some(id("<image|>")?) }))())
    }
}

#[cfg(test)]
mod chat_tests {
    use super::chat_prompt;

    #[test]
    fn prompt_matches_template() {
        assert_eq!(chat_prompt(&[("user", "Hi")], false), "<|turn>user\nHi<turn|>\n<|turn>model\n<|channel>thought\n<channel|>");
        assert_eq!(chat_prompt(&[("system", "Be brief."), ("user", "Hi")], false),
            "<|turn>system\nBe brief.<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\n<|channel>thought\n<channel|>");
        assert_eq!(chat_prompt(&[("system", "Be brief."), ("user", "Hi")], true),
            "<|turn>system\n<|think|>\nBe brief.<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\n");
        assert_eq!(chat_prompt(&[("user", "Hi")], true),
            "<|turn>system\n<|think|>\n<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\n");
        assert_eq!(
            chat_prompt(&[("user", "Hi"), ("assistant", "<|channel>thought\nsecret\n<channel|>Hello")], false),
            "<|turn>user\nHi<turn|>\n<|turn>model\nHello<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
        );
    }
}
