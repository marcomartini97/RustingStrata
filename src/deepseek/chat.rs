//! DeepSeek-V4.1 on the shared engine.
use super::forward::{DsModel, IMAGE};
use crate::{chat::{Json, Template, IMAGE_MARK}, engine::{self, Arch, Calls, ImageTokens, Opts, Rows, Turn}, gguf::Gguf, tokenizer::Tokenizer};

#[derive(Default)]
pub struct DeepSeek;

impl engine::Model for DsModel<'_> {
    fn toks(&self) -> &[u32] { &self.toks }
    fn ctx(&self) -> usize { crate::ctx_limit(self.cfg.n_ctx_train) }
    fn dims(&self) -> (usize, usize) { (self.cfg.n_vocab, self.cfg.n_embd) }
    fn reset(&mut self) { Self::reset(self) }
    fn prefill(&mut self, ids: &[u32], rows: Rows) -> anyhow::Result<Vec<f32>> {
        let r = self.prefill_images(ids, rows.list());
        if r.is_err() { Self::reset(self); }
        r
    }
    fn step(&mut self, id: u32) -> anyhow::Result<Vec<f32>> { Ok(Self::step(self, id)) }
    fn chunk(&self) -> usize { self.chunk_limit(self.toks.len()) }
    // Snapshots at the turns: a regenerated or edited reply continues from the last one its prompt shares.
    fn reusable(&self, ids: &[u32]) -> usize { Self::reusable(self, ids) }
    fn resume(&mut self, ids: &[u32]) -> (usize, Option<Vec<f32>>) { Self::resume(self, ids) }
    fn mark(&mut self, at: engine::Mark) -> anyhow::Result<()> {
        match at { engine::Mark::Start => Self::mark(self, None), engine::Mark::End(l) => Self::mark(self, Some(l)), _ => {} }
        Ok(())
    }
    fn slots(&mut self, n: usize) -> Vec<Self> { (0..n).map(|_| self.new_slot()).collect() }
    fn finished(&mut self, _: usize, _: bool) { self.save_lookup() }
    fn experts(&self) -> Option<(usize, usize, usize)> { Some((self.cfg.n_layer, self.cfg.n_expert, 0)) }
    fn describe(&self) -> String { describe(&self.cfg) }
}

fn describe(c: &super::DsConfig) -> String { format!("deepseek41: {} layers, {} experts ({} used)", c.n_layer, c.n_expert, c.n_used) }

impl Arch for DeepSeek {
    type Model<'a> = DsModel<'a>;
    const NAMES: &'static [&'static str] = &["deepseek41"];
    const CHUNK: usize = 512;
    fn call_tag(&self) -> &'static str { crate::chat::DS_CALLS }
    /// Without `--device` it runs on every CUDA device: a second card adds VRAM for the expert cache.
    fn load<'a>(g: &'a Gguf, _: &'a Tokenizer, o: &Opts) -> anyhow::Result<DsModel<'a>> {
        engine::use_gpu();
        let cuda = crate::settings::get().backend.as_deref().is_none_or(|b| b == "cuda");
        if cuda && crate::settings::get().devices.is_empty()
            && let Some(v) = default_devices(crate::cuda::device_uuids().len()) { crate::settings::update(|s| s.devices = v) }
        let mut m = DsModel::for_inference(g)?;
        m.chunk = o.chunk;
        Ok(m)
    }
    fn check(g: &Gguf) -> anyhow::Result<String> {
        let c = super::DsConfig::from_gguf(g)?;
        c.validate(g)?;
        Ok(describe(&c))
    }
    fn render(&self, t: &Turn) -> anyhow::Result<String> { Ok(Template::Ds.render(t.msgs, t.tools, t.think, t.preserve.unwrap_or(true), true)) }
    fn calls(&self, text: &str, tools: &[Json]) -> Option<(String, Calls)> { Template::Ds.parse_calls(text, tools) }
    fn raw_image(&self) -> String { format!("{IMAGE_MARK}\n\n") }
    /// An image row is never a vocabulary lookup: `IMAGE` is no token of the vocabulary.
    fn image_tokens(&self, _: &Tokenizer) -> Option<anyhow::Result<ImageTokens>> { Some(Ok(ImageTokens { before: None, soft: IMAGE, after: None })) }
    fn projector(kind: crate::vision::ProjectorKind) -> bool { kind == crate::vision::ProjectorKind::DeepSeek41V }
    fn takes_images(m: &DsModel) -> bool { m.supports_images() }
}

/// --device for `n` CUDA devices: all of them, or None (the default device 0) for fewer than two.
fn default_devices(n: usize) -> Option<Vec<usize>> { (n > 1).then(|| (0..n).collect()) }

#[test]
fn every_cuda_device_by_default() {
    assert_eq!(default_devices(0), None);
    assert_eq!(default_devices(1), None);
    assert_eq!(default_devices(2), Some(vec![0, 1]));
    assert_eq!(default_devices(4), Some(vec![0, 1, 2, 3]));
}
