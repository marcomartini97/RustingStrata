//! Prompts: token ids with the embeddings of the images among them.
use super::Arch;
use crate::{chat::IMAGE_MARK, tokenizer::Tokenizer, vision::{self, VisionProjector}};
use anyhow::{Context, Result, ensure};
use std::{collections::HashMap, path::{Path, PathBuf}, sync::{Arc, Mutex}};

/// Embeddings of the soft (image) tokens of a stretch of prompt, in order.
#[derive(Clone, Copy, Default)]
pub struct Rows<'r> { rows: &'r [Vec<f32>], at: &'r [usize], from: usize }

impl<'r> Rows<'r> {
    pub fn list(&self) -> &'r [Vec<f32>] { self.rows }
    /// `(id, embedding)` for each token, for a forward that takes a prompt that way.
    pub fn seq(&self, ids: &[u32]) -> Vec<(u32, Option<&'r [f32]>)> {
        let mut out: Vec<_> = ids.iter().map(|&t| (t, None)).collect();
        for (r, &p) in self.rows.iter().zip(self.at) { out[p - self.from].1 = Some(r.as_slice()); }
        out
    }
}

/// A prompt: `rows[i]` is the embedding of the soft token at `at[i]`. `images` are the hashes of its images and where
/// each starts, so a cached prefix is reused only with the same pictures.
#[derive(Default)]
pub struct Prompt { pub ids: Vec<u32>, pub rows: Vec<Vec<f32>>, at: Vec<usize>, pub images: Vec<(usize, u64)> }

impl Prompt {
    /// The rows of the tokens `a..b`.
    pub fn rows(&self, a: usize, b: usize) -> Rows<'_> {
        let i = |p| self.at.partition_point(|&x| x < p);
        Rows { rows: &self.rows[i(a)..i(b)], at: &self.at[i(a)..i(b)], from: a }
    }

    /// How many of the first `n` tokens can come from a sequence that holds `cached`: all, or none when an image
    /// that starts in them differs.
    pub fn same_images(&self, n: usize, cached: &[(usize, u64)]) -> bool {
        let inside = |v: &[(usize, u64)]| v.iter().filter(|i| i.0 < n).copied().collect::<Vec<_>>();
        inside(&self.images) == inside(cached)
    }
}

/// The tokens around and in place of an image's embeddings.
pub struct ImageTokens { pub before: Option<u32>, pub soft: u32, pub after: Option<u32> }

/// What one image mark stands for: an image's rows, or a video as its `lead` text and the rows of its frames with a text
/// after each.
pub struct Media { lead: String, frames: Vec<(Vec<Vec<f32>>, String)> }

type Key = (u64, usize);

/// Encodes the images of prompts and keeps the last ones. One is encoded at a time (the encoder's VRAM), and only a
/// request with an image that is not kept waits for that.
pub struct Images { mmproj: Option<PathBuf>, width: usize, kept: Mutex<HashMap<Key, Arc<Media>>>, encoding: Mutex<()> }

const KEEP: usize = 4;

fn hash(s: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    s.hash(&mut h);
    h.finish()
}

impl Images {
    pub fn new(mmproj: Option<PathBuf>, width: usize) -> Images {
        Images { mmproj, width, kept: Mutex::default(), encoding: Mutex::default() }
    }

    /// Opens the projector once, so a wrong `--mmproj` shows at the start and not at the first image.
    pub fn check<A: Arch>(&self) -> Result<()> {
        if let Some(p) = &self.mmproj { self.open::<A>(p)?; }
        Ok(())
    }

    fn open<A: Arch>(&self, p: &Path) -> Result<VisionProjector> {
        let p = VisionProjector::open(p)?;
        ensure!(A::projector(p.cfg().kind), "this model cannot use a {} projector", p.cfg().projector_type);
        vision::validate_projection(p.cfg(), self.width)?;
        Ok(p)
    }

    fn get<A: Arch>(&self, sources: &[&str], ctx: usize) -> Result<Vec<Arc<Media>>> {
        // A panic in an encode leaves both locks usable: the map is only written with finished images.
        let kept = || self.kept.lock().unwrap_or_else(|e| e.into_inner());
        let keys: Vec<Key> = sources.iter().map(|s| (hash(s), ctx * crate::chat::video_source(s).is_some() as usize)).collect();
        let look = || { let k = kept(); keys.iter().map(|h| k.get(h).cloned()).collect::<Vec<_>>() };
        let mut found = look();
        if found.iter().any(Option::is_none) {
            let _one = self.encoding.lock().unwrap_or_else(|e| e.into_inner());
            found = look(); // the request before this one may have had the same image
            let p = self.open::<A>(self.mmproj.as_deref().context("images need a --mmproj")?)?;
            for i in 0..sources.len() {
                if found[i].is_some() { continue; }
                let m = Arc::new(encode::<A>(&p, sources[i], ctx)?);
                for j in i..sources.len() { if keys[j] == keys[i] { found[j] = Some(m.clone()); } }
                let mut k = kept();
                if k.len() >= KEEP { k.clear(); }
                k.insert(keys[i], m);
            }
        }
        Ok(found.into_iter().flatten().collect())
    }

    /// The prompt of `text`, in which each image mark stands for the source at its place. `raw`: a prompt typed by
    /// hand, not a rendered template.
    pub fn prompt<A: Arch>(&self, a: &A, tok: &Tokenizer, text: &str, sources: &[&str], ctx: usize, raw: bool) -> Result<Prompt> {
        let enc = |s: &str, first: bool| if raw && A::RAW_BOS { tok.encode_special(s, first) } else { tok.encode(s) };
        let too_long = |n: usize| crate::serve::too_long(n, ctx);
        let mut out = Prompt::default();
        if sources.is_empty() {
            out.ids = enc(text, true)?;
        } else {
            let t = a.image_tokens(tok).context("this model takes no images")??;
            ensure!(text.matches(IMAGE_MARK).count() == sources.len(), "image placeholder count differs from the number of images");
            for s in sources { ensure!(A::VIDEO || crate::chat::video_source(s).is_none(), "this model takes no video"); }
            let mut parts = text.split(IMAGE_MARK).enumerate().map(|(i, p)| enc(p, i == 0)).collect::<Result<Vec<_>>>()?.into_iter();
            let words: usize = parts.as_slice().iter().map(Vec::len).sum();
            ensure!(words < ctx, "{}", too_long(words));
            out.ids = parts.next().unwrap();
            for ((m, src), rest) in self.get::<A>(sources, ctx)?.iter().zip(sources).zip(parts) {
                out.images.push((out.ids.len(), hash(src)));
                if !m.lead.is_empty() { out.ids.extend(tok.encode(&m.lead)?); }
                for (f, note) in &m.frames {
                    out.ids.extend(t.before);
                    out.at.extend(out.ids.len()..out.ids.len() + f.len());
                    out.ids.extend(std::iter::repeat_n(t.soft, f.len()));
                    out.rows.extend_from_slice(f);
                    out.ids.extend(t.after);
                    if !note.is_empty() { out.ids.extend(tok.encode(note)?); }
                }
                out.ids.extend(rest);
            }
        }
        ensure!(!out.ids.is_empty(), "cannot encode an empty prompt");
        ensure!(out.ids.len() < ctx, "{}", too_long(out.ids.len()));
        Ok(out)
    }
}

fn encode<A: Arch>(p: &VisionProjector, src: &str, ctx: usize) -> Result<Media> {
    let _room = A::encoder_room();
    if let Some(url) = crate::chat::video_source(src) {
        let bytes = vision::load_remote_bytes(url, vision::video::max_video_bytes()).context("video")?;
        let t = std::time::Instant::now();
        // At most half of the context; a longer video gets a lower rate.
        let set = vision::video::encode_frames(p, &vision::VideoSource::Bytes(bytes.into()), vision::video::DEFAULT_FPS, ctx / 2)?;
        crate::say!("video: {} frames at {:.2} fps encoded in {:.1} s", set.frames.len(), set.fps, t.elapsed().as_secs_f64());
        let frames = set.frames.into_iter().map(|(_, rows)| rows).zip(set.marks).collect();
        return Ok(Media { lead: "Video:".into(), frames });
    }
    let img = vision::load_image(src)?;
    let (n, _) = p.count_tokens(img.width() as usize, img.height() as usize)?;
    ensure!(n < ctx, "{}", crate::serve::too_long(n, ctx));
    let (rows, _, _) = vision::encode_image(p, &img)?;
    Ok(Media { lead: String::new(), frames: vec![(rows, String::new())] })
}

/// A typed text with `n` images, `mark` for each: at its `<image>` places, else in front.
pub fn with_images(text: &str, n: usize, mark: &str) -> String {
    if n == 0 { return text.into(); }
    if text.contains("<image>") { return text.replace("<image>", mark); }
    format!("{}{text}", mark.repeat(n))
}

#[test]
fn rows_and_images_of_a_stretch() {
    let p = Prompt { ids: vec![1, 9, 9, 2, 9, 3], rows: vec![vec![0.], vec![1.], vec![2.]], at: vec![1, 2, 4], images: vec![(1, 7), (4, 8)] };
    assert_eq!(p.rows(0, 6).list().len(), 3);
    assert_eq!(p.rows(2, 5).seq(&p.ids[2..5]), [(9, Some(&[1.][..])), (2, None), (9, Some(&[2.][..]))]);
    assert!(p.rows(3, 4).list().is_empty());
    assert!(p.same_images(4, &[(1, 7)]) && p.same_images(1, &[]));
    assert!(!p.same_images(5, &[(1, 7)]) && !p.same_images(4, &[(1, 6)]));
    // An image that only the cached sequence has.
    assert!(!p.same_images(4, &[(1, 7), (3, 8)]));
}
