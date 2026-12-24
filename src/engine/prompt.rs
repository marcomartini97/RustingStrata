//! Prompts: token ids with the embeddings of the images among them.
use super::{Arch, Model, Room};
use crate::{text::{chat::IMAGE_MARK, tokenizer::Tokenizer}, vision::{self, VideoSource, VisionProjector}};
use anyhow::{Context, Result, ensure};
use std::{path::{Path, PathBuf}, sync::{Arc, Mutex}};

/// Embeddings of the soft (image) tokens of a stretch of prompt, in order.
#[derive(Clone, Copy, Default)]
pub struct Rows<'r> { rows: &'r [Vec<f32>], at: &'r [usize], from: usize, whole: Option<&'r Prompt> }

impl<'r> Rows<'r> {
    pub fn list(&self) -> &'r [Vec<f32>] { self.rows }
    /// The prompt they are from, for a forward that needs the shape of its images.
    pub fn prompt(&self) -> Option<&'r Prompt> { self.whole }
    /// `(id, embedding)` for each token, for a forward that takes a prompt that way.
    pub fn seq(&self, ids: &[u32]) -> Vec<(u32, Option<&'r [f32]>)> {
        let mut out: Vec<_> = ids.iter().map(|&t| (t, None)).collect();
        for (r, &p) in self.rows.iter().zip(self.at) { out[p - self.from].1 = Some(r.as_slice()); }
        out
    }
}

/// A prompt: `rows[i]` is the embedding of the soft token at `at[i]`. `images` are the hashes of its images and where
/// each starts, so a cached prefix is reused only with the same pictures; `grids` are the runs of soft tokens (one an image
/// or frame of a video) as start, width and height.
#[derive(Default)]
pub struct Prompt { pub ids: Vec<u32>, pub rows: Vec<Vec<f32>>, at: Vec<usize>, pub images: Vec<(usize, u64)>, pub grids: Vec<(usize, usize, usize)> }

impl Prompt {
    /// The rows of the tokens `a..b`.
    pub fn rows(&self, a: usize, b: usize) -> Rows<'_> {
        let i = |p| self.at.partition_point(|&x| x < p);
        Rows { rows: &self.rows[i(a)..i(b)], at: &self.at[i(a)..i(b)], from: a, whole: Some(self) }
    }

    /// How many tokens at the start are those of `other`, a rendering of only the first part of the same chat (0: it reads
    /// differently, or stops inside an image).
    pub fn starts_with(&self, other: &[u32]) -> usize {
        let n = other.len();
        if n < self.ids.len() && self.ids.starts_with(other) && !self.grids.iter().any(|&(s, x, y)| s < n && n < s + x * y) { n } else { 0 }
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

/// What one image mark stands for: an image's rows, or a video as its `lead` text and its frames.
pub struct Media { pub lead: String, pub frames: Vec<Frame> }

/// The rows of an image or a frame, their grid, and the texts before and after them.
pub struct Frame { pub before: String, pub rows: Vec<Vec<f32>>, pub grid: (usize, usize), pub after: String }

impl Media {
    fn bytes(&self) -> usize { self.frames.iter().flat_map(|f| &f.rows).map(|r| r.len() * 4).sum() }
    /// Its tokens, with `around` for each frame.
    fn count(&self, tok: &Tokenizer, around: usize) -> Result<usize> {
        let mut n = tok.encode(&self.lead)?.len();
        for f in &self.frames { n += tok.encode(&f.before)?.len() + f.rows.len() + around + tok.encode(&f.after)?.len(); }
        Ok(n)
    }
}

type Key = (u64, usize);

/// The encoded images of the last prompts, the newest at the end, up to `KEEP` bytes.
#[derive(Default)]
struct Kept(Vec<(Key, Arc<Media>)>);

impl Kept {
    fn get(&mut self, k: &Key) -> Option<Arc<Media>> {
        let e = self.0.remove(self.0.iter().position(|e| e.0 == *k)?);
        self.0.push(e);
        self.0.last().map(|e| e.1.clone())
    }
    fn put(&mut self, k: Key, m: Arc<Media>, limit: usize) {
        self.0.push((k, m));
        while self.0.len() > 1 && self.0.iter().map(|e| e.1.bytes()).sum::<usize>() > limit { self.0.remove(0); }
    }
}

/// Encodes the images of prompts and keeps the last ones. One is encoded at a time (the encoder's VRAM), and only a
/// request with an image that is not kept waits for that.
pub struct Images<'m> {
    mmproj: Option<PathBuf>,
    width: usize,
    room: Room<'m>,
    kept: Mutex<Kept>,
    encoding: Mutex<()>,
    /// The `--video` of the command line, which `LOCAL_VIDEO` stands for.
    pub video: Option<PathBuf>,
}

const KEEP: usize = 512 << 20;

/// The source of a video file that the user of the command line named. A request cannot: its sources never start so.
pub const LOCAL_VIDEO: &str = "\u{1}video";

fn hash(s: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    s.hash(&mut h);
    h.finish()
}

impl<'m> Images<'m> {
    /// For the model `m`.
    pub fn new<M: Model + 'm>(mmproj: Option<PathBuf>, m: &M) -> Self {
        Images { mmproj, width: m.dims().1, room: m.encoder_room(), video: None, kept: Mutex::default(), encoding: Mutex::default() }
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
        let keys: Vec<Key> = sources.iter().map(|s| (hash(s), ctx * crate::text::chat::video_source(s).is_some() as usize)).collect();
        let look = || { let mut k = kept(); keys.iter().map(|h| k.get(h)).collect::<Vec<_>>() };
        let mut found = look();
        if found.iter().any(Option::is_none) {
            let _one = self.encoding.lock().unwrap_or_else(|e| e.into_inner());
            found = look(); // the request before this one may have had the same image
            let p = self.open::<A>(self.mmproj.as_deref().context("images need a --mmproj")?)?;
            for i in 0..sources.len() {
                if found[i].is_some() { continue; }
                let m = Arc::new(self.encode::<A>(&p, sources[i], ctx)?);
                for j in i..sources.len() { if keys[j] == keys[i] { found[j] = Some(m.clone()); } }
                kept().put(keys[i], m, KEEP);
            }
        }
        Ok(found.into_iter().flatten().collect())
    }

    fn encode<A: Arch>(&self, p: &VisionProjector, src: &str, ctx: usize) -> Result<Media> {
        let t = std::time::Instant::now();
        let mut out = None;
        let video = match crate::text::chat::video_source(src) {
            Some(url) => Some(VideoSource::Bytes(vision::load_remote_bytes(url, vision::video::max_video_bytes()).context("video")?.into())),
            None if src == LOCAL_VIDEO => Some(VideoSource::Path(self.video.clone().context("no --video")?)),
            None => None,
        };
        if let Some(v) = video {
            (self.room)(0, &mut || { out = Some(A::video(p, &v, ctx)?); Ok(()) })?;
            let m = out.context("no video")?;
            crate::say!("video: {} frames, {} tokens, encoded in {:.1} s", m.frames.len(), m.frames.iter().map(|f| f.rows.len()).sum::<usize>(), t.elapsed().as_secs_f64());
            return Ok(m);
        }
        let img = vision::load_image(src)?;
        let (x, y) = p.count_tokens(img.width() as usize, img.height() as usize)?;
        ensure!(x * y < ctx, "{}", crate::server::http::too_long(x * y, ctx));
        let need = if vision::gpu_enabled() { p.vram_bytes(x, y) } else { 0 };
        let mut done = None;
        (self.room)(need, &mut || { done = Some(vision::encode_image(p, &img)?); Ok(()) })?;
        let (rows, x, y) = done.context("no image")?;
        crate::say!("image: {x}x{y} tokens encoded in {:.1} s", t.elapsed().as_secs_f64());
        Ok(Media { lead: String::new(), frames: vec![Frame { before: String::new(), rows, grid: (x, y), after: String::new() }] })
    }

    /// The tokens of the prompt of `text`. An image is only measured; a video is encoded, which its request then finds done.
    pub fn count<A: Arch>(&self, a: &A, tok: &Tokenizer, text: &str, sources: &[&str], ctx: usize) -> Result<usize> {
        let mut n = 0;
        for part in text.split(IMAGE_MARK) { n += tok.encode(part)?.len(); }
        if sources.is_empty() { return Ok(n); }
        let t = a.image_tokens(tok).context("this model takes no images")??;
        let around = t.before.is_some() as usize + t.after.is_some() as usize;
        let p = self.open::<A>(self.mmproj.as_deref().context("images need a --mmproj")?)?;
        for s in sources {
            n += if crate::text::chat::video_source(s).is_some() { self.get::<A>(&[s], ctx)?[0].count(tok, around)? } else {
                let (w, h) = vision::image_dimensions(s)?;
                let (x, y) = p.count_tokens(w, h)?;
                x * y + around
            };
        }
        Ok(n)
    }

    /// The prompt of `text`, in which each image mark stands for the source at its place. `raw`: a prompt typed by
    /// hand, not a rendered template.
    pub fn prompt<A: Arch>(&self, a: &A, tok: &Tokenizer, text: &str, sources: &[&str], ctx: usize, raw: bool) -> Result<Prompt> {
        self.build(a, tok, text, sources, ctx, raw, true)
    }

    /// The token ids of `prompt` alone.
    pub fn ids<A: Arch>(&self, a: &A, tok: &Tokenizer, text: &str, sources: &[&str], ctx: usize) -> Result<Vec<u32>> {
        Ok(self.build(a, tok, text, sources, ctx, false, false)?.ids)
    }

    #[allow(clippy::too_many_arguments)]
    fn build<A: Arch>(&self, a: &A, tok: &Tokenizer, text: &str, sources: &[&str], ctx: usize, raw: bool, rows: bool) -> Result<Prompt> {
        let enc = |s: &str, first: bool| if raw && A::RAW_BOS { tok.encode_special(s, first) } else { tok.encode(s) };
        let too_long = |n: usize| crate::server::http::too_long(n, ctx);
        let mut out = Prompt::default();
        if sources.is_empty() {
            out.ids = enc(text, true)?;
        } else {
            let t = a.image_tokens(tok).context("this model takes no images")??;
            ensure!(text.matches(IMAGE_MARK).count() == sources.len(), "image placeholder count differs from the number of images");
            for s in sources { ensure!(A::VIDEO || crate::text::chat::video_source(s).is_none() && *s != LOCAL_VIDEO, "this model takes no video"); }
            let mut parts = text.split(IMAGE_MARK).enumerate().map(|(i, p)| enc(p, i == 0)).collect::<Result<Vec<_>>>()?.into_iter();
            let words: usize = parts.as_slice().iter().map(Vec::len).sum();
            ensure!(words < ctx, "{}", too_long(words));
            out.ids = parts.next().unwrap();
            for ((m, src), rest) in self.get::<A>(sources, ctx)?.iter().zip(sources).zip(parts) {
                out.images.push((out.ids.len(), hash(src)));
                if !m.lead.is_empty() { out.ids.extend(tok.encode(&m.lead)?); }
                for f in &m.frames {
                    let n = f.rows.len();
                    if !f.before.is_empty() { out.ids.extend(tok.encode(&f.before)?); }
                    out.ids.extend(t.before);
                    out.grids.push((out.ids.len(), f.grid.0, f.grid.1));
                    if rows {
                        out.at.extend(out.ids.len()..out.ids.len() + n);
                        out.rows.extend_from_slice(&f.rows);
                    }
                    out.ids.extend(std::iter::repeat_n(t.soft, n));
                    out.ids.extend(t.after);
                    if !f.after.is_empty() { out.ids.extend(tok.encode(&f.after)?); }
                }
                out.ids.extend(rest);
            }
        }
        ensure!(!out.ids.is_empty(), "cannot encode an empty prompt");
        ensure!(out.ids.len() < ctx, "{}", too_long(out.ids.len()));
        Ok(out)
    }
}

/// A video as frames at a fixed rate with a time after each.
pub(super) fn frames(p: &VisionProjector, src: &VideoSource, ctx: usize) -> Result<Media> {
    // At most half of the context; a longer video gets a lower rate.
    let set = vision::video::encode_frames(p, src, vision::video::DEFAULT_FPS, ctx / 2)?;
    let frames = set.frames.into_iter().zip(set.marks)
        .map(|((_, rows), after)| Frame { before: String::new(), grid: (rows.len(), 1), rows, after }).collect();
    Ok(Media { lead: "Video:".into(), frames })
}

#[test]
fn encoded_images_are_kept_by_size() {
    let m = |n: usize| Arc::new(Media { lead: String::new(), frames: vec![Frame { before: String::new(), rows: vec![vec![0.; n]], grid: (1, 1), after: String::new() }] });
    let mut k = Kept::default();
    for i in 0..3 { k.put((i, 0), m(10), 100); }
    assert!(k.get(&(0, 0)).is_none(), "the oldest went for the third");
    assert!(k.get(&(1, 0)).is_some());
    k.put((3, 0), m(10), 100);
    assert!(k.get(&(2, 0)).is_none() && k.get(&(1, 0)).is_some(), "the one used last stays");
    k.put((4, 0), m(1000), 100);
    assert!(k.get(&(4, 0)).is_some() && k.0.len() == 1, "one is kept however large");
}

/// A typed text with `n` images, `mark` for each: at its `<image>` places, else in front.
pub fn with_images(text: &str, n: usize, mark: &str) -> String {
    if n == 0 { return text.into(); }
    if text.contains("<image>") { return text.replace("<image>", mark); }
    format!("{}{text}", mark.repeat(n))
}

#[test]
fn rows_and_images_of_a_stretch() {
    let p = Prompt { ids: vec![1, 9, 9, 2, 9, 3], rows: vec![vec![0.], vec![1.], vec![2.]], at: vec![1, 2, 4], images: vec![(1, 7), (4, 8)], grids: vec![(1, 2, 1), (4, 1, 1)] };
    assert_eq!(p.rows(0, 6).list().len(), 3);
    assert_eq!(p.rows(2, 5).seq(&p.ids[2..5]), [(9, Some(&[1.][..])), (2, None), (9, Some(&[2.][..]))]);
    assert!(p.rows(3, 4).list().is_empty());
    assert!(p.same_images(4, &[(1, 7)]) && p.same_images(1, &[]));
    assert!(!p.same_images(5, &[(1, 7)]) && !p.same_images(4, &[(1, 6)]));
    assert_eq!([p.starts_with(&[1, 9, 9]), p.starts_with(&[1, 9]), p.starts_with(&[1, 2]), p.starts_with(&p.ids)], [3, 0, 0, 0]);
    // An image that only the cached sequence has.
    assert!(!p.same_images(4, &[(1, 7), (3, 8)]));
}
