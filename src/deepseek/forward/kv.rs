//! Per-device f16 or Turbo4 attention cache. The prefix contains a sink per layer
//! and a rolling raw window per local layer. Only compressed keys append.
use super::*;
use half::slice::{HalfBitsSliceExt, HalfFloatSliceExt};
use std::ops::Range;

/// DeepSeek shares keys and values. Rotate and quantize each 128-wide
/// group once, before copying it to any reader. The same bytes back the
/// CPU path, prompt checkpoints and the GPU cache.
#[derive(Clone)]
pub(super) enum Key {
    Plain(Vec<f32>),
    Turbo4(Box<[u16]>),
}

impl Key {
    pub fn new(mut values: Vec<f32>, turbo4: bool) -> Self {
        if !turbo4 { return Self::Plain(values); }
        use crate::kv_turbo::{quantize4, rotate_forward};
        let hd = values.len();
        debug_assert_eq!(hd % 128, 0);
        let mut row = vec![0u16; hd / 4 + hd / 128];
        let (codes, norms) = row.split_at_mut(hd / 4);
        for ((group, dst), scale) in values.chunks_exact_mut(128).zip(codes.chunks_exact_mut(32)).zip(norms) {
            let group: &mut [f32; 128] = group.try_into().unwrap();
            let norm = group.iter().map(|x| x * x).sum::<f32>().sqrt();
            if norm == 0.0 { continue; }
            rotate_forward(group);
            let (q, corrected) = quantize4(group, norm);
            for (p, bytes) in dst.iter_mut().zip(q.chunks_exact(2)) {
                *p = u16::from_le_bytes([bytes[0], bytes[1]]);
            }
            *scale = half::f16::from_f32(corrected).to_bits();
        }
        Self::Turbo4(row.into_boxed_slice())
    }

    pub fn unpack(&self) -> std::borrow::Cow<'_, [f32]> {
        use crate::kv_turbo::{dequantize4, rotate_inverse};
        let row = match self {
            Self::Plain(values) => return std::borrow::Cow::Borrowed(values),
            Self::Turbo4(row) => row,
        };
        let groups = row.len() / 33;
        let (codes, norms) = row.split_at(32 * groups);
        let mut out = Vec::with_capacity(groups * 128);
        for (src, &scale) in codes.chunks_exact(32).zip(norms) {
            let mut q = [0; 64];
            for (bytes, &p) in q.chunks_exact_mut(2).zip(src) { bytes.copy_from_slice(&p.to_le_bytes()); }
            let mut group = dequantize4(&q, half::f16::from_bits(scale).to_f32());
            rotate_inverse(&mut group);
            out.extend(group);
        }
        std::borrow::Cow::Owned(out)
    }
}

pub(super) struct Gkv {
    pub(super) rows: Vec<u16>,
    pub w: usize,
    pub vd: usize,
    pub turbo4: bool,
    stride: usize,
    pub(super) sent: usize,
    ring: usize,
    base: Vec<usize>,
    /// Compressed keys are shared across layers and copied once per reader GPU.
    pub comp: Vec<Vec<u32>>,
    pub reads: Vec<bool>,
}

impl Gkv {
    pub fn new(reads: Vec<bool>, vd: usize, w: usize, turbo4: bool) -> Self {
        Self {
            rows: vec![], w, vd, turbo4, stride: super::super::mat::key_words(w, vd, turbo4), sent: 0, ring: 0, base: vec![0; reads.len()],
            comp: vec![vec![]; reads.len()], reads,
        }
    }

    pub fn reset(&mut self) {
        self.rows.clear();
        self.sent = 0;
        self.ring = 0;
        for ids in &mut self.comp { ids.clear(); }
    }

    /// The boxed Gkv has a stable address for this slot's lifetime.
    fn key(&self) -> usize { self as *const Gkv as usize }

    fn set(&mut self, row: usize, values: &Key) {
        let dst = &mut self.rows[row * self.stride..][..self.stride];
        match values {
            Key::Plain(row) => dst[..row.len()].reinterpret_cast_mut::<half::f16>().convert_from_f32_slice(row),
            Key::Turbo4(row) => dst[..row.len()].copy_from_slice(row),
        }
    }

    pub fn append(&mut self, il: usize, values: &Key) {
        let row = self.rows.len() / self.stride;
        self.rows.resize(self.rows.len() + self.stride, 0);
        self.set(row, values);
        self.comp[il].push(row as u32);
    }

    pub fn raw(&mut self, il: usize, pos: usize, values: &Key) {
        self.set(self.base[il] + pos % self.ring, values);
    }

    fn ranges(&self, il: usize, start: usize, len: usize) -> [Range<usize>; 2] {
        debug_assert!(len <= self.ring);
        let base = self.base[il];
        let offset = start % self.ring;
        let first = (self.ring - offset).min(len);
        [base + offset..base + offset + first, base..base + len - first]
    }

    pub fn window_ids(&self, il: usize, end: usize, len: usize, ids: &mut Vec<u32>) {
        for run in self.ranges(il, end - len, len) { ids.extend(run.start as u32..run.end as u32); }
    }

    pub fn view(&self, il: usize, start: usize, nt: usize) -> super::super::mat::KeyRows<'_> {
        super::super::mat::KeyRows {
            key: self.key(), sent: self.sent, data: &self.rows, turbo4: self.turbo4, overwritten: self.ranges(il, start, nt),
        }
    }

    pub fn uploaded(&mut self) { self.sent = self.rows.len() / self.stride; }
    pub fn invalidate(&mut self) { self.sent = 0; }

    /// A larger chunk needs more simultaneous raw keys. Grow only at a
    /// chunk boundary and restore the retained window at its absolute slots.
    fn prepare(&mut self, device: usize, card: &[usize], layers: &[Layer], cache: &[Cache], start: usize, window: usize, nt: usize) {
        if self.ring >= window + nt { return; }
        self.reset();
        self.ring = window + nt.next_power_of_two();
        let mut next = layers.len();
        for (il, &d) in card.iter().enumerate() {
            if d == device {
                self.base[il] = next;
                next += self.ring;
            }
        }
        self.rows.resize(next * self.stride, 0);
        for (il, l) in layers.iter().enumerate() {
            // Sink logits live in the padded dimensions. The corresponding
            // values are zero, so this row only changes the denominator.
            // The gather kernel expands a packed sink into the padding.
            let offset = il * self.stride + if self.turbo4 { 0 } else { self.vd };
            self.rows[offset..offset + l.sinks.len()]
                .reinterpret_cast_mut::<half::f16>().convert_from_f32_slice(&l.sinks);
            let c = &cache[il];
            if card[il] == device {
                for (i, k) in c.raw.iter().enumerate() { self.raw(il, start - c.raw.len() + i, k); }
            }
            if self.reads[il] { for k in &c.comp { self.append(il, k); } }
        }
    }
}

/// An earlier point of the live sequence. Compressed rows and index keys
/// only grow, so a length is enough for them; the rolling state is copied.
pub(super) struct Snap {
    toks: Vec<u32>,
    /// Those of the last token, when it was computed as the end of a prompt.
    logits: Option<Vec<f32>>,
    layers: Vec<SnapLayer>,
}

struct SnapLayer {
    raw: std::collections::VecDeque<Key>,
    comp: usize,
    pend_v: Vec<f32>,
    pend_s: Vec<f32>,
    projected: usize,
    pending: Vec<f32>,
}

impl Snap {
    /// The tokens of `ids` it saves: all of them only with their logits.
    fn saves(&self, ids: &[u32]) -> usize {
        let fits = ids.starts_with(&self.toks) && (self.toks.len() < ids.len() || self.logits.is_some());
        if fits { self.toks.len() } else { 0 }
    }
}

/// The start of a turn (a reply that ends differently, or an edited last message) and its end (the same prompt
/// again): two marks.
const MARKS: usize = 2;

impl DsModel<'_> {
    /// Remember the sequence as it is, with the logits of its last token when they are known.
    pub fn mark(&mut self, logits: Option<&[f32]>) {
        if self.toks.is_empty() { return; }
        self.snaps.retain(|s| s.toks.len() != self.toks.len());
        if self.snaps.len() >= MARKS { self.snaps.remove(0); }
        // The next batch drains the raw rows to the window anyway.
        let window = self.cfg.window;
        let layers = self.cache.iter().map(|c| SnapLayer {
            raw: c.raw.iter().skip(c.raw.len().saturating_sub(window)).cloned().collect(),
            comp: c.comp.len(), pend_v: c.pend_v.clone(), pend_s: c.pend_s.clone(),
            projected: c.index.projected(), pending: c.index.pending.clone(),
        }).collect();
        self.snaps.push(Snap { toks: self.toks.clone(), logits: logits.map(<[f32]>::to_vec), layers });
    }

    /// The tokens of `ids` that `resume` would not compute again.
    pub fn reusable(&self, ids: &[u32]) -> usize {
        let live = if self.toks.len() < ids.len() && ids.starts_with(&self.toks) { self.toks.len() } else { 0 };
        self.snaps.iter().map(|s| s.saves(ids)).fold(live, usize::max)
    }

    /// Make the sequence a prefix of `ids`: the live one, else the longest marked one, else empty. Returns its
    /// length and, when it is all of `ids`, the logits of the last token.
    pub fn resume(&mut self, ids: &[u32]) -> (usize, Option<Vec<f32>>) {
        if self.toks.len() < ids.len() && ids.starts_with(&self.toks) {
            return (self.toks.len(), None);
        }
        // Each mark is an earlier point of the live sequence: `reset` drops them, and going back drops the later ones.
        let Some(i) = (0..self.snaps.len()).filter(|&i| self.snaps[i].saves(ids) > 0).max_by_key(|&i| self.snaps[i].toks.len()) else {
            self.reset();
            return (0, None);
        };
        let s = &self.snaps[i];
        debug_assert!(self.toks.starts_with(&s.toks));
        let hd = self.cfg.idx_head_dim;
        for (c, l) in self.cache.iter_mut().zip(&s.layers) {
            c.raw.clone_from(&l.raw);
            c.comp.truncate(l.comp);
            c.pend_v.clone_from(&l.pend_v);
            c.pend_s.clone_from(&l.pend_s);
            c.index.rewind(l.projected, &l.pending, hd);
        }
        let n = s.toks.len();
        let logits = if n == ids.len() { s.logits.clone() } else { None };
        self.toks.truncate(n);
        self.snaps.retain(|s| s.toks.len() <= n);
        // The ring layout may have changed since: lay it out again from the host rows.
        for g in &mut self.gkv { g.reset(); }
        (n, logits)
    }

    pub(super) fn prepare_kv(&mut self, start: usize, nt: usize) {
        let window = self.cfg.window;
        if start > window {
            for c in &mut self.cache { c.raw.drain(..c.raw.len().saturating_sub(window)); }
        }
        for (d, g) in self.gkv.iter_mut().enumerate() {
            g.prepare(d, &self.card, &self.layers, &self.cache, start, window, nt);
        }
    }
}

impl Drop for DsModel<'_> {
    fn drop(&mut self) {
        if !self.gkv.is_empty() {
            let gkv = self.gkv.iter().map(|g| g.key());
            let index = self.cache.iter().map(|c| c.index.key());
            super::super::mat::dev::forget_keys(gkv.chain(index));
        }
    }
}

#[test]
fn raw_wrap_preserves_causal_windows_without_growing_history() {
    let mut g = Gkv::new(vec![true], 4, 8, false);
    let window = 3;
    g.ring = window + 4;
    g.base[0] = 1;
    g.rows.resize((1 + g.ring) * g.w, 0);
    let mut p0 = 0;
    for nt in [2, 4, 4, 1, 3, 1, 1, 2, 4] {
        for p in p0..p0 + nt {
            g.raw(0, p, &Key::Plain(vec![p as f32; 4]));
            if p % 2 == 1 { g.append(0, &Key::Plain(vec![-(p as f32); 4])); }
        }
        let dirty = g.view(0, p0, nt).overwritten;
        assert_eq!(dirty.iter().map(Range::len).sum::<usize>(), nt);
        for pos in p0..p0 + nt {
            let mut ids = Vec::new();
            g.window_ids(0, pos + 1, window.min(pos + 1), &mut ids);
            let got = ids.iter().map(|&id| half::f16::from_bits(g.rows[id as usize * g.w]).to_f32() as usize);
            assert!(got.eq((pos + 1).saturating_sub(window)..=pos));
        }
        p0 += nt;
        assert_eq!(g.rows.len() / g.w, 1 + g.ring + p0 / 2);
    }
    for (i, &id) in g.comp[0].iter().enumerate() {
        assert_eq!(half::f16::from_bits(g.rows[id as usize * g.w]).to_f32(), -((2 * i + 1) as f32));
    }
}

#[test]
fn turbo4_preserves_group_norms_and_zero_groups() {
    let v = (0..512).map(|i| if i < 128 { 0.0 } else { (i as f32 * 0.13).sin() * (i / 128) as f32 }).collect::<Vec<_>>();
    let row = Key::new(v.clone(), true);
    let Key::Turbo4(ref packed) = row else { unreachable!() };
    assert_eq!(packed.len() * 2, 264);
    let decoded = row.unpack();
    assert!(decoded[..128].iter().all(|&x| x == 0.0));
    let norm = |x: &[f32]| x.iter().map(|x| x * x).sum::<f32>().sqrt();
    for (x, y) in v[128..].chunks_exact(128).zip(decoded[128..].chunks_exact(128)) {
        assert!((norm(y) / norm(x) - 1.0).abs() < 0.001);
        let err = x.iter().zip(y).map(|(&a, &b)| (a - b).powi(2)).sum::<f32>().sqrt();
        assert!(err < 0.15 * norm(x));
    }
    let mut gpu = Gkv::new(vec![true], 512, 576, true);
    gpu.append(0, &row);
    assert_eq!(&gpu.rows[..], &packed[..]);
    assert_eq!(gpu.rows.len() * 2, 264);
}
