//! Per-device f16 attention cache. The prefix contains a sink per layer
//! and a rolling raw window per local layer. Only compressed keys append.
use super::*;
use half::slice::{HalfBitsSliceExt, HalfFloatSliceExt};
use std::ops::Range;

pub(super) struct Gkv {
    rows: Vec<u16>,
    pub w: usize,
    pub vd: usize,
    sent: usize,
    ring: usize,
    base: Vec<usize>,
    /// Compressed keys are shared across layers and copied once per reader GPU.
    pub comp: Vec<Vec<u32>>,
    pub reads: Vec<bool>,
}

impl Gkv {
    pub fn new(reads: Vec<bool>, vd: usize, w: usize) -> Self {
        Self {
            rows: vec![], w, vd, sent: 0, ring: 0, base: vec![0; reads.len()],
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

    fn set(&mut self, row: usize, values: &[f32]) {
        self.rows[row * self.w..][..values.len()].reinterpret_cast_mut::<half::f16>().convert_from_f32_slice(values);
    }

    pub fn append(&mut self, il: usize, values: &[f32]) {
        let row = self.rows.len() / self.w;
        self.rows.resize(self.rows.len() + self.w, 0);
        self.set(row, values);
        self.comp[il].push(row as u32);
    }

    pub fn raw(&mut self, il: usize, pos: usize, values: &[f32]) {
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
            key: self.key(), sent: self.sent, data: &self.rows, overwritten: self.ranges(il, start, nt),
        }
    }

    pub fn uploaded(&mut self) { self.sent = self.rows.len() / self.w; }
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
        self.rows.resize(next * self.w, 0);
        for (il, l) in layers.iter().enumerate() {
            // Sink logits live in the padded dimensions. The corresponding
            // values are zero, so this row only changes the denominator.
            self.rows[il * self.w + self.vd..(il + 1) * self.w]
                .reinterpret_cast_mut::<half::f16>().convert_from_f32_slice(&l.sinks);
            let c = &cache[il];
            if card[il] == device {
                for (i, k) in c.raw.iter().enumerate() { self.raw(il, start - c.raw.len() + i, k); }
            }
            if self.reads[il] { for k in &c.comp { self.append(il, k); } }
        }
    }
}

impl DsModel<'_> {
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
    let mut g = Gkv::new(vec![true], 4, 8);
    let window = 3;
    g.ring = window + 4;
    g.base[0] = 1;
    g.rows.resize((1 + g.ring) * g.w, 0);
    let mut p0 = 0;
    for nt in [2, 4, 4, 1, 3, 1, 1, 2, 4] {
        for p in p0..p0 + nt {
            g.raw(0, p, &[p as f32; 4]);
            if p % 2 == 1 { g.append(0, &[-(p as f32); 4]); }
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
