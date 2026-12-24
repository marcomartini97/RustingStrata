//! Chunk, cache and slot lifecycle for models with a device pass and a host fallback.
//! A pass may decline before updating state. Once it starts, errors propagate to the
//! sequence boundary, which resets every affected slot.
use super::{Model, forward::{self, Tail}, kv::Sequence};
use crate::experts::{Cache, tune::{Cost, Tuner}};
use anyhow::{Result, ensure};
use std::{sync::{Arc, Mutex}, time::Instant};

pub(crate) struct Hidden {
    pub rows: Vec<f32>,
    pub sides: (f32, f32),
}

pub(crate) trait Hybrid: Model + Sequence {
    const IMAGE: u32;
    fn guard(&self) -> Arc<Mutex<()>>;
    fn pool(&self) -> Option<Arc<rayon::ThreadPool>>;
    fn cache(&self) -> Option<&Cache>;
    fn tuner(&self) -> Option<&Tuner>;
    fn embedding(&self, id: u32, dst: &mut [f32]);
    fn device_rows(slots: &mut [&mut Self], emb: &[f32], n: usize, first: bool, all: bool) -> Result<Option<Hidden>>;
    fn host_rows(&mut self, emb: &[f32], n: usize, all: bool) -> Vec<f32>;
    fn project(&self, hidden: &[f32], tokens: usize) -> Vec<f32>;
    fn needs_history(&self) -> bool { false }
    fn history(&mut self, _emb: &[f32], _hidden: &[f32]) {}

    fn pooled<R: Send>(&mut self, f: impl FnOnce(&mut Self) -> R + Send) -> R {
        match self.pool() { Some(p) => p.install(|| f(self)), None => f(self) }
    }

    fn make_expert_room(&self, n: usize) -> Result<()> { self.cache().map_or(Ok(()), |c| c.before(n)) }
    fn place_experts(&self, n: usize) -> Result<()> { self.cache().map_or(Ok(()), |c| c.after(n)) }

    fn read_images(&mut self, ids: &[u32], images: &[Vec<f32>]) -> Result<Vec<f32>> {
        ensure!(ids.iter().filter(|&&id| id == Self::IMAGE).count() == images.len(), "image token count mismatch");
        let width = self.dims().1;
        ensure!(images.iter().all(|row| row.len() == width), "wrong image embedding width (expected {width})");
        if ids.is_empty() { return Ok(vec![]); }
        let logits = self.pooled(|m| {
            m.kv_mut().toks.extend_from_slice(ids);
            m.forward(ids, images, true)
        });
        if logits.is_err() { self.clear(); }
        logits
    }

    fn step_inner(&mut self, id: u32) -> Result<Vec<f32>> {
        self.kv_mut().toks.push(id);
        self.pooled(|m| m.forward(&[id], &[], false))
    }

    /// The caller has appended the tokens. A replay after draft rejection can
    /// therefore use the same path without advancing the token list twice.
    fn forward(&mut self, ids: &[u32], images: &[Vec<f32>], progress: bool) -> Result<Vec<f32>> {
        let width = self.dims().1;
        let mut features = images.iter();
        let guard = self.guard();
        let size = self.chunk();
        let all = self.needs_history();
        let last = forward::feed(ids, size, Tail::Inline, |chunk, part| -> Result<_> {
            let n = chunk.len();
            let mut emb = vec![0.; n * width];
            for (&id, dst) in chunk.iter().zip(emb.chunks_exact_mut(width)) {
                if id == Self::IMAGE { dst.copy_from_slice(features.next().expect("validated image count")); }
                else { self.embedding(id, dst); }
            }
            // Forks share transient device buffers. Release them between chunks.
            let _lock = guard.lock().unwrap();
            self.make_expert_room(n)?;
            let first = part.first && self.toks().len() <= ids.len();
            let t = Instant::now();
            let hidden = if let Some(Hidden { rows, sides }) = Self::device_rows(&mut [self], &emb, n, first, all)? {
                if !all && let Some(tuner) = self.tuner() {
                    tuner.took(n, first, size, Cost { secs: t.elapsed().as_secs_f32(), units: n as f32, gpu: sides.0, cpu: sides.1 });
                }
                rows
            } else {
                self.host_rows(&emb, n, all)
            };
            self.place_experts(n)?;
            if progress { crate::app::term::prefilled(n); }
            if all {
                self.history(&emb, &hidden);
                Ok(hidden[hidden.len()-width..].to_vec())
            } else { Ok(hidden) }
        })?;
        Ok(self.project(&last, ids.len()))
    }
}

/// Each row advances one slot by one token. Cache placement uses the sequence
/// length of one, while timing and the device pass use the full row count.
pub(crate) fn decode<M: Hybrid>(slots: &mut [&mut M], ids: &[u32]) -> Result<Vec<Vec<f32>>> {
    forward::batch(slots, ids, |slots, ids| {
        if slots.len() == 1 { return Ok(None); }
        let pool = slots[0].pool();
        let mut run = || {
            let guard = slots[0].guard();
            let _lock = guard.lock().unwrap();
            slots[0].make_expert_room(1)?;
            let t = Instant::now();
            let (vocab, width) = slots[0].dims();
            let mut emb = vec![0.; ids.len() * width];
            for (&id, dst) in ids.iter().zip(emb.chunks_exact_mut(width)) { slots[0].embedding(id, dst); }
            let Some(hidden) = M::device_rows(slots, &emb, ids.len(), false, true)? else { return Ok(None) };
            let logits = slots[0].project(&hidden.rows, ids.len());
            ensure!(logits.len() == ids.len() * vocab, "wrong number of batch logits");
            let got = logits.chunks_exact(vocab).map(<[f32]>::to_vec).collect();
            if let Some(tuner) = slots[0].tuner() {
                tuner.took_together(Cost { secs: t.elapsed().as_secs_f32(), units: ids.len() as f32, ..Default::default() });
            }
            slots[0].place_experts(1)?;
            Ok(Some(got))
        };
        if let Some(pool) = pool { pool.install(run) } else { run() }
    }, |s, &id| s.step_inner(id), |s, &id, _| s.kv_mut().toks.push(id))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{Rows, kv::{Kv, Parts}};

    #[derive(Default)]
    struct Tiny {
        kv: Kv,
        gpu: bool,
        lock: Arc<Mutex<()>>,
        history: Vec<f32>,
        chunks: Vec<(usize, bool)>,
    }
    impl Sequence for Tiny {
        fn kv(&self) -> &Kv { &self.kv }
        fn kv_mut(&mut self) -> &mut Kv { &mut self.kv }
        fn holds(&mut self, p: &mut Parts) { p.grows(&mut self.history); }
    }
    impl Model for Tiny {
        fn toks(&self) -> &[u32] { &self.kv.toks }
        fn ctx(&self) -> usize { 8 }
        fn dims(&self) -> (usize, usize) { (2, 1) }
        fn reset(&mut self) { self.clear(); }
        fn chunk(&self) -> usize { 2 }
        fn prefill(&mut self, ids: &[u32], rows: Rows) -> Result<Vec<f32>> { self.read_images(ids, rows.list()) }
        fn step(&mut self, id: u32) -> Result<Vec<f32>> { self.step_inner(id) }
        fn describe(&self) -> String { "tiny".into() }
    }
    impl Hybrid for Tiny {
        const IMAGE: u32 = u32::MAX;
        fn guard(&self) -> Arc<Mutex<()>> { self.lock.clone() }
        fn pool(&self) -> Option<Arc<rayon::ThreadPool>> { None }
        fn cache(&self) -> Option<&Cache> { None }
        fn tuner(&self) -> Option<&Tuner> { None }
        fn embedding(&self, id: u32, dst: &mut [f32]) { dst[0] = id as f32; }
        fn needs_history(&self) -> bool { true }
        fn history(&mut self, _: &[f32], hidden: &[f32]) { self.history.extend_from_slice(hidden); }
        fn device_rows(slots: &mut [&mut Self], emb: &[f32], n: usize, first: bool, all: bool) -> Result<Option<Hidden>> {
            assert!(slots[0].lock.try_lock().is_err());
            assert!(all);
            slots[0].chunks.push((n, first));
            if !slots[0].gpu { return Ok(None); }
            Ok(Some(Hidden { rows: emb.to_vec(), sides: (0.,0.) }))
        }
        fn host_rows(&mut self, emb: &[f32], _: usize, _: bool) -> Vec<f32> { emb.to_vec() }
        fn project(&self, hidden: &[f32], _: usize) -> Vec<f32> { hidden.iter().flat_map(|&x| [x,-x]).collect() }
    }

    #[test]
    fn host_and_device_advance_the_same_rows() {
        for gpu in [false, true] {
            let mut a = Tiny { gpu, ..Default::default() };
            assert!(a.read_images(&[Tiny::IMAGE], &[]).is_err());
            assert!(a.toks().is_empty());
            let got = a.read_images(&[1, Tiny::IMAGE, Tiny::IMAGE], &[vec![2.], vec![3.] ]).unwrap();
            assert_eq!(got, [3.,-3.]);
            assert_eq!(a.history, [1.,2.,3.]);
            assert_eq!(a.chunks, [(2,true), (1,false)]);
            let mut b = Tiny { gpu, lock: a.lock.clone(), ..Default::default() };
            let logits = decode(&mut [&mut a, &mut b], &[4,5]).unwrap();
            assert_eq!(logits, [vec![4.,-4.],vec![5.,-5.]]);
            assert_eq!(a.toks(), [1,Tiny::IMAGE,Tiny::IMAGE,4]);
            assert_eq!(b.toks(), [5]);
            assert_eq!(a.chunks.len(), if gpu { 3 } else { 4 });
        }
    }
}
