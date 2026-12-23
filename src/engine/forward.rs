//! Ordering of a forward pass. Layer numbers are global even when a device owns only a range.
use anyhow::Result;
use std::ops::Range;

/// A resumed layer already has its input features. A queued layer must run entirely on
/// its card, without a host read or an intervening feature capture.
pub(crate) trait Stack {
    fn card(&self, _il: usize) -> usize { 0 }
    fn transfer(&mut self, _from: usize, _to: usize) -> Result<()> { unreachable!() }
    fn queue(&mut self, _il: usize) -> Result<bool> { Ok(false) }
    fn needs_host(&self, _il: usize) -> bool { true }
    fn serve(&mut self, _wait: bool) -> Result<()> { Ok(()) }
    fn input(&mut self, _index: usize) -> Result<()> { unreachable!() }
    fn layer(&mut self, il: usize, resume: bool) -> Result<()>;
    fn output(&mut self, _index: usize) -> Result<()> { unreachable!() }
}

#[derive(Default)]
pub(crate) struct Plan<'a> {
    pub layers: Range<usize>,
    pub resume: Option<usize>,
    pub inputs: &'a [usize],
    pub outputs: &'a [usize],
}

pub(crate) struct Step {
    pub il: usize,
    pub resume: bool,
    pub input: Option<usize>,
    pub output: Option<usize>,
}

impl Plan<'_> {
    /// A draft head may follow the trunk, even when this card owns only a
    /// range of the layers. Its rows never contribute to trunk features.
    pub fn steps(&self, head: Option<usize>) -> impl Iterator<Item = Step> {
        let start = self.resume.unwrap_or(self.layers.start);
        debug_assert!(start >= self.layers.start);
        (start..self.layers.end).map(|il| {
            let resume = self.resume == Some(il);
            let input = self.inputs.iter().position(|&id| id == il).filter(|_| !resume);
            let output = self.outputs.iter().position(|&id| id == il);
            Step { il, resume, input, output }
        }).chain(head.map(|il| Step { il, resume: false, input: None, output: None }))
    }

    pub fn run(&self, stack: &mut impl Stack) -> Result<()> {
        let mut previous = None;
        for Step { il, resume, input, output } in self.steps(None) {
            let next = stack.card(il);
            let card = previous.replace(next).unwrap_or(next);
            let barrier = next != card || resume || input.is_some() || output.is_some();
            if !barrier && stack.queue(il)? { continue; }
            stack.serve(barrier || stack.needs_host(il))?;
            if next != card {
                stack.transfer(card, next)?;
            }
            if let Some(i) = input { stack.input(i)?; }
            stack.layer(il, resume)?;
            if let Some(i) = output { stack.output(i)?; }
        }
        stack.serve(true)
    }
}

/// Some heads need a separate decode step for the last token. Others read the
/// last hidden row directly, even when it belongs to a full chunk.
#[derive(Clone, Copy)]
pub(crate) enum Tail { Separate, Inline }

pub(crate) struct Chunk { pub first: bool, pub last: bool }

pub(crate) fn feed<T, R: Default, E>(rows: &[T], size: usize, tail: Tail,
    mut run: impl FnMut(&[T], Chunk) -> Result<R, E>) -> Result<R, E> {
    let split = match tail { Tail::Separate => rows.len().saturating_sub(1), Tail::Inline => rows.len() };
    let (body, end) = rows.split_at(split);
    let mut out = R::default();
    let mut left = rows.len();
    for c in body.chunks(size).chain((!end.is_empty()).then_some(end)) {
        let first = left == rows.len();
        left -= c.len();
        out = run(c, Chunk { first, last: left == 0 })?;
    }
    Ok(out)
}

/// Prompt path for models whose operations cannot return an error.
pub(crate) fn prompt<T, R: Default>(rows: &[T], size: usize, tail: Tail, mut run: impl FnMut(&[T], Chunk) -> R) -> R {
    feed(rows, size, tail, |c, part| Ok::<_, std::convert::Infallible>(run(c, part))).unwrap()
}

/// A declined batch has not touched any slot and may run serially. A failure
/// after execution started invalidates all participating states. A per-row
/// wait or rejection is a successful batch result and is handled by commit.
pub(crate) fn batch<M: super::Model, A, R>(
    slots: &mut [&mut M], asks: &[A],
    run: impl FnOnce(&mut [&mut M], &[A]) -> Result<Option<Vec<R>>>,
    mut single: impl FnMut(&mut M, &A) -> Result<R>,
    mut commit: impl FnMut(&mut M, &A, &R),
) -> Result<Vec<R>> {
    anyhow::ensure!(slots.len() == asks.len(), "one request per slot required");
    if slots.is_empty() { return Ok(vec![]); }
    let result = run(slots, asks).and_then(|got| {
        let Some(rows) = got else {
            return slots.iter_mut().zip(asks).map(|(s, a)| single(s, a)).collect();
        };
        anyhow::ensure!(rows.len() == slots.len(), "wrong number of batch results");
        for ((slot, a), row) in slots.iter_mut().zip(asks).zip(&rows) { commit(slot, a, row); }
        Ok(rows)
    });
    if result.is_err() { for s in slots { s.reset(); } }
    result
}

/// Synchronous operations have no outstanding device work at a layer boundary.
pub(crate) fn host(layers: Range<usize>, layer: impl FnMut(usize)) {
    struct Host<F>(F);
    impl<F: FnMut(usize)> Stack for Host<F> {
        fn layer(&mut self, il: usize, _: bool) -> Result<()> { (self.0)(il); Ok(()) }
    }
    Plan { layers, ..Default::default() }.run(&mut Host(layer)).expect("infallible host layers");
}

/// Recurrent blocks reuse their weights on every pass, with a different
/// sequence state per pass. Return (state index, weight index) in execution order.
pub(crate) fn repeated(layers: Range<usize>, extra: usize, pass: usize) -> impl Iterator<Item = (usize, usize)> {
    let base = if pass == 0 { layers.start } else { extra + (pass - 1) * layers.len() };
    layers.enumerate().map(move |(offset, il)| (base + offset, il))
}

/// A layer-major prompt reads the same weights across all its tiles before advancing.
pub(crate) fn tiled(count: usize, rows: usize, tile: usize, mut run: impl FnMut(usize, usize, usize)) {
    host(0..count, |il| {
        for start in (0..rows).step_by(tile) { run(il, start, start.saturating_add(tile).min(rows)); }
    });
}

/// Each stream starts with the same token embedding. Keep a single allocation per token.
pub(crate) fn embeddings(emb: &crate::deepseek::mat::Mat, ids: &[u32], streams: usize) -> Vec<Vec<f32>> {
    ids.iter().map(|&id| {
        let n = emb.cols;
        let mut row = vec![0.; streams * n];
        emb.row_into(id as usize, &mut row[..n]);
        for i in 1..streams { row.copy_within(..n, i * n); }
        row
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Trace(Vec<String>);
    impl Stack for Trace {
        fn card(&self, il: usize) -> usize { usize::from(il >= 5) }
        fn transfer(&mut self, from: usize, to: usize) -> Result<()> {
            self.0.push(format!("transfer {from}-{to}")); Ok(())
        }
        fn queue(&mut self, il: usize) -> Result<bool> {
            if il == 4 { return Ok(false); }
            self.0.push(format!("queue {il}")); Ok(true)
        }
        fn needs_host(&self, _: usize) -> bool { false }
        fn serve(&mut self, wait: bool) -> Result<()> {
            self.0.push(if wait { "drain" } else { "poll" }.into()); Ok(())
        }
        fn input(&mut self, i: usize) -> Result<()> { self.0.push(format!("before {i}")); Ok(()) }
        fn layer(&mut self, il: usize, resume: bool) -> Result<()> {
            self.0.push(format!("{} {il}", if resume { "resume" } else { "run" })); Ok(())
        }
        fn output(&mut self, i: usize) -> Result<()> { self.0.push(format!("after {i}")); Ok(()) }
    }

    #[test]
    fn resume_skips_input_and_transfers_drain_pending_work() {
        let mut trace = Trace::default();
        Plan { layers: 1..8, resume: Some(2), inputs: &[2, 6], outputs: &[6, 2] }.run(&mut trace).unwrap();
        assert_eq!(trace.0, ["drain", "resume 2", "after 1", "queue 3", "poll", "run 4",
            "drain", "transfer 0-1", "run 5", "drain", "before 1", "run 6", "after 0", "queue 7", "drain"]);
    }

    #[test]
    fn recurrent_layers_share_weights_but_advance_separate_states() {
        let steps: Vec<_> = (0..3).flat_map(|pass| repeated(2..4, 6, pass)).collect();
        assert_eq!(steps, [(2,2), (3,3), (6,2), (7,3), (8,2), (9,3)]);
    }

    #[test]
    fn split_prefill_appends_one_draft_layer_without_taps() {
        let plan = Plan { layers: 3..5, inputs: &[4, 8], outputs: &[3, 8], resume: None };
        let steps: Vec<_> = plan.steps(Some(8)).map(|l| (l.il, l.input, l.output)).collect();
        assert_eq!(steps, [(3, None, Some(0)), (4, Some(0), None), (8, None, None)]);
    }

    #[test]
    fn chunk_boundaries_and_last_result() {
        for tail in [Tail::Inline, Tail::Separate] {
            for n in 0..10 {
                let rows: Vec<_> = (0..n).collect();
                let mut seen = vec![];
                let result = feed(&rows, 3, tail, |c, part| -> Result<_> {
                    assert_eq!(part.first, seen.is_empty());
                    assert!(c.len() <= 3);
                    seen.extend_from_slice(c);
                    assert_eq!(part.last, seen.len() == n);
                    if part.last && matches!(tail, Tail::Separate) { assert_eq!(c.len(), 1); }
                    Ok(seen.len())
                }).unwrap();
                assert_eq!(result, n);
                assert_eq!(seen, rows);
            }
        }
        let mut tiles = vec![];
        tiled(2, 5, 3, |il, start, end| tiles.push((il, start, end)));
        assert_eq!(tiles, [(0,0,3), (0,3,5), (1,0,3), (1,3,5)]);
    }

    #[derive(Default)]
    struct Slot(Vec<u32>);
    impl crate::engine::Model for Slot {
        fn toks(&self) -> &[u32] { &self.0 }
        fn ctx(&self) -> usize { 4 }
        fn dims(&self) -> (usize,usize) { (4,1) }
        fn reset(&mut self) { self.0.clear(); }
        fn prefill(&mut self, _: &[u32], _: crate::engine::Rows) -> Result<Vec<f32>> { unreachable!() }
        fn step(&mut self, _: u32) -> Result<Vec<f32>> { unreachable!() }
        fn describe(&self) -> String { "slot".into() }
    }

    #[test]
    fn commit_once_or_reset_the_whole_batch() {
        let (mut a, mut b) = (Slot::default(), Slot::default());
        let slots = &mut [&mut a, &mut b];
        let commit = |s: &mut Slot, &id: &u32, &ran: &bool| if ran { s.0.push(id); };
        batch(slots, &[1,2], |_,_| Ok(Some(vec![true,false])), |_,_| unreachable!(), commit).unwrap();
        assert_eq!(slots[0].0, [1]);
        assert!(slots[1].0.is_empty());
        batch(slots, &[3,4], |_,_| Ok(None), |s,&id| { s.0.push(id); Ok(true) }, commit).unwrap();
        assert_eq!(slots[0].0, [1,3]);
        assert_eq!(slots[1].0, [4]);
        assert!(batch(slots, &[5,6], |_,_| Ok(None), |s,&id| {
            s.0.push(id);
            anyhow::ensure!(id != 6, "second slot failed");
            Ok(true)
        }, commit).is_err());
        assert!(slots.iter().all(|s| s.0.is_empty()));
    }
}
