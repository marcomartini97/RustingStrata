//! What a sequence remembers of its text, the same for all models: K/V rows, recurrent states and the tokens they came
//! from.
//!
//! A model lists what it holds in [`Sequence::holds`], each part by how it changes. From that list a sequence can be
//! emptied, marked, taken back to a mark (another version of a reply, an edited message, a template that drops the
//! reasoning) and forked for `--parallel`. Only the attention itself, which reads the rows, is the model's own.
use crate::backend::{Backend, Buf};
use std::any::Any;

/// The marks kept: the end of the system prompt, and the start and the end of the last prompt.
const MARKS: usize = 3;

/// One part of a mark.
enum Part {
    /// The first rows of a part that only grows.
    Len(usize),
    Lens(Vec<usize>),
    /// A copy of a part that is overwritten.
    Copy(Box<dyn Any + Send + Sync>),
}

/// What happens to the parts a model lists. They must come in the same order every time.
pub struct Parts<'m>(Op<'m>);

enum Op<'m> { Clear, Save { parts: Vec<Part>, bytes: usize, failed: bool }, Back(std::slice::Iter<'m, Part>) }

impl Parts<'_> {
    /// The parts are about to be copied: state on a device has to be in host memory first.
    pub fn saving(&self) -> bool { matches!(self.0, Op::Save { .. }) }
    /// A part cannot be copied, so this point is not marked.
    pub fn fail(&mut self) { if let Op::Save { failed, .. } = &mut self.0 { *failed = true; } }

    /// Rows that are only appended: a mark needs their number alone.
    pub fn grows<T>(&mut self, rows: &mut Vec<T>) {
        match &mut self.0 {
            Op::Clear => rows.clear(),
            Op::Save { parts, .. } => parts.push(Part::Len(rows.len())),
            Op::Back(p) => match p.next() { Some(Part::Len(n)) => rows.truncate(*n), _ => unreachable!("parts in another order") },
        }
    }

    /// `grows` for several rows at once, one a head for example.
    pub fn grows_each<T>(&mut self, rows: &mut Vec<Vec<T>>) {
        match &mut self.0 {
            Op::Clear => rows.iter_mut().for_each(Vec::clear),
            Op::Save { parts, .. } => parts.push(Part::Lens(rows.iter().map(Vec::len).collect())),
            Op::Back(p) => match p.next() {
                Some(Part::Lens(n)) => { rows.truncate(n.len()); for (r, &n) in rows.iter_mut().zip(n) { r.truncate(n); } }
                _ => unreachable!("parts in another order"),
            },
        }
    }

    /// Anything overwritten as the text goes on; empty is its default value.
    pub fn rolls<T: Clone + Default + Send + Sync + 'static>(&mut self, x: &mut T) {
        match &mut self.0 {
            Op::Clear => *x = T::default(),
            Op::Save { parts, bytes, .. } => { *bytes += size_of::<T>(); parts.push(Part::Copy(Box::new(x.clone()))); }
            Op::Back(p) => x.clone_from(copied(p)),
        }
    }

    /// A recurrent state: always the same size, zero at the start.
    pub fn state<T: Copy + Default + Send + Sync + 'static>(&mut self, x: &mut [T]) {
        match &mut self.0 {
            Op::Clear => x.fill(T::default()),
            Op::Save { parts, bytes, .. } => { *bytes += size_of_val(x); parts.push(Part::Copy(Box::new(x.to_vec()))); }
            Op::Back(p) => x.copy_from_slice(copied::<Vec<T>>(p)),
        }
    }

    /// Rows of `width` values from position `first` on, whose old ones are dropped: only the last `keep` are read again.
    pub fn window<'r, T: Clone + Send + Sync + 'static>(&mut self, first: &mut usize, keep: usize, width: usize, stores: impl IntoIterator<Item = &'r mut Vec<T>>) {
        for (i, rows) in stores.into_iter().enumerate() {
            match &mut self.0 {
                Op::Clear => { rows.clear(); *first = 0; }
                Op::Save { parts, bytes, .. } => {
                    let skip = (rows.len() / width).saturating_sub(keep);
                    let tail = rows[skip * width..].to_vec();
                    *bytes += size_of_val(&tail[..]);
                    parts.push(Part::Copy(Box::new((*first + skip, tail))));
                }
                Op::Back(p) => {
                    let (at, tail) = copied::<(usize, Vec<T>)>(p);
                    debug_assert!(i == 0 || *first == *at);
                    *first = *at;
                    rows.clone_from(tail);
                }
            }
        }
    }
}

fn copied<'m, T: 'static>(p: &mut std::slice::Iter<'m, Part>) -> &'m T {
    match p.next() { Some(Part::Copy(x)) => x.downcast_ref().expect("parts in another order"), _ => unreachable!("parts in another order") }
}

/// An earlier point of the sequence.
struct Saved {
    len: usize,
    /// Those of its last token, when it was computed as the end of a prompt.
    logits: Option<Vec<f32>>,
    parts: Vec<Part>,
    bytes: usize,
}

/// The tokens of a sequence and the points it can go back to.
#[derive(Default)]
pub struct Kv {
    pub toks: Vec<u32>,
    marks: Vec<Saved>,
    /// Most bytes of states and windows in marks, when limited; 0 also stops the reuse of the live sequence.
    limit: Option<usize>,
}

/// A copy starts without marks: they belong to the text that made them.
impl Clone for Kv {
    fn clone(&self) -> Self { Kv { toks: self.toks.clone(), marks: vec![], limit: self.limit } }
}

impl Kv {
    /// A sequence that already holds `toks`.
    pub fn of(toks: Vec<u32>) -> Self { Kv { toks, ..Default::default() } }
    pub fn limited(bytes: usize) -> Self { Kv { limit: Some(bytes), ..Default::default() } }

    /// The tokens of `ids` that mark `m` saves: all of them only with their logits.
    fn saves(&self, m: &Saved, ids: &[u32]) -> usize {
        if ids.starts_with(&self.toks[..m.len]) && (m.len < ids.len() || m.logits.is_some()) { m.len } else { 0 }
    }
    fn live(&self, ids: &[u32]) -> bool { self.limit != Some(0) && !self.toks.is_empty() && self.toks.len() < ids.len() && ids.starts_with(&self.toks) }
}

/// One text with everything a model remembers of it.
pub trait Sequence {
    fn kv(&self) -> &Kv;
    fn kv_mut(&mut self) -> &mut Kv;
    /// Lists every part of the memory of the text, except its tokens.
    fn holds(&mut self, p: &mut Parts);
    /// The sequence was emptied or went back to `kv().toks`: what follows from the parts, such as copies on a device.
    fn moved(&mut self) {}

    /// Forgets the text.
    fn clear(&mut self) {
        self.holds(&mut Parts(Op::Clear));
        let kv = self.kv_mut();
        kv.toks.clear();
        kv.marks.clear();
        self.moved();
    }

    /// Remembers this point, with the logits of its last token when they are known.
    fn mark(&mut self, logits: Option<&[f32]>) {
        let len = self.kv().toks.len();
        if len == 0 || self.kv().limit == Some(0) { return; }
        // The same point again: only its logits can be new.
        if let Some(m) = self.kv_mut().marks.last_mut().filter(|m| m.len == len) {
            if let Some(l) = logits { m.logits = Some(l.to_vec()); }
            return;
        }
        let mut p = Parts(Op::Save { parts: vec![], bytes: logits.map_or(0, size_of_val), failed: false });
        self.holds(&mut p);
        let Op::Save { parts, bytes, failed: false } = p.0 else { return };
        let kv = self.kv_mut();
        kv.marks.push(Saved { len, logits: logits.map(<[f32]>::to_vec), parts, bytes });
        // The first one is the longest of use: every later conversation starts there.
        while kv.marks.len() > MARKS { kv.marks.remove(1); }
        while kv.limit.is_some_and(|l| kv.marks.iter().map(|m| m.bytes).sum::<usize>() > l) { kv.marks.remove(0); }
    }

    /// The tokens of `ids` that `resume` would not compute again.
    fn reusable(&self, ids: &[u32]) -> usize {
        let kv = self.kv();
        kv.marks.iter().map(|m| kv.saves(m, ids)).fold(if kv.live(ids) { kv.toks.len() } else { 0 }, usize::max)
    }

    /// Makes the sequence the longest prefix of `ids` it can, else empty. Returns its length and, when that is all of
    /// `ids`, the logits of the last token.
    fn resume(&mut self, ids: &[u32]) -> (usize, Option<Vec<f32>>) {
        if self.kv().live(ids) { return (self.kv().toks.len(), None); }
        let kv = self.kv_mut();
        let Some(i) = (0..kv.marks.len()).filter(|&i| kv.saves(&kv.marks[i], ids) > 0).max_by_key(|&i| kv.marks[i].len) else {
            self.clear();
            return (0, None);
        };
        // The later marks are of a text that no longer exists.
        kv.marks.truncate(i + 1);
        let m = kv.marks.pop().unwrap();
        kv.toks.truncate(m.len);
        self.holds(&mut Parts(Op::Back(m.parts.iter())));
        self.moved();
        let r = (m.len, m.logits.as_ref().filter(|_| m.len == ids.len()).cloned());
        self.kv_mut().marks.push(m);
        r
    }
}

/// The first rows of `N` host stores that only grow, copied to a GPU: the K, the V and what else an attention layer keeps
/// a row of for each token. The host's rows stay the original. When a launch writes a token's rows on the card (`room`,
/// `wrote`), the host has to get them too before the next `sync`.
#[derive(Default)]
pub(crate) struct CardRows<const N: usize> {
    rows: usize,
    /// There was no room: this text goes on without.
    full: bool,
}
impl<const N: usize> CardRows<N> {
    /// Upload the rows from `from` on of `stores`, which hold `n` each. `key`: `N` numbers from there on are this
    /// layer's own. Returns where the stores are, None without room.
    pub fn sync(&mut self, dev: &mut crate::deepseek::mat::dev::Dev, card: usize, key: usize, stores: [&[u8]; N], from: usize, n: usize) -> Option<[u64; N]> {
        let from = self.rows.min(from);
        let mut at = [0; N];
        let placed = !self.full && (0..N).all(|i| dev.rows_on(card, key + i, from, stores[i], stores[i].len() / n).map(|a| at[i] = a).is_some());
        (self.rows, self.full) = (if placed { n } else { 0 }, !placed);
        placed.then_some(at)
    }
    /// Where the stores are when the card has all `n` rows and room for `more`, of `row` bytes each.
    pub fn room(&self, dev: &crate::deepseek::mat::dev::Dev, key: usize, row: [usize; N], n: usize, more: usize) -> Option<[u64; N]> {
        if self.full || self.rows != n { return None; }
        let mut at = [0; N];
        (0..N).all(|i| dev.rows_room(key + i, (n + more) * row[i]).map(|a| at[i] = a).is_some()).then_some(at)
    }
    /// Launches have written `n` more rows on the card.
    pub fn wrote(&mut self, n: usize) { self.rows += n; }
    /// Only the first `n` rows are still right.
    pub fn cut(&mut self, n: usize) { self.rows = self.rows.min(n); }
    pub fn full(&self) -> bool { self.full }
}

/// A recurrent state on a GPU. A pass reads `now` and writes `next`, and `turn` swaps them, so that the last pass can be
/// undone whole. For drafts it can also leave the states between its tokens, to go back into it.
pub(crate) struct CardState {
    pub now: Buf,
    pub next: Buf,
    /// The states after each token but the last of a short pass, and how many tokens the pass had that left them.
    steps: Vec<Buf>,
    stepped: usize,
}
impl CardState {
    /// `bytes` of state, with nothing in it yet.
    pub fn new(be: &dyn Backend, bytes: usize) -> anyhow::Result<Self> { Ok(Self { now: be.alloc(bytes)?, next: be.alloc(bytes)?, steps: vec![], stepped: 0 }) }
    /// Room to go back into a pass of `n` tokens.
    pub fn keep_steps(&mut self, be: &dyn Backend, n: usize) -> anyhow::Result<()> {
        while self.steps.len() + 1 < n { self.steps.push(be.alloc(self.now.len())?); }
        Ok(())
    }
    /// Whether a pass of `n` tokens has to leave the state after each: read `states(n)[t]` and write `states(n)[t + 1]`.
    pub fn steps_through(&self, n: usize) -> bool { n > 1 && n <= self.steps.len() + 1 }
    pub fn states(&self, n: usize) -> Vec<&Buf> { std::iter::once(&self.now).chain(&self.steps[..n - 1]).chain([&self.next]).collect() }
    /// The addresses of all that a pass of `n` tokens may use.
    pub fn addrs(&self, n: usize) -> impl Iterator<Item = u64> { [&self.now, &self.next].into_iter().chain(self.steps.iter().take(n - 1)).map(|b| b.addr()) }
    /// A pass of `n` tokens has written `next`.
    pub fn turn(&mut self, n: usize) {
        std::mem::swap(&mut self.now, &mut self.next);
        self.stepped = if self.steps_through(n) { n } else { 0 };
    }
    /// Undo the last pass.
    pub fn undo(&mut self) {
        std::mem::swap(&mut self.now, &mut self.next);
        self.stepped = 0;
    }
    /// Whether the last pass had `n` tokens and left the states between them.
    pub fn stepped(&self, n: usize) -> bool { self.stepped == n }
    /// Go back to the state after the first `n` tokens of the last pass.
    pub fn back_to(&mut self, be: &dyn Backend, n: usize) -> anyhow::Result<()> {
        self.stepped = 0;
        be.dtod(&self.steps[n - 1], 0, &self.now, 0, self.now.len())
    }
}

/// A copy on a device of something the sequence holds. A forked sequence makes its own.
pub struct OnCard<T>(Option<T>);
impl<T> Default for OnCard<T> { fn default() -> Self { OnCard(None) } }
impl<T> Clone for OnCard<T> { fn clone(&self) -> Self { OnCard(None) } }
impl<T> std::ops::Deref for OnCard<T> { type Target = Option<T>; fn deref(&self) -> &Option<T> { &self.0 } }
impl<T> std::ops::DerefMut for OnCard<T> { fn deref_mut(&mut self) -> &mut Option<T> { &mut self.0 } }

/// The part of [`Model`](super::Model) that a [`Sequence`] answers. With `forks` (it is [`Forks`](super::slots::Forks)), `--parallel` works too.
#[macro_export]
macro_rules! engine_sequence {
    ($s:ident, forks) => {
        $crate::engine_sequence!($s);
        fn slots(&mut $s, n: usize) -> Vec<Self> { $crate::engine::slots::forks($s, n) }
    };
    ($s:ident) => {
        fn toks(&$s) -> &[u32] { &$crate::engine::kv::Sequence::kv(&*$s).toks }
        fn reset(&mut $s) { $crate::engine::kv::Sequence::clear(&mut *$s) }
        fn reusable(&$s, ids: &[u32]) -> usize { $crate::engine::kv::Sequence::reusable(&*$s, ids) }
        fn resume(&mut $s, ids: &[u32]) -> (usize, Option<Vec<f32>>) { $crate::engine::kv::Sequence::resume(&mut *$s, ids) }
        fn mark(&mut $s, at: $crate::engine::Mark) -> anyhow::Result<()> {
            $crate::engine::kv::Sequence::mark(&mut *$s, if let $crate::engine::Mark::End(l) = at { Some(l) } else { None });
            Ok(())
        }
    };
}
pub use crate::engine_sequence as sequence;

#[cfg(test)]
mod tests {
    use super::*;

    /// Rows, a recurrent sum and a window of the last tokens.
    #[derive(Clone, Default)]
    struct Toy { kv: Kv, rows: Vec<u32>, sum: Vec<u64>, last: Vec<u32>, first: usize, moves: usize }

    impl Sequence for Toy {
        fn kv(&self) -> &Kv { &self.kv }
        fn kv_mut(&mut self) -> &mut Kv { &mut self.kv }
        fn holds(&mut self, p: &mut Parts) {
            p.grows(&mut self.rows);
            p.state(&mut self.sum);
            p.window(&mut self.first, 2, 1, [&mut self.last]);
        }
        fn moved(&mut self) { self.moves += 1; }
    }

    impl Toy {
        fn new() -> Self { Toy { sum: vec![0], ..Default::default() } }
        fn read(&mut self, ids: &[u32]) {
            for &t in ids {
                self.kv.toks.push(t);
                self.rows.push(10 * t);
                self.sum[0] = 3 * self.sum[0] + t as u64;
                self.last.push(t);
                if self.last.len() > 3 { self.last.remove(0); self.first += 1; }
            }
        }
        fn same_as(&self, ids: &[u32]) {
            let mut f = Toy::new();
            f.read(ids);
            assert_eq!((&self.kv.toks, &self.rows, &self.sum), (&f.kv.toks, &f.rows, &f.sum));
            assert_eq!(self.first + self.last.len(), ids.len());
            assert!(self.last.ends_with(&ids[ids.len().saturating_sub(2)..]));
        }
    }

    #[test]
    fn a_sequence_goes_back_to_its_marks_only() {
        let mut m = Toy::new();
        m.read(&[1, 2]);
        m.mark(None);
        m.read(&[3, 4, 5]);
        m.mark(Some(&[0.5]));
        m.read(&[6, 7, 8, 9]);
        for (ids, n) in [(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 1][..], 9), (&[1, 2, 3, 4, 5, 6], 5), (&[1, 2, 3, 4, 5], 5), (&[1, 2, 3, 9], 2), (&[1, 2], 0), (&[2], 0)] {
            assert_eq!(m.reusable(ids), n, "{ids:?}");
        }
        assert_eq!(m.resume(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 1]), (9, None));
        assert_eq!(m.moves, 0);
        assert_eq!(m.resume(&[1, 2, 3, 4, 5]), (5, Some(vec![0.5])));
        m.same_as(&[1, 2, 3, 4, 5]);
        // The mark is still there after another reply.
        m.read(&[7, 7, 7, 7]);
        assert_eq!(m.resume(&[1, 2, 3, 4, 5, 8]), (5, None));
        m.same_as(&[1, 2, 3, 4, 5]);
        assert_eq!(m.resume(&[1, 2, 9]), (2, None));
        m.same_as(&[1, 2]);
        assert_eq!(m.reusable(&[1, 2, 3, 4, 5, 6]), 2, "a later mark is gone");
        assert_eq!(m.resume(&[4]), (0, None));
        m.same_as(&[]);
    }

    #[test]
    fn marks_are_limited_and_not_shared_with_a_fork() {
        let mut m = Toy::new();
        for i in 1..=5 { m.read(&[i]); m.mark(None); }
        assert_eq!(m.kv.marks.iter().map(|m| m.len).collect::<Vec<_>>(), [1, 4, 5]);
        let mut f = crate::engine::slots::copy(&m);
        f.same_as(&[]);
        assert_eq!(f.reusable(&[1, 2]), 0);
        f.read(&[4]);
        m.same_as(&[1, 2, 3, 4, 5]);
        m.kv.limit = Some(20);
        m.read(&[6]);
        m.mark(None);
        assert_eq!(m.kv.marks.iter().map(|m| m.len).collect::<Vec<_>>(), [6]);
    }
}
