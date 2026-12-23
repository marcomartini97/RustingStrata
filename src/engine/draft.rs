//! Speculative decoding for every model: something proposes the next tokens, the model reads them in one pass, and those
//! the sampler would have picked anyway stay. A model only has to say how it reads them and how it goes back ([`Verify`]).
use super::Drafted;
use crate::{ngram::{NgramConfig, NgramDrafter}, ops::Sampler, tokenizer::Tokenizer};
use anyhow::Result;

/// A sequence that can read drafts and take some back.
pub trait Verify {
    fn toks(&self) -> &[u32];
    /// Most tokens `verify` reads at once.
    fn most(&self) -> usize;
    /// Reads `toks` in one pass and returns the logits after each. It may read only the first few of them.
    fn verify(&mut self, toks: &[u32]) -> Result<Vec<Vec<f32>>>;
    /// Goes back to the first `n` (at least 1) of `read`, the tokens the last `verify` read.
    fn keep(&mut self, read: &[u32], n: usize) -> Result<()>;
}

/// How many tokens of `draft` are `right`, given their index: up to the first that is not, or that ends the reply.
pub fn agreed(draft: &[u32], eos: &[u32], mut right: impl FnMut(usize, u32) -> bool) -> usize {
    draft.iter().enumerate().take_while(|&(j, &d)| right(j, d) && !eos.contains(&d)).count()
}

/// How many tokens of `draft` the sampler takes, `logits[j]` being those before token `j`. When it has already drawn what
/// follows them, that token too; otherwise the next pick is from `logits[n]`.
pub fn check(draft: &[u32], logits: &[Vec<f32>], eos: &[u32], smp: &mut Sampler) -> (usize, Option<u32>) {
    let top = |l: &[f32]| crate::ops::argmax(l) as u32;
    if smp.is_greedy() { return (agreed(draft, eos, |j, d| top(&logits[j]) == d), None); }
    let mut other = None;
    let n = agreed(draft, &[], |j, d| {
        let l = &logits[j];
        let want = if smp.temp <= 0.0 { smp.pick(l).map_or(top(l), |t| t as u32) }
            else { smp.accept(l, d as usize).map_or(top(l), |t| t.map_or(d, |t| t as u32)) };
        if want != d || eos.contains(&d) { other = Some(want); }
        other.is_none()
    });
    (n, other)
}

/// Reads `id` and `draft` and keeps what the sampler takes.
pub fn run(m: &mut impl Verify, id: u32, draft: &[u32], eos: &[u32], smp: &mut Sampler) -> Result<(usize, Drafted)> {
    let toks: Vec<u32> = std::iter::once(id).chain(draft.iter().copied()).collect();
    let mut logits = m.verify(&toks)?;
    if let Some(b) = smp.ban { for l in &mut logits { l[b as usize] = f32::NEG_INFINITY; } }
    anyhow::ensure!((1..=toks.len()).contains(&logits.len()), "{} rows for {} tokens", logits.len(), toks.len());
    let read = &toks[..logits.len()];
    let (n, next) = check(&read[1..], &logits, eos, smp);
    m.keep(read, n + 1)?;
    Ok((n, Drafted { toks: read[1..=n].iter().copied().chain(next).collect(), logits: next.is_none().then(|| logits.swap_remove(n)) }))
}

/// A model with a head that guesses the tokens after the next one (MTP).
pub trait Head: Verify {
    /// At most `n` guesses at what follows `id`, which has not been read. A `verify` that starts with `id` comes next.
    fn propose(&mut self, id: u32, n: usize) -> Result<Vec<u32>>;
}

/// Drafts from a model's own head (`--mtp`), as many as pay off: none while plain steps are faster.
#[derive(Clone)]
pub struct Heads { most: usize, pace: Pace, pub drafts: (usize, usize) }

impl Heads {
    pub fn new(most: usize) -> Self { Heads { most, pace: Pace::default(), drafts: (0, 0) } }
    pub fn most(&self) -> usize { self.most }

    /// Reads `id`, with drafts when they pay off. `None`: nothing was read.
    pub fn draft(&mut self, m: &mut impl Head, id: u32, room: usize, eos: &[u32], smp: &mut Sampler) -> Result<Option<Drafted>> {
        let most = self.most.min(room.min(m.most()).saturating_sub(1));
        // The last token of a reply says nothing about the others.
        if most == 0 { return Ok(None); }
        let depth = if crate::settings::get().fixed_experts { most } else { self.pace.take(most) };
        let t = std::time::Instant::now();
        let mut draft = if depth > 0 { m.propose(id, depth)? } else { vec![] };
        if let Some(p) = draft.iter().position(|t| eos.contains(t)) { draft.truncate(p); }
        let (n, x) = run(m, id, &draft, eos, smp)?;
        self.drafts.0 += draft.len();
        self.drafts.1 += n;
        self.pace.took(depth, t.elapsed().as_secs_f32(), n + 1);
        Ok(Some(x))
    }
}

/// Finds the draft length that takes the least time for a token, from 0 (no drafts): first it tries longer ones while
/// they get faster, then it stays with the best and now and then looks at the ones beside it.
#[derive(Clone, Default)]
struct Pace {
    /// By length: seconds and tokens, older steps weighing less.
    cost: Vec<(f32, f32)>,
    now: usize,
    left: usize,
    /// The first step of a new length also pays for what it sets up.
    fresh: bool,
    rounds: usize,
}

impl Pace {
    const TRY: usize = 12;
    const STAY: usize = 160;
    const KEEP: f32 = 0.96;

    fn take(&mut self, most: usize) -> usize {
        if self.cost.len() <= most { self.cost.resize(most + 1, (0., 0.)); }
        if self.left == 0 {
            let new = (0..=most).find(|&d| self.cost[d].1 == 0.).filter(|&d| d < 2 || self.best(most) == d - 1);
            let next = new.unwrap_or_else(|| {
                let best = self.best(most);
                self.rounds += 1;
                match self.rounds % 4 { 1 if best < most => best + 1, 3 if best > 0 => best - 1, _ => best }
            });
            self.left = if new.is_some() || next != self.best(most) { Self::TRY } else { Self::STAY };
            self.fresh = next != self.now;
            self.now = next;
        }
        self.left -= 1;
        self.now.min(most)
    }
    fn best(&self, most: usize) -> usize {
        let per = |d: usize| if self.cost[d].1 > 0. { self.cost[d].0 / self.cost[d].1 } else { f32::MAX };
        (0..=most).min_by(|&a, &b| per(a).total_cmp(&per(b))).unwrap()
    }
    fn took(&mut self, depth: usize, secs: f32, tokens: usize) {
        if std::mem::take(&mut self.fresh) { return; }
        let Some(c) = self.cost.get_mut(depth) else { return };
        *c = (c.0 * Self::KEEP + secs, c.1 * Self::KEEP + tokens as f32);
    }
}

/// Drafts from what followed the same tokens earlier in the text (`--spec-type`).
pub struct Ngrams { from: NgramDrafter, pub drafts: (usize, usize) }

impl Ngrams {
    /// None when the options do not ask for them.
    pub fn new(cfg: &NgramConfig, n_vocab: usize, tok: &Tokenizer) -> Result<Option<Self>> {
        if !cfg.is_enabled() { return Ok(None); }
        Ok(Some(Ngrams { from: NgramDrafter::new(NgramConfig { n_vocab, ..cfg.clone() }, Some(tok))?, drafts: (0, 0) }))
    }

    pub fn draft(&mut self, m: &mut impl Verify, id: u32, room: usize, eos: &[u32], smp: &mut Sampler) -> Result<Option<Drafted>> {
        self.from.follow(m.toks());
        let mut draft = self.from.draft(id, room.min(m.most()).saturating_sub(1));
        if let Some(p) = draft.iter().position(|t| eos.contains(t)) { draft.truncate(p + 1); }
        if draft.is_empty() { return Ok(None); }
        let (n, x) = run(m, id, &draft, eos, smp)?;
        self.drafts.0 += draft.len();
        self.drafts.1 += n;
        Ok(Some(x))
    }
}

/// A draft length that follows acceptance (#154): one longer after a draft taken whole, one shorter after a
/// draft with nothing taken; a single rejected draft pauses drafting for `PAUSE` steps, then it tries one again.
/// ponytail: steps on the last verify only; weigh a moving acceptance against measured verify cost if this flaps.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Gate { len: usize, pause: usize }

impl Gate {
    pub(crate) const PAUSE: usize = 16;

    /// Tokens to draft this step, at most `max` (0: step without a draft).
    pub(crate) fn take(&mut self, max: usize) -> usize {
        if self.pause > 0 { self.pause -= 1; return 0; }
        if self.len == 0 { self.len = max; }
        self.len.min(max)
    }

    /// `accepted` of `drafted` draft tokens were taken.
    pub(crate) fn feedback(&mut self, drafted: usize, accepted: usize, max: usize) {
        if drafted == 0 { return; }
        if accepted == drafted { self.len = (drafted + 1).min(max); }
        else if accepted == 0 && drafted == 1 { (self.len, self.pause) = (1, Self::PAUSE); }
        else if accepted == 0 { self.len = drafted - 1; }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A model that counts up by one, to 9 and around again.
    #[derive(Default)]
    struct Counter { toks: Vec<u32>, reads: usize }
    fn row(t: u32) -> Vec<f32> { (0..10).map(|i| if i == (t + 1) % 10 { 9.0 } else { 0.0 }).collect() }
    impl Verify for Counter {
        fn toks(&self) -> &[u32] { &self.toks }
        fn most(&self) -> usize { 8 }
        fn verify(&mut self, toks: &[u32]) -> Result<Vec<Vec<f32>>> { self.reads += 1; self.toks.extend(toks); Ok(toks.iter().map(|&t| row(t)).collect()) }
        fn keep(&mut self, read: &[u32], n: usize) -> Result<()> { self.toks.truncate(self.toks.len() - read.len() + n); Ok(()) }
    }

    #[test]
    fn right_drafts_stay_and_wrong_ones_go_back() {
        let mut m = Counter::default();
        let g = || Sampler::greedy();
        let (n, x) = run(&mut m, 1, &[2, 3, 7, 8], &[9], &mut g()).unwrap();
        assert_eq!((n, x.toks, m.toks.clone()), (2, vec![2, 3], vec![1, 2, 3]));
        assert_eq!(crate::ops::argmax(&x.logits.unwrap()), 4);
        // All of them, and none.
        assert_eq!(run(&mut m, 4, &[5, 6], &[9], &mut g()).unwrap().1.toks, [5, 6]);
        assert_eq!(run(&mut m, 7, &[1], &[9], &mut g()).unwrap().0, 0);
        assert_eq!(m.toks, [1, 2, 3, 4, 5, 6, 7]);
        // The end token is left for the next pick, or comes back as picked, but is never read.
        let (n, x) = run(&mut m, 8, &[9, 0], &[9], &mut g()).unwrap();
        assert!(n == 0 && x.toks.is_empty() && crate::ops::argmax(&x.logits.unwrap()) == 9);
        // A token that may not come: neither from a draft nor as the next one.
        let (n, x) = run(&mut m, 1, &[2, 3], &[9], &mut Sampler { ban: Some(3), ..g() }).unwrap();
        assert!(n == 1 && x.logits.unwrap()[3] == f32::NEG_INFINITY && m.toks.ends_with(&[1, 2]));
        let mut warm = Sampler { temp: 0.01, ..Sampler::greedy() };
        let (n, x) = run(&mut m, 7, &[8, 9, 0], &[9], &mut warm).unwrap();
        assert_eq!((n, x.toks, x.logits.is_none()), (1, vec![8, 9], true));
        assert_eq!(m.toks[m.toks.len() - 2..], [7, 8]);
    }

    #[test]
    fn ngrams_draft_what_followed_before() {
        let mut m = Counter { toks: (0..30).map(|i| i % 10).collect(), reads: 0 };
        let cfg = NgramConfig { types: vec![crate::ngram::SpecType::NgramSimple], size_n: 3, draft_max: 5, n_vocab: 10, ..Default::default() };
        let mut ng = Ngrams { from: NgramDrafter::new(cfg, None).unwrap(), drafts: (0, 0) };
        let x = ng.draft(&mut m, 0, 100, &[], &mut Sampler::greedy()).unwrap().expect("a repeated text gives drafts");
        assert!(!x.toks.is_empty() && x.toks.iter().enumerate().all(|(i, &t)| t == (i as u32 + 1) % 10));
        assert_eq!((m.reads, ng.drafts.0, ng.drafts.1), (1, x.toks.len(), x.toks.len()));
        // Another text in the same sequence.
        m.toks = vec![5, 1, 7];
        assert!(ng.draft(&mut m, 2, 100, &[], &mut Sampler::greedy()).unwrap().is_none());
    }

    impl Head for Counter {
        /// Right, but for the token after a 5.
        fn propose(&mut self, id: u32, n: usize) -> Result<Vec<u32>> { Ok((1..=n as u32).map(|i| if (id + i) % 10 == 6 { 0 } else { (id + i) % 10 }).collect()) }
    }

    #[test]
    fn a_head_gives_the_text_of_plain_steps() {
        let mut m = Counter::default();
        let mut h = Heads::new(3);
        let mut text = vec![1u32];
        while text.len() < 400 {
            let x = h.draft(&mut m, *text.last().unwrap(), 100, &[], &mut Sampler::greedy()).unwrap().unwrap();
            text.extend(&x.toks);
            text.push(crate::ops::argmax(&x.logits.unwrap()) as u32);
        }
        assert!(text.iter().enumerate().all(|(i, &t)| t == (i as u32 + 1) % 10));
        assert_eq!(m.toks, text[..text.len() - 1]);
        assert!(h.drafts.1 > 0 && h.drafts.1 < h.drafts.0, "{:?}", h.drafts);
        // No room for a draft: the plain step is the caller's.
        assert!(h.draft(&mut m, 1, 1, &[], &mut Sampler::greedy()).unwrap().is_none());
    }

    #[test]
    fn pace_settles_on_the_fastest_length() {
        // Seconds a step and tokens it gives, by length: drafts lose, then a text comes where two win.
        let mut p = Pace::default();
        let count = |p: &mut Pace, step: [(f32, usize); 4], n: usize| {
            let mut used = [0; 4];
            for _ in 0..n { let d = p.take(3); used[d] += 1; p.took(d, step[d].0, step[d].1); }
            used
        };
        let used = count(&mut p, [(1., 1), (2.5, 2), (4., 2), (5., 2)], 2000);
        assert!(used[0] > 1850, "{used:?}");
        count(&mut p, [(1., 1), (1.5, 2), (1.8, 3), (3., 3)], 2000);
        let used = count(&mut p, [(1., 1), (1.5, 2), (1.8, 3), (3., 3)], 2000);
        assert!(used[2] > 1700, "{used:?}");
    }

    #[test]
    fn draft_gate_ramps_down_to_a_pause_and_back() {
        let mut g = Gate::default();
        assert_eq!(g.take(6), 6); // cold start drafts the full cap
        g.feedback(6, 6, 6); // taken whole: holds the cap
        assert_eq!(g.take(6), 6);
        g.feedback(6, 0, 6); // nothing taken: one shorter
        assert_eq!(g.take(6), 5);
        g.feedback(5, 3, 6); // partial accept: unchanged
        assert_eq!(g.take(6), 5);
        g.feedback(5, 0, 6);
        assert_eq!(g.take(6), 4);
        g.feedback(4, 0, 6);
        assert_eq!(g.take(6), 3);
        g.feedback(3, 0, 6);
        assert_eq!(g.take(6), 2);
        g.feedback(2, 0, 6);
        assert_eq!(g.take(6), 1);
        g.feedback(1, 0, 6); // a single rejected draft pauses drafting
        for _ in 0..Gate::PAUSE {
            assert_eq!(g.take(6), 0);
        }
        assert_eq!(g.take(6), 1); // then it tries one again
        g.feedback(1, 1, 6); // accepted: ramps back
        assert_eq!(g.take(6), 2);
    }
}
