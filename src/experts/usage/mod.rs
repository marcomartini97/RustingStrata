//! How much each routed expert is used, over all layers of a model: the one ranking behind VRAM, RAM and disk. It fades
//! with the text and is saved between runs.
//!
//! Replies and prompts count apart. A prompt has thousands of tokens for a reply's hundreds, but the reply pays for each
//! miss: a prompt moves some experts for the reply that follows, and is forgotten after that.
mod profile;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
enum Tier {
    Gpu,
    Ram,
    #[default]
    Disk,
}

#[derive(Default, Clone, Copy)]
struct Entry {
    recent: f32,
    history: f32,
    /// Uses by the prompt being read. Only where VRAM is ranked.
    prompt: f32,
    tier: Tier,
    touched: bool,
}

/// Experts to read ahead into the page cache and to give up there, after the tiers were ranked again.
#[derive(Default)]
pub(crate) struct Moves { pub warm: Vec<(usize, usize)>, pub cool: Vec<(usize, usize)> }

/// How fast routing statistics fade, and how much a prompt adds to them.
#[derive(Clone, Copy)]
struct Aging {
    /// Decode tokens between two re-rankings, and what is kept of each count at one.
    every: usize,
    /// A chunk of at least this many tokens re-ranks at once.
    chunk: usize,
    recent: f32,
    history: f32,
    /// Weight of `history` against `recent` in the ranking.
    past: f32,
    /// A prompt chunk counts like at most this many decoded tokens.
    prompt: f32,
}

impl Aging {
    /// RAM and disk only.
    const HOST: Self = Self { every: 16, chunk: 2, recent: 0.75, history: 0.984375, past: 0.01, prompt: 32.0 };
    /// For VRAM slots that are swapped every few tokens.
    const SWAPPED: Self = Self { every: 8, chunk: 32, recent: 0.95, history: 0.998, past: 0.1, prompt: 0.0 };
}

/// What a prompt weighs against the recent replies at least; more while there are few of those.
const PROMPT: f32 = 0.25;

/// Whether an expert with score `new` should take the slot of one with `old`. Replaying the routes of 14 mixed prompts
/// (NemoChonk Nano and Qwen4 35B, 6 to 35% of the experts in VRAM), replies hit 57% with 3.6 swaps a token. Without
/// `history` in the score, at 1.5 times and 2 uses more, it was 57% with 4.8.
pub(crate) fn beats(new: f32, old: f32) -> bool { new >= 1.25 * old + 2.0 }

/// While one lives, nothing is counted.
pub(crate) struct Quiet(());
static QUIET: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
impl Quiet { pub(crate) fn new() -> Self { QUIET.fetch_add(1, std::sync::atomic::Ordering::Relaxed); Quiet(()) } }
impl Drop for Quiet { fn drop(&mut self) { QUIET.fetch_sub(1, std::sync::atomic::Ordering::Relaxed); } }
fn quiet() -> bool { QUIET.load(std::sync::atomic::Ordering::Relaxed) > 0 }

pub(crate) struct Usage {
    entries: Vec<Entry>,
    per_layer: usize,
    /// Bytes of one expert, by layer.
    bytes: Vec<usize>,
    vram: usize,
    ram: usize,
    steps: usize,
    ranked: bool,
    order: Vec<(usize, f32)>,
    profile: Option<profile::Profile>,
    aging: Aging,
    /// By layer, what one use by the prompt counts.
    blend: Vec<f32>,
    prompted: bool,
}

impl Usage {
    /// The table for `bytes[layer]` bytes per expert. `ram`: what the RAM tier holds, 0 when the whole model is in RAM.
    /// `vram`: the experts also have VRAM slots. `file`: the model whose saved table it goes on with.
    pub(crate) fn new(file: Option<&crate::files::gguf::Gguf>, bytes: Vec<usize>, per_layer: usize, ram: usize, vram: bool) -> Self {
        let layers = bytes.len();
        let mut t = Self {
            entries: vec![Entry::default(); bytes.len() * per_layer],
            per_layer, bytes, vram: 0, ram, steps: 0, ranked: false, order: vec![], profile: None,
            aging: if vram { Aging::SWAPPED } else { Aging::HOST },
            blend: vec![0.0; layers], prompted: false,
        };
        if let Some(p) = file.and_then(profile::Profile::for_model) { t.attach(p); }
        t
    }

    /// The table of a cache with a profile of its own: `history` is what it saved, `per_token` the experts a token picks.
    pub(crate) fn from_history(per_layer: usize, history: &[f32], per_token: usize) -> Self {
        let mut t = Self::new(None, vec![1; history.len() / per_layer.max(1)], per_layer, 0, true);
        // The recent counts start at the size routing gives them, so that the first tokens move no more than later ones.
        let full = t.full(per_token as f32);
        for (e, h) in t.entries.chunks_mut(per_layer.max(1)).zip(history.chunks(per_layer.max(1))) {
            let sum = h.iter().sum::<f32>();
            for (e, &h) in e.iter_mut().zip(h) { (e.recent, e.history) = (if sum > 0.0 { h * full / sum } else { 0.0 }, h); }
        }
        t
    }

    pub(crate) fn history(&self) -> Vec<f32> { self.entries.iter().map(|e| e.history).collect() }

    /// Sum of a layer's recent counts once replies have run for a while.
    fn full(&self, per_token: f32) -> f32 { per_token * self.aging.every as f32 / (1.0 - self.aging.recent) }

    /// Count the experts that a prompt chunk of `nt` tokens picked.
    pub(crate) fn observe_prompt(&mut self, il: usize, nt: usize, picks: impl IntoIterator<Item = usize>) {
        if quiet() { return; }
        let mut n = 0;
        let r = il * self.per_layer..(il + 1) * self.per_layer;
        for e in picks { self.entries[r.start + e].prompt += 1.0; n += 1; }
        let full = self.full(n as f32 / nt.max(1) as f32);
        let (recent, prompt) = self.entries[r].iter().fold((0.0, 0.0), |(a, b), e| (a + e.recent, b + e.prompt));
        if prompt > 0.0 { self.blend[il] = ((1.0 - recent / full).max(PROMPT) * full / prompt).min(1.0); }
        self.prompted = true;
    }

    /// The reply has begun: the prompt no longer counts.
    pub(crate) fn forget_prompt(&mut self) {
        if !std::mem::take(&mut self.prompted) { return; }
        for e in &mut self.entries { e.prompt = 0.0; }
        self.blend.fill(0.0);
    }

    /// Count the experts that `nt` tokens picked in layer `il`, one item a use.
    pub(crate) fn observe(&mut self, il: usize, nt: usize, picks: impl IntoIterator<Item = usize>) {
        if quiet() { return picks.into_iter().for_each(drop); }
        let swapped = self.aging.prompt == 0.0;
        if swapped && nt >= self.aging.chunk { return self.observe_prompt(il, nt, picks); }
        // Where RAM is the fastest tier a long prompt fills the history in full.
        let weight = if swapped { 1.0 } else { 1.0f32.min(self.aging.prompt / nt.max(1) as f32) };
        for e in picks {
            let item = &mut self.entries[il * self.per_layer + e];
            item.recent += weight;
            item.history += 1.0;
            item.touched = true;
        }
    }

    /// How much expert `e` of layer `il` is used, 0 if it never was.
    pub(crate) fn score(&self, il: usize, e: usize) -> f32 {
        self.value(il * self.per_layer + e)
    }

    fn value(&self, i: usize) -> f32 {
        let item = &self.entries[i];
        item.recent + self.aging.past * item.history + self.blend[i / self.per_layer] * item.prompt
    }

    /// Bytes of experts that live in VRAM: the RAM tier starts after the most used ones.
    pub(crate) fn set_vram(&mut self, bytes: usize) { self.vram = bytes; }

    /// Whether the expert belongs in RAM.
    pub(crate) fn hot(&self, il: usize, e: usize) -> bool { self.entries[il * self.per_layer + e].tier == Tier::Ram }

    /// The experts of the RAM tier, most used first.
    pub(crate) fn warm(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        let n = self.per_layer;
        self.order.iter().filter_map(move |&(i, _)| (self.entries[i].tier == Tier::Ram).then_some((i / n, i % n)))
    }

    /// After a chunk of `nt` tokens. Whether the statistics are due for a new placement; `age` follows it.
    pub(crate) fn advance(&mut self, nt: usize) -> bool {
        if quiet() { return false; }
        self.changed(nt);
        if self.aging.prompt == 0.0 {
            // A prompt chunk places experts at once and lets nothing fade.
            if nt >= self.aging.chunk { return true; }
            self.forget_prompt();
        }
        self.steps += nt;
        nt >= self.aging.chunk || self.steps >= self.aging.every
    }

    /// Whether the next decoded token makes the statistics due.
    pub(crate) fn soon(&self) -> bool { self.steps + 4 >= self.aging.every }

    /// Fade the statistics, and rank the tiers again when RAM does not hold every expert.
    pub(crate) fn age(&mut self) -> Moves {
        if self.ram > 0 {
            let moves = self.rank(!self.prompted);
            self.checkpoint(false);
            return moves;
        }
        if !self.prompted { self.fade(); }
        Moves::default()
    }

    pub(crate) fn fade(&mut self) {
        if quiet() { return; }
        for item in &mut self.entries {
            item.recent *= self.aging.recent;
            item.history *= self.aging.history;
        }
        self.steps = 0;
    }

    pub(crate) fn save(&mut self) { self.checkpoint(true); }

    /// Rank across all layers. At close scores an expert keeps its tier, to avoid repeated copies.
    fn rank(&mut self, age: bool) -> Moves {
        let mut moves = Moves::default();
        self.order.clear();
        for (i, item) in self.entries.iter().enumerate() {
            if item.history == 0.0 && item.prompt == 0.0 { continue; }
            let cost = self.bytes[i / self.per_layer].max(1) as f32;
            let keep = if item.tier == Tier::Gpu { 1.2 } else { 1.0 };
            self.order.push((i, self.value(i) * keep / cost));
        }
        self.order.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let (mut vram, mut ram, mut warm) = (self.vram, self.ram, 64usize << 20);
        for &(i, _) in &self.order {
            let id = (i / self.per_layer, i % self.per_layer);
            let cost = self.bytes[id.0];
            let item = &mut self.entries[i];
            let target = if cost <= vram { vram -= cost; Tier::Gpu } else if cost <= ram { ram -= cost; Tier::Ram } else { Tier::Disk };
            if target == Tier::Ram && item.tier != Tier::Ram && self.ranked && cost <= warm {
                moves.warm.push(id);
                warm -= cost;
            }
            // A broad prompt also touches experts that never earned a place in RAM.
            if self.ram > 0 && target == Tier::Disk && (item.tier != Tier::Disk || item.touched) { moves.cool.push(id); }
            item.touched = false;
            item.tier = target;
            if age {
                item.recent *= self.aging.recent;
                item.history *= self.aging.history;
            }
        }
        self.ranked = true;
        if age { self.steps = 0; }
        moves
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn uses(v: &[(usize, usize)]) -> Vec<usize> { v.iter().flat_map(|&(e, c)| vec![e; c]).collect() }

    #[test]
    fn experts_move_across_layers_and_tiers() {
        let mut t = Usage::new(None, vec![10, 10], 3, 20, false);
        t.set_vram(10);
        t.observe(0, 4, uses(&[(0, 3), (2, 1)]));
        t.observe(1, 4, uses(&[(1, 4), (0, 2)]));
        t.age();
        let tiers = |t: &Usage| t.entries.iter().map(|e| e.tier).collect::<Vec<_>>();
        use Tier::*;
        assert_eq!(tiers(&t), [Ram, Disk, Disk, Ram, Gpu, Disk]);
        for _ in 0..16 { t.observe(0, 1, uses(&[(2, 1)])); }
        let moves = t.age();
        assert_eq!(tiers(&t), [Ram, Disk, Gpu, Disk, Ram, Disk]);
        assert_eq!((moves.warm, moves.cool), (vec![(1, 1)], vec![(1, 0)]));
    }

    #[test]
    fn a_prompt_counts_for_the_start_of_the_reply() {
        let mut t = Usage::from_history(4, &[1.0, 1.0, 0.0, 0.0], 2);
        let start = t.score(0, 0);
        // A huge prompt of other experts: they get a quarter of a reply's weight and do not displace its own.
        t.observe(0, 1000, uses(&[(2, 1500), (3, 500)]));
        assert!(t.advance(1000));
        t.age();
        assert!((t.score(0, 2) + t.score(0, 3) - 80.0).abs() < 0.1 && t.score(0, 2) < start && t.score(0, 0) == start);
        assert!(!t.advance(1), "a reply is ranked every 8 tokens");
        assert_eq!(t.score(0, 2), 0.0);
        // With nothing learned yet the prompt has the full weight.
        let mut t = Usage::from_history(4, &[0.0; 4], 2);
        t.observe(0, 1000, uses(&[(2, 2000)]));
        assert!((t.score(0, 2) - 320.0).abs() < 0.1);
        assert!(beats(2.0, 0.0) && !beats(1.0, 0.0) && !beats(12.0, 10.0));
    }

    #[test]
    fn whole_experts_fit_mixed_sizes() {
        let mut t = Usage::new(None, vec![11, 5], 2, 11, false);
        t.set_vram(10);
        t.observe(0, 64, uses(&[(0, 64), (1, 2)]));
        t.observe(1, 64, uses(&[(0, 3), (1, 1)]));
        t.age();
        assert_eq!(t.entries[0].tier, Tier::Ram);
        t.set_vram(0);
        t.age();
        assert!(t.entries.iter().all(|e| e.tier != Tier::Gpu));
    }

    #[test]
    fn ranks_across_layers_without_experts() {
        // Layer one has none. There is room for just one expert.
        let mut t = Usage::new(None, vec![100, 0, 100], 3, 100, false);
        t.observe(0, 4, uses(&[(1, 2), (2, 1)]));
        t.observe(2, 4, uses(&[(0, 4)]));
        assert!(t.advance(4));
        t.age();
        assert_eq!(t.warm().collect::<Vec<_>>(), [(2, 0)]);
        assert!(t.hot(2, 0) && !t.hot(0, 1));
        t.observe(0, 16, uses(&[(1, 16)]));
        assert!(t.advance(16));
        t.age();
        assert_eq!(t.warm().collect::<Vec<_>>(), [(0, 1)]);
        // The most used expert moves to VRAM, which frees its place in RAM for the next one.
        t.set_vram(100);
        t.age();
        assert_eq!(t.warm().collect::<Vec<_>>(), [(2, 0)]);
    }
}
