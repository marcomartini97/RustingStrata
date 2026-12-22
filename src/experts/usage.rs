//! How much each routed expert is used, over all layers of a model: the one ranking behind VRAM, RAM and disk. It fades
//! with the text and is saved between runs.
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
    /// For VRAM slots that are swapped every few tokens. Replaying 14 prompts of NemoChonk Nano routes over 1800 slots,
    /// decode hits 53% with these and 48% with `HOST`, with fewer swaps.
    const SWAPPED: Self = Self { every: 8, chunk: 32, recent: 0.95, history: 0.998, past: 0.1, prompt: 8.0 };
}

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
}

impl Usage {
    /// The table for `bytes[layer]` bytes per expert. `ram`: what the RAM tier holds, 0 when the whole model is in RAM.
    /// `vram`: the experts also have VRAM slots. `file`: the model whose saved table it goes on with.
    pub(crate) fn new(file: Option<&crate::gguf::Gguf>, bytes: Vec<usize>, per_layer: usize, ram: usize, vram: bool) -> Self {
        let mut t = Self {
            entries: vec![Entry::default(); bytes.len() * per_layer],
            per_layer, bytes, vram: 0, ram, steps: 0, ranked: false, order: vec![], profile: None,
            aging: if vram { Aging::SWAPPED } else { Aging::HOST },
        };
        if let Some(p) = file.and_then(profile::Profile::for_model) { t.attach(p); }
        t
    }

    /// Count the experts that `nt` tokens picked in layer `il`, one item a use.
    pub(crate) fn observe(&mut self, il: usize, nt: usize, picks: impl IntoIterator<Item = usize>) {
        let weight = 1.0f32.min(self.aging.prompt / nt.max(1) as f32);
        // Where RAM is the fastest tier a long prompt fills the history in full.
        let long = if self.aging.past > Aging::HOST.past { weight } else { 1.0 };
        for e in picks {
            let item = &mut self.entries[il * self.per_layer + e];
            item.recent += weight;
            item.history += long;
            item.touched = true;
        }
    }

    /// How much expert `e` of layer `il` is used, 0 if it never was.
    pub(crate) fn score(&self, il: usize, e: usize) -> f32 {
        let item = &self.entries[il * self.per_layer + e];
        item.recent + self.aging.past * item.history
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
        self.changed(nt);
        self.steps += nt;
        nt >= self.aging.chunk || self.steps >= self.aging.every
    }

    /// Whether the next decoded token makes the statistics due.
    pub(crate) fn soon(&self) -> bool { self.steps + 4 >= self.aging.every }

    /// Fade the statistics, and rank the tiers again when RAM does not hold every expert.
    pub(crate) fn age(&mut self) -> Moves {
        if self.ram > 0 {
            let moves = self.rank(true);
            self.checkpoint(false);
            return moves;
        }
        for item in &mut self.entries {
            item.recent *= self.aging.recent;
            item.history *= self.aging.history;
        }
        self.steps = 0;
        Moves::default()
    }

    pub(crate) fn save(&mut self) { self.checkpoint(true); }

    /// Rank across all layers. At close scores an expert keeps its tier, to avoid repeated copies.
    fn rank(&mut self, age: bool) -> Moves {
        let mut moves = Moves::default();
        self.order.clear();
        for (i, item) in self.entries.iter().enumerate() {
            if item.history == 0.0 { continue; }
            let cost = self.bytes[i / self.per_layer].max(1) as f32;
            let keep = if item.tier == Tier::Gpu { 1.2 } else { 1.0 };
            self.order.push((i, (item.recent + self.aging.past * item.history) * keep / cost));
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
        self.steps = 0;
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
