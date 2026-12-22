//! Where experts missing from VRAM run is measured, not guessed: a copy over PCIe 3.0 loses against the CPU, one over
//! PCIe 5.0 to a fast GPU can win. The ways next to the current one get a try now and then, less and less often while
//! none is faster.

/// Trials without a comparison after a change, and at most.
const HOLD: usize = 8;
const MAX_HOLD: usize = 512;
/// A way has to take this share of the time to be chosen: less is noise.
const GAIN: f32 = 0.95;

pub(super) struct Tuner {
    ways: usize,
    /// Costs that make up a trial.
    trial: usize,
    best: usize,
    sum: f32,
    n: usize,
    /// The comparison under way: the best way, its neighbours, and the best way again, since the cost of a chunk grows
    /// along a text. With the costs so far.
    round: Vec<usize>,
    costs: Vec<f32>,
    hold: usize,
    wait: usize,
}

impl Tuner {
    /// Starts with way 0 of `ways`, which are in order: each lies between its neighbours.
    pub(super) fn new(ways: usize, trial: usize) -> Self {
        Self { ways, trial, best: 0, sum: 0., n: 0, round: vec![], costs: vec![], hold: HOLD, wait: 1 }
    }

    pub(super) fn way(&self) -> usize { self.round.get(self.costs.len()).copied().unwrap_or(self.best) }

    /// The current way cost this much time. True when another way than before turned out to be the best.
    pub(super) fn record(&mut self, cost: f32) -> bool {
        self.sum += cost;
        self.n += 1;
        if self.n < self.trial { return false; }
        let mean = self.sum / self.n as f32;
        (self.sum, self.n) = (0., 0);
        if self.round.is_empty() {
            self.wait -= 1;
            if self.wait == 0 {
                let near = [self.best.checked_sub(1), Some(self.best + 1)].into_iter().flatten().filter(|&w| w < self.ways);
                self.round = std::iter::once(self.best).chain(near).chain([self.best]).collect();
            }
            return false;
        }
        self.costs.push(mean);
        if self.costs.len() < self.round.len() { return false; }
        let (round, costs) = (std::mem::take(&mut self.round), std::mem::take(&mut self.costs));
        let last = round.len() - 1;
        let base = (costs[0] + costs[last]) / 2.;
        let least = (1..last).min_by(|&a, &b| costs[a].total_cmp(&costs[b])).unwrap();
        if costs[least] < GAIN * base {
            self.best = round[least];
            // The next one may be better still.
            (self.hold, self.wait) = (HOLD, 1);
            return true;
        }
        // One that lost clearly is not worth the slow tokens soon.
        self.hold = (self.hold * if costs[least] > 1.2 * base { 4 } else { 2 }).min(MAX_HOLD);
        self.wait = self.hold;
        false
    }
}

/// CPU shares of the experts a prompt chunk misses in VRAM.
const SHARES: [f64; 3] = [0.62, 0.3, 0.0];

/// The choices of one model on one machine, shared by its sequences.
pub(super) struct Tuning {
    decode: Tuner,
    batch: Tuner,
    /// The first chunk of a text and later ones, which cost more.
    prompt: [Tuner; 2],
}

impl Default for Tuning {
    fn default() -> Self {
        Self { decode: Tuner::new(2, 8), batch: Tuner::new(2, 8), prompt: std::array::from_fn(|_| Tuner::new(SHARES.len(), 1)) }
    }
}

impl Tuning {
    /// Whether decoding copies the experts it misses to the GPU. A fixed CPU share of 0 or 1 decides it.
    pub(super) fn streams(&self, share: Option<f64>, batch: bool) -> bool {
        match share {
            Some(f) if f <= 0. => true,
            Some(f) if f >= 1. => false,
            _ => (if batch { &self.batch } else { &self.decode }).way() == 1,
        }
    }

    pub(super) fn share(&self, fixed: Option<f64>, first: bool) -> f64 {
        fixed.unwrap_or_else(|| SHARES[self.prompt[!first as usize].way()])
    }

    pub(super) fn decoded(&mut self, n: usize, ms: f32) {
        let t = if n > 1 { &mut self.batch } else { &mut self.decode };
        if t.record(ms / n as f32) {
            crate::say!("NemoChonk: experts missing from VRAM run on the {} while decoding{}: faster here",
                ["CPU", "GPU"][t.best], if n > 1 { " several replies" } else { "" });
        }
    }

    pub(super) fn read(&mut self, first: bool, n: usize, ms: f32) {
        let t = &mut self.prompt[!first as usize];
        if t.record(ms / n as f32) { crate::say!("NemoChonk: --cpu-frac {} is fastest here for prompts", SHARES[t.best]); }
    }
}

#[test]
fn tuner_finds_and_follows_the_fastest_way() {
    fn run(t: &mut Tuner, cost: [f32; 3], n: usize, drift: f32) -> [usize; 3] {
        let mut used = [0; 3];
        for i in 0..n { used[t.way()] += 1; t.record(cost[t.way()] * [0.99, 1.01][i % 2] * (1. + drift * i as f32)); }
        used
    }
    let mut t = Tuner::new(3, 2);
    run(&mut t, [10., 8., 6.], 24, 0.);
    assert_eq!(t.best, 2, "one step after another");
    let used = run(&mut t, [10., 8., 6.], 4000, 0.);
    assert!(used[2] > 3900, "{used:?}");
    // The machine changes.
    run(&mut t, [5., 8., 30.], 8000, 0.);
    assert_eq!(t.best, 0);
    // Chunks that cost more and more, and one way that is a little slower.
    let mut t = Tuner::new(3, 1);
    let used = run(&mut t, [10., 10.5, 20.], 100, 0.02);
    assert!(t.best == 0 && used[2] == 0 && used[1] <= 4, "{used:?}");
}
