//! The CPU's share of the experts missing from VRAM, for all models: it finds its value by itself, from 0 (the GPU gets
//! copies of all) to 1.
//!
//! Which way to go is told by the side that waits for the other. Whether it pays is measured: more work on the side that
//! was idle can still cost more than it saves. Over PCIe 3.0 to a small card the CPU should take nearly everything, over
//! PCIe 5.0 to a fast one nothing. The warm-up of a server tries values one after another; later ones are tried now and
//! then, less and less often while none is faster.
use std::sync::{Arc, Mutex, atomic::{AtomicUsize, Ordering::Relaxed}};

/// Trials between two tries once the share is settled, at first and at most.
const HOLD: usize = 8;
const MAX_HOLD: usize = 512;
/// A share has to take this part of the time to be chosen: less is noise.
const GAIN: f32 = 0.97;
/// The first change tried and the smallest.
const STEP: f32 = 0.25;
const LEAST: f32 = 0.1;

/// Tries of shares that have not settled yet, for `warming`.
static TRIED: AtomicUsize = AtomicUsize::new(0);

/// How many values were tried so far while looking for the first good one: a warm-up is done when this stays the same.
pub(crate) fn tried() -> usize { TRIED.load(Relaxed) }

/// What some work with missing experts took.
#[derive(Clone, Copy, Default)]
pub(crate) struct Cost {
    /// Seconds, and what they are for: tokens, or uses of missing experts.
    pub secs: f32,
    pub units: f32,
    /// Seconds each side worked, both 0 when unknown.
    pub gpu: f32,
    pub cpu: f32,
}

#[derive(Debug)]
struct State {
    now: f32,
    step: f32,
    settled: bool,
    n: usize,
    sum: [f32; 4],
    /// The value on trial and the times of the comparison so far: the present share, the other, and the present again,
    /// since a token costs more and more along a text.
    other: Option<f32>,
    times: Vec<f32>,
    /// Whether going down and going up have lost since the last change.
    lost: [bool; 2],
    hold: usize,
    wait: usize,
}

/// The share for one kind of work, the same for all sequences of a model.
#[derive(Clone, Debug)]
pub(crate) struct Share { state: Arc<Mutex<State>>, trial: usize, pinned: bool, what: &'static str }

impl Share {
    /// Starts at `start`, for the work called `what` in the log. `trial`: the costs that make up one measurement.
    pub(crate) fn new(what: &'static str, start: f32, trial: usize) -> Self {
        let s = State { now: start, step: STEP, settled: false, n: 0, sum: [0.0; 4], other: None, times: vec![], lost: [false; 2], hold: HOLD, wait: 0 };
        Self { state: Arc::new(Mutex::new(s)), trial: trial.max(1), pinned: false, what }
    }
    /// Always this one, unless the user says otherwise.
    pub(crate) fn pinned(at: f32) -> Self { Self { pinned: true, ..Self::new("", at, 1) } }

    /// The share to use now, and whether it is fixed: without a GPU, by the model or by `--cpu-frac`.
    pub(crate) fn get(&self) -> (f32, bool) {
        if crate::deepseek::mat::dev_info().is_none() { return (1.0, true); }
        self.or(crate::settings::cpu_share())
    }
    pub(crate) fn or(&self, user: Option<f32>) -> (f32, bool) {
        (user.unwrap_or_else(|| self.now()).clamp(0.0, 1.0), self.fixed() || user.is_some())
    }
    /// Runs that must repeat exactly keep the start value.
    fn fixed(&self) -> bool { self.pinned || crate::settings::get().fixed_experts }
    pub(crate) fn now(&self) -> f32 {
        let s = self.lock();
        s.other.filter(|_| s.times.len() == 1).unwrap_or(s.now)
    }
    fn lock(&self) -> std::sync::MutexGuard<'_, State> { self.state.lock().unwrap_or_else(|e| e.into_inner()) }

    /// Work done with the share of `get`, when that was not fixed.
    pub(crate) fn took(&self, c: Cost) {
        if self.fixed() || c.units <= 0.0 { return; }
        let s = &mut *self.lock();
        for (a, b) in s.sum.iter_mut().zip([c.secs, c.units, c.gpu, c.cpu]) { *a += b; }
        s.n += 1;
        if s.n < self.trial { return; }
        let [secs, units, gpu, cpu] = std::mem::take(&mut s.sum);
        s.n = 0;
        let was = (s.settled, s.now);
        s.measured(secs / units, if gpu + cpu > 0.0 { (gpu - cpu) / (gpu + cpu) } else { 0.0 });
        if s.settled && was != (true, s.now) { crate::say!("{}: the CPU runs {:.0}% of the experts missing from VRAM, the fastest share here", self.what, 100.0 * s.now); }
    }
}

impl State {
    /// `lean`: how much longer the GPU worked than the CPU, from -1 to 1.
    fn measured(&mut self, time: f32, lean: f32) {
        let Some(other) = self.other else {
            self.wait = self.wait.saturating_sub(1);
            if self.wait == 0 { self.propose(time, lean); }
            return;
        };
        self.times.push(time);
        if self.times.len() < 3 { return; }
        let base = (self.times[0] + self.times[2]) / 2.0;
        let up = other > self.now;
        self.other = None;
        if self.times[1] < GAIN * base {
            self.now = other;
            // It came from there.
            self.lost = [false; 2];
            self.lost[!up as usize] = true;
            self.step = (1.5 * self.step).min(0.5);
            self.wait = 1;
        } else {
            self.lost[up as usize] = true;
            if self.settled { self.rest(); } else { self.propose(self.times[2], lean); }
        }
    }

    /// Try a share next to the present one, which just took `time`.
    fn propose(&mut self, time: f32, lean: f32) {
        loop {
            for up in if lean > 0.0 { [true, false] } else { [false, true] } {
                if self.lost[up as usize] { continue; }
                let to = self.now + if up { self.step } else { -self.step };
                let to = if to < 0.04 { 0.0 } else if to > 0.96 { 1.0 } else { to };
                if to == self.now { self.lost[up as usize] = true; continue; }
                (self.other, self.times) = (Some(to), vec![time]);
                if !self.settled { TRIED.fetch_add(1, Relaxed); }
                return;
            }
            self.lost = [false; 2];
            self.step /= 2.0;
            if self.step < LEAST {
                self.settled = true;
                self.step = STEP / 2.0;
                return self.rest();
            }
        }
    }

    fn rest(&mut self) {
        self.wait = self.hold;
        self.hold = (2 * self.hold).min(MAX_HOLD);
        // Both ways lost: start over next time.
        if self.lost == [true; 2] { self.lost = [false; 2]; }
    }
}

/// The shares of a model that reads prompts in chunks and decodes one sequence or several.
#[derive(Clone, Debug)]
pub(crate) struct Shares {
    pub decode: Share,
    pub batch: Share,
    /// The first chunk of a text and later ones, which cost more.
    prompt: [Share; 2],
}

impl Shares {
    /// Decoding starts on the CPU, where a token's few experts need no copy.
    pub(crate) fn new(prompt: f32) -> Self {
        Self { decode: Share::new("decoding", 1.0, 8), batch: Share::new("decoding together", 1.0, 8), prompt: ["prompts", "long prompts"].map(|w| Share::new(w, prompt, 1)) }
    }
    pub(crate) fn prompt(&self, first: bool) -> &Share { &self.prompt[!first as usize] }
}

/// The shares of a model whose prompt chunks also learn what experts cost (`Rates`). All sequences of the model share it.
#[derive(Clone, Debug)]
pub(crate) struct Tuner {
    shares: Shares,
    rates: Rates,
    /// `--cpu-frac`.
    pub user: Option<f32>,
}

impl Tuner {
    /// `prompt`: the share of prompt chunks before anything is known.
    pub(crate) fn new(prompt: f32, user: Option<f32>) -> Self { Self { shares: Shares::new(prompt), rates: Rates::default(), user } }
    /// The CPU's share for the next `n` tokens of a text, and whether it is fixed. `first`: they begin the text.
    pub(crate) fn share(&self, n: usize, first: bool) -> (f32, bool) { self.of(n, first).or(self.user) }
    /// The share when several sequences decode together.
    pub(crate) fn together(&self) -> f32 { self.shares.batch.or(self.user).0 }
    fn of(&self, n: usize, first: bool) -> &Share { if n == 1 { &self.shares.decode } else { self.shares.prompt(first) } }
    pub(crate) fn fit(&self) -> Option<Fit> { self.rates.get() }
    pub(crate) fn learn(&self, layers: &[Ran]) { self.rates.learn(layers) }

    /// `n` tokens of a text took `cost`; `full`: the size of a whole chunk, since the rest of a prompt tells little. Once
    /// the costs of experts are known they decide, not the share.
    pub(crate) fn took(&self, n: usize, first: bool, full: usize, cost: Cost) {
        if self.user.is_none() && (n == 1 || self.rates.get().is_none() && 2 * n >= full) { self.of(n, first).took(cost); }
    }
    pub(crate) fn took_together(&self, cost: Cost) { if self.user.is_none() { self.shares.batch.took(cost); } }
}

/// The experts of one layer in a prompt chunk, as they ran. Work is uses times the MiB of an expert.
#[derive(Clone, Copy, Default)]
pub(crate) struct Ran {
    pub cpu_secs: f32,
    pub cpu_work: f32,
    pub gpu_secs: f32,
    pub gpu_work: f32,
    /// MiB copied to the GPU for this chunk.
    pub copied: f32,
    /// The GPU ran the attention of the layer in the same time.
    pub attention: bool,
}

/// What experts cost on each side in a prompt chunk. One chunk has enough layers to tell, where a `Share` needs many
/// chunks: a prompt is over before that.
#[derive(Clone, Debug, Default)]
pub(crate) struct Rates(Arc<Mutex<Sums>>);

#[derive(Clone, Copy, Debug, Default)]
struct Sums {
    /// CPU seconds and work.
    cpu: [f64; 2],
    /// Least squares of the GPU seconds over work, MiB copied and attention.
    a: [[f64; 3]; 3],
    b: [f64; 3],
    fit: Option<Fit>,
}

/// Seconds: per unit of work on the CPU; per unit of work, MiB copied and attention on the GPU.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Fit { cpu: f32, gpu: [f32; 3] }

/// Copies count as this much slower than they are: they also take the memory bandwidth that the CPU's experts need.
const COPYING: f32 = 1.4;

impl Rates {
    pub(crate) fn get(&self) -> Option<Fit> { self.0.lock().unwrap_or_else(|e| e.into_inner()).fit }

    /// The layers of one chunk. Earlier chunks count half as much each time.
    pub(crate) fn learn(&self, layers: &[Ran]) {
        let s = &mut *self.0.lock().unwrap_or_else(|e| e.into_inner());
        for v in s.cpu.iter_mut().chain(&mut s.b).chain(s.a.as_flattened_mut()) { *v *= 0.5; }
        for l in layers {
            if l.cpu_work > 0.0 { s.cpu[0] += l.cpu_secs as f64; s.cpu[1] += l.cpu_work as f64; }
            let x = [l.gpu_work as f64, l.copied as f64, l.attention as u8 as f64];
            for i in 0..3 {
                s.b[i] += x[i] * l.gpu_secs as f64;
                for j in 0..3 { s.a[i][j] += x[i] * x[j]; }
            }
        }
        // Both sides have to have run once.
        if s.cpu[1] <= 0.0 || s.a[1][1] <= 0.0 { return; }
        // No cost is negative: the best of the solutions that leave some of them out.
        let mut best = (0.0, [0.0; 3]);
        for used in 1..8usize {
            let Some(g) = solve(&s.a, &s.b, used) else { continue };
            let error: f64 = (0..3).map(|i| g[i] * ((0..3).map(|j| s.a[i][j] * g[j]).sum::<f64>() - 2.0 * s.b[i])).sum();
            if g.iter().all(|&v| v >= 0.0) && error < best.0 { best = (error, g); }
        }
        let g = best.1;
        s.fit = Some(Fit { cpu: (s.cpu[0] / s.cpu[1]) as f32, gpu: g.map(|v| v as f32) });
    }
}

/// `a` x = `b` for the unknowns whose bits are in `used`, the others 0.
fn solve(a: &[[f64; 3]; 3], b: &[f64; 3], used: usize) -> Option<[f64; 3]> {
    let (mut a, mut b) = (*a, *b);
    let on = |i: usize| used >> i & 1 == 1;
    for i in (0..3).filter(|&i| on(i)) {
        let scale = a[i][i];
        if scale <= 1e-12 { return None; }
        for j in 0..3 { a[i][j] /= scale; }
        b[i] /= scale;
        for r in (0..3).filter(|&r| on(r) && r != i) {
            let f = a[r][i];
            for j in 0..3 { a[r][j] -= f * a[i][j]; }
            b[r] -= f * b[i];
        }
    }
    Some(std::array::from_fn(|i| if on(i) { b[i] } else { 0.0 }))
}

impl Fit {
    /// How many of the missing experts to copy to the GPU for the layer to be done first. `uses`: of each, most used
    /// first; `there`: uses of those already in VRAM; `mib`: of one expert.
    pub(crate) fn copies(&self, uses: impl Iterator<Item = usize> + Clone, there: usize, mib: f32, attention: bool) -> usize {
        let [work, copy, attn] = self.gpu;
        let mut gpu = there as f32 * mib * work + if attention { attn } else { 0.0 };
        let mut left: usize = uses.clone().sum();
        let time = |gpu: f32, left: usize| (COPYING * gpu).max(left as f32 * mib * self.cpu);
        let mut best = (time(gpu, left), 0);
        for (i, n) in uses.enumerate() {
            gpu += mib * (n as f32 * work + copy);
            left -= n;
            let t = time(gpu, left);
            if t < best.0 { best = (t, i + 1); }
        }
        best.1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One chunk of a machine whose costs are known: the next chunk is split as those costs say.
    #[test]
    fn one_chunk_tells_what_experts_cost() {
        let split = |cpu: f32, work: f32, copy: f32| {
            let r = Rates::default();
            assert!(r.get().is_none());
            let layers: Vec<_> = (0..40).map(|i| {
                let (c, g, m, attention) = (200.0 + 7.0 * (i % 5) as f32, 900.0 - 11.0 * (i % 7) as f32, 20.0 + (i % 3) as f32, i % 4 == 0);
                Ran { cpu_secs: c * cpu, cpu_work: c, gpu_secs: g * work + m * copy + if attention { 0.01 } else { 0.0 }, gpu_work: g, copied: m, attention }
            }).collect();
            r.learn(&layers);
            let f = r.get().unwrap();
            for (got, want) in f.gpu.iter().zip([work, copy, 0.01]) { assert!((got - want).abs() <= 0.05 * want + 1e-6, "{f:?}"); }
            f.copies([50, 40, 30, 20, 10, 5, 2, 1].into_iter(), 100, 1.0, false)
        };
        assert_eq!(split(1e-3, 1e-6, 1e-5), 8, "a slow CPU gets nothing");
        assert_eq!(split(1e-6, 1e-6, 1e-2), 0, "copies that cost more than all the work are not made");
        assert_eq!(split(1e-4, 1e-5, 2e-3), 2, "both sides are done together");
    }

    /// Runs `n` trials of a machine with these seconds a token at a share.
    fn run(s: &Share, n: usize, cost: impl Fn(f32, usize) -> [f32; 3]) -> f32 {
        let mut far = 0.0;
        for i in 0..n {
            let at = s.now();
            let [secs, gpu, cpu] = cost(at, i);
            far += (at - s.lock().now).abs();
            s.took(Cost { secs: secs * [0.995, 1.005][i % 2], units: 1.0, gpu, cpu });
        }
        far / n as f32
    }

    #[test]
    fn the_share_goes_where_the_time_is_least() {
        // Both sides at once: the slower one counts, and the best split is where they are even.
        let even = |cpu: f32, gpu: f32| move |f: f32, _: usize| { let (g, c) = (gpu * (1.0 - f), cpu * f); [g.max(c) + 0.1, g, c] };
        for (cpu, gpu, best) in [(1.0, 3.0, 0.75), (3.0, 1.0, 0.25), (0.1, 9.0, 1.0), (9.0, 0.1, 0.0)] {
            let s = Share::new("", 0.5, 1);
            run(&s, 60, even(cpu, gpu));
            let at = s.lock().now;
            assert!((at - best).abs() <= 0.13, "cpu {cpu} gpu {gpu}: {at} instead of {best}");
        }
        // The GPU waits for nothing at any share, but each expert on the CPU costs time all the same.
        let s = Share::new("", 0.5, 1);
        run(&s, 60, |f, _| [1.0 + f, 2.0, 1.0]);
        assert_eq!(s.lock().now, 0.0);
    }

    #[test]
    fn a_settled_share_is_left_alone_and_follows_a_change() {
        let s = Share::new("", 1.0, 1);
        run(&s, 40, |f, i| [(2.0 - f) * (1.0 + 0.01 * i as f32), 0.0, 0.0]);
        assert_eq!(s.lock().now, 1.0);
        assert!(run(&s, 3000, |f, _| [2.0 - f, 0.0, 0.0]) < 0.002, "tries cost too much");
        run(&s, 4000, |f, _| [1.0 + f, 0.0, 0.0]);
        assert_eq!(s.lock().now, 0.0, "another program took the CPU");
        assert_eq!(Share::pinned(1.0).or(Some(0.3)), (0.3, true));
    }
}
