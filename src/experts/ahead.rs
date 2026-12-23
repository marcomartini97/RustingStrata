//! The layers of a decoded token, or of a few that are read at once to check drafts, queued ahead of the CPU: the GPU picks a layer's experts itself, runs those in VRAM, and
//! asks for the others through a mailbox in host memory, where it waits for the CPU's sum. A layer without a miss needs
//! no CPU at all. The model says how large its experts are, what lies between their two matrices, and what else a layer
//! runs; its hidden state has to stay on the GPU. Whatever reads from the GPU has to `serve` all layers first, or it
//! would wait for a GPU that waits.
use super::{Table, ungated::Shape};
use crate::{backend::{Backend, Buf}, cpu_worker::{DONE, IDS, REQ, SKIP}, deepseek::mat::dev, quant::GgmlType};
use anyhow::{Result, ensure};
use std::collections::VecDeque;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex, atomic::{AtomicU32, Ordering::*}};
use std::time::{Duration, Instant};

/// The routed experts of a layer that may be queued ahead, and the card they and the rest of the layer are on.
pub(crate) struct Layer<'a> { pub card: usize, pub bias: &'a [f32], pub table: Arc<Mutex<Table>> }

/// What a layer asks of the CPU: `missed` are the ranks in `picks` (expert, weight) that are not in VRAM.
pub(crate) struct Ask<'a> { pub layer: usize, pub input: &'a [f32], pub picks: &'a [(usize, f32)], pub missed: &'a [usize] }

/// What a model does for its layers to be queued ahead.
pub(crate) trait Layers {
    /// Launch all of layer `il` through `Ahead::queue` or `Ahead::launch`, and pass on what that returns.
    fn queue(&mut self, a: &mut Ahead, il: usize) -> Result<bool>;
    /// The experts (and weights) the GPU picked for one token in layer `il`.
    fn picked(&mut self, il: usize, picks: &[(usize, f32)]);
    /// The outputs of the experts missing from VRAM, a row each.
    fn missed(&mut self, ask: Ask) -> Vec<f32>;
}

/// Recordings kept for a layer: both directions of a recurrent state, for two sequences that take turns.
const KEPT: usize = 4;

/// Where the experts of a layer in VRAM are: expert `e` at `up + 256 * at[e]` and `down + 256 * at[e]`.
#[derive(Default)]
struct Slots { ready: bool, version: u64, up: u64, down: u64, types: Option<[GgmlType; 2]> }

/// Every resident pair must be addressable by the same 256-byte offset from both origins.
/// Keep the old origins when possible so recorded graphs can be reused.
fn slot_table(at: &[Option<[u64; 2]>], old: [u64; 2]) -> Option<([u64; 2], Vec<i32>)> {
    let Some(first) = at.iter().flatten().min().copied() else {
        // Even a new table at version zero needs an explicit miss for every expert.
        return Some(([0, 0], vec![-1; at.len()]));
    };
    let offset = |x: [u64; 2], base: [u64; 2]| {
        let bytes = x[0].checked_sub(base[0])?;
        if x[1].checked_sub(base[1])? != bytes || !bytes.is_multiple_of(256) { return None; }
        i32::try_from(bytes / 256).ok()
    };
    let base = if old[0] != 0 && offset(first, old).is_some() { old } else { first };
    let table = at.iter().map(|x| x.map_or(Some(-1), |x| offset(x, base))).collect::<Option<Vec<_>>>()?;
    Some((base, table))
}

#[test]
fn slot_table_keeps_host_only_layers_queueable() {
    let old = [1024, 2048];
    assert_eq!(slot_table(&[None, None], [0, 0]), Some(([0, 0], vec![-1, -1])));
    assert_eq!(slot_table(&[None, None], old), Some(([0, 0], vec![-1, -1])));
    assert_eq!(slot_table(&[None, Some([1280, 2304])], old), Some((old, vec![-1, 1])));
    assert_eq!(slot_table(&[Some(old), Some([1280, 2560])], old), None);
}

/// Layers that may be due at once. CUDA lets a launch wait once about a thousand are queued, and the GPU may wait for the CPU.
const DEPTH: usize = 16;
/// Most tokens at once.
pub(crate) const TOKENS: usize = 4;
/// Words of `begin` that launches can read from the GPU.
pub(crate) const WORDS: usize = 2 + TOKENS;

/// The buffers of one card. `rows`: by layer, what a pass leaves for the host. `step`: 0, the pass's number and the model's words; `picks`: ids, weights, slots and weights of the hits.
struct Card { rows: Buf, step: Buf, picks: Buf, table: Buf, bias: Buf, work: Buf }

struct Queued {
    card: usize,
    table: Arc<Mutex<Table>>,
    slots: Slots,
    /// The mailbox for the CPU and for the GPU.
    mail: (*mut u32, u64),
    /// The recordings the card keeps, the oldest first.
    recorded: VecDeque<u64>,
}

pub(crate) struct Ahead {
    shape: Shape,
    cards: Vec<Option<Card>>,
    layers: Vec<Option<Queued>>,
    _mem: Vec<Buf>,
    seq: u32,
    /// Tokens of this pass.
    n: usize,
    waiting: VecDeque<usize>,
    /// Floats a layer leaves for the host for each token, and the layers that did.
    row: usize,
    left: Vec<usize>,
    pub hits: usize,
    pub misses: usize,
    pub cpu_ms: f64,
    pub queue_ms: f64,
}
// SAFETY: the mailboxes live as long as `_mem`, and only the owner touches them.
unsafe impl Send for Ahead {}

impl Shape {
    /// Words of a mailbox for `n` tokens: header and picks, the input rows, the CPU's sums.
    fn mailbox(&self, n: usize) -> [usize; 3] {
        let x = (IDS + 3 * self.n_used * n).next_multiple_of(16);
        let y = (x + self.input * n).next_multiple_of(16);
        [x, y, (y + self.output * n).next_multiple_of(16)]
    }
    /// Words of the scratch for `tokens`, and where its parts begin: the sums, the experts' outputs, the hidden rows, both quantized inputs.
    fn work(&self, tokens: usize) -> ([usize; 5], usize) {
        let quantized = |n: usize| (n + n / 8).div_ceil(4);
        let (k, mut at, mut end) = (self.n_used, [0; 5], 0);
        for (a, n) in at.iter_mut().zip([self.output, k * self.output, k * self.hidden, quantized(k * self.hidden), quantized(self.input)]) { *a = end; end += n * tokens; }
        (at, end)
    }
}

impl Ahead {
    /// None when the picks have to stay on the CPU. `row`: the most floats a layer leaves for the host for each token.
    pub fn new(dev: &dev::Dev, shape: Shape, row: usize, layers: Vec<Option<Layer>>) -> Result<Option<Self>> {
        let n = shape.n_expert;
        // The kernel that picks adds the bias to the sigmoids.
        if shape.logit_bias { return Ok(None); }
        // `--profile-kernels` waits after each launch, also for the CPU's answer.
        if shape.n_used > 32 || n > 512 || crate::settings::get().profile_kernels || layers.iter().all(Option::is_none) { return Ok(None); }
        let [_, _, words] = shape.mailbox(TOKENS);
        let (mut cards, mut mem) = (vec![], vec![]);
        let mut queued: Vec<Option<Queued>> = layers.iter().map(|_| None).collect();
        for (c, part) in dev.parts.iter().enumerate() {
            let here: Vec<(usize, &Layer)> = layers.iter().enumerate().filter_map(|(il, l)| Some((il, l.as_ref().filter(|l| l.card == c)?))).collect();
            let be = &*part.be;
            if here.is_empty() { cards.push(None); continue; }
            if be.name() != "cuda" { return Ok(None); }
            let (buf, host) = be.host_mailbox(words * here.len())?;
            let card = Card {
                rows: be.alloc((4 * row * TOKENS * layers.len()).max(4))?, step: be.alloc(4 * (2 + WORDS))?, picks: be.alloc(16 * shape.n_used * TOKENS)?, table: be.alloc(4 * n * layers.len())?,
                bias: be.alloc(4 * n * layers.len())?, work: be.alloc(4 * shape.work(TOKENS).1)?,
            };
            for (i, &(il, l)) in here.iter().enumerate() {
                be.put(l.bias, &card.bias, il * n)?;
                // SAFETY: inside the `words * here.len()` words just allocated.
                let mail = (unsafe { host.add(i * words) }, buf.addr() + 4 * (i * words) as u64);
                queued[il] = Some(Queued { card: c, table: l.table.clone(), slots: Slots::default(), mail, recorded: VecDeque::new() });
            }
            be.graph_room(KEPT * here.len());
            mem.push(buf);
            cards.push(Some(card));
        }
        Ok(Some(Self { shape, cards, layers: queued, _mem: mem, seq: 0, n: 1, waiting: VecDeque::new(), row, left: vec![], hits: 0, misses: 0, cpu_ms: 0.0, queue_ms: 0.0 }))
    }

    /// Before a pass over `n` tokens: the number its mailboxes answer to, the experts that moved since the last one, and
    /// what changes from pass to pass in the model's launches (`word`).
    pub fn begin(&mut self, dev: &dev::Dev, n: usize, words: [i32; WORDS]) -> Result<()> {
        ensure!(self.waiting.is_empty(), "experts of the last token are still due");
        ensure!((1..=TOKENS).contains(&n), "{n} tokens at once");
        self.n = n;
        self.seq = self.seq.wrapping_add(1).max(1);
        (self.hits, self.misses, self.cpu_ms, self.queue_ms) = (0, 0, 0.0, 0.0);
        self.left.clear();
        for (c, card) in self.cards.iter().enumerate() {
            if let Some(card) = card { let mut step = vec![0, self.seq as i32];
                step.extend(words);
                dev.parts[c].be.put(&step, &card.step, 0)?; }
        }
        for (il, l) in self.layers.iter_mut().enumerate() {
            let Some(l) = l else { continue };
            let t = super::lock(&l.table);
            if l.slots.ready && t.version == l.slots.version { continue; }
            let at: Vec<Option<[u64; 2]>> = t.exps.iter().map(|x| x.map(|x| [dev.tensor(x[0]).ptr, dev.tensor(x[1]).ptr])).collect();
            let old = [l.slots.up, l.slots.down];
            l.slots = Slots { version: t.version, ..Slots::default() };
            let Some(([up, down], table)) = slot_table(&at, old) else { continue };
            l.slots.types = t.exps.iter().flatten().next().map(|x| [dev.tensor(x[0]).ty, dev.tensor(x[1]).ty]);
            (l.slots.up, l.slots.down) = (up, down);
            dev.parts[l.card].be.put(&table, &self.cards[l.card].as_ref().unwrap().table, il * self.shape.n_expert)?;
            l.slots.ready = true;
        }
        Ok(())
    }

    /// The address of word `i` of `begin`, on the card of layer `il`.
    pub fn word(&self, il: usize, i: usize) -> u64 { self.at(il).1.step.addr() + 4 * (2 + i) as u64 }

    /// Where layer `il` leaves its rows for the host.
    pub fn row(&self, il: usize) -> u64 { self.at(il).1.rows.addr() + (4 * il * self.row * self.n) as u64 }
    /// Layer `il`, queued just now, leaves rows.
    pub fn leaves_row(&mut self, il: usize) { self.left.push(il); }
    /// After the last layer: what this pass left, by layer. Waits for the GPU.
    pub fn rows(&mut self, dev: &dev::Dev, mut each: impl FnMut(usize, &[f32])) -> Result<()> {
        ensure!(self.waiting.is_empty(), "layers are still due");
        let len = self.row * self.n;
        for (c, card) in self.cards.iter().enumerate() {
            let here: Vec<usize> = self.left.iter().copied().filter(|&il| self.at(il).0.card == c).collect();
            let (Some(card), Some(&first), Some(&last)) = (card, here.first(), here.last()) else { continue };
            let rows = dev.parts[c].be.get::<f32>(&card.rows, first * len, (last - first + 1) * len)?;
            for il in here { each(il, &rows[(il - first) * len..][..len]); }
        }
        self.left.clear();
        Ok(())
    }

    /// Queue layer `il` of `m`, after answering the ones before where that is needed.
    pub fn layer(&mut self, il: usize, m: &mut impl Layers) -> Result<()> {
        let t = Instant::now();
        let mut queued = m.queue(self, il);
        self.queue_ms += t.elapsed().as_secs_f64() * 1e3;
        // After an error the GPU may still wait for the layers before.
        self.serve(!matches!(queued, Ok(true)), m)?;
        if matches!(queued, Ok(false)) { queued = m.queue(self, il); }
        ensure!(queued?, "layer {il} was not queued");
        Ok(())
    }

    /// Whether layer `il` can be queued with GPU routing.
    pub fn takes(&self, il: usize) -> bool { self.layers[il].as_ref().is_some_and(|l| l.slots.ready) }

    fn at(&self, il: usize) -> (&Queued, &Card) {
        let l = self.layers[il].as_ref().unwrap();
        (l, self.cards[l.card].as_ref().unwrap())
    }

    /// Queue what `f` launches for layer `il`, with `route` and `experts` among it, as one recorded graph. The launches
    /// may differ only in the addresses `at`: a recording holds for as long as these and the layer's slots stay.
    /// False, with nothing queued, when it has to record while layers are due, or when too many are: CUDA then waits for
    /// the GPU, which waits for the CPU. `serve` all of them and call again.
    pub fn queue(&mut self, be: &dyn Backend, il: usize, at: &[u64], f: impl Fn(&Self) -> Result<()>) -> Result<bool> {
        if self.waiting.len() >= DEPTH { return Ok(false); }
        let due = !self.waiting.is_empty();
        let l = self.layers[il].as_mut().unwrap();
        let mut h = std::hash::DefaultHasher::new();
        ("layer ahead", il, self.n, at, l.slots.up, l.slots.down).hash(&mut h);
        let key = h.finish();
        if !l.recorded.contains(&key) {
            if due { return Ok(false); }
            if l.recorded.len() == KEPT { be.graph_drop(l.recorded.pop_front().unwrap())?; }
            l.recorded.push_back(key);
        }
        be.graph(key, &mut || f(self))?;
        self.waiting.push_back(il);
        Ok(true)
    }

    /// `queue` without a recording, for launches that differ from pass to pass.
    pub fn launch(&mut self, il: usize, f: impl Fn(&Self) -> Result<()>) -> Result<bool> {
        if self.waiting.len() >= DEPTH { return Ok(false); }
        f(self)?;
        self.waiting.push_back(il);
        Ok(true)
    }

    /// Pick the experts from the rows of `logits`; the CPU gets the rows of `input` when one of them is not in VRAM.
    pub fn route(&self, be: &dyn Backend, il: usize, logits: u64, input: u64) -> Result<()> {
        let ((l, c), s) = (self.at(il), &self.shape);
        let (p, at) = (|i: usize| c.picks.addr() + (4 * i * s.n_used * self.n) as u64, (4 * il * s.n_expert) as u64);
        be.minicpm5_moe_route(logits, c.bias.addr() + at, s.n_expert, s.n_used, s.scale, c.table.addr() + at, p(0), p(1), p(2), p(3),
            input, l.mail.1, s.input, s.mailbox(self.n)[0], c.step.addr(), self.n, 0, 0, 0)
    }

    /// Run the picked experts that are in VRAM and add what the CPU sends. `act` works in place on that many values.
    /// Returns where the sums are, a row for each token.
    pub fn experts(&self, be: &dyn Backend, il: usize, input: u64, act: impl Fn(u64, usize) -> Result<()>) -> Result<u64> {
        let ((l, c), s, k, n) = (self.at(il), &self.shape, self.shape.n_used, self.n);
        let p = |i: usize| c.picks.addr() + (4 * i * k * n) as u64;
        let [sum, y, h, h_q, x_q] = s.work(n).0.map(|w| c.work.addr() + 4 * w as u64);
        if let Some([up, down]) = l.slots.types {
            be.quant_xq(input, s.input, s.input, n, x_q)?;
            be.moe_gemv(up, s.hidden, s.input, l.slots.up, 256, p(2), n * k, input, s.input, k, h, None, x_q)?;
            act(h, n * k * s.hidden)?;
            be.quant_xq(h, s.hidden, s.hidden, n * k, h_q)?;
            be.moe_gemv(down, s.output, s.hidden, l.slots.down, 256, p(2), n * k, h, s.hidden, 1, y, None, h_q)?;
        }
        be.memset(&Buf::new(sum, 4 * n * s.output, ()))?;
        be.moe_combine(sum, y, p(3), k, 0, 0, l.mail.1, s.mailbox(n)[1], c.step.addr(), p(2), s.output, n)?;
        Ok(sum)
    }

    /// Answer the layers that have asked, in order: all that are queued with `all`, else until one has not run yet.
    pub fn serve(&mut self, all: bool, m: &mut impl Layers) -> Result<()> {
        let (s, k, n) = (self.shape, self.shape.n_used, self.n);
        let [x, y, _] = s.mailbox(n);
        while let Some(&il) = self.waiting.front() {
            let mail = self.at(il).0.mail.0;
            // SAFETY: flag words of a live mailbox, which the GPU writes.
            let flag = |w: usize| unsafe { AtomicU32::from_ptr(mail.add(w)) };
            let asked = || if flag(REQ).load(Acquire) == self.seq { Some(true) } else if flag(SKIP).load(Acquire) == self.seq { Some(false) } else { None };
            let mut now = asked();
            if now.is_none() && !all { return Ok(()); }
            let t0 = Instant::now();
            while now.is_none() {
                for _ in 0..64 { std::hint::spin_loop(); }
                now = asked();
                ensure!(now.is_some() || t0.elapsed() < Duration::from_secs(20), "the GPU does not answer at layer {il}");
            }
            // Without a miss the flag comes without a fence, so the picks may still be on their way: they only count uses.
            // SAFETY: the words before the CPU's sum, written before the flag of a miss.
            let word = |i: usize| unsafe { std::ptr::read_volatile(mail.add(i)) };
            let t0 = Instant::now();
            for t in 0..n {
                let at = |i: usize, j: usize| word(IDS + (i * n + t) * k + j);
                let picks: Vec<(usize, f32)> = (0..k).map(|j| (at(0, j) as usize % s.n_expert, f32::from_bits(at(1, j)))).collect();
                m.picked(il, &picks);
                let missed: Vec<usize> = if now == Some(true) { (0..k).filter(|&j| (at(2, j) as i32) < 0).collect() } else { vec![] };
                self.hits += k - missed.len();
                self.misses += missed.len();
                if missed.is_empty() { continue; }
                let input: Vec<f32> = (0..s.input).map(|i| f32::from_bits(word(x + t * s.input + i))).collect();
                let rows = m.missed(Ask { layer: il, input: &input, picks: &picks, missed: &missed });
                let mut sum = vec![0f32; s.output];
                for (&j, row) in missed.iter().zip(rows.chunks_exact(s.output)) {
                    for (v, a) in sum.iter_mut().zip(row) { *v += picks[j].1 * a; }
                }
                // SAFETY: the last words of the mailbox, which the GPU reads after DONE.
                unsafe { std::ptr::copy_nonoverlapping(sum.as_ptr().cast::<u32>(), mail.add(y + t * s.output), s.output) };
            }
            if now == Some(true) {
                self.cpu_ms += t0.elapsed().as_secs_f64() * 1e3;
                flag(DONE).store(self.seq, Release);
            }
            self.waiting.pop_front();
        }
        Ok(())
    }
}
