//! A decoded token's layers queued ahead of the CPU: the GPU picks the experts of a Delta layer itself, runs those in
//! VRAM, and asks for the others through a mailbox in host memory, where it waits for the CPU's sum. A layer without a
//! miss needs no CPU at all. Whatever reads from the GPU has to `drain` first, or it would wait for a GPU that waits.
use super::*;
use crate::cpu_worker::{DONE, IDS, REQ, SKIP};
use crate::backend::Buf;
use crate::deepseek::mat::dev;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU32, Ordering::*};
use std::time::{Duration, Instant};

/// Where the experts of a layer in VRAM are: expert `e` at `up + 256 * at[e]` and `down + 256 * at[e]`.
#[derive(Default)]
struct Slots { version: u64, up: u64, down: u64, types: Option<[crate::quant::GgmlType; 2]> }

/// The buffers of one card. `step`: the token's number; `picks`: ids, weights, slots and weights of the hits.
struct Card { step: Buf, picks: Buf, table: Buf, bias: Buf, work: Buf }

pub(super) struct Ahead {
    cards: Vec<Option<Card>>,
    slots: Vec<Slots>,
    _mem: Vec<Buf>,
    /// By layer: the mailbox for the CPU and for the GPU.
    boxes: Vec<Option<(*mut u32, u64)>>,
    k: usize,
    seq: u32,
    waiting: VecDeque<usize>,
    pub hits: usize,
    pub misses: usize,
    pub cpu_ms: f64,
}
// SAFETY: the mailboxes live as long as `_mem`, and only the owner of the pipe's lock touches them.
unsafe impl Send for Ahead {}

/// Words of a mailbox: header and picks, the latent row, the CPU's sum.
fn layout(k: usize) -> (usize, usize, usize) {
    let h = (IDS + 3 * k).next_multiple_of(16);
    (h, h + LAT, h + 2 * LAT)
}

impl Ahead {
    /// None when the picks have to stay on the CPU.
    pub fn new(dev: &dev::Dev, layers: &[Layer], layer_card: &[usize], cfg: &Config) -> Result<Option<Self>> {
        use crate::quant::GgmlType::EXL3;
        let fits = |m: &Moe| gpu_expert_ty(m.up.ty) && gpu_expert_ty(m.down.ty) && m.up.ty != EXL3 && m.down.ty != EXL3 && m.up.scale == 1.0 && m.down.scale == 1.0;
        let moe = |l: &Layer| l.ffn.as_ref().and_then(|f| f.moe.as_ref()).filter(|_| matches!(l.mixer, Mixer::Delta(_))).is_some_and(fits);
        if cfg.logit_bias || cfg.n_used > 32 || cfg.n_expert > 512 || crate::settings::get().profile_kernels || !layers.iter().any(moe) { return Ok(None); }
        let (k, n, words) = (cfg.n_used, cfg.n_expert, layout(cfg.n_used).2.next_multiple_of(16));
        let (mut cards, mut mem, mut boxes) = (vec![], vec![], vec![None; layers.len()]);
        for (c, part) in dev.parts.iter().enumerate() {
            let here: Vec<usize> = (0..layers.len()).filter(|&il| layer_card[il] == c && moe(&layers[il])).collect();
            let be = &*part.be;
            if here.is_empty() { cards.push(None); continue; }
            if be.name() != "cuda" { return Ok(None); }
            let (buf, host) = be.host_mailbox(words * here.len())?;
            for (i, &il) in here.iter().enumerate() {
                // SAFETY: inside the `words * here.len()` words just allocated.
                boxes[il] = Some((unsafe { host.add(i * words) }, buf.addr() + 4 * (i * words) as u64));
            }
            mem.push(buf);
            let quantized = |n: usize| (n + n / 8).div_ceil(4);
            let card = Card {
                step: be.alloc(16)?, picks: be.alloc(16 * k)?, table: be.alloc(4 * n * layers.len())?, bias: be.alloc(4 * n * layers.len())?,
                work: be.alloc(4 * (LAT + k * LAT + k * FF + quantized(k * FF) + quantized(LAT)))?,
            };
            for &il in &here { be.put(&layers[il].ffn.as_ref().unwrap().moe.as_ref().unwrap().bias, &card.bias, il * n)?; }
            cards.push(Some(card));
        }
        Ok(Some(Self { cards, slots: layers.iter().map(|_| Slots::default()).collect(), _mem: mem, boxes, k, seq: 0, waiting: VecDeque::new(), hits: 0, misses: 0, cpu_ms: 0.0 }))
    }

    /// Before a token: the number its mailboxes answer to, and the experts that moved since the last one.
    pub fn begin(&mut self, dev: &dev::Dev, layers: &[Layer], layer_card: &[usize], n_expert: usize) -> Result<()> {
        ensure!(self.waiting.is_empty(), "NemoChonk: experts of the last token are still due");
        self.seq = self.seq.wrapping_add(1).max(1);
        (self.hits, self.misses, self.cpu_ms) = (0, 0, 0.0);
        for (c, card) in self.cards.iter().enumerate() {
            if let Some(card) = card { dev.parts[c].be.put(&[0, self.seq], &card.step, 0)?; }
        }
        for (il, l) in layers.iter().enumerate().filter(|(il, _)| self.boxes[*il].is_some()) {
            let t = l.ffn.as_ref().unwrap().moe.as_ref().unwrap().gpu_exps.lock().unwrap();
            let s = &mut self.slots[il];
            if t.version == s.version { continue; }
            let at: Vec<Option<[u64; 2]>> = t.exps.iter().map(|x| x.map(|x| [dev.tensor(x[0]).ptr, dev.tensor(x[1]).ptr])).collect();
            let first = at.iter().flatten().min().copied();
            let types = t.exps.iter().flatten().next().map(|x| [dev.tensor(x[0]).ty, dev.tensor(x[1]).ty]);
            // Both matrices of an expert are in one slot, and all slots of a layer have the same shape.
            let even = |x: &[u64; 2], f: [u64; 2]| x[1].wrapping_sub(x[0]) == f[1].wrapping_sub(f[0]) && (x[0] - f[0]).is_multiple_of(256) && (x[0] - f[0]) / 256 <= i32::MAX as u64;
            *s = Slots { version: t.version, ..Slots::default() };
            let Some(f) = first.filter(|&f| at.iter().flatten().all(|x| even(x, f))) else { continue };
            (s.up, s.down, s.types) = (f[0], f[1], types);
            let table: Vec<i32> = at.iter().map(|x| x.map_or(-1, |x| ((x[0] - f[0]) / 256) as i32)).collect();
            let c = layer_card[il];
            dev.parts[c].be.put(&table, &self.cards[c].as_ref().unwrap().table, il * n_expert)?;
        }
        Ok(())
    }

    /// Whether layer `il` can be queued without the CPU.
    pub fn takes(&self, il: usize, l: &Layer, card: usize) -> bool {
        self.boxes[il].is_some() && self.slots[il].types.is_some()
            && matches!(&l.mixer, Mixer::Delta(d) if !d.disabled && d.resident.as_ref().is_some_and(|r| r.on(card)))
    }

    /// Pick the experts from `logits`; the CPU gets `latent` when one of them is not in VRAM.
    pub fn route(&mut self, be: &dyn crate::backend::Backend, il: usize, card: usize, cfg: &Config, logits: u64, latent: u64) -> Result<()> {
        let c = self.cards[card].as_ref().unwrap();
        let (p, at) = (|i: usize| c.picks.addr() + (4 * i * self.k) as u64, (4 * il * cfg.n_expert) as u64);
        be.minicpm5_moe_route(logits, c.bias.addr() + at, cfg.n_expert, self.k, cfg.scale, c.table.addr() + at, p(0), p(1), p(2), p(3),
            latent, self.boxes[il].unwrap().1, LAT, layout(self.k).0, c.step.addr(), 1, 0, 0, 0)?;
        self.waiting.push_back(il);
        Ok(())
    }

    /// Run the picked experts that are in VRAM and add what the CPU sends. Returns where the sum is.
    pub fn experts(&self, be: &dyn crate::backend::Backend, il: usize, card: usize, latent: u64) -> Result<u64> {
        let (c, s, k) = (self.cards[card].as_ref().unwrap(), &self.slots[il], self.k);
        let [up, down] = s.types.unwrap();
        let p = |i: usize| c.picks.addr() + (4 * i * k) as u64;
        let sum = c.work.addr();
        let y = sum + (4 * LAT) as u64;
        let act = y + (4 * k * LAT) as u64;
        let act_q = act + (4 * k * FF) as u64;
        let latent_q = act_q + (4 * (k * FF + k * FF / 8).div_ceil(4)) as u64;
        be.quant_xq(latent, LAT, LAT, 1, latent_q)?;
        be.moe_gemv(up, FF, LAT, s.up, 256, p(2), k, latent, LAT, k, act, None, latent_q)?;
        be.nemo_act(act, k * FF)?;
        be.quant_xq(act, FF, FF, k, act_q)?;
        be.moe_gemv(down, LAT, FF, s.down, 256, p(2), k, act, FF, 1, y, None, act_q)?;
        be.memset(&Buf::new(sum, 4 * LAT, ()))?;
        be.moe_combine(sum, y, p(3), k, 0, 0, self.boxes[il].unwrap().1, layout(k).1, c.step.addr(), p(2), LAT, 1)?;
        Ok(sum)
    }

    /// Answer the layers that have asked, in order: all that are queued with `all`, else until one has not run yet.
    pub fn serve(&mut self, layers: &[Layer], cfg: &Config, host: Option<&HostCache>, lookup: Option<&Cache>, out: &mut Vec<f32>, all: bool) -> Result<()> {
        while let Some(&il) = self.waiting.front() {
            let mail = self.boxes[il].unwrap().0;
            // SAFETY: flag words of a live mailbox, which the GPU writes.
            let flag = |w: usize| unsafe { AtomicU32::from_ptr(mail.add(w)) };
            let asked = || if flag(REQ).load(Acquire) == self.seq { Some(true) } else if flag(SKIP).load(Acquire) == self.seq { Some(false) } else { None };
            let mut now = asked();
            if now.is_none() && !all { return Ok(()); }
            let t0 = Instant::now();
            while now.is_none() {
                for _ in 0..64 { std::hint::spin_loop(); }
                now = asked();
                ensure!(now.is_some() || t0.elapsed() < Duration::from_secs(20), "NemoChonk: the GPU does not answer at layer {il}");
            }
            let (h, y, _) = layout(self.k);
            // Without a miss the flag comes without a fence, so the picks may still be on their way: they only count uses.
            // SAFETY: the words before the CPU's sum, written before the flag of a miss.
            let word = |i: usize| unsafe { std::ptr::read_volatile(mail.add(i)) };
            let routes: Vec<(usize, f32)> = (0..self.k).map(|j| (word(IDS + j) as usize % cfg.n_expert, f32::from_bits(word(IDS + self.k + j)))).collect();
            if let Some(t) = lookup { t.routed(il, 1, routes.iter().map(|r| r.0)); }
            let missed: Vec<usize> = if now == Some(true) { (0..self.k).filter(|&j| (word(IDS + 2 * self.k + j) as i32) < 0).collect() } else { vec![] };
            self.hits += self.k - missed.len();
            self.misses += missed.len();
            if !missed.is_empty() {
                let t0 = Instant::now();
                let latent: Vec<f32> = (0..LAT).map(|i| f32::from_bits(word(h + i))).collect();
                let rows = layers[il].ffn.as_ref().unwrap().moe.as_ref().unwrap().cpu_rows(&latent, &routes, &missed, cfg, host, lookup, il, out);
                let mut sum = [0f32; LAT];
                for (&j, row) in missed.iter().zip(rows.chunks_exact(LAT)) {
                    for (v, a) in sum.iter_mut().zip(row) { *v += routes[j].1 * a; }
                }
                // SAFETY: the last LAT words of the mailbox, which the GPU reads after DONE.
                unsafe { std::ptr::copy_nonoverlapping(sum.as_ptr().cast::<u32>(), mail.add(y), LAT) };
                self.cpu_ms += t0.elapsed().as_secs_f64() * 1e3;
                flag(DONE).store(self.seq, Release);
            }
            self.waiting.pop_front();
        }
        Ok(())
    }
}
