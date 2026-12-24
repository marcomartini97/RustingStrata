//! The routed experts in VRAM. Every free MiB beyond what a request needs holds experts, the most used ones by the
//! routing table (`Usage`) that also ranks the RAM tier and is saved between runs. Every few tokens the least used
//! experts make way for more used ones, and when K/V or scratch needs the room whole blocks of slots are given back.
//!
//! An expert that stays is in VRAM only: its RAM is freed after a reply once it has kept its slot for a while, and it is
//! copied back before it leaves the slot. One that leaves sooner costs no copy. `Stack::in_ram` reads it from the file again for a CPU path that needs it meanwhile.
use super::{Id, Ids, Stack, host::HostCache, usage::{Usage, beats}};
use crate::{tensor::mat::dev::{self, SlotMat, SlotShape}, quant::GgmlType};
use anyhow::Result;

/// Slots allocated and freed together: how many at most, and about how many bytes.
const BLOCK: (usize, usize) = (16, 48 << 20);
/// Experts replaced at one re-ranking, every 8 decoded tokens, and after a prompt chunk: how many and how many bytes at
/// most.
const SWAPS: (usize, usize) = (64, 96 << 20);
const PROMPT_SWAPS: (usize, usize) = (192, 576 << 20);
/// Experts loaded into empty slots at one re-ranking. Nothing leaves for them, and a large card has thousands.
const FILLS: (usize, usize) = (256, 768 << 20);

/// How many experts of `each` bytes a limit allows.
fn within(limit: (usize, usize), each: usize) -> usize { limit.0.min(limit.1 / each.max(1)).max(1) }
/// The RAM of an expert in a slot is freed between replies, not during one: freeing it and copying it back cost NemoChonk
/// Nano a tenth of its speed. It has to have kept its slot for `PROVEN` re-rankings and be in the more used half, or have
/// kept it for `KEPT`.
const PROVEN: u32 = 8;
const KEPT: u32 = 64;
/// How many of them after one reply.
const FREED: usize = 128;
/// VRAM kept free for what a request allocates between two checks: scratch, slot states and the sparse indices, which
/// grow by about 100 MB in one chunk at 110k tokens.
const RESERVE: usize = 576 << 20;
/// Kept free while an image is encoded: the vision encoder allocates its own buffers.
pub(super) const IMAGE_ROOM: usize = 1536 << 20;

#[derive(Clone, Copy)]
struct Slot {
    ids: Ids,
    owner: Option<Id>,
    /// The re-ranking that filled it.
    since: u32,
    /// Address and bytes of the owner's matrices in RAM that were freed.
    freed: [Option<(usize, usize)>; 3],
}

/// Experts with the same types and shapes, so any of them fits any slot. A GGUF has one shape per layer, an EXL3 pack
/// a width per expert.
struct Class {
    shape: SlotShape,
    /// By layer, the numbers of its experts.
    experts: Vec<(usize, Vec<u32>)>,
    count: usize,
    /// Slots a block.
    block: usize,
    blocks: Vec<Vec<Slot>>,
}

impl Class {
    fn slot_bytes(&self) -> usize { self.shape.bytes() }
    fn slots(&self) -> usize { self.blocks.len() * self.block }
}

struct Card {
    card: usize,
    classes: Vec<Class>,
    /// Most bytes the slots may take.
    limit: usize,
}

pub(crate) struct Vram {
    cards: Vec<Card>,
    /// By layer, None without routed experts that run on the GPU.
    stacks: Vec<Option<Stack<'static>>>,
    n_expert: usize,
    /// Bytes of the largest slot.
    largest: usize,
    /// Free VRAM of each card when the cache opened, and what the model said it still allocates after that.
    opened: Vec<usize>,
    promised: usize,
    reserve: usize,
    /// Images being encoded: no growth meanwhile.
    held: usize,
    /// Free the RAM of the experts in VRAM.
    free_ram: bool,
    /// Re-rankings so far.
    round: u32,
    pub(crate) swaps: usize,
}

/// The experts of `class` outside VRAM that were used, or all with `unused`, most used first.
fn wanted(class: &Class, stacks: &[Option<Stack>], lut: &Usage, limit: usize, unused: bool) -> Vec<(f32, Id)> {
    let mut v = Vec::new();
    for (il, experts) in &class.experts {
        let il = *il;
        let t = stacks[il].as_ref().unwrap().table.lock().unwrap();
        v.extend(experts.iter().map(|&e| e as usize).filter(|&e| t.exps[e].is_none())
            .map(|e| (lut.score(il, e), (il, e))).filter(|x| unused || x.0 > 0.0));
    }
    let order = |a: &(f32, Id), b: &(f32, Id)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
    if v.len() > limit { v.select_nth_unstable_by(limit, order); v.truncate(limit); }
    v.sort_unstable_by(order);
    v
}

impl Vram {
    /// Slots for the experts of `stacks` (by layer). None when no layer has any that the GPU takes as they are.
    pub(super) fn new(dev: &dev::Dev, stacks: Vec<Option<Stack<'static>>>, n_expert: usize, promised: usize, free_ram: bool) -> Option<Self> {
        let mut by_card: Vec<Card> = Vec::new();
        for s in stacks.iter().flatten() {
            let shape = |e: usize, exl3: [Option<_>; 2]| {
                let mut mats = [None; 3];
                for (k, m) in s.mats.iter().enumerate() {
                    let x = m.expert_host(e, n_expert);
                    mats[k] = Some(SlotMat { ty: x.ty, rows: x.rows, cols: x.cols, len: x.data.len(), exl3: exl3.get(k).copied().flatten() });
                }
                SlotShape { mats }
            };
            let mut shapes: Vec<(SlotShape, Vec<u32>)> = Vec::new();
            if s.mats[0].ty == GgmlType::EXL3 {
                let mats = |e: usize| [0, 1].map(|k| s.mats[k].expert_host(e, n_expert).data);
                let all: Option<Vec<_>> = (0..n_expert).map(|e| { let [u, d] = mats(e); crate::backend::cuda::exl3::experts::layout(u, d) }).collect();
                for (e, x) in all?.into_iter().enumerate() {
                    let x = shape(e, x.map(Some));
                    match shapes.iter_mut().find(|y| y.0 == x) {
                        Some(y) => y.1.push(e as u32),
                        None => shapes.push((x, vec![e as u32])),
                    }
                }
            } else {
                shapes.push((shape(0, [None; 2]), (0..n_expert as u32).collect()));
            }
            let at = by_card.iter().position(|c| c.card == s.card).unwrap_or_else(|| {
                by_card.push(Card { card: s.card, classes: vec![], limit: 0 });
                by_card.len() - 1
            });
            let card = &mut by_card[at];
            card.limit += shapes.iter().map(|(s, e)| s.bytes() * e.len()).sum::<usize>();
            for (shape, experts) in shapes {
                let count = experts.len();
                match card.classes.iter_mut().find(|c| c.shape == shape) {
                    Some(c) => { c.experts.push((s.layer, experts)); c.count += count; }
                    None => card.classes.push(Class { shape, experts: vec![(s.layer, experts)], count, block: within(BLOCK, shape.bytes()), blocks: vec![] }),
                }
            }
        }
        let set = crate::settings::get();
        for c in &mut by_card {
            if let Some(mb) = set.expert_mb { c.limit = c.limit.min(mb << 20); }
            if set.testing.weight_budget.is_some() { c.limit = c.limit.min(dev.part_budget_left(c.card)); }
        }
        let largest = by_card.iter().flat_map(|c| &c.classes).map(Class::slot_bytes).max()?;
        let opened = dev.parts.iter().map(|p| p.be.mem_info().map_or(0, |m| m.0)).collect();
        Some(Self {
            cards: by_card, stacks, n_expert, largest, opened, promised,
            reserve: RESERVE + dev::max_margin(),
            held: 0, swaps: 0, free_ram, round: 0,
        })
    }

    /// VRAM of `card` that growth leaves alone: the reserve, or what is still missing of the state the model promised.
    fn floor(&self, card: usize, free: usize) -> usize {
        let state = self.opened[card].saturating_sub(free + self.bytes_on(card));
        self.reserve.max((self.promised + dev::max_margin()).saturating_sub(state))
    }

    /// Experts swapped after a chunk of `n` tokens.
    pub(super) fn swaps_after(&self, n: usize) -> usize { within(if n >= 32 { PROMPT_SWAPS } else { SWAPS }, self.largest) }
    pub(super) fn hold(&mut self, on: bool) { if on { self.held += 1; } else { self.held -= 1; } }

    /// Experts in VRAM, and the bytes of all slots.
    pub(crate) fn usage(&self) -> (usize, usize) {
        let classes = || self.cards.iter().flat_map(|c| &c.classes);
        (classes().flat_map(|c| c.blocks.iter().flatten()).filter(|s| s.owner.is_some()).count(),
            classes().map(|c| c.slots() * c.slot_bytes()).sum())
    }

    /// Bytes of slots on `card`, which other state may take back.
    pub(crate) fn bytes_on(&self, card: usize) -> usize {
        self.cards.iter().filter(|c| c.card == card).flat_map(|c| &c.classes).map(|c| c.slots() * c.slot_bytes()).sum()
    }

    /// The expert leaves its slot: first back to RAM, then out of the table.
    fn clear(&mut self, dev: &mut dev::Dev, (ci, k, b, s): (usize, usize, usize, usize)) -> Result<()> {
        let slot = &mut self.cards[ci].classes[k].blocks[b][s];
        let Some(id) = slot.owner else { return Ok(()) };
        let stack = self.stacks[id.0].as_ref().unwrap();
        for m in &stack.mats { dev.disown(m.expert_host(id.1, self.n_expert).data); }
        for (freed, slot) in slot.freed.iter_mut().zip(slot.ids) {
            if let Some((p, n)) = *freed {
                // SAFETY: a matrix of the model this cache belongs to, which stays mapped while it is served.
                let bytes = unsafe { std::slice::from_raw_parts(p as *const u8, n) };
                crate::files::weights::put_back_from(bytes, || dev.read_slot(slot).ok());
            }
            *freed = None;
        }
        slot.owner = None;
        let mut t = stack.table.lock().unwrap();
        if t.exps[id.1].take().is_some() { t.loaded -= 1; t.version += 1; }
        Ok(())
    }

    /// Put `new` in a slot. Its table entry appears only after a complete copy.
    fn fill(&mut self, dev: &mut dev::Dev, host: Option<&HostCache>, at: (usize, usize, usize, usize), new: Id) -> Result<()> {
        self.clear(dev, at)?;
        let (ci, k, b, s) = at;
        let class = &mut self.cards[ci].classes[k];
        let slot = &mut class.blocks[b][s];
        let stack = self.stacks[new.0].as_ref().unwrap();
        stack.in_ram([new.1], self.n_expert)?;
        let mats: Vec<_> = stack.mats.iter().map(|m| m.expert_host(new.1, self.n_expert)).collect();
        let data: Vec<&[u8]> = mats.iter().map(|m| m.data).collect();
        // Down's trellis arrives with the up projection of an EXL3 expert.
        let from = |k: usize| if k == 1 { class.shape.mats[1].and_then(|m| m.exl3).map_or(0, |e| e.suh_off) } else { 0 };
        if let Some(h) = host {
            let (copies, _pins) = h.fetch(&data, &vec![true; data.len()]);
            for (k, &(bytes, pending)) in copies.iter().enumerate() {
                if let Some(p) = pending { super::host::wait(p); }
                dev.write_slot(slot.ids[k], bytes, from(k))?;
            }
            drop((copies, _pins));
            // VRAM serves it now: RAM is better used for one that is not there.
            h.demote(data.iter().map(|d| d.as_ptr() as usize));
        } else {
            for (k, d) in data.iter().enumerate() {
                dev.write_slot(slot.ids[k], d, from(k))?;
                // The page cache of a model larger than RAM.
                crate::files::weights::cold(d);
            }
        }
        for (m, id) in mats.iter().zip(slot.ids) { dev.own(m.data, id, m.scale); }
        slot.owner = Some(new);
        slot.since = self.round;
        let mut t = stack.table.lock().unwrap();
        t.exps[new.1] = Some(slot.ids);
        t.loaded += 1;
        t.version += 1;
        Ok(())
    }

    /// Free the RAM of experts that are likely to stay in VRAM. With a host cache the file is mapped and read past the
    /// page cache, so there is nothing to free. At the `start` the experts have the counts of earlier runs.
    pub(super) fn free_proven(&mut self, lut: &Usage, start: bool) {
        if !self.free_ram { return; }
        let (round, stacks, n) = (self.round, &self.stacks, self.n_expert);
        let mut left = if start { usize::MAX } else { FREED };
        for class in self.cards.iter_mut().flat_map(|c| &mut c.classes) {
            let mut used: Vec<f32> = class.blocks.iter().flatten().filter_map(|s| s.owner).map(|(il, e)| lut.score(il, e)).collect();
            if used.is_empty() { continue; }
            let half = used.len() / 2;
            let middle = used.select_nth_unstable_by(half, f32::total_cmp).1.max(2.0);
            for slot in class.blocks.iter_mut().flatten() {
                let Some((il, e)) = slot.owner.filter(|_| slot.freed[0].is_none()) else { continue };
                let age = round - slot.since;
                if left == 0 || !(age >= KEPT || (start || age >= PROVEN) && lut.score(il, e) >= middle) { continue; }
                for (f, b) in slot.freed.iter_mut().zip(stacks[il].as_ref().unwrap().held(e, n)) {
                    *f = crate::files::weights::give_back(b).then_some((b.as_ptr() as usize, b.len()));
                }
                // Nothing to free: do not ask again soon.
                if slot.freed[0].is_none() { slot.since = round; }
                left -= 1;
            }
        }
    }

    /// Allocate a block for class `k`. False when the GPU has no room after all.
    fn grow(&mut self, dev: &mut dev::Dev, ci: usize, k: usize) -> bool {
        let c = &mut self.cards[ci];
        let Some(ids) = dev.add_slots(c.card, c.classes[k].block, &c.classes[k].shape) else { return false };
        c.classes[k].blocks.push(ids.into_iter().map(|ids| Slot { ids, owner: None, since: 0, freed: [None; 3] }).collect());
        true
    }

    fn drop_block(&mut self, dev: &mut dev::Dev, ci: usize, k: usize, b: usize) -> Result<()> {
        for s in 0..self.cards[ci].classes[k].block { self.clear(dev, (ci, k, b, s))?; }
        let block = self.cards[ci].classes[k].blocks.swap_remove(b);
        let ids: Vec<_> = block.iter().map(|s| s.ids).collect();
        dev.drop_slots(self.cards[ci].card, &ids)
    }

    /// The block whose experts are used least per byte.
    fn coldest(&self, ci: usize, lut: Option<&Usage>) -> Option<(f32, usize, usize)> {
        self.cards[ci].classes.iter().enumerate().flat_map(|(k, c)| c.blocks.iter().enumerate().map(move |(b, x)| {
            let used: f32 = x.iter().filter_map(|s| s.owner).map(|(il, e)| lut.map_or(1.0, |l| l.score(il, e))).sum();
            (used / c.slot_bytes() as f32, k, b)
        })).min_by(|a, b| a.0.total_cmp(&b.0))
    }

    /// Free blocks until every GPU has `room` bytes left.
    pub(super) fn shrink(&mut self, dev: &mut dev::Dev, lut: Option<&Usage>, room: usize) -> Result<()> {
        for ci in 0..self.cards.len() {
            let start = self.bytes_on(self.cards[ci].card);
            while dev.parts[self.cards[ci].card].be.mem_info()?.0 < room {
                let Some((_, k, b)) = self.coldest(ci, lut) else { break };
                self.drop_block(dev, ci, k, b)?;
            }
            // The blocks lie apart: hand them back, so that one large buffer fits as well.
            let card = self.cards[ci].card;
            if self.bytes_on(card) < start { dev.parts[card].be.trim_freed()?; }
        }
        Ok(())
    }

    /// Before a chunk of `n` tokens: a prompt chunk grows K/V and scratch.
    pub(super) fn make_room(&mut self, dev: &mut dev::Dev, lut: &Usage, n: usize) -> Result<()> {
        // A decoded token allocates next to nothing, so half the reserve will do.
        let room = if n >= 32 { self.reserve } else { self.reserve / 2 };
        self.shrink(dev, Some(lut), room)
    }

    /// The class that gains most per byte from another block: by its unserved uses, or before any use by its share of
    /// slots.
    fn hungriest(&self, ci: usize, lut: &Usage) -> Option<(f32, usize)> {
        let c = &self.cards[ci];
        let open = |k: &Class| k.count >= k.slots() + k.block;
        let gain = |k: &Class| {
            let empty = k.blocks.iter().flatten().filter(|s| s.owner.is_none()).count();
            wanted(k, &self.stacks, lut, empty + k.block, false).iter().skip(empty).map(|x| x.0).sum::<f32>() / k.slot_bytes() as f32
        };
        let best = c.classes.iter().enumerate().filter(|(_, k)| open(k)).map(|(i, k)| (gain(k), i))
            .max_by(|a, b| a.0.total_cmp(&b.0))?;
        if best.0 > 0.0 { return Some(best); }
        let share = |k: &Class| (k.slots() + k.block) as f32 / k.count as f32;
        c.classes.iter().enumerate().filter(|(_, k)| open(k))
            .min_by(|(_, a), (_, b)| share(a).total_cmp(&share(b))).map(|(i, _)| (0.0, i))
    }

    /// Follow the routing: grow into free VRAM, fill empty slots, and swap up to `swaps` experts. At the start
    /// (`usize::MAX`) slots no used expert needs take any other one, unless that means reading it from the disk.
    pub(super) fn place(&mut self, dev: &mut dev::Dev, lut: &Usage, host: Option<&HostCache>, swaps: usize, grow: usize) -> Result<()> {
        let (mut left, mut fills) = (swaps, swaps.max(within(FILLS, self.largest)));
        let any = swaps == usize::MAX && host.is_none();
        self.round += 1;
        for ci in 0..self.cards.len() {
            let card = self.cards[ci].card;
            let mut grown = 0;
            while self.held == 0 && grown < grow {
                let Some((_, k)) = self.hungriest(ci, lut) else { break };
                let need = self.cards[ci].classes[k].block * self.cards[ci].classes[k].slot_bytes();
                // One block of slack, or a chunk's scratch would make the next check drop what this one added.
                let free = dev.parts[card].be.mem_info()?.0;
                if free < self.floor(card, free) + 2 * need
                    || self.bytes_on(card) + need > self.cards[ci].limit.next_multiple_of(need)
                    || !self.grow(dev, ci, k) { break; }
                grown += 1;
            }
            // Layers of another shape may need the slots more. Moving a block costs up to as many copies as it has slots.
            if grown == 0 && self.held == 0
                && let (Some((gain, k)), Some((loss, from, b))) = (self.hungriest(ci, lut), self.coldest(ci, Some(lut)))
                && k != from && left >= self.cards[ci].classes[k].block && gain > 1.5 * loss
            {
                self.drop_block(dev, ci, from, b)?;
                self.grow(dev, ci, k);
            }
            let mut moves: Vec<(f32, usize, usize, usize, Id)> = Vec::new();
            for (k, c) in self.cards[ci].classes.iter().enumerate() {
                let mut slots: Vec<(f32, usize, usize)> = c.blocks.iter().enumerate().flat_map(|(b, x)| x.iter().enumerate()
                    .map(move |(s, x)| (x.owner.map_or(-1.0, |(il, e)| lut.score(il, e)), b, s))).collect();
                slots.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                let empty = slots.iter().take_while(|x| x.0 < 0.0).count().min(fills);
                let new = wanted(c, &self.stacks, lut, slots.len().min(left.saturating_add(empty)), any);
                moves.extend(new.into_iter().zip(slots).take_while(|((n, _), (o, ..))| *o < 0.0 || beats(*n, *o))
                    .map(|((n, id), (o, b, s))| (n - o.max(0.0), k, b, s, id)));
            }
            moves.sort_by(|a, b| b.0.total_cmp(&a.0));
            for (_, k, b, s, id) in moves {
                let swap = self.cards[ci].classes[k].blocks[b][s].owner.is_some();
                let left = if swap { &mut left } else { &mut fills };
                if *left == 0 { continue; }
                if swap { dev.traffic.swaps += self.stacks[id.0].as_ref().unwrap().mats.len() as u64; }
                self.fill(dev, host, (ci, k, b, s), id)?;
                self.swaps += 1;
                *left -= 1;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
impl Vram {
    /// Free the RAM of every expert in a slot, also what a test read back.
    pub(crate) fn free_again(&mut self) {
        let (stacks, n) = (&self.stacks, self.n_expert);
        for s in self.cards.iter_mut().flat_map(|c| &mut c.classes).flat_map(|c| c.blocks.iter_mut().flatten()) {
            let Some((il, e)) = s.owner else { continue };
            for (f, b) in s.freed.iter_mut().zip(stacks[il].as_ref().unwrap().held(e, n)) {
                *f = crate::files::weights::give_back(b).then_some((b.as_ptr() as usize, b.len()));
            }
        }
        crate::files::weights::moved();
    }

    /// Free every slot and stay without.
    pub(crate) fn empty(&mut self, dev: &mut dev::Dev) -> Result<()> {
        self.held += 1;
        self.shrink(dev, None, usize::MAX)
    }

    /// Every slot holds the bytes of the expert it stands for, and the tables name exactly those slots.
    pub(crate) fn check(&self, dev: &dev::Dev) -> Result<()> {
        let mut seen = 0;
        for c in &self.cards {
            for (il, e, ids) in c.classes.iter().flat_map(|c| c.blocks.iter().flatten()).filter_map(|s| s.owner.map(|(il, e)| (il, e, s.ids))) {
                seen += 1;
                let stack = self.stacks[il].as_ref().unwrap();
                anyhow::ensure!(stack.table.lock().unwrap().exps[e] == Some(ids), "table and slot disagree");
                stack.in_ram([e], self.n_expert)?; // from the file
                for (w, id) in stack.mats.iter().zip(ids) {
                    let data = w.expert_host(e, self.n_expert).data;
                    anyhow::ensure!(dev.owned(data) == Some(id), "expert {e} of layer {il}: lookups miss its slot");
                    let buf = crate::backend::Buf::new(dev.tensor(id).ptr, data.len(), ());
                    let got = dev.parts[c.card].be.get::<u8>(&buf, 0, data.len())?;
                    anyhow::ensure!(got == data, "expert {e} of layer {il}: the slot holds other bytes");
                }
            }
        }
        let listed: usize = self.stacks.iter().flatten().map(|s| {
            let t = s.table.lock().unwrap();
            assert_eq!(t.loaded, t.exps.iter().flatten().count());
            t.loaded
        }).sum();
        anyhow::ensure!(seen == listed, "{seen} filled slots, {listed} table entries");
        Ok(())
    }
}
