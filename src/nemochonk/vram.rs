//! The routed experts in VRAM. Every free MiB beyond what a request needs holds experts, the most used ones by the
//! routing table (`HostLookup`) that also ranks the RAM tier and is saved between runs. Every few tokens the least used
//! experts make way for more used ones, and when K/V or scratch needs the room whole blocks of slots are given back.
use super::{GpuExpTable, HostLookup, Layer, gpu_expert_ty};
use crate::{deepseek::mat::dev::{self, SlotMat, SlotShape}, host_cache::HostCache, quant::GgmlType};
use anyhow::Result;
use std::sync::{Arc, Mutex, Weak};

/// Slots allocated and freed together (about 40 MB).
const BLOCK: usize = 16;
/// Experts replaced at one re-ranking, every 8 decoded tokens, and after a prompt chunk.
const SWAPS: usize = 32;
const PROMPT_SWAPS: usize = 192;
/// How much more used than the expert in a slot another one has to be to replace it.
const MARGIN: f32 = 1.2;
/// VRAM kept free for what a request allocates between two checks: scratch, slot states and the sparse indices, which
/// grow by about 100 MB in one chunk at 110k tokens.
const RESERVE: usize = 448 << 20;
/// Kept free while an image is encoded: the vision encoder allocates its own buffers.
const IMAGE_ROOM: usize = 1536 << 20;

/// An expert: its layer and its number.
type Id = (usize, usize);

struct Slot {
    ids: [u32; 2],
    owner: Option<Id>,
}

/// Experts with the same types and shapes, so any of them fits any slot. A GGUF has one shape per layer, an EXL3 pack
/// a width per expert.
struct Class {
    shape: SlotShape,
    /// By layer, the numbers of its experts.
    experts: Vec<(usize, Vec<u32>)>,
    count: usize,
    blocks: Vec<Vec<Slot>>,
}

impl Class {
    fn slot_bytes(&self) -> usize { self.shape.bytes() }
    fn slots(&self) -> usize { self.blocks.len() * BLOCK }
}

struct Card {
    card: usize,
    classes: Vec<Class>,
    /// Most bytes the slots may take (`STRATA_NEMO_GPU_EXPS`).
    limit: usize,
}

pub(super) struct Vram {
    cards: Vec<Card>,
    /// By layer, None without routed experts that run on the GPU.
    tables: Vec<Option<Arc<Mutex<GpuExpTable>>>>,
    n_expert: usize,
    reserve: usize,
    /// Images being encoded: no growth meanwhile.
    held: usize,
    pub(super) swaps: usize,
}

/// The experts of `class` outside VRAM that were used, most used first.
fn wanted(class: &Class, tables: &[Option<Arc<Mutex<GpuExpTable>>>], lut: &HostLookup, limit: usize) -> Vec<(f32, Id)> {
    let mut v = Vec::new();
    for (il, experts) in &class.experts {
        let il = *il;
        let t = tables[il].as_ref().unwrap().lock().unwrap();
        v.extend(experts.iter().map(|&e| e as usize).filter(|&e| t.exps[e].is_none())
            .map(|e| (lut.score(il, e), (il, e))).filter(|x| x.0 > 0.0));
    }
    let order = |a: &(f32, Id), b: &(f32, Id)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
    if v.len() > limit { v.select_nth_unstable_by(limit, order); v.truncate(limit); }
    v.sort_unstable_by(order);
    v
}

impl Vram {
    pub(super) fn new(layers: &[Layer], cards: &[usize], n_expert: usize, per_layer: Option<usize>, exl3: bool) -> Option<Self> {
        let mut by_card: Vec<Card> = Vec::new();
        let mut tables = vec![None; layers.len()];
        for (il, l) in layers.iter().enumerate() {
            let Some(m) = l.ffn.as_ref().and_then(|f| f.moe.as_ref()) else { continue };
            if !gpu_expert_ty(m.up.ty) || !gpu_expert_ty(m.down.ty) || m.up.scale != 1.0 || m.down.scale != 1.0 { continue; }
            let mats = |e: usize| [m.up, m.down].map(|w| w.expert_host(e, n_expert));
            let shape = |e: usize, exl3: [Option<_>; 2]| {
                let mut k = 0;
                SlotShape { mats: mats(e).map(|x| { k += 1; SlotMat { ty: x.ty, rows: x.rows, cols: x.cols, len: x.data.len(), exl3: exl3[k - 1] } }) }
            };
            let mut shapes: Vec<(SlotShape, Vec<u32>)> = Vec::new();
            if m.up.ty == GgmlType::EXL3 || m.down.ty == GgmlType::EXL3 {
                if !exl3 || m.up.ty != m.down.ty { continue; }
                let all: Option<Vec<_>> = (0..n_expert).map(|e| { let [u, d] = mats(e); crate::cuda::exl3::experts::layout(u.data, d.data) }).collect();
                let Some(all) = all else { continue };
                for (e, s) in all.into_iter().enumerate() {
                    let s = shape(e, s.map(Some));
                    match shapes.iter_mut().find(|x| x.0 == s) {
                        Some(x) => x.1.push(e as u32),
                        None => shapes.push((s, vec![e as u32])),
                    }
                }
            } else {
                shapes.push((shape(0, [None; 2]), (0..n_expert as u32).collect()));
            }
            tables[il] = Some(Arc::clone(&m.gpu_exps));
            let at = by_card.iter().position(|c| c.card == cards[il]).unwrap_or_else(|| {
                by_card.push(Card { card: cards[il], classes: vec![], limit: 0 });
                by_card.len() - 1
            });
            let card = &mut by_card[at];
            let bytes: usize = shapes.iter().map(|(s, e)| s.bytes() * e.len()).sum();
            card.limit += bytes / n_expert * per_layer.unwrap_or(n_expert).min(n_expert);
            for (shape, experts) in shapes {
                let count = experts.len();
                match card.classes.iter_mut().find(|c| c.shape == shape) {
                    Some(c) => { c.experts.push((il, experts)); c.count += count; }
                    None => card.classes.push(Class { shape, experts: vec![(il, experts)], count, blocks: vec![] }),
                }
            }
        }
        let mib = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<usize>().ok()).map(|v| v << 20);
        (!by_card.is_empty()).then(|| Self {
            cards: by_card, tables, n_expert,
            reserve: mib("STRATA_NEMO_VRAM_RESERVE_MIB").unwrap_or(RESERVE) + dev::max_margin(),
            held: 0, swaps: 0,
        })
    }

    /// Experts in VRAM, and the bytes of all slots.
    pub(super) fn usage(&self) -> (usize, usize) {
        let classes = || self.cards.iter().flat_map(|c| &c.classes);
        (classes().flat_map(|c| c.blocks.iter().flatten()).filter(|s| s.owner.is_some()).count(),
            classes().map(|c| c.slots() * c.slot_bytes()).sum())
    }

    /// Bytes of slots on `card`, which other state may take back.
    pub(super) fn bytes_on(&self, card: usize) -> usize {
        self.cards.iter().filter(|c| c.card == card).flat_map(|c| &c.classes).map(|c| c.slots() * c.slot_bytes()).sum()
    }

    fn clear(&self, id: Id) {
        let mut t = self.tables[id.0].as_ref().unwrap().lock().unwrap();
        if t.exps[id.1].take().is_some() { t.loaded -= 1; }
    }

    /// Put `new` in a slot. Its table entry appears only after a complete copy.
    #[allow(clippy::too_many_arguments)]
    fn fill(&mut self, dev: &dev::Dev, layers: &[Layer], host: Option<&HostCache>, (ci, k, b, s): (usize, usize, usize, usize), new: Id) -> Result<()> {
        let (ids, old) = { let x = &mut self.cards[ci].classes[k].blocks[b][s]; (x.ids, x.owner.take()) };
        if let Some(old) = old { self.clear(old); }
        let m = layers[new.0].ffn.as_ref().unwrap().moe.as_ref().unwrap();
        let data = [m.up, m.down].map(|w| w.expert_host(new.1, self.n_expert).data);
        // Down's trellis arrives with the up projection of an EXL3 expert.
        let from = [0, self.cards[ci].classes[k].shape.mats[1].exl3.map_or(0, |e| e.suh_off)];
        if let Some(h) = host {
            let (copies, _pins) = h.fetch(&data, &[true; 2]);
            for ((&(bytes, pending), id), from) in copies.iter().zip(ids).zip(from) {
                if let Some(p) = pending { crate::host_cache::wait(p); }
                dev.write_slot(id, bytes, from)?;
            }
            drop((copies, _pins));
            // VRAM serves it now: RAM is better used for one that is not there.
            h.demote(data.iter().map(|d| d.as_ptr() as usize));
        } else {
            for ((d, id), from) in data.iter().zip(ids).zip(from) { dev.write_slot(id, d, from)?; }
        }
        self.cards[ci].classes[k].blocks[b][s].owner = Some(new);
        let mut t = self.tables[new.0].as_ref().unwrap().lock().unwrap();
        t.exps[new.1] = Some((ids[0], ids[1]));
        t.loaded += 1;
        Ok(())
    }

    /// Allocate a block for class `k`. False when the GPU has no room after all.
    fn grow(&mut self, dev: &mut dev::Dev, ci: usize, k: usize) -> bool {
        let c = &mut self.cards[ci];
        let Some(ids) = dev.add_slots(c.card, BLOCK, &c.classes[k].shape) else { return false };
        c.classes[k].blocks.push(ids.into_iter().map(|ids| Slot { ids, owner: None }).collect());
        true
    }

    fn drop_block(&mut self, dev: &mut dev::Dev, ci: usize, k: usize, b: usize) -> Result<()> {
        let block = self.cards[ci].classes[k].blocks.swap_remove(b);
        for id in block.iter().filter_map(|s| s.owner) { self.clear(id); }
        let ids: Vec<_> = block.iter().map(|s| s.ids).collect();
        dev.drop_slots(self.cards[ci].card, &ids)
    }

    /// The block whose experts are used least per byte.
    fn coldest(&self, ci: usize, lut: Option<&HostLookup>) -> Option<(f32, usize, usize)> {
        self.cards[ci].classes.iter().enumerate().flat_map(|(k, c)| c.blocks.iter().enumerate().map(move |(b, x)| {
            let used: f32 = x.iter().filter_map(|s| s.owner).map(|(il, e)| lut.map_or(1.0, |l| l.score(il, e))).sum();
            (used / c.slot_bytes() as f32, k, b)
        })).min_by(|a, b| a.0.total_cmp(&b.0))
    }

    /// Free blocks until every GPU has `room` bytes left.
    fn shrink(&mut self, dev: &mut dev::Dev, lut: Option<&HostLookup>, room: usize) -> Result<()> {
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
    pub(super) fn make_room(&mut self, dev: &mut dev::Dev, lut: &HostLookup, n: usize) -> Result<()> {
        // A decoded token allocates next to nothing, so half the reserve will do.
        let room = if n >= 32 { self.reserve } else { self.reserve / 2 };
        self.shrink(dev, Some(lut), room)
    }

    /// The class that gains most per byte from another block: by its unserved uses, or before any use by its share of
    /// slots.
    fn hungriest(&self, ci: usize, lut: &HostLookup) -> Option<(f32, usize)> {
        let c = &self.cards[ci];
        let open = |k: &Class| k.count >= k.slots() + BLOCK;
        let gain = |k: &Class| {
            let empty = k.blocks.iter().flatten().filter(|s| s.owner.is_none()).count();
            wanted(k, &self.tables, lut, empty + BLOCK).iter().skip(empty).map(|x| x.0).sum::<f32>() / k.slot_bytes() as f32
        };
        let best = c.classes.iter().enumerate().filter(|(_, k)| open(k)).map(|(i, k)| (gain(k), i))
            .max_by(|a, b| a.0.total_cmp(&b.0))?;
        if best.0 > 0.0 { return Some(best); }
        let share = |k: &Class| (k.slots() + BLOCK) as f32 / k.count as f32;
        c.classes.iter().enumerate().filter(|(_, k)| open(k))
            .min_by(|(_, a), (_, b)| share(a).total_cmp(&share(b))).map(|(i, _)| (0.0, i))
    }

    /// Follow the routing: grow into free VRAM, fill empty slots, and swap up to `swaps` experts.
    pub(super) fn place(&mut self, dev: &mut dev::Dev, layers: &[Layer], lut: &HostLookup, host: Option<&HostCache>, swaps: usize, grow: usize) -> Result<()> {
        let mut left = swaps;
        for ci in 0..self.cards.len() {
            let card = self.cards[ci].card;
            let mut grown = 0;
            while self.held == 0 && grown < grow {
                let Some((_, k)) = self.hungriest(ci, lut) else { break };
                let need = BLOCK * self.cards[ci].classes[k].slot_bytes();
                // One block of slack, or a chunk's scratch would make the next check drop what this one added.
                if dev.parts[card].be.mem_info()?.0 < self.reserve + 2 * need
                    || self.bytes_on(card) + need > self.cards[ci].limit.next_multiple_of(need)
                    || !self.grow(dev, ci, k) { break; }
                grown += 1;
            }
            // Layers of another shape may need the slots more. Moving a block costs up to BLOCK copies.
            if grown == 0 && left >= BLOCK && self.held == 0
                && let (Some((gain, k)), Some((loss, from, b))) = (self.hungriest(ci, lut), self.coldest(ci, Some(lut)))
                && k != from && gain > 1.5 * loss
            {
                self.drop_block(dev, ci, from, b)?;
                self.grow(dev, ci, k);
            }
            let mut moves: Vec<(f32, usize, usize, usize, Id)> = Vec::new();
            for (k, c) in self.cards[ci].classes.iter().enumerate() {
                let mut slots: Vec<(f32, usize, usize)> = c.blocks.iter().enumerate().flat_map(|(b, x)| x.iter().enumerate()
                    .map(move |(s, x)| (x.owner.map_or(-1.0, |(il, e)| lut.score(il, e)), b, s))).collect();
                slots.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                let new = wanted(c, &self.tables, lut, slots.len().min(left));
                moves.extend(new.into_iter().zip(slots).take_while(|((n, _), (o, ..))| *o < 0.0 || *n > MARGIN * o)
                    .map(|((n, id), (o, b, s))| (n - o.max(0.0), k, b, s, id)));
            }
            moves.sort_by(|a, b| b.0.total_cmp(&a.0));
            for (_, k, b, s, id) in moves {
                if left == 0 { break; }
                self.fill(dev, layers, host, (ci, k, b, s), id)?;
                self.swaps += 1;
                left -= 1;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
impl Vram {
    /// Free every slot and stay without.
    pub(super) fn empty(&mut self, dev: &mut dev::Dev) -> Result<()> {
        self.held += 1;
        self.shrink(dev, None, usize::MAX)
    }

    /// Every slot holds the bytes of the expert it stands for, and the tables name exactly those slots.
    pub(super) fn check(&self, dev: &dev::Dev, layers: &[Layer]) -> Result<()> {
        let mut seen = 0;
        for (il, e, ids) in self.cards.iter().flat_map(|c| &c.classes).flat_map(|c| c.blocks.iter().flatten())
            .filter_map(|s| s.owner.map(|(il, e)| (il, e, s.ids))) {
            seen += 1;
            let m = layers[il].ffn.as_ref().unwrap().moe.as_ref().unwrap();
            anyhow::ensure!(m.gpu_exps.lock().unwrap().exps[e] == Some((ids[0], ids[1])), "table and slot disagree");
            for (w, id) in [m.up, m.down].iter().zip(ids) {
                let data = w.expert_host(e, self.n_expert).data;
                let t = dev.tensor(id);
                let buf = crate::backend::Buf::new(t.ptr, data.len(), ());
                let got = dev.parts[self.cards.iter().find(|c| c.classes.iter().any(|k| k.experts.iter().any(|x| x.0 == il))).unwrap().card]
                    .be.get::<u8>(&buf, 0, data.len())?;
                anyhow::ensure!(got == data, "expert {e} of layer {il}: the slot holds other bytes");
            }
        }
        let listed: usize = self.tables.iter().flatten().map(|t| {
            let t = t.lock().unwrap();
            assert_eq!(t.loaded, t.exps.iter().flatten().count());
            t.loaded
        }).sum();
        anyhow::ensure!(seen == listed, "{seen} filled slots, {listed} table entries");
        Ok(())
    }
}

pub(super) const fn swaps_after(n: usize) -> usize { if n >= 32 { PROMPT_SWAPS } else { SWAPS } }

/// The experts of the served model, for the image encoder, which has a GPU context of its own.
static SERVED: Mutex<Option<(Weak<Mutex<Vram>>, Weak<Mutex<()>>)>> = Mutex::new(None);

pub(super) fn serve(v: &Arc<Mutex<Vram>>, guard: &Arc<Mutex<()>>) {
    *SERVED.lock().unwrap() = Some((Arc::downgrade(v), Arc::downgrade(guard)));
}

/// Keeps VRAM free for an image until dropped. The experts then grow back.
pub(super) struct ImageRoom(Option<Arc<Mutex<Vram>>>);

pub(super) fn image_room() -> ImageRoom {
    let served = SERVED.lock().unwrap().as_ref().and_then(|(v, g)| Some((v.upgrade()?, g.upgrade()?)));
    let Some((v, guard)) = served else { return ImageRoom(None) };
    {
        // Between two chunks: no queued work uses the slots.
        let _guard = guard.lock().unwrap_or_else(|e| e.into_inner());
        let mut vram = v.lock().unwrap();
        vram.held += 1;
        if let Some(d) = dev::get()
            && let Err(e) = vram.shrink(&mut d.lock().unwrap(), None, IMAGE_ROOM) {
            crate::say!("NemoChonk: no VRAM freed for the image: {e:#}");
        }
    }
    ImageRoom(Some(v))
}

impl Drop for ImageRoom {
    fn drop(&mut self) {
        if let Some(v) = &self.0 { v.lock().unwrap_or_else(|e| e.into_inner()).held -= 1; }
    }
}
