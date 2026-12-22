//! Shared routing history for DeepSeek. The resident dense matrices are
//! assigned first. Each remaining entry identifies one routed expert of
//! one layer, including all three projections. Engram is never a candidate.
mod profile;
use super::{DsModel, Layer, Mat, pages};
use super::super::mat::{self, dev};
use rayon::prelude::*;
use std::sync::{Arc, Mutex};

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
enum Tier {
    Gpu,
    Ram,
    #[default]
    Disk,
}

#[derive(Default, Clone, Copy)]
struct Usage {
    recent: f32,
    history: f32,
    tier: Tier,
    // Any device matrix in this group needs to be retired together
    // with its siblings. The device remains authoritative for hits.
    loaded: bool,
    touched: bool,
}

#[derive(Default)]
struct Changes {
    retire: Vec<usize>,
    warm: Vec<usize>,
    cool: Vec<usize>,
    bytes: [usize; 2],
}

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
    const DEFAULT: Self = Self { every: 16, chunk: 2, recent: 0.75, history: 0.984375, past: 0.01, prompt: 32.0 };
    /// For VRAM slots that are swapped every few tokens. Replaying 14 prompts of NemoChonk Nano routes over 1800 slots,
    /// decode hits 53% with these and 48% with the default, with fewer swaps.
    const SWAPPED: Self = Self { every: 8, chunk: 32, recent: 0.95, history: 0.998, past: 0.1, prompt: 8.0 };
}

pub(super) struct Lookup {
    entries: Vec<Usage>,
    per_layer: usize,
    bytes: Vec<usize>,
    gpu: usize,
    ram: usize,
    steps: usize,
    ranked: bool,
    order: Vec<(usize, f32)>,
    profile: Option<profile::Profile>,
    aging: Aging,
}

impl Lookup {
    fn new(bytes: Vec<usize>, per_layer: usize, gpu: usize, ram: usize) -> Self {
        Self {
            entries: vec![Usage::default(); bytes.len() * per_layer],
            per_layer, bytes, gpu, ram, steps: 0, ranked: false, order: vec![], profile: None,
            aging: Aging::DEFAULT,
        }
    }

    pub(super) fn for_model(g: &crate::gguf::Gguf, layers: &[Layer], n: usize, budget: usize, remember: bool) -> Option<Arc<Mutex<Self>>> {
        if n == 0 || std::env::var("STRATA_DS_LUT").as_deref() == Ok("0")
            || ["STRATA_FIXED_EXPERTS", "STRATA_DS_LFU", "STRATA_DS_LRU", "STRATA_DS_NOEVICT"].iter().any(|key| std::env::var_os(key).is_some()) {
            return None;
        }
        let bytes: Vec<_> = layers.iter().map(|l| (l.gexps.data.len() + l.uexps.data.len() + l.dexps.data.len()) / n).collect();
        let size = bytes.iter().sum::<usize>() * n;
        if budget >= size || (budget == 0 && crate::weights::fits_ram()) { return None; }
        // This is a soft target for the file cache, never an anonymous
        // allocation. Leave space for the OS, scratch buffers, KV growth
        // and a changing set of previously unseen experts.
        let free = crate::weights::ram_budget().unwrap_or(0) as usize;
        let ceiling = free.saturating_sub(6 << 30);
        let ram = if crate::weights::fits_ram() { size } else {
            std::env::var("STRATA_DS_RAM_MIB").ok().and_then(|v| v.parse::<usize>().ok())
                .map_or(ceiling / 4 * 3, |m| m.saturating_mul(1 << 20).min(ceiling))
        }.min(size - budget);
        crate::say!("DeepSeek expert lookup: {} layers x {n} experts, {} MiB GPU, {} MiB file-backed RAM target, remaining weights on demand",
            layers.len(), budget >> 20, ram >> 20);
        let mut table = Self::new(bytes, n, budget, ram);
        let persist = std::env::var("STRATA_DS_LUT_PROFILE").map_or(remember, |s| s == "1");
        if persist {
            if let Some(profile) = profile::Profile::for_model(g) {
                table.attach(profile);
            } else {
                crate::say!("DeepSeek routing profile unavailable, learning in memory");
            }
        }
        Some(Arc::new(Mutex::new(table)))
    }

    /// Count all routed tokens, including GPU hits and repeated prompt
    /// selections. Bound a long prompt's influence on subsequent decode.
    pub(super) fn observe(&mut self, il: usize, nt: usize, routed: &[(usize, usize)]) -> Option<Vec<bool>> {
        let start = il * self.per_layer;
        let weight = 1.0f32.min(self.aging.prompt / nt.max(1) as f32);
        for &(e, count) in routed {
            let item = &mut self.entries[start + e];
            item.recent += weight * count as f32;
            item.history += count as f32;
            item.touched = true;
        }
        self.ranked.then(|| routed.iter().map(|&(e, _)| self.entries[start + e].tier == Tier::Gpu).collect())
    }

    pub(super) fn note_slots(&mut self, il: usize, routed: &[(usize, usize)], mats: &[[Mat; 3]]) {
        for (&(e, _), group) in routed.iter().zip(mats) {
            if group.iter().any(|m| !m.host_only()) { self.entries[il * self.per_layer + e].loaded = true; }
        }
    }

    fn due(&mut self, nt: usize) -> bool {
        self.steps += nt;
        nt >= self.aging.chunk || self.steps >= self.aging.every
    }

    /// Re-rank across all layers, not just within a layer. Prefer the
    /// current tier at close scores to avoid repeated PCIe transfers.
    fn rank(&mut self) -> Changes { self.plan(true) }

    fn plan(&mut self, age: bool) -> Changes {
        let mut changes = Changes::default();
        self.order.clear();
        for (i, item) in self.entries.iter().enumerate() {
            if item.history == 0.0 { continue; }
            let cost = self.bytes[i / self.per_layer].max(1) as f32;
            let keep = if item.tier == Tier::Gpu { 1.2 } else { 1.0 };
            self.order.push((i, (item.recent + self.aging.past * item.history) * keep / cost));
        }
        self.order.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let mut warm = 64 << 20;
        for &(i, _) in &self.order {
            let cost = self.bytes[i / self.per_layer];
            let item = &mut self.entries[i];
            let target = if cost <= self.gpu - changes.bytes[0] {
                changes.bytes[0] += cost;
                Tier::Gpu
            } else if cost <= self.ram - changes.bytes[1] {
                changes.bytes[1] += cost;
                Tier::Ram
            } else { Tier::Disk };
            if item.loaded && target != Tier::Gpu {
                changes.retire.push(i);
                item.loaded = false;
            }
            if target == Tier::Ram && item.tier != Tier::Ram && self.ranked && cost <= warm {
                changes.warm.push(i);
                warm -= cost;
            }
            // The broad prompt also touches one-off experts that never
            // earned a RAM slot. Lower their reclaim priority once used.
            if self.ram > 0 && target == Tier::Disk && (item.tier != Tier::Disk || item.touched) {
                changes.cool.push(i);
            }
            item.touched = false;
            item.tier = target;
            if age {
                item.recent *= self.aging.recent;
                item.history *= self.aging.history;
            }
        }
        self.ranked = true;
        self.steps = 0;
        changes
    }
}

impl DsModel<'_> {
    /// Restore the hottest groups before accepting requests. Bound startup
    /// I/O on multi-GPU servers and leave further promotion demand-driven.
    pub(super) fn prime_lookup(&self) {
        let (Some(table), Some(device)) = (&self.lookup, dev::get()) else { return };
        let mut table = table.lock().unwrap();
        if !table.ranked || std::env::var_os("STRATA_DS_NOPREFETCH").is_some() { return; }
        let limit = std::env::var("STRATA_DS_LUT_WARM_MIB").ok().and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(1024).saturating_mul(1 << 20);
        let n = table.per_layer;
        let mut selected = Vec::new();
        let mut bytes = 0;
        for &(i, _) in &table.order {
            if table.entries[i].tier != Tier::Gpu { continue; }
            let cost = table.bytes[i / n];
            if cost > limit - bytes { continue; }
            bytes += cost;
            let l = &self.layers[i / n];
            selected.push((i, [l.gexps, l.uexps, l.dexps].map(|m| m.expert_host(i % n, n))));
        }
        if selected.is_empty() { return; }
        let t = std::time::Instant::now();
        if !crate::weights::preloaded() {
            selected.par_iter().for_each(|(_, group)| {
                for m in group { pages::prefetch(m.data); }
            });
        }
        let mut gpu = device.lock().unwrap();
        let (mut count, mut loaded) = (0, 0);
        for (i, group) in selected {
            let il = i / n;
            let key = self.layers[il].gexps.data.as_ptr() as usize;
            let card = gpu.preferred(key, self.card[il]);
            if gpu.prime_expert(group, card) {
                table.entries[i].loaded = true;
                count += 1;
                loaded += table.bytes[il];
            }
        }
        crate::say!("DeepSeek routing profile restored {count} experts ({} MiB) to GPU in {:.2}s", loaded >> 20, t.elapsed().as_secs_f32());
    }

    /// Fill the host expert cache with the most used experts that live
    /// outside VRAM, in the background, ranked by the saved routing profile.
    pub(super) fn warm_host(&self) {
        let (Some(table), Some(host)) = (&self.lookup, &self.host) else { return };
        let table = table.lock().unwrap();
        if !table.ranked || std::env::var_os("STRATA_DS_NOPREFETCH").is_some() { return; }
        let n = table.per_layer;
        let budget = host.capacity() / 10 * 9;
        let device = dev::get().map(|d| d.lock().unwrap());
        let (mut mats, mut bytes) = (Vec::new(), 0);
        for &(i, _) in &table.order {
            if bytes >= budget { break; }
            let l = &self.layers[i / n];
            for m in [l.gexps, l.uexps, l.dexps] {
                let data = m.expert_host(i % n, n).data;
                if device.as_ref().is_some_and(|d| d.resident(data)) { continue; }
                bytes += data.len();
                mats.push((data.as_ptr() as usize, data.len()));
            }
        }
        drop((device, table));
        if mats.is_empty() { return; }
        crate::say!("DeepSeek host expert cache: warming {} MiB of the most used experts in the background", bytes >> 20);
        host.warm(mats.into_iter());
    }

    /// Save a short turn before returning to the input loop. A long
    /// generation also checkpoints at regular re-ranking boundaries.
    pub fn save_lookup(&self) {
        if let Some(table) = &self.lookup { table.lock().unwrap().checkpoint(true); }
    }

    /// Called only between batches under the shared slot's expert guard.
    /// No in-flight batch may still hold one of the retired tensor ids.
    pub(super) fn place_experts(&self, nt: usize) {
        let Some(table) = &self.lookup else { return };
        let mut lookup = table.lock().unwrap();
        lookup.changed(nt);
        if !lookup.due(nt) { return; }
        if let Some(gpu) = dev::get() { lookup.gpu = gpu.lock().unwrap().expert_capacity(); }
        let changes = lookup.rank();
        lookup.checkpoint(false);
        drop(lookup);
        let n = self.cfg.n_expert;
        let layers = &self.layers;
        let group = |i: usize| {
            let l = &layers[i / n];
            [l.gexps, l.uexps, l.dexps].map(|m| m.expert_host(i % n, n).data)
        };
        if !changes.retire.is_empty() && let Some(gpu) = dev::get() {
            let mut gpu = gpu.lock().unwrap();
            for &i in &changes.retire { gpu.retire_expert(group(i)); }
        }
        // The host cache, when present, decides what stays in RAM itself.
        if !crate::weights::fits_ram() && self.host.is_none() && std::env::var_os("STRATA_DS_NOPREFETCH").is_none() {
            changes.warm.par_iter().for_each(|&i| {
                for data in group(i) { pages::prefetch(data); }
            });
            changes.cool.par_iter().for_each(|&i| {
                for data in group(i) { pages::cool(data); }
            });
        }
        if std::env::var_os("STRATA_DS_PROF").is_some() {
            eprintln!("DeepSeek placement: GPU target {} MiB, RAM target {} MiB, retired {} experts, warmed {}, cooled {}, resident {} matrices",
                changes.bytes[0] >> 20, changes.bytes[1] >> 20, changes.retire.len(), changes.warm.len(), changes.cool.len(),
                mat::dev_info().map_or(0, |info| info.1));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frequent_groups_move_across_layers_and_tiers() {
        let mut l = Lookup::new(vec![10, 10], 3, 10, 20);
        assert!(l.observe(0, 4, &[(0, 3), (2, 1)]).is_none());
        l.observe(1, 4, &[(1, 4), (0, 2)]);
        let changes = l.rank();
        assert_eq!(changes.bytes, [10, 20]);
        assert_eq!(l.entries[4].tier, Tier::Gpu);
        assert_eq!(l.entries[0].tier, Tier::Ram);
        assert_eq!(l.entries[3].tier, Tier::Ram);
        assert_eq!(l.entries[2].tier, Tier::Disk);
        l.entries[4].loaded = true;
        for _ in 0..16 { l.observe(0, 1, &[(2, 1)]); }
        let changes = l.rank();
        assert_eq!(changes.retire, [4]);
        assert_eq!(l.entries[2].tier, Tier::Gpu);
        assert_eq!(l.entries[4].tier, Tier::Ram);
        assert_eq!(l.entries[3].tier, Tier::Disk);
        assert_eq!(changes.cool, [3]);
        assert_eq!(l.observe(0, 1, &[(2, 1), (0, 1)]), Some(vec![true, false]));
    }

    #[test]
    fn whole_groups_fit_mixed_byte_budgets_and_no_device() {
        let mut l = Lookup::new(vec![11, 5], 2, 10, 11);
        l.observe(0, 64, &[(0, 64), (1, 2)]);
        l.observe(1, 64, &[(0, 3), (1, 1)]);
        assert_eq!(l.rank().bytes, [10, 11]);
        assert_eq!(l.entries[0].tier, Tier::Ram);
        l.gpu = 0;
        assert_eq!(l.rank().bytes, [0, 11]);
        assert!(l.entries.iter().all(|e| e.tier != Tier::Gpu));
    }
}

/// Host-only variant for two-projection experts. Keep the same aging and atomic
/// profile format, using the GGUF header hash to isolate checkpoints.
pub(crate) struct HostLookup(Lookup);

impl HostLookup {
    /// The table for `sizes[layer]` bytes per expert. `ram` is the host cache's capacity, 0 when the whole model is in
    /// RAM. `vram`: the experts also have VRAM slots that `score` ranks; such a table exists even without a profile.
    pub(crate) fn new(g: &crate::gguf::Gguf, sizes: Vec<usize>, n: usize, ram: usize, vram: bool) -> Option<Self> {
        let off = std::env::var("STRATA_DS_LUT").as_deref() == Ok("0");
        if off && !vram { return None; }
        let mut table = Lookup::new(sizes, n, 0, ram / 10 * 9);
        if vram { table.aging = Aging::SWAPPED; }
        if !off && std::env::var("STRATA_DS_LUT_PROFILE").as_deref() != Ok("0")
            && let Some(profile) = profile::Profile::for_model(g) {
            table.attach(profile);
        }
        Some(Self(table))
    }

    pub(crate) fn warm(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        let n = self.0.per_layer;
        self.0.order.iter().filter_map(move |&(i, _)| {
            (self.0.entries[i].tier == Tier::Ram).then_some((i / n, i % n))
        })
    }

    /// Count the routes `(expert, weight)` of `nt` tokens in layer `il`.
    pub(crate) fn observe(&mut self, il: usize, nt: usize, routes: &[(usize, f32)]) {
        let weight = 1.0f32.min(self.0.aging.prompt / nt.max(1) as f32);
        for &(e, _) in routes {
            let item = &mut self.0.entries[il * self.0.per_layer + e];
            item.recent += weight;
            item.history += if self.0.aging.past > Aging::DEFAULT.past { weight } else { 1.0 };
            item.touched = true;
        }
    }

    /// How much expert `e` of layer `il` is used, 0 if it never was.
    pub(crate) fn score(&self, il: usize, e: usize) -> f32 {
        let item = &self.0.entries[il * self.0.per_layer + e];
        item.recent + self.0.aging.past * item.history
    }

    /// Bytes of experts that live in VRAM: the RAM tier starts after the most used ones.
    pub(crate) fn set_vram(&mut self, bytes: usize) { self.0.gpu = bytes; }

    pub(crate) fn hot(&self, il: usize, e: usize) -> bool {
        self.0.entries[il * self.0.per_layer + e].tier == Tier::Ram
    }

    /// After a chunk of `nt` tokens. Whether the statistics are due for a new placement; `age` follows it.
    pub(crate) fn advance(&mut self, nt: usize) -> bool {
        self.0.changed(nt);
        self.0.due(nt)
    }

    /// Whether the next decoded token makes the statistics due.
    pub(crate) fn soon(&self) -> bool { self.0.steps + 4 >= self.0.aging.every }

    /// Fade the statistics, and rank the tiers again when a host cache follows them.
    pub(crate) fn age(&mut self) {
        if self.0.ram > 0 {
            self.0.rank();
            self.0.checkpoint(false);
        } else {
            for item in &mut self.0.entries {
                item.recent *= self.0.aging.recent;
                item.history *= self.0.aging.history;
            }
            self.0.steps = 0;
        }
    }

    pub(crate) fn save(&mut self) { self.0.checkpoint(true); }
}

#[test]
fn host_lookup_ranks_experts_across_sparse_layers() {
    // Layer one has no MoE. There is capacity for just one pair of projections.
    let mut table = HostLookup(Lookup::new(vec![100, 0, 100], 3, 0, 100));
    let uses = |v: &[(usize, usize)]| v.iter().flat_map(|&(e, c)| vec![(e, 1.0); c]).collect::<Vec<_>>();
    table.observe(0, 4, &uses(&[(1, 2), (2, 1)]));
    table.observe(2, 4, &uses(&[(0, 4)]));
    assert!(table.advance(4));
    table.age();
    assert_eq!(table.warm().collect::<Vec<_>>(), [(2, 0)]);
    assert!(table.hot(2, 0));
    assert!(!table.hot(0, 1));
    table.observe(0, 16, &uses(&[(1, 16)]));
    assert!(table.advance(16));
    table.age();
    assert_eq!(table.warm().collect::<Vec<_>>(), [(0, 1)]);
    // The most used expert moves to VRAM, which frees its place in RAM for the next one.
    table.set_vram(100);
    table.age();
    assert_eq!(table.warm().collect::<Vec<_>>(), [(2, 0)]);
}
