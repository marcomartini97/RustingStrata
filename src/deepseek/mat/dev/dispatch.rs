//! DeepSeek looks up a whole layer before any expert kernel can run.
//! The live set can be hundreds of experts, each with three matrices.
use super::*;
use std::sync::atomic::Ordering::Relaxed;

impl Dev {
    pub(in crate::deepseek) fn preferred(&self, group: usize, fallback: usize) -> usize {
        self.aff.get(&group).copied().unwrap_or(fallback)
    }

    /// KV growth can reduce the available budget between ranking passes.
    pub(in crate::deepseek) fn expert_capacity(&self) -> usize {
        self.budget_left() + self.exs.iter().filter(|e| !self.pinned.contains(&e.1))
            .map(|e| self.tensor(e.0).bytes()).sum::<usize>()
    }

    /// Return a complete cold expert to the pool at a safe batch boundary.
    /// No replacement bytes are written into an in-flight allocation.
    pub(in crate::deepseek) fn retire_expert(&mut self, data: [&[u8]; 3]) {
        for m in data {
            if self.remove_expert(m.as_ptr() as usize) != 0 { self.traffic.swaps += 1; }
        }
    }

    /// One allocation decision for the whole expert. Only independent
    /// groups can spill to a less full card.
    fn ds_fill<'s>(&mut self, mats: &mut [Mat; 3], card: Option<usize>, preferred: usize, need: usize, affinity: bool, admit: bool,
                   src: &dyn Fn(usize) -> Option<&'s [u8]>) -> usize {
        let room = |d: usize| self.parts[d].budget.saturating_sub(self.parts[d].bytes);
        let d = card.unwrap_or_else(|| {
            if affinity && room(preferred) >= need { return preferred; }
            (0..self.parts.len()).filter(|&i| room(i) >= need).max_by_key(|&i| room(i)).unwrap_or(preferred)
        });
        if !admit || room(d) < need { return d; }
        for m in &mut *mats {
            if m.gpu.is_some() { continue; }
            // The bytes from the host cache when it holds them: read in parallel, not faulted from the drive here.
            let data = src(m.data.as_ptr() as usize).unwrap_or(m.data);
            let t = Tensor { data, ty: m.ty, rows: m.rows, cols: m.cols, scale: m.scale };
            let Some(id) = self.upload_tensor(d, t, true) else { break };
            let key = m.data.as_ptr() as usize;
            self.traffic.upload_bytes += m.data.len() as u64;
            self.parts[d].fills += 1;
            self.ex.insert(key, self.exs.len());
            self.exs.push((id, key, self.now, 1.0));
            m.gpu = Some(id);
        }
        if mats.iter().any(|m| m.gpu.is_none()) {
            // The live allocator can run out before the planned budget.
            // Roll back before falling back to CPU or streaming.
            self.retire_expert(mats.each_ref().map(|m| m.data));
            for m in &mut *mats { m.gpu = None; }
        }
        d
    }

    /// Restore a prior target without fabricating any router lookups.
    pub(in crate::deepseek) fn prime_expert(&mut self, mut mats: [Mat; 3], preferred: usize) -> bool {
        if mats.iter().any(|m| self.resident(m.data)) {
            return mats.iter().all(|m| self.resident(m.data));
        }
        self.now += 1;
        let need = mats.iter().map(|m| m.data.len()).sum();
        let affinity = std::env::var_os("STRATA_DS_NO_AFFINITY").is_none();
        self.ds_fill(&mut mats, None, preferred, need, affinity, true, &|_| None);
        mats.iter().all(|m| !m.host_only())
    }

    /// Resolve hits first. Every touched slot is protected until this layer
    /// finishes, regardless of how many more experts the prompt selects.
    /// Each triplet stays on one card. None in the result means CPU work.
    /// `src(key)`: a host copy of the mapped matrix at `key` to upload from, waited for (`HostCache`).
    pub(crate) fn ds_experts<'s>(&mut self, weights: &mut [[Mat; 3]], preferred: usize, share: f32, prompt: bool, reserve: Option<usize>, target: Option<&[bool]>,
                                 src: &dyn Fn(usize) -> Option<&'s [u8]>) -> (Vec<Option<usize>>, usize) {
        self.reclaim();
        let start = self.now;
        let mut hits = 0;
        let mut cards = Vec::with_capacity(weights.len());
        let mut misses = 0;
        let affinity = std::env::var_os("STRATA_DS_NO_AFFINITY").is_none();
        let old = self.lookups;
        for (index, mats) in weights.iter_mut().enumerate() {
            let mut card = None;
            let mut need = 0;
            self.now += 1; // one eviction timestamp for all three projections
            for m in &mut *mats {
                self.traffic.bytes += m.data.len() as u64;
                self.lookups += 1;
                let key = m.data.as_ptr() as usize;
                if let Some(&slot) = self.ex.get(&key) {
                    let entry = &mut self.exs[slot];
                    entry.2 = self.now;
                    entry.3 += 1.0;
                    m.gpu = Some(entry.0);
                    card = Some(gpu_of(entry.0));
                    self.parts[gpu_of(entry.0)].hits += 1;
                    hits += 1;
                } else {
                    need += m.data.len();
                }
            }
            if need > 0 {
                let admit = target.is_none_or(|hot| hot[index])
                    && reserve.is_none_or(|left| self.budget_left() >= need + left);
                card = Some(self.ds_fill(mats, card, preferred, need, affinity, admit, src));
                if mats.iter().any(|m| m.gpu.is_none()) { misses += 1; }
            }
            cards.push(card);
        }
        if old / 4096 != self.lookups / 4096 {
            for e in &mut self.exs { e.3 *= 0.5; }
        }
        self.traffic.hits += hits;
        self.traffic.misses += self.lookups - old - hits;
        EX_LOOKUPS[0].fetch_add(hits, Relaxed);
        EX_LOOKUPS[1].fetch_add(self.lookups - old - hits, Relaxed);

        // A broad prefill touches most of a layer. Stream its excess through
        // reusable slots instead of cycling the entire cache on every chunk.
        let evict = target.is_none() && reserve.is_none() && !prompt && std::env::var_os("STRATA_DS_NOEVICT").is_none();
        let lfu = evict && std::env::var_os("STRATA_DS_LFU").is_some();
        let mut cpu = (misses as f32 * share).round() as usize;
        let mut next_stage = preferred;
        for (index, (mats, card)) in weights.iter_mut().zip(&mut cards).enumerate() {
            if mats.iter().all(|m| m.gpu.is_some()) { continue; }
            if cpu > 0 {
                cpu -= 1;
                *card = None;
                for m in mats { self.traffic.cpu_bytes += m.data.len() as u64; m.gpu = None; }
                continue;
            }
            // Fully cold experts have no placement constraint. Spread their
            // PCIe transfers and computation across the selected devices.
            if self.parts.len() > 1 && mats.iter().all(|m| m.gpu.is_none()) {
                *card = Some(next_stage);
                next_stage = (next_stage + 1) % self.parts.len();
            }
            let d = card.unwrap();
            for m in mats.iter_mut().filter(|m| m.gpu.is_none()) {
                self.traffic.upload_bytes += m.data.len() as u64;
                m.gpu = Some(STAGED);
                if !evict || self.parts[d].budget == 0 { continue; }
                let victim = self.exs.iter().enumerate()
                    .filter(|(_, (id, k, touched, freq))| *touched <= start && gpu_of(*id) == d &&
                        (!lfu || *freq <= 4.0) && !self.pinned.contains(k) && {
                            let t = self.tensor(*id);
                            t.ty == m.ty && t.rows == m.rows && t.cols == m.cols
                        })
                    .min_by(|(_, a), (_, b)| if lfu { a.3.total_cmp(&b.3).then(a.2.cmp(&b.2)) } else { a.2.cmp(&b.2) })
                    .map(|(slot, _)| slot);
                let Some(slot) = victim else { continue };
                let (id, old, ..) = self.exs[slot];
                let t = &mut self.parts[d].ts[(id & (1 << SHIFT) - 1) as usize];
                let dst = Buf::new(t.ptr, m.data.len(), ());
                if self.parts[d].be.htod(src(m.data.as_ptr() as usize).unwrap_or(m.data), &dst, 0).is_err() { continue; }
                crate::weights::cold(m.data);
                self.parts[d].ts[(id & (1 << SHIFT) - 1) as usize].scale = m.scale;
                let key = m.data.as_ptr() as usize;
                self.parts[d].fills += 1;
                self.traffic.swaps += 1;
                self.ex.remove(&old);
                self.ex.insert(key, slot);
                self.exs[slot] = (id, key, start + index as u64 + 1, 1.0);
                m.gpu = Some(id);
            }
        }
        (cards, misses)
    }
}

/// Dispatch in device order and return in the same order, independent of
/// completion order. One card takes the direct path. A separate pool avoids
/// blocking behind CPU matmuls or work waiting for the device lock.
pub(crate) fn run_cards<T: Sync>(
    groups: &std::collections::BTreeMap<usize, T>,
    run: impl Fn(&Part, &T) -> Option<Vec<f32>> + Sync,
) -> Vec<Option<Vec<f32>>> {
    if groups.is_empty() { return vec![]; }
    let Some(dev) = get() else { return vec![None; groups.len()] };
    let mut dev = dev.lock().unwrap();
    let Dev { parts, gpu_pool, .. } = &mut *dev;
    on_parts(parts, gpu_pool, groups, run)
}

fn on_parts<P: Send, T: Sync, R: Send>(
    parts: &mut [P],
    gpu_pool: &mut Option<rayon::ThreadPool>,
    groups: &std::collections::BTreeMap<usize, T>,
    run: impl Fn(&P, &T) -> R + Sync,
) -> Vec<R> {
    if let Some((&d, batch)) = groups.first_key_value() && groups.len() == 1 {
        return vec![run(&parts[d], batch)];
    }
    if gpu_pool.is_none() {
        *gpu_pool = rayon::ThreadPoolBuilder::new().num_threads(parts.len())
            .thread_name(|i| format!("ds-gpu-{i}")).build().ok();
    }
    let jobs = parts.iter_mut().enumerate().filter_map(|(i, part)| groups.get(&i).map(|g| (part, g))).collect::<Vec<_>>();
    debug_assert_eq!(jobs.len(), groups.len());
    if let Some(pool) = gpu_pool {
        let run = &run;
        pool.install(|| jobs.into_par_iter().map(|(p, g)| run(p, g)).collect())
    } else {
        jobs.into_iter().map(|(p, g)| run(p, g)).collect()
    }
}

#[test]
fn split_devices_overlap_and_return_in_device_order() {
    use std::{collections::BTreeMap, sync::Condvar, time::Duration};
    // A worker cannot return until the other has entered. Avoid depending on
    // wall-clock speed or the number of threads in the CPU matmul pool.
    let mut parts = [10, 20, 30];
    let mut pool = None;
    let jobs = BTreeMap::from([(2, 1), (0, 7)]);
    let entered = Mutex::new(0);
    let cv = Condvar::new();
    let out = on_parts(&mut parts, &mut pool, &jobs, |p, j| {
        let mut n = entered.lock().unwrap();
        *n += 1;
        cv.notify_all();
        let (n, _) = cv.wait_timeout_while(n, Duration::from_secs(3), |n| *n < 2).unwrap();
        assert_eq!(*n, 2, "both cards should run at once");
        p + j
    });
    assert_eq!(out, [17, 31]);
    let one = BTreeMap::from([(1, 2)]);
    assert_eq!(on_parts(&mut parts, &mut pool, &one, |p, j| p * j), [40]);
}
