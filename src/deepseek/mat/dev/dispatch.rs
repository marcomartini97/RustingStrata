//! DeepSeek looks up a whole layer before any expert kernel can run.
//! The live set can be hundreds of experts, each with three matrices.
use super::*;
use std::sync::atomic::Ordering::Relaxed;

impl Dev {
    /// Resolve hits first. Every touched slot is protected until this layer
    /// finishes, regardless of how many more experts the prompt selects.
    /// Each triplet stays on one card. None in the result means CPU work.
    pub(crate) fn ds_experts(&mut self, weights: &mut [[Mat; 3]], preferred: usize, share: f32, prompt: bool) -> (Vec<Option<usize>>, usize) {
        self.reclaim();
        let start = self.now;
        let mut hits = 0;
        let mut cards = Vec::with_capacity(weights.len());
        let mut misses = 0;
        let affinity = std::env::var_os("STRATA_DS_NO_AFFINITY").is_none();
        let old = self.lookups;
        for mats in &mut *weights {
            let mut card = None;
            let mut need = 0;
            for m in &mut *mats {
                self.now += 1;
                self.lookups += 1;
                let key = m.data.as_ptr() as usize;
                if let Some(&slot) = self.ex.get(&key) {
                    let entry = &mut self.exs[slot];
                    entry.2 = self.now;
                    entry.3 += 1.0;
                    m.gpu = Some(entry.0);
                    card = Some(gpu_of(entry.0));
                    hits += 1;
                } else {
                    need += m.data.len();
                }
            }
            if need > 0 {
                let room = |d: usize| self.parts[d].budget.saturating_sub(self.parts[d].bytes);
                let d = card.unwrap_or_else(|| {
                    if affinity && room(preferred) >= need { return preferred; }
                    (0..self.parts.len()).filter(|&i| room(i) >= need).max_by_key(|&i| room(i)).unwrap_or(preferred)
                });
                card = Some(d);
                // Don't strand a partial triplet when another card can hold
                // the entire expert, or when the budget is exhausted.
                if room(d) >= need {
                    for m in &mut *mats {
                        if m.gpu.is_some() { continue; }
                        let Some(id) = self.upload_on(d, m.data, m.ty, m.rows, m.cols, m.scale) else { break };
                        let key = m.data.as_ptr() as usize;
                        self.ex.insert(key, self.exs.len());
                        self.exs.push((id, key, self.now, 1.0));
                        m.gpu = Some(id);
                    }
                }
                if mats.iter().any(|m| m.gpu.is_none()) { misses += 1; }
            }
            cards.push(card);
        }
        if old / 4096 != self.lookups / 4096 {
            for e in &mut self.exs { e.3 *= 0.5; }
        }
        EX_LOOKUPS[0].fetch_add(hits, Relaxed);
        EX_LOOKUPS[1].fetch_add(self.lookups - old - hits, Relaxed);

        // A broad prefill touches most of a layer. Stream its excess through
        // reusable slots instead of cycling the entire cache on every chunk.
        let evict = !prompt && std::env::var_os("STRATA_DS_NOEVICT").is_none();
        let lfu = evict && std::env::var_os("STRATA_DS_LFU").is_some();
        let mut cpu = (misses as f32 * share).round() as usize;
        for (mats, card) in weights.iter_mut().zip(&mut cards) {
            if mats.iter().all(|m| m.gpu.is_some()) { continue; }
            if cpu > 0 {
                cpu -= 1;
                *card = None;
                for m in mats { m.gpu = None; }
                continue;
            }
            let d = card.unwrap();
            for m in mats.iter_mut().filter(|m| m.gpu.is_none()) {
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
                if self.parts[d].be.htod(m.data, &dst, 0).is_err() { continue; }
                crate::weights::cold(m.data);
                self.parts[d].ts[(id & (1 << SHIFT) - 1) as usize].scale = m.scale;
                let key = m.data.as_ptr() as usize;
                self.ex.remove(&old);
                self.ex.insert(key, slot);
                self.exs[slot] = (id, key, self.now, 1.0);
                m.gpu = Some(id);
            }
        }
        (cards, misses)
    }
}
