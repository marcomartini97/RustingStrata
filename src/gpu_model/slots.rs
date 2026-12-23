//! Admission, suspension and decode scheduling for all architectures running on GpuModel.
use super::{GpuModel, KvNoRoom, step_rows_max};
use crate::engine::{Ask, Next};
use anyhow::Result;

/// A sequence whose K/V waits in RAM for VRAM, and when it was admitted.
struct Parked { slot: usize, since: u64, kv: Vec<Vec<u8>> }

pub(crate) struct Slots<'a> { pub(crate) g: Box<GpuModel<'a>>, parked: Vec<Parked>, busy: Vec<Option<u64>>, clock: u64 }

impl<'a> Slots<'a> {
    pub(crate) fn new(g: Box<GpuModel<'a>>) -> Self { let n = g.slots(); Slots { g, parked: vec![], busy: vec![None; n], clock: 0 } }

    /// Free VRAM for `slot`: the K/V of an idle slot, else of the request that came last, which waits in RAM.
    pub(crate) fn make_room(&mut self, slot: usize) -> Result<bool> {
        for s in 0..self.busy.len() { if s != slot && self.busy[s].is_none() && self.g.release_idle_kv(s)? { return Ok(true); } }
        let used: usize = self.parked.iter().flat_map(|p| &p.kv).map(Vec::len).sum();
        let limit = self.g.cache_ram.saturating_sub(used);
        let mut others: Vec<(u64, usize)> = self.busy.iter().enumerate()
            .filter(|&(s, _)| s != slot && !self.parked.iter().any(|p| p.slot == s)).filter_map(|(s, b)| Some(((*b)?, s))).collect();
        others.sort_unstable_by(|a, b| b.cmp(a));
        for (since, s) in others {
            // A prompt that is being read keeps its K/V: only a reply can wait between two tokens.
            if since & 1 == 0 || limit == 0 { continue; }
            if let Some(kv) = self.g.suspend_kv(s, limit)? {
                crate::say!("parallel: suspended slot {s} to RAM for slot {slot}");
                self.parked.push(Parked { slot: s, since, kv });
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Takes the oldest waiting sequence of `slots` back when nothing else runs.
    fn unpark(&mut self, slots: &[usize]) -> Result<()> {
        if slots.iter().any(|s| !self.parked.iter().any(|p| p.slot == *s)) { return Ok(()); }
        let Some(i) = (0..self.parked.len()).min_by_key(|&i| self.parked[i].since) else { return Ok(()) };
        let p = self.parked.remove(i);
        for s in 0..self.busy.len() { if self.busy[s].is_none() { self.g.release_idle_kv(s)?; } }
        self.g.resume_kv(p.slot, &p.kv)?;
        crate::say!("parallel: resumed slot {} from RAM", p.slot);
        Ok(())
    }

    /// Slot `s` starts a prompt, a reply (odd times) or nothing.
    pub(crate) fn set_busy(&mut self, s: usize, reply: Option<bool>) {
        self.clock += 2;
        self.busy[s] = reply.map(|r| match self.busy[s] { Some(t) if r => t | 1, _ => self.clock | r as u64 });
        if reply.is_none() { self.parked.retain(|p| p.slot != s); }
    }

    pub(crate) fn step(&mut self, slots: &[usize], asks: &[Ask]) -> Result<Vec<Next>> {
        self.unpark(slots)?;
        let mut out: Vec<Next> = slots.iter().map(|_| Next::Wait).collect();
        for (i, &s) in slots.iter().enumerate() {
            if self.g.slot_shifted(s) || self.parked.iter().any(|p| p.slot == s) { continue; }
            while let Err(e) = self.g.kv_step(s) {
                if !e.is::<KvNoRoom>() || !self.make_room(s)? { out[i] = Next::Failed(e); break; }
            }
        }
        let ready: Vec<usize> = (0..slots.len()).filter(|&i| matches!(out[i], Next::Wait) && !self.parked.iter().any(|p| p.slot == slots[i])).collect();
        // An image prompt's positions are offset from its rows, which the shared forwards do not know.
        let (lone, rows): (Vec<usize>, Vec<usize>) = ready.into_iter().partition(|&i| self.g.serial_decode_only() || self.g.slot_shifted(slots[i]));
        for i in lone {
            self.g.use_slot(slots[i]);
            out[i] = Next::Logits(self.g.step(asks[i].id)?);
        }
        // From some row count on the GEMM forward of the prefill is faster than the decode step's. With experts 16:
        // below it the step whose missed experts the CPU runs beside the GPU was faster (Qwen3.6-35B-A3B, RTX 3060).
        // Dense 4 (Qwen3-4B: 15.9 ms against 17.0), and from 5 rows on the other needs two forwards.
        let big = self.g.batch_cap() > 0 && rows.len() >= if self.g.is_moe() { 16 } else { 4 };
        for c in rows.chunks(if big { self.g.batch_cap() } else { step_rows_max() }) {
            // The forwards read the current slot's RoPE offset, which is 0 for these.
            self.g.use_slot(slots[c[0]]);
            let ask: Vec<_> = c.iter().map(|&i| (slots[i], asks[i].id, !asks[i].greedy)).collect();
            let got = if big { self.g.step_batch(&ask)? } else { self.g.step_rows(&ask)? };
            for (&i, (t, l)) in c.iter().zip(got) { out[i] = if asks[i].greedy { Next::Token(t) } else { Next::Logits(l) }; }
        }
        Ok(out)
    }
}
