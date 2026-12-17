//! Routed and shared feed-forward work for DeepSeek-V4.1.
use super::*;
use super::super::mat::dev;
use std::collections::BTreeMap;

impl<'a> DsModel<'a> {
    /// The MoE FFN of one token: `cur` its normed row, `logits` the router's on it.
    pub(super) fn ffn(&self, il: usize, token: u32, cur: &[f32], logits: &[f32]) -> Vec<f32> {
        let t0 = std::time::Instant::now();
        let cfg = &self.cfg;
        let l = &self.layers[il];
        self.tr("ffn_moe_logits", il as i32, &logits);
        let mut sel = route(logits, self.router_bias(il, token), cfg.n_used, cfg.weights_norm, cfg.weights_scale);
        // debug: force llama.cpp's expert ids (STRATA_DS_FORCE_TOPK=dir of i32 dumps, prompt tokens only) to separate routing flips from math errors
        if let Some(dir) = std::env::var_os("STRATA_DS_FORCE_TOPK") {
            let pos = self.toks.len().saturating_sub(1);
            if let Ok(b) = std::fs::read(std::path::Path::new(&dir).join(format!("ffn_moe_topk-{il}.f32"))) {
                if (pos + 1) * 24 <= b.len() {
                    let ids: Vec<usize> = (0..6).map(|k| u32::from_le_bytes(b[(pos * 6 + k) * 4..][..4].try_into().unwrap()) as usize).collect();
                    let p = |i: usize| { let l = logits[i]; (if l > 20.0 { l } else { l.exp().ln_1p() }).sqrt() };
                    let sum: f32 = ids.iter().map(|&i| p(i)).sum();
                    sel = ids.into_iter().map(|i| (i, p(i) / (sum + 1e-20) * cfg.weights_scale)).collect();
                }
            }
        }
        let ids: Vec<f32> = sel.iter().map(|s| s.0 as f32).collect();
        self.tr("ffn_moe_topk", il as i32, &ids);
        let n = cfg.n_embd;
        let mut out = vec![0f32; n];
        let lim = cfg.clamp_exp[il];
        let (mats, cards, n_miss, t1) = self.dispatch(il, sel.iter().map(|s| (s.0, 1)), 1);
        let mut on_gpu = BTreeMap::<usize, Vec<_>>::new();
        let mut on_cpu = Vec::new();
        let mut cpu_sel = Vec::new();
        for (([g, u, d], card), &(e, weight)) in mats.into_iter().zip(cards).zip(&sel) {
            let item = (g, u, d, weight);
            if let Some(device) = card { on_gpu.entry(device).or_default().push(item); }
            else { on_cpu.push(item); cpu_sel.push((e, weight)); }
        }
        let shared = self.shared_card(il).filter(|_| !self.trace);
        if let Some(device) = shared {
            on_gpu.entry(device).or_default().push((l.gsh, l.ush, l.dsh, 1.0));
        }
        let gpu_side = || {
            let t = std::time::Instant::now();
            let mut mix = vec![0f32; n];
            let results = dev::run_cards(&on_gpu, |card, group| {
                let col = |i: usize| group.iter().map(|x| [x.0, x.1, x.2][i]).collect::<Vec<_>>();
                card.swiglu_experts(&col(0), &col(1), &col(2), cur, 1, lim)
            });
            for (group, dy) in on_gpu.values().zip(results) {
                if let Some(dy) = dy {
                    for (x, row) in group.iter().zip(dy.chunks_exact(n)) {
                        for (m, &v) in mix.iter_mut().zip(row) { *m += x.3 * v; }
                    }
                } else {
                    let rows = crate::hy4::forward::run_experts(group, cur, lim, n);
                    for (m, v) in mix.iter_mut().zip(rows) { *m += v; }
                }
            }
            (mix, t.elapsed().as_secs_f32())
        };
        let decode_cpu = &self.decode_cpu;
        let cpu_side = || {
            let t = std::time::Instant::now();
            let out = if let Some(banks) = l.banks.filter(|_| !cpu_sel.is_empty()) {
                decode_cpu.lock().unwrap().run_banks(banks, cur, &cpu_sel).to_vec()
            } else { crate::hy4::forward::run_experts(&on_cpu, cur, lim, n) };
            (out, t.elapsed().as_secs_f32())
        };
        let ((a, tg), (b, tc)) = if on_cpu.is_empty() || on_gpu.is_empty() { (gpu_side(), cpu_side()) } else { rayon::join(gpu_side, cpu_side) };
        if n_miss > 0 { self.balance(false, tg, tc); }
        for j in 0..n { out[j] += a[j] + b[j]; }
        PROF[1].fetch_add(t1.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
        PROF[0].fetch_add((t1 - t0).as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
        if shared.is_some() { return out; }
        self.tr("ffn_moe_out", il as i32, &out);
        let ts = std::time::Instant::now();
        let fs = cfg.n_ff_exp * cfg.n_shared;
        let (mut g, mut u, mut d) = (vec![0f32; fs], vec![0f32; fs], vec![0f32; n]);
        l.gsh.matvec(cur, &mut g);
        l.ush.matvec(cur, &mut u);
        for j in 0..fs { g[j] = act(g[j], u[j], cfg.clamp_shexp[il]); }
        l.dsh.matvec(&g, &mut d);
        prof(4, ts);
        self.tr("ffn_shexp", il as i32, &d);
        for j in 0..n { out[j] += d[j]; }
        out
    }

    fn shared_card(&self, il: usize) -> Option<usize> {
        let l = &self.layers[il];
        if self.cfg.n_shared != 1 || self.cfg.clamp_exp[il] != self.cfg.clamp_shexp[il] { return None; }
        let d = dev::gpu_of(l.gsh.gpu?);
        [l.gsh, l.ush, l.dsh].iter().all(|m| !m.host_only() && m.gpu.map(dev::gpu_of) == Some(d)).then_some(d)
    }

    fn dispatch(&self, il: usize, routed: impl Iterator<Item = (usize, usize)>, nt: usize)
        -> (Vec<[Mat<'a>; 3]>, Vec<Option<usize>>, usize, std::time::Instant) {
        use rayon::prelude::*;
        let l = &self.layers[il];
        let prompt = nt > 1;
        let routed = routed.collect::<Vec<_>>();
        let mut mats = routed.iter().map(|&(e, _)| [l.gexps, l.uexps, l.dexps].map(|m| m.expert_host(e, self.cfg.n_expert))).collect::<Vec<_>>();
        // Snapshot the hit map once. Never hold the device or placement
        // lock while the kernel queues reads or while Rayon workers wait.
        let (resident, cold) = if !crate::weights::preloaded() && std::env::var_os("STRATA_DS_NOPREFETCH").is_none() {
            let work = {
                let dev = dev::get().map(|d| d.lock().unwrap());
                mats.iter().flatten().filter(|m| !dev.as_ref().is_some_and(|gpu| gpu.resident(m.data)))
                    .map(|m| m.data).collect::<Vec<_>>()
            };
            work.into_par_iter().map(|data| match pages::prefetch(data) {
                Some(true) => (1, 0), Some(false) => (0, 1), None => (0, 0),
            }).reduce(|| (0u64, 0u64), |a, b| (a.0 + b.0, a.1 + b.1))
        } else { (0, 0) };
        let start = std::time::Instant::now();
        let mut lookup = self.lookup.as_ref().map(|table| table.lock().unwrap());
        let target = lookup.as_mut().and_then(|table| table.observe(il, nt, &routed));
        let Some(gpu) = dev::get() else {
            let n = mats.len();
            return (mats, vec![None; n], 0, start);
        };
        let share = self.fixed_share.unwrap_or(self.cpu_share[prompt as usize].get());
        let mut gpu = gpu.lock().unwrap();
        gpu.traffic.ram_hits += resident;
        gpu.traffic.cold += cold;
        let card = gpu.preferred(l.gexps.data.as_ptr() as usize, self.card[il]);
        let reserve = self.small_cache.filter(|_| target.is_none()).map(|bytes| bytes / self.cfg.n_layer * (self.cfg.n_layer - il - 1));
        let (cards, missed) = gpu.ds_experts(&mut mats, card, share, prompt, reserve, target.as_deref());
        if let Some(table) = &mut lookup { table.note_slots(il, &routed, &mats); }
        (mats, cards, missed, start)
    }

    // Prefill and decode have different CPU/GPU break-even points. A large
    // prompt must not determine how the first few decode tokens are split.
    fn balance(&self, prompt: bool, tg: f32, tc: f32) {
        if self.fixed_share.is_none() && tg + tc > 0.0 {
            let share = &self.cpu_share[prompt as usize];
            share.set((share.get() + 0.1 * (tg - tc) / (tg + tc)).clamp(0.0, 1.0));
        }
    }

    /// Group prompt activations by expert and resident experts by card.
    /// Each card returns a weighted partial sum for the whole prompt.
    pub(super) fn ffn_batch(&self, il: usize, tokens: &[u32], curs: &[Vec<f32>], logits: &[f32]) -> Vec<f32> {
        use rayon::prelude::*;
        let t0 = std::time::Instant::now();
        let cfg = &self.cfg;
        let l = &self.layers[il];
        let (nt, ne, n, lim) = (curs.len(), cfg.n_expert, cfg.n_embd, cfg.clamp_exp[il]);
        let xs = curs.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let shared = self.shared_card(il);
        let k = cfg.n_used + usize::from(shared.is_some());
        let mut by_e = vec![vec![]; ne + 1];
        for (t, lg) in logits.chunks_exact(ne).enumerate() {
            let sel = route(lg, self.router_bias(il, tokens[t]), cfg.n_used, cfg.weights_norm, cfg.weights_scale);
            for (slot, (e, w)) in sel.into_iter().enumerate() { by_e[e].push((t, slot, w)); }
        }
        let mut ids = (0..ne).filter(|&e| !by_e[e].is_empty()).collect::<Vec<_>>();
        if self.small_cache.is_some() {
            ids.sort_unstable_by_key(|&e| (std::cmp::Reverse(by_e[e].len()), e));
        }
        let (mats, cards, n_miss, t1) = self.dispatch(il, ids.iter().map(|&e| (e, by_e[e].len())), nt);
        let mut on_gpu = BTreeMap::<usize, Vec<_>>::new();
        let mut on_cpu = Vec::new();
        for ((e, m), card) in ids.into_iter().zip(mats).zip(cards) {
            if let Some(device) = card { on_gpu.entry(device).or_default().push((e, m)); }
            else { on_cpu.push((e, m)); }
        }
        if let Some(device) = shared {
            on_gpu.entry(device).or_default().push((ne, [l.gsh, l.ush, l.dsh]));
            by_e[ne] = (0..nt).map(|t| (t, k - 1, 1.0)).collect();
        }
        let expert = |(e, [g, u, d]): &(usize, [Mat; 3])| {
            let rows = by_e[*e].iter().map(|&(t, _, _)| xs[t]).collect::<Vec<_>>();
            (*e, swiglu_rows(g, u, d, &rows, lim))
        };
        let gpu = || {
            let t = std::time::Instant::now();
            let mut out = Vec::new();
            let mut sum: Option<Vec<f32>> = None;
            let x = if on_gpu.is_empty() { vec![] } else { xs.concat() };
            let results = dev::run_cards(&on_gpu, |card, group| {
                let col = |i: usize| group.iter().map(|g| g.1[i]).collect::<Vec<_>>();
                let pairs = group.iter().map(|(e, _)| by_e[*e].clone()).collect::<Vec<_>>();
                card.swiglu_chunk(&col(0), &col(1), &col(2), &pairs, &x, k, lim)
            });
            for (group, dy) in on_gpu.values().zip(results) {
                if let Some(dy) = dy {
                    if let Some(s) = &mut sum { for (o, v) in s.iter_mut().zip(dy) { *o += v; } }
                    else { sum = Some(dy); }
                } else {
                    out.extend(group.iter().map(expert));
                }
            }
            (out, sum, t.elapsed().as_secs_f32())
        };
        let prefill_cpu = &self.prefill_cpu;
        let cpu = || {
            let t = std::time::Instant::now();
            let out = if let Some(banks) = l.banks.filter(|_| !on_cpu.is_empty()) {
                let pairs = on_cpu.iter().flat_map(|&(e, _)| by_e[e].iter().map(move |&(t, _, w)| (t, e, w))).collect::<Vec<_>>();
                prefill_cpu.lock().unwrap().grouped_banks(banks, curs, &pairs)
            } else { on_cpu.par_iter().map(expert).collect::<Vec<_>>() };
            (out, t.elapsed().as_secs_f32())
        };
        let ((a, gsum, tg), (b, tc)) = if on_cpu.is_empty() || on_gpu.is_empty() { (gpu(), cpu()) } else { rayon::join(gpu, cpu) };
        if n_miss > 0 { self.balance(true, tg, tc); }
        let mut out = gsum.unwrap_or_else(|| vec![0f32; nt * n]);
        if !a.is_empty() || !b.is_empty() {
            // Sum host contributions in the router's order, independent of
            // the iteration order of experts and Rayon workers.
            let mut ds = vec![(&[][..], 0.0f32); nt * k];
            for (e, dy) in a.iter().chain(&b) {
                for (&(t, slot, w), d) in by_e[*e].iter().zip(dy.chunks_exact(n)) { ds[t * k + slot] = (d, w); }
            }
            out.par_chunks_exact_mut(n).zip(ds.par_chunks_exact(k)).for_each(|(o, pairs)| {
                for &(row, weight) in pairs {
                    for (v, &x) in o.iter_mut().zip(row) { *v += weight * x; }
                }
            });
        }
        prof(1, t1);
        PROF[0].fetch_add((t1 - t0).as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
        if shared.is_none() {
            let ts = std::time::Instant::now();
            let d = swiglu_rows(&l.gsh, &l.ush, &l.dsh, &xs, cfg.clamp_shexp[il]);
            for (o, v) in out.iter_mut().zip(d) { *o += v; }
            prof(4, ts);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{cpu_moe::{DecodeExpertScratch, ExpertBanks, MultiExpertScratch}, quant::GgmlType, weights::Tensor};

    #[test]
    fn fused_routed_experts_keep_cpu_bits_and_token_order() {
        let (width, ff, count) = (256usize, 512usize, 4usize);
        let mut seed = 25u32;
        let mut data = |ty: GgmlType, rows: usize, cols: usize| {
            let mut out: Vec<_> = (0..count * rows * ty.row_bytes(cols as u64)).map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 24) as u8
            }).collect();
            for b in out.chunks_exact_mut(ty.block_bytes()) {
                if ty == GgmlType::IQ1M {
                    b[49] &= 15;
                    b[51] &= 15;
                    b[53] = b[53] & 15 | 0x80;
                    b[55] = b[55] & 15 | 0x30;
                } else { b[..2].copy_from_slice(&0x2400u16.to_le_bytes()); }
            }
            out
        };
        let xs: Vec<Vec<_>> = (0..6).map(|i| (0..width).map(|j| ((17 * i + 13 * j) % 97) as f32 * 0.03 - 1.0).collect()).collect();
        let pairs = [(5, 2, 0.4), (0, 0, 1.0), (1, 2, 0.1), (2, 3, 0.3), (0, 2, 0.8), (2, 2, 0.1), (1, 3, 0.6)];
        let mut decode = DecodeExpertScratch::new();
        let mut prefill = MultiExpertScratch::new();
        for (threads, gty, dty, clamp) in [
            (1, GgmlType::Q8_0, GgmlType::Q8_0, 0.0),
            (3, GgmlType::IQ1M, GgmlType::IQ2XXS, 0.7),
            (4, GgmlType::IQ2XS, GgmlType::IQ1M, 2.0),
        ] {
            let (g, u, d) = (data(gty, ff, width), data(gty, ff, width), data(dty, width, ff));
            let ts = [
                Tensor { ty: gty, rows: count * ff, cols: width, data: &g, scale: -0.5 },
                Tensor { ty: gty, rows: count * ff, cols: width, data: &u, scale: 1.25 },
                Tensor { ty: dty, rows: count * width, cols: ff, data: &d, scale: 0.75 },
            ];
            let Some(banks) = ExpertBanks::checked(ts, count, clamp) else {
                if crate::cpu_moe::int_dot(gty).is_none() || crate::cpu_moe::int_dot(dty).is_none() { continue; }
                panic!("unexpected rejection of {gty:?}/{dty:?}");
            };
            assert!(ExpertBanks::checked(ts, count - 1, clamp).is_none());
            let expert = |e| ts.map(|t| {
                let t = t.expert(e, count);
                Mat { ty: t.ty, rows: t.rows, cols: t.cols, data: t.data, cpu: true, gpu: None, scale: t.scale }
            });
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            pool.install(|| {
                for sel in [&[(2, 0.4), (0, 0.5), (3, 0.1)][..], &[(1, 0.2)], &[]] {
                    let jobs = sel.iter().map(|&(e, w)| { let [g, u, d] = expert(e); (g, u, d, w) }).collect::<Vec<_>>();
                    let want = crate::hy4::forward::run_experts(&jobs, &xs[0], clamp, width);
                    let got = decode.run_banks(banks, &xs[0], sel);
                    assert_eq!(got, want, "decode {gty:?}/{dty:?}");
                }
                let out = prefill.grouped_banks(banks, &xs, &pairs);
                assert_eq!(out.len(), 3);
                for (e, got) in out {
                    let [g, u, d] = expert(e);
                    let rows = pairs.iter().filter(|p| p.1 == e).map(|p| &xs[p.0][..]).collect::<Vec<_>>();
                    let want = swiglu_rows(&g, &u, &d, &rows, clamp);
                    assert_eq!(got, want, "prefill {gty:?}/{dty:?} expert {e}");
                }
            });
        }
    }
}
