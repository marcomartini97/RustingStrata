//! Two-level sparse indexing. KV owners project each new compressed latent
//! once. Index sources rescore those keys and publish a list for all layers
//! until the next index source. Only lists for the current chunk are live.
use super::*;
use rayon::prelude::*;

pub(super) struct Query<'a> {
    pub q: Mat<'a>,
    pub weights: Mat<'a>,
}

#[derive(Default)]
pub(super) struct Index {
    /// Before the first sparse query there is no need for a key projection.
    /// Keep these latents *before* rotating them for the attention cache.
    pub pending: Vec<f32>,
    keys: Vec<f32>,
    sent: usize,
    picks: Vec<Picks>,
}

#[derive(Default)]
struct Picks {
    /// Empty means all visible rows. Each nonempty list is in position order.
    ids: Vec<u32>,
    blocks: Vec<u32>,
}

#[derive(Default)]
struct Scratch {
    scores: Vec<(u32, f32)>,
    blocks: Vec<(u32, f32)>,
    dots: Vec<f32>,
}

fn select(scored: &mut [(u32, f32)], k: usize, ids: &mut Vec<u32>) {
    ids.clear();
    if scored.len() > k {
        // Reproducible at the cutoff, even for an all-zero ReLU result.
        scored.select_nth_unstable_by(k, |a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        ids.extend(scored[..k].iter().map(|x| x.0));
        ids.sort_unstable();
    } else {
        ids.extend(scored.iter().map(|x| x.0));
    }
}

impl Scratch {
    fn choose(&mut self, out: &mut Picks, k: usize, candidates: Option<(usize, usize)>) {
        out.blocks.clear();
        if let Some((width, keep)) = candidates && self.scores.len().div_ceil(width) > keep {
            self.blocks.clear();
            self.blocks.extend(self.scores.chunks(width).enumerate().map(|(i, block)| {
                (i as u32, block.iter().map(|x| x.1).fold(f32::NEG_INFINITY, f32::max))
            }));
            // The newest block may contain only one key. Always keep it.
            self.blocks.last_mut().unwrap().1 = f32::INFINITY;
            select(&mut self.blocks, keep, &mut out.blocks);
        }
        // The source itself selects rows from its entire history.
        select(&mut self.scores, k, &mut out.ids);
    }

    /// CPU fallback. Score contiguous runs, including only eligible blocks
    /// on the second level. Tile the head products to stay in cache.
    fn score(&mut self, from: usize, end: usize, hd: usize, keys: &[f32], q: &[f32], w: &[f32]) {
        let nh = w.len();
        for start in (from..end).step_by(128) {
            let count = (end - start).min(128);
            self.dots.resize(nh * count, 0.0);
            crate::weights::sgemm_nt(q, &keys[start * hd..], &mut self.dots, nh, count, hd, count, 1.0);
            let at = self.scores.len();
            self.scores.extend((start..start + count).map(|id| (id as u32, 0.0)));
            for (head, &weight) in self.dots.chunks_exact(count).zip(w) {
                for (s, &dot) in self.scores[at..].iter_mut().zip(head) {
                    s.1 += dot.max(0.0) * weight;
                }
            }
        }
    }
}

impl Index {
    pub(super) fn key(&self) -> usize { self as *const Index as usize }

    /// The projected keys so far: a sequence that went on only appends to them.
    pub(super) fn projected(&self) -> usize { self.keys.len() }

    /// Back to `projected` keys and the unprojected latents of that point. The
    /// device copy of those keys is still valid; later rows are sent again.
    pub(super) fn rewind(&mut self, projected: usize, pending: &[f32], hd: usize) {
        self.keys.truncate(projected);
        self.sent = self.sent.min(projected / hd);
        self.pending.clear();
        self.pending.extend_from_slice(pending);
    }

    /// None means the unpruned causal prefix.
    pub(super) fn selected(&self, t: usize) -> Option<&[u32]> {
        let ids = &self.picks.get(t)?.ids;
        (!ids.is_empty()).then_some(ids)
    }
}

impl DsModel<'_> {
    pub(super) fn index(&mut self, il: usize, p0: usize, ratio: usize, x: &[Vec<f32>], qr: &[f32], angles: &[f32]) {
        let cfg = &self.cfg;
        let l = &self.layers[il];
        let Some(query) = &l.index else { return };
        let (nt, nh, hd) = (x.len(), cfg.idx_n_head, cfg.idx_head_dim);
        let src = cfg.kv_src[il] as usize;
        let owner = cfg.cand_src == il as i32;
        let parent = usize::try_from(cfg.cand_src).ok().filter(|&p| il > p);
        let limit = if owner || parent.is_some() {
            cfg.idx_top_k.min(cfg.cand_block.saturating_mul(cfg.cand_top_blocks))
        } else { cfg.idx_top_k };
        let first = limit.saturating_mul(ratio).saturating_add(ratio - 1).saturating_sub(p0);
        if first >= nt {
            self.cache[il].index.picks.clear();
            return;
        }
        let count = nt - first;
        let ix = &mut self.cache[src].index;
        let n_new = ix.pending.len() / cfg.head_dim;
        let mut jobs = vec![(query.q, count), (query.weights, count)];
        let mut input = Vec::with_capacity(count * (cfg.q_lora + cfg.n_embd) + ix.pending.len());
        input.extend_from_slice(&qr[first * cfg.q_lora..]);
        for row in &x[first..] { input.extend_from_slice(row); }
        if n_new > 0 {
            jobs.push((l.comp.as_ref().unwrap().index_k, n_new));
            input.append(&mut ix.pending);
        }
        let mut y = matvec_rows_many(&jobs, &input);
        let (q, rest) = y.split_at_mut(count * nh * hd);
        let (weights, k) = rest.split_at_mut(count * nh);
        let cs = |t: usize| &angles[t * cfg.n_rot..(t + 1) * cfg.n_rot];
        if n_new > 0 {
            let norm = &l.comp.as_ref().unwrap().index_norm;
            let old = ix.keys.len();
            ix.keys.resize(old + n_new * hd, 0.0);
            for (i, (pre, row)) in k.chunks_exact(hd).zip(ix.keys[old..].chunks_exact_mut(hd)).enumerate() {
                rms_norm_w(pre, norm, cfg.eps, row);
                let pos = (old / hd + i) * ratio;
                if pos < p0 { l.rope.apply(row, pos, false); }
                else { l.rope.apply_row(row, cs(pos - p0), false); }
            }
        }
        for (i, head) in q.chunks_exact_mut(hd).enumerate() {
            l.rope.apply_row(head, cs(first + i / nh), false);
        }
        let scale = ((nh * hd) as f32).sqrt().recip();
        for w in &mut *weights { *w *= scale; }
        let nk = ix.keys.len() / hd;
        debug_assert_eq!(nk, (p0 + nt) / ratio);
        let mut picks = std::mem::take(&mut self.cache[il].index.picks);
        picks.resize_with(nt, Picks::default);
        for p in &mut picks[..first] { p.ids.clear(); p.blocks.clear(); }
        let key = self.cache[src].index.key();
        let top = cfg.idx_top_k;
        let host_select = std::env::var_os("STRATA_DS_CPU_TOPK").is_some();
        // Bound the score buffer at 16 MiB per tile regardless of context.
        let tile = ((16 << 20) / size_of::<f32>() / nk).max(1);
        for (it, out) in picks[first..].chunks_mut(tile).enumerate() {
            let off = it * tile;
            let start = p0 + first + off;
            let qs = &q[off * nh * hd..(off + out.len()) * nh * hd];
            let ws = &weights[off * nh..(off + out.len()) * nh];
            let gpu = if self.gkv.is_empty() || hd != 128 { None } else {
                let (width, keep) = (cfg.cand_block.max(1), cfg.cand_top_blocks);
                let limit = width.saturating_mul(keep);
                let prune = (owner || parent.is_some()) && (start + out.len()) / ratio > limit;
                let mut blocks = Vec::new();
                if let Some(p) = parent.filter(|_| prune) {
                    blocks.reserve(out.len() * keep);
                    for row in &self.cache[p].index.picks[first + off..][..out.len()] {
                        if row.blocks.is_empty() { blocks.extend(0..keep as u32); }
                        else { blocks.extend_from_slice(&row.blocks); }
                    }
                }
                let ix = &mut self.cache[src].index;
                let (picked, scores) = {
                    let _guard = (Arc::strong_count(&self.expert_guard) > 1).then(|| self.expert_guard.lock().unwrap());
                    let dev = super::super::mat::dev::get().unwrap();
                    let mut dev = dev.lock().unwrap();
                    let picked = if host_select || top > (start + 1) / ratio { None } else {
                        dev.idx_topk_on(self.card[src], key, ix.sent, &ix.keys, qs, ws, nh, hd, start, ratio, top,
                            width, if prune { keep } else { 0 }, &blocks)
                    };
                    let scores = if picked.is_some() { None } else {
                        dev.idx_score_on(self.card[src], key, ix.sent, &ix.keys, qs, ws, nh, hd, start, ratio)
                    };
                    (picked, scores)
                };
                if let Some(ids) = picked {
                    ix.sent = nk;
                    let (rows, selected) = ids.split_at(top * out.len());
                    for (i, pick) in out.iter_mut().enumerate() {
                        pick.ids.clear();
                        pick.ids.extend_from_slice(&rows[i * top..][..top]);
                        pick.blocks.clear();
                        if owner && (start + i + 1) / ratio > limit {
                            pick.blocks.extend_from_slice(&selected[i * keep..][..keep]);
                        }
                    }
                    continue;
                }
                if scores.is_some() { ix.sent = nk; }
                scores
            };
            let keys = &self.cache[src].index.keys;
            let candidates = parent.map(|p| &self.cache[p].index.picks);
            out.par_iter_mut().enumerate().for_each_init(Scratch::default, |scratch, (i, pick)| {
                let visible = (start + i + 1) / ratio;
                let blocks = candidates.map_or(&[][..], |v| v[first + off + i].blocks.as_slice());
                scratch.scores.clear();
                let mut run = |a: usize, b: usize| {
                    if let Some(scores) = &gpu {
                        let row = &scores[i * nk..];
                        scratch.scores.extend((a..b).map(|j| (j as u32, row[j])));
                    } else {
                        scratch.score(a, b, hd, keys, &qs[i * nh * hd..][..nh * hd], &ws[i * nh..][..nh]);
                    }
                };
                if blocks.is_empty() { run(0, visible); } else {
                    for &block in blocks {
                        let a = block as usize * cfg.cand_block;
                        run(a, (a + cfg.cand_block).min(visible));
                    }
                }
                scratch.choose(pick, cfg.idx_top_k, owner.then_some((cfg.cand_block, cfg.cand_top_blocks)));
            });
        }
        self.cache[il].index.picks = picks;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_maxima_pin_the_newest_but_do_not_limit_the_source() {
        let mut scratch = Scratch::default();
        let mut pick = Picks::default();
        scratch.scores = [6.0, 7.0, 0.1, 8.0, 4.0, 4.0, -3.0].into_iter()
            .enumerate().map(|(i, v)| (i as u32, v)).collect();
        scratch.choose(&mut pick, 3, Some((2, 2)));
        assert_eq!(pick.blocks, [1, 3]);
        assert_eq!(pick.ids, [0, 1, 3]);
        scratch.scores = (0..5).map(|i| (i, 0.0)).collect();
        scratch.choose(&mut pick, 3, Some((2, 2)));
        assert_eq!(pick.blocks, [0, 2]);
        assert_eq!(pick.ids, [0, 1, 2]);
        scratch.scores = (0..4).map(|i| (i, -(i as f32))).collect();
        scratch.choose(&mut pick, 3, Some((2, 2)));
        assert!(pick.blocks.is_empty());
    }

    #[test]
    fn tiled_cpu_scores_match_scalar_relu_with_signed_weights() {
        let (nh, hd, nk) = (32, 128, 261);
        let mut seed = 37u32;
        let mut data = |n| (0..n).map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / 16777216.0 - 0.5
        }).collect::<Vec<_>>();
        let (keys, q, w) = (data(nk * hd), data(nh * hd), data(nh));
        let mut s = Scratch::default();
        s.score(0, 7, hd, &keys, &q, &w);
        s.score(16, nk, hd, &keys, &q, &w);
        assert_eq!(s.scores.len(), nk - 9);
        for (&(id, score), j) in s.scores.iter().zip((0..7).chain(16..nk)) {
            let k = &keys[j * hd..][..hd];
            let want: f64 = q.chunks_exact(hd).zip(&w).map(|(query, weight)| {
                let d: f64 = query.iter().zip(k).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
                d.max(0.0) * f64::from(*weight)
            }).sum();
            assert_eq!(j, id as usize);
            assert!((want - f64::from(score)).abs() < 1e-5);
        }
    }
}
