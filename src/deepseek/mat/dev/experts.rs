//! One device's expert work. A layer can use several independent devices
//! at once, each with its own immutable weights and reusable workspaces.
use super::*;

impl Part {
    fn local(&self, id: u32) -> Option<&GpuTensor> {
        if gpu_of(id) != self.index { return None; }
        self.ts.get((id & ((1 << SHIFT) - 1)) as usize)
    }

    fn staging(&self, bytes: usize) -> Option<Buf> {
        if self.stage.len() >= bytes { return Some(self.stage.clone()); }
        let mut b = self.slots.lock().unwrap();
        if b.len() < bytes {
            let size = bytes.next_multiple_of(1 << 20);
            *b = self.be.alloc(size).ok()?;
        }
        Some(b.clone())
    }

    pub(crate) fn tensors(&self, sides: &[&[Mat]], reuse: bool) -> Option<(Buf, Vec<GpuTensor>)> {
        let (b, ptrs) = self.weights(sides, reuse)?;
        let ts = sides.iter().flat_map(|s| s.iter()).zip(ptrs).map(|(m, a)| GpuTensor::new(m.ty, m.rows, m.cols, Buf::new(a, m.data.len(), ())).with_scale(m.scale)).collect();
        Some((b, ts))
    }
    /// The device addresses of the matrices of `sides`, in order. The staged ones are copied into one buffer (the
    /// first value; the caller keeps it until the results are read): one allocation for the chunk, because an
    /// allocation a matrix costs Vulkan over a millisecond each.
    pub(crate) fn weights(&self, sides: &[&[Mat]], reuse: bool) -> Option<(Buf, Vec<u64>)> {
        let pad = |m: &Mat| m.data.len().next_multiple_of(64);
        let all = || sides.iter().flat_map(|s| s.iter());
        let n: usize = all().filter(|m| m.gpu == Some(STAGED)).map(pad).sum();
        let b = if n == 0 { Buf::new(0, 0, ()) } else if reuse { self.staging(n)? } else { self.be.alloc(n).ok()? };
        let mut off = 0;
        let ptrs = all().map(|m| Some(match m.gpu? {
            STAGED => { self.be.htod(m.data, &b, off).ok()?; off += pad(m); b.addr() + (off - pad(m)) as u64 }
            t => self.local(t)?.ptr,
        })).collect::<Option<Vec<_>>>()?;
        Some((b, ptrs))
    }
    pub(crate) fn swiglu_experts(&self, gs: &[Mat], us: &[Mat], downs: &[Mat], x: &[f32], nt: usize, lim: f32) -> Option<Vec<f32>> {
        self.swiglu_short(gs, us, downs, x, nt, lim, None)
    }

    /// The GEMVN kernels handle up to four prompt rows without rounding a
    /// small final batch to a full GEMM tile. With routing, return only the
    /// weighted sum of the experts selected for each token.
    fn swiglu_short(&self, gs: &[Mat], us: &[Mat], downs: &[Mat], x: &[f32], nt: usize, lim: f32,
                    combine: Option<(usize, &[Vec<(usize, usize, f32)>])>) -> Option<Vec<f32>> {
        if gs.is_empty() || !(1..=4).contains(&nt) || gs.len() != us.len() || gs.len() != downs.len() { return None; }
        if gs.iter().chain(us).chain(downs).any(|m| m.gpu != Some(STAGED) && m.gpu.map(gpu_of) != Some(self.index)) { return None; }
        let (p, ne, nf, nl) = (self, gs.len(), downs[0].cols, downs[0].rows);
        if x.len() > p.x.len() / 4 || ne * nt * (2 * nf + nl) > p.y.len() / 4 - IDS { return None; }
        p.be.put(x, &p.x, 0).ok()?;
        let ((owned, ts), at) = (self.tensors(&[gs, us, downs], true)?, |i: usize| p.y.addr() + (4 * i) as u64);
        let mv = |w: &GpuTensor, x: u64, xs: usize, y: u64, ys: usize| if nt == 1 { p.be.gemv(w, x, y) } else { p.be.gemvn(w, x, xs, y, ys, nt) };
        let (cols, gu) = (gs[0].cols, ne * nt * nf);
        let refs: Vec<&GpuTensor> = ts.iter().collect();
        if nt > 1 || self.gemv_many(&refs[..2 * ne], p.x.addr(), 0, 2 * ne, at(0)).is_none() {
            for i in 0..ne {
                mv(&ts[i], p.x.addr(), cols, at(i * nt * nf), nf).ok()?;
                mv(&ts[ne + i], p.x.addr(), cols, at(gu + i * nt * nf), nf).ok()?;
            }
        }
        if lim > 1e-6 { p.be.swiglu_clamp(at(0), at(gu), gu, lim).ok()?; }
        else { p.be.swiglu(at(0), at(gu), gu).ok()?; }
        if nt > 1 || self.gemv_many(&refs[2 * ne..], at(0), nf, 1, at(2 * gu)).is_none() {
            for i in 0..ne { mv(&ts[2 * ne + i], at(i * nt * nf), nf, at(2 * gu + i * nt * nl), nl).ok()?; }
        }
        let y = if let Some((k, pairs)) = combine {
            let at_out = nt * nl;
            if at_out + 2 * nt * k > p.x.len() / 4 { return None; }
            let mut routing = vec![0u32; 2 * nt * k];
            for (e, rows) in pairs.iter().enumerate() {
                for &(t, slot, weight) in rows {
                    routing[t * k + slot] = weight.to_bits();
                    routing[nt * k + t * k + slot] = (e * nt + t) as u32;
                }
            }
            p.be.put(&routing, &p.x, at_out).ok()?;
            p.be.memset(&Buf::new(p.x.addr(), 4 * at_out, ())).ok()?;
            let weights = p.x.addr() + (4 * at_out) as u64;
            p.be.moe_combine_seq(p.x.addr(), at(2 * gu), weights, weights + (4 * nt * k) as u64, k, 0, 0, nl, nt).ok()?;
            trip();
            p.be.get(&p.x, 0, at_out).ok()?
        } else {
            trip();
            p.be.get(&p.y, 2 * gu, ne * nt * nl).ok()?
        };
        drop(owned);
        Some(y)
    }
    /// `Backend::moe_gemv` over matrices of one shape wherever they sit: y + j * rows = W_j x[j / xg] (rows `xs`
    /// apart) for each W_j of `ws`, in one launch in place of one a matrix. The ids go to the last `IDS` words of
    /// `p.y`. None (the caller runs its loop) off CUDA, on mixed shapes, scaled weights or offsets past i32.
    /// ponytail: CUDA only; the Vulkan moe_gemv's id * stride may not be 64-bit, check before enabling it there.
    pub(super) fn gemv_many(&self, ws: &[&GpuTensor], x: u64, xs: usize, xg: usize, y: u64) -> Option<()> {
        let p = self;
        let w0 = ws.first()?;
        if p.be.name() != "cuda" || ws.len() > IDS || ws.iter().any(|w| w.ty != w0.ty || w.rows != w0.rows || w.cols != w0.cols || w.scale != 1.0) { return None; }
        let base = ws.iter().map(|w| w.ptr).min()?;
        let gcd = |mut a: u64, mut b: u64| { while b != 0 { (a, b) = (b, a % b); } a };
        let g = ws.iter().fold(0, |g, w| gcd(g, w.ptr - base)).max(1);
        let ids = ws.iter().map(|w| i32::try_from((w.ptr - base) / g).ok()).collect::<Option<Vec<_>>>()?;
        let at = p.y.len() / 4 - IDS;
        p.be.put(&ids, &p.y, at).ok()?;
        p.be.moe_gemv(w0.ty, w0.rows, w0.cols, base, g as usize, p.y.addr() + 4 * at as u64, ws.len(), x, xs, xg, y, None, 0).ok()
    }
    pub(crate) fn swiglu_chunk(&self, gates: &[Mat], ups: &[Mat], downs: &[Mat], pairs: &[Vec<(usize, usize, f32)>], x: &[f32], k: usize, lim: f32) -> Option<Vec<f32>> {
        use crate::backend::GEMM_BM;
        if gates.is_empty() || [ups.len(), downs.len(), pairs.len()].iter().any(|&n| n != gates.len()) { return None; }
        if gates.iter().chain(ups).chain(downs).any(|m| (m.gpu != Some(STAGED) && m.gpu.map(gpu_of) != Some(self.index)) || m.scale != 1.0) { return None; }
        let (p, nf, nl) = (self, downs[0].cols, downs[0].rows);
        let (nt, np) = (x.len() / gates[0].cols, pairs.iter().map(|v| v.len()).sum::<usize>());
        // GEMM tiles [weights, first pair | pairs << 32] of the gates, the ups, the downs.
        let (mut tiles, mut xrow) = (vec![], vec![]);
        let (mut wts, mut inv) = (vec![0f32; nt * k], vec![0i32; nt * k]);
        let sides = [gates, ups, downs];
        let shape = |m: &Mat| (m.rows, m.cols);
        if gates.iter().chain(ups).any(|m| shape(m) != (nf, nl)) || downs.iter().any(|m| shape(m) != (nl, nf)) { return None; }
        if nt <= 4 {
            return self.swiglu_short(gates, ups, downs, x, nt, lim, Some((k, pairs)));
        }
        // Experts with a staged matrix stream through three VRAM slots (on CUDA, where the copies overlap the
        // GEMMs): the resident experts first, then groups that fit a slot. Elsewhere `weights` copies them all.
        let staged = |i: usize| sides.iter().map(|s| if s[i].gpu == Some(STAGED) { s[i].data.len().next_multiple_of(256) } else { 0 }).sum::<usize>();
        let largest = (0..gates.len()).map(staged).max()?;
        let total = (0..gates.len()).map(staged).sum::<usize>();
        let mut slot = total.div_ceil(3).next_multiple_of(1 << 20).max(largest).min(SLOT);
        // Small batches fit in the per-device staging area. For larger
        // ones overlap copies with GEMMs and shrink slots on a tight card.
        let slots = if p.be.beside_overlaps() && total > p.stage.len() && largest <= SLOT {
            loop {
                if let Some(b) = p.staging(3 * slot) { break Some(b); }
                if slot == largest { break None; }
                slot = (slot / 2).max(largest);
            }
        } else { None };
        let mut order: Vec<usize> = (0..gates.len()).collect();
        // groups: (first, end) in `order`; copies: per group (host bytes, offset in the group's slot)
        let (mut groups, mut copies): (Vec<(usize, usize)>, Vec<Vec<(&[u8], usize)>>) = (vec![], vec![]);
        let mut at_of = vec![0u64; 3 * gates.len()];
        let owned = match &slots {
            Some(sb) => {
                order.sort_by_key(|&i| staged(i) > 0);
                let mut fill = slot;
                for (o, &i) in order.iter().enumerate() {
                    for (side, mats) in sides.iter().enumerate() {
                        if mats[i].gpu != Some(STAGED) { at_of[3 * i + side] = self.local(mats[i].gpu?)?.ptr; }
                    }
                    if staged(i) == 0 { continue; }
                    if fill + staged(i) > slot { groups.push((o, o)); copies.push(vec![]); fill = 0; }
                    let g = groups.len() - 1;
                    groups[g].1 = o + 1;
                    for (side, mats) in sides.iter().enumerate() {
                        if mats[i].gpu != Some(STAGED) { continue; }
                        at_of[3 * i + side] = sb.addr() + ((g % 3) * slot + fill) as u64;
                        copies[g].push((mats[i].data, (g % 3) * slot + fill));
                        fill += mats[i].data.len().next_multiple_of(256);
                    }
                }
                Buf::new(0, 0, ())
            }
            None => {
                let (owned, ptrs) = self.weights(&sides, true)?;
                for (j, a) in ptrs.into_iter().enumerate() { at_of[3 * (j % gates.len()) + j / gates.len()] = a; }
                owned
            }
        };
        // per expert in `order`: its first tile and its first pair
        let (mut tile_at, mut pair_at) = (vec![0usize; gates.len() + 1], vec![0usize; gates.len() + 1]);
        for side in 0..3 {
            let mut m0 = 0;
            for (o, &i) in order.iter().enumerate() {
                let ps = &pairs[i];
                if side == 0 { (tile_at[o], pair_at[o]) = (tiles.len() / 2, m0); }
                for at in (0..ps.len()).step_by(GEMM_BM) {
                    tiles.extend([at_of[3 * i + side], (m0 + at) as u64 | (GEMM_BM.min(ps.len() - at) as u64) << 32]);
                }
                m0 += ps.len();
            }
            if side == 0 { (tile_at[gates.len()], pair_at[gates.len()]) = (tiles.len() / 2, m0); }
        }
        for &i in &order {
            for &(t, j, w) in &pairs[i] {
                (wts[t * k + j], inv[t * k + j]) = (w, xrow.len() as i32);
                xrow.push(t as i32);
            }
        }
        let (n_tiles, ints) = (tiles.len() / 6, 2 * tiles.len());
        if ints + np + 2 * nt * k > p.y.len() / 4 { return None; }
        // A chunk whose activations do not fit the scratch (more than about 1950 tokens of 2560) gets its own
        // buffer for this call, as `rows` does, instead of each expert going through a round trip of its own.
        let xb = if x.len() > p.x.len() / 4 { Some(p.be.alloc(4 * x.len()).ok()?) } else { None };
        let xd = xb.as_ref().unwrap_or(&p.x);
        // The sums, then per pair the activation rows, then per pair the down rows.
        // A clamp keeps the ups apart (after the down rows) for the `swiglu_clamp` launch.
        let clamp = lim > 0.0;
        let floats = nt * nl + np * (nf + nl) + if clamp { np * nf } else { 0 };
        let (b, _) = sections(p, &[4 * floats])?;
        // Only the accumulated output is read before it is written.
        p.be.memset(&Buf::new(b.addr(), 4 * nt * nl, ())).ok()?;
        let (ia, ya) = (|i: usize| p.y.addr() + 4 * i as u64, |i: usize| b.addr() + 4 * i as u64);
        let (act, down, upr) = (nt * nl, nt * nl + np * nf, nt * nl + np * (nf + nl));
        p.be.put(x, xd, 0).ok()?;
        p.be.put(&tiles, &p.y, 0).ok()?;
        p.be.put(&xrow, &p.y, ints).ok()?;
        p.be.put(&wts, &p.y, ints + np).ok()?;
        p.be.put(&inv, &p.y, ints + np + nt * k).ok()?;
        // Shared experts often use a higher-precision quant than routed
        // experts. Batch each run of equal formats and combine them all
        // on the card, in the original per-token selection order.
        let types = |o: usize| sides.map(|side| side[order[o]].ty);
        let run = |mut a: usize, b: usize| -> Option<()> {
            while a < b {
                let [gt, ut, dt] = types(a);
                let end = (a + 1..b).find(|&o| types(o) != [gt, ut, dt]).unwrap_or(b);
                let (t0, nn, p0, pn) = (tile_at[a], tile_at[end] - tile_at[a], pair_at[a], pair_at[end] - pair_at[a]);
                a = end;
                if nn == 0 { continue; }
                p.be.gemm(gt, nf, nl, ia(4 * t0), nn, xd.addr(), nl, nt, ia(ints), ya(act), nf, 0).ok()?;
                if clamp {
                    p.be.gemm(ut, nf, nl, ia(4 * (n_tiles + t0)), nn, xd.addr(), nl, nt, ia(ints), ya(upr), nf, 0).ok()?;
                    p.be.swiglu_clamp(ya(act + p0 * nf), ya(upr + p0 * nf), pn * nf, lim).ok()?;
                } else {
                    p.be.gemm(ut, nf, nl, ia(4 * (n_tiles + t0)), nn, xd.addr(), nl, nt, ia(ints), ya(act), nf, 1).ok()?;
                }
                p.be.gemm(dt, nl, nf, ia(4 * (2 * n_tiles + t0)), nn, ya(act), nf, np, 0, ya(down), nl, 0).ok()?;
            }
            Some(())
        };
        match &slots {
            None => run(0, gates.len())?,
            Some(sb) => {
                // Step s: the GEMMs of group s - 2 (whose copies the stream waits for after step s - 1), then the
                // copies of group s into the slot of group s - 3 (its GEMMs queued before this step's copies).
                let ng = groups.len();
                for st in 0..ng + 2 {
                    p.be.beside(&mut || {
                        let e = || anyhow::anyhow!("swiglu_chunk");
                        if st == 1 { run(0, groups[0].0).ok_or_else(e)?; }
                        if st >= 2 { run(groups[st - 2].0, groups[st - 2].1).ok_or_else(e)?; }
                        if st < ng { for &(d, off) in &copies[st] { p.be.htod(d, sb, off)?; } }
                        Ok(())
                    }).ok()?;
                }
                p.be.beside_join().ok()?;
            }
        }
        p.be.moe_combine_seq(b.addr(), ya(down), ia(ints + np), ia(ints + np + nt * k), k, 0, 0, nl, nt).ok()?;
        trip();
        let y = p.be.get(&b, 0, nt * nl).ok()?;
        drop(owned);
        Some(y)
    }
}
