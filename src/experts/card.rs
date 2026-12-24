//! Experts of two matrices (`ungated`) on one GPU: those in VRAM, and those copied there for a chunk. They read their input
//! from the GPU and leave the weighted sums there, so nothing waits for the GPU.
use super::ungated::Shape;
use crate::{backend::{Backend, Buf, GEMM_BM, cuda::exl3::experts}, tensor::mat::{Mat, dev}, quant::GgmlType};
use anyhow::{Context, Result, ensure};

/// Hidden rows computed at once in a prompt chunk (64 MiB of 4096 floats).
const ROWS: usize = 4096;
/// Experts missing from VRAM are copied into three slots of this size, one filling while another one runs. Each holds 4
/// MXFP4 experts of 768 x 4096, or 6 to 10 smaller ones.
const SLOT: usize = 16 << 20;
const SLOTS: usize = 3;
/// Experts in VRAM start at multiples of this many bytes, so their distance from the lowest one in these units serves as the
/// expert number.
const UNIT: u64 = 256;

/// An expert and its uses in a chunk.
pub(crate) struct Job<'a> {
    /// (token, rank among the token's picks, weight)
    pub pairs: Vec<(usize, usize, f32)>,
    /// Up and down in VRAM.
    pub resident: Option<[u32; 2]>,
    /// Up and down in RAM.
    pub data: [&'a [u8]; 2],
}

/// An expert of a decoded token: its weights in VRAM, or in RAM to be copied first.
pub(crate) enum Held<'a> { Slot([u32; 2]), Copy([Mat<'a>; 2]) }

/// What the experts use on one GPU. All of it grows on demand.
pub(crate) struct Card {
    /// Copied experts.
    stage: Buf,
    /// The weighted sums, then the hidden rows and the experts' outputs.
    work: Buf,
    meta: Buf,
    /// This GPU runs EXL3 experts.
    exl3: bool,
}

fn exl3_job(dev: &dev::Dev, [up, down]: [u32; 2], pairs: Vec<(usize, f32)>) -> experts::Job {
    let t = dev.tensor(up);
    experts::Job { at: t.ptr, k2: [t, dev.tensor(down)].map(|t| t.exl3.map_or(0, |e| e.k2)), pairs }
}

/// Bytes an EXL3 expert takes in the staging buffer.
fn exl3_bytes([up, down]: [&[u8]; 2]) -> usize {
    crate::files::gguf::exl3_slice(down).map_or(usize::MAX / 2, |d| up.len() + down.len() - d.suh_off).next_multiple_of(256)
}

/// Copy an EXL3 expert to byte `at` of `stage`, beside the kernels or in order with them.
fn copy_exl3(be: &dyn Backend, stage: &Buf, at: usize, [up, down]: [&[u8]; 2], pairs: Vec<(usize, f32)>, beside: bool) -> Result<experts::Job> {
    let [a, b] = experts::layout(up, down).context("EXL3 expert layout")?;
    for (part, off) in [(up, at), (&down[b.suh_off..], at + up.len())] {
        if beside { be.htod_side(part, stage, off)? } else { be.htod(part, stage, off)? }
    }
    Ok(experts::Job { at: stage.addr() + at as u64, k2: [a.k2, b.k2], pairs })
}

impl Card {
    /// `exl3`: the model has EXL3 experts, whose kernels are compiled now.
    pub fn new(be: &dyn Backend, exl3: bool) -> Self {
        let none = Buf::new(0, 0, ());
        let exl3 = exl3 && be.cuda_gpu().is_some_and(|gpu| experts::prepare(gpu).map_err(|e| crate::say!("EXL3 experts stay on the CPU ({e:#})")).is_ok());
        Self { stage: none.clone(), work: none.clone(), meta: none, exl3 }
    }
    pub fn runs_exl3(&self) -> bool { self.exl3 }
    /// Where the sums are, a row for each token.
    pub fn sums(&self) -> u64 { self.work.addr() }

    fn stage(&mut self, be: &dyn Backend) -> Result<()> {
        if self.stage.len() < SLOTS * SLOT { self.stage = be.alloc(SLOTS * SLOT)?; }
        Ok(())
    }
    /// At least `bytes` of scratch. The old one is freed first.
    fn grow(&mut self, be: &dyn Backend, bytes: usize) -> Result<()> {
        if self.work.len() < bytes {
            self.work = Buf::new(0, 0, ());
            self.work = be.alloc(bytes.next_multiple_of(4096))?;
        }
        Ok(())
    }

    /// Allocate what a prompt chunk of `n` tokens needs.
    pub fn reserve(&mut self, be: &dyn Backend, s: &Shape, n: usize) -> Result<()> {
        let rows = ROWS.min(n * s.n_used);
        self.grow(be, 4 * (n * s.output + if self.exl3 { rows * experts::SCRATCH } else { rows * s.hidden + n * s.n_used * s.output }))?;
        self.stage(be)
    }

    /// Queue the experts of a chunk of `n` tokens, whose inputs are the rows at `x`. False without any.
    pub fn chunk(&mut self, dev: &dev::Dev, be: &dyn Backend, s: &Shape, types: [GgmlType; 2], jobs: &[Job], x: u64, n: usize) -> Result<bool> {
        if jobs.is_empty() { return Ok(false); }
        if types[0] == GgmlType::EXL3 { self.chunk_exl3(dev, be, s, jobs, x, n)?; return Ok(true); }
        let k = s.n_used;
        let np: usize = jobs.iter().map(|j| j.pairs.len()).sum();

        // Experts in VRAM come first, then the others in groups that fill a slot each.
        let mut order: Vec<&Job> = jobs.iter().collect();
        order.sort_by_key(|j| j.resident.is_none());
        let n_res = order.iter().filter(|j| j.resident.is_some()).count();
        let mut at: Vec<[u64; 2]> = order[..n_res].iter().map(|j| j.resident.unwrap().map(|id| dev.tensor(id).ptr)).collect();
        let mut groups: Vec<(usize, usize)> = Vec::new();
        let mut copies: Vec<Vec<(&[u8], usize)>> = Vec::new();
        if n_res < order.len() { self.stage(be)?; }
        let mut fill = SLOT;
        for (o, j) in order.iter().enumerate().skip(n_res) {
            let [up, down] = j.data.map(|d| d.len().next_multiple_of(UNIT as usize));
            ensure!(up + down <= SLOT, "expert exceeds staging slot");
            if fill + up + down > SLOT {
                groups.push((o, o));
                copies.push(vec![]);
                fill = 0;
            }
            let g = groups.len() - 1;
            groups[g].1 = o + 1;
            let base = (g % SLOTS) * SLOT + fill;
            at.push([base, base + up].map(|b| self.stage.addr() + b as u64));
            copies[g].extend([(j.data[0], base), (j.data[1], base + up)]);
            fill += up + down;
        }

        // The hidden rows are the big scratch: experts in VRAM run in parts of at most `ROWS`, and each part and group
        // starts at the first row again.
        let mut pair_at = vec![0usize; order.len() + 1];
        for (o, j) in order.iter().enumerate() { pair_at[o + 1] = pair_at[o] + j.pairs.len(); }
        let mut parts: Vec<(usize, usize)> = Vec::new();
        for o in 0..n_res {
            match parts.last_mut() {
                Some(p) if pair_at[o + 1] - pair_at[p.0] <= ROWS => p.1 = o + 1,
                _ => parts.push((o, o + 1)),
            }
        }
        let mut first = vec![0usize; order.len()];
        let mut most = 0;
        for &(a, b) in parts.iter().chain(&groups) {
            first[a..b].fill(pair_at[a]);
            most = most.max(pair_at[b] - pair_at[a]);
        }
        // The tiles of all up matrices, then those of down.
        let mut tiles: Vec<u64> = Vec::new();
        let mut tile_at = vec![0usize; order.len() + 1];
        for side in 0..2 {
            for (o, j) in order.iter().enumerate() {
                let row = pair_at[o] - first[o];
                for t in (0..j.pairs.len()).step_by(GEMM_BM) {
                    let len = GEMM_BM.min(j.pairs.len() - t);
                    tiles.extend([at[o][side], (row + t) as u64 | ((len as u64) << 32)]);
                }
                if side == 0 { tile_at[o + 1] = tiles.len() / 2; }
            }
        }
        let n_tiles = tiles.len() / 4;
        let mut xrow = Vec::with_capacity(np);
        let (mut weights, mut row_of) = (vec![0f32; n * k], vec![0i32; n * k]);
        for &(t, j, w) in order.iter().flat_map(|j| &j.pairs) {
            weights[t * k + j] = w;
            row_of[t * k + j] = xrow.len() as i32;
            xrow.push(t as i32);
        }

        // Words of `meta`: tiles, xrow, weights, row_of.
        let ints = 2 * tiles.len();
        let words = ints + np + 2 * n * k;
        if self.meta.len() < 4 * words { self.meta = be.alloc(4 * words.next_multiple_of(1024))?; }
        be.put(&tiles, &self.meta, 0)?;
        be.put(&xrow, &self.meta, ints)?;
        be.put(&weights, &self.meta, ints + np)?;
        be.put(&row_of, &self.meta, ints + np + n * k)?;

        // Floats of `work`: sums, hidden rows, outputs.
        let (hidden, out) = (n * s.output, n * s.output + most * s.hidden);
        self.grow(be, 4 * (out + np * s.output))?;
        be.memset(&Buf::new(self.work.addr(), 4 * n * s.output, ()))?;
        let meta = |w: usize| self.meta.addr() + (4 * w) as u64;
        let work = |f: usize| self.work.addr() + (4 * f) as u64;
        let run = |&(a, b): &(usize, usize)| -> Result<()> {
            let (t0, nt, p0, np) = (tile_at[a], tile_at[b] - tile_at[a], pair_at[a], pair_at[b] - pair_at[a]);
            if nt == 0 { return Ok(()); }
            be.gemm(types[0], s.hidden, s.input, meta(4 * t0), nt, x, s.input, n, meta(ints + p0), work(hidden), s.hidden, 0)?;
            be.nemo_act(work(hidden), np * s.hidden)?;
            be.gemm(types[1], s.output, s.hidden, meta(4 * (n_tiles + t0)), nt, work(hidden), s.hidden, np, 0, work(out + p0 * s.output), s.output, 0)
        };
        if groups.is_empty() {
            parts.iter().try_for_each(run)?;
        } else {
            // A group runs two steps after its copy, while the next ones are copied.
            for step in 0..groups.len() + 2 {
                be.beside(&mut || {
                    if step == 1 { parts.iter().try_for_each(run)?; }
                    if step >= 2 { run(&groups[step - 2])?; }
                    for &(data, off) in copies.get(step).into_iter().flatten() { be.htod(data, &self.stage, off)?; }
                    Ok(())
                })?;
            }
            be.beside_join()?;
        }
        be.moe_combine_seq(self.work.addr(), work(out), meta(ints + np), meta(ints + np + n * k), k, 0, 0, s.output, n)?;
        Ok(true)
    }

    /// EXL3 experts of a chunk: those in VRAM first, then the others in groups, each copied while the one before it runs.
    fn chunk_exl3(&mut self, dev: &dev::Dev, be: &dyn Backend, s: &Shape, jobs: &[Job], x: u64, n: usize) -> Result<()> {
        let pairs = |j: &Job| j.pairs.iter().map(|&(t, _, w)| (t, w)).collect::<Vec<_>>();
        // Allocated before the mark below: a new buffer may be memory that queued work still reads.
        if jobs.iter().any(|j| j.resident.is_none()) { self.stage(be)?; }
        // Room for the largest group: the sums must stay in place from the first one on.
        let rows = jobs.iter().map(|j| j.pairs.len());
        let rows = ROWS.min(rows.clone().sum()).max(rows.max().unwrap_or(0));
        self.grow(be, 4 * (n * s.output + rows * experts::SCRATCH))?;
        // The layer before may still read the staging buffer.
        let before = be.main_mark()?;
        let here = jobs.iter().filter_map(|j| Some(exl3_job(dev, j.resident?, pairs(j)))).collect();
        self.launch_exl3(be, s, here, x, n, true)?;
        let mut away = jobs.iter().filter(|j| j.resident.is_none()).peekable();
        let mut done = [before; SLOTS];
        for g in (0..SLOTS).cycle() {
            if away.peek().is_none() { break; }
            be.side_waits(done[g])?;
            let (mut at, end, mut group) = (g * SLOT, (g + 1) * SLOT, Vec::new());
            while let Some(j) = away.next_if(|j| at + exl3_bytes(j.data) <= end) {
                group.push(copy_exl3(be, &self.stage, at, j.data, pairs(j), true)?);
                at += exl3_bytes(j.data);
            }
            ensure!(!group.is_empty(), "expert exceeds staging slot");
            be.main_waits(be.side_mark()?)?;
            self.launch_exl3(be, s, group, x, n, false)?;
            done[g] = be.main_mark()?;
        }
        Ok(())
    }

    /// Queue EXL3 experts in VRAM for `n` tokens. Without `clear` their weighted sums are added to those there.
    fn launch_exl3(&mut self, be: &dyn Backend, s: &Shape, mut jobs: Vec<experts::Job>, x: u64, n: usize, clear: bool) -> Result<()> {
        let gpu = be.cuda_gpu().context("EXL3 experts need CUDA")?;
        ensure!([s.input, s.hidden, s.output] == [768, 4096, 768], "the EXL3 kernels take experts of 768 x 4096");
        let need = 4 * (n * s.output + experts::scratch_rows(&jobs, ROWS) * experts::SCRATCH);
        ensure!(clear || self.work.len() >= need, "EXL3 scratch too small for a later group");
        self.grow(be, need)?;
        let sums = self.work.addr();
        experts::run(gpu, &mut self.meta, sums + (4 * n * s.output) as u64, x, sums, n, &mut jobs, ROWS, clear)
    }

    /// Queue experts (and their weights) of one token whose input is at `x`, after copying those not in VRAM.
    pub fn token(&mut self, dev: &dev::Dev, be: &dyn Backend, s: &Shape, experts: &[(Held, f32)], x: u64) -> Result<()> {
        let types = match experts.first() {
            None => return Ok(()),
            Some((Held::Slot(ids), _)) => ids.map(|i| dev.tensor(i).ty),
            Some((Held::Copy(m), _)) => [m[0].ty, m[1].ty],
        };
        if experts.iter().any(|e| matches!(e.0, Held::Copy(_))) { self.stage(be)?; }
        let mut at = 0;
        let mut place = |bytes: usize| -> Result<usize> {
            ensure!(at + bytes <= self.stage.len(), "experts exceed the staging buffer");
            at += bytes;
            Ok(at - bytes)
        };
        if types[0] == GgmlType::EXL3 {
            let mut jobs = Vec::with_capacity(experts.len());
            for (e, w) in experts {
                jobs.push(match e {
                    Held::Slot(ids) => exl3_job(dev, *ids, vec![(0, *w)]),
                    Held::Copy(m) => { let data = m.each_ref().map(|m| m.data); copy_exl3(be, &self.stage, place(exl3_bytes(data))?, data, vec![(0, *w)], false)? }
                });
            }
            return self.launch_exl3(be, s, jobs, x, 1, true);
        }
        let mut ptrs = Vec::with_capacity(experts.len());
        for (e, _) in experts {
            ptrs.push(match e {
                Held::Slot(ids) => ids.map(|i| dev.tensor(i).ptr),
                Held::Copy(m) => {
                    let mut p = [0; 2];
                    for (p, m) in p.iter_mut().zip(m) {
                        let off = place(m.data.len().next_multiple_of(UNIT as usize))?;
                        be.htod(m.data, &self.stage, off)?;
                        *p = self.stage.addr() + off as u64;
                    }
                    p
                }
            });
        }
        let k = experts.len();
        // [sum | outputs | hidden rows | their int8 copy with scales | int8 input with scales]
        let quantized = |n: usize| (n + n / 8).div_ceil(4);
        let sizes = [s.output, k * s.output, k * s.hidden, quantized(k * s.hidden), quantized(s.input)];
        self.grow(be, 4 * sizes.iter().sum::<usize>())?;
        if self.meta.len() < 16 * k { self.meta = be.alloc(4096.max(16 * k))?; }
        let part = |i: usize| self.work.addr() + 4 * sizes[..i].iter().sum::<usize>() as u64;
        let (sum, out, hidden, hidden_q, x_q) = (part(0), part(1), part(2), part(3), part(4));
        // One launch a matrix for all experts.
        let side = |i: usize| -> Result<(u64, Vec<i32>)> {
            let base = ptrs.iter().map(|p| p[i]).min().unwrap();
            let far = |p: &[u64; 2]| p[i] - base;
            ensure!(ptrs.iter().all(|p| far(p).is_multiple_of(UNIT) && far(p) / UNIT <= i32::MAX as u64), "expert slots not aligned");
            Ok((base, ptrs.iter().map(|p| (far(p) / UNIT) as i32).collect()))
        };
        let (up, mut meta) = side(0)?;
        let (down, ids) = side(1)?;
        meta.extend(ids);
        meta.extend(0..k as i32);
        meta.extend(experts.iter().map(|e| e.1.to_bits() as i32));
        be.put(&meta, &self.meta, 0)?;
        let m = |i: usize| self.meta.addr() + (4 * i * k) as u64;
        be.quant_xq(x, s.input, s.input, 1, x_q)?;
        be.moe_gemv(types[0], s.hidden, s.input, up, UNIT as usize, m(0), k, x, s.input, k, hidden, None, x_q)?;
        be.nemo_act(hidden, k * s.hidden)?;
        be.quant_xq(hidden, s.hidden, s.hidden, k, hidden_q)?;
        be.moe_gemv(types[1], s.output, s.hidden, down, UNIT as usize, m(1), k, hidden, s.hidden, 1, out, None, hidden_q)?;
        be.memset(&Buf::new(sum, 4 * s.output, ()))?;
        be.moe_combine_seq(sum, out, m(3), m(2), k, 0, 0, s.output, 1)
    }
}
