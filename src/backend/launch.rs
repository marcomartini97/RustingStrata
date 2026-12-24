//! The `Backend` operations that CUDA and HIP launch the same way: both compile `cuda/kernels.cu`. A backend whose
//! hardware wants another shape or kernel for one writes its own in place of the entry here.
macro_rules! shared {
    () => {
        fn sync(&self) -> anyhow::Result<()> { self.wait() }
        fn beside_overlaps(&self) -> bool { true }
        /// Tensor-core GEMM (see `GemmTile` in kernels.cu); integer weight types quantize x to int8 first.
        fn gemm(&self, ty: GgmlType, rows: usize, cols: usize, tiles: u64, n_tiles: usize, x: u64, x_stride: usize, n_x: usize, xrow: u64, y: u64, y_stride: usize, act: i32) -> anyhow::Result<()> {
            self.gemm_raw(ty, rows, cols, tiles, n_tiles, 0, 0, x, x_stride, n_x, xrow, y, y_stride, act, 1.0f32)
        }
        fn gemvn(&self, w: &GpuTensor, x: u64, x_stride: usize, y: u64, y_stride: usize, nt: usize) -> anyhow::Result<()> {
            self.gemvq(w, x, x_stride, 0, y, y_stride, nt)
        }
        fn supports_gemv_rows(&self) -> bool { true }
        fn gemv_rows(&self, w: &GpuTensor, x: u64, ids: u64, n_rows: usize, y: u64) -> anyhow::Result<()> {
            self.gemv_rows_n(w, x, w.cols, 0, ids, n_rows, y, 1)
        }
        fn dequant(&self, w: &GpuTensor, rows: usize, out: u64) -> anyhow::Result<()> {
            launch!(self, &kname("dequant", w.ty), cfg((rows as u32, 1), 256, 0), w.ptr, out, Self::gemv_cols("dequant", w.ty, w.cols)?.0, w.scale);
            Ok(())
        }
        fn quant_xq(&self, x: u64, x_stride: usize, n: usize, nt: usize, out: u64) -> anyhow::Result<()> {
            launch!(self, "quant_xq", cfg((nt as u32, 1), 256, 0), x, x_stride as i32, n as i32, out);
            Ok(())
        }
        fn rms_norm(&self, x: u64, x_stride: usize, w: u64, out: u64, out_stride: usize, n: usize, rows: usize, eps: f32) -> anyhow::Result<()> {
            self.rms_norm_q(x, x_stride, w, out, out_stride, n, rows, eps, 0, 0)
        }
        fn l2_norm(&self, x: u64, n: usize, per: usize, stride: usize, rows: usize, eps: f32) -> anyhow::Result<()> {
            launch!(self, "l2_norm", cfg((rows as u32, 1), 128, 0), x, n as i32, per as i32, stride as i32, eps);
            Ok(())
        }
        fn rope_pairs(&self, x: u64, stride: usize, heads: usize, per: usize, n_rot: usize, step: u64, base: f32, lo: usize, hi: usize) -> anyhow::Result<()> {
            launch!(self, "rope_neox", cfg(((heads / per) as u32, 1), (n_rot / 2) as u32, 0), x, stride as i32, per as i32, n_rot as i32, step, base, lo as i32, hi as i32, 0u32, 0u32, 0u32, 0u32, 0u32);
            Ok(())
        }
        fn rope_interleaved(&self, x: u64, stride: usize, heads: usize, per: usize, n_rot: usize, pos: u64, base: f32, sections: [usize; 4], inc: [bool; 4]) -> anyhow::Result<()> {
            let [t, y, z, _] = sections.map(|n| n as u32);
            let period = sections.iter().sum::<usize>() as u32;
            let mask = inc.iter().enumerate().fold(0u32, |m, (i, &v)| m | ((v as u32) << i));
            launch!(self, "rope_neox", cfg(((heads / per) as u32, 1), (n_rot / 2) as u32, 0), x, stride as i32, per as i32, n_rot as i32, pos, base, 0i32, (n_rot / 2) as i32, t, y, z, period, mask);
            Ok(())
        }
        fn rms_norm_rope(&self, x: u64, x_stride: usize, w: u64, out: u64, n: usize, rows: usize, eps: f32, per: usize, n_rot: usize, step: u64, base: f32) -> anyhow::Result<()> {
            self.rms_norm_rope_kv(x, x_stride, w, out, n, rows, eps, per, n_rot, step, base, 0, 0, 0)
        }
        fn kv_rows(&self) -> bool { true }
        fn attn_rows(&self, q: u64, qg: u64, out: u64, part: u64, step: u64, nh: usize, nkv: usize, hd: usize, scale: f32, nt: usize,
                     sink: u64, win: usize, kvt: u64, splits: usize) -> anyhow::Result<()> {
            self.attn(q, 0, 0, qg, out, part, step, nh, nkv, hd, scale, 0, nt, 0, 0, 0, sink, win, kvt, splits)
        }
        fn ds_turbo4_gather(&self, cache: u64, ids: u64, out: u64, n: usize, vd: usize, nh: usize) -> anyhow::Result<()> {
            anyhow::ensure!(self.kv_mode == 4 && n > 0 && vd > 0 && vd % 128 == 0 && vd <= 512 && nh > 0 && nh % 4 == 0,
                "ds_turbo4_gather: invalid KV mode or shape");
            launch!(self, "ds_turbo4_gather", Self::grid(n * (vd / 4)), cache, ids, out, n as i32, vd as i32, nh as i32);
            Ok(())
        }
        fn ds_rope(&self, x: u64, xs: usize, y: u64, ys: usize, rows: usize, nh: usize, hd: usize, ow: usize, n_rot: usize, cs: u64, inverse: bool, scale: f32, sink: usize) -> anyhow::Result<()> {
            anyhow::ensure!(nh > 0 && rows % nh == 0 && n_rot <= hd && n_rot % 2 == 0 && hd <= xs && ow <= ys && (sink == 0 || sink + nh <= ow), "ds_rope: bad shape");
            launch!(self, "ds_rope", Self::grid(rows * ow), x, xs as i32, y, ys as i32, rows as i32, nh as i32, hd as i32, ow as i32, n_rot as i32, cs, inverse as i32, scale, sink as i32);
            Ok(())
        }
        fn situ(&self, y: u64, n: usize, rows: usize, scale: u64, beta: f32, lb: f32) -> anyhow::Result<()> {
            launch!(self, "situ", Self::grid(n * rows), y, n as i32, rows as i32, scale, beta, lb);
            Ok(())
        }
        fn situ_q(&self, y: u64, n: usize, rows: usize, s: u64, beta: f32, lb: f32, xq: u64) -> anyhow::Result<()> {
            anyhow::ensure!(n % 32 == 0, "situ_q: n ({n}) must be a multiple of 32");
            launch!(self, "situ_q", cfg((n.div_ceil(256) as u32, rows as u32), 32, 0), y, n as i32, s, beta, lb, xq);
            Ok(())
        }
        fn nemo_conv_next(&self, qkv: u64, old: u64, next: u64, w: u64, y: u64, nt: usize) -> anyhow::Result<()> {
            launch!(self, "nemo_conv_next", cfg((132, nt as u32), 128, 0), qkv, old, next, w, y, nt as i32);
            Ok(())
        }
        fn softcap(&self, x: u64, n: usize, cap: f32) -> anyhow::Result<()> {
            launch!(self, "softcap", Self::grid(n), x, n as i32, cap);
            Ok(())
        }
        fn ink_ctrl_n(&self, down: u64, gain: u64, forget: u64, cur: u64, nins: usize, msg: u64, gate: u64, out: u64, n: usize, rank: usize, count: usize, nt: usize) -> anyhow::Result<()> {
            // A prompt chunk uses the tiled pair (a weight row is read once per 64 tokens); a decoded token the per-token
            // pair, which has no tile to reuse. Both pairs read and write the same gate layout.
            let tiled = nt >= 64 && rank <= 64 && n % 64 == 0 && self.flags.fast;
            if tiled {
                let g1 = cfg((count as u32, nt.div_ceil(64) as u32), 256, 0);
                let g2 = LaunchConfig { grid_dim: (count as u32, n.div_ceil(64) as u32, nt.div_ceil(64) as u32), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                launch!(self, "ink_ctrl_gate_b", g1, down, cur, nins as i32, msg, gate, n as i32, rank as i32, nt as i32);
                launch!(self, "ink_ctrl_out_b", g2, gain, forget, gate, cur, nins as i32, msg, out, n as i32, rank as i32, nt as i32);
                return Ok(());
            }
            let g1 = LaunchConfig { grid_dim: (rank as u32, count as u32, nt as u32), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let g2 = LaunchConfig { grid_dim: (n.div_ceil(256) as u32, count as u32, nt as u32), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            launch!(self, "ink_ctrl_gate", g1, down, cur, nins as i32, msg, gate, n as i32, rank as i32, nt as i32);
            launch!(self, "ink_ctrl_out", g2, gain, forget, gate, cur, nins as i32, msg, out, n as i32, rank as i32, nt as i32);
            Ok(())
        }
        fn ink_mix_n(&self, blocks: u64, nb: usize, cur: u64, q: u64, nq: usize, out: u64, n: usize, nt: usize) -> anyhow::Result<()> {
            launch!(self, "ink_mix", cfg((nq as u32, nt as u32), 256, 0), blocks, nb as i32, cur, q, out, n as i32, nt as i32);
            Ok(())
        }
        fn ink_conv(&self, cur: u64, w: u64, taps: u64, hist: u64, out: u64, n: usize, n_conv: usize, per: usize) -> anyhow::Result<()> {
            launch!(self, "ink_conv", Self::grid(n), cur, w, taps, hist, out, n as i32, n_conv as i32, per as i32);
            Ok(())
        }
        fn ink_conv_batch(&self, cur: u64, w: u64, taps: u64, hist: u64, out: u64, n: usize, n_conv: usize, per: usize, nt: usize) -> anyhow::Result<()> {
            anyhow::ensure!(cur != out, "ink_conv_batch: out must not alias cur");
            anyhow::ensure!(n_conv <= 8, "ink_conv_batch: n_conv={n_conv} > 8");
            launch!(self, "ink_conv_batch", cfg((n.div_ceil(256) as u32, nt as u32), 256, 0), cur, w, taps, hist, out, n as i32, n_conv as i32, per as i32, nt as i32, 0i32);
            launch!(self, "ink_conv_batch", Self::grid(n), cur, w, taps, hist, out, n as i32, n_conv as i32, per as i32, nt as i32, 1i32);
            Ok(())
        }
        fn ink_ffn_sum_n(&self, acc: u64, d: u64, wts: u64, ne: usize, n: usize, nt: usize, cpu: u64) -> anyhow::Result<()> {
            launch!(self, "ink_ffn_sum", cfg((n.div_ceil(256) as u32, nt as u32), 256, 0), acc, d, wts, ne as i32, n as i32, cpu);
            Ok(())
        }
        fn ink_pool(&self) -> bool { true }
        fn ink_slots(&self, ids: u64, wts: u64, table: u64, slots: u64, wh: u64, h: u64, mb: u64, nh: usize, h_off: usize, step: u64, k: usize) -> anyhow::Result<()> {
            anyhow::ensure!(k <= 32, "ink_slots: k={k}");
            launch!(self, "ink_slots", cfg((1, 1), 256, 0), ids, wts, table, slots, wh, h, mb, nh as i32, h_off as i32, step, k as i32);
            Ok(())
        }
        fn ink_ffn_sum_mb(&self, acc: u64, d: u64, wh: u64, k: usize, n: usize, mb: u64, y_off: usize, step: u64, slots: u64) -> anyhow::Result<()> {
            launch!(self, "ink_ffn_sum_mb", cfg((n.div_ceil(256) as u32, 1), 256, 0), acc, d, wh, k as i32, n as i32, mb, y_off as i32, step, slots);
            Ok(())
        }
        fn ink_route(&self, logits: u64, bias: u64, ids: u64, wts: u64, gu_sc: u64, dn_sc: u64, gsc_out: u64, n_expert: usize, k: usize, exp_scale: f32, rows: usize) -> anyhow::Result<()> {
            anyhow::ensure!(n_expert <= 512 && k <= 32, "ink_route: n_expert={n_expert} k={k}");
            launch!(self, "ink_route", cfg((rows as u32, 1), 32, 0), logits, bias, ids, wts, gu_sc, dn_sc, gsc_out, n_expert as i32, k as i32, exp_scale);
            Ok(())
        }
        fn hadamard(&self, x: u64, u: u64, s: u64, perm: u64, out: u64, n: usize, block: usize, rows: usize) -> anyhow::Result<()> {
            anyhow::ensure!((2..=4096).contains(&block), "prism.hadamard.block_size {block}: 2 to 4096 on the GPU");
            launch!(self, "hadamard", cfg(((rows * n / block) as u32, 1), block.min(1024) as u32, 0), x, u, s, perm, out, n as i32, block as i32, 1.0 / (block as f32).sqrt());
            Ok(())
        }
        fn swiglu_q(&self, g: u64, u: u64, n: usize, rows: usize, xq: u64) -> anyhow::Result<u64> {
            launch!(self, "swiglu_q", cfg((n.div_ceil(256) as u32, rows as u32), 32, 0), g, u, n as i32, xq);
            Ok(xq)
        }
        fn ssm_gates(&self, beta: u64, g: u64, dt_bias: u64, a: u64, n: usize, nv: usize) -> anyhow::Result<()> {
            launch!(self, "ssm_gates", Self::grid(n), beta, g, dt_bias, a, n as i32, nv as i32);
            Ok(())
        }
        fn conv_silu(&self, qkv: u64, state: u64, w: u64, y: u64, ch: usize, kw: usize, nn: usize, eps: f32) -> anyhow::Result<()> {
            launch!(self, "conv_silu", cfg((ch.div_ceil(128) as u32, 1), 128, 0), qkv, state, w, y, ch as i32, kw as i32, nn as i32, eps, 0u64);
            Ok(())
        }
        fn deltanet(&self, y: u64, s: u64, beta: u64, g: u64, dt_bias: u64, a: u64, o: u64, nk: usize, nv: usize, interleave: bool, dk: usize, dv: usize, scale: f32, t: usize, ych: usize, snap: u64, nsnap: usize) -> anyhow::Result<()> {
            let rows = 512 / dk.max(1);  // state rows per warp
            anyhow::ensure!(matches!(dk, 32 | 64 | 128 | 256) && dv % rows == 0, "deltanet: head dims {dk}/{dv} unsupported");
            launch!(self, "deltanet_seq", cfg((nv as u32, dv.div_ceil(8 * rows) as u32), 256, 0),
                y, s, beta, g, o, nk as i32, nv as i32, interleave as i32, dk as i32, dv as i32, scale, t as i32, ych as i32, snap, nsnap as i32,
                dt_bias, a, 0u64);
            Ok(())
        }
        fn conv_seq(&self, qkv: u64, state: u64, w: u64, y: u64, ch: usize, kw: usize, t: usize, snap: u64, nsnap: usize) -> anyhow::Result<()> {
            launch!(self, "conv_seq", Self::grid(t * ch), qkv, state, w, y, ch as i32, kw as i32, t as i32);
            launch!(self, "conv_state", Self::grid(ch), qkv, state, ch as i32, kw as i32, t as i32, snap, nsnap as i32);
            Ok(())
        }
        fn has_indexer(&self) -> bool { true }
        /// Lightning-indexer scores: a few queries take `idx_score_dec`, a prompt `idx_score`, as on CUDA.
        fn idx_score_range(&self, q: u64, w: u64, k: u64, out: u64, nt: usize, nk: usize, nh: usize, hd: usize, p0: usize, ratio: usize) -> anyhow::Result<()> {
            anyhow::ensure!(hd == 128 && ratio > 0, "idx_score: head dim {hd} not supported");
            // A few queries (decode): the 64-query tile would compute 60 or more rows for nothing.
            if nt <= 4 && (nh == 4 || (nh % 8 == 0 && nh <= 64)) {
                let threads = if nh == 4 { 128 } else { 256 };
                launch!(self, "idx_score_dec", cfg((nk.div_ceil(32) as u32, nt as u32), threads, 0), q, w, k, out, nk as i32, nh as i32, 0u64, 1i32, nk as i32);
            } else {
                // A block takes 64 keys and 64 queries (`t0 = blockIdx.y * 64` in both kernels).
                launch!(self, "idx_score", cfg((nk.div_ceil(64) as u32, nt.div_ceil(64) as u32), 256, 0), q, w, k, out, nt as i32, nk as i32, nh as i32, p0 as i32, ratio as i32);
            }
            Ok(())
        }
        fn idx_score_blocks(&self, q: u64, w: u64, k: u64, blocks: u64, out: u64, nt: usize, nk: usize, nh: usize, hd: usize, width: usize, keep: usize) -> anyhow::Result<()> {
            anyhow::ensure!(hd == 128 && nh > 0 && nh % 8 == 0 && nh <= 64 && width > 0 && keep > 0 && blocks != 0, "idx_score_blocks: unsupported shape");
            let stride = width * keep;
            launch!(self, "idx_score_dec", cfg((stride.div_ceil(32) as u32, nt as u32), 256, 0), q, w, k, out, stride as i32, nh as i32, blocks, width as i32, nk as i32);
            Ok(())
        }
        fn idx_pick(&self, scores: u64, blocks: u64, maxima: u64, out: u64, nt: usize, stride: usize, p0: usize, ratio: usize, top: usize, width: usize, keep: usize) -> anyhow::Result<()> {
            anyhow::ensure!(nt > 0 && ratio > 0 && top > 0 && width > 0 && stride >= top &&
                (blocks == 0 && stride >= (p0 + nt) / ratio || blocks != 0 && stride == width * keep && maxima == 0),
                "idx_pick: inconsistent key counts");
            let threads = |n: usize| if n <= 8192 { 256 } else if n <= 32768 { 512 } else { 1024 };
            launch!(self, "idx_pick", cfg((nt as u32, 1), threads(stride), 0), scores, blocks, out, stride as i32, p0 as i32, ratio as i32, top as i32, width as i32, 0i32);
            if maxima != 0 {
                let nb = stride.div_ceil(width);
                let dst = out + (4 * nt * top) as u64;
                launch!(self, "idx_maxima", cfg((nb.div_ceil(256) as u32, nt as u32), 256, 0), scores, maxima, stride as i32, p0 as i32, ratio as i32, width as i32, nb as i32);
                launch!(self, "idx_pick", cfg((nt as u32, 1), threads(nb), 0), maxima, 0u64, dst, nb as i32, p0 as i32, ratio as i32, keep as i32, width as i32, 1i32);
            }
            Ok(())
        }
        fn vit_norm(&self, x: u64, out: u64, w: u64, b: u64, rows: usize, n: usize, eps: f32) -> anyhow::Result<()> {
            launch!(self, "vit_norm", cfg((rows as u32, 1), 256, 0), x, out, w, b, n as i32, eps);
            Ok(())
        }
        fn vit_bias(&self, y: u64, stride: usize, bias: u64, rows: usize, cols: usize, act: i32) -> anyhow::Result<()> {
            launch!(self, "vit_bias", cfg((cols.div_ceil(256) as u32, rows as u32), 256, 0), y, stride as i32, bias, cols as i32, act);
            Ok(())
        }
        fn vit_rope(&self, x: u64, n: usize, nh: usize, hd: usize, m: usize, mx: usize, base: f32) -> anyhow::Result<()> {
            launch!(self, "vit_rope", cfg((n as u32, 1), 256, 0), x, nh as i32, hd as i32, m as i32, mx as i32, base);
            Ok(())
        }
        fn qsa_pool(&self, ik: u64, ring: u64, pool: u64, w: u64, step: u64, t: usize, n_rot: usize, base: f32, eps: f32, off: usize) -> anyhow::Result<()> {
            launch!(self, "qsa_pool", cfg(((t / 4 + 1) as u32, 1), 128, 0), ik, ring, pool, w, step, t as i32, n_rot as i32, base, eps, off as i32);
            Ok(())
        }
        fn moe_combine_seq(&self, x: u64, ye: u64, wts: u64, inv: u64, k: usize, sh: u64, sg: u64, n: usize, t: usize) -> anyhow::Result<()> {
            launch!(self, "moe_combine_seq", Self::grid(n * t), x, ye, wts, inv, k as i32, sh, sg, n as i32, t as i32);
            Ok(())
        }
        fn norm_gate(&self, o: u64, w: u64, z: u64, n: usize, heads: usize, eps: f32) -> anyhow::Result<()> {
            self.norm_gate_q(o, w, z, n, heads, eps, 0).map(|_| ())
        }
        fn hc_silu(&self, x: u64, sc: f32, n: usize) -> anyhow::Result<()> {
            launch!(self, "hc_silu", Self::grid(n), x, sc, n as i32);
            Ok(())
        }
        fn hc_mix(&self, xn: u64, g: u64, out: u64, n: usize, hc: usize, nt: usize) -> anyhow::Result<()> {
            launch!(self, "hc_mix", cfg((n.div_ceil(256) as u32, nt as u32), 256, 0), xn, g, out, n as i32, hc as i32);
            Ok(())
        }
        // The two fused hyper-connection kernels of `kernels.cu` that CUDA uses, with the bits of the unfused pair: one
        // launch fewer each (~3.5 us of dispatch gap on gfx1151).
        fn hc_write_norm(&self, r: u64, out: u64, inj: u64, w: u64, xn: u64, n: usize, hc: usize, nt: usize, clear: bool, eps: f32, cnt: u64, xq: u64) -> anyhow::Result<()> {
            if cnt == 0 {
                self.hc_write(r, out, inj, n, hc, nt, clear)?;
                return self.rms_norm_streams(r, w, xn, n, hc, nt, eps, xq);
            }
            launch!(self, "hc_write_norm", cfg((hc as u32, nt as u32), 512, 0), r, out, inj, w, xn, n as i32, hc as i32, clear as i32, eps, cnt, xq);
            Ok(())
        }
        fn hc_mix_q(&self, xn: u64, g: u64, out: u64, n: usize, hc: usize, nt: usize, xq: u64) -> anyhow::Result<()> {
            if xq == 0 || n % 32 != 0 { return self.hc_mix(xn, g, out, n, hc, nt).and_then(|_| if xq != 0 { self.quant_xq(out, n, n, nt, xq) } else { Ok(()) }); }
            launch!(self, "hc_mix_q", cfg((n.div_ceil(256) as u32, nt as u32), 32, 0), xn, g, out, n as i32, hc as i32, xq, nt as i32);
            Ok(())
        }
        fn hc_write(&self, r: u64, out: u64, inj: u64, n: usize, hc: usize, nt: usize, clear: bool) -> anyhow::Result<()> {
            launch!(self, "hc_write", cfg((n.div_ceil(256) as u32, nt as u32), 256, 0), r, out, inj, n as i32, hc as i32, clear as i32);
            Ok(())
        }
        fn ple_gate(&self, key: u64, query: u64, value: u64, gated: u64, n: usize, hc: usize, nt: usize) -> anyhow::Result<()> {
            launch!(self, "ple_gate", cfg((hc as u32, nt as u32), 256, 0), key, query, value, gated, n as i32);
            Ok(())
        }
        fn ple_conv(&self, r: u64, gated: u64, norm: u64, kw: u64, ring: u64, step: u64, d: usize, nt: usize) -> anyhow::Result<()> {
            launch!(self, "ple_conv", Self::grid(d), r, gated, norm, kw, ring, step, d as i32, nt as i32);
            Ok(())
        }
        /// One launch serves all tokens, their blocks side by side, so they read the same K/V rows from L2. Below ATT_GQA_MIN positions one block serves one head
        /// (ATT_SPLITS_1 splits), from it on one block serves all query heads of a KV head (ATT_SPLITS splits). Both
        /// kernels are launched (only one when gq_min is 0 or i32::MAX); the step decides which one works.
        fn attn_decode_gq(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, part: u64, step: u64, nh: usize, nkv: usize, hd: usize, scale: f32, gq_min: i32, nt: usize, sink: u64, win: usize) -> anyhow::Result<()> {
            self.attn(q, kc, vc, qg, out, part, step, nh, nkv, hd, scale, gq_min, nt, 0, 0, 0, sink, win, 0, ATT_SPLITS_1)
        }
        fn router_topk(&self, p: u64, n: usize, k: usize, extra_scale: f32, ids: u64, wts: u64, t: usize, sigmoid: bool) -> anyhow::Result<()> {
            anyhow::ensure!(n <= 512 && k <= 32, "router_topk: {n} experts, top {k}");
            launch!(self, "router_topk", cfg((t as u32, 1), 32, 0), p, n as i32, k as i32, extra_scale, ids, wts, sigmoid as i32);
            Ok(())
        }
        fn moe_mailbox_optional(&self) -> bool { true }
        fn moe_combine(&self, x: u64, ye: u64, w: u64, k: usize, sh: u64, sg: u64, mb: u64, y_off: usize, step: u64, slots: u64, n: usize, t: usize) -> anyhow::Result<()> {
            let mut c = Self::grid(n);
            c.grid_dim.1 = t as u32;
            launch!(self, "moe_combine", c, x, ye, w, k as i32, sh, sg, mb, y_off as i32, step, slots, n as i32);
            Ok(())
        }
    };
}
pub(crate) use shared;
