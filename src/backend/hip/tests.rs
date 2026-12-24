use super::*;

/// The dense GEMV's launch is sized to ~2 blocks per CU: check the shapes the measurement covered on gfx1201
/// (64 CUs, 8 warps per 256-thread block).
#[test]
fn rpw_dense_targets_two_blocks_per_cu() {
    let f = |rows| Gpu::rpw_dense(rows, 8, 64);
    assert_eq!((f(8192), f(12288), f(2048), f(512), f(260), f(248320)), (8, 8, 2, 1, 1, 16));
    // The cap and the floor hold on a wider card too.
    assert_eq!((Gpu::rpw_dense(1 << 20, 8, 256), Gpu::rpw_dense(0, 8, 64)), (16, 1));
    // MoE on the same 64-CU card: gate/up 512 rows x 2048 cols with 8 experts takes 4 (the k * rows rule), and the
    // down projection's cols <= 512 keeps 2 whatever the card.
    assert_eq!(Gpu::rpw_on(512, 2048, 8, 64), 4);
    assert_eq!(Gpu::rpw_on(2048, 512, 8, 64), 2);
}

/// The whole plumbing on the device: allocate, upload, launch a real kernel, read it back. `add` is the
/// simplest kernel in the file, so a failure here is the backend, not the math.
#[test]
fn add_kernel_round_trips() {
    let g = match Gpu::new(0) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("skipping: HIP unavailable: {e:#}");
            return;
        }
    };
    let n = 1024;
    let x: Vec<f32> = (0..n).map(|i| i as f32).collect();
    let y: Vec<f32> = (0..n).map(|i| 0.5 * i as f32).collect();
    let want: Vec<f32> = (0..n).map(|i| 1.5 * i as f32).collect();
    let g: &dyn Backend = &g;
    let bx = g.alloc(4 * n).unwrap();
    let by = g.alloc(4 * n).unwrap();
    g.put(&x, &bx, 0).unwrap();
    g.put(&y, &by, 0).unwrap();
    // `Backend::add` is x += y, so the result lands in x.
    g.add(bx.addr(), by.addr(), n).unwrap();
    g.sync().unwrap();
    let got: Vec<f32> = g.get(&bx, 0, n).unwrap();
    assert!(got.iter().zip(&want).all(|(a, b)| a == b), "first mismatch at {:?}", got.iter().zip(&want).position(|(a, b)| a != b));
}

/// `argmax_rows` on 64 rows, the most a batch step has. The partials are 8 bytes each, AMAX_PARTS per row; the
/// buffer used to be sized as if they were one byte, so rows past 8 wrote past its end.
#[test]
fn argmax_rows_takes_64_rows() {
    let Ok(gpu) = Gpu::new(0) else { eprintln!("skipping: no HIP device"); return };
    let g: &dyn Backend = &gpu;
    let (rows, n) = (64usize, 1000usize);
    // Each row is a permutation of 0..n, so its maximum is unique and the reference needs no tie rule.
    let x: Vec<f32> = (0..rows * n).map(|k| { let (r, i) = (k / n, k % n); ((i * 7919 + r * 31) % n) as f32 }).collect();
    let want: Vec<i32> = (0..rows).map(|r| {
        let row = &x[r * n..(r + 1) * n];
        let mut best = 0;
        for i in 1..n { if row[i] > row[best] { best = i; } }
        best as i32
    }).collect();
    let bx = g.alloc(4 * rows * n).unwrap();
    let bo = g.alloc(4 * rows).unwrap();
    g.put(&x, &bx, 0).unwrap();
    g.argmax_rows(bx.addr(), n, rows, bo.addr()).unwrap();
    g.sync().unwrap();
    let got: Vec<i32> = g.get(&bo, 0, rows).unwrap();
    assert_eq!(got, want);
}

/// `argmax_rows` on values 0..16, so most rows tie for the maximum: the first index wins, as in the CPU reference.
#[test]
fn argmax_rows_breaks_ties_at_the_first_index() {
    let Ok(gpu) = Gpu::new(0) else { eprintln!("skipping: no HIP device"); return };
    let g: &dyn Backend = &gpu;
    let (rows, n) = (64usize, 1000usize);
    let mut st = 77u32;
    let x: Vec<f32> = (0..rows * n).map(|_| { st = st.wrapping_mul(1664525).wrapping_add(1013904223); ((st >> 16) % 16) as f32 }).collect();
    let want: Vec<i32> = (0..rows).map(|r| {
        let row = &x[r * n..(r + 1) * n];
        let mut best = 0;
        for i in 1..n { if row[i] > row[best] { best = i; } }
        best as i32
    }).collect();
    assert!(want.iter().enumerate().any(|(r, &b)| x[r * n..(r + 1) * n].iter().filter(|&&v| v == x[r * n + b as usize]).count() > 1), "no row has a tie");
    let bx = g.alloc(4 * rows * n).unwrap();
    let bo = g.alloc(4 * rows).unwrap();
    g.put(&x, &bx, 0).unwrap();
    g.argmax_rows(bx.addr(), n, rows, bo.addr()).unwrap();
    g.sync().unwrap();
    let got: Vec<i32> = g.get(&bo, 0, rows).unwrap();
    assert_eq!(got, want);
}

/// `--backend hip` reaches this backend through `backend::open`, the path the CLI takes.
#[test]
fn opens_through_backend_open() {
    let Ok(b) = crate::backend::open(Some("hip"), 0) else { eprintln!("skipping: no HIP device"); return };
    assert_eq!(b.name(), "hip");
}

/// The backend opens again after a Vulkan device has come and gone. Each open is on its own thread, as the test
/// harness runs each test: closing Vulkan used to unload the HIP runtime no handle held, and the next `hipInit`
/// found no device.
#[test]
fn opens_again_after_vulkan_closes() {
    let open = || std::thread::spawn(|| Gpu::new(0).map(drop)).join().unwrap();
    if let Err(e) = open() { eprintln!("skipping: HIP unavailable: {e:#}"); return }
    let Ok(vk) = crate::backend::vulkan::Vk::new(0) else { eprintln!("skipping: no Vulkan device"); return };
    drop(vk);
    open().unwrap();
}

/// `norm_gate` with the quantize-to-int8 epilogue: the first kernel of the qwen35 attention layer, and the one
/// that faulted first on the card, so it gets its own comparison against the reference math.
#[test]
fn norm_gate_matches_the_reference() {
    let g = match Gpu::new(0) { Ok(g) => g, Err(e) => { eprintln!("skipping: HIP unavailable: {e:#}"); return } };
    let (heads, n) = (4usize, 128usize);
    let mut st = 12345u32;
    let mut rnd = || { st = st.wrapping_mul(1664525).wrapping_add(1013904223); (st >> 8) as f32 / 16777216.0 - 0.5 };
    let o: Vec<f32> = (0..heads * n).map(|_| rnd()).collect();
    let w: Vec<f32> = (0..n).map(|_| rnd() + 1.0).collect();
    let z: Vec<f32> = (0..heads * n).map(|_| rnd()).collect();
    let want: Vec<f32> = (0..heads).flat_map(|h| {
        let row = &o[h * n..(h + 1) * n];
        let ss: f32 = row.iter().map(|v| v * v).sum();
        let sc = 1.0 / (ss / n as f32 + 1e-6).sqrt();
        let silu = |v: f32| v / (1.0 + (-v).exp());
        (0..n).map(|i| row[i] * sc * w[i] * silu(z[h * n + i])).collect::<Vec<_>>()
    }).collect();
    let gx = g.alloc(4 * heads * n).unwrap();
    let gw = g.alloc(4 * n).unwrap();
    let gz = g.alloc(4 * heads * n).unwrap();
    let xq_bytes = heads * n + heads * n / 32 * 4;
    let gxq = g.alloc(xq_bytes).unwrap();
    let g: &dyn Backend = &g;
    g.put(&o, &gx, 0).unwrap();
    g.put(&w, &gw, 0).unwrap();
    g.put(&z, &gz, 0).unwrap();
    g.norm_gate(gx.addr(), gw.addr(), gz.addr(), n, heads, 1e-6).unwrap();
    g.sync().unwrap();
    eprintln!("plain norm_gate ok: {:?}", &g.get::<f32>(&gx, 0, 2).unwrap());
    g.put(&o, &gx, 0).unwrap();
    g.norm_gate_q(gx.addr(), gw.addr(), gz.addr(), n, heads, 1e-6, gxq.addr()).unwrap();
    g.sync().unwrap();
    let got: Vec<f32> = g.get(&gx, 0, heads * n).unwrap();
    let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(worst < 2e-5, "max |diff| = {worst}");
}

/// `gemm_dense` against a CPU product, both tile regimes: the 16-position warp tile (`SM`) the small shapes take
/// and the 32-position one, which is what the matrix-core path in `gemm_q` computes.
#[test]
fn gemm_dense_matches_cpu_in_both_tile_regimes() {
    let Ok(g) = Gpu::new(0) else { eprintln!("skipping: no HIP device"); return };
    for (rows, n, cols) in [(128usize, 64usize, 64usize), (8192, 128, 64)] {
        let mut st = 7u32;
        let mut rnd = || { st = st.wrapping_mul(1664525).wrapping_add(1013904223); (st >> 9) as f32 / 8388608.0 - 0.5 };
        let w: Vec<f32> = (0..rows * cols).map(|_| rnd()).collect();
        let x: Vec<f32> = (0..n * cols).map(|_| rnd()).collect();
        let mut want = vec![0f32; n * rows];
        for m in 0..n {
            for r in 0..rows {
                let mut a = 0f32;
                for k in 0..cols { a += x[m * cols + k] * w[r * cols + k]; }
                want[m * rows + r] = a;
            }
        }
        let gw = g.alloc(4 * rows * cols).unwrap();
        let gx = g.alloc(4 * n * cols).unwrap();
        let gy = g.alloc(4 * n * rows).unwrap();
        let g: &dyn Backend = &g;
        g.put(&w, &gw, 0).unwrap();
        g.put(&x, &gx, 0).unwrap();
        let t = GpuTensor::new(GgmlType::F32, rows, cols, gw);
        g.gemm_dense(&t, n, gx.addr(), cols, gy.addr(), rows, 0).unwrap();
        g.sync().unwrap();
        let got: Vec<f32> = g.get(&gy, 0, n * rows).unwrap();
        // A batch step's flag picks no other kernel here, so it gives the same bits. The host masks the flag off
        // (`act & 3`), so this call stores over y. If the flag ever reached the kernel as `act` 8, the kernel would add
        // to the ones and the bit comparison below would fail.
        g.put(&vec![1f32; n * rows], &gy, 0).unwrap();
        g.gemm_dense(&t, n, gx.addr(), cols, gy.addr(), rows, crate::backend::BATCHED).unwrap();
        g.sync().unwrap();
        let batched: Vec<f32> = g.get(&gy, 0, n * rows).unwrap();
        assert!(got.iter().zip(&batched).all(|(a, b)| a.to_bits() == b.to_bits()), "rows {rows}: BATCHED changed the result");
        let mut worst = 0f32;
        let mut at = 0;
        for i in 0..n * rows {
            let d = (got[i] - want[i]).abs();
            if d > worst { worst = d; at = i; }
        }
        // f32 products summed over 64 terms: a few ulps either way, and f16 inputs quantize harder, so compare by
        // relative error against the magnitude of the row's terms.
        assert!(worst < 1e-2 * cols as f32, "rows {rows}: max |diff| = {worst} at {at} (got {}, want {})", got[at], want[at]);
    }
}

/// The q8_0 cache row layout shared by the quantized-KV tests: `hd` int8 values plus one f16 scale per 32
/// values, quantized like `kv_put`: d = max|x|/127 per block, value round(x/d).
fn q8_rows(vals: &[f32], hd: usize) -> Vec<u16> {
    let words = hd / 2 + hd / 32;
    let mut c = vec![0u16; vals.len() / hd * words];
    for (r, row) in vals.chunks(hd).enumerate() {
        for b in 0..hd / 32 {
            let blk = &row[b * 32..b * 32 + 32];
            let d = blk.iter().fold(0f32, |m, x| m.max(x.abs())) / 127.0;
            c[r * words + hd / 2 + b] = half::f16::from_f32(d).to_bits();
            for (i, &x) in blk.iter().enumerate() {
                let q = if d == 0.0 { 0i8 } else { (x / d).round().clamp(-127.0, 127.0) as i8 };
                let v = b * 32 + i;
                c[r * words + v / 2] |= (q as u8 as u16) << ((v & 1) * 8);
            }
        }
    }
    c
}

/// The value `ldkv1_at` puts back on a q8_0 row: f16 of the int8 times the block scale.
fn q8_at(c: &[u16], row: usize, w: usize, hd: usize) -> f32 {
    let words = hd / 2 + hd / 32;
    let byte = ((c[row * words + w / 2] >> ((w & 1) * 8)) as u8) as i8;
    half::f16::from_f32(byte as f32 * half::f16::from_bits(c[row * words + hd / 2 + w / 32]).to_f32()).to_f32()
}

/// `attn_prefill_t` end to end (score product, causal softmax, P·V, the epilogue) against a CPU reference, at
/// head_dim 128 with three query tiles and five key tiles and at head_dim 256 (the HIP build's 16-key tiles).
/// A wrong lane/lane-staging mapping, a lost half of a fragment or a missing key shows up as a large per-element
/// difference on a specific query or head — which is how the transposed-V bug below was found — rather than as
/// the near-tie token flip a parity run sees.
#[test]
fn attn_prefill_matches_cpu() {
    use half::f16;
    let Ok(gpu) = Gpu::new(0) else { eprintln!("skipping: no HIP device"); return };
    let g: &dyn Backend = &gpu;
    let (nh, nkv) = (4usize, 2usize);
    let (km, vm) = (gpu.kv_k_mode, gpu.kv_v_mode);
    if km > 1 || vm > 1 { eprintln!("skipping: attn_prefill parity covers f16 and q8 caches"); return; }
    for (hd, t) in [(128usize, 130usize), (256, 70)] {
        let scale = 1.0 / (hd as f32).sqrt();
        let mut st = 99u32;
        let mut rnd = || { st = st.wrapping_mul(1664525).wrapping_add(1013904223); (st >> 9) as f32 / 8388608.0 - 0.5 };
        let q: Vec<f32> = (0..t * nh * hd).map(|_| rnd()).collect();
        let kvals: Vec<f32> = (0..t * nkv * hd).map(|_| rnd()).collect();
        let vvals: Vec<f32> = (0..t * nkv * hd).map(|_| rnd()).collect();
        let kh: Vec<u16> = if km == 1 { q8_rows(&kvals, hd) } else { kvals.iter().map(|x| f16::from_f32(*x).to_bits()).collect() };
        let vh: Vec<u16> = if vm == 1 { q8_rows(&vvals, hd) } else { vvals.iter().map(|x| f16::from_f32(*x).to_bits()).collect() };
        let half = |h: u16| f16::from_bits(h).to_f32();
        let kref = |j: usize, kvh: usize, d: usize| if km == 1 { q8_at(&kh, j * nkv + kvh, d, hd) } else { half(kh[(j * nkv + kvh) * hd + d]) };
        let vref = |j: usize, kvh: usize, d: usize| if vm == 1 { q8_at(&vh, j * nkv + kvh, d, hd) } else { half(vh[(j * nkv + kvh) * hd + d]) };
        // Reference: the kernel scales Q before rounding it to f16, sums in f32, rounds the weights to f16 to
        // feed P·V, and divides by the row sum at the end (`out = o * inv` with `inv = sc / den`).
        let mut want = vec![0f32; t * nh * hd];
        for h in 0..nh {
            let kvh = h / (nh / nkv);
            for ti in 0..t {
                let mut sc = vec![0f32; ti + 1];
                for (j, s) in sc.iter_mut().enumerate() {
                    let mut a = 0f32;
                    for d in 0..hd {
                        a += half(f16::from_f32(q[ti * nh * hd + h * hd + d] * scale).to_bits())
                            * kref(j, kvh, d);
                    }
                    *s = a;
                }
                let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let e: Vec<f32> = sc.iter().map(|s| (s - mx).exp()).collect();
                let den: f32 = e.iter().sum();
                for d in 0..hd {
                    let mut a = 0f32;
                    for (j, w) in e.iter().enumerate() {
                        a += half(f16::from_f32(w / den).to_bits()) * vref(j, kvh, d);
                    }
                    want[ti * nh * hd + h * hd + d] = a;
                }
            }
        }
        let gq = g.alloc(4 * q.len()).unwrap();
        let gk = g.alloc(2 * kh.len()).unwrap();
        let gv = g.alloc(2 * vh.len()).unwrap();
        let go = g.alloc(4 * q.len()).unwrap();
        let gs = g.alloc(4).unwrap();
        g.put(&q, &gq, 0).unwrap();
        g.put(&kh, &gk, 0).unwrap();
        g.put(&vh, &gv, 0).unwrap();
        g.put(&[0i32], &gs, 0).unwrap();
        g.attn_prefill_m(gq.addr(), gk.addr(), gv.addr(), 0, go.addr(), gs.addr(), t, nh, nkv, hd, scale, 0, 0, 0, 0).unwrap();
        g.sync().unwrap();
        let got: Vec<f32> = g.get(&go, 0, q.len()).unwrap();
        let mut worst = 0f32;
        let (mut at, mut gv_) = (0, 0f32);
        for i in 0..q.len() {
            let d = (got[i] - want[i]).abs();
            if d > worst { worst = d; at = i; gv_ = got[i]; }
        }
        eprintln!("hd {hd} T {t}: max |diff| = {worst:e} at {at} (row {}, head {}, d {}): got {gv_} want {}",
                  at / (nh * hd), (at / hd) % nh, at % hd, want[at]);
        assert!(worst < if km == 0 && vm == 0 { 5e-3 } else { 5e-2 }, "hd {hd}: max |diff| = {worst} at {at}");
    }
}

/// MLA prompt attention (`mla_attn` with several queries: `mla_attn_wmma` on WMMA cards) against an f64 reference
/// at GigaChat 4's shape (32 heads, rows of 576 = 512 latent + 64 rope, V the first 512): all positions up to the
/// query, a selected key list, split queries with a scale (`mla_prompt`'s form), and few queries, which split the
/// keys and go through `mla_combine`.
#[test]
fn mla_attn_prompt_matches_cpu() {
    use half::f16;
    let Ok(gpu) = Gpu::new(0) else { eprintln!("skipping: no HIP device"); return };
    let g: &dyn Backend = &gpu;
    let (nh, hd, vd) = (32usize, 576usize, 512usize);
    let mut st = 7u32;
    let mut rnd = || { st = st.wrapping_mul(1664525).wrapping_add(1013904223); (st >> 9) as f32 / 8388608.0 - 0.5 };
    let nk = 700;
    let kc: Vec<u16> = (0..nk * hd).map(|_| f16::from_f32(rnd()).to_bits()).collect();
    let half = |h: u16| f16::from_bits(h).to_f32() as f64;
    // (queries, selected keys a query or 0 for all up to it, split queries)
    for (nt, sel, split) in [(40usize, 0usize, false), (40, 300, false), (37, 0, true), (3, 0, true), (2, 500, false)] {
        let base = nk - nt;
        let qsc = if split { 0.07f32 } else { 1.0 };
        let qf: Vec<f32> = (0..nt * nh * hd).map(|_| rnd() * if split { 1.0 } else { 0.07 }).collect();
        let (idx, cnt): (Vec<u32>, Vec<i32>) = if sel > 0 {
            let mut idx = vec![0u32; nt * sel];
            for t in 0..nt { for j in 0..sel { idx[t * sel + j] = ((j * 7 + t * 13) % (base + t + 1)) as u32; } }
            (idx, vec![sel as i32; nt])
        } else { (vec![], (0..nt).map(|t| (base + t + 1) as i32).collect()) };
        let mut want = vec![0f64; nt * nh * vd];
        for t in 0..nt {
            let keys: Vec<usize> = (0..cnt[t] as usize).map(|j| if sel > 0 { idx[t * sel + j] as usize } else { j }).collect();
            for h in 0..nh {
                let qr = &qf[(t * nh + h) * hd..][..hd];
                let qh: Vec<f64> = qr.iter().map(|&v| f16::from_f32(v * qsc).to_f32() as f64).collect();
                let s: Vec<f64> = keys.iter().map(|&k| (0..hd).map(|d| qh[d] * half(kc[k * hd + d])).sum()).collect();
                let mx = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let e: Vec<f64> = s.iter().map(|v| (v - mx).exp()).collect();
                let den: f64 = e.iter().sum();
                for d in 0..vd {
                    want[(t * nh + h) * vd + d] = keys.iter().zip(&e).map(|(&k, w)| w * half(kc[k * hd + d])).sum::<f64>() / den;
                }
            }
        }
        // Split form: the first vd dims a (query, head) in q, rows vd apart; the rest from the start of a qp row, rows
        // qps = hd apart (`mla_prompt` points qp at the rope part of its query rows).
        let (qbuf, qpbuf): (Vec<f32>, Vec<f32>) = if split {
            (qf.chunks_exact(hd).flat_map(|r| r[..vd].to_vec()).collect(), qf.chunks_exact(hd).flat_map(|r| { let mut v = r[vd..].to_vec(); v.resize(hd, 0.0); v }).collect())
        } else { (qf.clone(), vec![]) };
        let gq = g.alloc(4 * qbuf.len()).unwrap();
        let gqp = g.alloc(4 * qpbuf.len().max(1)).unwrap();
        let gk = g.alloc(2 * kc.len()).unwrap();
        let gi = g.alloc(4 * idx.len().max(1)).unwrap();
        let gc = g.alloc(4 * nt).unwrap();
        let go = g.alloc(4 * want.len()).unwrap();
        g.put(&qbuf, &gq, 0).unwrap();
        if split { g.put(&qpbuf, &gqp, 0).unwrap(); }
        g.put(&kc, &gk, 0).unwrap();
        if sel > 0 { g.put(&idx, &gi, 0).unwrap(); }
        g.put(&cnt, &gc, 0).unwrap();
        let (qp, qps) = if split { (gqp.addr(), hd) } else { (0, 0) };
        g.mla_attn(gq.addr(), gk.addr(), if sel > 0 { gi.addr() } else { 0 }, gc.addr(), go.addr(), nt, nh, hd, vd, sel,
                   *cnt.iter().max().unwrap() as usize, qp, qps, qsc).unwrap();
        g.sync().unwrap();
        let got: Vec<f32> = g.get(&go, 0, want.len()).unwrap();
        let scale = want.iter().fold(0f64, |a, &v| a.max(v.abs()));
        let worst = got.iter().zip(&want).map(|(&a, &b)| (a as f64 - b).abs()).fold(0f64, f64::max);
        eprintln!("nt {nt} sel {sel} split {split}: max |diff| {worst:e} of max |want| {scale:e}");
        assert!(worst < 1e-3, "nt {nt} sel {sel} split {split}: max |diff| {worst} (max |want| {scale})");
    }
}

/// The vision-encoder kernels against the CPU encoder's maths: layer norm, bias with SiLU, the Qwen3-VL RoPE and the
/// unmasked attention, on a 10x8-patch grid (2x2 merge blocks, 80 tokens: three key tiles, the last partial) with 5 heads of 72.
#[test]
fn vit_ops_match_cpu() {
    let Ok(gpu) = Gpu::new(0) else { eprintln!("skipping: no HIP device"); return };
    let g: &dyn Backend = &gpu;
    let (mx, my, m, nh, hd) = (5usize, 4usize, 2usize, 5usize, 72usize);
    let n = mx * my * m * m;
    let mut st = 5u32;
    let mut rnd = || { st = st.wrapping_mul(1664525).wrapping_add(1013904223); (st >> 9) as f32 / 8388608.0 - 0.5 };
    let put = |v: &[f32]| { let b = g.alloc(4 * v.len()).unwrap(); g.put(v, &b, 0).unwrap(); b };
    let close = |name: &str, got: &[f32], want: &[f64], tol: f64| {
        let scale = want.iter().fold(0f64, |a, w| a.max(w.abs()));
        let worst = got.iter().zip(want).fold(0f64, |a, (g, w)| a.max((*g as f64 - w).abs()));
        eprintln!("{name}: max |diff| {worst:e} of {scale:e}");
        assert!(worst <= tol * scale.max(1.0), "{name}: max |diff| {worst} of {scale}");
    };
    // layer norm
    let (rows, d) = (7usize, 1152usize);
    let x: Vec<f32> = (0..rows * d).map(|_| 3.0 * rnd() + 0.5).collect();
    let (w, b): (Vec<f32>, Vec<f32>) = ((0..d).map(|_| 1.0 + rnd()).collect(), (0..d).map(|_| rnd()).collect());
    let (gx, gw, gb, go) = (put(&x), put(&w), put(&b), g.alloc(4 * rows * d).unwrap());
    g.vit_norm(gx.addr(), go.addr(), gw.addr(), gb.addr(), rows, d, 1e-6).unwrap();
    g.sync().unwrap();
    let want: Vec<f64> = (0..rows * d).map(|i| {
        let r = &x[i / d * d..i / d * d + d];
        let mean = r.iter().map(|&v| v as f64).sum::<f64>() / d as f64;
        let var = r.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / d as f64;
        (x[i] as f64 - mean) / (var + 1e-6).sqrt() * w[i % d] as f64 + b[i % d] as f64
    }).collect();
    close("vit_norm", &g.get::<f32>(&go, 0, rows * d).unwrap(), &want, 1e-5);
    // bias + SiLU, rows 300 floats apart over 260 columns
    let (rows, stride, cols) = (5usize, 300usize, 260usize);
    let y: Vec<f32> = (0..rows * stride).map(|_| 4.0 * rnd()).collect();
    let bias: Vec<f32> = (0..cols).map(|_| rnd()).collect();
    let (gy, gbias) = (put(&y), put(&bias));
    g.vit_bias(gy.addr(), stride, gbias.addr(), rows, cols, 4).unwrap();
    g.sync().unwrap();
    let got: Vec<f32> = g.get(&gy, 0, rows * stride).unwrap();
    let want: Vec<f64> = (0..rows * stride).map(|i| {
        let (r, c) = (i / stride, i % stride);
        if c >= cols { return y[i] as f64 }
        let v = (y[r * stride + c] + bias[c]) as f64;
        v / (1.0 + (-v).exp())
    }).collect();
    close("vit_bias silu", &got, &want, 1e-5);
    // RoPE
    let x: Vec<f32> = (0..n * nh * hd).map(|_| 2.0 * rnd()).collect();
    let gx = put(&x);
    g.vit_rope(gx.addr(), n, nh, hd, m, mx, 10000.0).unwrap();
    g.sync().unwrap();
    let mut want = x.clone();
    for t in 0..n {
        let (dx, dy, blk) = (t % m, (t / m) % m, t / (m * m));
        let (px, py) = ((blk % mx) * m + dx, (blk / mx) * m + dy);
        for h in 0..nh { let o = (t * nh + h) * hd; crate::cpu::ops::rope_vision(&mut want[o..o + hd], py as i32, px as i32, 10000.0); }
    }
    close("vit_rope", &g.get::<f32>(&gx, 0, n * nh * hd).unwrap(), &want.iter().map(|&v| v as f64).collect::<Vec<_>>(), 1e-4);
    // attention
    let sz = n * nh * hd;
    let (q, k, v): (Vec<f32>, Vec<f32>, Vec<f32>) = ((0..sz).map(|_| rnd()).collect(), (0..sz).map(|_| rnd()).collect(), (0..sz).map(|_| rnd()).collect());
    let (gq, gk, gv, go) = (put(&q), put(&k), put(&v), g.alloc(4 * sz).unwrap());
    let scale = 1.0 / (hd as f32).sqrt();
    g.vit_attn(gq.addr(), gk.addr(), gv.addr(), go.addr(), n, nh, hd, scale).unwrap();
    g.sync().unwrap();
    let mut want = vec![0f64; sz];
    for h in 0..nh {
        for i in 0..n {
            let s: Vec<f64> = (0..n).map(|j| (0..hd).map(|d| q[(i * nh + h) * hd + d] as f64 * k[(j * nh + h) * hd + d] as f64).sum::<f64>() * scale as f64).collect();
            let mx_ = s.iter().cloned().fold(f64::MIN, f64::max);
            let e: Vec<f64> = s.iter().map(|x| (x - mx_).exp()).collect();
            let z: f64 = e.iter().sum();
            for d in 0..hd { want[(i * nh + h) * hd + d] = (0..n).map(|j| e[j] / z * v[(j * nh + h) * hd + d] as f64).sum(); }
        }
    }
    close("vit_attn", &g.get::<f32>(&go, 0, sz).unwrap(), &want, 1e-4);
}

/// Lightning-indexer scores (64 heads of 128) against an f64 reference: a prompt with partial query and key tiles,
/// and two decode queries (`idx_score_dec`). Only the scores a query reads are compared: keys up to its own
/// position.
#[test]
fn idx_score_matches_cpu() {
    let Ok(gpu) = Gpu::new(0) else { eprintln!("skipping: no HIP device"); return };
    let g: &dyn Backend = &gpu;
    let (nh, hd) = (64usize, 128usize);
    let mut st = 11u32;
    let mut rnd = || { st = st.wrapping_mul(1664525).wrapping_add(1013904223); (st >> 9) as f32 / 8388608.0 - 0.5 };
    for (nt, nk, tol) in [(70usize, 300usize, 1e-5f64), (2, 333, 1e-5)] {
        let q: Vec<f32> = (0..nt * nh * hd).map(|_| 2.0 * rnd()).collect();
        let w: Vec<f32> = (0..nt * nh).map(|_| rnd() / 8.0).collect();
        let k: Vec<f32> = (0..nk * hd).map(|_| 2.0 * rnd()).collect();
        let (gq, gw, gk, go) = (g.alloc(4 * q.len()).unwrap(), g.alloc(4 * w.len()).unwrap(), g.alloc(4 * k.len()).unwrap(), g.alloc(4 * nt * nk).unwrap());
        g.put(&q, &gq, 0).unwrap();
        g.put(&w, &gw, 0).unwrap();
        g.put(&k, &gk, 0).unwrap();
        g.idx_score(gq.addr(), gw.addr(), gk.addr(), go.addr(), nt, nk, nh, hd).unwrap();
        g.sync().unwrap();
        let got: Vec<f32> = g.get(&go, 0, nt * nk).unwrap();
        let (mut worst, mut scale) = (0f64, 0f64);
        for t in 0..nt {
            for j in 0..=(nk - nt + t) {
                let want: f64 = (0..nh).map(|h| {
                    let d: f64 = (0..hd).map(|i| q[(t * nh + h) * hd + i] as f64 * k[j * hd + i] as f64).sum();
                    d.max(0.0) * w[t * nh + h] as f64
                }).sum();
                scale = scale.max(want.abs());
                worst = worst.max((got[t * nk + j] as f64 - want).abs());
            }
        }
        eprintln!("nt {nt} nk {nk}: max |diff| {worst:e} of max |score| {scale:e}");
        assert!(worst <= tol * scale, "nt {nt} nk {nk}: max |diff| {worst} of {scale}");
    }
}

/// `attn_prefill_t` with a QSA block mask, against the dense kernel run on the keys the mask keeps. The mask drops
/// the same 4-key blocks for every row, so taking those keys (and the query rows at their positions) out of Q, K
/// and V gives a dense problem whose causal rows see exactly what the masked rows see. Rows below the first
/// dropped block see an unchanged set; rows past it see the kept keys only. The dropped blocks sit in odd 16-key
/// tiles at head_dim 256 (the HIP build's tile depth), where the mask byte must be read relative to the tile.
#[test]
fn attn_prefill_mask_matches_dense_on_kept_keys() {
    use half::f16;
    let Ok(gpu) = Gpu::new(0) else { eprintln!("skipping: no HIP device"); return };
    if gpu.kv_k_mode != 0 || gpu.kv_v_mode != 0 { eprintln!("skipping: the mask test stages f16-shaped KV rows"); return; }
    let g: &dyn Backend = &gpu;
    let (nh, nkv, t) = (4usize, 2usize, 200usize);
    // Blocks 8 (keys 32..35, an even 16-key tile), 13 (keys 52..55, odd tile k0 48) and 37 (keys 148..151, odd
    // tile k0 144, mask word 1).
    let drop = [8usize, 13, 37];
    let kept: Vec<usize> = (0..t).filter(|p| !drop.contains(&(p >> 2))).collect();
    let tc = kept.len();
    let mw = t.div_ceil(128) + 1;  // one spare word, so a wrong row stride shows
    let rows = t.div_ceil(64) * 64;  // the kernel reads mask rows for the query tile padding too
    let mut mask = vec![!0u32; rows * mw];
    for r in 0..rows {
        for &b in &drop { mask[r * mw + (b >> 5)] &= !(1u32 << (b & 31)); }
    }
    let mut fails = Vec::new();
    for hd in [128usize, 256] {
        let scale = 1.0 / (hd as f32).sqrt();
        let mut st = 7u32;
        let mut rnd = || { st = st.wrapping_mul(1664525).wrapping_add(1013904223); (st >> 9) as f32 / 8388608.0 - 0.5 };
        let q: Vec<f32> = (0..t * nh * hd).map(|_| rnd()).collect();
        let kh: Vec<u16> = (0..t * nkv * hd).map(|_| f16::from_f32(rnd()).to_bits()).collect();
        let vh: Vec<u16> = (0..t * nkv * hd).map(|_| f16::from_f32(rnd()).to_bits()).collect();
        let pick = |src: &[u16], w: usize| -> Vec<u16> { kept.iter().flat_map(|&p| src[p * w..(p + 1) * w].iter().copied()).collect() };
        let qc: Vec<f32> = kept.iter().flat_map(|&p| q[p * nh * hd..(p + 1) * nh * hd].iter().copied()).collect();
        let (kc, vc) = (pick(&kh, nkv * hd), pick(&vh, nkv * hd));
        let run = |q: &[f32], k: &[u16], v: &[u16], n: usize, qm: &[u32]| -> Vec<f32> {
            let gq = g.alloc(4 * q.len()).unwrap();
            let gk = g.alloc(2 * k.len()).unwrap();
            let gv = g.alloc(2 * v.len()).unwrap();
            let go = g.alloc(4 * q.len()).unwrap();
            let gs = g.alloc(4).unwrap();
            let gm = g.alloc(4 * qm.len().max(1)).unwrap();
            g.put(q, &gq, 0).unwrap();
            g.put(k, &gk, 0).unwrap();
            g.put(v, &gv, 0).unwrap();
            g.put(&[0i32], &gs, 0).unwrap();
            let (qma, mwa) = if qm.is_empty() { (0, 0) } else { g.put(qm, &gm, 0).unwrap(); (gm.addr(), mw) };
            g.attn_prefill_m(gq.addr(), gk.addr(), gv.addr(), 0, go.addr(), gs.addr(), n, nh, nkv, hd, scale, qma, mwa, 0, 0).unwrap();
            g.sync().unwrap();
            g.get(&go, 0, q.len()).unwrap()
        };
        let dense = run(&q, &kh, &vh, t, &[]);
        let all = run(&q, &kh, &vh, t, &vec![!0u32; rows * mw]);
        let masked = run(&q, &kh, &vh, t, &mask);
        let want = run(&qc, &kc, &vc, tc, &[]);
        // An all-kept mask takes the same path as no mask: bitwise.
        let same = dense.iter().zip(&all).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        if same > 0 { fails.push(format!("hd {hd}: all-kept mask differs from qm = 0 in {same} values")); }
        let mut worst = 0f32;
        for (ci, &p) in kept.iter().enumerate() {
            let w = nh * hd;
            let d = masked[p * w..(p + 1) * w].iter().zip(&want[ci * w..(ci + 1) * w]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            worst = worst.max(d);
            if d > 5e-3 {
                eprintln!("hd {hd} row {p} (16-key tile {}, sees {} dropped blocks): max |diff| = {d:e}", p / 16,
                          drop.iter().filter(|&&b| 4 * b <= p).count());
            }
        }
        eprintln!("hd {hd}: masked vs dense-on-kept-keys max |diff| = {worst:e}");
        if worst >= 5e-3 { fails.push(format!("hd {hd}: masked rows differ from the dense reference by {worst}")); }
    }
    assert!(fails.is_empty(), "{fails:?}");
}

/// The decode attention's two regimes on one set of inputs. `attn_decode_gqa` (from `ATT_GQA_MIN` on) reads each
/// K/V row once for G query heads; `attn_decode` serves one head a block. Both are the same fp32 dots over the same
/// rows, so the GQA output must match the one-head output to f32 noise at any depth; this test exists because the
/// DFlash2 drafter (nh 32, nkv 8, G 4, hd 128) produced garbage above 2048 positions through the GQA path.
#[test]
fn attn_decode_gqa_matches_one_head_above_the_switch() {
    let Ok(gpu) = Gpu::new(0) else { eprintln!("skipping: no HIP device"); return };
    let g: &dyn Backend = &gpu;
    let q8 = crate::backend::cuda::kv_q8();
    let (nh, nkv, hd) = (32usize, 8usize, 128usize);
    let scale = 1.0 / (hd as f32).sqrt();
    let mut st = 11u32;
    let mut rnd = || { st = st.wrapping_mul(1664525).wrapping_add(1013904223); (st >> 9) as f32 / 8388608.0 - 0.5 };
    for &depth in &[1500usize, 2100, 5000] {
        let rows = depth + 8;
        let row_w = if q8 { hd * 17 / 32 } else { hd };
        let mk = |rnd: &mut dyn FnMut() -> f32| -> Vec<u16> {
            let mut v = vec![0u16; rows * nkv * row_w];
            for r in 0..rows * nkv {
                if q8 {
                    for b in 0..hd / 32 {
                        v[r * row_w + hd / 2 + b] = half::f16::from_f32((rnd().abs() + 0.05) * 0.01).to_bits();
                        for i in 0..16 {
                            // Two signed bytes a word, the even element low: both halves of the layout.
                            let (lo, hi) = ((rnd() * 25.0) as i8 as u8, (rnd() * 25.0) as i8 as u8);
                            v[r * row_w + b * 16 + i] = lo as u16 | (hi as u16) << 8;
                        }
                    }
                } else {
                    for d in 0..hd { v[r * row_w + d] = half::f16::from_f32(rnd() * 0.1).to_bits(); }
                }
            }
            v
        };
        let kc = mk(&mut rnd);
        let vc = mk(&mut rnd);
        let pos = depth - 1;
        let mut outs = Vec::new();
        // One query for both regimes, so they differ only in the kernel.
        let q: Vec<f32> = (0..nh * hd).map(|_| rnd()).collect();
        for gq_min in [i32::MAX, 0] {
            let gq = g.alloc(4 * q.len()).unwrap();
            let gk = g.alloc(2 * kc.len()).unwrap();
            let gv = g.alloc(2 * vc.len()).unwrap();
            // One split covers every case: ATT_SPLITS_1 (16) below the switch and ATT_SPLITS (32) above it, so the
            // merge reads whatever the kernel wrote (a 16-split buffer under a 32-split merge reads as zeros).
            let ns = 32;
            let gp = g.alloc(4 * nh * ns * (hd + 2)).unwrap();
            let go = g.alloc(4 * q.len()).unwrap();
            let gs = g.alloc(8).unwrap();
            g.put(&q, &gq, 0).unwrap();
            g.put(&kc, &gk, 0).unwrap();
            g.put(&vc, &gv, 0).unwrap();
            g.put(&[pos as i32, 0], &gs, 0).unwrap();
            let zero = vec![0f32; nh * ns * (hd + 2)];
            g.put(&zero, &gp, 0).unwrap();
            g.attn_decode_gq(gq.addr(), gk.addr(), gv.addr(), 0, go.addr(), gp.addr(), gs.addr(), nh, nkv, hd, scale, gq_min, 1, 0, 0).unwrap();
            g.sync().unwrap();
            outs.push(g.get::<f32>(&go, 0, q.len()).unwrap());
        }
        let d = outs[0].iter().zip(&outs[1]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let mag = outs[0].iter().map(|v| v.abs()).fold(0f32, f32::max);
        eprintln!("depth {depth}: one-head vs gqa max |diff| = {d:e}, max |out| = {mag:e}");
        assert!(d < 1e-4 * mag.max(1.0), "depth {depth}: the two decode-attention regimes disagree: {d:e} against |out| {mag:e}");
    }
}

/// `attn_prefill_gather` on the device against an fp32 CPU reference computed from the same q8 cache words: the
/// q8 dequant (`ldkv`'s M == 1: q * d rounded once to f16), fp32 dots over ascending dims and ascending cells, and
/// the softmax's rescale. The gather's claim is exactly that order, so the gate is tight (1e-4, f32 noise). The
/// masked tile path is run on the same inputs only to print the gap: it rounds q and the softmax weights to f16
/// (its own masked and unmasked branches differ by the same amount), so bit-exact parity with it is not a
/// property a plain-fp32 gather can have; see the line below.
#[test]
fn attn_prefill_gather_matches() {
    let Ok(gpu) = Gpu::new(0) else { eprintln!("skipping: no HIP device"); return };
    // (heads, KV heads, positions before the chunk, output gate): the first chunk at G 12, the kernel's smallest
    // and largest query groups, and a later chunk (step 40, so dense rows count step + qi + 1) with the q gate.
    for (nh, nkv, step0, gated) in [(24, 2, 0, false), (16, 16, 0, false), (8, 4, 40, true), (32, 2, 40, true)] {
        gather_case(&gpu, nh, nkv, step0, gated, 1.0, &[]);
    }
}


/// `lens`: when not empty, row r's cell list is cut to `lens[r % lens.len()]` cells (rows too short keep theirs). A
/// cut can end inside a 4-cell block, which the tile path's mask cannot express, so its printed difference is large
/// there; the assertion is against the fp32 reference on the same cells.
#[allow(clippy::too_many_arguments)]
fn gather_case(gpu: &Gpu, nh: usize, nkv: usize, step0: usize, gated: bool, qscale: f32, lens: &[usize]) {
    let g: &dyn Backend = gpu;
    // The cache layout is the build's: the gather and the reference both read it back through ldkv's matching
    // branch.
    let q8 = crate::backend::cuda::kv_q8();
    let (hd, t) = (256usize, 64usize);
    let scale = 1.0 / (hd as f32).sqrt();
    let mut st = 7u32 + (nh * 131 + step0) as u32;
    let mut rnd = || { st = st.wrapping_mul(1664525).wrapping_add(1013904223); (st >> 9) as f32 / 8388608.0 - 0.5 };
    let q: Vec<f32> = (0..t * nh * hd).map(|_| qscale * rnd()).collect();
    // The gate rows as prefill lays them out: per head hd query values, then hd gate values.
    let qg: Vec<f32> = if gated { (0..t * nh * 2 * hd).map(|_| 4.0 * rnd()).collect() } else { vec![] };
    let rows = (step0 + t) * nkv;
    let row_w = if q8 { hd * 17 / 32 } else { hd };
    let mut kc = vec![0u16; rows * row_w];
    let mut vc = vec![0u16; rows * row_w];
    for dst in [&mut kc, &mut vc] {
        for r in 0..rows {
            if q8 {
                for b in 0..hd / 32 {
                    dst[r * row_w + hd / 2 + b] = half_q8((rnd().abs() + 0.05) * 0.01);
                    for i in 0..16 {
                        // Two signed bytes a word, the even element low: both halves of the layout.
                        let (lo, hi) = ((rnd() * 25.0) as i8 as u8, (rnd() * 25.0) as i8 as u8);
                        dst[r * row_w + b * 16 + i] = lo as u16 | (hi as u16) << 8;
                    }
                }
            } else {
                for d in 0..hd { dst[r * row_w + d] = half_q8(rnd() * 0.1); }
            }
        }
    }
    let h2 = |buf: &[u16], r: usize, kh: usize, d: usize| -> f32 {
        let row = (r * nkv + kh) * row_w;
        if q8 {
            let sc = half::f16::from_bits(buf[row + hd / 2 + d / 32]).to_f32();
            let w = buf[row + (d / 32) * 16 + ((d % 32) / 2)];
            let qv = if d & 1 == 0 { (w & 0xff) as i8 } else { (w >> 8) as i8 };
            half::f16::from_f32(qv as f32 * sc).to_f32()
        } else { half::f16::from_bits(buf[row + d]).to_f32() }
    };
    // Cell lists of row r (position step0 + r): whole 4-cell blocks (the mask's granularity), ascending, up to
    // sst's 2052 cells; block 0 stays so no row has an empty list (qsa_select never writes one).
    let sst = 1 + 2052 + 4;
    let mw = (step0 + t).div_ceil(128);  // one mask word a 32 blocks of 4 cells
    let mut sel = vec![0i32; t * sst];
    for r in 0..t {
        let p = (step0 + r) as i32;
        if r % 16 == 15 { sel[r * sst] = -1; continue; }  // a dense row (qsa_select's count -1)
        let cells: Vec<i32> = (0..=p / 4).filter(|&b| b == 0 || b % 5 != 0)
            .flat_map(|b| [4 * b, 4 * b + 1, 4 * b + 2, 4 * b + 3]).filter(|&c| c <= p).take(lens.get(r % lens.len().max(1)).copied().unwrap_or(2052)).collect();
        sel[r * sst] = cells.len() as i32;
        sel[r * sst + 1..r * sst + 1 + cells.len()].copy_from_slice(&cells);
    }
    // CPU reference: fp32 dots in the gather's order, then the online softmax's final normalization and the gate.
    let mut cpu = vec![0f32; q.len()];
    for r in 0..t {
        let dense = sel[r * sst] < 0;
        let n = if dense { step0 + r + 1 } else { sel[r * sst] as usize };
        let own: Vec<i32> = (0..=(step0 + r) as i32).collect();
        let cells: &[i32] = if dense { &own } else { &sel[r * sst + 1..r * sst + 1 + n] };
        for h in 0..nh {
            let kh = h / (nh / nkv);
            let qrow = &q[r * nh * hd + h * hd..r * nh * hd + (h + 1) * hd];
            let mut sc = vec![0f32; n];
            for (j, &c) in cells.iter().enumerate() {
                let mut a = 0f32;
                for d in 0..hd { a += qrow[d] * h2(&kc, c as usize, kh, d); }
                sc[j] = a * scale;
            }
            let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = sc.iter().map(|&s| (s - mx).exp()).collect();
            let den: f32 = e.iter().sum();
            for d in 0..hd {
                let mut a = 0f32;
                for (j, &c) in cells.iter().enumerate() { a += e[j] * h2(&vc, c as usize, kh, d); }
                let gate = if gated { 1.0 / (1.0 + (-qg[r * nh * 2 * hd + h * 2 * hd + hd + d]).exp()) } else { 1.0 };
                cpu[r * nh * hd + h * hd + d] = a / den * gate;
            }
        }
    }
    let (gq, gk, gv) = (g.alloc(4 * q.len()).unwrap(), g.alloc(2 * kc.len()).unwrap(), g.alloc(2 * vc.len()).unwrap());
    let (go, gsel) = (g.alloc(4 * q.len()).unwrap(), g.alloc(4 * sel.len()).unwrap());
    let gs = g.alloc(4).unwrap();
    let gg = g.alloc(4 * qg.len().max(1)).unwrap();
    g.put(&q, &gq, 0).unwrap();
    g.put(&kc, &gk, 0).unwrap();
    g.put(&vc, &gv, 0).unwrap();
    g.put(&sel, &gsel, 0).unwrap();
    g.put(&[step0 as i32], &gs, 0).unwrap();
    if gated { g.put(&qg, &gg, 0).unwrap(); }
    let qga = if gated { gg.addr() } else { 0 };
    gpu.attn_prefill_gather(gq.addr(), gk.addr(), gv.addr(), qga, go.addr(), gs.addr(), t, nh, nkv, hd, scale, gsel.addr(), sst).unwrap();
    g.sync().unwrap();
    let gather: Vec<f32> = g.get(&go, 0, q.len()).unwrap();
    // The same launch again must give the same bits (no race on the shared tiles).
    for _ in 0..3 {
        gpu.attn_prefill_gather(gq.addr(), gk.addr(), gv.addr(), qga, go.addr(), gs.addr(), t, nh, nkv, hd, scale, gsel.addr(), sst).unwrap();
        g.sync().unwrap();
        let again: Vec<f32> = g.get(&go, 0, q.len()).unwrap();
        let diff = gather.iter().zip(&again).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        assert_eq!(diff, 0, "G {} step {step0}: a second launch changed {diff} of {} outputs", nh / nkv, q.len());
    }
    let rel = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    // The masked tile path on the same cells (mask bits for their 4-cell blocks), for the printed comparison.
    let mut mask = vec![0u32; t.next_multiple_of(64) * mw];
    for r in 0..t {
        if sel[r * sst] < 0 { for c in 0..=step0 + r { mask[r * mw + (c >> 7)] |= 1u32 << ((c >> 2) & 31); } continue; }
        for j in 0..sel[r * sst] as usize { let c = sel[r * sst + 1 + j] as usize; mask[r * mw + (c >> 7)] |= 1u32 << ((c >> 2) & 31); }
    }
    let (gm, gt) = (g.alloc(4 * mask.len()).unwrap(), g.alloc(4 * q.len()).unwrap());
    g.put(&mask, &gm, 0).unwrap();
    g.attn_prefill_m(gq.addr(), gk.addr(), gv.addr(), qga, gt.addr(), gs.addr(), t, nh, nkv, hd, scale, gm.addr(), mw, 0, 0).unwrap();
    g.sync().unwrap();
    let tile: Vec<f32> = g.get(&gt, 0, q.len()).unwrap();
    let (wg, wt) = (rel(&gather, &cpu), rel(&tile, &cpu));
    // The WMMA kernel runs on f16 and q8 caches; the other modes took the scalar kernel and its bound.
    eprintln!("qscale {qscale} lens {lens:?} G {} step {step0} gate {gated}: gather vs the fp32 reference: {:e}; the f16-rounded tile path vs it: {:e}; gather vs tile: {:e}",
              nh / nkv, wg, wt, rel(&gather, &tile));
    assert!(wg < 1e-4, "G {} step {step0} gate {gated}: gather vs the fp32 reference: max |diff| = {wg} (the tile path is {wt})", nh / nkv);
}

fn half_q8(f: f32) -> u16 { half::f16::from_f32(f).to_bits() }

/// The desktop's VRAM is found on the card the device runs on, through its PCI address, and through the VRAM
/// size when no card has the address.
#[test]
fn recent_frees_count_a_second_back() {
    let f = RecentFrees::default();
    f.note(100);  // under the minimum: not kept
    f.note(2 << 20);
    f.note(3 << 20);
    let now = std::time::Instant::now();
    assert_eq!(f.sum_at(now), 5 << 20);
    assert_eq!(f.sum_at(now + std::time::Duration::from_millis(1500)), 0, "older than the window: dropped");
    assert_eq!(f.sum_at(now), 0, "dropped for good");
}

#[test]
fn drm_free_finds_the_device_by_its_pci_address() {
    let g = match Gpu::new(0) {
        Ok(g) => g,
        Err(e) => { eprintln!("skipping: HIP unavailable: {e:#}"); return; }
    };
    let Some(bus) = g.pci.clone() else { eprintln!("skipping: no PCI address from the runtime"); return };
    let (mut free, mut total) = (0usize, 0usize);
    g.hip.check(unsafe { (g.hip.mem_get_info)(&mut free, &mut total) }, "hipMemGetInfo").unwrap();
    let drm = drm_free(total, Some(&bus)).unwrap_or_else(|| panic!("no amdgpu card at {bus} in /sys/class/drm"));
    eprintln!("{bus}: {:.2} GB free by the driver, {:.2} GB by HIP", drm as f64 / 1e9, free as f64 / 1e9);
    assert!(drm <= total);
    // The same card in another PCI function, which no card has: the size match finds the card.
    let other = format!("{}{}", &bus[..bus.len() - 1], if bus.ends_with('7') { '6' } else { '7' });
    let by_size = drm_free(total, Some(&other)).expect("the VRAM size finds the card when no card has the address");
    assert!(by_size.abs_diff(drm) < 256 << 20, "{other}: {by_size} free, {bus}: {drm}");
}

/// The generated source compiles for this device through hiprtc (the CUDA source with `STRATA_HIP` taken).
#[test]
fn hiprtc_compiles_the_kernels() {
    let Ok(rtc) = ffi::Rtc::get() else {
        eprintln!("skipping: no hiprtc");
        return;
    };
    let Ok(hip) = ffi::Hip::open() else {
        eprintln!("skipping: no HIP runtime");
        return;
    };
    let arch = hip.arch(0).unwrap();
    rtc.compile(&source(0, 0, true), "kernels.cu", &arch, &[]).expect("hiprtc compiles kernels.cu for the device");
}

/// The gfx11 (RDNA3) WMMA branch compiles, whatever card is present: its intrinsics, operand width and
/// `STRATA_WMMA_ROW` layout differ from gfx12's. Numerics on gfx11 need an RDNA3 card to check.
#[test]
fn hiprtc_compiles_the_kernels_for_gfx11() {
    let Ok(rtc) = ffi::Rtc::get() else {
        eprintln!("skipping: no hiprtc");
        return;
    };
    rtc.compile(&source(0, 0, true), "kernels.cu", "gfx1100", &[]).expect("hiprtc compiles kernels.cu for gfx1100");
}

/// Inkling 2 mini expert GEMV shapes (gate/up IQ2_XS 2304x2304, down IQ4_NL 2304x1152, 8 experts a token), queued
/// back to back, plus a dtod reference. `STRATA_BENCH_DEVICE` picks the card (default 0).
#[test]
#[ignore]
fn bench_moe_gemv_shapes() {
    let dev: usize = std::env::var("STRATA_BENCH_DEVICE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let Ok(g) = Gpu::new(dev) else { eprintln!("skipping: no HIP device {dev}"); return };
    let b: &dyn Backend = &g;
    let mut st = 12345u32;
    let mut rnd = move || { st = st.wrapping_mul(1664525).wrapping_add(1013904223); (st >> 13) as u8 };
    let a = g.alloc(256 << 20).unwrap();
    let bb = g.alloc(256 << 20).unwrap();
    for _ in 0..3 { b.dtod(&a, 0, &bb, 0, 256 << 20).unwrap(); }
    g.sync().unwrap();
    let t = std::time::Instant::now();
    for _ in 0..8 { b.dtod(&a, 0, &bb, 0, 256 << 20).unwrap(); }
    g.sync().unwrap();
    eprintln!("dtod reference: {:.1} GB/s", 2.0 * (256 << 20) as f64 * 8.0 / t.elapsed().as_secs_f64() / 1e9);
    let k = 8usize;
    for (ty, cols, experts) in [(GgmlType::IQ2XS, 2304usize, 16usize), (GgmlType::IQ2XS, 2304, 64),
                                (GgmlType::IQ4NL, 1152, 16), (GgmlType::IQ4NL, 1152, 64)] {
        let (rows, launches) = (2304usize, 300usize);
        let stride = ty.row_bytes(cols as u64) * rows;
        let gw = g.alloc(stride * experts).unwrap();
        let bytes: Vec<u8> = (0..stride * experts).map(|_| rnd()).collect();
        b.htod(&bytes, &gw, 0).unwrap();
        let ids: Vec<i32> = (0..k).map(|i| ((i * 5 + 1) % experts) as i32).collect();
        let x: Vec<f32> = (0..k * cols).map(|_| (rnd() as f32) / 255.0 - 0.5).collect();
        let gi = g.alloc(4 * k).unwrap();
        let gx = g.alloc(4 * k * cols).unwrap();
        let gy = g.alloc(4 * k * rows).unwrap();
        b.put(&ids, &gi, 0).unwrap();
        b.put(&x, &gx, 0).unwrap();
        let go = || b.moe_gemv(ty, rows, cols, gw.addr(), stride, gi.addr(), k, gx.addr(), cols, k, gy.addr(), None, 0).unwrap();
        for _ in 0..10 { go(); }
        g.sync().unwrap();
        let t = std::time::Instant::now();
        for _ in 0..launches { go(); }
        g.sync().unwrap();
        let secs = t.elapsed().as_secs_f64();
        eprintln!("moe_gemv {} {}x{} k={} experts={}: {:.0} us a launch, {:.1} GB/s effective",
            ty.name(), rows, cols, k, experts, 1e6 * secs / launches as f64,
            k as f64 * stride as f64 * launches as f64 / secs / 1e9);
    }
    let (rows, cols, launches) = (3072usize, 2304usize, 1000usize);
    let rb = GgmlType::IQ3S.row_bytes(cols as u64);
    let gw = g.alloc(rb * rows).unwrap();
    let bytes: Vec<u8> = (0..rb * rows).map(|_| rnd()).collect();
    b.htod(&bytes, &gw, 0).unwrap();
    let x: Vec<f32> = (0..cols).map(|_| (rnd() as f32) / 255.0 - 0.5).collect();
    let gx = g.alloc(4 * cols).unwrap();
    let gy = g.alloc(4 * rows).unwrap();
    b.put(&x, &gx, 0).unwrap();
    let w = GpuTensor::new(GgmlType::IQ3S, rows, cols, gw);
    for _ in 0..20 { b.gemv(&w, gx.addr(), gy.addr()).unwrap(); }
    g.sync().unwrap();
    let t = std::time::Instant::now();
    for _ in 0..launches { b.gemv(&w, gx.addr(), gy.addr()).unwrap(); }
    g.sync().unwrap();
    let secs = t.elapsed().as_secs_f64();
    eprintln!("gemv IQ3_S {}x{}: {:.0} us a launch, {:.1} GB/s effective",
        rows, cols, 1e6 * secs / launches as f64, rows as f64 * rb as f64 * launches as f64 / secs / 1e9);
    for _ in 0..20 { b.rms_norm(gx.addr(), cols, gy.addr(), gy.addr(), cols, cols, 1, 1e-5).unwrap(); }
    g.sync().unwrap();
    let t = std::time::Instant::now();
    for _ in 0..launches { b.rms_norm(gx.addr(), cols, gy.addr(), gy.addr(), cols, cols, 1, 1e-5).unwrap(); }
    g.sync().unwrap();
    eprintln!("rms_norm n=2304 rows=1: {:.0} us a launch", 1e6 * t.elapsed().as_secs_f64() / launches as f64);
}


/// Prefill attention at serve chunk shapes (2048-token chunk at pos 20k, nh 24 @ nkv 8): full-attention
/// layers (24576-row ring, no window) and windowed layers (1024-row ring). One launch per layer a chunk.
#[test]
#[ignore]
fn bench_attn_prefill_kp16() {
    let dev: usize = std::env::var("STRATA_BENCH_DEVICE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let Ok(g) = Gpu::new(dev) else { eprintln!("skipping: no HIP device {dev}"); return };
    let b: &dyn Backend = &g;
    let (nh, nkv, hd, nr, ext, nt, pos) = (24usize, 8usize, 128usize, 8usize, 1024usize, 2048usize, 20480usize);
    let q: Vec<f32> = (0..nt * nh * hd).map(|_| 0.05).collect();
    let r: Vec<f32> = (0..nt * nh * nr).map(|_| 0.01).collect();
    let sink: Vec<f32> = vec![0f32; nt * nh];
    let gate: Vec<f32> = vec![1f32; nt * nh * hd];
    let bias: Vec<f32> = vec![0.02f32; ext * nr];
    for (win, ring) in [(0usize, 24576usize), (1024usize, 1024usize)] {
        let gq = g.alloc(4 * q.len()).unwrap();
        let gr = g.alloc(4 * r.len()).unwrap();
        let gs = g.alloc(4 * sink.len()).unwrap();
        let gg = g.alloc(4 * gate.len()).unwrap();
        let gb = g.alloc(4 * bias.len()).unwrap();
        let gk = g.alloc(2 * ring * nkv * hd).unwrap();
        let gv = g.alloc(2 * ring * nkv * hd).unwrap();
        let go = g.alloc(4 * q.len()).unwrap();
        b.put(&q, &gq, 0).unwrap();
        b.put(&r, &gr, 0).unwrap();
        b.put(&sink, &gs, 0).unwrap();
        b.put(&gate, &gg, 0).unwrap();
        b.put(&bias, &gb, 0).unwrap();
        let go_ = || b.ink_attn_prefill(gq.addr(), gr.addr(), gs.addr(), gg.addr(), gk.addr(), gv.addr(), 0, 0,
                                       gb.addr(), go.addr(), pos, nt, nh, nkv, hd, nr, ext, ring, win).unwrap();
        for _ in 0..4 { go_(); }
        g.sync().unwrap();
        let t = std::time::Instant::now();
        for _ in 0..10 { go_(); }
        g.sync().unwrap();
        let us = 1e6 * t.elapsed().as_secs_f64() / 10.0;
        eprintln!("attn prefill win {win} ring {ring}: {:.0} us a launch, {:.0} ms for 24 layers a chunk", us, us * 24.0 / 1e3);
    }
}


/// Decode attention at serve shapes (24 heads on 8 kv, 128-key chunks): the chunk-kernel + merge pair per
/// layer exec at 22.5k rows (full-attention layers) and at 1024 rows (windowed layers).
#[test]
#[ignore]
fn bench_attn_decode_shapes() {
    let dev: usize = std::env::var("STRATA_BENCH_DEVICE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let Ok(g) = Gpu::new(dev) else { eprintln!("skipping: no HIP device {dev}"); return };
    let b: &dyn Backend = &g;
    let (nh, nkv, hd, nr, ext) = (24usize, 8usize, 128usize, 8usize, 2048usize);
    let q: Vec<f32> = (0..nh * hd).map(|_| 0.05).collect();
    let r: Vec<f32> = (0..nh * nr).map(|_| 0.01).collect();
    let sink = vec![0f32; nh];
    let gate = vec![1f32; nh * hd];
    let bias: Vec<f32> = (0..ext * nr).map(|_| 0.02).collect();
    let ring = 24576usize;
    let gq = g.alloc(4 * q.len()).unwrap();
    let gr = g.alloc(4 * r.len()).unwrap();
    let gs = g.alloc(4 * sink.len()).unwrap();
    let gg = g.alloc(4 * gate.len()).unwrap();
    let gb = g.alloc(4 * bias.len()).unwrap();
    let gk = g.alloc(2 * ring * nkv * hd).unwrap();
    let gv = g.alloc(2 * ring * nkv * hd).unwrap();
    let go = g.alloc(4 * nh * hd).unwrap();
    b.put(&q, &gq, 0).unwrap();
    b.put(&r, &gr, 0).unwrap();
    b.put(&sink, &gs, 0).unwrap();
    b.put(&gate, &gg, 0).unwrap();
    b.put(&bias, &gb, 0).unwrap();
    for (rows, at) in [(1usize, 0usize), (128usize, 127usize), (1024usize, 1023usize), (11264usize, 11263usize), (22592usize, 22591usize)] {
        let chunks = rows.div_ceil(128);
        let gsc = g.alloc(4 * nh * chunks * (hd + 2)).unwrap();
        let go_ = || b.ink_attn(gq.addr(), gr.addr(), gs.addr(), gg.addr(), gk.addr(), gv.addr(),
                                gb.addr(), gsc.addr(), go.addr(), rows, at, nh, nkv, hd, nr, ext).unwrap();
        for _ in 0..4 { go_(); }
        g.sync().unwrap();
        let t = std::time::Instant::now();
        for _ in 0..20 { go_(); }
        g.sync().unwrap();
        let us = 1e6 * t.elapsed().as_secs_f64() / 20.0;
        // A kv row is 2 x hd halves or 136 B on q8; false reads K once and V once, the per-head kernels a K and
        // a V walk per query head.
        let rowb = |m: u32| if m == 1 { hd + hd / 16 } else { 2 * hd };
        let kb = rows * nkv * (rowb(g.kv_k_mode) + rowb(g.kv_v_mode)) * (3);
        eprintln!("attn decode rows {rows}: {:.0} us a launch (chunk+merge), {:.0} MB read, {:.1} GB/s effective",
                  us, kb as f64 / 1e6, kb as f64 / (us * 1e3));
    }
}


/// Inkling 2 decode attention projection GEMVs (IQ3_S): gemvq2 Q+gate (3072+3072x2304), gemvq2 K+V (1024+1024),
/// gemv out-proj (2304x3072), gemvq conv-proj (4096+4096x2304). xq is pre-quantized by rms_norm_q as in serve.
/// `STRATA_BENCH_DEVICE` picks the card.
#[test]
#[ignore]
fn bench_attn_gemv_shapes() {
    let dev: usize = std::env::var("STRATA_BENCH_DEVICE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let Ok(g) = Gpu::new(dev) else { eprintln!("skipping: no HIP device {dev}"); return };
    let b: &dyn Backend = &g;
    let mut st = 777u32;
    let mut rnd = move || { st = st.wrapping_mul(1664525).wrapping_add(1013904223); (st >> 9) as f32 / 8388608.0 - 0.5 };
    let (n, launches) = (2304usize, 300usize);
    let x: Vec<f32> = (0..n).map(|_| rnd()).collect();
    let w1: Vec<f32> = vec![1.0f32; n];
    let gx = g.alloc(4 * n).unwrap();
    let gw1 = g.alloc(4 * n).unwrap();
    let gxq = g.alloc(16 << 10).unwrap();
    let gy = g.alloc(4 * 8192).unwrap();
    b.put(&x, &gx, 0).unwrap();
    b.put(&w1, &gw1, 0).unwrap();
    b.rms_norm_q(gx.addr(), n, gw1.addr(), gy.addr(), n, n, 1, 1e-5, gxq.addr(), 0).unwrap();
    g.sync().unwrap();
    let mut mk = |rows: usize, cols: usize| -> GpuTensor {
        let rb = GgmlType::IQ3S.row_bytes(cols as u64);
        let gw = g.alloc(rb * rows).unwrap();
        let bytes: Vec<u8> = (0..rb * rows).map(|_| (rnd() * 254.0) as u8).collect();
        b.htod(&bytes, &gw, 0).unwrap();
        GpuTensor::new(GgmlType::IQ3S, rows, cols, gw)
    };
    let mut token = 0f64;
    for (label, rows_a, rows_b, cols) in [("q+gate", 3072usize, 3072usize, 2304usize),
                                          ("k+v", 1024, 1024, 2304),
                                          ("conv-proj", 4096, 4096, 2304)] {
        let (a, bb) = (mk(rows_a, cols), mk(rows_b, cols));
        let bytes = (a.rows + bb.rows) as f64 * GgmlType::IQ3S.row_bytes(cols as u64) as f64;
        let go = || b.gemvq2(&a, &bb, gx.addr(), n, gxq.addr(), gy.addr(), gy.addr() + 4 * a.rows as u64, 1).unwrap();
        for _ in 0..10 { go(); }
        g.sync().unwrap();
        let t = std::time::Instant::now();
        for _ in 0..launches { go(); }
        g.sync().unwrap();
        let secs = t.elapsed().as_secs_f64();
        token += 1e6 * secs / launches as f64;
        eprintln!("attn gemv {label} {}+{}x{}: {:.0} us a launch, {:.1} GB/s",
                  a.rows, bb.rows, cols, 1e6 * secs / launches as f64, bytes * launches as f64 / secs / 1e9);
    }
    for (label, rows, cols) in [("out-proj", 2304usize, 3072usize), ("rel", 192, 2304), ("sink", 24, 2304)] {
        let w = mk(rows, cols);
        let bytes = rows as f64 * GgmlType::IQ3S.row_bytes(cols as u64) as f64;
        let go = || if label == "out-proj" { b.gemv(&w, gx.addr(), gy.addr()).unwrap() }
                    else { b.gemvq(&w, gx.addr(), n, gxq.addr(), gy.addr(), rows, 1).unwrap() };
        for _ in 0..10 { go(); }
        g.sync().unwrap();
        let t = std::time::Instant::now();
        for _ in 0..launches { go(); }
        g.sync().unwrap();
        let secs = t.elapsed().as_secs_f64();
        token += 1e6 * secs / launches as f64;
        eprintln!("attn gemv {label} {rows}x{cols}: {:.0} us a launch, {:.1} GB/s",
                  1e6 * secs / launches as f64, bytes * launches as f64 / secs / 1e9);
    }
    eprintln!("attn gemv per instance: {:.0} us, x48 instances a token: {:.1} ms", token, token * 48.0 / 1e3);
}
