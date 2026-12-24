use super::*;
use std::sync::atomic::AtomicU32;

/// `pin_host`'s GeForce fallback: the pages of a read-only file mapping become private anonymous pages at the
/// same addresses with the same bytes, and writable (no device needed).
#[cfg(target_os = "linux")]
#[test]
fn remap_anon_keeps_bytes_and_addresses() {
    const PAGE: usize = 4096;
    let path = std::env::temp_dir().join(format!("strata_remap_{}", std::process::id()));
    let data: Vec<u8> = (0..4 * PAGE).map(|i| (i * 7 % 251) as u8).collect();
    std::fs::write(&path, &data).unwrap();
    let f = std::fs::File::open(&path).unwrap();
    let map = unsafe { memmap2::Mmap::map(&f) }.unwrap();
    let base = map.as_ptr() as usize;
    // The two middle pages, as `pin_host` would take them from a tensor spanning the file.
    assert!(super::remap_anon(base + PAGE, 2 * PAGE));
    assert_eq!(map.as_ptr() as usize, base);
    assert_eq!(&map[..], &data[..]);
    unsafe { *((base + PAGE) as *mut u8) ^= 0xff };
    assert_eq!(map[PAGE], data[PAGE] ^ 0xff);
    assert_eq!(std::fs::read(&path).unwrap(), data, "the file itself is untouched");
    drop(map);
    std::fs::remove_file(&path).unwrap();
}

/// A layer queued ahead waits on the GPU for the CPU's experts, and the CPU may wait for bytes that `read_later`
/// brings back: what that does on its thread must not wait for the GPU.
#[test]
#[ignore = "needs a CUDA GPU"]
fn cuda_reads_arrive_while_the_gpu_waits_for_the_cpu() {
    use crate::cpu::worker::DONE;
    let g = Gpu::new(0).unwrap();
    let g: &dyn Backend = &g;
    let slot = g.alloc(1 << 16).unwrap();
    g.put(&vec![7u8; 1 << 16], &slot, 0).unwrap();
    // Two rounds: buffers that were made, and ones that are used again. Every fourth is not wanted after all.
    for _ in 0..2 {
        let reads: Vec<_> = (0..80).map(|_| g.read_later(&slot).unwrap().unwrap()).collect();
        let (mail, host) = g.host_mailbox(64).unwrap();
        let [sum, y, w, step, slots] = [0; 5].map(|_| g.alloc(64).unwrap());
        for b in [&sum, &y, &w] { g.memset(b).unwrap(); }
        g.put(&[0i32, 1], &step, 0).unwrap();
        g.put(&[-1i32], &slots, 0).unwrap();
        g.moe_combine(sum.addr(), y.addr(), w.addr(), 1, 0, 0, mail.addr(), 32, step.addr(), slots.addr(), 1, 1).unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let t = std::thread::spawn(move || {
            for (i, r) in reads.into_iter().enumerate() {
                if i % 4 == 3 { continue; }
                let mut to = vec![0; 1 << 16];
                assert!(r(0, &mut to) && to.iter().all(|&b| b == 7));
            }
            let _ = tx.send(());
        });
        let came = rx.recv_timeout(std::time::Duration::from_secs(3)).is_ok();
        // SAFETY: word 16 of the live mailbox, which the kernel polls.
        unsafe { AtomicU32::from_ptr(host.add(DONE)) }.store(1, std::sync::atomic::Ordering::Release);
        t.join().unwrap();
        g.sync().unwrap();
        assert!(came, "the reads waited for the GPU");
    }
}

/// The gather gate names exactly the kernel's query groups at head_dim 256; anything else keeps the tile sweep.
#[test]
fn gather_gate_follows_the_kernel_switch() {
    for g in [1, 2, 4, 8, 12, 16] { assert!(super::attn_prefill_gather_fits(4 * g, 4, 256), "G {g}"); }
    for g in [3, 6, 32] { assert!(!super::attn_prefill_gather_fits(4 * g, 4, 256), "G {g}"); }
    assert!(!super::attn_prefill_gather_fits(16, 2, 128));
    assert!(!super::attn_prefill_gather_fits(10, 4, 256));
    assert!(!super::attn_prefill_gather_fits(16, 0, 256));
}

/// Gather takes every stored cache format, turbo modes included; the kernel rotates and inverse-transforms them.
#[test]
fn gather_gate_accepts_every_stored_kv_mode() {
    for k in 0..=7u32 {
        for v in 0..=7u32 {
            assert!(super::attn_prefill_gather_reads_kv(k, v), "{k}/{v}");
        }
    }
    assert!(!super::attn_prefill_gather_reads_kv(8, 0));
    assert!(!super::attn_prefill_gather_reads_kv(0, 8));
}

#[test]
fn wait_policy_parses_env_and_preserves_spin_default() {
    assert_eq!(WaitPolicy::parse(None), WaitPolicy::Spin);
    assert_eq!(WaitPolicy::parse(Some("")), WaitPolicy::Spin);
    assert_eq!(WaitPolicy::parse(Some("spin")), WaitPolicy::Spin);
    assert_eq!(WaitPolicy::parse(Some("SPIN")), WaitPolicy::Spin);
    assert_eq!(WaitPolicy::parse(Some("unknown")), WaitPolicy::Spin);
    assert_eq!(WaitPolicy::parse(Some("blocking")), WaitPolicy::Blocking);
    assert_eq!(WaitPolicy::parse(Some(" Blocking ")), WaitPolicy::Blocking);
    assert_eq!(WaitPolicy::parse(Some("adaptive")), WaitPolicy::Adaptive);
    assert_eq!(WaitPolicy::parse(Some("ADAPTIVE")), WaitPolicy::Adaptive);

    assert_eq!(WaitPolicy::Spin.event_flags(), None);
    assert_eq!(WaitPolicy::Blocking.event_flags(), Some(sys::CUevent_flags::CU_EVENT_BLOCKING_SYNC));
    assert_eq!(WaitPolicy::Adaptive.event_flags(), Some(sys::CUevent_flags::CU_EVENT_BLOCKING_SYNC));
}

#[test]
fn wait_policy_gpu_sync_and_dtoh_smoke() {
    let gpu = match Gpu::new(0) {
        Ok(gpu) => gpu,
        Err(e) => { eprintln!("skipping CUDA wait policy test: {e:#}"); return; }
    };
    let g: &dyn Backend = &gpu;
    let src = g.alloc(16).unwrap();
    g.put(&[1.0f32, 2.0, 3.0, 4.0], &src, 0).unwrap();
    g.sync().unwrap();
    let got = g.get::<f32>(&src, 0, 4).unwrap();
    assert_eq!(got, vec![1.0, 2.0, 3.0, 4.0]);
}




#[test]
fn cuda_qsa_gather_matches_masked_attention_at_sparse_and_causal_boundaries() {
    let gpu = match Gpu::new(0) {
        Ok(gpu) => gpu,
        Err(e) => { eprintln!("skipping CUDA gather test: {e:#}"); return; }
    };
    let g: &dyn Backend = &gpu;
    let (hd, nh, nkv, t) = (256usize, 32usize, 4usize, 64usize);
    let scale = 1.0 / (hd as f32).sqrt();
    // Include the CUDA 64K opt-in boundary: the 65536-position threshold makes this chunk eligible while the
    // rows still exercise causal gathering from the preceding context.
    for step0 in [127usize, 4095, 65_535] {
        let mut seed = 0x5eed_u32;
        let mut random = || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); (seed >> 8) as f32 / 16777216.0 - 0.5 };
        let q: Vec<f32> = (0..t * nh * hd).map(|_| random()).collect();
        let qg: Vec<f32> = (0..t * nh * 2 * hd).map(|_| 2.0 * random()).collect();
        let rows = (step0 + t) * nkv;
        let q8 = kv_q8();
        let row_w = if q8 { hd * 17 / 32 } else { hd };
        let mut kc = vec![0u16; rows * row_w];
        let mut vc = vec![0u16; rows * row_w];
        for dst in [&mut kc, &mut vc] {
            for r in 0..rows {
                if q8 {
                    for b in 0..hd / 32 {
                        dst[r * row_w + hd / 2 + b] = half::f16::from_f32(0.004 + random().abs() * 0.006).to_bits();
                        for i in 0..16 {
                            let lo = (random() * 24.0) as i8 as u8;
                            let hi = (random() * 24.0) as i8 as u8;
                            dst[r * row_w + b * 16 + i] = lo as u16 | ((hi as u16) << 8);
                        }
                    }
                } else {
                    for d in 0..hd { dst[r * row_w + d] = half::f16::from_f32(random() * 0.08).to_bits(); }
                }
            }
        }

        // Sparse four-token cells, including the first context boundary, a 4096-token chunk edge, and the 64K
        // long-context dispatch boundary.
        let top = 12usize;
        let sst = 1 + top * 4 + 4;
        let nblocks = (step0 + t).div_ceil(4);
        let mw = (nblocks + 1).div_ceil(32);
        let mut sel = vec![0i32; t * sst];
        let mut mask = vec![0u32; t * mw];
        for r in 0..t {
            let pos = step0 + r;
            let complete = pos / 4;
            let chosen: Vec<usize> = (0..=complete).filter(|b| *b == 0 || b % 3 == r % 3).rev().take(top).collect();
            let mut cells = Vec::new();
            for block in chosen.into_iter().rev() {
                for key in block * 4..(block * 4 + 4).min(pos + 1) { cells.push(key); }
            }
            for key in complete * 4..=pos { cells.push(key); }
            cells.sort_unstable(); cells.dedup();
            sel[r * sst] = cells.len() as i32;
            for (i, key) in cells.iter().copied().enumerate() {
                sel[r * sst + 1 + i] = key as i32;
                mask[r * mw + (key >> 7)] |= 1u32 << ((key >> 2) & 31);
            }
        }
        let (gq, gk, gv) = (g.alloc(4 * q.len()).unwrap(), g.alloc(2 * kc.len()).unwrap(), g.alloc(2 * vc.len()).unwrap());
        let (gqg, gsel, gm, gs) = (g.alloc(4 * qg.len()).unwrap(), g.alloc(4 * sel.len()).unwrap(), g.alloc(4 * mask.len()).unwrap(), g.alloc(4).unwrap());
        let (gather_out, masked_out) = (g.alloc(4 * q.len()).unwrap(), g.alloc(4 * q.len()).unwrap());
        g.put(&q, &gq, 0).unwrap(); g.put(&qg, &gqg, 0).unwrap();
        g.put(&kc, &gk, 0).unwrap(); g.put(&vc, &gv, 0).unwrap(); g.put(&sel, &gsel, 0).unwrap();
        g.put(&mask, &gm, 0).unwrap(); g.put(&[step0 as i32], &gs, 0).unwrap();
        g.attn_prefill_gather(gq.addr(), gk.addr(), gv.addr(), gqg.addr(), gather_out.addr(), gs.addr(), t, nh, nkv, hd, scale, gsel.addr(), sst).unwrap();
        g.attn_prefill_m(gq.addr(), gk.addr(), gv.addr(), gqg.addr(), masked_out.addr(), gs.addr(), t, nh, nkv, hd, scale, gm.addr(), mw, 0, 0).unwrap();
        g.sync().unwrap();
        let gather: Vec<f32> = g.get(&gather_out, 0, q.len()).unwrap();
        let masked: Vec<f32> = g.get(&masked_out, 0, q.len()).unwrap();
        let (mut max_abs, mut diff_sq, mut ref_sq) = (0.0f64, 0.0f64, 0.0f64);
        for (a, b) in gather.iter().zip(&masked) {
            assert!(a.is_finite() && b.is_finite(), "non-finite QSA attention result");
            let d = (*a as f64) - (*b as f64);
            max_abs = max_abs.max(d.abs()); diff_sq += d * d; ref_sq += (*b as f64) * (*b as f64);
        }
        let rel_rms = (diff_sq / ref_sq.max(1e-30)).sqrt();
        eprintln!("CUDA QSA gather vs masked: Q8={q8}, ctx={}..{}, max_abs={max_abs:.6e}, rel_rms={rel_rms:.6e}", step0, step0 + t);
        assert!(rel_rms < 0.02 && max_abs < 0.01, "CUDA gather diverges from masked attention: max_abs={max_abs}, rel_rms={rel_rms}");
    }
}

/// Compare gathered and masked attention without changing the KV modes of concurrent tests.
#[test]
fn cuda_qsa_gather_turbo_pairs_match_masked_attention() {
    const HD: usize = 256; const NH: usize = 32; const NKV: usize = 4; const T: usize = 64;
    let scale = 1.0 / (HD as f32).sqrt();
    if !unsafe { sys::is_culib_present() } {
        eprintln!("skipping turbo gather test: no CUDA driver");
        return;
    }
    for (k_name, v_name) in [("turbo4", "turbo4"), ("turbo4", "q8"), ("q8", "turbo4"), ("turbo3", "turbo3"), ("turbo2", "turbo2")] {
        let (k, v) = (super::parse_kv_mode(k_name), super::parse_kv_mode(v_name));
        let gpu = Gpu::with_modes(0, k, v, None).expect("CUDA QSA gather turbo test: kernel compile/init");
        let g: &dyn Backend = &gpu;
        // Sparse four-token cells plus the causal tail, as in the q8 test; 127 and 4095 are context boundaries.
        for step0 in [127usize, 4095usize] {
            let rows = step0 + T;
            let n = NKV * HD;  // values per token row
            let total = rows * n;
            let mut seed = 0x5eed_u32;
            let mut random = || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); (seed >> 8) as f32 / 16777216.0 - 0.5 };
            let q: Vec<f32> = (0..T * NH * HD).map(|_| random()).collect();
            let qg: Vec<f32> = (0..T * NH * 2 * HD).map(|_| 2.0 * random()).collect();
            let (kv_k, kv_v): (Vec<f32>, Vec<f32>) = ((0..total).map(|_| random()).collect(), (0..total).map(|_| random()).collect());
            let kc = vec![0u16; super::kv_mode_words(k, total, HD)];
            let vc = vec![0u16; super::kv_mode_words(v, total, HD)];
            let top = 12usize;
            let sst = 1 + top * 4 + 4;
            let mw = (rows.div_ceil(4) + 1).div_ceil(32);
            let mut sel = vec![0i32; T * sst];
            let mut mask = vec![0u32; T * mw];
            for r in 0..T {
                let pos = step0 + r;
                let complete = pos / 4;
                let chosen: Vec<usize> = (0..=complete).filter(|b| *b == 0 || b % 3 == r % 3).rev().take(top).collect();
                let mut cells = Vec::new();
                for block in chosen.into_iter().rev() {
                    for key in block * 4..(block * 4 + 4).min(pos + 1) { cells.push(key); }
                }
                for key in complete * 4..=pos { cells.push(key); }
                cells.sort_unstable(); cells.dedup();
                sel[r * sst] = cells.len() as i32;
                for (i, key) in cells.iter().copied().enumerate() {
                    sel[r * sst + 1 + i] = key as i32;
                    mask[r * mw + (key >> 7)] |= 1u32 << ((key >> 2) & 31);
                }
            }
            let (gq, gqg, gk, gv) = (g.alloc(4 * q.len()).unwrap(), g.alloc(4 * qg.len()).unwrap(), g.alloc(4 * kv_k.len()).unwrap(), g.alloc(4 * kv_v.len()).unwrap());
            let (ck, cv) = (g.alloc(2 * kc.len()).unwrap(), g.alloc(2 * vc.len()).unwrap());
            let (gsel, gm, gs, gather_out, masked_out) = (g.alloc(4 * sel.len()).unwrap(), g.alloc(4 * mask.len()).unwrap(), g.alloc(4).unwrap(), g.alloc(4 * q.len()).unwrap(), g.alloc(4 * q.len()).unwrap());
            g.put(&q, &gq, 0).unwrap(); g.put(&qg, &gqg, 0).unwrap();
            g.put(&kv_k, &gk, 0).unwrap(); g.put(&kv_v, &gv, 0).unwrap();
            g.put(&sel, &gsel, 0).unwrap(); g.put(&mask, &gm, 0).unwrap(); g.put(&[step0 as i32], &gs, 0).unwrap();
            // kv_store's step is the first row to store; kv_k/kv_v already hold every row 0..rows-1 so start at 0.
            // gather/masked use step0 as the context start (pos0) for the causal boundary — a different step.
            let gz = g.alloc(4).unwrap(); g.put(&[0i32], &gz, 0).unwrap();
            g.kv_store(gk.addr(), gv.addr(), ck.addr(), cv.addr(), n, rows, gz.addr(), HD).unwrap();
            g.attn_prefill_gather(gq.addr(), ck.addr(), cv.addr(), gqg.addr(), gather_out.addr(), gs.addr(), T, NH, NKV, HD, scale, gsel.addr(), sst).unwrap();
            g.attn_prefill_m(gq.addr(), ck.addr(), cv.addr(), gqg.addr(), masked_out.addr(), gs.addr(), T, NH, NKV, HD, scale, gm.addr(), mw, 0, 0).unwrap();
            g.sync().unwrap();
            let gather: Vec<f32> = g.get(&gather_out, 0, q.len()).unwrap();
            let masked: Vec<f32> = g.get(&masked_out, 0, q.len()).unwrap();
            let (mut max_abs, mut diff_sq, mut ref_sq) = (0.0f64, 0.0f64, 0.0f64);
            for (a, b) in gather.iter().zip(&masked) {
                assert!(a.is_finite() && b.is_finite(), "non-finite QSA attention result");
                let d = (*a as f64) - (*b as f64);
                max_abs = max_abs.max(d.abs()); diff_sq += d * d; ref_sq += (*b as f64) * (*b as f64);
            }
            let rel_rms = (diff_sq / ref_sq.max(1e-30)).sqrt();
            eprintln!("CUDA turbo gather vs masked: K={k_name}, V={v_name}, ctx={step0}..{rows}, max_abs={max_abs:.6e}, rel_rms={rel_rms:.6e}");
            assert!(rel_rms < 0.02 && max_abs < 0.01, "CUDA gather diverges from masked attention for K={k_name}, V={v_name}: max_abs={max_abs}, rel_rms={rel_rms}");
        }
    }
}

#[test]
fn prune_ptx_drops_only_stale_ptx() {
    let d = std::env::temp_dir().join(format!("strata_prune_{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let day = std::time::Duration::from_secs(86400);
    for (n, ago) in [("old.ptx", 8), ("new.ptx", 1), ("old.txt", 8)] {
        let f = std::fs::File::create(d.join(n)).unwrap();
        f.set_modified(std::time::SystemTime::now() - day * ago).unwrap();
    }
    super::prune_ptx(&d, day * 7);
    let mut left: Vec<_> = std::fs::read_dir(&d).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
    left.sort();
    std::fs::remove_dir_all(&d).unwrap();
    assert_eq!(left, ["new.ptx", "old.txt"]);
}

const SRC: &str = "extern \"C\" __global__ void k(float* x){x[0]=1.0f;}";

/// The resolved NVRTC is the host's 12.9; a machine without NVRTC skips (documented, not ignored).
#[test]
fn nvrtc_version_is_detected() {
    if !super::nvrtc::present() {
        crate::say!("skipping: NVRTC library not present");
        return;
    }
    assert!(super::nvrtc::version().is_some_and(|v| v.0 >= 12), "{:?}", super::nvrtc::version());
}

/// R2/R4 with no device and no model: 12.9 accepts a trivial kernel for sm_70.
#[test]
fn nvrtc_compiles_trivial_kernel_for_sm70() {
    if !super::nvrtc::present() || super::nvrtc::version().is_none_or(|v| v.0 != 12) { return; }
    super::nvrtc::cubin(SRC, "sm_70").expect("NVRTC 12.x must compile for sm_70 without a GPU");
}

/// M1-T2..M1-T6, CPU-only (no device, no model, no `STRATA_MODEL`): the full generated source must produce a
/// cubin for sm_70 **and** for sm_80. The last sm_70 blocker, `mma.m16n8k16`, is a CUDA-core fallback since
/// M1-T4 (`src/backend/cuda/kernels.cu:mma16816`), so no blocker list remains: any sm_70 diagnostic is a regression.
/// The sm_80 cubin is the compile-level proof that the `#else` tensor-core path is unaffected.
#[test]
fn nvrtc_compiles_full_source_for_sm70() {
    if !super::nvrtc::present() {
        crate::say!("skipping: NVRTC library not present");
        return;
    }
    match super::nvrtc::version() {
        Some((12, _)) => {}
        v => {
            crate::say!("skipping: NVRTC {v:?} is not 12.x; CUDA 13.x cannot target sm_70 and its diagnostics differ");
            return;
        }
    }
    let src = super::source(0, 0, true);
    super::ptx(&src, "sm_70", (7, 0)).unwrap_or_else(|e| panic!("sm_70 must compile: M1-T4 removed the last blocker: {e:#}"));
    super::ptx(&src, "sm_80", (8, 0)).expect("the sm_80 path must keep compiling (cubin for sm_80)");
    // Same sm_70 source with the FMA fallback selected: both variants must produce a cubin (M2-T1).
    super::ptx(&super::source(0, 0, false), "sm_70", (7, 0)).expect("the sm_70 source without tensor cores must compile");
    // M2-T3 candidates C2 (`__launch_bounds__(·, 2)`) and C3 (`GEMM_BK = 32`) must compile before the window.
    let c23 = super::source_with(0, 0, true, super::Tune { gemm_bk: 32, gemm_min_blocks: 2, ..super::Tune::def() });
    super::ptx(&c23, "sm_70", (7, 0)).expect("the C2/C3 candidate tiles must compile for sm_70");
    // M2-T5 load-width candidate: one 16-byte Q4_K header load in the GEMV path must compile for both arches.
    let lw = super::source_with(0, 0, true, super::Tune { gemv_loadw: 1, ..super::Tune::def() });
    super::ptx(&lw, "sm_70", (7, 0)).expect("the GEMV_LOADW candidate must compile for sm_70");
    super::ptx(&lw, "sm_80", (8, 0)).expect("the GEMV_LOADW candidate must compile for sm_80");
}

#[test]
fn modern_dispatch() {
    for cc in [(7, 5), (8, 6), (9, 0), (12, 2)] {
        assert_eq!(super::vector_width(cc), 1);
    }
    assert_eq!(super::vector_width((8, 9)), 2);
    for cc in [(10, 0), (10, 3), (12, 0), (12, 1)] {
        assert_eq!(super::vector_width(cc), 4);
    }
    assert!(super::vector_eligible(2, 8, 16, 16384));
    assert!(super::vector_eligible(4, 16, 32, 16384));
    assert!(!super::vector_eligible(4, 16, 8, 16384));
    assert!(!super::vector_eligible(4, 16, 16, 16385));
    assert!(!super::vector_eligible(2, 16, 16, 1024));
    assert!(!super::vector_eligible(1, 16, 16, 16384));
    assert!(super::vector_eligible(4, 16, 0, 3072));
    for n in [768, 2048, 4096, 8192] {
        assert!(super::rms_eligible(4, n, 1) && super::rms_eligible(2, n, 128));
        assert!(!super::rms_eligible(2, n, 127) && !super::rms_eligible(1, n, 512));
    }
    assert!(!super::rms_eligible(4, 1024, 512));
}

#[test]
fn modern_cubins() {
    let Some(version) = super::nvrtc::version() else { return };
    for (cc, arch, min) in [((8, 9), "sm_89", (11, 8)), ((12, 0), "sm_120", (12, 8)), ((10, 0), "sm_100", (12, 8))] {
        if version < min { continue; }
        let mut src = super::source(0, 0, false);
        super::append_modern(&mut src, super::vector_width(cc));
        super::nvrtc::cubin(&src, arch).unwrap_or_else(|e| panic!("{arch}: {e:#}"));
    }
}

/// Compile-only check of the Turing (sm_75) source: m16n8k8 `mma16816`, 16-key head_dim 256 prefill tile, no m8n8k4.
#[test]
fn nvrtc_compiles_full_source_for_sm75() {
    if !super::nvrtc::present() { return; }
    // At once: a cold compile of one takes over a minute. The last is the GTX 16 build, the CUDA-core branch of
    // mma16816 (see `turing_fma`).
    let kv = [("f16", 0), ("q8", 1), ("q4", 2), ("q2", 3), ("q5", 7), ("turbo4", 4)].map(|(n, m)| (n, super::source(m, m, false)));
    std::thread::scope(|sc| for (name, src) in kv.into_iter().chain([("MMA_FMA (GTX 16)", super::device_source(0, 0, false, true))]) {
        sc.spawn(move || super::ptx(&src, "sm_75", (7, 5)).unwrap_or_else(|e| panic!("sm_75 {name} must compile: {e:#}")));
    });
}

/// Compile-only check of the Pascal (sm_61) source: the GTX 16 CUDA-core branch with no `mma` at all, the
/// 32-query / 16-key head_dim 256 prefill tile with row padding, `strata_nanosleep` for the mailbox waits.
#[test]
fn nvrtc_compiles_full_source_for_sm61() {
    if !super::nvrtc::present() {
        crate::say!("skipping: NVRTC library not present");
        return;
    }
    match super::nvrtc::version() {
        Some((12, _)) => {}
        v => {
            crate::say!("skipping: NVRTC {v:?} is not 12.x; CUDA 13.x cannot target sm_61 and its diagnostics differ");
            return;
        }
    }
    let src = super::device_source(0, 0, false, true);
    super::ptx(&src, "sm_61", (6, 1)).unwrap_or_else(|e| panic!("sm_61 must compile: {e:#}"));
    super::ptx(&super::device_source(1, 1, false, true), "sm_61", (6, 1)).unwrap_or_else(|e| panic!("sm_61 kv_q8 must compile: {e:#}"));
}

#[test]
fn pascal_takes_the_cuda_core_path() {
    assert!(super::turing_fma("Tesla P40", (6, 1)));
    assert_eq!(super::attn_prefill_geom(64, true, false, false), (64, 32, 128, 23552));
    assert_eq!(super::attn_prefill_geom(128, true, false, false), (64, 32, 128, 39936));
    let (bq, bk, threads, smem) = super::attn_prefill_geom(256, true, false, false);
    assert_eq!((bq, bk, threads, smem), (32, 16, 64, 35328));
    assert!(smem + 128 + 2048 <= 48 << 10);
    assert!(super::attn_prefill_geom(256, true, false, true).3 > 48 << 10);
    assert_eq!(super::attn_prefill_geom(256, false, true, false), (64, 16, 128, 53760));
    assert_eq!(super::attn_prefill_geom(256, false, false, false), (64, 32, 128, 72704));
}

/// CPU-only: the 12 (source, arch) pairs compiled by the two full-source tests must map to distinct cubin
/// cache keys, since they share one cache directory and a collision would make one test reuse another
/// variant's cubin. Explicit `Tune::def()` and a fixed tag keep this independent of the caller's environment;
/// no NVRTC compile or device is involved.
#[test]
fn full_source_variants_have_distinct_cubin_cache_keys() {
    let def = super::Tune::def();
    let c23 = super::Tune { gemm_bk: 32, gemm_min_blocks: 2, ..def };
    let lw = super::Tune { gemv_loadw: 1, ..def };
    let pairs = [
        (super::source_with(0, 0, true, def), "sm_70"),
        (super::source_with(0, 0, true, def), "sm_80"),
        (super::source_with(0, 0, false, def), "sm_70"),
        (super::source_with(0, 0, true, c23), "sm_70"),
        (super::source_with(0, 0, true, lw), "sm_70"),
        (super::source_with(0, 0, true, lw), "sm_80"),
        (super::source_with(0, 0, false, def), "sm_75"),
        (super::source_with(1, 1, false, def), "sm_75"),
        (super::source_with(2, 2, false, def), "sm_75"),
        (super::source_with(3, 3, false, def), "sm_75"),
        (super::source_with(4, 4, false, def), "sm_75"),
        (format!("#define MMA_FMA 1\n{}", super::source_with(0, 0, false, def)), "sm_75"),
    ];
    let mut keys = std::collections::HashSet::new();
    for (src, arch) in &pairs {
        assert!(keys.insert(super::cache_key(src, arch, "12.9")), "duplicate cubin key for {arch}");
    }
    assert_eq!(keys.len(), 12);
}



/// Atomic publication replaces the final file, leaves no temp file behind, and the post-compile recheck never
/// overwrites a cubin another process published first.
#[test]
fn cubin_publication_recheck_keeps_existing_and_leaves_no_temp() {
    let d = std::env::temp_dir().join(format!("strata_cubin_pub_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    let path = super::cubin_path(&d, SRC, "sm_70", "12.9");
    assert_eq!(super::cached_or_publish(&d, &path, b"first".to_vec()), b"first");
    assert_eq!(std::fs::read(&path).unwrap(), b"first");
    // Another compiler published between our cache check and our write: its bytes win.
    assert_eq!(super::cached_or_publish(&d, &path, b"second".to_vec()), b"first");
    assert_eq!(std::fs::read(&path).unwrap(), b"first");
    // With no final file, ours is published by temp-file + rename.
    std::fs::remove_file(&path).unwrap();
    assert_eq!(super::cached_or_publish(&d, &path, b"second".to_vec()), b"second");
    assert_eq!(std::fs::read(&path).unwrap(), b"second");
    let left: Vec<_> = std::fs::read_dir(&d).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
    assert_eq!(left.len(), 1, "no temp file may survive a successful rename: {left:?}");
    assert_eq!(left[0], path.file_name().unwrap().to_str().unwrap());
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn arch_support_error_rejects_cuda13_on_sm70() {
    let msg = super::arch_support_error((7, 0), (13, 0)).expect("13.x cannot target sm_70");
    assert!(msg.contains("12.x"), "message must name the required toolkit: {msg}");
    assert!(msg.contains("sm_70"), "message must name the arch: {msg}");
}

#[test]
fn arch_support_error_allows_cuda13_on_turing_and_newer() {
    for cc in [(7, 5), (8, 0), (8, 6), (9, 0)] {
        assert_eq!(super::arch_support_error(cc, (13, 1)), None, "sm_{}{}", cc.0, cc.1);
    }
}

#[test]
fn arch_support_error_names_the_toolkit_for_blackwell() {
    for (cc, old) in [((12, 0), (12, 6)), ((10, 0), (12, 7)), ((12, 0), (11, 8))] {
        let msg = super::arch_support_error(cc, old).expect("too old for Blackwell");
        assert!(msg.contains("12.8") && msg.contains(&format!("sm_{}{}", cc.0, cc.1)), "{msg}");
    }
    for nvrtc in [(12, 8), (13, 0)] { assert_eq!(super::arch_support_error((12, 0), nvrtc), None); }
    assert_eq!(super::arch_support_error((8, 9), (12, 0)), None);
}

#[test]
fn turing_fma_only_for_turing_without_tensor_cores() {
    // TU116/TU117 cards, at sm_75 only.
    for name in ["NVIDIA GeForce GTX 1660 SUPER", "NVIDIA GeForce GTX 1650", "NVIDIA GeForce GTX 1650 Ti with Max-Q Design",
        "NVIDIA GeForce MX450", "NVIDIA T600 Laptop GPU", "Quadro T1000", "NVIDIA T1000 8GB", "NVIDIA CMP 30HX"] {
        assert!(super::turing_fma(name, (7, 5)), "{name}");
    }
    for name in ["NVIDIA GeForce RTX 2070", "Tesla T4", "Quadro RTX 4000", "NVIDIA TITAN RTX", "NVIDIA RTX A2000"] {
        assert!(!super::turing_fma(name, (7, 5)), "{name}");
    }
    assert!(!super::turing_fma("NVIDIA GeForce GTX 1660 SUPER", (8, 6)));
    assert!(!super::turing_fma("Tesla V100-SXM2-32GB", (7, 0)));
    assert!(super::device_log(0, "x", "sm_75", (7, 5), true).contains("CUDA-core FMA"));
    assert!(super::device_log(0, "x", "sm_75", (7, 5), false).contains("m16n8k8"));
}

#[test]
fn cubin_cache_key_changes_with_mma_fma() {
    // The chain `Gpu::new` follows: a GTX 16 name picks the CUDA-core branch, the source it compiles carries the
    // define (and differs only by it from an RTX 20 card's), and its cubin gets its own cache key, so a GTX 16 card
    // can't load the tensor-core cubin.
    let (fma, tc) = (super::turing_fma("NVIDIA GeForce GTX 1660 SUPER", (7, 5)),
        super::turing_fma("NVIDIA GeForce RTX 2070", (7, 5)));
    let (a, b) = (super::device_source(0, 0, false, fma), super::device_source(0, 0, false, tc));
    assert!(a.starts_with("#define MMA_FMA 1\n"), "the GTX 16 source must carry the define");
    assert!(!b.contains("#define MMA_FMA"), "an RTX 20 card's source must not");
    assert_eq!(&a["#define MMA_FMA 1\n".len()..], b, "the define is the only difference");
    assert_ne!(super::cache_key(&a, "sm_75", "12.4"), super::cache_key(&b, "sm_75", "12.4"));
}

#[test]
fn device_log_names_turing_not_volta() {
    assert!(super::device_log(0, "x", "sm_75", (7, 5), false).contains("Turing"));
    assert!(super::device_log(0, "x", "sm_70", (7, 0), false).contains("Volta"));
}

#[test]
fn min_arch_error_rejects_pre_pascal() {
    let msg = super::min_arch_error("NVIDIA Tesla P100", (6, 0)).expect("sm_60 is not supported");
    assert!(msg.contains("Tesla P100") && msg.contains("sm_60") && msg.contains("sm_61"), "{msg}");
    for cc in [(3, 5), (5, 2), (6, 0)] {
        assert!(super::min_arch_error("x", cc).is_some(), "sm_{}{}", cc.0, cc.1);
    }
}

#[test]
fn min_arch_error_allows_pascal_and_newer() {
    for cc in [(6, 1), (6, 2), (7, 0), (7, 2), (7, 5), (8, 0), (8, 6), (8, 9), (9, 0), (12, 0)] {
        assert_eq!(super::min_arch_error("x", cc), None, "sm_{}{}", cc.0, cc.1);
    }
}

#[test]
fn device_log_names_pascal() {
    for fma in [false, true] {
        let line = super::device_log(0, "Tesla P40", "sm_61", (6, 1), fma);
        assert_eq!(line, "cuda device 0: Tesla P40, sm_61 (Pascal, CUDA-core FMA)");
    }
}

#[test]
fn arch_support_error_allows_cuda12_on_sm70() {
    assert_eq!(super::arch_support_error((7, 0), (12, 9)), None);
}

#[test]
fn arch_support_error_allows_sm80_on_cuda13() {
    assert_eq!(super::arch_support_error((8, 0), (13, 0)), None);
}

#[test]
fn cache_key_depends_on_nvrtc_tag() {
    let (a, b, c) = (
        super::cache_key(SRC, "sm_70", "12.9"),
        super::cache_key(SRC, "sm_70", "13.0"),
        super::cache_key(SRC, "sm_70", "unverified"),
    );
    assert_ne!(a, b);
    assert_ne!(b, c);
    assert_ne!(a, c);
    assert_eq!(a, super::cache_key(SRC, "sm_70", "12.9"));
    assert_ne!(a, super::cache_key(SRC, "sm_80", "12.9"));
}

#[test]
fn arch_log_marks_volta() {
    assert_eq!(
        super::device_log(0, "Tesla V100-SXM2-32GB", "sm_70", (7, 0), false),
        "cuda device 0: Tesla V100-SXM2-32GB, sm_70 (Volta, m8n8k4)");
    assert_eq!(
        super::device_log(0, "Tesla V100-SXM2-32GB", "sm_70", (7, 0), true),
        "cuda device 0: Tesla V100-SXM2-32GB, sm_70 (Volta fallback)");
    assert_eq!(super::device_log(0, "NVIDIA GeForce RTX 3060", "sm_86", (8, 6), false),
        "cuda device 0: NVIDIA GeForce RTX 3060, sm_86");
    assert_eq!(super::device_log(0, "NVIDIA GeForce RTX 3060", "sm_86", (8, 6), true),
        "cuda device 0: NVIDIA GeForce RTX 3060, sm_86");
}

/// CPU-only: a backend that has one format for both halves must reject a mixed layout before its size helpers.
#[test]
fn legacy_symmetric_kv() {
    for m in 0..=3 { assert!(super::kv_legacy_symmetric(m, m), "mode {m}"); }
    assert!(!super::kv_legacy_symmetric(0, 1));
    assert!(!super::kv_legacy_symmetric(2, 0));
    assert!(!super::kv_legacy_symmetric(4, 4));
    assert!(!super::kv_legacy_symmetric(10, 10));
}

/// M1-T5, CPU-only: the int8 prefill GEMM needs int8 tensor cores, which Volta (7.x) lacks; every sm_80+ part
/// keeps it.
#[test]
fn int8_gemm_arch() {
    assert!(!super::int8_gemm_arch((7, 0)));
    assert!(!super::int8_gemm_arch((7, 5)));
    assert!(super::int8_gemm_arch((8, 0)));
    assert!(super::int8_gemm_arch((8, 6)));
    assert!(super::int8_gemm_arch((9, 0)));
}

/// M1-T5, CPU-only: the loaded name list drops `gemmi_*`/`gemmis_*` only on a device where kernels.cu compiles
/// them out.
#[test]
fn kernel_names() {
    let (sm70, sm80) = (super::kernel_names_with(false, false), super::kernel_names_with(true, false));
    // Include the fixed kernels plus the architecture-specific generated names.
    assert_eq!(sm80.len(), super::KERNELS.len() + 527);
    assert_eq!(sm80.iter().collect::<std::collections::HashSet<_>>().len(), sm80.len());
    assert_eq!(sm70.len(), super::KERNELS.len() + 452);
    for name in ["nemo_delta", "nemo_norm", "nemo_act", "nemo_hc_init", "nemo_hc_read", "nemo_hc_add", "nemo_hc_pair", "nemo_hc_add_read", "nemo_conv_next"] { assert!(sm70.iter().any(|n| n == name)); }
    assert!(sm70.iter().any(|n| n == "ink_attn_128_q5"));
    assert!(sm70.iter().all(|n| !n.starts_with("gemmi") && !n.starts_with("gemmd")),
        "sm_70 must not load the int8 prefill GEMM: {:?}",
        sm70.iter().filter(|n| n.starts_with("gemmi")).collect::<Vec<_>>());
    assert!(sm80.contains(&"gemmi_q4_k".to_string()));
    assert!(sm80.contains(&"gemmis_q2_k".to_string()));
    assert!(sm80.contains(&"topk_part".to_string()));
    assert!(sm80.contains(&"topk_rows".to_string()));
    assert!(sm70.contains(&"dflash_capture".to_string()));
}

#[test]
fn kernel_names_tu11x_dp4a() {
    let tu11x = super::kernel_names_with(false, true);
    assert_eq!(tu11x.len(), super::KERNELS.len() + 502);
    assert!(tu11x.contains(&"gemmi_q4_k".to_string()));
    assert!(tu11x.contains(&"gemmis_q8_0".to_string()));
    assert!(tu11x.iter().all(|n| !n.starts_with("gemmd")),
        "TU11x dp4a path must not require sm_80 gemmd_* kernels");
}

/// M1-T7/M2-T3, CPU-only: the per-family dynamic shared memory a launch can ask for, from the launcher's tile
/// shapes. The attention prefill figure comes from `attn_prefill_smem`, the same helper `attn_prefill_m` uses.
#[test]
fn dyn_shmem_need_per_family() {
    // attn_prefill: 2 * (FA_BQ + 2 * FA_BK) rows of hd + 8 halves, plus the FA_BQ x (FA_BK + 8) half P tile.
    assert_eq!(super::dyn_shmem_need("attn_prefill_64"), Some(("attn_prefill_*", super::attn_prefill_smem(64))));
    assert_eq!(super::dyn_shmem_need("attn_prefill_128"), Some(("attn_prefill_*", super::attn_prefill_smem(128))));
    assert_eq!(super::dyn_shmem_need("attn_prefill_256"), Some(("attn_prefill_*", super::attn_prefill_smem(256))));
    // attn_prefill_gather: G * hd queries, four warp partials, G * 32 scores and weights, three G words.
    assert_eq!(super::dyn_shmem_need("attn_prefill_gather"), Some(("attn_prefill_gather", super::attn_prefill_gather_smem(16, 256))));
    // attn_decode_gqa: 8 query slices per head group, plus 2 chunks of 32 K and V positions at head_dim 128/256.
    assert_eq!(super::dyn_shmem_need("attn_decode_gqa_64"), Some(("attn_decode_gqa*", 2048)));
    assert_eq!(super::dyn_shmem_need("attn_decode_gqa_128"), Some(("attn_decode_gqa*", 36864)));
    assert_eq!(super::dyn_shmem_need("attn_decode_gqa_256"), Some(("attn_decode_gqa*", 73728)));
    assert_eq!(super::dyn_shmem_need("attn_decode_gqa_512"), Some(("attn_decode_gqa*", 16384)));
    // gqa4_128 copies one K/V chunk; the generic figure covers it.
    assert_eq!(super::dyn_shmem_need("attn_decode_gqa4_128"), Some(("attn_decode_gqa*", 36864)));
    // gemvn caches nt quantized inputs of a runtime column count: the whole legal budget, not a guess.
    assert_eq!(super::dyn_shmem_need("gemvn_q2_k"), Some(("gemvn_*", usize::MAX)));
    assert_eq!(super::dyn_shmem_need("gemvn_f32"), Some(("gemvn_*", usize::MAX)));
    // Every other kernel stays within the 48 KiB default (attn_decode_* maxes out at 16 KiB).
    for n in ["attn_decode_256", "attn_merge", "gemv_q4_k", "gemm_q2_k", "gemms_q2_k", "quant_q8", "rope_freq"] {
        assert_eq!(super::dyn_shmem_need(n), None, "{n}");
    }
}

/// M1-T7, CPU-only: the opt-in value is clamped to the device ceiling minus the static shared memory, and the
/// attribute is only touched where the launch needs more than the 48 KiB default.
#[test]
fn dyn_shmem_optin_clamps_to_optin_and_static() {
    const DEFAULT: usize = 48 << 10;
    // At or below the 48 KiB default: no attribute, the default covers the launch.
    assert_eq!(super::dyn_shmem_optin(16384, 0, 96 << 10), None);
    assert_eq!(super::dyn_shmem_optin(DEFAULT, 0, 96 << 10), None);
    assert_eq!(super::dyn_shmem_optin(DEFAULT + 1, 0, 96 << 10), Some(DEFAULT + 1));
    // static == 0: the device ceiling is entirely available.
    assert_eq!(super::dyn_shmem_optin(67584, 0, 96 << 10), Some(67584));
    // Static comes out of the same ceiling (attn_decode_gqa_256: 2112 B static, 73728 B needed).
    assert_eq!(super::dyn_shmem_optin(73728, 2112, 96 << 10), Some(73728));
    // A shape-dependent request takes ceiling - static.
    assert_eq!(super::dyn_shmem_optin(usize::MAX, 2112, 96 << 10), Some((96 << 10) - 2112));
    // A need past the ceiling (attn_decode_gqa_256 plus a static part on a 96 KiB opt-in) is clamped, so the
    // load succeeds and the launch fails where it is attempted.
    assert_eq!(super::dyn_shmem_optin(100000, 4096, 96 << 10), Some((96 << 10) - 4096));
    // Static alone above the opt-in: clamp at 0, never underflow.
    assert_eq!(super::dyn_shmem_optin(usize::MAX, 100 << 10, 96 << 10), Some(0));
}

/// M2-T3, CPU-only: the single shared-memory layout helper, pinned to the historical numbers and to what the
/// launcher asks the driver for.
#[test]
fn attn_prefill_smem_matches_launch() {
    assert_eq!(super::attn_prefill_smem(64), 23552);
    assert_eq!(super::attn_prefill_smem(128), 39936);
    assert_eq!(super::attn_prefill_smem(256), 72704);
    for hd in [64, 128, 256] {
        let name = format!("attn_prefill_{hd}");
        assert_eq!(super::dyn_shmem_need(&name).map(|(_, n)| n), Some(super::attn_prefill_smem(hd)),
            "dyn_shmem_need({name}) must equal the launch size attn_prefill_m requests");
    }
}

/// M2-T3, CPU-only: the Rust-owned tiles reach kernels.cu through `source()`, so a Rust edit cannot desync the
/// kernel; the C2/C3 window candidates only change the injected values.
#[test]
fn source_injects_tiles() {
    let src = super::source_with(0, 0, true, super::Tune::def());
    for define in [
        "#define GEMM_BM 128", "#define GEMM_BK 64", "#define GEMM_MIN_BLOCKS 1", "#define GEMV_LOADW 0",
        "#define FA_BQ 64", "#define FA_BK 32",
        // kernels.cu reads STRATA_HIP in C++ expressions (`ATT_RUN_CP`), not only in `#if`, so NVRTC needs it
        // defined; hip/compat.h sets it to 1 for the HIP build.
        "#define STRATA_HIP 0",
    ] {
        assert!(src.contains(define), "source is missing `{define}`");
    }
    let c23 = super::source_with(0, 0, true, super::Tune { gemm_bk: 32, gemm_min_blocks: 2, ..super::Tune::def() });
    assert!(c23.contains("#define GEMM_BK 32"));
    assert!(c23.contains("#define GEMM_MIN_BLOCKS 2"));
    let lw = super::source_with(0, 0, true, super::Tune { gemv_loadw: 1, ..super::Tune::def() });
    assert!(lw.contains("#define GEMV_LOADW 1"));
}






#[test]
fn smem_log_reports_device_numbers() {
    assert_eq!(super::smem_log("attn_prefill_*", 98304, 0, Some(72704)),
        "cuda shared memory: opt-in 98304 B per block, attn_prefill_*: 0 B static, dynamic max 72704 B");
    assert_eq!(super::smem_log("attn_decode_*", 98304, 2112, None),
        "cuda shared memory: opt-in 98304 B per block, attn_decode_*: 2112 B static, dynamic max default (48 KiB)");
}

#[test]
fn ink_q8_dispatch_respects_formats_shapes_and_precedence() {
    use super::{InkFlags, InkPrefillKernel as P};
    let mut flags = InkFlags { fast: false, q8: false };
    assert_eq!(flags.decode_kernel(1, 128, 40), ("ink_attn", 64));
    assert_eq!(flags.prefill_kernel(1, 128, 4, 1, 0), P::Grouped);
    flags.q8 = true;
    for nr in [28, 32, 40] {
        assert_eq!(flags.decode_kernel(1, 128, nr), ("ink_attn_q8_hd128", 64));
    }
    for mode in [0, 2, 3, 4, 10] {
        assert_eq!(flags.decode_kernel(mode, 128, 28), ("ink_attn", 64));
    }
    for hd in [32, 64] {
        assert_eq!(flags.decode_kernel(1, hd, 28), ("ink_attn", 64));
        assert_eq!(flags.prefill_kernel(1, hd, 4, 1, 0), P::Grouped);
    }
    for nh in [1, 2, 4] {
        assert_eq!(flags.prefill_kernel(1, 128, nh, 1, 0), P::Shared);
    }
    for mode in [2, 3, 4, 10] {
        assert_eq!(flags.prefill_kernel(mode, 128, 4, 1, 0), P::Grouped);
    }
    for (nh, nkv, win) in [(5, 1, 0), (3, 2, 0), (4, 0, 0), (4, 1, 1)] {
        assert_eq!(flags.prefill_kernel(1, 128, nh, nkv, win), P::Grouped);
    }
    assert_eq!(flags.prefill_kernel(0, 64, 4, 1, 0), P::Shared);
    flags.fast = true;
    assert_eq!(flags.decode_kernel(2, 128, 32), ("ink_attn_128_q4", 128));
    assert_eq!(flags.decode_kernel(7, 128, 32), ("ink_attn_128_q5", 128));
    assert_eq!(flags.decode_kernel(0, 128, 32), ("ink_attn_128", 128));
    assert_eq!(flags.decode_kernel(0, 128, 40), ("ink_attn", 64));
    assert_eq!(flags.prefill_kernel(0, 128, 4, 1, 0), P::KeyParallel16);
    assert_eq!(flags.prefill_kernel(1, 128, 4, 1, 0), P::Shared);
}


/// The 128-key decode attention is for head_dim 128, a relative-bias row of at most 32 and an f16, a q4 or a q5
/// cache (K and V both); every other cache format, a mixed one included, and the old-kernel settings keep
/// `ink_attn`.
#[test]
fn ink_attn_pick_by_cache_format() {
    let scalar = ("ink_attn", 64);
    assert_eq!(super::ink_attn_pick(0, true, 128, 16), ("ink_attn_128", 128));
    assert_eq!(super::ink_attn_pick(2, true, 128, 16), ("ink_attn_128_q4", 128));
    assert_eq!(super::ink_attn_pick(2, true, 128, 32), ("ink_attn_128_q4", 128));
    assert_eq!(super::ink_attn_pick(7, true, 128, 16), ("ink_attn_128_q5", 128));
    assert_eq!(super::ink_attn_pick(7, true, 128, 32), ("ink_attn_128_q5", 128));
    for kv in [1, 3, 4, 5, 6, 10] { assert_eq!(super::ink_attn_pick(kv, true, 128, 16), scalar, "kv mode {kv}"); }
    for kv in [0, 2, 7] {
        assert_eq!(super::ink_attn_pick(kv, false, 128, 16), scalar, "kv mode {kv}: one card");
        assert_eq!(super::ink_attn_pick(kv, true, 64, 16), scalar, "kv mode {kv}: head_dim 64");
        assert_eq!(super::ink_attn_pick(kv, true, 128, 40), scalar, "kv mode {kv}: nr 40");
    }
}

/// GPU parity test (run with `cargo test --lib cuda::tests::attn_prefill_parity_and_outliers -- --ignored --nocapture`):
/// verifies `attn_prefill_{64,128,256}` against an exact f64 causal reference on both normal and high-magnitude
/// outlier Q/K/V inputs across multiple KV tiles.
#[test]
#[ignore]
fn attn_prefill_parity_and_outliers() -> anyhow::Result<()> {
    use crate::backend::Backend;
    let gpu = super::Gpu::new(0)?;

    fn lcg(state: &mut u64) -> f32 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let bits = ((*state >> 40) as u32) as f32 / (1u32 << 24) as f32;
        bits * 2.0 - 1.0
    }

    fn as_bytes<T>(s: &[T]) -> &[u8] {
        unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
    }

    for &(hd, outlier) in &[(64usize, false), (128, false), (256, false), (64, true), (128, true), (256, true)] {
        let (t, nh, nkv) = (128usize, 4usize, 2usize);
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut rng = 0x5eed_cafe_0000u64 ^ ((hd as u64) << 16) ^ (outlier as u64);

        let mut q = vec![0.0f32; t * nh * hd];
        let mut k_f16 = vec![0u16; t * nkv * hd];
        let mut v_f16 = vec![0u16; t * nkv * hd];
        let mut k_f32 = vec![0.0f32; t * nkv * hd];
        let mut v_f32 = vec![0.0f32; t * nkv * hd];

        for i in 0..q.len() {
            let mut x = lcg(&mut rng) * 1.5;
            if outlier && (i % hd) < 8 { x *= 25.0; }  // outlier Q channels (~±37.5)
            q[i] = x;
        }
        for i in 0..k_f16.len() {
            let mut x = lcg(&mut rng) * 1.5;
            if outlier && (i % hd) < 8 { x *= 25.0; }  // outlier K channels (~±37.5, |q*k| ~1400)
            let h = half::f16::from_f32(x);
            k_f16[i] = h.to_bits();
            k_f32[i] = h.to_f32();
        }
        for i in 0..v_f16.len() {
            let mut x = lcg(&mut rng) * if outlier { 8.0 } else { 1.5 };
            if outlier && (i / (nkv * hd)) == 0 { x *= 2.0; }  // strong attention-sink V
            let h = half::f16::from_f32(x);
            v_f16[i] = h.to_bits();
            v_f32[i] = h.to_f32();
        }

        let d_q = gpu.alloc(q.len() * 4)?;
        let d_k = gpu.alloc(k_f16.len() * 2)?;
        let d_v = gpu.alloc(v_f16.len() * 2)?;
        let d_out = gpu.alloc(q.len() * 4)?;
        let d_step = gpu.alloc(4)?;
        gpu.htod(as_bytes(&q), &d_q, 0)?;
        gpu.htod(as_bytes(&k_f16), &d_k, 0)?;
        gpu.htod(as_bytes(&v_f16), &d_v, 0)?;
        gpu.htod(&0i32.to_le_bytes(), &d_step, 0)?;

        gpu.attn_prefill_m(
            d_q.addr(), d_k.addr(), d_v.addr(), 0, d_out.addr(), d_step.addr(),
            t, nh, nkv, hd, scale, 0, 0, 0, 0,
        )?;
        gpu.sync()?;

        let mut got = vec![0.0f32; q.len()];
        let mut got_bytes = vec![0u8; q.len() * 4];
        gpu.dtoh(&d_out, 0, &mut got_bytes)?;
        for (dst, ch) in got.iter_mut().zip(got_bytes.chunks_exact(4)) {
            *dst = f32::from_le_bytes(ch.try_into().unwrap());
        }

        // Exact f64 causal attention reference (using the same f16-quantized Q*scale and K/V).
        let mut max_abs = 0.0f64;
        let mut max_ref = 0.0f64;
        for qi in 0..t {
            for h in 0..nh {
                let kvh = h / (nh / nkv);
                let q_row = &q[(qi * nh + h) * hd..(qi * nh + h + 1) * hd];
                let mut scores = vec![0.0f64; qi + 1];
                let mut mx = f64::NEG_INFINITY;
                for ki in 0..=qi {
                    let k_row = &k_f32[(ki * nkv + kvh) * hd..(ki * nkv + kvh + 1) * hd];
                    let mut dot = 0.0f64;
                    for d in 0..hd {
                        let qs = half::f16::from_f32(q_row[d] * scale).to_f32() as f64;
                        dot += qs * (k_row[d] as f64);
                    }
                    scores[ki] = dot;
                    if dot > mx { mx = dot; }
                }
                let mut denom = 0.0f64;
                for s in &mut scores {
                    *s = (*s - mx).exp();
                    denom += *s;
                }
                for d in 0..hd {
                    let mut acc = 0.0f64;
                    for ki in 0..=qi {
                        acc += (scores[ki] / denom) * (v_f32[(ki * nkv + kvh) * hd + d] as f64);
                    }
                    let g = got[(qi * nh + h) * hd + d];
                    assert!(g.is_finite(), "non-finite output at hd={hd} outlier={outlier} qi={qi} h={h} d={d}: {g}");
                    max_ref = max_ref.max(acc.abs());
                    max_abs = max_abs.max((g as f64 - acc).abs());
                }
            }
        }
        let rel = max_abs / max_ref.max(1.0);
        eprintln!("attn_prefill_{hd} outlier={outlier}: max_abs={max_abs:.6e}, rel={rel:.6e} (max_ref={max_ref:.3})");
        assert!(rel < 2e-3, "precision drift too high for hd={hd} outlier={outlier}: max_abs={max_abs}, rel={rel}");
    }
    Ok(())
}
