use super::{
    adaptive_draft_len, adaptive_pause_after_miss, graded_draft_len, GpuModel,
    split_ends, split_shares, tally, KV_START,
};
use crate::backend::GpuTensor;
use crate::files::gguf::Gguf;
use crate::models::qwen::host::Model;
use crate::quant::GgmlType;

/// PLE tiled in slices gives the bits of the untiled block on the same input, and the conv
/// ring state carries across the slice boundary.
#[test]
fn ple_tiled_matches_untiled_bits() {
    let dir = std::env::temp_dir().join(format!("strata_ple_tile_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny.gguf");
    crate::testutil::make_qwen3(&path, 0);
    let gg = Gguf::open(&path).unwrap();
    let mut m = Model::exact(&gg).unwrap();
    m.cfg.hc_n = 4;
    m.cfg.hc_rank = 16;
    let c = &m.cfg;
    let (ne, hc) = (c.n_embd, c.hc_n);
    let d = hc * ne;
    let devs: Vec<Box<dyn crate::backend::Backend>> =
        [crate::backend::hip::Gpu::new(0).map(|g| Box::new(g) as Box<dyn crate::backend::Backend>),
         crate::backend::cuda::Gpu::new(0).map(|g| Box::new(g) as Box<dyn crate::backend::Backend>),
         crate::backend::vulkan::Vk::new(0).map(|g| Box::new(g) as Box<dyn crate::backend::Backend>)].into_iter().flatten().collect();
    if devs.is_empty() { eprintln!("SKIP: no GPU backend"); return; }
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    let vals = |n: usize, seed: f32| -> Vec<f32> { (0..n).map(|i| (((i as f32 * 0.7548777 + seed).fract()) - 0.5) * 2.0).collect() };
    for gpu in devs {
        let g = gpu.as_ref();
        let mk = |ty: GgmlType, rows: usize, cols: usize, v: Vec<f32>| -> GpuTensor {
            let b = g.zeros::<f32>(v.len()).unwrap();
            g.put(&v, &b, 0).unwrap();
            GpuTensor::new(ty, rows, cols, b)
        };
        let pl = super::Ple {
            key: mk(GgmlType::F32, d, ne, vals(d * ne, 0.1)),
            value: mk(GgmlType::F32, ne, ne, vals(ne * ne, 0.2)),
            norm_key: mk(GgmlType::F32, d, 1, vals(d, 0.3).into_iter().map(|v| v + 1.0).collect()),
            norm_query: mk(GgmlType::F32, d, 1, vals(d, 0.4).into_iter().map(|v| v + 1.0).collect()),
            norm_conv: mk(GgmlType::F32, d, 1, vals(d, 0.5).into_iter().map(|v| v + 1.0).collect()),
            conv: mk(GgmlType::F32, d, 4, vals(d * 4, 0.6)),
        };
        let nt = 2048;
        let x0 = vals(nt * d, 0.7);
        let e0 = vals(nt * ne, 0.8);
        let run = |tile: usize| -> (Vec<f32>, Vec<f32>) {
            let xb = g.zeros::<f32>(nt * d).unwrap();
            let eb = g.zeros::<f32>(nt * ne).unwrap();
            g.put(&x0, &xb, 0).unwrap();
            g.put(&e0, &eb, 0).unwrap();
            let ring = g.zeros::<f32>(16 * d).unwrap();
            let ple_step = g.zeros::<i32>(2).unwrap();
            let pt = if tile == 0 { nt } else { tile.min(nt).max(1) };
            let mut off = 0usize;
            let mut take = |n: usize| { let o = off; off += n; o };
            let (xn, lo, hg, h, pk, pq, pg, pn, pv) = (take(d * nt), take(m.cfg.hc_rank * nt), take(d * nt), take(d * nt),
                take(d * pt), take(d * pt), take(d * pt), take(d * pt), take(ne * pt));
            let slab = g.zeros::<f32>(off).unwrap();
            let sb = slab.addr();
            let a = super::HcAt { xn: sb + 4 * xn as u64, xnq: 0, lo: sb + 4 * lo as u64, hg: sb + 4 * hg as u64, inj: 0,
                h: sb + 4 * h as u64, hq: 0, emb: eb.addr(), pk: sb + 4 * pk as u64, pq: sb + 4 * pq as u64,
                pg: sb + 4 * pg as u64, pn: sb + 4 * pn as u64, pv: sb + 4 * pv as u64, xq: 0, part: 0, gemm: true };
            g.put(&[0i32, 0], &ple_step, 0).unwrap();
            super::ple_block(g, c, &pl, xb.addr(), eb.addr(), ring.addr(), ple_step.addr(), &ple_step, 0, nt, tile, &a).unwrap();
            (g.get::<f32>(&xb, 0, nt * d).unwrap(), g.get::<f32>(&ring, 0, 16 * d).unwrap())
        };
        let (xw, rw) = run(0);
        for tile in [1024usize, 333, 1] {
            let (xt, rt) = run(tile);
            assert!(bits(&xw) == bits(&xt), "PLE tiled in {tile} rows differs from the untiled block");
            assert!(bits(&rw) == bits(&rt), "PLE ring after tiling in {tile} rows differs");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn qsa_output_holds_both_layouts() {
    let words = super::qsa_output_words;
    assert_eq!(words(262144, 2048, 4096), 4096 * 2053);
    assert_eq!(words(262144, 2048, 4097), 4160 * 2049);
    assert_eq!(words(524288, 2048, 4096), 4096 * 4097);
    assert_eq!(words(262144, 2048, 0), super::TMAX * 2053);
}

#[test]
fn dflash_shortens_after_misses_and_recovers_within_cap() {
    let (mut block, mut streak) = (8, 0);
    for (accepted, expected) in [(0, 3), (2, 3), (0, 3), (0, 1), (1, 1), (0, 1), (1, 1), (1, 3)] {
        (block, streak) = super::dflash_probe(block, streak, accepted);
        assert_eq!((block - 1).min(3), expected);
    }
}

/// A parked state's shape is its buffers, not how many tokens it holds: a KV copy holds one row per token of its
/// own state, so the same layout parked at two lengths is one shape. A draft head set aside drops KV buffers, and
/// a different row width or slot buffer length is another shape.
#[test]
fn parked_shape_is_the_buffers_not_the_token_count() {
    // `kv` is each copy's length in bytes, as `snapshot_saved` writes it (`one row per token`).
    let parked = |ids: usize, slot: &[usize], kv: &[usize]| super::Parked { ids: vec![0; ids], owner: 0, sys: false,
        parts: vec![super::PartCopy { ple_prev: [0, 0], slot: slot.iter().map(|&n| vec![0u8; n]).collect(),
            kv: kv.iter().map(|&n| vec![0u8; n]).collect() }] };
    let base = parked(10, &[4], &[80]);
    assert!(base.same_shape(&parked(20, &[4], &[160])), "the same row width at twice the tokens is one shape");
    assert!(!base.same_shape(&parked(10, &[4], &[80, 80])), "a KV buffer the head set aside changes the shape");
    assert!(!base.same_shape(&parked(10, &[4], &[160])), "a wider KV row is another shape");
    assert!(!base.same_shape(&parked(10, &[8], &[80])), "a longer slot buffer is another shape");
    assert!(!base.same_shape(&parked(20, &[4], &[85])), "a copy that is not a whole row has no width");
    assert!(!base.same_shape(&parked(0, &[4], &[])), "a state with no tokens is not a shape");
    assert!(!base.same_shape(&parked(0, &[], &[])), "neither is one compared with an empty other");
    // The widths are compared by dividing, so no product of two lengths can wrap into a false equality. Both
    // lengths are real allocations, so a wrap would need an allocation no machine has; the division is what keeps
    // that from being the reason the check holds.
}

#[test]
fn cache_shrink_restores_on_setup_and_encoder_errors() {
    for setup_fails in [true, false] {
        let mut restored = false;
        let ready = if setup_fails { Err(anyhow::anyhow!("setup")) } else { Ok(()) };
        let result = super::after_cache_shrink::<()>(ready, || {
            assert!(!setup_fails);
            anyhow::bail!("encoder")
        }, || {
            restored = true;
            anyhow::bail!("restore")
        });
        assert!(restored);
        assert_eq!(result.unwrap_err().to_string(), if setup_fails { "setup" } else { "encoder" });
    }
}

/// Regression (Qwen3.8-27B, `--parallel 2`, `--kv q8`): a greedy decode past a slot's growing KV wrote the row at
/// `pos` before reserving it. `verify_greedy` — the forward `step_greedy` runs — was the one forward of the model
/// that did not call `kv_need`, so at `pos == cap` the KV store landed past the end of the buffer (the Vulkan
/// "device is gone" of a lost device, one row past a full cache).
#[test]
fn greedy_step_grows_the_kv_cache() {
    let dir = std::env::temp_dir().join(format!("strata_kv_grow_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny.gguf");
    crate::testutil::make_qwen3(&path, 0);
    let g = Gguf::open(&path).unwrap();
    let m = Model::exact(&g).unwrap();
    if let Ok(bk) = crate::backend::open(None, 0) {
        // Two slots and a context past KV_START: each slot's KV starts small and grows on demand, as under
        // `--parallel` (`load_slots` is what serve uses then).
        let ctx = KV_START + 8;
        let mut gm = GpuModel::load_slots(&m, bk, ctx, 0, 0, 2).unwrap();
        let cap0 = *gm.kv_cap.first().expect("a slot's KV that grows on demand");
        assert!(cap0 <= ctx, "{} rows for a {ctx}-token slot", cap0);
        // Decode up to the last row the slot holds: the cache is exactly full, nothing grew yet.
        let mut t = 1u32;
        while gm.pos < cap0 { t = gm.step_greedy(t).unwrap(); }
        assert_eq!(gm.kv_cap[0], cap0, "growth before pos {cap0}");
        // The step that writes row `cap0`: without the reservation it stored past the buffer instead.
        t = gm.step_greedy(t).unwrap();
        assert_eq!(gm.pos, cap0 + 1);
        assert!(gm.kv_cap[0] > cap0, "step_greedy at pos {cap0} left the KV at {} rows", gm.kv_cap[0]);
        // Rows past the old end are filled in a grown cache, and the decode goes on over them.
        gm.step_greedy(t).unwrap();
        assert_eq!(gm.pos, cap0 + 2);
    } else {
        eprintln!("SKIP: no GPU backend");
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// `step_greedy` past `ctx` reports the "context full" error `step` does, rather than forwarding past the end of
/// a KV that has no room left to grow into.
#[test]
fn greedy_step_bails_at_the_context_limit() {
    let dir = std::env::temp_dir().join(format!("strata_kv_ctx_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny.gguf");
    crate::testutil::make_qwen3(&path, 0);
    let g = Gguf::open(&path).unwrap();
    let m = Model::exact(&g).unwrap();
    if let Ok(bk) = crate::backend::open(None, 0) {
        // One slot: no growth, so the KV holds exactly `ctx` rows.
        let ctx = 32;
        let mut gm = GpuModel::load(&m, bk, ctx, 0, 0, 0).unwrap();
        for _ in 0..ctx { gm.step(1).unwrap(); }
        assert_eq!(gm.pos, ctx);
        let err = gm.step_greedy(1).unwrap_err().to_string();
        assert!(err.starts_with("context full"), "{err}");
    } else {
        eprintln!("SKIP: no GPU backend");
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// Layer counts given as shares come back as the same counts: a calibrated split loads as it was measured.
#[test]
fn split_ends_keep_layer_counts() {
    assert_eq!(split_ends(&[12.0, 28.0], 40), [0, 12, 40]);
    assert_eq!(split_ends(&[7.0, 13.0, 21.0], 41), [0, 7, 20, 41]);
    assert_eq!(split_ends(&[30.0, 70.0], 48), [0, 14, 48]);
}

/// A split part pays for its own layers; only the last part pays for the output head. Counting the whole model
/// on every part made a two-slot split believe it had room for one slot.
#[test]
fn a_split_part_counts_its_layers_and_the_last_the_head() {
    let dir = std::env::temp_dir().join(format!("strata_part_weights_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny.gguf");
    crate::testutil::make_qwen3(&path, 0);
    let g = Gguf::open(&path).unwrap();
    let m = Model::exact(&g).unwrap();
    let layers = super::part_weight_bytes(&m, 0..m.cfg.n_layer, false);
    let head = super::part_weight_bytes(&m, 0..0, true);
    let full = super::part_weight_bytes(&m, 0..m.cfg.n_layer, true);
    assert!(layers > 0 && head > 0);
    assert_eq!(full, layers + head);
    assert_eq!(super::part_weight_bytes(&m, 0..0, false), 0);
    // A range split in two adds up to the whole: no layer counted twice, none missed.
    let half = m.cfg.n_layer / 2;
    assert_eq!(super::part_weight_bytes(&m, 0..half, false) + super::part_weight_bytes(&m, half..m.cfg.n_layer, true), full);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn split_shares_take_one_positive_number_per_device() {
    assert_eq!(split_shares("30, 70", 2).unwrap(), [30.0, 70.0]);
    assert_eq!(split_shares("1,2.5,1", 3).unwrap(), [1.0, 2.5, 1.0]);
    for bad in ["30", "30,70,10", "30,0", "30,-1", "30,x", "30,inf", ""] {
        assert!(split_shares(bad, 2).unwrap_err().to_string().starts_with("--split"), "{bad:?}");
    }
}

#[test]
fn parallel_kv_resume_preserves_logits() {
    let Ok(device) = crate::backend::open(None, 0) else { return };
    let dir = std::env::temp_dir().join(format!("strata_resume_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny.gguf");
    crate::testutil::make_qwen3(&path, 0);
    let file = Gguf::open(&path).unwrap();
    let model = Model::exact(&file).unwrap();
    let mut g = GpuModel::load_slots(&model, device, 4096, 128, 0, 2).unwrap();
    let ids: Vec<_> = (0..1070).map(|i| i % 7 + 1).collect();
    g.prefill(&ids).unwrap();
    let expected = g.step(3).unwrap();
    g.reset().unwrap();
    g.prefill(&ids).unwrap();
    assert!(g.suspend_kv(0, 1).unwrap().is_none());
    let saved = g.suspend_kv(0, usize::MAX).unwrap().unwrap();
    assert_eq!(g.kv_cap[0], g.kv0);
    g.use_slot(1);
    g.prefill(&ids[..800]).unwrap();
    g.resume_kv(0, &saved).unwrap();
    g.use_slot(0);
    assert_eq!(g.step(3).unwrap(), expected);
    std::fs::remove_dir_all(dir).unwrap();
}

/// A prefill chunk belongs to its own slot after `between` ran another slot's decode. Writing it under the
/// decoding slot's state wrote past that slot's KV capacity (Qwen3.8-27B, `--parallel 2`, two 3k prompts).
#[test]
fn a_prefill_chunk_stays_on_its_slot_after_between() {
    let dir = std::env::temp_dir().join(format!("strata_prefill_slot_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny.gguf");
    crate::testutil::make_qwen3(&path, 0);
    let g = Gguf::open(&path).unwrap();
    let m = Model::exact(&g).unwrap();
    if let Ok(bk) = crate::backend::open(None, 0) {
        let mut gm = GpuModel::load_slots(&m, bk, 256, 16, 0, 2).unwrap();
        gm.short = 0;  // take the chunked prefill, not `step_all`
        // Without the scratch, or with a prompt of one chunk, `prefill_with` never calls `between` and the test
        // would pass without testing anything.
        let chunk = gm.pf.as_ref().expect("no batched prefill scratch: the prompt would go through `step_all`").chunk;
        // Slot 0 is decoding at position 1, as the other request is while a second prompt prefills.
        gm.step(1).unwrap();
        gm.use_slot(1);
        let tokens: Vec<u32> = (1..=20).map(|i| i % 7 + 1).collect();
        assert!(tokens.len() > chunk, "a {} token prompt is one chunk of {chunk}: `between` never runs", tokens.len());
        gm.prefill_with(&tokens, &mut |s| { s.use_slot(0); Ok(()) }).unwrap();
        assert_eq!((gm.cur, gm.pos), (1, tokens.len()), "the next chunk ran on slot {}", gm.cur);
        gm.use_slot(0);
        assert_eq!(gm.pos, 1, "the decoding slot's position moved");
    } else {
        eprintln!("SKIP: no GPU backend");
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// R1: a layer's routing gives the hit rate its numbers; a slot < 0 is an expert left on the CPU.
#[test]
fn routing_tally_of_a_partial_cache_counts_every_miss() {
    let r = [(4, 0.5, 3), (11, 0.25, -1), (7, 0.25, 0), (9, 0.0, -1)];
    assert_eq!(tally(&r), (2, 2));
    assert_eq!(tally(&[(1, 1.0, -1); 8]), (0, 8));
}

/// R1: a fully resident layer cannot miss, which is what the fast path asserts instead of reading the mailbox.
#[test]
fn routing_tally_of_a_resident_layer_has_no_miss() {
    let r: Vec<(i32, f32, i32)> = (0..8).map(|e| (e, 0.125, e)).collect();
    assert_eq!(tally(&r), (8, 0));
}

#[test]
fn adaptive_spec_keeps_depth_until_acceptance_collapses() {
    // Cold start has a full 12-step window (adapt_window initializes to 0x0FFF).
    assert_eq!(adaptive_draft_len(4, 12, 6, false, false), 4);
    // Fully resident: one bad step does not throw away MTP depth.
    assert_eq!(adaptive_draft_len(4, 11, 5, false, false), 4);
    assert_eq!(adaptive_draft_len(4, 6, 2, false, false), 4);
    // Fully resident, sustained collapse: one draft, then pause.
    assert_eq!(adaptive_draft_len(4, 2, 0, false, false), 1);
    assert!(adaptive_pause_after_miss(2, 0, false, false));
    // Partial MoE keeps the stricter threshold; no draft slot stays no draft.
    assert_eq!(adaptive_draft_len(4, 10, 6, true, false), 1);
    assert_eq!(adaptive_draft_len(4, 11, 5, true, false), 4);
    assert_eq!(adaptive_draft_len(4, 7, 4, true, true), 4);
    assert_eq!(adaptive_draft_len(4, 6, 3, true, true), 1);
    assert_eq!(adaptive_draft_len(1, 0, 0, false, false), 1);
    // Partial MoE, MTP: a miss pauses drafting only once acceptance has collapsed, as on a fully resident run.
    assert!(!adaptive_pause_after_miss(8, 3, true, false));
    assert!(adaptive_pause_after_miss(2, 0, true, false));
    // Partial MoE, EAGLE3 keeps its own threshold.
    assert!(adaptive_pause_after_miss(3, 1, true, true));
    assert!(!adaptive_pause_after_miss(4, 1, true, true));
    // The number of drafts steps down k -> 2 -> 1 as acceptance falls.
    assert_eq!(graded_draft_len(3, 11, 11, 11), 3);
    assert_eq!(graded_draft_len(3, 10, 11, 11), 1);
    assert_eq!(graded_draft_len(3, 7, 7, 5), 3);
    assert_eq!(graded_draft_len(3, 6, 7, 5), 2);
    assert_eq!(graded_draft_len(3, 5, 7, 5), 2);
    assert_eq!(graded_draft_len(3, 4, 7, 5), 1);
}

#[test]
fn kv_retry_needs_the_entire_replacement() {
    let mib = 1 << 20;
    let need = super::kv_replacement_bytes(768 * mib, 3072, 4096);
    assert_eq!(need, 1024 * mib);
    let short = super::kv_growth_shrink(need, 512 * mib, 512 * mib);
    assert_eq!(short, 1088 * mib);
}

#[test]
fn kv_growth_shrink_covers_vram_margin() {
    let (need, free, margin) = (70usize << 20, 515usize << 20, 1024usize << 20);
    let short = super::kv_growth_shrink(need, free, margin);
    assert_eq!(short, (70 + 1024 - 515 + 64) << 20);
    assert!(free + short >= need + margin, "after the shrink and growth the margin is still free");
    // When free is below the margin, the old `need - free + 64 MiB` left only 64 MiB after the growth.
    let old = need.saturating_sub(free).saturating_add(64 << 20);
    assert!(free + old - need < margin);
    // A shrink never underflows when free already covers margin + need.
    assert_eq!(super::kv_growth_shrink(10 << 20, 2000 << 20, margin), 64 << 20);
}

/// The fast-path method is off without a cache (CPU experts or a dense model): the compile-time check that the
/// signature stays usable by `Runner::finish`.
#[test]
fn no_cache_has_no_fast_path_bytes() {
    fn _uses(g: &GpuModel) -> (bool, usize) { (g.expert_fast_path(), g.expert_bytes_per_token()) }
}
/// Device 0 of HIP, else of CUDA; `None` (skip, with both reasons) when neither opens. A HIP error of any kind
/// skips: in one process HIP does not open again after a Vulkan test (`backend::open(None, ..)` on an AMD card)
/// ran between two HIP ones (`hipInit`: no ROCm-capable device).
fn test_device(name: &str) -> Option<Box<dyn crate::backend::Backend>> {
    let hip = match crate::backend::hip::Gpu::new(0) {
        Ok(g) => return Some(Box::new(g)),
        Err(e) => e,
    };
    match crate::backend::cuda::Gpu::new(0) {
        Ok(g) => Some(Box::new(g)),
        Err(e) if e.chain().any(|c| c.to_string() == "CUDA init") => {
            eprintln!("{name}: no HIP or CUDA device, skipping (hip: {hip:#}; cuda: {e:#})");
            None
        }
        Err(e) => panic!("{name}: CUDA device 0: {e:#}"),
    }
}

/// Run `f` on the model at `STRATA_MODEL` (skipped without it or a HIP or CUDA device), one slot of 2048 positions
/// whose attention K/V starts at `KV_START` and grows. Expert placement and the prefill's CPU share are fixed, so
/// two runs of one prompt compute the same bits.
fn with_growing_slot(name: &str, f: impl FnOnce(&mut GpuModel<'_>)) { with_growing_slot_ctx(name, 2048, f) }

/// `with_growing_slot` with a context of `ctx` positions.
fn with_growing_slot_ctx(name: &str, ctx: usize, f: impl FnOnce(&mut GpuModel<'_>)) {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(p) = std::env::var_os("STRATA_MODEL") else { return eprintln!("{name}: STRATA_MODEL unset, skipping") };
    let Ok(g) = crate::files::gguf::Gguf::open(p.as_ref()) else { return eprintln!("{name}: {} is not a readable GGUF, skipping", std::path::Path::new(&p).display()) };
    let Some(gpu) = test_device(name) else { return };
    let m = crate::models::qwen::host::Model::exact(&g).unwrap();
    crate::settings::update(|s| { s.fixed_experts = true; s.cpu_frac = Some(0.5); });
    let gm = GpuModel::load(&m, gpu, ctx, 256, 3000 << 20, 0);
    crate::settings::update(|s| s.fixed_experts = false);
    let mut gm = gm.unwrap();
    gm.adapt_every = 0;
    assert_eq!((gm.kv_cap.as_slice(), gm.kv0), (&[super::KV_START][..], super::KV_START), "{name}: the slot's K/V does not grow");
    f(&mut gm);
    crate::settings::update(|s| s.cpu_frac = None);
}

/// The current slot's attention K and V caches, read back.
fn attn_kv(gm: &GpuModel) -> Vec<Vec<u8>> {
    gm.layers.iter().filter_map(|l| match &l.mixer { super::Mixer::Attn { kc, vc, .. } => Some([&kc[gm.cur], &vc[gm.cur]]), _ => None })
        .flatten().map(|b| gm.gpu.get::<u8>(b, 0, b.len()).unwrap()).collect()
}

/// `n` token ids from `seed`, past the control tokens.
fn prompt(n: usize, seed: u32) -> Vec<u32> { (0..n as u32).map(|i| 100 + (i * 7919 + seed) % 20000).collect() }

/// The token after `first` and the `n - 1` greedy steps after it.
fn greedy(gm: &mut GpuModel, first: &[f32], n: usize) -> Vec<u32> {
    let mut t = crate::cpu::ops::argmax(first) as u32;
    let mut out = vec![];
    for _ in 0..n { out.push(t); t = crate::cpu::ops::argmax(&gm.step(t).unwrap()) as u32; }
    out
}

/// `greedy` through `step_greedy` (the argmax on the GPU), the decode of `generate` and `bench`.
fn greedy_gpu(gm: &mut GpuModel, first: &[f32], n: usize) -> Vec<u32> {
    let mut t = crate::cpu::ops::argmax(first) as u32;
    let mut out = vec![];
    for _ in 0..n { out.push(t); t = gm.step_greedy(t).unwrap(); }
    out
}

/// A greedy decode on the GPU's argmax past the K/V the prompt reserved grows the slot (`verify_greedy` had no
/// `kv_need` and wrote past the cap) and decodes what `step` does.
#[test]
fn greedy_decode_grows_past_the_prompt_reserve() {
    with_growing_slot("greedy_decode_grows_past_the_prompt_reserve", |gm| {
        let (p, n) = (prompt(700, 1), 400);
        let first = gm.prefill(&p).unwrap();
        let reserved = gm.kv_cap[0];
        assert!(p.len() + n > reserved, "the decode stays inside the {reserved} rows the prompt reserved");
        let got = greedy_gpu(gm, &first, n);
        assert!(gm.kv_cap[0] >= p.len() + n - 1, "cap {} after {} positions", gm.kv_cap[0], gm.pos);
        gm.reset().unwrap();
        let again = gm.prefill(&p).unwrap();
        assert_eq!(first, again);
        let want = greedy(gm, &again, n);
        let at = got.iter().zip(&want).position(|(a, b)| a != b);
        eprintln!("greedy_decode_grows_past_the_prompt_reserve: cap {reserved} -> grown; step_greedy and step part at {at:?}");
        assert_eq!(got, want, "step_greedy past the reserve decodes other tokens than step");
        gm.reset().unwrap();
    });
}

#[test]
fn shortlist_oob_sliding_window_and_prompt_ratio() {
    use super::update_short_oob;
    let mut in_set = vec![true; 100];
    in_set[99] = false; // OOB token (e.g. CJK or rare symbol)
    // 1. Long 25K code prompt with 30 scattered Unicode/OOB tokens (< 5%): stays enabled.
    let mut long_code = vec![10u32; 25_000];
    for i in 0..30 { long_code[i * 800] = 99; }
    assert!(update_short_oob(&in_set, 0, &long_code).1);
    // 2. Long CJK prompt (20% OOB > 5%): disables immediately.
    let mut long_cjk = vec![10u32; 1000];
    for i in (0..1000).step_by(5) { long_cjk[i] = 99; }
    assert!(!update_short_oob(&in_set, 0, &long_cjk).1);
    // 3. 20K code decode with 1 OOB symbol every 200 tokens: never triggers > 4 in 64-tok window.
    let mut win = 0u64;
    for step in 0..5000 {
        let toks = if step % 50 == 0 { [99, 10, 11, 12] } else { [10, 11, 12, 13] };
        let (nw, keep) = update_short_oob(&in_set, win, &toks);
        assert!(keep, "scattered symbol at step {step} falsely disabled shortlist");
        win = nw;
    }
    // 4. Model switches to CJK during decode: disables within 5 OOB tokens.
    let (_, keep) = update_short_oob(&in_set, win, &[99, 99, 99, 99, 99]);
    assert!(!keep);
}


/// `reset` gives a grown slot's K/V back: the caches return to `kv0` positions and read zero, and the same prompt
/// after it computes the bits it did before the shrink (also the control that the next test's bitwise
/// comparison relies on).
#[test]
fn reset_shrinks_a_grown_slot() {
    with_growing_slot("reset_shrinks_a_grown_slot", |gm| {
        let (p, kv0) = (prompt(700, 0), gm.kv0);
        let first = gm.prefill(&p).unwrap();
        let grown = gm.kv_cap[0];
        assert!(grown > kv0 && grown >= p.len(), "cap {grown} after {} tokens", p.len());
        let lens: Vec<usize> = attn_kv(gm).iter().map(Vec::len).collect();
        gm.reset().unwrap();
        assert_eq!(gm.kv_cap[0], kv0);
        assert!(gm.pos == 0 && gm.saved_ids.is_empty() && gm.sys.is_none());
        for (i, (b, n)) in attn_kv(gm).iter().zip(&lens).enumerate() {
            assert_eq!(b.len(), n / grown * kv0, "buffer {i}");
            assert!(b.iter().all(|&x| x == 0), "buffer {i} is not zeroed");
        }
        let again = gm.prefill(&p).unwrap();
        assert_eq!(gm.kv_cap[0], grown);
        let diff = first.iter().zip(&again).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
        eprintln!("reset_shrinks_a_grown_slot: max |dlogit| before and after the shrink {diff}");
        assert!(first == again, "the prompt after the shrink computes other logits (max diff {diff})");
    });
}

/// The serve flow of a reused prefix: a slot's state is saved at a grown K/V cap, another prompt parks it and
/// resets the slot (which shrinks its K/V to `kv0`), and the first prompt again takes it back (`unpark` regrows
/// the K/V and copies the parked rows in). The restored rows, the logits and 16 greedy tokens are those of the
/// slot before it shrank.
#[test]
fn unpark_regrows_a_shrunk_slot() {
    with_growing_slot("unpark_regrows_a_shrunk_slot", |gm| {
        gm.cache_ram = 4 << 30;
        let resident = gm.cache.as_ref().map(|c| c.resident_count());
        let (p, q, kv0) = (prompt(700, 0), prompt(40, 5), gm.kv0);
        let k = p.len() - 1;
        let rows = |gm: &GpuModel| -> Vec<Vec<u8>> { let cap = gm.kv_cap[0]; attn_kv(gm).into_iter().map(|b| b[..b.len() / cap * k].to_vec()).collect() };
        let (l0, reused) = gm.prefill_cached(&p, 0, k).unwrap();
        let grown = gm.kv_cap[0];
        assert!(reused == 0 && grown > kv0, "reused {reused}, cap {grown}");
        let kv_want = rows(gm);
        let want = greedy(gm, &l0, 16);
        // Another prompt parks P's state and resets the slot.
        let (_, reused) = gm.prefill_cached(&q, 0, q.len() - 1).unwrap();
        assert_eq!(reused, 0);
        assert_eq!(gm.kv_cap[0], kv0, "the reset did not shrink the slot");
        assert!(gm.parked.len() == 1 && gm.parked[0].ids == p[..k], "P's state is not parked");
        // P again: its parked state comes back into the regrown K/V.
        let (l1, reused) = gm.prefill_cached(&p, 0, k).unwrap();
        assert_eq!(reused, k, "P's state was not taken back");
        assert_eq!(gm.kv_cap[0], grown);
        for (i, (a, b)) in rows(gm).iter().zip(&kv_want).enumerate() { assert!(a == b, "K/V buffer {i}: the restored rows differ"); }
        let diff = l0.iter().zip(&l1).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
        eprintln!("unpark_regrows_a_shrunk_slot: max |dlogit| of the never-shrunk and the unparked slot {diff}");
        assert!(l0 == l1, "the unparked slot computes other logits (max diff {diff})");
        assert_eq!(greedy(gm, &l1, 16), want);
        assert_eq!(gm.cache.as_ref().map(|c| c.resident_count()), resident, "experts were released: placement changed");
    });
}

/// A slot whose K/V cannot grow past `fail` positions keeps a sliding window and decodes on. Its reference is the
/// same prompt on a slot that holds every position and attends through the same window (`kv_win` set by hand,
/// nothing dropped): the windowed slot must give the same greedy tokens. The prompt is long enough that the QSA
/// indexer selects blocks inside the window, and the decode slides the window again. Also prints where a fresh
/// slot given only the window's last positions parts from it: that is not a sliding window of a model with
/// stacked attention and DeltaNet layers (the window's first K/V rows saw the positions before it), so it is
/// reported, not asserted.
#[test]
fn a_slot_that_cannot_grow_slides_its_window() {
    with_growing_slot_ctx("a_slot_that_cannot_grow_slides_its_window", 8192, |gm| {
        use std::sync::atomic::Ordering::Relaxed;
        // 7020 positions end the prefill 21 rows short of the cap the window gets (4096), so the decode slides too.
        let (p, n, fail) = (prompt(7020, 3), 40, 5632);
        let deltas = gm.layers.iter().filter(|l| matches!(l.mixer, super::Mixer::Delta { .. })).count();
        super::KV_FAIL_ABOVE.store(fail, Relaxed);
        gm.kv_window_on = false;
        let off = gm.prefill(&p);
        gm.reset().unwrap();
        gm.kv_window_on = true;
        let first = gm.prefill(&p);
        super::KV_FAIL_ABOVE.store(usize::MAX, Relaxed);
        let off = off.err().expect("the slot opened a window without being allowed to");
        assert!(off.chain().any(|c| c.to_string().contains("no VRAM to grow")), "{off:#}");
        let first = first.unwrap();
        let (cap, w, drop) = (gm.kv_cap[0], gm.kv_win[0], gm.kv_drop[0]);
        eprintln!("windowed: cap {cap}, window {w}, dropped {drop} of {} positions; {deltas} DeltaNet layers", p.len());
        assert!(cap <= fail && w > 0 && w == cap - gm.kv_slack() && drop > 0, "no window: cap {cap}, window {w}, drop {drop}");
        let got = greedy_gpu(gm, &first, n);
        assert!(gm.kv_drop[0] > drop, "the decode did not slide the window (drop {drop})");
        // The last decode step's cell list (row 0, the last QSA layer): selective, and every cell inside the window.
        // A model without QSA (e.g. a dense test model) has no cell list to check.
        if let Some(q) = gm.qsa.as_ref() {
            let row = gm.pos - 1 - gm.kv_drop[0];
            let sel = gm.gpu.get::<i32>(&q.sel, 0, q.sst).unwrap();
            assert!(sel[0] >= 0, "the decode attended its window densely: QSA never selected");
            let cells = &sel[1..1 + sel[0] as usize];
            assert!(cells.iter().all(|&c| c as usize + w > row && c as usize <= row), "a QSA cell outside rows {} ..= {row}: {cells:?}", row + 1 - w);
        }
        // The reference: every position in the cache, the same window.
        gm.reset().unwrap();
        gm.kv_need(0, p.len() + n).unwrap();
        gm.kv_win[0] = w;
        gm.gpu.graph_clear().unwrap();
        let l_ref = gm.prefill(&p).unwrap();
        assert_eq!(gm.kv_drop[0], 0);
        let diff = first.iter().zip(&l_ref).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
        let want = greedy_gpu(gm, &l_ref, n);
        eprintln!("a_slot_that_cannot_grow_slides_its_window: max |dlogit| after the prompt, windowed vs reference {diff}");
        eprintln!("  windowed  {got:?}\n  reference {want:?}");
        assert_eq!(got, want, "the windowed slot decodes other tokens than the reference window");
        // A fresh slot on the last `w` positions only.
        gm.reset().unwrap();
        let l_fresh = gm.prefill(&p[p.len() - w..]).unwrap();
        let fresh = greedy_gpu(gm, &l_fresh, n);
        match got.iter().zip(&fresh).position(|(a, b)| a != b) {
            Some(i) => eprintln!("  fresh on the last {w} positions parts at step {i}: {fresh:?}"),
            None => eprintln!("  fresh on the last {w} positions gives the same {n} tokens"),
        }
        gm.reset().unwrap();
    });
}
