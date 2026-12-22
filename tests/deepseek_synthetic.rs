//! A tiny synthetic DeepSeek-V4.1 (`deepseek41`) GGUF built on disk: 2 layers (a window layer with Engram, a CSA
//! layer that is its own compressor and indexer source), 8 routed experts, 2 used. The CPU reference forward gives
//! the logits of every position; the GPU-offloaded forward must match them with every expert in VRAM, with a cache
//! too small for the experts (eviction and staging), and with no expert budget at all.
//! The tests serialize environment changes and device state with the same process-local mutex.
mod common;
use rusting_strata::deepseek::{DsConfig, forward::DsModel, mat};
use rusting_strata::gguf::Gguf;
use std::io::Write;

fn write_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}
fn kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
    write_str(buf, k);
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&v.to_le_bytes());
}
fn kv_f32(buf: &mut Vec<u8>, k: &str, v: f32) {
    write_str(buf, k);
    buf.extend_from_slice(&6u32.to_le_bytes());
    buf.extend_from_slice(&v.to_le_bytes());
}
fn kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
    write_str(buf, k);
    buf.extend_from_slice(&8u32.to_le_bytes());
    write_str(buf, v);
}
fn kv_u32_arr(buf: &mut Vec<u8>, k: &str, vs: &[u32]) {
    write_str(buf, k);
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&(vs.len() as u64).to_le_bytes());
    for &v in vs { buf.extend_from_slice(&v.to_le_bytes()); }
}
fn kv_f32_arr(buf: &mut Vec<u8>, k: &str, vs: &[f32]) {
    write_str(buf, k);
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&6u32.to_le_bytes());
    buf.extend_from_slice(&(vs.len() as u64).to_le_bytes());
    for &v in vs { buf.extend_from_slice(&v.to_le_bytes()); }
}

const N_EMBD: usize = 256;
const N_FF: usize = 256;
const N_VOCAB: usize = 64;
pub const N_EXPERT: usize = 8;

#[derive(Clone, Copy, PartialEq)]
enum Layout { Small, Sparse, Bench, Wide, Experts }

fn metadata(layout: Layout) -> (Vec<u8>, u64) {
    let mut kv = Vec::new();
    let mut n = 0u64;
    macro_rules! add { ($f:ident, $k:expr, $v:expr) => { $f(&mut kv, &format!("deepseek41.{}", $k), $v); n += 1; }; }
    kv_str(&mut kv, "general.architecture", "deepseek41");
    n += 1;
    // Tiny byte BPE so the same fixture can exercise HTTP scheduling.
    kv_str(&mut kv, "tokenizer.ggml.model", "gpt2");
    kv_str(&mut kv, "tokenizer.ggml.pre", "joyai-llm");
    kv_u32_arr(&mut kv, "tokenizer.ggml.token_type", &[1; N_VOCAB]);
    for (key, len) in [("tokenizer.ggml.tokens", N_VOCAB), ("tokenizer.ggml.merges", 0)] {
        write_str(&mut kv, key);
        kv.extend_from_slice(&9u32.to_le_bytes());
        kv.extend_from_slice(&8u32.to_le_bytes());
        kv.extend_from_slice(&(len as u64).to_le_bytes());
        for ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<>".chars().take(len) {
            write_str(&mut kv, &ch.to_string());
        }
    }
    n += 5;
    let experts = layout == Layout::Experts;
    let small = experts || layout == Layout::Small;
    let wide = layout == Layout::Wide;
    let bench = wide || layout == Layout::Bench;
    if small {
        add!(kv_u32, "block_count", 2);
        add!(kv_u32_arr, "attention.compress_ratios", &[0, 2]);
        add!(kv_u32_arr, "attention.kv_source_layers", &[1]);
        add!(kv_u32_arr, "attention.indexer.source_layers", &[1]);
    } else {
        // Layer 2 reuses both selections and KV, layer 4 only KV. Layer 3
        // selects candidate blocks for layer 4 and its own top-k independently.
        add!(kv_u32, "block_count", 5);
        add!(kv_u32_arr, "attention.compress_ratios", &[0, 2, 2, 1, 1]);
        add!(kv_u32_arr, "attention.kv_source_layers", &[1, 3]);
        add!(kv_u32_arr, "attention.indexer.source_layers", &[1, 3, 4]);
        add!(kv_u32, "attention.indexer.candidate_source_layer", 3);
        add!(kv_u32, "attention.indexer.candidate_block_size", if bench { 8 } else { 2 });
        add!(kv_u32, "attention.indexer.candidate_top_k_blocks", if bench { 128 } else { 3 });
    }
    add!(kv_u32, "context_length", if bench { 65536 } else { 8192 });
    add!(kv_u32, "embedding_length", N_EMBD as u32);
    add!(kv_u32, "attention.head_count", if wide { 64 } else { 4 });
    add!(kv_u32, "attention.key_length", if wide { 512 } else if bench { 128 } else if experts { 64 } else { 32 });
    add!(kv_u32, "rope.dimension_count", if wide { 64 } else { 16 });
    add!(kv_u32, "attention.q_lora_rank", if wide { 128 } else if experts { 64 } else { 32 });
    add!(kv_u32, "attention.output_group_count", if wide { 8 } else { 2 });
    add!(kv_u32, "attention.output_lora_rank", if wide { 64 } else if experts { 32 } else { 16 });
    add!(kv_f32, "attention.layer_norm_rms_epsilon", 1e-6);
    add!(kv_u32, "attention.sliding_window", if bench { 128 } else { 4 });
    add!(kv_u32, "hyper_connection.count", 4);
    add!(kv_f32, "hyper_connection.epsilon", 1e-6);
    add!(kv_u32, "hyper_connection.sinkhorn_iterations", 20);
    add!(kv_u32, "expert_count", if experts { 64 } else { N_EXPERT as u32 });
    add!(kv_u32, "expert_used_count", if experts { 6 } else { 2 });
    add!(kv_u32, "expert_feed_forward_length", N_FF as u32);
    add!(kv_u32, "expert_shared_count", 1);
    add!(kv_u32, "expert_gating_func", 3);
    add!(kv_u32, "expert_weights_norm", 1);
    add!(kv_f32, "expert_weights_scale", 1.5);
    add!(kv_f32_arr, "swiglu_clamp_exp", &[10.0, 0.0, 10.0, 0.0, 10.0][..if small { 2 } else { 5 }]);
    add!(kv_f32_arr, "swiglu_clamp_shexp", &[10.0, 0.0, 10.0, 0.0, 10.0][..if small { 2 } else { 5 }]);
    add!(kv_f32, "rope.freq_base", 10000.0);
    add!(kv_f32, "attention.compress_rope_freq_base", 160000.0);
    add!(kv_f32, "rope.scaling.factor", 4.0);
    add!(kv_u32, "rope.scaling.original_context_length", 64);
    add!(kv_f32, "rope.scaling.yarn_beta_fast", 32.0);
    add!(kv_f32, "rope.scaling.yarn_beta_slow", 1.0);
    add!(kv_u32, "attention.indexer.head_count", if small { 2 } else { 32 });
    add!(kv_u32, "attention.indexer.key_length", if small { 16 } else { 128 });
    add!(kv_u32, "attention.indexer.top_k", match layout { Layout::Small => 8, Layout::Sparse => 3, Layout::Bench | Layout::Wide | Layout::Experts => 512 });
    // Engram on layer 0: 3-grams, 2 heads per n-gram, 4 hashed columns of 8 floats.
    add!(kv_u32_arr, "ple.layers", &[0]);
    add!(kv_u32, "ple.ngram_size", 3);
    add!(kv_u32, "ple.heads_per_ngram", 2);
    add!(kv_u32_arr, "ple.layer_multipliers", &[3, 5, 7]);
    add!(kv_u32_arr, "ple.head_offsets", &[0, 7, 18, 31]);
    add!(kv_u32_arr, "ple.head_vocab_sizes", &[7, 11, 13, 17]);
    add!(kv_u32_arr, "engram.token_map", &(0..N_VOCAB as u32).map(|t| t % 40).collect::<Vec<_>>());
    add!(kv_u32, "engram.pad_token_id", 0);
    add!(kv_u32, "embedding_length_per_layer_input", 8);
    (kv, n)
}

/// Write the GGUF: every tensor F32 except the routed experts, which are Q8_0 when `q8`.
fn write(path: &std::path::Path, tensors: &[(String, Vec<u64>)], q8: bool, layout: Layout) {
    let (kv, n_kv) = metadata(layout);
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&n_kv.to_le_bytes());
    hdr.extend_from_slice(&kv);
    let mut data = Vec::new();
    let mut seed = 7u32;
    for (name, dims) in tensors {
        let len: usize = dims.iter().map(|&d| d as usize).product();
        // Norm weights near 1, everything else small: the hyper-connection mix stays well conditioned.
        let (scale, bias) = if name.ends_with("norm.weight") { (0.05, 1.0) } else if name.contains("hc_") { (0.1, 0.0) } else { (0.08, 0.0) };
        let vals: Vec<f32> = (0..len).map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            bias + scale * (((seed >> 8) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0)
        }).collect();
        let pad = (32 - data.len() % 32) % 32;
        data.resize(data.len() + pad, 0);
        let off = data.len() as u64;
        write_str(&mut hdr, name);
        hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims { hdr.extend_from_slice(&d.to_le_bytes()); }
        let quant = q8 && name.contains("_exps");
        hdr.extend_from_slice(&(if quant { 8u32 } else { 0 }).to_le_bytes());
        hdr.extend_from_slice(&off.to_le_bytes());
        if quant {
            for b in vals.chunks_exact(32) {
                let d = b.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
                data.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
                data.extend(b.iter().map(|v| (if d == 0.0 { 0.0 } else { (v / d).round() }) as i8 as u8));
            }
        } else {
            for v in vals { data.extend_from_slice(&v.to_le_bytes()); }
        }
    }
    let pad = (32 - hdr.len() % 32) % 32;
    hdr.resize(hdr.len() + pad, 0);
    let mut f = std::fs::File::create(path).unwrap();
    f.write_all(&hdr).unwrap();
    f.write_all(&data).unwrap();
}

/// The model's file: the metadata alone fixes the tensor table (`DsConfig::expected_tensors`), so a first file with
/// only `token_embd` (and the Engram table) gives the config that lists the rest.
fn build(path: &std::path::Path, q8: bool, layout: Layout) {
    // The Engram table too: a file with Engram metadata and no table does not open.
    write(path, &[("token_embd.weight".into(), vec![N_EMBD as u64, N_VOCAB as u64]), ("per_layer_token_embd.weight".into(), vec![8, 48])], false, layout);
    let cfg = DsConfig::from_gguf(&Gguf::open(path).unwrap()).unwrap();
    let mut tensors = cfg.expected_tensors();
    for i in 0..cfg.n_layer { tensors.push((format!("blk.{i}.exp_probs_b_vl.bias"), vec![cfg.n_expert as u64])); }
    write(path, &tensors, q8, layout);
    let g = Gguf::open(path).unwrap();
    DsConfig::from_gguf(&g).unwrap().validate(&g).unwrap();
}

/// Generate a reproducible attention benchmark without downloading model weights.
#[test]
#[ignore = "set STRATA_DS_FIXTURE to a new GGUF path"]
fn write_sparse_fixture() {
    let path = std::path::PathBuf::from(std::env::var_os("STRATA_DS_FIXTURE").unwrap());
    assert!(!path.exists());
    let layout = match std::env::var("STRATA_DS_LAYOUT").as_deref() {
        Ok("wide") => Layout::Wide,
        Ok("experts") => Layout::Experts,
        _ => Layout::Bench,
    };
    build(&path, layout == Layout::Experts, layout);
}

const PROMPT: [u32; 16] = [3, 17, 42, 5, 9, 60, 1, 33, 12, 12, 48, 7, 25, 63, 2, 19];

/// The logits of every position, one token at a time.
fn run(g: &Gguf) -> Vec<Vec<f32>> {
    let mut m = DsModel::new(g).unwrap();
    PROMPT.iter().map(|&t| m.step(t)).collect()
}

/// The logits after PROMPT[..8] and after PROMPT[8..], each fed by `prefill` (layer-major chunks of 3 tokens).
fn chunked(g: &Gguf) -> Vec<Vec<f32>> {
    set("STRATA_DS_CHUNK", Some("3"));
    let mut m = DsModel::new(g).unwrap();
    let r = vec![m.prefill(&PROMPT[..8]), m.prefill(&PROMPT[8..])];
    set("STRATA_DS_CHUNK", None);
    r
}

fn worst(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    a.iter().zip(b).flat_map(|(x, y)| x.iter().zip(y).map(|(p, q)| (p - q).abs())).fold(0.0, f32::max)
}

/// ||a - b|| / ||b|| over every position.
fn rel_l2(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    let d: f32 = a.iter().flatten().zip(b.iter().flatten()).map(|(p, q)| (p - q) * (p - q)).sum();
    (d / b.iter().flatten().map(|q| q * q).sum::<f32>()).sqrt()
}

fn set(k: &str, v: Option<&str>) {
    // SAFETY: both tests hold the same mutex while reading or setting these variables.
    unsafe { match v { Some(v) => std::env::set_var(k, v), None => std::env::remove_var(k) } }
}

/// The bytes of the plain weights and of one routed expert matrix: a budget for a few resident experts.
fn sizes(g: &Gguf) -> (usize, usize) {
    let plain = g.tensors.iter().filter(|(n, _)| !n.contains("_exps")).map(|(_, t)| g.bytes(t).len()).sum();
    let ex = g.tensors.iter().find(|(n, _)| n.contains("_exps")).map(|(_, t)| g.bytes(t).len() / N_EXPERT).unwrap();
    (plain, ex)
}

#[test]
fn grouped_prefill_matches_single_chunks_bitwise_on_cpu() {
    use common::EnvVar;
    use rusting_strata::deepseek::forward::IMAGE;
    let lock = common::gpu_lock();
    let _cpu = EnvVar::set(&lock, "STRATA_DS_GPU", "0");
    let _chunk = EnvVar::set(&lock, "STRATA_DS_CHUNK", "3");
    mat::dev_free();
    let path = std::env::temp_dir().join(format!("strata_ds_group_{}.gguf", std::process::id()));
    for q8 in [false, true] {
        build(&path, q8, Layout::Small);
        let g = Gguf::open(&path).unwrap();
        let run = |group: &str, host: &str| {
            let _host = EnvVar::set(&lock, "STRATA_DS_PREFILL_HOST", host);
            let _group = EnvVar::set(&lock, "STRATA_DS_PREFILL_GROUP", group);
            let mut m = DsModel::new(&g).unwrap();
            assert!(mat::dev_info().is_none());
            // Four full chunks, a short tail and the final logit step. Continue at a nonzero
            // position with an image-only chunk, then check the cache on the next decode.
            let mut result = m.prefill(&PROMPT[..15]);
            let ids = [IMAGE, IMAGE, IMAGE, 9, IMAGE, 5, 2, IMAGE];
            let rows: Vec<_> = (1..=5).map(|i| vec![0.03 * i as f32; N_EMBD]).collect();
            result.extend(m.prefill_images(&ids, &rows).unwrap());
            result.extend(m.step(PROMPT[15]));
            assert_eq!(result.len(), 3 * N_VOCAB);
            assert!(result.iter().all(|v| v.is_finite()));
            result.into_iter().map(f32::to_bits).collect::<Vec<_>>()
        };
        let single = run("1", "0");
        for group in ["1", "2", "4", "8"] {
            assert_eq!(run(group, "1"), single, "host q8={q8}, group={group}");
        }
        for group in ["2", "4", "8"] {
            assert_eq!(run(group, "0"), single, "q8={q8}, group={group}");
        }
    }
    mat::dev_free();
    std::fs::remove_file(path).unwrap();
}

#[test]
fn synthetic_gpu_offload_matches_cpu_reference() {
    let _gpu = common::gpu_lock();
    let dir = std::env::temp_dir().join(format!("strata_ds_synth_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for q8 in [false, true] {
        let path = dir.join(format!("tiny_ds_{}.gguf", if q8 { "q8" } else { "f32" }));
        build(&path, q8, Layout::Small);
        let g = Gguf::open(&path).unwrap();
        mat::dev_free();
        set("STRATA_DS_GPU", None);
        // Reference: exact f32 dequantisation (no Q8_K activation rounding on the CPU int path).
        set("STRATA_CPU_REF", Some("1"));
        let t = std::time::Instant::now();
        let cpu = run(&g);
        eprintln!("q8={q8} CPU reference: {:.1} ms for {} tokens", t.elapsed().as_secs_f64() * 1e3, PROMPT.len());
        assert!(cpu.iter().flatten().all(|v| v.is_finite()), "CPU logits not finite");
        let top = cpu.iter().flatten().fold(0f32, |m, v| m.max(v.abs()));
        assert!(top > 1e-3, "degenerate logits");
        // Determinism of the reference.
        assert_eq!(worst(&cpu, &run(&g)), 0.0, "CPU reference is not deterministic");
        // Chunked layer-major prefill gives the token-by-token logits.
        let ends = [cpu[7].clone(), cpu[15].clone()];
        let w = worst(&ends, &chunked(&g));
        eprintln!("q8={q8} CPU chunked prefill: max |chunked - stepped| = {w:.2e}");
        assert!(w < 1e-4, "q8={q8}: CPU chunked prefill differs from token-by-token by {w}");
        // The block crosses two chunk boundaries, with a final image row handled as a single step.
        use rusting_strata::deepseek::forward::IMAGE;
        let ids = [3, IMAGE, IMAGE, IMAGE, IMAGE, 5, IMAGE];
        let features: Vec<_> = (1..=5).map(|i| vec![i as f32 * 0.03; N_EMBD]).collect();
        let mut m = DsModel::new(&g).unwrap();
        assert!(m.prefill_images(&ids, &features[..4]).is_err());
        assert!(m.toks.is_empty());
        set("STRATA_DS_CHUNK", Some("1"));
        let one = m.prefill_images(&ids, &features).unwrap();
        m.reset();
        set("STRATA_DS_CHUNK", Some("3"));
        let three = m.prefill_images(&ids, &features).unwrap();
        assert!(three.iter().all(|v| v.is_finite()));
        assert!(worst(&[one], std::slice::from_ref(&three)) < 1e-4);
        set("STRATA_DS_CHUNK", None);
        let image_ref = [three, m.step(7)];
        drop(m);
        set("STRATA_CPU_REF", None);

        if std::env::var("STRATA_TEST_BACKENDS").as_deref() == Ok("cpu") { continue; }
        let (plain, ex) = sizes(&g);
        let l0: usize = g.tensors.iter().filter(|(n, t)| n.starts_with("blk.0.") && !n.contains("_exps") && t.dims.len() == 2).map(|(_, t)| g.bytes(t).len()).sum();
        let room = format!("{}", (l0 + 4096) as f64 / 1e9);
        if !q8 { parallel_http(&path, &room); }
        // F32 everywhere: only the summation order differs, so the logits match to 1e-3. Q8_0 experts: the reference
        // is exact f32; the GPU quantises the activation to its own blocks and CPU-computed misses to Q8_K, so the
        // bound is the relative L2 error (measured 5e-3 all resident, 1.9e-2 when the CPU computes misses with Q8_K).
        let tol = if q8 { 3e-2 } else { 1e-3 };
        // GPU attention keeps the keys in f16: its bound.
        let tol_f16 = if q8 { 3e-2 } else { 1e-2 };
        // (expert budget in bytes beyond the plain weights, label): every expert resident, a few (LRU + staging), none.
        for (extra, label) in [(Some(64 * ex), "all resident"), (Some(5 * ex), "five resident"), (None, "no budget")] {
            mat::dev_free();
            set("STRATA_DS_GPU", Some("1"));
            let gb = extra.map_or(0.0, |e| (plain + e) as f64 / 1e9);
            set("STRATA_DS_GPU_EXPERTS", Some(&format!("{gb}")));
            let m = DsModel::new(&g).unwrap();
            let Some((_, _, uploaded)) = mat::dev_info() else { eprintln!("SKIP: no GPU"); drop(m); break };
            let matrices: usize = g.tensors.iter().filter(|(name, t)| t.dims.len() == 2 && !name.ends_with("token_embd.weight"))
                .map(|(_, t)| g.bytes(t).len()).sum();
            assert_eq!(uploaded, matrices, "lookup tables should stay on the host");
            drop(m);
            // Attention on the CPU (f32 keys, the bound above) and on the GPU (`mla_attn`, f16 keys).
            for cpu_attn in [true, false] {
                set("STRATA_DS_CPU_ATTN", cpu_attn.then_some("1"));
                let (label, tol) = (format!("{label}, {} attention", if cpu_attn { "CPU" } else { "GPU" }), if cpu_attn { tol } else { tol_f16 });
                let t = std::time::Instant::now();
                let gpu = run(&g);
                let ms = t.elapsed().as_secs_f64() * 1e3;
                let (w, r) = (worst(&cpu, &gpu), rel_l2(&gpu, &cpu));
                eprintln!("q8={q8} {label}: {ms:.1} ms, max |gpu - cpu| = {w:.2e} (max |logit| {top:.3}), rel L2 {r:.2e}");
                let w = if q8 { r } else { w };
                assert!(w < tol, "q8={q8} {label}: GPU logits differ from CPU by {w} (tolerance {tol})");
                // Image routing, a chunk boundary inside the image, then decode from its KV state.
                set("STRATA_DS_CHUNK", Some("3"));
                let mut model = DsModel::new(&g).unwrap();
                let backend = mat::dev_info().expect("GPU disappeared").0;
                let image = [model.prefill_images(&ids, &features).unwrap(), model.step(7)];
                set("STRATA_DS_CHUNK", None);
                assert!(image.iter().flatten().all(|v| v.is_finite()));
                let error = if q8 { rel_l2(&image, &image_ref) } else { worst(&image, &image_ref) };
                eprintln!("{backend} q8={q8} {label} image and decode error {error:.2e}");
                assert!(error < tol, "{backend} {label} image error {error} (tolerance {tol})");
                drop(model);
                let ch = chunked(&g);
                let (w, r) = (worst(&ends, &ch), rel_l2(&ch, &ends));
                eprintln!("q8={q8} {label} chunked prefill: max |gpu - cpu| = {w:.2e}, rel L2 {r:.2e}");
                let w = if q8 { r } else { w };
                assert!(w < tol, "q8={q8} {label}: GPU chunked prefill differs from CPU by {w} (tolerance {tol})");
            }
            set("STRATA_DS_CPU_ATTN", None);
        }
        // Two GPUs (device 0 listed twice), the room of the first one only layer 0's plain weights: layer 1 and its
        // key rows go to the second, and each layer's attention runs on its own GPU.
        mat::dev_free();
        set("STRATA_DS_DEVICES", Some("0,0"));
        set("STRATA_DS_ROOM_GB", Some(&room));
        set("STRATA_DS_GPU_EXPERTS", Some(&format!("{}", (plain + 64 * ex) as f64 / 1e9)));
        let m = DsModel::new(&g).unwrap();
        if mat::dev_info().is_some() {
            assert_eq!(m.attn_cards(), [0, 1], "q8={q8}: the layers' attention is not split over the two GPUs");
            drop(m);
            let t = std::time::Instant::now();
            let gpu = run(&g);
            let ms = t.elapsed().as_secs_f64() * 1e3;
            let (w, r) = (worst(&cpu, &gpu), rel_l2(&gpu, &cpu));
            eprintln!("q8={q8} two GPUs, GPU attention: {ms:.1} ms, max |gpu - cpu| = {w:.2e}, rel L2 {r:.2e}");
            assert!(if q8 { r } else { w } < tol_f16, "q8={q8} two GPUs: GPU logits differ from CPU by {w} / {r}");
            let ch = chunked(&g);
            let (w, r) = (worst(&ends, &ch), rel_l2(&ch, &ends));
            eprintln!("q8={q8} two GPUs chunked prefill: max |gpu - cpu| = {w:.2e}, rel L2 {r:.2e}");
            assert!(if q8 { r } else { w } < tol_f16, "q8={q8} two GPUs: chunked prefill differs from CPU by {w} / {r}");
        }
        // Layer 0 is slightly bigger than half the plain weights. The default split rounds to a layer.
        mat::dev_free();
        set("STRATA_DS_ROOM_GB", None);
        set("STRATA_DS_GPU_EXPERTS", None);
        let m = DsModel::new(&g).unwrap();
        if mat::dev_info().is_some() { assert_eq!(m.attn_cards(), [0, 1]); }
        drop(m);
        set("STRATA_DS_DEVICES", None);
        mat::dev_free();
        set("STRATA_DS_GPU", None);
        set("STRATA_DS_GPU_EXPERTS", None);
    }
    sparse_attention(&dir.join("sparse.gguf"));
    compressed_scores();
    turbo_cache(&dir.join("turbo.gguf"));
    many_experts(&dir.join("experts.gguf"));
    let _ = std::fs::remove_dir_all(&dir);
}

fn parallel_http(model: &std::path::Path, room: &str) {
    use std::{io::Read, net::{TcpListener, TcpStream}, process::{Child, Command}, time::{Duration, Instant}};
    use serde_json::{Value, json};
    struct Server(Child);
    impl Drop for Server {
        fn drop(&mut self) { let _ = self.0.kill(); let _ = self.0.wait(); }
    }
    let addr = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap();
    let mut server = Server(Command::new(env!("CARGO_BIN_EXE_rustingstrata"))
        .args(["serve", "--gpu", "--parallel", "2", "--threads", "4", "--no-webui", "--addr"])
        .arg(addr.to_string()).arg("--model").arg(model).arg("--models-dir").arg(model.parent().unwrap())
        .env("STRATA_DS_LUT_PROFILE", "0").env("STRATA_NO_UPDATE_CHECK", "1").env("STRATA_WARMUP", "0").env_remove("STRATA_API_KEY")
        .env("STRATA_DS_GPU", "1").env("STRATA_DS_DEVICES", "0,0").env("STRATA_DS_ROOM_GB", room).spawn().unwrap());
    // Compiling CUDA from a cold NVRTC cache can take more than a minute.
    let deadline = Instant::now() + Duration::from_secs(240);
    while TcpStream::connect(addr).is_err() {
        assert!(server.0.try_wait().unwrap().is_none() && Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(20));
    }
    let raw = |path: &str, body: String| {
        let mut c = TcpStream::connect(addr).unwrap();
        // The port may open before the first CUDA compilation finishes.
        c.set_read_timeout(Some(deadline.saturating_duration_since(Instant::now()).max(Duration::from_secs(60)))).unwrap();
        let method = if body.is_empty() { "GET" } else { "POST" };
        write!(c, "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
        let mut s = String::new();
        c.read_to_string(&mut s).unwrap();
        assert!(s.starts_with("HTTP/1.1 200"), "{s}");
        s.split_once("\r\n\r\n").unwrap().1.to_owned()
    };
    let request = |path: &str, body: String| serde_json::from_str::<Value>(&raw(path, body)).unwrap();
    let chat = |msg: &str| request("/v1/chat/completions",
        json!({"messages":[{"role":"user","content":msg}], "max_tokens":32, "chat_template_kwargs":{"enable_thinking":false}}).to_string())["choices"].clone();
    let (a, b) = ("alpha", "bravo");
    let expected = [chat(a), chat(b)];
    let stream = |stop: Vec<&str>| {
        let s = raw("/v1/chat/completions",
            json!({"messages":[{"role":"user","content":a}], "max_tokens":32, "chat_template_kwargs":{"enable_thinking":false}, "stream":true, "stop":stop}).to_string());
        assert!(s.contains("data: [DONE]"));
        let deltas: Vec<Value> = s.lines().filter_map(|line| line.strip_prefix("data: "))
            .filter(|&payload| payload != "[DONE]").map(|payload| serde_json::from_str(payload).unwrap()).collect();
        let text = deltas.iter().filter_map(|d| d["choices"][0]["delta"]["content"].as_str()).collect::<String>();
        (text, deltas.last().unwrap().clone())
    };
    let (text, last) = stream(vec![]);
    assert_eq!(text, expected[0][0]["message"]["content"]);
    assert_eq!(last["choices"][0]["finish_reason"], expected[0][0]["finish_reason"]);
    assert_eq!(last["usage"]["completion_tokens"], 32);
    let stop = text.chars().skip(2).take(3).collect::<String>();
    assert!(!stop.is_empty());
    let (short, end) = stream(vec![&stop]);
    assert_eq!(short, text.split_once(&stop).unwrap().0);
    assert_eq!(end["choices"][0]["finish_reason"], "stop");
    std::thread::scope(|scope| {
        let x = scope.spawn(|| chat(a));
        let y = scope.spawn(|| chat(b));
        let mut overlap = false;
        while !x.is_finished() && !y.is_finished() {
            let state = request("/slots", String::new());
            assert_eq!(state["n_slots"], 2);
            if state["slots"].as_array().unwrap().iter().all(|slot| slot["is_processing"] == true) {
                overlap = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        let queued = scope.spawn(|| chat(a));
        assert_eq!([x.join().unwrap(), y.join().unwrap()], expected);
        assert_eq!(queued.join().unwrap(), expected[0]);
        assert_eq!(request("/health", String::new())["slots"], 2);
        assert!(overlap, "both requests must be in flight at once");
    });
    // Interleaved conversations each continue on the sequence that holds their history, whichever worker is free.
    let turn = |msgs: &Value| request("/v1/chat/completions", json!({"messages": msgs, "max_tokens": 8}).to_string());
    let mut convs = [a, b].map(|m| json!([{"role": "user", "content": m}]));
    for round in 0..4 {
        // B answers twice in a row: a worker that alternates with the other would land on A's sequence.
        for k in if round % 2 == 0 { [0, 1] } else { [1, 0] } {
            let msgs = &mut convs[k];
            let r = turn(msgs);
            let cached = r["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap();
            let prompt = r["usage"]["prompt_tokens"].as_u64().unwrap();
            eprintln!("round {round}: cached {cached} of {prompt}");
            if round > 0 { assert!(cached > 0, "round {round} lost its cache: {r}"); }
            let msgs = msgs.as_array_mut().unwrap();
            msgs.push(json!({"role": "assistant", "content": r["choices"][0]["message"]["content"]}));
            msgs.push(json!({"role": "user", "content": format!("next {round}")}));
        }
    }
    // Regenerate: the same prompt again needs no prefill and gives the same reply.
    let usage = |r: &Value| ["prompt_tokens", "prompt_tokens_details"].map(|k| r["usage"][k].clone());
    let (first, again) = (turn(&convs[0]), turn(&convs[0]));
    assert_eq!(first["choices"], again["choices"]);
    let [prompt, details] = usage(&again);
    assert_eq!(details["cached_tokens"], prompt, "{again}");
    // An edited last message continues from the start of its turn.
    let mut edited = convs[0].clone();
    *edited.as_array_mut().unwrap().last_mut().unwrap() = json!({"role": "user", "content": "edited"});
    let r = turn(&edited);
    let [prompt, details] = usage(&r);
    let cached = details["cached_tokens"].as_u64().unwrap();
    eprintln!("edited: cached {cached} of {prompt}");
    assert!(cached > 0 && cached < prompt.as_u64().unwrap(), "{r}");
}

fn sparse_attention(path: &std::path::Path) {
    build(path, false, Layout::Sparse);
    let g = Gguf::open(path).unwrap();
    let mut m = DsModel::new(&g).unwrap();
    let step = |model: &mut DsModel| PROMPT.iter().map(|&t| model.step(t)).collect::<Vec<_>>();
    let cpu = step(&mut m);
    let mut dense = m.new_slot();
    dense.cfg.idx_top_k = usize::MAX;
    dense.cfg.cand_src = -1;
    let all = step(&mut dense);
    assert_eq!(&cpu[..3], &all[..3]);
    assert!(worst(&cpu[3..], &all[3..]) > 1e-3);
    let mut unfiltered = m.new_slot();
    unfiltered.cfg.cand_src = -1;
    let ungated = step(&mut unfiltered);
    assert_eq!(&cpu[..6], &ungated[..6]);
    assert!(worst(&cpu[6..], &ungated[6..]) > 1e-3);
    for chunk in [2, 3, 5, 16] {
        m.reset();
        m.chunk = Some(chunk);
        let y = m.prefill(&PROMPT);
        assert!(worst(&cpu[15..], &[y]) < 1e-4, "chunk {chunk}");
    }
    m.chunk = Some(3);
    resume_matches_fresh(&mut m, 1e-4);
    m.chunk = None;
    drop((m, dense, unfiltered));
    mat::dev_free();
    set("STRATA_DS_GPU", Some("1"));
    set("STRATA_DS_DEVICES", Some("0,0"));
    // Place the source and a reader on different devices.
    let bytes = g.tensors.iter().filter(|(n, t)| (n.starts_with("blk.0.") || n.starts_with("blk.1.")) &&
        !n.contains("_exps") && t.dims.len() == 2).map(|(_, t)| g.bytes(t).len()).sum::<usize>();
    set("STRATA_DS_ROOM_GB", Some(&format!("{}", (bytes + 4096) as f64 / 1e9)));
    let mut m = DsModel::new(&g).unwrap();
    if mat::dev_info().is_some() {
        assert_eq!(m.attn_cards(), [0, 0, 1, 1, 1]);
        let gpu = step(&mut m);
        let err = worst(&cpu, &gpu);
        eprintln!("sparse two-device step: max |gpu - cpu| = {err:.2e}");
        assert!(err < 1e-2);
        let mut slot = m.new_slot();
        m.reset();
        m.chunk = Some(5);
        slot.chunk = Some(7);
        let (a, b) = std::thread::scope(|s| {
            let other = s.spawn(|| slot.prefill(&PROMPT[..12]));
            (m.prefill(&PROMPT), other.join().unwrap())
        });
        assert!(worst(&cpu[15..], &[a]) < 1e-2);
        assert!(worst(&cpu[11..], &[b]) < 1e-2);
        m.chunk = Some(3);
        resume_matches_fresh(&mut m, 1e-2);
    }
    drop(m);
    mat::dev_free();
    for k in ["STRATA_DS_GPU", "STRATA_DS_DEVICES", "STRATA_DS_ROOM_GB"] { set(k, None); }
}

/// Mark the end of a 9-token prompt, go on past it (raw keys leave the window, a CSA pair is half pooled), then
/// resume from it: an identical prompt gets the marked logits, a diverging one matches a fresh prefill.
fn resume_matches_fresh(m: &mut DsModel, tol: f32) {
    let (prompt, other) = (&PROMPT[..9], [PROMPT[..9].to_vec(), vec![50, 4, 11, 30, 8]].concat());
    let fresh = |m: &mut DsModel, ids: &[u32]| { m.reset(); m.prefill(ids) };
    let (want_p, want_o) = (fresh(m, prompt), fresh(m, &other));
    for went_on in [1, 7] {
        m.reset();
        let l = m.prefill(prompt);
        m.mark(Some(&l));
        for &t in &PROMPT[9..9 + went_on] { m.step(t); }
        assert_eq!(m.reusable(prompt), 9);
        let (keep, ready) = m.resume(prompt);
        assert_eq!(keep, 9);
        assert!(worst(&[ready.unwrap()], &[want_p.clone()]) < tol);
        // Resume again after another reply, then diverge.
        for &t in &PROMPT[9..9 + went_on] { m.step(t); }
        let (keep, ready) = m.resume(&other);
        assert_eq!((keep, ready), (9, None));
        let got = m.prefill(&other[9..]);
        let err = worst(&[got], &[want_o.clone()]);
        eprintln!("resume after {went_on} tokens: max |resumed - fresh| = {err:.2e}");
        assert!(err < tol, "resume after {went_on}: {err}");
    }
    // Two marks: where a turn starts (no logits) and where its prompt ends.
    let turn = &PROMPT[..12];
    let want_t = fresh(m, turn);
    m.reset();
    m.prefill(prompt);
    m.mark(None);
    let l = m.prefill(&turn[9..]);
    m.mark(Some(&l));
    for &t in &PROMPT[12..15] { m.step(t); }
    assert_eq!(m.reusable(turn), 12);
    let (keep, ready) = m.resume(turn);
    assert_eq!(keep, 12);
    assert!(worst(&[ready.unwrap()], &[want_t]) < tol);
    m.step(PROMPT[12]);
    // An edited last message goes back to the start of the turn; the later mark is gone.
    assert_eq!(m.resume(&other), (9, None));
    assert!(worst(&[m.prefill(&other[9..])], &[want_o.clone()]) < tol);
    assert_eq!(m.reusable(turn), 9);
    // The same tokens as a mark without logits: the last one must be computed again, from scratch.
    assert_eq!(m.resume(prompt), (0, None));
    // Another prompt: nothing to resume from.
    assert_eq!(m.resume(&[1, 2]), (0, None));
    assert!(m.toks.is_empty());
}

/// A short window plus sparse selection exercises ring wrap, compressed
/// rows, per-device sharing and mark/restore using actual packed KV bytes.
fn turbo_cache(path: &std::path::Path) {
    build(path, false, Layout::Bench);
    let g = Gguf::open(path).unwrap();
    let model = || {
        let mut m = DsModel::new(&g).unwrap();
        m.cfg.window = 4;
        m.cfg.idx_top_k = 3;
        m.cfg.cand_block = 2;
        m.cfg.cand_top_blocks = 3;
        m.chunk = Some(5);
        m
    };
    let step = |model: &mut DsModel| PROMPT.iter().map(|&t| model.step(t)).collect::<Vec<_>>();
    mat::dev_free();
    let plain = step(&mut model());
    set("STRATA_KV_K", Some("turbo4"));
    set("STRATA_KV_V", Some("turbo4"));
    let mut cpu = model();
    assert_eq!((cpu.kv_format(), cpu.kv_row_bytes()), ("turbo4", 66));
    let packed = step(&mut cpu);
    let delta = rel_l2(&packed, &plain);
    eprintln!("Turbo4 vs f32 relative L2 {delta:.3e}");
    // Routing in a random MoE is discontinuous. Check that the packed path
    // actually changed logits, then test its numerical accuracy directly.
    assert!(delta.is_finite() && delta > 1e-4);
    drop(cpu);
    mat::dev_free();
    for (name, gpu) in common::backends() {
        if matches!(name, "cuda" | "hip") { turbo_gather(&*gpu); }
    }
    set("STRATA_DS_GPU", Some("1"));
    set("STRATA_DS_DEVICES", Some("0,0"));
    let mut m = model();
    if mat::dev_info().is_some() {
        assert_eq!((m.kv_format(), m.kv_row_bytes()), ("turbo4", 66));
        mat::take_ds_traffic();
        let gpu = step(&mut m);
        let traffic = mat::take_ds_traffic();
        assert_eq!(traffic.hits + traffic.misses, (PROMPT.len() * m.cfg.n_layer * m.cfg.n_used * 3) as u64);
        assert!(traffic.bytes > 0 && traffic.bytes >= traffic.upload_bytes);
        assert_eq!(mat::take_ds_traffic().bytes, 0);
        let err = rel_l2(&gpu, &packed);
        eprintln!("Turbo4 GPU vs CPU relative L2 {err:.3e}");
        assert!(err < 0.05);
        m.reset();
        let other = m.prefill(&PROMPT);
        assert!(rel_l2(&[other], &packed[15..]) < 0.05);
        resume_matches_fresh(&mut m, 0.05);
    }
    drop(m);
    mat::dev_free();
    for k in ["STRATA_KV_K", "STRATA_KV_V", "STRATA_DS_GPU", "STRATA_DS_DEVICES"] { set(k, None); }
}

/// Compare all coordinates of a reordered tile against the independent
/// scalar TurboQuant decoder, including sink padding and zero groups.
fn turbo_gather(g: &dyn rusting_strata::backend::Backend) {
    use rusting_strata::kv_turbo::{dequantize4, rotate_inverse};
    use half::f16;
    for (vd, nh) in [(128, 4), (128, 64), (256, 64), (512, 64)] {
        let stride = (vd / 128 * 33usize).max(nh);
        let mut packed = vec![0_u16; 9 * stride];
        let ids = [6u32, 1, 8, 3, 5, 0];
        let mut want = vec![0.0; (vd + nh) * ids.len()];
        for h in 0..nh {
            let v = f16::from_f32(h as f32 * -0.75);
            packed[6 * stride + h] = v.to_bits();
            want[vd + h] = v.to_f32();
        }
        let mut seed = 41_u32;
        for (i, &id) in ids.iter().enumerate().skip(1) {
            let row = &mut packed[id as usize * stride..][..stride];
            for group in 0..vd / 128 {
                let mut codes = [0_u8; 64];
                for b in &mut codes {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    *b = (seed >> 24) as u8;
                }
                let scale = f16::from_f32((group + 1) as f32 * id as f32 / 4.0);
                for (j, b) in codes.chunks_exact(2).enumerate() {
                    row[group * 32 + j] = u16::from_le_bytes([b[0], b[1]]);
                }
                row[vd / 4 + group] = scale.to_bits();
                let mut values = dequantize4(&codes, scale.to_f32());
                rotate_inverse(&mut values);
                want[i * (vd + nh) + group * 128..][..128].copy_from_slice(&values);
            }
        }
        let src = g.alloc(packed.len() * 2).unwrap();
        let indices = g.alloc(ids.len() * 4).unwrap();
        let dst = g.alloc(want.len() * 2).unwrap();
        g.put(&packed, &src, 0).unwrap();
        g.put(&ids, &indices, 0).unwrap();
        g.ds_turbo4_gather(src.addr(), indices.addr(), dst.addr(), ids.len(), vd, nh).unwrap();
        let actual = g.get::<u16>(&dst, 0, want.len()).unwrap();
        for (j, (&a, &b)) in actual.iter().zip(&want).enumerate() {
            let x = f16::from_bits(a).to_f32();
            assert!((x - b).abs() <= 0.0005 * b.abs() + 1e-6, "vd={vd} coord={j}: {x} vs {b}");
        }
    }
}

/// The real head layout. Ragged 64-query tiles where nt > nk must still
/// score every complete pair, including the first tile of a prompt.
fn compressed_scores() {
    for (name, gpu) in common::backends() {
        if !matches!(name, "cuda" | "hip") { continue; }
        let g = &*gpu;
        wide_attention(g);
        index_selection(g);
        let (nh, hd) = (32, 128);
        let mut seed = 41_u32;
        let mut data = |n| (0..n).map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / 16777216.0 - 0.5
        }).collect::<Vec<_>>();
        for (start, nt, ratio) in [(7, 147, 2), (89, 69, 1), (385, 1, 2)] {
            let nk = (start + nt) / ratio;
            let (q, w, k) = (data(nt * nh * hd), data(nt * nh), data(nk * hd));
            let (gq, gw, gk, out) = (g.alloc(4*q.len()).unwrap(), g.alloc(4*w.len()).unwrap(),
                g.alloc(4*k.len()).unwrap(), g.alloc(4*nt*nk).unwrap());
            g.put(&q, &gq, 0).unwrap();
            g.put(&w, &gw, 0).unwrap();
            g.put(&k, &gk, 0).unwrap();
            g.put(&vec![f32::NAN; nt * nk], &out, 0).unwrap();
            g.idx_score_range(gq.addr(), gw.addr(), gk.addr(), out.addr(), nt, nk, nh, hd, start, ratio).unwrap();
            let got = g.get::<f32>(&out, 0, nt * nk).unwrap();
            // Noncontiguous candidates and a partial final block. The
            // packed kernel must produce exactly the same f32 scores.
            let (width, keep) = (8usize, 3usize);
            let block_ids = (0..nt).flat_map(|t| [0, (1 + t % 3) as u32, ((nk - 1) / width) as u32]).collect::<Vec<_>>();
            let gb = g.alloc(block_ids.len() * 4).unwrap();
            g.put(&block_ids, &gb, 0).unwrap();
            g.idx_score_blocks(gq.addr(), gw.addr(), gk.addr(), gb.addr(), out.addr(), nt, nk, nh, hd, width, keep).unwrap();
            let compact = g.get::<f32>(&out, 0, nt * width * keep).unwrap();
            for (i, &v) in compact.iter().enumerate() {
                let t = i / (width * keep);
                let j = block_ids[i / width] as usize * width + i % width;
                if j < (start + t + 1) / ratio {
                    assert!((v - got[t * nk + j]).abs() < if name == "hip" { 0.01 } else { 1e-6 });
                }
            }
            for t in 0..nt {
                for j in 0..(start + t + 1) / ratio {
                    let want: f32 = (0..nh).map(|h| {
                        let query = &q[(t * nh + h) * hd..][..hd];
                        let key = &k[j * hd..][..hd];
                        rusting_strata::weights::dot(query, key).max(0.0) * w[t * nh + h]
                    }).sum();
                    let tol = if name == "hip" { 0.01 } else { 2e-5 };
                    assert!((got[t * nk + j] - want).abs() < tol, "{name} nt={nt} t={t} j={j}");
                }
            }
        }
    }
}

/// 576-wide keys exercise the small shared-memory tile on Turing, 320
/// exercises the larger tile. Include ragged lists and empty key splits.
fn wide_attention(g: &dyn rusting_strata::backend::Backend) {
    for vd in [256, 512] {
        let (nh, nt, ns, nk) = (64, 3, 321, 337);
        let hd = vd + nh;
        let mut seed = 41_u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / 16777216.0 - 0.5
        };
        let q = (0..nt * nh * hd).map(|_| rnd() / 4.0).collect::<Vec<_>>();
        let k = (0..nk * hd).map(|_| half::f16::from_f32(rnd()).to_bits()).collect::<Vec<_>>();
        let kf = k.iter().map(|&v| half::f16::from_bits(v).to_f32()).collect::<Vec<_>>();
        let cnt = [7i32, 132, ns as i32];
        let ids = (0..nt * ns).map(|i| (i * 13 % nk) as u32).collect::<Vec<_>>();
        let (gq, gk, gi, gc, go) = (g.alloc(4*q.len()).unwrap(), g.alloc(2*k.len()).unwrap(),
            g.alloc(4*ids.len()).unwrap(), g.alloc(4*nt).unwrap(), g.alloc(4*nt*nh*vd).unwrap());
        g.put(&q, &gq, 0).unwrap();
        g.put(&k, &gk, 0).unwrap();
        g.put(&ids, &gi, 0).unwrap();
        g.put(&cnt, &gc, 0).unwrap();
        g.mla_attn(gq.addr(), gk.addr(), gi.addr(), gc.addr(), go.addr(), nt, nh, hd, vd, ns, ns, 0, 0, 1.0).unwrap();
        let got = g.get::<f32>(&go, 0, nt * nh * vd).unwrap();
        let mut worst = 0.0f32;
        for (i, query) in q.chunks_exact(hd).enumerate() {
            let t = i / nh;
            let mut out = vec![0.0; vd];
            let mut sum = 0.0;
            for &id in &ids[t * ns..][..cnt[t] as usize] {
                let key = &kf[id as usize * hd..][..hd];
                let p = rusting_strata::weights::dot(query, key).exp();
                sum += p;
                for (o, &v) in out.iter_mut().zip(key) { *o += p * v; }
            }
            for (v, &y) in out.iter().zip(&got[i * vd..]) {
                assert!(y.is_finite());
                worst = worst.max((y - v / sum).abs());
            }
        }
        eprintln!("{} MLA {vd} max abs error = {worst:.2e}", g.name());
        assert!(worst < 4e-4);
    }
}

fn index_selection(g: &dyn rusting_strata::backend::Backend) {
    let sorted = |scores: &[f32], k: usize| {
        let mut ids = (0..scores.len() as u32).collect::<Vec<_>>();
        ids.sort_by(|&a, &b| scores[b as usize].total_cmp(&scores[a as usize]));
        ids.truncate(k);
        ids.sort_unstable();
        ids
    };
    let (width, keep, top) = (8usize, 128usize, 512usize);
    for (p0, nt, ratio) in [(1021usize, 17usize, 1usize), (17481, 3, 2), (65535, 3, 1)] {
        let nk = (p0 + nt) / ratio;
        let nb = nk.div_ceil(width);
        let mut seed = 41_u32;
        // Heavily tied, signed inputs, including a completely tied row.
        let scores = (0..nt * nk).map(|i| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            if i < nk { 0.0 } else { (seed >> 24) as f32 - 200.0 }
        }).collect::<Vec<_>>();
        let (s, mx, out) = (g.alloc(scores.len()*4).unwrap(), g.alloc(nt*nb*4).unwrap(), g.alloc(nt*(top+keep)*4).unwrap());
        g.put(&scores, &s, 0).unwrap();
        g.idx_pick(s.addr(), 0, mx.addr(), out.addr(), nt, nk, p0, ratio, top, width, keep).unwrap();
        let got = g.get::<u32>(&out, 0, nt * (top + keep)).unwrap();
        let mut ids = vec![];
        let mut compact = Vec::new();
        let mut expected = Vec::new();
        for t in 0..nt {
            let visible = (p0 + t + 1) / ratio;
            let row = &scores[t * nk..][..visible];
            assert_eq!(got[t * top..][..top], sorted(row, top));
            let mut blocks = row.chunks(width).map(|b| b.iter().copied().fold(f32::NEG_INFINITY, f32::max)).collect::<Vec<_>>();
            *blocks.last_mut().unwrap() = f32::INFINITY;
            let selected = sorted(&blocks, keep);
            assert_eq!(got[nt * top + t * keep..][..keep], selected);
            let mut packed = Vec::new();
            let mut positions = Vec::new();
            for &block in &selected {
                for j in block as usize * width..(block as usize + 1) * width {
                    if j < visible {
                        positions.push(j as u32);
                        packed.push(-row[j]);
                    }
                }
            }
            expected.extend(sorted(&packed, top).iter().map(|&i| positions[i as usize]));
            packed.resize(keep * width, f32::INFINITY);
            compact.extend(packed);
            ids.extend(selected);
        }
        let b = g.alloc(ids.len()*4).unwrap();
        g.put(&ids, &b, 0).unwrap();
        g.put(&compact, &s, 0).unwrap();
        g.idx_pick(s.addr(), b.addr(), 0, out.addr(), nt, keep * width, p0, ratio, top, width, keep).unwrap();
        assert_eq!(g.get::<u32>(&out, 0, nt * top).unwrap(), expected);
    }
}

/// 64 experts with three matrices each. A prompt can touch more than
/// 96 matrices before a single one is consumed by a kernel.
fn many_experts(path: &std::path::Path) {
    build(path, true, Layout::Experts);
    let g = Gguf::open(path).unwrap();
    let mut seed = 41_u32;
    let input = (0..129).map(|_| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed >> 26
    }).collect::<Vec<_>>();
    mat::dev_free();
    set("STRATA_DS_GPU", Some("1"));
    let plain = sizes(&g).0;
    let mut expected = Vec::new();
    let mut decode = Vec::new();
    // Keep the selected ids identical for the mixed-precision comparison.
    // A close sixth and seventh logit can otherwise swap when a CPU pass
    // quantizes its activations. Move the hot set to disjoint experts
    // partway through and keep using them after the next re-ranking.
    let routes = path.with_extension("routes");
    std::fs::create_dir_all(&routes).unwrap();
    for layer in 0..2 {
        let ids = (0..35).flat_map(|t| (0..6).map(move |k| {
            ((t + k * 3) % 8 + 8 * layer + if t < 19 { 0i32 } else { 32 }).to_le_bytes()
        })).flatten().collect::<Vec<_>>();
        std::fs::write(routes.join(format!("ffn_moe_topk-{layer}.f32")), ids).unwrap();
    }
    for (count, devices, share, overlap) in [
        (128, "0", "0", true), (16, "0", "0", true), (16, "0,0", "0", true),
        (16, "0,0", "0.5", true), (16, "0", "0.5", false),
    ] {
        rusting_strata::overlap::configure(Some(overlap));
        set("STRATA_DS_DEVICES", Some(devices));
        set("STRATA_DS_CPU_SHARE", Some(share));
        set("STRATA_DS_GPU_EXPERTS", Some(&format!("{}", (plain + count * 3 * 256 * 272) as f64 / 1e9)));
        let mut m = DsModel::new(&g).unwrap();
        if mat::dev_info().is_none() { break; }
        let ceiling = mat::gpu_bytes() + mat::budget_left();
        m.chunk = Some(128);
        for pass in 0..2 {
            m.reset();
            let logits = m.prefill(&input);
            assert!(logits.iter().all(|v| v.is_finite()));
            if expected.is_empty() { expected.push(logits.clone()); }
            let err = rel_l2(&[logits], &expected);
            eprintln!("64 experts, budget {count}, devices={devices}, CPU={share}, pass={pass}: rel L2 {err:.2e}");
            // The hybrid path uses Q8_K activations for CPU misses. When
            // all experts run on GPUs only reduction order can differ.
            assert!(err < if share == "0" { 1e-4 } else { 0.04 }, "a prompt's in-flight expert matrices were overwritten");
        }
        // Cross two re-ranking boundaries. A new slot shares the hot
        // expert table and device weights, but starts with its own KV.
        let mut slot = m.new_slot();
        mat::take_ds_traffic();
        let mut rows = Vec::new();
        set("STRATA_DS_FORCE_TOPK", Some(routes.to_str().unwrap()));
        for &token in &input[..35] {
            rows.push(slot.step(token));
            let (_, matrices, bytes) = mat::dev_info().unwrap();
            assert!(bytes <= ceiling, "expert cache exceeded its budget");
            assert_eq!(matrices % 3, 0, "partially resident expert");
        }
        set("STRATA_DS_FORCE_TOPK", None);
        let traffic = mat::take_ds_traffic();
        assert!(traffic.hits > 0);
        if count == 16 { assert!(traffic.swaps > 0, "the stale expert set was never replaced"); }
        assert_eq!(traffic.hits + traffic.misses, (35 * m.cfg.n_layer * m.cfg.n_used * 3) as u64);
        if decode.is_empty() { decode = rows.clone(); }
        let err = rel_l2(&rows, &decode);
        eprintln!("35 decode steps, budget {count}, devices={devices}, CPU={share}: rel L2 {err:.2e}, retired {} matrices", traffic.swaps);
        assert!(err < if share == "0" { 1e-4 } else { 0.04 });
        drop(slot);
        drop(m);
        mat::dev_free();
    }
    mat::dev_free();
    rusting_strata::overlap::configure(None);
    if !expected.is_empty() {
        // A short request must publish its profile before the worker is
        // dropped. Reopen with a different GPU budget and fresh handles.
        let state = path.with_extension("state");
        set("STRATA_DS_LUT_DIR", Some(state.to_str().unwrap()));
        set("STRATA_DS_DEVICES", Some("0"));
        set("STRATA_DS_CPU_SHARE", Some("0"));
        let budget = |count: usize| format!("{}", (plain + count * 3 * 256 * 272) as f64 / 1e9);
        set("STRATA_DS_GPU_EXPERTS", Some(&budget(16)));
        let mut m = DsModel::for_inference(&g).unwrap();
        m.prefill(&input[..24]);
        m.step(input[24]);
        m.save_lookup();
        assert_eq!(std::fs::read_dir(&state).unwrap().count(), 1);
        drop(m);
        mat::dev_free();
        set("STRATA_DS_GPU_EXPERTS", Some(&budget(8)));
        let mut m = DsModel::for_inference(&g).unwrap();
        let (_, matrices, bytes) = mat::dev_info().unwrap();
        assert!(matrices > 0 && matrices % 3 == 0);
        assert!(bytes <= plain + 8 * 3 * 256 * 272);
        let before = mat::take_ds_traffic();
        assert_eq!(before.hits + before.misses, 0, "restoring the LUT is not a router selection");
        m.chunk = Some(128);
        assert!(rel_l2(&[m.prefill(&input)], &expected) < 1e-4);
        assert!(mat::take_ds_traffic().hits > 0, "restored slots should be used by the first prompt");
        drop(m);
        mat::dev_free();
        set("STRATA_DS_LUT_DIR", None);
    }
    std::fs::remove_dir_all(routes).unwrap();
    for k in ["STRATA_DS_GPU", "STRATA_DS_DEVICES", "STRATA_DS_GPU_EXPERTS", "STRATA_DS_CPU_SHARE"] { set(k, None); }
}

#[test]
fn grouped_prefill_chain_cpu_fallback_is_bitwise_at_both_key_strides() {
    use common::EnvVar;
    let lock = common::gpu_lock();
    let _cpu = EnvVar::set(&lock, "STRATA_DS_GPU", "0");
    let _chunk = EnvVar::set(&lock, "STRATA_DS_CHUNK", "512");
    let _group = EnvVar::set(&lock, "STRATA_DS_PREFILL_GROUP", "4");
    mat::dev_free();
    let path = std::env::temp_dir().join(format!("strata_stride_{}.gguf", std::process::id()));
    build(&path, false, Layout::Small);
    let g = Gguf::open(&path).unwrap();
    // Sink + 128 raw + one compressed row per pair gives 385 then 641.
    let ids: Vec<_> = PROMPT.iter().copied().cycle().take(1025).collect();
    let run = |flag: &str| {
        let _chain = EnvVar::set(&lock, "STRATA_DS_PREFILL_CHAIN", flag);
        let mut m = DsModel::new(&g).unwrap();
        assert!(mat::dev_info().is_none());
        m.cfg.window = 128;
        let mut logits = m.prefill(&ids);
        logits.extend(m.step(PROMPT[0]));
        assert_eq!(logits.len(), 2 * N_VOCAB);
        assert!(logits.iter().all(|v| v.is_finite()));
        logits.into_iter().map(f32::to_bits).collect::<Vec<_>>()
    };
    assert_eq!(run("0"), run("1"));
    drop(g);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn grouped_prefill_step_shapes() {
    // Use the real forward on a small CPU model. Isolate the process-wide device
    // and environment, and compare by token position, not by execution order.
    if std::env::var_os("DS_SHAPE_CHILD").is_some() {
        let path = std::env::temp_dir().join(format!("strata_steps_{}.gguf", std::process::id()));
        build(&path, false, Layout::Small);
        let g = Gguf::open(&path).unwrap();
        let mut m = DsModel::new(&g).unwrap();
        assert!(mat::dev_info().is_none());
        let ids: Vec<_> = PROMPT.iter().copied().cycle().take(4097).collect();
        let logits = m.prefill(&ids);
        assert_eq!(logits.len(), N_VOCAB);
        assert!(logits.iter().all(|v| v.is_finite()));
        std::fs::remove_file(path).unwrap();
        return;
    }
    let run = |group: &str| {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "grouped_prefill_step_shapes", "--nocapture"])
            .env("DS_SHAPE_CHILD", "1").env("STRATA_DS_GPU", "0")
            .env("STRATA_DS_CHUNK", "512").env("STRATA_DS_PREFILL_GROUP", group)
            .env("STRATA_DS_SHAPES", "1").env("STRATA_DS_PROF", "1")
            .env_remove("STRATA_DS_DUMP").env_remove("STRATA_DS_FORCE_TOPK").env_remove("STRATA_DS_TRACE")
            .output().unwrap();
        let log = String::from_utf8(out.stderr).unwrap();
        eprintln!("GROUP {group}\n{log}");
        assert!(out.status.success());
        let mut shapes: Vec<_> = log.lines().filter(|s| s.starts_with("DS_SHAPE ")).map(str::to_owned).collect();
        shapes.sort();
        assert!(shapes.iter().any(|s| s.contains(" head 1 ")));
        assert!(shapes.iter().any(|s| s.contains(" compressor 512 ")));
        assert_eq!(shapes.iter().filter(|s| s.contains(" attention 512 ")).count(), 16);
        assert_eq!(log.matches(&format!("\n{} tok at ", 512 * group.parse::<usize>().unwrap())).count(), 8 / group.parse::<usize>().unwrap());
        shapes
    };
    let baseline = run("1");
    let four = run("4");
    let eight = run("8");
    assert_eq!(baseline, four);
    assert_eq!(baseline, eight);
}

/// Two handles on one CUDA card. Require real 512-row launches so a fallback cannot pass by comparing
/// the baseline with itself. Run with cargo test --release --test deepseek_synthetic cuda_full_chunks -- --ignored
#[test]
#[ignore = "requires CUDA and compiles two variants of the kernels"]
fn cuda_full_chunks() {
    let lock = common::gpu_lock();
    if std::env::var_os("DS_CUDA_CHUNK_CHILD").is_none() {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "cuda_full_chunks", "--ignored", "--nocapture"])
            .env("DS_CUDA_CHUNK_CHILD", "1").env("STRATA_DS_GPU", "1").env("STRATA_DS_BACKEND", "cuda")
            .env("STRATA_DS_DEVICES", "0,0").env("STRATA_DS_CHUNK", "512").env("STRATA_DS_PROF", "1")
            .env("STRATA_DS_CPU_SHARE", "0").env_remove("STRATA_DS_CPU_ATTN").env_remove("STRATA_MLA_SIMT")
            .env_remove("STRATA_DS_DUMP").env_remove("STRATA_DS_TRACE").output().unwrap();
        let log = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{log}");
        for (prefix, count) in [("DS_HOST_PREFILL ", 4), ("DS_PREFILL_CHAIN ", 4)] {
            let hits = log.lines().filter(|l| l.starts_with(prefix) && l.ends_with(" 512 1")).count();
            assert_eq!(hits, count, "{log}");
        }
        assert_eq!(log.matches("DS_MLA kernel=mla_attn_tc nt=512 nh=64 ").count(), 12, "{log}");
        return;
    }
    use common::EnvVar;
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("ds_cuda_{}.gguf", std::process::id()));
    build(&path, false, Layout::Wide);
    let g = Gguf::open(&path).unwrap();
    let l0: usize = g.tensors.iter().filter(|(n, t)| n.starts_with("blk.0.") && !n.contains("_exps") && t.dims.len() == 2)
        .map(|(_, t)| g.bytes(t).len()).sum();
    let _room = EnvVar::set(&lock, "STRATA_DS_ROOM_GB", &format!("{}", (l0 + 4096) as f64 / 1e9));
    let _group = EnvVar::set(&lock, "STRATA_DS_PREFILL_GROUP", "1");
    let ids: Vec<_> = PROMPT.iter().copied().cycle().take(1025).collect();
    let run = |host, chain| {
        let _host = EnvVar::set(&lock, "STRATA_DS_PREFILL_HOST", host);
        let _chain = EnvVar::set(&lock, "STRATA_DS_PREFILL_CHAIN", chain);
        let mut m = DsModel::new(&g).unwrap();
        assert_eq!(m.attn_cards(), [0, 1]);
        let mut logits = m.prefill(&ids);
        logits.extend(m.step(17));
        drop(m);
        mat::dev_free();
        assert!(logits.iter().all(|v| v.is_finite()));
        logits.into_iter().map(f32::to_bits).collect::<Vec<_>>()
    };
    let baseline = run("0", "0");
    assert_eq!(run("1", "0"), baseline);
    assert_eq!(run("0", "1"), baseline);
    drop(g);
    std::fs::remove_file(path).unwrap();
}
