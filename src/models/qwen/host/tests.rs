use super::*;
use crate::testutil::make_qwen3;

#[test]
fn qwen4_pooled_keys_match_raw_indexer_after_rewind() {
    let Some(path) = std::env::var_os("STRATA_QWEN4") else { return };
    let g = Gguf::open(path.as_ref()).unwrap();
    let mut m = Model::load(&g, None, &[]).unwrap();
    m.cfg.idx_top_k = 8;
    let il = (0..m.cfg.n_layer).find(|&il| m.w.layer(il, "indexer.k_proj.weight").is_ok()).unwrap();
    let d = m.cfg.idx_head_dim;
    let (mut raw, mut cache) = (Vec::new(), Vec::new());
    let mut seed = 42u32;
    let mut random = |n| (0..n).map(|_| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed as i32 as f32 * 2e-10
    }).collect::<Vec<_>>();
    for from in [0, 15, 14, 13, 12] {
        raw.truncate(from * d);
        cache.truncate(from * d);
        for pos in from..27 {
            let key = random(d);
            raw.extend_from_slice(&key);
            m.qsa_append(il, &mut cache, &key, pos);
            if pos < 11 { continue; }
            let q = random(m.cfg.idx_n_head * d);
            let rope = [pos as i32; 4];
            let fast = m.qsa_select(il, &q, &cache, pos, rope);
            // From the raw keys: pool, normalize and rotate each block again.
            let mut pooled = raw.clone();
            for b in 0..(pos + 1) / QSA_POOL {
                let (start, mut mean, mut k) = (b * QSA_POOL, vec![0.0; d], vec![0.0; d]);
                Model::qsa_mean(&raw[start * d..(start + QSA_POOL) * d], &mut mean);
                ops::rms_norm(&mean, &m.f(il, "indexer.k_norm.weight"), m.cfg.eps, &mut k);
                m.rope(&mut k, start, [start as i32; 4]);
                pooled[(start + QSA_POOL - 1) * d..(start + QSA_POOL) * d].copy_from_slice(&k);
            }
            let reference = m.qsa_select(il, &q, &pooled, pos, rope);
            assert_eq!(fast, reference, "rewind to {from}, position {pos}");
        }
    }
}

#[test]
fn minicpm5_selection_bias_does_not_change_expert_weights() {
    let route = select_experts(&[0.1, 0.8, 0.4], Some(&[1.0, 0.0, -0.2]), 2, 3.66);
    assert_eq!(route.iter().map(|(i, _)| *i).collect::<Vec<_>>(), vec![0, 1]);
    assert!((route[0].1 - 3.66 * 0.1 / 0.9).abs() < 1e-6);
    assert!((route[1].1 - 3.66 * 0.8 / 0.9).abs() < 1e-6);
    let plain = select_experts(&[0.1, 0.8, 0.4], None, 2, 0.0);
    assert_eq!(plain.iter().map(|(i, _)| *i).collect::<Vec<_>>(), vec![1, 2]);
}

/// A tiny qwen3 with a zero Q8_0 n-gram table of 200000 rows (34 bytes each, so rows straddle pages) and PLE
/// metadata in two heads (one per order): the rows of a token depend on the two tokens before it.
fn ple_model(tag: &str) -> (std::path::PathBuf, Gguf) {
    let path = std::env::temp_dir().join(format!("strata-ple-pages-{}-{tag}.gguf", std::process::id()));
    crate::testutil::make_qwen3_ple_table(&path, 200_000);
    (path.clone(), Gguf::open(&path).unwrap())
}

fn with_ple(g: &Gguf) -> Model<'_> {
    let mut m = Model::exact(g).unwrap();
    m.cfg.n_embd_ple = 32;
    m.ple = Some(Ple { mult: vec![7919, 104_729, 1_299_709], off: vec![0, 100_000], vocab: vec![99_991, 99_989], eos: 3, heads_per_ngram: 1, direct: None });
    m
}

fn pages_of(m: &Model, rows: &[u64]) -> Vec<(usize, usize)> {
    let t = m.w.get("per_layer_token_embd.weight").unwrap();
    let (base, rb) = (t.data.as_ptr() as usize, t.row_bytes());
    let mut p: Vec<usize> = rows.iter().flat_map(|&r| { let a = base + r as usize * rb; [a & !4095, (a + rb - 1) & !4095] }).collect();
    p.sort_unstable();
    p.dedup();
    p.into_iter().map(|a| (a, 4096)).collect()
}

/// A row that starts in one page and ends in the next is read ahead as both pages.
#[test]
fn ple_pages_covers_both_pages_of_a_row_across_a_boundary() {
    let (path, g) = ple_model("boundary");
    let m = with_ple(&g);
    let t = m.w.get("per_layer_token_embd.weight").unwrap();
    let (base, rb) = (t.data.as_ptr() as usize, t.row_bytes());
    assert_eq!(rb, 34);
    let straddles = |r: u64| { let a = base + r as usize * rb; a & !4095 != (a + rb - 1) & !4095 };
    let mut found = 0;
    for tk in 0..2000u32 {
        let mut prev = [-1i64; 2];
        let rows = m.ple_rows(&mut prev, tk);
        let pages = m.ple_pages([-1; 2], &[tk]);
        for &r in &rows {
            let a = base + r as usize * rb;
            assert!(pages.contains(&(a & !4095, 4096)), "token {tk} row {r}: first page missing");
            assert!(pages.contains(&((a + rb - 1) & !4095, 4096)), "token {tk} row {r}: last page missing");
            found += straddles(r) as usize;
        }
        assert!(pages.windows(2).all(|w| w[0].0 < w[1].0), "sorted and unique");
    }
    assert!(found > 0, "no token read a row across a page boundary: the fixture does not test it");
    std::fs::remove_file(path).ok();
}

/// A 300-token prompt split at the 256-token batch: the second batch hashes with the history `ple_batch`
/// leaves after the first, not with a fresh sequence start.
#[test]
fn ple_page_batches_continue_the_history_across_the_batch_boundary() {
    let (path, g) = ple_model("split");
    let m = with_ple(&g);
    let tokens: Vec<u32> = (0..300u32).map(|i| (i * 37 + 11) % 61).collect();
    assert_eq!(PLE_AHEAD_BATCH, 256);
    let batches: Vec<_> = m.ple_page_batches([-1; 2], &tokens).collect();
    assert_eq!(batches.len(), 2);

    // The reference: ple_batch over the whole prompt in the same two pieces, rows hashed one token at a time.
    let mut prev = [-1i64; 2];
    let pe = m.ple_batch(&mut prev, &tokens[..PLE_AHEAD_BATCH]);
    assert_eq!(pe.len(), PLE_AHEAD_BATCH * m.cfg.n_embd);
    let mut ref_prev = [-1i64; 2];
    let first: Vec<u64> = tokens[..PLE_AHEAD_BATCH].iter().flat_map(|&t| m.ple_rows(&mut ref_prev, t)).collect();
    assert_eq!(prev, ref_prev, "ple_batch leaves the same history");
    let second: Vec<u64> = tokens[PLE_AHEAD_BATCH..].iter().flat_map(|&t| m.ple_rows(&mut prev, t)).collect();
    assert_eq!(batches[0], pages_of(&m, &first));
    assert_eq!(batches[1], pages_of(&m, &second));

    // The history matters: starting the second batch fresh reads other rows.
    let fresh: Vec<u64> = { let mut p = [-1i64; 2]; tokens[PLE_AHEAD_BATCH..].iter().flat_map(|&t| m.ple_rows(&mut p, t)).collect() };
    assert_ne!(second, fresh);
    assert_ne!(batches[1], pages_of(&m, &fresh));
    // One batch over the whole prompt reads the union.
    let mut all: Vec<_> = batches.concat();
    all.sort_unstable();
    all.dedup();
    let mut p = [-1i64; 2];
    let whole: Vec<u64> = tokens.iter().flat_map(|&t| m.ple_rows(&mut p, t)).collect();
    assert_eq!(all, pages_of(&m, &whole));
    std::fs::remove_file(path).ok();
}

fn w_str(b: &mut Vec<u8>, s: &str) { b.extend((s.len() as u64).to_le_bytes()); b.extend(s.as_bytes()); }

fn tiny_adapter(tag: &str) -> std::path::PathBuf {
    let a: Vec<f32> = (0..8).map(|i| i as f32).collect();
    let w: Vec<f32> = (0..6).map(|i| 10.0 + i as f32).collect();
    adapter_file(tag, "blk.0.ffn_down_exps.weight", 4, 2, 3, &a, &w)
}

fn adapter_file(tag: &str, target: &str, in_dim: u64, rank: u64, out_dim: u64, a: &[f32], w: &[f32]) -> std::path::PathBuf {
    let (mut b, mut off) = (Vec::new(), 0u64);
    b.extend(b"GGUF");
    b.extend(3u32.to_le_bytes());
    b.extend(2u64.to_le_bytes());
    b.extend(1u64.to_le_bytes());
    w_str(&mut b, "adapter.lora.alpha");
    b.extend(6u32.to_le_bytes());
    b.extend(2.0f32.to_le_bytes());
    for (name, dims) in [(format!("{target}.lora_a"), [in_dim, rank, 1]), (format!("{target}.lora_b"), [rank, out_dim, 1])] {
        w_str(&mut b, &name);
        b.extend(3u32.to_le_bytes());
        for d in dims { b.extend(d.to_le_bytes()); }
        b.extend(0u32.to_le_bytes());  // F32
        b.extend(off.to_le_bytes());
        off += (dims[0] * dims[1] * dims[2] * 4).next_multiple_of(32);
    }
    while b.len() % 32 != 0 { b.push(0); }
    for t in [a, w] {
        b.extend(t.iter().flat_map(|f| f.to_le_bytes()));
        while b.len() % 32 != 0 { b.push(0); }
    }
    let p = std::env::temp_dir().join(format!("strata-lora-{}-{tag}.gguf", std::process::id()));
    std::fs::write(&p, &b).unwrap();
    p
}

/// A dense target is baked as W + m * B * A (needs `STRATA_MODEL`).
#[test]
fn dense_lora_is_baked() {
    let Some(m) = std::env::var_os("STRATA_MODEL").filter(|m| std::path::Path::new(m).exists()) else { return };
    let g = Gguf::open(std::path::Path::new(&m)).unwrap();
    // The first block that has it: the default model's blk.0 is DeltaNet, which has ssm_out instead.
    let name = &(0..g.tensors.len()).map(|i| format!("blk.{i}.attn_output.weight")).find(|n| g.tensors.contains_key(n)).unwrap();
    let (base, out_dim, in_dim) = { let m0 = Model::exact(&g).unwrap(); let t = m0.w.get(name).unwrap(); (t.to_f32(), t.rows, t.cols) };
    let rank = 3;
    let a: Vec<f32> = (0..rank * in_dim).map(|i| ((i * 7 % 13) as f32 - 6.0) * 1e-3).collect();
    let b: Vec<f32> = (0..out_dim * rank).map(|i| ((i * 5 % 11) as f32 - 5.0) * 1e-2).collect();
    let p = adapter_file("dense", name, in_dim as u64, rank as u64, out_dim as u64, &a, &b);
    let lm = Model::exact_with(&g, None, &[(p.to_str().unwrap().to_string(), 0.5)]);
    std::fs::remove_file(&p).ok();
    let lm = lm.unwrap();
    let got = lm.w.get(name).unwrap().to_f32();
    // alpha 2, scale 0.5, rank 3
    let mult = 0.5 * 2.0 / rank as f32;
    for o in (0..out_dim).step_by(97) {
        for i in (0..in_dim).step_by(31) {
            let d: f32 = (0..rank).map(|r| b[o * rank + r] * a[r * in_dim + i]).sum();
            let want = base[o * in_dim + i] + mult * d;
            assert!((got[o * in_dim + i] - want).abs() <= 1e-5 * want.abs().max(1.0), "{o},{i}: {} vs {want}", got[o * in_dim + i]);
        }
    }
}

#[test]
fn load_lora_adapter() {
    let p = tiny_adapter("parse");
    let l = load_lora(p.to_str().unwrap(), 0.5).unwrap();
    std::fs::remove_file(&p).ok();
    assert_eq!((l.scale, l.alpha), (0.5, 2.0));
    let e = &l.entries["blk.0.ffn_down_exps.weight"];
    assert_eq!((e.rank, e.in_dim, e.out_dim, e.n_expert), (2, 4, 3, 1));
    assert_eq!(e.a[0], (0..8).map(|i| i as f32).collect::<Vec<_>>());
    assert_eq!(e.b[0], (0..6).map(|i| 10.0 + i as f32).collect::<Vec<_>>());
}

fn embd_adapter_file(tag: &str, alpha_key: &str, alpha: f32, rank: u64, n_vocab: u64, n_embd: u64, a: &[f32], b_vals: &[f32]) -> std::path::PathBuf {
    let (mut buf, mut off) = (Vec::new(), 0u64);
    buf.extend(b"GGUF");
    buf.extend(3u32.to_le_bytes());
    buf.extend(2u64.to_le_bytes());
    buf.extend(1u64.to_le_bytes());
    w_str(&mut buf, alpha_key);
    buf.extend(6u32.to_le_bytes());
    buf.extend(alpha.to_le_bytes());
    for (name, dims) in [
        ("token_embd.weight.lora_a", [rank, n_vocab]),
        ("token_embd.weight.lora_b", [rank, n_embd]),
    ] {
        w_str(&mut buf, name);
        buf.extend(2u32.to_le_bytes());
        for d in dims { buf.extend(d.to_le_bytes()); }
        buf.extend(0u32.to_le_bytes()); // F32
        buf.extend(off.to_le_bytes());
        off += (dims[0] * dims[1] * 4).next_multiple_of(32);
    }
    while buf.len() % 32 != 0 { buf.push(0); }
    for t in [a, b_vals] {
        buf.extend(t.iter().flat_map(|f| f.to_le_bytes()));
        while buf.len() % 32 != 0 { buf.push(0); }
    }
    let p = std::env::temp_dir().join(format!("strata-lora-{}-{tag}.gguf", std::process::id()));
    std::fs::write(&p, &buf).unwrap();
    p
}

#[test]
fn token_embd_lora_loads_and_applies_at_lookup() {
    let mp = std::env::temp_dir().join(format!("strata-embd-lora-model-{}.gguf", std::process::id()));
    make_qwen3(&mp, 0);
    let g = Gguf::open(&mp).unwrap();
    let base = Model::exact(&g).unwrap();
    let (n_vocab, n_embd, rank) = (base.cfg.n_vocab, base.cfg.n_embd, 2usize);
    let a: Vec<f32> = (0..n_vocab * rank).map(|i| ((i * 3 % 11) as f32 - 5.0) * 0.1).collect();
    let b: Vec<f32> = (0..n_embd * rank).map(|i| ((i * 5 % 13) as f32 - 6.0) * 0.1).collect();
    let p = embd_adapter_file("embd", "adapter.lora_alpha", 4.0, rank as u64, n_vocab as u64, n_embd as u64, &a, &b);
    let spec = [(p.to_str().unwrap().to_string(), 0.5f32)];
    let m_baked = Model::exact_with(&g, None, &spec).unwrap();
    let m_fast = Model::load(&g, None, &spec).unwrap();
    std::fs::remove_file(&p).ok();

    assert_eq!(m_baked.loras[0].alpha, 4.0);
    assert!(!m_baked.w.lora_baked.contains("token_embd.weight"), "token_embd.weight must not be baked into F32");
    let mult = 0.5 * 4.0 / rank as f32;
    for tok in [0u32, 3, (n_vocab - 1) as u32] {
        let e0 = base.embed(tok);
        let e_baked = m_baked.embed(tok);
        let e_fast = m_fast.embed(tok);
        assert_eq!(e_baked, e_fast);
        for o in 0..n_embd {
            let delta: f32 = (0..rank).map(|r| a[tok as usize * rank + r] * b[o * rank + r]).sum();
            let want = e0[o] + mult * delta;
            assert!((e_baked[o] - want).abs() < 1e-6, "tok {tok} dim {o}: {} vs {want}", e_baked[o]);
        }
    }
    drop((base, m_baked, m_fast));
    drop(g);
    std::fs::remove_file(&mp).ok();
}

#[test]
fn token_embd_lora_dimensions_are_checked() {
    let mp = std::env::temp_dir().join(format!("strata-embd-lora-bad-{}.gguf", std::process::id()));
    make_qwen3(&mp, 0);
    let g = Gguf::open(&mp).unwrap();
    let p = embd_adapter_file("embd-bad", "adapter.lora.alpha", 1.0, 1, 3, 5, &[0.0; 3], &[0.0; 5]);
    let r = Model::exact_with(&g, None, &[(p.to_str().unwrap().to_string(), 1.0)]);
    std::fs::remove_file(&p).ok();
    let e = format!("{:#}", r.err().expect("mismatched token_embd LoRA must be refused"));
    assert!(e.contains("token_embd.weight") && e.contains("adapter is 3x5"), "{e}");
    drop(g);
    std::fs::remove_file(&mp).ok();
}

/// A routed-expert adapter whose dimensions are not the base tensor's is refused (needs `STRATA_MODEL`, a MoE model).
#[test]
fn routed_expert_lora_dimensions_are_checked() {
    let Some(m) = std::env::var_os("STRATA_MODEL").filter(|m| std::path::Path::new(m).exists()) else { return };
    let g = Gguf::open(std::path::Path::new(&m)).unwrap();
    if !g.tensors.contains_key("blk.0.ffn_down_exps.weight") { return; }
    let p = tiny_adapter("dims");
    let r = Model::exact_with(&g, None, &[(p.to_str().unwrap().to_string(), 1.0)]);
    std::fs::remove_file(&p).ok();
    let e = format!("{:#}", r.err().expect("a 3x4 adapter on the expert down matrix must be refused"));
    assert!(e.contains("blk.0.ffn_down_exps.weight") && e.contains("adapter is 3x4"), "{e}");
}

#[test]
fn load_eagle3_aux_config() {
    // Build tiny target GGUF (`qwen3moe` with 1 layer, embd=4, n_vocab=8, nh=2, nkv=1, hd=2)
    let tgt = tiny_eagle_target();

    // Build tiny EAGLE3 aux GGUF (`draft_vocab=3`, draft `heads=2x4`, `kv=1`, `ff=6`, `d2t` relative `[0, 0, 5]` -> abs `[0, 1, 7]`)
    let mut aux = crate::testutil::TinyGguf::new("eagle3");
    aux.u32("eagle3.attention.head_count", 2);
    aux.f32("eagle3.rope.freq_base", 1000000.0);
    aux.i32s("eagle3.target_layers", &[0, 0, 0]);
    aux.floats("fc.weight", &[12, 4], |_| 0.0);
    aux.floats("output.weight", &[4, 3], |_| 0.0);
    aux.floats("output_norm.weight", &[4], |_| 0.0);
    aux.floats("blk.0.attn_norm.weight", &[4], |_| 0.0);
    aux.floats("blk.0.attn_norm_2.weight", &[4], |_| 0.0);
    aux.floats("blk.0.ffn_norm.weight", &[4], |_| 0.0);
    aux.floats("blk.0.attn_q.weight", &[8, 8], |_| 0.0);
    aux.floats("blk.0.attn_k.weight", &[8, 4], |_| 0.0);
    aux.floats("blk.0.attn_v.weight", &[8, 4], |_| 0.0);
    aux.floats("blk.0.attn_output.weight", &[8, 4], |_| 0.0);
    aux.floats("blk.0.ffn_gate.weight", &[4, 6], |_| 0.0);
    aux.floats("blk.0.ffn_up.weight", &[4, 6], |_| 0.0);
    aux.floats("blk.0.ffn_down.weight", &[6, 4], |_| 0.0);
    aux.tensor("d2t", &[3], 27, &[0i64, 0, 5].map(i64::to_le_bytes).concat());

    let pt = std::env::temp_dir().join(format!("strata-e3-tgt-{}.gguf", std::process::id()));
    let pa = std::env::temp_dir().join(format!("strata-e3-aux-{}.gguf", std::process::id()));
    std::fs::write(&pt, &tgt).unwrap();
    aux.write(&pa);
    let gt = Gguf::open(&pt).unwrap();
    let ga = Gguf::open(&pa).unwrap();
    let m = Model::exact_with(&gt, Some(&ga), &[]).unwrap();
    std::fs::remove_file(&pt).ok();
    std::fs::remove_file(&pa).ok();
    let ec = m.cfg.eagle3.as_ref().expect("eagle3 config loaded");
    assert_eq!(m.cfg.n_nextn, 1);
    assert_eq!((ec.n_head, ec.head_dim, ec.n_head_kv, ec.n_ff, ec.draft_vocab), (2, 4, 1, 6, 3));
    assert_eq!(ec.d2t, vec![0, 1, 7]);
}

/// `qwen3moe` with one layer, 4 wide, 8 tokens, two heads of 2 and one K/V head: all zeros.
fn tiny_eagle_target() -> Vec<u8> {
    let mut g = crate::testutil::TinyGguf::new("qwen3moe");
    g.u32("qwen3moe.block_count", 1);
    g.u32("qwen3moe.embedding_length", 4);
    g.u32("qwen3moe.attention.head_count", 2);
    g.u32("qwen3moe.attention.head_count_kv", 1);
    g.f32("qwen3moe.attention.layer_norm_rms_epsilon", 1e-6);
    g.floats("token_embd.weight", &[4, 8], |_| 0.0);
    g.floats("output_norm.weight", &[4], |_| 0.0);
    g.floats("blk.0.attn_norm.weight", &[4], |_| 0.0);
    g.bytes()
}

#[test]
fn eagle3_safetensors_auto_converts_and_loads() {
    let dir = std::env::temp_dir().join(format!("strata-e3-st-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    // Build tiny target GGUF (`qwen3moe` 1 layer, embd=4, n_vocab=8, nh=2, nkv=1, hd=2)
    let tgt = tiny_eagle_target();
    let pt = dir.join("target.gguf");
    std::fs::write(&pt, &tgt).unwrap();

    // Build synthetic HuggingFace EAGLE3 `config.json` + `model.safetensors`
    let cfg_path = dir.join("config.json");
    std::fs::write(
        &cfg_path,
        r#"{
                "hidden_size": 4,
                "intermediate_size": 6,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 4,
                "rms_norm_eps": 1e-6,
                "rope_theta": 1000000.0,
                "norm_before_residual": false,
                "draft_vocab_size": 3,
                "eagle_aux_hidden_state_layer_ids": [0, 0, 0]
            }"#,
    ).unwrap();

    let d2t_bytes: Vec<u8> = [0i64, 0, 5].into_iter().flat_map(|v| v.to_le_bytes()).collect();
    let st_specs: Vec<(&str, &str, Vec<u64>, Vec<u8>)> = vec![
        ("fc.weight", "BF16", vec![4, 12], vec![0u8; 4 * 12 * 2]),
        ("midlayer.input_layernorm.weight", "BF16", vec![4], vec![0u8; 4 * 2]),
        ("midlayer.hidden_norm.weight", "F32", vec![4], vec![0u8; 4 * 4]),
        ("midlayer.self_attn.q_proj.weight", "BF16", vec![8, 8], vec![0u8; 8 * 8 * 2]),
        ("midlayer.self_attn.k_proj.weight", "BF16", vec![4, 8], vec![0u8; 4 * 8 * 2]),
        ("midlayer.self_attn.v_proj.weight", "BF16", vec![4, 8], vec![0u8; 4 * 8 * 2]),
        ("midlayer.self_attn.o_proj.weight", "BF16", vec![4, 8], vec![0u8; 4 * 8 * 2]),
        ("midlayer.post_attention_layernorm.weight", "F32", vec![4], vec![0u8; 4 * 4]),
        ("midlayer.mlp.gate_proj.weight", "BF16", vec![6, 4], vec![0u8; 6 * 4 * 2]),
        ("midlayer.mlp.up_proj.weight", "BF16", vec![6, 4], vec![0u8; 6 * 4 * 2]),
        ("midlayer.mlp.down_proj.weight", "BF16", vec![4, 6], vec![0u8; 4 * 6 * 2]),
        ("norm.weight", "F32", vec![4], vec![0u8; 4 * 4]),
        ("lm_head.weight", "BF16", vec![3, 4], vec![0u8; 3 * 4 * 2]),
        ("d2t", "I64", vec![3], d2t_bytes),
    ];
    let mut st_hdr = serde_json::Map::new();
    let mut st_body = Vec::new();
    for (name, dt, shape, data) in st_specs {
        let start = st_body.len();
        st_body.extend_from_slice(&data);
        let end = st_body.len();
        st_hdr.insert(
            name.to_string(),
            serde_json::json!({"dtype": dt, "shape": shape, "data_offsets": [start, end]}),
        );
    }
    let hdr_bytes = serde_json::to_vec(&st_hdr).unwrap();
    let mut st_file = Vec::with_capacity(8 + hdr_bytes.len() + st_body.len());
    st_file.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    st_file.extend_from_slice(&hdr_bytes);
    st_file.extend_from_slice(&st_body);
    let st_path = dir.join("model.safetensors");
    std::fs::write(&st_path, &st_file).unwrap();

    let aux_gguf = dir.join("model.gguf");
    crate::files::gguf::convert_safetensors_eagle3_to_gguf(&st_path, &cfg_path, &aux_gguf, 48).unwrap();

    let gt = Gguf::open(&pt).unwrap();
    let ga = Gguf::open(&aux_gguf).unwrap();
    let m = Model::exact_with(&gt, Some(&ga), &[]).unwrap();
    std::fs::remove_dir_all(&dir).ok();
    let ec = m.cfg.eagle3.as_ref().expect("eagle3 config loaded from converted safetensors");
    assert_eq!(m.cfg.n_nextn, 1);
    assert_eq!((ec.n_head, ec.head_dim, ec.n_head_kv, ec.n_ff, ec.draft_vocab), (2, 4, 1, 6, 3));
    assert_eq!(ec.d2t, vec![0, 1, 7]);
}

#[test]
fn dflash_safetensors_auto_converts_and_loads() {
    let dir = std::env::temp_dir().join(format!("strata_dflash_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let mut kvs = Vec::new();
    let w_s = |b: &mut Vec<u8>, s: &str| { b.extend((s.len() as u64).to_le_bytes()); b.extend(s.as_bytes()); };
    let w_kv = |b: &mut Vec<u8>, k: &str, t: u32, p: &[u8]| { w_s(b, k); b.extend(t.to_le_bytes()); b.extend(p); };
    let s = |b: &mut Vec<u8>, k: &str, v: &str| { let mut p = Vec::new(); w_s(&mut p, v); w_kv(b, k, 8, &p); };
    s(&mut kvs, "general.architecture", "qwen3");
    w_kv(&mut kvs, "qwen3.block_count", 4, &1u32.to_le_bytes());
    w_kv(&mut kvs, "qwen3.embedding_length", 4, &32u32.to_le_bytes());
    w_kv(&mut kvs, "qwen3.attention.head_count", 4, &2u32.to_le_bytes());
    w_kv(&mut kvs, "qwen3.attention.head_count_kv", 4, &1u32.to_le_bytes());
    w_kv(&mut kvs, "qwen3.attention.key_length", 4, &16u32.to_le_bytes());
    w_kv(&mut kvs, "qwen3.attention.layer_norm_rms_epsilon", 6, &1e-6f32.to_le_bytes());
    let mut hdr = Vec::new();
    let mut body = Vec::new();
    for (name, dims, nb) in [
        ("token_embd.weight", vec![32u64, 4], 32 * 4 * 4),
        ("output_norm.weight", vec![32u64], 32 * 4),
        ("output.weight", vec![32u64, 4], 32 * 4 * 4),
    ] {
        w_s(&mut hdr, name);
        hdr.extend((dims.len() as u32).to_le_bytes());
        for d in dims { hdr.extend(d.to_le_bytes()); }
        hdr.extend(0u32.to_le_bytes());
        hdr.extend((body.len() as u64).to_le_bytes());
        body.resize(body.len() + nb, 0);
        while body.len() % 32 != 0 { body.push(0); }
    }
    let mut tgt = Vec::new();
    tgt.extend(b"GGUF");
    tgt.extend(3u32.to_le_bytes());
    tgt.extend(3u64.to_le_bytes());
    tgt.extend(7u64.to_le_bytes());
    tgt.extend(kvs);
    tgt.extend(hdr);
    while tgt.len() % 32 != 0 { tgt.push(0); }
    tgt.extend(body);
    let pt = dir.join("target.gguf");
    std::fs::write(&pt, &tgt).unwrap();

    let cfg_path = dir.join("config.json");
    std::fs::write(
        &cfg_path,
        r#"{
                "architectures": ["DFlashDraftModel"],
                "dflash_config": { "block_size": 16, "mask_token_id": 2, "target_layer_ids": [0] },
                "hidden_size": 32,
                "intermediate_size": 32,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 16,
                "layer_types": ["sliding_attention", "full_attention"],
                "sliding_window": 4096,
                "rms_norm_eps": 1e-6,
                "rope_parameters": { "rope_theta": 10000000.0 }
            }"#,
    ).unwrap();

    let mut st_specs: Vec<(String, &str, Vec<u64>, Vec<u8>)> = vec![
        ("fc.weight".into(), "BF16", vec![32, 32], vec![0u8; 32 * 32 * 2]),
        ("hidden_norm.weight".into(), "BF16", vec![32], vec![0u8; 32 * 2]),
        ("norm.weight".into(), "BF16", vec![32], vec![0u8; 32 * 2]),
    ];
    for il in 0..2 {
        st_specs.push((format!("layers.{il}.input_layernorm.weight"), "BF16", vec![32], vec![0u8; 32 * 2]));
        st_specs.push((format!("layers.{il}.post_attention_layernorm.weight"), "BF16", vec![32], vec![0u8; 32 * 2]));
        st_specs.push((format!("layers.{il}.self_attn.q_norm.weight"), "BF16", vec![16], vec![0u8; 16 * 2]));
        st_specs.push((format!("layers.{il}.self_attn.k_norm.weight"), "BF16", vec![16], vec![0u8; 16 * 2]));
        st_specs.push((format!("layers.{il}.self_attn.q_proj.weight"), "BF16", vec![32, 32], vec![0u8; 32 * 32 * 2]));
        st_specs.push((format!("layers.{il}.self_attn.k_proj.weight"), "BF16", vec![16, 32], vec![0u8; 16 * 32 * 2]));
        st_specs.push((format!("layers.{il}.self_attn.v_proj.weight"), "BF16", vec![16, 32], vec![0u8; 16 * 32 * 2]));
        st_specs.push((format!("layers.{il}.self_attn.o_proj.weight"), "BF16", vec![32, 32], vec![0u8; 32 * 32 * 2]));
        st_specs.push((format!("layers.{il}.mlp.gate_proj.weight"), "BF16", vec![32, 32], vec![0u8; 32 * 32 * 2]));
        st_specs.push((format!("layers.{il}.mlp.up_proj.weight"), "BF16", vec![32, 32], vec![0u8; 32 * 32 * 2]));
        st_specs.push((format!("layers.{il}.mlp.down_proj.weight"), "BF16", vec![32, 32], vec![0u8; 32 * 32 * 2]));
    }
    let mut st_hdr = serde_json::Map::new();
    let mut st_body = Vec::new();
    for (name, dt, shape, data) in st_specs {
        let start = st_body.len();
        st_body.extend_from_slice(&data);
        st_hdr.insert(name, serde_json::json!({"dtype": dt, "shape": shape, "data_offsets": [start, st_body.len()]}));
    }
    let hdr_bytes = serde_json::to_vec(&st_hdr).unwrap();
    let mut st_file = Vec::with_capacity(8 + hdr_bytes.len() + st_body.len());
    st_file.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    st_file.extend_from_slice(&hdr_bytes);
    st_file.extend_from_slice(&st_body);
    let st_path = dir.join("model.safetensors");
    std::fs::write(&st_path, &st_file).unwrap();

    let aux_gguf = dir.join("model-dflash-q8_0.gguf");
    crate::files::gguf::convert_safetensors_dflash_to_gguf(&st_path, &cfg_path, &aux_gguf, 1).unwrap();
    let gt = Gguf::open(&pt).unwrap();
    let ga = Gguf::open(&aux_gguf).unwrap();
    let m = Model::exact_with(&gt, Some(&ga), &[]).unwrap();
    std::fs::remove_dir_all(&dir).ok();
    let df = m.cfg.dflash.as_ref().expect("dflash config loaded");
    assert_eq!(m.cfg.n_nextn, 0);
    assert_eq!((df.n_layer, df.block_size, df.mask_token_id, df.n_embd, df.n_ff, df.n_head, df.n_head_kv, df.head_dim, df.sliding_window), (2, 16, 2, 32, 32, 2, 1, 16, 4096));
    assert_eq!(df.target_layer_ids, vec![0]);
    assert_eq!(df.layer_swa, vec![true, false]);
    // Metadata that disagrees with the tensors is refused before any GPU buffer is sized from it.
    crate::models::qwen::gpu::dflash_check(&m, df, "cuda").unwrap();
    for bad in [
        crate::files::config::DFlashConfig { n_ff: 16, ..df.clone() },
        crate::files::config::DFlashConfig { head_dim: 8, n_rot: 8, ..df.clone() },
        crate::files::config::DFlashConfig { n_embd: 16, ..df.clone() },
        crate::files::config::DFlashConfig { conv_kernel_size: 3, ..df.clone() },
        crate::files::config::DFlashConfig { mask_token_id: u32::MAX, ..df.clone() },
    ] {
        assert!(crate::models::qwen::gpu::dflash_check(&m, &bad, "cuda").is_err());
    }
}

#[test]
fn load_llamacpp_dflash2_aux_gguf() {
    let dir = std::env::temp_dir().join(format!("rusting_strata_llamacpp_dflash_{}", std::process::id()));
    std::fs::remove_dir_all(&dir).ok();
    std::fs::create_dir_all(&dir).unwrap();

    let floats = |g: &mut crate::testutil::TinyGguf, tensors: &[(&str, &[u64])]| for (name, dims) in tensors { g.floats(name, dims, |_| 0.0); };

    let mut tkvs = crate::testutil::TinyGguf::new("qwen3");
    tkvs.u32("qwen3.block_count", 2);
    tkvs.u32("qwen3.embedding_length", 32);
    tkvs.u32("qwen3.feed_forward_length", 32);
    tkvs.u32("qwen3.attention.head_count", 2);
    tkvs.u32("qwen3.attention.head_count_kv", 1);
    tkvs.u32("qwen3.attention.key_length", 16);
    tkvs.f32("qwen3.attention.layer_norm_rms_epsilon", 1e-6);
    let pt = dir.join("target.gguf");
    floats(&mut tkvs, &[
        ("token_embd.weight", &[32, 64]),
        ("output_norm.weight", &[32]),
        ("output.weight", &[32, 64]),
    ]);
    tkvs.write(&pt);

    let mut akvs = crate::testutil::TinyGguf::new("dflash");
    akvs.u32("dflash.block_count", 1);
    akvs.u32("dflash.block_size", 8);
    akvs.u32("dflash.embedding_length", 32);
    akvs.u32("dflash.feed_forward_length", 32);
    akvs.u32("dflash.attention.head_count", 2);
    akvs.u32("dflash.attention.head_count_kv", 1);
    akvs.u32("dflash.attention.key_length", 16);
    akvs.u32("dflash.attention.sliding_window", 2048);
    akvs.u32("dflash.conv_kernel_size", 2);
    akvs.u32("dflash.conv_group_size", 4);
    akvs.u32("dflash.selector_rank", 8);
    akvs.u32("dflash.selector_top_k", 4);
    akvs.u32("tokenizer.ggml.mask_token_id", 42);
    akvs.i32s("dflash.target_layers", &[1, 2]);

    let aux_gguf = dir.join("dflash2-llamacpp.gguf");
    floats(&mut akvs, &[
        ("fc.weight", &[64, 32]),
        ("enc.output_norm.weight", &[32]),
        ("output_norm.weight", &[32]),
        ("selector_hidden.weight", &[32, 8]),
        ("selector_predecessor.weight", &[8, 64]),
        ("selector_successor.weight", &[8, 64]),
        ("blk.0.attn_conv_base", &[32, 2, 2]),
        ("blk.0.attn_conv_proj.weight", &[32, 32]),
        ("blk.0.ffn_conv_base", &[32, 2, 2]),
        ("blk.0.ffn_conv_proj.weight", &[32, 32]),
        ("blk.0.attn_norm.weight", &[32]),
        ("blk.0.ffn_norm.weight", &[32]),
        ("blk.0.attn_q_norm.weight", &[16]),
        ("blk.0.attn_k_norm.weight", &[16]),
        ("blk.0.attn_q.weight", &[32, 32]),
        ("blk.0.attn_k.weight", &[32, 16]),
        ("blk.0.attn_v.weight", &[32, 16]),
        ("blk.0.attn_output.weight", &[32, 32]),
        ("blk.0.ffn_gate.weight", &[32, 32]),
        ("blk.0.ffn_up.weight", &[32, 32]),
        ("blk.0.ffn_down.weight", &[32, 32]),
    ]);
    akvs.write(&aux_gguf);

    let gt = Gguf::open(&pt).unwrap();
    let ga = Gguf::open(&aux_gguf).unwrap();
    let mut m = Model::exact_with(&gt, Some(&ga), &[]).unwrap();

    assert!(m.cfg.eagle3.is_none());
    assert_eq!(m.cfg.n_nextn, 0);
    let df = m.cfg.dflash.as_ref().expect("llamacpp dflash2 config loaded");
    assert_eq!(df.mask_token_id, 42);
    assert_eq!(df.target_layer_ids, vec![0, 1]);
    crate::models::qwen::gpu::dflash_check(&m, df, "cuda").unwrap();

    let name = "dflash.blk.0.ffn_gate.weight";
    let gate = m.w.get(name).unwrap();
    m.w.built.insert(name.into(), Tensor { ty: crate::quant::GgmlType::MXFP8, ..gate });
    let err = crate::models::qwen::gpu::dflash_check(&m, df, "hip").unwrap_err().to_string();
    assert!(err.contains(name) && err.contains("MXFP8"), "{err}");
    m.w.built.insert(name.into(), Tensor { ty: crate::quant::GgmlType::Q8K, ..gate });
    let err = crate::models::qwen::gpu::dflash_check(&m, df, "cuda").unwrap_err().to_string();
    assert!(err.contains(name) && err.contains("Q8_K"), "{err}");

    // Same llama.cpp unprefixed DFlash2 draft must also override a target carrying a built-in MTP head (n_nextn > 0).
    let mut mtp_kvs = crate::testutil::TinyGguf::new("qwen3");
    mtp_kvs.u32("qwen3.block_count", 3);
    mtp_kvs.u32("qwen3.nextn_predict_layers", 1);
    mtp_kvs.u32("qwen3.embedding_length", 32);
    mtp_kvs.u32("qwen3.feed_forward_length", 32);
    mtp_kvs.u32("qwen3.attention.head_count", 2);
    mtp_kvs.u32("qwen3.attention.head_count_kv", 1);
    mtp_kvs.u32("qwen3.attention.key_length", 16);
    mtp_kvs.f32("qwen3.attention.layer_norm_rms_epsilon", 1e-6);
    let pt_mtp = dir.join("target-mtp.gguf");
    floats(&mut mtp_kvs, &[
        ("token_embd.weight", &[32, 64]),
        ("output_norm.weight", &[32]),
        ("output.weight", &[32, 64]),
    ]);
    mtp_kvs.write(&pt_mtp);
    let gt_mtp = Gguf::open(&pt_mtp).unwrap();
    let m_mtp = Model::exact_with(&gt_mtp, Some(&ga), &[]).unwrap();

    assert_eq!(m_mtp.cfg.n_nextn, 0);
    assert!(m_mtp.cfg.dflash.is_some(), "llamacpp dflash2 must replace target MTP head");

    // An aux GGUF tagged general.architecture="dflash" without fc.weight (e.g. DSpark / incomplete file)
    // must not disable the target's built-in MTP head.
    let mut nofc_kvs = crate::testutil::TinyGguf::new("dflash");
    let aux_nofc = dir.join("dflash-no-fc.gguf");
    floats(&mut nofc_kvs, &[
        ("dspark_fuse.weight", &[32, 32]),
    ]);
    nofc_kvs.write(&aux_nofc);
    let ga_nofc = Gguf::open(&aux_nofc).unwrap();
    let m_nofc = Model::exact_with(&gt_mtp, Some(&ga_nofc), &[]).unwrap();
    std::fs::remove_dir_all(&dir).ok();

    assert_eq!(m_nofc.cfg.n_nextn, 1, "aux without fc.weight must keep target MTP head");
    assert!(m_nofc.cfg.dflash.is_none());
}

#[test]
fn sensenova_loop_mhc_cpu_matches_gpu() {
    if crate::backend::cuda::kv_mode() != 0 { eprintln!("skipping: quantized KV caches change the numerics"); return; }
    let dir = std::env::temp_dir().join(format!("strata_snloop_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let mut kvs = Vec::new();
    let w_s = |b: &mut Vec<u8>, s: &str| { b.extend((s.len() as u64).to_le_bytes()); b.extend(s.as_bytes()); };
    let w_kv = |b: &mut Vec<u8>, k: &str, t: u32, p: &[u8]| { w_s(b, k); b.extend(t.to_le_bytes()); b.extend(p); };
    let s = |b: &mut Vec<u8>, k: &str, v: &str| { let mut p = Vec::new(); w_s(&mut p, v); w_kv(b, k, 8, &p); };
    s(&mut kvs, "general.architecture", "sensenova_loop");
    w_kv(&mut kvs, "sensenova_loop.block_count", 4, &4u32.to_le_bytes());
    w_kv(&mut kvs, "sensenova_loop.embedding_length", 4, &64u32.to_le_bytes());
    w_kv(&mut kvs, "sensenova_loop.feed_forward_length", 4, &64u32.to_le_bytes());
    w_kv(&mut kvs, "sensenova_loop.attention.head_count", 4, &1u32.to_le_bytes());
    w_kv(&mut kvs, "sensenova_loop.attention.head_count_kv", 4, &1u32.to_le_bytes());
    w_kv(&mut kvs, "sensenova_loop.attention.key_length", 4, &64u32.to_le_bytes());
    w_kv(&mut kvs, "sensenova_loop.attention.layer_norm_rms_epsilon", 6, &1e-6f32.to_le_bytes());
    w_kv(&mut kvs, "sensenova_loop.mhc.streams", 4, &2u32.to_le_bytes());
    // recurrent_layers = [false, false, false, false]
    w_s(&mut kvs, "sensenova_loop.attention.recurrent_layers");
    kvs.extend(9u32.to_le_bytes());
    kvs.extend(7u32.to_le_bytes());
    kvs.extend(4u64.to_le_bytes());
    kvs.extend([0u8, 0, 0, 0]);
    // mhc.layer_kinds = [1 (enter), 2 (leave), 1 (enter visit 2), 2 (leave visit 2)]
    w_s(&mut kvs, "sensenova_loop.mhc.layer_kinds");
    kvs.extend(9u32.to_le_bytes());
    kvs.extend(4u32.to_le_bytes());
    kvs.extend(4u64.to_le_bytes());
    for v in [1u32, 2, 1, 2] { kvs.extend(v.to_le_bytes()); }

    let mut hdr = Vec::new();
    let mut body = Vec::new();
    let mut seed = 1usize;
    let mut add_t = |name: &str, dims: &[u64], scale: f32| {
        w_s(&mut hdr, name);
        hdr.extend((dims.len() as u32).to_le_bytes());
        for &d in dims { hdr.extend(d.to_le_bytes()); }
        hdr.extend(0u32.to_le_bytes()); // F32
        hdr.extend((body.len() as u64).to_le_bytes());
        let n: usize = dims.iter().product::<u64>() as usize;
        for i in 0..n {
            let v = if scale == 0.0 {
                1.0f32
            } else {
                (((seed * 31 + i * 17 + 7) % 97) as f32 - 48.0) * scale
            };
            body.extend_from_slice(&v.to_le_bytes());
        }
        seed += 1;
        while body.len() % 32 != 0 { body.push(0); }
    };
    add_t("token_embd.weight", &[64, 8], 0.02);
    add_t("output_norm.weight", &[64], 0.0);
    add_t("output.weight", &[64, 8], 0.02);
    // Only physical layers 0 and 1 are stored in the GGUF; virtual layers 2 and 3 loop over 0 and 1!
    for il in 0..2 {
        add_t(&format!("blk.{il}.attn_norm.weight"), &[64], 0.0);
        add_t(&format!("blk.{il}.post_attention_norm.weight"), &[64], 0.0);
        add_t(&format!("blk.{il}.attn_q_norm.weight"), &[64], 0.0);
        add_t(&format!("blk.{il}.attn_k_norm.weight"), &[64], 0.0);
        add_t(&format!("blk.{il}.attn_q.weight"), &[64, 128], 0.01); // q_gate = true -> 2 * n_head * head_dim = 128
        add_t(&format!("blk.{il}.attn_k.weight"), &[64, 64], 0.01);
        add_t(&format!("blk.{il}.attn_v.weight"), &[64, 64], 0.01);
        add_t(&format!("blk.{il}.attn_output.weight"), &[64, 64], 0.01);
        add_t(&format!("blk.{il}.ffn_gate.weight"), &[64, 64], 0.01);
        add_t(&format!("blk.{il}.ffn_up.weight"), &[64, 64], 0.01);
        add_t(&format!("blk.{il}.ffn_down.weight"), &[64, 64], 0.01);
        add_t(&format!("blk.{il}.mhc_attn.weight"), &[128, 8], 0.01);
        add_t(&format!("blk.{il}.mhc_attn.bias"), &[8], 0.01);
        add_t(&format!("blk.{il}.mhc_ffn.weight"), &[128, 8], 0.01);
        add_t(&format!("blk.{il}.mhc_ffn.bias"), &[8], 0.01);
    }
    let n_tensors = 3 + 2 * 15;
    let mut gg = Vec::new();
    gg.extend(b"GGUF");
    gg.extend(3u32.to_le_bytes());
    gg.extend((n_tensors as u64).to_le_bytes());
    gg.extend(11u64.to_le_bytes());
    gg.extend(kvs);
    gg.extend(hdr);
    while gg.len() % 32 != 0 { gg.push(0); }
    gg.extend(body);
    let p = dir.join("snloop.gguf");
    std::fs::write(&p, &gg).unwrap();

    let g = Gguf::open(&p).unwrap();
    let m = Model::exact(&g).unwrap();
    assert_eq!(m.cfg.phys_layer, vec![0, 1, 0, 1]);
    assert_eq!(m.cfg.mhc_streams, 2);

    let mut st = State::new(&m.cfg);
    let mut cpu_logits = Vec::new();
    for &tok in &[1u32, 3, 2, 4] {
        cpu_logits = m.step(&mut st, tok);
    }

    if let Ok(bk) = crate::backend::open(None, 0) {
        let mut gm = crate::models::qwen::gpu::GpuModel::load(&m, bk, 64, 0, 0, 0).unwrap();
        let mut gpu_logits = Vec::new();
        for &tok in &[1u32, 3, 2, 4] {
            gpu_logits = gm.step(tok).unwrap();
        }
        let max_err = cpu_logits.iter().zip(&gpu_logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        crate::say!("sensenova_loop decode vs cpu max_err = {max_err}");
        assert!(max_err < 1e-2, "sensenova_loop CPU vs GPU decode max_err = {max_err} (cpu={cpu_logits:?}, gpu={gpu_logits:?})");

        if let Ok(bk2) = crate::backend::open(None, 0) {
            let mut gm_pf = crate::models::qwen::gpu::GpuModel::load(&m, bk2, 64, 64, 0, 0).unwrap();
            gm_pf.short = 2;
            let pf_logits = gm_pf.prefill(&[1u32, 3, 2, 4]).unwrap();
            let max_err_pf = cpu_logits.iter().zip(&pf_logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let max_err_gpu = gpu_logits.iter().zip(&pf_logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            crate::say!("sensenova_loop prefill vs cpu max_err = {max_err_pf}, prefill vs gpu_decode max_err = {max_err_gpu}");
            assert!(max_err_pf < 1e-2, "sensenova_loop CPU vs GPU chunked prefill max_err = {max_err_pf} (cpu={cpu_logits:?}, pf={pf_logits:?})");
        }
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// The fast CPU path adds a LoRA's delta at run time (`lora_add`), once per product in `mv` and in `mm`, as
/// the baked weights would: W x + mult B (A x).
#[test]
fn runtime_lora_adds_the_baked_delta() {
    let path = std::env::temp_dir().join(format!("strata_runtime_lora_{}.gguf", std::process::id()));
    make_qwen3(&path, 0);
    let g = Gguf::open(&path).unwrap();
    let (a, b): (Vec<f32>, Vec<f32>) = ((0..128).map(|i| ((i * 7 % 13) as f32 - 6.0) * 0.05).collect(), (0..128).map(|i| ((i * 5 % 11) as f32 - 5.0) * 0.03).collect());
    let adapter = adapter_file("runtime_lora", "blk.0.ffn_down.weight", 64, 2, 64, &a, &b);
    let spec = [(adapter.display().to_string(), 1.0)];
    let (rt, plain) = (Model::load(&g, None, &spec).unwrap(), Model::load(&g, None, &[]).unwrap());
    assert!(rt.w.lora_baked.is_empty() && rt.lora_rt.len() == 1, "the fast path must not bake");
    let mut baked = Model::exact_with(&g, None, &spec).unwrap();
    assert!(baked.lora_rt.is_empty() && !baked.w.lora_baked.is_empty());
    baked.int_dots = true;
    let x: Vec<f32> = (0..64).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.01).collect();
    let (t, tp, tb) = (rt.t(0, "ffn_down.weight"), plain.t(0, "ffn_down.weight"), baked.t(0, "ffn_down.weight"));
    let want: Vec<f32> = baked.mv(&tb, &x).iter().zip(plain.mv(&tp, &x)).map(|(b, p)| b - p).collect();
    let xs = vec![x.clone(), x.clone()];
    for got in [rt.mv(&t, &x), rt.mm(&t, &xs, &OnceCell::new()).remove(1)] {
        let got: Vec<f32> = got.iter().zip(plain.mv(&tp, &x)).map(|(r, p)| r - p).collect();
        let d = got.iter().zip(&want).map(|(g, w)| (g - w).abs()).fold(0f32, f32::max);
        assert!(want.iter().any(|w| w.abs() > 1e-3) && d < 1e-4, "delta off by {d}: {got:?} vs {want:?}");
    }
    std::fs::remove_file(&path).ok();
}

#[test]
fn nvfp4_per_expert_scales_fail_at_load() {
    use crate::files::gguf::TensorInfo;
    let path = std::env::temp_dir().join(format!("strata_nvfp4_scales_{}.gguf", std::process::id()));
    make_qwen3(&path, 0);
    let mut g = Gguf::open(&path).unwrap();
    let scale = "blk.0.ffn_gate_exps.scale";
    let weight = "blk.0.ffn_gate_exps.weight";
    for (name, ty, dims) in [(weight, 40, vec![64, 1, 256]), (scale, 0, vec![256])] {
        g.tensors.insert(name.into(), TensorInfo { name: name.into(), dims, ty, offset: 0, file: 0, expert_stride: 0, nvfp4_scale_off: None });
    }
    let err = Model::exact(&g).err().unwrap().to_string();
    assert!(err.contains("NVFP4") && err.contains(scale), "{err}");
    g.tensors.get_mut(scale).unwrap().dims = vec![1];
    Model::exact(&g).unwrap();
    drop(g);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn cpu_projection_modes() {
    use crate::quant::GgmlType::{F16, F32, Q8_0};
    let path = std::env::temp_dir().join(format!("strata_cpu_projection_{}.gguf", std::process::id()));
    make_qwen3(&path, 0);
    let g = Gguf::open(&path).unwrap();
    let adapter = tiny_adapter("cpu_projection");
    let model = Model::load(&g, Some(&g), &[(adapter.display().to_string(), 1.0)]).unwrap();
    assert!(model.int_dots && model.draft_model.as_ref().unwrap().int_dots);
    assert_eq!(model.loras.len(), 1);
    assert!(!Model::exact(&g).unwrap().int_dots);
    for (ty, cols) in [(F32, 256), (F16, 30), (Q8_0, 96), (Q8_0, 256), (Q8_0, 512), (Q8_0, 768)] {
        let rows = 8;
        let mut data = vec![0; rows * ty.row_bytes(cols as u64)];
        match ty {
            Q8_0 => for (i, b) in data.chunks_exact_mut(34).enumerate() {
                b[..2].copy_from_slice(&half::f16::from_f32(0.025).to_le_bytes());
                for (j, q) in b[2..].iter_mut().enumerate() { *q = ((i * 19 + j * 13) % 89) as u8; }
            },
            F16 => for b in data.chunks_exact_mut(2) { b.copy_from_slice(&half::f16::ONE.to_le_bytes()); },
            F32 => for b in data.chunks_exact_mut(4) { b.copy_from_slice(&1f32.to_le_bytes()); },
            _ => unreachable!(),
        }
        let t = Tensor { ty, cols, rows, data: &data, scale: 0.75 };
        let x: Vec<f32> = (0..cols).map(|i| ((i * 31 % 193) as f32 - 90.0) / 97.0).collect();
        let cache = OnceCell::new();
        let got = model.mv_cached(&t, &x, &cache);
        let mut reference = vec![0.0; rows];
        t.matvec(&x, &mut reference);
        // The integer path where `mv_cached` takes it: Q8_0 in whole 256-column blocks with AVX2, and in its own
        // 32-value blocks where the shared integer path is the default (no AVX2).
        if model.integer_kernel(&t).is_some() {
            assert!(cache.get().is_some());
            let up = Tensor { scale: 1.25, ..t };
            assert_eq!(model.mv_cached(&up, &x, &cache), model.mv(&up, &x));
            let peak = reference.iter().copied().map(f32::abs).fold(0.0, f32::max);
            for (a, b) in got.iter().zip(&reference) { assert!((a - b).abs() < 0.01 * peak); }
        } else {
            assert!(cache.get().is_none());
            for (a, b) in got.iter().zip(&reference) {
                assert!((a - b).abs() <= 1e-5 * b.abs().max(1.0), "{ty:?}: {a} vs {b}");
            }
            let xs = vec![x.clone(), x.iter().rev().copied().collect()];
            let quantized = OnceCell::new();
            let batched = model.mm(&t, &xs, &quantized);
            assert!(quantized.get().is_none());
            for (y, x) in batched.iter().zip(&xs) {
                assert_eq!(*y, model.mv(&t, x));
            }
        }
        let (e, h) = x.split_at(cols / 2);
        let streams = [h, e].concat();
        let expected = [model.mv(&t, &x), model.mv(&t, &[e, e].concat())].concat();
        assert_eq!(model.project_streams(&t, e, &streams), expected);
    }
    std::fs::remove_file(adapter).unwrap();
    std::fs::remove_file(path).unwrap();
}

/// One drafted step as `engine::draft` runs it: the tokens read, the one after them and the hidden row of the last.
fn spec_step(gm: &mut crate::models::qwen::gpu::GpuModel, t: u32, row: usize, k: usize) -> (Vec<u32>, u32, usize) {
    let mut smp = crate::cpu::ops::Sampler::greedy();
    let mut toks = gm.propose(t, row, k, &mut smp).unwrap();
    let (n, next) = gm.check(t, &toks, row, &mut smp).unwrap();
    toks.truncate(n);
    toks.insert(0, t);
    (toks, next, n)
}

#[test]
fn standalone_external_draft_model_spec_step_matches_greedy() {
    let dir = std::env::temp_dir().join(format!("strata_extdraft_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let pt = dir.join("target.gguf");
    let pd = dir.join("draft.gguf");
    make_qwen3(&pt, 0);
    make_qwen3(&pd, 0);

    let gt = Gguf::open(&pt).unwrap();
    let gd = Gguf::open(&pd).unwrap();
    let m = Model::exact_with(&gt, Some(&gd), &[]).unwrap();
    assert!(m.draft_model.is_some());

    if let Ok(bk1) = crate::backend::open(None, 0)
        && let Ok(bk2) = crate::backend::open(None, 0)
    {
        let mut gm_base = crate::models::qwen::gpu::GpuModel::load(&m, bk1, 64, 0, 0, 0).unwrap();
        let mut gm_spec = crate::models::qwen::gpu::GpuModel::load(&m, bk2, 64, 0, 0, 3).unwrap();
        assert!(gm_spec.has_ext_draft());

        let l_base = gm_base.prefill(&[1, 2]).unwrap();
        let l_spec = gm_spec.prefill(&[1, 2]).unwrap();
        let mut next_b = crate::cpu::ops::argmax(&l_base) as u32;
        let mut next_s = crate::cpu::ops::argmax(&l_spec) as u32;
        assert_eq!(next_b, next_s);

        let mut base_toks = Vec::new();
        for _ in 0..8 {
            base_toks.push(next_b);
            next_b = gm_base.step_greedy(next_b).unwrap();
        }
        let mut spec_toks = Vec::new();
        let mut row = 0;
        while spec_toks.len() < 8 {
            let (toks, nx, rw) = spec_step(&mut gm_spec, next_s, row, 3);
            spec_toks.extend_from_slice(&toks);
            next_s = nx;
            row = rw;
        }
        spec_toks.truncate(8);
        assert_eq!(base_toks, spec_toks);

        // Now test when external draft model has different weights (forces rejections and state rollbacks).
        let rejection_draft = dir.join("draft-rejection.gguf");
        make_qwen3(&rejection_draft, 42);
        let gd2 = Gguf::open(&rejection_draft).unwrap();
        let m2 = Model::exact_with(&gt, Some(&gd2), &[]).unwrap();
        if let Ok(bk3) = crate::backend::open(None, 0) {
            let mut gm_diff = crate::models::qwen::gpu::GpuModel::load(&m2, bk3, 64, 0, 0, 3).unwrap();
            let l_diff = gm_diff.prefill(&[1, 2]).unwrap();
            let mut next_d = crate::cpu::ops::argmax(&l_diff) as u32;
            let mut diff_toks = Vec::new();
            let mut row_d = 0;
            while diff_toks.len() < 8 {
                let (toks, nx, rw) = spec_step(&mut gm_diff, next_d, row_d, 3);
                diff_toks.extend_from_slice(&toks);
                next_d = nx;
                row_d = rw;
            }
            diff_toks.truncate(8);
            assert_eq!(base_toks, diff_toks);
        }
    }
    std::fs::remove_dir_all(&dir).ok();
}
