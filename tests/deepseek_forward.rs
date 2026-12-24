//! Gated by STRATA_DS_MODEL (path to shard 1 of DeepSeek-V4.1-Flash, 1017 or 1214). Skips when unset. About 30 s on
//! 12 cores; STRATA_TEST_GPU=cuda runs it on the GPU path.
mod common;
use rusting_strata::engine::kv::Sequence as _;
use rusting_strata::{models::deepseek::forward::DsModel, files::gguf::Gguf, text::tokenizer::Tokenizer};

#[test]
fn first_token_after_france_prompt_is_paris() {
    let Ok(p) = std::env::var("STRATA_DS_MODEL") else { eprintln!("STRATA_DS_MODEL unset, skipping"); return };
    let g = Gguf::open(std::path::Path::new(&p)).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode("The capital of France is").unwrap();
    assert_eq!(ids, [671, 6102, 294, 8760, 344]);
    common::test_gpu();
    let mut m = DsModel::new(&g).unwrap();
    let mut logits = vec![];
    for &t in &ids { logits = m.step(t); }
    let top = |l: &[f32]| {
        let mut order: Vec<usize> = (0..l.len()).collect();
        order.sort_by(|&a, &b| l[b].total_cmp(&l[a]));
        for &i in &order[..5] { eprintln!("{i:>7} {:9.3} {:?}", l[i], tok.decode(&[i as u32]).unwrap()); }
        order[0]
    };
    assert_eq!(top(&logits), 11111, "llama.cpp greedy picks ' Paris' (11111)");
    m.clear();
    let pre = m.prefill(&ids);
    assert_eq!(top(&pre), 11111, "batched prefill");
}
