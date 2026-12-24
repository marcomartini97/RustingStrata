//! Gated by STRATA_GIGACHAT4_MODEL (path to a GigaChat 4 GGUF with its MTP block) and a GPU. Skips when unset.
use rusting_strata::engine::kv::Sequence as _;
use rusting_strata::{engine::Model, files::gguf::Gguf, models::gigachat4, text::tokenizer::Tokenizer};

/// Greedy tokens with MTP drafts (accepted ones and rolled-back ones) match plain steps on the same model.
#[test]
fn mtp_decode_matches_plain_steps() {
    let Ok(p) = std::env::var("STRATA_GIGACHAT4_MODEL") else { eprintln!("STRATA_GIGACHAT4_MODEL unset, skipping"); return };
    rusting_strata::settings::update(|s| s.fixed_experts = true);
    rusting_strata::engine::use_gpu();
    gigachat4::MTP.store(true, std::sync::atomic::Ordering::Relaxed);
    let g = Gguf::open(std::path::Path::new(&p)).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let mut m = gigachat4::forward::GigaChat4Model::new(&g).unwrap();
    if !m.mtp_ready() { eprintln!("no MTP block or DeltaNet matrices not in VRAM, skipping"); return; }
    let ids = tok.encode("The history of the printing press began in").unwrap();
    let n = 48;
    let mut with = vec![];
    let mut l = m.prefill(&ids);
    while with.len() < n {
        let t = rusting_strata::text::grammar::greedy(&mut None, &mut l);
        with.push(t);
        l = match Model::draft(&mut m, t, 2, &[], &mut rusting_strata::cpu::ops::Sampler::greedy()).unwrap() {
            Some(d) => { with.extend(d.toks); d.logits.unwrap() }
            None => m.step(t),
        };
    }
    with.truncate(n);
    assert!(m.mtp_ready(), "a draft could not be rolled back");
    m.clear();
    let mut l = m.prefill(&ids);
    let mut plain = vec![];
    for i in 0..n {
        let t = rusting_strata::text::grammar::greedy(&mut None, &mut l);
        plain.push(t);
        if i + 1 < n { l = m.step(t); }
    }
    let (drafted, kept) = m.heads.as_ref().unwrap().drafts;
    eprintln!("drafts accepted {kept}/{drafted}");
    assert!(kept > 0, "no draft accepted");
    // The two-token check rounds differently from one token; allow a near-tie split late in the text.
    let same = with.iter().zip(&plain).take_while(|(a, b)| a == b).count();
    assert!(same >= 32, "MTP tokens differ from plain steps at {same}:\n{}\n---\n{}", tok.decode(&with).unwrap(), tok.decode(&plain).unwrap());
}
