//! Steering, grammars and request sampling, with NemoChonk's control tokens.
use super::{Arch, Steer, serve::request_sampler, steer::{Decoder, Took}};
use crate::{files::gguf::Gguf, models::nemochonk::{NemoChonk, chat::{ARGS, CALLS, THINK, THINK_END}}, cpu::ops::Sampler, server::http::ChatRequest,
    text::tokenizer::Tokenizer};

fn tekken() -> Tokenizer {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tekken-tokenizer.gguf");
    Tokenizer::from_gguf(&Gguf::open(&path).unwrap()).unwrap()
}

fn steer_for(tok: &Tokenizer, q: &ChatRequest) -> anyhow::Result<Steer> { Steer::for_request(NemoChonk.marks(tok), tok.eos_ids(), 0, tok, q) }

/// A reply of a "model" that prefers `script[i]` at step i (logit 10, the rest 0). Leaves the sampler as the reply ended it.
fn steered(tok: &Tokenizer, steer: &mut Steer, smp: &mut Sampler, script: &[u32]) -> Vec<u32> {
    let mut d = Decoder::new(&NemoChonk, tok, smp.clone(), std::mem::take(steer), tok.eos_ids());
    let mut out = vec![];
    for &want in script {
        let mut logits = vec![0f32; tok.vocab_size()];
        logits[want as usize] = 10.0;
        let Took::Token(t) = d.pick(tok, &mut logits, &mut |_, _| true) else { break };
        out.push(t);
    }
    *smp = d.smp;
    out
}


#[test]
fn budget_and_tool_choice() {
    let tok = tekken();
    let id = |t: &str| tok.token_id(t).unwrap();
    let (think, end, calls, args, eos) = (id(THINK), id(THINK_END), id(CALLS), id(ARGS), 2);
    let words = tok.encode(" a b c d e f").unwrap();
    // the budget: three reasoning tokens, then [/THINK] forced and the answer goes on
    let script: Vec<u32> = [think].into_iter().chain(words.iter().copied()).collect();
    let out = steered(&tok, &mut Steer::new(NemoChonk.marks(&tok), tok.eos_ids(), 3), &mut Sampler::greedy(), &script);
    assert_eq!(out[..5], [think, words[0], words[1], words[2], end]);
    assert_eq!(out[5..], script[5..]);
    let req = |extra: &str| crate::server::http::chat_request(format!(r#"{{"messages":[{{"role":"user","content":"x"}}],"tools":[{{"type":"function","function":{{"name":"get_weather","parameters":{{"type":"object","properties":{{"city":{{"type":"string"}}}},"required":["city"]}}}}}},{{"type":"function","function":{{"name":"ping","parameters":{{}}}}}}]{extra}}}"#).as_bytes()).unwrap();
    // a named function: after the think block its call starts, EOS held off before
    let q = req(r#","tool_choice":{"type":"function","function":{"name":"get_weather"}}"#);
    let mut smp = Sampler::greedy();
    let mut st = steer_for(&tok, &q).unwrap();
    let script: Vec<u32> = [think, words[0], eos, end].into_iter().chain(std::iter::repeat_n(words[1], 8)).collect();
    let out = steered(&tok, &mut st, &mut smp, &script);
    let name = tok.encode("get_weather").unwrap();
    assert_eq!(out[..2], [think, words[0]]);
    assert_ne!(out[2], eos, "EOS before the forced call");
    let at = out.iter().position(|&t| t == calls).expect("a call");
    assert_eq!(out[at + 1..at + 1 + name.len()], name[..]);
    assert_eq!(out[at + 1 + name.len()], args);
    // the arguments follow the function's schema: the grammar is in place, and a word is not a JSON object
    assert!(smp.limit.is_some());
    let mut st = steer_for(&tok, &q).unwrap();
    let mut smp = Sampler::greedy();
    let script: Vec<u32> = [words[0]].into_iter().chain(std::iter::repeat_n(words[1], 3 + name.len())).collect();
    let out = steered(&tok, &mut st, &mut smp, &script);
    assert_eq!(out[0], calls, "no think block: the call starts at once");
    assert_ne!(*out.last().unwrap(), words[1], "the grammar refuses a word as arguments");
    assert!(tok.decode(&out[1 + name.len() + 1..]).unwrap().trim_start().starts_with("{"));
    // "required": [TOOL_CALLS] forced, the name is the model's
    let q = req(r#","tool_choice":"required""#);
    let out = steered(&tok, &mut steer_for(&tok, &q).unwrap(), &mut Sampler::greedy(), &[words[0], words[1]]);
    assert_eq!(out, [calls, words[1]]);
    // "none": the model cannot start a call; "auto": it may
    let q = req(r#","tool_choice":"none""#);
    assert_ne!(steered(&tok, &mut steer_for(&tok, &q).unwrap(), &mut Sampler::greedy(), &[calls])[0], calls);
    let q = req("");
    assert_eq!(steered(&tok, &mut steer_for(&tok, &q).unwrap(), &mut Sampler::greedy(), &[calls])[0], calls);
    // a sampler that does not take the argmax at step 0 (here a penalty on [THINK]) still starts the forced call,
    // and the reply does not run on with EOS banned
    let q = req(r#","tool_choice":{"type":"function","function":{"name":"get_weather"}}"#);
    let mut smp = Sampler::greedy();
    (smp.presence, smp.hist) = (20.0, vec![think as usize]);
    let script: Vec<u32> = [think].into_iter().chain(std::iter::repeat_n(words[1], 3 + name.len())).collect();
    let out = steered(&tok, &mut steer_for(&tok, &q).unwrap(), &mut smp, &script);
    assert_eq!(out[0], calls, "the sampler's pick at step 0 is the call");
    assert_eq!(out[1..1 + name.len()], name[..]);
    assert_eq!(out[1 + name.len()], args);
    // [TOOL_CALLS] right in the reasoning, without [/THINK]: the named call's name and [ARGS] still follow
    let mut smp = Sampler::greedy();
    let script: Vec<u32> = [think, words[0], calls].into_iter().chain(std::iter::repeat_n(words[1], 3 + name.len())).collect();
    let out = steered(&tok, &mut steer_for(&tok, &q).unwrap(), &mut smp, &script);
    assert_eq!(out[..3], [think, words[0], calls]);
    assert_eq!(out[3..3 + name.len()], name[..]);
    assert_eq!(out[3 + name.len()], args);
    assert!(smp.limit.is_some(), "the arguments' grammar is in place");
    assert_ne!(*out.last().unwrap(), words[1], "the grammar refuses a word as arguments");
    // a continued reasoning: no call before the think block ends
    let mut st = steer_for(&tok, &q).unwrap();
    st.think_open = true;
    let out = steered(&tok, &mut st, &mut Sampler::greedy(), &[words[0], words[1]]);
    assert_eq!(out, [words[0], words[1]]);
    // a name outside the tools is an error
    assert!(steer_for(&tok, &req(r#","tool_choice":{"type":"function","function":{"name":"nope"}}"#)).is_err());
}

/// A grammar is decided on the first token the sampler takes, not on the argmax: a penalty on the argmax makes
/// them differ.
#[test]
fn grammar_follows_the_sampled_first_token() {
    let tok = tekken();
    let think = tok.token_id(THINK).unwrap();
    let word = tok.encode(" a b c d e f").unwrap()[0];
    let q = crate::server::http::chat_request(br#"{"messages":[{"role":"user","content":"x"}],"response_format":{"type":"json_object"}}"#).unwrap();
    let mut logits = vec![0f32; tok.vocab_size()];
    // argmax [THINK], penalised: the sampler takes another token, and the grammar holds for it and from then on
    (logits[think as usize], logits[word as usize]) = (10.0, 5.0);
    let mut smp = request_sampler(&Sampler::greedy(), &q, &tok, "nemochonk", None).unwrap();
    (smp.presence, smp.hist) = (20.0, vec![think as usize]);
    let mut d = Decoder::new(&NemoChonk, &tok, smp, Steer::new(NemoChonk.marks(&tok), vec![], 0), vec![]);
    let t = d.smp.pick(&logits).unwrap() as u32;
    assert!(t != think && t != word, "the grammar refuses a word as the start of a JSON object");
    assert!(tok.decode(&[t]).unwrap().trim_start().starts_with('{'));
    let c = d.smp.limit.as_ref().unwrap();
    assert!(!c.waiting() && !c.allows(think));
    // argmax a word, penalised: the sampler takes [THINK], and the grammar waits for [/THINK]
    (logits[think as usize], logits[word as usize]) = (9.0, 10.0);
    let mut smp = request_sampler(&Sampler::greedy(), &q, &tok, "nemochonk", None).unwrap();
    (smp.presence, smp.hist) = (20.0, vec![word as usize]);
    let mut d = Decoder::new(&NemoChonk, &tok, smp, Steer::new(NemoChonk.marks(&tok), vec![], 0), vec![]);
    assert_eq!(d.smp.pick(&logits).unwrap() as u32, think);
    let c = d.smp.limit.as_ref().unwrap();
    assert!(c.waiting() && c.allows(word));
}

/// As the main engine's server: DRY gets the breaker tokens, and the random state starts from the request's seed,
/// else the server's, else the clock.
#[test]
fn request_sampler_as_the_main_engine() {
    let tok = tekken();
    let req = |extra: &str| crate::server::http::chat_request(format!(r#"{{"messages":[{{"role":"user","content":"x"}}]{extra}}}"#).as_bytes()).unwrap();
    let smp = request_sampler(&Sampler::greedy(), &req(r#","dry_multiplier":0.8"#), &tok, "nemochonk-test", None).unwrap();
    let nl = tok.encode("\n").unwrap();
    assert_eq!(smp.dry_breakers.len(), tok.vocab_size());
    assert!(smp.dry_breakers[nl[0] as usize] && !smp.dry_breakers[tok.encode(" a").unwrap()[0] as usize]);
    assert!(request_sampler(&Sampler::greedy(), &req(""), &tok, "nemochonk-test", None).unwrap().dry_breakers.is_empty());
    let rng = |extra: &str, seed: Option<u64>| request_sampler(&Sampler::greedy(), &req(extra), &tok, "nemochonk-test", seed).unwrap().rng;
    assert_ne!(rng("", None), rng("", None), "two requests without a seed draw the same");
    assert_eq!(rng("", Some(5)), rng("", Some(5)));
    assert_eq!(rng(r#","seed":7"#, Some(5)), crate::cpu::ops::seed(Some(7)));
}
