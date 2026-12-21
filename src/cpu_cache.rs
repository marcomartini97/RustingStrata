//! Text chat reuse for one fast CPU runner. Attention appends to the live KV vectors,
//! so a checkpoint only needs their lengths. DeltaNet and PLE overwrite their state.
use rusting_strata::{model::{LayerState, Model, State}, term};

enum Layer {
    Delta { conv: Vec<f32>, s: Vec<f32> },
    Attention { k: usize, v: usize, ik: usize },
}

struct Checkpoint {
    pos: usize,
    rope_pos: [i32; 4],
    ple_prev: [i64; 2],
    ple_hist: Vec<f32>,
    layers: Vec<Layer>,
    logits: Vec<f32>,
}

impl Checkpoint {
    fn bytes(st: &State, vocab: usize) -> usize {
        let recurrent = st.layers.iter().map(|ls| match ls {
            LayerState::Recurrent { conv, s } => conv.len() + s.len(),
            LayerState::Attn { .. } => 0,
        }).sum::<usize>();
        size_of::<Self>() + st.layers.len() * size_of::<Layer>()
            + (recurrent + st.ple_hist.len() + vocab) * size_of::<f32>()
    }

    fn save(st: &State, logits: &[f32]) -> Box<Self> {
        let layers = st.layers.iter().map(|ls| match ls {
            LayerState::Recurrent { conv, s } => Layer::Delta { conv: conv.clone(), s: s.clone() },
            LayerState::Attn { k, v, ik } => Layer::Attention { k: k.len(), v: v.len(), ik: ik.len() },
        }).collect();
        Box::new(Self {
            pos: st.pos, rope_pos: st.rope_pos, ple_prev: st.ple_prev, ple_hist: st.ple_hist.clone(),
            layers, logits: logits.to_vec(),
        })
    }

    fn restore(&self, st: &mut State) {
        debug_assert!(self.pos <= st.pos);
        for (src, dst) in self.layers.iter().zip(&mut st.layers) {
            match (src, dst) {
                (Layer::Delta { conv, s }, LayerState::Recurrent { conv: c, s: state }) => {
                    c.copy_from_slice(conv);
                    state.copy_from_slice(s);
                }
                (Layer::Attention { k, v, ik }, LayerState::Attn { k: keys, v: vals, ik: index }) => {
                    keys.truncate(*k);
                    vals.truncate(*v);
                    index.truncate(*ik);
                }
                _ => unreachable!("a checkpoint belongs to a single model"),
            }
        }
        st.pos = self.pos;
        st.rope_pos = self.rope_pos;
        st.ple_prev = self.ple_prev;
        st.ple_hist.copy_from_slice(&self.ple_hist);
    }
}

pub(super) struct Cache {
    budget: usize,
    owner: u64,
    tokens: Vec<u32>,
    system: Option<Box<Checkpoint>>,
    prompt: Option<Box<Checkpoint>>,
}

impl Cache {
    pub(super) fn new(budget: usize) -> Self {
        Self { budget, owner: 0, tokens: Vec::new(), system: None, prompt: None }
    }

    pub(super) fn clear(&mut self) { *self = Self { owner: self.owner, ..Self::new(self.budget) }; }

    pub(super) fn set_owner(&mut self, owner: u64) {
        if self.owner != owner {
            self.clear();
            self.owner = owner;
        }
    }

    /// Record only tokens actually fed to the model, including any forced thinking delimiters.
    pub(super) fn fed(&mut self, token: u32) {
        if !self.tokens.is_empty() { self.tokens.push(token); }
    }

    fn resume(&self, st: &mut State, ids: &[u32]) -> usize {
        if self.tokens.len() != st.pos || self.tokens.is_empty() { return 0; }
        let common = ids.iter().zip(&self.tokens).take_while(|(a, b)| a == b).count();
        if common == st.pos && common < ids.len() { return common; }
        // The template can strip a reply's reasoning or trailing spaces. Rewind to an exact
        // checkpoint in that case. An arbitrary common prefix has no matching DeltaNet state.
        for saved in [self.prompt.as_ref(), self.system.as_ref()].into_iter().flatten() {
            if saved.pos <= common && (saved.pos < ids.len() || !saved.logits.is_empty()) {
                saved.restore(st);
                return saved.pos;
            }
        }
        0
    }

    pub(super) fn chat(&mut self, m: &Model, st: &mut State, ids: &[u32], sys: usize, live: &mut term::Live)
        -> (Vec<f32>, usize)
    {
        let reused = self.resume(st, ids);
        term::reused(reused);
        live.prefill_total(ids.len() - reused);
        live.prefill_cached(reused);
        if reused == 0 {
            self.clear();
            if st.pos != 0 { *st = State::new(&m.cfg); }
        } else if reused == ids.len() {
            self.tokens.truncate(reused);
            return (self.prompt.as_ref().unwrap().logits.clone(), reused);
        }
        self.prompt = None;
        if self.system.as_ref().is_some_and(|s| s.pos != sys || s.pos > reused) {
            self.system = None;
        }
        let prompt_bytes = Checkpoint::bytes(st, m.cfg.n_vocab);
        if reused < sys && sys < ids.len() && prompt_bytes + Checkpoint::bytes(st, 0) <= self.budget {
            m.prefill_prefix(st, &ids[reused..sys], &mut term::prefilled);
            self.system = Some(Checkpoint::save(st, &[]));
        }
        let logits = m.prefill(st, &ids[st.pos..], &mut term::prefilled);
        if self.budget > 0 {
            self.tokens.clear();
            self.tokens.extend_from_slice(ids);
            if prompt_bytes <= self.budget {
                self.prompt = Some(Checkpoint::save(st, &logits));
            }
        }
        (logits, reused)
    }
}

impl Cache {
    /// `chat` for a prompt with images: `keys` are its rows as `Prompt::cache_keys` names them, so a row of another
    /// image never matches. Reuses the live sequence or the last prompt's checkpoint, and prefills the rest.
    pub(super) fn chat_image(&mut self, m: &Model, st: &mut State, p: &rusting_strata::vision::Prompt,
                             embs: &[Vec<Vec<f32>>], keys: &[u32], live: &mut term::Live) -> anyhow::Result<(Vec<f32>, usize)>
    {
        let reused = self.resume(st, keys);
        term::reused(reused);
        live.prefill_total(keys.len() - reused);
        live.prefill_cached(reused);
        if reused == 0 {
            self.clear();
            if st.pos != 0 { *st = State::new(&m.cfg); }
        } else if reused == keys.len() {
            self.tokens.truncate(reused);
            return Ok((self.prompt.as_ref().unwrap().logits.clone(), reused));
        }
        self.prompt = None;
        self.system = self.system.take().filter(|s| s.pos <= reused);
        let logits = rusting_strata::vision::feed_prompt_from(m, st, p, embs, st.pos)?;
        if self.budget > 0 {
            self.tokens.clear();
            self.tokens.extend_from_slice(keys);
            if Checkpoint::bytes(st, m.cfg.n_vocab) <= self.budget {
                self.prompt = Some(Checkpoint::save(st, &logits));
            }
        }
        Ok((logits, reused))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state(n: usize) -> State {
        let x = n as f32;
        State {
            pos: n, rope_pos: [n as i32; 4], ple_prev: [n as i64, n as i64 - 1], ple_hist: vec![x; 3],
            layers: vec![
                LayerState::Recurrent { conv: vec![x], s: vec![x; 2] },
                LayerState::Attn { k: vec![1.; n * 2], v: vec![2.; n * 2], ik: vec![3.; n] },
            ],
        }
    }

    #[test]
    fn rewind_requires_exact_tokens_and_restores_all_state() {
        let mut cache = Cache::new(1 << 20);
        cache.system = Some(Checkpoint::save(&state(2), &[]));
        cache.prompt = Some(Checkpoint::save(&state(4), &[0.25, 0.5]));
        cache.tokens = vec![1, 2, 3, 4];
        cache.fed(5);
        cache.fed(6);
        for (ids, expected) in [
            (&[1, 2, 3, 4, 5, 6, 7][..], 6),
            (&[1, 2, 3, 4, 5, 9], 4),
            (&[1, 2, 3, 4], 4),
            (&[1, 2, 3, 9], 2),
            (&[1, 2], 0), // the system checkpoint has no logits
            (&[1, 9, 3, 4, 5], 0),
        ] {
            let mut st = state(6);
            assert_eq!(cache.resume(&mut st, ids), expected);
            if expected == 0 { continue; }
            assert_eq!(st.pos, expected);
            assert_eq!(st.rope_pos, [expected as i32; 4]);
            assert_eq!(st.ple_prev, [expected as i64, expected as i64 - 1]);
            assert_eq!(st.ple_hist, [expected as f32; 3]);
            let LayerState::Recurrent { conv, s } = &st.layers[0] else { panic!() };
            assert_eq!(conv, &[expected as f32]);
            assert_eq!(s, &[expected as f32; 2]);
            let LayerState::Attn { k, v, ik } = &st.layers[1] else { panic!() };
            assert_eq!((k.len(), v.len(), ik.len()), (2 * expected, 2 * expected, expected));
        }
        assert_eq!(Checkpoint::bytes(&state(6), 500), Checkpoint::bytes(&state(1), 500));
        cache.clear();
        cache.fed(1);
        assert_eq!(cache.resume(&mut state(1), &[1, 2]), 0);
    }

    #[test]
    fn another_client_cannot_reuse_live_tokens_or_checkpoints() {
        let mut cache = Cache::new(1 << 20);
        cache.set_owner(14);
        cache.tokens = vec![1, 2, 3];
        cache.system = Some(Checkpoint::save(&state(2), &[]));
        cache.prompt = Some(Checkpoint::save(&state(3), &[1.0]));
        cache.set_owner(14);
        assert_eq!(cache.resume(&mut state(3), &[1, 2, 3, 4]), 3);
        cache.set_owner(27);
        assert_eq!(cache.resume(&mut state(3), &[1, 2, 3, 4]), 0);
        assert!(cache.system.is_none() && cache.prompt.is_none());
        cache.clear();
        assert_eq!(cache.owner, 27);
    }

    #[test]
    fn qwen4_resumed_logits_match_fresh_prefill() {
        let Some(path) = std::env::var_os("STRATA_QWEN4") else { return };
        let g = rusting_strata::gguf::Gguf::open(path.as_ref()).unwrap();
        let mut m = Model::load_with_matvec(&g, None, &[], true).unwrap();
        // Exercise QSA in a short conversation, including rewind into a partial pool.
        m.cfg.idx_top_k = 4;
        let mut cache = Cache::new(256 << 20);
        let mut st = State::new(&m.cfg);
        let mut live = term::Live::start();
        for (ids, expected) in [
            (&[1, 2, 3, 4, 5][..], 0),
            (&[1, 2, 3, 4, 5, 6, 7, 8], 7), // prompt plus reply
            (&[1, 2, 3, 4, 5, 6, 7, 8], 8), // exact retry
            (&[1, 2, 3, 4, 5, 6, 7, 8, 9], 8), // rewritten reply
            (&[1, 2, 9, 8], 2), // system only
            (&[9, 8, 7, 6], 0),
        ] {
            let (got, reused) = cache.chat(&m, &mut st, ids, 2, &mut live);
            assert_eq!(reused, expected);
            let mut fresh = State::new(&m.cfg);
            let want = m.prefill(&mut fresh, ids, &mut |_| {});
            assert!(got.iter().map(|x| x.to_bits()).eq(want.iter().map(|x| x.to_bits())));
            for t in [6, 7] {
                let got = m.step(&mut st, t);
                cache.fed(t);
                let want = m.step(&mut fresh, t);
                assert!(got.iter().map(|x| x.to_bits()).eq(want.iter().map(|x| x.to_bits())));
            }
        }
    }
}
