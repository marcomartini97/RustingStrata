//! The one text that the CPU runs of the Qwen family. The marks are at the end of the system prompt and of the prompt:
//! templates strip a reply's reasoning or trailing spaces, so the next turn often goes back to one of them.
use crate::{engine::kv::{Kv, Parts, Sequence}, models::qwen::host::{LayerState, State}, app::term};

pub struct Text { kv: Kv, pub st: State, owner: u64 }

impl Sequence for Text {
    fn kv(&self) -> &Kv { &self.kv }
    fn kv_mut(&mut self) -> &mut Kv { &mut self.kv }
    fn holds(&mut self, p: &mut Parts) {
        let st = &mut self.st;
        p.rolls(&mut st.pos);
        p.rolls(&mut st.rope_pos);
        p.rolls(&mut st.ple_prev);
        p.state(&mut st.ple_hist);
        for l in &mut st.layers {
            match l {
                LayerState::Recurrent { conv, s } => { p.state(conv); p.state(s); }
                LayerState::Attn { k, v, ik } => for rows in [k, v, ik] { p.grows(rows); },
            }
        }
    }
    fn moved(&mut self) { if self.kv.toks.is_empty() { self.st.ple_prev = [-1, -1]; } }
}

impl Text {
    /// `budget`: bytes for the marks (`--cache-ram`); 0 reads every prompt from the start.
    pub fn new(st: State, budget: usize) -> Self { Text { kv: Kv::limited(budget), st, owner: 0 } }

    /// Goes back to the longest state `ids` continues, whose length it returns; with the logits when that is all of it.
    /// One client never continues the text of another.
    pub fn open(&mut self, owner: u64, ids: &[u32]) -> (usize, Option<Vec<f32>>) {
        if self.owner != owner { self.clear(); self.owner = owner; }
        let r = self.resume(ids);
        term::reused(r.0);
        r
    }

    /// Tokens the model has read, including any forced thinking delimiters.
    pub fn fed(&mut self, toks: &[u32]) { self.kv.toks.extend_from_slice(toks); }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::qwen::host::Model;

    #[test]
    fn a_text_goes_back_to_its_marks_for_the_same_client() {
        let layers = vec![LayerState::Recurrent { conv: vec![0.], s: vec![0.; 2] }, LayerState::Attn { k: vec![], v: vec![], ik: vec![] }];
        let mut t = Text::new(State { pos: 0, rope_pos: [0; 4], ple_prev: [-1; 2], ple_hist: vec![0.; 3], layers }, 1 << 20);
        let read = |t: &mut Text, ids: &[u32]| for &id in ids {
            t.fed(&[id]);
            t.st.pos += 1;
            let x = t.st.pos as f32;
            t.st.rope_pos = [x as i32; 4];
            t.st.ple_prev = [id as i64, t.st.ple_prev[0]];
            t.st.ple_hist.fill(x);
            for l in &mut t.st.layers {
                match l { LayerState::Recurrent { conv, s } => { conv.fill(x); s.fill(x); } LayerState::Attn { k, v, ik } => { k.extend([x; 2]); v.extend([x; 2]); ik.push(x); } }
            }
        };
        assert_eq!(t.open(14, &[1, 2, 3, 4]), (0, None));
        read(&mut t, &[1, 2]);
        t.mark(None);
        read(&mut t, &[3, 4]);
        t.mark(Some(&[0.25]));
        read(&mut t, &[5, 6]);
        assert_eq!(t.open(14, &[1, 2, 3, 4, 5, 9]), (4, None));
        assert_eq!((t.st.pos, t.st.rope_pos, t.st.ple_prev, &t.st.ple_hist[..]), (4, [4; 4], [4, 3], &[4.; 3][..]));
        let LayerState::Recurrent { conv, s } = &t.st.layers[0] else { panic!() };
        assert_eq!((&conv[..], &s[..]), (&[4.][..], &[4.; 2][..]));
        let LayerState::Attn { k, v, ik } = &t.st.layers[1] else { panic!() };
        assert_eq!((k.len(), v.len(), ik.len()), (8, 8, 4));
        assert_eq!(t.open(14, &[1, 2, 3, 4]), (4, Some(vec![0.25])));
        assert_eq!(t.open(27, &[1, 2, 3, 4, 5]), (0, None));
        assert_eq!((t.st.pos, t.st.ple_prev), (0, [-1; 2]));
        assert_eq!(t.open(14, &[1, 2, 3]), (0, None), "the first client's text is gone");
    }

    #[test]
    fn qwen4_resumed_logits_match_fresh_prefill() {
        let Some(path) = std::env::var_os("STRATA_QWEN4") else { return };
        let g = crate::files::gguf::Gguf::open(path.as_ref()).unwrap();
        let mut m = Model::load(&g, None, &[]).unwrap();
        // Exercise QSA in a short conversation, including rewind into a partial pool.
        m.cfg.idx_top_k = 4;
        let mut t = Text::new(State::new(&m.cfg), 256 << 20);
        for (ids, expected) in [
            (&[1, 2, 3, 4, 5][..], 0),
            (&[1, 2, 3, 4, 5, 6, 7, 8], 7), // prompt plus reply
            (&[1, 2, 3, 4, 5, 6, 7, 8], 8), // exact retry
            (&[1, 2, 3, 4, 5, 6, 7, 8, 9], 8), // rewritten reply
            (&[1, 2, 9, 8], 2), // system only
            (&[9, 8, 7, 6], 0),
        ] {
            let (reused, ready) = t.open(0, ids);
            let got = ready.unwrap_or_else(|| {
                if reused < 2 { m.prefill_prefix(&mut t.st, &ids[reused..2], &mut |_| {}); t.fed(&ids[reused..2]); t.mark(None); }
                let at = t.st.pos;
                let l = m.prefill(&mut t.st, &ids[at..], &mut |_| {});
                t.fed(&ids[at..]);
                t.mark(Some(&l));
                l
            });
            assert_eq!(reused, expected);
            let mut fresh = State::new(&m.cfg);
            let want = m.prefill(&mut fresh, ids, &mut |_| {});
            assert!(got.iter().map(|x| x.to_bits()).eq(want.iter().map(|x| x.to_bits())));
            for id in [6, 7] {
                let got = m.step(&mut t.st, id);
                t.fed(&[id]);
                let want = m.step(&mut fresh, id);
                assert!(got.iter().map(|x| x.to_bits()).eq(want.iter().map(|x| x.to_bits())));
            }
        }
    }
}
