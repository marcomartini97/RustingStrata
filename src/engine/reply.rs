//! Reply tokens to text: bytes to characters, and characters to reasoning, answer and tool calls.
use crate::text::tokenizer::Tokenizer;

/// What a piece of a reply belongs to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Part { Think, Text, Call }

/// Gets each piece; returns false to end the reply.
pub type Sink<'s> = dyn FnMut(Part, &str) -> bool + 's;

/// Splits a reply. An empty `Part::Call` piece starts a call; its body follows in further pieces.
pub trait Reply: Send {
    fn part(&self) -> Part;
    /// Takes the next token; false when `out` asked to stop.
    fn push(&mut self, tok: &Tokenizer, t: u32, out: &mut Sink) -> bool;
    /// The reply is over: what was held back.
    fn finish(&mut self, _tok: &Tokenizer, _out: &mut Sink) {}
}

/// Token bytes to text. Only an incomplete UTF-8 suffix waits for the next token; invalid bytes become U+FFFD, as in
/// `String::from_utf8_lossy`.
#[derive(Default)]
pub struct Pieces { pending: Vec<u8>, ready: String }

impl Pieces {
    pub fn push(&mut self, bytes: &[u8]) -> &str {
        self.pending.extend_from_slice(bytes);
        self.ready.clear();
        let mut rest = self.pending.as_slice();
        loop {
            match std::str::from_utf8(rest) {
                Ok(s) => {
                    self.ready.push_str(s);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let (valid, tail) = rest.split_at(e.valid_up_to());
                    self.ready.push_str(std::str::from_utf8(valid).unwrap());
                    let Some(bad) = e.error_len() else {
                        let used = self.pending.len() - tail.len();
                        self.pending.drain(..used);
                        break;
                    };
                    self.ready.push(char::REPLACEMENT_CHARACTER);
                    rest = &tail[bad..];
                }
            }
        }
        &self.ready
    }

    pub fn finish(&mut self) -> &'static str {
        if self.pending.is_empty() { return ""; }
        self.pending.clear();
        "\u{fffd}"
    }
}

#[derive(Clone, Copy)]
pub struct Tags { pub open: &'static str, pub close: &'static str }

/// A reply whose reasoning stands between two tags in the text, at its start. The tags and the blank space after them
/// are dropped.
pub struct TagReply { pieces: Pieces, tags: Option<Tags>, state: State, buf: String }

#[derive(Clone, Copy, PartialEq)]
enum State {
    /// Nothing but blank space so far: the opening tag may still come.
    Start,
    /// Reasoning; `true` until its first visible character.
    Think(bool),
    Text(bool),
}

impl TagReply {
    pub fn new(tags: Option<Tags>, open: bool) -> TagReply {
        let state = match tags { None => State::Text(false), Some(_) if open => State::Think(true), Some(_) => State::Start };
        TagReply { pieces: Pieces::default(), tags, state, buf: String::new() }
    }

    fn feed(&mut self, s: &str, last: bool, out: &mut Sink) -> bool {
        self.buf += s;
        loop {
            match self.state {
                State::Start => {
                    let open = self.tags.unwrap().open;
                    let t = self.buf.trim_start();
                    if let Some(r) = t.strip_prefix(open) {
                        (self.buf, self.state) = (r.to_string(), State::Think(true));
                    } else if !last && open.starts_with(t) {
                        return true;
                    } else {
                        self.state = State::Text(false);
                    }
                }
                State::Think(lead) => {
                    if lead {
                        let t = self.buf.trim_start_matches('\n');
                        if t.is_empty() { self.buf.clear(); return true; }
                        (self.buf, self.state) = (t.to_string(), State::Think(false));
                    }
                    let close = self.tags.unwrap().close;
                    if let Some(p) = self.buf.find(close) {
                        let rest = self.buf.split_off(p + close.len());
                        self.buf.truncate(p);
                        let r = std::mem::replace(&mut self.buf, rest);
                        self.state = State::Text(true);
                        let r = r.trim_end_matches('\n');
                        if !r.is_empty() && !out(Part::Think, r) { return false; }
                    } else {
                        // A tail that may become the tag stays, with the line ends before it.
                        let keep = if last { 0 } else { (1..close.len()).rev().filter(|&k| close.is_char_boundary(k)).find(|&k| self.buf.ends_with(&close[..k])).unwrap_or(0) };
                        let cut = self.buf[..self.buf.len() - keep].trim_end_matches('\n').len();
                        let rest = self.buf.split_off(cut);
                        let r = std::mem::replace(&mut self.buf, rest);
                        return r.is_empty() || out(Part::Think, &r);
                    }
                }
                State::Text(lead) => {
                    let b = std::mem::take(&mut self.buf);
                    let t = if lead { b.trim_start() } else { &b };
                    if t.is_empty() { return true; }
                    self.state = State::Text(false);
                    return out(Part::Text, t);
                }
            }
        }
    }
}

impl Reply for TagReply {
    fn part(&self) -> Part { if matches!(self.state, State::Think(_)) { Part::Think } else { Part::Text } }
    fn push(&mut self, tok: &Tokenizer, t: u32, out: &mut Sink) -> bool {
        let s = self.pieces.push(&tok.decode_piece(t)).to_string();
        s.is_empty() || self.feed(&s, false, out)
    }
    fn finish(&mut self, _tok: &Tokenizer, out: &mut Sink) {
        let s = self.pieces.finish();
        self.feed(s, true, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_characters_and_invalid_bytes() {
        for data in ["中🙂aé<｜Assistant｜>".as_bytes(), &[240, 159, 146, 97, 255, 224, 169], &[195, 188, 240]] {
            for size in 1..=data.len() {
                let mut pieces = Pieces::default();
                let mut out = String::new();
                for chunk in data.chunks(size) {
                    out.push_str(pieces.push(chunk));
                    assert!(pieces.pending.len() < 4);
                }
                out.push_str(pieces.finish());
                assert_eq!(out, String::from_utf8_lossy(data));
                assert_eq!(pieces.finish(), "");
            }
        }
    }

    /// The split must not depend on where the tokens end.
    #[test]
    fn reasoning_is_split_at_any_piece_size() {
        let tags = Some(Tags { open: "<think:é>", close: "</think:é>" });
        for (text, open, think, answer) in [
            ("<think:é>\nplan\n\nb</think:é>\n\nok", false, "plan\n\nb", "ok"),
            ("plan</think:é>ok", true, "plan", "ok"),
            ("plain </think:é>", false, "", "plain </think:é>"),
            ("<thin", false, "", "<thin"),
            ("cut </think", true, "cut </think", ""),
            ("</think:é>ok", true, "", "ok"),
        ] {
            let chars: Vec<char> = text.chars().collect();
            for size in 1..=chars.len() {
                let (mut r, mut t, mut a) = (TagReply::new(tags, open), String::new(), String::new());
                let mut sink = |p: Part, s: &str| { if p == Part::Think { t += s } else { a += s }; true };
                for c in chars.chunks(size) { assert!(r.feed(&c.iter().collect::<String>(), false, &mut sink)); }
                r.feed("", true, &mut sink);
                assert_eq!((t.as_str(), a.as_str()), (think, answer), "{text:?} by {size}");
            }
        }
    }
}
