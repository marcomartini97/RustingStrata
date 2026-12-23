//! GPT-2 style byte-level BPE built from GGUF tokenizer metadata.

use crate::gguf::Gguf;
use anyhow::{Context, anyhow, bail};
use std::collections::{BinaryHeap, HashMap};
use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
use tokenizers::models::bpe::BPE;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::{AddedToken, PreTokenizerWrapper, SplitDelimiterBehavior};

/// llama.cpp `LLAMA_VOCAB_PRE_TYPE_QWEN35` pre-tokenizer regex.
const QWEN35_RE: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// llama.cpp `LLAMA_VOCAB_PRE_TYPE_QWEN2` pre-tokenizer regex (qwen3, qwen3moe, qwen3next).
const QWEN2_RE: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// llama.cpp `LLAMA_VOCAB_PRE_TYPE_CHATGLM4` (GLM-4/5): digits in groups of up to 3.
const GLM4_RE: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// MiniCPM5 first isolates groups of up to three digits, then applies the model's word split.
const MINICPM5_RE: [&str; 2] = [r"\p{N}{1,3}", r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"];

/// llama.cpp `LLAMA_VOCAB_PRE_TYPE_JOYAI_LLM` (DeepSeek-V4): three splits applied one after another.
const JOYAI_RE: [&str; 3] = [
    r"\p{N}{1,3}",
    "[一-龥\u{3040}-\u{309f}\u{30a0}-\u{30ff}]+",
    "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+",
];

/// llama.cpp `LLAMA_VOCAB_PRE_TYPE_FLINT`: digits in groups of three, CJK runs, then Llama-3-style words.
/// GPT-4o (o200k), used by Inkling 2: case-aware words with an optional contraction, digits in groups of three.
const GPT4O_RE: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

const FLINT_RE: [&str; 3] = [
    r"\p{N}{1,3}",
    "[一-龥぀-ゟ゠-ヿ]+",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
];

/// llama.cpp `LLAMA_VOCAB_PRE_TYPE_RAON` (KRAFTON Raon-1 mini): CJK runs, space-joined words, 3-digit groups, NFC normalized.
const RAON_RE: &str = " ?[\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}]+| ?(?:(?:(?![\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}])\\p{L})\\p{M}*)+(?: (?:(?:(?![\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}])\\p{L})\\p{M}*)+)*|\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

/// llama.cpp `LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3` (Mistral Tekken, NemoChonk): case-aware words, digits in right-aligned groups of three.
const TEKKEN_NUM3_RE: &str = r"[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+|[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

enum Inner {
    Hf(tokenizers::Tokenizer),
    Spm(Spm),
}

/// SentencePiece BPE (`tokenizer.ggml.model == "llama"`), matching llama.cpp's `llm_tokenizer_spm_session`.
struct Spm {
    tokens: Vec<String>,
    token_to_id: HashMap<String, u32>,
    /// Normal (mergeable) tokens mapped to `(id, score)`.
    merge_vocab: HashMap<String, (u32, f32)>,
    /// Special/control/user-defined tokens `(text, id)`, longest first.
    special_tokens: Vec<(String, u32)>,
    special_first_byte: [bool; 256],
    byte_tokens: [u32; 256],
    add_space_prefix: bool,
    prepend_always: bool,
}

#[derive(Clone, Copy, PartialEq)]
struct Bigram {
    score: f32,
    left: usize,
    right: usize,
    len: usize,
}
impl Eq for Bigram {}
impl Ord for Bigram {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.score.total_cmp(&other.score).then_with(|| other.left.cmp(&self.left))
    }
}
impl PartialOrd for Bigram {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> { Some(self.cmp(other)) }
}

impl Spm {
    fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let bytes = text.as_bytes();
        let mut i = 0;
        let mut raw_start = 0;
        let mut is_first = true;
        let mut is_prev_special = true;
        while i < bytes.len() {
            let mut matched = None;
            if self.special_first_byte[bytes[i] as usize] {
                let tail = &text[i..];
                for (st, id) in &self.special_tokens {
                    if tail.starts_with(st.as_str()) {
                        matched = Some((st.len(), *id));
                        break;
                    }
                }
            }
            if let Some((len, id)) = matched {
                if raw_start < i {
                    let prepend = self.add_space_prefix && if self.prepend_always { is_prev_special } else { is_first };
                    self.encode_raw(&text[raw_start..i], prepend, &mut out);
                }
                out.push(id);
                i += len;
                raw_start = i;
                is_first = false;
                is_prev_special = true;
            } else {
                let ch = text[i..].chars().next().unwrap();
                i += ch.len_utf8();
            }
        }
        if raw_start < bytes.len() {
            let prepend = self.add_space_prefix && if self.prepend_always { is_prev_special } else { is_first };
            self.encode_raw(&text[raw_start..], prepend, &mut out);
        }
        out
    }

    fn encode_raw(&self, seg: &str, prepend: bool, out: &mut Vec<u32>) {
        if seg.is_empty() { return; }
        let mut escaped = String::with_capacity(seg.len() + 8);
        if prepend && (self.prepend_always || (!seg.starts_with(' ') && !seg.starts_with('\u{2581}'))) {
            escaped.push('\u{2581}');
        }
        for c in seg.chars() {
            if c == ' ' { escaped.push('\u{2581}'); } else { escaped.push(c); }
        }
        struct Sym { start: usize, len: usize, prev: usize, next: usize }
        let mut syms: Vec<Sym> = Vec::with_capacity(escaped.len());
        let mut pos = 0;
        for c in escaped.chars() {
            let len = c.len_utf8();
            let idx = syms.len();
            syms.push(Sym { start: pos, len, prev: if idx == 0 { usize::MAX } else { idx - 1 }, next: idx + 1 });
            pos += len;
        }
        if syms.is_empty() { return; }
        syms.last_mut().unwrap().next = usize::MAX;

        let mut heap = BinaryHeap::new();
        let try_add = |heap: &mut BinaryHeap<Bigram>, syms: &[Sym], left: usize, right: usize| {
            if left == usize::MAX || right == usize::MAX { return; }
            let len = syms[left].len + syms[right].len;
            let piece = &escaped[syms[left].start..syms[left].start + len];
            if let Some(&(_, score)) = self.merge_vocab.get(piece) {
                heap.push(Bigram { score, left, right, len });
            }
        };
        for i in 0..syms.len() - 1 {
            try_add(&mut heap, &syms, i, i + 1);
        }
        while let Some(b) = heap.pop() {
            if syms[b.left].len == 0 || syms[b.right].len == 0 || syms[b.left].len + syms[b.right].len != b.len {
                continue;
            }
            syms[b.left].len += syms[b.right].len;
            syms[b.right].len = 0;
            let next = syms[b.right].next;
            syms[b.left].next = next;
            if next != usize::MAX { syms[next].prev = b.left; }
            try_add(&mut heap, &syms, syms[b.left].prev, b.left);
            try_add(&mut heap, &syms, b.left, syms[b.left].next);
        }
        let mut cur = 0;
        while cur != usize::MAX {
            let piece = &escaped[syms[cur].start..syms[cur].start + syms[cur].len];
            if let Some(&(id, _)) = self.merge_vocab.get(piece) {
                out.push(id);
            } else {
                for &b in piece.as_bytes() {
                    out.push(self.byte_tokens[b as usize]);
                }
            }
            cur = syms[cur].next;
        }
    }

    fn decode(&self, ids: &[u32], special: &[bool]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            let Some(t) = self.tokens.get(id as usize) else { continue };
            if special.get(id as usize).copied().unwrap_or(false) {
                bytes.extend_from_slice(t.as_bytes());
            } else if let Some(h) = t.strip_prefix("<0x").and_then(|h| h.strip_suffix('>'))
                && h.len() == 2
                && let Ok(b) = u8::from_str_radix(h, 16)
            {
                bytes.push(b);
            } else {
                bytes.extend_from_slice(t.replace('\u{2581}', " ").as_bytes());
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

pub struct Tokenizer {
    inner: Inner,
    eos: Vec<u32>,
    /// The BOS id when the GGUF asks for one at the start (`tokenizer.ggml.add_bos_token`).
    bos: Option<u32>,
    /// Control and user-defined tokens (types 3 and 4).
    special: Vec<bool>,
    /// SPM vocabulary (Gemma 4 / Llama): U+2581 for a space, `<0xXX>` for a byte.
    spm: bool,
    bytes: std::sync::OnceLock<Vec<Vec<u8>>>,
    gbytes: std::sync::OnceLock<std::sync::Arc<Vec<Vec<u8>>>>,
}

/// The BOS id when the GGUF asks for one at the start of a prompt.
fn add_bos(g: &Gguf) -> Option<u32> {
    let on = g.meta.get("tokenizer.ggml.add_bos_token").and_then(|v| v.as_u64()) == Some(1);
    on.then(|| g.meta.get("tokenizer.ggml.bos_token_id").and_then(|v| v.as_u64()).map(|v| v as u32)).flatten()
}

/// GPT-2 byte-level BPE writes byte `b` as one printable char: itself for the printable ones, 256 + n for the n-th
/// other byte. This is its inverse.
fn gpt2_byte(c: char) -> Option<u8> {
    let printable = |b: u32| (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
    let c = c as u32;
    if printable(c) { return Some(c as u8); }
    (0..256u32).filter(|&b| !printable(b)).nth(c.checked_sub(256)? as usize).map(|b| b as u8)
}

/// Drops merges whose parts or result are not in the vocab: `BPE::build` refuses them, llama.cpp loads them and never applies them.
/// The result is `a + b`, as the crate builds it with no `continuing_subword_prefix`.
fn known_merges(vocab: &HashMap<String, u32>, merges: Vec<(String, String)>) -> Vec<(String, String)> {
    let n = merges.len();
    let kept: Vec<_> = merges.into_iter()
        .filter(|(a, b)| vocab.contains_key(a) && vocab.contains_key(b) && vocab.contains_key(&format!("{a}{b}")))
        .collect();
    if kept.len() < n { crate::detail!("tokenizer: skipped {} merges with tokens not in the vocab", n - kept.len()); }
    kept
}

/// Pre-tokenizer split regexes supported for `tokenizer.ggml.model = "gpt2"`.
fn pre_regexes(pre: &str) -> Option<&'static [&'static str]> {
    Some(match pre {
        "qwen35" | "qwen4" => &[QWEN35_RE],
        "qwen2" => &[QWEN2_RE],
        "joyai-llm" | "hy_v4" => &JOYAI_RE,
        "flint" => &FLINT_RE,
        "minicpm5" => &MINICPM5_RE, // tokenizer.ggml.pre, independent of general.architecture = minicpm5_moe
        "glm4" | "glm5" | "chatglm-bpe" => &[GLM4_RE],
        // `museglimmer`: Basalt packs; `gpt-4o`: llama.cpp's own name for this split, which its converter writes for Muse.
        "inkling2" | "gigachat4" | "llama4" | "gpt-4o" | "museglimmer" => &[GPT4O_RE],
        "raon" => &[RAON_RE],
        "tekken-num3" | "mistral5" => &[TEKKEN_NUM3_RE],
        _ => return None,
    })
}

impl Tokenizer {
    /// Whether `g`'s tokenizer metadata (`tokenizer.ggml.model` and `tokenizer.ggml.pre`), when present,
    /// is supported by `from_gguf`. Omitted keys remain allowed for minimal header-only test fixtures.
    pub fn supports_gguf(g: &Gguf) -> bool {
        if g.hf_tokenizer_json.is_some() { return true; }
        if crate::kazet::is(g) { return g.meta.get("kazet.tokenizer_json").and_then(|v| v.as_str()).is_some(); }
        let Some(val) = g.meta.get("tokenizer.ggml.model") else { return true };
        let Some(model) = val.as_str() else { return false };
        if model == "gemma4" || model == "llama" { return true; }
        if model != "gpt2" { return false; }
        match g.meta.get("tokenizer.ggml.pre") {
            None => true,
            Some(pre) => pre.as_str().is_some_and(|p| pre_regexes(p).is_some()),
        }
    }

    /// Build a tokenizer directly from embedded HuggingFace `tokenizer.json` bytes (`.basalt` / `.strata`).
    fn from_hf_json(g: &Gguf, json_bytes: &[u8]) -> anyhow::Result<Tokenizer> {
        let inner = tokenizers::Tokenizer::from_bytes(json_bytes)
            .map_err(|e| anyhow!("embedded tokenizer.json: {e}"))?;
        let vocab_size = inner.get_vocab_size(true);
        let mut special = vec![false; vocab_size];
        for (id, tok) in inner.get_added_tokens_decoder() {
            if tok.special && (id as usize) < special.len() {
                special[id as usize] = true;
            }
        }
        let mut eos: Vec<u32> = g.meta.get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_u64()).map(|v| v as u32).into_iter().collect();
        if let Some(a) = g.meta.get("tokenizer.ggml.eog_token_ids").and_then(|v| v.as_arr()) {
            for v in a { if let Some(id) = v.as_u64().map(|x| x as u32) && !eos.contains(&id) { eos.push(id); } }
        }
        for t in ["<|im_end|>", "<|endoftext|>", "<|content_model_end_sampling|>", "<|eot|>", "<turn|>", "<eos>", "</s>"] {
            if let Some(id) = inner.token_to_id(t) && !eos.contains(&id) { eos.push(id); }
        }
        Ok(Tokenizer {
            inner: Inner::Hf(inner),
            eos,
            bos: add_bos(g),
            special,
            spm: false,
            bytes: Default::default(),
            gbytes: Default::default(),
        })
    }

    pub fn from_gguf(g: &Gguf) -> anyhow::Result<Tokenizer> {
        if g.meta.get("tokenizer.ggml.tokens").is_none()
            && let Some(json_bytes) = &g.hf_tokenizer_json
        {
            return Self::from_hf_json(g, json_bytes);
        }
        if crate::kazet::is(g) {
            let json = g.get("kazet.tokenizer_json")?.as_str().context("kazet.tokenizer_json")?;
            let inner: tokenizers::Tokenizer = serde_json::from_str(json).context("invalid KazeT tokenizer")?;
            let vocab = crate::kazet::VOCAB;
            anyhow::ensure!(inner.get_vocab_size(true) == vocab, "invalid KazeT vocabulary");
            for (i, marker) in ["<|user|>", "<|assistant|>", "<|system|>", "<|end|>", "<|endoftext|>"].iter().enumerate() {
                anyhow::ensure!(inner.token_to_id(marker) == Some(8183 + i as u32), "invalid KazeT marker {marker}");
            }
            let mut eos = vec![8186, 8187];
            if g.get("kazet.variant")?.as_str() == Some("chat") { eos.extend([8183, 8184, 8185]); }
            return Ok(Self { inner: Inner::Hf(inner), eos, bos: None,
                special: (0..vocab).map(|id| id >= 8183).collect(), spm: false,
                bytes: Default::default(), gbytes: Default::default() });
        }
        let model = g.get("tokenizer.ggml.model")?.as_str().unwrap_or("");
        if model == "gemma4" { return Self::gemma4(g); }
        if model == "llama" { return Self::spm(g); }
        if model != "gpt2" { bail!("unsupported tokenizer model '{model}'"); }
        let pre = g.get("tokenizer.ggml.pre")?.as_str().unwrap_or("");
        let res = pre_regexes(pre).with_context(|| format!("unsupported pre-tokenizer '{pre}'"))?;
        let strs = |k: &str| -> anyhow::Result<Vec<String>> {
            g.get(k)?.as_arr().with_context(|| format!("{k}: not an array"))?
                .iter().map(|v| v.as_str().map(str::to_string).with_context(|| format!("{k}: not a string"))).collect()
        };
        let tokens = strs("tokenizer.ggml.tokens")?;
        let merges = strs("tokenizer.ggml.merges")?
            .into_iter()
            .map(|m| m.split_once(' ').map(|(a, b)| (a.to_string(), b.to_string())).context("bad merge"))
            .collect::<anyhow::Result<Vec<_>>>()?;
        let vocab: HashMap<String, u32> = tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        let merges = known_merges(&vocab, merges);
        // llama.cpp `qwen4`: the QWEN35 split, and a piece already in the vocabulary is one token (`ignore_merges`).
        let bpe = BPE::builder().vocab_and_merges(vocab, merges).ignore_merges(matches!(pre, "qwen4" | "tekken-num3" | "mistral5")).build().map_err(|e| anyhow!("{e}"))?;

        let mut inner = tokenizers::Tokenizer::new(bpe);
        if pre == "raon" {
            inner.with_normalizer(Some(tokenizers::normalizers::unicode::NFC));
        }
        let mut pre_tok = Vec::new();
        for re in res {
            let split = Split::new(SplitPattern::Regex((*re).into()), SplitDelimiterBehavior::Isolated, false)
                .map_err(|e| anyhow!("{e}"))?;
            pre_tok.push(PreTokenizerWrapper::Split(split));
        }
        pre_tok.push(PreTokenizerWrapper::ByteLevel(ByteLevel::new(false, false, false)));
        inner.with_pre_tokenizer(Some(Sequence::new(pre_tok)));
        inner.with_decoder(Some(ByteLevelDecoder::default()));

        let types = g.get("tokenizer.ggml.token_type")?.as_arr().context("token_type")?;
        let special: Vec<AddedToken> = types.iter().enumerate()
            .filter(|(_, t)| matches!(t.as_u64(), Some(3 | 4)))
            .map(|(i, _)| AddedToken::from(tokens[i].clone(), true))
            .collect();
        inner.add_special_tokens(&special);
        let special = types.iter().map(|t| matches!(t.as_u64(), Some(3 | 4))).collect();

        let mut eos: Vec<u32> = g.meta.get("tokenizer.ggml.eos_token_id").and_then(|v| v.as_u64()).map(|v| v as u32).into_iter().collect();
        if let Some(a) = g.meta.get("tokenizer.ggml.eog_token_ids").and_then(|v| v.as_arr()) {
            for v in a { if let Some(id) = v.as_u64().map(|x| x as u32) && !eos.contains(&id) { eos.push(id); } }
        }
        for t in ["<|im_end|>", "<|endoftext|>"] {
            if let Some(id) = inner.token_to_id(t) && !eos.contains(&id) { eos.push(id); }
        }
        if pre == "inkling2" {
            if let Some(id) = inner.token_to_id("<|content_model_end_sampling|>") && !eos.contains(&id) { eos.push(id); }
        }
        // Muse shares the Inkling pre-tokenizer but ends a turn with its own marker.
        if g.meta.get("general.architecture").and_then(|v| v.as_str()) == Some(crate::muse_glimmer::ARCH)
            && let Some(id) = inner.token_to_id("<|eot|>") && !eos.contains(&id) { eos.push(id); }
        // A GigaChat 4 reply ends with the turn separator.
        if pre == "gigachat4" && let Some(id) = inner.token_to_id("<|message_sep|>") && !eos.contains(&id) { eos.push(id); }
        if pre == "flint" {
            // llama.cpp treats these turn markers as end of generation for Flint.
            for t in ["<|user|>", "<|observation|>"] {
                if let Some(id) = inner.token_to_id(t) && !eos.contains(&id) { eos.push(id); }
            }
        }
        Ok(Tokenizer { inner: Inner::Hf(inner), eos, bos: add_bos(g), special, spm: false, bytes: Default::default(), gbytes: Default::default() })
    }

    /// SentencePiece BPE (`tokenizer.ggml.model == "llama"`, e.g. Nanbeige): score-ordered merges with `<0xXX>` byte fallback.
    fn spm(g: &Gguf) -> anyhow::Result<Tokenizer> {
        let tokens: Vec<String> = g.get("tokenizer.ggml.tokens")?.as_arr().context("tokens")?
            .iter().map(|v| v.as_str().map(str::to_string).context("token")).collect::<anyhow::Result<_>>()?;
        let scores: Vec<f32> = match g.meta.get("tokenizer.ggml.scores").and_then(|v| v.as_arr()) {
            Some(a) if a.len() == tokens.len() => a.iter().map(|v| v.as_f32().unwrap_or(0.0)).collect(),
            _ => vec![0.0; tokens.len()],
        };
        let types: Vec<u64> = match g.meta.get("tokenizer.ggml.token_type").and_then(|v| v.as_arr()) {
            Some(a) if a.len() == tokens.len() => a.iter().map(|v| v.as_u64().unwrap_or(1)).collect(),
            _ => vec![1; tokens.len()],
        };
        let unk_id = g.meta.get("tokenizer.ggml.unknown_token_id").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
        let mut token_to_id = HashMap::with_capacity(tokens.len());
        let mut merge_vocab = HashMap::with_capacity(tokens.len());
        let mut special_tokens = Vec::new();
        let mut special_first_byte = [false; 256];
        let mut byte_tokens = [unk_id; 256];
        let mut special = Vec::with_capacity(tokens.len());
        for (i, tok) in tokens.iter().enumerate() {
            let id = i as u32;
            let ty = types[i];
            token_to_id.entry(tok.clone()).or_insert(id);
            let is_spec = matches!(ty, 3 | 4);
            special.push(is_spec);
            if is_spec && !tok.is_empty() {
                special_first_byte[tok.as_bytes()[0] as usize] = true;
                special_tokens.push((tok.clone(), id));
            } else if ty == 6 {
                if let Some(h) = tok.strip_prefix("<0x").and_then(|h| h.strip_suffix('>'))
                    && h.len() == 2
                    && let Ok(b) = u8::from_str_radix(h, 16)
                {
                    byte_tokens[b as usize] = id;
                }
            } else if ty == 1 && !tok.is_empty() {
                merge_vocab.entry(tok.clone()).or_insert((id, scores[i]));
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.1.cmp(&b.1)));
        let prepend_scheme = g.meta.get("tokenizer.ggml.metaspace.prepend_scheme").and_then(|v| v.as_str()).unwrap_or("always");
        let add_space_prefix = prepend_scheme != "never"
            && g.meta.get("tokenizer.ggml.add_space_prefix").and_then(|v| v.as_u64()).unwrap_or(1) != 0;
        let prepend_always = prepend_scheme == "always";

        let mut eos: Vec<u32> = g.meta.get("tokenizer.ggml.eos_token_id").and_then(|v| v.as_u64()).map(|v| v as u32).into_iter().collect();
        if let Some(a) = g.meta.get("tokenizer.ggml.eog_token_ids").and_then(|v| v.as_arr()) {
            for v in a { if let Some(id) = v.as_u64().map(|x| x as u32) && !eos.contains(&id) { eos.push(id); } }
        }
        for t in ["<|im_end|>", "<|endoftext|>"] {
            if let Some(&id) = token_to_id.get(t) && !eos.contains(&id) { eos.push(id); }
        }
        let spm = Spm { tokens, token_to_id, merge_vocab, special_tokens, special_first_byte, byte_tokens, add_space_prefix, prepend_always };
        Ok(Tokenizer { inner: Inner::Spm(spm), eos, bos: add_bos(g), special, spm: true, bytes: Default::default(), gbytes: Default::default() })
    }

    /// Gemma 4: SPM-style BPE. Spaces become U+2581, merges run over each newline-free run of raw UTF-8, unknown bytes fall back to <0xXX>.
    fn gemma4(g: &Gguf) -> anyhow::Result<Tokenizer> {
        use tokenizers::decoders::{byte_fallback::ByteFallback, fuse::Fuse, sequence::Sequence as DSeq, DecoderWrapper};
        use tokenizers::normalizers::Replace;
        let tokens: Vec<String> = g.get("tokenizer.ggml.tokens")?.as_arr().context("tokens")?
            .iter().map(|v| v.as_str().map(str::to_string).context("token")).collect::<anyhow::Result<_>>()?;
        let merges = g.get("tokenizer.ggml.merges")?.as_arr().context("merges")?.iter()
            .map(|v| v.as_str().and_then(|m| m.split_once(' ')).map(|(a, b)| (a.to_string(), b.to_string())).context("bad merge"))
            .collect::<anyhow::Result<Vec<_>>>()?;
        let vocab: HashMap<String, u32> = tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        let merges = known_merges(&vocab, merges);
        let bpe = BPE::builder().vocab_and_merges(vocab, merges).byte_fallback(true).unk_token("<unk>".into()).build().map_err(|e| anyhow!("{e}"))?;
        let mut inner = tokenizers::Tokenizer::new(bpe);
        inner.with_normalizer(Some(Replace::new(" ", "\u{2581}").map_err(|e| anyhow!("{e}"))?));
        let split = Split::new(SplitPattern::Regex("[^\\n]+|[\\n]+".into()), SplitDelimiterBehavior::Isolated, false).map_err(|e| anyhow!("{e}"))?;
        inner.with_pre_tokenizer(Some(split));
        inner.with_decoder(Some(DSeq::new(vec![
            DecoderWrapper::Replace(tokenizers::normalizers::replace::Replace::new("\u{2581}", " ").map_err(|e| anyhow!("{e}"))?),
            DecoderWrapper::ByteFallback(ByteFallback::new()),
            DecoderWrapper::Fuse(Fuse::new()),
        ])));
        let types = g.get("tokenizer.ggml.token_type")?.as_arr().context("token_type")?;
        let special: Vec<AddedToken> = types.iter().enumerate()
            .filter(|(_, t)| matches!(t.as_u64(), Some(3 | 4)))
            .map(|(i, _)| AddedToken::from(tokens[i].clone(), true))
            .collect();
        inner.add_special_tokens(&special);
        let special = types.iter().map(|t| matches!(t.as_u64(), Some(3 | 4))).collect();
        let mut eos: Vec<u32> = g.meta.get("tokenizer.ggml.eos_token_id").and_then(|v| v.as_u64()).map(|v| v as u32).into_iter().collect();
        for t in ["<turn|>", "<eos>"] {
            if let Some(id) = inner.token_to_id(t) && !eos.contains(&id) { eos.push(id); }
        }
        Ok(Tokenizer { inner: Inner::Hf(inner), eos, bos: add_bos(g), special, spm: true, bytes: Default::default(), gbytes: Default::default() })
    }

    pub fn token_id(&self, t: &str) -> Option<u32> {
        match &self.inner {
            Inner::Hf(inner) => inner.token_to_id(t),
            Inner::Spm(s) => s.token_to_id.get(t).copied(),
        }
    }

    pub fn encode(&self, text: &str) -> anyhow::Result<Vec<u32>> {
        match &self.inner {
            Inner::Hf(inner) => Ok(inner.encode(text, false).map_err(|e| anyhow!("{e}"))?.get_ids().to_vec()),
            Inner::Spm(s) => Ok(s.encode(text)),
        }
    }

    /// `encode` with the BOS token in front when `add_special` and the model asks for one (llama.cpp `/tokenize`).
    pub fn encode_special(&self, text: &str, add_special: bool) -> anyhow::Result<Vec<u32>> {
        let mut ids = self.encode(text)?;
        if add_special && let Some(b) = self.bos { ids.insert(0, b); }
        Ok(ids)
    }

    /// Whether `id` is a control or user-defined token (`<|im_end|>`, `<think>`).
    pub fn is_special(&self, id: u32) -> bool { self.special.get(id as usize).copied().unwrap_or(false) }

    /// The bytes token `id` stands for: its text for a special token, nothing for an id outside the vocabulary.
    /// A token may hold part of a UTF-8 character.
    pub fn token_bytes(&self, id: u32) -> &[u8] {
        let all = self.bytes.get_or_init(|| (0..self.vocab_size() as u32).map(|i| self.bytes_of(i)).collect());
        all.get(id as usize).map_or(&[], |b| b.as_slice())
    }

    /// Decode one generated token without building a table for the entire
    /// vocabulary on the first token. Reuse that table if a grammar built it.
    pub(crate) fn decode_piece(&self, id: u32) -> std::borrow::Cow<'_, [u8]> {
        if self.bytes.get().is_some() {
            std::borrow::Cow::Borrowed(self.token_bytes(id))
        } else {
            std::borrow::Cow::Owned(self.bytes_of(id))
        }
    }

    /// The bytes of each token for a grammar: none for a special token, which a grammar never takes.
    pub fn grammar_bytes(&self) -> std::sync::Arc<Vec<Vec<u8>>> {
        self.gbytes.get_or_init(|| std::sync::Arc::new((0..self.vocab_size() as u32)
            .map(|i| if self.is_special(i) { vec![] } else { self.token_bytes(i).to_vec() }).collect())).clone()
    }

    fn id_to_token(&self, id: u32) -> Option<String> {
        match &self.inner {
            Inner::Hf(inner) => inner.id_to_token(id),
            Inner::Spm(s) => s.tokens.get(id as usize).cloned(),
        }
    }

    fn bytes_of(&self, id: u32) -> Vec<u8> {
        let Some(t) = self.id_to_token(id) else { return vec![] };
        if self.is_special(id) { return t.into_bytes(); }
        if self.spm {
            if let Some(h) = t.strip_prefix("<0x").and_then(|h| h.strip_suffix('>')) && let Ok(b) = u8::from_str_radix(h, 16) { return vec![b]; }
            return t.replace('\u{2581}', " ").into_bytes();
        }
        // A char outside the byte map (an added non-special token) stands for itself.
        let mut out = vec![];
        for c in t.chars() {
            match gpt2_byte(c) { Some(b) => out.push(b), None => out.extend_from_slice(c.encode_utf8(&mut [0; 4]).as_bytes()) }
        }
        out
    }

    pub fn decode(&self, ids: &[u32]) -> anyhow::Result<String> {
        match &self.inner {
            Inner::Hf(inner) => inner.decode(ids, false).map_err(|e| anyhow!("{e}")),
            Inner::Spm(s) => Ok(s.decode(ids, &self.special)),
        }
    }

    pub fn eos_ids(&self) -> Vec<u32> { self.eos.clone() }

    pub fn vocab_size(&self) -> usize {
        match &self.inner {
            Inner::Hf(inner) => inner.get_vocab_size(true),
            Inner::Spm(s) => s.tokens.len(),
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn gpt2_byte_map_is_the_inverse() {
        assert_eq!(super::gpt2_byte('a'), Some(b'a'));
        assert_eq!(super::gpt2_byte('\u{120}'), Some(b' '));  // Ġ
        assert_eq!(super::gpt2_byte('\u{10a}'), Some(b'\n'));  // Ċ
        assert_eq!(super::gpt2_byte('\u{100}'), Some(0));
        assert_eq!(super::gpt2_byte('\u{143}'), Some(173));  // the last of the 68 remapped bytes
        assert_eq!(super::gpt2_byte('\u{144}'), None);
    }

    #[test]
    fn spm_encodes_merges_specials_and_bytes() {
        use std::collections::HashMap;
        let mut tokens: Vec<String> = vec!["<unk>".into(), "<s>".into(), "</s>".into()];
        let mut types = vec![3u64, 3, 3];
        let mut scores = vec![-1000.0f32, -1000.0, -1000.0];
        for b in 0u8..=255 {
            tokens.push(format!("<0x{b:02X}>"));
            types.push(6);
            scores.push(0.0);
        }
        for (tok, ty, sc) in [
            ("\u{2581}", 1, -100.0), ("h", 1, -100.0), ("i", 1, -100.0), ("!", 1, -100.0),
            ("\u{2581}h", 1, -1.0), ("\u{2581}hi", 1, -2.0), ("hi", 1, -5.0),
            ("<|im_start|>", 3, -1000.0), ("<|im_end|>", 3, -1000.0),
        ] {
            tokens.push(tok.into());
            types.push(ty);
            scores.push(sc);
        }
        let mut token_to_id = HashMap::new();
        let mut merge_vocab = HashMap::new();
        let mut special_tokens = Vec::new();
        let mut special_first_byte = [false; 256];
        let mut byte_tokens = [0u32; 256];
        let mut special = Vec::new();
        for (i, tok) in tokens.iter().enumerate() {
            let id = i as u32;
            token_to_id.insert(tok.clone(), id);
            let is_spec = matches!(types[i], 3 | 4);
            special.push(is_spec);
            if is_spec {
                special_first_byte[tok.as_bytes()[0] as usize] = true;
                special_tokens.push((tok.clone(), id));
            } else if types[i] == 6 {
                let b = u8::from_str_radix(&tok[3..5], 16).unwrap();
                byte_tokens[b as usize] = id;
            } else if types[i] == 1 {
                merge_vocab.insert(tok.clone(), (id, scores[i]));
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.1.cmp(&b.1)));
        let spm = super::Spm {
            tokens, token_to_id, merge_vocab, special_tokens, special_first_byte, byte_tokens,
            add_space_prefix: true, prepend_always: false,
        };
        // First raw segment prepends U+2581 -> "\u{2581}hi" merges to single token; '\n' falls back to <0x0A>.
        let ids = spm.encode("hi\n");
        assert_eq!(ids, vec![spm.token_to_id["\u{2581}hi"], spm.byte_tokens[b'\n' as usize]]);
        assert_eq!(spm.decode(&ids, &special), " hi\n");
        // After a leading special token, prepend_scheme="first" does NOT prepend U+2581.
        let chat = spm.encode("<|im_start|>hi<|im_end|>");
        assert_eq!(chat, vec![spm.token_to_id["<|im_start|>"], spm.token_to_id["hi"], spm.token_to_id["<|im_end|>"]]);
        assert_eq!(spm.decode(&chat, &special), "<|im_start|>hi<|im_end|>");
        // Multi-byte UTF-8 falls back to byte tokens and round-trips cleanly.
        let utf8 = spm.encode("<|im_start|>中");
        assert_eq!(spm.decode(&utf8, &special), "<|im_start|>中");
    }

    #[test]
    fn merges_outside_the_vocab_are_dropped() {
        use tokenizers::Model;
        use tokenizers::models::bpe::BPE;
        let vocab: std::collections::HashMap<String, u32> =
            ["a", "b", "c", "ab", "abc"].iter().enumerate().map(|(i, t)| (t.to_string(), i as u32)).collect();
        let m = |a: &str, b: &str| (a.to_string(), b.to_string());
        let good = vec![m("a", "b"), m("ab", "c")];
        let mut all = good.clone();
        all.insert(1, m("b", "c"));  // "bc" is not in the vocab
        all.push(m("x", "a"));  // "x" is not in the vocab
        assert!(BPE::builder().vocab_and_merges(vocab.clone(), all.clone()).build().is_err());
        let kept = super::known_merges(&vocab, all);
        assert_eq!(kept, good);
        let ids = |merges| BPE::builder().vocab_and_merges(vocab.clone(), merges).build().unwrap()
            .tokenize("abcab").unwrap().into_iter().map(|t| t.id).collect::<Vec<_>>();
        assert_eq!(ids(kept), ids(good));
    }

    /// The names Muse Glimmer 1.5 files give the GPT-4o split: `llama4`, `inkling2` or `gpt-4o` in GGUFs, `museglimmer` in
    /// Basalt packs.
    #[test]
    fn muse_names_use_the_gpt4o_split() {
        for pre in ["llama4", "gpt-4o", "museglimmer"] { assert_eq!(super::pre_regexes(pre), Some(&[super::GPT4O_RE][..]), "{pre}"); }
        assert_eq!(super::pre_regexes("llama4"), super::pre_regexes("inkling2"));
        assert!(super::pre_regexes("llama5").is_none());
    }

    /// Ids from llama.cpp `llama-tokenize --ids` (BOS first) for the NemoChonk-Nano GGUF, `tokenizer.ggml.pre = tekken-num3`.
    /// `STRATA_TEST_TEKKEN_GGUF` names another GGUF with the same vocabulary. Skipped when the GGUF is not on this machine.
    #[test]
    fn tekken_num3_matches_llama_cpp() {
        let path = std::env::var_os("STRATA_TEST_TEKKEN_GGUF").map(std::path::PathBuf::from).unwrap_or_else(|| std::path::PathBuf::from(std::env::var("HOME").unwrap_or_default())
            .join("models/NemoChonk-Nano-IQ2_M/NemoChonk-Nano-IQ2_M.gguf"));
        if !path.exists() {
            // Past the test harness's capture, so a plain `cargo test` shows it.
            let _ = std::io::Write::write_fmt(&mut std::io::stderr(), format_args!("SKIPPED tekken_num3_matches_llama_cpp: needs the full tekken vocabulary, {} not found (set STRATA_TEST_TEKKEN_GGUF to a NemoChonk Nano GGUF)\n", path.display()));
            return;
        }
        let tok = super::Tokenizer::from_gguf(&crate::gguf::Gguf::open(&path).unwrap()).unwrap();
        let cases: &[(&str, &[u32])] = &[
        ("Hello, world!", &[1, 21424, 1044, 7451, 1033]),
        ("The capital of France is Paris, and the capital of Germany is", &[1, 2599, 9056, 1398, 10188, 1460, 13125, 1044, 1413, 1327, 9056, 1398, 26048, 1460]),
        ("\u{dc}n\u{ef}c\u{f6}d\u{e9} 123456 tokens", &[1, 154964, 143135, 1792, 53480, 1032, 9768, 17635, 38761]),
        ("[INST] What is the capital of France, and what is it known for? Answer briefly.[/INST]", &[1, 3, 8217, 1460, 1327, 9056, 1398, 10188, 1044, 1413, 4387, 1460, 1732, 10540, 1476, 1063, 7639, 77022, 1046, 4]),
        ("", &[1]),
        ("a", &[1, 1097]),
        (" ", &[1, 1032]),
        ("  ", &[1, 1256]),
        ("\n", &[1, 1010]),
        ("\n\n", &[1, 1266]),
        ("\t", &[1, 1009]),
        ("  leading spaces", &[1, 1032, 15784, 32052]),
        ("trailing spaces   ", &[1, 12611, 13896, 32052, 1284]),
        ("line one\nline two\r\nline three\n\n\nend\n", &[1, 2585, 2906, 1010, 2585, 4195, 1013, 1010, 2585, 6755, 2733, 1459, 1010]),
        ("\ttabbed\t\tcode\n", &[1, 1009, 18742, 6135, 1009, 1009, 4643, 1010]),
        ("fn main() {\n    println!(\"Hello, {}\", 42);\n}\n", &[1, 22748, 4271, 1622, 1503, 1284, 45772, 50484, 21424, 1044, 75301, 1032, 4100, 1462, 1869]),
        ("def f(x):\n    return x**2 + 3.14159\n", &[1, 2884, 1302, 3978, 3620, 1284, 1919, 1875, 1468, 1050, 1677, 1032, 1051, 1046, 1963, 19286, 1010]),
        ("#include <stdio.h>\nint main(){return 0;}", &[1, 4728, 1453, 23938, 3776, 1505, 1615, 4271, 55425, 2928, 1032, 1048, 109079]),
        ("SELECT * FROM t WHERE id=1234567;", &[1, 15791, 1549, 14720, 1265, 17976, 2407, 1061, 1049, 16557, 28299, 1059]),
        ("\u{3053}\u{3093}\u{306b}\u{3061}\u{306f}\u{4e16}\u{754c}\u{3001}\u{5143}\u{6c17}\u{3067}\u{3059}\u{304b}\u{ff1f}", &[1, 158785, 41869, 261647, 49443, 239207, 2410]),
        ("\u{41f}\u{440}\u{438}\u{432}\u{435}\u{442}, \u{43c}\u{438}\u{440}! \u{41a}\u{430}\u{43a} \u{434}\u{435}\u{43b}\u{430}?", &[1, 18705, 3118, 1891, 1044, 41964, 1033, 32465, 87173, 1063]),
        ("\u{4f60}\u{597d}\u{ff0c}\u{4e16}\u{754c}\u{3002}\u{4eca}\u{5929}\u{5929}\u{6c14}\u{5f88}\u{597d}\u{3002}", &[1, 93159, 1756, 41869, 1362, 45530, 233466, 77635, 1362]),
        ("\u{645}\u{631}\u{62d}\u{628}\u{627} \u{628}\u{627}\u{644}\u{639}\u{627}\u{644}\u{645}", &[1, 5761, 1799, 19734, 83585, 9059]),
        ("\u{5e9}\u{5dc}\u{5d5}\u{5dd} \u{5e2}\u{5d5}\u{5dc}\u{5dd}", &[1, 89016, 144134]),
        ("\u{c548}\u{b155}\u{d558}\u{c138}\u{c694} \u{c138}\u{acc4}", &[1, 238129, 66976]),
        ("Gr\u{fc}\u{df}e aus M\u{fc}nchen, se\u{f1}or, caf\u{e9}, na\u{ef}ve, \u{153}uvre", &[1, 6356, 1554, 10700, 3870, 43904, 1044, 64288, 1044, 37862, 1044, 191875, 1651, 1044, 30036]),
        ("\u{1f600} emoji \u{1f680}\u{1f525} test \u{1f468}\u{200d}\u{1f469}\u{200d}\u{1f467}\u{200d}\u{1f466}", &[1, 86012, 1128, 119172, 14809, 1154, 1128, 105736, 1165, 3273, 71301, 1168, 2898, 84930, 1169, 2898, 84930, 1167, 2898, 84930, 1166]),
        ("CamelCaseWord HTTPServer getXMLHttpRequest ALLCAPS lowercase", &[1, 34248, 1314, 11723, 23209, 25318, 11559, 2210, 31743, 9070, 5089, 8644, 20674, 145048, 113811]),
        ("don't I'm we've they'll it's YOU'RE", &[1, 24576, 3218, 1408, 6466, 1793, 11117, 3374, 9420, 1732, 2083, 71725, 1039, 3075]),
        ("1 12 123 1234 12345 123456 1234567 12345678", &[1, 1049, 1032, 1690, 1032, 9768, 1032, 1049, 16557, 1032, 1690, 20500, 1032, 9768, 17635, 1032, 1049, 16557, 28299, 1032, 1690, 20500, 26331]),
        ("x1y22z333w4444", &[1, 1120, 1049, 1121, 2251, 1122, 4129, 1119, 1052, 18010]),
        ("3.14159265358979, 1,234,567.89", &[1, 1051, 1046, 1963, 19286, 23535, 33377, 14628, 1044, 1032, 1049, 1044, 16557, 1044, 28299, 1046, 5784]),
        ("0000000 00 0", &[1, 1048, 1860, 1860, 1032, 1372, 1032, 1048]),
        ("[INST]Hi[/INST]", &[1, 3, 25415, 4]),
        ("[SYSTEM_PROMPT]You are helpful.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Hi[/INST]", &[1, 17, 8683, 1907, 30469, 1046, 18, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 2358, 23665, 37, 3, 25415, 4]),
        ("text before [THINK]reasoning here[/THINK] answer after", &[1, 1910, 5906, 1032, 34, 69242, 1322, 5816, 35, 5873, 4750]),
        ("[INST] [INST][/INST] [/INST]x", &[1, 3, 1032, 3, 4, 1032, 4, 1120]),
        ("<s>hello</s> <unk> <pad>", &[1, 1, 35909, 2, 1032, 0, 1032, 11]),
        ("[TOOL_CALLS][{\"name\": \"f\"}]", &[1, 9, 1091, 3745, 2061, 1557, 1418, 1102, 171811]),
        ("URL: https://example.com/path?a=1&b=2#frag", &[1, 9470, 1058, 6836, 2487, 14296, 2368, 150070, 139595, 1061, 1049, 172931, 1061, 1050, 200054, 3587]),
        ("a--b__c==d /* comment */ // x", &[1, 1097, 1423, 1098, 2075, 1099, 1998, 1100, 6928, 9295, 8405, 1923, 1875]),
        ("  \n  \n x", &[1, 154087, 1875]),
        ("word   \n\nnext", &[1, 3362, 152062, 6661]),
        ("\u{65e5}\u{672c}\u{8a9e} mixed with English 123 and \u{663}\u{664}\u{665} digits \u{bd} \u{b2}\u{b3}", &[1, 238579, 30734, 1724, 12938, 1032, 9768, 1413, 1032, 11081, 141839, 40222, 1032, 3445, 1032, 115474]),
        ("x\u{b2}y\u{b3} \u{4e00}\u{4e8c}\u{4e09} \u{2460}\u{2461}\u{2462}", &[1, 1120, 2983, 1121, 3385, 9350, 4215, 5520, 1032, 50058, 56623, 76056]),
        ("\u{a0}nbsp\u{2003}emspace\u{200b}zwsp", &[1, 11551, 13313, 1313, 1131, 1375, 18453, 2186, 12574, 2354]),
        ("e\u{301} combining a\u{308}", &[1, 1101, 6872, 68765, 1263, 138784]),
        ("\u{0}\u{1}\u{1f} ctrl", &[1, 1000, 1001, 1031, 80002]),
        ("....!!!???;;;:::", &[1, 3485, 24415, 65059, 214556, 91700]),
        ("'quoted' \"double\" `tick`", &[1, 1039, 27884, 1321, 1039, 1418, 11505, 1034, 2250, 127278, 1096]),
        ("The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. ", &[1, 2599, 15327, 47938, 142486, 148678, 2584, 1327, 58479, 17234, 1046, 1879, 15327, 47938, 142486, 148678, 2584, 1327, 58479, 17234, 1046, 1879, 15327, 47938, 142486, 148678, 2584, 1327, 58479, 17234, 1046, 1879, 15327, 47938, 142486, 148678, 2584, 1327, 58479, 17234, 1046, 1879, 15327, 47938, 142486, 148678, 2584, 1327, 58479, 17234, 1046, 1032]),
        ];
        for (text, want) in cases {
            assert_eq!(&tok.encode_special(text, true).unwrap(), want, "text {text:?}");
            // The ids without BOS decode back to the text (no special tokens in the plain cases).
            if !text.contains(['[', '<']) && !text.contains('\u{0}') {
                assert_eq!(&tok.decode(&want[1..]).unwrap(), text, "round trip {text:?}");
            }
        }
        let dir = std::path::Path::new("/tmp/claude/nemochonk");
        if let (Ok(prompt), Ok(ids)) = (std::fs::read_to_string(dir.join("long-prompt.txt")), std::fs::read_to_string(dir.join("out-long/tokens.txt"))) {
            let want: Vec<u32> = ids.lines().filter_map(|l| l.trim().parse().ok()).collect();
            assert_eq!(tok.encode_special(&prompt, true).unwrap(), want, "long prompt");
        }
        assert_eq!(tok.eos_ids().first(), Some(&2));
    }
}
