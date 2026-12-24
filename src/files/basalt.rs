//! Reader for `.basalt` v2 (single-file) and v3 (multi-part) model packs (`BASALTMF`).
//!
//! Layout reference (`jesdga95/basalt` `docs/model-file.md`, `include/basalt/core/model_format.hpp`):
//! - 64 KiB little-endian header: 64-byte `FileHeader`, `n_sections × 128`-byte `SectionEntry`,
//!   and (in part 1 of a v3 pack) `extra_parts × 40`-byte `PartEntry`.
//! - Sections: `meta` (JSON with `gguf_kv` and `tensors`), `gguf` (and optional per-tensor sections
//!   like `engram`), `dense` + `dense.index`, `experts` + `experts.layout`, `tokenizer/*`,
//!   `vision/mmproj`, `dspark/gguf`, `dflash2`, `mtp/*`.
//! - Supports standard GGUF-named Basalt packs (Qwen4 / Qwen3.8 / Qwen3.5 / DeepSeek / Gemma 4 / GLM /
//!   Hy4 / Inkling 2 / Muse Glimmer) as well as Basalt's native `mistral5` (NemoChonk / Mistral 5 Nano)
//!   layout, including zero-copy strided experts and lossless Basalt MXFP8 (type 46 -> GGML type 141)
//!   de-interleaving.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{Context, bail, ensure};
use memmap2::Mmap;
use rayon::prelude::*;

use crate::files::gguf::{Backing, Gguf, MoeOptions, TensorInfo, Value};
use crate::quant::GgmlType;

pub const BASALT_MAGIC: &[u8; 8] = b"BASALTMF";
pub const HEADER_BYTES: usize = 65_536;
pub const SECTION_ALIGN: u64 = 2 << 20; // 2 MiB
pub const MAX_SECTIONS: u32 = 511;
pub const MAX_EXTRA_PARTS: u8 = 98; // total parts <= 99

/// Basalt's MXFP8 type id: 4 UE8M0 scales followed by 128 E4M3 codes per 128 values (132 B / 128).
/// RustingStrata's internal `GgmlType::MXFP8` (type 141) stores 4 × (1 UE8M0 scale + 32 E4M3 codes) = 33 B / 32.
pub const BASALT_TYPE_MXFP8: u32 = 46;
const GGML_TYPE_F32: u32 = 0;
const GGML_TYPE_F16: u32 = 1;
const GGML_TYPE_Q8_0: u32 = 8;
const GGML_TYPE_BF16: u32 = 30;
const GGML_TYPE_NVFP4: u32 = 40;
const GGML_TYPE_MXFP8: u32 = 141;
const GGML_TYPE_EXL3: u32 = 160;

#[derive(Clone, Debug)]
pub struct FileHeader {
    pub version: u32,
    pub n_sections: u32,
    pub file_bytes: u64,
    pub part: u8,
    pub extra_parts: u8,
    pub pack_id: [u8; 32],
}

#[derive(Clone, Debug)]
pub struct SectionEntry {
    pub name: String,
    pub offset: u64,
    pub bytes: u64,
    pub sha256: [u8; 32],
    pub part: u8,
}

#[derive(Clone, Debug)]
pub struct PartEntry {
    pub bytes: u64,
    pub pack_id: [u8; 32],
}

#[derive(Clone, Debug)]
pub struct BasaltHeader {
    pub header: FileHeader,
    pub sections: Vec<SectionEntry>,
    pub parts: Vec<PartEntry>,
}

/// Fast magic check on the first 8 bytes of a file.
pub fn is_basalt_magic(path: &Path) -> bool {
    let Ok(mut f) = File::open(path) else { return false };
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic).is_ok() && &magic == BASALT_MAGIC
}

/// Parse a multi-part `.basalt` filename: `"dir/model-01.basalt"` -> `Some(("dir/model", 1))`.
/// Returns `None` for single-file names like `"model.basalt"` or non-`.basalt` files.
pub fn part_info(name: &str) -> Option<(&str, u32)> {
    let body = name.strip_suffix(".basalt")?;
    let (stem, idx) = body.rsplit_once('-')?;
    if idx.len() != 2 || !idx.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let part_num: u32 = idx.parse().ok()?;
    if !(1..=99).contains(&part_num) {
        return None;
    }
    Some((stem, part_num))
}

/// Build the path of 0-based `part_idx` (0 -> part 1, 1 -> part 2, ...) from part 1's path.
pub fn part_path(part1: &Path, part_idx: usize) -> anyhow::Result<PathBuf> {
    if part_idx == 0 {
        return Ok(part1.to_path_buf());
    }
    let name = part1.file_name().and_then(|s| s.to_str()).context("invalid basalt filename")?;
    let stem = name
        .strip_suffix("-01.basalt")
        .with_context(|| format!("{}: multi-part .basalt part 1 must end with -01.basalt", part1.display()))?;
    Ok(part1.with_file_name(format!("{stem}-{:02}.basalt", part_idx + 1)))
}

/// Parse a 64 KiB `.basalt` header frame and validate invariants against `actual_len`.
pub fn parse_header(buf: &[u8], actual_len: u64, path: &Path) -> anyhow::Result<BasaltHeader> {
    ensure!(buf.len() >= HEADER_BYTES, "{}: .basalt header truncated ({} < {HEADER_BYTES})", path.display(), buf.len());
    ensure!(&buf[0..8] == BASALT_MAGIC, "{}: not a .basalt file", path.display());
    let version = u32::from_le_bytes(buf[8..12].try_into()?);
    ensure!(matches!(version, 2 | 3), "{}: unsupported .basalt version {version} (expected 2 or 3)", path.display());
    let n_sections = u32::from_le_bytes(buf[12..16].try_into()?);
    ensure!(n_sections <= MAX_SECTIONS, "{}: .basalt n_sections {n_sections} > {MAX_SECTIONS}", path.display());
    let file_bytes = u64::from_le_bytes(buf[16..24].try_into()?);
    let part = buf[24];
    let extra_parts = buf[25];
    ensure!(extra_parts <= MAX_EXTRA_PARTS, "{}: .basalt extra_parts {extra_parts} > {MAX_EXTRA_PARTS}", path.display());
    if version == 2 {
        ensure!(extra_parts == 0 && part == 0, "{}: .basalt v2 must have part=0, extra_parts=0", path.display());
    }
    ensure!(
        file_bytes == actual_len,
        "{}: .basalt file size mismatch (header says {file_bytes} B, actual {actual_len} B)",
        path.display()
    );
    let mut pack_id = [0u8; 32];
    pack_id.copy_from_slice(&buf[32..64]);
    let header = FileHeader { version, n_sections, file_bytes, part, extra_parts, pack_id };

    let sec_table_end = 64usize + (n_sections as usize) * 128;
    let parts_count = if part == 0 { extra_parts as usize } else { 0 };
    let table_end = sec_table_end + parts_count * 40;
    ensure!(table_end <= HEADER_BYTES, "{}: .basalt header tables exceed 64 KiB", path.display());

    let n_parts = 1usize + extra_parts as usize;
    let mut sections = Vec::with_capacity(n_sections as usize);
    for i in 0..n_sections as usize {
        let base = 64 + i * 128;
        let name_raw = &buf[base..base + 64];
        let nul = name_raw.iter().position(|&b| b == 0).unwrap_or(64);
        let name = std::str::from_utf8(&name_raw[..nul])
            .with_context(|| format!("{}: non-UTF-8 section name at index {i}", path.display()))?
            .to_string();
        let offset = u64::from_le_bytes(buf[base + 64..base + 72].try_into()?);
        let bytes = u64::from_le_bytes(buf[base + 72..base + 80].try_into()?);
        let mut sha256 = [0u8; 32];
        sha256.copy_from_slice(&buf[base + 80..base + 112]);
        let sec_part = buf[base + 112];
        ensure!((sec_part as usize) < n_parts, "{}: section {name:?} references part {sec_part} >= {n_parts}", path.display());
        if bytes > 0 {
            ensure!(offset >= HEADER_BYTES as u64, "{}: section {name:?} offset {offset} overlaps header", path.display());
            ensure!(
                offset % SECTION_ALIGN == 0,
                "{}: section {name:?} offset {offset} is not 2 MiB aligned",
                path.display()
            );
        }
        sections.push(SectionEntry { name, offset, bytes, sha256, part: sec_part });
    }

    let mut parts = Vec::with_capacity(parts_count);
    for i in 0..parts_count {
        let base = sec_table_end + i * 40;
        let bytes = u64::from_le_bytes(buf[base..base + 8].try_into()?);
        let mut pid = [0u8; 32];
        pid.copy_from_slice(&buf[base + 8..base + 40]);
        ensure!(pid == pack_id, "{}: part {} pack_id mismatch in part 1 table", path.display(), i + 2);
        parts.push(PartEntry { bytes, pack_id: pid });
    }

    // Validate section bounds against the known part sizes when reading part 1.
    if part == 0 {
        for s in &sections {
            let plen = if s.part == 0 { file_bytes } else { parts[s.part as usize - 1].bytes };
            ensure!(
                s.offset.checked_add(s.bytes).is_some_and(|end| end <= plen),
                "{}: section {:?} ({} + {}) exceeds part {} size {}",
                path.display(),
                s.name,
                s.offset,
                s.bytes,
                s.part + 1,
                plen
            );
        }
    }

    Ok(BasaltHeader { header, sections, parts })
}

/// Total size across all parts of a `.basalt` pack (reads only the 64 KiB header of part 1).
pub fn total_bytes(path: &Path) -> Option<u64> {
    let mut f = File::open(path).ok()?;
    let actual_len = f.metadata().ok()?.len();
    let mut buf = vec![0u8; HEADER_BYTES];
    f.read_exact(&mut buf).ok()?;
    let h = parse_header(&buf, actual_len, path).ok()?;
    if h.header.part != 0 {
        return None;
    }
    let extra: u64 = h.parts.iter().map(|p| p.bytes).sum();
    Some(h.header.file_bytes.saturating_add(extra))
}

/// Repack Basalt MXFP8 (type 46: 132 B per 128 vals `[s0,s1,s2,s3, c0..c127]`) into RustingStrata
/// `GgmlType::MXFP8` (type 141: 4 × 33 B `[s0, c0..c31, s1, c32..c63, ...]`). Lossless bit-exact permutation.
pub fn repack_basalt_mxfp8(src: &[u8]) -> anyhow::Result<Vec<u8>> {
    ensure!(src.len() % 132 == 0, "Basalt MXFP8 byte length {} is not a multiple of 132", src.len());
    let mut dst = vec![0u8; src.len()];
    dst.par_chunks_exact_mut(132).zip(src.par_chunks_exact(132)).for_each(|(d, s)| {
        for g in 0..4 {
            d[g * 33] = s[g];
            d[g * 33 + 1..g * 33 + 33].copy_from_slice(&s[4 + g * 32..4 + (g + 1) * 32]);
        }
    });
    Ok(dst)
}

/// The smallest GGUF type that holds a JSON number.
pub(super) fn json_number(n: &serde_json::Number) -> Option<Value> {
    if let Some(u) = n.as_u64() {
        if u <= u32::MAX as u64 { Some(Value::U32(u as u32)) } else { Some(Value::U64(u)) }
    } else if let Some(i) = n.as_i64() {
        if i >= i32::MIN as i64 && i <= i32::MAX as i64 { Some(Value::I32(i as i32)) } else { Some(Value::I64(i)) }
    } else {
        n.as_f64().map(|f| Value::F32(f as f32))
    }
}

fn json_to_gguf_val(key: &str, v: &serde_json::Value) -> Option<Value> {
    match v {
        serde_json::Value::Bool(b) => Some(Value::Bool(*b)),
        serde_json::Value::Number(n) => json_number(n),
        serde_json::Value::String(s) => {
            // Basalt encodes non-finite float metadata values as JSON strings "inf", "-inf", "nan".
            if !key.starts_with("tokenizer.") && !key.starts_with("general.") {
                match s.as_str() {
                    "inf" | "Infinity" => return Some(Value::F32(f32::INFINITY)),
                    "-inf" | "-Infinity" => return Some(Value::F32(f32::NEG_INFINITY)),
                    "nan" | "NaN" => return Some(Value::F32(f32::NAN)),
                    _ => {}
                }
            }
            Some(Value::Str(s.clone()))
        }
        serde_json::Value::Array(arr) => {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                out.push(json_to_gguf_val(key, item)?);
            }
            Some(Value::Arr(out))
        }
        serde_json::Value::Null | serde_json::Value::Object(_) => None,
    }
}

struct OpenedPart {
    path: PathBuf,
    mmap: Mmap,
}

/// Open a `.basalt` pack (v2 single-file or v3 multi-part) as a `Gguf`.
pub fn open_basalt(path: &Path, moe: MoeOptions, head_only: bool) -> anyhow::Result<Gguf> {
    open_basalt_inner(path, moe, head_only, Only::All)
}

/// Which of a pack's tensors to register.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Only {
    All,
    /// The embedded vision tower (`v.*`).
    Vision,
    /// The Mistral 5 MTP head (`mtp.*` and its routed experts).
    Mtp,
}

/// Open only the MTP head of a Mistral 5 `.basalt` pack, for a target model in another file. Its experts stay mapped;
/// the pack's bytes do not count toward the model's RAM budget and nothing is preloaded.
pub fn open_basalt_mtp_only(path: &Path) -> anyhow::Result<Gguf> {
    let g = open_basalt_inner(path, MoeOptions::default(), false, Only::Mtp)?;
    ensure!(g.has_nemo_mtp(), "{}: no Mistral 5 MTP head in this pack", path.display());
    Ok(g)
}

/// Open only the embedded vision tower (`v.*` tensors + `clip.*` metadata) of a `.basalt` pack,
/// skipping text-model EXL3/MXFP8 unpacking and expert layout registration.
pub fn open_basalt_vision_only(path: &Path) -> anyhow::Result<Gguf> {
    open_basalt_inner(path, MoeOptions::default(), false, Only::Vision)
}

fn open_basalt_inner(path: &Path, moe: MoeOptions, head_only: bool, only: Only) -> anyhow::Result<Gguf> {
    let vision_only = only == Only::Vision;
    let f0 = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let len0 = f0.metadata()?.len();
    let mmap0 = unsafe { Mmap::map(&f0)? };
    let hdr0 = parse_header(&mmap0, len0, path)?;
    ensure!(hdr0.header.part == 0, "{}: not part 1 (this is part {} of {})", path.display(), hdr0.header.part + 1, 1 + hdr0.header.extra_parts);

    let n_parts = 1 + hdr0.header.extra_parts as usize;
    let mut parts: Vec<OpenedPart> = Vec::with_capacity(n_parts);
    parts.push(OpenedPart { path: path.to_path_buf(), mmap: mmap0 });

    // Open and validate any additional parts in a v3 multi-part pack.
    // Even for `head_only`, we only need additional parts if `meta` is stored in a later part;
    // when `!head_only` we always open and verify every part.
    let meta_part = hdr0.sections.iter().find(|s| s.name == "meta").map(|s| s.part as usize).unwrap_or(0);
    let open_parts_until = if head_only { (meta_part + 1).min(n_parts) } else { n_parts };
    for idx in 1..open_parts_until {
        let p = part_path(path, idx)?;
        let f = File::open(&p).with_context(|| format!("open part {} of {n_parts}: {}", idx + 1, p.display()))?;
        let plen = f.metadata()?.len();
        let expected = &hdr0.parts[idx - 1];
        ensure!(plen == expected.bytes, "{}: part {} size mismatch ({plen} != {})", p.display(), idx + 1, expected.bytes);
        let mmap = unsafe { Mmap::map(&f)? };
        let ph = parse_header(&mmap, plen, &p)?;
        ensure!(ph.header.part as usize == idx, "{}: expected part {}, got part {}", p.display(), idx + 1, ph.header.part + 1);
        ensure!(ph.header.pack_id == hdr0.header.pack_id, "{}: part {} pack_id does not match part 1", p.display(), idx + 1);
        parts.push(OpenedPart { path: p, mmap });
    }

    let sec_map: BTreeMap<&str, &SectionEntry> = hdr0.sections.iter().map(|s| (s.name.as_str(), s)).collect();
    let section_bytes = |name: &str| -> Option<&[u8]> {
        let s = sec_map.get(name)?;
        let p = parts.get(s.part as usize)?;
        let start = s.offset as usize;
        let end = start.checked_add(s.bytes as usize)?;
        p.mmap.get(start..end)
    };

    let meta_raw = section_bytes("meta").with_context(|| format!("{}: missing 'meta' section", path.display()))?;
    let meta_json: serde_json::Value = serde_json::from_slice(meta_raw)
        .with_context(|| format!("{}: invalid JSON in 'meta' section", path.display()))?;

    let mut meta: BTreeMap<String, Value> = BTreeMap::new();
    if let Some(kv) = meta_json.get("gguf_kv").and_then(|v| v.as_object()) {
        for (k, v) in kv {
            if let Some(gv) = json_to_gguf_val(k, v) {
                meta.insert(k.clone(), gv);
            }
        }
    }
    // Fallbacks if top-level `meta` carries `arch` / `name` outside `gguf_kv`.
    if !meta.contains_key("general.architecture")
        && let Some(arch) = meta_json.get("arch").and_then(|v| v.as_str())
    {
        meta.insert("general.architecture".into(), Value::Str(arch.to_string()));
    }
    if !meta.contains_key("general.name")
        && let Some(name) = meta_json.get("name").or_else(|| meta_json.get("model_name")).and_then(|v| v.as_str())
    {
        meta.insert("general.name".into(), Value::Str(name.to_string()));
    }
    // Embedded chat template section.
    if !meta.contains_key("tokenizer.chat_template")
        && let Some(tpl) = section_bytes("tokenizer/chat_template.jinja")
        && let Ok(s) = std::str::from_utf8(tpl)
    {
        meta.insert("tokenizer.chat_template".into(), Value::Str(s.to_string()));
    }
    // Embedded HuggingFace tokenizer.json.
    let hf_tokenizer_json = if !head_only {
        section_bytes("tokenizer/tokenizer.json").map(|b| b.to_vec())
    } else {
        None
    };

    // Populate `tokenizer.ggml.tokens` / `merges` / `token_type` from `tokenizer/*` sections if stripped from `gguf_kv`.
    if !head_only && !meta.contains_key("tokenizer.ggml.tokens") {
        load_split_tokenizer_sections(&mut meta, &section_bytes)?;
    }

    // Embedded sidecars (zero-copy file + offset + length).
    let embedded_mmproj = sec_map.get("vision/mmproj").and_then(|s| {
        let p = part_path(path, s.part as usize).ok()?;
        (s.bytes > 0).then_some((p, s.offset, s.bytes))
    });
    let embedded_drafter = sec_map
        .get("dspark/gguf")
        .or_else(|| sec_map.get("dflash2"))
        .and_then(|s| {
            let p = part_path(path, s.part as usize).ok()?;
            (s.bytes > 0).then_some((p, s.offset, s.bytes))
        });

    let mut tensors: BTreeMap<String, TensorInfo> = BTreeMap::new();
    let mut owned_bufs: Vec<(Vec<u8>, PathBuf)> = Vec::new();
    let base_file_count = parts.len();

    // 1. Register tensors listed in `meta["tensors"]`.
    let mut exl3_dense_count = 0usize;
    // The adapter cuts these out of one matrix by rows, which a Hadamard band does not allow.
    let sliced = ["gdp_in", "gdp_ab", "attn_qkv", "idx_kw"];
    let native_exl3 = |name: &str, dims: &[u64]| {
        moe.exl3_dense
            && meta.get("general.architecture").and_then(Value::as_str) == Some("mistral5")
            && (name == "output" || name.starts_with("blk."))
            && !sliced.iter().any(|s| name.ends_with(s))
            && dims.len() == 2
    };
    if let Some(tmap) = meta_json.get("tensors").and_then(|v| v.as_object()) {
        for (name, val) in tmap {
            if (vision_only && !name.starts_with("v.")) || (only == Only::Mtp && !name.starts_with("mtp.")) {
                continue;
            }
            let obj = val.as_object().with_context(|| format!("basalt tensor {name}: not an object"))?;
            let raw_ty = obj.get("type_id").and_then(|v| v.as_u64()).with_context(|| format!("basalt tensor {name}: missing type_id"))? as u32;
            let dims: Vec<u64> = obj
                .get("shape")
                .and_then(|v| v.as_array())
                .with_context(|| format!("basalt tensor {name}: missing shape"))?
                .iter()
                .map(|d| d.as_u64().with_context(|| format!("basalt tensor {name}: bad shape dim")))
                .collect::<anyhow::Result<Vec<_>>>()?;
            let rel_off = obj.get("offset").and_then(|v| v.as_u64()).with_context(|| format!("basalt tensor {name}: missing offset"))?;
            let byte_len = obj.get("bytes").and_then(|v| v.as_u64()).with_context(|| format!("basalt tensor {name}: missing bytes"))?;
            let sec_name = obj.get("section").and_then(|v| v.as_str()).unwrap_or("gguf");
            let sec = sec_map
                .get(sec_name)
                .with_context(|| format!("{}: tensor {name} references missing section {sec_name:?}", path.display()))?;
            ensure!(
                rel_off.checked_add(byte_len).is_some_and(|e| e <= sec.bytes),
                "{}: tensor {name} ({rel_off} + {byte_len}) exceeds section {sec_name:?} ({})",
                path.display(),
                sec.bytes
            );

            if raw_ty == BASALT_TYPE_MXFP8 {
                if head_only {
                    tensors.insert(name.clone(), TensorInfo {
                        name: name.clone(),
                        dims,
                        ty: GGML_TYPE_MXFP8,
                        offset: 0,
                        file: 0,
                        expert_stride: 0,
                        nvfp4_scale_off: None,
                    });
                } else {
                    let abs = (sec.offset + rel_off) as usize;
                    let src = parts[sec.part as usize]
                        .mmap
                        .get(abs..abs + byte_len as usize)
                        .with_context(|| format!("{}: MXFP8 tensor {name} out of bounds", path.display()))?;
                    let repacked = repack_basalt_mxfp8(src)
                        .with_context(|| format!("repack Basalt MXFP8 tensor {name}"))?;
                    let file_idx = base_file_count + owned_bufs.len();
                    owned_bufs.push((repacked, path.to_path_buf()));
                    tensors.insert(name.clone(), TensorInfo {
                        name: name.clone(),
                        dims,
                        ty: GGML_TYPE_MXFP8,
                        offset: 0,
                        file: file_idx,
                        expert_stride: 0,
                        nvfp4_scale_off: None,
                    });
                }
            } else if crate::quant::exl3::k2_from_type_id(raw_ty).is_some() && native_exl3(name, &dims) {
                tensors.insert(name.clone(), TensorInfo {
                    name: name.clone(),
                    dims,
                    ty: GGML_TYPE_EXL3,
                    offset: if head_only { 0 } else { sec.offset + rel_off },
                    file: if head_only { 0 } else { sec.part as usize },
                    expert_stride: byte_len as usize,
                    nvfp4_scale_off: None,
                });
            } else if let Some(k2) = crate::quant::exl3::k2_from_type_id(raw_ty) {
                if head_only {
                    tensors.insert(name.clone(), TensorInfo {
                        name: name.clone(),
                        dims,
                        ty: GGML_TYPE_Q8_0,
                        offset: 0,
                        file: 0,
                        expert_stride: 0,
                        nvfp4_scale_off: None,
                    });
                } else {
                    ensure!(dims.len() >= 2, "EXL3 dense tensor {name}: expected 2-D shape, got {dims:?}");
                    let cols = dims[0] as usize;
                    let rows: usize = dims[1..].iter().map(|&d| d as usize).product();
                    let abs = (sec.offset + rel_off) as usize;
                    let src = parts[sec.part as usize]
                        .mmap
                        .get(abs..abs + byte_len as usize)
                        .with_context(|| format!("{}: EXL3 tensor {name} out of bounds", path.display()))?;
                    let unpacked = crate::quant::exl3::unpack_dense_to_q8_0(src, k2, cols, rows)
                        .with_context(|| format!("unpack EXL3_K{k2} tensor {name} ({rows}x{cols})"))?;
                    let file_idx = base_file_count + owned_bufs.len();
                    owned_bufs.push((unpacked, path.to_path_buf()));
                    exl3_dense_count += 1;
                    tensors.insert(name.clone(), TensorInfo {
                        name: name.clone(),
                        dims,
                        ty: GGML_TYPE_Q8_0,
                        offset: 0,
                        file: file_idx,
                        expert_stride: 0,
                        nvfp4_scale_off: None,
                    });
                }
            } else {
                let file_idx = if head_only { 0 } else { sec.part as usize };
                let abs_off = if head_only { 0 } else { sec.offset + rel_off };
                tensors.insert(name.clone(), TensorInfo {
                    name: name.clone(),
                    dims,
                    ty: raw_ty,
                    offset: abs_off,
                    file: file_idx,
                    expert_stride: 0,
                    nvfp4_scale_off: None,
                });
            }
        }
    }
    if exl3_dense_count > 0 {
        crate::say!("basalt: unpacked {exl3_dense_count} native EXL3 dense projections to Q8_0");
    }

    // 2. Register dense-only tensors from `dense.index` + `dense` section.
    if only == Only::All
        && let (Some(dense_sec), Some(idx_bytes)) = (sec_map.get("dense"), section_bytes("dense.index"))
    {
        parse_dense_index(idx_bytes, dense_sec, head_only, &mut tensors)?;
    }

    // 3. Parse `experts.layout` (if present).
    let expert_layout = if !vision_only
        && let (Some(exp_sec), Some(lay_bytes)) = (sec_map.get("experts"), section_bytes("experts.layout"))
    {
        Some((exp_sec, parse_experts_layout(lay_bytes)?))
    } else {
        None
    };

    let mut exl3_tables: Vec<(String, Vec<crate::quant::exl3::Exl3ExpertSlot>)> = Vec::new();
    let mut exl3_groups: BTreeMap<String, [u32; 2]> = BTreeMap::new();
    let is_mistral5 = meta.get("general.architecture").and_then(Value::as_str) == Some("mistral5");
    if is_mistral5 {
        adapt_mistral5_to_nemochonk(
            &mut meta,
            &mut tensors,
            &parts,
            &mut owned_bufs,
            base_file_count,
            expert_layout.as_ref().map(|(s, l)| (**s, l)),
            &mut exl3_tables,
            &mut exl3_groups,
            head_only,
            only,
            path,
        )?;
    } else if let Some((exp_sec, lay)) = expert_layout {
        register_standard_experts(&meta, exp_sec, &lay, head_only, &mut tensors, &mut exl3_tables)?;
    }

    // Build backing storage vector.
    let counted = !head_only && only == Only::All;
    if counted {
        crate::files::weights::ram_budget();
        #[cfg(target_os = "linux")]
        crate::files::weights::warn_compressed_fs(path);
    }
    let total_part_bytes: usize = parts.iter().map(|op| op.mmap.len()).sum();
    let use_arena = counted && moe.arena && crate::files::gguf::arena_fits_total(total_part_bytes);
    let mut backings: Vec<(Backing, usize)> = Vec::with_capacity(parts.len() + owned_bufs.len());
    for op in parts {
        let len = op.mmap.len();
        if counted {
            crate::files::weights::register_mapping(len);
        }
        if use_arena {
            let p = op.path;
            drop(op.mmap);
            let anon = crate::files::gguf::read_anon_path(&p, len)?;
            backings.push((Backing::Anon { mmap: anon, path: p, counted }, 0));
        } else {
            backings.push((Backing::File { mmap: op.mmap, path: op.path, counted }, 0));
        }
    }
    for (data, p) in owned_bufs {
        backings.push((Backing::Owned { data, path: p }, 0));
    }

    let mut g = Gguf::from_foreign(moe, meta, tensors, backings, hf_tokenizer_json, embedded_mmproj, embedded_drafter);
    g.register_exl3_experts(exl3_tables);
    if !head_only { g.register_exl3_dense(&exl3_groups)?; }
    if counted {
        g.finish_open_preloads(path);
    }
    Ok(g)
}

fn load_split_tokenizer_sections<'a>(
    meta: &mut BTreeMap<String, Value>,
    section_bytes: &impl Fn(&str) -> Option<&'a [u8]>,
) -> anyhow::Result<()> {
    if let Some(vb) = section_bytes("tokenizer/vocab.json") {
        let v: serde_json::Value = serde_json::from_slice(vb).context("parse tokenizer/vocab.json")?;
        let tokens: Vec<Value> = if let Some(arr) = v.as_array() {
            arr.iter().map(|x| Value::Str(x.as_str().unwrap_or_default().to_string())).collect()
        } else if let Some(obj) = v.as_object() {
            let max_id = obj.values().filter_map(|x| x.as_u64()).max().unwrap_or(0) as usize;
            let mut out = vec![String::new(); max_id + 1];
            for (tok, idv) in obj {
                if let Some(id) = idv.as_u64() {
                    out[id as usize] = tok.clone();
                }
            }
            out.into_iter().map(Value::Str).collect()
        } else {
            Vec::new()
        };
        if !tokens.is_empty() {
            meta.insert("tokenizer.ggml.tokens".into(), Value::Arr(tokens));
        }
    }
    if !meta.contains_key("tokenizer.ggml.merges")
        && let Some(mb) = section_bytes("tokenizer/merges.txt")
        && let Ok(s) = std::str::from_utf8(mb)
    {
        let merges: Vec<Value> = s
            .lines()
            .filter(|l| !l.is_empty() && !l.starts_with("#version:"))
            .map(|l| Value::Str(l.to_string()))
            .collect();
        if !merges.is_empty() {
            meta.insert("tokenizer.ggml.merges".into(), Value::Arr(merges));
        }
    }
    if !meta.contains_key("tokenizer.ggml.token_type")
        && let Some(tb) = section_bytes("tokenizer/token_type.json")
        && let Ok(arr) = serde_json::from_slice::<Vec<i64>>(tb)
    {
        meta.insert(
            "tokenizer.ggml.token_type".into(),
            Value::Arr(arr.into_iter().map(|x| Value::I32(x as i32)).collect()),
        );
    }
    Ok(())
}

/// Parse Basalt `dense.index` v3 (`name ... kind(r[2]) off(r[3]) len(r[4]) ... ne0(r[7]) ne1(r[8]) ...`).
fn parse_dense_index(
    raw: &[u8],
    dense_sec: &SectionEntry,
    head_only: bool,
    tensors: &mut BTreeMap<String, TensorInfo>,
) -> anyhow::Result<()> {
    let text = std::str::from_utf8(raw).context("dense.index is not UTF-8")?;
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() < 8 {
            continue;
        }
        let name = cols[0];
        if tensors.contains_key(name) {
            continue;
        }
        let kind: u32 = cols[2].parse().with_context(|| format!("dense.index {name}: bad kind"))?;
        let off: u64 = cols[3].parse().with_context(|| format!("dense.index {name}: bad offset"))?;
        let len: u64 = cols[4].parse().with_context(|| format!("dense.index {name}: bad len"))?;
        if len == 0 {
            continue;
        }
        let ty = match kind {
            2 => GGML_TYPE_F32,
            4 => GGML_TYPE_BF16,
            5 => GGML_TYPE_F16,
            _ => bail!("dense.index {name}: unsupported dense kind {kind}"),
        };
        let dims: Vec<u64> = cols[7..]
            .iter()
            .map(|d| d.parse::<u64>().with_context(|| format!("dense.index {name}: bad dim {d}")))
            .collect::<anyhow::Result<Vec<_>>>()?;
        ensure!(
            off.checked_add(len).is_some_and(|e| e <= dense_sec.bytes),
            "dense.index {name}: range ({off} + {len}) exceeds dense section ({})",
            dense_sec.bytes
        );
        tensors.insert(name.to_string(), TensorInfo {
            name: name.to_string(),
            dims,
            ty,
            offset: if head_only { 0 } else { dense_sec.offset + off },
            file: if head_only { 0 } else { dense_sec.part as usize },
            expert_stride: 0,
            nvfp4_scale_off: None,
        });
    }
    Ok(())
}

#[derive(Clone, Debug)]
struct ExpertEntryLayout {
    expert_id: usize,
    gu_type: u32,
    d_type: u32,
    up_type: u32,
    blob_bytes: usize,
}

#[derive(Clone, Debug)]
struct ExpertLayerLayout {
    layer: usize,
    gu_type: u32,
    up_type: u32,
    d_type: u32,
    offset: u64,
    blob_bytes: usize,
    /// Present in Basalt `v8` mixed-width layers (`e layer expert_id gu_type d_type up_type blob_bytes`).
    per_expert: Vec<ExpertEntryLayout>,
}

impl ExpertLayerLayout {
    fn is_exl3(&self) -> bool {
        crate::quant::exl3::k2_from_type_id(self.gu_type).is_some()
            || crate::quant::exl3::k2_from_type_id(self.d_type).is_some()
            || crate::quant::exl3::k2_from_type_id(self.up_type).is_some()
            || self.per_expert.iter().any(|e| {
                crate::quant::exl3::k2_from_type_id(e.gu_type).is_some()
                    || crate::quant::exl3::k2_from_type_id(e.d_type).is_some()
                    || crate::quant::exl3::k2_from_type_id(e.up_type).is_some()
            })
    }
}

#[derive(Clone, Debug)]
struct ExpertsLayout {
    n_expert: Option<usize>,
    two_role: bool,
    layers: Vec<ExpertLayerLayout>,
}

fn parse_experts_layout(raw: &[u8]) -> anyhow::Result<ExpertsLayout> {
    let text = std::str::from_utf8(raw).context("experts.layout is not UTF-8")?;
    let mut n_expert = None;
    let mut two_role = false;
    let mut layers: Vec<ExpertLayerLayout> = Vec::new();
    let mut layer_pos: BTreeMap<usize, usize> = BTreeMap::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('#') {
            if line.contains("no gate") || line.contains("[up | down]") || line.contains("gateless") {
                two_role = true;
            }
            if let Some(pos) = line.find("n_expert ") {
                let rest = &line[pos + "n_expert ".len()..];
                let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
                if let Ok(n) = digits.parse::<usize>() {
                    n_expert = Some(n);
                }
            }
            continue;
        }
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols[0] == "e" {
            // Basalt v8 mixed-width per-expert line: `e layer expert_id gu_type d_type up_type blob_bytes`
            ensure!(cols.len() == 7, "experts.layout v8: unexpected expert line {line:?}");
            let layer: usize = cols[1].parse().context("experts.layout v8 layer")?;
            let expert_id: usize = cols[2].parse().context("experts.layout v8 expert_id")?;
            let gu_type: u32 = cols[3].parse().context("experts.layout v8 gu_type")?;
            let d_type: u32 = cols[4].parse().context("experts.layout v8 d_type")?;
            let up_type: u32 = cols[5].parse().context("experts.layout v8 up_type")?;
            let blob_bytes: usize = cols[6].parse().context("experts.layout v8 blob_bytes")?;
            let idx = *layer_pos
                .get(&layer)
                .with_context(|| format!("experts.layout v8: expert line for unknown layer {layer}"))?;
            layers[idx].per_expert.push(ExpertEntryLayout { expert_id, gu_type, d_type, up_type, blob_bytes });
            continue;
        }
        ensure!(cols.len() == 5 || cols.len() == 6, "experts.layout: unexpected line {line:?}");
        let layer: usize = cols[0].parse().context("experts.layout layer")?;
        let gu_type: u32 = cols[1].parse().context("experts.layout gu_type")?;
        let d_type: u32 = cols[2].parse().context("experts.layout d_type")?;
        let offset: u64 = cols[3].parse().context("experts.layout offset")?;
        let blob_bytes: usize = cols[4].parse().context("experts.layout blob_bytes")?;
        let up_type: u32 = if cols.len() == 6 { cols[5].parse().context("experts.layout up_type")? } else { gu_type };
        layer_pos.insert(layer, layers.len());
        layers.push(ExpertLayerLayout { layer, gu_type, up_type, d_type, offset, blob_bytes, per_expert: Vec::new() });
    }
    Ok(ExpertsLayout { n_expert, two_role, layers })
}

/// Build zero-copy `Exl3ExpertSlot` tables for one Basalt `v8` EXL3 MoE layer (either 2-role gateless
/// `[up | down | suh_u svh_u suh_d svh_d]` or 3-role `[gate | up | down | suh_g svh_g suh_u svh_u suh_d svh_d]`).
#[allow(clippy::too_many_arguments)]
fn register_exl3_expert_layer(
    l: &ExpertLayerLayout,
    exp_sec: &SectionEntry,
    dst_layer: usize,
    n_in: usize,
    n_ff: usize,
    n_expert: usize,
    two_role: bool,
    head_only: bool,
    tensors: &mut BTreeMap<String, TensorInfo>,
    exl3_tables: &mut Vec<(String, Vec<crate::quant::exl3::Exl3ExpertSlot>)>,
) -> anyhow::Result<()> {
    let entries: Vec<(u32, u32, u32, usize)> = if !l.per_expert.is_empty() {
        ensure!(
            l.per_expert.len() == n_expert,
            "experts.layout v8 layer {}: {} expert lines != n_expert {n_expert}",
            l.layer,
            l.per_expert.len()
        );
        let mut by_id = vec![(0u32, 0u32, 0u32, 0usize); n_expert];
        for e in &l.per_expert {
            ensure!(e.expert_id < n_expert, "experts.layout v8 layer {}: expert_id {} >= {n_expert}", l.layer, e.expert_id);
            by_id[e.expert_id] = (e.gu_type, e.up_type, e.d_type, e.blob_bytes);
        }
        by_id
    } else {
        vec![(l.gu_type, l.up_type, l.d_type, l.blob_bytes); n_expert]
    };

    let mut gate_slots = Vec::with_capacity(if two_role { 0 } else { n_expert });
    let mut up_slots = Vec::with_capacity(n_expert);
    let mut down_slots = Vec::with_capacity(n_expert);
    let mut cum_off = 0usize;
    let mut first_gate_tr = 0usize;
    let mut first_up_tr = 0usize;

    for (e, &(gu_ty, up_ty, d_ty, bbytes)) in entries.iter().enumerate() {
        let k2_u = crate::quant::exl3::k2_from_type_id(up_ty)
            .with_context(|| format!("experts.layout v8 layer {} expert {e}: invalid EXL3 up_type {up_ty}", l.layer))?;
        let k2_d = crate::quant::exl3::k2_from_type_id(d_ty)
            .with_context(|| format!("experts.layout v8 layer {} expert {e}: invalid EXL3 d_type {d_ty}", l.layer))?;
        let up_tr = crate::quant::exl3::trellis_bytes(n_in, n_ff, k2_u);
        let dn_tr = crate::quant::exl3::trellis_bytes(n_ff, n_in, k2_d);

        if two_role {
            let need = up_tr + dn_tr + 4 * (n_in + n_ff);
            ensure!(
                bbytes >= need,
                "experts.layout v8 layer {} expert {e}: blob_bytes {bbytes} < EXL3 2-role need {need}",
                l.layer
            );
            if e == 0 {
                first_up_tr = up_tr;
            }
            let suh_u = up_tr + dn_tr;
            let svh_u = suh_u + 2 * n_in;
            let suh_d = svh_u + 2 * n_ff;
            let svh_d = suh_d + 2 * n_ff;
            up_slots.push(crate::quant::exl3::Exl3ExpertSlot {
                slice_start: cum_off,
                slice_end: cum_off + svh_u + 2 * n_ff,
                spec: crate::quant::exl3::Exl3Slice {
                    k2: k2_u,
                    trellis_off: 0,
                    trellis_len: up_tr,
                    suh_off: suh_u,
                    svh_off: svh_u,
                    groups: [1, 1],
                },
            });
            // `down`'s layer base is shifted by `first_up_tr` so its `(base_ptr, len)` is disjoint from `up`'s!
            let d_base = (cum_off + up_tr) - first_up_tr;
            down_slots.push(crate::quant::exl3::Exl3ExpertSlot {
                slice_start: d_base,
                slice_end: d_base + (svh_d + 2 * n_in - up_tr),
                spec: crate::quant::exl3::Exl3Slice {
                    k2: k2_d,
                    trellis_off: 0,
                    trellis_len: dn_tr,
                    suh_off: suh_d - up_tr,
                    svh_off: svh_d - up_tr,
                    groups: [1, 1],
                },
            });
        } else {
            let k2_g = crate::quant::exl3::k2_from_type_id(gu_ty)
                .with_context(|| format!("experts.layout v8 layer {} expert {e}: invalid EXL3 gu_type {gu_ty}", l.layer))?;
            let g_tr = crate::quant::exl3::trellis_bytes(n_in, n_ff, k2_g);
            let need = g_tr + up_tr + dn_tr + 6 * (n_in + n_ff);
            ensure!(
                bbytes >= need,
                "experts.layout v8 layer {} expert {e}: blob_bytes {bbytes} < EXL3 3-role need {need}",
                l.layer
            );
            if e == 0 {
                first_gate_tr = g_tr;
                first_up_tr = g_tr + up_tr;
            }
            let tr_end = g_tr + up_tr + dn_tr;
            let suh_g = tr_end;
            let svh_g = suh_g + 2 * n_in;
            let suh_u = svh_g + 2 * n_ff;
            let svh_u = suh_u + 2 * n_in;
            let suh_d = svh_u + 2 * n_ff;
            let svh_d = suh_d + 2 * n_ff;
            gate_slots.push(crate::quant::exl3::Exl3ExpertSlot {
                slice_start: cum_off,
                slice_end: cum_off + svh_g + 2 * n_ff,
                spec: crate::quant::exl3::Exl3Slice {
                    k2: k2_g,
                    trellis_off: 0,
                    trellis_len: g_tr,
                    suh_off: suh_g,
                    svh_off: svh_g,
                    groups: [1, 1],
                },
            });
            let u_base = (cum_off + g_tr) - first_gate_tr;
            up_slots.push(crate::quant::exl3::Exl3ExpertSlot {
                slice_start: u_base,
                slice_end: u_base + (svh_u + 2 * n_ff - g_tr),
                spec: crate::quant::exl3::Exl3Slice {
                    k2: k2_u,
                    trellis_off: 0,
                    trellis_len: up_tr,
                    suh_off: suh_u - g_tr,
                    svh_off: svh_u - g_tr,
                    groups: [1, 1],
                },
            });
            let d_base = (cum_off + g_tr + up_tr) - first_up_tr;
            down_slots.push(crate::quant::exl3::Exl3ExpertSlot {
                slice_start: d_base,
                slice_end: d_base + (svh_d + 2 * n_in - g_tr - up_tr),
                spec: crate::quant::exl3::Exl3Slice {
                    k2: k2_d,
                    trellis_off: 0,
                    trellis_len: dn_tr,
                    suh_off: suh_d - g_tr - up_tr,
                    svh_off: svh_d - g_tr - up_tr,
                    groups: [1, 1],
                },
            });
        }
        cum_off += bbytes;
    }

    ensure!(
        l.offset.checked_add(cum_off as u64).is_some_and(|e| e <= exp_sec.bytes),
        "experts.layout v8 layer {}: exceeds experts section ({} + {cum_off} > {})",
        l.layer,
        l.offset,
        exp_sec.bytes
    );

    let file = if head_only { 0 } else { exp_sec.part as usize };
    let base_off = if head_only { 0 } else { exp_sec.offset + l.offset };

    if !two_role {
        let gname = format!("blk.{dst_layer}.ffn_gate_exps.weight");
        tensors.insert(gname.clone(), TensorInfo {
            name: gname.clone(),
            dims: vec![n_in as u64, n_ff as u64, n_expert as u64],
            ty: GGML_TYPE_EXL3,
            offset: base_off,
            file,
            expert_stride: cum_off,
            nvfp4_scale_off: None,
        });
        if !head_only {
            exl3_tables.push((gname, gate_slots));
        }
    }

    let u_shift = if two_role { 0 } else { first_gate_tr };
    let uname = format!("blk.{dst_layer}.ffn_up_exps.weight");
    tensors.insert(uname.clone(), TensorInfo {
        name: uname.clone(),
        dims: vec![n_in as u64, n_ff as u64, n_expert as u64],
        ty: GGML_TYPE_EXL3,
        offset: if head_only { 0 } else { base_off + u_shift as u64 },
        file,
        expert_stride: cum_off - u_shift,
        nvfp4_scale_off: None,
    });
    if !head_only {
        exl3_tables.push((uname, up_slots));
    }

    let d_shift = first_up_tr;
    let dname = format!("blk.{dst_layer}.ffn_down_exps.weight");
    tensors.insert(dname.clone(), TensorInfo {
        name: dname.clone(),
        dims: vec![n_ff as u64, n_in as u64, n_expert as u64],
        ty: GGML_TYPE_EXL3,
        offset: if head_only { 0 } else { base_off + d_shift as u64 },
        file,
        expert_stride: cum_off - d_shift,
        nvfp4_scale_off: None,
    });
    if !head_only {
        exl3_tables.push((dname, down_slots));
    }

    Ok(())
}

fn register_standard_experts(
    meta: &BTreeMap<String, Value>,
    exp_sec: &SectionEntry,
    lay: &ExpertsLayout,
    head_only: bool,
    tensors: &mut BTreeMap<String, TensorInfo>,
    exl3_tables: &mut Vec<(String, Vec<crate::quant::exl3::Exl3ExpertSlot>)>,
) -> anyhow::Result<()> {
    if lay.layers.is_empty() {
        return Ok(());
    }
    let arch = meta.get("general.architecture").and_then(Value::as_str).unwrap_or("");
    let get_u = |suffix: &str| -> Option<usize> {
        meta.get(&format!("{arch}.{suffix}")).and_then(Value::as_u64).map(|v| v as usize)
    };
    let n_expert = lay
        .n_expert
        .or_else(|| get_u("expert_count"))
        .context("experts.layout: cannot determine expert_count")?;
    let n_embd = get_u("moe_latent_size")
        .or_else(|| get_u("expert_latent_length"))
        .or_else(|| get_u("embedding_length"))
        .context("experts.layout: missing embedding_length")?;
    let ff_exp_val = meta
        .get(&format!("{arch}.expert_feed_forward_length"))
        .context("experts.layout: missing expert_feed_forward_length")?;
    let ff_exp_for = |il: usize| -> anyhow::Result<usize> {
        if let Some(v) = ff_exp_val.as_u64() {
            return Ok(v as usize);
        }
        if let Some(arr) = ff_exp_val.as_arr() {
            if let Some(v) = arr.get(il).and_then(Value::as_u64).filter(|&x| x > 0) {
                return Ok(v as usize);
            }
            if let Some(v) = arr.iter().filter_map(Value::as_u64).find(|&x| x > 0) {
                return Ok(v as usize);
            }
        }
        bail!("experts.layout: bad expert_feed_forward_length for layer {il}");
    };

    for l in &lay.layers {
        let n_ff_exp = ff_exp_for(l.layer)?;
        if l.is_exl3() {
            register_exl3_expert_layer(l, exp_sec, l.layer, n_embd, n_ff_exp, n_expert, lay.two_role, head_only, tensors, exl3_tables)?;
            continue;
        }
        let gu_ty = GgmlType::from_u32(l.gu_type).with_context(|| format!("experts.layout layer {} gu_type {}", l.layer, l.gu_type))?;
        let up_ty = GgmlType::from_u32(l.up_type).with_context(|| format!("experts.layout layer {} up_type {}", l.layer, l.up_type))?;
        let d_ty = GgmlType::from_u32(l.d_type).with_context(|| format!("experts.layout layer {} d_type {}", l.layer, l.d_type))?;

        let gate_bytes = if lay.two_role { 0 } else { gu_ty.row_bytes(n_embd as u64) * n_ff_exp };
        let up_bytes = up_ty.row_bytes(n_embd as u64) * n_ff_exp;
        let down_bytes = d_ty.row_bytes(n_ff_exp as u64) * n_embd;
        let body_sum = gate_bytes + up_bytes + down_bytes;
        ensure!(
            l.blob_bytes >= body_sum,
            "experts.layout layer {}: blob_bytes {} < expected matrix bytes {body_sum}",
            l.layer,
            l.blob_bytes
        );
        let layer_span = (l.blob_bytes as u64).checked_mul(n_expert as u64).context("expert layer span overflow")?;
        ensure!(
            l.offset.checked_add(layer_span).is_some_and(|e| e <= exp_sec.bytes),
            "experts.layout layer {}: exceeds experts section ({} + {layer_span} > {})",
            l.layer,
            l.offset,
            exp_sec.bytes
        );

        let has_nvfp4_tail = !lay.two_role
            && l.blob_bytes >= body_sum + 16
            && (l.gu_type == GGML_TYPE_NVFP4 || l.up_type == GGML_TYPE_NVFP4 || l.d_type == GGML_TYPE_NVFP4);
        let s_gate = (has_nvfp4_tail && l.gu_type == GGML_TYPE_NVFP4).then_some(l.blob_bytes - 16);
        let s_up = (has_nvfp4_tail && l.up_type == GGML_TYPE_NVFP4).then_some(l.blob_bytes - 12 - gate_bytes);
        let s_down = (has_nvfp4_tail && l.d_type == GGML_TYPE_NVFP4).then_some(l.blob_bytes - 8 - gate_bytes - up_bytes);

        let base_off = if head_only { 0 } else { exp_sec.offset + l.offset };
        let file = if head_only { 0 } else { exp_sec.part as usize };
        let il = l.layer;

        if !lay.two_role {
            let gname = format!("blk.{il}.ffn_gate_exps.weight");
            tensors.entry(gname.clone()).or_insert(TensorInfo {
                name: gname,
                dims: vec![n_embd as u64, n_ff_exp as u64, n_expert as u64],
                ty: l.gu_type,
                offset: base_off,
                file,
                expert_stride: l.blob_bytes,
                nvfp4_scale_off: s_gate,
            });
        }
        let uname = format!("blk.{il}.ffn_up_exps.weight");
        tensors.entry(uname.clone()).or_insert(TensorInfo {
            name: uname,
            dims: vec![n_embd as u64, n_ff_exp as u64, n_expert as u64],
            ty: l.up_type,
            offset: if head_only { 0 } else { base_off + gate_bytes as u64 },
            file,
            expert_stride: l.blob_bytes,
            nvfp4_scale_off: s_up,
        });
        let dname = format!("blk.{il}.ffn_down_exps.weight");
        tensors.entry(dname.clone()).or_insert(TensorInfo {
            name: dname,
            dims: vec![n_ff_exp as u64, n_embd as u64, n_expert as u64],
            ty: l.d_type,
            offset: if head_only { 0 } else { base_off + (gate_bytes + up_bytes) as u64 },
            file,
            expert_stride: l.blob_bytes,
            nvfp4_scale_off: s_down,
        });
    }
    Ok(())
}

/// Read raw bytes of an already-registered tensor during load-time adaptation.
fn read_tensor_bytes<'a>(
    t: &TensorInfo,
    parts: &'a [OpenedPart],
    owned: &'a [(Vec<u8>, PathBuf)],
    base_file_count: usize,
) -> anyhow::Result<&'a [u8]> {
    let ty = GgmlType::from_u32(t.ty)?;
    let n = ty.row_bytes(t.dims[0]) * t.dims[1..].iter().product::<u64>() as usize;
    let o = t.offset as usize;
    let slice: &[u8] = if t.file < base_file_count {
        &parts[t.file].mmap
    } else {
        &owned[t.file - base_file_count].0
    };
    slice.get(o..o + n).with_context(|| format!("tensor {} out of bounds", t.name))
}

fn read_f32_vec(
    t: &TensorInfo,
    parts: &[OpenedPart],
    owned: &[(Vec<u8>, PathBuf)],
    base_file_count: usize,
) -> anyhow::Result<Vec<f32>> {
    let raw = read_tensor_bytes(t, parts, owned, base_file_count)?;
    ensure!(t.ty == GGML_TYPE_F32 && raw.len() % 4 == 0, "expected F32 tensor {}", t.name);
    Ok(raw.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect())
}

fn push_owned_f32(
    tensors: &mut BTreeMap<String, TensorInfo>,
    owned: &mut Vec<(Vec<u8>, PathBuf)>,
    base_file_count: usize,
    path: &Path,
    name: String,
    dims: Vec<u64>,
    vals: &[f32],
    head_only: bool,
) {
    let (file, offset) = if head_only {
        (0, 0)
    } else {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let idx = base_file_count + owned.len();
        owned.push((bytes, path.to_path_buf()));
        (idx, 0)
    };
    tensors.insert(name.clone(), TensorInfo {
        name,
        dims,
        ty: GGML_TYPE_F32,
        offset,
        file,
        expert_stride: 0,
        nvfp4_scale_off: None,
    });
}

/// Permute row groups from `(H, G, inner)` to `(G, H, inner)` (for NemoChonk GDP `k`, `v`, `beta`, `conv`).
fn permute_hg_to_gh(src: &[u8], h: usize, g: usize, inner_bytes: usize) -> Vec<u8> {
    let mut dst = vec![0u8; h * g * inner_bytes];
    for hi in 0..h {
        for gi in 0..g {
            let s = (hi * g + gi) * inner_bytes;
            let d = (gi * h + hi) * inner_bytes;
            dst[d..d + inner_bytes].copy_from_slice(&src[s..s + inner_bytes]);
        }
    }
    dst
}

/// Adapt Basalt's `mistral5` metadata and tensors to RustingStrata's `nemochonk` representation.
#[allow(clippy::too_many_arguments)]
fn adapt_mistral5_to_nemochonk(
    meta: &mut BTreeMap<String, Value>,
    tensors: &mut BTreeMap<String, TensorInfo>,
    parts: &[OpenedPart],
    owned: &mut Vec<(Vec<u8>, PathBuf)>,
    base_file_count: usize,
    expert_layout: Option<(&SectionEntry, &ExpertsLayout)>,
    exl3_tables: &mut Vec<(String, Vec<crate::quant::exl3::Exl3ExpertSlot>)>,
    exl3_groups: &mut BTreeMap<String, [u32; 2]>,
    head_only: bool,
    only: Only,
    path: &Path,
) -> anyhow::Result<()> {
    let get_u = |m: &BTreeMap<String, Value>, k: &str| -> anyhow::Result<usize> {
        m.get(k).and_then(Value::as_u64).with_context(|| format!("missing mistral5 key {k}")).map(|v| v as usize)
    };
    let get_f = |m: &BTreeMap<String, Value>, k: &str| -> anyhow::Result<f32> {
        m.get(k).and_then(Value::as_f32).with_context(|| format!("missing mistral5 key {k}"))
    };

    let pattern = meta
        .get("mistral5.layer_pattern")
        .and_then(Value::as_str)
        .context("missing mistral5.layer_pattern")?
        .to_string();
    let n_embd = get_u(meta, "mistral5.embedding_length")?;
    let n_ff = get_u(meta, "mistral5.feed_forward_length")?;
    let n_ctx = get_u(meta, "mistral5.context_length")?;
    let vocab = get_u(meta, "mistral5.vocab_size")?;
    let rms_eps = get_f(meta, "mistral5.attention.layer_norm_rms_epsilon")?;
    let idx_eps = get_f(meta, "mistral5.attention.indexer.layer_norm_epsilon")?;
    let n_head = get_u(meta, "mistral5.attention.head_count")?;
    let head_dim = get_u(meta, "mistral5.attention.key_length")?;
    let idx_heads = get_u(meta, "mistral5.attention.indexer.head_count")?;
    let idx_dim = get_u(meta, "mistral5.attention.indexer.key_length")?;
    let idx_topk = get_u(meta, "mistral5.attention.indexer.top_k")?;
    let gdp_h = get_u(meta, "mistral5.gdp.head_count")?;
    let gdp_k = get_u(meta, "mistral5.gdp.key_length")?;
    let gdp_v = get_u(meta, "mistral5.gdp.value_length")?;
    let gdp_n = get_u(meta, "mistral5.gdp.householder_count")?;
    let gdp_conv = get_u(meta, "mistral5.gdp.conv_kernel")?;
    let streams = get_u(meta, "mistral5.residual.stream_count")?;
    let max_forget = get_f(meta, "mistral5.residual.max_forget")?;
    let n_expert = get_u(meta, "mistral5.expert_count")?;
    let n_used = get_u(meta, "mistral5.expert_used_count")?;
    let n_shared = get_u(meta, "mistral5.expert_shared_count")?;
    let ff_exp = get_u(meta, "mistral5.expert_feed_forward_length")?;
    let latent = get_u(meta, "mistral5.expert_latent_length")?;
    let routed_scale = get_f(meta, "mistral5.expert_weights_scale")?;

    // Parse `hybrid_layer_pattern` into NemoChonk blocks: each M/* mixer optionally paired with `-` or `E`.
    struct BlockSpec {
        sub: usize,
        is_sdsa: bool,
        dense_sub: Option<usize>,
        moe_idx: Option<usize>,
    }
    let pat_bytes = pattern.as_bytes();
    let mut blocks = Vec::new();
    let mut i = 0usize;
    let mut moe_counter = 0usize;
    while i < pat_bytes.len() {
        let c = pat_bytes[i] as char;
        ensure!(c == 'M' || c == '*', "mistral5.layer_pattern: unexpected char {c:?} at index {i}");
        let is_sdsa = c == '*';
        let (dense_sub, moe_idx, step) = if i + 1 < pat_bytes.len() && pat_bytes[i + 1] == b'-' {
            (Some(i + 1), None, 2)
        } else if i + 1 < pat_bytes.len() && pat_bytes[i + 1] == b'E' {
            let mi = moe_counter;
            moe_counter += 1;
            (None, Some(mi), 2)
        } else {
            (None, None, 1)
        };
        blocks.push(BlockSpec { sub: i, is_sdsa, dense_sub, moe_idx });
        i += step;
    }

    // Rewrite metadata to `nemochonk`.
    meta.insert("general.architecture".into(), Value::Str("nemochonk".into()));
    if meta.get("tokenizer.ggml.pre").and_then(Value::as_str) == Some("mistral5") {
        meta.insert("tokenizer.ggml.pre".into(), Value::Str("tekken-num3".into()));
    }
    let mut kv_heads = Vec::with_capacity(blocks.len());
    let mut ff_lens = Vec::with_capacity(blocks.len());
    let mut exp_ff_lens = Vec::with_capacity(blocks.len());
    for b in &blocks {
        kv_heads.push(Value::U32(if b.is_sdsa { 1 } else { 0 }));
        ff_lens.push(Value::U32(if b.dense_sub.is_some() { n_ff as u32 } else { 0 }));
        exp_ff_lens.push(Value::U32(if b.moe_idx.is_some() { ff_exp as u32 } else { 0 }));
    }
    let a = "nemochonk.";
    meta.insert(format!("{a}block_count"), Value::U32(blocks.len() as u32));
    meta.insert(format!("{a}context_length"), Value::U32(n_ctx as u32));
    meta.insert(format!("{a}embedding_length"), Value::U32(n_embd as u32));
    meta.insert(format!("{a}vocab_size"), Value::U32(vocab as u32));
    meta.insert(format!("{a}hyper_connection.count"), Value::U32(streams as u32));
    meta.insert(format!("{a}ssm.group_count"), Value::U32(gdp_h as u32));
    meta.insert(format!("{a}ssm.state_size"), Value::U32(gdp_k as u32));
    meta.insert(format!("{a}ssm.inner_size"), Value::U32((gdp_h * gdp_v) as u32));
    meta.insert(format!("{a}ssm.conv_kernel"), Value::U32(gdp_conv as u32));
    meta.insert(format!("{a}attention.head_count"), Value::U32(n_head as u32));
    meta.insert(format!("{a}attention.head_count_kv"), Value::Arr(kv_heads));
    meta.insert(format!("{a}attention.key_length"), Value::U32(head_dim as u32));
    meta.insert(format!("{a}attention.value_length"), Value::U32(head_dim as u32));
    meta.insert(format!("{a}attention.indexer.head_count"), Value::U32(idx_heads as u32));
    meta.insert(format!("{a}attention.indexer.key_length"), Value::U32(idx_dim as u32));
    meta.insert(format!("{a}attention.indexer.top_k"), Value::U32(idx_topk as u32));
    meta.insert(format!("{a}attention.layer_norm_rms_epsilon"), Value::F32(rms_eps));
    meta.insert(format!("{a}attention.layer_norm_epsilon"), Value::F32(idx_eps));
    meta.insert(format!("{a}feed_forward_length"), Value::Arr(ff_lens));
    meta.insert(format!("{a}expert_feed_forward_length"), Value::Arr(exp_ff_lens));
    meta.insert(format!("{a}moe_latent_size"), Value::U32(latent as u32));
    meta.insert(format!("{a}expert_count"), Value::U32(n_expert as u32));
    meta.insert(format!("{a}expert_used_count"), Value::U32(n_used as u32));
    meta.insert(format!("{a}expert_shared_count"), Value::U32(n_shared as u32));
    meta.insert(format!("{a}expert_weights_scale"), Value::F32(routed_scale));
    meta.insert(format!("{a}expert_weights_norm"), Value::U32(1));
    meta.insert(format!("{a}expert_gating_func"), Value::U32(2));
    meta.insert(format!("{a}router_bias_space"), Value::Str("score".into()));

    // Remap embedded Pixtral vision metadata if present.
    if meta.contains_key("mistral5.vision.embedding_length") {
        meta.insert("clip.projector_type".into(), Value::Str("pixtral".into()));
        for (src, dst) in [
            ("mistral5.vision.block_count", "clip.vision.block_count"),
            ("mistral5.vision.embedding_length", "clip.vision.embedding_length"),
            ("mistral5.vision.feed_forward_length", "clip.vision.feed_forward_length"),
            ("mistral5.vision.head_count", "clip.vision.attention.head_count"),
            ("mistral5.vision.patch_size", "clip.vision.patch_size"),
            ("mistral5.vision.image_size", "clip.vision.image_size"),
            ("mistral5.vision.spatial_merge_size", "clip.vision.spatial_merge_size"),
            ("mistral5.vision.rope.freq_base", "clip.rope.freq_base"),
        ] {
            if let Some(v) = meta.get(src).cloned() {
                meta.insert(dst.into(), v);
            }
        }
        meta.insert("clip.vision.projection_dim".into(), Value::U32(n_embd as u32));
        meta.insert("clip.vision.attention.layer_norm_epsilon".into(), Value::F32(rms_eps));
        meta.insert("clip.use_silu".into(), Value::Bool(true));
        meta.entry("clip.vision.image_mean".into()).or_insert_with(|| {
            Value::Arr(vec![Value::F32(0.48145466), Value::F32(0.4578275), Value::F32(0.40821073)])
        });
        meta.entry("clip.vision.image_std".into()).or_insert_with(|| {
            Value::Arr(vec![Value::F32(0.26862954), Value::F32(0.2613026), Value::F32(0.2757771)])
        });
    }

    let orig = std::mem::take(tensors);
    let mut out = BTreeMap::new();

    let rename = |out: &mut BTreeMap<String, TensorInfo>, src: &str, dst: String| -> anyhow::Result<()> {
        let mut t = orig.get(src).with_context(|| format!("mistral5 missing tensor {src}"))?.clone();
        t.name = dst.clone();
        out.insert(dst, t);
        Ok(())
    };

    let slice_rows = |src: &TensorInfo, row_start: usize, n_rows: usize, dst_name: String| slice_rows(src, row_start, n_rows, dst_name, head_only);

    let add_port = |out: &mut BTreeMap<String, TensorInfo>,
                    owned: &mut Vec<(Vec<u8>, PathBuf)>,
                    src_prefix: &str,
                    dst_blk: usize,
                    kind: &str| -> anyhow::Result<()> {
        let r_t = orig.get(&format!("{src_prefix}_read")).with_context(|| format!("missing {src_prefix}_read"))?;
        let w_t = orig.get(&format!("{src_prefix}_write")).with_context(|| format!("missing {src_prefix}_write"))?;
        let ret_t = orig.get(&format!("{src_prefix}_retain")).with_context(|| format!("missing {src_prefix}_retain"))?;
        if head_only {
            push_owned_f32(out, owned, base_file_count, path, format!("blk.{dst_blk}.hc_{kind}_read.weight"), vec![3], &[], true);
            push_owned_f32(out, owned, base_file_count, path, format!("blk.{dst_blk}.hc_{kind}_write.weight"), vec![3], &[], true);
            push_owned_f32(out, owned, base_file_count, path, format!("blk.{dst_blk}.hc_{kind}_mix.weight"), vec![3, 3], &[], true);
        } else {
            let rv: Vec<f32> = read_f32_vec(r_t, parts, owned, base_file_count)?.into_iter().map(crate::cpu::ops::sigmoid).collect();
            let wv: Vec<f32> = read_f32_vec(w_t, parts, owned, base_file_count)?.into_iter().map(|x| 2.0 * crate::cpu::ops::sigmoid(x)).collect();
            let ret_raw = read_f32_vec(ret_t, parts, owned, base_file_count)?;
            let mut mix = [0.0f32; 9];
            for j in 0..3 {
                mix[j * 3 + j] = 1.0 - max_forget * crate::cpu::ops::sigmoid(-ret_raw[j]);
            }
            push_owned_f32(out, owned, base_file_count, path, format!("blk.{dst_blk}.hc_{kind}_read.weight"), vec![3], &rv, false);
            push_owned_f32(out, owned, base_file_count, path, format!("blk.{dst_blk}.hc_{kind}_write.weight"), vec![3], &wv, false);
            push_owned_f32(out, owned, base_file_count, path, format!("blk.{dst_blk}.hc_{kind}_mix.weight"), vec![3, 3], &mix, false);
        }
        Ok(())
    };

    if only == Only::Vision {
        remap_mistral5_vision_tensors(&orig, &mut out, head_only)?;
        *tensors = out;
        return Ok(());
    }

    // Global tensors.
    if only == Only::All {
        rename(&mut out, "token_embd", "token_embd.weight".into())?;
        rename(&mut out, "output", "output.weight".into())?;
        rename(&mut out, "output_norm", "output_norm.weight".into())?;
    }
    if let Some(rt) = orig.get("readout") {
        if head_only {
            push_owned_f32(&mut out, owned, base_file_count, path, "hc_head_read.weight".into(), vec![3], &[], true);
        } else {
            let rv: Vec<f32> = read_f32_vec(rt, parts, owned, base_file_count)?.into_iter().map(crate::cpu::ops::sigmoid).collect();
            push_owned_f32(&mut out, owned, base_file_count, path, "hc_head_read.weight".into(), vec![3], &rv, false);
        }
    }

    let conv_q = gdp_h * gdp_k;
    let conv_k = gdp_h * gdp_n * gdp_k;
    let conv_v = gdp_h * gdp_n * gdp_v;
    let gdp_out = gdp_h * gdp_v;
    let q_rows = n_head * head_dim;

    let mut register_experts = |out: &mut BTreeMap<String, TensorInfo>, k: usize, mi: usize| -> anyhow::Result<()> {
        // Zero-copy strided (MXFP4) or mixed-width EXL3 2-role [up | down] routed experts for this MoE layer.
        if let Some((exp_sec, lay)) = expert_layout
            && let Some(l) = lay.layers.iter().find(|l| l.layer == mi)
        {
            if l.is_exl3() {
                register_exl3_expert_layer(l, exp_sec, k, latent, ff_exp, n_expert, true, head_only, out, exl3_tables)?;
            } else {
                let up_ty = GgmlType::from_u32(l.up_type)?;
                let up_bytes = up_ty.row_bytes(latent as u64) * ff_exp;
                let base_off = if head_only { 0 } else { exp_sec.offset + l.offset };
                let file = if head_only { 0 } else { exp_sec.part as usize };
                out.insert(format!("blk.{k}.ffn_up_exps.weight"), TensorInfo {
                    name: format!("blk.{k}.ffn_up_exps.weight"),
                    dims: vec![latent as u64, ff_exp as u64, n_expert as u64],
                    ty: l.up_type,
                    offset: base_off,
                    file,
                    expert_stride: l.blob_bytes,
                    nvfp4_scale_off: None,
                });
                out.insert(format!("blk.{k}.ffn_down_exps.weight"), TensorInfo {
                    name: format!("blk.{k}.ffn_down_exps.weight"),
                    dims: vec![ff_exp as u64, latent as u64, n_expert as u64],
                    ty: l.d_type,
                    offset: if head_only { 0 } else { base_off + up_bytes as u64 },
                    file,
                    expert_stride: l.blob_bytes,
                    nvfp4_scale_off: None,
                });
            }
        }
        Ok(())
    };

    // Mistral 5 stores its drafter inline. Its routed experts follow the
    // target's expert groups, but it is not another target mixer.
    if orig.contains_key("mtp.eh_proj") {
        for (name, t) in &orig {
            if name.starts_with("mtp.") {
                out.insert(name.clone(), t.clone());
            }
        }
        let qkv = orig.get("mtp.attn_qkv").context("missing mtp.attn_qkv")?;
        let kw = orig.get("mtp.idx_kw").context("missing mtp.idx_kw")?;
        ensure!(qkv.dims == [n_embd as u64, (q_rows + 2 * head_dim) as u64]
            && kw.dims.first() == Some(&(n_embd as u64))
            && kw.dims.get(1).is_some_and(|&n| n >= (idx_dim + idx_heads) as u64),
            "invalid MTP attention dimensions");
        for (name, src, start, count) in [
            ("mtp.q", qkv, 0, q_rows),
            ("mtp.k", qkv, q_rows, head_dim),
            ("mtp.v", qkv, q_rows + head_dim, head_dim),
            ("mtp.ik", kw, 0, idx_dim),
            ("mtp.proj", kw, idx_dim, idx_heads),
        ] {
            out.insert(name.into(), slice_rows(src, start, count, name.into())?);
        }
        register_experts(&mut out, blocks.len(), moe_counter)?;
    }
    if only == Only::Mtp {
        *tensors = out;
        return Ok(());
    }

    for (k, b) in blocks.iter().enumerate() {
        let sub = b.sub;
        rename(&mut out, &format!("blk.{sub}.attn_norm"), format!("blk.{k}.attn_norm.weight"))?;
        add_port(&mut out, owned, &format!("blk.{sub}.attn"), k, "attn")?;

        if !b.is_sdsa {
            // GDP mixer: supports both split EXL3 (`gdp_in.0..3`) and fused (`gdp_in`) layouts.
            if let Some(q_t) = orig.get(&format!("blk.{sub}.gdp_in.0")) {
                let k_t = orig.get(&format!("blk.{sub}.gdp_in.1")).with_context(|| format!("missing blk.{sub}.gdp_in.1"))?;
                let v_t = orig.get(&format!("blk.{sub}.gdp_in.2")).with_context(|| format!("missing blk.{sub}.gdp_in.2"))?;
                let g_t = orig.get(&format!("blk.{sub}.gdp_in.3")).with_context(|| format!("missing blk.{sub}.gdp_in.3"))?;
                let mut qt = q_t.clone();
                qt.name = format!("blk.{k}.attn_q.weight");
                out.insert(qt.name.clone(), qt);
                let mut gt = g_t.clone();
                gt.name = format!("blk.{k}.attn_gate.weight");
                out.insert(gt.name.clone(), gt);
                if k_t.ty == GGML_TYPE_EXL3 && v_t.ty == GGML_TYPE_EXL3 {
                    // The rows stay as stored: `Exl3Slice::groups` puts the products in (3, H, K / V) order.
                    for (t, dst) in [(k_t, "attn_k"), (v_t, "attn_v")] {
                        let mut t = t.clone();
                        t.name = format!("blk.{k}.{dst}.weight");
                        exl3_groups.insert(t.name.clone(), [gdp_h as u32, gdp_n as u32]);
                        out.insert(t.name.clone(), t);
                    }
                } else if head_only {
                    let mut kt = k_t.clone();
                    kt.name = format!("blk.{k}.attn_k.weight");
                    out.insert(kt.name.clone(), kt);
                    let mut vt = v_t.clone();
                    vt.name = format!("blk.{k}.attn_v.weight");
                    out.insert(vt.name.clone(), vt);
                } else {
                    let k_rb = GgmlType::from_u32(k_t.ty)?.row_bytes(k_t.dims[0]);
                    let v_rb = GgmlType::from_u32(v_t.ty)?.row_bytes(v_t.dims[0]);
                    let k_raw = read_tensor_bytes(k_t, parts, owned, base_file_count)?;
                    let v_raw = read_tensor_bytes(v_t, parts, owned, base_file_count)?;
                    let k_bytes = permute_hg_to_gh(k_raw, gdp_h, gdp_n, gdp_k * k_rb);
                    let v_bytes = permute_hg_to_gh(v_raw, gdp_h, gdp_n, gdp_v * v_rb);
                    let k_file = base_file_count + owned.len();
                    owned.push((k_bytes, path.to_path_buf()));
                    let v_file = base_file_count + owned.len();
                    owned.push((v_bytes, path.to_path_buf()));
                    out.insert(format!("blk.{k}.attn_k.weight"), TensorInfo {
                        name: format!("blk.{k}.attn_k.weight"),
                        dims: k_t.dims.clone(),
                        ty: k_t.ty,
                        offset: 0,
                        file: k_file,
                        expert_stride: 0,
                        nvfp4_scale_off: None,
                    });
                    out.insert(format!("blk.{k}.attn_v.weight"), TensorInfo {
                        name: format!("blk.{k}.attn_v.weight"),
                        dims: v_t.dims.clone(),
                        ty: v_t.ty,
                        offset: 0,
                        file: v_file,
                        expert_stride: 0,
                        nvfp4_scale_off: None,
                    });
                }
            } else {
                let gdp_in = orig.get(&format!("blk.{sub}.gdp_in")).with_context(|| format!("missing blk.{sub}.gdp_in"))?;
                let ty = GgmlType::from_u32(gdp_in.ty)?;
                let rb = ty.row_bytes(gdp_in.dims[0]);
                out.insert(format!("blk.{k}.attn_q.weight"), slice_rows(gdp_in, 0, conv_q, format!("blk.{k}.attn_q.weight"))?);
                out.insert(
                    format!("blk.{k}.attn_gate.weight"),
                    slice_rows(gdp_in, conv_q + conv_k + conv_v, gdp_out, format!("blk.{k}.attn_gate.weight"))?,
                );
                // Permute `k` rows (H, 3, K) -> (3, H, K) and `v` rows (H, 3, V) -> (3, H, V).
                if head_only {
                    out.insert(format!("blk.{k}.attn_k.weight"), slice_rows(gdp_in, conv_q, conv_k, format!("blk.{k}.attn_k.weight"))?);
                    out.insert(format!("blk.{k}.attn_v.weight"), slice_rows(gdp_in, conv_q + conv_k, conv_v, format!("blk.{k}.attn_v.weight"))?);
                } else {
                    let raw_in = read_tensor_bytes(gdp_in, parts, owned, base_file_count)?;
                    let k_bytes = permute_hg_to_gh(&raw_in[conv_q * rb..(conv_q + conv_k) * rb], gdp_h, gdp_n, gdp_k * rb);
                    let v_bytes = permute_hg_to_gh(&raw_in[(conv_q + conv_k) * rb..(conv_q + conv_k + conv_v) * rb], gdp_h, gdp_n, gdp_v * rb);
                    let k_file = base_file_count + owned.len();
                    owned.push((k_bytes, path.to_path_buf()));
                    let v_file = base_file_count + owned.len();
                    owned.push((v_bytes, path.to_path_buf()));
                    out.insert(format!("blk.{k}.attn_k.weight"), TensorInfo {
                        name: format!("blk.{k}.attn_k.weight"),
                        dims: vec![gdp_in.dims[0], conv_k as u64],
                        ty: gdp_in.ty,
                        offset: 0,
                        file: k_file,
                        expert_stride: 0,
                        nvfp4_scale_off: None,
                    });
                    out.insert(format!("blk.{k}.attn_v.weight"), TensorInfo {
                        name: format!("blk.{k}.attn_v.weight"),
                        dims: vec![gdp_in.dims[0], conv_v as u64],
                        ty: gdp_in.ty,
                        offset: 0,
                        file: v_file,
                        expert_stride: 0,
                        nvfp4_scale_off: None,
                    });
                }
            }

            let gdp_ab = orig.get(&format!("blk.{sub}.gdp_ab")).with_context(|| format!("missing blk.{sub}.gdp_ab"))?;
            let ab_ty = GgmlType::from_u32(gdp_ab.ty)?;
            let ab_rb = ab_ty.row_bytes(gdp_ab.dims[0]);
            out.insert(format!("blk.{k}.ssm_alpha.weight"), slice_rows(gdp_ab, 0, gdp_h, format!("blk.{k}.ssm_alpha.weight"))?);
            if head_only {
                out.insert(format!("blk.{k}.ssm_beta.weight"), slice_rows(gdp_ab, gdp_h, gdp_h * gdp_n, format!("blk.{k}.ssm_beta.weight"))?);
            } else {
                let raw_ab = read_tensor_bytes(gdp_ab, parts, owned, base_file_count)?;
                let b_bytes = permute_hg_to_gh(&raw_ab[gdp_h * ab_rb..(gdp_h + gdp_h * gdp_n) * ab_rb], gdp_h, gdp_n, ab_rb);
                let b_file = base_file_count + owned.len();
                owned.push((b_bytes, path.to_path_buf()));
                out.insert(format!("blk.{k}.ssm_beta.weight"), TensorInfo {
                    name: format!("blk.{k}.ssm_beta.weight"),
                    dims: vec![gdp_ab.dims[0], (gdp_h * gdp_n) as u64],
                    ty: gdp_ab.ty,
                    offset: 0,
                    file: b_file,
                    expert_stride: 0,
                    nvfp4_scale_off: None,
                });
            }

            // `gdp_conv` [4, C]: permute k and v channels (H, 3, K/V) -> (3, H, K/V).
            let conv_t = orig.get(&format!("blk.{sub}.gdp_conv")).with_context(|| format!("missing blk.{sub}.gdp_conv"))?;
            if head_only {
                let mut t = conv_t.clone();
                t.name = format!("blk.{k}.ssm_conv1d.weight");
                out.insert(t.name.clone(), t);
            } else {
                let raw_conv = read_tensor_bytes(conv_t, parts, owned, base_file_count)?;
                let row_b = gdp_conv * 4;
                let mut c_out = Vec::with_capacity(raw_conv.len());
                c_out.extend_from_slice(&raw_conv[..conv_q * row_b]);
                c_out.extend_from_slice(&permute_hg_to_gh(&raw_conv[conv_q * row_b..(conv_q + conv_k) * row_b], gdp_h, gdp_n, gdp_k * row_b));
                c_out.extend_from_slice(&permute_hg_to_gh(&raw_conv[(conv_q + conv_k) * row_b..], gdp_h, gdp_n, gdp_v * row_b));
                let c_file = base_file_count + owned.len();
                owned.push((c_out, path.to_path_buf()));
                out.insert(format!("blk.{k}.ssm_conv1d.weight"), TensorInfo {
                    name: format!("blk.{k}.ssm_conv1d.weight"),
                    dims: conv_t.dims.clone(),
                    ty: GGML_TYPE_F32,
                    offset: 0,
                    file: c_file,
                    expert_stride: 0,
                    nvfp4_scale_off: None,
                });
            }

            // `gdp_a_log` -> `-exp(A_log)` for `ssm_a.weight`.
            let a_t = orig.get(&format!("blk.{sub}.gdp_a_log")).with_context(|| format!("missing blk.{sub}.gdp_a_log"))?;
            if head_only {
                push_owned_f32(&mut out, owned, base_file_count, path, format!("blk.{k}.ssm_a.weight"), vec![gdp_h as u64], &[], true);
            } else {
                let av: Vec<f32> = read_f32_vec(a_t, parts, owned, base_file_count)?.into_iter().map(|x| -x.exp()).collect();
                push_owned_f32(&mut out, owned, base_file_count, path, format!("blk.{k}.ssm_a.weight"), vec![gdp_h as u64], &av, false);
            }
            rename(&mut out, &format!("blk.{sub}.gdp_dt_bias"), format!("blk.{k}.ssm_dt.bias"))?;
            rename(&mut out, &format!("blk.{sub}.gdp_norm"), format!("blk.{k}.ssm_norm.weight"))?;
            rename(&mut out, &format!("blk.{sub}.gdp_out"), format!("blk.{k}.attn_output.weight"))?;
        } else {
            // SDSA sparse attention: supports both split EXL3 (`attn_qkv.0..2`) and fused (`attn_qkv`) layouts.
            if orig.contains_key(&format!("blk.{sub}.attn_qkv.0")) {
                rename(&mut out, &format!("blk.{sub}.attn_qkv.0"), format!("blk.{k}.attn_q.weight"))?;
                rename(&mut out, &format!("blk.{sub}.attn_qkv.1"), format!("blk.{k}.attn_k.weight"))?;
                rename(&mut out, &format!("blk.{sub}.attn_qkv.2"), format!("blk.{k}.attn_v.weight"))?;
            } else {
                let qkv = orig.get(&format!("blk.{sub}.attn_qkv")).with_context(|| format!("missing blk.{sub}.attn_qkv"))?;
                out.insert(format!("blk.{k}.attn_q.weight"), slice_rows(qkv, 0, q_rows, format!("blk.{k}.attn_q.weight"))?);
                out.insert(format!("blk.{k}.attn_k.weight"), slice_rows(qkv, q_rows, head_dim, format!("blk.{k}.attn_k.weight"))?);
                out.insert(format!("blk.{k}.attn_v.weight"), slice_rows(qkv, q_rows + head_dim, head_dim, format!("blk.{k}.attn_v.weight"))?);
            }
            rename(&mut out, &format!("blk.{sub}.attn_out"), format!("blk.{k}.attn_output.weight"))?;
            rename(&mut out, &format!("blk.{sub}.idx_q"), format!("blk.{k}.indexer.attn_q_b.weight"))?;
            let idx_kw = orig.get(&format!("blk.{sub}.idx_kw")).with_context(|| format!("missing blk.{sub}.idx_kw"))?;
            out.insert(format!("blk.{k}.indexer.attn_k.weight"), slice_rows(idx_kw, 0, idx_dim, format!("blk.{k}.indexer.attn_k.weight"))?);
            out.insert(format!("blk.{k}.indexer.proj.weight"), slice_rows(idx_kw, idx_dim, idx_heads, format!("blk.{k}.indexer.proj.weight"))?);
            rename(&mut out, &format!("blk.{sub}.idx_q_norm"), format!("blk.{k}.indexer.q_norm.weight"))?;
            rename(&mut out, &format!("blk.{sub}.idx_q_norm_b"), format!("blk.{k}.indexer.q_norm.bias"))?;
            rename(&mut out, &format!("blk.{sub}.idx_k_norm"), format!("blk.{k}.indexer.k_norm.weight"))?;
            rename(&mut out, &format!("blk.{sub}.idx_k_norm_b"), format!("blk.{k}.indexer.k_norm.bias"))?;
        }

        if let Some(dsub) = b.dense_sub {
            rename(&mut out, &format!("blk.{dsub}.ffn_norm"), format!("blk.{k}.ffn_norm.weight"))?;
            add_port(&mut out, owned, &format!("blk.{dsub}.ffn"), k, "ffn")?;
            rename(&mut out, &format!("blk.{dsub}.ffn_up"), format!("blk.{k}.ffn_up.weight"))?;
            rename(&mut out, &format!("blk.{dsub}.ffn_down"), format!("blk.{k}.ffn_down.weight"))?;
        } else if let Some(mi) = b.moe_idx {
            rename(&mut out, &format!("blk.{sub}.ffn_norm"), format!("blk.{k}.ffn_norm.weight"))?;
            add_port(&mut out, owned, &format!("blk.{sub}.ffn"), k, "ffn")?;
            let mr_t = orig.get(&format!("blk.{sub}.moe_read")).with_context(|| format!("missing blk.{sub}.moe_read"))?;
            if head_only {
                push_owned_f32(&mut out, owned, base_file_count, path, format!("blk.{k}.hc_moe_read.weight"), vec![3], &[], true);
            } else {
                let rv: Vec<f32> = read_f32_vec(mr_t, parts, owned, base_file_count)?.into_iter().map(crate::cpu::ops::sigmoid).collect();
                push_owned_f32(&mut out, owned, base_file_count, path, format!("blk.{k}.hc_moe_read.weight"), vec![3], &rv, false);
            }
            rename(&mut out, &format!("blk.{sub}.moe_norm"), format!("blk.{k}.ffn_pre_exp_norm.weight"))?;
            rename(&mut out, &format!("blk.{sub}.moe_router"), format!("blk.{k}.ffn_gate_inp.weight"))?;
            rename(&mut out, &format!("blk.{sub}.moe_router_bias"), format!("blk.{k}.exp_probs_b.bias"))?;
            rename(&mut out, &format!("blk.{sub}.moe_lat_down"), format!("blk.{k}.ffn_latent_down.weight"))?;
            rename(&mut out, &format!("blk.{sub}.moe_lat_norm"), format!("blk.{k}.ffn_routed_norm.weight"))?;
            rename(&mut out, &format!("blk.{sub}.moe_lat_up"), format!("blk.{k}.ffn_latent_up.weight"))?;
            rename(&mut out, &format!("blk.{sub}.shexp_up"), format!("blk.{k}.ffn_up_shexp.weight"))?;
            rename(&mut out, &format!("blk.{sub}.shexp_down"), format!("blk.{k}.ffn_down_shexp.weight"))?;

            register_experts(&mut out, k, mi)?;

        }
    }

    // Remap embedded Pixtral vision (`v.*`) tensors to `vision/pixtral.rs` names zero-copy.
    remap_mistral5_vision_tensors(&orig, &mut out, head_only)?;

    *tensors = out;
    Ok(())
}

/// `n_rows` rows of a matrix from `row_start`, as a tensor of its own.
fn slice_rows(src: &TensorInfo, row_start: usize, n_rows: usize, dst_name: String, head_only: bool) -> anyhow::Result<TensorInfo> {
    let ty = GgmlType::from_u32(src.ty)?;
    let rb = ty.row_bytes(src.dims[0]);
    Ok(TensorInfo {
        name: dst_name,
        dims: vec![src.dims[0], n_rows as u64],
        ty: src.ty,
        offset: if head_only { 0 } else { src.offset + (row_start * rb) as u64 },
        file: src.file,
        expert_stride: 0,
        nvfp4_scale_off: None,
    })
}

/// Remap Basalt `mistral5` embedded Pixtral vision tensors (`v.*`) to `vision/pixtral.rs` canonical names zero-copy.
fn remap_mistral5_vision_tensors(
    orig: &BTreeMap<String, TensorInfo>,
    out: &mut BTreeMap<String, TensorInfo>,
    head_only: bool,
) -> anyhow::Result<()> {
    let slice_rows = |src: &TensorInfo, row_start: usize, n_rows: usize, dst_name: String| slice_rows(src, row_start, n_rows, dst_name, head_only);

    for (name, t) in orig {
        if !name.starts_with("v.") {
            continue;
        }
        match name.as_str() {
            "v.patch_embd" => {
                let mut nt = t.clone();
                nt.name = "v.patch_embd.weight".into();
                out.insert(nt.name.clone(), nt);
            }
            "v.ln_pre" => {
                let mut nt = t.clone();
                nt.name = "v.pre_ln.weight".into();
                out.insert(nt.name.clone(), nt);
            }
            "v.pre_proj_norm" => {
                let mut nt = t.clone();
                nt.name = "mm.input_norm.weight".into();
                out.insert(nt.name.clone(), nt);
            }
            "v.merger" => {
                let mut nt = t.clone();
                nt.name = "mm.patch_merger.weight".into();
                out.insert(nt.name.clone(), nt);
            }
            "v.adapter_in" => {
                let mut nt = t.clone();
                nt.name = "mm.1.weight".into();
                out.insert(nt.name.clone(), nt);
            }
            "v.adapter_out" => {
                let mut nt = t.clone();
                nt.name = "mm.2.weight".into();
                out.insert(nt.name.clone(), nt);
            }
            _ if name.starts_with("v.blk.") => {
                if let Some(prefix) = name.strip_suffix(".attn_qkv") {
                    let w = (t.dims[1] as usize) / 3;
                    out.insert(format!("{prefix}.attn_q.weight"), slice_rows(t, 0, w, format!("{prefix}.attn_q.weight"))?);
                    out.insert(format!("{prefix}.attn_k.weight"), slice_rows(t, w, w, format!("{prefix}.attn_k.weight"))?);
                    out.insert(format!("{prefix}.attn_v.weight"), slice_rows(t, 2 * w, w, format!("{prefix}.attn_v.weight"))?);
                } else if let Some(prefix) = name.strip_suffix(".ffn_gate_up") {
                    let f = (t.dims[1] as usize) / 2;
                    out.insert(format!("{prefix}.ffn_gate.weight"), slice_rows(t, 0, f, format!("{prefix}.ffn_gate.weight"))?);
                    out.insert(format!("{prefix}.ffn_up.weight"), slice_rows(t, f, f, format!("{prefix}.ffn_up.weight"))?);
                } else {
                    let dst = if let Some(p) = name.strip_suffix(".attn_norm") {
                        format!("{p}.ln1.weight")
                    } else if let Some(p) = name.strip_suffix(".ffn_norm") {
                        format!("{p}.ln2.weight")
                    } else if name.ends_with(".weight") {
                        name.clone()
                    } else {
                        format!("{name}.weight")
                    };
                    let mut nt = t.clone();
                    nt.name = dst.clone();
                    out.insert(dst, nt);
                }
            }
            _ => {
                out.insert(name.clone(), t.clone());
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// Helper to build a valid `.basalt` v2 or v3 pack in a temporary directory.
    struct BasaltBuilder {
        sections: Vec<(String, u8, Vec<u8>)>,
    }

    impl BasaltBuilder {
        fn new() -> Self { Self { sections: Vec::new() } }
        fn add(&mut self, name: &str, part: u8, data: Vec<u8>) {
            self.sections.push((name.to_string(), part, data));
        }

        fn write_v2(&self, path: &Path) {
            let mut file_buf = vec![0u8; HEADER_BYTES];
            let mut entries = Vec::new();
            for (name, _, data) in &self.sections {
                let off = if data.is_empty() {
                    0u64
                } else {
                    let aligned = (file_buf.len() as u64).next_multiple_of(SECTION_ALIGN).max(SECTION_ALIGN);
                    file_buf.resize(aligned as usize, 0);
                    file_buf.extend_from_slice(data);
                    aligned
                };
                entries.push((name.as_str(), off, data.len() as u64, 0u8));
            }
            let total = file_buf.len() as u64;
            file_buf[0..8].copy_from_slice(BASALT_MAGIC);
            file_buf[8..12].copy_from_slice(&2u32.to_le_bytes());
            file_buf[12..16].copy_from_slice(&(entries.len() as u32).to_le_bytes());
            file_buf[16..24].copy_from_slice(&total.to_le_bytes());
            file_buf[24] = 0;
            file_buf[25] = 0;
            for (i, (name, off, bytes, part)) in entries.iter().enumerate() {
                let base = 64 + i * 128;
                let nb = name.as_bytes();
                file_buf[base..base + nb.len()].copy_from_slice(nb);
                file_buf[base + 64..base + 72].copy_from_slice(&off.to_le_bytes());
                file_buf[base + 72..base + 80].copy_from_slice(&bytes.to_le_bytes());
                file_buf[base + 112] = *part;
            }
            let mut f = File::create(path).unwrap();
            f.write_all(&file_buf).unwrap();
        }

        fn write_v3(&self, part1_path: &Path, n_parts: u8) {
            let pack_id = [0x42u8; 32];
            let mut part_bufs: Vec<Vec<u8>> = (0..n_parts).map(|_| vec![0u8; HEADER_BYTES]).collect();
            let mut entries = Vec::new();
            for (name, part, data) in &self.sections {
                let pb = &mut part_bufs[*part as usize];
                let off = if data.is_empty() {
                    0u64
                } else {
                    let aligned = (pb.len() as u64).next_multiple_of(SECTION_ALIGN).max(SECTION_ALIGN);
                    pb.resize(aligned as usize, 0);
                    pb.extend_from_slice(data);
                    aligned
                };
                entries.push((name.as_str(), off, data.len() as u64, *part));
            }
            let part_sizes: Vec<u64> = part_bufs.iter().map(|b| b.len() as u64).collect();
            for p in 0..n_parts as usize {
                let pb = &mut part_bufs[p];
                pb[0..8].copy_from_slice(BASALT_MAGIC);
                pb[8..12].copy_from_slice(&3u32.to_le_bytes());
                pb[12..16].copy_from_slice(&(entries.len() as u32).to_le_bytes());
                pb[16..24].copy_from_slice(&part_sizes[p].to_le_bytes());
                pb[24] = p as u8;
                pb[25] = n_parts - 1;
                pb[32..64].copy_from_slice(&pack_id);
                for (i, (name, off, bytes, part)) in entries.iter().enumerate() {
                    let base = 64 + i * 128;
                    let nb = name.as_bytes();
                    pb[base..base + nb.len()].copy_from_slice(nb);
                    pb[base + 64..base + 72].copy_from_slice(&off.to_le_bytes());
                    pb[base + 72..base + 80].copy_from_slice(&bytes.to_le_bytes());
                    pb[base + 112] = *part;
                }
                if p == 0 {
                    let pbase = 64 + entries.len() * 128;
                    for ep in 1..n_parts as usize {
                        let o = pbase + (ep - 1) * 40;
                        pb[o..o + 8].copy_from_slice(&part_sizes[ep].to_le_bytes());
                        pb[o + 8..o + 40].copy_from_slice(&pack_id);
                    }
                }
                let out_path = part_path(part1_path, p).unwrap();
                let mut f = File::create(&out_path).unwrap();
                f.write_all(pb).unwrap();
            }
        }
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("rustingstrata_basalt_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn basalt_mxfp8_deinterleave_is_exact() {
        let mut src = vec![0u8; 132];
        // 4 scales: 127 (1.0), 128 (2.0), 126 (0.5), 129 (4.0)
        src[0..4].copy_from_slice(&[127, 128, 126, 129]);
        for i in 0..128 {
            // 0x38 in OCP FP8 E4M3 is 1.0
            src[4 + i] = if i % 2 == 0 { 0x38 } else { 0xB8 };
        }
        let repacked = repack_basalt_mxfp8(&src).unwrap();
        assert_eq!(repacked.len(), 132);
        let mut decoded = vec![0.0f32; 128];
        crate::quant::dequant_row(GgmlType::MXFP8, &repacked, &mut decoded);
        let expected_scales = [1.0f32, 2.0, 0.5, 4.0];
        for g in 0..4 {
            for j in 0..32 {
                let want = if j % 2 == 0 { expected_scales[g] } else { -expected_scales[g] };
                assert_eq!(decoded[g * 32 + j], want);
            }
        }
    }

    #[test]
    fn basalt_v2_single_file_with_strided_experts_and_nvfp4_tail() {
        let dir = temp_dir("v2_nvfp4");
        let path = dir.join("tiny-qwen4.basalt");

        // 1 dense F32 tensor + 1 MXFP8 tensor + 2 strided NVFP4 experts with 16-byte scale tail.
        let mut gguf_sec = Vec::new();
        let norm_vals = [1.5f32, 2.5, 3.5, 4.5];
        for v in norm_vals {
            gguf_sec.extend_from_slice(&v.to_le_bytes());
        }
        gguf_sec.resize(4096, 0);
        let mxfp8_off = gguf_sec.len();
        let mut mx_blk = vec![0u8; 132];
        mx_blk[0..4].copy_from_slice(&[127, 127, 127, 127]);
        mx_blk[4..132].fill(0x38); // 1.0
        gguf_sec.extend_from_slice(&mx_blk);

        // NVFP4: block_elems = 64, block_bytes = 36. n_embd = 64, n_ff_exp = 64 -> 1 block per row -> 64*36 = 2304 B per matrix.
        let mat_bytes = 64 * 36;
        let blob_bytes = 3 * mat_bytes + 16;
        let mut exp_sec = vec![0u8; 2 * blob_bytes];
        for e in 0..2 {
            let base = e * blob_bytes;
            // Fill distinct byte in gate/up/down so we verify zero-copy slicing.
            exp_sec[base] = (10 + e) as u8;
            exp_sec[base + mat_bytes] = (20 + e) as u8;
            exp_sec[base + 2 * mat_bytes] = (30 + e) as u8;
            // Tail scales: s_gate, s_up, s_down, 0.0
            let sg = (e as f32 + 1.0) * 0.25;
            let su = (e as f32 + 1.0) * 0.5;
            let sd = (e as f32 + 1.0) * 0.75;
            exp_sec[base + blob_bytes - 16..base + blob_bytes - 12].copy_from_slice(&sg.to_le_bytes());
            exp_sec[base + blob_bytes - 12..base + blob_bytes - 8].copy_from_slice(&su.to_le_bytes());
            exp_sec[base + blob_bytes - 8..base + blob_bytes - 4].copy_from_slice(&sd.to_le_bytes());
        }

        let layout = format!(
            "# experts v6: layer gu_type d_type offset blob_bytes (n_expert 2, total {})\n0 40 40 0 {blob_bytes}\n",
            2 * blob_bytes
        );

        let meta = serde_json::json!({
            "format": "basalt",
            "version": 2,
            "name": "tiny-qwen4",
            "arch": "qwen3moe",
            "gguf_kv": {
                "general.architecture": "qwen3moe",
                "qwen3moe.embedding_length": 64,
                "qwen3moe.expert_feed_forward_length": 64,
                "qwen3moe.expert_count": 2,
                "qwen3moe.block_count": 1,
            },
            "tensors": {
                "output_norm.weight": {"type_id": 0, "shape": [4], "offset": 0, "bytes": 16},
                "blk.0.attn_q.weight": {"type_id": 46, "shape": [128, 1], "offset": mxfp8_off, "bytes": 132},
            }
        });

        let mut b = BasaltBuilder::new();
        b.add("meta", 0, serde_json::to_vec(&meta).unwrap());
        b.add("gguf", 0, gguf_sec);
        b.add("experts", 0, exp_sec);
        b.add("experts.layout", 0, layout.into_bytes());
        b.add("tokenizer/chat_template.jinja", 0, b"{{ messages }}".to_vec());
        b.write_v2(&path);

        assert!(is_basalt_magic(&path));
        let g = Gguf::open(&path).unwrap();
        assert_eq!(g.get("general.architecture").unwrap().as_str(), Some("qwen3moe"));
        assert_eq!(g.get("tokenizer.chat_template").unwrap().as_str(), Some("{{ messages }}"));

        // Dense F32 tensor
        let norm_t = g.tensors.get("output_norm.weight").unwrap();
        let norm_b = g.bytes(norm_t);
        assert_eq!(f32::from_le_bytes(norm_b[0..4].try_into().unwrap()), 1.5);

        // Repacked MXFP8 tensor
        let q_t = g.tensors.get("blk.0.attn_q.weight").unwrap();
        assert_eq!(q_t.ty, GGML_TYPE_MXFP8);
        let mut q_row = vec![0.0f32; 128];
        crate::quant::dequant_row(GgmlType::MXFP8, g.bytes(q_t), &mut q_row);
        assert!(q_row.iter().all(|&v| v == 1.0));

        // Strided NVFP4 experts via `Mat::load_host` and `Mat::expert_host`
        let ge = crate::tensor::mat::Mat::load_host(&g, "blk.0.ffn_gate_exps.weight").unwrap();
        let ue = crate::tensor::mat::Mat::load_host(&g, "blk.0.ffn_up_exps.weight").unwrap();
        let de = crate::tensor::mat::Mat::load_host(&g, "blk.0.ffn_down_exps.weight").unwrap();
        for e in 0..2 {
            let mg = ge.expert_host(e, 2);
            let mu = ue.expert_host(e, 2);
            let md = de.expert_host(e, 2);
            assert_eq!(mg.data[0], (10 + e) as u8);
            assert_eq!(mu.data[0], (20 + e) as u8);
            assert_eq!(md.data[0], (30 + e) as u8);
            assert_eq!(mg.scale, (e as f32 + 1.0) * 0.25);
            assert_eq!(mu.scale, (e as f32 + 1.0) * 0.5);
            assert_eq!(md.scale, (e as f32 + 1.0) * 0.75);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn basalt_v3_multipart_and_part2_refusal() {
        let dir = temp_dir("v3_multi");
        let p1 = dir.join("demo-01.basalt");
        let p2 = dir.join("demo-02.basalt");

        let meta = serde_json::json!({
            "format": "basalt",
            "version": 3,
            "gguf_kv": { "general.architecture": "qwen35" },
            "tensors": {
                "w.weight": {"type_id": 0, "shape": [2], "offset": 0, "bytes": 8}
            }
        });
        let mut data = Vec::new();
        data.extend_from_slice(&7.0f32.to_le_bytes());
        data.extend_from_slice(&(-3.0f32).to_le_bytes());

        let mut b = BasaltBuilder::new();
        b.add("meta", 0, serde_json::to_vec(&meta).unwrap());
        b.add("gguf", 1, data);
        b.write_v3(&p1, 2);

        // Opening part 2 directly must be refused.
        let err = Gguf::open(&p2).err().expect("part 2 should be refused");
        assert!(err.to_string().contains("not part 1"), "unexpected err: {err}");

        // Opening part 1 reads tensor from part 2 seamlessly.
        let g = Gguf::open(&p1).unwrap();
        let w = g.tensors.get("w.weight").unwrap();
        let raw = g.bytes(w);
        assert_eq!(f32::from_le_bytes(raw[0..4].try_into().unwrap()), 7.0);
        assert_eq!(f32::from_le_bytes(raw[4..8].try_into().unwrap()), -3.0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn part_info_parses_basalt_parts() {
        assert_eq!(part_info("dir/Qwen4-01.basalt"), Some(("dir/Qwen4", 1)));
        assert_eq!(part_info("Qwen4-02.basalt"), Some(("Qwen4", 2)));
        assert_eq!(part_info("Qwen4.basalt"), None);
        assert_eq!(part_info("Qwen4-00.basalt"), None);
        assert_eq!(part_info("Qwen4-01.gguf"), None);
    }

    #[test]
    fn basalt_mistral5_adapter_permutes_gdp_and_maps_ports_sdsa_and_experts() {
        let dir = temp_dir("mistral5");
        let path = dir.join("mini-mistral5.basalt");

        // Tiny synthetic mistral5: pattern "M*E" -> block 0 = GDP (no FFN), block 1 = SDSA + MoE.
        // Use small dims: H=32, gdp_h=2, gdp_k=4, gdp_v=4, gdp_n=3, gdp_conv=4, n_head=2, head_dim=4,
        // idx_heads=2, idx_dim=4, latent=32, ff_exp=32, n_expert=2, vocab=4.
        let h = 32usize;
        let gdp_h = 2usize;
        let gdp_k = 4usize;
        let gdp_v = 4usize;
        let gdp_n = 3usize;
        let gdp_conv = 4usize;
        let conv_q = gdp_h * gdp_k;
        let conv_k = gdp_h * gdp_n * gdp_k;
        let conv_v = gdp_h * gdp_n * gdp_v;
        let gdp_out = gdp_h * gdp_v;

        struct SecBuf {
            gguf_sec: Vec<u8>,
            tens: serde_json::Map<String, serde_json::Value>,
        }
        impl SecBuf {
            fn add_f32(&mut self, name: &str, shape: Vec<usize>, vals: &[f32]) {
                let off = self.gguf_sec.len();
                for &v in vals {
                    self.gguf_sec.extend_from_slice(&v.to_le_bytes());
                }
                let bytes = vals.len() * 4;
                self.gguf_sec.resize(self.gguf_sec.len().next_multiple_of(64), 0);
                self.tens.insert(name.into(), serde_json::json!({
                    "type_id": 0, "shape": shape, "offset": off, "bytes": bytes
                }));
            }
            fn add_bf16(&mut self, name: &str, shape: Vec<usize>, vals: &[f32]) {
                let off = self.gguf_sec.len();
                for &v in vals {
                    self.gguf_sec.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
                }
                let bytes = vals.len() * 2;
                self.gguf_sec.resize(self.gguf_sec.len().next_multiple_of(64), 0);
                self.tens.insert(name.into(), serde_json::json!({
                    "type_id": 30, "shape": shape, "offset": off, "bytes": bytes
                }));
            }
        }
        let mut sb = SecBuf { gguf_sec: Vec::new(), tens: serde_json::Map::new() };

        // Global
        sb.add_bf16("token_embd", vec![h, 4], &vec![1.0; 4 * h]);
        sb.add_bf16("output", vec![h, 4], &vec![1.0; 4 * h]);
        sb.add_f32("output_norm", vec![h], &vec![1.0; h]);
        sb.add_f32("readout", vec![3], &[0.0, 0.0, 0.0]); // crate::cpu::ops::sigmoid(0) = 0.5

        // Sublayer 0 (GDP)
        sb.add_f32("blk.0.attn_norm", vec![h], &vec![1.0; h]);
        sb.add_f32("blk.0.attn_read", vec![3], &[0.0, 0.0, 0.0]);
        sb.add_f32("blk.0.attn_write", vec![3], &[0.0, 0.0, 0.0]); // 2 * crate::cpu::ops::sigmoid(0) = 1.0
        sb.add_f32("blk.0.attn_retain", vec![3], &[0.0, 0.0, 0.0]); // 1 - 0.5 * crate::cpu::ops::sigmoid(0) = 0.75

        // gdp_in rows: conv_q (8) + conv_k (24) + conv_v (24) + gdp_out (8) = 64 rows x 32 cols.
        // Tag each k row (hi, gi, ki) with value (hi*100 + gi*10 + ki) to verify (H,3,K) -> (3,H,K)!
        let mut gdp_in = vec![0.0f32; (conv_q + conv_k + conv_v + gdp_out) * h];
        for hi in 0..gdp_h {
            for gi in 0..gdp_n {
                for ki in 0..gdp_k {
                    let src_row = conv_q + (hi * gdp_n + gi) * gdp_k + ki;
                    gdp_in[src_row * h] = (hi * 100 + gi * 10 + ki) as f32;
                }
            }
        }
        sb.add_f32("blk.0.gdp_in", vec![h, conv_q + conv_k + conv_v + gdp_out], &gdp_in);
        // gdp_ab rows: gdp_h (2) + gdp_h * gdp_n (6) = 8 rows x 32 cols.
        let mut gdp_ab = vec![0.0f32; (gdp_h + gdp_h * gdp_n) * h];
        for hi in 0..gdp_h {
            for gi in 0..gdp_n {
                let src_row = gdp_h + hi * gdp_n + gi;
                gdp_ab[src_row * h] = (hi * 10 + gi) as f32;
            }
        }
        sb.add_f32("blk.0.gdp_ab", vec![h, gdp_h + gdp_h * gdp_n], &gdp_ab);
        sb.add_f32("blk.0.gdp_conv", vec![gdp_conv, conv_q + conv_k + conv_v], &vec![1.0; gdp_conv * (conv_q + conv_k + conv_v)]);
        sb.add_f32("blk.0.gdp_a_log", vec![gdp_h], &[0.0, 1.0]); // -exp(0) = -1.0, -exp(1) = -e
        sb.add_f32("blk.0.gdp_dt_bias", vec![gdp_h], &[0.0, 0.0]);
        sb.add_f32("blk.0.gdp_norm", vec![gdp_out], &vec![1.0; gdp_out]);
        sb.add_f32("blk.0.gdp_out", vec![gdp_out, h], &vec![1.0; gdp_out * h]);

        // Sublayer 1 (SDSA + MoE)
        sb.add_f32("blk.1.attn_norm", vec![h], &vec![1.0; h]);
        sb.add_f32("blk.1.attn_read", vec![3], &[0.0; 3]);
        sb.add_f32("blk.1.attn_write", vec![3], &[0.0; 3]);
        sb.add_f32("blk.1.attn_retain", vec![3], &[0.0; 3]);
        // attn_qkv: q_rows(8) + head_dim(4) + head_dim(4) = 16 rows x 32 cols
        sb.add_f32("blk.1.attn_qkv", vec![h, 16], &vec![1.0; 16 * h]);
        sb.add_f32("blk.1.attn_out", vec![8, h], &vec![1.0; 8 * h]);
        sb.add_f32("blk.1.idx_q", vec![h, 8], &vec![1.0; 8 * h]);
        // idx_kw padded to 16 rows (idx_dim=4 + idx_heads=2 + 10 pad)
        sb.add_bf16("blk.1.idx_kw", vec![h, 16], &vec![2.0; 16 * h]);
        sb.add_f32("blk.1.idx_q_norm", vec![h], &vec![1.0; h]);
        sb.add_f32("blk.1.idx_q_norm_b", vec![h], &vec![0.0; h]);
        sb.add_f32("blk.1.idx_k_norm", vec![4], &vec![1.0; 4]);
        sb.add_f32("blk.1.idx_k_norm_b", vec![4], &vec![0.0; 4]);
        sb.add_f32("blk.1.ffn_norm", vec![h], &vec![1.0; h]);
        sb.add_f32("blk.1.ffn_read", vec![3], &[0.0; 3]);
        sb.add_f32("blk.1.ffn_write", vec![3], &[0.0; 3]);
        sb.add_f32("blk.1.ffn_retain", vec![3], &[0.0; 3]);
        sb.add_f32("blk.1.moe_read", vec![3], &[0.0; 3]);
        sb.add_f32("blk.1.moe_norm", vec![h], &vec![1.0; h]);
        sb.add_bf16("blk.1.moe_router", vec![h, 2], &vec![1.0; 2 * h]);
        sb.add_f32("blk.1.moe_router_bias", vec![2], &[0.0, 0.0]);
        sb.add_bf16("blk.1.moe_lat_down", vec![h, 32], &vec![1.0; 32 * h]);
        sb.add_f32("blk.1.moe_lat_norm", vec![32], &vec![1.0; 32]);
        sb.add_bf16("blk.1.moe_lat_up", vec![32, h], &vec![1.0; 32 * h]);
        sb.add_f32("blk.1.shexp_up", vec![h, 32], &vec![1.0; 32 * h]);
        sb.add_f32("blk.1.shexp_down", vec![32, h], &vec![1.0; 32 * h]);
        let (gguf_sec, tens) = (sb.gguf_sec, sb.tens);

        // 2-role MXFP4 experts for MoE layer 0 (latent=32, ff_exp=32, n_expert=2): 32 * 17 = 544 B each -> blob = 1088 B.
        let up_bytes = 32 * 17;
        let blob_bytes = 2 * up_bytes;
        let mut exp_sec = vec![0u8; 2 * blob_bytes];
        exp_sec[0] = 77;
        exp_sec[up_bytes] = 88;
        exp_sec[blob_bytes] = 99;
        exp_sec[blob_bytes + up_bytes] = 111;
        let exp_layout = format!(
            "# experts v6: layer gu_type d_type offset blob_bytes (n_expert 2, total {}; blob [up | down], no gate)\n0 39 39 0 {blob_bytes}\n",
            2 * blob_bytes
        );

        let meta = serde_json::json!({
            "format": "basalt",
            "version": 2,
            "arch": "mistral5",
            "gguf_kv": {
                "general.architecture": "mistral5",
                "mistral5.layer_pattern": "M*E",
                "mistral5.embedding_length": h,
                "mistral5.feed_forward_length": 64,
                "mistral5.context_length": 1024,
                "mistral5.vocab_size": 4,
                "mistral5.attention.layer_norm_rms_epsilon": 1e-5,
                "mistral5.attention.indexer.layer_norm_epsilon": 1e-6,
                "mistral5.attention.head_count": 2,
                "mistral5.attention.key_length": 4,
                "mistral5.attention.indexer.head_count": 2,
                "mistral5.attention.indexer.key_length": 4,
                "mistral5.attention.indexer.top_k": 8,
                "mistral5.gdp.head_count": gdp_h,
                "mistral5.gdp.key_length": gdp_k,
                "mistral5.gdp.value_length": gdp_v,
                "mistral5.gdp.householder_count": gdp_n,
                "mistral5.gdp.conv_kernel": gdp_conv,
                "mistral5.residual.stream_count": 3,
                "mistral5.residual.max_forget": 0.5,
                "mistral5.expert_count": 2,
                "mistral5.expert_used_count": 1,
                "mistral5.expert_shared_count": 1,
                "mistral5.expert_feed_forward_length": 32,
                "mistral5.expert_latent_length": 32,
                "mistral5.expert_weights_scale": 1.0,
                "tokenizer.ggml.model": "gpt2",
                "tokenizer.ggml.pre": "mistral5",
            },
            "tensors": tens,
        });

        let mut b = BasaltBuilder::new();
        b.add("meta", 0, serde_json::to_vec(&meta).unwrap());
        b.add("gguf", 0, gguf_sec);
        b.add("experts", 0, exp_sec);
        b.add("experts.layout", 0, exp_layout.into_bytes());
        b.add("tokenizer/vocab.json", 0, br#"["<s>","</s>","a","b"]"#.to_vec());
        b.add("tokenizer/token_type.json", 0, b"[3,3,1,1]".to_vec());
        b.add("tokenizer/merges.txt", 0, b"a b\n".to_vec());
        b.write_v2(&path);

        let g = Gguf::open(&path).unwrap();
        assert_eq!(g.get("general.architecture").unwrap().as_str(), Some("nemochonk"));
        assert_eq!(g.get("tokenizer.ggml.pre").unwrap().as_str(), Some("tekken-num3"));
        assert_eq!(g.get("nemochonk.block_count").unwrap().as_u64(), Some(2));
        assert_eq!(g.get("tokenizer.ggml.tokens").unwrap().as_arr().unwrap().len(), 4);

        // Verify wide-residual port math: read=0.5, write=1.0, mix=diag(0.75).
        let mix_b = g.bytes(g.tensors.get("blk.0.hc_attn_mix.weight").unwrap());
        let mix: Vec<f32> = mix_b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(mix, vec![0.75, 0.0, 0.0, 0.0, 0.75, 0.0, 0.0, 0.0, 0.75]);

        // Verify ssm_a = -exp(gdp_a_log)
        let sa_b = g.bytes(g.tensors.get("blk.0.ssm_a.weight").unwrap());
        let sa: Vec<f32> = sa_b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        assert!((sa[0] + 1.0).abs() < 1e-6);
        assert!((sa[1] + 1.0f32.exp()).abs() < 1e-5);

        // Verify attn_k permutation (H,3,K) -> (3,H,K): at dst (gi=2, hi=1, ki=3), value must be 123.0!
        let ak_b = g.bytes(g.tensors.get("blk.0.attn_k.weight").unwrap());
        let dst_row = (2 * gdp_h + 1) * gdp_k + 3;
        let val = f32::from_le_bytes(ak_b[dst_row * h * 4..dst_row * h * 4 + 4].try_into().unwrap());
        assert_eq!(val, 123.0);

        // Verify ssm_beta permutation (H,3) -> (3,H): at dst (gi=2, hi=1), value must be 12.0!
        let sb_b = g.bytes(g.tensors.get("blk.0.ssm_beta.weight").unwrap());
        let b_row = 2 * gdp_h + 1;
        let bval = f32::from_le_bytes(sb_b[b_row * h * 4..b_row * h * 4 + 4].try_into().unwrap());
        assert_eq!(bval, 12.0);

        // Verify 2-role strided MXFP4 experts on block 1
        let ue = crate::tensor::mat::Mat::load_host(&g, "blk.1.ffn_up_exps.weight").unwrap();
        let de = crate::tensor::mat::Mat::load_host(&g, "blk.1.ffn_down_exps.weight").unwrap();
        assert_eq!(ue.expert_host(0, 2).data[0], 77);
        assert_eq!(de.expert_host(0, 2).data[0], 88);
        assert_eq!(ue.expert_host(1, 2).data[0], 99);
        assert_eq!(de.expert_host(1, 2).data[0], 111);

        // Verify SDSA idx_kw unpadded split
        assert_eq!(g.tensors.get("blk.1.indexer.attn_k.weight").unwrap().dims, vec![h as u64, 4]);
        assert_eq!(g.tensors.get("blk.1.indexer.proj.weight").unwrap().dims, vec![h as u64, 2]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn basalt_embedded_mmproj_and_drafter_gguf_open_zero_copy() {
        let dir = temp_dir("embedded_sidecars");
        // Build a minimal valid CLIP mmproj GGUF in memory.
        let mut kvs = Vec::new();
        let w_s = |b: &mut Vec<u8>, s: &str| {
            b.extend((s.len() as u64).to_le_bytes());
            b.extend(s.as_bytes());
        };
        let mut n_kv = 0u64;
        let mut kv_str = |k: &str, v: &str| {
            w_s(&mut kvs, k);
            kvs.extend(8u32.to_le_bytes());
            w_s(&mut kvs, v);
            n_kv += 1;
        };
        kv_str("general.architecture", "clip");
        kv_str("general.type", "mmproj");
        kv_str("clip.projector_type", "qwen3vl_merger");
        drop(kv_str);
        for (k, v) in [
            ("clip.vision.embedding_length", 64u32),
            ("clip.vision.attention.head_count", 2),
            ("clip.vision.block_count", 1),
            ("clip.vision.feed_forward_length", 128),
            ("clip.vision.image_size", 28),
            ("clip.vision.patch_size", 14),
            ("clip.vision.projection_dim", 64),
        ] {
            w_s(&mut kvs, k);
            kvs.extend(4u32.to_le_bytes());
            kvs.extend(v.to_le_bytes());
            n_kv += 1;
        }
        w_s(&mut kvs, "clip.vision.attention.layer_norm_epsilon");
        kvs.extend(6u32.to_le_bytes());
        kvs.extend(1e-6f32.to_le_bytes());
        n_kv += 1;
        for k in ["clip.vision.image_mean", "clip.vision.image_std"] {
            w_s(&mut kvs, k);
            kvs.extend(9u32.to_le_bytes());
            kvs.extend(6u32.to_le_bytes());
            kvs.extend(3u64.to_le_bytes());
            for _ in 0..3 {
                kvs.extend(0.5f32.to_le_bytes());
            }
            n_kv += 1;
        }

        let mut mm_bytes = Vec::new();
        mm_bytes.extend(b"GGUF");
        mm_bytes.extend(3u32.to_le_bytes());
        mm_bytes.extend(1u64.to_le_bytes()); // 1 tensor
        mm_bytes.extend(n_kv.to_le_bytes());
        mm_bytes.extend(&kvs);
        w_s(&mut mm_bytes, "v.post_ln.weight");
        mm_bytes.extend(1u32.to_le_bytes()); // ndims
        mm_bytes.extend(64u64.to_le_bytes());
        mm_bytes.extend(0u32.to_le_bytes()); // F32
        mm_bytes.extend(0u64.to_le_bytes()); // offset
        let aligned = mm_bytes.len().next_multiple_of(32);
        mm_bytes.resize(aligned, 0);
        for _ in 0..64 {
            mm_bytes.extend(1.0f32.to_le_bytes());
        }

        let pack_path = dir.join("with_mm.basalt");
        let meta = serde_json::json!({
            "format": "basalt",
            "version": 2,
            "gguf_kv": { "general.architecture": "qwen35" },
            "tensors": {}
        });
        let mut b = BasaltBuilder::new();
        b.add("meta", 0, serde_json::to_vec(&meta).unwrap());
        b.add("vision/mmproj", 0, mm_bytes.clone());
        b.add("dspark/gguf", 0, mm_bytes);
        b.write_v2(&pack_path);

        assert_eq!(crate::vision::embedded(&pack_path), Some(pack_path.clone()));
        let clip = crate::vision::mmproj::ClipModel::open(&pack_path).unwrap();
        assert_eq!(clip.cfg.projection_dim, 64);
        assert!(clip.has("v.post_ln.weight"));

        let head = Gguf::head(&pack_path).unwrap();
        let (dp, doff, dlen) = head.embedded_drafter.as_ref().unwrap();
        let draft_g = Gguf::open_embedded_gguf(dp, *doff, *dlen).unwrap();
        assert!(draft_g.tensors.contains_key("v.post_ln.weight"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn basalt_v8_exl3_mistral5_mixed_width_experts_split_dense_and_pixtral_vision() {
        let dir = temp_dir("v8_exl3_mistral5");
        let path = dir.join("mini-exl3-v8.basalt");

        // All EXL3 dims must be multiples of 128.
        // Pattern "M*E": block 0 = GDP (no FFN), block 1 = SDSA + MoE with 3 mixed-width EXL3 experts (K4, K5, K6).
        let h = 128usize;
        let gdp_h = 2usize;
        let gdp_k = 64usize; // conv_q = 128, conv_k = 384, conv_v = 384, gdp_out = 128
        let gdp_v = 64usize;
        let gdp_n = 3usize;
        let gdp_conv = 4usize;
        let conv_q = gdp_h * gdp_k;
        let conv_k = gdp_h * gdp_n * gdp_k;
        let conv_v = gdp_h * gdp_n * gdp_v;
        let gdp_out = gdp_h * gdp_v;
        let n_head = 2usize;
        let head_dim = 128usize; // q_rows = 256, k_rows = 128, v_rows = 128
        let latent = 128usize;
        let ff_exp = 128usize;
        let n_expert = 3usize;

        let make_exl3_blob = |cols: usize, rows: usize, k2: u8, seed: u8| -> Vec<u8> {
            let tr_len = crate::quant::exl3::trellis_bytes(cols, rows, k2);
            let mut b = vec![0u8; tr_len + 2 * (cols + rows)];
            for (i, v) in b[..tr_len].iter_mut().enumerate() {
                *v = seed.wrapping_add((i * 37 + 13) as u8);
            }
            for i in 0..cols {
                let s = half::f16::from_f32(0.01 * ((i % 5) as f32 + 1.0));
                b[tr_len + 2 * i..tr_len + 2 * i + 2].copy_from_slice(&s.to_le_bytes());
            }
            for i in 0..rows {
                let s = half::f16::from_f32(1.0);
                let o = tr_len + 2 * cols + 2 * i;
                b[o..o + 2].copy_from_slice(&s.to_le_bytes());
            }
            b
        };

        struct GSec {
            buf: Vec<u8>,
            tens: serde_json::Map<String, serde_json::Value>,
        }
        impl GSec {
            fn add_raw(&mut self, name: &str, ty_name: &str, ty_id: u32, shape: Vec<usize>, bytes: &[u8]) {
                let off = self.buf.len();
                self.buf.extend_from_slice(bytes);
                self.buf.resize(self.buf.len().next_multiple_of(64), 0);
                self.tens.insert(name.into(), serde_json::json!({
                    "type": ty_name, "type_id": ty_id, "shape": shape, "offset": off, "bytes": bytes.len()
                }));
            }
            fn add_f32(&mut self, name: &str, shape: Vec<usize>, vals: &[f32]) {
                let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                self.add_raw(name, "F32", 0, shape, &raw);
            }
            fn add_bf16(&mut self, name: &str, shape: Vec<usize>, vals: &[f32]) {
                let raw: Vec<u8> = vals.iter().flat_map(|v| half::bf16::from_f32(*v).to_le_bytes()).collect();
                self.add_raw(name, "BF16", 30, shape, &raw);
            }
        }
        let mut gs = GSec { buf: Vec::new(), tens: serde_json::Map::new() };

        // Global
        gs.add_bf16("token_embd", vec![h, 128], &vec![0.5; 128 * h]);
        let out_exl3 = make_exl3_blob(h, 128, 12, 7);
        gs.add_raw("output", "EXL3_K12", 172, vec![h, 128], &out_exl3);
        gs.add_f32("output_norm", vec![h], &vec![1.0; h]);
        gs.add_f32("readout", vec![3], &[0.0; 3]);

        // Block 0: GDP with split EXL3_K10 `gdp_in.0..3` and EXL3_K12 `gdp_out`.
        gs.add_f32("blk.0.attn_norm", vec![h], &vec![1.0; h]);
        gs.add_f32("blk.0.attn_read", vec![3], &[0.0; 3]);
        gs.add_f32("blk.0.attn_write", vec![3], &[0.0; 3]);
        gs.add_f32("blk.0.attn_retain", vec![3], &[0.0; 3]);
        gs.add_raw("blk.0.gdp_in.0", "EXL3_K10", 170, vec![h, conv_q], &make_exl3_blob(h, conv_q, 10, 1));
        gs.add_raw("blk.0.gdp_in.1", "EXL3_K10", 170, vec![h, conv_k], &make_exl3_blob(h, conv_k, 10, 2));
        gs.add_raw("blk.0.gdp_in.2", "EXL3_K10", 170, vec![h, conv_v], &make_exl3_blob(h, conv_v, 10, 3));
        gs.add_raw("blk.0.gdp_in.3", "EXL3_K10", 170, vec![h, gdp_out], &make_exl3_blob(h, gdp_out, 10, 4));
        gs.add_bf16("blk.0.gdp_ab", vec![h, gdp_h + gdp_h * gdp_n], &vec![0.1; (gdp_h + gdp_h * gdp_n) * h]);
        gs.add_f32("blk.0.gdp_conv", vec![gdp_conv, conv_q + conv_k + conv_v], &vec![1.0; gdp_conv * (conv_q + conv_k + conv_v)]);
        gs.add_f32("blk.0.gdp_a_log", vec![gdp_h], &[0.0; 2]);
        gs.add_f32("blk.0.gdp_dt_bias", vec![gdp_h], &[0.0; 2]);
        gs.add_f32("blk.0.gdp_norm", vec![gdp_out], &vec![1.0; gdp_out]);
        gs.add_raw("blk.0.gdp_out", "EXL3_K12", 172, vec![gdp_out, h], &make_exl3_blob(gdp_out, h, 12, 5));

        // Block 1: SDSA (split EXL3_K12 `attn_qkv.0..2`) + MoE (EXL3_K8 `shexp_up`/`down` + mixed EXL3 experts).
        gs.add_f32("blk.1.attn_norm", vec![h], &vec![1.0; h]);
        gs.add_f32("blk.1.attn_read", vec![3], &[0.0; 3]);
        gs.add_f32("blk.1.attn_write", vec![3], &[0.0; 3]);
        gs.add_f32("blk.1.attn_retain", vec![3], &[0.0; 3]);
        gs.add_raw("blk.1.attn_qkv.0", "EXL3_K12", 172, vec![h, n_head * head_dim], &make_exl3_blob(h, n_head * head_dim, 12, 6));
        gs.add_raw("blk.1.attn_qkv.1", "EXL3_K12", 172, vec![h, head_dim], &make_exl3_blob(h, head_dim, 12, 7));
        gs.add_raw("blk.1.attn_qkv.2", "EXL3_K12", 172, vec![h, head_dim], &make_exl3_blob(h, head_dim, 12, 8));
        gs.add_raw("blk.1.attn_out", "EXL3_K12", 172, vec![n_head * head_dim, h], &make_exl3_blob(n_head * head_dim, h, 12, 9));
        gs.add_bf16("blk.1.idx_q", vec![h, 16], &vec![0.1; 16 * h]);
        gs.add_bf16("blk.1.idx_kw", vec![h, 16], &vec![0.1; 16 * h]);
        gs.add_f32("blk.1.idx_q_norm", vec![h], &vec![1.0; h]);
        gs.add_f32("blk.1.idx_q_norm_b", vec![h], &vec![0.0; h]);
        gs.add_f32("blk.1.idx_k_norm", vec![8], &vec![1.0; 8]);
        gs.add_f32("blk.1.idx_k_norm_b", vec![8], &vec![0.0; 8]);
        gs.add_f32("blk.1.ffn_norm", vec![h], &vec![1.0; h]);
        gs.add_f32("blk.1.ffn_read", vec![3], &[0.0; 3]);
        gs.add_f32("blk.1.ffn_write", vec![3], &[0.0; 3]);
        gs.add_f32("blk.1.ffn_retain", vec![3], &[0.0; 3]);
        gs.add_f32("blk.1.moe_read", vec![3], &[0.0; 3]);
        gs.add_f32("blk.1.moe_norm", vec![h], &vec![1.0; h]);
        gs.add_bf16("blk.1.moe_router", vec![h, n_expert], &vec![0.1; n_expert * h]);
        gs.add_f32("blk.1.moe_router_bias", vec![n_expert], &vec![0.0; n_expert]);
        gs.add_bf16("blk.1.moe_lat_down", vec![h, latent], &vec![0.1; latent * h]);
        gs.add_f32("blk.1.moe_lat_norm", vec![latent], &vec![1.0; latent]);
        gs.add_bf16("blk.1.moe_lat_up", vec![latent, h], &vec![0.1; latent * h]);
        gs.add_raw("blk.1.shexp_up", "EXL3_K8", 168, vec![h, ff_exp], &make_exl3_blob(h, ff_exp, 8, 10));
        gs.add_raw("blk.1.shexp_down", "EXL3_K8", 168, vec![ff_exp, h], &make_exl3_blob(ff_exp, h, 8, 11));

        // Embedded Pixtral vision (1 layer, W=64, F=128)
        let vw = 64usize;
        let vf = 128usize;
        gs.add_bf16("v.patch_embd", vec![14, 14, 3, vw], &vec![0.1; 14 * 14 * 3 * vw]);
        gs.add_f32("v.ln_pre", vec![vw], &vec![1.0; vw]);
        gs.add_f32("v.blk.0.attn_norm", vec![vw], &vec![1.0; vw]);
        gs.add_f32("v.blk.0.ffn_norm", vec![vw], &vec![1.0; vw]);
        gs.add_bf16("v.blk.0.attn_qkv", vec![vw, 3 * vw], &vec![0.1; 3 * vw * vw]);
        gs.add_bf16("v.blk.0.attn_out", vec![vw, vw], &vec![0.1; vw * vw]);
        gs.add_bf16("v.blk.0.ffn_gate_up", vec![vw, 2 * vf], &vec![0.1; 2 * vf * vw]);
        gs.add_bf16("v.blk.0.ffn_down", vec![vf, vw], &vec![0.1; vw * vf]);
        gs.add_f32("v.pre_proj_norm", vec![vw], &vec![1.0; vw]);
        gs.add_bf16("v.merger", vec![4 * vw, vw], &vec![0.1; 4 * vw * vw]);
        gs.add_bf16("v.adapter_in", vec![vw, h], &vec![0.1; h * vw]);
        gs.add_bf16("v.adapter_out", vec![h, h], &vec![0.1; h * h]);

        // Build mixed-width EXL3 v8 expert section: expert 0 = K4/K4, expert 1 = K5/K5, expert 2 = K6/K4!
        let exp_specs = [(4u8, 4u8), (5u8, 5u8), (6u8, 4u8)];
        let mut exp_sec = Vec::new();
        let mut exp_lines = Vec::new();
        let mut max_blob = 0usize;
        let mut ref_up_blobs = Vec::new();
        let mut ref_dn_blobs = Vec::new();
        for (e, &(ku, kd)) in exp_specs.iter().enumerate() {
            let up_full = make_exl3_blob(latent, ff_exp, ku, 40 + e as u8);
            let dn_full = make_exl3_blob(ff_exp, latent, kd, 80 + e as u8);
            let up_tr = crate::quant::exl3::trellis_bytes(latent, ff_exp, ku);
            let dn_tr = crate::quant::exl3::trellis_bytes(ff_exp, latent, kd);
            let mut blob = Vec::new();
            blob.extend_from_slice(&up_full[..up_tr]);
            blob.extend_from_slice(&dn_full[..dn_tr]);
            blob.extend_from_slice(&up_full[up_tr..]); // suh_u + svh_u
            blob.extend_from_slice(&dn_full[dn_tr..]); // suh_d + svh_d
            max_blob = max_blob.max(blob.len());
            exp_lines.push(format!("e 0 {e} {} {} {} {}", 160 + ku as u32, 160 + kd as u32, 160 + ku as u32, blob.len()));
            exp_sec.extend_from_slice(&blob);
            ref_up_blobs.push((ku, up_full));
            ref_dn_blobs.push((kd, dn_full));
        }
        let mut lay_text = format!(
            "# experts v8: layer gu_type d_type offset slot_bytes up_type (n_expert {n_expert}, total {}; blob [up | down | suh_u svh_u suh_d svh_d], gateless EXL3 mul1)\n0 166 165 0 {max_blob} 166\n",
            exp_sec.len()
        );
        for l in exp_lines {
            lay_text.push_str(&l);
            lay_text.push('\n');
        }

        // A uniform-width MTP group follows the mixed-width target.
        let slot = ref_up_blobs[0].1.len() + ref_dn_blobs[0].1.len();
        lay_text.push_str(&format!("1 164 164 {} {slot} 164\n", exp_sec.len()));
        for _ in 0..n_expert { exp_sec.extend_from_within(..slot); }
        gs.add_raw("mtp.eh_proj", "MXFP8", 46, vec![2*h, h], &vec![0; 2*h*h/128*132]);
        gs.add_bf16("mtp.attn_qkv", vec![h, 4*h], &vec![1.; 4*h*h]);
        gs.add_bf16("mtp.idx_kw", vec![h, 16], &vec![1.; 16*h]);

        let meta = serde_json::json!({
            "format": "basalt",
            "version": 2,
            "arch": "mistral5",
            "exl3_codebook": "mul1",
            "gguf_kv": {
                "general.architecture": "mistral5",
                "mistral5.layer_pattern": "M*E",
                "mistral5.embedding_length": h,
                "mistral5.feed_forward_length": 256,
                "mistral5.context_length": 1024,
                "mistral5.vocab_size": 128,
                "mistral5.attention.layer_norm_rms_epsilon": 1e-5,
                "mistral5.attention.indexer.layer_norm_epsilon": 1e-6,
                "mistral5.attention.head_count": n_head,
                "mistral5.attention.key_length": head_dim,
                "mistral5.attention.indexer.head_count": 2,
                "mistral5.attention.indexer.key_length": 8,
                "mistral5.attention.indexer.top_k": 8,
                "mistral5.gdp.head_count": gdp_h,
                "mistral5.gdp.key_length": gdp_k,
                "mistral5.gdp.value_length": gdp_v,
                "mistral5.gdp.householder_count": gdp_n,
                "mistral5.gdp.conv_kernel": gdp_conv,
                "mistral5.residual.stream_count": 3,
                "mistral5.residual.max_forget": 0.1,
                "mistral5.expert_count": n_expert,
                "mistral5.expert_used_count": 2,
                "mistral5.expert_shared_count": 1,
                "mistral5.expert_feed_forward_length": ff_exp,
                "mistral5.expert_latent_length": latent,
                "mistral5.expert_weights_scale": 1.0,
                "mistral5.vision.block_count": 1,
                "mistral5.vision.embedding_length": vw,
                "mistral5.vision.feed_forward_length": vf,
                "mistral5.vision.head_count": 2,
                "mistral5.vision.patch_size": 14,
                "mistral5.vision.image_size": 28,
                "mistral5.vision.spatial_merge_size": 2,
                "mistral5.vision.rope.freq_base": 10000.0,
                "tokenizer.ggml.model": "gpt2",
                "tokenizer.ggml.pre": "mistral5",
            },
            "tensors": gs.tens,
        });

        let mut b = BasaltBuilder::new();
        b.add("meta", 0, serde_json::to_vec(&meta).unwrap());
        b.add("gguf", 0, gs.buf);
        b.add("experts", 0, exp_sec);
        b.add("experts.layout", 0, lay_text.into_bytes());
        b.write_v2(&path);

        // 1. Open full model and verify dense EXL3 unpacked to Q8_0 and mixed EXL3 experts execute bit-accurately!
        let g = Gguf::open(&path).unwrap();
        assert_eq!(g.get("general.architecture").unwrap().as_str(), Some("nemochonk"));
        assert_eq!(g.tensors.get("output.weight").unwrap().ty, GGML_TYPE_Q8_0);
        assert_eq!(g.tensors.get("blk.0.attn_q.weight").unwrap().ty, GGML_TYPE_Q8_0);
        assert_eq!(g.tensors.get("blk.1.attn_q.weight").unwrap().ty, GGML_TYPE_Q8_0);
        assert_eq!(g.tensors.get("blk.1.ffn_up_exps.weight").unwrap().ty, GGML_TYPE_EXL3);
        assert_eq!(g.tensors.get("blk.1.ffn_down_exps.weight").unwrap().ty, GGML_TYPE_EXL3);

        assert_eq!(g.tensors["mtp.eh_proj"].ty, GGML_TYPE_MXFP8);
        assert_eq!(g.tensors["mtp.q"].dims, [128, 256]);
        assert_eq!(g.tensors["mtp.proj"].dims, [128, 2]);
        assert_eq!(g.tensors["mtp.v"].offset - g.tensors["mtp.k"].offset, 128 * 128 * 2);
        let draft = crate::tensor::mat::Mat::load_host(&g, "blk.2.ffn_up_exps.weight").unwrap();
        assert_eq!(crate::files::gguf::exl3_slice(draft.expert_host(2, n_expert).data).unwrap().k2, 4);

        let ue = crate::tensor::mat::Mat::load_host(&g, "blk.1.ffn_up_exps.weight").unwrap();
        let de = crate::tensor::mat::Mat::load_host(&g, "blk.1.ffn_down_exps.weight").unwrap();
        let x: Vec<f32> = (0..latent).map(|i| ((i as f32) * 0.23).sin()).collect();

        // Check every mixed-width expert (K4/K4, K5/K5, K6/K4) via both Mat::matvec and batched matvec_many_cpu!
        let mut batch_up = Vec::new();
        let mut batch_in = Vec::new();
        for e in 0..n_expert {
            let mu = ue.expert_host(e, n_expert);
            let md = de.expert_host(e, n_expert);
            let mut yu = vec![0.0f32; ff_exp];
            let mut yd = vec![0.0f32; latent];
            mu.matvec(&x, &mut yu);
            md.matvec(&yu, &mut yd);

            let (ku, ref_u) = &ref_up_blobs[e];
            let (kd, ref_d) = &ref_dn_blobs[e];
            let wu = crate::quant::exl3::unpack_dense_to_f32(ref_u, *ku, latent, ff_exp).unwrap();
            let wd = crate::quant::exl3::unpack_dense_to_f32(ref_d, *kd, ff_exp, latent).unwrap();
            let yu_ref: Vec<f32> = (0..ff_exp).map(|r| (0..latent).map(|c| wu[r * latent + c] * x[c]).sum()).collect();
            let yd_ref: Vec<f32> = (0..latent).map(|r| (0..ff_exp).map(|c| wd[r * ff_exp + c] * yu_ref[c]).sum()).collect();
            let err_u = yu.iter().zip(&yu_ref).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let err_d = yd.iter().zip(&yd_ref).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            // The CPU kernels leave out the codebook's rounding to fp16.
            let peak = |y: &[f32]| y.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            assert!(err_u < 1e-3 * peak(&yu_ref), "expert {e} up max_err={err_u}");
            assert!(err_d < 1e-3 * peak(&yd_ref), "expert {e} down max_err={err_d}");
            batch_up.push(mu);
            batch_in.push(x.as_slice());
        }
        // Verify batched matvec_many_cpu matches single-expert matvec
        let batched = crate::tensor::mat::matvec_many_cpu(&batch_up, &batch_in).expect("EXL3 batch path");
        for e in 0..n_expert {
            let mut single = vec![0.0f32; ff_exp];
            batch_up[e].matvec(&x, &mut single);
            let err = batched[e * ff_exp..(e + 1) * ff_exp].iter().zip(&single).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(err < 1e-5, "batched EXL3 expert {e} err={err}");
        }

        // The dense projections kept as stored: the same products up to Q8_0's rounding, k and v in the adapted row order.
        let n = Gguf::open_with_moe_options(&path, crate::files::gguf::MoeOptions { exl3_dense: true, ..Default::default() }).unwrap();
        let mut native = 0;
        for (name, t) in g.tensors.iter().filter(|(_, t)| t.ty == GGML_TYPE_Q8_0) {
            let nt = &n.tensors[name];
            assert_eq!(nt.dims, t.dims, "{name}");
            if nt.ty != GGML_TYPE_EXL3 { continue; }
            native += 1;
            let (a, b) = (crate::tensor::mat::Mat::load_host(&g, name).unwrap(), crate::tensor::mat::Mat::load_host(&n, name).unwrap());
            let x: Vec<f32> = (0..a.cols).map(|i| (i as f32 * 0.37).cos()).collect();
            let (mut ya, mut yb) = (vec![0f32; a.rows], vec![0f32; a.rows]);
            a.matvec(&x, &mut ya);
            b.matvec(&x, &mut yb);
            let err = ya.iter().zip(&yb).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / yb.iter().map(|b| b * b).sum::<f32>();
            assert!(err.sqrt() < 0.02, "{name}: native product differs by {}", err.sqrt());
            let rows = crate::tensor::mat::matvec_rows(&b, &[&x, &x]);
            assert!(rows.iter().zip(yb.iter().chain(&yb)).all(|(a, b)| (a - b).abs() < 1e-4), "{name}: batch");
        }
        for name in ["output", "blk.0.attn_q", "blk.0.attn_k", "blk.0.attn_v", "blk.0.attn_gate", "blk.0.attn_output", "blk.1.attn_q"] {
            assert_eq!(n.tensors[&format!("{name}.weight")].ty, GGML_TYPE_EXL3, "{name}");
        }
        assert!(native >= 7);
        drop(n);

        // The MTP head alone, for a target in another file: the same bytes as in the full open, and no target tensor.
        let head = open_basalt_mtp_only(&path).unwrap();
        assert!(head.tensors.keys().all(|k| k.starts_with("mtp.") || k.starts_with("blk.2.")), "{:?}", head.tensors.keys());
        for name in ["mtp.eh_proj", "mtp.q", "mtp.k", "mtp.v", "mtp.ik", "mtp.proj", "blk.2.ffn_up_exps.weight", "blk.2.ffn_down_exps.weight"] {
            assert_eq!(head.tensors[name].dims, g.tensors[name].dims, "{name}");
            assert!(head.bytes(&head.tensors[name]) == g.bytes(&g.tensors[name]), "{name}");
        }
        let exp = crate::tensor::mat::Mat::load_host(&head, "blk.2.ffn_up_exps.weight").unwrap();
        assert_eq!(crate::files::gguf::exl3_slice(exp.expert_host(2, n_expert).data).unwrap().k2, 4);
        drop(head);

        // 2. Verify embedded Pixtral vision opens fast via ClipModel::open (vision_only path) with all mapped tensors!
        assert_eq!(crate::vision::embedded(&path), Some(path.clone()));
        let clip = crate::vision::mmproj::ClipModel::open(&path).unwrap();
        assert_eq!(clip.cfg.kind, crate::vision::mmproj::ProjectorKind::Pixtral);
        assert_eq!(clip.cfg.projection_dim, h);
        for tname in [
            "v.patch_embd.weight", "v.pre_ln.weight",
            "v.blk.0.ln1.weight", "v.blk.0.ln2.weight",
            "v.blk.0.attn_q.weight", "v.blk.0.attn_k.weight", "v.blk.0.attn_v.weight", "v.blk.0.attn_out.weight",
            "v.blk.0.ffn_gate.weight", "v.blk.0.ffn_up.weight", "v.blk.0.ffn_down.weight",
            "mm.input_norm.weight", "mm.patch_merger.weight", "mm.1.weight", "mm.2.weight",
        ] {
            assert!(clip.has(tname), "missing mapped Pixtral tensor {tname}");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
