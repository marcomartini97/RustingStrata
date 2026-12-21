//! Reader for `.strata` v1.0 / v1.1 model containers (`STRATA\x00\x01`).
//!
//! Layout reference (`Niko1221/Strata` `engine/include/strata/artifact/strata_layout.hpp`,
//! `engine/src/artifact/strata_reader.cpp`, `tools/squant/strata_format.py`):
//! - 4 KiB header frame supporting both `Page4K` (4 KiB aligned, section table at `0x10`) and
//!   `Page16K` (16 KiB aligned, `tile_layout_id` at `0x10`, section table at `0x20`).
//! - 6 fixed sections:
//!   0. ZSTD-compressed JSON manifest (first frame decoded to ignore trailing 16 KiB skippable frames)
//!   1. Contiguous GPU Trunk Arena (`F32`, `BF16`, `F16`, `Q8_ROW`, `S1.25`..`S8_K`)
//!   2. Hot-Engram Seed Cache
//!   3. Expert Directory (`StrataExpertEntry` × N, plus v1.1 `vram_load_order` u16 × N when `flags & 1 != 0`)
//!   4. Rank-Ordered Expert Body Arena (`[sq_xd_dn? | gate_up | down]` in `S_K` codecs)
//!   5. Golden Self-Check Vectors (`sq.selfcheck`)

pub mod sk;

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{Context, bail, ensure};
use memmap2::Mmap;
use rayon::prelude::*;

use crate::gguf::{Backing, Gguf, MoeOptions, TensorInfo, Value};
use crate::strata_fmt::sk::{
    QK_S, SkCode, decode_q8_row, decode_sk_row, fwht64_inplace, quantize_q4_0, quantize_q8_0,
};

fn decode_sk_matrix(code: SkCode, raw: &[u8], rows: usize, cols: usize) -> anyhow::Result<Vec<f32>> {
    ensure!(cols % QK_S == 0, "S_K {} requires cols multiple of {QK_S}, got {cols}", code.name());
    let rb = code.row_bytes(cols);
    let need = rows.checked_mul(rb).context("S_K matrix size overflow")?;
    ensure!(raw.len() >= need, "S_K {} matrix truncated ({} < {need})", code.name(), raw.len());
    let mut out = vec![0.0f32; rows * cols];
    for (r, dst) in out.chunks_exact_mut(cols).enumerate() {
        decode_sk_row(code, &raw[r * rb..(r + 1) * rb], dst)?;
    }
    Ok(out)
}

fn pack_q8_0(vals: &[f32]) -> Vec<u8> {
    let mut out = vec![0u8; (vals.len() / 32) * 34];
    quantize_q8_0(vals, &mut out);
    out
}

fn pack_q4_0(vals: &[f32]) -> Vec<u8> {
    let mut out = vec![0u8; (vals.len() / 32) * 18];
    quantize_q4_0(vals, &mut out);
    out
}

pub const STRATA_MAGIC: &[u8; 8] = b"STRATA\x00\x01";
pub const HEADER_FRAME_BYTES: usize = 4096;
pub const NUM_SECTIONS: usize = 6;
const SECTION_ENTRY_BYTES: usize = 64;
const EXPERT_ENTRY_BYTES: usize = 32;

const GGML_TYPE_F32: u32 = 0;
const GGML_TYPE_F16: u32 = 1;
const GGML_TYPE_Q4_0: u32 = 2;
const GGML_TYPE_Q8_0: u32 = 8;
const GGML_TYPE_BF16: u32 = 30;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StrataLayout {
    Page4K,
    Page16K,
}

impl StrataLayout {
    pub const fn page_align(self) -> u64 {
        match self {
            StrataLayout::Page4K => 4096,
            StrataLayout::Page16K => 16384,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StrataProfile {
    Tiered = 0,
    Unified = 1,
    EngramShard = 2,
    VisionShard = 3,
}

impl StrataProfile {
    pub fn from_u16(v: u16) -> anyhow::Result<Self> {
        Ok(match v {
            0 => Self::Tiered,
            1 => Self::Unified,
            2 => Self::EngramShard,
            3 => Self::VisionShard,
            _ => bail!("unknown .strata profile {v}"),
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct StrataSectionEntry {
    pub file_offset: u64,
    pub byte_length: u64,
    pub sha256: [u8; 32],
    pub section_id: u32,
    pub flags: u32,
}

#[derive(Clone, Debug)]
pub struct StrataHeader {
    pub layout: StrataLayout,
    pub flags: u32,
    pub format_minor: u8,
    pub profile: StrataProfile,
    pub tile_layout_id: u16,
    pub sections: [StrataSectionEntry; NUM_SECTIONS],
    pub engram_shard_sha256: [u8; 32],
}

#[derive(Clone, Copy, Debug)]
pub struct StrataExpertEntry {
    pub expert_id: u16,
    pub gu_code_id: u8,
    pub dn_code_id: u8,
    pub cluster_id: u16,
    pub flags: u16,
    pub body_offset: u64,
    pub body_bytes: u32,
    pub dn_offset: u32,
    pub aux_offsets: [u32; 2],
}

/// Fast magic check on the first 8 bytes of a file.
pub fn is_strata_magic(path: &Path) -> bool {
    let Ok(mut f) = File::open(path) else { return false };
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic).is_ok() && &magic == STRATA_MAGIC
}

/// Strict table probe matching `strata_layout.hpp` `probe_table`.
fn probe_table(
    frame: &[u8],
    table_off: usize,
    page_align: u64,
    file_size: u64,
) -> Option<[StrataSectionEntry; NUM_SECTIONS]> {
    let mut secs = [StrataSectionEntry {
        file_offset: 0,
        byte_length: 0,
        sha256: [0u8; 32],
        section_id: 0,
        flags: 0,
    }; NUM_SECTIONS];

    for i in 0..NUM_SECTIONS {
        let b = table_off + i * SECTION_ENTRY_BYTES;
        if b + SECTION_ENTRY_BYTES > frame.len() {
            return None;
        }
        let file_offset = u64::from_le_bytes(frame[b..b + 8].try_into().ok()?);
        let byte_length = u64::from_le_bytes(frame[b + 8..b + 16].try_into().ok()?);
        let mut sha256 = [0u8; 32];
        sha256.copy_from_slice(&frame[b + 16..b + 48]);
        let section_id = u32::from_le_bytes(frame[b + 48..b + 52].try_into().ok()?);
        let flags = u32::from_le_bytes(frame[b + 52..b + 56].try_into().ok()?);
        let reserved = u64::from_le_bytes(frame[b + 56..b + 64].try_into().ok()?);
        if section_id != i as u32 || reserved != 0 {
            return None;
        }
        if byte_length > 0 {
            if file_offset < page_align || file_offset % page_align != 0 {
                return None;
            }
            if file_size != 0 && file_offset.checked_add(byte_length).is_none_or(|e| e > file_size) {
                return None;
            }
        }
        secs[i] = StrataSectionEntry { file_offset, byte_length, sha256, section_id, flags };
    }

    // Section 0 (manifest) must be non-empty.
    if secs[0].byte_length == 0 {
        return None;
    }

    // Check pairwise non-overlap of non-empty sections.
    let mut spans: Vec<(u64, u64)> = secs
        .iter()
        .filter(|s| s.byte_length > 0)
        .map(|s| (s.file_offset, s.file_offset.saturating_add(s.byte_length)))
        .collect();
    spans.sort_unstable();
    for w in spans.windows(2) {
        if w[0].1 > w[1].0 {
            return None;
        }
    }
    Some(secs)
}

/// Parse a 4 KiB `.strata` header frame, auto-detecting `Page4K` vs `Page16K`.
pub fn parse_header_frame(frame: &[u8], file_size: u64, path: &Path) -> anyhow::Result<StrataHeader> {
    ensure!(
        frame.len() >= HEADER_FRAME_BYTES,
        "{}: .strata header truncated ({} < {HEADER_FRAME_BYTES})",
        path.display(),
        frame.len()
    );
    ensure!(&frame[0..8] == STRATA_MAGIC, "{}: not a .strata file", path.display());
    let flags = u32::from_le_bytes(frame[8..12].try_into()?);
    let format_minor = (flags & 0xFF) as u8;
    let profile = StrataProfile::from_u16(u16::from_le_bytes(frame[12..14].try_into()?))?;
    let num_sections = u16::from_le_bytes(frame[14..16].try_into()?);
    ensure!(
        num_sections as usize == NUM_SECTIONS,
        "{}: .strata num_sections {num_sections} != {NUM_SECTIONS}",
        path.display()
    );

    if let Some(sections) = probe_table(frame, 0x10, 4096, file_size) {
        let mut engram_shard_sha256 = [0u8; 32];
        engram_shard_sha256.copy_from_slice(&frame[0x190..0x1B0]);
        return Ok(StrataHeader {
            layout: StrataLayout::Page4K,
            flags,
            format_minor,
            profile,
            tile_layout_id: 0,
            sections,
            engram_shard_sha256,
        });
    }

    if let Some(sections) = probe_table(frame, 0x20, 16384, file_size) {
        let tile_layout_id = u16::from_le_bytes(frame[0x10..0x12].try_into()?);
        let mut engram_shard_sha256 = [0u8; 32];
        engram_shard_sha256.copy_from_slice(&frame[0x1A0..0x1C0]);
        return Ok(StrataHeader {
            layout: StrataLayout::Page16K,
            flags,
            format_minor,
            profile,
            tile_layout_id,
            sections,
            engram_shard_sha256,
        });
    }

    bail!("{}: invalid .strata section table (neither 4 KiB nor 16 KiB layout matched)", path.display());
}

fn parse_expert_entry(b: &[u8]) -> StrataExpertEntry {
    StrataExpertEntry {
        expert_id: u16::from_le_bytes(b[0..2].try_into().unwrap()),
        gu_code_id: b[2],
        dn_code_id: b[3],
        cluster_id: u16::from_le_bytes(b[4..6].try_into().unwrap()),
        flags: u16::from_le_bytes(b[6..8].try_into().unwrap()),
        body_offset: u64::from_le_bytes(b[8..16].try_into().unwrap()),
        body_bytes: u32::from_le_bytes(b[16..20].try_into().unwrap()),
        dn_offset: u32::from_le_bytes(b[20..24].try_into().unwrap()),
        aux_offsets: [
            u32::from_le_bytes(b[24..28].try_into().unwrap()),
            u32::from_le_bytes(b[28..32].try_into().unwrap()),
        ],
    }
}

/// Parse Section 3 (Expert Directory + optional v1.1 `vram_load_order`), matching `strata_reader.cpp`.
pub fn parse_expert_directory(
    s3: &[u8],
    sec3_flags: u32,
    layout: StrataLayout,
    manifest_count: Option<usize>,
) -> anyhow::Result<(Vec<StrataExpertEntry>, Vec<u16>)> {
    if s3.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let has_vram_order = (sec3_flags & 1) != 0;
    let mut n = if let Some(mc) = manifest_count.filter(|&c| c > 0) {
        mc
    } else if has_vram_order {
        let per = EXPERT_ENTRY_BYTES + 2;
        ensure!(s3.len() % per == 0, "Section 3 size {} not divisible by {per} for v1.1 directory", s3.len());
        s3.len() / per
    } else {
        ensure!(s3.len() % EXPERT_ENTRY_BYTES == 0, "Section 3 size {} not divisible by {EXPERT_ENTRY_BYTES}", s3.len());
        s3.len() / EXPERT_ENTRY_BYTES
    };

    if has_vram_order {
        let need = n * (EXPERT_ENTRY_BYTES + 2);
        ensure!(s3.len() >= need, "Section 3 truncated ({} < {need})", s3.len());
        let dir_bytes = n * EXPERT_ENTRY_BYTES;
        let experts = s3[..dir_bytes].chunks_exact(EXPERT_ENTRY_BYTES).map(parse_expert_entry).collect();
        let order = s3[dir_bytes..dir_bytes + n * 2]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        Ok((experts, order))
    } else {
        // Padded 16 KiB Section 3 without a manifest count: strip trailing all-zero entries.
        if layout == StrataLayout::Page16K && manifest_count.is_none_or(|c| c == 0) {
            while n > 0 && s3[(n - 1) * EXPERT_ENTRY_BYTES..n * EXPERT_ENTRY_BYTES].iter().all(|&b| b == 0) {
                n -= 1;
            }
        }
        let dir_bytes = n * EXPERT_ENTRY_BYTES;
        ensure!(s3.len() >= dir_bytes, "Section 3 truncated ({} < {dir_bytes})", s3.len());
        let experts = s3[..dir_bytes].chunks_exact(EXPERT_ENTRY_BYTES).map(parse_expert_entry).collect();
        Ok((experts, Vec::new()))
    }
}

/// Parsed `.strata` container metadata + memory map.
pub struct StrataFile {
    pub path: PathBuf,
    pub header: StrataHeader,
    pub manifest: serde_json::Value,
    pub experts: Vec<StrataExpertEntry>,
    pub vram_load_order: Vec<u16>,
}

impl StrataFile {
    pub fn is_vision_shard(&self) -> bool {
        self.header.profile == StrataProfile::VisionShard
            || self.manifest.get("arch").and_then(|v| v.as_str()) == Some("inkling2_vision")
    }

    pub fn is_engram_shard(&self) -> bool {
        self.header.profile == StrataProfile::EngramShard
    }
}

/// Open a `.strata` container (v1.0 or v1.1, 4 KiB or 16 KiB layout) as a `Gguf`.
pub fn open_strata(path: &Path, moe: MoeOptions, head_only: bool) -> anyhow::Result<Gguf> {
    let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let file_size = f.metadata()?.len();
    let mmap = unsafe { Mmap::map(&f)? };
    let header = parse_header_frame(&mmap, file_size, path)?;

    // Section 0: ZSTD-compressed JSON manifest (first frame only).
    let s0 = header.sections[0];
    let s0_bytes = mmap
        .get(s0.file_offset as usize..(s0.file_offset + s0.byte_length) as usize)
        .with_context(|| format!("{}: Section 0 out of bounds", path.display()))?;
    let manifest_raw = crate::zstd_dyn::decompress_first_frame(s0_bytes)
        .with_context(|| format!("{}: decompress Section 0 manifest", path.display()))?;
    let manifest: serde_json::Value = serde_json::from_slice(&manifest_raw)
        .with_context(|| format!("{}: parse Section 0 manifest JSON", path.display()))?;

    let manifest_n_experts = manifest
        .get("num_physical_layers")
        .and_then(|v| v.as_u64())
        .zip(manifest.get("num_experts_per_layer").and_then(|v| v.as_u64()))
        .map(|(l, e)| (l * e) as usize);

    // Section 3: Expert directory.
    let s3 = header.sections[3];
    let (experts, _vram_order) = if s3.byte_length > 0 && !head_only {
        let s3_bytes = mmap
            .get(s3.file_offset as usize..(s3.file_offset + s3.byte_length) as usize)
            .with_context(|| format!("{}: Section 3 out of bounds", path.display()))?;
        parse_expert_directory(s3_bytes, s3.flags, header.layout, manifest_n_experts)?
    } else {
        (Vec::new(), Vec::new())
    };

    let mut meta: BTreeMap<String, Value> = BTreeMap::new();
    let mut tensors: BTreeMap<String, TensorInfo> = BTreeMap::new();
    let mut owned_bufs: Vec<(Vec<u8>, PathBuf)> = Vec::new();

    // Populate top-level `gguf_kv` if present.
    if let Some(kv) = manifest.get("gguf_kv").and_then(|v| v.as_object()) {
        for (k, v) in kv {
            if let Some(gv) = json_val_to_gguf(v) {
                meta.insert(k.clone(), gv);
            }
        }
    }

    // Embedded chat template & HuggingFace tokenizer.json.
    if let Some(tpl) = manifest.get("chat_template").and_then(|v| v.as_str())
        && !tpl.is_empty()
    {
        meta.entry("tokenizer.chat_template".into()).or_insert_with(|| Value::Str(tpl.to_string()));
    }
    let hf_tokenizer_json = if !head_only {
        manifest
            .get("tokenizer_json")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(|s| s.as_bytes().to_vec())
    } else {
        None
    };

    // Determine model family / profile.
    let raw_arch = manifest.get("arch").and_then(|v| v.as_str()).unwrap_or("");
    let is_engram = header.profile == StrataProfile::EngramShard;
    let is_vision = !is_engram && (header.profile == StrataProfile::VisionShard || raw_arch == "inkling2_vision");

    if is_vision {
        meta.insert("general.type".into(), Value::Str("mmproj".into()));
        meta.insert("general.architecture".into(), Value::Str("clip".into()));
        meta.entry("clip.projector_type".into()).or_insert_with(|| Value::Str("inkling2v".into()));
    } else if is_engram {
        meta.insert("general.type".into(), Value::Str("engram_shard".into()));
        meta.entry("general.architecture".into()).or_insert_with(|| Value::Str(raw_arch.to_string()));
    } else {
        meta.entry("general.type".into()).or_insert_with(|| Value::Str("model".into()));
        populate_arch_meta(&manifest, raw_arch, &mut meta)?;
    }

    if let Some(name) = manifest.get("build").or_else(|| manifest.get("name")).and_then(|v| v.as_str()) {
        meta.entry("general.name".into()).or_insert_with(|| Value::Str(name.to_string()));
    }

    // Register Section 1 trunk tensors (+ optional `dspark_tensors`).
    let arch = meta.get("general.architecture").and_then(Value::as_str).unwrap_or(raw_arch).to_string();
    let s1 = header.sections[1];
    let s1_slice = if s1.byte_length > 0 {
        mmap.get(s1.file_offset as usize..(s1.file_offset + s1.byte_length) as usize)
            .with_context(|| format!("{}: Section 1 out of bounds", path.display()))?
    } else {
        &[]
    };

    for list_key in ["trunk_tensors", "dspark_tensors"] {
        if let Some(arr) = manifest.get(list_key).and_then(|v| v.as_array()) {
            let is_dspark = list_key == "dspark_tensors";
            for entry in arr {
                let raw_name = entry.get("name").and_then(|v| v.as_str()).context("trunk tensor missing name")?;
                let fmt = entry.get("format").and_then(|v| v.as_str()).context("trunk tensor missing format")?;
                let pt_shape: Vec<u64> = entry
                    .get("shape")
                    .and_then(|v| v.as_array())
                    .context("trunk tensor missing shape")?
                    .iter()
                    .map(|d| d.as_u64().context("bad trunk tensor dim"))
                    .collect::<anyhow::Result<Vec<_>>>()?;
                let rel_off = entry.get("offset").and_then(|v| v.as_u64()).context("trunk tensor missing offset")?;
                let byte_len = entry.get("bytes").and_then(|v| v.as_u64()).context("trunk tensor missing bytes")?;

                // `.strata` manifest shapes are PyTorch `[rows, cols]`; GGUF dims are `[cols, rows]`.
                let gguf_dims: Vec<u64> = pt_shape.iter().rev().copied().collect();
                let mapped_name = map_strata_tensor_name(&arch, raw_name, is_dspark);

                register_trunk_tensor(
                    &mapped_name,
                    fmt,
                    &pt_shape,
                    gguf_dims,
                    s1.file_offset,
                    s1_slice,
                    rel_off,
                    byte_len,
                    head_only,
                    path,
                    &mut tensors,
                    &mut owned_bufs,
                )?;
            }
        }
    }

    // Decode Section 4 experts (when `!head_only` and Section 3/4 are present).
    let s4 = header.sections[4];
    if !experts.is_empty() && s4.byte_length > 0 && !head_only {
        let s4_slice = mmap
            .get(s4.file_offset as usize..(s4.file_offset + s4.byte_length) as usize)
            .with_context(|| format!("{}: Section 4 out of bounds", path.display()))?;
        decode_section4_experts(
            &arch,
            &manifest,
            &meta,
            &experts,
            s4_slice,
            path,
            &mut tensors,
            &mut owned_bufs,
        )?;
    }

    let mut backings: Vec<(Backing, usize)> = Vec::with_capacity(1 + owned_bufs.len());
    let len = mmap.len();
    let counted = !head_only;
    if counted {
        crate::weights::ram_budget();
        #[cfg(target_os = "linux")]
        crate::weights::warn_compressed_fs(path);
        crate::weights::register_mapping(len);
    }
    if counted && moe.arena && crate::gguf::arena_fits_total(len) {
        drop(mmap);
        let anon = crate::gguf::read_anon_path(path, len)?;
        backings.push((Backing::Anon { mmap: anon, path: path.to_path_buf(), counted }, 0));
    } else {
        backings.push((Backing::File { mmap, path: path.to_path_buf(), counted }, 0));
    }
    for (data, p) in owned_bufs {
        backings.push((Backing::Owned { data, path: p }, 0));
    }

    let mut g = Gguf::from_foreign(moe, meta, tensors, backings, hf_tokenizer_json, None, None);
    if !head_only {
        g.finish_open_preloads(path);
    }
    Ok(g)
}

fn json_val_to_gguf(v: &serde_json::Value) -> Option<Value> {
    match v {
        serde_json::Value::Bool(b) => Some(Value::Bool(*b)),
        serde_json::Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                if u <= u32::MAX as u64 { Some(Value::U32(u as u32)) } else { Some(Value::U64(u)) }
            } else if let Some(i) = n.as_i64() {
                if i >= i32::MIN as i64 && i <= i32::MAX as i64 { Some(Value::I32(i as i32)) } else { Some(Value::I64(i)) }
            } else {
                n.as_f64().map(|f| Value::F32(f as f32))
            }
        }
        serde_json::Value::String(s) => Some(Value::Str(s.clone())),
        serde_json::Value::Array(arr) => Some(Value::Arr(arr.iter().filter_map(json_val_to_gguf).collect())),
        _ => None,
    }
}

/// Populate RustingStrata GGUF metadata keys from a `.strata` manifest's `config` / `engram_meta`.
fn populate_arch_meta(
    manifest: &serde_json::Value,
    raw_arch: &str,
    meta: &mut BTreeMap<String, Value>,
) -> anyhow::Result<()> {
    let cfg = manifest.get("config").unwrap_or(&serde_json::Value::Null);
    let tc = cfg.get("text_config").unwrap_or(cfg);

    let canonical_arch = match raw_arch {
        "hy4" | "hy4_flash" | "hy_v4_flash" => crate::hy4::ARCH,
        "inkling2" | "inkling2_loop" => crate::inkling2::ARCH,
        "nemochonk" | "mistral5" => crate::nemochonk::ARCH,
        other if !other.is_empty() => other,
        _ => {
            // Infer from `config.text_config` / `engram_meta` if `arch` is omitted.
            if manifest.get("engram_meta").is_some() || tc.get("hc_mult").is_some() {
                crate::hy4::ARCH
            } else if tc.get("loop_config").is_some() || tc.get("d_rel").is_some() {
                crate::inkling2::ARCH
            } else {
                meta.get("general.architecture").and_then(Value::as_str).unwrap_or("unknown")
            }
        }
    }
    .to_string();

    meta.insert("general.architecture".into(), Value::Str(canonical_arch.clone()));

    // Common tokenizer EOS/BOS ids from config if not already set.
    for (ck, gk) in [("eos_token_id", "tokenizer.ggml.eos_token_id"), ("bos_token_id", "tokenizer.ggml.bos_token_id")] {
        if !meta.contains_key(gk)
            && let Some(id) = tc.get(ck).or_else(|| cfg.get(ck)).and_then(|v| v.as_u64())
        {
            meta.insert(gk.into(), Value::U32(id as u32));
        }
    }

    match canonical_arch.as_str() {
        crate::hy4::ARCH => populate_hy4_meta(manifest, tc, meta),
        crate::inkling2::ARCH => populate_inkling2_meta(tc, meta),
        _ => Ok(()),
    }
}

fn populate_hy4_meta(
    manifest: &serde_json::Value,
    tc: &serde_json::Value,
    meta: &mut BTreeMap<String, Value>,
) -> anyhow::Result<()> {
    let a = format!("{}.", crate::hy4::ARCH);
    let set_u = |m: &mut BTreeMap<String, Value>, key: &str, v: Option<u64>| {
        if let Some(n) = v {
            m.entry(format!("{a}{key}")).or_insert(Value::U32(n as u32));
        }
    };
    let set_f = |m: &mut BTreeMap<String, Value>, key: &str, v: Option<f64>| {
        if let Some(x) = v {
            m.entry(format!("{a}{key}")).or_insert(Value::F32(x as f32));
        }
    };

    let n_layers = tc.get("num_hidden_layers").and_then(|v| v.as_u64()).unwrap_or(42) as usize;
    set_u(meta, "block_count", Some(n_layers as u64));
    set_u(meta, "context_length", tc.get("max_position_embeddings").and_then(|v| v.as_u64()).or(Some(32768)));
    set_u(meta, "embedding_length", tc.get("hidden_size").and_then(|v| v.as_u64()));
    set_u(meta, "hyper_connection.count", tc.get("hc_mult").and_then(|v| v.as_u64()).or(Some(4)));
    set_f(meta, "attention.layer_norm_rms_epsilon", tc.get("rms_norm_eps").and_then(|v| v.as_f64()));
    set_f(meta, "hyper_connection.epsilon", tc.get("hc_eps").and_then(|v| v.as_f64()));
    set_f(meta, "hyper_connection.magnitude", tc.get("hc_magnitude").and_then(|v| v.as_f64()));
    set_u(meta, "attention.kv_lora_rank", tc.get("kv_lora_rank").and_then(|v| v.as_u64()));
    set_u(meta, "attention.key_length_mla", tc.get("qk_head_dim").and_then(|v| v.as_u64()));
    set_u(meta, "attention.value_length_mla", tc.get("v_head_dim").and_then(|v| v.as_u64()));
    set_u(meta, "rope.dimension_count", tc.get("qk_rope_head_dim").and_then(|v| v.as_u64()));
    set_u(meta, "attention.sliding_window", tc.get("sliding_window").and_then(|v| v.as_u64()));
    set_u(meta, "attention.head_count_kv", Some(1));
    set_u(meta, "expert_count", tc.get("n_routed_experts").and_then(|v| v.as_u64()));
    set_u(meta, "expert_used_count", tc.get("num_experts_per_tok").and_then(|v| v.as_u64()));
    set_u(meta, "expert_shared_count", tc.get("n_shared_experts").and_then(|v| v.as_u64()).or(Some(1)));
    set_u(meta, "expert_gating_func", Some(2));
    set_u(meta, "expert_weights_norm", Some(1));
    set_f(meta, "expert_weights_scale", tc.get("routed_scaling_factor").and_then(|v| v.as_f64()));
    set_u(meta, "leading_dense_block_count", tc.get("first_k_dense_replace").and_then(|v| v.as_u64()).or(Some(1)));

    if let Some(rp) = tc.get("rope_parameters") {
        set_f(meta, "rope.freq_base", rp.get("deepseek_sparse_attention").and_then(|v| v.get("rope_theta")).and_then(|v| v.as_f64()));
        set_f(meta, "rope.freq_base_swa", rp.get("sliding_attention").and_then(|v| v.get("rope_theta")).and_then(|v| v.as_f64()));
    }
    if let Some(kp) = tc.get("compressed_indexer_compress_ratio").and_then(|v| v.as_u64()) {
        set_u(meta, "attention.indexer.kpool", Some(kp));
        set_u(meta, "attention.indexer.top_k", tc.get("index_topk").and_then(|v| v.as_u64()));
        meta.entry(format!("{a}attention.indexer.kpool_select_tail")).or_insert(Value::Bool(true));
    }

    let heads_sparse = tc.get("num_attention_heads").and_then(|v| v.as_u64()).unwrap_or(32) as u32;
    let heads_swa = tc.get("swa_num_attention_heads").and_then(|v| v.as_u64()).unwrap_or(64) as u32;
    let swiglu_lim = tc.get("swiglu_limit").and_then(|v| v.as_f64()).unwrap_or(10.0) as f32;
    if let Some(lt) = tc.get("layer_types").and_then(|v| v.as_array()) {
        let mut swa_arr = Vec::with_capacity(lt.len());
        let mut head_arr = Vec::with_capacity(lt.len());
        for t in lt {
            let is_swa = t.as_str() == Some("sliding_attention");
            swa_arr.push(Value::U32(u32::from(is_swa)));
            head_arr.push(Value::U32(if is_swa { heads_swa } else { heads_sparse }));
        }
        meta.entry(format!("{a}attention.sliding_window_pattern")).or_insert(Value::Arr(swa_arr));
        meta.entry(format!("{a}attention.head_count")).or_insert(Value::Arr(head_arr));
        meta.entry(format!("{a}swiglu_clamp_exp"))
            .or_insert(Value::Arr(vec![Value::F32(swiglu_lim); lt.len()]));
    }

    if let Some(em) = manifest.get("engram_meta") {
        set_u(meta, "ple.ngram_size", em.get("ple_ngram_size").and_then(|v| v.as_u64()));
        set_u(meta, "ple.heads_per_ngram", em.get("ple_heads_per_ngram").and_then(|v| v.as_u64()));
        set_u(meta, "engram.pad_token_id", em.get("engram_pad_id").and_then(|v| v.as_u64()));
        set_u(meta, "embedding_length_per_layer_input", em.get("head_dim").and_then(|v| v.as_u64()).or(Some(128)));
        for (ek, gk) in [
            ("ple_layers", "ple.layers"),
            ("engram_token_map", "engram.token_map"),
            ("ple_layer_multipliers", "ple.layer_multipliers"),
            ("ple_head_vocab_sizes", "ple.head_vocab_sizes"),
            ("ple_head_offsets", "ple.head_offsets"),
        ] {
            if let Some(arr) = em.get(ek).and_then(|v| v.as_array()) {
                meta.entry(format!("{a}{gk}")).or_insert_with(|| {
                    Value::Arr(arr.iter().filter_map(json_val_to_gguf).collect())
                });
            }
        }
    }
    Ok(())
}

fn populate_inkling2_meta(
    tc: &serde_json::Value,
    meta: &mut BTreeMap<String, Value>,
) -> anyhow::Result<()> {
    let a = format!("{}.", crate::inkling2::ARCH);
    let set_u = |m: &mut BTreeMap<String, Value>, key: &str, v: Option<u64>| {
        if let Some(n) = v {
            m.entry(format!("{a}{key}")).or_insert(Value::U32(n as u32));
        }
    };
    let set_f = |m: &mut BTreeMap<String, Value>, key: &str, v: Option<f64>| {
        if let Some(x) = v {
            m.entry(format!("{a}{key}")).or_insert(Value::F32(x as f32));
        }
    };

    let n_phys = tc.get("num_hidden_layers").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    set_u(meta, "block_count", Some(n_phys as u64));
    set_u(meta, "context_length", tc.get("max_position_embeddings").and_then(|v| v.as_u64()).or(Some(262_144)));
    set_u(meta, "embedding_length", tc.get("hidden_size").and_then(|v| v.as_u64()));
    let n_head = tc.get("num_attention_heads").and_then(|v| v.as_u64()).unwrap_or(0);
    let n_kv = tc.get("num_key_value_heads").and_then(|v| v.as_u64()).unwrap_or(0);
    if n_phys > 0 {
        meta.entry(format!("{a}attention.head_count"))
            .or_insert(Value::Arr(vec![Value::U32(n_head as u32); n_phys]));
        meta.entry(format!("{a}attention.head_count_kv"))
            .or_insert(Value::Arr(vec![Value::U32(n_kv as u32); n_phys]));
    }
    let hd = tc.get("head_dim").and_then(|v| v.as_u64());
    set_u(meta, "attention.key_length", hd);
    set_u(meta, "attention.value_length", hd);
    set_u(meta, "expert_count", tc.get("n_routed_experts").and_then(|v| v.as_u64()));
    set_u(meta, "expert_used_count", tc.get("num_experts_per_tok").and_then(|v| v.as_u64()));
    set_u(meta, "expert_feed_forward_length", tc.get("intermediate_size").and_then(|v| v.as_u64()));
    set_u(meta, "vocab_size", tc.get("vocab_size").and_then(|v| v.as_u64()));
    set_u(meta, "vocab_size_unpadded", tc.get("unpadded_vocab_size").and_then(|v| v.as_u64()));
    set_f(meta, "attention.layer_norm_rms_epsilon", tc.get("rms_norm_eps").and_then(|v| v.as_f64()));
    set_u(meta, "attention.sliding_window", tc.get("sliding_window_size").and_then(|v| v.as_u64()));
    set_u(meta, "shortconv.l_cache", tc.get("shortconv_l_cache").and_then(|v| v.as_u64()).or(Some(4)));
    set_f(meta, "expert_weights_scale", tc.get("route_scale").and_then(|v| v.as_f64()));
    set_f(meta, "activation.situ_beta", tc.get("mlp_gate_softcap").and_then(|v| v.as_f64()));
    set_f(meta, "activation.situ_linear_beta", tc.get("mlp_up_softcap").and_then(|v| v.as_f64()));
    set_u(meta, "attn_res.block_size", tc.get("n_layers_per_attn_res_block").and_then(|v| v.as_u64()));
    set_f(meta, "final_logit_softcapping", tc.get("final_logit_softcapping").and_then(|v| v.as_f64()));
    set_u(meta, "attention.relative_length", tc.get("d_rel").and_then(|v| v.as_u64()));
    set_u(meta, "attention.relative_extent", tc.get("rel_extent").and_then(|v| v.as_u64()));
    set_f(meta, "attention.qk_clip", tc.get("qk_l2_clip_threshold").and_then(|v| v.as_f64()));
    set_f(meta, "attention.relative_clip", tc.get("rel_l2_clip_threshold").and_then(|v| v.as_f64()));
    set_u(meta, "attention.log_scale_floor", tc.get("log_scaling_n_floor").and_then(|v| v.as_u64()));
    set_f(meta, "attention.log_scale_alpha", tc.get("log_scaling_alpha").and_then(|v| v.as_f64()));
    if let Some(lc) = tc.get("loop_config") {
        set_u(meta, "loop.start", lc.get("core_start").and_then(|v| v.as_u64()));
        set_u(meta, "loop.end", lc.get("core_end").and_then(|v| v.as_u64()));
        set_u(meta, "loop.count", lc.get("num_passes").and_then(|v| v.as_u64()));
    }
    if let Some(lt) = tc.get("layer_types").and_then(|v| v.as_array()) {
        let swa: Vec<Value> = lt
            .iter()
            .map(|t| Value::U32(u32::from(t.as_str() == Some("sliding_attention"))))
            .collect();
        meta.entry(format!("{a}attention.sliding_window_pattern")).or_insert(Value::Arr(swa));
    }
    Ok(())
}

/// Map `.strata` trunk tensor names (HF-style or already GGUF-style) to RustingStrata GGUF names.
fn map_strata_tensor_name(_arch: &str, name: &str, is_dspark: bool) -> String {
    if is_dspark && !name.starts_with("dspark.") {
        return format!("dspark.{name}");
    }
    match name {
        "model.embed_tokens.weight" | "embed_tokens.weight" => return "token_embd.weight".into(),
        "model.norm.weight" | "norm.weight" => return "output_norm.weight".into(),
        "lm_head.weight" => return "output.weight".into(),
        _ => {}
    }
    if let Some(rest) = name.strip_prefix("model.layers.")
        && let Some((il, suffix)) = rest.split_once('.')
    {
        let mapped_suffix = match suffix {
            "input_layernorm.weight" => "attn_norm.weight",
            "post_attention_layernorm.weight" => "ffn_norm.weight",
            "self_attn.q_proj.weight" => "attn_q.weight",
            "self_attn.k_proj.weight" => "attn_k.weight",
            "self_attn.v_proj.weight" => "attn_v.weight",
            "self_attn.o_proj.weight" => "attn_output.weight",
            "self_attn.q_a_proj.weight" => "attn_q_a.weight",
            "self_attn.q_a_layernorm.weight" => "attn_q_a_norm.weight",
            "self_attn.q_b_proj.weight" => "attn_q_b.weight",
            "self_attn.kv_a_proj_with_mqa.weight" => "attn_kv_a_mqa.weight",
            "self_attn.kv_a_layernorm.weight" => "attn_kv_a_norm.weight",
            "self_attn.kv_b_proj.weight" => "attn_kv_b.weight",
            "mlp.gate.weight" => "ffn_gate_inp.weight",
            "mlp.gate.e_score_correction_bias" => "exp_probs_b.bias",
            "mlp.gate_proj.weight" => "ffn_gate.weight",
            "mlp.up_proj.weight" => "ffn_up.weight",
            "mlp.down_proj.weight" => "ffn_down.weight",
            "mlp.shared_experts.gate_proj.weight" => "ffn_gate_shexp.weight",
            "mlp.shared_experts.up_proj.weight" => "ffn_up_shexp.weight",
            "mlp.shared_experts.down_proj.weight" => "ffn_down_shexp.weight",
            other => other,
        };
        return format!("blk.{il}.{mapped_suffix}");
    }
    name.to_string()
}

#[allow(clippy::too_many_arguments)]
fn register_trunk_tensor(
    name: &str,
    fmt: &str,
    pt_shape: &[u64],
    gguf_dims: Vec<u64>,
    sec1_file_offset: u64,
    sec1_slice: &[u8],
    rel_off: u64,
    byte_len: u64,
    head_only: bool,
    path: &Path,
    tensors: &mut BTreeMap<String, TensorInfo>,
    owned_bufs: &mut Vec<(Vec<u8>, PathBuf)>,
) -> anyhow::Result<()> {
    // Native zero-copy formats: F32, BF16, F16.
    if let Some(ty) = match fmt {
        "F32" => Some(GGML_TYPE_F32),
        "BF16" => Some(GGML_TYPE_BF16),
        "F16" => Some(GGML_TYPE_F16),
        _ => None,
    } {
        ensure!(
            rel_off.checked_add(byte_len).is_some_and(|e| e as usize <= sec1_slice.len()),
            "{}: trunk tensor {name} ({rel_off} + {byte_len}) exceeds Section 1 ({})",
            path.display(),
            sec1_slice.len()
        );
        tensors.insert(name.to_string(), TensorInfo {
            name: name.to_string(),
            dims: gguf_dims,
            ty,
            offset: if head_only { 0 } else { sec1_file_offset + rel_off },
            file: 0,
            expert_stride: 0,
            nvfp4_scale_off: None,
        });
        return Ok(());
    }

    let cols = *pt_shape.last().unwrap_or(&0) as usize;
    let rows: usize = if pt_shape.len() <= 1 {
        1
    } else {
        pt_shape[..pt_shape.len() - 1].iter().map(|&d| d as usize).product()
    };
    let use_q8 = rows > 1 && cols > 0 && cols % 32 == 0;
    let dst_ty = if use_q8 { GGML_TYPE_Q8_0 } else { GGML_TYPE_F32 };

    if head_only {
        tensors.insert(name.to_string(), TensorInfo {
            name: name.to_string(),
            dims: gguf_dims,
            ty: dst_ty,
            offset: 0,
            file: 0,
            expert_stride: 0,
            nvfp4_scale_off: None,
        });
        return Ok(());
    }

    let raw = sec1_slice
        .get(rel_off as usize..(rel_off + byte_len) as usize)
        .with_context(|| format!("{}: trunk tensor {name} out of bounds", path.display()))?;

    let decoded = if fmt == "Q8_ROW" {
        decode_q8_row(raw, rows, cols).with_context(|| format!("decode Q8_ROW trunk tensor {name}"))?
    } else if let Some(codec) = SkCode::from_name(fmt) {
        decode_sk_matrix(codec, raw, rows, cols).with_context(|| format!("decode {fmt} trunk tensor {name}"))?
    } else {
        bail!("{}: unsupported .strata trunk tensor format {fmt:?} for {name}", path.display());
    };

    let packed: Vec<u8> = if use_q8 {
        pack_q8_0(&decoded)
    } else {
        decoded.iter().flat_map(|v| v.to_le_bytes()).collect()
    };
    let file_idx = 1 + owned_bufs.len();
    owned_bufs.push((packed, path.to_path_buf()));
    tensors.insert(name.to_string(), TensorInfo {
        name: name.to_string(),
        dims: gguf_dims,
        ty: dst_ty,
        offset: 0,
        file: file_idx,
        expert_stride: 0,
        nvfp4_scale_off: None,
    });
    Ok(())
}

/// Decode Section 4 `S_K` expert bodies into native `Q4_0`/`Q8_0` 3-D expert tensors.
#[allow(clippy::too_many_arguments)]
fn decode_section4_experts(
    arch: &str,
    manifest: &serde_json::Value,
    meta: &BTreeMap<String, Value>,
    experts: &[StrataExpertEntry],
    s4_slice: &[u8],
    path: &Path,
    tensors: &mut BTreeMap<String, TensorInfo>,
    owned_bufs: &mut Vec<(Vec<u8>, PathBuf)>,
) -> anyhow::Result<()> {
    let get_u = |suffix: &str| -> Option<usize> {
        meta.get(&format!("{arch}.{suffix}")).and_then(Value::as_u64).map(|v| v as usize)
    };
    let n_expert = manifest
        .get("num_experts_per_layer")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .or_else(|| get_u("expert_count"))
        .context(".strata Section 4: cannot determine expert_count")?;
    ensure!(n_expert > 0 && experts.len() % n_expert == 0, ".strata Section 3 count {} not a multiple of n_expert {n_expert}", experts.len());
    let n_moe_layers = experts.len() / n_expert;

    let n_in = get_u("moe_latent_size")
        .or_else(|| get_u("embedding_length"))
        .context(".strata Section 4: missing expert input width")?;
    let n_ff = get_u("expert_feed_forward_length")
        .or_else(|| {
            manifest
                .get("config")
                .and_then(|c| c.get("text_config").unwrap_or(c).get("moe_intermediate_size"))
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
        })
        .context(".strata Section 4: missing expert_feed_forward_length")?;
    let s_xform = manifest.get("s_xform").and_then(|v| v.as_u64()).unwrap_or(0);
    let leading_dense = get_u("leading_dense_block_count").unwrap_or(0);
    let is_inkling = arch == crate::inkling2::ARCH || arch == crate::inkling2::ARCH_RUNS;
    let is_nemo = arch == crate::nemochonk::ARCH;

    ensure!(n_in % 32 == 0 && n_ff % 32 == 0, ".strata experts require dims multiple of 32 (got {n_in} x {n_ff})");

    for ml in 0..n_moe_layers {
        let layer_entries = &experts[ml * n_expert..(ml + 1) * n_expert];
        let il = leading_dense + ml;

        // Use Q8_0 for high-precision codecs (S6_K/S8_K), Q4_0 for S1.25..S5_K.
        let high_prec = layer_entries.iter().any(|e| matches!(e.gu_code_id, 6 | 8) || matches!(e.dn_code_id, 6 | 8));
        let dst_ty = if high_prec { GGML_TYPE_Q8_0 } else { GGML_TYPE_Q4_0 };
        let blk_bytes = if high_prec { 34 } else { 18 };

        let gu_rows = if is_nemo { n_ff } else { 2 * n_ff };
        let one_gu_bytes = gu_rows * (n_in / 32) * blk_bytes;
        let one_g_bytes = n_ff * (n_in / 32) * blk_bytes;
        let one_dn_bytes = n_in * (n_ff / 32) * blk_bytes;

        // Decode all experts of this layer in parallel.
        let decoded_exps: Vec<(usize, Vec<u8>, Vec<u8>)> = layer_entries
            .par_iter()
            .enumerate()
            .map(|(slot, entry)| -> anyhow::Result<(usize, Vec<u8>, Vec<u8>)> {
                let eid = (entry.expert_id as usize) % n_expert;
                let off = entry.body_offset as usize;
                let len = entry.body_bytes as usize;
                let body = s4_slice
                    .get(off..off + len)
                    .with_context(|| format!("layer {il} expert {slot}: body out of bounds"))?;
                let dn_off = entry.dn_offset as usize;
                ensure!(dn_off <= body.len(), "layer {il} expert {slot}: dn_offset {dn_off} > body {}", body.len());

                let gu_codec = SkCode::from_id(entry.gu_code_id)?;
                let dn_codec = SkCode::from_id(entry.dn_code_id)?;

                let gu_need = gu_rows * gu_codec.row_bytes(n_in);
                let dn_need = n_in * dn_codec.row_bytes(n_ff);
                // Detect optional FP16 smooth scales header (`sq_xd_dn`) preceding gate_up.
                let gu_start = if dn_off >= gu_need + n_ff * 2 {
                    dn_off - gu_need
                } else {
                    0
                };
                let smooth_fp16: Option<&[u8]> = if gu_start >= n_ff * 2 {
                    Some(&body[..n_ff * 2])
                } else {
                    None
                };

                let gu_raw = body
                    .get(gu_start..gu_start + gu_need)
                    .with_context(|| format!("layer {il} expert {slot}: gate_up slice out of bounds"))?;
                let dn_raw = body
                    .get(dn_off..dn_off + dn_need)
                    .with_context(|| format!("layer {il} expert {slot}: down slice out of bounds"))?;

                let gu_f32 = decode_sk_matrix(gu_codec, gu_raw, gu_rows, n_in)?;
                let mut dn_f32 = decode_sk_matrix(dn_codec, dn_raw, n_in, n_ff)?;

                // Undo Block-Hadamard 64 rotation (`s_xform == 2`) on `down` rows (FWHT is self-inverse).
                if s_xform == 2 && n_ff % 64 == 0 {
                    for row in dn_f32.chunks_exact_mut(n_ff) {
                        fwht64_inplace(row);
                    }
                }
                // Fold optional FP16 smooth scales `sq_xd_dn` into `down` columns.
                if let Some(sb) = smooth_fp16 {
                    let scales: Vec<f32> = sb
                        .chunks_exact(2)
                        .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
                        .collect();
                    for row in dn_f32.chunks_exact_mut(n_ff) {
                        for (v, &s) in row.iter_mut().zip(&scales) {
                            *v *= s;
                        }
                    }
                }

                let gu_q = if high_prec { pack_q8_0(&gu_f32) } else { pack_q4_0(&gu_f32) };
                let dn_q = if high_prec { pack_q8_0(&dn_f32) } else { pack_q4_0(&dn_f32) };
                Ok((eid, gu_q, dn_q))
            })
            .collect::<anyhow::Result<Vec<_>>>()?;

        if is_inkling {
            let mut gu_all = vec![0u8; n_expert * one_gu_bytes];
            let mut dn_all = vec![0u8; n_expert * one_dn_bytes];
            for (eid, gu_q, dn_q) in decoded_exps {
                gu_all[eid * one_gu_bytes..(eid + 1) * one_gu_bytes].copy_from_slice(&gu_q);
                dn_all[eid * one_dn_bytes..(eid + 1) * one_dn_bytes].copy_from_slice(&dn_q);
            }
            let gu_file = 1 + owned_bufs.len();
            owned_bufs.push((gu_all, path.to_path_buf()));
            let dn_file = 1 + owned_bufs.len();
            owned_bufs.push((dn_all, path.to_path_buf()));
            tensors.insert(format!("blk.{il}.ffn_gate_up_exps.weight"), TensorInfo {
                name: format!("blk.{il}.ffn_gate_up_exps.weight"),
                dims: vec![n_in as u64, (2 * n_ff) as u64, n_expert as u64],
                ty: dst_ty,
                offset: 0,
                file: gu_file,
                expert_stride: 0,
                nvfp4_scale_off: None,
            });
            tensors.insert(format!("blk.{il}.ffn_down_exps.weight"), TensorInfo {
                name: format!("blk.{il}.ffn_down_exps.weight"),
                dims: vec![n_ff as u64, n_in as u64, n_expert as u64],
                ty: dst_ty,
                offset: 0,
                file: dn_file,
                expert_stride: 0,
                nvfp4_scale_off: None,
            });
        } else if is_nemo {
            let mut up_all = vec![0u8; n_expert * one_g_bytes];
            let mut dn_all = vec![0u8; n_expert * one_dn_bytes];
            for (eid, up_q, dn_q) in decoded_exps {
                up_all[eid * one_g_bytes..(eid + 1) * one_g_bytes].copy_from_slice(&up_q);
                dn_all[eid * one_dn_bytes..(eid + 1) * one_dn_bytes].copy_from_slice(&dn_q);
            }
            let up_file = 1 + owned_bufs.len();
            owned_bufs.push((up_all, path.to_path_buf()));
            let dn_file = 1 + owned_bufs.len();
            owned_bufs.push((dn_all, path.to_path_buf()));
            tensors.insert(format!("blk.{il}.ffn_up_exps.weight"), TensorInfo {
                name: format!("blk.{il}.ffn_up_exps.weight"),
                dims: vec![n_in as u64, n_ff as u64, n_expert as u64],
                ty: dst_ty,
                offset: 0,
                file: up_file,
                expert_stride: 0,
                nvfp4_scale_off: None,
            });
            tensors.insert(format!("blk.{il}.ffn_down_exps.weight"), TensorInfo {
                name: format!("blk.{il}.ffn_down_exps.weight"),
                dims: vec![n_ff as u64, n_in as u64, n_expert as u64],
                ty: dst_ty,
                offset: 0,
                file: dn_file,
                expert_stride: 0,
                nvfp4_scale_off: None,
            });
        } else {
            // Split gate & up (Hy4-Flash / Qwen / DeepSeek / GLM).
            let mut g_all = vec![0u8; n_expert * one_g_bytes];
            let mut u_all = vec![0u8; n_expert * one_g_bytes];
            let mut dn_all = vec![0u8; n_expert * one_dn_bytes];
            for (eid, gu_q, dn_q) in decoded_exps {
                g_all[eid * one_g_bytes..(eid + 1) * one_g_bytes].copy_from_slice(&gu_q[..one_g_bytes]);
                u_all[eid * one_g_bytes..(eid + 1) * one_g_bytes].copy_from_slice(&gu_q[one_g_bytes..]);
                dn_all[eid * one_dn_bytes..(eid + 1) * one_dn_bytes].copy_from_slice(&dn_q);
            }
            let g_file = 1 + owned_bufs.len();
            owned_bufs.push((g_all, path.to_path_buf()));
            let u_file = 1 + owned_bufs.len();
            owned_bufs.push((u_all, path.to_path_buf()));
            let dn_file = 1 + owned_bufs.len();
            owned_bufs.push((dn_all, path.to_path_buf()));
            tensors.insert(format!("blk.{il}.ffn_gate_exps.weight"), TensorInfo {
                name: format!("blk.{il}.ffn_gate_exps.weight"),
                dims: vec![n_in as u64, n_ff as u64, n_expert as u64],
                ty: dst_ty,
                offset: 0,
                file: g_file,
                expert_stride: 0,
                nvfp4_scale_off: None,
            });
            tensors.insert(format!("blk.{il}.ffn_up_exps.weight"), TensorInfo {
                name: format!("blk.{il}.ffn_up_exps.weight"),
                dims: vec![n_in as u64, n_ff as u64, n_expert as u64],
                ty: dst_ty,
                offset: 0,
                file: u_file,
                expert_stride: 0,
                nvfp4_scale_off: None,
            });
            tensors.insert(format!("blk.{il}.ffn_down_exps.weight"), TensorInfo {
                name: format!("blk.{il}.ffn_down_exps.weight"),
                dims: vec![n_ff as u64, n_in as u64, n_expert as u64],
                ty: dst_ty,
                offset: 0,
                file: dn_file,
                expert_stride: 0,
                nvfp4_scale_off: None,
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn build_strata_file(
        path: &Path,
        layout: StrataLayout,
        profile: StrataProfile,
        manifest: &serde_json::Value,
        sec1: &[u8],
        sec3: &[u8],
        sec3_flags: u32,
        sec4: &[u8],
        append_skippable_frame: bool,
    ) {
        let align = layout.page_align() as usize;
        let manifest_bytes = serde_json::to_vec(manifest).unwrap();
        let mut s0 = crate::zstd_dyn::compress(&manifest_bytes, 1).unwrap();
        if append_skippable_frame {
            // Append a valid ZSTD skippable frame (magic 0x184D2A50, payload 8 zero bytes).
            s0.extend_from_slice(&0x184D_2A50u32.to_le_bytes());
            s0.extend_from_slice(&8u32.to_le_bytes());
            s0.extend_from_slice(&[0u8; 8]);
        }

        let mut buf = vec![0u8; align];
        let mut entries = [(0u64, 0u64, 0u32); NUM_SECTIONS];
        for (id, (data, fl)) in [
            (s0.as_slice(), 0u32),
            (sec1, 0u32),
            (&[][..], 0u32),
            (sec3, sec3_flags),
            (sec4, 0u32),
            (&[][..], 0u32),
        ]
        .into_iter()
        .enumerate()
        {
            if !data.is_empty() {
                let off = buf.len().next_multiple_of(align);
                buf.resize(off, 0);
                buf.extend_from_slice(data);
                entries[id] = (off as u64, data.len() as u64, fl);
            }
        }

        buf[0..8].copy_from_slice(STRATA_MAGIC);
        let flags: u32 = if sec3_flags & 1 != 0 { 1 } else { 0 };
        buf[8..12].copy_from_slice(&flags.to_le_bytes());
        buf[12..14].copy_from_slice(&(profile as u16).to_le_bytes());
        buf[14..16].copy_from_slice(&(NUM_SECTIONS as u16).to_le_bytes());
        let table_off = match layout {
            StrataLayout::Page4K => 0x10,
            StrataLayout::Page16K => {
                buf[0x10..0x12].copy_from_slice(&1u16.to_le_bytes());
                0x20
            }
        };
        for (i, (off, len, fl)) in entries.into_iter().enumerate() {
            let b = table_off + i * SECTION_ENTRY_BYTES;
            buf[b..b + 8].copy_from_slice(&off.to_le_bytes());
            buf[b + 8..b + 16].copy_from_slice(&len.to_le_bytes());
            buf[b + 48..b + 52].copy_from_slice(&(i as u32).to_le_bytes());
            buf[b + 52..b + 56].copy_from_slice(&fl.to_le_bytes());
        }

        let mut f = File::create(path).unwrap();
        f.write_all(&buf).unwrap();
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("rustingstrata_strata_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn strata_page4k_and_page16k_skippable_zstd_and_sk_experts() {
        let dir = temp_dir("roundtrip");
        for (name, layout, skippable) in [
            ("tiny_4k.strata", StrataLayout::Page4K, false),
            ("tiny_16k.strata", StrataLayout::Page16K, true),
        ] {
            let path = dir.join(name);

            // Section 1: 1 F32 norm + 1 S4_K trunk matrix (2 rows x 256 cols).
            let mut sec1 = Vec::new();
            for v in [1.0f32, 2.0, 3.0, 4.0] {
                sec1.extend_from_slice(&v.to_le_bytes());
            }
            let s4_off = sec1.len();
            let src_trunk: Vec<f32> = (0..2 * 256).map(|i| ((i as f32) - 256.0) / 128.0).collect();
            let s4_bytes = sk::encode_sk_test(&src_trunk, SkCode::S4K);
            sec1.extend_from_slice(&s4_bytes);

            // Section 4: 1 layer x 2 Inkling2 experts (n_in=256, n_ff=256, S4_K, s_xform=0).
            let mut sec4 = Vec::new();
            let mut sec3 = Vec::new();
            for e in 0..2u16 {
                let body_off = sec4.len() as u64;
                let gu_vals: Vec<f32> = (0..512 * 256).map(|i| ((i % 17) as f32 - 8.0) * 0.1 * (e as f32 + 1.0)).collect();
                let dn_vals: Vec<f32> = (0..256 * 256).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
                let gu_enc = sk::encode_sk_test(&gu_vals, SkCode::S4K);
                let dn_enc = sk::encode_sk_test(&dn_vals, SkCode::S4K);
                let dn_off = gu_enc.len() as u32;
                sec4.extend_from_slice(&gu_enc);
                sec4.extend_from_slice(&dn_enc);
                let body_bytes = (gu_enc.len() + dn_enc.len()) as u32;

                let mut ent = [0u8; 32];
                ent[0..2].copy_from_slice(&e.to_le_bytes());
                ent[2] = SkCode::S4K.id();
                ent[3] = SkCode::S4K.id();
                ent[8..16].copy_from_slice(&body_off.to_le_bytes());
                ent[16..20].copy_from_slice(&body_bytes.to_le_bytes());
                ent[20..24].copy_from_slice(&dn_off.to_le_bytes());
                sec3.extend_from_slice(&ent);
            }
            // Append v1.1 vram_load_order [1, 0].
            sec3.extend_from_slice(&1u16.to_le_bytes());
            sec3.extend_from_slice(&0u16.to_le_bytes());

            let manifest = serde_json::json!({
                "arch": "inkling2",
                "build": "test-inkling2",
                "num_physical_layers": 1,
                "num_experts_per_layer": 2,
                "s_xform": 0,
                "chat_template": "{{ messages }}",
                "config": {
                    "text_config": {
                        "num_hidden_layers": 1,
                        "hidden_size": 256,
                        "intermediate_size": 256,
                        "n_routed_experts": 2,
                        "num_experts_per_tok": 1,
                        "vocab_size": 128,
                        "unpadded_vocab_size": 128,
                        "num_attention_heads": 2,
                        "num_key_value_heads": 2,
                        "head_dim": 32,
                        "layer_types": ["sliding_attention"],
                    }
                },
                "trunk_tensors": [
                    {"name": "model.norm.weight", "format": "F32", "shape": [4], "offset": 0, "bytes": 16},
                    {"name": "blk.0.attn_q.weight", "format": "S4_K", "shape": [2, 256], "offset": s4_off, "bytes": s4_bytes.len()},
                ]
            });

            build_strata_file(&path, layout, StrataProfile::Tiered, &manifest, &sec1, &sec3, 1, &sec4, skippable);
            assert!(is_strata_magic(&path));

            let g = Gguf::open(&path).unwrap();
            assert_eq!(g.get("general.architecture").unwrap().as_str(), Some(crate::inkling2::ARCH));
            assert_eq!(g.get("tokenizer.chat_template").unwrap().as_str(), Some("{{ messages }}"));
            assert!(g.tensors.contains_key("output_norm.weight"));
            assert!(g.tensors.contains_key("blk.0.attn_q.weight"));
            assert!(g.tensors.contains_key("blk.0.ffn_gate_up_exps.weight"));
            assert!(g.tensors.contains_key("blk.0.ffn_down_exps.weight"));

            let q_t = g.tensors.get("blk.0.attn_q.weight").unwrap();
            assert_eq!(q_t.dims, vec![256, 2]);
            assert_eq!(q_t.ty, GGML_TYPE_Q8_0);

            let gu_t = g.tensors.get("blk.0.ffn_gate_up_exps.weight").unwrap();
            assert_eq!(gu_t.dims, vec![256, 512, 2]);
            assert_eq!(gu_t.ty, GGML_TYPE_Q4_0);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn strata_vision_and_engram_shards_are_tagged_non_model() {
        let dir = temp_dir("shards");
        let vpath = dir.join("vis.strata");
        let epath = dir.join("eng.strata");
        let mv = serde_json::json!({"arch": "inkling2_vision", "trunk_tensors": []});
        let me = serde_json::json!({"arch": "hy4_flash", "trunk_tensors": []});
        build_strata_file(&vpath, StrataLayout::Page4K, StrataProfile::VisionShard, &mv, &[], &[], 0, &[], false);
        build_strata_file(&epath, StrataLayout::Page4K, StrataProfile::EngramShard, &me, &[], &[], 0, &[], false);

        let gv = Gguf::head(&vpath).unwrap();
        assert_eq!(gv.get("general.type").unwrap().as_str(), Some("mmproj"));
        let ge = Gguf::head(&epath).unwrap();
        assert_eq!(ge.get("general.type").unwrap().as_str(), Some("engram_shard"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn strata_embedded_hf_tokenizer_json_roundtrips() {
        let dir = temp_dir("hf_tok");
        let path = dir.join("tok.strata");
        let hf_tok = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 0, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
            "post_processor": null,
            "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
            "model": {
                "type": "BPE",
                "vocab": {"<|endoftext|>": 0, "h": 1, "i": 2, "hi": 3},
                "merges": ["h i"]
            }
        });
        let manifest = serde_json::json!({
            "arch": "hy4_flash",
            "tokenizer_json": serde_json::to_string(&hf_tok).unwrap(),
            "trunk_tensors": [],
            "config": {"text_config": {"num_hidden_layers": 1, "eos_token_id": 0}}
        });
        build_strata_file(&path, StrataLayout::Page4K, StrataProfile::Tiered, &manifest, &[], &[], 0, &[], false);

        let g = Gguf::open(&path).unwrap();
        let tok = crate::tokenizer::Tokenizer::from_gguf(&g).unwrap();
        assert_eq!(tok.encode("hi").unwrap(), vec![3]);
        assert_eq!(tok.decode(&[3]).unwrap(), "hi");
        assert!(tok.eos_ids().contains(&0));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
