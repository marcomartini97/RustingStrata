//! LoRA adapters: the GGUF file and its factors by tensor name.
use crate::files::gguf::Gguf;
use anyhow::Context;
use std::collections::HashMap;
use std::path::Path;

/// Dense LoRA targets that the CUDA GPU path applies at run time (`lora_rows`) instead of baking F32 copies.
pub fn gpu_runtime_lora_target(name: &str) -> bool {
    name.ends_with(".attn_output.weight")
        || name.ends_with(".ssm_out.weight")
        || name.ends_with(".ffn_down_shexp.weight")
        || name.ends_with(".ffn_down.weight")
        || name.ends_with(".ple_value.weight")
}

#[derive(Clone)]
pub struct LoraEntry {
    pub rank: usize,
    pub in_dim: usize,
    pub out_dim: usize,
    pub n_expert: usize,
    pub a: Vec<Vec<f32>>,
    pub b: Vec<Vec<f32>>,
}

#[derive(Clone)]
pub struct Lora {
    pub scale: f32,
    pub alpha: f32,
    pub entries: HashMap<String, LoraEntry>,
}

pub fn load_lora(path: &str, scale: f32) -> anyhow::Result<Lora> {
    use crate::quant::GgmlType;
    use crate::files::weights::Tensor;
    anyhow::ensure!(scale.is_finite(), "lora: {path}: scale must be finite");
    let g = Gguf::open(Path::new(path))?;
    let alpha = g.meta.get("adapter.lora.alpha")
        .or_else(|| g.meta.get("adapter.lora_alpha"))
        .and_then(|v| v.as_f32())
        .unwrap_or(0.0);
    let mut bases = std::collections::BTreeSet::new();
    for name in g.tensors.keys() {
        if let Some(b) = name.strip_suffix(".lora_a") { bases.insert(b.to_string()); }
        if let Some(b) = name.strip_suffix(".lora_b") { bases.insert(b.to_string()); }
    }
    let mut entries = HashMap::new();
    for base in bases {
        let a_info = g.tensors.get(&format!("{base}.lora_a")).context("missing lora_a")?;
        let b_info = g.tensors.get(&format!("{base}.lora_b")).context("missing lora_b")?;
        let a_t = Tensor { ty: GgmlType::from_u32(a_info.ty)?, cols: a_info.dims[0] as usize, rows: a_info.dims[1..].iter().product::<u64>() as usize, data: g.bytes(a_info), scale: 1.0 };
        let b_t = Tensor { ty: GgmlType::from_u32(b_info.ty)?, cols: b_info.dims[0] as usize, rows: b_info.dims[1..].iter().product::<u64>() as usize, data: g.bytes(b_info), scale: 1.0 };
        let a_flat = a_t.to_f32();
        let b_flat = b_t.to_f32();
        let a_dims = &a_info.dims;
        let b_dims = &b_info.dims;
        anyhow::ensure!(a_dims.len() >= 2 && b_dims.len() >= 2, "lora: {base}: rank or dimensions missing");
        let n_expert = *a_dims.get(2).unwrap_or(&1) as usize;
        anyhow::ensure!(*b_dims.get(2).unwrap_or(&1) as usize == n_expert, "lora: {base}: expert count differs between lora_a and lora_b");
        // Embedding LoRAs in GGUF store lora_a as [rank, n_vocab] (row-indexed by token id) and lora_b as [rank, n_embd].
        if base == "token_embd.weight" && a_dims[0] == b_dims[0] {
            let rank = a_dims[0] as usize;
            let n_vocab = a_dims[1] as usize;
            let n_embd = b_dims[1] as usize;
            anyhow::ensure!(rank > 0 && n_vocab > 0 && n_embd > 0 && n_expert == 1, "lora: {base}: invalid embedding adapter dimensions");
            anyhow::ensure!(a_flat.len() >= n_vocab * rank, "lora: {base}: truncated lora_a");
            anyhow::ensure!(b_flat.len() >= n_embd * rank, "lora: {base}: truncated lora_b");
            entries.insert(base, LoraEntry {
                rank, in_dim: n_vocab, out_dim: n_embd, n_expert: 1,
                a: vec![a_flat[..n_vocab * rank].to_vec()],
                b: vec![b_flat[..n_embd * rank].to_vec()],
            });
            continue;
        }
        let in_dim = a_dims[0] as usize;
        let rank = a_dims[1] as usize;
        let out_dim = b_dims[1] as usize;
        anyhow::ensure!(rank > 0 && in_dim > 0 && out_dim > 0 && n_expert > 0, "lora: {base}: empty dimension");
        anyhow::ensure!(b_dims[0] as usize == rank, "lora: {base}: lora_b rank {} != lora_a rank {rank}", b_dims[0]);
        anyhow::ensure!(a_flat.len() >= n_expert * rank * in_dim, "lora: {base}: truncated lora_a");
        anyhow::ensure!(b_flat.len() >= n_expert * out_dim * rank, "lora: {base}: truncated lora_b");
        let mut a_experts = vec![vec![0f32; rank * in_dim]; n_expert];
        let mut b_experts = vec![vec![0f32; out_dim * rank]; n_expert];
        for e in 0..n_expert {
            for r in 0..rank {
                for i in 0..in_dim {
                    a_experts[e][r * in_dim + i] = a_flat[(r + e * rank) * in_dim + i];
                }
                for o in 0..out_dim {
                    b_experts[e][o * rank + r] = b_flat[(o + e * out_dim) * rank + r];
                }
            }
        }
        entries.insert(base, LoraEntry { rank, in_dim, out_dim, n_expert, a: a_experts, b: b_experts });
    }
    Ok(Lora { scale, alpha, entries })
}
