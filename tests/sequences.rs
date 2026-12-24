//! Every model behind the shared sequence interface, on tiny files of its architecture: a text that goes back to a mark
//! and forks that run side by side, on the CPU and split over two cards. No model file is needed.
mod common;
use common::{forks_are_apart, goes_back_like_fresh, write_gguf};
use rusting_strata::files::gguf::{Gguf, Value::{self, *}};

const N: u64 = 128;
const VOCAB: u64 = 48;

fn file(arch: &str, keys: &[(&str, Value)], tensors: &[(String, Vec<u64>)]) -> Gguf {
    let p = std::env::temp_dir().join(format!("strata-seq-{}-{arch}-{}.gguf", std::process::id(), tensors.len()));
    let mut kvs = vec![("general.architecture".to_string(), Str(arch.into()))];
    kvs.extend(keys.iter().map(|(k, v)| (format!("{arch}.{k}"), v.clone())));
    write_gguf(&p, &kvs, tensors);
    let g = Gguf::open(&p).unwrap();
    // The mapping keeps the bytes.
    let _ = std::fs::remove_file(&p);
    g
}
fn us(v: &[u32]) -> Value { Arr(v.iter().map(|&x| U32(x)).collect()) }
fn fs(v: &[f32]) -> Value { Arr(v.iter().map(|&x| F32(x)).collect()) }

struct Tensors(Vec<(String, Vec<u64>)>);
impl Tensors {
    fn new() -> Self {
        let mut t = Tensors(vec![]);
        t.add("token_embd.weight", &[N, VOCAB]);
        t.add("output.weight", &[N, VOCAB]);
        t.add("output_norm.weight", &[N]);
        t
    }
    fn add(&mut self, name: &str, dims: &[u64]) { self.0.push((name.into(), dims.to_vec())); }
    fn layer(&mut self, il: usize, ts: &[(&str, &[u64])]) { for (n, d) in ts { self.add(&format!("blk.{il}.{n}"), d); } }
    /// A dense FFN, or routed experts on `inp` values with a shared one.
    fn ffn(&mut self, il: usize, dense: bool, inp: u64) {
        if dense { return self.layer(il, &[("ffn_gate.weight", &[N, 192]), ("ffn_up.weight", &[N, 192]), ("ffn_down.weight", &[192, N])]); }
        self.layer(il, &[("ffn_gate_inp.weight", &[N, 4]), ("exp_probs_b.bias", &[4]), ("ffn_gate_exps.weight", &[inp, 64, 4]), ("ffn_up_exps.weight", &[inp, 64, 4]), ("ffn_down_exps.weight", &[64, inp, 4]),
            ("ffn_gate_shexp.weight", &[N, 64]), ("ffn_up_shexp.weight", &[N, 64]), ("ffn_down_shexp.weight", &[64, N])]);
    }
}

macro_rules! check {
    ($m:expr) => {{
        // The settings and the GPU belong to the whole process.
        let gpu = common::gpu_lock();
        let mut m = $m.unwrap();
        goes_back_like_fresh(&mut m, VOCAB as u32, 1e-3, |m, ids| m.prefill(ids));
        forks_are_apart(&m, VOCAB as u32, 1e-3, |m, ids| m.prefill(ids));
        drop(m);
        common::split_is_like_one(&gpu, VOCAB as u32, 5e-3, || $m.unwrap(), |m, ids| m.prefill(ids));
    }};
}

#[test]
fn glm() {
    let keys = [("block_count", U32(2)), ("nextn_predict_layers", U32(0)), ("embedding_length", U32(128)), ("feed_forward_length", U32(192)), ("leading_dense_block_count", U32(1)), ("context_length", U32(512)),
        ("attention.head_count", U32(64)), ("attention.head_count_kv", us(&[0, 1])), ("attention.layer_norm_rms_epsilon", F32(1e-5)), ("attention.layer_norm_epsilon", F32(1e-5)), ("ssm.conv_kernel", U32(4)),
        ("kda.head_dim", U32(128)), ("kda.gate_lower_bound", F32(-5.0)), ("attention.q_lora_rank", U32(64)), ("attention.kv_lora_rank", U32(64)), ("attention.key_length_mla", U32(64)), ("attention.value_length_mla", U32(64)),
        ("attention.indexer.head_count", U32(2)), ("attention.indexer.key_length", U32(64)), ("attention.indexer.top_k", U32(16)), ("attention.indexer.kpool", U32(4)), ("hyper_connection.count", U32(4)), ("hyper_connection.epsilon", F32(1e-5)),
        ("hyper_connection.sinkhorn_iterations", U32(3)), ("expert_count", U32(4)), ("expert_used_count", U32(2)), ("expert_feed_forward_length", U32(64)), ("expert_shared_feed_forward_length", U32(64)), ("expert_shared_count", U32(1)),
        ("expert_weights_norm", U32(1)), ("expert_weights_scale", F32(1.0)), ("swiglu_clamp_exp", fs(&[10.0; 2])), ("swiglu_clamp_shexp", fs(&[10.0; 2])), ("expert_gating_func", U32(2))];
    let g = file("glm5-next", &keys, &Tensors::new().0);
    let all = rusting_strata::models::glm::GlmConfig::from_gguf(&g).unwrap().expected_tensors();
    let g = file("glm5-next", &keys, &all);
    check!(rusting_strata::models::glm::forward::GlmModel::new(&g));
}

#[test]
fn gemma4() {
    let keys = [("block_count", U32(2)), ("embedding_length", U32(128)), ("attention.head_count", U32(4)), ("attention.head_count_kv", us(&[2, 2])), ("attention.sliding_window_pattern", us(&[1, 0])), ("feed_forward_length", us(&[192, 192])),
        ("attention.layer_norm_rms_epsilon", F32(1e-5)), ("attention.sliding_window", U32(16)), ("context_length", U32(512)), ("attention.key_length_swa", U32(32)), ("attention.key_length", U32(64)), ("rope.freq_base_swa", F32(1e4)), ("rope.freq_base", F32(1e6))];
    let mut t = Tensors::new();
    t.add("rope_freqs.weight", &[32]);
    for (il, hd) in [(0, 32), (1, 64)] {
        t.layer(il, &[("attn_norm.weight", &[N]), ("attn_q.weight", &[N, 4 * hd]), ("attn_k.weight", &[N, 2 * hd]), ("attn_v.weight", &[N, 2 * hd]), ("attn_output.weight", &[4 * hd, N]), ("attn_q_norm.weight", &[hd]), ("attn_k_norm.weight", &[hd]),
            ("post_attention_norm.weight", &[N]), ("ffn_norm.weight", &[N]), ("post_ffw_norm.weight", &[N]), ("layer_output_scale.weight", &[1])]);
        t.ffn(il, true, N);
    }
    let g = file("gemma4", &keys, &t.0);
    check!(rusting_strata::models::gemma4::forward::Gemma4Model::new(&g));
}

#[test]
fn hy4() {
    let keys = [("block_count", U32(2)), ("embedding_length", U32(128)), ("context_length", U32(512)), ("attention.head_count", us(&[2, 2])), ("attention.head_count_kv", U32(1)), ("attention.sliding_window_pattern", us(&[1, 0])), ("attention.sliding_window", U32(16)),
        ("swiglu_clamp_exp", fs(&[10.0; 2])), ("hyper_connection.count", U32(4)), ("hyper_connection.epsilon", F32(1e-5)), ("hyper_connection.magnitude", F32(2.0)), ("expert_gating_func", U32(2)), ("expert_shared_count", U32(1)),
        ("attention.indexer.top_k", U32(16)), ("attention.indexer.kpool", U32(4)), ("attention.indexer.kpool_select_tail", Bool(true)), ("attention.key_length_mla", U32(96)), ("attention.value_length_mla", U32(64)), ("attention.kv_lora_rank", U32(64)),
        ("rope.dimension_count", U32(32)), ("rope.freq_base", F32(1e6)), ("rope.freq_base_swa", F32(1e4)), ("attention.layer_norm_rms_epsilon", F32(1e-5)), ("expert_count", U32(4)), ("expert_used_count", U32(2)), ("expert_weights_scale", F32(1.0)),
        ("expert_weights_norm", U32(1)), ("leading_dense_block_count", U32(1))];
    let mut t = Tensors::new();
    let hc = |t: &mut Tensors, p: &str, rows: u64| { t.add(&format!("{p}_fn.weight"), &[4 * N, rows]); t.add(&format!("{p}_base.weight"), &[rows]); t.add(&format!("{p}_scale.weight"), &[2]); };
    hc(&mut t, "output_hc", 4);
    for il in 0..2 {
        for s in ["attn", "ffn"] { hc(&mut t, &format!("blk.{il}.hc_{s}"), 8); }
        t.layer(il, &[("attn_norm.weight", &[N]), ("attn_q_a.weight", &[N, 64]), ("attn_q_a_norm.weight", &[64]), ("attn_q_b.weight", &[64, 192]), ("attn_kv_a_mqa.weight", &[N, 96]), ("attn_kv_a_norm.weight", &[64]), ("attn_k_b.weight", &[64, 64, 2]),
            ("attn_v_b.weight", &[64, 64, 2]), ("attn_sinks.weight", &[2]), ("attn_gate.weight", &[N, 128]), ("attn_output.weight", &[128, N]), ("post_attention_norm.weight", &[N]), ("ffn_norm.weight", &[N]), ("post_ffw_norm.weight", &[N])]);
        t.ffn(il, il == 0, 64);
    }
    t.layer(1, &[("ffn_routed_down.weight", &[N, 64]), ("ffn_routed_up.weight", &[64, N]), ("indexer.attn_k.weight", &[N, 64]), ("indexer.k_norm.weight", &[64]), ("indexer_compressor_value.weight", &[64, 64]), ("indexer_compressor_gate.weight", &[64, 64]),
        ("indexer_compressor_ape.weight", &[64, 4]), ("indexer_compressor_norm.weight", &[64]), ("indexer.attn_q_b.weight", &[64, 128]), ("indexer.proj.weight", &[N, 2])]);
    let g = file("hy_v4_flash", &keys, &t.0);
    check!(rusting_strata::models::hy4::forward::Hy4Model::new(&g));
}

#[test]
fn kolibri() {
    let keys = [("block_count", U32(3)), ("embedding_length", U32(128)), ("context_length", U32(512)), ("attention.sliding_window_pattern", us(&[1, 0, 0])), ("attention.indexer.types", us(&[0, 1, 0])), ("attention.kv_source_map", us(&[0, 1, 1])),
        ("attention.key_length", U32(64)), ("attention.value_length", U32(64)), ("rope.dimension_count", U32(64)), ("attention.head_count", U32(4)), ("attention.head_count_kv", U32(2)), ("expert_gating_func", U32(2)), ("expert_shared_count", U32(1)),
        ("expert_weights_norm", U32(0)), ("rope.freq_base", F32(1e4)), ("attention.layer_norm_rms_epsilon", F32(1e-5)), ("expert_count", U32(4)), ("expert_used_count", U32(2)), ("leading_dense_block_count", U32(1)), ("attention.sliding_window", U32(16)),
        ("attention.indexer.top_k", U32(8)), ("attention.indexer.candidate_block_size", U32(8)), ("attention.indexer.candidate_top_k_blocks", U32(4))];
    let mut t = Tensors::new();
    for il in 0..3 {
        t.layer(il, &[("attn_norm.weight", &[N]), ("attn_q.weight", &[N, 256]), ("attn_q_norm.weight", &[64]), ("attn_output.weight", &[256, N]), ("post_attention_norm.weight", &[N]), ("ffn_norm.weight", &[N]), ("post_ffw_norm.weight", &[N])]);
        if il < 2 { t.layer(il, &[("attn_k.weight", &[N, 128]), ("attn_v.weight", &[N, 128]), ("attn_k_norm.weight", &[64])]); }
        t.ffn(il, il == 0, N);
    }
    let g = file("kolibri1", &keys, &t.0);
    check!(rusting_strata::models::kolibri::forward::KolibriModel::new(&g));
}

#[test]
fn gigachat4() {
    let arch = rusting_strata::models::gigachat4::ARCH;
    let keys = [("block_count", U32(2)), ("embedding_length", U32(128)), ("context_length", U32(512)), ("attention.recurrent_layers", us(&[1, 0])), ("expert_gating_func", U32(2)), ("expert_shared_count", U32(1)), ("attention.head_count_kv", U32(1)),
        ("attention.key_length_mla", U32(96)), ("attention.value_length_mla", U32(64)), ("attention.kv_lora_rank", U32(64)), ("rope.dimension_count", U32(32)), ("attention.key_length", U32(96)), ("attention.value_length", U32(64)),
        ("attention.layer_norm_rms_epsilon", F32(1e-5)), ("attention.head_count", U32(2)), ("attention.q_lora_rank", U32(64)), ("rope.freq_base", F32(1e4)), ("attention.indexer.head_count", U32(2)), ("attention.indexer.key_length", U32(64)),
        ("attention.indexer.top_k", U32(12)), ("ssm.conv_kernel", U32(4)), ("ssm.state_size", U32(32)), ("ssm.group_count", U32(4)), ("ssm.time_step_rank", U32(4)), ("ssm.inner_size", U32(128)), ("expert_count", U32(4)), ("expert_used_count", U32(2)),
        ("leading_dense_block_count", U32(1)), ("expert_weights_scale", F32(1.0)), ("expert_weights_norm", U32(1)), ("swiglu_clamp_exp", fs(&[10.0; 2])), ("swiglu_clamp_shexp", fs(&[10.0; 2]))];
    let mut t = Tensors::new();
    let gated = |t: &mut Tensors, p: &str, n: u64| { t.add(&format!("{p}_gate_up.weight"), &[n, 4]); t.add(&format!("{p}_gate_down.weight"), &[4, n]); };
    gated(&mut t, "output_norm", N);
    for il in 0..2 {
        for s in ["attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"] { t.layer(il, &[(&format!("{s}.weight"), &[N])]); gated(&mut t, &format!("blk.{il}.{s}"), N); }
        t.ffn(il, il == 0, N);
    }
    t.layer(0, &[("attn_qkv.weight", &[N, 384]), ("attn_gate.weight", &[N, 128]), ("ssm_alpha.weight", &[N, 4]), ("ssm_beta.weight", &[N, 4]), ("ssm_a", &[4]), ("ssm_dt.bias", &[4]), ("ssm_conv1d.weight", &[4, 384]), ("ssm_norm.weight", &[32]), ("ssm_out.weight", &[128, N])]);
    t.layer(1, &[("attn_gate.weight", &[N, 128]), ("attn_q_a.weight", &[N, 64]), ("attn_q_a_norm.weight", &[64]), ("attn_q_b.weight", &[64, 192]), ("attn_kv_a_mqa.weight", &[N, 96]), ("attn_kv_a_norm.weight", &[64]), ("attn_k_b.weight", &[64, 64, 2]),
        ("attn_v_b.weight", &[64, 64, 2]), ("attn_output.weight", &[128, N]), ("indexer.attn_q_b.weight", &[64, 128]), ("indexer.attn_k.weight", &[N, 64]), ("indexer.k_norm.weight", &[64]), ("indexer.proj.weight", &[N, 2])]);
    for s in ["attn_q_a_norm", "attn_kv_a_norm"] { gated(&mut t, &format!("blk.1.{s}"), 64); }
    let g = file(arch, &keys, &t.0);
    check!(rusting_strata::models::gigachat4::forward::GigaChat4Model::new(&g));
}

#[test]
fn muse_glimmer() {
    let arch = rusting_strata::models::muse_glimmer::ARCH;
    let keys = [("block_count", U32(2)), ("embedding_length", U32(128)), ("feed_forward_length", U32(192)), ("context_length", U32(512)), ("attention.sliding_window_pattern", us(&[1, 0])), ("attention.head_count", U32(4)), ("attention.head_count_kv", U32(2)),
        ("attention.key_length", U32(64)), ("attention.value_length", U32(64)), ("attention.layer_norm_rms_epsilon", F32(1e-5)), ("rope.freq_base", F32(1e4)), ("attention.sliding_window", U32(16))];
    let mut t = Tensors::new();
    for il in 0..2 {
        t.layer(il, &[("attn_norm.weight", &[N]), ("attn_q.weight", &[N, 256]), ("attn_k.weight", &[N, 128]), ("attn_v.weight", &[N, 128]), ("attn_gate.weight", &[N, 256]), ("attn_output.weight", &[256, N]), ("attn_q_norm.weight", &[64]), ("attn_k_norm.weight", &[64]),
            ("post_attention_norm.weight", &[N]), ("ffn_norm.weight", &[N]), ("post_ffw_norm.weight", &[N])]);
        t.ffn(il, true, N);
    }
    let g = file(arch, &keys, &t.0);
    check!(rusting_strata::models::muse_glimmer::forward::MuseModel::new(&g));
}
