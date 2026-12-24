//! Fixtures shared by the unit tests: a tiny GGUF that both the CPU reference and a GPU forward can run, so tests
//! that need a whole model build one in a temp file instead of needing `STRATA_MODEL`.

use std::path::Path;

/// A backend's required kernels, doing nothing; a launch over no rows is an error, as on a card.
#[allow(unused_macros)]
macro_rules! idle_kernels {
    () => {
        fn memset(&self, _dst: &$crate::backend::Buf) -> anyhow::Result<()> { Ok(()) }
        fn sync(&self) -> anyhow::Result<()> { Ok(()) }
        fn graph(&self, _key: u64, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> { f() }
        fn gemm(&self, _ty: $crate::quant::GgmlType, _r: usize, _c: usize, _t: u64, _nt: usize, _x: u64, _xs: usize, _nx: usize, _xr: u64, _y: u64, _ys: usize, _act: i32) -> anyhow::Result<()> { Ok(()) }
        fn gemm_dense(&self, _w: &$crate::backend::GpuTensor, n: usize, _x: u64, _xs: usize, _y: u64, _ys: usize, _act: i32) -> anyhow::Result<()> {
            anyhow::ensure!(n > 0, "launch gemm_dense: zero rows");
            Ok(())
        }
        fn gemv(&self, _w: &$crate::backend::GpuTensor, _x: u64, _y: u64) -> anyhow::Result<()> { Ok(()) }
        fn gemvn(&self, _w: &$crate::backend::GpuTensor, _x: u64, _xs: usize, _y: u64, _ys: usize, _nt: usize) -> anyhow::Result<()> { Ok(()) }
        fn gemvq(&self, _w: &$crate::backend::GpuTensor, _x: u64, _xs: usize, _xq: u64, _y: u64, _ys: usize, _nt: usize) -> anyhow::Result<()> { Ok(()) }
        fn moe_gemv(&self, _ty: $crate::quant::GgmlType, _r: usize, _c: usize, _w: u64, _s: usize, _ids: u64, _k: usize, _x: u64, _xs: usize, _xg: usize, _y: u64, _pair: Option<(i64, i64)>, _xq: u64) -> anyhow::Result<()> { Ok(()) }
        fn dequant(&self, _w: &$crate::backend::GpuTensor, _r: usize, _out: u64) -> anyhow::Result<()> { Ok(()) }
        fn quant_xq(&self, _x: u64, _xs: usize, _n: usize, _nt: usize, _out: u64) -> anyhow::Result<()> { Ok(()) }
        fn rms_norm(&self, _x: u64, _xs: usize, _w: u64, _out: u64, _os: usize, _n: usize, r: usize, _eps: f32) -> anyhow::Result<()> {
            anyhow::ensure!(r > 0, "launch rms_norm: zero rows");
            Ok(())
        }
        fn rms_norm_q(&self, _x: u64, _xs: usize, _w: u64, _out: u64, _os: usize, _n: usize, r: usize, _eps: f32, _xq: u64, _res: u64) -> anyhow::Result<()> {
            anyhow::ensure!(r > 0, "launch rms_norm: zero rows");
            Ok(())
        }
        fn argmax_rows(&self, _x: u64, _n: usize, _r: usize, _out: u64) -> anyhow::Result<()> { Ok(()) }
        fn l2_norm(&self, _x: u64, _n: usize, _p: usize, _s: usize, _r: usize, _eps: f32) -> anyhow::Result<()> { Ok(()) }
        fn rope_pairs(&self, _x: u64, _s: usize, _h: usize, _p: usize, _nr: usize, _step: u64, _base: f32, _lo: usize, _hi: usize) -> anyhow::Result<()> { Ok(()) }
        fn rms_norm_rope_kv(&self, _x: u64, _xs: usize, _w: u64, _out: u64, _n: usize, _r: usize, _eps: f32, _p: usize, _nr: usize, _step: u64, _base: f32, _v: u64, _kc: u64, _vc: u64) -> anyhow::Result<()> { Ok(()) }
        fn add(&self, _x: u64, _y: u64, _n: usize) -> anyhow::Result<()> { Ok(()) }
        fn swiglu(&self, _g: u64, _u: u64, _n: usize) -> anyhow::Result<()> { Ok(()) }
        fn ssm_gates(&self, _b: u64, _g: u64, _d: u64, _a: u64, _n: usize, _nv: usize) -> anyhow::Result<()> { Ok(()) }
        fn conv_silu(&self, _qkv: u64, _st: u64, _w: u64, _y: u64, _ch: usize, _kw: usize, _nn: usize, _eps: f32) -> anyhow::Result<()> { Ok(()) }
        fn deltanet(&self, _y: u64, _s: u64, _b: u64, _g: u64, _d: u64, _a: u64, _o: u64, _nk: usize, _nv: usize, _i: bool, _dk: usize, _dv: usize, _sc: f32, _t: usize, _ych: usize, _snap: u64, _nsnap: usize) -> anyhow::Result<()> { Ok(()) }
        fn conv_seq(&self, _qkv: u64, _st: u64, _w: u64, _y: u64, _ch: usize, _kw: usize, _t: usize, _snap: u64, _nsnap: usize) -> anyhow::Result<()> { Ok(()) }
        fn dflash2_conv(&self, _x: u64, _dw: u64, _base: u64, _out: u64, _h: usize, _gs: usize, _k: usize, _t: usize, _part: usize) -> anyhow::Result<()> { Ok(()) }
        fn attn_prefill_m(&self, _q: u64, _kc: u64, _vc: u64, _qg: u64, _out: u64, _step: u64, _t: usize, _nh: usize, _nkv: usize, _hd: usize, _sc: f32, _qm: u64, _mw: usize, _sink: u64, _win: usize) -> anyhow::Result<()> { Ok(()) }
        fn moe_combine_seq(&self, _x: u64, _ye: u64, _wts: u64, _inv: u64, _k: usize, _sh: u64, _sg: u64, _n: usize, _t: usize) -> anyhow::Result<()> { Ok(()) }
        fn norm_gate(&self, _o: u64, _w: u64, _z: u64, _n: usize, _h: usize, _eps: f32) -> anyhow::Result<()> { Ok(()) }
        fn kv_store(&self, _k: u64, _v: u64, _kc: u64, _vc: u64, _n: usize, _t: usize, _step: u64, _hd: usize) -> anyhow::Result<()> { Ok(()) }
        fn attn_decode_gq(&self, _q: u64, _kc: u64, _vc: u64, _qg: u64, _out: u64, _part: u64, _step: u64, _nh: usize, _nkv: usize, _hd: usize, _sc: f32, _gq: i32, _nt: usize, _sink: u64, _win: usize) -> anyhow::Result<()> { Ok(()) }
        fn router_topk(&self, _p: u64, _n: usize, _k: usize, _es: f32, _ids: u64, _wts: u64, _t: usize, _sig: bool) -> anyhow::Result<()> { Ok(()) }
        fn moe_route(&self, _p: u64, _n: usize, _k: usize, _es: f32, _tbl: u64, _ids: u64, _wts: u64, _sl: u64, _wh: u64, _h: u64, _mb: u64, _nh: usize, _ho: usize, _step: u64, _t: usize, _pid: u64, _sig: bool, _hid: u64, _hmin: i32) -> anyhow::Result<()> { Ok(()) }
        fn moe_combine(&self, _x: u64, _ye: u64, _w: u64, _k: usize, _sh: u64, _sg: u64, _mb: u64, _yo: usize, _step: u64, _sl: u64, _n: usize, _t: usize) -> anyhow::Result<()> { Ok(()) }
    };
}
#[allow(unused_imports)]
pub(crate) use idle_kernels;

/// A small GGUF put together in memory.
#[derive(Default)]
pub(crate) struct TinyGguf { kvs: Vec<u8>, n_kv: u64, hdr: Vec<u8>, body: Vec<u8>, n_tensors: u64 }

#[allow(dead_code)]  // tests/overlap.rs builds this file too and uses a part of it
impl TinyGguf {
    pub(crate) fn new(arch: &str) -> Self {
        let mut g = Self::default();
        g.str("general.architecture", arch);
        g
    }
    fn put(b: &mut Vec<u8>, s: &str) { b.extend((s.len() as u64).to_le_bytes()); b.extend(s.as_bytes()); }
    /// A metadata value of GGUF type `ty`.
    pub(crate) fn raw(&mut self, k: &str, ty: u32, value: &[u8]) { Self::put(&mut self.kvs, k); self.kvs.extend(ty.to_le_bytes()); self.kvs.extend(value); self.n_kv += 1; }
    pub(crate) fn str(&mut self, k: &str, v: &str) { let mut p = Vec::new(); Self::put(&mut p, v); self.raw(k, 8, &p); }
    pub(crate) fn u32(&mut self, k: &str, v: usize) { self.raw(k, 4, &(v as u32).to_le_bytes()); }
    pub(crate) fn i32s(&mut self, k: &str, v: &[i32]) {
        let mut p = [5u32.to_le_bytes(), (v.len() as u32).to_le_bytes(), [0; 4]].concat();
        p.extend(v.iter().flat_map(|x| x.to_le_bytes()));
        self.raw(k, 9, &p);
    }
    pub(crate) fn f32(&mut self, k: &str, v: f32) { self.raw(k, 6, &v.to_le_bytes()); }
    /// A tensor of GGUF type `ty` from its bytes.
    pub(crate) fn tensor(&mut self, name: &str, dims: &[u64], ty: u32, data: &[u8]) {
        Self::put(&mut self.hdr, name);
        self.hdr.extend((dims.len() as u32).to_le_bytes());
        for &d in dims { self.hdr.extend(d.to_le_bytes()); }
        self.hdr.extend(ty.to_le_bytes());
        self.hdr.extend((self.body.len() as u64).to_le_bytes());
        self.body.extend_from_slice(data);
        self.body.resize(self.body.len().next_multiple_of(32), 0);
        self.n_tensors += 1;
    }
    /// An F32 tensor whose value `i` is `f(i)`.
    pub(crate) fn floats(&mut self, name: &str, dims: &[u64], mut f: impl FnMut(usize) -> f32) {
        let data: Vec<u8> = (0..dims.iter().product::<u64>() as usize).flat_map(|i| f(i).to_le_bytes()).collect();
        self.tensor(name, dims, 0, &data);
    }
    pub(crate) fn body_len(&self) -> usize { self.body.len() }
    pub(crate) fn bytes(&self) -> Vec<u8> {
        let mut g = b"GGUF".to_vec();
        g.extend(3u32.to_le_bytes());
        g.extend(self.n_tensors.to_le_bytes());
        g.extend(self.n_kv.to_le_bytes());
        g.extend(&self.kvs);
        g.extend(&self.hdr);
        g.resize(g.len().next_multiple_of(32), 0);
        g.extend(&self.body);
        g
    }
    pub(crate) fn write(&self, path: &Path) { std::fs::write(path, self.bytes()).unwrap(); }
}

/// Write a tiny dense qwen3 (1 block, 64 wide, 1 head, vocab 8) to `path`: the smallest model that loads through
/// `Model::load` and runs on a GPU backend. `seed_off` varies the weights, so two such files differ.
pub(crate) fn make_qwen3(path: &Path, seed_off: usize) { qwen3_file(path, seed_off, None) }

/// `make_qwen3` with an all-zero Q8_0 `per_layer_token_embd.weight` of `rows` rows of 32 values: 34 bytes a row, so
/// rows straddle 4096-byte pages. The file has no `ple` metadata; a test sets `Model::ple` itself.
pub(crate) fn make_qwen3_ple_table(path: &Path, rows: u64) { qwen3_file(path, 0, Some(rows)) }

fn qwen3_file(path: &Path, seed_off: usize, ple_rows: Option<u64>) {
    let mut g = TinyGguf::new("qwen3");
    g.u32("qwen3.block_count", 1);
    g.u32("qwen3.embedding_length", 64);
    g.u32("qwen3.feed_forward_length", 64);
    g.u32("qwen3.attention.head_count", 1);
    g.u32("qwen3.attention.head_count_kv", 1);
    g.u32("qwen3.attention.key_length", 64);
    g.f32("qwen3.attention.layer_norm_rms_epsilon", 1e-6);
    let mut seed = seed_off;
    let mut add_t = |name: &str, dims: &[u64], scale: f32| {
        seed += 1;
        g.floats(name, dims, |i| if scale == 0.0 { 1.0 } else { (((seed * 29 + i * 13 + 3) % 89) as f32 - 44.0) * scale });
    };
    add_t("token_embd.weight", &[64, 8], 0.02);
    add_t("output_norm.weight", &[64], 0.0);
    add_t("output.weight", &[64, 8], 0.02);
    add_t("blk.0.attn_norm.weight", &[64], 0.0);
    add_t("blk.0.ffn_norm.weight", &[64], 0.0);
    add_t("blk.0.attn_q_norm.weight", &[64], 0.0);
    add_t("blk.0.attn_k_norm.weight", &[64], 0.0);
    add_t("blk.0.attn_q.weight", &[64, 64], 0.01);
    add_t("blk.0.attn_k.weight", &[64, 64], 0.01);
    add_t("blk.0.attn_v.weight", &[64, 64], 0.01);
    add_t("blk.0.attn_output.weight", &[64, 64], 0.01);
    add_t("blk.0.ffn_gate.weight", &[64, 64], 0.01);
    add_t("blk.0.ffn_up.weight", &[64, 64], 0.01);
    add_t("blk.0.ffn_down.weight", &[64, 64], 0.01);
    if let Some(rows) = ple_rows { g.tensor("per_layer_token_embd.weight", &[32, rows], 8, &vec![0; 34 * rows as usize]); }  // Q8_0
    g.write(path);
}

/// Write a tiny `qwen3moe` (1 block, 64 wide, 4 experts, every tensor F32) to `path`: the smallest MoE that loads
/// through `Model::load`, so the expert cache can be built over it without a device.
pub(crate) fn make_qwen3moe(path: &Path) { make_qwen3moe_sized(path, 1, 4) }

/// `make_qwen3moe` with `layers` MoE blocks of `n_expert` experts each.
pub(crate) fn make_qwen3moe_sized(path: &Path, layers: usize, n_expert: usize) {
    const N: usize = 64;
    let mut g = TinyGguf::new("qwen3moe");
    g.str("tokenizer.ggml.model", "gpt2");
    g.u32("qwen3moe.block_count", layers);
    g.u32("qwen3moe.embedding_length", N);
    g.u32("qwen3moe.feed_forward_length", N);
    g.u32("qwen3moe.attention.head_count", 1);
    g.u32("qwen3moe.attention.head_count_kv", 1);
    g.u32("qwen3moe.attention.key_length", N);
    g.f32("qwen3moe.attention.layer_norm_rms_epsilon", 1e-6);
    g.u32("qwen3moe.expert_count", n_expert);
    g.u32("qwen3moe.expert_used_count", 2);
    g.u32("qwen3moe.expert_feed_forward_length", N);
    let mut seed = 5u32;
    let mut add_t = |name: &str, dims: &[u64], scale: f32| g.floats(name, dims, |_| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        if scale == 0.0 { 1.0 } else { scale * ((seed >> 8) as f32 / 16777216.0 * 2.0 - 1.0) }
    });
    let n = N as u64;
    add_t("token_embd.weight", &[n, 8], 0.02);
    add_t("output_norm.weight", &[n], 0.0);
    add_t("output.weight", &[n, 8], 0.02);
    for l in 0..layers {
        add_t(&format!("blk.{l}.attn_norm.weight"), &[n], 0.0);
        add_t(&format!("blk.{l}.ffn_norm.weight"), &[n], 0.0);
        add_t(&format!("blk.{l}.attn_q.weight"), &[n, n], 0.01);
        add_t(&format!("blk.{l}.attn_k.weight"), &[n, n], 0.01);
        add_t(&format!("blk.{l}.attn_v.weight"), &[n, n], 0.01);
        add_t(&format!("blk.{l}.attn_output.weight"), &[n, n], 0.01);
        add_t(&format!("blk.{l}.ffn_gate_inp.weight"), &[n, n_expert as u64], 0.01);
        add_t(&format!("blk.{l}.ffn_gate_exps.weight"), &[n, n, n_expert as u64], 0.01);
        add_t(&format!("blk.{l}.ffn_up_exps.weight"), &[n, n, n_expert as u64], 0.01);
        // A dense tensor between the experts splits their mapped pages into three ranges, as a real file's do.
        add_t(&format!("blk.{l}.ffn_norm_dense.weight"), &[n, n], 0.01);
        add_t(&format!("blk.{l}.ffn_down_exps.weight"), &[n, n, n_expert as u64], 0.01);
        add_t(&format!("blk.{l}.attn_q_norm.weight"), &[n], 0.0);
        add_t(&format!("blk.{l}.attn_k_norm.weight"), &[n], 0.0);
    }
    g.write(path);
}
