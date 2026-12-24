//! Inkling 2 attention on a Q8 cache (and the other formats) against a CPU reference that decodes the cache itself.
mod common;
use common::{down, up};
use rusting_strata::backend::{Backend, cuda::Gpu};
use std::io::Write;

const GUARD: usize = 16;
const SENTINEL: u32 = 0x7fc0_1234;

fn values(n: usize, seed: usize) -> Vec<f32> {
    (0..n).map(|i| ((((i * 17 + seed * 23) % 251) as f32) - 125.0) / 128.0).collect()
}

fn packed_q8(rows: usize, nkv: usize, hd: usize, seed: usize) -> Vec<u16> {
    let mut bytes = Vec::new();
    for head in 0..rows * nkv {
        for column in 0..hd {
            bytes.push((((head * 13 + column * 7 + seed * 11) % 241) as i16 - 120) as i8 as u8);
        }
        for block in 0..hd / 32 {
            let scale = half::f16::from_f32((1 + (head + block + seed) % 5) as f32 / 512.0);
            bytes.extend_from_slice(&scale.to_bits().to_le_bytes());
        }
    }
    bytes.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect()
}

// Decode the stored cache independently on the CPU. Turbo stores a signed Walsh rotation;
// decoding applies the inverse transform after reading the stored centroid and norm.
fn cpu_cache(words: &[u16], mode: &str, rows: usize, hd: usize) -> Vec<f32> {
    let b: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut out = vec![0.; rows * hd];
    let half = |at: usize| half::f16::from_bits(u16::from_le_bytes([b[at], b[at + 1]])).to_f32();
    let stride = match mode {
        "f16" => 2 * hd,
        "q8" => hd + hd / 16,
        "q4" | "turbo4" | "turbo2" => hd / 2 + hd / 16,
        "turbo3" => 3 * hd / 8 + 2 * ((hd + 127) / 128),
        "q2" => 3 * hd / 8,
        _ => panic!("unknown cache format"),
    };
    for row in 0..rows {
        let base = row * stride;
        for col in 0..hd {
            out[row * hd + col] = match mode {
                "f16" => half(base + 2 * col),
                "q8" => (b[base + col] as i8 as f32) * half(base + hd + 2 * (col / 32)),
                "q4" => {
                    (((b[base + col / 2] >> (4 * (col % 2))) & 15) as i32 - 8) as f32
                        * half(base + hd / 2 + 2 * (col / 32))
                }
                "q2" => {
                    let q = ((b[base + col / 4] >> (2 * (col % 4))) & 3) as f32;
                    q.mul_add(half(base + hd / 4 + 2 * (col / 32)),
                        half(base + hd / 4 + hd / 16 + 2 * (col / 32)))
                }
                "turbo3" => {
                    // 3-bit packing: 2-bit code plane at we/4, 1-bit sign plane at hd/4 + we/8, one fp16 norm
                    // per 128-value group at 3*hd/8. Matches kv_turbo::dequantize3 byte-for-byte.
                    let mag = (b[base + col / 4] >> (2 * (col % 4))) & 3;
                    let sign = (b[base + hd / 4 + col / 8] >> (col % 8)) & 1;
                    let c = rusting_strata::quant::kv_turbo::bits_centroids(3)[(mag | (sign << 2)) as usize];
                    c * half(base + 3 * hd / 8 + 2 * (col / 128))
                }
                _ => {
                    let q = ((b[base + col / 2] >> (4 * (col % 2))) & 15) as usize;
                    let bits = match mode { "turbo4" => 4, _ => 2 };
                    let c = rusting_strata::quant::kv_turbo::bits_centroids(bits)[q];
                    c * half(base + hd / 2)
                }
            };
        }
        if mode != "f16" {
            for value in &mut out[row * hd..(row + 1) * hd] {
                *value = half::f16::from_f32(*value).to_f32();
            }
        }
        if mode.starts_with("turbo") {
            let values: &mut [f32; 128] = (&mut out[row * hd..(row + 1) * hd])
                .try_into().expect("Turbo fixture has 128 dimensions");
            rusting_strata::quant::kv_turbo::rotate_inverse(values);
        }
    }
    out
}

fn cpu_attention(
    q: &[f32],
    r: &[f32],
    sink: &[f32],
    gate: &[f32],
    k: &[f32],
    v: &[f32],
    bias: &[f32],
    rows: usize,
    nt: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    nr: usize,
    ext: usize,
    pos: usize,
) -> Vec<f32> {
    let mut out = vec![0.; nt * nh * hd];
    for t in 0..nt {
        for h in 0..nh {
            let pos = pos + t;
            assert!(pos < rows);
            let qi = (t * nh + h) * hd;
            let kv = h / (nh / nkv);
            let mut logits = Vec::new();
            for row in 0..=pos {
                let mut x = 0.;
                for c in 0..hd {
                    x += q[qi + c] * k[(row * nkv + kv) * hd + c] / (hd as f32).sqrt();
                }
                let dist = pos - row;
                if dist < ext {
                    for c in 0..nr {
                        x += r[(t * nh + h) * nr + c] * bias[dist * nr + c];
                    }
                }
                logits.push(x - sink[t * nh + h]);
            }
            rusting_strata::cpu::ops::softmax_sink(&mut logits, Some(0.0));
            for c in 0..hd {
                let mut x = 0.;
                for row in 0..=pos {
                    x += logits[row] * v[(row * nkv + kv) * hd + c];
                }
                out[qi + c] = x * rusting_strata::cpu::ops::sigmoid(gate[qi + c]);
            }
        }
    }
    out
}
fn assert_oracle(name: &str, expected: &[f32], actual: &[f32]) {
    assert_eq!(expected.len(), actual.len(), "{name}: oracle shape");
    for (i, (&a, &b)) in expected.iter().zip(actual).enumerate() {
        assert!(
            a.is_finite() && b.is_finite() && (a - b).abs() <= 5e-5 + 5e-5 * a.abs().max(b.abs()),
            "{name}: oracle mismatch {i}: {a} vs {b}"
        );
    }
}

fn guarded(gpu: &dyn Backend, n: usize) -> rusting_strata::backend::Buf {
    up(gpu, &vec![f32::from_bits(SENTINEL); n + 2 * GUARD])
}

fn read_guarded(gpu: &dyn Backend, buf: &rusting_strata::backend::Buf, case: &str) -> Vec<f32> {
    let all = down::<f32>(gpu, buf);
    assert!(all[..GUARD].iter().chain(&all[all.len()-GUARD..]).all(|x| x.to_bits() == SENTINEL), "{case}: guard overwritten");
    let data = &all[GUARD..all.len()-GUARD];
    assert!(data.iter().all(|x| x.is_finite()), "{case}: non-finite or unwritten output");
    data.to_vec()
}

// Probe the driver/device independently of Gpu::new: missing NVRTC and kernel failures
// after a device is present must remain test failures, not be classified as no CUDA.
fn cuda_skip_reason() -> Option<&'static str> {
    use cudarc::driver::{CudaContext, sys};
    if let Ok(value) = std::env::var("STRATA_TEST_BACKENDS") {
        let selected: Vec<_> = value.split(',').map(str::trim).filter(|x| !x.is_empty()).collect();
        if !selected.is_empty() && !selected.iter().any(|x| x.eq_ignore_ascii_case("cuda")) {
            return Some("CUDA backend was filtered out");
        }
    }
    if !unsafe { sys::is_culib_present() } { return Some("NVIDIA driver library is unavailable"); }
    match CudaContext::device_count() {
        Ok(0) => Some("no CUDA device is available"),
        Ok(_) => None,
        Err(e) if e.0 == sys::CUresult::CUDA_ERROR_NO_DEVICE => Some("no CUDA device is available"),
        Err(e) => panic!("CUDA device probe failed: {e:?}"),
    }
}

fn report_cuda_skip(reason: &str) {
    eprintln!("SKIP: {reason}");
    if let Some(path) = std::env::var_os("GITHUB_STEP_SUMMARY") {
        let result = std::fs::OpenOptions::new().create(true).append(true).open(path)
            .and_then(|mut summary| writeln!(summary, "CUDA Q8 attention coverage skipped: {reason}."));
        if let Err(error) = result {
            eprintln!("Could not write GITHUB_STEP_SUMMARY: {error}");
            let _ = writeln!(std::io::stderr().lock(),
                "::warning title=CUDA Q8 attention coverage skipped::{reason}. Could not write the GitHub step summary ({:?}).",
                error.kind());
        }
    }
}

#[test]
fn q8_attention_cases() {
    if let Some(reason) = cuda_skip_reason() { report_cuda_skip(reason); return; }
    common::set_kv("q8", "q8");
    let gpu = Gpu::new(0).expect("CUDA backend initialization must succeed after device probe");
    assert_eq!(gpu.kv_mode, 1);
    let gpu = &gpu as &dyn Backend;
    let mut count = 0;
    for seed in [1, 2, 3] {
        for (rows, nh, nr, pointer, pos, hd) in [
            (1, 1, 28, false, 0, 128), (63, 2, 32, false, 62, 128), (64, 4, 40, false, 63, 128),
            (65, 1, 28, false, 64, 128), (127, 2, 32, false, 126, 128), (128, 4, 40, false, 127, 128),
            (129, 4, 28, false, 128, 128), (65, 2, 32, true, 63, 128), (65, 2, 32, true, 64, 128),
            (65, 2, 32, true, 65, 128), (129, 1, 40, true, 130943, 128),
            (65, 2, 28, false, 64, 32), (65, 2, 28, false, 64, 64),
        ] {
            let (nkv, ext) = (1, 8);
            let q = up(gpu, &values(nh * hd, seed));
            let r = up(gpu, &values(nh * nr, seed + 1));
            let sink = up(gpu, &values(nh, seed + 2));
            let gate = up(gpu, &values(nh * hd, seed + 3));
            let k = up(gpu, &packed_q8(rows, nkv, hd, seed + 4));
            let v = up(gpu, &packed_q8(rows, nkv, hd, seed + 5));
            let bias = up(gpu, &values(ext * nr, seed + 6));
            let score = guarded(gpu, nh * rows.div_ceil(64) * (hd + 2));
            let out = guarded(gpu, nh * hd);
            let scratch_addr = score.addr() + (GUARD * 4) as u64;
            let out_addr = out.addr() + (GUARD * 4) as u64;
            if pointer {
                let position = up(gpu, &[pos as i32]);
                gpu.ink_attn_pos(q.addr(), r.addr(), sink.addr(), gate.addr(), k.addr(), v.addr(), bias.addr(), scratch_addr, out_addr,
                    rows, rows, position.addr(), nh, nkv, hd, nr, ext).unwrap();
            } else {
                gpu.ink_attn(q.addr(), r.addr(), sink.addr(), gate.addr(), k.addr(), v.addr(), bias.addr(), scratch_addr, out_addr,
                    rows, pos, nh, nkv, hd, nr, ext).unwrap();
            }
            let name = format!("decode_seed{seed}_rows{rows}_gqa{nh}_hd{hd}_nr{nr}_ptr{pointer}_pos{pos}");
            read_guarded(gpu, &score, &name);
            let got = read_guarded(gpu, &out, &name);
            // The reference has no ring: a position past the rows has wrapped.
            if pos < rows {
                let k = cpu_cache(&packed_q8(rows, nkv, hd, seed + 4), "q8", rows * nkv, hd);
                let v = cpu_cache(&packed_q8(rows, nkv, hd, seed + 5), "q8", rows * nkv, hd);
                assert_oracle(&name, &cpu_attention(&values(nh * hd, seed), &values(nh * nr, seed + 1), &values(nh, seed + 2),
                    &values(nh * hd, seed + 3), &k, &v, &values(ext * nr, seed + 6), rows, 1, nh, nkv, hd, nr, ext, pos), &got);
            }
            count += 1;
        }
        for (pos, nt, nh, separate, hd, win) in [
            (0, 64, 1, true, 128, 0), (67, 21, 2, true, 128, 0),
            (33, 64, 4, false, 128, 0), (17, 256, 4, true, 128, 0),
            (17, 21, 2, true, 32, 0), (17, 21, 2, true, 64, 0),
            (17, 21, 5, true, 128, 0), (17, 21, 2, true, 128, 8),
        ] {
            let (nkv, nr, ext) = (1, 28, 8);
            let q = up(gpu, &values(nt * nh * hd, seed));
            let r = up(gpu, &values(nt * nh * nr, seed + 1));
            let sink = up(gpu, &values(nt * nh, seed + 2));
            let gate = up(gpu, &values(nt * nh * hd, seed + 3));
            let k = up(gpu, &packed_q8(if separate { pos.max(1) } else { pos + nt }, nkv, hd, seed + 4));
            let v = up(gpu, &packed_q8(if separate { pos.max(1) } else { pos + nt }, nkv, hd, seed + 5));
            let new_k = up(gpu, &packed_q8(nt, nkv, hd, seed + 6));
            let new_v = up(gpu, &packed_q8(nt, nkv, hd, seed + 7));
            let bias = up(gpu, &values(ext * nr, seed + 8));
            let out = guarded(gpu, nt * nh * hd);
            gpu.ink_attn_prefill(q.addr(), r.addr(), sink.addr(), gate.addr(), k.addr(), v.addr(),
                if separate { new_k.addr() } else { 0 }, if separate { new_v.addr() } else { 0 }, bias.addr(),
                out.addr() + (GUARD * 4) as u64, pos, nt, nh, nkv, hd, nr, ext, if separate { pos.max(1) } else { pos + nt }, win).unwrap();
            let name = format!("prefill_seed{seed}_pos{pos}_nt{nt}_gqa{nh}_hd{hd}_win{win}_new{separate}");
            let got = read_guarded(gpu, &out, &name);
            if win == 0 {
                let cache = |old: usize, new: usize| {
                    if !separate { return cpu_cache(&packed_q8(pos + nt, nkv, hd, seed + old), "q8", (pos + nt) * nkv, hd); }
                    let mut c = cpu_cache(&packed_q8(pos.max(1), nkv, hd, seed + old), "q8", pos.max(1) * nkv, hd);
                    c.truncate(pos * nkv * hd);
                    c.extend(cpu_cache(&packed_q8(nt, nkv, hd, seed + new), "q8", nt * nkv, hd));
                    c
                };
                assert_oracle(&name, &cpu_attention(&values(nt * nh * hd, seed), &values(nt * nh * nr, seed + 1), &values(nt * nh, seed + 2),
                    &values(nt * nh * hd, seed + 3), &cache(4, 6), &cache(5, 7), &values(ext * nr, seed + 8), pos + nt, nt, nh, nkv, hd, nr, ext, pos), &got);
            }
            count += 1;
        }
    }
    assert_eq!(count, 63, "all required planned Q8 cases must execute");
    for (k_mode, v_mode) in [
        ("f16", "f16"), ("q4", "q4"), ("q2", "q2"),
        ("turbo4", "turbo4"), ("turbo3", "turbo3"), ("turbo2", "turbo2"),
        ("q8", "f16"), ("f16", "q8"), ("q4", "q8"),
    ] {
        common::set_kv(k_mode, v_mode);
        let fallback = Gpu::new(0).expect("required fallback CUDA backend must initialize");
        let gpu = &fallback as &dyn Backend;
        let (rows, nt, nh, nkv, hd, nr, ext) = (65, 17, 2, 1, 128, 28, 8);
        let q_cpu = values(nt * nh * hd, 11);
        let r_cpu = values(nt * nh * nr, 12);
        let sink_cpu = values(nt * nh, 13);
        let gate_cpu = values(nt * nh * hd, 14);
        let bias_cpu = values(ext * nr, 17);
        let q = up(gpu, &q_cpu);
        let r = up(gpu, &r_cpu);
        let sink = up(gpu, &sink_cpu);
        let gate = up(gpu, &gate_cpu);
        let k = up(gpu, &values(rows * nkv * hd, 15));
        let v = up(gpu, &values(rows * nkv * hd, 16));
        let kc = gpu.zeros::<u16>(gpu.kv_words(rows * nkv * hd, hd)).unwrap();
        let vc = gpu.zeros::<u16>(gpu.kv_words_v(rows * nkv * hd, hd)).unwrap();
        let step = up(gpu, &[0i32]);
        gpu.kv_store(k.addr(), v.addr(), kc.addr(), vc.addr(), nkv * hd, rows, step.addr(), hd).unwrap();
        let bias = up(gpu, &bias_cpu);
        let out = guarded(gpu, nt * nh * hd);
        gpu.ink_attn_prefill(q.addr(), r.addr(), sink.addr(), gate.addr(), kc.addr(), vc.addr(), 0, 0,
            bias.addr(), out.addr() + (GUARD * 4) as u64, rows - nt, nt, nh, nkv, hd, nr, ext, rows, 0).unwrap();
        let name = format!("fallback_k{k_mode}_v{v_mode}");
        let k_cpu=cpu_cache(&down::<u16>(gpu, &kc), k_mode, rows, hd);
        let v_cpu=cpu_cache(&down::<u16>(gpu, &vc), v_mode, rows, hd);
        let prefill=read_guarded(gpu, &out, &name);
        assert_oracle(&name, &cpu_attention(&q_cpu,&r_cpu,&sink_cpu,&gate_cpu,&k_cpu,&v_cpu,&bias_cpu,rows,nt,nh,nkv,hd,nr,ext,rows-nt), &prefill);
        let score = guarded(gpu, nh * rows.div_ceil(64) * (hd + 2));
        let decode = guarded(gpu, nh * hd);
        gpu.ink_attn(q.addr(), r.addr(), sink.addr(), gate.addr(), kc.addr(), vc.addr(), bias.addr(),
            score.addr() + (GUARD * 4) as u64, decode.addr() + (GUARD * 4) as u64,
            rows, rows - 1, nh, nkv, hd, nr, ext).unwrap();
        read_guarded(gpu, &score, &name);
        let decoded=read_guarded(gpu, &decode, &name);
        assert_oracle(&name, &cpu_attention(&q_cpu,&r_cpu,&sink_cpu,&gate_cpu,&k_cpu,&v_cpu,&bias_cpu,rows,1,nh,nkv,hd,nr,ext,rows-1), &decoded);
        count += 1;
    }
    assert_eq!(count, 72, "all existing planned cases must execute");
    // Two distinct KV heads, each shared by two query heads: check both outputs against
    // independently decoded cache rows, and ensure exchanging the heads is detectable.
    let (rows, nt, nh, nkv, hd, nr, ext) = (65, 17, 4, 2, 128, 28, 8);
    let q_cpu = values(nt * nh * hd, 21);
    let r_cpu = values(nt * nh * nr, 22);
    let sink_cpu = values(nt * nh, 23);
    let gate_cpu = values(nt * nh * hd, 24);
    let bias_cpu = values(ext * nr, 25);
    let kw = packed_q8(rows, nkv, hd, 26);
    let vw = packed_q8(rows, nkv, hd, 27);
    let k_cpu = cpu_cache(&kw, "q8", rows * nkv, hd);
    let v_cpu = cpu_cache(&vw, "q8", rows * nkv, hd);
    let (q, r, sink, gate, bias, k, v) = (up(gpu, &q_cpu), up(gpu, &r_cpu), up(gpu, &sink_cpu),
        up(gpu, &gate_cpu), up(gpu, &bias_cpu), up(gpu, &kw), up(gpu, &vw));
    let prefill = guarded(gpu, nt * nh * hd);
    gpu.ink_attn_prefill(q.addr(), r.addr(), sink.addr(), gate.addr(), k.addr(), v.addr(), 0, 0,
        bias.addr(), prefill.addr() + (GUARD * 4) as u64, rows - nt, nt, nh, nkv, hd, nr, ext, rows, 0).unwrap();
    let expected = cpu_attention(&q_cpu, &r_cpu, &sink_cpu, &gate_cpu, &k_cpu, &v_cpu, &bias_cpu,
        rows, nt, nh, nkv, hd, nr, ext, rows - nt);
    let actual = read_guarded(gpu, &prefill, "nkv2 prefill");
    assert_oracle("nkv2 prefill", &expected, &actual);
    let score = guarded(gpu, nh * rows.div_ceil(64) * (hd + 2));
    let decode = guarded(gpu, nh * hd);
    gpu.ink_attn(q.addr(), r.addr(), sink.addr(), gate.addr(), k.addr(), v.addr(), bias.addr(),
        score.addr() + (GUARD * 4) as u64, decode.addr() + (GUARD * 4) as u64,
        rows, rows - 1, nh, nkv, hd, nr, ext).unwrap();
    let expected_decode = cpu_attention(&q_cpu, &r_cpu, &sink_cpu, &gate_cpu, &k_cpu, &v_cpu, &bias_cpu,
        rows, 1, nh, nkv, hd, nr, ext, rows - 1);
    let actual_decode = read_guarded(gpu, &decode, "nkv2 decode");
    assert_oracle("nkv2 decode", &expected_decode, &actual_decode);
    read_guarded(gpu, &score, "nkv2 split");
    let mut swapped_k = k_cpu.clone();
    let mut swapped_v = v_cpu.clone();
    for row in 0..rows {
        for c in 0..hd {
            swapped_k.swap((row * nkv) * hd + c, (row * nkv + 1) * hd + c);
            swapped_v.swap((row * nkv) * hd + c, (row * nkv + 1) * hd + c);
        }
    }
    let wrong_prefill = cpu_attention(&q_cpu, &r_cpu, &sink_cpu, &gate_cpu, &swapped_k, &swapped_v, &bias_cpu,
        rows, nt, nh, nkv, hd, nr, ext, rows - nt);
    for h in 0..nh {
        assert!((0..nt).any(|t| expected[(t * nh + h) * hd..(t * nh + h + 1) * hd].iter()
            .zip(&wrong_prefill[(t * nh + h) * hd..(t * nh + h + 1) * hd])
            .any(|(a, b)| (a - b).abs() > 1e-4)), "nkv2 prefill swap must be detectable for query head {h}");
    }
    let wrong = cpu_attention(&q_cpu, &r_cpu, &sink_cpu, &gate_cpu, &swapped_k, &swapped_v, &bias_cpu,
        rows, 1, nh, nkv, hd, nr, ext, rows - 1);
    for h in 0..nh {
        assert!(expected_decode[h * hd..(h + 1) * hd].iter().zip(&wrong[h * hd..(h + 1) * hd])
            .any(|(a, b)| (a - b).abs() > 1e-4), "nkv2 swap must be detectable for query head {h}");
    }
    count += 1;
    assert_eq!(count, 73, "all required planned cases must execute");
    eprintln!("executed {count} attention cases, with split, output and guard checks");
}
