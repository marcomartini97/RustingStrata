use super::*;

/// The SSSE3 shared path gives the plain shared path's bits (`affine_dot1` / `affine_kernel`, what a build without
/// AVX2 runs by default), for one and four activations, on random blocks and on blocks of the extreme codes.
#[cfg(all(target_arch = "x86_64", target_feature = "ssse3"))]
#[test]
fn shared_ssse3_matches_shared_path() {
    type One = fn(&[u8], &[Q8K]) -> f32;
    type Four = fn(&[u8], [&[Q8K]; 4]) -> [f32; 4];
    let cases: [(GgmlType, One, Four); 20] = [
        (GgmlType::Q4K, shared_ssse3::dot_q4k, shared_ssse3::dot4_q4k),
        (GgmlType::IQ2XXS, shared_ssse3::dot_iq2xxs, shared_ssse3::dot4_iq2xxs),
        (GgmlType::Q8_0, shared_ssse3::dot_q8_0, shared_ssse3::dot4_q8_0),
        (GgmlType::IQ1S, shared_ssse3::dot_iq1s, shared_ssse3::dot4_iq1s),
        (GgmlType::IQ1M, shared_ssse3::dot_iq1m, shared_ssse3::dot4_iq1m),
        (GgmlType::Q5K, shared_ssse3::dot_q5k, shared_ssse3::dot4_q5k),
        (GgmlType::Q6K, shared_ssse3::dot_q6k, shared_ssse3::dot4_q6k),
        (GgmlType::IQ4NL, shared_ssse3::dot_iq4nl, shared_ssse3::dot4_iq4nl),
        (GgmlType::IQ4XS, shared_ssse3::dot_iq4xs, shared_ssse3::dot4_iq4xs),
        (GgmlType::Q4_0, shared_ssse3::dot_q4::<false, false>, shared_ssse3::dot4_q4::<false, false>),
        (GgmlType::Q4_1, shared_ssse3::dot_q4::<false, true>, shared_ssse3::dot4_q4::<false, true>),
        (GgmlType::Q5_0, shared_ssse3::dot_q4::<true, false>, shared_ssse3::dot4_q4::<true, false>),
        (GgmlType::Q5_1, shared_ssse3::dot_q4::<true, true>, shared_ssse3::dot4_q4::<true, true>),
        (GgmlType::Q2_0, shared_ssse3::dot_q2_0, shared_ssse3::dot4_q2_0),
        (GgmlType::IQ2XS, shared_ssse3::dot_iq2xs, shared_ssse3::dot4_iq2xs),
        (GgmlType::IQ2S, shared_ssse3::dot_iq2s, shared_ssse3::dot4_iq2s),
        (GgmlType::IQ3XXS, shared_ssse3::dot_iq3xxs, shared_ssse3::dot4_iq3xxs),
        (GgmlType::IQ3S, shared_ssse3::dot_iq3s, shared_ssse3::dot4_iq3s),
        (GgmlType::Q2K, shared_ssse3::dot_q2k, shared_ssse3::dot4_q2k),
        (GgmlType::Q3K, shared_ssse3::dot_q3k, shared_ssse3::dot4_q3k)];
    for (ty, one, four) in cases {
        let (plain, plain4) = (affine_dot1::<false>(ty).unwrap(), affine_kernel::<4, false>(ty).unwrap());
        for cols in [2304usize, 18432] {
            let rb = ty.row_bytes(cols as u64);
            let mut r = 0x2545_F491_4F6C_DD1Du64 ^ cols as u64;
            for rep in 0..10 {
                let mut row: Vec<u8> = (0..rb).map(|_| { r ^= r << 13; r ^= r >> 7; r ^= r << 17; r as u8 }).collect();
                for (i, b) in row.chunks_exact_mut(ty.block_bytes()).enumerate() {
                    if rep < 2 { b[2..].fill(if rep == 0 { 0xFF } else { 0 }); }
                    b[0..2].copy_from_slice(&[(i * 7) as u8, 0x2C + (i % 8) as u8 + if (i + rep) % 3 == 0 { 0x80 } else { 0 }]);
                    // Q4_K's dmin: finite too, as in any file.
                    if matches!(ty, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q4_1 | GgmlType::Q5_1) { b[2..4].copy_from_slice(&[(i * 13) as u8, 0x30 + (i % 4) as u8 + if (i + rep) % 2 == 0 { 0x80 } else { 0 }]); }
                    // Q2_K keeps d and dmin at 80 and 82, Q3_K its d at 108: finite ones.
                    if ty == GgmlType::Q2K { b[80..84].copy_from_slice(&[(i * 7) as u8, 0x2C, (i * 13) as u8, 0x30 + if (i + rep) % 2 == 0 { 0x80 } else { 0 }]); }
                    if ty == GgmlType::Q3K { b[108..110].copy_from_slice(&[(i * 7) as u8, 0x2C + if (i + rep) % 3 == 0 { 0x80 } else { 0 }]); }
                    // Q6_K keeps its f16 d at 208, after the scales: a finite one too (random bits or the 0xFF fill
                    // make it NaN, and the two paths may then return different NaN payloads).
                    if ty == GgmlType::Q6K { b[208..210].copy_from_slice(&[(i * 7) as u8, 0x2C + if (i + rep) % 3 == 0 { 0x80 } else { 0 }]); }
                    // IQ1_M keeps its f16 d in the top nibbles of its four scale words: a finite one.
                    if ty == GgmlType::IQ1M { b[55] = (b[55] & 0x0F) | if (i + rep) % 2 == 0 { 0xB0 } else { 0x30 }; }
                }
                let xq: Vec<_> = (0..4).map(|t| quantize_q8k(&(0..cols).map(|i| {
                    r ^= r << 13; r ^= r >> 7; r ^= r << 17;
                    if (i + t) % 61 == 0 { if t % 2 == 0 { 40.0 } else { -40.0 } } else { (r % 2001) as f32 * 0.01 - 10.0 }
                }).collect::<Vec<_>>())).collect();
                let x4 = [&xq[0][..], &xq[1][..], &xq[2][..], &xq[3][..]];
                let (got4, want4) = (four(&row, x4), plain4(&row, x4));
                for (t, x) in xq.iter().enumerate() {
                    let want = plain(&row, x).to_bits();
                    assert_eq!(one(&row, x).to_bits(), want, "{ty:?} {cols} rep {rep}");
                    assert_eq!(got4[t].to_bits(), want4[t].to_bits(), "{ty:?} {cols} rep {rep} activation {t}");
                }
            }
        }
    }
}

/// The SSSE3 IQ and Q2_0 kernels give the scalar kernels' bits, for one and for four activations, on random blocks (every
/// grid index, sign pattern and scale) and on blocks of the extreme codes.
#[cfg(all(target_arch = "x86_64", target_feature = "ssse3"))]
#[test]
fn ssse3_iquants_match_scalar() {
    type One = fn(&[u8], &[Q8K]) -> f32;
    type Four = fn(&[u8], [&[Q8K]; 4]) -> [f32; 4];
    let cases: [(GgmlType, One, One, Four); 8] = [
        (GgmlType::IQ4NL, dot_iq4nl, ssse3::dot_iq4nl, ssse3::dot4_iq4nl),
        (GgmlType::IQ4XS, dot_iq4xs, ssse3::dot_iq4xs, ssse3::dot4_iq4xs),
        (GgmlType::IQ2XXS, dot_iq2xxs, ssse3::dot_iq2xxs, ssse3::dot4_iq2xxs),
        (GgmlType::IQ2XS, dot_iq2xs, ssse3::dot_iq2xs, ssse3::dot4_iq2xs),
        (GgmlType::IQ3XXS, dot_iq3xxs, ssse3::dot_iq3xxs, ssse3::dot4_iq3xxs),
        (GgmlType::IQ3S, dot_iq3s, ssse3::dot_iq3s, ssse3::dot4_iq3s),
        (GgmlType::IQ2S, dot_iq2s, ssse3::dot_iq2s, ssse3::dot4_iq2s),
        (GgmlType::Q2_0, dot_q2_0, ssse3::dot_q2_0, ssse3::dot4_q2_0)];
    for (ty, scalar, one, four) in cases {
        for cols in [2304usize, 18432] {
            let rb = ty.row_bytes(cols as u64);
            let mut r = 0x2545_F491_4F6C_DD1Du64 ^ cols as u64;
            for rep in 0..10 {
                let mut row: Vec<u8> = (0..rb).map(|_| { r ^= r << 13; r ^= r >> 7; r ^= r << 17; r as u8 }).collect();
                for (i, b) in row.chunks_exact_mut(ty.block_bytes()).enumerate() {
                    // rep 0: every other byte 0xFF (top codes, scales and signs); rep 1: all zero codes.
                    if rep < 2 { b[2..].fill(if rep == 0 { 0xFF } else { 0 }); }
                    b[0..2].copy_from_slice(&[(i * 7) as u8, 0x2C + (i % 8) as u8 + if (i + rep) % 3 == 0 { 0x80 } else { 0 }]);
                }
                let xq: Vec<_> = (0..4).map(|t| quantize_q8k(&(0..cols).map(|i| {
                    r ^= r << 13; r ^= r >> 7; r ^= r << 17;
                    if (i + t) % 61 == 0 { if t % 2 == 0 { 40.0 } else { -40.0 } } else { (r % 2001) as f32 * 0.01 - 10.0 }
                }).collect::<Vec<_>>())).collect();
                let got4 = four(&row, [&xq[0], &xq[1], &xq[2], &xq[3]]);
                for (t, x) in xq.iter().enumerate() {
                    let want = scalar(&row, x).to_bits();
                    assert_eq!(one(&row, x).to_bits(), want, "{ty:?} {cols} rep {rep}");
                    assert_eq!(got4[t].to_bits(), want, "{ty:?} {cols} rep {rep} activation {t}");
                }
            }
        }
    }
}

/// The SSSE3 K-quant kernels give the scalar kernels' bits, for one and for four activations (9 and 72 blocks).
#[cfg(all(target_arch = "x86_64", target_feature = "ssse3"))]
#[test]
fn ssse3_k_quants_match_scalar() {
    let cases: [(GgmlType, &[usize], fn(&[u8], &[Q8K]) -> f32, fn(&[u8], &[Q8K]) -> f32, fn(&[u8], [&[Q8K]; 4]) -> [f32; 4]); 3] = [
        (GgmlType::Q4K, &[0, 2], dot_q4k, ssse3::dot_q4k, ssse3::dot4_q4k),
        (GgmlType::Q5K, &[0, 2], dot_q5k, ssse3::dot_q5k, ssse3::dot4_q5k),
        (GgmlType::Q6K, &[208], dot_q6k, ssse3::dot_q6k, ssse3::dot4_q6k)];
    for (ty, scales, scalar, one, four) in cases {
        for cols in [2304usize, 18432] {
            let rb = ty.row_bytes(cols as u64);
            let mut r = 0x9E37_79B9_7F4A_7C15u64 ^ cols as u64;
            for rep in 0..8 {
                let mut row: Vec<u8> = (0..rb).map(|_| { r ^= r << 13; r ^= r >> 7; r ^= r << 17; r as u8 }).collect();
                // Every byte random except the f16 scales: in range, of both signs.
                for (i, b) in row.chunks_exact_mut(ty.block_bytes()).enumerate() {
                    for &o in scales { b[o..o + 2].copy_from_slice(&[(i * 7) as u8, 0x2C + (i % 8) as u8 + if (i + rep) % 3 == 0 { 0x80 } else { 0 }]); }
                }
                let xq: Vec<_> = (0..4).map(|t| quantize_q8k(&(0..cols).map(|i| {
                    r ^= r << 13; r ^= r >> 7; r ^= r << 17;
                    // Extremes too: -127 and 127 after quantizing.
                    if (i + t) % 61 == 0 { if t % 2 == 0 { 40.0 } else { -40.0 } } else { (r % 2001) as f32 * 0.01 - 10.0 }
                }).collect::<Vec<_>>())).collect();
                let got4 = four(&row, [&xq[0], &xq[1], &xq[2], &xq[3]]);
                for (t, x) in xq.iter().enumerate() {
                    let want = scalar(&row, x).to_bits();
                    assert_eq!(one(&row, x).to_bits(), want, "{ty:?} {cols} rep {rep}");
                    assert_eq!(got4[t].to_bits(), want, "{ty:?} {cols} rep {rep} activation {t}");
                }
            }
        }
    }
}

/// A 4-activation kernel must give the bits of the single kernel (72 blocks, and 9: an odd count).
#[test]
fn dot4_matches_four_dots() {
    for ty in [GgmlType::PTQ1_0, GgmlType::PTQ1R, GgmlType::TQ2_0, GgmlType::Q8_0, GgmlType::IQ4NL, GgmlType::Q5K, GgmlType::Q6K, GgmlType::Q4K, GgmlType::Q2K, GgmlType::Q3K, GgmlType::IQ2XXS, GgmlType::IQ2XS, GgmlType::IQ2S, GgmlType::IQ3XXS, GgmlType::IQ3S, GgmlType::IQ1S, GgmlType::IQ1M, GgmlType::Q2_0, GgmlType::IQ4XS] {
        let (Some(dot), Some(dot4)) = (int_dot(ty), int_dot4(ty)) else { continue };
        // Offsets of the f16 scales after the first one.
        let more: &[usize] = match ty { GgmlType::PTQ1_0 => &[26], GgmlType::PTQ1R => &[32], GgmlType::TQ2_0 => &[64], GgmlType::Q2K => &[80, 82], GgmlType::Q3K => &[108], GgmlType::Q4K | GgmlType::Q5K => &[2], _ => &[] };
        for cols in [2304usize, 288, 640, 2560].into_iter().filter(|c| c % ty.block_elems() == 0) {
            let rb = ty.row_bytes(cols as u64);
            let mut row: Vec<u8> = (0..rb).map(|i| (i * 37 % 251) as u8).collect();
            // A valid f16 scale in each block (1.0, 1.5, ...).
            for (i, b) in row.chunks_exact_mut(ty.block_bytes()).enumerate() {
                for &o in [0].iter().chain(more) { b[o..o + 2].copy_from_slice(&[0, 0x3C + (i % 4) as u8]); }
                // IQ1_M keeps its f16 scale in the top nibbles of bytes 49, 51, 53, 55: 0x3C00 = 1.0.
                if ty == GgmlType::IQ1M { b[49] &= 0x0F; b[51] &= 0x0F; b[53] = b[53] & 0x0F | 0xC0; b[55] = b[55] & 0x0F | 0x30; }
            }
            let xq: Vec<_> = (0..4).map(|t| quantize_q8k(&(0..cols).map(|i| ((i * 13 + t * 29) % 97) as f32 * 0.37 - 17.0).collect::<Vec<_>>())).collect();
            let got = dot4(&row, [&xq[0], &xq[1], &xq[2], &xq[3]]);
            for (g, x) in got.iter().zip(&xq) { assert_eq!(g.to_bits(), dot(&row, x).to_bits(), "{ty:?}, {cols} values"); }
        }
    }
}

#[test]
#[cfg(target_feature = "avx2")]
fn q8k_pair_sums_include_padding_and_signs() {
    for n in [1, 32, 255, 256, 511] {
        for value in [-1.0, 0.0, 1.0] {
            let mut x = vec![value; n];
            for i in 0..n { if i % 64 >= 32 { x[i] = -x[i]; } }
            for block in quantize_q8k(&x) {
                for (i, bytes) in block.qs.chunks_exact(32).enumerate() {
                    let sum = bytes.iter().map(|&v| v as i16).sum::<i16>();
                    assert_eq!((block.pairs[i / 2] >> (16 * (i % 2))) as i16, sum);
                }
                assert_eq!(flip(&block).pairs, block.pairs);
            }
        }
    }
}

#[test]
fn expert_batches_match_individual_matvecs() {
    let (cols, rows) = (2048usize, 35usize);
    let xq: Vec<_> = (0..15).map(|t| quantize_q8k(&(0..cols).map(|i|
        ((i * 13 + t * 29) % 97) as f32 * 0.37 - 17.0).collect::<Vec<_>>())).collect();
    for ty in [GgmlType::IQ1S, GgmlType::IQ1M, GgmlType::IQ2XXS, GgmlType::IQ2XS] {
        let Some(dot) = int_dot(ty) else { continue };
        let rb = ty.row_bytes(cols as u64);
        let mut data: Vec<u8> = (0..rows * rb).map(|i| (i * 137 % 251) as u8).collect();
        for b in data.chunks_exact_mut(ty.block_bytes()) {
            if ty == GgmlType::IQ1M {
                b[49] &= 15; b[51] &= 15; b[53] = b[53] & 15 | 0xC0; b[55] = b[55] & 15 | 0x30;
            } else { b[1] = 0x3c; }
        }
        let t = Tensor { ty, cols, rows, data: &data, scale: 0.75 };
        for n in [2, 3, 6, 7, 8, 9, 14, 15] {
            let out = matmul_q8k(&t, &xq[..n], dot);
            for (j, y) in out.iter().enumerate() {
                for (r, row) in data.chunks_exact(rb).enumerate() {
                    assert_eq!(y[r].to_bits(), (dot(row, &xq[j]) * t.scale).to_bits(), "{ty:?} {n}x{rows} [{j},{r}]");
                }
            }
        }
    }
}

/// The 8-row prefill tiles give the bits of the scalar dot per (row, activation), with maddubs and (where the CPU
/// has it) with VNNI, for 7 activations (groups of 3 or 4 plus a tail) and 16 rows, and so the bits of
/// `int_dot` and `int_dot4`: a chunked prefill gives the bits of token-by-token decode.
#[test]
fn x8_tiles_match_dots() {
    let (cols, rows, n) = (2304usize, 16usize, 7usize);
    // Type, block bytes, offset of the f16 scale(s) to keep in range, scalar dot.
    let cases: [(GgmlType, usize, usize, fn(&[u8], &[Q8K]) -> f32); 6] = [
        (GgmlType::Q4K, 144, 0, dot_q4k), (GgmlType::Q5K, 176, 0, dot_q5k), (GgmlType::Q6K, 210, 208, dot_q6k),
        (GgmlType::Q3K, 110, 108, dot_q3k), (GgmlType::Q2K, 84, 80, dot_q2k), (GgmlType::Q8_0, 34, 0, dot_q8_0)];
    let xq: Vec<_> = (0..n).map(|t| quantize_q8k(&(0..cols).map(|i| ((i * 13 + t * 29) % 97) as f32 * 0.37 - 17.0).collect::<Vec<_>>())).collect();
    for (ty, bb, at, scalar) in cases {
        let rb = ty.row_bytes(cols as u64);
        let mut w: Vec<u8> = (0..rows * rb).map(|i| (i * 37 % 251) as u8).collect();
        for (i, b) in w.chunks_exact_mut(bb).enumerate() {
            let f = [0, 0x2C + (i % 4) as u8, 0x66, 0x2E + (i % 3) as u8];
            let k = 4.min(bb - at);
            b[at..at + k].copy_from_slice(&f[..k]);
        }
        let (dot, dot4) = (int_dot(ty).unwrap(), int_dot4(ty).unwrap());
        #[allow(unused_mut)]
        let mut runs: Vec<(&str, Vec<f32>)> = vec![];
        #[cfg(target_feature = "avx2")]
        {
            let mut o = vec![0f32; rows * n];
            assert!(avx2::rows_x8::<false>(ty, &w, rb, &xq, 0.5, &mut o));
            runs.push(("maddubs", o));
            if avx2::has_avx512_vl() {
                let mut o = vec![0f32; rows * n];
                assert!(avx2::vl::rows_x8(ty, &w, rb, &xq, 0.5, &mut o));
                runs.push(("vnni", o));
            }
        }
        for (k, o) in &runs {
            for r in 0..rows {
                let row = &w[r * rb..(r + 1) * rb];
                let v4 = dot4(row, [&xq[0], &xq[1], &xq[2], &xq[3]]);
                for t in 0..4 { assert_eq!(o[r * n + t].to_bits(), (v4[t] * 0.5).to_bits(), "{} {k}: int_dot4, row {r} token {t}", ty.name()); }
                for t in 0..n {
                    let (got, want) = (o[r * n + t], scalar(row, &xq[t]) * 0.5);
                    assert_eq!(got.to_bits(), want.to_bits(), "{} {k}: scalar, row {r} token {t}", ty.name());
                    let id = dot(row, &xq[t]) * 0.5;
                    assert_eq!(got.to_bits(), id.to_bits(), "{} {k}: int_dot, row {r} token {t}", ty.name());
                }
            }
        }
    }
}

/// `group_rows` gives the bits of separate dots, with groups of 1, 5 and 2 inputs.
#[test]
fn group_rows_match_single_dots() {
    let (cols, rows) = (512, 37);
    let xs: Vec<Vec<f32>> = (0..4).map(|t| (0..cols).map(|i| ((i * 13 + t * 29) % 97) as f32 * 0.37 - 17.0).collect()).collect();
    let xq: Vec<_> = xs.iter().map(|x| quantize_q8k(x)).collect();
    let groups: [&[usize]; 5] = [&[2], &[0, 1, 3, 2, 0], &[3, 1], &[1, 2, 3], &[0, 1, 2, 3, 0, 1, 2]];
    for ty in [GgmlType::F16, GgmlType::Q8_0, GgmlType::IQ4NL, GgmlType::Q2_0,
        GgmlType::IQ2XXS, GgmlType::IQ2XS, GgmlType::IQ2S, GgmlType::IQ3XXS, GgmlType::IQ3S, GgmlType::IQ4XS] {
        let rb = ty.row_bytes(cols as u64);
        let bb = ty.block_bytes();
        let data: Vec<Vec<u8>> = (0..groups.len()).map(|m| {
            let mut v: Vec<u8> = (0..rows * rb).map(|i| ((i * 37 + m * 11) % 251) as u8).collect();
            for (i, b) in v.chunks_exact_mut(bb).enumerate() { b[..2].copy_from_slice(&[0, 0x3C + (i % 4) as u8]); }
            v
        }).collect();
        let mats: Vec<(Tensor, &[usize])> = data.iter().zip(groups).map(|(d, g)| (Tensor { ty, cols, rows, data: d, scale: 0.5 }, g)).collect();
        let mut got = vec![0f32; rows * groups.iter().map(|g| g.len()).sum::<usize>()];
        group_rows(&mats, &xs, &mut got);
        let (dot, mut at) = (int_dot(ty), 0);
        let mut row = vec![0.0; cols];
        for (t, g) in &mats {
            for r in 0..rows {
                for &x in g.iter() {
                    let want = if let Some(dot) = dot {
                        dot(&t.data[r * rb..(r + 1) * rb], &xq[x]) * t.scale
                    } else {
                        t.row(r, &mut row);
                        row.iter().zip(&xs[x]).map(|(a, b)| a * b).sum()
                    };
                    assert_eq!(got[at].to_bits(), want.to_bits(), "{ty:?} row {r}");
                    at += 1;
                }
            }
        }
    }
}

/// Batch boundaries can cross matrices; both Q2_0 and the f32 fallback must use the right input row.
#[test]
fn batch_rows_match_individual_matvecs() {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    let (cols, rows, count) = (640, 257, 3);
    let inputs: Vec<Vec<f32>> = (0..count).map(|m| (0..cols).map(|i| ((i * 13 + m * 7) % 101) as f32 / 50.0 - 1.0).collect()).collect();
    for ty in [GgmlType::Q2_0, GgmlType::F32] {
        let rb = ty.row_bytes(cols as u64);
        let data: Vec<Vec<u8>> = (0..count).map(|m| {
            let mut v = vec![0u8; rows * rb];
            if ty == GgmlType::Q2_0 {
                for (i, b) in v.chunks_exact_mut(18).enumerate() {
                    b[..2].copy_from_slice(&f16::from_f32(0.01).to_le_bytes());
                    for (j, q) in b[2..].iter_mut().enumerate() { *q = ((i * 17 + j * 11 + m) % 256) as u8; }
                }
            } else {
                for (i, b) in v.chunks_exact_mut(4).enumerate() { b.copy_from_slice(&(((i + m * 3) % 113) as f32 / 57.0 - 1.0).to_le_bytes()); }
            }
            v
        }).collect();
        let mats: Vec<Tensor> = data.iter().map(|d| Tensor { ty, cols, rows, data: d, scale: 1.0 }).collect();
        let xs: Vec<&[f32]> = inputs.iter().map(Vec::as_slice).collect();
        let mut got = vec![0.0; rows * count];
        pool.install(|| batch_rows(&mats, &xs, &mut got));
        for (i, t) in mats.iter().enumerate() {
            let xq = quantize_q8k(xs[i]);
            let dot = int_dot(ty);
            let mut decoded = vec![0.0; cols];
            for r in 0..rows {
                let want = if let Some(d) = dot { d(&t.data[r * rb..(r + 1) * rb], &xq) }
                    else { t.row(r, &mut decoded); decoded.iter().zip(xs[i]).map(|(a, b)| a * b).sum() };
                assert_eq!(got[i * rows + r], want, "{} matrix {i} row {r}", ty.name());
            }
        }
    }
}

/// Single-thread speed of the trellis kernels: `cargo test --release --lib tq_dot_speed -- --ignored --nocapture`.
#[test]
#[ignore]
fn tq_dot_speed() {
    let mut r = 0x9E3779B97F4A7C15u64;
    let mut rnd = || { r ^= r << 13; r ^= r >> 7; r ^= r << 17; r as u8 };
    let (n, rows) = (2048, 512);
    let x: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.7548777).fract() - 0.5) * 2.0).collect();
    for ty in [GgmlType::TQ2T, GgmlType::TQK6, GgmlType::TQK7] {
        let rb = n / 128 * ty.block_bytes();
        let mut m: Vec<u8> = (0..rows * rb).map(|_| rnd()).collect();
        for b in m.chunks_exact_mut(ty.block_bytes()) { b[..2].copy_from_slice(&f16::from_f32(0.01).to_le_bytes()); }
        let dot = float_dot(ty).unwrap();
        let t = std::time::Instant::now();
        let mut s = 0f32;
        for _ in 0..20 { for row in m.chunks_exact(rb) { s += dot(row, &x); } }
        println!("{}: {:.1} ns a block ({s})", ty.name(), t.elapsed().as_nanos() as f64 / (20 * rows * n / 128) as f64);
        #[cfg(target_feature = "avx2")]
        {
            let dot = match ty { GgmlType::TQ2T => avx2::dot_tq_i::<34>, GgmlType::TQK6 => avx2::dot_tq_i::<26>, _ => avx2::dot_tq_i::<30> };
            let xq = quantize_q8k(&x);
            let t = std::time::Instant::now();
            let mut s = 0f32;
            for _ in 0..20 { for row in m.chunks_exact(rb) { s += dot(row, &xq); } }
            println!("{} int: {:.1} ns a block ({s})", ty.name(), t.elapsed().as_nanos() as f64 / (20 * rows * n / 128) as f64);
            if ty != GgmlType::TQ2T && avx2::has_avx512_tq() {
                // Interleaved, best of 15: the box is shared.
                let k: [(&str, fn(&[u8], &[Q8K]) -> f32); 2] = if ty == GgmlType::TQK6 { [("avx2", avx2::dot_tq_i::<26>), ("avx512", avx2::dot_tq_v::<26>)] }
                    else { [("avx2", avx2::dot_tq_i::<30>), ("avx512", avx2::dot_tq_v::<30>)] };
                let mut best = [f64::MAX; 2];
                for _ in 0..15 { for (j, (_, dot)) in k.iter().enumerate() {
                    let t = std::time::Instant::now();
                    let mut s = 0f32;
                    for _ in 0..4 { for row in m.chunks_exact(rb) { s += dot(row, &xq); } }
                    std::hint::black_box(s);
                    best[j] = best[j].min(t.elapsed().as_nanos() as f64 / (4 * rows * n / 128) as f64);
                } }
                for (j, (name, _)) in k.iter().enumerate() { println!("{} int {name}: best {:.1} ns a block", ty.name(), best[j]); }
            }
        }
    }
}

/// The AVX-512 trellis kernel gives the bits of the AVX2 one (rows of 640 and 2560 values, random activations).
#[cfg(target_feature = "avx2")]
#[test]
fn tq_avx512_matches_avx2() {
    if !avx2::has_avx512_tq() { return eprintln!("no AVX-512 VBMI/VNNI: skipped"); }
    let mut r = 0x9E3779B97F4A7C15u64;
    let mut rnd = || { r ^= r << 13; r ^= r >> 7; r ^= r << 17; r };
    for n in [640, 2560] {
        let x: Vec<f32> = (0..n).map(|_| (rnd() % 20001) as f32 / 10000.0 - 1.0).collect();
        let xq = quantize_q8k(&x);
        for (ty, a, b) in [(GgmlType::TQK6, avx2::dot_tq_i::<26> as fn(&[u8], &[Q8K]) -> f32, avx2::dot_tq_v::<26> as fn(&[u8], &[Q8K]) -> f32), (GgmlType::TQK7, avx2::dot_tq_i::<30>, avx2::dot_tq_v::<30>)] {
            for _ in 0..200 {
                let mut row: Vec<u8> = (0..n / 128 * ty.block_bytes()).map(|_| rnd() as u8).collect();
                for blk in row.chunks_exact_mut(ty.block_bytes()) { blk[..2].copy_from_slice(&f16::from_f32(0.001 + (rnd() % 100) as f32 * 1e-4).to_le_bytes()); }
                assert_eq!(a(&row, &xq).to_bits(), b(&row, &xq).to_bits(), "{} n {n}", ty.name());
            }
        }
    }
}

#[cfg(target_feature = "avx2")]
#[test]
fn mxfp4_dot_matches_grouped_reference() {
    let reference = affine_dot1::<false>(GgmlType::MXFP4).unwrap();
    for n in [32, 224, 256, 288, 768, 4096] {
        let x = quantize_q8k(&(0..n).map(|i| (i as f32 * 0.123).sin()).collect::<Vec<_>>());
        let mut row: Vec<_> = (0..n/32*17).map(|i| (i * 73 + i / 7) as u8).collect();
        for (i, b) in row.chunks_exact_mut(17).enumerate() {
            b[0] = [0, 1, 120, 122, 129, 126, 118][i % 7];
        }
        assert_eq!(avx2::dot_mxfp4(&row, &x).to_bits(), reference(&row, &x).to_bits());
    }
}

/// The trellis kernels equal the f32 dequantized dot on random blocks.
#[test]
fn tq_dots_match_dequant() {
    let mut r = 0x9E3779B97F4A7C15u64;
    let mut rnd = || { r ^= r << 13; r ^= r >> 7; r ^= r << 17; r as u8 };
    let x: Vec<f32> = (0..640).map(|i| ((i as f32 * 0.7548777).fract() - 0.5) * 2.0).collect();
    for ty in [GgmlType::TQ2T, GgmlType::TQK6, GgmlType::TQK7] {
        let mut row: Vec<u8> = (0..5 * ty.block_bytes()).map(|_| rnd()).collect();
        for b in row.chunks_exact_mut(ty.block_bytes()) { b[..2].copy_from_slice(&f16::from_f32(0.01).to_le_bytes()); }
        let mut w = vec![0f32; 640];
        crate::quant::dequant_row(ty, &row, &mut w);
        let want: f64 = w.iter().zip(&x).map(|(&a, &b)| a as f64 * b as f64).sum();
        let got = float_dot(ty).unwrap()(&row, &x);
        assert!(((got as f64 - want) / want.abs().max(1e-3)).abs() < 1e-5, "{}: {got} vs {want}", ty.name());
        #[cfg(target_feature = "avx2")]
        {
            let dot = match ty { GgmlType::TQ2T => avx2::dot_tq_i::<34>, GgmlType::TQK6 => avx2::dot_tq_i::<26>, _ => avx2::dot_tq_i::<30> };
            let mut xp = x.clone();
            xp.resize(768, 0.0);
            let gi = dot(&row, &quantize_q8k(&xp)) as f64;
            let l1: f64 = w.iter().zip(&x).map(|(&a, &b)| (a as f64 * b as f64).abs()).sum();
            assert!((gi - want).abs() < 1e-2 * l1, "{} int: {gi} vs {want}", ty.name());
        }
    }
}

#[cfg(target_feature = "avx2")]
#[test]
fn mxfp4_extreme_activations_and_partial_q8k() {
    let mut row = [0u8; 17 * 17];
    for (i, b) in row.chunks_exact_mut(17).enumerate() {
        b[0] = if i < 2 { i as u8 } else { 120 + i as u8 };
        for j in 0..16 { b[1+j] = (16*i+j) as u8; }
    }
    let mut x = quantize_q8k(&[1.0; 544]);
    for y in &mut x {
        for (i, q) in y.qs.iter_mut().enumerate() { *q = [-128, 127, 0, -1, 23][i % 5]; }
    }
    let reference = affine_dot1::<false>(GgmlType::MXFP4).unwrap();
    for n in 1..=17 {
        let r = &row[..17*n];
        assert_eq!(avx2::dotn_mxfp4(r, [x.as_slice(); 4]), [reference(r, &x); 4]);
    }
}

#[test]
fn shared_integer_layouts_match_dequant_and_batch() {
    let types = [
        GgmlType::Q1_0, GgmlType::Q2_0, GgmlType::PQ2_0, GgmlType::Q2K, GgmlType::Q3K,
        GgmlType::Q4_0, GgmlType::Q4_1, GgmlType::Q4K, GgmlType::Q5_0, GgmlType::Q5_1,
        GgmlType::Q5K, GgmlType::Q6K, GgmlType::Q8_0, GgmlType::Q8_1, GgmlType::Q8K, GgmlType::MXFP4,
        GgmlType::IQ1S, GgmlType::IQ1M, GgmlType::IQ2XXS, GgmlType::IQ2XS, GgmlType::IQ2S,
        GgmlType::IQ3XXS, GgmlType::IQ3S, GgmlType::IQ4NL, GgmlType::IQ4XS,
        GgmlType::NVFP4, GgmlType::PTQ1_0, GgmlType::TQ1_0, GgmlType::TQ2_0,
    ];
    for ty in types {
        let cols = 512 + ty.block_elems();
        let mut row: Vec<u8> = (0..ty.row_bytes(cols as u64)).map(|i| (47 * i + 19) as u8).collect();
        for (i, b) in row.chunks_exact_mut(ty.block_bytes()).enumerate() {
            let set = |b: &mut [u8], at, value| b[at..at + 2].copy_from_slice(&f16::from_f32(value).to_le_bytes());
            let d = if i % 2 == 0 { 0.03125 } else { -0.0234375 };
            match ty {
                GgmlType::IQ1M => {
                    let bits = f16::from_f32(d).to_bits();
                    for j in 0..4 {
                        let at = 49 + 2 * j;
                        b[at] = b[at] & 15 | ((bits >> (j * 4)) as u8 & 15) << 4;
                    }
                }
                GgmlType::Q2K => { set(b, 80, d); set(b, 82, 0.015625); }
                GgmlType::Q3K => set(b, 108, d),
                GgmlType::Q6K => set(b, 208, d),
                GgmlType::PTQ1_0 => set(b, 26, d),
                GgmlType::TQ1_0 => set(b, 52, d),
                GgmlType::TQ2_0 => set(b, 64, d),
                GgmlType::Q8K => b[..4].copy_from_slice(&d.to_le_bytes()),
                GgmlType::MXFP4 => b[0] = 123,
                GgmlType::NVFP4 => b[..4].copy_from_slice(&[0x38, 0x41, 0x28, 0x39]),
                GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q4_1 | GgmlType::Q5_1 => {
                    set(b, 0, d);
                    set(b, 2, -0.015625);
                }
                _ => set(b, 0, d),
            }
        }
        let xs: [Vec<Q8K>; 4] = std::array::from_fn(|t| {
            let x: Vec<_> = (0..cols).map(|i| ((i * 13 + t * 23) % 121) as f32 - 60.0).collect();
            quantize_q8k(&x)
        });
        let mut weights = vec![0.0; cols];
        crate::quant::dequant_row(ty, &row, &mut weights);
        let scalar = affine_dot1::<false>(ty).unwrap();
        let simd = affine_dot1::<true>(ty).unwrap();
        let batch = affine_kernel::<4, true>(ty).unwrap()(&row, xs.each_ref().map(Vec::as_slice));
        for (i, x) in xs.iter().enumerate() {
            let mut expected = 0.0f64;
            let mut magnitude = 0.0f64;
            for (j, &w) in weights.iter().enumerate() {
                let p = w as f64 * x[j / 256].d as f64 * x[j / 256].qs[j % 256] as f64;
                expected += p;
                magnitude += p.abs();
            }
            let got = simd(&row, x);
            assert_eq!(got.to_bits(), scalar(&row, x).to_bits(), "{ty:?}");
            assert_eq!(got.to_bits(), batch[i].to_bits(), "{ty:?}");
            assert!((got as f64 - expected).abs() <= 1e-6 * magnitude.max(1.0), "{ty:?}: {got} vs {expected}");
        }
    }
    assert!(affine_dot1::<false>(GgmlType::TQK7).is_none());
    assert!(affine_dot1::<false>(GgmlType::F16).is_none());
}

/// Every integer kernel (scalar and, when built, AVX2) equals the f32 dequantized dot on random blocks.
#[test]
fn int_dots_match_dequant() {
    let mut r = 0x9E3779B97F4A7C15u64;
    let mut rnd = || { r ^= r << 13; r ^= r >> 7; r ^= r << 17; r as u8 };
    let x: Vec<f32> = (0..1024).map(|i| ((i as f32 * 0.7548777).fract() - 0.5) * 2.0).collect();
    for ty in [GgmlType::PTQ1_0, GgmlType::PTQ1R, GgmlType::TQ2_0, GgmlType::Q2_0, GgmlType::TQ1_0, GgmlType::Q4_0, GgmlType::Q4_1, GgmlType::Q5_0, GgmlType::Q5_1, GgmlType::IQ2XS, GgmlType::IQ3XXS, GgmlType::IQ3S, GgmlType::IQ4XS, GgmlType::Q6K, GgmlType::Q2K, GgmlType::Q3K, GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q8_0, GgmlType::IQ2XXS, GgmlType::IQ2S, GgmlType::IQ1S, GgmlType::IQ1M, GgmlType::IQ4NL, GgmlType::NVFP4] {
        // Q2_0 at 640 values exercises the zero-padded last Q8_K block.
        let n = match ty { GgmlType::PTQ1_0 | GgmlType::PTQ1R | GgmlType::Q2_0 => 640, GgmlType::IQ4NL => 672, GgmlType::NVFP4 => 704, _ => 1024 };
        let xq = quantize_q8k(&x[..n]);
        let mut row: Vec<u8> = (0..n / ty.block_elems() * ty.block_bytes()).map(|_| rnd()).collect();
        // Offsets of the f16 scales (d, and dmin where the type has one).
        let fs: &[usize] = match ty { GgmlType::PTQ1_0 => &[26], GgmlType::PTQ1R => &[32], GgmlType::TQ2_0 => &[64], GgmlType::TQ1_0 => &[52], GgmlType::Q6K => &[208], GgmlType::Q2K => &[80, 82], GgmlType::Q3K => &[108], GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q4_1 | GgmlType::Q5_1 => &[0, 2], GgmlType::IQ1M | GgmlType::NVFP4 => &[], _ => &[0] };
        for b in row.chunks_exact_mut(ty.block_bytes()) { for &o in fs { b[o..o + 2].copy_from_slice(&f16::from_f32(0.01).to_le_bytes()); } }
        if ty == GgmlType::NVFP4 {
            for b in row.chunks_exact_mut(36) { for s in 0..4 { b[s] = 0x20 + (b[s] & 0x1F); } }
        }
        // IQ1_M keeps d in the top nibbles of its four scale words.
        if ty == GgmlType::IQ1M {
            let d = f16::from_f32(0.01).to_bits();
            for b in row.chunks_exact_mut(56) { for i in 0..4 { b[49 + 2 * i] = b[49 + 2 * i] & 0xF | ((d >> (4 * i)) as u8 & 0xF) << 4; } }
        }
        let mut w = vec![0f32; n];
        crate::quant::dequant_row(ty, &row, &mut w);
        let want: f64 = w.iter().enumerate().map(|(i, &v)| v as f64 * (xq[i / 256].d * xq[i / 256].qs[i % 256] as f32) as f64).sum();
        let scalar = match ty { GgmlType::PTQ1_0 | GgmlType::PTQ1R | GgmlType::TQ2_0 => affine_dot1::<false>(ty).unwrap(), GgmlType::TQ1_0 => dot_tq1_0, GgmlType::IQ2XS => dot_iq2xs, GgmlType::IQ3XXS => dot_iq3xxs, GgmlType::IQ3S => dot_iq3s, GgmlType::Q6K => dot_q6k, GgmlType::Q2K => dot_q2k, GgmlType::Q3K => dot_q3k, GgmlType::Q4K => dot_q4k, GgmlType::Q5K => dot_q5k, GgmlType::Q8_0 => dot_q8_0, GgmlType::IQ2XXS => dot_iq2xxs, GgmlType::IQ2S => dot_iq2s, GgmlType::IQ1S => dot_iq1s, GgmlType::IQ1M => dot_iq1m, GgmlType::Q2_0 => dot_q2_0, GgmlType::Q4_0 => dot_q4::<2>, GgmlType::Q4_1 => dot_q4::<3>, GgmlType::Q5_0 => dot_q4::<6>, GgmlType::Q5_1 => dot_q4::<7>, GgmlType::IQ4NL => dot_iq4nl, GgmlType::NVFP4 => dot_nvfp4, _ => dot_iq4xs };
        for got in [scalar(&row, &xq), int_dot(ty).unwrap()(&row, &xq)] {
            assert!(((got as f64 - want) / want.abs().max(1e-3)).abs() < 1e-5, "{}: {got} vs {want}", ty.name());
        }
    }
}

/// Q8_K activations stay in -127..=127 (the scale maps the largest magnitude to 127), which the kernels that negate
/// an activation with `_mm256_sign_epi8` (PTQ1_0, IQ2/IQ3) rely on: -128 would not negate.
#[test]
fn q8k_never_holds_minus_128() {
    let mut r = 0x9E3779B97F4A7C15u64;
    let mut rnd = || { r ^= r << 13; r ^= r >> 7; r ^= r << 17; (r >> 40) as f32 / (1u64 << 24) as f32 - 0.5 };
    for amax in [1e-30f32, 1e-3, 1.0, 3.7, 1e30] {
        let mut x: Vec<f32> = (0..1024).map(|_| rnd() * 2.0 * amax).collect();
        x[7] = -amax;
        x[300] = amax;
        x[600] = -amax;
        for b in quantize_q8k(&x) { assert!(b.qs.iter().all(|&q| q >= -127), "amax {amax}"); }
    }
}

/// The PTQ1_0R tiles of the batched and single-token paths give the bits of `int_dot` per row and activation.
#[test]
fn ptq1r_tiles_match_dot() {
    let (rows, cols, n) = (45usize, 640usize, 7usize);
    let rb = GgmlType::PTQ1R.row_bytes(cols as u64);
    let mut data: Vec<u8> = (0..rows * rb).map(|i| (i * 37 % 251) as u8 & 0xAA | (i * 11 % 7) as u8 & 0x55).collect();
    for (i, b) in data.chunks_exact_mut(34).enumerate() { b[32..34].copy_from_slice(&f16::from_f32(0.01 + 0.001 * (i % 13) as f32).to_le_bytes()); }
    let t = Tensor { ty: GgmlType::PTQ1R, cols, rows, data: &data, scale: 1.5 };
    let xq: Vec<Vec<Q8K>> = (0..n).map(|k| quantize_q8k(&(0..cols).map(|i| ((i * 13 + k * 29) % 97) as f32 * 0.37 - 17.0).collect::<Vec<_>>())).collect();
    let dot = int_dot(GgmlType::PTQ1R).unwrap();
    let batched = matmul_q8k(&t, &xq, dot);
    for (j, x) in xq.iter().enumerate() {
        let mut y = vec![0f32; rows];
        matvec_q8k(&t, x, &mut y, dot);
        for r in 0..rows {
            let want = dot(&data[r * rb..(r + 1) * rb], x) * t.scale;
            assert_eq!((y[r].to_bits(), batched[j][r].to_bits()), (want.to_bits(), want.to_bits()), "row {r}, activation {j}");
        }
    }
}

/// PTQ1_0R holds the values of the PTQ1_0 blocks it was repacked from, and its kernel the same integer dot.
#[test]
fn ptq1_0_repack_keeps_values() {
    let mut r = 0x2545F4914F6CDD1Du64;
    let mut rnd = || { r ^= r << 13; r ^= r >> 7; r ^= r << 17; r as u8 };
    let n = 1024;
    let mut src: Vec<u8> = (0..n / 128 * 28).map(|_| rnd() % 243).collect();
    for (i, b) in src.chunks_exact_mut(28).enumerate() {
        b[24] %= 81; b[25] %= 81;
        b[26..28].copy_from_slice(&f16::from_f32(0.01 * (i + 1) as f32).to_le_bytes());
    }
    let mut dst = vec![0u8; n / 128 * 34];
    crate::quant::repack_ptq1_0(&src, &mut dst);
    let (mut a, mut b) = (vec![0f32; n], vec![0f32; n]);
    crate::quant::dequant_row(GgmlType::PTQ1_0, &src, &mut a);
    crate::quant::dequant_row(GgmlType::PTQ1R, &dst, &mut b);
    assert_eq!(a, b);
    let xq = quantize_q8k(&(0..n).map(|i| ((i * 13) % 97) as f32 * 0.37 - 17.0).collect::<Vec<_>>());
    let (old, new) = (int_dot(GgmlType::PTQ1_0).unwrap()(&src, &xq), int_dot(GgmlType::PTQ1R).unwrap()(&dst, &xq));
    assert!(((old - new) / old.abs().max(1e-3)).abs() < 1e-5, "{old} vs {new}");
}

#[test]
fn mxfp8_dot_and_scale_match_dequant() {
    let mut r = 0x517CC1B727220A95u64;
    let mut rnd = || { r ^= r << 13; r ^= r >> 7; r ^= r << 17; r as u8 };
    let (rows, cols) = (37usize, 320usize);
    let mut data: Vec<u8> = (0..rows * cols / 32 * 33).map(|_| rnd()).collect();
    for b in data.chunks_exact_mut(33) { b[0] = 117 + b[0] % 16; }
    let x: Vec<f32> = (0..cols).map(|i| ((i as f32 * 0.7548777).fract() - 0.5) * 2.0).collect();
    let t = Tensor { ty: GgmlType::MXFP8, cols, rows, data: &data, scale: 0.5 };
    let mut got = vec![0.0f32; rows];
    matvec(&t, &x, &mut got);
    // Against an f64 sum of the dequantised row, within f32 rounding of the summed magnitudes (rows cancel).
    let mut w = vec![0f32; cols];
    for (i, &g) in got.iter().enumerate() {
        t.row(i, &mut w);
        let want: f64 = w.iter().zip(&x).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>();
        let l1: f64 = w.iter().zip(&x).map(|(&a, &b)| (a as f64 * b as f64).abs()).sum::<f64>();
        assert!((g as f64 - want).abs() <= 1e-6 * l1, "row {i}: {g} vs {want} (l1 {l1})");
    }
}

#[test]
fn f8_e4m3_dot_and_scale_match_dequant() {
    let mut r = 0x517CC1B727220A95u64;
    let mut rnd = || { r ^= r << 13; r ^= r >> 7; r ^= r << 17; r as u8 };
    let (rows, cols) = (5usize, 131usize);
    let data: Vec<u8> = (0..rows * cols).map(|_| rnd()).collect();
    let x: Vec<f32> = (0..cols).map(|i| ((i as f32 * 0.7548777).fract() - 0.5) * 2.0).collect();
    let scale = 1.75f32;
    let t = Tensor { ty: GgmlType::F8E4M3, cols, rows, data: &data, scale };
    let (mut got, mut want) = (vec![0.0f32; rows], vec![0.0f32; rows]);
    matvec(&t, &x, &mut got);
    t.matvec(&x, &mut want);
    for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
        assert!(((g - w) / w.abs().max(1e-3)).abs() < 1e-5, "row {i}: {g} vs {w}");
    }
}

#[test]
fn ready_down_chunks_skip_pending_experts() {
    use std::sync::atomic::{AtomicUsize, Ordering::Release};

    let chunks = [AtomicUsize::new(usize::MAX), AtomicUsize::new(2)];
    let mut cursor = 0;
    assert_eq!(claim_down(&chunks, &mut cursor, 2), Some((1, 0)));
    assert_eq!(claim_down(&chunks, &mut cursor, 2), Some((1, 1)));

    chunks[0].store(2, Release);
    assert_eq!(claim_down(&chunks, &mut cursor, 2), Some((0, 0)));
    assert_eq!(claim_down(&chunks, &mut cursor, 2), Some((0, 1)));
    assert_eq!(claim_down(&chunks, &mut cursor, 2), None);
}

/// The full offset batches and each tail length give the bits of individual dots.
#[test]
fn offset_row_group_matches_single_dots() {
    let mut r = 0x5851F42D4C957F2Du64;
    let mut rnd = || { r ^= r << 13; r ^= r >> 7; r ^= r << 17; r as u8 };
    let xs: Vec<Vec<Q8K>> = (0..32).map(|t| quantize_q8k(&(0..2560).map(|i| ((i as f32 * 0.7548777 + t as f32 * 0.37).fract() - 0.5) * (1.0 + t as f32)).collect::<Vec<f32>>())).collect();
    let xf: Vec<Vec<Q8K>> = xs.iter().map(|x| x.iter().map(flip).collect()).collect();
    let group: Vec<_> = (0..xs.len()).rev().collect();
    for ty in [GgmlType::IQ2XXS, GgmlType::IQ2XS, GgmlType::IQ2S, GgmlType::IQ3XXS, GgmlType::IQ3S] {
        let (Some(d16), Some(d8), Some(dot)) = (int_dot16_off(ty), int_dot8_off(ty), int_dot(ty)) else { continue };
        let mut row: Vec<u8> = (0..2560 / ty.block_elems() * ty.block_bytes()).map(|_| rnd()).collect();
        for b in row.chunks_exact_mut(ty.block_bytes()) { b[0..2].copy_from_slice(&f16::from_f32(0.01).to_le_bytes()); }
        let scale = 0.75;
        for len in 0..=group.len() {
            let mut out = vec![f32::NAN; len];
            row_group(&row, &group[..len], &xs, &mut out, scale, dot, None, None, Some((d16, d8, &xf)), None);
            for (j, (&v, &t)) in out.iter().zip(&group).enumerate() {
                assert_eq!(v.to_bits(), (dot(&row, &xs[t]) * scale).to_bits(), "{} group of {len}, output {j}", ty.name());
            }
        }
    }
}

/// `int_dot8` gives `int_dot`'s bits for each of its eight activations.
#[test]
fn dot8_matches_single_dots() {
    let mut r = 0x2545F4914F6CDD1Du64;
    let mut rnd = || { r ^= r << 13; r ^= r >> 7; r ^= r << 17; r as u8 };
    for (ty, n) in [(GgmlType::IQ2XXS, 2560), (GgmlType::IQ2XS, 2560), (GgmlType::IQ2S, 2560), (GgmlType::IQ3XXS, 2560), (GgmlType::IQ3S, 2560), (GgmlType::Q2_0, 640), (GgmlType::IQ4NL, 640)] {
        let (Some(d8), Some(d1)) = (int_dot8(ty), int_dot(ty)) else { continue };
        let xs: Vec<Vec<Q8K>> = (0..8).map(|t| quantize_q8k(&(0..n).map(|i| ((i as f32 * 0.7548777 + t as f32 * 0.37).fract() - 0.5) * (1.0 + t as f32)).collect::<Vec<f32>>())).collect();
        let mut row: Vec<u8> = (0..n / ty.block_elems() * ty.block_bytes()).map(|_| rnd()).collect();
        for b in row.chunks_exact_mut(ty.block_bytes()) { b[0..2].copy_from_slice(&f16::from_f32(0.01).to_le_bytes()); }
        let v = d8(&row, std::array::from_fn(|i| &xs[i][..]));
        for t in 0..8 { assert_eq!(v[t].to_bits(), d1(&row, &xs[t]).to_bits(), "{} activation {t}", ty.name()); }
    }
}

/// The AVX-512 grid kernels (`avx2::z`) give the AVX2 kernels' bits on random blocks (random scales and signs).
#[cfg(target_feature = "avx2")]
#[test]
fn z_grid_dots_match_avx2() {
    if !avx2::z::has() { return; }
    let mut r = 0x9E3779B97F4A7C15u64;
    let mut rnd = || { r ^= r << 13; r ^= r >> 7; r ^= r << 17; r as u8 };
    for seed in 0..64 {
        let x: Vec<f32> = (0..2560).map(|i| ((i as f32 * 0.7548777 + seed as f32 * 0.31).fract() - 0.5) * (1.0 + seed as f32)).collect();
        let xq = quantize_q8k(&x);
        let z: [(GgmlType, fn(&[u8], &[Q8K]) -> f32, fn(&[u8], &[Q8K]) -> f32); 5] = [
            (GgmlType::IQ3S, avx2::z::dot_iq3s, avx2::dot_iq3s),
            (GgmlType::IQ2S, avx2::z::dot_iq2s, avx2::dot_iq2s),
            (GgmlType::IQ2XXS, avx2::z::dot_iq2xxs, avx2::dot_iq2xxs),
            (GgmlType::IQ2XS, avx2::z::dot_iq2xs, avx2::dot_iq2xs),
            (GgmlType::IQ3XXS, avx2::z::dot_iq3xxs, avx2::dot_iq3xxs),
        ];
        for (ty, zk, ak) in z {
            let mut row: Vec<u8> = (0..2560 / ty.block_elems() * ty.block_bytes()).map(|_| rnd()).collect();
            for b in row.chunks_exact_mut(ty.block_bytes()) { b[0..2].copy_from_slice(&f16::from_f32(0.01).to_le_bytes()); }
            let (a, b) = (zk(&row, &xq), ak(&row, &xq));
            assert_eq!(a.to_bits(), b.to_bits(), "{} seed {seed}: {a} vs {b}", ty.name());
        }
    }
}


#[test]
fn quantize_q8k_avx2_matches_scalar_reference() {
    let ref_quant = |b: &[f32]| -> Q8K {
        let mut pad = [0f32; 256];
        let b = if b.len() == 256 { b } else { pad[..b.len()].copy_from_slice(b); &pad[..] };
        let amax = b.iter().fold(0f32, |m, &v| m.max(v.abs()));
        if amax == 0.0 { return Q8K::ZERO; }
        let max = *b.iter().find(|v| v.abs() == amax).unwrap();
        let is = -127.0 / max;
        let mut qs = [0i8; 256];
        for (q, &v) in qs.iter_mut().zip(b) { *q = ((is * v).round_ties_even() as i32).min(127) as i8; }
        let bs = std::array::from_fn(|i| qs[i * 16..i * 16 + 16].iter().map(|&v| v as i16).sum());
        Q8K { d: 1.0 / is, qs, bs, #[cfg(target_feature = "avx2")] pairs: [0; 4] }
    };

    let mut cases: Vec<Vec<f32>> = vec![
        vec![0.0; 256],
        vec![-0.0; 256],
        vec![f32::NAN; 256],
        (0..256).map(|i| ((i * 37) % 101) as f32 * 0.13 - 6.5).collect(),
        (0..113).map(|i| ((i * 29) % 83) as f32 * 0.25 - 10.0).collect(),
        vec![1.0e-30; 256],
    ];
    let mut tie_pos_first = vec![0.25f32; 256];
    tie_pos_first[17] = 3.5;
    tie_pos_first[17 + 64] = -3.5;
    cases.push(tie_pos_first);

    let mut tie_neg_first = vec![0.25f32; 256];
    tie_neg_first[23] = -3.5;
    tie_neg_first[200] = 3.5;
    cases.push(tie_neg_first);

    for (idx, c) in cases.iter().enumerate() {
        let got = quantize_q8k_block(c);
        let want = ref_quant(c);
        assert_eq!(got.d.to_bits(), want.d.to_bits(), "case {idx} scale mismatch");
        assert_eq!(got.qs, want.qs, "case {idx} qs mismatch");
        assert_eq!(got.bs, want.bs, "case {idx} bs mismatch");
    }
    #[cfg(target_feature = "avx2")]
    {
        let mut with_nans: [f32; 256] = std::array::from_fn(|i| (i as f32 - 120.0) * 0.05);
        with_nans[0] = f32::NAN;
        with_nans[31] = f32::NAN;
        with_nans[128] = f32::NAN;
        with_nans[255] = f32::NAN;
        let amax = with_nans.iter().fold(0f32, |m, &v| m.max(v.abs()));
        let want_peak = *with_nans.iter().find(|v| v.abs() == amax).unwrap();
        assert_eq!(avx2::signed_peak(&with_nans).to_bits(), want_peak.to_bits());
        assert_eq!(avx2::signed_peak(&[f32::NAN; 256]).to_bits(), 0.0f32.to_bits());

        let all_min = [-128i8; 256];
        assert_eq!(avx2::group_sums(&all_min), [-2048i16; 16]);
        let all_max = [127i8; 256];
        assert_eq!(avx2::group_sums(&all_max), [2032i16; 16]);
    }
}

#[cfg(target_feature = "avx2")]
#[test]
fn avx2_q8_0_rows4_and_dot4_bit_exact() {
    for (rows, cols) in [(4usize, 256usize), (7, 512), (37, 256), (36, 672)] {
        let rb = GgmlType::Q8_0.row_bytes(cols as u64);
        let mut data = vec![0u8; rows * rb];
        let mut st = 0x1234_5678u32;
        let mut next = || { st = st.wrapping_mul(1664525).wrapping_add(1013904223); st };
        for r in 0..rows {
            for b in 0..rb / 34 {
                let o = r * rb + b * 34;
                let d = half::f16::from_f32(((next() >> 24) as f32 - 120.0) * 0.005).to_le_bytes();
                data[o..o + 2].copy_from_slice(&d);
                for j in 0..32 {
                    data[o + 2 + j] = if r == 0 && b == 0 && j < 4 { (-128i8) as u8 } else { (next() >> 24) as u8 };
                }
            }
        }
        let t = Tensor { data: &data, ty: GgmlType::Q8_0, cols, rows, scale: 1.25 };
        let xq: Vec<Vec<Q8K>> = (0..5).map(|k| {
            let x: Vec<f32> = (0..cols).map(|i| ((i * 17 + k * 31) % 97) as f32 * 0.29 - 14.0).collect();
            quantize_q8k(&x)
        }).collect();

        if rb == 272 * xq[0].len() {
            for r in (0..rows).step_by(4).filter(|&r| r + 4 <= rows) {
                let got4 = avx2::q8_rows4(&data[r * rb..(r + 4) * rb], rb, &xq[0]);
                for j in 0..4 {
                    let want = dot_q8_0(&data[(r + j) * rb..(r + j + 1) * rb], &xq[0]);
                    assert_eq!(got4[j].to_bits(), want.to_bits(), "q8_rows4 rows={rows} cols={cols} r={}", r + j);
                }
            }
        }
        for r in 0..rows {
            let got4 = avx2::dot4_q8_0(&data[r * rb..(r + 1) * rb], [&xq[0], &xq[1], &xq[2], &xq[3]]);
            for k in 0..4 {
                let want = dot_q8_0(&data[r * rb..(r + 1) * rb], &xq[k]);
                assert_eq!(got4[k].to_bits(), want.to_bits(), "dot4_q8_0 rows={rows} cols={cols} r={r} k={k}");
            }
        }

        let mut y = vec![0f32; rows];
        matvec_q8k(&t, &xq[0], &mut y, avx2::dot_q8_0);
        for r in 0..rows {
            let want = dot_q8_0(&data[r * rb..(r + 1) * rb], &xq[0]) * t.scale;
            assert_eq!(y[r].to_bits(), want.to_bits(), "matvec rows={rows} cols={cols} r={r}");
        }

        if !prefer_shared_int() {
            for n in 1..=5 {
                let got = matmul_q8k(&t, &xq[..n], avx2::dot_q8_0);
                for k in 0..n {
                    for r in 0..rows {
                        let want = dot_q8_0(&data[r * rb..(r + 1) * rb], &xq[k]) * t.scale;
                        assert_eq!(got[k][r].to_bits(), want.to_bits(), "matmul n={n} k={k} r={r} cols={cols}");
                    }
                }
            }
        }
    }
}

/// Independent reference matching `main`'s original AVX2 `dot_iq4xs` lane order:
/// lanes 0..4 accumulate the 16 low-nibble elements of all 8 sub-blocks, lanes 4..8 accumulate the
/// 16 high-nibble elements, each lane FMA'd by `d16(b) * y.d` per block, then reduced in `hsum` order.
#[cfg(target_feature = "avx2")]
fn ref_dot_iq4xs_main_lanes(row: &[u8], xq: &[Q8K]) -> f32 {
    let mut acc = [0f32; 8];
    for (b, y) in row.chunks_exact(136).zip(xq) {
        let sh = u16::from_le_bytes([b[2], b[3]]);
        let mut sumi = [0i32; 8];
        for ib in 0..8 {
            let ls = (((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) as i32
                | ((((sh >> (2 * ib)) & 3) as i32) << 4))
                - 32;
            let qs = &b[8 + 16 * ib..8 + 16 * ib + 16];
            for lane in 0..4 {
                let mut p_lo = 0i32;
                let mut p_hi = 0i32;
                for m in 0..4 {
                    let byte = qs[4 * lane + m];
                    let w_lo = KVALUES_IQ4NL[(byte & 0xF) as usize] as i32;
                    let w_hi = KVALUES_IQ4NL[(byte >> 4) as usize] as i32;
                    p_lo += w_lo * y.qs[32 * ib + 4 * lane + m] as i32;
                    p_hi += w_hi * y.qs[32 * ib + 16 + 4 * lane + m] as i32;
                }
                sumi[lane] += p_lo * ls;
                sumi[4 + lane] += p_hi * ls;
            }
        }
        let d = d16(b) * y.d;
        for lane in 0..8 {
            acc[lane] = d.mul_add(sumi[lane] as f32, acc[lane]);
        }
    }
    let s0 = acc[0] + acc[4];
    let s1 = acc[1] + acc[5];
    let s2 = acc[2] + acc[6];
    let s3 = acc[3] + acc[7];
    (s0 + s2) + (s1 + s3)
}

#[cfg(target_feature = "avx2")]
#[test]
fn avx2_multi_token_and_pair_row_bit_exact() {
    for cols in [512usize, 2048usize] {
        let xqs: Vec<Vec<Q8K>> = (0..4).map(|t| quantize_q8k(&(0..cols).map(|i| ((i * 17 + t * 31) % 97) as f32 * 0.29 - 14.0).collect::<Vec<_>>())).collect();
        let xqps: Vec<Vec<avx2::Iq4XsQ8>> = xqs.iter().map(|x| avx2::pack_iq4xs_q8k(x)).collect();

        // IQ4_XS: pin every variant bit-for-bit against `main`'s original lane order.
        let rb_iq = GgmlType::IQ4XS.row_bytes(cols as u64);
        let mut r0: Vec<u8> = (0..rb_iq).map(|i| ((i * 41 + 7) % 251) as u8).collect();
        let mut r1: Vec<u8> = (0..rb_iq).map(|i| ((i * 53 + 19) % 251) as u8).collect();
        for row in [&mut r0, &mut r1] {
            for (bi, b) in row.chunks_exact_mut(136).enumerate() {
                b[0..2].copy_from_slice(&[0, 0x3C + (bi % 4) as u8]);
            }
        }
        let want0: [u32; 4] = std::array::from_fn(|k| ref_dot_iq4xs_main_lanes(&r0, &xqs[k]).to_bits());
        let want1 = ref_dot_iq4xs_main_lanes(&r1, &xqs[0]).to_bits();
        for k in 0..4 {
            assert_eq!(avx2::dot_iq4xs(&r0, &xqs[k]).to_bits(), want0[k], "dot_iq4xs cols={cols} k={k}");
            assert_eq!(avx2::dot_iq4xs_packed(&r0, &xqps[k]).to_bits(), want0[k], "dot_iq4xs_packed cols={cols} k={k}");
        }
        let d4 = avx2::dot4_iq4xs(&r0, [&xqs[0], &xqs[1], &xqs[2], &xqs[3]]);
        for k in 0..4 { assert_eq!(d4[k].to_bits(), want0[k], "dot4_iq4xs cols={cols} k={k}"); }
        let p2 = avx2::dot2_iq4xs_packed(&r0, &r1, &xqps[0]);
        assert_eq!(p2[0].to_bits(), want0[0], "dot2_iq4xs_packed r0 cols={cols}");
        assert_eq!(p2[1].to_bits(), want1, "dot2_iq4xs_packed r1 cols={cols}");
        let t2 = avx2::dot_iq4xs_n(&r0, [&xqs[0], &xqs[1]]);
        let t3 = avx2::dot_iq4xs_n(&r0, [&xqs[0], &xqs[1], &xqs[2]]);
        let t4 = avx2::dot_iq4xs_n(&r0, [&xqs[0], &xqs[1], &xqs[2], &xqs[3]]);
        for k in 0..2 { assert_eq!(t2[k].to_bits(), want0[k], "dot_iq4xs_n<2> cols={cols} k={k}"); }
        for k in 0..3 { assert_eq!(t3[k].to_bits(), want0[k], "dot_iq4xs_n<3> cols={cols} k={k}"); }
        for k in 0..4 { assert_eq!(t4[k].to_bits(), want0[k], "dot_iq4xs_n<4> cols={cols} k={k}"); }

        // Length-mismatch truncation safety (row shorter than xq, and xq[k] shorter than row).
        let short_row = &r0[..136];
        let short_p2 = avx2::dot2_iq4xs_packed(short_row, &r1, &xqps[0]);
        assert_eq!(short_p2[0].to_bits(), ref_dot_iq4xs_main_lanes(short_row, &xqs[0]).to_bits());
        assert_eq!(short_p2[1].to_bits(), ref_dot_iq4xs_main_lanes(&r1[..136], &xqs[0]).to_bits());
        let short_t2 = avx2::dot_iq4xs_n(short_row, [&xqs[0], &xqs[1]]);
        for k in 0..2 { assert_eq!(short_t2[k].to_bits(), ref_dot_iq4xs_main_lanes(short_row, &xqs[k]).to_bits()); }
        let short_xq_t2 = avx2::dot_iq4xs_n(&r0, [&xqs[0], &xqs[1][..1]]);
        for k in 0..2 { assert_eq!(short_xq_t2[k].to_bits(), ref_dot_iq4xs_main_lanes(&r0[..136], &xqs[k][..1]).to_bits()); }

        // Q4_K 2-row and 2/3-token + length-mismatch truncation
        let rb_q4 = GgmlType::Q4K.row_bytes(cols as u64);
        let mut q0: Vec<u8> = (0..rb_q4).map(|i| ((i * 29 + 11) % 251) as u8).collect();
        let mut q1: Vec<u8> = (0..rb_q4).map(|i| ((i * 61 + 23) % 251) as u8).collect();
        for row in [&mut q0, &mut q1] {
            for (bi, b) in row.chunks_exact_mut(144).enumerate() {
                b[0..2].copy_from_slice(&[0, 0x3C + (bi % 4) as u8]);
                b[2..4].copy_from_slice(&[0, 0x38 + (bi % 4) as u8]);
            }
        }
        let qp2 = avx2::dot2_rows_q4k(&q0, &q1, &xqs[0]);
        assert_eq!(qp2[0].to_bits(), avx2::dot_q4k(&q0, &xqs[0]).to_bits());
        assert_eq!(qp2[1].to_bits(), avx2::dot_q4k(&q1, &xqs[0]).to_bits());
        let qt2 = avx2::dot2_q4k(&q0, [&xqs[0], &xqs[1]]);
        let qt3 = avx2::dot3_q4k(&q0, [&xqs[0], &xqs[1], &xqs[2]]);
        for k in 0..2 { assert_eq!(qt2[k].to_bits(), avx2::dot_q4k(&q0, &xqs[k]).to_bits()); }
        for k in 0..3 { assert_eq!(qt3[k].to_bits(), avx2::dot_q4k(&q0, &xqs[k]).to_bits()); }
        let sqp2 = avx2::dot2_rows_q4k(&q0[..144], &q1, &xqs[0]);
        assert_eq!(sqp2[0].to_bits(), avx2::dot_q4k(&q0[..144], &xqs[0]).to_bits());
        assert_eq!(sqp2[1].to_bits(), avx2::dot_q4k(&q1[..144], &xqs[0]).to_bits());
        let sqt2 = avx2::dot2_q4k(&q0, [&xqs[0], &xqs[1][..1]]);
        for k in 0..2 { assert_eq!(sqt2[k].to_bits(), avx2::dot_q4k(&q0[..144], &xqs[k][..1]).to_bits()); }
    }
}

#[cfg(target_feature = "avx2")]
#[test]
fn uses_avx2_dot_respects_overrides() {
    assert!(uses_avx2_dot(avx2::dot_iq4xs, avx2::dot_iq4xs));
    assert!(uses_avx2_dot(avx2::dot_q4k, avx2::dot_q4k));
    assert!(!uses_avx2_dot(dot_iq4xs, avx2::dot_iq4xs));
    assert!(!uses_avx2_dot(dot_q4k, avx2::dot_q4k));
    assert!(!uses_avx2_dot(affine_dot1::<true>(GgmlType::IQ4XS).unwrap(), avx2::dot_iq4xs));
    assert!(!uses_avx2_dot(affine_dot1::<true>(GgmlType::Q4K).unwrap(), avx2::dot_q4k));
}

/// Build a synthetic 1-layer quantized `qwen3moe` GGUF (`n_embd=256, n_ff_exp=256, n_expert=4`)
/// so `MultiExpertScratch` and `DecodeExpertScratch` can be verified bit-for-bit against
/// `experts_multi` and `experts` without needing an external model file.
fn make_quant_moe_gguf(path: &std::path::Path, gate_ty: GgmlType, gate_id: u32, down_ty: GgmlType, down_id: u32) {
    const N: usize = 256;
    const N_EXPERT: usize = 4;
    let mut g = crate::testutil::TinyGguf::new("qwen3moe");
    g.str("tokenizer.ggml.model", "gpt2");
    g.u32("qwen3moe.block_count", 1);
    g.u32("qwen3moe.embedding_length", N);
    g.u32("qwen3moe.feed_forward_length", N);
    g.u32("qwen3moe.attention.head_count", 4);
    g.u32("qwen3moe.attention.head_count_kv", 2);
    g.u32("qwen3moe.attention.key_length", 64);
    g.f32("qwen3moe.attention.layer_norm_rms_epsilon", 1e-6);
    g.u32("qwen3moe.expert_count", N_EXPERT);
    g.u32("qwen3moe.expert_used_count", 2);
    g.u32("qwen3moe.expert_feed_forward_length", N);
    let mut seed = 0x1234_5678u32;
    let mut next = || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); seed };
    let n = N as u64;
    {
        let mut add_f32 = |name: &str, dims: &[u64], scale: f32| g.floats(name, dims, |_| {
            if scale == 0.0 { 1.0 } else { scale * ((next() >> 8) as f32 / 16777216.0 * 2.0 - 1.0) }
        });
        add_f32("token_embd.weight", &[n, 8], 0.02);
        add_f32("output_norm.weight", &[n], 0.0);
        add_f32("output.weight", &[n, 8], 0.02);
        add_f32("blk.0.attn_norm.weight", &[n], 0.0);
        add_f32("blk.0.ffn_norm.weight", &[n], 0.0);
        add_f32("blk.0.attn_q.weight", &[n, n], 0.01);
        add_f32("blk.0.attn_k.weight", &[n, 128], 0.01);
        add_f32("blk.0.attn_v.weight", &[n, 128], 0.01);
        add_f32("blk.0.attn_output.weight", &[n, n], 0.01);
        add_f32("blk.0.ffn_gate_inp.weight", &[n, N_EXPERT as u64], 0.01);
    }
    let mut add_q = |name: &str, dims: &[u64], ty: GgmlType, ty_id: u32| {
        let rows: usize = dims[1..].iter().map(|&d| d as usize).product();
        let cols = dims[0];
        let rb = ty.row_bytes(cols);
        let mut raw = vec![0u8; rows * rb];
        for byte in &mut raw { *byte = (next() >> 16) as u8; }
        for (bi, b) in raw.chunks_exact_mut(ty.block_bytes()).enumerate() {
            let d = f16::from_f32(0.01 + 0.002 * (bi % 7) as f32).to_le_bytes();
            let dm = f16::from_f32(0.005 + 0.001 * (bi % 5) as f32).to_le_bytes();
            match ty {
                GgmlType::Q6K => b[208..210].copy_from_slice(&d),
                GgmlType::Q4K | GgmlType::Q5K => { b[0..2].copy_from_slice(&d); b[2..4].copy_from_slice(&dm); }
                _ => b[0..2].copy_from_slice(&d),
            }
        }
        g.tensor(name, dims, ty_id, &raw);
    };
    add_q("blk.0.ffn_gate_exps.weight", &[n, n, N_EXPERT as u64], gate_ty, gate_id);
    add_q("blk.0.ffn_up_exps.weight", &[n, n, N_EXPERT as u64], gate_ty, gate_id);
    add_q("blk.0.ffn_down_exps.weight", &[n, n, N_EXPERT as u64], down_ty, down_id);
    g.write(path);
}

/// The fused kernels reading host cache copies (`host_copies`) give the bits of the mapped experts, with a cache
/// too small for the layer so that every round evicts and reads again.
#[test]
fn host_cache_copies_keep_fused_bits() {
    use std::sync::atomic::Ordering::Relaxed;
    let dir = std::env::temp_dir().join(format!("strata-host-cache-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("q5k_q6k.gguf");
    make_quant_moe_gguf(&path, GgmlType::Q5K, 13, GgmlType::Q6K, 14);
    let g = crate::files::gguf::Gguf::open(&path).unwrap();
    let (plain, m) = (Model::exact(&g).unwrap(), Model::exact(&g).unwrap());
    let n = m.cfg.n_expert;
    let lens = ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"].iter()
        .flat_map(|s| std::iter::repeat_n(m.w.layer(0, s).unwrap().data.len() / n, n)).collect::<Vec<_>>();
    // A third of the matrices fit.
    let bytes = lens.iter().map(|&l| (l + 4095).next_multiple_of(4096)).sum::<usize>() / 3;
    m.set_host_cache(crate::experts::host::HostCache::new(&g, &lens, bytes).unwrap());
    let ne = m.cfg.n_embd;
    let hs: Vec<Vec<f32>> = (0..4).map(|t| (0..ne).map(|i| ((i * 23 + t * 41 + 3) % 97) as f32 / 48.0 - 1.0).collect()).collect();
    let (mut d0, mut d1, mut m0, mut m1) = (DecodeExpertScratch::new(), DecodeExpertScratch::new(), MultiExpertScratch::new(), MultiExpertScratch::new());
    for round in 0..6 {
        let sel = [(round % n, 0.6f32), ((round + 1) % n, 0.4)];
        let want = d0.run(&plain, 0, &hs[0], &sel).to_vec();
        assert_eq!(d1.run(&m, 0, &hs[0], &sel).iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "decode round {round}");
        let sels = (0..4).map(|t| vec![((round + t) % n, 0.3f32), ((round + 2 * t + 1) % n, 0.7)]).collect::<Vec<_>>();
        let want = m0.run(&plain, 0, &hs, &sels).unwrap().to_vec();
        assert_eq!(m1.run(&m, 0, &hs, &sels).unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "verify round {round}");
        let pairs = sels.iter().enumerate().flat_map(|(t, s)| s.iter().map(move |&(e, w)| (t, e, w))).collect::<Vec<_>>();
        assert_eq!(expert_rows(&m, 0, &hs, &pairs), expert_rows(&plain, 0, &hs, &pairs), "prompt rows round {round}");
    }
    let host = m.host_cache().unwrap();
    assert!(host.hits.load(Relaxed) > 0 && host.misses.load(Relaxed) > 0);
    drop(m);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn multi_expert_scratch_matches_experts_multi_bits() {
    let dir = std::env::temp_dir().join(format!("strata-multi-scratch-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (tag, gty, gid, dty, did) in [
        ("iq4xs_q4k", GgmlType::IQ4XS, 23u32, GgmlType::Q4K, 12u32),
        ("q5k_q6k", GgmlType::Q5K, 13u32, GgmlType::Q6K, 14u32),
    ] {
        let path = dir.join(format!("{tag}.gguf"));
        make_quant_moe_gguf(&path, gty, gid, dty, did);
        let g = crate::files::gguf::Gguf::open(&path).unwrap();
        let m = Model::exact(&g).unwrap();
        let ne = m.cfg.n_embd;
        let mut dec_scratch = DecodeExpertScratch::new();
        let mut multi_scratch = MultiExpertScratch::new();
        let all_hs: Vec<Vec<f32>> = (0..5)
            .map(|t| (0..ne).map(|i| ((i * 19 + t * 43 + 7) % 101) as f32 / 50.0 - 1.0).collect())
            .collect();

        // Single-token DecodeExpertScratch matches `experts` bit-for-bit.
        let sel0 = vec![(0usize, 0.6f32), (2, 0.4)];
        let want_dec = experts(&m, 0, &all_hs[0], &sel0);
        let got_dec = dec_scratch.run(&m, 0, &all_hs[0], &sel0);
        assert_eq!(got_dec.len(), want_dec.len());
        for (i, (&a, &b)) in got_dec.iter().zip(&want_dec).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "{tag} decode[{i}]: {a} vs {b}");
        }

        // MultiExpertScratch across nt=1..=5, covering gl=1,2,3,4,5, empty token selections, and scratch reuse.
        let cases: Vec<Vec<Vec<(usize, f32)>>> = vec![
            vec![vec![(1, 0.7), (3, 0.3)]],
            vec![vec![(0, 0.5), (1, 0.5)], vec![(0, 0.4), (2, 0.6)]],
            vec![vec![(0, 0.6), (3, 0.4)], vec![], vec![(0, 0.2), (3, 0.8)]],
            vec![vec![(1, 0.3), (2, 0.7)], vec![(1, 0.4), (0, 0.6)], vec![(1, 0.5), (2, 0.5)], vec![(1, 0.8), (3, 0.2)]],
            vec![vec![(2, 0.5), (0, 0.5)], vec![(2, 0.4), (1, 0.6)], vec![(2, 0.3), (3, 0.7)], vec![(2, 0.2), (0, 0.8)], vec![(2, 0.9), (1, 0.1)]],
        ];
        for sels in &cases {
            let hs = &all_hs[..sels.len()];
            let want = experts_multi(&m, 0, hs, sels);
            let got_flat = multi_scratch.run(&m, 0, hs, sels).expect("fused path supported");
            assert_eq!(got_flat.len(), hs.len() * ne);
            for (t, want_t) in want.iter().enumerate() {
                let got_t = &got_flat[t * ne..(t + 1) * ne];
                for (i, (&a, &b)) in got_t.iter().zip(want_t).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "{tag} nt={} t={t} i={i}: {a} vs {b}", sels.len());
                }
            }
        }
        let _ = std::fs::remove_file(&path);
    }
    let _ = std::fs::remove_dir_all(&dir);
}
