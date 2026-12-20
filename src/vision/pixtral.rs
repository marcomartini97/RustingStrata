//! Pixtral / Mistral 3 / NemoChonk vision encoder (`clip.projector_type = pixtral`):
//! patch conv, pre-RMSNorm, 30-layer ViT with 2D axial RoPE (even freqs on Y, odd freqs on X) and SwiGLU FFN,
//! followed by `mm.input_norm`, channel-first spatial `unfold` + `mm.patch_merger`, 2-layer GELU MLP (`mm.1`, `mm.2`),
//! and `v.token_embd.img_break` inserted between rows (with `[IMG_END]` emitted after the final row by the chat layer).
use super::*;
use anyhow::{Result, ensure};

pub(super) fn tokens(w: usize, h: usize, align: usize, has_img_break: bool) -> usize {
    let (nx, ny) = (w / align, h / align);
    if has_img_break { ny * nx + ny.saturating_sub(1) } else { nx * ny }
}

pub(super) fn size(c: &ClipConfig, w: usize, h: usize) -> Result<(usize, usize)> {
    let align = c.merge_align().max(1);
    ensure!(w > 0 && h > 0 && align > 0, "invalid Pixtral image or patch dimensions");
    let max_edge = (c.image_size / align).max(1) * align;
    let (mut tw, mut th) = (w as f64, h as f64);
    let ratio = (tw / max_edge as f64).max(th / max_edge as f64);
    if ratio > 1.0 {
        tw = (tw / ratio).floor().max(1.0);
        th = (th / ratio).floor().max(1.0);
    }
    let mut rw = ((tw as usize).max(1).div_ceil(align) * align).min(max_edge);
    let mut rh = ((th as usize).max(1).div_ceil(align) * align).min(max_edge);
    if c.image_max_pixels > 0 && rw.saturating_mul(rh) > c.image_max_pixels {
        let (sw, sh) = smart_resize(rw, rh, align, c.image_min_pixels.min(c.image_max_pixels), c.image_max_pixels);
        rw = sw.min(max_edge);
        rh = sh.min(max_edge);
    }
    ensure!(rw >= align && rh >= align && rw % align == 0 && rh % align == 0, "Pixtral image {w}x{h} resized to {rw}x{rh}");
    Ok((rw, rh))
}

pub(super) fn preprocess(c: &ClipConfig, img: &Rgb) -> Result<PreprocessedImage> {
    let (iw, ih) = (img.width() as usize, img.height() as usize);
    let (w, h) = size(c, iw, ih)?;
    if (w, h) == (iw, ih) {
        return PreprocessedImage::from_u8(w, h, img.as_raw(), c.image_mean, c.image_std);
    }
    let resized = image::imageops::resize(img, w as u32, h as u32, image::imageops::FilterType::CatmullRom);
    PreprocessedImage::from_u8(w, h, resized.as_raw(), c.image_mean, c.image_std)
}

/// Channel-first spatial unfold matching PyTorch `F.unfold(x.view(1, h, w, d).permute(0, 3, 1, 2), m, stride=m)`:
/// for each `m x m` merged cell `(my, mx)`, features are ordered `[d][kh][kw]`.
fn unfold(x: &[f32], w: usize, h: usize, d: usize, m: usize) -> Vec<f32> {
    let (nx, ny) = (w / m, h / m);
    let mm = m * m;
    let mut out = vec![0f32; nx * ny * d * mm];
    out.par_chunks_mut(d * mm).enumerate().for_each(|(cell, dst)| {
        let (mx, my) = (cell % nx, cell / nx);
        for dy in 0..m {
            for dx in 0..m {
                let src = &x[((my * m + dy) * w + (mx * m + dx)) * d..][..d];
                let slot = dy * m + dx;
                for (k, &v) in src.iter().enumerate() {
                    dst[k * mm + slot] = v;
                }
            }
        }
    });
    out
}

/// Pixtral 2D axial RoPE on `x [n][nh][hd]` in row-major patch order (`px = t % pw`, `py = t / pw`).
/// Adjacent pairs `(2*i, 2*i + 1)` matching llama.cpp's `build_rope_2d` (`GGML_ROPE_TYPE_NORM`):
/// first half `[0..hd/2)` uses height `py` with even base freqs `base^(-4*i/hd)`,
/// second half `[hd/2..hd)` uses width `px` with odd base freqs `base^(-(4*k+2)/hd)`.
fn rope_pixtral_cpu(x: &mut [f32], pw: usize, ph: usize, nh: usize, hd: usize, base: f32) {
    let half = hd / 2;
    let sec = half / 2;
    let h_inv: Vec<f32> = (0..sec).map(|i| base.powf(-4.0 * i as f32 / hd as f32)).collect();
    let w_inv: Vec<f32> = (0..sec).map(|k| base.powf(-(4.0 * k as f32 + 2.0) / hd as f32)).collect();
    let h_sc: Vec<(f32, f32)> = (0..ph).flat_map(|y| h_inv.iter().map(move |&f| (y as f32 * f).sin_cos())).collect();
    let w_sc: Vec<(f32, f32)> = (0..pw).flat_map(|col| w_inv.iter().map(move |&f| (col as f32 * f).sin_cos())).collect();
    x.par_chunks_exact_mut(nh * hd).enumerate().for_each(|(t, tok)| {
        let (px, py) = (t % pw, t / pw);
        let hs = &h_sc[py * sec..(py + 1) * sec];
        let ws = &w_sc[px * sec..(px + 1) * sec];
        for head in tok.chunks_exact_mut(hd) {
            for (i, &(s, c)) in hs.iter().enumerate() {
                let (a, b) = (head[2 * i], head[2 * i + 1]);
                head[2 * i] = a * c - b * s;
                head[2 * i + 1] = a * s + b * c;
            }
            for (k, &(s, c)) in ws.iter().enumerate() {
                let off = half + 2 * k;
                let (a, b) = (head[off], head[off + 1]);
                head[off] = a * c - b * s;
                head[off + 1] = a * s + b * c;
            }
        }
    });
}

/// Run all `c.n_layer` Pixtral transformer blocks on GPU (CUDA or Vulkan): uploads `x` once, streams weights per
/// sub-block (8-24 MiB each) and chunks the SwiGLU FFN in strips of `R` rows so peak VRAM stays modest even on 8 GiB cards.
fn blocks_gpu(b: &dyn Backend, p: &VisionProjector, x: &mut [f32], pw: usize, ph: usize) -> Result<()> {
    let c = &p.model.cfg;
    let (n, e, ff, nh, hd) = (pw * ph, c.n_embd, c.n_ff, c.n_head, c.d_head);
    ensure!(n <= 65535 && x.len() == n * e && nh * hd == e && hd % 4 == 0 && e % 64 == 0 && ff % 64 == 0,
        "pixtral gpu: unsupported shape n={n} e={e} ff={ff} nh={nh} hd={hd}");
    // Validate that blocks have no unsupported biases (NemoChonk / Pixtral blocks are bias-free).
    for il in 0..c.n_layer {
        for s in ["attn_q.bias", "attn_k.bias", "attn_v.bias", "attn_out.bias", "ffn_gate.bias", "ffn_up.bias", "ffn_down.bias"] {
            ensure!(!p.model.has(&format!("v.blk.{il}.{s}")), "pixtral gpu: unexpected bias v.blk.{il}.{s}");
        }
    }
    const R: usize = 512;
    let chunk = R.min(n);
    let xb = put(b, x)?;
    let [h, q, k, v] = [(); 4].map(|_| b.alloc(4 * n * e));
    let (h, q, k, v) = (h?, q?, k?, v?);
    let gate = b.alloc(4 * chunk * ff)?;
    let up = b.alloc(4 * chunk * ff)?;
    let scale = 1.0 / (hd as f32).sqrt();
    let row_ptr = |buf: &crate::backend::Buf, row: usize, width: usize| buf.addr() + (4 * row * width) as u64;
    for il in 0..c.n_layer {
        let name = |s: &str| format!("v.blk.{il}.{s}");
        let w = |s: &str| p.model.tensor(&name(s)).and_then(|t| upload_weight(b, &t)).map(|(g, _)| g);
        let ln1 = put(b, &p.model.to_f32(&name("ln1.weight"))?)?;
        b.rms_norm(xb.addr(), e, ln1.addr(), h.addr(), e, e, n, c.eps)?;
        // Stream Q, K, V one matrix at a time (8 MiB each in BF16), syncing before each drop.
        for (s, dst) in [("attn_q.weight", &q), ("attn_k.weight", &k), ("attn_v.weight", &v)] {
            let gw = w(s)?;
            b.gemm_dense(&gw, n, h.addr(), e, dst.addr(), e, 0)?;
            b.sync()?;
        }
        b.vit_rope_pixtral(q.addr(), n, nh, hd, pw, c.rope_theta)?;
        b.vit_rope_pixtral(k.addr(), n, nh, hd, pw, c.rope_theta)?;
        b.vit_attn(q.addr(), k.addr(), v.addr(), h.addr(), n, nh, hd, scale)?;
        {
            let wo = w("attn_out.weight")?;
            b.gemm_dense(&wo, n, h.addr(), e, q.addr(), e, 0)?;
            b.add(xb.addr(), q.addr(), n * e)?;
            b.sync()?;
        }
        let ln2 = put(b, &p.model.to_f32(&name("ln2.weight"))?)?;
        b.rms_norm(xb.addr(), e, ln2.addr(), h.addr(), e, e, n, c.eps)?;
        {
            // Scale SwiGLU intermediates down by a power of two before the FP16 tensor-core down projection and
            // restore in f32 via `wd.scale`: Pixtral's final ViT block can spike past FP16 max (65504), which
            // otherwise overflows to Inf -> NaN in `gemm_dense` on CUDA/HIP/Vulkan.
            const FFN_SCALE: f32 = 64.0;
            let (wg, mut wu, mut wd) = (w("ffn_gate.weight")?, w("ffn_up.weight")?, w("ffn_down.weight")?);
            wu.scale /= FFN_SCALE;
            wd.scale *= FFN_SCALE;
            for r in (0..n).step_by(chunk) {
                let m = chunk.min(n - r);
                b.gemm_dense(&wg, m, row_ptr(&h, r, e), e, gate.addr(), ff, 0)?;
                b.gemm_dense(&wu, m, row_ptr(&h, r, e), e, up.addr(), ff, 0)?;
                b.swiglu(gate.addr(), up.addr(), m * ff)?;
                b.gemm_dense(&wd, m, gate.addr(), ff, row_ptr(&q, r, e), e, 0)?;
            }
            b.add(xb.addr(), q.addr(), n * e)?;
            b.sync()?;
        }
    }
    get(b, &xb, x)
}

pub(super) fn encode(proj: &VisionProjector, img: &PreprocessedImage) -> Result<Vec<Vec<f32>>> {
    let model = &proj.model;
    let c = proj.cfg();
    let (p, d, nh, hd, m, out) = (c.patch_size, c.n_embd, c.n_head, c.d_head, c.n_merge.max(1), c.projection_dim);
    ensure!(p > 0 && d > 0 && nh > 0 && hd > 0 && hd % 4 == 0 && nh * hd == d && out > 0, "invalid pixtral dimensions");
    let (pw, ph) = (img.width / p, img.height / p);
    let n = pw * ph;
    ensure!(n > 0 && pw * p == img.width && ph * p == img.height && img.rgb.len() == n * p * p * 3, "invalid pixtral patch grid");
    ensure!(pw % m == 0 && ph % m == 0, "pixtral patch grid {pw}x{ph} not divisible by merge {m}");

    let linear = |name: &str, x: &[f32], count: usize, width: usize| -> Result<Vec<f32>> {
        let cols = x.len() / count;
        let weight = model.tensor_as(&format!("{name}.weight"), Some(cols))?;
        ensure!(weight.rows == width, "{name}: expected rows {width}, got {}", weight.rows);
        let mut y = vec![0f32; count * width];
        matmul(&weight, x, count, &mut y);
        let bname = format!("{name}.bias");
        if model.has(&bname) {
            let b = model.tensor(&bname)?;
            ensure!(b.cols == width && b.rows == 1, "{bname} has wrong dimensions");
            add_bias_rows(&mut y, &b, width);
        }
        Ok(y)
    };
    let norm = |name: &str, x: &[f32]| -> Result<Vec<f32>> {
        let w = model.to_f32(name)?;
        ensure!(w.len() == d, "{name}: expected {d}, got {}", w.len());
        Ok(rms_norm_all(x, d, &w, c.eps))
    };

    // Patchify RGB into CHW patch vectors [n][3 * p * p].
    let pp = p * p;
    let mut patches = vec![0f32; n * 3 * pp];
    patches.par_chunks_mut(3 * pp).enumerate().for_each(|(t, dst)| {
        let (px, py) = (t % pw, t / pw);
        for dy in 0..p {
            let row_off = (py * p + dy) * img.width + px * p;
            for dx in 0..p {
                let rgb = &img.rgb[(row_off + dx) * 3..][..3];
                let slot = dy * p + dx;
                dst[slot] = rgb[0];
                dst[pp + slot] = rgb[1];
                dst[2 * pp + slot] = rgb[2];
            }
        }
    });

    let mut x = linear("v.patch_embd", &patches, n, d)?;
    if model.has("v.pre_ln.weight") {
        x = norm("v.pre_ln.weight", &x)?;
    }

    static BLOCKS_OFF: AtomicBool = AtomicBool::new(false);
    let ran_gpu = on_gpu(&BLOCKS_OFF, |b| blocks_gpu(b, proj, &mut x, pw, ph)).is_some();
    if !ran_gpu {
        let scale = 1.0 / (hd as f32).sqrt();
        for il in 0..c.n_layer {
            let b = format!("v.blk.{il}");
            let xn = norm(&format!("{b}.ln1.weight"), &x)?;
            let mut q = linear(&format!("{b}.attn_q"), &xn, n, d)?;
            let mut k = linear(&format!("{b}.attn_k"), &xn, n, d)?;
            let v = linear(&format!("{b}.attn_v"), &xn, n, d)?;
            rope_pixtral_cpu(&mut q, pw, ph, nh, hd, c.rope_theta);
            rope_pixtral_cpu(&mut k, pw, ph, nh, hd, c.rope_theta);
            let mut att = vec![0f32; n * d];
            if gpu_enabled() {
                att = attention(&q, &k, &v, n, nh, hd, scale);
            } else {
                attention_cpu(&q, &k, &v, n, nh, hd, scale, &mut att, softmax_fast);
            }
            let delta = linear(&format!("{b}.attn_out"), &att, n, d)?;
            x.par_iter_mut().zip(delta).for_each(|(a, b)| *a += b);

            let xn = norm(&format!("{b}.ln2.weight"), &x)?;
            let mut gate = linear(&format!("{b}.ffn_gate"), &xn, n, c.n_ff)?;
            let up = linear(&format!("{b}.ffn_up"), &xn, n, c.n_ff)?;
            gate.par_iter_mut().zip(up).for_each(|(g, u)| *g = ops::silu(*g) * u);
            let delta = linear(&format!("{b}.ffn_down"), &gate, n, d)?;
            x.par_iter_mut().zip(delta).for_each(|(a, b)| *a += b);
        }
    }

    if model.has("mm.input_norm.weight") {
        x = norm("mm.input_norm.weight", &x)?;
    }
    let (nx, ny) = if model.has("mm.patch_merger.weight") {
        let (nx, ny) = (pw / m, ph / m);
        let merged = unfold(&x, pw, ph, d, m);
        x = linear("mm.patch_merger", &merged, nx * ny, d)?;
        (nx, ny)
    } else {
        (pw, ph)
    };
    let n_merged = nx * ny;
    let mut hidden = linear("mm.1", &x, n_merged, out)?;
    hidden.par_iter_mut().for_each(|v| *v = activate(FfnKind::Gelu, *v));
    let aligned = linear("mm.2", &hidden, n_merged, out)?;

    if model.has("v.token_embd.img_break") {
        let brk = model.to_f32("v.token_embd.img_break")?;
        ensure!(brk.len() == out, "v.token_embd.img_break: expected {out}, got {}", brk.len());
        let mut rows_out = Vec::with_capacity(n_merged + ny.saturating_sub(1));
        for (ry, row) in aligned.chunks_exact(nx * out).enumerate() {
            rows_out.extend(row.chunks_exact(out).map(<[f32]>::to_vec));
            if ry + 1 < ny {
                rows_out.push(brk.clone());
            }
        }
        Ok(rows_out)
    } else {
        Ok(aligned.chunks_exact(out).map(<[f32]>::to_vec).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_cfg() -> ClipConfig {
        ClipConfig {
            kind: ProjectorKind::Pixtral,
            ffn: FfnKind::Silu,
            norm_rms: true,
            merge: crate::vision::mmproj::MergeKind::Unfold,
            rope_theta: 10_000.0,
            arch: "clip".into(),
            projector_type: "pixtral".into(),
            n_embd: 16,
            n_head: 2,
            n_head_kv: 2,
            d_head: 8,
            n_layer: 1,
            n_ff: 32,
            image_size: 1540,
            patch_size: 14,
            n_merge: 2,
            eps: 1e-5,
            projection_dim: 24,
            image_mean: [0.5; 3],
            image_std: [0.5; 3],
            use_gelu: false,
            image_min_pixels: 28 * 28,
            image_max_pixels: 1540 * 1540,
            deepstack: vec![],
        }
    }

    #[test]
    fn pixtral_size_and_tokens() {
        let c = test_cfg();
        assert_eq!(size(&c, 640, 480).unwrap(), (644, 504));
        assert_eq!(tokens(644, 504, 28, true), 23 * 18 + 17);
        assert_eq!(size(&c, 1920, 1080).unwrap(), (1540, 868));
        assert_eq!(size(&c, 2000, 2000).unwrap(), (1540, 1540));
        assert_eq!(size(&c, 10, 10).unwrap(), (28, 28));
        assert_eq!(tokens(28, 28, 28, true), 1);
    }

    #[test]
    fn pixtral_unfold_is_channel_first() {
        // 2x2 grid of 2-dim patches -> single cell of length 2*4=8: [c0_y0x0, c0_y0x1, c0_y1x0, c0_y1x1, c1_...]
        let x = [1., 10., 2., 20., 3., 30., 4., 40.];
        assert_eq!(unfold(&x, 2, 2, 2, 2), [1., 2., 3., 4., 10., 20., 30., 40.]);
    }

    #[test]
    fn pixtral_rope_rotates_even_y_and_odd_x() {
        // pw=2, ph=2, nh=1, hd=8 (half=4, sec=2). Patch (px=1, py=1) is t=3.
        let mut x = vec![0f32; 4 * 8];
        for i in 0..8 { x[3 * 8 + i] = 1.0; }
        rope_pixtral_cpu(&mut x, 2, 2, 1, 8, 10_000.0);
        let p = &x[3 * 8..4 * 8];
        for i in 0..2 {
            let theta = 10_000.0f32.powf(-4.0 * i as f32 / 8.0);
            let (s, c) = theta.sin_cos();
            assert!((p[2 * i] - (c - s)).abs() < 1e-6);
            assert!((p[2 * i + 1] - (s + c)).abs() < 1e-6);
        }
        for k in 0..2 {
            let theta = 10_000.0f32.powf(-(4.0 * k as f32 + 2.0) / 8.0);
            let (s, c) = theta.sin_cos();
            assert!((p[4 + 2 * k] - (c - s)).abs() < 1e-6);
            assert!((p[4 + 2 * k + 1] - (s + c)).abs() < 1e-6);
        }
    }
}
