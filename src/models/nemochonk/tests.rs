use super::*;
use crate::experts::{card, dispatch::Device, ungated};

#[test]
fn delta_decays_once_then_applies_three_ordered_updates() {
    let mut state = vec![2.; K * V];
    let mut key = [0.; K];
    key[0] = 1.;
    delta(&mut state, 0.5, 0.5, &key, &[5.; V]);
    delta(&mut state, 1., 0.25, &key, &[7.; V]);
    key.swap(0, 1);
    delta(&mut state, 1., 1., &key, &[-2.; V]);
    assert_eq!(&state[..V], &[4.; V]);
    assert_eq!(&state[V..2 * V], &[-2.; V]);
    assert!(state[2 * V..].iter().all(|&x| x == 1.));
}

#[test]
fn residual_reads_all_streams_before_writing() {
    let r = Residual {
        read: Read {
            w: vec![0.; 3],
            norm: vec![],
        },
        mix: vec![0., 1., 0., 0., 0., 1., 1., 0., 0.],
        write: vec![1., 0., -1.],
    };
    let mut s = [[1., 2., 3.], [4., 5., 6.]];
    r.add(&mut s, &[2., -3.]);
    assert_eq!(s, [[4., 3., -1.], [2., 6., 7.]]);
}

#[test]
fn batched_streams_match_individual_tokens() {
    let r = Residual {
        read: Read {
            w: vec![0.2, 0.3, 0.5],
            norm: vec![1.2; D],
        },
        mix: vec![0., 1., 0., 0., 0., 1., 1., 0., 0.],
        write: vec![1., 0.5, -1.],
    };
    let mut batch: Vec<_> = (0..19 * D)
        .map(|i| [(i % 17) as f32, (i % 37) as f32, -1.])
        .collect();
    let mut tokens = batch.clone();
    let y = r.read.apply(&batch);
    r.add(&mut batch, &y);
    for (s, want) in tokens.chunks_mut(D).zip(y.chunks(D)) {
        let x = r.read.apply(s);
        assert_eq!(x, want);
        r.add(s, &x);
    }
    assert_eq!(batch, tokens);
}

#[test]
fn attention_is_causal_and_indexer_only_sees_prefix() {
    use crate::quant::GgmlType;
    let buf = vec![0u8; 4 * D * 4 * K];
    let mat = |rows| Mat {
        data: &buf[..4 * D * rows],
        ty: GgmlType::F32,
        cols: D,
        rows,
        scale: 1.,
        cpu: false,
        gpu: None,
        expert_stride: 0,
        nvfp4_scale_off: None,
    };
    let mut a = Attention {
        prefix: OnCard::default(),
        mirror: OnCard::default(),
        ik: mat(K),
        iq: mat(4 * K),
        proj: mat(4),
        kn: vec![1.; K],
        kb: vec![0.; K],
        qn: vec![1.; D],
        qb: vec![0.; D],
        index: vec![],
        keys: kv::Cache::Half(vec![]),
        values: kv::Cache::Half(vec![]),
    };
    let mut z = vec![0.; 3 * 4608];
    for (i, p) in z.chunks_exact_mut(4608).enumerate() {
        p[4352..].fill(i as f32 * 2.);
    }
    let y = a.run(z, &vec![0.; 3 * D], 2);
    // All indexer scores tie: the first two positions are retained.
    assert_eq!([y[0], y[4096], y[8192]], [0., 1., 1.]);
}

#[test]
#[ignore = "set STRATA_NEMO_MODEL to the first Nano shard"]
fn checkpoint_tokenizer() -> Result<()> {
    let path = std::env::var("STRATA_NEMO_MODEL")?;
    let g = Gguf::head(path.as_ref())?;
    let tok = crate::text::tokenizer::Tokenizer::from_gguf(&g)?;
    let ids = tok.encode_special("[INST]1234567[/INST]", true)?;
    assert_eq!(ids[..2], [1, 3]);
    assert_eq!(ids.last(), Some(&4));
    let mut digits = vec![];
    for s in ["1", "234", "567"] {
        digits.extend(tok.encode(s)?);
    }
    assert_eq!(&ids[2..ids.len() - 1], digits);
    assert_eq!(tok.decode(&ids[2..ids.len() - 1])?, "1234567");
    Ok(())
}

#[test]
#[ignore = "set STRATA_NEMO_MODEL to a complete two-shard Nano checkpoint"]
fn checkpoint_overlap_matches_serial() -> Result<()> {
    crate::engine::use_gpu();
    let path = std::env::var("STRATA_NEMO_MODEL")?;
    let g = Gguf::open(path.as_ref())?;
    let mut m = Model::new(&g)?;
    let mut run = |overlap| {
        m.clear();
        m.overlap = overlap;
        (m.prefill(&[1, 3, 2000]), m.step(42))
    };
    let parallel = run(true);
    let serial = run(false);
    for (a, b) in [(parallel.0, serial.0), (parallel.1, serial.1)] {
        assert!(!a.is_empty() && a.len() == b.len());
        assert!(a.iter().zip(b).all(|(&x, y)| x.is_finite() && x == y));
    }
    Ok(())
}

#[test]
#[ignore = "set STRATA_NEMO_MODEL to a complete two-shard Nano checkpoint"]
fn checkpoint_prefill_matches_steps() -> Result<()> {
    crate::engine::use_gpu();
    let path = std::env::var("STRATA_NEMO_MODEL")?;
    let g = Gguf::open(path.as_ref())?;
    let mut m = Model::new(&g)?;
    let ids = [1, 3, 2000];
    let batch = m.prefill(&ids);
    m.clear();
    let mut single = vec![];
    for id in ids {
        single = m.step(id);
    }
    assert!(batch.iter().chain(&single).all(|x| x.is_finite()));
    assert_eq!(ops::argmax(&batch), ops::argmax(&single));
    let err = batch.iter().zip(&single).map(|(x, y)| (x - y).abs()).fold(0., f32::max);
    if mat::dev_info().is_none() {
        assert!(err < 0.05, "max logit difference {err}");
        return Ok(());
    }
    // On a GPU, attention reads several tokens with another kernel than one (f16 inputs on tensor cores), and the int8
    // inputs of later layers amplify that. An RTX 2080 gives a divergence of 0.0075 here, and 0.008 between steps whose
    // embeddings differ by one part in a million.
    let log_p = |l: &[f32]| -> Vec<f64> {
        let top = l.iter().copied().fold(f32::MIN, f32::max) as f64;
        let sum = l.iter().map(|&x| (x as f64 - top).exp()).sum::<f64>().ln();
        l.iter().map(|&x| x as f64 - top - sum).collect()
    };
    let kl: f64 = log_p(&single).iter().zip(log_p(&batch)).map(|(p, q)| p.exp() * (p - q)).sum();
    eprintln!("max logit difference {err}, KL divergence {kl:.4}");
    assert!(kl < 0.02, "KL divergence {kl}, max logit difference {err}");
    Ok(())
}

/// `--gpu-picks` only moves the choice of the experts: every token must come out as when the CPU picks them.
#[test]
#[ignore = "set STRATA_NEMO_GGUF and run alone with a GPU"]
fn checkpoint_gpu_picks_match_cpu_picks() -> Result<()> {
    crate::engine::use_gpu();
    crate::settings::update(|s| s.gpu_picks = true);
    let g = Gguf::open(std::env::var("STRATA_NEMO_GGUF")?.as_ref())?;
    let tok = crate::text::tokenizer::Tokenizer::from_gguf(&g)?;
    let mut m = Model::for_inference(&g)?;
    let ids = tok.encode("The lighthouse keeper climbed the stairs every evening and lit the lamp before the ships came home. \
            fn main() { let mut map = HashMap::new(); map.insert(1, 2); } Il gatto dorme sul tetto mentre piove, e nessuno lo \
            sveglia prima che la cena sia pronta in tavola, neppure quando arrivano gli ospiti dalla campagna.")?;
    // Experts change places between queued tokens.
    let vram = m.experts.clone().context("no expert cache")?;
    let vram = vram.vram.as_ref().context("no VRAM for experts")?;
    let before = vram.lock().unwrap().swaps;
    for i in 0..160 { m.try_step((i * 31 + 7) * 97 % 60_000)?; }
    assert!(vram.lock().unwrap().swaps > before, "no expert moved");
    crate::settings::update(|s| s.fixed_experts = true);
    let moe = m.layers.iter().filter(|l| l.ffn.as_ref().is_some_and(|f| f.moe.is_some())).count();
    let long: Vec<u32> = ids.iter().cycle().enumerate().map(|(i, &t)| if i % 7 == 3 { (i as u32 * 97 + 13) % 60_000 } else { t }).take(m.cfg.top - 8).chain(ids[..40].iter().copied()).collect();
    // The second text passes the length from which attention picks its rows.
    for (what, ids, start) in [("short", &ids, 40), ("long", &long, m.cfg.top - 8)] {
        // The first long text takes VRAM from the experts for its K/V rows; those that leave round differently.
        m.clear();
        m.prefill(&ids[..start]);
        for &t in &ids[start..] { m.step(t); }
        let mut runs = vec![];
        for on in [true, true, false, false] {
            crate::settings::update(|s| s.gpu_picks = on);
            m.clear();
            m.prefill(&ids[..start]);
            let mut all = 0;
            runs.push(ids[start..].iter().map(|&t| {
                let y = m.step(t);
                let (hits, misses) = m.pipe.as_ref().unwrap().lock().unwrap().queued().unwrap();
                if on && hits + misses != moe * m.cfg.n_used {
                    let empty: Vec<_> = m.layers.iter().enumerate().filter_map(|(il, l)|
                        (l.ffn.as_ref()?.moe.as_ref()?.experts.loaded() == 0).then_some(il)).collect();
                    eprintln!("{what}: {} of {moe} layers queued, no resident experts at {empty:?}", (hits + misses) / m.cfg.n_used);
                }
                all += (hits + misses == moe * m.cfg.n_used) as usize;
                y
            }).collect::<Vec<_>>());
            // The first token of a text and the first long one still take the CPU's path in places.
            assert!(!on || all + 2 >= ids.len() - start, "{what}: every layer was queued for only {all} tokens");
        }
        // Activations are rounded to 8 bits in every layer: weights off by a millionth already move the logits by 1% to 4%.
        let rel = |a: &[f32], b: &[f32]| (a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / dot(a, a)).sqrt();
        let pairs = || runs[2].iter().zip(&runs[1]);
        let mean = pairs().map(|(c, g)| rel(c, g)).sum::<f32>() / runs[2].len() as f32;
        let same = pairs().filter(|(c, g)| ops::argmax(c) == ops::argmax(g)).count();
        eprintln!("{what}: mean difference {mean}, {same} of {} tokens the same", runs[2].len());
        assert!(mean < 0.05 && same * 10 >= runs[2].len() * 9, "{what}: mean difference {mean}, {same} of {} tokens the same", runs[2].len());
        let first = |a: &[Vec<f32>], b: &[Vec<f32>]| a.iter().zip(b).position(|(a, b)| a != b);
        eprintln!("{what}: repeats differ from token {:?} (GPU picks), {:?} (CPU picks)", first(&runs[0], &runs[1]), first(&runs[2], &runs[3]));
        assert!(runs[0] == runs[1], "{what}: queued layers repeat exactly");
    }
    Ok(())
}

/// Batched decode on the real weights: a sequence must not depend on what it shares the batch with, and must stay
/// as close to its own steps as the same tokens read as one prompt do (other kernels, other rounding).
#[test]
#[ignore = "set STRATA_NEMO_GGUF and run alone with a GPU"]
fn checkpoint_step_batch_matches_solo() -> Result<()> { compare_batch(false) }

#[test]
#[ignore = "set STRATA_NEMO_GGUF and run alone on a GPU with Q4_K dense weights"]
fn checkpoint_batch_q4_k() -> Result<()> { compare_batch(true) }

fn compare_batch(shrink: bool) -> Result<()> {
    // The CPU's share would change between the runs that are compared, and with it their rounding.
    crate::settings::update(|s| s.fixed_experts = true);
    crate::engine::use_gpu();
    let mut g = Gguf::open(std::env::var("STRATA_NEMO_GGUF")?.as_ref())?;
    if shrink { g.shrink_dense(12)?; }
    let tok = crate::text::tokenizer::Tokenizer::from_gguf(&g)?;
    let mut a = Model::new(&g)?;
    assert!(a.layers_off_card().is_empty(), "the weights do not fit: the batched path would not run");
    assert_eq!(crate::engine::slots::forks(&mut a, 1).len(), 1);
    let mut b = a.new_slot();
    let texts = ["The lighthouse keeper climbed the stairs every evening and lit the lamp before the ships",
        "A hash map stores each key in a bucket. To find a key, it computes the hash of the key and then looks"];
    let ids: Vec<Vec<u32>> = texts.iter().map(|t| tok.encode(t)).collect::<Result<_>>()?;
    let err = |x: &[f32], w: &[f32]| (x.iter().zip(w).map(|(x, y)| (x - y).powi(2)).sum::<f32>() / dot(w, w)).sqrt();
    const N: usize = 4;
    let (mut solo, mut noise) = (vec![], 0f32);
    for p in &ids {
        let at = p.len() - N;
        a.clear();
        a.prefill(&p[..at]);
        let steps: Vec<_> = p[at..].iter().map(|&t| a.step(t)).collect();
        for (k, w) in steps.iter().enumerate() {
            a.clear();
            let e = err(&a.prefill(&p[..=at + k]), w);
            eprintln!("prompt against steps: relative RMS {e}");
            noise = noise.max(e);
        }
        solo.push(steps);
    }
    // Rows of the batch (x, y), step by step.
    let mut pair = |x: usize, y: usize| -> Result<Vec<Vec<Vec<f32>>>> {
        let at = [x, y].map(|i| ids[i].len() - N);
        a.clear();
        b.clear();
        a.prefill(&ids[x][..at[0]]);
        b.prefill(&ids[y][..at[1]]);
        (0..N).map(|k| Model::step_batch(&mut [&mut a, &mut b], &[ids[x][at[0] + k], ids[y][at[1] + k]])).collect()
    };
    let (mixed, twin, swapped) = (pair(0, 1)?, pair(0, 0)?, pair(1, 0)?);
    for k in 0..N {
        eprintln!("step {k}: twin {} swapped {}", err(&mixed[k][0], &twin[k][0]), err(&mixed[k][0], &swapped[k][1]));
        ensure!(mixed[k][0] == twin[k][0] && twin[k][0] == twin[k][1], "a row depends on its partner in the batch");
        ensure!(mixed[k][0] == swapped[k][1] && mixed[k][1] == swapped[k][0], "a row depends on its place in the batch");
        for i in 0..2 {
            let e = err(&mixed[k][i], &solo[i][k]);
            eprintln!("step {k} row {i}: batch against solo, relative RMS {e}");
            ensure!(e <= 2. * noise, "the batched step is further from a step alone than rounding explains");
        }
    }
    Ok(())
}

/// Experts that move in and out of VRAM between tokens leave the results alone: every slot holds what the tables
/// say after each step, and the logits are as close to a run without any as rounding allows.
#[test]
#[ignore = "set STRATA_NEMO_GGUF and run alone with a GPU"]
fn checkpoint_experts_follow_the_routing() -> Result<()> {
    crate::engine::use_gpu();
    let path = std::env::var("STRATA_NEMO_GGUF")?;
    let g = Gguf::open_with_moe_options(path.as_ref(), crate::files::gguf::MoeOptions { arena: true, exl3_dense: true, ..Default::default() })?;
    let tok = crate::text::tokenizer::Tokenizer::from_gguf(&g)?;
    let mut m = Model::for_inference(&g)?;
    let cache = m.experts.clone().context("no expert cache")?;
    let vram = cache.vram.as_ref().context("no VRAM for experts")?;
    let check = |m: &Model| { let _ = m; vram.lock().unwrap().check(&mat::dev::get().unwrap().lock().unwrap()) };
    let ids = tok.encode("The lighthouse keeper climbed the stairs every evening and lit the lamp before the ships \
            came home. fn main() { let mut map = HashMap::new(); map.insert(1, 2); } Il gatto dorme sul tetto mentre \
            piove, e nessuno lo sveglia prima che la cena sia pronta in tavola.")?;
    let err = |x: &[f32], w: &[f32]| (x.iter().zip(w).map(|(x, y)| (x - y).powi(2)).sum::<f32>() / dot(w, w)).sqrt();
    const START: usize = 34;
    // Another text in between, whose experts take the place of the first ones.
    let other: Vec<u32> = ids.iter().rev().map(|&t| (t * 31 + 7) % 60_000).cycle().take(160).collect();
    let run = |m: &mut Model, checked: bool| -> Result<Vec<Vec<f32>>> {
        m.clear();
        m.prefill(&ids[..START]);
        if checked { check(m)?; }
        ids[START..].iter().enumerate().map(|(i, &t)| {
            let y = m.try_step(t)?;
            if checked && i % 8 == 7 { check(m)?; }
            Ok(y)
        }).collect()
    };
    let first = run(&mut m, true)?;
    m.clear();
    for (i, &t) in other.iter().enumerate() { m.try_step(t)?; if i % 32 == 31 { check(&m)?; } }
    let hot = [first, run(&mut m, true)?];
    let (count, bytes) = vram.lock().unwrap().usage();
    eprintln!("{count} experts in {} MiB, {} copies", bytes >> 20, vram.lock().unwrap().swaps);
    ensure!(count > 100 && vram.lock().unwrap().swaps > count + 100, "too few experts were replaced to test it");
    // The experts themselves, on the CPU and on the GPU, against the same sum without any rounding of the input.
    {
        let dev = mat::dev::get().unwrap().lock().unwrap();
        let mut pipe = m.pipe.as_ref().unwrap().lock().unwrap();
        let mut worst = [0f32; 2];
        for (il, l) in m.layers.iter().enumerate() {
            let Some(x) = l.ffn.as_ref().and_then(|f| f.moe.as_ref()).map(|m| &m.experts) else { continue };
            let held: Vec<_> = x.table.lock().unwrap().exps.iter().enumerate().filter_map(|(e, i)| Some((e, (*i)?)).map(|(e, i)| (e, [i[0], i[1]]))).take(10).collect();
            if held.is_empty() { continue; }
            let latent: Vec<f32> = (0..LAT).map(|i| ((i * 37 + il * 11) % 101) as f32 / 50. - 1.).collect();
            let routes: Vec<(usize, f32)> = held.iter().enumerate().map(|(j, h)| (h.0, 0.05 + 0.02 * j as f32)).collect();
            x.stack(il, 0).in_ram(held.iter().map(|h| h.0), m.cfg.n_expert)?;
            let mut want = vec![0f32; LAT];
            for &(e, w) in &routes {
                let mut a = exact(&x.up.expert_host(e, m.cfg.n_expert), &latent);
                activate(&mut a);
                for (o, v) in want.iter_mut().zip(exact(&x.down.expert_host(e, m.cfg.n_expert), &a)) { *o += w * v; }
            }
            let order: Vec<usize> = (0..routes.len()).collect();
            let x = &Experts { shape: Shape { n_used: routes.len(), ..x.shape }, ..x.clone() };
            let mut out = vec![];
            let mut cpu = vec![0f32; LAT];
            x.add_rows(&latent, &routes, &order, Reads { il, cache: None, all: false }, &mut out, &mut cpu);
            // Every other one copied from RAM, as for an expert that is not in VRAM.
            let on: Vec<_> = held.iter().zip(&routes).enumerate().map(|(j, (h, r))| (if j % 2 == 0 {
                card::Held::Slot(h.1)
            } else {
                card::Held::Copy(x.get(h.0))
            }, r.1)).collect();
            let gpu = pipe.sums_of(&dev, il, x, &latent, |p| p.run_token(&dev, il, x, &on))?;
            for (w, y) in worst.iter_mut().zip([&cpu, &gpu]) { *w = w.max(err(y, &want)); }
            // A prompt chunk: most experts are copied, some for many tokens, some for a few.
            let (n, k) = (96, m.cfg.n_used);
            let latent: Vec<f32> = (0..n * LAT).map(|i| ((i * 37 + il * 11 + i / 97) % 101) as f32 / 50. - 1.).collect();
            let route = |t: usize, j: usize| (match j { 0 => held[t % held.len()].0, 1 => 7, _ => (t / 3 * k * 5 + j * 29) % m.cfg.n_expert }, 0.02 + 0.01 * j as f32);
            let routes: Vec<_> = (0..n * k).map(|i| route(i / k, i % k)).collect();
            x.stack(il, 0).in_ram(routes.iter().map(|r| r.0), m.cfg.n_expert)?;
            let x = &m.layers[il].ffn.as_ref().unwrap().moe.as_ref().unwrap().experts;
            let jobs = x.split(&routes, |count, on| ungated::heaviest(count, on, 0.)).jobs;
            let mut want = vec![0f32; n * LAT];
            if il % 9 == 3 {
                let parts: Vec<Vec<f32>> = routes.par_iter().enumerate().map(|(i, &(e, w))| {
                    let mut a = exact(&x.up.expert_host(e, m.cfg.n_expert), &latent[i / k * LAT..][..LAT]);
                    activate(&mut a);
                    exact(&x.down.expert_host(e, m.cfg.n_expert), &a).iter().map(|v| v * w).collect()
                }).collect();
                for (i, y) in parts.iter().enumerate() { for (o, v) in want[i / k * LAT..].iter_mut().zip(y) { *o += v; } }
                let got = pipe.sums_of(&dev, il, x, &latent, |p| p.run_experts(&dev, il, x, &jobs, n).map(drop))?;
                let e = got.chunks_exact(LAT).zip(want.chunks_exact(LAT)).map(|(a, b)| err(a, b)).fold(0f32, f32::max);
                eprintln!("layer {il}: chunk of {n} tokens, {} experts, {} copied: worst relative RMS {e}", jobs.len(), jobs.iter().filter(|j| j.resident.is_none()).count());
                ensure!(e <= 0.03, "a prompt chunk's experts are wrong on the GPU");
            }
        }
        eprintln!("one layer's experts against exact inputs, worst relative RMS: CPU {} GPU {}", worst[0], worst[1]);
        ensure!(worst[1] > 0. && worst[1] <= 1.25 * worst[0], "experts are less exact in VRAM");
    }
    // Run once more, so that experts are in VRAM only, then take them out: their bytes in RAM are the file's.
    run(&mut m, false)?;
    let held: Vec<(usize, usize)> = m.layers.iter().enumerate().filter_map(|(il, l)| Some((il, &l.ffn.as_ref()?.moe.as_ref()?.experts)))
        .flat_map(|(il, x)| x.table.lock().unwrap().exps.iter().enumerate().filter(|x| x.1.is_some()).map(|x| (il, x.0)).collect::<Vec<_>>()).collect();
    let bytes = |il: usize, e: usize| {
        m.layers[il].ffn.as_ref().unwrap().moe.as_ref().unwrap().experts.get(e).map(|w| w.data)
    };
    vram.lock().unwrap().free_again();
    let gone = held.iter().filter(|&&(il, e)| bytes(il, e)[0][8192..16384].iter().all(|&b| b == 0)).count();
    eprintln!("{gone} of {} experts in VRAM only", held.len());
    ensure!(gone == held.len() || g.anon_spans().is_empty(), "experts in VRAM kept their RAM");
    vram.lock().unwrap().empty(&mut mat::dev::get().unwrap().lock().unwrap())?;
    check(&m)?;
    assert_eq!(vram.lock().unwrap().usage(), (0, 0));
    for &(il, e) in &held { cache.in_ram(il, [e])?; }
    for (start, len) in g.anon_spans() {
        use std::os::unix::fs::FileExt;
        let file = std::fs::File::open(&path)?;
        for b in held.iter().flat_map(|&(il, e)| bytes(il, e)) {
            let at = b.as_ptr() as usize - start;
            ensure!(at + b.len() <= len, "one file expected");
            let mut want = vec![0; b.len()];
            file.read_exact_at(&mut want, at as u64)?;
            ensure!(want == b, "an expert came back from VRAM changed");
        }
    }
    // The reference runs every expert on the CPU.
    m.tuner.user = Some(1.);
    let cold = run(&mut m, false)?;
    assert_eq!(vram.lock().unwrap().usage(), (0, 0));
    if m.layers.iter().filter_map(|l| l.ffn.as_ref()?.moe.as_ref()).any(|x| x.experts.exl3()) {
        // The CPU rounds these experts far more than the GPU does, which `noise` does not show: both against exact ones.
        crate::quant::exl3::EXACT.store(true, Ordering::Relaxed);
        let want = run(&mut m, false)?;
        crate::quant::exl3::EXACT.store(false, Ordering::Relaxed);
        let off = |r: &[Vec<f32>]| r.iter().zip(&want).map(|(x, w)| err(x, w)).sum::<f32>() / want.len() as f32;
        let (on, cpu) = ([off(&hot[0]), off(&hot[1])], off(&cold));
        eprintln!("per token {:.3?}", hot[0].iter().zip(&want).map(|(x, w)| err(x, w)).collect::<Vec<_>>());
        eprintln!("mean relative RMS from exact experts: in VRAM {on:?}, on the CPU {cpu}");
        ensure!(on.iter().all(|e| *e <= 1.1 * cpu), "VRAM experts change the logits by more than rounding");
        return Ok(());
    }
    // How far rounding alone takes the logits: the same tokens read as a prompt.
    let mut noise = 0f32;
    for at in START..ids.len() {
        m.clear();
        noise = noise.max(err(&m.prefill(&ids[..=at]), &cold[at - START]));
    }
    for h in &hot {
        let e: Vec<f32> = h.iter().zip(&cold).map(|(x, w)| err(x, w)).collect();
        let same = h.iter().zip(&cold).filter(|(x, w)| ops::argmax(x) == ops::argmax(w)).count();
        let mean = e.iter().sum::<f32>() / e.len() as f32;
        // Where two experts are about equally likely, rounding picks another one and that token alone jumps.
        let mut sorted = e.clone();
        sorted.sort_by(|a, b| b.total_cmp(a));
        eprintln!("relative RMS mean {mean} worst {:?}, prompt against steps {noise}; same first choice {same} of {}", &sorted[..2], e.len());
        ensure!(mean <= noise && sorted[1] <= 2. * noise, "VRAM experts change the logits by more than rounding");
    }
    Ok(())
}

#[test]
fn new_slot_isolates_sequence_state_and_shares_gpu_experts() {
    use crate::quant::GgmlType;
    let zeros = vec![0u8; 4 * D * 4];
    let dummy = |rows, cols| Mat {
        data: &zeros[..],
        ty: GgmlType::F32,
        rows,
        cols,
        cpu: true,
        gpu: None,
        scale: 1.0,
        expert_stride: 0,
        nvfp4_scale_off: None,
    };
    let exp_tbl = Table::new(256);
    let m0 = Model {
        cfg: Config {
            n_layer: 2,
            n_vocab: 0,
            n_expert: 4,
            n_used: 2,
            n_ctx: 128,
            scale: 1.0,
            logit_bias: false,
            top: 64,
        },
        kv: Kv::of(vec![1, 2, 3]),
        emb: dummy(4, D),
        head: Read { w: vec![1.; 3], norm: vec![1.; D] },
        output: dummy(4, D),
        layers: vec![
            Layer {
                res: Residual { read: Read { w: vec![1.; 3], norm: vec![1.; D] }, mix: vec![0.; 9], write: vec![1.; 3] },
                qkv: [dummy(4, 4), dummy(4, 4), dummy(4, 4)],
                output: dummy(4, 4),
                mixer: Mixer::Delta(Delta {
                    resident: OnCard::default(),
                    disabled: false,
                    gate: dummy(4, 4),
                    alpha: dummy(4, 4),
                    beta: dummy(4, 4),
                    a: vec![0.; H],
                    dt: vec![0.; H],
                    norm: vec![1.; H * V],
                    conv: vec![0.; 4 * C],
                    history: vec![7.; 3 * C],
                    state: vec![9.; H * K * V],
                }),
                ffn: None,
            },
            Layer {
                res: Residual { read: Read { w: vec![1.; 3], norm: vec![1.; D] }, mix: vec![0.; 9], write: vec![1.; 3] },
                qkv: [dummy(4, 4), dummy(4, 4), dummy(4, 4)],
                output: dummy(4, 4),
                mixer: Mixer::Attention(Attention {
                    prefix: OnCard::default(),
                    mirror: OnCard::default(),
                    ik: dummy(4, 4),
                    iq: dummy(4, 4),
                    proj: dummy(4, 4),
                    kn: vec![1.; K],
                    kb: vec![0.; K],
                    qn: vec![1.; D],
                    qb: vec![0.; D],
                    index: vec![3.; K],
                    keys: kv::Cache::Turbo(vec![[1u8; 68]]),
                    values: kv::Cache::Turbo(vec![[2u8; 68]]),
                }),
                ffn: Some(Ffn {
                    res: Residual { read: Read { w: vec![1.; 3], norm: vec![1.; D] }, mix: vec![0.; 9], write: vec![1.; 3] },
                    up: dummy(4, 4),
                    down: dummy(4, 4),
                    moe: Some(Moe {
                        read: Read { w: vec![1.; 3], norm: vec![1.; D] },
                        router: dummy(4, 4),
                        compress: dummy(4, 4),
                        expand: dummy(4, 4),
                        norm: vec![1.; LAT],
                        experts: Experts {
                            shape: Shape { input: 4, hidden: 4, output: 4, n_expert: 4, n_used: 1, scale: 1., logit_bias: false },
                            up: dummy(4, 4),
                            down: dummy(4, 4),
                            bias: vec![0.; 4],
                            table: std::sync::Arc::clone(&exp_tbl),
                            mapped: false,
                        },
                    }),
                }),
            },
        ],
        layer_card: vec![0, 1],
        host: None,
        experts: None,
        locked: None,
        overlap: true,
        pool: None,
        pipe: None,
        gpu_guard: std::sync::Arc::new(std::sync::Mutex::new(())),
        expert_out: vec![5.; 16],
        mtp: None,
        drafter: Default::default(),
        tuner: tune::Tuner::new(0.62, Some(0.6)),
    };

    assert_eq!(m0.reusable(&[1, 2, 3, 4]), 3);
    assert_eq!(m0.reusable(&[1, 2, 3]), 0);
    assert_eq!(m0.reusable(&[1, 2, 9, 4]), 0);
    assert_eq!(m0.layer_cards(), &[0, 1]);

    let m1 = m0.new_slot();
    assert!(m1.kv.toks.is_empty());
    assert!(m1.expert_out.is_empty());
    assert_eq!(m1.layer_cards(), &[0, 1]);
    assert_eq!(std::sync::Arc::strong_count(&m0.gpu_guard), 2);
    // Delta state and Attention caches must start zeroed/empty in the new slot.
    let Mixer::Delta(d1) = &m1.layers[0].mixer else { panic!("expected Delta") };
    assert!(d1.state.iter().all(|&v| v == 0.) && d1.history.iter().all(|&v| v == 0.));
    let Mixer::Attention(a1) = &m1.layers[1].mixer else { panic!("expected Attention") };
    assert!(a1.index.is_empty());
    assert!(matches!(&a1.keys, kv::Cache::Turbo(v) if v.is_empty()));
    // Shared GPU expert residency table points to the same Arc.
    let m1_exp = m1.layers[1].ffn.as_ref().unwrap().moe.as_ref().unwrap();
    assert!(std::sync::Arc::ptr_eq(&exp_tbl, &m1_exp.experts.table));
}
