// Shared by integration tests via `mod common;`.
#![allow(dead_code)]

pub const DEFAULT_MODEL: &str = "/mnt/ollama/hub/models--unsloth--Qwen3.6-35B-A3B-MTP-GGUF/snapshots/5bc3e238d916f48a861bac2f8a1990a0e9b7e98d/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf";

pub fn model_path() -> Option<std::path::PathBuf> {
    let p = std::path::PathBuf::from(std::env::var("STRATA_MODEL").unwrap_or_else(|_| DEFAULT_MODEL.into()));
    if p.exists() { Some(p) } else { eprintln!("SKIP: model file missing"); None }
}

/// The released Qwen4-35B-A3B (arch `qwen4exp`, MTP block in the file), or `STRATA_QWEN4`; `None` when missing.
pub fn qwen4_path() -> Option<std::path::PathBuf> {
    let p: std::path::PathBuf = std::env::var_os("STRATA_QWEN4").map(Into::into).unwrap_or_else(||
        "/home/vasylt/Code/rusting/models-qwen4/UD-Q5_K_M/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf".into());
    if p.exists() { Some(p) } else { eprintln!("SKIP: Qwen4 file missing"); None }
}

/// True for the default model, wherever it is stored (`STRATA_MODEL` pointing at a copy with the same file name
/// counts); tests of its exact shapes and type mix skip those checks on any other.
pub fn is_default_model(p: &std::path::Path) -> bool {
    let d = p.file_name().is_some() && p.file_name() == std::path::Path::new(DEFAULT_MODEL).file_name();
    if !d { eprintln!("SKIP: default-model checks on {}", p.display()); }
    d
}

/// A sibling `mmproj` next to the model (`find_sibling`), or `None` when the directory has none.
pub fn mmproj_path() -> Option<std::path::PathBuf> {
    let p = model_path()?;
    let s = rusting_strata::vision::find_sibling(&p);
    if s.is_none() { eprintln!("SKIP: no sibling mmproj next to {}", p.display()); }
    s
}

/// Held by tests that load the whole model on the GPU: two at once do not fit in 12 GB.
pub fn gpu_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Settings changed until the guard drops, then put back as they were (also when the test panics). It borrows the
/// `gpu_lock()` guard until then: model loads read them, and every test that loads one holds the lock.
#[must_use = "the settings are put back as soon as the guard drops"]
pub struct Set<'a>(#[allow(dead_code)] &'a std::sync::MutexGuard<'static, ()>, std::sync::Arc<rusting_strata::settings::Settings>);

impl<'a> Set<'a> {
    pub fn new(gpu: &'a std::sync::MutexGuard<'static, ()>, f: impl FnOnce(&mut rusting_strata::settings::Settings)) -> Set<'a> {
        let old = rusting_strata::settings::get();
        rusting_strata::settings::update(f);
        Set(gpu, old)
    }
}

impl Drop for Set<'_> {
    fn drop(&mut self) { rusting_strata::settings::update(|s| *s = (*self.1).clone()) }
}

/// Both cache formats of the backends opened from here on.
pub fn set_kv(k: &str, v: &str) { rusting_strata::settings::update(|s| s.kv = Some((k.into(), v.into()))) }

/// The backend `STRATA_TEST_GPU` names (`cuda`, `vulkan` or `hip`), put in the settings for the models of this process.
pub fn test_gpu() -> Option<String> {
    let b = std::env::var("STRATA_TEST_GPU").ok()?;
    rusting_strata::settings::update(|s| { s.gpu = Some(true); s.backend = Some(b.clone()); });
    Some(b)
}

use rusting_strata::backend::{Backend, Buf, Plain};

/// The backend names in `STRATA_TEST_BACKENDS` (comma-separated, case-insensitive), or `None` when it is absent or
/// empty. A selection lets GPU tests run on one backend while another cannot open (the CUDA sm_70 NVRTC panic).
fn selected_backends() -> Option<Vec<String>> {
    let v = std::env::var("STRATA_TEST_BACKENDS").ok()?;
    let names: Vec<String> = v.split(',').map(str::trim).filter(|s| !s.is_empty()).map(str::to_ascii_lowercase).collect();
    (!names.is_empty()).then_some(names)
}

/// Every GPU backend that opens on this machine, by name. One that fails to open for lack of a device is skipped
/// with a note; any other error (such as a kernel compile error) fails the test. `STRATA_TEST_BACKENDS` restricts
/// the set: a backend it does not name is reported as `SKIP: <name> (filtered)` and never opened, so it cannot panic.
pub fn backends() -> Vec<(&'static str, Box<dyn Backend>)> {
    let sel = selected_backends();
    let wanted = |name: &str| sel.as_ref().is_none_or(|s| s.iter().any(|n| n == name));
    let mut v: Vec<(&'static str, Box<dyn Backend>)> = vec![];
    if wanted("cuda") {
        match rusting_strata::backend::cuda::Gpu::new(0) {
            Ok(g) => v.push(("cuda", Box::new(g))),
            Err(e) if format!("{e}") == "CUDA init" => eprintln!("SKIP: cuda: {e:#}"),
            Err(e) => panic!("{e:#}"),
        }
    } else {
        eprintln!("SKIP: cuda (filtered)");
    }
    if wanted("vulkan") {
        match vk_new() {
            Ok(g) => v.push(("vulkan", Box::new(g))),
            Err(e) if format!("{e}") == "Vulkan init" => eprintln!("SKIP: vulkan: {e:#}"),
            Err(e) => panic!("{e:#}"),
        }
    } else {
        eprintln!("SKIP: vulkan (filtered)");
    }
    if wanted("hip") {
        match rusting_strata::backend::hip::Gpu::new(0) {
            Ok(g) => v.push(("hip", Box::new(g))),
            // A missing runtime and a missing hiprtc both carry "HIP init" in the chain, the second under more context.
            Err(e) if e.chain().any(|c| c.to_string() == "HIP init") => eprintln!("SKIP: hip: {e:#}"),
            Err(e) => panic!("{e:#}"),
        }
    } else {
        eprintln!("SKIP: hip (filtered)");
    }
    if let Some(sel) = sel {
        for name in sel.iter().filter(|n| !matches!(n.as_str(), "cuda" | "vulkan" | "hip")) {
            eprintln!("SKIP: {name} (filtered)");
        }
    }
    v
}

/// `Vk::new(0)`, one at a time: with every test thread creating a Vulkan device at once, the NVIDIA driver failed some
/// of them with "Initialization of an object has failed".
pub fn vk_new() -> anyhow::Result<rusting_strata::backend::vulkan::Vk> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    rusting_strata::backend::vulkan::Vk::new(0)
}

/// `backends()` less the named ones, for tests of ops a backend does not have yet.
pub fn backends_except(skip: &[&str]) -> Vec<(&'static str, Box<dyn Backend>)> {
    backends().into_iter().filter(|b| !skip.contains(&b.0)).collect()
}

/// A device copy of `v`.
pub fn up<T: Plain>(g: &dyn Backend, v: &[T]) -> Buf {
    let b = g.zeros::<T>(v.len()).unwrap();
    g.put(v, &b, 0).unwrap();
    b
}

/// All of `b` as values of `T`.
pub fn down<T: Plain>(g: &dyn Backend, b: &Buf) -> Vec<T> { g.get(b, 0, b.len() / size_of::<T>()).unwrap() }

/// Writes a GGUF: the keys, then f32 tensors of repeatable values, around 1 for the names with `norm`.
pub fn write_gguf(path: &std::path::Path, kvs: &[(String, rusting_strata::files::gguf::Value)], tensors: &[(String, Vec<u64>)]) {
    use rusting_strata::files::gguf::Value;
    fn text(b: &mut Vec<u8>, s: &str) { b.extend((s.len() as u64).to_le_bytes()); b.extend(s.as_bytes()); }
    fn kind(v: &Value) -> u32 { match v { Value::U32(_) => 4, Value::F32(_) => 6, Value::Bool(_) => 7, Value::Str(_) => 8, Value::Arr(_) => 9, _ => panic!("not written here: {v:?}") } }
    fn value(b: &mut Vec<u8>, v: &Value) {
        match v {
            Value::U32(x) => b.extend(x.to_le_bytes()),
            Value::F32(x) => b.extend(x.to_le_bytes()),
            Value::Bool(x) => b.push(*x as u8),
            Value::Str(s) => text(b, s),
            Value::Arr(a) => { b.extend(kind(&a[0]).to_le_bytes()); b.extend((a.len() as u64).to_le_bytes()); a.iter().for_each(|v| value(b, v)); }
            _ => unreachable!(),
        }
    }
    let (mut head, mut data, mut seed) = (b"GGUF".to_vec(), vec![], 1u32);
    head.extend(3u32.to_le_bytes());
    head.extend((tensors.len() as u64).to_le_bytes());
    head.extend((kvs.len() as u64).to_le_bytes());
    for (k, v) in kvs { text(&mut head, k); head.extend(kind(v).to_le_bytes()); value(&mut head, v); }
    for (name, dims) in tensors {
        text(&mut head, name);
        head.extend((dims.len() as u32).to_le_bytes());
        dims.iter().for_each(|d| head.extend(d.to_le_bytes()));
        head.extend(0u32.to_le_bytes());
        head.extend((data.len() as u64).to_le_bytes());
        let (at, scale) = if name.contains("norm") && !name.contains("gate_") { (1.0, 0.05) } else { (0.0, 0.15) };
        for _ in 0..dims.iter().product::<u64>() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            data.extend((at + scale * ((seed >> 8) as f32 / 8388608.0 - 1.0)).to_le_bytes());
        }
        data.resize(data.len().next_multiple_of(32), 0);
    }
    head.resize(head.len().next_multiple_of(32), 0);
    head.extend(data);
    std::fs::write(path, head).unwrap();
}

/// A sequence that goes back to a mark continues like one that never read further. `read` is the model's prefill.
pub fn goes_back_like_fresh<M: rusting_strata::engine::kv::Sequence>(m: &mut M, vocab: u32, tol: f32, read: impl Fn(&mut M, &[u32]) -> Vec<f32>) {
    let text = |n: usize, k: u32| (0..n as u32).map(|i| 1 + (i * i * 7 + i * k + k) % (vocab - 1)).collect::<Vec<_>>();
    let (system, turn, other) = (text(150, 3), text(20, 5), text(20, 8));
    let near = |what: &str, a: &[f32], b: &[f32]| {
        assert!(a.iter().all(|x| x.is_finite()), "{what}: not finite");
        let d = a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(a.len() == b.len() && d <= tol, "{what}: {d} from a fresh read");
    };
    // The logits of every step: a recurrent state that was not restored fades within a few tokens.
    let steps = |m: &mut M, ids: &[u32]| ids.iter().flat_map(|&t| read(m, &[t])).collect::<Vec<_>>();
    m.clear();
    read(m, &system);
    let want_other = { [steps(m, &other[..2]), read(m, &other[2..]), steps(m, &turn[..6])] };
    m.clear();
    read(m, &system);
    m.mark(None);
    let first = read(m, &turn);
    m.mark(Some(&first));
    // Long enough to push the marked rows out of a sliding window.
    let reply = steps(m, &text(40, 11));
    let prompt = [&system[..], &turn].concat();
    assert_eq!(m.resume(&prompt), (prompt.len(), Some(first)));
    near("the same reply again", &steps(m, &text(40, 11)), &reply);
    let edited = [&system[..], &other].concat();
    assert_eq!((m.reusable(&edited), m.resume(&edited)), (system.len(), (system.len(), None)));
    near("an edited turn", &steps(m, &other[..2]), &want_other[0]);
    near("the rest of it", &read(m, &other[2..]), &want_other[1]);
    near("its reply", &steps(m, &turn[..6]), &want_other[2]);
    assert_eq!(m.resume(&other), (0, None));
    assert!(m.kv().toks.is_empty());
}

/// Forks that take turns do not see each other's text.
pub fn forks_are_apart<M: rusting_strata::engine::slots::Forks>(m: &M, vocab: u32, tol: f32, read: impl Fn(&mut M, &[u32]) -> Vec<f32>) {
    let text = |k: u32| (0..24u32).map(|i| 1 + (i * i * 5 + i * k + k) % (vocab - 1)).collect::<Vec<_>>();
    let alone: Vec<Vec<f32>> = (2..5).map(|k| { let mut s = m.fork(); text(k).chunks(6).map(|c| read(&mut s, c)).last().unwrap() }).collect();
    let mut slots: Vec<M> = (0..3).map(|_| m.fork()).collect();
    let mut last = vec![vec![]; 3];
    for part in 0..4 { for (i, s) in slots.iter_mut().enumerate() { last[i] = read(s, &text(i as u32 + 2)[part * 6..][..6]); } }
    for (a, b) in last.iter().zip(&alone) {
        assert!(a.iter().zip(b).all(|(a, b)| (a - b).abs() <= tol), "a fork saw another's text");
    }
}

/// A weak check of `--split` on one GPU: it stands in for two cards (`backend::cards`), which panic when they get memory
/// of each other, and the model must compute what it does on one. `load` runs once for each. Skipped unless
/// `STRATA_TEST_BACKENDS` or `STRATA_TEST_GPU` names a backend.
pub fn split_is_like_one<M: rusting_strata::engine::slots::Forks>(gpu: &std::sync::MutexGuard<'static, ()>, vocab: u32, tol: f32, load: impl Fn() -> M, read: impl Fn(&mut M, &[u32]) -> Vec<f32>) {
    use rusting_strata::tensor::mat::{dev_bytes, dev_free};
    let Some(kind) = std::env::var("STRATA_TEST_GPU").ok().or_else(|| selected_backends()?.into_iter().next()) else { return eprintln!("SKIP: no GPU backend named") };
    struct Free;
    impl Drop for Free { fn drop(&mut self) { dev_free() } }
    let text: Vec<u32> = (0..76u32).map(|i| 1 + (i * i * 7 + i * 3 + 2) % (vocab - 1)).collect();
    let all: Vec<Vec<f32>> = [vec![0], vec![0, 0]].into_iter().map(|devices| {
        let cards = devices.len();
        let _set = Set::new(gpu, |s| { s.gpu = Some(true); s.backend = Some(kind.clone()); s.devices = devices; s.fixed_experts = true; });
        dev_free();
        let _free = Free;
        let mut m = load();
        let bytes = dev_bytes();
        assert!(bytes.len() == cards && bytes.iter().all(|&b| b > 0), "{cards} card(s) hold {bytes:?} bytes");
        let mut out = read(&mut m, &text[..40]);
        out.extend(read(&mut m, &text[40..70]));
        for t in &text[70..] { out.extend(read(&mut m, &[*t])); }
        if cards > 1 {
            goes_back_like_fresh(&mut m, vocab, tol, &read);
            forks_are_apart(&m, vocab, tol, &read);
        }
        out
    }).collect();
    let d = all[0].iter().zip(&all[1]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    eprintln!("two cards are {d} from one");
    assert!(all[0].len() == all[1].len() && d <= tol, "two cards are {d} from one");
}
