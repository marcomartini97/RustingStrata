//! Run in its own test process because the engine scheduling option is process-wide.
#[allow(dead_code)]
#[path = "../src/testutil.rs"]
mod testutil;

use rusting_strata::{backend, gguf::Gguf, gpu_model::GpuModel, model::Model, overlap};

#[test]
#[ignore = "requires a GPU backend, select with STRATA_DS_BACKEND"]
fn serial_experts_match_overlapped_prefill_and_decode() -> anyhow::Result<()> {
    let path = std::env::temp_dir().join(format!("strata-overlap-{}.gguf", std::process::id()));
    testutil::make_qwen3moe(&path);
    let mut g = Gguf::open(&path)?;
    g.moe.prefill_cpu = true;
    g.moe.cpu_frac = Some(0.5);
    let m = Model::load(&g)?;
    let kind = std::env::var("STRATA_DS_BACKEND").ok();
    let run = |enabled| -> anyhow::Result<_> {
        overlap::configure(Some(enabled));
        let gpu = backend::open(kind.as_deref(), 0)?;
        // Leave no expert slots, forcing a CPU request for every token.
        let mut gm = GpuModel::load(&m, gpu, 64, 16, usize::MAX / 2, 0)?;
        gm.short = 0;
        let prefill = gm.prefill(&[1, 2, 3, 4, 5, 6, 7, 1])?;
        let logits = [gm.step(1)?, gm.step(2)?, gm.step(3)?];
        assert!(gm.misses > 0);
        Ok((prefill, logits))
    };
    assert_eq!(run(false)?, run(true)?);
    drop(m);
    drop(g);
    std::fs::remove_file(path)?;
    Ok(())
}
