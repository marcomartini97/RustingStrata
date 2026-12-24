//! `bench`: prompt and generation speed of a model, as text and as a JSON record.
use super::*;

/// Round to the one decimal the text block prints, so the JSON carries exactly those digits (no second, different
/// rounding of the raw float).
pub(crate) fn round1(x: f64) -> f64 {
    format!("{x:.1}").parse().unwrap_or(x)
}

/// Mean/min/max of a benchmark series. The text block and the JSON record both read these fields, so the numbers
/// cannot drift apart.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Stat {
    pub(crate) mean: f64,
    pub(crate) min: f64,
    pub(crate) max: f64,
}

impl Stat {
    pub(crate) fn of(v: &[f64]) -> Self {
        if v.is_empty() { return Self { mean: 0.0, min: 0.0, max: 0.0 }; }
        // The same fold as the text block always used, so formatting cannot change any printed digit.
        let (lo, hi) = v.iter().fold((f64::INFINITY, 0f64), |(a, b), &x| (a.min(x), b.max(x)));
        Self { mean: round1(v.iter().sum::<f64>() / v.len() as f64), min: round1(lo), max: round1(hi) }
    }
    /// The `MEAN (MIN-MAX)` field of the `pp …` line.
    pub(crate) fn text(&self) -> String { format!("{:.1} ({:.1}-{:.1})", self.mean, self.min, self.max) }
}

/// The run-wide values of a `strata bench` invocation (`strata.bench.v1`).
pub(crate) struct BenchMeta<'a> {
    pub(crate) backend: &'a str,
    pub(crate) backend_arg: Option<&'a str>,
    pub(crate) device: &'a [usize],
    pub(crate) model: &'a Path,
    pub(crate) ctx: usize,
    pub(crate) chunk: usize,
    pub(crate) kv: &'a str,
    pub(crate) mtp: usize,
    pub(crate) tg: usize,
    pub(crate) reps: usize,
}

/// One `--pp` length: the two `Stat`s the text prints and what the expert record needs.
pub(crate) struct BenchResult {
    pub(crate) pp: usize,
    pub(crate) prefill: Stat,
    pub(crate) decode: Stat,
    /// Bytes of expert weights one decode token reads (0 without an expert cache: no `expert` object).
    pub(crate) bytes_per_token: usize,
    /// The same median decode rate the `expert traffic:` line prints.
    pub(crate) decode_median: f64,
}

/// The `strata.bench.v1` record. Pure so it can be tested without a model or a GPU.
pub(crate) fn bench_record(meta: &BenchMeta, results: &[BenchResult], expert: Option<&ExpertStats>, unix_time: u64) -> serde_json::Value {
    let mut v = json!({
        "schema": "strata.bench.v1",
        "unix_time": unix_time,
        "backend": meta.backend,
        "device": meta.device,
        "model": {
            "path": meta.model.display().to_string(),
            "name": meta.model.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
        },
        "ctx": meta.ctx,
        "chunk": meta.chunk,
        "kv": meta.kv,
        "mtp": meta.mtp,
        "tg": meta.tg,
        "reps": meta.reps,
    });
    if let Some(b) = meta.backend_arg { v["backend_arg"] = json!(b); }
    let results: Vec<_> = results.iter().map(|r| {
        let mut o = json!({
            "pp": r.pp,
            "prefill_tok_s": {"mean": r.prefill.mean, "min": r.prefill.min, "max": r.prefill.max},
            "decode_tok_s": {"mean": r.decode.mean, "min": r.decode.min, "max": r.decode.max},
        });
        if r.bytes_per_token > 0 {
            o["expert"] = json!({
                "bytes_per_token": r.bytes_per_token,
                "mb_per_token": round1(r.bytes_per_token as f64 / 1048576.0),
                "gb_per_s": round1(r.bytes_per_token as f64 * r.decode_median / 1e9),
                "at_decode_tok_s": round1(r.decode_median),
            });
        }
        o
    }).collect();
    v["results"] = json!(results);
    if let Some(e) = expert {
        v["expert"] = json!({
            "hit_rate_pct": if e.hits + e.misses == 0 { 100.0 } else { round1(100.0 * e.hits as f64 / (e.hits + e.misses) as f64) },
            "misses": e.misses,
            "swaps": e.swaps,
            "resident": e.resident,
            "total": e.total,
            "bytes_per_token": e.bytes_per_token,
            "mb_per_token": round1(e.bytes_per_token as f64 / 1048576.0),
        });
    }
    v
}

/// `--json-out` values: a file path, never `-` (stdout keeps the text block).
pub(crate) fn json_out_path(s: &str) -> Result<PathBuf, String> {
    if s == "-" {
        Err("`-` is not a file: stdout carries the text block, give a path".into())
    } else {
        Ok(PathBuf::from(s))
    }
}

/// Bytes this process has read from drives so far (Linux), for the benches' MiB read per decoded token.
pub(crate) fn disk_read() -> Option<u64> {
    std::fs::read_to_string("/proc/self/io").ok()?.lines()
        .find_map(|s| s.strip_prefix("read_bytes: ")?.trim().parse().ok())
}

pub(crate) fn prose(tok: &Tokenizer, n: usize) -> anyhow::Result<Vec<u32>> {
    if let Some(text) = BENCH_TEXT.get() {
        let mut ids = tok.encode(text)?;
        anyhow::ensure!(!ids.is_empty(), "--prompt-file gives no tokens");
        while ids.len() < n { ids.extend_from_within(..); }
        ids.truncate(n);
        return Ok(ids);
    }
    let text = "The river town woke before dawn. Fishermen checked their nets, bakers lit ovens, and a clockmaker \
        argued with his apprentice about gears, tides and the price of brass. In 1874 the bridge washed away; \
        the council voted 7 to 5 to rebuild it in stone. ";
    let ids: Vec<u32> = tok.encode(&text.repeat(n / 20 + 1))?.into_iter().take(n).collect();
    anyhow::ensure!(ids.len() == n, "prose prompt too short");
    Ok(ids)
}

/// Expert-cache counters for a DeepSeek/GLM bench run. `tensors_per_expert` is 3 (gate, up, down).
pub(crate) fn big_expert_stats(layers: usize, n_expert: usize) -> Option<ExpertStats> {
    let (_backend, resident, _bytes) = rusting_strata::tensor::mat::dev_info()?;
    let l = &rusting_strata::tensor::mat::EX_LOOKUPS;
    Some(ExpertStats {
        hits: l[0].swap(0, Relaxed) as usize,
        misses: l[1].swap(0, Relaxed) as usize,
        swaps: 0,
        resident,
        total: 3 * layers * n_expert,
        bytes_per_token: 0,
        cached: true,
        all_fast: false,
    })
}

pub(crate) fn write_bench_json(path: Option<PathBuf>, meta: &BenchMeta, results: &[BenchResult], expert: Option<&ExpertStats>,
                         extra: impl FnOnce(&mut serde_json::Value)) -> anyhow::Result<()> {
    let Some(path) = path else { return Ok(()) };
    let unix_time = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let mut record = bench_record(meta, results, expert, unix_time);
    extra(&mut record);
    let mut line = serde_json::to_string(&record)?;
    line.push('\n');
    std::fs::write(&path, line).with_context(|| format!("writing the JSON record to {}", path.display()))?;
    Ok(())
}

/// `rustingstrata bench` for the models of `engine`.
pub(crate) fn bench<A: Arch>(g: &Gguf, model: &Path, pp: &[usize], tg: usize, reps: usize, json_out: Option<PathBuf>, engine: &Engine) -> anyhow::Result<()> {
    use rusting_strata::{tensor::mat::{self, ExpertTraffic}, engine::Model as _};
    let tok = Tokenizer::from_gguf(g)?;
    let mut m = A::load(g, &tok, &Opts { ctx: engine.ctx, ..engine.own_opts(model)? })?;
    let (mut total, mut steps) = (ExpertTraffic::default(), 0u64);
    let (mut details, mut results) = (Vec::new(), Vec::with_capacity(pp.len()));
    // One untimed prefill first, as llama-bench does: the first run reads the experts off disk (page cache cold),
    // which is load time, not prefill speed.
    if let Some(&n) = pp.first() { m.prefill(&prose(&tok, n)?, Default::default())?; }
    for &n in pp {
        let ids = prose(&tok, n)?;
        let (mut p, mut d) = (Vec::new(), Vec::new());
        let (mut traffic, mut count, mut read) = (ExpertTraffic::default(), 0u64, Some(0u64));
        for _ in 0..reps {
            m.reset();
            let t = Instant::now();
            let logits = m.prefill(&ids, Default::default())?;
            p.push(n as f64 / t.elapsed().as_secs_f64());
            mat::take_ds_traffic(); // discard warm-up and prefill
            let before = disk_read();
            let t = Instant::now();
            let k = engine::greedy(&mut m, &tok, logits, tg)?;
            d.push(k as f64 / t.elapsed().as_secs_f64());
            read = read.zip(before).zip(disk_read()).map(|((acc, start), end)| acc + end.saturating_sub(start));
            traffic += mat::take_ds_traffic();
            count += k as u64;
        }
        let (prefill, decode_stat) = (Stat::of(&p), Stat::of(&d));
        println!("pp {n:6}: prefill {} tok/s | tg {tg}: decode {} tok/s", prefill.text(), decode_stat.text());
        let bytes_per_token = traffic.bytes.checked_div(count).unwrap_or(0) as usize;
        let bytes_per_token = m.expert_stats().map_or(bytes_per_token, |s| s.bytes_per_token);
        d.sort_by(f64::total_cmp);
        let decode_median = d.get(d.len() / 2).copied().unwrap_or_default();
        if m.expert_stats().is_some() && bytes_per_token > 0 {
            say!("expert traffic: {:.1} MB/token -> {:.1} GB/s at {decode_median:.1} tok/s", bytes_per_token as f64 / 1048576.0, bytes_per_token as f64 * decode_median / 1e9);
        }
        let io = read.and_then(|v| v.checked_div(count));
        if traffic.bytes > 0 {
            let per = |bytes: u64| bytes as f64 / count as f64 / 1048576.0;
            say!("routed experts: {count} decode steps, {:.1} MiB/step, {:.1} on CPU, {:.1} uploaded, {:.1}% matrix hits",
                per(traffic.bytes), per(traffic.cpu_bytes), per(traffic.upload_bytes),
                100.0 * traffic.hits as f64 / (traffic.hits + traffic.misses).max(1) as f64);
            if let Some(io) = io {
                say!("decode I/O: {:.1} MiB/step from disk, {} fully resident host matrices, {} partially or fully cold",
                    io as f64 / 1048576.0, traffic.ram_hits, traffic.cold);
            }
        }
        details.push(serde_json::json!({
            "steps": count, "gpu_hits": traffic.hits, "ram_hits": traffic.ram_hits, "cold": traffic.cold,
            "unmeasured": traffic.misses.saturating_sub(traffic.ram_hits + traffic.cold),
            "cpu_bytes_per_token": traffic.cpu_bytes.checked_div(count),
            "upload_bytes_per_token": traffic.upload_bytes.checked_div(count),
            "process_disk_bytes_per_token": io,
        }));
        total += traffic;
        steps += count;
        results.push(BenchResult { pp: n, prefill, decode: decode_stat, bytes_per_token, decode_median });
    }
    if let Some((kind, proposed, accepted)) = m.drafts() && proposed > 0 {
        say!("{kind} drafts accepted {accepted}/{proposed} ({:.1}%)", 100.0 * accepted as f64 / proposed as f64);
    }
    // A layer whose experts are one slab on a card makes no expert-cache lookups, so its tensors count as resident here;
    // the hit rate is that of the cache alone.
    let expert = m.expert_stats().filter(|s| s.cached).or_else(|| m.experts().and_then(|(layers, n_expert, slabs)| {
        let mut e = big_expert_stats(layers, n_expert)?;
        e.resident = (e.resident + 3 * slabs * n_expert).min(e.total);
        if total.bytes > 0 {
            (e.hits, e.misses, e.swaps) = (total.hits as usize, total.misses as usize, total.swaps as usize);
            (e.bytes_per_token, e.all_fast) = (total.bytes.checked_div(steps).unwrap_or(0) as usize, total.misses == 0);
        }
        Some(e)
    }));
    let (backend, ..) = m.device();
    let devices = if backend == "cpu" { vec![] } else { engine.device.clone() };
    let drafts = m.drafts().map_or((0, 0), |d| (d.1, d.2));
    let meta = BenchMeta {
        backend: &backend,
        backend_arg: engine.backend.as_deref(),
        device: &devices,
        model,
        ctx: engine.ctx,
        chunk: m.chunk(),
        kv: &engine.kv,
        mtp: if m.drafts().is_some() { engine.mtp() } else { 0 },
        tg,
        reps,
    };
    let traffic = total.bytes > 0;
    write_bench_json(json_out, &meta, &results, expert.as_ref(), |v| {
        v["drafts"] = json!({"made": drafts.0, "accepted": drafts.1});
        if backend == "cpu" { v["threads"] = json!(rayon::current_num_threads()); }
        if traffic && let Some(rows) = v["results"].as_array_mut() {
            for (row, reads) in rows.iter_mut().zip(details) { row["decode_traffic"] = reads; }
        }
    })
}

#[cfg(test)]
mod bench_tests {
    use super::{bench_record, round1, BenchMeta, BenchResult, Cli, ExpertStats, Stat};
    use clap::Parser;
    use serde_json::Value;
    use std::path::Path;

    #[test]
    fn the_cpu_backend_loads_the_cpu_model() {
        use super::{Cmd, Gguf};
        use rusting_strata::models::qwen::host::{Model, State};
        let Some(path) = std::env::var_os("STRATA_CPU_PARITY_MODEL") else { return };
        let g = Gguf::open(Path::new(&path)).unwrap();
        let Some(Cmd::Bench { engine, .. }) = Cli::parse_from(["rustingstrata", "bench", "--model", "fixture", "--backend", "cpu"]).cmd else { unreachable!() };
        let (got, want) = (engine.load_inference_model(&g, None).unwrap(), Model::load(&g, None, &[]).unwrap());
        assert_eq!(got.step(&mut State::new(&got.cfg), 42), want.step(&mut State::new(&want.cfg), 42));
    }

    fn meta() -> BenchMeta<'static> {
        BenchMeta {
            backend: "cpu",
            backend_arg: None,
            device: &[],
            model: Path::new("/mnt/models/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf"),
            ctx: 32896,
            chunk: 4096,
            kv: "f16",
            mtp: 0,
            tg: 128,
            reps: 3,
        }
    }

    fn result(pp: usize, prefill: Stat, decode: Stat) -> BenchResult {
        BenchResult { pp, prefill, decode, bytes_per_token: 0, decode_median: decode.mean }
    }

    fn parsed(record: &Value) -> Value {
        // One compact object plus a newline is what reaches the file: it must parse back unchanged.
        let mut line = serde_json::to_string(record).unwrap();
        line.push('\n');
        assert!(line.ends_with("}\n") && line.matches('\n').count() == 1);
        serde_json::from_slice::<Value>(line.as_bytes()).unwrap()
    }

    #[test]
    fn bench_record_schema_and_one_result_per_pp_in_order() {
        let st = |x: f64| Stat { mean: round1(x), min: round1(x), max: round1(x) };
        let results = [result(512, st(2135.7), st(129.5)), result(4096, st(1900.0), st(120.0)), result(32768, st(1500.0), st(80.0))];
        let v = parsed(&bench_record(&meta(), &results, None, 1_762_617_600));
        assert_eq!(v["schema"], "strata.bench.v1");
        assert_eq!(v["unix_time"], 1_762_617_600u64);
        assert_eq!(v["backend"], "cpu");
        assert!(v.get("backend_arg").is_none());
        assert_eq!(v["device"], serde_json::json!([]));
        assert_eq!(v["model"]["name"], "Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf");
        assert_eq!(v["model"]["path"], "/mnt/models/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf");
        assert_eq!((v["ctx"].as_u64(), v["chunk"].as_u64(), v["mtp"].as_u64()), (Some(32896), Some(4096), Some(0)));
        assert_eq!((v["tg"].as_u64(), v["reps"].as_u64()), (Some(128), Some(3)));
        let rs = v["results"].as_array().unwrap();
        assert_eq!(rs.iter().map(|r| r["pp"].as_u64().unwrap()).collect::<Vec<_>>(), [512, 4096, 32768]);
        assert_eq!(rs[0]["prefill_tok_s"]["mean"], 2135.7);
    }

    #[test]
    fn bench_record_rates_match_the_text_rendering() {
        let raw_p = [2144.9, 2129.6, 2132.6];
        let raw_d = [128.9, 129.8, 129.8];
        let (p, d) = (Stat::of(&raw_p), Stat::of(&raw_d));
        let text = format!("pp {:6}: prefill {} tok/s | tg {}: decode {} tok/s", 512, p.text(), 32, d.text());
        let v = parsed(&bench_record(&meta(), &[result(512, p, d)], None, 0));
        for (key, stat) in [("prefill_tok_s", p), ("decode_tok_s", d)] {
            let o = &v["results"][0][key];
            assert_eq!(o["mean"], stat.mean);
            assert_eq!(o["min"], stat.min);
            assert_eq!(o["max"], stat.max);
            // The same decimal strings the text line carries.
            assert!(text.contains(&format!("{:.1}", o["mean"].as_f64().unwrap())));
        }
        assert_eq!(format!("{:.1}", p.mean), "2135.7");
        assert_eq!(format!("{:.1}", p.min), "2129.6");
        assert_eq!(format!("{:.1}", p.max), "2144.9");
        assert!(text.starts_with("pp    512: prefill 2135.7 (2129.6-2144.9) tok/s | tg 32: decode 129.5 (128.9-129.8) tok/s"));
    }

    #[test]
    fn bench_record_omits_expert_without_a_cache() {
        let v = parsed(&bench_record(&meta(), &[result(512, Stat { mean: 1.0, min: 1.0, max: 1.0 }, Stat { mean: 2.0, min: 2.0, max: 2.0 })], None, 0));
        assert!(v.get("expert").is_none());
        assert!(v["results"][0].get("expert").is_none());
    }

    #[test]
    fn bench_record_expert_object_uses_the_printed_numbers() {
        let stats = ExpertStats {
            hits: 1024, misses: 0, swaps: 3, resident: 10240, total: 10240,
            bytes_per_token: 329_006_694, cached: true, all_fast: true,
        };
        let mut r = result(512, Stat { mean: 2135.7, min: 2129.6, max: 2144.9 }, Stat { mean: 129.5, min: 128.9, max: 129.8 });
        r.bytes_per_token = 329_006_694;
        r.decode_median = 129.7;
        let mut m = meta();
        m.backend = "vulkan";
        m.backend_arg = Some("vulkan");
        m.device = &[0];
        let v = parsed(&bench_record(&m, &[r], Some(&stats), 0));
        assert_eq!(v["backend"], "vulkan");
        assert_eq!(v["backend_arg"], "vulkan");
        assert_eq!(v["device"], serde_json::json!([0]));
        let e = &v["expert"];
        assert_eq!(e["hit_rate_pct"], 100.0);
        assert_eq!((e["misses"].as_u64(), e["swaps"].as_u64()), (Some(0), Some(3)));
        assert_eq!((e["resident"].as_u64(), e["total"].as_u64()), (Some(10240), Some(10240)));
        assert_eq!(e["bytes_per_token"], 329_006_694u64);
        assert_eq!(e["mb_per_token"], 313.8);
        let pe = &v["results"][0]["expert"];
        assert_eq!(pe["bytes_per_token"], 329_006_694u64);
        assert_eq!(pe["mb_per_token"], 313.8);
        assert_eq!(pe["gb_per_s"], round1(329_006_694.0 * 129.7 / 1e9));
        assert_eq!(pe["at_decode_tok_s"], 129.7);
    }

    #[test]
    fn bench_record_rejects_json_out_dash() {
        let e = Cli::try_parse_from(["rustingstrata", "bench", "--model", "m.gguf", "--json-out", "-"]).err().unwrap();
        assert!(e.to_string().contains("stdout carries the text block"), "{e}");
        assert!(Cli::try_parse_from(["rustingstrata", "bench", "--model", "m.gguf", "--json-out", "/tmp/x.json"]).is_ok());
    }
}
