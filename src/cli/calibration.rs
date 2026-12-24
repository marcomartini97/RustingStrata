//! `calibrate`: search a machine's best settings by running `bench` with each candidate, and write what it found.
use super::*;

/// Flags of the other commands that `calibrate` hands to every measurement, so it tunes the run that is used later.
#[derive(clap::Args, Clone, Debug, Default)]
pub(crate) struct CalibSetup {
    /// Place the KV cache in host RAM for all layers or from block N on.
    #[arg(long, value_name = "all|N", value_parser = parse_kv_host)]
    pub(crate) kv_host: Option<String>,
    /// The GGUF with the n-gram table, or the shard that is in another folder, as `--ple` of the other commands.
    #[arg(long)]
    pub(crate) ple: Option<PathBuf>,
    /// CPU threads for expert work, as `--threads` of the other commands.
    #[arg(long)]
    pub(crate) threads: Option<usize>,
    /// As `--cache-ram` of the other commands, in MB.
    #[arg(long)]
    pub(crate) cache_ram: Option<usize>,
    /// As `--ram-margin` of the other commands, in MB.
    #[arg(long)]
    pub(crate) ram_margin: Option<usize>,
    /// As `--max-ram` of the other commands, in MB.
    #[arg(long)]
    pub(crate) max_ram: Option<usize>,
    /// As `--arena` of the other commands.
    #[arg(long, value_name = "on|off", hide_possible_values = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set)]
    pub(crate) arena: Option<bool>,
    /// As `--pin` of the other commands.
    #[arg(long)]
    pub(crate) pin: bool,
    /// As `--cpu-frac` of the other commands.
    #[arg(long, value_parser = parse_cpu_frac)]
    pub(crate) cpu_frac: Option<f64>,
    /// As `--host-share` of the other commands.
    #[arg(long, value_name = "N", value_parser = parse_host_share)]
    pub(crate) host_share: Option<i32>,
    /// As `--exl3-dense` of the other commands.
    #[arg(long, value_name = "native|q8_0", hide_possible_values = true, value_parser = ["native", "q8_0"])]
    pub(crate) exl3_dense: Option<String>,
}

impl CalibSetup {
    /// The flags as `bench` takes them. `--ple` is not here: `bench_sample_args` adds it.
    pub(crate) fn args(&self) -> Vec<String> {
        let mut a = vec![];
        let mut val = |flag: &str, v: Option<String>| if let Some(v) = v { a.extend([flag.to_string(), v]); };
        val("--kv-host", self.kv_host.clone());
        val("--threads", self.threads.map(|n| n.to_string()));
        val("--cache-ram", self.cache_ram.map(|n| n.to_string()));
        val("--ram-margin", self.ram_margin.map(|n| n.to_string()));
        val("--max-ram", self.max_ram.map(|n| n.to_string()));
        val("--cpu-frac", self.cpu_frac.map(|n| n.to_string()));
        val("--host-share", self.host_share.map(|n| n.to_string()));
        val("--exl3-dense", self.exl3_dense.clone());
        val("--arena", self.arena.map(|on| if on { "on" } else { "off" }.into()));
        for (flag, on) in [("--pin", self.pin)] {
            if on { a.push(flag.to_string()); }
        }
        a
    }
}

/// The `CalibSetup` flags matching this `Engine`, so web-triggered calibration measures the same run `serve` loads.
pub(crate) fn calib_setup(e: &Engine) -> CalibSetup {
    CalibSetup {
        kv_host: e.kv_host.clone(),
        ple: None, // `bench_sample_args` passes on the one in the settings
        threads: e.threads,
        cache_ram: (e.cache_ram != 4096).then_some(e.cache_ram),
        ram_margin: (e.ram_margin != 512).then_some(e.ram_margin),
        max_ram: (e.max_ram != 0).then_some(e.max_ram),
        arena: (!e.arena).then_some(false),
        pin: e.pin,
        cpu_frac: e.cpu_frac,
        host_share: (e.host_share != 0).then_some(e.host_share),
        exl3_dense: e.exl3_dense.clone(),
    }
}

/// Settings shared by the v2 calibration workflow and its `spec` subcommand.
#[derive(Clone, Debug)]
pub(crate) struct CalibSettings {
    pub(crate) model: PathBuf,
    pub(crate) backend: Option<String>,
    pub(crate) device: Vec<usize>,
    pub(crate) vram_margin: Vec<String>,
    pub(crate) kv: String,
    /// More flags for every measurement ([`CalibSetup::args`]).
    pub(crate) extra: Vec<String>,
    /// (flag, path): an MTP head or a draft model used for every measurement.
    pub(crate) aux: Option<(&'static str, PathBuf)>,
    pub(crate) ctx: usize,
    pub(crate) samples: usize,
    pub(crate) reps: usize,
    pub(crate) warmup: usize,
    pub(crate) pp: Vec<usize>,
    pub(crate) tg: usize,
    pub(crate) chunk_values: Vec<usize>,
    /// The default chunk failed its baseline (a small card cannot hold its prefill buffer, and a `--chunk` given on
    /// the command line is not halved the way the default is): the smaller chunks cannot tie it and are searched.
    pub(crate) small_chunks: bool,
    pub(crate) tasks: Vec<String>,
    pub(crate) seed: u64,
    pub(crate) dry_run: bool,
    pub(crate) timeout: u64,
    pub(crate) minutes: u64,
    pub(crate) out: Option<PathBuf>,
    /// Only used by the `spec` subcommand.
    pub(crate) spec_types: Vec<String>,
    pub(crate) draft_max: Vec<usize>,
    pub(crate) ngram_n: Vec<usize>,
    pub(crate) mtp_values: Vec<usize>,
    /// CPU-thread counts the pass after the main search measures (empty: no pass). See [`thread_candidates`].
    pub(crate) threads_values: Vec<usize>,
}

impl CalibSettings {
    pub(crate) fn new(model: PathBuf) -> Self {
        Self {
            model, backend: None, device: vec![0], vram_margin: vec![], kv: "f16".into(), extra: vec![],
            aux: None, ctx: 4096, samples: 24, reps: 2, warmup: 0, pp: vec![128, 512, 2048], tg: 64,
            chunk_values: vec![256, 512, 1024, 2048, 4096],
            small_chunks: false, tasks: vec!["prose".into()],
            seed: 1, dry_run: false, timeout: 0, minutes: 30, out: None,
            spec_types: vec![], draft_max: vec![], ngram_n: vec![], mtp_values: vec![], threads_values: vec![],
        }
    }
}

pub(crate) fn calib_work_dir() -> anyhow::Result<PathBuf> {
    let d = rusting_strata::experts::slots::cache_dir().join("calibrate");
    std::fs::create_dir_all(&d)?;
    Ok(d)
}

pub(crate) static CALIB_SEQ: AtomicUsize = AtomicUsize::new(0);

/// Built-in calibrate texts: real files long enough that 2048 prompt tokens do not repeat. A short paragraph
/// repeated to length made n-gram and MTP drafts hit almost every time, so speculative decode looked faster than in
/// real chats. `coding` is real code: it repeats punctuation and identifiers, which changes both n-gram acceptance
/// and the prefill cost.
pub(crate) const CALIB_PROSE: &str = concat!(include_str!("../../README.md"), include_str!("../../THANKS.md"));

pub(crate) const CALIB_CODE: &str = include_str!("../app/calibrate.rs");

/// Resolve a task label to a prompt file.
pub(crate) fn calib_prompt(task: &str, dir: &Path) -> anyhow::Result<Option<PathBuf>> {
    match task {
        "prose" | "coding" => {
            let p = dir.join(format!("task-{task}.txt"));
            std::fs::write(&p, if task == "prose" { CALIB_PROSE } else { CALIB_CODE })?;
            Ok(Some(p))
        }
        t if t.starts_with("user:") => {
            let p = PathBuf::from(&t[5..]);
            anyhow::ensure!(p.is_file(), "task prompt file {} does not exist", p.display());
            Ok(Some(p))
        }
        other => anyhow::bail!("unknown task {other:?} (expected prose, coding or user:PATH)"),
    }
}

pub(crate) struct BenchSample {
    pub(crate) measurements: Vec<Measurement>,
    pub(crate) backend: String,
}

pub(crate) struct CappedOutput {
    pub(crate) status: std::process::ExitStatus,
    pub(crate) stdout: String,
    pub(crate) stderr: String,
}

/// Run a child with a time limit. Output goes to files rather than pipes: polling a piped child without draining
/// it can deadlock once the pipe fills, and a bench failure prints a stack trace and a usage block.
pub(crate) fn run_capped(mut c: Command, secs: u64, dir: &Path, id: usize) -> anyhow::Result<CappedOutput> {
    let out = dir.join(format!("calib-{id}-out.txt"));
    let err = dir.join(format!("calib-{id}-err.txt"));
    c.stdout(Stdio::from(std::fs::File::create(&out)?)).stderr(Stdio::from(std::fs::File::create(&err)?));
    let mut child = c.spawn()?;
    if secs > 0 {
        let deadline = Instant::now() + Duration::from_secs(secs);
        loop {
            if child.try_wait()?.is_some() { break; }
            if Instant::now() >= deadline {
                let _ = child.kill();
                let _ = child.wait(); // reap the child before returning the error
                let _ = std::fs::remove_file(&out);
                let _ = std::fs::remove_file(&err);
                anyhow::bail!("sample timed out after {secs}s");
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }
    let status = child.wait()?;
    let stdout = std::fs::read_to_string(&out).unwrap_or_default();
    let stderr = std::fs::read_to_string(&err).unwrap_or_default();
    let _ = std::fs::remove_file(&out);
    let _ = std::fs::remove_file(&err);
    Ok(CappedOutput { status, stdout, stderr })
}

/// Draft counts are in the main engine's bench JSON; the arch-specific benchners print them. Accept both.
pub(crate) fn parse_drafts(v: &serde_json::Value, stdout: &str) -> (usize, usize) {
    let made = v["drafts"]["made"].as_u64();
    let accepted = v["drafts"]["accepted"].as_u64();
    if let (Some(a), Some(b)) = (made, accepted) { return (a as usize, b as usize); }
    if let Some(pos) = stdout.find("drafts accepted ") {
        let rest = &stdout[pos + "drafts accepted ".len()..];
        if let Some(tok) = rest.split_whitespace().next() {
            let mut it = tok.split('/');
            if let (Some(a), Some(b)) = (it.next(), it.next()) {
                if let (Ok(accepted), Ok(made)) = (a.parse::<usize>(), b.parse::<usize>()) {
                    return (made, accepted);
                }
            }
        }
    }
    (0, 0)
}

/// Build the `bench` child-process argument vector for one calibration measurement sample.
pub(crate) fn bench_sample_args(s: &CalibSettings, knobs: &Knobs, pps: &[usize], reps: usize, json: &Path, prompt: Option<&Path>) -> Vec<std::ffi::OsString> {
    let chunk = knobs.i("chunk").unwrap_or(4096);
    let short = knobs.i("short").unwrap_or(32);
    // In a spec sweep the mtp knob holds an index into --mtp; in the main search it is the value itself.
    let mtp = if s.mtp_values.is_empty() { knobs.i("mtp").unwrap_or(0) }
              else { s.mtp_values[knobs.i("mtp").unwrap_or(0).min(s.mtp_values.len() - 1)] };
    let mut args: Vec<std::ffi::OsString> = vec![
        "bench".into(),
        "--model".into(), s.model.as_os_str().to_os_string(),
        "--pp".into(), pps.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(",").into(),
        "--tg".into(), s.tg.to_string().into(),
        "--reps".into(), reps.to_string().into(),
        "--ctx".into(), s.ctx.to_string().into(),
        "--kv".into(), s.kv.clone().into(),
        "--chunk".into(), chunk.to_string().into(),
        "--mtp".into(), mtp.to_string().into(),
        "--short".into(), short.to_string().into(),
        "--device".into(), s.device.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",").into(),
        "--json-out".into(), json.as_os_str().to_os_string(),
        "--calibration-run".into(),
    ];
    args.extend(s.extra.iter().map(std::ffi::OsString::from));
    if let Some(b) = &s.backend { args.extend(["--backend".into(), b.clone().into()]); }
    if let Some(t) = knobs.i("threads").filter(|&t| t > 0) { args.extend(["--threads".into(), t.to_string().into()]); }
    if let Some(p) = &settings::get().ple { args.extend(["--ple".into(), p.as_os_str().to_os_string()]); }
    if let Some((flag, p)) = &s.aux { args.extend([(*flag).into(), p.as_os_str().to_os_string()]); }
    if let Some(p) = prompt { args.extend(["--prompt-file".into(), p.as_os_str().to_os_string()]); }
    if !s.vram_margin.is_empty() { args.extend(["--vram-margin".into(), s.vram_margin.join(",").into()]); }
    if !s.spec_types.is_empty() {
        let ti = knobs.i("spec_type").unwrap_or(0).min(s.spec_types.len() - 1);
        let di = knobs.i("draft_max").unwrap_or(0).min(s.draft_max.len() - 1);
        let ni = knobs.i("ngram_n").unwrap_or(0).min(s.ngram_n.len() - 1);
        args.extend([
            "--spec-type".into(), s.spec_types[ti].clone().into(),
            "--spec-draft-n-max".into(), s.draft_max[di].to_string().into(),
            "--spec-ngram-size-n".into(), s.ngram_n[ni].to_string().into(),
        ]);
    }
    args
}

/// Why a bench child failed, first line first: the sample line prints only that line, and the child's first line is
/// the device banner. Its own `error:` message when it printed one; otherwise how it ended (a kill by the system
/// prints nothing) and the last thing it said.
pub(crate) fn bench_failure(output: &str, status: &str) -> String {
    if let Some(i) = output.rfind("error: ") { return output[i + 7..].trim().to_string(); }
    format!("{status}, last output: {}", output.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("none"))
}

/// One measurement sample: run `bench` as a child process with the candidate knobs applied, then read its JSON.
/// Using the public bench command as the measurement channel is what makes calibration work with every architecture:
/// there is one code path that times a prompt and a decode, and calibration never duplicates it.
pub(crate) fn bench_sample(s: &CalibSettings, knobs: &Knobs, task: &str, pps: &[usize]) -> anyhow::Result<BenchSample> {
    let dir = calib_work_dir()?;
    let id = CALIB_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let json = dir.join(format!("bench-{}-{id}.json", std::process::id()));
    let prompt = calib_prompt(task, &dir)?;
    let exe = std::env::current_exe().context("finding this executable")?;
    let build = |reps: usize| {
        let mut c = Command::new(&exe);
        c.args(bench_sample_args(s, knobs, pps, reps, &json, prompt.as_deref()));
        c
    };
    let run = |reps, seq| -> anyhow::Result<CappedOutput> {
        let out = run_capped(build(reps), s.timeout, &dir, seq)?;
        if out.status.code() == Some(BENCH_GPU_LOST) {
            let _ = std::fs::remove_file(&json);
            let why = bench_failure(&format!("{}{}", out.stdout, out.stderr), &out.status.to_string());
            return Err(anyhow::Error::new(http::GpuLost).context(format!("calibration stopped after device loss: {why}")));
        }
        Ok(out)
    };
    if s.warmup > 0 { run(1, id)?; }
    let out = run(s.reps, id + 1)?;
    if !out.status.success() {
        let _ = std::fs::remove_file(&json);
        anyhow::bail!("bench failed: {}", bench_failure(&format!("{}{}", out.stdout, out.stderr), &out.status.to_string()));
    }
    let text = std::fs::read_to_string(&json).with_context(|| format!("reading {}", json.display()))?;
    let v: serde_json::Value = match serde_json::from_str(&text) {
        Ok(v) => v,
        Err(e) => { let _ = std::fs::remove_file(&json); return Err(e.into()); }
    };
    if v["schema"] != "strata.bench.v1" {
        let _ = std::fs::remove_file(&json);
        anyhow::bail!("bench wrote an unexpected schema");
    }
    let rows = v["results"].as_array().context("bench JSON has no results")?;
    let (made, accepted) = parse_drafts(&v, &out.stdout);
    let mut ms = Vec::with_capacity(pps.len());
    for &pp in pps {
        let r = rows.iter().find(|r| r["pp"].as_u64() == Some(pp as u64))
            .with_context(|| format!("bench JSON has no pp {pp}"))?;
        let rate = |key: &str| -> anyhow::Result<f64> {
            r[key]["mean"].as_f64().with_context(|| format!("bench JSON pp {pp} has no {key}.mean"))
        };
        ms.push(Measurement {
            prefill_tok_s: rate("prefill_tok_s")?,
            decode_tok_s: rate("decode_tok_s")?,
            drafts_offered: made,
            drafts_accepted: accepted,
        });
    }
    let _ = std::fs::remove_file(&json);
    Ok(BenchSample { measurements: ms, backend: v["backend"].as_str().unwrap_or("cuda").to_string() })
}

/// Group workloads by task, keeping their order, so one sample can benchmark several prompt depths of a corpus in a
/// single child process while different corpora use different `--prompt-file`s.
pub(crate) fn workload_groups(ws: &[Workload]) -> Vec<(String, Vec<(usize, Workload)>)> {
    let mut out: Vec<(String, Vec<(usize, Workload)>)> = Vec::new();
    for (i, w) in ws.iter().enumerate() {
        if let Some(g) = out.iter_mut().find(|g| g.0 == w.task) { g.1.push((i, w.clone())); }
        else { out.push((w.task.clone(), vec![(i, w.clone())])); }
    }
    out
}

pub(crate) fn measure_fn<'a>(s: &'a CalibSettings, backend: &'a RefCell<String>) -> impl FnMut(&Knobs, &[Workload]) -> anyhow::Result<Vec<Measurement>> + 'a {
    move |knobs, ws| {
        let mut out: Vec<(usize, Measurement)> = Vec::with_capacity(ws.len());
        for (task, group) in workload_groups(ws) {
            let pps: Vec<usize> = group.iter().map(|(_, w)| w.pp).collect();
            let sample = bench_sample(s, knobs, &task, &pps)?;
            if backend.borrow().is_empty() { *backend.borrow_mut() = sample.backend.clone(); }
            for ((i, _), m) in group.into_iter().zip(sample.measurements) { out.push((i, m)); }
        }
        // Restore the caller's workload order: the JSON report indexes both arrays by the same position.
        out.sort_by_key(|(i, _)| *i);
        Ok(out.into_iter().map(|(_, m)| m).collect())
    }
}

/// A failed baseline (typically OOM at the default chunk) must not abort the run: the search can still find a
/// working point. Returning no baseline makes `search` use its neutral fallback for scoring.
pub(crate) fn baseline_samples(r: anyhow::Result<Vec<Measurement>>) -> anyhow::Result<(Vec<Measurement>, Option<String>)> {
    match r {
        Ok(v) => Ok((v, None)),
        Err(e) if http::gpu_dead(&e) => Err(e),
        Err(e) => Ok((vec![], Some(format!("{e:#}").lines().next().unwrap_or("").to_string()))),
    }
}

/// The chunk a user gets without a calibration file. `None`: the engine prefills one token at a time and reads no
/// chunk at all, so there is no chunk to search and none to write.
pub(crate) fn arch_default_chunk(arch: &str) -> Option<usize> {
    if arch == "deepseek41" || arch == rusting_strata::models::nemochonk::ARCH { return None }  // they size it themselves
    if rusting_strata::models::inkling2::is_arch(arch) { return Some(256) }  // its GPU prefill clamps to 256
    Some(with_arch!(arch, A => <A as rusting_strata::engine::Arch>::CHUNK).unwrap_or(4096))
}

/// The chunk values to search for `arch`, and one line per value dropped or added with the reason; `None` when the
/// engine reads no chunk.
pub(crate) fn chunk_candidates(arch: &str, s: &CalibSettings) -> Option<(Vec<f64>, Vec<String>)> {
    let d = arch_default_chunk(arch)?;
    let p = s.pp.iter().max().copied().unwrap_or(0);
    let mut dropped: Vec<(String, Vec<usize>)> = Vec::new();
    let mut added: Vec<String> = Vec::new();
    let mut drop = |c: usize, reason: String| match dropped.iter_mut().find(|(r, _)| *r == reason) {
        Some((_, values)) => if !values.contains(&c) { values.push(c) },
        None => dropped.push((reason, vec![c])),
    };
    let mut chunks: Vec<usize> = Vec::new();
    for &c in &s.chunk_values {
        if chunks.contains(&c) {
            // A repeated value would measure the same point twice.
            continue;
        }
        if c > s.ctx {
            // A chunk larger than the context cannot be used: drop it instead of spending samples on guaranteed failures.
            drop(c, format!("larger than --ctx {}", s.ctx));
        } else if rusting_strata::models::inkling2::is_arch(arch) && c > 256 {
            // Inkling 2 clamps its GPU chunk to 256: larger values measure the same point under another label.
            drop(c, "Inkling 2 clamps its GPU chunk to 256".to_string());
        } else {
            chunks.push(c);
        }
    }
    // The engine's own default must be in the space; otherwise the baseline would be a point nobody searches.
    if d <= s.ctx && !chunks.contains(&d) {
        chunks.push(d);
        added.push(format!("chunk {d} added: the engine default is the baseline"));
    }
    if d <= s.ctx {
        // A chunk splits only the prompts longer than it: below the default it is searched only when a workload is at
        // least the default long, above it only when one is longer. Otherwise it ties the default on every workload
        // and wins on decode noise, then slows the long prompts nobody measured (#143: 1024 won on pp512 alone).
        chunks.retain(|&c| {
            if c == d || c < d && s.small_chunks || p >= d && (c < d || p > d) { return true; }
            if c < d {
                drop(c, format!("no --pp is {d} or longer, so each ties the default {d} on every prompt"));
            } else {
                drop(c, format!("no --pp is longer than {d}, so each ties the default {d} on every prompt"));
            }
            false
        });
    }
    if chunks.is_empty() {
        let v = s.ctx.min(d);
        chunks.push(v);
        added.push(format!("chunk {v} added: no given value is left to search"));
    }
    chunks.sort_unstable();
    let mut notes: Vec<String> = dropped.into_iter()
        .map(|(reason, values)| format!("chunk {} dropped: {reason}", values.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(",")))
        .collect();
    notes.extend(added);
    Some((chunks.into_iter().map(|c| c as f64).collect(), notes))
}

/// The CPU-thread counts worth measuring for the expert pool on a machine with `cores` physical cores, ascending; the
/// largest is the engine's own default. The pool spins while it waits for a layer's request, so each core it takes is
/// one the CUDA driver and the serving thread cannot use: on a 6-core machine with experts on the CPU, 3 to 5 threads
/// beat all 6 on decode. Fewer than 3 cores leave nothing to compare.
pub(crate) fn thread_candidates(cores: Option<usize>) -> Vec<usize> {
    let Some(p) = cores.filter(|&p| p >= 3) else { return vec![] };
    let mut v = vec![p, p - 1, p - 2, (p * 3).div_ceil(4), p.div_ceil(2)];
    v.retain(|&n| (2..=p).contains(&n));
    v.sort_unstable();
    v.dedup();
    v
}

/// The thread counts `calibrate` searches: none when the user pinned `--threads` (however it was spelled), else
/// [`thread_candidates`]. A pinned value goes to every measurement through `CalibSetup::args`; there is nothing to search.
pub(crate) fn threads_to_search(pinned: Option<usize>, cores: Option<usize>) -> Vec<usize> {
    if pinned.is_some() { vec![] } else { thread_candidates(cores) }
}

/// The `threads` of a calibration file: this run's winner, or none. A value an earlier run wrote must not outlive a
/// run that did not search it (pinned `--threads`, fewer than 3 cores, another engine): later runs would read it as
/// measured.
pub(crate) fn set_calibrated_threads(v: &mut serde_json::Value, knobs: &Knobs) {
    match knobs.i("threads") {
        Some(t) => v["threads"] = json!(t),
        None => { if let Some(o) = v.as_object_mut() { o.remove("threads"); } }
    }
}

/// The thread count the pass after the search picks: the best candidate other than `all` (every physical core, the
/// engine's own default), when its score beats that of `all` by [`calibrate::MIN_GAIN`]. Else none: all cores stay.
pub(crate) fn pick_threads(scores: &[(usize, f64)], all: usize) -> Option<usize> {
    let base = scores.iter().find(|(t, _)| *t == all).map(|(_, v)| *v).filter(|v| *v > 0.0)?;
    let (t, v) = scores.iter().filter(|(t, _)| *t != all).copied().max_by(|a, b| a.1.total_cmp(&b.1))?;
    (v > base * calibrate::MIN_GAIN).then_some(t)
}

/// The pass after the search: the winner's chunk, MTP count and short threshold held, each thread candidate is
/// measured once on the same workloads (all cores too, in the same conditions as the others). Not part of the search:
/// there the winner is taken as a whole combination, so a thread count riding on a chunk or MTP win would be noise,
/// and the extra knob would take samples from the three that matter. `candidates` ascend, the last is all cores.
pub(crate) fn thread_pass<F>(candidates: &[usize], winner: &Knobs, workloads: &[Workload], baseline: &[Measurement], measure: &mut F) -> anyhow::Result<Option<usize>>
where F: FnMut(&Knobs, &[Workload]) -> anyhow::Result<Vec<Measurement>> {
    let Some(&all) = candidates.last().filter(|_| candidates.len() > 1) else { return Ok(None) };
    let fallback = baseline.iter().find(|m| m.valid()).cloned().unwrap_or(Measurement { prefill_tok_s: 1.0, decode_tok_s: 1.0, ..Default::default() });
    let mut bases = baseline.to_vec();
    while bases.len() < workloads.len() { bases.push(fallback.clone()); }
    say!("threads: measuring {} with the winner's chunk, mtp and short", candidates.iter().rev().map(|t| t.to_string()).collect::<Vec<_>>().join(", "));
    let mut scores = Vec::new();
    for &t in candidates.iter().rev() {  // all cores first
        let mut k = winner.clone();
        k.set("threads", t as f64);
        let ms = match measure(&k, workloads) {
            Ok(ms) if ms.iter().any(|m| m.valid()) => ms,
            Err(e) if http::gpu_dead(&e) => return Err(e),
            _ => { say!("threads {t}: no valid measurement"); continue }
        };
        let score = calibrate::aggregate_score(&ms, &bases, &Objective::balanced());
        say!("threads {t}: score {score:.3}");
        scores.push((t, score));
    }
    let picked = pick_threads(&scores, all);
    match picked {
        Some(t) => say!("threads: {t} beats all {all} cores by more than {:.0}%, writing it", (calibrate::MIN_GAIN - 1.0) * 100.0),
        None => say!("threads: no count beats all {all} cores by {:.0}%, leaving it unset", (calibrate::MIN_GAIN - 1.0) * 100.0),
    }
    Ok(picked)
}

/// The search space. Context and KV format are deliberately absent: they are memory choices the user makes, not
/// speed knobs to be silently changed by a calibration. The other models search their chunk (when supported); main-engine models also search MTP drafts and the short-prompt
/// threshold. The CPU's share of the experts finds its value by itself while the model runs.
pub(crate) fn build_space(arch: &str, s: &CalibSettings, has_mtp: bool) -> Vec<KnobSpec> {
    let own = !rusting_strata::models::qwen::runs(arch);
    let mut space = Vec::new();
    if let Some((chunks, _)) = chunk_candidates(arch, s) { space.push(KnobSpec::new("chunk", chunks, false)); }
    if !own {
        let mtp: Vec<f64> = if has_mtp { vec![0.0, 1.0, 2.0, 4.0] } else { vec![0.0] };
        // `short` skips chunked prefill for prompts shorter than the threshold. The old 16/32/64/128 candidates
        // never crossed a workload depth (128/512/2048), so every candidate measured the same timings. One
        // threshold just above each --pp depth flips exactly that depth into the short path; 32 is the default.
        // Depths past 4096 are left out: a 16K prompt on the short path runs token by token for minutes, and its
        // samples used up the time budget without ever winning (issue #168).
        let mut short: Vec<f64> = vec![32.0];
        short.extend(s.pp.iter().filter(|&&pp| pp <= 4096).map(|&pp| pp.saturating_add(1) as f64));
        short.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        short.dedup();
        debug_assert!(short.contains(&32.0));
        space.push(KnobSpec::new("mtp", mtp, false));
        space.push(KnobSpec::new("short", short, false));
    }
    space
}

/// Whether trial `t`'s MTP depth is backed by its measurement. Drafts only speed decode, so a depth must beat the
/// decode of every measured lower depth (0 included: the baseline) by `calibrate::MIN_GAIN`. Otherwise prefill
/// noise or a near tie picks a depth whose drafts do not pay for themselves (mtp 2 almost won with decode 9.7 tok/s
/// against 12.2 without drafts, on a higher prefill reading).
pub(crate) fn mtp_supported(t: &calibrate::Trial, trials: &[calibrate::Trial]) -> bool {
    let depth = |t: &calibrate::Trial| t.knobs.i("mtp").unwrap_or(0);
    let decode = |t: &calibrate::Trial| {
        let v: Vec<f64> = t.measurements.iter().filter(|m| m.valid()).map(|m| m.decode_tok_s).collect();
        (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64)
    };
    let d = depth(t);
    if d == 0 { return true; }
    let Some(own) = decode(t) else { return false };
    trials.iter().filter(|u| u.error.is_none() && u.workloads == t.workloads && depth(u) < d)
        .filter_map(decode).all(|lower| own >= calibrate::MIN_GAIN * lower)
}

/// The best full-matrix trial whose MTP depth its measurement backs; the search's own best when it is backed.
pub(crate) fn backed_best(result: &calibrate::SearchResult) -> Option<calibrate::Trial> {
    if mtp_supported(&result.best, &result.trials) { return None; }
    result.trials.iter().filter(|t| t.error.is_none() && t.workloads == result.best.workloads && mtp_supported(t, &result.trials))
        .max_by(|a, b| a.score.total_cmp(&b.score)).cloned()
}

/// A prompt plus its reply must fit the context the measurement will run at; the old calibrate checked this and the
/// diagnostic is much more useful than a run of failed samples ending in "no successful measurement".
pub(crate) fn check_workload_ctx(s: &CalibSettings) -> anyhow::Result<()> {
    for &pp in &s.pp {
        anyhow::ensure!(pp + s.tg <= s.ctx, "--pp {pp} + --tg {} exceeds --ctx {}; raise --ctx or shorten the workload", s.tg, s.ctx);
    }
    Ok(())
}

/// The baseline must be what a user runs today without a calibration file: the engine's own chunk (4096 for the
/// main engine, 256/512/1024 for Gemma 4/GLM/Hy4 and Kolibri, 256 for Inkling 2, none for DeepSeek), short 32, the physical
/// core count (left to the engine's own default), and no drafts. Not the first point of the search space.
pub(crate) fn baseline_knobs(space: &[KnobSpec], arch: &str) -> Knobs {
    let mut k = Knobs::default();
    let default_chunk = arch_default_chunk(arch).unwrap_or(4096) as f64;
    for s in space {
        let v = match s.name.as_str() {
            "chunk" => default_chunk,
            "short" => 32.0,
            "mtp" => 0.0,
            _ => s.values.first().copied().unwrap_or(0.0),
        };
        k.set(&s.name, if s.values.contains(&v) { v } else { s.values[0] });
    }
    k
}

/// The backend a run will look up: the one the bench child really opened, not the `--backend` request. Without a
/// request CUDA falls back to Vulkan on some machines; writing under "cuda" would make every run miss the file.
/// The request is only a fallback when nothing was measured.
pub(crate) fn calib_backend_name(s: &CalibSettings, measured: &RefCell<String>) -> String {
    let real = measured.borrow().clone();
    if real.is_empty() { s.backend.clone().unwrap_or_else(|| "cuda".into()) } else { real }
}

/// The physical device the search measured on, for the v1 `gpu` compatibility check.
pub(crate) fn calib_gpu_name(s: &CalibSettings, backend_name: &str) -> String {
    s.device.first().and_then(|&d| backend::open(Some(backend_name), d).ok())
        .map(|b| b.device().to_string()).unwrap_or_default()
}

pub(crate) fn write_report(s: &CalibSettings, result: &calibrate::SearchResult) -> anyhow::Result<()> {
    if let Some(out) = &s.out {
        std::fs::create_dir_all(out)?;
        let stem = s.model.file_stem().and_then(|x| x.to_str()).unwrap_or("model");
        let report = out.join(format!("strata-{stem}-calib-report.json"));
        std::fs::write(&report, serde_json::to_string_pretty(result)?)?;
        say!("full benchmark report: {}", report.display());
    }
    Ok(())
}

/// The v2 search does not measure a layer split, so a stale v1 `split` must not survive into the file it rewrites.
pub(crate) fn drop_split(v: &mut serde_json::Value) {
    if let Some(o) = v.as_object_mut() { o.remove("split"); }
}

/// An engine with no tunable knobs (DeepSeek reads no chunk) still gets a file: later runs stop warning and a later
/// `calibrate spec` has somewhere to put its result. Only identity and measured rates are recorded; a stale chunk
/// left by an older file of this name must not survive.
pub(crate) fn write_knobless_calibration(s: &CalibSettings, baseline: &[Measurement], workloads: &[Workload], arch: &str,
                              backend: &str, gpu: &str) -> anyhow::Result<PathBuf> {
    let path = calibration_path(&s.model, backend, &s.device);
    std::fs::create_dir_all(path.parent().unwrap())?;
    let mut v: serde_json::Value = std::fs::read(&path).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
    drop_split(&mut v);
    let first = baseline.iter().find(|m| m.valid()).cloned().unwrap_or_default();
    v["schema"] = json!(2);
    v["arch"] = json!(arch);
    v["gpu"] = json!(gpu);
    if s.device.len() > 1 { v["devices"] = json!(s.device); }  // `gpu` names the first one only (#209)
    v["bytes"] = json!(std::fs::metadata(&s.model)?.len());
    v["measured"] = json!({
        "prefill_tok_s": round1(first.prefill_tok_s),
        "decode_tok_s": round1(first.decode_tok_s),
    });
    v["workloads"] = serde_json::to_value(workloads)?;
    if let Some(o) = v.as_object_mut() { for k in ["chunk", "mtp", "short", "threads", "cpu_frac", "best", "search"] { o.remove(k); } }
    std::fs::write(&path, serde_json::to_string_pretty(&v)?)?;
    Ok(path)
}

pub(crate) fn set_calibrated_int(v: &mut serde_json::Value, knobs: &Knobs, key: &str) {
    match knobs.i(key) {
        Some(n) => v[key] = json!(n),
        None => { if let Some(o) = v.as_object_mut() { o.remove(key); } }
    }
}

pub(crate) fn write_calibration(s: &CalibSettings, result: &calibrate::SearchResult, workloads: &[Workload], arch: &str, backend: &str, gpu: &str) -> anyhow::Result<PathBuf> {
    let path = calibration_path(&s.model, backend, &s.device);
    std::fs::create_dir_all(path.parent().unwrap())?;
    let mut v: serde_json::Value = std::fs::read(&path).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
    drop_split(&mut v);
    let best = &result.best;
    let first = best.measurements.first().cloned().unwrap_or_default();
    v["schema"] = json!(2);
    v["arch"] = json!(arch);
    for k in ["chunk", "mtp", "short"] { set_calibrated_int(&mut v, &best.knobs, k); }
    set_calibrated_threads(&mut v, &best.knobs);  // read back by `serve`/`bench` as the default for --threads
    v["ctx"] = json!(s.ctx); // the context the measurement ran at; never a recommendation to apply later
    v["gpu"] = json!(gpu);
    if s.device.len() > 1 { v["devices"] = json!(s.device); }  // `gpu` names the first one only (#209)
    v["bytes"] = json!(std::fs::metadata(&s.model)?.len());
    v["measured"] = json!({
        "prefill_tok_s": round1(first.prefill_tok_s),
        "decode_tok_s": round1(first.decode_tok_s),
    });
    v["best"] = serde_json::to_value(&best.knobs)?;
    v["search"] = json!({
        "samples_used": result.samples_used,
        "score": round1(result.best.score * 1000.0) / 1000.0,
        "stop_reason": result.stop_reason,
        "elapsed_ms": result.elapsed_ms,
        "seed": result.seed,
    });
    v["workloads"] = serde_json::to_value(workloads)?;
    if let Some(a) = &s.aux { if let Some(name) = a.1.file_name() { v["aux"] = name.to_string_lossy().into(); } }
    std::fs::write(&path, serde_json::to_string_pretty(&v)?)?;
    write_report(s, result)?;
    Ok(path)
}

/// Pure merge used by a spec sweep: it must not replace the engine knobs measured by a previous run.
pub(crate) fn merge_spec_calibration(mut old: serde_json::Value, spec: &serde_json::Value, arch: &str, gpu: &str, bytes: u64) -> serde_json::Value {
    old["schema"] = json!(2);
    old["arch"] = json!(arch);
    old["gpu"] = json!(gpu);
    old["bytes"] = json!(bytes);
    old["spec"] = spec.clone();
    old
}

/// A spec sweep only adds its `spec` section: it must not replace the engine knobs measured by a previous run.
pub(crate) fn write_spec_calibration(s: &CalibSettings, result: &calibrate::SearchResult, arch: &str, backend: &str, gpu: &str, spec: &serde_json::Value) -> anyhow::Result<PathBuf> {
    let path = calibration_path(&s.model, backend, &s.device);
    std::fs::create_dir_all(path.parent().unwrap())?;
    let old: serde_json::Value = std::fs::read(&path).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
    let mut v = merge_spec_calibration(old, spec, arch, gpu, std::fs::metadata(&s.model)?.len());
    v["spec_search"] = json!({"samples_used": result.samples_used,
                              "score": round1(result.best.score * 1000.0) / 1000.0,
                              "stop_reason": result.stop_reason, "seed": result.seed});
    std::fs::write(&path, serde_json::to_string_pretty(&v)?)?;
    write_report(s, result)?;
    Ok(path)
}

/// The universal calibration workflow. Every supported architecture goes through here; the measurement is delegated
/// to `bench`, so there is no arch-specific timing code to keep in sync.
pub(crate) fn calibration_rates(samples: &[Measurement]) -> (Option<f64>, Option<f64>, Option<(usize, usize)>) {
    let valid: Vec<_> = samples.iter().filter(|m| m.valid()).collect();
    if valid.is_empty() { return (None, None, None); }
    let count = valid.len() as f64;
    let (prefill, decode, offered, accepted) = valid.iter().fold((0.0, 0.0, 0usize, 0usize), |a, m| {
        (a.0 + m.prefill_tok_s, a.1 + m.decode_tok_s, a.2 + m.drafts_offered, a.3 + m.drafts_accepted)
    });
    (Some(prefill / count), Some(decode / count), (offered > 0).then_some((offered, accepted)))
}

pub(crate) fn format_knob_value(v: f64) -> String {
    if v.fract() == 0.0 {
        format!("{v:.0}")
    } else {
        format!("{v:.2}")
    }
}

pub(crate) fn calibrate_v2(s: &CalibSettings) -> anyhow::Result<()> {
    backend::check_devices(s.backend.as_deref(), &s.device)?;  // before the GGUF is read: a bad --device fails here
    check_workload_ctx(s)?;
    let g = Gguf::open(&s.model)?;
    let arch = g.get("general.architecture").ok().and_then(|v| v.as_str()).unwrap_or("unknown").to_string();
    // The head file next to a model without one is measured too, as `--mtp-model`, the way later runs find it.
    let with_head;
    let s = match (s.aux.is_none() && !model_has_mtp(&g, false)).then(|| find_mtp_head(&s.model, &g)).flatten() {
        Some(p) => { say!("MTP head: {}", p.display()); with_head = CalibSettings { aux: Some(("--mtp-model", p)), ..s.clone() }; &with_head }
        None => s,
    };
    let has_mtp = model_has_mtp(&g, s.aux.is_some());
    let mut space = build_space(&arch, s, has_mtp);
    let tasks: Vec<String> = if s.tasks.is_empty() { vec!["prose".into()] } else { s.tasks.clone() };
    let workloads: Vec<Workload> = tasks.iter().flat_map(|task| {
        s.pp.iter().map(move |&pp| Workload::new(pp, s.tg, task))
    }).collect();
    say!("calibrate {arch}: {} workloads, {}-sample budget, scoring prefill and decode equally", workloads.len(), s.samples);
    // Each sample is a `bench` run of its own on every device given; this process opens only the first, for its name.
    if s.device.len() > 1 { say!("  devices {}", s.device.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",")); }
    for w in &workloads { say!("  {}", w.label()); }
    say!("knobs: {}", space.iter().map(|k| format!("{}=[{}]", k.name, k.values.iter().map(|v| format_knob_value(*v)).collect::<Vec<_>>().join(","))).collect::<Vec<_>>().join("  "));
    if let Some((_, notes)) = chunk_candidates(&arch, s) { for n in notes { say!("  {n}"); } }
    say!("baseline (current defaults): {}", baseline_knobs(&space, &arch).label());
    if s.dry_run { say!("dry run: no measurements taken"); return Ok(()); }

    let _calibration_live = term::calibration_start(s.samples + 1);
    term::calibration_sample_start("baseline");

    let backend = RefCell::new(String::new());
    let mut measure = measure_fn(s, &backend);
    let base_knobs = baseline_knobs(&space, &arch);
    say!("baseline (current defaults): {}", base_knobs.label());
    let t0 = std::time::Instant::now();
    let (baseline, failed) = baseline_samples(measure(&base_knobs, &workloads))?;
    let (prefill_rate, decode_rate, draft_rates) = calibration_rates(&baseline);
    term::calibration_sample_done("baseline", prefill_rate, decode_rate, draft_rates);
    if let Some((p, d)) = prefill_rate.zip(decode_rate) {
        let draft = draft_rates.map_or_else(String::new, |(n, a)| format!(" · draft {:.1}%", a as f64 * 100.0 / n as f64));
        say!("baseline sample rates: prefill {p:.0} tok/s · decode {d:.1} tok/s{draft}");
    }
    let each = t0.elapsed().as_secs_f64();
    let limit = if s.minutes > 0 { format!(", stopping after {} min (--minutes)", s.minutes) } else { String::new() };
    say!("baseline took {each:.0} s; up to {} more samples of about that, {:.0} min{limit}", s.samples, each * s.samples as f64 / 60.0);
    if let Some(e) = &failed {
        say!("warning: baseline failed: {e}");
        let wider = build_space(&arch, &CalibSettings { small_chunks: true, ..s.clone() }, has_mtp);
        if wider.first().map(|k| &k.values) != space.first().map(|k| &k.values) {
            say!("the default chunk did not run, so the smaller chunks are searched too");
            space = wider;
        }
    }
    let backend_name = calib_backend_name(s, &backend);
    let gpu = calib_gpu_name(s, &backend_name);
    if space.is_empty() {
        let path = write_knobless_calibration(s, &baseline, &workloads, &arch, &backend_name, &gpu)?;
        say!("{arch}: this engine has no tunable chunk, MTP count, short threshold or CPU/GPU split; nothing to tune");
        say!("written to {}", path.display());
        return Ok(());
    }
    let cfg = SearchConfig { samples: s.samples, coarse: (s.samples / 3).min(8), starts: 3, patience: 2, seed: s.seed,
                             deadline: (s.minutes > 0).then(|| std::time::Instant::now() + std::time::Duration::from_secs(s.minutes * 60)) };
    let mut result = calibrate::search(&space, &workloads, &cfg, &Objective::balanced(), &base_knobs, baseline, &mut measure)?;
    anyhow::ensure!(result.best.error.is_none(), "no successful measurement; calibration not written");
    if let Some(b) = backed_best(&result) {
        say!("{}: its decode does not beat fewer drafts, taking {} instead", result.best.knobs.label(), b.knobs.label());
        result.best = b;
    }
    // The baseline competes at score calibrate::MIN_GAIN, so this only happens when the baseline measurement itself failed. Never
    // write a setting that cannot be shown to beat the defaults.
    if result.best.score < 1.0 {
        say!("best score {:.3} is below today's defaults; keeping the defaults and not writing a calibration", result.best.score);
        return Ok(());
    }
    say!("best {}: score {:.3} vs baseline ({:.1} samples, {}, {:.1}s)", result.best.knobs.label(), result.best.score,
        result.samples_used, result.stop_reason, result.elapsed_ms as f64 / 1000.0);
    if rusting_strata::models::qwen::runs(arch.as_str()) {
        if let Some(t) = thread_pass(&s.threads_values, &result.best.knobs, &workloads, &result.baseline, &mut measure)? {
            result.best.knobs.set("threads", t as f64);
        }
    }
    let path = write_calibration(s, &result, &workloads, &arch, &backend_name, &gpu)?;
    println!("{}\nwritten to {}", serde_json::to_string_pretty(&serde_json::from_str::<serde_json::Value>(&std::fs::read_to_string(&path)?)?)?, path.display());
    // `--preset`: the tuned values go into it, where later runs read them as flags.
    if let Some((preset, _)) = PRESET.get() {
        let k = &result.best.knobs;
        let set: Vec<(&str, String)> = ["chunk", "mtp", "short", "threads"].into_iter().filter_map(|n| Some((n, k.i(n)?.to_string()))).collect();
        if !set.is_empty() {
            std::fs::write(preset, set_preset_keys(&std::fs::read_to_string(preset)?, &set))?;
            say!("written to {}: {}", preset.display(), set.iter().map(|(k, v)| format!("{k} = {v}")).collect::<Vec<_>>().join(", "));
        }
    }
    Ok(())
}

/// Every spec knob is stored as an index into the flag's value list: the search only sees small contiguous ranges
/// and `bench_sample` can index the list directly.
pub(crate) fn spec_space(s: &CalibSettings) -> Vec<KnobSpec> {
    vec![
        KnobSpec::new("spec_type", (0..s.spec_types.len()).map(|i| i as f64), false),
        KnobSpec::new("draft_max", (0..s.draft_max.len()).map(|i| i as f64), false),
        KnobSpec::new("ngram_n", (0..s.ngram_n.len()).map(|i| i as f64), false),
        KnobSpec::new("mtp", (0..s.mtp_values.len()).map(|i| i as f64), false),
    ]
}

/// The baseline can only be the current defaults if those defaults are in the candidate lists.
pub(crate) fn ensure_spec_defaults(s: &mut CalibSettings) {
    if !s.spec_types.iter().any(|t| t == "none") { s.spec_types.push("none".into()); }
    if !s.draft_max.contains(&16) { s.draft_max.push(16); }
    if !s.ngram_n.contains(&12) { s.ngram_n.push(12); }
    if !s.mtp_values.contains(&0) { s.mtp_values.push(0); }
}

/// The spec settings a user gets without a calibration file, expressed as indices into the --lists.
pub(crate) fn spec_baseline(s: &CalibSettings) -> Knobs {
    let mut k = Knobs::default();
    k.set("spec_type", s.spec_types.iter().position(|t| t == "none").unwrap_or(0) as f64);
    k.set("draft_max", s.draft_max.iter().position(|&n| n == 16).unwrap_or(0) as f64);
    k.set("ngram_n", s.ngram_n.iter().position(|&n| n == 12).unwrap_or(0) as f64);
    k.set("mtp", s.mtp_values.iter().position(|&n| n == 0).unwrap_or(0) as f64);
    k
}

/// The `spec` subcommand: one task-specific sweep of speculative settings, written under `spec` in the calibration
/// file. It uses the same budgeted search, with each task as its own workload so acceptance can differ by corpus.
pub(crate) fn calibrate_spec(s: &CalibSettings) -> anyhow::Result<()> {
    backend::check_devices(s.backend.as_deref(), &s.device)?;
    check_workload_ctx(s)?;
    let g = Gguf::open(&s.model)?;
    let arch = g.get("general.architecture").ok().and_then(|v| v.as_str()).unwrap_or("unknown").to_string();
    let space = spec_space(s);
    let workloads: Vec<Workload> = s.tasks.iter().map(|t| Workload::new(s.pp[0], s.tg, t)).collect();
    say!("spec sweep {arch}: {} tasks x {} types x {} drafts x {} n-grams x {} mtp", workloads.len(), s.spec_types.len(), s.draft_max.len(), s.ngram_n.len(), s.mtp_values.len());
    if s.dry_run { say!("dry run: no measurements taken"); return Ok(()); }
    let _calibration_live = term::calibration_start(s.samples + 1);
    term::calibration_sample_start("baseline");
    let backend = RefCell::new(String::new());
    let mut measure = measure_fn(s, &backend);
    let base = spec_baseline(s);
    let (baseline, failed) = baseline_samples(measure(&base, &workloads))?;
    let (prefill_rate, decode_rate, draft_rates) = calibration_rates(&baseline);
    term::calibration_sample_done("baseline", prefill_rate, decode_rate, draft_rates);
    if let Some((p, d)) = prefill_rate.zip(decode_rate) {
        let draft = draft_rates.map_or_else(String::new, |(n, a)| format!(" · draft {:.1}%", a as f64 * 100.0 / n as f64));
        say!("baseline sample rates: prefill {p:.0} tok/s · decode {d:.1} tok/s{draft}");
    }
    if let Some(e) = &failed { say!("warning: baseline failed: {e}"); }
    say!("baseline (current defaults): {}", base.label());
    let cfg = SearchConfig { samples: s.samples, coarse: (s.samples / 3).min(8), starts: 3, patience: 2, seed: s.seed,
                             deadline: (s.minutes > 0).then(|| std::time::Instant::now() + std::time::Duration::from_secs(s.minutes * 60)) };
    let result = calibrate::search(&space, &workloads, &cfg, &Objective::balanced(), &base, baseline, &mut measure)?;
    anyhow::ensure!(result.best.error.is_none(), "no successful spec measurement; calibration not written");
    if result.best.score < 1.0 {
        say!("best spec score {:.3} is below today's defaults; keeping the defaults and not writing a spec section", result.best.score);
        return Ok(());
    }
    let idx = |name: &str, len: usize| result.best.knobs.i(name).unwrap_or(0).min(len.saturating_sub(1));
    let mut spec = serde_json::Map::new();
    for (i, w) in workloads.iter().enumerate() {
        let m = result.best.measurements.get(i).cloned().unwrap_or_default();
        let share = if m.drafts_offered > 0 { round1(10000.0 * m.drafts_accepted as f64 / m.drafts_offered as f64) / 100.0 } else { 0.0 };
        spec.insert(w.task.clone(), json!({
            "spec_type": s.spec_types[idx("spec_type", s.spec_types.len())],
            "draft_max": s.draft_max[idx("draft_max", s.draft_max.len())],
            "ngram_n": s.ngram_n[idx("ngram_n", s.ngram_n.len())],
            "mtp": s.mtp_values[idx("mtp", s.mtp_values.len())],
            "decode_tok_s": round1(m.decode_tok_s),
            "acceptance_pct": share,
        }));
    }
    let backend_name = calib_backend_name(s, &backend);
    let path = write_spec_calibration(s, &result, &arch, &backend_name, &calib_gpu_name(s, &backend_name), &serde_json::Value::Object(spec))?;
    say!("spec sweep written to {}", path.display());
    Ok(())
}

/// Build the v2 calibration settings for the chat page's calibrate button from `serve`'s current `Engine`.
pub(crate) fn serve_calib_settings(model: &Path, engine: &Engine, margins_mb: &[usize]) -> CalibSettings {
    let mut s = CalibSettings::new(model.to_path_buf());
    s.aux = engine.calib_aux();
    s.ctx = engine.ctx;
    s.kv = engine.kv.clone();
    s.extra = calib_setup(&engine).args();
    s.backend = engine.backend.clone();
    s.device = engine.device.clone();
    s.vram_margin = margins_mb.iter().map(usize::to_string).collect();
    s.samples = 12;
    s.pp = vec![512];
    s
}

/// Calibrate triggered by the chat page's calibrate button, forwarding the server's active KV and setup options.
pub(crate) fn calibrate(model: &Path, engine: &Engine, margins_mb: &[usize]) -> anyhow::Result<()> {
    calibrate_v2(&serve_calib_settings(model, engine, margins_mb))
}

#[cfg(test)]
mod calibrate_cli_tests {
    use super::*;

    #[test]
    fn a_failing_baseline_does_not_abort_the_search_setup() {
        let (ms, ok) = baseline_samples(Ok(vec![Measurement { prefill_tok_s: 10.0, decode_tok_s: 5.0, ..Default::default() }])).unwrap();
        assert!(ok.is_none());
        assert_eq!(ms.len(), 1);
        let (ms, failed) = baseline_samples(Err::<Vec<Measurement>, _>(anyhow::anyhow!("out of memory\nmore"))).unwrap();
        assert_eq!(failed.as_deref(), Some("out of memory"));
        assert!(ms.is_empty());
    }

    #[test]
    fn lost_device_stops_baseline_and_thread_search() {
        let lost = || anyhow::Error::new(http::GpuLost).context("bench failed");
        assert!(baseline_samples(Err(lost())).is_err());
        let mut calls = 0;
        let result = thread_pass(&[2, 4], &Knobs::default(), &[], &[], &mut |_, _| {
            calls += 1;
            Err(lost())
        });
        assert!(result.is_err());
        assert_eq!(calls, 1);
    }

    #[test]
    fn a_failed_bench_reports_its_error_not_its_banner() {
        let out = "[23:37:48] cuda device 0: RTX, sm_86\n[23:37:49] error: out of memory\n";
        assert_eq!(bench_failure(out, "exit status: 1"), "out of memory");
        assert_eq!(bench_failure("[23:37:48] cuda device 0: RTX, sm_86\n\n", "signal: 9 (SIGKILL)"),
                   "signal: 9 (SIGKILL), last output: [23:37:48] cuda device 0: RTX, sm_86");
    }

    #[test]
    fn spec_defaults_are_added_when_the_lists_omit_them() {
        let mut s = CalibSettings::new(PathBuf::from("m.gguf"));
        s.spec_types = vec!["ngram-simple".into()];
        s.draft_max = vec![4, 8];
        s.ngram_n = vec![3, 6];
        s.mtp_values = vec![2, 0];
        ensure_spec_defaults(&mut s);
        assert!(s.spec_types.contains(&"none".to_string()));
        assert!(s.draft_max.contains(&16));
        assert!(s.ngram_n.contains(&12));
        let b = spec_baseline(&s);
        // The mtp knob is an index: index 1 is the value 0, not the value 1.
        assert_eq!(b.i("mtp"), Some(1));
        assert_eq!(s.mtp_values[b.i("mtp").unwrap()], 0);
    }

    #[test]
    fn the_calibration_file_is_named_like_the_reader_looks_for_it() {
        let mut s = CalibSettings::new(PathBuf::from("m.gguf"));
        let measured = RefCell::new(String::new());
        assert_eq!(calib_backend_name(&s, &measured), "cuda");
        // CUDA requested but Vulkan really opened: runs look for the Vulkan file, so that is where we write.
        *measured.borrow_mut() = "vulkan".into();
        assert_eq!(calib_backend_name(&s, &measured), "vulkan");
        s.backend = Some("cuda".into());
        assert_eq!(calib_backend_name(&s, &measured), "vulkan");
    }

    #[test]
    fn a_new_calibration_clears_the_stale_v1_split() {
        let mut v = serde_json::json!({"chunk": 4096, "split": {"devices": [0, 1], "layers": [12, 28]}, "gpu": "RTX"});
        drop_split(&mut v);
        assert!(v.get("split").is_none());
        assert_eq!(v["chunk"], 4096);
        assert_eq!(v["gpu"], "RTX");
    }

    #[test]
    fn workloads_must_fit_the_context_being_measured() {
        let mut s = CalibSettings::new(PathBuf::from("m.gguf"));
        s.ctx = 2048; s.pp = vec![128, 4096]; s.tg = 16;
        let e = check_workload_ctx(&s).unwrap_err();
        assert!(e.to_string().contains("exceeds --ctx 2048"), "{e}");
        s.pp = vec![128, 512];
        assert!(check_workload_ctx(&s).is_ok());
    }

    #[test]
    fn cli_parses_the_v2_calibration_flags() {
        let cli = Cli::try_parse_from([
            "rustingstrata", "calibrate", "--model", "m.gguf", "--samples", "7", "--reps", "2",
            "--pp", "128,512", "--tg", "16", "--chunk-values", "1024,2048",
            "--task", "user:prompts.txt", "--seed", "9", "--dry-run",
        ]).unwrap();
        match cli.cmd.unwrap() {
            Cmd::Calibrate { samples, reps, pp, tg, chunk_values, task, seed, dry_run, sub, .. } => {
                assert_eq!((samples, reps, tg, seed), (7, 2, 16, 9));
                assert_eq!(pp, vec![128, 512]);
                assert_eq!(chunk_values, Some(vec![1024, 2048]));
                assert_eq!(task, vec!["user:prompts.txt"]);
                assert!(dry_run);
                assert!(sub.is_none());
            }
            _other => panic!("wrong command"),
        }
        assert!(Cli::try_parse_from(["rustingstrata", "calibrate", "--model", "m.gguf", "--chunk-values", "1024,0"]).is_err(), "chunk 0 is the server's own chunk, not a size");
    }

    #[test]
    fn arena_is_on_by_default_and_the_last_value_wins() {
        for (flags, on) in [
            (vec![], true), (vec!["--arena", "on"], true), (vec!["--arena", "off"], false), (vec!["--arena=false"], false),
            (vec!["--arena", "off", "--arena", "on"], true),
        ] {
            let args = ["rustingstrata", "bench", "--model", "m.gguf"].into_iter().chain(flags.iter().copied());
            let Some(Cmd::Bench { engine, .. }) = Cli::try_parse_from(args).unwrap().cmd else { panic!("wrong command") };
            assert_eq!(engine.arena, on, "{flags:?}");
            assert_eq!(calib_setup(&engine).args(), if on { vec![] } else { vec!["--arena", "off"] });
        }
    }

    #[test]
    fn calibrate_takes_the_setup_flags_of_the_runs_and_hands_them_to_bench() {
        let cli = Cli::try_parse_from([
            "rustingstrata", "calibrate", "--model", "m.gguf", "--kv", "turbo4-3", "--ple", "t.gguf",
            "--threads", "6", "--cache-ram", "0", "--arena", "off", "--host-share", "4",
        ]).unwrap();
        let Some(Cmd::Calibrate { kv, setup, .. }) = cli.cmd else { panic!("wrong command") };
        assert_eq!(kv, "turbo4-3");
        assert_eq!(setup.ple, Some(PathBuf::from("t.gguf")));
        let args = setup.args();
        assert_eq!(args, ["--threads", "6", "--cache-ram", "0", "--host-share", "4", "--arena", "off"]);
        // `bench` must take every one of them, with the flags calibrate always passes.
        let bench = ["rustingstrata", "bench", "--model", "m.gguf", "--kv", "turbo4-3"].into_iter().chain(args.iter().map(String::as_str));
        assert!(matches!(Cli::try_parse_from(bench).unwrap().cmd, Some(Cmd::Bench { .. })));
        let spec = Cli::try_parse_from(["rustingstrata", "calibrate", "spec", "--model", "m.gguf", "--threads", "4", "--ple", "t.gguf"]).unwrap();
        let Some(Cmd::Calibrate { sub: Some(CalibrateSub::Spec { setup, .. }), .. }) = spec.cmd else { panic!("wrong command") };
        assert_eq!(setup.args(), ["--threads", "4"]);
    }

    #[test]
    fn serve_calibrate_forwards_kv_setup_and_aux_flag() {
        let cli = Cli::try_parse_from([
            "rustingstrata", "serve", "--model", "m.gguf", "--gpu",
            "--ctx", "32768", "--kv", "turbo4-3", "--kv-host", "3",
            "--threads", "6", "--cache-ram", "0", "--ram-margin", "1024", "--max-ram", "8192",
            "--cpu-frac", "0.5", "--host-share", "4", "--arena", "off", "--pin",
            "--backend", "vulkan", "--device", "1,0", "--split", "30,70", "--vram-margin", "0:512,1:256",
            "--mtp-model", "head.gguf",
        ]).unwrap();
        let Some(Cmd::Serve { engine, .. }) = cli.cmd else { panic!("wrong command") };
        let mb = vram_margins(&engine.vram_margin, &engine.device).unwrap();
        let s = serve_calib_settings(Path::new("m.gguf"), &engine, &mb);
        assert_eq!(s.ctx, 32768);
        assert_eq!(s.kv, "turbo4-3");
        assert_eq!(s.backend.as_deref(), Some("vulkan"));
        assert_eq!(s.device, vec![1, 0]);
        assert_eq!(s.vram_margin, vec!["256", "512"]);
        assert_eq!(s.aux, Some(("--mtp-model", PathBuf::from("head.gguf"))));
        assert_eq!(s.extra, [
            "--kv-host", "3", "--threads", "6", "--cache-ram", "0",
            "--ram-margin", "1024", "--max-ram", "8192", "--cpu-frac", "0.5", "--host-share", "4",
            "--arena", "off", "--pin",
        ]);

        // Every forwarded flag must round-trip cleanly through `bench_sample_args` into `Cmd::Bench`.
        let mut bench_args = vec![std::ffi::OsString::from("rustingstrata")];
        bench_args.extend(bench_sample_args(&s, &Knobs::default(), &s.pp, s.reps, Path::new("out.json"), None));
        let Some(Cmd::Bench { engine: bench, .. }) = Cli::try_parse_from(&bench_args).unwrap().cmd else { panic!("wrong command") };
        assert_eq!(bench.ctx, 32768);
        assert_eq!(bench.kv, "turbo4-3");
        assert_eq!(bench.kv_host.as_deref(), Some("3"));
        assert_eq!(bench.threads, Some(6));
        assert_eq!(bench.cache_ram, 0);
        assert_eq!(bench.ram_margin, 1024);
        assert_eq!(bench.max_ram, 8192);
        assert_eq!(bench.cpu_frac, Some(0.5));
        assert_eq!(bench.host_share, 4);
        assert!(!bench.arena && bench.pin);
        assert_eq!(bench.backend.as_deref(), Some("vulkan"));
        assert_eq!(bench.device, vec![1, 0]);
        // `calibrate` intentionally uses the free-VRAM split across `--device` and ignores `--split`.
        assert_eq!(bench.split, None);
        assert_eq!(bench.vram_margin, vec!["256", "512"]);
        assert_eq!(bench.mtp_model, Some(PathBuf::from("head.gguf")));
        assert_eq!(bench.draft_model, None);

        // Web load options replace `kv` and update `threads`/`cache_ram`.
        let updated = engine.with(&json!({"kv": "q4", "threads": 8, "cache_ram": 4096})).unwrap();
        let s2 = serve_calib_settings(Path::new("m.gguf"), &updated, &[256, 512]);
        assert_eq!(s2.kv, "q4");
        assert!(!s2.extra.iter().any(|a| a == "--cache-ram"));
        assert!(s2.extra.windows(2).any(|w| w == ["--threads", "8"]));

        // `--draft-model` maps to `--draft-model` (and takes precedence over `--mtp-model`), while defaults emit no extra flags.
        let cli_draft = Cli::try_parse_from([
            "rustingstrata", "serve", "--model", "m.gguf", "--gpu",
            "--mtp-model", "head.gguf", "--draft-model", "draft.gguf",
        ]).unwrap();
        let Some(Cmd::Serve { engine: e_draft, .. }) = cli_draft.cmd else { panic!("wrong command") };
        let s_draft = serve_calib_settings(Path::new("m.gguf"), &e_draft, &[512]);
        assert_eq!(s_draft.kv, "f16");
        assert_eq!(s_draft.aux, Some(("--draft-model", PathBuf::from("draft.gguf"))));
        assert!(s_draft.extra.is_empty());
    }

    #[test]
    fn bench_sample_args_maps_direct_and_indexed_knobs() {
        let parse = |args: Vec<std::ffi::OsString>| {
            let mut argv = vec![std::ffi::OsString::from("rustingstrata")];
            argv.extend(args);
            let Some(Cmd::Bench { engine, .. }) = Cli::try_parse_from(&argv).unwrap().cmd else { panic!("wrong command") };
            engine
        };

        // Main calibration: chunk, short, and mtp knobs are literal values (no --spec-* flags).
        let s = CalibSettings::new(PathBuf::from("m.gguf"));
        let mut main_knobs = Knobs::default();
        main_knobs.set("chunk", 1024.0);
        main_knobs.set("short", 513.0);
        main_knobs.set("mtp", 3.0);
        let main_args = bench_sample_args(&s, &main_knobs, &[512], 2, Path::new("out.json"), None);
        assert!(!main_args.iter().any(|a| a == "--spec-type"));
        let bench = parse(main_args);
        assert_eq!((bench.chunk, bench.short, bench.mtp), (Some(ChunkArg::Fixed(1024)), Some(513), Some(3)));
        assert_eq!("dynamic".parse::<ChunkArg>(), Ok(ChunkArg::Dynamic));
        assert_eq!("Dynamic".parse::<ChunkArg>(), Ok(ChunkArg::Dynamic));
        assert_eq!("2048".parse::<ChunkArg>(), Ok(ChunkArg::Fixed(2048)));
        assert!("fast".parse::<ChunkArg>().is_err());
        assert_eq!(bench.threads, None, "no threads knob, no --threads: the engine keeps its own default");
        main_knobs.set("threads", 4.0);
        let bench = parse(bench_sample_args(&s, &main_knobs, &[512], 2, Path::new("out.json"), None));
        assert_eq!(bench.threads, Some(4));

        // Spec sweep: mtp, spec_type, draft_max, and ngram_n are indices (distinct from values) and clamp at len - 1.
        let mut spec = CalibSettings::new(PathBuf::from("m.gguf"));
        spec.spec_types = vec!["none".into(), "ngram-simple".into(), "ngram-mod".into()];
        spec.draft_max = vec![4, 10, 16];
        spec.ngram_n = vec![3, 7, 12];
        spec.mtp_values = vec![0, 4, 2];
        let mut spec_knobs = Knobs::default();
        spec_knobs.set("mtp", 1.0);       // index 1 -> value 4 (not literal 1)
        spec_knobs.set("spec_type", 2.0); // index 2 -> "ngram-mod"
        spec_knobs.set("draft_max", 1.0); // index 1 -> value 10 (not literal 1)
        spec_knobs.set("ngram_n", 99.0);  // out-of-range -> clamps to last element 12
        let bench = parse(bench_sample_args(&spec, &spec_knobs, &[512], 2, Path::new("out.json"), None));
        assert_eq!(bench.mtp, Some(4));
        assert_eq!(bench.spec_type, "ngram-mod");
        assert_eq!(bench.spec_draft_n_max, 10);
        assert_eq!(bench.spec_ngram_size_n, 12);

        // Out-of-range mtp / spec_type / draft_max indices also clamp safely to the last entry.
        let mut clamped = Knobs::default();
        clamped.set("mtp", 99.0);
        clamped.set("spec_type", 99.0);
        clamped.set("draft_max", 99.0);
        clamped.set("ngram_n", 1.0);      // index 1 -> value 7
        let bench = parse(bench_sample_args(&spec, &clamped, &[512], 2, Path::new("out.json"), None));
        assert_eq!(bench.mtp, Some(2));
        assert_eq!(bench.spec_type, "ngram-mod");
        assert_eq!(bench.spec_draft_n_max, 16);
        assert_eq!(bench.spec_ngram_size_n, 7);
    }

    #[test]
    fn cli_parses_the_spec_subcommand() {
        let cli = Cli::try_parse_from([
            "rustingstrata", "calibrate", "spec", "--model", "m.gguf", "--tasks", "prose,coding",
            "--spec-types", "none,ngram-simple,ngram-mod", "--draft-max", "4,8", "--ngram-n", "3,6",
            "--samples", "5", "--dry-run",
        ]).unwrap();
        match cli.cmd.unwrap() {
            Cmd::Calibrate { sub: Some(CalibrateSub::Spec { model, tasks, spec_types, draft_max, ngram_n, samples, dry_run, .. }), .. } => {
                assert_eq!(model, PathBuf::from("m.gguf"));
                assert_eq!(tasks, vec!["prose", "coding"]);
                assert_eq!(spec_types, vec!["none", "ngram-simple", "ngram-mod"]);
                assert_eq!((draft_max, ngram_n, samples), (vec![4, 8], vec![3, 6], 5));
                assert!(dry_run);
            }
            _other => panic!("wrong command"),
        }
    }

    #[test]
    fn draft_counts_are_read_from_both_json_and_stdout() {
        let v = serde_json::json!({"drafts": {"made": 300, "accepted": 285}});
        assert_eq!(parse_drafts(&v, ""), (300, 285));
        // The arch-specific benchners print "accepted <accepted>/<made>".
        assert_eq!(parse_drafts(&serde_json::Value::Null, "speculative drafts accepted 285/300 (95.0%)"), (300, 285));
        assert_eq!(parse_drafts(&serde_json::Value::Null, "no drafts here"), (0, 0));
    }

    #[test]
    fn workload_groups_keep_task_and_depth_order() {
        let ws = vec![
            Workload::new(128, 16, "prose"), Workload::new(512, 16, "coding"),
            Workload::new(2048, 16, "prose"), Workload::new(96, 16, "coding"),
        ];
        let g = workload_groups(&ws);
        assert_eq!(g.iter().map(|x| x.0.as_str()).collect::<Vec<_>>(), vec!["prose", "coding"]);
        assert_eq!(g[0].1.iter().map(|(_, w)| w.pp).collect::<Vec<_>>(), vec![128, 2048]);
        assert_eq!(g[1].1.iter().map(|(_, w)| w.pp).collect::<Vec<_>>(), vec![512, 96]);
        assert_eq!(g[0].1[0].0, 0);
        assert_eq!(g[0].1[1].0, 2);
    }

    #[test]
    fn spec_space_stores_indices_not_actual_values() {
        let mut s = CalibSettings::new(PathBuf::from("m.gguf"));
        s.spec_types = vec!["none".into(), "ngram-simple".into(), "ngram-mod".into(), "ngram-cache".into()];
        s.draft_max = vec![4, 8, 16];
        s.ngram_n = vec![3, 6, 12];
        s.mtp_values = vec![0, 2];
        let space = spec_space(&s);
        assert_eq!(space[0].values, vec![0.0, 1.0, 2.0, 3.0]);
        assert_eq!(space[1].values, vec![0.0, 1.0, 2.0]);
        assert_eq!(space[2].values, vec![0.0, 1.0, 2.0]);
        assert_eq!(space[3].values, vec![0.0, 1.0]);
    }

    #[test]
    fn a_spec_sweep_preserves_the_engine_calibration() {
        let old = serde_json::json!({"chunk": 2048, "mtp": 2, "ctx": 8192, "short": 32, "threads": 6,
                                     "measured": {"prefill_tok_s": 100}, "best": {"chunk": 2048}});
        let spec = serde_json::json!({"prose": {"spec_type": "ngram-mod"}});
        let v = merge_spec_calibration(old, &spec, "inkling2_loop", "RTX", 1234);
        assert_eq!(v["chunk"], 2048);
        assert_eq!(v["mtp"], 2);
        assert_eq!(v["ctx"], 8192);
        assert_eq!(v["measured"]["prefill_tok_s"], 100);
        assert_eq!(v["spec"]["prose"]["spec_type"], "ngram-mod");
        assert_eq!(v["gpu"], "RTX");
        assert_eq!(v["bytes"], 1234);
    }

    #[test]
    fn thread_candidates_run_from_half_the_cores_to_all_of_them() {
        assert_eq!(thread_candidates(None), Vec::<usize>::new());
        assert_eq!(thread_candidates(Some(2)), Vec::<usize>::new());
        assert_eq!(thread_candidates(Some(3)), vec![2, 3]);
        assert_eq!(thread_candidates(Some(4)), vec![2, 3, 4]);
        assert_eq!(thread_candidates(Some(6)), vec![3, 4, 5, 6]);
        assert_eq!(thread_candidates(Some(8)), vec![4, 6, 7, 8]);
        assert_eq!(thread_candidates(Some(16)), vec![8, 12, 14, 15, 16]);
    }

    #[test]
    fn a_pinned_threads_flag_is_not_searched_in_either_spelling() {
        for flags in [vec!["--threads", "4"], vec!["--threads=4"]] {
            let argv = ["rustingstrata", "calibrate", "--model", "m.gguf"].into_iter().chain(flags);
            let Some(Cmd::Calibrate { setup, .. }) = Cli::try_parse_from(argv).unwrap().cmd else { panic!("wrong command") };
            assert_eq!(setup.args(), ["--threads", "4"]);
            assert!(threads_to_search(setup.threads, Some(6)).is_empty());
        }
        let Some(Cmd::Calibrate { setup, .. }) = Cli::try_parse_from(["rustingstrata", "calibrate", "--model", "m.gguf"]).unwrap().cmd
            else { panic!("wrong command") };
        assert_eq!(threads_to_search(setup.threads, Some(6)), vec![3, 4, 5, 6]);
    }

    #[test]
    fn a_calibration_file_keeps_threads_only_when_this_run_searched_it() {
        let mut v = json!({"chunk": 2048, "threads": 4});
        let mut k = Knobs::default();
        set_calibrated_threads(&mut v, &k);
        assert!(v.get("threads").is_none(), "an earlier run's threads must not survive a run that did not search it");
        assert_eq!(v["chunk"], 2048);
        k.set("threads", 5.0);
        set_calibrated_threads(&mut v, &k);
        assert_eq!(v["threads"], 5);
    }

    #[test]
    fn threads_are_not_a_knob_of_the_search() {
        let mut s = CalibSettings::new(PathBuf::from("m.gguf"));
        s.threads_values = vec![3, 4, 5, 6];
        let space = build_space("qwen35moe", &s, true);
        assert_eq!(space.iter().map(|k| k.name.as_str()).collect::<Vec<_>>(), ["chunk", "mtp", "short"]);
        assert_eq!(baseline_knobs(&space, "qwen35moe").i("threads"), None);
    }

    #[test]
    fn a_thread_count_is_picked_only_when_it_beats_all_cores_by_min_gain() {
        let all = 6;
        assert_eq!(pick_threads(&[(6, 1.00), (5, 1.01), (4, 1.015), (3, 0.9)], all), None, "inside the noise");
        assert_eq!(pick_threads(&[(6, 1.00), (5, 1.03), (4, 1.08), (3, 1.05)], all), Some(4));
        assert_eq!(pick_threads(&[(6, 1.00), (4, 1.0201)], all), Some(4));
        assert_eq!(pick_threads(&[(4, 1.5), (3, 1.4)], all), None, "all cores did not measure: nothing to compare with");
        assert_eq!(pick_threads(&[(6, 0.0), (4, 1.0)], all), None);
        assert_eq!(pick_threads(&[(6, 1.0)], all), None);
    }

    #[test]
    fn the_thread_pass_holds_the_winners_knobs_and_measures_all_cores_too() {
        let mut winner = Knobs::default();
        for (k, v) in [("chunk", 2048.0), ("mtp", 1.0), ("short", 32.0)] { winner.set(k, v); }
        let wl = vec![Workload::new(128, 16, "prose"), Workload::new(512, 16, "prose")];
        let base = vec![Measurement { prefill_tok_s: 100.0, decode_tok_s: 20.0, ..Default::default() }; 2];
        let seen = std::cell::RefCell::new(Vec::new());
        // Decode is 20 % faster with 4 threads than with the other counts; prefill does not depend on them.
        let mut measure = |k: &Knobs, w: &[Workload]| {
            seen.borrow_mut().push((k.i("threads"), k.i("chunk"), k.i("mtp"), k.i("short")));
            let d = if k.i("threads") == Some(4) { 24.0 } else { 20.0 };
            Ok(vec![Measurement { prefill_tok_s: 100.0, decode_tok_s: d, ..Default::default() }; w.len()])
        };
        assert_eq!(thread_pass(&[3, 4, 5, 6], &winner, &wl, &base, &mut measure).unwrap(), Some(4));
        assert_eq!(seen.borrow().iter().map(|s| s.0).collect::<Vec<_>>(), [Some(6), Some(5), Some(4), Some(3)], "all cores first");
        assert!(seen.borrow().iter().all(|s| (s.1, s.2, s.3) == (Some(2048), Some(1), Some(32))));
        // Nothing to compare below 2 candidates, and no gain: no value.
        assert_eq!(thread_pass(&[6], &winner, &wl, &base, &mut measure).unwrap(), None);
        let mut flat = |_: &Knobs, w: &[Workload]| Ok(vec![Measurement { prefill_tok_s: 100.0, decode_tok_s: 20.0, ..Default::default() }; w.len()]);
        assert_eq!(thread_pass(&[3, 4, 5, 6], &winner, &wl, &base, &mut flat).unwrap(), None);
    }

    #[test]
    fn knob_space_is_only_chunk_mtp_and_short() {
        let s = CalibSettings::new(PathBuf::from("m.gguf"));
        let main = build_space("qwen35moe", &s, true);
        let names: Vec<_> = main.iter().map(|k| k.name.as_str()).collect();
        assert_eq!(names, vec!["chunk", "mtp", "short"]);
        let base = baseline_knobs(&main, "qwen35moe");
        assert_eq!((base.i("chunk"), base.i("mtp"), base.i("short")), (Some(4096), Some(0), Some(32)));

        // No MTP head: don't spend samples on drafts that the engine cannot use.
        let no_head = build_space("qwen35moe", &s, false);
        assert_eq!(no_head[1].values, vec![0.0]);

        // The other models search their chunk only.
        let gemma = build_space("gemma4", &s, false);
        assert_eq!(gemma.iter().map(|k| k.name.as_str()).collect::<Vec<_>>(), vec!["chunk"]);
    }

    #[test]
    fn chunks_larger_than_the_context_are_dropped() {
        let mut s = CalibSettings::new(PathBuf::from("m.gguf"));
        s.ctx = 2048;
        let space = build_space("qwen35moe", &s, true);
        let chunks = &space[0].values;
        assert!(chunks.iter().all(|&c| c <= 2048.0), "{chunks:?}");
        assert!(!chunks.contains(&4096.0));
        assert!(!chunks.is_empty());
        s.ctx = 4096;
        assert!(build_space("qwen35moe", &s, true)[0].values.contains(&4096.0));
    }

    #[test]
    fn chunks_that_tie_the_default_on_every_workload_are_not_searched() {
        let mut s = CalibSettings::new(PathBuf::from("m.gguf"));
        (s.pp, s.ctx) = (vec![512], 8192);
        assert_eq!(build_space("qwen35moe", &s, true)[0].values, [4096.0], "pp512 cannot tell a chunk from the default 4096");
        (s.pp, s.chunk_values) = (vec![128, 4096], vec![1024, 2048, 4096, 8192]);
        assert_eq!(build_space("qwen35moe", &s, true)[0].values, [1024.0, 2048.0, 4096.0], "8192 splits no workload differently");
        s.pp = vec![6000];
        assert_eq!(build_space("qwen35moe", &s, true)[0].values, [1024.0, 2048.0, 4096.0, 8192.0]);
        (s.pp, s.small_chunks) = (vec![512], true);
        assert_eq!(build_space("qwen35moe", &s, true)[0].values, [1024.0, 2048.0, 4096.0], "a default that fails ties nothing");
    }

    #[test]
    fn dropped_and_added_chunks_say_why() {
        let mut s = CalibSettings::new(PathBuf::from("m.gguf"));
        (s.ctx, s.chunk_values) = (8192, vec![1024, 2048, 8192, 16384]);
        let (chunks, notes) = chunk_candidates("qwen35moe", &s).unwrap();
        assert_eq!(chunks, [4096.0]);
        assert_eq!(notes, [
            "chunk 16384 dropped: larger than --ctx 8192",
            "chunk 1024,2048 dropped: no --pp is 4096 or longer, so each ties the default 4096 on every prompt",
            "chunk 8192 dropped: no --pp is longer than 4096, so each ties the default 4096 on every prompt",
            "chunk 4096 added: the engine default is the baseline",
        ]);
        (s.pp, s.chunk_values) = (vec![4096], vec![1024, 1024, 16384, 16384]);
        let (chunks, notes) = chunk_candidates("qwen35moe", &s).unwrap();
        assert_eq!(chunks, [1024.0, 4096.0], "a repeated value is searched once");
        assert_eq!(notes, ["chunk 16384 dropped: larger than --ctx 8192", "chunk 4096 added: the engine default is the baseline"]);
        s.chunk_values = vec![256, 4096];
        s.pp = vec![4096];
        assert!(chunk_candidates("qwen35moe", &s).unwrap().1.is_empty());
        assert!(chunk_candidates("deepseek41", &s).is_none());
    }

    #[test]
    fn the_baseline_chunk_is_each_engines_own_default() {
        let s = CalibSettings::new(PathBuf::from("m.gguf"));
        for (arch, want) in [("gemma4", 256), ("glm5-next", 512), ("hy_v4_flash", 1024), ("kolibri1", 1024), ("gigachat4", 1024),
                             ("inkling2_loop", 256), ("inkling2", 256), ("qwen35moe", 4096)] {
            let space = build_space(arch, &s, true);
            let base = baseline_knobs(&space, arch);
            assert_eq!(base.i("chunk"), Some(want), "{arch}");
            assert!(space[0].values.contains(&(want as f64)), "{arch} baseline must be searchable");
        }
        // DeepSeek sizes its chunks itself: nothing to search.
        assert!(build_space("deepseek41", &s, true).is_empty());
        assert_eq!(arch_default_chunk("deepseek41"), None);
    }

    #[test]
    fn inkling_chunks_larger_than_its_gpu_cap_are_not_searched() {
        let s = CalibSettings::new(PathBuf::from("m.gguf"));
        let space = build_space("inkling2_loop", &s, false);
        assert!(space[0].values.iter().all(|&c| c <= 256.0), "{:?}", space[0].values);
    }

    /// Sampling flags take the ranges `serve` checks per request: out of them every reply would end in NaN logits.
    #[test]
    fn sampling_flags_are_range_checked() {
        use clap::Parser;
        let ok = |a: &str| Cli::try_parse_from(["rs", "generate", "--model", "m.gguf", "--prompt", "hi", a]).is_ok();
        assert!(ok("--repeat-penalty=1.1") && ok("--min-p=0.05") && ok("--presence-penalty=-1.5") && ok("--temp=0"));
        assert!(!ok("--repeat-penalty=0") && !ok("--min-p=5") && !ok("--top-p=0") && !ok("--temp=-1") && !ok("--temp=inf"));
    }

    #[test]
    fn exl3_dense_flag_overrides_the_backend_default() {
        let native = |args: &[&str]| {
            let cli = Cli::try_parse_from(["rs", "generate", "--model", "m.basalt", "--prompt", "hi"].iter().chain(args)).ok()?;
            let Some(Cmd::Generate { engine, .. }) = cli.cmd else { unreachable!() };
            engine.exl3_native().ok()
        };
        assert_eq!(native(&["--gpu", "--backend", "cuda"]), Some(true));
        assert_eq!(native(&["--gpu", "--backend", "cuda", "--exl3-dense", "q8_0"]), Some(false));
        assert_eq!(native(&["--gpu", "--backend", "vulkan"]), Some(false));
        assert_eq!(native(&["--gpu", "--backend", "vulkan", "--exl3-dense", "native"]), None);
        assert_eq!(native(&["--backend", "cpu"]), Some(false));
        assert_eq!(native(&[]), Some(rusting_strata::backend::cuda::present()));
        assert_eq!(native(&["--exl3-dense", "native"]), Some(true));
        assert_eq!(native(&["--exl3-dense", "q4"]), None);
    }

    /// The six sampling flags tell "not given" from a given value, so the GGUF's defaults can fill the gap; an
    /// explicit `--temp 0` is still greedy over a GGUF that sets a temperature.
    #[test]
    fn overlap_is_a_shared_engine_option() {
        use clap::Parser;
        for (arg, want) in [("off", false), ("0", false), ("on", true), ("1", true)] {
            let Some(Cmd::Chat { engine, .. }) = Cli::try_parse_from(["rs", "chat", "--model", "m.gguf", "--overlap", arg]).unwrap().cmd else { panic!() };
            assert_eq!(engine.overlap, Some(want));
        }
        let Some(Cmd::Serve { engine, .. }) = Cli::try_parse_from(["rs", "serve"]).unwrap().cmd else { panic!() };
        assert_eq!(engine.overlap, None);
        assert!(Cli::try_parse_from(["rs", "serve", "--overlap", "maybe"]).is_err());
    }

    #[test]
    fn sampling_flags_keep_not_given_apart_from_zero() {
        use clap::Parser;
        let engine = |a: &[&str]| -> super::Engine {
            let mut args = vec!["rs", "chat", "--model", "m.gguf"];
            args.extend_from_slice(a);
            let Some(Cmd::Chat { engine, .. }) = Cli::try_parse_from(args).unwrap().cmd else { panic!("expected chat") };
            engine
        };
        let e = engine(&[]);
        assert_eq!((e.temp, e.top_k, e.top_p, e.min_p, e.repeat_penalty, e.penalty_last_n), (None, None, None, None, None, None));
        let e = engine(&["--temp", "0", "--top-k", "0", "--top-p", "1", "--min-p", "0", "--repeat-penalty", "1", "--penalty-last-n", "0"]);
        assert_eq!((e.temp, e.top_k, e.top_p, e.min_p, e.repeat_penalty, e.penalty_last_n), (Some(0.0), Some(0), Some(1.0), Some(0.0), Some(1.0), Some(0)));
    }

    #[test]
    fn short_candidates_cross_the_workload_depths() {
        let s = CalibSettings::new(PathBuf::from("m.gguf"));
        let space = build_space("qwen35moe", &s, true);
        let short = &space.last().unwrap().values;
        assert_eq!(short, &vec![32.0, 129.0, 513.0, 2049.0]);
        // Every threshold above its depth makes that workload take the short path; none is inert.
        for &pp in &s.pp { assert!(short.iter().any(|&t| t > pp as f64 && t <= (pp + 1) as f64)); }
        let mut deep = CalibSettings::new(PathBuf::from("m.gguf"));
        deep.pp = vec![512, 4096, 16384];
        assert_eq!(build_space("qwen35moe", &deep, true).last().unwrap().values, vec![32.0, 513.0, 4097.0]);
    }

    #[test]
    fn spec_baseline_uses_current_defaults_not_first_list_values() {
        let mut s = CalibSettings::new(PathBuf::from("m.gguf"));
        s.spec_types = vec!["ngram-simple".into(), "none".into()];
        s.draft_max = vec![4, 8, 16];
        s.ngram_n = vec![3, 6, 12];
        let b = spec_baseline(&s);
        assert_eq!((b.i("spec_type"), b.i("draft_max"), b.i("ngram_n"), b.i("mtp")),
                   (Some(1), Some(2), Some(2), Some(0)));
    }

    #[test]
    fn done_line_includes_per_request_draft_acceptance() {
        let last = http::Last {
            at: 0,
            model: "Inkling-2-Mini".into(),
            system_tokens: 0,
            cached_tokens: 0,
            prompt_tokens: 185,
            completion_tokens: 318,
            prefill_ms: 204.06,
            decode_ms: 3750.0,
            finish: "stop".into(),
        };
        let plain = format_done_line("open", &last, "", "");
        assert!(!plain.contains("drafts accepted"), "{plain}");
        assert!(plain.ends_with(", finish=stop"), "{plain}");

        let suffix = http::format_drafts_suffix(http::draft_delta("speculative ngram", (10, 4), (130, 88)));
        let with_drafts = format_done_line("open", &last, "", &suffix);
        assert!(with_drafts.contains(", speculative ngram drafts accepted 84/120 (70.0%), finish=stop"), "{with_drafts}");
        assert_eq!(parse_drafts(&serde_json::Value::Null, &with_drafts), (120, 84));

        let mtp_suffix = http::format_drafts_suffix(http::draft_delta("MTP", (0, 0), (300, 210)));
        let with_both = format_done_line("open", &last, ", expert hit rate 92.5%", &mtp_suffix);
        assert!(with_both.contains(", expert hit rate 92.5%, MTP drafts accepted 210/300 (70.0%), finish=stop"), "{with_both}");
        assert_eq!(parse_drafts(&serde_json::Value::Null, &with_both), (300, 210));
    }
}
