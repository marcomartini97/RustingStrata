use clap::{Parser, Subcommand};
use anyhow::Context;
use rusting_strata::{engine::{self, Arch, Attached, ExpertStats, Host, Opts, SlotOp}, app::options::*, models::qwen, settings};
use rusting_strata::models::kazet;
use rusting_strata::app::calibrate::{self, KnobSpec, Knobs, Measurement, Objective, SearchConfig, Workload};
use std::cell::RefCell;
use std::process::{Command, Stdio};
use std::sync::atomic::AtomicUsize;
use rusting_strata::{say, app::term, with_arch};
use rusting_strata::backend;
use rusting_strata::{files::{config::ModelConfig, gguf::Gguf}, app::hf, cpu::ops, quant::GgmlType, server::http, text::tokenizer::Tokenizer};
use rusting_strata::vision;
use rusting_strata::server::http::PAGE;
use serde_json::json;
use std::io::{BufRead, BufReader, Read, Write};
use std::{collections::BTreeMap, net::{TcpListener, TcpStream}, sync::atomic::Ordering::Relaxed, path::{Path, PathBuf}, sync::Arc, time::{Duration, Instant, SystemTime}};

mod bench;
mod calibration;
mod presets;
mod serve;
use {bench::*, calibration::*, presets::*, serve::*};

#[derive(Parser)]
#[command(name = "rustingstrata", version, about = "Rust inference engine for Qwen3.5/3.6-family GGUF models")]
struct Cli {
    /// Without a command, strata serves the chat page on 127.0.0.1:8080 on the GPU (else the CPU) and opens it in
    /// the browser.
    #[command(subcommand)]
    cmd: Option<Cmd>,
}

#[cfg(test)]
mod kv_host_tests {
    use super::parse_kv_host;
    #[test]
    fn kv_host_picks_layers() {
        use rusting_strata::{cpu::attention::on_host, settings::update};
        for (v, want) in [(Some("all"), [true, true]), (Some("2"), [false, true]), (None, [false, false])] {
            update(|s| s.kv_host = v.map(String::from));
            assert_eq!([on_host(1), on_host(2)], want);
        }
    }

    #[test]
    fn kv_host_values() {
        assert_eq!(parse_kv_host("all"), Ok("all".into()));
        assert_eq!(parse_kv_host("0"), Ok("0".into()));
        assert!(parse_kv_host("ALL").is_err());
        assert!(parse_kv_host("-1").is_err());
    }
}

/// Publish the K and V cache types a command without engine options uses.
fn use_kv(kv: &str) -> anyhow::Result<()> {
    let kv = kv_types(kv)?;
    settings::update(|s| s.kv = Some(kv));
    Ok(())
}

/// Whether `calibrate` started this process to measure something.
fn calibration_run() -> bool { std::env::args_os().any(|a| a == "--calibration-run") }

/// `serve` options for a server that other people use.
#[derive(clap::Args, Clone, Debug)]
struct Hosting {
    /// Do not look for a newer release at startup.
    #[arg(long)]
    no_update_check: bool,
    /// Let requests name images on private and loopback addresses.
    #[arg(long)]
    allow_private_image_urls: bool,
    /// Container image the chat page's code runs in.
    #[arg(long, value_name = "IMAGE")]
    sandbox_image: Option<String>,
    /// Give that code network access.
    #[arg(long)]
    sandbox_net: bool,
    /// File of customer keys, one `name key` pair a line (`#` comments). These keys reach only the chat APIs and
    /// the model list, and each key's cached conversations are kept apart from the others'. `--api-key` stays
    /// the admin key for every route. A changed file is read again before the next request.
    #[arg(long)]
    api_keys: Option<PathBuf>,
    /// Append one JSON line per chat request (time, key name, token counts, timings, how it finished) to this file.
    #[arg(long)]
    usage_log: Option<PathBuf>,
    /// Open connections (being read, generated or queued, health checks included); more get `503` with `Retry-After`
    /// [default: no limit, requests wait in the queue].
    #[arg(long)]
    max_waiting: Option<usize>,
    /// Requests one customer key may have read, generated or queued at once; more get `429` with `Retry-After`
    /// [default: no limit besides `--max-waiting`].
    #[arg(long)]
    max_per_key: Option<usize>,
    /// Origins whose web pages may call the server from a browser (CORS), comma-separated, or `*` for any. The
    /// responses then carry `Access-Control-Allow-*` headers and a preflight `OPTIONS` gets `204` without a key; every
    /// other request still needs the key. [default: none, no CORS headers]
    #[arg(long, value_delimiter = ',', value_name = "ORIGIN")]
    cors_origin: Vec<String>,
    /// No chat page at `/`: it answers `404` like any unknown path (only the API is served).
    #[arg(long)]
    no_webui: bool,
    /// Most reply tokens a request may ask for (and the default when it asks for none) [default: what the context
    /// leaves].
    #[arg(long)]
    max_tokens: Option<usize>,
    /// Largest HTTP request body in MiB. Saved chats (`/api/chat`, 256 MiB) and sandbox files
    /// (`/api/sandbox/file`, 48 MiB) keep at least their own limits.
    #[arg(long, value_name = "MIB", default_value_t = http::MAX_BODY >> 20)]
    max_body: usize,
    /// Requests answered at once (GPU): each gets its own slot of `--ctx` tokens of KV cache, and the
    /// slots that decode share each forward, up to 4 at a time. Between the chunks of a prompt's prefill the others
    /// decode for as long as the chunk took (a smaller `--chunk` gives shorter pauses). MTP drafting is off.
    #[arg(long, default_value_t = 1)]
    parallel: usize,
    /// Free the model (its VRAM and its memory in this process) after this many seconds without a chat request. The
    /// next chat request loads it again, with the same options, and is answered after the load.
    #[arg(long, value_name = "SECONDS")]
    auto_unload: Option<u64>,
    /// The model name in `/v1/models` and in the replies, whatever file is loaded [default: the file name]. Clients
    /// configured for this name keep working when another model is loaded.
    #[arg(long)]
    alias: Option<String>,
    /// Folder for `POST /slots/{id}?action=save|restore` (llama-server's endpoints, admin key): a slot's cached
    /// prompt is written to a file there and read back later, also by another server run of the same model and
    /// `--kv`. Without it the endpoints answer 501.
    #[arg(long, value_name = "DIR")]
    slot_save_path: Option<PathBuf>,
}

/// A model whose logits are read one token at a time.
trait Scored {
    fn vocab(&self) -> usize;
    fn reset(&mut self) -> anyhow::Result<()>;
    fn prefill(&mut self, ids: &[u32]) -> anyhow::Result<Vec<f32>>;
    fn step(&mut self, id: u32) -> anyhow::Result<Vec<f32>>;
}

/// Runs `f` on the model, for `score` and `perplexity`. `ctx`: tokens it must hold at least (0: any).
fn scored(e: &Engine, g: &Gguf, model: &Path, ctx: usize, f: &mut dyn FnMut(&mut dyn Scored) -> anyhow::Result<()>) -> anyhow::Result<()> {
    e.before_load(g);
    let opts = Opts { ctx, ..e.own_opts(model)? };
    let tok = Tokenizer::from_gguf(g)?;
    with_arch!(g.arch_name(), A => f(&mut OwnScored(<A as Arch>::load(g, &tok, &opts)?))).with_context(|| unknown(g))?
}

fn unknown(g: &Gguf) -> String { format!("unsupported architecture '{}'", g.arch_name()) }

struct OwnScored<M>(M);

impl<M: rusting_strata::engine::Model> Scored for OwnScored<M> {
    fn vocab(&self) -> usize { self.0.dims().0 }
    fn reset(&mut self) -> anyhow::Result<()> { self.0.reset(); Ok(()) }
    fn prefill(&mut self, ids: &[u32]) -> anyhow::Result<Vec<f32>> { self.0.prefill(ids, Default::default()) }
    fn step(&mut self, id: u32) -> anyhow::Result<Vec<f32>> { self.0.step(id) }
}

#[cfg(test)]
mod status_interval_tests {
    use super::{configured_status_interval, parse_status_interval};
    use std::time::Duration;

    #[test]
    fn parses_supported_intervals_and_rejects_out_of_range_values() {
        for (input, ms) in [("100ms", 100), ("250ms", 250), ("500ms", 500), ("1s", 1000), ("5s", 5000)] {
            assert_eq!(parse_status_interval(input).unwrap(), Duration::from_millis(ms));
        }
        for input in ["99ms", "5001ms", "", "1m", "250", "0s", "1.5s"] {
            assert!(parse_status_interval(input).is_err(), "{input:?}");
        }
    }

    #[test]
    fn defaults_to_500ms_with_the_panel_and_cli_overrides_the_environment() {
        assert_eq!(configured_status_interval(None, true), Duration::from_millis(500));
        assert_eq!(configured_status_interval(None, false), Duration::from_secs(2));
        assert_eq!(configured_status_interval(Some(Duration::from_millis(250)), false), Duration::from_millis(250));
    }
}

/// The negative log-likelihood of `tok` under `logits`, and in `row` the log-probabilities as llama-perplexity stores
/// them: scale and minimum as two f32, then each logit as a u16 step over the 16 nats below the largest (0 below
/// that), padded to an even count. Same arithmetic as its `log_softmax`.
fn log_probs(logits: &[f32], tok: u32, row: &mut Vec<u16>) -> f64 {
    let max = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let min = logits.iter().fold(f32::INFINITY, |a, &b| a.min(b)).max(max - 16.0);
    let lse = logits.iter().map(|&x| (x - max).exp() as f64).sum::<f64>().ln() as f32;
    let scale = (max - min) / 65535.0;
    row.clear();
    for f in [scale, min - max - lse] { let b = f.to_bits(); row.extend([b as u16, (b >> 16) as u16]); }
    row.extend(logits.iter().map(|&x| if scale != 0.0 && x > min { ((x - min) * (1.0 / scale)).round_ties_even() as u16 } else { 0 }));
    if logits.len() % 2 == 1 { row.push(0); }
    (max + lse - logits[tok as usize]) as f64
}

#[derive(Subcommand)]
enum Cmd {
    /// Serve layers of a model to another machine.
    RpcWorker {
        #[arg(long)]
        model: PathBuf,
        /// Address to listen on. 0.0.0.0:50052 takes other machines.
        #[arg(long, default_value = "127.0.0.1:50052")]
        addr: String,
        #[command(flatten)]
        engine: Engine,
    },
    /// Print model config and tensor type histogram.
    Info {
        #[arg(long)]
        model: PathBuf,
    },
    /// Teacher-force token ids; print argmax and top-5 logprobs for each continuation position.
    /// Input JSON: {"prompt": [ids], "continuation": [ids]} ("-" reads stdin).
    Score {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        input: String,
        #[command(flatten)]
        engine: Engine,
    },
    /// Interactive chat on stdin (samples with the GGUF's general.sampling defaults, greedy if it has none or with
    /// --temp 0; on the GPU each turn prefills only what follows the previous turn's messages).
    Chat {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        system: Option<String>,
        /// Max tokens per reply.
        #[arg(short, default_value_t = 2048)]
        n: usize,
        /// Image path, data URL or http(s) URL (repeatable), attached to the conversation. Needs --mmproj (or a
        /// sibling mmproj next to the model).
        #[arg(long, action = clap::ArgAction::Append)]
        image: Vec<String>,
        /// Video file (one per run, not with --image), attached to the conversation. Needs --mmproj (or a sibling
        /// mmproj next to the model) and a qwen3vl_merger projector.
        #[arg(long)]
        video: Option<PathBuf>,
        #[command(flatten)]
        engine: Engine,
    },
    /// Print the tokens `serve` answered, by model and by API key name, over all runs. The totals are kept in
    /// usage.json next to the default models folder; delete that file to start again.
    #[command(alias = "statistics")]
    Stats,
    /// Replace this binary with the newest GitHub release (Linux and Windows x86_64). The old one is kept as
    /// `<name>.old`.
    Update {
        /// Only say whether a newer release is out.
        #[arg(long)]
        check: bool,
    },
    /// OpenAI-compatible HTTP server: POST /v1/chat/completions (streaming or not), GET /v1/models, and the Anthropic
    /// POST /v1/messages. One request at a time unless `--parallel`; temperature, top_k, top_p and seed are honored;
    /// left out, the flags and then the GGUF's general.sampling defaults apply (greedy if neither sets a temperature).
    /// A request that
    /// extends the previous one's messages prefills only the new part (usage.prompt_tokens_details.cached_tokens);
    /// one that keeps only the system prompt and tools (a compacted conversation) starts after them.
    /// GET / is a chat page that can also switch between the models in `--models-dir` (POST /api/load), so the
    /// server can start without `--model`.
    Serve {
        #[arg(long, overrides_with = "model")]
        model: Option<PathBuf>,
        /// Folder of .gguf models the chat page offers [default: $XDG_DATA_HOME/rusting_strata/models,
        /// %LOCALAPPDATA%\rusting_strata\models on Windows, else ~/.local/share/rusting_strata/models].
        #[arg(long)]
        models_dir: Option<PathBuf>,
        /// Serve the models of FILE, one loaded at a time: the `name = value` lines above the first section are flags for
        /// the server and every model (as `--preset`), each `[name]` section is a model, `model = PATH` (relative to FILE's
        /// folder) or a Hugging Face `owner/repo/file.gguf` or `owner/repo:Q4_K_M` (downloaded into the models folder at
        /// startup), and the model flags that replace the shared ones for it. A chat request whose `model` is a section
        /// name loads that model; the models folder is offered too. Flags given here win over the file. A sampling flag
        /// (`temp`, `top_k`, ...) set in the file or here also wins over the same field of a chat request, for the models
        /// of the file.
        #[arg(long, value_name = "FILE", conflicts_with_all = ["model", "alias"])]
        router: Option<PathBuf>,
        /// With `--router`: the section NAME of FILE (or a model file, as `model` in a section) that the server loads at
        /// startup, instead of loading none until a chat request names one. Above the first section it is `default-model = NAME`.
        #[arg(long, value_name = "NAME", requires = "router")]
        default_model: Option<String>,
        #[arg(long, default_value = "127.0.0.1:8080")]
        addr: String,
        /// Open the chat page in the browser (if the address is taken, open it and exit: strata already runs there).
        #[arg(long)]
        open: bool,
        /// Require `Authorization: Bearer <key>` on every request. `@FILE` reads the key from a file, which keeps
        /// it out of the process list.
        #[arg(long)]
        api_key: Option<String>,
        /// MCP servers whose tools the chat page may call: a JSON file `{"mcpServers": {"name": {"command": ..,
        /// "args": [..], "env": {..}} | {"url": .., "headers": {..}}}}` [default: mcp.json beside the
        /// default models folder]. The servers start when the page first asks for them.
        #[arg(long)]
        mcp: Option<PathBuf>,
        #[command(flatten)]
        host: Hosting,
        #[command(flatten)]
        engine: Engine,
    },
    /// Benchmark a budgeted search over prefill chunk, MTP drafts and the short-prompt threshold on this machine,
    /// and write the best point to the model's calibration file, which later runs read unless flags override.
    Calibrate {
        /// Render the inline calibration progress and metrics instead of the default timestamped speed logs.
        #[arg(long)]
        pretty: bool,
        /// Inline status refresh interval (100ms..=5s; default 500ms).
        #[arg(long, value_parser = parse_status_interval)]
        status_interval: Option<Duration>,
        /// Show a Braille graph of recent calibration speeds. Requires --pretty.
        #[arg(long, requires = "pretty")]
        graph: bool,
        /// The GGUF to calibrate, or a folder: every model in it (and its subfolders, as the chat page lists them)
        /// is calibrated in turn. With the `spec` subcommand this may be omitted in favour of its own --model.
        #[arg(long)]
        model: Option<PathBuf>,
        /// GPU context length used while measuring and assumed for the results.
        #[arg(long, default_value_t = 4096)]
        ctx: usize,
        /// VRAM left free per device, as `--vram-margin` (not given: not passed on to the runs).
        #[arg(long, value_delimiter = ',')]
        vram_margin: Vec<String>,
        #[arg(long)]
        backend: Option<String>,
        /// GPU index, or several separated by commas (such as 0,1) to calibrate the layer split over those GPUs.
        #[arg(long, default_value = "0", value_delimiter = ',')]
        device: Vec<usize>,
        /// Share of the layers per device, as `--split` of the other commands: calibrate with this split and do not
        /// measure others.
        #[arg(long)]
        split: Option<String>,
        /// Accepted for consistency with the other commands; calibration always uses the base model.
        #[arg(long, value_name = "PATH:SCALE", action = clap::ArgAction::Append)]
        lora: Vec<String>,
        /// KV cache format to calibrate with (q8/q4/q2 leave more VRAM for experts), as `--kv` of the runs that use it.
        #[arg(long, default_value = "f16", value_parser = ["f16", "q8", "q4", "q2", "turbo4", "turbo4-3", "turbo4-2", "turbo3", "turbo2", "turbo3-2"])]
        kv: String,
        #[command(flatten)]
        setup: CalibSetup,
        /// Accepted for symmetry with the other commands: calibration always runs on the GPU.
        #[arg(long, hide = true)]
        gpu: bool,
        /// Standalone MTP head GGUF, as `--mtp-model` of the runs: calibrate the drafts with it.
        #[arg(long)]
        mtp_model: Option<PathBuf>,
        /// Draft model (DFlash, EAGLE3 or a small model of the same vocabulary), as `--draft-model` of the runs:
        /// calibrate the drafts with it.
        #[arg(long)]
        draft_model: Option<PathBuf>,

        /// Hard cap on benchmark samples: the search stops when this many have been taken, or earlier when it has
        /// converged. One sample benchmarks the whole workload matrix (all --pp lengths of one task).
        #[arg(long, default_value_t = 24)]
        samples: usize,
        /// Benchmark repetitions inside each sample; their mean is used and run-to-run spread is reported.
        #[arg(long, default_value_t = 2, value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..))]
        reps: usize,
        /// Extra discarded run before each sample (off by default: it loads the model a second time).
        #[arg(long, default_value_t = 0)]
        warmup: usize,
        /// Prompt depths of the workload matrix, comma-separated.
        #[arg(long, value_delimiter = ',', default_value = "128,512,2048", value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..))]
        pp: Vec<usize>,
        /// Tokens greedily decoded per workload.
        #[arg(long, default_value_t = 64)]
        tg: usize,
        /// Prefill chunk sizes to search, comma-separated. [default: 256,512,1024,2048,4096]
        #[arg(long, value_delimiter = ',', value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..))]
        chunk_values: Option<Vec<usize>>,
        /// Extra task corpus: `user:PATH` (a prompt file), `coding` or `prose`. Repeatable.
        #[arg(long)]
        task: Vec<String>,
        /// Deterministic seed for the low-discrepancy coarse sweep and the search.
        #[arg(long, default_value_t = 1)]
        seed: u64,
        /// Print the derived knob space, workload matrix and sample plan, then exit without benchmarking.
        #[arg(long)]
        dry_run: bool,
        /// Per-sample time limit in seconds (0 = no limit). A timeout is recorded as a failed sample.
        #[arg(long, default_value_t = 0)]
        timeout: u64,
        /// Time limit of the search in minutes (0 = none): no sample starts after it, and the best point so far is
        /// written. The baseline comes before it.
        #[arg(long, default_value_t = 30)]
        minutes: u64,
        /// Keep the full benchmark report and sample trace in this directory.
        #[arg(long)]
        out: Option<PathBuf>,
        /// Sweep spec-type and draft settings for different tasks instead of tuning the engine knobs.
        #[command(subcommand)]
        sub: Option<CalibrateSub>,
    },
    /// Check that every Vulkan pipeline this model needs fits the device's `maxComputeSharedMemorySize`, naming the
    /// kernel, specialization, bytes needed and limit when one does not; exits non-zero on overflow. No model is
    /// loaded, no weight uploaded and no pipeline created: it is SPIR-V plus spec-constant arithmetic only.
    Check {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        backend: Option<String>,
        #[arg(long, default_value_t = 0)]
        device: usize,
    },
    /// Speed test: for each prompt length, prefill that many tokens of prose, then greedily decode `tg` more at that
    /// depth. Prints prefill and decode tok/s as mean (min-max) over `reps` runs. `--ctx` grows to fit.
    /// `--json-out PATH` also writes the same numbers as one `strata.bench.v1` JSON object plus a newline (`-` is
    /// rejected: stdout keeps the text block).
    Bench {
        #[arg(long)]
        model: PathBuf,
        /// Prompt lengths in tokens. Defaults to 512,4096 or 32,384 for Kaze-T1.
        #[arg(long, value_delimiter = ',', value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..))]
        pp: Vec<usize>,
        #[arg(long, default_value_t = 128)]
        tg: usize,
        #[arg(long, default_value_t = 3, value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..))]
        reps: usize,
        #[arg(long, value_parser = json_out_path)]
        json_out: Option<PathBuf>,
        /// Prefill this text file instead of the built-in paragraph (repeated when shorter than `--pp`). The built-in
        /// prose routes few experts; a real prompt shows what a first request costs.
        #[arg(long)]
        prompt_file: Option<PathBuf>,
        #[command(flatten)]
        engine: Engine,
    },
    /// Perplexity over a text file as llama-perplexity computes it: chunks of `ctx-len` tokens, each from an empty
    /// context, scored over their second half (the first half prefilled, the rest decoded token by token).
    /// `--kld-base` writes the log-probabilities in llama-perplexity's format, so
    /// `llama-perplexity -m MODEL --kl-divergence --kl-divergence-base FILE` compares llama.cpp's logits with these
    /// (KLD, top-token agreement and both perplexities) on the same tokens.
    Perplexity {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        file: PathBuf,
        #[arg(long, default_value_t = 512)]
        ctx_len: usize,
        /// Score only the first N chunks.
        #[arg(long)]
        chunks: Option<usize>,
        #[arg(long)]
        kld_base: Option<PathBuf>,
        #[command(flatten)]
        engine: Engine,
    },
    /// Ask for the model, the mode and the main settings in the terminal, then run the command they make.
    Interface {
        /// Folder of .gguf models to list, as `--models-dir` of `serve`.
        #[arg(long)]
        models_dir: Option<PathBuf>,
    },
    /// Text generation (the GGUF's general.sampling defaults, greedy if it has none or with --temp 0).
    Generate {
        #[arg(long)]
        model: PathBuf,
        /// Prompt text ("-" reads stdin; long prompts exceed the 128 KiB argument limit).
        #[arg(long)]
        prompt: String,
        #[arg(short, default_value_t = 32)]
        n: usize,
        /// Image path, data URL or http(s) URL (repeatable). Each is inserted where the prompt has `<image>`;
        /// without placeholders all images are prepended. Needs --mmproj (or a sibling mmproj next to the model).
        #[arg(long, action = clap::ArgAction::Append)]
        image: Vec<String>,
        /// Video file (one per run, not with --image); goes where the prompt has `<video>`, else before it. Needs
        /// --mmproj and a qwen3vl_merger projector.
        #[arg(long)]
        video: Option<PathBuf>,
        #[command(flatten)]
        engine: Engine,
    },
}

/// `rustingstrata calibrate spec …`: sweep speculative-decoding settings per task.
#[derive(Subcommand, Clone, Debug)]
enum CalibrateSub {
    /// Measure every combination of spec type, draft count and n-gram size on each task corpus, and store the best
    /// per task in the calibration file. Inkling 2 uses these with (or instead of) a DSpark draft; the main engine
    /// combines them with its MTP head.
    Spec {
        /// The model to sweep (a folder is not accepted: the sweep writes one calibration file).
        #[arg(long)]
        model: PathBuf,
        /// Tasks: `prose`, `coding`, `user:PATH` (a prompt file). Repeatable.
        #[arg(long, value_delimiter = ',', default_value = "prose,coding")]
        tasks: Vec<String>,
        /// Spec types: none, suffix, ngram-simple, ngram-map-k, ngram-map-k4v, ngram-mod, ngram-cache.
        #[arg(long, value_delimiter = ',', default_value = "none,ngram-simple,ngram-mod,ngram-cache")]
        spec_types: Vec<String>,
        /// Maximum drafts verified per step.
        #[arg(long, value_delimiter = ',', default_value = "4,8,16")]
        draft_max: Vec<usize>,
        /// N-gram lookup key lengths.
        #[arg(long, value_delimiter = ',', default_value = "3,6,12")]
        ngram_n: Vec<usize>,
        /// MTP draft counts to combine with the lookup (main engine only).
        #[arg(long, value_delimiter = ',', default_value = "0,2")]
        mtp: Vec<usize>,
        #[arg(long)]
        draft_model: Option<PathBuf>,
        #[arg(long)]
        backend: Option<String>,
        #[arg(long, value_delimiter = ',', default_value = "0")]
        device: Vec<usize>,
        #[arg(long, default_value_t = 4096)]
        ctx: usize,
        #[arg(long, value_delimiter = ',')]
        vram_margin: Vec<String>,
        #[arg(long, value_parser = ["f16", "q8", "q4", "q2", "turbo4", "turbo4-3", "turbo4-2", "turbo3", "turbo2", "turbo3-2"], default_value = "f16")]
        kv: String,
        #[command(flatten)]
        setup: CalibSetup,
        #[arg(long, default_value_t = 512)]
        pp: usize,
        #[arg(long, default_value_t = 128)]
        tg: usize,
        #[arg(long, default_value_t = 3)]
        reps: usize,
        #[arg(long, default_value_t = 24)]
        samples: usize,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        dry_run: bool,
    },
}
// Print the version to stderr after every bench, so stdout stays parseable.
fn print_bench_build() {
    eprintln!("\nRustingStrata {}", env!("CARGO_PKG_VERSION"));
}

// Private exit status for a calibration bench child. Preserve the typed GPU error
// across the process boundary without matching a filename or log message.
const BENCH_GPU_LOST: i32 = 73;

fn main() {
    no_power_throttling();
    let r = start();
    // The shared device lives in a static. Join its Vulkan driver workers before process
    // teardown unloads the shader compiler, including when a command returns an error.
    rusting_strata::tensor::mat::dev_free();
    if let Some(line) = rusting_strata::cpu::worker::tail_skip_report() { say!("{line}"); }
    if let Err(e) = r {
        say!("error: {e:#}");
        if calibration_run() && http::gpu_dead(&e) {
            std::process::exit(BENCH_GPU_LOST);
        }
        std::process::exit(1);
    }
}

/// Windows 11 runs a process whose console window is not in front in "efficiency mode" (EcoQoS): lower clocks,
/// efficiency cores and coarse timers, so decode slowed down whenever the terminal was in the background. Opt out
/// of execution speed throttling and of the timer resolution being ignored.
#[cfg(windows)]
fn no_power_throttling() {
    #[repr(C)]
    struct State { version: u32, control: u32, state: u32 }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
        fn SetProcessInformation(p: *mut core::ffi::c_void, class: i32, info: *mut core::ffi::c_void, size: u32) -> i32;
    }
    // ProcessPowerThrottling = 4; PROCESS_POWER_THROTTLING_EXECUTION_SPEED 1 | IGNORE_TIMER_RESOLUTION 4, state 0 = off.
    // Fails harmlessly before Windows 10 1709 (execution speed) and Windows 11 (timer resolution).
    let mut s = State { version: 1, control: 1 | 4, state: 0 };
    if unsafe { SetProcessInformation(GetCurrentProcess(), 4, (&raw mut s).cast(), size_of::<State>() as u32) } == 0 {
        s.control = 1;
        unsafe { SetProcessInformation(GetCurrentProcess(), 4, (&raw mut s).cast(), size_of::<State>() as u32) };
    }
}
#[cfg(not(windows))]
fn no_power_throttling() {}

/// The command line, with `--preset` on every command (`expand_preset` has read it).
/// The last of a repeated option wins, so a launch script's defaults can be overridden.
fn cli_command() -> clap::Command {
    <Cli as clap::CommandFactory>::command().mut_subcommands(|c| c.args_override_self(true).arg(clap::Arg::new("preset").long("preset").value_name("FILE")
        .help("Read flags from FILE (`name = value` lines, named like the flags); flags given here win")))
}

fn verbose_requested(m: &clap::ArgMatches) -> bool {
    m.try_get_one::<bool>("verbose").ok().flatten() == Some(&true)
        || m.subcommand().is_some_and(|(_, sub)| verbose_requested(sub))
}

#[test]
fn verbose_is_known_before_loading_a_model() {
    for args in [vec!["serve", "--verbose"], vec!["generate", "--model", "unused.gguf", "--prompt", "test", "--verbose"]] {
        let m = cli_command().try_get_matches_from(std::iter::once("rustingstrata").chain(args)).unwrap();
        assert!(verbose_requested(&m));
    }
    assert!(!verbose_requested(&cli_command().try_get_matches_from(["rustingstrata", "serve"]).unwrap()));
}

fn start() -> anyhow::Result<()> {
    let (args, router) = expand_router(std::env::args_os().collect())?;
    if let Some(r) = router { let _ = ROUTER.set(r); }
    let m = cli_command().get_matches_from(expand_preset(args)?);
    // Own decoders bypass Engine::runner. Enable diagnostics before the loader and worker threads start.
    if verbose_requested(&m) {
        settings::update(|s| s.verbose = true);
    }
    if let Some((_, sm)) = m.subcommand() && let Ok(Some(&n)) = sm.try_get_one::<usize>("ctx")
        && sm.value_source("ctx") == Some(clap::parser::ValueSource::CommandLine) {
        rusting_strata::CTX.store(n, std::sync::atomic::Ordering::Relaxed);
    }
    if let Some((_, sm)) = m.subcommand() && sm.value_source("device") == Some(clap::parser::ValueSource::CommandLine) {
        DEVICE_GIVEN.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    // Read by `Gguf::open`, which every command calls before it looks at its engine flags.
    if let Some((_, sm)) = m.subcommand()
        && let Some(p) = [Some(sm), sm.subcommand().map(|x| x.1)].into_iter().flatten().find_map(|a| a.try_get_one::<PathBuf>("ple").ok().flatten()) {
        settings::update(|s| s.ple = Some(p.clone()));
    }
    let Some(cmd) = <Cli as clap::FromArgMatches>::from_arg_matches(&m).unwrap_or_else(|e| e.exit()).cmd else {
        // Started without arguments, as by a double click: keep the window open on an error so it can be read.
        let Some(Cmd::Serve { model, models_dir, router, default_model, addr, api_key, mcp, open, host, engine }) = Cli::parse_from(["rustingstrata", "serve", "--open"]).cmd else { unreachable!() };
        let r = run(Cmd::Serve { model, models_dir, router, default_model, addr, api_key, mcp, open, host, engine });
        if let Err(e) = &r {
            say!("error: {e:#}\npress Enter to close");
            let _ = std::io::stdin().read_line(&mut String::new());
            std::process::exit(1);
        }
        return r;
    };
    run(cmd)
}

fn run(cmd: Cmd) -> anyhow::Result<()> {
    // The CPU kernels are chosen at compile time. A build without AVX2 (RUSTFLAGS in the environment replaces
    // .cargo/config.toml's target-cpu=native) runs MoE experts that miss the VRAM cache about 10x slower (#44).
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    if std::arch::is_x86_feature_detected!("avx2") {
        say!("warning: this binary was built without AVX2 but this CPU has it: CPU work is about 10x slower. Rebuild with \
                   RUSTFLAGS=\"-C target-cpu=native\" (or x86-64-v3), or use a release binary.");
    }
    match cmd {
        Cmd::Stats => {
            let f = usage_file();
            let u = http::Usage::load(&f)?;
            if u.models.is_empty() { println!("no requests recorded yet in {}", f.display()); }
            else { print!("{}", u.table()); println!("({})", f.display()); }
        }
        Cmd::Update { check } => rusting_strata::app::update::run(check)?,
        Cmd::RpcWorker { model, addr, mut engine } => {
            rusting_strata::engine::overlap::configure(engine.overlap);
            anyhow::ensure!(engine.device.len() == 1, "rpc-worker uses one GPU");
            anyhow::ensure!(engine.rpc.is_empty(), "rpc-worker does not take --rpc");
            engine.gpu = true;
            engine.apply_args()?;
            let g = engine.open_model(&model)?;
            anyhow::ensure!(g.get("general.architecture").ok().and_then(|v| v.as_str()).is_none_or(|a| rusting_strata::models::qwen::runs(a)),
                "--rpc needs a Qwen-family model");
            let m = engine.load_inference_model(&g, None)?;
            rusting_strata::models::qwen::gpu::rpc::refuse(&m)?;
            let (k, v) = kv_types(&engine.kv)?;
            if let Some(n) = engine.threads.or_else(physical_cores) { global_pool(n); }
            rusting_strata::backend::set_margin_floor(engine.margin_given());
            let margin = vram_margins(&engine.margin_spec(), &engine.device)?[0] << 20;
            let types = rusting_strata::models::qwen::gpu::gpu_weight_types(&m.w.g);
            let (kind, dev) = (engine.backend.clone(), engine.device[0]);
            let open = || -> anyhow::Result<Box<dyn backend::Backend>> {
                let b = backend::open(kind.as_deref(), dev)?;
                b.preflight(&types, false)?;
                Ok(b)
            };
            let l = std::net::TcpListener::bind(&addr).with_context(|| format!("cannot listen on {addr}"))?;
            say!("listening on {}", l.local_addr()?);
            if !l.local_addr()?.ip().is_loopback() && rusting_strata::models::qwen::gpu::rpc::key().is_empty() {
                say!("warning: no --rpc-key, so anyone who can reach this port can use the GPU. Set the same key on both machines.");
            }
            let opts = rusting_strata::models::qwen::gpu::rpc::WorkerOpts { kv: format!("{k}/{v}"), llama_numerics: engine.llama_numerics,
                fixed_experts: engine.fixed_experts, vram_margin: margin };
            rusting_strata::models::qwen::gpu::rpc::serve_worker(&m, &open, &opts, l)?;
        }
        Cmd::Info { model } => {
            let g = Gguf::open(&model)?;
            if kazet::is(&g) {
                println!("Kaze-T1 {} (CPU)\n{}", g.get("kazet.variant")?.as_str().unwrap_or(""), g.get("kazet.model_json")?.as_str().context("kazet.model_json")?);
            } else { println!("{:#?}", ModelConfig::from_gguf(&g)?); }
            let mut hist = BTreeMap::<String, usize>::new();
            for t in g.tensors.values() {
                let name = if kazet::is(&g) && t.ty == 24 { "F8_E4M3FN".into() } else {
                    GgmlType::from_u32(t.ty).map(|ty| ty.name().to_string()).unwrap_or(format!("type{}", t.ty))
                };
                *hist.entry(name).or_default() += 1;
            }
            for (ty, n) in hist { println!("{n:5} {ty}"); }
        }
        Cmd::Score { model, input, mut engine } => {
            engine.apply_args()?;
            let text = if input == "-" {
                let mut s = String::new();
                std::io::stdin().read_to_string(&mut s)?;
                s
            } else {
                std::fs::read_to_string(&input)?
            };
            let v: serde_json::Value = serde_json::from_str(&text)?;
            let ids = |k: &str| -> anyhow::Result<Vec<u32>> {
                v[k].as_array().with_context(|| format!("missing {k}"))?
                    .iter().map(|x| x.as_u64().and_then(|x| u32::try_from(x).ok()).context("bad id")).collect()
            };
            let (prompt, cont) = (ids("prompt")?, ids("continuation")?);
            anyhow::ensure!(!prompt.is_empty() && !cont.is_empty(), "empty prompt or continuation");
            let g = engine.open_model(&model)?;
            let mut rows = (Vec::new(), Vec::new());
            scored(&engine, &g, &model, 0, &mut |m| {
                if let Some(&t) = prompt.iter().chain(&cont).find(|&&t| t as usize >= m.vocab()) {
                    anyhow::bail!("token id {t} out of range (vocabulary has {} tokens)", m.vocab());
                }
                let mut logits = m.prefill(&prompt)?;
                for i in 0..cont.len() {
                    if i > 0 { logits = m.step(cont[i - 1])?; }
                    let lse = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
                    let lse = lse + logits.iter().map(|x| (x - lse).exp()).sum::<f32>().ln();
                    rows.0.push(ops::argmax(&logits));
                    rows.1.push(ops::top_k(&logits, 5).into_iter().map(|j| (j, logits[j] - lse)).collect::<Vec<_>>());
                }
                Ok(())
            })?;
            let (argmax, top5) = rows;
            println!("{}", serde_json::json!({"argmax": argmax, "top5": top5}));
        }
        Cmd::Generate { model, prompt, n, image, video, mut engine } => {
            anyhow::ensure!(engine.rpc.is_empty() || (image.is_empty() && video.is_none()), "images do not work with --rpc");
            let (interval, pretty, graph) = engine.status_options()?;
            term::live(false, interval, pretty, graph);
            engine.apply_args()?;
            let g = engine.open(&model)?;
            let prompt = if prompt == "-" { let mut s = String::new(); std::io::stdin().read_to_string(&mut s)?; s } else { prompt };
            let video = video.map(|v| vision::video::check_local_path(&v.to_string_lossy())).transpose()?;
            let _live = term::Live::start();
            engine.before_load(&g);
            with_arch!(g.arch_name(), A => engine::generate::<A>(&g, &prompt, n, Attached { images: &image, video }, engine.own_opts(&model)?)).with_context(|| unknown(&g))??;
        }
        Cmd::Perplexity { model, file, ctx_len: n, chunks, kld_base, mut engine } => {
            engine.apply_args()?;
            let g = engine.open_model(&model)?;
            let tok = Tokenizer::from_gguf(&g)?;
            // ponytail: no BOS at chunk starts (llama-perplexity adds one where the vocabulary asks for it; Qwen does not)
            let ids = tok.encode(&std::fs::read_to_string(&file).with_context(|| format!("--file {}", file.display()))?)?;
            let n_chunk = (ids.len() / n).min(chunks.unwrap_or(usize::MAX));
            anyhow::ensure!(n >= 4 && n_chunk > 0, "{} tokens: need at least one chunk of --ctx-len {n} (>= 4)", ids.len());
            engine.ctx = engine.ctx.max(n);
            let mut out = kld_base.map(|p| std::fs::File::create(p).map(std::io::BufWriter::new)).transpose()?;
            let (mut nll, mut count, mut row) = (0f64, 0usize, Vec::new());
            scored(&engine, &g, &model, n, &mut |m| {
                let nv = m.vocab();
                if let Some(o) = &mut out {
                    o.write_all(b"_logits_")?;
                    for v in [n, nv, n_chunk] { o.write_all(&(v as u32).to_le_bytes())?; }
                    for &t in &ids[..n_chunk * n] { o.write_all(&t.to_le_bytes())?; }
                }
                let first = n / 2;
                for c in ids.chunks_exact(n).take(n_chunk) {
                    m.reset()?;
                    let mut logits = m.prefill(&c[..=first])?;
                    for i in first..n - 1 {
                        if i > first { logits = m.step(c[i])?; }
                        anyhow::ensure!(logits.len() == nv, "{} logits, vocabulary {nv}", logits.len());
                        nll += log_probs(&logits, c[i + 1], &mut row);
                        if let Some(o) = &mut out { for v in &row { o.write_all(&v.to_le_bytes())?; } }
                        count += 1;
                    }
                    eprint!("[{}]{:.4},", count / (n - 1 - first), (nll / count as f64).exp());
                }
                Ok(())
            })?;
            if let Some(o) = &mut out { o.flush()?; }
            println!("\nPPL = {:.4} over {n_chunk} chunks of {n} tokens ({count} scored)", (nll / count as f64).exp());
        }
        Cmd::Bench { model, pp, tg, reps, json_out, prompt_file, mut engine } => {
            engine.apply_args()?;
            // The benchmark's text repeats itself: copies would measure that.
            if engine.spec_type == "auto" { engine.spec_type = "none".into(); }
            if let Some(f) = &prompt_file {
                let text = std::fs::read_to_string(f).with_context(|| format!("--prompt-file {}", f.display()))?;
                anyhow::ensure!(!text.trim().is_empty(), "--prompt-file {} is empty", f.display());
                let _ = BENCH_TEXT.set(text);
            }
            let g = engine.open(&model)?;
            let pp = if !pp.is_empty() { pp } else if kazet::is(&g) { vec![32, 384] } else { vec![512, 4096] };
            let needed = pp.iter().max().unwrap().checked_add(tg).context("benchmark context overflow")?;
            // A --ctx below the test grows to fit it.
            engine.ctx = engine.ctx.max(needed);
            if rusting_strata::CTX.load(Relaxed) != 0 { rusting_strata::CTX.store(engine.ctx, Relaxed); }
            // After the context is final: the reserve is sized from the `--ctx` this run really uses.
            engine.before_load(&g);
            with_arch!(g.arch_name(), A => bench::<A>(&g, &model, &pp, tg, reps, json_out, &engine)).with_context(|| unknown(&g))??;
            // What the weight budget holds at the end: the VRAM peak less the desktop and this is what the
            // engine allocated outside the budget, the reserve `tensor::mat::reserve_for` has to leave.
            if let Some((_, slots, bytes)) = rusting_strata::tensor::mat::dev_info() {
                say!("gpu: {} MiB in the weight budget ({slots} expert slots), {} MiB of it left", bytes >> 20,
                    rusting_strata::tensor::mat::budget_left() >> 20);
            }
            print_bench_build();
        }
        Cmd::Calibrate { status_interval, pretty, graph, model, ctx, vram_margin, backend, device, split, kv, setup, lora, gpu: _, mtp_model, draft_model,
                         samples, reps, warmup, pp, tg, chunk_values, task, seed,
                         dry_run, timeout, minutes, out, sub } => {
            let interval = configured_status_interval(status_interval, pretty);
            term::live(false, interval, pretty, graph);
            use_kv(&kv)?;
            anyhow::ensure!(PRESET.get().is_none() || !model.as_ref().is_some_and(|m| m.is_dir()), "--preset holds the tuning of one model: give --model a file, not a folder");
            if !lora.is_empty() { say!("note: --lora is ignored by calibrate; calibration uses the base model"); }
            if split.is_some() { say!("note: --split is ignored by calibrate; measurements use the free-VRAM split"); }

            if let Some(CalibrateSub::Spec { model, tasks, spec_types, draft_max, ngram_n, mtp, draft_model, backend,
                                             device, ctx, vram_margin, kv, setup, pp, tg, reps, samples, seed, out, dry_run }) = sub {
                use_kv(&kv)?;
                let mut s = CalibSettings::new(model);
                s.extra = setup.args();
                s.backend = backend; s.device = device; s.vram_margin = vram_margin; s.kv = kv;
                s.ctx = ctx; s.tasks = tasks; s.spec_types = spec_types; s.draft_max = draft_max; s.ngram_n = ngram_n;
                s.mtp_values = mtp; s.pp = vec![pp]; s.tg = tg; s.reps = reps; s.samples = samples;
                s.seed = seed; s.out = out; s.dry_run = dry_run;
                s.aux = draft_model.map(|p| ("--draft-model", p));
                ensure_spec_defaults(&mut s);
                return calibrate_spec(&s);
            }

            let Some(model) = model else { anyhow::bail!("--model PATH is required (or use `calibrate spec --model PATH`)") };
            let mut settings = CalibSettings::new(model.clone());
            settings.backend = backend;
            settings.device = device;
            settings.vram_margin = vram_margin;
            settings.kv = kv;
            settings.extra = setup.args();
            if let Some(v) = chunk_values { settings.chunk_values = v; }
            settings.threads_values = threads_to_search(setup.threads, physical_cores());
            settings.ctx = ctx;
            settings.aux = draft_model.map(|p| ("--draft-model", p)).or_else(|| mtp_model.map(|p| ("--mtp-model", p)));
            settings.samples = samples; settings.reps = reps; settings.warmup = warmup; settings.pp = pp;
            settings.tg = tg; settings.tasks = task;
            settings.seed = seed; settings.dry_run = dry_run; settings.timeout = timeout; settings.minutes = minutes; settings.out = out;
            if settings.pp.is_empty() || settings.pp.iter().any(|&n| n == 0) { anyhow::bail!("--pp needs at least one positive prompt depth"); }
            if settings.samples == 0 { anyhow::bail!("--samples must be positive"); }
            if !model.is_dir() { return calibrate_v2(&settings); }
            let list = rusting_strata::server::http::list_models(&model);
            anyhow::ensure!(!list.is_empty(), "no .gguf models in {}", model.display());
            anyhow::ensure!(settings.aux.is_none(), "--mtp-model and --draft-model belong to one model: give --model a file");
            let mut failed = vec![];
            for (k, (id, path, _)) in list.iter().enumerate() {
                say!("calibrate {}/{}: {id}", k + 1, list.len());
                settings.model = path.clone();
                if let Err(e) = calibrate_v2(&settings) {
                    if http::gpu_dead(&e) { return Err(e); }
                    say!("calibrate {id}: failed: {e:#}");
                    failed.push(id.as_str());
                }
            }
            anyhow::ensure!(failed.is_empty(), "calibration failed for {}", failed.join(", "));
        }
        Cmd::Check { model, backend, device } => {
            let g = Gguf::open(&model)?;
            settings::update(|s| s.gpu = Some(false));
            println!("check: {} ok, {} tensors", with_arch!(g.arch_name(), A => <A as Arch>::check(&g)).with_context(|| unknown(&g))??, g.tensors.len());
            if !qwen::runs(g.arch_name()) { return Ok(()); }
            let types = rusting_strata::models::qwen::gpu::gpu_weight_types(&g);
            let b = backend::open(backend.as_deref(), device)?;
            if b.name() != "vulkan" {
                say!("check: the shared-memory preflight is Vulkan-only; nothing to check on {}", b.name());
                return Ok(());
            }
            b.preflight(&types, true)?;
        }
        Cmd::Interface { models_dir } => {
            println!("{}", term::paint(term::out(), "1", concat!("RustingStrata ", env!("CARGO_PKG_VERSION"))));
            // The models picked in earlier runs come first, the last one at the top (issue #82).
            let hist = rusting_strata::experts::slots::cache_dir().join("interface-models.txt");
            let old: Vec<PathBuf> = std::fs::read_to_string(&hist).unwrap_or_default().lines().map(PathBuf::from).filter(|p| p.is_file()).collect();
            let mut models: Vec<_> = old.iter().map(|p| {
                let name = p.file_name().map_or_else(|| p.to_string_lossy(), |n| n.to_string_lossy()).into_owned();
                (name, p.clone(), std::fs::metadata(p).map_or(0, |m| m.len()))
            }).collect();
            let found = http::list_models(&models_dir.clone().unwrap_or_else(models_dir_default)).into_iter().chain(http::cached_models());
            for m in found {
                let p = m.1.canonicalize().unwrap_or_else(|_| m.1.clone());
                if !models.iter().any(|x| x.1 == p) { models.push(m); }
            }
            let mut args = interface_args(&mut std::io::stdin().lock(), models, rusting_strata::backend::cuda::device_uuids().len())?;
            if let Ok(p) = std::path::Path::new(&args[2]).canonicalize() {
                let keep: Vec<_> = std::iter::once(&p).chain(old.iter().filter(|&o| *o != p)).take(10).map(|p| p.to_string_lossy()).collect();
                let _ = std::fs::create_dir_all(hist.parent().unwrap()).and_then(|_| std::fs::write(&hist, keep.join("\n") + "\n"));
            }
            if let Some(d) = models_dir.filter(|_| args[0] == "serve") { args.extend(["--models-dir".into(), d.to_string_lossy().into()]); }
            let shown: Vec<_> = args.iter().map(|a| if a.contains(' ') { format!("\"{a}\"") } else { a.clone() }).collect();
            println!("\n{} rustingstrata {}\n", term::paint(term::out(), "2", "running:"), shown.join(" "));
            // The same process image runs the command, so it behaves as if it were typed.
            let mut cmd = std::process::Command::new(std::env::current_exe()?);
            cmd.args(&args);
            #[cfg(unix)]
            return Err(std::os::unix::process::CommandExt::exec(&mut cmd).into());
            #[cfg(not(unix))]
            std::process::exit(cmd.status()?.code().unwrap_or(1));
        }
        Cmd::Chat { model, system, n, image, video, mut engine } => {
            let _ = kv_types(&engine.kv)?;
            let (interval, pretty, graph) = engine.status_options()?;
            term::live(false, interval, pretty, graph);
            engine.apply_args()?;
            let g = engine.open(&model)?;
            let video = video.map(|v| vision::video::check_local_path(&v.to_string_lossy())).transpose()?;
            let _live = term::Live::start();
            engine.before_load(&g);
            with_arch!(g.arch_name(), A => engine::chat::<A>(&g, system, n, Attached { images: &image, video }, engine.own_opts(&model)?)).with_context(|| unknown(&g))??;
        }
        Cmd::Serve { model, models_dir, router, default_model, addr, api_key, mcp, open, host, mut engine } => {
            settings::update(|s| {
                s.update_check = host.no_update_check.then_some(false);
                s.private_image_urls = host.allow_private_image_urls;
                s.sandbox_image = host.sandbox_image.clone();
                s.sandbox_net = host.sandbox_net;
            });
            rusting_strata::app::update::notice();
            let (interval, pretty, graph) = engine.status_options()?;
            let _server_status = term::server_status(interval, pretty, graph);
            engine.apply_args()?;
            anyhow::ensure!(host.auto_unload != Some(0), "--auto-unload must be at least 1 second");
            engine.parallel = host.parallel;
            // Before the model is loaded: a slot count outside 1..=255 is an invalid request, not a downgrade.
            anyhow::ensure!((1..=255).contains(&engine.parallel), "--parallel {}: 1 to 255 slots", engine.parallel);
            let dir = models_dir.unwrap_or_else(models_dir_default);
            // `--router`: find each model's file, downloading what is not on disk, before the server listens.
            let mut routed = Vec::new();
            let mut load = None;
            if router.is_some() && let Some(RouterFile { path: file, entries }) = ROUTER.get() {
                for r in entries {
                    let mut e = r.engine.clone();
                    e.parallel = host.parallel;
                    let _ = kv_types(&e.kv).with_context(|| format!("{}: [{}]", file.display(), r.alias))?;
                    let path = resolve_model(&r.model, file.parent().unwrap_or(Path::new("")), &dir).with_context(|| format!("{}: [{}]", file.display(), r.alias))?;
                    say!("router: {} = {}", r.alias, path.display());
                    routed.push(Routed { alias: r.alias.clone(), path, engine: e, ctx_given: r.ctx_given, device_given: r.device_given, forced: r.forced.clone() });
                }
                if let Some(m) = &default_model {
                    let p = default_target(m, &routed, file.parent().unwrap_or(Path::new("")), &dir)
                        .with_context(|| format!("{}: default-model = {m}", file.display()))?;
                    say!("router: default-model = {}", p.path.display());
                    load = Some(p);
                }
            }
            let routed = std::sync::Arc::new(routed);
            let api_key = api_key.as_deref().map(secret).transpose().context("--api-key")?;
            let no_webui = host.no_webui;
            let mut keys_time = host.api_keys.as_ref().and_then(|f| std::fs::metadata(f).and_then(|m| m.modified()).ok());
            let users = match &host.api_keys {
                Some(f) => http::Keys::parse(&std::fs::read_to_string(f).with_context(|| format!("reading {}", f.display()))?)
                    .with_context(|| format!("in {}", f.display()))?,
                None => vec![],
            };
            anyhow::ensure!(!users.iter().any(|u| api_key.as_ref() == Some(&u.1)), "the admin key is also a customer key");
            // An empty key file would leave the server open to anyone.
            anyhow::ensure!(host.api_keys.is_none() || !users.is_empty() || api_key.is_some(), "the key file has no keys");
            let keys = std::sync::Arc::new(std::sync::RwLock::new(http::Keys { admin: api_key, users }));
            // Beside the default models folder (its parent), whatever --models-dir says.
            let mcp = mcp.unwrap_or_else(|| models_dir_default().with_file_name("mcp.json"));
            // The page's chats (`chats/`) and the sandbox's files (`workspaces/`) go beside the MCP file.
            let store = std::sync::Arc::new(mcp.parent().map_or_else(PathBuf::new, PathBuf::from));
            let hub = std::sync::Arc::new(rusting_strata::server::mcp::Hub::new(mcp));
            let keys_file = host.api_keys.clone();
            let usage = match &host.usage_log {
                Some(f) => Some(std::sync::Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(f)
                    .with_context(|| format!("opening {}", f.display()))?)),
                None => None,
            };
            if !host.cors_origin.is_empty() { let _ = http::CORS_ORIGINS.set(host.cors_origin.clone()); }
            let max_waiting = host.max_waiting.map_or(usize::MAX, |n| n.max(1));
            anyhow::ensure!(host.max_per_key != Some(0), "--max-per-key must be at least 1");
            anyhow::ensure!(host.max_body >= 1, "--max-body must be at least 1 MiB");
            let max_body = host.max_body.checked_mul(1 << 20).context("--max-body is too large")?;
            let url = format!("http://{addr}/");
            let listener = match TcpListener::bind(&addr) {
                Err(e) if open && e.kind() == std::io::ErrorKind::AddrInUse => { open_browser(&url); return Ok(()); }
                l => l?,
            };
            // Connections are read on their own threads, so a client that is slow to send its request does not hold
            // up the others; complete requests run one at a time, in arrival order.
            let (tx, rx) = std::sync::mpsc::channel();
            let open_conns = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let waiting = open_conns.clone();
            let stats = std::sync::Arc::new(std::sync::Mutex::new(http::Stats::default()));
            let (st, k, t0) = (stats.clone(), keys.clone(), Instant::now());
            let extra = std::sync::Arc::new(std::sync::Mutex::new(load.iter().filter(|m| m.section.is_none()).map(|m| m.path.clone()).collect::<Vec<_>>()));
            let offer = std::sync::Arc::new((dir.clone(), model.clone(), extra.clone(), routed.clone()));
            let (per_key, held) = (host.max_per_key, http::Open::default());
            let stop = on_sigterm();
            // SIGTERM (systemctl stop or restart): new requests get 503, the requests accepted before it finish, then
            // the server exits. The model thread does that itself, after saving the expert profile (`Serving::stopped`);
            // this thread covers a server with no model or one loading. Two looks 0.2 s apart cover a connection counted
            // just before the signal, and the model thread gets 3 s to save first.
            let oc = open_conns.clone();
            std::thread::spawn(move || loop {
                std::thread::sleep(Duration::from_millis(200));
                if !stop.load(Relaxed) { continue; }
                let n = oc.load(Relaxed);
                if n == 0 { std::thread::sleep(Duration::from_millis(200)); if oc.load(Relaxed) == 0 { std::thread::sleep(Duration::from_secs(3)); say!("stopped"); std::process::exit(0); } }
                else { say!("stopping: {n} requests to finish"); std::thread::sleep(Duration::from_secs(5)); }
            });
            std::thread::spawn(move || for (i, conn) in listener.incoming().enumerate() {
                let mut c = match conn { Ok(c) => c, Err(e) => { say!("request {i}: {e:#}"); continue } };
                // The peer of a connection that fails before its request is read: a probe or a scanner, not the
                // client, and `netstat -ano` maps the port to the process that opened it.
                let peer = c.peer_addr().map(|p| p.to_string()).unwrap_or_else(|_| "?".into());
                if stop.load(Relaxed) {
                    let b = json!({"error": {"message": "server is stopping, retry later", "type": "overloaded_error"}}).to_string();
                    let _ = c.set_write_timeout(Some(Duration::from_secs(5)));
                    let _ = write!(c, "HTTP/1.1 503 Service Unavailable\r\nRetry-After: 5\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}", b.len());
                    let _ = c.shutdown(std::net::Shutdown::Write);
                    continue;
                }
                // ponytail: one cap on connections read or queued (each may hold an 8 MB body), not one per key.
                if open_conns.fetch_add(1, Relaxed) >= max_waiting {
                    open_conns.fetch_sub(1, Relaxed);
                    say!("request {i}: {max_waiting} requests already waiting, answered 503");
                    let b = json!({"error": {"message": "server busy, retry later", "type": "overloaded_error"}}).to_string();
                    let _ = c.set_write_timeout(Some(Duration::from_secs(5)));
                    let _ = write!(c, "HTTP/1.1 503 Service Unavailable\r\nRetry-After: 2\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}", b.len());
                    let _ = c.shutdown(std::net::Shutdown::Write);
                    continue;
                }
                // A changed key file takes effect from the next request; one that does not parse keeps the old keys.
                if let Some(f) = &keys_file && let Ok(t) = std::fs::metadata(f).and_then(|m| m.modified()) && Some(t) != keys_time {
                    keys_time = Some(t);
                    let mut kw = k.write().unwrap();
                    match std::fs::read_to_string(f).map_err(Into::into).and_then(|t| http::Keys::parse(&t)) {
                        Ok(u) if u.iter().any(|u| kw.admin.as_ref() == Some(&u.1)) => say!("{}: an API key matches the admin key, keeping the old keys", f.display()),
                        // An empty file (or one caught mid-write) would leave the server open.
                        Ok(u) if u.is_empty() && kw.admin.is_none() => say!("{}: no keys, keeping the old keys", f.display()),
                        Ok(u) => { say!("{}: {} keys", f.display(), u.len()); kw.users = u; }
                        Err(e) => say!("{}: {e:#}, keeping the old keys", f.display()),
                    }
                }
                let (tx, oc, st, k, held, hub, offer, store) = (tx.clone(), open_conns.clone(), st.clone(), k.clone(), held.clone(), hub.clone(), offer.clone(), store.clone());
                std::thread::spawn(move || {
                    // The guard of the MCP, sandbox and chat routes (see below). `local`: without keys only this
                    // computer, not through a proxy; `tools_ok`: that, an admin key, and JSON for a
                    // POST. It also decides who may send the larger bodies of a saved chat or a sandbox file.
                    let local = |r: &http::Request| k.read().unwrap().any()
                        || (c.peer_addr().is_ok_and(|p| p.ip().to_canonical().is_loopback()) && !r.proxied && http::loopback_host(&r.host));
                    let tools_ok = |r: &http::Request| local(r) && (r.method == "GET" || r.json)
                        && k.read().unwrap().who(&r.auth).is_some_and(|w| w.admin);
                    let q = c.set_write_timeout(Some(Duration::from_secs(30))).map_err(Into::into)
                        .and_then(|_| http::read_request_limited(&mut BufReader::new(http::Deadline::new(&c, Instant::now() + http::REQUEST_TIME)), max_body, &tools_ok));
                    let reply = |v: serde_json::Value, status: &str| {
                        let b = v.to_string();
                        let _ = write!(&c, "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nCache-Control: no-store\r\nContent-Length: {}\r\nConnection: close\r\n{cors}\r\n{b}", b.len(), cors = http::cors(&c));
                        oc.fetch_sub(1, Relaxed);
                    };
                    // `--cors-origin`: every response head carries the CORS lines, and a browser's preflight is
                    // answered before the key check (it carries no key); the request after it still needs the key.
                    if let Ok(r) = &q { http::cors_keep(&c, r); }
                    if let Ok(r) = &q && r.method == "OPTIONS" && http::CORS_ORIGINS.get().is_some() {
                        let _ = http::cors(&c);
                        let _ = write!(&c, "HTTP/1.1 204 No Content\r\n{}Content-Length: 0\r\nConnection: close\r\n\r\n", http::cors_lines(&r.origin, &r.cors_headers));
                        oc.fetch_sub(1, Relaxed);
                        return;
                    }
                    // For load balancers: no key, and an answer while a reply is generated.
                    if let Ok(r) = &q && r.method == "GET" && r.path == "/health" {
                        let (model, loading, slots, unloaded, name, max_context) = { let g = st.lock().unwrap();
                            (g.model.is_some() && !g.loading, g.loading, g.slots, g.unloaded,
                             g.model.clone().unwrap_or_else(|| g.file.clone()), g.ctx) };
                        let waiting = oc.load(Relaxed) - 1;
                        // A model that `--auto-unload` freed still answers chats (after its load), so it is "ok".
                        return if unloaded { reply(json!({"status": "ok", "service": "rustingstrata", "model": name, "max_context": max_context, "unloaded": true, "waiting": waiting}), "200 OK") }
                            else if model { reply(json!({"status": "ok", "service": "rustingstrata", "model": name, "max_context": max_context, "waiting": waiting, "slots": slots}), "200 OK") }
                            else { reply(json!({"status": if loading { "loading" } else { "no model" }}), "503 Service Unavailable") };
                    }
                    // The page's side panel is answered here, so it stays current while a reply is generated or a
                    // model loads. A bad key falls through to `handle`, which refuses it.
                    if let Ok(r) = &q && r.method == "GET" && matches!(r.path.as_str(), "/api/stats" | "/metrics") && let k = k.read().unwrap().clone()
                        && k.who(&r.auth).is_some_and(|w| w.admin) {
                        if r.path == "/metrics" {
                            let b = st.lock().unwrap().prometheus(oc.load(Relaxed) - 1, t0.elapsed().as_secs());
                            let _ = write!(&c, "HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4\r\nCache-Control: no-store\r\nContent-Length: {}\r\nConnection: close\r\n{cors}\r\n{b}", b.len(), cors = http::cors(&c));
                            oc.fetch_sub(1, Relaxed);
                            return;
                        }
                        let mut g = st.lock().unwrap();
                        g.refresh_live();
                        let mut v = json!(*g);
                        drop(g);
                        (v["system"], v["uptime_s"]) = (http::system(), t0.elapsed().as_secs().into());
                        return reply(v, "200 OK");
                    }
                    // MCP tools, the sandbox and the stored chats of the page (one guard for all three). Answered here:
                    // a tool or a command can run for minutes and must not hold the model's queue. The checks are those
                    // of `handle`: admin, and JSON for a POST (a form post from another site needs no
                    // CORS preflight, a JSON one does and gets no answer). A request that fails one falls through to
                    // `handle`, which refuses it.
                    // Without keys only this computer may use them: on `--addr 0.0.0.0` a tool call from the network
                    // would otherwise need nothing. Behind a reverse proxy or a tunnel on
                    // this computer every peer is loopback, so a proxy's header or a Host that is not a loopback
                    // name is refused too. A proxy that sends neither cannot be told apart from a local browser:
                    // The README says to set a key there.
                    if let Ok(r) = &q && let route = r.path.split('?').next().unwrap_or_default()
                        && (matches!((r.method.as_str(), route), ("GET", "/api/mcp") | ("POST", "/api/mcp/reload" | "/api/mcp/call"))
                            || rusting_strata::server::sandbox::route(&r.method, route) || rusting_strata::server::chats::route(&r.method, route)) {
                        if !local(r) {
                            return reply(json!({"error": {"message": "tools and saved chats need an API key (--api-key) for requests from another computer or through a proxy", "type": "forbidden"}}), "403 Forbidden");
                        }
                        if tools_ok(r) {
                            if rusting_strata::server::chats::route(&r.method, route) {
                                let (status, v) = rusting_strata::server::chats::answer(&store, &r.method, &r.path, &r.body);
                                return reply(v, status);
                            }
                            if rusting_strata::server::sandbox::route(&r.method, route) {
                                if route == "/api/sandbox/run" { say!("request {i}: run a command"); }
                                if route == "/api/sandbox/setup" { say!("request {i}: making the sandbox image, this takes minutes"); }
                                let (status, head, b) = rusting_strata::server::sandbox::answer(&store, &r.method, &r.path, &r.body, &|| http::gone(&c));
                                if status.starts_with('5') { say!("request {i}: {}", serde_json::from_slice::<serde_json::Value>(&b).unwrap_or_default()["error"]["message"].as_str().unwrap_or(status)); }
                                let _ = write!(&c, "HTTP/1.1 {status}\r\n{head}Cache-Control: no-store\r\nContent-Length: {}\r\nConnection: close\r\n{cors}\r\n", b.len(), cors = http::cors(&c));
                                let _ = c.write_all(&b);
                                oc.fetch_sub(1, Relaxed);
                                return;
                            }
                            if route != "/api/mcp/call" { return reply(hub.list(r.method == "POST"), "200 OK"); }
                            let v: serde_json::Value = serde_json::from_slice(&r.body).unwrap_or_default();
                            let (server, tool) = (v["server"].as_str().unwrap_or_default(), v["tool"].as_str().unwrap_or_default());
                            say!("request {i}: mcp {server} {tool}");
                            return match hub.call(server, tool, if v["arguments"].is_object() { v["arguments"].clone() } else { json!({}) }) {
                                Ok(v) => reply(v, "200 OK"),
                                Err(e) => { say!("request {i}: mcp {server} {tool}: {e:#}"); reply(json!({"error": {"message": format!("{e:#}"), "type": "server_error"}}), "502 Bad Gateway") }
                            };
                        }
                    }
                    // A malformed request, a wrong key, the page and the model list are answered here, not in the queue,
                    // where without `--parallel` they would wait for the reply being generated (`handle` checks the key
                    // again: the keys may change meanwhile). The page holds no secret, so it loads without the key (it
                    // asks for it).
                    let who = q.as_ref().ok().and_then(|r| k.read().unwrap().who(&r.auth));
                    match &q {
                        Err(e) => {
                            say!("request {i} from {peer}: {e:#}");
                            let (status, cors, drain_cap) = match e.downcast_ref::<http::BodyTooLarge>() {
                                Some(big) => ("413 Content Too Large", http::cors_lines(&big.origin, ""), big.limit.saturating_mul(2).clamp(http::DRAIN_BYTES, 512 << 20)),
                                None => ("400 Bad Request", String::new(), http::DRAIN_BYTES),
                            };
                            let b = json!({"error": {"message": format!("{e:#}"), "type": "invalid_request_error"}}).to_string();
                            let resp = format!(
                                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nCache-Control: no-store\r\nContent-Length: {}\r\nConnection: close\r\n{cors}\r\n{b}",
                                b.len()
                            );
                            if c.write_all(resp.as_bytes()).is_ok() && e.downcast_ref::<std::io::Error>().is_none() {
                                let _ = c.flush();
                                http::drain_before_close(&c, drain_cap, http::DRAIN_TIME, http::DRAIN_IDLE);
                            } else {
                                let _ = c.shutdown(std::net::Shutdown::Write);
                            }
                            oc.fetch_sub(1, Relaxed);
                            return;
                        }
                        Ok(r) if r.method == "GET" && r.path == "/" && !no_webui => {
                            let _ = write!(&c, "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nX-Frame-Options: DENY\r\nContent-Security-Policy: frame-ancestors 'none'\r\nContent-Length: {}\r\nConnection: close\r\n{cors}\r\n{PAGE}", PAGE.len(), cors = http::cors(&c));
                            oc.fetch_sub(1, Relaxed);
                            return;
                        }
                        // The KaTeX files of the page (math in replies), under /katex/ with the same checks as the page.
                        // The files never change with the server running, so the browser may keep them.
                        Ok(r) if r.method == "GET"
                            && let Some(file) = r.path.strip_prefix("/katex/")
                            && let Some((_, ty, b)) = http::KATEX.iter().find(|&(n, _, _)| *n == file) => {
                            let _ = write!(&c, "HTTP/1.1 200 OK\r\nContent-Type: {ty}\r\nCache-Control: max-age=31536000, immutable\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", b.len());
                            let _ = c.write_all(b);
                            oc.fetch_sub(1, Relaxed);
                            return;
                        }
                        Ok(_) if who.is_none() =>
                            return reply(json!({"error": {"message": "missing or wrong API key", "type": "invalid_api_key"}}), "401 Unauthorized"),
                        // Clients list the models often; a model still loading is listed, as its chats wait for the load.
                        Ok(r) if r.method == "GET" && r.path.split('?').next() == Some("/v1/models") => {
                            let created = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0, |d| d.as_secs());
                            let (m, file, n_ctx, n_ctx_train, efforts) = {
                                let state = st.lock().unwrap();
                                (state.model.clone(), state.file.clone(), state.ctx, state.ctx_train, state.efforts.clone())
                            };
                            let mut data: Vec<_> = m.iter().map(|id| json!({
                                "id": id, "object": "model", "created": created, "owned_by": "strata",
                                "reasoning_efforts": efforts,
                                "meta": {"n_ctx": n_ctx, "n_ctx_train": n_ctx_train, "reasoning_effort": efforts}
                            })).collect();
                            // An admin key also sees the other models the server offers, by file name: a chat request
                            // that names one loads it (`Serving::other`). Customer keys may not load models.
                            // ponytail: the folders are read for every list; cache the names if a client polls hard.
                            if who.as_ref().is_some_and(|w| w.admin) {
                                let mut seen: Vec<String> = m.into_iter().collect();
                                for (id, p, _) in offered(&offer.0, offer.1.as_ref(), &offer.2.lock().unwrap(), &offer.3) {
                                    let id = if p.section.is_some() { id } else {
                                        let id = stem(&p.path);
                                        if id == file { continue; }
                                        id
                                    };
                                    if !seen.contains(&id) { data.push(json!({"id": id, "object": "model", "created": created, "owned_by": "strata"})); seen.push(id); }
                                }
                            }
                            return reply(json!({"object": "list", "data": data}), "200 OK");
                        }
                        // llama-server's server properties: clients with a llama.cpp provider (maki, issue #131) read
                        // the context length here.
                        Ok(r) if r.method == "GET" && r.path.split('?').next() == Some("/props") => {
                            let state = st.lock().unwrap();
                            let alias = state.model.clone().unwrap_or_else(|| state.file.clone());
                            let b = json!({"role": "model", "model_alias": alias, "model_path": state.file, "total_slots": state.slots.max(1),
                                "default_generation_settings": {"n_ctx": state.ctx, "params": {}}, "n_ctx_train": state.ctx_train,
                                "build_info": concat!("rustingstrata ", env!("CARGO_PKG_VERSION"))});
                            drop(state);
                            return reply(b, "200 OK");
                        }
                        // `GET /slots` (gputaskman polls it) is answered here from the model thread's last snapshot, so it can answer during prefill.
                        Ok(r) if r.method == "GET" && r.path.split('?').next() == Some("/slots") => {
                            let (status, body) = {
                                let mut st = st.lock().unwrap();
                                if st.slot_list.len() == 1 && st.state == "reading" {
                                    st.refresh_live();
                                    let read = st.live_prompt_read;
                                    st.slot_list[0].advance(read);
                                }
                                http::inline_slots_reply(&st, who.as_ref())
                            };
                            return reply(body, status);
                        }
                        _ => {}
                    }
                    // A customer key over `--max-per-key` is refused here, before it takes a place in the queue.
                    let hold = match (who.as_ref(), per_key) {
                        (Some(w), Some(cap)) if !w.admin => match http::Hold::take(&held, w.id, cap) {
                            Some(h) => Some(h),
                            None => {
                                say!("request {i}: {} already has {cap} requests open, answered 429", w.name);
                                let b = json!({"error": {"message": format!("this key already has {cap} requests open, retry later"), "type": "rate_limit_error"}}).to_string();
                                let _ = write!(&c, "HTTP/1.1 429 Too Many Requests\r\nRetry-After: 1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n{cors}\r\n{b}", b.len(), cors = http::cors(&c));
                                oc.fetch_sub(1, Relaxed);
                                return;
                            }
                        },
                        _ => None,
                    };
                    // A streamed chat for a model that answers one request at a time gets its head while it waits.
                    let mut q = q;
                    if let Ok(r) = &mut q && st.lock().unwrap().own && r.method == "POST" && r.path == "/v1/chat/completions" && who.is_some()
                        && serde_json::from_slice::<serde_json::Value>(&r.body).is_ok_and(|v| v["stream"] == true) {
                        r.queued = http::Queued::start(&c).ok();
                    }
                    let _ = tx.send((c, q, i, hold));
                });
            });
            let s = Serving { rx: rx.into(), waiting, stop, keys, usage, max_tokens: host.max_tokens.unwrap_or(usize::MAX), dir, model: model.clone(), extra,
                dl: Default::default(), stats, opts: Default::default(), idle: host.auto_unload.map(Duration::from_secs).into(), asleep: Default::default(), parked: Default::default(), alias: host.alias,
                slot_dir: host.slot_save_path, routed, base: engine.clone() };
            // The model to load next and the /api/load request waiting for the outcome (none for --model).
            let mut next = model.map(ModelTarget::file).or(load).map(|p| (p, None));
            // `--ple`: the table of a model with none of its own and none chosen on the page.
            let ple0 = settings::get().ple.clone();
            // Whether `--device` was named, on the command line or by a load from the page.
            let mut device_given = DEVICE_GIVEN.load(Relaxed);
            // `--threads`, which sizes rayon's global pool: the page's `threads` 0 takes it back.
            let threads0 = engine.threads;
            // `--router`: `--ctx` as given on the command line or above the first section.
            let ctx0 = rusting_strata::CTX.load(Relaxed);
            say!("listening on {} (models folder: {})", term::hl(&url), s.dir.display());
            // Chats wait while a model loads; the page shows at once.
            if open { open_browser(&url); }
            loop {
                let (target, mut w) = match next.take() {
                    Some(x) => x,
                    None => match s.serve(None, &engine) {
                        // Another model replaces the one `--auto-unload` freed.
                        Next::Load(p, w) => { *s.asleep.lock().unwrap() = None; (p, Some(w)) }
                        Next::Wake(p) => (p, None),
                        Next::Unload(w) => {
                            let model = s.asleep.lock().unwrap().as_ref().map(|(t, _)| s.name(t));
                            send_unload_reply(w, model.as_deref());
                            continue;
                        }
                        _ => return Ok(()),
                    },
                };
                let p = &target.path;
                // The page's load options stay for later loads; a load that fails takes the old ones back.
                let (old, old_ctx, old_given) = (engine.clone(), rusting_strata::CTX.load(Relaxed), device_given);
                let o = s.opts.lock().unwrap().take();
                // `--router`: each load starts from its model's flags (its section over the shared ones), or from the shared ones and the command line for
                // a model without a section; this load's options from the page go on top. The page's projector choices stay.
                let mut prep = Ok(());
                if !s.routed.is_empty() {
                    let r = target.route(&s.routed);
                    let aux = std::mem::take(&mut engine.aux);
                    engine = r.map_or_else(|| s.base.clone(), |r| r.engine.clone());
                    engine.aux = aux;
                    device_given = r.map_or_else(|| DEVICE_GIVEN.load(Relaxed), |r| r.device_given);
                    rusting_strata::CTX.store(r.map_or(ctx0, |r| if r.ctx_given { r.engine.ctx } else { 0 }), Relaxed);
                }
                if prep.is_ok() && !o.is_null() {
                    prep = engine.with(&o).and_then(|next_e| {
                        engine = next_e;
                        if o["threads"] == 0 { engine.threads = threads0; }
                        // The models outside the main engine read their limit here (`ctx_limit`).
                        if !o["ctx"].is_null() { rusting_strata::CTX.store(engine.ctx, Relaxed); }
                        device_given |= !o["device"].is_null();
                        Ok(())
                    });
                }
                prep = prep.and_then(|()| engine.apply(device_given));
                // The n-gram table the page chose for this model, else its --ple (a --router section's), else the server's. Gguf::open and calibrate's runs read it.
                let aux = if prep.is_ok() { engine.set_aux(&o, p) } else { Ok(()) };
                if prep.is_ok() && aux.is_ok() {
                    let ple = engine.ple_for(p).map(PathBuf::from).or_else(|| ple0.clone());
                    settings::update(|s| s.ple = ple);
                }
                // The page's calibrate button: measure with no model loaded, then load with the measured chunk and MTP
                // (they replace `--chunk`/`--mtp` and the page's earlier values).
                let cal = if let Err(e) = prep.and(aux) { Err(e) } else if o["calibrate"] == engine.gpu() {
                    (engine.chunk, engine.mtp) = (None, None);
                    s.stats.lock().unwrap().unload(Some(s.name(&target)));
                    // A margin the page never set stays unset in the measurements too.
                    vram_margins(&engine.margin_spec(), &engine.device)
                        .map(|mb| if engine.margin_given() { mb } else { vec![] })
                        .and_then(|mb| {
                            let _ = split_arg(engine.split.as_deref(), engine.device.len())?;
                            if engine.split.is_some() {
                                say!("note: --split is ignored by calibrate; measurements use the free-VRAM split");
                            }
                            calibrate(p, &engine, &mb)
                        })
                } else { Ok(()) };
                // The page's CPU threads: the load runs in a pool of its own, as rayon's global pool is built once.
                let run = cal.and_then(|()| match engine.threads.filter(|_| engine.threads != threads0) {
                    Some(n) => rayon::ThreadPoolBuilder::new().num_threads(n).thread_name(|i| format!("strata-cpu-{i}"))
                        .stack_size(8 << 20).build()?.install(|| serve_model(&target, engine.clone(), &s, &mut w)),
                    None => serve_model(&target, engine.clone(), &s, &mut w),
                });
                match run {
                    Ok((Next::Load(p, w), _)) => next = Some((p, Some(w))),
                    // A chat request named another model. This one comes back with the next chat if that load fails.
                    Ok((Next::Wake(q), ctx)) => { *s.asleep.lock().unwrap() = Some((target, ctx)); next = Some((q, None)); }
                    // `--auto-unload`: `serve_model` has freed the model. Its name stays in the model list, as a chat
                    // loads it again.
                    Ok((Next::Idle, ctx)) => {
                        say!("unloaded {} after {} s without a chat request", p.display(), s.idle.lock().unwrap().map_or(0, |d| d.as_secs()));
                        s.sleep(target, ctx);
                    }
                    Ok((Next::Unload(w), ctx)) => {
                        let name = s.name(&target);
                        s.sleep(target, ctx);
                        say!("unloaded {name} on request");
                        send_unload_reply(w, Some(&name));
                    }
                    Ok(_) => return Ok(()),
                    // The load for a chat request failed (after `--auto-unload` another program may hold the VRAM now):
                    // the chat that asked for it gets the error. The next chat loads the model that was there before
                    // (the one `--auto-unload` freed, or the one the request replaced); with none, no model is loaded.
                    Err(e) if w.is_none() && s.parked.lock().unwrap().is_some() => {
                        say!("loading {}: {e:#}", p.display());
                        let (mut c, ..) = s.parked.lock().unwrap().take().unwrap();
                        s.waiting.fetch_sub(1, Relaxed);
                        let b = json!({"error": {"message": format!("loading {}: {e:#}", stem(p)), "type": "server_error"}}).to_string();
                        let _ = write!(c, "HTTP/1.1 503 Service Unavailable\r\nRetry-After: 10\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n{cors}\r\n{b}", b.len(), cors = http::cors(&c));
                        let back = s.asleep.lock().unwrap().take();
                        match back { Some((a, ctx)) => s.sleep(a, ctx), None => s.stats.lock().unwrap().unload(None) }
                    }
                    Err(e) if w.is_none() => return Err(e),
                    Err(e) => {
                        engine = old;
                        rusting_strata::CTX.store(old_ctx, Relaxed);
                        device_given = old_given;
                        engine.apply(device_given)?;
                        s.stats.lock().unwrap().unload(None);
                        say!("loading {}: {e:#}", p.display());
                        let b = json!({"error": {"message": format!("{e:#}"), "type": "server_error"}}).to_string();
                        let mut w = w.unwrap(); let _ = write!(w, "HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n{cors}\r\n{b}", b.len(), cors = http::cors(&w));
                    }
                }
            }
        }
    }
    Ok(())
}

/// `n` tokens of varied prose, repeated: the prefill prompt for `bench` and `calibrate`.
/// `bench --prompt-file`: the text `prose` repeats instead of its paragraph.
static BENCH_TEXT: std::sync::OnceLock<String> = std::sync::OnceLock::new();

/// The answers `interface` asks for, as the arguments of the command to run: the model (a number from `models`, or
/// the last row and then a path to a file or to a folder to list), the mode, GPU or CPU, which GPUs (every one of the
/// `gpus` found by default), the context length and, for a server, the address. An empty answer takes the default in
/// brackets.
fn interface_args(input: &mut impl BufRead, mut models: Vec<(String, PathBuf, u64)>, gpus: usize) -> anyhow::Result<Vec<String>> {
    let on = term::out();
    let mut ask = |q: &str, default: &str| -> anyhow::Result<String> {
        if default.is_empty() { print!("{q}: "); } else { print!("{q} {}: ", term::paint(on, "2", &format!("[{default}]"))); }
        std::io::stdout().flush()?;
        let mut line = String::new();
        anyhow::ensure!(input.read_line(&mut line)? > 0, "no answer (end of input)");
        Ok(match line.trim() { "" => default.to_string(), a => a.to_string() })
    };
    let head = |s: &str| println!("\n{}", term::paint(on, "1", s));
    let row = |k: usize, name: &str, note: &str| println!("  {}  {name}{}", term::paint(on, "36", &format!("{k:2}")), if note.is_empty() { String::new() } else { format!("  {}", term::paint(on, "2", note)) });

    let model = loop {
        head("Model");
        let w = models.iter().map(|m| m.0.len()).max().unwrap_or(0);
        for (k, (name, _, bytes)) in models.iter().enumerate() { row(k + 1, &format!("{name:w$}"), &format!("{:5.1} GB", *bytes as f64 / 1e9)); }
        // The last row asks for a path; a path typed in place of a number is taken as well.
        let other = models.len() + 1;
        if !models.is_empty() { row(other, "another folder or .gguf file", ""); }
        let mut a = if models.is_empty() { String::new() } else { ask("number", "1")? };
        if let Ok(k) = a.parse::<usize>() {
            if k != other {
                match models.get(k.wrapping_sub(1)) { Some(m) => break m.1.clone(), None => println!("no model {k}") }
                continue;
            }
            a.clear();
        }
        if a.is_empty() { a = ask("path to a folder of .gguf files or to one file", "")?; }
        if a.is_empty() { continue; }
        // A path dragged into a Windows console arrives in quotes; a typed `~/` is not expanded by a shell here.
        let a = a.trim_matches(['"', '\'']);
        let p = match (a.strip_prefix("~/"), std::env::var_os("HOME")) { (Some(rest), Some(h)) => PathBuf::from(h).join(rest), _ => PathBuf::from(a) };
        if p.is_file() { break p; }
        if !p.is_dir() { println!("{a}: not a file or a folder"); continue; }
        models = http::list_models(&p);
        if models.is_empty() { println!("{a}: no .gguf files"); }
    };

    head("Mode");
    for (k, m) in ["chat in this terminal", "chat page in the browser", "API server (OpenAI-compatible)", "speed test"].iter().enumerate() { row(k + 1, m, ""); }
    let mode = loop { match ask("number", "1")?.parse::<usize>() { Ok(k @ 1..=4) => break k, _ => println!("a number from 1 to 4") } };

    head("Settings");
    let gpu = !ask("run on the GPU (y/n)", "y")?.to_lowercase().starts_with('n');
    // Several GPUs split the layers (issue #153).
    let all = (0..gpus.max(1)).map(|d| d.to_string()).collect::<Vec<_>>().join(",");
    let devices = if !gpu { String::new() } else { loop {
        let a = ask("GPUs to use, by number (such as 0,1)", &all)?.replace(' ', "");
        if a.split(',').all(|d| d.parse::<usize>().is_ok()) { break a; }
        println!("GPU numbers separated by commas, such as 0,1");
    } };
    let ctx = loop {
        let a = ask("context length in tokens", "default")?;
        if a == "default" || a.parse::<usize>().is_ok_and(|n| n > 0) { break a; }
        println!("a number of tokens, such as 8192");
    };
    let addr = if matches!(mode, 2 | 3) { ask("address", "127.0.0.1:8080")? } else { String::new() };

    let mut args: Vec<String> = vec![["chat", "serve", "serve", "bench"][mode - 1].into(), "--model".into(), model.to_string_lossy().into()];
    if !gpu { args.extend(["--backend".into(), "cpu".into()]); }
    if !devices.is_empty() && devices != "0" { args.extend(["--device".into(), devices]); }
    if ctx != "default" { args.extend(["--ctx".into(), ctx]); }
    if !addr.is_empty() { args.extend(["--addr".into(), addr]); }
    if mode == 2 { args.push("--open".into()); }
    Ok(args)
}

#[cfg(test)]
mod interface_tests {
    #[test]
    fn answers_become_the_arguments_of_the_command() {
        let models = vec![("a.gguf".to_string(), "/m/a.gguf".into(), 1), ("b.gguf".to_string(), "/m/b.gguf".into(), 2)];
        // Model 9 does not exist, row 3 asks for a path and /no/such is not one, and mode 7 does not exist: each is
        // asked again. Then model 2, API server, GPU, 8192, default address.
        // GPUs "x" are asked again; the default takes the one GPU.
        let args = super::interface_args(&mut &b"9\n3\n/no/such\n2\n7\n3\n\nx\n\nmany\n8192\n\n"[..], models.clone(), 1).unwrap();
        assert_eq!(args, ["serve", "--model", "/m/b.gguf", "--ctx", "8192", "--addr", "127.0.0.1:8080"]);
        // Two GPUs: both by default, or the one asked for.
        let args = super::interface_args(&mut &b"1\n4\n\n\n\n"[..], models.clone(), 2).unwrap();
        assert_eq!(args, ["bench", "--model", "/m/a.gguf", "--device", "0,1"]);
        let args = super::interface_args(&mut &b"1\n4\n\n1\n\n"[..], models.clone(), 2).unwrap();
        assert_eq!(args, ["bench", "--model", "/m/a.gguf", "--device", "1"]);
        // Every default, on the CPU: chat with the first model.
        let args = super::interface_args(&mut &b"\n\nn\n\n"[..], models.clone(), 2).unwrap();
        assert_eq!(args, ["chat", "--model", "/m/a.gguf", "--backend", "cpu"]);
        assert!(super::interface_args(&mut &b"1\n"[..], models, 1).is_err(), "the input ended before the last answer");
    }
}

#[cfg(test)]
mod name_tests {
    #[test]
    fn a_split_model_is_named_without_its_shard() {
        let n = |f| super::stem(std::path::Path::new(f));
        assert_eq!(n("/m/Big-Q4_K_M-00001-of-00002.gguf"), "Big-Q4_K_M");
        assert_eq!(n("/m/small.Q4.gguf"), "small.Q4");
    }
}

#[cfg(test)]
mod flag_tests {
    use super::{calibrated_split, pick_mtp_head, vram_margins};
    use rusting_strata::models::qwen::load::resolve_flags;
    use std::path::{Path, PathBuf};
    use clap::Parser;

    #[test]
    fn reasoning_effort_flag_takes_levels_and_inkling_numbers() {
        for ok in ["none", "off", "low", "high", "xhigh", "max", "0", "0.5", "0.99"] { assert_eq!(super::parse_effort(ok).as_deref(), Ok(ok)); }
        for bad in ["hgih", "", "1", "-0.1", "medium-ish"] { assert!(super::parse_effort(bad).is_err(), "{bad}"); }
        assert!(super::Cli::try_parse_from(["rustingstrata", "serve", "--reasoning-effort", "hgih"]).is_err());
        assert!(super::Cli::try_parse_from(["rustingstrata", "serve", "--reasoning-effort", "xhigh"]).is_ok());
    }

    #[test]
    fn calibrated_split_needs_the_same_devices_in_the_same_order() {
        let v = serde_json::json!({"split": {"devices": [0, 1], "gpus": ["A", "B"], "layers": [12, 28]}});
        let names = |n: &[&str]| n.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(calibrated_split(&v, &[0, 1], &names(&["A", "B"])), Some(vec![12.0, 28.0]));
        assert_eq!(calibrated_split(&v, &[1, 0], &names(&["A", "B"])), None);
        assert_eq!(calibrated_split(&v, &[0, 1], &names(&["A", "C"])), None);
        assert_eq!(calibrated_split(&v, &[0], &names(&["A"])), None);
        assert_eq!(calibrated_split(&serde_json::json!({"chunk": 4096}), &[0, 1], &names(&["A", "B"])), None);
    }

    #[test]
    fn calibration_from_another_gpu_is_refused() {
        let v = serde_json::json!({"chunk": 4096, "gpu": "NVIDIA GeForce RTX 5080"});
        assert!(super::calibration_fits(&v, "NVIDIA GeForce RTX 5080"));
        assert!(!super::calibration_fits(&v, "NVIDIA GeForce RTX 3060"));
        assert!(super::calibration_fits(&serde_json::json!({"chunk": 4096}), "NVIDIA GeForce RTX 3060"));  // older file
        assert!(super::calibration_fits(&v, ""));  // the driver gave no name
    }

    #[test]
    fn calibration_file_per_backend_and_device_set() {
        let name = |b, d: &[usize]| super::calibration_path(std::path::Path::new("/m/Q-8B.gguf"), b, d).file_name().unwrap().to_string_lossy().into_owned();
        assert_eq!(name("cuda", &[0]), "strata-Q-8B.json");
        assert_eq!(name("cuda", &[1]), "strata-Q-8B.json");
        assert_eq!(name("vulkan", &[0]), "strata-Q-8B-vulkan.json");
        assert_eq!(name("vulkan", &[0, 1]), "strata-Q-8B-vulkan-dev0-1.json");
        assert_eq!(name("cuda", &[1, 0]), "strata-Q-8B-dev1-0.json");
    }
    #[cfg(target_os = "linux")]
    use super::cpu_topology_groups;

    #[test]
    fn serve_takes_an_mcp_file() {
        use clap::Parser;
        let Some(super::Cmd::Serve { mcp, .. }) = super::Cli::try_parse_from(["rustingstrata", "serve", "--mcp", "/tmp/m.json"]).unwrap().cmd else { panic!() };
        assert_eq!(mcp, Some(std::path::PathBuf::from("/tmp/m.json")));
    }

    /// The floor and the reserves follow the flag: unset, the engine reads the 512 MB default and nothing else changes;
    /// `/api/load` and an explicit `0` both count as given.
    #[test]
    fn an_unset_vram_margin_stays_unset() {
        #[derive(clap::Parser)]
        struct T { #[command(flatten)] e: super::Engine }
        let e = <T as clap::Parser>::parse_from(["t"]).e;
        assert!(!e.margin_given());
        assert_eq!(e.margin_spec(), ["512"]);
        // A load that does not mention the margin leaves it unset; one that does, sets it.
        assert!(!e.with(&serde_json::json!({"ctx": 8192})).unwrap().margin_given());
        assert!(e.with(&serde_json::json!({"vram_margin": 0})).unwrap().margin_given());
        let given = <T as clap::Parser>::parse_from(["t", "--vram-margin", "0"]).e;
        assert!(given.margin_given());
        assert_eq!(given.margin_spec(), ["0"]);
    }

    #[test]
    fn load_options_apply_and_validate() {
        #[derive(clap::Parser)]
        struct T { #[command(flatten)] e: super::Engine }
        let e = <T as clap::Parser>::parse_from(["t"]).e;
        let n = e.with(&serde_json::json!({"ctx": 8192, "kv": "q8", "mtp": 2, "vram_margin": 256})).unwrap();
        assert_eq!((n.ctx, n.kv.as_str(), n.mtp, n.vram_margin, n.cache_ram), (8192, "q8", Some(2), vec!["256".to_string()], e.cache_ram));
        // The flag's per-device forms, as a string or a number (the default server has one device).
        for (v, want) in [(serde_json::json!("1024"), vec!["1024"]), (serde_json::json!("0: 768"), vec!["0: 768"]),
                          (serde_json::json!(0), vec!["0"])] {
            assert_eq!(e.with(&serde_json::json!({"vram_margin": v})).unwrap().vram_margin, want, "{v}");
        }
        assert_eq!(e.with(&serde_json::json!({"vram_margin": null})).unwrap().vram_margin, e.vram_margin);
        // A per-device margin is read against the `device` of the same body.
        let two = e.with(&serde_json::json!({"device": "0,1", "vram_margin": "0:512,1:256"})).unwrap();
        assert_eq!((&two.device[..], two.vram_margin), (&[0, 1][..], vec!["0:512".to_string(), "1:256".to_string()]));
        assert!(e.with(&serde_json::json!({"device": "0", "vram_margin": "512,256"})).is_err());
        assert_eq!(e.with(&serde_json::json!({"kv": "q4"})).unwrap().kv, "q4");
        assert_eq!(e.with(&serde_json::json!({"kv": "q2"})).unwrap().kv, "q2");
        assert_eq!(e.with(&serde_json::Value::Null).unwrap().ctx, e.ctx);
        let n = e.with(&serde_json::json!({"parallel": 3, "device": "1, 0"})).unwrap();
        assert_eq!((n.parallel, &n.device[..]), (3, &[1, 0][..]));
        let mut slots = n.clone();
        slots.mtp = Some(0);
        assert_eq!(slots.with(&serde_json::json!({"parallel": 1})).unwrap().mtp, None);
        assert_eq!(slots.with(&serde_json::json!({"parallel": 1, "mtp": 2})).unwrap().mtp, Some(2));
        assert_eq!(e.with(&serde_json::json!({"threads": 4})).unwrap().threads, Some(4));
        assert_eq!(e.with(&serde_json::json!({"threads": 4})).unwrap().with(&serde_json::json!({"threads": 0})).unwrap().threads, None);
        for bad in [serde_json::json!({"ctx": 8}), serde_json::json!({"ctx": "big"}), serde_json::json!({"kv": "q1"}), serde_json::json!({"mtp": -1}),
            serde_json::json!({"vram_margin": -1}), serde_json::json!({"vram_margin": 1 << 21}), serde_json::json!({"vram_margin": "big"}),
            serde_json::json!({"vram_margin": "x:512"}), serde_json::json!({"vram_margin": ""}), serde_json::json!({"vram_margin": true}),
            serde_json::json!({"parallel": 0}), serde_json::json!({"device": ""}), serde_json::json!({"device": "0,x"}), serde_json::json!({"device": 1}),
            serde_json::json!({"threads": 2000}), serde_json::json!({"threads": -2})] {
            assert!(e.with(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn device_change_validates_carried_vram_margin_and_split() {
        #[derive(clap::Parser)]
        struct T { #[command(flatten)] e: super::Engine }
        let e = <T as clap::Parser>::parse_from(["t"]).e;

        // Per-device positional margin (`512,256`) must be rejected when `/api/load` narrows `device` without updating `vram_margin`.
        let two = e.with(&serde_json::json!({"device": "0,1", "vram_margin": "512,256"})).unwrap();
        let err = two.with(&serde_json::json!({"device": "0"})).err().expect("mismatched carried margin must fail").to_string();
        assert!(err.contains("--vram-margin"), "expected --vram-margin mismatch error, got: {err}");

        // Indexed margin (`0:512,1:256`) must fail if a referenced GPU is dropped, and succeed if reordered (`1,0`).
        let indexed = e.with(&serde_json::json!({"device": "0,1", "vram_margin": "0:512,1:256"})).unwrap();
        assert!(indexed.with(&serde_json::json!({"device": "0"})).is_err());
        assert_eq!(indexed.with(&serde_json::json!({"device": "1,0"})).unwrap().device, vec![1, 0]);

        // A single uniform margin stays valid across any device count.
        let uniform = e.with(&serde_json::json!({"device": "0,1", "vram_margin": "512"})).unwrap();
        assert_eq!(uniform.with(&serde_json::json!({"device": "0"})).unwrap().device, vec![0]);

        // A carried `--split` with 2 shares must fail when `/api/load` widens `device` to 3 GPUs, and pass on 1 GPU.
        let split = <T as clap::Parser>::parse_from(["t", "--device", "0,1", "--split", "30,70"]).e;
        assert!(split.with(&serde_json::json!({"device": "0,1,2"})).is_err());
        assert_eq!(split.with(&serde_json::json!({"device": "0"})).unwrap().device, vec![0]);
    }

    #[test]
    fn projector_and_table_stay_with_their_model() {
        #[derive(clap::Parser)]
        struct T { #[command(flatten)] e: super::Engine }
        let mut e = <T as clap::Parser>::parse_from(["t"]).e;
        let dir = std::env::temp_dir().join(format!("strata-aux-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (gguf, other) = (dir.join("mmproj.gguf"), dir.join("notes.txt"));
        std::fs::write(&gguf, b"GGUF\x03\0\0\0").unwrap();
        std::fs::write(&other, b"hello").unwrap();
        let (a, b) = (dir.join("a.gguf"), dir.join("b.gguf"));
        let s = |p: &std::path::Path| p.display().to_string();
        let flag = dir.join("flag.gguf");
        e.ple = Some(flag.clone());
        assert_eq!(e.ple_for(&b), Some(flag.as_path()), "no page choice gives the flag");
        e.set_aux(&serde_json::json!({"mmproj": s(&gguf), "ple": s(&gguf)}), &a).unwrap();
        e.set_aux(&serde_json::json!({"mmproj": "none"}), &b).unwrap();
        assert_eq!((e.mmproj_for(&a), e.mmproj_for(&b)), (Some(gguf.clone()), None));
        assert_eq!(e.aux[&a].1.as_ref(), Some(&gguf));
        assert_eq!(e.ple_for(&a), Some(gguf.as_path()), "the page's choice wins");
        // Absent keeps, "" takes the default back, and an entry with nothing left goes.
        e.set_aux(&serde_json::json!({"ple": ""}), &a).unwrap();
        assert_eq!(e.ple_for(&a), Some(flag.as_path()), "back to the flag");
        assert_eq!(e.aux[&a], (Some(gguf.clone()), None));
        e.set_aux(&serde_json::json!({"mmproj": ""}), &a).unwrap();
        assert!(!e.aux.contains_key(&a));
        // Only a GGUF file by its full path; a bad value changes nothing.
        for bad in [serde_json::json!({"mmproj": s(&other)}), serde_json::json!({"mmproj": "mmproj.gguf"}), serde_json::json!({"ple": "none"}),
            serde_json::json!({"ple": s(&dir.join("missing.gguf"))}), serde_json::json!({"mmproj": s(&dir)}), serde_json::json!({"mmproj": 1})] {
            assert!(e.clone().set_aux(&bad, &b).is_err(), "{bad}");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn load_margin_parses_the_flag_forms() {
        let spec = |v: serde_json::Value| super::load_margin(&v, &[0, 1]);
        let strs = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(spec(serde_json::json!(512)).unwrap(), Some(strs(&["512"])));
        assert_eq!(spec(serde_json::json!("512,256")).unwrap(), Some(strs(&["512", "256"])));
        assert_eq!(spec(serde_json::json!("0:512,1:256")).unwrap(), Some(strs(&["0:512", "1:256"])));
        assert_eq!(spec(serde_json::Value::Null).unwrap(), None);
        assert!(spec(serde_json::json!("512.5")).is_err());
        assert!(spec(serde_json::json!("512,big")).is_err());
        assert!(spec(serde_json::json!("512,256,128")).is_err(), "one value per device of the two");
        assert!(spec(serde_json::json!("0:512,0:256")).is_err());
        assert!(spec(serde_json::json!(",")).is_err());
        assert!(spec(serde_json::json!("512,,256")).is_err());
        assert!(spec(serde_json::json!("512,")).is_err());
        assert!(spec(serde_json::json!("")).is_err());
        assert_eq!(spec(serde_json::json!(" 512 , 256 ")).unwrap(), Some(strs(&["512", "256"])));
        assert!(spec(serde_json::json!([512, 256])).is_err());
        // Per-GPU indices are checked against the server's devices too.
        assert!(super::load_margin(&serde_json::json!("2:512"), &[0, 1]).is_err());
    }

    #[test]
    fn vram_margins_are_per_device() {
        let spec = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(vram_margins(&spec(&["512"]), &[0, 1]).unwrap(), [512, 512]);
        assert_eq!(vram_margins(&spec(&["512", "256"]), &[1, 0]).unwrap(), [512, 256]);
        assert_eq!(vram_margins(&spec(&["0:512", "1:256"]), &[1, 0]).unwrap(), [256, 512]);
        assert_eq!(vram_margins(&spec(&["0:512", "1:256"]), &[0, 1]).unwrap(), [512, 256]);
    }

    #[test]
    fn vram_margins_reject_bad_specs() {
        let spec = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        for bad in [&["512", "256"][..], &["0:512", "0:256"][..], &["0:512", "256"][..]] {
            let e = vram_margins(&spec(bad), &[0]).unwrap_err().to_string();
            assert!(e.starts_with("--vram-margin"), "{bad:?}: {e}");
        }
        assert!(vram_margins(&spec(&["2:512"]), &[0, 1]).unwrap_err().to_string().contains("not in --device"));
        assert!(vram_margins(&spec(&["x:512"]), &[0]).unwrap_err().to_string().contains("not a GPU index"));
    }

    /// SMT siblings share one `thread_siblings_list`: 4 logical CPUs, 2 physical cores.
    #[cfg(target_os = "linux")]
    #[test]
    fn physical_cores_count_distinct_sibling_groups() {
        let d = std::env::temp_dir().join(format!("strata_cpu_topology_{}", std::process::id()));
        for (cpu, siblings) in [(0, "0,2"), (2, "0,2"), (1, "1,3"), (3, "1,3")] {
            let p = d.join(format!("cpu{cpu}/topology"));
            std::fs::create_dir_all(&p).unwrap();
            std::fs::write(p.join("thread_siblings_list"), siblings).unwrap();
        }
        std::fs::create_dir_all(d.join("cpufreq")).unwrap();
        assert_eq!(cpu_topology_groups(&d), 2);
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// One `GetLogicalProcessorInformationEx` record per core, each as long as its size field says.
    #[test]
    fn info_records_follow_their_sizes() {
        let rec = |size: u32| { let mut r = vec![0u8; size as usize]; r[4..8].copy_from_slice(&size.to_ne_bytes()); r };
        let buf: Vec<u8> = [48, 48, 80, 48].into_iter().flat_map(rec).collect();
        assert_eq!(super::count_info_records(&buf), 4);
        assert_eq!(super::count_info_records(&buf[..100]), 2);  // the third header is cut off
        assert_eq!(super::count_info_records(&[]), 0);
        assert_eq!(super::count_info_records(&[0; 16]), 0);  // a zero size ends the walk
    }

    /// An MTP depth wins only when its decode beats every lower depth measured; a prefill swing cannot carry it.
    #[test]
    fn calibrate_keeps_mtp_depths_the_decode_backs() {
        use rusting_strata::app::calibrate::{Knobs, Measurement, SearchResult, Trial};
        let t = |mtp: f64, prefill: f64, decode: f64, score: f64| {
            let mut k = Knobs::default();
            k.set("chunk", 4096.0); k.set("mtp", mtp); k.set("short", 32.0);
            Trial { knobs: k, measurements: vec![Measurement { prefill_tok_s: prefill, decode_tok_s: decode, ..Default::default() }],
                    score, error: None, elapsed_ms: 0, workloads: 1 }
        };
        // The 1.5.1 run of the issue: baseline 181/12.2, mtp 2 at 236/9.7 scored above it on prefill alone.
        let base = t(0.0, 181.0, 12.2, 1.02);
        let trials = vec![base.clone(), t(1.0, 239.0, 8.5, 0.959), t(4.0, 236.0, 8.7, 0.963), t(2.0, 236.0, 9.7, 1.03)];
        let result = |best: &Trial| SearchResult { best: best.clone(), baseline: vec![], trials: trials.clone(), samples_used: 3,
                                                    stop_reason: "converged".into(), elapsed_ms: 0, seed: 1 };
        assert!(!super::mtp_supported(&trials[3], &trials));
        assert_eq!(super::backed_best(&result(&trials[3])).unwrap().knobs, base.knobs);
        // Depth 4 must also beat depth 1, not only the baseline.
        let mut more = trials.clone();
        more.push(t(1.0, 180.0, 20.0, 1.2));
        assert!(super::mtp_supported(&more[4], &more));
        assert!(!super::mtp_supported(&t(4.0, 180.0, 19.0, 1.3), &more));
        assert!(super::mtp_supported(&t(4.0, 180.0, 21.0, 1.3), &more));
        // A backed winner stays.
        assert!(super::backed_best(&result(&base)).is_none());
    }

    #[test]
    fn parallel_mtp_are_explained() {
        // `--parallel` with MTP: MTP off, one message naming both flags.
        let (n, p, k) = resolve_flags(true, 4, 1, 1).unwrap();
        assert_eq!((p, k), (4, 0));
        assert_eq!(n, ["--parallel 4 and --mtp 1: not supported together, decoding without MTP drafts"]);
    }

    #[test]
    fn mtp_without_a_head_runs_without_drafts() {
        let (n, _, k) = resolve_flags(true, 1, 3, 0).unwrap();
        assert_eq!(k, 0);
        assert_eq!(n, ["--mtp 3: this model has no MTP head: decoding without drafts"]);
        // A model with a head keeps its drafts.
        let (n, _, k) = resolve_flags(true, 1, 3, 1).unwrap();
        assert!(n.is_empty() && k == 3);
    }

    /// The head named for the model wins; else the only head is taken, and of several unnamed heads none.
    #[test]
    fn mtp_head_named_for_the_model_wins() {
        let m = Path::new("/m/Qwen-Q4_K_M.gguf");
        let p = |s: &[&str]| s.iter().map(PathBuf::from).collect::<Vec<_>>();
        assert_eq!(pick_mtp_head(m, p(&["/m/a-mtp.gguf", "/m/MTP-qwen-q4_k_m.gguf"])), Some("/m/MTP-qwen-q4_k_m.gguf".into()));
        assert_eq!(pick_mtp_head(m, p(&["/m/mtp-Q8_0.gguf"])), Some("/m/mtp-Q8_0.gguf".into()));
        assert_eq!(pick_mtp_head(m, p(&["/m/mtp-Q8_0.gguf", "/m/mtp-BF16.gguf"])), None);
        assert_eq!(pick_mtp_head(m, vec![]), None);
    }

    #[test]
    fn cpu_requires_the_gpu_for_both() {
        let (n, _, k) = resolve_flags(false, 2, 1, 1).unwrap();
        assert_eq!(k, 0);
        assert_eq!(n, ["--parallel 2: needs a GPU (the CPU answers one request at a time)",
                       "--mtp 1: needs a GPU: decoding without drafts"]);
        // No flags set (0 means unset) prints nothing.
        assert_eq!(resolve_flags(false, 0, 0, 0).unwrap(), (vec![], 1, 0));
    }

    #[test]
    fn parallel_range_is_rejected() {
        for n in [256, 1000] {
            let e = resolve_flags(true, n, 0, 0).unwrap_err().to_string();
            assert_eq!(e, format!("--parallel {n}: 1 to 255 slots"));
        }
        assert!(resolve_flags(true, 255, 0, 0).is_ok());
        assert_eq!(resolve_flags(true, 1, 0, 0).unwrap(), (vec![], 1, 0));
    }
}

#[cfg(test)]
mod kv_type_tests {
    use super::kv_types;

    #[test]
    fn one_type_or_a_pair() {
        for (kv, k, v) in [("f16", "f16", "f16"), ("turbo4", "turbo4", "turbo4"), ("4", "turbo4", "turbo4"), ("2", "turbo2", "turbo2"),
                           ("4-3", "turbo4", "turbo3"), ("turbo4-3", "turbo4", "turbo3"), ("f16-q8", "f16", "q8"), ("q8-turbo4", "q8", "turbo4")] {
            assert_eq!(kv_types(kv).unwrap(), (k.into(), v.into()), "{kv}");
        }
        for kv in ["bogus", "f16-bogus", "f16-q8-q4", ""] { assert!(kv_types(kv).is_err(), "{kv}"); }
    }
}

#[cfg(test)]
mod pretty_cli_tests {
    use super::{Cli, Cmd};
    use clap::Parser;

    #[test]
    fn serve_defaults_to_timestamped_logs_and_pretty_is_opt_in() {
        let cli = Cli::try_parse_from(["rustingstrata", "serve"]).unwrap();
        let Some(Cmd::Serve { engine, .. }) = cli.cmd else { panic!("expected serve") };
        assert!(!engine.pretty);
        assert!(!engine.graph);

        assert!(Cli::try_parse_from(["rustingstrata", "serve", "--graph"]).is_err());
        assert!(Cli::try_parse_from(["rustingstrata", "serve", "--status-graph"]).is_err());
        assert!(Cli::try_parse_from(["rustingstrata", "serve", "--ugly"]).is_err());

        let cli = Cli::try_parse_from(["rustingstrata", "serve", "--pretty", "--graph"]).unwrap();
        let Some(Cmd::Serve { engine, host, .. }) = cli.cmd else { panic!("expected serve") };
        assert!(engine.pretty);
        assert!(engine.graph);
        assert_eq!(host.max_body, 8);

        let cli = Cli::try_parse_from(["rustingstrata", "serve", "--max-body", "64"]).unwrap();
        let Some(Cmd::Serve { host, .. }) = cli.cmd else { panic!("expected serve") };
        assert_eq!(host.max_body, 64);
    }

    #[test]
    fn calibrate_defaults_to_timestamped_logs_and_pretty_is_opt_in() {
        let cli = Cli::try_parse_from(["rustingstrata", "calibrate", "--model", "m.gguf"]).unwrap();
        let Some(Cmd::Calibrate { pretty, graph, .. }) = cli.cmd else { panic!("expected calibrate") };
        assert!(!pretty);
        assert!(!graph);

        assert!(Cli::try_parse_from(["rustingstrata", "calibrate", "--model", "m.gguf", "--graph"]).is_err());
        assert!(Cli::try_parse_from(["rustingstrata", "calibrate", "--model", "m.gguf", "--status-graph"]).is_err());
        assert!(Cli::try_parse_from(["rustingstrata", "calibrate", "--model", "m.gguf", "--ugly"]).is_err());

        let cli = Cli::try_parse_from([
            "rustingstrata", "calibrate", "--model", "m.gguf", "--pretty", "--graph",
        ]).unwrap();
        let Some(Cmd::Calibrate { pretty, graph, .. }) = cli.cmd else { panic!("expected calibrate") };
        assert!(pretty);
        assert!(graph);
    }
}

#[cfg(test)]
mod prompt_cache_path_tests {
    use super::{Cli, Cmd, prompt_cache_path};
    use clap::Parser;
    use std::path::{Path, PathBuf};

    fn assert_hashed_stratapc(path: &Path, dir: &Path, prefix: &str) {
        assert_eq!(path.parent(), Some(dir));
        let name = path.file_name().unwrap().to_str().unwrap();
        let rest = name
            .strip_prefix(&format!("{prefix}-"))
            .and_then(|s| s.strip_suffix(".stratapc"))
            .unwrap_or_else(|| panic!("unexpected cache filename: {name}"));
        assert_eq!(rest.len(), 16, "expected 16-hex hash in {name}");
        assert!(rest.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()), "bad hash in {name}");
    }

    #[test]
    fn existing_directory_resolves_per_model_stratapc_files() {
        let dir = std::env::temp_dir().join(format!("strata_pc_cli_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let p1 = prompt_cache_path(&dir, Path::new("/models/Qwen3-8B-Q4_K_M.gguf"));
        assert_hashed_stratapc(&p1, &dir, "Qwen3-8B-Q4_K_M");
        assert_eq!(p1, prompt_cache_path(&dir, Path::new("/models/Qwen3-8B-Q4_K_M.gguf")));
        // Split-shard model strips -00001-of-00002 to match the server's model name.
        let p2 = prompt_cache_path(&dir, Path::new("/models/Qwen4-35B-A3B-Q6_K-00001-of-00002.gguf"));
        assert_hashed_stratapc(&p2, &dir, "Qwen4-35B-A3B-Q6_K");
        // Empty / dot stems fall back safely instead of writing dotfiles or parent traversals.
        let p3 = prompt_cache_path(&dir, Path::new("/models/.gguf"));
        assert_hashed_stratapc(&p3, &dir, "model");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn trailing_separator_selects_directory_mode_before_dir_exists() {
        let non_existent = PathBuf::from(format!("/tmp/strata-nonexistent-pc-{}/", std::process::id()));
        let resolved = prompt_cache_path(&non_existent, Path::new("/models/Gemma4-26B-Q6_K.gguf"));
        assert_hashed_stratapc(&resolved, &non_existent, "Gemma4-26B-Q6_K");
    }

    #[test]
    fn file_path_without_trailing_separator_stays_single_file() {
        let file = PathBuf::from(format!("/tmp/strata-single-pc-{}.stratapc", std::process::id()));
        assert_eq!(
            prompt_cache_path(&file, Path::new("/models/Qwen3-8B-Q4_K_M.gguf")),
            file
        );
        let no_ext = PathBuf::from(format!("/tmp/strata-single-pc-{}", std::process::id()));
        assert_eq!(
            prompt_cache_path(&no_ext, Path::new("/models/Qwen3-8B-Q4_K_M.gguf")),
            no_ext
        );
    }

    #[test]
    fn serve_cli_accepts_prompt_cache_directory() {
        let cli = Cli::try_parse_from(["rustingstrata", "serve", "--prompt-cache", "/var/cache/strata/"]).unwrap();
        let Some(Cmd::Serve { engine, .. }) = cli.cmd else { panic!("expected serve") };
        assert_eq!(engine.prompt_cache.as_deref(), Some(Path::new("/var/cache/strata/")));
    }

    #[test]
    fn directory_mode_disambiguates_same_stem_across_directories_and_sanitizes_names() {
        let dir = std::env::temp_dir().join(format!("strata_pc_disambig_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let dir_a = dir.join("q4");
        let dir_b = dir.join("q6");
        std::fs::create_dir_all(&dir_a).unwrap();
        std::fs::create_dir_all(&dir_b).unwrap();

        // Same stem in different directories must not collide (plain and split-shard).
        let a = prompt_cache_path(&dir, Path::new("/models/a/Qwen.gguf"));
        let b = prompt_cache_path(&dir, Path::new("/models/b/Qwen.gguf"));
        assert_ne!(a, b);
        assert!(a.file_name().unwrap().to_str().unwrap().starts_with("Qwen-"));
        assert!(a.file_name().unwrap().to_str().unwrap().ends_with(".stratapc"));

        let s1 = prompt_cache_path(&dir, Path::new("/models/q4/Qwen4-00001-of-00002.gguf"));
        let s2 = prompt_cache_path(&dir, Path::new("/models/q6/Qwen4-00001-of-00002.gguf"));
        assert_ne!(s1, s2);
        assert!(s1.file_name().unwrap().to_str().unwrap().starts_with("Qwen4-"));

        // Equivalent paths to the same existing file resolve to the same cache file.
        let real_model = dir_a.join("Qwen.gguf");
        std::fs::write(&real_model, b"").unwrap();
        let via_dotdot = dir_b.join("..").join("q4").join("Qwen.gguf");
        assert_eq!(prompt_cache_path(&dir, &real_model), prompt_cache_path(&dir, &via_dotdot));

        // Windows-invalid characters and long / multi-byte stems produce safe, bounded file names.
        let weird = prompt_cache_path(&dir, Path::new("/models/bad:name*with?chars<1>2|3\"4.gguf"));
        let weird_name = weird.file_name().unwrap().to_str().unwrap();
        assert!(!weird_name.chars().any(|c| c.is_control() || matches!(c, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*')));
        assert!(weird_name.ends_with(".stratapc"));

        let long_model = PathBuf::from(format!("/models/{}.gguf", "模型a".repeat(80)));
        let long_path = prompt_cache_path(&dir, &long_model);
        let long_name = long_path.file_name().unwrap().to_str().unwrap();
        assert!(long_name.len() + ".tmp".len() <= 200, "filename too long: {} bytes", long_name.len());
        assert!(long_name.ends_with(".stratapc"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod dockerignore_tests {
    use std::path::{Component, Path, PathBuf};

    struct IgnoreRule {
        negated: bool,
        pattern: String,
    }

    fn parse_dockerignore(text: &str) -> Vec<IgnoreRule> {
        let mut rules = Vec::new();
        for raw in text.lines() {
            if raw.starts_with('#') {
                continue;
            }
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            let (negated, rest) = match trimmed.strip_prefix('!') {
                Some(r) => (true, r.trim()),
                None => (false, trimmed),
            };
            let normalized = rest
                .replace('\\', "/")
                .trim_start_matches("./")
                .trim_matches('/')
                .to_string();
            if !normalized.is_empty() {
                rules.push(IgnoreRule { negated, pattern: normalized });
            }
        }
        rules
    }

    fn glob_match_segment(pat: &[char], text: &[char]) -> bool {
        match (pat.first(), text.first()) {
            (None, None) => true,
            (Some('*'), _) => {
                glob_match_segment(&pat[1..], text)
                    || (!text.is_empty() && glob_match_segment(pat, &text[1..]))
            }
            (Some('?'), Some(_)) => glob_match_segment(&pat[1..], &text[1..]),
            (Some(p), Some(t)) if p == t => glob_match_segment(&pat[1..], &text[1..]),
            _ => false,
        }
    }

    fn glob_match_segments(pat: &[&str], path: &[&str]) -> bool {
        match (pat.first(), path.first()) {
            (None, None) => true,
            (Some(&"**"), _) => {
                glob_match_segments(&pat[1..], path)
                    || (!path.is_empty() && glob_match_segments(pat, &path[1..]))
            }
            (Some(&p), Some(&s)) => {
                let pc: Vec<char> = p.chars().collect();
                let sc: Vec<char> = s.chars().collect();
                glob_match_segment(&pc, &sc) && glob_match_segments(&pat[1..], &path[1..])
            }
            _ => false,
        }
    }

    fn rule_matches(pattern: &str, rel_path: &str) -> bool {
        let pat_segs: Vec<&str> = pattern.split('/').filter(|s| !s.is_empty() && *s != ".").collect();
        let path_segs: Vec<&str> = rel_path.split('/').filter(|s| !s.is_empty() && *s != ".").collect();
        glob_match_segments(&pat_segs, &path_segs)
    }

    /// Docker/Podman (`moby/patternmatcher`) rule evaluation: top-to-bottom, last matching rule wins,
    /// matching either the path itself or an ancestor directory prefix.
    fn is_dockerignored(rules: &[IgnoreRule], rel_path: &str) -> bool {
        let segs: Vec<&str> = rel_path.split('/').filter(|s| !s.is_empty()).collect();
        let mut ignored = false;
        for rule in rules {
            let mut matched = false;
            let mut prefix = String::new();
            for (i, seg) in segs.iter().enumerate() {
                if i > 0 {
                    prefix.push('/');
                }
                prefix.push_str(seg);
                if rule_matches(&rule.pattern, &prefix) {
                    matched = true;
                    break;
                }
            }
            if matched {
                ignored = !rule.negated;
            }
        }
        ignored
    }

    fn normalize_components(path: &Path) -> Option<Vec<String>> {
        let mut stack: Vec<String> = Vec::new();
        for comp in path.components() {
            match comp {
                Component::CurDir => {}
                Component::ParentDir => {
                    stack.pop()?;
                }
                Component::Normal(s) => stack.push(s.to_str()?.to_string()),
                Component::RootDir | Component::Prefix(_) => {
                    stack.clear();
                }
            }
        }
        Some(stack)
    }

    fn normalize_rel(root: &Path, path: &Path) -> Option<String> {
        let root_segs = normalize_components(root)?;
        let stack = normalize_components(path)?;
        if stack.len() <= root_segs.len() || stack[..root_segs.len()] != root_segs[..] {
            return None;
        }
        Some(stack[root_segs.len()..].join("/"))
    }

    fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
        let Ok(entries) = std::fs::read_dir(dir) else { return };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                collect_rs_files(&path, out);
            } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
                out.push(path);
            }
        }
    }

    fn extract_embedded_files(root: &Path) -> Vec<String> {
        const MACROS: [&str; 2] = ["include_str!", "include_bytes!"];
        let mut rs_files = Vec::new();
        collect_rs_files(&root.join("src"), &mut rs_files);
        let mut found = Vec::new();
        for file in rs_files {
            let text = std::fs::read_to_string(&file).unwrap();
            let dir = file.parent().unwrap();
            for line in text.lines() {
                if line.trim_start().starts_with("//") {
                    continue;
                }
                for mac in MACROS {
                    let mut rest = line;
                    while let Some(idx) = rest.find(mac) {
                        rest = &rest[idx + mac.len()..];
                        let after_ws = rest.trim_start();
                        let Some(after_lparen) = after_ws.strip_prefix('(') else { continue };
                        let Some(after_quote) = after_lparen.trim_start().strip_prefix('"') else {
                            continue;
                        };
                        let Some(end_quote) = after_quote.find('"') else { continue };
                        let rel = &after_quote[..end_quote];
                        if let Some(norm) = normalize_rel(root, &dir.join(rel)) {
                            found.push(norm);
                        }
                        rest = &after_quote[end_quote + 1..];
                    }
                }
            }
        }
        found.sort();
        found.dedup();
        found
    }

    #[test]
    fn dockerignore_matcher_respects_order_and_parent_directory_pruning() {
        let bare_dir = parse_dockerignore("docs\n!docs/USAGE.md\n");
        assert!(is_dockerignored(&bare_dir, "docs"), "bare 'docs' excludes the parent directory itself");

        let wrong_order = parse_dockerignore("!docs/USAGE.md\ndocs/*\n");
        assert!(is_dockerignored(&wrong_order, "docs/USAGE.md"), "later rule must win");

        let scoped = parse_dockerignore("# comment\n.git\ndocs/*\n!docs/USAGE.md\n");
        assert!(!is_dockerignored(&scoped, "docs"));
        assert!(!is_dockerignored(&scoped, "docs/USAGE.md"));
        assert!(is_dockerignored(&scoped, "docs/HOSTING.md"));
        assert!(is_dockerignored(&scoped, "docs/parity/cross-backend.json"));
        assert!(is_dockerignored(&scoped, ".git/HEAD"));
    }

    #[test]
    fn dockerignore_keeps_all_embedded_build_files_and_excludes_the_rest() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let ignore_path = root.join(".dockerignore");
        // Cargo.toml excludes .dockerignore from packaged crates, so skip only when absent.
        let Ok(ignore_text) = std::fs::read_to_string(&ignore_path) else {
            return;
        };
        let rules = parse_dockerignore(&ignore_text);
        let embedded = extract_embedded_files(root);
        assert!(embedded.iter().any(|p| p == "README.md"), "expected README.md in embedded files");
        assert!(embedded.iter().any(|p| p == "src/app/calibrate.rs"), "expected src/app/calibrate.rs in embedded files");
        assert!(embedded.iter().any(|p| p == "src/server/web/index.html"), "expected src/server/web/index.html in embedded files");

        for rel in &embedded {
            assert!(root.join(rel).is_file(), "embedded file {rel} missing on disk");
            // Ensure neither the file nor any ancestor directory is excluded (guards directory pruning too).
            let mut ancestor = String::new();
            for seg in rel.split('/') {
                if !ancestor.is_empty() {
                    ancestor.push('/');
                }
                ancestor.push_str(seg);
                assert!(
                    !is_dockerignored(&rules, &ancestor),
                    "embedded build input {rel:?} is excluded by .dockerignore at {ancestor:?}"
                );
            }
        }

        // Build and VCS directories remain excluded from the Docker build context.
        assert!(is_dockerignored(&rules, "target/release/rustingstrata"));
        assert!(is_dockerignored(&rules, ".git/HEAD"));
        assert!(is_dockerignored(&rules, ".github/workflows/ci.yml"));
        assert!(is_dockerignored(&rules, "examples/gguf_dump.rs"));
    }
}
