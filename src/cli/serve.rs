//! `serve`: the models a server offers, loading and switching between them, and its requests.
use super::*;

/// The loaded model of a server.
pub(crate) struct Loaded<'a> { pub(crate) host: Arc<dyn Host + 'a>, pub(crate) tok: &'a Tokenizer, pub(crate) name: String, pub(crate) target: ModelTarget }

/// A model of `serve --router`, its file found (`resolve_model`).
pub(crate) struct Routed { pub(crate) alias: String, pub(crate) path: PathBuf, pub(crate) engine: Engine, pub(crate) ctx_given: bool, pub(crate) device_given: bool, pub(crate) forced: Vec<String> }

/// A router section selects both a file and its settings. The section index stays valid across
/// loads because the router is read once at startup. A bare path selects the first matching section.
#[derive(Clone, Debug)]
pub(crate) struct ModelTarget { pub(crate) path: PathBuf, pub(crate) section: Option<usize> }

impl ModelTarget {
    pub(crate) fn file(path: PathBuf) -> Self { Self { path, section: None } }
    pub(crate) fn routed(i: usize, r: &Routed) -> Self { Self { path: r.path.clone(), section: Some(i) } }
    pub(crate) fn by_alias(name: &str, routed: &[Routed]) -> Option<Self> {
        routed.iter().position(|r| r.alias == name).map(|i| Self::routed(i, &routed[i]))
    }
    pub(crate) fn by_path(path: PathBuf, routed: &[Routed]) -> Self {
        match routed.iter().enumerate().find(|(_, r)| same_file(&r.path, &path)) {
            Some((i, r)) => Self::routed(i, r),
            None => Self::file(path),
        }
    }
    pub(crate) fn route<'a>(&self, routed: &'a [Routed]) -> Option<&'a Routed> { self.section.map(|i| &routed[i]) }
    pub(crate) fn same(&self, other: &Self) -> bool {
        match (self.section, other.section) {
            (None, None) => same_file(&self.path, &other.path),
            (a, b) => a == b,
        }
    }
}

/// What `serve` keeps across model loads.
pub(crate) struct Serving {
    /// Complete requests, with their key's place when `--max-per-key` counts it (freed once answered).
    pub(crate) rx: std::sync::Mutex<std::sync::mpsc::Receiver<(TcpStream, anyhow::Result<http::Request>, usize, Option<http::Hold>)>>,
    pub(crate) waiting: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    /// Set by SIGTERM.
    pub(crate) stop: &'static std::sync::atomic::AtomicBool,
    pub(crate) keys: std::sync::Arc<std::sync::RwLock<http::Keys>>,
    pub(crate) usage: Option<std::sync::Mutex<std::fs::File>>,
    pub(crate) max_tokens: usize,
    pub(crate) dir: PathBuf,
    /// The --model, offered beside the models folder.
    /// `--alias`.
    pub(crate) alias: Option<String>,
    pub(crate) model: Option<PathBuf>,
    /// GGUF files outside the models folder that `/api/load` was given as `path`, offered until the server stops.
    pub(crate) extra: std::sync::Arc<std::sync::Mutex<Vec<PathBuf>>>,
    /// `--router`: its models in file order (empty without it).
    pub(crate) routed: std::sync::Arc<Vec<Routed>>,
    /// `--router`: the command line and shared flags, for models without a section.
    pub(crate) base: Engine,
    /// The Hugging Face download running on its own thread, or the last one.
    pub(crate) dl: std::sync::Arc<std::sync::Mutex<hf::Progress>>,
    pub(crate) stats: std::sync::Arc<std::sync::Mutex<http::Stats>>,
    /// Load options of the last /api/load (`Engine::with`), applied before the next model loads.
    pub(crate) opts: std::sync::Mutex<serde_json::Value>,
    /// `--auto-unload` (or the page's load option): the model is freed after this long without a chat request.
    pub(crate) idle: std::sync::Mutex<Option<Duration>>,
    /// The model to reload, or to go back to if another load fails, and its effective context limit.
    pub(crate) asleep: std::sync::Mutex<Option<(ModelTarget, usize)>>,
    /// The chat request waiting for a model to load.
    pub(crate) parked: std::sync::Mutex<Option<Queued>>,
    /// `--slot-save-path`.
    pub(crate) slot_dir: Option<PathBuf>,
}

/// A complete request from the queue, with its key's place when `--max-per-key` counts it (freed once answered).
pub(crate) type Queued = (TcpStream, anyhow::Result<http::Request>, usize, Option<http::Hold>);

/// Why `Serving::serve` returned.
pub(crate) enum Next {
    /// POST /api/load asked for this model; its connection waits for the outcome.
    Load(ModelTarget, TcpStream),
    /// An authenticated POST /api/unload; the outer loop answers after `serve_model` drops the runner.
    Unload(TcpStream),
    /// `--auto-unload`: no chat request for that long. The caller frees the model.
    Idle,
    /// A chat request came for the model that `--auto-unload` freed, or named another model the server offers; it
    /// waits in `Serving::parked`.
    Wake(ModelTarget),
    /// The listener is gone, or SIGTERM came and the accepted requests are answered.
    Stop,
}

/// A flag that SIGTERM sets (instead of ending the process). Never set on Windows.
pub(crate) fn on_sigterm() -> &'static std::sync::atomic::AtomicBool {
    static STOP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    #[cfg(unix)]
    {
        extern "C" fn h(_: i32) { STOP.store(true, Relaxed); }
        unsafe extern "C" { fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize; }
        // SAFETY: the handler only stores to an atomic, which is async-signal-safe. 15 is SIGTERM on Linux and macOS.
        unsafe { signal(15, h); }
    }
    &STOP
}

impl Serving {
    /// Answers requests until one asks for a model to be loaded, or until the model is to be freed or loaded again
    /// for `--auto-unload`. With a model several threads do, a few more than it has sequences: the scheduler picks among the
    /// waiting chats, and other requests need not wait for them. The scope ends the active replies before the model goes.
    pub(crate) fn serve(&self, l: Option<&Loaded>, e: &Engine) -> Next {
        use std::sync::Mutex;
        if l.is_some() { *self.asleep.lock().unwrap() = None; }
        let action = Mutex::new(None);
        let end = Mutex::new(None);
        let last = Mutex::new(Instant::now());
        let panicked = std::sync::atomic::AtomicBool::new(false);
        let run = || loop {
            let rx = self.rx.lock().unwrap();
            if end.lock().unwrap().is_some() || action.lock().unwrap().is_some() { break; }
            let parked = self.parked.lock().unwrap().take();
            let (c, q, i, hold) = match parked.map_or_else(|| rx.recv_timeout(Duration::from_millis(25)), Ok) {
                Ok(x) => x,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) if !self.stopped() => {
                    if l.is_some() && self.waiting.load(Relaxed) == 0 && self.idle.lock().unwrap().is_some_and(|d| last.lock().unwrap().elapsed() >= d) {
                        *end.lock().unwrap() = Some(Next::Idle);
                        break;
                    }
                    continue;
                }
                Err(_) => break,
            };
            // A load request can finish on another worker during recv_timeout.
            if action.lock().unwrap().is_some() {
                *self.parked.lock().unwrap() = Some((c, q, i, hold));
                break;
            }
            let chat = self.wants_model(&q);
            // The model the request names, else the one `--auto-unload` freed.
            if chat && let Some(p) = self.other(&q, l.map(|l| &l.target)).or_else(|| {
                self.asleep.lock().unwrap().as_ref().filter(|_| l.is_none()).map(|(t, _)| t.clone())
            }) {
                *self.parked.lock().unwrap() = Some((c, q, i, hold));
                *end.lock().unwrap() = Some(Next::Wake(p));
                break;
            }
            drop(rx);
            let mut next = None;
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(||
                handle(c, q, l, e, self, i, &mut next)));
            if res.is_err() { panicked.store(true, Relaxed); *end.lock().unwrap() = Some(Next::Stop); }
            let res = res.unwrap_or_else(|_| Err(anyhow::anyhow!("a request panicked")));
            drop(hold);
            if let Some(a) = next { queue_action(&action, a); }
            if chat { *last.lock().unwrap() = Instant::now(); }
            self.waiting.fetch_sub(1, Relaxed);
            if let Err(err) = res { say!("request {i}: {err:#}"); http::exit_if_gpu_dead(&err); }
        };
        std::thread::scope(|scope| {
            if let Some(l) = l { for _ in 0..l.host.slots() + 3 { scope.spawn(run); } }
            run();
        });
        // Not a clean stop: with status 0, `Restart=on-failure` would leave the server down.
        if panicked.load(Relaxed) {
            say!("a request panicked: exiting with status 1 (restart the server)");
            std::process::exit(1);
        }
        match action.into_inner().unwrap() {
            Some(Action::Load(p, w)) => Next::Load(p, w),
            Some(Action::Unload(w)) => Next::Unload(w),
            None => end.into_inner().unwrap().unwrap_or(Next::Stop),
        }
    }

    /// `--auto-unload` freed `model` (or its load failed after that). It stays in the stats and so in the model list,
    /// as a chat request loads it again.
    pub(crate) fn sleep(&self, model: ModelTarget, ctx: usize) {
        let mut st = self.stats.lock().unwrap();
        st.unload(None);
        (st.model, st.file, st.unloaded, st.ctx) = (Some(self.name(&model)), stem(&model.path), true, ctx);
        *self.asleep.lock().unwrap() = Some((model, ctx));
    }
    /// A request for the model that `handle` does not refuse for its key or content type. Only these count as
    /// use for `--auto-unload` and load the freed model again: the page, the stats and the model list do not.
    pub(crate) fn wants_model(&self, q: &anyhow::Result<http::Request>) -> bool {
        let Ok(r) = q else { return false };
        let keys = self.keys.read().unwrap();
        r.method == "POST" && r.json && matches!(r.path.split('?').next(), Some("/v1/chat/completions" | "/v1/messages" | "/v1/messages/count_tokens"))
            && keys.who(&r.auth).is_some()
    }
    /// SIGTERM came and the requests accepted before it are answered: `serve` returns None, so the expert profile
    /// is saved and the server exits.
    pub(crate) fn stopped(&self) -> bool { self.stop.load(Relaxed) && self.waiting.load(Relaxed) == 0 }
    pub(crate) fn engine_for<'a>(&'a self, target: &ModelTarget, e: &'a Engine) -> &'a Engine {
        if self.routed.is_empty() { e } else { target.route(&self.routed).map_or(&self.base, |r| &r.engine) }
    }
    /// The model's name in the listing and replies.
    pub(crate) fn name(&self, target: &ModelTarget) -> String {
        target.route(&self.routed).map(|r| r.alias.clone()).or_else(|| self.alias.clone()).unwrap_or_else(|| stem(&target.path))
    }
    pub(crate) fn models(&self) -> Vec<(String, ModelTarget, u64)> { offered(&self.dir, self.model.as_ref(), &self.extra.lock().unwrap(), &self.routed) }
    /// The model a chat request names when it is not `loaded` and the server offers it (by file name, as
    /// `/v1/models` lists it, or by its name in the page's list): the server loads it for the request, as the page's
    /// model switch does. Only an admin key may (customer keys may not load models), and a name that no offered
    /// model has is answered by the loaded model.
    pub(crate) fn other(&self, q: &anyhow::Result<http::Request>, loaded: Option<&ModelTarget>) -> Option<ModelTarget> {
        #[derive(serde::Deserialize)]
        struct Named { model: Option<String> }
        let Ok(r) = q else { return None };
        if !self.wants_model(q) || !self.keys.read().unwrap().who(&r.auth).is_some_and(|w| w.admin) { return None; }
        let want = serde_json::from_slice::<Named>(&r.body).ok()?.model?;
        Self::other_model(&want, loaded.map(|p| (p, self.name(p))), &self.routed, || self.models())
    }
    /// The model named `want` that is not `loaded` (the loaded model's file and name), else None. A `--router`
    /// section's name comes first, even before the loaded model's file name; `models`, the offered models, are only
    /// read when no section has the name and the loaded model does not either.
    pub(crate) fn other_model(want: &str, loaded: Option<(&ModelTarget, String)>, routed: &[Routed],
                   models: impl FnOnce() -> Vec<(String, ModelTarget, u64)>) -> Option<ModelTarget> {
        let not_loaded = |t: &ModelTarget| loaded.as_ref().is_none_or(|(l, _)| !t.same(l));
        if let Some(target) = ModelTarget::by_alias(want, routed) {
            return not_loaded(&target).then_some(target);
        }
        // Before the folders are read: most requests name the loaded model.
        // The file name with a split model's shard number still names it, as `/v1/models` listed it up to v1.5.1.
        let named = |p: &Path| want == stem(p) || p.file_stem().and_then(|n| n.to_str()) == Some(want);
        if loaded.as_ref().is_some_and(|(p, name)| want == name || named(&p.path)) { return None; }
        // ponytail: two files with one name in different folders: the first of the list is meant.
        models().into_iter().find(|(id, t, _)| named(&t.path) || want == id).map(|m| m.1).filter(not_loaded)
    }

    /// Adds a GGUF file from anywhere on this computer to the list (`/api/load` with `path`). Only the file's
    /// first four bytes are read, so the route tells a caller no more than whether a path is a GGUF file.
    pub(crate) fn add(&self, p: &Path) -> anyhow::Result<()> {
        gguf_file(p)?;
        let mut x = self.extra.lock().unwrap();
        if !x.iter().any(|q| same_file(q, p)) { x.push(p.to_path_buf()); }
        Ok(())
    }
}

/// The models the server offers: the models folder, the Hugging Face and llama.cpp caches, then `--model` and the
/// files `/api/load` was given by path, if they are elsewhere. The `--router` models come first, in file order, under
/// their aliases.
pub(crate) fn offered(dir: &Path, model: Option<&PathBuf>, extra: &[PathBuf], routed: &[Routed]) -> Vec<(String, ModelTarget, u64)> {
    let mut v = http::list_models(dir);
    for m in http::cached_models() { if !v.iter().any(|x| x.1 == m.1) { v.push(m); } }
    for p in model.into_iter().chain(extra) {
        if !v.iter().any(|x| same_file(&x.1, p)) { v.push((p.display().to_string(), p.clone(), std::fs::metadata(p).map_or(0, |m| m.len()))); }
    }
    // Hide folder/cache copies of routed files, but keep every section, including aliases of one file.
    v.retain(|(_, p, _)| !routed.iter().any(|r| same_file(p, &r.path)));
    routed.iter().enumerate().map(|(i, r)| {
        (r.alias.clone(), ModelTarget::routed(i, r), std::fs::metadata(&r.path).map_or(0, |m| m.len()))
    }).chain(v.into_iter().map(|(id, p, n)| (id, ModelTarget::file(p), n))).collect()
}

/// The file of a `--router` model: `model` as a path (relative to `base`, the router file's folder), else a Hugging
/// Face model, `owner/repo/file.gguf` or `owner/repo:TAG` (the one model file whose name holds TAG, in any case), from
/// the hub cache or the models folder `dir`, else downloaded into `dir` as the page's downloads are.
pub(crate) fn resolve_model(model: &str, base: &Path, dir: &Path) -> anyhow::Result<PathBuf> {
    let p = base.join(model);
    if p.is_file() { return Ok(p); }
    let (repo, file, tag) = match model.split_once(':') {
        Some((repo, tag)) => (repo, None, tag),
        None => match model.match_indices('/').nth(1) { Some((i, _)) => (&model[..i], Some(&model[i + 1..]), ""), None => (model, None, "") },
    };
    anyhow::ensure!(hf::valid_repo(repo) && (file.is_some_and(http::is_model_ext) || !tag.is_empty()),
        "{model}: no such file ({}), and not a Hugging Face model (owner/repo/file.gguf|.basalt|.strata or owner/repo:Q4_K_M)", p.display());
    let hub = http::cached_models();
    let (prefix, owner) = (format!("hf/{repo}/"), repo.split('/').next().unwrap_or_default());
    let local = |f: &str| hub.iter().find(|m| m.0.strip_prefix(&prefix) == Some(f)).map(|m| m.1.clone())
        .or_else(|| { let n = hf::local_name(f)?; [dir.join(owner).join(n), dir.join(n)].into_iter().find(|p| p.is_file()) });
    let file = match file {
        Some(f) => f.to_string(),
        None => {
            let t = tag.to_ascii_lowercase();
            let has = |f: &str| f.rsplit('/').next().unwrap_or(f).to_ascii_lowercase().contains(&t);
            // Offline first: the repo's one file with the tag in the hub cache.
            let cached: Vec<&str> = hub.iter().filter_map(|m| m.0.strip_prefix(&prefix)).filter(|f| has(f)).collect();
            if let [f] = cached[..] { f.to_string() } else {
                let all = hf::list(repo)?;
                let hits: Vec<&str> = all.iter().map(|x| x.0.as_str()).filter(|f| has(f)).collect();
                match hits[..] {
                    [f] => f.to_string(),
                    [] => anyhow::bail!("{repo} has no model file with {tag:?} in its name: {}", all.iter().map(|x| x.0.as_str()).collect::<Vec<_>>().join(", ")),
                    _ => anyhow::bail!("{tag:?} is in several file names of {repo} ({}): give owner/repo/file.gguf", hits.join(", ")),
                }
            }
        }
    };
    if let Some(p) = local(&file) { return Ok(p); }
    say!("downloading {file} of {repo} into {}", dir.display());
    let progress = std::sync::Mutex::new(hf::Progress::default());
    std::thread::scope(|sc| {
        let h = sc.spawn(|| hf::download(repo, &file, dir, &progress));
        let mut last = Instant::now();
        while !h.is_finished() {
            std::thread::sleep(Duration::from_millis(200));
            if last.elapsed() >= Duration::from_secs(10) {
                last = Instant::now();
                let g = progress.lock().unwrap();
                say!("downloading {file}: {} of {} MiB", g.done >> 20, g.total >> 20);
            }
        }
        h.join().expect("download thread")
    })?;
    local(&file).with_context(|| format!("{repo} {file}: downloaded, but not in {}", dir.display()))
}

/// `default-model` of a `--router` file: the model of the section named `m`, else `m` as `resolve_model` finds it (a path
/// relative to `base`, the router file's folder, or a Hugging Face model, downloaded into `dir` if missing).
pub(crate) fn default_target(m: &str, routed: &[Routed], base: &Path, dir: &Path) -> anyhow::Result<ModelTarget> {
    match ModelTarget::by_alias(m, routed) {
        Some(target) => Ok(target),
        None => Ok(ModelTarget::by_path(resolve_model(m, base, dir)?, routed)),
    }
}

// Return the context the runner actually used. It can differ from the server's --ctx default.
pub(crate) fn serve_model(target: &ModelTarget, mut engine: Engine, s: &Serving, w: &mut Option<TcpStream>) -> anyhow::Result<(Next, usize)> {
    let model = target.path.as_path();
    say!("loading {}", model.display());
    let name = s.name(target);
    {
        let mut st = s.stats.lock().unwrap();
        st.unload(Some(name.clone()));
        st.file = stem(model);
        st.ctx = engine.ctx;
        st.ram_cap = engine.ram_cap();
    }
    let g = engine.open_deferred(model)?;
    let arch = g.get("general.architecture")?.as_str().context("general.architecture")?;
    s.stats.lock().unwrap().ctx_train = g.meta.get(&format!("{arch}.context_length")).and_then(|v| v.as_u64());
    let tok = Tokenizer::from_gguf(&g)?;
    // Declared before the model, so it is dropped after it.
    let _gpus = OwnState;
    engine.before_load(&g);
    let host = with_arch!(arch, A => engine::host::<A>(&g, &tok, &name, engine.own_opts(model)?, s.stats.clone())?).with_context(|| unknown(&g))?;
    // The page-cache preload waited for the GPU upload and the warm-up.
    g.start_deferred_preload();
    {
        let mut st = s.stats.lock().unwrap();
        st.loading = false;
        st.finish_request();
        (st.ctx, st.slots, st.efforts) = (host.ctx(), host.slots(), host.efforts().to_vec());
    }
    let l = Loaded { host, tok: &tok, name: name.clone(), target: target.clone() };
    say!("loaded {}", l.name);
    if let Some(mut w) = w.take() {
        let b = json!({"loaded": l.name}).to_string();
        let _ = write!(w, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n{cors}\r\n{b}", b.len(), cors = http::cors(&w));
    }
    let next = s.serve(Some(&l), &engine);
    let mut st = s.stats.lock().unwrap();
    let (ctx, drafts) = (st.ctx, st.draft_kind.zip(st.drafts));
    st.unload(None);
    drop(st);
    if let Some((kind, (proposed, accepted))) = drafts && proposed > 0 {
        say!("{kind} drafts accepted {accepted}/{proposed} ({:.1}%)", 100.0 * accepted as f64 / proposed as f64);
    }
    Ok((next, ctx))
}

/// Frees the GPUs of `tensor::mat` when the model is dropped.
pub(crate) struct OwnState;

impl Drop for OwnState {
    // `dev_free` clears the margin too.
    fn drop(&mut self) { rusting_strata::tensor::mat::dev_free(); }
}

/// Default models folder: `$XDG_DATA_HOME`, `%LOCALAPPDATA%` on Windows, else `~/.local/share`.
/// The totals behind `rustingstrata stats`, next to the default models folder.
pub(crate) fn usage_file() -> PathBuf { models_dir_default().with_file_name("usage.json") }

pub(crate) fn models_dir_default() -> PathBuf {
    std::env::var_os("XDG_DATA_HOME").or_else(|| std::env::var_os("LOCALAPPDATA")).map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".local/share"))
        .join("rusting_strata").join("models")
}

pub(crate) fn open_browser(url: &str) {
    #[cfg(windows)]
    let r = std::process::Command::new("cmd").args(["/c", "start", "", url]).spawn();
    #[cfg(target_os = "macos")]
    let r = std::process::Command::new("open").arg(url).spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let r = std::process::Command::new("xdg-open").arg(url).spawn();
    if let Err(e) = r { say!("could not open a browser ({e}); open {url}"); }
}

pub(crate) fn format_done_line(key_name: &str, last: &http::Last, experts: &str, drafts: &str) -> String {
    let decode_s = last.decode_ms / 1e3;
    let prefill_s = last.prefill_ms / 1e3;
    // Cached prompt tokens were not prefilled again, so they do not count toward the prefill speed.
    let new_prompt = last.prompt_tokens.saturating_sub(last.cached_tokens);
    let decode_tps = if decode_s > 0.0 { last.completion_tokens as f64 / decode_s } else { 0.0 };
    let prefill_tps = if prefill_s > 0.0 { new_prompt as f64 / prefill_s } else { 0.0 };
    format!(
        "done: key={key_name} model={} prompt={} tok ({} cached) -> {} tok in {decode_s:.2} s, \
        decode {decode_tps:.1} tok/s, prefill {prefill_tps:.1} tok/s{experts}{drafts}, finish={}",
        last.model, last.prompt_tokens, last.cached_tokens, last.completion_tokens, last.finish
    )
}

/// The chat page, served by the connection threads of `strata serve`.
pub(crate) enum Action { Load(ModelTarget, TcpStream), Unload(TcpStream) }

/// A parallel request arrived after a model transition was already claimed. Keep the first action and give this
/// caller an explicit response instead of silently dropping its connection.
pub(crate) fn reject_pending_action(action: Action) {
    let mut w = match action { Action::Load(_, w) | Action::Unload(w) => w };
    let b = json!({"error": {"message": "another model load or unload is already pending", "type": "conflict"}}).to_string();
    let _ = write!(w, "HTTP/1.1 409 Conflict\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n{cors}\r\n{b}", b.len(), cors = http::cors(&w));
}

pub(crate) fn reserve_action<T>(pending: &mut Option<T>, action: T) -> Result<(), T> {
    if pending.is_none() { *pending = Some(action); Ok(()) } else { Err(action) }
}

pub(crate) fn queue_action(next: &std::sync::Mutex<Option<Action>>, action: Action) {
    let mut pending = next.lock().unwrap();
    if let Err(action) = reserve_action(&mut pending, action) { drop(pending); reject_pending_action(action); }
}

#[cfg(test)]
mod pending_action_tests {
    use super::reserve_action;

    #[test]
    fn a_second_model_action_does_not_replace_the_first() {
        let mut pending = None;
        assert_eq!(reserve_action(&mut pending, "first"), Ok(()));
        assert_eq!(reserve_action(&mut pending, "second"), Err("second"));
        assert_eq!(pending, Some("first"));
    }
}

pub(crate) fn send_unload_reply(mut w: TcpStream, model: Option<&str>) {
    let b = json!({"status": "ok", "success": true, "unloaded": true, "model": model}).to_string();
    let _ = write!(w, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nCache-Control: no-store\r\nContent-Length: {}\r\nConnection: close\r\n{cors}\r\n{b}", b.len(), cors = http::cors(&w));
}

pub(crate) fn handle(mut w: TcpStream, q: anyhow::Result<http::Request>, l: Option<&Loaded>, e: &Engine, s: &Serving, i: usize,
    next: &mut Option<Action>) -> anyhow::Result<()> {
    // The response head of a streamed chat that waited in the queue may be out already: then a refusal is one
    // error line of the stream.
    let head_sent = q.as_ref().ok().and_then(|r| r.queued.as_ref()).is_some_and(|x| x.take());
    let send = |w: &mut TcpStream, status: &str, v: serde_json::Value| -> anyhow::Result<()> {
        let b = v.to_string();
        if head_sent { return Ok(write!(w, "data: {b}\n\n")?) }
        Ok(write!(w, "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n{cors}\r\n{b}", b.len(), cors = http::cors(w))?)
    };
    // A malformed request gets a 400 (best effort: the client may be gone) and is still logged.
    let http::Request { method, path, auth, json, form, body, .. } = match q {
        Ok(q) => q,
        Err(err) => {
            let _ = send(&mut w, "400 Bad Request", json!({"error": {"message": format!("{err:#}"), "type": "invalid_request_error"}}));
            return Err(err);
        }
    };
    let created = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH)?.as_secs();
    // Browsers can reach a loopback server: requiring a JSON content type makes a cross-site POST need a CORS
    // preflight, which is answered only with `--cors-origin`. Any `Host` is accepted, so only a key stops DNS rebinding.
    // Claude Code adds `?beta=true`.
    let route = path.split('?').next().unwrap_or_default();
    let keys = s.keys.read().unwrap().clone();
    // `/api/unload` also takes a form post or an empty body (a chat server's slash command), but only with a key:
    // without one, any web page could send that request from the browser of the person who runs the server.
    if method == "POST" && !json && !(matches!(route, "/api/unload" | "/v1/models/unload" | "/models/unload") && keys.any() && (form || body.is_empty())) {
        return send(&mut w, "415 Unsupported Media Type", json!({"error": {"message": "Content-Type must be application/json", "type": "invalid_request_error"}}));
    }
    let Some(who) = keys.who(&auth) else { return send(&mut w, "401 Unauthorized", json!({"error": {"message": "missing or wrong API key", "type": "invalid_api_key"}})) };
    // Customer keys may not load models, download files or read the server's stats. `/slots` is read-only slot
    // state (busy, cached tokens, owner), so it is allowed here too.
    if !who.admin && !matches!(route, "/v1/chat/completions" | "/v1/messages" | "/v1/messages/count_tokens" | "/v1/models" | "/tokenize" | "/detokenize" | "/slots") {
        return send(&mut w, "403 Forbidden", json!({"error": {"message": "this key may use only /v1/chat/completions, /v1/messages (and count_tokens), /v1/models, /slots, /tokenize and /detokenize", "type": "permission_error"}}));
    }
    match (method.as_str(), route) {
        ("GET", "/api/models") => {
            // Keep the remembered model selected, and tell the page whether it is actually asleep.
            let asleep = s.asleep.lock().unwrap().clone();
            let efforts = s.stats.lock().unwrap().efforts.clone();
            let models: Vec<_> = s.models().into_iter().map(|(id, target, n)| {
                let p = &target.path;
                let unloaded = asleep.as_ref().is_some_and(|(a, _)| a.same(&target));
                let image = match e.aux.iter().find(|(k, _)| same_file(k, p)).and_then(|(_, a)| a.0.as_ref()) {
                    Some(m) => m.as_os_str() != "none",
                    None => s.engine_for(&target, e).mmproj_for(p).is_some(),
                };
                let engine = s.engine_for(&target, e);
                let calibrations: Vec<_> = ["cuda", "hip", "vulkan"].into_iter()
                    .filter(|b| engine.backend.as_deref().is_none_or(|selected| selected == *b))
                    .filter(|b| calibration_path(p, b, &engine.device).is_file()).collect();
                json!({"id": id, "bytes": n, "image": image, "calibrations": calibrations,
                    "loaded": l.is_some_and(|l| l.target.same(&target)) || unloaded, "unloaded": unloaded})
            }).collect();
            // The values in effect: with a model loaded, `chunk` and `mtp` include its calibration.
            let arch = l.and_then(|l| Gguf::arch(&l.target.path)).unwrap_or_default();
            let fixed = matches!(e.chunk, Some(ChunkArg::Fixed(_)));
            let dynamic_on = !fixed && (l.is_none() || qwen::runs(&arch));
            let shown_chunk = l.map_or_else(|| e.chunk(), |l| l.host.chunk());
            let options = json!({"ctx": e.ctx, "kv": e.kv, "cache_ram": e.cache_ram, "vram_margin": if e.margin_given() { json!(e.vram_margin.join(",")) } else { json!(null) }, "mtp": e.mtp, "chunk": shown_chunk, "chunk_dynamic": dynamic_on,
                "parallel": e.parallel, "device": e.device.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(","),
                "auto_unload": s.idle.lock().unwrap().map_or(0, |d| d.as_secs()),
                "gpu": e.gpu(), "ctx_train": s.stats.lock().unwrap().ctx_train,
                // The loaded model's projector and n-gram table as the page chose them ("" for the default), and the
                // projector it uses.
                "mmproj": l.as_ref().and_then(|l| e.aux.get(&l.target.path)?.0.as_ref()).map_or(String::new(), |p| p.display().to_string()),
                "ple": l.as_ref().and_then(|l| e.aux.get(&l.target.path)?.1.as_ref()).map_or(String::new(), |p| p.display().to_string()),
                "threads": e.threads.unwrap_or(0),
                "mmproj_used":l.as_ref().and_then(|l| e.mmproj_for(&l.target.path)).map(|p| p.display().to_string()),
                // false: a GPU model with no calibration file (the page offers to calibrate it).
                "calibrated": l.filter(|_| e.gpu() && qwen::runs(&arch)).map(|l| calibration_path(&l.target.path, &s.stats.lock().unwrap().backend, &e.device).exists())});
            send(&mut w, "200 OK", json!({"dir": s.dir, "models": models, "options": options, "reasoning_effort": efforts}))
        }
        // Answered once the model has loaded (or failed to).
        ("POST", "/api/load") => {
            let v = serde_json::from_slice::<serde_json::Value>(&body).unwrap_or_default();
            let id = v["model"].as_str().unwrap_or_default();
            // `--auto-unload` belongs to the server, not to a model: seconds, 0 for never.
            let idle = &v["options"]["auto_unload"];
            if !idle.is_null() && idle.as_u64().is_none() { return send(&mut w, "400 Bad Request", json!({"error": {"message": "auto_unload must be a whole number of seconds (0: never)", "type": "invalid_request_error"}})); }
            // `path` names a file outside the models folder; check it before adding so bad options do not register it.
            let path = v["path"].as_str().map(PathBuf::from);
            if let Some(p) = &path && let Err(err) = gguf_file(p) { return send(&mut w, "400 Bad Request", json!({"error": {"message": format!("{err:#}"), "type": "invalid_request_error"}})); }
            let target = match &path {
                Some(p) => Some(ModelTarget::by_path(p.clone(), &s.routed)),
                None => s.models().into_iter().find(|m| m.0 == id).map(|m| m.1),
            };
            let base_e = target.as_ref().map_or(e, |t| s.engine_for(t, e));
            if let Err(err) = base_e.with(&v["options"]).and_then(|mut e| e.set_aux(&v["options"], Path::new(""))) { return send(&mut w, "400 Bad Request", json!({"error": {"message": format!("{err:#}"), "type": "invalid_request_error"}})); }
            match target {
                Some(p) => {
                    if let Some(raw) = &path && p.section.is_none() && let Err(err) = s.add(raw) {
                        return send(&mut w, "400 Bad Request", json!({"error": {"message": format!("{err:#}"), "type": "invalid_request_error"}}));
                    }
                    // `calibrate: true` measures the model first; it travels with the options to the load loop.
                    let mut o = v["options"].clone();
                    if v["calibrate"] == true { if !o.is_object() { o = json!({}); } o["calibrate"] = true.into(); }
                    if let Some(n) = idle.as_u64() { *s.idle.lock().unwrap() = (n > 0).then(|| Duration::from_secs(n)); }
                    *s.opts.lock().unwrap() = o; *next = Some(Action::Load(p, w)); Ok(())
                }
                None => send(&mut w, "404 Not Found", json!({"error": {"message": format!("no model {id:?} in {}", s.dir.display()), "type": "not_found"}})),
            }
        }
        // The normal model thread owns the transition. Its caller answers only after the runner is dropped.
        // `/models/unload` and `/v1/models/unload` are llama-server's names; its `{"model": id}` body is taken and
        // the id ignored, since one model is loaded at a time.
        ("POST", "/api/unload" | "/v1/models/unload" | "/models/unload") => {
            let bad = || json!({"error": {"message": "model unload expects an empty JSON object or {\"model\": name}", "type": "invalid_request_error"}});
            if !form && !body.is_empty() {
                let Ok(v) = serde_json::from_slice::<serde_json::Value>(&body) else { return send(&mut w, "400 Bad Request", bad()) };
                if !v.as_object().is_some_and(|o| o.iter().all(|(k, v)| k == "model" && v.is_string())) {
                    return send(&mut w, "400 Bad Request", bad());
                }
            }
            *next = Some(Action::Unload(w));
            Ok(())
        }
        ("POST", "/api/hf/files") => {
            let repo = serde_json::from_slice::<serde_json::Value>(&body).ok().and_then(|v| v["repo"].as_str().map(String::from)).unwrap_or_default();
            match hf::list_for_web(&repo) {
                Ok(reply) => send(&mut w, "200 OK", reply),
                Err(err) => send(&mut w, "502 Bad Gateway", json!({"error": {"message": format!("{err:#}"), "type": "server_error"}})),
            }
        }
        // llama-server's slot files (`--slot-save-path`).
        ("POST", r) if r.starts_with("/slots/") => {
            let bad = |w: &mut TcpStream, m: String| send(w, "400 Bad Request", json!({"error": {"message": m, "type": "invalid_request_error"}}));
            let Some(dir) = &s.slot_dir else { return send(&mut w, "501 Not Implemented", json!({"error": {"message": "slot save and restore need --slot-save-path", "type": "not_supported_error"}})) };
            let Some(l) = l else { return send(&mut w, "503 Service Unavailable", json!({"error": {"message": "no model loaded", "type": "server_error"}})) };
            let Ok(id) = r["/slots/".len()..].parse::<usize>() else { return bad(&mut w, format!("bad slot id in {r}")) };
            let action = path.split_once('?').and_then(|(_, q)| q.split('&').find_map(|kv| kv.strip_prefix("action="))).unwrap_or_default().to_string();
            let op = match action.as_str() {
                "erase" => SlotOp::Erase,
                "save" | "restore" => {
                    let v = serde_json::from_slice::<serde_json::Value>(&body).unwrap_or_default();
                    let f = v["filename"].as_str().unwrap_or_default();
                    if !http::plain_file_name(f) { return bad(&mut w, format!("bad filename {f:?}: a plain file name, no folders")); }
                    if action == "save" { SlotOp::Save(dir.join(f)) } else { SlotOp::Restore(dir.join(f)) }
                }
                a => return bad(&mut w, format!("action must be save, restore or erase, not {a:?}")),
            };
            match l.host.slot_file(id, &op, who.id) {
                None => send(&mut w, "501 Not Implemented", json!({"error": {"message": "slot save and restore are not available for this model", "type": "not_supported_error"}})),
                Some(Ok(v)) => send(&mut w, "200 OK", v),
                Some(Err(err)) => bad(&mut w, format!("{err:#}")),
            }
        }
        // Give expert-cache VRAM to another program, or take it back (`GpuModel::vram_reserve`).
        ("POST", "/v1/vram") => {
            let bad = |w: &mut TcpStream, m: String| send(w, "400 Bad Request", json!({"error": {"message": m, "type": "invalid_request_error"}}));
            let reserve = match http::vram_reserve_request(&body) { Ok(r) => r, Err(e) => return bad(&mut w, format!("{e:#}")) };
            let Some(l) = l else { return send(&mut w, "503 Service Unavailable", json!({"error": {"message": "no model loaded", "type": "server_error"}})) };
            match l.host.reserve_vram(reserve) {
                None => send(&mut w, "501 Not Implemented", json!({"error": {"message": "this model's expert cache cannot be resized", "type": "not_supported_error"}})),
                Some(Ok(v)) => send(&mut w, "200 OK", v),
                Some(Err(err)) => bad(&mut w, format!("{err:#}")),
            }
        }
        ("GET", "/slots") => {
            let (status, body) = http::inline_slots_reply(&s.stats.lock().unwrap(), Some(&who));
            send(&mut w, status, body)
        }
        ("GET", "/api/download") => send(&mut w, "200 OK", json!(*s.dl.lock().unwrap())),
        ("POST", "/api/download/cancel") => { s.dl.lock().unwrap().cancel = true; send(&mut w, "200 OK", json!(*s.dl.lock().unwrap())) }
        // Runs on its own thread so chats go on meanwhile; the page polls GET /api/download.
        ("POST", "/api/download") => {
            let v: serde_json::Value = serde_json::from_slice(&body).unwrap_or_default();
            let (repo, file) = (v["repo"].as_str().unwrap_or_default().to_string(), v["file"].as_str().unwrap_or_default().to_string());
            let mut g = s.dl.lock().unwrap();
            if g.running { drop(g); return send(&mut w, "409 Conflict", json!({"error": {"message": "a download is already running", "type": "conflict"}})); }
            *g = hf::Progress { repo: repo.clone(), file: file.clone(), running: true, ..Default::default() };
            drop(g);
            let (dl, dir) = (s.dl.clone(), s.dir.clone());
            std::thread::spawn(move || {
                let r = hf::download(&repo, &file, &dir, &dl);
                if let Err(e) = &r { say!("download {repo} {file}: {e:#}"); } else { say!("downloaded {repo} {file}"); }
                let mut g = dl.lock().unwrap();
                (g.running, g.error) = (false, r.err().map(|e| format!("{e:#}")));
            });
            send(&mut w, "202 Accepted", json!(*s.dl.lock().unwrap()))
        }
        // llama.cpp's tokenizer endpoints.
        ("POST", p @ ("/tokenize" | "/detokenize")) => {
            let Some(l) = l else { return send(&mut w, "503 Service Unavailable", json!({"error": {"message": "no model loaded", "type": "server_error"}})) };
            match if p == "/tokenize" { http::tokenize(l.tok, &body) } else { http::detokenize(l.tok, &body) } {
                Ok(v) => send(&mut w, "200 OK", v),
                Err(err) => send(&mut w, "400 Bad Request", json!({"error": {"message": format!("{err:#}"), "type": "invalid_request_error"}})),
            }
        }
        // The prompt's tokens as the model would see them, template and tools included.
        ("POST", "/v1/messages/count_tokens") => {
            let Some(l) = l else { return send(&mut w, "503 Service Unavailable", json!({"error": {"message": "no model loaded", "type": "server_error"}})) };
            // An image the server cannot use (no projector, a URL that is not an image) gets a 400 like a malformed body.
            let n = http::messages_body(&body).and_then(|b| http::chat_request(&b)).and_then(|q| l.host.count(&q));
            match n {
                Ok(n) => send(&mut w, "200 OK", json!({"input_tokens": n})),
                Err(err) => {
                    let sent = send(&mut w, "400 Bad Request", json!({"error": {"message": format!("{err:#}"), "type": "invalid_request_error"}}));
                    // Encoding an image can run on the GPU: a lost device still ends the server, as in the serve loop.
                    http::exit_if_gpu_dead(&err);
                    sent
                }
            }
        }
        // The Anthropic Messages API (Claude Code) is translated to a chat request, and the reply back.
        ("POST", p @ ("/v1/chat/completions" | "/v1/messages")) => {
            let anth = p == "/v1/messages";
            let Some(l) = l else { return send(&mut w, "503 Service Unavailable", json!({"error": {"message": "no model loaded", "type": "server_error"}})) };
            let mut _live = term::Live::start();
            let name = l.name.as_str();
            let mut req = match if anth { http::messages_body(&body) } else { Ok(body.clone()) }.and_then(|b| http::chat_request(&b)) {
                Ok(q) => q,
                Err(err) => return send(&mut w, "400 Bad Request", json!({"error": {"message": format!("{err:#}"), "type": "invalid_request_error"}})),
            };
            req.default_effort(e.reasoning_effort.as_deref());
            if e.force_sampling { req.drop_sampling(); }
            else if let Some(r) = l.target.route(&s.routed) { req.drop_sampling_of(&r.forced); }
            let key_name = if who.name.is_empty() { "open" } else { who.name.as_str() };
            // The `done:` line of a chat request, and its line in the usage log.
            let log = |last: &http::Last, experts: &str, drafts: &str| {
                // Cached prompt tokens were not prefilled again, so they do not count toward the prefill speed.
                term::server_sample(last.prompt_tokens.saturating_sub(last.cached_tokens), last.cached_tokens, last.prefill_ms / 1e3, last.completion_tokens, last.decode_ms / 1e3);
                say!("{}", format_done_line(key_name, last, experts, drafts));
                if let Some(f) = &s.usage {
                    let mut v = json!(last);
                    v["key"] = who.name.clone().into();
                    // A failed write must not fail the reply; it is reported.
                    if let Err(err) = writeln!(f.lock().unwrap(), "{v}") { say!("usage log: {err}"); }
                }
                if let Err(err) = http::Usage::add(&usage_file(), key_name, last) { say!("stats: {err:#}"); }
            };
            (req.owner, req.messages_api) = (who.id, anth);
            req.head_sent.store(head_sent, Relaxed);
            if s.max_tokens < usize::MAX { req.max_tokens = Some(req.max_tokens.unwrap_or(s.max_tokens).min(s.max_tokens)); }
            say!("request {i}: {method} {p} key={key_name} model={name} messages={} stream={} tools={}", req.messages.len(), req.stream, req.tools.len());
            match l.host.chat(&mut w, &req, i) {
                Ok(d) => {
                    let experts = d.experts.map_or(String::new(), |(h, m)| format!(", expert hit rate {:.1}%", 100.0 * h as f64 / (h + m).max(1) as f64));
                    let last = http::Last { at: created, model: name.into(), system_tokens: d.system, cached_tokens: d.cached, prompt_tokens: d.prompt,
                        completion_tokens: d.completion, prefill_ms: d.prefill_s * 1e3, decode_ms: d.decode_s * 1e3, finish: d.finish.into() };
                    // A client that left while it waited is not logged.
                    if d.finish == "cut" && d.prefill_s == 0.0 { return Ok(()); }
                    log(&last, &experts, &http::format_drafts_suffix(d.drafts));
                    term::server_quality(d.experts, d.drafts.map(|d| (d.1, d.2)));
                    let mut st = s.stats.lock().unwrap();
                    if let Some((kind, proposed, accepted)) = d.drafts { st.add_drafts(kind, proposed as u64, accepted as u64); }
                    st.record(last);
                    Ok(())
                }
                Err(err) => {
                    say!("request {i}: {err:#}");
                    let (status, kind) = http::error_status(&err);
                    let v = json!({"error": {"message": format!("{err:#}"), "type": kind}});
                    // A stream that began ends with an error event, so the client shows the message.
                    let sent = if !req.head_sent.load(Relaxed) { send(&mut w, status, v) }
                        else if anth { write!(w, "event: error\ndata: {}\n\n", json!({"type": "error", "error": {"type": "api_error", "message": format!("{err:#}")}})).map_err(Into::into) }
                        else { write!(w, "data: {v}\n\n").map_err(Into::into) };
                    http::exit_if_gpu_dead(&err);
                    sent
                }
            }
        }
        _ => send(&mut w, "404 Not Found", json!({"error": {"message": format!("no route {method} {path}"), "type": "not_found"}})),
    }
}

#[cfg(test)]
mod timing_tests {
    use super::http::Done;

    #[test]
    fn timings_match_llama_server() {
        let t = Done { prompt: 100, cached: 40, completion: 20, prefill_s: 0.06, decode_s: 0.4, ..Default::default() }.timings();
        // llama-server counts the uncached prompt in prompt_n and the reused part in cache_n.
        assert_eq!(t["prompt_n"], 60);
        assert_eq!(t["cache_n"], 40);
        assert_eq!(t["prompt_ms"], 60.0);
        assert_eq!(t["prompt_per_second"], 1000.0);
        assert_eq!(t["prompt_per_token_ms"], 1.0);
        assert_eq!(t["predicted_n"], 20);
        assert_eq!(t["predicted_ms"], 400.0);
        assert_eq!(t["predicted_per_second"], 50.0);
        assert_eq!(t["predicted_per_token_ms"], 20.0);
        // No drafts proposed: the counters are absent, not zero.
        assert!(t.get("draft_n").is_none());
        assert!(t.get("draft_n_accepted").is_none());
    }

    #[test]
    fn timings_carry_draft_counts() {
        // The names and meanings are llama-server's: drafted tokens and accepted ones.
        let t = Done { prompt: 100, completion: 20, prefill_s: 0.06, decode_s: 0.4, drafts: Some(("MTP", 37, 27)), ..Default::default() }.timings();
        assert_eq!(t["draft_n"], 37);
        assert_eq!(t["draft_n_accepted"], 27);
    }
}
