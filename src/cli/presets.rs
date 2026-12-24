//! Preset and router files: named groups of flags, and which model each alias serves.
use super::*;

/// A `[name]` section of `serve --router FILE`: its alias, its `model` value, and the engine of the command line,
/// the section and the lines above the first section, in that order of precedence.
#[derive(Clone)]
pub(crate) struct RouterEntry { pub(crate) alias: String, pub(crate) model: String, pub(crate) engine: Engine, pub(crate) ctx_given: bool, pub(crate) device_given: bool, pub(crate) forced: Vec<String> }

/// `serve --router FILE`: the file and its model sections (`expand_router`).
pub(crate) struct RouterFile { pub(crate) path: PathBuf, pub(crate) entries: Vec<RouterEntry> }

/// The `--router` file `start` read.
pub(crate) static ROUTER: std::sync::OnceLock<RouterFile> = std::sync::OnceLock::new();

/// Whether `a` and `b` refer to the same file on disk (tolerating relative paths, `.`/`..`, and symlinks).
pub(crate) fn same_file(a: &Path, b: &Path) -> bool {
    a == b || std::fs::canonicalize(a).ok().zip(std::fs::canonicalize(b).ok()).is_some_and(|(a, b)| a == b)
}

/// The flag `--k` of `c`, by its long name or an alias.
pub(crate) fn find_flag(c: &clap::Command, k: &str) -> Option<clap::Arg> {
    c.get_arguments().find(|a| a.get_long() == Some(k) || a.get_all_aliases().is_some_and(|v| v.contains(&k))).cloned()
}

/// The ids of the flags of `c` that `args` give as `--name` or `--name=value`.
pub(crate) fn given_flags(c: &clap::Command, args: &[String]) -> Vec<clap::Id> {
    args.iter().filter_map(|a| a.strip_prefix("--")).filter_map(|a| find_flag(c, a.split('=').next().unwrap_or(a))).map(|a| a.get_id().clone()).collect()
}

/// A preset line as flags of `a`: `--key=value` per value for a flag that takes values, `--key` for `true`, none for
/// `false`; None when a switch has another value.
pub(crate) fn preset_flag(a: &clap::Arg, key: &str, vals: &[String]) -> Option<Vec<std::ffi::OsString>> {
    if a.get_action().takes_values() { return Some(vals.iter().map(|v| format!("--{key}={v}").into()).collect()) }
    match vals { [v] if v == "true" => Some(vec![format!("--{key}").into()]), [v] if v == "false" => Some(vec![]), _ => None }
}

/// `--preset FILE`: the preset's flags, put before the command line's own, which win over them. A preset has
/// `name = value` lines with the names of the flags (`ctx = 32768`, `kv = "q8"`, `fixed_experts = true`,
/// `device = [0, 1]`) and `#` comments. A key that is a flag of another command is skipped, so one preset serves
/// `serve`, `chat` and `calibrate`; a key that is no flag at all is an error.
pub(crate) fn expand_preset(args: Vec<std::ffi::OsString>) -> anyhow::Result<Vec<std::ffi::OsString>> {
    let s: Vec<String> = args.iter().map(|a| a.to_string_lossy().into_owned()).collect();
    let Some(i) = s.iter().position(|a| a == "--preset" || a.starts_with("--preset=")) else { return Ok(args) };
    let path = PathBuf::from(match s[i].strip_prefix("--preset=") { Some(p) => p, None => s.get(i + 1).context("--preset needs a file")? });
    let root = <Cli as clap::CommandFactory>::command();
    let sub = s.get(1).and_then(|n| root.find_subcommand(n))
        .with_context(|| format!("--preset goes after a command, as in `rustingstrata serve --preset {}`", path.display()))?;
    let given = given_flags(sub, &s[2..]);
    let text = std::fs::read_to_string(&path).with_context(|| format!("--preset {}", path.display()))?;
    let (mut out, mut set) = (args[..2].to_vec(), vec![]);
    for (n, k, vals) in parse_preset(&text).with_context(|| path.display().to_string())? {
        let key = k.replace('_', "-");
        anyhow::ensure!(key != "router", "{}:{n}: `router` cannot go in a preset: give --router on the command line", path.display());
        let Some(a) = find_flag(sub, &key) else {
            anyhow::ensure!(root.get_subcommands().any(|c| find_flag(c, &key).is_some()), "{}:{n}: `{k}` is not a flag of any command", path.display());
            continue
        };
        if given.contains(a.get_id()) { continue }
        out.extend(preset_flag(&a, &key, &vals).with_context(|| format!("{}:{n}: `{k}` is true or false", path.display()))?);
        set.push(key);
    }
    out.extend_from_slice(&args[2..]);
    let _ = PRESET.set((path, set));
    Ok(out)
}

/// `serve --router FILE`: the command line with the flags above the first section put before its own (which win), and
/// each model section's engine, parsed from the command line, the section and those flags (in that order of precedence).
pub(crate) fn expand_router(args: Vec<std::ffi::OsString>) -> anyhow::Result<(Vec<std::ffi::OsString>, Option<RouterFile>)> {
    let s: Vec<String> = args.iter().map(|a| a.to_string_lossy().into_owned()).collect();
    if s.get(1).map(String::as_str) != Some("serve") { return Ok((args, None)) }
    let Some(i) = s.iter().position(|a| a == "--router" || a.starts_with("--router=")) else { return Ok((args, None)) };
    let path = PathBuf::from(match s[i].strip_prefix("--router=") { Some(p) => p, None => s.get(i + 1).context("--router needs a file")? });
    anyhow::ensure!(!s.iter().any(|a| a == "--preset" || a.starts_with("--preset=")), "--router holds the flags of every model above its first section: give it without --preset");
    let text = std::fs::read_to_string(&path).with_context(|| format!("--router {}", path.display()))?;
    let (top, sections) = parse_router(&text).with_context(|| path.display().to_string())?;
    anyhow::ensure!(!sections.is_empty(), "{}: no [name] section with a model", path.display());
    let root = <Cli as clap::CommandFactory>::command();
    let serve = root.find_subcommand("serve").expect("serve is a command");
    let engine_flags = <Engine as clap::Args>::augment_args(clap::Command::new("engine"));
    let given = given_flags(serve, &s[2..]);
    let at = |n: usize| format!("{}:{n}", path.display());
    // Above the first section: flags of serve, for the server and every model.
    let mut star: Vec<(clap::Id, Vec<std::ffi::OsString>)> = vec![];
    for (n, k, vals) in &top {
        let key = k.replace('_', "-");
        anyhow::ensure!(key != "preset", "{}: `preset` cannot go in a --router file: it holds the flags itself", at(*n));
        anyhow::ensure!(!["model", "alias", "router", "ple", "draft-model", "mtp-model", "mmproj", "lora"].contains(&key.as_str()), "{}: `{k}` cannot go above the first [name]: it belongs to one model, and each [name] section is a model and its alias", at(*n));
        let a = find_flag(serve, &key).with_context(|| format!("{}: `{k}` is not a flag of serve", at(*n)))?;
        let many = matches!(a.get_action(), clap::ArgAction::Append);
        anyhow::ensure!(many || (vals.len() < 2 && !star.iter().any(|s| s.0 == *a.get_id())), "{}: one value for `--{key}`", at(*n));
        star.push((a.get_id().clone(), preset_flag(&a, &key, vals).with_context(|| format!("{}: `{k}` is true or false", at(*n)))?));
    }
    let mut out = args[..2].to_vec();
    out.extend(star.iter().filter(|(id, _)| !given.contains(id)).flat_map(|x| x.1.iter().cloned()));
    out.extend_from_slice(&args[2..]);
    let mut entries = vec![];
    for (line, alias, lines) in &sections {
        let (mut model, mut own) = (None, Vec::<(clap::Id, Vec<std::ffi::OsString>)>::new());
        for (n, k, vals) in lines {
            let key = k.replace('_', "-");
            anyhow::ensure!(key != "preset", "{}: `preset` cannot go in a --router file: it holds the flags itself", at(*n));
            if key == "model" {
                anyhow::ensure!(model.is_none() && vals.len() == 1, "{}: one `model` per section", at(*n));
                model = Some(vals[0].clone());
                continue;
            }
            // Model flags only: the status panel, the GPU, backend, pinning and VRAM margin are the server's, with the
            // rest of serve's flags, and are set above the first section.
            let Some(a) = find_flag(&engine_flags, &key).filter(|_| !["pretty", "status-interval", "graph", "gpu", "backend", "pin", "vram-margin"].contains(&key.as_str())) else {
                anyhow::ensure!(find_flag(serve, &key).is_none(), "{}: `{k}` is a flag of the server: put it above the first [name]", at(*n));
                anyhow::bail!("{}: `{k}` is not a flag of serve", at(*n));
            };
            own.push((a.get_id().clone(), preset_flag(&a, &key, vals).with_context(|| format!("{}: `{k}` is true or false", at(*n)))?));
        }
        let model = model.with_context(|| format!("{}: [{alias}] needs `model = PATH` or a Hugging Face `owner/repo/file.gguf`", at(*line)))?;
        let own_ids: Vec<clap::Id> = own.iter().map(|o| o.0.clone()).collect();
        let mut argv = args[..2].to_vec();
        argv.extend(star.iter().filter(|(id, _)| !given.contains(id) && !own_ids.contains(id)).flat_map(|x| x.1.iter().cloned()));
        argv.extend(own.iter().filter(|(id, _)| !given.contains(id)).flat_map(|x| x.1.iter().cloned()));
        argv.extend_from_slice(&args[2..]);
        let m = cli_command().try_get_matches_from(&argv).map_err(|e| anyhow::anyhow!("{}: [{alias}]: {e}", at(*line)))?;
        let ctx_given = m.subcommand_matches("serve").is_some_and(|sm| sm.value_source("ctx") == Some(clap::parser::ValueSource::CommandLine));
        let device_given = m.subcommand_matches("serve").is_some_and(|sm| sm.value_source("device") == Some(clap::parser::ValueSource::CommandLine));
        // The sampling flags that the command line, `[name]` or the lines above it set win over a request's own fields.
        let forced = ["temp", "think_temp", "answer_temp", "top_k", "top_p", "min_p", "presence_penalty", "frequency_penalty", "repeat_penalty", "penalty_last_n", "dry_multiplier", "dry_base", "dry_allowed_length"]
            .into_iter().filter(|k| m.subcommand_matches("serve").is_some_and(|sm| sm.value_source(k) == Some(clap::parser::ValueSource::CommandLine))).map(String::from).collect();
        let Some(Cmd::Serve { engine, .. }) = <Cli as clap::FromArgMatches>::from_arg_matches(&m)?.cmd else { unreachable!("the arguments start with serve") };
        entries.push(RouterEntry { alias: alias.clone(), model, engine, ctx_given, device_given, forced });
    }
    Ok((out, Some(RouterFile { path, entries })))
}

/// The lines of a preset: (line number, name, values). A value is a number, `true`/`false`, a word, a string in `"`
/// (with `\\` and `\"`) or `'`, or a list of them in `[...]`.
pub(crate) fn parse_preset(text: &str) -> anyhow::Result<Vec<(usize, String, Vec<String>)>> {
    let mut out = vec![];
    for (n, l) in text.lines().enumerate().map(|(n, l)| (n + 1, l.trim())) {
        if l.is_empty() || l.starts_with('#') { continue }
        out.push(preset_line(n, l)?);
    }
    Ok(out)
}

/// One `name = value` line `l` (trimmed, line number `n`) of a preset.
pub(crate) fn preset_line(n: usize, l: &str) -> anyhow::Result<(usize, String, Vec<String>)> {
    let (k, v) = l.split_once('=').with_context(|| format!("line {n}: `name = value`, not {l:?}"))?;
    let k = k.trim();
    anyhow::ensure!(!k.is_empty() && k.bytes().all(|b| b.is_ascii_alphanumeric() || b"_-".contains(&b)), "line {n}: bad name {k:?}");
    let vals = preset_values(v.trim()).with_context(|| format!("line {n}: bad value {:?}", v.trim()))?;
    Ok((n, k.to_string(), vals))
}

/// The lines of a `--router` file: those above the first section, and the sections as (header line, name, its lines).
/// A line is as `parse_preset` gives it. A header is `[name]` or `["name"]`/`['name']`, optionally followed by a `#`
/// comment.
pub(crate) fn parse_router(text: &str) -> anyhow::Result<(Vec<(usize, String, Vec<String>)>, Vec<(usize, String, Vec<(usize, String, Vec<String>)>)>)> {
    let (mut top, mut out): (Vec<_>, Vec<(usize, String, Vec<(usize, String, Vec<String>)>)>) = (vec![], vec![]);
    for (n, l) in text.lines().enumerate().map(|(n, l)| (n + 1, l.trim())) {
        if l.is_empty() || l.starts_with('#') { continue }
        // A key never starts with `[`, so a line that does is a header, even with `=` in its name or comment.
        if l.starts_with('[') {
            let bad = || anyhow::anyhow!("line {n}: `[name]`, not {l:?}");
            let (name, rest) = l[1..].split_once(']').ok_or_else(bad)?;
            let rest = rest.trim();
            anyhow::ensure!(rest.is_empty() || rest.starts_with('#'), "line {n}: `[name]`, not {l:?}");
            let name = name.trim();
            let name = ['"', '\''].iter().find_map(|q| name.strip_prefix(*q).and_then(|x| x.strip_suffix(*q))).unwrap_or(name);
            anyhow::ensure!(!name.is_empty() && !name.chars().any(char::is_control), "line {n}: bad section name {name:?}");
            anyhow::ensure!(!out.iter().any(|x| x.1 == name), "line {n}: [{name}] is given twice");
            out.push((n, name.to_string(), vec![]));
            continue;
        }
        let line = preset_line(n, l)?;
        match out.last_mut() { Some(s) => s.2.push(line), None => top.push(line) }
    }
    Ok((top, out))
}

pub(crate) fn preset_values(v: &str) -> Option<Vec<String>> {
    let mut c = v.chars().peekable();
    let array = c.next_if_eq(&'[').is_some();
    let mut out = vec![];
    loop {
        while c.next_if(|ch| ch.is_whitespace() || array && *ch == ',').is_some() {}
        match c.peek().copied() {
            Some(']') if array => { c.next(); break }
            None | Some('#') if !array => break,
            None | Some('#') => return None,
            Some(q @ ('"' | '\'')) => {
                c.next();
                let mut s = String::new();
                loop {
                    match c.next()? {
                        ch if ch == q => break,
                        '\\' if q == '"' => s.push(c.next()?),
                        ch => s.push(ch),
                    }
                }
                out.push(s);
            }
            Some(_) => out.push(std::iter::from_fn(|| c.next_if(|ch| !ch.is_whitespace() && !"],#".contains(*ch))).collect()),
        }
        if !array { break }
    }
    while c.next_if(|ch| ch.is_whitespace()).is_some() {}
    (c.peek().is_none_or(|&ch| ch == '#') && (array || out.len() == 1 && !out[0].is_empty())).then_some(out)
}

/// `text` with each `key = value` line of `set` replaced, or added at the end (`calibrate --preset`).
pub(crate) fn set_preset_keys(text: &str, set: &[(&str, String)]) -> String {
    let mut lines: Vec<String> = text.lines().map(str::to_string).collect();
    for (k, v) in set {
        let line = format!("{k} = {v}");
        let same = |l: &String| l.split_once('=').is_some_and(|(a, _)| a.trim().replace('-', "_") == k.replace('-', "_") && !a.trim_start().starts_with('#'));
        match lines.iter().position(same) { Some(i) => lines[i] = line, None => lines.push(line) }
    }
    lines.join("\n") + "\n"
}

#[cfg(test)]
mod preset_tests {
    #[test]
    fn router_file_has_sections() {
        let (top, v) = super::parse_router("# x\nctx = 4096\n\n[\"fast one\"] # note\nmodel = \"a.gguf\"\n[big]\nmodel = 'b.gguf'\ndevice = [0, 1]\n").unwrap();
        let top: Vec<_> = top.into_iter().map(|(_, k, v)| (k, v.join(","))).collect();
        let v: Vec<_> = v.into_iter().map(|(_, name, l)| (name, l.into_iter().map(|(_, k, v)| (k, v.join(","))).collect::<Vec<_>>())).collect();
        let s = |x: &str| x.to_string();
        assert_eq!(top, [(s("ctx"), s("4096"))]);
        assert_eq!(v, [(s("fast one"), vec![(s("model"), s("a.gguf"))]),
            (s("big"), vec![(s("model"), s("b.gguf")), (s("device"), s("0,1"))])]);
        for bad in ["[a]\nctx\n", "[a]\n[a]\n", "[]\n", "[a\n", "[a] x\n"] { assert!(super::parse_router(bad).is_err(), "{bad}"); }
        // `=` in a header's name or comment does not make it a key line.
        let (_, v) = super::parse_router("[fast] # use temp=0.8\nmodel = \"a.gguf\"\n[\"a=b\"]\nmodel = \"b.gguf\"\n").unwrap();
        assert_eq!(v.iter().map(|x| (x.1.as_str(), x.2.len())).collect::<Vec<_>>(), [("fast", 1), ("a=b", 1)]);
    }
    #[test]
    fn router_sections_override_shared_flags_and_the_command_line_overrides_both() {
        let p = std::env::temp_dir().join(format!("strata-router-{}.toml", std::process::id()));
        std::fs::write(&p, "ctx = 4096\nkv = \"q8\"\naddr = \"127.0.0.1:9000\"\ngpu = true\nvram-margin = 1024\n\n[small]\nmodel = \"s.gguf\"\nctx = 16384\nkv = \"q4\"\ntemp = 0.3\nthink-temp = 0.9\nanswer-temp = 0.6\nple = \"t.gguf\"\n\n[big]\nmodel = \"b.gguf\"\ndevice = [0, 1]\n").unwrap();
        let f = p.to_str().unwrap();
        let args = |extra: &[&str]| ["rustingstrata", "serve", "--router", f].iter().chain(extra).map(std::ffi::OsString::from).collect::<Vec<_>>();
        let (out, r) = super::expand_router(args(&["--kv", "f16"])).unwrap();
        let out: Vec<_> = out.iter().map(|a| a.to_str().unwrap()).collect();
        assert_eq!(out, ["rustingstrata", "serve", "--ctx=4096", "--addr=127.0.0.1:9000", "--gpu", "--vram-margin=1024", "--router", f, "--kv", "f16"]);
        let rf = r.unwrap();
        assert_eq!(rf.path, p);
        let e = &rf.entries;
        let got: Vec<_> = e.iter().map(|e| (e.alias.as_str(), e.model.as_str(), e.engine.ctx, e.engine.kv.as_str(), e.engine.device.clone(), e.ctx_given)).collect();
        assert_eq!(got, [("small", "s.gguf", 16384, "f16", vec![0], true), ("big", "b.gguf", 4096, "f16", vec![0, 1], true)]);
        assert_eq!((e[0].engine.temp, e[1].engine.temp), (Some(0.3), None), "a section's sampling flag reaches its model only");
        assert_eq!((e[0].engine.ple.as_deref(), e[1].engine.ple.as_deref()), (Some(std::path::Path::new("t.gguf")), None), "a section's ple reaches its model only");
        assert_eq!((e[0].engine.think_temp, e[0].engine.answer_temp, e[1].engine.think_temp), (Some(0.9), Some(0.6), None), "a section's think-temp and answer-temp reach its model only");
        assert_eq!((e[0].forced.as_slice(), e[1].forced.as_slice()), (&["temp".to_string(), "think_temp".to_string(), "answer_temp".to_string()][..], &[][..]), "only the sampling flags the file sets are forced over a request's");
        let mut req = super::http::chat_request(br#"{"messages":[{"role":"user","content":"hi"}],"temperature":1.0,"top_p":0.5,"think_temperature":1.0,"answer_temperature":1.0}"#).unwrap();
        req.drop_sampling_of(&e[0].forced);
        assert_eq!((req.temperature, req.top_p, req.think_temperature, req.answer_temperature), (None, Some(0.5), None, None), "a forced flag drops the request's value and no other");
        assert!(e.iter().all(|e| e.engine.gpu && e.engine.vram_margin == ["1024"]), "the server's flags above the sections reach every model");
        std::fs::write(&p, "default_model = \"small\"\nctx = 4096\n[small]\nmodel = \"s.gguf\"\n").unwrap();
        let (out, _) = super::expand_router(args(&[])).unwrap();
        let out: Vec<_> = out.iter().map(|a| a.to_str().unwrap()).collect();
        assert_eq!(out, ["rustingstrata", "serve", "--default-model=small", "--ctx=4096", "--router", f], "`default-model` is a flag of serve, forwarded as one");
        let (out, _) = super::expand_router(args(&["--default-model", "other"])).unwrap();
        let out: Vec<_> = out.iter().map(|a| a.to_str().unwrap()).collect();
        assert_eq!(out, ["rustingstrata", "serve", "--ctx=4096", "--router", f, "--default-model", "other"], "the command line's `--default-model` wins");
        assert!(<super::Cli as clap::Parser>::try_parse_from(["rustingstrata", "serve", "--default-model", "small"]).is_err(), "`--default-model` needs `--router`");
        for (text, msg) in [
            ("[a]\nmodel = \"a.gguf\"\naddr = \"x:1\"\n", "`addr` is a flag of the server"),
            ("[a]\nctx = 1\n", "needs `model"),
            ("model = \"a.gguf\"\n[a]\nmodel = \"a.gguf\"\n", "cannot go above the first [name]"),
            ("ple = \"t.gguf\"\n[a]\nmodel = \"a.gguf\"\n", "`ple` cannot go above the first [name]"),
            ("draft-model = \"d.gguf\"\n[a]\nmodel = \"a.gguf\"\n", "`draft-model` cannot go above the first [name]"),
            ("mtp-model = \"d.gguf\"\n[a]\nmodel = \"a.gguf\"\n", "`mtp-model` cannot go above the first [name]"),
            ("mmproj = \"none\"\n[a]\nmodel = \"a.gguf\"\n", "`mmproj` cannot go above the first [name]"),
            ("lora = \"l.gguf:1\"\n[a]\nmodel = \"a.gguf\"\n", "`lora` cannot go above the first [name]"),
            ("ctx = 1\n", "no [name] section"),
            ("preset = \"p.toml\"\n[a]\nmodel = \"a.gguf\"\n", "`preset` cannot go in a --router file"),
            ("[a]\nmodel = \"a.gguf\"\npreset = \"p.toml\"\n", "`preset` cannot go in a --router file"),
            ("[a]\nmodel = \"a.gguf\"\ndefault-model = \"a\"\n", "`default-model` is a flag of the server: put it above the first [name]"),
            ("default-model = \"a\"\ndefault-model = \"a\"\n[a]\nmodel = \"a.gguf\"\n", "--default-model"),
            ("default-model = [\"a\", \"b\"]\n[a]\nmodel = \"a.gguf\"\n", "--default-model"),
            ("[a]\nmodel = \"a.gguf\"\nctxx = 1\n", "`ctxx` is not a flag of serve"),
        ] {
            std::fs::write(&p, text).unwrap();
            let err = super::expand_router(args(&[])).err().expect(text);
            assert!(format!("{err:#}").contains(msg), "{text}: {err:#}");
        }
        for line in ["gpu = true", "backend = \"vulkan\"", "pin = true", "vram-margin = 512", "addr = \"x:1\""] {
            std::fs::write(&p, format!("[a]\nmodel = \"a.gguf\"\n{line}\n")).unwrap();
            let err = super::expand_router(args(&[])).err().expect(line);
            assert!(format!("{err:#}").contains("is a flag of the server: put it above the first [name]"), "{line}: {err:#}");
        }
        assert!(super::expand_router(args(&["--preset", "x.toml"])).is_err());
        assert!(<super::Cli as clap::Parser>::try_parse_from(["rustingstrata", "serve", "--router", f, "--model", "m.gguf"]).is_err());
        let _ = std::fs::remove_file(&p);
    }
    #[test]
    fn router_models_resolve_and_are_listed_by_alias() {
        let d = std::env::temp_dir().join(format!("strata-router-models-{}", std::process::id()));
        std::fs::create_dir_all(d.join("owner")).unwrap();
        for f in ["a.gguf", "b.gguf", "owner/x-Q4_K_M.gguf"] { std::fs::write(d.join(f), b"GGUF").unwrap(); }
        assert_eq!(super::resolve_model("a.gguf", &d, std::path::Path::new("/nonexistent")).unwrap(), d.join("a.gguf"));
        assert_eq!(super::resolve_model("owner/repo/x-Q4_K_M.gguf", std::path::Path::new(""), &d).unwrap(), d.join("owner/x-Q4_K_M.gguf"));
        let err = super::resolve_model("missing.gguf", &d, &d).unwrap_err();
        assert!(format!("{err:#}").contains("not a Hugging Face model"), "{err:#}");
        let Some(super::Cmd::Serve { engine, .. }) = <super::Cli as clap::Parser>::try_parse_from(["rustingstrata", "serve"]).unwrap().cmd else { panic!() };
        let routed = [super::Routed { alias: "fast".into(), path: d.join("a.gguf"), engine, ctx_given: false, device_given: false, forced: vec![] }];
        assert_eq!(super::default_target("fast", &routed, &d, &d).unwrap().path, d.join("a.gguf"));
        assert_eq!(super::default_target("b.gguf", &routed, &d, &d).unwrap().path, d.join("b.gguf"));
        let err = super::default_target("missing.gguf", &routed, &d, &d).unwrap_err();
        assert!(format!("{err:#}").contains("not a Hugging Face model"), "{err:#}");
        let ids: Vec<_> = super::offered(&d, None, &[], &routed).into_iter().filter(|m| m.1.path.starts_with(&d)).map(|m| m.0).collect();
        assert_eq!(ids, ["fast", "b.gguf", "owner/x-Q4_K_M.gguf"]);
        // A relative or dot-segment router path to the same file must still deduplicate against `--models-dir`.
        let sub = d.join("cfg");
        std::fs::create_dir_all(&sub).unwrap();
        let Some(super::Cmd::Serve { engine, .. }) = <super::Cli as clap::Parser>::try_parse_from(["rustingstrata", "serve"]).unwrap().cmd else { panic!() };
        let routed_dot = [super::Routed { alias: "fast".into(), path: sub.join("../a.gguf"), engine, ctx_given: false, device_given: false, forced: vec![] }];
        let ids_dot: Vec<_> = super::offered(&d, None, &[], &routed_dot).into_iter().filter(|m| m.1.path.starts_with(&d)).map(|m| m.0).collect();
        assert_eq!(ids_dot, ["fast", "b.gguf", "owner/x-Q4_K_M.gguf"]);
        assert!(super::same_file(&d.join("a.gguf"), &sub.join("../a.gguf")));
        let _ = std::fs::remove_dir_all(&d);
    }
    #[test]
    fn router_switches_presets_on_the_same_file() {
        let p = std::env::temp_dir().join(format!("strata-router-presets-{}.toml", std::process::id()));
        std::fs::write(&p, "[precise]\nmodel = 'a.gguf'\ntemp = 0\n[creative]\nmodel = 'a.gguf'\ntemp = 0.9\ntop-p = 0.8\n").unwrap();
        let (_, router) = super::expand_router(["rustingstrata", "serve", "--router", p.to_str().unwrap()].map(std::ffi::OsString::from).to_vec()).unwrap();
        std::fs::remove_file(&p).unwrap();
        let routed: Vec<_> = router.unwrap().entries.into_iter().map(|r| super::Routed {
            alias: r.alias, path: r.model.into(), engine: r.engine, ctx_given: r.ctx_given, device_given: r.device_given, forced: r.forced,
        }).collect();
        let dir = p.parent().unwrap();
        let first = super::ModelTarget::by_path("a.gguf".into(), &routed);
        let second = super::default_target("creative", &routed, dir, dir).unwrap();
        assert_eq!(first.path, second.path);
        assert!(!first.same(&second));
        let switch = |want, loaded: &super::ModelTarget| {
            let name = loaded.route(&routed).unwrap().alias.clone();
            super::Serving::other_model(want, Some((loaded, name)), &routed, || panic!("section lookup scanned the folders"))
        };
        let creative = switch("creative", &first).unwrap();
        assert!(creative.same(&second));
        let r = creative.route(&routed).unwrap();
        assert_eq!(r.engine.temp, Some(0.9));
        assert_eq!(r.forced, ["temp", "top_p"]);
        assert!(switch("creative", &creative).is_none(), "a parked chat must not switch again after the load");
        let precise = switch("precise", &creative).unwrap();
        assert!(precise.same(&first));
        let r = precise.route(&routed).unwrap();
        assert_eq!(r.engine.temp, Some(0.0));
        assert_eq!(r.forced, ["temp"]);
    }
    #[test]
    fn router_section_name_beats_even_the_loaded_filename() {
        let Some(super::Cmd::Serve { engine, .. }) = <super::Cli as clap::Parser>::try_parse_from(["rustingstrata", "serve"]).unwrap().cmd else { panic!() };
        let route = |alias: &str, file: &str| super::Routed {
            alias: alias.into(), path: file.into(), engine: engine.clone(), ctx_given: false, device_given: false, forced: vec![],
        };
        for (alias, file) in [("fast", "fast.gguf"), ("big-00001-of-00002", "big-00001-of-00002.gguf")] {
            let mut routed = [route("legacy", file), route(alias, "new.gguf")];
            for _ in 0..2 {
                let pick = |want, loaded: Option<&str>| {
                    let current = loaded.map(|name| super::ModelTarget::by_alias(name, &routed).unwrap());
                    super::Serving::other_model(want, current.as_ref().zip(loaded.map(String::from)), &routed,
                        || routed.iter().enumerate().map(|(i, r)| (r.alias.clone(), super::ModelTarget::routed(i, r), 0)).collect())
                        .map(|t| t.path)
                };
                assert_eq!(pick(alias, None), Some("new.gguf".into()));
                assert_eq!(pick(alias, Some("legacy")), Some("new.gguf".into()));
                assert_eq!(pick("legacy", Some(alias)), Some(file.into()));
                assert_eq!(pick(alias, Some(alias)), None);
                assert_eq!(pick("legacy", Some("legacy")), None);
                assert_eq!(pick("new", None), Some("new.gguf".into()));
                assert_eq!(pick("unknown", None), None);
                routed.reverse();
            }
        }
    }
    #[test]
    fn router_section_name_finds_the_loaded_file_by_another_path() {
        let d = std::env::temp_dir().join(format!("strata-router-other-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("cfg")).unwrap();
        std::fs::write(d.join("a.gguf"), b"GGUF").unwrap();
        let Some(super::Cmd::Serve { engine, .. }) = <super::Cli as clap::Parser>::try_parse_from(["rustingstrata", "serve"]).unwrap().cmd else { panic!() };
        let routed = [super::Routed { alias: "fast".into(), path: d.join("cfg/../a.gguf"), engine, ctx_given: false, device_given: false, forced: vec![] }];
        let other = super::ModelTarget::by_path(d.join("a.gguf"), &routed);
        assert!(super::Serving::other_model("fast", Some((&other, "fast".into())), &routed, Vec::new).is_none());
        let _ = std::fs::remove_dir_all(&d);
    }
    #[test]
    fn router_device_zero_marks_device_given_and_updates_ds_devices() {
        let p = std::env::temp_dir().join(format!("strata-router-dev0-{}.toml", std::process::id()));
        std::fs::write(&p, "device = [0, 1]\n[small]\nmodel = \"a.gguf\"\ndevice = 0\n[big]\nmodel = \"b.gguf\"\n").unwrap();
        let (_, r) = super::expand_router(["rustingstrata", "serve", "--router", p.to_str().unwrap()].map(std::ffi::OsString::from).to_vec()).unwrap();
        let e = &r.unwrap().entries;
        assert_eq!((&e[0].engine.device[..], e[0].device_given), (&[0][..], true));
        assert_eq!((&e[1].engine.device[..], e[1].device_given), (&[0, 1][..], true));
        // Without top-level `device`, only the section setting `device = 0` marks `device_given`.
        std::fs::write(&p, "[small]\nmodel = \"a.gguf\"\ndevice = 0\n[plain]\nmodel = \"b.gguf\"\n").unwrap();
        let (_, r) = super::expand_router(["rustingstrata", "serve", "--router", p.to_str().unwrap()].map(std::ffi::OsString::from).to_vec()).unwrap();
        let e = &r.unwrap().entries;
        assert_eq!((&e[0].engine.device[..], e[0].device_given), (&[0][..], true));
        assert_eq!((&e[1].engine.device[..], e[1].device_given), (&[0][..], false));
        // A section that names `device = 0` runs there, not on every GPU.
        e[0].engine.apply(e[0].device_given).unwrap();
        assert_eq!(super::settings::get().devices, [0]);
        super::settings::update(|s| *s = Default::default());
        let _ = std::fs::remove_file(&p);
    }
    #[test]
    fn parses_values() {
        let v = super::parse_preset("# x\nctx = 4096\nkv = \"q8\" # note\nmodel = 'C:\\m.gguf'\ndevice = [0, 1]\nx_y = true\n").unwrap();
        let v: Vec<_> = v.into_iter().map(|(_, k, v)| (k, v)).collect();
        assert_eq!(v, [("ctx", vec!["4096"]), ("kv", vec!["q8"]), ("model", vec!["C:\\m.gguf"]), ("device", vec!["0", "1"]), ("x_y", vec!["true"])]
            .map(|(k, v)| (k.to_string(), v.into_iter().map(String::from).collect::<Vec<_>>())));
        assert_eq!(super::preset_values(r#""a\"b""#).unwrap(), ["a\"b"]);
        for bad in ["ctx", "= 1", "ctx = ", "ctx = 1 2", "ctx = \"x", "d = [1, 2", "a b = 1"] { assert!(super::parse_preset(bad).is_err(), "{bad}"); }
    }
    #[test]
    fn command_line_wins_and_other_commands_keys_are_skipped() {
        let p = std::env::temp_dir().join(format!("strata-preset-{}.toml", std::process::id()));
        std::fs::write(&p, "ctx = 4096\nkv = \"q8\"\nfixed_experts = true\nllama_numerics = false\napi_key = \"x\"\n").unwrap();
        let args = ["rustingstrata", "chat", "--model", "m.gguf", "--preset", p.to_str().unwrap(), "--ctx", "8192"].map(std::ffi::OsString::from).to_vec();
        let out = super::expand_preset(args).unwrap();
        let out: Vec<_> = out.iter().map(|a| a.to_str().unwrap()).collect();
        assert_eq!(out, ["rustingstrata", "chat", "--kv=q8", "--fixed-experts", "--model", "m.gguf", "--preset", p.to_str().unwrap(), "--ctx", "8192"]);
        let m = super::cli_command().try_get_matches_from(&out).unwrap();
        let Some(super::Cmd::Chat { engine, .. }) = <super::Cli as clap::FromArgMatches>::from_arg_matches(&m).unwrap().cmd else { panic!() };
        assert_eq!((engine.ctx, engine.kv.as_str(), engine.fixed_experts), (8192, "q8", true));
        std::fs::write(&p, "ctxx = 1\n").unwrap();
        let err = super::expand_preset(["rustingstrata", "chat", "--preset", p.to_str().unwrap()].map(std::ffi::OsString::from).to_vec()).unwrap_err();
        assert!(format!("{err:#}").contains("`ctxx` is not a flag"), "{err:#}");
        // A preset does not name a router, for `serve` or for the commands that would skip the key.
        std::fs::write(&p, "router = \"r.toml\"\n").unwrap();
        for cmd in ["serve", "chat"] {
            let err = super::expand_preset(["rustingstrata", cmd, "--preset", p.to_str().unwrap()].map(std::ffi::OsString::from).to_vec()).unwrap_err();
            assert!(format!("{err:#}").contains("`router` cannot go in a preset"), "{cmd}: {err:#}");
        }
        let _ = std::fs::remove_file(&p);
    }
    #[test]
    fn calibration_replaces_keys_in_place() {
        let t = "# mine\nmodel = \"m.gguf\"\nchunk = 512 # old\n#mtp = 9\n";
        assert_eq!(super::set_preset_keys(t, &[("chunk", "2048".into()), ("mtp", "2".into())]),
            "# mine\nmodel = \"m.gguf\"\nchunk = 2048\n#mtp = 9\nmtp = 2\n");
    }
}
