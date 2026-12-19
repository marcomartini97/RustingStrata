use super::Model;
pub use crate::deepseek::chat::gpu_defaults;
use crate::{chat::Msg, gguf::Gguf, tokenizer::Tokenizer};
use std::io::{BufRead, Write};

fn render(msgs: &[Msg], effort: &str) -> anyhow::Result<String> {
    anyhow::ensure!(
        matches!(effort, "low" | "high" | "max"),
        "invalid reasoning effort"
    );
    let mut first = true;
    let mut s = String::new();
    for m in msgs {
        anyhow::ensure!(
            m.images.is_empty() && m.calls.is_empty(),
            "NemoChonk only supports text messages"
        );
        let text = &m.content;
        match m.role.as_str() {
            "system" => s += &format!("[SYSTEM_PROMPT]{text}[/SYSTEM_PROMPT]"),
            "user" => {
                if first {
                    s += &format!(
                        "[MODEL_SETTINGS]{{\"reasoning_effort\": \"{effort}\"}}[/MODEL_SETTINGS]"
                    );
                    first = false;
                }
                s += &format!("[INST]{text}[/INST]");
            }
            "assistant" => s += &format!("{text}</s>"),
            _ => anyhow::bail!("unsupported NemoChonk role {}", m.role),
        }
    }
    Ok(s)
}
/// Greedy decode of up to `n` tokens after `logits`; `piece` gets each new piece of text and returns false to stop.
/// Returns the tokens and whether the model ended the reply itself.
fn decode(
    m: &mut Model,
    tok: &Tokenizer,
    lim: &mut Option<crate::grammar::Constraint>,
    mut logits: Vec<f32>,
    n: usize,
    mut piece: impl FnMut(&str) -> bool,
) -> (Vec<u32>, bool) {
    let eos = tok.eos_ids();
    let (mut out, mut shown) = (vec![], 0);
    for i in 0..n {
        let next = crate::grammar::greedy(lim, &mut logits);
        if eos.contains(&next) {
            return (out, true);
        }
        out.push(next);
        crate::term::decoded(1);
        let s = tok.decode(&out).unwrap_or_default();
        if !s.ends_with('\u{FFFD}') && s.len() > shown && s.is_char_boundary(shown) {
            if !piece(&s[shown..]) {
                break;
            }
            shown = s.len();
        }
        if i + 1 < n {
            logits = m.step(next);
        }
    }
    (out, false)
}

fn show(s: &str) -> bool {
    print!("{s}");
    std::io::stdout().flush().is_ok()
}

/// `rustingstrata generate`: raw prompt (no template), greedy, prints the continuation.
pub fn generate(g: &Gguf, prompt: &str, n: usize) -> anyhow::Result<()> {
    gpu_defaults();
    let tok = Tokenizer::from_gguf(g)?;
    let mut m = Model::new(g)?;
    let max_ctx = m.cfg.n_ctx;
    let ids = tok.encode_special(prompt, true)?;
    anyhow::ensure!(
        !ids.is_empty() && ids.len() < max_ctx,
        "{}",
        crate::serve::too_long(ids.len(), max_ctx)
    );
    if std::env::var_os("STRATA_DS_TRACE").is_some() {
        crate::say!("prompt tokens: {ids:?}");
    }
    let logits = m.prefill(&ids);
    let (out, _) = decode(
        &mut m,
        &tok,
        &mut None,
        logits,
        n.min(max_ctx - ids.len()),
        show,
    );
    if std::env::var_os("STRATA_DS_TRACE").is_some() {
        crate::say!("\noutput tokens: {out:?}");
    }
    println!();
    Ok(())
}

pub fn chat(g: &Gguf, system: Option<String>, n: usize, think: bool) -> anyhow::Result<()> {
    gpu_defaults();
    let tok = Tokenizer::from_gguf(g)?;
    let mut m = Model::new(g)?;
    let mut msgs: Vec<_> = system.iter().map(|s| Msg::new("system", s)).collect();
    let mut cached = vec![];
    loop {
        print!("{}", crate::term::prompt());
        std::io::stdout().flush()?;
        let mut line = String::new();
        if std::io::stdin().lock().read_line(&mut line)? == 0 {
            break;
        }
        if line.trim().is_empty() {
            continue;
        }
        msgs.push(Msg::new("user", line.trim_end()));
        let ids = tok.encode_special(&render(&msgs, if think { "high" } else { "low" })?, true)?;
        anyhow::ensure!(ids.len() < m.cfg.n_ctx, "context full");
        if !ids.starts_with(&cached) {
            m.reset();
            cached.clear();
        }
        let logits = m.prefill(&ids[cached.len()..]);
        let left = m.cfg.n_ctx - ids.len();
        let (out, stopped) = decode(&mut m, &tok, &mut None, logits, n.min(left), show);
        msgs.push(Msg::new("assistant", &tok.decode(&out)?));
        cached = ids;
        cached.extend_from_slice(&out[..out.len().saturating_sub(usize::from(!stopped))]);
        println!();
    }
    Ok(())
}
pub fn serve<'a>(
    g: &'a Gguf,
    tok: &'a Tokenizer,
    name: &'a str,
) -> anyhow::Result<crate::serve::Own<'a>> {
    use anyhow::Context;
    use serde_json::json;
    gpu_defaults();
    let mut m = Model::new(g)?;
    m.warm_host(g);
    crate::serve::warm_up(tok, |ids| {
        m.prefill(ids);
        m.reset();
    })?;
    let max_ctx = m.cfg.n_ctx;
    let mut cached = Vec::new();
    Ok(Box::new(
        move |c: &mut std::net::TcpStream, q: &crate::serve::ChatRequest| {
            let mut lim = crate::grammar::Constraint::new(q, tok)?;
            anyhow::ensure!(q.tools.is_empty(), "NemoChonk only supports text messages");
            let text = render(
                &q.messages,
                q.reasoning_effort
                    .as_deref()
                    .unwrap_or(if q.think == Some(false) {
                        "low"
                    } else {
                        "high"
                    }),
            )?;
            let ids = tok
                .encode_special(&text, true)
                .ok()
                .filter(|i| !i.is_empty())
                .context("cannot encode prompt")?;
            anyhow::ensure!(
                ids.len() < max_ctx,
                "{}",
                crate::serve::too_long(ids.len(), max_ctx)
            );
            let t = std::time::Instant::now();
            let keep = if cached.len() < ids.len() && ids.starts_with(&cached) {
                cached.len()
            } else {
                m.reset();
                0
            };
            if q.stream && !q.head_sent {
                let _ = write!(c, "{}", crate::serve::sse_head(c));
            }
            let logits = crate::serve::alive(c, q.stream, || m.prefill(&ids[keep..]));
            let prefill_s = t.elapsed().as_secs_f64();
            let n = q.max_tokens.unwrap_or(usize::MAX).min(max_ctx - ids.len());
            let chunk = |d: serde_json::Value, fin: Option<&str>| json!({"object": "chat.completion.chunk", "model": name, "choices": [{"index": 0, "delta": d, "finish_reason": fin}]});

            let mut hold = crate::chat::Hold::new(false, q.stop.clone());
            let mut alive = std::time::Instant::now();
            let (out, stopped) = decode(&mut m, &tok, &mut lim, logits, n, |p| {
                let t = hold.push(p);
                (!q.stream
                    || if t.is_empty() {
                        crate::serve::held(c, &mut alive)
                    } else {
                        write!(c, "data: {}\n\n", chunk(json!({"content": t}), None)).is_ok()
                    })
                    && !hold.stopped
            });
            cached = ids.clone();
            cached.extend_from_slice(&out[..out.len().saturating_sub(usize::from(!stopped))]);
            if let Some(table) = &mut m.lookup {
                table.save();
            }
            let done = if stopped || hold.stopped {
                "stop"
            } else {
                "length"
            };
            let d = crate::serve::Done {
                prompt: ids.len(),
                cached: keep,
                completion: out.len(),
                prefill_s,
                finish: done,
                drafts: None,
            };
            let timings = d.timings(t);
            let usage = json!({"prompt_tokens": ids.len(), "completion_tokens": out.len(), "total_tokens": ids.len() + out.len(), "prompt_tokens_details": {"cached_tokens": keep}});
            if q.stream {
                if !hold.rest().is_empty() {
                    let _ = write!(
                        c,
                        "data: {}\n\n",
                        chunk(json!({"content":hold.rest()}), None)
                    );
                }
                let mut last = chunk(json!({}), Some(done));
                last["usage"] = usage.clone();
                last["timings"] = timings;
                let _ = write!(c, "data: {last}\n\n");
                if q.include_usage {
                    let _ = write!(
                        c,
                        "data: {}\n\n",
                        json!({"object": "chat.completion.chunk", "model": name, "choices": [], "usage": usage})
                    );
                }
                let _ = write!(c, "data: [DONE]\n\n");
            } else {
                let message = json!({"role":"assistant","content":hold.text});
                let b = json!({"object": "chat.completion", "model": name, "choices": [{"index": 0, "message": message, "finish_reason": done}], "usage": usage, "timings": timings});
                crate::serve::send(c, "200 OK", "application/json", &b.to_string());
            }
            Ok(d)
        },
    ))
}

#[test]
fn settings_only_precede_first_turn() {
    let s = render(
        &[
            Msg::new("system", "hello"),
            Msg::new("user", "A"),
            Msg::new("assistant", "B"),
            Msg::new("user", "C"),
        ],
        "low",
    )
    .unwrap();
    assert_eq!(
        s,
        r#"[SYSTEM_PROMPT]hello[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]A[/INST]B</s>[INST]C[/INST]"#
    );
}
