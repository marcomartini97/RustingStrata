//! The layers of a model on several cards. A model does not take part in it: `Mat::load` puts `blk.N.*` on the card of
//! layer N and the output matrix on the last one, and what a layer computes runs where its weights are.
use crate::tensor::mat::dev::Dev;
use crate::files::gguf::Gguf;
use anyhow::{Context, Result, ensure};
use std::sync::Arc;

/// Layer shares of `--split`: one positive number per device, such as `60,40`.
pub fn shares(spec: &str, n: usize) -> Result<Vec<f64>> {
    let v = spec.split(',').map(|s| s.trim().parse::<f64>().ok().filter(|x| x.is_finite() && *x > 0.0)
        .with_context(|| format!("--split {spec}: `{}` is not a positive number", s.trim()))).collect::<Result<Vec<_>>>()?;
    ensure!(v.len() == n, "--split {spec}: {} share(s) for {n} device(s) (give one per device in --device order)", v.len());
    Ok(v)
}

/// The ends of the layer ranges (after a leading 0) of `n` layers split in proportion to `share`.
pub fn ends(share: &[f64], n: usize) -> Vec<usize> {
    let total: f64 = share.iter().sum();
    let (mut ends, mut acc) = (vec![0], 0.0);
    for f in share { acc += f; ends.push((acc / total * n as f64).round() as usize); }
    ends
}

/// The card of each of `n` layers: by `--split`, else in proportion to the weights that fit on each card.
fn plan(n: usize, budgets: &[usize], spec: Option<&str>) -> Result<Vec<usize>> {
    if budgets.len() <= 1 { return Ok(vec![0; n]); }
    let share = match spec.map(str::trim).filter(|s| !s.is_empty()) {
        Some(s) => shares(s, budgets.len())?,
        None => budgets.iter().map(|&b| b.max(1) as f64).collect(),
    };
    let ends = ends(&share, n);
    Ok((0..n).map(|il| ends[1..].iter().position(|&e| il < e).unwrap_or(budgets.len() - 1)).collect())
}

fn describe(cards: &[usize]) -> String {
    let runs = cards.chunk_by(|a, b| a == b).scan(0, |at, r| { let a = *at; *at += r.len(); Some(format!("GPU {} [{a}..={}]", r[0], *at - 1)) });
    runs.collect::<Vec<_>>().join(", ")
}

/// The split of the first file that asked for one, by its address. Another file (a drafter) goes where there is room.
#[derive(Default)]
pub(crate) struct Split(Option<(usize, Arc<[usize]>)>);

/// The card of each layer of `g`. Empty: the layers of this file are not split.
pub(crate) fn cards(d: &mut Dev, g: &Gguf) -> Result<Arc<[usize]>> {
    let id = std::ptr::from_ref(g) as usize;
    if let Some((of, c)) = &d.split.0 { return Ok(if *of == id { c.clone() } else { Arc::new([]) }); }
    let set = crate::settings::get();
    let arch = g.meta.get("general.architecture").and_then(|v| v.as_str()).unwrap_or("");
    let spec = set.split.as_deref();
    let c: Arc<[usize]> = if d.parts.len() < 2 { Arc::new([]) }
        else if set.place.plain_first {
            if spec.is_some() { crate::say!("warning: --split is ignored: {arch} keeps its layers on the first GPU while they fit"); }
            Arc::new([])
        }
        // It sizes its layers before it loads them, unless told otherwise.
        else if d.deepseek && spec.is_none() { Arc::new([]) }
        else {
            let n = g.meta.get(&format!("{arch}.block_count")).and_then(|v| v.as_u64()).with_context(|| format!("no {arch}.block_count"))? as usize;
            let c = plan(n, &d.part_budgets(), spec)?;
            crate::say!("{arch}: {n} layers on {} GPUs: {}", d.parts.len(), describe(&c));
            c.into()
        };
    d.split.0 = Some((id, c.clone()));
    Ok(c)
}

/// The card for the tensor `name` of `g`. None: any with room.
pub(crate) fn card(d: &mut Dev, g: &Gguf, name: &str) -> Result<Option<usize>> {
    if d.parts.len() < 2 { return Ok(None); }
    let c = cards(d, g)?;
    let layer = name.strip_prefix("blk.").and_then(|s| s.split('.').next()?.parse::<usize>().ok());
    Ok(match layer { Some(il) => c.get(il).or(c.last()), None if name.starts_with("output") => c.last(), None => c.first() }.copied())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layers_follow_the_shares() {
        let count = |budgets: &[usize], spec| { let c = plan(40, budgets, spec).unwrap(); assert!(c.is_sorted()); (0..budgets.len().max(1)).map(|k| c.iter().filter(|&&x| x == k).count()).collect::<Vec<_>>() };
        assert_eq!(count(&[], None), [40]);
        assert_eq!(count(&[8], None), [40]);
        assert_eq!(count(&[8, 8], None), [20, 20]);
        assert_eq!(count(&[4, 12], None), [10, 30]);
        assert_eq!(count(&[8, 8], Some("30,70")), [12, 28]);
        assert_eq!(count(&[8; 3], Some("1,2,1")), [10, 20, 10]);
        assert_eq!(count(&[8, 8], Some("1000,1")), [40, 0]);
        assert!(plan(40, &[8; 2], Some("30,30,40")).is_err());
        assert_eq!(describe(&[0, 0, 1]), "GPU 0 [0..=1], GPU 1 [2..=2]");
    }
}
