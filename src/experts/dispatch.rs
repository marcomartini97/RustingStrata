//! Schedule ungated experts for one sequence or for one token from each of several slots.
//! A batch shares weight reads but counts as independent decodes in the usage cache.
use super::{Cache, card, tune, ungated::{self, Experts, Pick, Reads, Shape}};
use crate::{backend::{Backend, DeviceTimer}, tensor::mat::dev};
use anyhow::Result;
use std::{sync::Mutex, time::Instant};

/// The model provides the location of the projected inputs and the scratch
/// space for the layer. The dispatch owns the order and lifetime of device work.
pub(crate) trait Device: Send {
    fn experts_of<'d>(&mut self, dev: &'d dev::Dev, il: usize, shape: &Shape, n: usize)
        -> (&'d dyn Backend, &mut card::Card, u64);
    /// Queue experts of a chunk of `n` tokens on layer `il`'s GPU. True if it has sums for `finish_moe`.
    fn run_experts(&mut self, dev: &dev::Dev, il: usize, x: &Experts, jobs: &[card::Job], n: usize) -> Result<bool> {
        let (be, card, input) = self.experts_of(dev, il, &x.shape, n);
        card.chunk(dev, be, &x.shape, x.types(), jobs, input, n)
    }
    /// `run_experts` for one token.
    fn run_token(&mut self, dev: &dev::Dev, il: usize, x: &Experts, experts: &[(card::Held, f32)]) -> Result<()> {
        let (be, card, input) = self.experts_of(dev, il, &x.shape, 1);
        card.token(dev, be, &x.shape, experts, input)
    }
}

pub(crate) struct Inputs<'p, 'a> {
    pub il: usize,
    pub experts: &'p Experts<'a>,
    pub cache: Option<&'p Cache>,
    pub logits: &'p [f32],
    pub latent: &'p [f32],
    pub scratch: &'p mut Vec<f32>,
}

#[derive(Default)]
pub(crate) struct Stats {
    pub hits: usize, pub misses: usize,
    pub resident: usize, pub copied: usize, pub cpu: usize,
    pub cpu_ms: f64, pub gpu_ms: f64,
}

pub(crate) struct Dispatch {
    n: usize,
    batch: bool,
    overlap: bool,
    host: bool,
    allow_copy: bool,
    share: f64,
    fixed: bool,
    rates: Option<tune::Fit>,
    timers: Vec<(Box<dyn DeviceTimer>, tune::Ran)>,
    picks: Vec<Pick>,
    pub stats: Stats,
}

#[derive(Clone, Copy)]
pub(crate) enum Route {
    Host,
    Token,
    Rows { copies: bool },
}

impl Dispatch {
    pub fn new(tuner: &tune::Tuner, n: usize, first: bool, batch: bool, overlap: bool, host: bool) -> Self {
        let (share, fixed) = if batch { (tuner.together(), true) } else { tuner.share(n, first) };
        let allow_copy = !host && if batch { share < 1. } else { n >= 32 && tuner.user.is_none_or(|f| f < 1.) };
        Self { n, batch, overlap, host, allow_copy, share: share as f64, fixed,
            rates: if fixed { None } else { tuner.fit() }, timers: vec![], picks: vec![], stats: Stats::default() }
    }

    pub fn queue_ahead(&self) -> bool {
        !self.batch && self.n <= super::ahead::TOKENS && self.overlap && self.share > 0. && crate::settings::get().gpu_picks
    }

    pub fn route(&self, x: &Experts, exl3: bool) -> Route {
        let copies = self.allow_copy && (!x.exl3() || exl3);
        if self.n == 1 && x.loaded() > 0 { Route::Token }
        else if self.n > 1 && x.on_gpu() && (copies || x.loaded() > 0) { Route::Rows { copies } }
        else { Route::Host }
    }

    pub fn can_defer(&self, route: Route) -> bool {
        !self.batch && self.overlap && self.n >= 32 && matches!(route, Route::Rows { .. })
    }

    /// The caller supplies the device operations. Deferred attention is included in
    /// the device measurement only when it runs alongside the CPU experts.
    pub fn run<D: Device>(&mut self, route: Route, input: Inputs, defer: bool,
        device: &mut D, dev: &Mutex<dev::Dev>, card: usize,
        attention: impl FnOnce(&mut D) -> Result<()> + Send,
    ) -> Result<(Vec<f32>, bool)> {
        let Inputs { il, experts: x, cache, logits, latent, scratch } = input;
        let n = self.n;
        let picks = &mut self.picks;
        x.route(logits, picks);
        if let Some(t) = cache { t.routed(il, if self.batch { 1 } else { n }, picks.iter().map(|r| r.0)); }
        let reads = Reads { il, cache, all: false };
        let mut y = vec![0.; n * x.shape.output];
        let stats = &mut self.stats;
        let copies = match route {
            Route::Host => unreachable!("host-only layers do not dispatch GPU work"),
            Route::Token => {
                let (held, missed, copied) = x.split_token(picks, if self.host { 1. } else { self.share });
                stats.hits += held.len() - copied;
                stats.misses += missed.len() + copied;
                let t = Instant::now();
                attention(device)?;
                device.run_token(&dev.lock().unwrap(), il, x, &held)?;
                stats.gpu_ms += t.elapsed().as_secs_f64() * 1e3;
                let t = Instant::now();
                x.add_rows(latent, picks, &missed, reads, scratch, &mut y);
                stats.cpu_ms += t.elapsed().as_secs_f64() * 1e3;
                return Ok((y, !held.is_empty()));
            }
            Route::Rows { copies } => copies,
        };
        let mib = x.mib();
        let split = x.split(picks, |count, resident| {
            if !copies { vec![] }
            else if self.batch { ungated::heaviest(count, resident, self.share) }
            else { ungated::to_copy(count, resident, self.rates.as_ref(), self.share, mib, defer) }
        });
        stats.hits += split.gpu_picks();
        stats.misses += split.cpu.len();
        stats.resident += split.jobs.len() - split.copied;
        stats.copied += split.copied;
        stats.cpu += split.cpu_experts;
        let work = defer || !split.jobs.is_empty();
        let measure = copies && !self.fixed && work;
        let gpu = || {
            let start = || dev.lock().unwrap().parts[card].be.device_timer();
            let t = Instant::now();
            let mut timer = if measure && defer { start()? } else { None };
            attention(device)?;
            if measure && !defer { timer = start()?; }
            let any = device.run_experts(&dev.lock().unwrap(), il, x, &split.jobs, n)?;
            let ms = t.elapsed().as_secs_f64() * 1e3;
            if let Some(t) = &mut timer { t.stop()?; }
            Ok((any, ms, timer))
        };
        let cpu = || x.add_rows(latent, picks, &split.cpu, reads, scratch, &mut y);
        let both = self.overlap && if self.batch { split.copied > 0 } else { work };
        let ((any, ms, timer), cpu_secs) = crate::engine::overlap::beside(both, gpu, cpu)?;
        if let Some(t) = timer {
            self.timers.push((t, tune::Ran {
                cpu_secs, cpu_work: split.cpu.len() as f32 * mib, gpu_secs: 0.,
                gpu_work: split.gpu_picks() as f32 * mib, copied: split.copied as f32 * mib, attention: defer,
            }));
        }
        stats.cpu_ms += cpu_secs as f64 * 1e3;
        stats.gpu_ms += ms;
        Ok((y, any))
    }

    /// Read timers only after the output is available, avoiding per-layer synchronization.
    pub fn learn(&mut self, tuner: &tune::Tuner) -> Result<(f32, f32)> {
        let mut ran = Vec::with_capacity(self.timers.len());
        for (t, r) in self.timers.drain(..) { ran.push(tune::Ran { gpu_secs: t.elapsed()?.as_secs_f32(), ..r }); }
        if !ran.is_empty() { tuner.learn(&ran); }
        Ok(ran.iter().fold((0., 0.), |(g, c), r| (g + r.gpu_secs, c + r.cpu_secs)))
    }
}
