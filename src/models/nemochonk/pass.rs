//! Operations on the three residual streams. A batch has one mixer state per slot.
//! Consecutive rows of one sequence instead advance a single mixer.
use super::*;
use crate::{engine::forward::{Plan, Stack}, experts::{ahead::Ahead, dispatch::{Dispatch, Inputs, Route}}};
use std::time::Instant;

struct Pass<'p, 's, 'a> {
    slots: &'p mut [&'s mut Model<'a>],
    pipe: &'p mut device::GpuPipe,
    dev: &'p std::sync::Mutex<mat::dev::Dev>,
    n: usize,
    ahead: Option<Ahead>,
    dispatch: Dispatch,
    logits: Vec<f32>,
    latent: Vec<f32>,
    profile: Profile,
}

#[derive(Default)]
struct Profile {
    enabled: bool,
    prep: f64,
    delta: f64,
    attention: f64,
    experts: f64,
    finish: f64,
    dense: f64,
}

impl Profile {
    fn start(&self) -> Option<Instant> { self.enabled.then(Instant::now) }
    fn report(&self, n: usize, batch: bool, t: Instant, stats: &crate::experts::dispatch::Stats) {
        static BATCH: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        static DECODE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let total = ms(Some(t));
        if batch {
            if BATCH.fetch_add(1, Ordering::Relaxed) % 32 == 15 {
                eprintln!("[nemo-prof batch B={n}] total={total:.2}ms prep={:.2} main={:.2} moe_wall={:.2} (cpu={:.2} gpu={:.2} res={} stream={} cpu_e={}) finish={:.2}",
                    self.prep, self.delta + self.attention, self.experts, stats.cpu_ms, stats.gpu_ms, stats.resident, stats.copied, stats.cpu, self.finish);
            }
        } else if n > 1 || DECODE.fetch_add(1, Ordering::Relaxed) % 32 == 15 {
            eprintln!("[nemo-prof n={n}] total={total:.2}ms prep={:.2} delta={:.2} attn={:.2} moe_wall={:.2} (cpu={:.2} gpu={:.2}) finish={:.2} non_moe={:.2} gpu_hits={} cpu_miss={}",
                self.prep, self.delta, self.attention, self.experts, stats.cpu_ms, stats.gpu_ms, self.finish, self.dense, stats.hits, stats.misses);
        }
    }
}

fn ms(t: Option<Instant>) -> f64 { t.map_or(0., |t| t.elapsed().as_secs_f64() * 1e3) }

impl<'a> Model<'a> {
    pub(super) fn gpu_rows(slots: &mut [&mut Self], emb: &[f32], n: usize, first: bool, all: bool) -> Result<Option<Hidden>> {
        let batch = slots.len() > 1;
        let model = &slots[0];
        let profile = Profile { enabled: nemo_prof_enabled(), ..Default::default() };
        let start = profile.start();
        let host = model.host.clone();
        let _busy = host.as_ref().map(|h| h.busy());
        let (Some(shared), Some(dev)) = (model.pipe.clone(), mat::dev::get()) else { return Ok(None) };
        let mut guard = shared.lock().unwrap();
        let pipe = &mut *guard;
        let cfg = &model.cfg;
        {
            let d = dev.lock().unwrap();
            let ready = model.layers.iter().enumerate().all(|(il, l)| {
                if batch {
                    l.on_card(&d, pipe.card_of(il)) && slots.iter().all(|s| !matches!(&s.layers[il].mixer, Mixer::Delta(d) if d.disabled))
                } else { pipe.layer_eligible(&d, il, l, n, cfg.top) }
            });
            // Fallback is safe only before the first layer has advanced.
            if !ready || pipe.ensure(&d, n, cfg.n_expert).is_err() || pipe.init_streams(&d, emb, n).is_err() {
                return Ok(None);
            }
        }
        let dispatch = Dispatch::new(&model.tuner, n, first, batch, model.overlap, host.is_some());
        let ahead = if dispatch.queue_ahead() { pipe.ahead(&dev.lock().unwrap(), &model.layers, cfg, n)? } else { None };
        let plan = Plan { layers: 0..model.layers.len(), ..Default::default() };
        let mut pass = Pass { slots, pipe, dev, n, ahead, dispatch, logits: vec![], latent: vec![], profile };
        plan.run(&mut pass)?;
        let d = dev.lock().unwrap();
        let hidden = if all { pass.pipe.finish_all(&d, n) } else { pass.pipe.finish_last(&d, n) }.context("NemoChonk GPU head")?;
        let model = &mut pass.slots[0];
        if let Some(mut a) = pass.ahead {
            pass.dispatch.stats.hits += a.hits;
            pass.dispatch.stats.misses += a.misses;
            pass.dispatch.stats.cpu_ms += a.cpu_ms;
            pass.profile.prep += a.queue_ms;
            a.rows(&d, |il, row| if let Mixer::Attention(t) = &mut model.layers[il].mixer { t.keep_queued(row, n); })?;
            pass.pipe.keep_ahead(a);
        }
        let sides = pass.dispatch.learn(&model.tuner)?;
        if let Some(t) = start { pass.profile.report(n, batch, t, &pass.dispatch.stats); }
        Ok(Some(Hidden { rows: hidden, sides }))
    }
}

impl<'a> Pass<'_, '_, 'a> {
    fn queue_state(&mut self) -> (&mut Option<Ahead>, Queue<'_, 'a>) {
        let m = &mut self.slots[0];
        (&mut self.ahead, Queue { n: self.n, pipe: self.pipe, dev: self.dev, layers: &mut m.layers,
            cfg: &m.cfg, lookup: m.experts.as_deref(), out: &mut m.expert_out })
    }
}

impl<'a> Stack for Pass<'_, '_, 'a> {
    fn card(&self, il: usize) -> usize { self.pipe.card_of(il) }

    fn transfer(&mut self, from: usize, to: usize) -> Result<()> {
        self.pipe.transfer_streams(&self.dev.lock().unwrap(), from, to, self.n).context("NemoChonk multi-GPU stream transfer")
    }

    fn queue(&mut self, il: usize) -> Result<bool> {
        let m = &self.slots[0];
        if !self.ahead.as_ref().is_some_and(|a| self.pipe.queues(&self.dev.lock().unwrap(), a, il, &m.layers[il], m.cfg.top, self.n)) {
            return Ok(false);
        }
        let (ahead, mut queue) = self.queue_state();
        ahead.as_mut().unwrap().layer(il, &mut queue).context("NemoChonk queued layer")?;
        Ok(true)
    }

    fn needs_host(&self, il: usize) -> bool {
        let l = &self.slots[0].layers[il];
        l.ffn.as_ref().is_some_and(|f| f.moe.is_some()) || !self.pipe.flows(il, l)
    }

    fn serve(&mut self, wait: bool) -> Result<()> {
        if self.ahead.is_some() {
            let t = self.profile.start();
            let (ahead, mut queue) = self.queue_state();
            ahead.as_mut().unwrap().serve(wait, &mut queue)?;
            self.profile.experts += ms(t);
        }
        Ok(())
    }

    fn layer(&mut self, il: usize, _: bool) -> Result<()> {
        let (model, rest) = self.slots.split_first_mut().unwrap();
        let batch = !rest.is_empty();
        let (pipe, dev, n, top) = (&mut *self.pipe, self.dev, self.n, model.cfg.top);
        let card = pipe.card_of(il);
        let l = &mut model.layers[il];
        let ffn = l.ffn.as_ref();
        let moe = ffn.and_then(|f| f.moe.as_ref());
        let mut main = |pipe: &device::GpuPipe, mixer: &mut Mixer<'a>| -> Result<bool> {
            if !batch {
                return pipe.enqueue_main(dev, il, mixer, l.qkv, l.output, ffn, n, top, moe.is_none());
            }
            let mut mixers = Vec::with_capacity(n);
            mixers.push(mixer);
            for s in &mut *rest { mixers.push(&mut s.layers[il].mixer); }
            pipe.enqueue_main_batch(dev, il, &mut mixers, l.qkv, l.output, ffn, top, moe.is_none())?;
            Ok(false)
        };
        let p = &mut self.profile;
        let t = p.start();
        let Some(m) = moe else {
            if main(pipe, &mut l.mixer)? { pipe.finish_attn_kvi(&dev.lock().unwrap(), il, l, n)?; }
            p.dense += ms(t);
            return Ok(());
        };
        let x = &m.experts;
        let route = self.dispatch.route(x, x.exl3() && pipe.runs_exl3());
        let defer = self.dispatch.can_defer(route) && matches!(&l.mixer, Mixer::Attention(a) if a.staged(n, top));
        let delta = match &mut l.mixer {
            Mixer::Delta(d) if !batch && model.overlap => Some((d, l.qkv, l.output, ffn)),
            _ => None,
        };
        let ran = pipe.prep_moe_into(&dev.lock().unwrap(), il, m, n, model.cfg.n_expert, delta,
            &mut self.logits, &mut self.latent).context("NemoChonk GPU prep_moe")?;
        p.prep += ms(t);
        let t = p.start();
        let wrote = !defer && !ran && main(pipe, &mut l.mixer)?;
        if !model.overlap { dev.lock().unwrap().parts[card].be.sync()?; }
        if matches!(l.mixer, Mixer::Attention(_)) { p.attention += ms(t); } else { p.delta += ms(t); }

        let t = p.start();
        let cache = model.experts.as_deref();
        let out = &mut model.expert_out;
        let (routed, on_gpu) = if matches!(route, Route::Host) {
            (m.run_cpu(&self.logits, &self.latent, il, cache, out), None)
        } else {
            let input = Inputs { il, experts: x, cache, logits: &self.logits, latent: &self.latent, scratch: out };
            let (y, any) = self.dispatch.run(route, input, defer, pipe, dev, card, |pipe| {
                if (wrote || defer && main(pipe, &mut l.mixer)?) && let Mixer::Attention(a) = &mut l.mixer {
                    a.finish_kvi(&*dev.lock().unwrap().parts[card].be, pipe.kvi_buf(il), n)?;
                }
                Ok(())
            })?;
            (y, Some(any))
        };
        p.experts += ms(t);
        let t = p.start();
        let d = dev.lock().unwrap();
        if wrote && on_gpu.is_none() && let Mixer::Attention(a) = &mut l.mixer {
            a.finish_kvi(&*d.parts[card].be, pipe.kvi_buf(il), n)?;
        }
        pipe.finish_moe(&d, il, m, &routed, n, on_gpu).context("NemoChonk GPU finish_moe")?;
        p.finish += ms(t);
        Ok(())
    }
}
