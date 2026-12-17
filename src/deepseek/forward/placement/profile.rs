//! A local profile contains aggregate expert counts, never tokens, logits,
//! device handles, or offsets into a previous model mapping.
use super::{Lookup, Usage};
use crate::gguf::Gguf;
use std::{fs, hash::{Hash, Hasher}, io::{self, Read, Write}, path::PathBuf};

const MAGIC: &[u8; 8] = b"DS41LUT1";

pub(super) struct Profile {
    file: PathBuf,
    key: u64,
    dirty: bool,
    remaining: usize,
}

impl Profile {
    pub(super) fn for_model(g: &Gguf, bytes: &[usize], n: usize) -> Option<Self> {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (bytes, n).hash(&mut h);
        let mut seen = std::collections::HashSet::new();
        for (name, tensor) in &g.tensors {
            if !name.ends_with("_exps.weight") && !name.ends_with("ffn_gate_inp.weight") { continue; }
            (name, tensor.ty, &tensor.dims, tensor.offset).hash(&mut h);
            if seen.insert(tensor.file) {
                let (p, _) = g.file_of(tensor);
                let m = p.metadata().ok()?;
                (p.canonicalize().ok()?, m.len(), m.modified().ok()?).hash(&mut h);
            }
        }
        let key = h.finish();
        let file = crate::expert_cache::cache_dir().join(format!("deepseek-lookup-{key:016x}.bin"));
        Some(Self { file, key, dirty: false, remaining: 0 })
    }

    fn load(&self, len: usize) -> Option<Vec<f32>> {
        let mut f = fs::File::open(&self.file).ok()?;
        if f.metadata().ok()?.len() != (16 + 4 * len) as u64 { return None; }
        let mut data = vec![0; 16 + 4 * len];
        f.read_exact(&mut data).ok()?;
        if &data[..8] != MAGIC || data[8..16] != self.key.to_le_bytes() { return None; }
        data[16..].chunks_exact(4).map(|v| {
            let count = f32::from_le_bytes(v.try_into().ok()?);
            (0.0..=1.0e9).contains(&count).then_some(count)
        }).collect()
    }

    /// Publish only complete files, including when multiple processes
    /// serve the same model. A failed write never blocks inference.
    fn save(&mut self, entries: &[Usage]) -> io::Result<()> {
        use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let tmp = self.file.with_extension(format!("{}-{}.tmp", std::process::id(), NEXT.fetch_add(1, Relaxed)));
        if let Some(dir) = self.file.parent() { fs::create_dir_all(dir)?; }
        let mut data = Vec::with_capacity(16 + 4 * entries.len());
        data.extend_from_slice(MAGIC);
        data.extend_from_slice(&self.key.to_le_bytes());
        for v in entries { data.extend_from_slice(&v.history.to_le_bytes()); }
        let mut opts = fs::OpenOptions::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts.create_new(true).write(true).open(&tmp)?;
        let result = f.write_all(&data);
        drop(f);
        if let Err(e) = result.and_then(|_| fs::rename(&tmp, &self.file)) {
            let _ = fs::remove_file(tmp);
            return Err(e);
        }
        self.dirty = false;
        self.remaining = 128;
        Ok(())
    }
}

impl Lookup {
    pub(super) fn attach(&mut self, profile: Profile) {
        let counts = profile.load(self.entries.len()).filter(|v| v.iter().any(|&x| x > 0.0));
        crate::say!("DeepSeek routing profile: {} ({})", profile.file.display(), if counts.is_some() { "loaded" } else { "learning" });
        if let Some(counts) = counts {
            for (rows, saved) in self.entries.chunks_exact_mut(self.per_layer).zip(counts.chunks_exact(self.per_layer)) {
                let max = saved.iter().copied().fold(0.0f32, f32::max);
                // A previous run gives a head start. Let this conversation
                // override it even when the previous session was very long.
                for (u, &v) in rows.iter_mut().zip(saved) {
                    u.history = v * (512.0 / max).min(1.0);
                    u.recent = v * (8.0 / max).min(1.0);
                }
            }
            self.rank();
        }
        self.profile = Some(profile);
    }

    pub(super) fn changed(&mut self, nt: usize) {
        if let Some(profile) = &mut self.profile {
            profile.dirty = true;
            profile.remaining = profile.remaining.saturating_sub(nt);
        }
    }

    pub(super) fn checkpoint(&mut self, force: bool) {
        if let Some(p) = &mut self.profile && p.dirty && (force || p.remaining == 0)
            && let Err(e) = p.save(&self.entries) {
            crate::say!("cannot save DeepSeek routing profile {}: {e}", p.file.display());
            self.profile = None;
        }
    }
}

impl Drop for Lookup {
    fn drop(&mut self) { self.checkpoint(true); }
}

#[test]
fn round_trip_rejects_mismatched_truncated_and_non_finite_data() {
    let path = std::env::temp_dir().join(format!("strata-{}-deepseek-lookup.bin", std::process::id()));
    let mut profile = Profile { file: path.clone(), key: 42, remaining: 0, dirty: true };
    let mut table = Lookup::new(vec![8, 8], 2, 8, 16);
    table.observe(1, 4, &[(0, 3), (1, 1)]);
    profile.save(&table.entries).unwrap();
    assert_eq!(profile.load(4).unwrap(), [0.0, 0.0, 3.0, 1.0]);
    assert!(profile.load(3).is_none());
    profile.key += 1;
    assert!(profile.load(4).is_none());
    profile.key -= 1;
    let mut next = Lookup::new(vec![8, 8], 2, 8, 16);
    next.attach(profile);
    assert_eq!(next.observe(1, 1, &[(0, 1), (1, 1)]), Some(vec![true, false]));
    let mut profile = next.profile.take().unwrap();
    table.entries[0].history = f32::NAN;
    profile.save(&table.entries).unwrap();
    assert!(profile.load(4).is_none());
    fs::write(&path, MAGIC).unwrap();
    assert!(profile.load(4).is_none());
    fs::remove_file(path).unwrap();
}
