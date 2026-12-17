//! Persist routing statistics, never tokens, logits, pointers or KV data.
//! Entries follow layer / expert order. A restore re-plans against the
//! current budget and only actually used groups are uploaded.
use super::{Lookup, Tier, Usage};
use crate::gguf::{Gguf, fnv1a64};
use std::{fs, io::{self, Read, Write}, path::PathBuf};

const MAGIC: &[u8; 8] = b"DS41LUT2";
const HEADER: usize = 32; // magic, model key, layers, experts per layer, checksum
const ROW: usize = 9; // recent, history, last target tier

pub(super) struct Profile {
    file: PathBuf,
    key: u64,
    dirty: bool,
    remaining: usize,
}

fn state_dir() -> Option<PathBuf> {
    let env = |k| std::env::var_os(k).filter(|s| !s.is_empty()).map(PathBuf::from);
    if let Some(dir) = env("STRATA_DS_LUT_DIR") { return Some(dir); }
    let root = env("XDG_STATE_HOME").or_else(|| env("LOCALAPPDATA"))
        .or_else(|| env("HOME").map(|p| p.join(".local/state")))?;
    Some(root.join("rusting_strata"))
}

impl Profile {
    fn new(dir: PathBuf, key: u64) -> Self {
        let file = dir.join(format!("deepseek-lookup-{key:016x}.bin"));
        Self { file, key, dirty: false, remaining: 0 }
    }

    pub(super) fn for_model(g: &Gguf) -> Option<Self> {
        // Use the stable GGUF header hash across builds. Include the
        // modification times of weight shards to notice in-place changes
        // without reading gigabytes of weights or the n-gram table.
        let mut id = g.header_hash().1.to_le_bytes().to_vec();
        let mut seen = std::collections::BTreeSet::new();
        for (name, tensor) in &g.tensors {
            if !name.ends_with("_exps.weight") && !name.ends_with("ffn_gate_inp.weight") { continue; }
            if seen.insert(tensor.file) {
                let (p, _) = g.file_of(tensor);
                let mtime = p.metadata().ok()?.modified().ok()?;
                id.extend_from_slice(&mtime.duration_since(std::time::UNIX_EPOCH).ok()?.as_nanos().to_le_bytes());
            }
        }
        Some(Self::new(state_dir()?, fnv1a64(&id)))
    }

    fn load(&self, layers: usize, n: usize) -> Option<Vec<Usage>> {
        let mut f = fs::File::open(&self.file).ok()?;
        let size = HEADER.checked_add(ROW.checked_mul(layers.checked_mul(n)?)?)?;
        if f.metadata().ok()?.len() != size as u64 { return None; }
        let mut data = vec![0; size];
        f.read_exact(&mut data).ok()?;
        if &data[..8] != MAGIC || data[8..16] != self.key.to_le_bytes()
            || data[16..20] != (layers as u32).to_le_bytes() || data[20..24] != (n as u32).to_le_bytes()
            || data[24..32] != fnv1a64(&data[HEADER..]).to_le_bytes() { return None; }
        data[HEADER..].chunks_exact(ROW).map(|v| {
            let recent = f32::from_le_bytes(v[..4].try_into().ok()?);
            let history = f32::from_le_bytes(v[4..8].try_into().ok()?);
            if [recent, history].iter().any(|x| !(0.0..=1.0e9).contains(x)) { return None; }
            let tier = match v[8] { 0 => Tier::Disk, 1 => Tier::Ram, 2 => Tier::Gpu, _ => return None };
            Some(Usage { recent, history, tier, ..Usage::default() })
        }).collect()
    }

    /// Keep a valid previous checkpoint until the replacement is complete.
    fn save(&mut self, entries: &[Usage], n: usize) -> io::Result<()> {
        use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        if let Some(dir) = self.file.parent() { fs::create_dir_all(dir)?; }
        let mut data = Vec::with_capacity(HEADER + ROW * entries.len());
        data.extend_from_slice(MAGIC);
        data.extend_from_slice(&self.key.to_le_bytes());
        data.extend_from_slice(&((entries.len() / n) as u32).to_le_bytes());
        data.extend_from_slice(&(n as u32).to_le_bytes());
        data.resize(HEADER, 0);
        for v in entries {
            data.extend_from_slice(&v.recent.to_le_bytes());
            data.extend_from_slice(&v.history.to_le_bytes());
            data.push(match v.tier { Tier::Disk => 0, Tier::Ram => 1, Tier::Gpu => 2 });
        }
        let checksum = fnv1a64(&data[HEADER..]);
        data[24..32].copy_from_slice(&checksum.to_le_bytes());
        let mut opts = fs::OpenOptions::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let tmp = self.file.with_extension(format!("{}-{}-{}.tmp", std::process::id(),
            std::time::UNIX_EPOCH.elapsed().unwrap_or_default().as_nanos(), NEXT.fetch_add(1, Relaxed)));
        let mut f = opts.create_new(true).write(true).open(&tmp)?;
        let result = f.write_all(&data).and_then(|_| f.sync_data());
        drop(f);
        if let Err(e) = result.and_then(|_| fs::rename(&tmp, &self.file)) {
            let _ = fs::remove_file(tmp);
            return Err(e);
        }
        #[cfg(unix)]
        if let Some(dir) = self.file.parent() {
            let _ = fs::File::open(dir).and_then(|f| f.sync_all());
        }
        self.dirty = false;
        self.remaining = 128;
        Ok(())
    }
}

impl Lookup {
    pub(super) fn attach(&mut self, profile: Profile) {
        let saved = profile.load(self.bytes.len(), self.per_layer).filter(|v| v.iter().any(|x| x.history > 0.0));
        crate::say!("DeepSeek routing profile: {} ({})", profile.file.display(), if saved.is_some() { "loaded" } else { "learning" });
        if let Some(entries) = saved {
            self.entries = entries;
            // Do not age the profile each time a server restarts.
            self.plan(false);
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
            && let Err(e) = p.save(&self.entries, self.per_layer) {
            crate::say!("cannot save DeepSeek routing profile {}: {e}", p.file.display());
            self.profile = None;
        }
    }
}

impl Drop for Lookup {
    fn drop(&mut self) { self.checkpoint(true); }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn restore_keeps_counts_and_replans_for_a_smaller_device() {
        let dir = std::env::temp_dir().join(format!("strata-{}-deepseek-lookup", std::process::id()));
        let mut profile = Profile::new(dir.clone(), 42);
        let mut table = Lookup::new(vec![8, 8], 2, 16, 8);
        table.observe(1, 4, &[(0, 3), (1, 1)]);
        table.rank();
        table.entries[2].loaded = true;
        profile.save(&table.entries, 2).unwrap();
        let restored = profile.load(2, 2).unwrap();
        assert_eq!(restored[2].history, table.entries[2].history);
        assert_eq!(restored[3].recent, table.entries[3].recent);
        assert_eq!(restored[3].tier, Tier::Gpu);
        assert!(!restored[2].loaded);
        assert!(profile.load(1, 4).is_none());
        assert!(profile.load(1, 2).is_none());
        profile.key += 1;
        assert!(profile.load(2, 2).is_none());
        profile.key -= 1;

        let mut next = Lookup::new(vec![8, 8], 2, 8, 16);
        next.attach(profile);
        assert_eq!(next.entries[2].recent, table.entries[2].recent);
        assert_eq!(next.entries[3].tier, Tier::Ram);
        assert_eq!(next.observe(1, 1, &[(0, 1), (1, 1)]), Some(vec![true, false]));
        next.changed(1);
        next.checkpoint(true);
        let mut profile = next.profile.take().unwrap();
        assert_eq!(profile.load(2, 2).unwrap()[2].history, table.entries[2].history + 1.0);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(fs::metadata(&profile.file).unwrap().permissions().mode() & 0o077, 0);
        }
        let mut bad = fs::read(&profile.file).unwrap();
        bad[HEADER] ^= 1;
        fs::write(&profile.file, bad).unwrap();
        assert!(profile.load(2, 2).is_none());
        table.entries[0].history = f32::NAN;
        profile.save(&table.entries, 2).unwrap();
        assert!(profile.load(2, 2).is_none());
        fs::write(&profile.file, MAGIC).unwrap();
        assert!(profile.load(2, 2).is_none());
        fs::remove_file(&profile.file).unwrap();
        fs::remove_dir(dir).unwrap();
    }
}
