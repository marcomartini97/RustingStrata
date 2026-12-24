//! Expand a compact subset of Turbo4 rows for the existing MLA kernels.
use super::*;

/// Each query starts with the same sink. Preserve the order (and padding)
/// within each query while avoiding repeated expansions across the chunk.
fn compact(idx: &[u32], cnt: &[i32]) -> Option<(Vec<u32>, Vec<u32>)> {
    let width = idx.len().checked_div(cnt.len())?;
    if width == 0 || !idx.len().is_multiple_of(cnt.len()) { return None; }
    if cnt.len() == 1 {
        let n = usize::try_from(cnt[0]).ok()?;
        return Some((idx.get(..n)?.to_vec(), (0..width as u32).collect()));
    }
    let mut ids = Vec::with_capacity(width);
    let mut map = std::collections::HashMap::with_capacity(width);
    let mut local = vec![0; idx.len()];
    for ((src, dst), &n) in idx.chunks_exact(width).zip(local.chunks_exact_mut(width)).zip(cnt) {
        if n <= 0 || src[0] != idx[0] { return None; }
        for (&id, slot) in src.get(..n as usize)?.iter().zip(dst) {
            *slot = *map.entry(id).or_insert_with(|| {
                let i = ids.len();
                ids.push(id);
                i as u32
            });
        }
    }
    Some((ids, local))
}

impl Dev {
    /// Sections one and two hold the row indices and per-query counts.
    /// For packed keys, append scratch for the distinct row ids and the
    /// temporary f16 tile. All buffers are reused on the next layer.
    pub(super) fn attn_buffers<const N: usize>(&mut self, d: usize, keys: KeyRows<'_>, w: usize, vd: usize,
        idx: &[u32], cnt: &[i32], sizes: [usize; N]) -> Option<(Buf, Vec<usize>, u64)> {
        let stride = key_words(w, vd, keys.turbo4);
        let kaddr = self.sync_rows(d, keys.key, keys.sent, bytes_of(keys.data), 2 * stride, &keys.overwritten)?;
        let p = &self.parts[d];
        let (b, o, addr) = if keys.turbo4 {
            let (ids, local) = compact(idx, cnt)?;
            let mut sizes = sizes.to_vec();
            sizes.extend([4 * ids.len(), 2 * w * ids.len()]);
            let (b, o) = sections(p, &sizes)?;
            p.be.put(&local, &b, o[1] / 4).ok()?;
            p.be.put(&ids, &b, o[N] / 4).ok()?;
            let addr = b.addr() + o[N + 1] as u64;
            p.be.ds_turbo4_gather(kaddr, b.addr() + o[N] as u64, addr, ids.len(), vd, w - vd).ok()?;
            (b, o, addr)
        } else {
            let (b, o) = sections(p, &sizes)?;
            if !idx.is_empty() { p.be.put(idx, &b, o[1] / 4).ok()?; }
            (b, o, kaddr)
        };
        p.be.put(cnt, &b, o[2] / 4).ok()?;
        Some((b, o, addr))
    }
}

#[test]
fn sink_once_then_only_visible_rows() {
    let (ids, local) = compact(&[2, 8, 4, 0, 2, 4, 6, 8], &[3, 4]).unwrap();
    assert_eq!(ids, [2, 8, 4, 6]);
    assert_eq!(local, [0, 1, 2, 0, 0, 2, 3, 1]);
    assert!(compact(&[1, 2], &[3]).is_none());
    assert!(compact(&[1, 2, 3, 4], &[2, 2]).is_none());
    assert_eq!(compact(&[7, 9, 2], &[3]).unwrap(), (vec![7, 9, 2], vec![0, 1, 2]));
}

#[test]
fn packed_stride_validates_the_last_row() {
    let buf = vec![0; 132 * 7];
    let mut keys = KeyRows::append(0, 0, &buf);
    keys.turbo4 = true;
    assert_eq!(keys.logical_len(576, 512), Some(7 * 576));
    keys.data = &buf[..buf.len() - 1];
    assert_eq!(keys.logical_len(576, 512), None);
}
