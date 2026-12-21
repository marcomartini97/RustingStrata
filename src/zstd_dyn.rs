//! Minimal dynamic loader for `libzstd` (used by `.strata` Section 0 manifest decompression).
//! Loaded lazily on first use via `libloading` so standard `.gguf` and `.basalt` runs have zero overhead
//! and `Cargo.toml` / `Cargo.lock` require no extra native build dependency.

use anyhow::{Context, bail};
use libloading::{Library, Symbol};
use std::ffi::{CStr, c_char, c_int, c_void};
use std::sync::OnceLock;

const ZSTD_CONTENTSIZE_UNKNOWN: u64 = u64::MAX;
const ZSTD_CONTENTSIZE_ERROR: u64 = u64::MAX - 1;
/// Hard safety cap on decompressed `.strata` manifest size (256 MiB).
const MAX_MANIFEST_BYTES: usize = 256 << 20;

#[repr(C)]
struct ZstdInBuffer {
    src: *const c_void,
    size: usize,
    pos: usize,
}

#[repr(C)]
struct ZstdOutBuffer {
    dst: *mut c_void,
    size: usize,
    pos: usize,
}

struct ZstdLib {
    _lib: Library,
    is_error: unsafe extern "C" fn(usize) -> u32,
    get_error_name: unsafe extern "C" fn(usize) -> *const c_char,
    find_frame_compressed_size: unsafe extern "C" fn(*const c_void, usize) -> usize,
    get_frame_content_size: unsafe extern "C" fn(*const c_void, usize) -> u64,
    decompress: unsafe extern "C" fn(*mut c_void, usize, *const c_void, usize) -> usize,
    create_dctx: unsafe extern "C" fn() -> *mut c_void,
    free_dctx: unsafe extern "C" fn(*mut c_void) -> usize,
    decompress_stream: unsafe extern "C" fn(*mut c_void, *mut ZstdOutBuffer, *mut ZstdInBuffer) -> usize,
    compress_bound: unsafe extern "C" fn(usize) -> usize,
    compress: unsafe extern "C" fn(*mut c_void, usize, *const c_void, usize, c_int) -> usize,
}

// SAFETY: libzstd's C entry points are thread-safe when each call uses its own buffer or DCtx.
unsafe impl Send for ZstdLib {}
unsafe impl Sync for ZstdLib {}

impl ZstdLib {
    fn load() -> anyhow::Result<Self> {
        let mut names: Vec<String> = Vec::new();
        if let Ok(p) = std::env::var("STRATA_ZSTD")
            && !p.trim().is_empty()
        {
            names.push(p);
        }
        #[cfg(target_os = "linux")]
        names.extend(["libzstd.so.1", "libzstd.so", "/usr/lib/libzstd.so.1", "/usr/lib64/libzstd.so.1"].map(String::from));
        #[cfg(target_os = "macos")]
        names.extend(["libzstd.1.dylib", "libzstd.dylib", "/opt/homebrew/lib/libzstd.1.dylib", "/usr/local/lib/libzstd.1.dylib"].map(String::from));
        #[cfg(target_os = "windows")]
        names.extend(["libzstd.dll", "zstd.dll"].map(String::from));

        let mut last = None;
        for name in &names {
            match unsafe { Library::new(name) } {
                Ok(lib) => {
                    unsafe {
                        let sym = |s: &[u8]| -> anyhow::Result<*const c_void> {
                            let f: Symbol<*const c_void> = lib.get(s)
                                .with_context(|| format!("{name}: missing symbol {}", String::from_utf8_lossy(s)))?;
                            Ok(*f)
                        };
                        let is_error = std::mem::transmute(sym(b"ZSTD_isError\0")?);
                        let get_error_name = std::mem::transmute(sym(b"ZSTD_getErrorName\0")?);
                        let find_frame_compressed_size = std::mem::transmute(sym(b"ZSTD_findFrameCompressedSize\0")?);
                        let get_frame_content_size = std::mem::transmute(sym(b"ZSTD_getFrameContentSize\0")?);
                        let decompress = std::mem::transmute(sym(b"ZSTD_decompress\0")?);
                        let create_dctx = std::mem::transmute(sym(b"ZSTD_createDCtx\0")?);
                        let free_dctx = std::mem::transmute(sym(b"ZSTD_freeDCtx\0")?);
                        let decompress_stream = std::mem::transmute(sym(b"ZSTD_decompressStream\0")?);
                        let compress_bound = std::mem::transmute(sym(b"ZSTD_compressBound\0")?);
                        let compress = std::mem::transmute(sym(b"ZSTD_compress\0")?);
                        return Ok(Self {
                            _lib: lib,
                            is_error,
                            get_error_name,
                            find_frame_compressed_size,
                            get_frame_content_size,
                            decompress,
                            create_dctx,
                            free_dctx,
                            decompress_stream,
                            compress_bound,
                            compress,
                        });
                    }
                }
                Err(e) => last = Some(format!("{name}: {e}")),
            }
        }
        bail!(
            "reading .strata files requires libzstd (tried: {}); install zstd or set STRATA_ZSTD to the library path ({})",
            names.join(", "),
            last.unwrap_or_default()
        )
    }

    fn err_str(&self, code: usize) -> String {
        unsafe {
            let ptr = (self.get_error_name)(code);
            if ptr.is_null() { format!("zstd error {code}") } else { CStr::from_ptr(ptr).to_string_lossy().into_owned() }
        }
    }
}

fn lib() -> anyhow::Result<&'static ZstdLib> {
    static LIB: OnceLock<Result<ZstdLib, String>> = OnceLock::new();
    match LIB.get_or_init(|| ZstdLib::load().map_err(|e| format!("{e:#}"))) {
        Ok(l) => Ok(l),
        Err(e) => bail!("{e}"),
    }
}

/// Decompress the first ZSTD frame in `src`.
///
/// 16 KiB-layout `.strata` files follow the manifest's ZSTD frame with a skippable alignment frame
/// (`0x184D2A50..=0x184D2A5F`). Slicing to `ZSTD_findFrameCompressedSize` matches `strata_reader.cpp`.
pub fn decompress_first_frame(src: &[u8]) -> anyhow::Result<Vec<u8>> {
    if src.is_empty() {
        return Ok(Vec::new());
    }
    let z = lib()?;
    let frame_len = unsafe {
        let n = (z.find_frame_compressed_size)(src.as_ptr().cast(), src.len());
        if (z.is_error)(n) != 0 || n == 0 || n > src.len() { src.len() } else { n }
    };
    let frame = &src[..frame_len];
    let rsize = unsafe { (z.get_frame_content_size)(frame.as_ptr().cast(), frame.len()) };
    if rsize == ZSTD_CONTENTSIZE_ERROR {
        bail!("Section 0 manifest is not valid ZSTD");
    }
    if rsize != ZSTD_CONTENTSIZE_UNKNOWN {
        let cap = usize::try_from(rsize).context("ZSTD content size out of range")?;
        anyhow::ensure!(cap <= MAX_MANIFEST_BYTES, "ZSTD manifest too large ({cap} B > {MAX_MANIFEST_BYTES} B)");
        let mut out = vec![0u8; cap];
        let dsize = unsafe { (z.decompress)(out.as_mut_ptr().cast(), out.len(), frame.as_ptr().cast(), frame.len()) };
        if unsafe { (z.is_error)(dsize) } != 0 {
            bail!("ZSTD decompress failed: {}", z.err_str(dsize));
        }
        out.truncate(dsize);
        return Ok(out);
    }

    // Streaming fallback when the frame header omits the content size.
    let dctx = unsafe { (z.create_dctx)() };
    anyhow::ensure!(!dctx.is_null(), "ZSTD_createDCtx failed");
    let mut in_b = ZstdInBuffer { src: frame.as_ptr().cast(), size: frame.len(), pos: 0 };
    let mut chunk = vec![0u8; 1 << 20];
    let mut out = Vec::new();
    let res = (|| {
        while in_b.pos < in_b.size {
            let mut out_b = ZstdOutBuffer { dst: chunk.as_mut_ptr().cast(), size: chunk.len(), pos: 0 };
            let ret = unsafe { (z.decompress_stream)(dctx, &mut out_b, &mut in_b) };
            if unsafe { (z.is_error)(ret) } != 0 {
                bail!("ZSTD stream decompress failed: {}", z.err_str(ret));
            }
            anyhow::ensure!(
                out.len().saturating_add(out_b.pos) <= MAX_MANIFEST_BYTES,
                "ZSTD manifest exceeds {MAX_MANIFEST_BYTES} B limit"
            );
            out.extend_from_slice(&chunk[..out_b.pos]);
            if ret == 0 {
                break;
            }
        }
        Ok(out)
    })();
    unsafe { (z.free_dctx)(dctx) };
    res
}

/// Compress `src` into a single ZSTD frame (used by `.strata` tests and builders).
pub fn compress(src: &[u8], level: i32) -> anyhow::Result<Vec<u8>> {
    let z = lib()?;
    let bound = unsafe { (z.compress_bound)(src.len()) };
    let mut out = vec![0u8; bound];
    let n = unsafe { (z.compress)(out.as_mut_ptr().cast(), out.len(), src.as_ptr().cast(), src.len(), level as c_int) };
    if unsafe { (z.is_error)(n) } != 0 {
        bail!("ZSTD compress failed: {}", z.err_str(n));
    }
    out.truncate(n);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_skippable_frame_suffix() {
        let payload = br#"{"arch":"hy4_flash","num_physical_layers":42,"num_experts_per_layer":512}"#;
        let mut comp = compress(payload, 3).unwrap();
        assert_eq!(decompress_first_frame(&comp).unwrap(), payload);
        // Append a ZSTD skippable alignment frame (magic 0x184D2A50 + 4-byte length 8 + 8 zero bytes).
        comp.extend_from_slice(&0x184D2A50u32.to_le_bytes());
        comp.extend_from_slice(&8u32.to_le_bytes());
        comp.extend_from_slice(&[0u8; 8]);
        assert_eq!(decompress_first_frame(&comp).unwrap(), payload);
    }
}
