//! The kernels written in Rust (`kernels/`, compiled by `kernels/build.sh` to the PTX embedded here). Each one takes
//! the place of the kernels.cu kernel with its name: same arguments, same launches.
use super::Gpu;
use anyhow::Context;
use cudarc::driver::CudaFunction;
use cudarc::nvrtc::Ptx;

const PTX: &str = include_str!("rust.ptx");

/// The names of the kernels in the PTX.
pub fn names() -> impl Iterator<Item = &'static str> {
    PTX.lines().filter_map(|l| l.strip_prefix(".visible .entry ")?.split('(').next())
}

impl Gpu {
    /// Puts the Rust kernels in place of their kernels.cu versions; how many there are.
    pub fn use_rust_kernels(&mut self) -> anyhow::Result<usize> {
        anyhow::ensure!(self.ctx.compute_capability()? >= (7, 5), "the Rust kernels need an RTX 20 card or newer (sm_75)");
        let module = self.ctx.load_module(Ptx::from_src(PTX)).context("load the Rust kernels")?;
        // cuda-oxide emits lookup tables as zeros, under a name that ends as in the source.
        let table = PTX.lines().filter(|l| l.contains(".const")).find_map(|l| l.split(' ').next_back()?.strip_suffix("_IQ3XXS_GRID[1024];"))
            .context("the Rust kernels have no IQ3XXS_GRID")?;
        let mut grid = module.get_global(&format!("{table}_IQ3XXS_GRID"), &self.stream)?;
        let bytes: Vec<u8> = crate::quant::tables::IQ3XXS_GRID.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.stream.memcpy_htod(&bytes, &mut grid)?;
        self.stream.synchronize()?;
        let fns: Vec<(String, CudaFunction)> = names().map(|n| Ok((n.to_string(), module.load_function(n)?))).collect::<anyhow::Result<_>>()?;
        for (n, _) in &fns { anyhow::ensure!(self.fns.contains_key(n), "kernels.cu has no {n}"); }
        let n = fns.len();
        self.fns.extend(fns);
        Ok(n)
    }
}
