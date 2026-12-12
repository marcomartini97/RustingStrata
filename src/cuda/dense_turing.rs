//! Large dense Qwen4 projections on RTX Turing. Input and weight conversion
//! use the same rounding as the fused kernel. Keep a single buffer on the main
//! stream and tile the prompt to bound workspace at any context length.

use super::*;
use cudarc::cublas::{self, CudaBlas};

pub(super) const TYPES: [GgmlType; 5] = {
    use GgmlType::*;
    [Q8_0, Q4K, Q5K, Q6K, IQ4XS]
};

// Capacity in halves. The largest Qwen4 projection has 8192 x 2048 weights.
// The input panel holds 4096 x 2048 or 2048 x 4096 activations.
const WEIGHTS: usize = 8192 * 2048;
const INPUT: usize = 4096 * 2048;

pub(super) struct Dense {
    blas: CudaBlas,
    buf: CudaSlice<u16>,
}

impl Dense {
    pub(super) fn prepare(g: &Gpu) -> Option<Self> {
        if !g.fns.contains_key("expand_half_q5_k") || std::env::var("STRATA_CUBLAS").is_ok_and(|v| v == "0") {
            return None;
        }
        let init = || -> anyhow::Result<Self> {
            anyhow::ensure!(unsafe { cublas::sys::is_culib_present() }, "cuBLAS library unavailable");
            let blas = CudaBlas::new(g.stream.clone())?;
            g.check_floor(2 * (WEIGHTS + INPUT))?;
            let buf = g.stream.alloc_zeros(WEIGHTS + INPUT)?;
            Ok(Self { blas, buf })
        };
        match init() {
            Ok(d) => {
                crate::say!(
                    "Qwen4 prefill: cuBLAS with fp16 inputs, fp32 accumulation and {} MiB of panels",
                    (WEIGHTS + INPUT) >> 19
                );
                Some(d)
            }
            Err(e) => {
                crate::say!("Qwen4 prefill: {e:#}, keeping the fused CUDA kernels");
                None
            }
        }
    }

    pub(super) fn supports(&self, g: &Gpu, w: &GpuTensor, n: usize, x: u64, xs: usize, ys: usize, act: i32) -> bool {
        // With very few output rows the conversion cost dominates, and cuBLAS
        // can also choose split-K. A batch can alternate streams between launches.
        n >= 256
            && w.rows >= 1024
            && w.rows % 128 == 0
            && w.cols % 256 == 0
            && (256..=4096).contains(&w.cols)
            && w.rows * w.cols <= WEIGHTS
            && x % 16 == 0
            && xs % 4 == 0
            && xs >= w.cols
            && ys >= w.rows
            && act & !SAME_X == 0
            && TYPES.contains(&w.ty)
            && g.nb.load(Relaxed) >= BESIDE
            && !g.capturing.load(Relaxed)
    }

    pub(super) fn run(
        &self,
        g: &Gpu,
        w: &GpuTensor,
        n: usize,
        x: u64,
        xs: usize,
        y: u64,
        ys: usize,
        act: i32,
    ) -> anyhow::Result<()> {
        use cublas::sys::{
            cublasComputeType_t::CUBLAS_COMPUTE_32F,
            cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            cublasOperation_t::{CUBLAS_OP_N, CUBLAS_OP_T},
            cudaDataType::{CUDA_R_16F, CUDA_R_32F},
        };
        // The small batched kernels can cache a converted input across SAME_X.
        // Invalidate it on precisely the calls that replace X in gemm_raw.
        if act & SAME_X == 0 {
            g.q8.lock().unwrap().1 = None;
            *g.xk.lock().unwrap() = None;
        }
        let wh = g.ptr(&self.buf);
        let xh = wh + 2 * WEIGHTS as u64;
        let (rows, cols) = (w.rows, w.cols);
        launch!(
            g,
            &kname("expand_half", w.ty),
            Gpu::grid(rows * cols / 8),
            w.ptr,
            wh,
            (rows * cols) as i32
        );
        let panel = INPUT / cols;
        for start in (0..n).step_by(panel) {
            let count = (n - start).min(panel);
            let src = x + (4 * start * xs) as u64;
            let dst = y + (4 * start * ys) as u64;
            launch!(
                g,
                "x_to_f16",
                Gpu::grid(count * cols / 4),
                src,
                xs as i32,
                count as i32,
                cols as i32,
                xh
            );
            // Row-major X W^T is column-major W^T X in cuBLAS. Both panels
            // and Y stay live on the handle's stream, including between panels.
            let beta = 0.0f32;
            unsafe {
                cublas::result::gemm_ex(
                    *self.blas.handle(),
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    rows as i32,
                    count as i32,
                    cols as i32,
                    (&w.scale as *const f32).cast(),
                    wh as *const _,
                    CUDA_R_16F,
                    cols as i32,
                    xh as *const _,
                    CUDA_R_16F,
                    cols as i32,
                    (&beta as *const f32).cast(),
                    dst as *mut _,
                    CUDA_R_32F,
                    ys as i32,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                )
            }
            .with_context(|| format!("cuBLAS {count} x {rows} x {cols}"))?;
            if *SYNC_EACH {
                g.stream.synchronize()?;
            }
        }
        Ok(())
    }
}
