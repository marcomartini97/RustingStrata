//! The GPU kernels written in Rust. Names and arguments are those of the kernels in `src/backend/cuda/kernels.cu`
//! that they stand in for; `src/backend/cuda/oxide.rs` loads them.
#![allow(clippy::too_many_arguments, clippy::missing_safety_doc)]
mod dev;
mod format;
mod matvec;
mod quantize;

fn main() {}
