//! The engine behind the `rustingstrata` program. From the bottom up: `files` and `quant` read a model, `cpu` and `backend`
//! compute, `tensor` and `experts` decide where its weights live, `engine` runs it, `models` describe the
//! architectures, and `server` and `app` face the user.
// `backend::cards` goes through the methods of `Backend` one by one.
#![recursion_limit = "512"]

/// `--ctx` when it was given on the command line, else 0. The models outside the main engine (Inkling 2, Hy4, GLM,
/// DeepSeek, Gemma 4) read it through [`ctx_limit`].
pub static CTX: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Prompt plus reply limit of a model outside the main engine: `--ctx`, else the trained context from the GGUF.
pub fn ctx_limit(trained: usize) -> usize {
    match CTX.load(std::sync::atomic::Ordering::Relaxed) { 0 => trained, n => n }
}

pub mod settings;
pub mod files;
pub mod quant;
pub mod text;
pub mod cpu;
pub mod backend;
pub mod tensor;
pub mod experts;
pub mod engine;
pub mod vision;
pub mod models;
pub mod server;
pub mod app;

/// Fixtures shared by the unit tests (a tiny GGUF built in a temp file).
#[cfg(test)]
mod testutil;
