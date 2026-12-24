//! What runs on the CPU for every model: maths, routed experts, attention over K/V in RAM and the GPU's helper thread.
pub mod attention;
pub mod memory;
pub mod moe;
pub mod ops;
pub mod worker;
