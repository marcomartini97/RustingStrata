#!/usr/bin/env bash
# Compiles the kernels to src/backend/cuda/rust.ptx, which the normal build embeds. Needed only after a change here.
# Once: cargo +1.99.1 install --git https://github.com/NVIDIA/cuda-rust.git --rev 92b68869333f8dc16146657942d95db292932b78 cargo-oxide
# sm_75 code also runs on every newer card: the driver compiles it for the card at load.
set -euo pipefail
cd "$(dirname "$0")"
cargo oxide build --arch sm_75
mv strata_kernels.ptx ../src/backend/cuda/rust.ptx
