#!/usr/bin/env bash
# Pass shard one followed by any serve flags. CUDA uses all visible GPUs by default.
set -euo pipefail
model=${1:?Usage: run-deepseek-1214.sh FIRST_SHARD.gguf [--device 0,1] [serve options]}
shift
model=$(realpath -e -- "$model")
cd "$(dirname "$0")"
cargo build --quiet --release --locked --bin rustingstrata
exec target/release/rustingstrata serve --model "$model" --gpu --backend cuda "$@"
