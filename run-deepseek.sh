#!/usr/bin/env bash
# Serve DeepSeek V4.1 Flash 1214 (GSQ-RCO IQ2_XXS, Engram Q3_K, 132 GB in 7 shards) on the RTX 2080 SUPER with the
# settings of the December 2026 tuning: turbo4 KV cache and 16 CPU expert threads (the fastest count on the 7945HX).
# The model is larger than RAM: the host expert cache reads the routed experts that miss VRAM (STRATA_HOST_CACHE_MIB,
# STRATA_READ_THREADS; see docs/USAGE.md). DS_MODEL overrides the first shard.
# Extra arguments go to `serve`, e.g. ./run-deepseek.sh --addr 0.0.0.0:8080
set -euo pipefail
cd "$(dirname "$0")"
model=${DS_MODEL:-~/LLM/Deepseek/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-Engram-Q3_K-00001-of-00007.gguf}
[ -e "$model" ] || { echo "missing $model (set DS_MODEL to the first shard)" >&2; exit 1; }
cargo build --quiet --release --locked --bin rustingstrata
exec target/release/rustingstrata serve --gpu --backend cuda --kv turbo4 --threads 16 \
    --model "$model" "$@"
