#!/usr/bin/env bash
# Serve Qwen4-35B-A3B GSQ-RCO IQ3_XXS with a 200k context on the RTX 2080 SUPER (see docs/MODELS.md).
# Extra arguments go to `serve`, e.g. ./run-qwen4-2080s.sh --addr 0.0.0.0:8080
set -euo pipefail
cd "$(dirname "$0")"
cargo build --quiet --release --locked --bin rustingstrata
export STRATA_CHUNK_MIN=512 STRATA_CHUNK_MAX=8192
# Keep explicit device flags intact, including CPU-only benchmarking.
device=(--gpu)
for arg in "$@"; do
    case "$arg" in
        --gpu|--fast-cpu) device=() ;;
    esac
done
exec target/release/rustingstrata serve "${device[@]}" --ctx 200000 --kv q8 \
    --model ~/LLM/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
    --ple ~/LLM/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf "$@"
