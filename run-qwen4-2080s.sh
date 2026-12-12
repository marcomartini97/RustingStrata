#!/usr/bin/env bash
# Serve Qwen4-35B-A3B GSQ-RCO IQ3_XXS with 256k context on the RTX 2080 SUPER (see docs/MODELS.md).
# Extra arguments go to `serve`, e.g. ./run-qwen4-2080s.sh --addr 0.0.0.0:8080
set -euo pipefail
cd "$(dirname "$0")"
cargo build --quiet --release --locked --bin rustingstrata
export STRATA_CHUNK_MIN=512 STRATA_CHUNK_MAX=8192
exec target/release/rustingstrata serve --gpu --ctx 262144 --kv q8 --chunk dynamic \
    --model ~/LLM/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
    --ple ~/LLM/Qwen4-35B-A3B-ngram-BF16.gguf "$@"
