#!/usr/bin/env bash
# Serve Qwen4-35B-A3B GSQ-RCO IQ3_XXS with a 200k context on the RTX 2080 SUPER (see docs/MODELS.md).
# Extra arguments go to `serve`, e.g. ./run-qwen4-2080s.sh --addr 0.0.0.0:8080
set -euo pipefail
cd "$(dirname "$0")"
cargo build --quiet --release --locked --bin rustingstrata
export STRATA_CHUNK_MIN=512 STRATA_CHUNK_MAX=8192
exec target/release/rustingstrata serve --ctx 200000 --kv q8 \
    --model ~/LLM/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
	--lora ~/LLM/Qwen4-35B-A3B-Uncensored-LoRA.gguf \
    --ple ~/LLM/Qwen4-35B-A3B-ngram-BF16.gguf "$@"
