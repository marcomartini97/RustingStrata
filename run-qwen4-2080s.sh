#!/usr/bin/env bash
cd "$(dirname "$0")" && exec cargo run --quiet --release --locked --bin rustingstrata -- serve --model "${QWEN4_MODEL:-$HOME/LLM/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}" --gpu --kv q8 --ctx 200000 "$@"
