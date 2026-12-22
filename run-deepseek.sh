#!/usr/bin/env bash
cd "$(dirname "$0")" && exec cargo run --quiet --release --locked --bin rustingstrata -- serve --model "${DS_MODEL:-$HOME/LLM/Deepseek/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-Engram-Q3_K-00001-of-00007.gguf}" --gpu --kv turbo4 --threads 16 "$@"
