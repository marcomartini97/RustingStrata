#!/usr/bin/env bash
cd "$(dirname "$0")" && exec cargo run --quiet --release --locked --bin rustingstrata -- serve --model "${NEMO_MODEL:-$HOME/LLM/Fixed-Concise-NemoChonk-Nano-95B-A7B-Derisked-GSQ-RCO-IQ3_XXS.gguf}" --gpu --pin --kv turbo4 --ctx 200000 "$@"
