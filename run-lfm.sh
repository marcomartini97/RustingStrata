#!/usr/bin/env bash
# The first argument may name another command than `chat`, such as `serve` or `bench`.
cd "$(dirname "$0")" && exec cargo run --quiet --release --locked --bin rustingstrata -- "${1:-chat}" --model "${LFM_MODEL:-../llama-cpp/models/LFM3-VL-2B-Surgical-Abliterated-Q4_K_M.gguf}" --fast-cpu --threads 4 --image-max-tokens 1024 "${@:2}"
