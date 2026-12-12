#!/usr/bin/env bash
# Native CPU build and defaults for LFM3-VL-2B Q4_K_M with image input on the four-core i5.
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
model=${LFM_MODEL:-"$(dirname -- "$repo")/llama-cpp/models/LFM3-VL-2B-Surgical-Abliterated-Q4_K_M.gguf"}
mmproj=${LFM_MMPROJ:-"$(dirname -- "$repo")/llama-cpp/models/mmproj-LFM3-VL-F16.gguf"}

mode=chat
case ${1:-} in
    chat|serve|generate|bench|score|perplexity) mode=$1; shift ;;
esac
args=("$@")
default_arg() {
    local arg
    for arg in "${args[@]}"; do
        if [[ $arg == "$1" || $arg == "$1="* ]]; then return; fi
    done
    args+=("$@")
}
default_arg --model "$model"
if [[ $mode == chat || $mode == serve || $mode == generate ]] && [[ -f $mmproj ]]; then
    default_arg --mmproj "$mmproj"
fi
default_arg --fast-cpu
default_arg --threads 4
if [[ $mode == bench ]]; then
    default_arg --pp 32
    default_arg --tg 32
    default_arg --reps 3
    default_arg --prompt-file "$repo/tools/prompts/bench-natural.txt"
fi

export STRATA_CPU_PREFILL_CHUNK=${STRATA_CPU_PREFILL_CHUNK:-256}
# Keep the 720 MiB of Q4_K matrices in the eight-row AVX2 layout. 0 reads the file's layout.
export STRATA_CPU_PACK_MB=${STRATA_CPU_PACK_MB:-1024}
# At most 1024 image tokens (about one megapixel): a page of normal-size print stays readable and an image costs
# roughly 15 s to encode plus 30 s to prefill. Raise it for small print, lower it for speed.
export STRATA_IMAGE_MAX_TOKENS=${STRATA_IMAGE_MAX_TOKENS:-1024}

# Cargo reads .cargo/config.toml from the working directory. Keep caller-relative
# paths for flags such as --prompt-file and --json-out when launching the engine.
(cd "$repo" && cargo build --quiet --locked --release --bin rustingstrata --target-dir "$repo/target")
exec "$repo/target/release/rustingstrata" "$mode" "${args[@]}"
