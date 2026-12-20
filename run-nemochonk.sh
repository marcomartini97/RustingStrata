#!/usr/bin/env bash
# Serve NemoChonk-Nano-95B-A7B-Preview UD-Q4_K_XL on the RTX 2080 SUPER (see docs/nemochonk-2080s-results.md).
# Override the first shard with NEMO_MODEL, projector with NEMO_MMPROJ (unset auto-discovers sibling mmproj*.gguf),
# backend with NEMO_BACKEND, threads with NEMO_THREADS, KV format with NEMO_KV, or fixed CPU/GPU expert split
# with NEMO_CPU_FRAC (auto uses calibration). Override the context with NEMO_CTX.
# Pass --overlap off to run CPU experts after the mixer and shared FFN.
# STRATA_NEMO_OOO=1 also schedules staged attention alongside CPU experts (experimental).
# Extra arguments go to `serve`, e.g. ./run-nemochonk.sh --addr 0.0.0.0:8080
set -euo pipefail
cd "$(dirname "$0")"
model=${NEMO_MODEL:-$HOME/LLM/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf}
for shard in "$model" "${model/-00001-of-00002/-00002-of-00002}"; do
    if [[ ! -f "$shard" || -e "$shard.aria2" || -e "$(readlink -f "$shard").aria2" ]]; then
        echo "Missing or incomplete shard $shard (set NEMO_MODEL to the first shard)" >&2
        exit 1
    fi
done
cargo build --quiet --release --locked --bin rustingstrata
args=()
if [[ ${NEMO_PIN:-1} != 0 ]]; then args+=(--pin); fi
kv=q8
frac=auto
if [[ ${NEMO_BACKEND:-cuda} == cuda ]]; then
    kv=turbo4
    frac=0.75
    # Leave room for eight growing sparse indices and attention scratch at 200k.
    export STRATA_DS_GPU_FRACTION=${STRATA_DS_GPU_FRACTION:-0.70}
    export STRATA_NEMO_CHUNK=${STRATA_NEMO_CHUNK:-2048}
fi
frac=${NEMO_CPU_FRAC:-$frac}
if [[ $frac != auto ]]; then args+=(--cpu-frac "$frac"); fi
args+=(--ctx "${NEMO_CTX:-200000}")
if [[ -n ${NEMO_MMPROJ:-} ]]; then args+=(--mmproj "$NEMO_MMPROJ"); fi
exec target/release/rustingstrata serve --model "$model" --gpu --backend "${NEMO_BACKEND:-cuda}" \
    --threads "${NEMO_THREADS:-16}" --kv "${NEMO_KV:-$kv}" "${args[@]}" "$@"
