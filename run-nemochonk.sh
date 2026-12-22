#!/usr/bin/env bash
# Serve NemoChonk Nano on the RTX 2080 SUPER (see docs/nemochonk-2080s-results.md).
# Run the EXL3 Basalt model with NEMO_MODEL=basalt ./run-nemochonk.sh
# Override the model with NEMO_MODEL, projector with NEMO_MMPROJ (unset auto-discovers sibling mmproj*.gguf),
# backend with NEMO_BACKEND, threads with NEMO_THREADS, KV format with NEMO_KV, or fixed CPU/GPU expert split
# with NEMO_CPU_FRAC (auto uses calibration). Override the context with NEMO_CTX.
# Pass --overlap off to run CPU experts after the mixer and shared FFN.
# Prefill schedules staged attention alongside CPU experts by default (STRATA_NEMO_OOO=0 disables; =1 also enables decode).
# Extra arguments go to `serve`, e.g. ./run-nemochonk.sh --addr 0.0.0.0:8080
set -euo pipefail
cd "$(dirname "$0")"
derisked=$HOME/LLM/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf
model=${NEMO_MODEL:-$derisked}
if [[ $model == concise ]]; then model=$derisked; fi
if [[ $model == basalt ]]; then
    model=$HOME/LLM/nemochonk-nano-gsq-rco-exl3-2.18bpw.basalt
fi
shards=("$model")
if [[ $model == *-00001-of-00002* ]]; then
    shards+=("${model/-00001-of-00002/-00002-of-00002}")
fi
for shard in "${shards[@]}"; do
    if [[ ! -f "$shard" || -e "$shard.aria2" || -e "$(readlink -f "$shard").aria2" ]]; then
        echo "Missing or incomplete model file $shard (set NEMO_MODEL to override)" >&2
        exit 1
    fi
done
cargo build --quiet --release --locked --bin rustingstrata
if [[ $model == *-exl3-*.basalt ]]; then
    # The 512-token prefill adds about 20 seconds on the 2080 SUPER.
    export STRATA_WARMUP=${STRATA_WARMUP:-0}
    echo "Loading EXL3 weights into memory (STRATA_WARMUP=$STRATA_WARMUP). Wait for the loaded message." >&2
fi
args=()
if [[ ${NEMO_PIN:-1} != 0 ]]; then args+=(--pin); fi
kv=q8
frac=auto
if [[ ${NEMO_BACKEND:-cuda} == cuda ]]; then
    kv=turbo4
    frac=0.62
    # Leave room for eight growing sparse indices and attention scratch at 200k.
    export STRATA_DS_GPU_FRACTION=${STRATA_DS_GPU_FRACTION:-0.70}
    export STRATA_NEMO_CHUNK=${STRATA_NEMO_CHUNK:-2048}
fi
frac=${NEMO_CPU_FRAC:-$frac}
if [[ $frac != auto ]]; then args+=(--cpu-frac "$frac"); fi
args+=(--ctx "${NEMO_CTX:-200000}")
# Leave room for an answer when rereading an image. Set to 0 for unlimited reasoning.
export STRATA_NEMO_IMAGE_FOLLOWUP_BUDGET=${STRATA_NEMO_IMAGE_FOLLOWUP_BUDGET:-512}
for arg in "$@"; do
    if [[ $arg == --thinking-budget || $arg == --thinking-budget=* ]]; then
        unset STRATA_NEMO_IMAGE_FOLLOWUP_BUDGET
    fi
done
if [[ -n ${NEMO_MMPROJ:-} ]]; then args+=(--mmproj "$NEMO_MMPROJ"); fi
exec target/release/rustingstrata serve --model "$model" --gpu --backend "${NEMO_BACKEND:-cuda}" \
    --threads "${NEMO_THREADS:-16}" --kv "${NEMO_KV:-$kv}" "${args[@]}" "$@"
