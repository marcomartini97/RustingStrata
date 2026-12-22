# NemoChonk-Nano-95B-A7B-Preview on RTX 2080 SUPER + Ryzen 9 7945HX

Benchmark and calibration results for `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL` (two shards, 50.9 GB total, MXFP4 routed experts) on Linux.

## Hardware

- CPU: AMD Ryzen 9 7945HX (16 physical cores / 32 threads, AVX-512 VNNI)
- RAM: 61 GiB DDR5 (model fits in anonymous arena memory: 47,229 MB + 3,679 MB)
- GPU: NVIDIA GeForce RTX 2080 SUPER 8 GiB VRAM (`sm_75`, Turing `m16n8k8`, weight budget 6,067 MiB)
- Settings: `--threads 16 --pin --kv q8` (chunk 1,024 on CUDA, 512 on Vulkan)

## EXL3 Basalt and speculative decoding

For `~/LLM/nemochonk-nano-gsq-rco-exl3-2.18bpw.basalt`, run

```sh
NEMO_MODEL=~/LLM/nemochonk-nano-gsq-rco-exl3-2.18bpw.basalt ./run-nemochonk.sh
```

NemoChonk uses ordinary decoding by default. To enable the inline Mistral 5 MTP head, pass `--mtp 1`, `--mtp 2` or `--mtp 3`. This requires a single CUDA slot and target layers that fit the GPU pipeline. `--mtp 0` explicitly disables drafting.

A NemoChonk GGUF has no MTP head of its own. With `--mtp N` it takes the head of the `.basalt` pack next to it, or of the pack given with `--mtp-model`. Only the head is opened (1.6 GB, mostly its routed experts, which stay mapped on the host), not the pack's target weights.

On CUDA, MTP uses a 2-bit draft head shortlist with 64-row rescore against the full head (EXL3, or Q8_0 with `--exl3-dense q8_0`) by default, while EXL3 expert verification runs on the CPU by default. Opt in to GPU EXL3 verification with `STRATA_NEMO_MTP_GPU_EXPERTS=hybrid` (or `=1`) for CPU+GPU hybrid splitting, or `=all` for all-GPU verification. On this RTX 2080 SUPER (PCIe 3.0 x16) paired with the 16-core AVX-512 Ryzen 9 7945HX, streaming EXL3 experts through the pageable staging ring (~7 GB/s effective) is slower than CPU EXL3 decode (~14 GB/s from DDR5) at depths 1–2 and only breaks even in hybrid mode at depth 3.

The target sampler selects every token. A mismatch discards the remaining drafts and replays the committed prefix of that window. This can cost more than ordinary decoding, especially when consecutive drafts rarely match. Compare `timings.predicted_per_second`, `timings.draft_n` and `timings.draft_n_accepted` on the same request. The launcher skips the initial 512-token warm-up for EXL3 packs unless you set `STRATA_WARMUP=1`.

### IQ3_XXS GGUF with the pack's head

The derisked IQ3_XXS GGUF with the head of the EXL3 pack, launcher settings, temperature 0, three short chat prompts
(67 to 160 tokens each, one run per prompt; two for `--mtp 0` and `2`).

| `--mtp` | Drafts accepted | Decode (tok/s) |
|---:|---:|---:|
| 0 | | 47.2-48.9 |
| 1 | 131 of 182 | 41.0-44.9 |
| 2 | 156 of 268 | 37.1-42.2 |
| 3 | 176 of 339 | 35.4-43.0 |

Drafts are slower here. The three depths gave the same text; two of the three replies differ from `--mtp 0`, which
itself changes with `STRATA_NEMO_GPU_EXPS=0`.

### Native EXL3 products

CUDA multiplies by the 257 dense EXL3 projections, the output head among them, straight from the trellis
(`src/cuda/exl3.cu`). Before, they were converted to Q8_0 at load. The weights take 2,727 MiB of VRAM instead of 4,414.
A Q8_0 product is still quicker for one token, so `--exl3-dense q8_0` brings the conversion back for when the
VRAM is not needed. The routed experts ran on the CPU either way at the time (see the last section), with int16 AVX-512 kernels and, in prompt chunks,
one expert at a time from up projection to down projection.

`bench` with the launcher's settings (Turbo4 KV, 16 pinned threads, CPU fraction 0.62, chunk 2,048, 70% weight budget,
200,000-token context), prose prompt. Rows with several numbers are separate runs of two repetitions.

| Build | Prompt | Prefill (tok/s) | Decode (tok/s) |
|---|---:|---:|---:|
| Before (Q8_0 projections, f32 experts) | 256 | 28.0 | 37.2 |
| Native projections, f32 experts | 256 | 28.1 / 28.2 | 35.5 / 35.4 |
| Native projections, int16 experts | 256 | 352.8 / 354.1 | 46.9 / 47.0 |
| Native projections, int16 experts | 2,048 | 381.8 / 382.2 | 45.7 / 46.0 |
| The same with each expert fused | 2,048 | 666.6 / 664.1 | 45.6 / 45.5 |

Projections compared with int16 experts, before the fusion, prompt of 1,024:

| Projections | `--mtp` | Decode (tok/s) |
|---|---:|---:|
| Q8_0 | 0 | 50.2 / 50.2 |
| Native | 0 | 46.6 / 46.5 |
| Q8_0 | 2 | 61.1 |
| Native | 2 | 57.9 |

Teacher-forced over 701 tokens of English documentation (`score`), the top token is the text's own 438 times before,
439 with native and 438 with Q8_0 projections. The new builds agree with the old one on 688 of the 701 top tokens.

The bench prompt repeats, so MTP drafts are accepted far more often there (82 of 86) than in a chat. The chat
comparison below predates these kernels.

### Short chat comparison

Two clean, non-overlapping requests per setting, temperature 0, prompt “What is two plus two?”, 21 input tokens and 52 generated tokens. All 18 replies matched `--mtp 0` identically in both `content` and `reasoning_content`. The server used CUDA, Turbo4 KV, 16 pinned threads, CPU fraction 0.62, chunk size 2,048, 70% GPU weight budget and a 200,000-token context. All MTP runs used the 2-bit draft head shortlist with 64-row Q8 rescore.

| Drafts | Verification (`STRATA_NEMO_MTP_GPU_EXPERTS`) | Accepted per request | Decode run 1 (tok/s) | Decode run 2 (tok/s) |
|---:|---|---:|---:|---:|
| 0 | — | — | 37.02 | 37.01 |
| 1 | CPU (default, `0`) | 17/26 | 30.56 | 30.30 |
| 2 | CPU (default, `0`) | 19/40 | 24.29 | 24.15 |
| 3 | CPU (default, `0`) | 19/54 | 20.12 | 20.02 |
| 1 | Hybrid (`hybrid` / `1`) | 17/26 | 25.91 | 25.84 |
| 2 | Hybrid (`hybrid` / `1`) | 19/40 | 22.65 | 22.74 |
| 3 | Hybrid (`hybrid` / `1`) | 20/54 | 20.33 | 20.38 |
| 1 | All-GPU (`all`) | 17/26 | 14.52 | 14.53 |
| 3 | All-GPU (`all`) | 20/54 | 11.27 | 11.27 |

For comparison, prior runs without the 2-bit draft head (with background CUDA compilation tests) reached 35.18/35.35 tok/s (`--mtp 0`), 29.24/29.18 tok/s (`--mtp 1`), 23.13/22.97 tok/s (`--mtp 2`) and 19.27/19.23 tok/s (`--mtp 3`). With the 2-bit draft head, `STRATA_NEMO_PROF=1` showed why hybrid still trails CPU-only at shallow depths: on `n=2` windows, hybrid took 48–56 ms (`cpu=35–40 ms`, `gpu=15–19 ms`, `prep=9–13 ms`) versus 42–43 ms CPU-only (`moe_wall=36 ms`, `prep=4 ms`), as the ring-buffer `htod` copies contend with the 16 pinned Rayon workers. On `n=4` windows, hybrid (`71–86 ms`) broke even with CPU-only (`81 ms`) and cut all-GPU (`133–163 ms`) roughly in half.

For this workload, ordinary decoding (`NEMO_MODEL=~/LLM/nemochonk-nano-gsq-rco-exl3-2.18bpw.basalt ./run-nemochonk.sh`, `--mtp 0` default) gave the highest throughput.

## Pre-pull baseline (branch `qwen4-2080s-256k`, before pulling `origin/main`)

### `bench` throughput (default repeating prose prompt)

| Configuration | `pp 128` prefill (tok/s) | `tg 64` decode @ `pp 128` (tok/s) | `pp 1024` prefill (tok/s) | `tg 64` decode @ `pp 1024` (tok/s) |
|---|---:|---:|---:|---:|
| Session baseline (before AVX-512 fused MoE / GPU pipe / hybrid MXFP4) | — | 37.8 | 406.8 | 37.8 |
| CUDA `--overlap on`, `cpu_frac=auto` (`STRATA_NEMO_GPU_STREAM=16,36`, 3 reps) | 327.3 | 43.2 | 1,163.6 (1,143.7–1,179.9) | 41.6 |
| CUDA `--overlap on`, calibrated `cpu_frac=0.75` (3 reps) | 301.8 (300.8–302.8) | 42.9 (42.8–42.9) | 1,138.6 (1,120.1–1,150.2) | 41.6 (41.6–41.7) |
| CUDA `--overlap off`, `cpu_frac=auto` (1 rep, `tg 16`) | 301.5 | 38.0 | 851.7 | 36.5 |
| Vulkan `--overlap on` (1 rep, `tg 16`) | 280.3 | 23.5 | — | — |

Command (CUDA calibrated):

```sh
target/release/rustingstrata bench \
    --model ~/LLM/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
    --backend cuda --threads 16 --pin --kv q8 --pp 128,1024 --tg 64 --reps 3
```

### Calibration sweep (`1024pp/32tg/prose`, non-repeating `docs/USAGE.md`, 1 rep)

Command:

```sh
target/release/rustingstrata calibrate \
    --model ~/LLM/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
    --backend cuda --threads 16 --pin --kv q8 --pp 1024 --tg 32 --reps 1 --samples 5
```

| `cpu_frac` | Prefill `1024pp` (tok/s) | Decode `32tg` (tok/s) | Score vs `auto` baseline |
|---|---:|---:|---:|
| `auto` (baseline) | 892 | 37.8 | 1.000 (threshold 1.020) |
| `0` (all misses on GPU) | 333 | 36.1 | 0.597 |
| `0.25` | 639 | 41.4 | 0.886 |
| `0.5` | 861 | 41.4 | 1.028 |
| **`0.75` (winner)** | **965** | **41.7** | **1.092** |
| `1` (all misses on CPU) | 965 | 41.1 | 1.084 |

Calibration wrote `cpu_frac = 0.75` to `~/.cache/rusting_strata/strata-NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.json`.

## Post-merge comparison (after merging `origin/main` `247a2629` -> commit `095bd2ab`)

Merged `origin/main` (`55905881..247a2629`) into `qwen4-2080s-256k`, keeping our CUDA MXFP4 kernels, CUDA NemoChonk `GpuPipe`, fused AVX-512 VNNI prefill (`run_expert_fused`), and `cpu_frac` calibration while adopting upstream's:
- 4-row AVX-512 VBMI+VNNI MXFP4 decode kernel (`mxfp4::decode_tile`, wired via `mxfp4::decode_many` into `matvec_int_jobs` for 1-token NemoChonk decode)
- Full-featured `nemochonk::chat` (tool calls, `tool_choice`, grammar, DRY, thinking budget, multi-part content)
- Vulkan MXFP4/MXFP8 shaders and DeepSeek `host_prefill` / `prefill_chain`

### Pre-pull vs post-merge (`--backend cuda --threads 16 --pin --kv q8 --pp 128,1024 --tg 64 --reps 3`, calibrated `cpu_frac=0.75`)

| Metric | Pre-pull (`9401780f`) | Post-merge (`095bd2ab`) | Delta |
|---|---:|---:|---:|
| `pp 128` prefill (tok/s) | 301.8 (300.8–302.8) | 299.8 (297.0–301.4) | −0.7% (noise) |
| `tg 64` decode @ `pp 128` (tok/s) | 42.9 (42.8–42.9) | **44.3 (44.1–44.5)** | **+3.3% (+1.4 tok/s)** |
| `pp 1024` prefill (tok/s) | 1,138.6 (1,120.1–1,150.2) | 1,138.2 (1,123.3–1,149.9) | −0.04% (flat) |
| `tg 64` decode @ `pp 1024` (tok/s) | 41.6 (41.6–41.7) | **42.9 (42.9–43.0)** | **+3.1% (+1.3 tok/s)** |

**Verdict: Better.** Prefill throughput is unchanged at `~1,138 tok/s` (`pp 1024`), while decode improved by **+3.1% to +3.3%** (`42.9 -> 44.3 tok/s` at `pp 128`, `41.6 -> 42.9 tok/s` at `pp 1024`) from combining upstream's 4-row AVX-512 VBMI+VNNI MXFP4 decode path with our CUDA `GpuPipe` and AVX-512 VNNI fused prefill. Greedy generation (`--temp 0 -n 32`) was verified coherent post-merge.

## 200,000-token CUDA configuration

The CUDA launcher defaults to 2,048-token chunks and Turbo4 KV. The following benchmark uses FP16 for comparison.
The 1,024-token Q8 calibration sweep gave the highest prefill rate at
`--cpu-frac 0.75` (942 tok/s versus 878 for auto). The combined calibration
score retained auto, so the launcher explicitly selects 0.75. The 80% weight
budget left only 56 MiB free during a long 2,048-chunk run, which was stopped.
The 70% budget completed the full window.

One timed repetition per length, after a warmup. The benchmark repeats the
file as necessary to reach the requested length. The 200,000-token window
includes 32 tokens for generation.

```sh
STRATA_DS_GPU_FRACTION=0.70 STRATA_NEMO_CHUNK=2048 \
target/release/rustingstrata bench \
  --model ~/LLM/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --backend cuda --threads 16 --pin --ctx 200000 --kv f16 --cpu-frac 0.75 \
  --prompt-file docs/USAGE.md --pp 2048,8192,199968 --tg 32 --reps 1
```

| Prompt tokens | Prefill tok/s | Decode tok/s |
|---:|---:|---:|
| 2,048 | 1,272.6 | 33.3 |
| 8,192 | 702.9 | 30.6 |
| 199,968 | 465.4 | 18.7 |

The 1,000 tok/s target remains unmet at long context. Sparse attention still
uploads the full layer KV history for each prefill chunk, and the indexer
scores each query against the growing history.

### Turbo4 KV

Run `./run-nemochonk.sh` for Turbo4 on CUDA or `./run-nemochonk.sh --kv f16` for FP16. To benchmark Turbo4, replace `--kv f16` with
`--kv turbo4` in the benchmark above. CUDA prefill reads packed keys and
values directly for batches of at least 32 tokens. Smaller batches and
decode use host attention. Each 256-value row uses 136 bytes including
two FP32 norms, compared with 512 bytes for FP16. This saves 73.4% of
the KV payload. The separate index cache is unchanged.

| Prompt tokens | Turbo4 prefill tok/s | Decode tok/s |
|---:|---:|---:|
| 2,048 | 773.4 | 27.8 |
| 8,192 | 633.0 | 30.7 |
| 199,968 | 462.2 | 18.6 |

One repetition per length. A separate test build overlapped the start of
this run, so short-prompt rates may reflect CPU contention.

### Host attention and out-of-order scheduling

The host now splits selected positions among workers. Each worker unpacks
one key and scores it against all 16 heads while other workers can gather
values. Softmax and value accumulation retain selection order. This adapts
the shared KV and history splitting ideas in
[Loopy's attention kernels](https://github.com/itsthecsguy/loopy/blob/main/crates/loopy-cuda/kernels/attention.cu)
to CPU execution.

Set `STRATA_NEMO_OOO=1` to try scheduling staged attention alongside CPU
experts. The router and compressed input are ready before the mixer, so the
CPU can work during the host attention pass. The residual update waits for
both branches. Dense layers still enqueue GPU work early. This experiment
uses the same principle as Basalt's [prefetch across prompt chunks](https://github.com/jesdga95/basalt/blob/main/docs/changelog/0.3.3.md)
within a single layer. It requires overlap and a hybrid expert path.

Using the command above with `--kv turbo4 --pp 2048,8192 --tg 64 --reps 2`,
the rates below are prefill / decode in tokens per second.

| Prompt | Previous binary | New default | STRATA_NEMO_OOO=1 |
|---:|---:|---:|---:|
| 2,048 | 756.3 / 30.4 | 736.7 / 34.0 | 735.4 / 33.5 |
| 8,192 | 623.5 / 28.2 | 634.7 / 32.3 | 634.9 / 31.8 |

A release compilation overlapped the previous binary's run, so the baseline
comparison is approximate. Both final runs were free of build contention.
Reordering cost 0.5 decode tok/s at both lengths and remains opt-in.
The 200k window was configured but the full length was not retested.

### Fused expert decode and staged attention projections

The AVX-512 VBMI/VNNI path now computes one 256-row up-projection tile,
applies the soft-capped activation, and packs the result directly into a
Q8_K block. An expert can start its down-projection as soon as its own blocks
are ready. Resident GPU experts and CPU experts use the existing Rayon pool
during decode. The experimental staged-attention schedule stays off by default.

Staged attention projects Q, K, V and the index key from the device input
and reads their results in one transfer. The output projection writes to
the device residual path directly. Turbo4 prompt packing runs in parallel.
For one to four queries the CUDA indexer uses one warp per head, preserving
the accumulation order of the larger prefill kernel.

Measured on the RTX 2080 SUPER with the same model, prompt file, 16 pinned
threads, 200,000-token capacity, 70% GPU weight budget, 2,048-token chunks,
Turbo4 and CPU fraction 0.75. Both binaries ran without profiling. The short
runs used `--pp 2048,8192 --tg 64 --reps 2`. The new build also ran
`--pp 32768 --tg 64 --reps 1`. All rates are tokens per second.

| Prompt | Previous prefill | New prefill | Previous decode | New decode |
|---:|---:|---:|---:|---:|
| 2,048 | 779.2 | 844.7 | 34.2 | 39.2 |
| 8,192 | 635.9 | 698.1 | 32.1 | 36.4 |
| 32,768 | — | 658.7 | — | 34.3 |

The 2,048-token prefill samples ranged from 799.8 to 889.6 tok/s on the
new build. The full 200k window has not been rerun with these changes.

### Shared FFN, residual streams and recurrent convolution

The CUDA pipeline reuses two full-width activation buffers across the mixer,
router, shared FFN and routed output. Removing three FP32 buffers saves
`3 × 3072 × 4` bytes per chunk token, or 72 MiB at 2,048 tokens. This is
the allocation difference at the same chunk capacity. It excludes the KV
cache, expert weights and backend scratch.

The mixer and router read the same residual streams in one kernel. The
mixer update and normalized shared FFN input also share a kernel. The
recurrent path combines convolution, SiLU, Q/K normalization and writing
the next history. It preserves the previous history for rollback. CUDA
and Vulkan share projection code. Vulkan retains separate convolution and
normalization kernels.

Same settings as above, with 64 generated tokens. Rates are tokens per
second. The five-repetition 2K comparison ran the new binary first to
reverse the initial run order.

| Prompt | Repetitions | Previous prefill | New prefill | Previous decode | New decode |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 2 | 882.1 | 797.8 | 39.2 | 39.6 |
| 2,048 | 5 | 895.6 | 896.0 | 39.8 | 40.3 |
| 8,192 | 2 | 703.4 | 707.0 | 36.4 | 36.9 |

The initial 2K prefill slowdown did not repeat. The five-run decode ranges
overlap (38.9–40.7 before, 40.2–40.5 after). Treat the speed difference as
small and uncertain. The allocation savings are independent of timing.

## Experts in VRAM that follow the routing

Before, the experts in VRAM were the first ones that prompts used often, the same number for each layer, and never
changed. Now the most used ones across all layers are kept there and swapped as the text changes (see
[MODELS.md](MODELS.md)).

`Fixed-Concise-NemoChonk-Nano-95B-A7B-Derisked-GSQ-RCO-IQ3_XXS.gguf` with the options of `run-nemochonk.sh`.
Decode: three prompts of about 30 tokens, 250 tokens each, two interleaved runs per version, the new one with
a saved profile. GPU share: experts used that were in VRAM, sampled every 32nd token.

| | Before | Now |
|---|---:|---:|
| Decode (tok/s) | 46.9-51.7, mean 48.6 | 52.6-56.5, mean 54.9 |
| GPU share while decoding | 8% (2% after a long prompt) | 38-40% |
| 4 parallel requests (tok/s, one run) | 72 | 82 |
| Host cache of 14,000 MiB, `--no-arena`: decode (tok/s, one run) | 14.5-18.7 | 18.9-25.6 |

The dense weights take about 4 GB of the card, so about 1,000 of the 14,336 experts fit. A prompt of 110,619 tokens
read at 859-867 tok/s without running out of VRAM.

### The same for the EXL3 pack

`nemochonk-nano-gsq-rco-exl3-2.18bpw.basalt`, options of `run-nemochonk.sh`, 200 tokens per reply. Decode is
the range over a 4,440-token prompt and three of about 30 tokens; prefill is for the long one. Two runs per row, one for
the MTP rows and for `q8_0` before, two batches for the parallel row. "Now" starts with a saved profile.

| `--exl3-dense` | | Before | Now |
|---|---|---:|---:|
| `q8_0` | Decode (tok/s) | 46.3-49.0 | 49.8-53.7 |
| `q8_0` | Prefill (tok/s) | 601 | 711-725 |
| `q8_0` | Decode with `--mtp 2` | 35.1-42.4 | 43.6-49.0 |
| `q8_0` | 4 parallel requests | 71 | 97-99 |
| `native` | Decode (tok/s) | 43.3-46.1 | 44.2-47.6 |
| `native` | Prefill (tok/s) | 599-602 | 795-802 |
| `native` | Decode with `--mtp 2` | 36.2-40.1 | 38.7-46.3 |

About 2,200 of the 14,336 experts fit with `native` projections (57-61% of the experts used in decode) and 1,200 with `q8_0`
(41-42%). Decode is still quicker with `q8_0`: with that many experts on the GPU its other work sets the pace, and the
Q8_0 projections shorten it. Capping the experts per token at 3 to 5 gained 2% with `native` and nothing with `q8_0`.

EXL3 experts on the GPU are within 1e-6 of the exact product for a decoded token (int16 CPU kernels: 2e-4).

## Experts in VRAM without a copy in RAM

Binary defaults with `--pin --kv turbo4 --ctx 200000`, 200 tokens per reply, a 4,440-token prompt and three short ones; decode is
for the short ones. "Both" is `STRATA_NEMO_KEEP_RAM=1`, measured with 128 MiB less VRAM kept free. "VRAM only" includes the
tokens the server spends on comparing the CPU with the GPU after a start.

| | RAM of the process, both | VRAM only | Decode, both (tok/s) | VRAM only |
|---|---:|---:|---:|---:|
| IQ3_XXS GGUF | 39.6 GB | 37.6 GB | 53.1-56.5 | 50.9-55.3 |
| EXL3 pack | 32.1 GB | 28.6 GB | 47.1-47.7 | 46.1-48.2 |

EXL3 experts are now also copied to the GPU for prompts: the long prompt of the pack is read at 1,088-1,105 tok/s (795-802
before), one of 114,220 tokens at 818. With `--cpu-frac 0` everything runs on the GPU, which on this card with PCIe 3.0 is slower: decode 18-21 tok/s for
the GGUF and 24-26 for the pack. Left to itself the server stays with the CPU here.
