# NemoChonk-Nano-95B-A7B-Preview on RTX 2080 SUPER + Ryzen 9 7945HX

Benchmark and calibration results for `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL` (two shards, 50.9 GB total, MXFP4 routed experts) on Linux.

## Hardware

- CPU: AMD Ryzen 9 7945HX (16 physical cores / 32 threads, AVX-512 VNNI)
- RAM: 61 GiB DDR5 (model fits in anonymous arena memory: 47,229 MB + 3,679 MB)
- GPU: NVIDIA GeForce RTX 2080 SUPER 8 GiB VRAM (`sm_75`, Turing `m16n8k8`, weight budget 6,067 MiB)
- Settings: `--threads 16 --pin --kv q8` (chunk 1,024 on CUDA, 512 on Vulkan)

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
