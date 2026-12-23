# RustingStrata

[![Reviewed by Aletheore](https://img.shields.io/badge/Reviewed%20by-Aletheore-16140F)](https://aletheore.com)

RustingStrata is a pure-Rust inference engine for GGUF models, built for MoE models that do not fit in VRAM. Experts
that do not fit in VRAM run on the CPU at the same time as the GPU work. It runs on CUDA and Vulkan with no C++ build
step and no ggml, and it has a chat page and an OpenAI-compatible server.

Version 1.8.8.

## Numbers

Qwen3.6-35B-A3B on an RTX 3060 12 GB (Ryzen 5 7600X, 32 GB RAM), CUDA, greedy, against llama.cpp tuned for the same
file. Neither file fits in VRAM.

| | RustingStrata | llama.cpp |
|---|---|---|
| UD-Q5_K_M (25.2 GiB), decode after a 4K prompt | **80.5 tok/s** | 64.4 |
| UD-Q5_K_M, prefill of a 4K prompt | **1530 tok/s** | 1118-1122 |
| UD-Q2_K_XL (11.7 GiB), decode after a 4K prompt | **113.4 tok/s** | 66.5 |
| UD-Q2_K_XL, prefill of a 4K prompt | 2216 tok/s | ~2236 |

### Many users at once

`serve --parallel N` decodes the requests together in one batched forward (CUDA). The table is total decode tok/s on
the same machine. The load script is `tools/loadtest.py`: N streamed chats at once, 128 reply tokens each, greedy.

| Clients | Qwen3-4B, RustingStrata (Q4_K_M) | Qwen3-4B, vLLM 0.33 (bf16) | Qwen3.6-35B-A3B UD-Q5_K_M, RustingStrata |
|---:|---:|---:|---:|
| 1 | 91.3 | 36.7 | 49.0 |
| 4 | 228.1 | 139.9 | 88.9 |
| 16 | 799.0 | 520.1 | 100.7 |
| 64 | 1698 | 1688-1765 | 129.3 |

- vLLM runs bf16 weights and RustingStrata runs Q4_K_M, so the Qwen3-4B columns are not like for like.
- The 27 GB MoE file does not fit on the 12 GB card, so vLLM was not run on it.
- The MoE column moves by about 30% between runs on this machine.

## Install

```powershell
# Windows: installs to %LOCALAPPDATA%\Programs\RustingStrata, adds it to PATH, makes a Start menu entry
irm https://raw.githubusercontent.com/RustingStudio/RustingStrata/main/install.ps1 | iex
```

```bash
# Linux x86_64: installs to ~/.local/bin
curl -fsSL https://raw.githubusercontent.com/RustingStudio/RustingStrata/main/install.sh | sh

# Arch Linux (AUR)
yay -S rustingstrata-bin

# From source (Rust 2024 edition; on Windows install the Visual Studio C++ Build Tools first)
cargo build --release    # the binary is target/release/rustingstrata
```

Binaries are also on the [releases page](https://github.com/RustingStudio/RustingStrata/releases).

`rustingstrata update` replaces the binary with the newest release. `rustingstrata update --check` only says whether
one is out, and `serve` prints a line at start when one is. A binary from a package manager (the AUR package) is
updated with that package manager.

### GPU requirements

By default a model runs on CUDA when it loads, else on Vulkan, else on the CPU. `--backend` with `cuda`, `vulkan`, `hip` or `cpu` chooses one.

| Backend | Needs |
|---|---|
| CUDA | An NVIDIA driver with the CUDA NVRTC library. Pascal (sm_61), Volta (sm_70), Turing (sm_75) and Ampere or newer (sm_80+). |
| Vulkan | A Vulkan 1.3 driver with int8/16/64 and subgroup size 32 or a fixed 64. |
| HIP (experimental) | A ROCm runtime with hiprtc (`libamdhip64.so`, `libhiprtc.so`) and an RDNA card. |

- The first CUDA or HIP run compiles the kernels and caches them.
- Blackwell needs the CUDA toolkit (NVRTC) 12.8 or newer. CUDA 13 dropped Pascal and Volta, which need 12.x.
- NVRTC is looked for on the library path, in `CUDA_PATH` and in the usual toolkit folders. Without it the run falls
  back to Vulkan.
- The CUDA kernels follow the card. `--cuda-kernels generic|ada|blackwell` picks a set by hand, for comparisons.

### Uninstall

Delete the binary and the data folders. The models folder can be large: keep it if other tools use the files.

```bash
rm ~/.local/bin/rustingstrata           # AUR: yay -R rustingstrata-bin
rm -r ~/.cache/rusting_strata           # kernels, calibration, expert profiles
rm -r ~/.local/share/rusting_strata     # downloaded models, usage stats
```

Windows (PowerShell):

```powershell
Remove-Item -Recurse "$env:LOCALAPPDATA\Programs\RustingStrata", "$env:LOCALAPPDATA\rusting_strata"
Remove-Item "$([Environment]::GetFolderPath('Programs'))\RustingStrata.lnk"
$d = "$env:LOCALAPPDATA\Programs\RustingStrata"
[Environment]::SetEnvironmentVariable('Path', ((([Environment]::GetEnvironmentVariable('Path','User')) -split ';') -ne $d) -join ';', 'User')
```

`XDG_CACHE_HOME`, `XDG_DATA_HOME` and `--models-dir` move these folders: delete them where you pointed them. Models
that the chat page found in the Hugging Face or llama.cpp cache stay there.

## Quick start

Run `rustingstrata` with no arguments, or double-click `rustingstrata.exe` on Windows. It starts a server on
http://127.0.0.1:8080 and opens the chat page. The chat page downloads models from Hugging Face and switches between
the models in your models folder.

Any app that takes an OpenAI-compatible address can use `http://127.0.0.1:8080/v1` (Open WebUI, Jan, SillyTavern,
code editors).

`rustingstrata interface` asks a few questions in the terminal, prints the command they make and runs it.

With flags:

```bash
M=path/to/model.gguf

rustingstrata serve --open                     # the chat page; it downloads models
rustingstrata calibrate --model $M --dry-run   # preview what calibrate will measure
rustingstrata calibrate --model $M             # once per model and machine: finds the fastest settings
rustingstrata chat --model $M                  # --think false turns thinking off, --temp 0.7 samples
rustingstrata generate --model $M --prompt "Write a haiku about rivers." -n 128
rustingstrata serve --model $M --addr 127.0.0.1:8080
rustingstrata serve --model $M --pretty --graph --status-interval 250ms   # live metrics and speed graphs
rustingstrata bench --model $M --pp 512,4096 --tg 128
```

## Models

Pass the first shard of a split file. Every model works with `chat`, `generate`, `serve`, `bench` and `score`.
`--parallel` works for
all but Inkling 2, Kaze-T1 and the Qwen family on the CPU; `--split` for every model that runs on a GPU but Inkling 2.

| Family | Runs on | Notes |
|---|---|---|
| Qwen3, Qwen3-Next, Qwen3.5/3.6, Qwen3.8-Flash-Next, Qwen4-35B-A3B, Ternary Bonsai 2, Recursive Flint, SenseNova-Loop | CUDA, Vulkan, CPU | LoRA, MTP drafts |
| MiniCPM5 | CUDA, CPU | |
| LFM3, Nanbeige4.3, Kaze-T1 | CPU | |
| NemoChonk Nano | CUDA, Vulkan, CPU | images, tools; `.basalt` packs too |
| DeepSeek-V4.1-Flash, Hy4-flash, Kolibri 1.1, Inkling 2 Mini, Raon-1 mini, Gemma 4 | CUDA, Vulkan, CPU | |
| GLM-5.3-Flash, GigaChat 4 | CUDA, CPU | |
| Muse Glimmer 1.5 | CPU with GPU offload | images, DFlash2 drafts |

GGUF types: F32, F16, BF16, F8_E4M3, Q4_0 to Q8_1, the K-quants, IQ1_S to IQ4_NL, Q1_0, Q2_0, PQ2_0, TQ1_0, TQ2_0,
PTQ1_0, MXFP4, NVFP4, and TQ2_T, TQK6 and TQK7 of agentionai's fork.

## Options

`rustingstrata COMMAND --help` describes every option. Everything is set there; there are no environment variables to
know. The ones that matter most:

| Option | What it does |
|---|---|
| `--backend NAME`, `--device 0,1`, `--split 30,70` | Where to run, and how several GPUs share the layers (by default in proportion to the VRAM they have free). `--device 0,0` lets one GPU stand in for two, to test a split. |
| `--ctx N` | Context length. K/V memory grows with it. |
| `--kv q8` | K/V cache format: `f16`, `q8`, `q5`, `q4`, `q2`, `turbo4`, `turbo3`, `turbo2`, or a pair such as `f16-q8`. |
| `--kv-host all` | K/V cache in RAM, which leaves the VRAM to experts. |
| `--cpu-frac F` | Fix the CPU's share of the experts missing from VRAM, from `0` (all on the GPU) to `1`. Without it, the share is timed during warm-up and now and then while running, and the fastest one is kept. A changed share changes rounding, so fix it for repeatable replies. |
| `--mtp N`, `--mtp-model FILE`, `--draft-model FILE`, `--spec-type` | Speculative decoding. |
| `--vram-margin MB`, `--expert-mb MB`, `--cache-ram MB` | VRAM left free; most VRAM for experts (all that is free by default; the Qwen family needs a fixed `--chunk` with it); RAM for parked conversations. |
| `--mmproj FILE` | Image input. An `mmproj*.gguf` next to the model is found by itself. |
| `--lora FILE:SCALE` | LoRA adapter, Qwen family only. |
| `--preset FILE` | Read options from a file of `name = value` lines. Options given on the command line win. |
| `--profile`, `--verbose` | Where the time goes; details for a bug report. |

`rustingstrata calibrate --model FILE` measures the fastest settings once per model and machine, and later runs use
them.

## Server

The server speaks the OpenAI API (`/v1/chat/completions`, `/v1/models`), the Anthropic API (`/v1/messages`,
`/v1/messages/count_tokens`), and has `/health`, `/metrics`, `/slots`, `/tokenize` and `/detokenize`. Reasoning comes
in `reasoning_content`; `--think false` turns it off.

`serve --router FILE` serves several models, one loaded at a time. The file has the preset syntax, with a section per
model (see `examples/router.example.toml`).

For other people:

```bash
rustingstrata serve --model $M --parallel 4 --ctx 32768 --kv q8 --max-tokens 4096 \
    --api-key @/etc/strata/admin.key --api-keys /etc/strata/keys.txt --usage-log usage.jsonl
```

- `@FILE` keeps a key out of the process list. The keys file has one `name key` pair a line; those keys reach only the
  chat, token and model-list routes. A changed file applies from the next request.
- Keep it on the loopback address behind a reverse proxy with TLS. Without a key, anyone who reaches the port can use
  the server.
- `--ctx` is per conversation, so `--parallel N` takes N times the K/V memory.

Docker (NVIDIA):

```bash
docker build -t rustingstrata .
docker runs all -p 8080:8080 -v ./models:/models -v strata-cache:/cache rustingstrata
```

A second machine can hold the first layers, with the same model file on both:

```bash
rustingstrata rpc-worker --model $M --addr 0.0.0.0:50052 --rpc-key @key.txt   # there
rustingstrata serve --model $M --rpc 192.168.1.5:50052 --rpc-key @key.txt
```

The connection is not encrypted: use a network you trust or an SSH tunnel.

## Development

```bash
cargo build --release
cargo test --release      # GPU tests need the model: STRATA_MODEL=path/to/model.gguf
python -I tools/parity.py $M --tag gpu   # agreement with llama.cpp (needs llama-server once)
```

CI only builds, so run the tests before a pull request.

Where things are:

| Path | What |
|---|---|
| `src/main.rs`, `src/settings.rs` | The command line, and the settings it hands to everything below. Nothing reads its configuration from the environment. |
| `src/serve.rs`, `src/web/` | The HTTP server and the chat page. |
| `src/model.rs`, `src/gpu_model.rs` | The Qwen family: CPU and GPU forward. |
| `src/engine/` | The engine of every other model: loading, sampling, chat, server and benchmarks, written once. |
| `src/<model>/` | What one architecture adds to it: an `Arch` (load, template, reply format) and a `Model` (forward). |
| `src/cuda/`, `src/vulkan/`, `src/hip/` | The GPU backends, behind the trait in `src/backend.rs`. |

To add an architecture, implement `engine::Arch` and `engine::Model` and list it in `with_arch!`.

Tests that need a model file read its path from a variable named in the test and skip without it.
`STRATA_TEST_BACKENDS=cuda` limits the GPU tests to one backend.

## License

RustingStrata is released under the [RustingStrata License 1.0](LICENSE.md). You may use, modify and distribute it,
including for commercial services, as long as you keep the license and credit Vasyl Trefilov as the original author.
You may not sell RustingStrata itself.
