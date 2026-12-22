# Models

Which GGUF files RustingStrata runs, with which command, and what is limited per model. Flags are in
[USAGE.md](USAGE.md). Speed tables are in [BENCHMARKS.md](BENCHMARKS.md).

## Architectures

| Model family | `general.architecture` | GPU | Decoding | Notes |
|---|---|---|---|---|
| Qwen3 | `qwen3`, `qwen3moe` | CUDA or Vulkan with `--gpu`, CPU without it | sampling | |
| Qwen3-Next | `qwen3next` | same | sampling | |
| Qwen3.5 / Qwen3.6, [Ternary Bonsai 2](#ternary-bonsai-2-2b-and-9b-ptq1_0) | `qwen35`, `qwen35moe` | same | sampling | |
| Qwen3.8-Flash-Next, [Qwen4-35B-A3B](#qwen4-35b-a3b-ud-q5_k_m-395-gb) | `qwen4exp` | same | sampling | pass the first shard |
| [MiniCPM5-15B-A2.5B](#minicpm5-15b-a25b) | `minicpm5_moe` | CUDA with `--gpu`, CPU without it | sampling | text; `--mtp 0` |
| SenseNova-Loop | `sensenova_loop` | same | sampling | |
| [LFM3](#lfm3-vl-2b-on-cpu) | `lfm3` | CPU only | sampling | images with `--mmproj`; `--fast-cpu` |
| [Nanbeige4.3](#nanbeige43-3b-on-cpu) | `nanbeige` | CPU only | sampling | looped 22×2 layers; `--fast-cpu` |
| Recursive Flint | `flint` | same | sampling | |
| [Kaze-T1-10M-A7M](#kaze-t1-10m-a7m) | `kazet` | CPU only | sampling | Chat and Base, text only |
| [Gemma 4](#gemma-4-26b-a4b-ud-q4_k_xl-17-gb) | `gemma4` | opens the GPU itself | greedy only | attention runs on the CPU |
| [NemoChonk Nano 95B A7B Preview](#nemochonk-nano-95b-a7b-preview) | `nemochonk` | CUDA or Vulkan with CPU fallback | sampling | images with Pixtral `--mmproj`, tool calls, two shards |
| [DeepSeek-V4.1-Flash](#deepseek-v41-flash-iq2_xxs-249-gb) | `deepseek41` | CUDA, Vulkan | greedy only | pass the first shard |
| [GLM-5.3-Flash](#glm-53-flash-ud-q2_k_xl-119-gb) | `glm5-next` | CUDA | greedy only | pass the first shard |
| [Hy4-flash](#hy4-flash-iq2_siq2_xxs-85-gb) | `hy_v4_flash` | CUDA or Vulkan | greedy only | pass the first shard |
| [Kolibri 1.1](#kolibri-11-q4_k_m-434-gb) | `kolibri1` | CUDA or Vulkan | greedy only | |
| [GigaChat 4](#gigachat-4-37b-a4b-q4_k_m-23-gb) | `gigachat4` | CUDA, HIP on AMD | greedy only | MTP drafts, Vulkan untested |
| [Inkling 2 Mini](#inkling-2-mini-iq4_nl-176-gb) | `inkling2_loop`, `inkling2` | CUDA or Vulkan | sampling | |
| Raon-1 mini | `raon1` | CUDA or Vulkan | greedy only | |
| [NemoChonk Nano 95B-A7B](#nemochonk-nano-95b-a7b-iq2_m-35-gb-q4_k_m-59-gb-mxfp4-60-gb) | `nemochonk` | CUDA and Vulkan tested, HIP kernels from upstream untested here | sampling | images with Pixtral `--mmproj`, tool calls |
| [Muse Glimmer 1.5 30B](#muse-glimmer-15-30b) | `muse-glimmer` | CPU with GPU offload | greedy | optional image projector and DFlash2 drafter |

The rows from Gemma 4 down have their own forward:

- They open the GPU by themselves. `--gpu` is not needed.
- The experts that do not fit in VRAM run on the CPU.
- The chat page of one server loads them like the other models.
- `rustingstrata calibrate` measures their prefill chunk too, except for DeepSeek. See [CALIBRATION.md](CALIBRATION.md).

Every model runs with `chat`, `generate`, `serve` and `bench`. `score` runs the Qwen-family rows, MiniCPM5, Kolibri 1.1,
GigaChat 4, NemoChonk Nano, Kaze-T1 and Inkling 2. `check` is in [USAGE.md](USAGE.md). Image input is in [VISION.md](VISION.md).

VRAM variables of these models:

| Name | Default | What it does |
|---|---|---|
| `STRATA_DS_GPU_EXPERTS` | unset | VRAM budget in GB for the weights and the expert cache |
| `STRATA_DS_GPU_FRACTION` | per model | Share of the free VRAM the weights take when no budget is set |
| `STRATA_DS_GPU` | `1` | `0` runs everything on the CPU |

`STRATA_DS_GPU_FRACTION` defaults to 0.9 for Gemma 4, GLM and Inkling 2, and to 0.95 for DeepSeek and GigaChat 4. On
a card with less than 8 GB free it is 0.6 for Inkling 2, 0.8 for GigaChat 4 and 0.8 to 0.9 for DeepSeek
depending on the space left for KV and scratch. A pair such as
`0.6,0.9` sets both values.

## GGUF types

| Group | Types |
|---|---|
| Float | F32, F16, BF16, F8_E4M3 |
| Legacy | Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1 |
| K-quants | Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K |
| I-quants | IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL |
| Low-bit and ternary | Q1_0, Q2_0, PQ2_0, TQ1_0, TQ2_0, PTQ1_0 |
| FP4 | MXFP4, NVFP4 |
| Trellis types of agentionai's llama.cpp fork | TQ2_T, TQK6, TQK7 |

MXFP4 runs on every backend. MXFP8 (the dense matrices of Basalt's Mistral 5 packs) runs on CUDA, Vulkan and the CPU; HIP has no MXFP8 kernels. On Vulkan it matches the CPU decode bit for bit
except for blocks with the two smallest scales (E8M0 exponent 0 or 1, values below 2^-123): their halved scale is an
f32 subnormal, and a device that flushes subnormals, as RADV does, gives 0 there. HIP keeps those subnormals
(`mxfp4_scale_exponents_match_cpu` passes on both GPU backends).

The Gyro files of agentionai load too. Their names say TQ1_0 and TQ2_0, but the experts are stored in the trellis
types.

- `Gyro-S-TQ1_0` (TQK6, TQK7) is tested on CPU, CUDA and Vulkan. `Qwen3.8-Flash-Next-Gyro-S-TQ1_0` is a 58 GB file.
- `Gyro-M-TQ2_0` (TQ2_T) has the same layout but was not run here.
- Gyro-L (TQP5 to TQP7) is not supported yet.

## Kaze-T1-10M-A7M

Use the Chat GGUF for interactive chat and the server. It includes the tokenizer, template and n-gram memory.
The Base model works with raw prompts in `generate`, `score` and `perplexity`. Its auxiliary MTP head is unused.

```bash
M=Kaze-T1-10M-A7M-chat-F32.gguf
rustingstrata check --model "$M"
rustingstrata chat --model "$M" --temp 0
rustingstrata serve --model "$M" --addr 127.0.0.1:8080
rustingstrata bench --model "$M" --pp 32,384 --tg 128
```

With F32 and greedy decoding, asking `Tell me something cool` gives `A day on Venus is longer than its year.`
F8, Q6_K and Q4_K can give different replies. The CPU forward expands the transformer weights to F32 once
and reads only the needed rows of the memory tables from the GGUF. Passing `--gpu` still runs KazeT on the CPU.

The default context is 512 tokens including the reply. Explicit `--ctx` values up to 2048 are supported,
but the model was trained at 512. The benchmark counts all requested decode steps even across end markers.

To check all four Chat files against native reference results, set `STRATA_KAZET_DIR` to their folder and run
`cargo test --release --lib kazet:: -- --include-ignored`.

## MiniCPM5-15B-A2.5B

Download a GGUF from [OpenBMB](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF) and start, for example:

```bash
rustingstrata serve --gpu --backend cuda --model MiniCPM5-15B-A2.5B-Q4_K_M.gguf --ctx 8192 --mtp 0
```

The current MiniCPM5 GPU implementation requires CUDA; Vulkan and HIP are not implemented for this architecture.
The model is text-only. The server processes each slot's prompt separately and interleaves individual decode steps. Speculative
decoding (MTP, n-grams or the separate DSpark draft model) is not implemented for MiniCPM5. For split GGUFs, pass the
first shard.

## Qwen models

```bash
rustingstrata chat --gpu --model <file>.gguf
```

Decode is greedy "The capital of France is" with `--gpu` (CUDA / Vulkan, second run) on an RTX 3060 12 GB with a
Ryzen 5 7600X and 32 GB RAM.

| Model | Types | Decode |
|---|---|---|
| Qwen3.5-2B (fine-tune) Q4_K_M | Q4_K, Q6_K, ... | 208 / 208 tok/s |
| Qwen3-4B-Instruct-2507 Q4_K_M (dense) | Q4_K, Q6_K | 104 / 110 tok/s |
| Qwen3.5-9B Q5_K_S | Q5_K, Q6_K, Q8_0 | 51 / 53 tok/s |
| Qwen3-30B-A3B-Instruct-2507 UD-Q2_K_XL | Q2_K to Q6_K | 114 / 123 tok/s |
| Qwen3.8-27B UD-IQ3_XXS (dense, 10.8 GB on GPU) | IQ1_S to IQ4_XS, Q2_K to Q8_0 | 20.6 / 20.5 tok/s |
| Qwen3.6-35B-A3B UD-IQ4_XS (57% of experts fit in VRAM) | IQ3_S, IQ4_XS, Q6_K, Q8_0 | 94 / 96 tok/s |
| Qwen3-Next-80B-A3B-Instruct UD-IQ1_S (most experts on the CPU) | IQ1_S to IQ4_NL, Q4_K to Q8_0, BF16 | 92 / 90 tok/s |
| Qwen3.8-Flash-Next GSQ-RCO IQ2_XS (64 GB in two files, pass the `-00001-of-00002` one; 18% of experts fit in VRAM, and with 32 GB RAM the rest are partly read from disk) | Q2_0, IQ1_M to IQ4_XS, Q6_K, Q8_0, F16, BF16 | 22 / 20 tok/s |

## Qwen4-35B-A3B UD-IQ1_S on CPU

The Linux launcher builds a native release from the checkout and runs `--fast-cpu` with four threads.
Keep both GGUF shards together in `../llama-cpp/models/`. To use another location, set `QWEN4_MODEL`
to the full path of `Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf`.

```bash
./run-qwen4.sh
./run-qwen4.sh chat --think false
./run-qwen4.sh serve --addr 127.0.0.1:8080
./run-qwen4.sh bench --pp 32 --tg 32 --reps 3
```

The launcher leaves the model's thinking mode alone. Use `--think false` for direct replies.
The benchmark uses `tools/prompts/bench-natural.txt` and measures prompt processing and generation separately.
Pass `--threads N` to change the number of workers. The launcher processes up to 256 prompt tokens
at a time. Set `STRATA_CPU_PREFILL_CHUNK` to override that size.

The first shard is 9.08 GiB. The 10.73 GiB second shard is an n-gram table. Each token needs
only 16 rows from it. Leave the files mapped so the OS can keep the active experts in RAM.
Keep the chat or server process open to reuse the [conversation state](USAGE.md#prompt-caching).

For many short follow-ups on AVX2, try `STRATA_CPU_PACK_MB=1152 ./run-qwen4.sh`. This keeps
1,141 MiB of dense weights in an eight-row layout for the life of the process. It adds startup
work and can help short prompts. The default uses temporary tiles to save RAM. Both paths
leave the GGUF files unchanged.

## LFM3-VL-2B on CPU

LiquidAI's LFM3 mixes gated short convolutions (16 of 24 layers) with attention. Six attention layers see the whole
context. The other six see the last 256 tokens. The GGUF is 1.05 GB in Q4_K_M, the vision projector 361 MB in F16.
The launcher builds a native release and runs `--fast-cpu` with four threads, as for Qwen4. It looks for both files
in `../llama-cpp/models/`. Set `LFM_MODEL` and `LFM_MMPROJ` to use other paths.

```bash
./run-lfm.sh
./run-lfm.sh chat --think false --image scan.png
echo 'Transcribe all the text in this image.' | ./run-lfm.sh chat --think false --image scan.png
./run-lfm.sh serve --addr 127.0.0.1:8080
./run-lfm.sh bench --pp 32 --tg 32 --reps 3
```

- The model has no GPU forward. `--gpu` stops with an error.
- The chat template opens a `<think>` block unless `--think false`. For text extraction, `--think false` is faster.
- A short convolution keeps only its last six inputs. A checkpoint is therefore about 1.3 MiB including the logits,
  and the [conversation state](USAGE.md#prompt-caching) is reused as for Qwen4. This includes conversations with
  images: a follow-up question about the same image prefills only the new text.
- The launcher sets `STRATA_CPU_PACK_MB=1024`. This keeps 720 MiB of Q4_K matrices in the eight-row AVX2 layout,
  a few percent faster on short prompts and decode. Set it to 0 to save that RAM.
- The launcher caps an image at 1024 tokens (`STRATA_IMAGE_MAX_TOKENS`, about one megapixel). A 1000x640 invoice
  takes 620 tokens: 12 to 16 s to encode, 18 s to prefill, then about 11 tok/s on the i5-8365U. Raise the cap for
  small print. Encoding and prefill time grow with the token count, the encoder's attention faster than linearly.
- Video input is not supported for LFM3-VL.
- `generate` sends the prompt without the chat template, and this model then often stops at once. Use `chat` or
  `serve`.

## Nanbeige4.3-3B on CPU

Nanbeige4.3-3B is a looped transformer (`nanbeige`): 22 physical layers run twice (`num_loops = 2`, 44 virtual layers
with separate KV caches per loop and an inter-loop `output_norm` when `skip_loop_final_norm` is false), 48 query heads
grouped onto 8 KV heads (`head_dim = 128`, Llama adjacent-pair RoPE), and a SentencePiece (`llama`) tokenizer. The
Q4_K_M GGUF is 2.66 GB. The launcher builds a native release and runs `--fast-cpu` with four threads. It looks for
`Nanbeige4.3-3B-Q4_K_M.gguf` in `../llama-cpp/models/`. Set `NANBEIGE_MODEL` to use another path.

```bash
./run-nanbeige.sh
./run-nanbeige.sh chat --think false
./run-nanbeige.sh serve --addr 127.0.0.1:8080
./run-nanbeige.sh bench --pp 32,128 --tg 32 --reps 3
```

- The model has no GPU forward. `--gpu` stops with an error.
- The chat template opens a `<think>` block unless `--think false`.
- The launcher sets `STRATA_CPU_PACK_MB=2800` and `STRATA_CPU_PREFILL_CHUNK=256`. This keeps 2,586 MiB of Q4_K, Q5_K,
  Q6_K and Q8_0 matrices in the eight-row AVX2 layout (packed in ~1.5 s at load), prioritizing the 22 shared physical
  layers read twice per token. Set `STRATA_CPU_PACK_MB=2100` to pack only the layers, or `0` to read the file's layout.
- Multi-turn chat reuses prompt checkpoints across turns on the fast CPU path (`--cache-ram`).

## Qwen4-35B-A3B (UD-Q5_K_M, 39.5 GB)

```bash
rustingstrata chat --gpu --model Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf
rustingstrata serve --gpu --model Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf --parallel 4 --ctx 16384
```

- Pass the `-00001-of-00002` file. The second shard holds the 14.3 GiB n-gram table, which stays in RAM.
- The file does not fit in 12 GB of VRAM. The most used experts stay on the card. The rest run on the CPU.
- `--mtp N` drafts N tokens a step with the MTP layer of the file. See [USAGE.md](USAGE.md).
- `serve --parallel N` works.
- Splitting the layers over two GPUs is in the code but was not run on two cards.

A request's `reasoning_effort` sets the thinking level of the chat template:

| `reasoning_effort` | Level in the prompt |
|---|---|
| `xhigh`, `max` | `xhigh` |
| `high`, `medium` | `high` |
| `low`, `minimal` | `low` |
| `off`, `none` | `off`, thinking is off |
| any other value | ignored |

- Without a level, thinking on renders `high`. Thinking off (`--think false`, `enable_thinking: false`) renders `off`.
- When the level and `enable_thinking` contradict each other, thinking is off.

Quality: same top token as llama.cpp (1579b02) at 618 (CPU), 615 (CUDA) and 618 (Vulkan) of 640 steps. llama.cpp
agrees with itself at 613 of 640. Speed is in [BENCHMARKS.md](BENCHMARKS.md).

### 256k context on an 8 GB RTX 2080 SUPER (GSQ-RCO IQ3_XXS)

```bash
STRATA_CHUNK_MIN=512 STRATA_CHUNK_MAX=8192 rustingstrata serve --gpu --ctx 262144 --kv q8 \
  --model Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --ple Qwen4-35B-A3B-ngram-BF16.gguf
```

RTX 2080 SUPER (PCIe 3.0 x16), Ryzen 9 7945HX, 64 GB RAM. `bench --pp 262016 --tg 128` on a code prompt, all eight
routed experts, Q8 KV cache:

| Build | Prefill tok/s | Decode tok/s |
|---|---|---|
| Before the Turing work (`--arena`) | 940.2 | 62.0 |
| This branch | 2070.7 | 75.5 |

The two-turn server check (`tools/qwen4_long_context`) passes at 260,679 prompt tokens: the three checksums from the
start, middle and end, then the follow-up code turn on 260,797 cached tokens (2016 tok/s prefill, 67-68 tok/s decode).

What the RTX Turing path (sm_75, not TU11x) does for this model:

- The weight file is copied into anonymous, pinned RAM (`--arena`, the default here; `--no-arena` maps it).
- Past 2,048 tokens the sparse attention gathers the selected cells in registers, and the index scores run on tensor
  cores. The pooled index keys are fp16 (`STRATA_QSA_F32=1` keeps fp32), which halves their reads and leaves ~176 MB
  more VRAM for experts.
- The prefill chunk is dynamic by default (`--chunk N` fixes it): the expert slots are lent to a prompt's buffer and
  restored from the RAM copy afterwards. `./run-qwen4-2080s.sh` starts `serve` with `--gpu` by default.
  Pass `--fast-cpu` for CPU inference. With more than four workers and at least 256 selected positions, the
  fast CPU attention path splits positions across workers and scores all eight queries per key together.
- Large dense projections in a prompt go through cuBLAS with fp16 inputs and fp32 sums (`STRATA_CUBLAS=0` keeps the
  fused kernels).
- Decode reads the hyper-connections in three launches instead of five (`STRATA_HC_FUSED=0` keeps five).
- A decode token queues its 16 n-gram rows before reading any. When the rows are not cached, the drive serves them
  together. A 32k decode went from 70.7 to 78.1 tok/s.
- `--mtp 1` works with the dynamic chunk and decodes 5-10% faster. The draft layer's 256k KV cache takes ~360 expert
  slots, so a 256k prompt prefills ~13% slower. It stays off by default.
- Keep the n-gram file on uncompressed storage. On btrfs, `chattr +m` set after the file was written leaves its old
  extents compressed, and a row read from one decompresses 128 KB.

## Ternary Bonsai 2 (2B and 9B, PTQ1_0)

```bash
rustingstrata chat --model Ternary-Bonsai-2-9B-PTQ1_0.gguf --gpu
```

- PrismML's files: `Ternary-Bonsai-2-2B-PTQ1_0.gguf` (429 MB) and `Ternary-Bonsai-2-9B-PTQ1_0.gguf` (2.0 GB).
- They are Qwen3.5 dense models (`qwen35`) with every weight in PTQ1_0, 1.75 bits a weight.
- The Q2_0 files of the same models load too.

Quality: llama.cpp does not read PTQ1_0, so the reference is llama.cpp (GigaChat 4 branch at 0541e50e2) on the Q2_0
file. The PTQ1_0 file gives the same top token at 637 of 640 steps (99.5%), 2B and 9B, CUDA and Vulkan.

## Gemma 4 (26B-A4B UD-Q4_K_XL, 17 GB)

```bash
rustingstrata chat --model <file>.gguf
```

- `--kv`, `--chunk`, `--parallel` and `--cache-ram` have no effect.
- Decoding is greedy.
- Image input needs `--mmproj`. See [VISION.md](VISION.md).

Speed on the reference machine (RTX 3060 12 GB), a 595-token prompt and 64 reply tokens, warm page cache: prefill
109-114 tok/s, decode 34 ms/token (29 tok/s). llama.cpp was not run here. A user report has it well ahead on an RTX
4070 SUPER.

## Kolibri 1.1 (Q4_K_M, 43.4 GB)

The file is [Aleph-Alpha/Kolibri-1.1-GGUF](https://huggingface.co/Aleph-Alpha/Kolibri-1.1-GGUF).

```bash
rustingstrata chat --model Kolibri-1.1-Q4_K_M.gguf
rustingstrata serve --model Kolibri-1.1-Q4_K_M.gguf --addr 127.0.0.1:8080
```

- The GPU is CUDA when an NVIDIA card and driver are present, Vulkan otherwise. `--backend vulkan` or `--backend cuda`
  picks one.
- `--think` sets the "Reasoning effort" system section of the chat template.
- Decoding is greedy. The model's thinking arrives inside `content`.
- The file is larger than 30 GB RAM and 12 GB VRAM together. The experts that are not on the card are then read
  from the drive, and the first request after a start is slower.
- Vulkan was run on the RTX 3060 only, not on an AMD or Intel card.
- On Vulkan, one attention kernel needs about 35 KB of workgroup shared memory. On a card with a smaller limit that
  attention runs on the CPU.

Quality: same top token as llama.cpp at 45, 46, 44 and 46 of 48 steps after prompts of 2k, 3.8k, 16k and 32k tokens.
Two llama.cpp runs of the same file agree with each other at 40-45 of 48. Speed is in [BENCHMARKS.md](BENCHMARKS.md).

## Muse Glimmer 1.5 30B

Use the target GGUF on its own for text. The model uses a sliding window on three out of every four layers.
The remaining layers attend to the full history. Generation is greedy.

```sh
rustingstrata generate --backend cuda --model Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --prompt "The capital of France is" -n 8
rustingstrata serve --backend vulkan --model Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
```

Text generation was tested on CUDA and Vulkan with the INT4-Q4_K GGUF. Image input is experimental and needs a matching `--mmproj`.
Use the chat completions endpoint for serving.

For speculative decoding, add `--draft-model dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`.
The target has no MTP head. DFlash2 starts with a block of four tokens including the anchor.
A full match doubles the block up to the drafter's limit. When most proposals miss, a wide block drops back to four. A further miss can reduce it to two.
If the single proposal at that width misses, the target generates four tokens before trying again.
Set `STRATA_DFLASH_BLOCK=4` for the previous fixed width without pauses. Omit the draft model for ordinary greedy decoding.

## NemoChonk Nano 95B-A7B (IQ2_M 35 GB, Q4_K_M 59 GB, MXFP4 60 GB)

A Mistral hybrid model: recurrent layers and attention layers over three residual streams, a latent MoE with 512
experts. The loader follows llama.cpp PR 35028. The model's own precision is MXFP4: the file llama.cpp's converter
makes from Mistral's weights (MXFP4 experts, the rest BF16, with the MTP block, which is not run) runs on Vulkan, HIP
and the CPU (HIP also runs AtomicChat's MXFP4_MOE build: MXFP4 experts, the rest Q8_0). On CUDA the MXFP4 experts
run too, on the CPU and from the VRAM the weight budget leaves; `STRATA_DS_GPU=0` runs everything on the CPU.

```bash
rustingstrata serve --backend vulkan --model NemoChonk-Nano-IQ2_M.gguf
rustingstrata serve --backend cuda --model NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf
```

- Vision: images work in `generate`, `chat` and `serve` on GPU (CUDA and Vulkan) and CPU with a Pixtral `--mmproj` (auto-discovered when placed next to the model). See [VISION.md](VISION.md).
- MTP: a GGUF has no head the engine runs; `--mtp N` on CUDA takes it from a `.basalt` pack in the same folder, or from `--mtp-model`.
- Tool calls: the template renders `tools`, earlier calls and `tool` messages as llama.cpp does; a reply's
  `[TOOL_CALLS]name[ARGS]{...}` goes out as OpenAI `tool_calls` (finish reason `tool_calls`), and a call that does not
  parse stays in `content` as the model wrote it. `tool_choice` `none` bans the call token; `required` makes the reply
  start with a call (after the think block, if the model opens one); a named function also forces its name, and its
  arguments are held to a JSON object by a grammar (to the function's `parameters` when they have `properties`).
  `parallel_tool_calls: false` keeps the first call. Content given as a list of text parts is joined without a
  separator, as the template does.
- The engine's sampler applies (the GGUF's `general.sampling.*`, the flags, a request's sampling fields, `seed`,
  `logit_bias` and grammar); without a temperature decoding is greedy. The text between `[THINK]` and `[/THINK]`
  arrives as `reasoning_content`, the rest as `content`. `--thinking-budget` and a request's `thinking_budget` end
  the reasoning with `[/THINK]` after that many tokens.
- `reasoning_effort` takes the template's levels `low`, `high` and `max`; `none`, `off` and `minimal` give `low`,
  `medium` gives `high`, `xhigh` gives `max`, a number from 0 to 1 picks by thirds. No value is `high`, the template's
  default (`--reasoning-effort` sets another for `serve` and `chat`); `--think false` or `enable_thinking: false`
  gives `low`. The template has no level without reasoning, so thinking cannot be switched off.
- The model card says it was trained on sequences of 2048 tokens. Longer prompts run, but their quality is not
  measured here.
- The recurrent state and the K/V cannot be cut back. A request reuses the cache only when its prompt starts with
  every token fed before, otherwise the prompt is read again from the start. The template leaves the thinking out of
  an earlier answer, so a second turn in `serve` usually reads the whole conversation again; `chat` keeps the
  cache and the thinking.
- The UD-IQ2_XXS GGUF was tested on an RTX 3060 with CUDA and Vulkan. The Q4_K_M file was run on an RX 9070 XT with Vulkan and HIP.
- A BF16 matrix outside the routed experts whose values all lie on an FP8 grid (each block of 32 values an E4M3 value
  times one power of two) is repacked at load as MXFP8, 33 bytes a block instead of 64, bit-exact or not at all; a
  matrix with one block off the grid stays BF16. With `STRATA_VERBOSE=1` a line gives the count and sizes. This is
  upstream's loader (`nemochonk/forward.rs`); the loader in this branch does not repack. It runs the MXFP8 matrices a
  `.basalt` pack already holds, on CUDA, Vulkan and the CPU.
- EXL3 packs: CUDA multiplies by the dense projections and the output head straight from the trellis, at the size they
  have in the file. `--exl3-dense q8_0` converts them to Q8_0 at load instead: faster decode for more VRAM. Vulkan and
  HIP always get them as Q8_0. The routed experts stay EXL3 in RAM. With AVX-512 VNNI and VBMI2
  the CPU runs them on int16, without the codebook's rounding to fp16 (a relative difference of about 3e-4 in a
  product); other CPUs take the much slower f32 path.

On CUDA, `STRATA_NEMO_CUDA_MOE=1` runs the clamped squared ReLU between the expert projections on the GPU.
It also enables grouped GPU experts for prompt chunks. GPU rounding can change the selected tokens.
The default keeps the original routing and activation behavior and skips unsupported GPU work.
CUDA attention stays on the host by default.

Set `STRATA_NEMO_FAST=1` to try the faster paths on CUDA or Vulkan. Both favor prompt experts used
more than four times when filling the GPU cache. During decode, resident experts use grouped
matrix-vector products when their addresses fit the kernel. CUDA also enables expert fusion and
keeps the recurrent state on the GPU when its weights fit. `STRATA_NEMO_NOGDP=1` keeps that state on
the CPU. These changes can alter token choices. Leave fast mode unset for baseline comparisons.

Past 2,048 keys, fast mode can run Nano's indexer and sparse attention on either GPU backend.
Each query scores only the keys it can see. The best 2,048 positions are kept in sequence order,
with earlier positions winning ties. Each attention layer keeps a GPU copy of its key, value and
indexer rows. Decode uploads only new rows until the buffer grows. The host still holds the full cache.
The GPU path handles Nano's 16 attention heads of width 256 and four index heads of width 128,
up to 32,768 keys, 1,024 queries per chunk and 16,777,216 query-key pairs per chunk. Larger shapes
or insufficient device memory use CPU attention. Set `STRATA_NEMO_NOGPUATT=1` to disable this path.

```bash
STRATA_NEMO_FAST=1 rustingstrata bench --backend cuda --model "$MODEL" --ctx 9216 --pp 256,2048,4096,8192 --tg 65 --reps 2 --threads 6
STRATA_NEMO_FAST=1 rustingstrata bench --backend vulkan --model "$MODEL" --ctx 9216 --pp 256,2048,4096,8192 --tg 65 --reps 2 --threads 6
```

### Vulkan execution

- A prompt chunk (48 tokens or more, 1024 by default) runs on the GPU except for the routing and the streams. A
  recurrent layer is one device chain: the six projections, the conv, the delta-net scan over the chunk and the
  output projection, with the state staying on the GPU. The attention of a chunk runs on the GPU while the context is
  within the indexer's `top_k` (2048 keys). Beyond that it uses the CPU unless fast mode offloads sparse attention. The router, the latent projection and the shared
  expert go in one round trip. The routed experts run in groups, the ones not in VRAM streamed up; the staged ones
  that get at most `STRATA_NEMO_CPUMIN` tokens in the chunk run on the CPU instead, at the same time, so their
  weights do not cross PCIe.
- A decode token keeps the three streams, the recurrent state and the K/V on the GPU, so a mixer layer costs no
  round trip. Each MoE layer reads its router and block input back once, the experts in VRAM run as one grouped call,
  and the others on the CPU at the same time. This path holds for contexts up to 2048 tokens (the indexer's `top_k`);
  a longer context reads the caches back. Fast mode can still offload sparse attention as above.
- The expert cache follows the text: the most used expert that missed takes the slots of a less used one, at most one
  a layer a token. With a 14 GB budget a decode token had 57% of its experts in VRAM, against 24% without it.

| Variable | Default | Effect |
|---|---|---|
| `STRATA_DS_GPU_EXPERTS` | unset (a share of the free VRAM) | VRAM budget in GB for the weights and the expert cache |
| `STRATA_NEMO_CHUNK` | `1024` | Prompt chunk in tokens |
| `STRATA_NEMO_FAST` | unset | `1` enables the experimental Nano GPU paths described above |
| `STRATA_NEMO_CUDA_MOE` | unset | `1` enables CUDA expert fusion and grouped expert GEMMs for Nano |
| `STRATA_NEMO_GPU_MOE_MIN` | `48` | Minimum chunk size for grouped GPU experts on Vulkan or with CUDA fusion enabled |
| `STRATA_NEMO_NOADMIT` | unset | `1` keeps the expert cache as filled first |
| `STRATA_NEMO_NODEV` | unset | `1` disables all-device stream decoding. Sparse attention and recurrent layers may still run on the GPU |
| `STRATA_NEMO_NOGDP` | unset | `1` runs the recurrent layers of a decode token on the CPU |
| `STRATA_NEMO_NOFUSE` | unset | `1` reads the router, the latent projection and the shared expert back in separate trips |
| `STRATA_NEMO_CPUMIN` | `24` (`4` in fast mode) | A prompt chunk runs the staged experts that get at most this many tokens on the CPU; `0` streams them all |
| `STRATA_NEMO_NOGDPCHUNK` | unset | `1` runs the recurrent layers of a prompt chunk on the CPU |
| `STRATA_NEMO_NOGPUATT` | unset | `1` uses CPU attention for prompt chunks and sparse decode |

Speed of the Q4_K_M file on an RX 9070 XT (16 GB), Vulkan, `--vram-margin 2048`, 64 tokens generated, mean of two runs:
a prompt of 512 tokens prefills at 189 tokens/s and decodes at 21; a prompt of 2048 tokens prefills at 186 and decodes
at 15.5 (226 and 16.5 with `STRATA_VK_GFX_QUEUE=1`, the graphics queue family: on AMD the default is a compute-only
family so that a long prefill does not hold back the desktop, and this workload runs about 18% slower there). With
the recurrent layers and the attention of a chunk on the CPU, and a chunk of 256 tokens, the same prompts prefilled at
55 and 54 tokens/s. What is left of a 1024-token chunk is the experts: the ones not in VRAM stream through PCIe once a
chunk, 2 s of its 4.5 s at the link's 12 GB/s on the test machine's PCIe 3.0 x16. These figures cover RustingStrata on the RX 9070 XT.

On the same card with `--backend hip` (`--gpu --pp 512 --tg 64 --vram-margin 3000`, the `leo-ab` run
`runs/nemochonk-hip/20261219-044627`): prefill 111 tokens/s and decode 14.85 tokens/s against Vulkan's 161.7 and 19.2.
The HIP kernels are the same shapes as the Vulkan shaders (`nemo_read`, `nemo_write`, `nemo_kv`, `nemo_attn`,
`nemo_attn_chunk`, `nemo_gdp`, `nemo_conv_chunk`, `nemo_gdp_scan`, `nemo_gdp_norm`, `relu_sqr`). The gap was the
expert budget: `hipMalloc` rounds every allocation up to 2 MiB, so HIP fitted 3658 expert slots in 11861 MiB and left
1927 MiB of the budget unused, against Vulkan's 4878 slots in 12049 MiB with 0 MiB left. A Q4_K expert matrix
(1.69 MiB) took 2 MiB, a Q6_K one (2.46 MiB) took 4 MiB, the 428 dense matrices took 2576 MiB for 2091 MiB of data, and
the ~480 small per-layer vectors of the recurrent and attention layers took ~870 MiB for 84 MiB. On HIP the expert cache, the
dense matrices and those vectors now come from shared chunks (64 MiB, 64 MiB and 4 MiB; Vulkan is unchanged, and
`STRATA_DS_ARENA=0` goes back to one allocation each on HIP). Same command with `STRATA_MLOCK_EXPERTS=1`, three reps,
arenas off then on: 4110 expert slots with 1662 MiB of the budget unused, then 4812 slots with none unused; peak VRAM
15026 then 13792 MiB; prefill 122 then 230 tokens/s and decode 19.3 then 26.5 (Vulkan, same file and flags: 186.7 and
24.5 with 5070 slots). Prefill follows the unused budget rather than the slot count: with arenas off, `--vram-margin
6000` fits only 3387 slots but prefills at 234 tokens/s, because none of the budget is left over; the cause is not
found. The arenas change nothing a kernel computes: `STRATA_NEMO_CHECK_DEV=1` gives the same logit differences with
them on and off, and the argmax of every checked token matches the host path. The MXFP4 file runs on HIP too: on AtomicChat's MXFP4_MOE build (`--gpu --pp 512 --tg 64
--vram-margin 3000`, one run each) HIP prefills 85.1 tokens/s and decodes 15.8 against Vulkan's 176.3 and 18.9;
`score` on the Rome prompt gives the same top token " Rome" on both (-0.0078 against -0.0074 and the CPU's -0.0087).

Checks: the CPU forward agrees with llama.cpp to quantization noise. The GPU paths are compared with the CPU: on a
random-token input the logprob gap to the CPU run is the same (0.12 mean) for every GPU path of this engine, the older
projection-only one included, because the GPU GEMVs quantize their activations to 8 bits. `STRATA_NEMO_CHECK_GDP=1` and
`STRATA_NEMO_CHECK_DEV=1` run each recurrent layer, and each decode token, on the host path as well and print the
difference; `tests/nemochonk_dev.rs` checks the stream, K/V, attention and prompt-chunk kernels against host code. On the MXFP4 file
the Vulkan run and the CPU run (`STRATA_DS_GPU=0`) of `score` agree on the Rome prompt below: top token " Rome" at
log-probability -0.0077 against -0.0079, the same top 5, logits within 1.4% of the largest (prefill) and 1.6% (a decode
token on the device path).

```bash
echo '{"prompt":[1,2599,9056,1398,10188,1460,13125,1046,1879,9056,1398,26048,1460,19639,1046,1879,9056,1398,36096,1460],"continuation":[1]}' > rome.json
rustingstrata score --backend vulkan --model NemoChonk-Nano-95B-A7B-Preview-MXFP4-BF16.gguf --input rome.json
STRATA_DS_GPU=0 rustingstrata score --model NemoChonk-Nano-95B-A7B-Preview-MXFP4-BF16.gguf --input rome.json
```

`score` on 48 teacher-forced tokens after a 1024-token prompt gives the CPU's top token 48 times out of 48 with the
prompt-chunk path (47 of 48 with the CPU path for the recurrent layers and attention); the mean gap of the top token's
log-probability to the CPU is 0.033 against 0.028. `STRATA_NEMO_CPUMIN` moves a few experts' arithmetic from the
GPU to the CPU, which flips near-ties in greedy text (at 28 and 32 on one prompt), so a text compared across settings
is not a regression test.

## GigaChat 4 (37B-A4B Q4_K_M, 23 GB)

The file is [ai-sage/GigaChat4-37B-A4B](https://huggingface.co/ai-sage/GigaChat4-37B-A4B).

```bash
rustingstrata chat --model GigaChat4-37B-A4B-Q4_K_M.gguf
rustingstrata serve --model GigaChat4-37B-A4B-Q4_K_M.gguf --addr 127.0.0.1:8080
```

- `--mtp 1` drafts one token a step with the MTP layer of the file. It is off by default.
- Thinking is on by default and arrives as `reasoning_content`. `--think false` gives an empty think block. So do
  `"think": false` and `"reasoning_effort": "none"` in a request.
- On an AMD card (`--backend hip`) cap the expert cache, for example `STRATA_DS_GPU_EXPERTS=4`, or it fills a 16 GB
  card. See [HIP.md](HIP.md).
- `serve` runs one untimed 512-token prefill at load (`warm-up: ... s` in the log), 10 to 17 s from a cold page
  cache. A request during it waits. `STRATA_WARMUP=0` skips it, but the first request then prefilled at 33 tok/s
  instead of 180 to 231.

Limits:

- Decoding is greedy.
- Only CUDA was run (RTX 3060). The Vulkan path is untested.
- MTP drafts need the GPU and no grammar. At a near tie the output with `--mtp 1` can differ from a run without it.
- The model scores every earlier key, so the cost of a token grows with the context.

Quality: same top token as llama.cpp at 625 of 640 steps (97.7%). Speed is in [BENCHMARKS.md](BENCHMARKS.md).

## DeepSeek-V4.1-Flash (IQ2_XXS, 249 GB)

### Flash 1214

For [AtomicChat IQ2_XS with Q2_K Engram](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/tree/main/IQ2_XS-Engram-Q2_K),
keep all seven GGUF shards together. The tensor table was checked against the release headers.
Full inference on this quantization remains unverified.

```bash
M=/models/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XS-Engram-Q2_K-00001-of-00007.gguf
rustingstrata check --model "$M"
./run-deepseek-1214.sh "$M" --device 0,1 --parallel 2 --chunk dynamic
```

Omit `--device` to use all visible CUDA cards. Dense layers are placed in device order
according to each card's weight budget. Experts use remaining space. `STRATA_DS_ROOM_GB`
overrides the dense allocation per card. Token and Engram lookups use the host mapping.
For a separate Engram file, pass `--ple /path/to/Engram.gguf` to the launcher.

`--parallel N` runs up to N independent chats. Each slot shares model weights and
the expert cache and keeps its own attention history. Requests beyond N wait for
a free slot. Check `GET /slots` for current activity. Each additional active
sequence needs more host and device memory. GPU operations that could evict
in-use experts are serialized, and the runner does not batch multiple chats
into one forward pass. Start with two slots and measure throughput on your cards.

Dynamic prefill targets 64 MiB for attention indices, with bounds of 16 and 512 tokens
(`STRATA_CHUNK_MIN` and `STRATA_CHUNK_MAX`). A numeric `--chunk` overrides
`STRATA_DS_CHUNK`, which in turn overrides automatic sizing.
The sliding window retains raw rows for the active batch. Compressed history grows with
context. The sparse indexer selects causal top-k rows, reuses selections across layers and
prunes candidate blocks where specified by the model.

#### Flash 1214 on a small GPU

The IQ2_XXS release with Q3_K Engram also has seven parts. Keep all seven in the
same directory and pass only `00001-of-00007`. The loader finds the remaining files,
including the n-gram shard. For a single GPU, omit `--device` or pass `--device 0`.

```bash
M=/models/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-Engram-Q3_K-00001-of-00007.gguf
./run-deepseek-1214.sh "$M" --kv turbo4 --ctx 4096 --parallel 2
```

`--kv turbo4` packs the shared MLA key/value row in groups of 128 values with one
scale per group. The 512-wide row uses 264 bytes plus separate attention metadata.
The CUDA and HIP paths unpack the selected rows on the device. Check the
`DeepSeek KV` startup line to verify the format. Quantization can change generation.

#### Expert lookup table

Each token visits every layer but selects only a few routed experts per layer.
The table counts those selections across all slots, including prefill and cache hits.
It ranks whole gate, up and down groups by recent and longer-term usage per byte
after a prompt chunk and every 16 decode steps. Dense weights get GPU space first.
The highest-ranked groups move to VRAM on their next use. When a saved profile
exists, startup loads up to 1 GiB of these groups immediately. Linux file-cache hints
favor the next tier in RAM. The OS can reclaim these pages under pressure.
Other experts and scattered Engram rows are read on demand from the mapped GGUF.

Chat, generation and serving save a per-model file named `deepseek-lookup-*.bin` in
`$XDG_STATE_HOME/rusting_strata` (normally `~/.local/state/rusting_strata`, or
`%LOCALAPPDATA%\rusting_strata` on Windows). The startup log prints its location.
The file contains aggregate scores and target tiers. It excludes text, tokens,
KV rows and device pointers. Short turns save on completion and long generations
checkpoint periodically. A restart adapts placement to the current GPU and RAM
budgets. An invalid profile starts fresh.

| Setting | Effect |
|---|---|
| `STRATA_DS_LUT_DIR=/path` | Store the per-model files in this directory. |
| `STRATA_DS_LUT_WARM_MIB=N` | Limit the initial GPU uploads from a restored profile. Set zero for demand-only uploads. |
| `STRATA_DS_LUT_PROFILE=0` | Learn in memory only. |
| `STRATA_DS_LUT_PROFILE=1` | Enable persistence for a benchmark too. By default benchmarks start fresh and do not update a serving profile. |
| `STRATA_DS_RAM_MIB=N` | Soft file-backed expert target, bounded by the RAM budget. Zero disables tier-specific RAM hints. |
| `STRATA_DS_LUT=0` | Disable the table. Explicit fixed-expert, LRU, LFU or no-eviction policies also bypass it. |

With one small GPU, at least 16 CPU threads and AVX-512 VNNI, the fused path
computes VRAM misses on the CPU when the model exceeds RAM and the GPU cache is
smaller than one decode step. Other configurations adapt the split to timings.
`STRATA_DS_CPU_SHARE` sets the CPU fraction of misses explicitly.

Use the same prompt, thread count, devices and KV format for comparisons.
Measure repeated runs separately from first-use performance.

```bash
rustingstrata bench --gpu --model "$M" --kv turbo4 --ctx 4096 --pp 128,512 \
    --tg 96 --reps 1 --threads 16 --prompt-file README.md --json-out deepseek.json
```

In the JSON, `results[].decode_traffic` counts GPU hits, fully resident host matrices,
partly or fully cold matrices and unmeasured misses across all repetitions. A cold
matrix can lack just one page. On Linux, `process_disk_bytes_per_token` measures
actual process reads, including readahead and n-gram lookups.

### Flash 1017

```bash
M=DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf
rustingstrata chat     --model $M [--think]
rustingstrata generate --model $M --prompt "The capital of France is" -n 64
rustingstrata serve    --model $M --addr 127.0.0.1:8080 [--api-key K]
```

- Pass the first shard. The others are found next to it.
- For images use the 1214 release and its [deepseek41v projector](VISION.md).
- `STRATA_WARMUP=0` skips the 512-token server warm-up. The first request will start with a cold expert cache.
- Use `--backend vulkan --device 0,1` for two AMD cards. CUDA uses all visible devices by default.
- Set `STRATA_DS_PROF=1` to see each card's weight usage, attention layer count and expert cache hits and uploads.
  Token embeddings and the Engram lookup table stay in the memory-mapped GGUF.
- Decoding is greedy.
- Prompt plus reply is limited by the model's trained context from the GGUF (1,048,576). `STRATA_DS_CTX` lowers it.
  It was checked against llama.cpp only up to a 1425-token prompt.
- Tool calls work in `serve`, but this path was not run against the model itself.
- The experts that miss VRAM are read from the GGUF, so decode speed moves with the page cache. See
  [BENCHMARKS.md](BENCHMARKS.md).

## GLM-5.3-Flash (UD-Q2_K_XL, 119 GB)

```bash
M=GLM-5.3-Flash-UD-Q2_K_XL-00001-of-00004.gguf
rustingstrata chat     --model $M
rustingstrata generate --model $M --prompt "The capital of France is" -n 64
rustingstrata serve    --model $M --addr 127.0.0.1:8080 [--api-key K]
```

- Pass the first shard.
- It needs a CUDA card. The weights take 90% of free VRAM, about 10 GB on a 12 GB card.
- Decoding is greedy.
- Prompt plus reply is limited by the model's trained context from the GGUF (1,048,576). `STRATA_GLM_CTX` lowers it.
  The KV cache grows with the text, so RAM is the real bound.
- Long prompts were checked against llama.cpp up to 3.6k tokens.
- Short prompts cost more per token. The experts are read from the SSD once per 512-token chunk.
- Tool calls work in `serve`. The NextN/MTP layer is unused.
- The reasoning text comes back in `content` before `</think>`.

Quality: fed llama.cpp's own 64 tokens per prompt, the GPU path picks the same top token on 188 of 192 steps.
Speed is in [BENCHMARKS.md](BENCHMARKS.md).

## Hy4-flash (IQ2_S/IQ2_XXS, 85 GB)

```bash
M=Hy4-flash-AD-IQ2_S-IQ2_XXS-00001-of-00002.gguf
rustingstrata chat     --model $M
rustingstrata generate --model $M --prompt "The capital of France is" -n 64
rustingstrata serve    --model $M --addr 127.0.0.1:8080 [--api-key K]
```

Pass the first shard.

| Flag or variable | What it does |
|---|---|
| `--backend vulkan`, `--backend cuda` | Picks the GPU backend. Default: CUDA with an NVIDIA card and driver, Vulkan otherwise (AMD, Intel) |
| `--device 0,1` | Spreads the expert cache over several cards |
| `--fixed-experts` | Sends every expert to the GPU. Slower here, but the same text on every run |
| `STRATA_DS_GPU=0` | Runs everything on the CPU |
| `STRATA_PRELOAD=0` | Turns off the background read of the files into the page cache |

The background read starts only when the files fit in RAM with 4 GiB to spare.

Limits:

- Decoding is greedy.
- Prompt plus reply is limited to `--ctx`. The default is the model's trained context, or 32768 when the file does
  not say.
- Without `--fixed-experts` the greedy text can differ from run to run at near-ties.
- The greedy text can leave llama.cpp's with this IQ2 quant. The first greedy token matches.
- Not measured: an AMD or Intel card (the Vulkan path was run on the RTX 3060 only), more than one card, and a
  machine whose RAM holds the whole model.

Speed on an RTX 3060 12 GB with 30 GB RAM and a Ryzen 5 7600X, `bench --pp 16,128,512 --tg 32 --reps 2`, warm page
cache:

| Backend | Prefill 16 / 128 / 512 tokens (tok/s) | Decode (tok/s) |
|---|---|---|
| CUDA | 3.0 / 8.7 / 18.1 | 4.3 / 5.1 / 4.5 |
| Vulkan (same card) | 1.3 / 8.5 / 13.5 | 2.0 / 3.6 / 3.7 |
| CPU only (`STRATA_DS_GPU=0`) | 2.5 / 3.0 / 4.1 | 2.4 / 2.2 / 1.7 |

- A 20,000-token prompt (`bench --prompt-file F --pp 20000 --tg 64 --reps 1`, one run each) prefilled at 11.6 tok/s on
  CUDA and 10.6 tok/s on Vulkan. The 64 tokens after it decoded at 3.3 and 1.9 tok/s.
- llama.cpp (CPU-only build of pull request #32517) decoded at 0.28 tok/s on the same machine, one run.

## Inkling 2 Mini (IQ4_NL, 17.6 GB)

```bash
M=Inkling-2-Mini-IQ4_NL.gguf
rustingstrata chat     --model $M
rustingstrata generate --model $M --prompt "The capital of France is" -n 64
rustingstrata serve    --model $M --addr 127.0.0.1:8080 [--api-key K]
```

Unsloth's quants from `unsloth/Inkling-2-Mini-GGUF` load too:

- The files in the `Mainline_Support` folder (`inkling2_loop`, NVFP4 experts).
- The files at the top of that repo (`inkling2`, the tensor layout of llama.cpp PR #32695).
- If a file is named `.gguf_file`, rename it to `.gguf` so the chat page lists it.

The backend and expert options are those of [Hy4-flash](#hy4-flash-iq2_siq2_xxs-85-gb): `--backend`,
`STRATA_DS_GPU=0` and `--fixed-experts`.

Limits:

- Prompt plus reply is limited to `--ctx`. The default is the model's trained context.
- Image input through `--mmproj` was not checked on the reference machine.
- Without `--fixed-experts` the greedy text can differ from run to run at near-ties.
- Not measured: an AMD or Intel card (the Vulkan path was run on the RTX 3060 only) and more than one card.

Quality: same top token as llama.cpp c622f62 at 24 of 24 steps on a short prompt. At most one of 48 differs on a
prompt of several hundred tokens, on CPU, CUDA and Vulkan. Speed is in [BENCHMARKS.md](BENCHMARKS.md).

## Test and tuning switches

| Name | What it does |
|---|---|
| `STRATA_NEMO_CHUNK` | Prompt chunk in tokens for NemoChonk Nano, default 1024 |
| `STRATA_DS_CHUNK` | Prompt chunk in tokens: default 1024 for Hy4-flash, Kolibri 1.1 and GigaChat 4, 512 for DeepSeek. Inkling 2: 2048 on one card, 512 on several |
| `STRATA_GLM_CHUNK` | Prompt chunk for GLM, default 512 |
| `STRATA_G4_CHUNK` | Prompt chunk for Gemma 4, default 256. 1 is token by token |
| `STRATA_G4_PROF` | `1` prints the prefill and decode times of Gemma 4 |
| `STRATA_DS_PROF` | `1` prints prefill timings |
| `STRATA_DS_CPU_SHARE` | Share of the missed experts that the CPU takes. 0 sends every expert to the GPU |
| `STRATA_FIXED_EXPERTS` | Same as `--fixed-experts` |
| `STRATA_DS_DEVICE` | `0` runs a decoded token of Inkling 2 on the host |
| `STRATA_DS_LFU`, `STRATA_DS_NOEVICT` | Expert cache policy. Nothing measurable changed on Hy4-flash |
| `STRATA_KOL_CPU_ATTN` | `1` keeps the attention of a Kolibri 1.1 prompt chunk on the CPU |
| `STRATA_GIGA_CPU_ATTN` | `1` runs the attention and the indexer of GigaChat 4 on the CPU |
| `STRATA_Q4K_X8` | `0` turns off the 8-row CPU kernels for Q4_K and Q6_K experts |
| `STRATA_NO_PAGEOUT` | `1` keeps uploaded experts in the page cache |
| `STRATA_BENCH_LAYER` | Layer of the ignored test `gemm_expert_throughput` in `tests/kernels.rs` |
| `STRATA_QWEN4_TOKENIZER`, `STRATA_HY4_MODEL`, `STRATA_INKLING2_MODEL` | Files for `tests/qwen4_tokenizer.rs`, `tests/hy4_forward.rs` and `tests/inkling2_forward.rs` |

## NemoChonk Nano 95B A7B Preview

Use the first shard of Unsloth UD-Q4_K_XL. Both shards must be in the same directory.
The text and vision path supports `check`, `generate`, `chat`, `score`, `bench` and `serve` (sampling, tool calls,
and Pixtral `--mmproj` image input on GPU and CPU). It targets the 40-layer Nano preview with Tekken Num3. The GGUF
has no MTP head: on CUDA, `--mtp N` drafts with the head of a `.basalt` pack in the same folder (or `--mtp-model PACK`).

```bash
export NEMO_MODEL="$HOME/LLM/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf"
rustingstrata check --model "$NEMO_MODEL"
rustingstrata chat --model "$NEMO_MODEL" --threads 16 --kv q8
rustingstrata bench --model "$NEMO_MODEL" --gpu --backend cuda --threads 16 --pin \
    --overlap on --kv q8 --pp 128,1024 --tg 64 --reps 3
```

`./run-nemochonk.sh` builds the release version and serves the model in `NEMO_MODEL` on the GPU with a Turbo4 KV cache,
a context of 200,000 tokens and `--pin`. Further arguments go to `serve`, and one given again replaces the launcher's:
`./run-nemochonk.sh --kv q8 --backend vulkan --addr 0.0.0.0:8080`. The KV cache grows with the prompt
and supports `f16`, `q8` and `turbo4`, including independent `--k` and `--v`. The
sparse index keeps its keys in FP32. Chat uses low reasoning effort with thinking
off and high with thinking on. The server also accepts `reasoning_effort=max`.

MXFP4 experts run on CPU with the host expert cache when the model exceeds available RAM.
`STRATA_HOST_CACHE_MIB` and `STRATA_READ_THREADS` control that cache. CUDA and Vulkan hold dense
projections within the device budget. When both projections of a dense or shared
feed-forward block reside on the first GPU, the soft-capped squared ReLU runs
there too. A recurrent layer with all its projections on the
first GPU keeps its state there. Set `STRATA_NEMO_GPU_DELTA=0` for the CPU
recurrence or `STRATA_DS_GPU=0` for CPU inference. With resident attention projections,
F16 and Q8 use GPU attention through the 2,048-token dense prefix. The host keeps
the cache for sparse attention and fallback. On CUDA, the 3-stream hyper-connection
state stays resident on GPU 0 across eligible layers (`STRATA_NEMO_GPU_PIPE=0` disables it),
and the VRAM that is left holds the most used experts (see below; `STRATA_NEMO_GPU_EXPS=0` disables it)
while streaming additional heavy prefill experts overlapped with CPU execution
(`--cpu-frac` / `STRATA_CPU_FRAC` / `STRATA_DS_CPU_SHARE` fixes the CPU share of missed experts,
tuned by `rustingstrata calibrate`, or `STRATA_NEMO_GPU_STREAM=CAP,MIN` overrides directly).

On AVX2 hosts with enough RAM, prefill groups tokens by expert to reuse the
packed MXFP4 weights. AVX-512 VNNI fuses the up projection, soft-capped squared ReLU,
unsigned activation quantization, and down projection in one pass over each weight matrix
for up to 128 tokens per job. Set `STRATA_NEMO_GROUPED=0` to compare against individual expert
products. Prompt chunks hold up to 2,048 tokens on CUDA, 512 on Vulkan and 64
when using the disk-backed expert cache without CUDA. For repeatable throughput measurements,
let the model warm up and keep other GPU workloads idle.

By default, CPU experts run concurrently with the mixer and shared feed-forward
network during prefill and decode. Use `--overlap off` to run the experts
after both finish. GPU offload and threading within each branch stay enabled.
The switch applies to CUDA, Vulkan and CPU-only runs. For example, launch with
`./run-nemochonk.sh --backend vulkan --kv q8 --overlap off`. The shared flag takes
precedence over the older `STRATA_NEMO_OVERLAP` setting.

For the checkpoint tests, set `STRATA_NEMO_MODEL` to the first shard and run
`cargo test --lib nemochonk::tests::checkpoint -- --ignored`. Compare CPU prefill
and decode with `STRATA_DS_GPU=0`. To check the first recurrent layer on Vulkan, run
`STRATA_DS_GPU=1 STRATA_DS_BACKEND=vulkan cargo test --lib checkpoint_first_recurrent_layer -- --ignored --nocapture`.

On CUDA the routed experts fill all VRAM that the other weights and the scratch leave free, whatever
`STRATA_DS_GPU_FRACTION` says. The server counts which experts are used, across all layers, and every 8 decoded tokens
swaps the least used ones in VRAM for more used ones. Before a prompt chunk or an image that needs the room it gives
VRAM back, and takes it again afterwards. `STRATA_NEMO_VRAM_RESERVE_MIB` (576) is what stays free, and
`STRATA_NEMO_GPU_EXPS=N` caps the experts at about N per layer. This holds for GGUF experts and for the EXL3 experts of
`.basalt` packs, which have a width each and run on the GPU straight from the trellis.

An expert in VRAM does not take RAM as well: its pages are freed once it is on the GPU, and it is copied back before it
leaves. `STRATA_NEMO_KEEP_RAM=1` keeps both copies, as `--mtp` does, whose verifier reads experts from RAM.

Experts that are not in VRAM run on the CPU or are copied to the GPU for the moment. Which is faster depends on the PCIe
link, the GPU and the CPU, so the server times both while it works and keeps the faster one: for prompts it tries CPU
shares of 0.62, 0.3 and 0, for decoding all or nothing. `--cpu-frac 0` always copies them, so the GPU runs every expert,
and `--cpu-frac 1` never does. Another value fixes the share for prompts only.

Hy4, Kolibri, GigaChat 4, Raon and Gemma 4 fill their weight budget with experts first come, first served. In decode, an
expert that keeps running on the CPU then takes the slots of one used less, at most one per layer and token.
`STRATA_DS_LUT=0` or `--fixed-experts` turns that off.

A model larger than RAM uses the same counts for its host cache: the most used experts are in VRAM, the next ones in
RAM and the rest on disk.

The server saves the counts using DeepSeek's routing profile format, so the next start loads the most used experts at
once. It warms frequently selected experts in the host cache while idle.
Set `STRATA_DS_LUT_PROFILE=0` to keep statistics in memory only, or
`STRATA_DS_LUT=0` to turn off ranking. The profile stores no prompt text or token IDs.
