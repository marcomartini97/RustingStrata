# Status, 2026-12-23

Where the work on `decked/refactor` stands, for whoever goes on with it, for example in a cloud environment without a GPU
or models. The branch has diverged from upstream on purpose: upstream fixes are ported by hand.

## Rules for changes
- General mechanisms go in the shared path (`src/engine/`, `src/experts/`, the backends). A model adds only its own
  operations.
- Settings are command line options (`src/options.rs`), not environment variables. Only tests read `STRATA_*`.
- Documentation is the README and `--help`.
- Say what was measured and what was only compiled.

## Shared parts
| File | What it does |
|---|---|
| `src/engine/mod.rs` | The `Model` and `Arch` interfaces: serve, chat, generate, bench, scoring |
| `src/engine/draft.rs` | Drafts: `Verify` (read and take back), `Head` (a model's MTP head), `Heads` (drafts from it), `Pace` (how many pay off), `Ngrams` |
| `src/engine/kv.rs` | Remembered text and saved states; `CardRows`, a copy of K/V rows in VRAM; `CardState`, a recurrent state in VRAM that a pass can be taken back from |
| `src/engine/rows.rs` | K/V rows in RAM as f16, q8 or turbo4 |
| `src/engine/slots.rs`, `split.rs` | `--parallel`, `--split` (`--device 0,0` makes one GPU act as two) |
| `src/experts/` | Expert cache by usage, CPU/GPU share (`tune.rs`), and `ahead.rs`: layers queued on the GPU without waiting for the CPU |
| `src/experts/ungated.rs`, `card.rs` | Experts of two matrices without a gate: the router, the CPU's kernels, which experts of a chunk go to the GPU, and running and copying those there |
| `src/cuda/draft_head.rs` | Picks a draft's token with a 2-bit copy of the output layer |

## Latest change: NemoChonk's general parts on the shared path
Its experts, their router and the CPU/GPU split, the K/V row formats, the recurrent state in VRAM and the fast draft head
moved to the files above. `src/nemochonk/` keeps what only this model has: its tensors and config, the Delta recurrence, the
three residual streams, the indexer and its sparse attention, the order of a layer on the CPU and the GPU, and the chat
template. No behaviour was meant to change, and no other model uses the moved parts yet.

### Checks
- On an RTX 2080 SUPER against the code before, with a 2613-token prompt at `--temp 0` (IQ3_XXS and EXL3): the same text with
  `--fixed-experts --gpu-picks off`. With the GPU's picks the old code already alternates between two texts, and the new
  code gives the same two. Speed with `--fixed-experts`, tok/s, two runs each: prompt 1055 and 1057 before, 1049 and 1058
  after; reply 47.3 and 47.0 before, 47.1 and 47.2 after.
- **Open:** `--fixed-experts --cpu-frac 0.5` (experts copied to the GPU) gave different texts in one run each. It was not
  repeated. `--gpu-picks off` would take the known variation out of it.
- Pass on that card: `nemochonk_dev`, `sequences`, the CUDA library tests, and with real models
  `checkpoint_gpu_picks_match_cpu_picks`, `checkpoint_drafts_go_back`, `checkpoint_experts_follow_the_routing`,
  `checkpoint_step_batch_matches_solo` and `checkpoint_reject_and_resume`.
- Without a GPU, old and new code were compared with small made-up models: CPU outputs and the calls to a stand-in for the GPU
  are the same.
- Not run: HIP, Vulkan, a live server, more than one GPU.

## Before that: MTP on the shared path
- `experts::ahead` queues up to 4 tokens at once, so checking drafts no longer stops the GPU at each layer.
- NemoChonk keeps the recurrent state after each token of a short pass, about 1 MB per Delta layer and draft. A wrong
  draft is now a copy, not a second pass.
- `Pace` times each draft length and uses the fastest, including none. `--fixed-experts` always uses the full length.
- Drafts now also run when the reply bans a token (a chat without tools). Before, only NemoChonk's own MTP code got
  around that rule. A model opts in with `Model::BANS`; `draft::run` applies `Sampler::ban`.
- GigaChat 4 uses the same code. **It was only compiled: there was no model to run it with.** It now also drafts when
  sampling, not only at temperature 0.

### Measured (RTX 2080 SUPER 8 GB, NemoChonk IQ3_XXS, `--kv q8 --dense-quant q4_k`, three 220-token replies)
| | tok/s |
|---|---|
| `--mtp 0` | 61.6, 63.2 |
| `--mtp 1` | 59.9, 60.5 |
| `--mtp 1 --fixed-experts` (always drafts) | 44.5, against 49.2 for `--mtp 0 --fixed-experts` |
| `--mtp 2 --fixed-experts` | 41.2 |

MTP still does not win on this card. A pass over 2 tokens takes about 21.5 ms (24.1 before), one over 1 token 13.9 ms.
About 16 of the 21.5 ms are experts that are not in VRAM and run on the CPU. A card that holds nearly all experts may
gain; that is not measured.

`--mtp 3` gave 53.3 tok/s when `Pace` tried every length. It now tries a longer one only if the last one paid off. **The
speed after that change was not measured.**

### Checks
Passed: library tests without a GPU (523), progress tests (3), program tests (92), `nemochonk_dev` on CUDA, and with the real model `checkpoint_reject_and_resume`
and `checkpoint_drafts_go_back`. `checkpoint_gpu_picks` passed before the last edits to the draft rules.
Not run after this change: `tests/kernels.rs`, `tests/sequences.rs`, Qwen4, a live server with sampling or parallel
requests, `--device 0,0`, HIP, Vulkan.

## Next
1. On a GPU with most experts in VRAM, compare `generate ... -n 300 --temp 0` with `--mtp 0` and `--mtp 1`.
2. Measure `--mtp 3`, and run what the list above says was not run.
3. Faster small Q4_K matrices: they are read at about 300 GB/s on the 2080, the large output layer at about 450.

Possible without a GPU: anything in `src/engine/` with its unit tests, and these.
- Inkling 2: `--parallel`, and the swapping expert pool with two cards.
- Muse Glimmer `.basalt` packs: the architecture name `museglimmer`, their attention layout and the STQ format.
- Other models on `experts::ahead`: their hidden state has to stay on the GPU first. This needs a GPU to verify.

## Known problems
- `tests/kernels.rs`: `qsa_chunk_kernels_match_per_row_kernels` and `qsa_selection_orders_tied_blocks` fail on CUDA, from
  before the refactor. `vulkan_type_matrix` fails too.
- Vulkan: Qwen4 split onto an integrated AMD GPU hits the driver's time limit with chunks above 2048 tokens; some 16-bit
  conversions round differently on NVIDIA; five tests need `--kv turbo*`, which Vulkan refuses.
- `checkpoint_prefill_matches_steps` fails when it uses the GPU (logits differ by up to 0.57), from before the move of
  NemoChonk's parts. Several ignored NemoChonk tests do not select a GPU, so they fail with "GPU unavailable" or pass without
  testing it.
- Tests that share the GPU can fail at random when run together: use `--test-threads 1`.
- The first run after a kernel change compiles the GPU code, which can take a minute. Ignore its speed.

## Build and test
```sh
cargo build --release --locked
# Without a GPU
cargo test --locked --lib -- --skip cuda --skip vulkan --skip progress_tests
cargo test --locked --lib -- progress_tests
cargo test --locked --bins
# With CUDA
STRATA_TEST_BACKENDS=cuda STRATA_TEST_GPU=cuda cargo test --locked --test nemochonk_dev --test sequences -- --test-threads 1
# With the models: the GGUF, and the .basalt pack that has the MTP head
STRATA_NEMO_GGUF=model.gguf STRATA_NEMO_MODEL=pack.basalt cargo test --locked --lib checkpoint_drafts_go_back -- --ignored --nocapture --test-threads 1
```
Test binaries are large with debug info: `CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0` makes them small.
