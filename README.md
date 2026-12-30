# Neutrino-2 Pascal (`sm_61`) — Standalone CUDA Engine for GTX 1060 6GB Mobile

A zero-dependency native **Windows & Linux** CUDA inference engine for **[Fermion Neutrino-2](https://huggingface.co/FermionResearch/Neutrino-2)** (26.4B MoE looped architecture), written from scratch in C++20 + CUDA Driver API and heavily optimized for **NVIDIA GeForce GTX 1060 6GB Mobile** (`GP106`, Pascal `sm_61`, 192 GB/s GDDR5, 6,144 MiB VRAM) — and forward-compatible with all newer NVIDIA GPUs (GTX 10-series through RTX 50-series) via embedded `compute_61` PTX.

> **Powered by Neutrino, Fermion Research.**  
> Engine source code is MIT-licensed ([LICENSE](LICENSE)). Neutrino-2 model weights and tokenizer are governed by the Fermion Community License 1.1 ([MODEL_LICENSE.md](MODEL_LICENSE.md), [NOTICE](NOTICE)).

---

**Pascal is the default build.** The packages below run on NVIDIA hardware. The same source also has optional [Blackwell CUDA](LOCAL_INFERENCE.md#rtx-5070-ti-on-windows) and [Linux Polaris HIP](#linux-on-amd-polaris-gfx803) builds. They use the same model, tokenizer, drafter and image encoder. Keep a separate checkpoint directory for each GPU.

## Download & Run (Zero Installs)

### Windows x64
1. Download **`neutrino2-pascal-gtx1060-win64.zip`** (~7.0 MiB) from the [latest GitHub Release](https://github.com/jan-bures/neutrino2-pascal/releases/latest).
2. Extract anywhere (e.g., `C:\Neutrino2\`).
3. Double-click **`Start-Neutrino2.bat`** (`Q8_0@16K`, ~4.84 GiB VRAM) or **`Start-Neutrino2-32K.bat`** (`Q4_0@32K`, ~4.81 GiB VRAM).
   - **No CUDA Toolkit**, **no Python**, and **no VC++ Redistributable** required (statically linked `/MT`; dynamically loads `nvcuda.dll` from your GeForce driver).

### Linux x64 (glibc >= 2.35 — Ubuntu 22.04+, Debian 12+, Fedora 36+, Arch, WSL2)
1. Download **`neutrino2-pascal-gtx1060-linux-x64.tar.gz`** (~7.4 MiB) from the [latest GitHub Release](https://github.com/jan-bures/neutrino2-pascal/releases/latest).
2. Extract and run:
   ```bash
   tar -xzf neutrino2-pascal-gtx1060-linux-x64.tar.gz
   cd Neutrino2-GTX1060-Linux
   ./start-neutrino2.sh
   ```
   - **No CUDA Toolkit**, **no Python**, and **no external `.so` deps** (only `libc.so.6` + `libm.so.6`; dynamically loads `libcuda.so.1` from your NVIDIA driver).

On first launch (both OSes), press **Enter** to auto-download `neutrino-2-mac.weights` (4.51 GiB, resumable) directly from HuggingFace into `models/`, then open **`http://127.0.0.1:8080/`** (Web Chat UI + OpenAI API at `/v1/chat/completions`).

### Included Launchers
- **`Start-Neutrino2.bat` / `start-neutrino2.sh`** — Web Chat UI + OpenAI API (`Q8_0` INT8 KV cache @ 16K context, **4,956 MiB VRAM**)
- **`Start-Neutrino2-32K.bat` / `start-neutrino2-32k.sh`** — Long-context mode (`Q4_0` per-32-group INT4 KV cache @ 32K context, **4,924 MiB VRAM**)
- **`Start-CLI.bat` / `start-cli.sh`** — Streaming terminal chat (`/think none|low|medium|high`, `/clear`, `/stats`, `/quit`)
- **`Benchmark-My-GPU.bat` / `benchmark-my-gpu.sh`** — Measures prefill, short/long-context decode speed, and VRAM on your GPU

---

## Key Pascal (`sm_61`) Optimizations

- **v1.2.0 Kernel Upgrades (~2x decode vs v1.1.0):** faster `__dp4a` INT8 Trellis MoE / LM-head, warp-shuffle register lookup tables, on-the-fly rel bias, fused MoE down+reduce+short-conv+residual, fused msg-gate prep/apply+RMSNorm, fused gate-up+SwiGLU, CUDA-graphed drafter steps and exact on-GPU sampling.
- **Strict 6 GB Mobile VRAM Budget:**
  - CPU-resident 4-tier embeddings (`121 MiB` system RAM, `0 MiB` VRAM)
  - GPU weights = `4,492.4 MiB` (`3,901 MiB` Trellis MoE + `441 MiB` NF4/NF5 attention + `150 MiB` 4-tier LM head)
  - Automatic pinned-host overflow (`cuMemHostAlloc` with `DEVICEMAP`) for cold MoE layers if free VRAM is tighter than usual
- **Long Contexts Beyond VRAM (`--kv-vram-ctx`):** the 8 global-attention passes keep as many positions in VRAM as fit, and later ones live in pinned RAM. A second CUDA stream copies them to the GPU while the sliding-window passes in between run. Results are bit-identical to a run with everything in VRAM, and contexts that fit are not slowed down.
- **Fixed Memory Use:** VRAM and pinned RAM are both taken at startup. Every kernel path runs once before the server reports ready, and the allocator refuses anything after that, so a long conversation cannot run out of memory halfway.
- **`Q4_0` at 4.25 bits per value:** the scale of each 32-value group is an 8-bit float instead of a 32-bit one. `--kv q8q4` keeps the 40 sliding-window passes at `Q8_0` and uses `Q4_0` only for the 8 global ones, which set the size of the cache.
- **Zero FP16 Arithmetic:** Pascal throttles FP16 ALU to 1/64 speed; FP16 is used strictly for storage via full-speed `cvt.f32.f16`.
- **0 Bytes Register Spills in the One-Token Decode Kernels:** Compiled with `ptxas -arch=sm_61 -O3 --maxrregcount=64`. Only 10 multi-token kernels spill, 4–24 bytes each. (Native `sm_61` CUBIN + `compute_61` PTX embedded directly inside `neutrino2.exe`.)
- **Every Rounding Is Written Out:** compiled with `--fmad=false`, so `a * b + c` rounds twice unless the source says `__fmaf_rn`. Otherwise the compiler could fuse it in the kernel for one token and not in the one for eight, and the same prompt would give different logits depending on how it was split.
- **Full-Speed Pascal `__dp4a` INT8 Trellis MoE & LM-Head:** Hadamard-rotated (`r51`) activations are quantized to `int8x4` once, then shared by all experts. The state hash is written for the 16-bit multiply and bit-field instructions Pascal has. A decoded word is rotated and negated by a single `prmt`, whose selector comes from a 64-entry shared-memory table.
- **Zero-Bank-Conflict `__shfl_sync` Register LUTs:** Eliminates constant-cache serialization for `NF3` / `NF4` / `NF5` weight dequantization (`2.9x–3.3x` faster attention & O-projections).
- **CUDA Graphs (`cuGraphLaunch`):** Device-side `d_pos` captures all 48 looped passes + 4-tier LM head + argmax into a single GPU submission, eliminating ~960 Windows WDDM kernel launches per token.
- **3:1 GQA-Shared Split-K FlashDecoding:** Reads each K/V head once across all 3 query heads (3× less KV bandwidth) and parallelizes sequence length 16× across SMs (**3.0× faster** at 2K+ context).
- **Batched prefill** runs prompts through all 48 passes in chunks. The logits are **bit-identical** to reading one token at a time. `--prefill-chunk` defaults to 512 on Pascal and 1,024 on Polaris and Blackwell. Pascal can use up to 1,024 while the buffers for K/V in RAM are idle.
  - *Dense projections:* on Pascal a 128-bit global load that every lane shares costs ~10 SM cycles per warp, an FMA ~0.3. Each thread therefore computes 2–4 rows for 7–13 tokens at once, from inputs staged in shared memory, so that each load feeds many FMAs.
  - *MoE:* the chunk's (token, expert) pairs are grouped by expert. Each trellis-coded row is decoded once for up to 32 tokens, and 2 or 4 rows share each load of a token's input.
  - *Attention (Q8/Q4 KV):* 16 consecutive positions x 3 query heads share each decoded key and value. Batches of 2–8 tokens read the cache once, too.
  - *Small batches (up to 8 tokens):* separate kernels cut the work into many small blocks, because the prefill shapes would leave most SMs idle. One token uses the decode kernels. All of them give bit-identical results.
  - The chunk buffers take 128 MiB for 512 tokens and 86 MiB for 256, because buffers that are never in use at the same time share memory, and the attention takes 128 tokens at a time. Under memory pressure Polaris tries smaller chunks one token at a time to keep weights and K/V in VRAM. The CUDA targets halve the chunk size.
- **Speculative Decoding (`--draft <file>`):** [Neutrino-2-Draft](https://huggingface.co/FermionResearch/Neutrino-2-Draft) proposes up to 7 tokens, the model checks them in one pass, and only tokens it would have produced itself are kept. Greedy output is identical to plain decoding. It takes about 200 MiB of VRAM. When the last 6 tokens already occurred in the conversation, what followed them there is proposed instead, without using the drafter: on a GTX 1060, returning an edited file runs at 90 tok/s and quoting a log at 85.
- **Experimental INT8 attention on Pascal and Polaris.** On a GTX 1060 Mobile, `--int8-passes 48` raised throughput for a new 2,049-token text prompt by 29%. Reply generation changed little on that GPU and can slow down on Polaris. Answers can change, so the default is 0. See the [measurements and checks](tests/int8.md).
- **Prompt Reuse (`src/n2_prefix_cache.h`):** a prompt that was read before is not read again. The logits are bit-identical to reading all of it.
  - *Rewinding* saves short-convolution state and attention rings at the end of the system messages and the last two prompts. With the drafter, each `Q8_0` checkpoint includes the 8,192-token draft ring and takes 126 MiB. A new chat, retry or edit resumes from the nearest matching checkpoint. Use `--checkpoints` to change how many the server keeps. Checkpoints from earlier drafter layouts are rebuilt when needed.
  - *On disk* (`--cache-dir <dir>`, off by default). The server saves system prompts, conversations before eviction and progress about every 25 seconds during long requests. Checkpoints that share a prefix can reuse the same K/V rows. Allow enough space for the rows and a replacement checkpoint. `--cache-size` covers the whole directory, including earlier slot layouts. The server evicts those first, then old conversations before system prompts. Files contain unencrypted tokens. See [cache ownership](tests/slots.md#one-server-per-cache-directory).
  - *One server per cache folder.* A second server using the same folder exits before loading the GPU on local filesystems that support locks. The operating system releases the lock when the server exits, even after a crash. Windows leaves an empty `.neutrino2.lock` file in the folder. Older builds and filesystems without locks still require separate folders.
  - *Model changes.* Saved chats now match the manifest and every tensor read from the model and optional drafter. The first run after updating rebuilds older checkpoints as needed. Moving a weights file alone does not invalidate a new checkpoint.
  - *File errors.* If the server cannot read a saved state, it keeps the file and any rows that might belong to it. They still count toward the cache limit. Restore access to the file named in the log before the next restart. If a completed reply cannot be renamed or removed even after a retry at shutdown, it can replay after restart.
  - *After an error or restart*, retry with the same prompt, sampling settings, seed, tools, schemas, stop strings, reasoning budget and token limit. The server replays any saved unfinished reply from the beginning, then continues it. Discard any partial stream from the first attempt. Each saved reply can be resumed once. If the client disconnected, a retry starts a fresh reply.
- **Pictures (`--vision <file>`):** Neutrino-2 was made from Inkling-2-Mini and still understands the output of that model's vision transformer, although it is released without one. `tools/fetch_vision.py` downloads the encoder (607 MiB) from [the original](https://huggingface.co/thinkingmachines/Inkling-2-Mini).
  - *Memory.* The encoder borrows the prompt buffers before reading text and copies one layer of weights at a time. The whole encoder never has to fit in VRAM. The operating system can reclaim cached pages of the weights file.
  - *Tokens:* a cell of 40 x 40 pixels is one token. Pictures above `--image-tokens` (default 1,024) are scaled down.
  - *Time on a GTX 1060:* 640 x 480 pixels (192 tokens) encode in 0.8 s, 972 tokens in 4.5 s. The tokens are then read like text.
  - *Prompt reuse.* Each request numbers its own picture tokens. The cache checks the picture fingerprints before reusing those rows, even when the token IDs match.
- **The CPU sleeps while the GPU works.** In a laptop both share a cooler. A CPU core that spins makes the GPU reach its temperature limit sooner, where the driver cuts the memory clock from 3.8 to 0.8 GHz.
- **Native zero-dependency C++20 ByteLevel BPE tokenizer** (same token IDs as HuggingFace `tokenizers`).

---

## Verification & Benchmarks

Run `neutrino2 --bench --bench-runs 3 --kv q8 --ctx 16384` for three rounds after one model load and warm-up. Plain `--bench` runs once. Prefill includes the cache reset and first greedy token. Decode times the next 64 steps after 128 prompt tokens and, for contexts of at least 2,200 tokens, 32 steps after 2,049 tokens (labeled `2K` and `pos 2048` for compatibility). Each repeat checks every greedy token against the first round outside the timers and exits with an error on a mismatch. Omit `--draft` for comparisons. It can affect prefill and memory use even though the benchmark always measures plain decode.

Add `--bench-text README.md` to benchmark real text with `tokenizer.json`. Before timing, the engine normalizes CRLF to LF, takes the first 126 and 2,047 text tokens after the two fixed start IDs, and prints a hash of each prompt’s IDs so you can match inputs across machines.

For exact chunk sizes and a comparison of all 200,058 logits, follow the [parity test](tests/parity.md). With the V4 drafter, [check the accepted rows](tests/parity.md#checking-draft-verification) and [compare draft policies](tests/draft/README.md).

The [quality test](tests/quality.md) measures how much probability the model gives each next token in a known text. Use the same input IDs and scoring range when comparing settings.

Verified on NVIDIA GeForce RTX 4070 Ti (`sm_89`, ~504 GB/s) under a strict `--vram-cap 5350` MiB cap against the official Fermion CUDA runtime oracle (`T=0`):

| Mode | Context | Peak VRAM | `T=0` Oracle Parity (`hello`, `capital`, `code`) | RTX 4070 Ti Decode | Est. GTX 1060 6GB (192 GB/s) |
|---|---:|---:|---|---:|---:|
| `FP16` | 4,096 | 5,006 MiB | **30 / 30 exact** | ~118-133 tok/s | ~45-50 tok/s |
| `Q8_0` (`__dp4a`, default) | 16,384 | 4,945 MiB | **30 / 30 exact** | **~155-158 tok/s** (pos 128)<br>**~152 tok/s** (pos 2048) | **~60 tok/s** (pos 128)<br>**~58 tok/s** (pos 2048) |
| `Q4_0` (per-32-group `__dp4a`) | 32,768 | 4,913 MiB | **30 / 30 exact** | **~137-142 tok/s** (pos 128)<br>**~135 tok/s** (pos 2048) | **~52-54 tok/s** (pos 128)<br>**~51.5 tok/s** (pos 2048) |

- **Batched prefill, measured on a real GTX 1060 6GB** (`sm_61`, driver 580, Linux, `--bench`):

| Mode | Prefill, 128 tok | Prefill, 2K tok | Token-by-token prefill (`--prefill-chunk 1`) | Decode (pos 128 / 2048) |
|---|---:|---:|---:|---:|
| `Q8_0@16K` | 327 tok/s | 359 tok/s | ~47 tok/s | 44.2 / 42.0 tok/s |
| `Q4_0@32K` | 326 tok/s | 350 tok/s | ~46 tok/s | 43.0 / 39.7 tok/s |

- **With the drafter** (`--draft`, temperature 0.6, sampling included; plain decoding runs at ~44 tok/s):

| Returning an edited file | Quoting a log | JSON | Code, math | Tool call | Chat |
|---:|---:|---:|---:|---:|---:|
| 99 tok/s | 94 tok/s | 71 tok/s | 59–60 tok/s | 53 tok/s | 48–60 tok/s |

- **64K context at `Q8_0` on the same card** (`--kv q8 --ctx 65536`, with the drafter): 5,677 MiB of VRAM holds the first 44,288 tokens, and 342 MiB of RAM the rest. A 41,771-token prompt took 193 s to read, and its reply decoded at 28.0 tok/s.

- **Prompt reuse on the same card** (`--cache-dir` on a SATA SSD, 12.2K tokens of system message and tools, 24 tokens of reply; measured before the faster kernels, which read 12.5K tokens in 39 s):

| Request | Without reuse | With reuse |
|---|---:|---:|
| New chat | 71 s | 1.3 s |
| Back to a 13.4K-token chat after another request | ~77 s (estimated) | 1.4 s |
| The same chat after a server restart | ~77 s (estimated) | 1.8 s |

### End-to-End Verification Checklist

| Check | Result |
|---|---|
| **`T=0` Parity vs Official Fermion CUDA Oracle** | **24 / 24 exact** on the longest oracle prompt for both `FP16@4K` and `Q8@16K` on v1.2.0; full **90 / 90 exact** (`hello`, `capital`, `code`, 30/30 each across `FP16`, `Q8`, `Q4`) verified on v1.0/v1.1 |
| **Pascal `sm_61` Register & Spill Audit** | **0 bytes register spills** in the one-token decode kernels (`<= 64` regs/thread); only 10 multi-token kernels spill, 4–24 bytes each |
| **C++ BPE Tokenizer vs HuggingFace `tokenizers`** | **437 / 437 texts with the same token IDs** (code, 15 languages, random mixes of vocabulary and scripts; `src/test_tokenizer.cpp`) |
| **Windows DLL Audit (`dumpbin /dependents`)** | **5 Windows OS DLLs only** (`WS2_32.dll`, `WINHTTP.dll`, `bcrypt.dll`, `SHELL32.dll`, `KERNEL32.dll`; loads `nvcuda.dll` dynamically) |
| **Linux Shared Lib Audit (`ldd`)** | **2 glibc libs only** (`libc.so.6`, `libm.so.6`; statically links `libstdc++`/`libgcc`; loads `libcuda.so.1` dynamically) |
| **Live `--prompt` & HTTP/SSE OpenAI Server E2E** | Passed on **Windows & Linux/WSL2** (`GET /`, `/health`, `/v1/models`, non-streaming JSON `17*23 -> 391`, multi-turn SSE `+9 -> 400` in `202–240 ms` TTFT via prefix KV reuse, built-in SHA-256 verified) |
| **Decode Speed (short / pos 128, Q8@16K)** | **157.6 tok/s** on RTX 4070 Ti (v1.2.0); **44.2 tok/s** measured on GTX 1060 6GB Mobile |
| **Decode Speed (long / pos 2048, Q8@16K)** | **152.4 tok/s** on RTX 4070 Ti (v1.2.0); **42.0 tok/s** measured on GTX 1060 6GB Mobile |
| **Prefill Speed (Q8@16K)** | **1,960-1,980 tok/s** (128 tok) / **2,160 tok/s** (2K tok) on RTX 4070 Ti (v1.2.0); **327 tok/s** (128 tok) / **359 tok/s** (2K tok) measured on GTX 1060 6GB Mobile |
| **Batched vs token-by-token prefill** | Logits **bit-identical** in `FP16`, `Q8`, `Q4`; 1,100-token prompt (past the 1,024-token window) in chunks of 256, 8 and 1 (`Q8`/`Q4` also 7, 5 and 3, with K/V rows in RAM), and 150 tokens in chunks of 1–9, 100 and 256 |

---

## Building from Source (Windows & Linux)

Start with the [build and run guide](LOCAL_INFERENCE.md) for a checked reply, benchmark and chat session on each GPU. The following commands build the default Pascal executable.

Requirements:
- **Windows:** Visual Studio 2022/2026 (MSVC x64) + Python 3.10+
- **Linux:** `g++` (C++20) + Python 3.10+
- CUDA 12.9 Python wheels (`nvidia-cuda-nvrtc-cu12==12.9.86`, `nvidia-cuda-nvcc-cu12==12.9.86`, `nvidia-cuda-runtime-cu12==12.9.79` — CUDA 12.9 is the last NVIDIA toolkit supporting `sm_61` Pascal code generation).

```powershell
# Windows:
python -m venv .venv
.\.venv\Scripts\pip install nvidia-cuda-nvrtc-cu12==12.9.86 nvidia-cuda-nvcc-cu12==12.9.86 nvidia-cuda-runtime-cu12==12.9.79
.\.venv\Scripts\python.exe tools\build.py --src src/main.cpp --out build/neutrino2.exe
```

```bash
# Linux:
python3 -m venv .venv-linux
./.venv-linux/bin/pip install nvidia-cuda-nvrtc-cu12==12.9.86 nvidia-cuda-nvcc-cu12==12.9.86 nvidia-cuda-runtime-cu12==12.9.79
./.venv-linux/bin/python tools/build.py --src src/main.cpp --out build/neutrino2
```

On Linux x86-64, add `--fast-embed` when rebuilding kernels to embed the same bytes through assembly. Compiling the generated file then takes about a second instead of about a minute. Later `--cpp-only` builds reuse the result. Builds of the same target in one checkout take turns. Different targets can build in parallel. After changing the embedding code, run `python3 -m unittest tests.test_embed_kernels`. After changing the build lock, run `python3 -m unittest tests.test_build_lock`.

### Linux on AMD Polaris (gfx803)

This source target is tuned for the 32-CU RX 580 2048SP on x86-64 Linux. It needs the kernel's `amdgpu` driver, access to `/dev/kfd` and the GPU's render node, Python 3.10+, a C++20 `g++`, Clang 21 and LLD 21.

The helper uses `curl`, `sha256sum` and `dpkg-deb` to verify and extract seven pinned AMD packages under `build/polaris/runtime`. It makes no system changes. These HIP 6.3.4 binaries require an Ubuntu 24.04-compatible host ABI (`GLIBC_2.38`, `GLIBCXX_3.4.32`) and the system NUMA, ELF, DRM and AMDGPU DRM libraries. On other distributions, check the host libraries or set `ROCM_PATH` to an existing compatible runtime and skip the fetch step.

```bash
tools/fetch_polaris.sh
python3 tools/build.py --target polaris
# Put neutrino-2-mac.weights and tokenizer.json in build/polaris/models/
build/polaris/neutrino2 --prompt 'What is 17 times 23?' --temp 0
```

Set `ROCM_PATH` to use an existing compatible installation and `HIP_CLANG` to select a different compiler. The executable embeds native gfx803 code and links the selected HIP runtime. Keep that runtime available. The default cache is Q8 with a 131,072-token context (65,536 for FP16). Startup reports the actual allocation and any offload. Pass `--draft FILE` and `--vision FILE` to load the optional models. Device arithmetic can round differently, so disk checkpoints are target-specific.

Polaris uses about 243 MiB of scratch for 1,024 prompt tokens or 128 MiB for 512. When VRAM is tight, automatic cache placement reduces the chunk toward 512 before moving long-range K/V to RAM. Use `--prefill-chunk 512` for smaller batches or more frequent cancellation checks.

For a comparable measurement across GPUs, use `--bench --ctx 16384 --kv q8 --prefill-chunk 512` without a drafter. To compare several batch widths against single-token logits, run the following from the project root.

```bash
python3 tools/build.py --target polaris --cpp-only --src src/test_parity.cpp --out build/polaris/test_parity
build/polaris/test_parity --weights build/polaris/models/neutrino-2-mac.weights \
  --kv q8 --compare --chunk 2,3,4,5,6,7,8,9,16,31,64,128,256
```

## OpenAI-Compatible API

Pascal serves one request at a time. The native Blackwell and Polaris builds also default to one slot. To serve multiple clients, use [`--slots 2` through `--slots 8`](tests/slots.md). Slots share model and drafter weights. Each has its own context, checkpoint budget and random state. All active contexts must fit in VRAM with at least 2 GiB left free. Use [the HTTP check](tests/slots_api.md) to test overlap and cancellation.

On Linux, slots using `--cache-dir` can reuse a [saved prefix from another slot](tests/slots.md#cross-slot-prompt-reuse) when that saves at least 1,024 additional prompt tokens. Each slot keeps its own live state and resumes only its own interrupted replies.

`POST /v1/chat/completions` follows the OpenAI Chat Completions format, streaming or not.

| Feature | Notes |
|---|---|
| Messages | `system`, `developer`, `user`, `assistant`, `tool`. Content may be a string or an array of parts. |
| Default identity | Set [`chat_template_kwargs.add_default_identity`](LOCAL_INFERENCE.md#omit-the-default-identity) to `false` to skip the automatic Neutrino-2 introduction for one request. Omission or `true` keeps the original template and usage fields. Non-booleans, including `null`, return 400. |
| Images | With `--vision`, in `user` and `tool` messages, as `image_url` parts with a base64 data URL (PNG, JPEG, WebP, or the first frame of a GIF). The server does not fetch addresses. Without `--vision`, images return 400. |
| Tool calling | `tools` use the model's native format. The model can only call tools that exist, and the arguments always follow the tool's JSON schema. `tool_choice` can be `auto`, `none`, `required` or a function. Replies carry `tool_calls` with JSON-string `arguments` and `finish_reason: "tool_calls"`, and stream as `delta.tool_calls`. `parallel_tool_calls: false` stops after the first call. |
| History replay | Assistant `reasoning_content` and `tool_calls`, and `tool` results (matched by `tool_call_id` or `name`), render in the format the model generates. Replaying a conversation unchanged therefore reuses the whole cache. `usage.prompt_tokens_details.cached_tokens` reports how much was reused. |
| Reasoning | `reasoning_effort` (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, or a number in 0–0.99), `reasoning: {"enabled", "effort"}`, and `chat_template_kwargs: {"enable_thinking", "reasoning_effort"}`. Thinking streams as `reasoning_content`. |
| [Reasoning budget](LOCAL_INFERENCE.md#limit-generated-reasoning) | Top-level `reasoning_budget_tokens` caps generated thinking tokens. Use `0` to skip thinking. Omission and `-1` leave thinking uncapped within the total reply limit. Nonnegative values add `usage.completion_tokens_details.reasoning_tokens`. |
| Structured output | With `response_format` `json_object` or `json_schema`, the answer is always one JSON document that follows the schema (unless `max_tokens` cuts it off). Thinking stays free. Checked: types, properties, `required`, items and their number, `enum`, `const`, `anyOf`, `allOf`, `$ref`. Not checked: limits on values, such as `pattern`, `format` and `minimum`. A schema that needs other keywords (`not`, `patternProperties`, ...) returns 400; for a tool, its arguments are then any JSON object. |
| Sampling | `temperature`, `top_p`, `top_k` (0 = no limit), `repetition_penalty` (for the last 64 tokens, default 1.05, 1 = off), `seed`, `max_tokens` / `max_completion_tokens` (default: the rest of the context), and `stop` (a string or a list). |
| Streaming | `stream_options.include_usage` adds a final usage chunk. Chunks never split a UTF-8 character. While a long prompt is read, an SSE comment every 10 s keeps the connection alive. |
| Not supported | `n` above 1 and `logprobs` return 400. Other parameters, such as `frequency_penalty` and `min_p`, are ignored. |
| Errors | OpenAI-shaped. A prompt longer than `--ctx` returns 400 with `code: "context_length_exceeded"`. |
| Disconnects | A request stops when its client leaves, also while its prompt is read or while it waits its turn. What was read stays cached, so a retry goes on from there. |
| Prompt reuse | New chats with the same system message, retries, edits and interleaved conversations reuse what they share (see *Prompt Reuse*). |
| Safety | Special tokens spelled out in messages or tool results are treated as text. Only pages served from this machine can read replies from a browser. |

`GET /v1/models` reports `context_length`. Run `tools/api_test.py http://127.0.0.1:8080` against a running server to check all of the above.

## Project Layout

- `src/n2_kernels.cu` — Pascal `sm_61` CUDA kernels (decode, batched prefill, small batches, K/V streaming, drafter)
- `src/n2_vision.cu`, `src/n2_vision.h` — the picture encoder; `src/image_input.h` — decoding, scaling and token IDs of pictures (tests: `src/test_image_input.cpp`); `src/third_party/` — [stb_image](https://github.com/nothings/stb) and [simplewebp](https://github.com/MikuAuahDark/simplewebp)
- `src/n2_launch.h` — launch dimensions shared by the engine and kernels
- `src/n2_engine.h` — 48-pass looped engine, CUDA Graph capture
- `src/sampler.h` — picks the next token on the CPU; `src/copy_draft.h` — drafts copied from the conversation; tests: `src/test_sampler.cpp`, `src/test_copy_draft.cpp`
- `src/n2_prefix_cache.h` manages checkpoints in RAM and saved conversations. `src/state_store.h` manages the files and `src/cache_lock.h` reserves the directory for one server. Run `src/test_state_store.cpp`, `src/test_state_store_faults.cpp`, `src/test_cache_lock.cpp` and `src/test_model_identity.cpp` on the CPU. The model identity test covers each loaded tensor. `src/test_prefix_cache.cpp` requires a GPU.
- `src/n2_draft.h` — Neutrino-2-Draft loader and draft steps
- `src/n2_kv_tail.h` — K/V rows beyond VRAM: pinned-RAM storage and streaming
- `src/fv51_weights.h` — `FV51MAC1` parser, CPU 4-tier embeddings, VRAM budget + pinned-host spillover
- `src/cuda_drv.h` and `src/hip_drv.h` — driver interfaces, memory limits and graph capture
- `src/bpe_tokenizer.h` — Zero-dependency C++20 ByteLevel BPE tokenizer; `src/unicode_classes.h` holds its character classes (written by `tools/unicode_classes.py`)
- `src/chat_format.h` — Neutrino-2 chat template (messages, tools, tool calls, reasoning effort), checked byte-for-byte against the official jinja template
- `src/json_guide.h` — follows a JSON document against a schema while it is written (tests: `src/test_json_guide.cpp`); `src/reply_rules.h` — which tokens tool calls and structured output allow next
- `src/tool_parser.h` — Splits generated output into answer text, thinking, and tool calls
- `src/json.h` — Strict JSON parser/serializer that keeps key order and prints like Python `json.dumps`
- `src/hf_downloader.h` — Resumable weight downloader (WinHTTP, or curl on Linux) and SHA-256 verifier
- `src/http_server.h` and `src/slot_queue.h` — HTTP/SSE server, embedded chat page and request scheduling
- `tests/hostqa` — Linux checks of server behavior with a simulated GPU
- `src/main.cpp` — CLI, interactive chat, benchmark, and server entrypoint
- `tools/chat_golden.py`, `src/test_chat_format.cpp` — template golden tests; `tools/tokenizer_golden.py`, `src/test_tokenizer.cpp` — tokenizer golden tests; `tools/api_test.py` — end-to-end server checks
- `src/test_parity.cpp` — oracle parity and stage profile; `--compare --chunk 256,64` checks that chunked prefill is bit-identical to token-by-token
- `src/test_quality.cpp` — [score fixed token IDs](tests/quality.md) one token at a time or from a chunked prompt
- `tools/build.py` — builds the Pascal cubin and PTX by default, with native Blackwell and Polaris targets available
- `launchers/` — Double-click Windows `.bat` launchers
