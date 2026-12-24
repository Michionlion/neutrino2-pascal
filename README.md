# Neutrino-2 Pascal (`sm_61`) — Standalone CUDA Engine for GTX 1060 6GB Mobile

A zero-dependency native Windows CUDA inference engine for **[Fermion Neutrino-2](https://huggingface.co/FermionResearch/Neutrino-2)** (26.4B MoE looped architecture), written from scratch in C++20 + CUDA Driver API and heavily optimized for **NVIDIA GeForce GTX 1060 6GB Mobile** (`GP106`, Pascal `sm_61`, 192 GB/s GDDR5, 6,144 MiB VRAM) — and forward-compatible with all newer NVIDIA GPUs (GTX 10-series through RTX 50-series) via embedded `compute_61` PTX.

> **Powered by Neutrino, Fermion Research.**  
> Engine source code is MIT-licensed ([LICENSE](LICENSE)). Neutrino-2 model weights and tokenizer are governed by the Fermion Community License 1.1 ([MODEL_LICENSE.md](MODEL_LICENSE.md), [NOTICE](NOTICE)).

---

## Download & Run (Zero Installs)

1. Download **`neutrino2-pascal-gtx1060-win64.zip`** (~4.5 MiB) from the [latest GitHub Release](https://github.com/jan-bures/neutrino2-pascal/releases/latest).
2. Extract anywhere (e.g., `C:\Neutrino2\`).
3. Double-click **`Start-Neutrino2.bat`**.
   - **No CUDA Toolkit**, **no Python**, and **no VC++ Redistributable** required (statically linked `/MT`; only links 5 standard Windows OS DLLs and dynamically loads `nvcuda.dll` from your GeForce driver).
   - On first launch, press **Enter** to auto-download `neutrino-2-mac.weights` (4.51 GiB, resumable) directly from HuggingFace into `models\`.
   - Opens the built-in dark-mode Web Chat UI at `http://127.0.0.1:8080/` and exposes an OpenAI-compatible API at `/v1/chat/completions`.

### Included Launchers
- **`Start-Neutrino2.bat`** — Web Chat UI + OpenAI API (`Q8_0` INT8 KV cache @ 16K context, **4,844 MiB VRAM**)
- **`Start-Neutrino2-32K.bat`** — Long-context mode (`Q4_0` per-32-group INT4 KV cache @ 32K context, **4,868 MiB VRAM**)
- **`Start-CLI.bat`** — Streaming terminal chat (`/think none|low|medium|high`, `/clear`, `/stats`, `/quit`)
- **`Benchmark-My-GPU.bat`** — Measures prefill, short/long-context decode speed, and VRAM on your GPU

---

## Key Pascal (`sm_61`) Optimizations

- **Strict 6 GB Mobile VRAM Budget:**
  - CPU-resident 4-tier embeddings (`121 MiB` system RAM, `0 MiB` VRAM)
  - GPU weights = `4,492.4 MiB` (`3,901 MiB` Trellis MoE + `441 MiB` NF4/NF5 attention + `150 MiB` 4-tier LM head)
  - Automatic pinned-host overflow (`cuMemHostAlloc` with `DEVICEMAP`) for cold MoE layers if free VRAM is tighter than usual
- **Zero FP16 Arithmetic:** Pascal throttles FP16 ALU to 1/64 speed; FP16 is used strictly for storage via full-speed `cvt.f32.f16`.
- **0 Bytes Register Spills Across All 25 `sm_61` Kernels:** Compiled with `ptxas -arch=sm_61 -O3 --maxrregcount=64` (`1.28 MiB` native CUBIN + `1.23 MiB` `compute_61` PTX embedded directly inside `neutrino2.exe`).
- **Full-Speed Pascal `__dp4a` INT8 Trellis MoE & LM-Head:** Hadamard-rotated (`r51`) activations are warp-quantized to `int8x4` in shared memory with exact carry-free bytewise sign negation (`__dp4a(rp ^ flip, xq)` + `__dp4a(add1, xq)`).
- **Zero-Bank-Conflict `__shfl_sync` Register LUTs:** Eliminates constant-cache serialization for `NF3` / `NF4` / `NF5` weight dequantization (`2.9x–3.3x` faster attention & O-projections).
- **CUDA Graphs (`cuGraphLaunch`):** Device-side `d_pos` captures all 48 looped passes + 4-tier LM head + argmax into a single GPU submission, eliminating ~960 Windows WDDM kernel launches per token.
- **3:1 GQA-Shared Split-K FlashDecoding:** Reads each K/V head once across all 3 query heads (3× less KV bandwidth) and parallelizes sequence length 16× across SMs (**3.0× faster** at 2K+ context).
- **Multi-Turn Prefix KV Cache Reuse** + native zero-dependency C++20 ByteLevel BPE tokenizer (exact token-ID parity with HuggingFace `tokenizers`).

---

## Verification & Benchmarks

Verified on NVIDIA GeForce RTX 4070 Ti (`sm_89`, ~504 GB/s) under a strict `--vram-cap 5350` MiB cap against the official Fermion CUDA runtime oracle (`T=0`):

| Mode | Context | Peak VRAM | `T=0` Oracle Parity (`hello`, `capital`, `code`) | RTX 4070 Ti Decode | Est. GTX 1060 6GB (192 GB/s) |
|---|---:|---:|---|---:|---:|
| `FP16` | 4,096 | 4,785 MiB | **30 / 30 exact** | ~118–133 tok/s | ~45–50 tok/s |
| `Q8_0` (`__dp4a`, default) | 16,384 | 4,844 MiB | **30 / 30 exact** | ~90–130 tok/s (pos 128)<br>73.5 tok/s (pos 2048) | ~34–49 tok/s (pos 128)<br>~28.0 tok/s (pos 2048) |
| `Q4_0` (per-32-group `__dp4a`) | 32,768 | 4,868 MiB | **30 / 30 exact** | ~80–120 tok/s (pos 128)<br>62.8 tok/s (pos 2048) | ~30–46 tok/s (pos 128)<br>~24.0 tok/s (pos 2048) |

- **Prefill (128 tok, Q8@16K):** `128.0 tok/s` on RTX 4070 Ti (~49 tok/s est. on GTX 1060 6GB)

### End-to-End Verification Checklist

| Check | Result |
|---|---|
| **`T=0` Parity vs Official Fermion CUDA Oracle** | **90 / 90 exact tokens** (`hello`, `capital`, `code` across `FP16@4K` 30/30, `Q8@16K` 30/30, `Q4@32K` 30/30) |
| **Pascal `sm_61` Register & Spill Audit** | **0 bytes register spills** across all 25 compiled `sm_61` kernels (`<= 64` regs/thread) |
| **C++ BPE Tokenizer vs HuggingFace `tokenizers`** | **5 / 5 exact token-ID match** (prose, CamelCase code, contractions, special tokens, chat template) |
| **DLL Dependency Audit (`dumpbin /dependents`)** | **5 Windows OS DLLs only** (`WS2_32.dll`, `WINHTTP.dll`, `bcrypt.dll`, `SHELL32.dll`, `KERNEL32.dll`; loads `nvcuda.dll` dynamically) |
| **Live `--prompt` & HTTP/SSE OpenAI Server E2E** | Passed (`GET /`, `/health`, `/v1/models`, non-streaming JSON `17*23 -> 391`, multi-turn SSE `+9 -> 400` with `240 ms` TTFT via prefix KV reuse) |
| **Decode Speed (short / pos 128, Q8@16K)** | **~90–130 tok/s** on RTX 4070 Ti (**~34–49 tok/s** est. on GTX 1060 6GB Mobile, up from ~17.8 tok/s baseline) |
| **Decode Speed (long / pos 2048, Q8@16K)** | **73.5 tok/s** on RTX 4070 Ti (**~28.0 tok/s** est. on GTX 1060 6GB Mobile, 3.0× over pre-Split-K) |
| **Prefill Speed (128 tok, Q8@16K)** | **128.0 tok/s** on RTX 4070 Ti (**~49 tok/s** est. on GTX 1060 6GB Mobile) |

---

## Building from Source (Windows)

Requirements: Visual Studio 2022/2026 (MSVC x64) + Python 3.10+ with `nvidia-cuda-nvrtc-cu12==12.9.86`, `nvidia-cuda-nvcc-cu12==12.9.86`, and `nvidia-cuda-runtime-cu12` (CUDA 12.9 is the last NVIDIA toolkit supporting `sm_61` Pascal code generation).

```powershell
python -m venv .venv
.\.venv\Scripts\pip install nvidia-cuda-nvrtc-cu12==12.9.86 nvidia-cuda-nvcc-cu12==12.9.86 nvidia-cuda-runtime-cu12==12.9.79
.\.venv\Scripts\python.exe tools\build.py --src src/main.cpp --out build/neutrino2.exe
```

## Project Layout

- `src/n2_kernels.cu` — 25 Pascal `sm_61` CUDA kernels
- `src/n2_engine.h` — 48-pass looped engine, CUDA Graph capture, prefix KV reuse
- `src/fv51_weights.h` — `FV51MAC1` parser, CPU 4-tier embeddings, VRAM budget + pinned-host spillover
- `src/cuda_drv.h` — Dynamic `nvcuda.dll` Driver API loader & VRAM cap allocator
- `src/bpe_tokenizer.h` — Zero-dependency C++20 ByteLevel BPE tokenizer + Neutrino-2 chat template
- `src/hf_downloader.h` — Native WinHTTP resumable weight downloader + BCrypt SHA-256 verifier
- `src/http_server.h` — Native WinSock2 HTTP/SSE OpenAI API server + embedded Web Chat UI
- `src/main.cpp` — CLI, interactive chat, benchmark, and server entrypoint
- `tools/build.py` — NVRTC + `ptxas -arch=sm_61` register/spill audit + static `/MT` MSVC build script
- `launchers/` — Double-click Windows `.bat` launchers
