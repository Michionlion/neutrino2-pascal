# Build and run Neutrino-2 from source

This guide takes you from a source checkout to a checked reply, a repeatable benchmark and a local chat server. Pick the row for your GPU, then run every command from the top folder of the repository.

| GPU | System | Build target | Program | Model folder |
| --- | --- | --- | --- | --- |
| [GTX 1060 Mobile, 6 GiB](#gtx-1060-mobile-on-linux) | Linux | `pascal` | `build/neutrino2` | `build/models` |
| [RX 580 2048SP, 8 GiB](#rx-580-2048sp-on-linux) | Linux | `polaris` | `build/polaris/neutrino2` | `build/polaris/models` |
| [RTX 3060 Laptop, 6 GiB](#rtx-3060-laptop-on-windows) | Windows | `ampere` | `build\ampere\neutrino2.exe` | `build\ampere\models` |
| [RTX 5070 Ti, 16 GiB](#rtx-5070-ti-on-windows) | Windows | `blackwell` | `build\blackwell\neutrino2.exe` | `build\blackwell\models` |

## Model files

| File | When you need it |
| --- | --- |
| `neutrino-2-mac.weights` | Always |
| `tokenizer.json` for Neutrino-2 | For replies, the server and the text benchmark |
| `neutrino-2-draft-mac-v4.weights` | Optional, for [faster replies](#optional-drafter) |

Put the files in the model folder for your GPU. The program finds the weights and tokenizer there. To use copies stored elsewhere, add `--weights PATH --tokenizer PATH` to any command below. Storing them outside `build` also keeps them safe if you delete that folder for a clean build.

If the program asks to download the weights, it did not find your copy. Press Ctrl+C and check the path. The files are covered by the [model license](MODEL_LICENSE.md).

## GTX 1060 Mobile on Linux

You need the NVIDIA driver, Python 3.10 or newer, a C++20 `g++` and the CUDA 12.9 compiler packages. Follow the Linux steps in [Building from Source](README.md#building-from-source-windows--linux) once to put those packages in `.venv-linux`. CUDA 12.9 is the last version that can build for this GPU.

```bash
python3 tools/build.py --target pascal
mkdir -p build/models
```

Add the model files, then run these one at a time.

```bash
# Check one reply
build/neutrino2 --prompt 'What is 17 times 23?' --temp 0 --kv q8 --ctx 16384

# Benchmark
build/neutrino2 --bench --bench-runs 3 --kv q8 --ctx 16384

# Chat server
build/neutrino2 --serve --kv q8 --ctx 16384
```

## RX 580 2048SP on Linux

You need the `amdgpu` driver, access to `/dev/kfd` and the GPU's render node, Python 3.10 or newer, a C++20 `g++`, Clang 21 and LLD 21. The first command downloads AMD's runtime into `build/polaris`. Check the [supported systems](README.md#linux-on-amd-polaris-gfx803) before running it. If you already have a compatible runtime, set `ROCM_PATH` to its folder and skip that command.

```bash
tools/fetch_polaris.sh
python3 tools/build.py --target polaris
mkdir -p build/polaris/models
```

Add the model files, then run these one at a time.

```bash
# Check one reply
build/polaris/neutrino2 --prompt 'What is 17 times 23?' --temp 0 --kv q8 --ctx 16384

# Benchmark
build/polaris/neutrino2 --bench --bench-runs 3 --kv q8 --ctx 16384

# Chat server
build/polaris/neutrino2 --serve --kv q8 --ctx 16384
```

## RTX 3060 Laptop on Windows

The `ampere` target compiles the Blackwell kernels for `sm_86`, so they use the tensor cores of RTX 30 cards. It needs the same tools as the [RTX 5070 Ti](#rtx-5070-ti-on-windows). By default the context and prompt chunks are as small as on Pascal, to fit 6 GiB.

```powershell
python tools\build.py --target ampere
New-Item -ItemType Directory -Force build\ampere\models
```

Add the model files, then start the server:

```powershell
.\build\ampere\neutrino2.exe --serve --kv q4 --ctx 32768
```

## RTX 5070 Ti on Windows

You need the NVIDIA driver, Python 3.10 or newer, CUDA Toolkit 12.9 or newer, and the x64 C++ tools from Visual Studio. The build script looks in the default install folders of Visual Studio 2022 Community, 2022 Build Tools and 2026 Community.

Open PowerShell and run `$env:CUDA_PATH`. It should print the toolkit folder. If it prints nothing, open a new window after installing the toolkit, or use the Windows `.venv` steps in [Building from Source](README.md#building-from-source-windows--linux).

```powershell
python tools\build.py --target blackwell
New-Item -ItemType Directory -Force build\blackwell\models
```

Add the model files, then run these one at a time.

```powershell
# Check one reply
.\build\blackwell\neutrino2.exe --prompt "What is 17 times 23?" --temp 0 --kv q8 --ctx 16384

# Benchmark
.\build\blackwell\neutrino2.exe --bench --bench-runs 3 --kv q8 --ctx 16384

# Chat server
.\build\blackwell\neutrino2.exe --serve --kv q8 --ctx 16384
```

On Blackwell the server can use available VRAM for checkpoints after loading the model. Pass `--host-checkpoints` to keep them in system RAM. To check a system prompt ending inside the first chunk, build `src/test_prompt_snapshot.cpp` with `--target blackwell` and run the resulting executable with `WEIGHTS q8 [DRAFTER]`.

## Read the results

The reply should give **391**. Near the top of the output, the `[gpu]` line names your GPU and shows its free memory. `spilled_moe_layers=0` means no model layers had to move to system RAM.

Keep `--ctx 16384` when comparing machines. The RX 580 and RTX 5070 Ti builds otherwise reserve room for 131,072 tokens.

### Synthetic benchmark

The benchmark command above uses two artificial prompts of 128 and 2,049 tokens. Both repeat a single token after a two-token start.

- **Prefill** is the time to read the prompt and choose the first new token.
- **Decode** covers the next 64 tokens after the short prompt and the next 32 after the long one.
- The labels `2K tok` and `pos 2048` both refer to the 2,049-token prompt.

Look for `Decode via graph : 64/64 short, 32/32 long`. Each run must choose the same tokens as the first, or the program stops with an error. Before you start, stop your own test processes. If someone else is using the GPU, wait until they finish. Keep the full output.

### Text benchmark

This times real text at the same two lengths. The following README revision reproduces the prompt hashes below. Create it once from a checkout with full Git history. On Windows, type `python` in place of `python3`.

```bash
python3 -c "import subprocess; data = subprocess.check_output(['git', 'show', '6471ca3435429b75b6c1d5514e67165eec1f6555:README.md']); open('build/benchmark-public.txt', 'xb').write(data)"
```

The command keeps the original bytes on every system. If it reports `FileExistsError`, the file is already there and stays unchanged. Add `--bench-text build/benchmark-public.txt` to the benchmark command for your GPU. For example, on the GTX 1060:

```bash
build/neutrino2 --bench --bench-runs 3 --kv q8 --ctx 16384 --bench-text build/benchmark-public.txt
```

Check the ID hashes printed at the start.

| Prompt | Expected hash |
| --- | --- |
| 128 tokens | `ae3419dc1fb5359b` |
| 2,049 tokens | `5faf5719f5af1297` |

Without full Git history, pass any local text file with at least 2,047 tokens, such as `--bench-text README.md`. Compare two machines only if both of their hashes match. Record text results separately from synthetic ones.

## Use the server

Wait for `Server Ready!`. On a desktop, the chat page opens at `http://127.0.0.1:8080/`. The server accepts connections only from the same computer. Add `--no-browser` to keep the page closed or `--port 18080` to use another port. Each server loads its own copy of the model, so check that the GPU is free before you start one.

From a second terminal, check the server with `curl http://127.0.0.1:8080/health`. In PowerShell, use `curl.exe`. The [API reference](README.md#openai-compatible-api) covers chat requests.

### Omit the default identity

To skip the automatic Neutrino-2 introduction for one chat completion, include `"chat_template_kwargs": {"add_default_identity": false}`. This keeps your system and developer text, tool declarations and thinking controls intact. It also works with no system message or an empty `messages` array. Omit the option or use `true` for the original behavior. Other values, including `null`, return HTTP 400.

If the opt-out is required, accept the reply only when `usage.prompt_tokens_details.default_identity_added` is the JSON boolean `false`. Older servers can ignore the request option. For streaming, set `"stream_options": {"include_usage": true}` and check the final usage chunk before accepting the reply. Only successful opt-outs include the field.

### Limit generated reasoning

Set `reasoning_budget_tokens` at the top level of a chat request. This example allows up to 64 thinking tokens within 256 generated tokens.

```json
{
  "messages": [{"role": "user", "content": "What is 17 times 23?"}],
  "reasoning_budget_tokens": 64,
  "max_tokens": 256
}
```

- Omit the field or use `-1` to keep the usual reasoning behavior. Use `0` to skip thinking.
- A positive limit applies to newly generated thinking across the whole reply. The model can finish thinking earlier. The limit never turns thinking back on when you have disabled it.
- At the limit, Neutrino closes the thinking message and continues with an answer or tool call. The total cap (`max_completion_tokens` or `max_tokens`) includes the message markers. A small total cap can still cut off an answer.
- Use a JSON integer from `-1` through `2147483647`. Strings, decimal or exponent forms, booleans, `null` and out-of-range values return HTTP 400. `thinking_budget_tokens` is an alias. If both are present, `reasoning_budget_tokens` wins.

For a positive budget, the server reserves a quarter of the available reply for the answer, with a minimum of 512 tokens and a ceiling of half the reply. It also makes room for five message markers. For example, a 16-token reply can use up to three thinking tokens and still have eight tokens for the answer. If even one thinking token cannot fit, the server skips thinking.

With a nonnegative limit, read `usage.completion_tokens_details.reasoning_tokens` for the number of generated thinking tokens. This count excludes message markers and prior turns. For streaming, set `"stream_options": {"include_usage": true}` and read the final usage chunk. To resume an interrupted reply, keep the budget and other generation settings the same.

### Stop safely

Press Ctrl+C once in the server's terminal and wait for the command prompt to return. This cuts off any reply in progress.

- **One session, no `--cache-dir`:** the server exits at once and saves nothing.
- **One session with `--cache-dir`:** it gives active work up to 8 seconds to stop, then tries to save the conversation.
- **Several slots:** it waits for active work to stop, tries to save each slot if `--cache-dir` is set, then prints `[server] All slots drained.`

Saving is best effort. The server skips a finished conversation with fewer than about 1,024 unsaved tokens, and a save can fail if the disk or the `--cache-size` limit is full. A `[cache] saved` line confirms each save.

A second Ctrl+C forces an exit and can lose the save. On Linux, `SIGTERM` stops the server the same way as Ctrl+C. On Windows with `--cache-dir`, closing the window also starts a save, but Windows may end the program before it finishes. Use Ctrl+C there and wait.

## Optional drafter

The drafter suggests tokens for the main model to check, which can speed up replies. It takes about 200 MiB of extra GPU memory. Add it to a prompt or server command, using the model folder for your GPU.

```bash
build/neutrino2 --serve --kv q8 --ctx 16384 --draft build/models/neutrino-2-draft-mac-v4.weights
```

Leave it out of benchmarks. `--bench` always measures plain decoding, and a loaded drafter still uses memory.

## Several requests at once

The RX 580 and RTX 5070 Ti builds can serve several requests through separate slots. The GTX 1060 build has one session. Stay with one slot if you are the only user.

Start a test server on its own port, then run the check from a second terminal. `--ctx` applies to each slot.

RX 580:

```bash
build/polaris/neutrino2 --serve --no-browser --port 18080 --kv q8 --ctx 8192 --slots 2

# In a second terminal
python3 tools/slots_api_test.py --port 18080 --slots 2 --ctx 8192
```

RTX 5070 Ti:

```powershell
.\build\blackwell\neutrino2.exe --serve --no-browser --port 18080 --kv q8 --ctx 16384 --slots 2

# In a second terminal
python tools\slots_api_test.py --port 18080 --slots 2 --ctx 16384
```

All slots must fit in GPU memory with 2 GiB left free, or the server refuses to start. See [server sizing](tests/slots.md#sizing-and-reuse) for more slots and [reading the check](tests/slots_api.md#reading-the-result) for its output.

## Keep tests separate

The server reuses text it has already read, so a repeated prompt can start much faster. `cached_tokens` in the API usage data shows how much was reused. For a fresh start, restart the server without `--cache-dir`. Add `--checkpoints 0` when timing unrelated prompts. `--bench` always reads its prompts in full.

To reuse conversations after a restart, add `--cache-dir` with a new folder for each server and each experiment, such as `--cache-dir build/cache-test1`. These files contain **unencrypted conversations**, so choose a private location. On Linux, a cache folder created by the server is open only to your account. On Windows, it inherits the permissions of its parent folder. Stop the server before deleting its folder. See [cache ownership](tests/slots.md#one-server-per-cache-directory) for details.

## If memory is low

Try these in order and check the startup output after each change.

1. Stop your own test processes. If someone else is using the GPU, wait until they finish.
2. Remove `--draft` and use one slot.
3. Lower the context with `--ctx 8192`.
4. Use `--kv q4` for a smaller, less precise conversation cache.
5. Add `--prefill-chunk 256` to shrink the working buffers. Long prompts may take longer to read.

To leave room for other programs, set a limit in MiB with `--vram-cap`. The driver needs some memory beyond that limit. If system RAM is short, lower `--checkpoints` from its default of 3.

With one session, the program can also shrink its buffers or move data to system RAM by itself. It reports this with `Prefill chunk ... -> ...`, `Long-range K/V` or a `spilled_moe_layers` value above 0. Expect slower results. Label benchmarks with any of these messages or changed settings separately.

## Deeper checks

- [Compare output scores between builds or GPUs](tests/parity.md)
- [Measure prediction quality on fixed text](tests/quality.md)
- [Check V4 checkpoints and draft policies](tests/draft/README.md)
- [Evaluate opt-in INT8 on Pascal](tests/int8.md)
- [Test server shutdown and restart](tests/slots.md#shutdown-and-restart-regression)
- [Check independent draft state in two slots](tests/draft_slots.md)
