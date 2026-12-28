# Native Blackwell and Polaris servers

For Blackwell, build with a C++20 compiler, Python and CUDA Toolkit 12.9 or newer. On Windows use x64 Visual Studio Build Tools. Set `WEIGHTS` and `TOKENIZER` to the local Neutrino-2 MAC weights and tokenizer JSON. These PowerShell commands build and run an isolated loopback server.

```powershell
python tools/build.py --target blackwell --out build/neutrino2_blackwell.exe
.\build\neutrino2_blackwell.exe --serve --no-browser --port 18080 --weights "$env:WEIGHTS" --tokenizer "$env:TOKENIZER" --kv q8 --ctx 16384 --slots 4
```

For the 8 GiB Radeon RX 580 2048SP, follow the [Polaris setup](../README.md#linux-on-amd-polaris-gfx803) and set `WEIGHTS` and `TOKENIZER` as above.

```sh
python3 tools/build.py --target polaris
build/polaris/neutrino2 --serve --no-browser --port 18080 --weights "$WEIGHTS" --tokenizer "$TOKENIZER" --kv q8 --slots 2
```

Use one slot (the default) to minimize latency for one user. Try four on a 16 GiB RTX 5070 Ti when several clients send requests at once. The server accepts 1 through 8 slots. Each has its own GPU stream, captured graphs, context, sampling state, image inputs and checkpoints. All share the target weights, the CPU embedding table and, with `--draft`, the drafter weights (129 MiB). A new request takes the next free slot as soon as another finishes. The queue serves waiting requests in order and chooses the best reusable prefix among idle slots. It never holds a request for a particular busy slot. The GPU can overlap work across streams. By default each kernel processes one request. On Blackwell you can also [group ready decode tokens](#continuous-batched-decode-on-blackwell).

`GET /health` reports `slots`, `busy_slots`, `queued_requests`, `max_seq` and the model's explicit `vram_used_mib`. The driver, desktop and graphs consume additional memory. Ctrl+C stops admission and drains the multi-slot server. A client that disconnects gives up its place or stops its own generation. With disk caching, retry an interrupted request with unchanged parameters to resume it. Among idle slots, a saved reply matching the prompt, seed and generation options takes priority over an ordinary prefix. If its slot is busy, the request can run from scratch in another free slot.

## Continuous batched decode on Blackwell

Add `--batch-decode` to a server with two to eight resident slots to try this experimental path. It shares the dense and expert projections for clients ready to advance. Each request keeps its own token position, attention rows, convolution history, output constraints and random number generator. An active slot can finish, cancel or refill while others continue. Prompt processing stays on the individual slot streams. Omit `--draft` and `--kv-vram-ctx` when batching.

```powershell
.\build\neutrino2_blackwell.exe --serve --no-browser --port 18080 --weights "$env:WEIGHTS" --tokenizer "$env:TOKENIZER" --kv q8 --ctx 16384 --slots 4 --batch-decode
```

The planner reserves 16 MiB once for the shared workspace. The server captures the available widths during startup. The health response includes `batch_decode` and `decode_steps_by_width`. The first counter counts single steps and the second counts steps advancing two clients, continuing up to width eight. A failed grouped step fails the affected requests and disables grouping. Check `batch_failed` before interpreting measurements.

The collection window is 350 microseconds. Scheduling delays may extend it. A lone request takes the usual independent path. A peer that misses a window is left out of future waits until it submits again. The shared CUDA stream requests priority over new prompt work in the same context when supported. This can smooth a running stream while extending the new prompt's time to first token. A long prompt can still delay a running stream. A smaller `--prefill-chunk` may shorten these gaps at the cost of more time to the first token of that prompt.

To check the scheduler and the planner without loading weights, run the following from a Visual Studio x64 developer shell after building the Blackwell server.

```powershell
cl.exe /nologo /std:c++20 /EHsc /O2 /W4 /WX src/test_decode_queue.cpp /Fo:build/test_decode_queue.obj /Fe:build/test_decode_queue.exe
.\build\test_decode_queue.exe
python tools/build.py --target blackwell --cpp-only --src src/test_decode_batch.cpp --out build/test_decode_batch.exe
.\build\test_decode_batch.exe --self-test
```

On an idle GPU run the checks one at a time. The last two arguments select graph replay and the number of extra timed steps. Use zero steps for correctness. A positive count reports aggregate decode throughput after equal 128-token prompts. It excludes client I/O, scheduling and prompt processing.

```powershell
foreach ($mode in 'q8','q4','q8q4','fp16') {
    .\build\test_decode_batch.exe "$env:WEIGHTS" $mode 1 0
}
.\build\test_decode_batch.exe "$env:WEIGHTS" q8 0 0
.\build\test_decode_batch.exe "$env:WEIGHTS" q8 1 96
```

The test rotates unequal prompts through widths one to eight, replaces a client during the run, checks 87 full logits vectors and checks the IDs and positions. Before each client retires it compares all live K/V rows, scales and short convolution histories in all 48 passes with an independent replay, including wrapped sliding rings.

## Sizing and reuse

- `--ctx` is per slot. Blackwell defaults to 131,072 tokens for one or two, 65,536 for three or four and 32,768 for five through eight. The prefill chunk defaults to 1,024. Explicitly choose a smaller context for larger caches, drafting or a shared GPU.
- With multiple slots, Polaris defaults to 8,192 tokens for Q8, 16,384 for Q4 or Q8Q4, and 4,096 for FP16. With one slot it defaults to 131,072 tokens, or 65,536 for FP16. The prefill chunk starts at 512. Under memory pressure the engine shrinks it, which can reduce prompt throughput and picture resolution. The startup log reports both the selected chunk and picture limit. Drafting needs a chunk of at least eight.
- Multiple slots require resident weights and K/V. The server reserves at least 2 GiB for other use, checks free memory after warmup, and refuses a configuration that cannot fit. Reduce `--ctx` or `--slots` if necessary. Only the single-slot path supports K/V offload. `--vram-cap` limits explicit allocations across slots.
- `--checkpoints` defaults to three per slot. Polaris keeps snapshots in system RAM. Blackwell uses spare VRAM for all slots' snapshots when they fit and falls back to system RAM. Use `--host-checkpoints` to force RAM on Blackwell. Use `--checkpoints 0` without a disk cache for unrelated cold prompts. This disables rewinding, while an exact continuation of the live conversation can still reuse it.
- Disk caching is off by default. Use one private `--cache-dir` per server. Files contain unencrypted tokens. Host and VRAM snapshots use the same format. Keep the layout and slot count fixed when testing restoration of saved replies.
- `--cache-size` limits the combined size of saved states, their K/V rows and temporary saves across all layouts. One slot uses the cache root. Multiple slots use `slot-0`, `slot-1` and so on, with equal shares. Changing from two slots to four halves what each of the first two may keep. The server evicts files from inactive layouts first when it needs the space.
- Files outside the cache naming scheme, links and unrelated directories stay out of this budget. Files that the server cannot remove still count. If a state is unreadable at startup or comes from a newer format, the server also keeps and counts its possible K/V rows. The server can save only what fits in the remaining space.
- One state that stays unreadable can cost more space with each restart. The server cannot tell which rows it needs, so it keeps every `.n2rows` file present at startup, even after evicting the readable state that used it. File times are not reliable evidence. The startup log names the `.n2state` file and the reason. Make it readable, or delete that file if you can do without it, but leave the `.n2rows` files alone. The server then frees the unneeded rows before its next save, or in an earlier layout's directory when it needs the space.
- If a cache directory cannot be listed, nothing in it is cleaned up until a later attempt succeeds. If the file of a complete reply can be neither renamed nor deleted, the server tries again before each save and at shutdown. A reply file that is still held at that point can be replayed after a restart.

## Shutdown and restart regression

Run on an idle GPU with two resident Q8 slots. This test starts three private loopback servers in succession, uses a temporary cache and signals only its own child. The first records reference replies and two long conversations, then stops while clients stall in a header and a request body. The second stops with two active streams for the same prompt with different seeds, another queued and both stalled sockets open. The third retries the seeds in reverse order, checks full prompt reuse, file retirement, text and usage, then restores both completed long prompts. The first and last runs below use a cap that forces RAM snapshots on a 16 GiB RTX 5070 Ti. On Blackwell the middle run must use VRAM when testing placement. Omit `--cap` on Polaris and other configurations where the placement check does not apply. Use `--ctx 8192` for smaller GPUs.

```powershell
python tools/slots_restart_test.py --exe build/neutrino2_blackwell.exe --weights "$env:WEIGHTS" --tokenizer "$env:TOKENIZER" --cap 5900
python tools/slots_restart_test.py --exe build/neutrino2_blackwell.exe --weights "$env:WEIGHTS" --tokenizer "$env:TOKENIZER" --draft "$env:DRAFT" --cap 6300
```

The independent FIFO and cancellation test is CPU only. Compile `src/test_slot_queue.cpp` with C++20 and threads, for example `c++ -std=c++20 -pthread src/test_slot_queue.cpp -o build/test_slot_queue` on Linux. The HTTP API suite in `tools/api_test.py` can also run against a multi-slot server. Measure cold requests separately from cache hits and record the number of reused tokens.

## Windows console shutdown

Ctrl+C and Ctrl+Break let the multi-slot listener drain. A second interrupt forces exit. Closing the console also starts a drain, but Windows can terminate a process that exceeds the system shutdown timeout. Use Ctrl+C and wait for the drain message when cache persistence matters.

Run this CPU-only check in an x64 Visual Studio developer shell. It sends actual Ctrl+C, Break and close events to separate hidden child consoles. Each must complete a simulated slow final save and exit normally. No weights or running server are needed.

```powershell
cl.exe /nologo /std:c++20 /EHsc /W4 /WX src/test_console_stop.cpp user32.lib /Fo:build/test_console_stop.obj /Fe:build/test_console_stop.exe
.\build\test_console_stop.exe
```

## One server per cache directory

The server takes a directory lock before initializing the GPU. If another server holds the lock, wait until it finishes saving and exits, then retry. The lock applies across ports and slot counts. The operating system releases it on exit or after a crash. Windows keeps an empty `.neutrino2.lock` file in the directory.

Use separate directories that do not contain each other. A lock on the parent does not reserve a child directory. Older builds lack the check. If the server warns that locking is unavailable, ensure only one instance uses that directory.

`src/test_cache_lock.cpp` checks that a second process is refused, that a killed one leaves no stale lock, and that no existing file is changed. It is CPU only and writes to a new directory in `%TEMP%`. On Linux, `tests/hostqa/qa.py guard` also starts second servers with other `--slots` and ports.

```powershell
New-Item -ItemType Directory -Force build | Out-Null
cl.exe /nologo /std:c++20 /O2 /EHsc /W3 /wd4996 /Isrc src/test_cache_lock.cpp /Fo:build/test_cache_lock.obj /Fe:build/test_cache_lock.exe
.\build\test_cache_lock.exe
```

## System prefix in the first chunk

On Blackwell, a fresh read with two or more VRAM checkpoints can save the system prefix while processing the first chunk. This avoids a separate forward pass for short system messages. The system boundary must be at least three tokens in and strictly inside the chunk. Disk caching, K/V offload, a second shared prefix or an existing live prefix keeps the usual split. Retry checkpoints are unchanged.

The test compares every logit on a fresh request, retry and follow-up. It also compares restored K/V, three-token convolution histories and draft rings with a standalone read of the prefix. With drafting enabled it interrupts a 9,216-token prompt after 128 or 256 tokens and retries a shorter request. A complete read wraps the 8,192-token draft ring before rewinding to a 29-token system prefix.

```powershell
python tools/build.py --target blackwell --src src/test_prompt_snapshot.cpp --out build/test_prompt_snapshot.exe
foreach ($mode in 'q8','q4','q8q4','fp16') {
    .\build\test_prompt_snapshot.exe "$env:WEIGHTS" $mode
    .\build\test_prompt_snapshot.exe "$env:WEIGHTS" $mode "$env:DRAFT"
}
```

## Two independent decode streams

Build the separate test executable in a checkout with the matching Blackwell kernels. On Windows PowerShell, set `WEIGHTS` to the local Neutrino-2 MAC file and run from the repository root.

```powershell
python tools/build.py --target blackwell --cpp-only --src src/test_slots.cpp --out build/blackwell/test_slots.exe
.\build\blackwell\test_slots.exe --self-test
.\build\blackwell\test_slots.exe --weights "$env:WEIGHTS" --steps 8
.\build\blackwell\test_slots.exe --weights "$env:WEIGHTS" --steps 64
```

On Linux with Polaris, set `WEIGHTS` to the local model path and use the matching HIP build.

```sh
python3 tools/build.py --target polaris --cpp-only --src src/test_slots.cpp --out build/polaris/test_slots
build/polaris/test_slots --self-test
build/polaris/test_slots --weights "$WEIGHTS" --steps 8
build/polaris/test_slots --weights "$WEIGHTS" --steps 64
```

Omit `--cpp-only` for a fresh build. Both self-tests check the budget and comparisons without a GPU or weights. Blackwell also tests allocation failures and cleanup with mock CUDA driver calls. The Polaris executable requires the HIP runtime. The 8-step run checks correctness only. Take timings from the 64-step run, three times on an idle GPU, and record the commit, compiler, driver, GPU and complete output. The allowed range is 1 through 256.

The process shares one native module, one set of GPU weights and the 121 MiB CPU embedding table. Each slot owns a nonblocking stream, captured graphs, Q8 K/V, short convolution history, chunk 512 scratch and pinned I/O. Each slot has 16,384 positions on Blackwell and 8,192 on Polaris. Explicit GPU allocations across the model and both slots are capped at the lower of 12 GiB and initially free VRAM minus 2 GiB. The test aborts on spill, graph fallback for decode, or less than 2 GiB free after warmup or at the end. The driver and graph overhead is outside the allocator counts.

The first slot reads two synthetic prompts in isolation. The first has 128 tokens. The second has 2,049 tokens on Blackwell and 257 on Polaris, placing the Polaris prompts on opposite sides of the short attention boundary. The long prompt cycles a short public README excerpt so the two inputs have different content. Then both slots decode, one prompt each, six times, and six more with the prompts swapped. Every greedy ID and both complete finite logits vectors, after prefill and after the last step, must match the isolated run exactly. The test also checks per-slot token history, host and device position, and the launch count of each decode graph.

Only decode is timed. Startup, the serial prefills and full-logit reads are not. Each round gives both slots one token, in one of three ways:

| Mode | Host | GPU |
| --- | --- | --- |
| `turns` | submits and reads one slot, then the other | one graph at a time, idle while the host reads and submits |
| `queued` | submits both, then reads both | one graph at a time, the second waits for the first |
| `together` | submits both, then reads both | free to overlap |

`turns` models two requests sharing one engine token by token. Comparing `together` with `queued` measures the benefit of letting the streams run independently. The event in `queued` also delays the second embedding upload and adds synchronization overhead. Use a device trace to establish how much kernel execution actually overlaps.

The modes run out and back (`turns`, `queued`, `together`, `together`, `queued`, `turns`), so a steady clock drift favours none, and both halves are printed. Differences smaller than those between the halves or the three runs are noise. Each request gets half of the combined rate. The `alone` line shows what it would get on an idle GPU, but is measured once and first, so use it only as a guide.

This low-level test isolates decode. End-to-end request timings also include scheduling, tokenization, prompt evaluation, checkpointing and transport. Existing prompt chunks represent successive tokens of one sequence.
