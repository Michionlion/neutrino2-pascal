# Checking prompt and reply caches on Pascal

The uniform option `--int8-passes N` uses one projection policy throughout. A new turn can reuse the previous prompt **and** any generated rows that still match its token IDs and pictures. This already works on the published Pascal build. N defaults to zero. Files from a uniform run retain the existing format and fingerprint.

The experimental option `--int8-prefill-only` uses 48 INT8 passes through the final prompt token, including the computation of the first reply logits. Subsequent reply inputs use zero INT8 passes. When the assistant message becomes part of another prompt, its old rows have the wrong precision. This mode normally restores the point just before the last prompt token, then reads the final token, assistant message and new turn at prompt precision. A direct call with no trusted point can fall back to reading the entire prompt. The interactive CLI uses its own in-memory points.

With `--cache-dir`, a process can save an unfinished reply. Only the same request with matching sampler settings and seed can resume it. That request recovers the original phase boundary, recurrent and drafter states, pending token and generator state. Replayed tokens reconstruct the repetition history. A changed seed can still reuse a prompt. Normal completion or a client disconnect retires the suspended reply. The format for mixed precision is separate. The header records the first reply row even after a file is renamed. All disk admissions validate the transition, including late retries of a temporarily unavailable file. Retained device rows and shared disk blocks use the same match criterion.

For a normal exact retry of a prompt of length P, a maximum of P−1 input rows can be reused. The final token produces fresh first logits. A resumed reply can report P. Short prompts remain subject to the ordinary disk save threshold. Checkpoint counts, file budget, eviction, cancellation and slot placement still limit hits. An interrupted mixed reply can use one extra copy of the prompt point on disk. It uses the existing RAM or device checkpoint slots. With no RAM points and a writable cache, the engine can save the prompt point directly to disk on the request path. Without either kind of checkpoint no rewind is possible.

To measure cold requests with any policy, pass `--cold-prompts` explicitly. This disables prefix reuse, checkpoints and reply resume. It rejects `--cache-dir`. The earlier cold-only experimental build implied this behavior for prefill-only. Keep that build and its recorded results separate from warm cache experiments.

## Prerequisites

Use the normal Linux Pascal build with the target weights and V4 drafter. Set `WEIGHTS`, `TOKENIZER`, `DRAFTER` and `VISION` to local model paths. For the compatibility and interactive tests, set `PUBLISHED` to the stock Pascal executable built from `2bb3eca`. Use a new output directory for each capture. The tests exercise isolated processes and synthetic messages. They never require the installed service to change. On shared hardware use the local preemptible queue. The HTTP test reads device 0 temperature and waits before starting each process.

```sh
python3 tools/build.py --target pascal
for t in test_int8 test_state_store test_state_store_faults test_prefix_cache
do
    python3 tools/build.py --target pascal --cpp-only --src "src/$t.cpp" --out "build/$t"
done
build/test_int8
build/test_state_store
build/test_state_store_faults
build/test_prefix_cache "$WEIGHTS" q8 0 "$DRAFTER" --int8-prefill-only
build/test_prefix_cache "$WEIGHTS" q8 1200 "$DRAFTER" --int8-prefill-only
build/test_prefix_cache "$WEIGHTS" q8 0 "$DRAFTER" --int8-passes 48
```

The three CPU suites check layout identity, admission of previously unreadable files, malformed boundaries, physical block sharing, repeated shutdown, explicit cold controls and store faults. The native test checks the real recurrent state, draft rings, cancellation, rollback, generation, file damage and seed changes. The forced 1,200-row setting crosses from VRAM to host RAM.

## Observing every sampled target

```sh
p=tests/pascal/cache
python3 "$p/build_trace.py"
python3 "$p/qualify.py" --engine build/cache-observe/cache_trace \
    --weights "$WEIGHTS" --draft "$DRAFTER" --mode mixed \
    --prompt tests/draft/code.txt --out build/capture-mixed
```

Use `--mode 0`, `--mode 24`, `--mode 48` or `--mode mixed` and a fresh output path for each run. Omit `--draft` for plain decoding. Set `--no-graphs` for eager execution. For a streamed case supply a prompt longer than `--vram-rows 1200`. To compare against the unmodified uniform sources, pass their source directory as `--src` and choose a different `--out` for the build. The embedded object must match the sources. On this experimental branch the device code is unchanged.

The build instruments a copy of two headers in its own directory. Observers copy every target row before sampling, record each proposal and its probability bits, copied-token count and verification batch, then return the actual draws unchanged. The test compares all 200,058 float words per row, delivered IDs, 624 following generator outputs, repetition history and the complete 6,969-word record against that policy's own empty-cache reference. An optional `--reference PATH` also checks the initial capture against an independent pair of `PATH.record` and `PATH.hashes.json` files. These captures synchronize the GPU and must be excluded from latency measurements.

The continuation includes the exact previous assistant IDs. During one suspended request a new turn reads those IDs as a prompt before the old reply resumes. Two distinct restarts exercise the prompt snapshot and verification state. The harness also changes the last ID, rewinds, changes seed, tests direct prefill and reloads disk checkpoints. It suppresses end-of-sequence stopping for fixed budgets. The HTTP test below uses ordinary stopping.

## Uninstrumented loopback API

```sh
python3 "$p/http_chat.py" --suite chat --engine build/neutrino2 --mode mixed \
    --weights "$WEIGHTS" --tokenizer "$TOKENIZER" --draft "$DRAFTER" \
    --vision "$VISION" --explicit-cold --out build/mixed-chat
```

Use `--suite resume` without `--explicit-cold` for a SIGTERM during streaming. A new process tries a different seed and then the original one. The test compares each reply against a fresh directory and verifies that only the matching request resumed once. For `--suite coexist` replace the mode and cold flags with `--previous PATH_TO_PUBLISHED_ENGINE`. This test opens one temporary directory with all four policies, checks old to new and new to old reuse, and rejects any row file shared across compute policies.

The chat test reports prompt lengths, cache hits, time to first token, request time and semantic correctness separately. Each follow-up, retry and restart must reproduce the empty-cache choice and token count. Time excludes model startup. The directory, state files and temporary raw logit captures are discarded after testing. Results, logs, first-row hashes and records remain under the selected output directories.

## Auditing saved results

Pass capture directories to `python3 tests/pascal/cache/verify.py DIR [DIR ...]`. The verifier reads the JSON, sampled token records and row digests. It reconstructs each accepted verification prefix, checks reuse and restart counts and checks the same policy across runs with the same prompt. A V4 and a plain run can agree on target logits and random draws while doing different draft work. The full byte comparisons run in the native driver before the temporary files are removed.

The disk-only cancellation test deliberately stops at P−1 before the last checkpoint hook and suppresses periodic saves. A live retry must persist that point unless a matching state already exists. The test decodes a reply, reopens the store and checks the retry against the cold target logits. A CPU control repeats the cancellation with an equal-length prompt whose first token differs.

The interactive regression uses the real terminal client in greedy mode. It checks a continuation and the same first turn after `/clear`. The full INT8 session on the published engine is compared with the candidate's explicit cold control. The mixed run is compared with its cold control and a session with zero checkpoint slots. Use a fresh output directory.

```sh
python3 tests/pascal/cache/cli_chat.py --engine build/neutrino2 --previous "$PUBLISHED" \
    --weights "$WEIGHTS" --tokenizer "$TOKENIZER" --draft "$DRAFTER" --out build/cli-check
```
