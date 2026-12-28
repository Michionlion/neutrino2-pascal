# Draft recovery and timing on Pascal

Run these from the repository root with `WEIGHTS` and `DRAFT` set to the Neutrino-2 model and V4 drafter. These examples use Linux. The first build compiles the Pascal kernels, and the second reuses them.

```sh
python3 tools/build.py --src src/test_prefix_cache.cpp --out build/test_prefix_cache
python3 tools/build.py --cpp-only --src src/test_draft_speed.cpp --out build/test_draft_speed
build/test_prefix_cache "$WEIGHTS" q8 0 "$DRAFT"
(cd tests/draft && sha256sum -c SHA256SUMS)
build/test_draft_speed "$WEIGHTS" "$DRAFT" tests/draft --sweep
```

The prefix test uses a temporary directory and writes several GiB. It interrupts a prompt and retries with a shorter one. It also overwrites draft history on purpose and checks recovery from RAM and disk. A correct next token alone would miss a stale draft row.

The four text files are token IDs with LF endings. The sweep runs each prompt with two seeds and four combinations of draft depth and confidence. Every run must match the default policy on all 193 token IDs and the next 624 words from a copy of the random generator. The timer covers the 192 steps after the first token. Use `--no-graph` to repeat without CUDA graph replay. The sweep never changes the server settings.
