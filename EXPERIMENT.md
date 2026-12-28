# Pascal prefill-only INT8 experiment

This is the mixed-precision prototype based on `2bb3eca`. The [current engine](https://github.com/Michionlion/neutrino2-pascal/pull/2) uses the same attention policy for the prompt and the reply. That uniform mode already supports prompt caching and recovery.

Here `--int8-prefill-only` uses 48 INT8 passes through the final prompt token, then ordinary precision for the inputs generated during the reply. The boundary matters when a reply becomes part of a later prompt. A checkpoint that crosses that boundary cannot automatically be reused as a uniform prompt. The branch stores that distinction and tests it on cancellation and restart.

Read [the cache tests](tests/pascal/cache/README.md) before running this version. Use a separate test cache. The seven engine and native test files reproduce the original experiment. The scripts use synthetic examples and local model paths supplied by the caller. To compare two binary captures of the same prompt, use `python3 tests/pascal/prefill/compare.py record A.record B.record` for the 193-step fixture.

The checks establish agreement with each policy's own cold run. They do not establish better answer quality. This approach adds cache state and can reduce follow-up reuse. It remains separate from the release.
