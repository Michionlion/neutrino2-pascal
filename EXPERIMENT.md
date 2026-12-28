# Grouped decoding on Blackwell

This branch preserves the opt-in grouped HTTP decoder measured on top of `2bb3eca`. See [the slot guide](tests/slots.md) for build instructions, limitations and comparison commands. The older baseline is intentional. The newer prompt and draft kernels in the [combined release](https://github.com/Michionlion/neutrino2-pascal/pull/2) were tested separately.

Use `--batch-decode` with two to eight independent requests, resident K/V and no drafter. Each slot keeps its own attention, convolution, sampling and cancellation state. Omitting the flag keeps independent decode. Run experiments in an isolated server with a separate cache.

On a Windows RTX 5070 Ti, eight staggered short clients reached 668.12 aggregate tokens/s versus 441.80 with independent slots. Two clients went from 321.43 to 312.57 tokens/s. For eight clients the 95th percentile time to first text rose from 184.78 to 190.79 ms. These observations cover short greedy responses, 16K Q8 contexts and arrivals 12 ms apart.

Before proposing this for the current release, reconcile the newer engine and launch code, then repeat the concurrent output, cancellation, restart, two-client and eight-client tests on that source.
