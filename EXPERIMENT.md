# Pascal device checks

These probes target the Linux Pascal engine at `ff1ec3b`. They are intended for an idle GTX 1060 with SM61, full device residency, a 16K context, Q8 K/V and a 1,024-row prompt buffer. They do not change the production launch path. The regular CPU regression check for partial-buffer addresses is tracked in [upstream #32](https://github.com/jan-bures/neutrino2-pascal/pull/32).

- **Masked values** fills inactive attention entries with two different bit patterns. It checks the live logits across unaligned prompts for finite and identical results. Supply at least 1,157 valid IDs.
- **Cancelled V4** records or compares intermediate state, proposals, accepted tokens, random state and adapter use during cancellation and retry. It requires compatible Neutrino-2 weights with the expected NF5 adapters, the V4 drafter, vision weights and exactly 2,049 synthetic token IDs. Use the same IDs, weights and precision in the two runs.

The original development probes ran on a GTX 1060 Mobile. These command-line versions were compiled and linked against this engine and checked for missing and short inputs. A full GPU run of the repackaged probes remains unverified.

## Build

Build the ordinary Pascal target first. Use Bash from the repository root with `g++`, GNU patch and the CUDA 12.9 build dependencies. Generate the V4 observer header only in a temporary directory. It must take precedence over the stock header for that one test.

```bash
set -euo pipefail
umask 077
python3 tools/build.py --target pascal
p=tests/pascal
work="$(mktemp -d)"
opts=(-std=c++20 -O2 -Wall -Wextra -pthread -Wno-unused-result)
libs=(build/embedded_kernels_linux.o -static-libstdc++ -static-libgcc -ldl)
g++ "${opts[@]}" -I"$p" -Isrc -Ibuild "$p/test_masked_values.cpp" "${libs[@]}" -o "$work/masked"
patch -s -F0 -o "$work/n2_engine.h" src/n2_engine.h < "$p/observe-v4.patch"
g++ "${opts[@]}" -I"$work" -I"$p" -Isrc -Ibuild "$p/test_cancelled_v4.cpp" "${libs[@]}" -o "$work/v4"
```

## Run

Set `WEIGHTS`, `DRAFT`, `VISION` and `IDS` to local file paths. The ID reader accepts decimal integers with whitespace, commas and optional brackets. The masked check can use the public fixture. For V4, supply a separate 2,049-token file. Start with an unused output directory under the temporary workspace and preserve it for comparison. The captures can be large and contain model state. Keep them out of version control.

```bash
"$work/masked" "$WEIGHTS" tests/ids_readme.txt
for passes in 0 48; do
    args=("$WEIGHTS" "$DRAFT" "$VISION" "$IDS" "$work/reference-$passes" "$passes")
    "$work/v4" "${args[@]}" record
    "$work/v4" "${args[@]}" compare
done
```

Comparing the same build twice checks repeatability. When comparing builds, record once and use a separately built observer for the comparison. Keep the reference directory unchanged.
