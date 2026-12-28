# Polaris measurement and verification tools

This archive keeps the development tools for Linux HIP on gfx803 with the [combined source](https://github.com/Michionlion/neutrino2-pascal/pull/2) at `ff1ec3b`. It adds no installed code. The probes depend on this engine and launch layout.

- [Measure prefill and generation](tests/polaris/tools/README.md) with an isolated Linux Polaris build. Use wall-clock runs for throughput. Trace runs collect individual launches and incur overhead. Keep the output and local weights outside version control.
- Run `python3 tests/polaris/checks/exact.py` with assertions enabled for the CPU checks.
- For a host-only planner check, run the block below from the project root. The stub header in the planner directory supplies null device images for this check only. Keep it out of production builds.

```sh
set -eu
ROOT="$PWD"
work="$(mktemp -d)"
cd tests/polaris/planner
g++ -std=c++20 -O2 -pthread -DN2_TEST_POLARIS=1 -I"$ROOT/src" -I. mock.cpp -ldl -o "$work/mock"
"$work/mock"
```

## Comparing attention rows on the device

Build `tests/polaris/checks/score17/compare.cpp` with a C++20 compiler, the matching HIP include and library paths, `-D__HIP_PLATFORM_AMD__` and `-lamdhip64`. Supply the built `n2_kernels.hsaco` as its single argument. No model is required. Keep the sibling `gqawave/sweep.cpp` file next to it as an include dependency. The old two-module sweep driver was specific to an earlier experiment and requires its historical symbols and name manifest.

The selected programs operate on caller-supplied checkouts, fixtures or modules. Older timing probes tied to intermediate development builds and their outputs are outside this branch.
