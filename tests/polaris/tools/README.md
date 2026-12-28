# Measuring Polaris prefill and generation

Use Python 3.11 or later, a C++20 compiler, a completed Linux Polaris build and the HIP compiler used to build it. Set `HIP_CLANG` if the compiler is outside your path. Tracing also uses `llvm-readobj`, selectable with `LLVM_READOBJ`.

Before timing, each probe recompiles both device modules in a temporary directory and checks their code, constants, descriptors and metadata against the embedded build. Clang’s per-build identifiers can differ. This preparation takes time outside the measurement. Each probe uses a new output directory and leaves the source and executable alone.

## Reproduce one sample

Set `ROOT` to a built checkout with its Git history and run this from the directory containing this file. The benchmark uses a fixed version of the public README. Both source revisions below are ancestors of the baseline.

```bash
set -euo pipefail
: "${ROOT:?Set ROOT to a built source checkout}"
work=$(mktemp -d)
{
  git -C "$ROOT" show bcbfa5a6a410ea237f4a64d2754dbb5cfade5c64:README.md | sed -n '1,76p'
  git -C "$ROOT" show 64e878c2d11e21c105c55dd09279796ecc6d19d7:README.md | sed -n '80,$p'
} >"$work/input.txt"
echo "ddd35912276e2eb2d41680b282de00197eb3bac98c8f7847a8702cf5523d927e  $work/input.txt" | sha256sum -c -
common=(--ctx 16384 --chunk 512 --lengths 128 512 2049 --lock "$work/gpu.lock")
python3 -B measure.py "$ROOT" "$work/input.txt" "$work/wall" "${common[@]}"
python3 -B measure.py "$ROOT" "$work/input.txt" "$work/trace" "${common[@]}" --trace
python3 -B compare.py "$work/wall" "$work/trace"
```

Use the same absolute `--lock` path for jobs on the same card, including jobs from different trees. The default is `build/gpu.lock` in the specified tree. By default the harness looks for the weights and tokenizer in `build/polaris/models` and the HIP 6.3.4 tree in `build/polaris/runtime/opt/rocm-6.3.4`. Override them with `--weights`, `--tokenizer` and `--rocm`. It verifies the input checksum and the 128- and 2,049-token prefix hashes.
