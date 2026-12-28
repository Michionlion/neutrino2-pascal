#!/bin/bash
# Test-only. Requires an idle, reserved GPU at device 0.
set -euo pipefail
umask 077
test "${N2_EXCLUSIVE_GPU:-}" = 1
: "${AUDIT:?use an empty scratch directory}"
: "${BLD:?path to a 2bb3eca Pascal build}"
: "${WEIGHTS:?path to the model weights}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$AUDIT"
T=tests/pascal/arithmetic
test -e "$BLD/embedded_kernels_linux.o"
test -f "$T/scalar.h"
git diff --exit-code 2bb3eca2f469365e50244f3e173ca8e05daf6ae7 -- src tools/build.py tests/ids_readme.txt
python3 "$T/calibration.py" | tee "$AUDIT/scales.log"
python3 "$T/probe.py"
(cd "$BLD" && sha256sum n2_kernels_sm61.cubin embedded_kernels_linux.o) >"$AUDIT/images.sha256"
for source in edges stress ordering native
do
    g++ -std=c++20 -march=native -ffp-contract=off -fno-fast-math -O2 -pthread -Wall -Wno-unused-result \
        -Isrc -I"$BLD" "$T/$source.cpp" "$BLD/embedded_kernels_linux.o" \
        -static-libstdc++ -static-libgcc -ldl -o "$AUDIT/$source"
done
run_case() {
    local label="$1"
    local program="$2"
    shift 2
    python3 -B "$T/cool.py"
    "$AUDIT/$program" "$AUDIT/probe.cubin" "$@" 2>&1 | tee "$AUDIT/$label.part"
    mv "$AUDIT/$label.part" "$AUDIT/$label.log"
}
run_case edges edges
run_case stress stress
run_case ordering ordering
run_case boundary native "$WEIGHTS" tests/ids_readme.txt 1 8 9 0 17 257
run_case other native "$WEIGHTS" tests/ids_readme.txt 2 3 4 5 6 7 12 13 14 15 16
python3 "$T/summarize.py" "$AUDIT" boundary.log other.log | tee "$AUDIT/summary.txt"
