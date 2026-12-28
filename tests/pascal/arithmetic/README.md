# Pascal INT8 arithmetic diagnostics

These diagnostics target the Pascal implementation at `2bb3eca`. It runs on an SM61 card. It uses the public README token fixture and a local Neutrino-2 weights file. No server, production cache, drafter, user conversations or blinded answers are involved.

## What is independent

The existing tests in `tests/int8.md` establish consistent launches and answers for a fixed policy across chunk sizes, graph execution and checkpoint paths. They can pass when all paths compute the same incorrect function. The earlier projection probe checked signed code packets. This test additionally checks the connections between the stages.

* `scalar.h` defines the reference centroids independently of the signed tables. It rounds them to nearest even, decodes a half via integer exponent and fraction, and interprets every packed byte by explicit sign extension. The host chooses the maximum and scale for each consecutive block of 128 values.
* `probe.py` extracts the published functions from the CUDA source. It builds a separate diagnostic CUDA module with writes at the inverse scale, after code decoding and integer accumulation, and before adding a group contribution to its neighbors. Its outputs are observations. The CPU computes the expected answers. Unmodified production kernels produce all final comparison values.
* `edges.cpp` enumerates every four-code packet and exercises quantizer tails, maxima in every lane, signs, very small values, two-sided ties, outliers and random exponents. It compares words as integers since packed byte sequences can be NaNs as floats.
* `stress.cpp` uses synthetic weights with distinct K and V layouts, full-scale products of either sign, a mixture of half scales and irregular final tiles. It checks every output, not just a checksum.
* `native.cpp` observes direct launches on a public prompt. It compares the original quantizer in the engine to a replay on a separate buffer, then to the instrumented version. It runs the stock kernels again without EoRA into guarded scratch buffers. The original launch writes the actual engine outputs. For fused one-token O it reads the newest short-convolution input, which is the projection after the low-rank correction. The observer separately invokes the ordinary FP32 kernels on the same original rotated inputs. This keeps input drift from earlier layers out of the comparison.
* `projection.h` reads the original NF payload by row, group and column, independent of the PRMT and shuffle decoder. It uses the correct FP16 weight scale per group, with a single shared activation scale for both NF5 halves. The integer oracle uses scalar signed products, accumulating in a 32-bit integer. It reproduces FP32 group reconstruction, the 384-column partition order and the optional 32-term EoRA update. The precision of that update is tested given the actual low-rank vector. This does not validate the upstream computation of the vector.
* `summarize.py` accumulates squared errors before taking ratios. Errors are relative L2 percentages. The reference for quantization effects uses original centroids, original activations and double accumulation. One comparison changes only the centroid. A second changes only the activation. Both changes interact, so their percentages do not add. A separate calculation contrasts the actual stock INT8 and ordinary FP32 paths before and after EoRA. These are local projection errors and do not measure retrieval accuracy.

## Rounding

The GPU uses fast division for 127 divided by the maximum. The CPU also calculates ordinary binary32 division, a rounded reciprocal multiplied by 127, and a double reference. In the active range through 2^126 the observed inverse may differ from binary32 division by up to two units in the last place. This is a test limit. Any discrepancy in the selected byte must be at most one and within 0.00004 of a halfway point. The input is rounded again using the observed inverse. Every byte must then match exactly. The test records how many would change with each alternate division. The published threshold zeros the multiplier for maxima at or below 1e-12. Subnormal inputs are treated as zero.

The scale is the maximum times the rounded constant 1/127. The integer group dot is exactly representable as a float. The host rounds each product explicitly and uses one FP32 fused multiply-add per group, with separate additions between 384-column partials. The ordinary path uses an FP32 fused multiply-add per coefficient followed by a second fused multiply-add for the group scale. The final reconstruction, ordinary path and low-rank update must match bit for bit. No absolute or relative tolerance is used for them.


## Reproduce

Use the Linux CUDA 12.9 Pascal build from this branch with its native object and header generated together. The host driver disables implicit contraction. The separate CUDA probe uses the normal fast-math settings.

Run on an idle SM61 card at device 0. Set `WEIGHTS` to your local model. The launcher checks the GPU temperature with `nvidia-smi` before each run and times out if the card cannot cool down. `N2_EXCLUSIVE_GPU=1` tells the launcher you reserved the card. It does not acquire a lock.

```sh
python3 tools/build.py --target pascal
export WEIGHTS
export BLD="$PWD/build"
export AUDIT="$(mktemp -d)"
N2_EXCLUSIVE_GPU=1 bash tests/pascal/arithmetic/run.sh
```

The launcher generates the diagnostic module once and saves observations in `AUDIT`. The public prompt is restarted at 244 tokens for each invocation of `native`. The width 0 argument exercises actual one-token decoding. Width 1 runs one token via the chunk code. The tests cover independent Q, K and V inputs, shared inputs, repeated layers, the narrow and wide dispatch threshold, padding at 7 tokens, the K/V 13-token tile, the 16-token Q and O tiles, the last pass with a trimmed Q and O suffix, and a 257-token prompt chunk. They check all 48 passes at decode and width 9. The other widths use passes 0, 5, 6, 11 and 47. The test checks every output channel at the first token of those two full sweeps, and the final token of the 257-token case. It checks selected lanes at other boundaries.
