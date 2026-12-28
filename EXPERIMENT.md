# Pascal INT8 reference checks

These [arithmetic diagnostics](tests/pascal/arithmetic/README.md) target the original INT8 functions at `2bb3eca`. They check quantization, packed centroids, integer products and the following floating-point reductions against independent calculations. They use a diagnostic GPU module built from that specific source layout. The engine itself is unchanged.

The original GTX 1060 Mobile run matched all 25,009,632 observed integer sums. Agreement with the arithmetic reference does not imply that INT8 preserves generated text. The standalone test launcher replaces the original machine's queue integration and needs a quiet GPU. Revalidate the source extraction and coverage for newer projection tiles before using these probes against the current engine.
