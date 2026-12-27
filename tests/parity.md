# Final prefill logits

`tests/ids_readme.txt` fixes the public README prompt at 1,184 token IDs, including chat markers. Its SHA-256 with LF line endings is `c54b46372c8a9817fb2ebc8ed714074ec68fcfcd57f0ccb756ed437e7fdc482f`. Use the same weights and fixture on both machines.

From the repository root, set the `WEIGHTS` environment variable to the model file. Run this Python 3 snippet on each machine with the appropriate build target.

```python
import os, subprocess, sys, tempfile
from pathlib import Path

target = "pascal"  # "blackwell" for sm_120 or "polaris" for gfx803 on Linux
exe = Path("build") / ("test_parity_" + target + (".exe" if os.name == "nt" else ""))
subprocess.run([sys.executable, "tools/build.py", "--target", target,
                "--src", "src/test_parity.cpp", "--out", exe], check=True)
out = Path(tempfile.mkdtemp(prefix=target + "-", dir="build"))
print(out)
for kv in ("q8", "q4", "fp16"):
    for n in ("150", "1100"):
        subprocess.run([exe, "--weights", os.environ["WEIGHTS"], "--kv", kv,
                        "--ctx", "4096", "--chunk", "256", "--steps", "1",
                        "--ids-file", "tests/ids_readme.txt", "--limit", n,
                        "--dump-logits", out / f"{kv}-{n}.f32"], check=True)
```

`--limit N` selects exactly the first N IDs. Each new file holds the last prompt token's logits in vocabulary order as 200,058 little-endian float32 values (800,232 bytes, no header).

For a separate on-device check, keep the same executable and run the following after the dump loop. Each requested chunk must fit in the prompt at least once. With 150 IDs this exercises a full 128-token batch and a tail of 22. With 1,100 IDs it exercises four 256-token batches and a tail of 76.

```python
for n, chunk in (("150", "128"), ("1100", "256")):
    subprocess.run([exe, "--weights", os.environ["WEIGHTS"], "--kv", "q8",
                    "--ctx", "4096", "--chunk", chunk, "--steps", "8",
                    "--ids-file", "tests/ids_readme.txt", "--limit", n,
                    "--compare"], check=True)
```

Compare the two output directories with `python3 tools/compare_logits.py [--exact] REFERENCE CANDIDATE`. Use `--exact` to check for byte differences on the same device with unchanged arithmetic. For different hardware or arithmetic, review the top choices and distribution differences alongside task results. The default reports differences without treating them as failures.

## Checking draft verification

After changing kernel arguments or launch dimensions, rebuild the kernels once. Set `WEIGHTS` and `DRAFT` to the target and V4 weight files. Run the following from the repository root on Linux.

```sh
python3 tools/build.py --src src/test_verify.cpp --out build/test_verify
build/test_verify --self-test
build/test_verify "$WEIGHTS" "$DRAFT" q8 0 --require-graphs
build/test_verify "$WEIGHTS" "$DRAFT" q8 512
```

The self-test requires no GPU at runtime. The hardware test compares the verification rows to single-token execution, including partial acceptance across the 1,024-token window. The last invocation streams older K/V rows through host memory. When a CUDA graph cannot be captured, subsequent calls of that shape launch directly. Use `--require-graphs` to check replay of every eligible batch.

## V4 recurrent steps

Use this optional check after changing draft kernels. Keep the native model module from a reference build, then build the candidate for the same GPU. Both modules must have the kernel interfaces expected by the candidate host code. Use only trusted builds.

Once the candidate is built, set `REFERENCE` to the saved module, `WEIGHTS` to the target weights and `DRAFT` to the V4 draft weights. For Polaris run

```sh
python3 tools/build.py --target polaris --cpp-only --src src/test_recurrence.cpp --out build/polaris/test_recurrence
build/polaris/test_recurrence "$WEIGHTS" "$DRAFT" "$REFERENCE" build/polaris/n2_kernels.hsaco
```

For Pascal use `--target pascal`, the `build` directory and `n2_kernels_sm61.cubin`. For Blackwell use `--target blackwell`, `build/blackwell` and `n2_kernels_sm120.cubin`. Use an `.exe` output name on Windows.

The test seeds all three K/V rings, the target state and the embedding with deterministic data. It compares the compact logits, recurrent state, new K/V rows, proposal ID and confidence at seven depths and 27 positions through 131062. Both modules must match the reference's eager execution bit for bit, including two graph runs. A pass reports 945 comparisons and actual graph launches for each module. Use the public prompt tests separately to check end-to-end generation.
