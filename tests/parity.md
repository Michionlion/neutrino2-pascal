# Final prefill logits

`tests/ids_readme.txt` fixes the public README prompt at 1,184 token IDs, including chat markers. Its SHA-256 with LF line endings is `c54b46372c8a9817fb2ebc8ed714074ec68fcfcd57f0ccb756ed437e7fdc482f`. Use the same weights and fixture on both machines.

From the repository root, set the `WEIGHTS` environment variable to the model file. Run this Python 3 snippet on each machine using the same input.

```python
import os, subprocess, sys, tempfile
from pathlib import Path

target = "pascal"
exe = Path("build") / ("test_parity_" + target + (".exe" if os.name == "nt" else ""))
subprocess.run([sys.executable, "tools/build.py",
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
