# Two slots with one copy of the drafter

`src/test_draft_slots.cpp` checks on a real GPU that slots sharing the V4 drafter's weights share nothing else. The target model checks every proposal, so a damaged drafter leaves the replies intact and only makes them slower. The test therefore compares the drafter's state itself.

It needs an idle Blackwell or Polaris GPU, the two model files and nothing else. The prompts are the public token IDs in `tests/draft/code.txt` and `tests/ids_readme.txt`. It uses two Q8 slots of 2,048 tokens and the server's own budget, which keeps 2 GiB free. Run it from the project root.

RTX 50 series, Windows PowerShell:

```powershell
python tools/build.py --target blackwell --src src/test_draft_slots.cpp --out build/blackwell/test_draft_slots.exe
.\build\blackwell\test_draft_slots.exe --self-test
.\build\blackwell\test_draft_slots.exe "$env:WEIGHTS" "$env:DRAFT"
```

RX 580, Linux:

```sh
python3 tools/build.py --target polaris --src src/test_draft_slots.cpp --out build/polaris/test_draft_slots
build/polaris/test_draft_slots --self-test
build/polaris/test_draft_slots "$WEIGHTS" "$DRAFT"
```

Add `--cpp-only` if that build directory already has kernels from the same sources. The self-test needs no GPU, though the Polaris build still needs the HIP runtime.

The first slot runs both prompts alone, with graphs and with direct launches, before the second slot exists. Then both slots run them at once: taking turns after every draft step on one thread, and on a thread each as in the server. Each of these runs with and without graphs and with the prompts swapped, eight runs in all. A run has 33 rounds of 1 to 7 proposals, every fifth one with a proposal spoiled so that the target rejects it, and a follow-up prompt right after such a rejection. In each round these must equal the isolated run bit for bit:

- every proposal and its confidence, the accepted length and the target's next token
- the fused input, the new rows of all six K/V rings and the proposals' own K/V

At the end so must the whole rings and the token history. Rows that no token has reached must still hold a fill pattern that is different in every run.

The test fails if a stream, graph or mutable buffer is shared, if the weights change, if a graph falls back to direct launches, if the two threads do not overlap, or if a run lacks a rejection, an accepted proposal after one, a round accepted in full or the wrap of the 1,024-token rings. Last, it points one slot at the other's ring on purpose and must notice.

The final line is `PASS 8 two-slot runs match the isolated runs, 33 rounds each`, and the exit code is 0. `Together` means overlapping work on the host. Whether kernels overlap on the GPU needs a device trace. Sampling, pictures, K/V in RAM and more than two slots are not covered.
