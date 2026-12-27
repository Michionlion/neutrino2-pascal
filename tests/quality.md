# Teacher-forced loss

`src/test_quality.cpp` scores a fixed list of token IDs with the unmodified engine. Each target gets its negative log-likelihood over the whole vocabulary, given the true tokens before it. By default every token goes through `forward_1tok`, the prefix included. [`--chunk`](#rows-of-a-chunked-prefill) reads the text in prompt chunks instead. There are no drafts and no sampling.

Build it like `test_parity`, then run it once per K/V mode. Use the same weights and fixture on every machine.

```sh
python3 tools/build.py --target pascal --src src/test_quality.cpp --out build/test_quality_pascal
build/test_quality_pascal --weights "$WEIGHTS" --kv q4 --ctx 4096 \
    --ids-file tests/ids_readme.txt --start 184 --tsv q4.tsv \
    --dump-logits q4-1100.f32 --dump-index 1100
```

`--ids-file`, `--start` and `--tsv` are required. `--start N` makes ID N (counted from zero) the first target. `--limit N` uses only the first N IDs, as in `test_parity`, so a run scores `limit - start` targets. For the README fixture that is 1,000 targets, 184 to 1183, across the end of the 1,024-token window. The last target is never read, so `--ctx` can be one less than the number of IDs.

The TSV is UTF-8 with LF line endings, this header and one row per target:

```
index	target	nll	top1	top2	top3	top4	top5
```

- `index` is the position of the target in the ID list, which is also the number of tokens read before it.
- `target` and `top1` to `top5` are token IDs. Among equal logits the lower ID comes first.
- `nll` is in nats, at least 0, with 17 significant digits. The last digits can differ between C++ libraries even for equal logits.

`--dump-logits FILE --dump-index N` also writes the logits behind row N as 200,058 little-endian float32 values. They follow the first N IDs, so index 1100 corresponds to `test_parity --limit 1100` in [parity.md](parity.md). On the same device and arithmetic, the two files should match byte for byte.

Output files must not exist yet. An error, including any nonfinite logit, exits with status 1 and removes them. A killed process can leave a partial TSV, so check the exit status and the number of rows. The summary on standard output gives the mean loss, perplexity, top-1 accuracy, the `--bench` style hash of the IDs used and the model identity. Compare runs only if both hashes agree.

## Rows of a chunked prefill

`--chunk N` (2 to 1024) scores the same targets with the kernels that read prompts, for arithmetic that only those kernels use. An ordinary prefill has logits for its last token only. This mode asks `forward_chunk` to take every token of a chunk through the last pass and the final norm, then runs the normal one-token head on each row. The TSV, `--dump-logits` and all other options stay the same. The capture is off everywhere else and needs no extra VRAM.

```sh
build/test_quality_pascal --weights "$WEIGHTS" --kv q4 --ctx 4096 \
    --ids-file tests/ids_readme.txt --start 184 --chunk 256 --tsv q4-chunk.tsv \
    --dump-logits q4-chunk-1100.f32 --dump-index 1100
python3 tools/compare_quality.py --exact --ids tests/ids_readme.txt --start 184 q4.tsv q4-chunk.tsv
cmp q4-1100.f32 q4-chunk-1100.f32
```

On one device, both comparisons must find no difference as long as the kernels round alike at every width. The dump must also equal the one from `test_parity --chunk 256 --limit 1100`. Row 1100 is inside a chunk here and the end of the prompt there.

The text is read three times. `prefill()` decides where the chunks end, and the summary lists their sizes, for example `4x256 1x159`. The same chunks then run without and with the capture. The run fails, and removes its files, in these cases:

- `prefill()` does not use the chunks the driver planned for.
- The requested width does not fit into VRAM. The message has the width that does.
- The chunks without capture do not reproduce the final logits of `prefill()`.
- The last logits of any chunk differ by a single bit with the capture, or the last captured row is not the chunk's own result.

An ordinary chunk above 8 tokens sends only its last 7 tokens through the output projection of the last pass, and its last 4 through the experts, so those use the kernels for few tokens. With the capture, the kernels for wide chunks do this work. If an experiment changes only the wide ones, the last logits differ for that reason alone. `--allow-width-drift` then reports the number of such chunks and the largest difference, and keeps the scores. They describe the captured rows, with wide kernels in every pass. Do not use the option to accept a difference with release kernels.

A single token left at the end goes through `forward_1tok`, as in `prefill()`. K/V in RAM, pictures, drafts and saved prompts are not covered.

The comparison keeps the last logits of every chunk in RAM, 0.8 MB each: 4 MB for the fixture at 256 tokens, but 52 GB for 131,072 tokens at 2. The driver works this out from the number of tokens and the width, and refuses more than 512 MiB before it loads the model or creates a file. That limit is enough for the fixture at any width and for 131,072 tokens at 256. The message says how much the run needs. Use wider chunks or `--limit`, or raise the limit with `--chunk-ram MIB` if that much RAM is free. All of it is reserved at the start, and nothing is moved to disk.

## Comparing runs

To compare two runs with complete coverage, pass the same ID file and start offset to the analysis tool. The ID list can use commas or whitespace, with optional surrounding brackets. If a run used `--limit`, repeat that option here.

```sh
python3 tools/compare_quality.py --ids tests/ids_readme.txt --start 184 fp16.tsv q8.tsv
```

The loss change is the second run minus the first. A lower loss means the scored target tokens received higher probability on average in log space. Top-choice agreement measures how often the runs predicted the same token. Interpret each result in the context of its particular text.

`python3 -m unittest tests.test_quality tests.test_compare_quality tests.test_chunk_rows` checks the driver, the comparison and the captured rows on the CPU. The last one runs the real engine code with a scripted CUDA driver, so it covers launches and addresses but no arithmetic. All need a C++20 compiler and no GPU or weights.
