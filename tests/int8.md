# INT8 attention projections (experimental)

`--int8-passes N` runs the attention projections (Q, K, V, output gate, relative bias and output) of the last N of the 48 passes in INT8. The low-rank corrections, the experts, the LM head and the drafter stay as they are. The default is 0, which looks up and launches none of the INT8 kernels.

The weights are the same. Each group of 128 rotated inputs is rounded to 8 bits with its own scale, and the NF4 and NF5 levels are rounded to integers. **This is an approximation, so answers can change.** For a given N, the logits should not depend on how a prompt is split into chunks or on drafted tokens. The GPU checks below compare them bit for bit.

- The Pascal (`sm_61`) and Polaris (`gfx803`) builds accept N above 0. The Blackwell build accepts only 0.
- On Polaris, the projection kernels use FP32 for exact sums of the integer products. The GPU has no native four-byte dot instruction. Generation can slow down, especially at high pass counts. Leave N at 0 for ordinary interactive use.
- Compare logits on the same GPU. Device math can round differently across architectures.
- Every N has its own states in `--cache-dir`. Those saved without INT8 stay valid for N = 0.

## What changed on a GTX 1060 Mobile

We timed the integrated implementation with a Q8 cache, 16K context, fixed README text and no drafter. The table gives median tokens per second over three runs. Use the same input file and check the two prompt ID hashes before comparing results across machines.

| INT8 passes | Read 128 | Read 2,049 | Decode after 128 | Decode after 2,049 |
|---:|---:|---:|---:|---:|
| 0 | 289.1 | 333.4 | 44.2 | 41.9 |
| 24 | 316.1 | 374.6 | 44.4 | 42.1 |
| 48 | 352.9 | 429.0 | 44.8 | 42.4 |

At 48 passes the 2,049-token prompt finished about 1.37 seconds sooner. The decode gain was around 1%. In a separate check with the V4 drafter, eight short replies averaged 61.2, 59.7 and 60.9 tokens/s at 0, 24 and 48 passes. Expect most of the benefit on a long prompt that is new to the cache.

An earlier standalone implementation scored 649, 659 and 657 correct answers out of 744 at 0, 24 and 48 passes. Under stricter grading the counts were 614, 624 and 620. These small differences do not establish a quality improvement. A separate small sample of long lists showed more repetition on some inputs. Keep 0 for baseline output and compare representative tasks before opting in.

## Without a GPU

`src/test_int8.cpp` runs the engine on a stand-in for the driver. It checks the accepted values, launches for representative chunk widths, all draft batch widths and graph replay at 0, 1, 2, 24, 47 and 48 passes, and which saved states each setting loads. `python3 -m unittest tests.test_chunk_rows tests.test_quality` covers `test_quality --chunk` with INT8 passes.

```sh
python3 tools/build.py --target pascal --src src/test_int8.cpp --out build/test_int8 && build/test_int8
```

## On a GTX 10 card

Set `WEIGHTS`, `DRAFTER` and `TOKENIZER` to your model files. For the benchmark set `TEXT` to the [fixed text fixture](../LOCAL_INFERENCE.md#text-benchmark) or another file with at least 2,047 tokens. After one full build, `--cpp-only` is enough for the tests.

```sh
python3 tools/build.py
for t in parity verify prefix_cache; do
    python3 tools/build.py --target pascal --cpp-only --src src/test_$t.cpp --out build/test_$t
done
for n in 0 24 48; do
    # Every width gives the logits of token-by-token reading, bit for bit
    build/test_parity --weights "$WEIGHTS" --kv q8 --int8-passes $n --ids-file tests/ids_readme.txt --limit 1100 \
        --compare --chunk 2,3,4,5,6,7,8,9,16,128,256,512
    # So do 1-8 drafted tokens, all kept or in part, with and without graphs
    build/test_verify "$WEIGHTS" "$DRAFTER" q8 --require-graphs --int8-passes $n
    # And prompts continued from checkpoints, files and interrupted reads
    build/test_prefix_cache "$WEIGHTS" q8 0 "$DRAFTER" --int8-passes $n
done
for n in 0 24 48 48 24 0; do
    build/neutrino2 --weights "$WEIGHTS" --tokenizer "$TOKENIZER" --bench --bench-text "$TEXT" --bench-runs 3 --kv q8 --ctx 16384 --int8-passes $n
done
```

`test_quality` ([quality.md](quality.md)) and `test_draft_speed` take the option, too. Compare losses between settings with `tools/compare_quality.py`.

Token by token, `test_quality` uses the INT8 kernels for one token. Add `--chunk` to score the rows of the kernels that read prompts. For the same N, both must give the same file. Only runs with different N may differ.

```sh
python3 tools/build.py --target pascal --cpp-only --src src/test_quality.cpp --out build/test_quality
for n in 0 24 48; do
    build/test_quality --weights "$WEIGHTS" --kv q8 --ctx 4096 --ids-file tests/ids_readme.txt --start 184 \
        --int8-passes $n --tsv i8-$n.tsv --dump-logits i8-$n.f32 --dump-index 1100
    build/test_quality --weights "$WEIGHTS" --kv q8 --ctx 4096 --ids-file tests/ids_readme.txt --start 184 \
        --int8-passes $n --chunk 256 --tsv i8-$n-chunk.tsv --dump-logits i8-$n-chunk.f32 --dump-index 1100
    python3 tools/compare_quality.py --exact --ids tests/ids_readme.txt --start 184 i8-$n.tsv i8-$n-chunk.tsv
    cmp i8-$n.f32 i8-$n-chunk.f32
done
for n in 24 48; do python3 tools/compare_quality.py --ids tests/ids_readme.txt --start 184 i8-0-chunk.tsv i8-$n-chunk.tsv; done
```

Leave out `--allow-width-drift`. A chunk that needs it here shows that the INT8 kernels round differently at some width.
