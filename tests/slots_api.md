# Concurrent chats over HTTP

`tools/slots_api_test.py` checks `--slots N` through `/v1/chat/completions`, `/v1/models` and `/health`. It runs on Windows and Linux with Python 3.10+ and nothing else. It uses fixed public prompts, talks only to `127.0.0.1`, and needs a server of its own. Pick a free port. The client refuses 8080, the default port, and sends no chat to a server that reports another context, K/V mode or slot count than expected.

The following example uses the [native Blackwell executable](../LOCAL_INFERENCE.md#rtx-5070-ti-on-windows) on Windows.

```powershell
.\build\blackwell\neutrino2.exe --serve --weights "$env:WEIGHTS" --tokenizer "$env:TOKENIZER" --slots 2 --ctx 16384 --kv q8 --no-browser --port 18231
# in another window:
python tools\slots_api_test.py --port 18231
python tools\slots_api_test.py --port 18231 --suite full --json build\slots2.json
```

Leave out `--cache-dir`, `--draft` and `--vision`. For another setup pass `--slots`, `--ctx` and `--kv` to the client as well.

To check that the default has not changed, start the server without `--slots`, run `--slots 1 --suite full --json build\slots1.json`, and then add `--baseline build\slots1.json` to the run with two slots. It compares the serial replies of both. The same works between two builds.

## What it checks

| | smoke | full |
|---|---|---|
| Every chat alone, SSE then plain: same text, finish reason and token counts | 5 chats | 12 chats |
| Pairs at the same time, SSE and plain, each against its own serial reply: distinct prefixes, the same system message, the same prompt with different lengths | once | twice, in both orders |
| Pairs with a prompt of more than 1,024 tokens, two seeds, sampled with greedy, a stop word, a JSON schema with thinking, a single token | | twice |
| Replies in all slots grow together. Request N+1 waits, then gets the slot of the first client that leaves | once | twice |
| A client leaves a stream after four pieces of text. The next chat finds the slot free and clean, the other slot is undisturbed, and the abandoned chat gives its serial reply again | yes | also a plain request and a waiting one |
| An invalid request fails alone, and every chat once more at the end | one chat | yes |

Every reply must also be well formed: role first, one `finish_reason`, usage that adds up and fits `max_tokens`, `[DONE]` last, and an ID of its own. The stop word is taken from the server's own serial reply.

No text, order or speed is expected. To test the slots, replies with a high limit hold them until the client has seen enough and hangs up. With `slots`, `busy_slots` and `queued_requests` in `/health`, the client also waits until they show each state, and until they return to zero. Without them it skips those checks.

## Reading the result

`FAIL` is a broken rule, and the exit code is then 1. It is 2 when nothing could be tested. `note` marks something that could not be observed, for example because a held reply ended by itself. It does not fail the run, but **a run with notes has not covered everything**.

- `serial: ... not repeatable even alone` means that the later comparisons of this chat say nothing about slots.
- `text differs at character N` shows both versions and, if it finds the text there, the chat it belongs to.
- Batching both slots in one kernel could change the arithmetic, and with it a close greedy choice, without mixing anything up. The client reports that as a difference too.

The tables list the time to the first text, total time, tokens and the server's decode speed of each reply, then tokens per second and the speedup over the serial runs for each group. `turns` counts how often two streams alternated. None of this is judged. Everything is in the `--json` file, including the replies.

Every reply is limited to 120 s (`--request-timeout`), and the run to 300 s for smoke and 900 s for full (`--timeout`).

## Testing the client

`python3 -m unittest tests.test_slots_api` runs it against a stand-in server on loopback, healthy and with 16 faults such as mixed streams, state left by an abandoned reply, a slot that stays taken and shared random numbers. This takes about 2.5 minutes and no GPU.
