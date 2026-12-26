#!/usr/bin/env bash
# Builds the real src/main.cpp against stub_engine.h into build/hostqa/srv_{plain,tsan,asan}. Writes nowhere else.
# Needs Linux, a C++20 g++ (or CXX=...) and Python 3.10+, no GPU, SDK, model or network.
# build.sh [plain | tsan | asan]...       default: all three
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); root=$(cd "$here/../.." && pwd); out=$root/build/hostqa
mkdir -p "$out/inc"
for f in "$root"/src/*.h "$root/src/main.cpp"; do
    case $(basename "$f") in n2_engine.h | n2_prefix_cache.h) ;; *) ln -sf "$f" "$out/inc/" ;; esac
done
ln -sfn "$root/src/third_party" "$out/inc/third_party"
ln -sf "$here/stub_engine.h" "$out/inc/n2_engine.h"
e=$root/src/n2_engine.h
sed -n '/^enum KvMode/,/^struct Neutrino2Engine/p' "$e" | sed '$d' > "$out/inc/real_types.inc"
sed -n '/^    \/\/ Tokens for the next chunk at position/,/^    \/\/ Run T prompt tokens/p' "$e" | sed '$d' > "$out/inc/real_prefill.inc"
sed -n '/^\/\/ Produces the reply one token/,$p' "$e" > "$out/inc/real_decoder.inc"
# The seconds between periodic saves are the only change to code under test.
sed 's/double interval = 25,/double interval = (double)stub::env("N2_STUB_INTERVAL", 25),/' "$root/src/n2_prefix_cache.h" > "$out/inc/n2_prefix_cache.h"
grep -q N2_STUB_INTERVAL "$out/inc/n2_prefix_cache.h"
[[ -f $out/tok.json ]] || python3 "$here/gen_tok.py" "$out/tok.json"
: > "$out/weights.bin"
[[ $# -gt 0 ]] || set -- plain tsan asan
pids=()
for v; do
    case $v in plain) f=(-O2) ;; tsan) f=(-O1 -g -fsanitize=thread) ;; asan) f=(-O1 -g -fsanitize=address,undefined) ;; *) echo "unknown variant $v" >&2; exit 2 ;; esac
    "${CXX:-g++}" -std=c++20 -DN2_BLACKWELL -pthread -Wall "${f[@]}" "$out/inc/main.cpp" -ldl -o "$out/srv_$v.new" && mv "$out/srv_$v.new" "$out/srv_$v" & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
