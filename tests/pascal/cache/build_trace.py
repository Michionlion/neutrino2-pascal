"""Build an observing copy of the engine without editing any production file."""
from pathlib import Path
import argparse
import os
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--src', type=Path, default=ROOT / 'src')
    parser.add_argument('--obj', type=Path, default=ROOT / 'build')
    parser.add_argument('--out', type=Path, default=ROOT / 'build' / 'cache-observe')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    header = (args.src / 'n2_engine.h').read_text()
    mixed = 'bool mixed_precision() const' in header

    def replace(old, new, count=1):
        nonlocal header
        if header.count(old) != count:
            raise ValueError('engine layout changed at ' + old)
        header = header.replace(old, new)

    def append(old, code):
        replace(old, old + '\n        ' + code)

    append('#include "n2_draft.h"', '#include "observe.h"')
    step = next(line.strip() for line in header.splitlines() if 'const DraftHead::Out o = draft.step(' in line)
    append(step, 'observe::proposed(k, o);')
    append('verify(toks, T, pick);', 'observe::verified(toks, T, spec_accepted, spec_next);')
    append('spec_stats.copied++;', 'observe::copied();')
    call = 'eng.sample_head_gpu(temp, top_p, top_k, recent, rep_penalty, rng, logits)'
    replace(call, 'observe::sampled((observe::logits(eng), ' + call + '))', 2)
    (args.out / 'n2_engine.h').write_text(header)
    shutil.copyfile(args.src / 'n2_prefix_cache.h', args.out / 'n2_prefix_cache.h')
    exe = args.out / 'cache_trace'
    subprocess.run([os.getenv('CXX', 'g++'), '-std=c++20', '-O2', '-pthread', '-Wall',
                    '-Wno-unused-result', '-DN2_MIXED_CACHE=' + str(int(mixed)),
                    '-I' + str(args.out), '-I' + str(HERE), '-I' + str(args.src),
                    '-I' + str(args.obj), HERE / 'cache_trace.cpp', args.obj / 'embedded_kernels_linux.o',
                    '-static-libstdc++', '-static-libgcc', '-ldl', '-o', exe.with_suffix('.tmp')], check=True)
    exe.with_suffix('.tmp').replace(exe)
    print(exe, 'mixed support', mixed)


if __name__ == '__main__':
    main()
