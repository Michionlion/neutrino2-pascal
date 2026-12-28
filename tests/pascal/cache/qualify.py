"""Run one cache parity case and retain proof records, never a model or a saved conversation."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
import tempfile

ROW = 200058 * 4
FIXTURES = {'first': 193, 'follow': 33, 'edited': 17, 'reseed': 17}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def collect(out, run, name, count, source, ref):
    data = (run / (name + '.record')).read_bytes()
    v = struct.unpack('<6969I', data)
    assert v[:5] == (1, source, 0, 12 if name == 'reseed' else 11, count)
    assert all(x < 200058 for x in v[8:8+count]) and not any(v[8+count:201])
    assert 0 <= v[5] <= 192*7 and 0 <= v[6] <= 192
    offsets = [4857 + 11*j for j in range(v[6])]
    assert all(1 <= v[i+1] <= v[i] <= 8 for i in offsets)
    assert not offsets or sum(v[i+1] for i in offsets) == count-1
    assert (run / (name + '.rows')).stat().st_size == count * ROW
    with (run / (name + '.rows')).open('rb') as f:
        rows = [digest(f.read(ROW)) for _ in range(count)]
    if ref and name == 'first':
        assert ref.with_suffix('.record').read_bytes() == data, 'frozen record mismatch'
        assert json.loads(ref.with_suffix('.hashes.json').read_text()) == rows, 'frozen logit mismatch'
    (out / (name + '.record')).write_bytes(data)
    return dict(record=digest(data), ids=digest(data[32:32+4*count]), rng=digest(data[804:3300]),
                proposals=v[5], rounds=v[6], copied=v[7], logits=rows)


def main():
    if not __debug__:
        raise SystemExit('enable Python assertions')
    p = argparse.ArgumentParser(description=__doc__)
    for field in ('engine', 'weights', 'prompt', 'out'):
        p.add_argument('--' + field, type=Path, required=True)
    p.add_argument('--draft', type=Path)
    p.add_argument('--mode', choices=('0','24','48','mixed'), required=True)
    p.add_argument('--vram-rows', type=int, default=0)
    p.add_argument('--no-graphs', action='store_true')
    p.add_argument('--reference', type=Path, help='optional basename of pinned first.record and first.hashes.json')
    a = p.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    assert not a.out.exists(), a.out
    with tempfile.TemporaryDirectory(dir=a.out.parent) as temp:
        root = Path(temp)
        run, out = root / 'run', root / 'evidence'
        out.mkdir()
        cmd = [a.engine.resolve(), a.weights, a.draft or '-', a.mode, a.prompt, run,
               str(a.vram_rows), '0' if a.no_graphs else '1']
        with (out / 'trace.log').open('w') as log:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:
                print(line.rstrip(), flush=True)
                log.write(line)
            if proc.wait():
                raise SystemExit(proc.returncode)
        report = (out / 'trace.log').read_text()
        assert 'ERROR' not in report
        lines = [line for line in report.splitlines() if line.startswith(('COLD ', 'EXACT '))]
        summary = re.findall(r'^PASS runs=(\d+) rows=(\d+) words=(\d+) drafts=(\d+) rounds=(\d+)$', report, re.M)
        assert len(summary) == 1
        runs, rows, words, drafts, rounds = map(int, summary[0])
        assert len(lines) == runs == (19 if a.mode == 'mixed' else 16)
        assert sum(int(re.search(r' rows=(\d+)', line)[1]) for line in lines) == rows
        assert words == rows * (ROW//4) and bool(rounds) == bool(a.draft)
        assert sum('restarts=2' in line for line in lines) == 1
        assert any('resume-twice ' in line for line in lines)
        source = 4800 if a.mode == 'mixed' else int(a.mode)
        fixtures = {key: collect(out, run, key, count, source, a.reference)
                    for key, count in FIXTURES.items()}
        results = dict(mode=a.mode, graphs=not a.no_graphs, draft=bool(a.draft), resident=a.vram_rows,
                       driver=digest(a.engine.read_bytes()), prompt=digest(a.prompt.read_bytes()),
                       frozen=bool(a.reference), runs=runs, rows=rows, words=words, drafts=drafts,
                       rounds=rounds, cases=lines, fixtures=fixtures)
        (out / 'results.json').write_text(json.dumps(results, indent=2) + '\n')
        out.rename(a.out)


if __name__ == '__main__':
    main()
