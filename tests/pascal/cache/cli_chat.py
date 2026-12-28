"""Use the unmodified interactive CLI, including history reset and a new prompt."""
import argparse
import json
from pathlib import Path
import re
import subprocess

from http_chat import case, cool, sha


def transcript():
    request, gold, tags, values = case()
    first = request['messages'][0]['content'].replace('\n', ' ')
    indices = (28, 91, 127)
    follow = 'Use the same directory. Give just the three codes for lockers ' + ', '.join(
        str(tags[j]) for j in indices) + ', in that order, separated by commas.'
    output = [gold, [str(values[j]) for j in indices], gold]
    return '\n'.join([first, follow, '/clear', first, '/quit', '']), output


def run(a, label, options):
    payload, gold = transcript()
    engine = a.previous if label == 'published' else a.engine
    cmd = [engine, '--cli', '--ctx', '4096', '--kv', 'q8', '--draft', a.draft,
           '--weights', a.weights, '--tokenizer', a.tokenizer, '--temp', '0',
           '--effort', 'none', '--max-tokens', '32', *options]
    cool(True)
    proc = subprocess.run(cmd, text=True, input=payload, capture_output=True, timeout=240)
    stdout = re.sub(r'\x1b\[[0-9;]*m', '', proc.stdout)
    (a.out / (label + '.log')).write_text(stdout + '\n' + proc.stderr)
    proc.check_returncode()
    assert stdout.count('[cleared]') == 1 and stdout.count('Neutrino-2> ') == 3
    turns = re.findall(r'Neutrino-2> (.*?)\n\[(\d+) tok .*?TTFT (\d+) ms .*?ctx (\d+)/4096\]', stdout, re.S)
    assert len(turns) == 3
    rows = []
    for (answer, count, ms, end), expected in zip(turns, gold):
        n = int(count)
        assert 0 < n < 31 and answer.strip()
        rows.append(dict(answer=answer, count=n, prompt=int(end)-n, first_ms=int(ms),
                         correct=re.sub(r'\s', '', answer)==','.join(expected)))
    assert rows[0]['prompt'] == rows[2]['prompt'] < rows[1]['prompt']
    assert rows[0]['answer'] == rows[2]['answer']
    marks = re.findall(r'back to token (\d+) of (\d+).*?prompt has (\d+)', proc.stderr)
    if label == 'mixed':
        assert len(marks) == 1
        assert tuple(map(int, marks[0])) == (rows[0]['prompt']-1, rows[0]['prompt']+rows[0]['count'], rows[1]['prompt'])
    else:
        assert not marks
    result = dict(engine=sha(engine.read_bytes()), input=sha(payload.encode()), rows=rows, marks=marks)
    (a.out / (label + '.json')).write_text(json.dumps(result, indent=2) + '\n')
    print(label, 'turns', [(r['prompt'], r['count'], r['correct']) for r in rows], 'restore', marks, flush=True)
    return [(r['answer'], r['count'], r['prompt']) for r in rows]


def main():
    if not __debug__:
        raise SystemExit('enable Python assertions')
    p = argparse.ArgumentParser(description=__doc__)
    for field in ('engine','previous','weights','tokenizer','draft','out'):
        p.add_argument('--'+field, type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    full = ['--int8-passes', '48']
    mixed = ['--int8-prefill-only']
    controls = run(a, 'published', full)
    assert controls == run(a, 'full-cold', full + ['--cold-prompts'])
    observed = run(a, 'mixed', mixed)
    assert observed == run(a, 'mixed-cold', mixed + ['--cold-prompts'])
    assert observed == run(a, 'mixed-no-points', mixed + ['--checkpoints', '0'])
    print('PASS CLI answers, token counts and context positions in 15 turns')
    (a.out/'PASSED').write_text('ok\n')


if __name__=='__main__':
    main()
