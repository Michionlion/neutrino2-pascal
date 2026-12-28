"""Audit portable cache captures with only the Python standard library.

Native comparisons check actual device output byte for byte before discarding
the cache and logit arrays. This independent pass checks the exported records,
case coverage, reference hashes, schedules, reuse counts and HTTP responses.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import struct


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(p):
    return json.loads(p.read_text())


def record(p, name, out, fixture):
    budget = dict(first=193, follow=33, edited=17, reseed=17)[name]
    src = 4800 if out['mode'] == 'mixed' else int(out['mode'])
    data = (p / (name + '.record')).read_bytes()
    r = struct.unpack('<6969I', data)
    assert r[:5] == (1, src, 0, 12 if name == 'reseed' else 11, budget)
    ids = r[8:8+budget]
    assert max(ids) < 200058 and not any(r[8+budget:201])
    assert fixture['record'] == digest(data)
    assert fixture['ids'] == digest(data[32:32+4*budget])
    assert fixture['rng'] == digest(data[804:3300])
    assert tuple(fixture[k] for k in ('proposals', 'rounds', 'copied')) == r[5:8]
    assert len(fixture['logits']) == budget
    assert all(re.fullmatch('[0-9a-f]{64}', s) for s in fixture['logits'])
    assert r[5] <= 7*(budget-1) and r[6] < budget
    assert not any(r[825+3*r[5]:4857]) and not any(r[4857+11*r[6]:])
    for j in range(825, 825+3*r[5], 3):
        step, token, bits = r[j:j+3]
        prob, = struct.unpack('<f', struct.pack('<I', bits))
        assert step < 7 and token < 200058 and math.isfinite(prob) and 0 <= prob <= 1.0001
    used = 0
    for j in range(4857, 4857+11*r[6], 11):
        width, accepted, nxt = r[j:j+3]
        tokens = r[j+3:j+11]
        assert 1 <= accepted <= width <= 8 and not any(tokens[width:]) and max(tokens) < 200058
        assert ids[used:used+accepted] == tokens[:accepted] and nxt == ids[used+accepted]
        assert accepted == width or nxt != tokens[accepted]
        used += accepted
    if out['draft']:
        assert used == budget-1
    else:
        assert not any(r[5:8])


def trace(p, out):
    fx = out['fixtures']
    assert set(fx) == {'first', 'follow', 'edited', 'reseed'}
    for name, f in fx.items():
        record(p, name, out, f)
    mixed = out['mode'] == 'mixed'
    first = int(re.search(r'^COLD first prompt=(\d+) ', out['cases'][0])[1])
    append = first-1 if mixed else first+192
    # Each name maps to the cold sample whose full record was compared on the GPU.
    cases = {k:(k, 0) for k in fx}
    cases.update({'new':('first', 0), 'append':('follow', append),
                  'retry':('follow', first+209), 'edit-last':('edited', first+209),
                  'rewind':('first', first-1), 'direct-append':('follow', 0 if mixed else append),
                  'chat':('first', 0), 'restart-append':('follow', append),
                  'restart-retry':('follow', first+209), 'changed-seed':('reseed', first-1 if mixed else 0),
                  'fork-before-resume':('follow', first-1 if mixed else None),
                  'resume-twice':('first', 0)})
    if mixed:
        for k in ('disk-only', 'disk-only-retry', 'retry-after-resume'):
            cases[k] = ('first', 0 if k == 'disk-only' else first-1)
    assert len(cases) == out['runs'] == len(out['cases'])
    rows = drafts = rounds = 0
    for line in out['cases']:
        kind, key, *fields = line.split()
        assert kind == ('COLD' if key in fx else 'EXACT')
        label, hit = cases.pop(key)
        x = {k:int(v) for k, v in (f.split('=') for f in fields)}
        assert x['prompt'] == first + (210 if label in ('follow','edited') else 0)
        if hit is None:
            assert first < x['hit'] < first+192
        else:
            assert x['hit'] == hit
        assert x['restarts'] == (2 if key == 'resume-twice' else 0)
        assert x['rows'] == len(fx[label]['logits'])
        assert x['rounds'] == fx[label]['rounds'] and x['drafts'] == fx[label]['proposals']
        rows += x['rows']
        drafts += x['drafts']
        rounds += x['rounds']
    assert not cases and (rows, drafts, rounds) == (out['rows'], out['drafts'], out['rounds'])
    assert rows*200058 == out['words']
    return rows


def http(data):
    rows = data['rows']
    by_name = {r['name']:r for r in rows}
    assert len(rows) == len(by_name)
    for r in rows:
        t = r['timing']
        assert 0 <= t['cached_tokens'] <= t['prompt_tokens'] and r['duration'] > 0
        assert r['choice']['finish_reason'] in ('stop', 'length')
    def equal(*keys):
        for k in keys[1:]:
            for field in ('choice', 'prompt', 'ntok'):
                assert by_name[k][field] == by_name[keys[0]][field], (keys[0], k, field)
    def hit(k):
        return by_name[k]['timing']['cached_tokens']
    def length(k):
        return by_name[k]['timing']['prompt_tokens']
    if 'B-follow' in by_name:
        assert len(rows) in (5, 7)
        a = length('A-cold')
        assert hit('A-cold') == hit('B-cold') == 0
        assert hit('B-follow') == (a-1 if data['policy']=='mixed' else a+by_name['A-cold']['ntok'])
        assert hit('B-retry') == hit('B-restart') == length('B-cold')-1
        assert all(r['correct'] for r in rows)
        if len(rows) == 7:
            assert hit('B-no-cache') == hit('B-no-cache-repeated') == 0
        equal('B-cold', *(k for k in by_name if k.startswith('B-')))
    elif 'resumed' in by_name:
        assert len(rows) == 5
        assert hit('resumed') == length('reference')
        assert hit('reference') == hit('reference-seed') == 0
        assert max(hit('changed-seed'), hit('consumed')) < hit('resumed')
        equal('resumed', 'reference', 'consumed')
        equal('changed-seed', 'reference-seed')
        assert any(s['reply'] for s in data['snapshots']['interrupt']['states'])
        assert not any(s['reply'] for s in data['snapshots']['reopen']['states'])
    else:
        assert len(rows) == 16
        owners = {}
        for snap in data['snapshots'].values():
            for s in snap['states']:
                for block in s['rows']:
                    assert owners.setdefault(block, s['domain']) == s['domain']
        assert len(set(owners.values())) == 4
        for mode in ('0','24','48','mixed'):
            for before, after in (('first-', 'old-to-new-'), ('new-chat-', 'new-to-old-')):
                equal(before+mode, after+mode)
                assert hit(before+mode) == 0 and hit(after+mode) == length(before+mode)-1


def verify(paths):
    cold = {}
    total = calls = groups = 0
    for path in paths:
        data = read(path/'results.json')
        if 'fixtures' in data:
            total += trace(path, data)
            groups += 1
            # The same policy must keep its target trajectory across cache
            # implementations and V4, eager and streamed execution.
            for name, fx in data['fixtures'].items():
                key = data['mode'], data['prompt'], name
                v = fx['ids'], fx['rng'], fx['logits']
                assert cold.setdefault(key,v) == v, (path, name)
                key = (*key, data['draft'])
                assert cold.setdefault(key,fx['record']) == fx['record'], (path, name)
        else:
            http(data)
            calls += len(data['rows'])
        print('PASS', path.name)
    print('PASS', groups, 'trace suites,', total, 'sampled rows,', total*200058, 'logit words,', calls, 'HTTP choices')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('enable Python assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders', type=Path, nargs='+')
    verify(parser.parse_args().folders)
