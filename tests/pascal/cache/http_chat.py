"""Check native HTTP cache behavior in an isolated directory. Uses an unused loopback port."""
import argparse
from contextlib import contextmanager
import hashlib
import http.client
import json
from pathlib import Path
import random
import re
import socket
import struct
import subprocess
import tempfile
import time
import urllib.request


def sha(data):
    return hashlib.sha256(data).hexdigest()


def case(j=0):
    # Public synthetic lookup. Each question has three independently checked fields.
    count = 150
    seed = 6510200 + 10 * count + j
    g = random.Random(seed)
    tags = g.sample(range(10000, 99999), count)
    values = g.sample(range(100000, 999999), count)
    picks = [int((a + g.uniform(-.04, .04)) * count) for a in (.53, .12, .9)]
    doc = '\n'.join(f'Locker {tag} has access code {v}.' for tag, v in zip(tags, values))
    question = 'Find the access code for each of these lockers in order: ' + ', '.join(str(tags[k]) for k in picks) + '.'
    rule = 'Respond with just three six-digit numbers in that order, separated by commas. Do not include the locker numbers or other text.'
    prompt = 'Use only this locker directory.\n' + doc + '\n\n' + question + ' ' + rule
    req = dict(messages=[{'role':'user', 'content':prompt}], seed=seed, reasoning_effort='none',
               temperature=.6, top_p=.95, top_k=64, repetition_penalty=1.05, max_tokens=64)
    return req, [str(values[k]) for k in picks], tags, values


def cool(start=False):
    def temperature():
        data = subprocess.check_output(['nvidia-smi', '-i', '0', '--query-gpu=temperature.gpu',
                                        '--format=csv,noheader,nounits'], text=True)
        return int(data.strip())
    if not start and temperature() < 89:
        return
    until = time.monotonic() + (360 if start else 180)
    while temperature() > (74 if start else 76):
        if time.monotonic() >= until:
            raise RuntimeError('GPU did not cool down')
        time.sleep(3)


def matching(rows):
    return all(all(r[k] == rows[0][k] for k in ('choice', 'prompt', 'ntok')) for r in rows)


def file_stats(folder):
    states = []
    # Check the row file references from the on-disk section table. No weight data.
    for path in folder.glob('*.n2state'):
        with path.open('rb') as fp:
            magic, identity, size, n, count = struct.unpack('<8sQQII', fp.read(32))
            assert magic == b'N2STATE2' and size == path.stat().st_size
            fp.seek(4*n, 1)
            sections = [struct.unpack('<IIQQQ', fp.read(32)) for _ in range(count)]
            ids = [f'{x[3]:016x}' for x in sections if x[0] == 0xffffffff]
            assert ids and all((folder / (key + '.n2rows')).is_file() for key in ids)
            states.append(dict(domain=f'{identity:016x}', tokens=n, rows=ids,
                               reply=path.name.endswith('.reply.n2state')))
    return dict(states=states, bytes=sum(p.stat().st_size for p in folder.iterdir() if p.is_file()))


class Test:
    def __init__(self, args, tmp):
        self.a, self.tmp = args, tmp
        self.url = 'http://127.0.0.1:' + str(args.port)
        self.out = args.out
        self.out.mkdir(parents=True)
        (self.out / 'log').mkdir()
        self.rows, self.health, self.files = [], {}, {}
        self.binaries = {str(p.name) + '-' + str(i):sha(p.read_bytes())
                         for i,p in enumerate([args.engine, args.previous]) if p}

    def get(self):
        with urllib.request.urlopen(self.url + '/health', timeout=3) as r:
            return json.load(r)

    @contextmanager
    def server(self, name, directory, mode=None, binary=None):
        mode = mode or self.a.mode
        assert mode in ('0', '24', '48', 'mixed')
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(('127.0.0.1', self.a.port))
        argv = [(binary or self.a.engine).resolve(), '--serve', '--port', str(self.a.port),
                '--ctx', str(self.a.ctx), '--kv', 'q8', '--weights', self.a.weights,
                '--tokenizer', self.a.tokenizer, '--no-browser']
        if self.a.vision:
            argv += ['--vision', self.a.vision]
        if self.a.draft:
            argv += ['--draft', self.a.draft]
        argv += ['--int8-prefill-only'] if mode == 'mixed' else ['--int8-passes', mode]
        if directory:
            argv += ['--cache-dir', self.tmp / directory, '--cache-size', '4096']
        else:
            argv += ['--cold-prompts']
        cool(True)
        log_file = self.out / 'log' / (name + '.log')
        with log_file.open('x') as log:
            server = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(240):
                if server.poll() is not None:
                    raise RuntimeError('server failed, see ' + str(log_file))
                try:
                    h = self.get()
                    if h['status'] == 'ok':
                        break
                except OSError:
                    pass
                time.sleep(.5)
            else:
                raise RuntimeError('server startup timeout')
            assert h['kv_mode'] == 'q8' and h['max_seq'] == self.a.ctx and h['slots'] == 1
            self.health[name] = h
            print('READY', name, h['gpu'], h['vram_used_mib'], flush=True)
            yield server
            if server.poll() is None:
                assert self.get()['vram_used_mib'] == h['vram_used_mib']
        finally:
            if server.poll() is None:
                server.terminate()
            try:
                rc = server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
                raise
        if directory:
            assert rc == 0, (name, rc)
            self.files[name] = file_stats(self.tmp / directory)
        else:
            assert rc in (0, -15)
        if mode == 'mixed':
            assert 'INT8 prompt passes 48, reply passes 0' in log_file.read_text()

    def ask(self, name, req, gold=None):
        cool()
        data = json.dumps(req).encode()
        msg = urllib.request.Request(self.url + '/v1/chat/completions', data, {'Content-Type':'application/json'})
        start = time.perf_counter()
        with urllib.request.urlopen(msg, timeout=280) as response:
            reply = json.load(response)
        duration = time.perf_counter() - start
        timing = reply['timings']
        assert len(reply['choices']) == 1
        choice = reply['choices'][0]
        assert choice['finish_reason'] in ('length', 'stop')
        assert timing['cached_tokens'] == reply['usage']['prompt_tokens_details']['cached_tokens']
        assert timing['prompt_tokens'] == reply['usage']['prompt_tokens']
        row = dict(name=name, prompt=sha(data), timing=timing, duration=duration, choice=choice,
                   ntok=reply['usage']['completion_tokens'])
        if gold is not None:
            row['correct'] = re.sub(r'\s', '', choice['message']['content'] or '') == ','.join(gold)
        self.rows.append(row)
        print(name, timing, round(duration,4), choice['finish_reason'], row.get('correct'), flush=True)
        return row

    def chat(self):
        first, want, tags, values = case()
        with self.server('turns', 'chat'):
            a = self.ask('A-cold', first, want)
            picks = [28, 91, 127]
            query = ('Use the same directory. Give just the three codes for lockers ' +
                     ', '.join(str(tags[j]) for j in picks) + ', in that order, separated by commas.')
            second = {**first, 'seed':7301, 'messages':first['messages'] + [a['choice']['message'],
                                                                        {'role':'user', 'content':query}]}
            gold = [str(values[j]) for j in picks]
            self.ask('B-follow', second, gold)
            self.ask('B-retry', second, gold)
        with self.server('restart', 'chat'):
            self.ask('B-restart', second, gold)
        with self.server('cold', 'fresh'):
            self.ask('B-cold', second, gold)
        if self.a.explicit_cold:
            with self.server('explicit', None):
                self.ask('B-no-cache', second, gold)
                self.ask('B-no-cache-repeated', second, gold)
        n, m = (r['timing']['prompt_tokens'] for r in self.rows[:2])
        hits = [r['timing']['cached_tokens'] for r in self.rows]
        assert hits[:1] == [0] and hits[2:5] == [m-1, m-1, 0] and not any(hits[5:])
        assert hits[1] == (n-1 if self.a.mode == 'mixed' else n + a['ntok'])
        assert self.files['turns']['states'] and matching(self.rows[1:])
        assert self.rows[1]['ntok'] > 0
        print('PASS chat', self.a.mode, hits, 'all exact, correct', sum(r['correct'] for r in self.rows))

    def coexist(self):
        assert self.a.previous, 'supply the original uniform engine'
        a, gold_a, _, _ = case()
        b, gold_b, _, _ = case(1)
        originals, updated, fingerprints, seen = {}, {}, {}, set()
        for mode in ['48', '0', '24', 'mixed']:
            first = self.a.engine if mode == 'mixed' else self.a.previous
            with self.server('old-' + mode, 'shared', mode, first):
                r = originals[mode] = self.ask('first-' + mode, a, gold_a)
                assert r['timing']['cached_tokens'] == 0
            states = self.files['old-' + mode]['states']
            known = {x['domain'] for x in states}
            assert known > seen and len(known - seen) == 1
            fingerprints[mode], = known - seen
            seen = known
        for mode in ['mixed', '48', '24', '0']:
            with self.server('new-' + mode, 'shared', mode):
                hit = self.ask('old-to-new-' + mode, a, gold_a)
                assert matching([originals[mode], hit])
                assert hit['timing']['cached_tokens'] + 1 == hit['timing']['prompt_tokens']
                cold = updated[mode] = self.ask('new-chat-' + mode, b, gold_b)
                assert not cold['timing']['cached_tokens']
        for mode in ['48', '24', '0', 'mixed']:
            old = self.a.engine if mode == 'mixed' else self.a.previous
            with self.server('again-' + mode, 'shared', mode, old):
                hit = self.ask('new-to-old-' + mode, b, gold_b)
                assert matching([updated[mode], hit])
                assert hit['timing']['cached_tokens'] + 1 == hit['timing']['prompt_tokens']
        owner = {}
        for snap in self.files.values():
            for state in snap['states']:
                for row in state['rows']:
                    assert owner.setdefault(row, state['domain']) == state['domain']
        print('PASS isolated domains', fingerprints, 'physical blocks', len(owner))

    def resume(self):
        base, _, _, _ = case()
        text = base['messages'][0]['content'].split('\n\n')[0]
        req = {**base, 'max_tokens':193, 'seed':7129,
               'messages':[{'role':'user','content':text + '\n\nList all 150 codes in order. Put one on each line.'}]}
        changed = {**req, 'seed':7130}
        with self.server('interrupt', 'reply') as process:
            data = json.dumps({**req, 'stream':True}).encode()
            msg = urllib.request.Request(self.url + '/v1/chat/completions', data, {'Content-Type':'application/json'})
            partial, ended = '', False
            with urllib.request.urlopen(msg, timeout=280) as response:
                try:
                    for line in response:
                        if not line.startswith(b'data: '):
                            continue
                        if line.strip() == b'data: [DONE]':
                            raise AssertionError('expected an interrupted reply')
                        for choice in json.loads(line[6:])['choices']:
                            partial += choice['delta'].get('content') or ''
                        if not ended and len(partial) >= 96:
                            process.terminate()
                            ended = True
                except (http.client.IncompleteRead, ConnectionResetError):
                    if not ended:
                        raise
                assert ended and process.wait(timeout=30) == 0
        assert any(s['reply'] for s in self.files['interrupt']['states'])
        with self.server('reopen', 'reply'):
            different = self.ask('changed-seed', changed)
            actual = self.ask('resumed', req)
            again = self.ask('consumed', req)
        with self.server('fresh', 'empty'):
            expected = self.ask('reference', req)
        with self.server('fresh-seed', 'empty-new-seed'):
            other = self.ask('reference-seed', changed)
        n = expected['timing']['prompt_tokens']
        assert actual['timing']['cached_tokens'] == n
        assert max(r['timing']['cached_tokens'] for r in (different, again)) < n
        assert not expected['timing']['cached_tokens'] and not other['timing']['cached_tokens']
        assert matching([expected, actual, again]) and matching([different, other])
        content = actual['choice']['message']['content']
        assert content.startswith(partial) and len(content) > len(partial)
        assert not any(s['reply'] for s in self.files['reopen']['states'])
        assert (self.out / 'log/reopen.log').read_text().count('[cache] resuming at ') == 1
        print('PASS resume', len(partial), 'characters delivered before shutdown, full length', len(content))

    def report(self):
        (self.out / 'results.json').write_text(json.dumps(dict(policy=self.a.mode, binaries=self.binaries,
            rows=self.rows, health=self.health, snapshots=self.files), indent=2, allow_nan=False) + '\n')


def main():
    if not __debug__:
        raise SystemExit('enable Python assertions')
    p = argparse.ArgumentParser(description=__doc__)
    for field in ('engine', 'weights', 'tokenizer', 'out'):
        p.add_argument('--' + field, type=Path, required=True)
    p.add_argument('--mode', choices=('0','24','48','mixed'))
    p.add_argument('--suite', choices=('chat', 'coexist', 'resume'), default='chat')
    p.add_argument('--draft', type=Path)
    p.add_argument('--vision', type=Path)
    p.add_argument('--previous', type=Path)
    p.add_argument('--ctx', type=int, default=65536)
    p.add_argument('--port', type=int, default=9181)
    p.add_argument('--explicit-cold', action='store_true')
    args = p.parse_args()
    assert args.suite == 'coexist' or args.mode
    assert args.port > 1023 and args.ctx >= 4096 and not args.out.exists()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as where:
        test = Test(args, Path(where))
        try:
            getattr(test, args.suite)()
        finally:
            test.report()
        (args.out / 'PASSED').write_text('ok\n')


if __name__ == '__main__':
    main()
