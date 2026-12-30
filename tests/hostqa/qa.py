"""Request-behaviour probes of the real server (main.cpp, http_server.h, n2_prefix_cache.h, slot_queue.h, state_store.h) over a host stub.

tests/hostqa/build.sh && python3 tests/hostqa/qa.py [GROUP...] [--bin srv_plain|srv_tsan|srv_asan] [--jobs N]

No GPU and no model. Linux only (signals, file modes, socket buffers). Every server is a child process on a free loopback port. This says
nothing about CUDA or HIP execution. All prompts are made up. Everything written goes to a private build/hostqa/run_* directory, which is
removed at the end together with any server still running, also after an error, Ctrl-C or SIGTERM. Without a GROUP all of them run, two at
a time by default. A group takes up to 1 GB of RAM, with ThreadSanitizer 2 GB or more, so use --jobs 1 on a small or busy machine."""
import atexit, glob, json, os, random, re, shutil, signal, socket, subprocess, sys, tempfile, threading, time
if not sys.platform.startswith("linux"): sys.exit("tests/hostqa needs Linux")
HERE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../build/hostqa"))
BIN = sys.argv[sys.argv.index("--bin") + 1] if "--bin" in sys.argv else "srv_plain"
if __name__ == "__main__" and not os.path.exists(f"{HERE}/{BIN}"): sys.exit(f"{HERE}/{BIN} is missing, run tests/hostqa/build.sh first")
RUN = tempfile.mkdtemp(dir=HERE, prefix="run_"); running = set(); fails = []
def tidy():
    for p in list(running): p.kill(); p.wait()
    for p, ds, _ in os.walk(RUN):       # a probe may have been cut off while a directory was read-only
        for d in ds:
            if not os.path.islink(os.path.join(p, d)): os.chmod(os.path.join(p, d), 0o700)
    shutil.rmtree(RUN, ignore_errors=True)
atexit.register(tidy); signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
# The servers see no other variable of the caller, and a home without any models or settings.
ENV = {k: os.environ[k] for k in ("PATH", "LD_LIBRARY_PATH") if k in os.environ} | dict(HOME=RUN, TMPDIR=RUN, LC_ALL="C.UTF-8", TSAN_OPTIONS="exitcode=66")
def check(ok, what, extra=""):
    print(("ok    " if ok else "FAIL  ") + what + (f"  [{extra}]" if extra else ""), flush=True)
    if not ok: fails.append(what)

class Server:
    def __init__(self, *args, env=None, ctx=4096):
        for attempt in range(3):            # another process may take the free port first
            with socket.socket() as s: s.bind(("127.0.0.1", 0)); self.port = s.getsockname()[1]
            self.log = tempfile.NamedTemporaryFile("w+", dir=RUN, prefix="log_", suffix=".txt", delete=False)
            self.p = subprocess.Popen([f"{HERE}/{BIN}", "--serve", "--no-browser", "--port", str(self.port), "--ctx", str(ctx), "--weights", f"{HERE}/weights.bin",
                "--tokenizer", f"{HERE}/tok.json", *map(str, args)], stdin=subprocess.DEVNULL, stdout=self.log, stderr=self.log, env=ENV | (env or {}), cwd=RUN); running.add(self.p)
            for _ in range(600):
                if "Server Ready!" in self.text(): self.health(); return
                if self.p.poll() is not None: break
                time.sleep(0.05)
            else: raise RuntimeError("server did not start")
            if "already in use" not in self.text(): break
        raise RuntimeError("server died: " + self.text())
    def health(self): return json.loads(raw(self.port, "GET", "/health")[1])
    def text(self): return open(self.log.name, errors="replace").read()
    def wait(self, busy=None, queued=None, timeout=20):
        end = time.time() + timeout
        while time.time() < end:
            h = self.health()
            if (busy is None or h["busy_slots"] == busy) and (queued is None or h["queued_requests"] == queued): return True
            time.sleep(0.01)
        return False
    def term(self, timeout=40):
        t = time.time(); self.p.send_signal(signal.SIGTERM)
        if BIN == "srv_tsan":       # ThreadSanitizer delays the handler until accept() returns, so a server with one slot needs a new connection
            time.sleep(.3)
            try: socket.create_connection(("127.0.0.1", self.port), 1).close()
            except OSError: pass
        try: rc = self.p.wait(timeout)
        except subprocess.TimeoutExpired: self.p.kill(); self.p.wait(); rc = "TIMEOUT"
        return rc, time.time() - t
    def close(self):
        if self.p.poll() is None: self.p.kill()
        self.p.wait(); running.discard(self.p); t = self.text(); self.log.close(); os.unlink(self.log.name)
        for bad in ("ENGINE SHARED", "STUB: STALE", "allocation after startup", "ThreadSanitizer", "AddressSanitizer", "runtime error:"):
            if bad in t: check(False, "server log is clean", bad + "\n" + t[max(0, t.find(bad)-200):t.find(bad)+3000])
        return t

def open_req(port, body, method="POST", path="/v1/chat/completions"):
    b = json.dumps(body).encode() if body is not None else b""
    s = socket.create_connection(("127.0.0.1", port), 60)
    s.sendall(f"{method} {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {len(b)}\r\n\r\n".encode() + b)
    return s
def drain(s):
    out = []
    while True:
        try: d = s.recv(65536)
        except ConnectionError: break
        if not d: break
        out.append(d)
    s.close(); return b"".join(out)
def raw(port, method, path, body=None):
    r = drain(open_req(port, body, method, path)); h, _, b = r.partition(b"\r\n\r\n"); return h, b
def msg(user, system="You are Neutrino. sys", **kw):
    m = ([{"role": "system", "content": system}] if system else []) + (user if isinstance(user, list) else [{"role": "user", "content": user}])
    return dict({"messages": m, "temperature": 0}, **kw)
def parse(rawb):
    """(text, reasoning, calls, finish, done, usage/timings, events)"""
    h, _, b = rawb.partition(b"\r\n\r\n")
    r = {"status": h.split(b"\r\n")[0].decode() if h else "", "text": "", "think": "", "calls": [], "finish": None, "done": False, "ids": set(), "cached": None, "err": None}
    if b"event-stream" in h:
        for l in b.decode().split("\n"):
            if l == "data: [DONE]": r["done"] = True
            elif l.startswith("data: "):
                e = json.loads(l[6:])
                if "error" in e: r["err"] = e["error"]["message"]; continue
                r["ids"].add(e["id"])
                if "timings" in e: r["cached"] = e["timings"]["cached_tokens"]
                for c in e["choices"]:
                    r["text"] += c["delta"].get("content") or ""; r["think"] += c["delta"].get("reasoning_content") or ""
                    r["calls"] += [t["function"] for t in c["delta"].get("tool_calls", [])]; r["finish"] = c["finish_reason"] or r["finish"]
    elif b:
        e = json.loads(b)
        if "error" in e: r["err"] = e["error"]; return r
        m = e["choices"][0]["message"]
        r.update(text=m["content"] or "", think=m.get("reasoning_content", ""), calls=[t["function"] for t in m.get("tool_calls", [])], finish=e["choices"][0]["finish_reason"], done=True, ids={e["id"]}, cached=e["timings"]["cached_tokens"])
    return r
def ask(port, body): return parse(drain(open_req(port, body)))
def key(r): return (r["text"], r["think"], json.dumps(r["calls"]), r["finish"])
def par(fs, most=None):
    """Runs all at once, or at most so many at a time. An exception is returned as the result."""
    out = [None] * len(fs); gate = threading.Semaphore(most or len(fs))
    def go(i):
        with gate:
            try: out[i] = fs[i]()
            except Exception as e: out[i] = e
    ts = [threading.Thread(target=go, args=(i,), daemon=True) for i in range(len(fs))]       # an interrupted run does not wait for them
    [t.start() for t in ts]; [t.join() for t in ts]
    return out
PNG = lambda c: __import__("base64").b64encode(png(c)).decode()
def png(c, w=80, h=80):
    import zlib, struct
    ch = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    return b"\x89PNG\r\n\x1a\n" + ch(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + ch(b"IDAT", zlib.compress((b"\0" + bytes(c) * w) * h)) + ch(b"IEND", b"")

def mixed(n, rnd):
    """Request bodies covering stream/non-stream, greedy/seeded, thinking, tools, JSON, stop, images, multi-turn."""
    out = []
    for i in range(n):
        u = f"req {i} " + "".join(rnd.choice("abcdefgh ") for _ in range(rnd.choice([5, 80, 700]))) + f" @len={rnd.choice([20, 60, 150])}; @slow={rnd.choice([0, 300, 1500])};"
        kw = dict(stream=bool(i % 2), reasoning_effort=rnd.choice(["none", "medium"]))
        if i % 3 == 1: kw.update(temperature=0.8, seed=i)
        t = [{"role": "user", "content": u}]
        if i % 7 == 2: t = [{"role": "user", "content": f"early {i % 3}"}, {"role": "assistant", "content": "prev"}] + t
        if i % 8 == 3:
            nm = f"tool_{i}"; kw.update(tools=[{"type": "function", "function": {"name": nm, "parameters": {"type": "object", "properties": {"k": {"enum": [f"v{i}", f"w{i}"]}}, "required": ["k"], "additionalProperties": False}}}], tool_choice="required")
        if i % 8 == 5: kw.update(response_format={"type": "json_schema", "json_schema": {"schema": {"enum": [f"only{i}", f"or{i}"]}}})
        if i % 9 == 4: kw.update(stop=["ab", "q"])
        if i % 5 == 0: t[-1] = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + PNG((i * 9 % 256, 3, 7))}}, {"type": "text", "text": u}]}
        out.append(msg(t, system=f"You are Neutrino. shared {'x' * 400} {i % 2}", **kw))
    return out

VIS = ["--vision", "stub", "--image-tokens", "64"]
def tmpdir(): return tempfile.mkdtemp(dir=RUN, prefix="cache_")
def replies(d): return [os.path.join(p, f) for p, _, fs in os.walk(d) for f in fs if f.endswith(".reply.n2state")]
def disk(d): return sum(os.path.getsize(os.path.join(p, f)) for p, _, fs in os.walk(d) for f in fs)
def resumed(log): return log.count("[cache] resuming at")

def g_reasoning_budget():
    """Each ASCII byte is one token here. The stub ends a thought naturally after 12."""
    if not __debug__:
        raise RuntimeError("reasoning budget checks require assertions")
    field, alias = "reasoning_budget_tokens", "thinking_budget_tokens"

    def probe(s, body, count, finish="stop"):
        wire = drain(open_req(s.port, body))
        r = parse(wire)
        assert r["status"] == "HTTP/1.1 200 OK" and r["done"] and not r["err"] and r["finish"] == finish, (body, r)
        data = wire.partition(b"\r\n\r\n")[2]
        if body.get("stream"):
            events = [json.loads(l[6:]) for l in data.splitlines() if l.startswith(b"data: {")]
            assert events[-1]["choices"] == [] and not any("usage" in e for e in events[:-1])
            assert events[-2]["choices"][0]["finish_reason"] == finish and data.rstrip().endswith(b"data: [DONE]")
            usage = events[-1]["usage"]
        else:
            usage = json.loads(data)["usage"]
        n = len(r["think"])
        assert n == count, (body, r)
        assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
        assert usage["prompt_tokens_details"]["cached_tokens"] == r["cached"]
        if body.get(field, body.get(alias, -1)) < 0:
            assert "completion_tokens_details" not in usage, usage
        else:
            used = usage.get("completion_tokens_details", {}).get("reasoning_tokens")
            assert type(used) is int and used == n, usage
        if finish == "length":
            assert usage["completion_tokens"] == body.get("max_completion_tokens", body.get("max_tokens")), usage
        elif "stop" in body:
            # Stop on the very first answer bytes. The stop itself is counted but never returned.
            assert not r["text"] and usage["completion_tokens"] == n + 5 + len(body["stop"]), (r, usage)
        else:
            # The two generated messages use six framing tokens. With thinking off the prompt supplies the answer header.
            assert r["text"] and usage["completion_tokens"] == n + len(r["text"]) + (6 if n else 1), (r, usage)
        return key(r)

    s = Server("--slots", 1, ctx=512)
    try:
        results = []
        for stream in (False, True):
            base = msg("hello @len=9;", stream=stream, stream_options={"include_usage": True})
            natural = probe(s, base, 12)
            for budget in (-1, 12, 2147483647):
                assert probe(s, {**base, field: budget}, 12) == natural
            disabled = dict(base, chat_template_kwargs={"enable_thinking": False})
            off = probe(s, disabled, 0)
            assert probe(s, {**base, field: 0}, 0) == probe(s, {**disabled, field: 5}, 0) == off
            capped = {n: probe(s, {**base, field: n}, n) for n in (1, 5)}
            for n, result in capped.items():
                assert result[1] == natural[1][:n] and probe(s, {**base, alias: n}, n) == result
            assert probe(s, {**base, field: 5, alias: 1}, 5) == capped[5]
            check(True, f"reasoning cap, natural end, alias priority, usage and disabled thinking (stream={stream})")
            prior = [{"role": "user", "content": "earlier"},
                     {"role": "assistant", "content": "yes", "reasoning_content": "already finished"}]
            probe(s, {**base, field: 5, "messages": [base["messages"][0], *prior, base["messages"][-1]]}, 5)
            stopped = probe(s, {**base, field: 5, "stop": capped[5][0][:3]}, 5)
            check(stopped[1] == capped[5][1], f"only current reasoning counts and survives a stop at the answer (stream={stream})")
            # A 16-token limit leaves eight answer tokens once the five opening/switch tokens have been counted.
            short = probe(s, {**base, field: 99, "max_tokens": 16}, 3, "length")
            assert probe(s, {**base, field: 99, "max_tokens": 1, "max_completion_tokens": 16}, 3, "length") == short
            tiny = probe(s, {**base, field: 99, "max_tokens": 1}, 0, "length")
            old = probe(s, dict(base, max_tokens=8), 6, "length")
            check(len(short[0]) == 8 and len(tiny[0]) == 1 and not old[0],
                  f"only positive budgets reserve answer space within max_tokens (stream={stream})")
            results.append((natural, off, capped, short, tiny, old))
            for name in (field, alias):
                for bad in (None, True, False, -2, 1.5, 5.0, "5", [], {}, 2147483648):
                    head, data = raw(s.port, "POST", "/v1/chat/completions", {**base, name: bad})
                    assert head.startswith(b"HTTP/1.1 400 ") and b"application/json" in head, (name, bad, head)
                    assert json.loads(data)["error"]["type"] == "invalid_request_error" and b'"usage"' not in data
            check(True, f"invalid budgets rejected before any stream starts (stream={stream})")
        check(results[0] == results[1], "streaming matches non-streaming for legacy, capped and tiny replies")
        wire = drain(open_req(s.port, msg("hello @len=9;", stream=True, reasoning_budget_tokens=5)))
        r = parse(wire)
        check(r["done"] and key(r) == capped[5] and b'"usage"' not in wire, "usage remains opt-in for streaming")

        # Leave only one or two tokens by filling the context, without a tiny requested cap.
        def near_end(pad):
            body = msg("x" * pad + "hi @len=40;", reasoning_budget_tokens=5, max_tokens=128)
            return json.loads(raw(s.port, "POST", "/v1/chat/completions", body)[1])
        ctx = s.health()["max_seq"]
        free = ctx - near_end(0)["usage"]["prompt_tokens"]
        for room in (1, 2):
            reply = near_end(free - room)
            choice, usage = reply["choices"][0], reply["usage"]
            assert choice["finish_reason"] == "length" and choice["message"]["content"] and not choice["message"].get("reasoning_content"), reply
            assert usage["completion_tokens_details"]["reasoning_tokens"] == 0 and usage["total_tokens"] <= ctx, usage
        check(True, "the context limit also leaves room for answer text")
    finally:
        s.close()

    # Quit during a seeded thought. A different cap may reuse the prompt, never the sampled continuation.
    d = tmpdir()
    base = msg("retry @slow=40000; @len=14;", temperature=.7, seed=33)
    saved = {**base, field: 9}
    ref = Server("--slots", 1)
    try:
        expected = probe(ref, saved, 9)
    finally:
        ref.close()
    rc, _, cut, _ = interrupt(2, d, [dict(saved, stream=True)], nap=.18)
    assert rc == 0 and len(replies(d)) == 1 and not cut[0]["done"] and 0 < len(cut[0]["think"]) < 9, cut
    s = Server("--slots", 2, "--cache-dir", d)
    try:
        probe(s, {**base, field: 1}, 1)
        assert not resumed(s.text()) and len(replies(d)) == 1
        result = probe(s, {**base, alias: 9}, 9)
        check(resumed(s.text()) == 1 and not replies(d) and result == expected,
              "only the original reasoning cap resumes the seeded reply, including its thought count")
    finally:
        s.close()
        shutil.rmtree(d)

def g_identity():
    """Only a successful opt-out acknowledges the flag, including on a cache hit."""
    if not __debug__:
        raise RuntimeError("identity checks require assertions")
    s = Server("--slots", 1, "--cache-dir", tmpdir())
    base = msg("Hi", system="Be brief.", max_tokens=32)
    field = "default_identity_added"
    on = {"chat_template_kwargs": {"enable_thinking": True, "add_default_identity": True}}
    off = {"chat_template_kwargs": {"enable_thinking": True, "add_default_identity": False}}

    def probe(body, opted_out, pending=None):
        wire = drain(pending if pending is not None else open_req(s.port, body))
        r = parse(wire)
        assert r["status"] == "HTTP/1.1 200 OK" and r["done"] and not r["err"], r
        payload = wire.partition(b"\r\n\r\n")[2]
        if body.get("stream"):
            events = [json.loads(line[6:]) for line in payload.splitlines() if line.startswith(b"data: {")]
            assert events[-1]["choices"] == [] and not any("usage" in e for e in events[:-1])
            usage = events[-1]["usage"]
        else:
            usage = json.loads(payload)["usage"]
        details = usage["prompt_tokens_details"]
        assert set(usage) == {"prompt_tokens", "completion_tokens", "total_tokens", "prompt_tokens_details"}
        assert details["cached_tokens"] == r["cached"]
        assert wire.count(field.encode()) == int(opted_out)
        if opted_out:
            assert set(details) == {"cached_tokens", field} and details[field] is False, details
        else:
            assert set(details) == {"cached_tokens"}, details
        return key(r), usage["prompt_tokens"], r["cached"]

    try:
        for stream in (False, True):
            b = dict(base, stream=stream, stream_options={"include_usage": True})
            legacy = probe(b, False)
            enabled = probe({**b, **on}, False)
            disabled = probe({**b, **off}, True)
            repeat = probe({**b, **off}, True)
            if not stream:  # first opt-out shares only the system role and text markers
                assert disabled[2] <= 2
            # The synthetic tokenizer uses one token per ordinary byte.
            check(legacy[:2] == enabled[:2] and enabled[2] == enabled[1] - 1 and
                  legacy[1] - disabled[1] == len("You are Neutrino-2, a model by Fermion Research.\n\n") and
                  disabled[:2] == repeat[:2] and repeat[2] == repeat[1] - 1,
                  f"identity prompt length, usage and cache hits (stream={stream})")
            for value in (None, 0, 1, 0.5, "false", "true", "", [], {}):
                request = dict(b, chat_template_kwargs={"add_default_identity": value})
                head, data = raw(s.port, "POST", "/v1/chat/completions", request)
                assert head.startswith(b"HTTP/1.1 400 ") and b"application/json" in head, (value, head)
                error = json.loads(data)["error"]
                assert error["type"] == "invalid_request_error" and "chat_template_kwargs.add_default_identity" in error["message"]
                assert field.encode() not in data and b'"usage"' not in data
            check(True, f"non-boolean identity values, including null, rejected before streaming (stream={stream})")
        # Caller-supplied identity can make the rendered tokens identical in both modes.
        same = msg("Hi", system="Neutrino", max_tokens=24)
        a = probe({**same, **off}, True)
        b = probe(same, False)
        check(a[:2] == b[:2] and b[2] == b[1] - 1,
              "acknowledgment follows the current request even for identical prompts")
        wire = drain(open_req(s.port, dict(base, stream=True, **off)))
        check(parse(wire)["done"] and b'"usage"' not in wire and field.encode() not in wire,
              "no usage or acknowledgment on streams without include_usage")
        for stream in (False, True):
            bad = msg("@throw=1;", system="", stream=stream, stream_options={"include_usage": True}, **off)
            wire = drain(open_req(s.port, bad))
            check(parse(wire)["err"] and field.encode() not in wire and b'"usage"' not in wire,
                  f"failed opt-out has no acknowledgment (stream={stream})")
    finally:
        s.close()

    # Two active slots plus queued callers. The stub's generated text depends on
    # every rendered token, so a stale prefix changes more than the token count.
    common = msg("reply @slow=3000; @len=20;", system="Be brief.", max_tokens=48)
    s = Server("--slots", 1, "--checkpoints", 0)
    try:
        expected = [probe({**common, **mode}, mode is off)[:2] for mode in (on, off)]
        assert expected[0][0] != expected[1][0]
    finally:
        s.close()
    s = Server("--slots", 2, "--cache-dir", tmpdir())
    try:
        pending = []
        for i, mode in enumerate((on, off, {}, off, on, {}, off, on)):
            b = dict(common, **mode, stream=bool((i // 2) % 2), stream_options={"include_usage": True})
            pending.append((b, mode is off, open_req(s.port, b)))
        assert s.wait(busy=2, timeout=5)
        for body, disabled, connection in pending:
            assert probe(body, disabled, connection)[:2] == expected[int(disabled)]
        check(s.wait(0, 0), "concurrent mixed identity requests match isolated text, usage and prompt lengths")
    finally:
        s.close()

    # A saved, interrupted opt-out must survive a legacy call without being
    # consumed by it, and can still be resumed by an identical opt-out.
    directory = tmpdir()
    paused = msg("more @slow=6000; @len=140;", system="Be brief.", max_tokens=128)
    rc, _, _, _ = interrupt(1, directory, [{**paused, **off}], nap=.2)
    assert rc == 0 and len(replies(directory)) == 1
    s = Server("--slots", 1, "--cache-dir", directory)
    try:
        probe(paused, False)
        assert not resumed(s.text()) and len(replies(directory)) == 1
        probe({**paused, **off}, True)
        check(resumed(s.text()) == 1 and not replies(directory), "saved replies respect the rendered identity")
    finally:
        s.close()

def overlap(label, *args, rounds=2, n=48):
    """n overlapping requests of every kind must equal their isolated replies."""
    rnd = random.Random(5); bodies = mixed(n, rnd); tmp = tmpdir()
    s = Server("--slots", 1, "--checkpoints", 0, *VIS); ref = [ask(s.port, b) for b in bodies]; s.close()
    check(all(r["done"] and r["finish"] for r in ref) and all(r["calls"] and r["calls"][0]["name"] == f"tool_{i}" for i, r in enumerate(ref) if i % 8 == 3), "references complete, tool calls name their own tool")
    s = Server(*[tmp if a == "TMP" else a for a in args], *VIS)
    for k in range(rounds):
        order = list(range(n)); rnd.shuffle(order); got = par([lambda i=i: ask(s.port, bodies[i]) for i in order])
        bad = [(i, repr(r) if isinstance(r, Exception) else (key(r), key(ref[i]))) for i, r in zip(order, got) if isinstance(r, Exception) or key(r) != key(ref[i])]
        check(not bad, f"{label}, round {k}: {n} overlapping replies equal the isolated ones", f"{len(bad)} differ, {[b[0] for b in bad]} {bad[0]}" if bad else f"reused={sum(r['cached'] or 0 for r in got)}")
        if not bad: check(len({x for r in got for x in r["ids"]}) == n, f"{label}, round {k}: ids are unique")
    check(s.wait(0, 0), f"{label}: all slots idle afterwards"); s.close(); shutil.rmtree(tmp)
def g_overlap1(): overlap("1 slot, disk", "--slots", 1, "--cache-dir", "TMP")
def g_overlap2(): overlap("2 slots, device checkpoints", "--slots", 2)
def g_overlap3(): overlap("3 slots, host checkpoints, draft", "--slots", 3, "--host-checkpoints", "--draft", "stub")
def g_overlap4(): overlap("4 slots, device checkpoints, draft, disk", "--slots", 4, "--draft", "stub", "--cache-dir", "TMP")
def g_overlap8(): overlap("8 slots, disk", "--slots", 8, "--cache-dir", "TMP")

def g_queue():
    done, ts = [], []
    def follow(i, k): r = parse(drain(k)); done.append((i, r["finish"]))
    for slots in (2, 1):
        done.clear(); ts.clear(); s = Server("--slots", slots)
        hold = [open_req(s.port, msg(f"hold {i} @slow=20000; @len=3000;", stream=True)) for i in range(slots)]
        check(s.wait(slots, 0), f"{slots} slot(s): holders own every slot")
        socks = []
        for i in range(6): socks.append(open_req(s.port, msg(f"q{i} @slow=2000; @len=30;", stream=bool(i % 2)))); assert s.wait(slots, i + 1)
        for i in (1, 4): socks[i].close()
        check(s.wait(slots, 4), f"{slots} slot(s): two queued disconnects leave the queue while every slot is busy")
        for i in (0, 2, 3, 5): t = threading.Thread(target=follow, args=(i, socks[i]), daemon=True); t.start(); ts.append(t)
        hold[0].close(); [t.join() for t in ts]
        check([d[0] for d in done] == [0, 2, 3, 5] and all(d[1] == "stop" for d in done), f"{slots} slot(s): one free slot serves the rest in arrival order", str(done))
        [h.close() for h in hold[1:]]; check(s.wait(0, 0, 5), f"{slots} slot(s): active disconnects free their slots"); s.close()
    s = Server("--slots", 2, "--prefill-chunk", 64)
    k = open_req(s.port, msg("@pslow=100000; " + "z" * 3000, system="You are Neutrino @pslow=100000;")); s.wait(1); k.close(); check(s.wait(0, 0, 3), "a disconnect during prefill frees the slot")
    ok = msg("steady @slow=2000; @len=200;", stream=True); ref = ask(s.port, ok)
    a, b = par([lambda: ask(s.port, ok), lambda: ask(s.port, msg("bad @throw=5; @len=100;", stream=True))])
    check(key(a) == key(ref) and b["err"] == "injected failure" and b["done"], "a failed reply reports its error, its neighbour is unaffected")
    check("500" in ask(s.port, msg("bad @throw=5; @len=100;"))["status"], "a plain request that fails gets a 500")
    check(all(key(ask(s.port, ok)) == key(ref) for _ in range(3)), "both slots answer correctly after a failure"); s.close()

def g_cancel():
    """Abandoned prefills and replies, then shorter, longer and edited prompts. Every completed one must equal a fresh read."""
    for label, args, seed in (("device checkpoints, draft", ["--draft", "stub"], 1), ("host checkpoints, draft, disk", ["--draft", "stub", "--host-checkpoints", "--cache-dir", "TMP"], 2), ("no checkpoints", ["--checkpoints", 0], 3), ("device checkpoints, 1 slot", ["--draft", "stub", "ONE"], 4)):
        rnd = random.Random(seed); tmp = tmpdir(); one = "ONE" in args; args = [tmp if a == "TMP" else a for a in args if a != "ONE"]
        s, f = par([lambda: Server("--slots", 1 if one else 2, *args, ctx=16384), lambda: Server("--slots", 1, "--checkpoints", 0, ctx=16384)])
        texts = ["".join(rnd.choice("abcdefgh ") for _ in range(12000)) for _ in range(2)]; bad = []; n = cut = reused = 0; t0 = time.time()
        while time.time() - t0 < (12 if BIN == "srv_plain" else 25):
            t = rnd.choice(texts); size = rnd.choice([3, 40, 900, 1100, 3000, 9000, 9300, 11900]); u = t[:size]
            if rnd.random() < .3: at = rnd.randrange(size); u = u[:at] + "Q" + u[at + 1:]
            b = msg(u + " @len=12;", system="You are Neutrino. " + t[:rnd.choice([0, 300, 1500])], stream=True)
            if rnd.random() < .45:
                b["messages"][0]["content"] += " @pslow=4000; @slow=1500;"; b["messages"][-1]["content"] += " @len=900;" if rnd.random() < .5 else ""
                k = open_req(s.port, b); time.sleep(rnd.choice([.002, .01, .03, .08])); k.close(); cut += 1; continue
            r, w = par([lambda: ask(s.port, b), lambda: ask(f.port, b)]); n += 1
            if isinstance(r, Exception) or key(r) != key(w): bad.append((n, size, r, w))
            else: reused += r["cached"]
        check(not bad and n > 20 and (reused or "--checkpoints" in args), f"{label}: {n} replies among {cut} abandoned ones equal a fresh read", str(bad[:1]) if bad else f"reused={reused}")
        check(s.wait(0, 0, 10), f"{label}: no slot stays busy"); s.close(); f.close(); shutil.rmtree(tmp)

def interrupt(slots, d, bodies, *args, env=None, nap=.4, ctx=4096):
    """Starts the bodies in order, waits until each holds a slot, then SIGTERM."""
    s = Server("--slots", slots, "--cache-dir", d, *args, env=env, ctx=ctx); ks = []
    for i, b in enumerate(bodies): ks.append(open_req(s.port, b)); s.wait(min(i + 1, slots))
    time.sleep(nap); rc, dt = s.term(); out = [parse(drain(k)) for k in ks]; return rc, dt, out, s.close()

def g_keys():
    """An unfinished reply may only be continued by the same prompt, pictures and reply options."""
    base = msg("tale @slow=8000; @len=300;", temperature=.7, seed=3, max_tokens=280)
    tool = lambda n: [{"type": "function", "function": {"name": n, "parameters": {"type": "object", "properties": {}}}}]
    other = {"seed": dict(seed=4), "seed low 32 bits": dict(seed=3 + 2**32), "no seed": dict(seed=None), "temperature": dict(temperature=.8), "top_p": dict(top_p=.5), "top_k": dict(top_k=5), "penalty": dict(repetition_penalty=1.5),
             "max_tokens": dict(max_tokens=281), "stop": dict(stop=["zzzz"]), "response_format": dict(response_format={"type": "json_object"}), "parallel": dict(parallel_tool_calls=False)}
    ref = Server("--slots", 2, "--checkpoints", 0, *VIS); want = ask(ref.port, base)
    def one(name):
        d = tmpdir(); rc, _, _, _ = interrupt(2, d, [base]); s = Server("--slots", 2, "--cache-dir", d); b = {**base, **other[name]}
        r = ask(s.port, b); early = resumed(s.text()); left = len(replies(d)); r2 = ask(s.port, base); late = resumed(s.text()); s.close(); shutil.rmtree(d)
        ok = not early and left == 1 and late == 1 and key(r2) == key(want) and (name == "no seed" or key(r) == key(ask(ref.port, b)))
        check(ok, f"another {name} does not continue the reply, the same options do", f"resumed={early},{late} left={left}")
    names = list(other)
    for i in range(0, len(names), 4): [check(False, "case ran", repr(e)) for e in par([lambda n=n: one(n) for n in names[i:i + 4]]) if isinstance(e, Exception)]
    # Equal prompts in both slots, continued in reverse order.
    d = tmpdir(); two = [{**base, "seed": i} for i in (7, 8)]; interrupt(2, d, two); s = Server("--slots", 2, "--cache-dir", d); left = [len(replies(d))]; ok = True
    for b in reversed(two): ok &= key(ask(s.port, b)) == key(ask(ref.port, b)); left.append(len(replies(d)))
    check(ok and left == [2, 1, 0] and resumed(s.text()) == 2, "two seeds of one prompt resume in reverse order", f"left={left}"); s.close(); shutil.rmtree(d)
    # Another picture of the same size in the same place.
    pic = lambda c: {**base, "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + PNG(c)}}, {"type": "text", "text": "tale @slow=8000; @len=300;"}]}]}
    d = tmpdir(); interrupt(2, d, [pic((1, 2, 3))], *VIS); s = Server("--slots", 2, "--cache-dir", d, *VIS); a = ask(s.port, pic((1, 2, 4))); e = resumed(s.text()); b = ask(s.port, pic((1, 2, 3)))
    check(e == 0 and resumed(s.text()) == 1 and key(a) == key(ask(ref.port, pic((1, 2, 4)))) and key(b) == key(ask(ref.port, pic((1, 2, 3)))), "another picture does not continue the reply, the same one does", f"resumed={e},{resumed(s.text())}"); s.close(); shutil.rmtree(d)
    # Damaged data: answer from scratch and never crash.
    for what in ("everything after the header", "the sampler state only"):
        d = tmpdir(); interrupt(2, d, [base]); f = replies(d)[0]; data = bytearray(open(f, "rb").read()); h = len(data)
        if what.startswith("every"):
            for i in range(65536 if h > 65536 else h // 2, h, 997): data[i] ^= 255
        else: i = data.find(b" ", 4096); i = next(m.start() for m in re.finditer(rb"\d{6,} \d+ \d{6,} \d{6,} ", data)); data[i] = ord("x")
        open(f, "wb").write(data); s = Server("--slots", 2, "--cache-dir", d); r = ask(s.port, base); check(key(r) == key(want) and not resumed(s.text()) and s.p.poll() is None, f"a file with damage to {what} is not continued", f"left={len(replies(d))}"); s.close(); shutil.rmtree(d)
    ref.close()

def g_stop():
    """SIGTERM with a healthy reader, idle and half-sent requests, a queued one, and other clients."""
    body = msg("story @slow=10000; @len=900;", stream=True, temperature=.7, seed=3); s = Server("--slots", 1); want = ask(s.port, body); s.close()
    def case(slots):
        d = tmpdir(); s = Server("--slots", slots, "--cache-dir", d); ks = [open_req(s.port, dict(body, seed=3 + i)) for i in range(slots)]; s.wait(slots)
        queued = open_req(s.port, msg("waits")); s.wait(slots, 1); part = []
        th = threading.Thread(target=lambda: part.extend(par([lambda k=k: parse(drain(k)) for k in [*ks, queued]]))); th.start()
        frag = []
        for data in (b"", b"POST /v1/chat/completions HTTP/1.1\r\nContent-Le", b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 100\r\n\r\n{"): k = socket.create_connection(("127.0.0.1", s.port)); k.sendall(data); frag.append(k)
        time.sleep(1.2); rc, dt = s.term(); th.join(); s.close(); left = len(replies(d))
        check(rc == 0 and dt < 3, f"--slots {slots}: clean exit despite stalled requests", f"rc={rc} {dt:.2f}s"); check(not any(p["done"] for p in part), f"--slots {slots}: cut and queued requests do not claim completion")
        s = Server("--slots", slots, "--cache-dir", d); r = ask(s.port, body); check(left == slots and resumed(s.text()) == 1 and key(r) == key(want), f"--slots {slots}: the reply resumes and equals the uninterrupted one", f"files={left}")
        s.close(); [k.close() for k in frag]; shutil.rmtree(d)
    def prefill():
        d = tmpdir(); b = [msg("@pslow=30000; " + c * 3500, system=f"You are Neutrino {c} @pslow=30000;") for c in "xy"]
        rc, dt, _, _ = interrupt(2, d, b, "--prefill-chunk", 64, nap=1.2); s = Server("--slots", 2, "--cache-dir", d); r = [ask(s.port, x) for x in b]; s.close(); shutil.rmtree(d)
        check(rc == 0 and all(x["cached"] >= 1024 for x in r), "two interrupted prompts go on from disk after a restart", f"rc={rc} {dt:.2f}s cached={[x['cached'] for x in r]}")
    def crowd():
        s = Server("--slots", 2); stop = []
        def poll():
            while not stop:
                try: raw(s.port, "GET", "/health")
                except OSError: pass
        ts = [threading.Thread(target=poll) for _ in range(4)]; [t.start() for t in ts]
        ks = [open_req(s.port, msg(f"c{i} @slow=5000; @len=2000;", stream=bool(i % 2))) for i in range(20)]; s.wait(2, 18); rc, dt = s.term(); stop.append(1); [t.join() for t in ts]; [drain(k) for k in ks]; s.close()
        check(rc == 0 and dt < 5, "exit is prompt with 2 running, 18 queued and 4 polling clients", f"rc={rc} {dt:.2f}s")
    def lost():
        s = Server("--slots", 2); a = open_req(s.port, msg("n @slow=5000; @len=2000;", stream=True)); s.wait(1); r = ask(s.port, msg("g @lose=5;"))
        try: rc = s.p.wait(10)
        except subprocess.TimeoutExpired: rc = "TIMEOUT"
        drain(a); s.close(); check(rc == 1 and "500" in r["status"], "a lost GPU context ends the process with an error", f"rc={rc} {r['status']}")
    for e in par([lambda: case(1), lambda: case(2), prefill, crowd, lost]):
        if isinstance(e, Exception): check(False, "case ran", repr(e))

def g_stall():
    """A reply file from a periodic save exists, and the client is still connected, when SIGTERM arrives."""
    def saving(slots, us=400000):
        n = f"--slots {slots}, reader during a slow save, {us / 1e6} s per read-back"; d = tmpdir(); body = msg("story @slow=20000; @len=900;", stream=True, temperature=.7, seed=3)
        s = Server("--slots", slots, "--cache-dir", d, "--checkpoints", 0, env={"N2_STUB_COPY_US": str(us), "N2_STUB_INTERVAL": "1"}); k = open_req(s.port, body); part = []
        th = threading.Thread(target=lambda: part.append(parse(drain(k)))); th.start(); time.sleep(1.8); rc, dt = s.term(); th.join(); log = s.close(); left = len(replies(d))
        s = Server("--slots", slots, "--cache-dir", d); ask(s.port, body); ok = resumed(s.text()); s.close(); shutil.rmtree(d)
        check(rc == 0 and log.count("mid-reply") and left == 1 and ok == 1, f"{n}: the reply can be resumed", f"rc={rc} {dt:.1f}s saves={log.count('mid-reply')} files={left} resumed={ok}")
    size = 25000      # about 6 MB, the kernel takes 2.5 MB before send() blocks
    story = msg(f"story @slow=60; @len={size};", stream=True, temperature=.7, seed=3); want = []
    def whole(): s = Server("--slots", 1, ctx=65536); want.append(ask(s.port, story)); s.close()
    ref = threading.Thread(target=whole, daemon=True); ref.start()
    def full(r): ref.join(); return r["done"] and r["finish"] == want[0]["finish"] and len(r["text"]) == size and key(r) == key(want[0])
    def stalled(slots, d):
        """A server whose client asked for a long stream and does not read, once send() blocks and a reply file exists."""
        s = Server("--slots", slots, "--cache-dir", d, env={"N2_STUB_INTERVAL": "1"}, ctx=65536); k = socket.socket(); k.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096); k.connect(("127.0.0.1", s.port)); b = json.dumps(story).encode()
        k.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(b) + b); size, t0 = -1, time.time()
        while time.time() - t0 < 20:    # blocked once the periodic saves stop growing
            time.sleep(2.5); now = max([os.path.getsize(f) for f in replies(d)], default=0)
            if now and now == size: break
            size = now
        check(len(replies(d)) == 1 and s.health()["busy_slots"] == 1, f"--slots {slots}, paused reader: send blocks with a reply file on disk"); return s, k
    def paused(slots):
        n = f"--slots {slots}, paused reader"; d = tmpdir(); s, k = stalled(slots, d); rc, dt = s.term(); left = len(replies(d)); s.close(); check(rc == 0 and left == 1, f"{n}: clean exit keeps the reply", f"rc={rc} {dt:.1f}s files={left}")
        got = drain(k); part = parse(got[:got.rfind(b"\n\n") + 2])       # what had reached the client
        s = Server("--slots", slots, "--cache-dir", d, ctx=65536); r = ask(s.port, story); ok = resumed(s.text()); after = len(replies(d)); s.close(); shutil.rmtree(d)
        check(full(r) and ok == 1 and after == 0, f"{n}: after a restart the whole text equals the uninterrupted one", f"{len(r['text'])} characters, resumed={ok} files={after}")
        check(not part["done"] and 0 < len(part["text"]) < len(r["text"]) and r["text"].startswith(part["text"]), f"{n}: the first attempt was a true beginning, without a claim to be complete", f"{len(part['text'])} characters")
    def goes_on(slots):
        d = tmpdir(); s, k = stalled(slots, d); r = parse(drain(k)); idle = s.wait(0, 0, 10); after = len(replies(d)); s.close(); shutil.rmtree(d)
        check(full(r) and idle and after == 0, f"--slots {slots}, paused reader: reading on gives the whole text", f"{len(r['text'])} characters, idle={idle} files={after}")
    def gives_up(slots, stop):
        n = f"--slots {slots}, paused reader that disconnects" + " just before SIGTERM" * stop; d = tmpdir(); s, k = stalled(slots, d); k.close(); t0 = time.time(); idle = stop or s.wait(0, 0, 10); dt = time.time() - t0; rc, _ = s.term(); left = len(replies(d)); s.close()
        s = Server("--slots", slots, "--cache-dir", d, ctx=65536); r = ask(s.port, story); ok = resumed(s.text()); s.close(); shutil.rmtree(d)
        check(idle and rc == 0 and left == 0 and ok == 0 and full(r), f"{n}: its reply file is retired and a retry starts afresh", f"idle={idle} {dt:.1f}s rc={rc} files={left} resumed={ok}")
    def left_early(slots):
        d = tmpdir(); s = Server("--slots", slots, "--cache-dir", d, env={"N2_STUB_INTERVAL": "1"}); k = open_req(s.port, msg("story @slow=20000; @len=900;", stream=True)); t0 = time.time()
        while not replies(d) and time.time() - t0 < 10: time.sleep(.02)
        had = len(replies(d)); k.close(); s.wait(0); left = len(replies(d)); s.close(); shutil.rmtree(d); check(had == 1 and left == 0, f"--slots {slots}: a client that really left retires its reply file", f"{had} -> {left}")
    for e in par([lambda: saving(1), lambda: saving(2), lambda: saving(2, 4500000), lambda: paused(1), lambda: paused(2), lambda: goes_on(1), lambda: goes_on(2), lambda: gives_up(1, False), lambda: gives_up(2, False), lambda: gives_up(1, True), lambda: gives_up(2, True), lambda: left_early(1), lambda: left_early(2)], 4):
        if isinstance(e, Exception): check(False, "case ran", repr(e))

def g_disk():
    """--cache-size limits the whole directory whatever --slots was before, and other layouts keep what fits."""
    MB = 2**20; chat = lambda tag, n=1500: msg(f"{tag} " + "k" * n + " @len=5;", system=f"You are Neutrino {tag}")
    def fill(d, slots, cap, n, tag, size=1500):
        s = Server("--slots", slots, "--cache-dir", d, "--cache-size", cap); most = disk(d)
        for i in range(n): ask(s.port, chat(f"{tag}{i}", size)); most = max(most, disk(d))
        s.term(); most = max(most, disk(d)); return most / MB, s.close()
    def held(d): return {k: len(glob.glob(f"{d}/{k}*.n2state")) for k in ("", "slot-0/", "slot-1/", "slot-2/", "slot-3/")}
    def around(cap, order):
        d = tmpdir(); seq = [(n, round(fill(d, n, cap, 14, f"t{j}")[0], 1)) for j, n in enumerate(order)]; shutil.rmtree(d)
        check(all(x[1] <= cap for x in seq), f"--cache-size {cap} limits the directory across --slots {order}", f"most MiB: {seq}"); return seq
    def tiny(): around(24, (4, 2, 1)); around(1, (2, 1)); around(0, (1, 2))
    def there(): seq = around(72, (4, 2, 1, 4)); check(all(x[1] > 36 for x in seq), "and its space is used", str(seq))
    def back(): seq = around(72, (1, 4, 1, 2, 2)); check(all(x[1] > 36 for x in seq), "and its space is used", str(seq))
    def kept():
        d = tmpdir(); a = chat("first"); long = msg("tale @slow=8000; @len=300;", temperature=.7, seed=3)
        s = Server("--slots", 2, "--cache-dir", d); want = ask(s.port, a); ref = ask(s.port, long); s.close(); shutil.rmtree(d); d = tmpdir()
        s = Server("--slots", 2, "--cache-dir", d); ask(s.port, a); s.term(); s.close(); interrupt(2, d, [long]); files = held(d); got = []
        for n in (1, 4, 1):
            _, log = fill(d, n, 4096, 2, f"visit{n}"); got.append("of other --slots settings" in log)
        now = held(d); s = Server("--slots", 2, "--cache-dir", d); r = ask(s.port, a); r2 = ask(s.port, long); log = s.text(); s.close(); shutil.rmtree(d)
        check(all(now[k] >= files[k] for k in files) and all(got), "with enough space nothing is deleted by other layouts", f"{files} -> {now}")
        check(r["cached"] > 1400 and key(r) == key(want) and resumed(log) == 1 and key(r2) == key(ref), "after 2, 1, 4, 1 and 2 slots a chat is reused and an unfinished reply resumes", f"cached={r['cached']} resumed={resumed(log)}")
    def quiet():
        d = tmpdir(); fill(d, 1, 4096, 6, "one"); fill(d, 4, 4096, 6, "four"); had = disk(d); out = []
        for n, cap in ((2, 60), (1, 40), (4, 20), (1, 20)):
            s = Server("--slots", n, "--cache-dir", d, "--cache-size", cap); out.append((n, cap, round(disk(d) / MB, 1))); s.term(); s.close(); out[-1] += (round(disk(d) / MB, 1),)
        shutil.rmtree(d); check(had > 60 * MB and all(x[2] <= x[1] and x[3] <= x[1] for x in out) and out[1][2] > 20, "a smaller limit holds at startup without a single request", f"{had / MB:.1f} MiB, then (slots, limit, started, stopped): {out}")
    def foreign():
        d, away = tmpdir(), tmpdir(); fill(d, 4, 4096, 6, "x"); fill(away, 1, 4096, 1, "y"); real = glob.glob(f"{away}/*.n2state")[0]; own = glob.glob(f"{d}/slot-0/*.n2state")[0]
        os.symlink(away, f"{d}/slot-7"); os.symlink(real, f"{d}/slot-1/00000000000000aa.n2state"); os.makedirs(f"{d}/slot-9"); shutil.copy(real, f"{d}/slot-9"); put = {}
        for f in ("notes.txt", "mine.n2state", "slot-2/mine.n2rows", "slot-2/0123456789abcdef.n2state.bak"): put[f"{d}/{f}"] = b"mine"; open(f"{d}/{f}", "wb").write(b"mine")
        data = bytearray(open(own, "rb").read()); data[9] ^= 255; open(own, "wb").write(data); sizes = lambda p: sorted((f, os.path.getsize(f)) for f in glob.glob(p + "/*")); before = sizes(away), sizes(f"{d}/slot-9")
        for n in (1, 2): _, log = fill(d, n, 0, 1, "z"); check(n == 2 or "removed invalid state file" in log, f"--slots {n} starts beside damaged, foreign and linked files")
        states = [f for k in range(8) if k != 7 for f in glob.glob(f"{d}/slot-{k}/*.n2*") if f not in put and not os.path.islink(f)] + glob.glob(f"{d}/????????????????.*")
        check(not states and before == (sizes(away), sizes(f"{d}/slot-9")) and os.path.islink(f"{d}/slot-7") and os.path.islink(f"{d}/slot-1/00000000000000aa.n2state") and all(open(f, "rb").read() == v for f, v in put.items()),
              "emptying the cache leaves foreign files, links and what they point to", str(states[:3])); shutil.rmtree(d); shutil.rmtree(away)
    def stuck():
        if os.geteuid() == 0: return print("skip  an old layout that cannot be trimmed (root may delete anything)")
        d = tmpdir(); fill(d, 2, 4096, 6, "x"); old = disk(d); [os.chmod(f"{d}/slot-{i}", 0o500) for i in (0, 1)]; cap = int(old / MB) + 12
        most, log = fill(d, 1, cap, 6, "y"); kept = sum(os.path.getsize(f) for f in glob.glob(f"{d}/*.n2*")); [os.chmod(f"{d}/slot-{i}", 0o700) for i in (0, 1)]
        check(most <= cap and kept > 0 and log.count("cannot delete") == 1, "old states that cannot be deleted count, the rest of the limit is used", f"old {old / MB:.1f}, limit {cap}, most {most:.1f}, new {kept / MB:.1f} MiB"); most, log = fill(d, 1, 24, 3, "z"); shutil.rmtree(d)
        check(most <= 24 and "cannot delete" not in log, "once they can be, the limit is met", f"{most:.1f} MiB")
    def too_long():
        d = tmpdir(); s = Server("--slots", 2, "--cache-dir", d, "--cache-size", 20); say = lambda: s.text().count("no room to save")
        for i in range(3): ask(s.port, chat(f"short{i}", 1200))
        short = say(), s.text().count("[cache] saved")
        for i in range(6): ask(s.port, chat(f"long{i}", 3600))
        n = say(); s.term(); log = s.close(); shutil.rmtree(d); line = next((l for l in log.splitlines() if "no room to save" in l), "")
        check(short[0] == 0 and short[1] and n == log.count("no room to save") == 2 and "10 MiB per slot" in line, "chats too long for a slot's share are reported once per slot", f"{short} {n} {line}")
    def unreadable():
        if os.geteuid() == 0: return print("skip  a state without read permission (root may read anything)")
        d = tmpdir(); fill(d, 1, 4096, 3, "x"); f = sorted(glob.glob(f"{d}/*.n2state"))[0]; os.chmod(f, 0); rows = lambda: len(glob.glob(f"{d}/*.n2rows")); had = rows()
        s = Server("--cache-dir", d); s.term(); log = s.close(); line = next((l for l in log.splitlines() if "cannot read the saved state" in l), ""); kept = os.path.exists(f) and rows() >= had
        check(kept and line.count(f) == 1 and "Permission denied" in line and "delete that .n2state file" in line, "a state without read permission stays with all rows, and the log says which it is and what helps", line)
        s = Server("--cache-dir", d); os.unlink(f); ask(s.port, chat("y")); s.term(); s.close(); s = Server("--cache-dir", d); log = s.close(); shutil.rmtree(d)
        check("cannot read" not in log, "deleting it while the server runs settles that", log[-200:])
    def held_reply(slots, stop):
        """The file of a reply can be neither renamed nor deleted when the reply is complete, as if another program had it open on Windows."""
        if os.geteuid() == 0: return print("skip  a reply file that is held (root may delete anything)")
        d = tmpdir(); story = msg("story @slow=8000; @len=400;", stream=True, temperature=.7, seed=3); s = Server("--slots", slots, "--cache-dir", d, env={"N2_STUB_INTERVAL": "1"}); k = open_req(s.port, story); t0 = time.time()
        while not replies(d) and time.time() - t0 < 10: time.sleep(.02)
        where = os.path.dirname((replies(d) + [f"{d}/x"])[0]); os.chmod(where, 0o500); want = parse(drain(k)); s.wait(0); held_now = len(replies(d)); os.chmod(where, 0o700)
        if not stop: [ask(s.port, chat(f"next{i}")) for i in range(2 * slots)]        # every slot saves something
        soon = stop or not replies(d); rc, _ = s.term(); left = len(replies(d)); s.close(); s = Server("--slots", slots, "--cache-dir", d); r = ask(s.port, story); again = resumed(s.text()); s.close(); shutil.rmtree(d)
        check(held_now == 1 and soon and rc == 0 and left == 0 and again == 0 and key(r) == key(want), f"--slots {slots}: a complete reply whose file was held is not replayed after a restart, " + ("deleted at shutdown" if stop else "deleted at a later save"), f"files {held_now} -> {left}, resumed={again}")
    for e in par([tiny, there, back, kept, quiet, foreign, stuck, too_long, unreadable] + [lambda n=n, t=t: held_reply(n, t) for n in (1, 2) for t in (True, False)], 3):
        if isinstance(e, Exception): check(False, "case ran", repr(e))

def g_guard():
    """A second server on a --cache-dir in use ends before it changes anything there, whatever its --slots and --port."""
    def tree(d): return {os.path.join(p, f): (os.stat(os.path.join(p, f)).st_mtime_ns, open(os.path.join(p, f), "rb").read()) for p, _, fs in os.walk(d) for f in fs}
    def second(d, slots, port=None, extra=()):
        try: Server("--slots", slots, "--cache-dir", d, "--cache-size", 0, *extra, *(["--port", port] if port else [])).close(); return "started"
        except RuntimeError as e: return str(e)
    chat = msg("kept " + "k" * 1500 + " @len=5;")
    for first, others in ((2, (1, 4, 2)), (1, (2, 1))):
        d = tmpdir(); s = Server("--slots", first, "--cache-dir", d); want = ask(s.port, chat); s.term(); s.close(); s = Server("--slots", first, "--cache-dir", d)
        for p in {d, d + ("/slot-0" if first > 1 else "")}:       # what the first server could have there in the middle of a save
            for f in ("00000000000000aa.n2state.part", "00000000000000ab.n2rows"): open(f"{p}/{f}", "wb").write(b"unfinished")
        before = tree(d); dirs = sorted(os.listdir(d))
        said = [second(d, n) for n in others] + [second(d, others[0], s.port), second(d, others[0], extra=("--vram-cap", 100))]
        check(all("is being used by another server" in x and "STUB: GPU INIT" not in x for x in said), f"--slots {first} runs: --slots {others} on other ports, the same port or with too little VRAM are refused before the GPU is touched", str([x[-200:] for x in said if "is being used" not in x]))
        check(len(before) > 4 and tree(d) == before and sorted(os.listdir(d)) == dirs, "and no file is changed, although their --cache-size is 0", f"{len(before)} files")
        r = ask(s.port, chat); check(r["cached"] > 1400 and key(r) == key(want), "the first server goes on with its files", str(r["cached"])); rc, _ = s.term(); s.close()
        s = Server("--slots", first, "--cache-dir", d); r = ask(s.port, chat); s.p.kill(); s.p.wait(); s.close(); left = tree(d)
        s = Server("--slots", first, "--cache-dir", d); r2 = ask(s.port, chat); s.close(); shutil.rmtree(d)
        check(rc == 0 and r["cached"] > 1400 and r2["cached"] > 1400 and left, "it can be started again after a normal end and after SIGKILL", f"cached={r['cached']},{r2['cached']}")
    # Overlapping restart: the old server is still saving.
    for n in (1, 2):
        d = tmpdir(); s = Server("--slots", n, "--cache-dir", d, env={"N2_STUB_COPY_US": "150000"}); want = ask(s.port, chat); ended = []; t = threading.Thread(target=lambda: ended.append(s.term()[0])); t.start(); time.sleep(.05); x = second(d, n); saving = not ended
        t.join(); rc = ended[0]; s.close(); s = Server("--slots", n, "--cache-dir", d); r = ask(s.port, chat); s.close(); shutil.rmtree(d)
        check(saving and "may still be shutting down" in x and "STUB: GPU INIT" not in x and rc == 0 and r["cached"] > 1400, f"--slots {n}: a restart that overlaps the last save is refused, the next one finds what it saved", f"saving={saving} rc={rc} cached={r['cached']} {x[-150:]}")
    # An error after the lock, and what does not use the cache.
    d = tmpdir(); x = second(d, 1, extra=("--vram-cap", 100)); s = Server("--slots", 1, "--cache-dir", d); check("STUB: OUT OF VRAM" in x and "another server" not in x, "a failed start reports its own error and leaves the directory free", x[-150:])
    run = lambda *a: subprocess.run([f"{HERE}/{BIN}", "--weights", f"{HERE}/weights.bin", "--tokenizer", f"{HERE}/tok.json", "--ctx", "4096", *a], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=ENV, cwd=RUN, timeout=60, text=True)
    for where in (d, f"{d}/unused"):
        rs = {a[0]: run(*a, "--cache-dir", where) for a in (("--prompt", "hi @len=5;"), ("--cli",), ("--bench",), ("--encode", "hi"), ("--download",))}
        check(all(r.returncode == 0 and "cannot lock" not in r.stdout and "another server" not in r.stdout for r in rs.values()) and not os.path.exists(f"{d}/unused"), "other modes ignore --cache-dir, in use or missing", str({k: (r.returncode, r.stdout[-120:]) for k, r in rs.items() if r.returncode}))
    r = run("--serve", "--kv", "none", "--cache-dir", f"{d}/unused"); check(r.returncode == 1 and "unknown --kv" in r.stdout and not os.path.exists(f"{d}/unused"), "a wrong option is reported before the directory is created", r.stdout[-150:]); s.close()
    if os.geteuid() != 0:
        os.chmod(d, 0o300); s = Server("--slots", 1, "--cache-dir", d); r = [ask(s.port, chat) for _ in range(2)]; s.term(); log = s.close(); os.chmod(d, 0o700)
        check(log.count("cannot lock") == 1 and key(r[1]) == key(want) and glob.glob(f"{d}/*.n2state"), "a directory that cannot be locked gives one warning and is used as before", log[-300:])
        os.chmod(d, 0o500); x = second(d, 1); os.chmod(d, 0o700); check("not writable" in x and "cannot lock" not in x, "a read-only one is reported as such", x[-150:])
    shutil.rmtree(d); a, b = Server("--slots", 1), Server("--slots", 1); x, y = ask(a.port, chat), ask(b.port, chat); logs = a.close() + b.close()
    check(key(x) == key(y) == key(want) and "cannot lock" not in logs, "servers without --cache-dir run side by side")

def g_borrow():
    # A and C share a slot in that order. Keep C busy while B's slot
    # takes a queued retry of A. Only C's disk can have A's checkpoint.
    for condition in ("present", "corrupt", "missing", "replacement", "draft", "same image", "image change"):
        d = tmpdir()
        opts = ["--draft", "stub"] if condition == "draft" else VIS if "image" in condition else []
        s = Server("--slots", 2, "--checkpoints", 1, "--cache-dir", d, *opts)
        a = msg("A" * 1800 + " @len=11;")
        def picture(c):
            return msg([{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + PNG((c, 7, 30))}},
                {"type": "text", "text": "A" * 1800 + " @len=11;"}]}])
        if "image" in condition: a = picture(1)
        b, c = [msg(letter * 400 + " @slow=20000; @len=1000;", stream=True) for letter in "BC"]
        first = ask(s.port, a)
        assert first["done"] and not first["cached"] and s.wait(0)
        for body in (b, c):
            assert ask(s.port, dict(body, max_tokens=1))["done"] and s.wait(0)
        rows = glob.glob(d + "/slot-0/*.n2rows")
        assert rows and not glob.glob(d + "/slot-1/*.n2rows"), s.text()
        if condition == "corrupt":
            with open(rows[0], "r+b") as f:
                byte = f.read(1)[0]
                f.seek(0)
                f.write(bytes([byte ^ 1]))
        if condition == "missing": os.unlink(rows[0])
        if condition == "replacement":
            path, = glob.glob(d + "/slot-0/*.n2state")
            # A different version has taken over the same filename.
            with open(path + ".new", "wb") as f: f.truncate(os.stat(path).st_size)
            os.replace(path + ".new", path)
        owner = open_req(s.port, c)
        assert s.wait(1, 0)
        holder = open_req(s.port, b)
        assert s.wait(2, 0)
        pending = open_req(s.port, a if condition != "image change" else picture(2))
        assert s.wait(2, 1)
        holder.close()
        result = parse(drain(pending))
        assert s.wait(1, 0, 2), s.text()
        owner.close()
        assert s.wait(0, 0)
        log = s.close()
        borrowed = condition in ("present", "draft", "same image")
        if condition == "image change":
            ref = Server("--slots", 1, *VIS)
            first = ask(ref.port, picture(2))
            ref.close()
        check(result["done"] and (result["cached"] > 1750 if borrowed else result["cached"] == 0) and
              key(result) == key(first),
              "queued retry in a different slot with " + condition + " checkpoint", str(result["cached"]))
        check(log.count("peer checkpoint unavailable") == int(condition in ("corrupt", "missing", "replacement")) and
              log.count("from another slot") == int(borrowed) and
              (os.path.exists(rows[0]) or condition == "missing"),
              "borrower never deletes a row or retries a failed peer read: " + condition)
        shutil.rmtree(d)

def g_fallback():
    # Prime the two cache directories separately. Keep the owner busy and
    # damage a row block which overlaps the receiver's own good prefix.
    for mode in ("host", "device", "disk", "live", "live damaged"):
        d = tmpdir()
        system = "You are Neutrino. " + "m" * 644
        short = msg("P" * 620 + " @len=14;", system=system)
        s = Server("--slots", 1, "--cache-dir", d + "/slot-1")
        prior = ask(s.port, short)
        assert s.wait(0, 0)
        if mode == "disk": assert s.term()[0] == 0
        s.close()
        long = msg([short["messages"][-1],
            {"role": "assistant", "content": prior["text"], "reasoning_content": prior["think"]},
            {"role": "user", "content": "M" * 1510 + " @len=30;"}], system=system)
        s = Server("--slots", 1, "--cache-dir", d + "/slot-0")
        expected = ask(s.port, long)
        assert expected["done"] and s.wait(0, 0) and s.term()[0] == 0
        s.close()
        opts = ["--host-checkpoints"] if mode == "host" else []
        s = Server("--slots", 2, "--cache-dir", d, "--cache-size", 24, "--checkpoints",
                   3 if mode.startswith("live") else 2, *opts)
        owner = open_req(s.port, msg("slow @slow=20000; @len=1000;", system="owner", stream=True))
        assert s.wait(1, 0)
        other = short if mode.startswith("live") else msg("Q" * (1300 if mode == "disk" else 200) + " @len=5;", system=system)
        assert ask(s.port, other)["done"] and s.wait(1, 0)
        rows = glob.glob(d + "/slot-0/*.n2rows")
        assert rows
        if mode != "live":
            for path in rows:
                with open(path, "r+b") as f: f.write(b"!" * min(512 * 1024, os.stat(path).st_size))
        result = ask(s.port, long)
        assert s.wait(1, 0)
        if mode == "disk":
            third = ask(s.port, msg("Different @len=6;", system=system))
            check(third["done"] and 640 < third["cached"] < 750,
                  "disk fallback retains earlier system checkpoint", str(third["cached"]))
        if mode.startswith("live"):
            again = ask(s.port, short)
            check(again["done"] and key(again) == key(prior) and 1200 < again["cached"] < 1350,
                  mode + " fallback leaves room to retry the first prompt", str(again["cached"]))
        owner.close()
        assert s.wait(0, 0)
        log = s.close()
        lower, upper = (1200, 1500) if mode in ("disk", "live damaged") else (640, 750)
        if mode == "live": lower, upper = 2700, 3400
        check(result["done"] and key(result) == key(expected) and lower < result["cached"] < upper and
              not re.search(r"back to token [1-9][0-9]* of 0;", log) and
              log.count("peer checkpoint unavailable") == int(mode != "live") and all(map(os.path.exists, rows)),
              "longer peer state with " + mode + " fallback", str(result["cached"]))
        if not lower < (result["cached"] or 0) < upper: print(log[-1500:])
        shutil.rmtree(d)

def g_peer_retry():
    # A saved checkpoint at B's end need not contain a state where A
    # and B diverge. Only A's slot has its retry checkpoint.
    for mode in ("valid", "damaged", "cancel", "retired", "partial"):
        d = tmpdir()
        periodic = mode in ("retired", "partial")
        def extend(body, answer, length=1230, delay=300000):
            return msg([*body["messages"][1:],
                        {"role": "assistant", "content": answer["text"], "reasoning_content": answer["think"]},
                        {"role": "user", "content": f"@pslow={delay};" + "M" * length + " @pslow=0; @len=14;"}])
        a = msg("P" * 2400 + "A" * 500 + " @len=14;")
        b = msg("P" * 2400 + "B" * 600 + " @len=14;")
        if periodic:
            a = msg("P" * 2400 + "A" * 500 + " @slow=10000; @len=160;")
        if mode == "cancel":
            a = msg("Q" * 1100 + " @len=14;")
            ref = Server("--slots", 1)
            b = extend(a, ask(ref.port, a))
            ref.close()
        s = Server("--slots", 1, "--cache-dir", d + "/slot-0")
        answer = ask(s.port, b)
        assert answer["done"] and s.wait(0, 0) and s.term()[0] == 0
        s.close()
        opts = ["--host-checkpoints", "--prefill-chunk", 256] if periodic else []
        env = {"N2_STUB_INTERVAL": "1"} if periodic else None
        s = Server("--slots", 2, "--cache-dir", d, "--checkpoints", 2, *opts, env=env, ctx=8192)
        owner = open_req(s.port, msg("busy @slow=20000; @len=1000;", system="owner", stream=True))
        assert s.wait(1, 0)
        prior = ask(s.port, a)
        assert prior["done"] and s.wait(1, 0)
        if periodic:
            assert re.search(r"saved 3\d{3} tokens mid-reply", s.text()) and not replies(d + "/slot-1")
        if mode == "partial":
            # Wait for a real partial save before disconnecting. The new
            # prompt is longer than the last completed prompt's retry point.
            more = open_req(s.port, extend(a, prior, 600, 1100000))
            assert s.wait(2, 0)
            deadline = time.monotonic() + 8
            while not re.search(r"saved 3\d{3} tokens \(", s.text()):
                assert time.monotonic() < deadline
                time.sleep(.02)
            more.close()
            assert s.wait(1, 0) and "client disconnected after" in s.text()
        if mode == "damaged":
            for path in glob.glob(d + "/slot-0/*.n2rows"):
                with open(path, "r+b") as f: f.write(b"!" * 512)
        if mode == "cancel":
            # The live prefix is exact and both local checkpoint buffers
            # are occupied. Cancel before the next retry point is taken.
            moving = open_req(s.port, extend(b, answer))
            assert s.wait(2, 0)
            moving.close()
        else:
            result = ask(s.port, b)
            assert result["done"] and key(result) == key(answer)
            assert (result["cached"] > 3000) == (mode != "damaged")
        assert s.wait(1, 0)
        retry = ask(s.port, a)
        assert s.wait(1, 0)
        owner.close()
        assert s.wait(0, 0)
        log = s.close()
        check(retry["done"] and key(retry) == key(prior) and retry["cached"] > (1100 if mode == "cancel" else 2900)
              and log.count("peer checkpoint unavailable") == int(mode == "damaged"),
              "retry the prior prompt after a slot switch: " + mode, str(retry["cached"]))
        if retry["cached"] < (1100 if mode == "cancel" else 2900): print(log[-1700:])
        shutil.rmtree(d)

def g_duplicate():
    # Both slots have the same prompt. Lose the local copy after opening it.
    d = tmpdir()
    body = msg("Y" * 2000 + " @len=14;")
    s = Server("--slots", 1, "--cache-dir", d + "/slot-0")
    first = ask(s.port, body)
    assert first["done"] and s.wait(0, 0) and s.term()[0] == 0
    s.close()
    shutil.copytree(d + "/slot-0", d + "/slot-1")
    more = msg([body["messages"][-1], {"role": "assistant", "content": first["text"],
                "reasoning_content": first["think"]}, {"role": "user", "content": "X" * 1300 + " @len=13;"}])
    ref = Server("--slots", 1)
    expected = ask(ref.port, more)
    ref.close()
    s = Server("--slots", 2, "--cache-dir", d)
    owner = open_req(s.port, msg("busy @slow=20000; @len=1000;", system="owner", stream=True))
    assert s.wait(1, 0)
    rows = glob.glob(d + "/slot-1/*.n2rows")
    assert rows
    for row in rows:
        with open(row, "r+b") as f: f.write(b"!" * 512)
    result = ask(s.port, more)
    assert s.wait(1, 0)
    owner.close()
    assert s.wait(0, 0)
    log = s.close()
    check(result["done"] and key(result) == key(expected) and result["cached"] > 2000 and
          log.count("dropped a file") == 1 and log.count("from another slot") == 1,
          "a bad local copy still permits the peer copy", str(result["cached"]))
    shutil.rmtree(d)

def g_claimed():
    d = tmpdir()
    base = msg("Z" * 1510 + " @slow=4000; @len=180;", stream=True)
    ref = Server("--slots", 1)
    prior = ask(ref.port, base)
    history = [base["messages"][-1], {"role": "assistant", "content": prior["text"], "reasoning_content": prior["think"]}]
    def branch(text): return msg([*history, {"role": "user", "content": text}], stream=True)
    case = branch("reader @slow=0; @len=22;")
    expected = ask(ref.port, case)
    ref.close()
    rc, _, _, _ = interrupt(2, d, [base], nap=.25)
    assert rc == 0 and len(replies(d + "/slot-0")) == 1
    # Send the same continuation to the other slot on either side of the claim.
    s = Server("--slots", 2, "--cache-dir", d)
    hold = open_req(s.port, msg("busy @slow=20000; @len=1000;", system="owner", stream=True))
    assert s.wait(1, 0)
    before = ask(s.port, case)
    assert s.wait(1, 0)
    hold.close()
    assert s.wait(0, 0)
    log = s.close()
    check(before["done"] and key(before) == key(expected) and before["cached"] == 0 and
          "from another slot" not in log and len(replies(d)) == 1,
          "an unfinished reply stays private to its slot", str(before["cached"]))
    s = Server("--slots", 2, "--cache-dir", d)
    result = ask(s.port, base)
    assert result["done"] and key(result) == key(prior) and s.wait(0, 0) and resumed(s.text()) == 1 and not replies(d)
    hold = open_req(s.port, branch("holder @slow=20000; @len=1000;"))
    assert s.wait(1, 0)
    result = ask(s.port, case)
    assert s.wait(1, 0)
    hold.close()
    assert s.wait(0, 0)
    log = s.close()
    check(result["done"] and key(result) == key(expected) and result["cached"] > 1510 and
          log.count("from another slot") == 1 and resumed(log) == 1,
          "a consumed reply is published as a prefix only", str(result["cached"]))
    if not result["cached"]: print(log[-1500:])
    shutil.rmtree(d)

def g_affinity():
    sysm = "You are Neutrino. " + "s" * 700; res = {}
    for slots in (1, 2):
        s = Server("--slots", slots); hist = {c: [] for c in "AB"}; res[slots] = []
        for turn in range(4):
            for c in "AB":
                hist[c].append({"role": "user", "content": f"{c}{turn} " + c.lower() * 600 + " @len=20;"}); r = ask(s.port, msg(hist[c], system=sysm)); hist[c].append({"role": "assistant", "content": r["text"], "reasoning_content": r["think"]})
                if turn >= 2: res[slots].append(r["cached"])
        s.close()
    check(min(res[2]) > 1300, "two alternating chats with one system prompt each keep a slot", f"cached tokens in turns 2 and 3: {res}")
    s = Server("--slots", 2); a, b = msg("one " + "k" * 900 + " @len=10;", system="You are Neutrino one"), msg("two " + "m" * 900 + " @len=10;", system="You are Neutrino two")
    r = [ask(s.port, x)["cached"] for x in (a, b, a, b, a, b)]; check(all(x > 900 for x in r[2:]), "retries of two unrelated prompts return to their own slots", str(r))
    big = "You are Neutrino. " + "s" * 2500; r = [ask(s.port, msg(f"new {i} @len=10;", system=big))["cached"] for i in range(4)]; check(all(x > 2400 for x in r[2:]), "short chats after a long system prompt reuse it", str(r)); s.close()
    s = Server("--slots", 2); a = msg("one " + "k" * 900 + " @len=2500;", system=sysm); r = [ask(s.port, a)["cached"] for _ in range(3)]
    check(all(x > 1500 for x in r[1:]), "regenerating a long reply reuses its prompt", str(r))
    b = msg([*a["messages"][1:], {"role": "assistant", "content": "changed"}, {"role": "user", "content": "next @len=9;"}], system=sysm); x = ask(s.port, b)["cached"]
    check(x > 1500, "an edited reply goes on from the prompt before it", str(x)); s.close()
    s = Server("--slots", 2); chats = {c: msg(f"{c} " + c * 900 + " @len=9;", system=sysm) for c in "abc"}; r = []
    for c in "abcabcabc": r.append(ask(s.port, chats[c])["cached"])
    check(all(x >= 700 for x in r[4:]), "three chats in two slots still share the system prompt", str(r)); s.close()

if __name__ == "__main__":
    G = {k[2:]: v for k, v in globals().items() if k.startswith("g_")}; names = [a for a in sys.argv[1:] if a in G]
    if len(names) == 1: G[names[0]]()
    else:       # groups are independent: a process for each
        jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 2
        names = names or [n for n in G]; todo = list(names); lock = threading.Lock(); groups = []
        def work():
            while True:
                with lock:
                    if not todo: return
                    n = todo.pop(0); g = subprocess.Popen([sys.executable, __file__, n, "--bin", BIN], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True); groups.append(g)
                t = time.time(); out, err = g.communicate()
                with lock: print(f"== {n} ({time.time() - t:.0f} s)\n{out}{err[-1500:]}", flush=True); fails.extend([n] * bool(g.returncode))
        try: par([work] * jobs)
        except BaseException:
            todo.clear(); [g.terminate() for g in groups]; raise
    print(f"{' '.join(names)} {BIN}: {'PASS' if not fails else 'FAILED ' + ', '.join(fails)}"); sys.exit(bool(fails))
