#!/usr/bin/env python3
"""Functional checks of concurrent chats (--slots N) over the OpenAI-compatible API of a disposable local server.

Every chat first runs alone, streamed and plain. Its replies under load must then be the same as those. No reply text is
assumed, so any model works. Speeds are reported and never judged. A "note" is something that could not be observed, for
example because a reply ended early. It is not a failure.

Usage: tools/slots_api_test.py --port PORT [--suite smoke|full]     -- needs only the standard library. See tests/slots_api.md.
"""
import argparse, collections, dataclasses, http.client, json, re, socket, sys, threading, time

HOST = "127.0.0.1"
DAILY_PORT = 8080       # the server's default: somebody may be using that one
CHAT = "/v1/chat/completions"
now = time.perf_counter


# ---- Fixed public prompts ----
HARBOUR = ("You are a guide to the invented harbour town of Port Merrin. Facts: the lighthouse was built in 1874 and is 31 metres tall. "
           "The ferry leaves at 7:10, 12:40 and 18:05, and takes 25 minutes to Gull Island. The market opens on Tuesdays and Saturdays "
           "in the old rope factory. The museum has four rooms: maps, knots, engines and storms. The bakery on Quay Street sells "
           "rye bread until noon. The harbour master is called Odile Brant. Dogs are allowed on the pier but not on the beach. "
           "The last bus to the railway station leaves at 21:30 from the fountain. Answer from these facts.")
TEACHER = "You are a patient science teacher. Explain things step by step, in plain words."
INVENTORY = "\n".join(f"Shelf {i}: {(i * 37) % 90 + 10} {('blue', 'red', 'green', 'white')[i % 4]} {('lamps', 'ropes', 'jars')[i % 3]}"
                      for i in range(1, 261))
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["transport", "indoors", "days"], "properties": {
    "transport": {"enum": ["ferry", "bus", "train"]}, "indoors": {"type": "boolean"},
    "days": {"type": "array", "items": {"enum": ["Tuesday", "Saturday"]}, "minItems": 1, "maxItems": 2}}}


@dataclasses.dataclass
class Case:
    name: str
    messages: list
    max_tokens: int
    options: dict = dataclasses.field(default_factory=dict)

    def body(self, stream, max_tokens):
        body = {"model": "neutrino-2", "messages": self.messages, "temperature": 0, "reasoning_effort": "none", **self.options,
                "max_tokens": max_tokens, "stream": stream}
        if stream:
            body["stream_options"] = {"include_usage": True}
        return json.dumps(body).encode()


def ask(name, max_tokens, question, system=None, **options):
    messages = [{"role": "system", "content": system}] if system else []
    return Case(name, messages + [{"role": "user", "content": question}], max_tokens, options)


STORY = "Write a long, detailed story about a lighthouse keeper who repairs an old clock. Describe every step of the work."
CASES = [
    ask("story", 256, STORY),
    ask("essay", 256, "Explain in detail, in at least 800 words, how a bicycle works, from the pedals to the tyres.", TEACHER),
    ask("story-short", 24, STORY),                                                          # the same prompt with another length
    ask("ferry", 64, "When does the ferry leave, and how long does it take?", HARBOUR),     # the same prefix with another question
    ask("museum", 48, "What can I see in the museum? Mention every room.", HARBOUR),
]
FULL_CASES = [
    ask("inventory", 32, INVENTORY + "\n\nWhat is on shelf 137, and what is on shelf 12?"),
    ask("one-token", 1, "Say hello."),
    ask("thinking", 96, "A train travels 60 km in 45 minutes. How fast is it in km/h?", reasoning_effort="low"),
    ask("seed-7", 64, "Invent a short poem about rain.", temperature=0.9, top_p=0.95, seed=7),
    ask("seed-8", 64, "Invent a short poem about rain.", temperature=0.9, top_p=0.95, seed=8),
    ask("schema", 200, "Plan a visit to the market.", HARBOUR,
        response_format={"type": "json_schema", "json_schema": {"name": "visit", "strict": True, "schema": SCHEMA}}),
]
LONG = ("story", "essay")       # with a high limit, these hold a slot until we hang up
HOLD_TOKENS = 4096
PATIENCE = 5            # seconds that /health may take to report something
PROMPT_REUSE = 256      # a slot that is given up must take the next request before the others have written this many pieces


# ---- One request ----
class Reply:
    """What came back for a request. Problems are collected and never raised."""

    def __init__(self, case, stream, max_tokens):
        self.case, self.stream, self.max_tokens = case, stream, max_tokens
        self.content = self.reasoning = ""
        self.finish = self.usage = self.id = None
        self.timings = {}
        self.sent = self.done = 0.0
        self.pieces = []            # when text arrived
        self.left = False           # we hung up on purpose
        self.finished = False       # [DONE] or a whole plain reply
        self.problems = []
        self.begun = threading.Event()      # text arrived, or nothing will
        self.sock = self.thread = None

    def going(self):
        return self.thread.is_alive() and not self.left

    def leave(self):
        """Hang up from another thread."""
        if self.going() and self.sock:
            self.left = True
            try:
                self.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def text(self):
        return self.reasoning, self.content

    def tokens(self):
        return (self.usage or {}).get("completion_tokens", 0)

    def add_usage(self, usage):
        if self.usage is not None:
            self.problems.append("usage sent twice")
        self.usage = usage

    def add_event(self, data, at):
        if self.finished:
            self.problems.append("data after [DONE]")
        elif data == "[DONE]":
            self.finished = True
        else:
            event = json.loads(data)
            if "error" in event:
                self.problems.append(f"error event {event['error']}")
                return
            if event["object"] != "chat.completion.chunk":
                self.problems.append(f"object {event['object']!r}")
            if self.id is None:
                self.id = event["id"]
                if event["choices"][0]["delta"].get("role") != "assistant":
                    self.problems.append("the first chunk does not carry the role")
            elif event["id"] != self.id:
                self.problems.append(f"chunk of another reply: {event['id']} in {self.id}")
            if event.get("usage"):
                if self.finish is None or event["choices"]:
                    self.problems.append("the usage chunk must have no choices and follow finish_reason")
                self.add_usage(event["usage"])
            for choice in event["choices"]:
                delta = choice["delta"]
                content, reasoning = delta.get("content") or "", delta.get("reasoning_content") or ""
                if content or reasoning:
                    if self.finish is not None:
                        self.problems.append("text after finish_reason")
                    self.content += content
                    self.reasoning += reasoning
                    self.pieces.append(at)
                    self.begun.set()
                if choice.get("finish_reason") is not None:
                    if self.finish is not None:
                        self.problems.append("finish_reason sent twice")
                    self.finish = choice["finish_reason"]
            self.timings = event.get("timings") or self.timings

    def add_plain(self, data):
        reply = json.loads(data)
        choice = reply["choices"][0]
        if reply["object"] != "chat.completion" or len(reply["choices"]) != 1 or choice["message"]["role"] != "assistant":
            self.problems.append("not a chat.completion with one assistant message")
        self.id, self.finish, self.timings = reply["id"], choice["finish_reason"], reply.get("timings") or {}
        self.content, self.reasoning = choice["message"]["content"] or "", choice["message"].get("reasoning_content") or ""
        self.add_usage(reply["usage"])
        self.finished = True

    def validate(self):
        """Rules for any complete reply, whatever the model said."""
        if self.problems:
            return
        bad = self.problems.append
        if not self.finished:
            return bad("the stream ended without [DONE]")
        if self.finish not in ("stop", "length"):
            bad(f"finish_reason {self.finish!r}")
        usage = self.usage or {}
        prompt, completion, total = (usage.get(k) for k in ("prompt_tokens", "completion_tokens", "total_tokens"))
        if not all(type(n) is int for n in (prompt, completion, total)):
            return bad(f"usage {self.usage}")
        if prompt < 1 or not 1 <= completion <= self.max_tokens or total != prompt + completion:
            bad(f"usage does not add up with max_tokens {self.max_tokens}: {usage}")
        if self.finish == "length" and completion != self.max_tokens:
            bad(f"finish_reason length after {completion} of {self.max_tokens} tokens")
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        if not 0 <= cached < prompt:
            bad(f"cached_tokens {cached} of {prompt}")
        if self.max_tokens > 8 and not self.content + self.reasoning:
            bad("empty reply")


class Server:
    def __init__(self, port, request_timeout, suite_timeout):
        self.port, self.request_timeout, self.end = port, request_timeout, now() + suite_timeout

    def exchange(self, method, path, body, deadline, received, opened=lambda sock: None):
        """received(status, headers, data, time) gets the body as it arrives, and returns True to hang up."""
        def left():
            seconds = min(deadline, self.end) - now()
            if seconds <= 0:
                raise TimeoutError("timed out")
            return seconds

        # http.client goes straight to this address: no proxy, no redirects.
        conn = http.client.HTTPConnection(HOST, self.port, timeout=left())
        resp = None
        try:
            conn.connect()
            sock = conn.sock        # the response takes it away from conn
            conn.request(method, path, body, {"Content-Type": "application/json", "Connection": "close"})
            opened(sock)
            sock.settimeout(left())
            resp = conn.getresponse()
            while True:
                if ended := resp.isclosed():        # Content-Length was reached, and the socket is closed
                    data = b""
                else:
                    sock.settimeout(left())
                    data = resp.read1(65536)
                if received(resp.status, resp.headers, data, now()) or ended or not data:
                    return
        finally:
            if conn.sock or resp:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            if resp:
                resp.close()
            conn.close()

    def request(self, method, path, body=None, timeout=10):
        """Status and body of a short request."""
        parts, status = [], []

        def received(code, headers, data, at):
            status[:] = [code]
            parts.append(data)
        self.exchange(method, path, body, now() + timeout, received)
        return status[0], b"".join(parts).decode()

    def get(self, path):
        status, text = self.request("GET", path)
        if status != 200:
            raise ValueError(f"{path} -> {status}")
        return json.loads(text)

    def chat(self, case, stream, max_tokens=None, leave_after=None, reply=None):
        """Hangs up after `leave_after` pieces of text if asked to."""
        r = reply or Reply(case, stream, max_tokens or case.max_tokens)
        buffer = b""

        def received(status, headers, data, at):
            nonlocal buffer
            buffer += data
            if status != 200:
                if not data:
                    r.problems.append(f"HTTP {status}: {buffer[:200]!r}")
                return False
            kind = headers.get("Content-Type", "").split(";")[0]
            if kind != ("text/event-stream" if stream else "application/json"):
                r.problems.append(f"Content-Type {kind}")
                return True
            if stream:
                *events, buffer = buffer.replace(b"\r\n", b"\n").split(b"\n\n")
                for event in events:
                    lines = [l[5:].strip() for l in event.decode().split("\n") if l.startswith("data:")]     # others are comments
                    if lines:
                        r.add_event("\n".join(lines), at)
                if not data and buffer and not r.left:
                    r.problems.append("the stream ended inside an event")
                if leave_after and len(r.pieces) >= leave_after and not r.finished:
                    r.left = True
            elif not data and not r.left:
                r.add_plain(buffer.decode())
            return r.left

        def opened(sock):
            r.sock = sock

        r.sent = now()
        try:
            self.exchange("POST", CHAT, case.body(stream, r.max_tokens), r.sent + self.request_timeout, received, opened)
        except TimeoutError:
            r.problems.append(f"no complete reply within {now() - r.sent:.0f} s")
        except (OSError, http.client.HTTPException, ValueError, LookupError, TypeError, AttributeError) as e:
            if not r.left:
                r.problems.append(f"{type(e).__name__}: {e}")
        finally:
            r.done = now()
            if not r.left:
                r.validate()
            r.begun.set()
        return r


# ---- The suite ----
class Suite:
    def __init__(self, server, slots, full, counters):
        self.server, self.slots, self.full = server, slots, full
        self.counters = counters    # /health has busy_slots and queued_requests
        self.cases = {c.name: c for c in CASES + (FULL_CASES if full else [])}
        self.serial = {}            # name -> replies of the case running alone
        self.checks, self.rows, self.groups, self.ids = [], [], [], collections.Counter()

    def check(self, ok, what):
        """ok is None if there was nothing to see."""
        ok = None if ok is None else bool(ok)
        self.checks.append({"ok": ok, "what": what})
        print({True: "ok   ", False: "FAIL ", None: "note "}[ok] + what, flush=True)
        return ok

    def start(self, name, stream=True, **how):
        """Begins a request in a thread. Every wait inside it is bounded."""
        r = Reply(self.cases[name], stream, how.pop("max_tokens", None) or self.cases[name].max_tokens)
        r.thread = threading.Thread(target=self.server.chat, args=(r.case, stream), kwargs={"reply": r, **how}, daemon=True)
        r.thread.start()
        return r

    def wait(self, *replies):
        for r in replies:
            r.thread.join()
        return replies

    def record(self, group, *replies):
        for r in replies:
            if r.id:
                self.ids[r.id] += 1
            self.rows.append((group, r))

    def explain(self, r):
        """How a reply differs from the one it should repeat, and whether the text belongs to another chat."""
        ref = self.serial[r.case.name][0]
        if r.text() != ref.text():
            got, want = r.reasoning + "\0" + r.content, ref.reasoning + "\0" + ref.content
            at = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
            piece = got[at:at + 16]
            whose = [n for n, refs in self.serial.items() if n != r.case.name and len(piece) == 16 and piece in refs[0].reasoning + "\0" + refs[0].content]
            return (f"text differs at character {at}: {ascii(got[at:at + 50])} instead of {ascii(want[at:at + 50])}" +
                    (f", which is text of {', '.join(whose)}" if whose else ""))
        return (f"same text, but finish {r.finish}, {r.usage['prompt_tokens']}+{r.usage['completion_tokens']} tokens "
                f"instead of {ref.finish}, {ref.usage['prompt_tokens']}+{ref.usage['completion_tokens']}")

    @staticmethod
    def outcome(r):
        return r.text(), r.finish, r.usage["prompt_tokens"], r.usage["completion_tokens"]

    def same(self, r, what):
        """The reply is valid and one that the case also gave alone."""
        what = f"{what}: {r.case.name} ({'SSE' if r.stream else 'plain'})"
        refs = self.serial.get(r.case.name)
        if r.problems:
            return self.check(False, f"{what}: {'; '.join(r.problems)}")
        if not refs:
            return self.check(False, f"{what}: there is no serial reply to compare with")
        ok = self.outcome(r) in [self.outcome(s) for s in refs]
        return self.check(ok, what + (f" repeats its serial reply, {r.tokens()} tokens, {r.finish}" if ok else ": " + self.explain(r)))

    def alone(self, case):
        """The serial replies of a case: streamed, then plain with a warm prefix cache."""
        self.cases[case.name] = case
        replies = []
        for stream in (True, False):
            r = self.server.chat(case, stream)
            self.record("serial", r)
            if r.problems:
                self.check(False, f"serial: {case.name} ({'SSE' if stream else 'plain'}): {'; '.join(r.problems)}")
            else:
                replies.append(r)
        if not replies:
            return None
        self.serial[case.name] = replies
        if len(replies) == 2:
            a, b = replies
            same = self.outcome(a) == self.outcome(b)
            detail = f", {a.tokens()} tokens, {a.finish}"
            if not same:
                again = self.server.chat(case, True)
                repeats = not again.problems and self.outcome(again) == self.outcome(a)
                detail = f" ({'SSE repeats itself, plain differs' if repeats else 'not repeatable even alone'}): {self.explain(b)}"
            self.check(same, f"serial: {case.name}: SSE and plain agree{detail}")
        return replies[0]

    def references(self):
        for name in list(self.cases):
            self.alone(self.cases[name])
        if self.full:
            r = self.serial.get("inventory", [None])[0]
            self.check(r and r.usage["prompt_tokens"] > 1024, "serial: the inventory prompt is longer than the 1,024-token attention window")
            self.stop_word()
            self.json_reply()

    def stop_word(self):
        """Stops at a word taken from what the essay says, so that the expected text is known."""
        essay = self.serial.get("essay", [None])[0]
        text = essay.content if essay else ""
        word = next((m[0] for m in re.finditer(r"[A-Za-z]{5,}", text) if len(text) // 4 < m.start() == text.find(m[0])), None)
        if not self.check(word, f"serial: a stop word from the essay: {word}"):
            return
        case = dataclasses.replace(self.cases["essay"], name="stop-word", options={"stop": [word]})
        if r := self.alone(case):
            self.check(r.content == text[:text.find(word)] and r.finish == "stop" and r.tokens() < essay.tokens(),
                       f"serial: stop-word is the essay up to {word!r}, {r.finish}")

    def json_reply(self):
        if r := self.serial.get("schema", [None])[0]:
            try:
                v = json.loads(r.content)
                days = v["days"]
                ok = (set(v) == set(SCHEMA["required"]) and v["transport"] in ("ferry", "bus", "train") and type(v["indoors"]) is bool and
                      1 <= len(days) <= 2 and set(days) <= {"Tuesday", "Saturday"} and r.finish == "stop")
            except (ValueError, LookupError, TypeError):
                ok = False
            self.check(ok, f"serial: schema is followed: {ascii(r.content[:120])}")

    def measure(self, group, *replies):
        """Aggregate numbers. Serial seconds are those of the second, plain run of each case, whose prompt was cached too."""
        wall = max(r.done for r in replies) - min(r.sent for r in replies)
        serial = sum(s.done - s.sent for r in replies for s in self.serial.get(r.case.name, [])[-1:])
        tokens = sum(r.tokens() for r in replies)
        arrivals = sorted((at, i) for i, r in enumerate(replies) for at in r.pieces)
        turns = sum(a[1] != b[1] for a, b in zip(arrivals, arrivals[1:])) if all(r.pieces for r in replies) else None
        self.groups.append({"group": group, "requests": len(replies), "tokens": tokens, "wall_s": round(wall, 3),
                            "tok_s": round(tokens / wall, 1), "serial_s": round(serial, 3), "speedup": round(serial / wall, 2), "alternations": turns})

    def pair(self, group, first, second, streams=(True, True)):
        replies = self.wait(*[self.start(n, s) for n, s in zip((first, second), streams)])
        self.record(group, *replies)
        for r in replies:
            self.same(r, group)
        self.measure(group, *replies)

    # The checks below do not depend on speed: replies without an end hold the slots until we have seen enough.
    def hold(self, n):
        holds = [self.start(LONG[i % len(LONG)], max_tokens=HOLD_TOKENS) for i in range(n)]
        for r in holds:
            r.begun.wait()
        return holds

    def let_go(self, group, holds):
        """Hang up. What was read must agree with the serial reply as far as both go."""
        for r in holds:
            r.leave()
        for r in self.wait(*holds):
            ref = self.serial.get(r.case.name, [None])[0]
            n = min(len(r.content), len(ref.content)) if ref else 0
            right = not r.problems and n and r.content[:n] == ref.content[:n]
            detail = "are right" if right else "; ".join(r.problems) or (self.explain(r) if ref else "have nothing to compare with")
            self.check(right, f"{group}, meanwhile: the first {n} characters of {r.case.name} {detail}")

    def watch(self, what, wanted, holds):
        """Polls /health until `wanted`. A slot that was given up while we looked leaves nothing to say."""
        if not self.counters:
            time.sleep(0.25)        # long enough for a request to arrive; no check depends on it
            return
        end, health, steady = now() + PATIENCE, {}, True
        while now() < end and steady:
            health = self.server.get("/health")
            steady = all(r.going() for r in holds)
            busy, queued = health["busy_slots"], health["queued_requests"]
            if not 0 <= busy <= self.slots or queued < 0:
                break
            if wanted(busy, queued):
                return self.check(True, f"{what}: {busy} busy, {queued} queued")
            time.sleep(0.02)
        self.check(False if steady else None, f"{what}: not seen, /health last had {health.get('busy_slots')} busy, {health.get('queued_requests')} queued")

    def all_free(self, group):
        self.watch(f"{group}: all slots are free afterwards", lambda busy, queued: busy == queued == 0, [])

    def side_by_side(self, group, holds):
        """All held replies grow while none of them has ended."""
        before = [len(r.pieces) for r in holds]
        grown = False
        while not grown and all(r.going() for r in holds):
            time.sleep(0.005)
            grown = all(len(r.pieces) >= n + 8 for r, n in zip(holds, before))
        # One that wrote a long reply before the last one began left it waiting. The threads may misorder a few arrivals.
        last_began = max(r.pieces[0] if r.pieces else r.done for r in holds)
        alone = any(len(r.pieces) >= 128 and sum(at > last_began for at in r.pieces) < 8 for r in holds)
        ok = True if grown else False if alone else None
        self.check(ok, f"{group}: {len(holds)} replies " + ("grow at the same time" if ok else "took turns" if ok is False else "ended too early to compare"))

    def reused(self, group, r, others, since):
        """The reply came through the slot that was given up. Counted in text of the replies that went on, not in seconds:
        the server looks for a closed connection every 16 tokens."""
        if not others:
            return
        began = r.pieces[0] if r.pieces else r.done
        meanwhile = max(sum(since < at < began for at in o.pieces) for o in others)
        ok = False if meanwhile > PROMPT_REUSE else True if all(o.going() or o.done > began for o in others) else None
        self.check(ok, f"{group}: the next reply began {began - since:.3f} s after a client left, when the others had gone on for {meanwhile} pieces of text"
                   + (" and ended" if ok is None else ""))

    def queue(self, group="queue"):
        """One request more than there are slots waits for its turn. It gets the slot of the first client that leaves."""
        holds = self.hold(self.slots)
        if self.slots > 1:
            self.side_by_side(group, holds)
        self.watch(f"{group}: /health counts the busy slots", lambda busy, queued: busy == self.slots and queued == 0, holds)
        extra = self.start("ferry")
        self.watch(f"{group}: /health counts the waiting request", lambda busy, queued: busy == self.slots and queued == 1, holds)
        models = self.server.get("/v1/models")["object"]
        busy = all(r.going() for r in holds)
        early = bool(extra.pieces) and all(r.going() or sum(at > extra.pieces[0] for at in r.pieces) >= 16 for r in holds)
        self.check(models == "list" if busy else None, f"{group}: /v1/models answers while all slots are busy")
        self.check(False if early else True if busy else None, f"{group}: request {self.slots + 1} "
                   f"{'did not wait' if early else 'waits' if busy else 'could not be seen waiting'} while {self.slots} replies go on")
        holds[0].leave()
        since = now()
        self.wait(extra)
        self.reused(group, extra, holds[1:], since)
        self.same(extra, group)
        self.let_go(group, holds)
        self.record(group, *holds, extra)
        self.all_free(group)

    def disconnect(self, group, how):
        """A client leaves early. The next request must find its slot free, and nothing left over in it."""
        waiting = how == "queued"
        holds = self.hold(self.slots if waiting else self.slots - 1)
        if how == "stream":
            gone = self.server.chat(self.cases["story"], True, max_tokens=HOLD_TOKENS, leave_after=4)
            ref = self.serial.get("story", [None])[0]
            self.check(ref and gone.content and ref.content.startswith(gone.content), f"{group}: the {len(gone.content)} characters read until then are right")
        else:
            gone = self.start("story", False, max_tokens=HOLD_TOKENS)
            self.watch(f"{group}: the request {'waits' if waiting else 'is being answered'}",
                       lambda busy, queued: busy == self.slots and queued == waiting, [*holds, gone])
            gone.leave()
            self.wait(gone)
        since = now()
        self.check(gone.left if not gone.problems and (gone.left or not gone.finished) else False if gone.problems else None,
                   f"{group}: the client left early {'; '.join(gone.problems)}")
        if waiting:
            self.watch(f"{group}: the queue is empty again", lambda busy, queued: queued == 0, holds)
        after = self.start("museum")
        rest = holds
        if waiting:
            holds[0].leave()
            rest, since = holds[1:], now()
        self.wait(after)
        self.reused(group, after, rest, since)
        self.same(after, f"{group}, next request")
        self.let_go(group, holds)
        again = self.server.chat(self.cases["story"], True)
        self.same(again, f"{group}, the same chat again")
        self.record(group, *holds, gone, after, again)
        self.all_free(group)

    def refuse(self):
        """An invalid request fails alone."""
        group = "invalid request"
        holds = self.hold(1)
        status, text = self.server.request("POST", CHAT, json.dumps({"messages": [{"role": "user", "content": "x"}], "max_tokens": 0}).encode())
        self.check(status == 400 and "error" in json.loads(text), f"{group}: max_tokens 0 -> {status}")
        self.let_go(group, holds)
        self.record(group, *holds)
        self.all_free(group)

    def run(self):
        self.references()
        for n in range(2 if self.full else 1):
            tag = f" #{n + 1}" if self.full else ""
            sse, plain = (True, False) if n == 0 else (False, True)
            order = (lambda a, b: (a, b)) if n == 0 else (lambda a, b: (b, a))
            self.pair("distinct prefixes" + tag, *order("story", "essay"))
            self.pair("same prefix" + tag, "ferry", "museum", (sse, plain))
            self.pair("same prompt" + tag, *order("story", "story-short"), (plain, sse))
            if self.full:
                self.pair("long prompt" + tag, *order("essay", "inventory"))
                self.pair("two seeds" + tag, *order("seed-7", "seed-8"), (sse, plain))
                self.pair("sampled and greedy" + tag, *order("seed-7", "essay"), (plain, sse))
                if "stop-word" in self.serial:
                    self.pair("stop word" + tag, *order("stop-word", "essay"), (sse, plain))
                self.pair("schema and thinking" + tag, *order("schema", "thinking"), (plain, sse))
                self.pair("one token" + tag, *order("one-token", "schema"), (sse, plain))
            self.queue("queue" + tag)
        self.disconnect("disconnect", "stream")
        if self.full:
            self.disconnect("plain disconnect", "plain")
            self.disconnect("queued disconnect", "queued")
            self.refuse()
        for name in self.serial if self.full else ("story",):
            r = self.server.chat(self.cases[name], True)
            self.record("alone again", r)
            self.same(r, "alone again")
        self.check(self.ids and max(self.ids.values()) == 1, f"{len(self.ids)} replies have ids of their own")
        self.check(self.server.get("/health")["status"] == "ok", "/health at the end")

    def compare(self, baseline):
        """The serial replies against those of an earlier run, for example with --slots 1."""
        for name, old in baseline.items():
            if refs := self.serial.get(name):
                r = refs[0]
                same = [r.reasoning, r.content, r.finish, r.usage["prompt_tokens"], r.usage["completion_tokens"]] == old
                self.check(same, f"baseline: {name} {'is unchanged' if same else 'differs: ' + ascii(r.content[:60]) + ' instead of ' + ascii(old[1][:60])}")

    def report(self):
        print(f"\n{'group':<24}{'chat':<13}{'mode':<7}{'first s':>8}{'total s':>8}{'tokens':>8}{'cached':>8}{'tok/s':>8}  finish")
        for group, r in self.rows:
            first = f"{r.pieces[0] - r.sent:.3f}" if r.pieces else "-"
            speed = f"{r.timings['decode_tps']:.1f}" if r.timings.get("decode_tps") else "-"
            cached = ((r.usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens", "-")
            print(f"{group:<24}{r.case.name:<13}{'SSE' if r.stream else 'plain':<7}{first:>8}{r.done - r.sent:>8.3f}{r.tokens() or '-':>8}{cached:>8}{speed:>8}  "
                  f"{'left' if r.left else r.finish or 'FAILED'}")
        print(f"\n{'together':<24}{'requests':>9}{'tokens':>8}{'wall s':>8}{'tok/s':>8}{'alone s':>9}{'speedup':>9}{'turns':>7}")
        for g in self.groups:
            print(f"{g['group']:<24}{g['requests']:>9}{g['tokens']:>8}{g['wall_s']:>8.3f}{g['tok_s']:>8.1f}{g['serial_s']:>9.3f}{g['speedup']:>8.2f}x{'-' if g['alternations'] is None else g['alternations']:>7}")

    def as_json(self):
        start = min((r.sent for _, r in self.rows), default=0)
        return {"checks": self.checks, "groups": self.groups,
                "serial": {n: [r.reasoning, r.content, r.finish, r.usage["prompt_tokens"], r.usage["completion_tokens"]]
                           for n, (r, *_) in self.serial.items()},
                "replies": [{"group": g, "chat": r.case.name, "stream": r.stream, "sent_s": round(r.sent - start, 4), "done_s": round(r.done - start, 4),
                             "first_s": round(r.pieces[0] - start, 4) if r.pieces else None, "last_s": round(r.pieces[-1] - start, 4) if r.pieces else None,
                             "left": r.left, "finish": r.finish, "usage": r.usage, "timings": r.timings, "content": r.content,
                             "reasoning": r.reasoning, "problems": r.problems} for g, r in self.rows]}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, required=True, help="port of a disposable server on 127.0.0.1")
    p.add_argument("--suite", choices=("smoke", "full"), default="smoke")
    p.add_argument("--slots", type=int, default=2, help="what the server was started with (default 2)")
    p.add_argument("--ctx", type=int, default=16384, help="context the server must report (default 16384)")
    p.add_argument("--kv", default="q8", help="K/V mode the server must report (default q8)")
    p.add_argument("--request-timeout", type=float, default=120, metavar="S", help="for a whole reply, waiting included (default 120)")
    p.add_argument("--timeout", type=float, metavar="S", help="for the whole run (default 300 for smoke, 900 for full)")
    p.add_argument("--json", metavar="FILE", help="write checks, timings and replies here")
    p.add_argument("--baseline", metavar="FILE", help="also compare the serial replies with those in this earlier --json file")
    a = p.parse_args(argv)
    if not 1 <= a.port <= 65535 or a.port == DAILY_PORT:
        p.error(f"--port must be that of a disposable server, and not {DAILY_PORT}, where one in daily use listens")
    if not 1 <= a.slots <= 8:
        p.error("--slots must be 1-8")
    baseline = {}
    if a.baseline:
        with open(a.baseline, encoding="utf-8") as f:
            baseline = json.load(f)["serial"]

    began = now()
    server = Server(a.port, a.request_timeout, a.timeout or (900 if a.suite == "full" else 300))
    try:        # nothing is generated on a server that is not the expected one
        health, model = server.get("/health"), server.get("/v1/models")["data"][0]
        found = health["status"], health["model"], health["max_seq"], health["kv_mode"], model["id"], model["context_length"]
    except (OSError, http.client.HTTPException, ValueError, LookupError, TypeError) as e:
        print(f"no Neutrino-2 server at {HOST}:{a.port}: {type(e).__name__}: {e}")
        return 2
    if found != ("ok", "neutrino-2", a.ctx, a.kv, "neutrino-2", a.ctx):
        print(f"not the server to test, which has --ctx {a.ctx} --kv {a.kv}: /health and /v1/models report {found}")
        return 2
    counters = all(type(health.get(k)) is int for k in ("slots", "busy_slots", "queued_requests"))
    if counters and health["slots"] != a.slots:
        print(f"not the server to test, which has --slots {a.slots}: /health reports {health['slots']}")
        return 2
    print(f"{a.suite}, {a.slots} slots, {HOST}:{a.port}: {health.get('gpu')} {health.get('sm')}, {a.kv}@{a.ctx}, "
          f"{health.get('vram_used_mib')} of {health.get('vram_total_mib')} MiB, "
          f"/health {'counts' if counters else 'does not count'} busy slots")

    suite = Suite(server, a.slots, a.suite == "full", counters)
    try:
        suite.run()
        suite.compare(baseline)
    except (OSError, http.client.HTTPException, ValueError, LookupError) as e:
        suite.check(False, f"the suite broke off: {type(e).__name__}: {e}")
    suite.report()
    if a.json:
        with open(a.json, "w", encoding="utf-8", newline="\n") as f:
            json.dump({"suite": a.suite, "slots": a.slots, "health": health, **suite.as_json()}, f, indent=1)
    failed, notes = ([c["what"] for c in suite.checks if c["ok"] is ok] for ok in (False, None))
    print(f"\n{len(suite.checks) - len(failed) - len(notes)} checks passed, {len(failed)} failed, {len(notes)} could not be made, in {now() - began:.1f} s")
    for kind, lines in ("note", notes), ("FAIL", failed):
        for what in lines:
            print(f"{kind} {what}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
