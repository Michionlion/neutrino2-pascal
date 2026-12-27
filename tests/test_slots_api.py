"""Runs tools/slots_api_test.py against a stand-in server on loopback, once healthy and once with each of a set of faults
that concurrent inference could have. No GPU, no model."""
import contextlib
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import random
import re
import select
import socket
import tempfile
import threading
import time
import unittest
import unittest.mock

from tools import slots_api_test as client

WORDS = ("amber bridge candle dolphin engine feather garden hammer island jacket kettle lantern mirror needle orchard "
         "pepper quartz ribbon saddle timber umbrella velvet window yellow zipper").split()
TOKEN_S = 0.001


class Slot:
    def __init__(self):
        self.leftover = ""      # what an abandoned reply leaves behind


class FakeServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, slots=2, fault="", ctx=16384, counters=True):
        super().__init__(("127.0.0.1", 0), Handler)
        self.fault, self.ctx = fault, ctx
        self.slots, self.counters = slots, counters
        self.queued = self.leaked = 0
        self.free = [Slot() for _ in range({"one slot": 1, "three slots": 3}.get(fault, slots))]
        self.changed = threading.Condition()
        self.active = {}            # request -> its prompt
        self.rng = random.Random(1)
        self.posts = self.count = self.peak = 0
        self.last_stop = []

    @property
    def port(self):
        return self.server_address[1]

    def handle_error(self, request, address):
        pass                        # clients hang up here on purpose


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def answer(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        s = self.server
        if self.path == "/health":
            with s.changed:
                counters = {"slots": s.slots, "busy_slots": min(s.slots, len(s.active) + s.leaked), "queued_requests": s.queued} if s.counters else {}
            self.answer(200, {**counters, "status": "ok", "model": "neutrino-2", "gpu": "none", "sm": "fake", "vram_used_mib": 0.0, "vram_total_mib": 0.0,
                              "kv_mode": "q8", "max_seq": s.ctx})
        elif self.path == "/v1/models":
            self.answer(200, {"object": "list", "data": [{"id": "neutrino-2", "object": "model", "context_length": s.ctx}]})

    def closed(self):
        if not select.select([self.connection], [], [], 0)[0]:
            return False
        try:
            return not self.connection.recv(1, socket.MSG_PEEK)
        except OSError:
            return True

    def do_POST(self):
        s = self.server
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if req["max_tokens"] < 1:
            return self.answer(400, {"error": {"message": "'max_tokens' must be at least 1"}})
        with s.changed:
            s.posts += 1
            s.count += 1
            number = s.count
            if s.fault == "busy error" and not s.free:
                return self.answer(503, {"error": {"message": "busy"}})
            s.queued += 1
            while not s.free:
                s.changed.wait(0.02)
                if self.closed():
                    if s.fault != "queue keeps clients":
                        s.queued -= 1
                    return
            s.queued -= 1
            slot = s.free.pop()
            s.active[number] = json.dumps(req["messages"])
            s.peak = max(s.peak, len(s.active))
        try:
            self.generate(req, number, slot)
        finally:
            with s.changed:
                del s.active[number]
                s.free.append(slot)
                s.changed.notify_all()

    def pieces(self, req, number, slot):
        """One token after another, as a function of the prompt and the seed alone unless something is broken."""
        s = self.server
        prompt = s.active[number]
        shared = lambda: len(s.active) > 1
        if s.fault in ("shared schema", "shared random numbers"):
            # These act once, when a reply begins. On a loaded machine the other request of a pair can come after this one's 40 ms.
            end = time.monotonic() + 0.25
            while not shared() and time.monotonic() < end:
                time.sleep(0.005)
        schema = "response_format" in req
        if schema and not (s.fault == "shared schema" and shared()):
            yield from ('{"transport"', ': "ferry"', ', "indoors"', ": true", ', "days"', ': ["Tuesday"', "]}")
            return
        rng = s.rng if s.fault == "shared random numbers" and shared() else random.Random(req.get("seed", 0))
        words = 1000 if "detail" in prompt else 40
        leftover, slot.leftover = slot.leftover, ""
        for i in range(words):
            source = prompt + leftover
            if s.fault == "mixed streams" and shared() and i % 8 == 7:
                source = list(s.active.values())[-1]
            n = int(hashlib.sha256(f"{source}{i}".encode()).hexdigest(), 16)
            if req["temperature"]:
                n += rng.randrange(1000)
            yield WORDS[n % 25] + WORDS[n // 25 % 25] + (f"{i} " if i % 5 else ". ")

    def generate(self, req, number, slot):
        s = self.server
        stream, limit = req["stream"], req["max_tokens"]
        stops = req.get("stop", [])
        s.last_stop = stops
        head = {"id": f"chatcmpl-{number}", "object": "chat.completion.chunk", "created": 1, "model": "neutrino-2"}
        gone = crowded = False

        def send(event):
            nonlocal gone
            try:
                self.wfile.write(b"data: " + (event if type(event) is str else json.dumps(event)).encode() + b"\n\n")
            except OSError:
                gone = True

        def choice(delta, finish=None):
            return {**head, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(b": a comment\n\n")
            send(choice({"role": "assistant", "content": ""}))
        text, sent, tokens, finish = "", 0, 0, "stop"
        for piece in self.pieces(req, number, slot):
            crowded |= len(s.active) > 1
            if s.fault == "hang" and crowded and tokens == 20:
                time.sleep(3)
            time.sleep(TOKEN_S)
            tokens += 1
            text += piece
            stops_now = s.last_stop if s.fault == "shared stop words" else stops
            cut = min((text.find(x) for x in stops_now if x in text), default=-1)
            text = text[:cut] if cut >= 0 else text
            # Words that could be the start of a stop word are held back.
            hold = 0 if cut >= 0 else max((k for x in stops_now for k in range(1, len(x)) if text.endswith(x[:k])), default=0)
            if stream and not gone and len(text) - hold > sent:
                send(choice({"content": text[sent:len(text) - hold]}))
                sent = len(text) - hold
            if cut >= 0:
                break
            if tokens % 16 == 0 and self.closed():
                gone = True
            if gone and s.fault != "slot stays taken":
                break
            if tokens >= limit:
                finish = "length"
                break
        if gone:
            s.leaked += s.fault == "slot counted forever"
            if s.fault == "leftover state":
                slot.leftover = "x"
            return
        if s.fault == "wrong finish" and crowded:
            finish = "stop" if finish == "length" else "length"
        counted = tokens + (3 if s.fault == "wrong usage" and crowded else 0)
        prompt = len(s.active[number].split()) + 5
        usage = {"prompt_tokens": prompt, "completion_tokens": counted, "total_tokens": prompt + counted,
                 "prompt_tokens_details": {"cached_tokens": prompt - 1}}
        if s.fault == "shared ids" and crowded:
            head["id"] = "chatcmpl-1"
        if stream:
            if text[sent:]:
                send(choice({"content": text[sent:]}))
            send(choice({}, finish))
            send({**head, "choices": [], "usage": usage})
            if not (s.fault == "cut stream" and crowded):
                send("[DONE]")
        else:
            message = {"role": "assistant", "content": text}
            self.answer(200, {**head, "object": "chat.completion", "choices": [{"index": 0, "message": message, "finish_reason": finish}], "usage": usage})


class SlotsApiTest(unittest.TestCase):
    def setUp(self):
        patience = unittest.mock.patch.object(client, "PATIENCE", 2)
        patience.start()
        self.addCleanup(patience.stop)

    def run_client(self, *args, fault="", slots=2, ctx=16384, counters=True):
        server = FakeServer(slots, fault, ctx, counters)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                status = client.main(["--port", str(server.port), *args])
        finally:
            server.shutdown()
            server.server_close()
            thread.join()
        self.server = server
        return status, out.getvalue()

    def assert_caught(self, fault, *expected, args=(), counters=True):
        """Each of `expected` is a pattern for a check that must fail."""
        status, out = self.run_client(*args, fault=fault, counters=counters)
        failed = [line for line in out.splitlines() if line.startswith("FAIL ")]
        self.assertEqual(status, 1, out)
        for text in expected:
            self.assertTrue(any(re.match("FAIL " + text, line) for line in failed), f"{text!r} is not in:\n" + "\n".join(failed))
        self.assertFalse([line for line in failed if line.startswith("FAIL serial")], "the fault only shows under load")

    def test_healthy_smoke(self):
        status, out = self.run_client()
        self.assertEqual(status, 0, out)
        self.assertEqual(self.server.peak, 2)
        self.assertIn(" 0 could not be made", out)

    def test_health_without_counters(self):
        for slots in (1, 2):
            status, out = self.run_client("--slots", str(slots), slots=slots, counters=False)
            self.assertEqual(status, 0, out)
            self.assertIn("does not count busy slots", out)

    def test_replies_too_short_to_hold_a_slot(self):
        with unittest.mock.patch.object(client, "HOLD_TOKENS", 12):
            status, out = self.run_client()
        self.assertEqual(status, 0, out)
        self.assertIn("\nnote ", out)

    def test_healthy_full_and_baseline(self):
        with tempfile.TemporaryDirectory() as d:
            one, two = Path(d) / "one.json", Path(d) / "two.json"
            status, out = self.run_client("--slots", "1", "--json", str(one), slots=1)
            self.assertEqual(status, 0, out)
            self.assertEqual(self.server.peak, 1)
            status, out = self.run_client("--suite", "full", "--json", str(two), "--baseline", str(one))
            self.assertEqual(status, 0, out)
            self.assertIn("baseline: essay is unchanged", out)
            data = json.loads(two.read_text(encoding="utf-8"))
            self.assertIn("stop-word", data["serial"])
            self.assertTrue(all(c["ok"] for c in data["checks"]))
            data["serial"]["essay"][1] = "something else"
            two.write_text(json.dumps(data), encoding="utf-8")
            status, out = self.run_client("--baseline", str(two))
            self.assertEqual(status, 1)
            self.assertIn("FAIL baseline: essay differs", out)

    def test_other_slot_counts(self):
        status, out = self.run_client("--slots", "3", slots=3)
        self.assertEqual(status, 0, out)
        self.assertEqual(self.server.peak, 3)

    def test_streams_that_mix(self):
        self.assert_caught("mixed streams", r"distinct prefixes: .*text differs", r"(queue|disconnect), meanwhile: .*text differs")

    def test_state_left_by_an_abandoned_reply(self):
        self.assert_caught("leftover state", r"disconnect, next request: museum \(SSE\): text differs")

    def test_slot_not_freed_by_a_disconnect(self):
        for counters in (True, False):
            self.assert_caught("slot stays taken", "disconnect: the next reply began .* gone on for [0-9]{3}", counters=counters)
        self.assert_caught("slot counted forever", "queue: all slots are free afterwards: not seen")
        self.assert_caught("queue keeps clients", "queued disconnect: all slots are free afterwards: not seen", args=("--suite", "full"))

    def test_requests_that_take_turns(self):
        for counters in (True, False):
            self.assert_caught("one slot", "queue: 2 replies took turns", counters=counters)

    def test_queue_that_is_not_one(self):
        for counters in (True, False):
            self.assert_caught("three slots", "queue: request 3 did not wait", counters=counters)
        self.assert_caught("busy error", r"queue: ferry \(SSE\): HTTP 503")

    def test_wrong_ends(self):
        self.assert_caught("wrong usage", ".*usage does not add up")
        self.assert_caught("wrong finish", "distinct prefixes: .*same text, but finish stop")
        self.assert_caught("cut stream", r".*the stream ended without \[DONE\]")
        self.assert_caught("shared ids", ".*chunk of another reply")

    def test_shared_sampling_and_rules(self):
        full = ("--suite", "full")
        self.assert_caught("shared random numbers", "two seeds #[12]: seed-.*text differs", args=full)
        self.assert_caught("shared stop words", "stop word #[12]: .*text differs", args=full)
        self.assert_caught("shared schema", ".*#[12]: schema .*text differs", args=full)

    def test_hang_is_bounded(self):
        began = time.monotonic()
        self.assert_caught("hang", ".*no complete reply within", args=("--request-timeout", "1.5", "--timeout", "12"))
        self.assertLess(time.monotonic() - began, 14)

    def test_wrong_server_gets_no_requests(self):
        for args, ctx in (((), 65536), (("--kv", "q4"), 16384), (("--slots", "1"), 16384)):
            status, out = self.run_client(*args, ctx=ctx)
            self.assertEqual(status, 2, out)
            self.assertEqual(self.server.posts, 0)

    def test_port_must_be_explicit_and_not_the_default(self):
        for args in ([], ["--port", "8080"], ["--port", "0"]):
            with self.assertRaises(SystemExit) as e, contextlib.redirect_stderr(io.StringIO()):
                client.main(args)
            self.assertEqual(e.exception.code, 2)

    def test_no_server(self):
        with socket.socket() as s:      # bound, but not listening
            s.bind(("127.0.0.1", 0))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(client.main(["--port", str(s.getsockname()[1])]), 2)
        self.assertIn("no Neutrino-2 server", out.getvalue())


if __name__ == "__main__":
    unittest.main()
