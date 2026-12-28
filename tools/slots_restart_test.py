#!/usr/bin/env python3
"""Run an isolated two-slot server three times. Exercise stalled reads,
interrupted replies and on-disk cache reuse. See tests/slots.md.
"""
import argparse
import concurrent.futures
import contextlib
import http.client
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import tempfile
import time

HOST = "127.0.0.1"
PATH = "/v1/chat/completions"


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def prompt(i, long):
    if long:
        text = ("birch " if i == 0 else "peach ") * 1220 + f"\nReturn only the number {67 + i}."
    else:
        text = (f"Write a 6000 word story in 12 chapters about a crew of {7 + i} explorers "
                "charting a new ocean on a distant planet. Include long conversations and descriptions. "
                "Write the full text of every chapter in this reply, beginning with chapter one.")
    return dict(messages=[dict(role="user", content=text)], temperature=0 if long else .6,
                seed=222 + i, max_tokens=20 if long else 192, reasoning_effort="none")


class Client:
    def __init__(self, port, stack):
        self.port = port
        self.stack = stack

    def request(self, data=None):
        with contextlib.closing(http.client.HTTPConnection(HOST, self.port, timeout=60)) as c:
            if data is None:
                c.request("GET", "/health")
            else:
                c.request("POST", PATH, json.dumps(data), {"Content-Type": "application/json"})
            with c.getresponse() as r:
                check(r.status == 200, f"unexpected HTTP {r.status}")
                return json.load(r)

    def wait(self, busy, queued):
        end = time.monotonic() + 20
        while True:
            h = self.request()
            if (h["busy_slots"], h["queued_requests"]) == (busy, queued):
                return
            check(time.monotonic() < end, f"expected {busy} busy and {queued} queued, got {h}")
            time.sleep(.01)

    def stall(self):
        # A blocked recv used to keep the listener alive for a further 30 s on Windows.
        for fragment in (b"GET /health HTTP/1.1\r\nHost:",
                         b"POST /v1/chat/completions HTTP/1.1\r\nHost: local\r\nContent-Length: 42\r\n\r\n{"):
            s = self.stack.enter_context(socket.create_connection((HOST, self.port), 5))
            s.sendall(fragment)
        self.request()   # both connections have reached the listener
        time.sleep(.1)

    def begin(self, data, queued=False):
        # A slow prefill can take longer than the server's 10-second SSE heartbeat.
        c = self.stack.enter_context(contextlib.closing(http.client.HTTPConnection(HOST, self.port, timeout=60)))
        c.request("POST", PATH, json.dumps(dict(data, stream=True)), {"Content-Type": "application/json"})
        if queued:
            return
        r = self.stack.enter_context(c.getresponse())
        check(r.status == 200, f"stream failed with HTTP {r.status}")
        for line in r:
            if not line.startswith(b"data: "):
                continue
            check(line.strip() != b"data: [DONE]", "stream ended before its first text")
            if json.loads(line[6:])["choices"][0]["delta"].get("content"):
                return
        raise RuntimeError("stream ended unexpectedly")


@contextlib.contextmanager
def server(args, root, run):
    with socket.socket() as s:
        s.bind((HOST, 0))
        port = s.getsockname()[1]
    cmd = [args.exe, "--serve", "--no-browser", "--port", str(port), "--slots", "2",
           "--ctx", str(args.ctx), "--kv", "q8", "--weights", args.weights, "--tokenizer", args.tokenizer,
           "--cache-dir", str(root), "--cache-size", "1536"]
    if args.draft:
        cmd += ["--draft", args.draft]
    if args.batch_decode:
        cmd += ["--batch-decode"]
    if run != 2 and args.cap:
        cmd += ["--vram-cap", str(args.cap)]
    log = root / f"server-{run}.log"
    with log.open("wb") as output, contextlib.ExitStack() as connections:
        p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                             creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0)
        try:
            end = time.monotonic() + 120
            while f"http://{HOST}:{port}/".encode() not in log.read_bytes():
                check(p.poll() is None and time.monotonic() < end, "server failed to start")
                time.sleep(.1)
            c = Client(port, connections)
            h = c.request()
            check((h["slots"], h["max_seq"], h["kv_mode"]) == (2, args.ctx, "q8"), h)
            if args.batch_decode:
                check(h.get("batch_decode"), "expected batch decode")
            if args.cap:
                target = "VRAM" if run == 2 else "RAM"
                check(log.read_text(errors="replace").count("MiB in " + target) >= 2,
                      f"expected both checkpoint sets in {target}. Check --cap for this build.")
            print(f"run {run}, {h['vram_used_mib']} MiB allocated", flush=True)
            yield c
            before = time.monotonic()
            p.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGTERM)
            # Saving both slots may take long on a busy disk. A blocked recv would take 30 s.
            check(p.wait(timeout=25) == 0, f"server exited with {p.returncode}")
            check(b"All slots drained" in log.read_bytes(), "missing clean shutdown")
            print(f"run {run} drained in {time.monotonic()-before:.2f} s", flush=True)
        except BaseException:
            print(log.read_text(errors="replace")[-1500:])
            raise
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()


def signature(r):
    usage = r["usage"]
    check(usage["completion_tokens"] > 0, "empty reply")
    return r["choices"], usage["prompt_tokens"], usage["completion_tokens"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("exe", "weights", "tokenizer", "draft"):
        parser.add_argument("--" + key, required=key != "draft", type=Path)
    parser.add_argument("--cap", type=int, help="force the first and last runs onto host checkpoints with this VRAM cap in MiB")
    parser.add_argument("--ctx", type=int, default=16384, help="context per slot")
    parser.add_argument("--batch-decode", action="store_true", help="require grouped rows before interrupting the two replies")
    args = parser.parse_args()
    args.exe = args.exe.resolve(strict=True)
    small = [dict(prompt(0, False), seed=222 + i) for i in range(2)]
    large = [prompt(i, True) for i in range(2)]
    with tempfile.TemporaryDirectory(prefix="neutrino-slots-") as folder:
        root = Path(folder)
        with server(args, root, 1) as c:
            references = [signature(c.request(p)) for p in small]
            check(references[0][0] != references[1][0], "expected distinct replies to the same prompt")
            with concurrent.futures.ThreadPoolExecutor(2) as pool:
                completed = [signature(r) for r in pool.map(c.request, large)]
            c.wait(0, 0)
            c.stall()
        states = list(root.glob("slot-*/*.n2state"))
        check(len({f.parent for f in states}) == 2, "not all completed states saved")
        with server(args, root, 2) as c:
            c.stall()
            # Neither long prompt has a checkpoint in the short one. With
            # both slots idle and unused, the first seed goes to slot 0.
            for data in small:
                c.begin(data)
            if args.batch_decode:
                end = time.monotonic() + 10
                while c.request()["decode_steps_by_width"][1] < 8:
                    check(time.monotonic() < end, "two decodes did not group before shutdown")
                    time.sleep(.01)
            c.begin(large[0], queued=True)
            c.wait(2, 1)
        def pending():
            return sorted(p.parent.name for p in root.glob("slot-*/*.reply.n2state"))

        check(pending() == ["slot-0", "slot-1"], "missing resumable replies")
        with server(args, root, 3) as c:
            # A prompt-only tie would give the second seed to slot 0 and
            # silently regenerate exactly the same text from scratch.
            for i in (1, 0):
                r = c.request(small[i])
                u = r["usage"]
                check(signature(r) == references[i], "resumed seeded reply differs from the uninterrupted reply")
                check(u["prompt_tokens_details"]["cached_tokens"] == u["prompt_tokens"], f"reply did not resume, {u}")
                check(pending() == (["slot-0"] if i else []), "wrong reply retired")
            for i in (1, 0):
                r = c.request(large[i])
                u = r["usage"]
                check(signature(r) == completed[i], "restored output differs")
                check(u["prompt_tokens"] > 1024 and u["prompt_tokens_details"]["cached_tokens"] == u["prompt_tokens"] - 1,
                      f"did not restore the prompt checkpoint, {u}")
            c.wait(0, 0)
        check(not list(root.glob("slot-*/*.reply.n2state")), "finished reply still marked resumable")
    print("PASS stalled clients, completed states, queued request, two exact resumed seeded replies")


if __name__ == "__main__":
    main()
