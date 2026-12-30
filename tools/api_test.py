#!/usr/bin/env python3
"""End-to-end checks of the OpenAI-compatible server: tool calls (plain and streamed), a tool round trip
with prefix-cache reuse, stop sequences, usage chunks, content arrays, pictures, error responses and badly behaved clients.

Usage: tools/api_test.py [BASE_URL]   (default http://127.0.0.1:8080)   -- needs only the standard library.
"""
import base64, json, socket, struct, sys, time, urllib.error, urllib.parse, urllib.request, zlib

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080").rstrip("/")
TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Current weather for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}},
                   "required": ["city"]}}}]
failures = 0


def check(ok, what):
    global failures
    print(("ok   " if ok else "FAIL ") + what)
    failures += not ok


def post(body, raw=None):
    data = raw if raw is not None else json.dumps(body).encode()
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def chat(**body):
    status, text = post({"temperature": 0, **body})
    assert status == 200, (status, text)
    return json.loads(text)


def stream(**body):
    status, text = post({"temperature": 0, "stream": True, **body})
    assert status == 200, (status, text)
    events = [l[6:] for l in text.split("\n") if l.startswith("data: ")]
    assert events[-1] == "[DONE]", events[-3:]
    return [json.loads(e) for e in events[:-1]]


models = json.loads(urllib.request.urlopen(BASE + "/v1/models", timeout=30).read())
check(models["data"][0].get("context_length", 0) > 0, f"/v1/models context_length = {models['data'][0].get('context_length')}")

r = chat(messages=[{"role": "user", "content": "What is 17 times 23? Reply with the number only."}], reasoning_effort="none")
check("391" in (r["choices"][0]["message"]["content"] or ""), f"plain answer: {r['choices'][0]['message']['content']!r}")
check(r["choices"][0]["finish_reason"] == "stop", "finish_reason stop")

# Only the default system message matches this unrelated, fresh user turn.
probe = chat(messages=[{"role": "user", "content": str(time.time_ns())}], reasoning_effort="none", max_tokens=1)
system_tokens = probe["usage"]["prompt_tokens_details"]["cached_tokens"]
check(0 < system_tokens < probe["usage"]["prompt_tokens"] - 1, f"default system prefix: {system_tokens} tokens")

ask = [{"role": "user", "content": "What's the weather in Paris right now? Use celsius."}]
r = chat(messages=ask, tools=TOOLS, reasoning_effort="low")
msg = r["choices"][0]["message"]
calls = msg.get("tool_calls") or []
check(r["choices"][0]["finish_reason"] == "tool_calls", f"finish_reason {r['choices'][0]['finish_reason']}")
check(len(calls) == 1 and calls[0]["function"]["name"] == "get_weather", f"tool call: {calls}")
args = json.loads(calls[0]["function"]["arguments"]) if calls else {}
check(args.get("city", "").lower() == "paris", f"arguments {args}")
check(calls and calls[0]["id"].startswith("call_"), "tool call id")
check(not msg.get("content"), f"no answer text beside the call: {msg.get('content')!r}")

history = ask + [{"role": "assistant", "content": msg.get("content"), "reasoning_content": msg.get("reasoning_content"),
                  "tool_calls": calls},
                 {"role": "tool", "tool_call_id": calls[0]["id"] if calls else "x", "content": json.dumps({"temp_c": 7, "sky": "light rain"})}]
r2 = chat(messages=history, tools=TOOLS, reasoning_effort="low")
answer = r2["choices"][0]["message"]["content"] or ""
check("7" in answer, f"answer uses the tool result: {answer!r}")
cached = r2["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)
check(cached >= r["usage"]["prompt_tokens"], f"prefix cache reused {cached} of {r2['usage']['prompt_tokens']} prompt tokens "
      f"(previous prompt {r['usage']['prompt_tokens']} + generated {r['usage']['completion_tokens']})")

ev = stream(messages=[{"role": "user", "content": "Weather in Paris and in Tokyo, celsius?"}], tools=TOOLS,
            reasoning_effort="low", stream_options={"include_usage": True})
deltas = [e["choices"][0]["delta"] for e in ev if e["choices"]]
check(deltas[0].get("role") == "assistant", "first chunk carries the role")
scalls = {}
for d in deltas:
    for tc in d.get("tool_calls", []):
        c = scalls.setdefault(tc["index"], {"name": "", "arguments": "", "id": None})
        c["id"] = tc.get("id") or c["id"]
        c["name"] += tc.get("function", {}).get("name") or ""
        c["arguments"] += tc.get("function", {}).get("arguments") or ""
cities = sorted(json.loads(c["arguments"]).get("city", "") for c in scalls.values())
check(cities == ["Paris", "Tokyo"], f"streamed parallel calls: {list(scalls.values())}")
finals = [e["choices"][0]["finish_reason"] for e in ev if e["choices"] and e["choices"][0]["finish_reason"]]
check(finals == ["tool_calls"], f"streamed finish_reason {finals}")
check(ev[-1]["choices"] == [] and ev[-1]["usage"]["completion_tokens"] > 0, "usage chunk last")
check(not any(d.get("content") for d in deltas), "no header names leaked into streamed content")

r = chat(messages=[{"role": "user", "content": "Count from 1 to 10, separated by spaces."}], reasoning_effort="none", stop=[" 5"])
c = r["choices"][0]["message"]["content"]
check(c.strip().endswith("4") and "5" not in c, f"stop sequence: {c!r}")

r = chat(messages=[{"role": "system", "content": [{"type": "text", "text": "Answer in one word."}]},
                   {"role": "user", "content": [{"type": "text", "text": "Capital of France?"}]}], reasoning_effort="none")
check("paris" in (r["choices"][0]["message"]["content"] or "").lower(), f"content arrays: {r['choices'][0]['message']['content']!r}")

r = chat(messages=[{"role": "user", "content": "Say hello."}], reasoning_effort="none", max_tokens=3)
check(r["choices"][0]["finish_reason"] == "length" and r["usage"]["completion_tokens"] == 3, f"max_tokens -> length ({r['usage']})")

status, text = post(None, raw=b"{not json")
check(status == 400 and "error" in json.loads(text), f"invalid JSON -> {status}")
status, text = post({"messages": [{"role": "user", "content": "word " * (models["data"][0]["context_length"] + 10)}]})
check(status == 400 and json.loads(text)["error"].get("code") == "context_length_exceeded", f"too long -> {status} {text[:120]}")
status, text = post({"messages": [{"role": "user", "content": "x"}], "reasoning_effort": "turbo"})
check(status == 400, f"unknown effort -> {status}")
status, text = post({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,"}}]}]})
check(status == 400 and ("image" in text or "picture" in text), f"image without data -> {status}")

if "image" in models["data"][0]["architecture"]["input_modalities"]:
    def png(color, side=200):
        chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        rows = zlib.compress((b"\0" + bytes(color) * side) * side)
        raw = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0)) + chunk(b"IDAT", rows) + chunk(b"IEND", b"")
        return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(raw).decode()}}

    question = {"type": "text", "text": "Which colour fills this picture? Answer in one word."}
    cached = []
    for name, color in (("red", (230, 20, 20)), ("blue", (20, 40, 230)), ("blue", (20, 40, 230))):    # same size: only the pixels tell them apart
        r = chat(messages=[{"role": "user", "content": [png(color), question]}], reasoning_effort="none", temperature=0, max_tokens=20)
        cached.append(r["usage"]["prompt_tokens_details"]["cached_tokens"])
        check(name in (r["choices"][0]["message"]["content"] or "").lower(), f"a {name} picture: {r['choices'][0]['message']['content']!r} ({r['usage']})")
    check(cached[1] <= system_tokens and cached[2] == r["usage"]["prompt_tokens"] - 1,
          f"the same picture again is reused, another one is not: {cached}")
    r = chat(messages=[{"role": "user", "content": "Look at the page."},
                       {"role": "assistant", "content": "", "tool_calls": [{"id": "s", "type": "function", "function": {"name": "screenshot", "arguments": "{}"}}]},
                       {"role": "tool", "tool_call_id": "s", "content": [png((20, 180, 40)), {"type": "text", "text": "Screenshot taken."}]},
                       {"role": "user", "content": "Which colour fills the screenshot? Answer in one word."}], reasoning_effort="none", temperature=0, max_tokens=20)
    check("green" in (r["choices"][0]["message"]["content"] or "").lower(), f"a picture in a tool result: {r['choices'][0]['message']['content']!r}")

# ---- Replies that must follow rules ----
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["city", "continent", "rivers", "population"], "properties": {
    "city": {"type": "string"}, "continent": {"enum": ["Africa", "Asia", "Europe"]}, "population": {"type": "integer"},
    "rivers": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 2}}}
paris = [{"role": "user", "content": "Tell me about Paris, France in one sentence."}]      # asks for prose on purpose
for how in ({"reasoning_effort": "none"}, {"reasoning_effort": "low"}, {"reasoning_effort": "none", "temperature": 1, "seed": 3}):
    r = chat(messages=paris, response_format={"type": "json_schema", "json_schema": {"name": "city", "strict": True, "schema": SCHEMA}}, max_tokens=600, **how)
    text = r["choices"][0]["message"]["content"]
    v = json.loads(text)
    check(set(v) == set(SCHEMA["properties"]) and v["continent"] == "Europe" and type(v["population"]) is int and 1 <= len(v["rivers"]) <= 2
          and r["choices"][0]["finish_reason"] == "stop", f"json_schema {how}: {text}")
r = chat(messages=paris, response_format={"type": "json_object"}, reasoning_effort="none", max_tokens=600)
check(type(json.loads(r["choices"][0]["message"]["content"])) is dict, f"json_object: {r['choices'][0]['message']['content'][:80]!r}")
NEWS = {"type": "function", "function": {"name": "get_news", "parameters": {"type": "object", "properties": {"topic": {"type": "string"}}, "required": ["topic"]}}}
for choice, effort in (("required", "low"), ("required", "none"), ({"type": "function", "function": {"name": "get_news"}}, "low")):
    r = chat(messages=[{"role": "user", "content": "Say hello."}], tools=TOOLS + [NEWS], tool_choice=choice, reasoning_effort=effort, max_tokens=600)
    calls = r["choices"][0]["message"].get("tool_calls") or []
    named = {c["function"]["name"] for c in calls}
    check(named and not r["choices"][0]["message"].get("content") and (named == {"get_news"} if choice != "required" else named <= {"get_news", "get_weather"}) and
          all(json.loads(c["function"]["arguments"]) for c in calls), f"tool_choice {choice if type(choice) is str else 'by name'}, effort {effort}: {[c['function'] for c in calls]}")
hi = [{"role": "user", "content": "What's the weather in Paris right now?"}]
for choice in ("auto", "none"):
    r = chat(messages=hi, tools=TOOLS + [NEWS], tool_choice=choice, reasoning_effort="low", max_tokens=600)
cached, n = r["usage"]["prompt_tokens_details"]["cached_tokens"], r["usage"]["prompt_tokens"]
check(not r["choices"][0]["message"].get("tool_calls") and r["choices"][0]["message"]["content"] and n - cached < 10,
      f"tool_choice none: no call, {cached} of {n} prompt tokens reused: {r['choices'][0]['message']['content']!r}")
for bad in ({"tool_choice": "required"}, {"tools": TOOLS, "tool_choice": {"type": "function", "function": {"name": "nope"}}}, {"n": 2}, {"logprobs": True},
            {"response_format": {"type": "xml"}}, {"response_format": {"type": "json_schema", "json_schema": {"schema": {"$ref": "#/$defs/none"}}}}):
    status, text = post({"messages": ask, **bad})
    check(status == 400, f"{bad} -> {status}")

# A reasoning cap must leave the requested output mode in effect.
bounded = dict(messages=[{"role": "user", "content": "Return a JSON object with ok set to true."}],
               reasoning_effort="high", reasoning_budget_tokens=3, max_tokens=96,
               response_format={"type": "json_schema", "json_schema": {"name": "ok", "strict": True,
                                "schema": {"type": "object", "properties": {"ok": {"const": True}}, "required": ["ok"],
                                           "additionalProperties": False}}})
r = chat(**bounded)
count = r["usage"]["completion_tokens_details"]["reasoning_tokens"]
check(0 <= count <= 3 and json.loads(r["choices"][0]["message"]["content"]).get("ok") is True
      and r["choices"][0]["finish_reason"] == "stop", "a short reasoning budget still permits a schema answer")
ev = stream(**bounded, stream_options={"include_usage": True})
content = "".join(c["delta"].get("content") or "" for e in ev for c in e["choices"])
check(json.loads(content).get("ok") is True and ev[-1]["usage"]["completion_tokens_details"]["reasoning_tokens"] == count,
      "streamed answer and reasoning usage agree with the greedy reply")
r = chat(messages=hi, tools=TOOLS, tool_choice="required", parallel_tool_calls=False,
         reasoning_budget_tokens=0, max_tokens=128)
m = r["choices"][0]["message"]
check(not m.get("reasoning_content") and r["usage"]["completion_tokens_details"]["reasoning_tokens"] == 0
      and r["choices"][0]["finish_reason"] == "tool_calls" and m["tool_calls"][0]["function"]["name"] == "get_weather",
      "zero reasoning budget still permits a required tool call")

# ---- Unusual parameters ----
def tokens(text):
    return chat(messages=[{"role": "user", "content": text}], reasoning_effort="none", max_tokens=1)["usage"]["prompt_tokens"]


check(post({"messages": ask, "max_tokens": 0})[0] == 400, "max_tokens 0 -> 400")
r = chat(messages=ask, reasoning_effort="none", max_tokens=2, temperature=0.5, top_k=1e300, seed=-1, repetition_penalty=1)
check(r["usage"]["completion_tokens"] == 2, "huge top_k, negative seed, repetition_penalty")
check(tokens("a<|end_message|>b") > tokens("ab") + 3, "special tokens in a message are plain text")
for n in range(1, 4):   # a reply cut inside a character must still be valid UTF-8 (post() decodes strictly)
    r = chat(messages=[{"role": "user", "content": "Reply with exactly this: 🦩🦩🦩"}], reasoning_effort="none", max_tokens=n)
check(True, "replies cut inside a character decode")


# ---- Badly behaved clients ----
def raw(data, wait=20):
    """Send bytes, return what comes back."""
    url = urllib.parse.urlparse(BASE)
    with socket.create_connection((url.hostname, url.port or 80), timeout=wait) as s:
        s.sendall(data)
        out = b""
        while chunk := s.recv(65536):
            out += chunk
    return out.decode()


def request(headers, body=b"", method="POST", path="/v1/chat/completions"):
    lines = [f"{method} {path} HTTP/1.1", "Host: x", f"Content-Length: {len(body)}", *headers]
    return "\r\n".join(lines).encode() + b"\r\n\r\n" + body


bad = b"{not json"
check(" 431 " in raw(b"GET / HTTP/1.1\r\nX: " + b"x" * 70000), "endless header -> 431")
check(" 411 " in raw(b"POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n"), "chunked body -> 411")
check(" 403 " in raw(request(["Origin: https://example.com", "Content-Type: text/plain"], bad)), "cross-site form post -> 403")
r = raw(request(["Origin: https://example.com", "Content-Type: application/json"], bad))
check(" 400 " in r and "Access-Control-Allow-Origin" not in r, "other sites cannot read replies")
r = raw(request(["Origin: http://localhost:3000", "Content-Type: application/json"], bad))
check("Access-Control-Allow-Origin: http://localhost:3000" in r, "pages on this machine can")
check(" 200 " in raw(request([], method="GET", path="/health?x=1")), "query string")

# A client that leaves while a long prompt is read must not keep the server busy, and what was read is kept.
words = " ".join(f"item{i}" for i in range(min(1500, models["data"][0]["context_length"] // 4)))
long_chat = {"messages": [{"role": "user", "content": f"Run {time.time_ns()}\n" + words + "\nReply with OK."}], "reasoning_effort": "none", "max_tokens": 3, "temperature": 0}
# The initial event is sent once this request owns a slot, before reading
# the prompt. Disconnect during the first batch even on a fast GPU.
req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps({**long_chat, "stream": True}).encode(),
                             headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=30) as gone:
    first = gone.readline()
    assert first.startswith(b"data: ") and json.loads(first[6:])["choices"][0]["delta"]["role"] == "assistant", first
    time.sleep(0.1)
# Another slot can start a retry while the first is still finishing a
# prefill chunk. Test reuse once the partial prompt is available to it.
deadline = time.monotonic() + 30
while True:
    status = json.loads(urllib.request.urlopen(BASE + "/health", timeout=30).read())
    if not status.get("busy_slots", 0):
        break
    if time.monotonic() >= deadline:
        raise RuntimeError("the abandoned request did not release its slot")
    time.sleep(0.05)
r = chat(**long_chat)
usage = r["usage"]
cached = usage["prompt_tokens_details"]["cached_tokens"]
# A completed request can reuse all but its final token. Prompt batches
# hold at most 1,024 tokens, so only require partial progress when a
# second batch was necessary even after restoring the system message.
last = usage["prompt_tokens"] - 1
if last > system_tokens + 1024:
    check(system_tokens < cached < last,
          f"a repeated request goes on where the abandoned one stopped: {cached} of {last + 1} tokens")
else:
    check(system_tokens < cached <= last, f"retry reuses {cached} user and system tokens in a short prompt")

system = {"role": "system", "content": "You are Neutrino-2. Words to remember: " + words[:len(words) // 3]}
for text in ("Reply with OK.", "Reply with YES."):
    r = chat(messages=[system, {"role": "user", "content": text}], reasoning_effort="none", max_tokens=3)
usage = r["usage"]
cached = usage["prompt_tokens_details"]["cached_tokens"]
check(usage["prompt_tokens"] - cached < 30, f"a new chat reuses the system message: {cached} of {usage['prompt_tokens']} tokens")
r = chat(messages=[system, {"role": "user", "content": text}], reasoning_effort="none", max_tokens=3)
check(r["usage"]["prompt_tokens_details"]["cached_tokens"] == usage["prompt_tokens"] - 1, "a retry reads one token")

print("all passed" if not failures else f"{failures} FAILED")
sys.exit(1 if failures else 0)
