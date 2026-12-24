#!/usr/bin/env python3
"""End-to-end checks of the OpenAI-compatible server: tool calls (plain and streamed), a tool round trip
with prefix-cache reuse, stop sequences, usage chunks, content arrays and error responses.

Usage: tools/api_test.py [BASE_URL]   (default http://127.0.0.1:8080)   -- needs only the standard library.
"""
import json, sys, urllib.error, urllib.request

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
check(status == 400 and "image" in text, f"image -> {status}")

print("all passed" if not failures else f"{failures} FAILED")
sys.exit(1 if failures else 0)
