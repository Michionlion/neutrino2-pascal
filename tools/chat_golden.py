#!/usr/bin/env python3
"""Render test conversations with Fermion's official chat_template.jinja and write tests/chat_golden.json.

build/test_chat_format checks that the C++ renderer (src/chat_format.h) produces the same bytes.

The template is rendered the way HuggingFace transformers renders it: an ImmutableSandboxedEnvironment
with trim_blocks/lstrip_blocks and loopcontrols, and tojson = json.dumps(ensure_ascii=False).

Usage: tools/chat_golden.py [--template PATH]   (default: download it from Hugging Face at REVISION)
"""
import argparse, hashlib, json, pathlib, sys, urllib.request
from jinja2.sandbox import ImmutableSandboxedEnvironment

ROOT = pathlib.Path(__file__).resolve().parent.parent
REVISION = "8b242b071c7ff77d34a57c42deb4450d36ce7c27"
TEMPLATE_URL = f"https://huggingface.co/FermionResearch/Neutrino-2/resolve/{REVISION}/chat_template.jinja"
TEMPLATE_SHA256 = "e0246c3b9a0cc37fc74a1f00fbd80179010692700c8bb5c514bc8f9466b00c23"
# The template on Hugging Face says "an AI assistant by Fermion Research"; the fermion-research wheel's copy
# and this engine say "a model by Fermion Research". The engine keeps its wording, so the golden file does too.
HF_IDENTITY = "You are Neutrino-2, an AI assistant by Fermion Research."
ENGINE_IDENTITY = "You are Neutrino-2, a model by Fermion Research."

WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Current weather for a city",
    "parameters": {"type": "object", "required": ["city"],
                   "properties": {"unit": {"type": "string", "enum": ["c", "f"], "default": "c"},
                                  "city": {"type": "string", "description": "City name, e.g. Zürich"}}}}}
SEARCH = {"type": "function", "function": {
    "name": "search_files", "description": "Search the workspace for text",
    "parameters": {"type": "object", "properties": {
        "query": {"type": "string"}, "max_results": {"type": "integer", "minimum": 1, "maximum": 100},
        "threshold": {"type": "number", "default": 0.5, "minimum": 1e-7, "maximum": 1e16},
        "weights": {"type": "array", "items": {"type": "number"}, "default": [0.1, 100.0, 0.30000000000000004, -2.5e-5]},
        "regex": {"type": "boolean", "default": False}, "scope": {"type": ["string", "null"], "default": None}}}}}
BARE = {"name": "noop"}  # a tool given without the {"type","function"} wrapper, no description or parameters

def call(cid, name, args):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": args}}

CASES = [
    {"name": "user_only", "messages": [{"role": "user", "content": "Hello!"}]},
    {"name": "system_plain", "messages": [{"role": "system", "content": "Be terse."}, {"role": "user", "content": "Hi"}]},
    {"name": "system_mentions_neutrino", "messages": [{"role": "system", "content": "  You are NEUTRINO, a pirate.  "}, {"role": "user", "content": "Hi"}]},
    {"name": "system_blank", "messages": [{"role": "system", "content": " \n "}, {"role": "user", "content": "Hi"}]},
    {"name": "developer_then_system", "messages": [{"role": "developer", "content": "Rule one."}, {"role": "system", "content": "Rule two."}, {"role": "user", "content": "Hi"}]},
    {"name": "multi_turn_reasoning", "opts": {"reasoning_effort": "high"}, "messages": [
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "content": "4", "reasoning_content": "Simple addition."},
        {"role": "user", "content": "And 3+3?"}]},
    {"name": "assistant_reasoning_only", "messages": [
        {"role": "user", "content": "Think."}, {"role": "assistant", "content": "", "reasoning_content": "Hmm."},
        {"role": "user", "content": "Go on."}]},
    {"name": "empty_user", "messages": [{"role": "user", "content": ""}]},
    {"name": "null_content_user", "messages": [{"role": "user", "content": None}, {"role": "user", "content": "x"}]},
    {"name": "effort_none", "opts": {"reasoning_effort": "none"}, "messages": [{"role": "user", "content": "Hi"}]},
    {"name": "effort_none_caps", "opts": {"reasoning_effort": " None "}, "messages": [{"role": "user", "content": "Hi"}]},
    {"name": "effort_number", "opts": {"reasoning_effort": 0.3}, "messages": [{"role": "user", "content": "Hi"}]},
    {"name": "effort_zero", "opts": {"reasoning_effort": 0}, "messages": [{"role": "user", "content": "Hi"}]},
    {"name": "effort_minimal", "opts": {"reasoning_effort": "minimal"}, "messages": [{"role": "user", "content": "Hi"}]},
    {"name": "effort_max", "opts": {"reasoning_effort": "max"}, "messages": [{"role": "user", "content": "Hi"}]},
    {"name": "thinking_disabled", "opts": {"enable_thinking": False, "reasoning_effort": "high"}, "messages": [{"role": "user", "content": "Hi"}]},
    {"name": "no_generation_prompt", "opts": {"reasoning_effort": "none", "add_generation_prompt": False}, "messages": [{"role": "user", "content": "Hi"}]},
    {"name": "ends_with_assistant", "opts": {"reasoning_effort": "none"}, "messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]},
    {"name": "only_system", "messages": [{"role": "system", "content": "Just a system prompt."}]},
    {"name": "no_messages", "messages": []},
    {"name": "tools_declared", "tools": [WEATHER, SEARCH, BARE], "messages": [{"role": "system", "content": "Use tools."}, {"role": "user", "content": "Weather in Zürich? ☕"}]},
    {"name": "tool_round_trip", "tools": [WEATHER], "opts": {"reasoning_effort": "low"}, "messages": [
        {"role": "user", "content": "Weather in Paris and Tokyo?"},
        {"role": "assistant", "content": None, "reasoning_content": "Call both.", "tool_calls": [
            call("call_0", "get_weather", {"unit": "c", "city": "Paris"}),
            call("call_1", "get_weather", {"city": "Tokyo", "unit": "c"})]},
        {"role": "tool", "tool_call_id": "call_0", "content": "{\"temp_c\": 7}"},
        {"role": "tool", "tool_call_id": "call_1", "content": "{\"temp_c\": 12}"},
        {"role": "user", "content": "Thanks"}]},
    {"name": "tool_call_with_text", "tools": [SEARCH], "messages": [
        {"role": "user", "content": "Find it"},
        {"role": "assistant", "content": "Searching now.", "tool_calls": [
            call("a", "search_files", {"query": "TODO \"quoted\"\n", "weights": [1, 2.0, 1e-7],
                                       "opts": {"z": True, "a": None, "nested": {"b": 1, "a": "ü"}}, "max_results": 5})]},
        {"role": "tool", "name": "search_files", "content": "3 matches"}]},
    {"name": "tool_call_empty_args", "tools": [BARE], "messages": [
        {"role": "user", "content": "noop"},
        {"role": "assistant", "content": "", "tool_calls": [call("n", "noop", {})]},
        {"role": "tool", "tool_call_id": "n", "content": "done"}]},
    {"name": "tool_message_unknown_id", "messages": [
        {"role": "user", "content": "x"}, {"role": "tool", "tool_call_id": "missing", "content": "orphan"}]},
    {"name": "assistant_named", "messages": [
        {"role": "user", "content": "x"}, {"role": "assistant", "name": "helper", "content": "hi"}, {"role": "user", "content": "y"}]},
    {"name": "content_parts", "messages": [
        {"role": "system", "content": [{"type": "text", "text": "Part A. "}, "Part B"]},
        {"role": "user", "content": [{"type": "text", "text": "one"}, {"type": "input_text", "text": "two"}, {"text": "three"}, "four"]}]},
    {"name": "system_parts_neutrino", "messages": [
        {"role": "system", "content": [{"type": "text", "text": "You are Neutrino-2."}]}, {"role": "user", "content": "Hi"}]},
    {"name": "images_user", "messages": [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}, {"type": "text", "text": "What is this?"},
                                     {"type": "input_image", "image_url": "data:image/png;base64,AQ=="}]},
        {"role": "assistant", "content": "A cat."}, {"role": "user", "content": "Sure?"}]},
    {"name": "images_tool", "tools": [SEARCH], "messages": [
        {"role": "user", "content": "Find it"},
        {"role": "assistant", "content": "", "tool_calls": [call("a", "search_files", {"query": "x"})]},
        {"role": "tool", "tool_call_id": "a", "content": [{"type": "text", "text": "a screenshot"}, {"type": "image", "image": "data:image/png;base64,AA=="}]}]},
    {"name": "control_chars", "messages": [{"role": "user", "content": "tab\there\u0001 nul-ish \u2028 end"}]},
]

def load_template(path):
    if path:
        return pathlib.Path(path).read_text()
    data = urllib.request.urlopen(TEMPLATE_URL, timeout=60).read()
    got = hashlib.sha256(data).hexdigest()
    if got != TEMPLATE_SHA256:
        sys.exit(f"chat_template.jinja sha256 {got} != pinned {TEMPLATE_SHA256}")
    return data.decode()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template")
    ap.add_argument("--out", default=str(ROOT / "tests" / "chat_golden.json"))
    a = ap.parse_args()
    src = load_template(a.template)
    if HF_IDENTITY not in src and ENGINE_IDENTITY not in src:
        sys.exit("default identity line not found in the template")
    src = src.replace(HF_IDENTITY, ENGINE_IDENTITY)
    src = src.replace("{%- generation -%}", "").replace("{%- endgeneration -%}", "")

    def raise_exception(msg):
        raise RuntimeError(msg)

    def tojson(x, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=False, indent=indent, separators=separators, sort_keys=sort_keys)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.globals["raise_exception"] = raise_exception
    env.filters["tojson"] = tojson
    tmpl = env.from_string(src)

    out = []
    for c in CASES:
        opts = dict(c.get("opts", {}))
        kwargs = {"messages": c["messages"], "add_generation_prompt": opts.pop("add_generation_prompt", True), **opts}
        if "tools" in c:
            kwargs["tools"] = c["tools"]
        out.append({**c, "expected": tmpl.render(**kwargs)})
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(f"wrote {len(out)} cases to {a.out}")

if __name__ == "__main__":
    main()
