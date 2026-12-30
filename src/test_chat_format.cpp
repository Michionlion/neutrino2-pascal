// Checks src/chat_format.h against tests/chat_golden.json (rendered by tools/chat_golden.py from the
// official jinja template), and checks the tool-call output parser on the model's own output format.
// Build: g++ -std=c++20 -O2 -Isrc src/test_chat_format.cpp -o build/test_chat_format
#include "chat_format.h"
#include "tool_parser.h"
#include <chrono>
#include <cstdio>
#include <fstream>
#include <sstream>

static int failures = 0;

static void expect(bool ok, const std::string& what) {
    if (!ok) { ++failures; printf("FAIL %s\n", what.c_str()); }
}

static std::string first_diff(const std::string& a, const std::string& b) {
    size_t i = 0;
    while (i < a.size() && i < b.size() && a[i] == b[i]) ++i;
    size_t s = i > 40 ? i - 40 : 0;
    return "at byte " + std::to_string(i) + "\n  got:      " + json::escape(a.substr(s, 120)) +
           "\n  expected: " + json::escape(b.substr(s, 120));
}

// Same conversation with every tool call's arguments object replaced by its JSON string.
static json::Value stringify_args(json::Value msgs) {
    for (auto& m : msgs.arr) {
        for (auto& kv : m.obj) {
            if (kv.first != "tool_calls" || !kv.second.is_array()) continue;
            for (auto& tc : kv.second.arr)
                for (auto& f : tc.obj)
                    if (f.first == "function")
                        for (auto& a : f.second.obj)
                            if (a.first == "arguments" && a.second.is_object())
                                a.second = json::Value::make_string(json::dump(a.second));
        }
    }
    return msgs;
}

static void golden(const char* path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { printf("FAIL cannot open %s\n", path); ++failures; return; }
    std::stringstream ss;
    ss << f.rdbuf();
    json::Value cases = json::parse(ss.str());
    int n = 0;
    for (const auto& c : cases.arr) {
        std::string name = c.get_string("name");
        chat::Options o;
        const json::Value* opts = c.get("opts");
        if (opts) {
            o.reasoning_effort = opts->get("reasoning_effort");
            o.enable_thinking = opts->get("enable_thinking");
            o.add_generation_prompt = opts->get_bool("add_generation_prompt", true);
        }
        std::vector<const std::string*> images;
        o.images = &images;
        const json::Value* tools = c.get("tools");
        std::string expected = c.get_string("expected");
        for (int variant = 0; variant < 2; ++variant) {
            json::Value msgs = variant ? stringify_args(*c.get("messages")) : *c.get("messages");
            for (bool explicit_true : {false, true}) {
                chat::Options settings = o;
                if (explicit_true) settings.add_default_identity = true;
                images.clear();
                std::string got;
                try {
                    got = chat::render(msgs, tools, settings);
                } catch (const std::exception& e) {
                    got = std::string("<exception: ") + e.what() + ">";
                }
                expect(got == expected, name + (variant ? " (string arguments)" : "") +
                       (explicit_true ? " (explicit identity)" : "") + ": " + first_diff(got, expected));
                ++n;
            }
        }
    }
    printf("golden: %d renders checked\n", n);
}

static void identity() {
    auto system_text = [](const std::string& s) { return "<|message_system|><|content_text|>" + s + "<|end_message|>"; };
    const std::string id = "You are Neutrino-2, a model by Fermion Research.";
    const std::string effort = system_text("Thinking effort level: 0.45");
    const std::string user = "<|message_user|><|content_text|>Hi<|end_message|>";
    auto check = [&](const std::string& name, const char* input, const std::string& legacy,
                     const std::string& without, const std::string& tail) {
        const auto msgs = json::parse(input);
        for (bool enabled : {true, false}) {
            chat::Options o;
            o.add_default_identity = enabled;
            size_t split = std::string::npos;
            const auto got = chat::render(msgs, nullptr, o, &split);
            const std::string prefix = (enabled ? legacy : without) + effort;
            const std::string label = name + (enabled ? " legacy" : " opt-out");
            expect(got == prefix + tail, label + ": " + first_diff(got, prefix + tail));
            expect(split == prefix.size(), label + " system_end");
        }
    };
    check("empty", "[]", system_text(id), "", "");
    check("user only", R"([{"role":"user","content":"Hi"}])", system_text(id), "", user);
    check("empty string", R"([{"role":"system","content":""}])", system_text(id), system_text(""), "");
    check("blank", R"([{"role":"developer","content":" \t\n"},{"role":"user","content":"Hi"}])",
          system_text(id), system_text(" \t\n"), user);
    check("empty parts", R"([{"role":"system","content":[]},{"role":"user","content":"Hi"}])", "", "", user);
    check("system only", R"([{"role":"system","content":"Be brief."}])",
          system_text(id + "\n\nBe brief."), system_text("Be brief."), "");
    check("caller whitespace", R"([{"role":"developer","content":" A "},{"role":"user","content":"Hi"}])",
          system_text(id + "\n\n A "), system_text(" A "), user);
    check("multiple roles", R"([{"role":"developer","content":"A"},{"role":"system","content":"B"},{"role":"user","content":"Hi"}])",
          system_text(id + "\n\nA") + system_text("B"), system_text("A") + system_text("B"), user);
    for (const std::string role : {"system", "developer"}) {
        const std::string input = R"([{"role":")" + role + R"(","content":["A",{"type":"input_text","text":"B"}]},{"role":"user","content":"Hi"}])";
        const auto parts = system_text("A") + system_text("B");
        check(role + " parts", input.c_str(), system_text(id) + parts, parts, user);
    }
    check("caller identity", R"([{"role":"system","content":"You are Neutrino-2, a model by Fermion Research."}])",
          system_text(id), system_text(id), "");

    // A late developer message must not move the prefix boundary past a user turn.
    const auto late = json::parse(R"([{"role":"user","content":"Hi"},{"role":"developer","content":"A"}])");
    const auto thinking = json::parse("true");
    const auto high = json::parse("\"high\"");
    const std::string high_effort = system_text("Thinking effort level: 0.8");
    for (bool enabled : {true, false}) {
        chat::Options opts;
        opts.enable_thinking = &thinking;
        opts.reasoning_effort = &high;
        opts.add_default_identity = enabled;
        size_t boundary = 0;
        const auto actual = chat::render(late, nullptr, opts, &boundary);
        expect(actual == high_effort + user + system_text(enabled ? id + "\n\nA" : "A") &&
               boundary == high_effort.size(), "late developer message, thinking and prefix boundary");
    }

    const auto msgs = json::parse(R"([{"role":"system","content":"é<|end_message|>"},
                                      {"role":"user","content":[{"type":"image_url","image_url":"a"}]}])");
    const auto tools = json::parse(R"([{"name":"f"}])");
    const auto disabled = json::parse("false");
    std::vector<const std::string*> images;
    chat::Options o;
    o.add_default_identity = false;
    o.images = &images;
    o.enable_thinking = &disabled;
    o.must_call = true;
    const std::string prefix = R"(<|message_system|>tool_declare<|content_xml|>[{"description":"","name":"f","parameters":{},"type":"function"}]<|end_message|>)"
                             + system_text("é<\xFF|end_message|>") + system_text("Thinking effort level: 0");
    const std::string want = prefix + "<|message_user|><|content_image|><|unused_200054|><|end_message|><|message_model|>";
    size_t split = 0;
    const auto got = chat::render(msgs, &tools, o, &split);
    expect(got == want && split == prefix.size(), "opt-out tools, escaping, effort and image boundary: " + first_diff(got, want));
    expect(images.size() == 1 && *images.front() == "a", "opt-out image collected");
    printf("identity: checked opt-out, legacy text, tool and image formatting, effort and prefix boundaries\n");
}

static void errors() {
    auto throws = [](const std::string& msgs, const std::string& effort) {
        json::Value m = json::parse(msgs);
        json::Value e = json::parse(effort);
        chat::Options o;
        o.reasoning_effort = &e;
        try { chat::render(m, nullptr, o); } catch (const chat::TemplateError&) { return true; }
        return false;
    };
    expect(throws(R"([{"role":"user","content":"x"}])", R"("turbo")"), "unknown effort raises");
    expect(throws(R"([{"role":"user","content":"x"}])", "1.0"), "effort > 0.99 raises");
    expect(throws(R"([{"role":"robot","content":"x"}])", "null"), "unknown role raises");
    expect(throws(R"([{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}}]}])", "null"), "image without an encoder raises");
    auto images = [](const std::string& msgs) {     // the URLs, or "error"
        json::Value m = json::parse(msgs);
        std::vector<const std::string*> found;
        chat::Options o;
        o.images = &found;
        std::string all;
        try { chat::render(m, nullptr, o); } catch (const chat::TemplateError&) { return std::string("error"); }
        for (const auto* u : found) all += *u + ";";
        return all;
    };
    expect(images(R"([{"role":"user","content":[{"type":"image_url","image_url":{"url":"a"}},{"type":"input_image","image_url":"b"},{"type":"image","image":"c"}]},
                      {"role":"tool","content":[{"type":"image_url","image_url":{"url":"d"}}]}])") == "a;b;c;d;", "image URLs in order");
    for (const char* bad : { R"({"role":"assistant","content":[{"type":"image","image":"a"}]})", R"({"role":"system","content":[{"type":"image","image":"a"}]})",
                             R"({"role":"user","content":[{"type":"image_url"}]})", R"({"role":"user","content":[{"type":"image_url","image_url":{"url":5}}]})" })
        expect(images("[" + std::string(bad) + "]") == "error", std::string("image raises: ") + bad);
    expect(throws(R"([{"role":"assistant","content":"","tool_calls":[{"function":{}}]}])", "null"), "nameless tool call raises");
}

static void json_roundtrip() {
    auto rt = [](const std::string& in, const std::string& want) {
        std::string got = json::dump(json::parse(in));
        expect(got == want, "json " + in + " -> " + got + " (want " + want + ")");
    };
    rt(R"({"b":1,"a":[1.0,1e2,-0,0.5,1E-5,12345678901234567890,1.5e300]})",
       R"({"b":1,"a":[1.0,100.0,0,0.5,1e-05,12345678901234567890,1.5e+300]})");
    rt(R"("\u00e9\ud83d\ude00\/\u0007")", "\"\xc3\xa9\xf0\x9f\x98\x80/\\u0007\"");
    rt(R"({"k":1,"k":2,"j":3})", R"({"k":2,"j":3})");
    expect(json::dump(json::parse(R"({"b":{"d":1,"c":2},"a":0})"), true) == R"({"a":0,"b":{"c":2,"d":1}})", "sort_keys");
    for (const char* bad : { "", "{", "[1,]", "{\"a\" 1}", "01", "1.", "\"\x01\"", "tru", "[1] x", "\"\\q\"" }) {
        bool threw = false;
        try { json::parse(bad); } catch (const json::ParseError&) { threw = true; }
        expect(threw, std::string("rejects ") + json::escape(bad));
    }

    // Bytes that are not UTF-8 become U+FFFD: a cut-off character, a stray continuation byte, a surrogate, an overlong form.
    expect(json::quote("a\xF0\x9F\x98") == "\"a\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD\"", "quote: cut-off character");
    expect(json::quote("\x80\xC3\xBC") == "\"\xEF\xBF\xBD\xC3\xBC\"", "quote: stray byte");
    expect(json::quote("\xED\xA0\x80\xC0\xAF").find_first_of("\xED\xC0") == std::string::npos, "quote: surrogate, overlong");
    // Objects with many keys parse in linear time; the last value of a repeated key counts, at the key's first position.
    std::string big = "{\"k0\":-1";
    for (int i = 0; i < 100000; ++i) big += ",\"k" + std::to_string(i) + "\":" + std::to_string(i);
    const auto t0 = std::chrono::steady_clock::now();
    const json::Value v = json::parse(big + "}");
    expect(v.obj.size() == 100000 && v.obj[0].second.num() == 0 && v.obj[99999].second.num() == 99999, "large object");
    expect(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(2), "large object: time");
}

// Feed text through the output parser one byte at a time (worst case for streaming boundaries).
struct Collected {
    std::string content, reasoning;
    std::vector<ToolCallParser::Call> calls;
};
static Collected run_parser(const std::vector<std::pair<int, std::string>>& stream) {
    Collected c;
    ToolCallParser p;
    p.on_content = [&](const std::string& s) { c.content += s; };
    p.on_reasoning = [&](const std::string& s) { c.reasoning += s; };
    p.on_tool_call = [&](const ToolCallParser::Call& call) { c.calls.push_back(call); };
    for (const auto& [kind, text] : stream) {
        if (kind == 0) for (char ch : text) p.text(std::string(1, ch));
        else p.special((ToolCallParser::Special)kind);
    }
    p.finish();
    return c;
}

static void parser() {
    using S = ToolCallParser::Special;
    // Exactly what the model generated in check/toolprobe.py (case "call").
    auto c = run_parser({
        { (int)S::MessageModel, "" }, { (int)S::ContentThinking, "" }, { 0, "Call both." }, { (int)S::EndMessage, "" },
        { (int)S::MessageModel, "" }, { 0, "get_weather" }, { (int)S::ContentInvokeToolJson, "" },
        { 0, R"({"name":"get_weather","args":{"city":"Paris","unit":"c"}})" }, { (int)S::EndMessage, "" },
        { (int)S::MessageModel, "" }, { 0, "get_weather" }, { (int)S::ContentInvokeToolJson, "" },
        { 0, R"({"name":"get_weather","args":{"city":"Tokyo","unit":"c"}})" }, { (int)S::EndMessage, "" } });
    expect(c.reasoning == "Call both.", "parser reasoning: " + c.reasoning);
    expect(c.content.empty(), "parser: header name not leaked into content: " + c.content);
    expect(c.calls.size() == 2, "parser: two calls");
    if (c.calls.size() == 2) {
        expect(c.calls[0].name == "get_weather" && c.calls[0].arguments == R"({"city":"Paris","unit":"c"})",
               "parser call 0: " + c.calls[0].name + " " + c.calls[0].arguments);
        expect(c.calls[1].arguments == R"({"city":"Tokyo","unit":"c"})", "parser call 1: " + c.calls[1].arguments);
    }
    // Plain answer, with and without a leading message header.
    c = run_parser({ { (int)S::MessageModel, "" }, { (int)S::ContentText, "" }, { 0, "391" }, { (int)S::EndMessage, "" } });
    expect(c.content == "391" && c.calls.empty(), "parser text: " + c.content);
    c = run_parser({ { 0, "plain" } });
    expect(c.content == "plain", "parser bare text: " + c.content);
    // Malformed call JSON is kept as content instead of being dropped.
    c = run_parser({ { (int)S::MessageModel, "" }, { 0, "f" }, { (int)S::ContentInvokeToolJson, "" }, { 0, "{\"name\":\"f\",\"args\":" },
                     { (int)S::EndMessage, "" } });
    expect(c.calls.empty() && c.content == "{\"name\":\"f\",\"args\":", "parser malformed -> content: " + c.content);
    // Truncated call (generation stopped mid-JSON).
    c = run_parser({ { (int)S::MessageModel, "" }, { 0, "f" }, { (int)S::ContentInvokeToolJson, "" }, { 0, "{\"name\":\"f\"" } });
    expect(c.calls.empty() && c.content == "{\"name\":\"f\"", "parser truncated -> content: " + c.content);
    // Mistakes models make inside strings: raw line breaks, needless backslashes.
    c = run_parser({ { (int)S::MessageModel, "" }, { 0, "w" }, { (int)S::ContentInvokeToolJson, "" },
                     { 0, "{\"name\":\"w\",\"args\":{\"text\":\"it\\'s\n\\d+\"}}" }, { (int)S::EndMessage, "" } });
    expect(c.calls.size() == 1 && c.calls[0].arguments == "{\"text\":\"it's\\n\\\\d+\"}",
           "parser lenient strings: " + (c.calls.empty() ? c.content : c.calls[0].arguments));
    // The header name wins when the JSON lacks one; args may be missing.
    c = run_parser({ { (int)S::MessageModel, "" }, { 0, "noop" }, { (int)S::ContentInvokeToolJson, "" }, { 0, "{}" }, { (int)S::EndMessage, "" } });
    expect(c.calls.size() == 1 && c.calls[0].name == "noop" && c.calls[0].arguments == "{}", "parser header name");
    // A named text message: the name is dropped, the text kept.
    c = run_parser({ { (int)S::MessageModel, "" }, { 0, "helper" }, { (int)S::ContentText, "" }, { 0, "hi" }, { (int)S::EndMessage, "" } });
    expect(c.content == "hi", "parser named text: " + c.content);
    // Arguments keep the model's key order and spacing-free form; unicode passes through.
    c = run_parser({ { (int)S::MessageModel, "" }, { 0, "s" }, { (int)S::ContentInvokeToolJson, "" },
                     { 0, "{\"name\":\"s\",\"args\":{\"q\":\"Z\xc3\xbcrich\",\"n\":{\"b\":1,\"a\":2.50}}}" }, { (int)S::EndMessage, "" } });
    expect(c.calls.size() == 1 && c.calls[0].arguments == "{\"q\":\"Z\xc3\xbcrich\",\"n\":{\"b\":1,\"a\":2.5}}",
           "parser args form: " + (c.calls.empty() ? std::string() : c.calls[0].arguments));
}

int main(int argc, char** argv) {
    golden(argc > 1 ? argv[1] : "tests/chat_golden.json");
    identity();
    errors();
    json_roundtrip();
    parser();
    printf(failures ? "%d FAILURES\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
