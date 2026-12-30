#pragma once
// Neutrino-2 chat template, ported from Fermion's chat_template.jinja (as rendered by HuggingFace
// transformers: tojson = json.dumps(ensure_ascii=False)). It renders OpenAI-style messages and tools
// into the prompt string. tools/chat_golden.py checks it byte-for-byte against the jinja template.
//
// Deliberate differences from the jinja template:
//  - Tool-call "arguments" given as a JSON string (the OpenAI wire format) are parsed into an object
//    instead of raising ("canonicalize upstream"). Arguments that do not parse to an object render as {}.
//  - Special tokens spelled out in messages, names or tools stay plain text (see literal()).
//  - Image parts raise unless the caller takes them (Options::images), and in messages that are not from the user or a tool.
#include "json.h"
#include <stdexcept>
#include <string>
#include <vector>

namespace chat {

struct TemplateError : std::runtime_error {
    explicit TemplateError(const std::string& m) : std::runtime_error(m) {}
};

struct Options {
    const json::Value* reasoning_effort = nullptr;  // string or number; null/absent = default 0.45
    const json::Value* enable_thinking = nullptr;   // only boolean false has an effect
    bool add_generation_prompt = true;
    bool must_call = false;         // the reply starts with a tool call, or with thinking
    std::vector<const std::string*>* images = nullptr;      // collects the pictures' URLs, one for each IMAGE_TOKEN in the prompt
    bool add_default_identity = true;
};

// Text from a message or tool must not act as control tokens: a web page read through a tool could otherwise end its
// message and start a system one. literal() puts a byte that never occurs in UTF-8 inside every "<|", which keeps the
// tokenizer from seeing a special token there; the tokenizer then drops the byte.
constexpr char LITERAL_MARK = '\xFF';
static inline std::string literal(std::string s) {
    for (size_t p = 0; (p = s.find("<|", p)) != std::string::npos; p += 3) s.insert(p + 1, 1, LITERAL_MARK);
    return s;
}

static const char* IMAGE_TOKEN = "<|unused_200054|>";       // stands for one picture

static const char* DEFAULT_IDENTITY = "You are Neutrino-2, a model by Fermion Research.";

static inline std::string trim(const std::string& s) {
    const char* ws = " \t\n\r\v\f";
    size_t a = s.find_first_not_of(ws);
    if (a == std::string::npos) return "";
    size_t b = s.find_last_not_of(ws);
    return s.substr(a, b - a + 1);
}
static inline std::string lower(std::string s) {
    for (char& c : s) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    return s;
}

static inline bool effort_from_key(const std::string& key, double& out) {
    static const std::pair<const char*, double> map[] = {
        { "none", 0.0 }, { "minimal", 0.1 }, { "low", 0.2 }, { "medium", 0.45 },
        { "high", 0.8 }, { "xhigh", 0.95 }, { "max", 0.95 } };
    for (const auto& kv : map) if (key == kv.first) { out = kv.second; return true; }
    return false;
}

static inline bool thinking_disabled(const Options& o) {
    return o.enable_thinking && o.enable_thinking->is_bool() && !o.enable_thinking->b;
}

static inline bool suppress_thinking(const Options& o) {
    if (thinking_disabled(o)) return true;
    const json::Value* e = o.reasoning_effort;
    if (!e || e->is_null()) return false;
    if (e->is_string()) return lower(trim(e->str)) == "none";
    if (e->is_number()) return e->num() == 0.0;
    if (e->is_bool()) return !e->b;  // jinja: booleans are numbers
    return false;
}

// Number shown in the "Thinking effort level" system message.
static inline double effort_level(const Options& o) {
    double num = 0.45;
    if (thinking_disabled(o)) {
        num = 0.0;
    } else if (o.reasoning_effort && !o.reasoning_effort->is_null()) {
        const json::Value& e = *o.reasoning_effort;
        if (e.is_string()) {
            if (!effort_from_key(lower(trim(e.str)), num))
                throw TemplateError("Unknown reasoning_effort: " + e.str);
        } else if (e.is_number()) {
            num = e.num();
        } else if (e.is_bool()) {
            num = e.b ? 1.0 : 0.0;
        } else {
            throw TemplateError("reasoning_effort must be a string or a number");
        }
    }
    if (num < 0.0 || num > 0.99) throw TemplateError("reasoning_effort must be in [0.0, 0.99]");
    return num;
}

static inline std::string effort_message(double num) {
    std::string out = "<|message_system|><|content_text|>Thinking effort level: ";
    out += (num == 0.0) ? std::string("0") : json::detail::python_float_repr(num);
    out += "<|end_message|>";
    return out;
}

static inline std::string role_token(const std::string& role) {
    if (role == "user") return "<|message_user|>";
    if (role == "assistant") return "<|message_model|>";
    if (role == "system" || role == "developer") return "<|message_system|>";
    if (role == "tool") return "<|message_tool|>";
    throw TemplateError("Unknown message role: " + role);
}

static inline bool is_system(const std::string& role) { return role == "system" || role == "developer"; }

static inline const json::Value* function_of(const json::Value& tool) {
    const json::Value* fn = tool.get("function");
    return fn ? fn : &tool;
}

// Parsed arguments object of a tool call. A JSON string is parsed; anything that is not an object is {}.
static inline json::Value tool_call_args(const json::Value* fn) {
    const json::Value* a = fn ? fn->get("arguments") : nullptr;
    if (!a || !a->truthy()) return json::Value::make_object();
    if (a->is_object()) return *a;
    if (a->is_string()) {
        try {
            json::Value v = json::parse(a->str);
            if (v.is_object()) return v;
        } catch (const json::ParseError&) {
        }
    }
    return json::Value::make_object();
}

// One rendered tool call, as the model itself emits it.
static inline std::string render_tool_call(const std::string& name, const json::Value& args) {
    std::vector<const std::pair<std::string, json::Value>*> keys;
    for (const auto& kv : args.obj) keys.push_back(&kv);
    std::stable_sort(keys.begin(), keys.end(), [](const auto* a, const auto* b) { return a->first < b->first; });
    std::string out = "<|message_model|>" + literal(name) + "<|content_invoke_tool_json|>";
    std::string call = "{\"name\":" + json::quote(name) + ",\"args\":{";
    for (size_t i = 0; i < keys.size(); ++i) {
        if (i) call += ",";
        call += json::quote(keys[i]->first) + ":" + json::dump(keys[i]->second, false);
    }
    return out + literal(call + "}}") + "<|end_message|>";
}

static inline std::string render_tools(const json::Value& tools) {
    json::Value specs = json::Value::make_array();
    for (const auto& tool : tools.arr) {
        const json::Value* fn = function_of(tool);
        const json::Value* name = fn->get("name");
        if (!name || name->is_null()) throw TemplateError("tool is missing a function name");
        const json::Value* desc = fn->get("description");
        const json::Value* params = fn->get("parameters");
        const json::Value* type = tool.get("type");
        json::Value spec = json::Value::make_object();
        spec.set("description", (desc && desc->truthy()) ? *desc : json::Value::make_string(""));
        spec.set("name", *name);
        spec.set("parameters", (params && params->truthy()) ? *params : json::Value::make_object());
        spec.set("type", (type && type->truthy()) ? *type : json::Value::make_string("function"));
        specs.arr.push_back(std::move(spec));
    }
    return "<|message_system|>tool_declare<|content_xml|>" + literal(json::dump(specs, true)) + "<|end_message|>";
}

// system_end: set to the length of what comes before the first message that is not a system message.
static inline std::string render(const json::Value& messages, const json::Value* tools, const Options& o, size_t* system_end = nullptr) {
    if (!messages.is_array()) throw TemplateError("messages must be an array");
    for (const auto& m : messages.arr) if (!m.is_object()) throw TemplateError("each message must be an object");

    std::string out;
    if (tools && tools->is_array() && !tools->arr.empty()) out += render_tools(*tools);

    // With no system/developer message the identity stands alone. Otherwise the
    // first such message with renderable content handles it, if requested.
    bool identity_pending = false;
    if (o.add_default_identity) {
        for (const auto& m : messages.arr)
            if (is_system(m.get_string("role"))) { identity_pending = true; break; }
        if (!identity_pending) out += std::string("<|message_system|><|content_text|>") + DEFAULT_IDENTITY + "<|end_message|>";
    }

    bool effort_emitted = false;
    for (const auto& m : messages.arr) {
        const json::Value* role_v = m.get("role");
        std::string role = (role_v && role_v->is_string()) ? role_v->str : "";
        std::string rtok = role_token(role);
        if (!effort_emitted && !is_system(role)) {
            out += effort_message(effort_level(o));
            effort_emitted = true;
            if (system_end) *system_end = out.size();
        }

        const json::Value* name_v = m.get("name");
        bool has_name = name_v && name_v->is_string() && !name_v->str.empty();
        if (role == "tool") {
            if (has_name) {
                rtok += literal(name_v->str);
            } else if (const json::Value* id = m.find("tool_call_id"); id && id->truthy()) {
                for (const auto& prev : messages.arr) {
                    const json::Value* tcs = prev.get("tool_calls");
                    if (prev.get_string("role") != "assistant" || !tcs || !tcs->is_array()) continue;
                    for (const auto& tc : tcs->arr) {
                        const json::Value* tid = tc.get("id");
                        const json::Value* fn = tc.get("function");
                        const json::Value* fname = fn ? fn->get("name") : nullptr;
                        if (tid && tid->is_string() && id->is_string() && tid->str == id->str && fname && fname->is_string())
                            rtok += literal(fname->str);
                    }
                }
            }
        } else if (role == "assistant" && has_name) {
            rtok += literal(name_v->str);
        }

        const json::Value* reasoning = m.get("reasoning_content");
        const json::Value* tool_calls = m.get("tool_calls");
        bool has_reasoning = reasoning && reasoning->is_string() && !reasoning->str.empty();
        bool has_tool_calls = tool_calls && tool_calls->truthy();

        if (role == "assistant" && has_reasoning)
            out += rtok + "<|content_thinking|>" + literal(reasoning->str) + "<|end_message|>";

        const json::Value* content = m.get("content");
        if (content && content->is_string() &&
            (!content->str.empty() || !(role == "assistant" && (has_tool_calls || has_reasoning)))) {
            if (identity_pending && is_system(role)) {
                identity_pending = false;
                std::string c_trim = trim(content->str);
                if (c_trim.empty())
                    out += rtok + "<|content_text|>" + DEFAULT_IDENTITY + "<|end_message|>";
                else if (lower(c_trim).find("neutrino") == std::string::npos)
                    out += rtok + "<|content_text|>" + DEFAULT_IDENTITY + "\n\n" + literal(content->str) + "<|end_message|>";
                else
                    out += rtok + "<|content_text|>" + literal(content->str) + "<|end_message|>";
            } else {
                out += rtok + "<|content_text|>" + literal(content->str) + "<|end_message|>";
            }
        } else if (content && content->is_array() && !content->arr.empty()) {
            if (identity_pending && is_system(role)) {
                identity_pending = false;
                std::string joined;
                for (const auto& part : content->arr) {
                    if (part.is_string()) joined += part.str;
                    else if (const json::Value* t = part.get("text"); t && t->is_string()) joined += t->str;
                }
                if (lower(trim(joined)).find("neutrino") == std::string::npos)
                    out += rtok + "<|content_text|>" + DEFAULT_IDENTITY + "<|end_message|>";
            }
            for (const auto& part : content->arr) {
                if (part.is_string()) {
                    out += rtok + "<|content_text|>" + literal(part.str) + "<|end_message|>";
                    continue;
                }
                const json::Value* type = part.get("type");
                std::string ptype = (type && type->is_string()) ? type->str : "";
                if (!type || ptype == "text" || ptype == "input_text") {
                    const json::Value* t = part.get("text");
                    out += rtok + "<|content_text|>" + ((t && t->is_string()) ? literal(t->str) : std::string()) + "<|end_message|>";
                } else if (ptype == "image" || ptype == "input_image" || ptype == "image_url") {
                    if (!o.images) throw TemplateError("this server does not read images (start it with --vision)");
                    if (role != "user" && role != "tool") throw TemplateError("images can only be in user and tool messages");
                    const json::Value* url = part.get(ptype == "image" ? "image" : "image_url");
                    if (url && url->is_object()) url = url->get("url");
                    if (!url || !url->is_string()) throw TemplateError("an image part without an image");
                    o.images->push_back(&url->str);
                    out += rtok + "<|content_image|>" + IMAGE_TOKEN + "<|end_message|>";
                } else if (ptype == "audio" || ptype == "input_audio" || ptype == "audio_url") {
                    throw TemplateError("Neutrino-2 does not accept audio input");
                } else {
                    throw TemplateError("Unsupported content part type: " + ptype);
                }
            }
        } else if (content && content->truthy() && !content->is_string()) {
            throw TemplateError("message content must be a string or an array of parts");
        }

        if (role == "assistant" && has_tool_calls) {
            if (!tool_calls->is_array()) throw TemplateError("tool_calls must be an array");
            for (const auto& tc : tool_calls->arr) {
                const json::Value* fn = tc.get("function");
                const json::Value* fname = fn ? fn->get("name") : nullptr;
                if (!fname || !fname->is_string()) throw TemplateError("tool call function name must be a string");
                if (has_name && name_v->str != fname->str)
                    throw TemplateError("assistant name " + name_v->str + " does not match its tool call " + fname->str);
                out += render_tool_call(fname->str, tool_call_args(fn));
            }
        }
        if (role == "assistant") out += "<|content_model_end_sampling|>";
    }

    if (!effort_emitted) {
        out += effort_message(effort_level(o));
        if (system_end) *system_end = out.size();
    }
    if (o.add_generation_prompt && suppress_thinking(o) &&
        (messages.arr.empty() || messages.arr.back().get_string("role") != "assistant"))
        out += o.must_call ? "<|message_model|>" : "<|message_model|><|content_text|>";
    return out;
}

}  // namespace chat
