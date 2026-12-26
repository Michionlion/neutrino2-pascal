#pragma once
// Which tokens may come next in a reply that has to follow rules:
//  - a tool call names a declared tool, and its arguments are valid JSON for that tool's parameters;
//  - tool_choice "required" or a named function: the reply calls a tool before it says anything else; "none": no call;
//  - response_format: the answer is one JSON document that follows the schema.
// Thinking is never restricted. The decoder offers the model's favourites, best first, and takes the first one that is allowed.
// See tool_parser.h for the format of a reply.
#include "bpe_tokenizer.h"
#include "json_guide.h"
#include <map>
#include <memory>
#include <optional>

struct ReplyRules {
    using T = Neutrino2Tokenizer;
    explicit ReplyRules(const Neutrino2Tokenizer& t) : tok(t) {}

    bool must_call = false;                         // no answer, and no end, before the first call
    bool no_calls = false;                          // the tools are in the prompt, but not for this reply
    bool may_think = true;
    std::optional<JsonGuide> answer;

    // JsonGuide matches object literals in const and enum in the order supplied.
    // Distinguish these keys from old checkpoints that sorted every nested object.
    static std::string replay_options(const json::Value& req) {
        std::string out;
        if (req.find("tools") || req.find("response_format")) out.push_back('\1');
        for (const char* name : { "tools", "tool_choice", "response_format", "stop" }) {
            if (const auto* v = req.find(name)) json::dump_to(out, *v, false);
            out.push_back('\0');
        }
        return out;
    }

    // Declare a tool. If its schema cannot be checked, any JSON object will do as arguments.
    void add_tool(const std::string& name, const json::Value* params) {
        if (params && (!params->is_object() || params->obj.empty())) params = nullptr;
        try { tools[name] = std::make_shared<const JsonGuide>(params, name); }
        catch (const JsonGuide::SchemaError&) { tools[name] = std::make_shared<const JsonGuide>(nullptr, name); }
    }
    bool has_tool(const std::string& name) const { return tools.count(name) > 0; }
    bool active_tools() const { return !tools.empty(); }
    bool active() const { return must_call || no_calls || answer || !tools.empty(); }

    bool allowed(uint32_t t) const {
        const bool strict = must_call || answer, owes = (must_call && !calls) || (answer && !answered && !calls);
        if (t == T::EOS_ID) return part == Part::Between ? !owes : !strict && part != Part::Header && part != Part::Call;
        switch (part) {
            case Part::Between: return !strict || (t == T::MESSAGE_MODEL_ID && !answered);
            case Part::Header:
                if (t == T::CONTENT_THINK_ID) return header.empty() && may_think && !((strict || no_calls) && thought);     // once, or it never gets to the point
                if (t == T::CONTENT_TEXT_ID) return header.empty() && !(must_call && !calls);
                if (t == T::CONTENT_TOOL_JSON_ID) return has_tool(header);
                if (t >= FIRST_SPECIAL) return false;
                return may_be_name(header + tok.decode_token(t));
            case Part::Thinking: return true;
            case Part::Text: return !answer || fits(*answer, t);
            case Part::Call: return fits(*call, t);
        }
        return true;
    }

    // Told about every token of the reply, in order.
    void chosen(uint32_t t) {
        switch (t) {
            case T::MESSAGE_MODEL_ID: part = Part::Header; header.clear(); return;
            case T::CONTENT_THINK_ID: part = Part::Thinking; thought = true; return;
            case T::CONTENT_TEXT_ID: part = Part::Text; return;
            case T::CONTENT_TOOL_JSON_ID: if (has_tool(header)) { part = Part::Call; call = *tools.at(header); } return;
            case T::END_MSG_ID:
                if (part == Part::Call) ++calls;
                if (part == Part::Text) answered = true;
                part = Part::Between;
                return;
            default: break;
        }
        if (t >= FIRST_SPECIAL) return;
        const std::string s = tok.decode_token(t);
        if (part == Part::Header) header += s;
        else if (part == Part::Call) call->push(s);
        else if (part == Part::Text && answer) answer->push(s);
    }

private:
    static constexpr uint32_t FIRST_SPECIAL = 199998;
    enum class Part { Between, Header, Thinking, Text, Call };
    const Neutrino2Tokenizer& tok;
    std::map<std::string, std::shared_ptr<const JsonGuide>> tools;
    std::optional<JsonGuide> call;                  // the call being written
    Part part = Part::Between;
    std::string header;
    int calls = 0;
    bool answered = false, thought = false;

    bool may_be_name(const std::string& s) const {
        const auto it = tools.lower_bound(s);
        return it != tools.end() && it->first.compare(0, s.size(), s) == 0;
    }
    bool fits(const JsonGuide& g, uint32_t t) const {
        if (t == T::END_MSG_ID) return g.complete();
        if (t >= FIRST_SPECIAL) return false;
        const std::string s = tok.decode_token(t);
        return !s.empty() && g.accepts(s);
    }
};
