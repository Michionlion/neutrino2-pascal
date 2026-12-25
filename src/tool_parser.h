#pragma once
// Splits Neutrino-2's generated stream into answer text, thinking, and tool calls.
//
// The model writes each part as its own message:
//   <|message_model|><|content_thinking|>...<|end_message|>
//   <|message_model|><|content_text|>...<|end_message|>
//   <|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>
// and ends its turn with <|content_model_end_sampling|>. Text between <|message_model|> and the content
// token is the header (a tool or speaker name) and is never shown as answer text. A tool call whose JSON
// does not parse is passed on as answer text, so nothing the model wrote is lost.
#include "json.h"
#include <functional>
#include <string>

struct ToolCallParser {
    enum class Special { None = 0, MessageModel, ContentText, ContentThinking, ContentInvokeToolJson, EndMessage };

    struct Call {
        std::string name;
        std::string arguments;  // compact JSON object
    };

    std::function<void(const std::string&)> on_content;
    std::function<void(const std::string&)> on_reasoning;
    std::function<void(const Call&)> on_tool_call;
    int calls_emitted = 0;

    void special(Special s) {
        switch (s) {
            case Special::MessageModel:
                flush_pending();
                state = State::Header;
                header.clear();
                break;
            case Special::ContentText: flush_tool(); state = State::Text; break;
            case Special::ContentThinking: flush_tool(); state = State::Thinking; break;
            case Special::ContentInvokeToolJson:
                flush_tool();
                state = State::ToolJson;
                call_name = header;
                buf.clear();
                break;
            case Special::EndMessage:
                flush_pending();
                state = State::Text;
                break;
            case Special::None: break;
        }
    }

    void text(const std::string& piece) {
        switch (state) {
            case State::Header: header += piece; break;
            case State::Text: if (on_content) on_content(piece); break;
            case State::Thinking: if (on_reasoning) on_reasoning(piece); break;
            case State::ToolJson: buf += piece; break;
        }
    }

    // End of generation: whatever is still buffered is shown as text.
    void finish() {
        flush_pending();
        state = State::Text;
    }

    bool in_tool_call() const { return state == State::ToolJson; }

private:
    enum class State { Header, Text, Thinking, ToolJson };
    State state = State::Text;
    std::string header, call_name, buf;

    void flush_pending() {
        if (state == State::ToolJson) flush_tool();
        else if (state == State::Header && !header.empty() && on_content) on_content(header);
        header.clear();
    }

    void flush_tool() {
        if (state != State::ToolJson) return;
        std::string raw;
        raw.swap(buf);
        state = State::Text;
        Call call;
        if (parse_call(raw, call)) {
            ++calls_emitted;
            if (on_tool_call) on_tool_call(call);
        } else if (!raw.empty() && on_content) {
            on_content(raw);
        }
    }

    bool parse_call(const std::string& raw, Call& call) const {
        json::Value v;
        try { v = json::parse(raw, true); } catch (const json::ParseError&) { return false; }
        if (!v.is_object()) return false;
        const json::Value* n = v.get("name");
        call.name = (n && n->is_string() && !n->str.empty()) ? n->str : trim_copy(call_name);
        if (call.name.empty()) return false;
        const json::Value* a = v.get("args");
        if (!a) a = v.get("arguments");
        if (a && !a->is_null() && !a->is_object()) return false;
        call.arguments = (a && a->is_object()) ? json::dump(*a) : "{}";
        return true;
    }

    static std::string trim_copy(const std::string& s) {
        size_t a = s.find_first_not_of(" \t\r\n");
        if (a == std::string::npos) return "";
        return s.substr(a, s.find_last_not_of(" \t\r\n") - a + 1);
    }
};
