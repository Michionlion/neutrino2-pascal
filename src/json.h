#pragma once
// Small strict JSON parser and serializer for the OpenAI-compatible server.
//
// - Objects keep key insertion order (like Python dicts), so values can be re-serialized
//   exactly the way the HuggingFace chat template (json.dumps) does.
// - Numbers keep their source text; dump() prints them the way Python's json.dumps prints
//   the value json.loads would produce (ints verbatim, floats as Python repr).
// - Strings are UTF-8; \u escapes (including surrogate pairs) are decoded.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace json {

struct Value;
using Array = std::vector<Value>;
using Object = std::vector<std::pair<std::string, Value>>;

enum class Type { Null, Bool, Number, String, Array, Object };

struct Value {
    Type type = Type::Null;
    bool b = false;
    std::string str;          // String payload, or a Number's source text
    std::vector<Value> arr;   // Array items
    Object obj;               // Object members, in insertion order

    Value() = default;
    static Value make_string(std::string s) { Value v; v.type = Type::String; v.str = std::move(s); return v; }
    static Value make_bool(bool x) { Value v; v.type = Type::Bool; v.b = x; return v; }
    static Value make_object() { Value v; v.type = Type::Object; return v; }
    static Value make_array() { Value v; v.type = Type::Array; return v; }

    bool is_null() const { return type == Type::Null; }
    bool is_bool() const { return type == Type::Bool; }
    bool is_number() const { return type == Type::Number; }
    bool is_string() const { return type == Type::String; }
    bool is_array() const { return type == Type::Array; }
    bool is_object() const { return type == Type::Object; }

    // True if a number literal has no fraction or exponent (Python json.loads gives an int).
    bool is_integer() const {
        return type == Type::Number && str.find_first_of(".eE") == std::string::npos;
    }
    double num() const { return type == Type::Number ? strtod(str.c_str(), nullptr) : 0.0; }

    // Python/Jinja truthiness: null, false, 0, "", [], {} are false.
    bool truthy() const {
        switch (type) {
            case Type::Null: return false;
            case Type::Bool: return b;
            case Type::Number: return num() != 0.0;
            case Type::String: return !str.empty();
            case Type::Array: return !arr.empty();
            case Type::Object: return !obj.empty();
        }
        return false;
    }

    const Value* get(const std::string& key) const {
        if (type != Type::Object) return nullptr;
        for (const auto& kv : obj) if (kv.first == key) return &kv.second;
        return nullptr;
    }
    // Member that is present and not null.
    const Value* find(const std::string& key) const {
        const Value* v = get(key);
        return (v && !v->is_null()) ? v : nullptr;
    }
    std::string get_string(const std::string& key, const std::string& def = "") const {
        const Value* v = get(key);
        return (v && v->is_string()) ? v->str : def;
    }
    double get_number(const std::string& key, double def) const {
        const Value* v = get(key);
        return (v && v->is_number()) ? v->num() : def;
    }
    bool get_bool(const std::string& key, bool def) const {
        const Value* v = get(key);
        return (v && v->is_bool()) ? v->b : def;
    }
    void set(const std::string& key, Value v) {
        type = Type::Object;
        for (auto& kv : obj) if (kv.first == key) { kv.second = std::move(v); return; }
        obj.emplace_back(key, std::move(v));
    }
};

struct ParseError : std::runtime_error {
    explicit ParseError(const std::string& m) : std::runtime_error(m) {}
};

namespace detail {

static inline void append_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) out.push_back((char)cp);
    else if (cp < 0x800) { out.push_back((char)(0xC0 | (cp >> 6))); out.push_back((char)(0x80 | (cp & 0x3F))); }
    else if (cp < 0x10000) {
        out.push_back((char)(0xE0 | (cp >> 12))); out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
        out.push_back((char)(0xF0 | (cp >> 18))); out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F))); out.push_back((char)(0x80 | (cp & 0x3F)));
    }
}

struct Parser {
    const char* p;
    const char* end;
    bool lenient = false;   // accept what a model gets wrong inside strings: raw line breaks and tabs, needless backslashes
    int depth = 0;
    static constexpr int MAX_DEPTH = 256;

    [[noreturn]] void fail(const char* what) const { throw ParseError(std::string("invalid JSON: ") + what); }
    void ws() { while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p; }
    bool lit(const char* s) {
        size_t n = strlen(s);
        if ((size_t)(end - p) >= n && memcmp(p, s, n) == 0) { p += n; return true; }
        return false;
    }

    uint32_t hex4() {
        if (end - p < 4) fail("short \\u escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = *p++;
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
            else fail("bad \\u escape");
        }
        return v;
    }

    std::string string() {
        if (p >= end || *p != '"') fail("expected string");
        ++p;
        std::string out;
        while (true) {
            if (p >= end) fail("unterminated string");
            unsigned char c = (unsigned char)*p++;
            if (c == '"') break;
            if (c < 0x20 && !lenient) fail("control character in string");
            if (c != '\\') { out.push_back((char)c); continue; }
            if (p >= end) fail("unterminated escape");
            char e = *p++;
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = hex4();
                    if (cp >= 0xD800 && cp <= 0xDBFF && end - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                        const char* save = p;
                        p += 2;
                        uint32_t lo = hex4();
                        if (lo >= 0xDC00 && lo <= 0xDFFF) cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        else p = save;  // lone high surrogate; keep the next escape for the next loop
                    }
                    if (cp >= 0xD800 && cp <= 0xDFFF) cp = 0xFFFD;  // lone surrogate -> replacement char
                    append_utf8(out, cp);
                    break;
                }
                default:
                    if (!lenient) fail("bad escape");
                    if (e != '\'') out.push_back('\\');
                    out.push_back(e);
            }
        }
        return out;
    }

    Value number() {
        const char* s = p;
        if (p < end && *p == '-') ++p;
        if (p >= end) fail("bad number");
        if (*p == '0') ++p;
        else if (*p >= '1' && *p <= '9') { while (p < end && *p >= '0' && *p <= '9') ++p; }
        else fail("bad number");
        if (p < end && *p == '.') {
            ++p;
            if (p >= end || *p < '0' || *p > '9') fail("bad number");
            while (p < end && *p >= '0' && *p <= '9') ++p;
        }
        if (p < end && (*p == 'e' || *p == 'E')) {
            ++p;
            if (p < end && (*p == '+' || *p == '-')) ++p;
            if (p >= end || *p < '0' || *p > '9') fail("bad number");
            while (p < end && *p >= '0' && *p <= '9') ++p;
        }
        Value v;
        v.type = Type::Number;
        v.str.assign(s, p);
        if (std::isinf(v.num())) fail("number out of range");
        return v;
    }

    Value value() {
        ws();
        if (p >= end) fail("unexpected end");
        char c = *p;
        if (c == '{') {
            if (++depth > MAX_DEPTH) fail("nested too deeply");
            ++p;
            Value v = Value::make_object();
            std::unordered_map<std::string, size_t> index;      // where each key is
            ws();
            if (p < end && *p == '}') { ++p; --depth; return v; }
            while (true) {
                ws();
                std::string k = string();
                ws();
                if (p >= end || *p != ':') fail("expected ':'");
                ++p;
                Value x = value();      // duplicate keys: first position, last value (like Python)
                if (auto [it, is_new] = index.emplace(k, v.obj.size()); is_new) v.obj.emplace_back(std::move(k), std::move(x));
                else v.obj[it->second].second = std::move(x);
                ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; break; }
                fail("expected ',' or '}'");
            }
            --depth;
            return v;
        }
        if (c == '[') {
            if (++depth > MAX_DEPTH) fail("nested too deeply");
            ++p;
            Value v = Value::make_array();
            ws();
            if (p < end && *p == ']') { ++p; --depth; return v; }
            while (true) {
                v.arr.push_back(value());
                ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; break; }
                fail("expected ',' or ']'");
            }
            --depth;
            return v;
        }
        if (c == '"') return Value::make_string(string());
        if (c == '-' || (c >= '0' && c <= '9')) return number();
        if (lit("true")) return Value::make_bool(true);
        if (lit("false")) return Value::make_bool(false);
        if (lit("null")) return Value();
        fail("unexpected character");
    }
};

// Python float.__repr__: shortest round-trip digits; fixed notation for 1e-4 <= |x| < 1e16.
static inline std::string python_float_repr(double x) {
    if (std::isnan(x)) return "NaN";
    if (std::isinf(x)) return x < 0 ? "-Infinity" : "Infinity";
    if (x == 0.0) return std::signbit(x) ? "-0.0" : "0.0";
    char buf[64];
    int prec = 1;
    for (; prec <= 17; ++prec) {
        snprintf(buf, sizeof(buf), "%.*e", prec - 1, x);
        if (strtod(buf, nullptr) == x) break;
    }
    // buf = [-]d[.ddd]e[+-]XX
    std::string s(buf);
    bool neg = s[0] == '-';
    if (neg) s.erase(0, 1);
    size_t epos = s.find('e');
    int exp10 = atoi(s.c_str() + epos + 1);
    std::string digits;
    for (size_t i = 0; i < epos; ++i) if (s[i] != '.') digits.push_back(s[i]);
    while (digits.size() > 1 && digits.back() == '0') digits.pop_back();
    std::string out = neg ? "-" : "";
    if (exp10 >= -4 && exp10 < 16) {
        int point = exp10 + 1;  // digits before the decimal point
        if (point <= 0) {
            out += "0." + std::string((size_t)(-point), '0') + digits;
        } else if ((size_t)point >= digits.size()) {
            out += digits + std::string((size_t)point - digits.size(), '0') + ".0";
        } else {
            out += digits.substr(0, (size_t)point) + "." + digits.substr((size_t)point);
        }
    } else {
        out += digits.substr(0, 1);
        if (digits.size() > 1) out += "." + digits.substr(1);
        char eb[16];
        snprintf(eb, sizeof(eb), "e%c%02d", exp10 < 0 ? '-' : '+', std::abs(exp10));
        out += eb;
    }
    return out;
}

}  // namespace detail

static inline Value parse(const std::string& text, bool lenient = false) {
    detail::Parser ps{ text.data(), text.data() + text.size(), lenient };
    Value v = ps.value();
    ps.ws();
    if (ps.p != ps.end) ps.fail("trailing characters");
    return v;
}

// Length of the valid UTF-8 sequence at s[i], 0 if there is none.
static inline size_t utf8_len(const std::string& s, size_t i) {
    const auto at = [&](size_t k) { return k < s.size() ? (unsigned char)s[k] : 0u; };
    const unsigned c = at(i), d = at(i + 1);
    if (c < 0x80) return 1;
    const size_t n = c >= 0xC2 && c < 0xE0 ? 2 : c >= 0xE0 && c < 0xF0 ? 3 : c >= 0xF0 && c < 0xF5 ? 4 : 0;
    for (size_t k = 1; k < n; ++k) if ((at(i + k) & 0xC0) != 0x80) return 0;
    if ((c == 0xE0 && d < 0xA0) || (c == 0xED && d >= 0xA0) || (c == 0xF0 && d < 0x90) || (c == 0xF4 && d >= 0x90)) return 0;
    return n;
}

// Escape a UTF-8 string like Python json.dumps(..., ensure_ascii=False). Bytes that are not UTF-8 (the model can emit any
// byte, and a token limit can cut a character in half) become U+FFFD: the result is always valid JSON.
static inline std::string escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (size_t i = 0; i < s.size(); ++i) {
        const unsigned char c = (unsigned char)s[i];
        if (c >= 0x80) {
            const size_t n = utf8_len(s, i);
            if (n) out.append(s, i, n); else out += "\xEF\xBF\xBD";
            i += n ? n - 1 : 0;
            continue;
        }
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) { char b[8]; snprintf(b, sizeof(b), "\\u%04x", c); out += b; }
                else out.push_back((char)c);
        }
    }
    return out;
}

static inline std::string quote(const std::string& s) { return "\"" + escape(s) + "\""; }

// Compact serialization, matching Python json.dumps(v, ensure_ascii=False, separators=(",", ":"),
// sort_keys=sort_keys). Python sorts keys by code point, which is byte order for UTF-8.
static inline void dump_to(std::string& out, const Value& v, bool sort_keys) {
    switch (v.type) {
        case Type::Null: out += "null"; break;
        case Type::Bool: out += v.b ? "true" : "false"; break;
        case Type::Number:
            if (v.is_integer()) out += (v.str == "-0") ? "0" : v.str;
            else out += detail::python_float_repr(v.num());
            break;
        case Type::String: out += quote(v.str); break;
        case Type::Array:
            out.push_back('[');
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i) out.push_back(',');
                dump_to(out, v.arr[i], sort_keys);
            }
            out.push_back(']');
            break;
        case Type::Object: {
            std::vector<const std::pair<std::string, Value>*> members;
            for (const auto& kv : v.obj) members.push_back(&kv);
            if (sort_keys) {
                std::stable_sort(members.begin(), members.end(),
                                 [](const auto* a, const auto* b) { return a->first < b->first; });
            }
            out.push_back('{');
            for (size_t i = 0; i < members.size(); ++i) {
                if (i) out.push_back(',');
                out += quote(members[i]->first);
                out.push_back(':');
                dump_to(out, members[i]->second, sort_keys);
            }
            out.push_back('}');
            break;
        }
    }
}

static inline std::string dump(const Value& v, bool sort_keys = false) {
    std::string out;
    dump_to(out, v, sort_keys);
    return out;
}

}  // namespace json
