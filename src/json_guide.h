#pragma once
// Follows a JSON document while it is written, and says whether a piece of text can come next. With a JSON schema, the
// document can only become one that follows the schema. Used for structured output and for the arguments of tool calls.
//
// Checked: type, properties, required, additionalProperties, items, prefixItems, minItems, maxItems, enum, const, anyOf,
// oneOf (like anyOf), allOf, and $ref within the schema. Declared properties are the only ones unless additionalProperties
// says otherwise. A schema with a keyword that changes the structure in another way ("not", "if", ...) is refused. Limits on
// the values themselves (pattern, format, minLength, minimum, ...) are not checked.
//
// The schema becomes a list of nodes. A state is a position in the document: the open objects and arrays, and what is being
// written now. anyOf can leave several states possible, and each byte moves all of them on. An object key has one spelling
// (json::quote's), so that no property can appear twice under two spellings.
#include "json.h"
#include <bitset>
#include <map>
#include <string_view>

struct JsonGuide {
    struct SchemaError : std::runtime_error { using std::runtime_error::runtime_error; };

    // Without a schema: any JSON object. With `tool`: {"name": tool, "args": ...}, which is how the model calls a tool.
    explicit JsonGuide(const json::Value* schema, const std::string& tool = "") : root(schema) {
        nodes.emplace_back();       // node 0: any value
        Node name, call;
        call.types = OBJECT;
        int start = schema ? compile(*schema, 0) : add(call);
        if (!tool.empty()) {
            name.literals = { json::quote(tool) };
            call.props = { { "\"name\"", add(name) }, { "\"args\"", start } };
            call.required = 3;
            call.others = NONE;
            start = add(call);
        }
        std::vector<std::vector<int>> flat(nodes.size());
        for (size_t i = 0; i < nodes.size(); ++i) {
            std::vector<bool> seen(nodes.size());
            find_choices((int)i, seen, flat[i]);
            if (flat[i].empty()) throw SchemaError("a definition refers to itself without end");
        }
        for (size_t i = 0; i < nodes.size(); ++i) nodes[i].choices = std::move(flat[i]);
        states.emplace_back();
        states[0].node = start;
        root = nullptr;
        refs.clear();
    }

    bool accepts(std::string_view text) const {
        std::vector<State> s = states;
        return advance(s, text);
    }
    void push(std::string_view text) {
        if (!advance(states, text)) throw std::logic_error("JsonGuide: this text cannot come next");
        std::vector<State> unique;
        for (auto& s : states) if (std::find(unique.begin(), unique.end(), s) == unique.end()) unique.push_back(std::move(s));
        states = std::move(unique);
    }
    // The document can end here.
    bool complete() const {
        return std::any_of(states.begin(), states.end(), [&](const State& s) { return s.at == At::End || (s.open.empty() && can_end(s)); });
    }

private:
    enum : uint8_t { NUL = 1, BOOLEAN = 2, INTEGER = 4, NUMBER = 8, STRING = 16, ARRAY = 32, OBJECT = 64, ANY = 127 };
    static constexpr int NONE = -1;
    static constexpr size_t MAX_PROPS = 256, MAX_DEPTH = 64, MAX_NODES = 5000, MAX_STATES = 64;
    static constexpr int MAX_SPACES = 64;       // in a row: a model can get stuck writing blanks
    using Props = std::bitset<MAX_PROPS>;

    struct Node {
        uint8_t types = ANY;
        std::vector<std::string> literals;                  // enum, const: exactly these texts
        std::vector<std::pair<std::string, int>> props;     // key as it is written, node of its value
        Props required;
        int others = 0;                                     // node of the properties that are not declared, or NONE
        std::vector<int> first;                             // nodes of the first items
        int rest = 0;                                       // node of the items after them
        double min_items = 0, max_items = 1e18;
        std::vector<int> choices;                           // anyOf; after the constructor: the nodes without choices that this one can be
    };
    enum class At : uint8_t { Value, ObjectStart, ArrayStart, Key, KeyText, Colon, String, Literal, Number, After, End };
    struct Open {
        int node;
        bool array;
        uint32_t items = 0;     // begun so far
        Props seen;
        bool operator==(const Open&) const = default;
    };
    struct State {
        At at = At::Value;
        uint8_t escape = 0;     // in a string: 5 after a backslash, 4 to 1 = hex digits still to come
        int spaces = 0;
        int node = 0;           // of the value that is being written or comes next
        std::string text;       // of the key, literal or number so far
        std::vector<Open> open;
        bool operator==(const State&) const = default;
    };

    std::vector<Node> nodes;
    std::vector<State> states;
    const json::Value* root;            // both only while the schema is compiled
    std::map<std::string, int> refs;

    // ---- Schema -> nodes ----
    int add(Node n) {
        if (nodes.size() >= MAX_NODES) throw SchemaError("the schema is too large");
        nodes.push_back(std::move(n));
        return (int)nodes.size() - 1;
    }

    void find_choices(int id, std::vector<bool>& seen, std::vector<int>& out) const {
        if (seen[id]) return;
        seen[id] = true;
        if (nodes[id].choices.empty()) out.push_back(id);
        for (int c : nodes[id].choices) find_choices(c, seen, out);
    }

    const json::Value& resolve(const std::string& ref) const {
        const json::Value* v = ref.compare(0, 1, "#") == 0 ? root : nullptr;
        for (size_t i = 1; v && i < ref.size();) {
            const size_t end = std::min(ref.find('/', i + 1), ref.size());
            std::string key;
            for (size_t k = i + 1; k < end; ++k) {
                if (ref[k] == '~' && k + 1 < end) key += ref[++k] == '1' ? '/' : '~';
                else key += ref[k];
            }
            v = ref[i] == '/' ? v->get(key) : nullptr;
            i = end;
        }
        if (!v) throw SchemaError("cannot find $ref " + ref);
        return *v;
    }

    // The keywords of a schema that matter here.
    static json::Value keywords(const json::Value& s) {
        json::Value out = json::Value::make_object();
        if (s.is_bool() && s.b) return out;
        if (!s.is_object()) throw SchemaError("a schema must be an object");
        static const char* const checked[] = { "type", "properties", "required", "additionalProperties", "items", "prefixItems", "minItems",
                                               "maxItems", "enum", "const", "anyOf", "oneOf", "allOf", "$ref" };
        static const char* const refused[] = { "not", "if", "patternProperties", "propertyNames", "dependencies", "dependentRequired",
                                               "dependentSchemas", "contains", "unevaluatedProperties", "unevaluatedItems", "$dynamicRef" };
        for (const auto& [key, value] : s.obj) {
            const auto is_key = [&k = key](const char* x) { return k == x; };
            if (std::any_of(std::begin(refused), std::end(refused), is_key)) throw SchemaError("'" + key + "' is not supported");
            if (std::any_of(std::begin(checked), std::end(checked), is_key)) out.obj.emplace_back(key, value);
        }
        return out;
    }
    static json::Value take(json::Value& s, const std::string& key) {
        for (size_t i = 0; i < s.obj.size(); ++i) if (s.obj[i].first == key) {
            json::Value v = std::move(s.obj[i].second);
            s.obj.erase(s.obj.begin() + i);
            return v;
        }
        return {};
    }

    // One schema for what has to follow both.
    static json::Value both(json::Value a, const json::Value& b) {
        for (const json::Value* x : { (const json::Value*)&a, &b }) {      // additionalProperties speaks about the properties next to it only
            const json::Value* others = x->get("additionalProperties");
            const json::Value* props = (x == &a ? b : a).get("properties");
            if (!others || (others->is_bool() && others->b) || !props) continue;
            for (const auto& [key, value] : props->obj)
                if (const json::Value* own = x->get("properties"); !own || !own->get(key)) throw SchemaError("cannot combine additionalProperties with more properties");
        }
        for (const auto& [key, value] : b.obj) {
            const json::Value* old = a.get(key);
            json::Value v = value;
            if (old && json::dump(*old) != json::dump(value)) {
                v = *old;
                if (key == "required") v.arr.insert(v.arr.end(), value.arr.begin(), value.arr.end());
                else if (key == "properties") for (const auto& [name, schema] : value.obj) {
                    json::Value all = json::Value::make_object(), parts = json::Value::make_array();
                    if (const json::Value* one = v.get(name)) parts.arr = { *one, schema };
                    all.set("allOf", parts);
                    v.set(name, parts.arr.empty() ? schema : all);
                }
                else throw SchemaError("cannot combine two different '" + key + "'");
            }
            a.set(key, v);
        }
        return a;
    }
    // Without $ref and allOf.
    json::Value flatten(const json::Value& s, int depth) const {
        if (depth > 100) throw SchemaError("the schema is nested too deeply");
        json::Value out = keywords(s);
        if (const json::Value ref = take(out, "$ref"); !ref.is_null()) out = both(flatten(resolve(ref.str), depth + 1), out);
        for (const auto& part : take(out, "allOf").arr) out = both(out, flatten(part, depth + 1));
        return out;
    }

    static uint8_t type_of(const json::Value* t) {
        static const std::pair<const char*, uint8_t> names[] = { { "null", NUL }, { "boolean", BOOLEAN }, { "integer", INTEGER }, { "number", NUMBER },
                                                                 { "string", STRING }, { "array", ARRAY }, { "object", OBJECT } };
        uint8_t types = 0;
        if (t->is_array()) for (const auto& x : t->arr) types |= type_of(&x);
        for (const auto& [name, bit] : names) if (t->is_string() && t->str == name) types = bit;
        if (!types) throw SchemaError("unknown type " + json::dump(*t));
        return types;
    }
    static uint8_t types_of_value(const json::Value& v) {       // the types that allow it
        switch (v.type) {
            case json::Type::Null: return NUL;
            case json::Type::Bool: return BOOLEAN;
            case json::Type::Number: return v.is_integer() ? INTEGER | NUMBER : NUMBER;
            case json::Type::String: return STRING;
            case json::Type::Array: return ARRAY;
            default: return OBJECT;
        }
    }

    int compile(const json::Value& schema, int depth) {
        json::Value s = keywords(schema);
        if (s.obj.empty()) return 0;
        if (s.obj.size() == 1 && s.obj[0].first == "allOf" && s.obj[0].second.arr.size() == 1) return compile(s.obj[0].second.arr[0], depth + 1);
        if (s.obj.size() == 1 && s.obj[0].first == "$ref") {        // a definition is compiled once, so it can contain itself
            const std::string ref = s.obj[0].second.str;
            if (const auto it = refs.find(ref); it != refs.end()) return it->second;
            const int id = refs[ref] = add({});
            nodes[id].choices = { 0 };
            const int target = compile(resolve(ref), depth + 1);
            nodes[id].choices = { target };
            return id;
        }
        s = flatten(s, depth);
        Node n;
        for (const char* key : { "anyOf", "oneOf" }) if (s.get(key)) {
            const json::Value choices = take(s, key);
            for (const auto& c : choices.arr) n.choices.push_back(compile(s.obj.empty() ? c : both(s, flatten(c, depth + 1)), depth + 1));
            if (n.choices.empty()) throw SchemaError(std::string("'") + key + "' is empty");
            return add(std::move(n));
        }

        const json::Value *props = s.get("properties"), *others = s.get("additionalProperties"), *required = s.get("required");
        const json::Value *first = s.get("prefixItems"), *rest = s.get("items");
        n.types = (props || others || required ? OBJECT : 0) | (first || rest || s.get("minItems") || s.get("maxItems") ? ARRAY : 0);
        if (const json::Value* t = s.get("type")) n.types = type_of(t);
        else if (!n.types) n.types = ANY;

        const json::Value *list = s.get("enum"), *one = s.get("const");
        if (list || one) {
            for (const auto& v : one ? json::Array{ *one } : list->arr) if (types_of_value(v) & n.types) n.literals.push_back(json::dump(v));
            if (n.literals.empty()) throw SchemaError("no value is possible");
            return add(std::move(n));
        }
        if (n.types & OBJECT) {
            if (others) n.others = others->is_bool() && !others->b ? NONE : compile(*others, depth + 1);
            const int undeclared = n.others;
            if (props && !others) n.others = NONE;
            if (props) for (const auto& [key, value] : props->obj) n.props.emplace_back(json::quote(key), compile(value, depth + 1));
            if (required) for (const auto& name : required->arr) {
                const std::string key = json::quote(name.str);
                size_t i = 0;
                while (i < n.props.size() && n.props[i].first != key) ++i;
                if (i == n.props.size()) {
                    if (undeclared == NONE) throw SchemaError("property " + key + " is required and forbidden");
                    n.props.emplace_back(key, undeclared);
                }
                if (i < MAX_PROPS) n.required.set(i);
            }
            if (n.props.size() > MAX_PROPS) throw SchemaError("an object has more than " + std::to_string(MAX_PROPS) + " properties");
        }
        if (n.types & ARRAY) {
            if (first) for (const auto& item : first->arr) n.first.push_back(compile(item, depth + 1));
            n.min_items = s.get_number("minItems", 0);
            n.max_items = s.get_number("maxItems", n.max_items);
            if (rest && rest->is_bool() && !rest->b) n.max_items = std::min(n.max_items, (double)n.first.size());
            else if (rest) n.rest = compile(*rest, depth + 1);
            if (n.min_items > n.max_items) throw SchemaError("no array has the right number of items");
        }
        return add(std::move(n));
    }

    // ---- Text -> states ----
    bool advance(std::vector<State>& s, std::string_view text) const {
        std::vector<State> next;
        for (const char c : text) {
            next.clear();
            for (auto& x : s) if (next.size() < MAX_STATES) step(std::move(x), (unsigned char)c, next);
            s.swap(next);
            if (s.empty()) return false;
        }
        return true;
    }

    // One more byte of a string. The closing quote is the caller's business.
    static bool string_byte(uint8_t& escape, unsigned char c) {
        if (escape == 5) { escape = c == 'u' ? 4 : 0; return c && strchr("\"\\/bfnrtu", c); }
        if (escape) { --escape; return isxdigit(c); }
        if (c == '\\') escape = 5;
        return c >= 0x20;
    }
    // A key that is not declared. 0 = wrong, 1 = can go on, 2 = complete.
    static int plain_key(const std::string& text) {
        bool escaped = false;
        for (size_t i = 1; i < text.size(); ++i) {
            const unsigned char c = (unsigned char)text[i];
            if (escaped ? !c || !strchr("\"\\bfnrt", c) : c < 0x20) return 0;
            if (!escaped && c == '"') return 2;
            escaped = !escaped && c == '\\';
        }
        return 1;
    }
    // 0 = wrong, 1 = can only go on, 2 = a number. The limits on its length keep it within the range of a double.
    static int number(const std::string& t, bool integer) {
        size_t i = t[0] == '-';
        const auto digits = [&] { const size_t from = i; while (i < t.size() && t[i] >= '0' && t[i] <= '9') ++i; return i - from; };
        const bool last_is_digit = t.back() >= '0' && t.back() <= '9';
        if (t.size() > (last_is_digit ? 40 : 32)) return 0;
        if (i == t.size()) return 1;
        if (t[i] == '0') ++i;
        else if (!digits()) return 0;
        if (!integer && i < t.size() && t[i] == '.') { ++i; if (!digits()) return i == t.size(); }
        if (!integer && i < t.size() && (t[i] == 'e' || t[i] == 'E')) {
            ++i;
            if (i < t.size() && (t[i] == '+' || t[i] == '-')) ++i;
            const size_t n = digits();
            if (!n || n > 2) return !n && i == t.size();
        }
        return i == t.size() ? 2 : 0;
    }
    const std::vector<std::string>& literals(const State& s) const {
        static const std::vector<std::string> words = { "true", "false", "null" };
        return nodes[s.node].literals.empty() ? words : nodes[s.node].literals;
    }
    static bool any_starts_with(const std::vector<std::string>& list, const std::string& text) {
        return std::any_of(list.begin(), list.end(), [&](const std::string& x) { return x.compare(0, text.size(), text) == 0; });
    }
    // The literal or number is complete as it is, though it may go on (1, 12).
    bool can_end(const State& s) const {
        if (s.at == At::Number) return number(s.text, !(nodes[s.node].types & NUMBER)) == 2;
        return s.at == At::Literal && std::count(literals(s).begin(), literals(s).end(), s.text) > 0;
    }
    static void end_value(State& s) {
        s.at = s.open.empty() ? At::End : At::After;
        s.node = 0;
        s.text.clear();
    }

    void step(State s, unsigned char c, std::vector<State>& out) const {
        if (s.at == At::Literal || s.at == At::Number) {
            const std::string longer = s.text + (char)c;
            if (s.at == At::Literal ? any_starts_with(literals(s), longer) : number(longer, !(nodes[s.node].types & NUMBER)) > 0) {
                s.text = longer;
                out.push_back(std::move(s));
                return;
            }
            if (!can_end(s)) return;
            end_value(s);       // and c is what follows it
        }
        if (s.at == At::End) return;
        if (s.at == At::String) {
            if (c == '"' && !s.escape) end_value(s);
            else if (!string_byte(s.escape, c)) return;
            out.push_back(std::move(s));
            return;
        }
        if (s.at == At::KeyText) {
            const Node& n = nodes[s.open.back().node];
            s.text += (char)c;
            const int plain = n.others == NONE ? 0 : plain_key(s.text);
            bool more = plain == 1, declared = false;
            for (size_t i = 0; i < n.props.size(); ++i) {
                const auto& [key, node] = n.props[i];
                if (key.compare(0, s.text.size(), s.text) != 0) continue;
                const bool whole = key.size() == s.text.size(), seen = s.open.back().seen[i];
                declared |= whole;
                more |= !seen;
                if (whole && !seen) { s.open.back().seen.set(i); s.node = node; s.at = At::Colon; break; }
            }
            if (plain == 2 && !declared) { s.node = n.others; s.at = At::Colon; }
            if (s.at == At::Colon) s.text.clear();
            else if (!more) return;
            out.push_back(std::move(s));
            return;
        }

        if (c == ' ' || c == '\n' || c == '\t' || c == '\r') {
            if (++s.spaces <= MAX_SPACES) out.push_back(std::move(s));
            return;
        }
        s.spaces = 0;
        if (s.at == At::ObjectStart || s.at == At::ArrayStart || s.at == At::After) {
            Open& in = s.open.back();
            const Node& n = nodes[in.node];
            if (c == (in.array ? ']' : '}')) {
                if (in.array ? in.items < n.min_items : (n.required & ~in.seen).any()) return;
                s.open.pop_back();
                end_value(s);
                out.push_back(std::move(s));
                return;
            }
            if (in.array ? in.items >= n.max_items : n.others == NONE && in.seen.count() == n.props.size()) return;
            const bool comma = s.at == At::After;
            if (comma && c != ',') return;
            s.at = in.array ? At::Value : At::Key;
            if (in.array) { s.node = in.items < n.first.size() ? n.first[in.items] : n.rest; ++in.items; }
            if (comma) { out.push_back(std::move(s)); return; }
        }
        if (s.at == At::Value) {
            for (const int id : nodes[s.node].choices) begin_value(s, id, c, out);
        } else if (c == (s.at == At::Key ? '"' : ':')) {
            if (s.at == At::Key) { s.at = At::KeyText; s.text = "\""; }
            else s.at = At::Value;
            out.push_back(std::move(s));
        }
    }

    void begin_value(State s, int id, unsigned char c, std::vector<State>& out) const {
        const Node& n = nodes[id];
        s.node = id;
        s.text = (char)c;
        if (!n.literals.empty()) {
            if (!any_starts_with(n.literals, s.text)) return;
            s.at = At::Literal;
        } else if (c == '"' || c == '{' || c == '[') {
            if (!(n.types & (c == '"' ? STRING : c == '{' ? OBJECT : ARRAY)) || s.open.size() >= MAX_DEPTH) return;
            if (c != '"') s.open.push_back({ id, c == '[', 0, {} });
            s.at = c == '"' ? At::String : c == '{' ? At::ObjectStart : At::ArrayStart;
            s.node = 0;
            s.text.clear();
        } else if (c == 't' || c == 'f' || c == 'n') {
            if (!(n.types & (c == 'n' ? NUL : BOOLEAN))) return;
            s.at = At::Literal;
        } else {
            if ((c != '-' && (c < '0' || c > '9')) || !(n.types & (INTEGER | NUMBER))) return;
            s.at = At::Number;
        }
        out.push_back(std::move(s));
    }
};
