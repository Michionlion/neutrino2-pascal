// Tests for json_guide.h: known documents for each keyword, and random schemas checked against a separate validator.
#include "reply_rules.h"
#include <chrono>
#include <cstdio>
#include <memory>
#include <random>
#include <set>

static int failures = 0, checks = 0;
static void expect(bool ok, const std::string& what) {
    ++checks;
    if (!ok) { ++failures; printf("FAIL %s\n", what.c_str()); }
}

// The guide lets this text through, in pieces of these sizes, and it is a whole document.
static bool follows(JsonGuide g, const std::string& text, const std::vector<size_t>& sizes = { 1 }) {
    for (size_t pos = 0, i = 0; pos < text.size(); ++i) {
        const std::string piece = text.substr(pos, sizes[i % sizes.size()]);
        if (!g.accepts(piece)) return false;
        g.push(piece);
        pos += piece.size();
    }
    return g.complete();
}

struct Case { const char* schema; std::vector<std::string> right, wrong; };
static const std::vector<Case> cases = {
    { R"({"type":"integer"})", { "0", "12", "-42" }, { "01", "-01", "+1", "1.0", "1e2", "-", "a", "", "1 " } },
    { R"({"type":"number"})", { "123", "-0.25", "1.5E-10", "0e+0", "1e99" }, { "1.", "1.e2", "1e+", ".5", "1e400", "--1" } },
    { R"({"type":"boolean"})", { "true", "false" }, { "null", "tru", "truee", "True" } },
    { R"({"type":"string"})", { R"("")", R"("\"\\\/\b\f\n\r\t\u0041\uD83D\uDE00")", R"("héllo 中 😀")" },
                              { "\"a\nb\"", "\"a\tb\"", R"("\x")", R"("\a")", R"("\u123g")", R"("\")", R"("a)" } },
    { R"({"type":["integer","string"],"minLength":99,"pattern":"^x$","title":"T"})", { "7", R"("abc")" }, { "true", "7.5", "null" } },
    { "true", { R"([1,{"a":"b"},null,false])", "3" }, { "[1", "[1,]" } },
    // Objects
    { R"({"properties":{"alpha":{"type":"integer"},"al":{"type":"boolean"}},"required":["alpha"],"additionalProperties":false})",
      { R"({"alpha":1})", R"({"al":true,"alpha":2})", "{ \t\n \"alpha\" : 1 , \"al\" : false }" },
      { "{}", R"({"al":true})", R"({"alpha":1,"gamma":1})", R"({"alpha":1,"al":true,})", R"({"alpha":1,"alpha":2})", R"({"\u0061lpha":1})", R"({"alpha":1,"":1})", R"({"alpha":true})", "[]" } },
    { R"({"properties":{"a":{"type":"integer"}}})", { "{}", R"({"a":1})" }, { R"({"b":1})", "1" } },       // no additionalProperties
    { R"({"type":"object"})", { "{}", R"({"a":1,"b":{"c":[]}})", R"({"C:\\x\n":1})" }, { "[]", R"({"a"})", R"({"\u0061":1})" } },
    { R"({"type":"object","required":["a"]})", { R"({"a":1})", R"({"b":2,"a":"x"})" }, { "{}", R"({"b":1})" } },
    { R"({"properties":{"a":{"type":"integer"}},"additionalProperties":{"type":"string"}})", { R"({"x":"hi","a":4,"ab":"c"})" }, { R"({"a":"x"})", R"({"x":1})", R"({"a":1,"a":2})", R"({"a":1,"a":"x"})" } },
    { R"({"properties":{"a\"b\\c\nd":{"type":"boolean"},"é":{}},"additionalProperties":false})", { R"({"a\"b\\c\nd":true,"é":0})" }, { R"({"a\"b\\c\nd":1})" } },
    // Arrays
    { R"({"prefixItems":[{"type":"integer"},{"type":"boolean"}],"items":{"type":"string"},"minItems":1,"maxItems":3})",
      { "[1]", "[1,true]", R"([ 1 , false , "z" ])" }, { "[]", R"([1,true,"z","y"])", "[1,123]", "[1,true,9]", "[1,]", "[,1]" } },
    { R"({"prefixItems":[{"type":"integer"}],"items":false})", { "[]", "[5]" }, { "[5,5]" } },
    { R"({"items":{"type":"integer"},"maxItems":0})", { "[]", "[ ]" }, { "[1]" } },
    // enum, const
    { R"({"enum":["foo","foobar","a\nb",1,12,1.5,true,null,{"k":1}]})", { R"("foo")", R"("foobar")", R"("a\nb")", "1", "12", "1.5", "true", "null", R"({"k":1})" }, { R"("foob")", "13", "false", R"("\u0066oo")" } },
    { R"({"type":"string","enum":["a",1,true]})", { R"("a")" }, { "1", "true" } },
    { R"({"type":"array","items":{"const":1}})", { "[1,1]" }, { "[11]", "[2]" } },
    // anyOf, oneOf, allOf, $ref
    { R"({"oneOf":[{"properties":{"k":{"const":"a"},"v":{"type":"integer"}},"required":["k","v"]},{"properties":{"k":{"const":"b"},"v":{"type":"string"}},"required":["k","v"]}]})",
      { R"({"k":"a","v":1})", R"({"k":"b","v":"hi"})", R"({"v":"hi","k":"b"})" }, { R"({"k":"a","v":"hi"})", R"({"v":1,"k":"b"})", R"({"k":"c","v":1})" } },
    { R"({"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"integer"}},"anyOf":[{"required":["a"]},{"required":["b"]}]})", { R"({"a":1})", R"({"b":1})", R"({"b":1,"a":1})" }, { "{}" } },
    { R"({"$defs":{"Base":{"type":"object","properties":{"id":{"type":"integer"}},"required":["id"]}},"allOf":[{"$ref":"#/$defs/Base"},{"properties":{"name":{"type":"string"}},"required":["name"]}]})",
      { R"({"id":1,"name":"x"})", R"({"name":"x","id":1})" }, { R"({"id":1})", R"({"id":"x","name":"y"})" } },
    { R"({"allOf":[{"properties":{"a":{"type":"integer"}}},{"properties":{"a":{"enum":[1,"x"]}}}]})", { R"({"a":1})" }, { R"({"a":2})", R"({"a":"x"})" } },
    { R"({"$defs":{"a/b~c":{"type":"boolean"}},"$ref":"#/$defs/a~1b~0c"})", { "true" }, { "1" } },
    { R"({"definitions":{"N":{"type":"object","properties":{"v":{"type":"integer"},"n":{"allOf":[{"$ref":"#/definitions/N"}]}}}},"$ref":"#/definitions/N"})", { R"({"v":1,"n":{"n":{"v":2}}})" }, { R"({"n":{"n":1}})" } },
    { R"({"type":"array","items":{"$ref":"#"}})", { "[]", "[[],[[]]]" }, { "[1]", "[[]" } },
};
static const char* const refused[] = {
    "false", "1", R"({"enum":[]})", R"({"type":[]})", R"({"type":"bogus"})", R"({"$ref":"#/$defs/Missing"})", R"({"$ref":"http://example.com/a"})",
    R"({"type":"object","required":["a"],"additionalProperties":false})", R"({"type":"array","minItems":3,"maxItems":2})", R"({"anyOf":[]})",
    R"({"allOf":[{"type":"string"},{"type":"integer"}]})", R"({"allOf":[{"properties":{"a":{}},"additionalProperties":false},{"properties":{"b":{}}}]})",
    R"({"$defs":{"A":{"allOf":[{"$ref":"#/$defs/A"},{"minItems":1}]}},"$ref":"#/$defs/A"})", R"({"$defs":{"A":{"$ref":"#/$defs/B"},"B":{"$ref":"#/$defs/A"}},"$ref":"#/$defs/A"})",
    R"({"not":{"type":"string"}})", R"({"type":"object","patternProperties":{"^x":{}}})",
};

static void test_known() {
    // A saved partial reply cannot be fed to a guide that requires another key order.
    auto options = [](const std::string& req) { return ReplyRules::replay_options(json::parse(req)); };
    expect(options(R"({"response_format":{"type":"json_schema","json_schema":{"schema":{"const":{"a":1,"b":2}}}}})") !=
           options(R"({"response_format":{"type":"json_schema","json_schema":{"schema":{"const":{"b":2,"a":1}}}}})"), "const order affects replay");
    expect(options(R"({"tools":[{"function":{"name":"f","parameters":{"enum":[{"a":1,"b":2}]}}}]})") !=
           options(R"({"tools":[{"function":{"name":"f","parameters":{"enum":[{"b":2,"a":1}]}}}]})"), "enum order affects replay");
    expect(options(R"({"stream":true})") == std::string(4, '\0'), "plain reply keys stay compatible");
    for (const auto& c : cases) {
        const json::Value schema = json::parse(c.schema);
        const JsonGuide guide(&schema);
        for (const auto& text : c.right) expect(follows(guide, text), std::string("should pass: ") + text + "  " + c.schema);
        for (const auto& text : c.wrong) expect(!follows(guide, text), std::string("should not pass: ") + text + "  " + c.schema);
    }
    for (const char* text : refused) {
        const json::Value schema = json::parse(text);
        bool threw = false;
        try { JsonGuide g(&schema); } catch (const JsonGuide::SchemaError&) { threw = true; }
        expect(threw, std::string("should be refused: ") + text);
    }
    const JsonGuide object(nullptr);
    expect(follows(object, R"({"a": [1, true, null, "x"], "b": {"c": -3.5e+2}})") && !follows(object, "[]"), "without a schema: any object");
    expect(object.accepts("{" + std::string(64, ' ')) && !object.accepts("{" + std::string(65, ' ')), "not more than 64 blanks in a row");
    expect(object.accepts("{\"a\":" + std::string(63, '[')) && !object.accepts("{\"a\":" + std::string(64, '[')), "not more than 64 levels");

    const json::Value params = json::parse(R"({"$defs":{"P":{"type":"integer"}},"properties":{"name":{"$ref":"#/$defs/P"},"self":{"$ref":"#"}},"required":["name"]})");
    const JsonGuide call(&params, "get_\"x\"");
    expect(follows(call, R"({"name": "get_\"x\"", "args": {"name": 3, "self": {"name": 4}}})"), "tool call");
    for (const char* text : { R"({"name": "get", "args": {"name": 3}})", R"({"name": "get_\"x\""})", R"({"name": "get_\"x\"", "args": {}})", R"({"args": {"name": "x"}})" })
        expect(!follows(call, text), std::string("tool call should not pass: ") + text);

    // Many properties, and choices that stay open for long.
    json::Value big = json::parse(R"({"type":"object","properties":{},"required":["p199"]})"), props = json::Value::make_object();
    std::string all;
    for (int i = 0; i < 200; ++i) {
        props.set("p" + std::to_string(i), json::parse(i % 2 ? R"({"type":"integer"})" : R"({"type":"string"})"));
        all += (i ? ",\"p" : "{\"p") + std::to_string(i) + (i % 2 ? "\":1" : "\":\"x\"");
    }
    big.set("properties", props);
    expect(follows(JsonGuide(&big), all + "}") && !follows(JsonGuide(&big), R"({"p1":1})"), "200 properties");
    const json::Value open = json::parse(R"({"type":"array","items":{"anyOf":[{"type":"string"},{"type":"string","maxLength":3},{"type":["string","null"]}]}})");
    std::string list = "[null";
    for (int i = 0; i < 300; ++i) list += ",\"abc\"";
    expect(follows(JsonGuide(&open), list + "]", { 3 }), "the same choice 300 times");
}

// Independent recursive JSON Schema validator on parsed json::Value.
static const json::Value* ref_resolve(const json::Value& root, const std::string& ref) {
    if (ref == "#") return &root;
    for (std::string_view pfx : { "#/$defs/", "#/definitions/" }) {
        if (ref.size() > pfx.size() && ref.compare(0, pfx.size(), pfx) == 0) {
            std::string raw = ref.substr(pfx.size()), key;
            for (size_t i = 0; i < raw.size(); ++i) {
                if (raw[i] == '~' && i + 1 < raw.size() && (raw[i + 1] == '0' || raw[i + 1] == '1'))
                    key.push_back(raw[++i] == '0' ? '~' : '/');
                else key.push_back(raw[i]);
            }
            const json::Value* defs = root.get(std::string(pfx.substr(2, pfx.size() - 3)));
            if (defs && defs->is_object()) return defs->get(key);
        }
    }
    return nullptr;
}

static bool validate_value(const json::Value& v, const json::Value& s, const json::Value& root) {
    if (s.is_bool()) return s.b;
    if (!s.is_object()) return false;
    if (const json::Value* r = s.get("$ref")) {
        const json::Value* t = ref_resolve(root, r->str);
        if (!t || !validate_value(v, *t, root)) return false;
    }
    if (const json::Value* t = s.get("type")) {
        auto match_t = [&](const std::string& tn) {
            if (tn == "null") return v.is_null();
            if (tn == "boolean") return v.is_bool();
            if (tn == "integer") return v.is_integer();
            if (tn == "number") return v.is_number();
            if (tn == "string") return v.is_string();
            if (tn == "array") return v.is_array();
            if (tn == "object") return v.is_object();
            return false;
        };
        bool ok = false;
        if (t->is_string()) ok = ok || match_t(t->str);
        else if (t->is_array()) for (const auto& x : t->arr) ok = ok || match_t(x.str);
        if (!ok) return false;
    } else if (s.get("properties") || s.get("required")) {
        if (!v.is_object()) return false;
    } else if (s.get("items") || s.get("prefixItems")) {
        if (!v.is_array()) return false;
    }
    if (const json::Value* c = s.get("const")) {
        if (json::dump(v) != json::dump(*c)) return false;
    }
    if (const json::Value* e = s.get("enum")) {
        bool ok = false;
        const std::string dv = json::dump(v);
        for (const auto& x : e->arr) if (json::dump(x) == dv) ok = true;
        if (!ok) return false;
    }
    if (v.is_object()) {
        const json::Value* props = s.get("properties");
        const json::Value* ap = s.get("additionalProperties");
        if (const json::Value* req = s.get("required"))
            for (const auto& x : req->arr) if (!v.get(x.str)) return false;
        for (const auto& kv : v.obj) {
            const json::Value* ps = (props && props->is_object()) ? props->get(kv.first) : nullptr;
            if (ps) { if (!validate_value(kv.second, *ps, root)) return false; }
            else if (ap) { if (!validate_value(kv.second, *ap, root)) return false; }
        }
    }
    if (v.is_array()) {
        if (const json::Value* mi = s.get("minItems"); mi && v.arr.size() < (size_t)mi->num()) return false;
        if (const json::Value* mx = s.get("maxItems"); mx && v.arr.size() > (size_t)mx->num()) return false;
        const json::Value* px = s.get("prefixItems");
        const json::Value* it = s.get("items");
        size_t plen = (px && px->is_array()) ? px->arr.size() : 0;
        for (size_t i = 0; i < v.arr.size(); ++i) {
            if (i < plen) { if (!validate_value(v.arr[i], px->arr[i], root)) return false; }
            else if (it) { if (!validate_value(v.arr[i], *it, root)) return false; }
        }
    }
    if (const json::Value* ao = s.get("allOf"))
        for (const auto& x : ao->arr) if (!validate_value(v, x, root)) return false;
    for (const char* k : { "anyOf", "oneOf" }) {
        if (const json::Value* u = s.get(k)) {
            bool ok = false;
            for (const auto& x : u->arr) if (validate_value(v, x, root)) ok = true;
            if (!ok) return false;
        }
    }
    return true;
}


static std::string dump_spaced(const json::Value& v) {
    switch (v.type) {
        case json::Type::Null: return "null";
        case json::Type::Bool: return v.b ? "true" : "false";
        case json::Type::Number: return v.is_integer() ? (v.str == "-0" ? "0" : v.str) : json::detail::python_float_repr(v.num());
        case json::Type::String: return json::quote(v.str);
        case json::Type::Array: {
            std::string s = "[ ";
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i) s += ", ";
                s += dump_spaced(v.arr[i]);
            }
            return s + " ]";
        }
        case json::Type::Object: {
            std::string s = "{ ";
            for (size_t i = 0; i < v.obj.size(); ++i) {
                if (i) s += ", ";
                s += json::quote(v.obj[i].first) + ": " + dump_spaced(v.obj[i].second);
            }
            return s + " }";
        }
    }
    return "";
}

// Random schema generator
static json::Value gen_schema(std::mt19937& rng, int depth, int& name_ctr) {
    std::uniform_int_distribution<int> pick(0, depth >= 3 ? 6 : 10);
    int k = pick(rng);
    auto jstr = [](std::string x) { return json::Value::make_string(std::move(x)); };
    auto jint = [](int x) { json::Value v; v.type = json::Type::Number; v.str = std::to_string(x); return v; };

    if (k == 0) { json::Value v = json::Value::make_object(); v.set("type", jstr("null")); return v; }
    if (k == 1) { json::Value v = json::Value::make_object(); v.set("type", jstr("boolean")); return v; }
    if (k == 2) { json::Value v = json::Value::make_object(); v.set("type", jstr("integer")); return v; }
    if (k == 3) { json::Value v = json::Value::make_object(); v.set("type", jstr("number")); return v; }
    if (k == 4) { json::Value v = json::Value::make_object(); v.set("type", jstr("string")); return v; }
    if (k == 5) {
        json::Value v = json::Value::make_object();
        json::Value e = json::Value::make_array();
        int n = 1 + (rng() % 4);
        for (int i = 0; i < n; ++i) {
            int t = rng() % 5;
            if (t == 0) e.arr.push_back(jstr("s" + std::to_string(rng() % 5)));
            else if (t == 1) e.arr.push_back(jstr("pre" + std::to_string(rng() % 3)));
            else if (t == 2) e.arr.push_back(jint((int)(rng() % 20)));
            else if (t == 3) e.arr.push_back(json::Value::make_bool((rng() & 1) != 0));
            else e.arr.push_back(json::Value());
        }
        v.set("enum", std::move(e));
        return v;
    }
    if (k == 6) {
        json::Value v = json::Value::make_object();
        json::Value ts = json::Value::make_array();
        const char* names[] = { "null", "boolean", "integer", "string" };
        for (int i = 0; i < 4; ++i) if (rng() % 2) ts.arr.push_back(jstr(names[i]));
        if (ts.arr.empty()) ts.arr.push_back(jstr("string"));
        v.set("type", std::move(ts));
        return v;
    }
    if (k == 7) {
        json::Value v = json::Value::make_object();
        v.set("type", jstr("object"));
        json::Value props = json::Value::make_object();
        json::Value req = json::Value::make_array();
        int np = rng() % 4;
        for (int i = 0; i < np; ++i) {
            std::string kn = "k" + std::to_string(name_ctr++ % 8);
            if (!props.get(kn)) {
                props.set(kn, gen_schema(rng, depth + 1, name_ctr));
                if (rng() % 2) req.arr.push_back(jstr(kn));
            }
        }
        v.set("properties", std::move(props));
        if (!req.arr.empty()) v.set("required", std::move(req));
        int ap = rng() % 3;
        if (ap == 0) v.set("additionalProperties", json::Value::make_bool(false));
        else if (ap == 1) v.set("additionalProperties", json::Value::make_bool(true));
        else v.set("additionalProperties", gen_schema(rng, depth + 1, name_ctr));
        return v;
    }
    if (k == 8) {
        json::Value v = json::Value::make_object();
        v.set("type", jstr("array"));
        int mn = rng() % 3, mx = mn + (rng() % 3);
        v.set("minItems", jint(mn));
        v.set("maxItems", jint(mx));
        if (rng() % 2) {
            json::Value px = json::Value::make_array();
            int p = rng() % 3;
            for (int i = 0; i < p; ++i) px.arr.push_back(gen_schema(rng, depth + 1, name_ctr));
            v.set("prefixItems", std::move(px));
        }
        if (rng() % 4 == 0) v.set("items", json::Value::make_bool(false));
        else v.set("items", gen_schema(rng, depth + 1, name_ctr));
        return v;
    }
    json::Value v = json::Value::make_object();
    json::Value br = json::Value::make_array();
    int nb = 2 + (rng() % 2);
    for (int i = 0; i < nb; ++i) br.arr.push_back(gen_schema(rng, depth + 1, name_ctr));
    v.set(k == 9 ? "anyOf" : "oneOf", std::move(br));
    return v;
}

static json::Value gen_valid_value(std::mt19937& rng, const json::Value& s, const json::Value& root, int depth) {
    if (s.is_bool()) return json::Value();
    if (const json::Value* r = s.get("$ref")) return gen_valid_value(rng, *ref_resolve(root, r->str), root, depth);
    if (const json::Value* u = s.get("anyOf")) return gen_valid_value(rng, u->arr[rng() % u->arr.size()], root, depth);
    if (const json::Value* u = s.get("oneOf")) return gen_valid_value(rng, u->arr[rng() % u->arr.size()], root, depth);
    if (const json::Value* e = s.get("enum")) return e->arr[rng() % e->arr.size()];
    if (const json::Value* c = s.get("const")) return *c;
    std::string t;
    if (const json::Value* tv = s.get("type")) {
        t = tv->is_string() ? tv->str : tv->arr[rng() % tv->arr.size()].str;
    } else if (s.get("properties") || s.get("required")) t = "object";
    else if (s.get("items") || s.get("prefixItems")) t = "array";
    else t = "null";
    if (t == "null") return json::Value();
    if (t == "boolean") return json::Value::make_bool((rng() & 1) != 0);
    if (t == "integer") { json::Value v; v.type = json::Type::Number; v.str = std::to_string((int)(rng() % 200) - 100); return v; }
    if (t == "number") { json::Value v; v.type = json::Type::Number; v.str = (rng() & 1) ? "3.25" : "-12"; return v; }
    if (t == "string") {
        const char* ss[] = { "", "hello", "a\"b\\c\nd", "café", "日本語😀" };
        return json::Value::make_string(ss[rng() % 5]);
    }
    if (t == "object") {
        json::Value o = json::Value::make_object();
        const json::Value* props = s.get("properties");
        const json::Value* req = s.get("required");
        std::set<std::string> rq;
        if (req) for (const auto& x : req->arr) rq.insert(x.str);
        if (props) {
            std::vector<std::pair<std::string, const json::Value*>> items;
            for (const auto& kv : props->obj) items.push_back({ kv.first, &kv.second });
            std::shuffle(items.begin(), items.end(), rng);
            for (const auto& it : items) {
                if (rq.count(it.first) || (depth < 5 && (rng() % 2 == 0)))
                    o.set(it.first, gen_valid_value(rng, *it.second, root, depth + 1));
            }
        }
        const json::Value* ap = s.get("additionalProperties");
        bool ap_ok = !ap || (ap->is_bool() ? ap->b : true);
        if (ap_ok && depth < 4 && (rng() % 2 == 0)) {
            std::string ek = "extra" + std::to_string(rng() % 9);
            if (!o.get(ek) && (!props || !props->get(ek))) {
                const json::Value* aps = (ap && ap->is_object()) ? ap : nullptr;
                o.set(ek, aps ? gen_valid_value(rng, *aps, root, depth + 1) : json::Value::make_string("v"));
            }
        }
        return o;
    }
    if (t == "array") {
        json::Value a = json::Value::make_array();
        size_t mn = s.get("minItems") ? (size_t)s.get("minItems")->num() : 0;
        size_t mx = s.get("maxItems") ? (size_t)s.get("maxItems")->num() : mn + 2;
        const json::Value* px = s.get("prefixItems");
        const json::Value* it = s.get("items");
        size_t plen = px ? px->arr.size() : 0;
        if (it && it->is_bool() && !it->b) mx = std::min(mx, plen);
        size_t target = mn + (mx > mn ? (rng() % (mx - mn + 1)) : 0);
        for (size_t i = 0; i < target; ++i) {
            if (i < plen) a.arr.push_back(gen_valid_value(rng, px->arr[i], root, depth + 1));
            else if (it && it->is_object()) a.arr.push_back(gen_valid_value(rng, *it, root, depth + 1));
            else a.arr.push_back(json::Value::make_bool(true));
        }
        return a;
    }
    return json::Value();
}

static void test_random() {
    std::mt19937 rng(0xC0FFEE42u);
    int walked = 0, generated = 0, unfinished = 0;
    for (int si = 0; si < 400; ++si) {
        int names = 0;
        const json::Value schema = gen_schema(rng, 0, names);
        std::unique_ptr<JsonGuide> guide;
        try { guide = std::make_unique<JsonGuide>(&schema); } catch (const JsonGuide::SchemaError&) { continue; }     // e.g. two items wanted, one allowed
        // Documents that follow the schema get through.
        for (int i = 0; i < 8; ++i) {
            const json::Value v = gen_valid_value(rng, schema, schema, 0);
            if (!validate_value(v, schema, schema)) continue;
            for (const std::string& text : { json::dump(v), dump_spaced(v) }) {
                expect(follows(*guide, text, { 1, 2, 5, 3, 1, 7 }), "should pass: " + text + "  " + json::dump(schema));
                ++generated;
            }
        }
        // Whatever the guide lets through follows the schema, and there is always a way on.
        for (int i = 0; i < 4; ++i) {
            JsonGuide g = *guide;
            std::string text;
            bool done = false;
            for (int step = 0; step < 400 && !done; ++step) {
                std::vector<char> next, closing;
                for (int b = 0; b < 256; ++b) if (const char c = (char)b; g.accepts({ &c, 1 })) (strchr("}]\",:", b) && b ? closing : next).push_back(c);
                done = g.complete() && ((next.empty() && closing.empty()) || step > 40 || rng() % 3 == 0);
                if (done) break;
                if (next.empty() && closing.empty()) { expect(false, "dead end: " + text + "  " + json::dump(schema)); break; }
                const auto& from = next.empty() || (!closing.empty() && rng() % 5) ? closing : next;
                const char c = from[rng() % from.size()];
                g.push({ &c, 1 });
                text += c;
            }
            if (!done) { ++unfinished; continue; }
            bool valid = false;
            try { valid = validate_value(json::parse(text), schema, schema); } catch (const json::ParseError&) {}
            expect(valid, "should not pass: " + text + "  " + json::dump(schema));
            ++walked;
        }
    }
    printf("random schemas: %d documents written, %d read, %d given up\n", walked, generated, unfinished);
    expect(walked > 1000 && generated > 1000, "enough random documents");
}

static void time_it() {
    const json::Value schema = json::parse(R"({"type":"object","properties":{"summary":{"type":"string"},"score":{"type":"number"},"tags":{"type":"array","items":{"type":"string"}}},"required":["summary"]})");
    JsonGuide g(&schema);
    g.push("{\"summary\":\"");
    const std::vector<std::string> pieces = { " the", "1", "\"", "}", " something", "\n", "\", \"" };
    size_t n = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 50000; ++i) for (const auto& p : pieces) n += g.accepts(p);
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / (50000.0 * pieces.size());
    printf("accepts(): %.2f us per piece (%zu passed)\n", us, n);
}

int main() {
    test_known();
    test_random();
    time_it();
    if (failures) printf("%d of %d checks FAILED\n", failures, checks); else printf("all passed (%d checks)\n", checks);
    return failures ? 1 : 0;
}
