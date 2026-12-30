// CPU-only. Build with c++ -std=c++20 -O2 src/test_reasoning_budget.cpp -o test_reasoning_budget
#include "reply_rules.h"
#include "sampler.h"
#include <cstdio>

using T = Neutrino2Tokenizer;
static constexpr uint32_t model = T::MESSAGE_MODEL_ID, think = T::CONTENT_THINK_ID, text = T::CONTENT_TEXT_ID;
static constexpr uint32_t end_msg = T::END_MSG_ID, tool = T::CONTENT_TOOL_JSON_ID, eos = T::EOS_ID;
static int checks = 0, failures = 0;
static void expect(bool ok, const std::string& what) {
    ++checks;
    if (!ok) { ++failures; printf("FAIL %s\n", what.c_str()); }
}

static void options() {
    auto budget = [](const std::string& s) { return ReplyRules::reasoning_budget(json::parse(s)); };
    auto key = [](const std::string& s) { return ReplyRules::replay_options(json::parse(s)); };
    expect(budget("{}") == -1 && budget(R"({"thinking_budget_tokens":-1})") == -1, "unlimited");
    expect(budget(R"({"reasoning_budget_tokens":2147483647})") == 2147483647, "largest budget");
    expect(budget(R"({"thinking_budget_tokens":2})") == 2, "alias");
    expect(budget(R"({"thinking_budget_tokens":null,"reasoning_budget_tokens":0})") == 0, "canonical wins");
    for (const char* bad : { "null", "true", "false", R"("2")", "{}", "[]", "-2", "1.0", "1.5", "1e2",
                             "2147483648", "-2147483649", "12345678901234567890123456789" }) {
        for (const char* field : { "reasoning_budget_tokens", "thinking_budget_tokens" }) {
            const std::string s = std::string("{\"") + field + "\":" + bad + "}";
            try { budget(s); expect(false, s); }
            catch (const std::invalid_argument& e) { expect(std::string(e.what()).find(field) != std::string::npos, s); }
        }
    }
    expect(key("{}") == std::string(4, '\0') && key("{}") == key(R"({"reasoning_budget_tokens":-1})"), "legacy key");
    expect(key(R"({"stop":"x","tools":[]})") == key(R"({"stop":"x","tools":[],"thinking_budget_tokens":-1})"), "legacy tools");
    expect(key("{}") != key(R"({"reasoning_budget_tokens":0})"), "explicit off");
    expect(key(R"({"reasoning_budget_tokens":3})") == key(R"({"thinking_budget_tokens":3})"), "same budget");
    expect(key(R"({"reasoning_budget_tokens":3})") != key(R"({"reasoning_budget_tokens":4})"), "changed budget");
}

static void take(ReplyRules& r, std::initializer_list<uint32_t> ids) {
    for (auto id : ids) {
        expect(r.allowed(id), "expected token " + std::to_string(id));
        r.chosen(id);
    }
}

static void limits(const T& tok) {
    for (int cap : { 1, 10, 11, 16, 1024, 1536, 8192 }) {
        ReplyRules r(tok);
        r.limit_reasoning(9999, cap);
        take(r, {model});
        if (cap <= 10) {
            expect(!r.allowed(think) && r.allowed(text), "too little room for thinking");
            continue;
        }
        take(r, {think});
        const int reserve = cap <= 1024 ? cap / 2 : cap == 1536 ? 512 : 2048;
        int n = 0;
        while (r.allowed('a') && n < cap) { r.chosen('a'); ++n; }
        expect(n == cap - reserve - 5, "answer reserve at " + std::to_string(cap));
        expect(r.forced_token() == end_msg && !r.allowed(eos), "close with the real marker");
        take(r, {end_msg, model, text});
        for (int i = 0; i < reserve; ++i) r.chosen('a');
        expect(r.allowed('a') && !r.allowed(think), "no separate answer cap or re-entry");
    }
    for (int budget : { 0, 3 }) {
        ReplyRules r(tok);
        r.may_think = false;
        take(r, {model, text});  // prompt already selected text
        r.limit_reasoning(budget, 128);
        expect(!r.allowed(think), "no bare thinking marker in text");
        take(r, {'a', end_msg, model});
        expect(!r.allowed(think) && r.allowed(text), "respect disabled thinking after a new header");
    }
    ReplyRules off(tok);
    off.limit_reasoning(0, 128);
    take(off, {model});
    expect(!off.allowed(think), "zero forbids thinking even without prompt priming");
}

static void replay(const T& tok) {
    // A natural early close leaves one token for the second thought. Replay the saved
    // prefix (including the pending sampled token) at every boundary of this transition.
    const std::vector<uint32_t> ids{model, think, 'a', 'b', end_msg, model, think, 'c', end_msg, model, text, 'x', end_msg, model};
    for (size_t cut = 0; cut <= ids.size(); ++cut) {
        ReplyRules r(tok);
        r.limit_reasoning(3, 128);
        for (size_t i = 0; i < cut; ++i) r.chosen(ids[i]);
        for (size_t i = cut; i < ids.size(); ++i) {
            const bool forced = i >= 8 && i <= 10;
            expect(r.forced_token() == (forced ? ids[i] : ~0u), "forced token at " + std::to_string(i));
            if (forced) expect(!r.allowed(think) && !r.allowed('a') && !r.allowed(eos), "only the transition is legal");
            take(r, {ids[i]});
        }
        expect(!r.allowed(think) && r.allowed(text), "spent budget survives replay");
    }
}

static void structured(const T& tok) {
    ReplyRules r(tok);
    r.add_tool("f", nullptr);
    r.must_call = true;
    r.limit_reasoning(1, 128);
    take(r, {model, think});
    expect(!r.allowed(text) && !r.allowed(tool), "no bypass of the required call");
    take(r, {'a', end_msg, model});
    expect(!r.allowed(text) && !r.allowed(think) && !r.allowed('g') && !r.allowed(eos), "required tool header");
    take(r, {'f', tool});
    expect(!r.allowed(end_msg) && !r.allowed('x'), "call requires a JSON object");
    for (char c : std::string(R"({"name":"f","args":{}})")) take(r, {(uint32_t)c});
    take(r, {end_msg, eos});

    ReplyRules j(tok);
    const auto schema = json::parse(R"({"const":{"x":1}})");
    j.answer.emplace(&schema);
    j.limit_reasoning(1, 128);
    take(j, {model, think, 'x', end_msg, model, text});
    expect(!j.allowed(end_msg) && !j.allowed('x') && !j.allowed(think), "answer still follows its schema");
    for (char c : std::string(R"({"x":1})")) take(j, {(uint32_t)c});
    take(j, {end_msg, eos});
}

static void sampling(const T& tok) {
    ReplyRules r(tok);
    r.limit_reasoning(0, 128);
    take(r, {model, text});
    auto allowed = [&](uint32_t t) { return r.allowed(t); };
    // A wide row makes the device hand off to the ordinary CPU sampler. A legal draw
    // outside the first 1000 candidates must survive even with the budget enabled.
    for (int k : { 0, 5000, 1, 3 }) {
        const bool veto = k == 1 || k == 3;
        std::vector<float> row(think + 1, -1000.f), logits(row.size());
        if (veto) { row[think] = 30.f; row['a'] = 10.f; row['b'] = 3.5f; }
        else std::fill_n(row.begin(), 8192, 0.f);
        std::mt19937 rng(0), ref(0);
        auto original = row;
        const auto expected = sampler::sample(original, 1.f, 0.5f, k, {'a'}, 2.f, ref);
        int reads = 0;
        const auto got = sampler::sample_with_veto(logits, 1.f, 0.5f, k, rng, allowed,
            [&] { return sampler::sample(row, 1.f, 0.5f, k, {'a'}, 2.f, rng); },
            [&](float* out) { ++reads; std::copy(row.begin(), row.end(), out); });
        expect(rng == ref && reads == int(veto), "one draw, read back only on veto");
        expect(veto ? expected == think && got == 'a' : expected > 1000 && got == expected, "wide row and single penalty");
    }
}

int main() {
    T tok;
    for (int i = 0; i < 128; ++i) tok.id_to_bytes.emplace_back(1, (char)i);
    options();
    limits(tok);
    replay(tok);
    structured(tok);
    sampling(tok);
    printf("%d checks, %d failures\n", checks, failures);
    return failures != 0;
}
