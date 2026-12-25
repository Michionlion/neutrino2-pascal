// Unit test for CopyDraft (src/copy_draft.h): the same suggestions as a search over the whole text.
// Build: g++ -std=c++20 -O2 -Wall -Wextra -Isrc src/test_copy_draft.cpp -o /tmp/test_copy_draft
#include "copy_draft.h"
#include <chrono>
#include <cstdio>
#include <random>

static std::vector<uint32_t> search(std::vector<uint32_t> s, uint32_t cur, int max) {
    s.push_back(cur);
    const int last = (int)s.size() - 1;
    int best = 0, at = -1;
    for (int p = last - 1; p >= 0; --p) {
        int m = 0;
        while (m < CopyDraft::MAX_MATCH && m <= p && s[p - m] == s[last - m]) ++m;
        if (m > best) { best = m; at = p; }
    }
    if (best < CopyDraft::MIN_MATCH) return {};
    std::vector<uint32_t> out;
    for (int i = 1; i <= max; ++i) { s.push_back(s[at + i]); out.push_back(s.back()); }
    return out;
}

int main() {
    std::mt19937 g(1);
    CopyDraft d;
    std::vector<uint32_t> text;
    long bad = 0, hits = 0; const int rounds = 6000;
    for (int r = 0; r < rounds; ++r) {
        if (g() % 40 == 0) text.resize(text.empty() ? 0 : g() % text.size());                   // another conversation, or an edited one
        for (int i = g() % 8; i--;) text.push_back(g() % 50);
        if (text.size() > 1500) text.resize(300);
        uint32_t cur = g() % 50;
        if (g() % 2 && text.size() > 60) {                                                      // repeat an earlier passage
            const size_t from = g() % (text.size() - 40), n = 3 + g() % 30;
            for (size_t i = 0; i < n; ++i) text.push_back(text[from + i]);
            if (g() % 8) cur = text[from + n];
        }
        const int max = 1 + g() % 7;
        const auto a = d.suggest(text, cur, max), b = search(text, cur, max);
        hits += !b.empty();
        if (a != b && bad++ < 5) printf("FAIL round %d: %zu tokens, expected %zu\n", r, a.size(), b.size());
    }
    // A repetition is continued beyond the end of the text.
    const auto rep = d.suggest({ 7, 8, 9, 7, 8, 9, 7, 8, 9 }, 7, 7);
    if (rep != std::vector<uint32_t>{ 8, 9, 7, 8, 9, 7, 8 }) { ++bad; printf("FAIL repetition\n"); }
    printf("%s %d random texts, %ld with a suggestion\n", bad || hits < rounds / 4 ? "FAIL" : "ok  ", rounds, hits);

    std::vector<uint32_t> big(60000);
    for (auto& t : big) t = g() % 5000;
    d.suggest(big, 1, 7);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 200; ++i) { big.push_back(g() % 5000); d.suggest(big, 1, 7); }
    printf("     %.0f us per call in a 60,000-token conversation\n", std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 200);
    return bad || hits < rounds / 4;
}
