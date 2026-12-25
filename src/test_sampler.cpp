// Unit test for the sampler (src/sampler.h): the same tokens as a plain version that sorts everything.
// Build: g++ -std=c++20 -O2 -Wall -Wextra -Isrc src/test_sampler.cpp -o /tmp/test_sampler
#include "sampler.h"
#include <chrono>
#include <cstdio>
#include <set>

using Rule = std::function<bool(uint32_t)>;

static uint32_t plain(std::vector<float> x, float temp, float top_p, size_t k, const std::vector<uint32_t>& recent, float pen, std::mt19937& rng, const Rule& allowed) {
    for (uint32_t t : std::set<uint32_t>(recent.begin(), recent.end())) x[t] = x[t] > 0 ? x[t] / pen : x[t] * pen;
    std::vector<sampler::Cand> c;
    for (uint32_t i = 0; i < x.size(); ++i) c.emplace_back(x[i], i);
    std::sort(c.begin(), c.end(), sampler::better);
    const bool greedy = temp <= 1e-4f;
    if (k == 0 || k > c.size()) k = c.size();
    if (allowed) {
        k = std::min(k, (size_t)(greedy ? 64 : 1000));
        if (greedy) k = 64;
        std::vector<sampler::Cand> ok;
        for (size_t i = 0; i < k; ++i) if (allowed(c[i].second)) ok.push_back(c[i]);
        if (ok.empty()) for (const auto& e : c) if (allowed(e.second)) return e.second;
        c = ok; k = c.size();
    }
    if (greedy) return c[0].second;
    c.resize(k);
    float sum = 0, cum = 0, acc = 0; size_t keep = 0; const float mx = c[0].first;
    for (auto& e : c) sum += e.first = std::exp((e.first - mx) / temp);
    for (auto& e : c) { ++keep; cum += e.first /= sum; if (cum >= top_p) break; }
    const float r = std::uniform_real_distribution<float>(0.0f, cum)(rng);
    for (size_t i = 0; i < keep; ++i) if (r <= (acc += c[i].first)) return c[i].second;
    return c[0].second;
}

int main() {
    std::mt19937 g(3);
    long bad = 0; const int runs = 10000;
    for (int it = 0; it < runs; ++it) {
        const size_t n = it % 50 ? 1100 + g() % 2000 : 20000;
        const int shape = g() % 5;
        std::vector<float> x(n);
        std::normal_distribution<float> noise(0, shape == 1 ? 1.0f : 3.0f);
        for (auto& v : x) v = noise(g);
        if (shape == 2) for (int i = 0; i < 20; ++i) x[g() % n] += 12;      // a few favourites
        if (shape == 3) x[g() % n] += 30;                                   // one certain token
        if (shape == 4) for (auto& v : x) v = std::round(v);                // many equal logits
        std::vector<uint32_t> recent;
        if (g() % 2) for (int i = 0; i < 64; ++i) recent.push_back((uint32_t)(g() % (g() % 2 ? n : 40)));
        const float temps[] = { 0, 0.3f, 0.6f, 1.0f, 1.7f }, ps[] = { 0.5f, 0.95f, 1.0f }, temp = temps[g() % 5], p = ps[g() % 3], pen = g() % 2 ? 1.05f : 1.0f;
        const size_t ks[] = { 0, 1, 20, 64, 1000, n }, k = ks[g() % 6];
        const Rule rules[] = { {}, {}, [](uint32_t t) { return t % 3 != 0; }, [](uint32_t t) { return t % 701 == 5; }, [](uint32_t t) { return t == 777; } };
        const Rule& rule = rules[g() % 5];
        std::mt19937 r1(it), r2(it);
        auto y = x;
        const uint32_t want = plain(x, temp, p, k, recent, pen, r1, rule), got = sampler::sample(y, temp, p, (int)k, recent, pen, r2, rule);
        if ((want != got || r1 != r2) && bad++ < 5) printf("FAIL shape %d n %zu temp %.1f top_p %.2f top_k %zu: %u, expected %u\n", shape, n, temp, p, k, got, want);
    }
    printf("%s %d random cases pick the same token as sorting everything\n", bad ? "FAIL" : "ok  ", runs);
    return bad != 0;
}
