// sampler.h - Picks the next token from the logits on the CPU: repetition penalty, top-k, temperature, top-p, and a rule for allowed tokens.
//
// Runs once per token over 200K logits, so it scans them with SSE2 against a rising threshold and sorts only the few that can matter.
// Equal logits are ordered by token id, so a seed always gives the same reply.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>
#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#define N2_SSE2 1
#endif

namespace sampler {

using Cand = std::pair<float, uint32_t>;                // logit, token
inline bool better(const Cand& a, const Cand& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); }

// Calls f(i) for every x[i] > limit, in order. f may raise the limit.
template <class F> void above(const float* x, size_t n, const float& limit, F&& f) {
    size_t i = 0;
#ifdef N2_SSE2
    for (; i + 16 <= n; i += 16) {
        const __m128 t = _mm_set1_ps(limit);
        const __m128 a = _mm_or_ps(_mm_cmpgt_ps(_mm_loadu_ps(x + i), t), _mm_cmpgt_ps(_mm_loadu_ps(x + i + 4), t));
        const __m128 b = _mm_or_ps(_mm_cmpgt_ps(_mm_loadu_ps(x + i + 8), t), _mm_cmpgt_ps(_mm_loadu_ps(x + i + 12), t));
        if (_mm_movemask_ps(_mm_or_ps(a, b)))
            for (size_t j = i; j < i + 16; ++j) if (x[j] > limit) f(j);
    }
#endif
    for (; i < n; ++i) if (x[i] > limit) f(i);
}

inline uint32_t argmax(const std::vector<float>& x) {
    float mx = -std::numeric_limits<float>::infinity(); size_t at = 0;
    above(x.data(), x.size(), mx, [&](size_t i) { mx = x[i]; at = i; });
    return (uint32_t)at;
}

// The k best, best first.
inline void top(const std::vector<float>& x, size_t k, std::vector<Cand>& out) {
    out.clear();
    float limit = -std::numeric_limits<float>::infinity();
    const size_t full = 2 * k + 256;
    const auto cut = [&] {
        if (out.size() <= k) return;
        std::nth_element(out.begin(), out.begin() + (k - 1), out.end(), better);
        out.resize(k);
        limit = out[k - 1].first;       // a later token with the same logit would come after it
    };
    above(x.data(), x.size(), limit, [&](size_t i) { out.emplace_back(x[i], (uint32_t)i); if (out.size() == full) cut(); });
    cut();
    std::sort(out.begin(), out.end(), better);
}

// top_k <= 0: no limit. recent: tokens the repetition penalty applies to. allowed (may be empty): can this token come next?
inline uint32_t sample(std::vector<float>& logits, float temp, float top_p, int top_k, const std::vector<uint32_t>& recent, float rep_penalty,
                       std::mt19937& rng, const std::function<bool(uint32_t)>& allowed = {}) {
    thread_local std::vector<Cand> cand;
    if (rep_penalty > 1.0f) for (size_t i = 0; i < recent.size(); ++i) {
        const uint32_t t = recent[i];       // once per distinct token, however often it occurs
        if (t < logits.size() && std::find(recent.begin(), recent.begin() + i, t) == recent.begin() + i)
            logits[t] = logits[t] > 0.0f ? logits[t] / rep_penalty : logits[t] * rep_penalty;
    }
    const bool greedy = temp <= 1e-4f;
    if (greedy && !allowed) return argmax(logits);

    const bool all = top_k <= 0 || top_k >= (int)logits.size();
    if (allowed) {
        const size_t k = std::min(logits.size(), greedy ? (size_t)64 : all ? (size_t)1000 : (size_t)std::min(top_k, 1000));
        top(logits, k, cand);
        cand.erase(std::remove_if(cand.begin(), cand.end(), [&](const Cand& c) { return !allowed(c.second); }), cand.end());
        if (cand.empty()) {                 // nothing the model had in mind: the best of the rest
            top(logits, logits.size(), cand);
            const auto it = std::find_if(cand.begin() + std::min(k, cand.size()), cand.end(), [&](const Cand& c) { return allowed(c.second); });
            if (it != cand.end()) return it->second;
            for (uint32_t t = 0; t < logits.size(); ++t) if (logits[t] == -std::numeric_limits<float>::infinity() && allowed(t)) return t;
            throw std::runtime_error("no token can continue the reply");
        }
        if (greedy) return cand[0].second;
    } else if (all) {
        // Terms below 2^-25 of the sum (at least 1) do not change a float sum any more: leave those tokens out.
        const float limit = logits[argmax(logits)] - 17.5f * temp;
        cand.clear();
        above(logits.data(), logits.size(), limit, [&](size_t i) { cand.emplace_back(logits[i], (uint32_t)i); });
        std::sort(cand.begin(), cand.end(), better);
    } else top(logits, (size_t)top_k, cand);
    if (cand.empty()) return 0;             // no finite logit at all

    const float mx = cand[0].first;
    float sum = 0.0f;
    for (auto& c : cand) sum += c.first = std::exp((c.first - mx) / temp);
    float cum = 0.0f;
    size_t keep = 0;
    while (keep < cand.size() && !(keep && cum >= top_p)) cum += cand[keep++].first /= sum;
    std::uniform_real_distribution<float> dist(0.0f, cum);
    const float r = dist(rng);
    float acc = 0.0f;
    for (size_t i = 0; i < keep; ++i) if (r <= (acc += cand[i].first)) return cand[i].second;
    return cand[0].second;
}

// Keep the ordinary draw, including its unfiltered CPU fallback on wide rows. Only a
// veto needs the logits. The GPU has already penalized them and advanced rng once.
template<class Draw, class Read>
inline uint32_t sample_with_veto(std::vector<float>& logits, float temp, float top_p, int top_k, std::mt19937& rng,
                                 const std::function<bool(uint32_t)>& allowed, Draw draw, Read read) {
    std::mt19937 retry = rng;
    const uint32_t t = draw();
    if (allowed(t)) return t;
    read(logits.data());
    return sample(logits, temp, top_p, top_k, {}, 1.0f, retry, allowed);
}

}  // namespace sampler
