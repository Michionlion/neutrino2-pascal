// copy_draft.h - Drafts by copying: finds where the conversation already had the last few tokens and suggests what came next there.
//
// Agents repeat file names, code, tool arguments, and quoted results. Costs microseconds on the CPU, and the model checks every token.
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

struct CopyDraft {
    static constexpr int MIN_MATCH = 6;             // shorter matches are right too rarely
    static constexpr int MAX_MATCH = 48, MAX_TRIES = 64;

    // Up to `max` tokens that may follow text + cur. Usually `text` is the previous one with some tokens added; anything else is fine too.
    std::vector<uint32_t> suggest(const std::vector<uint32_t>& text, uint32_t cur, int max) {
        size_t same = 0;
        const size_t n = std::min(seq.size(), text.size());
        while (same < n && seq[same] == text[same]) ++same;
        while (seq.size() > same) pop();
        for (size_t i = same; i < text.size(); ++i) push(text[i]);
        push(cur);

        std::vector<uint32_t> out;
        const int last = (int)seq.size() - 1;
        int best = 0, at = -1, tries = 0;
        if (last >= MIN_MATCH - 1)
            for (int p = prev[last]; p >= 0 && best < MAX_MATCH && tries++ < MAX_TRIES; p = prev[p]) {      // latest first
                int m = 0;
                while (m < MAX_MATCH && m <= p && seq[p - m] == seq[last - m]) ++m;
                if (m > best) { best = m; at = p; }
            }
        if (best < MIN_MATCH) return out;
        for (int i = 1; i <= max; ++i) out.push_back(at + i <= last ? seq[at + i] : out[at + i - last - 1]);    // runs on into itself: a repetition
        return out;
    }

private:
    std::vector<uint32_t> seq;
    std::vector<int> prev;                          // the position before with the same hash of its last MIN_MATCH tokens, or -1
    std::vector<int> head = std::vector<int>(1 << 16, -1);

    size_t slot(size_t end) const {
        uint64_t h = 0;
        for (int k = 0; k < MIN_MATCH; ++k) h = (h ^ seq[end - k]) * 0x9E3779B97F4A7C15ull, h ^= h >> 29;
        return h & (head.size() - 1);
    }
    void push(uint32_t t) {
        seq.push_back(t);
        const int i = (int)seq.size() - 1;
        if (i < MIN_MATCH - 1) { prev.push_back(-1); return; }
        int& h = head[slot(i)];
        prev.push_back(h); h = i;
    }
    void pop() {
        const int i = (int)seq.size() - 1;
        if (i >= MIN_MATCH - 1) head[slot(i)] = prev[i];
        seq.pop_back(); prev.pop_back();
    }
};
