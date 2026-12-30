// Test with a private empty directory. Compare every logit, not just the sampled token.
#include "n2_prefix_cache.h"
#include <cmath>
#include <fstream>

using Tokens = std::vector<uint32_t>;
namespace fs = std::filesystem;

static void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

int main(int argc, char** argv) try {
    require(argc == 3, "usage: peer_logits WEIGHTS EMPTY_DIR");
    const fs::path root = argv[2];
    require(fs::is_directory(root) && fs::is_empty(root), "need an empty test directory");
    Neutrino2Engine a, b;
    a.prefill_chunk = 1024;
    a.int8_passes = 48;
    a.init(argv[1], 4096, KV_Q8, 0, 0, true, 2);
    a.warm_up();
    b.int8_passes = a.int8_passes;
    b.attach_session(a.gpu, a.W, a.max_seq, a.kv_mode, a.prefill_chunk, a.attached_budget());
    b.warm_up();
    require(a.int8_count() == 48 && b.int8_count() == 48, "unexpected projection settings");
    std::mt19937 rng(954);
    Tokens target(3098);
    for (auto& t : target) t = 1000 + rng() % 30000;
    const Tokens archived(target.begin(), target.begin() + 2865);
    std::vector<float> expected(b.VOCAB), actual(b.VOCAB);
    b.prefill(target, expected.data());
    for (float v : expected) require(std::isfinite(v), "invalid cold logits");

    auto read = [&](PrefixCache& cache, const Tokens& prompt, size_t system = 0) {
        TokenDecoder dec(cache.eng, 0, 1, 0, rng, ~0u);
        size_t hit = 0;
        cache.start(dec, prompt, system, &hit);
        return hit;
    };
    for (const bool live : {false, true}) for (const bool damage : {false, true}) {
        const std::string label = std::string(live ? "live" : "point") + (damage ? "-damaged" : "-valid");
        a.reset_cache();
        b.reset_cache();
        auto dir = (root / label).string();
        PrefixCache owner(a, 3), borrower(b, 3);
        owner.interval = borrower.interval = 3600;
        owner.open(CacheTotal::slot_dir(dir, 0), 1ull << 30);
        borrower.open(CacheTotal::slot_dir(dir, 1), 1ull << 30);
        CacheTotal total(dir, {owner.store.get(), borrower.store.get()}, 2ull << 30);
        require(!read(owner, archived), "owner was not cold");
        owner.save_live();
        require(owner.store->snapshot().size() == 1, "no published seed");
        const size_t kept = live ? 1359 : 695;
        Tokens prior(target.begin(), target.begin() + kept);
        if (!live) prior.insert(prior.end(), 100, 47u);
        require(!read(borrower, prior, live ? 0 : kept), "borrower was not cold");
        const auto& e = *owner.store->entries.front();
        const auto* s = e.find(StateStore::ROWS, (kept / 1024 + 1) * 1024);
        require(s && s->bytes > 1024, "expected a block overlapping the local prefix");
        const auto row = owner.store->row_path(s->offset);
        if (damage) {
            // Damage the beginning of the overlapping block. The host must
            // hash it but must never write that part over the valid prefix.
            std::fstream file(row, std::ios::in | std::ios::out | std::ios::binary);
            file.exceptions(std::ios::badbit | std::ios::failbit);
            std::string poison(1024, '!');
            file.write(poison.data(), poison.size());
            file.close();
        }
        const auto hit = read(borrower, target);
        b.read_head(actual.data());
        const bool exact = std::memcmp(expected.data(), actual.data(), actual.size() * sizeof(float)) == 0;
        std::printf("%s: %zu reused, %zu logits, exact=%d\n", label.c_str(), hit, actual.size(), exact);
        require(hit == (damage ? kept : archived.size()) && exact, "cache mismatch");
        require(fs::exists(row) && a.kv_tokens == archived && b.kv_tokens == target, "changed owner or history");
        if (live) {
            const auto again = read(borrower, prior);
            require(again + 1 == prior.size(), "lost the previous prompt's retry point");
            std::printf("%s retry: %zu reused\n", label.c_str(), again);
        }
    }

    // The K/V overlap ends between checkpoints. Preserve the old retry
    // even if a peer's longer state turns out to be unreadable.
    for (std::string mode : {"valid", "damaged", "cancel", "retired", "partial"}) {
        a.reset_cache();
        b.reset_cache();
        const auto dir = (root / ("switch-" + mode)).string();
        PrefixCache owner(a, 2), borrower(b, 2);
        owner.interval = borrower.interval = 3600;
        owner.open(CacheTotal::slot_dir(dir, 0), 1ull << 30);
        borrower.open(CacheTotal::slot_dir(dir, 1), 1ull << 30);
        CacheTotal total(dir, {owner.store.get(), borrower.store.get()}, 2ull << 30);
        require(!read(owner, archived), "unexpected owner reuse");
        owner.save_live();
        require(owner.store->snapshot().size() == 1, "no peer checkpoint");
        Tokens prior(target.begin(), target.begin() + (mode == "cancel" ? 1359 : 2380));
        if (mode != "cancel") prior.insert(prior.end(), 400, 17u);
        TokenDecoder original_dec(b, 0, 1, 0, rng, ~0u);
        size_t old_hit = 0;
        auto cur = borrower.start(original_dec, prior, 55, &old_hit);
        require(!old_hit, "prior was not cold");
        std::vector<float> original(b.VOCAB);
        b.read_head(original.data());
        if (mode == "retired" || mode == "partial") {
            borrower.interval = 0;
            cur = borrower.next(original_dec, cur, 4);
            require(borrower.unfinished && borrower.store->snapshot().empty(), "unclaimed reply was visible");
            borrower.finish(original_dec, cur, false);
            borrower.interval = 3600;
            require(!borrower.unfinished && borrower.store->snapshot().size() == 1, "no retired save");
        }
        if (mode == "partial") {
            Tokens more = b.kv_tokens;
            const size_t before = more.size();
            more.insert(more.end(), 600, 23u);
            int checks = 0;
            size_t hit = 0;
            TokenDecoder follow(b, 0, 1, 0, rng, ~0u);
            borrower.interval = 0;
            b.prefill_chunk = 256;
            const auto t = borrower.start(follow, more, 55, &hit, [&] { return !checks++; });
            b.prefill_chunk = 1024;
            borrower.interval = 3600;
            require(t == b.CANCELLED && hit == before && b.kv_tokens.size() > before &&
                    b.kv_tokens.size() < more.size() - 1, "did not stop during the follow-up");
        }
        if (mode == "damaged") {
            const auto* s = owner.store->entries.front()->find(StateStore::ROWS, archived.size());
            require(s, "missing overlapping final block");
            std::fstream file(owner.store->row_path(s->offset), std::ios::in | std::ios::out | std::ios::binary);
            file.exceptions(std::ios::badbit | std::ios::failbit);
            file.write("damage", 6);
            file.close();
        }
        if (mode == "cancel") {
            TokenDecoder dec(b, 0, 1, 0, rng, ~0u);
            size_t hit = 0;
            const auto t = borrower.start(dec, target, 55, &hit, [] { return false; });
            require(t == b.CANCELLED && hit == prior.size(), "cancelled after losing live state");
        } else {
            const auto hit = read(borrower, target, 55);
            b.read_head(actual.data());
            require(hit == (mode == "damaged" ? 55 : archived.size()), "unexpected prefix on switch");
            require(!std::memcmp(expected.data(), actual.data(), actual.size() * sizeof(float)), "switch logits");
            std::printf("switch-%s: %zu reused, %zu logits, exact=1\n", mode.c_str(), hit, actual.size());
        }
        const auto again = read(borrower, prior, 55);
        b.read_head(actual.data());
        require(again + 1 == prior.size(), "lost retry point");
        require(!std::memcmp(original.data(), actual.data(), actual.size() * sizeof(float)), "retry logits");
        std::printf("retry-%s: %zu reused, %zu logits, exact=1\n", mode.c_str(), again, actual.size());
    }

    // Losing a local checkpoint must still permit the identical peer copy.
    {
        a.reset_cache();
        b.reset_cache();
        const auto dir = (root / "duplicate").string();
        const Tokens head(target.begin(), target.begin() + 1906);
        PrefixCache owner(a, 3), borrower(b, 3);
        for (auto* session : {&owner, &borrower}) {
            session->interval = 3600;
            session->open(CacheTotal::slot_dir(dir, session == &owner ? 0 : 1), 1ull << 30);
            require(!read(*session, head), "duplicate seed was not cold");
            session->save_live();
            require(session->store->entries.size() == 1, "could not seed both slots");
        }
        CacheTotal total(dir, {owner.store.get(), borrower.store.get()}, 2ull << 30);
        b.reset_cache();
        const auto* section = borrower.store->entries.front()->find(StateStore::ROWS, 1024);
        require(section, "missing duplicate row");
        std::fstream file(borrower.store->row_path(section->offset), std::ios::in | std::ios::out | std::ios::binary);
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file.write("damage", 6);
        file.close();
        const size_t hit = read(borrower, target);
        b.read_head(actual.data());
        const bool exact = std::memcmp(expected.data(), actual.data(), actual.size() * sizeof(float)) == 0;
        std::printf("duplicate: %zu reused, %zu logits, exact=%d\n", hit, actual.size(), exact);
        require(hit == head.size() && exact && borrower.store->entries.empty(), "local recovery mismatch");
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
