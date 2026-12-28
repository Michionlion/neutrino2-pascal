// C++20, CPU only. Exercise the rendezvous independently of the GPU and HTTP.
#include "decode_queue.h"
#include <atomic>
#include <barrier>
#include <cstdio>
#include <future>
#include <thread>
#include <utility>
#include <vector>

namespace {
using namespace std::chrono_literals;
void check(bool ok) { if (!ok) throw std::runtime_error("decode queue invariant"); }

struct Slot {
    unsigned id, pos = 0;
    uint32_t forward_1tok(uint32_t token, bool) {
        check(token == (id << 16) + pos);
        ++pos;
        return token + 1;
    }
};
struct Worker {
    static constexpr int Width = 8;
    std::atomic<bool> working = false;
    bool fail = false;
    void step(Slot* const* slots, const uint32_t* input, uint32_t* ids, int n) {
        check(n >= 2 && n <= Width && !working.exchange(true));
        std::this_thread::yield();
        for (int i = 0; i < n; ++i) ids[i] = slots[i]->forward_1tok(input[i], true);
        working = false;
        if (fail) throw std::logic_error("worker error");
    }
};
using Q = DecodeQueue<Slot, Worker>;

void busy() {
    Worker worker;
    Q q(worker, 1ms);
    constexpr int n = Worker::Width;
    std::barrier start(n);
    std::vector<std::future<void>> jobs;
    size_t total = 0;
    for (unsigned i = 0; i < n; ++i) {
        unsigned steps = 500 + i * 7;
        total += steps;
        jobs.emplace_back(std::async(std::launch::async, [&, i, steps] {
            Slot s{i};
            Q::Client client(&q);
            start.arrive_and_wait();
            for (unsigned j = 0; j < steps; ++j) {
                uint32_t id, cur = (i << 16) + j;
                if (!client.submit(s, cur, id)) id = s.forward_1tok(cur, true);
                check(id == cur + 1 && s.pos == j + 1);
                if ((j + i) % 107 == 0) std::this_thread::sleep_for(3ms);
                if (j % 17 == i) std::this_thread::yield();
            }
            client.close();
            client.close();
        }));
    }
    for (auto& j : jobs) { check(j.wait_for(20s) == std::future_status::ready); j.get(); }
    auto stats = q.stats();
    size_t done = 0;
    for (size_t i = 1; i < stats.widths.size(); ++i) done += i * stats.widths[i];
    check(!stats.failed && stats.widths[n] > 0 && done == total);
}

void fault() {
    Worker worker;
    worker.fail = true;
    Q q(worker, 2s);
    std::barrier start(2);
    auto run = [&](unsigned i) {
        Q::Client c(&q);
        Slot s{i};
        start.arrive_and_wait();
        uint32_t id;
        try { c.submit(s, i << 16, id); }
        catch (const std::logic_error& e) { return std::string(e.what()) == "worker error"; }
        return false;
    };
    auto first = std::async(std::launch::async, run, 0);
    check(run(1) && first.get() && q.stats().failed);
    Q::Client a(&q), b(&q);
    Slot s{0};
    uint32_t id;
    check(!a.submit(s, 0, id));  // further requests take the independent path
}

// A new caller can join while the GPU is busy. A failed step must wake
// this caller as well, without consuming or duplicating its token.
void late_peer(bool fail) {
    struct Paused : Worker {
        std::promise<void> entered, resume;
        void step(Slot* const* slots, const uint32_t* in, uint32_t* out, int n) {
            entered.set_value();
            check(resume.get_future().wait_for(5s) == std::future_status::ready);
            Worker::step(slots, in, out, n);
        }
    } worker;
    worker.fail = fail;
    using PausedQueue = DecodeQueue<Slot, Paused>;
    PausedQueue q(worker, 2s);
    std::barrier start(2);
    auto run = [&](unsigned i) {
        PausedQueue::Client client(&q);
        Slot s{i};
        uint32_t id;
        start.arrive_and_wait();
        try {
            const bool grouped = client.submit(s, i << 16, id);
            return !fail && grouped && id == (i << 16) + 1 && s.pos == 1;
        } catch (const std::logic_error& e) {
            return fail && std::string(e.what()) == "worker error";
        }
    };
    auto a = std::async(std::launch::async, run, 0);
    auto b = std::async(std::launch::async, run, 1);
    check(worker.entered.get_future().wait_for(5s) == std::future_status::ready);
    std::promise<void> joined;
    auto late = std::async(std::launch::async, [&] {
        PausedQueue::Client client(&q);
        Slot s{2};
        uint32_t id;
        joined.set_value();
        return !client.submit(s, 2 << 16, id) && s.pos == 0 && s.forward_1tok(2 << 16, true) == (2 << 16) + 1;
    });
    joined.get_future().wait();
    check(late.wait_for(15ms) == std::future_status::timeout);
    worker.resume.set_value();
    check(a.get() && b.get());
    // A lone late caller leaves the wait as soon as both peers depart.
    check(late.wait_for(1s) == std::future_status::ready && late.get());
    const auto stats = q.stats();
    check(stats.failed == fail && stats.widths[1] == 1 && stats.widths[2] == (fail ? 0 : 1));
}

void slow_peer() {
    Worker worker;
    Q q(worker);
    Q::Client a(&q);
    Slot s{0};
    uint32_t id;
    check(!a.submit(s, 0, id));  // a solo caller never waits
    Q::Client b(&q);
    auto slow = std::async(std::launch::async, [&] { return a.submit(s, 0, id); });
    check(slow.wait_for(2s) == std::future_status::ready && slow.get() && s.pos == 1 && id == 1);
    b.close();
    check(!a.submit(s, 1, id) && q.stats().widths[1] == 3);
}

// A peer arriving inside the collection window must wake the waiting leader.
// Leave a long window so that waiting for the timer is distinguishable.
void wake_leader() {
    Worker worker;
    Q q(worker, 3s);
    Q::Client a(&q), b(&q);
    Slot x{0}, y{1};
    auto first = std::async(std::launch::async, [&] {
        uint32_t id;
        return a.submit(x, 0, id) && id == 1;
    });
    check(first.wait_for(30ms) == std::future_status::timeout);
    uint32_t id;
    const auto start = std::chrono::steady_clock::now();
    check(b.submit(y, 1 << 16, id) && id == (1 << 16) + 1);
    check(first.get() && q.stats().widths[2] == 1);
    check(std::chrono::steady_clock::now() - start < 2s);
}

// A paused reader costs one window. The next step can start immediately.
// A returning reader waits for the active client and rejoins the same group.
void parked_peer() {
    Worker worker;
    Q q(worker, 600ms);
    Q::Client a(&q), b(&q);
    Slot x{0}, y{1};
    uint32_t id;
    check(a.submit(x, 0, id) && id == 1);
    const auto start = std::chrono::steady_clock::now();
    for (uint32_t i = 1; i < 8; ++i) check(a.submit(x, i, id) && id == i + 1);
    check(std::chrono::steady_clock::now() - start < 500ms);
    auto back = std::async(std::launch::async, [&] {
        uint32_t next;
        return b.submit(y, 1 << 16, next) && next == (1 << 16) + 1;
    });
    check(back.wait_for(30ms) == std::future_status::timeout);
    check(a.submit(x, 8, id) && id == 9 && back.get());
    const auto stats = q.stats();
    check(stats.widths[1] == 8 && stats.widths[2] == 1);
}

struct Held : Slot {
    std::promise<void>* entered = nullptr;
    std::shared_future<void> resume;
    uint32_t forward_1tok(uint32_t token, bool head) {
        if (entered) {
            std::exchange(entered, nullptr)->set_value();
            check(resume.wait_for(5s) == std::future_status::ready);
        }
        return Slot::forward_1tok(token, head);
    }
};
struct Pair {
    static constexpr int Width = 8;
    void step(Held* const* slots, const uint32_t* in, uint32_t* out, int n) {
        for (int i = 0; i < n; ++i) out[i] = slots[i]->forward_1tok(in[i], true);
    }
};

// One decoder times out and runs alone. A peer arriving during that step must
// wait for it and share the next one, instead of staying half a step behind.
void rejoin() {
    static constexpr auto window = 200ms;
    Pair worker;
    using HeldQueue = DecodeQueue<Held, Pair>;
    HeldQueue q(worker, window);
    HeldQueue::Client a(&q), b(&q);
    std::promise<void> entered, resume;
    Held x, y;
    x.id = 0; y.id = 1;
    x.entered = &entered;
    x.resume = resume.get_future().share();
    auto next = [](HeldQueue::Client& c, Held& s, uint32_t cur) {
        uint32_t id;
        return c.submit(s, cur, id) ? id : s.forward_1tok(cur, true);
    };
    auto first = std::async(std::launch::async, [&] { return next(a, x, next(a, x, 0)); });
    check(entered.get_future().wait_for(5s) == std::future_status::ready);
    auto second = std::async(std::launch::async, [&] { return next(b, y, 1 << 16); });
    const bool waited = second.wait_for(2 * window) == std::future_status::timeout;
    resume.set_value();
    check(first.get() == 2 && second.get() == (1 << 16) + 1);
    check(waited && q.stats().widths[2] == 1);
}

// An error in a lone step belongs to its owner. The shared workspace is intact.
void lone_fault() {
    Worker worker;
    Q q(worker, 1ms);
    Q::Client a(&q), b(&q);
    Slot s{0};
    uint32_t id;
    bool thrown = false;
    try { a.submit(s, 7, id); }     // wrong input token
    catch (const std::runtime_error&) { thrown = true; }
    check(thrown && !q.stats().failed);
    Slot t{1};
    check(b.submit(t, 1 << 16, id) && id == (1 << 16) + 1);
}
}

int main() {
    busy();
    slow_peer();
    wake_leader();
    parked_peer();
    rejoin();
    lone_fault();
    fault();
    late_peer(false);
    late_peer(true);
    puts("PASS rotating decoders, slow and late peers, solo bypass, error broadcast and fallback");
}
