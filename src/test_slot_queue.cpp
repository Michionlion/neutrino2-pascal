// CPU only. Run with a C++20 compiler and threads. No model or GPU needed.
#include "slot_queue.h"
#include <atomic>
#include <cstdio>
#include <future>
#include <thread>

using namespace std::chrono_literals;
static void check(bool ok) {
    if (!ok) throw std::runtime_error("slot queue invariant failed");
}

static void wait_for(SlotQueue& q, size_t count) {
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (q.counts().waiting != count) {
        check(std::chrono::steady_clock::now() < deadline);
        std::this_thread::sleep_for(1ms);
    }
}

int main() {
    auto stay = [] { return false; };
    auto any = [](size_t) { return size_t(0); };
    SlotQueue q(2);
    {
        auto a = q.take(stay, any);
        auto b = q.take(stay, [&](size_t i) { check(i == 1); return size_t(1); });
        check(a.index() == 0 && b.index() == 1 && q.counts().active == 2);
        a.release();
        a.release();
        check(q.counts().active == 1);
    }
    try {
        auto lease = q.take(stay, [](size_t i) { return 42 * i; });
        check(lease.index() == 1);
        throw 1;
    } catch (int) {}
    try {
        (void)q.take(stay, [](size_t) -> size_t { throw 2; });
        check(false);
    } catch (int) {}
    check(q.counts().waiting == 0 && q.counts().active == 0);
    auto a = q.take(stay, any);
    check(a.index() == 0);   // least recently used
    auto b = q.take(stay, any);
    std::vector<int> order;
    std::atomic<int> cancel{ -1 };
    std::vector<std::future<void>> tasks;
    for (int i = 0; i < 5; ++i) {
        tasks.emplace_back(std::async(std::launch::async, [&, i] {
            auto lease = q.take([&] { return cancel == i; }, any);
            if (i == 2) { check(!lease); return; }
            check(lease && lease.index() == 0);
            order.push_back(i);    // the second slot is held throughout
        }));
        wait_for(q, i + 1);
    }
    cancel = 2;
    wait_for(q, 4);
    a.release();
    for (auto& t : tasks) t.get();
    check(order == std::vector<int>({ 0, 1, 3, 4 }));
    auto c = q.take(stay, any);
    auto pending = std::async(std::launch::async, [&] { return bool(q.take(stay, any)); });
    wait_for(q, 1);
    check(!q.stop(10ms));   // running clients still own their sessions
    check(!pending.get());
    b.release(); c.release();
    check(q.stop(1s) && !q.take(stay, any));
    SlotQueue single(1);
    check(bool(single.take(stay, [](size_t) -> size_t { throw 3; })));
    puts("PASS exclusivity, reuse, exceptions, FIFO, disconnect, drain and single-slot admission");
}
