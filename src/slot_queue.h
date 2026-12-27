#pragma once
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <vector>

// Clients wait in arrival order. A request may choose among idle slots by
// prefix affinity, but never waits for a particular slot or reads a busy one.
class SlotQueue {
    struct State { bool busy = false; uint64_t last = 0; };
    std::vector<State> states;
    std::deque<uint64_t> waiting;
    size_t active = 0;
    uint64_t clock = 0;
    bool closed = false;
    std::mutex mu;
    std::condition_variable changed;

    void give_back(size_t i) {
        std::lock_guard<std::mutex> lock(mu);
        states[i] = { false, ++clock };
        --active;
        changed.notify_all();
    }

public:
    struct Counts { size_t active, waiting; };
    explicit SlotQueue(size_t count) : states(count) {
        if (!count) throw std::invalid_argument("no inference slots");
    }
    Counts counts() {
        std::lock_guard<std::mutex> lock(mu);
        return { active, waiting.size() };
    }

    class Lease {
        friend class SlotQueue;
        SlotQueue* owner;
        size_t i;
        Lease(SlotQueue* q, size_t slot) : owner(q), i(slot) {}
    public:
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        explicit operator bool() const { return owner != nullptr; }
        size_t index() const { return i; }
        void release() {
            if (owner) { owner->give_back(i); owner = nullptr; }
        }
        ~Lease() { release(); }
    };

    // Both callbacks must be nonblocking. Poll the connection even when
    // all engines are busy, so a disconnected waiter cannot hold up the line.
    template<class Cancel, class Score>
    Lease take(Cancel cancelled, Score score) {
        std::unique_lock<std::mutex> lock(mu);
        const auto ticket = ++clock;
        waiting.push_back(ticket);
        auto abandon = [&] {
            waiting.erase(std::find(waiting.begin(), waiting.end(), ticket));
            changed.notify_all();
        };
        try {
            while (!closed && !cancelled()) {
                if (waiting.front() == ticket && active < states.size()) {
                    size_t best = states.size(), best_score = 0;
                    for (size_t i = 0; i < states.size(); ++i) if (!states[i].busy) {
                        const size_t value = states.size() == 1 ? 0 : score(i);
                        if (best == states.size() || value > best_score ||
                            (value == best_score && states[i].last < states[best].last)) {
                            best = i;
                            best_score = value;
                        }
                    }
                    states[best].busy = true;
                    ++active;
                    waiting.pop_front();
                    if (active < states.size()) changed.notify_all();
                    return Lease(this, best);
                }
                changed.wait_for(lock, std::chrono::milliseconds(100));
            }
        } catch (...) {
            abandon();
            throw;
        }
        abandon();
        return Lease(nullptr, 0);
    }

    bool stop(std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(mu);
        closed = true;
        changed.notify_all();
        return changed.wait_for(lock, timeout, [&] { return active == 0 && waiting.empty(); });
    }
};
