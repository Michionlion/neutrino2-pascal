#pragma once
#include <array>
#include <bitset>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <mutex>
#include <stdexcept>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

// A request joins after prefill and leaves before handing its slot back.
// Only complete, ready input tokens enter a group. The first waiter drives
// the GPU using the context it already has. All other callers keep their
// slot and stay asleep until their own token is ready or the step fails.
template<class Slot, class Worker>
class DecodeQueue {
    using Clock = std::chrono::steady_clock;
    static constexpr int Max = Worker::Width;
    struct Ticket {
        Slot* slot;
        uint32_t token;
        uint32_t id = 0;
        bool done = false;
        std::exception_ptr error{};
    };

    Worker& worker;
    std::mutex mu;
    std::condition_variable changed;
#ifdef _WIN32
    // A condition variable can round a sub-millisecond timeout to a full
    // Windows clock tick. Only one leader collects at a time. Its private
    // timer and wake event leave the machine's timer resolution untouched.
    struct Signal {
        std::condition_variable fallback;
        HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        // CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, also for older SDKs.
        HANDLE timer = CreateWaitableTimerExW(nullptr, nullptr, 0x2, TIMER_MODIFY_STATE | SYNCHRONIZE);
        bool armed = false;   // guarded by the same lock as count and active

        ~Signal() {
            if (timer) CloseHandle(timer);
            if (event) CloseHandle(event);
        }
        void notify_one() {
            if (armed) SetEvent(event);
            else fallback.notify_one();
        }
        template<class Predicate>
        void wait_until(std::unique_lock<std::mutex>& lock, Clock::time_point deadline, Predicate done) {
            using Tick = std::chrono::duration<LONGLONG, std::ratio<1, 10'000'000>>;
            LARGE_INTEGER due;
            due.QuadPart = std::chrono::duration_cast<Tick>(Clock::now() - deadline).count();
            if (due.QuadPart >= 0 || done()) return;
            if (!event || !timer || !SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE)) {
                fallback.wait_until(lock, deadline, done);
                return;
            }
            HANDLE handles[] = { event, timer };
            armed = true;
            while (!done() && Clock::now() < deadline) {
                lock.unlock();
                const DWORD result = WaitForMultipleObjects(2, handles, FALSE, INFINITE);
                lock.lock();
                if (result != WAIT_OBJECT_0) break;
            }
            armed = false;
            CancelWaitableTimer(timer);
        }
    } ready;
#else
    std::condition_variable ready;
#endif
    // Only wait for clients seen in the previous group, plus new arrivals.
    // A late client becomes expected again as soon as it submits a token.
    std::bitset<Max> active, expected, arrived;
    int count = 0;
    bool busy = false, failed = false;
    std::array<Ticket*, Max> waiting{};
    std::array<uint64_t, Max+1> widths{};
    const std::chrono::microseconds window;

    int join() {
        std::lock_guard lock(mu);
        for (int i = 0; i < Max; ++i) {
            if (active[i]) continue;
            active.set(i);
            expected.set(i);
            return i;
        }
        throw std::logic_error("too many decoders");
    }
    void leave(int peer) {
        std::lock_guard lock(mu);
        active.reset(peer);
        expected.reset(peer);
        if (arrived == expected) ready.notify_one();
    }

    // Called by the first waiter. No queue or request mutex is held during GPU work.
    bool dispatch(std::unique_lock<std::mutex>& lock) {
        // A decoder can be sampling, saving a checkpoint, or stalled on a socket.
        // Bound the collection window and never wait for a particular slot.
        if (arrived != expected)
            ready.wait_until(lock, Clock::now() + window, [&] { return arrived == expected; });
        expected = arrived;
        arrived.reset();
        const int n = count;
        std::array<Ticket*, Max> current{};
        waiting.swap(current);
        count = 0;
        if (n == 1) {
            ++widths[1];
            // The peers have left. Use the usual asynchronous sampling path.
            if (active.count() == 1) return false;
            // A peer missed the window. Its next token has to wait for this
            // step, or both would keep running half a step apart and never
            // group again. The owner drives its own slot and workspace here.
            Ticket& t = *current[0];
            busy = true;
            lock.unlock();
            try { t.id = t.slot->forward_1tok(t.token, true); }
            catch (...) { t.error = std::current_exception(); }
            lock.lock();
            busy = false;
            t.done = true;
            changed.notify_all();
            return true;
        }
        busy = true;
        lock.unlock();

        std::exception_ptr error;
        Slot* slots[Max];
        uint32_t tokens[Max], ids[Max];
        for (int i = 0; i < n; ++i) {
            slots[i] = current[i]->slot;
            tokens[i] = current[i]->token;
        }
        try {
            worker.step(slots, tokens, ids, n);
        } catch (...) { error = std::current_exception(); }

        lock.lock();
        busy = false;
        if (error) {
            // Only the current group touched the worker. Release any pending
            // tokens back to their own callers without forwarding them here.
            failed = true;
            waiting.fill(nullptr);
            arrived.reset();
            count = 0;
        } else ++widths[n];
        for (int i = 0; i < n; ++i) {
            Ticket& t = *current[i];
            if (!error) t.id = ids[i];
            t.error = error;
            t.done = true;
        }
        changed.notify_all();
        return true;
    }

    bool submit(int peer, Slot& slot, uint32_t token, uint32_t& id) {
        Ticket ticket{&slot, token};
        std::unique_lock lock(mu);
        // With one request there is nothing to collect. Keep its normal
        // decode/sampler pipeline including the asynchronous GPU path.
        expected.set(peer);
        if (active.count() == 1 || failed) { ++widths[1]; return false; }
        waiting[count++] = &ticket;
        arrived.set(peer);
        if (arrived == expected) ready.notify_one();
        changed.wait(lock, [&] { return ticket.done || failed || (!busy && waiting[0] == &ticket); });
        if (!ticket.done) {
            if (failed) { ++widths[1]; return false; }
            if (!dispatch(lock)) return false;
        }
        if (ticket.error) std::rethrow_exception(ticket.error);
        id = ticket.id;
        return true;
    }

public:
    explicit DecodeQueue(Worker& w, std::chrono::microseconds delay = std::chrono::microseconds(350))
        : worker(w), window(delay) {}

    struct Stats { std::array<uint64_t, Max+1> widths; bool failed; };
    Stats stats() {
        std::lock_guard lock(mu);
        return {widths, failed};
    }

    class Client {
        DecodeQueue* queue;
        const int peer;
    public:
        explicit Client(DecodeQueue* q) : queue(q), peer(q ? q->join() : -1) {}
        Client(const Client&) = delete;
        Client& operator=(const Client&) = delete;
        void close() { if (queue) { queue->leave(peer); queue = nullptr; } }
        ~Client() { close(); }
        bool submit(Slot& slot, uint32_t token, uint32_t& id) {
            return queue && queue->submit(peer, slot, token, id);
        }
    };
};
