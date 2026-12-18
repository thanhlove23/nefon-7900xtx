// Host-only model of in-order queues and record/wait snapshots. No HIP headers.
#include "mac_prefill_shared_aux.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace hf::mac_prefill_aux;

void check(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

// An event wait captures the work prefix current at the time of enqueue,
// not whatever the same event might be recorded to by a later layer.
struct Queues {
    enum Stream { Main, Aux };
    std::array<std::vector<std::function<void()>>, 2> tasks;
    std::array<size_t, 2> done{};
    size_t fork = 0, join = 0;
    unsigned drains = 0;
    void run(Stream s, size_t n) {
        while (done[s] < n) {
            auto i = done[s]++;
            tasks[s][i]();
        }
    }
    void record_fork() { fork = tasks[Main].size(); }
    void wait_fork() {
        tasks[Aux].push_back([this, capture=fork] { run(Main, capture); });
    }
    void record_join() { join = tasks[Aux].size(); }
    void wait_join() {
        tasks[Main].push_back([this, capture=join] { run(Aux, capture); });
    }
    void drain() noexcept { ++drains; run(Aux, tasks[Aux].size()); }
};

void round_trip(bool warm) {
    Queues q;
    int input = 0, routed = 0, shared = 0, out = 0, imprint = 0;
    // The fake restored state and any scratch use happen on the compute
    // stream before the first fork, exactly as in the selected entry point.
    if (warm) q.tasks[Queues::Main].push_back([&] { input = 101; });
    for (int producer : {1, 3, 1}) {
        q.tasks[Queues::Main].push_back([&, producer] {
            check(input == (producer == 1 && imprint == 0 ? (warm ? 101 : 0) : -13),
                  "previous work/scratch must finish before new producer");
            input = producer;
            shared = -7;
        });
        Rejoin guard(q);
        guard.launch_aux([&] {
            q.tasks[Queues::Aux].push_back([&] { shared = 101 * input; });
        });
        q.tasks[Queues::Main].push_back([&] { routed = 11 * input; });
        guard.join();
        q.tasks[Queues::Main].push_back([&, producer] {
            out = routed + shared;
            check(out == 112 * producer, "deterministic reduce saw wrong producer/writes");
            // Prefix snapshot/rollback or another operator may immediately
            // reuse scratch after the reduce on the main queue.
            imprint = out;
            input = shared = routed = -13;
        });
        guard.finish();
    }
    q.run(Queues::Main, q.tasks[Queues::Main].size());
    q.run(Queues::Aux, q.tasks[Queues::Aux].size());
    check(imprint == 112 && shared == -13 && q.drains == 0, "no orphan writes/no success sync");
}

// Exercise every host-side failure point before and after the aux launch.
struct Fault {
    int inject, calls = 0, drained = 0;
    void step() { if (++calls == inject) throw std::runtime_error("injected"); }
    void record_fork() { step(); }
    void wait_fork() { step(); }
    void record_join() { step(); }
    void wait_join() { step(); }
    void drain() noexcept { ++drained; }
};

int main() {
    check(enabled("1") && !enabled(nullptr) && !enabled("") && !enabled("0") && !enabled("11"),
          "AUX is exact opt-in only");
    for (int m = 0; m <= 2050; ++m) {
        check(rows_supported(m) == (m >= 1024 && m <= 2048), "admitted row range");
        const bool ready = engine_supported(true, m, 2048, 1, true, false);
        check(ready == rows_supported(m), "single-slot 2048-K4V2 engine policy");
        check(!engine_supported(false, m, 2048, 1, true, false), "baseline always serial");
        check(!engine_supported(true, m, 2048, 2, true, false), "multi-slot excluded");
        check(!engine_supported(true, m, 4096, 1, true, false), "other outer chunk excluded");
        check(!engine_supported(true, m, 2048, 1, false, false), "K4V4 and other KV excluded");
        check(!engine_supported(true, m, 2048, 1, true, true), "alternate/diagnostic paths excluded");
    }
    check(stock_linear_limit(2048) == (640ull << 20) && stock_linear_limit(1024) == (340ull << 20) &&
          bounded_linear_limit(2048, 4096) == 4096 &&
          bounded_linear_limit(1535, 900ull << 20) == (640ull << 20), "actual allocator capacity");
    check(routed_widths(4,4,6,false) && routed_widths(5,5,5,false) &&
          !routed_widths(3,3,4,false) && !routed_widths(4,5,6,false) &&
          !routed_widths(4,4,6,true) && routed_widths(4,4,4,true) &&
          !routed_widths(4,4,4,false) && !routed_widths(3,3,3,true), "native routed widths");
    check(shared_width(2048,512,8,false,false,2048,512) && !shared_width(2048,512,6,false,false,2048,512) &&
          shared_width(512,2048,8,true,true,512,2048) &&
          !shared_width(512,2048,8,true,false,512,2048) &&
          !shared_width(512,2048,8,true,true,2048,512), "shared geometry and codebook");
    check(streams_supported(true, true, true, true) && !streams_supported(false, true, true, true) &&
          !streams_supported(true, false, true, true) && !streams_supported(true, true, false, true) &&
          !streams_supported(true, true, true, false), "main/aux capture and handle guards");
    round_trip(false);
    round_trip(true);
    for (int i = 1; i <= 7; ++i) {
        Fault f{i};
        try {
            Rejoin guard(f);
            guard.launch_aux([&] { f.step(); });
            f.step(); // routed enqueue
            guard.join();
            f.step(); // reduce enqueue / last launch error
            guard.finish();
            check(false, "fault did not fire");
        } catch (const std::runtime_error&) {
            check(f.calls == i && f.drained == (i >= 3 ? 1 : 0),
                  "only pending AUX drains, including faulty reduce");
        }
    }
    std::cout << "AUX host policy, 2 deferred replay/poison timelines and 7 failure sites passed\n";
}
