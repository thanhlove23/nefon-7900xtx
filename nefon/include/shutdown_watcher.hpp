#pragma once
#include <atomic>
#include <chrono>
#include <csignal>
#include <thread>
#include <unistd.h>

namespace hf {
static_assert(std::atomic<int>::is_always_lock_free);
inline std::atomic<int> shutdown_signal{0};

inline void install_shutdown_handlers() {
    std::signal(SIGALRM, [](int) { _exit(128 + shutdown_signal.load(std::memory_order_relaxed)); });
    auto request = [](int sig) {
        if (shutdown_signal.exchange(sig, std::memory_order_relaxed)) _exit(128 + sig);
        // Keep the deadline in force through scheduler and GPU teardown, after listen() returns.
        alarm(2);
    };
    std::signal(SIGINT, request);
    std::signal(SIGTERM, request);
}

template<class Server>
std::jthread watch_shutdown(Server& server) {
    return std::jthread([&server](std::stop_token done) {
        while (!done.stop_requested()) {
            if (shutdown_signal.load(std::memory_order_relaxed) && server.is_running()) {
                server.stop();
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
    });
}
} // namespace hf
