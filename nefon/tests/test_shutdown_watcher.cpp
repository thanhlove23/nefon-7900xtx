#include "shutdown_watcher.hpp"
#include <sys/wait.h>

static bool check_exit(int second_signal, int expected) {
    const auto child = fork();
    if (child < 0) return false;
    if (!child) {
        hf::install_shutdown_handlers();
        struct Listener {
            std::atomic<bool> running{false};
            std::atomic<int> stops{0};
            bool is_running() const { return running; }
            void stop() { ++stops; }
        } listener;
        {
            auto watcher = hf::watch_shutdown(listener);
            raise(SIGTERM);
            listener.running = true;
            for (int i = 0; i < 100 && !listener.stops; ++i) usleep(10000);
        }
        if (listener.stops != 1) _exit(1);
        if (second_signal) raise(second_signal);
        else sleep(4); // Simulate a stuck destructor after the listener is gone.
        _exit(2);
    }
    int status;
    return waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == expected;
}

int main() {
    return !(check_exit(SIGINT, 128 + SIGINT) && check_exit(0, 128 + SIGTERM));
}
