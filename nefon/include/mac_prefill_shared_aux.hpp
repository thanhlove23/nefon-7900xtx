// Host-side policy and enqueue lifetime for opt-in native MACaQ and Mia prefill.
#pragma once

#include <cstddef>

namespace hf::mac_prefill_aux {

inline constexpr bool enabled(const char* value) {
    return value && value[0] == '1' && value[1] == '\0';
}

// 2048 full ring blocks plus sizeable suffixes after a hit/tail restore.
// Short suffixes stay serial rather than paying fork/join overhead.
inline constexpr bool rows_supported(int rows) {
    return rows >= 1024 && rows <= 2048;
}

inline constexpr bool engine_supported(bool opt_in, int rows, int chunk_cap, int slots,
                                       bool k4v2, bool incompatible) {
    return opt_in && rows_supported(rows) && chunk_cap == 2048 && slots == 1 &&
           k4v2 && !incompatible;
}

inline constexpr bool routed_widths(int gate, int up, int down, bool mcg) {
    if (mcg) return gate == 4 && up == 4 && down == 4;
    return (gate == 4 || gate == 5) && up == gate && (down == 5 || down == 6);
}

inline constexpr bool shared_width(int in, int out, int bits, bool mcg, bool routed_mcg,
                                   int wanted_in, int wanted_out) {
    return mcg == routed_mcg && bits == 8 && in == wanted_in && out == wanted_out;
}

inline constexpr bool streams_supported(bool available, bool distinct,
                                        bool main_not_capturing, bool aux_not_capturing) {
    return available && distinct && main_not_capturing && aux_not_capturing;
}

inline constexpr size_t stock_linear_limit(int rows) {
    return (rows > 1024 ? 640ull : 340ull) << 20;
}

inline constexpr size_t bounded_linear_limit(int rows, size_t work_bytes) {
    const size_t stock = stock_linear_limit(rows);
    return work_bytes < stock ? work_bytes : stock;
}

// A single host enqueue owner, across the same ordered compute stream.
// After join, later kernels/reuse on compute depend on aux before completion.
// An exception after auxiliary writes are enqueued must drain aux even if
// the compute wait was already issued. No success-path host synchronisation.
template<class Enqueue>
class Rejoin {
public:
    explicit Rejoin(Enqueue& e) : enqueue_(e) {}
    Rejoin(const Rejoin&) = delete;
    Rejoin& operator=(const Rejoin&) = delete;
    ~Rejoin() { if (pending_) enqueue_.drain(); }

    template<class Launch>
    void launch_aux(Launch launch_shared) {
        enqueue_.record_fork();
        enqueue_.wait_fork();
        pending_ = true;
        launch_shared();
        enqueue_.record_join();
    }
    void join() { enqueue_.wait_join(); }
    void finish() noexcept { pending_ = false; }

private:
    Enqueue& enqueue_;
    bool pending_ = false;
};

} // namespace hf::mac_prefill_aux
