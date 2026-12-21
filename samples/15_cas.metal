#include <metal_stdlib>
using namespace metal;

// The classic compare-exchange loop: value = max(value, gid * 3).
kernel void k_cas_loop(device atomic_uint *value [[buffer(0)]],
                       uint gid [[thread_position_in_grid]]) {
    uint expected = atomic_load_explicit(value, memory_order_relaxed);
    uint desired = gid * 3;
    while (desired > expected &&
           !atomic_compare_exchange_weak_explicit(value, &expected, desired,
                                                  memory_order_relaxed, memory_order_relaxed)) {
    }
}

// A non-zero expected value, so the comparison in the code shows what the call returns.
kernel void k_cas_nonzero(device atomic_uint *slot [[buffer(0)]],
                          device uint *out [[buffer(1)]],
                          uint gid [[thread_position_in_grid]]) {
    uint expected = 5;
    bool ok = atomic_compare_exchange_weak_explicit(slot, &expected, 9u,
                                                    memory_order_relaxed, memory_order_relaxed);
    out[gid] = ok ? 1000u : expected;
}
