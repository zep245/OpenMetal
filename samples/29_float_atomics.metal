#include <metal_stdlib>
using namespace metal;

// needs Metal 3.0 or newer
// Metal only has float atomics in device memory.
kernel void k_float_atomics(device atomic_float *d [[buffer(0)]],
                            device float *out [[buffer(1)]],
                            uint i [[thread_position_in_grid]]) {
    atomic_fetch_add_explicit(&d[0], 1.5f, memory_order_relaxed);
    atomic_fetch_sub_explicit(&d[1], 0.5f, memory_order_relaxed);
    out[i] = atomic_exchange_explicit(&d[2], float(i), memory_order_relaxed);
    atomic_store_explicit(&d[3], 2.0f, memory_order_relaxed);
    out[i] += atomic_load_explicit(&d[3], memory_order_relaxed);
}
