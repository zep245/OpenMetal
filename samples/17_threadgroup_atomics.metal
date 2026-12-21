#include <metal_stdlib>
using namespace metal;

kernel void k_threadgroup_atomics(device uint *out [[buffer(0)]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint tg [[threadgroup_position_in_grid]]) {
    threadgroup atomic_uint counter;
    if (tid == 0) {
        atomic_store_explicit(&counter, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_fetch_add_explicit(&counter, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        out[tg] = atomic_load_explicit(&counter, memory_order_relaxed);
    }
}
