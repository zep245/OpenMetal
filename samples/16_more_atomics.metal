#include <metal_stdlib>
using namespace metal;

kernel void k_more_atomics(device atomic_uint *u [[buffer(0)]],
                           device atomic_int *i [[buffer(1)]],
                           uint gid [[thread_position_in_grid]]) {
    atomic_fetch_sub_explicit(&u[0], 1u, memory_order_relaxed);
    atomic_fetch_and_explicit(&u[1], ~(1u << (gid % 32)), memory_order_relaxed);
    atomic_fetch_or_explicit(&u[2], 1u << (gid % 32), memory_order_relaxed);
    atomic_fetch_xor_explicit(&u[3], gid, memory_order_relaxed);
    atomic_fetch_max_explicit(&u[4], gid, memory_order_relaxed);
    atomic_fetch_min_explicit(&u[5], gid, memory_order_relaxed);
    atomic_store_explicit(&i[0], int(gid), memory_order_relaxed);
    int v = atomic_load_explicit(&i[1], memory_order_relaxed);
    atomic_fetch_add_explicit(&i[2], v, memory_order_relaxed);
}
