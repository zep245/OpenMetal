//! The CPU backend running real shaders compiled by Apple's compiler.

use openmetal::cpu::*;
use openmetal::ir::{EntryPoint, Module};
use openmetal::metallib::Library;
use std::collections::HashMap;

fn load(data: &[u8], name: &str) -> (Module, EntryPoint) {
    let lib = Library::parse(data).unwrap();
    let f = lib.functions.iter().find(|f| f.name == name).unwrap();
    let m = Module::from_bitcode(lib.bitcode(f).unwrap()).unwrap();
    let e = m.entry_points().into_iter().find(|e| e.name == name).unwrap();
    (m, e)
}

fn f4(v: &Val) -> [f32; 4] {
    let c = v.components().unwrap();
    [c[0].as_f32().unwrap(), c[1].as_f32().unwrap(), c[2].as_f32().unwrap(), c[3].as_f32().unwrap()]
}

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() <= 1e-4 * (1.0 + b.abs())
}

#[test]
fn triangle_vertex_shader() {
    let (m, e) = load(include_bytes!("data/samples/01_triangle.metallib"), "vs");
    let mut bufs = BufferSpace::default();
    let expected = [[0.0, 0.5], [-0.5, -0.5], [0.5, -0.5]];
    for (vid, want) in expected.iter().enumerate() {
        let ctx = ThreadCtx { vertex_id: vid as u32, ..Default::default() };
        let out = run_function(&m, &e, &mut bufs, &ctx).unwrap().unwrap();
        let parts = out.components().unwrap(); // { position, color }
        let pos = f4(&parts[0]);
        assert_eq!([pos[0], pos[1], pos[2], pos[3]], [want[0], want[1], 0.0, 1.0]);
        assert_eq!(f4(&parts[1]), [1.0, 0.0, 0.0, 1.0]);
    }
}

#[test]
fn triangle_fragment_shader() {
    let (m, e) = load(include_bytes!("data/samples/01_triangle.metallib"), "fs");
    let mut bufs = BufferSpace::default();
    let ctx = ThreadCtx {
        frag_coord: [10.0, 20.0, 0.5, 1.0],
        varyings: vec![Val::float4([0.25, 0.5, 0.75, 1.0])],
        ..Default::default()
    };
    let out = run_function(&m, &e, &mut bufs, &ctx).unwrap().unwrap();
    assert_eq!(f4(&out), [0.25, 0.5, 0.75, 1.0]);
}

#[test]
fn math_fragment_shader_matches_the_source_formula() {
    // Real Apple code with sin, cos, sqrt, pow, mix, clamp, smoothstep, ... (03_math.metal)
    let (m, e) = load(include_bytes!("data/samples/03_math.metallib"), "fs_math");
    let mut bufs = BufferSpace::default();
    for &(px, py) in &[(10.0f32, 20.0f32), (123.0, 45.0), (300.0, 150.0)] {
        let ctx = ThreadCtx { frag_coord: [px, py, 0.0, 1.0], ..Default::default() };
        let out = f4(&run_function(&m, &e, &mut bufs, &ctx).unwrap().unwrap());

        // the same formula as the Metal source, in plain Rust
        let (ux, uy) = (px * 0.01, py * 0.01);
        let a = ux.sin() * uy.cos();
        let b = a.abs().sqrt() + (ux.abs() + 0.5).powf(2.2);
        let len = (ux * ux + uy * uy + 1.0).sqrt();
        let v = [ux / len, uy / len, 1.0 / len];
        let d = v[0] * 0.3 + v[1] * 0.5 + v[2] * 0.8;
        let mix = a + (b - a) * 0.25;
        let c = mix.clamp(0.0, 1.0);
        let t = ((d - 0.1) / 0.8).clamp(0.0, 1.0);
        let smooth = t * t * (3.0 - 2.0 * t);
        let step = if a < 0.5 { 0.0 } else { 1.0 };
        let s = smooth + step + b.floor() + (b - b.floor()) + a.min(b) + a.max(b) + mix.clamp(0.0, 1.0)
            + 1.0 / (b + 1.0).sqrt() + a.exp() + (b + 1.0).ln();
        assert!(close(out[0], c), "c: {} vs {}", out[0], c);
        assert!(close(out[1], d), "d: {} vs {}", out[1], d);
        assert!(close(out[2], s), "s: {} vs {}", out[2], s);
        assert_eq!(out[3], 1.0);
    }
}

#[test]
fn compute_kernel_adds_two_arrays() {
    let (m, e) = load(include_bytes!("data/samples/07_compute.metallib"), "k_add");
    let n = 10usize;
    let a: Vec<f32> = (0..n).map(|i| i as f32).collect();
    let b: Vec<f32> = (0..n).map(|i| 100.0 + i as f32 * 0.5).collect();
    let bytes = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let mut bufs = BufferSpace { data: vec![bytes(&a), bytes(&b), vec![0u8; n * 4]], slots: HashMap::from([(0, 0), (1, 1), (2, 2)]), ..Default::default() };
    // 10 threads in groups of 4: the last group has only 2 threads (non-uniform)
    let d = Dispatch { threadgroups: [3, 1, 1], threads_per_threadgroup: [4, 1, 1], grid_threads: Some([n as u32, 1, 1]) };
    dispatch_compute(&m, &e, &mut bufs, &HashMap::new(), &d).unwrap();
    let out: Vec<f32> = bufs.data[2].chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    for i in 0..n {
        assert_eq!(out[i], a[i] + b[i]);
    }
}

#[test]
fn compute_kernel_reports_out_of_range_access() {
    let (m, e) = load(include_bytes!("data/samples/07_compute.metallib"), "k_add");
    // the buffers hold only 2 floats but 4 threads run
    let two = vec![0u8; 8];
    let mut bufs = BufferSpace { data: vec![two.clone(), two.clone(), two], slots: HashMap::from([(0, 0), (1, 1), (2, 2)]), ..Default::default() };
    let d = Dispatch { threadgroups: [1, 1, 1], threads_per_threadgroup: [4, 1, 1], grid_threads: None };
    let err = dispatch_compute(&m, &e, &mut bufs, &HashMap::new(), &d).err().unwrap();
    assert!(err.to_string().contains("outside"), "{err}");
}

#[test]
fn vertex_shader_with_uniform_matrix_and_buffers() {
    // 05_buffers: position = mvp * float4(pos, 1); color = tint * extra[vid]
    let (m, e) = load(include_bytes!("data/samples/05_buffers.metallib"), "vs_uniforms");
    let f = |x: f32| x.to_le_bytes();
    // Uniforms: float4x4 (4 columns of 16 bytes) at 0, float4 tint at 64. Column-major: scale x by 2, translate by (1, 2, 3).
    let cols: [[f32; 4]; 4] = [[2.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [1.0, 2.0, 3.0, 1.0]];
    let mut uniforms: Vec<u8> = cols.iter().flatten().flat_map(|x| f(*x)).collect();
    uniforms.extend([0.5f32, 0.25, 1.0, 1.0].iter().flat_map(|x| f(*x)));
    let extra: Vec<u8> = [1.0f32, 2.0, 3.0].iter().flat_map(|x| f(*x)).collect();
    let mut bufs = BufferSpace { data: vec![uniforms, extra], slots: HashMap::from([(1, 0), (2, 1)]), ..Default::default() };
    let ctx = ThreadCtx {
        vertex_id: 2,
        attributes: HashMap::from([(0, Val::Vec(vec![Val::Float(4.0), Val::Float(5.0), Val::Float(6.0)]))]),
        ..Default::default()
    };
    let out = run_function(&m, &e, &mut bufs, &ctx).unwrap().unwrap();
    let parts = out.components().unwrap();
    assert_eq!(f4(&parts[0]), [2.0 * 4.0 + 1.0, 5.0 + 2.0, 6.0 + 3.0, 1.0]);
    assert_eq!(f4(&parts[1]), [0.5 * 3.0, 0.25 * 3.0, 3.0, 3.0]);
}

fn kernel_from_bc(data: &[u8]) -> (Module, EntryPoint) {
    let m = Module::from_bitcode(data).unwrap();
    let e = m.entry_points().remove(0);
    (m, e)
}

#[test]
fn kernel_with_a_loop() {
    // loops and phi nodes: out[gid] = sum of 0..gid
    let (m, e) = kernel_from_bc(include_bytes!("data/k_loop.bc"));
    let mut bufs = BufferSpace { data: vec![vec![0u8; 6 * 4]], slots: HashMap::from([(0, 0)]), ..Default::default() };
    let d = Dispatch { threadgroups: [2, 1, 1], threads_per_threadgroup: [3, 1, 1], grid_threads: None };
    dispatch_compute(&m, &e, &mut bufs, &HashMap::new(), &d).unwrap();
    let out: Vec<u32> = bufs.data[0].chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    assert_eq!(out, vec![0, 0, 1, 3, 6, 10]);
}

#[test]
fn kernel_with_vec3_structs_uses_metal_layout() {
    // 48-byte elements: pos at 0, vel at 16, mass at 32
    let (m, e) = kernel_from_bc(include_bytes!("data/k_struct.bc"));
    let f = |x: f32| x.to_le_bytes();
    let mut data = Vec::new();
    for (pos, vel, mass) in [([1.0f32, 2.0, 3.0], [10.0f32, 20.0, 30.0], 0.5f32), ([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], 2.0)] {
        let mut el = vec![0u8; 48];
        for (i, x) in pos.iter().enumerate() { el[i * 4..i * 4 + 4].copy_from_slice(&f(*x)); }
        for (i, x) in vel.iter().enumerate() { el[16 + i * 4..16 + i * 4 + 4].copy_from_slice(&f(*x)); }
        el[32..36].copy_from_slice(&f(mass));
        el[12..16].copy_from_slice(&[0xAA; 4]); // padding must stay untouched
        data.extend(el);
    }
    let mut bufs = BufferSpace { data: vec![data], slots: HashMap::from([(0, 0)]), ..Default::default() };
    let d = Dispatch { threadgroups: [1, 1, 1], threads_per_threadgroup: [2, 1, 1], grid_threads: None };
    dispatch_compute(&m, &e, &mut bufs, &HashMap::new(), &d).unwrap();
    let rd = |off: usize| f32::from_le_bytes(bufs.data[0][off..off + 4].try_into().unwrap());
    assert_eq!([rd(0), rd(4), rd(8)], [6.0, 12.0, 18.0]);
    assert_eq!([rd(48), rd(52), rd(56)], [2.0, 2.0, 2.0]);
    assert_eq!(&bufs.data[0][12..16], &[0xAA; 4]);
}

#[test]
fn damaged_kernels_never_panic() {
    let good = include_bytes!("data/k_struct.bc").to_vec();
    for pos in (0..good.len()).step_by(7) {
        for pat in [0x00u8, 0xFF, 0x5A] {
            let mut c = good.clone();
            c[pos] = pat;
            if let Ok(m) = Module::from_bitcode(&c) {
                for e in m.entry_points() {
                    let mut bufs = BufferSpace { data: vec![vec![0u8; 96]], slots: HashMap::from([(0, 0)]), ..Default::default() };
                    let d = Dispatch { threadgroups: [1, 1, 1], threads_per_threadgroup: [2, 1, 1], grid_threads: None };
                    let _ = dispatch_compute(&m, &e, &mut bufs, &HashMap::new(), &d);
                }
            }
        }
    }
}

#[test]
fn real_loop_and_branch_from_apples_compiler() {
    // 04_branch.metal: a loop and an if/else. The SPIR-V translator refuses
    // this shader (control flow); the interpreter runs it as is.
    let (m, e) = load(include_bytes!("data/samples/04_branch.metallib"), "fs_branch");
    let mut bufs = BufferSpace::default();
    for &(px, py) in &[(0.0f32, 0.0f32), (3.0, 150.0), (7.0, 99.0), (13.0, 101.0), (250.0, 500.0)] {
        let ctx = ThreadCtx { frag_coord: [px, py, 0.0, 1.0], ..Default::default() };
        let out = f4(&run_function(&m, &e, &mut bufs, &ctx).unwrap().unwrap());
        let mut acc = 0.0f32;
        for i in 0..(px as i32) % 8 {
            acc += i as f32 * 0.1;
        }
        if py > 100.0 { acc *= 2.0 } else { acc += 1.0 }
        assert!(close(out[0], acc), "at ({px}, {py}): {} vs {acc}", out[0]);
        assert_eq!([out[1], out[2], out[3]], [0.0, 0.0, 1.0]);
    }
}

#[test]
fn nested_struct_buffers_from_apples_compiler() {
    // 08_buffer_layouts: Params (64 bytes), Particle (32 bytes), float3 (16 bytes) elements
    let (m, e) = load(include_bytes!("data/samples/08_buffer_layouts.metallib"), "k_layouts");
    let put = |buf: &mut Vec<u8>, off: usize, vals: &[f32]| {
        for (i, v) in vals.iter().enumerate() {
            buf[off + i * 4..off + i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
    };
    // struct Params { float3 dir; float scale; Inner { float2 a; float b; } inner; float weights[3]; uint count; }
    let mut params = vec![0u8; 64];
    put(&mut params, 0, &[1.0, 2.0, 3.0]); // dir
    put(&mut params, 16, &[2.0]); // scale
    put(&mut params, 24, &[0.5, 9.0]); // inner.a
    put(&mut params, 32, &[10.0]); // inner.b
    put(&mut params, 40, &[100.0, 200.0, 300.0]); // weights
    // struct Particle { float3 pos; float3 vel; }
    let mut ps = vec![0u8; 64];
    let particles = [([1.0f32, 1.0, 1.0], [1.0f32, 2.0, 3.0]), ([5.0, 6.0, 7.0], [0.0, 0.5, 1.0])];
    for (i, (p, v)) in particles.iter().enumerate() {
        put(&mut ps, i * 32, p);
        put(&mut ps, i * 32 + 16, v);
    }
    let dirs = vec![0u8; 3 * 16];
    let idx: Vec<u8> = [2u32, 0].iter().flat_map(|x| x.to_le_bytes()).collect();
    let mut bufs = BufferSpace { data: vec![params, ps, dirs, idx], slots: HashMap::from([(0, 0), (1, 1), (2, 2), (3, 3)]), ..Default::default() };
    let d = Dispatch { threadgroups: [1, 1, 1], threads_per_threadgroup: [2, 1, 1], grid_threads: None };
    dispatch_compute(&m, &e, &mut bufs, &HashMap::new(), &d).unwrap();

    let rd = |buf: usize, off: usize| f32::from_le_bytes(bufs.data[buf][off..off + 4].try_into().unwrap());
    let weights = [100.0f32, 200.0, 300.0];
    for (gid, (p, v)) in particles.iter().enumerate() {
        let want: Vec<f32> = (0..3)
            .map(|k| p[k] + v[k] * 2.0 + [1.0f32, 2.0, 3.0][k] * 10.0 + 0.5 * weights[gid % 3])
            .collect();
        for k in 0..3 {
            assert!(close(rd(1, gid * 32 + k * 4), want[k]), "particle {gid}.{k}");
        }
        // dirs[idx[gid]] = new position; idx = [2, 0]
        let slot = [2usize, 0][gid];
        for k in 0..3 {
            assert!(close(rd(2, slot * 16 + k * 4), want[k]), "dirs[{slot}].{k}");
        }
    }
    // the velocity must not change, and dirs[1] was never written
    assert_eq!(rd(1, 16), 1.0);
    assert_eq!(rd(2, 16), 0.0);
}

#[test]
fn packed_positions_and_instancing_from_apples_compiler() {
    // 10_packed_and_instances: packed_float3 positions (12 bytes each), float4 offsets,
    // instance id, a flat colour and a point size
    let (m, e) = load(include_bytes!("data/samples/10_packed_and_instances.metallib"), "vs_inst");
    let fl = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let offsets = fl(&[0.0, 0.0, 0.0, 0.0, 10.0, 20.0, 30.0, 0.5, -1.0, -2.0, -3.0, 0.0]);
    let positions = fl(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]); // two vertices, 12 bytes each
    let mut bufs = BufferSpace { data: vec![offsets, positions], slots: HashMap::from([(0, 0), (1, 1)]), ..Default::default() };
    let ctx = ThreadCtx { vertex_id: 1, instance_id: 1, ..Default::default() };
    let out = run_function(&m, &e, &mut bufs, &ctx).unwrap().unwrap();
    let parts = out.components().unwrap(); // { position, color, pointSize }
    assert_eq!(f4(&parts[0]), [4.0 + 10.0, 5.0 + 20.0, 6.0 + 30.0, 1.0 + 0.5]);
    let color = f4(&parts[1]);
    assert!(close(color[0], 0.1) && color[1] == 0.5 && color[2] == 0.25 && color[3] == 1.0);
    assert_eq!(parts[2].as_f32(), Some(4.0));
}

fn uints(bytes: &[u8]) -> Vec<u32> {
    bytes.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

#[test]
fn compute_builtins_on_an_uneven_1d_grid() {
    // 09: out[gid.x] = gid.x + tid.y + tg.x + idx + tpg.z + ng.x
    let (m, e) = load(include_bytes!("data/samples/09_compute_builtins.metallib"), "k_builtins");
    let n = 10u32;
    let mut bufs = BufferSpace { data: vec![vec![0u8; n as usize * 4]], slots: HashMap::from([(0, 0)]), ..Default::default() };
    // 10 threads in groups of 4: three groups, the last has 2 threads
    let d = Dispatch { threadgroups: [3, 1, 1], threads_per_threadgroup: [4, 1, 1], grid_threads: Some([n, 1, 1]) };
    dispatch_compute(&m, &e, &mut bufs, &HashMap::new(), &d).unwrap();
    let out = uints(&bufs.data[0]);
    for g in 0..n {
        assert_eq!(out[g as usize], g + 0 + g / 4 + g % 4 + 1 + 3, "thread {g}");
    }
}

#[test]
fn compute_builtins_on_a_2d_grid() {
    // 11: out[gid.y * 8 + gid.x] = gid.x + tid.y + tg.x + tpg.y + ng.x
    let (m, e) = load(include_bytes!("data/samples/11_compute_builtins_2d.metallib"), "k_builtins_2d");
    let mut bufs = BufferSpace { data: vec![vec![0u8; 32 * 4]], slots: HashMap::from([(0, 0)]), ..Default::default() };
    // an 8 x 4 grid in groups of 4 x 2: 2 x 2 groups
    let d = Dispatch { threadgroups: [2, 2, 1], threads_per_threadgroup: [4, 2, 1], grid_threads: Some([8, 4, 1]) };
    dispatch_compute(&m, &e, &mut bufs, &HashMap::new(), &d).unwrap();
    let out = uints(&bufs.data[0]);
    for y in 0..4u32 {
        for x in 0..8u32 {
            assert_eq!(out[(y * 8 + x) as usize], x + y % 2 + x / 4 + 2 + 2, "thread ({x}, {y})");
        }
    }
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[test]
fn threadgroup_memory_argument_and_barriers_reduce_a_group() {
    // 12: k_reduce sums each threadgroup with a loop that has a barrier inside
    let (m, e) = load(include_bytes!("data/samples/12_threadgroup_reduce.metallib"), "k_reduce");
    let input: Vec<f32> = (1..=16).map(|x| x as f32).collect();
    let mut bufs = BufferSpace {
        data: vec![f32_bytes(&input), vec![0u8; 2 * 4]],
        slots: HashMap::from([(0, 0), (1, 1)]),
        ..Default::default()
    };
    bufs.group.arg_sizes.insert(0, 8 * 4); // [[threadgroup(0)]]: 8 floats
    let d = Dispatch { threadgroups: [2, 1, 1], threads_per_threadgroup: [8, 1, 1], grid_threads: None };
    dispatch_compute(&m, &e, &mut bufs, &HashMap::new(), &d).unwrap();
    assert_eq!(floats(&bufs.data[1]), vec![36.0, 100.0]); // 1+..+8 and 9+..+16
    assert!(bufs.group.regions.is_empty(), "group memory is released after the dispatch");
}

#[test]
fn threadgroup_memory_needs_a_length() {
    let (m, e) = load(include_bytes!("data/samples/12_threadgroup_reduce.metallib"), "k_reduce");
    let mut bufs = BufferSpace { data: vec![vec![0u8; 32], vec![0u8; 8]], slots: HashMap::from([(0, 0), (1, 1)]), ..Default::default() };
    let d = Dispatch { threadgroups: [1, 1, 1], threads_per_threadgroup: [8, 1, 1], grid_threads: None };
    let err = dispatch_compute(&m, &e, &mut bufs, &HashMap::new(), &d).err().unwrap();
    assert!(err.to_string().contains("no length was set"), "{err}");
    // too much threadgroup memory
    bufs.group.arg_sizes.insert(0, 1 << 20);
    let err = dispatch_compute(&m, &e, &mut bufs, &HashMap::new(), &d).err().unwrap();
    assert!(err.to_string().contains("more than"), "{err}");
}

#[test]
fn static_threadgroup_array_is_private_to_each_group() {
    // 12: k_static_tile writes tile[tid] then reads tile[63 - tid] after a barrier
    let (m, e) = load(include_bytes!("data/samples/12_threadgroup_reduce.metallib"), "k_static_tile");
    assert_eq!(static_threadgroup_bytes(&m), 64 * 4);
    let mut bufs = BufferSpace { data: vec![vec![0u8; 128 * 4]], slots: HashMap::from([(0, 0)]), ..Default::default() };
    let d = Dispatch { threadgroups: [2, 1, 1], threads_per_threadgroup: [64, 1, 1], grid_threads: None };
    dispatch_compute(&m, &e, &mut bufs, &HashMap::new(), &d).unwrap();
    let out = floats(&bufs.data[0]);
    for tg in 0..2 {
        for tid in 0..64 {
            assert_eq!(out[tg * 64 + tid], (63 - tid) as f32, "group {tg}, thread {tid}");
        }
    }
}

#[test]
fn atomics_count_add_min_and_max() {
    // 13: every thread adds 1 to a counter and updates a sum, a maximum and a minimum
    let (m, e) = load(include_bytes!("data/samples/13_atomics.metallib"), "k_atomics");
    let n = 100usize;
    let vals: Vec<i32> = (0..n as i32).map(|i| (i * 7) % 31 - 15).collect();
    let bytes = |v: &[i32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let mut bufs = BufferSpace {
        data: vec![vec![0u8; 4], bytes(&[0, i32::MIN, i32::MAX]), bytes(&vals)],
        slots: HashMap::from([(0, 0), (1, 1), (2, 2)]),
        ..Default::default()
    };
    let d = Dispatch { threadgroups: [4, 1, 1], threads_per_threadgroup: [32, 1, 1], grid_threads: Some([n as u32, 1, 1]) };
    dispatch_compute(&m, &e, &mut bufs, &HashMap::new(), &d).unwrap();
    assert_eq!(u32::from_le_bytes(bufs.data[0][..4].try_into().unwrap()), n as u32);
    let stats: Vec<i32> = bufs.data[1].chunks(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
    assert_eq!(stats, vec![vals.iter().sum::<i32>(), *vals.iter().max().unwrap(), *vals.iter().min().unwrap()]);
}

#[test]
fn compare_exchange_is_reported_as_not_implemented() {
    let (m, e) = load(include_bytes!("data/samples/13_atomics.metallib"), "k_exchange");
    let mut bufs = BufferSpace { data: vec![vec![0u8; 4], vec![0u8; 16]], slots: HashMap::from([(0, 0), (1, 1)]), ..Default::default() };
    let d = Dispatch { threadgroups: [1, 1, 1], threads_per_threadgroup: [4, 1, 1], grid_threads: None };
    let err = dispatch_compute(&m, &e, &mut bufs, &HashMap::new(), &d).err().unwrap();
    assert!(err.to_string().contains("compare-exchange"), "{err}");
}

#[test]
fn simd_sum_adds_across_the_lanes_of_a_simdgroup() {
    // 14: out[gid] = simd_sum(float(gid)) + lane + simd_size
    let (m, e) = load(include_bytes!("data/samples/14_simd.metallib"), "k_simd");
    let n = 40u32; // one full SIMD-group of 32 and a partial one of 8
    let mut bufs = BufferSpace { data: vec![vec![0u8; n as usize * 4]], slots: HashMap::from([(0, 0)]), ..Default::default() };
    let d = Dispatch { threadgroups: [1, 1, 1], threads_per_threadgroup: [n, 1, 1], grid_threads: None };
    dispatch_compute(&m, &e, &mut bufs, &HashMap::new(), &d).unwrap();
    let out = floats(&bufs.data[0]);
    let sum0: f32 = (0..32).map(|x| x as f32).sum(); // 496
    let sum1: f32 = (32..40).map(|x| x as f32).sum(); // 284
    for g in 0..n {
        let (sum, lane) = if g < 32 { (sum0, g) } else { (sum1, g - 32) };
        assert_eq!(out[g as usize], sum + lane as f32 + 32.0, "thread {g}");
    }
}

#[test]
fn threads_waiting_at_different_things_are_reported() {
    let (m, e) = kernel_from_bc(include_bytes!("data/k_deadlock.bc"));
    let mut bufs = BufferSpace::default();
    let d = Dispatch { threadgroups: [1, 1, 1], threads_per_threadgroup: [4, 1, 1], grid_threads: None };
    let err = dispatch_compute(&m, &e, &mut bufs, &HashMap::new(), &d).err().unwrap();
    assert!(err.to_string().contains("wait at different"), "{err}");
}

#[test]
fn a_barrier_cannot_run_outside_a_dispatch() {
    // single-invocation runs have no other threads to wait for
    let (m, e) = load(include_bytes!("data/samples/12_threadgroup_reduce.metallib"), "k_static_tile");
    let mut bufs = BufferSpace { data: vec![vec![0u8; 256]], slots: HashMap::from([(0, 0)]), ..Default::default() };
    let err = run_function(&m, &e, &mut bufs, &ThreadCtx::default()).err().unwrap();
    assert!(err.to_string().contains("threadgroup memory outside"), "{err}");
}
