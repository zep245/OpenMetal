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
    let mut bufs = BufferSpace { data: vec![bytes(&a), bytes(&b), vec![0u8; n * 4]], slots: HashMap::from([(0, 0), (1, 1), (2, 2)]) };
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
    let mut bufs = BufferSpace { data: vec![two.clone(), two.clone(), two], slots: HashMap::from([(0, 0), (1, 1), (2, 2)]) };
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
    let mut bufs = BufferSpace { data: vec![uniforms, extra], slots: HashMap::from([(1, 0), (2, 1)]) };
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
    let mut bufs = BufferSpace { data: vec![vec![0u8; 6 * 4]], slots: HashMap::from([(0, 0)]) };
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
    let mut bufs = BufferSpace { data: vec![data], slots: HashMap::from([(0, 0)]) };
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
                    let mut bufs = BufferSpace { data: vec![vec![0u8; 96]], slots: HashMap::from([(0, 0)]) };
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
