//! Real shaders compiled by Apple's Metal compiler (made by the `Metal samples`
//! workflow). Each one either translates and validates, or fails with the
//! message for the feature that is still missing.

use openmetal::ir::Module;
use openmetal::metallib::Library;
use openmetal::spirv::to_bytes;
use openmetal::translate::{translate, Translation};
use std::process::Command;

fn load(data: &[u8]) -> Vec<(String, Result<Translation, String>)> {
    let lib = Library::parse(data).unwrap();
    let mut out = Vec::new();
    for f in &lib.functions {
        let m = Module::from_bitcode(lib.bitcode(f).unwrap()).unwrap();
        for e in m.entry_points() {
            out.push((e.name.clone(), translate(&m, &e).map_err(|x| x.to_string())));
        }
    }
    out
}

fn validate(name: &str, words: &[u32]) {
    let path = std::env::temp_dir().join(format!("openmetal-sample-{name}.spv"));
    std::fs::write(&path, to_bytes(words)).unwrap();
    match Command::new("spirv-val").arg(&path).output() {
        Ok(o) => assert!(o.status.success(), "spirv-val: {}", String::from_utf8_lossy(&o.stderr)),
        Err(_) => eprintln!("spirv-val not installed: skipping validation"),
    }
}

fn must_translate(data: &[u8], expected: &[&str]) {
    let results = load(data);
    let names: Vec<&str> = results.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, expected);
    for (name, r) in results {
        let t = r.unwrap_or_else(|e| panic!("{name}: {e}"));
        validate(&name, &t.words);
    }
}

fn must_fail(data: &[u8], name: &str, text: &str) {
    let results = load(data);
    let (n, r) = &results[0];
    assert_eq!(n, name);
    let err = r.as_ref().err().unwrap_or_else(|| panic!("{n} should not translate yet"));
    assert!(err.contains(text), "{err}");
}

#[test]
fn triangle() {
    must_translate(include_bytes!("data/samples/01_triangle.metallib"), &["vs", "fs"]);
}

#[test]
fn vertex_attributes() {
    let data = include_bytes!("data/samples/02_stage_in.metallib");
    must_translate(data, &["vs_main", "fs_main"]);
    // no "untested" notes any more: the layout was checked on real output
    for (_, r) in load(data) {
        assert!(r.unwrap().warnings.is_empty());
    }
}

#[test]
fn math_functions() {
    must_translate(include_bytes!("data/samples/03_math.metallib"), &["fs_math"]);
}

#[test]
fn branches_not_yet() {
    must_fail(include_bytes!("data/samples/04_branch.metallib"), "fs_branch", "control flow");
}

#[test]
fn buffers() {
    let data = include_bytes!("data/samples/05_buffers.metallib");
    must_translate(data, &["vs_uniforms"]);
    let t = load(data).remove(0).1.unwrap();
    let slots: Vec<(u32, u32, bool)> = t.bindings.iter().map(|b| (b.set, b.binding, b.read_only)).collect();
    assert_eq!(slots, vec![(0, 1, true), (0, 2, true)]);
}

#[test]
fn textures_not_yet() {
    must_fail(include_bytes!("data/samples/06_texture.metallib"), "fs_tex", "textures");
}

#[test]
fn compute() {
    let data = include_bytes!("data/samples/07_compute.metallib");
    must_translate(data, &["k_add"]);
    let t = load(data).remove(0).1.unwrap();
    let slots: Vec<(u32, bool)> = t.bindings.iter().map(|b| (b.binding, b.read_only)).collect();
    assert_eq!(slots, vec![(0, true), (1, true), (2, false)]);
}

#[test]
fn nested_struct_layouts() {
    // 08: float3 members, nested struct, array, uint: sizes and alignments match what Apple reports
    let data = include_bytes!("data/samples/08_buffer_layouts.metallib");
    must_translate(data, &["k_layouts"]);
    let t = load(data).remove(0).1.unwrap();
    let slots: Vec<(u32, bool)> = t.bindings.iter().map(|b| (b.binding, b.read_only)).collect();
    assert_eq!(slots, vec![(0, true), (1, false), (2, false), (3, true)]);
}

#[test]
fn packed_vectors_instances_and_point_size() {
    must_translate(include_bytes!("data/samples/10_packed_and_instances.metallib"), &["vs_inst"]);
}

#[test]
fn compute_builtins() {
    must_translate(include_bytes!("data/samples/09_compute_builtins.metallib"), &["k_builtins"]);
    must_translate(include_bytes!("data/samples/11_compute_builtins_2d.metallib"), &["k_builtins_2d"]);
}

fn must_fail_named(data: &[u8], name: &str, text: &str) {
    let results = load(data);
    let (_, r) = results.iter().find(|(n, _)| n == name).unwrap_or_else(|| panic!("no entry point {name}"));
    let err = r.as_ref().err().unwrap_or_else(|| panic!("{name} should not translate"));
    assert!(err.contains(text), "{err}");
}

#[test]
fn translator_refuses_what_the_cpu_backend_runs() {
    // threadgroup memory, atomics and SIMD functions run on the CPU backend, not in the SPIR-V translator
    let tg = include_bytes!("data/samples/12_threadgroup_reduce.metallib");
    must_fail_named(tg, "k_reduce", "control flow");
    must_fail_named(tg, "k_static_tile", "global variables");
    let atomics = include_bytes!("data/samples/13_atomics.metallib");
    must_fail_named(atomics, "k_atomics", "air.atomic");
    must_fail_named(include_bytes!("data/samples/14_simd.metallib"), "k_simd", "simdgroup");
}

#[test]
fn translator_refuses_the_rest_of_the_atomic_and_simd_samples() {
    let cas = include_bytes!("data/samples/15_cas.metallib");
    must_fail_named(cas, "k_cas_loop", "control flow");
    must_fail_named(cas, "k_cas_nonzero", "air.atomic");
    must_fail_named(include_bytes!("data/samples/16_more_atomics.metallib"), "k_more_atomics", "air.atomic");
    must_fail_named(include_bytes!("data/samples/17_threadgroup_atomics.metallib"), "k_threadgroup_atomics", "control flow");
    must_fail_named(include_bytes!("data/samples/18_simd_more.metallib"), "k_simd_more", "simdgroup");
    must_fail_named(include_bytes!("data/samples/19_simd_ballot.metallib"), "k_ballot", "air.simd_ballot");
}
