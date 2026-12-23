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
fn branches() {
    must_translate(include_bytes!("data/samples/04_branch.metallib"), &["fs_branch"]);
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
fn textures_and_samplers() {
    must_translate(include_bytes!("data/samples/06_texture.metallib"), &["fs_tex"]);
    must_translate(include_bytes!("data/samples/20_texture_read_write.metallib"), &["k_texture_copy"]);
    must_translate(include_bytes!("data/samples/21_texture_sample_variants.metallib"), &["fs_sample_variants"]);
    must_translate(include_bytes!("data/samples/22_depth_and_cube.metallib"), &["fs_depth_cube"]);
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
fn atomics_on_buffers() {
    must_translate(include_bytes!("data/samples/13_atomics.metallib"), &["k_atomics", "k_exchange"]);
    must_translate(include_bytes!("data/samples/15_cas.metallib"), &["k_cas_loop", "k_cas_nonzero"]);
    must_translate(include_bytes!("data/samples/16_more_atomics.metallib"), &["k_more_atomics"]);
}

#[test]
fn threadgroup_memory_and_barriers() {
    must_translate(include_bytes!("data/samples/12_threadgroup_reduce.metallib"), &["k_reduce", "k_static_tile"]);
    must_translate(include_bytes!("data/samples/17_threadgroup_atomics.metallib"), &["k_threadgroup_atomics"]);
}

#[test]
fn fragment_outputs_discard_depth_and_primitive_id() {
    // discard_fragment (OpKill), a depth output (FragDepth) and the primitive_id input
    must_translate(include_bytes!("data/samples/23_render_outputs.metallib"), &["fs_outputs"]);
}

#[test]
fn simd_group_functions() {
    // these need SPIR-V 1.3 and the subgroup capabilities; spirv-val rejects them otherwise
    must_translate(include_bytes!("data/samples/14_simd.metallib"), &["k_simd"]);
    must_translate(include_bytes!("data/samples/18_simd_more.metallib"), &["k_simd_more"]);
    must_translate(include_bytes!("data/samples/19_simd_ballot.metallib"), &["k_ballot"]);
}
