use openmetal::ir::{EntryPoint, Module, Stage};
use openmetal::metallib::Library;
use openmetal::spirv::to_bytes;
use openmetal::translate::translate;
use std::process::Command;

const DATA: &[u8] = include_bytes!("data/triangle.metallib");

fn module(i: usize) -> Module {
    let lib = Library::parse(DATA).unwrap();
    let bc = lib.bitcode(&lib.functions[i]).unwrap();
    Module::from_bitcode(bc).unwrap()
}

/// Run spirv-val when it is installed (the build workflow installs it).
fn validate(name: &str, words: &[u32]) {
    let path = std::env::temp_dir().join(format!("openmetal-test-{name}.spv"));
    std::fs::write(&path, to_bytes(words)).unwrap();
    match Command::new("spirv-val").arg(&path).output() {
        Ok(out) => assert!(out.status.success(), "spirv-val failed: {}", String::from_utf8_lossy(&out.stderr)),
        Err(_) => eprintln!("spirv-val not installed: skipping validation"),
    }
}

#[test]
fn reads_entry_point_metadata() {
    let vs = module(0).entry_points();
    assert_eq!(vs.len(), 1);
    assert_eq!(vs[0].stage, Stage::Vertex);
    assert_eq!(vs[0].name, "vs");
    assert_eq!(vs[0].outputs.len(), 2);
    assert_eq!(vs[0].outputs[0].kind(), Some("air.position"));
    assert_eq!(vs[0].outputs[1].kind(), Some("air.vertex_output"));
    assert_eq!(vs[0].inputs.len(), 1);
    assert_eq!(vs[0].inputs[0].kind(), Some("air.vertex_id"));
    assert_eq!(vs[0].inputs[0].after("air.arg_name"), Some("vid"));

    let fs = module(1).entry_points();
    assert_eq!(fs.len(), 1);
    assert_eq!(fs[0].stage, Stage::Fragment);
    assert_eq!(fs[0].outputs[0].kind(), Some("air.render_target"));
    assert_eq!(fs[0].inputs.len(), 2);
    assert!(fs[0].inputs[1].has("air.perspective"));
}

#[test]
fn reads_vertex_function_body() {
    let m = module(0);
    let f = &m.functions[m.find_function("vs").unwrap()];
    assert_eq!(f.blocks.len(), 1);
    assert_eq!(f.blocks[0].len(), 18); // same count as the LLVM disassembly
    assert_eq!(f.args.len(), 1);
}

#[test]
fn translates_vertex_shader() {
    let m = module(0);
    let e = &m.entry_points()[0];
    let t = translate(&m, e).unwrap();
    assert_eq!(t.words[0], 0x0723_0203);
    assert_eq!(t.words[3] as usize > 1, true);
    validate("vs", &t.words);
}

#[test]
fn translates_fragment_shader() {
    let m = module(1);
    let e = &m.entry_points()[0];
    let t = translate(&m, e).unwrap();
    assert_eq!(t.words[0], 0x0723_0203);
    validate("fs", &t.words);
}

#[test]
fn compute_kernel_with_graphics_inputs_is_refused() {
    let m = module(0);
    let mut e: EntryPoint = m.entry_points().remove(0);
    e.stage = Stage::Kernel;
    let err = translate(&m, &e).err().unwrap();
    assert!(err.to_string().contains("compute input"), "{err}");
}

#[test]
fn buffer_layout_disagreement_is_reported() {
    let m = Module::from_bitcode(include_bytes!("data/buffer_mismatch.bc")).unwrap();
    let e = &m.entry_points()[0];
    let err = translate(&m, e).err().unwrap();
    assert!(err.to_string().contains("Metal says 8"), "{err}");
}

#[test]
fn damaged_bitcode_never_panics() {
    let lib = Library::parse(DATA).unwrap();
    let good = lib.bitcode(&lib.functions[0]).unwrap().to_vec();
    let try_all = |bytes: &[u8]| {
        if let Ok(m) = Module::from_bitcode(bytes) {
            for e in m.entry_points() {
                let _ = translate(&m, &e);
            }
        }
    };
    for n in (0..good.len()).step_by(3) {
        try_all(&good[..n]);
    }
    for pos in (0..good.len()).step_by(5) {
        for pat in [0x00u8, 0xFF, 0x5A] {
            let mut c = good.clone();
            c[pos] = pat;
            try_all(&c);
        }
    }
}

const OPS: &[u8] = include_bytes!("data/ops.bc");
const BRANCH: &[u8] = include_bytes!("data/branch.bc");

#[test]
fn translates_many_instruction_kinds() {
    let m = Module::from_bitcode(OPS).unwrap();
    let e = &m.entry_points()[0];
    assert_eq!(e.inputs.len(), 3);
    let t = translate(&m, e).unwrap();
    validate("ops", &t.words);
    // GLSL.std.450 is imported because of sqrt/fma/clamp
    let text: Vec<u8> = to_bytes(&t.words);
    assert!(text.windows(12).any(|w| w == b"GLSL.std.450"));
}

#[test]
fn branches_give_a_clear_error() {
    let m = Module::from_bitcode(BRANCH).unwrap();
    let e = &m.entry_points()[0];
    let err = translate(&m, e).err().unwrap();
    assert!(err.to_string().contains("control flow"), "{err}");
}
