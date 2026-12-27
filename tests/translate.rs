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
fn an_if_else_with_a_phi_translates() {
    let m = Module::from_bitcode(BRANCH).unwrap();
    let e = &m.entry_points()[0];
    let t = translate(&m, e).unwrap();
    validate("branch", &t.words);
}

/// Make every constant float vector of the module list itself as its first member.
/// (Index vectors such as shuffle masks are left alone: the translator reads those directly.)
fn make_constants_contain_themselves(m: &mut Module, function: usize) -> usize {
    use openmetal::ir::{Const, Type, ValueKind};
    let globals = m.values.len() as u32;
    let is_float_vector = |m: &Module, ty| matches!(m.ty(ty), Type::Vector { elem, .. } if matches!(m.ty(*elem), Type::Float));
    let mut targets: Vec<(Option<usize>, usize)> = Vec::new(); // (function table?, index)
    for (i, v) in m.values.iter().enumerate() {
        if matches!(v.kind, ValueKind::Const(Const::Aggregate(_))) && is_float_vector(m, v.ty) {
            targets.push((None, i));
        }
    }
    for (i, v) in m.functions[function].values.iter().enumerate() {
        if matches!(v.kind, ValueKind::Const(Const::Aggregate(_))) && is_float_vector(m, v.ty) {
            targets.push((Some(function), i));
        }
    }
    for (table, i) in &targets {
        let (list, id) = match table {
            None => (&mut m.values[*i], *i as u32),
            Some(f) => (&mut m.functions[*f].values[*i], globals + *i as u32),
        };
        if let ValueKind::Const(Const::Aggregate(items)) = &mut list.kind {
            if let Some(first) = items.first_mut() {
                *first = id;
            }
        }
    }
    targets.len()
}

#[test]
fn a_constant_that_contains_itself_is_an_error_not_a_crash() {
    // Found by damaging shaders byte by byte: such a constant used to make the
    // translator call itself until the stack overflowed (which cannot be caught).
    let mut m = module(0);
    let entry = m.entry_points().remove(0);
    assert!(make_constants_contain_themselves(&mut m, entry.function) > 0, "the shader has no float vector constant");
    let err = translate(&m, &entry).err().expect("must be refused");
    assert!(err.to_string().contains("nested too deeply"), "{err}");
}

#[test]
fn translates_integer_textures_gather_and_point_coordinates() {
    let samples: [(&[u8], &str); 4] = [
        (include_bytes!("data/samples/25_integer_textures.metallib"), "k_uint_texture"),
        (include_bytes!("data/samples/25_integer_textures.metallib"), "k_int_texture"),
        (include_bytes!("data/samples/26_gather.metallib"), "k_gather"),
        (include_bytes!("data/samples/27_points.metallib"), "fs_point"),
    ];
    for (bytes, name) in samples {
        let lib = openmetal::metallib::Library::parse(bytes).unwrap();
        let f = lib.functions.iter().find(|f| f.name == name).unwrap();
        let module = openmetal::ir::Module::from_bitcode(lib.bitcode(f).unwrap()).unwrap();
        let entries = module.entry_points();
        if let Err(e) = openmetal::translate::translate(&module, &entries[0]) {
            panic!("{name}: {e}");
        }
    }
}
