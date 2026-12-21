//! Render targets, depth output and `discard_fragment` in Apple-compiled code.

use openmetal::cpu::*;
use openmetal::ir::{EntryPoint, Module};
use openmetal::metallib::Library;

fn load() -> (Module, EntryPoint) {
    let lib = Library::parse(include_bytes!("data/samples/23_render_outputs.metallib")).unwrap();
    let m = Module::from_bitcode(lib.bitcode(&lib.functions[0]).unwrap()).unwrap();
    let e = m.entry_points().remove(0);
    (m, e)
}

fn pixel(alpha: f32, front_facing: bool) -> ThreadCtx {
    ThreadCtx {
        frag_coord: [0.5, 0.5, 0.5, 1.0],
        varyings: vec![Val::float4([0.25, 0.5, 0.75, alpha])],
        front_facing,
        primitive_id: 7,
        ..Default::default()
    }
}

#[test]
fn writes_two_targets_and_depth() {
    let (m, e) = load();
    for (front, color0) in [(true, [0.25, 0.5, 0.75, 1.0]), (false, [0.75, 0.5, 0.25, 1.0])] {
        let value = run_function(&m, &e, &mut BufferSpace::default(), &pixel(1.0, front)).unwrap().unwrap();
        let out = fragment_outputs(&e, value).unwrap();
        assert_eq!(out.colors[&0], Val::float4(color0));
        assert_eq!(out.colors[&1], Val::float4([7.0, 0.0, 0.0, 1.0]));
        assert_eq!(out.depth, Some(0.25));
    }
}

#[test]
fn discards_transparent_pixels_only() {
    let (m, e) = load();
    let mut bufs = BufferSpace::default();
    assert_eq!(run_function(&m, &e, &mut bufs, &pixel(0.0, true)).unwrap(), None);
    let quad = [1.0, 0.0, 0.0, 1.0].map(|a| pixel(a, true));
    let out = run_quad(&m, &e, &mut bufs, &quad).unwrap();
    assert_eq!(out.iter().map(Option::is_some).collect::<Vec<_>>(), [true, false, false, true]);
}
