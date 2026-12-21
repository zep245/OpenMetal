//! Depth comparison and cube maps in a fragment function compiled by Apple's compiler.

use openmetal::cpu::*;
use openmetal::ir::Module;
use openmetal::metallib::Library;
use std::collections::HashMap;

fn floats(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// A cube map from the red values of all six faces, in order.
fn cube(size: u32, reds: &[f32]) -> TextureData {
    let data = floats(&reds.iter().flat_map(|&r| [r, 0.0, 0.0, 0.0]).collect::<Vec<_>>());
    TextureData { format: TexelFormat::Rgba32Float, width: size, height: size, layers: 6, levels: 1, data }
}

/// Run `fs_depth_cube` with a 2x1 shadow map and return the red output.
fn run(sky: TextureData, dir: [f32; 3], u: f32) -> f32 {
    let lib = Library::parse(include_bytes!("data/samples/22_depth_and_cube.metallib")).unwrap();
    let m = Module::from_bitcode(lib.bitcode(&lib.functions[0]).unwrap()).unwrap();
    let e = m.entry_points().remove(0);
    let shadow = TextureData { format: TexelFormat::Depth32Float, width: 2, height: 1, layers: 1, levels: 1, data: floats(&[0.2, 0.8]) };
    let mut bufs = BufferSpace { textures: vec![shadow, sky], texture_slots: HashMap::from([(0, 0), (1, 1)]), ..Default::default() };
    let ctx = ThreadCtx {
        varyings: vec![Val::Vec(dir.map(Val::float).to_vec()), Val::Vec(vec![Val::float(u), Val::float(0.5)])],
        ..Default::default()
    };
    let out = run_quad(&m, &e, &mut bufs, &std::array::from_fn(|_| ctx.clone())).unwrap();
    out[0].as_ref().unwrap().components().unwrap()[0].as_f32().unwrap()
}

#[test]
fn compares_depth_before_filtering() {
    // reference 0.5 against stored 0.2 and 0.8: fail, half, pass
    for (u, lit) in [(0.25, 0.0), (0.5, 0.5), (0.75, 1.0)] {
        assert_eq!(run(cube(1, &[4.0; 6]), [1.0, 0.0, 0.0], u), 4.0 * lit, "u = {u}");
    }
}

#[test]
fn picks_the_cube_face() {
    let dirs = [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]];
    for (face, dir) in dirs.into_iter().enumerate() {
        assert_eq!(run(cube(1, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), dir, 0.75), face as f32 + 1.0);
    }
}

#[test]
fn orients_the_face() {
    // up and towards +z on the +x face is its top left pixel
    let mut reds = [0.0; 24];
    reds[..4].copy_from_slice(&[1.0, 2.0, 3.0, 4.0]);
    assert_eq!(run(cube(2, &reds), [1.0, 0.5, 0.5], 0.75), 1.0);
    assert_eq!(run(cube(2, &reds), [1.0, -0.5, -0.5], 0.75), 4.0);
}
