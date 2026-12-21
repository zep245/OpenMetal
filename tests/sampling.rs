//! Texture sampling in a fragment function compiled by Apple's compiler.

use openmetal::cpu::*;
use openmetal::ir::Module;
use openmetal::metallib::Library;
use std::collections::HashMap;

/// An RGBA32Float image list; only the red channel is set.
fn texture(width: u32, height: u32, layers: u32, levels: u32, reds: &[f32]) -> TextureData {
    let data = reds.iter().flat_map(|&r| [r, 0.0, 0.0, 0.0]).flat_map(f32::to_le_bytes).collect();
    TextureData { format: TexelFormat::Rgba32Float, width, height, layers, levels, data }
}

/// Run `fs_sample_variants` on a quad and return the red output of each pixel.
fn run(tex: TextureData, layers: TextureData, uvs: [[f32; 2]; 4]) -> Vec<f32> {
    let lib = Library::parse(include_bytes!("data/samples/21_texture_sample_variants.metallib")).unwrap();
    let m = Module::from_bitcode(lib.bitcode(&lib.functions[0]).unwrap()).unwrap();
    let e = m.entry_points().remove(0);
    let mut bufs = BufferSpace { textures: vec![tex, layers], texture_slots: HashMap::from([(0, 0), (1, 1)]), ..Default::default() };
    let ctxs = uvs.map(|uv| ThreadCtx { varyings: vec![Val::Vec(vec![Val::float(uv[0]), Val::float(uv[1])])], ..Default::default() });
    let out = run_quad(&m, &e, &mut bufs, &ctxs).unwrap();
    // the result is the shader's `float4`
    out.into_iter().map(|v| v.unwrap().components().unwrap()[0].as_f32().unwrap()).collect()
}

#[test]
fn picks_mip_levels_and_array_layers() {
    // every level and layer has one colour, so only the choice of image matters
    let mut reds = vec![1.0; 16];
    reds.extend([10.0; 4]);
    reds.push(100.0);
    // the coordinate moves half the texture per pixel: 2 texels, so level 1
    let out = run(texture(4, 4, 1, 3, &reds), texture(1, 1, 2, 1, &[0.0, 1000.0]), [[0.0, 0.0], [0.5, 0.0], [0.0, 0.5], [0.5, 0.5]]);
    // implicit 10 + level(2) 100 + nearest without mips 1 + gradient 10 + layer 1
    assert_eq!(out, vec![1121.0; 4]);
}

#[test]
fn filters_and_wraps() {
    for (u, want) in [(0.25, 0.0), (0.5, 2.5), (0.75, 4.0), (0.0, 1.5)] {
        let out = run(texture(2, 1, 1, 1, &[0.0, 1.0]), texture(1, 1, 2, 1, &[0.0, 0.0]), [[u, 0.5]; 4]);
        assert_eq!(out, vec![want; 4], "u = {u}");
    }
}
