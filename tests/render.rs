//! A draw call end to end with shaders compiled by Apple's compiler.

use openmetal::runtime::*;

#[test]
fn draws_the_sample_triangle() {
    let device = Device::system_default();
    let library = device.new_library_with_data(include_bytes!("data/samples/01_triangle.metallib")).unwrap();
    let pipeline = device.new_render_pipeline_state(&library.new_function("vs").unwrap(), &library.new_function("fs").unwrap()).unwrap();
    let target = device.new_texture_2d(PixelFormat::Rgba8Unorm, 8, 8).unwrap();

    let cb = device.new_command_queue().new_command_buffer();
    let mut enc = cb.new_render_command_encoder(&target, [0.0, 0.0, 1.0, 1.0]).unwrap();
    enc.set_render_pipeline_state(&pipeline);
    enc.draw_triangles(0, 3).unwrap();
    enc.end_encoding();
    cb.commit();
    assert_eq!(cb.status(), CommandBufferStatus::Completed, "{:?}", cb.error());

    // corners at window (4, 2), (2, 6) and (6, 6): which pixel centres are inside
    let want = ["........", "........", "........", "...##...", "...##...", "..####..", "........", "........"];
    let pixels = target.get_bytes();
    for (y, row) in want.iter().enumerate() {
        for (x, c) in row.chars().enumerate() {
            let expected = if c == '#' { [255, 0, 0, 255] } else { [0, 0, 255, 255] };
            assert_eq!(pixels[(y * 8 + x) * 4..][..4], expected, "pixel ({x}, {y})");
        }
    }
}
