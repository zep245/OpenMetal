//! Texture reads and writes from a compute kernel compiled by Apple's compiler.

use openmetal::runtime::*;

const COPY: &[u8] = include_bytes!("data/samples/20_texture_read_write.metallib");

fn run(format: PixelFormat, pixels: &[u8]) -> Vec<u8> {
    let device = Device::system_default();
    let library = device.new_library_with_data(COPY).unwrap();
    let pipeline = device.new_compute_pipeline_state(&library.new_function("k_texture_copy").unwrap()).unwrap();
    let src = device.new_texture_2d(format, 2, 1).unwrap();
    let dst = device.new_texture_2d(format, 2, 1).unwrap();
    src.replace(pixels).unwrap();

    let cb = device.new_command_queue().new_command_buffer();
    let mut enc = cb.new_compute_command_encoder().unwrap();
    enc.set_compute_pipeline_state(&pipeline);
    enc.set_texture(Some(&src), 0).unwrap();
    enc.set_texture(Some(&dst), 1).unwrap();
    // one thread more than the texture is wide: the shader's bounds check must skip it
    enc.dispatch_threads(Size::d1(3), Size::d1(3)).unwrap();
    enc.end_encoding();
    cb.commit();
    cb.device().wait_until_idle();
    assert_eq!(cb.status(), CommandBufferStatus::Completed, "{:?}", cb.error());
    dst.get_bytes()
}

#[test]
fn swaps_red_and_blue_and_halves_rgba8() {
    let out = run(PixelFormat::Rgba8Unorm, &[200, 100, 40, 254, 0, 2, 254, 0]);
    assert_eq!(out, vec![20, 50, 100, 127, 127, 1, 0, 0]);
}

#[test]
fn swaps_red_and_blue_and_halves_float() {
    let bytes = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let out = run(PixelFormat::Rgba32Float, &bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]));
    assert_eq!(out, bytes(&[1.5, 1.0, 0.5, 2.0, 3.5, 3.0, 2.5, 4.0]));
}
