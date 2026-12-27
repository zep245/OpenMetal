//! Tests of the features found in samples 24 to 29.

use openmetal::runtime::*;

fn pipeline(device: &Device, metallib: &[u8], name: &str) -> ComputePipelineState {
    let library = device.new_library_with_data(metallib).unwrap();
    device.new_compute_pipeline_state(&library.new_function(name).unwrap()).unwrap()
}

fn finish(cb: &CommandBuffer) {
    cb.commit();
    cb.wait_until_completed();
    assert_eq!(cb.status(), CommandBufferStatus::Completed, "{:?}", cb.error());
}

fn words(values: [u32; 4]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn integer_simd_min_and_max_know_the_sign() {
    let device = Device::system_default();
    let p = pipeline(&device, include_bytes!("data/samples/28_quad_and_minmax.metallib"), "k_simd_minmax");
    let a = device.new_buffer_with_bytes(&words([-5i32 as u32, 1, 2, 3]), StorageMode::Shared).unwrap();
    let b = device.new_buffer_with_bytes(&words([u32::MAX - 10, 1, 2, 3]), StorageMode::Shared).unwrap();
    let cb = device.new_command_queue().new_command_buffer();
    let mut enc = cb.new_compute_command_encoder().unwrap();
    enc.set_compute_pipeline_state(&p);
    enc.set_buffer(Some(&a), 0, 0).unwrap();
    enc.set_buffer(Some(&b), 0, 1).unwrap();
    enc.dispatch_threads(Size::d1(4), Size::d1(4)).unwrap();
    enc.end_encoding();
    finish(&cb);
    assert_eq!(a.read::<i32>().unwrap(), [-2; 4]);
    assert_eq!(b.read::<u32>().unwrap(), [u32::MAX - 9; 4]);
}

#[test]
fn quad_functions_stay_in_their_quad() {
    let device = Device::system_default();
    let p = pipeline(&device, include_bytes!("data/samples/28_quad_and_minmax.metallib"), "k_quad");
    let input: Vec<u8> = (1..=8).flat_map(|v| (v as f32).to_le_bytes()).collect();
    let a = device.new_buffer_with_bytes(&input, StorageMode::Shared).unwrap();
    let cb = device.new_command_queue().new_command_buffer();
    let mut enc = cb.new_compute_command_encoder().unwrap();
    enc.set_compute_pipeline_state(&p);
    enc.set_buffer(Some(&a), 0, 0).unwrap();
    enc.dispatch_threads(Size::d1(8), Size::d1(8)).unwrap();
    enc.end_encoding();
    finish(&cb);
    // sum + min + max + lane 1 + mirrored lane + running sum
    let want: Vec<f32> = (0..8)
        .map(|i| {
            let first = if i < 4 { 1.0 } else { 5.0 };
            let q = (i % 4) as f32;
            let sum = 4.0 * first + 6.0;
            let prefix: f32 = (0..=i % 4).map(|k| first + k as f32).sum();
            sum + first + (first + 3.0) + (first + 1.0) + (first + 3.0 - q) + prefix
        })
        .collect();
    assert_eq!(a.read::<f32>().unwrap(), want);
}

#[test]
fn integer_textures_are_read_and_written_as_integers() {
    let device = Device::system_default();
    let p = pipeline(&device, include_bytes!("data/samples/25_integer_textures.metallib"), "k_uint_texture");
    let src = device.new_texture_2d(PixelFormat::Rgba8Uint, 1, 1).unwrap();
    let dst = device.new_texture_2d(PixelFormat::Rgba8Uint, 1, 1).unwrap();
    src.replace(&[10, 20, 30, 254]).unwrap();
    let cb = device.new_command_queue().new_command_buffer();
    let mut enc = cb.new_compute_command_encoder().unwrap();
    enc.set_compute_pipeline_state(&p);
    enc.set_texture(Some(&src), 0).unwrap();
    enc.set_texture(Some(&dst), 1).unwrap();
    enc.dispatch_threads(Size::d1(1), Size::d1(1)).unwrap();
    enc.end_encoding();
    finish(&cb);
    // the last channel stops at 255
    assert_eq!(dst.get_bytes(), [11, 22, 33, 255]);
}

#[test]
fn gather_returns_four_texels() {
    let device = Device::system_default();
    let p = pipeline(&device, include_bytes!("data/samples/26_gather.metallib"), "k_gather");
    let colour = device.new_texture_2d(PixelFormat::Rgba32Float, 2, 2).unwrap();
    // red is 1..4 and green 10..40, row by row
    let pixels: Vec<u8> = (1..=4).flat_map(|i| [i as f32, 10.0 * i as f32, 0.0, 1.0]).flat_map(f32::to_le_bytes).collect();
    colour.replace(&pixels).unwrap();
    let depth = device.new_texture_2d(PixelFormat::Depth32Float, 2, 2).unwrap();
    let values: Vec<u8> = [0.1f32, 0.9, 0.2, 0.8].iter().flat_map(|v| v.to_le_bytes()).collect();
    depth.replace(&values).unwrap();
    let out = device.new_buffer(64, StorageMode::Shared).unwrap();
    let sampler = device.new_sampler_state(&SamplerDescriptor::default());
    let uv: Vec<u8> = [0.5f32, 0.5].iter().flat_map(|v| v.to_le_bytes()).collect();
    let cb = device.new_command_queue().new_command_buffer();
    let mut enc = cb.new_compute_command_encoder().unwrap();
    enc.set_compute_pipeline_state(&p);
    enc.set_texture(Some(&colour), 0).unwrap();
    enc.set_texture(Some(&depth), 1).unwrap();
    enc.set_sampler_state(Some(&sampler), 0).unwrap();
    enc.set_buffer(Some(&out), 0, 0).unwrap();
    enc.set_bytes(&uv, 1).unwrap();
    enc.dispatch_threads(Size::d1(1), Size::d1(1)).unwrap();
    enc.end_encoding();
    finish(&cb);
    let got = out.read::<f32>().unwrap();
    assert_eq!(got[0..4], [3.0, 4.0, 2.0, 1.0]);
    // offset (1, 0) with the default clamp-to-edge, green channel
    assert_eq!(got[4..8], [40.0, 40.0, 20.0, 20.0]);
    assert_eq!(got[8..12], [0.2, 0.8, 0.9, 0.1]);
    assert_eq!(got[12..16], [0.0, 1.0, 1.0, 0.0]);
}

#[test]
fn float_atomics_add_and_exchange() {
    let device = Device::system_default();
    let p = pipeline(&device, include_bytes!("data/samples/29_float_atomics.metallib"), "k_float_atomics");
    let input: Vec<u8> = [10.0f32, 10.0, 7.0, 0.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    let d = device.new_buffer_with_bytes(&input, StorageMode::Shared).unwrap();
    let out = device.new_buffer(8, StorageMode::Shared).unwrap();
    let cb = device.new_command_queue().new_command_buffer();
    let mut enc = cb.new_compute_command_encoder().unwrap();
    enc.set_compute_pipeline_state(&p);
    enc.set_buffer(Some(&d), 0, 0).unwrap();
    enc.set_buffer(Some(&out), 0, 1).unwrap();
    enc.dispatch_threads(Size::d1(2), Size::d1(2)).unwrap();
    enc.end_encoding();
    finish(&cb);
    assert_eq!(d.read::<f32>().unwrap(), [13.0, 9.0, 1.0, 2.0]);
    assert_eq!(out.read::<f32>().unwrap(), [9.0, 2.0]);
}

fn pixel(bytes: &[u8], width: usize, x: usize, y: usize) -> [f32; 4] {
    std::array::from_fn(|i| f32::from_le_bytes(bytes[(y * width + x) * 16 + i * 4..][..4].try_into().unwrap()))
}

#[test]
fn a_textured_quad_uses_the_bound_sampler() {
    let device = Device::system_default();
    let library = device.new_library_with_data(include_bytes!("data/samples/24_textured_quad.metallib")).unwrap();
    let pipeline = device.new_render_pipeline_state(&library.new_function("vs_quad").unwrap(), &library.new_function("fs_quad").unwrap()).unwrap();
    let source = device.new_texture_2d(PixelFormat::Rgba32Float, 2, 2).unwrap();
    let pixels: Vec<u8> = (1..=4).flat_map(|i| [i as f32, 0.0, 0.0, 1.0]).flat_map(f32::to_le_bytes).collect();
    source.replace(&pixels).unwrap();
    let target = device.new_texture_2d(PixelFormat::Rgba32Float, 2, 2).unwrap();
    let sampler = device.new_sampler_state(&SamplerDescriptor::default());
    let cb = device.new_command_queue().new_command_buffer();
    let mut enc = cb.new_render_command_encoder(&target, [0.0; 4]).unwrap();
    enc.set_render_pipeline_state(&pipeline);
    enc.set_fragment_texture(&source, 0).unwrap();
    enc.set_fragment_sampler_state(&sampler, 0).unwrap();
    enc.draw_primitives(PrimitiveType::TriangleStrip, 0, 4).unwrap();
    enc.end_encoding();
    finish(&cb);
    // texture coordinate v grows upwards on the screen here, so the rows swap
    let got = target.get_bytes();
    let red = [(0, 0), (1, 0), (0, 1), (1, 1)].map(|(x, y)| pixel(&got, 2, x, y)[0]);
    assert_eq!(red, [3.0, 4.0, 1.0, 2.0]);
}

#[test]
fn a_point_covers_a_square_and_has_coordinates() {
    let device = Device::system_default();
    let library = device.new_library_with_data(include_bytes!("data/samples/27_points.metallib")).unwrap();
    let pipeline = device.new_render_pipeline_state(&library.new_function("vs_point").unwrap(), &library.new_function("fs_point").unwrap()).unwrap();
    let target = device.new_texture_2d(PixelFormat::Rgba32Float, 8, 8).unwrap();
    // one point in the middle
    let position = device.new_buffer(8, StorageMode::Shared).unwrap();
    let cb = device.new_command_queue().new_command_buffer();
    let mut enc = cb.new_render_command_encoder(&target, [0.0; 4]).unwrap();
    enc.set_render_pipeline_state(&pipeline);
    enc.set_vertex_buffer(&position, 0, 0).unwrap();
    enc.draw_primitives(PrimitiveType::Point, 0, 1).unwrap();
    enc.end_encoding();
    finish(&cb);
    let got = target.get_bytes();
    for y in 0..8 {
        for x in 0..8 {
            let inside = (2..6).contains(&x) && (2..6).contains(&y);
            let want = if inside { [(x as f32 - 1.5) / 4.0, (y as f32 - 1.5) / 4.0, 0.0, 1.0] } else { [0.0; 4] };
            assert_eq!(pixel(&got, 8, x, y), want, "pixel ({x}, {y})");
        }
    }
}
