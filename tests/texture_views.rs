//! Textures on buffers, and textures in heaps.

use openmetal::runtime::*;

const COPY: &[u8] = include_bytes!("data/samples/20_texture_read_write.metallib");

fn finish(cb: &CommandBuffer) {
    cb.commit();
    cb.wait_until_completed();
    assert_eq!(cb.status(), CommandBufferStatus::Completed, "{:?}", cb.error());
}

#[test]
fn a_buffer_texture_shares_the_bytes_and_keeps_the_padding() {
    let device = Device::system_default();
    // 2x2 pixels, rows 12 bytes apart, starting at byte 4
    let buffer = device.new_buffer_with_bytes(&(0u8..28).collect::<Vec<_>>(), StorageMode::Shared).unwrap();
    let texture = buffer.new_texture_2d(PixelFormat::Rgba8Unorm, 2, 2, 4, 12).unwrap();
    assert_eq!(texture.get_bytes(), [4, 5, 6, 7, 8, 9, 10, 11, 16, 17, 18, 19, 20, 21, 22, 23]);

    buffer.write_bytes(4, &[99]).unwrap();
    assert_eq!(texture.get_bytes()[0], 99);

    texture.replace(&[1u8; 16]).unwrap();
    let bytes = buffer.read_bytes(0, 28).unwrap();
    assert_eq!(bytes[4..12], [1u8; 8]);
    assert_eq!(bytes[12..16], [12, 13, 14, 15]);
    assert_eq!(bytes[16..24], [1u8; 8]);
    assert_eq!((texture.buffer_offset(), texture.buffer_bytes_per_row()), (4, 12));
}

#[test]
fn a_kernel_reads_and_writes_buffer_textures() {
    let device = Device::system_default();
    let library = device.new_library_with_data(COPY).unwrap();
    let pipeline = device.new_compute_pipeline_state(&library.new_function("k_texture_copy").unwrap()).unwrap();
    let src = device.new_buffer(8, StorageMode::Shared).unwrap();
    let dst = device.new_buffer(8, StorageMode::Shared).unwrap();
    let src_texture = src.new_texture_2d(PixelFormat::Rgba8Unorm, 2, 1, 0, 8).unwrap();
    let dst_texture = dst.new_texture_2d(PixelFormat::Rgba8Unorm, 2, 1, 0, 8).unwrap();
    // written after the textures were made: the command must still see it
    src.write_bytes(0, &[200, 100, 40, 254, 0, 2, 254, 0]).unwrap();

    let cb = device.new_command_queue().new_command_buffer();
    let mut enc = cb.new_compute_command_encoder().unwrap();
    enc.set_compute_pipeline_state(&pipeline);
    enc.set_texture(Some(&src_texture), 0).unwrap();
    enc.set_texture(Some(&dst_texture), 1).unwrap();
    enc.dispatch_threads(Size::d1(2), Size::d1(2)).unwrap();
    enc.end_encoding();
    finish(&cb);
    assert_eq!(dst.read_bytes(0, 8).unwrap(), [20, 50, 100, 127, 127, 1, 0, 0]);
}

#[test]
fn a_blit_sees_the_fill_before_it() {
    let device = Device::system_default();
    let buffer = device.new_buffer(16, StorageMode::Shared).unwrap();
    let view = buffer.new_texture_2d(PixelFormat::Rgba8Unorm, 2, 2, 0, 8).unwrap();
    let copy = device.new_texture_2d(PixelFormat::Rgba8Unorm, 2, 2).unwrap();
    let cb = device.new_command_queue().new_command_buffer();
    let mut enc = cb.new_blit_command_encoder().unwrap();
    enc.fill_buffer(&buffer, 0, 16, 7).unwrap();
    enc.copy_from_texture_to_texture(&view, &copy).unwrap();
    enc.end_encoding();
    finish(&cb);
    assert_eq!(copy.get_bytes(), [7u8; 16]);
}

#[test]
fn bad_buffer_textures_are_refused() {
    let device = Device::system_default();
    let buffer = device.new_buffer(16, StorageMode::Shared).unwrap();
    let make = |f, w, h, o, r| buffer.new_texture_2d(f, w, h, o, r).is_err();
    assert!(make(PixelFormat::Depth32Float, 2, 2, 0, 8));
    assert!(make(PixelFormat::Rgba8Unorm, 0, 2, 0, 8));
    assert!(make(PixelFormat::Rgba8Unorm, 2, 2, 2, 8)); // offset not aligned
    assert!(make(PixelFormat::Rgba8Unorm, 2, 2, 0, 4)); // row too short
    assert!(make(PixelFormat::Rgba8Unorm, 2, 3, 0, 8)); // too tall
}

#[test]
fn heap_textures_take_and_give_back_room() {
    let device = Device::system_default();
    let heap = device.new_heap(512, StorageMode::Private).unwrap();
    let make = || heap.new_texture_2d_array(PixelFormat::Rgba8Unorm, 4, 4, 1, 1).unwrap();
    let a = make().unwrap();
    let b = make().unwrap();
    assert!(make().is_none());
    assert_eq!((a.heap_offset(), b.heap_offset(), heap.used_size()), (0, 256, 512));
    let a2 = a.clone();
    drop(a);
    assert_eq!(heap.used_size(), 512);
    drop(a2);
    assert_eq!(heap.used_size(), 256);
    assert_eq!(make().unwrap().heap_offset(), 0);
}
