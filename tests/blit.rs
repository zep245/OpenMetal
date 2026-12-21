//! The blit command encoder: buffer copy and fill.

use openmetal::runtime::*;

fn setup() -> (Device, CommandQueue) {
    let device = Device::system_default();
    let queue = device.new_command_queue();
    (device, queue)
}

#[test]
fn copies_between_buffers_with_offsets() {
    let (device, queue) = setup();
    let src = device.new_buffer_with_bytes(&[1, 2, 3, 4, 5, 6, 7, 8], StorageMode::Shared).unwrap();
    let dst = device.new_buffer(8, StorageMode::Shared).unwrap();
    let cb = queue.new_command_buffer();
    let mut enc = cb.new_blit_command_encoder().unwrap();
    enc.copy_from_buffer(&src, 2, &dst, 4, 4).unwrap();
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    assert_eq!(cb.status(), CommandBufferStatus::Completed);
    assert_eq!(dst.read_bytes(0, 8).unwrap(), vec![0, 0, 0, 0, 3, 4, 5, 6]);
}

#[test]
fn fills_a_range() {
    let (device, queue) = setup();
    let buf = device.new_buffer_with_bytes(&[9; 8], StorageMode::Shared).unwrap();
    let cb = queue.new_command_buffer();
    let mut enc = cb.new_blit_command_encoder().unwrap();
    enc.fill_buffer(&buf, 2, 4, 0xAB).unwrap();
    enc.end_encoding();
    cb.commit();
    assert_eq!(buf.read_bytes(0, 8).unwrap(), vec![9, 9, 0xAB, 0xAB, 0xAB, 0xAB, 9, 9]);
}

#[test]
fn commands_run_in_encoding_order() {
    let (device, queue) = setup();
    let a = device.new_buffer(4, StorageMode::Shared).unwrap();
    let b = device.new_buffer(4, StorageMode::Shared).unwrap();
    let cb = queue.new_command_buffer();
    let mut enc = cb.new_blit_command_encoder().unwrap();
    enc.fill_buffer(&a, 0, 4, 7).unwrap();
    enc.copy_from_buffer(&a, 0, &b, 0, 4).unwrap();
    enc.fill_buffer(&a, 0, 4, 1).unwrap();
    enc.end_encoding();
    cb.commit();
    assert_eq!(b.read_bytes(0, 4).unwrap(), vec![7; 4]);
    assert_eq!(a.read_bytes(0, 4).unwrap(), vec![1; 4]);
}

#[test]
fn rejects_bad_ranges() {
    let (device, queue) = setup();
    let a = device.new_buffer(8, StorageMode::Shared).unwrap();
    let b = device.new_buffer(4, StorageMode::Shared).unwrap();
    let cb = queue.new_command_buffer();
    let mut enc = cb.new_blit_command_encoder().unwrap();
    assert!(enc.copy_from_buffer(&a, 0, &b, 0, 8).is_err());
    assert!(enc.copy_from_buffer(&a, 6, &b, 0, 4).is_err());
    assert!(enc.copy_from_buffer(&a, usize::MAX, &b, 0, 2).is_err());
    assert!(enc.copy_from_buffer(&a, 0, &a, 4, 6).is_err()); // overlap
    assert!(enc.fill_buffer(&b, 2, 4, 0).is_err());
    enc.end_encoding();
}

#[test]
fn only_one_encoder_at_a_time() {
    let (_device, queue) = setup();
    let cb = queue.new_command_buffer();
    let enc = cb.new_blit_command_encoder().unwrap();
    assert!(cb.new_blit_command_encoder().is_err());
    assert!(cb.new_compute_command_encoder().is_err());
    enc.end_encoding();
    assert!(cb.new_compute_command_encoder().is_ok());
}

#[test]
fn blit_then_compute_in_one_command_buffer() {
    const ADD: &[u8] = include_bytes!("data/samples/07_compute.metallib");
    let (device, queue) = setup();
    let lib = device.new_library_with_data(ADD).unwrap();
    let pipeline = device.new_compute_pipeline_state(&lib.new_function("k_add").unwrap()).unwrap();
    let a = device.new_buffer(16, StorageMode::Shared).unwrap();
    let b = device.new_buffer(16, StorageMode::Shared).unwrap();
    let out = device.new_buffer(16, StorageMode::Shared).unwrap();
    let staging = device.new_buffer_with_bytes(
        &[1.0f32, 2.0, 3.0, 4.0].iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<_>>(),
        StorageMode::Shared,
    ).unwrap();
    b.write(&[10.0f32, 20.0, 30.0, 40.0]).unwrap();

    let cb = queue.new_command_buffer();
    let mut blit = cb.new_blit_command_encoder().unwrap();
    blit.copy_from_buffer(&staging, 0, &a, 0, 16).unwrap();
    blit.end_encoding();
    let mut enc = cb.new_compute_command_encoder().unwrap();
    enc.set_compute_pipeline_state(&pipeline);
    enc.set_buffer(Some(&a), 0, 0).unwrap();
    enc.set_buffer(Some(&b), 0, 1).unwrap();
    enc.set_buffer(Some(&out), 0, 2).unwrap();
    enc.dispatch_threads(Size::d1(4), Size::d1(4)).unwrap();
    enc.end_encoding();
    cb.commit();
    assert_eq!(out.read::<f32>().unwrap(), vec![11.0, 22.0, 33.0, 44.0]);
}
