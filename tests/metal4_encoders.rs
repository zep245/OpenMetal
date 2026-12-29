//! Metal 4: indirect dispatches and draws, texture copies and the rest of the render state.

use openmetal::runtime::*;

fn run(device: &Device, encode: impl FnOnce(&mut Mtl4CommandBuffer)) {
    let queue = device.new_mtl4_command_queue();
    let mut cb = device.new_mtl4_command_buffer();
    cb.begin(&device.new_command_allocator()).unwrap();
    encode(&mut cb);
    cb.end().unwrap();
    queue.commit(&mut [&mut cb]).unwrap();
    device.wait_until_idle();
}

fn words(device: &Device, words: &[u32]) -> Buffer {
    let b = device.new_buffer(words.len() * 4, StorageMode::Shared).unwrap();
    b.write(words).unwrap();
    b
}

#[test]
fn a_dispatch_reads_its_size_from_an_address() {
    let device = Device::system_default();
    let library = device.new_library_with_data(include_bytes!("data/samples/07_compute.metallib")).unwrap();
    let pipeline = device.new_compute_pipeline_state(&library.new_function("k_add").unwrap()).unwrap();
    let a = device.new_buffer(16, StorageMode::Shared).unwrap();
    a.write(&[1.0f32, 2.0, 3.0, 4.0]).unwrap();
    let out = device.new_buffer(16, StorageMode::Shared).unwrap();
    let table = device.new_argument_table(&ArgumentTableDescriptor { max_buffer_bind_count: 3, ..Default::default() }).unwrap();
    for (index, buffer) in [&a, &a, &out].into_iter().enumerate() {
        table.set_address(buffer.gpu_address(), index as u32).unwrap();
    }
    let arguments = words(&device, &[0, 2, 1, 1]);
    run(&device, |cb| {
        let mut e = cb.compute_command_encoder().unwrap();
        e.set_compute_pipeline_state(&pipeline);
        e.set_argument_table(&table);
        assert!(e.dispatch_threadgroups_indirect(arguments.gpu_address() + 8, Size::d1(1)).is_err());
        e.dispatch_threadgroups_indirect(arguments.gpu_address() + 4, Size::d1(1)).unwrap();
    });
    assert_eq!(out.read::<f32>().unwrap(), [2.0, 4.0, 0.0, 0.0]);
}

#[test]
fn texture_copies_go_from_buffer_to_buffer() {
    let device = Device::system_default();
    let bytes: Vec<u8> = (0..16).collect();
    let src = device.new_buffer_with_bytes(&bytes, StorageMode::Shared).unwrap();
    let dst = device.new_buffer(16, StorageMode::Shared).unwrap();
    let first = device.new_texture_2d(PixelFormat::Rgba8Unorm, 2, 2).unwrap();
    let second = device.new_texture_2d(PixelFormat::Rgba8Unorm, 2, 2).unwrap();
    run(&device, |cb| {
        let mut e = cb.compute_command_encoder().unwrap();
        e.copy_from_buffer_to_texture(&src, 0, 8, (2, 2), &first, 0, 0, (0, 0)).unwrap();
        e.copy_from_texture_to_texture(&first, &second).unwrap();
        e.copy_from_texture_to_buffer(&second, 0, 0, (0, 0), (2, 2), &dst, 0, 8).unwrap();
        assert!(e.copy_from_texture(&first, 0, 0, (1, 1), (2, 2), &second, 0, 0, (0, 0)).is_err());
    });
    assert_eq!(dst.read_bytes(0, 16).unwrap(), bytes);
}

#[test]
fn indirect_and_base_vertex_draws_and_occlusion_queries() {
    let device = Device::system_default();
    let library = device.new_library_with_data(include_bytes!("data/samples/01_triangle.metallib")).unwrap();
    let pipeline = device.new_render_pipeline_state(&library.new_function("vs").unwrap(), &library.new_function("fs").unwrap()).unwrap();
    let results = device.new_buffer(8, StorageMode::Shared).unwrap();
    let indices = words(&device, &[0, 1, 2]);
    let plain = words(&device, &[3, 1, 0, 0]);
    let indexed = words(&device, &[3, 1, 0, 0, 0]);
    let target = device.new_texture_2d(PixelFormat::Rgba8Unorm, 8, 8).unwrap();
    let mut pass = RenderPassDescriptor { visibility_result_buffer: Some(results.clone()), ..Default::default() };
    pass.set_color_attachment(0, &target, Some([0.0; 4]));
    run(&device, |cb| {
        let mut e = cb.render_command_encoder(&pass).unwrap();
        e.set_render_pipeline_state(&pipeline);
        e.set_visibility_result_mode(VisibilityResultMode::Counting, 0).unwrap();
        let t = PrimitiveType::Triangle;
        e.draw_primitives_indirect(t, plain.gpu_address()).unwrap();
        e.draw_indexed_primitives_indirect(t, IndexType::UInt32, indices.gpu_address(), 12, indexed.gpu_address()).unwrap();
        e.draw_indexed_primitives_base(t, 3, IndexType::UInt32, indices.gpu_address(), 12, 1, 0, 0).unwrap();
        e.draw_primitives_base_instance(t, 0, 3, 1, 0).unwrap();
        assert!(e.draw_indexed_primitives_indirect(t, IndexType::UInt32, indices.gpu_address(), 16, indexed.gpu_address()).is_err());
    });
    // the same triangle four times: the count is four times that of one draw
    let count = u64::from_le_bytes(results.read_bytes(0, 8).unwrap().try_into().unwrap());
    let red = target.get_bytes().chunks(4).filter(|p| p[0] == 255).count() as u64;
    assert!(red > 0);
    assert_eq!(count, 4 * red);
}
