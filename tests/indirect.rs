//! Indirect command buffers, stencil resolve and the integer pixel formats.

use openmetal::runtime::*;

const RED: [u8; 4] = [255, 0, 0, 255];

fn finish(cb: &CommandBuffer) {
    cb.commit();
    cb.wait_until_completed();
    assert_eq!(cb.status(), CommandBufferStatus::Completed, "{:?}", cb.error());
}

fn floats(device: &Device, values: &[f32]) -> Buffer {
    let b = device.new_buffer(values.len() * 4, StorageMode::Shared).unwrap();
    b.write(values).unwrap();
    b
}

fn add_pipeline(device: &Device) -> ComputePipelineState {
    let library = device.new_library_with_data(include_bytes!("data/samples/07_compute.metallib")).unwrap();
    device.new_compute_pipeline_state(&library.new_function("k_add").unwrap()).unwrap()
}

fn dispatch_buffer(device: &Device, inherit: bool, count: usize) -> IndirectCommandBuffer {
    let descriptor = IndirectCommandBufferDescriptor {
        command_types: IndirectCommandTypes { concurrent_dispatch: true, ..Default::default() },
        inherit_pipeline_state: inherit,
        inherit_buffers: inherit,
        max_kernel_buffer_bind_count: 3,
        ..Default::default()
    };
    device.new_indirect_command_buffer(&descriptor, count).unwrap()
}

/// out = a + b, then out2 = out + b, as two indirect commands.
fn chain(device: &Device) -> (IndirectCommandBuffer, Buffer) {
    let pipeline = add_pipeline(device);
    let a = floats(device, &[1.0, 2.0]);
    let b = floats(device, &[10.0, 20.0]);
    let mid = floats(device, &[0.0; 2]);
    let out = floats(device, &[0.0; 2]);
    let icb = dispatch_buffer(device, false, 3);
    for (index, (from, to)) in [(&a, &mid), (&mid, &out)].into_iter().enumerate() {
        let mut c = icb.indirect_compute_command(index).unwrap();
        c.set_compute_pipeline_state(&pipeline).unwrap();
        c.set_kernel_buffer(from, 0, 0).unwrap();
        c.set_kernel_buffer(&b, 0, 1).unwrap();
        c.set_kernel_buffer(to, 0, 2).unwrap();
        c.concurrent_dispatch_threads(Size::d1(2), Size::d1(2)).unwrap();
    }
    (icb, out)
}

fn execute(device: &Device, encode: impl FnOnce(&mut ComputeCommandEncoder)) -> CommandBuffer {
    let cb = device.new_command_queue().new_command_buffer();
    let mut enc = cb.new_compute_command_encoder().unwrap();
    encode(&mut enc);
    enc.end_encoding();
    cb
}

#[test]
fn indirect_dispatches_run_in_order_and_empty_commands_do_nothing() {
    let device = Device::system_default();
    let (icb, out) = chain(&device);
    finish(&execute(&device, |e| e.execute_commands_in_buffer(&icb, 0..3).unwrap()));
    assert_eq!(out.read::<f32>().unwrap(), [21.0, 42.0]);
}

#[test]
fn the_execution_range_can_come_from_a_buffer() {
    let device = Device::system_default();
    let (icb, out) = chain(&device);
    let range = device.new_buffer(8, StorageMode::Shared).unwrap();
    let cb = execute(&device, |e| e.execute_commands_in_buffer_indirect(&icb, &range, 0).unwrap());
    // written after encoding: read when the command runs
    range.write(&[0u32, 2]).unwrap();
    finish(&cb);
    assert_eq!(out.read::<f32>().unwrap(), [21.0, 42.0]);

    range.write(&[2u32, 2]).unwrap();
    let cb = execute(&device, |e| e.execute_commands_in_buffer_indirect(&icb, &range, 0).unwrap());
    cb.commit();
    cb.device().wait_until_idle();
    assert_eq!(cb.status(), CommandBufferStatus::Error);
}

#[test]
fn a_blit_can_copy_and_reset_commands() {
    let device = Device::system_default();
    let (icb, out) = chain(&device);
    let copy = dispatch_buffer(&device, false, 3);
    let cb = device.new_command_queue().new_command_buffer();
    let mut blit = cb.new_blit_command_encoder().unwrap();
    blit.copy_indirect_command_buffer(&icb, 0..2, &copy, 1).unwrap();
    blit.reset_commands_in_buffer(&icb, 0..3).unwrap();
    assert!(blit.copy_indirect_command_buffer(&icb, 0..3, &copy, 1).is_err());
    blit.end_encoding();
    finish(&cb);
    finish(&execute(&device, |e| e.execute_commands_in_buffer(&icb, 0..3).unwrap()));
    assert_eq!(out.read::<f32>().unwrap(), [0.0, 0.0]);
    finish(&execute(&device, |e| e.execute_commands_in_buffer(&copy, 0..3).unwrap()));
    assert_eq!(out.read::<f32>().unwrap(), [21.0, 42.0]);
}

#[test]
fn inherited_state_comes_from_the_encoder() {
    let device = Device::system_default();
    let pipeline = add_pipeline(&device);
    let a = floats(&device, &[1.0]);
    let out = floats(&device, &[0.0]);
    let icb = dispatch_buffer(&device, true, 1);
    let mut command = icb.indirect_compute_command(0).unwrap();
    assert!(command.set_compute_pipeline_state(&pipeline).is_err());
    assert!(command.set_kernel_buffer(&a, 0, 0).is_err());
    command.concurrent_dispatch_threadgroups(Size::d1(1), Size::d1(1)).unwrap();
    finish(&execute(&device, |e| {
        e.set_compute_pipeline_state(&pipeline);
        e.set_buffer(Some(&a), 0, 0).unwrap();
        e.set_buffer(Some(&a), 0, 1).unwrap();
        e.set_buffer(Some(&out), 0, 2).unwrap();
        e.execute_commands_in_buffer(&icb, 0..1).unwrap();
    }));
    assert_eq!(out.read::<f32>().unwrap(), [2.0]);
}

#[test]
fn wrong_uses_of_indirect_command_buffers_are_refused() {
    let device = Device::system_default();
    assert!(device.new_indirect_command_buffer(&IndirectCommandBufferDescriptor::default(), 1).is_err());
    let icb = dispatch_buffer(&device, false, 2);
    assert!(icb.indirect_render_command(0).is_err());
    assert!(icb.indirect_compute_command(2).is_err());
    assert!(icb.reset(1..3).is_err());
    let a = floats(&device, &[1.0]);
    assert!(icb.indirect_compute_command(0).unwrap().set_kernel_buffer(&a, 0, 3).is_err());
    let cb = execute(&device, |e| assert!(e.execute_commands_in_buffer(&icb, 0..3).is_err()));
    finish(&cb);
}

#[test]
fn indirect_draws_give_the_same_picture_as_direct_ones() {
    let device = Device::system_default();
    let library = device.new_library_with_data(include_bytes!("data/samples/01_triangle.metallib")).unwrap();
    let pipeline = device.new_render_pipeline_state(&library.new_function("vs").unwrap(), &library.new_function("fs").unwrap()).unwrap();
    let descriptor = IndirectCommandBufferDescriptor {
        command_types: IndirectCommandTypes { draw: true, draw_indexed: true, ..Default::default() },
        ..Default::default()
    };
    let icb = device.new_indirect_command_buffer(&descriptor, 2).unwrap();
    let indices = device.new_buffer(8, StorageMode::Shared).unwrap();
    indices.write(&[0u16, 1, 2, 0]).unwrap();

    let draw = |index: Option<usize>| {
        let target = device.new_texture_2d(PixelFormat::Rgba8Unorm, 8, 8).unwrap();
        let cb = device.new_command_queue().new_command_buffer();
        let mut enc = cb.new_render_command_encoder(&target, [0.0, 0.0, 1.0, 1.0]).unwrap();
        match index {
            Some(i) => enc.execute_commands_in_buffer(&icb, i..i + 1).unwrap(),
            None => {
                enc.set_render_pipeline_state(&pipeline);
                enc.draw_triangles(0, 3).unwrap();
            }
        }
        enc.end_encoding();
        finish(&cb);
        target.get_bytes()
    };
    let mut plain = icb.indirect_render_command(0).unwrap();
    plain.set_render_pipeline_state(&pipeline).unwrap();
    plain.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0).unwrap();
    let mut indexed = icb.indirect_render_command(1).unwrap();
    indexed.set_render_pipeline_state(&pipeline).unwrap();
    indexed.draw_indexed_primitives(PrimitiveType::Triangle, 3, IndexType::UInt16, &indices, 0, 1, 0, 0).unwrap();

    let want = draw(None);
    assert!(want.chunks(4).any(|p| p == RED));
    assert_eq!(draw(Some(0)), want);
    assert_eq!(draw(Some(1)), want);
}

#[test]
fn the_stencil_of_a_multisample_pass_can_be_resolved() {
    let device = Device::system_default();
    let stencil = device.new_texture_2d_multisample(PixelFormat::Stencil8, 4, 4, 4).unwrap();
    let resolved = device.new_texture_2d(PixelFormat::Stencil8, 4, 4).unwrap();
    let mut pass = RenderPassDescriptor::default();
    pass.set_stencil_attachment(&stencil, Some(7));
    pass.stencil_resolve = Some(resolved.clone());
    let cb = device.new_command_queue().new_command_buffer();
    cb.new_render_command_encoder_with_descriptor(&pass).unwrap().end_encoding();
    finish(&cb);
    assert_eq!(resolved.get_bytes(), [7; 16]);
}

#[test]
fn narrow_integer_formats_clamp_and_fill_missing_channels() {
    let device = Device::system_default();
    let library = device.new_library_with_data(include_bytes!("data/samples/25_integer_textures.metallib")).unwrap();
    let uint = device.new_compute_pipeline_state(&library.new_function("k_uint_texture").unwrap()).unwrap();
    let int = device.new_compute_pipeline_state(&library.new_function("k_int_texture").unwrap()).unwrap();
    let run = |pipeline: &ComputePipelineState, format: PixelFormat, pixel: &[u8]| {
        let src = device.new_texture_2d(format, 1, 1).unwrap();
        let dst = device.new_texture_2d(format, 1, 1).unwrap();
        src.replace(pixel).unwrap();
        finish(&execute(&device, |e| {
            e.set_compute_pipeline_state(pipeline);
            e.set_texture(Some(&src), 0).unwrap();
            e.set_texture(Some(&dst), 1).unwrap();
            e.dispatch_threads(Size::d1(1), Size::d1(1)).unwrap();
        }));
        dst.get_bytes()
    };
    // the kernel adds (1, 2, 3, 4)
    assert_eq!(run(&uint, PixelFormat::R8Uint, &[255]), [255]);
    assert_eq!(run(&uint, PixelFormat::Rg8Uint, &[10, 20]), [11, 22]);
    assert_eq!(run(&uint, PixelFormat::R16Uint, &300u16.to_le_bytes()), 301u16.to_le_bytes());
    let pair: Vec<u8> = [5u32, 6].iter().flat_map(|v| v.to_le_bytes()).collect();
    let want: Vec<u8> = [6u32, 8].iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(run(&uint, PixelFormat::Rg32Uint, &pair), want);
    // the signed kernel negates; -(-128) does not fit in 8 bits
    assert_eq!(run(&int, PixelFormat::R8Sint, &[0x80]), [0x7F]);
    let pair: Vec<u8> = [-7i16, 9].iter().flat_map(|v| v.to_le_bytes()).collect();
    let want: Vec<u8> = [7i16, -9].iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(run(&int, PixelFormat::Rg16Sint, &pair), want);
}
