//! Metal 4: the compiler, counter heaps, and the missing-barrier check for textures and passes.

use openmetal::runtime::*;

fn function(library: &Library, name: &str) -> Option<LibraryFunctionDescriptor> {
    Some(LibraryFunctionDescriptor { library: library.clone(), name: name.into() })
}

#[test]
fn the_compiler_builds_pipelines() {
    let device = Device::system_default();
    let compiler = device.new_compiler();
    let library = device.new_library_with_data(include_bytes!("data/samples/07_compute.metallib")).unwrap();
    let pipeline = compiler.new_compute_pipeline_state(&Mtl4ComputePipelineDescriptor { compute_function: function(&library, "k_add") }).unwrap();
    assert_eq!(pipeline.function_name(), "k_add");
    assert!(compiler.new_compute_pipeline_state(&Mtl4ComputePipelineDescriptor { compute_function: function(&library, "nothing") }).is_err());
    assert!(compiler.new_compute_pipeline_state(&Default::default()).is_err());

    let library = device.new_library_with_data(include_bytes!("data/samples/01_triangle.metallib")).unwrap();
    let mut descriptor = Mtl4RenderPipelineDescriptor { vertex_function: function(&library, "vs"), ..Default::default() };
    assert!(compiler.new_render_pipeline_state(&descriptor).is_err());
    descriptor.fragment_function = function(&library, "fs");
    assert!(compiler.new_render_pipeline_state(&descriptor).is_ok());
}

#[test]
fn a_counter_heap_holds_timestamps() {
    let device = Device::system_default();
    let heap = device.new_counter_heap(2).unwrap();
    assert_eq!(heap.count(), 2);
    let out = device.new_buffer(16, StorageMode::Shared).unwrap();
    let queue = device.new_mtl4_command_queue();
    let mut cb = device.new_mtl4_command_buffer();
    cb.begin(&device.new_command_allocator()).unwrap();
    cb.write_timestamp(&heap, 0).unwrap();
    cb.write_timestamp(&heap, 1).unwrap();
    assert!(cb.write_timestamp(&heap, 2).is_err());
    cb.resolve_counter_heap(&heap, 0..2, out.gpu_address()).unwrap();
    cb.end().unwrap();
    queue.commit(&mut [&mut cb]).unwrap();
    device.wait_until_idle();
    let times = heap.resolve_counter_range(0..2).unwrap();
    assert!(times[0] > 0 && times[1] >= times[0]);
    assert_eq!(out.read::<u64>().unwrap(), times);
    heap.invalidate_counter_range(0..1).unwrap();
    assert_ne!(heap.resolve_counter_range(0..1).unwrap()[0], times[0]);
}

#[test]
fn a_texture_written_by_one_buffer_and_read_by_another_needs_a_barrier() {
    let device = Device::system_default();
    let queue = device.new_mtl4_command_queue();
    let allocator = device.new_command_allocator();
    let bytes = device.new_buffer(16, StorageMode::Shared).unwrap();
    let out = device.new_buffer(16, StorageMode::Shared).unwrap();
    let texture = device.new_texture_2d(PixelFormat::Rgba8Unorm, 2, 2).unwrap();
    let count = |barrier: bool| {
        let mut first = device.new_mtl4_command_buffer();
        first.begin(&allocator).unwrap();
        let mut e = first.compute_command_encoder().unwrap();
        e.copy_from_buffer_to_texture(&bytes, 0, 8, (2, 2), &texture, 0, 0, (0, 0)).unwrap();
        e.end_encoding();
        first.end().unwrap();
        let mut second = device.new_mtl4_command_buffer();
        second.begin(&allocator).unwrap();
        let mut e = second.compute_command_encoder().unwrap();
        if barrier {
            e.barrier_after_queue_stages(Stages::BLIT, Stages::BLIT).unwrap();
        }
        e.copy_from_texture_to_buffer(&texture, 0, 0, (0, 0), (2, 2), &out, 0, 8).unwrap();
        e.end_encoding();
        second.end().unwrap();
        assert!(second.hazards().is_empty());
        queue.hazards(&[&first, &second]).len()
    };
    assert_eq!(count(false), 1);
    assert_eq!(count(true), 0);
}

#[test]
fn a_copy_of_a_render_target_needs_a_barrier() {
    let device = Device::system_default();
    let library = device.new_library_with_data(include_bytes!("data/samples/01_triangle.metallib")).unwrap();
    let pipeline = device.new_render_pipeline_state(&library.new_function("vs").unwrap(), &library.new_function("fs").unwrap()).unwrap();
    let target = device.new_texture_2d(PixelFormat::Rgba8Unorm, 8, 8).unwrap();
    let copy = device.new_texture_2d(PixelFormat::Rgba8Unorm, 8, 8).unwrap();
    let mut pass = RenderPassDescriptor::default();
    pass.set_color_attachment(0, &target, Some([0.0; 4]));
    let report = |in_pass: bool, on_queue: bool| {
        let mut cb = device.new_mtl4_command_buffer();
        cb.begin(&device.new_command_allocator()).unwrap();
        for _ in 0..2 {
            let mut e = cb.render_command_encoder(&pass).unwrap();
            e.set_render_pipeline_state(&pipeline);
            e.draw_primitives(PrimitiveType::Triangle, 0, 3).unwrap();
            if in_pass {
                e.barrier_after_stages(Stages::FRAGMENT, Stages::BLIT).unwrap();
            }
            e.end_encoding();
        }
        let mut e = cb.compute_command_encoder().unwrap();
        if on_queue {
            e.barrier_after_queue_stages(Stages::FRAGMENT, Stages::BLIT).unwrap();
        }
        e.copy_from_texture_to_texture(&target, &copy).unwrap();
        e.end_encoding();
        cb.end().unwrap();
        cb.hazards()
    };
    assert!(!report(false, false).is_empty());
    // either the passes' barrier towards later work or the copy's barrier on the queue orders it
    assert!(report(true, false).is_empty());
    assert!(report(false, true).is_empty());
}
