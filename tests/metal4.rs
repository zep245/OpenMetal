//! Metal 4: compute and drawing.

use openmetal::runtime::*;

struct Setup {
    device: Device,
    queue: Mtl4CommandQueue,
    pipeline: ComputePipelineState,
    table: ArgumentTable,
    a: Buffer,
    out: Buffer,
}

/// out = a + a
fn setup() -> Setup {
    let device = Device::system_default();
    let library = device.new_library_with_data(include_bytes!("data/samples/07_compute.metallib")).unwrap();
    let pipeline = device.new_compute_pipeline_state(&library.new_function("k_add").unwrap()).unwrap();
    let a = device.new_buffer(16, StorageMode::Shared).unwrap();
    a.write(&[1.0f32, 2.0, 3.0, 4.0]).unwrap();
    let out = device.new_buffer(16, StorageMode::Shared).unwrap();
    let table = device.new_argument_table(&ArgumentTableDescriptor { max_buffer_bind_count: 3, ..Default::default() }).unwrap();
    table.set_address(a.gpu_address(), 0).unwrap();
    table.set_address(a.gpu_address(), 1).unwrap();
    table.set_address(out.gpu_address(), 2).unwrap();
    let queue = device.new_mtl4_command_queue();
    Setup { device, queue, pipeline, table, a, out }
}

fn encode(s: &Setup, allocator: &CommandAllocator, cb: &mut Mtl4CommandBuffer, threads: u64) {
    cb.begin(allocator).unwrap();
    let mut e = cb.compute_command_encoder().unwrap();
    e.set_compute_pipeline_state(&s.pipeline);
    e.set_argument_table(&s.table);
    e.dispatch_threads(Size::d1(threads), Size::d1(1)).unwrap();
    e.end_encoding();
    cb.end().unwrap();
}

#[test]
fn a_dispatch_reads_the_argument_table_as_it_was() {
    let s = setup();
    let allocator = s.device.new_command_allocator();
    let mut cb = s.device.new_mtl4_command_buffer();
    encode(&s, &allocator, &mut cb, 4);
    // changed after the dispatch was encoded: no effect on it
    let other = s.device.new_buffer(16, StorageMode::Shared).unwrap();
    s.table.set_address(other.gpu_address(), 2).unwrap();
    s.queue.commit(&mut [&mut cb]).unwrap();
    s.device.wait_until_idle();
    assert_eq!(s.out.read::<f32>().unwrap(), [2.0, 4.0, 6.0, 8.0]);
    assert_eq!(other.read::<f32>().unwrap(), [0.0; 4]);
}

#[test]
fn an_address_can_point_inside_a_buffer() {
    let s = setup();
    s.table.set_address(s.a.gpu_address() + 8, 0).unwrap();
    s.table.set_address(s.a.gpu_address() + 8, 1).unwrap();
    let mut cb = s.device.new_mtl4_command_buffer();
    encode(&s, &s.device.new_command_allocator(), &mut cb, 2);
    s.queue.commit(&mut [&mut cb]).unwrap();
    s.device.wait_until_idle();
    assert_eq!(s.out.read::<f32>().unwrap(), [6.0, 8.0, 0.0, 0.0]);
    assert!(s.table.set_address(s.a.gpu_address() + 17, 0).is_err());
    assert!(s.table.set_address(0, 0).is_err());
    assert!(s.table.set_address(s.a.gpu_address(), 3).is_err());
    let gone = s.device.new_buffer(16, StorageMode::Shared).unwrap();
    let address = gone.gpu_address();
    drop(gone);
    assert!(s.table.set_address(address, 0).is_err());
}

#[test]
fn the_queue_keeps_its_order_behind_a_wait() {
    let s = setup();
    let event = s.device.new_shared_event();
    let done = s.device.new_shared_event();
    let allocator = s.device.new_command_allocator();
    let mut cb = s.device.new_mtl4_command_buffer();
    s.queue.wait_for_event(&event, 1);
    encode(&s, &allocator, &mut cb, 4);
    s.queue.commit(&mut [&mut cb]).unwrap();
    s.device.wait_until_idle();
    s.queue.signal_event(&done, 7);
    s.device.wait_until_idle();
    assert_eq!(done.signaled_value(), 0);
    assert_eq!(s.out.read::<f32>().unwrap(), [0.0; 4]);
    event.set_signaled_value(1);
    event.device().wait_until_idle();
    assert_eq!(done.signaled_value(), 7);
    assert_eq!(s.out.read::<f32>().unwrap(), [2.0, 4.0, 6.0, 8.0]);
}

#[test]
fn copies_fills_and_feedback() {
    let s = setup();
    let allocator = s.device.new_command_allocator();
    let mut cb = s.device.new_mtl4_command_buffer();
    cb.begin(&allocator).unwrap();
    assert!(allocator.reset().is_err());
    assert!(s.queue.commit(&mut [&mut cb]).is_err());
    let mut e = cb.compute_command_encoder().unwrap();
    e.fill_buffer(&s.out, 0..16, 0xAB).unwrap();
    e.copy_buffer(&s.a, 0, &s.out, 4, 4).unwrap();
    assert!(e.copy_buffer(&s.a, 8, &s.out, 0, 12).is_err());
    e.end_encoding();
    cb.end().unwrap();
    allocator.reset().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    s.queue.commit_with_feedback(&mut [&mut cb], move |f| tx.send(f.error.is_none()).unwrap()).unwrap();
    s.device.wait_until_idle();
    assert!(rx.recv().unwrap());
    let bytes = s.out.read::<u32>().unwrap();
    assert_eq!(bytes[0], 0xABAB_ABAB);
    assert_eq!(bytes[1], 1.0f32.to_bits());
    // committed once: it must be begun again
    assert!(s.queue.commit(&mut [&mut cb]).is_err());
}

#[test]
fn many_commits_behind_a_wait_do_not_overflow_the_stack() {
    let s = setup();
    let event = s.device.new_shared_event();
    let done = s.device.new_shared_event();
    s.queue.wait_for_event(&event, 1);
    for i in 1..=20_000 {
        s.queue.signal_event(&done, i);
        s.device.wait_until_idle();
    }
    event.set_signaled_value(1);
    event.device().wait_until_idle();
    assert_eq!(done.signaled_value(), 20_000);
}

#[test]
fn a_residency_set_holds_each_buffer_once() {
    let s = setup();
    let set = s.device.new_residency_set();
    set.add_allocation(&s.a);
    set.add_allocation(&s.a);
    set.commit();
    s.queue.add_residency_set(&set);
    assert_eq!(set.allocation_count(), 1);
    set.remove_allocation(&s.a);
    assert!(!set.contains_allocation(&s.a));
    s.queue.remove_residency_set(&set);
}

// ------------------------------------------------- render encoder

struct Draw {
    device: Device,
    queue: Mtl4CommandQueue,
    pipeline: RenderPipelineState,
    target: Texture,
}

fn draw_setup() -> Draw {
    let device = Device::system_default();
    let library = device.new_library_with_data(include_bytes!("data/samples/01_triangle.metallib")).unwrap();
    let pipeline = device.new_render_pipeline_state(&library.new_function("vs").unwrap(), &library.new_function("fs").unwrap()).unwrap();
    let target = device.new_texture_2d(PixelFormat::Rgba8Unorm, 8, 8).unwrap();
    let queue = device.new_mtl4_command_queue();
    Draw { device, queue, pipeline, target }
}

/// Encode one pass with Metal 4, commit it and give back the pixels.
fn draw(d: &Draw, encode: impl FnOnce(&mut Mtl4RenderCommandEncoder<'_>)) -> Vec<u8> {
    let mut pass = RenderPassDescriptor::default();
    pass.set_color_attachment(0, &d.target, Some([0.0, 0.0, 1.0, 1.0]));
    let mut cb = d.device.new_mtl4_command_buffer();
    cb.begin(&d.device.new_command_allocator()).unwrap();
    let mut e = cb.render_command_encoder(&pass).unwrap();
    e.set_render_pipeline_state(&d.pipeline);
    encode(&mut e);
    e.end_encoding();
    cb.end().unwrap();
    d.queue.commit(&mut [&mut cb]).unwrap();
    d.device.wait_until_idle();
    d.target.get_bytes()
}

fn classic_triangle(d: &Draw) -> Vec<u8> {
    let target = d.device.new_texture_2d(PixelFormat::Rgba8Unorm, 8, 8).unwrap();
    let cb = d.device.new_command_queue().new_command_buffer();
    let mut e = cb.new_render_command_encoder(&target, [0.0, 0.0, 1.0, 1.0]).unwrap();
    e.set_render_pipeline_state(&d.pipeline);
    e.draw_triangles(0, 3).unwrap();
    e.end_encoding();
    cb.commit();
    cb.device().wait_until_idle();
    target.get_bytes()
}

#[test]
fn a_metal4_draw_gives_the_same_picture_as_the_classic_api() {
    let d = draw_setup();
    let pixels = draw(&d, |e| e.draw_primitives(PrimitiveType::Triangle, 0, 3).unwrap());
    assert_eq!(pixels, classic_triangle(&d));
    assert!(pixels.chunks(4).any(|p| p == [255, 0, 0, 255]));
}

#[test]
fn a_metal4_indexed_draw_names_its_indices_by_address() {
    let d = draw_setup();
    let indices = d.device.new_buffer(8, StorageMode::Shared).unwrap();
    indices.write(&[0u16, 0, 1, 2]).unwrap();
    let pixels = draw(&d, |e| {
        let at = indices.gpu_address() + 2;
        assert!(e.draw_indexed_primitives(PrimitiveType::Triangle, 3, IndexType::UInt16, at, 4).is_err());
        assert!(e.draw_indexed_primitives(PrimitiveType::Triangle, 3, IndexType::UInt16, 0, 6).is_err());
        e.draw_indexed_primitives(PrimitiveType::Triangle, 3, IndexType::UInt16, at, 6).unwrap();
    });
    assert_eq!(pixels, classic_triangle(&d));
}

#[test]
fn a_metal4_fragment_argument_table_feeds_the_shader() {
    let d = draw_setup();
    let library = d.device.new_library_with_data(include_bytes!("data/samples/24_textured_quad.metallib")).unwrap();
    let pipeline = d.device.new_render_pipeline_state(&library.new_function("vs_quad").unwrap(), &library.new_function("fs_quad").unwrap()).unwrap();
    let green = d.device.new_texture_2d(PixelFormat::Rgba8Unorm, 1, 1).unwrap();
    green.replace(&[0, 255, 0, 255]).unwrap();
    let sampler = d.device.new_sampler_state(&SamplerDescriptor::default());
    let table = d.device.new_argument_table(&ArgumentTableDescriptor { max_texture_bind_count: 1, max_sampler_state_bind_count: 1, ..Default::default() }).unwrap();
    table.set_texture(&green, 0).unwrap();
    table.set_sampler_state(&sampler, 0).unwrap();
    let pixels = draw(&d, |e| {
        e.set_render_pipeline_state(&pipeline);
        e.set_argument_table(&table, RenderStages::Fragment);
        e.draw_primitives(PrimitiveType::TriangleStrip, 0, 4).unwrap();
        // the target cannot be sampled while it is drawn into
        table.set_texture(&d.target, 0).unwrap();
        assert!(e.draw_primitives(PrimitiveType::TriangleStrip, 0, 4).is_err());
    });
    assert!(pixels.chunks(4).all(|p| p == [0, 255, 0, 255]));
}

// ------------------------------------------------- barriers and fences

#[test]
fn a_fence_links_two_metal4_encoders() {
    let s = setup();
    let fence = s.device.new_fence();
    let allocator = s.device.new_command_allocator();
    let mut cb = s.device.new_mtl4_command_buffer();
    cb.begin(&allocator).unwrap();
    let mut first = cb.compute_command_encoder().unwrap();
    first.set_compute_pipeline_state(&s.pipeline);
    first.set_argument_table(&s.table);
    first.dispatch_threads(Size::d1(4), Size::d1(1)).unwrap();
    first.barrier_after_encoder_stages(Stages::DISPATCH, Stages::BLIT).unwrap();
    first.update_fence(&fence, Stages::DISPATCH).unwrap();
    first.end_encoding();
    let copy = s.device.new_buffer(16, StorageMode::Shared).unwrap();
    let mut second = cb.compute_command_encoder().unwrap();
    second.wait_for_fence(&fence, Stages::BLIT).unwrap();
    second.barrier_after_queue_stages(Stages::DISPATCH, Stages::BLIT).unwrap();
    second.copy_buffer(&s.out, 0, &copy, 0, 16).unwrap();
    second.barrier_after_stages(Stages::BLIT, Stages::VERTEX).unwrap();
    second.end_encoding();
    cb.end().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    s.queue.commit_with_feedback(&mut [&mut cb], move |f| tx.send(f.error).unwrap()).unwrap();
    assert_eq!(rx.recv().unwrap(), None);
    assert_eq!(copy.read::<f32>().unwrap(), [2.0, 4.0, 6.0, 8.0]);
}

#[test]
fn waiting_for_a_fence_nobody_updated_is_an_error() {
    let s = setup();
    let fence = s.device.new_fence();
    let mut cb = s.device.new_mtl4_command_buffer();
    cb.begin(&s.device.new_command_allocator()).unwrap();
    let mut e = cb.compute_command_encoder().unwrap();
    e.wait_for_fence(&fence, Stages::DISPATCH).unwrap();
    e.end_encoding();
    cb.end().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    s.queue.commit_with_feedback(&mut [&mut cb], move |f| tx.send(f.error).unwrap()).unwrap();
    assert!(rx.recv().unwrap().is_some());
}

#[test]
fn a_render_encoder_takes_fences_and_checks_stages() {
    let d = draw_setup();
    let fence = d.device.new_fence();
    let pixels = draw(&d, |e| {
        assert!(e.barrier_after_encoder_stages(Stages::DISPATCH, Stages::FRAGMENT).is_err());
        assert!(e.update_fence(&fence, Stages::BLIT).is_err());
        e.barrier_after_queue_stages(Stages::DISPATCH | Stages::BLIT, Stages::VERTEX).unwrap();
        e.barrier_after_encoder_stages(Stages::VERTEX, Stages::FRAGMENT).unwrap();
        e.update_fence(&fence, Stages::FRAGMENT).unwrap();
        e.draw_primitives(PrimitiveType::Triangle, 0, 3).unwrap();
    });
    assert_eq!(pixels, classic_triangle(&d));
}

// ------------------------------------------------- missing barriers

#[derive(Clone, Copy, PartialEq)]
enum Order {
    Nothing,
    EncoderBarrier,
    WrongStages,
    QueueBarrier,
    ProducerBarrier,
    Fence,
}

/// out = a + a, then out is copied: what is reported with each way of ordering the two.
fn hazards_with(order: Order) -> Vec<Hazard> {
    let s = setup();
    let copy = s.device.new_buffer(16, StorageMode::Shared).unwrap();
    let fence = s.device.new_fence();
    let two_encoders = matches!(order, Order::QueueBarrier | Order::ProducerBarrier | Order::Fence);
    let mut cb = s.device.new_mtl4_command_buffer();
    cb.begin(&s.device.new_command_allocator()).unwrap();
    let mut e = cb.compute_command_encoder().unwrap();
    e.set_compute_pipeline_state(&s.pipeline);
    e.set_argument_table(&s.table);
    e.dispatch_threads(Size::d1(4), Size::d1(1)).unwrap();
    if order == Order::ProducerBarrier {
        e.barrier_after_stages(Stages::DISPATCH, Stages::BLIT).unwrap();
    }
    if order == Order::Fence {
        e.update_fence(&fence, Stages::DISPATCH).unwrap();
    }
    if two_encoders {
        e.end_encoding();
        e = cb.compute_command_encoder().unwrap();
    }
    match order {
        Order::EncoderBarrier => e.barrier_after_encoder_stages(Stages::DISPATCH, Stages::BLIT).unwrap(),
        Order::WrongStages => e.barrier_after_encoder_stages(Stages::BLIT, Stages::BLIT).unwrap(),
        Order::QueueBarrier => e.barrier_after_queue_stages(Stages::DISPATCH, Stages::BLIT).unwrap(),
        Order::Fence => e.wait_for_fence(&fence, Stages::BLIT).unwrap(),
        _ => {}
    }
    e.copy_buffer(&s.out, 0, &copy, 0, 16).unwrap();
    e.end_encoding();
    cb.end().unwrap();
    cb.hazards()
}

#[test]
fn a_missing_barrier_is_reported() {
    for order in [Order::Nothing, Order::WrongStages] {
        let found = hazards_with(order);
        assert_eq!(found.len(), 1);
        assert_eq!((found[0].first, found[0].second), (1, 2));
        assert_eq!(found[0].to_string(), "command 2 (copy) reads \"copy source\", which command 1 (k_add) can read and write as \"out\". No barrier or fence orders them.");
    }
}

#[test]
fn barriers_and_fences_silence_the_report() {
    for order in [Order::EncoderBarrier, Order::QueueBarrier, Order::ProducerBarrier, Order::Fence] {
        assert_eq!(hazards_with(order), []);
    }
}

#[test]
fn commands_that_only_read_the_same_buffer_are_not_reported() {
    let s = setup();
    let (x, y) = (s.device.new_buffer(16, StorageMode::Shared).unwrap(), s.device.new_buffer(16, StorageMode::Shared).unwrap());
    let mut cb = s.device.new_mtl4_command_buffer();
    cb.begin(&s.device.new_command_allocator()).unwrap();
    let mut e = cb.compute_command_encoder().unwrap();
    e.copy_buffer(&s.a, 0, &x, 0, 16).unwrap();
    e.copy_buffer(&s.a, 0, &y, 0, 16).unwrap();
    // separate halves of one buffer
    e.fill_buffer(&s.out, 0..8, 1).unwrap();
    e.fill_buffer(&s.out, 8..16, 2).unwrap();
    e.end_encoding();
    cb.end().unwrap();
    assert_eq!(cb.hazards(), []);
}
