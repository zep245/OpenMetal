//! Metal 4, compute path.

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
    s.queue.signal_event(&done, 7);
    assert_eq!(done.signaled_value(), 0);
    assert_eq!(s.out.read::<f32>().unwrap(), [0.0; 4]);
    event.set_signaled_value(1);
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
    }
    event.set_signaled_value(1);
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
