//! Events, command buffer timing and ordering, heaps, and `didModifyRange`.

use openmetal::runtime::*;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

fn setup() -> (Device, CommandQueue) {
    let device = Device::system_default();
    let queue = device.new_command_queue();
    (device, queue)
}

/// A command buffer that fills `buffer` with `value`, between an optional wait and an optional signal.
fn fill(queue: &CommandQueue, buffer: &Buffer, value: u8, wait: Option<(&Event, u64)>, signal: Option<(&Event, u64)>) -> CommandBuffer {
    let cb = queue.new_command_buffer();
    if let Some((e, v)) = wait {
        cb.encode_wait_for_event(e, v).unwrap();
    }
    let mut enc = cb.new_blit_command_encoder().unwrap();
    enc.fill_buffer(buffer, 0, buffer.length(), value).unwrap();
    enc.end_encoding();
    if let Some((e, v)) = signal {
        cb.encode_signal_event(e, v).unwrap();
    }
    cb
}

#[test]
fn event_values_and_waiting_with_a_timeout() {
    let (device, _) = setup();
    let e = device.new_shared_event();
    assert_eq!(e.signaled_value(), 0);
    assert!(e.wait_until_signaled_value(0, 0));
    assert!(!e.wait_until_signaled_value(3, 20));
    e.set_signaled_value(5);
    e.device().wait_until_idle();
    assert_eq!(e.signaled_value(), 5);
    assert!(e.wait_until_signaled_value(3, 0));
    e.set_label("done");
    assert_eq!(e.label().as_deref(), Some("done"));
    assert_eq!(e.device().name(), device.name());
    // another thread signals while this one waits
    let e2 = e.clone();
    let t = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(30));
        e2.set_signaled_value(9);
        e2.device().wait_until_idle();
    });
    assert!(e.wait_until_signaled_value(9, 5000));
    t.join().unwrap();
}

#[test]
fn a_command_buffer_waits_for_a_later_signal() {
    let (device, queue) = setup();
    let event = device.new_event();
    let buf = device.new_buffer(8, StorageMode::Shared).unwrap();
    let other = device.new_buffer(8, StorageMode::Shared).unwrap();
    // `second` waits for the value 1, which only `first` signals, and is committed first
    let second = fill(&queue, &buf, 7, Some((&event, 1)), None);
    second.commit();
    second.device().wait_until_idle();
    assert_eq!(second.status(), CommandBufferStatus::Scheduled);
    assert_eq!(buf.read_bytes(0, 8).unwrap(), vec![0; 8], "nothing ran yet");
    let first = fill(&queue, &other, 3, None, Some((&event, 1)));
    first.commit();
    first.device().wait_until_idle();
    assert_eq!(first.status(), CommandBufferStatus::Completed);
    assert_eq!(second.status(), CommandBufferStatus::Completed);
    assert_eq!(buf.read_bytes(0, 8).unwrap(), vec![7; 8]);
    assert_eq!(other.read_bytes(0, 8).unwrap(), vec![3; 8]);
    assert_eq!(event.signaled_value(), 1);
}

#[test]
fn a_wait_that_is_already_satisfied_does_not_stop() {
    let (device, queue) = setup();
    let event = device.new_event();
    event.set_signaled_value(4);
    event.device().wait_until_idle();
    let buf = device.new_buffer(4, StorageMode::Shared).unwrap();
    let cb = fill(&queue, &buf, 1, Some((&event, 3)), None);
    cb.commit();
    cb.device().wait_until_idle();
    assert_eq!(cb.status(), CommandBufferStatus::Completed);
    assert_eq!(buf.read_bytes(0, 4).unwrap(), vec![1; 4]);
}

#[test]
fn wait_until_completed_blocks_until_the_event_is_signalled() {
    let (device, queue) = setup();
    let event = device.new_event();
    let buf = device.new_buffer(4, StorageMode::Shared).unwrap();
    let cb = fill(&queue, &buf, 9, Some((&event, 2)), None);
    cb.commit();
    cb.device().wait_until_idle();
    let done = Arc::new(AtomicBool::new(false));
    let (cb2, done2) = (cb.clone(), done.clone());
    let t = std::thread::spawn(move || {
        cb2.wait_until_completed();
        done2.store(true, Ordering::SeqCst);
    });
    std::thread::sleep(Duration::from_millis(50));
    assert!(!done.load(Ordering::SeqCst), "it must still be waiting");
    event.set_signaled_value(2);
    event.device().wait_until_idle();
    t.join().unwrap();
    assert!(done.load(Ordering::SeqCst));
    assert_eq!(cb.status(), CommandBufferStatus::Completed);
}

#[test]
fn handlers_run_in_order_and_times_are_set() {
    let (device, queue) = setup();
    let buf = device.new_buffer(4, StorageMode::Shared).unwrap();
    let cb = fill(&queue, &buf, 1, None, None);
    assert_eq!((cb.kernel_start_time(), cb.kernel_end_time(), cb.gpu_start_time(), cb.gpu_end_time()), (0.0, 0.0, 0.0, 0.0));
    let log = Arc::new(Mutex::new(Vec::new()));
    let (l1, l2) = (log.clone(), log.clone());
    cb.add_completed_handler(move |c| l2.lock().unwrap().push(format!("completed {:?}", c.status())));
    cb.add_scheduled_handler(move |c| l1.lock().unwrap().push(format!("scheduled {:?}", c.status())));
    cb.wait_until_scheduled(); // not committed: returns at once
    cb.commit();
    cb.device().wait_until_idle();
    cb.wait_until_scheduled();
    cb.wait_until_completed();
    assert_eq!(*log.lock().unwrap(), vec!["scheduled Scheduled".to_string(), "completed Completed".to_string()]);
    assert!(cb.kernel_start_time() > 1.0e9, "seconds since 1970");
    assert!(cb.kernel_end_time() >= cb.kernel_start_time());
    assert_eq!(cb.gpu_start_time(), cb.kernel_start_time());
    assert_eq!(cb.gpu_end_time(), cb.kernel_end_time());
    assert_eq!(cb.command_queue().device().name(), device.name());
    assert_eq!(cb.device().name(), device.name());
}

#[test]
fn listeners_run_once_when_the_value_is_reached() {
    let (device, _) = setup();
    let e = device.new_shared_event();
    let count = Arc::new(AtomicUsize::new(0));
    let c1 = count.clone();
    e.notify_listener(2, move |ev, v| {
        assert_eq!(v, 2);
        assert!(ev.signaled_value() >= 2);
        c1.fetch_add(1, Ordering::SeqCst);
    });
    e.set_signaled_value(1);
    e.device().wait_until_idle();
    assert_eq!(count.load(Ordering::SeqCst), 0);
    e.set_signaled_value(2);
    e.device().wait_until_idle();
    e.set_signaled_value(3);
    e.device().wait_until_idle();
    assert_eq!(count.load(Ordering::SeqCst), 1);
    // a value that was already reached runs at once
    let c2 = count.clone();
    e.notify_listener(1, move |_, _| {
        c2.fetch_add(10, Ordering::SeqCst);
    });
    assert_eq!(count.load(Ordering::SeqCst), 11);
}

#[test]
fn event_and_debug_group_calls_are_checked() {
    let (device, queue) = setup();
    let event = device.new_event();
    let buf = device.new_buffer(4, StorageMode::Shared).unwrap();
    // pop without push
    let cb = queue.new_command_buffer();
    assert!(cb.pop_debug_group().is_err());
    // an open encoder blocks event encoding
    let enc = cb.new_blit_command_encoder().unwrap();
    assert!(cb.encode_signal_event(&event, 1).is_err());
    assert!(cb.encode_wait_for_event(&event, 1).is_err());
    enc.end_encoding();
    // a group left open fails the commit
    cb.push_debug_group("pass");
    cb.push_debug_group("inner");
    cb.pop_debug_group().unwrap();
    cb.commit();
    cb.device().wait_until_idle();
    assert_eq!(cb.status(), CommandBufferStatus::Error);
    assert!(cb.error().unwrap().to_string().contains("debug group"));
    // events cannot be encoded after commit
    let done = fill(&queue, &buf, 1, None, None);
    done.commit();
    done.device().wait_until_idle();
    assert!(done.encode_signal_event(&event, 1).is_err());
    // balanced groups are fine
    let ok = queue.new_command_buffer();
    ok.push_debug_group("a");
    ok.pop_debug_group().unwrap();
    ok.commit();
    ok.device().wait_until_idle();
    assert_eq!(ok.status(), CommandBufferStatus::Completed);
}

#[test]
fn did_modify_range_is_for_managed_buffers() {
    let (device, _) = setup();
    let managed = device.new_buffer(64, StorageMode::Managed).unwrap();
    assert!(managed.did_modify_range(0, 64).is_ok());
    assert!(managed.did_modify_range(16, 16).is_ok());
    assert!(managed.did_modify_range(60, 8).is_err());
    assert!(managed.did_modify_range(usize::MAX, 2).is_err());
    let shared = device.new_buffer(64, StorageMode::Shared).unwrap();
    assert!(shared.did_modify_range(0, 8).is_err());
    let private = device.new_buffer(64, StorageMode::Private).unwrap();
    assert!(private.did_modify_range(0, 8).is_err());
}

#[test]
fn heaps_place_buffers_and_reuse_freed_space() {
    let (device, _) = setup();
    let heap = device.new_heap(4096, StorageMode::Shared).unwrap();
    assert_eq!((heap.size(), heap.used_size(), heap.storage_mode()), (4096, 0, StorageMode::Shared));
    assert_eq!(heap.max_available_size_with_alignment(16), 4096);
    let a = heap.new_buffer(100, StorageMode::Shared).unwrap().unwrap();
    let b = heap.new_buffer(300, StorageMode::Shared).unwrap().unwrap();
    let c = heap.new_buffer(256, StorageMode::Shared).unwrap().unwrap();
    assert_eq!((a.heap_offset(), b.heap_offset(), c.heap_offset()), (0, 256, 768));
    assert_eq!((a.length(), b.length()), (100, 300));
    assert_eq!(heap.used_size(), 256 + 512 + 256);
    assert_eq!(heap.current_allocated_size(), heap.used_size());
    assert_eq!(a.heap().unwrap().size(), 4096);
    // free the middle one: a small buffer goes into its place, a big one does not fit there
    drop(b);
    assert_eq!(heap.used_size(), 256 + 256);
    let big = heap.new_buffer(600, StorageMode::Shared).unwrap().unwrap();
    assert_eq!(big.heap_offset(), 1024, "it does not fit in the gap, so it goes after the last buffer");
    let small = heap.new_buffer(200, StorageMode::Shared).unwrap().unwrap();
    assert_eq!(small.heap_offset(), 256);
    // memory of heap buffers works like any buffer
    small.write(&[1u8, 2, 3]).unwrap();
    assert_eq!(small.read_bytes(0, 3).unwrap(), vec![1, 2, 3]);
    // a buffer that is not in a heap
    let plain = device.new_buffer(16, StorageMode::Shared).unwrap();
    assert!(plain.heap().is_none());
    assert_eq!(plain.heap_offset(), 0);
}

#[test]
fn heaps_run_out_and_check_arguments() {
    let (device, _) = setup();
    let heap = device.new_heap(1024, StorageMode::Private).unwrap();
    let a = heap.new_buffer(512, StorageMode::Private).unwrap().unwrap();
    let b = heap.new_buffer(512, StorageMode::Private).unwrap().unwrap();
    assert_eq!(heap.max_available_size_with_alignment(256), 0);
    assert!(heap.new_buffer(1, StorageMode::Private).unwrap().is_none(), "full: nil, as in Metal");
    drop(a);
    assert_eq!(heap.max_available_size_with_alignment(256), 512);
    assert_eq!(heap.max_available_size_with_alignment(1024), 512, "offset 0 is aligned to anything");
    assert!(heap.new_buffer(512, StorageMode::Private).unwrap().is_some());
    // the storage mode has to match, and zero sizes are refused
    assert!(heap.new_buffer(16, StorageMode::Shared).is_err());
    assert!(heap.new_buffer(0, StorageMode::Private).is_err());
    assert!(device.new_heap(0, StorageMode::Shared).is_err());
    drop(b);
    // alignment: with one buffer in the first 256 bytes, an aligned start at 512 leaves half
    let h2 = device.new_heap(1024, StorageMode::Shared).unwrap();
    let _x = h2.new_buffer(100, StorageMode::Shared).unwrap().unwrap();
    assert_eq!(h2.max_available_size_with_alignment(256), 768);
    assert_eq!(h2.max_available_size_with_alignment(512), 512);
    heap.set_label("textures");
    assert_eq!(heap.label().as_deref(), Some("textures"));
}

// ------------------------------------------------------------------- fences

fn run_add(queue: &CommandQueue, device: &Device, a: &Buffer, b: &Buffer, out: &Buffer, wait: Option<&Fence>, update: Option<&Fence>) -> CommandBuffer {
    let lib = device.new_library_with_data(include_bytes!("data/samples/07_compute.metallib")).unwrap();
    let pipeline = device.new_compute_pipeline_state(&lib.new_function("k_add").unwrap()).unwrap();
    let cb = queue.new_command_buffer();
    let mut enc = cb.new_compute_command_encoder().unwrap();
    if let Some(f) = wait {
        enc.wait_for_fence(f);
    }
    enc.set_compute_pipeline_state(&pipeline);
    enc.set_buffer(Some(a), 0, 0).unwrap();
    enc.set_buffer(Some(b), 0, 1).unwrap();
    enc.set_buffer(Some(out), 0, 2).unwrap();
    enc.dispatch_threads(Size::d1(4), Size::d1(4)).unwrap();
    if let Some(f) = update {
        enc.update_fence(f);
    }
    enc.end_encoding();
    cb
}

#[test]
fn a_fence_orders_a_blit_pass_before_a_compute_pass() {
    let (device, queue) = setup();
    let fence = device.new_fence();
    fence.set_label("staging");
    assert_eq!(fence.label().as_deref(), Some("staging"));
    assert_eq!(fence.device().name(), device.name());
    let staging = device.new_buffer_with_bytes(&[1.0f32, 2.0, 3.0, 4.0].iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<_>>(), StorageMode::Shared).unwrap();
    let a = device.new_buffer(16, StorageMode::Shared).unwrap();
    let b = device.new_buffer(16, StorageMode::Shared).unwrap();
    b.write(&[10.0f32, 20.0, 30.0, 40.0]).unwrap();
    let out = device.new_buffer(16, StorageMode::Shared).unwrap();
    // one command buffer: the blit pass updates the fence, the compute pass waits for it
    let cb = queue.new_command_buffer();
    let mut blit = cb.new_blit_command_encoder().unwrap();
    blit.copy_from_buffer(&staging, 0, &a, 0, 16).unwrap();
    blit.update_fence(&fence);
    blit.end_encoding();
    let compute = run_add(&queue, &device, &a, &b, &out, Some(&fence), None);
    cb.commit();
    cb.device().wait_until_idle();
    compute.commit(); // a second command buffer on the same queue can wait for the same fence
    compute.device().wait_until_idle();
    assert_eq!(cb.status(), CommandBufferStatus::Completed, "{:?}", cb.error());
    assert_eq!(compute.status(), CommandBufferStatus::Completed, "{:?}", compute.error());
    assert_eq!(out.read::<f32>().unwrap(), vec![11.0, 22.0, 33.0, 44.0]);
}

#[test]
fn waiting_for_a_fence_nobody_updated_is_an_error() {
    let (device, queue) = setup();
    let fence = device.new_fence();
    let (a, b, out) = (device.new_buffer(16, StorageMode::Shared).unwrap(), device.new_buffer(16, StorageMode::Shared).unwrap(), device.new_buffer(16, StorageMode::Shared).unwrap());
    let cb = run_add(&queue, &device, &a, &b, &out, Some(&fence), None);
    cb.commit();
    cb.device().wait_until_idle();
    assert_eq!(cb.status(), CommandBufferStatus::Error);
    assert!(cb.error().unwrap().to_string().contains("fence"));
    // the wait came before the dispatch, so the dispatch did not run
    // (and a blit pass that waits is checked the same way)
    let cb = queue.new_command_buffer();
    let mut blit = cb.new_blit_command_encoder().unwrap();
    blit.wait_for_fence(&fence);
    blit.end_encoding();
    cb.commit();
    cb.device().wait_until_idle();
    assert_eq!(cb.status(), CommandBufferStatus::Error);
}

#[test]
fn fences_work_with_a_render_pass() {
    let (device, queue) = setup();
    let fence = device.new_fence();
    let library = device.new_library_with_data(include_bytes!("data/samples/01_triangle.metallib")).unwrap();
    let pipeline = device.new_render_pipeline_state(&library.new_function("vs").unwrap(), &library.new_function("fs").unwrap()).unwrap();
    let target = device.new_texture_2d(PixelFormat::Rgba8Unorm, 8, 8).unwrap();
    let cb = queue.new_command_buffer();
    let mut enc = cb.new_render_command_encoder(&target, [0.0, 0.0, 1.0, 1.0]).unwrap();
    enc.set_render_pipeline_state(&pipeline);
    enc.draw_triangles(0, 3).unwrap();
    enc.update_fence(&fence);
    enc.end_encoding();
    // a compute pass in the same command buffer waits for the render pass
    let (a, b, out) = (device.new_buffer(16, StorageMode::Shared).unwrap(), device.new_buffer(16, StorageMode::Shared).unwrap(), device.new_buffer(16, StorageMode::Shared).unwrap());
    let compute = run_add(&queue, &device, &a, &b, &out, Some(&fence), None);
    cb.commit();
    cb.device().wait_until_idle();
    compute.commit();
    compute.device().wait_until_idle();
    assert_eq!(cb.status(), CommandBufferStatus::Completed, "{:?}", cb.error());
    assert_eq!(compute.status(), CommandBufferStatus::Completed, "{:?}", compute.error());
    // a render pass that waits for a fence nobody updated fails the command buffer
    let other = device.new_fence();
    let cb = queue.new_command_buffer();
    let mut enc = cb.new_render_command_encoder(&target, [0.0, 0.0, 0.0, 1.0]).unwrap();
    enc.wait_for_fence(&other);
    enc.end_encoding();
    cb.commit();
    cb.device().wait_until_idle();
    assert_eq!(cb.status(), CommandBufferStatus::Error);
}

#[test]
fn fence_updates_in_the_middle_of_a_compute_pass_keep_their_place() {
    let (device, queue) = setup();
    let fence = device.new_fence();
    let lib = device.new_library_with_data(include_bytes!("data/samples/07_compute.metallib")).unwrap();
    let pipeline = device.new_compute_pipeline_state(&lib.new_function("k_add").unwrap()).unwrap();
    let (a, b, out) = (device.new_buffer(16, StorageMode::Shared).unwrap(), device.new_buffer(16, StorageMode::Shared).unwrap(), device.new_buffer(16, StorageMode::Shared).unwrap());
    // wait, dispatch, update, dispatch: the wait comes first, so with nothing updated it fails at once
    let cb = queue.new_command_buffer();
    let mut enc = cb.new_compute_command_encoder().unwrap();
    enc.set_compute_pipeline_state(&pipeline);
    enc.set_buffer(Some(&a), 0, 0).unwrap();
    enc.set_buffer(Some(&b), 0, 1).unwrap();
    enc.set_buffer(Some(&out), 0, 2).unwrap();
    enc.dispatch_threads(Size::d1(4), Size::d1(4)).unwrap();
    enc.update_fence(&fence);
    enc.wait_for_fence(&fence); // updated by this very pass, before the wait
    enc.dispatch_threads(Size::d1(4), Size::d1(4)).unwrap();
    enc.end_encoding();
    cb.commit();
    cb.device().wait_until_idle();
    assert_eq!(cb.status(), CommandBufferStatus::Completed, "{:?}", cb.error());
}
