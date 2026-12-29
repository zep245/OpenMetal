//! The CPU and the "GPU" run at the same time.

use openmetal::runtime::*;
use std::sync::mpsc;

fn fill(queue: &CommandQueue, buffer: &Buffer, value: u8) -> CommandBuffer {
    let cb = queue.new_command_buffer();
    let mut blit = cb.new_blit_command_encoder().unwrap();
    blit.fill_buffer(buffer, 0, 4, value).unwrap();
    blit.end_encoding();
    cb
}

/// Keep the GPU thread busy until the returned sender is used.
fn hold_the_gpu(queue: &CommandQueue) -> mpsc::Sender<()> {
    let (release, held) = mpsc::channel::<()>();
    let cb = queue.new_command_buffer();
    cb.add_completed_handler(move |_| held.recv().unwrap());
    cb.commit();
    release
}

#[test]
fn commit_returns_before_the_work_is_done() {
    let device = Device::system_default();
    let queue = device.new_command_queue();
    let buffer = device.new_buffer(4, StorageMode::Shared).unwrap();
    let release = hold_the_gpu(&queue);
    let cb = fill(&queue, &buffer, 7);
    cb.commit();
    assert_eq!(cb.status(), CommandBufferStatus::Committed);
    assert_eq!(buffer.read::<u8>().unwrap(), [0; 4]);
    release.send(()).unwrap();
    cb.wait_until_completed();
    assert_eq!(cb.status(), CommandBufferStatus::Completed);
    assert_eq!(buffer.read::<u8>().unwrap(), [7; 4]);
}

#[test]
fn a_wait_also_covers_the_completion_handlers() {
    let device = Device::system_default();
    let queue = device.new_command_queue();
    let buffer = device.new_buffer(4, StorageMode::Shared).unwrap();
    let cb = fill(&queue, &buffer, 1);
    let (tx, rx) = mpsc::channel();
    cb.add_completed_handler(move |cb| {
        std::thread::sleep(std::time::Duration::from_millis(50));
        cb.wait_until_completed(); // from inside a handler: must not wait for itself
        tx.send(()).unwrap();
    });
    cb.commit();
    cb.wait_until_completed();
    assert!(rx.try_recv().is_ok());
}

#[test]
fn a_panicking_handler_does_not_stop_the_gpu() {
    let device = Device::system_default();
    let queue = device.new_command_queue();
    let buffer = device.new_buffer(4, StorageMode::Shared).unwrap();
    let first = fill(&queue, &buffer, 1);
    first.add_completed_handler(|_| panic!("on purpose"));
    first.commit();
    first.wait_until_completed();
    let second = fill(&queue, &buffer, 2);
    second.commit();
    second.wait_until_completed();
    assert_eq!(buffer.read::<u8>().unwrap(), [2; 4]);
}

#[test]
fn an_event_holds_the_gpu_back_until_the_cpu_signals_it() {
    let device = Device::system_default();
    let queue = device.new_command_queue();
    let buffer = device.new_buffer(4, StorageMode::Shared).unwrap();
    let go = device.new_shared_event();
    let done = device.new_shared_event();
    let cb = queue.new_command_buffer();
    cb.encode_wait_for_event(&go, 1).unwrap();
    let mut blit = cb.new_blit_command_encoder().unwrap();
    blit.fill_buffer(&buffer, 0, 4, 9).unwrap();
    blit.end_encoding();
    cb.encode_signal_event(&done, 1).unwrap();
    cb.commit();
    device.wait_until_idle();
    assert_eq!(buffer.read::<u8>().unwrap(), [0; 4]);
    go.set_signaled_value(1);
    assert!(done.wait_until_signaled_value(1, 5000));
    assert_eq!(buffer.read::<u8>().unwrap(), [9; 4]);
}
