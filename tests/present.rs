//! Drawables: presenting frames from the classic and the Metal 4 queue.

use openmetal::runtime::*;
use std::sync::mpsc::{channel, Receiver};

fn watch(drawable: &Drawable) -> Receiver<Vec<u8>> {
    let (send, receive) = channel();
    drawable.add_presented_handler(move |d| send.send(d.texture().get_bytes()).unwrap());
    receive
}

fn layer(device: &Device) -> MetalLayer {
    device.new_metal_layer(PixelFormat::Bgra8Unorm, 2, 2, 2).unwrap()
}

const RED_AS_BGRA: [u8; 4] = [0, 0, 255, 255];

#[test]
fn a_command_buffer_presents_after_its_commands() {
    let device = Device::system_default();
    let layer = layer(&device);
    let queue = device.new_command_queue();
    let drawable = layer.next_drawable().unwrap();
    let frame = watch(&drawable);
    let cb = queue.new_command_buffer();
    // asked for before the pass is encoded, and still shows it
    cb.present_drawable(&drawable).unwrap();
    cb.new_render_command_encoder(drawable.texture(), [1.0, 0.0, 0.0, 1.0]).unwrap().end_encoding();
    assert_eq!(drawable.presented_time(), 0.0);
    cb.commit();
    cb.wait_until_completed();
    assert_eq!(frame.recv().unwrap(), RED_AS_BGRA.repeat(4));
    assert!(drawable.presented_time() > 0.0);
    assert!(cb.present_drawable(&drawable).is_err());
}

#[test]
fn a_metal4_queue_presents_when_it_reaches_the_signal() {
    let device = Device::system_default();
    let layer = layer(&device);
    let queue = device.new_mtl4_command_queue();
    let drawable = layer.next_drawable().unwrap();
    let frame = watch(&drawable);
    let mut pass = RenderPassDescriptor::default();
    pass.set_color_attachment(0, drawable.texture(), Some([1.0, 0.0, 0.0, 1.0]));
    let mut cb = device.new_mtl4_command_buffer();
    cb.begin(&device.new_command_allocator()).unwrap();
    cb.render_command_encoder(&pass).unwrap().end_encoding();
    cb.end().unwrap();
    let gate = device.new_shared_event();
    queue.wait_for_drawable(&drawable);
    queue.wait_for_event(&gate, 1);
    queue.commit(&mut [&mut cb]).unwrap();
    queue.signal_drawable(&drawable);
    drawable.present();
    // the queue is still held back, so nothing is shown yet
    assert_eq!(drawable.presented_time(), 0.0);
    gate.set_signaled_value(1);
    assert_eq!(frame.recv().unwrap(), RED_AS_BGRA.repeat(4));
}

#[test]
fn a_layer_reuses_only_drawables_that_were_let_go() {
    let device = Device::system_default();
    let layer = layer(&device);
    let first = layer.next_drawable().unwrap();
    let second = layer.next_drawable().unwrap();
    assert_eq!((first.drawable_id(), second.drawable_id()), (1, 2));
    assert!(layer.next_drawable().is_none());
    drop(first);
    assert_eq!(layer.next_drawable().unwrap().drawable_id(), 3);
    assert!(device.new_metal_layer(PixelFormat::Rgba8Unorm, 2, 2, 2).is_err());
    assert!(device.new_metal_layer(PixelFormat::Bgra8Unorm, 2, 2, 4).is_err());
}
