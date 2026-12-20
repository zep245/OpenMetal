//! Add two arrays with a compute kernel that Apple's compiler made.
//! Run with: cargo run --release --example add_arrays

use openmetal::runtime::*;

fn main() -> Result<()> {
    let device = Device::system_default();
    println!("device: {}", device.name());

    let data = std::fs::read("tests/data/samples/07_compute.metallib").expect("run this from the project folder");
    let library = device.new_library_with_data(&data)?;
    println!("functions in the library: {:?}", library.function_names());
    let function = library.new_function("k_add").expect("k_add");
    let pipeline = device.new_compute_pipeline_state(&function)?;

    let n = 8usize;
    let a: Vec<f32> = (0..n).map(|i| i as f32).collect();
    let b: Vec<f32> = (0..n).map(|i| 100.0 + i as f32).collect();
    let buf_a = device.new_buffer(n * 4, StorageMode::Shared)?;
    let buf_b = device.new_buffer(n * 4, StorageMode::Shared)?;
    let buf_out = device.new_buffer(n * 4, StorageMode::Shared)?;
    buf_a.write(&a)?;
    buf_b.write(&b)?;

    let queue = device.new_command_queue();
    let command_buffer = queue.new_command_buffer();
    let mut encoder = command_buffer.new_compute_command_encoder()?;
    encoder.set_compute_pipeline_state(&pipeline);
    encoder.set_buffer(Some(&buf_a), 0, 0)?;
    encoder.set_buffer(Some(&buf_b), 0, 1)?;
    encoder.set_buffer(Some(&buf_out), 0, 2)?;
    encoder.dispatch_threads(Size::d1(n as u64), Size::d1(4))?;
    encoder.end_encoding();
    command_buffer.commit();
    command_buffer.wait_until_completed();

    println!("status: {:?}", command_buffer.status());
    println!("a   = {a:?}");
    println!("b   = {b:?}");
    println!("a+b = {:?}", buf_out.read::<f32>()?);
    Ok(())
}
