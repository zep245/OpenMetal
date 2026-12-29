//! The CPU and the "GPU" (a separate thread) working at the same time.
//! Run with: cargo run --release --example cpu_gpu_together

use openmetal::runtime::*;

const N: usize = 1 << 20;

fn main() -> Result<()> {
    let device = Device::system_default();
    let data = std::fs::read("tests/data/samples/07_compute.metallib").expect("run this from the project folder");
    let library = device.new_library_with_data(&data)?;
    let pipeline = device.new_compute_pipeline_state(&library.new_function("k_add").expect("k_add"))?;
    let a = device.new_buffer(N * 4, StorageMode::Shared)?;
    let out = device.new_buffer(N * 4, StorageMode::Shared)?;
    a.write(&vec![1.0f32; N])?;

    let queue = device.new_command_queue();
    let go = device.new_shared_event();
    let command_buffer = queue.new_command_buffer();
    // the GPU must not start until the CPU says so
    command_buffer.encode_wait_for_event(&go, 1)?;
    let mut encoder = command_buffer.new_compute_command_encoder()?;
    encoder.set_compute_pipeline_state(&pipeline);
    encoder.set_buffer(Some(&a), 0, 0)?;
    encoder.set_buffer(Some(&a), 0, 1)?;
    encoder.set_buffer(Some(&out), 0, 2)?;
    encoder.dispatch_threads(Size::d1(N as u64), Size::d1(64))?;
    encoder.end_encoding();

    command_buffer.commit();
    println!("CPU: commit has returned");
    println!("CPU: reading too early gives out[0] = {}", out.read::<f32>()?[0]);

    println!("CPU: signalling the event, the GPU may start");
    go.set_signaled_value(1);
    let mut steps = 0u64;
    while command_buffer.status() != CommandBufferStatus::Completed && command_buffer.status() != CommandBufferStatus::Error {
        steps += 1; // the CPU is free to do other work here
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    command_buffer.wait_until_completed();
    println!("CPU: did {steps} steps of its own while the GPU worked");
    println!("CPU: after completion out[0] = {}", out.read::<f32>()?[0]);
    Ok(())
}
