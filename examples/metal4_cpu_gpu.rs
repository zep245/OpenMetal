//! Follow one Metal 4 compute job from the CPU to the "GPU" and back.
//! Run with: cargo run --release --example metal4_cpu_gpu
//!
//! In this project the GPU side is simulated: the shader runs on the processor.

use openmetal::runtime::*;

fn main() -> Result<()> {
    // CPU: get the device and create resources
    let device = Device::system_default();
    let data = std::fs::read("tests/data/samples/07_compute.metallib").expect("run this from the project folder");
    let library = device.new_library_with_data(&data)?;
    let pipeline = device.new_compute_pipeline_state(&library.new_function("k_add").expect("k_add"))?;
    let a = device.new_buffer(16, StorageMode::Shared)?;
    let b = device.new_buffer(16, StorageMode::Shared)?;
    let out = device.new_buffer(16, StorageMode::Shared)?;
    a.write(&[1.0f32, 2.0, 3.0, 4.0])?;
    b.write(&[10.0f32, 20.0, 30.0, 40.0])?;
    println!("CPU: created pipeline and buffers");

    // CPU: say where the data is (Metal 4 uses GPU addresses in an argument table)
    let table = device.new_argument_table(&ArgumentTableDescriptor { max_buffer_bind_count: 3, ..Default::default() })?;
    table.set_address(a.gpu_address(), 0)?;
    table.set_address(b.gpu_address(), 1)?;
    table.set_address(out.gpu_address(), 2)?;

    // CPU: record commands. Nothing runs yet.
    let queue = device.new_mtl4_command_queue();
    let allocator = device.new_command_allocator();
    let mut command_buffer = device.new_mtl4_command_buffer();
    command_buffer.begin(&allocator)?;
    let mut encoder = command_buffer.compute_command_encoder()?;
    encoder.set_compute_pipeline_state(&pipeline);
    encoder.set_argument_table(&table);
    encoder.dispatch_threads(Size::d1(4), Size::d1(4))?;
    encoder.end_encoding();
    command_buffer.end()?;
    println!("CPU: recorded, out is still {:?}", out.read::<f32>()?);

    // CPU submits; the GPU side runs the kernel; the CPU is told when it has finished
    let (done, wait) = std::sync::mpsc::channel();
    queue.commit_with_feedback(&mut [&mut command_buffer], move |feedback| done.send(feedback.error).unwrap())?;
    let error = wait.recv().expect("the feedback handler runs");
    println!("GPU (simulated): finished, error = {error:?}");
    println!("CPU: out is now {:?}", out.read::<f32>()?);
    Ok(())
}
