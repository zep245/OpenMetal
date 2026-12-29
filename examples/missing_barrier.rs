//! Two dispatches where the second needs what the first wrote, without and with a barrier.
//! Run with: cargo run --release --example missing_barrier

use openmetal::runtime::*;

fn main() -> Result<()> {
    let device = Device::system_default();
    let data = std::fs::read("tests/data/samples/07_compute.metallib").expect("run this from the project folder");
    let library = device.new_library_with_data(&data)?;
    let pipeline = device.new_compute_pipeline_state(&library.new_function("k_add").expect("k_add"))?;
    let a = device.new_buffer(16, StorageMode::Shared)?;
    let b = device.new_buffer(16, StorageMode::Shared)?;
    let c = device.new_buffer(16, StorageMode::Shared)?;
    a.write(&[1.0f32, 2.0, 3.0, 4.0])?;
    let table = device.new_argument_table(&ArgumentTableDescriptor { max_buffer_bind_count: 3, ..Default::default() })?;
    let queue = device.new_mtl4_command_queue();
    let allocator = device.new_command_allocator();

    for barrier in [false, true] {
        let mut command_buffer = device.new_mtl4_command_buffer();
        command_buffer.begin(&allocator)?;
        let mut encoder = command_buffer.compute_command_encoder()?;
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_argument_table(&table);
        // b = a + a, then c = b + b
        for (step, (input, output)) in [(&a, &b), (&b, &c)].into_iter().enumerate() {
            if barrier && step == 1 {
                encoder.barrier_after_encoder_stages(Stages::DISPATCH, Stages::DISPATCH)?;
            }
            table.set_address(input.gpu_address(), 0)?;
            table.set_address(input.gpu_address(), 1)?;
            table.set_address(output.gpu_address(), 2)?;
            encoder.dispatch_threads(Size::d1(4), Size::d1(4))?;
        }
        encoder.end_encoding();
        command_buffer.end()?;

        println!("{} the barrier:", if barrier { "with" } else { "without" });
        for hazard in command_buffer.hazards() {
            println!("  warning: {hazard}");
        }
        queue.commit(&mut [&mut command_buffer])?;
        device.wait_until_idle();
        println!("  result here: c = {:?}", c.read::<f32>()?);
    }
    Ok(())
}
