//! Times a few compute kernels on one thread. Uses only the basic API, so the same file also
//! builds against older versions, for before and after numbers.
//!
//! `cargo run --release --example bench`

use openmetal::runtime::*;
use std::time::Instant;

const THREADS: u64 = 256 * 1024;
const RUNS: usize = 7;

fn bench(metallib: &[u8], name: &str, buffers: u32) {
    let device = Device::system_default();
    let library = device.new_library_with_data(metallib).unwrap();
    let pipeline = device.new_compute_pipeline_state(&library.new_function(name).unwrap()).unwrap();
    let queue = device.new_command_queue();
    let data: Vec<Buffer> = (0..buffers).map(|_| device.new_buffer(THREADS as usize * 4, StorageMode::Shared).unwrap()).collect();
    let mut best = f64::MAX;
    for _ in 0..RUNS {
        let cb = queue.new_command_buffer();
        let mut enc = cb.new_compute_command_encoder().unwrap();
        enc.set_compute_pipeline_state(&pipeline);
        for (i, buffer) in data.iter().enumerate() {
            enc.set_buffer(Some(buffer), 0, i as u32).unwrap();
        }
        enc.dispatch_threads(Size::d1(THREADS), Size::d1(256)).unwrap();
        enc.end_encoding();
        let start = Instant::now();
        cb.commit();
        cb.wait_until_completed();
        assert_eq!(cb.status(), CommandBufferStatus::Completed, "{:?}", cb.error());
        best = best.min(start.elapsed().as_secs_f64());
    }
    println!("{name:12} {:8.1} ms (best of {RUNS}, {THREADS} threads)", best * 1000.0);
}

fn main() {
    // one worker, so the numbers show the interpreter and not the number of cores
    std::env::set_var("OPENMETAL_THREADS", "1");
    bench(include_bytes!("../tests/data/samples/07_compute.metallib"), "k_add", 3);
    bench(include_bytes!("../tests/data/samples/14_simd.metallib"), "k_simd", 1);
    bench(include_bytes!("../tests/data/samples/18_simd_more.metallib"), "k_simd_more", 1);
}
