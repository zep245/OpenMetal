//! A pretend GPU driver: it knows one kernel, and everything else must fall back to the CPU.

use openmetal::driver::*;
use openmetal::runtime::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

struct Pretend(Arc<AtomicUsize>);
struct Add(Arc<AtomicUsize>);

impl GpuDriver for Pretend {
    fn name(&self) -> String {
        "Pretend GPU".to_string()
    }
    fn compile(&self, _bitcode: &[u8], function: &str) -> Option<Box<dyn GpuKernel>> {
        (function == "k_add").then(|| Box::new(Add(self.0.clone())) as Box<dyn GpuKernel>)
    }
}

impl GpuKernel for Add {
    fn dispatch(&self, work: ComputeWork<'_>) -> std::result::Result<(), String> {
        self.0.fetch_add(1, Ordering::SeqCst);
        let (a, b, out) = (work.slots[&0], work.slots[&1], work.slots[&2]);
        for i in 0..work.buffers[out].len() / 4 {
            let read = |n: usize| f32::from_le_bytes(work.buffers[n][i * 4..][..4].try_into().unwrap());
            let sum = read(a) + read(b);
            work.buffers[out][i * 4..][..4].copy_from_slice(&sum.to_le_bytes());
        }
        Ok(())
    }
}

#[test]
fn a_driver_runs_the_kernels_it_takes() {
    let runs = Arc::new(AtomicUsize::new(0));
    let device = Device::with_driver(Arc::new(Pretend(runs.clone())));
    let library = device.new_library_with_data(include_bytes!("data/samples/07_compute.metallib")).unwrap();
    let pipeline = device.new_compute_pipeline_state(&library.new_function("k_add").unwrap()).unwrap();
    let floats = |v: [f32; 2]| v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>();
    let a = device.new_buffer_with_bytes(&floats([1.0, 2.0]), StorageMode::Shared).unwrap();
    let b = device.new_buffer_with_bytes(&floats([10.0, 20.0]), StorageMode::Shared).unwrap();
    let out = device.new_buffer(8, StorageMode::Shared).unwrap();
    let cb = device.new_command_queue().new_command_buffer();
    let mut enc = cb.new_compute_command_encoder().unwrap();
    enc.set_compute_pipeline_state(&pipeline);
    for (i, buffer) in [&a, &b, &out].into_iter().enumerate() {
        enc.set_buffer(Some(buffer), 0, i as u32).unwrap();
    }
    enc.dispatch_threads(Size::d1(2), Size::d1(2)).unwrap();
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    assert_eq!(cb.status(), CommandBufferStatus::Completed, "{:?}", cb.error());
    assert_eq!(out.read::<f32>().unwrap(), [11.0, 22.0]);
    assert_eq!(runs.load(Ordering::SeqCst), 1);
}
