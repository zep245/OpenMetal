//! The Metal-style API end to end, on a real kernel compiled by Apple's compiler.

use openmetal::runtime::*;

const ADD: &[u8] = include_bytes!("data/samples/07_compute.metallib");
const TRIANGLE: &[u8] = include_bytes!("data/samples/01_triangle.metallib");

fn setup() -> (Device, CommandQueue, ComputePipelineState) {
    let device = Device::system_default();
    let queue = device.new_command_queue();
    let library = device.new_library_with_data(ADD).unwrap();
    let function = library.new_function("k_add").unwrap();
    let pipeline = device.new_compute_pipeline_state(&function).unwrap();
    (device, queue, pipeline)
}

#[test]
fn adds_two_arrays_like_a_metal_program() {
    let (device, queue, pipeline) = setup();
    let n = 1000usize;
    let a: Vec<f32> = (0..n).map(|i| i as f32).collect();
    let b: Vec<f32> = (0..n).map(|i| (n - i) as f32 * 0.25).collect();
    let buf_a = device.new_buffer(n * 4, StorageMode::Shared).unwrap();
    let buf_b = device.new_buffer(n * 4, StorageMode::Shared).unwrap();
    let buf_out = device.new_buffer(n * 4, StorageMode::Shared).unwrap();
    buf_a.write(&a).unwrap();
    buf_b.write(&b).unwrap();

    let cb = queue.new_command_buffer();
    let mut enc = cb.new_compute_command_encoder().unwrap();
    enc.set_compute_pipeline_state(&pipeline);
    enc.set_buffer(Some(&buf_a), 0, 0).unwrap();
    enc.set_buffer(Some(&buf_b), 0, 1).unwrap();
    enc.set_buffer(Some(&buf_out), 0, 2).unwrap();
    // 1000 threads in groups of 64: the last group is smaller
    enc.dispatch_threads(Size::d1(n as u64), Size::d1(64)).unwrap();
    enc.end_encoding();

    let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let flag = done.clone();
    cb.add_completed_handler(move |c| {
        assert_eq!(c.status(), CommandBufferStatus::Completed);
        flag.store(true, std::sync::atomic::Ordering::SeqCst);
    });
    assert_eq!(cb.status(), CommandBufferStatus::NotEnqueued);
    cb.commit();
    cb.wait_until_completed();
    assert_eq!(cb.status(), CommandBufferStatus::Completed);
    assert!(done.load(std::sync::atomic::Ordering::SeqCst));

    let out: Vec<f32> = buf_out.read().unwrap();
    for i in 0..n {
        assert_eq!(out[i], a[i] + b[i]);
    }
}

#[test]
fn the_same_buffer_can_be_bound_twice() {
    // out = a + b where all three are one buffer: every element doubles
    let (device, queue, pipeline) = setup();
    let buf = device.new_buffer_with_bytes(&[1.0f32, 2.0, 3.0].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(), StorageMode::Shared).unwrap();
    let cb = queue.new_command_buffer();
    let mut enc = cb.new_compute_command_encoder().unwrap();
    enc.set_compute_pipeline_state(&pipeline);
    for i in 0..3 {
        enc.set_buffer(Some(&buf), 0, i).unwrap();
    }
    enc.dispatch_threadgroups(Size::d1(1), Size::d1(3)).unwrap();
    enc.end_encoding();
    cb.commit();
    cb.device().wait_until_idle();
    assert_eq!(buf.read::<f32>().unwrap(), vec![2.0, 4.0, 6.0]);
}

#[test]
fn small_constant_data_with_set_bytes_and_offsets() {
    let (device, queue, pipeline) = setup();
    let bytes = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let out = device.new_buffer(16, StorageMode::Shared).unwrap();
    let cb = queue.new_command_buffer();
    let mut enc = cb.new_compute_command_encoder().unwrap();
    enc.set_compute_pipeline_state(&pipeline);
    enc.set_bytes(&bytes(&[1.0, 2.0]), 0).unwrap();
    // b is bound 4 bytes into a buffer, so the kernel sees [20, 30]
    let b = device.new_buffer_with_bytes(&bytes(&[10.0, 20.0, 30.0]), StorageMode::Shared).unwrap();
    enc.set_buffer(Some(&b), 4, 1).unwrap();
    // out is bound 8 bytes in: the results land at floats 2 and 3
    enc.set_buffer(Some(&out), 8, 2).unwrap();
    enc.dispatch_threadgroups(Size::d1(1), Size::d1(2)).unwrap();
    enc.end_encoding();
    cb.commit();
    cb.device().wait_until_idle();
    assert_eq!(cb.status(), CommandBufferStatus::Completed, "{:?}", cb.error());
    assert_eq!(out.read::<f32>().unwrap(), vec![0.0, 0.0, 21.0, 32.0]);
}

#[test]
fn library_and_function_information() {
    let device = Device::system_default();
    let lib = device.new_library_with_data(TRIANGLE).unwrap();
    assert_eq!(lib.function_names(), vec!["vs".to_string(), "fs".to_string()]);
    assert_eq!(lib.new_function("vs").unwrap().function_type(), FunctionType::Vertex);
    assert_eq!(lib.new_function("fs").unwrap().function_type(), FunctionType::Fragment);
    assert!(lib.new_function("nope").is_none());
    assert!(device.name().contains("OpenMetal"));
}

#[test]
fn mistakes_are_reported() {
    let (device, queue, pipeline) = setup();

    // not a library
    assert!(matches!(device.new_library_with_data(b"junk"), Err(Error::Library(_))));
    // a vertex function is not a kernel
    let lib = device.new_library_with_data(TRIANGLE).unwrap();
    let err = device.new_compute_pipeline_state(&lib.new_function("vs").unwrap()).err().unwrap();
    assert!(matches!(err, Error::Pipeline(_)));
    // empty buffer
    assert!(device.new_buffer(0, StorageMode::Shared).is_err());
    // private storage cannot be read by the CPU
    let private = device.new_buffer(16, StorageMode::Private).unwrap();
    assert!(private.read_bytes(0, 4).is_err());

    let cb = queue.new_command_buffer();
    let mut enc = cb.new_compute_command_encoder().unwrap();
    // dispatch before a pipeline is set
    assert!(enc.dispatch_threadgroups(Size::d1(1), Size::d1(1)).is_err());
    enc.set_compute_pipeline_state(&pipeline);
    // too many threads, zero threads, bad index, big set_bytes
    assert!(enc.dispatch_threadgroups(Size::d1(1), Size::new(1024, 2, 1)).is_err());
    assert!(enc.dispatch_threadgroups(Size::d1(1), Size::new(0, 1, 1)).is_err());
    assert!(enc.set_buffer(Some(&private), 0, 31).is_err());
    assert!(enc.set_buffer(Some(&private), 99, 0).is_err());
    assert!(enc.set_bytes(&[0u8; 5000], 0).is_err());
    // a second encoder while one is open
    assert!(cb.new_compute_command_encoder().is_err());
    // commit with the encoder still open: reported through the status
    cb.commit();
    cb.device().wait_until_idle();
    assert_eq!(cb.status(), CommandBufferStatus::Error);
    assert!(cb.error().is_some());
    drop(enc);
}

#[test]
fn shader_failures_end_up_in_the_command_buffer() {
    // buffers that are too small: the kernel reads outside them
    let (device, queue, pipeline) = setup();
    let tiny = device.new_buffer(8, StorageMode::Shared).unwrap();
    let cb = queue.new_command_buffer();
    let mut enc = cb.new_compute_command_encoder().unwrap();
    enc.set_compute_pipeline_state(&pipeline);
    for i in 0..3 {
        enc.set_buffer(Some(&tiny), 0, i).unwrap();
    }
    enc.dispatch_threadgroups(Size::d1(1), Size::d1(16)).unwrap();
    enc.end_encoding();
    cb.commit();
    cb.device().wait_until_idle();
    assert_eq!(cb.status(), CommandBufferStatus::Error);
    assert!(matches!(cb.error(), Some(Error::Execution(_))), "{:?}", cb.error());
}

#[test]
fn main_types_can_be_shared_between_threads() {
    // docs/ARCHITECTURE.md promises this; the compiler checks it here
    fn ok<T: Send + Sync>() {}
    ok::<Device>();
    ok::<Buffer>();
    ok::<Library>();
    ok::<Function>();
    ok::<ComputePipelineState>();
    ok::<CommandQueue>();
    ok::<CommandBuffer>();
}

#[test]
fn compute_builtins_through_the_api() {
    // dispatchThreads with a grid that is not a multiple of the threadgroup size
    let device = Device::system_default();
    let lib = device.new_library_with_data(include_bytes!("data/samples/09_compute_builtins.metallib")).unwrap();
    let pipeline = device.new_compute_pipeline_state(&lib.new_function("k_builtins").unwrap()).unwrap();
    let out = device.new_buffer(10 * 4, StorageMode::Shared).unwrap();
    let queue = device.new_command_queue();
    let cb = queue.new_command_buffer();
    let mut enc = cb.new_compute_command_encoder().unwrap();
    enc.set_compute_pipeline_state(&pipeline);
    enc.set_buffer(Some(&out), 0, 0).unwrap();
    enc.dispatch_threads(Size::d1(10), Size::d1(4)).unwrap();
    enc.end_encoding();
    cb.commit();
    cb.device().wait_until_idle();
    assert_eq!(cb.status(), CommandBufferStatus::Completed, "{:?}", cb.error());
    let got: Vec<u32> = out.read().unwrap();
    let want: Vec<u32> = (0..10u32).map(|g| g + g / 4 + g % 4 + 1 + 3).collect();
    assert_eq!(got, want);
}

fn library(data: &[u8]) -> (Device, Library) {
    let device = Device::system_default();
    let lib = device.new_library_with_data(data).unwrap();
    (device, lib)
}

#[test]
fn threadgroup_memory_through_the_api() {
    // 12_threadgroup_reduce: each group of 8 threads sums its 8 numbers using threadgroup memory
    let (device, lib) = library(include_bytes!("data/samples/12_threadgroup_reduce.metallib"));
    let pipeline = device.new_compute_pipeline_state(&lib.new_function("k_reduce").unwrap()).unwrap();
    assert_eq!(pipeline.static_threadgroup_memory_length(), 0);
    let input = device.new_buffer(16 * 4, StorageMode::Shared).unwrap();
    input.write(&(1..=16).map(|x| x as f32).collect::<Vec<f32>>()).unwrap();
    let out = device.new_buffer(2 * 4, StorageMode::Shared).unwrap();

    let queue = device.new_command_queue();
    let cb = queue.new_command_buffer();
    let mut enc = cb.new_compute_command_encoder().unwrap();
    enc.set_compute_pipeline_state(&pipeline);
    enc.set_buffer(Some(&input), 0, 0).unwrap();
    enc.set_buffer(Some(&out), 0, 1).unwrap();
    enc.set_threadgroup_memory_length(8 * 4, 0).unwrap();
    enc.dispatch_threadgroups(Size::d1(2), Size::d1(8)).unwrap();
    enc.end_encoding();
    cb.commit();
    cb.device().wait_until_idle();
    assert_eq!(cb.status(), CommandBufferStatus::Completed, "{:?}", cb.error());
    assert_eq!(out.read::<f32>().unwrap(), vec![36.0, 100.0]);

    // without a length the kernel cannot run: the failure is reported by the command buffer
    let cb = queue.new_command_buffer();
    let mut enc = cb.new_compute_command_encoder().unwrap();
    enc.set_compute_pipeline_state(&pipeline);
    enc.set_buffer(Some(&input), 0, 0).unwrap();
    enc.set_buffer(Some(&out), 0, 1).unwrap();
    enc.dispatch_threadgroups(Size::d1(1), Size::d1(8)).unwrap();
    enc.end_encoding();
    cb.commit();
    cb.device().wait_until_idle();
    assert_eq!(cb.status(), CommandBufferStatus::Error);
    assert!(format!("{:?}", cb.error()).contains("no length was set"));
}

#[test]
fn static_threadgroup_memory_counts_against_the_limit() {
    let (device, lib) = library(include_bytes!("data/samples/12_threadgroup_reduce.metallib"));
    let pipeline = device.new_compute_pipeline_state(&lib.new_function("k_static_tile").unwrap()).unwrap();
    assert_eq!(pipeline.static_threadgroup_memory_length(), 64 * 4);

    let queue = device.new_command_queue();
    let cb = queue.new_command_buffer();
    let mut enc = cb.new_compute_command_encoder().unwrap();
    enc.set_compute_pipeline_state(&pipeline);
    // a single length above the limit is refused at once
    assert!(enc.set_threadgroup_memory_length(MAX_THREADGROUP_MEMORY + 1, 0).is_err());
    // the maximum alone is fine, but together with the kernel's 256 bytes it is too much
    enc.set_threadgroup_memory_length(MAX_THREADGROUP_MEMORY, 0).unwrap();
    assert!(enc.dispatch_threadgroups(Size::d1(1), Size::d1(64)).is_err());
    enc.set_threadgroup_memory_length(0, 0).unwrap();
    assert!(enc.dispatch_threadgroups(Size::d1(1), Size::d1(64)).is_ok());
}
