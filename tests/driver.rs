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

// ------------------------------------------------------------ textures and drawing

/// Draws nothing real: it paints the first colour attachment green and records what it was given.
struct Painter(Arc<AtomicUsize>);
struct Pipeline;
struct Increment;

impl GpuRenderPipeline for Pipeline {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl GpuKernel for Increment {
    fn supports_textures(&self) -> bool {
        true
    }
    fn dispatch(&self, work: ComputeWork<'_>) -> std::result::Result<(), String> {
        let (src, dst) = (work.texture_slots[&0], work.texture_slots[&1]);
        let bytes: Vec<u8> = work.textures[src].data.iter().map(|b| b + 100).collect();
        work.textures[dst].data = bytes;
        Ok(())
    }
}

impl GpuDriver for Painter {
    fn name(&self) -> String {
        "Painter".to_string()
    }
    fn compile(&self, _bitcode: &[u8], function: &str) -> Option<Box<dyn GpuKernel>> {
        (function == "k_uint_texture").then(|| Box::new(Increment) as Box<dyn GpuKernel>)
    }
    fn compile_render(&self, info: &RenderPipelineInfo<'_>) -> Option<Box<dyn GpuRenderPipeline>> {
        assert!(!info.vertex.bitcode.is_empty() && !info.fragment.bitcode.is_empty());
        (info.vertex.function == "vs").then(|| Box::new(Pipeline) as Box<dyn GpuRenderPipeline>)
    }
    fn render_pass(&self, pass: RenderPassWork<'_>) -> std::result::Result<(), String> {
        for draw in &pass.draws {
            assert!(draw.pipeline.as_any().is::<Pipeline>());
            assert_eq!(draw.segments, [vec![0, 1, 2]]);
            self.0.fetch_add(1, Ordering::SeqCst);
        }
        for pixel in pass.colors[0].1.data.chunks_mut(4) {
            // the clear has happened already
            assert_eq!(pixel, [0, 0, 255, 255]);
            pixel.copy_from_slice(&[0, 255, 0, 255]);
        }
        Ok(())
    }
}

fn draw(device: &Device, draws: usize) -> Vec<u8> {
    let library = device.new_library_with_data(include_bytes!("data/samples/01_triangle.metallib")).unwrap();
    let pipeline = device.new_render_pipeline_state(&library.new_function("vs").unwrap(), &library.new_function("fs").unwrap()).unwrap();
    let target = device.new_texture_2d(PixelFormat::Rgba8Unorm, 8, 8).unwrap();
    let cb = device.new_command_queue().new_command_buffer();
    let mut enc = cb.new_render_command_encoder(&target, [0.0, 0.0, 1.0, 1.0]).unwrap();
    enc.set_render_pipeline_state(&pipeline);
    for _ in 0..draws {
        enc.draw_triangles(0, 3).unwrap();
    }
    enc.end_encoding();
    cb.commit();
    assert_eq!(cb.status(), CommandBufferStatus::Completed, "{:?}", cb.error());
    target.get_bytes()
}

#[test]
fn a_driver_gets_the_whole_render_pass() {
    let draws = Arc::new(AtomicUsize::new(0));
    let device = Device::with_driver(Arc::new(Painter(draws.clone())));
    assert!(draw(&device, 2).chunks(4).all(|p| p == [0, 255, 0, 255]));
    assert_eq!(draws.load(Ordering::SeqCst), 2);
}

#[test]
fn a_driver_without_drawing_leaves_it_to_the_cpu() {
    let device = Device::with_driver(Arc::new(Pretend(Default::default())));
    assert_eq!(draw(&device, 1), draw(&Device::system_default(), 1));
}

#[test]
fn a_driver_kernel_can_use_textures() {
    let device = Device::with_driver(Arc::new(Painter(Default::default())));
    let library = device.new_library_with_data(include_bytes!("data/samples/25_integer_textures.metallib")).unwrap();
    let pipeline = device.new_compute_pipeline_state(&library.new_function("k_uint_texture").unwrap()).unwrap();
    let src = device.new_texture_2d(PixelFormat::Rgba8Uint, 1, 1).unwrap();
    let dst = device.new_texture_2d(PixelFormat::Rgba8Uint, 1, 1).unwrap();
    src.replace(&[1, 2, 3, 4]).unwrap();
    let cb = device.new_command_queue().new_command_buffer();
    let mut enc = cb.new_compute_command_encoder().unwrap();
    enc.set_compute_pipeline_state(&pipeline);
    enc.set_texture(Some(&src), 0).unwrap();
    enc.set_texture(Some(&dst), 1).unwrap();
    enc.dispatch_threads(Size::d1(1), Size::d1(1)).unwrap();
    enc.end_encoding();
    cb.commit();
    assert_eq!(cb.status(), CommandBufferStatus::Completed, "{:?}", cb.error());
    assert_eq!(dst.get_bytes(), [101, 102, 103, 104]);
}
