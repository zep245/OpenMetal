//! Where a GPU driver plugs in. Drivers are separate projects: they implement [`GpuDriver`] and
//! make a device with [`Device::with_driver`](crate::runtime::Device::with_driver). Whatever a
//! driver turns down runs on the CPU backend instead. Nothing here is specific to any hardware.
//! See `docs/DRIVERS.md`.
//!
//! Buffers and textures are handed over as bytes in memory. A driver copies what it needs to the
//! GPU and copies what was written back before it returns.

use crate::cpu::{Dispatch, SamplerDescriptor, TextureData};
use crate::raster::{ColorState, Fixed, PrimitiveType, VertexDescriptor};
use std::any::Any;
use std::collections::HashMap;

/// A GPU that can run some kernels and render pipelines.
pub trait GpuDriver: Send + Sync {
    /// Shown as the device's name.
    fn name(&self) -> String;

    /// Compile one kernel from its AIR bitcode. `None` if this driver cannot run it.
    fn compile(&self, bitcode: &[u8], function: &str) -> Option<Box<dyn GpuKernel>>;

    /// Compile a render pipeline. `None` (the default) if this driver cannot draw with it.
    fn compile_render(&self, _pipeline: &RenderPipelineInfo<'_>) -> Option<Box<dyn GpuRenderPipeline>> {
        None
    }

    /// Run one render pass. It is only called when [`compile_render`](Self::compile_render) took
    /// the pipeline of every draw in the pass. An error fails the command buffer.
    fn render_pass(&self, _pass: RenderPassWork<'_>) -> Result<(), String> {
        Err("this driver compiles render pipelines but does not draw".to_string())
    }
}

/// A kernel compiled by a [`GpuDriver`].
pub trait GpuKernel: Send + Sync {
    /// Does [`dispatch`](Self::dispatch) handle textures and samplers? If not (the default),
    /// dispatches that bind any run on the CPU.
    fn supports_textures(&self) -> bool {
        false
    }

    /// Run it to completion, leaving what it wrote in `work.buffers` and `work.textures`. An
    /// error fails the command buffer.
    fn dispatch(&self, work: ComputeWork<'_>) -> Result<(), String>;
}

/// Everything one dispatch needs.
pub struct ComputeWork<'a> {
    /// the contents of each bound buffer
    pub buffers: &'a mut [Vec<u8>],
    /// Metal buffer index -> position in `buffers`
    pub slots: &'a HashMap<u32, usize>,
    /// Metal buffer index -> the offset it was bound with, in bytes
    pub offsets: &'a HashMap<u32, i64>,
    /// Metal threadgroup memory index -> length in bytes
    pub threadgroup_memory: &'a HashMap<u32, usize>,
    /// the bound textures
    pub textures: &'a mut [TextureData],
    /// Metal texture index -> position in `textures`
    pub texture_slots: &'a HashMap<u32, usize>,
    /// Metal sampler index -> sampler (samplers written in the shader are in its bitcode)
    pub samplers: &'a HashMap<u32, SamplerDescriptor>,
    pub dispatch: Dispatch,
}

/// One shader function.
pub struct ShaderSource<'a> {
    /// AIR bitcode
    pub bitcode: &'a [u8],
    pub function: &'a str,
}

/// What a render pipeline is made of.
pub struct RenderPipelineInfo<'a> {
    pub vertex: ShaderSource<'a>,
    pub fragment: ShaderSource<'a>,
    /// blending and write mask, by `[[color(n)]]`
    pub colors: &'a [ColorState],
    pub sample_count: u32,
    pub vertex_descriptor: Option<&'a VertexDescriptor>,
}

/// A render pipeline compiled by a [`GpuDriver`].
pub trait GpuRenderPipeline: Send + Sync {
    /// Lets the driver get its own type back in [`GpuDriver::render_pass`].
    fn as_any(&self) -> &dyn Any;
}

/// What one shader stage of one draw has bound.
#[derive(Debug, Default)]
pub struct StageWork {
    /// Metal buffer index -> (position in [`RenderPassWork::buffers`], offset in bytes)
    pub buffers: HashMap<u32, (usize, i64)>,
    /// Metal texture index -> position in [`RenderPassWork::textures`]
    pub textures: HashMap<u32, usize>,
    pub samplers: HashMap<u32, SamplerDescriptor>,
}

/// One draw call.
pub struct DrawWork<'a> {
    pub pipeline: &'a dyn GpuRenderPipeline,
    /// viewport, scissor, culling, depth, stencil, blending, base instance and so on
    pub state: Fixed,
    pub primitive: PrimitiveType,
    /// the `[[vertex_id]]`s in order, read from the index buffer already; a strip is split here
    /// where it restarts
    pub segments: Vec<Vec<u32>>,
    pub instances: u32,
    pub vertex: StageWork,
    pub fragment: StageWork,
}

/// One render pass. The attachments have already been cleared where the pass asks for it, and
/// resolves are done afterwards, so a driver loads them, draws and stores them. With
/// multisampling, use [`TextureData::read_sample`] and [`TextureData::write_sample`].
pub struct RenderPassWork<'a> {
    pub width: u32,
    pub height: u32,
    pub sample_count: u32,
    /// (`[[color(n)]]` index, pixels)
    pub colors: &'a mut [(u32, TextureData)],
    pub depth: Option<&'a mut TextureData>,
    pub stencil: Option<&'a mut TextureData>,
    /// every buffer the draws use, each once
    pub buffers: &'a mut [Vec<u8>],
    /// every texture the shaders use, each once
    pub textures: &'a mut [TextureData],
    pub draws: Vec<DrawWork<'a>>,
}
