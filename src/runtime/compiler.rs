//! Metal 4: the compiler object that builds pipelines, and counter heaps for timestamps.

use super::*;
use std::ops::Range;

/// `MTL4LibraryFunctionDescriptor`: a function named in a library.
#[derive(Clone)]
pub struct LibraryFunctionDescriptor {
    pub library: Library,
    pub name: String,
}

impl LibraryFunctionDescriptor {
    fn function(&self) -> Result<Function> {
        self.library.new_function(&self.name).ok_or_else(|| Error::Pipeline(format!("the library has no function '{}'", self.name)))
    }
}

/// `MTL4ComputePipelineDescriptor`
#[derive(Clone, Default)]
pub struct Mtl4ComputePipelineDescriptor {
    pub compute_function: Option<LibraryFunctionDescriptor>,
}

/// `MTL4RenderPipelineDescriptor`
#[derive(Clone, Default)]
pub struct Mtl4RenderPipelineDescriptor {
    pub vertex_function: Option<LibraryFunctionDescriptor>,
    pub fragment_function: Option<LibraryFunctionDescriptor>,
    pub color_attachments: Vec<RenderPipelineColorAttachmentDescriptor>,
    pub vertex_descriptor: Option<VertexDescriptor>,
    pub raster_sample_count: u32,
}

/// `MTL4Compiler`. Pipelines are built at once, on the calling thread.
#[derive(Clone)]
pub struct Mtl4Compiler {
    device: Device,
}

impl Mtl4Compiler {
    /// `device`
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// `newComputePipelineStateWithDescriptor:compilerTaskOptions:error:`
    pub fn new_compute_pipeline_state(&self, descriptor: &Mtl4ComputePipelineDescriptor) -> Result<ComputePipelineState> {
        let function = descriptor.compute_function.as_ref().ok_or_else(|| Error::Pipeline("the descriptor has no compute function".into()))?;
        self.device.new_compute_pipeline_state(&function.function()?)
    }

    /// `newRenderPipelineStateWithDescriptor:compilerTaskOptions:error:`
    pub fn new_render_pipeline_state(&self, descriptor: &Mtl4RenderPipelineDescriptor) -> Result<RenderPipelineState> {
        let function = |f: &Option<LibraryFunctionDescriptor>| f.as_ref().map(LibraryFunctionDescriptor::function).transpose();
        self.device.new_render_pipeline_state_with_descriptor(&RenderPipelineDescriptor {
            vertex_function: function(&descriptor.vertex_function)?,
            fragment_function: function(&descriptor.fragment_function)?,
            color_attachments: descriptor.color_attachments.clone(),
            vertex_descriptor: descriptor.vertex_descriptor.clone(),
            raster_sample_count: descriptor.raster_sample_count,
        })
    }
}

/// `MTL4CounterHeap` of timestamps, in nanoseconds since 1970.
#[derive(Clone)]
pub struct CounterHeap {
    samples: CounterSampleBuffer,
}

impl CounterHeap {
    /// `count`
    pub fn count(&self) -> usize {
        self.samples.sample_count()
    }

    /// `resolveCounterRange:`
    pub fn resolve_counter_range(&self, range: Range<usize>) -> Result<Vec<u64>> {
        self.samples.resolve_counter_range(range)
    }

    /// `invalidateCounterRange:`
    pub fn invalidate_counter_range(&self, range: Range<usize>) -> Result<()> {
        self.samples.check_range(&range)?;
        self.samples.samples.lock().unwrap()[range].fill(COUNTER_ERROR_VALUE);
        Ok(())
    }

    /// The command that writes the time into entry `index`.
    pub(super) fn timestamp(&self, index: usize) -> Result<Command> {
        self.samples.check_index(index)?;
        Ok(Command::Sample { buffer: self.samples.clone(), index })
    }

    pub(super) fn samples(&self) -> &CounterSampleBuffer {
        &self.samples
    }
}

impl Device {
    /// `newCompilerWithDescriptor:error:`
    pub fn new_compiler(&self) -> Mtl4Compiler {
        Mtl4Compiler { device: self.clone() }
    }

    /// `newCounterHeapWithDescriptor:error:`
    pub fn new_counter_heap(&self, count: usize) -> Result<CounterHeap> {
        Ok(CounterHeap { samples: self.new_counter_sample_buffer(count)? })
    }
}
