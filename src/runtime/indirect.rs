//! Indirect command buffers: commands encoded once on the CPU and run by
//! `executeCommandsInBuffer:`. A buffer's contents are read when the command buffer runs, not
//! when the execution is encoded.
//!
//! Commands encoded by a shader (on the GPU) are not supported: there is no compiled sample yet.
//! Assumed, not checked against Apple's Metal: textures and samplers come from the encoder that
//! executes the commands, and `supportIndirectCommandBuffers` on pipelines is not required.

use super::*;
use std::borrow::Cow;
use std::ops::Range;

/// The most commands one buffer can hold (`maxCommandCount`).
const MAX_COMMANDS: usize = 16384;

/// `MTLIndirectCommandType`
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IndirectCommandTypes {
    pub draw: bool,
    pub draw_indexed: bool,
    pub concurrent_dispatch: bool,
}

/// `MTLIndirectCommandBufferDescriptor`
#[derive(Debug, Clone, Copy, Default)]
pub struct IndirectCommandBufferDescriptor {
    pub command_types: IndirectCommandTypes,
    /// the pipeline state is the one set on the executing encoder
    pub inherit_pipeline_state: bool,
    /// the buffers are the ones set on the executing encoder
    pub inherit_buffers: bool,
    pub max_vertex_buffer_bind_count: u32,
    pub max_fragment_buffer_bind_count: u32,
    pub max_kernel_buffer_bind_count: u32,
}

#[derive(Clone, Default)]
struct Compute {
    pipeline: Option<ComputePipelineState>,
    bindings: HashMap<u32, Binding>,
    tg_memory: HashMap<u32, usize>,
    dispatch: Option<Dispatch>,
}

#[derive(Clone)]
struct Draw {
    primitive: PrimitiveType,
    vertices: Vertices,
    instances: u32,
    base_instance: u32,
}

#[derive(Clone, Default)]
struct Render {
    pipeline: Option<RenderPipelineState>,
    vertex: HashMap<u32, Binding>,
    fragment: HashMap<u32, Binding>,
    draw: Option<Draw>,
}

#[derive(Clone, Default)]
struct Slot {
    compute: Compute,
    render: Render,
}

struct Inner {
    descriptor: IndirectCommandBufferDescriptor,
    slots: Mutex<Vec<Slot>>,
}

/// `MTLIndirectCommandBuffer`
#[derive(Clone)]
pub struct IndirectCommandBuffer {
    inner: Arc<Inner>,
}

fn check_range(range: &Range<usize>, len: usize) -> Result<()> {
    if range.start > range.end || range.end > len {
        return invalid(format!("the command range {range:?} is outside the {len} commands of the indirect command buffer"));
    }
    Ok(())
}

impl Device {
    /// `newIndirectCommandBufferWithDescriptor:maxCommandCount:options:`
    pub fn new_indirect_command_buffer(&self, descriptor: &IndirectCommandBufferDescriptor, max_command_count: usize) -> Result<IndirectCommandBuffer> {
        let types = descriptor.command_types;
        let render = types.draw || types.draw_indexed;
        if render == types.concurrent_dispatch {
            return invalid("an indirect command buffer holds either draws or dispatches");
        }
        if max_command_count == 0 || max_command_count > MAX_COMMANDS {
            return invalid(format!("max_command_count must be between 1 and {MAX_COMMANDS}"));
        }
        let slots = Mutex::new(vec![Slot::default(); max_command_count]);
        Ok(IndirectCommandBuffer { inner: Arc::new(Inner { descriptor: *descriptor, slots }) })
    }
}

impl IndirectCommandBuffer {
    /// `size`: the number of commands
    pub fn size(&self) -> usize {
        self.inner.slots.lock().unwrap().len()
    }

    /// `resetWithRange:`
    pub fn reset(&self, range: Range<usize>) -> Result<()> {
        let mut slots = self.inner.slots.lock().unwrap();
        check_range(&range, slots.len())?;
        slots[range].fill_with(Slot::default);
        Ok(())
    }

    /// `indirectComputeCommandAtIndex:`
    pub fn indirect_compute_command(&self, index: usize) -> Result<IndirectComputeCommand> {
        if !self.inner.descriptor.command_types.concurrent_dispatch {
            return invalid("the indirect command buffer was not made for dispatches");
        }
        check_range(&(index..index.saturating_add(1)), self.size())?;
        Ok(IndirectComputeCommand { buffer: self.clone(), index })
    }

    /// `indirectRenderCommandAtIndex:`
    pub fn indirect_render_command(&self, index: usize) -> Result<IndirectRenderCommand> {
        let types = self.inner.descriptor.command_types;
        if !(types.draw || types.draw_indexed) {
            return invalid("the indirect command buffer was not made for draws");
        }
        check_range(&(index..index.saturating_add(1)), self.size())?;
        Ok(IndirectRenderCommand { buffer: self.clone(), index })
    }

    pub(super) fn copy_to(&self, range: Range<usize>, dst: &IndirectCommandBuffer, index: usize) -> Result<()> {
        // copied out first: source and destination may be the same buffer
        let source = {
            let slots = self.inner.slots.lock().unwrap();
            check_range(&range, slots.len())?;
            slots[range].to_vec()
        };
        let mut slots = dst.inner.slots.lock().unwrap();
        let end = index.saturating_add(source.len());
        check_range(&(index..end), slots.len())?;
        slots[index..end].clone_from_slice(&source);
        Ok(())
    }

    fn snapshot(&self, range: Range<usize>) -> Result<Vec<Slot>> {
        let slots = self.inner.slots.lock().unwrap();
        check_range(&range, slots.len())?;
        Ok(slots[range].to_vec())
    }

    fn edit(&self, index: usize, f: impl FnOnce(&mut Slot)) {
        f(&mut self.inner.slots.lock().unwrap()[index]);
    }

    fn binding(&self, buffer: &Buffer, offset: usize, index: u32, limit: u32) -> Result<Binding> {
        if self.inner.descriptor.inherit_buffers {
            return invalid("this indirect command buffer inherits its buffers from the encoder");
        }
        if index >= limit.min(MAX_BUFFER_BINDINGS) {
            return invalid(format!("buffer index {index} is not below the bind count of the indirect command buffer"));
        }
        if offset > buffer.length() {
            return invalid("buffer offset is past the end of the buffer");
        }
        Ok(Binding::Buffer { buffer: buffer.clone(), offset })
    }

    fn own_pipeline(&self) -> Result<()> {
        if self.inner.descriptor.inherit_pipeline_state {
            return invalid("this indirect command buffer inherits its pipeline state from the encoder");
        }
        Ok(())
    }
}

/// `MTLIndirectComputeCommand`
pub struct IndirectComputeCommand {
    buffer: IndirectCommandBuffer,
    index: usize,
}

impl IndirectComputeCommand {
    /// `setComputePipelineState:`
    pub fn set_compute_pipeline_state(&mut self, pipeline: &ComputePipelineState) -> Result<()> {
        self.buffer.own_pipeline()?;
        self.buffer.edit(self.index, |s| s.compute.pipeline = Some(pipeline.clone()));
        Ok(())
    }

    /// `setKernelBuffer:offset:atIndex:`
    pub fn set_kernel_buffer(&mut self, buffer: &Buffer, offset: usize, index: u32) -> Result<()> {
        let limit = self.buffer.inner.descriptor.max_kernel_buffer_bind_count;
        let binding = self.buffer.binding(buffer, offset, index, limit)?;
        self.buffer.edit(self.index, |s| {
            s.compute.bindings.insert(index, binding);
        });
        Ok(())
    }

    /// `setThreadgroupMemoryLength:atIndex:`
    pub fn set_threadgroup_memory_length(&mut self, length: usize, index: u32) -> Result<()> {
        if index >= MAX_BUFFER_BINDINGS || length > MAX_THREADGROUP_MEMORY {
            return invalid("threadgroup memory index or length is out of range");
        }
        self.buffer.edit(self.index, |s| {
            s.compute.tg_memory.insert(index, length);
        });
        Ok(())
    }

    /// `concurrentDispatchThreadgroups:threadsPerThreadgroup:`
    pub fn concurrent_dispatch_threadgroups(&mut self, threadgroups_per_grid: Size, threads_per_threadgroup: Size) -> Result<()> {
        let d = Dispatch {
            threadgroups: threadgroups_per_grid.to_u32()?,
            threads_per_threadgroup: threads_per_threadgroup.to_u32()?,
            grid_threads: None,
        };
        self.buffer.edit(self.index, |s| s.compute.dispatch = Some(d));
        Ok(())
    }

    /// `concurrentDispatchThreads:threadsPerThreadgroup:`
    pub fn concurrent_dispatch_threads(&mut self, threads_per_grid: Size, threads_per_threadgroup: Size) -> Result<()> {
        let grid = threads_per_grid.to_u32()?;
        let tpt = threads_per_threadgroup.to_u32()?;
        if tpt.contains(&0) {
            return invalid("threads per threadgroup must not be zero");
        }
        let groups = [grid[0].div_ceil(tpt[0]), grid[1].div_ceil(tpt[1]), grid[2].div_ceil(tpt[2])];
        let d = Dispatch { threadgroups: groups, threads_per_threadgroup: tpt, grid_threads: Some(grid) };
        self.buffer.edit(self.index, |s| s.compute.dispatch = Some(d));
        Ok(())
    }

    /// `setBarrier`: commands run one after another here, so there is nothing to wait for.
    pub fn set_barrier(&mut self) {}

    /// `clearBarrier`
    pub fn clear_barrier(&mut self) {}

    /// `reset`
    pub fn reset(&mut self) {
        self.buffer.edit(self.index, |s| s.compute = Compute::default());
    }
}

/// `MTLIndirectRenderCommand`
pub struct IndirectRenderCommand {
    buffer: IndirectCommandBuffer,
    index: usize,
}

impl IndirectRenderCommand {
    /// `setRenderPipelineState:`
    pub fn set_render_pipeline_state(&mut self, pipeline: &RenderPipelineState) -> Result<()> {
        self.buffer.own_pipeline()?;
        self.buffer.edit(self.index, |s| s.render.pipeline = Some(pipeline.clone()));
        Ok(())
    }

    /// `setVertexBuffer:offset:atIndex:`
    pub fn set_vertex_buffer(&mut self, buffer: &Buffer, offset: usize, index: u32) -> Result<()> {
        let limit = self.buffer.inner.descriptor.max_vertex_buffer_bind_count;
        let binding = self.buffer.binding(buffer, offset, index, limit)?;
        self.buffer.edit(self.index, |s| {
            s.render.vertex.insert(index, binding);
        });
        Ok(())
    }

    /// `setFragmentBuffer:offset:atIndex:`
    pub fn set_fragment_buffer(&mut self, buffer: &Buffer, offset: usize, index: u32) -> Result<()> {
        let limit = self.buffer.inner.descriptor.max_fragment_buffer_bind_count;
        let binding = self.buffer.binding(buffer, offset, index, limit)?;
        self.buffer.edit(self.index, |s| {
            s.render.fragment.insert(index, binding);
        });
        Ok(())
    }

    /// `drawPrimitives:vertexStart:vertexCount:instanceCount:baseInstance:`
    pub fn draw_primitives(&mut self, primitive: PrimitiveType, vertex_start: u32, vertex_count: u32, instance_count: u32, base_instance: u32) -> Result<()> {
        if !self.buffer.inner.descriptor.command_types.draw {
            return invalid("the indirect command buffer was not made for non-indexed draws");
        }
        let vertices = Vertices::Range { start: vertex_start, count: vertex_count };
        let draw = Draw { primitive, vertices, instances: instance_count, base_instance };
        self.buffer.edit(self.index, |s| s.render.draw = Some(draw));
        Ok(())
    }

    /// `drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:instanceCount:baseVertex:baseInstance:`
    #[allow(clippy::too_many_arguments)]
    pub fn draw_indexed_primitives(&mut self, primitive: PrimitiveType, index_count: usize, index_type: IndexType, index_buffer: &Buffer, index_buffer_offset: usize, instance_count: u32, base_vertex: i32, base_instance: u32) -> Result<()> {
        if !self.buffer.inner.descriptor.command_types.draw_indexed {
            return invalid("the indirect command buffer was not made for indexed draws");
        }
        let end = index_count.checked_mul(index_type.size()).and_then(|n| n.checked_add(index_buffer_offset));
        if index_buffer_offset % index_type.size() != 0 || end.map_or(true, |e| e > index_buffer.length()) {
            return invalid("the indices are misaligned or outside the index buffer");
        }
        let vertices = Vertices::Indexed { buffer: index_buffer.clone(), offset: index_buffer_offset, ty: index_type, count: index_count, base_vertex };
        let draw = Draw { primitive, vertices, instances: instance_count, base_instance };
        self.buffer.edit(self.index, |s| s.render.draw = Some(draw));
        Ok(())
    }

    /// `reset`
    pub fn reset(&mut self) {
        self.buffer.edit(self.index, |s| s.render = Render::default());
    }
}

/// Which commands to run: given directly, or an `MTLIndirectCommandBufferExecutionRange`
/// (location and length, two `u32`s) read from a buffer when the command runs.
#[derive(Clone)]
enum Which {
    Range(Range<usize>),
    Buffer(Buffer, usize),
}

impl Which {
    fn resolve(&self) -> Result<Range<usize>> {
        Ok(match self {
            Which::Range(r) => r.clone(),
            Which::Buffer(buffer, offset) => {
                let [location, length] = command_words::<2>(buffer, *offset)?;
                location as usize..location as usize + length as usize
            }
        })
    }

    fn indirect(buffer: &Buffer, offset: usize) -> Result<Which> {
        if offset % 4 != 0 || offset.checked_add(8).map_or(true, |e| e > buffer.length()) {
            return invalid("the execution range must be 4-byte aligned and inside the buffer");
        }
        Ok(Which::Buffer(buffer.clone(), offset))
    }
}

/// The state of a compute encoder at the time of `executeCommandsInBuffer:`.
pub(super) struct Inherited {
    pipeline: Option<ComputePipelineState>,
    bindings: HashMap<u32, Binding>,
    pub(super) textures: HashMap<u32, Texture>,
    tg_memory: HashMap<u32, usize>,
    samplers: HashMap<u32, SamplerDescriptor>,
}

pub(super) struct ExecuteCompute {
    commands: IndirectCommandBuffer,
    which: Which,
    pub(super) inherited: Inherited,
}

impl ExecuteCompute {
    pub(super) fn run(&self) -> Result<()> {
        let descriptor = self.commands.inner.descriptor;
        for slot in self.commands.snapshot(self.which.resolve()?)? {
            let command = slot.compute;
            // a command that was never given a dispatch does nothing
            let Some(dispatch) = command.dispatch else { continue };
            let pipeline = if descriptor.inherit_pipeline_state { &self.inherited.pipeline } else { &command.pipeline };
            let Some(pipeline) = pipeline.clone() else {
                return Err(Error::Execution("an indirect command has no compute pipeline state".into()));
            };
            let mut tg_memory = self.inherited.tg_memory.clone();
            tg_memory.extend(command.tg_memory);
            let [width, height, depth] = dispatch.threads_per_threadgroup.map(u64::from);
            check_threadgroup(&pipeline, Size::new(width, height, depth), &tg_memory)?;
            let bindings = if descriptor.inherit_buffers { self.inherited.bindings.clone() } else { command.bindings };
            ComputeCall { pipeline, bindings, textures: self.inherited.textures.clone(), tg_memory, samplers: self.inherited.samplers.clone(), dispatch, indirect: None }.run()?;
        }
        Ok(())
    }
}

/// The state of a render encoder at the time of `executeCommandsInBuffer:`.
pub(super) struct ExecuteRender {
    commands: IndirectCommandBuffer,
    which: Which,
    pipeline: Option<RenderPipelineState>,
    vertex: StageBindings,
    fragment: StageBindings,
    fixed: raster::Fixed,
    visibility: Option<(VisibilityResultMode, usize)>,
}

/// One entry of a render pass.
pub(super) enum PassItem {
    Draw(Box<DrawCall>),
    Execute(Box<ExecuteRender>),
}

impl PassItem {
    pub(super) fn stages(&self) -> (&StageBindings, &StageBindings) {
        match self {
            PassItem::Draw(d) => (&d.vertex, &d.fragment),
            PassItem::Execute(e) => (&e.vertex, &e.fragment),
        }
    }
}

/// The draws of a pass, with indirect command buffers read now.
pub(super) fn expand(items: &[PassItem], sample_count: u32) -> Result<Vec<Cow<'_, DrawCall>>> {
    let mut draws = Vec::new();
    for item in items {
        let execute = match item {
            PassItem::Draw(d) => {
                draws.push(Cow::Borrowed(&**d));
                continue;
            }
            PassItem::Execute(e) => e,
        };
        let descriptor = execute.commands.inner.descriptor;
        for slot in execute.commands.snapshot(execute.which.resolve()?)? {
            let command = slot.render;
            let Some(draw) = command.draw else { continue };
            let pipeline = if descriptor.inherit_pipeline_state { &execute.pipeline } else { &command.pipeline };
            let Some(pipeline) = pipeline.clone() else {
                return Err(Error::Execution("an indirect command has no render pipeline state".into()));
            };
            if pipeline.inner.sample_count != sample_count {
                return Err(Error::Execution("the pipeline's raster sample count differs from the attachments'".into()));
            }
            let mut vertex = execute.vertex.clone();
            let mut fragment = execute.fragment.clone();
            if !descriptor.inherit_buffers {
                vertex.buffers = command.vertex;
                fragment.buffers = command.fragment;
            }
            let mut fixed = execute.fixed;
            fixed.colors = pipeline.inner.colors;
            draws.push(Cow::Owned(DrawCall { pipeline, vertex, fragment, fixed, primitive: draw.primitive, vertices: draw.vertices, instances: draw.instances, base_instance: draw.base_instance, visibility: execute.visibility }));
        }
    }
    Ok(draws)
}

impl ComputeCommandEncoder {
    fn execute(&mut self, commands: &IndirectCommandBuffer, which: Which) -> Result<()> {
        if !commands.inner.descriptor.command_types.concurrent_dispatch {
            return invalid("a compute encoder can only run dispatch commands");
        }
        let inherited = Inherited { pipeline: self.pipeline.clone(), bindings: self.bindings.clone(), textures: self.textures.clone(), tg_memory: self.tg_memory.clone(), samplers: self.samplers.clone() };
        self.calls.push(Command::ExecuteCompute(ExecuteCompute { commands: commands.clone(), which, inherited }));
        Ok(())
    }

    /// `executeCommandsInBuffer:withRange:`
    pub fn execute_commands_in_buffer(&mut self, commands: &IndirectCommandBuffer, range: Range<usize>) -> Result<()> {
        check_range(&range, commands.size())?;
        self.execute(commands, Which::Range(range))
    }

    /// `executeCommandsInBuffer:indirectBuffer:indirectBufferOffset:`
    pub fn execute_commands_in_buffer_indirect(&mut self, commands: &IndirectCommandBuffer, range_buffer: &Buffer, offset: usize) -> Result<()> {
        self.execute(commands, Which::indirect(range_buffer, offset)?)
    }
}

impl RenderCommandEncoder {
    fn execute(&mut self, commands: &IndirectCommandBuffer, which: Which) -> Result<()> {
        let types = commands.inner.descriptor.command_types;
        if !(types.draw || types.draw_indexed) {
            return invalid("a render encoder can only run draw commands");
        }
        let mut fixed = self.fixed;
        if let Some(pass) = &self.pass {
            if let Some(state) = self.depth_state {
                if pass.depth.is_some() {
                    fixed.depth = Some((state.compare, state.write));
                }
                if pass.stencil.is_some() {
                    fixed.stencil = state.stencil;
                }
            }
        }
        let execute = ExecuteRender { commands: commands.clone(), which, pipeline: self.pipeline.clone(), vertex: self.vertex.clone(), fragment: self.fragment.clone(), fixed, visibility: self.visibility };
        if let Some(pass) = &mut self.pass {
            pass.draws.push(PassItem::Execute(Box::new(execute)));
        }
        Ok(())
    }

    /// `executeCommandsInBuffer:withRange:`
    pub fn execute_commands_in_buffer(&mut self, commands: &IndirectCommandBuffer, range: Range<usize>) -> Result<()> {
        check_range(&range, commands.size())?;
        self.execute(commands, Which::Range(range))
    }

    /// `executeCommandsInBuffer:indirectBuffer:indirectBufferOffset:`
    pub fn execute_commands_in_buffer_indirect(&mut self, commands: &IndirectCommandBuffer, range_buffer: &Buffer, offset: usize) -> Result<()> {
        self.execute(commands, Which::indirect(range_buffer, offset)?)
    }
}

impl BlitCommandEncoder {
    /// `resetCommandsInBuffer:withRange:`
    pub fn reset_commands_in_buffer(&mut self, commands: &IndirectCommandBuffer, range: Range<usize>) -> Result<()> {
        check_range(&range, commands.size())?;
        self.ops.push(BlitOp::ResetCommands { commands: commands.clone(), range });
        Ok(())
    }

    /// `copyIndirectCommandBuffer:sourceRange:destination:destinationIndex:`
    pub fn copy_indirect_command_buffer(&mut self, src: &IndirectCommandBuffer, range: Range<usize>, dst: &IndirectCommandBuffer, index: usize) -> Result<()> {
        check_range(&range, src.size())?;
        check_range(&(index..index.saturating_add(range.len())), dst.size())?;
        if src.inner.descriptor.command_types != dst.inner.descriptor.command_types {
            return invalid("the two indirect command buffers hold different command types");
        }
        self.ops.push(BlitOp::CopyCommands { src: src.clone(), range, dst: dst.clone(), index });
        Ok(())
    }

    /// `optimizeIndirectCommandBuffer:withRange:`: there is nothing to optimize on the CPU.
    pub fn optimize_indirect_command_buffer(&mut self, commands: &IndirectCommandBuffer, range: Range<usize>) -> Result<()> {
        check_range(&range, commands.size())
    }
}
