//! Metal 4: compute and drawing. Command allocators, command buffers that are begun and ended, a
//! queue that commits several of them, argument tables of GPU addresses and residency sets. The
//! work itself is done by the same code as the classic API.
//!
//! Assumed, not yet compared with Apple's Metal: the argument table is read at each dispatch and draw;
//! commands run in order (so barriers change nothing); residency is recorded, not enforced.

use super::hazards::{self, Entry, Use};
use super::*;
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{OnceLock, Weak};

// ------------------------------------------------------------------ GPU addresses

fn addresses() -> &'static Mutex<BTreeMap<u64, Weak<BufferInner>>> {
    static MAP: OnceLock<Mutex<BTreeMap<u64, Weak<BufferInner>>>> = OnceLock::new();
    MAP.get_or_init(Default::default)
}

impl Buffer {
    /// `gpuAddress`: a number that names a byte of this buffer in an argument table. Add an offset
    /// to name a later byte. No two buffers share one, and it is never used again.
    pub fn gpu_address(&self) -> u64 {
        static NEXT: AtomicU64 = AtomicU64::new(1 << 32);
        *self.inner.address.get_or_init(|| {
            // a gap after each buffer, so that one past the end is not the next buffer
            let size = (self.inner.length as u64 / 256 + 2) * 256;
            let address = NEXT.fetch_add(size, Ordering::Relaxed);
            addresses().lock().unwrap().insert(address, Arc::downgrade(&self.inner));
            address
        })
    }
}

pub(super) fn forget_address(address: u64) {
    addresses().lock().unwrap().remove(&address);
}

fn buffer_at(address: u64) -> Result<(Buffer, usize)> {
    let map = addresses().lock().unwrap();
    let found = map.range(..=address).next_back().and_then(|(&start, weak)| Some((weak.upgrade()?, (address - start) as usize)));
    drop(map);
    match found {
        Some((inner, offset)) if offset <= inner.length => Ok((Buffer { inner }, offset)),
        _ => invalid("the address is not inside a live buffer"),
    }
}

// ------------------------------------------------------------------ argument table

/// `MTL4ArgumentTableDescriptor`
#[derive(Debug, Clone, Copy, Default)]
pub struct ArgumentTableDescriptor {
    pub max_buffer_bind_count: u32,
    pub max_texture_bind_count: u32,
    pub max_sampler_state_bind_count: u32,
}

#[derive(Default)]
struct Bound {
    buffers: HashMap<u32, u64>,
    textures: HashMap<u32, Texture>,
    samplers: HashMap<u32, SamplerDescriptor>,
}

/// `MTL4ArgumentTable`
#[derive(Clone)]
pub struct ArgumentTable {
    limits: ArgumentTableDescriptor,
    bound: Arc<Mutex<Bound>>,
}

impl ArgumentTable {
    fn check(index: u32, limit: u32) -> Result<()> {
        if index >= limit {
            return invalid(format!("index {index} is not below the argument table's bind count {limit}"));
        }
        Ok(())
    }

    /// `setAddress:atIndex:`
    pub fn set_address(&self, address: u64, index: u32) -> Result<()> {
        Self::check(index, self.limits.max_buffer_bind_count)?;
        buffer_at(address)?;
        self.bound.lock().unwrap().buffers.insert(index, address);
        Ok(())
    }

    /// `setTexture:atIndex:`
    pub fn set_texture(&self, texture: &Texture, index: u32) -> Result<()> {
        Self::check(index, self.limits.max_texture_bind_count)?;
        texture.single_sample()?;
        self.bound.lock().unwrap().textures.insert(index, texture.clone());
        Ok(())
    }

    /// `setSamplerState:atIndex:`
    pub fn set_sampler_state(&self, sampler: &SamplerState, index: u32) -> Result<()> {
        Self::check(index, self.limits.max_sampler_state_bind_count)?;
        self.bound.lock().unwrap().samplers.insert(index, sampler.descriptor);
        Ok(())
    }
}

// ------------------------------------------------------------------ residency

/// `MTLResidencySet`: the buffers a queue or command buffer may use.
#[derive(Clone, Default)]
pub struct ResidencySet {
    members: Arc<Mutex<Vec<Buffer>>>,
}

impl ResidencySet {
    /// `addAllocation:` (buffers)
    pub fn add_allocation(&self, buffer: &Buffer) {
        if !self.contains_allocation(buffer) {
            self.members.lock().unwrap().push(buffer.clone());
        }
    }

    /// `removeAllocation:`
    pub fn remove_allocation(&self, buffer: &Buffer) {
        self.members.lock().unwrap().retain(|b| !Arc::ptr_eq(&b.inner, &buffer.inner));
    }

    /// `containsAllocation:`
    pub fn contains_allocation(&self, buffer: &Buffer) -> bool {
        self.members.lock().unwrap().iter().any(|b| Arc::ptr_eq(&b.inner, &buffer.inner))
    }

    /// `allocationCount`
    pub fn allocation_count(&self) -> usize {
        self.members.lock().unwrap().len()
    }

    /// `commit`: there is nothing to make resident on the CPU.
    pub fn commit(&self) {}
}

// ------------------------------------------------------------------ command buffer

/// `MTL4CommandAllocator`: the memory command buffers are encoded into. It can be reset when the
/// command buffers that used it have been committed.
#[derive(Clone, Default)]
pub struct CommandAllocator {
    /// command buffers begun with it and not yet ended
    open: Arc<AtomicU64>,
}

impl CommandAllocator {
    /// `reset`
    pub fn reset(&self) -> Result<()> {
        if self.open.load(Ordering::SeqCst) != 0 {
            return invalid("a command buffer is still being encoded with this allocator");
        }
        Ok(())
    }
}

enum State {
    Initial,
    Encoding(CommandAllocator),
    Ended,
}

/// `MTL4CommandBuffer`
pub struct Mtl4CommandBuffer {
    device: Device,
    state: State,
    commands: Vec<Command>,
    /// what was encoded, for [`hazards`](Self::hazards)
    log: Vec<Entry>,
}

impl Mtl4CommandBuffer {
    /// `beginCommandBufferWithAllocator:`
    pub fn begin(&mut self, allocator: &CommandAllocator) -> Result<()> {
        if matches!(self.state, State::Encoding(_)) {
            return invalid("the command buffer was already begun");
        }
        allocator.open.fetch_add(1, Ordering::SeqCst);
        self.commands.clear();
        self.log.clear();
        self.state = State::Encoding(allocator.clone());
        Ok(())
    }

    /// `computeCommandEncoder`: dispatches, copies and fills.
    pub fn compute_command_encoder(&mut self) -> Result<Mtl4ComputeCommandEncoder<'_>> {
        if !matches!(self.state, State::Encoding(_)) {
            return invalid("begin the command buffer first");
        }
        self.log.push(Entry::Encoder);
        Ok(Mtl4ComputeCommandEncoder { buffer: self, pipeline: None, table: None, tg_memory: HashMap::new() })
    }

    /// `renderCommandEncoderWithDescriptor:`
    pub fn render_command_encoder(&mut self, descriptor: &RenderPassDescriptor) -> Result<Mtl4RenderCommandEncoder<'_>> {
        if !matches!(self.state, State::Encoding(_)) {
            return invalid("begin the command buffer first");
        }
        // the pass is recorded by a classic encoder and moved over when it ends
        let scratch = self.device.new_command_queue().new_command_buffer();
        let encoder = scratch.new_render_command_encoder_with_descriptor(descriptor)?;
        self.log.push(Entry::Encoder);
        Ok(Mtl4RenderCommandEncoder { buffer: self, scratch, encoder: Some(encoder), vertex: None, fragment: None, after_pass: Vec::new(), timestamps: Vec::new() })
    }

    /// Not in Metal: commands of the last recording that no barrier or fence puts in order.
    /// Setting `OPENMETAL_VALIDATE=1` prints them at commit.
    pub fn hazards(&self) -> Vec<Hazard> {
        hazards::find(&self.log)
    }

    /// `writeTimestampIntoHeap:atIndex:`: between encoders.
    pub fn write_timestamp(&mut self, heap: &CounterHeap, index: usize) -> Result<()> {
        if !matches!(self.state, State::Encoding(_)) {
            return invalid("begin the command buffer first");
        }
        self.commands.push(heap.timestamp(index)?);
        Ok(())
    }

    /// `resolveCounterHeap:withRange:intoBuffer:waitFence:updateFence:` without the fences. The
    /// buffer is a GPU address, and each entry takes eight bytes.
    pub fn resolve_counter_heap(&mut self, heap: &CounterHeap, range: std::ops::Range<usize>, address: u64) -> Result<()> {
        if !matches!(self.state, State::Encoding(_)) {
            return invalid("begin the command buffer first");
        }
        let (dst, offset) = buffer_at(address)?;
        let scratch = self.device.new_command_queue().new_command_buffer();
        let mut encoder = scratch.new_blit_command_encoder()?;
        encoder.resolve_counters(heap.samples(), range, &dst, offset)?;
        encoder.end_encoding();
        self.commands.append(&mut scratch.inner.lock().unwrap().commands);
        Ok(())
    }

    /// `endCommandBuffer`
    pub fn end(&mut self) -> Result<()> {
        let State::Encoding(allocator) = &self.state else { return invalid("the command buffer was not begun") };
        allocator.open.fetch_sub(1, Ordering::SeqCst);
        self.state = State::Ended;
        Ok(())
    }
}

impl Drop for Mtl4CommandBuffer {
    fn drop(&mut self) {
        let _ = self.end();
    }
}

/// `MTL4ComputeCommandEncoder`. It borrows the command buffer, so it must go before `end`.
pub struct Mtl4ComputeCommandEncoder<'a> {
    buffer: &'a mut Mtl4CommandBuffer,
    pipeline: Option<ComputePipelineState>,
    table: Option<ArgumentTable>,
    tg_memory: HashMap<u32, usize>,
}

impl Mtl4ComputeCommandEncoder<'_> {
    /// `setComputePipelineState:`
    pub fn set_compute_pipeline_state(&mut self, pipeline: &ComputePipelineState) {
        self.pipeline = Some(pipeline.clone());
    }

    /// `setArgumentTable:`
    pub fn set_argument_table(&mut self, table: &ArgumentTable) {
        self.table = Some(table.clone());
    }

    /// `setThreadgroupMemoryLength:atIndex:`
    pub fn set_threadgroup_memory_length(&mut self, length: usize, index: u32) -> Result<()> {
        if index >= MAX_BUFFER_BINDINGS || length > MAX_THREADGROUP_MEMORY {
            return invalid("threadgroup memory index or length is out of range");
        }
        self.tg_memory.insert(index, length);
        Ok(())
    }

    fn dispatch(&mut self, dispatch: Dispatch) -> Result<()> {
        let pipeline = self.pipeline.clone().ok_or_else(|| Error::InvalidArgument("no compute pipeline state is set".into()))?;
        let [w, h, d] = dispatch.threads_per_threadgroup.map(u64::from);
        check_threadgroup(&pipeline, Size::new(w, h, d), &self.tg_memory)?;
        let (mut bindings, mut textures, mut samplers) = Default::default();
        if let Some(table) = &self.table {
            let bound = table.bound.lock().unwrap();
            let map: &mut HashMap<u32, Binding> = &mut bindings;
            for (&index, &address) in &bound.buffers {
                let (buffer, offset) = buffer_at(address)?;
                map.insert(index, Binding::Buffer { buffer, offset });
            }
            textures = bound.textures.clone();
            samplers = bound.samplers.clone();
        }
        let uses = shader_uses(&pipeline.inner.entry, &bindings, &textures);
        self.buffer.log.push(Entry::Work { stage: Stages::DISPATCH, label: pipeline.function_name().to_string(), uses });
        let call = ComputeCall { pipeline, bindings, textures, tg_memory: self.tg_memory.clone(), samplers, dispatch, indirect: None };
        self.buffer.commands.push(Command::Compute(call));
        Ok(())
    }

    /// `dispatchThreadgroups:threadsPerThreadgroup:`
    pub fn dispatch_threadgroups(&mut self, threadgroups: Size, threads_per_threadgroup: Size) -> Result<()> {
        self.dispatch(Dispatch { threadgroups: threadgroups.to_u32()?, threads_per_threadgroup: threads_per_threadgroup.to_u32()?, grid_threads: None })
    }

    /// `dispatchThreads:threadsPerThreadgroup:`
    pub fn dispatch_threads(&mut self, threads: Size, threads_per_threadgroup: Size) -> Result<()> {
        let grid = threads.to_u32()?;
        let tpt = threads_per_threadgroup.to_u32()?;
        if tpt.contains(&0) {
            return invalid("threads per threadgroup must not be zero");
        }
        let threadgroups = [grid[0].div_ceil(tpt[0]), grid[1].div_ceil(tpt[1]), grid[2].div_ceil(tpt[2])];
        self.dispatch(Dispatch { threadgroups, threads_per_threadgroup: tpt, grid_threads: Some(grid) })
    }

    /// `copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:`
    pub fn copy_buffer(&mut self, src: &Buffer, src_offset: usize, dst: &Buffer, dst_offset: usize, size: usize) -> Result<()> {
        let fits = |offset: usize, buffer: &Buffer| offset.checked_add(size).is_some_and(|end| end <= buffer.length());
        if !fits(src_offset, src) || !fits(dst_offset, dst) {
            return invalid("the copy is outside a buffer");
        }
        if Arc::ptr_eq(&src.inner, &dst.inner) && src_offset < dst_offset + size && dst_offset < src_offset + size {
            return invalid("the source and destination of a copy overlap");
        }
        let used = |b: &Buffer, at: usize, writes: bool, name: &str| Use { buffer: Arc::as_ptr(&b.inner) as usize, bytes: at..at + size, reads: !writes, writes, attachment: false, name: name.into() };
        let uses = vec![used(src, src_offset, false, "copy source"), used(dst, dst_offset, true, "copy destination")];
        self.buffer.log.push(Entry::Work { stage: Stages::BLIT, label: "copy".into(), uses });
        self.buffer.commands.push(Command::Blit(BlitOp::Copy { src: src.clone(), src_offset, dst: dst.clone(), dst_offset, size }));
        Ok(())
    }

    /// `fillBuffer:range:value:`
    pub fn fill_buffer(&mut self, buffer: &Buffer, range: std::ops::Range<usize>, value: u8) -> Result<()> {
        if range.start > range.end || range.end > buffer.length() {
            return invalid("the fill is outside the buffer");
        }
        let uses = vec![Use { buffer: Arc::as_ptr(&buffer.inner) as usize, bytes: range.clone(), reads: false, writes: true, attachment: false, name: "fill target".into() }];
        self.buffer.log.push(Entry::Work { stage: Stages::BLIT, label: "fill".into(), uses });
        self.buffer.commands.push(Command::Blit(BlitOp::Fill { buffer: buffer.clone(), start: range.start, end: range.end, value }));
        Ok(())
    }

    /// `endEncoding`
    pub fn end_encoding(self) {}
}

// ------------------------------------------------------------------ barriers and fences

/// `MTLStages`: the kinds of work a barrier or a fence is about. Join them with `|`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stages(u8);

impl Stages {
    pub const VERTEX: Stages = Stages(1);
    pub const FRAGMENT: Stages = Stages(2);
    pub const DISPATCH: Stages = Stages(4);
    pub const BLIT: Stages = Stages(8);
    /// what a compute encoder can do, and what a render encoder can do
    const COMPUTE_ENCODER: Stages = Stages(4 | 8);
    const RENDER_ENCODER: Stages = Stages(1 | 2);

    pub(super) fn has(self, other: Stages) -> bool {
        self.0 & other.0 != 0
    }

    /// `own` is the stages of the encoder, when `self` must be among them.
    fn check(self, own: Option<Stages>) -> Result<()> {
        if self.0 == 0 {
            return invalid("no stages were named");
        }
        if own.is_some_and(|own| self.0 & !own.0 != 0) {
            return invalid("a stage that this encoder does not have");
        }
        Ok(())
    }
}

impl std::ops::BitOr for Stages {
    type Output = Stages;
    fn bitor(self, other: Stages) -> Stages {
        Stages(self.0 | other.0)
    }
}

// The GPU thread runs commands one after another in the order they were encoded, so every barrier
// already holds. The barrier calls check their stages, and the compute encoder notes them for
// `hazards`; nothing about how the commands run changes.

impl Mtl4ComputeCommandEncoder<'_> {
    /// `barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:`: between commands of
    /// this encoder.
    pub fn barrier_after_encoder_stages(&mut self, after: Stages, before: Stages) -> Result<()> {
        after.check(Some(Stages::COMPUTE_ENCODER))?;
        before.check(Some(Stages::COMPUTE_ENCODER))?;
        self.buffer.log.push(Entry::EncoderBarrier { after, before });
        Ok(())
    }

    /// `barrierAfterQueueStages:beforeStages:visibilityOptions:`: this encoder waits for earlier
    /// work on the queue.
    pub fn barrier_after_queue_stages(&mut self, after_queue: Stages, before: Stages) -> Result<()> {
        after_queue.check(None)?;
        before.check(Some(Stages::COMPUTE_ENCODER))?;
        self.buffer.log.push(Entry::QueueBarrier { after_queue, before });
        Ok(())
    }

    /// `barrierAfterStages:beforeQueueStages:visibilityOptions:`: later work on the queue waits for
    /// this encoder.
    pub fn barrier_after_stages(&mut self, after: Stages, before_queue: Stages) -> Result<()> {
        after.check(Some(Stages::COMPUTE_ENCODER))?;
        before_queue.check(None)?;
        self.buffer.log.push(Entry::StageBarrier { after });
        self.buffer.log.push(Entry::StageBarrierTarget { before_queue });
        Ok(())
    }

    /// `updateFence:afterEncoderStages:`
    pub fn update_fence(&mut self, fence: &Fence, after: Stages) -> Result<()> {
        after.check(Some(Stages::COMPUTE_ENCODER))?;
        self.buffer.log.push(Entry::UpdateFence { fence: Arc::as_ptr(&fence.inner) as usize, after });
        self.buffer.commands.push(Command::UpdateFence(fence.clone()));
        Ok(())
    }

    /// `waitForFence:beforeEncoderStages:`. The fence must have been updated by earlier work.
    pub fn wait_for_fence(&mut self, fence: &Fence, before: Stages) -> Result<()> {
        before.check(Some(Stages::COMPUTE_ENCODER))?;
        self.buffer.log.push(Entry::WaitFence { fence: Arc::as_ptr(&fence.inner) as usize, before });
        self.buffer.commands.push(Command::WaitFence(fence.clone()));
        Ok(())
    }
}

impl Mtl4RenderCommandEncoder<'_> {
    /// `barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:`
    pub fn barrier_after_encoder_stages(&mut self, after: Stages, before: Stages) -> Result<()> {
        after.check(Some(Stages::RENDER_ENCODER))?;
        before.check(Some(Stages::RENDER_ENCODER))?;
        self.buffer.log.push(Entry::EncoderBarrier { after: also_vertex(after), before: also_fragment(before) });
        Ok(())
    }

    /// `barrierAfterQueueStages:beforeStages:visibilityOptions:`
    pub fn barrier_after_queue_stages(&mut self, after_queue: Stages, before: Stages) -> Result<()> {
        after_queue.check(None)?;
        before.check(Some(Stages::RENDER_ENCODER))?;
        self.buffer.log.push(Entry::QueueBarrier { after_queue, before: also_fragment(before) });
        Ok(())
    }

    /// `barrierAfterStages:beforeQueueStages:visibilityOptions:`
    pub fn barrier_after_stages(&mut self, after: Stages, before_queue: Stages) -> Result<()> {
        after.check(Some(Stages::RENDER_ENCODER))?;
        before_queue.check(None)?;
        self.after_pass.push(Entry::StageBarrier { after: also_vertex(after) });
        self.after_pass.push(Entry::StageBarrierTarget { before_queue: also_fragment(before_queue) });
        Ok(())
    }

    /// `updateFence:afterEncoderStages:`: updated after the whole pass.
    pub fn update_fence(&mut self, fence: &Fence, after: Stages) -> Result<()> {
        after.check(Some(Stages::RENDER_ENCODER))?;
        self.after_pass.push(Entry::UpdateFence { fence: Arc::as_ptr(&fence.inner) as usize, after: also_vertex(after) });
        self.inner().update_fence(fence);
        Ok(())
    }

    /// `waitForFence:beforeEncoderStages:`: waited for before the whole pass.
    pub fn wait_for_fence(&mut self, fence: &Fence, before: Stages) -> Result<()> {
        before.check(Some(Stages::RENDER_ENCODER))?;
        self.buffer.log.push(Entry::WaitFence { fence: Arc::as_ptr(&fence.inner) as usize, before: also_fragment(before) });
        self.inner().wait_for_fence(fence);
        Ok(())
    }
}

// ------------------------------------------------------------------ render encoder

/// `MTLRenderStages`: which stages an argument table is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RenderStages {
    Vertex,
    Fragment,
    VertexAndFragment,
}

/// `MTL4RenderCommandEncoder`. It borrows the command buffer, so it must go before `end`.
pub struct Mtl4RenderCommandEncoder<'a> {
    buffer: &'a mut Mtl4CommandBuffer,
    /// holds the pass until the encoder ends
    scratch: CommandBuffer,
    encoder: Option<RenderCommandEncoder>,
    vertex: Option<ArgumentTable>,
    fragment: Option<ArgumentTable>,
    /// for the missing-barrier check: what takes effect once the attachments are written
    after_pass: Vec<Entry>,
    timestamps: Vec<Command>,
}

/// What an argument table names right now.
fn read_table(table: Option<&ArgumentTable>) -> Result<StageBindings> {
    let mut stage = StageBindings::default();
    if let Some(table) = table {
        let bound = table.bound.lock().unwrap();
        for (&index, &address) in &bound.buffers {
            let (buffer, offset) = buffer_at(address)?;
            stage.buffers.insert(index, Binding::Buffer { buffer, offset });
        }
        stage.textures = bound.textures.clone();
        stage.samplers = bound.samplers.clone();
    }
    Ok(stage)
}

impl Mtl4RenderCommandEncoder<'_> {
    fn inner(&mut self) -> &mut RenderCommandEncoder {
        self.encoder.as_mut().expect("the encoder exists until it is ended")
    }

    /// `setRenderPipelineState:`
    pub fn set_render_pipeline_state(&mut self, pipeline: &RenderPipelineState) {
        self.inner().set_render_pipeline_state(pipeline);
    }

    /// `setArgumentTable:atStages:`
    pub fn set_argument_table(&mut self, table: &ArgumentTable, stages: RenderStages) {
        if stages != RenderStages::Fragment {
            self.vertex = Some(table.clone());
        }
        if stages != RenderStages::Vertex {
            self.fragment = Some(table.clone());
        }
    }

    /// `setViewport:`
    pub fn set_viewport(&mut self, viewport: Viewport) {
        self.inner().set_viewport(viewport);
    }

    /// `setScissorRect:`
    pub fn set_scissor_rect(&mut self, x: u32, y: u32, width: u32, height: u32) -> Result<()> {
        self.inner().set_scissor_rect(x, y, width, height)
    }

    /// `setCullMode:`
    pub fn set_cull_mode(&mut self, mode: CullMode) {
        self.inner().set_cull_mode(mode);
    }

    /// `setFrontFacingWinding:`
    pub fn set_front_facing_winding(&mut self, winding: Winding) {
        self.inner().set_front_facing_winding(winding);
    }

    /// `setDepthStencilState:`
    pub fn set_depth_stencil_state(&mut self, state: &DepthStencilState) {
        self.inner().set_depth_stencil_state(state);
    }

    /// Read both argument tables into the bindings of the next draw.
    fn bind(&mut self, extra: Vec<Use>) -> Result<()> {
        let vertex = read_table(self.vertex.as_ref())?;
        let fragment = read_table(self.fragment.as_ref())?;
        let encoder = self.inner();
        let pass = encoder.pass.as_ref();
        if vertex.textures.values().chain(fragment.textures.values()).any(|t| pass.is_some_and(|p| p.uses(t))) {
            return invalid("an attachment of the render pass cannot also be read by it");
        }
        if let Some(pipeline) = encoder.pipeline.clone() {
            let (vs, fs) = (&pipeline.inner.vertex.1, &pipeline.inner.fragment.1);
            let mut uses = shader_uses(vs, &vertex.buffers, &vertex.textures);
            if let Some(layout) = &pipeline.inner.vertex_descriptor {
                for index in layout.layouts.keys() {
                    if let Some(Binding::Buffer { buffer, offset }) = vertex.buffers.get(index) {
                        uses.push(used(buffer, *offset..buffer.length(), false, "vertex buffer"));
                    }
                }
            }
            uses.extend(extra);
            let fragment_uses = shader_uses(fs, &fragment.buffers, &fragment.textures);
            self.buffer.log.push(Entry::Work { stage: Stages::VERTEX, label: vs.name.clone(), uses });
            self.buffer.log.push(Entry::Work { stage: Stages::FRAGMENT, label: fs.name.clone(), uses: fragment_uses });
        }
        let encoder = self.inner();
        encoder.vertex = vertex;
        encoder.fragment = fragment;
        Ok(())
    }

    /// `drawPrimitives:vertexStart:vertexCount:`
    pub fn draw_primitives(&mut self, primitive: PrimitiveType, vertex_start: u32, vertex_count: u32) -> Result<()> {
        self.draw_primitives_instanced(primitive, vertex_start, vertex_count, 1)
    }

    /// `drawPrimitives:vertexStart:vertexCount:instanceCount:`
    pub fn draw_primitives_instanced(&mut self, primitive: PrimitiveType, vertex_start: u32, vertex_count: u32, instance_count: u32) -> Result<()> {
        self.bind(Vec::new())?;
        self.inner().draw_primitives_instanced(primitive, vertex_start, vertex_count, instance_count)
    }

    /// `drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferLength:`. The index buffer
    /// is named by a GPU address, and `index_buffer_length` is how many bytes may be read from it.
    pub fn draw_indexed_primitives(&mut self, primitive: PrimitiveType, index_count: usize, index_type: IndexType, index_buffer: u64, index_buffer_length: usize) -> Result<()> {
        if index_count.checked_mul(index_type.size()).map_or(true, |n| n > index_buffer_length) {
            return invalid("the indices are outside the index buffer length");
        }
        let (buffer, offset) = buffer_at(index_buffer)?;
        self.bind(vec![used(&buffer, offset..offset + index_count * index_type.size(), false, "index buffer")])?;
        self.inner().draw_indexed_primitives(primitive, index_count, index_type, &buffer, offset)
    }

    /// `endEncoding`
    pub fn end_encoding(self) {}
}

impl Drop for Mtl4RenderCommandEncoder<'_> {
    fn drop(&mut self) {
        if let Some(encoder) = self.encoder.take() {
            if let Some(pass) = &encoder.pass {
                let colors = pass.colors.iter().map(|c| &c.1).chain(pass.resolves.iter().map(|r| &r.1));
                let others = pass.depth.iter().map(|d| &d.0).chain(pass.stencil.iter().map(|s| &s.0));
                let resolves = pass.depth_resolve.iter().chain(&pass.stencil_resolve);
                let mut uses: Vec<Use> = colors.chain(others).chain(resolves).map(|t| Use { attachment: true, ..used_texture(t, false, true, "attachment") }).collect();
                if let Some(results) = &pass.visibility {
                    uses.push(Use { attachment: true, ..used(results, 0..results.length(), true, "visibility results") });
                }
                self.buffer.log.push(Entry::Work { stage: Stages::FRAGMENT, label: "render pass attachments".into(), uses });
            }
            self.buffer.log.append(&mut self.after_pass);
            encoder.end_encoding();
            self.buffer.commands.append(&mut self.scratch.inner.lock().unwrap().commands);
            self.buffer.commands.append(&mut self.timestamps);
        }
    }
}

// ------------------------------------------------------------------ queue

/// `MTL4CommitFeedback`
#[derive(Debug, Clone)]
pub struct CommitFeedback {
    pub error: Option<Error>,
}

#[derive(Default)]
struct Pending {
    backlog: VecDeque<CommandBuffer>,
    running: bool,
}

/// `MTL4CommandQueue`: what is given to it runs in the order it was given, also behind a wait.
#[derive(Clone)]
pub struct Mtl4CommandQueue {
    queue: CommandQueue,
    pending: Arc<Mutex<Pending>>,
    residency: Arc<Mutex<Vec<ResidencySet>>>,
}

impl Mtl4CommandQueue {
    /// `addResidencySet:`
    pub fn add_residency_set(&self, set: &ResidencySet) {
        self.residency.lock().unwrap().push(set.clone());
    }

    /// `removeResidencySet:`
    pub fn remove_residency_set(&self, set: &ResidencySet) {
        self.residency.lock().unwrap().retain(|s| !Arc::ptr_eq(&s.members, &set.members));
    }

    /// Not in Metal: like [`Mtl4CommandBuffer::hazards`], for command buffers that will be
    /// committed together, in this order.
    pub fn hazards(&self, buffers: &[&Mtl4CommandBuffer]) -> Vec<Hazard> {
        hazards::find(buffers.iter().flat_map(|b| b.log.iter()))
    }

    /// `commit:count:`: every command buffer must have been ended. Each commit needs a new `begin`.
    pub fn commit(&self, buffers: &mut [&mut Mtl4CommandBuffer]) -> Result<()> {
        self.commit_with_feedback(buffers, |_| {})
    }

    /// `commit:count:options:` with a feedback handler, called when the commands have run.
    pub fn commit_with_feedback(&self, buffers: &mut [&mut Mtl4CommandBuffer], handler: impl FnOnce(CommitFeedback) + Send + 'static) -> Result<()> {
        if buffers.iter().any(|b| !matches!(b.state, State::Ended)) {
            return invalid("only ended command buffers can be committed");
        }
        let mut commands = Vec::new();
        if std::env::var_os("OPENMETAL_VALIDATE").is_some_and(|v| v == "1") {
            for hazard in hazards::find(buffers.iter().flat_map(|b| b.log.iter())) {
                eprintln!("openmetal: {hazard}");
            }
        }
        for buffer in buffers {
            commands.append(&mut buffer.commands);
            buffer.state = State::Initial;
        }
        self.submit(commands, Some(Box::new(move |cb: &CommandBuffer| handler(CommitFeedback { error: cb.error() }))));
        Ok(())
    }

    /// `waitForDrawable:`: nothing to wait for, since `next_drawable` only gives out free ones.
    pub fn wait_for_drawable(&self, _drawable: &Drawable) {}

    /// `signalDrawable:`: the drawable may be shown once what was committed before has run.
    pub fn signal_drawable(&self, drawable: &Drawable) {
        drawable.expect_signal();
        self.submit(vec![Command::SignalDrawable(drawable.clone())], None);
    }

    /// `signalEvent:value:`, after what was committed before.
    pub fn signal_event(&self, event: &Event, value: u64) {
        self.submit(vec![Command::Signal { event: event.clone(), value }], None);
    }

    /// `waitForEvent:value:`: what is committed afterwards waits for the value.
    pub fn wait_for_event(&self, event: &Event, value: u64) {
        self.submit(vec![Command::Wait { event: event.clone(), value }], None);
    }

    fn submit(&self, commands: Vec<Command>, handler: Option<Box<dyn FnOnce(&CommandBuffer) + Send>>) {
        let cb = self.queue.new_command_buffer();
        cb.inner.lock().unwrap().commands = commands;
        if let Some(handler) = handler {
            cb.add_completed_handler(handler);
        }
        let mut pending = self.pending.lock().unwrap();
        pending.backlog.push_back(cb);
        if !std::mem::replace(&mut pending.running, true) {
            drop(pending);
            self.drain();
        }
    }

    /// Run the backlog, one after another. A loop, not recursion: whichever of this function and
    /// the completion handler comes second carries on.
    fn drain(&self) {
        loop {
            let cb = {
                let mut pending = self.pending.lock().unwrap();
                match pending.backlog.pop_front() {
                    Some(cb) => cb,
                    None => {
                        pending.running = false;
                        return;
                    }
                }
            };
            let second = Arc::new(AtomicBool::new(false));
            let (flag, queue) = (second.clone(), self.clone());
            cb.add_completed_handler(move |_| {
                if flag.swap(true, Ordering::SeqCst) {
                    queue.drain();
                }
            });
            cb.commit();
            if !second.swap(true, Ordering::SeqCst) {
                return; // still waiting for an event
            }
        }
    }
}

impl Device {
    /// `newMTL4CommandQueue`
    pub fn new_mtl4_command_queue(&self) -> Mtl4CommandQueue {
        Mtl4CommandQueue { queue: self.new_command_queue(), pending: Default::default(), residency: Default::default() }
    }

    /// `newCommandAllocator`
    pub fn new_command_allocator(&self) -> CommandAllocator {
        CommandAllocator::default()
    }

    /// `newCommandBuffer` (Metal 4: made by the device, not by a queue)
    pub fn new_mtl4_command_buffer(&self) -> Mtl4CommandBuffer {
        Mtl4CommandBuffer { device: self.clone(), state: State::Initial, commands: Vec::new(), log: Vec::new() }
    }

    /// `newArgumentTableWithDescriptor:error:`
    pub fn new_argument_table(&self, descriptor: &ArgumentTableDescriptor) -> Result<ArgumentTable> {
        if descriptor.max_buffer_bind_count > MAX_BUFFER_BINDINGS || descriptor.max_texture_bind_count > MAX_TEXTURE_BINDINGS || descriptor.max_sampler_state_bind_count > MAX_SAMPLER_BINDINGS {
            return invalid("an argument table bind count is too large");
        }
        Ok(ArgumentTable { limits: *descriptor, bound: Default::default() })
    }

    /// `newResidencySetWithDescriptor:error:`
    pub fn new_residency_set(&self) -> ResidencySet {
        ResidencySet::default()
    }
}

// ------------------------------------------------------------------ indirect dispatch and textures

/// A buffer range that a command uses, for the missing-barrier check.
fn used(buffer: &Buffer, bytes: std::ops::Range<usize>, writes: bool, name: &str) -> Use {
    Use { buffer: Arc::as_ptr(&buffer.inner) as usize, bytes, reads: !writes, writes, attachment: false, name: name.into() }
}

/// A texture that a command uses. One made from a buffer counts as those bytes of the buffer.
fn used_texture(texture: &Texture, reads: bool, writes: bool, name: &str) -> Use {
    let (buffer, bytes) = match &texture.backing {
        Some(b) => (Arc::as_ptr(&b.buffer.inner) as usize, b.offset..b.offset + b.bytes_per_row * texture.height() as usize),
        None => (Arc::as_ptr(&texture.inner) as usize, 0..1),
    };
    Use { buffer, bytes, reads, writes, attachment: false, name: name.into() }
}

/// What a shader's arguments reach among what is bound.
fn shader_uses(entry: &crate::ir::EntryPoint, buffers: &HashMap<u32, Binding>, textures: &HashMap<u32, Texture>) -> Vec<Use> {
    let mut uses = Vec::new();
    for item in &entry.inputs {
        let Some(index) = item.int_after("air.location_index") else { continue };
        let index = index as u32;
        let both = item.has("air.read_write");
        let writes = both || item.has("air.write");
        let reads = both || !writes;
        let name = item.after("air.arg_name");
        match item.kind() {
            Some("air.buffer") => {
                let Some(Binding::Buffer { buffer, offset }) = buffers.get(&index) else { continue };
                uses.push(Use { buffer: Arc::as_ptr(&buffer.inner) as usize, bytes: *offset..buffer.length(), reads, writes, attachment: false, name: name.unwrap_or("buffer").to_string() });
            }
            Some("air.texture") => {
                let Some(texture) = textures.get(&index) else { continue };
                uses.push(used_texture(texture, reads, writes, name.unwrap_or("texture")));
            }
            _ => {}
        }
    }
    uses
}

/// Vertex work comes before fragment work: waiting before the first also holds back the second,
/// and work after the second is also after the first.
fn also_fragment(before: Stages) -> Stages {
    if before.has(Stages::VERTEX) { before | Stages::FRAGMENT } else { before }
}

fn also_vertex(after: Stages) -> Stages {
    if after.has(Stages::FRAGMENT) { after | Stages::VERTEX } else { after }
}

impl Mtl4ComputeCommandEncoder<'_> {
    /// `writeTimestampWithGranularity:intoHeap:atIndex:`: after the commands encoded before it.
    pub fn write_timestamp(&mut self, heap: &CounterHeap, index: usize) -> Result<()> {
        self.buffer.commands.push(heap.timestamp(index)?);
        Ok(())
    }

    /// `dispatchThreadgroupsWithIndirectBuffer:threadsPerThreadgroup:`: three `u32` threadgroup
    /// counts at a GPU address, read when the command buffer runs.
    pub fn dispatch_threadgroups_indirect(&mut self, arguments: u64, threads_per_threadgroup: Size) -> Result<()> {
        let (buffer, offset) = buffer_at(arguments)?;
        if offset % 4 != 0 || offset.checked_add(12).map_or(true, |end| end > buffer.length()) {
            return invalid("the indirect arguments must be 4-byte aligned and inside the buffer");
        }
        self.dispatch_threadgroups(Size::new(0, 0, 0), threads_per_threadgroup)?;
        if let Some(Entry::Work { uses, .. }) = self.buffer.log.last_mut() {
            uses.push(used(&buffer, offset..offset + 12, false, "indirect arguments"));
        }
        if let Some(Command::Compute(call)) = self.buffer.commands.last_mut() {
            call.indirect = Some((buffer, offset));
        }
        Ok(())
    }

    /// Encode one copy with the classic blit encoder, which does the checks, and move it here.
    /// `uses` is what the missing-barrier check is told.
    fn blit(&mut self, label: &str, encode: impl FnOnce(&mut BlitCommandEncoder) -> Result<()>, uses: impl FnOnce() -> Vec<Use>) -> Result<()> {
        let scratch = self.buffer.device.new_command_queue().new_command_buffer();
        let mut encoder = scratch.new_blit_command_encoder()?;
        encode(&mut encoder)?;
        encoder.end_encoding();
        self.buffer.commands.append(&mut scratch.inner.lock().unwrap().commands);
        self.buffer.log.push(Entry::Work { stage: Stages::BLIT, label: label.into(), uses: uses() });
        Ok(())
    }

    /// `copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:`
    #[allow(clippy::too_many_arguments)]
    pub fn copy_from_texture(&mut self, src: &Texture, src_slice: u32, src_level: u32, src_origin: (u32, u32), src_size: (u32, u32), dst: &Texture, dst_slice: u32, dst_level: u32, dst_origin: (u32, u32)) -> Result<()> {
        self.blit("texture copy", |e| e.copy_from_texture(src, src_slice, src_level, src_origin, src_size, dst, dst_slice, dst_level, dst_origin), || vec![used_texture(src, true, false, "copy source"), used_texture(dst, false, true, "copy destination")])
    }

    /// `copyFromBuffer:sourceOffset:sourceBytesPerRow:sourceBytesPerImage:sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:`
    #[allow(clippy::too_many_arguments)]
    pub fn copy_from_buffer_to_texture(&mut self, src: &Buffer, src_offset: usize, src_bytes_per_row: usize, src_size: (u32, u32), dst: &Texture, dst_slice: u32, dst_level: u32, dst_origin: (u32, u32)) -> Result<()> {
        self.blit(
            "buffer to texture copy",
            |e| e.copy_from_buffer_to_texture(src, src_offset, src_bytes_per_row, src_size, dst, dst_slice, dst_level, dst_origin),
            || vec![used(src, src_offset..src.length(), false, "copy source"), used_texture(dst, false, true, "copy destination")],
        )
    }

    /// `copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toBuffer:destinationOffset:destinationBytesPerRow:destinationBytesPerImage:`
    #[allow(clippy::too_many_arguments)]
    pub fn copy_from_texture_to_buffer(&mut self, src: &Texture, src_slice: u32, src_level: u32, src_origin: (u32, u32), src_size: (u32, u32), dst: &Buffer, dst_offset: usize, dst_bytes_per_row: usize) -> Result<()> {
        self.blit(
            "texture to buffer copy",
            |e| e.copy_from_texture_to_buffer(src, src_slice, src_level, src_origin, src_size, dst, dst_offset, dst_bytes_per_row),
            || vec![used_texture(src, true, false, "copy source"), used(dst, dst_offset..dst.length(), true, "copy destination")],
        )
    }

    /// `copyFromTexture:sourceSlice:sourceLevel:toTexture:destinationSlice:destinationLevel:sliceCount:levelCount:`
    #[allow(clippy::too_many_arguments)]
    pub fn copy_from_texture_images(&mut self, src: &Texture, src_slice: u32, src_level: u32, dst: &Texture, dst_slice: u32, dst_level: u32, slice_count: u32, level_count: u32) -> Result<()> {
        self.blit("texture copy", |e| e.copy_from_texture_images(src, src_slice, src_level, dst, dst_slice, dst_level, slice_count, level_count), || vec![used_texture(src, true, false, "copy source"), used_texture(dst, false, true, "copy destination")])
    }

    /// `copyFromTexture:toTexture:`
    pub fn copy_from_texture_to_texture(&mut self, src: &Texture, dst: &Texture) -> Result<()> {
        self.blit("texture copy", |e| e.copy_from_texture_to_texture(src, dst), || vec![used_texture(src, true, false, "copy source"), used_texture(dst, false, true, "copy destination")])
    }

    /// `generateMipmapsForTexture:`
    pub fn generate_mipmaps(&mut self, texture: &Texture) -> Result<()> {
        self.blit("mipmap generation", |e| e.generate_mipmaps(texture), || vec![used_texture(texture, true, true, "mipmapped texture")])
    }
}

// ------------------------------------------------------------------ more render state and draws

impl Mtl4RenderCommandEncoder<'_> {
    /// `writeTimestampWithGranularity:afterStage:intoHeap:atIndex:`: taken after the whole pass.
    pub fn write_timestamp(&mut self, heap: &CounterHeap, index: usize) -> Result<()> {
        self.timestamps.push(heap.timestamp(index)?);
        Ok(())
    }

    /// `setBlendColorRed:green:blue:alpha:`
    pub fn set_blend_color(&mut self, red: f32, green: f32, blue: f32, alpha: f32) {
        self.inner().set_blend_color(red, green, blue, alpha);
    }

    /// `setStencilReferenceValue:`
    pub fn set_stencil_reference_value(&mut self, value: u32) {
        self.inner().set_stencil_reference_value(value);
    }

    /// `setStencilFrontReferenceValue:backReferenceValue:`
    pub fn set_stencil_reference_values(&mut self, front: u32, back: u32) {
        self.inner().set_stencil_reference_values(front, back);
    }

    /// `setTriangleFillMode:`
    pub fn set_triangle_fill_mode(&mut self, mode: TriangleFillMode) {
        self.inner().set_triangle_fill_mode(mode);
    }

    /// `setDepthClipMode:`
    pub fn set_depth_clip_mode(&mut self, mode: DepthClipMode) {
        self.inner().set_depth_clip_mode(mode);
    }

    /// `setDepthBias:slopeScale:clamp:`
    pub fn set_depth_bias(&mut self, depth_bias: f32, slope_scale: f32, clamp: f32) {
        self.inner().set_depth_bias(depth_bias, slope_scale, clamp);
    }

    /// `setVisibilityResultMode:offset:`
    pub fn set_visibility_result_mode(&mut self, mode: VisibilityResultMode, offset: usize) -> Result<()> {
        self.inner().set_visibility_result_mode(mode, offset)
    }

    /// `drawPrimitives:vertexStart:vertexCount:instanceCount:baseInstance:`
    pub fn draw_primitives_base_instance(&mut self, primitive: PrimitiveType, vertex_start: u32, vertex_count: u32, instance_count: u32, base_instance: u32) -> Result<()> {
        self.bind(Vec::new())?;
        self.inner().draw_primitives_base_instance(primitive, vertex_start, vertex_count, instance_count, base_instance)
    }

    /// `drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferLength:instanceCount:baseVertex:baseInstance:`
    #[allow(clippy::too_many_arguments)]
    pub fn draw_indexed_primitives_base(&mut self, primitive: PrimitiveType, index_count: usize, index_type: IndexType, index_buffer: u64, index_buffer_length: usize, instance_count: u32, base_vertex: i32, base_instance: u32) -> Result<()> {
        if index_count.checked_mul(index_type.size()).map_or(true, |n| n > index_buffer_length) {
            return invalid("the indices are outside the index buffer length");
        }
        let (buffer, offset) = buffer_at(index_buffer)?;
        self.bind(vec![used(&buffer, offset..buffer.length(), false, "index buffer")])?;
        self.inner().draw_indexed_primitives_base(primitive, index_count, index_type, &buffer, offset, instance_count, base_vertex, base_instance)
    }

    /// `drawPrimitives:indirectBuffer:`: the arguments are read when the command buffer runs.
    pub fn draw_primitives_indirect(&mut self, primitive: PrimitiveType, arguments: u64) -> Result<()> {
        let (buffer, offset) = buffer_at(arguments)?;
        self.bind(vec![used(&buffer, offset..offset + 16, false, "indirect arguments")])?;
        self.inner().draw_primitives_indirect(primitive, &buffer, offset)
    }

    /// `drawIndexedPrimitives:indexType:indexBuffer:indexBufferLength:indirectBuffer:`. The length
    /// must lie inside the index buffer; it does not further limit what the draw reads.
    pub fn draw_indexed_primitives_indirect(&mut self, primitive: PrimitiveType, index_type: IndexType, index_buffer: u64, index_buffer_length: usize, arguments: u64) -> Result<()> {
        let (indices, index_offset) = buffer_at(index_buffer)?;
        if index_offset.checked_add(index_buffer_length).map_or(true, |end| end > indices.length()) {
            return invalid("the index buffer length is outside the buffer");
        }
        let (buffer, offset) = buffer_at(arguments)?;
        self.bind(vec![
            used(&indices, index_offset..index_offset + index_buffer_length, false, "index buffer"),
            used(&buffer, offset..offset + 20, false, "indirect arguments"),
        ])?;
        self.inner().draw_indexed_primitives_indirect(primitive, index_type, &indices, index_offset, &buffer, offset)
    }
}
