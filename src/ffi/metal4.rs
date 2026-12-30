//! The C functions behind the Metal 4 compute classes of the Objective-C layer.
//!
//! An encoder borrows its command buffer: the caller ends the encoder before it ends or frees the
//! command buffer.

use super::*;

type Encoder = Mtl4ComputeCommandEncoder<'static>;

free!(om4_queue_free: Mtl4CommandQueue, om4_allocator_free: CommandAllocator, om4_command_buffer_free: Mtl4CommandBuffer,
      om4_table_free: ArgumentTable);

#[no_mangle]
pub unsafe extern "C" fn om4_buffer_address(buffer: *const Buffer) -> u64 {
    (*buffer).gpu_address()
}

#[no_mangle]
pub unsafe extern "C" fn om4_queue_new(device: *const Device) -> *mut Mtl4CommandQueue {
    boxed((*device).new_mtl4_command_queue())
}

#[no_mangle]
pub unsafe extern "C" fn om4_allocator_new(device: *const Device) -> *mut CommandAllocator {
    boxed((*device).new_command_allocator())
}

#[no_mangle]
pub unsafe extern "C" fn om4_allocator_reset(allocator: *const CommandAllocator) -> bool {
    check((*allocator).reset())
}

#[no_mangle]
pub unsafe extern "C" fn om4_command_buffer_new(device: *const Device) -> *mut Mtl4CommandBuffer {
    boxed((*device).new_mtl4_command_buffer())
}

#[no_mangle]
pub unsafe extern "C" fn om4_command_buffer_begin(cb: *mut Mtl4CommandBuffer, allocator: *const CommandAllocator) -> bool {
    check((*cb).begin(&*allocator))
}

#[no_mangle]
pub unsafe extern "C" fn om4_command_buffer_end(cb: *mut Mtl4CommandBuffer) -> bool {
    check((*cb).end())
}

/// Commit, and wait until the GPU thread has nothing left that it can run.
#[no_mangle]
pub unsafe extern "C" fn om4_queue_commit(device: *const Device, queue: *const Mtl4CommandQueue, buffers: *const *mut Mtl4CommandBuffer, count: usize) -> bool {
    let pointers = std::slice::from_raw_parts(buffers, count);
    if pointers.iter().enumerate().any(|(i, p)| pointers[..i].contains(p)) {
        set_error("a command buffer is in the list twice");
        return false;
    }
    let mut list: Vec<&mut Mtl4CommandBuffer> = pointers.iter().map(|&p| &mut *p).collect();
    let ok = check((*queue).commit(&mut list));
    (*device).wait_until_idle();
    ok
}

#[no_mangle]
pub unsafe extern "C" fn om4_queue_event(device: *const Device, queue: *const Mtl4CommandQueue, event: *const Event, value: u64, wait: bool) {
    if wait {
        (*queue).wait_for_event(&*event, value);
    } else {
        (*queue).signal_event(&*event, value);
    }
    (*device).wait_until_idle();
}

#[no_mangle]
pub unsafe extern "C" fn om4_event_wait(event: *const Event, value: u64, timeout_ms: u64) -> bool {
    (*event).wait_until_signaled_value(value, timeout_ms)
}

#[no_mangle]
pub unsafe extern "C" fn om4_table_new(device: *const Device, max_buffers: u32) -> *mut ArgumentTable {
    let descriptor = ArgumentTableDescriptor { max_buffer_bind_count: max_buffers, ..Default::default() };
    or_null((*device).new_argument_table(&descriptor))
}

#[no_mangle]
pub unsafe extern "C" fn om4_table_set_address(table: *const ArgumentTable, address: u64, index: u32) -> bool {
    check((*table).set_address(address, index))
}

#[no_mangle]
pub unsafe extern "C" fn om4_encoder_new(cb: *mut Mtl4CommandBuffer) -> *mut Encoder {
    let cb: &'static mut Mtl4CommandBuffer = &mut *cb;
    or_null(cb.compute_command_encoder())
}

#[no_mangle]
pub unsafe extern "C" fn om4_encoder_end(encoder: *mut Encoder) {
    (*Box::from_raw(encoder)).end_encoding();
}

#[no_mangle]
pub unsafe extern "C" fn om4_encoder_set_pipeline(encoder: *mut Encoder, pipeline: *const ComputePipelineState) {
    (*encoder).set_compute_pipeline_state(&*pipeline);
}

#[no_mangle]
pub unsafe extern "C" fn om4_encoder_set_table(encoder: *mut Encoder, table: *const ArgumentTable) {
    (*encoder).set_argument_table(&*table);
}

#[no_mangle]
pub unsafe extern "C" fn om4_encoder_set_threadgroup_memory(encoder: *mut Encoder, length: usize, index: u32) -> bool {
    check((*encoder).set_threadgroup_memory_length(length, index))
}

/// `grid` and `group` point at three values: width, height, depth.
#[no_mangle]
pub unsafe extern "C" fn om4_encoder_dispatch(encoder: *mut Encoder, grid: *const u64, group: *const u64, in_threadgroups: bool) -> bool {
    let size = |p: *const u64| Size::new(*p, *p.add(1), *p.add(2));
    if in_threadgroups {
        check((*encoder).dispatch_threadgroups(size(grid), size(group)))
    } else {
        check((*encoder).dispatch_threads(size(grid), size(group)))
    }
}

#[no_mangle]
pub unsafe extern "C" fn om4_encoder_dispatch_indirect(encoder: *mut Encoder, arguments: u64, group: *const u64) -> bool {
    let group = Size::new(*group, *group.add(1), *group.add(2));
    check((*encoder).dispatch_threadgroups_indirect(arguments, group))
}

#[no_mangle]
pub unsafe extern "C" fn om4_encoder_copy(encoder: *mut Encoder, src: *const Buffer, src_offset: usize, dst: *const Buffer, dst_offset: usize, size: usize) -> bool {
    check((*encoder).copy_buffer(&*src, src_offset, &*dst, dst_offset, size))
}

#[no_mangle]
pub unsafe extern "C" fn om4_encoder_fill(encoder: *mut Encoder, buffer: *const Buffer, start: usize, length: usize, value: u8) -> bool {
    check((*encoder).fill_buffer(&*buffer, start..start.saturating_add(length), value))
}

/// The stages named by `MTLStages` bits, as far as they exist here.
fn stages(bits: u64) -> Option<Stages> {
    let known = [(1, Stages::VERTEX), (2, Stages::FRAGMENT), (1 << 27, Stages::DISPATCH), (1 << 28, Stages::BLIT)];
    known.iter().filter(|(bit, _)| bits & bit != 0).map(|&(_, s)| s).reduce(|a, b| a | b)
}

/// `kind`: 0 between commands of the encoder, 1 after earlier work on the queue, 2 before later
/// work on the queue.
#[no_mangle]
pub unsafe extern "C" fn om4_encoder_barrier(encoder: *mut Encoder, kind: u32, after: u64, before: u64) -> bool {
    let (Some(after), Some(before)) = (stages(after), stages(before)) else {
        set_error("a barrier names no known stage");
        return false;
    };
    let encoder = &mut *encoder;
    check(match kind {
        0 => encoder.barrier_after_encoder_stages(after, before),
        1 => encoder.barrier_after_queue_stages(after, before),
        _ => encoder.barrier_after_stages(after, before),
    })
}

// ------------------------------------------------------------------ texture copies

/// `region` as in `om_blit_buffer_to_texture`.
#[no_mangle]
pub unsafe extern "C" fn om4_encoder_buffer_to_texture(encoder: *mut Encoder, src: *const Buffer, offset: usize, bytes_per_row: usize, dst: *const Texture, region: *const u32) -> bool {
    let r = std::slice::from_raw_parts(region, 6);
    check((*encoder).copy_from_buffer_to_texture(&*src, offset, bytes_per_row, (r[2], r[3]), &*dst, r[5], r[4], (r[0], r[1])))
}

#[no_mangle]
pub unsafe extern "C" fn om4_encoder_texture_to_buffer(encoder: *mut Encoder, src: *const Texture, region: *const u32, dst: *const Buffer, offset: usize, bytes_per_row: usize) -> bool {
    let r = std::slice::from_raw_parts(region, 6);
    check((*encoder).copy_from_texture_to_buffer(&*src, r[5], r[4], (r[0], r[1]), (r[2], r[3]), &*dst, offset, bytes_per_row))
}

#[no_mangle]
pub unsafe extern "C" fn om4_encoder_texture(encoder: *mut Encoder, src: *const Texture, dst: *const Texture) -> bool {
    check((*encoder).copy_from_texture_to_texture(&*src, &*dst))
}

#[no_mangle]
pub unsafe extern "C" fn om4_encoder_mipmaps(encoder: *mut Encoder, texture: *const Texture) -> bool {
    check((*encoder).generate_mipmaps(&*texture))
}

// ------------------------------------------------------------------ render encoder

type Render = Mtl4RenderCommandEncoder<'static>;

#[no_mangle]
pub unsafe extern "C" fn om4_render_new(cb: *mut Mtl4CommandBuffer, pass: *const RenderPassDescriptor) -> *mut Render {
    let cb: &'static mut Mtl4CommandBuffer = &mut *cb;
    or_null(cb.render_command_encoder(&*pass))
}

#[no_mangle]
pub unsafe extern "C" fn om4_render_end(encoder: *mut Render) {
    (*Box::from_raw(encoder)).end_encoding();
}

#[no_mangle]
pub unsafe extern "C" fn om4_render_set_pipeline(encoder: *mut Render, pipeline: *const RenderPipelineState) {
    (*encoder).set_render_pipeline_state(&*pipeline);
}

/// `bits` is Apple's `MTLRenderStages`: 1 vertex, 2 fragment.
#[no_mangle]
pub unsafe extern "C" fn om4_render_set_table(encoder: *mut Render, table: *const ArgumentTable, bits: u64) {
    let stages = match bits & 3 {
        1 => RenderStages::Vertex,
        2 => RenderStages::Fragment,
        3 => RenderStages::VertexAndFragment,
        _ => return,
    };
    (*encoder).set_argument_table(&*table, stages);
}

#[no_mangle]
pub unsafe extern "C" fn om4_render_draw(encoder: *mut Render, primitive: u32, start: u32, count: u32, instances: u32, base_instance: u32) -> bool {
    let Some(primitive) = primitive_type(primitive) else { return false };
    check((*encoder).draw_primitives_base_instance(primitive, start, count, instances, base_instance))
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn om4_render_draw_indexed(encoder: *mut Render, primitive: u32, count: usize, index_type: u32, indices: u64, length: usize, instances: u32, base_vertex: i32, base_instance: u32) -> bool {
    let Some(primitive) = primitive_type(primitive) else { return false };
    let index_type = if index_type == 0 { IndexType::UInt16 } else { IndexType::UInt32 };
    check((*encoder).draw_indexed_primitives_base(primitive, count, index_type, indices, length, instances, base_vertex, base_instance))
}

#[no_mangle]
pub unsafe extern "C" fn om4_render_draw_indirect(encoder: *mut Render, primitive: u32, arguments: u64) -> bool {
    let Some(primitive) = primitive_type(primitive) else { return false };
    check((*encoder).draw_primitives_indirect(primitive, arguments))
}

#[no_mangle]
pub unsafe extern "C" fn om4_render_draw_indexed_indirect(encoder: *mut Render, primitive: u32, index_type: u32, indices: u64, length: usize, arguments: u64) -> bool {
    let Some(primitive) = primitive_type(primitive) else { return false };
    let index_type = if index_type == 0 { IndexType::UInt16 } else { IndexType::UInt32 };
    check((*encoder).draw_indexed_primitives_indirect(primitive, index_type, indices, length, arguments))
}

#[no_mangle]
pub unsafe extern "C" fn om4_render_set_depth_state(encoder: *mut Render, state: *const DepthStencilState) {
    (*encoder).set_depth_stencil_state(&*state);
}

#[no_mangle]
pub unsafe extern "C" fn om4_render_set_cull_mode(encoder: *mut Render, mode: u32) {
    (*encoder).set_cull_mode(match mode {
        1 => CullMode::Front,
        2 => CullMode::Back,
        _ => CullMode::None,
    });
}

#[no_mangle]
pub unsafe extern "C" fn om4_render_set_winding(encoder: *mut Render, winding: u32) {
    (*encoder).set_front_facing_winding(if winding == 1 { Winding::CounterClockwise } else { Winding::Clockwise });
}

#[no_mangle]
pub unsafe extern "C" fn om4_render_set_viewport(encoder: *mut Render, origin_x: f64, origin_y: f64, width: f64, height: f64, znear: f64, zfar: f64) {
    (*encoder).set_viewport(Viewport { origin_x, origin_y, width, height, znear, zfar });
}

#[no_mangle]
pub unsafe extern "C" fn om4_render_set_scissor(encoder: *mut Render, x: u32, y: u32, width: u32, height: u32) -> bool {
    check((*encoder).set_scissor_rect(x, y, width, height))
}

#[no_mangle]
pub unsafe extern "C" fn om4_render_set_blend_color(encoder: *mut Render, red: f32, green: f32, blue: f32, alpha: f32) {
    (*encoder).set_blend_color(red, green, blue, alpha);
}

#[no_mangle]
pub unsafe extern "C" fn om4_render_set_stencil_reference(encoder: *mut Render, front: u32, back: u32) {
    (*encoder).set_stencil_reference_values(front, back);
}

#[no_mangle]
pub unsafe extern "C" fn om4_render_set_fill_mode(encoder: *mut Render, mode: u32) {
    (*encoder).set_triangle_fill_mode(if mode == 1 { TriangleFillMode::Lines } else { TriangleFillMode::Fill });
}

#[no_mangle]
pub unsafe extern "C" fn om4_render_set_depth_clip(encoder: *mut Render, mode: u32) {
    (*encoder).set_depth_clip_mode(if mode == 1 { DepthClipMode::Clamp } else { DepthClipMode::Clip });
}

#[no_mangle]
pub unsafe extern "C" fn om4_render_set_depth_bias(encoder: *mut Render, bias: f32, slope: f32, clamp: f32) {
    (*encoder).set_depth_bias(bias, slope, clamp);
}

#[no_mangle]
pub unsafe extern "C" fn om4_render_set_visibility(encoder: *mut Render, mode: u32, offset: usize) -> bool {
    let mode = match mode {
        1 => VisibilityResultMode::Boolean,
        2 => VisibilityResultMode::Counting,
        _ => VisibilityResultMode::Disabled,
    };
    check((*encoder).set_visibility_result_mode(mode, offset))
}

/// `kind` as in `om4_encoder_barrier`.
#[no_mangle]
pub unsafe extern "C" fn om4_render_barrier(encoder: *mut Render, kind: u32, after: u64, before: u64) -> bool {
    let (Some(after), Some(before)) = (stages(after), stages(before)) else {
        set_error("a barrier names no known stage");
        return false;
    };
    let encoder = &mut *encoder;
    check(match kind {
        0 => encoder.barrier_after_encoder_stages(after, before),
        1 => encoder.barrier_after_queue_stages(after, before),
        _ => encoder.barrier_after_stages(after, before),
    })
}

// ------------------------------------------------------------------ regioned texture copies

/// `region` as in `om_blit_buffer_to_texture`; `to` is slice, level, x, y.
#[no_mangle]
pub unsafe extern "C" fn om4_encoder_texture_region(encoder: *mut Encoder, src: *const Texture, region: *const u32, dst: *const Texture, to: *const u32) -> bool {
    let r = std::slice::from_raw_parts(region, 6);
    let t = std::slice::from_raw_parts(to, 4);
    check((*encoder).copy_from_texture(&*src, r[5], r[4], (r[0], r[1]), (r[2], r[3]), &*dst, t[0], t[1], (t[2], t[3])))
}

/// `at` is source slice and level, destination slice and level, slice count and level count.
#[no_mangle]
pub unsafe extern "C" fn om4_encoder_texture_images(encoder: *mut Encoder, src: *const Texture, dst: *const Texture, at: *const u32) -> bool {
    let a = std::slice::from_raw_parts(at, 6);
    check((*encoder).copy_from_texture_images(&*src, a[0], a[1], &*dst, a[2], a[3], a[4], a[5]))
}

// ------------------------------------------------------------------ fences

#[no_mangle]
pub unsafe extern "C" fn om4_encoder_fence(encoder: *mut Encoder, fence: *const Fence, bits: u64, wait: bool) -> bool {
    let Some(stages) = stages(bits) else {
        set_error("a fence call names no known stage");
        return false;
    };
    let encoder = &mut *encoder;
    check(if wait { encoder.wait_for_fence(&*fence, stages) } else { encoder.update_fence(&*fence, stages) })
}

#[no_mangle]
pub unsafe extern "C" fn om4_render_fence(encoder: *mut Render, fence: *const Fence, bits: u64, wait: bool) -> bool {
    let Some(stages) = stages(bits) else {
        set_error("a fence call names no known stage");
        return false;
    };
    let encoder = &mut *encoder;
    check(if wait { encoder.wait_for_fence(&*fence, stages) } else { encoder.update_fence(&*fence, stages) })
}

// ------------------------------------------------------------------ counter heaps

free!(om4_counter_heap_free: CounterHeap);

#[no_mangle]
pub unsafe extern "C" fn om4_counter_heap_new(device: *const Device, count: usize) -> *mut CounterHeap {
    or_null((*device).new_counter_heap(count))
}

#[no_mangle]
pub unsafe extern "C" fn om4_counter_heap_invalidate(heap: *const CounterHeap, start: usize, length: usize) -> bool {
    check((*heap).invalidate_counter_range(start..start.saturating_add(length)))
}

/// Writes `length` values to `out`.
#[no_mangle]
pub unsafe extern "C" fn om4_counter_heap_resolve(heap: *const CounterHeap, start: usize, length: usize, out: *mut u64) -> bool {
    match (*heap).resolve_counter_range(start..start.saturating_add(length)) {
        Ok(values) => {
            std::ptr::copy_nonoverlapping(values.as_ptr(), out, values.len());
            true
        }
        Err(e) => {
            set_error(e);
            false
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn om4_command_buffer_timestamp(cb: *mut Mtl4CommandBuffer, heap: *const CounterHeap, index: usize) -> bool {
    check((*cb).write_timestamp(&*heap, index))
}

#[no_mangle]
pub unsafe extern "C" fn om4_command_buffer_resolve(cb: *mut Mtl4CommandBuffer, heap: *const CounterHeap, start: usize, length: usize, address: u64) -> bool {
    check((*cb).resolve_counter_heap(&*heap, start..start.saturating_add(length), address))
}

#[no_mangle]
pub unsafe extern "C" fn om4_encoder_timestamp(encoder: *mut Encoder, heap: *const CounterHeap, index: usize) -> bool {
    check((*encoder).write_timestamp(&*heap, index))
}

#[no_mangle]
pub unsafe extern "C" fn om4_render_timestamp(encoder: *mut Render, heap: *const CounterHeap, index: usize) -> bool {
    check((*encoder).write_timestamp(&*heap, index))
}
