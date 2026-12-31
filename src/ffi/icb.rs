//! Indirect command buffers for the Objective-C layer.

use super::*;

free!(om_icb_free: IndirectCommandBuffer, om_icb_compute_free: IndirectComputeCommand, om_icb_render_free: IndirectRenderCommand);

/// `types` holds `MTLIndirectCommandType` bits and `flags` inherit pipeline state (1) and inherit
/// buffers (2). `binds` is the vertex, fragment and kernel buffer counts.
#[no_mangle]
pub unsafe extern "C" fn om_icb_new(device: *const Device, types: u64, flags: u32, binds: *const u32, count: usize) -> *mut IndirectCommandBuffer {
    // patches and mesh commands are not supported
    if types & !(1 | 2 | 32 | 64) != 0 {
        set_error("only draw, indexed draw and concurrent dispatch commands are supported");
        return null_mut();
    }
    let binds = std::slice::from_raw_parts(binds, 3);
    or_null((*device).new_indirect_command_buffer(
        &IndirectCommandBufferDescriptor {
            command_types: IndirectCommandTypes { draw: types & 1 != 0, draw_indexed: types & 2 != 0, concurrent_dispatch: types & (32 | 64) != 0 },
            inherit_pipeline_state: flags & 1 != 0,
            inherit_buffers: flags & 2 != 0,
            max_vertex_buffer_bind_count: binds[0],
            max_fragment_buffer_bind_count: binds[1],
            max_kernel_buffer_bind_count: binds[2],
        },
        count,
    ))
}

#[no_mangle]
pub unsafe extern "C" fn om_icb_size(icb: *const IndirectCommandBuffer) -> usize {
    (*icb).size()
}

#[no_mangle]
pub unsafe extern "C" fn om_icb_reset(icb: *const IndirectCommandBuffer, start: usize, length: usize) -> bool {
    check((*icb).reset(start..start.saturating_add(length)))
}

#[no_mangle]
pub unsafe extern "C" fn om_icb_compute(icb: *const IndirectCommandBuffer, index: usize) -> *mut IndirectComputeCommand {
    or_null((*icb).indirect_compute_command(index))
}

#[no_mangle]
pub unsafe extern "C" fn om_icb_render(icb: *const IndirectCommandBuffer, index: usize) -> *mut IndirectRenderCommand {
    or_null((*icb).indirect_render_command(index))
}

#[no_mangle]
pub unsafe extern "C" fn om_icb_compute_pipeline(command: *mut IndirectComputeCommand, pipeline: *const ComputePipelineState) -> bool {
    check((*command).set_compute_pipeline_state(&*pipeline))
}

#[no_mangle]
pub unsafe extern "C" fn om_icb_compute_buffer(command: *mut IndirectComputeCommand, buffer: *const Buffer, offset: usize, index: u32) -> bool {
    check((*command).set_kernel_buffer(&*buffer, offset, index))
}

#[no_mangle]
pub unsafe extern "C" fn om_icb_compute_memory(command: *mut IndirectComputeCommand, length: usize, index: u32) -> bool {
    check((*command).set_threadgroup_memory_length(length, index))
}

/// `sizes` is the grid, then the threadgroup; `threads` says which kind of grid it is.
#[no_mangle]
pub unsafe extern "C" fn om_icb_compute_dispatch(command: *mut IndirectComputeCommand, sizes: *const u64, threads: bool) -> bool {
    let s = std::slice::from_raw_parts(sizes, 6);
    let (grid, group) = (Size::new(s[0], s[1], s[2]), Size::new(s[3], s[4], s[5]));
    let command = &mut *command;
    check(if threads { command.concurrent_dispatch_threads(grid, group) } else { command.concurrent_dispatch_threadgroups(grid, group) })
}

#[no_mangle]
pub unsafe extern "C" fn om_icb_compute_reset(command: *mut IndirectComputeCommand) {
    (*command).reset();
}

#[no_mangle]
pub unsafe extern "C" fn om_icb_render_pipeline(command: *mut IndirectRenderCommand, pipeline: *const RenderPipelineState) -> bool {
    check((*command).set_render_pipeline_state(&*pipeline))
}

#[no_mangle]
pub unsafe extern "C" fn om_icb_render_buffer(command: *mut IndirectRenderCommand, buffer: *const Buffer, offset: usize, index: u32, fragment: bool) -> bool {
    let command = &mut *command;
    check(if fragment { command.set_fragment_buffer(&*buffer, offset, index) } else { command.set_vertex_buffer(&*buffer, offset, index) })
}

#[no_mangle]
pub unsafe extern "C" fn om_icb_render_draw(command: *mut IndirectRenderCommand, primitive: u32, start: u32, count: u32, instances: u32, base_instance: u32) -> bool {
    let Some(primitive) = primitive_type(primitive) else { return false };
    check((*command).draw_primitives(primitive, start, count, instances, base_instance))
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn om_icb_render_draw_indexed(command: *mut IndirectRenderCommand, primitive: u32, count: usize, index_type: u32, indices: *const Buffer, offset: usize, instances: u32, base_vertex: i32, base_instance: u32) -> bool {
    let Some(primitive) = primitive_type(primitive) else { return false };
    let index_type = if index_type == 0 { IndexType::UInt16 } else { IndexType::UInt32 };
    check((*command).draw_indexed_primitives(primitive, count, index_type, &*indices, offset, instances, base_vertex, base_instance))
}

#[no_mangle]
pub unsafe extern "C" fn om_icb_render_reset(command: *mut IndirectRenderCommand) {
    (*command).reset();
}

#[no_mangle]
pub unsafe extern "C" fn om_encoder_execute(encoder: *mut ComputeCommandEncoder, icb: *const IndirectCommandBuffer, start: usize, length: usize) -> bool {
    check((*encoder).execute_commands_in_buffer(&*icb, start..start.saturating_add(length)))
}

#[no_mangle]
pub unsafe extern "C" fn om_encoder_execute_indirect(encoder: *mut ComputeCommandEncoder, icb: *const IndirectCommandBuffer, range: *const Buffer, offset: usize) -> bool {
    check((*encoder).execute_commands_in_buffer_indirect(&*icb, &*range, offset))
}

#[no_mangle]
pub unsafe extern "C" fn om_render_execute(encoder: *mut RenderCommandEncoder, icb: *const IndirectCommandBuffer, start: usize, length: usize) -> bool {
    check((*encoder).execute_commands_in_buffer(&*icb, start..start.saturating_add(length)))
}

#[no_mangle]
pub unsafe extern "C" fn om_render_execute_indirect(encoder: *mut RenderCommandEncoder, icb: *const IndirectCommandBuffer, range: *const Buffer, offset: usize) -> bool {
    check((*encoder).execute_commands_in_buffer_indirect(&*icb, &*range, offset))
}

#[no_mangle]
pub unsafe extern "C" fn om_blit_reset_commands(encoder: *mut BlitCommandEncoder, icb: *const IndirectCommandBuffer, start: usize, length: usize) -> bool {
    check((*encoder).reset_commands_in_buffer(&*icb, start..start.saturating_add(length)))
}

#[no_mangle]
pub unsafe extern "C" fn om_blit_copy_commands(encoder: *mut BlitCommandEncoder, src: *const IndirectCommandBuffer, start: usize, length: usize, dst: *const IndirectCommandBuffer, index: usize) -> bool {
    check((*encoder).copy_indirect_command_buffer(&*src, start..start.saturating_add(length), &*dst, index))
}

#[no_mangle]
pub unsafe extern "C" fn om_blit_optimize_commands(encoder: *mut BlitCommandEncoder, icb: *const IndirectCommandBuffer, start: usize, length: usize) -> bool {
    check((*encoder).optimize_indirect_command_buffer(&*icb, start..start.saturating_add(length)))
}
