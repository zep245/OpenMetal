//! More of the classic API for the Objective-C layer: indirect dispatch, texture copies, base
//! vertex and instance draws, vertex textures, library queries and command buffer times.

use super::*;

#[no_mangle]
pub unsafe extern "C" fn om_encoder_set_sampler(enc: *mut ComputeCommandEncoder, sampler: *const SamplerState, index: u32) -> bool {
    check((*enc).set_sampler_state(sampler.as_ref(), index))
}

#[no_mangle]
pub unsafe extern "C" fn om_encoder_dispatch_indirect(enc: *mut ComputeCommandEncoder, arguments: *const Buffer, offset: usize, group: *const u64) -> bool {
    let g = std::slice::from_raw_parts(group, 3);
    check((*enc).dispatch_threadgroups_indirect(&*arguments, offset, Size::new(g[0], g[1], g[2])))
}

/// `region` is x, y, width, height, level, slice; `to` is slice, level, x, y.
#[no_mangle]
pub unsafe extern "C" fn om_blit_texture_region(enc: *mut BlitCommandEncoder, src: *const Texture, region: *const u32, dst: *const Texture, to: *const u32) -> bool {
    let r = std::slice::from_raw_parts(region, 6);
    let t = std::slice::from_raw_parts(to, 4);
    check((*enc).copy_from_texture(&*src, r[5], r[4], (r[0], r[1]), (r[2], r[3]), &*dst, t[0], t[1], (t[2], t[3])))
}

/// `at` is source slice and level, destination slice and level, slice count and level count.
#[no_mangle]
pub unsafe extern "C" fn om_blit_texture_images(enc: *mut BlitCommandEncoder, src: *const Texture, dst: *const Texture, at: *const u32) -> bool {
    let a = std::slice::from_raw_parts(at, 6);
    check((*enc).copy_from_texture_images(&*src, a[0], a[1], &*dst, a[2], a[3], a[4], a[5]))
}

#[no_mangle]
pub unsafe extern "C" fn om_render_draw_base_instance(enc: *mut RenderCommandEncoder, primitive: u32, start: u32, count: u32, instances: u32, base_instance: u32) -> bool {
    let Some(primitive) = primitive_type(primitive) else { return false };
    check((*enc).draw_primitives_base_instance(primitive, start, count, instances, base_instance))
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn om_render_draw_indexed_base(enc: *mut RenderCommandEncoder, primitive: u32, count: usize, index_type: u32, indices: *const Buffer, offset: usize, instances: u32, base_vertex: i32, base_instance: u32) -> bool {
    let Some(primitive) = primitive_type(primitive) else { return false };
    let index_type = if index_type == 0 { IndexType::UInt16 } else { IndexType::UInt32 };
    check((*enc).draw_indexed_primitives_base(primitive, count, index_type, &*indices, offset, instances, base_vertex, base_instance))
}

#[no_mangle]
pub unsafe extern "C" fn om_render_set_vertex_texture(enc: *mut RenderCommandEncoder, texture: *const Texture, index: u32) -> bool {
    check((*enc).set_vertex_texture(&*texture, index))
}

#[no_mangle]
pub unsafe extern "C" fn om_render_set_vertex_sampler(enc: *mut RenderCommandEncoder, sampler: *const SamplerState, index: u32) -> bool {
    check((*enc).set_vertex_sampler_state(&*sampler, index))
}

#[no_mangle]
pub unsafe extern "C" fn om_library_function_count(library: *const Library) -> usize {
    (*library).function_names().len()
}

/// Writes the name with a closing zero, cut to fit `capacity` bytes.
#[no_mangle]
pub unsafe extern "C" fn om_library_function_name(library: *const Library, index: usize, out: *mut u8, capacity: usize) {
    let names = (*library).function_names();
    let Some(name) = names.get(index) else { return };
    if capacity == 0 {
        return;
    }
    let length = name.len().min(capacity - 1);
    std::ptr::copy_nonoverlapping(name.as_ptr(), out, length);
    *out.add(length) = 0;
}

/// The values of `MTLFunctionType`.
#[no_mangle]
pub unsafe extern "C" fn om_function_type(function: *const Function) -> u32 {
    match (*function).function_type() {
        FunctionType::Vertex => 1,
        FunctionType::Fragment => 2,
        FunctionType::Kernel => 3,
    }
}

#[no_mangle]
pub unsafe extern "C" fn om_command_buffer_wait_scheduled(cb: *const CommandBuffer) {
    (*cb).wait_until_scheduled();
}

/// Kernel start and end, then GPU start and end, in seconds.
#[no_mangle]
pub unsafe extern "C" fn om_command_buffer_times(cb: *const CommandBuffer, out: *mut f64) {
    let cb = &*cb;
    let times = [cb.kernel_start_time(), cb.kernel_end_time(), cb.gpu_start_time(), cb.gpu_end_time()];
    std::ptr::copy_nonoverlapping(times.as_ptr(), out, times.len());
}
