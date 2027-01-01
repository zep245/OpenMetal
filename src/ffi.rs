//! The C functions the Objective-C `Metal` layer (`objc/`) is built on. They are an internal
//! boundary: applications use the Metal classes, not these.
//!
//! Objects are passed as pointers that the caller frees with the matching `om_*_free`. A null
//! result means failure, and `om_last_error` then says why. Every pointer argument must be valid.

use crate::runtime::*;
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{c_char, CStr, CString};
use std::ptr::null_mut;

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

fn set_error(message: impl std::fmt::Display) {
    let text = CString::new(message.to_string().replace('\0', " ")).unwrap_or_default();
    LAST_ERROR.with(|e| *e.borrow_mut() = text);
}

fn boxed<T>(value: T) -> *mut T {
    Box::into_raw(Box::new(value))
}

fn or_null<T, E: std::fmt::Display>(result: std::result::Result<T, E>) -> *mut T {
    match result {
        Ok(v) => boxed(v),
        Err(e) => {
            set_error(e);
            null_mut()
        }
    }
}

fn check<E: std::fmt::Display>(result: std::result::Result<(), E>) -> bool {
    match result {
        Ok(()) => true,
        Err(e) => {
            set_error(e);
            false
        }
    }
}

macro_rules! free {
    ($($name:ident: $t:ty),*) => {$(
        #[no_mangle]
        pub unsafe extern "C" fn $name(p: *mut $t) {
            if !p.is_null() {
                drop(Box::from_raw(p));
            }
        }
    )*};
}

mod metal4;
pub use metal4::*;
mod layer;
mod classic;
mod icb;
pub use layer::*;

free!(om_device_free: Device, om_buffer_free: Buffer, om_library_free: Library, om_function_free: Function,
      om_pipeline_free: ComputePipelineState, om_queue_free: CommandQueue, om_command_buffer_free: CommandBuffer,
      om_encoder_free: ComputeCommandEncoder, om_texture_free: Texture,
      om_render_pipeline_free: RenderPipelineState, om_sampler_free: SamplerState,
      om_pipeline_desc_free: RenderPipelineDescriptor, om_pass_free: RenderPassDescriptor, om_depth_state_free: DepthStencilState,
      om_fence_free: Fence, om_event_free: Event, om_heap_free: Heap);

/// The message of the last failure on this thread.
#[no_mangle]
pub extern "C" fn om_last_error() -> *const c_char {
    LAST_ERROR.with(|e| e.borrow().as_ptr())
}

#[no_mangle]
pub extern "C" fn om_device_create() -> *mut Device {
    boxed(Device::system_default())
}

#[no_mangle]
pub unsafe extern "C" fn om_buffer_new(device: *const Device, length: usize) -> *mut Buffer {
    or_null((*device).new_buffer(length, StorageMode::Shared))
}

#[no_mangle]
pub unsafe extern "C" fn om_buffer_write(buffer: *const Buffer, bytes: *const u8, length: usize) -> bool {
    check((*buffer).write_bytes(0, std::slice::from_raw_parts(bytes, length)))
}

#[no_mangle]
pub unsafe extern "C" fn om_buffer_read(buffer: *const Buffer, out: *mut u8, length: usize) -> bool {
    check((*buffer).read_bytes(0, length).map(|b| std::ptr::copy_nonoverlapping(b.as_ptr(), out, b.len())))
}

#[no_mangle]
pub unsafe extern "C" fn om_library_new(device: *const Device, data: *const u8, length: usize) -> *mut Library {
    or_null((*device).new_library_with_data(std::slice::from_raw_parts(data, length)))
}

#[no_mangle]
pub unsafe extern "C" fn om_function_new(library: *const Library, name: *const c_char) -> *mut Function {
    let name = CStr::from_ptr(name).to_string_lossy();
    match (*library).new_function(&name) {
        Some(f) => boxed(f),
        None => {
            set_error(format!("no function named '{name}'"));
            null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn om_pipeline_new(device: *const Device, function: *const Function) -> *mut ComputePipelineState {
    or_null((*device).new_compute_pipeline_state(&*function))
}

#[no_mangle]
pub unsafe extern "C" fn om_pipeline_max_threads(pipeline: *const ComputePipelineState) -> u64 {
    (*pipeline).max_total_threads_per_threadgroup()
}

#[no_mangle]
pub unsafe extern "C" fn om_pipeline_execution_width(pipeline: *const ComputePipelineState) -> u64 {
    (*pipeline).thread_execution_width()
}

#[no_mangle]
pub unsafe extern "C" fn om_queue_new(device: *const Device) -> *mut CommandQueue {
    boxed((*device).new_command_queue())
}

#[no_mangle]
pub unsafe extern "C" fn om_command_buffer_new(queue: *const CommandQueue) -> *mut CommandBuffer {
    boxed((*queue).new_command_buffer())
}

#[no_mangle]
pub unsafe extern "C" fn om_encoder_new(cb: *const CommandBuffer) -> *mut ComputeCommandEncoder {
    or_null((*cb).new_compute_command_encoder())
}

#[no_mangle]
pub unsafe extern "C" fn om_encoder_set_pipeline(enc: *mut ComputeCommandEncoder, pipeline: *const ComputePipelineState) {
    (*enc).set_compute_pipeline_state(&*pipeline);
}

/// `buffer` may be null to unbind.
#[no_mangle]
pub unsafe extern "C" fn om_encoder_set_buffer(enc: *mut ComputeCommandEncoder, buffer: *const Buffer, offset: usize, index: u32) -> bool {
    check((*enc).set_buffer(buffer.as_ref(), offset, index))
}

#[no_mangle]
pub unsafe extern "C" fn om_encoder_set_bytes(enc: *mut ComputeCommandEncoder, bytes: *const u8, length: usize, index: u32) -> bool {
    check((*enc).set_bytes(std::slice::from_raw_parts(bytes, length), index))
}

/// `grid` and `group` point at three values: width, height, depth.
#[no_mangle]
pub unsafe extern "C" fn om_encoder_dispatch(enc: *mut ComputeCommandEncoder, grid: *const u64, group: *const u64, in_threadgroups: bool) -> bool {
    let size = |p: *const u64| Size::new(*p, *p.add(1), *p.add(2));
    if in_threadgroups {
        check((*enc).dispatch_threadgroups(size(grid), size(group)))
    } else {
        check((*enc).dispatch_threads(size(grid), size(group)))
    }
}

/// Ends the encoder and frees it.
#[no_mangle]
pub unsafe extern "C" fn om_encoder_end(enc: *mut ComputeCommandEncoder) {
    (*Box::from_raw(enc)).end_encoding();
}

/// 0 while it waits for an event, 1 when it has completed, 2 when it has failed.
#[no_mangle]
pub unsafe extern "C" fn om_command_buffer_state(cb: *const CommandBuffer) -> u32 {
    let cb = &*cb;
    match cb.status() {
        CommandBufferStatus::Completed => 1,
        CommandBufferStatus::Error => {
            match cb.error() {
                Some(e) => set_error(e),
                None => set_error("the command buffer did not complete"),
            }
            2
        }
        _ => 0,
    }
}

/// Start the command buffer. It runs before this returns, unless it has to wait for an event:
/// the Objective-C layer copies buffer contents back right after, so it waits for the GPU thread.
#[no_mangle]
pub unsafe extern "C" fn om_command_buffer_commit(cb: *const CommandBuffer) {
    (*cb).commit();
    (*cb).device().wait_until_idle();
}

#[no_mangle]
pub unsafe extern "C" fn om_command_buffer_wait(cb: *const CommandBuffer) {
    (*cb).wait_until_completed();
}

// ------------------------------------------------------------------ textures

/// Apple's `MTLPixelFormat` number.
fn pixel_format(format: u32) -> Option<PixelFormat> {
    let format = match format {
        10 => PixelFormat::R8Unorm,
        12 => PixelFormat::R8Snorm,
        13 => PixelFormat::R8Uint,
        14 => PixelFormat::R8Sint,
        20 => PixelFormat::R16Unorm,
        23 => PixelFormat::R16Uint,
        24 => PixelFormat::R16Sint,
        25 => PixelFormat::R16Float,
        30 => PixelFormat::Rg8Unorm,
        32 => PixelFormat::Rg8Snorm,
        33 => PixelFormat::Rg8Uint,
        34 => PixelFormat::Rg8Sint,
        53 => PixelFormat::R32Uint,
        54 => PixelFormat::R32Sint,
        55 => PixelFormat::R32Float,
        60 => PixelFormat::Rg16Unorm,
        63 => PixelFormat::Rg16Uint,
        64 => PixelFormat::Rg16Sint,
        65 => PixelFormat::Rg16Float,
        70 => PixelFormat::Rgba8Unorm,
        71 => PixelFormat::Rgba8UnormSrgb,
        72 => PixelFormat::Rgba8Snorm,
        73 => PixelFormat::Rgba8Uint,
        74 => PixelFormat::Rgba8Sint,
        80 => PixelFormat::Bgra8Unorm,
        81 => PixelFormat::Bgra8UnormSrgb,
        90 => PixelFormat::Rgb10A2Unorm,
        103 => PixelFormat::Rg32Uint,
        104 => PixelFormat::Rg32Sint,
        105 => PixelFormat::Rg32Float,
        110 => PixelFormat::Rgba16Unorm,
        113 => PixelFormat::Rgba16Uint,
        114 => PixelFormat::Rgba16Sint,
        115 => PixelFormat::Rgba16Float,
        123 => PixelFormat::Rgba32Uint,
        124 => PixelFormat::Rgba32Sint,
        125 => PixelFormat::Rgba32Float,
        252 => PixelFormat::Depth32Float,
        253 => PixelFormat::Stencil8,
        other => {
            set_error(format!("pixel format {other} is not supported by this interface yet"));
            return None;
        }
    };
    Some(format)
}

/// `layers` is 6 for a cube map. `samples` above 1 makes a multisample texture.
#[no_mangle]
pub unsafe extern "C" fn om_texture_new(device: *const Device, format: u32, width: u32, height: u32, layers: u32, levels: u32, samples: u32) -> *mut Texture {
    let Some(format) = pixel_format(format) else { return null_mut() };
    if samples > 1 {
        or_null((*device).new_texture_2d_multisample(format, width, height, samples))
    } else {
        or_null((*device).new_texture_2d_array(format, width, height, layers, levels))
    }
}

/// Replace all pixels of one mip level; `length` must be its exact size, rows packed.
#[no_mangle]
pub unsafe extern "C" fn om_texture_write(texture: *const Texture, level: u32, slice: u32, bytes: *const u8, length: usize) -> bool {
    check((*texture).replace_image(level, slice, std::slice::from_raw_parts(bytes, length)))
}

/// Copy all pixels of one mip level to `out`, which must be exactly their size.
#[no_mangle]
pub unsafe extern "C" fn om_texture_read(texture: *const Texture, level: u32, slice: u32, out: *mut u8, length: usize) -> bool {
    match (*texture).get_image(level, slice) {
        Ok(bytes) if bytes.len() == length => {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), out, length);
            true
        }
        Ok(_) => {
            set_error("the size does not match the texture");
            false
        }
        Err(e) => {
            set_error(e);
            false
        }
    }
}

/// `texture` may be null to unbind.
#[no_mangle]
pub unsafe extern "C" fn om_encoder_set_texture(enc: *mut ComputeCommandEncoder, texture: *const Texture, index: u32) -> bool {
    check((*enc).set_texture(texture.as_ref(), index))
}

#[no_mangle]
pub unsafe extern "C" fn om_encoder_set_threadgroup_memory(enc: *mut ComputeCommandEncoder, length: usize, index: u32) -> bool {
    check((*enc).set_threadgroup_memory_length(length, index))
}

// ---------------------------------------------------------------------- blit

#[no_mangle]
pub unsafe extern "C" fn om_blit_new(cb: *const CommandBuffer) -> *mut BlitCommandEncoder {
    or_null((*cb).new_blit_command_encoder())
}

#[no_mangle]
pub unsafe extern "C" fn om_blit_copy(enc: *mut BlitCommandEncoder, src: *const Buffer, src_offset: usize, dst: *const Buffer, dst_offset: usize, size: usize) -> bool {
    check((*enc).copy_from_buffer(&*src, src_offset, &*dst, dst_offset, size))
}

#[no_mangle]
pub unsafe extern "C" fn om_blit_fill(enc: *mut BlitCommandEncoder, buffer: *const Buffer, start: usize, length: usize, value: u8) -> bool {
    check((*enc).fill_buffer(&*buffer, start, length, value))
}

/// Ends the encoder and frees it.
#[no_mangle]
pub unsafe extern "C" fn om_blit_end(enc: *mut BlitCommandEncoder) {
    (*Box::from_raw(enc)).end_encoding();
}

// -------------------------------------------------------------------- render

/// The most colour attachments, vertex attributes or buffer slots this layer accepts.
const MAX_SLOTS: u32 = 31;

#[no_mangle]
pub unsafe extern "C" fn om_pipeline_desc_new(vertex: *const Function, fragment: *const Function) -> *mut RenderPipelineDescriptor {
    boxed(RenderPipelineDescriptor { vertex_function: Some((*vertex).clone()), fragment_function: Some((*fragment).clone()), ..Default::default() })
}

fn blend_factor(v: u32) -> Option<BlendFactor> {
    use BlendFactor::*;
    // in Apple's numbering order
    [Zero, One, SourceColor, OneMinusSourceColor, SourceAlpha, OneMinusSourceAlpha, DestinationColor,
     OneMinusDestinationColor, DestinationAlpha, OneMinusDestinationAlpha, SourceAlphaSaturated,
     BlendColor, OneMinusBlendColor, BlendAlpha, OneMinusBlendAlpha].get(v as usize).copied()
}

fn blend_operation(v: u32) -> Option<BlendOperation> {
    use BlendOperation::*;
    [Add, Subtract, ReverseSubtract, Min, Max].get(v as usize).copied()
}

/// `state` is nine values: blending on, then source RGB, destination RGB, RGB operation, source
/// alpha, destination alpha, alpha operation (Apple's numbers), then Apple's write mask.
#[no_mangle]
pub unsafe extern "C" fn om_pipeline_desc_color(d: *mut RenderPipelineDescriptor, index: u32, state: *const u32) -> bool {
    let s = std::slice::from_raw_parts(state, 8);
    let parts = (blend_factor(s[1]), blend_factor(s[2]), blend_operation(s[3]), blend_factor(s[4]), blend_factor(s[5]), blend_operation(s[6]));
    let (Some(src_rgb), Some(dst_rgb), Some(op_rgb), Some(src_a), Some(dst_a), Some(op_a)) = parts else {
        set_error("this blend factor or operation is not supported yet");
        return false;
    };
    if index >= 8 {
        set_error("a pipeline has at most 8 colour attachments");
        return false;
    }
    let colors = &mut (*d).color_attachments;
    while colors.len() <= index as usize {
        colors.push(Default::default());
    }
    let mask = s[7];
    colors[index as usize] = RenderPipelineColorAttachmentDescriptor {
        blending_enabled: s[0] != 0,
        source_rgb_blend_factor: src_rgb,
        destination_rgb_blend_factor: dst_rgb,
        rgb_blend_operation: op_rgb,
        source_alpha_blend_factor: src_a,
        destination_alpha_blend_factor: dst_a,
        alpha_blend_operation: op_a,
        write_mask: [mask & 8 != 0, mask & 4 != 0, mask & 2 != 0, mask & 1 != 0],
    };
    true
}

fn vertex_descriptor(d: &mut RenderPipelineDescriptor) -> &mut VertexDescriptor {
    d.vertex_descriptor.get_or_insert_with(|| VertexDescriptor { attributes: HashMap::new(), layouts: HashMap::new() })
}

#[no_mangle]
pub unsafe extern "C" fn om_pipeline_desc_attribute(d: *mut RenderPipelineDescriptor, index: u32, format: u32, offset: usize, buffer_index: u32) -> bool {
    let format = match format {
        9 => VertexFormat::UChar4Normalized,
        28 => VertexFormat::Float,
        29 => VertexFormat::Float2,
        30 => VertexFormat::Float3,
        31 => VertexFormat::Float4,
        32 => VertexFormat::Int,
        36 => VertexFormat::UInt,
        other => {
            set_error(format!("vertex format {other} is not supported by this interface yet"));
            return false;
        }
    };
    if index >= MAX_SLOTS || buffer_index >= MAX_SLOTS {
        set_error("vertex attribute or buffer index out of range");
        return false;
    }
    vertex_descriptor(&mut *d).attributes.insert(index, VertexAttributeDescriptor { format, offset, buffer_index });
    true
}

#[no_mangle]
pub unsafe extern "C" fn om_pipeline_desc_layout(d: *mut RenderPipelineDescriptor, index: u32, stride: usize, step_function: u32, step_rate: u32) -> bool {
    let step_function = match step_function {
        0 => VertexStepFunction::Constant,
        1 => VertexStepFunction::PerVertex,
        2 => VertexStepFunction::PerInstance,
        _ => {
            set_error("this vertex step function is not supported yet");
            return false;
        }
    };
    if index >= MAX_SLOTS {
        set_error("vertex buffer index out of range");
        return false;
    }
    vertex_descriptor(&mut *d).layouts.insert(index, VertexBufferLayoutDescriptor { stride, step_function, step_rate });
    true
}

#[no_mangle]
pub unsafe extern "C" fn om_render_pipeline_new(device: *const Device, d: *const RenderPipelineDescriptor) -> *mut RenderPipelineState {
    or_null((*device).new_render_pipeline_state_with_descriptor(&*d))
}

/// Six values: compare function, stencil-fail, depth-fail and pass operations, read and write mask.
unsafe fn stencil(values: *const u32) -> Option<StencilDescriptor> {
    if values.is_null() {
        return None;
    }
    let v = std::slice::from_raw_parts(values, 6);
    Some(StencilDescriptor {
        stencil_compare_function: compare_function(v[0])?,
        stencil_failure_operation: stencil_operation(v[1])?,
        depth_failure_operation: stencil_operation(v[2])?,
        depth_stencil_pass_operation: stencil_operation(v[3])?,
        read_mask: v[4],
        write_mask: v[5],
    })
}

fn compare_function(v: u32) -> Option<Compare> {
    use Compare::*;
    [Never, Less, Equal, LessEqual, Greater, NotEqual, GreaterEqual, Always].get(v as usize).copied()
}

fn stencil_operation(v: u32) -> Option<StencilOperation> {
    use StencilOperation::*;
    [Keep, Zero, Replace, IncrementClamp, DecrementClamp, Invert, IncrementWrap, DecrementWrap].get(v as usize).copied()
}

/// `front` and `back` are null when that side has no stencil test.
#[no_mangle]
pub unsafe extern "C" fn om_depth_state_new(device: *const Device, compare: u32, write: bool, front: *const u32, back: *const u32) -> *mut DepthStencilState {
    let Some(depth_compare) = compare_function(compare) else {
        set_error("unknown compare function");
        return null_mut();
    };
    let descriptor = DepthStencilDescriptor { depth_compare, depth_write_enabled: write, front_face_stencil: stencil(front), back_face_stencil: stencil(back) };
    boxed((*device).new_depth_stencil_state(&descriptor))
}

#[no_mangle]
pub extern "C" fn om_pass_new() -> *mut RenderPassDescriptor {
    boxed(RenderPassDescriptor::default())
}

/// `clear` points at four values to clear with, or is null to keep the texture's contents.
#[no_mangle]
pub unsafe extern "C" fn om_pass_color(p: *mut RenderPassDescriptor, index: u32, target: *const Texture, clear: *const f32) -> bool {
    if index >= 8 {
        set_error("a render pass has at most 8 colour attachments");
        return false;
    }
    let clear_color = (!clear.is_null()).then(|| [*clear, *clear.add(1), *clear.add(2), *clear.add(3)]);
    let colors = &mut (*p).colors;
    while colors.len() <= index as usize {
        colors.push(None);
    }
    colors[index as usize] = Some(ColorAttachment { texture: (*target).clone(), clear_color });
    true
}

#[no_mangle]
pub unsafe extern "C" fn om_pass_depth(p: *mut RenderPassDescriptor, target: *const Texture, clear: *const f32) {
    (*p).set_depth_attachment(&*target, (!clear.is_null()).then(|| *clear));
}

/// The filters are Apple's numbers (0 nearest, 1 linear), and so are the address modes
/// (0 clamp to edge, 2 repeat, 3 mirror repeat, 4 clamp to zero).
#[no_mangle]
pub unsafe extern "C" fn om_sampler_new(device: *const Device, min: u32, mag: u32, s: u32, t: u32, mip: u32, compare: u32, lod_min: f32, lod_max: f32) -> *mut SamplerState {
    let Some(compare_function) = compare_function(compare) else {
        set_error("unknown compare function");
        return null_mut();
    };
    let mip_filter = match mip {
        1 => SamplerMipFilter::Nearest,
        2 => SamplerMipFilter::Linear,
        _ => SamplerMipFilter::NotMipmapped,
    };
    let filter = |v| if v == 1 { SamplerMinMagFilter::Linear } else { SamplerMinMagFilter::Nearest };
    let address = |v| match v {
        0 => Some(SamplerAddressMode::ClampToEdge),
        2 => Some(SamplerAddressMode::Repeat),
        3 => Some(SamplerAddressMode::MirrorRepeat),
        4 => Some(SamplerAddressMode::ClampToZero),
        _ => None,
    };
    let (Some(s), Some(t)) = (address(s), address(t)) else {
        set_error("this sampler address mode is not supported yet");
        return null_mut();
    };
    let descriptor = SamplerDescriptor { min_filter: filter(min), mag_filter: filter(mag), s_address_mode: s, t_address_mode: t, mip_filter, lod_min_clamp: lod_min, lod_max_clamp: lod_max, compare_function };
    boxed((*device).new_sampler_state(&descriptor))
}

#[no_mangle]
pub unsafe extern "C" fn om_render_new(cb: *const CommandBuffer, pass: *const RenderPassDescriptor) -> *mut RenderCommandEncoder {
    or_null((*cb).new_render_command_encoder_with_descriptor(&*pass))
}

#[no_mangle]
pub unsafe extern "C" fn om_render_set_pipeline(enc: *mut RenderCommandEncoder, pipeline: *const RenderPipelineState) {
    (*enc).set_render_pipeline_state(&*pipeline);
}

#[no_mangle]
pub unsafe extern "C" fn om_render_set_buffer(enc: *mut RenderCommandEncoder, buffer: *const Buffer, offset: usize, index: u32, fragment: bool) -> bool {
    if fragment {
        check((*enc).set_fragment_buffer(&*buffer, offset, index))
    } else {
        check((*enc).set_vertex_buffer(&*buffer, offset, index))
    }
}

#[no_mangle]
pub unsafe extern "C" fn om_render_set_texture(enc: *mut RenderCommandEncoder, texture: *const Texture, index: u32) -> bool {
    check((*enc).set_fragment_texture(&*texture, index))
}

#[no_mangle]
pub unsafe extern "C" fn om_render_set_sampler(enc: *mut RenderCommandEncoder, sampler: *const SamplerState, index: u32) -> bool {
    check((*enc).set_fragment_sampler_state(&*sampler, index))
}

/// Apple's `MTLPrimitiveType` number.
fn primitive_type(primitive: u32) -> Option<PrimitiveType> {
    match primitive {
        0 => Some(PrimitiveType::Point),
        1 => Some(PrimitiveType::Line),
        2 => Some(PrimitiveType::LineStrip),
        3 => Some(PrimitiveType::Triangle),
        4 => Some(PrimitiveType::TriangleStrip),
        _ => {
            set_error("unknown primitive type");
            None
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn om_render_draw(enc: *mut RenderCommandEncoder, primitive: u32, start: u32, count: u32) -> bool {
    let Some(primitive) = primitive_type(primitive) else { return false };
    check((*enc).draw_primitives(primitive, start, count))
}

/// Ends the encoder and frees it.
#[no_mangle]
pub unsafe extern "C" fn om_render_end(enc: *mut RenderCommandEncoder) {
    (*Box::from_raw(enc)).end_encoding();
}

#[no_mangle]
pub unsafe extern "C" fn om_render_set_depth_state(enc: *mut RenderCommandEncoder, state: *const DepthStencilState) {
    (*enc).set_depth_stencil_state(&*state);
}

#[no_mangle]
pub unsafe extern "C" fn om_render_set_cull_mode(enc: *mut RenderCommandEncoder, mode: u32) {
    let mode = match mode {
        1 => CullMode::Front,
        2 => CullMode::Back,
        _ => CullMode::None,
    };
    (*enc).set_cull_mode(mode);
}

#[no_mangle]
pub unsafe extern "C" fn om_render_draw_instanced(enc: *mut RenderCommandEncoder, primitive: u32, start: u32, count: u32, instances: u32) -> bool {
    let Some(primitive) = primitive_type(primitive) else { return false };
    check((*enc).draw_primitives_instanced(primitive, start, count, instances))
}

/// `index_type` is Apple's `MTLIndexType`: 0 for 16-bit, 1 for 32-bit.
#[no_mangle]
pub unsafe extern "C" fn om_render_draw_indexed(enc: *mut RenderCommandEncoder, primitive: u32, count: usize, index_type: u32, indices: *const Buffer, offset: usize, instances: u32) -> bool {
    let Some(primitive) = primitive_type(primitive) else { return false };
    let index_type = if index_type == 0 { IndexType::UInt16 } else { IndexType::UInt32 };
    check((*enc).draw_indexed_primitives_instanced(primitive, count, index_type, &*indices, offset, instances))
}

#[no_mangle]
pub unsafe extern "C" fn om_pass_stencil(p: *mut RenderPassDescriptor, target: *const Texture, clear: *const u8) {
    (*p).set_stencil_attachment(&*target, (!clear.is_null()).then(|| *clear));
}

#[no_mangle]
pub unsafe extern "C" fn om_render_set_viewport(enc: *mut RenderCommandEncoder, origin_x: f64, origin_y: f64, width: f64, height: f64, znear: f64, zfar: f64) {
    (*enc).set_viewport(Viewport { origin_x, origin_y, width, height, znear, zfar });
}

#[no_mangle]
pub unsafe extern "C" fn om_render_set_scissor(enc: *mut RenderCommandEncoder, x: u32, y: u32, width: u32, height: u32) -> bool {
    check((*enc).set_scissor_rect(x, y, width, height))
}

#[no_mangle]
pub unsafe extern "C" fn om_render_set_blend_color(enc: *mut RenderCommandEncoder, red: f32, green: f32, blue: f32, alpha: f32) {
    (*enc).set_blend_color(red, green, blue, alpha);
}

#[no_mangle]
pub unsafe extern "C" fn om_render_set_stencil_reference(enc: *mut RenderCommandEncoder, front: u32, back: u32) {
    (*enc).set_stencil_reference_values(front, back);
}

#[no_mangle]
pub unsafe extern "C" fn om_render_set_winding(enc: *mut RenderCommandEncoder, winding: u32) {
    (*enc).set_front_facing_winding(if winding == 1 { Winding::CounterClockwise } else { Winding::Clockwise });
}

#[no_mangle]
pub unsafe extern "C" fn om_render_draw_indirect(enc: *mut RenderCommandEncoder, primitive: u32, arguments: *const Buffer, offset: usize) -> bool {
    let Some(primitive) = primitive_type(primitive) else { return false };
    check((*enc).draw_primitives_indirect(primitive, &*arguments, offset))
}

#[no_mangle]
pub unsafe extern "C" fn om_render_draw_indexed_indirect(enc: *mut RenderCommandEncoder, primitive: u32, index_type: u32, indices: *const Buffer, index_offset: usize, arguments: *const Buffer, offset: usize) -> bool {
    let Some(primitive) = primitive_type(primitive) else { return false };
    let index_type = if index_type == 0 { IndexType::UInt16 } else { IndexType::UInt32 };
    check((*enc).draw_indexed_primitives_indirect(primitive, index_type, &*indices, index_offset, &*arguments, offset))
}

/// `region` is six values: x, y, width, height, mip level, slice.
#[no_mangle]
pub unsafe extern "C" fn om_blit_buffer_to_texture(enc: *mut BlitCommandEncoder, src: *const Buffer, offset: usize, bytes_per_row: usize, dst: *const Texture, region: *const u32) -> bool {
    let r = std::slice::from_raw_parts(region, 6);
    check((*enc).copy_from_buffer_to_texture(&*src, offset, bytes_per_row, (r[2], r[3]), &*dst, r[5], r[4], (r[0], r[1])))
}

/// `region` as in `om_blit_buffer_to_texture`.
#[no_mangle]
pub unsafe extern "C" fn om_blit_texture_to_buffer(enc: *mut BlitCommandEncoder, src: *const Texture, region: *const u32, dst: *const Buffer, offset: usize, bytes_per_row: usize) -> bool {
    let r = std::slice::from_raw_parts(region, 6);
    check((*enc).copy_from_texture_to_buffer(&*src, r[5], r[4], (r[0], r[1]), (r[2], r[3]), &*dst, offset, bytes_per_row))
}

#[no_mangle]
pub unsafe extern "C" fn om_blit_texture(enc: *mut BlitCommandEncoder, src: *const Texture, dst: *const Texture) -> bool {
    check((*enc).copy_from_texture_to_texture(&*src, &*dst))
}

#[no_mangle]
pub unsafe extern "C" fn om_blit_mipmaps(enc: *mut BlitCommandEncoder, texture: *const Texture) -> bool {
    check((*enc).generate_mipmaps(&*texture))
}

#[no_mangle]
pub unsafe extern "C" fn om_pipeline_desc_samples(d: *mut RenderPipelineDescriptor, samples: u32) {
    (*d).raster_sample_count = samples;
}

#[no_mangle]
pub unsafe extern "C" fn om_pass_resolve(p: *mut RenderPassDescriptor, index: u32, target: *const Texture) {
    (*p).set_color_resolve_texture(index as usize, &*target);
}

#[no_mangle]
pub unsafe extern "C" fn om_pass_visibility(p: *mut RenderPassDescriptor, buffer: *const Buffer) {
    (*p).visibility_result_buffer = Some((*buffer).clone());
}

#[no_mangle]
pub unsafe extern "C" fn om_render_set_visibility(enc: *mut RenderCommandEncoder, mode: u32, offset: usize) -> bool {
    let mode = match mode {
        1 => VisibilityResultMode::Boolean,
        2 => VisibilityResultMode::Counting,
        _ => VisibilityResultMode::Disabled,
    };
    check((*enc).set_visibility_result_mode(mode, offset))
}

#[no_mangle]
pub unsafe extern "C" fn om_render_set_fill_mode(enc: *mut RenderCommandEncoder, mode: u32) {
    (*enc).set_triangle_fill_mode(if mode == 1 { TriangleFillMode::Lines } else { TriangleFillMode::Fill });
}

#[no_mangle]
pub unsafe extern "C" fn om_render_set_depth_clip(enc: *mut RenderCommandEncoder, mode: u32) {
    (*enc).set_depth_clip_mode(if mode == 1 { DepthClipMode::Clamp } else { DepthClipMode::Clip });
}

#[no_mangle]
pub unsafe extern "C" fn om_render_set_depth_bias(enc: *mut RenderCommandEncoder, bias: f32, slope: f32, clamp: f32) {
    (*enc).set_depth_bias(bias, slope, clamp);
}

// ---------------------------------------------------- fences, events and heaps

#[no_mangle]
pub unsafe extern "C" fn om_fence_new(device: *const Device) -> *mut Fence {
    boxed((*device).new_fence())
}

#[no_mangle]
pub unsafe extern "C" fn om_compute_fence(enc: *mut ComputeCommandEncoder, fence: *const Fence, wait: bool) {
    if wait {
        (*enc).wait_for_fence(&*fence);
    } else {
        (*enc).update_fence(&*fence);
    }
}

#[no_mangle]
pub unsafe extern "C" fn om_blit_fence(enc: *mut BlitCommandEncoder, fence: *const Fence, wait: bool) {
    if wait {
        (*enc).wait_for_fence(&*fence);
    } else {
        (*enc).update_fence(&*fence);
    }
}

#[no_mangle]
pub unsafe extern "C" fn om_render_fence(enc: *mut RenderCommandEncoder, fence: *const Fence, wait: bool) {
    if wait {
        (*enc).wait_for_fence(&*fence);
    } else {
        (*enc).update_fence(&*fence);
    }
}

#[no_mangle]
pub unsafe extern "C" fn om_event_new(device: *const Device) -> *mut Event {
    boxed((*device).new_shared_event())
}

#[no_mangle]
pub unsafe extern "C" fn om_event_value(event: *const Event) -> u64 {
    (*event).signaled_value()
}

#[no_mangle]
pub unsafe extern "C" fn om_event_set_value(event: *const Event, value: u64) {
    (*event).set_signaled_value(value);
    (*event).device().wait_until_idle();
}

#[no_mangle]
pub unsafe extern "C" fn om_command_buffer_event(cb: *const CommandBuffer, event: *const Event, value: u64, wait: bool) -> bool {
    if wait {
        check((*cb).encode_wait_for_event(&*event, value))
    } else {
        check((*cb).encode_signal_event(&*event, value))
    }
}

#[no_mangle]
pub unsafe extern "C" fn om_heap_new(device: *const Device, size: usize, shared: bool) -> *mut Heap {
    or_null((*device).new_heap(size, if shared { StorageMode::Shared } else { StorageMode::Private }))
}

#[no_mangle]
pub unsafe extern "C" fn om_heap_used(heap: *const Heap) -> usize {
    (*heap).used_size()
}

/// Null when the heap has no room.
#[no_mangle]
pub unsafe extern "C" fn om_heap_buffer_new(heap: *const Heap, length: usize) -> *mut Buffer {
    match (*heap).new_buffer(length, StorageMode::Shared) {
        Ok(Some(buffer)) => boxed(buffer),
        Ok(None) => {
            set_error("the heap is full");
            null_mut()
        }
        Err(e) => {
            set_error(e);
            null_mut()
        }
    }
}

/// Null when the heap has no room.
#[no_mangle]
pub unsafe extern "C" fn om_heap_texture_new(heap: *const Heap, format: u32, width: u32, height: u32, layers: u32, levels: u32) -> *mut Texture {
    let Some(format) = pixel_format(format) else { return null_mut() };
    match (*heap).new_texture_2d_array(format, width, height, layers, levels) {
        Ok(Some(texture)) => boxed(texture),
        Ok(None) => {
            set_error("the heap is full");
            null_mut()
        }
        Err(e) => {
            set_error(e);
            null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn om_pass_depth_resolve(p: *mut RenderPassDescriptor, target: *const Texture) {
    (*p).depth_resolve = Some((*target).clone());
}
