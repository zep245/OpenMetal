//! The C functions the Objective-C `Metal` layer (`objc/`) is built on. They are an internal
//! boundary: applications use the Metal classes, not these.
//!
//! Objects are passed as pointers that the caller frees with the matching `om_*_free`. A null
//! result means failure, and `om_last_error` then says why. Every pointer argument must be valid.

use crate::runtime::*;
use std::cell::RefCell;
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

free!(om_device_free: Device, om_buffer_free: Buffer, om_library_free: Library, om_function_free: Function,
      om_pipeline_free: ComputePipelineState, om_queue_free: CommandQueue, om_command_buffer_free: CommandBuffer,
      om_encoder_free: ComputeCommandEncoder, om_texture_free: Texture,
      om_render_pipeline_free: RenderPipelineState, om_sampler_free: SamplerState);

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

/// Run the command buffer. False if it failed.
#[no_mangle]
pub unsafe extern "C" fn om_command_buffer_commit(cb: *const CommandBuffer) -> bool {
    let cb = &*cb;
    cb.commit();
    cb.wait_until_completed();
    if cb.status() == CommandBufferStatus::Completed {
        return true;
    }
    match cb.error() {
        Some(e) => set_error(e),
        None => set_error("the command buffer did not complete"),
    }
    false
}

// ------------------------------------------------------------------ textures

/// `format` is Apple's `MTLPixelFormat` number.
#[no_mangle]
pub unsafe extern "C" fn om_texture_new(device: *const Device, format: u32, width: u32, height: u32) -> *mut Texture {
    let format = match format {
        10 => PixelFormat::R8Unorm,
        55 => PixelFormat::R32Float,
        70 => PixelFormat::Rgba8Unorm,
        80 => PixelFormat::Bgra8Unorm,
        115 => PixelFormat::Rgba16Float,
        125 => PixelFormat::Rgba32Float,
        other => {
            set_error(format!("pixel format {other} is not supported by this interface yet"));
            return null_mut();
        }
    };
    or_null((*device).new_texture_2d(format, width, height))
}

/// Replace all of the texture's pixels; `length` must be its exact size, rows packed.
#[no_mangle]
pub unsafe extern "C" fn om_texture_write(texture: *const Texture, bytes: *const u8, length: usize) -> bool {
    check((*texture).replace(std::slice::from_raw_parts(bytes, length)))
}

/// Copy all of the texture's pixels to `out`, which must be exactly their size.
#[no_mangle]
pub unsafe extern "C" fn om_texture_read(texture: *const Texture, out: *mut u8, length: usize) -> bool {
    let bytes = (*texture).get_bytes();
    if bytes.len() != length {
        set_error("the size does not match the texture");
        return false;
    }
    std::ptr::copy_nonoverlapping(bytes.as_ptr(), out, length);
    true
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

#[no_mangle]
pub unsafe extern "C" fn om_render_pipeline_new(device: *const Device, vertex: *const Function, fragment: *const Function) -> *mut RenderPipelineState {
    or_null((*device).new_render_pipeline_state(&*vertex, &*fragment))
}

/// The filters are Apple's numbers (0 nearest, 1 linear), and so are the address modes
/// (0 clamp to edge, 2 repeat, 3 mirror repeat, 4 clamp to zero).
#[no_mangle]
pub unsafe extern "C" fn om_sampler_new(device: *const Device, min: u32, mag: u32, s: u32, t: u32) -> *mut SamplerState {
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
    let descriptor = SamplerDescriptor { min_filter: filter(min), mag_filter: filter(mag), s_address_mode: s, t_address_mode: t, ..Default::default() };
    boxed((*device).new_sampler_state(&descriptor))
}

/// One colour attachment: `clear` points at four values to clear with, or is null to keep the
/// texture's contents.
#[no_mangle]
pub unsafe extern "C" fn om_render_new(cb: *const CommandBuffer, target: *const Texture, clear: *const f32) -> *mut RenderCommandEncoder {
    let clear_color = (!clear.is_null()).then(|| [*clear, *clear.add(1), *clear.add(2), *clear.add(3)]);
    let attachment = ColorAttachment { texture: (*target).clone(), clear_color };
    let descriptor = RenderPassDescriptor { colors: vec![Some(attachment)], ..Default::default() };
    or_null((*cb).new_render_command_encoder_with_descriptor(&descriptor))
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

/// `primitive` is Apple's `MTLPrimitiveType` number.
#[no_mangle]
pub unsafe extern "C" fn om_render_draw(enc: *mut RenderCommandEncoder, primitive: u32, start: u32, count: u32) -> bool {
    let primitive = match primitive {
        0 => PrimitiveType::Point,
        1 => PrimitiveType::Line,
        2 => PrimitiveType::LineStrip,
        3 => PrimitiveType::Triangle,
        4 => PrimitiveType::TriangleStrip,
        _ => {
            set_error("unknown primitive type");
            return false;
        }
    };
    check((*enc).draw_primitives(primitive, start, count))
}

/// Ends the encoder and frees it.
#[no_mangle]
pub unsafe extern "C" fn om_render_end(enc: *mut RenderCommandEncoder) {
    (*Box::from_raw(enc)).end_encoding();
}
