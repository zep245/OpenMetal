//! The C functions behind `CAMetalLayer` and `CAMetalDrawable` of the Objective-C layer.

use super::*;

free!(om_layer_free: MetalLayer, om_drawable_free: Drawable);

#[no_mangle]
pub unsafe extern "C" fn om_layer_new(device: *const Device, format: u32, width: u32, height: u32, count: usize) -> *mut MetalLayer {
    let Some(format) = pixel_format(format) else {
        set_error("the layer's pixel format is not supported");
        return null_mut();
    };
    or_null((*device).new_metal_layer(format, width, height, count))
}

/// Null if no drawable became free in time.
#[no_mangle]
pub unsafe extern "C" fn om_layer_next(layer: *const MetalLayer) -> *mut Drawable {
    (*layer).next_drawable().map_or(null_mut(), boxed)
}

/// A new handle to the drawable's texture, freed with `om_texture_free`.
#[no_mangle]
pub unsafe extern "C" fn om_drawable_texture(drawable: *const Drawable) -> *mut Texture {
    boxed((*drawable).texture().clone())
}

#[no_mangle]
pub unsafe extern "C" fn om_drawable_id(drawable: *const Drawable) -> u64 {
    (*drawable).drawable_id()
}

#[no_mangle]
pub unsafe extern "C" fn om_drawable_presented_time(drawable: *const Drawable) -> f64 {
    (*drawable).presented_time()
}

#[no_mangle]
pub unsafe extern "C" fn om_drawable_present(drawable: *const Drawable) {
    (*drawable).present();
}

#[no_mangle]
pub unsafe extern "C" fn om_command_buffer_present(cb: *const CommandBuffer, drawable: *const Drawable) -> bool {
    check((*cb).present_drawable(&*drawable))
}

#[no_mangle]
pub unsafe extern "C" fn om4_queue_signal_drawable(device: *const Device, queue: *const Mtl4CommandQueue, drawable: *const Drawable) {
    (*queue).signal_drawable(&*drawable);
    (*device).wait_until_idle();
}

// ------------------------------------------------------------------ putting frames on screen

/// The program's object for a handler. It is released when the handler has run or is dropped.
struct Context {
    pointer: *mut std::ffi::c_void,
    release: extern "C" fn(*mut std::ffi::c_void),
}

// the Objective-C side only passes objects that may be used from the GPU thread
unsafe impl Send for Context {}

impl Drop for Context {
    fn drop(&mut self) {
        (self.release)(self.pointer);
    }
}

impl Context {
    // a method, so that a closure takes the whole value and not only its fields
    fn call(&self, show: extern "C" fn(*mut std::ffi::c_void, *const u8, usize, u32, u32), drawable: &Drawable) {
        let texture = drawable.texture();
        let bytes = texture.get_bytes();
        show(self.pointer, bytes.as_ptr(), bytes.len(), texture.width(), texture.height());
    }
}

/// Call `show` with the frame's pixels when the drawable is presented.
#[no_mangle]
pub unsafe extern "C" fn om_drawable_on_presented(
    drawable: *const Drawable,
    context: *mut std::ffi::c_void,
    show: extern "C" fn(*mut std::ffi::c_void, *const u8, usize, u32, u32),
    release: extern "C" fn(*mut std::ffi::c_void),
) {
    let context = Context { pointer: context, release };
    (*drawable).add_presented_handler(move |d| context.call(show, d));
}
