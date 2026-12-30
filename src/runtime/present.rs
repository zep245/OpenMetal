//! Showing frames: a `CAMetalLayer` without a window. A frame that is presented is handed to the
//! drawable's handlers, which can read its pixels; nothing appears on a screen yet.

use super::*;
use std::time::{Duration, Instant};

type PresentedHandler = Box<dyn FnOnce(&Drawable) + Send>;

#[derive(Default)]
struct DrawableState {
    id: u64,
    /// `signalDrawable:` calls that the GPU thread has not reached yet
    signals: u32,
    /// `present` was called and waits for them
    requested: bool,
    presented_time: f64,
    handlers: Vec<PresentedHandler>,
}

struct Slot {
    texture: Texture,
    state: Mutex<DrawableState>,
}

/// `CAMetalDrawable`: one frame of a layer. The layer gives its texture out again once every
/// clone of the drawable is gone.
#[derive(Clone)]
pub struct Drawable {
    slot: Arc<Slot>,
}

impl Drawable {
    /// `texture`
    pub fn texture(&self) -> &Texture {
        &self.slot.texture
    }

    /// `drawableID`
    pub fn drawable_id(&self) -> u64 {
        self.slot.state.lock().unwrap().id
    }

    /// `presentedTime`: seconds since 1970, or 0 if the frame has not been presented.
    pub fn presented_time(&self) -> f64 {
        self.slot.state.lock().unwrap().presented_time
    }

    /// `addPresentedHandler:`: called once, on the thread that presents the frame. A handler added
    /// after that is never called.
    pub fn add_presented_handler(&self, handler: impl FnOnce(&Drawable) + Send + 'static) {
        let mut state = self.slot.state.lock().unwrap();
        if state.presented_time == 0.0 {
            state.handlers.push(Box::new(handler));
        }
    }

    /// `present`: at once, or when the queue reaches its `signal_drawable`.
    pub fn present(&self) {
        {
            let mut state = self.slot.state.lock().unwrap();
            if state.signals > 0 {
                state.requested = true;
                return;
            }
        }
        self.show();
    }

    pub(super) fn expect_signal(&self) {
        self.slot.state.lock().unwrap().signals += 1;
    }

    pub(super) fn signalled(&self) {
        let show = {
            let mut state = self.slot.state.lock().unwrap();
            state.signals = state.signals.saturating_sub(1);
            state.signals == 0 && std::mem::take(&mut state.requested)
        };
        if show {
            self.show();
        }
    }

    fn show(&self) {
        let handlers = {
            let mut state = self.slot.state.lock().unwrap();
            if state.presented_time != 0.0 {
                return;
            }
            state.presented_time = now_seconds();
            std::mem::take(&mut state.handlers)
        };
        for handler in handlers {
            handler(self);
        }
    }
}

struct LayerInner {
    device: Device,
    format: PixelFormat,
    width: u32,
    height: u32,
    count: usize,
    slots: Mutex<(Vec<Arc<Slot>>, u64)>,
}

/// `CAMetalLayer`
#[derive(Clone)]
pub struct MetalLayer {
    inner: Arc<LayerInner>,
}

impl MetalLayer {
    /// `pixelFormat`
    pub fn pixel_format(&self) -> PixelFormat {
        self.inner.format
    }

    /// `drawableSize`
    pub fn drawable_size(&self) -> (u32, u32) {
        (self.inner.width, self.inner.height)
    }

    /// `maximumDrawableCount`
    pub fn maximum_drawable_count(&self) -> usize {
        self.inner.count
    }

    /// `nextDrawable`: waits up to a second for a free one, then gives `None`.
    pub fn next_drawable(&self) -> Option<Drawable> {
        let start = Instant::now();
        loop {
            if let Some(drawable) = self.free_drawable() {
                return Some(drawable);
            }
            if start.elapsed() >= Duration::from_secs(1) {
                return None;
            }
            thread::sleep(Duration::from_millis(1));
        }
    }

    fn free_drawable(&self) -> Option<Drawable> {
        let mut guard = self.inner.slots.lock().unwrap();
        let (slots, next_id) = &mut *guard;
        // a slot that only the layer holds is free
        let slot = match slots.iter().find(|s| Arc::strong_count(s) == 1) {
            Some(slot) => slot.clone(),
            None if slots.len() < self.inner.count => {
                let texture = self.inner.device.new_texture_2d(self.inner.format, self.inner.width, self.inner.height).ok()?;
                let slot = Arc::new(Slot { texture, state: Mutex::default() });
                slots.push(slot.clone());
                slot
            }
            None => return None,
        };
        *next_id += 1;
        *slot.state.lock().unwrap() = DrawableState { id: *next_id, ..Default::default() };
        Some(Drawable { slot })
    }
}

impl Device {
    /// A `CAMetalLayer` of this device with `maximum_drawable_count` 2 or 3.
    pub fn new_metal_layer(&self, format: PixelFormat, width: u32, height: u32, maximum_drawable_count: usize) -> Result<MetalLayer> {
        if !matches!(format, PixelFormat::Bgra8Unorm | PixelFormat::Bgra8UnormSrgb | PixelFormat::Rgba16Float) {
            return invalid("a layer's pixel format is Bgra8Unorm, Bgra8UnormSrgb or Rgba16Float");
        }
        if !matches!(maximum_drawable_count, 2 | 3) {
            return invalid("a layer has 2 or 3 drawables");
        }
        if width == 0 || height == 0 || width > MAX_TEXTURE_SIZE || height > MAX_TEXTURE_SIZE {
            return invalid(format!("the drawable size must be between 1 and {MAX_TEXTURE_SIZE}"));
        }
        let inner = LayerInner { device: self.clone(), format, width, height, count: maximum_drawable_count, slots: Mutex::default() };
        Ok(MetalLayer { inner: Arc::new(inner) })
    }
}

impl CommandBuffer {
    /// `presentDrawable:`: presented after this command buffer's commands have run. If they fail,
    /// it is not presented.
    pub fn present_drawable(&self, drawable: &Drawable) -> Result<()> {
        let mut c = self.inner.lock().unwrap();
        if !matches!(c.status, CommandBufferStatus::NotEnqueued | CommandBufferStatus::Enqueued) {
            return invalid("the command buffer was already committed");
        }
        c.presents.push(drawable.clone());
        Ok(())
    }
}
