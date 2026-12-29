//! A Metal-style API, written from scratch.
//!
//! The names follow Metal so that code reads the same way:
//!
//! | Metal | OpenMetal |
//! | --- | --- |
//! | `MTLDevice` | [`Device`] |
//! | `MTLBuffer` | [`Buffer`] |
//! | `MTLLibrary`, `MTLFunction` | [`Library`], [`Function`] |
//! | `MTLComputePipelineState` | [`ComputePipelineState`] |
//! | `MTLCommandQueue`, `MTLCommandBuffer` | [`CommandQueue`], [`CommandBuffer`] |
//! | `MTLComputeCommandEncoder` | [`ComputeCommandEncoder`] |
//! | `MTLSize` | [`Size`] |
//!
//! Rust methods use snake case (`newBufferWithLength:options:` becomes
//! [`Device::new_buffer`]). Where Metal reports a mistake through an assertion
//! or an `NSError`, these methods return a [`Result`].
//!
//! The work is done by a backend. The only backend today is the CPU reference
//! backend in [`crate::cpu`], which runs the shader's AIR directly. Commands
//! run when the command buffer is committed.
//!
//! # Example
//!
//! Add two arrays with a compute kernel that Apple's compiler made:
//!
//! ```
//! use openmetal::runtime::*;
//!
//! # fn main() -> Result<()> {
//! let device = Device::system_default();
//! let data = std::fs::read("tests/data/samples/07_compute.metallib").unwrap();
//! let library = device.new_library_with_data(&data)?;
//! let function = library.new_function("k_add").unwrap();
//! let pipeline = device.new_compute_pipeline_state(&function)?;
//!
//! let a = device.new_buffer(16, StorageMode::Shared)?;
//! let b = device.new_buffer(16, StorageMode::Shared)?;
//! let out = device.new_buffer(16, StorageMode::Shared)?;
//! a.write(&[1.0f32, 2.0, 3.0, 4.0])?;
//! b.write(&[10.0f32, 20.0, 30.0, 40.0])?;
//!
//! let queue = device.new_command_queue();
//! let command_buffer = queue.new_command_buffer();
//! let mut encoder = command_buffer.new_compute_command_encoder()?;
//! encoder.set_compute_pipeline_state(&pipeline);
//! encoder.set_buffer(Some(&a), 0, 0)?;
//! encoder.set_buffer(Some(&b), 0, 1)?;
//! encoder.set_buffer(Some(&out), 0, 2)?;
//! encoder.dispatch_threads(Size::d1(4), Size::d1(4))?;
//! encoder.end_encoding();
//! command_buffer.commit();
//! command_buffer.wait_until_completed();
//!
//! assert_eq!(out.read::<f32>()?, vec![11.0, 22.0, 33.0, 44.0]);
//! # Ok(())
//! # }
//! ```

use crate::cpu::{self, BufferSpace, Dispatch, TextureData};
use crate::raster;
use crate::ir::{EntryPoint, Module, Stage};
use crate::metallib::{FunctionType as RawType, Library as RawLibrary};
use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Largest buffer index a shader can use (Metal allows 31 argument buffer slots).
pub const MAX_BUFFER_BINDINGS: u32 = 31;
/// Largest number of threads in one threadgroup on the CPU device.
pub const MAX_THREADS_PER_THREADGROUP: u64 = 1024;
/// Texture indices a shader can use.
pub const MAX_TEXTURE_BINDINGS: u32 = 128;
/// Sampler argument table entries.
pub const MAX_SAMPLER_BINDINGS: u32 = 16;
/// Largest width or height of a 2D texture.
pub const MAX_TEXTURE_SIZE: u32 = 16384;
pub use crate::cpu::TexelFormat as PixelFormat;
pub use crate::cpu::{SamplerAddressMode, SamplerDescriptor, SamplerMinMagFilter, SamplerMipFilter};
pub use crate::raster::{DepthClipMode, TriangleFillMode, StencilDescriptor, StencilOperation, VertexAttributeDescriptor, VertexBufferLayoutDescriptor, VertexDescriptor, VertexFormat, VertexStepFunction};

/// `MTLSamplerState`
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplerState {
    descriptor: SamplerDescriptor,
}
/// `setBytes` data may not be larger than this (as in Metal).
pub const MAX_SET_BYTES: usize = 4096;
/// The simulated SIMD width reported by the CPU device.
pub const THREAD_EXECUTION_WIDTH: u64 = 32;
/// Threadgroup memory a kernel may use in total (static variables plus the lengths set on the encoder).
pub use crate::cpu::MAX_THREADGROUP_MEMORY;

// ------------------------------------------------------------------ errors

#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// A call was made with a bad argument (Metal would assert).
    InvalidArgument(String),
    /// A library could not be read.
    Library(String),
    /// A pipeline could not be created.
    Pipeline(String),
    /// The shader failed while running.
    Execution(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::InvalidArgument(s) => write!(f, "invalid argument: {s}"),
            Error::Library(s) => write!(f, "library error: {s}"),
            Error::Pipeline(s) => write!(f, "pipeline error: {s}"),
            Error::Execution(s) => write!(f, "execution error: {s}"),
        }
    }
}
impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

fn invalid<T>(s: impl Into<String>) -> Result<T> {
    Err(Error::InvalidArgument(s.into()))
}

// -------------------------------------------------------------------- size

/// `MTLSize`: a width, height and depth.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Size {
    pub width: u64,
    pub height: u64,
    pub depth: u64,
}

impl Size {
    pub fn new(width: u64, height: u64, depth: u64) -> Size {
        Size { width, height, depth }
    }
    /// A one-dimensional size.
    pub fn d1(width: u64) -> Size {
        Size { width, height: 1, depth: 1 }
    }
    pub fn volume(&self) -> u64 {
        self.width.saturating_mul(self.height).saturating_mul(self.depth)
    }
    fn to_u32(self) -> Result<[u32; 3]> {
        let c = |v: u64| u32::try_from(v).map_err(|_| Error::InvalidArgument("size is too large".into()));
        Ok([c(self.width)?, c(self.height)?, c(self.depth)?])
    }
}

// ------------------------------------------------------------------ device

/// `MTLDevice`. The CPU reference device runs shaders on the processor.
#[derive(Clone)]
pub struct Device {
    inner: Arc<DeviceInner>,
}

struct DeviceInner {
    name: String,
    driver: Option<Arc<dyn crate::driver::GpuDriver>>,
}

impl Device {
    /// `MTLCreateSystemDefaultDevice()`
    pub fn system_default() -> Device {
        Device { inner: Arc::new(DeviceInner { name: "OpenMetal CPU Reference Device".to_string(), driver: None }) }
    }

    /// A device whose kernels run on `driver` where it can, and on the CPU otherwise.
    pub fn with_driver(driver: Arc<dyn crate::driver::GpuDriver>) -> Device {
        Device { inner: Arc::new(DeviceInner { name: driver.name(), driver: Some(driver) }) }
    }

    /// `newSamplerStateWithDescriptor:`
    pub fn new_sampler_state(&self, descriptor: &SamplerDescriptor) -> SamplerState {
        SamplerState { descriptor: *descriptor }
    }

    /// `newDepthStencilStateWithDescriptor:`
    pub fn new_depth_stencil_state(&self, descriptor: &DepthStencilDescriptor) -> DepthStencilState {
        DepthStencilState { compare: descriptor.depth_compare, write: descriptor.depth_write_enabled, stencil: [descriptor.front_face_stencil, descriptor.back_face_stencil] }
    }

    /// `newFence`
    pub fn new_fence(&self) -> Fence {
        Fence { inner: Arc::new(FenceInner { device: self.clone(), label: Mutex::new(None), updated: Mutex::new(false) }) }
    }

    /// `newEvent`
    pub fn new_event(&self) -> Event {
        Event::new(self.clone())
    }

    /// `newSharedEvent`. Every event here can be used as a shared event.
    pub fn new_shared_event(&self) -> SharedEvent {
        Event::new(self.clone())
    }

    /// `newHeapWithDescriptor:` (a placement-free heap: buffers are placed automatically).
    pub fn new_heap(&self, size: usize, mode: StorageMode) -> Result<Heap> {
        if size == 0 {
            return invalid("a heap needs a size greater than zero");
        }
        if size as u64 > self.max_buffer_length() {
            return invalid("heap is larger than maxBufferLength");
        }
        Ok(Heap { inner: Arc::new(HeapInner { device: self.clone(), size, mode, label: Mutex::new(None), live: Mutex::new(Vec::new()) }) })
    }

    /// `MTLCopyAllDevices()`
    pub fn all() -> Vec<Device> {
        vec![Device::system_default()]
    }

    /// `name`
    pub fn name(&self) -> &str {
        &self.inner.name
    }

    /// `hasUnifiedMemory`: the CPU device shares memory with the host.
    pub fn has_unified_memory(&self) -> bool {
        true
    }

    /// `isLowPower`
    pub fn is_low_power(&self) -> bool {
        false
    }

    /// `maxThreadsPerThreadgroup`
    pub fn max_threads_per_threadgroup(&self) -> Size {
        Size::new(1024, 1024, 64)
    }

    /// `maxBufferLength`
    pub fn max_buffer_length(&self) -> u64 {
        1 << 32
    }

    /// `newBufferWithLength:options:`
    pub fn new_buffer(&self, length: usize, mode: StorageMode) -> Result<Buffer> {
        if length == 0 {
            return invalid("a buffer needs a length greater than zero");
        }
        if length as u64 > self.max_buffer_length() {
            return invalid("buffer is longer than maxBufferLength");
        }
        Ok(Buffer::make(vec![0u8; length], mode))
    }

    /// `newBufferWithBytes:length:options:`
    pub fn new_buffer_with_bytes(&self, bytes: &[u8], mode: StorageMode) -> Result<Buffer> {
        if bytes.is_empty() {
            return invalid("a buffer needs a length greater than zero");
        }
        Ok(Buffer::make(bytes.to_vec(), mode))
    }

    /// `newTextureWithDescriptor:` for a 2D texture with one mip level.
    pub fn new_texture_2d(&self, format: PixelFormat, width: u32, height: u32) -> Result<Texture> {
        self.new_texture_2d_array(format, width, height, 1, 1)
    }

    /// A `MTLTextureType2DMultisample` texture: a render target only.
    pub fn new_texture_2d_multisample(&self, format: PixelFormat, width: u32, height: u32, sample_count: u32) -> Result<Texture> {
        if !matches!(sample_count, 2 | 4) {
            return invalid("the sample count must be 2 or 4");
        }
        let mut texture = self.new_texture_2d_array(format, width, height, sample_count, 1)?;
        texture.sample_count = sample_count;
        Ok(texture)
    }

    /// `supportsTextureSampleCount:`
    pub fn supports_texture_sample_count(&self, count: u32) -> bool {
        matches!(count, 1 | 2 | 4)
    }

    /// `newTextureWithDescriptor:` for a cube map. The faces are layers
    /// 0 to 5: +x, -x, +y, -y, +z, -z.
    pub fn new_texture_cube(&self, format: PixelFormat, size: u32, levels: u32) -> Result<Texture> {
        self.new_texture_2d_array(format, size, size, 6, levels)
    }

    /// `newTextureWithDescriptor:` for a 2D array with mip levels.
    pub fn new_texture_2d_array(&self, format: PixelFormat, width: u32, height: u32, layers: u32, levels: u32) -> Result<Texture> {
        if width == 0 || height == 0 || width > MAX_TEXTURE_SIZE || height > MAX_TEXTURE_SIZE {
            return invalid(format!("texture width and height must be between 1 and {MAX_TEXTURE_SIZE}"));
        }
        if layers == 0 || layers > 2048 || levels == 0 || levels > 32 - width.max(height).leading_zeros() {
            return invalid("layer or mip level count is out of range");
        }
        let mut data = TextureData { format, width, height, layers, levels, data: Vec::new() };
        let len = data.image_range(levels, 0).start;
        if len as u64 > self.max_buffer_length() {
            return invalid("texture is too large");
        }
        data.data = vec![0u8; len];
        Ok(Texture { sample_count: 1, inner: Arc::new(Mutex::new(data)), backing: None, heap: None })
    }

    /// `minimumLinearTextureAlignmentForPixelFormat:`: the offset and bytes per row of a
    /// texture on a buffer must be multiples of this. Here it is the size of one pixel; real GPUs
    /// usually ask for more.
    pub fn minimum_linear_texture_alignment(&self, format: PixelFormat) -> usize {
        format.bytes_per_pixel()
    }

    /// `newLibraryWithData:error:` for a `.metallib` file.
    pub fn new_library_with_data(&self, data: &[u8]) -> Result<Library> {
        let raw = RawLibrary::parse(data).map_err(|e| Error::Library(e.to_string()))?;
        let mut functions = Vec::new();
        for f in &raw.functions {
            let bitcode = raw.bitcode(f).map_err(|e| Error::Library(format!("{}: {e}", f.name)))?.to_vec();
            let kind = match f.kind {
                RawType::Vertex => FunctionType::Vertex,
                RawType::Fragment => FunctionType::Fragment,
                RawType::Kernel => FunctionType::Kernel,
                RawType::Other(n) => return Err(Error::Library(format!("{}: unknown function type {n}", f.name))),
            };
            functions.push(FunctionInfo { name: f.name.clone(), kind, bitcode });
        }
        Ok(Library { inner: Arc::new(LibraryInner { functions }) })
    }

    /// `newCommandQueue`
    pub fn new_command_queue(&self) -> CommandQueue {
        CommandQueue { device: self.clone() }
    }

    /// `newRenderPipelineStateWithDescriptor:error:` for a vertex and a fragment function.
    pub fn new_render_pipeline_state(&self, vertex: &Function, fragment: &Function) -> Result<RenderPipelineState> {
        let colors = [RenderPipelineColorAttachmentDescriptor::default(); raster::MAX_COLOR_ATTACHMENTS];
        let gpu = self.compile_render(vertex, fragment, &colors, 1, None);
        let vertex = load_stage(vertex, Stage::Vertex)?;
        let fragment = load_stage(fragment, Stage::Fragment)?;
        Ok(RenderPipelineState { inner: Arc::new(RenderInner { gpu, sample_count: 1, vertex_descriptor: None, vertex, fragment, colors }) })
    }

    /// `newRenderPipelineStateWithDescriptor:error:`
    pub fn new_render_pipeline_state_with_descriptor(&self, descriptor: &RenderPipelineDescriptor) -> Result<RenderPipelineState> {
        let vertex = descriptor.vertex_function.as_ref().ok_or_else(|| Error::Pipeline("the descriptor has no vertex function".into()))?;
        let fragment = descriptor.fragment_function.as_ref().ok_or_else(|| Error::Pipeline("the descriptor has no fragment function".into()))?;
        if descriptor.color_attachments.len() > raster::MAX_COLOR_ATTACHMENTS {
            return Err(Error::Pipeline(format!("a pipeline has at most {} colour attachments", raster::MAX_COLOR_ATTACHMENTS)));
        }
        let mut colors = [RenderPipelineColorAttachmentDescriptor::default(); raster::MAX_COLOR_ATTACHMENTS];
        colors[..descriptor.color_attachments.len()].copy_from_slice(&descriptor.color_attachments);
        let gpu = self.compile_render(vertex, fragment, &colors, descriptor.raster_sample_count.max(1), descriptor.vertex_descriptor.as_ref());
        let vertex = load_stage(vertex, Stage::Vertex)?;
        let fragment = load_stage(fragment, Stage::Fragment)?;
        raster::check_vertex_descriptor(&vertex.0, &vertex.1, descriptor.vertex_descriptor.as_ref()).map_err(Error::Pipeline)?;
        Ok(RenderPipelineState { inner: Arc::new(RenderInner { gpu, sample_count: descriptor.raster_sample_count.max(1), vertex_descriptor: descriptor.vertex_descriptor.clone(), vertex, fragment, colors }) })
    }

    fn compile_render(&self, vertex: &Function, fragment: &Function, colors: &[RenderPipelineColorAttachmentDescriptor], sample_count: u32, vertex_descriptor: Option<&VertexDescriptor>) -> Option<Box<dyn crate::driver::GpuRenderPipeline>> {
        use crate::driver::ShaderSource;
        let driver = self.inner.driver.as_ref()?;
        let (v, f) = (vertex.info(), fragment.info());
        driver.compile_render(&crate::driver::RenderPipelineInfo {
            vertex: ShaderSource { bitcode: &v.bitcode, function: &v.name },
            fragment: ShaderSource { bitcode: &f.bitcode, function: &f.name },
            colors,
            sample_count,
            vertex_descriptor,
        })
    }

    /// `newComputePipelineStateWithFunction:error:`
    pub fn new_compute_pipeline_state(&self, function: &Function) -> Result<ComputePipelineState> {
        let info = function.info();
        if info.kind != FunctionType::Kernel {
            return Err(Error::Pipeline(format!("'{}' is not a kernel function", info.name)));
        }
        let module = Module::from_bitcode(&info.bitcode).map_err(|e| Error::Pipeline(format!("{}: {e}", info.name)))?;
        let entry = module
            .entry_points()
            .into_iter()
            .find(|e| e.stage == Stage::Kernel && e.name == info.name)
            .ok_or_else(|| Error::Pipeline(format!("'{}' has no kernel entry point in its metadata", info.name)))?;
        let static_tg = cpu::static_threadgroup_bytes(&module);
        let kernel = self.inner.driver.as_ref().and_then(|d| d.compile(&info.bitcode, &info.name));
        Ok(ComputePipelineState { inner: Arc::new(PipelineInner { module, entry, name: info.name.clone(), static_tg, kernel }) })
    }
}

impl fmt::Debug for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Device({})", self.inner.name)
    }
}

// ------------------------------------------------------------------ buffer

/// `MTLStorageMode`
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StorageMode {
    /// CPU and GPU both see the same memory.
    Shared,
    /// Separate copies that must be synchronised on discrete GPUs. Here it behaves like `Shared`.
    Managed,
    /// Only the GPU can touch it: the CPU cannot read or write it.
    Private,
}

/// Number types that can be copied in and out of a buffer.
pub trait Pod: Copy {
    const SIZE: usize;
    fn read_le(b: &[u8]) -> Self;
    fn write_le(self, out: &mut [u8]);
}

macro_rules! pod {
    ($($t:ty),*) => {$(
        impl Pod for $t {
            const SIZE: usize = std::mem::size_of::<$t>();
            fn read_le(b: &[u8]) -> Self { <$t>::from_le_bytes(b[..Self::SIZE].try_into().unwrap()) }
            fn write_le(self, out: &mut [u8]) { out[..Self::SIZE].copy_from_slice(&self.to_le_bytes()) }
        }
    )*};
}
pod!(u8, i8, u16, i16, u32, i32, u64, i64, f32, f64);

/// `MTLBuffer`
#[derive(Clone)]
pub struct Buffer {
    inner: Arc<BufferInner>,
}

struct BufferInner {
    data: Mutex<Vec<u8>>,
    length: usize,
    mode: StorageMode,
    label: Mutex<Option<String>>,
    /// the heap this buffer was made from, and where in it
    heap: Option<(Arc<HeapInner>, usize)>,
    /// `gpuAddress`, given out on first use
    address: std::sync::OnceLock<u64>,
}

impl Drop for BufferInner {
    fn drop(&mut self) {
        if let Some(&address) = self.address.get() {
            metal4::forget_address(address);
        }
        if let Some((heap, offset)) = &self.heap {
            heap.free(*offset);
        }
    }
}

impl Buffer {
    fn make(data: Vec<u8>, mode: StorageMode) -> Buffer {
        let length = data.len();
        Buffer { inner: Arc::new(BufferInner { data: Mutex::new(data), length, mode, label: Mutex::new(None), heap: None, address: Default::default() }) }
    }

    /// `didModifyRange:` after the CPU changed bytes of a managed buffer. Managed buffers are always
    /// coherent here, so this only checks the call.
    pub fn did_modify_range(&self, location: usize, length: usize) -> Result<()> {
        if self.inner.mode != StorageMode::Managed {
            return invalid("didModifyRange is only for buffers in managed storage");
        }
        if location.checked_add(length).map_or(true, |e| e > self.inner.length) {
            return invalid("the range is outside the buffer");
        }
        Ok(())
    }

    /// `heap`: the heap this buffer was made from, if any.
    pub fn heap(&self) -> Option<Heap> {
        self.inner.heap.as_ref().map(|(h, _)| Heap { inner: h.clone() })
    }

    /// `heapOffset`: where in its heap this buffer is (0 for a buffer that is not in a heap).
    pub fn heap_offset(&self) -> usize {
        self.inner.heap.as_ref().map_or(0, |(_, o)| *o)
    }

    /// `length`
    pub fn length(&self) -> usize {
        self.inner.length
    }

    /// `storageMode`
    pub fn storage_mode(&self) -> StorageMode {
        self.inner.mode
    }

    /// `label`
    pub fn label(&self) -> Option<String> {
        self.inner.label.lock().unwrap().clone()
    }

    /// `setLabel:`
    pub fn set_label(&self, label: &str) {
        *self.inner.label.lock().unwrap() = Some(label.to_string());
    }

    /// `newTextureWithDescriptor:offset:bytesPerRow:`: a 2D texture (one level, one slice) whose
    /// pixels are the bytes of this buffer. Not for depth formats.
    ///
    /// The CPU backend keeps the two in step at the edges of each command: the texture is filled
    /// from the buffer before the command runs, and the bytes the command changed through the
    /// texture are written back after it. So a single command that reaches the same pixels through
    /// both the buffer and the texture does not see its own writes through the other one.
    pub fn new_texture_2d(&self, format: PixelFormat, width: u32, height: u32, offset: usize, bytes_per_row: usize) -> Result<Texture> {
        if matches!(format, PixelFormat::Depth32Float | PixelFormat::Stencil8) {
            return invalid("a texture on a buffer cannot have a depth format");
        }
        if width == 0 || height == 0 || width > MAX_TEXTURE_SIZE || height > MAX_TEXTURE_SIZE {
            return invalid(format!("texture width and height must be between 1 and {MAX_TEXTURE_SIZE}"));
        }
        let bpp = format.bytes_per_pixel();
        if offset % bpp != 0 || bytes_per_row % bpp != 0 {
            return invalid("offset and bytes per row must be multiples of the minimum linear texture alignment");
        }
        let row = width as usize * bpp;
        if bytes_per_row < row {
            return invalid("bytes per row is less than the width of the texture in bytes");
        }
        let end = (height as usize - 1).checked_mul(bytes_per_row).and_then(|n| n.checked_add(row)).and_then(|n| n.checked_add(offset));
        if end.map_or(true, |e| e > self.length()) {
            return invalid("the texture does not fit in the buffer");
        }
        let data = TextureData { format, width, height, layers: 1, levels: 1, data: vec![0u8; row * height as usize] };
        let backing = Backing { buffer: self.clone(), offset, bytes_per_row };
        let texture = Texture { sample_count: 1, inner: Arc::new(Mutex::new(data)), backing: Some(Arc::new(backing)), heap: None };
        texture.pull();
        Ok(texture)
    }

    fn check_cpu(&self) -> Result<()> {
        if self.inner.mode == StorageMode::Private {
            return invalid("the CPU cannot access a buffer with private storage");
        }
        Ok(())
    }

    /// Read bytes (like reading through `contents`).
    pub fn read_bytes(&self, offset: usize, len: usize) -> Result<Vec<u8>> {
        self.check_cpu()?;
        let d = self.inner.data.lock().unwrap();
        match offset.checked_add(len) {
            Some(end) if end <= d.len() => Ok(d[offset..end].to_vec()),
            _ => invalid("read is outside the buffer"),
        }
    }

    /// Write bytes (like writing through `contents`).
    pub fn write_bytes(&self, offset: usize, bytes: &[u8]) -> Result<()> {
        self.check_cpu()?;
        let mut d = self.inner.data.lock().unwrap();
        match offset.checked_add(bytes.len()) {
            Some(end) if end <= d.len() => {
                d[offset..end].copy_from_slice(bytes);
                Ok(())
            }
            _ => invalid("write is outside the buffer"),
        }
    }

    /// Read the whole buffer as numbers of type `T`.
    pub fn read<T: Pod>(&self) -> Result<Vec<T>> {
        let bytes = self.read_bytes(0, self.length() / T::SIZE * T::SIZE)?;
        Ok(bytes.chunks_exact(T::SIZE).map(T::read_le).collect())
    }

    /// Write numbers of type `T` from the start of the buffer.
    pub fn write<T: Pod>(&self, values: &[T]) -> Result<()> {
        let mut bytes = vec![0u8; values.len() * T::SIZE];
        for (i, v) in values.iter().enumerate() {
            v.write_le(&mut bytes[i * T::SIZE..]);
        }
        self.write_bytes(0, &bytes)
    }
}

// ----------------------------------------------------------------- texture

/// `MTLTexture` (2D, one mip level).
#[derive(Clone)]
pub struct Texture {
    sample_count: u32,
    inner: Arc<Mutex<TextureData>>,
    /// set for a texture made from a buffer
    backing: Option<Arc<Backing>>,
    /// set for a texture made from a heap; the room is given back when the last clone goes
    heap: Option<Arc<HeapSlot>>,
}

/// Where the pixels of a texture made from a buffer are.
struct Backing {
    buffer: Buffer,
    offset: usize,
    bytes_per_row: usize,
}

struct HeapSlot {
    heap: Arc<HeapInner>,
    offset: usize,
}

impl Drop for HeapSlot {
    fn drop(&mut self) {
        self.heap.free(self.offset);
    }
}

impl Texture {
    /// `width`
    pub fn width(&self) -> u32 {
        self.inner.lock().unwrap().width
    }

    /// `height`
    pub fn height(&self) -> u32 {
        self.inner.lock().unwrap().height
    }

    /// `sampleCount`
    pub fn sample_count(&self) -> u32 {
        self.sample_count
    }

    fn single_sample(&self) -> Result<()> {
        if self.sample_count > 1 {
            return invalid("a multisample texture can only be a render target");
        }
        Ok(())
    }

    /// `pixelFormat`
    pub fn pixel_format(&self) -> PixelFormat {
        self.inner.lock().unwrap().format
    }

    /// Like `replaceRegion:...` for all of level 0, layer 0; rows tightly packed.
    pub fn replace(&self, bytes: &[u8]) -> Result<()> {
        self.replace_image(0, 0, bytes)
    }

    /// Like `replaceRegion:mipmapLevel:slice:...` for one whole image.
    pub fn replace_image(&self, level: u32, layer: u32, bytes: &[u8]) -> Result<()> {
        self.single_sample()?;
        let before = self.pull();
        {
            let mut t = self.inner.lock().unwrap();
            if level >= t.levels || layer >= t.layers {
                return invalid("no such mip level or layer");
            }
            let range = t.image_range(level, layer);
            if bytes.len() != range.len() {
                return invalid(format!("this image holds exactly {} bytes", range.len()));
            }
            t.data[range].copy_from_slice(bytes);
        }
        self.push(before);
        Ok(())
    }

    /// `arrayLength`
    pub fn array_length(&self) -> u32 {
        if self.sample_count > 1 {
            return 1;
        }
        self.inner.lock().unwrap().layers
    }

    /// `mipmapLevelCount`
    pub fn mipmap_level_count(&self) -> u32 {
        self.inner.lock().unwrap().levels
    }

    /// Like `getBytes:...` for one whole image (one level of one layer); rows tightly packed.
    pub fn get_image(&self, level: u32, layer: u32) -> Result<Vec<u8>> {
        self.single_sample()?;
        self.pull();
        let t = self.inner.lock().unwrap();
        if level >= t.levels || layer >= t.layers {
            return invalid("no such mip level or layer");
        }
        Ok(t.data[t.image_range(level, layer)].to_vec())
    }

    /// Like `getBytes:...` for all of level 0, layer 0; rows tightly packed.
    pub fn get_bytes(&self) -> Vec<u8> {
        self.pull();
        let t = self.inner.lock().unwrap();
        t.data[t.image_range(0, 0)].to_vec()
    }

    /// `buffer`: the buffer this texture was made from, if any.
    pub fn buffer(&self) -> Option<Buffer> {
        self.backing.as_ref().map(|b| b.buffer.clone())
    }

    /// `bufferOffset` (0 for a texture that is not on a buffer).
    pub fn buffer_offset(&self) -> usize {
        self.backing.as_ref().map_or(0, |b| b.offset)
    }

    /// `bufferBytesPerRow` (0 for a texture that is not on a buffer).
    pub fn buffer_bytes_per_row(&self) -> usize {
        self.backing.as_ref().map_or(0, |b| b.bytes_per_row)
    }

    /// `heap`: the heap this texture was made from, if any.
    pub fn heap(&self) -> Option<Heap> {
        self.heap.as_ref().map(|s| Heap { inner: s.heap.clone() })
    }

    /// `heapOffset` (0 for a texture that is not in a heap).
    pub fn heap_offset(&self) -> usize {
        self.heap.as_ref().map_or(0, |s| s.offset)
    }

    /// Fill a texture on a buffer from the buffer, and return the pixels as loaded.
    /// Does nothing for other textures.
    fn pull(&self) -> Option<Vec<u8>> {
        let b = self.backing.as_ref()?;
        let (row, height) = {
            let t = self.inner.lock().unwrap();
            (t.width as usize * t.format.bytes_per_pixel(), t.height as usize)
        };
        let mut pixels = Vec::with_capacity(row * height);
        {
            let data = b.buffer.inner.data.lock().unwrap();
            for y in 0..height {
                let at = b.offset + y * b.bytes_per_row;
                pixels.extend_from_slice(&data[at..at + row]);
            }
        }
        self.inner.lock().unwrap().data.clone_from(&pixels);
        Some(pixels)
    }

    /// Write back to the buffer only the bytes that differ from `before`, so that what was
    /// written through the buffer itself is kept.
    fn push(&self, before: Option<Vec<u8>>) {
        let (Some(b), Some(before)) = (self.backing.as_ref(), before) else { return };
        let (now, row) = {
            let t = self.inner.lock().unwrap();
            (t.data.clone(), t.width as usize * t.format.bytes_per_pixel())
        };
        let mut data = b.buffer.inner.data.lock().unwrap();
        for (i, (new, old)) in now.iter().zip(&before).enumerate() {
            if new != old {
                data[b.offset + i / row * b.bytes_per_row + i % row] = *new;
            }
        }
    }
}

// ----------------------------------------------------------------- library

/// `MTLFunctionType`
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FunctionType {
    Vertex,
    Fragment,
    Kernel,
}

struct FunctionInfo {
    name: String,
    kind: FunctionType,
    bitcode: Vec<u8>,
}

struct LibraryInner {
    functions: Vec<FunctionInfo>,
}

/// `MTLLibrary`
#[derive(Clone)]
pub struct Library {
    inner: Arc<LibraryInner>,
}

impl Library {
    /// `functionNames`
    pub fn function_names(&self) -> Vec<String> {
        self.inner.functions.iter().map(|f| f.name.clone()).collect()
    }

    /// `newFunctionWithName:`
    pub fn new_function(&self, name: &str) -> Option<Function> {
        let index = self.inner.functions.iter().position(|f| f.name == name)?;
        Some(Function { lib: self.inner.clone(), index })
    }
}

/// `MTLFunction`
#[derive(Clone)]
pub struct Function {
    lib: Arc<LibraryInner>,
    index: usize,
}

impl Function {
    fn info(&self) -> &FunctionInfo {
        &self.lib.functions[self.index]
    }

    /// `name`
    pub fn name(&self) -> &str {
        &self.info().name
    }

    /// `functionType`
    pub fn function_type(&self) -> FunctionType {
        self.info().kind
    }
}

// ---------------------------------------------------------------- pipeline

struct PipelineInner {
    module: Module,
    entry: EntryPoint,
    name: String,
    static_tg: usize,
    /// set when a GPU driver took this kernel
    kernel: Option<Box<dyn crate::driver::GpuKernel>>,
}

/// `MTLComputePipelineState`
#[derive(Clone)]
pub struct ComputePipelineState {
    inner: Arc<PipelineInner>,
}

impl ComputePipelineState {
    /// `maxTotalThreadsPerThreadgroup`
    pub fn max_total_threads_per_threadgroup(&self) -> u64 {
        MAX_THREADS_PER_THREADGROUP
    }

    /// `threadExecutionWidth` (simulated on the CPU)
    pub fn thread_execution_width(&self) -> u64 {
        THREAD_EXECUTION_WIDTH
    }

    /// `staticThreadgroupMemoryLength`: bytes of threadgroup memory the kernel declares itself.
    pub fn static_threadgroup_memory_length(&self) -> u64 {
        self.inner.static_tg as u64
    }

    /// The name of the kernel function.
    pub fn function_name(&self) -> &str {
        &self.inner.name
    }
}

// ----------------------------------------------------------- command queue

/// `MTLCommandQueue`
#[derive(Clone)]
pub struct CommandQueue {
    device: Device,
}

impl CommandQueue {
    /// `device`
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// `commandBuffer`
    pub fn new_command_buffer(&self) -> CommandBuffer {
        CommandBuffer {
            inner: Arc::new(Mutex::new(CbInner {
                status: CommandBufferStatus::NotEnqueued,
                error: None,
                commands: Vec::new(),
                handlers: Vec::new(),
                scheduled_handlers: Vec::new(),
                encoder_open: false,
                label: None,
                groups: Vec::new(),
                error_options: CommandBufferErrorOption::None,
                encoders: Vec::new(),
                failed_at: None,
                started: None,
                finished: None,
            })),
            changed: Arc::new(Condvar::new()),
            queue: self.clone(),
        }
    }
}

/// `MTLCommandBufferStatus`
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommandBufferStatus {
    NotEnqueued,
    Enqueued,
    Committed,
    Scheduled,
    Completed,
    Error,
}

type Handler = Box<dyn FnOnce(&CommandBuffer) + Send>;

struct CbInner {
    status: CommandBufferStatus,
    error: Option<Error>,
    commands: Vec<Command>,
    handlers: Vec<Handler>,
    scheduled_handlers: Vec<Handler>,
    encoder_open: bool,
    label: Option<String>,
    /// open debug groups
    groups: Vec<String>,
    error_options: CommandBufferErrorOption,
    /// the ended encoders, with the commands each one recorded
    encoders: Vec<EncoderRecord>,
    /// the command that failed, if one did
    failed_at: Option<usize>,
    /// when the commands started and ended, in seconds since 1970
    started: Option<f64>,
    finished: Option<f64>,
}

/// Seconds since 1970, as a `CFTimeInterval`-like number.
fn now_seconds() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

/// `MTLCommandBuffer`
#[derive(Clone)]
pub struct CommandBuffer {
    inner: Arc<Mutex<CbInner>>,
    /// signalled whenever the status changes
    changed: Arc<Condvar>,
    queue: CommandQueue,
}

impl CommandBuffer {
    /// `status`
    pub fn status(&self) -> CommandBufferStatus {
        self.inner.lock().unwrap().status
    }

    /// `error`
    pub fn error(&self) -> Option<Error> {
        self.inner.lock().unwrap().error.clone()
    }

    /// `label`
    pub fn label(&self) -> Option<String> {
        self.inner.lock().unwrap().label.clone()
    }

    /// `setLabel:`
    pub fn set_label(&self, label: &str) {
        self.inner.lock().unwrap().label = Some(label.to_string());
    }

    /// `enqueue`
    pub fn enqueue(&self) {
        let mut c = self.inner.lock().unwrap();
        if c.status == CommandBufferStatus::NotEnqueued {
            c.status = CommandBufferStatus::Enqueued;
        }
    }

    /// `addCompletedHandler:` (called after the commands have run)
    pub fn add_completed_handler(&self, handler: impl FnOnce(&CommandBuffer) + Send + 'static) {
        self.inner.lock().unwrap().handlers.push(Box::new(handler));
    }

    /// `renderCommandEncoderWithDescriptor:` with one colour attachment that is
    /// cleared to `clear` and stored.
    pub fn new_render_command_encoder(&self, target: &Texture, clear: [f32; 4]) -> Result<RenderCommandEncoder> {
        let mut descriptor = RenderPassDescriptor::default();
        descriptor.set_color_attachment(0, target, Some(clear));
        self.new_render_command_encoder_with_descriptor(&descriptor)
    }

    /// `renderCommandEncoderWithDescriptor:`: any number of colour attachments and a depth
    /// attachment, all of the same size.
    pub fn new_render_command_encoder_with_descriptor(&self, descriptor: &RenderPassDescriptor) -> Result<RenderCommandEncoder> {
        let mut colors = Vec::new();
        let mut size: Option<(u32, u32)> = None;
        let mut samples: Option<u32> = None;
        let mut check_size = |t: &Texture| -> Result<()> {
            let d = t.inner.lock().unwrap();
            match size {
                None => size = Some((d.width, d.height)),
                Some(s) if s != (d.width, d.height) => return invalid("all attachments of a render pass must have the same size"),
                _ => {}
            }
            if *samples.get_or_insert(t.sample_count) != t.sample_count {
                return invalid("all attachments of a render pass must have the same sample count");
            }
            Ok(())
        };
        for (i, a) in descriptor.colors.iter().enumerate() {
            let Some(a) = a else { continue };
            if a.texture.pixel_format().integer().is_some() {
                return invalid("integer colour targets are not supported yet");
            }
            if !a.texture.pixel_format().is_color() {
                return invalid("a depth or stencil texture cannot be a colour target");
            }
            check_size(&a.texture)?;
            colors.push((i as u32, a.texture.clone(), a.clear_color));
        }
        let depth = match &descriptor.depth {
            Some(d) => {
                if d.texture.pixel_format() != PixelFormat::Depth32Float {
                    return invalid("the depth attachment must be a Depth32Float texture");
                }
                check_size(&d.texture)?;
                Some((d.texture.clone(), d.clear_depth))
            }
            None => None,
        };
        let stencil = match &descriptor.stencil {
            Some(s) => {
                if s.texture.pixel_format() != PixelFormat::Stencil8 {
                    return invalid("the stencil attachment must be a Stencil8 texture");
                }
                check_size(&s.texture)?;
                Some((s.texture.clone(), s.clear_stencil))
            }
            None => None,
        };
        let Some((width, height)) = size else { return invalid("a render pass needs at least one attachment") };
        let sample_count = samples.unwrap_or(1);
        let mut resolves = Vec::new();
        for (&index, target) in &descriptor.resolves {
            let Some(source) = colors.iter().find(|c| c.0 == index) else { return invalid("a resolve texture needs a colour attachment") };
            if sample_count == 1 || target.sample_count != 1 {
                return invalid("a resolve goes from a multisample texture to a single-sample one");
            }
            if (target.width(), target.height(), target.pixel_format()) != (width, height, source.1.pixel_format()) {
                return invalid("the resolve texture must have the size and format of its attachment");
            }
            resolves.push((index, target.clone()));
        }
        if let Some(target) = &descriptor.depth_resolve {
            if depth.is_none() || sample_count == 1 || target.sample_count != 1 {
                return invalid("a depth resolve goes from a multisample depth attachment to a single-sample texture");
            }
            if (target.width(), target.height(), target.pixel_format()) != (width, height, PixelFormat::Depth32Float) {
                return invalid("the depth resolve texture must have the size of the attachment and a depth format");
            }
        }
        if let Some(target) = &descriptor.stencil_resolve {
            if stencil.is_none() || sample_count == 1 || target.sample_count != 1 {
                return invalid("a stencil resolve goes from a multisample stencil attachment to a single-sample texture");
            }
            if (target.width(), target.height(), target.pixel_format()) != (width, height, PixelFormat::Stencil8) {
                return invalid("the stencil resolve texture must have the size of the attachment and a stencil format");
            }
        }
        let mut seen: Vec<&Texture> = Vec::new();
        for t in descriptor.stencil_resolve.iter().chain(descriptor.depth_resolve.iter()).chain(colors.iter().map(|c| &c.1).chain(depth.iter().map(|d| &d.0)).chain(stencil.iter().map(|s| &s.0)).chain(resolves.iter().map(|r| &r.1))) {
            if seen.iter().any(|o| Arc::ptr_eq(&o.inner, &t.inner)) {
                return invalid("a texture is used by two attachments");
            }
            seen.push(t);
        }
        let mut c = self.inner.lock().unwrap();
        if !matches!(c.status, CommandBufferStatus::NotEnqueued | CommandBufferStatus::Enqueued) {
            return invalid("the command buffer was already committed");
        }
        if c.encoder_open {
            return invalid("another encoder is still open: call end_encoding first");
        }
        c.encoder_open = true;
        drop(c);
        Ok(RenderCommandEncoder {
            cb: self.clone(),
            info: EncoderInfoBuilder::default(),
            pipeline: None,
            vertex: StageBindings::default(),
            fragment: StageBindings::default(),
            pass: Some(RenderPass { driver: self.queue.device.inner.driver.clone(), colors, depth, stencil, resolves, depth_resolve: descriptor.depth_resolve.clone(), stencil_resolve: descriptor.stencil_resolve.clone(), sample_count, visibility: descriptor.visibility_result_buffer.clone(), width, height, draws: Vec::new() }),
            fixed: raster::Fixed::default(),
            depth_state: None,
            visibility: None,
            fence_waits: Vec::new(),
            fence_updates: Vec::new(),
        })
    }

    /// `blitCommandEncoder`
    pub fn new_blit_command_encoder(&self) -> Result<BlitCommandEncoder> {
        let mut c = self.inner.lock().unwrap();
        if !matches!(c.status, CommandBufferStatus::NotEnqueued | CommandBufferStatus::Enqueued) {
            return invalid("the command buffer was already committed");
        }
        if c.encoder_open {
            return invalid("another encoder is still open: call end_encoding first");
        }
        c.encoder_open = true;
        drop(c);
        Ok(BlitCommandEncoder { cb: self.clone(), info: EncoderInfoBuilder::default(), ops: Vec::new(), ended: false })
    }

    /// `computeCommandEncoder`
    pub fn new_compute_command_encoder(&self) -> Result<ComputeCommandEncoder> {
        let mut c = self.inner.lock().unwrap();
        if !matches!(c.status, CommandBufferStatus::NotEnqueued | CommandBufferStatus::Enqueued) {
            return invalid("the command buffer was already committed");
        }
        if c.encoder_open {
            return invalid("another encoder is still open: call end_encoding first");
        }
        c.encoder_open = true;
        drop(c);
        Ok(ComputeCommandEncoder {
            cb: self.clone(),
            info: EncoderInfoBuilder::default(),
            pipeline: None,
            bindings: HashMap::new(),
            textures: HashMap::new(),
            tg_memory: HashMap::new(), samplers: HashMap::new(),
            calls: Vec::new(),
            fences: Vec::new(),
            ended: false,
        })
    }

    /// `commit`: runs the recorded commands. Problems are reported through
    /// [`status`](Self::status) and [`error`](Self::error), as in Metal. The commands run on the
    /// calling thread; if one waits for an event that has not reached its value, the command buffer
    /// stops there and carries on, on the thread that signals the event.
    pub fn commit(&self) {
        let calls = {
            let mut c = self.inner.lock().unwrap();
            if !matches!(c.status, CommandBufferStatus::NotEnqueued | CommandBufferStatus::Enqueued) {
                c.status = CommandBufferStatus::Error;
                c.error = Some(Error::InvalidArgument("the command buffer was committed twice".into()));
                self.changed.notify_all();
                return;
            }
            if c.encoder_open {
                c.status = CommandBufferStatus::Error;
                c.error = Some(Error::InvalidArgument("an encoder was not ended before commit".into()));
                self.changed.notify_all();
                return;
            }
            if !c.groups.is_empty() {
                c.status = CommandBufferStatus::Error;
                c.error = Some(Error::InvalidArgument("a debug group was pushed but not popped".into()));
                self.changed.notify_all();
                return;
            }
            c.status = CommandBufferStatus::Committed;
            Arc::new(std::mem::take(&mut c.commands))
        };
        self.run(calls, 0);
    }

    /// Run `calls[from..]`; stops early at a wait that is not yet satisfied.
    fn run(&self, calls: Arc<Vec<Command>>, from: usize) {
        if from == 0 {
            let handlers = {
                let mut c = self.inner.lock().unwrap();
                c.status = CommandBufferStatus::Scheduled;
                c.started = Some(now_seconds());
                std::mem::take(&mut c.scheduled_handlers)
            };
            self.changed.notify_all();
            for h in handlers {
                h(self);
            }
        }
        let mut failure = None;
        for i in from..calls.len() {
            let views: Vec<(&Texture, Option<Vec<u8>>)> = calls[i].buffer_textures().into_iter().map(|t| (t, t.pull())).collect();
            let result = match &calls[i] {
                Command::Compute(c) => c.run(),
                Command::ExecuteCompute(e) => e.run(),
                Command::Render(r) => r.run(),
                Command::Blit(b) => b.run(),
                Command::UpdateFence(f) => {
                    f.update();
                    Ok(())
                }
                Command::WaitFence(f) => f.check_updated(),
                Command::Sample { buffer, index } => {
                    buffer.sample(*index);
                    Ok(())
                }
                Command::Signal { event, value } => {
                    event.set(*value);
                    Ok(())
                }
                Command::Wait { event, value } => {
                    let (cb, rest) = (self.clone(), calls.clone());
                    if event.register(*value, Box::new(move || cb.run(rest, i + 1))).is_none() {
                        return; // resumed by `Event::set`
                    }
                    Ok(())
                }
            };
            if let Err(e) = result {
                failure = Some(e);
                self.inner.lock().unwrap().failed_at = Some(i);
                break;
            }
            for (texture, before) in views {
                texture.push(before);
            }
        }
        let handlers = {
            let mut c = self.inner.lock().unwrap();
            match failure {
                Some(e) => {
                    c.status = CommandBufferStatus::Error;
                    c.error = Some(e);
                }
                None => c.status = CommandBufferStatus::Completed,
            }
            c.finished = Some(now_seconds().max(c.started.unwrap_or(0.0)));
            std::mem::take(&mut c.handlers)
        };
        self.changed.notify_all();
        for h in handlers {
            h(self);
        }
    }

    /// `waitUntilScheduled`: returns at once for a command buffer that was not committed.
    pub fn wait_until_scheduled(&self) {
        let mut c = self.inner.lock().unwrap();
        while c.status == CommandBufferStatus::Committed {
            c = self.changed.wait(c).unwrap();
        }
    }

    /// `waitUntilCompleted`: blocks while the command buffer waits for an event; returns at once
    /// for a command buffer that was not committed.
    pub fn wait_until_completed(&self) {
        let mut c = self.inner.lock().unwrap();
        while matches!(c.status, CommandBufferStatus::Committed | CommandBufferStatus::Scheduled) {
            c = self.changed.wait(c).unwrap();
        }
    }

    /// `addScheduledHandler:` (called when the commands start to run)
    pub fn add_scheduled_handler(&self, handler: impl FnOnce(&CommandBuffer) + Send + 'static) {
        self.inner.lock().unwrap().scheduled_handlers.push(Box::new(handler));
    }

    /// `commandQueue`
    pub fn command_queue(&self) -> CommandQueue {
        self.queue.clone()
    }

    /// `device`
    pub fn device(&self) -> Device {
        self.queue.device.clone()
    }

    /// `kernelStartTime`: seconds since 1970 when the commands started; 0 before that.
    pub fn kernel_start_time(&self) -> f64 {
        self.inner.lock().unwrap().started.unwrap_or(0.0)
    }

    /// `kernelEndTime`: seconds since 1970 when the commands finished; 0 before that.
    pub fn kernel_end_time(&self) -> f64 {
        self.inner.lock().unwrap().finished.unwrap_or(0.0)
    }

    /// `GPUStartTime`. The CPU backend has no separate GPU, so this is the kernel start time.
    pub fn gpu_start_time(&self) -> f64 {
        self.kernel_start_time()
    }

    /// `GPUEndTime`. The CPU backend has no separate GPU, so this is the kernel end time.
    pub fn gpu_end_time(&self) -> f64 {
        self.kernel_end_time()
    }

    /// `pushDebugGroup:`
    pub fn push_debug_group(&self, label: &str) {
        self.inner.lock().unwrap().groups.push(label.to_string());
    }

    /// `popDebugGroup`: there must be a group to pop.
    pub fn pop_debug_group(&self) -> Result<()> {
        match self.inner.lock().unwrap().groups.pop() {
            Some(_) => Ok(()),
            None => invalid("popDebugGroup without a matching pushDebugGroup"),
        }
    }

    fn encode_event(&self, event: &Event, value: u64, signal: bool) -> Result<()> {
        let mut c = self.inner.lock().unwrap();
        if !matches!(c.status, CommandBufferStatus::NotEnqueued | CommandBufferStatus::Enqueued) {
            return invalid("the command buffer was already committed");
        }
        if c.encoder_open {
            return invalid("an encoder is still open: call end_encoding first");
        }
        let event = event.clone();
        c.commands.push(if signal { Command::Signal { event, value } } else { Command::Wait { event, value } });
        Ok(())
    }

    /// `encodeSignalEvent:value:`: sets the event's value when the commands before it have run.
    pub fn encode_signal_event(&self, event: &Event, value: u64) -> Result<()> {
        self.encode_event(event, value, true)
    }

    /// `encodeWaitForEvent:value:`: the commands after it wait until the event's value is at least `value`.
    pub fn encode_wait_for_event(&self, event: &Event, value: u64) -> Result<()> {
        self.encode_event(event, value, false)
    }
}

// ------------------------------------------------------------------ fences

struct FenceInner {
    device: Device,
    label: Mutex<Option<String>>,
    updated: Mutex<bool>,
}

/// `MTLFence`: orders passes of one queue. Commands run in the order they were encoded, so a fence
/// only has to be updated before it is waited on; waiting for one that was not updated is an
/// error of the command buffer (Metal would hang).
#[derive(Clone)]
pub struct Fence {
    inner: Arc<FenceInner>,
}

impl Fence {
    /// `device`
    pub fn device(&self) -> Device {
        self.inner.device.clone()
    }

    /// `label`
    pub fn label(&self) -> Option<String> {
        self.inner.label.lock().unwrap().clone()
    }

    /// `setLabel:`
    pub fn set_label(&self, label: &str) {
        *self.inner.label.lock().unwrap() = Some(label.to_string());
    }

    fn update(&self) {
        *self.inner.updated.lock().unwrap() = true;
    }

    fn check_updated(&self) -> Result<()> {
        if *self.inner.updated.lock().unwrap() {
            Ok(())
        } else {
            Err(Error::Execution("waitForFence: the fence was not updated by an earlier pass".into()))
        }
    }
}

// ------------------------------------------------------------------ events

type Waiter = Box<dyn FnOnce() + Send>;

struct EventState {
    value: u64,
    waiters: Vec<(u64, Waiter)>,
}

struct EventInner {
    device: Device,
    label: Mutex<Option<String>>,
    state: Mutex<EventState>,
    changed: Condvar,
}

/// `MTLEvent`, and `MTLSharedEvent` (every event here has the shared-event methods).
#[derive(Clone)]
pub struct Event {
    inner: Arc<EventInner>,
}

/// `MTLSharedEvent`
pub type SharedEvent = Event;

impl Event {
    fn new(device: Device) -> Event {
        Event { inner: Arc::new(EventInner { device, label: Mutex::new(None), state: Mutex::new(EventState { value: 0, waiters: Vec::new() }), changed: Condvar::new() }) }
    }

    /// `device`
    pub fn device(&self) -> Device {
        self.inner.device.clone()
    }

    /// `label`
    pub fn label(&self) -> Option<String> {
        self.inner.label.lock().unwrap().clone()
    }

    /// `setLabel:`
    pub fn set_label(&self, label: &str) {
        *self.inner.label.lock().unwrap() = Some(label.to_string());
    }

    /// `signaledValue`
    pub fn signaled_value(&self) -> u64 {
        self.inner.state.lock().unwrap().value
    }

    /// `setSignaledValue:`: command buffers and listeners waiting for a value up to this one go on.
    pub fn set_signaled_value(&self, value: u64) {
        self.set(value);
    }

    fn set(&self, value: u64) {
        let ready: Vec<Waiter> = {
            let mut s = self.inner.state.lock().unwrap();
            s.value = value;
            let (ready, keep): (Vec<_>, Vec<_>) = std::mem::take(&mut s.waiters).into_iter().partition(|(v, _)| *v <= value);
            s.waiters = keep;
            ready.into_iter().map(|(_, f)| f).collect()
        };
        self.inner.changed.notify_all();
        for f in ready {
            f();
        }
    }

    /// Run `f` later, when the value reaches `value`. If it already has, `f` comes back unused
    /// and the caller decides what to do with it.
    fn register(&self, value: u64, f: Waiter) -> Option<Waiter> {
        let mut s = self.inner.state.lock().unwrap();
        if s.value >= value {
            return Some(f);
        }
        s.waiters.push((value, f));
        None
    }

    /// `waitUntilSignaledValue:timeoutMS:`: true if the event reached `value` in time.
    pub fn wait_until_signaled_value(&self, value: u64, timeout_ms: u64) -> bool {
        let s = self.inner.state.lock().unwrap();
        let (s, _) = self.inner.changed.wait_timeout_while(s, Duration::from_millis(timeout_ms), |s| s.value < value).unwrap();
        s.value >= value
    }

    /// `notifyListener:atValue:block:`: `block` runs once, when the value reaches `value`
    /// (at once if it already has), on the thread that signals.
    pub fn notify_listener(&self, value: u64, block: impl FnOnce(&Event, u64) + Send + 'static) {
        let event = self.clone();
        let run: Waiter = Box::new(move || block(&event, value));
        if let Some(run) = self.register(value, run) {
            run();
        }
    }
}

// ------------------------------------------------------------------- heaps

struct HeapInner {
    device: Device,
    size: usize,
    mode: StorageMode,
    label: Mutex<Option<String>>,
    /// (offset, length) of the live buffers, sorted by offset
    live: Mutex<Vec<(usize, usize)>>,
}

/// Buffers made from a heap start at a multiple of this.
const HEAP_ALIGNMENT: usize = 256;

fn align_up(n: usize, a: usize) -> usize {
    n.div_ceil(a) * a
}

impl HeapInner {
    /// The first place of `len` bytes (a multiple of the alignment) that is free.
    fn place(&self, len: usize) -> Option<usize> {
        let mut live = self.live.lock().unwrap();
        let mut at = 0;
        let mut slot = None;
        for (i, &(o, l)) in live.iter().enumerate() {
            let start = align_up(at, HEAP_ALIGNMENT);
            if start + len <= o {
                slot = Some((i, start));
                break;
            }
            at = o + l;
        }
        let (i, start) = match slot {
            Some(x) => x,
            None => {
                let start = align_up(at, HEAP_ALIGNMENT);
                if start + len > self.size {
                    return None;
                }
                (live.len(), start)
            }
        };
        live.insert(i, (start, len));
        Some(start)
    }

    fn free(&self, offset: usize) {
        self.live.lock().unwrap().retain(|&(o, _)| o != offset);
    }
}

/// `MTLHeap`
#[derive(Clone)]
pub struct Heap {
    inner: Arc<HeapInner>,
}

impl Heap {
    /// `device`
    pub fn device(&self) -> Device {
        self.inner.device.clone()
    }

    /// `label`
    pub fn label(&self) -> Option<String> {
        self.inner.label.lock().unwrap().clone()
    }

    /// `setLabel:`
    pub fn set_label(&self, label: &str) {
        *self.inner.label.lock().unwrap() = Some(label.to_string());
    }

    /// `storageMode`
    pub fn storage_mode(&self) -> StorageMode {
        self.inner.mode
    }

    /// `size`
    pub fn size(&self) -> usize {
        self.inner.size
    }

    /// `usedSize`: the bytes taken by the buffers and textures that are alive (each rounded up to 256).
    pub fn used_size(&self) -> usize {
        self.inner.live.lock().unwrap().iter().map(|&(_, l)| l).sum()
    }

    /// `currentAllocatedSize`
    pub fn current_allocated_size(&self) -> usize {
        self.used_size()
    }

    /// `maxAvailableSizeWithAlignment:`: the biggest buffer that still fits, when it must start at a
    /// multiple of `alignment`.
    pub fn max_available_size_with_alignment(&self, alignment: usize) -> usize {
        let a = alignment.max(HEAP_ALIGNMENT).next_power_of_two();
        let live = self.inner.live.lock().unwrap();
        let mut best = 0;
        let mut at = 0;
        for &(o, l) in live.iter() {
            let start = align_up(at, a);
            if start < o {
                best = best.max(o - start);
            }
            at = o + l;
        }
        let start = align_up(at, a);
        if start < self.inner.size {
            best = best.max(self.inner.size - start);
        }
        best
    }

    /// `newBufferWithLength:options:`: `Ok(None)` when there is no room, as Metal returns nil.
    pub fn new_buffer(&self, length: usize, mode: StorageMode) -> Result<Option<Buffer>> {
        if length == 0 {
            return invalid("a buffer needs a length greater than zero");
        }
        if mode != self.inner.mode {
            return invalid("a buffer in a heap must have the storage mode of the heap");
        }
        let Some(offset) = self.inner.place(align_up(length, HEAP_ALIGNMENT)) else { return Ok(None) };
        let inner = BufferInner { data: Mutex::new(vec![0u8; length]), length, mode, label: Mutex::new(None), heap: Some((self.inner.clone(), offset)), address: Default::default() };
        Ok(Some(Buffer { inner: Arc::new(inner) }))
    }

    /// `newTextureWithDescriptor:` for a 2D texture or array with mip levels. It takes as many
    /// bytes of the heap as its pixels, rounded up to 256. `Ok(None)` when there is no room.
    pub fn new_texture_2d_array(&self, format: PixelFormat, width: u32, height: u32, layers: u32, levels: u32) -> Result<Option<Texture>> {
        let mut texture = self.inner.device.new_texture_2d_array(format, width, height, layers, levels)?;
        let length = texture.inner.lock().unwrap().data.len();
        let Some(offset) = self.inner.place(align_up(length, HEAP_ALIGNMENT)) else { return Ok(None) };
        texture.heap = Some(Arc::new(HeapSlot { heap: self.inner.clone(), offset }));
        Ok(Some(texture))
    }
}

// ----------------------------------------------------------------- encoder

#[derive(Clone)]
enum Binding {
    Buffer { buffer: Buffer, offset: usize },
    Bytes(Vec<u8>),
}

/// Working copies of the buffers and textures one shader stage can touch.
struct Resources {
    space: BufferSpace,
    offsets: HashMap<u32, i64>,
    owners: Vec<Option<Buffer>>,
    texture_owners: Vec<Texture>,
}

impl Resources {
    /// A resource bound at several indices is copied once, so the slots see the same data.
    fn load(bindings: &HashMap<u32, Binding>, textures: &HashMap<u32, Texture>) -> Resources {
        let mut space = BufferSpace::default();
        let mut owners: Vec<Option<Buffer>> = Vec::new();
        let mut by_ptr: HashMap<*const BufferInner, usize> = HashMap::new();
        let mut offsets: HashMap<u32, i64> = HashMap::new();
        for (slot, b) in bindings {
            match b {
                Binding::Buffer { buffer, offset } => {
                    let key = Arc::as_ptr(&buffer.inner);
                    let idx = match by_ptr.get(&key) {
                        Some(i) => *i,
                        None => {
                            space.data.push(buffer.inner.data.lock().unwrap().clone());
                            owners.push(Some(buffer.clone()));
                            by_ptr.insert(key, space.data.len() - 1);
                            space.data.len() - 1
                        }
                    };
                    space.slots.insert(*slot, idx);
                    offsets.insert(*slot, *offset as i64);
                }
                Binding::Bytes(bytes) => {
                    space.data.push(bytes.clone());
                    owners.push(None);
                    space.slots.insert(*slot, space.data.len() - 1);
                }
            }
        }
        let mut texture_owners: Vec<Texture> = Vec::new();
        for (slot, t) in textures {
            let idx = match texture_owners.iter().position(|o| Arc::ptr_eq(&o.inner, &t.inner)) {
                Some(i) => i,
                None => {
                    space.textures.push(t.inner.lock().unwrap().clone());
                    texture_owners.push(t.clone());
                    space.textures.len() - 1
                }
            };
            space.texture_slots.insert(*slot, idx);
        }
        Resources { space, offsets, owners, texture_owners }
    }

    /// Whether a shader has written to any buffer.
    fn changed(&self) -> bool {
        self.owners.iter().zip(&self.space.data).any(|(owner, data)| owner.as_ref().is_some_and(|b| *b.inner.data.lock().unwrap() != *data))
    }

    /// Copy what the shaders wrote back into the real resources.
    fn store(mut self) {
        for (i, owner) in self.owners.iter().enumerate() {
            if let Some(buffer) = owner {
                *buffer.inner.data.lock().unwrap() = std::mem::take(&mut self.space.data[i]);
            }
        }
        for (owner, data) in self.texture_owners.iter().zip(self.space.textures) {
            *owner.inner.lock().unwrap() = data;
        }
    }
}

enum Command {
    Compute(ComputeCall),
    /// `executeCommandsInBuffer:` in a compute encoder
    ExecuteCompute(indirect::ExecuteCompute),
    Render(RenderPass),
    Blit(BlitOp),
    /// `encodeSignalEvent:value:`
    Signal { event: Event, value: u64 },
    /// `encodeWaitForEvent:value:`
    Wait { event: Event, value: u64 },
    /// `updateFence:` and `waitForFence:` outside a blit pass (compute and render encoders)
    UpdateFence(Fence),
    WaitFence(Fence),
    /// `sampleCountersInBuffer:` in a compute encoder
    Sample { buffer: CounterSampleBuffer, index: usize },
}

impl Command {
    /// The textures on buffers that this command touches, each once.
    fn buffer_textures(&self) -> Vec<&Texture> {
        let mut all: Vec<&Texture> = Vec::new();
        match self {
            Command::Compute(c) => all.extend(c.textures.values()),
            Command::ExecuteCompute(e) => all.extend(e.inherited.textures.values()),
            Command::Render(r) => {
                all.extend(r.colors.iter().map(|c| &c.1));
                for item in &r.draws {
                    let (vertex, fragment) = item.stages();
                    all.extend(vertex.textures.values());
                    all.extend(fragment.textures.values());
                }
            }
            Command::Blit(b) => match b {
                BlitOp::TexToTex { src, dst, .. } | BlitOp::Images { src, dst, .. } => all.extend([src, dst]),
                BlitOp::BufToTex { tex, .. } | BlitOp::TexToBuf { tex, .. } | BlitOp::Mipmaps(tex) => all.push(tex),
                BlitOp::Copy { .. } | BlitOp::Fill { .. } | BlitOp::ResetCommands { .. } | BlitOp::CopyCommands { .. } | BlitOp::Sample { .. } | BlitOp::Resolve { .. } | BlitOp::UpdateFence(_) | BlitOp::WaitFence(_) => {}
            },
            Command::Signal { .. } | Command::Wait { .. } | Command::Sample { .. } | Command::UpdateFence(_) | Command::WaitFence(_) => {}
        }
        all.retain(|t| t.backing.is_some());
        all.sort_by_key(|t| Arc::as_ptr(&t.inner) as usize);
        all.dedup_by_key(|t| Arc::as_ptr(&t.inner) as usize);
        all
    }
}

struct ComputeCall {
    pipeline: ComputePipelineState,
    bindings: HashMap<u32, Binding>,
    textures: HashMap<u32, Texture>,
    tg_memory: HashMap<u32, usize>,
    samplers: HashMap<u32, SamplerDescriptor>,
    dispatch: Dispatch,
    /// where to read the threadgroup counts when the command runs
    indirect: Option<(Buffer, usize)>,
}

impl ComputeCall {
    fn run(&self) -> Result<()> {
        let mut res = Resources::load(&self.bindings, &self.textures);
        let space = &mut res.space;
        space.group.arg_sizes = self.tg_memory.clone();
        space.samplers = self.samplers.clone();
        let mut dispatch = self.dispatch.clone();
        if let Some((buffer, offset)) = &self.indirect {
            dispatch.threadgroups = command_words(buffer, *offset)?;
        }
        let inner = &self.pipeline.inner;
        // a driver only gets work that is all buffers
        match &inner.kernel {
            Some(kernel) if (space.textures.is_empty() && space.samplers.is_empty()) || kernel.supports_textures() => kernel
                .dispatch(crate::driver::ComputeWork {
                    buffers: &mut space.data,
                    slots: &space.slots,
                    offsets: &res.offsets,
                    threadgroup_memory: &self.tg_memory,
                    textures: &mut space.textures,
                    texture_slots: &space.texture_slots,
                    samplers: &space.samplers,
                    dispatch,
                })
                .map_err(|e| Error::Execution(format!("{}: {e}", inner.name)))?,
            _ => {
                cpu::dispatch_compute(&inner.module, &inner.entry, space, &res.offsets, &dispatch)
                    .map_err(|e| Error::Execution(format!("{}: {e}", inner.name)))?;
            }
        }
        res.store();
        Ok(())
    }
}

mod indirect;
mod metal4;
pub use metal4::{ArgumentTable, ArgumentTableDescriptor, CommandAllocator, CommitFeedback, Mtl4CommandBuffer, Mtl4CommandQueue, Mtl4ComputeCommandEncoder, ResidencySet};
pub use indirect::{IndirectCommandBuffer, IndirectCommandBufferDescriptor, IndirectCommandTypes, IndirectComputeCommand, IndirectRenderCommand};

fn check_threadgroup(p: &ComputePipelineState, tpt: Size, tg_memory: &HashMap<u32, usize>) -> Result<()> {
    if tpt.width == 0 || tpt.height == 0 || tpt.depth == 0 {
        return invalid("threads per threadgroup must not be zero");
    }
    if tpt.volume() > p.max_total_threads_per_threadgroup() {
        return invalid(format!(
            "{} threads per threadgroup is more than maxTotalThreadsPerThreadgroup ({})",
            tpt.volume(),
            p.max_total_threads_per_threadgroup()
        ));
    }
    let total = p.inner.static_tg + tg_memory.values().sum::<usize>();
    if total > MAX_THREADGROUP_MEMORY {
        return invalid(format!("threadgroup memory of {total} bytes is more than the {MAX_THREADGROUP_MEMORY} bytes allowed"));
    }
    Ok(())
}

/// `MTLComputeCommandEncoder`
pub struct ComputeCommandEncoder {
    cb: CommandBuffer,
    info: EncoderInfoBuilder,
    pipeline: Option<ComputePipelineState>,
    bindings: HashMap<u32, Binding>,
    textures: HashMap<u32, Texture>,
    tg_memory: HashMap<u32, usize>,
    samplers: HashMap<u32, SamplerDescriptor>,
    calls: Vec<Command>,
    /// fence commands, with the number of dispatches before each
    fences: Vec<(usize, Command)>,
    ended: bool,
}

impl ComputeCommandEncoder {
    /// `sampleCountersInBuffer:atSampleIndex:withBarrier:`: taken after the dispatches encoded
    /// before it. Commands run in order here, so the barrier changes nothing.
    pub fn sample_counters_in_buffer(&mut self, buffer: &CounterSampleBuffer, index: usize, _barrier: bool) -> Result<()> {
        buffer.check_index(index)?;
        self.fences.push((self.calls.len(), Command::Sample { buffer: buffer.clone(), index }));
        Ok(())
    }

    /// `label`
    pub fn label(&self) -> Option<String> {
        self.info.label.clone()
    }

    /// `setLabel:`
    pub fn set_label(&mut self, label: &str) {
        self.info.label = Some(label.to_string());
    }

    /// `insertDebugSignpost:`: reported in [`CommandBuffer::encoder_infos`].
    pub fn insert_debug_signpost(&mut self, name: &str) {
        self.info.signposts.push(name.to_string());
    }

    /// `updateFence:`: the fence is updated when the dispatches before it have run.
    pub fn update_fence(&mut self, fence: &Fence) {
        self.fences.push((self.calls.len(), Command::UpdateFence(fence.clone())));
    }

    /// `waitForFence:`: an error of the command buffer if the fence was not updated before.
    pub fn wait_for_fence(&mut self, fence: &Fence) {
        self.fences.push((self.calls.len(), Command::WaitFence(fence.clone())));
    }

    /// `setComputePipelineState:`
    pub fn set_compute_pipeline_state(&mut self, pipeline: &ComputePipelineState) {
        self.pipeline = Some(pipeline.clone());
    }

    /// `setBuffer:offset:atIndex:` (pass `None` to clear a slot)
    pub fn set_buffer(&mut self, buffer: Option<&Buffer>, offset: usize, index: u32) -> Result<()> {
        if index >= MAX_BUFFER_BINDINGS {
            return invalid(format!("buffer index {index} is not below {MAX_BUFFER_BINDINGS}"));
        }
        match buffer {
            None => {
                self.bindings.remove(&index);
            }
            Some(b) => {
                if offset > b.length() {
                    return invalid("buffer offset is past the end of the buffer");
                }
                self.bindings.insert(index, Binding::Buffer { buffer: b.clone(), offset });
            }
        }
        Ok(())
    }

    /// `setTexture:atIndex:` (pass `None` to clear a slot)
    pub fn set_texture(&mut self, texture: Option<&Texture>, index: u32) -> Result<()> {
        if index >= MAX_TEXTURE_BINDINGS {
            return invalid(format!("texture index {index} is not below {MAX_TEXTURE_BINDINGS}"));
        }
        match texture {
            None => self.textures.remove(&index),
            Some(t) => {
                t.single_sample()?;
                self.textures.insert(index, t.clone())
            }
        };
        Ok(())
    }

    /// `setSamplerState:atIndex:` (pass `None` to clear a slot)
    pub fn set_sampler_state(&mut self, sampler: Option<&SamplerState>, index: u32) -> Result<()> {
        check_sampler_index(index)?;
        match sampler {
            None => self.samplers.remove(&index),
            Some(s) => self.samplers.insert(index, s.descriptor),
        };
        Ok(())
    }

    /// `setBytes:length:atIndex:`
    pub fn set_bytes(&mut self, bytes: &[u8], index: u32) -> Result<()> {
        if index >= MAX_BUFFER_BINDINGS {
            return invalid(format!("buffer index {index} is not below {MAX_BUFFER_BINDINGS}"));
        }
        if bytes.is_empty() || bytes.len() > MAX_SET_BYTES {
            return invalid(format!("set_bytes takes between 1 and {MAX_SET_BYTES} bytes"));
        }
        self.bindings.insert(index, Binding::Bytes(bytes.to_vec()));
        Ok(())
    }

    /// `setThreadgroupMemoryLength:atIndex:`: bytes of threadgroup memory for the
    /// kernel's `[[threadgroup(index)]]` argument. A length of 0 clears the slot.
    pub fn set_threadgroup_memory_length(&mut self, length: usize, index: u32) -> Result<()> {
        if index >= MAX_BUFFER_BINDINGS {
            return invalid(format!("threadgroup memory index {index} is not below {MAX_BUFFER_BINDINGS}"));
        }
        if length > MAX_THREADGROUP_MEMORY {
            return invalid(format!("{length} bytes is more than the {MAX_THREADGROUP_MEMORY} bytes of threadgroup memory"));
        }
        if length == 0 {
            self.tg_memory.remove(&index);
        } else {
            self.tg_memory.insert(index, length);
        }
        Ok(())
    }

    fn check_threads(&self, tpt: Size) -> Result<ComputePipelineState> {
        let p = self.pipeline.clone().ok_or_else(|| Error::InvalidArgument("no compute pipeline state is set".into()))?;
        check_threadgroup(&p, tpt, &self.tg_memory)?;
        Ok(p)
    }

    /// `dispatchThreadgroups:threadsPerThreadgroup:`
    pub fn dispatch_threadgroups(&mut self, threadgroups_per_grid: Size, threads_per_threadgroup: Size) -> Result<()> {
        let p = self.check_threads(threads_per_threadgroup)?;
        let d = Dispatch {
            threadgroups: threadgroups_per_grid.to_u32()?,
            threads_per_threadgroup: threads_per_threadgroup.to_u32()?,
            grid_threads: None,
        };
        self.calls.push(Command::Compute(ComputeCall { pipeline: p, bindings: self.bindings.clone(), textures: self.textures.clone(), tg_memory: self.tg_memory.clone(), samplers: self.samplers.clone(), dispatch: d, indirect: None }));
        Ok(())
    }

    /// `dispatchThreads:threadsPerThreadgroup:` (the last threadgroups may be smaller)
    pub fn dispatch_threads(&mut self, threads_per_grid: Size, threads_per_threadgroup: Size) -> Result<()> {
        let p = self.check_threads(threads_per_threadgroup)?;
        let grid = threads_per_grid.to_u32()?;
        let tpt = threads_per_threadgroup.to_u32()?;
        let groups = [grid[0].div_ceil(tpt[0]), grid[1].div_ceil(tpt[1]), grid[2].div_ceil(tpt[2])];
        let d = Dispatch { threadgroups: groups, threads_per_threadgroup: tpt, grid_threads: Some(grid) };
        self.calls.push(Command::Compute(ComputeCall { pipeline: p, bindings: self.bindings.clone(), textures: self.textures.clone(), tg_memory: self.tg_memory.clone(), samplers: self.samplers.clone(), dispatch: d, indirect: None }));
        Ok(())
    }

    /// `dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:`: three
    /// `u32` threadgroup counts, read when the command buffer runs.
    pub fn dispatch_threadgroups_indirect(&mut self, arguments: &Buffer, offset: usize, threads_per_threadgroup: Size) -> Result<()> {
        if offset % 4 != 0 || offset.checked_add(12).map_or(true, |e| e > arguments.length()) {
            return invalid("the indirect arguments must be 4-byte aligned and inside the buffer");
        }
        self.dispatch_threadgroups(Size::new(0, 0, 0), threads_per_threadgroup)?;
        if let Some(Command::Compute(call)) = self.calls.last_mut() {
            call.indirect = Some((arguments.clone(), offset));
        }
        Ok(())
    }

    /// `endEncoding`
    pub fn end_encoding(mut self) {
        self.finish();
    }

    fn finish(&mut self) {
        if self.ended {
            return;
        }
        self.ended = true;
        let mut c = self.cb.inner.lock().unwrap();
        let start = c.commands.len();
        let mut fences = std::mem::take(&mut self.fences).into_iter().peekable();
        for (i, call) in std::mem::take(&mut self.calls).into_iter().enumerate() {
            while let Some((_, cmd)) = fences.next_if(|(at, _)| *at <= i) {
                c.commands.push(cmd);
            }
            c.commands.push(call);
        }
        c.commands.extend(fences.map(|(_, cmd)| cmd));
        self.info.record(&mut c, start);
        c.encoder_open = false;
    }
}

// -------------------------------------------------------------------- blit

enum BlitOp {
    Copy { src: Buffer, src_offset: usize, dst: Buffer, dst_offset: usize, size: usize },
    Fill { buffer: Buffer, start: usize, end: usize, value: u8 },
    TexToTex { src: Texture, dst: Texture, from: TexRegion, to: TexRegion },
    BufToTex { buf: Buffer, offset: usize, bytes_per_row: usize, tex: Texture, to: TexRegion },
    TexToBuf { tex: Texture, from: TexRegion, buf: Buffer, offset: usize, bytes_per_row: usize },
    /// whole images: `count` slices and `levels` levels, with the same sizes on both sides
    Images { src: Texture, dst: Texture, src_slice: u32, src_level: u32, dst_slice: u32, dst_level: u32, slices: u32, levels: u32 },
    Mipmaps(Texture),
    Sample { buffer: CounterSampleBuffer, index: usize },
    ResetCommands { commands: IndirectCommandBuffer, range: std::ops::Range<usize> },
    CopyCommands { src: IndirectCommandBuffer, range: std::ops::Range<usize>, dst: IndirectCommandBuffer, index: usize },
    Resolve { samples: CounterSampleBuffer, range: std::ops::Range<usize>, dst: Buffer, dst_offset: usize },
    UpdateFence(Fence),
    WaitFence(Fence),
}

/// A rectangle of one image of a texture.
#[derive(Clone, Copy)]
struct TexRegion {
    slice: u32,
    level: u32,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
}

impl TexRegion {
    /// Where row `row` of the region starts in the texture's bytes.
    fn row_start(&self, t: &TextureData, row: u32) -> usize {
        let (lw, _) = t.level_size(self.level);
        t.image_range(self.level, self.slice).start + ((self.y + row) as usize * lw as usize + self.x as usize) * t.format.bytes_per_pixel()
    }
}

fn check_region(t: &Texture, slice: u32, level: u32, origin: (u32, u32), size: (u32, u32)) -> Result<TexRegion> {
    t.single_sample()?;
    let d = t.inner.lock().unwrap();
    if slice >= d.layers || level >= d.levels {
        return invalid("no such mip level or slice");
    }
    if size.0 == 0 || size.1 == 0 {
        return invalid("a copy needs a size greater than zero");
    }
    let (lw, lh) = d.level_size(level);
    if origin.0.checked_add(size.0).map_or(true, |e| e > lw) || origin.1.checked_add(size.1).map_or(true, |e| e > lh) {
        return invalid("the region is outside the texture level");
    }
    Ok(TexRegion { slice, level, x: origin.0, y: origin.1, w: size.0, h: size.1 })
}

fn check_buffer_rows(b: &Buffer, offset: usize, bytes_per_row: usize, region: &TexRegion, bpp: usize) -> Result<()> {
    let row = region.w as usize * bpp;
    if bytes_per_row < row {
        return invalid("bytes per row is less than the width of the region in bytes");
    }
    let end = (region.h as usize - 1).checked_mul(bytes_per_row).and_then(|n| n.checked_add(row)).and_then(|n| n.checked_add(offset));
    if end.map_or(true, |e| e > b.length()) {
        return invalid("the rows are outside the buffer");
    }
    Ok(())
}

impl BlitOp {
    fn run(&self) -> Result<()> {
        match self {
            BlitOp::Copy { src, src_offset, dst, dst_offset, size } => {
                if Arc::ptr_eq(&src.inner, &dst.inner) {
                    // same buffer: ranges were checked not to overlap
                    let mut d = dst.inner.data.lock().unwrap();
                    d.copy_within(*src_offset..*src_offset + *size, *dst_offset);
                } else {
                    let s = src.inner.data.lock().unwrap();
                    let mut d = dst.inner.data.lock().unwrap();
                    d[*dst_offset..*dst_offset + *size].copy_from_slice(&s[*src_offset..*src_offset + *size]);
                }
            }
            BlitOp::Fill { buffer, start, end, value } => {
                buffer.inner.data.lock().unwrap()[*start..*end].fill(*value);
            }
            BlitOp::TexToTex { src, dst, from, to } => {
                let bpp;
                let rows: Vec<Vec<u8>> = {
                    let s = src.inner.lock().unwrap();
                    bpp = s.format.bytes_per_pixel();
                    (0..from.h).map(|r| { let o = from.row_start(&s, r); s.data[o..o + from.w as usize * bpp].to_vec() }).collect()
                };
                let mut d = dst.inner.lock().unwrap();
                for (r, row) in rows.iter().enumerate() {
                    let o = to.row_start(&d, r as u32);
                    d.data[o..o + row.len()].copy_from_slice(row);
                }
            }
            BlitOp::BufToTex { buf, offset, bytes_per_row, tex, to } => {
                let b = buf.inner.data.lock().unwrap();
                let mut t = tex.inner.lock().unwrap();
                let row = to.w as usize * t.format.bytes_per_pixel();
                for r in 0..to.h {
                    let o = to.row_start(&t, r);
                    let from = offset + r as usize * bytes_per_row;
                    t.data[o..o + row].copy_from_slice(&b[from..from + row]);
                }
            }
            BlitOp::TexToBuf { tex, from, buf, offset, bytes_per_row } => {
                let t = tex.inner.lock().unwrap();
                let mut b = buf.inner.data.lock().unwrap();
                let row = from.w as usize * t.format.bytes_per_pixel();
                for r in 0..from.h {
                    let o = from.row_start(&t, r);
                    let at = offset + r as usize * bytes_per_row;
                    b[at..at + row].copy_from_slice(&t.data[o..o + row]);
                }
            }
            BlitOp::Sample { buffer, index } => buffer.sample(*index),
            BlitOp::ResetCommands { commands, range } => commands.reset(range.clone())?,
            BlitOp::CopyCommands { src, range, dst, index } => src.copy_to(range.clone(), dst, *index)?,
            BlitOp::Resolve { samples, range, dst, dst_offset } => {
                let bytes: Vec<u8> = samples.values(range.clone()).iter().flat_map(|v| v.to_le_bytes()).collect();
                dst.inner.data.lock().unwrap()[*dst_offset..*dst_offset + bytes.len()].copy_from_slice(&bytes);
            }
            BlitOp::UpdateFence(f) => f.update(),
            BlitOp::WaitFence(f) => f.check_updated()?,
            BlitOp::Mipmaps(tex) => {
                let mut t = tex.inner.lock().unwrap();
                let (layers, levels, format) = (t.layers, t.levels, t.format);
                for layer in 0..layers {
                    for level in 1..levels {
                        let (sw, sh) = t.level_size(level - 1);
                        let (dw, dh) = t.level_size(level);
                        let src = t.data[t.image_range(level - 1, layer)].to_vec();
                        let bpp = format.bytes_per_pixel();
                        let mut out = Vec::with_capacity(dw as usize * dh as usize * bpp);
                        for y in 0..dh {
                            for x in 0..dw {
                                // a 2x2 box, clamped at the edge of an odd-sized level
                                let xs = [(2 * x).min(sw - 1), (2 * x + 1).min(sw - 1)];
                                let ys = [(2 * y).min(sh - 1), (2 * y + 1).min(sh - 1)];
                                TextureData::box_filter(format, &src, sw, xs, ys, &mut out);
                            }
                        }
                        let range = t.image_range(level, layer);
                        t.data[range].copy_from_slice(&out);
                    }
                }
            }
            BlitOp::Images { src, dst, src_slice, src_level, dst_slice, dst_level, slices, levels } => {
                let mut images: Vec<(u32, u32, Vec<u8>)> = Vec::new();
                {
                    let s = src.inner.lock().unwrap();
                    for l in 0..*levels {
                        for k in 0..*slices {
                            images.push((l, k, s.data[s.image_range(src_level + l, src_slice + k)].to_vec()));
                        }
                    }
                }
                let mut d = dst.inner.lock().unwrap();
                for (l, k, bytes) in images {
                    let range = d.image_range(dst_level + l, dst_slice + k);
                    d.data[range].copy_from_slice(&bytes);
                }
            }
        }
        Ok(())
    }
}

/// `MTLBlitCommandEncoder`
pub struct BlitCommandEncoder {
    cb: CommandBuffer,
    info: EncoderInfoBuilder,
    ops: Vec<BlitOp>,
    ended: bool,
}

impl BlitCommandEncoder {
    /// `sampleCountersInBuffer:atSampleIndex:withBarrier:`
    pub fn sample_counters_in_buffer(&mut self, buffer: &CounterSampleBuffer, index: usize, _barrier: bool) -> Result<()> {
        buffer.check_index(index)?;
        self.ops.push(BlitOp::Sample { buffer: buffer.clone(), index });
        Ok(())
    }

    /// `resolveCounters:inRange:destinationBuffer:destinationOffset:`: one little-endian `u64`
    /// per sample.
    pub fn resolve_counters(&mut self, samples: &CounterSampleBuffer, range: std::ops::Range<usize>, dst: &Buffer, dst_offset: usize) -> Result<()> {
        samples.check_range(&range)?;
        if dst_offset % 8 != 0 {
            return invalid("the destination offset must be a multiple of 8");
        }
        if (range.end - range.start).checked_mul(8).and_then(|n| n.checked_add(dst_offset)).map_or(true, |e| e > dst.length()) {
            return invalid("the results do not fit in the destination buffer");
        }
        self.ops.push(BlitOp::Resolve { samples: samples.clone(), range, dst: dst.clone(), dst_offset });
        Ok(())
    }

    /// `label`
    pub fn label(&self) -> Option<String> {
        self.info.label.clone()
    }

    /// `setLabel:`
    pub fn set_label(&mut self, label: &str) {
        self.info.label = Some(label.to_string());
    }

    /// `insertDebugSignpost:`: reported in [`CommandBuffer::encoder_infos`].
    pub fn insert_debug_signpost(&mut self, name: &str) {
        self.info.signposts.push(name.to_string());
    }

    /// `copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:`
    pub fn copy_from_buffer(&mut self, src: &Buffer, src_offset: usize, dst: &Buffer, dst_offset: usize, size: usize) -> Result<()> {
        if src_offset.checked_add(size).map_or(true, |e| e > src.length()) {
            return invalid("the source range is outside the source buffer");
        }
        if dst_offset.checked_add(size).map_or(true, |e| e > dst.length()) {
            return invalid("the destination range is outside the destination buffer");
        }
        if Arc::ptr_eq(&src.inner, &dst.inner) {
            let (a, b) = (src_offset, dst_offset);
            if a < b + size && b < a + size {
                return invalid("source and destination ranges overlap in the same buffer");
            }
        }
        self.ops.push(BlitOp::Copy { src: src.clone(), src_offset, dst: dst.clone(), dst_offset, size });
        Ok(())
    }

    /// `fillBuffer:range:value:`
    pub fn fill_buffer(&mut self, buffer: &Buffer, start: usize, length: usize, value: u8) -> Result<()> {
        let end = match start.checked_add(length) {
            Some(e) if e <= buffer.length() => e,
            _ => return invalid("the fill range is outside the buffer"),
        };
        self.ops.push(BlitOp::Fill { buffer: buffer.clone(), start, end, value });
        Ok(())
    }

    /// `copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:`
    /// for 2D textures and arrays: the origin is (x, y) and the size is (width, height).
    #[allow(clippy::too_many_arguments)]
    pub fn copy_from_texture(
        &mut self,
        src: &Texture,
        src_slice: u32,
        src_level: u32,
        src_origin: (u32, u32),
        src_size: (u32, u32),
        dst: &Texture,
        dst_slice: u32,
        dst_level: u32,
        dst_origin: (u32, u32),
    ) -> Result<()> {
        if src.pixel_format() != dst.pixel_format() {
            return invalid("the textures must have the same pixel format");
        }
        let from = check_region(src, src_slice, src_level, src_origin, src_size)?;
        let to = check_region(dst, dst_slice, dst_level, dst_origin, src_size)?;
        if Arc::ptr_eq(&src.inner, &dst.inner) && from.slice == to.slice && from.level == to.level {
            let overlap = from.x < to.x + to.w && to.x < from.x + from.w && from.y < to.y + to.h && to.y < from.y + from.h;
            if overlap {
                return invalid("source and destination regions overlap in the same image");
            }
        }
        self.ops.push(BlitOp::TexToTex { src: src.clone(), dst: dst.clone(), from, to });
        Ok(())
    }

    /// `copyFromBuffer:sourceOffset:sourceBytesPerRow:sourceBytesPerImage:sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:`
    /// for 2D textures and arrays. The bytes per image only matters for 3D textures, so it is not taken.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_from_buffer_to_texture(
        &mut self,
        src: &Buffer,
        src_offset: usize,
        src_bytes_per_row: usize,
        src_size: (u32, u32),
        dst: &Texture,
        dst_slice: u32,
        dst_level: u32,
        dst_origin: (u32, u32),
    ) -> Result<()> {
        let to = check_region(dst, dst_slice, dst_level, dst_origin, src_size)?;
        check_buffer_rows(src, src_offset, src_bytes_per_row, &to, dst.pixel_format().bytes_per_pixel())?;
        self.ops.push(BlitOp::BufToTex { buf: src.clone(), offset: src_offset, bytes_per_row: src_bytes_per_row, tex: dst.clone(), to });
        Ok(())
    }

    /// `copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toBuffer:destinationOffset:destinationBytesPerRow:destinationBytesPerImage:`
    /// for 2D textures and arrays. The bytes per image only matters for 3D textures, so it is not taken.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_from_texture_to_buffer(
        &mut self,
        src: &Texture,
        src_slice: u32,
        src_level: u32,
        src_origin: (u32, u32),
        src_size: (u32, u32),
        dst: &Buffer,
        dst_offset: usize,
        dst_bytes_per_row: usize,
    ) -> Result<()> {
        let from = check_region(src, src_slice, src_level, src_origin, src_size)?;
        check_buffer_rows(dst, dst_offset, dst_bytes_per_row, &from, src.pixel_format().bytes_per_pixel())?;
        self.ops.push(BlitOp::TexToBuf { tex: src.clone(), from, buf: dst.clone(), offset: dst_offset, bytes_per_row: dst_bytes_per_row });
        Ok(())
    }

    /// `copyFromTexture:sourceSlice:sourceLevel:toTexture:destinationSlice:destinationLevel:sliceCount:levelCount:`
    #[allow(clippy::too_many_arguments)]
    pub fn copy_from_texture_images(
        &mut self,
        src: &Texture,
        src_slice: u32,
        src_level: u32,
        dst: &Texture,
        dst_slice: u32,
        dst_level: u32,
        slice_count: u32,
        level_count: u32,
    ) -> Result<()> {
        if src.pixel_format() != dst.pixel_format() {
            return invalid("the textures must have the same pixel format");
        }
        if slice_count == 0 || level_count == 0 {
            return invalid("a copy needs at least one slice and one level");
        }
        // lock one texture at a time: they can be the same one
        let info = |t: &Texture| {
            let g = t.inner.lock().unwrap();
            (g.layers, g.levels, (0..g.levels).map(|l| g.level_size(l)).collect::<Vec<_>>())
        };
        let ((s_layers, s_levels, s_sizes), (d_layers, d_levels, d_sizes)) = (info(src), info(dst));
        let fits = |layers: u32, levels: u32, slice: u32, level: u32| {
            slice.checked_add(slice_count).map_or(false, |e| e <= layers) && level.checked_add(level_count).map_or(false, |e| e <= levels)
        };
        if !fits(s_layers, s_levels, src_slice, src_level) || !fits(d_layers, d_levels, dst_slice, dst_level) {
            return invalid("the slices or levels are outside the texture");
        }
        for l in 0..level_count as usize {
            if s_sizes[src_level as usize + l] != d_sizes[dst_level as usize + l] {
                return invalid("the mip levels have different sizes");
            }
        }
        if Arc::ptr_eq(&src.inner, &dst.inner) {
            let apart = |a: u32, b: u32, n: u32| a + n <= b || b + n <= a;
            if !apart(src_slice, dst_slice, slice_count) && !apart(src_level, dst_level, level_count) {
                return invalid("source and destination overlap in the same texture");
            }
        }
        self.ops.push(BlitOp::Images { src: src.clone(), dst: dst.clone(), src_slice, src_level, dst_slice, dst_level, slices: slice_count, levels: level_count });
        Ok(())
    }

    /// `copyFromTexture:toTexture:`: every slice and level; the textures must match in size, format,
    /// slices and levels.
    pub fn copy_from_texture_to_texture(&mut self, src: &Texture, dst: &Texture) -> Result<()> {
        let (layers, levels) = (src.array_length(), src.mipmap_level_count());
        if (src.width(), src.height(), layers, levels) != (dst.width(), dst.height(), dst.array_length(), dst.mipmap_level_count()) {
            return invalid("the textures must have the same size, slice count and level count");
        }
        self.copy_from_texture_images(src, 0, 0, dst, 0, 0, layers, levels)
    }

    /// `generateMipmapsForTexture:`: every level below level 0 is made from the one above it with a
    /// 2x2 box filter (an odd edge repeats its last row or column). Not for depth formats.
    pub fn generate_mipmaps(&mut self, texture: &Texture) -> Result<()> {
        texture.single_sample()?;
        if texture.pixel_format().integer().is_some() {
            return invalid("mipmaps cannot be generated for an integer texture");
        }
        if !texture.pixel_format().is_color() {
            return invalid("mipmaps cannot be generated for a depth texture");
        }
        self.ops.push(BlitOp::Mipmaps(texture.clone()));
        Ok(())
    }

    /// `updateFence:`: the fence is updated when the commands before it have run.
    pub fn update_fence(&mut self, fence: &Fence) {
        self.ops.push(BlitOp::UpdateFence(fence.clone()));
    }

    /// `waitForFence:`: an error of the command buffer if the fence was not updated before.
    pub fn wait_for_fence(&mut self, fence: &Fence) {
        self.ops.push(BlitOp::WaitFence(fence.clone()));
    }

    /// `synchronizeTexture:slice:level:`. Textures are always coherent on the CPU backend, so this
    /// only checks the slice and level.
    pub fn synchronize_texture(&mut self, texture: &Texture, slice: u32, level: u32) -> Result<()> {
        if slice >= texture.array_length() || level >= texture.mipmap_level_count() {
            return invalid("no such mip level or slice");
        }
        Ok(())
    }

    /// `synchronizeResource:`. Buffers are always coherent on the CPU backend, so this only
    /// checks that the resource is in managed storage, as Metal does.
    pub fn synchronize_resource(&mut self, buffer: &Buffer) -> Result<()> {
        if buffer.storage_mode() == StorageMode::Private {
            return invalid("a private buffer cannot be synchronized");
        }
        Ok(())
    }

    /// `endEncoding`
    pub fn end_encoding(mut self) {
        self.finish();
    }

    fn finish(&mut self) {
        if self.ended {
            return;
        }
        self.ended = true;
        let mut c = self.cb.inner.lock().unwrap();
        let start = c.commands.len();
        c.commands.extend(std::mem::take(&mut self.ops).into_iter().map(Command::Blit));
        self.info.record(&mut c, start);
        c.encoder_open = false;
    }
}

impl Drop for BlitCommandEncoder {
    fn drop(&mut self) {
        self.finish();
    }
}

// ------------------------------------------------------------------ render

struct RenderInner {
    /// set when a GPU driver took this pipeline
    gpu: Option<Box<dyn crate::driver::GpuRenderPipeline>>,
    sample_count: u32,
    vertex_descriptor: Option<VertexDescriptor>,
    vertex: (Module, EntryPoint),
    fragment: (Module, EntryPoint),
    /// blending and write mask of each colour attachment
    colors: [RenderPipelineColorAttachmentDescriptor; raster::MAX_COLOR_ATTACHMENTS],
}

/// `MTLRenderPipelineState`
#[derive(Clone)]
pub struct RenderPipelineState {
    inner: Arc<RenderInner>,
}

fn load_stage(function: &Function, stage: Stage) -> Result<(Module, EntryPoint)> {
    let info = function.info();
    let module = Module::from_bitcode(&info.bitcode).map_err(|e| Error::Pipeline(format!("{}: {e}", info.name)))?;
    let entry = module
        .entry_points()
        .into_iter()
        .find(|e| e.stage == stage && e.name == info.name)
        .ok_or_else(|| Error::Pipeline(format!("'{}' is not a {stage:?} function", info.name)))?;
    Ok((module, entry))
}

#[derive(Clone, Default)]
struct StageBindings {
    buffers: HashMap<u32, Binding>,
    textures: HashMap<u32, Texture>,
    samplers: HashMap<u32, SamplerDescriptor>,
}

fn check_sampler_index(index: u32) -> Result<()> {
    if index >= MAX_SAMPLER_BINDINGS {
        return invalid(format!("sampler index {index} is not below {MAX_SAMPLER_BINDINGS}"));
    }
    Ok(())
}

pub use crate::raster::{BlendFactor, BlendOperation, Compare, CullMode, PrimitiveType, Viewport, Winding};

/// `MTLRenderPipelineColorAttachmentDescriptor` (with the write mask): blending and which channels
/// of one colour attachment are written. The defaults are Metal's.
pub type RenderPipelineColorAttachmentDescriptor = crate::raster::ColorState;

/// `MTLRenderPipelineDescriptor`: the functions, and the colour state of each attachment (the index
/// is the fragment function's `[[color(n)]]`; attachments past the end have the defaults).
#[derive(Default)]
pub struct RenderPipelineDescriptor {
    pub vertex_function: Option<Function>,
    pub fragment_function: Option<Function>,
    pub color_attachments: Vec<RenderPipelineColorAttachmentDescriptor>,
    /// `vertexDescriptor`: needed when the vertex function takes `[[stage_in]]` attributes
    pub vertex_descriptor: Option<VertexDescriptor>,
    /// `rasterSampleCount` (0 means 1)
    pub raster_sample_count: u32,
}

/// `MTLDepthStencilDescriptor`
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DepthStencilDescriptor {
    /// `depthCompareFunction`: a fragment passes when its depth compares like this with the stored one
    pub depth_compare: Compare,
    /// `depthWriteEnabled`
    pub depth_write_enabled: bool,
    /// `frontFaceStencil` (`None`: no stencil test)
    pub front_face_stencil: Option<StencilDescriptor>,
    /// `backFaceStencil`
    pub back_face_stencil: Option<StencilDescriptor>,
}

impl Default for DepthStencilDescriptor {
    /// Metal's defaults: always pass, and do not write.
    fn default() -> Self {
        DepthStencilDescriptor { depth_compare: Compare::Always, depth_write_enabled: false, front_face_stencil: None, back_face_stencil: None }
    }
}

/// `MTLDepthStencilState`
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DepthStencilState {
    compare: Compare,
    write: bool,
    stencil: [Option<StencilDescriptor>; 2],
}

impl DepthStencilState {
    /// `depthCompareFunction`
    pub fn depth_compare(&self) -> Compare {
        self.compare
    }

    /// `depthWriteEnabled`
    pub fn depth_write_enabled(&self) -> bool {
        self.write
    }
}

/// `MTLRenderPassColorAttachmentDescriptor`: a texture, and `Some(colour)` for the clear load action
/// (`None` keeps what is in the texture). The result is always stored.
#[derive(Clone)]
pub struct ColorAttachment {
    pub texture: Texture,
    pub clear_color: Option<[f32; 4]>,
}

/// `MTLRenderPassDepthAttachmentDescriptor`: a `Depth32Float` texture, and `Some(depth)` to clear it.
#[derive(Clone)]
pub struct DepthAttachment {
    pub texture: Texture,
    pub clear_depth: Option<f32>,
}

/// `MTLRenderPassStencilAttachmentDescriptor`: a `Stencil8` texture, and `Some(value)` to clear it.
#[derive(Clone)]
pub struct StencilAttachment {
    pub texture: Texture,
    pub clear_stencil: Option<u8>,
}

/// `MTLRenderPassDescriptor`
#[derive(Clone, Default)]
pub struct RenderPassDescriptor {
    /// `colorAttachments`: the index is the fragment function's `[[color(n)]]`
    pub colors: Vec<Option<ColorAttachment>>,
    /// `depthAttachment`
    pub depth: Option<DepthAttachment>,
    /// `stencilAttachment`
    pub stencil: Option<StencilAttachment>,
    /// `resolveTexture` of each colour attachment, by index
    pub resolves: HashMap<u32, Texture>,
    /// `depthAttachment.resolveTexture`: gets sample 0 of the multisample depth attachment
    /// (`MTLMultisampleDepthResolveFilterSample0`, the default)
    pub depth_resolve: Option<Texture>,
    /// `stencilAttachment.resolveTexture`: gets sample 0 of the multisample stencil attachment
    /// (`MTLMultisampleStencilResolveFilterSample0`, the default)
    pub stencil_resolve: Option<Texture>,
    /// `visibilityResultBuffer`
    pub visibility_result_buffer: Option<Buffer>,
}

impl RenderPassDescriptor {
    /// `colorAttachments[index]`
    pub fn set_color_attachment(&mut self, index: usize, texture: &Texture, clear_color: Option<[f32; 4]>) {
        if self.colors.len() <= index {
            self.colors.resize(index + 1, None);
        }
        self.colors[index] = Some(ColorAttachment { texture: texture.clone(), clear_color });
    }

    /// `colorAttachments[index].resolveTexture`: the samples are averaged into it at the end of the pass.
    pub fn set_color_resolve_texture(&mut self, index: usize, texture: &Texture) {
        self.resolves.insert(index as u32, texture.clone());
    }

    /// `stencilAttachment`
    pub fn set_stencil_attachment(&mut self, texture: &Texture, clear_stencil: Option<u8>) {
        self.stencil = Some(StencilAttachment { texture: texture.clone(), clear_stencil });
    }

    /// `depthAttachment`
    pub fn set_depth_attachment(&mut self, texture: &Texture, clear_depth: Option<f32>) {
        self.depth = Some(DepthAttachment { texture: texture.clone(), clear_depth });
    }
}

/// `MTLIndexType`
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexType {
    UInt16,
    UInt32,
}

impl IndexType {
    /// Bytes of one index.
    pub fn size(self) -> usize {
        match self {
            IndexType::UInt16 => 2,
            IndexType::UInt32 => 4,
        }
    }
}

/// The values in the bytes of an index buffer (little-endian, as on Apple's hardware).
fn decode_indices(bytes: &[u8], ty: IndexType) -> Vec<u32> {
    match ty {
        IndexType::UInt16 => bytes.chunks_exact(2).map(|c| u32::from(u16::from_le_bytes([c[0], c[1]]))).collect(),
        IndexType::UInt32 => bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
    }
}

#[cfg(test)]
mod index_tests {
    use super::*;

    #[test]
    fn indices_are_little_endian_and_full_width() {
        assert_eq!(decode_indices(&[1, 0, 0xFF, 0xFF, 0x34, 0x12], IndexType::UInt16), vec![1, 65535, 0x1234]);
        let b: Vec<u8> = [0u32, 7, 65_536, 0x0102_0304, u32::MAX].iter().flat_map(|x| x.to_le_bytes()).collect();
        assert_eq!(decode_indices(&b, IndexType::UInt32), vec![0, 7, 65_536, 0x0102_0304, u32::MAX]);
        // a partial index at the end is not an index
        assert_eq!(decode_indices(&[1, 0, 2], IndexType::UInt16), vec![1]);
        assert_eq!(decode_indices(&[1, 0, 0, 0, 2, 0, 0], IndexType::UInt32), vec![1]);
    }
}

/// `MTLVisibilityResultMode`
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum VisibilityResultMode {
    #[default]
    Disabled,
    /// the result is 1 if any sample passed
    Boolean,
    /// the number of samples that passed
    Counting,
}

/// Which vertices a draw call shades.
#[derive(Clone)]
enum Vertices {
    /// `drawPrimitives:vertexStart:vertexCount:`
    Range { start: u32, count: u32 },
    /// `drawIndexedPrimitives:...`: the indices are read when the command buffer runs
    Indexed { buffer: Buffer, offset: usize, ty: IndexType, count: usize, base_vertex: i32 },
    /// `MTLDrawPrimitivesIndirectArguments`, read when the command buffer runs
    Indirect { arguments: Buffer, offset: usize },
    /// `MTLDrawIndexedPrimitivesIndirectArguments`
    IndexedIndirect { buffer: Buffer, offset: usize, ty: IndexType, arguments: Buffer, arguments_offset: usize },
}

/// More vertices or instances than this in an indirect draw is taken to be a mistake.
const MAX_INDIRECT_COUNT: u32 = 1 << 24;

/// What a command reads from a buffer while it runs (any storage mode).
fn command_read(buffer: &Buffer, offset: usize, len: usize) -> Result<Vec<u8>> {
    let data = buffer.inner.data.lock().unwrap();
    offset
        .checked_add(len)
        .and_then(|end| data.get(offset..end))
        .map(<[u8]>::to_vec)
        .ok_or_else(|| Error::Execution(format!("reading {len} bytes at offset {offset} is outside the buffer")))
}

fn command_words<const N: usize>(buffer: &Buffer, offset: usize) -> Result<[u32; N]> {
    let bytes = command_read(buffer, offset, N * 4)?;
    Ok(std::array::from_fn(|i| u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap())))
}

#[derive(Clone)]
struct DrawCall {
    pipeline: RenderPipelineState,
    vertex: StageBindings,
    fragment: StageBindings,
    fixed: raster::Fixed,
    primitive: PrimitiveType,
    vertices: Vertices,
    instances: u32,
    base_instance: u32,
    visibility: Option<(VisibilityResultMode, usize)>,
}

impl Vertices {
    fn index_type(&self) -> Option<IndexType> {
        match self {
            Vertices::Indexed { ty, .. } | Vertices::IndexedIndirect { ty, .. } => Some(*ty),
            _ => None,
        }
    }

    fn base_vertex(&self) -> i32 {
        match self {
            Vertices::Indexed { base_vertex, .. } => *base_vertex,
            // read with the other indirect arguments
            Vertices::IndexedIndirect { arguments, arguments_offset, .. } => command_words::<1>(arguments, arguments_offset + 12).map_or(0, |w| w[0] as i32),
            _ => 0,
        }
    }
}

impl DrawCall {
    /// Metal always restarts an indexed strip at the largest index.
    fn restart(&self) -> Option<u32> {
        match (self.primitive, self.vertices.index_type()) {
            (PrimitiveType::LineStrip | PrimitiveType::TriangleStrip, Some(ty)) => {
                Some((if ty == IndexType::UInt16 { 0xFFFF } else { u32::MAX }).wrapping_add_signed(self.vertices.base_vertex()))
            }
            _ => None,
        }
    }

    /// The vertex ids, instance count and base instance, reading the index and argument buffers.
    fn resolve(&self) -> Result<(Vec<u32>, u32, u32)> {
        let range = |start: u32, count: u32| -> Result<Vec<u32>> {
            let end = start.checked_add(count).ok_or_else(|| Error::Execution("the vertex range is too large".into()))?;
            Ok((start..end).collect())
        };
        let indexed = |buffer: &Buffer, offset: usize, ty: IndexType, count: usize, base: i32| -> Result<Vec<u32>> {
            let len = count.checked_mul(ty.size()).ok_or_else(|| Error::Execution("too many indices".into()))?;
            let bytes = command_read(buffer, offset, len)?;
            Ok(decode_indices(&bytes, ty).into_iter().map(|i| i.wrapping_add_signed(base)).collect())
        };
        let check = |count: u32, instances: u32| {
            if count > MAX_INDIRECT_COUNT || instances > MAX_INDIRECT_COUNT {
                return Err(Error::Execution("the indirect draw arguments are too large".into()));
            }
            Ok(())
        };
        Ok(match &self.vertices {
            Vertices::Range { start, count } => (range(*start, *count)?, self.instances, self.base_instance),
            Vertices::Indexed { buffer, offset, ty, count, base_vertex } => (indexed(buffer, *offset, *ty, *count, *base_vertex)?, self.instances, self.base_instance),
            Vertices::Indirect { arguments, offset } => {
                let [count, instances, start, base_instance] = command_words(arguments, *offset)?;
                check(count, instances)?;
                (range(start, count)?, instances, base_instance)
            }
            Vertices::IndexedIndirect { buffer, offset, ty, arguments, arguments_offset } => {
                let [count, instances, first, base_vertex, base_instance] = command_words(arguments, *arguments_offset)?;
                check(count, instances)?;
                let start = (first as usize).checked_mul(ty.size()).and_then(|n| n.checked_add(*offset));
                let start = start.ok_or_else(|| Error::Execution("the index start is too large".into()))?;
                (indexed(buffer, start, *ty, count as usize, base_vertex as i32)?, instances, base_instance)
            }
        })
    }
}

struct RenderPass {
    driver: Option<Arc<dyn crate::driver::GpuDriver>>,
    /// (colour index, texture, clear colour)
    colors: Vec<(u32, Texture, Option<[f32; 4]>)>,
    depth: Option<(Texture, Option<f32>)>,
    stencil: Option<(Texture, Option<u8>)>,
    resolves: Vec<(u32, Texture)>,
    depth_resolve: Option<Texture>,
    stencil_resolve: Option<Texture>,
    sample_count: u32,
    visibility: Option<Buffer>,
    width: u32,
    height: u32,
    draws: Vec<indirect::PassItem>,
}

impl RenderPass {
    /// Give the whole pass to the driver, if it took every pipeline. `false`: draw on the CPU.
    /// Occlusion queries are counted by the CPU backend only.
    fn run_on_driver(&self, draws: &[std::borrow::Cow<'_, DrawCall>], colors: &mut [(u32, TextureData)], depth: Option<&mut TextureData>, stencil: Option<&mut TextureData>) -> Result<bool> {
        use crate::driver::{DrawWork, RenderPassWork, StageWork};
        let Some(driver) = &self.driver else { return Ok(false) };
        if draws.is_empty() || draws.iter().any(|d| d.pipeline.inner.gpu.is_none() || d.visibility.is_some()) {
            return Ok(false);
        }
        // give every binding of every draw a number, so that one resource is loaded once
        let (mut buffers, mut textures) = (HashMap::new(), HashMap::new());
        let mut number = 0u32;
        let mut stages = Vec::new();
        for draw in draws {
            for stage in [&draw.vertex, &draw.fragment] {
                let mut numbers = (HashMap::new(), HashMap::new());
                for (&index, binding) in &stage.buffers {
                    buffers.insert(number, binding.clone());
                    numbers.0.insert(index, number);
                    number += 1;
                }
                for (&index, texture) in &stage.textures {
                    textures.insert(number, texture.clone());
                    numbers.1.insert(index, number);
                    number += 1;
                }
                stages.push(numbers);
            }
        }
        let mut pool = Resources::load(&buffers, &textures);
        let work = |stage: &StageBindings, numbers: &(HashMap<u32, u32>, HashMap<u32, u32>), pool: &Resources| StageWork {
            buffers: numbers.0.iter().map(|(&i, n)| (i, (pool.space.slots[n], pool.offsets.get(n).copied().unwrap_or(0)))).collect(),
            textures: numbers.1.iter().map(|(&i, n)| (i, pool.space.texture_slots[n])).collect(),
            samplers: stage.samplers.clone(),
        };
        let mut list = Vec::new();
        for (i, draw) in draws.iter().enumerate() {
            let (ids, instances, base_instance) = draw.resolve()?;
            let restart = draw.restart();
            let Some(pipeline) = draw.pipeline.inner.gpu.as_deref() else { return Ok(false) };
            list.push(DrawWork {
                pipeline,
                state: raster::Fixed { base_instance, sample_count: self.sample_count, ..draw.fixed },
                primitive: draw.primitive,
                segments: ids.split(|&v| Some(v) == restart).map(<[u32]>::to_vec).collect(),
                instances,
                vertex: work(&draw.vertex, &stages[2 * i], &pool),
                fragment: work(&draw.fragment, &stages[2 * i + 1], &pool),
            });
        }
        let pass = RenderPassWork { width: self.width, height: self.height, sample_count: self.sample_count, colors, depth, stencil, buffers: &mut pool.space.data, textures: &mut pool.space.textures, draws: list };
        driver.render_pass(pass).map_err(|e| Error::Execution(format!("{}: {e}", driver.name())))?;
        pool.store();
        Ok(true)
    }

    fn run(&self) -> Result<()> {
        let exec = |e: crate::cpu::ExecError| Error::Execution(e.to_string());
        // the attachments are worked on as copies and stored at the end
        let mut colors: Vec<(u32, TextureData)> = self.colors.iter().map(|(i, t, _)| (*i, t.inner.lock().unwrap().clone())).collect();
        let mut depth: Option<TextureData> = self.depth.as_ref().map(|(t, _)| t.inner.lock().unwrap().clone());
        let clear_all = |data: &mut TextureData, value: [f32; 4]| -> Result<()> {
            for sample in 0..self.sample_count {
                for y in 0..data.height {
                    for x in 0..data.width {
                        data.write_sample(sample, i64::from(x), i64::from(y), value).map_err(exec)?;
                    }
                }
            }
            Ok(())
        };
        for ((_, data), (_, _, clear)) in colors.iter_mut().zip(&self.colors) {
            if let Some(c) = clear {
                clear_all(data, *c)?;
            }
        }
        if let (Some(data), Some((_, Some(d)))) = (depth.as_mut(), self.depth.as_ref()) {
            clear_all(data, [*d, 0.0, 0.0, 0.0])?;
        }
        let mut stencil: Option<TextureData> = self.stencil.as_ref().map(|(t, _)| t.inner.lock().unwrap().clone());
        if let (Some(data), Some((_, Some(v)))) = (stencil.as_mut(), self.stencil.as_ref()) {
            data.data.fill(*v);
        }
        // occlusion query results, by offset into the visibility result buffer
        let mut visibility: HashMap<usize, u64> = HashMap::new();
        let draws = indirect::expand(&self.draws, self.sample_count)?;
        let on_gpu = self.run_on_driver(&draws, &mut colors, depth.as_mut(), stencil.as_mut())?;
        for draw in draws.iter().filter(|_| !on_gpu) {
            let draw: &DrawCall = draw;
            let mut vertex = Resources::load(&draw.vertex.buffers, &draw.vertex.textures);
            vertex.space.samplers = draw.vertex.samplers.clone();
            let mut fragment = Resources::load(&draw.fragment.buffers, &draw.fragment.textures);
            fragment.space.samplers = draw.fragment.samplers.clone();
            let inner = &draw.pipeline.inner;
            let mut vs = raster::StageInput { module: &inner.vertex.0, entry: &inner.vertex.1, bufs: &mut vertex.space, offsets: &vertex.offsets, vertex_descriptor: inner.vertex_descriptor.as_ref() };
            let mut fs = raster::StageInput { module: &inner.fragment.0, entry: &inner.fragment.1, bufs: &mut fragment.space, offsets: &fragment.offsets, vertex_descriptor: None };
            let mut targets = raster::Targets { colors: colors.iter_mut().map(|(i, t)| (*i, t)).collect(), depth: depth.as_mut(), stencil: stencil.as_mut(), width: self.width, height: self.height, samples_passed: 0 };
            let (ids, instances, base_instance) = draw.resolve()?;
            let fixed = raster::Fixed { base_instance, sample_count: self.sample_count, ..draw.fixed };
            let restart = draw.restart();
            let segments: Vec<&[u32]> = ids.split(|&i| Some(i) == restart).collect();
            raster::draw_segments(&mut vs, &mut fs, &mut targets, &fixed, draw.primitive, &segments, instances).map_err(exec)?;
            if let Some((mode, offset)) = draw.visibility {
                let total = visibility.entry(offset).or_insert(0);
                *total = match mode {
                    VisibilityResultMode::Counting => *total + targets.samples_passed,
                    _ => u64::from(*total != 0 || targets.samples_passed != 0),
                };
            }
            // the two stages have separate copies, so vertex writes would be lost
            if vertex.changed() {
                return Err(Error::Execution("vertex functions that write buffers are not supported yet".into()));
            }
            fragment.store();
        }
        for (index, target) in &self.resolves {
            let Some((_, data)) = colors.iter().find(|c| c.0 == *index) else { continue };
            let mut out = target.inner.lock().unwrap();
            for y in 0..self.height {
                for x in 0..self.width {
                    let mut sum = [0.0f32; 4];
                    for sample in 0..self.sample_count {
                        let px = data.read_sample(sample, i64::from(x), i64::from(y)).map_err(exec)?;
                        sum = std::array::from_fn(|c| sum[c] + px[c]);
                    }
                    out.write(i64::from(x), i64::from(y), sum.map(|s| s / self.sample_count as f32)).map_err(exec)?;
                }
            }
        }
        if let Some(buffer) = &self.visibility {
            let mut bytes = buffer.inner.data.lock().unwrap();
            for (offset, value) in visibility {
                bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
            }
        }
        for ((_, data), (_, texture, _)) in colors.into_iter().zip(&self.colors) {
            *texture.inner.lock().unwrap() = data;
        }
        if let (Some(data), Some(target)) = (stencil.as_ref(), &self.stencil_resolve) {
            let mut out = target.inner.lock().unwrap();
            for y in 0..self.height {
                for x in 0..self.width {
                    let px = data.read_sample(0, i64::from(x), i64::from(y)).map_err(exec)?;
                    out.write(i64::from(x), i64::from(y), px).map_err(exec)?;
                }
            }
        }
        if let (Some(data), Some((texture, _))) = (stencil, &self.stencil) {
            *texture.inner.lock().unwrap() = data;
        }
        if let (Some(data), Some(target)) = (depth.as_ref(), &self.depth_resolve) {
            let mut out = target.inner.lock().unwrap();
            for y in 0..self.height {
                for x in 0..self.width {
                    let px = data.read_sample(0, i64::from(x), i64::from(y)).map_err(exec)?;
                    out.write(i64::from(x), i64::from(y), px).map_err(exec)?;
                }
            }
        }
        if let (Some(data), Some((texture, _))) = (depth, &self.depth) {
            *texture.inner.lock().unwrap() = data;
        }
        Ok(())
    }

    /// Is `texture` one of the attachments?
    fn uses(&self, texture: &Texture) -> bool {
        self.colors.iter().any(|(_, t, _)| Arc::ptr_eq(&t.inner, &texture.inner)) || self.depth.as_ref().is_some_and(|(t, _)| Arc::ptr_eq(&t.inner, &texture.inner))
            || self.stencil.as_ref().is_some_and(|(t, _)| Arc::ptr_eq(&t.inner, &texture.inner))
            || self.resolves.iter().any(|(_, t)| Arc::ptr_eq(&t.inner, &texture.inner))
            || self.depth_resolve.as_ref().is_some_and(|t| Arc::ptr_eq(&t.inner, &texture.inner))
            || self.stencil_resolve.as_ref().is_some_and(|t| Arc::ptr_eq(&t.inner, &texture.inner))
    }
}

/// `MTLRenderCommandEncoder` for one colour target.
pub struct RenderCommandEncoder {
    cb: CommandBuffer,
    info: EncoderInfoBuilder,
    pipeline: Option<RenderPipelineState>,
    vertex: StageBindings,
    fragment: StageBindings,
    pass: Option<RenderPass>,
    /// viewport, scissor, culling and winding; the depth test is added at each draw
    fixed: raster::Fixed,
    depth_state: Option<DepthStencilState>,
    visibility: Option<(VisibilityResultMode, usize)>,
    fence_waits: Vec<Fence>,
    fence_updates: Vec<Fence>,
}

impl RenderCommandEncoder {
    /// `label`
    pub fn label(&self) -> Option<String> {
        self.info.label.clone()
    }

    /// `setLabel:`
    pub fn set_label(&mut self, label: &str) {
        self.info.label = Some(label.to_string());
    }

    /// `insertDebugSignpost:`: reported in [`CommandBuffer::encoder_infos`].
    pub fn insert_debug_signpost(&mut self, name: &str) {
        self.info.signposts.push(name.to_string());
    }

    /// `setViewport:` (pixels of the attachments, y down from the top)
    pub fn set_viewport(&mut self, viewport: Viewport) {
        self.fixed.viewport = Some(viewport);
    }

    /// `setScissorRect:`: x, y, width and height in pixels; it must lie inside the attachments.
    pub fn set_scissor_rect(&mut self, x: u32, y: u32, width: u32, height: u32) -> Result<()> {
        let (w, h) = self.pass.as_ref().map_or((0, 0), |p| (p.width, p.height));
        if x.checked_add(width).map_or(true, |e| e > w) || y.checked_add(height).map_or(true, |e| e > h) {
            return invalid("the scissor rectangle is outside the render attachments");
        }
        self.fixed.scissor = Some([x, y, width, height]);
        Ok(())
    }

    /// `setBlendColorRed:green:blue:alpha:`: the colour of the `BlendColor` factors (default all zero)
    pub fn set_blend_color(&mut self, red: f32, green: f32, blue: f32, alpha: f32) {
        self.fixed.blend_color = [red, green, blue, alpha];
    }

    /// `setCullMode:` (the default is `CullMode::None`)
    pub fn set_cull_mode(&mut self, mode: CullMode) {
        self.fixed.cull = mode;
    }

    /// `setFrontFacingWinding:` (the default is clockwise)
    pub fn set_front_facing_winding(&mut self, winding: Winding) {
        self.fixed.winding = winding;
    }

    /// `setDepthStencilState:`. Without one there is no depth test and no depth writes.
    pub fn set_depth_stencil_state(&mut self, state: &DepthStencilState) {
        self.depth_state = Some(*state);
    }

    /// `updateFence:afterStages:`: the fence is updated after the whole pass (the stages are not
    /// told apart).
    pub fn update_fence(&mut self, fence: &Fence) {
        self.fence_updates.push(fence.clone());
    }

    /// `waitForFence:beforeStages:`: waits before the whole pass (the stages are not told apart).
    pub fn wait_for_fence(&mut self, fence: &Fence) {
        self.fence_waits.push(fence.clone());
    }

    /// `setRenderPipelineState:`
    pub fn set_render_pipeline_state(&mut self, pipeline: &RenderPipelineState) {
        self.pipeline = Some(pipeline.clone());
    }

    fn set_buffer(stage: &mut StageBindings, buffer: &Buffer, offset: usize, index: u32) -> Result<()> {
        if index >= MAX_BUFFER_BINDINGS || offset > buffer.length() {
            return invalid("buffer index or offset is out of range");
        }
        stage.buffers.insert(index, Binding::Buffer { buffer: buffer.clone(), offset });
        Ok(())
    }

    /// `setVertexBuffer:offset:atIndex:`
    pub fn set_vertex_buffer(&mut self, buffer: &Buffer, offset: usize, index: u32) -> Result<()> {
        Self::set_buffer(&mut self.vertex, buffer, offset, index)
    }

    /// `setFragmentBuffer:offset:atIndex:`
    pub fn set_fragment_buffer(&mut self, buffer: &Buffer, offset: usize, index: u32) -> Result<()> {
        Self::set_buffer(&mut self.fragment, buffer, offset, index)
    }

    /// `setFragmentTexture:atIndex:`
    pub fn set_fragment_texture(&mut self, texture: &Texture, index: u32) -> Result<()> {
        texture.single_sample()?;
        if index >= MAX_TEXTURE_BINDINGS {
            return invalid("texture index is out of range");
        }
        if self.pass.as_ref().is_some_and(|p| p.uses(texture)) {
            return invalid("an attachment of the render pass cannot also be read by it");
        }
        self.fragment.textures.insert(index, texture.clone());
        Ok(())
    }

    /// `drawPrimitives:vertexStart:vertexCount:instanceCount:baseInstance:`
    pub fn draw_primitives_base_instance(&mut self, primitive: PrimitiveType, vertex_start: u32, vertex_count: u32, instance_count: u32, base_instance: u32) -> Result<()> {
        self.push_draw(primitive, Vertices::Range { start: vertex_start, count: vertex_count }, instance_count)?;
        self.set_last_base_instance(base_instance);
        Ok(())
    }

    /// `drawIndexedPrimitives:...:instanceCount:baseVertex:baseInstance:`
    #[allow(clippy::too_many_arguments)]
    pub fn draw_indexed_primitives_base(&mut self, primitive: PrimitiveType, index_count: usize, index_type: IndexType, index_buffer: &Buffer, index_buffer_offset: usize, instance_count: u32, base_vertex: i32, base_instance: u32) -> Result<()> {
        self.draw_indexed_primitives_instanced(primitive, index_count, index_type, index_buffer, index_buffer_offset, instance_count)?;
        if let Some(DrawCall { vertices: Vertices::Indexed { base_vertex: b, .. }, .. }) = self.last_draw() {
            *b = base_vertex;
        }
        self.set_last_base_instance(base_instance);
        Ok(())
    }

    fn set_last_base_instance(&mut self, base_instance: u32) {
        if let Some(draw) = self.last_draw() {
            draw.base_instance = base_instance;
        }
    }

    fn last_draw(&mut self) -> Option<&mut DrawCall> {
        match self.pass.as_mut()?.draws.last_mut()? {
            indirect::PassItem::Draw(d) => Some(d),
            indirect::PassItem::Execute(_) => None,
        }
    }

    /// `drawPrimitives:indirectBuffer:indirectBufferOffset:`: four `u32`s (vertex count, instance
    /// count, vertex start, base instance), read when the command buffer runs.
    pub fn draw_primitives_indirect(&mut self, primitive: PrimitiveType, arguments: &Buffer, offset: usize) -> Result<()> {
        if offset % 4 != 0 || offset.checked_add(16).map_or(true, |e| e > arguments.length()) {
            return invalid("the indirect arguments must be 4-byte aligned and inside the buffer");
        }
        self.push_draw(primitive, Vertices::Indirect { arguments: arguments.clone(), offset }, 1)
    }

    /// `drawIndexedPrimitives:indexType:indexBuffer:indexBufferOffset:indirectBuffer:indirectBufferOffset:`:
    /// index count, instance count, index start, base vertex (signed) and base instance.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_indexed_primitives_indirect(&mut self, primitive: PrimitiveType, index_type: IndexType, index_buffer: &Buffer, index_buffer_offset: usize, arguments: &Buffer, offset: usize) -> Result<()> {
        if index_buffer_offset % index_type.size() != 0 || index_buffer_offset > index_buffer.length() {
            return invalid("the index buffer offset is out of range or not aligned");
        }
        if offset % 4 != 0 || offset.checked_add(20).map_or(true, |e| e > arguments.length()) {
            return invalid("the indirect arguments must be 4-byte aligned and inside the buffer");
        }
        let vertices = Vertices::IndexedIndirect { buffer: index_buffer.clone(), offset: index_buffer_offset, ty: index_type, arguments: arguments.clone(), arguments_offset: offset };
        self.push_draw(primitive, vertices, 1)
    }

    /// `setTriangleFillMode:`
    pub fn set_triangle_fill_mode(&mut self, mode: TriangleFillMode) {
        self.fixed.fill_mode = mode;
    }

    /// `setDepthClipMode:`
    pub fn set_depth_clip_mode(&mut self, mode: DepthClipMode) {
        self.fixed.depth_clip = mode;
    }

    /// `setDepthBias:slopeScale:clamp:`
    pub fn set_depth_bias(&mut self, depth_bias: f32, slope_scale: f32, clamp: f32) {
        self.fixed.depth_bias = [depth_bias, slope_scale, clamp];
    }

    /// `setVisibilityResultMode:offset:`: the 8-byte result at `offset` covers the draws that follow.
    pub fn set_visibility_result_mode(&mut self, mode: VisibilityResultMode, offset: usize) -> Result<()> {
        if mode == VisibilityResultMode::Disabled {
            self.visibility = None;
            return Ok(());
        }
        let Some(buffer) = self.pass.as_ref().and_then(|p| p.visibility.as_ref()) else {
            return invalid("the render pass has no visibility result buffer");
        };
        if offset % 8 != 0 || offset.checked_add(8).map_or(true, |e| e > buffer.length()) {
            return invalid("the visibility result offset must be 8-byte aligned and inside the buffer");
        }
        self.visibility = Some((mode, offset));
        Ok(())
    }

    /// `setStencilReferenceValue:`
    pub fn set_stencil_reference_value(&mut self, value: u32) {
        self.fixed.stencil_reference = [value; 2];
    }

    /// `setStencilFrontReferenceValue:backReferenceValue:`
    pub fn set_stencil_reference_values(&mut self, front: u32, back: u32) {
        self.fixed.stencil_reference = [front, back];
    }

    /// `setVertexTexture:atIndex:`
    pub fn set_vertex_texture(&mut self, texture: &Texture, index: u32) -> Result<()> {
        texture.single_sample()?;
        if index >= MAX_TEXTURE_BINDINGS {
            return invalid("texture index is out of range");
        }
        if self.pass.as_ref().is_some_and(|p| p.uses(texture)) {
            return invalid("an attachment of the render pass cannot also be read by it");
        }
        self.vertex.textures.insert(index, texture.clone());
        Ok(())
    }

    /// `setVertexSamplerState:atIndex:`
    pub fn set_vertex_sampler_state(&mut self, sampler: &SamplerState, index: u32) -> Result<()> {
        check_sampler_index(index)?;
        self.vertex.samplers.insert(index, sampler.descriptor);
        Ok(())
    }

    /// `setFragmentSamplerState:atIndex:`
    pub fn set_fragment_sampler_state(&mut self, sampler: &SamplerState, index: u32) -> Result<()> {
        check_sampler_index(index)?;
        self.fragment.samplers.insert(index, sampler.descriptor);
        Ok(())
    }

    /// `drawPrimitives:vertexStart:vertexCount:` for triangle lists.
    pub fn draw_triangles(&mut self, vertex_start: u32, vertex_count: u32) -> Result<()> {
        self.draw_primitives_instanced(PrimitiveType::Triangle, vertex_start, vertex_count, 1)
    }

    /// `drawPrimitives:vertexStart:vertexCount:instanceCount:` for triangle lists.
    pub fn draw_triangles_instanced(&mut self, vertex_start: u32, vertex_count: u32, instance_count: u32) -> Result<()> {
        self.draw_primitives_instanced(PrimitiveType::Triangle, vertex_start, vertex_count, instance_count)
    }

    /// `drawPrimitives:vertexStart:vertexCount:`: lines, line strips, triangles or triangle strips.
    pub fn draw_primitives(&mut self, primitive: PrimitiveType, vertex_start: u32, vertex_count: u32) -> Result<()> {
        self.draw_primitives_instanced(primitive, vertex_start, vertex_count, 1)
    }

    /// `drawPrimitives:vertexStart:vertexCount:instanceCount:`.
    pub fn draw_primitives_instanced(&mut self, primitive: PrimitiveType, vertex_start: u32, vertex_count: u32, instance_count: u32) -> Result<()> {
        let vertices = Vertices::Range { start: vertex_start, count: vertex_count };
        self.push_draw(primitive, vertices, instance_count)
    }

    /// `drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:` for triangle lists.
    pub fn draw_indexed_triangles(&mut self, index_count: usize, index_type: IndexType, index_buffer: &Buffer, index_buffer_offset: usize) -> Result<()> {
        self.draw_indexed_primitives_instanced(PrimitiveType::Triangle, index_count, index_type, index_buffer, index_buffer_offset, 1)
    }

    /// `drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:instanceCount:` for
    /// triangle lists.
    pub fn draw_indexed_triangles_instanced(&mut self, index_count: usize, index_type: IndexType, index_buffer: &Buffer, index_buffer_offset: usize, instance_count: u32) -> Result<()> {
        self.draw_indexed_primitives_instanced(PrimitiveType::Triangle, index_count, index_type, index_buffer, index_buffer_offset, instance_count)
    }

    /// `drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:`
    pub fn draw_indexed_primitives(&mut self, primitive: PrimitiveType, index_count: usize, index_type: IndexType, index_buffer: &Buffer, index_buffer_offset: usize) -> Result<()> {
        self.draw_indexed_primitives_instanced(primitive, index_count, index_type, index_buffer, index_buffer_offset, 1)
    }

    /// `drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:instanceCount:`. Each
    /// index is the `[[vertex_id]]` of a vertex. The offset must be a multiple of the index size and
    /// the indices must lie inside the buffer. The indices are read when the command buffer runs, not
    /// now.
    pub fn draw_indexed_primitives_instanced(&mut self, primitive: PrimitiveType, index_count: usize, index_type: IndexType, index_buffer: &Buffer, index_buffer_offset: usize, instance_count: u32) -> Result<()> {
        if self.pipeline.is_none() {
            return invalid("no render pipeline state is set");
        }
        if index_buffer_offset % index_type.size() != 0 {
            return invalid("the index buffer offset must be a multiple of the index size");
        }
        let end = index_count.checked_mul(index_type.size()).and_then(|n| n.checked_add(index_buffer_offset));
        if end.map_or(true, |e| e > index_buffer.length()) {
            return invalid("the indices are outside the index buffer");
        }
        let vertices = Vertices::Indexed { buffer: index_buffer.clone(), offset: index_buffer_offset, ty: index_type, count: index_count, base_vertex: 0 };
        self.push_draw(primitive, vertices, instance_count)
    }

    fn push_draw(&mut self, primitive: PrimitiveType, vertices: Vertices, instances: u32) -> Result<()> {
        let pipeline = self.pipeline.clone().ok_or_else(|| Error::InvalidArgument("no render pipeline state is set".into()))?;
        let mut fixed = self.fixed;
        fixed.colors = pipeline.inner.colors;
        // the depth test only exists when there is a depth attachment
        fixed.depth = match (&self.pass, self.depth_state) {
            (Some(p), Some(s)) if p.depth.is_some() => Some((s.compare, s.write)),
            _ => None,
        };
        if let (Some(p), Some(s)) = (&self.pass, self.depth_state) {
            if p.stencil.is_some() {
                fixed.stencil = s.stencil;
            }
        }
        if self.pass.as_ref().is_some_and(|p| p.sample_count != pipeline.inner.sample_count) {
            return invalid("the pipeline's raster sample count differs from the attachments'");
        }
        let draw = DrawCall { pipeline, vertex: self.vertex.clone(), fragment: self.fragment.clone(), fixed, primitive, vertices, instances, base_instance: 0, visibility: self.visibility };
        if let Some(pass) = &mut self.pass {
            pass.draws.push(indirect::PassItem::Draw(Box::new(draw)));
        }
        Ok(())
    }

    /// `endEncoding`
    pub fn end_encoding(mut self) {
        self.finish();
    }

    fn finish(&mut self) {
        if let Some(pass) = self.pass.take() {
            let mut c = self.cb.inner.lock().unwrap();
            let start = c.commands.len();
            c.commands.extend(std::mem::take(&mut self.fence_waits).into_iter().map(Command::WaitFence));
            c.commands.push(Command::Render(pass));
            c.commands.extend(std::mem::take(&mut self.fence_updates).into_iter().map(Command::UpdateFence));
            self.info.record(&mut c, start);
            c.encoder_open = false;
        }
    }
}

// ------------------------------------------------------- command buffer errors

/// `MTLCommandBufferErrorOption`
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CommandBufferErrorOption {
    #[default]
    None,
    EncoderExecutionStatus,
}

/// `MTLCommandBufferDescriptor`
#[derive(Debug, Clone, Default)]
pub struct CommandBufferDescriptor {
    /// `errorOptions`
    pub error_options: CommandBufferErrorOption,
}

/// `MTLCommandEncoderErrorState`
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommandEncoderErrorState {
    Unknown,
    Completed,
    Affected,
    Pending,
    Faulted,
}

/// `MTLCommandBufferEncoderInfo`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandBufferEncoderInfo {
    pub label: Option<String>,
    pub debug_signposts: Vec<String>,
    pub error_state: CommandEncoderErrorState,
}

#[derive(Default, Clone)]
struct EncoderInfoBuilder {
    label: Option<String>,
    signposts: Vec<String>,
}

struct EncoderRecord {
    info: EncoderInfoBuilder,
    commands: std::ops::Range<usize>,
}

impl EncoderInfoBuilder {
    fn record(&self, c: &mut CbInner, start: usize) {
        let commands = start..c.commands.len();
        c.encoders.push(EncoderRecord { info: self.clone(), commands });
    }
}

impl CommandQueue {
    /// `commandBufferWithDescriptor:`
    pub fn new_command_buffer_with_descriptor(&self, descriptor: &CommandBufferDescriptor) -> CommandBuffer {
        let cb = self.new_command_buffer();
        cb.inner.lock().unwrap().error_options = descriptor.error_options;
        cb
    }
}

impl CommandBuffer {
    /// `errorOptions`
    pub fn error_options(&self) -> CommandBufferErrorOption {
        self.inner.lock().unwrap().error_options
    }

    /// The `MTLCommandBufferEncoderInfoErrorKey` entry of the error: one item per encoder, in the
    /// order they were encoded. Empty unless a command failed and the command buffer was made with
    /// [`CommandBufferErrorOption::EncoderExecutionStatus`].
    pub fn encoder_infos(&self) -> Vec<CommandBufferEncoderInfo> {
        let c = self.inner.lock().unwrap();
        let (Some(failed), CommandBufferErrorOption::EncoderExecutionStatus) = (c.failed_at, c.error_options) else {
            return Vec::new();
        };
        c.encoders
            .iter()
            .map(|e| CommandBufferEncoderInfo {
                label: e.info.label.clone(),
                debug_signposts: e.info.signposts.clone(),
                error_state: if e.commands.contains(&failed) {
                    CommandEncoderErrorState::Faulted
                } else if e.commands.end <= failed {
                    CommandEncoderErrorState::Completed
                } else {
                    CommandEncoderErrorState::Pending
                },
            })
            .collect()
    }
}

// ------------------------------------------------------------------ counters

/// The value of a sample that was never taken (`MTLCounterErrorValue`).
pub const COUNTER_ERROR_VALUE: u64 = u64::MAX;

/// `MTLCounterSamplingPoint`
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CounterSamplingPoint {
    AtStageBoundary,
    AtDrawBoundary,
    AtDispatchBoundary,
    AtTileDispatchBoundary,
    AtBlitBoundary,
}

/// `MTLCounterSampleBuffer`. The only counter set is `timestamp`, in nanoseconds since 1970.
#[derive(Clone)]
pub struct CounterSampleBuffer {
    samples: Arc<Mutex<Vec<u64>>>,
}

impl CounterSampleBuffer {
    /// `sampleCount`
    pub fn sample_count(&self) -> usize {
        self.samples.lock().unwrap().len()
    }

    /// `resolveCounterRange:`
    pub fn resolve_counter_range(&self, range: std::ops::Range<usize>) -> Result<Vec<u64>> {
        self.check_range(&range)?;
        Ok(self.values(range))
    }

    fn check_index(&self, index: usize) -> Result<()> {
        if index >= self.sample_count() {
            return invalid("the sample index is outside the counter sample buffer");
        }
        Ok(())
    }

    fn check_range(&self, range: &std::ops::Range<usize>) -> Result<()> {
        if range.start > range.end || range.end > self.sample_count() {
            return invalid("the range is outside the counter sample buffer");
        }
        Ok(())
    }

    fn values(&self, range: std::ops::Range<usize>) -> Vec<u64> {
        self.samples.lock().unwrap()[range].to_vec()
    }

    fn sample(&self, index: usize) {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
        self.samples.lock().unwrap()[index] = now;
    }
}

impl Device {
    /// `supportsCounterSampling:`
    pub fn supports_counter_sampling(&self, point: CounterSamplingPoint) -> bool {
        matches!(point, CounterSamplingPoint::AtDispatchBoundary | CounterSamplingPoint::AtBlitBoundary)
    }

    /// `newCounterSampleBufferWithDescriptor:error:` for timestamps.
    pub fn new_counter_sample_buffer(&self, sample_count: usize) -> Result<CounterSampleBuffer> {
        if sample_count == 0 || sample_count > 4096 {
            return invalid("a counter sample buffer holds 1 to 4096 samples");
        }
        Ok(CounterSampleBuffer { samples: Arc::new(Mutex::new(vec![COUNTER_ERROR_VALUE; sample_count])) })
    }
}
