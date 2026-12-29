//! CPU reference backend: runs Apple AIR directly, with no GPU and no driver.
//!
//! This is an interpreter over the instructions decoded by `ir.rs`. It is the
//! part that gives OpenMetal real Metal behaviour without any hardware:
//! compute kernels run for every thread of a dispatch, and single vertex or
//! fragment functions can be run on given inputs.
//!
//! See `docs/CPU-BACKEND.md` for the supported instructions and functions.

use crate::ir::*;
use crate::layout;
use std::collections::HashMap;
use std::fmt;

#[derive(Debug)]
pub struct ExecError(pub String);

impl fmt::Display for ExecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}
impl std::error::Error for ExecError {}

pub type Res<T> = std::result::Result<T, ExecError>;

fn bail<T>(s: impl Into<String>) -> Res<T> {
    Err(ExecError(s.into()))
}

/// Instructions one thread may run before we assume an endless loop.
const MAX_STEPS: u64 = 50_000_000;

// ------------------------------------------------------------------ values

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Space {
    /// memory of one thread (made by `alloca`)
    Local,
    /// a bound buffer; `id` is the Metal buffer index
    Buffer,
    /// threadgroup memory shared by the threads of one group; `id` is the region number
    Threadgroup,
    /// a handle to a bound texture; `id` is the Metal texture index
    Texture,
    /// a sampler declared in the shader; `id` is the value id of its global
    Sampler,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ptr {
    pub space: Space,
    pub id: u32,
    pub off: i64,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Val {
    Int { bits: u32, v: u64 },
    Half(f32),
    Float(f32),
    Double(f64),
    Vec(Vec<Val>),
    Agg(Vec<Val>),
    Ptr(Ptr),
}

impl Val {
    pub fn uint(v: u32) -> Val {
        Val::Int { bits: 32, v: v as u64 }
    }
    pub fn float(v: f32) -> Val {
        Val::Float(v)
    }
    pub fn float4(a: [f32; 4]) -> Val {
        Val::Vec(a.iter().map(|&x| Val::Float(x)).collect())
    }
    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Val::Float(x) | Val::Half(x) => Some(*x),
            Val::Double(x) => Some(*x as f32),
            _ => None,
        }
    }
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Val::Int { v, .. } => Some(*v),
            _ => None,
        }
    }
    pub fn components(&self) -> Option<&[Val]> {
        match self {
            Val::Vec(v) | Val::Agg(v) => Some(v),
            _ => None,
        }
    }
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 }
}

fn sext(v: u64, bits: u32) -> i64 {
    if bits == 0 || bits >= 64 {
        v as i64
    } else {
        ((v << (64 - bits)) as i64) >> (64 - bits)
    }
}

pub fn f32_to_f16_bits(f: f32) -> u16 {
    let x = f.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32;
    let man = x & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (man | 0x80_0000) >> (1 - e);
        let m = m + 0x1000;
        return sign | (m >> 13) as u16;
    }
    let m = man + 0x1000;
    if m & 0x80_0000 != 0 {
        let e = e + 1;
        if e >= 0x1f {
            return sign | 0x7c00;
        }
        return sign | ((e as u16) << 10);
    }
    sign | ((e as u16) << 10) | (m >> 13) as u16
}

pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign
        } else {
            let mut e = 127 - 15 + 1;
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | ((e as u32) << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | (man << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

use crate::raster::Compare;

fn round_half(x: f32) -> f32 {
    f16_bits_to_f32(f32_to_f16_bits(x))
}

// ------------------------------------------------------------------ memory

/// `MTLSamplerAddressMode`
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SamplerAddressMode {
    ClampToEdge,
    Repeat,
    MirrorRepeat,
    /// texels outside the texture are all zero
    ClampToZero,
}

/// `MTLSamplerMinMagFilter`
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SamplerMinMagFilter {
    Nearest,
    Linear,
}

/// `MTLSamplerMipFilter`
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SamplerMipFilter {
    NotMipmapped,
    Nearest,
    Linear,
}

/// `MTLSamplerDescriptor`: also how the settings of a `constexpr sampler` are held.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplerDescriptor {
    pub s_address_mode: SamplerAddressMode,
    pub t_address_mode: SamplerAddressMode,
    pub min_filter: SamplerMinMagFilter,
    pub mag_filter: SamplerMinMagFilter,
    pub mip_filter: SamplerMipFilter,
    pub lod_min_clamp: f32,
    pub lod_max_clamp: f32,
    /// used by `sample_compare`: passes when `reference <op> texel`
    pub compare_function: Compare,
}

impl Default for SamplerDescriptor {
    /// Metal's defaults.
    fn default() -> Self {
        SamplerDescriptor {
            s_address_mode: SamplerAddressMode::ClampToEdge,
            t_address_mode: SamplerAddressMode::ClampToEdge,
            min_filter: SamplerMinMagFilter::Nearest,
            mag_filter: SamplerMinMagFilter::Nearest,
            mip_filter: SamplerMipFilter::NotMipmapped,
            lod_min_clamp: 0.0,
            lod_max_clamp: f32::MAX,
            compare_function: Compare::Never,
        }
    }
}

impl SamplerDescriptor {
    /// Decode the 64-bit word Apple's compiler stores for a sampler. The layout
    /// was worked out from the compiled samples, so only values seen there are
    /// accepted; anything else is an error rather than a guess.
    fn decode(bits: u64) -> Res<SamplerDescriptor> {
        let unsupported = || ExecError(format!("sampler setting {bits:#018x} is not supported yet"));
        // everything but the filters and compare field: LOD clamp 0..max
        if bits & !0x000f_7fff != 0x007b_ff00_0000_0000 {
            return Err(unsupported());
        }
        let address = |shift: u32| match (bits >> shift) & 7 {
            1 => Ok(SamplerAddressMode::ClampToEdge),
            2 => Ok(SamplerAddressMode::Repeat),
            _ => Err(unsupported()),
        };
        let filter = |shift: u32| match (bits >> shift) & 3 {
            0 => Ok(SamplerMinMagFilter::Nearest),
            1 => Ok(SamplerMinMagFilter::Linear),
            _ => Err(unsupported()),
        };
        let mip_filter = match (bits >> 13) & 3 {
            0 => SamplerMipFilter::NotMipmapped,
            2 => SamplerMipFilter::Linear,
            _ => return Err(unsupported()),
        };
        let compare_function = match (bits >> 16) & 0xf {
            8 => Compare::Never,
            2 => Compare::LessEqual,
            _ => return Err(unsupported()),
        };
        Ok(SamplerDescriptor {
            compare_function,
            s_address_mode: address(0)?,
            t_address_mode: address(3)?,
            mag_filter: filter(9)?,
            min_filter: filter(11)?,
            mip_filter,
            ..Default::default()
        })
    }
}

/// The settings of a `constexpr sampler` in words, for the SPIR-V translator's notes.
pub fn describe_sampler(bits: u64) -> Res<String> {
    let s = SamplerDescriptor::decode(bits)?;
    let filter = |f: SamplerMinMagFilter| if f == SamplerMinMagFilter::Linear { "linear" } else { "nearest" };
    Ok(format!(
        "address {:?}/{:?}, mag filter {}, min filter {}, mip filter {}{}",
        s.s_address_mode,
        s.t_address_mode,
        filter(s.mag_filter),
        filter(s.min_filter),
        if s.mip_filter == SamplerMipFilter::Linear { "linear" } else { "nearest" },
        if s.compare_function == Compare::LessEqual { ", compare less_equal" } else { "" }
    ))
}

/// Pick the cube face a direction points at (+x, -x, +y, -y, +z, -z) and the
/// coordinate on it, with the derivatives of that coordinate.
fn cube_face(dir: [f32; 3], dx: [f32; 3], dy: [f32; 3]) -> (u32, [f32; 2], [f32; 2], [f32; 2]) {
    let [x, y, z] = dir.map(f32::abs);
    let major = if x >= y && x >= z { 0 } else if y >= z { 1 } else { 2 };
    let negative = dir[major] < 0.0;
    let sign = if negative { -1.0 } else { 1.0 };
    // the two face axes of a vector, as (s, t)
    let axes = |v: [f32; 3]| match major {
        0 => [-sign * v[2], -v[1]],
        1 => [v[0], sign * v[2]],
        _ => [sign * v[0], -v[1]],
    };
    let ma = dir[major].abs();
    let st = axes(dir);
    let uv = [0.5 * st[0] / ma + 0.5, 0.5 * st[1] / ma + 0.5];
    // quotient rule
    let derivative = |d: [f32; 3]| {
        let ds = axes(d);
        let dma = sign * d[major];
        [0.5 * (ds[0] * ma - st[0] * dma) / (ma * ma), 0.5 * (ds[1] * ma - st[1] * dma) / (ma * ma)]
    };
    (major as u32 * 2 + u32::from(negative), uv, derivative(dx), derivative(dy))
}

fn lerp4(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t)
}

/// The working copy of every buffer a dispatch can touch.
#[derive(Debug, Default, Clone)]
pub struct BufferSpace {
    pub data: Vec<Vec<u8>>,
    /// Metal buffer index -> position in `data`
    pub slots: HashMap<u32, usize>,
    /// threadgroup memory (see [`GroupMem`])
    pub group: GroupMem,
    pub textures: Vec<TextureData>,
    /// Metal texture index -> position in `textures`
    pub texture_slots: HashMap<u32, usize>,
    /// samplers bound to `[[sampler(n)]]` arguments
    pub samplers: HashMap<u32, SamplerDescriptor>,
    /// lanes in a SIMD-group; 0 means [`SIMD_WIDTH`] (32, as on Apple GPUs)
    pub simd_width: u32,
    /// worker threads for `dispatch_compute`: 0 means the `OPENMETAL_THREADS` environment variable,
    /// or else the number of CPUs; 1 runs everything on the calling thread
    pub threads: u32,
}

/// Pixel layouts the CPU backend can read and write. Bytes are in the order of the name
/// (little-endian for the wider channels).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TexelFormat {
    R8Unorm,
    R8Snorm,
    Rg8Unorm,
    Rg8Snorm,
    Rgba8Snorm,
    R16Unorm,
    Rg16Unorm,
    Rgba16Unorm,
    Rgb10A2Unorm,
    Rgba8Unorm,
    Rgba8UnormSrgb,
    Bgra8Unorm,
    Bgra8UnormSrgb,
    R16Float,
    Rg16Float,
    Rgba16Float,
    R32Float,
    Rg32Float,
    Rgba32Float,
    /// the `Uint` and `Sint` formats are read and written by shaders as integers
    Rgba8Uint,
    Rgba8Sint,
    Rgba16Uint,
    Rgba16Sint,
    R32Uint,
    R32Sint,
    Rgba32Uint,
    Rgba32Sint,
    R8Uint,
    R8Sint,
    Rg8Uint,
    Rg8Sint,
    R16Uint,
    R16Sint,
    Rg16Uint,
    Rg16Sint,
    Rg32Uint,
    Rg32Sint,
    /// one 32-bit float depth value per pixel
    Depth32Float,
    /// one 8-bit stencil value per pixel (read and written as 0..255)
    Stencil8,
}

impl TexelFormat {
    pub fn bytes_per_pixel(self) -> usize {
        use TexelFormat::*;
        match self {
            R8Unorm | R8Snorm | R8Uint | R8Sint | Stencil8 => 1,
            Rg8Unorm | Rg8Snorm | R16Float | R16Unorm | Rg8Uint | Rg8Sint | R16Uint | R16Sint => 2,
            Rgba8Unorm | Rgba8UnormSrgb | Bgra8Unorm | Bgra8UnormSrgb | Rg16Float | R32Float | Depth32Float | Rgba8Snorm | Rg16Unorm | Rgb10A2Unorm | Rg16Uint | Rg16Sint => 4,
            Rgba16Float | Rg32Float | Rgba16Unorm | Rg32Uint | Rg32Sint => 8,
            Rgba32Float | Rgba32Uint | Rgba32Sint => 16,
            Rgba8Uint | Rgba8Sint | R32Uint | R32Sint => 4,
            Rgba16Uint | Rgba16Sint => 8,
        }
    }

    /// Can it be a colour attachment, and have mipmaps made?
    pub fn is_color(self) -> bool {
        !matches!(self, TexelFormat::Depth32Float | TexelFormat::Stencil8) && self.integer().is_none()
    }

    /// For an integer format: (bytes per channel, is it signed).
    pub(crate) fn integer(self) -> Option<(usize, bool)> {
        use TexelFormat::*;
        match self {
            R8Uint | Rg8Uint | Rgba8Uint => Some((1, false)),
            R8Sint | Rg8Sint | Rgba8Sint => Some((1, true)),
            R16Uint | Rg16Uint | Rgba16Uint => Some((2, false)),
            R16Sint | Rg16Sint | Rgba16Sint => Some((2, true)),
            R32Uint | Rg32Uint | Rgba32Uint => Some((4, false)),
            R32Sint | Rg32Sint | Rgba32Sint => Some((4, true)),
            _ => None,
        }
    }

    /// Does it hold only values from 0 to 1?
    pub fn is_unorm(self) -> bool {
        use TexelFormat::*;
        matches!(self, R8Unorm | Rg8Unorm | Rgba8Unorm | Rgba8UnormSrgb | Bgra8Unorm | Bgra8UnormSrgb | R16Unorm | Rg16Unorm | Rgba16Unorm | Rgb10A2Unorm)
    }

    /// Does it hold only values from -1 to 1?
    pub fn is_snorm(self) -> bool {
        matches!(self, TexelFormat::R8Snorm | TexelFormat::Rg8Snorm | TexelFormat::Rgba8Snorm)
    }

    fn channels(self) -> usize {
        use TexelFormat::*;
        match self {
            R8Unorm | R8Snorm | R16Unorm | R16Float | R32Float | R32Uint | R32Sint | R8Uint | R8Sint | R16Uint | R16Sint | Depth32Float | Stencil8 => 1,
            Rg8Unorm | Rg8Snorm | Rg16Unorm | Rg16Float | Rg32Float | Rg8Uint | Rg8Sint | Rg16Uint | Rg16Sint | Rg32Uint | Rg32Sint => 2,
            _ => 4,
        }
    }

    /// The pixel in `b` (channels it does not have read as 0, 0, 0, 1).
    fn decode(self, b: &[u8]) -> [f32; 4] {
        use TexelFormat::*;
        let mut px = [0.0, 0.0, 0.0, 1.0];
        if self == Rgb10A2Unorm {
            let v = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            let ten = |shift: u32| ((v >> shift) & 1023) as f32 / 1023.0;
            return [ten(0), ten(10), ten(20), (v >> 30) as f32 / 3.0];
        }
        for (i, c) in px.iter_mut().enumerate().take(self.channels()) {
            *c = match self {
                R8Unorm | Rg8Unorm | Rgba8Unorm | Bgra8Unorm => f32::from(b[i]) / 255.0,
                R8Snorm | Rg8Snorm | Rgba8Snorm => (f32::from(b[i] as i8) / 127.0).max(-1.0),
                R16Unorm | Rg16Unorm | Rgba16Unorm => f32::from(u16::from_le_bytes([b[2 * i], b[2 * i + 1]])) / 65535.0,
                Rgb10A2Unorm => unreachable!("packed, decoded above"),
                Rgba8UnormSrgb | Bgra8UnormSrgb => {
                    let x = f32::from(b[i]) / 255.0;
                    if i == 3 {
                        x
                    } else if x <= 0.04045 {
                        x / 12.92
                    } else {
                        ((x + 0.055) / 1.055).powf(2.4)
                    }
                }
                R16Float | Rg16Float | Rgba16Float => f16_bits_to_f32(u16::from_le_bytes([b[2 * i], b[2 * i + 1]])),
                R32Float | Rg32Float | Rgba32Float | Depth32Float => f32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]),
                Stencil8 => f32::from(b[i]),
                // shaders do not read these as floats: see `read_int`
                _ => 0.0,
            };
        }
        if matches!(self, Bgra8Unorm | Bgra8UnormSrgb) {
            px.swap(0, 2);
        }
        px
    }

    fn encode(self, mut px: [f32; 4], b: &mut [u8]) {
        use TexelFormat::*;
        let byte = |x: f32| round_even(f64::from(x.clamp(0.0, 1.0)) * 255.0) as u8;
        if matches!(self, Bgra8Unorm | Bgra8UnormSrgb) {
            px.swap(0, 2);
        }
        if self == Rgb10A2Unorm {
            let q = |x: f32, max: f64| round_even(f64::from(x.clamp(0.0, 1.0)) * max) as u32;
            let v = q(px[0], 1023.0) | q(px[1], 1023.0) << 10 | q(px[2], 1023.0) << 20 | q(px[3], 3.0) << 30;
            b[..4].copy_from_slice(&v.to_le_bytes());
            return;
        }
        for (i, &c) in px.iter().enumerate().take(self.channels()) {
            match self {
                R8Unorm | Rg8Unorm | Rgba8Unorm | Bgra8Unorm => b[i] = byte(c),
                R8Snorm | Rg8Snorm | Rgba8Snorm => b[i] = round_even(f64::from(c.clamp(-1.0, 1.0)) * 127.0) as i64 as u8,
                R16Unorm | Rg16Unorm | Rgba16Unorm => b[2 * i..2 * i + 2].copy_from_slice(&(round_even(f64::from(c.clamp(0.0, 1.0)) * 65535.0) as u16).to_le_bytes()),
                Rgb10A2Unorm => unreachable!("packed, encoded above"),
                Rgba8UnormSrgb | Bgra8UnormSrgb => {
                    let x = c.clamp(0.0, 1.0);
                    b[i] = byte(if i == 3 {
                        x
                    } else if x <= 0.003_130_8 {
                        x * 12.92
                    } else {
                        1.055 * x.powf(1.0 / 2.4) - 0.055
                    })
                }
                R16Float | Rg16Float | Rgba16Float => b[2 * i..2 * i + 2].copy_from_slice(&f32_to_f16_bits(c).to_le_bytes()),
                R32Float | Rg32Float | Rgba32Float | Depth32Float => b[4 * i..4 * i + 4].copy_from_slice(&c.to_le_bytes()),
                Stencil8 => b[i] = c.clamp(0.0, 255.0) as u8,
                _ => {}
            }
        }
    }
}

/// A 2D texture or 2D array, optionally with mip levels. Rows are tightly
/// packed; data holds every layer of level 0, then every layer of level 1, ...
#[derive(Debug, Clone)]
pub struct TextureData {
    pub format: TexelFormat,
    pub width: u32,
    pub height: u32,
    pub layers: u32,
    pub levels: u32,
    pub data: Vec<u8>,
}

impl TextureData {
    /// Width and height of a mip level.
    pub fn level_size(&self, level: u32) -> (u32, u32) {
        ((self.width >> level).max(1), (self.height >> level).max(1))
    }

    fn layer_len(&self, level: u32) -> usize {
        let (w, h) = self.level_size(level);
        w as usize * h as usize * self.format.bytes_per_pixel()
    }

    /// Where one layer of one mip level is in `data`.
    pub fn image_range(&self, level: u32, layer: u32) -> std::ops::Range<usize> {
        let before: usize = (0..level).map(|l| self.layer_len(l) * self.layers as usize).sum();
        let start = before + self.layer_len(level) * layer as usize;
        start..start + self.layer_len(level)
    }

    /// A pixel of a given level and layer; the caller keeps x and y in range.
    fn texel(&self, level: u32, layer: u32, x: i64, y: i64) -> [f32; 4] {
        let w = i64::from(self.level_size(level).0);
        let o = self.image_range(level, layer).start + (y * w + x) as usize * self.format.bytes_per_pixel();
        self.decode_at(o)
    }

    /// Filtered read of one mip level.
    fn filter(&self, s: &SamplerDescriptor, linear: bool, level: u32, layer: u32, uv: [f32; 2], off: [i64; 2], reference: Option<f32>) -> [f32; 4] {
        let (w, h) = self.level_size(level);
        let (w, h) = (i64::from(w), i64::from(h));
        // `None`: outside a clamp-to-zero texture
        let wrap = |i: i64, n: i64, mode: SamplerAddressMode| match mode {
            SamplerAddressMode::ClampToEdge => Some(i.clamp(0, n - 1)),
            SamplerAddressMode::Repeat => Some(i.rem_euclid(n)),
            SamplerAddressMode::MirrorRepeat => {
                let m = i.rem_euclid(2 * n);
                Some(if m < n { m } else { 2 * n - 1 - m })
            }
            SamplerAddressMode::ClampToZero => (0..n).contains(&i).then_some(i),
        };
        let at = |x: i64, y: i64| {
            let x = wrap(x.saturating_add(off[0]), w, s.s_address_mode);
            let y = wrap(y.saturating_add(off[1]), h, s.t_address_mode);
            let px = match (x, y) {
                (Some(x), Some(y)) => self.texel(level, layer, x, y),
                _ => [0.0; 4],
            };
            // a depth comparison happens per texel, before filtering
            match reference {
                Some(r) => [if s.compare_function.passes(r, px[0]) { 1.0 } else { 0.0 }; 4],
                None => px,
            }
        };
        if !linear {
            return at((uv[0] * w as f32).floor() as i64, (uv[1] * h as f32).floor() as i64);
        }
        let (u, v) = (uv[0] * w as f32 - 0.5, uv[1] * h as f32 - 0.5);
        let (x, y) = (u.floor() as i64, v.floor() as i64);
        let (fx, fy) = (u - u.floor(), v - v.floor());
        let top = lerp4(at(x, y), at(x.saturating_add(1), y), fx);
        let bottom = lerp4(at(x, y.saturating_add(1)), at(x.saturating_add(1), y.saturating_add(1)), fx);
        lerp4(top, bottom, fy)
    }

    #[allow(clippy::too_many_arguments)]
    fn sample(&self, s: &SamplerDescriptor, layer: u32, uv: [f32; 2], lambda: f32, off: [i64; 2], reference: Option<f32>) -> [f32; 4] {
        let max = (self.levels - 1) as f32;
        let clamped = if lambda.is_nan() { 0.0 } else { lambda.max(s.lod_min_clamp).min(s.lod_max_clamp) };
        let which = if clamped <= 0.0 { s.mag_filter } else { s.min_filter };
        let linear = which == SamplerMinMagFilter::Linear;
        let l = clamped.clamp(0.0, max);
        match s.mip_filter {
            SamplerMipFilter::NotMipmapped => self.filter(s, linear, 0, layer, uv, off, reference),
            SamplerMipFilter::Nearest => self.filter(s, linear, l.round() as u32, layer, uv, off, reference),
            SamplerMipFilter::Linear => {
                let base = l.floor();
                let a = self.filter(s, linear, base as u32, layer, uv, off, reference);
                if l == base {
                    return a;
                }
                lerp4(a, self.filter(s, linear, base as u32 + 1, layer, uv, off, reference), l - base)
            }
        }
    }

    fn offset(&self, x: i64, y: i64) -> Res<usize> {
        if x < 0 || y < 0 || x >= i64::from(self.width) || y >= i64::from(self.height) {
            return bail(format!("pixel ({x}, {y}) is outside the {}x{} texture", self.width, self.height));
        }
        Ok((y as usize * self.width as usize + x as usize) * self.format.bytes_per_pixel())
    }

    /// One sample of a multisample texture, whose samples are stored as layers.
    pub(crate) fn read_sample(&self, sample: u32, x: i64, y: i64) -> Res<[f32; 4]> {
        Ok(self.decode_at(self.image_range(0, sample).start + self.offset(x, y)?))
    }

    pub(crate) fn write_sample(&mut self, sample: u32, x: i64, y: i64, px: [f32; 4]) -> Res<()> {
        let o = self.image_range(0, sample).start + self.offset(x, y)?;
        let n = self.format.bytes_per_pixel();
        self.format.encode(px, &mut self.data[o..o + n]);
        Ok(())
    }

    /// A pixel of an integer texture as four 32-bit values; missing channels read as 0, 0, 0, 1.
    fn read_int(&self, x: i64, y: i64) -> Res<[u32; 4]> {
        let Some((size, signed)) = self.format.integer() else { return bail("not an integer texture") };
        let o = self.offset(x, y)?;
        let mut px = [0, 0, 0, 1];
        for (i, out) in px.iter_mut().enumerate().take(self.format.channels()) {
            let mut b = [0u8; 4];
            b[..size].copy_from_slice(&self.data[o + i * size..][..size]);
            let v = u32::from_le_bytes(b);
            let shift = 32 - 8 * size as u32;
            *out = if signed { (((v << shift) as i32) >> shift) as u32 } else { v };
        }
        Ok(px)
    }

    /// Store integers, limited to what a channel can hold.
    fn write_int(&mut self, x: i64, y: i64, px: [u32; 4]) -> Res<()> {
        let Some((size, signed)) = self.format.integer() else { return bail("not an integer texture") };
        let o = self.offset(x, y)?;
        let bits = 8 * size as u32;
        for (i, &v) in px.iter().enumerate().take(self.format.channels()) {
            let v = if signed {
                let max = (1i64 << (bits - 1)) - 1;
                i64::from(v as i32).clamp(-max - 1, max) as u32
            } else {
                u64::from(v).min((1u64 << bits) - 1) as u32
            };
            self.data[o + i * size..][..size].copy_from_slice(&v.to_le_bytes()[..size]);
        }
        Ok(())
    }

    pub(crate) fn read(&self, x: i64, y: i64) -> Res<[f32; 4]> {
        Ok(self.decode_at(self.offset(x, y)?))
    }

    fn decode_at(&self, o: usize) -> [f32; 4] {
        self.format.decode(&self.data[o..o + self.format.bytes_per_pixel()])
    }

    pub(crate) fn write(&mut self, x: i64, y: i64, px: [f32; 4]) -> Res<()> {
        let o = self.offset(x, y)?;
        let n = self.format.bytes_per_pixel();
        self.format.encode(px, &mut self.data[o..o + n]);
        Ok(())
    }

    /// A 2x2 box filter of four pixels of `src` (rows of `width` pixels), used to make mipmaps.
    pub(crate) fn box_filter(format: TexelFormat, src: &[u8], width: u32, xs: [u32; 2], ys: [u32; 2], out: &mut Vec<u8>) {
        let bpp = format.bytes_per_pixel();
        let mut sum = [0.0f32; 4];
        for y in ys {
            for x in xs {
                let o = (y as usize * width as usize + x as usize) * bpp;
                let px = format.decode(&src[o..o + bpp]);
                for c in 0..4 {
                    sum[c] += px[c];
                }
            }
        }
        let start = out.len();
        out.resize(start + bpp, 0);
        format.encode(sum.map(|s| s / 4.0), &mut out[start..]);
    }
}

/// Memory shared by the threads of one threadgroup.
#[derive(Debug, Default, Clone)]
pub struct GroupMem {
    /// Bytes of threadgroup memory for each `[[threadgroup(n)]]` argument.
    /// Set before a dispatch (Metal: `setThreadgroupMemoryLength:atIndex:`).
    pub arg_sizes: HashMap<u32, usize>,
    /// The regions of the threadgroup that is running. `dispatch_compute`
    /// makes these for every threadgroup: first the kernel's static
    /// threadgroup variables, then one per `[[threadgroup(n)]]` argument.
    pub regions: Vec<Vec<u8>>,
}

/// Threadgroup memory a kernel may use in total (Metal's limit is 32 KiB on most devices).
pub const MAX_THREADGROUP_MEMORY: usize = 32 * 1024;
/// Threads in a SIMD-group on the CPU device.
pub const SIMD_WIDTH: u32 = 32;

impl BufferSpace {
    fn workers(&self) -> usize {
        if self.threads != 0 {
            return self.threads as usize;
        }
        std::env::var("OPENMETAL_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1))
    }

    fn simd(&self) -> u32 {
        if self.simd_width == 0 { SIMD_WIDTH } else { self.simd_width }
    }

    fn range(&self, slot: u32, off: i64, n: usize) -> Res<(usize, usize, usize)> {
        let idx = *self.slots.get(&slot).ok_or_else(|| ExecError(format!("no buffer is bound at index {slot}")))?;
        let len = self.data[idx].len();
        if off < 0 || (off as u64).checked_add(n as u64).map_or(true, |e| e > len as u64) {
            return bail(format!("buffer {slot}: access of {n} bytes at offset {off} is outside its {len} bytes"));
        }
        Ok((idx, off as usize, off as usize + n))
    }
}

// ------------------------------------------------------------- shader inputs

/// Everything a single shader invocation can ask for.
#[derive(Debug, Clone, Default)]
pub struct ThreadCtx {
    pub thread_position_in_grid: [u32; 3],
    pub thread_position_in_threadgroup: [u32; 3],
    pub threadgroup_position_in_grid: [u32; 3],
    pub threads_per_threadgroup: [u32; 3],
    pub threadgroups_per_grid: [u32; 3],
    pub threads_per_grid: [u32; 3],
    pub thread_index_in_threadgroup: u32,
    pub thread_index_in_simdgroup: u32,
    pub threads_per_simdgroup: u32,
    /// region number of each `[[threadgroup(n)]]` argument (filled in by `dispatch_compute`)
    pub threadgroup_regions: HashMap<u32, u32>,
    pub vertex_id: u32,
    pub instance_id: u32,
    /// vertex attributes by `[[attribute(n)]]`
    pub attributes: HashMap<u32, Val>,
    pub frag_coord: [f32; 4],
    pub front_facing: bool,
    /// `[[point_coord]]`: where in a point the pixel is, from (0, 0) at the top left
    pub point_coord: [f32; 2],
    /// `[[primitive_id]]`
    pub primitive_id: u32,
    /// a pixel outside the triangle, run only so its quad has derivatives:
    /// it writes nothing and has no result
    pub helper: bool,
    /// interpolated fragment inputs, in the order the shader declares them
    pub varyings: Vec<Val>,
    /// byte offset each buffer was bound with (`setBuffer:offset:atIndex:`)
    pub buffer_offsets: HashMap<u32, i64>,
}

fn shape_uint(m: &Module, ty: TypeId, v: [u32; 3], what: &str) -> Res<Val> {
    let u = |x: u32| Val::Int { bits: 32, v: x as u64 };
    match m.ty(ty) {
        Type::Int(32) => Ok(u(v[0])),
        Type::Vector { n: 2, .. } => Ok(Val::Vec(vec![u(v[0]), u(v[1])])),
        Type::Vector { n: 3, .. } => Ok(Val::Vec(vec![u(v[0]), u(v[1]), u(v[2])])),
        _ => bail(format!("{what} must be uint, uint2 or uint3")),
    }
}

/// Make a fetched vertex attribute fit the shader's argument: extra components are dropped and
/// numbers take the width the argument has.
fn fit_attribute(m: &Module, ty: TypeId, v: &Val) -> Val {
    let scalar = |ty: TypeId, v: &Val| match (m.ty(ty), v) {
        (Type::Half, Val::Float(f)) => Val::Half(round_half(*f)),
        (Type::Int(w), Val::Int { v, .. }) => Val::Int { bits: *w, v: v & mask(*w) },
        _ => v.clone(),
    };
    match (m.ty(ty), v) {
        (Type::Vector { n, elem }, Val::Vec(items)) => Val::Vec(items.iter().take(*n as usize).map(|i| scalar(*elem, i)).collect()),
        (_, Val::Vec(items)) if !items.is_empty() => scalar(ty, &items[0]),
        _ => scalar(ty, v),
    }
}

/// Build the argument list of an entry point for one invocation.
pub fn bind_args(m: &Module, entry: &EntryPoint, ctx: &ThreadCtx) -> Res<Vec<Val>> {
    let f = &m.functions[entry.function];
    let mut args: Vec<Option<Val>> = vec![None; f.args.len()];
    let mut varying = 0usize;
    for item in &entry.inputs {
        let idx = item.first_int().ok_or_else(|| ExecError("input without an argument index".into()))? as usize;
        if idx >= args.len() {
            return bail("input refers to a missing argument");
        }
        let ty = f.values[idx].ty;
        let kind = item.kind().unwrap_or("");
        let v = match kind {
            "air.buffer" => {
                let slot = item.int_after("air.location_index").ok_or_else(|| ExecError("buffer without a slot".into()))? as u32;
                if item.int_after("air.address_space") == Some(3) {
                    // a [[threadgroup(n)]] argument
                    let region = ctx
                        .threadgroup_regions
                        .get(&slot)
                        .copied()
                        .ok_or_else(|| ExecError(format!("no threadgroup memory was provided for index {slot}")))?;
                    Val::Ptr(Ptr { space: Space::Threadgroup, id: region, off: 0 })
                } else {
                    let off = ctx.buffer_offsets.get(&slot).copied().unwrap_or(0);
                    Val::Ptr(Ptr { space: Space::Buffer, id: slot, off })
                }
            }
            "air.texture" => {
                let slot = item.int_after("air.location_index").ok_or_else(|| ExecError("texture without a slot".into()))? as u32;
                Val::Ptr(Ptr { space: Space::Texture, id: slot, off: 0 })
            }
            "air.sampler" => {
                let slot = item.int_after("air.location_index").ok_or_else(|| ExecError("sampler without a slot".into()))? as u32;
                Val::Ptr(Ptr { space: Space::Sampler, id: slot, off: 1 })
            }
            "air.thread_position_in_grid" => shape_uint(m, ty, ctx.thread_position_in_grid, kind)?,
            "air.thread_position_in_threadgroup" => shape_uint(m, ty, ctx.thread_position_in_threadgroup, kind)?,
            "air.threadgroup_position_in_grid" => shape_uint(m, ty, ctx.threadgroup_position_in_grid, kind)?,
            "air.threads_per_threadgroup" => shape_uint(m, ty, ctx.threads_per_threadgroup, kind)?,
            "air.threadgroups_per_grid" => shape_uint(m, ty, ctx.threadgroups_per_grid, kind)?,
            "air.threads_per_grid" => shape_uint(m, ty, ctx.threads_per_grid, kind)?,
            "air.thread_index_in_threadgroup" => Val::uint(ctx.thread_index_in_threadgroup),
            "air.thread_index_in_simdgroup" => Val::uint(ctx.thread_index_in_simdgroup),
            // declared as `ushort`
            "air.thread_index_in_quadgroup" => Val::Int { bits: 16, v: u64::from(ctx.thread_index_in_simdgroup % 4) },
            "air.threads_per_simdgroup" => Val::uint(ctx.threads_per_simdgroup),
            "air.vertex_id" => Val::uint(ctx.vertex_id),
            "air.instance_id" => Val::uint(ctx.instance_id),
            "air.vertex_input" => {
                let loc = item.ints().get(1).copied().unwrap_or(0) as u32;
                fit_attribute(m, ty, ctx.attributes.get(&loc).ok_or_else(|| ExecError(format!("no value for vertex attribute {loc}")))?)
            }
            "air.position" if entry.stage == Stage::Fragment => Val::float4(ctx.frag_coord),
            "air.primitive_id" => Val::uint(ctx.primitive_id),
            "air.point_coord" => Val::Vec(vec![Val::Float(ctx.point_coord[0]), Val::Float(ctx.point_coord[1])]),
            "air.front_facing" => Val::Int { bits: 1, v: ctx.front_facing as u64 },
            "air.fragment_input" => {
                let v = ctx.varyings.get(varying).cloned().ok_or_else(|| ExecError(format!("no value for fragment input {varying}")))?;
                varying += 1;
                v
            }
            k => return bail(format!("shader input '{k}' is not supported by the CPU backend yet")),
        };
        args[idx] = Some(v);
    }
    args.into_iter()
        .enumerate()
        .map(|(i, a)| a.ok_or_else(|| ExecError(format!("argument {i} has no description"))))
        .collect()
}

// ---------------------------------------------------------------- executor

pub struct Exec<'a> {
    const_depth: u32,
    m: &'a Module,
    f: &'a Function,
    /// evaluated constants, indexed by value id
    consts: Vec<Option<Val>>,
    // state of the thread that is running now (see `swap_state`)
    vals: Vec<Option<Val>>,
    locals: Vec<Vec<u8>>,
    bb: usize,
    ip: usize,
    prev: Option<usize>,
    steps: u64,
    /// threadgroup variables of the module (address space 3): value id -> region number
    group_globals: HashMap<ValueId, u32>,
    group_global_sizes: Vec<usize>,
    /// the running thread called `discard_fragment`
    discarded: bool,
}

enum Flow {
    Next,
}

/// Where a thread stands: everything needed to pause and resume it.
pub struct ThreadState {
    vals: Vec<Option<Val>>,
    locals: Vec<Vec<u8>>,
    bb: usize,
    ip: usize,
    prev: Option<usize>,
    steps: u64,
    discarded: bool,
}

/// Why a thread stopped running.
#[derive(Debug, Clone)]
pub enum Event {
    /// the function returned
    Done(Option<Val>),
    /// the thread reached a threadgroup barrier and waits for the others
    Barrier,
    /// the thread reached a SIMD-group function and waits for the other lanes
    Simd { name: String, args: Vec<Val>, result: Option<ValueId> },
    /// the fragment needs derivatives and waits for the rest of its 2x2 quad
    Quad { name: String, args: Vec<Val>, result: Option<ValueId> },
}

/// SIMD-group operations the CPU backend knows (the part of the name after `air.simd_` and before the type).
const SIMD_OPS: &[(&str, usize)] = &[
    ("sum", 1),
    ("min", 1),
    ("max", 1),
    ("prefix_inclusive_sum", 1),
    ("prefix_exclusive_sum", 1),
    ("broadcast_first", 1),
    ("broadcast", 2),
    ("shuffle", 2),
    ("shuffle_down", 2),
    ("shuffle_up", 2),
    ("all", 1),
    ("any", 1),
    ("ballot", 1),
];

fn simd_op(name: &str) -> Option<&str> {
    name.strip_prefix("air.simd_").or_else(|| name.strip_prefix("air.quad_"))?.split('.').next()
}

/// Bytes of static threadgroup memory (variables in address space 3) the module declares.
pub fn static_threadgroup_bytes(m: &Module) -> usize {
    m.values
        .iter()
        .filter_map(|v| match (&v.kind, m.ty(v.ty)) {
            (ValueKind::GlobalVar(_), Type::Ptr { elem, addrspace: 3 }) => layout::size_of(m, *elem).map(|s| s as usize),
            _ => None,
        })
        .sum()
}

impl<'a> Exec<'a> {
    pub fn new(m: &'a Module, function: usize) -> Res<Self> {
        let f = &m.functions[function];
        if f.is_decl || f.blocks.is_empty() {
            return bail("function has no body");
        }
        let mut group_globals = HashMap::new();
        let mut group_global_sizes = Vec::new();
        for (i, v) in m.values.iter().enumerate() {
            if let (ValueKind::GlobalVar(_), Type::Ptr { elem, addrspace: 3 }) = (&v.kind, m.ty(v.ty)) {
                let size = layout::size_of(m, *elem).ok_or_else(|| ExecError("cannot lay out a threadgroup variable".into()))?;
                group_globals.insert(i as ValueId, group_global_sizes.len() as u32);
                group_global_sizes.push(size as usize);
            }
        }
        Ok(Exec {
            const_depth: 0,
            m,
            f,
            consts: vec![None; m.values.len() + f.values.len()],
            vals: vec![None; f.values.len()],
            locals: Vec::new(),
            bb: 0,
            ip: 0,
            prev: None,
            steps: 0,
            group_globals,
            group_global_sizes,
            discarded: false,
        })
    }

    /// A new thread, ready to start with these arguments.
    pub fn new_state(&self, args: Vec<Val>) -> ThreadState {
        let mut st = ThreadState { vals: Vec::new(), locals: Vec::new(), bb: 0, ip: 0, prev: None, steps: 0, discarded: false };
        self.reset_state(&mut st, args);
        st
    }

    /// Make `st` a new thread again, keeping its memory.
    fn reset_state(&self, st: &mut ThreadState, args: Vec<Val>) {
        st.vals.clear();
        st.vals.resize(self.f.values.len(), None);
        for (slot, a) in st.vals.iter_mut().zip(args) {
            *slot = Some(a);
        }
        st.locals.clear();
        st.bb = 0;
        st.ip = 0;
        st.prev = None;
        st.steps = 0;
        st.discarded = false;
    }

    /// Exchange the running thread's state with `st`. Calling it twice puts everything back.
    pub fn swap_state(&mut self, st: &mut ThreadState) {
        std::mem::swap(&mut self.vals, &mut st.vals);
        std::mem::swap(&mut self.locals, &mut st.locals);
        std::mem::swap(&mut self.bb, &mut st.bb);
        std::mem::swap(&mut self.ip, &mut st.ip);
        std::mem::swap(&mut self.prev, &mut st.prev);
        std::mem::swap(&mut self.steps, &mut st.steps);
        std::mem::swap(&mut self.discarded, &mut st.discarded);
    }

    /// Give a paused thread the result of the SIMD function it waited for.
    pub fn deliver(&self, st: &mut ThreadState, id: ValueId, v: Val) {
        let g = self.g();
        if id >= g {
            if let Some(slot) = st.vals.get_mut((id - g) as usize) {
                *slot = Some(v);
            }
        }
    }

    fn callee_name(&self, callee: ValueId) -> Option<&'a str> {
        let (m, f) = (self.m, self.f);
        match m.value(f, callee).map(|v| &v.kind) {
            Some(ValueKind::Function(fi)) => Some(m.functions[*fi].name.as_str()),
            _ => None,
        }
    }

    fn g(&self) -> u32 {
        self.m.values.len() as u32
    }

    // ------------------------------------------------ constants and values

    fn zero(&self, ty: TypeId) -> Res<Val> {
        Ok(match self.m.ty(ty) {
            Type::Int(w) => Val::Int { bits: *w, v: 0 },
            Type::Half => Val::Half(0.0),
            Type::Float => Val::Float(0.0),
            Type::Double => Val::Double(0.0),
            Type::Vector { n, elem } => Val::Vec(vec![self.zero(*elem)?; *n as usize]),
            Type::Array { n, elem } => {
                if *n > 1 << 20 {
                    return bail("constant array is too large");
                }
                Val::Agg(vec![self.zero(*elem)?; *n as usize])
            }
            Type::Struct { elems, .. } => Val::Agg(elems.iter().map(|e| self.zero(*e)).collect::<Res<Vec<_>>>()?),
            Type::Ptr { .. } => Val::Ptr(Ptr { space: Space::Local, id: u32::MAX, off: 0 }),
            other => return bail(format!("no value of type {other:?}")),
        })
    }

    fn scalar_from_raw(&self, ty: TypeId, raw: u64) -> Res<Val> {
        Ok(match self.m.ty(ty) {
            Type::Int(w) => Val::Int { bits: *w, v: raw & mask(*w) },
            Type::Half => Val::Half(f16_bits_to_f32(raw as u16)),
            Type::Float => Val::Float(f32::from_bits(raw as u32)),
            Type::Double => Val::Double(f64::from_bits(raw)),
            other => return bail(format!("not a scalar constant type: {other:?}")),
        })
    }

    fn eval_const(&mut self, id: ValueId) -> Res<Val> {
        // a damaged shader can have a constant that contains itself
        if self.const_depth > 64 {
            return bail("constants are nested too deeply (or contain themselves)");
        }
        self.const_depth += 1;
        let r = self.eval_const_inner(id);
        self.const_depth -= 1;
        r
    }

    fn eval_const_inner(&mut self, id: ValueId) -> Res<Val> {
        if let Some(Some(v)) = self.consts.get(id as usize) {
            return Ok(v.clone());
        }
        let (m, f) = (self.m, self.f);
        let value = m.value(f, id).ok_or_else(|| ExecError(format!("unknown value {id}")))?;
        let ty = value.ty;
        if let ValueKind::GlobalVar(name) = &value.kind {
            if name.starts_with("__air_sampler_state") {
                return Ok(Val::Ptr(Ptr { space: Space::Sampler, id, off: 0 }));
            }
            return match self.group_globals.get(&id) {
                Some(&r) => Ok(Val::Ptr(Ptr { space: Space::Threadgroup, id: r, off: 0 })),
                None => bail("global variables outside threadgroup memory are not supported yet"),
            };
        }
        let ValueKind::Const(c) = &value.kind else {
            return bail(format!("value {id} is used before it is computed"));
        };
        let v = match c {
            Const::Null | Const::Undef | Const::Poison => self.zero(ty)?,
            Const::Int(i) => self.scalar_from_raw(ty, *i as u64)?,
            Const::Float(bits) => self.scalar_from_raw(ty, *bits)?,
            Const::Aggregate(items) => {
                let mut out = Vec::with_capacity(items.len());
                for &it in items {
                    out.push(self.eval_const(it)?);
                }
                if matches!(m.ty(ty), Type::Vector { .. }) { Val::Vec(out) } else { Val::Agg(out) }
            }
            Const::Data(raw) => {
                let elem = match m.ty(ty) {
                    Type::Vector { elem, .. } | Type::Array { elem, .. } => *elem,
                    _ => return bail("constant data of a non-vector, non-array type"),
                };
                let mut out = Vec::with_capacity(raw.len());
                for &r in raw {
                    out.push(self.scalar_from_raw(elem, r)?);
                }
                if matches!(m.ty(ty), Type::Vector { .. }) { Val::Vec(out) } else { Val::Agg(out) }
            }
            Const::Gep { src_ty, ops } => {
                let Some(((_, base), rest)) = ops.split_first() else { return bail("empty constant address expression") };
                let Val::Ptr(p) = self.eval_const(*base)? else { return bail("a constant address expression does not start from a pointer") };
                let mut idx = Vec::new();
                for (_, i) in rest {
                    match self.eval_const(*i)? {
                        Val::Int { bits, v } => idx.push(sext(v, bits)),
                        _ => return bail("constant address index is not an integer"),
                    }
                }
                Val::Ptr(self.gep_walk(p, *src_ty, &idx)?)
            }
            Const::Cast(inner) => match self.eval_const(*inner)? {
                p @ Val::Ptr(_) => p,
                _ => return bail("only constant casts of addresses are supported"),
            },
            Const::Other(code) => return bail(format!("unsupported constant expression (record {code})")),
        };
        if let Some(slot) = self.consts.get_mut(id as usize) {
            *slot = Some(v.clone());
        }
        Ok(v)
    }

    fn get(&mut self, id: ValueId) -> Res<Val> {
        let g = self.g();
        if id >= g {
            if let Some(Some(v)) = self.vals.get((id - g) as usize) {
                return Ok(v.clone());
            }
            // function-level constants live in the same table
            if matches!(self.f.values.get((id - g) as usize).map(|v| &v.kind), Some(ValueKind::Const(_))) {
                return self.eval_const(id);
            }
            return bail(format!("value {id} is used before it is computed"));
        }
        self.eval_const(id)
    }

    /// Make sure `at(id)` will work: a constant is evaluated and kept the first time.
    fn ready(&mut self, id: ValueId) -> Res<()> {
        let g = self.g();
        if id >= g && matches!(self.vals.get((id - g) as usize), Some(Some(_))) {
            return Ok(());
        }
        if matches!(self.consts.get(id as usize), Some(Some(_))) {
            return Ok(());
        }
        // a value that was never computed and is not a constant is an error here
        let v = self.get(id)?;
        if let Some(slot) = self.consts.get_mut(id as usize) {
            *slot = Some(v);
        }
        Ok(())
    }

    /// The value of `id` without copying it. Call `ready(id)` first.
    fn at(&self, id: ValueId) -> Res<&Val> {
        let g = self.g();
        if id >= g {
            if let Some(Some(v)) = self.vals.get((id - g) as usize) {
                return Ok(v);
            }
        }
        match self.consts.get(id as usize) {
            Some(Some(v)) => Ok(v),
            _ => bail(format!("value {id} is used before it is computed")),
        }
    }

    fn set(&mut self, id: Option<ValueId>, v: Val) {
        if let Some(id) = id {
            let g = self.g();
            if id >= g {
                if let Some(slot) = self.vals.get_mut((id - g) as usize) {
                    *slot = Some(v);
                }
            }
        }
    }

    fn val_type(&self, id: ValueId) -> Res<TypeId> {
        self.m.type_of(Some(self.f), id).ok_or_else(|| ExecError("operand has no type".into()))
    }

    // ------------------------------------------------------ memory access

    fn needed(&self, ty: TypeId) -> Res<usize> {
        let m = self.m;
        Ok(match m.ty(ty) {
            Type::Vector { n, elem } => (*n as usize) * scalar_bytes(m, *elem)?,
            Type::Array { n, elem } => {
                if *n == 0 {
                    0
                } else {
                    let stride = layout::size_of(m, *elem).ok_or_else(|| ExecError("cannot lay out array".into()))? as usize;
                    (*n as usize - 1) * stride + self.needed(*elem)?
                }
            }
            Type::Struct { elems, packed, .. } => {
                let offs = layout::struct_offsets(m, elems, *packed).ok_or_else(|| ExecError("cannot lay out struct".into()))?;
                match (elems.last(), offs.last()) {
                    (Some(e), Some(o)) => *o as usize + self.needed(*e)?,
                    _ => 0,
                }
            }
            Type::Ptr { .. } => return bail("pointers cannot be stored in memory yet"),
            _ => scalar_bytes(m, ty)?,
        })
    }

    fn encode(&self, v: &Val, ty: TypeId, out: &mut [u8]) -> Res<()> {
        let m = self.m;
        match (m.ty(ty), v) {
            (Type::Int(w), Val::Int { v, .. }) => {
                let n = ((*w as usize) + 7) / 8;
                out[..n].copy_from_slice(&v.to_le_bytes()[..n]);
            }
            (Type::Half, Val::Half(x)) | (Type::Half, Val::Float(x)) => out[..2].copy_from_slice(&f32_to_f16_bits(*x).to_le_bytes()),
            (Type::Float, Val::Float(x)) | (Type::Float, Val::Half(x)) => out[..4].copy_from_slice(&x.to_le_bytes()),
            (Type::Double, Val::Double(x)) => out[..8].copy_from_slice(&x.to_le_bytes()),
            (Type::Vector { elem, .. }, Val::Vec(items)) => {
                let s = scalar_bytes(m, *elem)?;
                for (i, it) in items.iter().enumerate() {
                    self.encode(it, *elem, &mut out[i * s..])?;
                }
            }
            (Type::Array { elem, .. }, Val::Agg(items)) => {
                let stride = layout::size_of(m, *elem).ok_or_else(|| ExecError("cannot lay out array".into()))? as usize;
                for (i, it) in items.iter().enumerate() {
                    self.encode(it, *elem, &mut out[i * stride..])?;
                }
            }
            (Type::Struct { elems, packed, .. }, Val::Agg(items)) => {
                let offs = layout::struct_offsets(m, elems, *packed).ok_or_else(|| ExecError("cannot lay out struct".into()))?;
                for (i, it) in items.iter().enumerate() {
                    self.encode(it, elems[i], &mut out[offs[i] as usize..])?;
                }
            }
            (t, v) => return bail(format!("cannot store {v:?} as {t:?}")),
        }
        Ok(())
    }

    fn decode(&self, b: &[u8], ty: TypeId) -> Res<Val> {
        let m = self.m;
        Ok(match m.ty(ty) {
            Type::Int(w) => {
                let n = ((*w as usize) + 7) / 8;
                let mut a = [0u8; 8];
                a[..n].copy_from_slice(&b[..n]);
                Val::Int { bits: *w, v: u64::from_le_bytes(a) & mask(*w) }
            }
            Type::Half => Val::Half(f16_bits_to_f32(u16::from_le_bytes([b[0], b[1]]))),
            Type::Float => Val::Float(f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
            Type::Double => Val::Double(f64::from_le_bytes(b[..8].try_into().unwrap())),
            Type::Vector { n, elem } => {
                let s = scalar_bytes(m, *elem)?;
                let mut out = Vec::new();
                for i in 0..*n as usize {
                    out.push(self.decode(&b[i * s..], *elem)?);
                }
                Val::Vec(out)
            }
            Type::Array { n, elem } => {
                let stride = layout::size_of(m, *elem).ok_or_else(|| ExecError("cannot lay out array".into()))? as usize;
                let mut out = Vec::new();
                for i in 0..*n as usize {
                    out.push(self.decode(&b[i * stride..], *elem)?);
                }
                Val::Agg(out)
            }
            Type::Struct { elems, packed, .. } => {
                let offs = layout::struct_offsets(m, elems, *packed).ok_or_else(|| ExecError("cannot lay out struct".into()))?;
                let mut out = Vec::new();
                for (i, e) in elems.iter().enumerate() {
                    out.push(self.decode(&b[offs[i] as usize..], *e)?);
                }
                Val::Agg(out)
            }
            other => return bail(format!("cannot load a value of type {other:?}")),
        })
    }

    fn mem_slice<'b>(&'b self, bufs: &'b BufferSpace, p: Ptr, n: usize) -> Res<&'b [u8]> {
        match p.space {
            Space::Texture | Space::Sampler => return bail("a texture or sampler cannot be accessed as memory"),
            Space::Buffer => {
                let (idx, a, b) = bufs.range(p.id, p.off, n)?;
                Ok(&bufs.data[idx][a..b])
            }
            Space::Local => {
                let mem = self.locals.get(p.id as usize).ok_or_else(|| ExecError("use of a null or invalid pointer".into()))?;
                if p.off < 0 || p.off as usize + n > mem.len() {
                    return bail("local memory access out of range");
                }
                Ok(&mem[p.off as usize..p.off as usize + n])
            }
            Space::Threadgroup => {
                let mem = bufs.group.regions.get(p.id as usize).ok_or_else(|| ExecError("use of threadgroup memory outside a compute dispatch".into()))?;
                if p.off < 0 || p.off as usize + n > mem.len() {
                    return bail("threadgroup memory access out of range");
                }
                Ok(&mem[p.off as usize..p.off as usize + n])
            }
        }
    }

    fn mem_write(&mut self, bufs: &mut BufferSpace, p: Ptr, data: &[u8]) -> Res<()> {
        match p.space {
            Space::Texture | Space::Sampler => return bail("a texture or sampler cannot be accessed as memory"),
            Space::Buffer => {
                if self.discarded {
                    return Ok(());
                }
                let (idx, a, b) = bufs.range(p.id, p.off, data.len())?;
                bufs.data[idx][a..b].copy_from_slice(data);
            }
            Space::Local => {
                let mem = self.locals.get_mut(p.id as usize).ok_or_else(|| ExecError("use of a null or invalid pointer".into()))?;
                if p.off < 0 || p.off as usize + data.len() > mem.len() {
                    return bail("local memory access out of range");
                }
                mem[p.off as usize..p.off as usize + data.len()].copy_from_slice(data);
            }
            Space::Threadgroup => {
                let mem = bufs.group.regions.get_mut(p.id as usize).ok_or_else(|| ExecError("use of threadgroup memory outside a compute dispatch".into()))?;
                if p.off < 0 || p.off as usize + data.len() > mem.len() {
                    return bail("threadgroup memory access out of range");
                }
                mem[p.off as usize..p.off as usize + data.len()].copy_from_slice(data);
            }
        }
        Ok(())
    }

    fn load(&self, bufs: &BufferSpace, p: Ptr, ty: TypeId) -> Res<Val> {
        let n = self.needed(ty)?;
        self.decode(self.mem_slice(bufs, p, n)?, ty)
    }

    fn store(&mut self, bufs: &mut BufferSpace, p: Ptr, ty: TypeId, v: &Val) -> Res<()> {
        let n = self.needed(ty)?;
        // up to 64 bytes (a float4x4) fit on the stack
        let mut small = [0u8; 64];
        let mut large = Vec::new();
        let tmp: &mut [u8] = if n <= small.len() {
            &mut small[..n]
        } else {
            large.resize(n, 0);
            &mut large
        };
        self.encode(v, ty, tmp)?;
        self.mem_write(bufs, p, tmp)
    }

    /// Move a pointer to `elem` by `getelementptr` indices.
    fn gep_walk(&self, mut p: Ptr, elem: TypeId, indices: &[i64]) -> Res<Ptr> {
        let m = self.m;
        let mut cur = elem;
        for (n, &k) in indices.iter().enumerate() {
            if n == 0 {
                let s = layout::size_of(m, cur).ok_or_else(|| ExecError("cannot lay out type".into()))? as i64;
                p.off = p.off.wrapping_add(k.wrapping_mul(s));
                continue;
            }
            match m.ty(cur).clone() {
                Type::Struct { elems, packed, .. } => {
                    let offs = layout::struct_offsets(m, &elems, packed).ok_or_else(|| ExecError("cannot lay out struct".into()))?;
                    let k = k as usize;
                    if k >= elems.len() {
                        return bail("struct index out of range");
                    }
                    p.off = p.off.wrapping_add(offs[k] as i64);
                    cur = elems[k];
                }
                Type::Array { elem, .. } => {
                    let s = layout::size_of(m, elem).ok_or_else(|| ExecError("cannot lay out type".into()))? as i64;
                    p.off = p.off.wrapping_add(k.wrapping_mul(s));
                    cur = elem;
                }
                Type::Vector { elem, .. } => {
                    p.off = p.off.wrapping_add(k.wrapping_mul(scalar_bytes(m, elem)? as i64));
                    cur = elem;
                }
                _ => return bail("address index into a non-aggregate type"),
            }
        }
        Ok(p)
    }

    fn ptr_of(&mut self, id: ValueId) -> Res<Ptr> {
        self.ready(id)?;
        match self.at(id)? {
            Val::Ptr(p) => Ok(*p),
            other => bail(format!("expected a pointer, found {other:?}")),
        }
    }

    // --------------------------------------------------------------- run

    /// Run the function for one invocation. Returns its return value.
    /// A function that needs other threads (barriers, SIMD functions) cannot
    /// be run this way: it must be part of a compute dispatch.
    pub fn run(&mut self, bufs: &mut BufferSpace, args: Vec<Val>) -> Res<Option<Val>> {
        let mut st = self.new_state(args);
        self.swap_state(&mut st);
        let r = self.advance(bufs);
        self.swap_state(&mut st);
        match r? {
            Event::Done(_) if st.discarded => Ok(None),
            Event::Done(v) => Ok(v),
            Event::Quad { .. } => bail("this fragment function needs derivatives; run it with run_quad"),
            Event::Barrier | Event::Simd { .. } => {
                bail("this function waits for other threads (barrier or SIMD function); run it as part of a compute dispatch")
            }
        }
    }

    /// Run the current thread until it returns or has to wait for other threads.
    pub fn advance(&mut self, bufs: &mut BufferSpace) -> Res<Event> {
        let f = self.f;
        'blocks: loop {
            let block = f.blocks.get(self.bb).ok_or_else(|| ExecError("jump to a missing block".into()))?;
            if self.ip == 0 {
                // phi nodes read their inputs all at once
                let mut idx = 0;
                let mut phis = Vec::new();
                while let Some(inst) = block.get(idx) {
                    let Op::Phi(incoming) = &inst.op else { break };
                    let p = self.prev.ok_or_else(|| ExecError("phi node in the first block".into()))?;
                    let src = incoming
                        .iter()
                        .find(|(_, b)| *b as usize == p)
                        .ok_or_else(|| ExecError("phi node has no value for the previous block".into()))?
                        .0;
                    phis.push((inst.result, self.get(src)?));
                    idx += 1;
                }
                for (r, v) in phis {
                    self.set(r, v);
                }
                self.ip = idx;
            }
            while let Some(inst) = block.get(self.ip) {
                self.steps += 1;
                if self.steps > MAX_STEPS {
                    return bail("the shader ran too long (endless loop?)");
                }
                match &inst.op {
                    Op::Ret(v) => {
                        let value = match v {
                            Some(v) => Some(self.get(*v)?),
                            None => None,
                        };
                        return Ok(Event::Done(value));
                    }
                    Op::Br(t) => {
                        self.prev = Some(self.bb);
                        self.bb = *t as usize;
                        self.ip = 0;
                        continue 'blocks;
                    }
                    Op::CondBr { cond, t, f: fb } => {
                        self.ready(*cond)?;
                        let c = self.at(*cond)?.as_u64().ok_or_else(|| ExecError("branch condition is not a boolean".into()))?;
                        self.prev = Some(self.bb);
                        self.bb = if c & 1 != 0 { *t as usize } else { *fb as usize };
                        self.ip = 0;
                        continue 'blocks;
                    }
                    Op::Unreachable => return bail("the shader reached an 'unreachable' instruction"),
                    Op::Call { callee, args } => {
                        if let Some(name) = self.callee_name(*callee) {
                            if name.starts_with("air.wg.barrier") {
                                self.ip += 1;
                                return Ok(Event::Barrier);
                            }
                            let implicit_lod = match name {
                                "air.sample_texture_2d.v4f32" => args.get(5),
                                "air.sample_texture_2d_array.v4f32" => args.get(6),
                                "air.sample_compare_depth_2d.f32" => args.get(7),
                                "air.sample_texture_cube.v4f32" => args.get(3),
                                _ => None,
                            };
                            let implicit = match implicit_lod {
                                Some(&flag) => self.get(flag)?.as_u64() == Some(0),
                                None => false,
                            };
                            if implicit || name.starts_with("air.dfd") {
                                let mut vals = Vec::new();
                                for a in args {
                                    vals.push(self.get(*a)?);
                                }
                                self.ip += 1;
                                return Ok(Event::Quad { name: name.to_string(), args: vals, result: inst.result });
                            }
                            if name.starts_with("air.simd_") || name.starts_with("air.quad_") {
                                let wanted = simd_op(name).and_then(|op| SIMD_OPS.iter().find(|(n, _)| *n == op)).map(|(_, c)| *c);
                                if wanted != Some(args.len()) {
                                    return bail(format!("SIMD function '{name}' is not implemented yet"));
                                }
                                let mut vals = Vec::new();
                                for a in args {
                                    vals.push(self.get(*a)?);
                                }
                                self.ip += 1;
                                return Ok(Event::Simd { name: name.to_string(), args: vals, result: inst.result });
                            }
                        }
                        let Flow::Next = self.exec(inst, bufs)?;
                    }
                    _ => {
                        let Flow::Next = self.exec(inst, bufs)?;
                    }
                }
                self.ip += 1;
            }
            return bail("a block does not end with a jump or return");
        }
    }

    fn exec(&mut self, inst: &Inst, bufs: &mut BufferSpace) -> Res<Flow> {
        let m = self.m;
        let res = inst.result;
        match &inst.op {
            Op::Binop { op, a, b } => {
                self.ready(*a)?;
                self.ready(*b)?;
                let v = bin_val(*op, self.at(*a)?, self.at(*b)?)?;
                self.set(res, v);
            }
            Op::FNeg(a) => {
                self.ready(*a)?;
                let v = map_float(self.at(*a)?, &|f| -f)?;
                self.set(res, v);
            }
            Op::Cast { op, a } => {
                self.ready(*a)?;
                let v = if *op == CastOp::Bitcast && !matches!(self.at(*a)?, Val::Ptr(_)) {
                    let src_ty = self.val_type(*a)?;
                    let n = self.needed(src_ty)?;
                    let mut tmp = vec![0u8; n.max(self.needed(inst.ty)?)];
                    self.encode(self.at(*a)?, src_ty, &mut tmp)?;
                    self.decode(&tmp, inst.ty)?
                } else {
                    cast_val(m, *op, self.at(*a)?, inst.ty)?
                };
                self.set(res, v);
            }
            Op::Alloca { elem } => {
                let size = layout::size_of(m, *elem).ok_or_else(|| ExecError("cannot lay out local variable".into()))? as usize;
                self.locals.push(vec![0u8; size.max(1)]);
                let p = Ptr { space: Space::Local, id: (self.locals.len() - 1) as u32, off: 0 };
                self.set(res, Val::Ptr(p));
            }
            Op::Gep { base, indices } => {
                let p = self.ptr_of(*base)?;
                let bty = self.val_type(*base)?;
                let elem = match m.ty(bty) {
                    Type::Ptr { elem, .. } => *elem,
                    _ => return bail("address calculation on a non-pointer"),
                };
                let mut idx = Vec::with_capacity(indices.len());
                for ix in indices {
                    self.ready(*ix)?;
                    match *self.at(*ix)? {
                        Val::Int { bits, v } => idx.push(sext(v, bits)),
                        _ => return bail("address index is not an integer"),
                    }
                }
                let p = self.gep_walk(p, elem, &idx)?;
                self.set(res, Val::Ptr(p));
            }
            Op::Load { ptr } => {
                let p = self.ptr_of(*ptr)?;
                let v = self.load(bufs, p, inst.ty)?;
                self.set(res, v);
            }
            Op::Store { ptr, val } => {
                let p = self.ptr_of(*ptr)?;
                let ty = self.val_type(*val)?;
                let v = self.get(*val)?;
                self.store(bufs, p, ty, &v)?;
            }
            Op::Cmp { pred, a, b, float } => {
                self.ready(*a)?;
                self.ready(*b)?;
                let v = cmp_val(*pred, *float, self.at(*a)?, self.at(*b)?)?;
                self.set(res, v);
            }
            Op::Select { cond, a, b } => {
                let c = self.get(*cond)?;
                let (x, y) = (self.get(*a)?, self.get(*b)?);
                let v = match c {
                    Val::Vec(cs) => {
                        let (xs, ys) = (x.components().unwrap_or(&[]), y.components().unwrap_or(&[]));
                        if xs.len() != cs.len() || ys.len() != cs.len() {
                            return bail("select on vectors of different sizes");
                        }
                        Val::Vec(cs.iter().enumerate().map(|(i, c)| if c.as_u64().unwrap_or(0) & 1 != 0 { xs[i].clone() } else { ys[i].clone() }).collect())
                    }
                    c => {
                        if c.as_u64().unwrap_or(0) & 1 != 0 { x } else { y }
                    }
                };
                self.set(res, v);
            }
            Op::ExtractElt { vec, idx } => {
                self.ready(*vec)?;
                self.ready(*idx)?;
                let i = self.at(*idx)?.as_u64().ok_or_else(|| ExecError("vector index is not an integer".into()))? as usize;
                let items = self.at(*vec)?.components().ok_or_else(|| ExecError("extractelement on a non-vector".into()))?;
                let e = items.get(i).ok_or_else(|| ExecError("vector index out of range".into()))?.clone();
                self.set(res, e);
            }
            Op::InsertElt { vec, elt, idx } => {
                let mut v = self.get(*vec)?;
                let e = self.get(*elt)?;
                let i = self.get(*idx)?.as_u64().ok_or_else(|| ExecError("vector index is not an integer".into()))? as usize;
                match &mut v {
                    Val::Vec(items) if i < items.len() => items[i] = e,
                    _ => return bail("insertelement out of range"),
                }
                self.set(res, v);
            }
            Op::Shuffle { a, b, mask } => {
                let (x, y, mk) = (self.get(*a)?, self.get(*b)?, self.get(*mask)?);
                let (xs, ys) = (x.components().unwrap_or(&[]), y.components().unwrap_or(&[]));
                let mut out = Vec::new();
                for lane in mk.components().ok_or_else(|| ExecError("shuffle mask is not a vector".into()))? {
                    let i = lane.as_u64().unwrap_or(0) as usize;
                    let e = if i < xs.len() { xs.get(i) } else { ys.get(i - xs.len()) };
                    out.push(e.ok_or_else(|| ExecError("shuffle index out of range".into()))?.clone());
                }
                self.set(res, Val::Vec(out));
            }
            Op::ExtractVal { agg, idx } => {
                self.ready(*agg)?;
                let mut v = self.at(*agg)?;
                for &k in idx {
                    v = v.components().and_then(|c| c.get(k as usize)).ok_or_else(|| ExecError("extractvalue out of range".into()))?;
                }
                let v = v.clone();
                self.set(res, v);
            }
            Op::InsertVal { agg, val, idx } => {
                let mut whole = self.get(*agg)?;
                let new = self.get(*val)?;
                insert_path(&mut whole, idx, new)?;
                self.set(res, whole);
            }
            Op::Call { callee, args } => {
                let Some(name) = self.callee_name(*callee) else {
                    return bail("calls through function pointers are not supported");
                };
                let mut vals = Vec::new();
                for a in args {
                    vals.push(self.get(*a)?);
                }
                if let Some(v) = self.call(bufs, name, vals, inst.ty, args)? {
                    self.set(res, v);
                }
            }
            Op::Ret(_) | Op::Br(_) | Op::CondBr { .. } | Op::Phi(_) | Op::Unreachable => {}
        }
        Ok(Flow::Next)
    }

    fn call(&mut self, bufs: &mut BufferSpace, name: &str, a: Vec<Val>, ret_ty: TypeId, arg_ids: &[ValueId]) -> Res<Option<Val>> {
        if name.starts_with("llvm.lifetime.") || name.starts_with("llvm.assume") || name.starts_with("llvm.dbg.") {
            return Ok(None);
        }
        if (name.starts_with("llvm.memcpy") || name.starts_with("llvm.memmove") || name.starts_with("llvm.memset")) && a.len() < 3 {
            return bail("memory function called with too few arguments");
        }
        if name.starts_with("llvm.memcpy") || name.starts_with("llvm.memmove") {
            let (Val::Ptr(dst), Val::Ptr(src)) = (&a[0], &a[1]) else { return bail("memcpy needs pointers") };
            let n = a[2].as_u64().ok_or_else(|| ExecError("memcpy length".into()))? as usize;
            let data = self.mem_slice(bufs, *src, n)?.to_vec();
            self.mem_write(bufs, *dst, &data)?;
            return Ok(None);
        }
        if name.starts_with("llvm.memset") {
            let Val::Ptr(dst) = &a[0] else { return bail("memset needs a pointer") };
            let byte = a[1].as_u64().unwrap_or(0) as u8;
            let n = a[2].as_u64().ok_or_else(|| ExecError("memset length".into()))? as usize;
            self.mem_write(bufs, *dst, &vec![byte; n])?;
            return Ok(None);
        }
        if name.contains("barrier") {
            return bail("a barrier can only run as part of a compute dispatch");
        }
        if name == "air.discard_fragment" {
            self.discarded = true;
            return Ok(None);
        }
        if let Some(rest) = name.strip_prefix("air.atomic.") {
            if self.discarded {
                return bail("atomics after discard_fragment are not supported yet");
            }
            return self.atomic_call(bufs, rest, &a);
        }
        let _ = arg_ids;
        if name.starts_with("air.sample_") {
            return self.sample_call(bufs, name, &a, None).map(Some);
        }
        if name.starts_with("air.gather_") {
            return self.gather_call(bufs, name, &a).map(Some);
        }
        if name.contains("_texture_") || name == "air.get_read_sampler" {
            return self.texture_call(bufs, name, &a);
        }
        if let Some(rest) = name.strip_prefix("air.convert.") {
            return Ok(Some(self.convert_call(rest, &a, ret_ty)?));
        }
        intrinsic(name, &a).map(Some)
    }

    /// `air.sample_texture_2d[_array|_grad].v4f32`. `quad` holds the screen-space
    /// derivatives of the coordinate, for calls that pick the mip level from them.
    fn sample_call(&mut self, bufs: &BufferSpace, name: &str, a: &[Val], quad: Option<([f32; 3], [f32; 3])>) -> Res<Val> {
        let unsupported = || ExecError(format!("texture function '{name}' is not implemented yet"));
        // number of arguments, and the positions of the coordinate, the
        // "has offset" flag and the explicit level flag
        let (argc, coord_at, off_at, level_at) = match name {
            "air.sample_texture_2d.v4f32" => (9, 2, Some(3), Some(5)),
            "air.sample_texture_2d_array.v4f32" => (10, 2, Some(4), Some(6)),
            "air.sample_texture_2d_grad.v4f32" => (9, 2, Some(6), None),
            "air.sample_compare_depth_2d.f32" => (11, 3, Some(5), Some(7)),
            "air.sample_texture_cube.v4f32" => (7, 2, None, Some(3)),
            _ => return Err(unsupported()),
        };
        if a.len() != argc {
            return Err(unsupported());
        }
        let compare = name.starts_with("air.sample_compare_");
        let cube = name.starts_with("air.sample_texture_cube");
        let tex = match &a[0] {
            Val::Ptr(p) if p.space == Space::Texture => {
                let idx = bufs.texture_slots.get(&p.id).ok_or_else(|| ExecError(format!("no texture is bound at index {}", p.id)))?;
                &bufs.textures[*idx]
            }
            _ => return bail(format!("'{name}' needs a texture")),
        };
        let pointer = match &a[1] {
            Val::Ptr(p) if p.space == Space::Sampler => *p,
            _ => return bail(format!("'{name}' needs a sampler")),
        };
        // `off` 1 marks a `[[sampler(n)]]` argument, 0 a sampler declared in the shader
        let sampler = if pointer.off == 1 {
            *bufs.samplers.get(&pointer.id).ok_or_else(|| ExecError(format!("no sampler is bound at index {}", pointer.id)))?
        } else {
            let init = *self.m.global_inits.get(&pointer.id).ok_or_else(|| ExecError("sampler without a value".into()))?;
            let state = self.eval_const(init)?;
            let bits = state.components().and_then(|c| c.first()).and_then(Val::as_u64).ok_or_else(|| ExecError("unreadable sampler value".into()))?;
            SamplerDescriptor::decode(bits)?
        };

        let pair = |v: &Val| -> Res<[f32; 2]> {
            match floats(v)?[..] {
                [x, y] => Ok([x as f32, y as f32]),
                _ => bail("texture coordinates must have two components"),
            }
        };
        let float = |v: &Val| v.as_f32().ok_or_else(|| ExecError("expected a float".into()));
        if compare != (tex.format == TexelFormat::Depth32Float) || tex.format.integer().is_some() {
            return bail(format!("'{name}' does not match the texture's pixel format"));
        }
        let reference = if compare {
            // the third argument is 1 in every sample seen
            if a[2].as_u64() != Some(1) {
                return Err(unsupported());
            }
            Some(float(&a[4])?)
        } else {
            None
        };
        let mut layer = 0;
        let mut quad = quad;
        let uv = if cube {
            if tex.layers != 6 || tex.width != tex.height {
                return bail("a cube map needs six square faces");
            }
            let dir = match floats(&a[coord_at])?[..] {
                [x, y, z] => [x as f32, y as f32, z as f32],
                _ => return bail("a cube map direction must have three components"),
            };
            let (dx, dy) = quad.unwrap_or_default();
            let (face, uv, dx, dy) = cube_face(dir, dx, dy);
            layer = face;
            quad = quad.map(|_| ([dx[0], dx[1], 0.0], [dy[0], dy[1], 0.0]));
            uv
        } else {
            pair(&a[coord_at])?
        };
        let mut off = [0i64; 2];
        if let Some(at) = off_at {
            if a[at].as_u64() == Some(1) {
                match a[at + 1].components() {
                    Some([x, y]) => {
                        let int = |v: &Val| v.as_u64().map(|v| i64::from(v as u32 as i32)).ok_or_else(|| ExecError("offset must be an integer".into()));
                        off = [int(x)?, int(y)?];
                    }
                    _ => return bail("offset must have two components"),
                }
            }
        }
        if argc == 10 {
            let l = a[3].as_u64().ok_or_else(|| ExecError("array layer must be an integer".into()))?;
            layer = l.min(u64::from(tex.layers - 1)) as u32;
        }
        // log2 of the longer side of the pixel's footprint, in texels
        let from_gradients = |dx: [f32; 2], dy: [f32; 2]| {
            let (w, h) = (tex.width as f32, tex.height as f32);
            (dx[0] * w).hypot(dx[1] * h).max((dy[0] * w).hypot(dy[1] * h)).log2()
        };
        let lambda = if let Some(at) = level_at {
            // explicit-level flag, level or bias, smallest level
            let value = float(&a[at + 1])?;
            let min = float(&a[at + 2])?;
            if a[at].as_u64() == Some(1) {
                value.max(min)
            } else {
                let (dx, dy) = quad.ok_or_else(|| ExecError("sampling without a level needs derivatives; run the function with run_quad".into()))?;
                (from_gradients([dx[0], dx[1]], [dy[0], dy[1]]) + value).max(min)
            }
        } else {
            from_gradients(pair(&a[3])?, pair(&a[4])?).max(float(&a[5])?)
        };
        let px = tex.sample(&sampler, layer, uv, lambda, off, reference);
        let colour = if compare { Val::float(px[0]) } else { Val::float4(px) };
        Ok(Val::Agg(vec![colour, Val::Int { bits: 8, v: 1 }]))
    }

    /// `gather` and `gather_compare`: one channel of the four texels linear filtering would use,
    /// at mip level 0, in Metal's order: (x0,y1), (x1,y1), (x1,y0), (x0,y0).
    fn gather_call(&mut self, bufs: &BufferSpace, name: &str, a: &[Val]) -> Res<Val> {
        let unsupported = || ExecError(format!("texture function '{name}' is not implemented yet"));
        // (positions of the coordinate and of the "has offset" flag, is it a depth texture)
        let (coord_at, flag_at, depth) = match name {
            "air.gather_texture_2d.v4f32" => (2, 3, false),
            "air.gather_depth_2d.v4f32" => (3, 4, true),
            "air.gather_compare_depth_2d.f32" => (3, 5, true),
            _ => return Err(unsupported()),
        };
        let compare = name.starts_with("air.gather_compare_");
        if a.len() < flag_at + 3 {
            return Err(unsupported());
        }
        let (id, bound) = match &a[1] {
            Val::Ptr(p) if p.space == Space::Sampler => (p.id, p.off == 1),
            _ => return bail(format!("'{name}' needs a sampler")),
        };
        let sampler = if bound {
            *bufs.samplers.get(&id).ok_or_else(|| ExecError(format!("no sampler is bound at index {id}")))?
        } else {
            let init = *self.m.global_inits.get(&id).ok_or_else(|| ExecError("sampler without a value".into()))?;
            let state = self.eval_const(init)?;
            let bits = state.components().and_then(|c| c.first()).and_then(Val::as_u64).ok_or_else(|| ExecError("unreadable sampler value".into()))?;
            SamplerDescriptor::decode(bits)?
        };
        let tex = match &a[0] {
            Val::Ptr(p) if p.space == Space::Texture => {
                let idx = bufs.texture_slots.get(&p.id).ok_or_else(|| ExecError(format!("no texture is bound at index {}", p.id)))?;
                &bufs.textures[*idx]
            }
            _ => return bail(format!("'{name}' needs a texture")),
        };
        if depth != (tex.format == TexelFormat::Depth32Float) || tex.format.integer().is_some() {
            return bail(format!("'{name}' does not match the texture's pixel format"));
        }
        let uv = match floats(&a[coord_at])?[..] {
            [u, v] => [u as f32, v as f32],
            _ => return bail("texture coordinates must have two components"),
        };
        let mut off = [0i64; 2];
        if a[flag_at].as_u64() == Some(1) {
            let Some([x, y]) = a[flag_at + 1].components() else { return bail("offset must have two components") };
            let int = |v: &Val| v.as_u64().map(|v| i64::from(v as u32 as i32)).ok_or_else(|| ExecError("offset must be an integer".into()));
            off = [int(x)?, int(y)?];
        }
        let channel = if depth {
            0
        } else {
            a[flag_at + 2].as_u64().filter(|&c| c < 4).ok_or_else(|| ExecError("gather component must be 0 to 3".into()))? as usize
        };
        let reference = if compare {
            Some(a[coord_at + 1].as_f32().ok_or_else(|| ExecError("expected a float".into()))?)
        } else {
            None
        };
        let (w, h) = (tex.width as f32, tex.height as f32);
        let (x0, y0) = ((uv[0] * w - 0.5).floor(), (uv[1] * h - 0.5).floor());
        let mut out = [0.0f32; 4];
        for (o, (dx, dy)) in out.iter_mut().zip([(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)]) {
            // a nearest lookup at the texel's centre applies the addressing modes
            let centre = [(x0 + dx + 0.5) / w, (y0 + dy + 0.5) / h];
            let px = tex.filter(&sampler, false, 0, 0, centre, off, None);
            *o = match reference {
                Some(r) => f32::from(u8::from(sampler.compare_function.passes(r, px[0]))),
                None => px[channel],
            };
        }
        Ok(Val::Agg(vec![Val::float4(out), Val::Int { bits: 8, v: 1 }]))
    }

    /// Texture reads, writes and size queries (2D, mip level 0, float4 colours).
    fn texture_call(&mut self, bufs: &mut BufferSpace, name: &str, a: &[Val]) -> Res<Option<Val>> {
        // `read()` passes a sampler that the CPU backend has no use for
        if name == "air.get_read_sampler" {
            return Ok(Some(Val::Ptr(Ptr { space: Space::Local, id: u32::MAX, off: 0 })));
        }
        let unsupported = || ExecError(format!("texture function '{name}' is not implemented yet"));
        // number of arguments, and where the mip level is
        let (argc, lod) = match name {
            "air.get_width_texture_2d" | "air.get_height_texture_2d" => (2, 1),
            "air.read_texture_2d.v4f32" => (6, 4),
            "air.write_texture_2d.v4f32" => (5, 3),
            "air.read_texture_2d.u.v4i32" | "air.read_texture_2d.s.v4i32" => (6, 4),
            "air.write_texture_2d.u.v4i32" | "air.write_texture_2d.s.v4i32" => (5, 3),
            _ => return Err(unsupported()),
        };
        if a.len() != argc {
            return Err(unsupported());
        }
        if a[lod].as_u64() != Some(0) {
            return bail("only mip level 0 is supported");
        }
        let slot = match &a[0] {
            Val::Ptr(p) if p.space == Space::Texture => p.id,
            _ => return bail(format!("'{name}' needs a texture")),
        };
        let idx = *bufs.texture_slots.get(&slot).ok_or_else(|| ExecError(format!("no texture is bound at index {slot}")))?;
        let xy = |v: &Val| -> Res<(i64, i64)> {
            match v.components() {
                Some([x, y]) => match (x.as_u64(), y.as_u64()) {
                    (Some(x), Some(y)) => Ok((i64::from(x as u32 as i32), i64::from(y as u32 as i32))),
                    _ => bail("texture coordinates must be integers"),
                },
                _ => bail("texture coordinates must have two components"),
            }
        };
        let tex = &mut bufs.textures[idx];
        // the function and the texture must agree on float, uint or int
        if !name.starts_with("air.get_") {
            let wanted = if name.ends_with(".u.v4i32") {
                Some(false)
            } else if name.ends_with(".s.v4i32") {
                Some(true)
            } else {
                None
            };
            if tex.format.integer().map(|(_, signed)| signed) != wanted {
                return bail(format!("'{name}' does not match the texture's pixel format"));
            }
        }
        Ok(match name {
            "air.get_width_texture_2d" => Some(Val::uint(tex.width)),
            "air.get_height_texture_2d" => Some(Val::uint(tex.height)),
            "air.read_texture_2d.u.v4i32" | "air.read_texture_2d.s.v4i32" => {
                let ((x, y), (dx, dy)) = (xy(&a[2])?, xy(&a[3])?);
                let px = tex.read_int(x + dx, y + dy)?;
                let colour = Val::Vec(px.iter().map(|&v| Val::Int { bits: 32, v: u64::from(v) }).collect());
                Some(Val::Agg(vec![colour, Val::Int { bits: 8, v: 1 }]))
            }
            "air.write_texture_2d.u.v4i32" | "air.write_texture_2d.s.v4i32" => {
                let (x, y) = xy(&a[1])?;
                let mut px = [0u32; 4];
                match a[2].components() {
                    Some(c) if c.len() == 4 => {
                        for (o, v) in px.iter_mut().zip(c) {
                            *o = v.as_u64().ok_or_else(|| ExecError("colour must be int4 or uint4".into()))? as u32;
                        }
                    }
                    _ => return bail("colour must be int4 or uint4"),
                }
                if !self.discarded {
                    tex.write_int(x, y, px)?;
                }
                None
            }
            "air.read_texture_2d.v4f32" => {
                let ((x, y), (dx, dy)) = (xy(&a[2])?, xy(&a[3])?);
                let px = tex.read(x + dx, y + dy)?;
                // the second member is the "residency" flag of sparse textures
                Some(Val::Agg(vec![Val::float4(px), Val::Int { bits: 8, v: 1 }]))
            }
            _ => {
                let (x, y) = xy(&a[1])?;
                let mut px = [0.0f32; 4];
                match a[2].components() {
                    Some(c) if c.len() == 4 => {
                        for (o, v) in px.iter_mut().zip(c) {
                            *o = v.as_f32().ok_or_else(|| ExecError("colour must be float4".into()))?;
                        }
                    }
                    _ => return bail("colour must be float4"),
                }
                if !self.discarded {
                    tex.write(x, y, px)?;
                }
                None
            }
        })
    }

    /// Atomics on an `atomic_float` (device memory only, as in Metal).
    fn float_atomic(&mut self, bufs: &mut BufferSpace, rest: &str, op: &str, a: &[Val]) -> Res<Option<Val>> {
        let Some(Val::Ptr(p)) = a.first() else { return bail("an atomic needs a pointer") };
        let p = *p;
        let value = || a.get(1).and_then(Val::as_f32).ok_or_else(|| ExecError("an atomic needs a float value".into()));
        if op == "store" {
            let v = value()?;
            self.mem_write(bufs, p, &v.to_le_bytes())?;
            return Ok(None);
        }
        let mut raw = [0u8; 4];
        raw.copy_from_slice(self.mem_slice(bufs, p, 4)?);
        let old = f32::from_le_bytes(raw);
        let new = match op {
            "load" => return Ok(Some(Val::Float(old))),
            "add" => old + value()?,
            "sub" => old - value()?,
            "xchg" => value()?,
            _ => return bail(format!("atomic function 'air.atomic.{rest}' is not implemented yet")),
        };
        self.mem_write(bufs, p, &new.to_le_bytes())?;
        Ok(Some(Val::Float(old)))
    }

    /// `air.atomic.<global|local>.<op>[.<s|u>].<type>(pointer, value, ordering, scope, flag)`.
    /// Also `load`, `store` and `cmpxchg.weak`. Operations return the value that
    /// was in memory before. Threads run one at a time here, so every atomic is
    /// trivially atomic.
    fn atomic_call(&mut self, bufs: &mut BufferSpace, rest: &str, a: &[Val]) -> Res<Option<Val>> {
        let parts: Vec<&str> = rest.split('.').collect();
        if parts.len() < 3 || !matches!(parts[0], "global" | "local") {
            return bail(format!("unsupported atomic function 'air.atomic.{rest}'"));
        }
        let op = parts[1];
        if parts[parts.len() - 1] == "f32" {
            return self.float_atomic(bufs, rest, op, a);
        }
        let bits = parts[parts.len() - 1]
            .strip_prefix('i')
            .and_then(|b| b.parse::<u32>().ok())
            .filter(|b| matches!(b, 32 | 64))
            .ok_or_else(|| ExecError(format!("unsupported atomic type in 'air.atomic.{rest}'")))?;
        let n = (bits / 8) as usize;
        let Some(Val::Ptr(p)) = a.first() else { return bail("an atomic needs a pointer") };
        let p = *p;
        let read = |me: &Self, bufs: &BufferSpace, at: Ptr| -> Res<u64> {
            let mut raw = [0u8; 8];
            raw[..n].copy_from_slice(me.mem_slice(bufs, at, n)?);
            Ok(u64::from_le_bytes(raw))
        };
        let int_arg = |i: usize| -> Res<u64> {
            match a.get(i) {
                Some(Val::Int { v, .. }) => Ok(*v),
                _ => bail("an atomic needs an integer value"),
            }
        };
        match op {
            "load" => {
                let v = read(self, bufs, p)?;
                Ok(Some(Val::Int { bits, v }))
            }
            "store" => {
                let v = int_arg(1)? & mask(bits);
                self.mem_write(bufs, p, &v.to_le_bytes()[..n])?;
                Ok(None)
            }
            "cmpxchg" => {
                // (pointer, expected pointer, desired, ...) returns the old value; when the
                // old value is not the expected one it is also stored into `expected`
                if parts[2] != "weak" {
                    return bail(format!("atomic function 'air.atomic.{rest}' is not implemented yet (only the weak form has been seen)"));
                }
                let Some(Val::Ptr(exp_ptr)) = a.get(1) else { return bail("compare-exchange needs a pointer to the expected value") };
                let exp_ptr = *exp_ptr;
                let desired = int_arg(2)? & mask(bits);
                let old = read(self, bufs, p)?;
                let expected = read(self, bufs, exp_ptr)?;
                if old == expected {
                    self.mem_write(bufs, p, &desired.to_le_bytes()[..n])?;
                } else {
                    self.mem_write(bufs, exp_ptr, &old.to_le_bytes()[..n])?;
                }
                Ok(Some(Val::Int { bits, v: old }))
            }
            _ => {
                let signed = parts.len() == 4 && parts[2] == "s";
                let operand = int_arg(1)? & mask(bits);
                let old = read(self, bufs, p)?;
                let new = match op {
                    "add" => old.wrapping_add(operand),
                    "sub" => old.wrapping_sub(operand),
                    "and" => old & operand,
                    "or" => old | operand,
                    "xor" => old ^ operand,
                    "xchg" => operand,
                    "min" => {
                        if signed {
                            if sext(old, bits) <= sext(operand, bits) { old } else { operand }
                        } else {
                            old.min(operand)
                        }
                    }
                    "max" => {
                        if signed {
                            if sext(old, bits) >= sext(operand, bits) { old } else { operand }
                        } else {
                            old.max(operand)
                        }
                    }
                    other => return bail(format!("atomic operation '{other}' is not implemented yet")),
                } & mask(bits);
                self.mem_write(bufs, p, &new.to_le_bytes()[..n])?;
                Ok(Some(Val::Int { bits, v: old }))
            }
        }
    }

    /// `air.convert.<dst kind>.<dst type>.<src kind>.<src type>`; kinds: f, s, u.
    fn convert_call(&self, rest: &str, a: &[Val], ret_ty: TypeId) -> Res<Val> {
        let parts: Vec<&str> = rest.split('.').collect();
        if parts.len() != 4 || a.len() != 1 {
            return bail(format!("unsupported conversion 'air.convert.{rest}'"));
        }
        let (dk, sk) = (parts[0], parts[2]);
        let dest_scalar = match self.m.ty(ret_ty) {
            Type::Vector { elem, .. } => *elem,
            _ => ret_ty,
        };
        let conv = |v: &Val| -> Res<Val> {
            let dst = self.m.ty(dest_scalar).clone();
            Ok(match (dk, sk, &dst) {
                ("f", _, Type::Float | Type::Half | Type::Double) => {
                    let x = match v {
                        Val::Int { bits, v } => if sk == "s" { sext(*v, *bits) as f64 } else { *v as f64 },
                        Val::Float(x) | Val::Half(x) => *x as f64,
                        Val::Double(x) => *x,
                        _ => return bail("bad conversion source"),
                    };
                    mk_float(&dst, x)
                }
                ("s" | "u", _, Type::Int(w)) => {
                    let raw = match v {
                        Val::Float(x) | Val::Half(x) => {
                            if dk == "s" { (*x as i64) as u64 } else { *x as u64 }
                        }
                        Val::Double(x) => {
                            if dk == "s" { (*x as i64) as u64 } else { *x as u64 }
                        }
                        Val::Int { bits, v } => if sk == "s" { sext(*v, *bits) as u64 } else { *v },
                        _ => return bail("bad conversion source"),
                    };
                    Val::Int { bits: *w, v: raw & mask(*w) }
                }
                _ => return bail(format!("unsupported conversion 'air.convert.{rest}'")),
            })
        };
        match &a[0] {
            Val::Vec(items) => Ok(Val::Vec(items.iter().map(conv).collect::<Res<Vec<_>>>()?)),
            v => conv(v),
        }
    }
}

fn scalar_bytes(m: &Module, ty: TypeId) -> Res<usize> {
    layout::scalar_size(m, ty).map(|s| s as usize).ok_or_else(|| ExecError(format!("not a scalar type: {:?}", m.ty(ty))))
}

fn mk_float(like: &Type, x: f64) -> Val {
    match like {
        Type::Double => Val::Double(x),
        Type::Half => Val::Half(round_half(x as f32)),
        _ => Val::Float(x as f32),
    }
}

fn insert_path(whole: &mut Val, idx: &[u32], new: Val) -> Res<()> {
    match idx.split_first() {
        None => {
            *whole = new;
            Ok(())
        }
        Some((k, rest)) => match whole {
            Val::Agg(items) | Val::Vec(items) if (*k as usize) < items.len() => insert_path(&mut items[*k as usize], rest, new),
            _ => bail("insertvalue out of range"),
        },
    }
}

// ------------------------------------------------------------- arithmetic

fn bin_int(op: BinOp, bits: u32, a: u64, b: u64) -> Res<u64> {
    let m = mask(bits);
    let (sa, sb) = (sext(a, bits), sext(b, bits));
    Ok(match op {
        BinOp::Add => a.wrapping_add(b) & m,
        BinOp::Sub => a.wrapping_sub(b) & m,
        BinOp::Mul => a.wrapping_mul(b) & m,
        BinOp::UDiv => {
            if b == 0 { return bail("integer division by zero"); }
            (a / b) & m
        }
        BinOp::SDiv => {
            if b == 0 { return bail("integer division by zero"); }
            (sa.wrapping_div(sb) as u64) & m
        }
        BinOp::URem => {
            if b == 0 { return bail("integer remainder by zero"); }
            (a % b) & m
        }
        BinOp::SRem => {
            if b == 0 { return bail("integer remainder by zero"); }
            (sa.wrapping_rem(sb) as u64) & m
        }
        BinOp::Shl => if b >= bits as u64 { 0 } else { (a << b) & m },
        BinOp::LShr => if b >= bits as u64 { 0 } else { a >> b },
        BinOp::AShr => {
            let s = if b >= bits as u64 { bits as u64 - 1 } else { b };
            ((sa >> s) as u64) & m
        }
        BinOp::And => a & b,
        BinOp::Or => a | b,
        BinOp::Xor => a ^ b,
        _ => return bail("floating-point operation on integers"),
    })
}

fn bin_f64(op: BinOp, a: f64, b: f64) -> Res<f64> {
    Ok(match op {
        BinOp::FAdd => a + b,
        BinOp::FSub => a - b,
        BinOp::FMul => a * b,
        BinOp::FDiv => a / b,
        BinOp::FRem => a % b,
        _ => return bail("integer operation on floating-point values"),
    })
}

fn bin_val(op: BinOp, a: &Val, b: &Val) -> Res<Val> {
    match (a, b) {
        (Val::Vec(x), Val::Vec(y)) if x.len() == y.len() => {
            Ok(Val::Vec(x.iter().zip(y).map(|(p, q)| bin_val(op, p, q)).collect::<Res<Vec<_>>>()?))
        }
        (Val::Int { bits, v: x }, Val::Int { v: y, .. }) => Ok(Val::Int { bits: *bits, v: bin_int(op, *bits, *x, *y)? }),
        (Val::Float(x), Val::Float(y)) => {
            // done in f32 so rounding matches the GPU
            Ok(Val::Float(match op {
                BinOp::FAdd => x + y,
                BinOp::FSub => x - y,
                BinOp::FMul => x * y,
                BinOp::FDiv => x / y,
                BinOp::FRem => x % y,
                _ => return bail("integer operation on floating-point values"),
            }))
        }
        (Val::Half(x), Val::Half(y)) => Ok(Val::Half(round_half(bin_f64(op, *x as f64, *y as f64)? as f32))),
        (Val::Double(x), Val::Double(y)) => Ok(Val::Double(bin_f64(op, *x, *y)?)),
        _ => bail(format!("cannot combine {a:?} and {b:?}")),
    }
}

fn cmp_val(pred: u32, float: bool, a: &Val, b: &Val) -> Res<Val> {
    if let (Val::Vec(x), Val::Vec(y)) = (a, b) {
        return Ok(Val::Vec(x.iter().zip(y).map(|(p, q)| cmp_val(pred, float, p, q)).collect::<Res<Vec<_>>>()?));
    }
    let r = if float {
        let (x, y) = (fval(a)?, fval(b)?);
        let unordered = x.is_nan() || y.is_nan();
        match pred {
            0 => false,
            1 => !unordered && x == y,
            2 => !unordered && x > y,
            3 => !unordered && x >= y,
            4 => !unordered && x < y,
            5 => !unordered && x <= y,
            6 => !unordered && x != y,
            7 => !unordered,
            8 => unordered,
            9 => unordered || x == y,
            10 => unordered || x > y,
            11 => unordered || x >= y,
            12 => unordered || x < y,
            13 => unordered || x <= y,
            14 => unordered || x != y,
            15 => true,
            p => return bail(format!("unknown float comparison {p}")),
        }
    } else {
        let (bits, x, y) = match (a, b) {
            (Val::Int { bits, v: x }, Val::Int { v: y, .. }) => (*bits, *x, *y),
            _ => return bail("integer comparison of non-integers"),
        };
        let (sx, sy) = (sext(x, bits), sext(y, bits));
        match pred {
            32 => x == y,
            33 => x != y,
            34 => x > y,
            35 => x >= y,
            36 => x < y,
            37 => x <= y,
            38 => sx > sy,
            39 => sx >= sy,
            40 => sx < sy,
            41 => sx <= sy,
            p => return bail(format!("unknown integer comparison {p}")),
        }
    };
    Ok(Val::Int { bits: 1, v: r as u64 })
}

fn cast_val(m: &Module, op: CastOp, v: &Val, to: TypeId) -> Res<Val> {
    if let Val::Vec(items) = v {
        let elem = match m.ty(to) {
            Type::Vector { elem, .. } => *elem,
            _ => return bail("vector cast to a non-vector type"),
        };
        return Ok(Val::Vec(items.iter().map(|x| cast_val(m, op, x, elem)).collect::<Res<Vec<_>>>()?));
    }
    let dst = m.ty(to).clone();
    Ok(match (op, v, &dst) {
        (CastOp::Trunc, Val::Int { v, .. }, Type::Int(w)) => Val::Int { bits: *w, v: v & mask(*w) },
        (CastOp::ZExt, Val::Int { v, .. }, Type::Int(w)) => Val::Int { bits: *w, v: *v },
        (CastOp::SExt, Val::Int { bits, v }, Type::Int(w)) => Val::Int { bits: *w, v: (sext(*v, *bits) as u64) & mask(*w) },
        (CastOp::FpToUi, f, Type::Int(w)) => Val::Int { bits: *w, v: (fval(f)? as u64) & mask(*w) },
        (CastOp::FpToSi, f, Type::Int(w)) => Val::Int { bits: *w, v: ((fval(f)? as i64) as u64) & mask(*w) },
        (CastOp::UiToFp, Val::Int { v, .. }, t) => mk_float(t, *v as f64),
        (CastOp::SiToFp, Val::Int { bits, v }, t) => mk_float(t, sext(*v, *bits) as f64),
        (CastOp::FpTrunc | CastOp::FpExt, f, t) => mk_float(t, fval(f)?),
        (CastOp::Bitcast | CastOp::AddrSpaceCast, Val::Ptr(_), _) => v.clone(),
        (op, v, t) => return bail(format!("unsupported cast {op:?} of {v:?} to {t:?}")),
    })
}

fn fval(v: &Val) -> Res<f64> {
    match v {
        Val::Float(x) | Val::Half(x) => Ok(*x as f64),
        Val::Double(x) => Ok(*x),
        other => bail(format!("expected a floating-point value, found {other:?}")),
    }
}

fn like(v: &Val, x: f64) -> Val {
    match v {
        Val::Double(_) => Val::Double(x),
        Val::Half(_) => Val::Half(round_half(x as f32)),
        _ => Val::Float(x as f32),
    }
}

fn map_float(v: &Val, f: &dyn Fn(f64) -> f64) -> Res<Val> {
    match v {
        Val::Vec(items) => Ok(Val::Vec(items.iter().map(|x| map_float(x, f)).collect::<Res<Vec<_>>>()?)),
        x => Ok(like(x, f(fval(x)?))),
    }
}

fn map_float2(a: &Val, b: &Val, f: &dyn Fn(f64, f64) -> f64) -> Res<Val> {
    match (a, b) {
        (Val::Vec(x), Val::Vec(y)) if x.len() == y.len() => {
            Ok(Val::Vec(x.iter().zip(y).map(|(p, q)| map_float2(p, q, f)).collect::<Res<Vec<_>>>()?))
        }
        (x, y) => Ok(like(x, f(fval(x)?, fval(y)?))),
    }
}

fn map_float3(a: &Val, b: &Val, c: &Val, f: &dyn Fn(f64, f64, f64) -> f64) -> Res<Val> {
    match (a, b, c) {
        (Val::Vec(x), Val::Vec(y), Val::Vec(z)) if x.len() == y.len() && y.len() == z.len() => Ok(Val::Vec(
            (0..x.len()).map(|i| map_float3(&x[i], &y[i], &z[i], f)).collect::<Res<Vec<_>>>()?,
        )),
        (x, y, z) => Ok(like(x, f(fval(x)?, fval(y)?, fval(z)?))),
    }
}

fn floats(v: &Val) -> Res<Vec<f64>> {
    match v {
        Val::Vec(items) => items.iter().map(fval).collect(),
        x => Ok(vec![fval(x)?]),
    }
}

fn first_scalar(v: &Val) -> &Val {
    match v {
        Val::Vec(items) if !items.is_empty() => &items[0],
        x => x,
    }
}

fn round_even(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 && r % 2.0 != 0.0 { r - x.signum() } else { r }
}

/// Math functions: `air.*`, `air.fast_*` and `llvm.*` names, any vector size.
fn intrinsic(name: &str, a: &[Val]) -> Res<Val> {
    let base = name.strip_prefix("llvm.").or_else(|| name.strip_prefix("air.")).unwrap_or(name);
    let base = base.strip_prefix("fast_").unwrap_or(base);
    let base = base.split('.').next().unwrap_or(base);
    let n = a.len();
    let unsupported = || bail(format!("function '{name}' is not implemented in the CPU backend yet"));

    // integer helpers
    match base {
        "smin" | "smax" | "umin" | "umax" if n == 2 => {
            return int2(&a[0], &a[1], &|bits, x, y| match base {
                "smin" => if sext(x, bits) <= sext(y, bits) { x } else { y },
                "smax" => if sext(x, bits) >= sext(y, bits) { x } else { y },
                "umin" => x.min(y),
                _ => x.max(y),
            });
        }
        "abs" if n >= 1 && matches!(first_scalar(&a[0]), Val::Int { .. }) => {
            return int2(&a[0], &a[0], &|bits, x, _| (sext(x, bits).wrapping_abs() as u64) & mask(bits));
        }
        _ => {}
    }

    match (base, n) {
        ("sqrt", 1) => map_float(&a[0], &f64::sqrt),
        ("rsqrt", 1) => map_float(&a[0], &|x| 1.0 / x.sqrt()),
        ("fabs", 1) | ("abs", 1) => map_float(&a[0], &f64::abs),
        ("floor", 1) => map_float(&a[0], &f64::floor),
        ("ceil", 1) => map_float(&a[0], &f64::ceil),
        ("trunc", 1) => map_float(&a[0], &f64::trunc),
        ("round", 1) => map_float(&a[0], &f64::round),
        ("rint", 1) | ("roundeven", 1) | ("nearbyint", 1) => map_float(&a[0], &round_even),
        ("fract", 1) => map_float(&a[0], &|x| (x - x.floor()).min(0.999_999_94)),
        ("sin", 1) => map_float(&a[0], &f64::sin),
        ("cos", 1) => map_float(&a[0], &f64::cos),
        ("tan", 1) => map_float(&a[0], &f64::tan),
        ("asin", 1) => map_float(&a[0], &f64::asin),
        ("acos", 1) => map_float(&a[0], &f64::acos),
        ("atan", 1) => map_float(&a[0], &f64::atan),
        ("sinh", 1) => map_float(&a[0], &f64::sinh),
        ("cosh", 1) => map_float(&a[0], &f64::cosh),
        ("tanh", 1) => map_float(&a[0], &f64::tanh),
        ("exp", 1) => map_float(&a[0], &f64::exp),
        ("exp2", 1) => map_float(&a[0], &f64::exp2),
        ("log", 1) => map_float(&a[0], &f64::ln),
        ("log2", 1) => map_float(&a[0], &f64::log2),
        ("log10", 1) => map_float(&a[0], &f64::log10),
        ("sign", 1) => map_float(&a[0], &|x| if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else { 0.0 }),
        ("saturate", 1) => map_float(&a[0], &|x| x.clamp(0.0, 1.0)),
        ("pow", 2) => map_float2(&a[0], &a[1], &f64::powf),
        ("atan2", 2) => map_float2(&a[0], &a[1], &f64::atan2),
        ("fmod", 2) => map_float2(&a[0], &a[1], &|x, y| x % y),
        ("fmin", 2) | ("minnum", 2) | ("min", 2) => map_float2(&a[0], &a[1], &f64::min),
        ("fmax", 2) | ("maxnum", 2) | ("max", 2) => map_float2(&a[0], &a[1], &f64::max),
        ("step", 2) => map_float2(&a[0], &a[1], &|e, x| if x < e { 0.0 } else { 1.0 }),
        ("fma", 3) | ("fmuladd", 3) => map_float3(&a[0], &a[1], &a[2], &|x, y, z| x * y + z),
        ("mix", 3) => map_float3(&a[0], &a[1], &a[2], &|x, y, t| x + (y - x) * t),
        ("clamp", 3) | ("fclamp", 3) => map_float3(&a[0], &a[1], &a[2], &|x, lo, hi| x.max(lo).min(hi)),
        ("smoothstep", 3) => map_float3(&a[0], &a[1], &a[2], &|e0, e1, x| {
            let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        }),
        ("dot", 2) => {
            let (x, y) = (floats(&a[0])?, floats(&a[1])?);
            Ok(like(first_scalar(&a[0]), x.iter().zip(&y).map(|(p, q)| p * q).sum()))
        }
        ("length", 1) => {
            let x = floats(&a[0])?;
            Ok(like(first_scalar(&a[0]), x.iter().map(|p| p * p).sum::<f64>().sqrt()))
        }
        ("distance", 2) => {
            let (x, y) = (floats(&a[0])?, floats(&a[1])?);
            Ok(like(first_scalar(&a[0]), x.iter().zip(&y).map(|(p, q)| (p - q) * (p - q)).sum::<f64>().sqrt()))
        }
        ("normalize", 1) => {
            let len = floats(&a[0])?.iter().map(|p| p * p).sum::<f64>().sqrt();
            map_float(&a[0], &|x| x / len)
        }
        ("cross", 2) => {
            let (x, y) = (floats(&a[0])?, floats(&a[1])?);
            if x.len() != 3 || y.len() != 3 {
                return bail("cross needs two 3-component vectors");
            }
            let c = [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]];
            let first = first_scalar(&a[0]);
            Ok(Val::Vec(c.iter().map(|v| like(first, *v)).collect()))
        }
        _ => unsupported(),
    }
}

fn int2(a: &Val, b: &Val, f: &dyn Fn(u32, u64, u64) -> u64) -> Res<Val> {
    match (a, b) {
        (Val::Vec(x), Val::Vec(y)) if x.len() == y.len() => {
            Ok(Val::Vec(x.iter().zip(y).map(|(p, q)| int2(p, q, f)).collect::<Res<Vec<_>>>()?))
        }
        (Val::Int { bits, v: x }, Val::Int { v: y, .. }) => Ok(Val::Int { bits: *bits, v: f(*bits, *x, *y) & mask(*bits) }),
        _ => bail("integer function applied to non-integers"),
    }
}

// ---------------------------------------------------------------- dispatch

/// How a compute dispatch is shaped.
#[derive(Debug, Clone, Copy)]
pub struct Dispatch {
    /// number of threadgroups in the grid
    pub threadgroups: [u32; 3],
    pub threads_per_threadgroup: [u32; 3],
    /// set by `dispatchThreads`: the exact grid size in threads. Edge
    /// threadgroups are then smaller (non-uniform threadgroups).
    pub grid_threads: Option<[u32; 3]>,
}

/// What a thread of a threadgroup is doing while the group is scheduled.
#[derive(Clone)]
enum Status {
    Ready,
    Barrier,
    Simd { name: String, args: Vec<Val>, result: Option<ValueId> },
    Done,
}

fn zero_like(v: &Val) -> Res<Val> {
    Ok(match v {
        Val::Float(_) => Val::Float(0.0),
        Val::Half(_) => Val::Half(0.0),
        Val::Double(_) => Val::Double(0.0),
        Val::Int { bits, .. } => Val::Int { bits: *bits, v: 0 },
        _ => return bail("SIMD functions on vectors are not implemented yet"),
    })
}

fn add_vals(a: &Val, b: &Val) -> Res<Val> {
    match a {
        Val::Int { .. } => bin_val(BinOp::Add, a, b),
        _ => bin_val(BinOp::FAdd, a, b),
    }
}

/// The result of a SIMD-group function for every lane that took part.
/// `lanes` holds (lane number, arguments), in lane order.
fn simd_compute(name: &str, lanes: &[(u32, Vec<Val>)]) -> Res<Vec<Val>> {
    let op = simd_op(name).ok_or_else(|| ExecError(format!("SIMD function '{name}' is not implemented yet")))?;
    let n = lanes.len();
    let value = |i: usize| &lanes[i].1[0];
    match op {
        "sum" => {
            let mut acc = value(0).clone();
            for i in 1..n {
                acc = add_vals(&acc, value(i))?;
            }
            Ok(vec![acc; n])
        }
        "min" | "max" => {
            let mut acc = value(0).clone();
            for i in 1..n {
                let pick = match (&acc, value(i)) {
                    (Val::Int { bits, v: x }, Val::Int { v: y, .. }) => {
                        // the name says whether the integers are signed: `.s.i32` or `.u.i32`
                        let (x, y) = if name.contains(".s.") {
                            (i128::from(sext(*x, *bits)), i128::from(sext(*y, *bits)))
                        } else {
                            (i128::from(*x), i128::from(*y))
                        };
                        if op == "min" { y < x } else { y > x }
                    }
                    _ => {
                        let (x, y) = (fval(&acc)?, fval(value(i))?);
                        if op == "min" { y < x } else { y > x }
                    }
                };
                if pick {
                    acc = value(i).clone();
                }
            }
            Ok(vec![acc; n])
        }
        "prefix_inclusive_sum" | "prefix_exclusive_sum" => {
            let mut run = zero_like(value(0))?;
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                if op == "prefix_exclusive_sum" {
                    out.push(run.clone());
                    run = add_vals(&run, value(i))?;
                } else {
                    run = add_vals(&run, value(i))?;
                    out.push(run.clone());
                }
            }
            Ok(out)
        }
        "broadcast_first" => Ok(vec![value(0).clone(); n]),
        "broadcast" => {
            let mut out = Vec::with_capacity(n);
            for (i, (_, args)) in lanes.iter().enumerate() {
                let lane = args[1].as_u64().ok_or_else(|| ExecError("broadcast needs an integer lane".into()))?;
                let found = lanes.iter().position(|(l, _)| u64::from(*l) == lane);
                out.push(value(found.unwrap_or(i)).clone());
            }
            Ok(out)
        }
        "shuffle" | "shuffle_down" | "shuffle_up" => {
            // A lane that asks for a lane that does not exist (out of range, or already
            // finished) gets its own value: Metal leaves that case undefined.
            let mut out = Vec::with_capacity(n);
            for (i, (id, args)) in lanes.iter().enumerate() {
                let delta = args[1].as_u64().ok_or_else(|| ExecError("shuffle needs an integer lane".into()))?;
                let src = match op {
                    "shuffle" => Some(delta),
                    "shuffle_down" => (*id as u64).checked_add(delta),
                    _ => (*id as u64).checked_sub(delta),
                };
                let found = src.and_then(|s| lanes.iter().position(|(l, _)| *l as u64 == s));
                out.push(value(found.unwrap_or(i)).clone());
            }
            Ok(out)
        }
        "all" | "any" => {
            let bit = |i: usize| value(i).as_u64().unwrap_or(0) & 1 != 0;
            let r = if op == "all" { (0..n).all(bit) } else { (0..n).any(bit) };
            Ok(vec![Val::Int { bits: 1, v: r as u64 }; n])
        }
        "ballot" => {
            let mut m = 0u64;
            for (i, (id, _)) in lanes.iter().enumerate() {
                if value(i).as_u64().unwrap_or(0) & 1 != 0 && *id < 64 {
                    m |= 1 << id;
                }
            }
            Ok(vec![Val::Int { bits: 64, v: m }; n])
        }
        _ => bail(format!("SIMD function '{name}' is not implemented yet")),
    }
}

/// Run the threads of one threadgroup. Threads run one after the other until
/// they finish or have to wait; a barrier or SIMD function releases them once
/// every live thread (or every live lane of the SIMD-group) has arrived.
fn run_group(exec: &mut Exec, bufs: &mut BufferSpace, states: &mut [ThreadState]) -> Res<()> {
    let n = states.len();
    let mut status = vec![Status::Ready; n];
    loop {
        for t in 0..n {
            if let Status::Ready = status[t] {
                exec.swap_state(&mut states[t]);
                let ev = exec.advance(bufs);
                exec.swap_state(&mut states[t]);
                status[t] = match ev? {
                    Event::Done(_) => Status::Done,
                    Event::Barrier => Status::Barrier,
                    Event::Quad { .. } => return bail("derivatives are only supported in fragment functions"),
                    Event::Simd { name, args, result } => Status::Simd { name, args, result },
                };
            }
        }
        if status.iter().all(|s| matches!(s, Status::Done)) {
            return Ok(());
        }
        let mut progress = false;
        // a barrier: every thread that is still running has reached it
        let live: Vec<usize> = (0..n).filter(|&t| !matches!(status[t], Status::Done)).collect();
        if live.iter().all(|&t| matches!(status[t], Status::Barrier)) {
            for &t in &live {
                status[t] = Status::Ready;
            }
            progress = true;
        }
        // SIMD-groups: every live lane of the group has reached the same function
        // Quad-groups are runs of four lanes and work the same way.
        for (prefix, width) in [("air.simd_", bufs.simd() as usize), ("air.quad_", 4)] {
        for g in 0..n.div_ceil(width) {
            let lo = g * width;
            let lanes: Vec<usize> = (lo..(lo + width).min(n)).filter(|&t| !matches!(status[t], Status::Done)).collect();
            let Some(&first_lane) = lanes.first() else { continue };
            let first = match &status[first_lane] {
                Status::Simd { name, .. } if name.starts_with(prefix) => name.clone(),
                _ => continue,
            };
            if lanes.iter().all(|&t| matches!(&status[t], Status::Simd { name, .. } if *name == first)) {
                let inputs: Vec<(u32, Vec<Val>)> = lanes
                    .iter()
                    .filter_map(|&t| if let Status::Simd { args, .. } = &status[t] { Some(((t - lo) as u32, args.clone())) } else { None })
                    .collect();
                let results = simd_compute(&first, &inputs)?;
                for (k, &t) in lanes.iter().enumerate() {
                    if let Status::Simd { result: Some(r), .. } = &status[t] {
                        exec.deliver(&mut states[t], *r, results[k].clone());
                    }
                    status[t] = Status::Ready;
                }
                progress = true;
            }
        }
        }
        if !progress {
            return bail("threads wait at different barriers or SIMD functions (a barrier must be reached by every thread of the threadgroup)");
        }
    }
}

/// Run a compute kernel for every thread of the dispatch.
///
/// Threadgroup memory: set `bufs.group.arg_sizes` for every
/// `[[threadgroup(n)]]` argument before calling.
pub fn dispatch_compute(
    m: &Module,
    entry: &EntryPoint,
    bufs: &mut BufferSpace,
    offsets: &HashMap<u32, i64>,
    d: &Dispatch,
) -> Res<()> {
    if entry.stage != Stage::Kernel {
        return bail("only compute kernels can be dispatched");
    }
    let exec = Exec::new(m, entry.function)?;

    // threadgroup memory: the kernel's static variables first, then its arguments
    let mut region_sizes: Vec<usize> = exec.group_global_sizes.clone();
    let mut slot_regions: HashMap<u32, u32> = HashMap::new();
    for item in &entry.inputs {
        if item.kind() == Some("air.buffer") && item.int_after("air.address_space") == Some(3) {
            let slot = item.int_after("air.location_index").ok_or_else(|| ExecError("threadgroup argument without an index".into()))? as u32;
            let len = *bufs
                .group
                .arg_sizes
                .get(&slot)
                .ok_or_else(|| ExecError(format!("the kernel uses threadgroup memory at index {slot} but no length was set for it")))?;
            slot_regions.insert(slot, region_sizes.len() as u32);
            region_sizes.push(len);
        }
    }
    let total: usize = region_sizes.iter().sum();
    if total > MAX_THREADGROUP_MEMORY {
        return bail(format!("threadgroup memory of {total} bytes is more than the {MAX_THREADGROUP_MEMORY} bytes allowed"));
    }

    let plan = GroupPlan {
        m,
        entry,
        offsets,
        region_sizes: &region_sizes,
        slot_regions: &slot_regions,
        simd: bufs.simd(),
        tpt: d.threads_per_threadgroup,
        groups: d.threadgroups,
        grid: d.grid_threads.unwrap_or([
            d.threadgroups[0].saturating_mul(d.threads_per_threadgroup[0]),
            d.threadgroups[1].saturating_mul(d.threads_per_threadgroup[1]),
            d.threadgroups[2].saturating_mul(d.threads_per_threadgroup[2]),
        ]),
    };
    let n_groups = (d.threadgroups[0] as u64 * d.threadgroups[1] as u64 * d.threadgroups[2] as u64) as usize;
    let invocations = n_groups as u64 * (d.threads_per_threadgroup.iter().map(|&x| x as u64).product::<u64>());

    // Threadgroups are independent, so they can run on several threads. Each worker runs a share of
    // them on its own copy of the buffers and textures; the bytes it changed are merged afterwards,
    // in threadgroup order. That is not enough when threadgroups talk through device atomics (they
    // need shared memory), and not worth the copies for a small dispatch.
    let workers = bufs.workers().min(n_groups);
    if workers < 2 || invocations < PARALLEL_MIN_INVOCATIONS || uses_device_atomics(m) {
        let mut exec = Exec::new(m, entry.function)?;
        return run_group_range(&plan, &mut exec, bufs, 0, n_groups);
    }
    let per = n_groups.div_ceil(workers);
    let results: Vec<Res<BufferSpace>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|w| {
                let (lo, hi) = (w * per, ((w + 1) * per).min(n_groups));
                let plan = &plan;
                let mut local = bufs.clone();
                scope.spawn(move || {
                    let mut exec = Exec::new(plan.m, plan.entry.function)?;
                    run_group_range(plan, &mut exec, &mut local, lo, hi)?;
                    Ok(local)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(ExecError("a worker thread panicked".into())))).collect()
    });
    // work out every worker's changes against the untouched original, then apply them in order
    let mut changes: Vec<(bool, usize, usize, Vec<u8>)> = Vec::new();
    for r in results {
        let local = r?;
        for (i, (a, b)) in bufs.data.iter().zip(&local.data).enumerate() {
            for (at, bytes) in changed_runs(a, b) {
                changes.push((false, i, at, bytes));
            }
        }
        for (i, (a, b)) in bufs.textures.iter().zip(&local.textures).enumerate() {
            for (at, bytes) in changed_runs(&a.data, &b.data) {
                changes.push((true, i, at, bytes));
            }
        }
    }
    for (is_texture, i, at, bytes) in changes {
        let target = if is_texture { &mut bufs.textures[i].data } else { &mut bufs.data[i] };
        target[at..at + bytes.len()].copy_from_slice(&bytes);
    }
    Ok(())
}

/// A dispatch smaller than this many invocations stays on one thread.
const PARALLEL_MIN_INVOCATIONS: u64 = 8192;

/// True if any function of the module uses atomics on device memory.
fn uses_device_atomics(m: &Module) -> bool {
    m.functions.iter().any(|f| {
        f.blocks.iter().flatten().any(|inst| match &inst.op {
            Op::Call { callee, .. } => match m.value(f, *callee).map(|v| &v.kind) {
                Some(ValueKind::Function(fi)) => {
                    let n = &m.functions[*fi].name;
                    n.starts_with("air.atomic.") && !n.starts_with("air.atomic.local.")
                }
                _ => false,
            },
            _ => false,
        })
    })
}

/// The runs of bytes where `new` differs from `old`, as (offset, bytes).
fn changed_runs(old: &[u8], new: &[u8]) -> Vec<(usize, Vec<u8>)> {
    const BLOCK: usize = 4096;
    let mut runs: Vec<(usize, Vec<u8>)> = Vec::new();
    let n = old.len().min(new.len());
    let mut at = 0;
    while at < n {
        let end = (at + BLOCK).min(n);
        if old[at..end] != new[at..end] {
            let mut k = at;
            while k < end {
                if old[k] != new[k] {
                    let start = k;
                    while k < end && old[k] != new[k] {
                        k += 1;
                    }
                    match runs.last_mut() {
                        Some((s, v)) if *s + v.len() == start => v.extend_from_slice(&new[start..k]),
                        _ => runs.push((start, new[start..k].to_vec())),
                    }
                } else {
                    k += 1;
                }
            }
        }
        at = end;
    }
    runs
}

/// What `run_group_range` needs to know about a dispatch.
struct GroupPlan<'a> {
    m: &'a Module,
    entry: &'a EntryPoint,
    offsets: &'a HashMap<u32, i64>,
    region_sizes: &'a [usize],
    slot_regions: &'a HashMap<u32, u32>,
    simd: u32,
    tpt: [u32; 3],
    groups: [u32; 3],
    grid: [u32; 3],
}

/// Run threadgroups `lo..hi`, numbered with x changing fastest.
fn run_group_range(p: &GroupPlan, exec: &mut Exec, bufs: &mut BufferSpace, lo: usize, hi: usize) -> Res<()> {
    let (nx, ny) = (p.groups[0] as usize, p.groups[1] as usize);
    let mut states: Vec<ThreadState> = Vec::new();
    for g in lo..hi {
        let tg = [(g % nx) as u32, ((g / nx) % ny) as u32, (g / (nx * ny)) as u32];
        // actual size of this threadgroup (smaller at the edge for dispatchThreads)
        let mut size = p.tpt;
        for k in 0..3 {
            size[k] = p.tpt[k].min(p.grid[k].saturating_sub(tg[k] * p.tpt[k]));
        }
        bufs.group.regions = p.region_sizes.iter().map(|&n| vec![0u8; n]).collect();
        // made once per group: copying its maps for every thread was costly
        let mut ctx = ThreadCtx {
            threadgroup_position_in_grid: tg,
            threads_per_threadgroup: size,
            threadgroups_per_grid: p.groups,
            threads_per_grid: p.grid,
            threads_per_simdgroup: p.simd,
            threadgroup_regions: p.slot_regions.clone(),
            buffer_offsets: p.offsets.clone(),
            ..Default::default()
        };
        for lz in 0..size[2] {
            for ly in 0..size[1] {
                for lx in 0..size[0] {
                    let index = (lz * size[1] + ly) * size[0] + lx;
                    ctx.thread_position_in_grid = [tg[0] * p.tpt[0] + lx, tg[1] * p.tpt[1] + ly, tg[2] * p.tpt[2] + lz];
                    ctx.thread_position_in_threadgroup = [lx, ly, lz];
                    ctx.thread_index_in_threadgroup = index;
                    ctx.thread_index_in_simdgroup = index % p.simd;
                    let args = bind_args(p.m, p.entry, &ctx)?;
                    match states.get_mut(index as usize) {
                        Some(st) => exec.reset_state(st, args),
                        None => states.push(exec.new_state(args)),
                    }
                }
            }
        }
        // the last groups of a grid can be smaller than the ones before
        states.truncate((size[0] * size[1] * size[2]) as usize);
        let result = run_group(exec, bufs, &mut states);
        bufs.group.regions.clear();
        result?;
    }
    Ok(())
}

/// Run a fragment function for a 2x2 quad of pixels, given in the order
/// (0,0), (1,0), (0,1), (1,1). The four run together so that `dfdx`, `dfdy`
/// and mip level selection can compare neighbouring pixels. A result is `None`
/// if that pixel called `discard_fragment`.
pub fn run_quad(m: &Module, entry: &EntryPoint, bufs: &mut BufferSpace, ctxs: &[ThreadCtx; 4]) -> Res<Vec<Option<Val>>> {
    if entry.stage != Stage::Fragment {
        return bail("only fragment functions run in quads");
    }
    let mut exec = Exec::new(m, entry.function)?;
    let mut states = Vec::new();
    for ctx in ctxs {
        let mut state = exec.new_state(bind_args(m, entry, ctx)?);
        state.discarded = ctx.helper;
        states.push(state);
    }
    loop {
        let mut events = Vec::new();
        for st in states.iter_mut() {
            exec.swap_state(st);
            let ev = exec.advance(bufs);
            exec.swap_state(st);
            events.push(ev?);
        }
        if events.iter().all(|e| matches!(e, Event::Done(_))) {
            let results = events.into_iter().zip(&states).map(|(e, st)| match e {
                Event::Done(v) if !st.discarded => Some(v.unwrap_or_else(|| Val::Agg(Vec::new()))),
                _ => None,
            });
            return Ok(results.collect());
        }
        let diverged = || ExecError("the pixels of a quad took different paths around a derivative; this is not supported".into());
        let mut waiting = Vec::new();
        for e in &events {
            let Event::Quad { name, args, result } = e else { return Err(diverged()) };
            waiting.push((name, args, *result));
        }
        let (name, _, result) = waiting[0];
        if waiting.iter().any(|w| w.0 != name || w.2 != result) {
            return Err(diverged());
        }
        // the value that is differentiated: the operand of dfdx/dfdy, or the coordinate
        let at = if name.starts_with("air.dfd") {
            0
        } else if name.starts_with("air.sample_compare_") {
            3
        } else {
            2
        };
        let vals = waiting.iter().map(|w| w.1.get(at).ok_or_else(|| ExecError("missing operand".into()))).collect::<Res<Vec<_>>>()?;
        for (i, st) in states.iter_mut().enumerate() {
            // differences along this pixel's own row and column
            let dx = map_float2(vals[i | 1], vals[i & !1], &|a, b| a - b)?;
            let dy = map_float2(vals[i | 2], vals[i & !2], &|a, b| a - b)?;
            let v = if name.starts_with("air.dfdx") {
                dx
            } else if name.starts_with("air.dfdy") {
                dy
            } else {
                let three = |v: &Val| -> Res<[f32; 3]> {
                    match floats(v)?[..] {
                        [x, y] => Ok([x as f32, y as f32, 0.0]),
                        [x, y, z] => Ok([x as f32, y as f32, z as f32]),
                        _ => bail("texture coordinates must have two or three components"),
                    }
                };
                exec.sample_call(bufs, name, waiting[i].1, Some((three(&dx)?, three(&dy)?)))?
            };
            if let Some(r) = result {
                exec.deliver(st, r, v);
            }
        }
    }
}

/// Run one vertex or fragment function for one invocation and return its result.
/// Useful for tests and for software rendering built on top.
pub fn run_function(m: &Module, entry: &EntryPoint, bufs: &mut BufferSpace, ctx: &ThreadCtx) -> Res<Option<Val>> {
    let mut exec = Exec::new(m, entry.function)?;
    let args = bind_args(m, entry, ctx)?;
    exec.run(bufs, args)
}

/// What a fragment function wrote.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FragmentOutput {
    /// values by `[[color(n)]]`
    pub colors: std::collections::BTreeMap<u32, Val>,
    /// the `[[depth(...)]]` value, if the function writes one
    pub depth: Option<f32>,
}

/// Sort the result of a fragment function into its render targets and depth.
pub fn fragment_outputs(entry: &EntryPoint, value: Val) -> Res<FragmentOutput> {
    if entry.stage != Stage::Fragment {
        return bail("only fragment functions have render targets");
    }
    // one output is returned as it is, several as the members of a struct
    let values = match value {
        Val::Agg(items) => items,
        v => vec![v],
    };
    if values.len() != entry.outputs.len() {
        return bail("returned value does not match the shader outputs");
    }
    let mut out = FragmentOutput::default();
    for (item, v) in entry.outputs.iter().zip(values) {
        match item.kind() {
            Some("air.render_target") => {
                let index = item.first_int().ok_or_else(|| ExecError("render target without an index".into()))?;
                out.colors.insert(index as u32, v);
            }
            Some("air.depth") => out.depth = Some(v.as_f32().ok_or_else(|| ExecError("depth must be a float".into()))?),
            other => return bail(format!("shader output '{}' is not supported yet", other.unwrap_or(""))),
        }
    }
    Ok(out)
}
