//! Software rasterizer: filled triangle lists into colour targets and a depth buffer.
//!
//! Follows Metal's defaults: the viewport covers the target, no face is culled,
//! clockwise triangles are front facing, pixels are sampled at their centres
//! with the top-left rule, and depth outside 0..1 is clipped. Triangles are
//! clipped against the near plane (and w > 0) before they are drawn, so they
//! can reach behind the camera. Colours can be blended and masked per attachment; there is no
//! multisampling.

use crate::cpu::{fragment_outputs, run_function, run_quad, BufferSpace, ExecError, Res, TextureData, ThreadCtx, Val};
use crate::ir::{EntryPoint, IoItem, Module, Type};
use std::collections::HashMap;

/// One shader stage of a draw.
pub struct StageInput<'a> {
    pub module: &'a Module,
    pub entry: &'a EntryPoint,
    pub bufs: &'a mut BufferSpace,
    pub offsets: &'a HashMap<u32, i64>,
    /// for the vertex stage: where `[[stage_in]]` attributes come from
    pub vertex_descriptor: Option<&'a VertexDescriptor>,
}

/// `MTLVertexFormat`, the common ones.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VertexFormat {
    Float,
    Float2,
    Float3,
    Float4,
    Half2,
    Half4,
    UChar4,
    UChar4Normalized,
    UShort2Normalized,
    Int,
    UInt,
}

impl VertexFormat {
    pub fn size(self) -> usize {
        use VertexFormat::*;
        match self {
            Float | Half2 | UChar4 | UChar4Normalized | UShort2Normalized | Int | UInt => 4,
            Float2 | Half4 => 8,
            Float3 => 12,
            Float4 => 16,
        }
    }

    /// Does the format hold floating-point values (also normalized ones) rather than integers?
    pub fn is_float(self) -> bool {
        !matches!(self, VertexFormat::UChar4 | VertexFormat::Int | VertexFormat::UInt)
    }

    /// The four components, missing ones filled with 0, 0, 0, 1.
    fn read(self, b: &[u8]) -> Val {
        use VertexFormat::*;
        let word = |i: usize| [b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]];
        let short = |i: usize| u16::from_le_bytes([b[2 * i], b[2 * i + 1]]);
        let int = |v: u32| Val::Int { bits: 32, v: u64::from(v) };
        let (count, integer) = match self {
            Float | Int | UInt => (1, !matches!(self, Float)),
            Float2 | Half2 | UShort2Normalized => (2, false),
            Float3 => (3, false),
            Float4 | Half4 | UChar4Normalized => (4, false),
            UChar4 => (4, true),
        };
        Val::Vec(
            (0..4)
                .map(|i| {
                    if i >= count {
                        let one = u32::from(i == 3);
                        return if integer { int(one) } else { Val::Float(one as f32) };
                    }
                    match self {
                        Float | Float2 | Float3 | Float4 => Val::Float(f32::from_le_bytes(word(i))),
                        Half2 | Half4 => Val::Float(crate::cpu::f16_bits_to_f32(short(i))),
                        UChar4 => int(u32::from(b[i])),
                        UChar4Normalized => Val::Float(f32::from(b[i]) / 255.0),
                        UShort2Normalized => Val::Float(f32::from(short(i)) / 65535.0),
                        Int | UInt => int(u32::from_le_bytes(word(i))),
                    }
                })
                .collect(),
        )
    }
}

/// `MTLVertexStepFunction`
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum VertexStepFunction {
    Constant,
    #[default]
    PerVertex,
    PerInstance,
}

/// `MTLVertexAttributeDescriptor`
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VertexAttributeDescriptor {
    pub format: VertexFormat,
    pub offset: usize,
    pub buffer_index: u32,
}

/// `MTLVertexBufferLayoutDescriptor`
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VertexBufferLayoutDescriptor {
    pub stride: usize,
    pub step_function: VertexStepFunction,
    pub step_rate: u32,
}

impl Default for VertexBufferLayoutDescriptor {
    fn default() -> Self {
        VertexBufferLayoutDescriptor { stride: 0, step_function: VertexStepFunction::PerVertex, step_rate: 1 }
    }
}

/// `MTLVertexDescriptor`: how `[[stage_in]]` vertex attributes are read from buffers.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VertexDescriptor {
    /// by `[[attribute(n)]]`
    pub attributes: HashMap<u32, VertexAttributeDescriptor>,
    /// by buffer index
    pub layouts: HashMap<u32, VertexBufferLayoutDescriptor>,
}

/// `MTLTriangleFillMode`
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TriangleFillMode {
    #[default]
    Fill,
    Lines,
}

/// `MTLDepthClipMode`
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum DepthClipMode {
    /// fragments outside 0..1 are dropped
    #[default]
    Clip,
    /// they are kept, with their depth clamped
    Clamp,
}

/// Where the samples of a pixel are (Metal's default positions).
pub fn sample_positions(count: u32) -> &'static [[f64; 2]] {
    match count {
        2 => &[[0.75, 0.75], [0.25, 0.25]],
        4 => &[[0.375, 0.125], [0.875, 0.375], [0.125, 0.625], [0.625, 0.875]],
        _ => &[[0.5, 0.5]],
    }
}

/// `MTLStencilOperation`
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum StencilOperation {
    #[default]
    Keep,
    Zero,
    Replace,
    IncrementClamp,
    DecrementClamp,
    Invert,
    IncrementWrap,
    DecrementWrap,
}

impl StencilOperation {
    fn apply(self, stored: u8, reference: u8) -> u8 {
        use StencilOperation::*;
        match self {
            Keep => stored,
            Zero => 0,
            Replace => reference,
            IncrementClamp => stored.saturating_add(1),
            DecrementClamp => stored.saturating_sub(1),
            Invert => !stored,
            IncrementWrap => stored.wrapping_add(1),
            DecrementWrap => stored.wrapping_sub(1),
        }
    }
}

/// `MTLStencilDescriptor`, for one side of a triangle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StencilDescriptor {
    pub stencil_compare_function: Compare,
    pub stencil_failure_operation: StencilOperation,
    pub depth_failure_operation: StencilOperation,
    pub depth_stencil_pass_operation: StencilOperation,
    pub read_mask: u32,
    pub write_mask: u32,
}

impl Default for StencilDescriptor {
    fn default() -> Self {
        StencilDescriptor {
            stencil_compare_function: Compare::Always,
            stencil_failure_operation: StencilOperation::Keep,
            depth_failure_operation: StencilOperation::Keep,
            depth_stencil_pass_operation: StencilOperation::Keep,
            read_mask: u32::MAX,
            write_mask: u32::MAX,
        }
    }
}

/// What the vertex function produced for one vertex.
#[derive(Clone)]
struct Vertex {
    position: [f32; 4],
    varyings: HashMap<String, Val>,
    /// `[[point_size]]`, 1 if the vertex function does not write it
    point_size: f32,
}

/// `MTLCompareFunction`
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Compare {
    Never,
    Less,
    Equal,
    LessEqual,
    Greater,
    NotEqual,
    GreaterEqual,
    Always,
}

impl Compare {
    /// Does `new` pass against the `stored` value?
    pub fn passes(self, new: f32, stored: f32) -> bool {
        match self {
            Compare::Never => false,
            Compare::Less => new < stored,
            Compare::Equal => new == stored,
            Compare::LessEqual => new <= stored,
            Compare::Greater => new > stored,
            Compare::NotEqual => new != stored,
            Compare::GreaterEqual => new >= stored,
            Compare::Always => true,
        }
    }
}

/// `MTLCullMode`
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CullMode {
    None,
    Front,
    Back,
}

/// `MTLWinding`: which way round the vertices of a front-facing triangle go.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Winding {
    Clockwise,
    CounterClockwise,
}

/// `MTLViewport`, in pixels of the target (y down from the top).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Viewport {
    pub origin_x: f64,
    pub origin_y: f64,
    pub width: f64,
    pub height: f64,
    pub znear: f64,
    pub zfar: f64,
}

/// `MTLBlendFactor`
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlendFactor {
    Zero,
    One,
    SourceColor,
    OneMinusSourceColor,
    SourceAlpha,
    OneMinusSourceAlpha,
    DestinationColor,
    OneMinusDestinationColor,
    DestinationAlpha,
    OneMinusDestinationAlpha,
    SourceAlphaSaturated,
    BlendColor,
    OneMinusBlendColor,
    BlendAlpha,
    OneMinusBlendAlpha,
}

/// `MTLBlendOperation`
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlendOperation {
    Add,
    Subtract,
    ReverseSubtract,
    /// the smaller of the source and destination values (the factors are not used)
    Min,
    /// the larger of the source and destination values (the factors are not used)
    Max,
}

/// What happens to the colour a fragment writes to one attachment
/// (`MTLRenderPipelineColorAttachmentDescriptor`, and the write mask).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColorState {
    /// `blendingEnabled`
    pub blending_enabled: bool,
    pub source_rgb_blend_factor: BlendFactor,
    pub destination_rgb_blend_factor: BlendFactor,
    pub rgb_blend_operation: BlendOperation,
    pub source_alpha_blend_factor: BlendFactor,
    pub destination_alpha_blend_factor: BlendFactor,
    pub alpha_blend_operation: BlendOperation,
    /// `writeMask`: which of red, green, blue and alpha are written
    pub write_mask: [bool; 4],
}

impl Default for ColorState {
    /// Metal's defaults: no blending (when it is turned on: source One, destination Zero, Add), all
    /// channels written.
    fn default() -> ColorState {
        ColorState {
            blending_enabled: false,
            source_rgb_blend_factor: BlendFactor::One,
            destination_rgb_blend_factor: BlendFactor::Zero,
            rgb_blend_operation: BlendOperation::Add,
            source_alpha_blend_factor: BlendFactor::One,
            destination_alpha_blend_factor: BlendFactor::Zero,
            alpha_blend_operation: BlendOperation::Add,
            write_mask: [true; 4],
        }
    }
}

/// How many colour attachments a pass can have.
pub const MAX_COLOR_ATTACHMENTS: usize = 8;

/// The fixed-function state of a draw call.
#[derive(Debug, Clone, Copy)]
pub struct Fixed {
    pub cull: CullMode,
    pub winding: Winding,
    /// `None`: the whole target, depth 0..1
    pub viewport: Option<Viewport>,
    /// `MTLScissorRect` (x, y, width, height); `None`: the whole target
    pub scissor: Option<[u32; 4]>,
    /// depth test (compare function, write enabled); `None`: no test and no writes
    pub depth: Option<(Compare, bool)>,
    /// blending and write mask of each colour attachment, by `[[color(n)]]`
    pub colors: [ColorState; MAX_COLOR_ATTACHMENTS],
    /// `setBlendColorRed:green:blue:alpha:`
    pub blend_color: [f32; 4],
    /// stencil test of front and back faces (`None`: no test for that side)
    pub stencil: [Option<StencilDescriptor>; 2],
    /// stencil reference values, front and back
    pub stencil_reference: [u32; 2],
    /// `baseInstance`: the first `[[instance_id]]`
    pub base_instance: u32,
    pub fill_mode: TriangleFillMode,
    pub depth_clip: DepthClipMode,
    /// `setDepthBias:slopeScale:clamp:`
    pub depth_bias: [f32; 3],
    /// samples per pixel of the attachments: 1, 2 or 4
    pub sample_count: u32,
}

impl Default for Fixed {
    fn default() -> Fixed {
        Fixed {
            cull: CullMode::None,
            winding: Winding::Clockwise,
            viewport: None,
            scissor: None,
            depth: None,
            colors: [ColorState::default(); MAX_COLOR_ATTACHMENTS],
            blend_color: [0.0; 4],
            stencil: [None; 2],
            stencil_reference: [0; 2],
            base_instance: 0,
            fill_mode: TriangleFillMode::Fill,
            depth_clip: DepthClipMode::Clip,
            depth_bias: [0.0; 3],
            sample_count: 1,
        }
    }
}

/// The blend factor of the colour channels, for a source colour `s` and a destination colour `d`.
fn factor_rgb(f: BlendFactor, s: [f32; 4], d: [f32; 4], bc: [f32; 4]) -> [f32; 3] {
    let rgb = |c: [f32; 4]| [c[0], c[1], c[2]];
    let inv = |c: [f32; 3]| c.map(|x| 1.0 - x);
    let all = |x: f32| [x; 3];
    match f {
        BlendFactor::Zero => all(0.0),
        BlendFactor::One => all(1.0),
        BlendFactor::SourceColor => rgb(s),
        BlendFactor::OneMinusSourceColor => inv(rgb(s)),
        BlendFactor::SourceAlpha => all(s[3]),
        BlendFactor::OneMinusSourceAlpha => all(1.0 - s[3]),
        BlendFactor::DestinationColor => rgb(d),
        BlendFactor::OneMinusDestinationColor => inv(rgb(d)),
        BlendFactor::DestinationAlpha => all(d[3]),
        BlendFactor::OneMinusDestinationAlpha => all(1.0 - d[3]),
        BlendFactor::SourceAlphaSaturated => all(s[3].min(1.0 - d[3])),
        BlendFactor::BlendColor => rgb(bc),
        BlendFactor::OneMinusBlendColor => inv(rgb(bc)),
        BlendFactor::BlendAlpha => all(bc[3]),
        BlendFactor::OneMinusBlendAlpha => all(1.0 - bc[3]),
    }
}

/// The blend factor of the alpha channel: the colour factors use the alpha of their colour.
fn factor_alpha(f: BlendFactor, s: [f32; 4], d: [f32; 4], bc: [f32; 4]) -> f32 {
    match f {
        BlendFactor::Zero => 0.0,
        BlendFactor::One | BlendFactor::SourceAlphaSaturated => 1.0,
        BlendFactor::SourceColor | BlendFactor::SourceAlpha => s[3],
        BlendFactor::OneMinusSourceColor | BlendFactor::OneMinusSourceAlpha => 1.0 - s[3],
        BlendFactor::DestinationColor | BlendFactor::DestinationAlpha => d[3],
        BlendFactor::OneMinusDestinationColor | BlendFactor::OneMinusDestinationAlpha => 1.0 - d[3],
        BlendFactor::BlendColor | BlendFactor::BlendAlpha => bc[3],
        BlendFactor::OneMinusBlendColor | BlendFactor::OneMinusBlendAlpha => 1.0 - bc[3],
    }
}

/// One channel: `s` and `d` are the source and destination values, `sf` and `df` their factors.
fn combine(op: BlendOperation, s: f32, sf: f32, d: f32, df: f32) -> f32 {
    match op {
        BlendOperation::Add => s * sf + d * df,
        BlendOperation::Subtract => s * sf - d * df,
        BlendOperation::ReverseSubtract => d * df - s * sf,
        BlendOperation::Min => s.min(d),
        BlendOperation::Max => s.max(d),
    }
}

/// Write the colour a fragment produced: blended with what is in the target, and only the channels
/// the write mask lets through.
fn write_color(target: &mut TextureData, sample: u32, x: i64, y: i64, mut src: [f32; 4], state: &ColorState, blend_color: [f32; 4]) -> Res<()> {
    if !state.blending_enabled && state.write_mask == [true; 4] {
        return target.write_sample(sample, x, y, src);
    }
    let dst = target.read_sample(sample, x, y)?;
    let mut out = src;
    if state.blending_enabled {
        // a fixed-point target holds 0..1, and the source is clamped to it before it is blended
        if target.format.is_unorm() {
            src = src.map(|c| c.clamp(0.0, 1.0));
        } else if target.format.is_snorm() {
            src = src.map(|c| c.clamp(-1.0, 1.0));
        }
        let sf = factor_rgb(state.source_rgb_blend_factor, src, dst, blend_color);
        let df = factor_rgb(state.destination_rgb_blend_factor, src, dst, blend_color);
        for c in 0..3 {
            out[c] = combine(state.rgb_blend_operation, src[c], sf[c], dst[c], df[c]);
        }
        let saf = factor_alpha(state.source_alpha_blend_factor, src, dst, blend_color);
        let daf = factor_alpha(state.destination_alpha_blend_factor, src, dst, blend_color);
        out[3] = combine(state.alpha_blend_operation, src[3], saf, dst[3], daf);
    }
    for c in 0..4 {
        if !state.write_mask[c] {
            out[c] = dst[c];
        }
    }
    target.write_sample(sample, x, y, out)
}

/// What a draw writes into. Colour attachments are numbered like the fragment function's `[[color(n)]]`.
pub struct Targets<'a> {
    pub colors: Vec<(u32, &'a mut TextureData)>,
    pub depth: Option<&'a mut TextureData>,
    pub stencil: Option<&'a mut TextureData>,
    pub width: u32,
    pub height: u32,
    /// samples that passed the depth and stencil tests (for occlusion queries)
    pub samples_passed: u64,
}

#[derive(Clone, Copy)]
enum Interpolation {
    Perspective,
    Linear,
    Flat,
}

fn err<T>(s: impl Into<String>) -> Res<T> {
    Err(ExecError(s.into()))
}

/// The name that links a vertex output to a fragment input.
fn link_name(item: &IoItem) -> Res<&str> {
    item.strings().find(|s| !s.starts_with("air.")).ok_or_else(|| ExecError("a stage input or output has no name".into()))
}

fn fetch_attributes(stage: &StageInput, descriptor: &VertexDescriptor, id: u32, instance: u32, base_instance: u32) -> Res<HashMap<u32, Val>> {
    let mut out = HashMap::new();
    for (&location, a) in &descriptor.attributes {
        let layout = descriptor.layouts.get(&a.buffer_index).copied().unwrap_or_default();
        if layout.stride == 0 && layout.step_function != VertexStepFunction::Constant {
            return err(format!("the vertex descriptor has no stride for buffer {}", a.buffer_index));
        }
        let rate = layout.step_rate.max(1);
        let index = match layout.step_function {
            VertexStepFunction::Constant => 0,
            VertexStepFunction::PerVertex => id,
            VertexStepFunction::PerInstance => base_instance + (instance - base_instance) / rate,
        };
        let data = stage.bufs.slots.get(&a.buffer_index).map(|&i| &stage.bufs.data[i]);
        let data = data.ok_or_else(|| ExecError(format!("no vertex buffer is bound at index {}", a.buffer_index)))?;
        let base = stage.offsets.get(&a.buffer_index).copied().unwrap_or(0).max(0) as usize;
        let start = (index as usize).checked_mul(layout.stride).and_then(|n| n.checked_add(base)).and_then(|n| n.checked_add(a.offset));
        let bytes = start.and_then(|s| data.get(s..s.checked_add(a.format.size())?));
        let bytes = bytes.ok_or_else(|| ExecError(format!("vertex attribute {location} of vertex {index} is outside buffer {}", a.buffer_index)))?;
        let value = a.format.read(bytes);
        let value = match attribute_inputs(stage.module, stage.entry).into_iter().find(|(_, n, _)| *n == location) {
            Some((_, _, ty)) => adapt_attribute(stage.module, ty, value, location)?,
            None => value,
        };
        out.insert(location, value);
    }
    Ok(out)
}

/// The type of each `[[attribute(n)]]` argument of a vertex function: (argument number, attribute, type).
fn attribute_inputs(module: &Module, entry: &EntryPoint) -> Vec<(usize, u32, crate::ir::TypeId)> {
    let f = &module.functions[entry.function];
    entry
        .inputs
        .iter()
        .filter(|i| i.kind() == Some("air.vertex_input"))
        .filter_map(|i| {
            let arg = i.first_int()? as usize;
            let attribute = i.ints().get(1).copied().unwrap_or(0) as u32;
            Some((arg, attribute, f.values.get(arg)?.ty))
        })
        .collect()
}

/// The element type of a scalar or vector type.
fn scalar_of(module: &Module, ty: crate::ir::TypeId) -> Option<&Type> {
    match module.ty(ty) {
        Type::Vector { elem, .. } => Some(module.ty(*elem)),
        t @ (Type::Float | Type::Half | Type::Int(_)) => Some(t),
        _ => None,
    }
}

/// A vertex format's four components (the missing ones already filled with 0, 0, 0, 1) as the type
/// the shader declares: a scalar takes the first component, a vector the first `n`, and a `half`
/// attribute holds halves.
fn adapt_attribute(module: &Module, ty: crate::ir::TypeId, four: Val, location: u32) -> Res<Val> {
    let comps = four.components().ok_or_else(|| ExecError("a vertex attribute is not a vector".into()))?;
    let (count, elem) = match module.ty(ty) {
        Type::Vector { n, elem } => (*n as usize, *elem),
        _ => (0, ty),
    };
    if count > comps.len() {
        return err(format!("attribute {location} has more than four components"));
    }
    let convert = |v: &Val| -> Res<Val> {
        Ok(match (module.ty(elem), v) {
            (Type::Float, Val::Float(x)) => Val::Float(*x),
            (Type::Half, Val::Float(x)) => Val::Half(*x),
            (Type::Int(bits), Val::Int { v, .. }) => Val::Int { bits: *bits, v: *v & if *bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 } },
            _ => return err(format!("attribute {location}: the vertex format does not match the type of the shader's attribute")),
        })
    };
    if count == 0 {
        convert(&comps[0])
    } else {
        Ok(Val::Vec(comps[..count].iter().map(convert).collect::<Res<Vec<_>>>()?))
    }
}

/// Check, when a pipeline is made, that a vertex descriptor can feed the vertex function: every
/// `[[attribute(n)]]` has an attribute whose buffer has a layout, the format fits in the stride, a
/// per-instance step has a rate, and float formats go with float types and integer formats with
/// integer types.
pub fn check_vertex_descriptor(module: &Module, entry: &EntryPoint, desc: Option<&VertexDescriptor>) -> Result<(), String> {
    let inputs = attribute_inputs(module, entry);
    if inputs.is_empty() {
        return Ok(());
    }
    let desc = desc.ok_or_else(|| "the vertex function reads [[stage_in]] attributes, so the pipeline needs a vertex descriptor".to_string())?;
    for (_, n, ty) in inputs {
        let a = desc.attributes.get(&n).ok_or_else(|| format!("the vertex descriptor has no attribute {n}"))?;
        let layout = desc.layouts.get(&a.buffer_index).ok_or_else(|| format!("attribute {n} uses buffer {}, which has no layout", a.buffer_index))?;
        if layout.step_function != VertexStepFunction::Constant && layout.stride < a.offset + a.format.size() {
            return Err(format!("attribute {n} ({} bytes at offset {}) does not fit in the stride {} of buffer {}", a.format.size(), a.offset, layout.stride, a.buffer_index));
        }
        if layout.step_function == VertexStepFunction::PerInstance && layout.step_rate == 0 {
            return Err(format!("buffer {} steps per instance with a rate of 0", a.buffer_index));
        }
        let shader_float = match scalar_of(module, ty) {
            Some(Type::Float) | Some(Type::Half) => true,
            Some(Type::Int(_)) => false,
            _ => return Err(format!("attribute {n} has a type that cannot be read from a buffer")),
        };
        if shader_float != a.format.is_float() {
            return Err(format!("attribute {n}: the format {:?} does not match the type of the shader's attribute", a.format));
        }
    }
    Ok(())
}

fn shade_vertex(stage: &mut StageInput, id: u32, instance: u32, base_instance: u32) -> Res<Vertex> {
    let attributes = match stage.vertex_descriptor {
        Some(d) => fetch_attributes(stage, d, id, instance, base_instance)?,
        None => HashMap::new(),
    };
    let ctx = ThreadCtx { attributes, vertex_id: id, instance_id: instance, buffer_offsets: stage.offsets.clone(), ..Default::default() };
    let value = run_function(stage.module, stage.entry, stage.bufs, &ctx)?.ok_or_else(|| ExecError("the vertex function returned nothing".into()))?;
    let values = match value {
        Val::Agg(items) => items,
        v => vec![v],
    };
    if values.len() != stage.entry.outputs.len() {
        return err("returned value does not match the shader outputs");
    }
    let mut position = None;
    let mut point_size = 1.0;
    let mut varyings = HashMap::new();
    for (item, v) in stage.entry.outputs.iter().zip(values) {
        match item.kind() {
            Some("air.position") => {
                let p: Option<Vec<f32>> = v.components().and_then(|c| c.iter().map(Val::as_f32).collect());
                match p.as_deref() {
                    Some(&[x, y, z, w]) => position = Some([x, y, z, w]),
                    _ => return err("position must be a float4"),
                }
            }
            Some("air.vertex_output") => {
                varyings.insert(link_name(item)?.to_string(), v);
            }
            // only points use it
            Some("air.point_size") => point_size = v.as_f32().ok_or_else(|| ExecError("the point size must be a float".into()))?,
            other => return err(format!("vertex output '{}' is not supported yet", other.unwrap_or(""))),
        }
    }
    let position = position.ok_or_else(|| ExecError("the vertex function has no position".into()))?;
    Ok(Vertex { position, varyings, point_size })
}

/// Weigh the three vertex values of one input. Only floats can be blended.
fn blend(v: [&Val; 3], w: [f32; 3]) -> Res<Val> {
    Ok(match v {
        [Val::Float(a), Val::Float(b), Val::Float(c)] => Val::Float(a * w[0] + b * w[1] + c * w[2]),
        [Val::Half(a), Val::Half(b), Val::Half(c)] => Val::Half(a * w[0] + b * w[1] + c * w[2]),
        [Val::Vec(a), Val::Vec(b), Val::Vec(c)] if a.len() == b.len() && a.len() == c.len() => {
            Val::Vec((0..a.len()).map(|i| blend([&a[i], &b[i], &c[i]], w)).collect::<Res<Vec<_>>>()?)
        }
        _ => return err("only float and half inputs can be interpolated"),
    })
}

/// Weigh two vertices: floats and vectors of them are blended, anything else keeps the first one.
fn lerp_val(a: &Val, b: &Val, t: f32) -> Val {
    blend([a, b, b], [1.0 - t, t, 0.0]).unwrap_or_else(|_| a.clone())
}

fn lerp_vertex(a: &Vertex, b: &Vertex, t: f32) -> Vertex {
    let position = std::array::from_fn(|i| a.position[i] + (b.position[i] - a.position[i]) * t);
    let varyings = a.varyings.iter().map(|(k, v)| (k.clone(), b.varyings.get(k).map_or_else(|| v.clone(), |w| lerp_val(v, w, t)))).collect();
    Vertex { position, varyings, point_size: a.point_size }
}

/// Cut a triangle at the near plane (z >= 0) and at w > 0, so that every vertex can be divided by w.
/// The result is a fan of triangles (empty when nothing is left).
fn clip_triangle(tri: &[Vertex; 3], mode: DepthClipMode) -> Vec<[Vertex; 3]> {
    const MIN_W: f32 = 1e-6;
    let near: fn(&Vertex) -> f32 = match mode {
        DepthClipMode::Clip => |v| v.position[2],
        DepthClipMode::Clamp => |_| 1.0,
    };
    let planes: [fn(&Vertex) -> f32; 2] = [near, |v| v.position[3] - MIN_W];
    if tri.iter().all(|v| planes.iter().all(|f| f(v) >= 0.0)) {
        return vec![tri.clone()];
    }
    let mut poly: Vec<Vertex> = tri.to_vec();
    for f in planes {
        let mut out = Vec::with_capacity(poly.len() + 1);
        for k in 0..poly.len() {
            let (a, b) = (&poly[k], &poly[(k + 1) % poly.len()]);
            let (da, db) = (f(a), f(b));
            if da >= 0.0 {
                out.push(a.clone());
            }
            if (da >= 0.0) != (db >= 0.0) {
                out.push(lerp_vertex(a, b, da / (da - db)));
            }
        }
        poly = out;
        if poly.len() < 3 {
            return Vec::new();
        }
    }
    (1..poly.len() - 1).map(|i| [poly[0].clone(), poly[i].clone(), poly[i + 1].clone()]).collect()
}

/// Run the vertex function for `count` vertices of each of `instances` instances and draw each group
/// of three as a triangle.
pub fn draw_triangles(vs: &mut StageInput, fs: &mut StageInput, targets: &mut Targets, fixed: &Fixed, start: u32, count: u32, instances: u32) -> Res<()> {
    let end = start.checked_add(count).ok_or_else(|| ExecError("vertex range is too large".into()))?;
    let ids: Vec<u32> = (start..end).collect();
    draw_triangle_list(vs, fs, targets, fixed, &ids, instances)
}

/// Like [`draw_triangles`], but the vertices are the ones numbered by `ids` (an index buffer's
/// contents): the vertex function runs with each of them as its `[[vertex_id]]`, and every three
/// make a triangle. `[[primitive_id]]` counts triangles from the start of the list.
pub fn draw_triangle_list(vs: &mut StageInput, fs: &mut StageInput, targets: &mut Targets, fixed: &Fixed, ids: &[u32], instances: u32) -> Res<()> {
    draw_primitives(vs, fs, targets, fixed, PrimitiveType::Triangle, ids, instances)
}

/// `MTLPrimitiveType`
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrimitiveType {
    /// one square per vertex, `[[point_size]]` pixels wide
    Point,
    /// vertices 0 and 1, then 2 and 3, and so on
    Line,
    /// vertices 0 and 1, then 1 and 2, then 2 and 3, and so on
    LineStrip,
    /// vertices 0, 1 and 2, then 3, 4 and 5, and so on
    Triangle,
    /// vertices 0, 1, 2, then 1, 2, 3 and so on; every second triangle has its first two vertices
    /// swapped so that all of them face the same way
    TriangleStrip,
}

/// Draw the primitives made of the vertices numbered by `ids`, `instances` times. The vertex
/// function runs once per entry of `ids` and instance, whatever the primitive type. A primitive with
/// too few vertices at the end of the list is ignored. `[[primitive_id]]` counts primitives from
/// the start of the list. Flat inputs come from the first vertex of a primitive, which for a
/// triangle strip is its lowest numbered one (that is what this takes Metal to mean; no sample
/// shows it).
pub fn draw_primitives(vs: &mut StageInput, fs: &mut StageInput, targets: &mut Targets, fixed: &Fixed, primitive: PrimitiveType, ids: &[u32], instances: u32) -> Res<()> {
    draw_segments(vs, fs, targets, fixed, primitive, &[ids], instances)
}

/// [`draw_primitives`] for several runs of vertices (a strip with primitive restarts):
/// no primitive joins two runs, and `[[primitive_id]]` goes on counting across them.
pub fn draw_segments(vs: &mut StageInput, fs: &mut StageInput, targets: &mut Targets, fixed: &Fixed, primitive: PrimitiveType, segments: &[&[u32]], instances: u32) -> Res<()> {
    let base = fixed.base_instance;
    let end = base.checked_add(instances).ok_or_else(|| ExecError("the instance range is too large".into()))?;
    for instance in base..end {
        let mut primitive_id = 0u32;
        for ids in segments {
            let verts: Vec<Vertex> = ids.iter().map(|&id| shade_vertex(vs, id, instance, base)).collect::<Res<_>>()?;
            match primitive {
                PrimitiveType::Point => {
                    for v in &verts {
                        rasterize_point(v, primitive_id, fs, targets, fixed)?;
                        primitive_id = primitive_id.wrapping_add(1);
                    }
                }
                PrimitiveType::Triangle | PrimitiveType::TriangleStrip => {
                    let count = if primitive == PrimitiveType::Triangle { verts.len() / 3 } else { verts.len().saturating_sub(2) };
                    for k in 0..count {
                        let (a, b, c) = if primitive == PrimitiveType::Triangle {
                            (3 * k, 3 * k + 1, 3 * k + 2)
                        } else if k % 2 == 0 {
                            (k, k + 1, k + 2)
                        } else {
                            (k + 1, k, k + 2)
                        };
                        let first = if primitive == PrimitiveType::Triangle { a } else { k };
                        let tri = [verts[a].clone(), verts[b].clone(), verts[c].clone()];
                        // the first vertex of the triangle gives flat inputs, also for the pieces of a clipped one
                        let provoking = verts[first].clone();
                        let pieces = clip_triangle(&tri, fixed.depth_clip);
                        if fixed.fill_mode == TriangleFillMode::Lines {
                            // the edges of the triangle, if it is not culled
                            let Some(front) = pieces.first().and_then(|p| facing(p, fixed)) else { continue };
                            for (i, j) in [(0, 1), (1, 2), (2, 0)] {
                                let line = [tri[i].clone(), tri[j].clone()];
                                if let Some(clipped) = clip_line(&line, fixed.depth_clip) {
                                    rasterize_line(&clipped, &provoking, primitive_id, front, fs, targets, fixed)?;
                                }
                            }
                        } else {
                            for piece in pieces {
                                rasterize(&piece, &provoking, primitive_id, fs, targets, fixed)?;
                            }
                        }
                        primitive_id = primitive_id.wrapping_add(1);
                    }
                }
                PrimitiveType::Line | PrimitiveType::LineStrip => {
                    let count = if primitive == PrimitiveType::Line { verts.len() / 2 } else { verts.len().saturating_sub(1) };
                    for k in 0..count {
                        let a = if primitive == PrimitiveType::Line { 2 * k } else { k };
                        let line = [verts[a].clone(), verts[a + 1].clone()];
                        if let Some(clipped) = clip_line(&line, fixed.depth_clip) {
                            rasterize_line(&clipped, &line[0], primitive_id, true, fs, targets, fixed)?;
                        }
                        primitive_id = primitive_id.wrapping_add(1);
                    }
                }
            }
        }
    }
    Ok(())
}

/// Whether a triangle faces the front, or `None` if it has no area or is culled.
fn facing(tri: &[Vertex; 3], fixed: &Fixed) -> Option<bool> {
    let p: [[f32; 2]; 3] = std::array::from_fn(|i| {
        let [x, y, _, w] = tri[i].position;
        [x / w, -y / w]
    });
    let area = (p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[1][1] - p[0][1]) * (p[2][0] - p[0][0]);
    let front = (area > 0.0) == (fixed.winding == Winding::Clockwise);
    let culled = match fixed.cull {
        CullMode::Front => front,
        CullMode::Back => !front,
        CullMode::None => false,
    };
    (area != 0.0 && !culled).then_some(front)
}

/// A line cut at the near plane and at `w = 0`, or `None` if nothing of it is left.
fn clip_line(line: &[Vertex; 2], mode: DepthClipMode) -> Option<[Vertex; 2]> {
    const MIN_W: f32 = 1e-6;
    let near: fn(&Vertex) -> f32 = match mode {
        DepthClipMode::Clip => |v| v.position[2],
        DepthClipMode::Clamp => |_| 1.0,
    };
    let planes: [fn(&Vertex) -> f32; 2] = [near, |v| v.position[3] - MIN_W];
    let mut l = line.clone();
    for f in planes {
        let (da, db) = (f(&l[0]), f(&l[1]));
        match (da >= 0.0, db >= 0.0) {
            (true, true) => {}
            (false, false) => return None,
            (true, false) => l[1] = lerp_vertex(&l[0], &l[1], da / (da - db)),
            (false, true) => l[0] = lerp_vertex(&l[0], &l[1], da / (da - db)),
        }
    }
    Some(l)
}

/// Draw a point: the pixels whose centres are inside a square of `[[point_size]]` pixels (1 to
/// 511) around the vertex. A point whose centre is outside the depth range is dropped as a whole.
/// Fragments run in 2x2 blocks, so derivatives of `[[point_coord]]` work.
fn rasterize_point(v: &Vertex, primitive_id: u32, fs: &mut StageInput, targets: &mut Targets, fixed: &Fixed) -> Res<()> {
    let w = v.position[3];
    if !v.position.iter().all(|c| c.is_finite()) || w <= 0.0 || v.point_size.is_nan() {
        return Ok(());
    }
    let z = v.position[2] / w;
    if fixed.depth_clip == DepthClipMode::Clip && !(0.0..=1.0).contains(&z) {
        return Ok(());
    }
    let z = z.clamp(0.0, 1.0);
    let (width, height) = (targets.width, targets.height);
    let vp = fixed.viewport.unwrap_or(Viewport { origin_x: 0.0, origin_y: 0.0, width: f64::from(width), height: f64::from(height), znear: 0.0, zfar: 1.0 });
    let size = f64::from(v.point_size.clamp(1.0, 511.0));
    let left = vp.origin_x + (f64::from(v.position[0] / w) + 1.0) * 0.5 * vp.width - size * 0.5;
    let top = vp.origin_y + (1.0 - f64::from(v.position[1] / w)) * 0.5 * vp.height - size * 0.5;
    let [sx, sy, win_x1, win_y1] = window(fixed, width, height);
    let x0 = (left - 0.5).ceil().max(f64::from(sx)) as i64;
    let x1 = ((left + size - 0.5).ceil() as i64).min(i64::from(win_x1));
    let y0 = (top - 0.5).ceil().max(f64::from(sy)) as i64;
    let y1 = ((top + size - 0.5).ceil() as i64).min(i64::from(win_y1));
    if x0 >= x1 || y0 >= y1 {
        return Ok(());
    }
    let inputs = gather_inputs(fs, [v, v, v], v)?;
    let mut varyings = Vec::new();
    for (_, _, flat) in &inputs {
        varyings.push((*flat).clone());
    }
    let zw = (vp.znear + f64::from(z) * (vp.zfar - vp.znear)) as f32;
    let all = (1u8 << sample_positions(fixed.sample_count).len()) - 1;
    for qy in ((y0 & !1)..y1).step_by(2) {
        for qx in ((x0 & !1)..x1).step_by(2) {
            let at: [(i64, i64); 4] = [(qx, qy), (qx + 1, qy), (qx, qy + 1), (qx + 1, qy + 1)];
            let inside = at.map(|(x, y)| x >= x0 && x < x1 && y >= y0 && y < y1);
            let ctxs: [ThreadCtx; 4] = std::array::from_fn(|n| {
                let (x, y) = at[n];
                ThreadCtx {
                    frag_coord: [x as f32 + 0.5, y as f32 + 0.5, zw, 1.0 / w],
                    point_coord: [((x as f64 + 0.5 - left) / size) as f32, ((y as f64 + 0.5 - top) / size) as f32],
                    varyings: varyings.clone(),
                    front_facing: true,
                    primitive_id,
                    buffer_offsets: fs.offsets.clone(),
                    helper: !inside[n],
                    ..Default::default()
                }
            });
            let pixels = at.map(|(x, y)| (x as u32, y as u32));
            let covered = inside.map(|i| if i { all } else { 0 });
            shade_quad(pixels, covered, [[zw; 4]; 4], &ctxs, fs, targets, fixed)?;
        }
    }
    Ok(())
}

/// The pixels that may be written, as (x0, y0, x1, y1): inside the scissor rectangle, inside the
/// targets, and with their centres inside the viewport.
fn window(fixed: &Fixed, width: u32, height: u32) -> [u32; 4] {
    let [sx, sy, sw, sh] = fixed.scissor.unwrap_or([0, 0, width, height]);
    let (mut x0, mut y0) = (sx.min(width), sy.min(height));
    let (mut x1, mut y1) = (sx.saturating_add(sw).min(width), sy.saturating_add(sh).min(height));
    if let Some(vp) = fixed.viewport {
        let span = |origin: f64, size: f64, lo: u32, hi: u32| {
            let (a, b) = (origin.min(origin + size), origin.max(origin + size));
            let first = (a - 0.5).ceil().clamp(f64::from(lo), f64::from(hi)) as u32;
            let end = (b - 0.5).ceil().clamp(f64::from(first), f64::from(hi)) as u32;
            (first, end)
        };
        (x0, x1) = span(vp.origin_x, vp.width, x0, x1);
        (y0, y1) = span(vp.origin_y, vp.height, y0, y1);
    }
    [x0, y0, x1, y1]
}

/// Draw a one-pixel-wide line. Metal does not publish its line rules, so this uses plain ones: walk
/// the longer direction, and for each pixel centre in `[start, end)` along it light the pixel the
/// line passes through (the one that holds the line's position there). A strip therefore lights each
/// shared end once, and a line never lights more than one pixel per step along its major axis.
/// Fragments of a line are not part of a 2x2 block with real neighbours, so derivatives in the
/// fragment function are zero.
fn rasterize_line(line: &[Vertex; 2], provoking: &Vertex, primitive_id: u32, front_facing: bool, fs: &mut StageInput, targets: &mut Targets, fixed: &Fixed) -> Res<()> {
    if line.iter().any(|v| !v.position.iter().all(|c| c.is_finite()) || v.position[3] <= 0.0) {
        return err("a line has a vertex that is not finite");
    }
    let (width, height) = (targets.width, targets.height);
    let vp = fixed.viewport.unwrap_or(Viewport { origin_x: 0.0, origin_y: 0.0, width: f64::from(width), height: f64::from(height), znear: 0.0, zfar: 1.0 });
    let p: [[f64; 2]; 2] = std::array::from_fn(|i| {
        let [x, y, _, w] = line[i].position.map(f64::from);
        [vp.origin_x + (x / w + 1.0) * 0.5 * vp.width, vp.origin_y + (1.0 - y / w) * 0.5 * vp.height]
    });
    let (dx, dy) = (p[1][0] - p[0][0], p[1][1] - p[0][1]);
    if dx == 0.0 && dy == 0.0 {
        return Ok(());
    }
    let inputs = gather_inputs(fs, [&line[0], &line[1], &line[1]], provoking)?;
    // major axis 0 is x, 1 is y
    let major = if dx.abs() >= dy.abs() { 0 } else { 1 };
    let minor = 1 - major;
    let [sx, sy, win_x1, win_y1] = window(fixed, width, height);
    let range = |axis: usize| if axis == 0 { (f64::from(sx), f64::from(win_x1)) } else { (f64::from(sy), f64::from(win_y1)) };
    let (m0, m1) = (p[0][major], p[1][major]);
    let (lo, hi) = (m0.min(m1), m0.max(m1));
    let (major_lo, major_hi) = range(major);
    let (minor_lo, minor_hi) = range(minor);
    // the pixel centres c + 0.5 in [lo, hi), inside the window
    let first = (lo - 0.5).ceil().max(major_lo);
    let last = ((hi - 0.5).ceil() - 1.0).min(major_hi - 1.0);
    if last < first {
        return Ok(());
    }
    let mut c = first as i64;
    while c <= last as i64 {
        let centre = c as f64 + 0.5;
        let t = (centre - m0) / (m1 - m0);
        let at = p[0][minor] + t * (p[1][minor] - p[0][minor]);
        let cell = at.floor();
        c += 1;
        if cell < minor_lo || cell >= minor_hi {
            continue;
        }
        let (a, b) = (c - 1, cell as i64);
        let (px, py) = if major == 0 { (a as u32, b as u32) } else { (b as u32, a as u32) };
        // window-space weights, and the perspective-correct ones
        let t = t as f32;
        let l = [1.0 - t, t, 0.0];
        let (w0, w1) = (line[0].position[3], line[1].position[3]);
        let z = l[0] * line[0].position[2] / w0 + l[1] * line[1].position[2] / w1;
        if fixed.depth_clip == DepthClipMode::Clip && !(0.0..=1.0).contains(&z) {
            continue;
        }
        let z = z.clamp(0.0, 1.0);
        let inv_w = l[0] / w0 + l[1] / w1;
        let perspective = [l[0] / w0 / inv_w, l[1] / w1 / inv_w, 0.0];
        let zw = (vp.znear + f64::from(z) * (vp.zfar - vp.znear)) as f32;
        let mut varyings = Vec::new();
        for (mode, v, flat) in &inputs {
            varyings.push(match mode {
                Interpolation::Perspective => blend(*v, perspective)?,
                Interpolation::Linear => blend(*v, l)?,
                Interpolation::Flat => (*flat).clone(),
            });
        }
        let ctx = ThreadCtx {
            frag_coord: [px as f32 + 0.5, py as f32 + 0.5, zw, inv_w],
            varyings,
            front_facing,
            primitive_id,
            buffer_offsets: fs.offsets.clone(),
            ..Default::default()
        };
        // the pixel and three copies of it that only help the quad run: no derivatives
        let mut ctxs: [ThreadCtx; 4] = std::array::from_fn(|_| ctx.clone());
        for helper in &mut ctxs[1..] {
            helper.helper = true;
        }
        // a line covers every sample of its pixel
        let all = (1u8 << sample_positions(fixed.sample_count).len()) - 1;
        shade_quad([(px, py); 4], [all, 0, 0, 0], [[zw; 4]; 4], &ctxs, fs, targets, fixed)?;
    }
    Ok(())
}

/// How a fragment input is interpolated, the values at the three corners, and the flat value.
type FragmentInput<'a> = (Interpolation, [&'a Val; 3], &'a Val);

/// The fragment function's inputs, in the order it declares them, taken from the vertices of a
/// primitive (a line passes its second vertex twice: its third weight is always zero).
fn gather_inputs<'a>(fs: &StageInput, corners: [&'a Vertex; 3], provoking: &'a Vertex) -> Res<Vec<FragmentInput<'a>>> {
    let mut inputs = Vec::new();
    for item in fs.entry.inputs.iter().filter(|i| i.kind() == Some("air.fragment_input")) {
        let name = link_name(item)?;
        let mode = if item.has("air.flat") {
            Interpolation::Flat
        } else if item.has("air.no_perspective") {
            Interpolation::Linear
        } else {
            Interpolation::Perspective
        };
        let missing = || ExecError(format!("the vertex function does not write '{name}'"));
        let mut values = Vec::new();
        for v in corners {
            values.push(v.varyings.get(name).ok_or_else(missing)?);
        }
        let flat = provoking.varyings.get(name).ok_or_else(missing)?;
        inputs.push((mode, [values[0], values[1], values[2]], flat));
    }
    Ok(inputs)
}

/// Run the fragment function on one 2x2 block and write what it produces: the depth test, then
/// each colour attachment with its blending and write mask. `covered` says which of the four
/// pixels the primitive covers; the others only help with derivatives.
fn shade_quad(pixels: [(u32, u32); 4], covered: [u8; 4], depth: [[f32; 4]; 4], ctxs: &[ThreadCtx; 4], fs: &mut StageInput, targets: &mut Targets, fixed: &Fixed) -> Res<()> {
    if covered == [0; 4] {
        return Ok(());
    }
    let results = run_quad(fs.module, fs.entry, fs.bufs, ctxs)?;
    for (n, value) in results.into_iter().enumerate() {
        // `None` is a helper or a discarded pixel
        let Some(value) = value else { continue };
        let out = fragment_outputs(fs.entry, value)?;
        let (px, py) = (i64::from(pixels[n].0), i64::from(pixels[n].1));
        let clamped = fixed.depth_clip == DepthClipMode::Clamp;
        for sample in (0..4u32).filter(|s| covered[n] & (1 << s) != 0) {
            // stencil test, then depth test; the fragment function may have written its own depth
            let side = usize::from(!ctxs[n].front_facing);
            let stencil = match (fixed.stencil[side], targets.stencil.as_deref_mut()) {
                (Some(s), Some(buffer)) => Some((s, buffer.read_sample(sample, px, py)?[0] as u8, buffer)),
                _ => None,
            };
            let reference = fixed.stencil_reference[side] as u8;
            let stencil_passes = stencil.as_ref().map_or(true, |(s, stored, _)| {
                let mask = s.read_mask as u8;
                s.stencil_compare_function.passes(f32::from(reference & mask), f32::from(stored & mask))
            });
            let mut depth_passes = true;
            if let (true, Some((compare, write)), Some(depth_buffer)) = (stencil_passes, fixed.depth, targets.depth.as_deref_mut()) {
                let d = out.depth.unwrap_or(depth[n][sample as usize]).clamp(if clamped { 0.0 } else { f32::MIN }, if clamped { 1.0 } else { f32::MAX });
                depth_passes = compare.passes(d, depth_buffer.read_sample(sample, px, py)?[0]);
                if depth_passes && write {
                    depth_buffer.write_sample(sample, px, py, [d, 0.0, 0.0, 0.0])?;
                }
            }
            if let Some((s, stored, buffer)) = stencil {
                let op = if !stencil_passes {
                    s.stencil_failure_operation
                } else if !depth_passes {
                    s.depth_failure_operation
                } else {
                    s.depth_stencil_pass_operation
                };
                let mask = s.write_mask as u8;
                let value = (stored & !mask) | (op.apply(stored, reference) & mask);
                buffer.write_sample(sample, px, py, [f32::from(value), 0.0, 0.0, 0.0])?;
            }
            if !stencil_passes || !depth_passes {
                continue;
            }
            targets.samples_passed += 1;
            for (index, target) in targets.colors.iter_mut() {
                let Some(colour) = out.colors.get(index) else { continue };
                let c: Option<Vec<f32>> = colour.components().and_then(|c| c.iter().map(Val::as_f32).collect());
                match c.as_deref() {
                    Some(&[r, g, b, a]) => {
                        let default = ColorState::default();
                        let state = fixed.colors.get(*index as usize).unwrap_or(&default);
                        write_color(target, sample, px, py, [r, g, b, a], state, fixed.blend_color)?
                    }
                    _ => return err("the colour output must be a float4 or half4"),
                }
            }
        }
    }
    Ok(())
}

fn rasterize(tri: &[Vertex; 3], provoking: &Vertex, primitive_id: u32, fs: &mut StageInput, targets: &mut Targets, fixed: &Fixed) -> Res<()> {
    if tri.iter().any(|v| !v.position.iter().all(|c| c.is_finite()) || v.position[3] <= 0.0) {
        return err("a triangle has a vertex that is not finite");
    }
    let (width, height) = (targets.width, targets.height);
    let vp = fixed.viewport.unwrap_or(Viewport { origin_x: 0.0, origin_y: 0.0, width: f64::from(width), height: f64::from(height), znear: 0.0, zfar: 1.0 });
    // window coordinates, y pointing down
    let p: [[f64; 2]; 3] = std::array::from_fn(|i| {
        let [x, y, _, w] = tri[i].position.map(f64::from);
        [vp.origin_x + (x / w + 1.0) * 0.5 * vp.width, vp.origin_y + (1.0 - y / w) * 0.5 * vp.height]
    });
    let area = (p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[1][1] - p[0][1]) * (p[2][0] - p[0][0]);
    if area == 0.0 {
        return Ok(());
    }
    // y points down in window space, so a positive area is a clockwise triangle on the screen
    let front_facing = (area > 0.0) == (fixed.winding == Winding::Clockwise);
    match fixed.cull {
        CullMode::Front if front_facing => return Ok(()),
        CullMode::Back if !front_facing => return Ok(()),
        _ => {}
    }

    let inputs = gather_inputs(fs, [&tri[0], &tri[1], &tri[2]], provoking)?;

    // the edge opposite vertex i, evaluated at a point: >= 0 inside
    let sign = area.signum();
    let edge = |i: usize, x: f64, y: f64| {
        let (a, b) = (p[(i + 1) % 3], p[(i + 2) % 3]);
        let (dx, dy) = ((b[0] - a[0]) * sign, (b[1] - a[1]) * sign);
        let value = dx * (y - a[1]) - dy * (x - a[0]);
        // top-left rule: a pixel centre on an edge belongs to only one side
        let top_left = dy < 0.0 || (dy == 0.0 && dx > 0.0);
        (value, value > 0.0 || (value == 0.0 && top_left))
    };

    // the pixels the scissor rectangle lets through
    let [sx, sy, win_x1, win_y1] = window(fixed, width, height);
    let bound = |k: usize| {
        let low = p.iter().map(|v| v[k]).fold(f64::INFINITY, f64::min);
        let high = p.iter().map(|v| v[k]).fold(f64::NEG_INFINITY, f64::max);
        let (lo, hi) = if k == 0 { (sx, win_x1) } else { (sy, win_y1) };
        (low.floor().clamp(f64::from(lo), f64::from(hi)) as u32, high.ceil().clamp(f64::from(lo), f64::from(hi)) as u32)
    };
    let ((x0, x1), (y0, y1)) = (bound(0), bound(1));

    let samples = sample_positions(fixed.sample_count);
    // depth bias: a constant in units of the float depth's precision, plus the slope
    let bias = {
        let [constant, slope_scale, clamp] = fixed.depth_bias;
        // the depth that is stored: after the viewport
        let z = |i: usize| vp.znear + f64::from(tri[i].position[2] / tri[i].position[3]) * (vp.zfar - vp.znear);
        let (z1, z2) = (z(1) - z(0), z(2) - z(0));
        let dzdx = (z1 * (p[2][1] - p[0][1]) - z2 * (p[1][1] - p[0][1])) / area;
        let dzdy = (z2 * (p[1][0] - p[0][0]) - z1 * (p[2][0] - p[0][0])) / area;
        let largest = (0..3).map(|i| z(i).abs() as f32).fold(0.0, f32::max);
        let exponent = ((largest.to_bits() >> 23) & 0xff) as i32 - 127;
        let bias = constant * 2f32.powi(exponent - 23) + slope_scale * dzdx.abs().max(dzdy.abs()) as f32;
        if clamp > 0.0 {
            bias.min(clamp)
        } else if clamp < 0.0 {
            bias.max(clamp)
        } else {
            bias
        }
    };

    // shade in 2x2 blocks; uncovered pixels of a block only help with derivatives
    for by in (y0 & !1..y1).step_by(2) {
        for bx in (x0 & !1..x1).step_by(2) {
            let pixels = [(bx, by), (bx + 1, by), (bx, by + 1), (bx + 1, by + 1)];
            let mut covered = [0u8; 4];
            let mut depth = [[0.0f32; 4]; 4];
            let ctxs: [ThreadCtx; 4] = {
                let mut out: [ThreadCtx; 4] = Default::default();
                for (n, &(px, py)) in pixels.iter().enumerate() {
                    let (x, y) = (f64::from(px) + 0.5, f64::from(py) + 0.5);
                    let edges = [edge(0, x, y), edge(1, x, y), edge(2, x, y)];
                    // barycentric weights in window space
                    let l: [f32; 3] = std::array::from_fn(|i| (edges[i].0 / area.abs()) as f32);
                    let z: f32 = (0..3).map(|i| l[i] * tri[i].position[2] / tri[i].position[3]).sum();
                    let inv_w: f32 = (0..3).map(|i| l[i] / tri[i].position[3]).sum();
                    let perspective: [f32; 3] = std::array::from_fn(|i| l[i] / tri[i].position[3] / inv_w);
                    let in_window = px >= sx && px < win_x1 && py >= sy && py < win_y1;
                    // coverage and depth are per sample; the shader runs once, at the centre
                    for (s, at) in samples.iter().enumerate() {
                        let (x, y) = (f64::from(px) + at[0], f64::from(py) + at[1]);
                        let e = [edge(0, x, y), edge(1, x, y), edge(2, x, y)];
                        let z: f32 = (0..3).map(|i| (e[i].0 / area.abs()) as f32 * tri[i].position[2] / tri[i].position[3]).sum();
                        let clamp = fixed.depth_clip == DepthClipMode::Clamp;
                        if in_window && e.iter().all(|e| e.1) && (clamp || (0.0..=1.0).contains(&z)) {
                            covered[n] |= 1 << s;
                        }
                        // the viewport maps 0..1 to its depth range
                        let zw = (vp.znear + f64::from(z.clamp(0.0, 1.0)) * (vp.zfar - vp.znear)) as f32;
                        depth[n][s] = if fixed.depth_bias == [0.0; 3] { zw } else { (zw + bias).clamp(0.0, 1.0) };
                    }
                    let zw = (vp.znear + f64::from(z.clamp(0.0, 1.0)) * (vp.zfar - vp.znear)) as f32;
                    let mut varyings = Vec::new();
                    for (mode, v, flat) in &inputs {
                        varyings.push(match mode {
                            Interpolation::Perspective => blend(*v, perspective)?,
                            Interpolation::Linear => blend(*v, l)?,
                            Interpolation::Flat => (*flat).clone(),
                        });
                    }
                    out[n] = ThreadCtx {
                        frag_coord: [x as f32, y as f32, zw, inv_w],
                        varyings,
                        front_facing,
                        primitive_id,
                        buffer_offsets: fs.offsets.clone(),
                        ..Default::default()
                    };
                }
                for (ctx, c) in out.iter_mut().zip(covered) {
                    ctx.helper = c == 0;
                }
                out
            };
            shade_quad(pixels, covered, depth, &ctxs, fs, targets, fixed)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::TexelFormat;
    use crate::metallib::Library;

    #[test]
    fn a_fixed_point_target_clamps_the_source_before_it_is_blended() {
        let target = |format, data| TextureData { format, width: 1, height: 1, layers: 1, levels: 1, data };
        let state = ColorState {
            blending_enabled: true,
            source_rgb_blend_factor: BlendFactor::One,
            destination_rgb_blend_factor: BlendFactor::One,
            rgb_blend_operation: BlendOperation::Subtract,
            ..Default::default()
        };
        // source red 2.0 minus destination red 128/255. In an 8-bit target the source is clamped to 1.0
        // first, so the result is 127/255 (unclamped it would be 1.5, stored as 255)
        let mut t = target(TexelFormat::Rgba8Unorm, vec![128, 0, 0, 255]);
        write_color(&mut t, 0, 0, 0, [2.0, 0.0, 0.0, 1.0], &state, [0.0; 4]).unwrap();
        assert_eq!(t.data[0], 127);
        // in a float target nothing is clamped: 2.0 - 128/255
        let bytes: Vec<u8> = [128.0f32 / 255.0, 0.0, 0.0, 1.0].iter().flat_map(|f| f.to_le_bytes()).collect();
        let mut f = target(TexelFormat::Rgba32Float, bytes);
        write_color(&mut f, 0, 0, 0, [2.0, 0.0, 0.0, 1.0], &state, [0.0; 4]).unwrap();
        let red = f32::from_le_bytes(f.data[..4].try_into().unwrap());
        assert!((red - (2.0 - 128.0 / 255.0)).abs() < 1e-6, "{red}");
    }

    /// The sample shaders have no vertex colours that differ, so the vertices are made by hand.
    #[test]
    fn interpolates_with_perspective() {
        let lib = Library::parse(include_bytes!("../tests/data/samples/01_triangle.metallib")).unwrap();
        let f = lib.functions.iter().find(|f| f.name == "fs").unwrap();
        let module = Module::from_bitcode(lib.bitcode(f).unwrap()).unwrap();
        let entry = module.entry_points().remove(0);
        let name = link_name(entry.inputs.iter().find(|i| i.kind() == Some("air.fragment_input")).unwrap()).unwrap().to_string();
        let vertex = |position, colour| Vertex { position, varyings: HashMap::from([(name.clone(), Val::float4(colour))]), point_size: 1.0 };
        // covers the whole target; the second vertex is three times further away
        let tri = [
            vertex([-1.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]),
            vertex([9.0, 3.0, 0.0, 3.0], [1.0, 0.0, 0.0, 1.0]),
            vertex([-1.0, -3.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]),
        ];
        let mut target = TextureData { format: TexelFormat::Rgba32Float, width: 2, height: 2, layers: 1, levels: 1, data: vec![0; 64] };
        let (mut bufs, offsets) = (BufferSpace::default(), HashMap::new());
        let mut fs = StageInput { module: &module, entry: &entry, bufs: &mut bufs, offsets: &offsets, vertex_descriptor: None };
        let mut targets = Targets { colors: vec![(0, &mut target)], depth: None, stencil: None, width: 2, height: 2, samples_passed: 0 };
        rasterize(&tri, &tri[0].clone(), 0, &mut fs, &mut targets, &Fixed::default()).unwrap();
        let channel = |i: usize| f32::from_le_bytes(target.data[i * 4..i * 4 + 4].try_into().unwrap());
        assert!((channel(0) - 1.0 / 22.0).abs() < 1e-6, "red {}", channel(0));
        assert!((channel(1) - 3.0 / 22.0).abs() < 1e-6, "green {}", channel(1));
    }
}
