//! Software rasterizer: filled triangle lists into colour targets and a depth buffer.
//!
//! Follows Metal's defaults: the viewport covers the target, no face is culled,
//! clockwise triangles are front facing, pixels are sampled at their centres
//! with the top-left rule, and depth outside 0..1 is clipped. Triangles are
//! clipped against the near plane (and w > 0) before they are drawn, so they
//! can reach behind the camera. There is no blending or multisampling.

use crate::cpu::{fragment_outputs, run_function, run_quad, BufferSpace, ExecError, Res, TextureData, ThreadCtx, Val};
use crate::ir::{EntryPoint, IoItem, Module};
use std::collections::HashMap;

/// One shader stage of a draw.
pub struct StageInput<'a> {
    pub module: &'a Module,
    pub entry: &'a EntryPoint,
    pub bufs: &'a mut BufferSpace,
    pub offsets: &'a HashMap<u32, i64>,
}

/// What the vertex function produced for one vertex.
#[derive(Clone)]
struct Vertex {
    position: [f32; 4],
    varyings: HashMap<String, Val>,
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
}

impl Default for Fixed {
    fn default() -> Fixed {
        Fixed { cull: CullMode::None, winding: Winding::Clockwise, viewport: None, scissor: None, depth: None }
    }
}

/// What a draw writes into. Colour attachments are numbered like the fragment function's `[[color(n)]]`.
pub struct Targets<'a> {
    pub colors: Vec<(u32, &'a mut TextureData)>,
    pub depth: Option<&'a mut TextureData>,
    pub width: u32,
    pub height: u32,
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

fn shade_vertex(stage: &mut StageInput, id: u32, instance: u32) -> Res<Vertex> {
    let ctx = ThreadCtx { vertex_id: id, instance_id: instance, buffer_offsets: stage.offsets.clone(), ..Default::default() };
    let value = run_function(stage.module, stage.entry, stage.bufs, &ctx)?.ok_or_else(|| ExecError("the vertex function returned nothing".into()))?;
    let values = match value {
        Val::Agg(items) => items,
        v => vec![v],
    };
    if values.len() != stage.entry.outputs.len() {
        return err("returned value does not match the shader outputs");
    }
    let mut position = None;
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
            // only points have a size
            Some("air.point_size") => {}
            other => return err(format!("vertex output '{}' is not supported yet", other.unwrap_or(""))),
        }
    }
    let position = position.ok_or_else(|| ExecError("the vertex function has no position".into()))?;
    Ok(Vertex { position, varyings })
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
    Vertex { position, varyings }
}

/// Cut a triangle at the near plane (z >= 0) and at w > 0, so that every vertex can be divided by w.
/// The result is a fan of triangles (empty when nothing is left).
fn clip_triangle(tri: &[Vertex; 3]) -> Vec<[Vertex; 3]> {
    const MIN_W: f32 = 1e-6;
    let planes: [fn(&Vertex) -> f32; 2] = [|v| v.position[2], |v| v.position[3] - MIN_W];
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
    for instance in 0..instances {
        // an incomplete last triangle is ignored
        let mut first = start;
        while end - first >= 3 {
            let tri = [shade_vertex(vs, first, instance)?, shade_vertex(vs, first + 1, instance)?, shade_vertex(vs, first + 2, instance)?];
            let primitive_id = (first - start) / 3;
            // the first vertex of the triangle gives flat inputs, also for the pieces of a clipped one
            let provoking = tri[0].clone();
            for piece in clip_triangle(&tri) {
                rasterize(&piece, &provoking, primitive_id, fs, targets, fixed)?;
            }
            first += 3;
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

    // the fragment function's inputs, in the order it declares them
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
        let mut values = Vec::new();
        for v in tri {
            values.push(v.varyings.get(name).ok_or_else(|| ExecError(format!("the vertex function does not write '{name}'")))?);
        }
        let flat = provoking.varyings.get(name).ok_or_else(|| ExecError(format!("the vertex function does not write '{name}'")))?;
        inputs.push((mode, [values[0], values[1], values[2]], flat));
    }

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
    let [sx, sy, sw, sh] = fixed.scissor.unwrap_or([0, 0, width, height]);
    let (win_x1, win_y1) = (sx.saturating_add(sw).min(width), sy.saturating_add(sh).min(height));
    let bound = |k: usize| {
        let low = p.iter().map(|v| v[k]).fold(f64::INFINITY, f64::min);
        let high = p.iter().map(|v| v[k]).fold(f64::NEG_INFINITY, f64::max);
        let (lo, hi) = if k == 0 { (sx, win_x1) } else { (sy, win_y1) };
        (low.floor().clamp(f64::from(lo), f64::from(hi)) as u32, high.ceil().clamp(f64::from(lo), f64::from(hi)) as u32)
    };
    let ((x0, x1), (y0, y1)) = (bound(0), bound(1));

    // shade in 2x2 blocks; uncovered pixels of a block only help with derivatives
    for by in (y0 & !1..y1).step_by(2) {
        for bx in (x0 & !1..x1).step_by(2) {
            let pixels = [(bx, by), (bx + 1, by), (bx, by + 1), (bx + 1, by + 1)];
            let mut covered = [false; 4];
            let mut depth = [0.0f32; 4];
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
                    covered[n] = in_window && edges.iter().all(|e| e.1) && (0.0..=1.0).contains(&z);
                    // the viewport maps 0..1 to its depth range
                    let zw = (vp.znear + f64::from(z) * (vp.zfar - vp.znear)) as f32;
                    depth[n] = zw;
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
                    ctx.helper = !c;
                }
                out
            };
            if !covered.contains(&true) {
                continue;
            }
            let results = run_quad(fs.module, fs.entry, fs.bufs, &ctxs)?;
            for (n, value) in results.into_iter().enumerate() {
                // `None` is a helper or a discarded pixel
                let Some(value) = value else { continue };
                let out = fragment_outputs(fs.entry, value)?;
                let (px, py) = (i64::from(pixels[n].0), i64::from(pixels[n].1));
                // depth test: the fragment function may have written its own depth
                if let (Some((compare, write)), Some(depth_buffer)) = (fixed.depth, targets.depth.as_deref_mut()) {
                    let d = out.depth.unwrap_or(depth[n]);
                    if !compare.passes(d, depth_buffer.read(px, py)?[0]) {
                        continue;
                    }
                    if write {
                        depth_buffer.write(px, py, [d, 0.0, 0.0, 0.0])?;
                    }
                }
                for (index, target) in targets.colors.iter_mut() {
                    let Some(colour) = out.colors.get(index) else { continue };
                    let c: Option<Vec<f32>> = colour.components().and_then(|c| c.iter().map(Val::as_f32).collect());
                    match c.as_deref() {
                        Some(&[r, g, b, a]) => target.write(px, py, [r, g, b, a])?,
                        _ => return err("the colour output must be a float4 or half4"),
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::TexelFormat;
    use crate::metallib::Library;

    /// The sample shaders have no vertex colours that differ, so the vertices are made by hand.
    #[test]
    fn interpolates_with_perspective() {
        let lib = Library::parse(include_bytes!("../tests/data/samples/01_triangle.metallib")).unwrap();
        let f = lib.functions.iter().find(|f| f.name == "fs").unwrap();
        let module = Module::from_bitcode(lib.bitcode(f).unwrap()).unwrap();
        let entry = module.entry_points().remove(0);
        let name = link_name(entry.inputs.iter().find(|i| i.kind() == Some("air.fragment_input")).unwrap()).unwrap().to_string();
        let vertex = |position, colour| Vertex { position, varyings: HashMap::from([(name.clone(), Val::float4(colour))]) };
        // covers the whole target; the second vertex is three times further away
        let tri = [
            vertex([-1.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]),
            vertex([9.0, 3.0, 0.0, 3.0], [1.0, 0.0, 0.0, 1.0]),
            vertex([-1.0, -3.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]),
        ];
        let mut target = TextureData { format: TexelFormat::Rgba32Float, width: 2, height: 2, layers: 1, levels: 1, data: vec![0; 64] };
        let (mut bufs, offsets) = (BufferSpace::default(), HashMap::new());
        let mut fs = StageInput { module: &module, entry: &entry, bufs: &mut bufs, offsets: &offsets };
        let mut targets = Targets { colors: vec![(0, &mut target)], depth: None, width: 2, height: 2 };
        rasterize(&tri, &tri[0].clone(), 0, &mut fs, &mut targets, &Fixed::default()).unwrap();
        let channel = |i: usize| f32::from_le_bytes(target.data[i * 4..i * 4 + 4].try_into().unwrap());
        assert!((channel(0) - 1.0 / 22.0).abs() < 1e-6, "red {}", channel(0));
        assert!((channel(1) - 3.0 / 22.0).abs() < 1e-6, "green {}", channel(1));
    }
}
