//! Software rasterizer: filled triangle lists into one colour target.
//!
//! Follows Metal's defaults: the viewport covers the target, no face is culled,
//! clockwise triangles are front facing, pixels are sampled at their centres
//! with the top-left rule, and depth outside 0..1 is clipped. There is no depth
//! test, blending or multisampling, and triangles that reach behind the camera
//! (w <= 0) are an error because clipping is not written yet.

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
struct Vertex {
    position: [f32; 4],
    varyings: HashMap<String, Val>,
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

fn shade_vertex(stage: &mut StageInput, id: u32) -> Res<Vertex> {
    let ctx = ThreadCtx { vertex_id: id, buffer_offsets: stage.offsets.clone(), ..Default::default() };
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

/// Run the vertex function for `count` vertices and draw each group of three as a triangle.
pub fn draw_triangles(vs: &mut StageInput, fs: &mut StageInput, target: &mut TextureData, start: u32, count: u32) -> Res<()> {
    let end = start.checked_add(count).ok_or_else(|| ExecError("vertex range is too large".into()))?;
    // an incomplete last triangle is ignored
    let mut first = start;
    while end - first >= 3 {
        let tri = [shade_vertex(vs, first)?, shade_vertex(vs, first + 1)?, shade_vertex(vs, first + 2)?];
        rasterize(&tri, (first - start) / 3, fs, target)?;
        first += 3;
    }
    Ok(())
}

fn rasterize(tri: &[Vertex; 3], primitive_id: u32, fs: &mut StageInput, target: &mut TextureData) -> Res<()> {
    if tri.iter().any(|v| !v.position.iter().all(|c| c.is_finite()) || v.position[3] <= 0.0) {
        return err("a triangle reaches behind the camera; clipping is not supported yet");
    }
    let (width, height) = (target.width, target.height);
    // window coordinates, y pointing down
    let p: [[f64; 2]; 3] = std::array::from_fn(|i| {
        let [x, y, _, w] = tri[i].position.map(f64::from);
        [(x / w + 1.0) * 0.5 * f64::from(width), (1.0 - y / w) * 0.5 * f64::from(height)]
    });
    let area = (p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[1][1] - p[0][1]) * (p[2][0] - p[0][0]);
    if area == 0.0 {
        return Ok(());
    }
    let front_facing = area > 0.0;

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
        inputs.push((mode, [values[0], values[1], values[2]]));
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

    let bound = |k: usize| {
        let low = p.iter().map(|v| v[k]).fold(f64::INFINITY, f64::min);
        let high = p.iter().map(|v| v[k]).fold(f64::NEG_INFINITY, f64::max);
        let size = f64::from(if k == 0 { width } else { height });
        (low.floor().clamp(0.0, size) as u32, high.ceil().clamp(0.0, size) as u32)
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
                    covered[n] = px < width && py < height && edges.iter().all(|e| e.1) && (0.0..=1.0).contains(&z);
                    depth[n] = z;
                    let mut varyings = Vec::new();
                    for (mode, v) in &inputs {
                        varyings.push(match mode {
                            Interpolation::Perspective => blend(*v, perspective)?,
                            Interpolation::Linear => blend(*v, l)?,
                            Interpolation::Flat => v[0].clone(),
                        });
                    }
                    out[n] = ThreadCtx {
                        frag_coord: [x as f32, y as f32, z, inv_w],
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
                let Some(colour) = out.colors.get(&0) else { continue };
                let c: Option<Vec<f32>> = colour.components().and_then(|c| c.iter().map(Val::as_f32).collect());
                match c.as_deref() {
                    Some(&[r, g, b, a]) => target.write(i64::from(pixels[n].0), i64::from(pixels[n].1), [r, g, b, a])?,
                    _ => return err("the colour output must be a float4 or half4"),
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
        rasterize(&tri, 0, &mut fs, &mut target).unwrap();
        let channel = |i: usize| f32::from_le_bytes(target.data[i * 4..i * 4 + 4].try_into().unwrap());
        assert!((channel(0) - 1.0 / 22.0).abs() < 1e-6, "red {}", channel(0));
        assert!((channel(1) - 3.0 / 22.0).abs() < 1e-6, "green {}", channel(1));
    }
}
