//! Vertex descriptors: `[[stage_in]]` attributes read from vertex buffers (colours across a triangle and
//! a line, formats and the filler components, several buffers, offsets, step functions, errors).

use openmetal::runtime::*;

fn set_attribute(d: &mut VertexDescriptor, index: u32, format: VertexFormat, offset: usize, buffer_index: u32) {
    d.attributes.insert(index, VertexAttributeDescriptor { format, offset, buffer_index });
}

fn set_layout(d: &mut VertexDescriptor, buffer_index: u32, layout: VertexBufferLayoutDescriptor) {
    d.layouts.insert(buffer_index, layout);
}

const W: usize = 16;

struct Setup {
    device: Device,
    queue: CommandQueue,
    vs: Function,
    fs: Function,
}

fn setup() -> Setup {
    let device = Device::system_default();
    let lib = device.new_library_with_data(include_bytes!("data/samples/02_stage_in.metallib")).unwrap();
    let (vs, fs) = (lib.new_function("vs_main").unwrap(), lib.new_function("fs_main").unwrap());
    let queue = device.new_command_queue();
    Setup { device, queue, vs, fs }
}

fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// attribute 0 (float3 position) and 1 (float4 colour), interleaved: 28 bytes a vertex
fn interleaved() -> VertexDescriptor {
    let mut d = VertexDescriptor::default();
    set_attribute(&mut d, 0, VertexFormat::Float3, 0, 0);
    set_attribute(&mut d, 1, VertexFormat::Float4, 12, 0);
    set_layout(&mut d, 0, VertexBufferLayoutDescriptor { stride: 28, ..Default::default() });
    d
}

fn pipeline(s: &Setup, d: Option<VertexDescriptor>, colors: Vec<RenderPipelineColorAttachmentDescriptor>) -> Result<RenderPipelineState> {
    s.device.new_render_pipeline_state_with_descriptor(&RenderPipelineDescriptor {
        vertex_function: Some(s.vs.clone()),
        fragment_function: Some(s.fs.clone()),
        color_attachments: colors,
        vertex_descriptor: d,
        ..Default::default()
    })
}

/// Draw into a 16x16 float target cleared to zero and return it.
fn draw(s: &Setup, p: &RenderPipelineState, buffers: &[(u32, usize, Vec<u8>)], primitive: PrimitiveType, count: u32, instances: u32) -> Texture {
    let target = s.device.new_texture_2d(PixelFormat::Rgba32Float, W as u32, W as u32).unwrap();
    let cb = s.queue.new_command_buffer();
    let mut e = cb.new_render_command_encoder(&target, [0.0; 4]).unwrap();
    e.set_render_pipeline_state(p);
    for (index, offset, bytes) in buffers {
        let b = s.device.new_buffer_with_bytes(bytes, StorageMode::Shared).unwrap();
        e.set_vertex_buffer(&b, *offset, *index).unwrap();
    }
    e.draw_primitives_instanced(primitive, 0, count, instances).unwrap();
    e.end_encoding();
    cb.commit();
    cb.device().wait_until_idle();
    assert_eq!(cb.status(), CommandBufferStatus::Completed, "{:?}", cb.error());
    target
}

fn pixel(t: &Texture, x: usize, y: usize) -> [f32; 4] {
    let b = t.get_bytes();
    std::array::from_fn(|c| f32::from_le_bytes(b[((y * W + x) * 4 + c) * 4..][..4].try_into().unwrap()))
}

fn close(a: [f32; 4], b: [f32; 4]) {
    assert!(a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-5), "{a:?} != {b:?}");
}

/// NDC to window pixels of the 16x16 target
fn window(x: f32, y: f32) -> (f32, f32) {
    ((x + 1.0) * 8.0, (1.0 - y) * 8.0)
}

const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
const GREEN: [f32; 4] = [0.0, 1.0, 0.0, 1.0];
const BLUE: [f32; 4] = [0.0, 0.0, 1.0, 1.0];

#[test]
fn interleaved_attributes_are_interpolated_over_a_triangle() {
    let s = setup();
    let p = pipeline(&s, Some(interleaved()), vec![]).unwrap();
    let verts = [([-0.9f32, -0.9, 0.0], RED), ([0.9, -0.9, 0.0], GREEN), ([0.0, 0.9, 0.0], BLUE)];
    let bytes: Vec<u8> = verts.iter().flat_map(|(p, c)| f32s(p).into_iter().chain(f32s(c))).collect();
    let t = draw(&s, &p, &[(0, 0, bytes)], PrimitiveType::Triangle, 3, 1);
    // barycentric weights of a pixel centre; the target is far from the edges here
    let w: Vec<(f32, f32)> = verts.iter().map(|(p, _)| window(p[0], p[1])).collect();
    let area = (w[1].0 - w[0].0) * (w[2].1 - w[0].1) - (w[1].1 - w[0].1) * (w[2].0 - w[0].0);
    for (x, y) in [(8usize, 8usize), (4, 12), (12, 12), (8, 3), (7, 10)] {
        let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
        let l0 = ((w[1].0 - px) * (w[2].1 - py) - (w[1].1 - py) * (w[2].0 - px)) / area;
        let l1 = ((w[2].0 - px) * (w[0].1 - py) - (w[2].1 - py) * (w[0].0 - px)) / area;
        let l2 = 1.0 - l0 - l1;
        let want: [f32; 4] = std::array::from_fn(|c| l0 * RED[c] + l1 * GREEN[c] + l2 * BLUE[c]);
        assert!(l0 > 0.0 && l1 > 0.0 && l2 > 0.0, "({x}, {y}) is inside");
        close(pixel(&t, x, y), want);
    }
    assert_eq!(pixel(&t, 0, 0), [0.0; 4], "outside");
}

#[test]
fn per_vertex_colours_are_interpolated_along_a_line() {
    let s = setup();
    let p = pipeline(&s, Some(interleaved()), vec![]).unwrap();
    // a horizontal line from window x = 2 to x = 14, red to blue
    let bytes: Vec<u8> = [([-0.75f32, 0.0, 0.0], RED), ([0.75, 0.0, 0.0], BLUE)].iter().flat_map(|(p, c)| f32s(p).into_iter().chain(f32s(c))).collect();
    let t = draw(&s, &p, &[(0, 0, bytes)], PrimitiveType::Line, 2, 1);
    for x in 2..14usize {
        let u = (x as f32 + 0.5 - 2.0) / 12.0;
        close(pixel(&t, x, 8), [1.0 - u, 0.0, u, 1.0]);
    }
    assert_eq!(pixel(&t, 1, 8), [0.0; 4]);
    assert_eq!(pixel(&t, 14, 8), [0.0; 4]);
}

#[test]
fn attributes_can_come_from_different_buffers_and_formats() {
    let s = setup();
    // positions as float2 (the shader's float3 gets z = 0) in buffer 0, colours as uchar4 normalized in buffer 1
    let mut d = VertexDescriptor::default();
    set_attribute(&mut d, 0, VertexFormat::Float2, 0, 0);
    set_attribute(&mut d, 1, VertexFormat::UChar4Normalized, 0, 1);
    set_layout(&mut d, 0, VertexBufferLayoutDescriptor { stride: 8, ..Default::default() });
    set_layout(&mut d, 1, VertexBufferLayoutDescriptor { stride: 4, ..Default::default() });
    let p = pipeline(&s, Some(d), vec![]).unwrap();
    let pos = f32s(&[-0.9, -0.9, 0.9, -0.9, 0.0, 0.9]);
    let col = vec![255u8, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255];
    let t = draw(&s, &p, &[(0, 0, pos), (1, 0, col)], PrimitiveType::Triangle, 3, 1);
    close(pixel(&t, 8, 8), RED);
    // a colour from three floats: the alpha the shader asks for is filled in as 1
    let mut d = interleaved();
    set_attribute(&mut d, 1, VertexFormat::Float3, 12, 0);
    set_layout(&mut d, 0, VertexBufferLayoutDescriptor { stride: 24, ..Default::default() });
    let p = pipeline(&s, Some(d), vec![]).unwrap();
    let bytes: Vec<u8> = [[-0.9f32, -0.9, 0.0], [0.9, -0.9, 0.0], [0.0, 0.9, 0.0]].iter().flat_map(|p| f32s(p).into_iter().chain(f32s(&[0.25, 0.5, 0.75]))).collect();
    let t = draw(&s, &p, &[(0, 0, bytes)], PrimitiveType::Triangle, 3, 1);
    close(pixel(&t, 8, 8), [0.25, 0.5, 0.75, 1.0]);
}

#[test]
fn offsets_into_the_buffer_and_into_the_vertex() {
    let s = setup();
    let p = pipeline(&s, Some(interleaved()), vec![]).unwrap();
    let verts = [([-0.9f32, -0.9, 0.0], GREEN), ([0.9, -0.9, 0.0], GREEN), ([0.0, 0.9, 0.0], GREEN)];
    let mut bytes = vec![0xAB; 20]; // junk before the first vertex
    bytes.extend(verts.iter().flat_map(|(p, c)| f32s(p).into_iter().chain(f32s(c))));
    // setVertexBuffer(offset: 20)
    let t = draw(&s, &p, &[(0, 20, bytes)], PrimitiveType::Triangle, 3, 1);
    close(pixel(&t, 8, 8), GREEN);
}

#[test]
fn per_instance_and_constant_step_functions() {
    let s = setup();
    let add_one = RenderPipelineColorAttachmentDescriptor {
        blending_enabled: true,
        source_rgb_blend_factor: BlendFactor::One,
        destination_rgb_blend_factor: BlendFactor::One,
        source_alpha_blend_factor: BlendFactor::One,
        destination_alpha_blend_factor: BlendFactor::One,
        ..Default::default()
    };
    // positions per vertex from buffer 0; colours from buffer 1, which steps per instance
    let positions = f32s(&[-0.9, -0.9, 0.0, 0.9, -0.9, 0.0, 0.0, 0.9, 0.0]);
    let colours = f32s(&[0.1, 0.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.4, 0.0, 0.0, 0.0, 0.0, 0.8]);
    let make = |step: VertexStepFunction, rate: u32| {
        let mut d = VertexDescriptor::default();
        set_attribute(&mut d, 0, VertexFormat::Float3, 0, 0);
        set_attribute(&mut d, 1, VertexFormat::Float4, 0, 1);
        set_layout(&mut d, 0, VertexBufferLayoutDescriptor { stride: 12, ..Default::default() });
        set_layout(&mut d, 1, VertexBufferLayoutDescriptor { stride: 16, step_function: step, step_rate: rate });
        pipeline(&s, Some(d), vec![add_one]).unwrap()
    };
    let sum = |p: &RenderPipelineState, instances| pixel(&draw(&s, p, &[(0, 0, positions.clone()), (1, 0, colours.clone())], PrimitiveType::Triangle, 3, instances), 8, 8);
    // four instances, one colour each: the sum of the four colours
    close(sum(&make(VertexStepFunction::PerInstance, 1), 4), [0.1, 0.2, 0.4, 0.8]);
    // a rate of 2: instances 0 and 1 use the first colour, 2 and 3 the second, 4 would be the third
    close(sum(&make(VertexStepFunction::PerInstance, 2), 4), [0.2, 0.4, 0.0, 0.0]);
    close(sum(&make(VertexStepFunction::PerInstance, 2), 3), [0.2, 0.2, 0.0, 0.0]);
    // constant: the first element for everything, so three instances add it three times
    close(sum(&make(VertexStepFunction::Constant, 1), 3), [0.3, 0.0, 0.0, 0.0]);
    // a constant step may have a stride of 0: the same element, with nothing to step over
    let mut d = VertexDescriptor::default();
    set_attribute(&mut d, 0, VertexFormat::Float3, 0, 0);
    set_attribute(&mut d, 1, VertexFormat::Float4, 0, 1);
    set_layout(&mut d, 0, VertexBufferLayoutDescriptor { stride: 12, ..Default::default() });
    set_layout(&mut d, 1, VertexBufferLayoutDescriptor { stride: 0, step_function: VertexStepFunction::Constant, step_rate: 1 });
    let zero_stride = pipeline(&s, Some(d), vec![add_one]).unwrap();
    close(sum(&zero_stride, 3), [0.3, 0.0, 0.0, 0.0]);
    // per vertex with the same buffer: each vertex has its own colour, and the sum is not one of them
    let t = draw(&s, &make(VertexStepFunction::PerVertex, 1), &[(0, 0, positions.clone()), (1, 0, colours.clone())], PrimitiveType::Triangle, 3, 1);
    let c = pixel(&t, 8, 8);
    assert!(c[0] > 0.0 && c[1] > 0.0 && c[2] > 0.0, "{c:?}: three colours mixed");
}

#[test]
fn a_descriptor_has_to_fit_the_vertex_function() {
    let s = setup();
    let err = |d: Option<VertexDescriptor>| pipeline(&s, d, vec![]).err().map(|e| e.to_string());
    assert!(err(Some(interleaved())).is_none());
    assert!(err(None).unwrap().contains("vertex descriptor"));
    // attribute 1 missing
    let mut d = VertexDescriptor::default();
    set_attribute(&mut d, 0, VertexFormat::Float3, 0, 0);
    set_layout(&mut d, 0, VertexBufferLayoutDescriptor { stride: 28, ..Default::default() });
    assert!(err(Some(d)).unwrap().contains("attribute 1"));
    // no layout for the buffer
    let mut d = interleaved();
    d.layouts.clear();
    assert!(err(Some(d)).unwrap().contains("layout"));
    // does not fit the stride
    let mut d = interleaved();
    set_layout(&mut d, 0, VertexBufferLayoutDescriptor { stride: 20, ..Default::default() });
    assert!(err(Some(d)).unwrap().contains("stride"));
    // an integer format for a float attribute
    let mut d = interleaved();
    set_attribute(&mut d, 1, VertexFormat::UInt, 12, 0);
    assert!(err(Some(d)).unwrap().contains("format"));
    // per-instance steps need a rate
    let mut d = interleaved();
    set_layout(&mut d, 0, VertexBufferLayoutDescriptor { stride: 28, step_function: VertexStepFunction::PerInstance, step_rate: 0 });
    assert!(err(Some(d)).unwrap().contains("rate"));
}

#[test]
fn reading_past_the_end_of_a_vertex_buffer_fails_the_command_buffer() {
    let s = setup();
    let p = pipeline(&s, Some(interleaved()), vec![]).unwrap();
    let target = s.device.new_texture_2d(PixelFormat::Rgba8Unorm, 8, 8).unwrap();
    let short = s.device.new_buffer(28 * 2 + 10, StorageMode::Shared).unwrap();
    let cb = s.queue.new_command_buffer();
    let mut e = cb.new_render_command_encoder(&target, [0.0; 4]).unwrap();
    e.set_render_pipeline_state(&p);
    e.set_vertex_buffer(&short, 0, 0).unwrap();
    e.draw_triangles(0, 3).unwrap();
    e.end_encoding();
    cb.commit();
    cb.device().wait_until_idle();
    assert_eq!(cb.status(), CommandBufferStatus::Error);
    assert!(cb.error().unwrap().to_string().contains("outside"), "{:?}", cb.error());
}

#[test]
fn every_vertex_format_has_its_size() {
    use VertexFormat::*;
    for (f, n) in [(Float, 4), (Float2, 8), (Float3, 12), (Float4, 16), (Half2, 4), (Half4, 8), (UChar4, 4), (UChar4Normalized, 4), (UShort2Normalized, 4), (Int, 4), (UInt, 4)] {
        assert_eq!(f.size(), n, "{f:?}");
    }
}
