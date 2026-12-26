//! Vertex descriptors, stencil, sampler objects, pixel formats, base and indirect draws.

use openmetal::cpu::{run_quad, BufferSpace, TextureData, ThreadCtx, Val};
use openmetal::ir::Module;
use openmetal::metallib;
use openmetal::runtime::*;
use std::collections::HashMap;

const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
/// The sample triangle's corners, then a triangle that covers the whole target.
const CORNERS: [[f32; 2]; 6] = [[0.0, 0.5], [-0.5, -0.5], [0.5, -0.5], [-1.0, -1.0], [-1.0, 3.0], [3.0, -1.0]];
const TRIANGLE: [&str; 8] = ["........", "........", "........", "...##...", "...##...", "..####..", "........", "........"];

struct Gpu {
    device: Device,
    queue: CommandQueue,
    pipeline: RenderPipelineState,
    vertices: Buffer,
}

/// `vs_main` and `fs_main` of the stage-in sample: a float3 position and a float4 colour from buffer 0.
fn gpu() -> Gpu {
    let device = Device::system_default();
    let library = device.new_library_with_data(include_bytes!("data/samples/02_stage_in.metallib")).unwrap();
    let mut layout = VertexDescriptor::default();
    layout.attributes.insert(0, VertexAttributeDescriptor { format: VertexFormat::Float3, offset: 0, buffer_index: 0 });
    layout.attributes.insert(1, VertexAttributeDescriptor { format: VertexFormat::UChar4Normalized, offset: 12, buffer_index: 0 });
    layout.layouts.insert(0, VertexBufferLayoutDescriptor { stride: 16, ..Default::default() });
    let pipeline = device
        .new_render_pipeline_state_with_descriptor(&RenderPipelineDescriptor {
            vertex_function: library.new_function("vs_main"),
            fragment_function: library.new_function("fs_main"),
            vertex_descriptor: Some(layout),
            ..Default::default()
        })
        .unwrap();
    let bytes: Vec<u8> = CORNERS.iter().flat_map(|c| [c[0], c[1], 0.0].into_iter().flat_map(f32::to_le_bytes).chain([255, 0, 0, 255])).collect();
    let vertices = device.new_buffer_with_bytes(&bytes, StorageMode::Shared).unwrap();
    let queue = device.new_command_queue();
    Gpu { device, queue, pipeline, vertices }
}

impl Gpu {
    fn render(&self, pass: &RenderPassDescriptor, encode: impl FnOnce(&mut RenderCommandEncoder)) {
        let cb = self.queue.new_command_buffer();
        let mut e = cb.new_render_command_encoder_with_descriptor(pass).unwrap();
        e.set_render_pipeline_state(&self.pipeline);
        e.set_vertex_buffer(&self.vertices, 0, 0).unwrap();
        encode(&mut e);
        e.end_encoding();
        cb.commit();
        assert_eq!(cb.status(), CommandBufferStatus::Completed, "{:?}", cb.error());
    }

    /// Draw into a cleared 8x8 target and say which pixels turned red.
    fn picture(&self, encode: impl FnOnce(&mut RenderCommandEncoder)) -> Vec<String> {
        let target = self.device.new_texture_2d(PixelFormat::Rgba8Unorm, 8, 8).unwrap();
        let mut pass = RenderPassDescriptor::default();
        pass.set_color_attachment(0, &target, Some([0.0; 4]));
        self.render(&pass, encode);
        picture(&target)
    }

    fn words(&self, words: &[u32]) -> Buffer {
        let b = self.device.new_buffer(words.len() * 4, StorageMode::Shared).unwrap();
        b.write(words).unwrap();
        b
    }
}

fn picture(target: &Texture) -> Vec<String> {
    let p = target.get_bytes();
    (0..8).map(|y| (0..8).map(|x| if p[(y * 8 + x) * 4] == 255 { '#' } else { '.' }).collect()).collect()
}

#[test]
fn a_vertex_descriptor_feeds_stage_in() {
    assert_eq!(gpu().picture(|e| e.draw_triangles(0, 3).unwrap()), TRIANGLE);
}

#[test]
fn base_vertex_and_indirect_draws_pick_the_right_vertices() {
    let g = gpu();
    let full = vec!["########".to_string(); 8];
    let indices = g.words(&[0, 1, 2]);
    let t = PrimitiveType::Triangle;
    assert_eq!(g.picture(|e| e.draw_indexed_primitives_base(t, 3, IndexType::UInt32, &indices, 0, 1, 3, 0).unwrap()), full);
    let args = g.words(&[3, 1, 3, 0]);
    assert_eq!(g.picture(|e| e.draw_primitives_indirect(t, &args, 0).unwrap()), full);
    let args = g.words(&[3, 1, 0, 3, 0]);
    assert_eq!(g.picture(|e| e.draw_indexed_primitives_indirect(t, IndexType::UInt32, &indices, 0, &args, 0).unwrap()), full);
    // nothing to draw
    let args = g.words(&[3, 0, 0, 0]);
    assert_eq!(g.picture(|e| e.draw_primitives_indirect(t, &args, 0).unwrap()), vec!["........"; 8]);
}

#[test]
fn the_stencil_test_limits_a_later_draw() {
    let g = gpu();
    let stencil = g.device.new_texture_2d(PixelFormat::Stencil8, 8, 8).unwrap();
    let target = g.device.new_texture_2d(PixelFormat::Rgba8Unorm, 8, 8).unwrap();
    let state = |compare, pass_op| {
        let s = StencilDescriptor { stencil_compare_function: compare, depth_stencil_pass_operation: pass_op, ..Default::default() };
        g.device.new_depth_stencil_state(&DepthStencilDescriptor { front_face_stencil: Some(s), back_face_stencil: Some(s), ..Default::default() })
    };
    let mut pass = RenderPassDescriptor::default();
    pass.set_color_attachment(0, &target, Some([0.0; 4]));
    pass.set_stencil_attachment(&stencil, Some(0));
    // mark the small triangle without keeping its colour, then fill the screen where it is marked
    g.render(&pass, |e| {
        e.set_stencil_reference_value(7);
        e.set_depth_stencil_state(&state(Compare::Always, StencilOperation::Replace));
        e.set_scissor_rect(0, 0, 8, 8).unwrap();
        e.draw_triangles(0, 3).unwrap();
    });
    let marks = stencil.get_bytes();
    assert_eq!(marks.iter().filter(|&&m| m == 7).count(), 8);
    pass.set_color_attachment(0, &target, Some([0.0; 4]));
    pass.set_stencil_attachment(&stencil, None);
    g.render(&pass, |e| {
        e.set_stencil_reference_value(7);
        e.set_depth_stencil_state(&state(Compare::Equal, StencilOperation::IncrementClamp));
        e.draw_triangles(3, 3).unwrap();
    });
    assert_eq!(picture(&target), TRIANGLE);
    assert_eq!(stencil.get_bytes().iter().filter(|&&m| m == 8).count(), 8);
}

#[test]
fn colour_formats_store_their_channels_in_order() {
    let g = gpu();
    let clear = |format, colour| {
        let t = g.device.new_texture_2d(format, 1, 1).unwrap();
        let mut pass = RenderPassDescriptor::default();
        pass.set_color_attachment(0, &t, Some(colour));
        g.render(&pass, |_| {});
        t.get_bytes()
    };
    assert_eq!(clear(PixelFormat::Bgra8Unorm, RED), [0, 0, 255, 255]);
    assert_eq!(clear(PixelFormat::R8Unorm, RED), [255]);
    assert_eq!(clear(PixelFormat::Rg8Unorm, [0.0, 1.0, 0.0, 1.0]), [0, 255]);
    // sRGB encodes colour, not alpha: linear 0.5 is 188
    assert_eq!(clear(PixelFormat::Rgba8UnormSrgb, [0.5; 4]), [188, 188, 188, 128]);
    assert_eq!(clear(PixelFormat::Rgba16Float, [1.0, -2.0, 0.5, 1.0]), [0x00, 0x3C, 0x00, 0xC0, 0x00, 0x38, 0x00, 0x3C]);
    assert_eq!(clear(PixelFormat::R32Float, [3.5, 0.0, 0.0, 0.0]), 3.5f32.to_le_bytes());
}

#[test]
fn base_instance_offsets_the_instance_id() {
    let g = gpu();
    let load = |d: &[u8], f: &str| g.device.new_library_with_data(d).unwrap().new_function(f).unwrap();
    let pipeline = g
        .device
        .new_render_pipeline_state(&load(include_bytes!("data/samples/10_packed_and_instances.metallib"), "vs_inst"), &load(include_bytes!("data/samples/01_triangle.metallib"), "fs"))
        .unwrap();
    let floats = |v: &[f32]| {
        let b = g.device.new_buffer(v.len() * 4, StorageMode::Shared).unwrap();
        b.write(v).unwrap();
        b
    };
    // instance 0 is off the screen, instance 1 is in place
    let offsets = floats(&[9.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    let positions = floats(&[0.0, 0.5, 0.0, -0.5, -0.5, 0.0, 0.5, -0.5, 0.0]);
    let covered = |base_instance| {
        let t = g.device.new_texture_2d(PixelFormat::Rgba32Float, 8, 8).unwrap();
        let mut pass = RenderPassDescriptor::default();
        pass.set_color_attachment(0, &t, Some([0.0; 4]));
        g.render(&pass, |e| {
            e.set_render_pipeline_state(&pipeline);
            e.set_vertex_buffer(&offsets, 0, 0).unwrap();
            e.set_vertex_buffer(&positions, 0, 1).unwrap();
            e.draw_primitives_base_instance(PrimitiveType::Triangle, 0, 3, 1, base_instance).unwrap();
        });
        t.get_bytes().chunks(16).filter(|p| p[12..] == 1.0f32.to_le_bytes()).count()
    };
    assert_eq!((covered(0), covered(1)), (0, 8));
}

#[test]
fn a_dispatch_can_read_its_size_from_a_buffer() {
    let g = gpu();
    let library = g.device.new_library_with_data(include_bytes!("data/samples/07_compute.metallib")).unwrap();
    let pipeline = g.device.new_compute_pipeline_state(&library.new_function("k_add").unwrap()).unwrap();
    let floats = g.device.new_buffer(32, StorageMode::Shared).unwrap();
    floats.write(&[2.0f32; 8]).unwrap();
    let out = g.device.new_buffer(32, StorageMode::Shared).unwrap();
    let args = g.words(&[3, 1, 1]);
    let cb = g.queue.new_command_buffer();
    let mut e = cb.new_compute_command_encoder().unwrap();
    e.set_compute_pipeline_state(&pipeline);
    for (i, b) in [&floats, &floats, &out].into_iter().enumerate() {
        e.set_buffer(Some(b), 0, i as u32).unwrap();
    }
    e.dispatch_threadgroups_indirect(&args, 0, Size::d1(2)).unwrap();
    assert!(e.dispatch_threadgroups_indirect(&args, 4, Size::d1(1)).is_err());
    e.end_encoding();
    cb.commit();
    assert_eq!(cb.status(), CommandBufferStatus::Completed, "{:?}", cb.error());
    assert_eq!(out.read::<f32>().unwrap(), [4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 0.0, 0.0]);
}

#[test]
fn a_bound_sampler_reaches_the_shader() {
    let lib = metallib::Library::parse(include_bytes!("data/samples/06_texture.metallib")).unwrap();
    let m = Module::from_bitcode(lib.bitcode(&lib.functions[0]).unwrap()).unwrap();
    let entry = m.entry_points().remove(0);
    // red is 0 on the left texel and 1 on the right one
    let data = [0.0f32, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0].into_iter().flat_map(f32::to_le_bytes).collect();
    let texture = TextureData { format: PixelFormat::Rgba32Float, width: 2, height: 1, layers: 1, levels: 1, data };
    let sample = |sampler: Option<SamplerDescriptor>, u: f32| {
        let mut bufs = BufferSpace { textures: vec![texture.clone()], texture_slots: HashMap::from([(0, 0)]), ..Default::default() };
        bufs.samplers.extend(sampler.map(|s| (0, s)));
        let ctx = ThreadCtx { varyings: vec![Val::Vec(vec![Val::float(u), Val::float(0.5)])], ..Default::default() };
        let ctxs = [ctx.clone(), ctx.clone(), ctx.clone(), ctx];
        run_quad(&m, &entry, &mut bufs, &ctxs).map(|out| out[0].as_ref().unwrap().components().unwrap()[0].as_f32().unwrap())
    };
    let nearest = SamplerDescriptor::default();
    let with = |mode| Some(SamplerDescriptor { s_address_mode: mode, ..nearest });
    assert_eq!(sample(Some(nearest), 1.25).unwrap(), 1.0);
    assert_eq!(sample(with(SamplerAddressMode::Repeat), 1.25).unwrap(), 0.0);
    assert_eq!(sample(with(SamplerAddressMode::MirrorRepeat), 1.25).unwrap(), 1.0);
    assert_eq!(sample(with(SamplerAddressMode::ClampToZero), 1.25).unwrap(), 0.0);
    let linear = SamplerDescriptor { mag_filter: SamplerMinMagFilter::Linear, ..nearest };
    assert_eq!(sample(Some(linear), 0.5).unwrap(), 0.5);
    assert!(sample(None, 0.5).is_err());
}
