//! A draw call end to end with shaders compiled by Apple's compiler.

use openmetal::runtime::*;

#[test]
fn draws_the_sample_triangle() {
    let device = Device::system_default();
    let library = device.new_library_with_data(include_bytes!("data/samples/01_triangle.metallib")).unwrap();
    let pipeline = device.new_render_pipeline_state(&library.new_function("vs").unwrap(), &library.new_function("fs").unwrap()).unwrap();
    let target = device.new_texture_2d(PixelFormat::Rgba8Unorm, 8, 8).unwrap();

    let cb = device.new_command_queue().new_command_buffer();
    let mut enc = cb.new_render_command_encoder(&target, [0.0, 0.0, 1.0, 1.0]).unwrap();
    enc.set_render_pipeline_state(&pipeline);
    enc.draw_triangles(0, 3).unwrap();
    enc.end_encoding();
    cb.commit();
    cb.device().wait_until_idle();
    assert_eq!(cb.status(), CommandBufferStatus::Completed, "{:?}", cb.error());

    // corners at window (4, 2), (2, 6) and (6, 6): which pixel centres are inside
    let want = ["........", "........", "........", "...##...", "...##...", "..####..", "........", "........"];
    let pixels = target.get_bytes();
    for (y, row) in want.iter().enumerate() {
        for (x, c) in row.chars().enumerate() {
            let expected = if c == '#' { [255, 0, 0, 255] } else { [0, 0, 255, 255] };
            assert_eq!(pixels[(y * 8 + x) * 4..][..4], expected, "pixel ({x}, {y})");
        }
    }
}

// ------------------------------------------------- fixed-function state and attachments

const CLEAR: [u8; 4] = [0, 0, 255, 255];
const RED: [u8; 4] = [255, 0, 0, 255];

struct Setup {
    device: Device,
    queue: CommandQueue,
    pipeline: RenderPipelineState,
}

fn setup() -> Setup {
    let device = Device::system_default();
    let library = device.new_library_with_data(include_bytes!("data/samples/01_triangle.metallib")).unwrap();
    let pipeline = device.new_render_pipeline_state(&library.new_function("vs").unwrap(), &library.new_function("fs").unwrap()).unwrap();
    let queue = device.new_command_queue();
    Setup { device, queue, pipeline }
}

/// The sample triangle covers these pixels of an 8x8 target.
const TRIANGLE: [&str; 8] = ["........", "........", "........", "...##...", "...##...", "..####..", "........", "........"];

fn picture(target: &Texture) -> Vec<String> {
    let p = target.get_bytes();
    (0..8).map(|y| (0..8).map(|x| if p[(y * 8 + x) * 4..][..4] == RED { '#' } else { '.' }).collect()).collect()
}

fn draw(s: &Setup, target: &Texture, set: impl FnOnce(&mut RenderCommandEncoder)) -> CommandBuffer {
    let cb = s.queue.new_command_buffer();
    let mut enc = cb.new_render_command_encoder(target, [0.0, 0.0, 1.0, 1.0]).unwrap();
    enc.set_render_pipeline_state(&s.pipeline);
    set(&mut enc);
    enc.draw_triangles(0, 3).unwrap();
    enc.end_encoding();
    cb.commit();
    cb.device().wait_until_idle();
    assert_eq!(cb.status(), CommandBufferStatus::Completed, "{:?}", cb.error());
    cb
}

#[test]
fn the_scissor_rectangle_cuts_the_picture() {
    let s = setup();
    let target = s.device.new_texture_2d(PixelFormat::Rgba8Unorm, 8, 8).unwrap();
    // rows 0..5 only: the bottom row of the triangle is gone; columns 0..4: its right half is gone
    draw(&s, &target, |e| e.set_scissor_rect(0, 0, 4, 5).unwrap());
    let want = ["........", "........", "........", "...#....", "...#....", "........", "........", "........"];
    assert_eq!(picture(&target), want);
    // a rectangle that is not inside the attachments is refused
    let cb = s.queue.new_command_buffer();
    let mut e = cb.new_render_command_encoder(&target, [0.0; 4]).unwrap();
    assert!(e.set_scissor_rect(4, 4, 5, 1).is_err());
    assert!(e.set_scissor_rect(0, 0, 8, 9).is_err());
    assert!(e.set_scissor_rect(u32::MAX, 0, 2, 2).is_err());
    assert!(e.set_scissor_rect(0, 0, 8, 8).is_ok());
    e.end_encoding();
}

#[test]
fn the_viewport_moves_and_shrinks_the_picture() {
    let s = setup();
    let target = s.device.new_texture_2d(PixelFormat::Rgba8Unorm, 8, 8).unwrap();
    // the lower right quarter of the target: the triangle's corners are at (6,5), (5,7) and (7,7)
    draw(&s, &target, |e| e.set_viewport(Viewport { origin_x: 4.0, origin_y: 4.0, width: 4.0, height: 4.0, znear: 0.0, zfar: 1.0 }));
    let p = picture(&target);
    let red: Vec<(usize, usize)> = (0..8).flat_map(|y| (0..8).map(move |x| (x, y))).filter(|&(x, y)| p[y].as_bytes()[x] == b'#').collect();
    assert!(!red.is_empty());
    assert!(red.iter().all(|&(x, y)| x >= 4 && y >= 4), "{p:?}");
    // the middle column of the quarter is covered at the bottom
    assert!(red.contains(&(5, 6)) || red.contains(&(6, 6)), "{p:?}");
}

#[test]
fn culling_depends_on_the_winding() {
    let s = setup();
    // on the screen the sample triangle goes counter-clockwise; Metal's front faces are clockwise
    let drawn = |cull: CullMode, winding: Winding| {
        let target = s.device.new_texture_2d(PixelFormat::Rgba8Unorm, 8, 8).unwrap();
        draw(&s, &target, |e| {
            e.set_cull_mode(cull);
            e.set_front_facing_winding(winding);
        });
        picture(&target) == TRIANGLE
    };
    assert!(drawn(CullMode::None, Winding::Clockwise));
    assert!(drawn(CullMode::None, Winding::CounterClockwise));
    assert!(!drawn(CullMode::Back, Winding::Clockwise), "it is a back face, so it is culled");
    assert!(drawn(CullMode::Front, Winding::Clockwise));
    assert!(drawn(CullMode::Back, Winding::CounterClockwise), "with the other winding it is a front face");
    assert!(!drawn(CullMode::Front, Winding::CounterClockwise));
}

fn depth_values(depth: &Texture) -> Vec<f32> {
    depth.get_bytes().chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

#[test]
fn the_depth_test_compares_and_writes() {
    let s = setup();
    let target = s.device.new_texture_2d(PixelFormat::Rgba8Unorm, 8, 8).unwrap();
    let depth = s.device.new_texture_2d(PixelFormat::Depth32Float, 8, 8).unwrap();
    let state = |compare, write| s.device.new_depth_stencil_state(&DepthStencilDescriptor { depth_compare: compare, depth_write_enabled: write, ..Default::default() });
    // each draw puts the triangle (z = 0) at the depth `znear`, so its depth is that number
    let viewport = |znear: f64| Viewport { origin_x: 0.0, origin_y: 0.0, width: 8.0, height: 8.0, znear, zfar: 1.0 };
    let cb = s.queue.new_command_buffer();
    let mut desc = RenderPassDescriptor::default();
    desc.set_color_attachment(0, &target, Some([0.0, 0.0, 1.0, 1.0]));
    desc.set_depth_attachment(&depth, Some(1.0));
    let mut e = cb.new_render_command_encoder_with_descriptor(&desc).unwrap();
    e.set_render_pipeline_state(&s.pipeline);
    let mut run = |compare, write, znear: f64| {
        e.set_depth_stencil_state(&state(compare, write));
        e.set_viewport(viewport(znear));
        e.draw_triangles(0, 3).unwrap();
    };
    run(Compare::Less, true, 0.5); // 0.5 < 1.0: passes and is written
    run(Compare::Less, true, 0.75); // 0.75 < 0.5 is false: nothing changes
    run(Compare::Less, false, 0.25); // passes but is not written
    run(Compare::Greater, true, 0.75); // 0.75 > 0.5: passes and is written
    run(Compare::Never, true, 0.0); // never passes
    e.end_encoding();
    cb.commit();
    cb.device().wait_until_idle();
    assert_eq!(cb.status(), CommandBufferStatus::Completed, "{:?}", cb.error());
    let d = depth_values(&depth);
    let inside = |x: usize, y: usize| TRIANGLE[y].as_bytes()[x] == b'#';
    for y in 0..8 {
        for x in 0..8 {
            let want = if inside(x, y) { 0.75 } else { 1.0 };
            assert_eq!(d[y * 8 + x], want, "depth at ({x}, {y})");
        }
    }
    assert_eq!(picture(&target), TRIANGLE);
}

#[test]
fn without_a_depth_state_there_is_no_depth_test() {
    let s = setup();
    let target = s.device.new_texture_2d(PixelFormat::Rgba8Unorm, 8, 8).unwrap();
    let depth = s.device.new_texture_2d(PixelFormat::Depth32Float, 8, 8).unwrap();
    let mut desc = RenderPassDescriptor::default();
    desc.set_color_attachment(0, &target, Some([0.0, 0.0, 1.0, 1.0]));
    desc.set_depth_attachment(&depth, Some(0.0)); // everything is "in front" of nothing
    let cb = s.queue.new_command_buffer();
    let mut e = cb.new_render_command_encoder_with_descriptor(&desc).unwrap();
    e.set_render_pipeline_state(&s.pipeline);
    e.draw_triangles(0, 3).unwrap();
    e.end_encoding();
    cb.commit();
    cb.device().wait_until_idle();
    assert_eq!(picture(&target), TRIANGLE, "no state: the fragments pass");
    assert!(depth_values(&depth).iter().all(|&d| d == 0.0), "and write nothing");
}

#[test]
fn load_and_clear_actions() {
    let s = setup();
    let target = s.device.new_texture_2d(PixelFormat::Rgba8Unorm, 8, 8).unwrap();
    draw(&s, &target, |_| {});
    // load: the picture of the first pass is still there, and a second pass adds to it
    let mut desc = RenderPassDescriptor::default();
    desc.set_color_attachment(0, &target, None);
    let cb = s.queue.new_command_buffer();
    let mut e = cb.new_render_command_encoder_with_descriptor(&desc).unwrap();
    e.end_encoding();
    cb.commit();
    cb.device().wait_until_idle();
    assert_eq!(picture(&target), TRIANGLE, "loaded, not cleared");
    // clear: gone
    let cb = s.queue.new_command_buffer();
    let e = cb.new_render_command_encoder(&target, [0.0, 1.0, 0.0, 1.0]).unwrap();
    e.end_encoding();
    cb.commit();
    cb.device().wait_until_idle();
    assert!(target.get_bytes().chunks(4).all(|p| p == [0, 255, 0, 255]));
}

#[test]
fn several_colour_attachments_and_a_depth_output() {
    let s = setup();
    // the vertex function of the triangle sample and the fragment function that writes colour(0),
    // colour(1) and its own depth
    let vs_lib = s.device.new_library_with_data(include_bytes!("data/samples/01_triangle.metallib")).unwrap();
    let fs_lib = s.device.new_library_with_data(include_bytes!("data/samples/23_render_outputs.metallib")).unwrap();
    let pipeline = s.device.new_render_pipeline_state(&vs_lib.new_function("vs").unwrap(), &fs_lib.new_function("fs_outputs").unwrap()).unwrap();
    let c0 = s.device.new_texture_2d(PixelFormat::Rgba8Unorm, 8, 8).unwrap();
    let c1 = s.device.new_texture_2d(PixelFormat::Rgba32Float, 8, 8).unwrap();
    let depth = s.device.new_texture_2d(PixelFormat::Depth32Float, 8, 8).unwrap();
    let go = |winding: Winding| {
        let mut desc = RenderPassDescriptor::default();
        desc.set_color_attachment(0, &c0, Some([0.0, 0.0, 0.0, 1.0]));
        desc.set_color_attachment(1, &c1, Some([0.5, 0.5, 0.5, 0.5]));
        desc.set_depth_attachment(&depth, Some(1.0));
        let cb = s.queue.new_command_buffer();
        let mut e = cb.new_render_command_encoder_with_descriptor(&desc).unwrap();
        e.set_render_pipeline_state(&pipeline);
        e.set_front_facing_winding(winding);
        e.set_depth_stencil_state(&s.device.new_depth_stencil_state(&DepthStencilDescriptor { depth_compare: Compare::Always, depth_write_enabled: true, ..Default::default() }));
        e.set_viewport(Viewport { origin_x: 0.0, origin_y: 0.0, width: 8.0, height: 8.0, znear: 0.4, zfar: 1.0 });
        e.draw_triangles(0, 3).unwrap();
        e.end_encoding();
        cb.commit();
        cb.device().wait_until_idle();
        assert_eq!(cb.status(), CommandBufferStatus::Completed, "{:?}", cb.error());
    };
    // the triangle is a back face with clockwise front faces: `front ? colour : colour.bgra`
    go(Winding::Clockwise);
    let p0 = c0.get_bytes();
    let inside = |x: usize, y: usize| TRIANGLE[y].as_bytes()[x] == b'#';
    let px = |x: usize, y: usize| p0[(y * 8 + x) * 4..][..4].to_vec();
    assert_eq!(px(3, 3), vec![0, 0, 255, 255], "back face: red becomes blue");
    assert_eq!(px(0, 0), vec![0, 0, 0, 255], "outside keeps the clear colour");
    // colour(1): primitive id 0 and alpha 1 inside, the clear colour outside
    let f = |b: &[u8], i: usize| f32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap());
    let p1 = c1.get_bytes();
    for y in 0..8 {
        for x in 0..8 {
            let want = if inside(x, y) { [0.0, 0.0, 0.0, 1.0] } else { [0.5; 4] };
            let got: Vec<f32> = (0..4).map(|c| f(&p1, (y * 8 + x) * 4 + c)).collect();
            assert_eq!(got, want, "colour(1) at ({x}, {y})");
        }
    }
    // the fragment function wrote its own depth: position.z * 0.5 = 0.4 * 0.5
    let d = depth_values(&depth);
    for y in 0..8 {
        for x in 0..8 {
            let want = if inside(x, y) { 0.2 } else { 1.0 };
            assert!((d[y * 8 + x] - want).abs() < 1e-6, "depth at ({x}, {y}): {}", d[y * 8 + x]);
        }
    }
    go(Winding::CounterClockwise);
    assert_eq!(c0.get_bytes()[(3 * 8 + 3) * 4..][..4], [255, 0, 0, 255], "front face: red stays red");
}

#[test]
fn instanced_draws_run_the_vertex_function_per_instance() {
    let device = Device::system_default();
    let queue = device.new_command_queue();
    let vs_lib = device.new_library_with_data(include_bytes!("data/samples/10_packed_and_instances.metallib")).unwrap();
    let fs_lib = device.new_library_with_data(include_bytes!("data/samples/01_triangle.metallib")).unwrap();
    let pipeline = device.new_render_pipeline_state(&vs_lib.new_function("vs_inst").unwrap(), &fs_lib.new_function("fs").unwrap()).unwrap();
    let target = device.new_texture_2d(PixelFormat::Rgba8Unorm, 16, 16).unwrap();
    // one small triangle, drawn twice: shifted left by half the width and right by half
    let positions: Vec<u8> = [0.0f32, 0.3, 0.0, 0.3, -0.3, 0.0, -0.3, -0.3, 0.0].iter().flat_map(|f| f.to_le_bytes()).collect();
    let offsets: Vec<u8> = [-0.5f32, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0].iter().flat_map(|f| f.to_le_bytes()).collect();
    let (pos_buf, off_buf) = (device.new_buffer_with_bytes(&positions, StorageMode::Shared).unwrap(), device.new_buffer_with_bytes(&offsets, StorageMode::Shared).unwrap());
    let run = |instances: u32| {
        let cb = queue.new_command_buffer();
        let mut e = cb.new_render_command_encoder(&target, [0.0, 0.0, 0.0, 1.0]).unwrap();
        e.set_render_pipeline_state(&pipeline);
        e.set_vertex_buffer(&off_buf, 0, 0).unwrap();
        e.set_vertex_buffer(&pos_buf, 0, 1).unwrap();
        e.draw_triangles_instanced(0, 3, instances).unwrap();
        e.end_encoding();
        cb.commit();
        cb.device().wait_until_idle();
        assert_eq!(cb.status(), CommandBufferStatus::Completed, "{:?}", cb.error());
        let p = target.get_bytes();
        move |x: usize, y: usize| p[(y * 16 + x) * 4..][..4].to_vec()
    };
    // instance 0 is at x = 4 with colour (0, 0.5, 0.25), instance 1 at x = 12 with (0.1, 0.5, 0.25)
    let two = run(2);
    assert_eq!(two(4, 8), vec![0, 128, 64, 255]);
    assert_eq!(two(12, 8), vec![26, 128, 64, 255]);
    assert_eq!(two(8, 8), vec![0, 0, 0, 255], "nothing in the middle");
    let one = run(1);
    assert_eq!(one(4, 8), vec![0, 128, 64, 255]);
    assert_eq!(one(12, 8), vec![0, 0, 0, 255], "the second instance is not drawn");
    assert_eq!(run(0)(4, 8), vec![0, 0, 0, 255], "no instances: only the clear");
}

#[test]
fn render_pass_descriptors_are_checked() {
    let s = setup();
    let cb = s.queue.new_command_buffer();
    let c8 = s.device.new_texture_2d(PixelFormat::Rgba8Unorm, 8, 8).unwrap();
    let c4 = s.device.new_texture_2d(PixelFormat::Rgba8Unorm, 4, 4).unwrap();
    let d8 = s.device.new_texture_2d(PixelFormat::Depth32Float, 8, 8).unwrap();
    let new = |f: &dyn Fn(&mut RenderPassDescriptor)| {
        let mut d = RenderPassDescriptor::default();
        f(&mut d);
        cb.new_render_command_encoder_with_descriptor(&d)
    };
    assert!(new(&|_| {}).is_err(), "no attachments");
    assert!(new(&|d| d.set_color_attachment(0, &c8, None)).map(|e| e.end_encoding()).is_ok());
    assert!(new(&|d| d.set_color_attachment(0, &d8, None)).is_err(), "a depth texture as colour");
    assert!(new(&|d| d.set_depth_attachment(&c8, None)).is_err(), "a colour texture as depth");
    assert!(new(&|d| {
        d.set_color_attachment(0, &c8, None);
        d.set_color_attachment(1, &c4, None);
    })
    .is_err(), "different sizes");
    assert!(new(&|d| {
        d.set_color_attachment(0, &c8, None);
        d.set_color_attachment(2, &c8, None);
    })
    .is_err(), "one texture twice");
    // an attachment cannot be sampled by its own pass
    let mut d = RenderPassDescriptor::default();
    d.set_color_attachment(0, &c8, None);
    d.set_depth_attachment(&d8, None);
    let mut e = cb.new_render_command_encoder_with_descriptor(&d).unwrap();
    assert!(e.set_fragment_texture(&c8, 0).is_err());
    assert!(e.set_fragment_texture(&d8, 0).is_err());
    assert!(e.set_fragment_texture(&c4, 0).is_ok());
    e.end_encoding();
}

// ------------------------------------------------------------------------- blending

fn pipeline_with(s: &Setup, colors: Vec<RenderPipelineColorAttachmentDescriptor>) -> RenderPipelineState {
    let library = s.device.new_library_with_data(include_bytes!("data/samples/01_triangle.metallib")).unwrap();
    let descriptor = RenderPipelineDescriptor {
        vertex_function: Some(library.new_function("vs").unwrap()),
        fragment_function: Some(library.new_function("fs").unwrap()),
        color_attachments: colors,
        ..Default::default()
    };
    s.device.new_render_pipeline_state_with_descriptor(&descriptor).unwrap()
}

fn float_pixel(t: &Texture, x: usize, y: usize) -> [f32; 4] {
    let b = t.get_bytes();
    std::array::from_fn(|c| f32::from_le_bytes(b[((y * 8 + x) * 4 + c) * 4..][..4].try_into().unwrap()))
}

/// Draw the red sample triangle, colour (1, 0, 0, 1), into an 8x8 float target cleared to `clear`;
/// `draws` times, with the blend colour `blend_color`. Returns the pixel at (3, 3), inside it.
fn blended(s: &Setup, state: RenderPipelineColorAttachmentDescriptor, clear: [f32; 4], blend_color: [f32; 4], draws: usize) -> [f32; 4] {
    let target = s.device.new_texture_2d(PixelFormat::Rgba32Float, 8, 8).unwrap();
    let pipeline = pipeline_with(s, vec![state]);
    let cb = s.queue.new_command_buffer();
    let mut e = cb.new_render_command_encoder(&target, clear).unwrap();
    e.set_render_pipeline_state(&pipeline);
    e.set_blend_color(blend_color[0], blend_color[1], blend_color[2], blend_color[3]);
    for _ in 0..draws {
        e.draw_triangles(0, 3).unwrap();
    }
    e.end_encoding();
    cb.commit();
    cb.device().wait_until_idle();
    assert_eq!(cb.status(), CommandBufferStatus::Completed, "{:?}", cb.error());
    assert_eq!(float_pixel(&target, 0, 0), clear, "outside the triangle nothing changes");
    float_pixel(&target, 3, 3)
}

fn close(a: [f32; 4], b: [f32; 4]) {
    assert!(a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-6), "{a:?} != {b:?}");
}

fn add(src: BlendFactor, dst: BlendFactor) -> RenderPipelineColorAttachmentDescriptor {
    RenderPipelineColorAttachmentDescriptor {
        blending_enabled: true,
        source_rgb_blend_factor: src,
        destination_rgb_blend_factor: dst,
        rgb_blend_operation: BlendOperation::Add,
        source_alpha_blend_factor: src,
        destination_alpha_blend_factor: dst,
        alpha_blend_operation: BlendOperation::Add,
        ..Default::default()
    }
}

#[test]
fn every_blend_factor() {
    let s = setup();
    // source (1, 0, 0, 1) is multiplied by Zero and added to the destination (0.2, 0.4, 0.6, 0.8)
    // times the factor, so the result shows the factor applied to the destination
    let (clear, bc) = ([0.2, 0.4, 0.6, 0.8], [0.1, 0.2, 0.3, 0.4]);
    let cases: [(BlendFactor, [f32; 4]); 15] = [
        (BlendFactor::Zero, [0.0, 0.0, 0.0, 0.0]),
        (BlendFactor::One, [0.2, 0.4, 0.6, 0.8]),
        (BlendFactor::SourceColor, [0.2, 0.0, 0.0, 0.8]),
        (BlendFactor::OneMinusSourceColor, [0.0, 0.4, 0.6, 0.0]),
        (BlendFactor::SourceAlpha, [0.2, 0.4, 0.6, 0.8]),
        (BlendFactor::OneMinusSourceAlpha, [0.0, 0.0, 0.0, 0.0]),
        (BlendFactor::DestinationColor, [0.04, 0.16, 0.36, 0.64]),
        (BlendFactor::OneMinusDestinationColor, [0.16, 0.24, 0.24, 0.16]),
        (BlendFactor::DestinationAlpha, [0.16, 0.32, 0.48, 0.64]),
        (BlendFactor::OneMinusDestinationAlpha, [0.04, 0.08, 0.12, 0.16]),
        (BlendFactor::SourceAlphaSaturated, [0.04, 0.08, 0.12, 0.8]), // min(1, 1 - 0.8) on colour, 1 on alpha
        (BlendFactor::BlendColor, [0.02, 0.08, 0.18, 0.32]),
        (BlendFactor::OneMinusBlendColor, [0.18, 0.32, 0.42, 0.48]),
        (BlendFactor::BlendAlpha, [0.08, 0.16, 0.24, 0.32]),
        (BlendFactor::OneMinusBlendAlpha, [0.12, 0.24, 0.36, 0.48]),
    ];
    for (factor, want) in cases {
        let got = blended(&s, add(BlendFactor::Zero, factor), clear, bc, 1);
        close(got, want);
    }
    // and on the source side: Zero on the destination leaves source * factor
    close(blended(&s, add(BlendFactor::BlendColor, BlendFactor::Zero), clear, bc, 1), [0.1, 0.0, 0.0, 0.4]);
    close(blended(&s, add(BlendFactor::DestinationColor, BlendFactor::Zero), clear, bc, 1), [0.2, 0.0, 0.0, 0.8]);
}

#[test]
fn every_blend_operation() {
    let s = setup();
    let clear = [0.25, 0.5, 0.75, 0.5];
    let with = |op| RenderPipelineColorAttachmentDescriptor { rgb_blend_operation: op, alpha_blend_operation: op, ..add(BlendFactor::One, BlendFactor::One) };
    // source is (1, 0, 0, 1); the target is a float format, so nothing is clamped
    close(blended(&s, with(BlendOperation::Add), clear, [0.0; 4], 1), [1.25, 0.5, 0.75, 1.5]);
    close(blended(&s, with(BlendOperation::Subtract), clear, [0.0; 4], 1), [0.75, -0.5, -0.75, 0.5]);
    close(blended(&s, with(BlendOperation::ReverseSubtract), clear, [0.0; 4], 1), [-0.75, 0.5, 0.75, -0.5]);
    close(blended(&s, with(BlendOperation::Min), clear, [0.0; 4], 1), [0.25, 0.0, 0.0, 0.5]);
    close(blended(&s, with(BlendOperation::Max), clear, [0.0; 4], 1), [1.0, 0.5, 0.75, 1.0]);
    // min and max do not use the factors
    let zero_factors = RenderPipelineColorAttachmentDescriptor { rgb_blend_operation: BlendOperation::Max, alpha_blend_operation: BlendOperation::Min, ..add(BlendFactor::Zero, BlendFactor::Zero) };
    close(blended(&s, zero_factors, clear, [0.0; 4], 1), [1.0, 0.5, 0.75, 0.5]);
    // draws accumulate: two additive draws on a black target
    close(blended(&s, add(BlendFactor::One, BlendFactor::One), [0.0; 4], [0.0; 4], 2), [2.0, 0.0, 0.0, 2.0]);
}

#[test]
fn colour_and_alpha_have_their_own_equations() {
    let s = setup();
    let target = s.device.new_texture_2d(PixelFormat::Rgba8Unorm, 8, 8).unwrap();
    // colour: source * blend colour + destination * (1 - blend colour); alpha: source - destination
    let state = RenderPipelineColorAttachmentDescriptor {
        blending_enabled: true,
        source_rgb_blend_factor: BlendFactor::BlendColor,
        destination_rgb_blend_factor: BlendFactor::OneMinusBlendColor,
        rgb_blend_operation: BlendOperation::Add,
        source_alpha_blend_factor: BlendFactor::One,
        destination_alpha_blend_factor: BlendFactor::One,
        alpha_blend_operation: BlendOperation::Subtract,
        ..Default::default()
    };
    let pipeline = pipeline_with(&s, vec![state]);
    let cb = s.queue.new_command_buffer();
    let mut e = cb.new_render_command_encoder(&target, [0.0, 0.0, 1.0, 0.5]).unwrap();
    e.set_render_pipeline_state(&pipeline);
    e.set_blend_color(0.5, 0.25, 0.75, 0.5);
    e.draw_triangles(0, 3).unwrap();
    e.end_encoding();
    cb.commit();
    cb.device().wait_until_idle();
    assert_eq!(cb.status(), CommandBufferStatus::Completed, "{:?}", cb.error());
    let p = target.get_bytes();
    // r = 1 * 0.5 + 0 * 0.5 = 0.5 -> 128 (127.5 rounds to even); g = 0; b = 0 * 0.75 + 1 * 0.25 -> 64;
    // a = 1 * 1 - 1 * (128/255), the stored clear alpha: 127/255 (the colour factors would give 0 or 191)
    assert_eq!(p[(3 * 8 + 3) * 4..][..4], [128, 0, 64, 127]);
    assert_eq!(p[..4], [0, 0, 255, 128], "outside the triangle");
}

#[test]
fn a_fixed_point_target_stores_values_above_one_as_one() {
    let s = setup();
    let target = s.device.new_texture_2d(PixelFormat::Rgba8Unorm, 8, 8).unwrap();
    // Add with One/One and a destination of 0.5: red 1.0 + 0.5 would be 1.5 and is stored as 1.0
    let pipeline = pipeline_with(&s, vec![add(BlendFactor::One, BlendFactor::One)]);
    let cb = s.queue.new_command_buffer();
    let mut e = cb.new_render_command_encoder(&target, [0.5, 0.5, 0.5, 0.5]).unwrap();
    e.set_render_pipeline_state(&pipeline);
    e.draw_triangles(0, 3).unwrap();
    e.end_encoding();
    cb.commit();
    cb.device().wait_until_idle();
    assert_eq!(target.get_bytes()[(3 * 8 + 3) * 4..][..4], [255, 128, 128, 255]);
}

#[test]
fn the_write_mask_keeps_the_other_channels() {
    let s = setup();
    let target = s.device.new_texture_2d(PixelFormat::Rgba8Unorm, 8, 8).unwrap();
    // no blending: only red and blue are written
    let state = RenderPipelineColorAttachmentDescriptor { write_mask: [true, false, true, false], ..Default::default() };
    let pipeline = pipeline_with(&s, vec![state]);
    let cb = s.queue.new_command_buffer();
    let mut e = cb.new_render_command_encoder(&target, [0.2, 0.4, 0.6, 0.8]).unwrap();
    e.set_render_pipeline_state(&pipeline);
    e.draw_triangles(0, 3).unwrap();
    e.end_encoding();
    cb.commit();
    cb.device().wait_until_idle();
    let p = target.get_bytes();
    assert_eq!(p[(3 * 8 + 3) * 4..][..4], [255, 102, 0, 204], "red and blue are the source's, green and alpha stay");
    assert_eq!(p[..4], [51, 102, 153, 204]);
    // a mask that writes nothing leaves the picture as it was cleared
    let none = pipeline_with(&s, vec![RenderPipelineColorAttachmentDescriptor { write_mask: [false; 4], ..Default::default() }]);
    let cb = s.queue.new_command_buffer();
    let mut e = cb.new_render_command_encoder(&target, [0.2, 0.4, 0.6, 0.8]).unwrap();
    e.set_render_pipeline_state(&none);
    e.draw_triangles(0, 3).unwrap();
    e.end_encoding();
    cb.commit();
    cb.device().wait_until_idle();
    assert!(target.get_bytes().chunks(4).all(|c| c == [51, 102, 153, 204]));
}

#[test]
fn blending_off_ignores_the_factors() {
    let s = setup();
    // the factors say "drop the source", but blending is not enabled
    let state = RenderPipelineColorAttachmentDescriptor { blending_enabled: false, ..add(BlendFactor::Zero, BlendFactor::One) };
    close(blended(&s, state, [0.2, 0.4, 0.6, 0.8], [0.0; 4], 1), [1.0, 0.0, 0.0, 1.0]);
}

#[test]
fn each_attachment_has_its_own_blend_state() {
    let s = setup();
    let vs_lib = s.device.new_library_with_data(include_bytes!("data/samples/01_triangle.metallib")).unwrap();
    let fs_lib = s.device.new_library_with_data(include_bytes!("data/samples/23_render_outputs.metallib")).unwrap();
    // colour(0) is plain; colour(1) (written as (0, 0, 0, 1)) is added to what is there
    let descriptor = RenderPipelineDescriptor {
        vertex_function: Some(vs_lib.new_function("vs").unwrap()),
        fragment_function: Some(fs_lib.new_function("fs_outputs").unwrap()),
        color_attachments: vec![RenderPipelineColorAttachmentDescriptor::default(), add(BlendFactor::One, BlendFactor::One)],
        ..Default::default()
    };
    let pipeline = s.device.new_render_pipeline_state_with_descriptor(&descriptor).unwrap();
    let c0 = s.device.new_texture_2d(PixelFormat::Rgba32Float, 8, 8).unwrap();
    let c1 = s.device.new_texture_2d(PixelFormat::Rgba32Float, 8, 8).unwrap();
    let mut pass = RenderPassDescriptor::default();
    pass.set_color_attachment(0, &c0, Some([0.5; 4]));
    pass.set_color_attachment(1, &c1, Some([0.5; 4]));
    let cb = s.queue.new_command_buffer();
    let mut e = cb.new_render_command_encoder_with_descriptor(&pass).unwrap();
    e.set_render_pipeline_state(&pipeline);
    e.set_front_facing_winding(Winding::CounterClockwise);
    e.draw_triangles(0, 3).unwrap();
    e.end_encoding();
    cb.commit();
    cb.device().wait_until_idle();
    assert_eq!(cb.status(), CommandBufferStatus::Completed, "{:?}", cb.error());
    close(float_pixel(&c0, 3, 3), [1.0, 0.0, 0.0, 1.0]); // replaced
    close(float_pixel(&c1, 3, 3), [0.5, 0.5, 0.5, 1.5]); // (0, 0, 0, 1) + (0.5, 0.5, 0.5, 0.5)
}

#[test]
fn pipeline_descriptors_are_checked() {
    let s = setup();
    let library = s.device.new_library_with_data(include_bytes!("data/samples/01_triangle.metallib")).unwrap();
    let with = |colors: usize, vertex: bool, fragment: bool| RenderPipelineDescriptor {
        vertex_function: vertex.then(|| library.new_function("vs").unwrap()),
        fragment_function: fragment.then(|| library.new_function("fs").unwrap()),
        color_attachments: vec![RenderPipelineColorAttachmentDescriptor::default(); colors],
        ..Default::default()
    };
    assert!(s.device.new_render_pipeline_state_with_descriptor(&with(1, true, true)).is_ok());
    assert!(s.device.new_render_pipeline_state_with_descriptor(&with(8, true, true)).is_ok());
    assert!(s.device.new_render_pipeline_state_with_descriptor(&with(9, true, true)).is_err());
    assert!(s.device.new_render_pipeline_state_with_descriptor(&with(1, false, true)).is_err());
    assert!(s.device.new_render_pipeline_state_with_descriptor(&with(1, true, false)).is_err());
}

// ------------------------------------------------------------------------ indexed draws

fn u16s(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn u32s(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn draw_indexed(s: &Setup, target: &Texture, cull: CullMode, bytes: &[u8], offset: usize, ty: IndexType, count: usize) -> CommandBuffer {
    let indices = s.device.new_buffer_with_bytes(bytes, StorageMode::Shared).unwrap();
    let cb = s.queue.new_command_buffer();
    let mut e = cb.new_render_command_encoder(target, [0.0, 0.0, 1.0, 1.0]).unwrap();
    e.set_render_pipeline_state(&s.pipeline);
    e.set_cull_mode(cull);
    e.draw_indexed_triangles(count, ty, &indices, offset).unwrap();
    e.end_encoding();
    cb.commit();
    cb.device().wait_until_idle();
    cb
}

#[test]
fn indices_choose_the_vertices_and_their_order() {
    let s = setup();
    let drawn = |bytes: &[u8], offset, ty, count, cull| {
        let target = s.device.new_texture_2d(PixelFormat::Rgba8Unorm, 8, 8).unwrap();
        let cb = draw_indexed(&s, &target, cull, bytes, offset, ty, count);
        assert_eq!(cb.status(), CommandBufferStatus::Completed, "{:?}", cb.error());
        picture(&target) == TRIANGLE
    };
    // 0, 1, 2 is the order the plain draw uses, which is a back face; 0, 2, 1 is the other way round
    assert!(drawn(&u16s(&[0, 1, 2]), 0, IndexType::UInt16, 3, CullMode::None));
    assert!(!drawn(&u16s(&[0, 1, 2]), 0, IndexType::UInt16, 3, CullMode::Back));
    assert!(drawn(&u16s(&[0, 2, 1]), 0, IndexType::UInt16, 3, CullMode::Back));
    assert!(!drawn(&u16s(&[0, 2, 1]), 0, IndexType::UInt16, 3, CullMode::Front));
    // 32-bit indices, and a rotation of the same triangle is the same triangle
    assert!(drawn(&u32s(&[1, 2, 0]), 0, IndexType::UInt32, 3, CullMode::Back) == false);
    assert!(drawn(&u32s(&[2, 0, 1]), 0, IndexType::UInt32, 3, CullMode::Front));
    // an offset into the buffer: 4 bytes of 16-bit padding, then the indices; and one index too many
    assert!(drawn(&u16s(&[9, 9, 0, 2, 1, 7]), 4, IndexType::UInt16, 3, CullMode::Back));
    assert!(drawn(&u32s(&[9, 0, 2, 1]), 4, IndexType::UInt32, 3, CullMode::Back));
    // fewer than three indices, or none: nothing to draw
    assert!(!drawn(&u16s(&[0, 1, 2]), 0, IndexType::UInt16, 2, CullMode::None));
    assert!(!drawn(&u16s(&[0, 1, 2]), 0, IndexType::UInt16, 0, CullMode::None));
}

#[test]
fn the_primitive_id_counts_triangles_of_the_index_list() {
    let s = setup();
    let vs_lib = s.device.new_library_with_data(include_bytes!("data/samples/01_triangle.metallib")).unwrap();
    let fs_lib = s.device.new_library_with_data(include_bytes!("data/samples/23_render_outputs.metallib")).unwrap();
    let pipeline = s.device.new_render_pipeline_state(&vs_lib.new_function("vs").unwrap(), &fs_lib.new_function("fs_outputs").unwrap()).unwrap();
    // fs_outputs writes (primitive_id, 0, 0, 1) to colour(1); the same triangle twice, so the second wins
    let run = |count: usize| {
        let c0 = s.device.new_texture_2d(PixelFormat::Rgba8Unorm, 8, 8).unwrap();
        let c1 = s.device.new_texture_2d(PixelFormat::Rgba32Float, 8, 8).unwrap();
        let mut pass = RenderPassDescriptor::default();
        pass.set_color_attachment(0, &c0, Some([0.0; 4]));
        pass.set_color_attachment(1, &c1, Some([0.5; 4]));
        let indices = s.device.new_buffer_with_bytes(&u16s(&[0, 1, 2, 0, 1, 2, 0, 1, 2]), StorageMode::Shared).unwrap();
        let cb = s.queue.new_command_buffer();
        let mut e = cb.new_render_command_encoder_with_descriptor(&pass).unwrap();
        e.set_render_pipeline_state(&pipeline);
        e.draw_indexed_triangles(count, IndexType::UInt16, &indices, 0).unwrap();
        e.end_encoding();
        cb.commit();
        cb.device().wait_until_idle();
        assert_eq!(cb.status(), CommandBufferStatus::Completed, "{:?}", cb.error());
        float_pixel(&c1, 3, 3)
    };
    close(run(3), [0.0, 0.0, 0.0, 1.0]);
    close(run(6), [1.0, 0.0, 0.0, 1.0]);
    close(run(9), [2.0, 0.0, 0.0, 1.0]);
    close(run(7), [1.0, 0.0, 0.0, 1.0]); // 7 indices: two whole triangles (primitive 1 is the last), the seventh is ignored
}

#[test]
fn an_indexed_instanced_quad_has_no_gap_on_its_diagonal() {
    let device = Device::system_default();
    let queue = device.new_command_queue();
    let vs_lib = device.new_library_with_data(include_bytes!("data/samples/10_packed_and_instances.metallib")).unwrap();
    let fs_lib = device.new_library_with_data(include_bytes!("data/samples/01_triangle.metallib")).unwrap();
    let pipeline = device.new_render_pipeline_state(&vs_lib.new_function("vs_inst").unwrap(), &fs_lib.new_function("fs").unwrap()).unwrap();
    let target = device.new_texture_2d(PixelFormat::Rgba8Unorm, 16, 16).unwrap();
    // four corners and two triangles; the corners are numbered bottom left, top left, bottom right, top right
    let corners: Vec<u8> = [-0.3f32, -0.3, 0.0, -0.3, 0.3, 0.0, 0.3, -0.3, 0.0, 0.3, 0.3, 0.0].iter().flat_map(|f| f.to_le_bytes()).collect();
    let offsets: Vec<u8> = [-0.5f32, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0].iter().flat_map(|f| f.to_le_bytes()).collect();
    let (pos, off) = (device.new_buffer_with_bytes(&corners, StorageMode::Shared).unwrap(), device.new_buffer_with_bytes(&offsets, StorageMode::Shared).unwrap());
    let indices = device.new_buffer_with_bytes(&u32s(&[0, 1, 2, 2, 1, 3]), StorageMode::Shared).unwrap();
    let cb = queue.new_command_buffer();
    let mut e = cb.new_render_command_encoder(&target, [0.0, 0.0, 0.0, 1.0]).unwrap();
    e.set_render_pipeline_state(&pipeline);
    e.set_vertex_buffer(&off, 0, 0).unwrap();
    e.set_vertex_buffer(&pos, 0, 1).unwrap();
    e.draw_indexed_triangles_instanced(6, IndexType::UInt32, &indices, 0, 2).unwrap();
    e.end_encoding();
    cb.commit();
    cb.device().wait_until_idle();
    assert_eq!(cb.status(), CommandBufferStatus::Completed, "{:?}", cb.error());
    let p = target.get_bytes();
    let px = |x: usize, y: usize| p[(y * 16 + x) * 4..][..4].to_vec();
    // each quad covers x 2..=5 (instance 0) or 10..=13 (instance 1), and y 6..=9: 16 pixels each
    for y in 0..16 {
        for x in 0..16 {
            let want = match (x, y) {
                (2..=5, 6..=9) => vec![0, 128, 64, 255],
                (10..=13, 6..=9) => vec![26, 128, 64, 255],
                _ => vec![0, 0, 0, 255],
            };
            assert_eq!(px(x, y), want, "pixel ({x}, {y})");
        }
    }
}

#[test]
fn indexed_draws_check_their_arguments() {
    let s = setup();
    let target = s.device.new_texture_2d(PixelFormat::Rgba8Unorm, 8, 8).unwrap();
    let buf = s.device.new_buffer_with_bytes(&[0u8; 24], StorageMode::Shared).unwrap();
    let cb = s.queue.new_command_buffer();
    let mut e = cb.new_render_command_encoder(&target, [0.0; 4]).unwrap();
    // without a pipeline
    assert!(e.draw_indexed_triangles(3, IndexType::UInt16, &buf, 0).is_err());
    e.set_render_pipeline_state(&s.pipeline);
    assert!(e.draw_indexed_triangles(3, IndexType::UInt16, &buf, 0).is_ok());
    assert!(e.draw_indexed_triangles(12, IndexType::UInt16, &buf, 0).is_ok(), "exactly to the end");
    assert!(e.draw_indexed_triangles(13, IndexType::UInt16, &buf, 0).is_err(), "one index too many");
    assert!(e.draw_indexed_triangles(5, IndexType::UInt32, &buf, 4).is_ok(), "4 + 5 * 4 is exactly the end");
    assert!(e.draw_indexed_triangles(6, IndexType::UInt32, &buf, 4).is_err(), "one more index than there is room for");
    assert!(e.draw_indexed_triangles(6, IndexType::UInt32, &buf, 8).is_err(), "offset + indices past the end");
    assert!(e.draw_indexed_triangles(3, IndexType::UInt16, &buf, 1).is_err(), "odd offset for 16-bit indices");
    assert!(e.draw_indexed_triangles(3, IndexType::UInt32, &buf, 2).is_err(), "offset not a multiple of 4");
    assert!(e.draw_indexed_triangles(usize::MAX, IndexType::UInt16, &buf, 0).is_err(), "overflow");
    assert!(e.draw_indexed_triangles(3, IndexType::UInt16, &buf, usize::MAX - 1).is_err(), "overflow of the offset");
    assert_eq!((IndexType::UInt16.size(), IndexType::UInt32.size()), (2, 4));
    e.end_encoding();
}

// ------------------------------------------------------------- lines and triangle strips

/// 16x16 float targets, `vs_inst` (positions from a buffer, colour (0, 0.5, 0.25, 1) for instance 0)
/// and an additive pipeline: a pixel drawn once has green 0.5, twice 1.0.
struct Geo {
    device: Device,
    queue: CommandQueue,
    additive: RenderPipelineState,
    plain: RenderPipelineState,
}

fn geo() -> Geo {
    let device = Device::system_default();
    let vs_lib = device.new_library_with_data(include_bytes!("data/samples/10_packed_and_instances.metallib")).unwrap();
    let fs_lib = device.new_library_with_data(include_bytes!("data/samples/01_triangle.metallib")).unwrap();
    let make = |colors: Vec<RenderPipelineColorAttachmentDescriptor>| {
        let d = RenderPipelineDescriptor { vertex_function: Some(vs_lib.new_function("vs_inst").unwrap()), fragment_function: Some(fs_lib.new_function("fs").unwrap()), color_attachments: colors, ..Default::default() };
        device.new_render_pipeline_state_with_descriptor(&d).unwrap()
    };
    let additive = make(vec![add(BlendFactor::One, BlendFactor::One)]);
    let plain = make(vec![]);
    let queue = device.new_command_queue();
    Geo { device, queue, additive, plain }
}

fn positions(p: &[[f32; 3]]) -> Vec<u8> {
    p.iter().flatten().flat_map(|f| f.to_le_bytes()).collect()
}

impl Geo {
    /// Draw with `f` on a 16x16 float target (additive); returns (x, y, times drawn) for every lit pixel.
    fn lit(&self, p: &[[f32; 3]], f: impl FnOnce(&mut RenderCommandEncoder, &Buffer)) -> Vec<(usize, usize, u32)> {
        let target = self.device.new_texture_2d(PixelFormat::Rgba32Float, 16, 16).unwrap();
        let pos = self.device.new_buffer_with_bytes(&positions(p), StorageMode::Shared).unwrap();
        // one offset (a float4) for each of up to two instances
        let off = self.device.new_buffer_with_bytes(&[0u8; 32], StorageMode::Shared).unwrap();
        let cb = self.queue.new_command_buffer();
        let mut e = cb.new_render_command_encoder(&target, [0.0; 4]).unwrap();
        e.set_render_pipeline_state(&self.additive);
        e.set_vertex_buffer(&off, 0, 0).unwrap();
        e.set_vertex_buffer(&pos, 0, 1).unwrap();
        f(&mut e, &pos);
        e.end_encoding();
        cb.commit();
        cb.device().wait_until_idle();
        assert_eq!(cb.status(), CommandBufferStatus::Completed, "{:?}", cb.error());
        let b = target.get_bytes();
        let g = |x: usize, y: usize| f32::from_le_bytes(b[((y * 16 + x) * 4 + 1) * 4..][..4].try_into().unwrap());
        let mut out = Vec::new();
        for y in 0..16 {
            for x in 0..16 {
                if g(x, y) != 0.0 {
                    out.push((x, y, (g(x, y) / 0.5).round() as u32));
                    assert!((g(x, y) / 0.5 - (g(x, y) / 0.5).round()).abs() < 1e-5, "unexpected green {} at ({x}, {y})", g(x, y));
                }
            }
        }
        out
    }
}

fn once(pixels: impl IntoIterator<Item = (usize, usize)>) -> Vec<(usize, usize, u32)> {
    let mut v: Vec<_> = pixels.into_iter().map(|(x, y)| (x, y, 1)).collect();
    v.sort_by_key(|&(x, y, _)| (y, x));
    v
}

#[test]
fn lines_light_one_pixel_per_step_along_the_longer_direction() {
    let g = geo();
    let line = |a: [f32; 3], b: [f32; 3]| g.lit(&[a, b], |e, _| e.draw_primitives(PrimitiveType::Line, 0, 2).unwrap());
    // window space is 16x16 and y points down: NDC (x, y) is at ((x + 1) * 8, (1 - y) * 8)
    assert_eq!(line([-0.5, 0.0, 0.0], [0.5, 0.0, 0.0]), once((4..12).map(|x| (x, 8))), "horizontal");
    assert_eq!(line([0.0, -0.5, 0.0], [0.0, 0.5, 0.0]), once((4..12).map(|y| (8, y))), "vertical");
    assert_eq!(line([0.5, 0.0, 0.0], [-0.5, 0.0, 0.0]), once((4..12).map(|x| (x, 8))), "the other way round");
    assert_eq!(line([-0.5, -0.5, 0.0], [0.5, 0.5, 0.0]), once((0..8).map(|i| (4 + i, 11 - i))), "a diagonal");
    // dy / dx = -1/4: the row changes halfway
    let shallow = line([-0.5, 0.0, 0.0], [0.5, 0.25, 0.0]);
    assert_eq!(shallow, once((4..12).map(|x| (x, if x < 8 { 7 } else { 6 }))), "a shallow line");
    // a line with both ends at the same place draws nothing
    assert!(line([0.2, 0.2, 0.0], [0.2, 0.2, 0.0]).is_empty());
}

#[test]
fn line_lists_and_strips_share_no_pixel_twice() {
    let g = geo();
    let row = |a: usize, b: usize| once((a..b).map(|x| (x, 8)));
    let p = [[-0.5, 0.0, 0.0], [0.0, 0.0, 0.0], [0.5, 0.0, 0.0]];
    // a strip: the shared end belongs to one of the two segments
    assert_eq!(g.lit(&p, |e, _| e.draw_primitives(PrimitiveType::LineStrip, 0, 3).unwrap()), row(4, 12));
    // a list of two lines does not connect them; the vertex left over at the end is ignored
    let q = [[-0.75, 0.0, 0.0], [-0.25, 0.0, 0.0], [0.25, 0.0, 0.0], [0.75, 0.0, 0.0], [0.9, 0.9, 0.0]];
    let mut want = row(2, 6);
    want.extend(row(10, 14));
    want.sort_by_key(|&(x, y, _)| (y, x));
    assert_eq!(g.lit(&q, |e, _| e.draw_primitives(PrimitiveType::Line, 0, 5).unwrap()), want);
    // a strip of one vertex has no segment
    assert!(g.lit(&p, |e, _| e.draw_primitives(PrimitiveType::LineStrip, 0, 1).unwrap()).is_empty());
    // the vertex range: the strip of the last two vertices only
    assert_eq!(g.lit(&p, |e, _| e.draw_primitives(PrimitiveType::LineStrip, 1, 2).unwrap()), row(8, 12));
}

#[test]
fn indexed_lines_and_instances() {
    let g = geo();
    let p = [[-0.5, 0.0, 0.0], [0.0, 0.0, 0.0], [0.5, 0.0, 0.0]];
    let idx = |v: &[u16]| g.device.new_buffer_with_bytes(&u16s(v), StorageMode::Shared).unwrap();
    // the line from vertex 2 to vertex 0, through the index buffer
    let b = idx(&[2, 0]);
    let got = g.lit(&p, |e, _| e.draw_indexed_primitives(PrimitiveType::Line, 2, IndexType::UInt16, &b, 0).unwrap());
    assert_eq!(got, once((4..12).map(|x| (x, 8))));
    // two instances of the same line: every pixel twice
    let two = g.lit(&p, |e, _| e.draw_primitives_instanced(PrimitiveType::LineStrip, 0, 3, 2).unwrap());
    assert_eq!(two.len(), 8);
    assert!(two.iter().all(|&(_, y, n)| y == 8 && n == 2), "every pixel is drawn once per instance: {two:?}");
}

#[test]
fn a_line_is_interpolated_along_its_length() {
    let g = geo();
    let depth = g.device.new_texture_2d(PixelFormat::Depth32Float, 16, 16).unwrap();
    let target = g.device.new_texture_2d(PixelFormat::Rgba8Unorm, 16, 16).unwrap();
    // the depth of the ends is 0 and 1; the line goes from window x = 2 to x = 14
    let pos = g.device.new_buffer_with_bytes(&positions(&[[-0.75, 0.0, 0.0], [0.75, 0.0, 1.0]]), StorageMode::Shared).unwrap();
    let off = g.device.new_buffer_with_bytes(&[0u8; 16], StorageMode::Shared).unwrap();
    let mut pass = RenderPassDescriptor::default();
    pass.set_color_attachment(0, &target, Some([0.0; 4]));
    pass.set_depth_attachment(&depth, Some(1.0));
    let cb = g.queue.new_command_buffer();
    let mut e = cb.new_render_command_encoder_with_descriptor(&pass).unwrap();
    e.set_render_pipeline_state(&g.plain);
    e.set_depth_stencil_state(&g.device.new_depth_stencil_state(&DepthStencilDescriptor { depth_compare: Compare::Always, depth_write_enabled: true, ..Default::default() }));
    e.set_vertex_buffer(&off, 0, 0).unwrap();
    e.set_vertex_buffer(&pos, 0, 1).unwrap();
    e.draw_primitives(PrimitiveType::Line, 0, 2).unwrap();
    e.end_encoding();
    cb.commit();
    cb.device().wait_until_idle();
    assert_eq!(cb.status(), CommandBufferStatus::Completed, "{:?}", cb.error());
    let d = depth_values(&depth);
    for x in 0..16 {
        let want = if (2..14).contains(&x) { (x as f32 + 0.5 - 2.0) / 12.0 } else { 1.0 };
        assert!((d[8 * 16 + x] - want).abs() < 1e-6, "depth at x = {x}: {} instead of {want}", d[8 * 16 + x]);
    }
    assert!(d[..8 * 16].iter().all(|&v| v == 1.0), "nothing above the line");
}

#[test]
fn lines_are_clipped_and_scissored() {
    let g = geo();
    let row = |a: usize, b: usize| once((a..b).map(|x| (x, 8)));
    // from behind the near plane to in front of it: only the half in front is drawn
    let cut = g.lit(&[[-0.5, 0.0, -1.0], [0.5, 0.0, 1.0]], |e, _| e.draw_primitives(PrimitiveType::Line, 0, 2).unwrap());
    assert_eq!(cut, row(8, 12));
    // beyond the far plane the fragments are dropped: depth 0.5 at the start, 1.5 at the end
    let far = g.lit(&[[-0.5, 0.0, 0.5], [0.5, 0.0, 1.5]], |e, _| e.draw_primitives(PrimitiveType::Line, 0, 2).unwrap());
    assert_eq!(far, row(4, 8));
    // entirely behind it
    assert!(g.lit(&[[-0.5, 0.0, -1.0], [0.5, 0.0, -0.5]], |e, _| e.draw_primitives(PrimitiveType::Line, 0, 2).unwrap()).is_empty());
    // far outside the window on both sides: the row across the whole target, and no endless loop
    assert_eq!(g.lit(&[[-1000.0, 0.0, 0.0], [1000.0, 0.0, 0.0]], |e, _| e.draw_primitives(PrimitiveType::Line, 0, 2).unwrap()), row(0, 16));
    assert!(g.lit(&[[-1000.0, 5.0, 0.0], [1000.0, 5.0, 0.0]], |e, _| e.draw_primitives(PrimitiveType::Line, 0, 2).unwrap()).is_empty(), "above the target");
    // the scissor rectangle: columns 6..10 of the row
    let scissored = g.lit(&[[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0]], |e, _| {
        e.set_scissor_rect(6, 0, 4, 16).unwrap();
        e.draw_primitives(PrimitiveType::Line, 0, 2).unwrap()
    });
    assert_eq!(scissored, row(6, 10));
    // and a rectangle that leaves the row out
    let above = g.lit(&[[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0]], |e, _| {
        e.set_scissor_rect(0, 0, 16, 8).unwrap();
        e.draw_primitives(PrimitiveType::Line, 0, 2).unwrap()
    });
    assert!(above.is_empty());
}

fn quad() -> [[f32; 3]; 4] {
    // bottom left, top left, bottom right, top right
    [[-0.5, -0.5, 0.0], [-0.5, 0.5, 0.0], [0.5, -0.5, 0.0], [0.5, 0.5, 0.0]]
}

#[test]
fn a_triangle_strip_covers_a_quad_exactly_once() {
    let g = geo();
    let square = once((4..12).flat_map(|y| (4..12).map(move |x| (x, y))));
    assert_eq!(g.lit(&quad(), |e, _| e.draw_primitives(PrimitiveType::TriangleStrip, 0, 4).unwrap()), square, "no gap and no overlap on the diagonal");
    // fewer than three vertices: nothing
    assert!(g.lit(&quad(), |e, _| e.draw_primitives(PrimitiveType::TriangleStrip, 0, 2).unwrap()).is_empty());
    // as a plain triangle list the same four vertices make only the first triangle
    let list = g.lit(&quad(), |e, _| e.draw_primitives(PrimitiveType::Triangle, 0, 4).unwrap());
    assert!(!list.is_empty() && list.len() < 64);
    // indexed, in the opposite order: still the whole quad, once
    let idx = g.device.new_buffer_with_bytes(&u16s(&[3, 2, 1, 0]), StorageMode::Shared).unwrap();
    assert_eq!(g.lit(&quad(), |e, _| e.draw_indexed_primitives(PrimitiveType::TriangleStrip, 4, IndexType::UInt16, &idx, 0).unwrap()), square);
}

#[test]
fn every_triangle_of_a_strip_faces_the_same_way() {
    let g = geo();
    // on the screen both triangles are clockwise: front faces with Metal's default winding
    let drawn = |cull, winding| g.lit(&quad(), |e, _| {
        e.set_cull_mode(cull);
        e.set_front_facing_winding(winding);
        e.draw_primitives(PrimitiveType::TriangleStrip, 0, 4).unwrap()
    });
    assert_eq!(drawn(CullMode::Back, Winding::Clockwise).len(), 64);
    assert_eq!(drawn(CullMode::None, Winding::Clockwise).len(), 64);
    assert!(drawn(CullMode::Front, Winding::Clockwise).is_empty(), "both are front faces: both are culled, not just one");
    assert!(drawn(CullMode::Back, Winding::CounterClockwise).is_empty(), "both are back faces: neither is drawn");
    assert_eq!(drawn(CullMode::Front, Winding::CounterClockwise).len(), 64);
}

#[test]
fn the_primitive_id_counts_the_triangles_of_a_strip() {
    let g = geo();
    // fs_outputs writes (primitive_id, 0, 0, 1) to colour(1)
    let fs_lib = g.device.new_library_with_data(include_bytes!("data/samples/23_render_outputs.metallib")).unwrap();
    let vs_lib = g.device.new_library_with_data(include_bytes!("data/samples/10_packed_and_instances.metallib")).unwrap();
    let pipeline = g.device.new_render_pipeline_state(&vs_lib.new_function("vs_inst").unwrap(), &fs_lib.new_function("fs_outputs").unwrap()).unwrap();
    // five vertices zig-zag along x: three triangles
    let p = [[-0.75, -0.5, 0.0], [-0.75, 0.5, 0.0], [-0.25, -0.5, 0.0], [-0.25, 0.5, 0.0], [0.25, -0.5, 0.0]];
    let c0 = g.device.new_texture_2d(PixelFormat::Rgba8Unorm, 16, 16).unwrap();
    let c1 = g.device.new_texture_2d(PixelFormat::Rgba32Float, 16, 16).unwrap();
    let mut pass = RenderPassDescriptor::default();
    pass.set_color_attachment(0, &c0, Some([0.0; 4]));
    pass.set_color_attachment(1, &c1, Some([-1.0; 4]));
    let pos = g.device.new_buffer_with_bytes(&positions(&p), StorageMode::Shared).unwrap();
    let off = g.device.new_buffer_with_bytes(&[0u8; 16], StorageMode::Shared).unwrap();
    let cb = g.queue.new_command_buffer();
    let mut e = cb.new_render_command_encoder_with_descriptor(&pass).unwrap();
    e.set_render_pipeline_state(&pipeline);
    e.set_vertex_buffer(&off, 0, 0).unwrap();
    e.set_vertex_buffer(&pos, 0, 1).unwrap();
    e.draw_primitives(PrimitiveType::TriangleStrip, 0, 5).unwrap();
    e.end_encoding();
    cb.commit();
    cb.device().wait_until_idle();
    assert_eq!(cb.status(), CommandBufferStatus::Completed, "{:?}", cb.error());
    let b = c1.get_bytes();
    let r = |x: usize, y: usize| f32::from_le_bytes(b[(y * 16 + x) * 16..][..4].try_into().unwrap());
    // one pixel inside each triangle (window space: 16x16, so the triangles are at x 2..10)
    assert_eq!(r(3, 10), 0.0, "first triangle");
    assert_eq!(r(5, 6), 1.0, "second triangle");
    assert_eq!(r(8, 10), 2.0, "third triangle");
    assert_eq!(r(14, 8), -1.0, "outside");
}
