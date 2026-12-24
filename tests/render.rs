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
    let state = |compare, write| s.device.new_depth_stencil_state(&DepthStencilDescriptor { depth_compare: compare, depth_write_enabled: write });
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
    assert_eq!(picture(&target), TRIANGLE, "loaded, not cleared");
    // clear: gone
    let cb = s.queue.new_command_buffer();
    let e = cb.new_render_command_encoder(&target, [0.0, 1.0, 0.0, 1.0]).unwrap();
    e.end_encoding();
    cb.commit();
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
        e.set_depth_stencil_state(&s.device.new_depth_stencil_state(&DepthStencilDescriptor { depth_compare: Compare::Always, depth_write_enabled: true }));
        e.set_viewport(Viewport { origin_x: 0.0, origin_y: 0.0, width: 8.0, height: 8.0, znear: 0.4, zfar: 1.0 });
        e.draw_triangles(0, 3).unwrap();
        e.end_encoding();
        cb.commit();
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
