//! The stencil test, operation by operation: the rules of Metal's `MTLStencilDescriptor`, checked on
//! the one-triangle sample (pixel (3, 3) is inside it, (0, 0) is outside).

use openmetal::runtime::*;

struct Rig {
    device: Device,
    queue: CommandQueue,
    pipeline: RenderPipelineState,
}

fn rig() -> Rig {
    let device = Device::system_default();
    let lib = device.new_library_with_data(include_bytes!("data/samples/01_triangle.metallib")).unwrap();
    let pipeline = device.new_render_pipeline_state(&lib.new_function("vs").unwrap(), &lib.new_function("fs").unwrap()).unwrap();
    let queue = device.new_command_queue();
    Rig { device, queue, pipeline }
}

fn side(compare: Compare, stencil_fail: StencilOperation, depth_fail: StencilOperation, pass: StencilOperation) -> StencilDescriptor {
    StencilDescriptor { stencil_compare_function: compare, stencil_failure_operation: stencil_fail, depth_failure_operation: depth_fail, depth_stencil_pass_operation: pass, ..Default::default() }
}

fn pass_op(op: StencilOperation) -> StencilDescriptor {
    side(Compare::Always, StencilOperation::Keep, StencilOperation::Keep, op)
}

struct Run {
    inside: u8,
    outside: u8,
}

impl Rig {
    /// One draw of the triangle onto a stencil buffer holding `initial`. `depth`: the clear value of
    /// a depth buffer and the depth compare function, if there is a depth test.
    fn draw(&self, initial: u8, front: Option<StencilDescriptor>, back: Option<StencilDescriptor>, refs: (u32, u32), winding: Winding, depth: Option<(f32, Compare)>) -> Run {
        let stencil = self.device.new_texture_2d(PixelFormat::Stencil8, 8, 8).unwrap();
        let target = self.device.new_texture_2d(PixelFormat::Rgba8Unorm, 8, 8).unwrap();
        let mut pass = RenderPassDescriptor::default();
        pass.set_color_attachment(0, &target, Some([0.0; 4]));
        pass.set_stencil_attachment(&stencil, Some(initial));
        let depth_texture = depth.map(|(clear, _)| {
            let t = self.device.new_texture_2d(PixelFormat::Depth32Float, 8, 8).unwrap();
            pass.set_depth_attachment(&t, Some(clear));
            t
        });
        let state = self.device.new_depth_stencil_state(&DepthStencilDescriptor {
            depth_compare: depth.map_or(Compare::Always, |d| d.1),
            depth_write_enabled: depth.is_some(),
            front_face_stencil: front,
            back_face_stencil: back,
        });
        let cb = self.queue.new_command_buffer();
        let mut e = cb.new_render_command_encoder_with_descriptor(&pass).unwrap();
        e.set_render_pipeline_state(&self.pipeline);
        e.set_front_facing_winding(winding);
        e.set_depth_stencil_state(&state);
        e.set_stencil_reference_values(refs.0, refs.1);
        e.draw_triangles(0, 3).unwrap();
        e.end_encoding();
        cb.commit();
        cb.device().wait_until_idle();
        assert_eq!(cb.status(), CommandBufferStatus::Completed, "{:?}", cb.error());
        drop(depth_texture);
        let b = stencil.get_bytes();
        Run { inside: b[3 * 8 + 3], outside: b[0] }
    }

    /// The triangle is a back face with Metal's default winding.
    fn back(&self, initial: u8, s: StencilDescriptor, reference: u32) -> Run {
        self.draw(initial, None, Some(s), (reference, reference), Winding::Clockwise, None)
    }
}

use StencilOperation::*;

#[test]
fn every_operation_on_a_value() {
    let r = rig();
    // (operation, stored value, reference, result)
    let cases = [
        (Keep, 5, 9, 5),
        (Zero, 5, 9, 0),
        (Replace, 5, 9, 9),
        (IncrementClamp, 5, 9, 6),
        (IncrementClamp, 255, 9, 255),
        (DecrementClamp, 5, 9, 4),
        (DecrementClamp, 0, 9, 0),
        (Invert, 5, 9, 250),
        (Invert, 0xF0, 9, 0x0F),
        (IncrementWrap, 5, 9, 6),
        (IncrementWrap, 255, 9, 0),
        (DecrementWrap, 5, 9, 4),
        (DecrementWrap, 0, 9, 255),
    ];
    for (op, stored, reference, want) in cases {
        let run = r.back(stored, pass_op(op), reference);
        assert_eq!(run.inside, want, "{op:?} on {stored}");
        assert_eq!(run.outside, stored, "{op:?}: outside the triangle nothing changes");
    }
}

#[test]
fn the_write_mask_limits_which_bits_change() {
    let r = rig();
    let masked = |op, stored, reference, mask| r.back(stored, StencilDescriptor { write_mask: mask, ..pass_op(op) }, reference).inside;
    // new = (old & !mask) | (value & mask)
    assert_eq!(masked(Replace, 0xF0, 0xAB, 0x0F), 0xFB);
    assert_eq!(masked(Zero, 0xFF, 0, 0x3C), 0xC3);
    assert_eq!(masked(Invert, 0b1010_1010, 0, 0b0000_1111), 0b1010_0101);
    assert_eq!(masked(Replace, 0x12, 0xFF, 0), 0x12, "a mask of 0 writes nothing");
    // an increment works on the whole value, and only the masked bits of the result are stored
    assert_eq!(masked(IncrementWrap, 0x0F, 0, 0xF0), 0x1F);
}

#[test]
fn every_compare_function_against_the_stored_value() {
    let r = rig();
    // the reference is the new value: `Less` passes when reference < stored. A pass inverts the
    // stored value and a failure zeroes it, so the result says which it was (they never coincide
    // for the stored value 5, even when the reference equals it).
    let outcome = |compare, stored: u8, reference| {
        let s = side(compare, Zero, Keep, Invert);
        let got = r.back(stored, s, reference).inside;
        if got == !stored {
            "pass"
        } else if got == 0 {
            "fail"
        } else {
            panic!("neither: {got}")
        }
    };
    let table = [
        (Compare::Never, ["fail", "fail", "fail"]),
        (Compare::Always, ["pass", "pass", "pass"]),
        // reference below, equal to, above the stored value 5
        (Compare::Less, ["pass", "fail", "fail"]),
        (Compare::LessEqual, ["pass", "pass", "fail"]),
        (Compare::Equal, ["fail", "pass", "fail"]),
        (Compare::NotEqual, ["pass", "fail", "pass"]),
        (Compare::GreaterEqual, ["fail", "pass", "pass"]),
        (Compare::Greater, ["fail", "fail", "pass"]),
    ];
    for (compare, want) in table {
        let got = [outcome(compare, 5, 2), outcome(compare, 5, 5), outcome(compare, 5, 9)];
        assert_eq!(got, want, "{compare:?} with the reference 2, 5, 9 against 5");
    }
}

#[test]
fn the_read_mask_hides_bits_from_the_comparison() {
    let r = rig();
    let equal = |read_mask| {
        let s = StencilDescriptor { read_mask, ..side(Compare::Equal, Replace, Keep, Keep) };
        // reference 0b1010_1010, stored 0b0000_1010: equal under the mask 0x0F, different without it
        r.back(0b0000_1010, s, 0b1010_1010).inside == 0b0000_1010
    };
    assert!(equal(0x0F), "the high bits are masked away");
    assert!(!equal(0xFF), "all bits count: the test fails");
    assert!(equal(0));
}

#[test]
fn which_operation_runs_for_a_stencil_failure_a_depth_failure_and_a_pass() {
    let r = rig();
    // stencil failure: Invert; depth failure: Replace; pass: Zero. Stored 0x5A, reference 0x11.
    let ops = |compare| side(compare, Invert, Replace, Zero);
    let go = |compare, depth| r.draw(0x5A, None, Some(ops(compare)), (0x11, 0x11), Winding::Clockwise, depth).inside;
    // the stencil test fails: its failure operation, even though the depth test would fail as well
    assert_eq!(go(Compare::Never, Some((0.0, Compare::Less))), !0x5A);
    // the stencil test passes, the depth test fails (z = 0 is not below the cleared 0.0)
    assert_eq!(go(Compare::Always, Some((0.0, Compare::Less))), 0x11);
    // both pass (the depth buffer is cleared to 1.0)
    assert_eq!(go(Compare::Always, Some((1.0, Compare::Less))), 0);
    // without a depth test the depth failure cannot happen
    assert_eq!(go(Compare::Always, None), 0);
}

#[test]
fn front_and_back_faces_use_their_own_state_and_reference() {
    let r = rig();
    let front = pass_op(Zero);
    let back = pass_op(Replace);
    // the sample triangle is a back face with clockwise front faces, a front face with the other winding
    let draw = |winding| r.draw(0x77, Some(front), Some(back), (3, 9), winding, None).inside;
    assert_eq!(draw(Winding::Clockwise), 9, "back face: Replace with the back reference");
    assert_eq!(draw(Winding::CounterClockwise), 0, "front face: Zero");
    // each side uses its own reference value
    let front_replace = pass_op(Replace);
    assert_eq!(r.draw(0, Some(front_replace), Some(back), (3, 9), Winding::CounterClockwise, None).inside, 3);
    assert_eq!(r.draw(0, Some(front_replace), Some(back), (3, 9), Winding::Clockwise, None).inside, 9);
}

#[test]
fn a_state_without_stencil_leaves_the_buffer_alone() {
    let r = rig();
    // no descriptor for either side: no stencil test, and nothing is written even with a stencil attachment
    let run = r.draw(0x42, None, None, (1, 1), Winding::Clockwise, None);
    assert_eq!((run.inside, run.outside), (0x42, 0x42));
    // a descriptor only for the front face: a back face is not tested or written
    let run = r.draw(0x42, Some(pass_op(Replace)), None, (1, 1), Winding::Clockwise, None);
    assert_eq!(run.inside, 0x42);
}

#[test]
fn the_stencil_test_decides_whether_colour_is_written() {
    let r = rig();
    let stencil = r.device.new_texture_2d(PixelFormat::Stencil8, 8, 8).unwrap();
    let target = r.device.new_texture_2d(PixelFormat::Rgba8Unorm, 8, 8).unwrap();
    let mut pass = RenderPassDescriptor::default();
    pass.set_color_attachment(0, &target, Some([0.0, 0.0, 1.0, 1.0]));
    pass.set_stencil_attachment(&stencil, Some(0));
    let go = |compare| {
        let s = side(compare, Keep, Keep, Keep);
        let state = r.device.new_depth_stencil_state(&DepthStencilDescriptor { front_face_stencil: Some(s), back_face_stencil: Some(s), ..Default::default() });
        let cb = r.queue.new_command_buffer();
        let mut e = cb.new_render_command_encoder_with_descriptor(&pass).unwrap();
        e.set_render_pipeline_state(&r.pipeline);
        e.set_depth_stencil_state(&state);
        e.set_stencil_reference_value(0);
        e.draw_triangles(0, 3).unwrap();
        e.end_encoding();
        cb.commit();
        cb.device().wait_until_idle();
        assert_eq!(cb.status(), CommandBufferStatus::Completed, "{:?}", cb.error());
        target.get_bytes()[(3 * 8 + 3) * 4..][..4].to_vec()
    };
    assert_eq!(go(Compare::Always), vec![255, 0, 0, 255], "passes: red");
    assert_eq!(go(Compare::Never), vec![0, 0, 255, 255], "fails: the clear colour");
    assert_eq!(go(Compare::Equal), vec![255, 0, 0, 255], "reference 0 equals the cleared stencil value 0");
    assert_eq!(go(Compare::Less), vec![0, 0, 255, 255], "0 < 0 is false");
}
