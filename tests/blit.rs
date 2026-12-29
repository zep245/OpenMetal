//! The blit command encoder: copies and fills of buffers and textures.

use openmetal::runtime::*;

fn setup() -> (Device, CommandQueue) {
    let device = Device::system_default();
    let queue = device.new_command_queue();
    (device, queue)
}

#[test]
fn copies_between_buffers_with_offsets() {
    let (device, queue) = setup();
    let src = device.new_buffer_with_bytes(&[1, 2, 3, 4, 5, 6, 7, 8], StorageMode::Shared).unwrap();
    let dst = device.new_buffer(8, StorageMode::Shared).unwrap();
    let cb = queue.new_command_buffer();
    let mut enc = cb.new_blit_command_encoder().unwrap();
    enc.copy_from_buffer(&src, 2, &dst, 4, 4).unwrap();
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    assert_eq!(cb.status(), CommandBufferStatus::Completed);
    assert_eq!(dst.read_bytes(0, 8).unwrap(), vec![0, 0, 0, 0, 3, 4, 5, 6]);
}

#[test]
fn fills_a_range() {
    let (device, queue) = setup();
    let buf = device.new_buffer_with_bytes(&[9; 8], StorageMode::Shared).unwrap();
    let cb = queue.new_command_buffer();
    let mut enc = cb.new_blit_command_encoder().unwrap();
    enc.fill_buffer(&buf, 2, 4, 0xAB).unwrap();
    enc.end_encoding();
    cb.commit();
    cb.device().wait_until_idle();
    assert_eq!(buf.read_bytes(0, 8).unwrap(), vec![9, 9, 0xAB, 0xAB, 0xAB, 0xAB, 9, 9]);
}

#[test]
fn commands_run_in_encoding_order() {
    let (device, queue) = setup();
    let a = device.new_buffer(4, StorageMode::Shared).unwrap();
    let b = device.new_buffer(4, StorageMode::Shared).unwrap();
    let cb = queue.new_command_buffer();
    let mut enc = cb.new_blit_command_encoder().unwrap();
    enc.fill_buffer(&a, 0, 4, 7).unwrap();
    enc.copy_from_buffer(&a, 0, &b, 0, 4).unwrap();
    enc.fill_buffer(&a, 0, 4, 1).unwrap();
    enc.end_encoding();
    cb.commit();
    cb.device().wait_until_idle();
    assert_eq!(b.read_bytes(0, 4).unwrap(), vec![7; 4]);
    assert_eq!(a.read_bytes(0, 4).unwrap(), vec![1; 4]);
}

#[test]
fn rejects_bad_ranges() {
    let (device, queue) = setup();
    let a = device.new_buffer(8, StorageMode::Shared).unwrap();
    let b = device.new_buffer(4, StorageMode::Shared).unwrap();
    let cb = queue.new_command_buffer();
    let mut enc = cb.new_blit_command_encoder().unwrap();
    assert!(enc.copy_from_buffer(&a, 0, &b, 0, 8).is_err());
    assert!(enc.copy_from_buffer(&a, 6, &b, 0, 4).is_err());
    assert!(enc.copy_from_buffer(&a, usize::MAX, &b, 0, 2).is_err());
    assert!(enc.copy_from_buffer(&a, 0, &a, 4, 6).is_err()); // overlap
    assert!(enc.fill_buffer(&b, 2, 4, 0).is_err());
    enc.end_encoding();
}

#[test]
fn only_one_encoder_at_a_time() {
    let (_device, queue) = setup();
    let cb = queue.new_command_buffer();
    let enc = cb.new_blit_command_encoder().unwrap();
    assert!(cb.new_blit_command_encoder().is_err());
    assert!(cb.new_compute_command_encoder().is_err());
    enc.end_encoding();
    assert!(cb.new_compute_command_encoder().is_ok());
}

#[test]
fn blit_then_compute_in_one_command_buffer() {
    const ADD: &[u8] = include_bytes!("data/samples/07_compute.metallib");
    let (device, queue) = setup();
    let lib = device.new_library_with_data(ADD).unwrap();
    let pipeline = device.new_compute_pipeline_state(&lib.new_function("k_add").unwrap()).unwrap();
    let a = device.new_buffer(16, StorageMode::Shared).unwrap();
    let b = device.new_buffer(16, StorageMode::Shared).unwrap();
    let out = device.new_buffer(16, StorageMode::Shared).unwrap();
    let staging = device.new_buffer_with_bytes(
        &[1.0f32, 2.0, 3.0, 4.0].iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<_>>(),
        StorageMode::Shared,
    ).unwrap();
    b.write(&[10.0f32, 20.0, 30.0, 40.0]).unwrap();

    let cb = queue.new_command_buffer();
    let mut blit = cb.new_blit_command_encoder().unwrap();
    blit.copy_from_buffer(&staging, 0, &a, 0, 16).unwrap();
    blit.end_encoding();
    let mut enc = cb.new_compute_command_encoder().unwrap();
    enc.set_compute_pipeline_state(&pipeline);
    enc.set_buffer(Some(&a), 0, 0).unwrap();
    enc.set_buffer(Some(&b), 0, 1).unwrap();
    enc.set_buffer(Some(&out), 0, 2).unwrap();
    enc.dispatch_threads(Size::d1(4), Size::d1(4)).unwrap();
    enc.end_encoding();
    cb.commit();
    cb.device().wait_until_idle();
    assert_eq!(out.read::<f32>().unwrap(), vec![11.0, 22.0, 33.0, 44.0]);
}

// ------------------------------------------------------------------ textures

fn px(n: u8) -> [u8; 4] {
    [n, n.wrapping_add(1), n.wrapping_add(2), 255]
}

fn run(queue: &CommandQueue, f: impl FnOnce(&mut BlitCommandEncoder)) {
    let cb = queue.new_command_buffer();
    let mut enc = cb.new_blit_command_encoder().unwrap();
    f(&mut enc);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    assert_eq!(cb.status(), CommandBufferStatus::Completed);
}

#[test]
fn buffer_to_texture_and_back_with_row_padding() {
    let (device, queue) = setup();
    let tex = device.new_texture_2d(PixelFormat::Rgba8Unorm, 4, 4).unwrap();
    // a 2x2 block of pixels in rows of 16 bytes (8 bytes of padding), starting at offset 4
    let mut src = vec![0xEE; 4 + 16 + 8];
    for (i, p) in [px(10), px(20), px(30), px(40)].iter().enumerate() {
        let (x, y) = (i % 2, i / 2);
        src[4 + y * 16 + x * 4..4 + y * 16 + x * 4 + 4].copy_from_slice(p);
    }
    let buf = device.new_buffer_with_bytes(&src, StorageMode::Shared).unwrap();
    run(&queue, |e| e.copy_from_buffer_to_texture(&buf, 4, 16, (2, 2), &tex, 0, 0, (1, 2)).unwrap());
    let t = tex.get_bytes();
    let at = |x: usize, y: usize| t[(y * 4 + x) * 4..(y * 4 + x) * 4 + 4].to_vec();
    assert_eq!(at(1, 2), px(10));
    assert_eq!(at(2, 2), px(20));
    assert_eq!(at(1, 3), px(30));
    assert_eq!(at(2, 3), px(40));
    assert_eq!(at(0, 0), vec![0; 4]); // nothing else was touched
    assert_eq!(at(3, 3), vec![0; 4]);

    // and back out, with a different row pitch
    let out = device.new_buffer(2 * 12 + 4, StorageMode::Shared).unwrap();
    run(&queue, |e| e.copy_from_texture_to_buffer(&tex, 0, 0, (1, 2), (2, 2), &out, 4, 12).unwrap());
    let o = out.read_bytes(0, 28).unwrap();
    assert_eq!(&o[4..8], &px(10));
    assert_eq!(&o[8..12], &px(20));
    assert_eq!(&o[16..20], &px(30));
    assert_eq!(&o[20..24], &px(40));
}

#[test]
fn texture_to_texture_region_between_slices_and_levels() {
    let (device, queue) = setup();
    // 8x8, two slices, two levels
    let a = device.new_texture_2d_array(PixelFormat::Rgba8Unorm, 8, 8, 2, 2).unwrap();
    let b = device.new_texture_2d_array(PixelFormat::Rgba8Unorm, 8, 8, 2, 2).unwrap();
    let level1: Vec<u8> = (0..16u8).flat_map(px).collect(); // 4x4 pixels
    a.replace_image(1, 1, &level1).unwrap();
    // copy the 2x3 block at (1,0) of slice 1, level 1 to (2,1) of slice 0, level 1
    run(&queue, |e| e.copy_from_texture(&a, 1, 1, (1, 0), (2, 3), &b, 0, 1, (2, 1)).unwrap());
    let got = b.get_image(1, 0).unwrap();
    for dy in 0..3usize {
        for dx in 0..2usize {
            let from = (dy * 4 + 1 + dx) as u8;
            let at = ((1 + dy) * 4 + 2 + dx) * 4;
            assert_eq!(&got[at..at + 4], &px(from), "pixel {dx},{dy}");
        }
    }
    assert!(got[..8].iter().all(|&x| x == 0)); // first row untouched
    assert!(b.get_image(0, 0).unwrap().iter().all(|&x| x == 0)); // other level untouched
}

#[test]
fn copying_whole_textures_and_ranges_of_images() {
    let (device, queue) = setup();
    let make = || device.new_texture_2d_array(PixelFormat::Rgba8Unorm, 4, 4, 3, 3).unwrap();
    let (a, b) = (make(), make());
    for level in 0..3u32 {
        let (w, _) = (4u32 >> level, 0);
        for layer in 0..3u32 {
            let bytes: Vec<u8> = (0..w * w).flat_map(|i| px((level * 40 + layer * 10 + i) as u8)).collect();
            a.replace_image(level, layer, &bytes).unwrap();
        }
    }
    run(&queue, |e| e.copy_from_texture_to_texture(&a, &b).unwrap());
    for level in 0..3 {
        for layer in 0..3 {
            assert_eq!(a.get_image(level, layer).unwrap(), b.get_image(level, layer).unwrap());
        }
    }
    // two slices and two levels, starting at slice 1 / level 1, into slice 0 / level 0 of a new texture
    let c = make();
    // levels of a 4x4 texture are 4x4, 2x2, 1x1: starting at level 1 the destination (level 0) has other sizes
    let cb = queue.new_command_buffer();
    let mut e = cb.new_blit_command_encoder().unwrap();
    assert!(e.copy_from_texture_images(&a, 1, 1, &c, 0, 0, 2, 2).is_err());
    e.end_encoding();
    // matching levels work: slices 1..3, levels 0..2 to slices 0..2, levels 0..2
    run(&queue, |e| e.copy_from_texture_images(&a, 1, 0, &c, 0, 0, 2, 3).unwrap());
    for level in 0..3 {
        assert_eq!(a.get_image(level, 1).unwrap(), c.get_image(level, 0).unwrap());
        assert_eq!(a.get_image(level, 2).unwrap(), c.get_image(level, 1).unwrap());
    }
}

#[test]
fn copies_inside_one_texture_work_when_they_do_not_overlap() {
    let (device, queue) = setup();
    let t = device.new_texture_2d_array(PixelFormat::Rgba8Unorm, 2, 2, 2, 1).unwrap();
    let bytes: Vec<u8> = (0..4u8).flat_map(px).collect();
    t.replace_image(0, 0, &bytes).unwrap();
    run(&queue, |e| e.copy_from_texture_images(&t, 0, 0, &t, 1, 0, 1, 1).unwrap());
    assert_eq!(t.get_image(0, 1).unwrap(), bytes);
    // a region copy within one image
    let u = device.new_texture_2d(PixelFormat::Rgba8Unorm, 4, 1).unwrap();
    u.replace(&(0..4u8).flat_map(px).collect::<Vec<u8>>()).unwrap();
    run(&queue, |e| e.copy_from_texture(&u, 0, 0, (0, 0), (2, 1), &u, 0, 0, (2, 0)).unwrap());
    let g = u.get_bytes();
    assert_eq!(&g[8..12], &px(0));
    assert_eq!(&g[12..16], &px(1));
}

#[test]
fn texture_copies_check_their_arguments() {
    let (device, queue) = setup();
    let cb = queue.new_command_buffer();
    let mut e = cb.new_blit_command_encoder().unwrap();
    let a = device.new_texture_2d(PixelFormat::Rgba8Unorm, 4, 4).unwrap();
    let f = device.new_texture_2d(PixelFormat::Rgba32Float, 4, 4).unwrap();
    let small = device.new_texture_2d(PixelFormat::Rgba8Unorm, 2, 2).unwrap();
    let buf = device.new_buffer(64, StorageMode::Shared).unwrap();
    // formats differ
    assert!(e.copy_from_texture(&a, 0, 0, (0, 0), (2, 2), &f, 0, 0, (0, 0)).is_err());
    // outside the texture (also with an overflowing origin), zero size, no such slice or level
    assert!(e.copy_from_texture(&a, 0, 0, (3, 0), (2, 2), &a, 0, 0, (0, 2)).is_err());
    assert!(e.copy_from_texture(&a, 0, 0, (u32::MAX, 0), (2, 2), &a, 0, 0, (0, 2)).is_err());
    assert!(e.copy_from_texture(&a, 0, 0, (0, 0), (0, 2), &a, 0, 0, (0, 2)).is_err());
    assert!(e.copy_from_texture(&a, 1, 0, (0, 0), (2, 2), &a, 0, 0, (0, 2)).is_err());
    assert!(e.copy_from_texture(&a, 0, 1, (0, 0), (2, 2), &a, 0, 0, (0, 2)).is_err());
    // overlapping regions of one image
    assert!(e.copy_from_texture(&a, 0, 0, (0, 0), (2, 2), &a, 0, 0, (1, 1)).is_err());
    // the destination does not fit
    assert!(e.copy_from_texture(&a, 0, 0, (0, 0), (4, 4), &small, 0, 0, (0, 0)).is_err());
    // buffer rows: too narrow, past the end, overflow
    assert!(e.copy_from_buffer_to_texture(&buf, 0, 7, (2, 2), &a, 0, 0, (0, 0)).is_err());
    assert!(e.copy_from_buffer_to_texture(&buf, 41, 16, (2, 2), &a, 0, 0, (0, 0)).is_err());
    assert!(e.copy_from_buffer_to_texture(&buf, usize::MAX, 16, (2, 2), &a, 0, 0, (0, 0)).is_err());
    assert!(e.copy_from_texture_to_buffer(&a, 0, 0, (0, 0), (4, 4), &buf, 8, 16).is_err());
    // whole copies: sizes differ, ranges outside, overlapping images of one texture
    assert!(e.copy_from_texture_to_texture(&a, &small).is_err());
    assert!(e.copy_from_texture_images(&a, 0, 0, &a, 0, 0, 1, 1).is_err());
    assert!(e.copy_from_texture_images(&a, 0, 0, &a, 0, 0, 2, 1).is_err());
    assert!(e.copy_from_texture_images(&a, 0, 0, &a, 0, 0, 0, 1).is_err());
    // synchronize
    assert!(e.synchronize_texture(&a, 0, 0).is_ok());
    assert!(e.synchronize_texture(&a, 1, 0).is_err());
    assert!(e.synchronize_texture(&a, 0, 1).is_err());
    e.end_encoding();
}

// ------------------------------------------------------------------ mipmaps

#[test]
fn generates_mipmaps_with_a_box_filter() {
    let (device, queue) = setup();
    // 4x4 RGBA8, three levels: 4x4, 2x2, 1x1
    let tex = device.new_texture_2d_array(PixelFormat::Rgba8Unorm, 4, 4, 1, 3).unwrap();
    let level0: Vec<u8> = (0..16u8).flat_map(|i| [i * 10, 255 - i * 10, i, 255]).collect();
    tex.replace_image(0, 0, &level0).unwrap();
    run(&queue, |e| e.generate_mipmaps(&tex).unwrap());
    let l1 = tex.get_image(1, 0).unwrap();
    // pixel (0,0) of level 1 is the average of the pixels 0, 1, 4 and 5 (rounded)
    let avg = |idx: [usize; 4], c: usize| ((idx.iter().map(|&i| level0[i * 4 + c] as u32).sum::<u32>() + 2) / 4) as u8;
    for (px, idx) in [[0, 1, 4, 5], [2, 3, 6, 7], [8, 9, 12, 13], [10, 11, 14, 15]].iter().enumerate() {
        for c in 0..4 {
            assert_eq!(l1[px * 4 + c], avg(*idx, c), "level 1 pixel {px} channel {c}");
        }
    }
    // level 2 is made from level 1, not from level 0
    let l2 = tex.get_image(2, 0).unwrap();
    for c in 0..4 {
        let want = ((0..4).map(|p| l1[p * 4 + c] as u32).sum::<u32>() + 2) / 4;
        assert_eq!(l2[c] as u32, want);
    }
    assert_eq!(tex.get_image(0, 0).unwrap(), level0, "level 0 is unchanged");
}

#[test]
fn mipmaps_of_float_arrays_and_odd_sizes() {
    let (device, queue) = setup();
    // 5x3 floats, two layers: levels 5x3, 2x1, 1x1; each layer is filtered by itself
    let tex = device.new_texture_2d_array(PixelFormat::Rgba32Float, 5, 3, 2, 3).unwrap();
    let image = |layer: f32| -> Vec<u8> { (0..15).flat_map(|i| [i as f32 + layer * 100.0, 0.5, -1.0, 1.0]).flat_map(|f: f32| f.to_le_bytes()).collect() };
    tex.replace_image(0, 0, &image(0.0)).unwrap();
    tex.replace_image(0, 1, &image(1.0)).unwrap();
    run(&queue, |e| e.generate_mipmaps(&tex).unwrap());
    let f = |b: &[u8], i: usize| f32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap());
    for layer in 0..2u32 {
        let l1 = tex.get_image(1, layer).unwrap();
        assert_eq!(l1.len(), 2 * 16);
        let base = layer as f32 * 100.0;
        // level 1 pixel (0,0): source pixels (0,0) (1,0) (0,1) (1,1) = 0, 1, 5, 6
        assert_eq!(f(&l1, 0), base + (0.0 + 1.0 + 5.0 + 6.0) / 4.0);
        // pixel (1,0): x = 2, 3 (4 would be 2*2) -> pixels 2, 3, 7, 8
        assert_eq!(f(&l1, 4), base + (2.0 + 3.0 + 7.0 + 8.0) / 4.0);
        assert_eq!(f(&l1, 1), 0.5);
        assert_eq!(f(&l1, 2), -1.0);
        let l2 = tex.get_image(2, layer).unwrap();
        assert_eq!(f(&l2, 0), (f(&l1, 0) + f(&l1, 4)) / 2.0, "an odd row repeats its last row");
    }
}

#[test]
fn mipmap_generation_checks_the_format() {
    let (device, queue) = setup();
    let depth = device.new_texture_2d(PixelFormat::Depth32Float, 4, 4).unwrap();
    let cb = queue.new_command_buffer();
    let mut e = cb.new_blit_command_encoder().unwrap();
    assert!(e.generate_mipmaps(&depth).is_err());
    // one level: nothing to do, and no error
    let flat = device.new_texture_2d(PixelFormat::Rgba8Unorm, 4, 4).unwrap();
    assert!(e.generate_mipmaps(&flat).is_ok());
    e.end_encoding();
    cb.commit();
    cb.device().wait_until_idle();
    assert_eq!(cb.status(), CommandBufferStatus::Completed);
}
