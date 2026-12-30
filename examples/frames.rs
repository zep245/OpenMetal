//! Draw an Apple-compiled triangle into three frames of a layer and save each presented frame as a
//! PNG file. Run with: cargo run --release --example frames [folder]

use openmetal::runtime::*;
use std::sync::mpsc::channel;

const SIDE: u32 = 128;

fn main() {
    let folder = std::env::args().nth(1).unwrap_or_else(|| "out/frames".into());
    std::fs::create_dir_all(&folder).unwrap();
    let device = Device::system_default();
    let library = device.new_library_with_data(include_bytes!("../tests/data/samples/01_triangle.metallib")).unwrap();
    let pipeline = device.new_render_pipeline_state(&library.new_function("vs").unwrap(), &library.new_function("fs").unwrap()).unwrap();
    let layer = device.new_metal_layer(PixelFormat::Bgra8Unorm, SIDE, SIDE, 3).unwrap();
    let queue = device.new_command_queue();
    for (number, blue) in [0.2f32, 0.5, 0.8].into_iter().enumerate() {
        let drawable = layer.next_drawable().expect("no free drawable");
        let (send, receive) = channel();
        drawable.add_presented_handler(move |d| send.send(d.texture().get_bytes()).unwrap());
        let cb = queue.new_command_buffer();
        let mut encoder = cb.new_render_command_encoder(drawable.texture(), [0.0, 0.0, blue, 1.0]).unwrap();
        encoder.set_render_pipeline_state(&pipeline);
        encoder.draw_primitives(PrimitiveType::Triangle, 0, 3).unwrap();
        encoder.end_encoding();
        cb.present_drawable(&drawable).unwrap();
        cb.commit();
        let path = format!("{folder}/frame{number}.png");
        std::fs::write(&path, png(&receive.recv().unwrap())).unwrap();
        println!("frame {} -> {path}", drawable.drawable_id());
    }
}

/// A PNG of a `SIDE` by `SIDE` picture in BGRA order, stored without compression.
fn png(bgra: &[u8]) -> Vec<u8> {
    let mut rows = Vec::new();
    for row in bgra.chunks(SIDE as usize * 4) {
        rows.push(0); // no filter
        for p in row.chunks(4) {
            rows.extend([p[2], p[1], p[0]]);
        }
    }
    // zlib with one stored block, which holds up to 65535 bytes
    let length = u16::try_from(rows.len()).expect("the picture is too large for one block");
    let (mut a, mut b) = (1u32, 0u32);
    for &byte in &rows {
        a = (a + u32::from(byte)) % 65521;
        b = (b + a) % 65521;
    }
    let mut data = vec![0x78, 0x01, 1];
    data.extend(length.to_le_bytes());
    data.extend((!length).to_le_bytes());
    data.extend(&rows);
    data.extend((b << 16 | a).to_be_bytes());

    let mut header = Vec::new();
    header.extend(SIDE.to_be_bytes());
    header.extend(SIDE.to_be_bytes());
    header.extend([8, 2, 0, 0, 0]); // 8 bits, RGB
    let mut out = vec![0x89, b'P', b'N', b'G', 13, 10, 26, 10];
    for (kind, body) in [(b"IHDR", header), (b"IDAT", data), (b"IEND", Vec::new())] {
        out.extend((body.len() as u32).to_be_bytes());
        let mut chunk = kind.to_vec();
        chunk.extend(body);
        out.extend(&chunk);
        out.extend(crc(&chunk).to_be_bytes());
    }
    out
}

fn crc(bytes: &[u8]) -> u32 {
    !bytes.iter().fold(!0u32, |mut c, &byte| {
        c ^= u32::from(byte);
        for _ in 0..8 {
            c = (c >> 1) ^ (0xedb8_8320 & (c & 1).wrapping_neg());
        }
        c
    })
}
