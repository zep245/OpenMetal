//! Run one compute kernel on the CPU backend, with buffers read from and written to files.
//! Used by tools/vulkan-check to compare the CPU backend with the SPIR-V translator.
//!
//!   cargo run --release --example cpu_run -- <module.metallib|module.bc> <entry> gx gy gz lx ly lz slot:file ... [tg:index:bytes ...]
//!
//! Each buffer file is loaded into the Metal buffer slot; the result is written to `<file>.cpuout`.
//! `tg:index:bytes` sets the length of the threadgroup memory argument with that index.
//! `threads:N` sets the number of worker threads (default: all CPUs; 1 turns parallel dispatch off).
//! `simd:N` sets the number of lanes in a SIMD-group (default 32).
//! `tex:index:WxH:file` binds an RGBA32F texture of that size (the result is written to `<file>.cpuout`).

use openmetal::cpu::{dispatch_compute, BufferSpace, Dispatch, TexelFormat, TextureData};
use openmetal::ir::Module;
use openmetal::metallib::Library;
use std::collections::HashMap;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 9 {
        eprintln!("usage: cpu_run <module.metallib|module.bc> <entry> gx gy gz lx ly lz slot:file ...");
        std::process::exit(2);
    }
    let data = std::fs::read(&a[1]).expect("cannot read the module");
    let entry_name = &a[2];
    let n = |i: usize| a[i].parse::<u32>().expect("a number");
    let (groups, local) = ([n(3), n(4), n(5)], [n(6), n(7), n(8)]);

    let module = if data.starts_with(b"MTLB") {
        let lib = Library::parse(&data).expect("not a valid metallib");
        let f = lib.functions.iter().find(|f| &f.name == entry_name).expect("function not in the library");
        Module::from_bitcode(lib.bitcode(f).unwrap()).expect("cannot read the shader")
    } else {
        Module::from_bitcode(&data).expect("cannot read the shader")
    };
    let entry = module.entry_points().into_iter().find(|e| &e.name == entry_name).expect("no such entry point");

    let mut bufs = BufferSpace::default();
    let mut files = Vec::new();
    let mut tex_files: Vec<(usize, String)> = Vec::new();
    for spec in &a[9..] {
        if let Some(n) = spec.strip_prefix("threads:") {
            bufs.threads = n.parse().expect("a number of threads");
            continue;
        }
        if let Some(n) = spec.strip_prefix("simd:") {
            bufs.simd_width = n.parse().expect("a SIMD-group width");
            continue;
        }
        if let Some(rest) = spec.strip_prefix("tex:") {
            let mut it = rest.splitn(3, ':');
            let index: u32 = it.next().and_then(|x| x.parse().ok()).expect("a texture index");
            let (w, h) = it.next().and_then(|x| x.split_once('x')).expect("a size WxH");
            let path = it.next().expect("a file");
            let (width, height): (u32, u32) = (w.parse().expect("a width"), h.parse().expect("a height"));
            let data = std::fs::read(path).expect("cannot read a texture file");
            bufs.textures.push(TextureData { format: TexelFormat::Rgba32Float, width, height, layers: 1, levels: 1, data });
            bufs.texture_slots.insert(index, bufs.textures.len() - 1);
            tex_files.push((bufs.textures.len() - 1, path.to_string()));
            continue;
        }
        if let Some(rest) = spec.strip_prefix("tg:") {
            let (i, bytes) = rest.split_once(':').expect("threadgroup lengths are written tg:index:bytes");
            bufs.group.arg_sizes.insert(i.parse().expect("an index"), bytes.parse().expect("a length in bytes"));
            continue;
        }
        let (slot, path) = spec.split_once(':').expect("buffers are written slot:file");
        bufs.data.push(std::fs::read(path).expect("cannot read a buffer file"));
        bufs.slots.insert(slot.parse().expect("a slot number"), bufs.data.len() - 1);
        files.push(path.to_string());
    }
    let d = Dispatch { threadgroups: groups, threads_per_threadgroup: local, grid_threads: None };
    if let Err(e) = dispatch_compute(&module, &entry, &mut bufs, &HashMap::new(), &d) {
        eprintln!("cpu error: {e}");
        std::process::exit(3);
    }
    for (i, path) in &tex_files {
        std::fs::write(format!("{path}.cpuout"), &bufs.textures[*i].data).expect("cannot write the result");
    }
    for (i, path) in files.iter().enumerate() {
        std::fs::write(format!("{path}.cpuout"), &bufs.data[i]).expect("cannot write the result");
    }
}
