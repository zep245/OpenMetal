//! Run the vertex shader of a real Apple-compiled triangle for each vertex.
//! Run with: cargo run --release --example triangle_vertices

use openmetal::cpu::{run_function, BufferSpace, ThreadCtx};
use openmetal::ir::Module;
use openmetal::metallib::Library;

fn main() {
    let data = std::fs::read("tests/data/samples/01_triangle.metallib").expect("run this from the project folder");
    let lib = Library::parse(&data).unwrap();
    let f = lib.functions.iter().find(|f| f.name == "vs").unwrap();
    let module = Module::from_bitcode(lib.bitcode(f).unwrap()).unwrap();
    let entry = module.entry_points().into_iter().find(|e| e.name == "vs").unwrap();

    let mut buffers = BufferSpace::default();
    for vertex_id in 0..3 {
        let ctx = ThreadCtx { vertex_id, ..Default::default() };
        let result = run_function(&module, &entry, &mut buffers, &ctx).unwrap().unwrap();
        let position = &result.components().unwrap()[0];
        let xy: Vec<f32> = position.components().unwrap().iter().take(2).map(|v| v.as_f32().unwrap()).collect();
        println!("vertex {vertex_id}: position x = {}, y = {}", xy[0], xy[1]);
    }
}
