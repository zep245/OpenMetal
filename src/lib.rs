//! OpenMetal, step 1: a reader for Apple `.metallib` shader libraries.
//! No Apple code is used. The format was worked out from real files.

pub mod bitstream;
pub mod ir;
pub mod spirv;
pub mod translate;
pub mod metallib;

pub use metallib::{Error, Function, FunctionType, Header, Library, Section};
