//! OpenMetal: an open, clean-room implementation of the Metal API.
//!
//! - [`runtime`]: the Metal-style API (devices, buffers, libraries, compute
//!   pipelines, command queues and encoders).
//! - [`cpu`]: the CPU reference backend that runs shaders directly.
//! - [`driver`]: where a separate GPU driver plugs in.
//! - [`ir`], [`bitstream`], [`metallib`]: readers for `.metallib` files and the
//!   LLVM based shader code (AIR) inside them.
//! - [`raster`]: the software rasterizer used for draw calls.
//! - [`layout`]: Metal's memory layout rules for buffers.
//! - [`spirv`], [`translate`]: an optional AIR to SPIR-V translator.
//!
//! Start with the example in [`runtime`]. The `docs/` folder explains the
//! design and the file formats.

pub mod bitstream;
pub mod cfg;
pub mod cpu;
pub mod driver;
pub mod ffi;
pub mod ir;
pub mod layout;
pub mod metallib;
pub mod raster;
pub mod runtime;
pub mod spirv;
pub mod translate;

pub use metallib::{Error, Function, FunctionType, Header, Library, Section};
