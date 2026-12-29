//! Where a GPU driver plugs in. Drivers are separate projects: they implement [`GpuDriver`] and
//! make a device with [`Device::with_driver`](crate::runtime::Device::with_driver). Whatever a
//! driver turns down runs on the CPU backend instead.
//!
//! This covers compute with buffers. Textures, samplers and drawing always run on the CPU for now.

use crate::cpu::Dispatch;
use std::collections::HashMap;

/// A GPU that can run some kernels.
pub trait GpuDriver: Send + Sync {
    /// Shown as the device's name.
    fn name(&self) -> String;

    /// Compile one kernel from its AIR bitcode. `None` if this driver cannot run it.
    fn compile(&self, bitcode: &[u8], function: &str) -> Option<Box<dyn GpuKernel>>;
}

/// A kernel compiled by a [`GpuDriver`].
pub trait GpuKernel: Send + Sync {
    /// Run it to completion, leaving what it wrote in `work.buffers`. An error fails the command
    /// buffer.
    fn dispatch(&self, work: ComputeWork<'_>) -> Result<(), String>;
}

/// Everything one dispatch needs.
pub struct ComputeWork<'a> {
    /// the contents of each bound buffer
    pub buffers: &'a mut [Vec<u8>],
    /// Metal buffer index -> position in `buffers`
    pub slots: &'a HashMap<u32, usize>,
    /// Metal buffer index -> the offset it was bound with, in bytes
    pub offsets: &'a HashMap<u32, i64>,
    /// Metal threadgroup memory index -> length in bytes
    pub threadgroup_memory: &'a HashMap<u32, usize>,
    pub dispatch: Dispatch,
}
