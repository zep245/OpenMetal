# Writing a GPU driver

OpenMetal provides the Metal API. A driver is your own project that runs the work on a GPU. The
interface is `src/driver.rs` and asks nothing about particular hardware.

```
app -> OpenMetal -> GpuDriver (your code) -> GPU
```

## Steps

1. Depend on the `openmetal` crate and implement `GpuDriver`.
2. Make the device with `Device::with_driver(Arc::new(MyDriver))`.
3. Start with compute, then add drawing. Anything you turn down runs on the CPU backend.

| You implement | You get | You must |
| --- | --- | --- |
| `name` | | return the device's name |
| `compile` | AIR bitcode and a function name | return a `GpuKernel`, or `None` |
| `GpuKernel::dispatch` | `ComputeWork`: buffers, textures, samplers, sizes | run it and leave the results in the slices |
| `GpuKernel::supports_textures` | | return `true` to receive textures and samplers |
| `compile_render` | `RenderPipelineInfo`: both shaders, blending, samples, vertex layout | return a `GpuRenderPipeline`, or `None` |
| `render_pass` | `RenderPassWork`: attachments, resources, draws | draw and leave the results in the slices |

Shaders arrive as AIR, the LLVM bitcode that Apple's compiler makes (see `AIR.md`). Turning it
into your GPU's code is the driver's job. The optional `translate` module makes SPIR-V from part
of it.

## Rules

- Resources are bytes in CPU memory. Copy them to the GPU and copy the results back before returning.
- Attachments are already cleared, and resolves happen after you return.
- A pass goes to the driver only if it took every pipeline in it. Passes with occlusion queries stay
  on the CPU.
- Metal 4 and the classic API use the same interface.

## Checking your results

Run the same program on `Device::system_default()` (the CPU backend) and compare the buffers and
textures. `tests/driver.rs` is a small pretend driver to start from.

## Limits today

Data is copied on every dispatch and pass, so speed is limited. Keeping resources on the GPU needs
more in this interface (creation, change and release of each resource).
