# API reference

The Rust API is in `src/runtime.rs` (generate the full Rust docs with
`cargo doc --open`). This page lists every type, the Metal name of each call,
and where behaviour differs from Metal. For coverage of the whole Metal API see
`API-STATUS.md`.

## Conventions

- Objective-C selectors become snake case methods: `newBufferWithLength:options:`
  is `Device::new_buffer(length, mode)`.
- Objects are reference counted handles. `clone()` is cheap and gives another
  handle to the same object, like retaining an Objective-C object.
- Where Metal would assert (a programming mistake), the method returns
  `Result<_, Error>`. Where Metal reports a failure through an object, so do we.
- Indices and sizes use `u32`, `u64` and `usize` as in the Rust signatures.

## `Error`

| Variant | When |
| --- | --- |
| `InvalidArgument` | a call was made with a bad argument or in a bad state |
| `Library` | a `.metallib` could not be read |
| `Pipeline` | a pipeline could not be created (for example the function is not a kernel) |
| `Execution` | a shader failed while running (for example it read outside a buffer) |

## `Device` (`MTLDevice`)

| Call | Metal | Notes |
| --- | --- | --- |
| `Device::system_default()` | `MTLCreateSystemDefaultDevice` | the CPU reference device |
| `Device::all()` | `MTLCopyAllDevices` | one device |
| `name()` | `name` | `"OpenMetal CPU Reference Device"` |
| `has_unified_memory()` | `hasUnifiedMemory` | `true` |
| `is_low_power()` | `lowPower` | `false` |
| `max_threads_per_threadgroup()` | `maxThreadsPerThreadgroup` | 1024 x 1024 x 64 |
| `max_buffer_length()` | `maxBufferLength` | 4 GiB |
| `new_buffer(length, mode)` | `newBufferWithLength:options:` | length must be greater than zero |
| `new_buffer_with_bytes(bytes, mode)` | `newBufferWithBytes:length:options:` | copies the bytes |
| `new_library_with_data(bytes)` | `newLibraryWithData:error:` | the bytes of a `.metallib` file |
| `new_command_queue()` | `newCommandQueue` | |
| `new_compute_pipeline_state(&function)` | `newComputePipelineStateWithFunction:error:` | refuses non-kernel functions |

## `Buffer` (`MTLBuffer`)

Created with a `StorageMode` (`Shared`, `Managed`, `Private`).

| Call | Metal | Notes |
| --- | --- | --- |
| `length()` | `length` | |
| `storage_mode()` | `storageMode` | |
| `label()`, `set_label()` | `label` | |
| `read_bytes(offset, len)`, `write_bytes(offset, bytes)` | `contents` | safe copies instead of a raw pointer |
| `read::<T>()`, `write(&[T])` | `contents` | `T` is `u8 i8 u16 i16 u32 i32 u64 i64 f32 f64`, little endian |

A `Private` buffer cannot be read or written by the CPU (Metal returns a null
`contents`). The CPU backend can still use it in a dispatch.

## `Library` and `Function` (`MTLLibrary`, `MTLFunction`)

| Call | Metal |
| --- | --- |
| `Library::function_names()` | `functionNames` |
| `Library::new_function(name)` | `newFunctionWithName:` (`None` if missing) |
| `Function::name()` | `name` |
| `Function::function_type()` | `functionType` (`Vertex`, `Fragment`, `Kernel`) |

A library comes from a `.metallib`. Compiling MSL source at run time
(`newLibraryWithSource:`) does not exist yet.

## `ComputePipelineState` (`MTLComputePipelineState`)

| Call | Metal | Notes |
| --- | --- | --- |
| `max_total_threads_per_threadgroup()` | `maxTotalThreadsPerThreadgroup` | 1024 |
| `thread_execution_width()` | `threadExecutionWidth` | 32, simulated |
| `static_threadgroup_memory_length()` | `staticThreadgroupMemoryLength` | bytes of `threadgroup` variables the kernel declares |

## `CommandQueue`, `CommandBuffer` (`MTLCommandQueue`, `MTLCommandBuffer`)

| Call | Metal | Notes |
| --- | --- | --- |
| `queue.new_command_buffer()` | `commandBuffer` | |
| `status()` | `status` | `NotEnqueued, Enqueued, Committed, Scheduled, Completed, Error` |
| `error()` | `error` | set when `status()` is `Error` |
| `enqueue()` | `enqueue` | |
| `commit()` | `commit` | hands the commands to the GPU thread and returns. Mistakes (a still-open encoder, a second commit) and shader failures end up in `status()` and `error()` |
| `wait_until_completed()` | `waitUntilCompleted` | blocks until the commands and completion handlers have run |
| `add_completed_handler(f)` | `addCompletedHandler:` | `f` runs on the GPU thread when the commands have run |
| `new_compute_command_encoder()` | `computeCommandEncoder` | one open encoder at a time |

## `ComputeCommandEncoder` (`MTLComputeCommandEncoder`)

| Call | Metal | Checks |
| --- | --- | --- |
| `set_compute_pipeline_state(&p)` | `setComputePipelineState:` | |
| `set_buffer(Some(&b), offset, index)` | `setBuffer:offset:atIndex:` | index below 31; offset not past the end; `None` clears the slot |
| `set_bytes(bytes, index)` | `setBytes:length:atIndex:` | 1 to 4096 bytes |
| `set_threadgroup_memory_length(len, index)` | `setThreadgroupMemoryLength:atIndex:` | index below 31; at most 32 KiB; 0 clears. A kernel with a `[[threadgroup(n)]]` argument fails at commit if no length was set |
| `dispatch_threadgroups(groups, tpt)` | `dispatchThreadgroups:threadsPerThreadgroup:` | a pipeline is set; no zero size; threads per group within the pipeline's maximum; static plus dynamic threadgroup memory within 32 KiB |
| `dispatch_threads(grid, tpt)` | `dispatchThreads:threadsPerThreadgroup:` | same; the last threadgroups are smaller (non-uniform) |
| `end_encoding()` | `endEncoding` | must be called before `commit` |

`Size` is `MTLSize`: `Size::new(w, h, d)` or `Size::d1(w)`.

## Differences from Metal

- No Objective-C: there is no `id<MTLDevice>`, no autorelease pools, no protocols to adopt.
- The GPU is a thread, one per device. All queues of a device share it, so their work does not
  run in parallel with each other.
- A dispatch or pass works on copies and writes them back when it ends. A CPU write to a buffer or
  texture while the GPU is using it can be overwritten; on real hardware it is a data race too.
- `Device::wait_until_idle()` is extra: it waits until nothing more can run.
- A completion handler must not wait for a later command buffer: the GPU thread would wait for itself.
- `Buffer::contents` is replaced by copying methods.
- Atomics and SIMD-group functions are partly implemented (see `CPU-BACKEND.md`).
- Storage modes `Managed` and `Shared` behave the same.

## Metal 4

| Call | Metal | Notes |
| --- | --- | --- |
| `Device::new_mtl4_command_queue()` | `newMTL4CommandQueue` | |
| `Device::new_command_allocator()` | `newCommandAllocator` | |
| `Device::new_mtl4_command_buffer()` | `newCommandBuffer` | `begin(&allocator)` before encoding, `end()` after |
| `Device::new_argument_table(descriptor)` | `newArgumentTableWithDescriptor:error:` | holds GPU addresses, textures and samplers |
| `Buffer::gpu_address()` | `gpuAddress` | |
| `Mtl4CommandBuffer::compute_command_encoder()` | `computeCommandEncoder` | dispatches, indirect dispatches, buffer and texture copies, fill, mipmaps |
| `Mtl4CommandBuffer::render_command_encoder(pass)` | `renderCommandEncoderWithDescriptor:` | takes the same `RenderPassDescriptor` as the classic API |
| `Mtl4RenderCommandEncoder::set_argument_table(table, stages)` | `setArgumentTable:atStages:` | read at each draw |
| `Mtl4RenderCommandEncoder::draw_indexed_primitives(..)` | `drawIndexedPrimitives:...indexBufferLength:` | the index buffer is a GPU address |
| `Mtl4RenderCommandEncoder`: indirect, base vertex and instance draws; blend colour, stencil reference, fill mode, depth bias and clip, visibility results | the matching Metal 4 calls | indirect arguments and index buffers are GPU addresses |
| `Mtl4CommandQueue::commit(buffers)` | `commit:count:` | also `commit_with_feedback` |
| `barrier_after_encoder_stages(after, before)` | `barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:` | checks the stages; changes nothing, commands already run in order |
| `barrier_after_queue_stages`, `barrier_after_stages` | the two queue barriers | the same |
| `update_fence(fence, stages)`, `wait_for_fence(fence, stages)` | `updateFence:afterEncoderStages:`, `waitForFence:beforeEncoderStages:` | a render pass is treated as a whole; waiting for a fence never updated is an error |
| `Device::new_compiler()` | `newCompilerWithDescriptor:error:` | compute and render pipelines from `MTL4` descriptors |
| `Device::new_counter_heap(count)`, `write_timestamp`, `resolve_counter_heap` | `MTL4CounterHeap` | timestamps; a render encoder's is taken after its pass |

### Finding missing barriers (not in Metal)

`Mtl4CommandBuffer::hazards()` lists commands that use the same bytes, at least one writing, with no
barrier or fence between them. `Mtl4CommandQueue::hazards(buffers)` does the same across command
buffers that are committed together, and `OPENMETAL_VALIDATE=1` prints them at commit. It covers
buffers and textures in compute and render encoders. A draw counts once for each stage and a pass's
attachments once. A texture is taken as a whole, a shader's buffer from the bound offset to the end,
and two passes writing one attachment as ordered. It does not compare separate commits.
A shader's pointer that is not `const` counts as read and write, even if the kernel only writes it.
The barrier rules are our reading of Metal 4 and are not yet compared with Apple's validation layer.

## Showing frames

| Call | Metal | Notes |
| --- | --- | --- |
| `Device::new_metal_layer(format, width, height, count)` | `CAMetalLayer` | there is no window; frames are read by handlers |
| `MetalLayer::next_drawable()` | `nextDrawable` | waits up to a second for a free one |
| `Drawable::add_presented_handler`, `present()` | `addPresentedHandler:`, `present` | |
| `CommandBuffer::present_drawable` | `presentDrawable:` | after the command buffer's commands |
| `Mtl4CommandQueue::wait_for_drawable`, `signal_drawable` | `waitForDrawable:`, `signalDrawable:` | |

From Objective-C, `#import <Metal/OpenMetalLayer.h>` gives a `CAMetalLayer` and `CAMetalDrawable` without a
window of its own. It replaces QuartzCore's header, so do not import both.

The Objective-C layer is a `CALayer` that shows each presented BGRA8 frame, so it can be put in a
window. To try it on a Mac, run `sh objc/build.sh` and then `out/window` from the project folder.
Frames are copied to the window through Core Graphics, and there is no wait for the screen refresh.

On a system without QuartzCore, build with `NO_WINDOW=1`. Set `layer.frameHandler` to receive each
presented frame and copy it to the screen yourself (`objc/examples/frame_handler.m`).

## Connecting another system

OpenMetal is independent of any operating system. A system without Apple's Metal connects to it
through these:

| Connection | Use |
| --- | --- |
| `APPLE_CLASS_NAMES=1 sh objc/build.sh` | the framework's classes carry Apple's names |
| `NO_WINDOW=1 sh objc/build.sh` | nothing is needed from QuartzCore or CoreGraphics |
| `layer.frameHandler` | the system's screen code receives each presented frame |
| `sh objc/package-standalone.sh` | the framework, test programs and expected output in one folder |
