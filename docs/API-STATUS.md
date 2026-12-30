# Metal API coverage

This page is **generated** by `tools/gen_api_status.py` from `docs/data/metal-api-index.txt`
(the names in Apple's public Metal headers) and `docs/data/implemented.tsv` (what OpenMetal provides).
Do not edit it by hand.

Metal has **228** protocols and classes with **1835** methods and properties.
OpenMetal implements **323** of them (17.6%).
What comes next is in `ROADMAP.md`.

Every name below was checked against the real Metal headers: a name that is not in Metal makes the generator fail.

## What is implemented

| Metal protocol | Metal member | OpenMetal | Status | Note |
| --- | --- | --- | --- | --- |
| `MTLDevice` | `name` | `Device::name` | implemented |  |
| `MTLDevice` | `hasUnifiedMemory` | `Device::has_unified_memory` | implemented |  |
| `MTLDevice` | `lowPower` | `Device::is_low_power` | implemented |  |
| `MTLDevice` | `maxThreadsPerThreadgroup` | `Device::max_threads_per_threadgroup` | implemented |  |
| `MTLDevice` | `maxBufferLength` | `Device::max_buffer_length` | implemented |  |
| `MTLDevice` | `newBufferWithLength:options:` | `Device::new_buffer` | partial | options are only the storage mode |
| `MTLDevice` | `newBufferWithBytes:length:options:` | `Device::new_buffer_with_bytes` | partial | options are only the storage mode |
| `MTLDevice` | `newLibraryWithData:error:` | `Device::new_library_with_data` | implemented | takes the bytes of a .metallib |
| `MTLDevice` | `newCommandQueue` | `Device::new_command_queue` | implemented |  |
| `MTLDevice` | `newComputePipelineStateWithFunction:error:` | `Device::new_compute_pipeline_state` | implemented |  |
| `MTLResource` | `label` | `Buffer::label, Buffer::set_label` | implemented |  |
| `MTLResource` | `storageMode` | `Buffer::storage_mode` | implemented |  |
| `MTLBuffer` | `length` | `Buffer::length` | implemented |  |
| `MTLBuffer` | `contents` | `Buffer::read_bytes, write_bytes, read, write` | partial | safe copies instead of a raw pointer |
| `MTLLibrary` | `functionNames` | `Library::function_names` | implemented |  |
| `MTLLibrary` | `newFunctionWithName:` | `Library::new_function` | implemented |  |
| `MTLFunction` | `name` | `Function::name` | implemented |  |
| `MTLFunction` | `functionType` | `Function::function_type` | implemented |  |
| `MTLComputePipelineState` | `maxTotalThreadsPerThreadgroup` | `ComputePipelineState::max_total_threads_per_threadgroup` | implemented |  |
| `MTLComputePipelineState` | `threadExecutionWidth` | `ComputePipelineState::thread_execution_width` | partial | simulated value (32) |
| `MTLComputePipelineState` | `staticThreadgroupMemoryLength` | `ComputePipelineState::static_threadgroup_memory_length` | implemented |  |
| `MTLCommandQueue` | `commandBuffer` | `CommandQueue::new_command_buffer` | implemented |  |
| `MTLCommandQueue` | `device` | `CommandQueue::device` | implemented |  |
| `MTLCommandBuffer` | `status` | `CommandBuffer::status` | implemented |  |
| `MTLCommandBuffer` | `error` | `CommandBuffer::error` | implemented |  |
| `MTLCommandBuffer` | `label` | `CommandBuffer::label, set_label` | implemented |  |
| `MTLCommandBuffer` | `enqueue` | `CommandBuffer::enqueue` | implemented |  |
| `MTLCommandBuffer` | `commit` | `CommandBuffer::commit` | implemented | runs the commands synchronously |
| `MTLCommandBuffer` | `waitUntilCompleted` | `CommandBuffer::wait_until_completed` | implemented |  |
| `MTLCommandBuffer` | `addCompletedHandler:` | `CommandBuffer::add_completed_handler` | implemented |  |
| `MTLCommandBuffer` | `computeCommandEncoder` | `CommandBuffer::new_compute_command_encoder` | implemented |  |
| `MTLCommandEncoder` | `endEncoding` | `BlitCommandEncoder::end_encoding` | implemented |  |
| `MTLComputeCommandEncoder` | `setComputePipelineState:` | `ComputeCommandEncoder::set_compute_pipeline_state` | implemented |  |
| `MTLComputeCommandEncoder` | `setBuffer:offset:atIndex:` | `ComputeCommandEncoder::set_buffer` | implemented |  |
| `MTLComputeCommandEncoder` | `setBytes:length:atIndex:` | `ComputeCommandEncoder::set_bytes` | implemented |  |
| `MTLComputeCommandEncoder` | `dispatchThreadgroups:threadsPerThreadgroup:` | `ComputeCommandEncoder::dispatch_threadgroups` | implemented |  |
| `MTLComputeCommandEncoder` | `dispatchThreads:threadsPerThreadgroup:` | `ComputeCommandEncoder::dispatch_threads` | implemented |  |
| `MTLComputeCommandEncoder` | `setThreadgroupMemoryLength:atIndex:` | `ComputeCommandEncoder::set_threadgroup_memory_length` | implemented |  |
| `MTLDevice` | `newTextureWithDescriptor:` | `Device::new_texture_2d` | partial | 2D, one mip level, two formats; no descriptor object |
| `MTLTexture` | `width` | `Texture::width` | implemented |  |
| `MTLTexture` | `height` | `Texture::height` | implemented |  |
| `MTLTexture` | `pixelFormat` | `Texture::pixel_format` | implemented |  |
| `MTLTexture` | `replaceRegion:mipmapLevel:withBytes:bytesPerRow:` | `Texture::replace` | partial | whole texture only |
| `MTLTexture` | `getBytes:bytesPerRow:fromRegion:mipmapLevel:` | `Texture::get_bytes` | partial | whole texture only |
| `MTLComputeCommandEncoder` | `setTexture:atIndex:` | `ComputeCommandEncoder::set_texture` | implemented |  |
| `MTLTexture` | `replaceRegion:mipmapLevel:slice:withBytes:bytesPerRow:bytesPerImage:` | `Texture::replace_image` | partial | whole images only |
| `MTLDevice` | `newRenderPipelineStateWithDescriptor:error:` | `Device::new_render_pipeline_state_with_descriptor` | partial | functions and the colour attachments' blending and write mask; no vertex descriptor, sample count or depth/stencil formats (also Device::new_render_pipeline_state for two functions) |
| `MTLCommandBuffer` | `renderCommandEncoderWithDescriptor:` | `CommandBuffer::new_render_command_encoder` | partial | one colour attachment, cleared and stored |
| `MTLRenderCommandEncoder` | `setRenderPipelineState:` | `RenderCommandEncoder::set_render_pipeline_state` | implemented |  |
| `MTLRenderCommandEncoder` | `setVertexBuffer:offset:atIndex:` | `RenderCommandEncoder::set_vertex_buffer` | implemented |  |
| `MTLRenderCommandEncoder` | `setFragmentBuffer:offset:atIndex:` | `RenderCommandEncoder::set_fragment_buffer` | implemented |  |
| `MTLRenderCommandEncoder` | `setFragmentTexture:atIndex:` | `RenderCommandEncoder::set_fragment_texture` | implemented |  |
| `MTLRenderCommandEncoder` | `drawPrimitives:vertexStart:vertexCount:` | `RenderCommandEncoder::draw_primitives` | partial | lines, line strips, triangles and triangle strips; no points (draw_triangles is the same for triangle lists) |
| `MTLCommandBuffer` | `blitCommandEncoder` | `CommandBuffer::new_blit_command_encoder` | implemented |  |
| `MTLBlitCommandEncoder` | `copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:` | `BlitCommandEncoder::copy_from_buffer` | implemented | same-buffer ranges must not overlap, as in Metal |
| `MTLBlitCommandEncoder` | `fillBuffer:range:value:` | `BlitCommandEncoder::fill_buffer` | implemented |  |
| `MTLBlitCommandEncoder` | `synchronizeResource:` | `BlitCommandEncoder::synchronize_resource` | partial | buffers only; a no-op apart from the storage-mode check |
| `MTLBlitCommandEncoder` | `synchronizeTexture:slice:level:` | `BlitCommandEncoder::synchronize_texture` | partial | a no-op apart from checking the slice and level |
| `MTLBlitCommandEncoder` | `copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:` | `BlitCommandEncoder::copy_from_texture` | partial | 2D textures and arrays only (origin and size are x, y and width, height); same pixel format; regions of one image must not overlap |
| `MTLBlitCommandEncoder` | `copyFromBuffer:sourceOffset:sourceBytesPerRow:sourceBytesPerImage:sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:` | `BlitCommandEncoder::copy_from_buffer_to_texture` | partial | 2D textures and arrays only; sourceBytesPerImage is not taken |
| `MTLBlitCommandEncoder` | `copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toBuffer:destinationOffset:destinationBytesPerRow:destinationBytesPerImage:` | `BlitCommandEncoder::copy_from_texture_to_buffer` | partial | 2D textures and arrays only; destinationBytesPerImage is not taken |
| `MTLBlitCommandEncoder` | `copyFromTexture:sourceSlice:sourceLevel:toTexture:destinationSlice:destinationLevel:sliceCount:levelCount:` | `BlitCommandEncoder::copy_from_texture_images` | implemented |  |
| `MTLBlitCommandEncoder` | `copyFromTexture:toTexture:` | `BlitCommandEncoder::copy_from_texture_to_texture` | implemented |  |
| `MTLBuffer` | `didModifyRange:` | `Buffer::did_modify_range` | implemented | managed buffers are always coherent here: only the call is checked |
| `MTLResource` | `heap` | `Buffer::heap` | partial | buffers only |
| `MTLResource` | `heapOffset` | `Buffer::heap_offset` | partial | buffers only |
| `MTLCommandBuffer` | `device` | `CommandBuffer::device` | implemented |  |
| `MTLCommandBuffer` | `commandQueue` | `CommandBuffer::command_queue` | implemented |  |
| `MTLCommandBuffer` | `kernelStartTime` | `CommandBuffer::kernel_start_time` | implemented | seconds since 1970; 0 before the commands start |
| `MTLCommandBuffer` | `kernelEndTime` | `CommandBuffer::kernel_end_time` | implemented | seconds since 1970; 0 before the commands finish |
| `MTLCommandBuffer` | `GPUStartTime` | `CommandBuffer::gpu_start_time` | partial | the CPU backend has no separate GPU: same as kernelStartTime |
| `MTLCommandBuffer` | `GPUEndTime` | `CommandBuffer::gpu_end_time` | partial | the CPU backend has no separate GPU: same as kernelEndTime |
| `MTLCommandBuffer` | `addScheduledHandler:` | `CommandBuffer::add_scheduled_handler` | implemented |  |
| `MTLCommandBuffer` | `waitUntilScheduled` | `CommandBuffer::wait_until_scheduled` | implemented |  |
| `MTLCommandBuffer` | `encodeWaitForEvent:value:` | `CommandBuffer::encode_wait_for_event` | implemented | a command buffer stops at an unsatisfied wait and goes on when the event is signalled |
| `MTLCommandBuffer` | `encodeSignalEvent:value:` | `CommandBuffer::encode_signal_event` | implemented |  |
| `MTLCommandBuffer` | `pushDebugGroup:` | `CommandBuffer::push_debug_group` | implemented | a group left open fails the commit |
| `MTLCommandBuffer` | `popDebugGroup` | `CommandBuffer::pop_debug_group` | implemented |  |
| `MTLDevice` | `newEvent` | `Device::new_event` | implemented |  |
| `MTLDevice` | `newSharedEvent` | `Device::new_shared_event` | implemented |  |
| `MTLDevice` | `newHeapWithDescriptor:` | `Device::new_heap` | partial | takes a size and a storage mode instead of a descriptor |
| `MTLEvent` | `device` | `Event::device` | implemented |  |
| `MTLEvent` | `label` | `Event::label` | implemented | with Event::set_label |
| `MTLSharedEvent` | `signaledValue` | `Event::signaled_value` | implemented | with Event::set_signaled_value |
| `MTLSharedEvent` | `waitUntilSignaledValue:timeoutMS:` | `Event::wait_until_signaled_value` | implemented |  |
| `MTLSharedEvent` | `notifyListener:atValue:block:` | `Event::notify_listener` | partial | the block runs on the thread that signals; there is no listener object |
| `MTLHeap` | `device` | `Heap::device` | implemented |  |
| `MTLHeap` | `label` | `Heap::label` | implemented | with Heap::set_label |
| `MTLHeap` | `storageMode` | `Heap::storage_mode` | implemented |  |
| `MTLHeap` | `size` | `Heap::size` | implemented |  |
| `MTLHeap` | `usedSize` | `Heap::used_size` | implemented | buffers are rounded up to 256 bytes |
| `MTLHeap` | `currentAllocatedSize` | `Heap::current_allocated_size` | implemented |  |
| `MTLHeap` | `maxAvailableSizeWithAlignment:` | `Heap::max_available_size_with_alignment` | implemented |  |
| `MTLHeap` | `newBufferWithLength:options:` | `Heap::new_buffer` | partial | options are a storage mode, which must match the heap's; Ok(None) is Metal's nil |
| `MTLBlitCommandEncoder` | `generateMipmapsForTexture:` | `BlitCommandEncoder::generate_mipmaps` | partial | 2x2 box filter; not for depth formats |
| `MTLBlitCommandEncoder` | `updateFence:` | `BlitCommandEncoder::update_fence` | implemented |  |
| `MTLBlitCommandEncoder` | `waitForFence:` | `BlitCommandEncoder::wait_for_fence` | partial | waiting for a fence that was not updated before fails the command buffer (Metal would hang) |
| `MTLComputeCommandEncoder` | `updateFence:` | `ComputeCommandEncoder::update_fence` | implemented |  |
| `MTLComputeCommandEncoder` | `waitForFence:` | `ComputeCommandEncoder::wait_for_fence` | partial | waiting for a fence that was not updated before fails the command buffer (Metal would hang) |
| `MTLRenderCommandEncoder` | `updateFence:afterStages:` | `RenderCommandEncoder::update_fence` | partial | no stages: the fence is updated after the whole pass |
| `MTLRenderCommandEncoder` | `waitForFence:beforeStages:` | `RenderCommandEncoder::wait_for_fence` | partial | no stages: waits before the whole pass; an unupdated fence fails the command buffer |
| `MTLDevice` | `newFence` | `Device::new_fence` | implemented |  |
| `MTLFence` | `device` | `Fence::device` | implemented |  |
| `MTLFence` | `label` | `Fence::label` | implemented | with Fence::set_label |
| `MTLRenderCommandEncoder` | `setViewport:` | `RenderCommandEncoder::set_viewport` | implemented |  |
| `MTLRenderCommandEncoder` | `setScissorRect:` | `RenderCommandEncoder::set_scissor_rect` | implemented | must lie inside the attachments |
| `MTLRenderCommandEncoder` | `setCullMode:` | `RenderCommandEncoder::set_cull_mode` | implemented |  |
| `MTLRenderCommandEncoder` | `setFrontFacingWinding:` | `RenderCommandEncoder::set_front_facing_winding` | implemented |  |
| `MTLRenderCommandEncoder` | `setDepthStencilState:` | `RenderCommandEncoder::set_depth_stencil_state` | partial |  |
| `MTLRenderCommandEncoder` | `drawPrimitives:vertexStart:vertexCount:instanceCount:` | `RenderCommandEncoder::draw_primitives_instanced` | partial | lines, line strips, triangles and triangle strips; no points |
| `MTLDevice` | `newDepthStencilStateWithDescriptor:` | `Device::new_depth_stencil_state` | partial |  |
| `MTLDepthStencilDescriptor` | `depthCompareFunction` | `DepthStencilDescriptor::depth_compare` | implemented | a struct field |
| `MTLDepthStencilDescriptor` | `depthWriteEnabled` | `DepthStencilDescriptor::depth_write_enabled` | implemented | a struct field |
| `MTLRenderPipelineColorAttachmentDescriptor` | `blendingEnabled` | `RenderPipelineColorAttachmentDescriptor::blending_enabled` | implemented | a struct field |
| `MTLRenderPipelineColorAttachmentDescriptor` | `sourceRGBBlendFactor` | `RenderPipelineColorAttachmentDescriptor::source_rgb_blend_factor` | implemented | a struct field |
| `MTLRenderPipelineColorAttachmentDescriptor` | `destinationRGBBlendFactor` | `RenderPipelineColorAttachmentDescriptor::destination_rgb_blend_factor` | implemented | a struct field |
| `MTLRenderPipelineColorAttachmentDescriptor` | `rgbBlendOperation` | `RenderPipelineColorAttachmentDescriptor::rgb_blend_operation` | implemented | a struct field |
| `MTLRenderPipelineColorAttachmentDescriptor` | `sourceAlphaBlendFactor` | `RenderPipelineColorAttachmentDescriptor::source_alpha_blend_factor` | implemented | a struct field |
| `MTLRenderPipelineColorAttachmentDescriptor` | `destinationAlphaBlendFactor` | `RenderPipelineColorAttachmentDescriptor::destination_alpha_blend_factor` | implemented | a struct field |
| `MTLRenderPipelineColorAttachmentDescriptor` | `alphaBlendOperation` | `RenderPipelineColorAttachmentDescriptor::alpha_blend_operation` | implemented | a struct field |
| `MTLRenderPipelineColorAttachmentDescriptor` | `writeMask` | `RenderPipelineColorAttachmentDescriptor::write_mask` | implemented | a struct field; four flags for red, green, blue and alpha |
| `MTLRenderPipelineDescriptor` | `vertexFunction` | `RenderPipelineDescriptor::vertex_function` | implemented | a struct field |
| `MTLRenderPipelineDescriptor` | `fragmentFunction` | `RenderPipelineDescriptor::fragment_function` | implemented | a struct field |
| `MTLRenderPipelineDescriptor` | `colorAttachments` | `RenderPipelineDescriptor::color_attachments` | partial | a list of up to 8 attachment descriptors |
| `MTLRenderCommandEncoder` | `setBlendColorRed:green:blue:alpha:` | `RenderCommandEncoder::set_blend_color` | implemented |  |
| `MTLRenderCommandEncoder` | `drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:` | `RenderCommandEncoder::draw_indexed_primitives` | partial | lines, line strips, triangles and triangle strips; no points; 16- and 32-bit indices |
| `MTLRenderCommandEncoder` | `drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:instanceCount:` | `RenderCommandEncoder::draw_indexed_primitives_instanced` | partial | lines, line strips, triangles and triangle strips; no points |
| `MTLDevice` | `minimumLinearTextureAlignmentForPixelFormat:` | `Device::minimum_linear_texture_alignment` | partial | the size of one pixel |
| `MTLBuffer` | `newTextureWithDescriptor:offset:bytesPerRow:` | `Buffer::new_texture_2d` | partial | 2D colour formats; no descriptor object; synced at command edges |
| `MTLTexture` | `buffer` | `Texture::buffer` | implemented |  |
| `MTLTexture` | `bufferOffset` | `Texture::buffer_offset` | implemented |  |
| `MTLTexture` | `bufferBytesPerRow` | `Texture::buffer_bytes_per_row` | implemented |  |
| `MTLHeap` | `newTextureWithDescriptor:` | `Heap::new_texture_2d_array` | partial | 2D and arrays; no descriptor object |
| `MTLCommandQueue` | `commandBufferWithDescriptor:` | `CommandQueue::new_command_buffer_with_descriptor` | partial | error options only |
| `MTLCommandBufferDescriptor` | `errorOptions` | `CommandBufferDescriptor::error_options` | implemented |  |
| `MTLCommandBuffer` | `errorOptions` | `CommandBuffer::error_options` | implemented |  |
| `MTLCommandBufferEncoderInfo` | `label` | `CommandBufferEncoderInfo::label` | implemented |  |
| `MTLCommandBufferEncoderInfo` | `debugSignposts` | `CommandBufferEncoderInfo::debug_signposts` | implemented |  |
| `MTLCommandBufferEncoderInfo` | `errorState` | `CommandBufferEncoderInfo::error_state` | implemented |  |
| `MTLCommandEncoder` | `label` | `set_label on each encoder` | implemented |  |
| `MTLCommandEncoder` | `insertDebugSignpost:` | `insert_debug_signpost on each encoder` | implemented |  |
| `MTLDevice` | `supportsCounterSampling:` | `Device::supports_counter_sampling` | implemented | dispatch and blit boundaries |
| `MTLDevice` | `newCounterSampleBufferWithDescriptor:error:` | `Device::new_counter_sample_buffer` | partial | timestamps only; takes a sample count |
| `MTLCounterSampleBuffer` | `sampleCount` | `CounterSampleBuffer::sample_count` | implemented |  |
| `MTLCounterSampleBuffer` | `resolveCounterRange:` | `CounterSampleBuffer::resolve_counter_range` | implemented |  |
| `MTLBlitCommandEncoder` | `sampleCountersInBuffer:atSampleIndex:withBarrier:` | `BlitCommandEncoder::sample_counters_in_buffer` | implemented |  |
| `MTLBlitCommandEncoder` | `resolveCounters:inRange:destinationBuffer:destinationOffset:` | `BlitCommandEncoder::resolve_counters` | implemented |  |
| `MTLComputeCommandEncoder` | `sampleCountersInBuffer:atSampleIndex:withBarrier:` | `ComputeCommandEncoder::sample_counters_in_buffer` | implemented |  |
| `MTLRenderCommandEncoder` | `setStencilReferenceValue:` | `RenderCommandEncoder::set_stencil_reference_value` | implemented |  |
| `MTLRenderCommandEncoder` | `setStencilFrontReferenceValue:backReferenceValue:` | `RenderCommandEncoder::set_stencil_reference_values` | implemented |  |
| `MTLRenderCommandEncoder` | `setVertexTexture:atIndex:` | `RenderCommandEncoder::set_vertex_texture` | implemented |  |
| `MTLRenderCommandEncoder` | `setVertexSamplerState:atIndex:` | `RenderCommandEncoder::set_vertex_sampler_state` | implemented |  |
| `MTLRenderCommandEncoder` | `setFragmentSamplerState:atIndex:` | `RenderCommandEncoder::set_fragment_sampler_state` | implemented |  |
| `MTLRenderCommandEncoder` | `drawPrimitives:vertexStart:vertexCount:instanceCount:baseInstance:` | `RenderCommandEncoder::draw_primitives_base_instance` | implemented |  |
| `MTLRenderCommandEncoder` | `drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:instanceCount:baseVertex:baseInstance:` | `RenderCommandEncoder::draw_indexed_primitives_base` | implemented |  |
| `MTLRenderCommandEncoder` | `drawPrimitives:indirectBuffer:indirectBufferOffset:` | `RenderCommandEncoder::draw_primitives_indirect` | implemented |  |
| `MTLRenderCommandEncoder` | `drawIndexedPrimitives:indexType:indexBuffer:indexBufferOffset:indirectBuffer:indirectBufferOffset:` | `RenderCommandEncoder::draw_indexed_primitives_indirect` | implemented |  |
| `MTLComputeCommandEncoder` | `setSamplerState:atIndex:` | `ComputeCommandEncoder::set_sampler_state` | implemented |  |
| `MTLComputeCommandEncoder` | `dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:` | `ComputeCommandEncoder::dispatch_threadgroups_indirect` | implemented |  |
| `MTLDevice` | `newSamplerStateWithDescriptor:` | `Device::new_sampler_state` | implemented |  |
| `MTLSamplerDescriptor` | `sAddressMode` | `SamplerDescriptor::s_address_mode` | implemented |  |
| `MTLSamplerDescriptor` | `tAddressMode` | `SamplerDescriptor::t_address_mode` | implemented |  |
| `MTLSamplerDescriptor` | `minFilter` | `SamplerDescriptor::min_filter` | implemented |  |
| `MTLSamplerDescriptor` | `magFilter` | `SamplerDescriptor::mag_filter` | implemented |  |
| `MTLSamplerDescriptor` | `mipFilter` | `SamplerDescriptor::mip_filter` | implemented |  |
| `MTLSamplerDescriptor` | `lodMinClamp` | `SamplerDescriptor::lod_min_clamp` | implemented |  |
| `MTLSamplerDescriptor` | `lodMaxClamp` | `SamplerDescriptor::lod_max_clamp` | implemented |  |
| `MTLSamplerDescriptor` | `compareFunction` | `SamplerDescriptor::compare_function` | implemented |  |
| `MTLStencilDescriptor` | `stencilCompareFunction` | `StencilDescriptor::stencil_compare_function` | implemented |  |
| `MTLStencilDescriptor` | `stencilFailureOperation` | `StencilDescriptor::stencil_failure_operation` | implemented |  |
| `MTLStencilDescriptor` | `depthFailureOperation` | `StencilDescriptor::depth_failure_operation` | implemented |  |
| `MTLStencilDescriptor` | `depthStencilPassOperation` | `StencilDescriptor::depth_stencil_pass_operation` | implemented |  |
| `MTLStencilDescriptor` | `readMask` | `StencilDescriptor::read_mask` | implemented |  |
| `MTLStencilDescriptor` | `writeMask` | `StencilDescriptor::write_mask` | implemented |  |
| `MTLDepthStencilDescriptor` | `frontFaceStencil` | `DepthStencilDescriptor::front_face_stencil` | implemented |  |
| `MTLDepthStencilDescriptor` | `backFaceStencil` | `DepthStencilDescriptor::back_face_stencil` | implemented |  |
| `MTLRenderPassDescriptor` | `stencilAttachment` | `RenderPassDescriptor::stencil` | implemented |  |
| `MTLRenderPipelineDescriptor` | `vertexDescriptor` | `RenderPipelineDescriptor::vertex_descriptor` | implemented |  |
| `MTLVertexAttributeDescriptor` | `format` | `VertexAttributeDescriptor::format` | implemented |  |
| `MTLVertexAttributeDescriptor` | `offset` | `VertexAttributeDescriptor::offset` | implemented |  |
| `MTLVertexAttributeDescriptor` | `bufferIndex` | `VertexAttributeDescriptor::buffer_index` | implemented |  |
| `MTLVertexBufferLayoutDescriptor` | `stride` | `VertexBufferLayoutDescriptor::stride` | implemented |  |
| `MTLVertexBufferLayoutDescriptor` | `stepFunction` | `VertexBufferLayoutDescriptor::step_function` | implemented |  |
| `MTLVertexBufferLayoutDescriptor` | `stepRate` | `VertexBufferLayoutDescriptor::step_rate` | implemented |  |
| `MTLVertexDescriptor` | `attributes` | `VertexDescriptor::attributes` | implemented |  |
| `MTLVertexDescriptor` | `layouts` | `VertexDescriptor::layouts` | implemented |  |
| `MTLRenderCommandEncoder` | `setTriangleFillMode:` | `RenderCommandEncoder::set_triangle_fill_mode` | implemented |  |
| `MTLRenderCommandEncoder` | `setDepthClipMode:` | `RenderCommandEncoder::set_depth_clip_mode` | implemented |  |
| `MTLRenderCommandEncoder` | `setDepthBias:slopeScale:clamp:` | `RenderCommandEncoder::set_depth_bias` | implemented |  |
| `MTLRenderCommandEncoder` | `setVisibilityResultMode:offset:` | `RenderCommandEncoder::set_visibility_result_mode` | implemented |  |
| `MTLRenderPassDescriptor` | `visibilityResultBuffer` | `RenderPassDescriptor::visibility_result_buffer` | implemented |  |
| `MTLRenderPipelineDescriptor` | `rasterSampleCount` | `RenderPipelineDescriptor::raster_sample_count` | implemented |  |
| `MTLDevice` | `supportsTextureSampleCount:` | `Device::supports_texture_sample_count` | implemented |  |
| `MTLTexture` | `sampleCount` | `Texture::sample_count` | implemented |  |
| `MTLRenderPassAttachmentDescriptor` | `resolveTexture` | `RenderPassDescriptor::set_color_resolve_texture` | implemented |  |
| `MTLIndirectCommandBufferDescriptor` | `commandTypes` | `IndirectCommandBufferDescriptor::command_types` | implemented |  |
| `MTLIndirectCommandBufferDescriptor` | `inheritPipelineState` | `IndirectCommandBufferDescriptor::inherit_pipeline_state` | implemented |  |
| `MTLIndirectCommandBufferDescriptor` | `inheritBuffers` | `IndirectCommandBufferDescriptor::inherit_buffers` | implemented |  |
| `MTLIndirectCommandBufferDescriptor` | `maxVertexBufferBindCount` | `IndirectCommandBufferDescriptor::max_vertex_buffer_bind_count` | implemented |  |
| `MTLIndirectCommandBufferDescriptor` | `maxFragmentBufferBindCount` | `IndirectCommandBufferDescriptor::max_fragment_buffer_bind_count` | implemented |  |
| `MTLIndirectCommandBufferDescriptor` | `maxKernelBufferBindCount` | `IndirectCommandBufferDescriptor::max_kernel_buffer_bind_count` | implemented |  |
| `MTLDevice` | `newIndirectCommandBufferWithDescriptor:maxCommandCount:options:` | `Device::new_indirect_command_buffer` | partial | no options |
| `MTLIndirectCommandBuffer` | `size` | `IndirectCommandBuffer::size` | implemented |  |
| `MTLIndirectCommandBuffer` | `resetWithRange:` | `IndirectCommandBuffer::reset` | implemented |  |
| `MTLIndirectCommandBuffer` | `indirectRenderCommandAtIndex:` | `IndirectCommandBuffer::indirect_render_command` | implemented |  |
| `MTLIndirectCommandBuffer` | `indirectComputeCommandAtIndex:` | `IndirectCommandBuffer::indirect_compute_command` | implemented |  |
| `MTLIndirectRenderCommand` | `setRenderPipelineState:` | `IndirectRenderCommand::set_render_pipeline_state` | implemented |  |
| `MTLIndirectRenderCommand` | `setVertexBuffer:offset:atIndex:` | `IndirectRenderCommand::set_vertex_buffer` | implemented |  |
| `MTLIndirectRenderCommand` | `setFragmentBuffer:offset:atIndex:` | `IndirectRenderCommand::set_fragment_buffer` | implemented |  |
| `MTLIndirectRenderCommand` | `drawPrimitives:vertexStart:vertexCount:instanceCount:baseInstance:` | `IndirectRenderCommand::draw_primitives` | implemented |  |
| `MTLIndirectRenderCommand` | `drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:instanceCount:baseVertex:baseInstance:` | `IndirectRenderCommand::draw_indexed_primitives` | implemented |  |
| `MTLIndirectRenderCommand` | `reset` | `IndirectRenderCommand::reset` | implemented |  |
| `MTLIndirectComputeCommand` | `setComputePipelineState:` | `IndirectComputeCommand::set_compute_pipeline_state` | implemented |  |
| `MTLIndirectComputeCommand` | `setKernelBuffer:offset:atIndex:` | `IndirectComputeCommand::set_kernel_buffer` | implemented |  |
| `MTLIndirectComputeCommand` | `concurrentDispatchThreadgroups:threadsPerThreadgroup:` | `IndirectComputeCommand::concurrent_dispatch_threadgroups` | implemented |  |
| `MTLIndirectComputeCommand` | `concurrentDispatchThreads:threadsPerThreadgroup:` | `IndirectComputeCommand::concurrent_dispatch_threads` | implemented |  |
| `MTLIndirectComputeCommand` | `setBarrier` | `IndirectComputeCommand::set_barrier` | implemented |  |
| `MTLIndirectComputeCommand` | `clearBarrier` | `IndirectComputeCommand::clear_barrier` | implemented |  |
| `MTLIndirectComputeCommand` | `reset` | `IndirectComputeCommand::reset` | implemented |  |
| `MTLIndirectComputeCommand` | `setThreadgroupMemoryLength:atIndex:` | `IndirectComputeCommand::set_threadgroup_memory_length` | implemented |  |
| `MTLRenderCommandEncoder` | `executeCommandsInBuffer:withRange:` | `RenderCommandEncoder::execute_commands_in_buffer` | implemented |  |
| `MTLRenderCommandEncoder` | `executeCommandsInBuffer:indirectBuffer:indirectBufferOffset:` | `RenderCommandEncoder::execute_commands_in_buffer_indirect` | implemented |  |
| `MTLComputeCommandEncoder` | `executeCommandsInBuffer:withRange:` | `ComputeCommandEncoder::execute_commands_in_buffer` | implemented |  |
| `MTLComputeCommandEncoder` | `executeCommandsInBuffer:indirectBuffer:indirectBufferOffset:` | `ComputeCommandEncoder::execute_commands_in_buffer_indirect` | implemented |  |
| `MTLBlitCommandEncoder` | `resetCommandsInBuffer:withRange:` | `BlitCommandEncoder::reset_commands_in_buffer` | implemented |  |
| `MTLBlitCommandEncoder` | `copyIndirectCommandBuffer:sourceRange:destination:destinationIndex:` | `BlitCommandEncoder::copy_indirect_command_buffer` | implemented |  |
| `MTLBlitCommandEncoder` | `optimizeIndirectCommandBuffer:withRange:` | `BlitCommandEncoder::optimize_indirect_command_buffer` | implemented |  |
| `MTLBuffer` | `gpuAddress` | `Buffer::gpu_address` | implemented |  |
| `MTLDevice` | `newMTL4CommandQueue` | `Device::new_mtl4_command_queue` | implemented |  |
| `MTLDevice` | `newCommandAllocator` | `Device::new_command_allocator` | implemented |  |
| `MTLDevice` | `newCommandBuffer` | `Device::new_mtl4_command_buffer` | implemented |  |
| `MTLDevice` | `newArgumentTableWithDescriptor:error:` | `Device::new_argument_table` | implemented |  |
| `MTL4ArgumentTableDescriptor` | `maxBufferBindCount` | `ArgumentTableDescriptor::max_buffer_bind_count` | implemented |  |
| `MTL4ArgumentTableDescriptor` | `maxTextureBindCount` | `ArgumentTableDescriptor::max_texture_bind_count` | implemented |  |
| `MTL4ArgumentTableDescriptor` | `maxSamplerStateBindCount` | `ArgumentTableDescriptor::max_sampler_state_bind_count` | implemented |  |
| `MTL4ArgumentTable` | `setAddress:atIndex:` | `ArgumentTable::set_address` | implemented |  |
| `MTL4ArgumentTable` | `setTexture:atIndex:` | `ArgumentTable::set_texture` | implemented |  |
| `MTL4ArgumentTable` | `setSamplerState:atIndex:` | `ArgumentTable::set_sampler_state` | implemented |  |
| `MTL4CommandAllocator` | `reset` | `CommandAllocator::reset` | implemented |  |
| `MTL4CommandBuffer` | `beginCommandBufferWithAllocator:` | `Mtl4CommandBuffer::begin` | implemented |  |
| `MTL4CommandBuffer` | `endCommandBuffer` | `Mtl4CommandBuffer::end` | implemented |  |
| `MTL4CommandBuffer` | `computeCommandEncoder` | `Mtl4CommandBuffer::compute_command_encoder` | implemented |  |
| `MTL4CommandEncoder` | `endEncoding` | `Mtl4ComputeCommandEncoder::end_encoding` | implemented |  |
| `MTL4ComputeCommandEncoder` | `setComputePipelineState:` | `Mtl4ComputeCommandEncoder::set_compute_pipeline_state` | implemented |  |
| `MTL4ComputeCommandEncoder` | `setArgumentTable:` | `Mtl4ComputeCommandEncoder::set_argument_table` | implemented |  |
| `MTL4ComputeCommandEncoder` | `setThreadgroupMemoryLength:atIndex:` | `Mtl4ComputeCommandEncoder::set_threadgroup_memory_length` | implemented |  |
| `MTL4ComputeCommandEncoder` | `dispatchThreads:threadsPerThreadgroup:` | `Mtl4ComputeCommandEncoder::dispatch_threads` | implemented |  |
| `MTL4ComputeCommandEncoder` | `dispatchThreadgroups:threadsPerThreadgroup:` | `Mtl4ComputeCommandEncoder::dispatch_threadgroups` | implemented |  |
| `MTL4ComputeCommandEncoder` | `copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:` | `Mtl4ComputeCommandEncoder::copy_buffer` | implemented |  |
| `MTL4ComputeCommandEncoder` | `fillBuffer:range:value:` | `Mtl4ComputeCommandEncoder::fill_buffer` | implemented |  |
| `MTL4CommandQueue` | `commit:count:` | `Mtl4CommandQueue::commit` | implemented |  |
| `MTL4CommandQueue` | `commit:count:options:` | `Mtl4CommandQueue::commit_with_feedback` | implemented |  |
| `MTL4CommandQueue` | `signalEvent:value:` | `Mtl4CommandQueue::signal_event` | implemented |  |
| `MTL4CommandQueue` | `waitForEvent:value:` | `Mtl4CommandQueue::wait_for_event` | implemented |  |
| `MTL4CommandQueue` | `addResidencySet:` | `Mtl4CommandQueue::add_residency_set` | implemented |  |
| `MTL4CommandQueue` | `removeResidencySet:` | `Mtl4CommandQueue::remove_residency_set` | implemented |  |
| `MTL4CommitFeedback` | `error` | `CommitFeedback::error` | implemented |  |
| `MTLResidencySet` | `addAllocation:` | `ResidencySet::add_allocation` | implemented |  |
| `MTLResidencySet` | `removeAllocation:` | `ResidencySet::remove_allocation` | implemented |  |
| `MTLResidencySet` | `containsAllocation:` | `ResidencySet::contains_allocation` | implemented |  |
| `MTLResidencySet` | `allocationCount` | `ResidencySet::allocation_count` | implemented |  |
| `MTLResidencySet` | `commit` | `ResidencySet::commit` | implemented |  |
| `MTL4CommandBuffer` | `renderCommandEncoderWithDescriptor:` | `Mtl4CommandBuffer::render_command_encoder` | implemented |  |
| `MTL4RenderCommandEncoder` | `setRenderPipelineState:` | `Mtl4RenderCommandEncoder::set_render_pipeline_state` | implemented |  |
| `MTL4RenderCommandEncoder` | `setArgumentTable:atStages:` | `Mtl4RenderCommandEncoder::set_argument_table` | implemented |  |
| `MTL4RenderCommandEncoder` | `setViewport:` | `Mtl4RenderCommandEncoder::set_viewport` | implemented |  |
| `MTL4RenderCommandEncoder` | `setScissorRect:` | `Mtl4RenderCommandEncoder::set_scissor_rect` | implemented |  |
| `MTL4RenderCommandEncoder` | `setCullMode:` | `Mtl4RenderCommandEncoder::set_cull_mode` | implemented |  |
| `MTL4RenderCommandEncoder` | `setFrontFacingWinding:` | `Mtl4RenderCommandEncoder::set_front_facing_winding` | implemented |  |
| `MTL4RenderCommandEncoder` | `setDepthStencilState:` | `Mtl4RenderCommandEncoder::set_depth_stencil_state` | implemented |  |
| `MTL4RenderCommandEncoder` | `drawPrimitives:vertexStart:vertexCount:` | `Mtl4RenderCommandEncoder::draw_primitives` | implemented |  |
| `MTL4RenderCommandEncoder` | `drawPrimitives:vertexStart:vertexCount:instanceCount:` | `Mtl4RenderCommandEncoder::draw_primitives_instanced` | implemented |  |
| `MTL4RenderCommandEncoder` | `drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferLength:` | `Mtl4RenderCommandEncoder::draw_indexed_primitives` | implemented |  |
| `MTL4CommandEncoder` | `barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:` | `Mtl4ComputeCommandEncoder::barrier_after_encoder_stages` | implemented | also on Mtl4RenderCommandEncoder |
| `MTL4CommandEncoder` | `barrierAfterQueueStages:beforeStages:visibilityOptions:` | `Mtl4ComputeCommandEncoder::barrier_after_queue_stages` | implemented | also on Mtl4RenderCommandEncoder |
| `MTL4CommandEncoder` | `barrierAfterStages:beforeQueueStages:visibilityOptions:` | `Mtl4ComputeCommandEncoder::barrier_after_stages` | implemented | also on Mtl4RenderCommandEncoder |
| `MTL4CommandEncoder` | `updateFence:afterEncoderStages:` | `Mtl4ComputeCommandEncoder::update_fence` | implemented | also on Mtl4RenderCommandEncoder |
| `MTL4CommandEncoder` | `waitForFence:beforeEncoderStages:` | `Mtl4ComputeCommandEncoder::wait_for_fence` | implemented | also on Mtl4RenderCommandEncoder |
| `MTL4ComputeCommandEncoder` | `dispatchThreadgroupsWithIndirectBuffer:threadsPerThreadgroup:` | `Mtl4ComputeCommandEncoder::dispatch_threadgroups_indirect` | implemented |  |
| `MTL4ComputeCommandEncoder` | `copyFromTexture:toTexture:` | `Mtl4ComputeCommandEncoder::copy_from_texture_to_texture` | implemented |  |
| `MTL4ComputeCommandEncoder` | `copyFromTexture:sourceSlice:sourceLevel:toTexture:destinationSlice:destinationLevel:sliceCount:levelCount:` | `Mtl4ComputeCommandEncoder::copy_from_texture_images` | implemented |  |
| `MTL4ComputeCommandEncoder` | `copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:` | `Mtl4ComputeCommandEncoder::copy_from_texture` | implemented |  |
| `MTL4ComputeCommandEncoder` | `copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toBuffer:destinationOffset:destinationBytesPerRow:destinationBytesPerImage:` | `Mtl4ComputeCommandEncoder::copy_from_texture_to_buffer` | implemented |  |
| `MTL4ComputeCommandEncoder` | `copyFromBuffer:sourceOffset:sourceBytesPerRow:sourceBytesPerImage:sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:` | `Mtl4ComputeCommandEncoder::copy_from_buffer_to_texture` | implemented |  |
| `MTL4ComputeCommandEncoder` | `generateMipmapsForTexture:` | `Mtl4ComputeCommandEncoder::generate_mipmaps` | implemented |  |
| `MTL4RenderCommandEncoder` | `setBlendColorRed:green:blue:alpha:` | `Mtl4RenderCommandEncoder::set_blend_color` | implemented |  |
| `MTL4RenderCommandEncoder` | `setStencilReferenceValue:` | `Mtl4RenderCommandEncoder::set_stencil_reference_value` | implemented |  |
| `MTL4RenderCommandEncoder` | `setStencilFrontReferenceValue:backReferenceValue:` | `Mtl4RenderCommandEncoder::set_stencil_reference_values` | implemented |  |
| `MTL4RenderCommandEncoder` | `setTriangleFillMode:` | `Mtl4RenderCommandEncoder::set_triangle_fill_mode` | implemented |  |
| `MTL4RenderCommandEncoder` | `setDepthClipMode:` | `Mtl4RenderCommandEncoder::set_depth_clip_mode` | implemented |  |
| `MTL4RenderCommandEncoder` | `setDepthBias:slopeScale:clamp:` | `Mtl4RenderCommandEncoder::set_depth_bias` | implemented |  |
| `MTL4RenderCommandEncoder` | `setVisibilityResultMode:offset:` | `Mtl4RenderCommandEncoder::set_visibility_result_mode` | implemented |  |
| `MTL4RenderCommandEncoder` | `drawPrimitives:vertexStart:vertexCount:instanceCount:baseInstance:` | `Mtl4RenderCommandEncoder::draw_primitives_base_instance` | implemented |  |
| `MTL4RenderCommandEncoder` | `drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferLength:instanceCount:baseVertex:baseInstance:` | `Mtl4RenderCommandEncoder::draw_indexed_primitives_base` | implemented |  |
| `MTL4RenderCommandEncoder` | `drawPrimitives:indirectBuffer:` | `Mtl4RenderCommandEncoder::draw_primitives_indirect` | implemented |  |
| `MTL4RenderCommandEncoder` | `drawIndexedPrimitives:indexType:indexBuffer:indexBufferLength:indirectBuffer:` | `Mtl4RenderCommandEncoder::draw_indexed_primitives_indirect` | implemented |  |
| `MTLDevice` | `newCompilerWithDescriptor:error:` | `Device::new_compiler` | implemented |  |
| `MTLDevice` | `newCounterHeapWithDescriptor:error:` | `Device::new_counter_heap` | implemented |  |
| `MTL4Compiler` | `device` | `Mtl4Compiler::device` | implemented |  |
| `MTL4Compiler` | `newComputePipelineStateWithDescriptor:compilerTaskOptions:error:` | `Mtl4Compiler::new_compute_pipeline_state` | implemented |  |
| `MTL4Compiler` | `newRenderPipelineStateWithDescriptor:compilerTaskOptions:error:` | `Mtl4Compiler::new_render_pipeline_state` | implemented |  |
| `MTL4LibraryFunctionDescriptor` | `name` | `LibraryFunctionDescriptor::name` | implemented |  |
| `MTL4LibraryFunctionDescriptor` | `library` | `LibraryFunctionDescriptor::library` | implemented |  |
| `MTL4ComputePipelineDescriptor` | `computeFunctionDescriptor` | `Mtl4ComputePipelineDescriptor::compute_function` | implemented |  |
| `MTL4RenderPipelineDescriptor` | `vertexFunctionDescriptor` | `Mtl4RenderPipelineDescriptor::vertex_function` | implemented |  |
| `MTL4RenderPipelineDescriptor` | `fragmentFunctionDescriptor` | `Mtl4RenderPipelineDescriptor::fragment_function` | implemented |  |
| `MTL4RenderPipelineDescriptor` | `vertexDescriptor` | `Mtl4RenderPipelineDescriptor::vertex_descriptor` | implemented |  |
| `MTL4RenderPipelineDescriptor` | `rasterSampleCount` | `Mtl4RenderPipelineDescriptor::raster_sample_count` | implemented |  |
| `MTL4RenderPipelineDescriptor` | `colorAttachments` | `Mtl4RenderPipelineDescriptor::color_attachments` | implemented |  |
| `MTL4CounterHeap` | `count` | `CounterHeap::count` | implemented |  |
| `MTL4CounterHeap` | `resolveCounterRange:` | `CounterHeap::resolve_counter_range` | implemented |  |
| `MTL4CounterHeap` | `invalidateCounterRange:` | `CounterHeap::invalidate_counter_range` | implemented |  |
| `MTL4CommandBuffer` | `writeTimestampIntoHeap:atIndex:` | `Mtl4CommandBuffer::write_timestamp` | implemented |  |
| `MTL4CommandBuffer` | `resolveCounterHeap:withRange:intoBuffer:waitFence:updateFence:` | `Mtl4CommandBuffer::resolve_counter_heap` | partial | no fences |
| `MTL4ComputeCommandEncoder` | `writeTimestampWithGranularity:intoHeap:atIndex:` | `Mtl4ComputeCommandEncoder::write_timestamp` | implemented |  |
| `MTL4RenderCommandEncoder` | `writeTimestampWithGranularity:afterStage:intoHeap:atIndex:` | `Mtl4RenderCommandEncoder::write_timestamp` | partial | taken after the whole pass |
| `MTLDrawable` | `present` | `Drawable::present` | implemented |  |
| `MTLDrawable` | `addPresentedHandler:` | `Drawable::add_presented_handler` | implemented |  |
| `MTLDrawable` | `presentedTime` | `Drawable::presented_time` | implemented |  |
| `MTLDrawable` | `drawableID` | `Drawable::drawable_id` | implemented |  |
| `MTLCommandBuffer` | `presentDrawable:` | `CommandBuffer::present_drawable` | implemented |  |
| `MTL4CommandQueue` | `waitForDrawable:` | `Mtl4CommandQueue::wait_for_drawable` | implemented |  |
| `MTL4CommandQueue` | `signalDrawable:` | `Mtl4CommandQueue::signal_drawable` | implemented |  |

## Coverage by area

| Area | Protocols and classes | Members | Implemented |
| --- | ---: | ---: | ---: |
| Metal 4 (MTL4*) | 57 | 412 | 79 |
| Render pipelines and render encoding | 22 | 354 | 52 |
| Device and other | 18 | 212 | 33 |
| Command queues, buffers and encoders | 23 | 204 | 61 |
| Textures, samplers and pixel formats | 30 | 166 | 37 |
| Ray tracing and acceleration structures | 19 | 147 | 0 |
| Buffers, heaps and resources | 28 | 140 | 32 |
| Compute pipelines and compute encoding | 9 | 99 | 25 |
| Libraries, functions and shader linking | 19 | 97 | 4 |
| Counters, indirect commands and I/O | 3 | 4 | 0 |

## Every protocol and class

| Name | Kind | Members | Implemented | Header |
| --- | --- | ---: | ---: | --- |
| `MTL4AccelerationStructureDescriptor` | interface | 0 | 0 | MTL4AccelerationStructure.h |
| `MTL4AccelerationStructureGeometryDescriptor` | interface | 7 | 0 | MTL4AccelerationStructure.h |
| `MTL4PrimitiveAccelerationStructureDescriptor` | interface | 6 | 0 | MTL4AccelerationStructure.h |
| `MTL4AccelerationStructureTriangleGeometryDescriptor` | interface | 8 | 0 | MTL4AccelerationStructure.h |
| `MTL4AccelerationStructureBoundingBoxGeometryDescriptor` | interface | 3 | 0 | MTL4AccelerationStructure.h |
| `MTL4AccelerationStructureMotionTriangleGeometryDescriptor` | interface | 8 | 0 | MTL4AccelerationStructure.h |
| `MTL4AccelerationStructureMotionBoundingBoxGeometryDescriptor` | interface | 3 | 0 | MTL4AccelerationStructure.h |
| `MTL4AccelerationStructureCurveGeometryDescriptor` | interface | 14 | 0 | MTL4AccelerationStructure.h |
| `MTL4AccelerationStructureMotionCurveGeometryDescriptor` | interface | 14 | 0 | MTL4AccelerationStructure.h |
| `MTL4InstanceAccelerationStructureDescriptor` | interface | 9 | 0 | MTL4AccelerationStructure.h |
| `MTL4IndirectInstanceAccelerationStructureDescriptor` | interface | 11 | 0 | MTL4AccelerationStructure.h |
| `MTL4Archive` | protocol | 6 | 0 | MTL4Archive.h |
| `MTL4ArgumentTableDescriptor` | interface | 6 | 3 | MTL4ArgumentTable.h |
| `MTL4ArgumentTable` | protocol | 7 | 3 | MTL4ArgumentTable.h |
| `MTL4BinaryFunction` | protocol | 2 | 0 | MTL4BinaryFunction.h |
| `MTL4BinaryFunctionDescriptor` | interface | 3 | 0 | MTL4BinaryFunctionDescriptor.h |
| `MTL4CommandAllocatorDescriptor` | interface | 1 | 0 | MTL4CommandAllocator.h |
| `MTL4CommandAllocator` | protocol | 4 | 1 | MTL4CommandAllocator.h |
| `MTL4CommandBufferOptions` | interface | 1 | 0 | MTL4CommandBuffer.h |
| `MTL4CommandBuffer` | protocol | 15 | 6 | MTL4CommandBuffer.h |
| `MTL4CommandEncoder` | protocol | 11 | 6 | MTL4CommandEncoder.h |
| `MTL4CommitOptions` | interface | 1 | 0 | MTL4CommandQueue.h |
| `MTL4CommandQueueDescriptor` | interface | 2 | 0 | MTL4CommandQueue.h |
| `MTL4CommandQueue` | protocol | 16 | 8 | MTL4CommandQueue.h |
| `MTL4CommitFeedback` | protocol | 3 | 1 | MTL4CommitFeedback.h |
| `MTL4CompilerDescriptor` | interface | 2 | 0 | MTL4Compiler.h |
| `MTL4CompilerTaskOptions` | interface | 1 | 0 | MTL4Compiler.h |
| `MTL4Compiler` | protocol | 23 | 3 | MTL4Compiler.h |
| `MTL4CompilerTask` | protocol | 3 | 0 | MTL4CompilerTask.h |
| `MTL4ComputeCommandEncoder` | protocol | 36 | 15 | MTL4ComputeCommandEncoder.h |
| `MTL4ComputePipelineDescriptor` | interface | 8 | 1 | MTL4ComputePipeline.h |
| `MTL4CounterHeapDescriptor` | interface | 2 | 0 | MTL4Counters.h |
| `MTL4CounterHeap` | protocol | 5 | 3 | MTL4Counters.h |
| `MTL4FunctionDescriptor` | interface | 0 | 0 | MTL4FunctionDescriptor.h |
| `MTL4LibraryDescriptor` | interface | 3 | 0 | MTL4LibraryDescriptor.h |
| `MTL4LibraryFunctionDescriptor` | interface | 2 | 2 | MTL4LibraryFunctionDescriptor.h |
| `MTL4StaticLinkingDescriptor` | interface | 3 | 0 | MTL4LinkingDescriptor.h |
| `MTL4PipelineStageDynamicLinkingDescriptor` | interface | 3 | 0 | MTL4LinkingDescriptor.h |
| `MTL4RenderPipelineDynamicLinkingDescriptor` | interface | 5 | 0 | MTL4LinkingDescriptor.h |
| `MTL4MachineLearningCommandEncoder` | protocol | 3 | 0 | MTL4MachineLearningCommandEncoder.h |
| `MTL4MachineLearningPipelineDescriptor` | interface | 6 | 0 | MTL4MachineLearningPipeline.h |
| `MTL4MachineLearningPipelineReflection` | interface | 1 | 0 | MTL4MachineLearningPipeline.h |
| `MTL4MachineLearningPipelineState` | protocol | 4 | 0 | MTL4MachineLearningPipeline.h |
| `MTL4MeshRenderPipelineDescriptor` | interface | 26 | 0 | MTL4MeshRenderPipeline.h |
| `MTL4PipelineDataSetSerializerDescriptor` | interface | 1 | 0 | MTL4PipelineDataSetSerializer.h |
| `MTL4PipelineDataSetSerializer` | protocol | 2 | 0 | MTL4PipelineDataSetSerializer.h |
| `MTL4PipelineOptions` | interface | 2 | 0 | MTL4PipelineState.h |
| `MTL4PipelineDescriptor` | interface | 2 | 0 | MTL4PipelineState.h |
| `MTL4RenderCommandEncoder` | protocol | 41 | 22 | MTL4RenderCommandEncoder.h |
| `MTL4RenderPassDescriptor` | interface | 17 | 0 | MTL4RenderPass.h |
| `MTL4RenderPipelineColorAttachmentDescriptor` | interface | 10 | 0 | MTL4RenderPipeline.h |
| `MTL4RenderPipelineColorAttachmentDescriptorArray` | interface | 3 | 0 | MTL4RenderPipeline.h |
| `MTL4RenderPipelineBinaryFunctionsDescriptor` | interface | 6 | 0 | MTL4RenderPipeline.h |
| `MTL4RenderPipelineDescriptor` | interface | 17 | 5 | MTL4RenderPipeline.h |
| `MTL4SpecializedFunctionDescriptor` | interface | 3 | 0 | MTL4SpecializedFunctionDescriptor.h |
| `MTL4StitchedFunctionDescriptor` | interface | 2 | 0 | MTL4StitchedFunctionDescriptor.h |
| `MTL4TileRenderPipelineDescriptor` | interface | 9 | 0 | MTL4TileRenderPipeline.h |
| `MTLAccelerationStructureDescriptor` | interface | 1 | 0 | MTLAccelerationStructure.h |
| `MTLAccelerationStructureGeometryDescriptor` | interface | 8 | 0 | MTLAccelerationStructure.h |
| `MTLPrimitiveAccelerationStructureDescriptor` | interface | 7 | 0 | MTLAccelerationStructure.h |
| `MTLAccelerationStructureTriangleGeometryDescriptor` | interface | 12 | 0 | MTLAccelerationStructure.h |
| `MTLAccelerationStructureBoundingBoxGeometryDescriptor` | interface | 5 | 0 | MTLAccelerationStructure.h |
| `MTLMotionKeyframeData` | interface | 3 | 0 | MTLAccelerationStructure.h |
| `MTLAccelerationStructureMotionTriangleGeometryDescriptor` | interface | 11 | 0 | MTLAccelerationStructure.h |
| `MTLAccelerationStructureMotionBoundingBoxGeometryDescriptor` | interface | 4 | 0 | MTLAccelerationStructure.h |
| `MTLAccelerationStructureCurveGeometryDescriptor` | interface | 18 | 0 | MTLAccelerationStructure.h |
| `MTLAccelerationStructureMotionCurveGeometryDescriptor` | interface | 16 | 0 | MTLAccelerationStructure.h |
| `MTLInstanceAccelerationStructureDescriptor` | interface | 13 | 0 | MTLAccelerationStructure.h |
| `MTLIndirectInstanceAccelerationStructureDescriptor` | interface | 16 | 0 | MTLAccelerationStructure.h |
| `MTLAccelerationStructure` | protocol | 2 | 0 | MTLAccelerationStructure.h |
| `MTLAccelerationStructureCommandEncoder` | protocol | 14 | 0 | MTLAccelerationStructureCommandEncoder.h |
| `MTLAccelerationStructurePassSampleBufferAttachmentDescriptor` | interface | 3 | 0 | MTLAccelerationStructureCommandEncoder.h |
| `MTLAccelerationStructurePassSampleBufferAttachmentDescriptorArray` | interface | 2 | 0 | MTLAccelerationStructureCommandEncoder.h |
| `MTLAccelerationStructurePassDescriptor` | interface | 2 | 0 | MTLAccelerationStructureCommandEncoder.h |
| `MTLAllocation` | protocol | 1 | 0 | MTLAllocation.h |
| `MTLType` | interface | 1 | 0 | MTLArgument.h |
| `MTLStructMember` | interface | 9 | 0 | MTLArgument.h |
| `MTLStructType` | interface | 2 | 0 | MTLArgument.h |
| `MTLArrayType` | interface | 9 | 0 | MTLArgument.h |
| `MTLPointerType` | interface | 7 | 0 | MTLArgument.h |
| `MTLTextureReferenceType` | interface | 4 | 0 | MTLArgument.h |
| `MTLTensorReferenceType` | interface | 4 | 0 | MTLArgument.h |
| `MTLArgument` | interface | 16 | 0 | MTLArgument.h |
| `MTLBinding` | protocol | 6 | 0 | MTLArgument.h |
| `MTLBufferBinding` | protocol | 5 | 0 | MTLArgument.h |
| `MTLThreadgroupBinding` | protocol | 2 | 0 | MTLArgument.h |
| `MTLTextureBinding` | protocol | 4 | 0 | MTLArgument.h |
| `MTLObjectPayloadBinding` | protocol | 2 | 0 | MTLArgument.h |
| `MTLTensorBinding` | protocol | 3 | 0 | MTLArgument.h |
| `MTLArgumentEncoder` | protocol | 27 | 0 | MTLArgumentEncoder.h |
| `MTLBinaryArchiveDescriptor` | interface | 1 | 0 | MTLBinaryArchive.h |
| `MTLBinaryArchive` | protocol | 9 | 0 | MTLBinaryArchive.h |
| `MTLBlitCommandEncoder` | protocol | 24 | 17 | MTLBlitCommandEncoder.h |
| `MTLBlitPassSampleBufferAttachmentDescriptor` | interface | 3 | 0 | MTLBlitPass.h |
| `MTLBlitPassSampleBufferAttachmentDescriptorArray` | interface | 2 | 0 | MTLBlitPass.h |
| `MTLBlitPassDescriptor` | interface | 2 | 0 | MTLBlitPass.h |
| `MTLBuffer` | protocol | 11 | 5 | MTLBuffer.h |
| `MTLCaptureDescriptor` | interface | 3 | 0 | MTLCaptureManager.h |
| `MTLCaptureManager` | interface | 13 | 0 | MTLCaptureManager.h |
| `MTLCaptureScope` | protocol | 6 | 0 | MTLCaptureScope.h |
| `MTLCommandBufferDescriptor` | interface | 3 | 1 | MTLCommandBuffer.h |
| `MTLCommandBufferEncoderInfo` | protocol | 3 | 3 | MTLCommandBuffer.h |
| `MTLCommandBuffer` | protocol | 38 | 24 | MTLCommandBuffer.h |
| `MTLCommandEncoder` | protocol | 7 | 3 | MTLCommandEncoder.h |
| `MTLCommandQueue` | protocol | 10 | 3 | MTLCommandQueue.h |
| `MTLCommandQueueDescriptor` | interface | 2 | 0 | MTLCommandQueue.h |
| `MTLComputeCommandEncoder` | protocol | 39 | 14 | MTLComputeCommandEncoder.h |
| `MTLComputePassSampleBufferAttachmentDescriptor` | interface | 3 | 0 | MTLComputePass.h |
| `MTLComputePassSampleBufferAttachmentDescriptorArray` | interface | 2 | 0 | MTLComputePass.h |
| `MTLComputePassDescriptor` | interface | 3 | 0 | MTLComputePass.h |
| `MTLComputePipelineReflection` | interface | 2 | 0 | MTLComputePipeline.h |
| `MTLComputePipelineDescriptor` | interface | 16 | 0 | MTLComputePipeline.h |
| `MTLComputePipelineState` | protocol | 18 | 3 | MTLComputePipeline.h |
| `MTLCounter` | protocol | 1 | 0 | MTLCounters.h |
| `MTLCounterSet` | protocol | 2 | 0 | MTLCounters.h |
| `MTLCounterSampleBufferDescriptor` | interface | 4 | 0 | MTLCounters.h |
| `MTLCounterSampleBuffer` | protocol | 4 | 2 | MTLCounters.h |
| `MTLStencilDescriptor` | interface | 6 | 6 | MTLDepthStencil.h |
| `MTLDepthStencilDescriptor` | interface | 5 | 4 | MTLDepthStencil.h |
| `MTLDepthStencilState` | protocol | 3 | 0 | MTLDepthStencil.h |
| `MTLArgumentDescriptor` | interface | 7 | 0 | MTLDevice.h |
| `MTLArchitecture` | interface | 1 | 0 | MTLDevice.h |
| `MTLDevice` | protocol | 135 | 29 | MTLDevice.h |
| `NSProcessInfo` | interface | 2 | 0 | MTLDeviceCertification.h |
| `MTLDrawable` | protocol | 6 | 4 | MTLDrawable.h |
| `MTLDynamicLibrary` | protocol | 4 | 0 | MTLDynamicLibrary.h |
| `MTLEvent` | protocol | 2 | 2 | MTLEvent.h |
| `MTLSharedEventListener` | interface | 4 | 0 | MTLEvent.h |
| `MTLSharedEvent` | protocol | 4 | 3 | MTLEvent.h |
| `MTLSharedEventHandle` | interface | 1 | 0 | MTLEvent.h |
| `MTLFence` | protocol | 2 | 2 | MTLFence.h |
| `MTLFunctionConstantValues` | interface | 4 | 0 | MTLFunctionConstantValues.h |
| `MTLFunctionDescriptor` | interface | 6 | 0 | MTLFunctionDescriptor.h |
| `MTLIntersectionFunctionDescriptor` | interface | 0 | 0 | MTLFunctionDescriptor.h |
| `MTLFunctionHandle` | protocol | 4 | 0 | MTLFunctionHandle.h |
| `MTLLogContainer` | protocol | 0 | 0 | MTLFunctionLog.h |
| `MTLFunctionLogDebugLocation` | protocol | 4 | 0 | MTLFunctionLog.h |
| `MTLFunctionLog` | protocol | 4 | 0 | MTLFunctionLog.h |
| `MTLFunctionStitchingAttribute` | protocol | 0 | 0 | MTLFunctionStitching.h |
| `MTLFunctionStitchingAttributeAlwaysInline` | interface | 0 | 0 | MTLFunctionStitching.h |
| `MTLFunctionStitchingNode` | protocol | 0 | 0 | MTLFunctionStitching.h |
| `MTLFunctionStitchingInputNode` | interface | 2 | 0 | MTLFunctionStitching.h |
| `MTLFunctionStitchingFunctionNode` | interface | 4 | 0 | MTLFunctionStitching.h |
| `MTLFunctionStitchingGraph` | interface | 5 | 0 | MTLFunctionStitching.h |
| `MTLStitchedLibraryDescriptor` | interface | 4 | 0 | MTLFunctionStitching.h |
| `MTLHeapDescriptor` | interface | 8 | 0 | MTLHeap.h |
| `MTLHeap` | protocol | 20 | 9 | MTLHeap.h |
| `MTLIOCommandBuffer` | protocol | 17 | 0 | MTLIOCommandBuffer.h |
| `MTLIOCommandQueue` | protocol | 4 | 0 | MTLIOCommandQueue.h |
| `MTLIOScratchBuffer` | protocol | 1 | 0 | MTLIOCommandQueue.h |
| `MTLIOScratchBufferAllocator` | protocol | 1 | 0 | MTLIOCommandQueue.h |
| `MTLIOCommandQueueDescriptor` | interface | 5 | 0 | MTLIOCommandQueue.h |
| `MTLIOFileHandle` | protocol | 1 | 0 | MTLIOCommandQueue.h |
| `MTLIndirectCommandBufferDescriptor` | interface | 19 | 6 | MTLIndirectCommandBuffer.h |
| `MTLIndirectCommandBuffer` | protocol | 5 | 4 | MTLIndirectCommandBuffer.h |
| `MTLIndirectRenderCommand` | protocol | 22 | 6 | MTLIndirectCommandEncoder.h |
| `MTLIndirectComputeCommand` | protocol | 11 | 8 | MTLIndirectCommandEncoder.h |
| `MTLIntersectionFunctionTableDescriptor` | interface | 2 | 0 | MTLIntersectionFunctionTable.h |
| `MTLIntersectionFunctionTable` | protocol | 11 | 0 | MTLIntersectionFunctionTable.h |
| `MTLVertexAttribute` | interface | 6 | 0 | MTLLibrary.h |
| `MTLAttribute` | interface | 6 | 0 | MTLLibrary.h |
| `MTLFunctionConstant` | interface | 4 | 0 | MTLLibrary.h |
| `MTLFunction` | protocol | 12 | 2 | MTLLibrary.h |
| `MTLCompileOptions` | interface | 15 | 0 | MTLLibrary.h |
| `MTLFunctionReflection` | interface | 2 | 0 | MTLLibrary.h |
| `MTLLibrary` | protocol | 13 | 2 | MTLLibrary.h |
| `MTLLinkedFunctions` | interface | 5 | 0 | MTLLinkedFunctions.h |
| `MTLLogState` | protocol | 1 | 0 | MTLLogState.h |
| `MTLLogStateDescriptor` | interface | 2 | 0 | MTLLogState.h |
| `MTLParallelRenderCommandEncoder` | protocol | 7 | 0 | MTLParallelRenderCommandEncoder.h |
| `MTLPipelineBufferDescriptor` | interface | 1 | 0 | MTLPipeline.h |
| `MTLPipelineBufferDescriptorArray` | interface | 2 | 0 | MTLPipeline.h |
| `MTLRasterizationRateSampleArray` | interface | 2 | 0 | MTLRasterizationRate.h |
| `MTLRasterizationRateLayerDescriptor` | interface | 9 | 0 | MTLRasterizationRate.h |
| `MTLRasterizationRateLayerArray` | interface | 2 | 0 | MTLRasterizationRate.h |
| `MTLRasterizationRateMapDescriptor` | interface | 9 | 0 | MTLRasterizationRate.h |
| `MTLRasterizationRateMap` | protocol | 10 | 0 | MTLRasterizationRate.h |
| `MTLRenderCommandEncoder` | protocol | 131 | 31 | MTLRenderCommandEncoder.h |
| `MTLRenderPassAttachmentDescriptor` | interface | 11 | 1 | MTLRenderPass.h |
| `MTLRenderPassColorAttachmentDescriptor` | interface | 1 | 0 | MTLRenderPass.h |
| `MTLRenderPassDepthAttachmentDescriptor` | interface | 2 | 0 | MTLRenderPass.h |
| `MTLRenderPassStencilAttachmentDescriptor` | interface | 2 | 0 | MTLRenderPass.h |
| `MTLRenderPassColorAttachmentDescriptorArray` | interface | 2 | 0 | MTLRenderPass.h |
| `MTLRenderPassSampleBufferAttachmentDescriptor` | interface | 5 | 0 | MTLRenderPass.h |
| `MTLRenderPassSampleBufferAttachmentDescriptorArray` | interface | 2 | 0 | MTLRenderPass.h |
| `MTLRenderPassDescriptor` | interface | 19 | 2 | MTLRenderPass.h |
| `MTLRenderPipelineColorAttachmentDescriptor` | interface | 9 | 8 | MTLRenderPipeline.h |
| `MTLLogicalToPhysicalColorAttachmentMap` | interface | 3 | 0 | MTLRenderPipeline.h |
| `MTLRenderPipelineReflection` | interface | 8 | 0 | MTLRenderPipeline.h |
| `MTLRenderPipelineDescriptor` | interface | 35 | 5 | MTLRenderPipeline.h |
| `MTLRenderPipelineFunctionsDescriptor` | interface | 3 | 0 | MTLRenderPipeline.h |
| `MTLRenderPipelineState` | protocol | 26 | 0 | MTLRenderPipeline.h |
| `MTLRenderPipelineColorAttachmentDescriptorArray` | interface | 2 | 0 | MTLRenderPipeline.h |
| `MTLTileRenderPipelineColorAttachmentDescriptor` | interface | 1 | 0 | MTLRenderPipeline.h |
| `MTLTileRenderPipelineColorAttachmentDescriptorArray` | interface | 2 | 0 | MTLRenderPipeline.h |
| `MTLTileRenderPipelineDescriptor` | interface | 15 | 0 | MTLRenderPipeline.h |
| `MTLMeshRenderPipelineDescriptor` | interface | 30 | 0 | MTLRenderPipeline.h |
| `MTLResidencySetDescriptor` | interface | 2 | 0 | MTLResidencySet.h |
| `MTLResidencySet` | protocol | 14 | 5 | MTLResidencySet.h |
| `MTLResource` | protocol | 13 | 4 | MTLResource.h |
| `MTLResourceStateCommandEncoder` | protocol | 5 | 0 | MTLResourceStateCommandEncoder.h |
| `MTLResourceStatePassSampleBufferAttachmentDescriptor` | interface | 3 | 0 | MTLResourceStatePass.h |
| `MTLResourceStatePassSampleBufferAttachmentDescriptorArray` | interface | 2 | 0 | MTLResourceStatePass.h |
| `MTLResourceStatePassDescriptor` | interface | 2 | 0 | MTLResourceStatePass.h |
| `MTLResourceViewPoolDescriptor` | interface | 2 | 0 | MTLResourceViewPool.h |
| `MTLResourceViewPool` | protocol | 5 | 0 | MTLResourceViewPool.h |
| `MTLSamplerDescriptor` | interface | 17 | 8 | MTLSampler.h |
| `MTLSamplerState` | protocol | 3 | 0 | MTLSampler.h |
| `MTLBufferLayoutDescriptor` | interface | 3 | 0 | MTLStageInputOutputDescriptor.h |
| `MTLBufferLayoutDescriptorArray` | interface | 2 | 0 | MTLStageInputOutputDescriptor.h |
| `MTLAttributeDescriptor` | interface | 3 | 0 | MTLStageInputOutputDescriptor.h |
| `MTLAttributeDescriptorArray` | interface | 2 | 0 | MTLStageInputOutputDescriptor.h |
| `MTLStageInputOutputDescriptor` | interface | 6 | 0 | MTLStageInputOutputDescriptor.h |
| `MTLTensorExtents` | interface | 3 | 0 | MTLTensor.h |
| `MTLTensorDescriptor` | interface | 8 | 0 | MTLTensor.h |
| `MTLTensor` | protocol | 9 | 0 | MTLTensor.h |
| `MTLSharedTextureHandle` | interface | 2 | 0 | MTLTexture.h |
| `MTLTextureDescriptor` | interface | 20 | 0 | MTLTexture.h |
| `MTLTextureViewDescriptor` | interface | 5 | 0 | MTLTexture.h |
| `MTLTexture` | protocol | 37 | 10 | MTLTexture.h |
| `MTLTextureViewPool` | protocol | 3 | 0 | MTLTextureViewPool.h |
| `MTLVertexBufferLayoutDescriptor` | interface | 3 | 3 | MTLVertexDescriptor.h |
| `MTLVertexBufferLayoutDescriptorArray` | interface | 2 | 0 | MTLVertexDescriptor.h |
| `MTLVertexAttributeDescriptor` | interface | 3 | 3 | MTLVertexDescriptor.h |
| `MTLVertexAttributeDescriptorArray` | interface | 2 | 0 | MTLVertexDescriptor.h |
| `MTLVertexDescriptor` | interface | 4 | 2 | MTLVertexDescriptor.h |
| `MTLVisibleFunctionTableDescriptor` | interface | 2 | 0 | MTLVisibleFunctionTable.h |
| `MTLVisibleFunctionTable` | protocol | 3 | 0 | MTLVisibleFunctionTable.h |
