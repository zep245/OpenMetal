// More of the classic API: an indirect dispatch, draws with a base vertex and a base instance, copies
// between textures, library queries and command buffer times.
// It builds against Apple's Metal or OpenMetal without changes.
#import <Metal/Metal.h>

int main(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            fprintf(stderr, "no Metal device\n");
            return 2;
        }
        NSError *error = nil;
        id<MTLLibrary> compute = [device newLibraryWithURL:[NSURL fileURLWithPath:@"tests/data/samples/07_compute.metallib"] error:&error];
        id<MTLLibrary> triangle = [device newLibraryWithURL:[NSURL fileURLWithPath:@"tests/data/samples/01_triangle.metallib"] error:&error];
        if (!compute || !triangle) {
            fprintf(stderr, "cannot load: %s\n", error.localizedDescription.UTF8String);
            return 1;
        }
        for (NSString *name in [compute.functionNames sortedArrayUsingSelector:@selector(compare:)]) printf("function %s\n", name.UTF8String);
        id<MTLFunction> add = [compute newFunctionWithName:@"k_add"];
        printf("k_add type %lu\n", (unsigned long)add.functionType);
        printf("4 samples %d\n", [device supportsTextureSampleCount:4]);

        id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:add error:&error];
        MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [triangle newFunctionWithName:@"vs"];
        pd.fragmentFunction = [triangle newFunctionWithName:@"fs"];
        pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        id<MTLRenderPipelineState> draw = [device newRenderPipelineStateWithDescriptor:pd error:&error];
        if (!pipeline || !draw) {
            fprintf(stderr, "cannot make a pipeline: %s\n", error.localizedDescription.UTF8String);
            return 1;
        }

        float values[4] = {1, 2, 3, 4};
        uint32_t counts[3] = {4, 1, 1};
        uint32_t order[3] = {5, 6, 7};
        id<MTLBuffer> a = [device newBufferWithBytes:values length:sizeof values options:MTLResourceStorageModeShared];
        id<MTLBuffer> out = [device newBufferWithLength:sizeof values options:MTLResourceStorageModeShared];
        id<MTLBuffer> arguments = [device newBufferWithBytes:counts length:sizeof counts options:MTLResourceStorageModeShared];
        id<MTLBuffer> indices = [device newBufferWithBytes:order length:sizeof order options:MTLResourceStorageModeShared];

        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:8 height:8 mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget;
        id<MTLTexture> target = [device newTextureWithDescriptor:td];
        id<MTLTexture> copy = [device newTextureWithDescriptor:td];
        MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = target;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 1, 1);

        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLCommandBuffer> commands = [queue commandBuffer];
        __block int scheduled = 0;
        [commands addScheduledHandler:^(id<MTLCommandBuffer> buffer) { scheduled = 1; }];

        [commands pushDebugGroup:@"work"];
        id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:a offset:0 atIndex:0];
        [encoder setBuffer:a offset:0 atIndex:1];
        [encoder setBuffer:out offset:0 atIndex:2];
        [encoder dispatchThreadgroupsWithIndirectBuffer:arguments indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [encoder endEncoding];

        id<MTLRenderCommandEncoder> render = [commands renderCommandEncoderWithDescriptor:pass];
        [render setRenderPipelineState:draw];
        [render drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:3 indexType:MTLIndexTypeUInt32 indexBuffer:indices indexBufferOffset:0 instanceCount:1 baseVertex:-5 baseInstance:1];
        [render drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:1 baseInstance:2];
        [render endEncoding];

        id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
        [blit copyFromTexture:target sourceSlice:0 sourceLevel:0 toTexture:copy destinationSlice:0 destinationLevel:0 sliceCount:1 levelCount:1];
        [blit copyFromTexture:target sourceSlice:0 sourceLevel:0 sourceOrigin:(MTLOrigin){2, 4, 0} sourceSize:MTLSizeMake(4, 4, 1) toTexture:copy destinationSlice:0 destinationLevel:0 destinationOrigin:(MTLOrigin){0, 0, 0}];
        [blit synchronizeResource:copy];
        [blit endEncoding];
        [commands popDebugGroup];
        [commands commit];
        [commands waitUntilCompleted];
        if (commands.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "failed: %s\n", commands.error.localizedDescription.UTF8String);
            return 1;
        }

        const float *sums = out.contents;
        printf("sums %g %g %g %g\n", sums[0], sums[1], sums[2], sums[3]);
        printf("scheduled %d, times in order %d\n", scheduled, commands.GPUEndTime >= commands.GPUStartTime);
        uint8_t pixels[8 * 8 * 4];
        [copy getBytes:pixels bytesPerRow:8 * 4 fromRegion:MTLRegionMake2D(0, 0, 8, 8) mipmapLevel:0];
        for (int i = 0; i < 8 * 8; i++) printf("%u %u %u %u\n", pixels[i * 4], pixels[i * 4 + 1], pixels[i * 4 + 2], pixels[i * 4 + 3]);
    }
    return 0;
}
