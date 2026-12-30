// Metal 4: a render pipeline from the compiler, draws with a base vertex and a base instance, a fence
// between encoders, and copies between textures.
// It builds against Apple's Metal or OpenMetal without changes.
#import <Metal/Metal.h>

int main(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device || ![device respondsToSelector:@selector(newMTL4CommandQueue)]) {
            fprintf(stderr, "no Metal 4 device\n");
            return 2;
        }
        id<MTL4CommandQueue> queue = [device newMTL4CommandQueue];
        id<MTL4CommandAllocator> allocator = [device newCommandAllocator];
        id<MTL4CommandBuffer> commands = [device newCommandBuffer];
        if (!queue || !allocator || !commands) {
            fprintf(stderr, "no Metal 4 device\n");
            return 2;
        }

        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithURL:[NSURL fileURLWithPath:@"tests/data/samples/01_triangle.metallib"] error:&error];
        id<MTL4Compiler> compiler = [device newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&error];
        MTL4LibraryFunctionDescriptor *vs = [MTL4LibraryFunctionDescriptor new], *fs = [MTL4LibraryFunctionDescriptor new];
        vs.library = library;
        vs.name = @"vs";
        fs.library = library;
        fs.name = @"fs";
        MTL4RenderPipelineDescriptor *pd = [MTL4RenderPipelineDescriptor new];
        pd.vertexFunctionDescriptor = vs;
        pd.fragmentFunctionDescriptor = fs;
        pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        id<MTLRenderPipelineState> draw = library ? [compiler newRenderPipelineStateWithDescriptor:pd compilerTaskOptions:nil error:&error] : nil;
        if (!draw) {
            fprintf(stderr, "cannot make the pipeline: %s\n", error.localizedDescription.UTF8String);
            return 1;
        }

        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:8 height:8 mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget;
        id<MTLTexture> target = [device newTextureWithDescriptor:td];

        id<MTLTexture> second = [device newTextureWithDescriptor:td];
        uint32_t order[3] = {5, 6, 7};
        id<MTLBuffer> indices = [device newBufferWithBytes:order length:sizeof order options:MTLResourceStorageModeShared];
        id<MTLBuffer> count = [device newBufferWithLength:8 options:MTLResourceStorageModeShared];
        id<MTLBuffer> picture = [device newBufferWithLength:8 * 8 * 4 options:MTLResourceStorageModeShared];

        MTLResidencySetDescriptor *rd = [MTLResidencySetDescriptor new];
        id<MTLResidencySet> residency = [device newResidencySetWithDescriptor:rd error:&error];
        for (id<MTLBuffer> buffer in @[ indices, count, picture ]) [residency addAllocation:buffer];
        [residency addAllocation:target];
        [residency addAllocation:second];
        [residency commit];
        [queue addResidencySet:residency];
        id<MTLFence> fence = [device newFence];

        MTL4RenderPassDescriptor *pass = [MTL4RenderPassDescriptor new];
        pass.colorAttachments[0].texture = target;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 1, 1);
        pass.visibilityResultBuffer = count;

        [commands beginCommandBufferWithAllocator:allocator];
        id<MTL4RenderCommandEncoder> render = [commands renderCommandEncoderWithDescriptor:pass];
        [render setRenderPipelineState:draw];
        [render setVisibilityResultMode:MTLVisibilityResultModeCounting offset:0];
        [render drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:3 indexType:MTLIndexTypeUInt32 indexBuffer:indices.gpuAddress indexBufferLength:sizeof order instanceCount:1 baseVertex:-5 baseInstance:2];
        [render drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:1 baseInstance:3];
        [render updateFence:fence afterEncoderStages:MTLStageFragment];
        [render endEncoding];

        id<MTL4ComputeCommandEncoder> copy = [commands computeCommandEncoder];
        [copy waitForFence:fence beforeEncoderStages:MTLStageBlit];
        [copy copyFromTexture:target sourceSlice:0 sourceLevel:0 toTexture:second destinationSlice:0 destinationLevel:0 sliceCount:1 levelCount:1];
        [copy barrierAfterEncoderStages:MTLStageBlit beforeEncoderStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice];
        [copy copyFromTexture:target sourceSlice:0 sourceLevel:0 sourceOrigin:(MTLOrigin){2, 4, 0} sourceSize:MTLSizeMake(4, 4, 1) toTexture:second destinationSlice:0 destinationLevel:0 destinationOrigin:(MTLOrigin){0, 0, 0}];
        [copy barrierAfterEncoderStages:MTLStageBlit beforeEncoderStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice];
        [copy copyFromTexture:second sourceSlice:0 sourceLevel:0 sourceOrigin:(MTLOrigin){0, 0, 0} sourceSize:MTLSizeMake(8, 8, 1) toBuffer:picture destinationOffset:0 destinationBytesPerRow:8 * 4 destinationBytesPerImage:8 * 8 * 4];
        [copy endEncoding];
        [commands endCommandBuffer];

        id<MTLSharedEvent> done = [device newSharedEvent];
        id<MTL4CommandBuffer> list[] = {commands};
        [queue commit:list count:1];
        [queue signalEvent:done value:1];
        if (![done waitUntilSignaledValue:1 timeoutMS:10000]) return 1;

        printf("samples %llu\n", *(const unsigned long long *)count.contents);
        const uint8_t *p = picture.contents;
        for (int i = 0; i < 8 * 8; i++) printf("%u %u %u %u\n", p[i * 4], p[i * 4 + 1], p[i * 4 + 2], p[i * 4 + 3]);
    }
    return 0;
}
