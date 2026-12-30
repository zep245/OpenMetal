// Drawables of a CAMetalLayer that is in no window: one frame presented by a classic command buffer
// and one by a Metal 4 queue. It builds against Apple's Metal or OpenMetal without changes.
#import <Metal/Metal.h>
#if __has_include(<Metal/OpenMetalLayer.h>)
#import <Metal/OpenMetalLayer.h>
#else
#import <QuartzCore/CAMetalLayer.h>
#endif

static void show(id<MTLBuffer> picture) {
    const uint8_t *p = picture.contents;
    for (int i = 0; i < 8 * 8; i++) printf("%u %u %u %u\n", p[i * 4], p[i * 4 + 1], p[i * 4 + 2], p[i * 4 + 3]);
}

int main(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device || ![device respondsToSelector:@selector(newMTL4CommandQueue)]) {
            fprintf(stderr, "no Metal 4 device\n");
            return 2;
        }
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithURL:[NSURL fileURLWithPath:@"tests/data/samples/01_triangle.metallib"] error:&error];
        MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [library newFunctionWithName:@"vs"];
        pd.fragmentFunction = [library newFunctionWithName:@"fs"];
        pd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        id<MTLRenderPipelineState> draw = library ? [device newRenderPipelineStateWithDescriptor:pd error:&error] : nil;
        if (!draw) {
            fprintf(stderr, "cannot make the pipeline: %s\n", error.localizedDescription.UTF8String);
            return 1;
        }

        CAMetalLayer *layer = [CAMetalLayer layer];
        layer.device = device;
        layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
        layer.framebufferOnly = NO;
        layer.drawableSize = CGSizeMake(8, 8);
        id<MTLBuffer> picture = [device newBufferWithLength:8 * 8 * 4 options:MTLResourceStorageModeShared];

        // the classic queue
        @autoreleasepool {
            id<CAMetalDrawable> drawable = [layer nextDrawable];
            if (!drawable) {
                fprintf(stderr, "no drawable\n");
                return 2;
            }
            MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor new];
            pass.colorAttachments[0].texture = drawable.texture;
            pass.colorAttachments[0].loadAction = MTLLoadActionClear;
            pass.colorAttachments[0].storeAction = MTLStoreActionStore;
            pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 1, 1);

            id<MTLCommandBuffer> commands = [[device newCommandQueue] commandBuffer];
            id<MTLRenderCommandEncoder> render = [commands renderCommandEncoderWithDescriptor:pass];
            [render setRenderPipelineState:draw];
            [render drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [render endEncoding];
            id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
            [blit copyFromTexture:drawable.texture sourceSlice:0 sourceLevel:0 sourceOrigin:(MTLOrigin){0, 0, 0} sourceSize:MTLSizeMake(8, 8, 1) toBuffer:picture destinationOffset:0 destinationBytesPerRow:8 * 4 destinationBytesPerImage:8 * 8 * 4];
            [blit endEncoding];
            [commands presentDrawable:drawable];
            [commands commit];
            [commands waitUntilCompleted];
            show(picture);
        }

        // Metal 4
        @autoreleasepool {
            id<MTL4CommandQueue> queue = [device newMTL4CommandQueue];
            id<MTL4CommandAllocator> allocator = [device newCommandAllocator];
            id<MTL4CommandBuffer> commands = [device newCommandBuffer];
            id<CAMetalDrawable> drawable = [layer nextDrawable];
            if (!queue || !allocator || !commands || !drawable) {
                fprintf(stderr, "no Metal 4 device\n");
                return 2;
            }
            MTLResidencySetDescriptor *rd = [MTLResidencySetDescriptor new];
            id<MTLResidencySet> residency = [device newResidencySetWithDescriptor:rd error:&error];
            [residency addAllocation:drawable.texture];
            [residency addAllocation:picture];
            [residency commit];
            [queue addResidencySet:residency];

            MTL4RenderPassDescriptor *pass = [MTL4RenderPassDescriptor new];
            pass.colorAttachments[0].texture = drawable.texture;
            pass.colorAttachments[0].loadAction = MTLLoadActionClear;
            pass.colorAttachments[0].storeAction = MTLStoreActionStore;
            pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 1, 0, 1);

            [commands beginCommandBufferWithAllocator:allocator];
            id<MTL4RenderCommandEncoder> render = [commands renderCommandEncoderWithDescriptor:pass];
            [render setRenderPipelineState:draw];
            [render drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [render endEncoding];
            id<MTL4ComputeCommandEncoder> copy = [commands computeCommandEncoder];
            [copy barrierAfterQueueStages:MTLStageFragment beforeStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice];
            [copy copyFromTexture:drawable.texture sourceSlice:0 sourceLevel:0 sourceOrigin:(MTLOrigin){0, 0, 0} sourceSize:MTLSizeMake(8, 8, 1) toBuffer:picture destinationOffset:0 destinationBytesPerRow:8 * 4 destinationBytesPerImage:8 * 8 * 4];
            [copy endEncoding];
            [commands endCommandBuffer];

            id<MTLSharedEvent> done = [device newSharedEvent];
            id<MTL4CommandBuffer> list[] = {commands};
            [queue waitForDrawable:drawable];
            [queue commit:list count:1];
            [queue signalDrawable:drawable];
            [drawable present];
            [queue signalEvent:done value:1];
            if (![done waitUntilSignaledValue:1 timeoutMS:10000]) return 1;
            show(picture);
        }
    }
    return 0;
}
