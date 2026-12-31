// Indirect command buffers: the program fills a compute and a render command, then runs them.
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
        MTLComputePipelineDescriptor *cd = [MTLComputePipelineDescriptor new];
        cd.computeFunction = [compute newFunctionWithName:@"k_add"];
        cd.supportIndirectCommandBuffers = YES;
        id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithDescriptor:cd options:MTLPipelineOptionNone reflection:nil error:&error];
        MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [triangle newFunctionWithName:@"vs"];
        pd.fragmentFunction = [triangle newFunctionWithName:@"fs"];
        pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        pd.supportIndirectCommandBuffers = YES;
        id<MTLRenderPipelineState> draw = [device newRenderPipelineStateWithDescriptor:pd error:&error];
        if (!pipeline || !draw) {
            fprintf(stderr, "cannot make a pipeline: %s\n", error.localizedDescription.UTF8String);
            return 1;
        }

        float values[4] = {1, 2, 3, 4};
        id<MTLBuffer> a = [device newBufferWithBytes:values length:sizeof values options:MTLResourceStorageModeShared];
        id<MTLBuffer> out = [device newBufferWithLength:sizeof values options:MTLResourceStorageModeShared];

        MTLIndirectCommandBufferDescriptor *id1 = [MTLIndirectCommandBufferDescriptor new];
        id1.commandTypes = MTLIndirectCommandTypeConcurrentDispatch;
        id1.maxKernelBufferBindCount = 3;
        id<MTLIndirectCommandBuffer> dispatches = [device newIndirectCommandBufferWithDescriptor:id1 maxCommandCount:1 options:0];
        MTLIndirectCommandBufferDescriptor *id2 = [MTLIndirectCommandBufferDescriptor new];
        id2.commandTypes = MTLIndirectCommandTypeDraw;
        id<MTLIndirectCommandBuffer> draws = [device newIndirectCommandBufferWithDescriptor:id2 maxCommandCount:1 options:0];
        if (!dispatches || !draws) {
            fprintf(stderr, "cannot make an indirect command buffer\n");
            return 1;
        }
        id<MTLIndirectComputeCommand> command = [dispatches indirectComputeCommandAtIndex:0];
        [command setComputePipelineState:pipeline];
        [command setKernelBuffer:a offset:0 atIndex:0];
        [command setKernelBuffer:a offset:0 atIndex:1];
        [command setKernelBuffer:out offset:0 atIndex:2];
        [command concurrentDispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        id<MTLIndirectRenderCommand> triangles = [draws indirectRenderCommandAtIndex:0];
        [triangles setRenderPipelineState:draw];
        [triangles drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:1 baseInstance:0];

        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:8 height:8 mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget;
        id<MTLTexture> target = [device newTextureWithDescriptor:td];
        MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = target;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 1, 1);

        id<MTLCommandBuffer> commands = [[device newCommandQueue] commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
        [encoder useResource:a usage:MTLResourceUsageRead];
        [encoder useResource:out usage:MTLResourceUsageWrite];
        [encoder executeCommandsInBuffer:dispatches withRange:NSMakeRange(0, 1)];
        [encoder endEncoding];
        id<MTLRenderCommandEncoder> render = [commands renderCommandEncoderWithDescriptor:pass];
        [render executeCommandsInBuffer:draws withRange:NSMakeRange(0, 1)];
        [render endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        if (commands.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "failed: %s\n", commands.error.localizedDescription.UTF8String);
            return 1;
        }

        const float *sums = out.contents;
        printf("sums %g %g %g %g\n", sums[0], sums[1], sums[2], sums[3]);
        uint8_t pixels[8 * 8 * 4];
        [target getBytes:pixels bytesPerRow:8 * 4 fromRegion:MTLRegionMake2D(0, 0, 8, 8) mipmapLevel:0];
        for (int i = 0; i < 8 * 8; i++) printf("%u %u %u %u\n", pixels[i * 4], pixels[i * 4 + 1], pixels[i * 4 + 2], pixels[i * 4 + 3]);
    }
    return 0;
}
