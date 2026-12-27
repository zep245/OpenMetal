// An ordinary Metal program. It builds against Apple's Metal or OpenMetal without changes.
#import <Metal/Metal.h>

int main(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            fprintf(stderr, "no Metal device\n");
            return 2;
        }
        fprintf(stderr, "device: %s\n", device.name.UTF8String);

        NSError *error = nil;
        NSURL *url = [NSURL fileURLWithPath:@"tests/data/samples/07_compute.metallib"];
        id<MTLLibrary> library = [device newLibraryWithURL:url error:&error];
        id<MTLFunction> function = [library newFunctionWithName:@"k_add"];
        id<MTLComputePipelineState> pipeline = function ? [device newComputePipelineStateWithFunction:function error:&error] : nil;
        if (!pipeline) {
            fprintf(stderr, "cannot make the pipeline: %s\n", error.localizedDescription.UTF8String);
            return 1;
        }

        enum { N = 8 };
        float a[N], b[N];
        for (int i = 0; i < N; i++) {
            a[i] = i;
            b[i] = 100 + i;
        }
        id<MTLBuffer> bufA = [device newBufferWithBytes:a length:sizeof a options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufB = [device newBufferWithBytes:b length:sizeof b options:MTLResourceStorageModeShared];
        id<MTLBuffer> out = [device newBufferWithLength:sizeof a options:MTLResourceStorageModeShared];

        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLCommandBuffer> commands = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:bufA offset:0 atIndex:0];
        [encoder setBuffer:bufB offset:0 atIndex:1];
        [encoder setBuffer:out offset:0 atIndex:2];
        [encoder dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(4, 1, 1)];
        [encoder endEncoding];
        [commands commit];
        [commands waitUntilCompleted];

        if (commands.status != MTLCommandBufferStatusCompleted) return 1;
        const float *result = out.contents;
        for (int i = 0; i < N; i++) printf("%g\n", result[i]);
    }
    return 0;
}
