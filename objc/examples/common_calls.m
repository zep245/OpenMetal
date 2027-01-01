// Calls that most programs make: labels, several resources bound at once, moving a buffer offset,
// memory the program owns, completion handlers and device queries.
// It builds against Apple's Metal or OpenMetal without changes.
#import <Metal/Metal.h>
#include <stdlib.h>

int main(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            fprintf(stderr, "no Metal device\n");
            return 2;
        }
        printf("devices %d, Common1 %d\n", MTLCopyAllDevices().count > 0, [device supportsFamily:MTLGPUFamilyCommon1]);

        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithFile:@"tests/data/samples/07_compute.metallib" error:&error];
        if (!library) {
            fprintf(stderr, "cannot load: %s\n", error.localizedDescription.UTF8String);
            return 1;
        }
        library.label = @"compute library";
        id<MTLFunction> add = [library newFunctionWithName:@"k_add"];
        add.label = @"adder";
        printf("%s, %s\n", library.label.UTF8String, add.label.UTF8String);

        __block id<MTLComputePipelineState> pipeline = nil;
        dispatch_semaphore_t ready = dispatch_semaphore_create(0);
        [device newComputePipelineStateWithFunction:add completionHandler:^(id<MTLComputePipelineState> state, NSError *failure) {
            pipeline = state;
            dispatch_semaphore_signal(ready);
        }];
        dispatch_semaphore_wait(ready, DISPATCH_TIME_FOREVER);

        MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
        sd.label = @"sampler";
        sd.compareFunction = MTLCompareFunctionLess;
        sd.lodMaxClamp = 4;
        printf("sampler %d\n", [device newSamplerStateWithDescriptor:sd] != nil);

        void *memory = NULL;
        if (posix_memalign(&memory, 16384, 16384)) return 1;
        memset(memory, 0, 16384);
        id<MTLBuffer> out = [device newBufferWithBytesNoCopy:memory length:16384 options:MTLResourceStorageModeShared deallocator:nil];
        float values[8] = {1, 2, 3, 4, 5, 6, 7, 8};
        id<MTLBuffer> numbers = [device newBufferWithBytes:values length:sizeof values options:MTLResourceStorageModeShared];

        id<MTLCommandQueue> queue = [device newCommandQueueWithMaxCommandBufferCount:8];
        id<MTLCommandBuffer> commands = [queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
        [encoder setComputePipelineState:pipeline];
        id<MTLBuffer> buffers[3] = {numbers, numbers, out};
        NSUInteger offsets[3] = {0, 0, 0};
        [encoder setBuffers:buffers offsets:offsets withRange:NSMakeRange(0, 3)];
        [encoder dispatchThreads:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [encoder setBufferOffset:16 atIndex:0];
        [encoder setBufferOffset:16 atIndex:1];
        [encoder setBufferOffset:16 atIndex:2];
        [encoder dispatchThreads:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [encoder endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        if (commands.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "failed: %s\n", commands.error.localizedDescription.UTF8String);
            return 1;
        }
        const float *sums = memory;
        for (int i = 0; i < 8; i++) printf("%g ", sums[i]);
        printf("\n");
    }
    return 0;
}
