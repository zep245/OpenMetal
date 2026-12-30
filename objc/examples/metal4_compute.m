// Metal 4 compute: argument tables, a residency set, barriers, an indirect dispatch and an event.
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
        NSURL *url = [NSURL fileURLWithPath:@"tests/data/samples/07_compute.metallib"];
        id<MTLLibrary> library = [device newLibraryWithURL:url error:&error];
        id<MTLFunction> function = [library newFunctionWithName:@"k_add"];
        id<MTLComputePipelineState> pipeline = function ? [device newComputePipelineStateWithFunction:function error:&error] : nil;
        if (!pipeline) {
            fprintf(stderr, "cannot make the pipeline: %s\n", error.localizedDescription.UTF8String);
            return 1;
        }

        enum { N = 8 };
        float values[N];
        for (int i = 0; i < N; i++) values[i] = i + 1;
        uint32_t groups[3] = {2, 1, 1};
        id<MTLBuffer> a = [device newBufferWithBytes:values length:sizeof values options:MTLResourceStorageModeShared];
        id<MTLBuffer> sum = [device newBufferWithLength:sizeof values options:MTLResourceStorageModeShared];
        id<MTLBuffer> copy = [device newBufferWithLength:sizeof values options:MTLResourceStorageModeShared];
        id<MTLBuffer> arguments = [device newBufferWithBytes:groups length:sizeof groups options:MTLResourceStorageModeShared];

        MTLResidencySetDescriptor *rd = [MTLResidencySetDescriptor new];
        id<MTLResidencySet> residency = [device newResidencySetWithDescriptor:rd error:&error];
        for (id<MTLBuffer> buffer in @[ a, sum, copy, arguments ]) [residency addAllocation:buffer];
        [residency commit];
        [queue addResidencySet:residency];

        MTL4ArgumentTableDescriptor *td = [MTL4ArgumentTableDescriptor new];
        td.maxBufferBindCount = 3;
        id<MTL4ArgumentTable> table = [device newArgumentTableWithDescriptor:td error:&error];
        if (!table) return 1;
        [table setAddress:a.gpuAddress atIndex:0];
        [table setAddress:a.gpuAddress atIndex:1];
        [table setAddress:sum.gpuAddress atIndex:2];

        [commands beginCommandBufferWithAllocator:allocator];
        id<MTL4ComputeCommandEncoder> encoder = [commands computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setArgumentTable:table];
        [encoder dispatchThreadgroupsWithIndirectBuffer:arguments.gpuAddress threadsPerThreadgroup:MTLSizeMake(4, 1, 1)];
        [encoder barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice];
        [encoder copyFromBuffer:sum sourceOffset:0 toBuffer:copy destinationOffset:0 size:sizeof values];
        [encoder fillBuffer:sum range:NSMakeRange(0, 0 + 4) value:0];
        [encoder endEncoding];
        [commands endCommandBuffer];

        id<MTLSharedEvent> done = [device newSharedEvent];
        id<MTL4CommandBuffer> list[] = {commands};
        [queue commit:list count:1];
        [queue signalEvent:done value:1];
        if (![done waitUntilSignaledValue:1 timeoutMS:10000]) return 1;

        const float *copied = copy.contents, *left = sum.contents;
        for (int i = 0; i < N; i++) printf("copy %g, sum %g\n", copied[i], left[i]);
    }
    return 0;
}
