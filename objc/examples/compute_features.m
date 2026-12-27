// Textures, threadgroup memory, blit fill and copy, and loading a library from data.
// It builds against Apple's Metal or OpenMetal without changes.
#import <Metal/Metal.h>

static id<MTLDevice> device;

static id<MTLLibrary> library(const char *path) {
    NSData *bytes = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:path]];
    dispatch_data_t data = dispatch_data_create(bytes.bytes, bytes.length, nil, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    NSError *error = nil;
    id<MTLLibrary> lib = [device newLibraryWithData:data error:&error];
    if (!lib) {
        fprintf(stderr, "%s: %s\n", path, error.localizedDescription.UTF8String);
        exit(1);
    }
    return lib;
}

static id<MTLComputePipelineState> pipeline(const char *path, NSString *name) {
    NSError *error = nil;
    id<MTLFunction> function = [library(path) newFunctionWithName:name];
    id<MTLComputePipelineState> state = function ? [device newComputePipelineStateWithFunction:function error:&error] : nil;
    if (!state) {
        fprintf(stderr, "%s: %s\n", name.UTF8String, error.localizedDescription.UTF8String);
        exit(1);
    }
    return state;
}

static void finish(id<MTLCommandBuffer> commands) {
    [commands commit];
    [commands waitUntilCompleted];
    if (commands.status != MTLCommandBufferStatusCompleted) exit(1);
}

int main(void) {
    @autoreleasepool {
        device = MTLCreateSystemDefaultDevice();
        if (!device) {
            fprintf(stderr, "no Metal device\n");
            return 2;
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];

        // textures: a kernel swaps red and blue and halves every channel
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:2 height:1 mipmapped:NO];
        id<MTLTexture> source = [device newTextureWithDescriptor:d];
        d.usage = MTLTextureUsageShaderWrite;
        id<MTLTexture> target = [device newTextureWithDescriptor:d];
        const uint8_t pixels[8] = {200, 100, 40, 254, 0, 2, 254, 0};
        [source replaceRegion:MTLRegionMake2D(0, 0, 2, 1) mipmapLevel:0 withBytes:pixels bytesPerRow:8];
        id<MTLCommandBuffer> commands = [queue commandBuffer];
        id<MTLComputeCommandEncoder> compute = [commands computeCommandEncoder];
        [compute setComputePipelineState:pipeline("tests/data/samples/20_texture_read_write.metallib", @"k_texture_copy")];
        [compute setTexture:source atIndex:0];
        [compute setTexture:target atIndex:1];
        [compute dispatchThreads:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(2, 1, 1)];
        [compute endEncoding];
        finish(commands);
        uint8_t result[8];
        [target getBytes:result bytesPerRow:8 fromRegion:MTLRegionMake2D(0, 0, 2, 1) mipmapLevel:0];
        for (int i = 0; i < 8; i++) printf("texture %u\n", result[i]);

        // threadgroup memory: add up 1...64
        float values[64];
        for (int i = 0; i < 64; i++) values[i] = i + 1;
        id<MTLBuffer> in = [device newBufferWithBytes:values length:sizeof values options:MTLResourceStorageModeShared];
        id<MTLBuffer> out = [device newBufferWithLength:sizeof(float) options:MTLResourceStorageModeShared];
        commands = [queue commandBuffer];
        compute = [commands computeCommandEncoder];
        [compute setComputePipelineState:pipeline("tests/data/samples/12_threadgroup_reduce.metallib", @"k_reduce")];
        [compute setBuffer:in offset:0 atIndex:0];
        [compute setBuffer:out offset:0 atIndex:1];
        [compute setThreadgroupMemoryLength:sizeof values atIndex:0];
        [compute dispatchThreads:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [compute endEncoding];
        finish(commands);
        printf("sum %g\n", *(const float *)out.contents);

        // blit: fill, then copy part of it
        id<MTLBuffer> filled = [device newBufferWithLength:8 options:MTLResourceStorageModeShared];
        id<MTLBuffer> copied = [device newBufferWithLength:8 options:MTLResourceStorageModeShared];
        commands = [queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
        [blit fillBuffer:filled range:NSMakeRange(0, 8) value:7];
        [blit copyFromBuffer:filled sourceOffset:0 toBuffer:copied destinationOffset:4 size:4];
        [blit endEncoding];
        finish(commands);
        for (int i = 0; i < 8; i++) printf("blit %u\n", ((const uint8_t *)copied.contents)[i]);
    }
    return 0;
}
