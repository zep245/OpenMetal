// Mipmaps, texture blits, multisampling with resolve and occlusion queries.
// It builds against Apple's Metal or OpenMetal without changes.
#import <Metal/Metal.h>

static id<MTLDevice> device;

static id<MTLFunction> function(NSString *name) {
    NSError *error = nil;
    NSURL *url = [NSURL fileURLWithPath:@"tests/data/samples/02_stage_in.metallib"];
    id<MTLFunction> f = [[device newLibraryWithURL:url error:&error] newFunctionWithName:name];
    if (!f) exit(1);
    return f;
}

static void print(const char *name, const uint8_t *bytes, int count) {
    for (int i = 0; i < count; i++) printf("%s %d: %u\n", name, i, bytes[i]);
}

int main(void) {
    @autoreleasepool {
        device = MTLCreateSystemDefaultDevice();
        if (!device) {
            fprintf(stderr, "no Metal device\n");
            return 2;
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];

        // a 4x4 texture filled from a buffer, its mipmaps, and copies of it
        uint8_t texels[64];
        for (int i = 0; i < 64; i++) texels[i] = (uint8_t)((i / 4) * 4 + (i % 4) * 16);
        id<MTLBuffer> source = [device newBufferWithBytes:texels length:sizeof texels options:MTLResourceStorageModeShared];
        id<MTLBuffer> back = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:4 height:4 mipmapped:YES];
        id<MTLTexture> mips = [device newTextureWithDescriptor:td];
        id<MTLTexture> copy = [device newTextureWithDescriptor:td];
        printf("levels %lu\n", (unsigned long)mips.mipmapLevelCount);
        id<MTLCommandBuffer> commands = [queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
        [blit copyFromBuffer:source sourceOffset:0 sourceBytesPerRow:16 sourceBytesPerImage:64
                  sourceSize:MTLSizeMake(4, 4, 1) toTexture:mips destinationSlice:0 destinationLevel:0 destinationOrigin:(MTLOrigin){0, 0, 0}];
        [blit generateMipmapsForTexture:mips];
        [blit copyFromTexture:mips toTexture:copy];
        [blit copyFromTexture:mips sourceSlice:0 sourceLevel:1 sourceOrigin:(MTLOrigin){0, 0, 0} sourceSize:MTLSizeMake(2, 2, 1)
                     toBuffer:back destinationOffset:0 destinationBytesPerRow:8 destinationBytesPerImage:16];
        [blit endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        if (commands.status != MTLCommandBufferStatusCompleted) return 1;
        uint8_t level[16];
        [copy getBytes:level bytesPerRow:8 fromRegion:MTLRegionMake2D(0, 0, 2, 2) mipmapLevel:1];
        print("level1", level, 16);
        [copy getBytes:level bytesPerRow:4 fromRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:2];
        print("level2", level, 4);
        print("buffer", back.contents, 16);

        // a triangle with 4 samples per pixel, resolved, with the samples that pass counted
        const float positions[9] = {-0.91f, -0.83f, 0, 0.87f, -0.71f, 0, 0.07f, 0.89f, 0};
        const float color[4] = {200.0f / 255, 100.0f / 255, 0, 1};
        MTLVertexDescriptor *v = [MTLVertexDescriptor vertexDescriptor];
        v.attributes[0].format = MTLVertexFormatFloat3;
        v.attributes[1].format = MTLVertexFormatFloat4;
        v.attributes[1].bufferIndex = 1;
        v.layouts[0].stride = 12;
        v.layouts[1].stride = 16;
        v.layouts[1].stepFunction = MTLVertexStepFunctionPerInstance;
        MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = function(@"vs_main");
        pd.fragmentFunction = function(@"fs_main");
        pd.vertexDescriptor = v;
        pd.rasterSampleCount = 4;
        pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        NSError *error = nil;
        id<MTLRenderPipelineState> pipeline = [device newRenderPipelineStateWithDescriptor:pd error:&error];
        if (!pipeline) {
            fprintf(stderr, "pipeline: %s\n", error.localizedDescription.UTF8String);
            return 1;
        }

        MTLTextureDescriptor *md = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:8 height:8 mipmapped:NO];
        md.usage = MTLTextureUsageRenderTarget;
        id<MTLTexture> resolved = [device newTextureWithDescriptor:md];
        md.textureType = MTLTextureType2DMultisample;
        md.sampleCount = 4;
        md.storageMode = MTLStorageModePrivate;
        id<MTLTexture> samples = [device newTextureWithDescriptor:md];
        id<MTLBuffer> visibility = [device newBufferWithLength:8 options:MTLResourceStorageModeShared];

        MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = samples;
        pass.colorAttachments[0].resolveTexture = resolved;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
        pass.visibilityResultBuffer = visibility;

        commands = [queue commandBuffer];
        id<MTLRenderCommandEncoder> draw = [commands renderCommandEncoderWithDescriptor:pass];
        [draw setRenderPipelineState:pipeline];
        [draw setVertexBytes:positions length:sizeof positions atIndex:0];
        [draw setVertexBytes:color length:sizeof color atIndex:1];
        [draw setVisibilityResultMode:MTLVisibilityResultModeCounting offset:0];
        [draw drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [draw endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        if (commands.status != MTLCommandBufferStatusCompleted) return 1;
        uint8_t pixels[8 * 8 * 4];
        [resolved getBytes:pixels bytesPerRow:32 fromRegion:MTLRegionMake2D(0, 0, 8, 8) mipmapLevel:0];
        print("resolved", pixels, sizeof pixels);
        printf("samples passed %llu\n", *(const unsigned long long *)visibility.contents);
    }
    return 0;
}
