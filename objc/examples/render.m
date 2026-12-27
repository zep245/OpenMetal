// Draws a triangle, then a textured quad through a sampler, and prints the pixels.
// It builds against Apple's Metal or OpenMetal without changes.
#import <Metal/Metal.h>

static id<MTLDevice> device;

static id<MTLRenderPipelineState> pipeline(NSString *path, NSString *vertex, NSString *fragment) {
    NSError *error = nil;
    id<MTLLibrary> library = [device newLibraryWithURL:[NSURL fileURLWithPath:path] error:&error];
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [library newFunctionWithName:vertex];
    d.fragmentFunction = [library newFunctionWithName:fragment];
    d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    id<MTLRenderPipelineState> state = library ? [device newRenderPipelineStateWithDescriptor:d error:&error] : nil;
    if (!state) {
        fprintf(stderr, "%s: %s\n", vertex.UTF8String, error.localizedDescription.UTF8String);
        exit(1);
    }
    return state;
}

static id<MTLTexture> texture(NSUInteger size, MTLTextureUsage usage) {
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:size height:size mipmapped:NO];
    d.usage = usage;
    return [device newTextureWithDescriptor:d];
}

static MTLRenderPassDescriptor *pass(id<MTLTexture> target) {
    MTLRenderPassDescriptor *p = [MTLRenderPassDescriptor renderPassDescriptor];
    p.colorAttachments[0].texture = target;
    p.colorAttachments[0].loadAction = MTLLoadActionClear;
    p.colorAttachments[0].storeAction = MTLStoreActionStore;
    p.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 1, 1);
    return p;
}

static void print(const char *name, id<MTLTexture> target) {
    NSUInteger n = target.width;
    uint8_t pixels[8 * 8 * 4];
    [target getBytes:pixels bytesPerRow:n * 4 fromRegion:MTLRegionMake2D(0, 0, n, n) mipmapLevel:0];
    for (NSUInteger i = 0; i < n * n; i++)
        printf("%s %u %u %u %u\n", name, pixels[i * 4], pixels[i * 4 + 1], pixels[i * 4 + 2], pixels[i * 4 + 3]);
}

int main(void) {
    @autoreleasepool {
        device = MTLCreateSystemDefaultDevice();
        if (!device) {
            fprintf(stderr, "no Metal device\n");
            return 2;
        }
        id<MTLTexture> triangle = texture(8, MTLTextureUsageRenderTarget);
        id<MTLTexture> quad = texture(2, MTLTextureUsageRenderTarget);
        id<MTLTexture> source = texture(2, MTLTextureUsageShaderRead);
        const uint8_t texels[16] = {10, 0, 0, 255, 20, 0, 0, 255, 30, 0, 0, 255, 40, 0, 0, 255};
        [source replaceRegion:MTLRegionMake2D(0, 0, 2, 2) mipmapLevel:0 withBytes:texels bytesPerRow:8];
        id<MTLSamplerState> sampler = [device newSamplerStateWithDescriptor:[MTLSamplerDescriptor new]];

        id<MTLCommandBuffer> commands = [[device newCommandQueue] commandBuffer];
        id<MTLRenderCommandEncoder> draw = [commands renderCommandEncoderWithDescriptor:pass(triangle)];
        [draw setRenderPipelineState:pipeline(@"tests/data/samples/01_triangle.metallib", @"vs", @"fs")];
        [draw drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [draw endEncoding];

        draw = [commands renderCommandEncoderWithDescriptor:pass(quad)];
        [draw setRenderPipelineState:pipeline(@"tests/data/samples/24_textured_quad.metallib", @"vs_quad", @"fs_quad")];
        [draw setFragmentTexture:source atIndex:0];
        [draw setFragmentSamplerState:sampler atIndex:0];
        [draw drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
        [draw endEncoding];

        [commands commit];
        [commands waitUntilCompleted];
        if (commands.status != MTLCommandBufferStatusCompleted) return 1;
        print("triangle", triangle);
        print("quad", quad);
    }
    return 0;
}
