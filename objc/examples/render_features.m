// Vertex descriptors, indexed and instanced draws, setVertexBytes, the depth test, blending and
// two colour attachments. It builds against Apple's Metal or OpenMetal without changes.
#import <Metal/Metal.h>

static id<MTLDevice> device;

static id<MTLFunction> function(NSString *path, NSString *name) {
    NSError *error = nil;
    id<MTLFunction> f = [[device newLibraryWithURL:[NSURL fileURLWithPath:path] error:&error] newFunctionWithName:name];
    if (!f) exit(1);
    return f;
}

static id<MTLRenderPipelineState> pipeline(id<MTLFunction> fragment, BOOL blend, NSUInteger targets) {
    MTLVertexDescriptor *v = [MTLVertexDescriptor vertexDescriptor];
    v.attributes[0].format = MTLVertexFormatFloat3;
    v.attributes[0].bufferIndex = 0;
    v.attributes[1].format = MTLVertexFormatFloat4;
    v.attributes[1].bufferIndex = 1;
    v.layouts[0].stride = 12;
    v.layouts[1].stride = 16;
    v.layouts[1].stepFunction = MTLVertexStepFunctionPerInstance;
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = function(@"tests/data/samples/02_stage_in.metallib", @"vs_main");
    d.fragmentFunction = fragment;
    d.vertexDescriptor = v;
    d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    for (NSUInteger i = 0; i < targets; i++) d.colorAttachments[i].pixelFormat = MTLPixelFormatRGBA8Unorm;
    if (blend) {
        d.colorAttachments[0].blendingEnabled = YES;
        d.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
        d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    }
    NSError *error = nil;
    id<MTLRenderPipelineState> state = [device newRenderPipelineStateWithDescriptor:d error:&error];
    if (!state) {
        fprintf(stderr, "pipeline: %s\n", error.localizedDescription.UTF8String);
        exit(1);
    }
    return state;
}

static id<MTLTexture> texture(MTLPixelFormat format) {
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:4 height:4 mipmapped:NO];
    d.usage = MTLTextureUsageRenderTarget;
    if (format == MTLPixelFormatDepth32Float) d.storageMode = MTLStorageModePrivate;
    return [device newTextureWithDescriptor:d];
}

static void print(const char *name, id<MTLTexture> target) {
    uint8_t pixels[4 * 4 * 4];
    [target getBytes:pixels bytesPerRow:16 fromRegion:MTLRegionMake2D(0, 0, 4, 4) mipmapLevel:0];
    for (int i = 0; i < 16; i++)
        printf("%s %u %u %u %u\n", name, pixels[i * 4], pixels[i * 4 + 1], pixels[i * 4 + 2], pixels[i * 4 + 3]);
}

int main(void) {
    @autoreleasepool {
        device = MTLCreateSystemDefaultDevice();
        if (!device) {
            fprintf(stderr, "no Metal device\n");
            return 2;
        }
        // one triangle that covers the whole target, at two depths
        const float near[9] = {-1, -1, 0.25f, 3, -1, 0.25f, -1, 3, 0.25f};
        const float far[9] = {-1, -1, 0.75f, 3, -1, 0.75f, -1, 3, 0.75f};
        const float redThenGreen[8] = {1, 0, 0, 1, 0, 1, 0, 1};
        const float white[4] = {1, 1, 1, 1};
        const float faintGreen[4] = {0, 1, 0, 0.2f};
        const uint16_t indices[3] = {0, 1, 2};
        id<MTLBuffer> vertices = [device newBufferWithBytes:near length:sizeof near options:MTLResourceStorageModeShared];
        id<MTLBuffer> colors = [device newBufferWithBytes:redThenGreen length:sizeof redThenGreen options:MTLResourceStorageModeShared];
        id<MTLBuffer> index = [device newBufferWithBytes:indices length:sizeof indices options:MTLResourceStorageModeShared];

        MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
        dd.depthCompareFunction = MTLCompareFunctionLess;
        dd.depthWriteEnabled = YES;
        id<MTLDepthStencilState> depthTest = [device newDepthStencilStateWithDescriptor:dd];

        id<MTLTexture> first = texture(MTLPixelFormatRGBA8Unorm);
        id<MTLTexture> second = texture(MTLPixelFormatRGBA8Unorm);
        id<MTLTexture> third = texture(MTLPixelFormatRGBA8Unorm);
        id<MTLTexture> depth = texture(MTLPixelFormatDepth32Float);
        id<MTLFunction> plain = function(@"tests/data/samples/02_stage_in.metallib", @"fs_main");

        id<MTLCommandBuffer> commands = [[device newCommandQueue] commandBuffer];
        MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = first;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 1, 1);
        pass.depthAttachment.texture = depth;
        pass.depthAttachment.loadAction = MTLLoadActionClear;
        pass.depthAttachment.clearDepth = 1.0;

        id<MTLRenderCommandEncoder> draw = [commands renderCommandEncoderWithDescriptor:pass];
        [draw setRenderPipelineState:pipeline(plain, NO, 1)];
        [draw setDepthStencilState:depthTest];
        [draw setVertexBuffer:vertices offset:0 atIndex:0];
        [draw setVertexBuffer:colors offset:0 atIndex:1];
        // two instances: the second (green) is at the same depth, so "less" keeps the first (red)
        [draw drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:3 indexType:MTLIndexTypeUInt16 indexBuffer:index indexBufferOffset:0 instanceCount:2];
        // farther away, so hidden
        [draw setVertexBytes:far length:sizeof far atIndex:0];
        [draw setVertexBytes:white length:sizeof white atIndex:1];
        [draw drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        // blended over the red, without the depth test
        dd.depthCompareFunction = MTLCompareFunctionAlways;
        [draw setDepthStencilState:[device newDepthStencilStateWithDescriptor:dd]];
        [draw setRenderPipelineState:pipeline(plain, YES, 1)];
        [draw setVertexBytes:faintGreen length:sizeof faintGreen atIndex:1];
        [draw setVertexBuffer:vertices offset:0 atIndex:0];
        [draw drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:1];
        [draw endEncoding];

        // two colour attachments
        pass.colorAttachments[0].texture = second;
        pass.colorAttachments[1].texture = third;
        pass.colorAttachments[1].loadAction = MTLLoadActionClear;
        pass.colorAttachments[1].storeAction = MTLStoreActionStore;
        draw = [commands renderCommandEncoderWithDescriptor:pass];
        [draw setRenderPipelineState:pipeline(function(@"tests/data/samples/23_render_outputs.metallib", @"fs_outputs"), NO, 2)];
        [draw setDepthStencilState:depthTest];
        [draw setVertexBuffer:vertices offset:0 atIndex:0];
        [draw setVertexBuffer:colors offset:0 atIndex:1];
        [draw drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [draw endEncoding];

        [commands commit];
        [commands waitUntilCompleted];
        if (commands.status != MTLCommandBufferStatusCompleted) return 1;
        print("first", first);
        print("color0", second);
        print("color1", third);
    }
    return 0;
}
