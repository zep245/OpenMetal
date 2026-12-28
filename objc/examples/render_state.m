// Stencil, scissor, viewport, culling, blend colour, indirect draws and setFragmentBytes.
// It builds against Apple's Metal or OpenMetal without changes.
#import <Metal/Metal.h>

static id<MTLDevice> device;

static id<MTLFunction> function(NSString *path, NSString *name) {
    NSError *error = nil;
    id<MTLFunction> f = [[device newLibraryWithURL:[NSURL fileURLWithPath:path] error:&error] newFunctionWithName:name];
    if (!f) {
        fprintf(stderr, "no function %s\n", name.UTF8String);
        exit(1);
    }
    return f;
}

static id<MTLRenderPipelineState> pipeline(id<MTLFunction> fragment, BOOL blendColor) {
    MTLVertexDescriptor *v = [MTLVertexDescriptor vertexDescriptor];
    v.attributes[0].format = MTLVertexFormatFloat3;
    v.attributes[1].format = MTLVertexFormatFloat4;
    v.attributes[1].bufferIndex = 1;
    v.layouts[0].stride = 12;
    v.layouts[1].stride = 16;
    v.layouts[1].stepFunction = MTLVertexStepFunctionPerInstance;
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = function(@"tests/data/samples/02_stage_in.metallib", @"vs_main");
    d.fragmentFunction = fragment;
    d.vertexDescriptor = v;
    d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    d.stencilAttachmentPixelFormat = MTLPixelFormatStencil8;
    if (blendColor) {
        d.colorAttachments[0].blendingEnabled = YES;
        d.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorBlendColor;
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
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:8 height:8 mipmapped:NO];
    d.usage = MTLTextureUsageRenderTarget;
    if (format == MTLPixelFormatStencil8) d.storageMode = MTLStorageModePrivate;
    return [device newTextureWithDescriptor:d];
}

static id<MTLDepthStencilState> stencilState(MTLCompareFunction compare, MTLStencilOperation pass) {
    MTLStencilDescriptor *s = [MTLStencilDescriptor new];
    s.stencilCompareFunction = compare;
    s.depthStencilPassOperation = pass;
    MTLDepthStencilDescriptor *d = [MTLDepthStencilDescriptor new];
    d.frontFaceStencil = s;
    d.backFaceStencil = s;
    return [device newDepthStencilStateWithDescriptor:d];
}

static id<MTLBuffer> buffer(const void *bytes, NSUInteger length) {
    return [device newBufferWithBytes:bytes length:length options:MTLResourceStorageModeShared];
}

static void color(id<MTLRenderCommandEncoder> draw, float r, float g, float b) {
    const float c[4] = {r, g, b, 1};
    [draw setVertexBytes:c length:sizeof c atIndex:1];
}

static void scissor(id<MTLRenderCommandEncoder> draw, NSUInteger x, NSUInteger y, NSUInteger w, NSUInteger h) {
    MTLScissorRect r = {x, y, w, h};
    [draw setScissorRect:r];
}

int main(void) {
    @autoreleasepool {
        device = MTLCreateSystemDefaultDevice();
        if (!device) {
            fprintf(stderr, "no Metal device\n");
            return 2;
        }
        // covers the whole viewport; counter-clockwise on screen
        const float positions[9] = {-1, -1, 0, 3, -1, 0, -1, 3, 0};
        const uint16_t indices[3] = {0, 1, 2};
        const uint32_t arguments[4] = {3, 1, 0, 0};
        const uint32_t indexedArguments[5] = {3, 1, 0, 0, 0};
        id<MTLBuffer> vertices = buffer(positions, sizeof positions);

        id<MTLTexture> target = texture(MTLPixelFormatRGBA8Unorm);
        MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = target;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        pass.stencilAttachment.texture = texture(MTLPixelFormatStencil8);
        pass.stencilAttachment.loadAction = MTLLoadActionClear;

        id<MTLFunction> plain = function(@"tests/data/samples/02_stage_in.metallib", @"fs_main");
        id<MTLRenderPipelineState> normal = pipeline(plain, NO);

        id<MTLCommandBuffer> commands = [[device newCommandQueue] commandBuffer];
        id<MTLRenderCommandEncoder> draw = [commands renderCommandEncoderWithDescriptor:pass];
        [draw setRenderPipelineState:normal];
        [draw setVertexBuffer:vertices offset:0 atIndex:0];

        // stencil: mark the left half, then draw green only where it is marked
        [draw setDepthStencilState:stencilState(MTLCompareFunctionAlways, MTLStencilOperationReplace)];
        [draw setStencilReferenceValue:1];
        scissor(draw, 0, 0, 4, 8);
        color(draw, 1, 0, 0);
        [draw drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        scissor(draw, 0, 0, 8, 8);
        [draw setDepthStencilState:stencilState(MTLCompareFunctionEqual, MTLStencilOperationKeep)];
        color(draw, 0, 1, 0);
        [draw drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [draw setDepthStencilState:stencilState(MTLCompareFunctionAlways, MTLStencilOperationKeep)];

        // viewport: the top right quarter
        MTLViewport quarter = {4, 0, 4, 4, 0, 1};
        MTLViewport whole = {0, 0, 8, 8, 0, 1};
        [draw setViewport:quarter];
        color(draw, 1, 1, 1);
        [draw drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [draw setViewport:whole];

        // culling: with clockwise as the front this triangle is a back face
        scissor(draw, 4, 4, 4, 4);
        [draw setCullMode:MTLCullModeBack];
        color(draw, 0, 0, 0);
        [draw drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [draw setFrontFacingWinding:MTLWindingCounterClockwise];
        color(draw, 1, 1, 0);
        [draw drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [draw setCullMode:MTLCullModeNone];

        // blend colour: white times (0.2, 0.4, 0.6)
        [draw setRenderPipelineState:pipeline(plain, YES)];
        [draw setBlendColorRed:0.2f green:0.4f blue:0.6f alpha:1];
        scissor(draw, 0, 4, 4, 4);
        color(draw, 1, 1, 1);
        [draw drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [draw setRenderPipelineState:normal];

        // indirect draws, without and with indices
        scissor(draw, 0, 0, 2, 2);
        color(draw, 0, 1, 1);
        [draw drawPrimitives:MTLPrimitiveTypeTriangle indirectBuffer:buffer(arguments, sizeof arguments) indirectBufferOffset:0];
        scissor(draw, 2, 0, 2, 2);
        color(draw, 1, 0, 1);
        [draw drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexType:MTLIndexTypeUInt16 indexBuffer:buffer(indices, sizeof indices)
                  indexBufferOffset:0 indirectBuffer:buffer(indexedArguments, sizeof indexedArguments) indirectBufferOffset:0];

        // a colour given to the fragment function
        [draw setRenderPipelineState:pipeline(function(@"out/30_fragment_bytes.metallib", @"fs_color"), NO)];
        const float navy[4] = {0, 0, 0.2f, 1};
        [draw setFragmentBytes:navy length:sizeof navy atIndex:0];
        scissor(draw, 6, 6, 2, 2);
        [draw drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [draw endEncoding];

        [commands commit];
        [commands waitUntilCompleted];
        if (commands.status != MTLCommandBufferStatusCompleted) return 1;
        uint8_t pixels[8 * 8 * 4];
        [target getBytes:pixels bytesPerRow:32 fromRegion:MTLRegionMake2D(0, 0, 8, 8) mipmapLevel:0];
        for (int i = 0; i < 64; i++)
            printf("%d,%d %u %u %u %u\n", i % 8, i / 8, pixels[i * 4], pixels[i * 4 + 1], pixels[i * 4 + 2], pixels[i * 4 + 3]);
    }
    return 0;
}
