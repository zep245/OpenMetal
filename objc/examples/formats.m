// A combined depth and stencil texture, and resolving a multisampled depth attachment.
// It builds against Apple's Metal or OpenMetal without changes.
#import <Metal/Metal.h>

static id<MTLDevice> device;

static id<MTLRenderPipelineState> pipeline(NSUInteger samples, MTLPixelFormat depth, MTLPixelFormat stencil) {
    NSError *error = nil;
    NSURL *url = [NSURL fileURLWithPath:@"tests/data/samples/02_stage_in.metallib"];
    id<MTLLibrary> library = [device newLibraryWithURL:url error:&error];
    MTLVertexDescriptor *v = [MTLVertexDescriptor vertexDescriptor];
    v.attributes[0].format = MTLVertexFormatFloat3;
    v.attributes[1].format = MTLVertexFormatFloat4;
    v.attributes[1].bufferIndex = 1;
    v.layouts[0].stride = 12;
    v.layouts[1].stride = 16;
    v.layouts[1].stepFunction = MTLVertexStepFunctionPerInstance;
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [library newFunctionWithName:@"vs_main"];
    d.fragmentFunction = [library newFunctionWithName:@"fs_main"];
    d.vertexDescriptor = v;
    d.rasterSampleCount = samples;
    d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    d.depthAttachmentPixelFormat = depth;
    d.stencilAttachmentPixelFormat = stencil;
    id<MTLRenderPipelineState> state = [device newRenderPipelineStateWithDescriptor:d error:&error];
    if (!state) {
        fprintf(stderr, "pipeline: %s\n", error.localizedDescription.UTF8String);
        exit(1);
    }
    return state;
}

static id<MTLTexture> texture(MTLPixelFormat format, NSUInteger samples) {
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:4 height:4 mipmapped:NO];
    d.usage = MTLTextureUsageRenderTarget;
    if (format != MTLPixelFormatRGBA8Unorm || samples > 1) d.storageMode = MTLStorageModePrivate;
    if (samples > 1) {
        d.textureType = MTLTextureType2DMultisample;
        d.sampleCount = samples;
    }
    return [device newTextureWithDescriptor:d];
}

static void draw_at(id<MTLRenderCommandEncoder> draw, float z, float r, float g) {
    const float positions[9] = {-1, -1, z, 3, -1, z, -1, 3, z};
    const float color[4] = {r, g, 0, 1};
    [draw setVertexBytes:positions length:sizeof positions atIndex:0];
    [draw setVertexBytes:color length:sizeof color atIndex:1];
    [draw drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
}

static id<MTLDepthStencilState> state(MTLCompareFunction depth, MTLCompareFunction compare, MTLStencilOperation pass) {
    MTLStencilDescriptor *s = [MTLStencilDescriptor new];
    s.stencilCompareFunction = compare;
    s.depthStencilPassOperation = pass;
    MTLDepthStencilDescriptor *d = [MTLDepthStencilDescriptor new];
    d.depthCompareFunction = depth;
    d.depthWriteEnabled = YES;
    d.frontFaceStencil = s;
    d.backFaceStencil = s;
    return [device newDepthStencilStateWithDescriptor:d];
}

int main(void) {
    @autoreleasepool {
        device = MTLCreateSystemDefaultDevice();
        if (!device) {
            fprintf(stderr, "no Metal device\n");
            return 2;
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        MTLScissorRect left = {0, 0, 2, 4}, whole = {0, 0, 4, 4};

        // one texture for both the depth and the stencil test
        id<MTLTexture> color = texture(MTLPixelFormatRGBA8Unorm, 1);
        id<MTLTexture> both = texture(MTLPixelFormatDepth32Float_Stencil8, 1);
        MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = color;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        pass.depthAttachment.texture = both;
        pass.depthAttachment.loadAction = MTLLoadActionClear;
        pass.stencilAttachment.texture = both;
        pass.stencilAttachment.loadAction = MTLLoadActionClear;
        id<MTLCommandBuffer> commands = [queue commandBuffer];
        id<MTLRenderCommandEncoder> draw = [commands renderCommandEncoderWithDescriptor:pass];
        [draw setRenderPipelineState:pipeline(1, MTLPixelFormatDepth32Float_Stencil8, MTLPixelFormatDepth32Float_Stencil8)];
        [draw setStencilReferenceValue:1];
        // left half: red at depth 0.5, and marked in the stencil
        [draw setScissorRect:left];
        [draw setDepthStencilState:state(MTLCompareFunctionLess, MTLCompareFunctionAlways, MTLStencilOperationReplace)];
        draw_at(draw, 0.5f, 1, 0);
        // green farther away: only passes the depth test on the right
        [draw setScissorRect:whole];
        [draw setDepthStencilState:state(MTLCompareFunctionLess, MTLCompareFunctionAlways, MTLStencilOperationKeep)];
        draw_at(draw, 0.75f, 0, 1);
        // yellow only where the stencil is marked
        [draw setDepthStencilState:state(MTLCompareFunctionAlways, MTLCompareFunctionEqual, MTLStencilOperationKeep)];
        [draw setScissorRect:(MTLScissorRect){0, 0, 4, 2}];
        draw_at(draw, 0.25f, 1, 1);
        [draw endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        if (commands.status != MTLCommandBufferStatusCompleted) return 1;
        uint8_t pixels[4 * 4 * 4];
        [color getBytes:pixels bytesPerRow:16 fromRegion:MTLRegionMake2D(0, 0, 4, 4) mipmapLevel:0];
        for (int i = 0; i < 16; i++) printf("combined %d: %u %u\n", i, pixels[i * 4], pixels[i * 4 + 1]);

        // multisampled depth, resolved and then copied to a buffer
        id<MTLTexture> resolved = texture(MTLPixelFormatDepth32Float, 1);
        pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = texture(MTLPixelFormatRGBA8Unorm, 4);
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.depthAttachment.texture = texture(MTLPixelFormatDepth32Float, 4);
        pass.depthAttachment.resolveTexture = resolved;
        pass.depthAttachment.loadAction = MTLLoadActionClear;
        pass.depthAttachment.storeAction = MTLStoreActionMultisampleResolve;
        id<MTLBuffer> depths = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
        commands = [queue commandBuffer];
        draw = [commands renderCommandEncoderWithDescriptor:pass];
        [draw setRenderPipelineState:pipeline(4, MTLPixelFormatDepth32Float, MTLPixelFormatInvalid)];
        [draw setDepthStencilState:state(MTLCompareFunctionLess, MTLCompareFunctionAlways, MTLStencilOperationKeep)];
        [draw setScissorRect:left];
        draw_at(draw, 0.25f, 1, 0);
        [draw endEncoding];
        id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
        [blit copyFromTexture:resolved sourceSlice:0 sourceLevel:0 sourceOrigin:(MTLOrigin){0, 0, 0} sourceSize:MTLSizeMake(4, 4, 1)
                     toBuffer:depths destinationOffset:0 destinationBytesPerRow:16 destinationBytesPerImage:64];
        [blit endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        if (commands.status != MTLCommandBufferStatusCompleted) return 1;
        for (int i = 0; i < 16; i++) printf("depth %d: %g\n", i, ((const float *)depths.contents)[i]);
    }
    return 0;
}
