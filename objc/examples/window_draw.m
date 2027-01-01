// The drawing half of the window demo: Metal only. The other half, window_app.m, is AppKit only,
// because AppKit may bring in Apple's Metal headers.
#import <Metal/Metal.h>
#import <Metal/OpenMetalLayer.h>

static CAMetalLayer *layer;
static id<MTLCommandQueue> queue;
static id<MTLRenderPipelineState> pipeline;

CALayer *DemoLayer(void) {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    NSError *error = nil;
    id<MTLLibrary> library = [device newLibraryWithURL:[NSURL fileURLWithPath:@"tests/data/samples/01_triangle.metallib"] error:&error];
    MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
    pd.vertexFunction = [library newFunctionWithName:@"vs"];
    pd.fragmentFunction = [library newFunctionWithName:@"fs"];
    pd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    pipeline = library ? [device newRenderPipelineStateWithDescriptor:pd error:&error] : nil;
    if (!pipeline) {
        fprintf(stderr, "run this from the project folder: %s\n", error.localizedDescription.UTF8String);
        return nil;
    }
    queue = [device newCommandQueue];
    layer = [CAMetalLayer layer];
    layer.device = device;
    layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
    layer.drawableSize = CGSizeMake(320, 240);
    return layer;
}

// blue goes from 0 to 1
bool DemoFrame(double blue) {
    @autoreleasepool {
        id<CAMetalDrawable> drawable = [layer nextDrawable];
        if (!drawable) return false;
        MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor new];
        pass.colorAttachments[0].texture = drawable.texture;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, blue, 1);
        id<MTLCommandBuffer> commands = [queue commandBuffer];
        id<MTLRenderCommandEncoder> render = [commands renderCommandEncoderWithDescriptor:pass];
        [render setRenderPipelineState:pipeline];
        [render drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [render endEncoding];
        [commands presentDrawable:drawable];
        [commands commit];
        [commands waitUntilCompleted];
        return commands.status == MTLCommandBufferStatusCompleted;
    }
}
