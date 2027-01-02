// Taking presented frames without any window system: what a screen driver or window server would do.
#import <Metal/Metal.h>
#import <Metal/OpenMetalLayer.h>

int main(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        CAMetalLayer *layer = [CAMetalLayer layer];
        layer.device = device;
        layer.drawableSize = CGSizeMake(8, 8);
        dispatch_semaphore_t shown = dispatch_semaphore_create(0);
        layer.frameHandler = ^(const void *bytes, NSUInteger width, NSUInteger height) {
            // BGRA order
            const uint8_t *p = (const uint8_t *)bytes + (height / 2 * width + width / 2) * 4;
            printf("%lu x %lu, middle %u %u %u\n", (unsigned long)width, (unsigned long)height, p[2], p[1], p[0]);
            dispatch_semaphore_signal(shown);
        };

        id<CAMetalDrawable> drawable = [layer nextDrawable];
        if (!drawable) {
            fprintf(stderr, "no drawable\n");
            return 1;
        }
        MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor new];
        pass.colorAttachments[0].texture = drawable.texture;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        pass.colorAttachments[0].clearColor = MTLClearColorMake(1, 0, 0, 1);
        id<MTLCommandBuffer> commands = [[device newCommandQueue] commandBuffer];
        [[commands renderCommandEncoderWithDescriptor:pass] endEncoding];
        [commands presentDrawable:drawable];
        [commands commit];
        return dispatch_semaphore_wait(shown, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)) != 0;
    }
}
