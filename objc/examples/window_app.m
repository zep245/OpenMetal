// A window that shows frames drawn with OpenMetal: a red triangle on a blue that changes.
//   out/window            opens the window (run from the project folder)
//   out/window --check    draws one frame with no window and checks what the layer holds
#import <AppKit/AppKit.h>
#import <QuartzCore/CALayer.h>

CALayer *DemoLayer(void);
bool DemoFrame(double blue);

int main(int argc, const char **argv) {
    @autoreleasepool {
        CALayer *layer = DemoLayer();
        if (!layer) return 1;
        if (argc > 1 && strcmp(argv[1], "--check") == 0) {
            if (!DemoFrame(1)) return 1;
            CGImageRef image = (__bridge CGImageRef)layer.contents;
            if (!image) {
                fprintf(stderr, "the layer has no picture\n");
                return 1;
            }
            CFDataRef data = CGDataProviderCopyData(CGImageGetDataProvider(image));
            const uint8_t *p = CFDataGetBytePtr(data) + (120 * 320 + 160) * 4;
            printf("%zu x %zu, middle %u %u %u\n", CGImageGetWidth(image), CGImageGetHeight(image), p[2], p[1], p[0]);
            int wrong = !(p[2] == 255 && p[1] == 0 && p[0] == 0);
            CFRelease(data);
            return wrong;
        }

        NSApplication *app = NSApplication.sharedApplication;
        [app setActivationPolicy:NSApplicationActivationPolicyRegular];
        NSWindow *window = [[NSWindow alloc] initWithContentRect:NSMakeRect(0, 0, 640, 480)
                                                       styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskClosable
                                                         backing:NSBackingStoreBuffered
                                                           defer:NO];
        window.title = @"OpenMetal";
        window.releasedWhenClosed = NO;
        window.contentView.layer = layer;
        window.contentView.wantsLayer = YES;
        [window center];
        [window makeKeyAndOrderFront:nil];
        __block int frame = 0;
        [NSTimer scheduledTimerWithTimeInterval:1.0 / 30 repeats:YES block:^(NSTimer *timer) {
            if (!window.visible) [app terminate:nil];
            DemoFrame((frame++ % 60) / 60.0);
        }];
        [app activateIgnoringOtherApps:YES];
        [app run];
    }
    return 0;
}
