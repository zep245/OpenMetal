// OpenMetal's stand-in for <QuartzCore/CAMetalLayer.h>: the same names, but there is no window.
// A program imports this header instead of QuartzCore's; do not import both.
#import <Metal/Metal.h>

NS_ASSUME_NONNULL_BEGIN

@class CAMetalLayer;

@protocol CAMetalDrawable <MTLDrawable>
@property (readonly) id<MTLTexture> texture;
@property (readonly) CAMetalLayer *layer;
@end

// always renamed, so that it cannot clash with QuartzCore's class
__attribute__((objc_runtime_name("OMCAMetalLayer")))
@interface CAMetalLayer : NSObject
+ (instancetype)layer;
@property (strong, nullable) id<MTLDevice> device;
@property MTLPixelFormat pixelFormat;
@property BOOL framebufferOnly;
@property CGSize drawableSize;
@property NSUInteger maximumDrawableCount;
- (nullable id<CAMetalDrawable>)nextDrawable;
@end

NS_ASSUME_NONNULL_END
