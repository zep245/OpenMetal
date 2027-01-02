// OpenMetal's stand-in for <QuartzCore/CAMetalLayer.h>: the same names. The layer shows each
// presented BGRA8 frame as its contents, so it can be put in a window.
// A program imports this header instead of QuartzCore's; do not import both.
#import <Metal/Metal.h>
// Define OPENMETAL_NO_QUARTZCORE, for the framework and for programs alike, on a system that has no
// QuartzCore yet. The layer is then a plain object and frames reach the screen through frameHandler.
#ifndef OPENMETAL_NO_QUARTZCORE
#import <QuartzCore/CALayer.h>
#endif

NS_ASSUME_NONNULL_BEGIN

@class CAMetalLayer;

@protocol CAMetalDrawable <MTLDrawable>
@property (readonly) id<MTLTexture> texture;
@property (readonly) CAMetalLayer *layer;
@end

// always renamed, so that it cannot clash with QuartzCore's class
__attribute__((objc_runtime_name("OMCAMetalLayer")))
#ifdef OPENMETAL_NO_QUARTZCORE
@interface CAMetalLayer : NSObject
+ (instancetype)layer;
#else
@interface CAMetalLayer : CALayer
#endif
// Not in Apple's Metal: called with each presented BGRA8 frame, rows packed, usually on the GPU
// thread. The bytes are valid only during the call. A screen driver or window server can take
// frames here.
@property (copy, nullable) void (^frameHandler)(const void *bytes, NSUInteger width, NSUInteger height);
@property (nonatomic, strong, nullable) id<MTLDevice> device;
@property (nonatomic) MTLPixelFormat pixelFormat;
@property BOOL framebufferOnly;
@property (nonatomic) CGSize drawableSize;
@property (nonatomic) NSUInteger maximumDrawableCount;
- (nullable id<CAMetalDrawable>)nextDrawable;
@end

NS_ASSUME_NONNULL_END
