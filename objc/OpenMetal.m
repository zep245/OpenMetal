// The Metal classes, on top of the OpenMetal core (see src/ffi.rs). Build with ARC.
//
// Shared buffers: `contents` is memory owned here. It is copied into the core when a command
// buffer that uses it is committed, and copied back when that command buffer has run. So unlike
// Apple's Metal, the CPU must not change a buffer between encoding work and `commit` expecting
// an older value, and it sees results only after `commit` returns.
#import <Metal/Metal.h>
#import <Metal/OpenMetalLayer.h>
#ifndef OPENMETAL_NO_QUARTZCORE
#import <QuartzCore/CATransaction.h>
#endif
#include <stdbool.h>
#include <stdint.h>

extern const char *om_last_error(void);
extern void *om_device_create(void);
extern void om_device_free(void *);
extern void *om_buffer_new(const void *, size_t);
extern void om_buffer_free(void *);
extern bool om_buffer_write(const void *, const void *, size_t);
extern bool om_buffer_read(const void *, void *, size_t);
extern void *om_library_new(const void *, const void *, size_t);
extern void om_library_free(void *);
extern void *om_function_new(const void *, const char *);
extern void om_function_free(void *);
extern void *om_pipeline_new(const void *, const void *);
extern void om_pipeline_free(void *);
extern uint64_t om_pipeline_max_threads(const void *);
extern uint64_t om_pipeline_execution_width(const void *);
extern void *om_queue_new(const void *);
extern void om_queue_free(void *);
extern void *om_command_buffer_new(const void *);
extern void om_command_buffer_free(void *);
extern void om_command_buffer_commit(const void *);
extern void om_command_buffer_wait(const void *);
extern void om_command_buffer_wait_scheduled(const void *);
extern void om_command_buffer_times(const void *, double *);
extern bool om_encoder_set_sampler(void *, const void *, uint32_t);
extern bool om_encoder_dispatch_indirect(void *, const void *, size_t, const uint64_t *);
extern bool om_blit_texture_region(void *, const void *, const uint32_t *, const void *, const uint32_t *);
extern bool om_blit_texture_images(void *, const void *, const void *, const uint32_t *);
extern bool om_render_draw_base_instance(void *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
extern bool om_render_draw_indexed_base(void *, uint32_t, size_t, uint32_t, const void *, size_t, uint32_t, int32_t, uint32_t);
extern bool om_render_set_vertex_texture(void *, const void *, uint32_t);
extern bool om_render_set_vertex_sampler(void *, const void *, uint32_t);
extern size_t om_library_function_count(const void *);
extern void om_library_function_name(const void *, size_t, char *, size_t);
extern uint32_t om_function_type(const void *);
extern void *om_icb_new(const void *, uint64_t, uint32_t, const uint32_t *, size_t);
extern void om_icb_free(void *);
extern size_t om_icb_size(const void *);
extern bool om_icb_reset(const void *, size_t, size_t);
extern void *om_icb_compute(const void *, size_t);
extern void *om_icb_render(const void *, size_t);
extern void om_icb_compute_free(void *);
extern void om_icb_render_free(void *);
extern bool om_icb_compute_pipeline(void *, const void *);
extern bool om_icb_compute_buffer(void *, const void *, size_t, uint32_t);
extern bool om_icb_compute_memory(void *, size_t, uint32_t);
extern bool om_icb_compute_dispatch(void *, const uint64_t *, bool);
extern void om_icb_compute_reset(void *);
extern bool om_icb_render_pipeline(void *, const void *);
extern bool om_icb_render_buffer(void *, const void *, size_t, uint32_t, bool);
extern bool om_icb_render_draw(void *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
extern bool om_icb_render_draw_indexed(void *, uint32_t, size_t, uint32_t, const void *, size_t, uint32_t, int32_t, uint32_t);
extern void om_icb_render_reset(void *);
extern bool om_encoder_execute(void *, const void *, size_t, size_t);
extern bool om_encoder_execute_indirect(void *, const void *, const void *, size_t);
extern bool om_render_execute(void *, const void *, size_t, size_t);
extern bool om_render_execute_indirect(void *, const void *, const void *, size_t);
extern bool om_blit_reset_commands(void *, const void *, size_t, size_t);
extern bool om_blit_copy_commands(void *, const void *, size_t, size_t, const void *, size_t);
extern bool om_blit_optimize_commands(void *, const void *, size_t, size_t);
extern uint32_t om_command_buffer_state(const void *);
extern void *om_encoder_new(const void *);
extern void om_encoder_set_pipeline(void *, const void *);
extern bool om_encoder_set_buffer(void *, const void *, size_t, uint32_t);
extern bool om_encoder_set_bytes(void *, const void *, size_t, uint32_t);
extern bool om_encoder_dispatch(void *, const uint64_t *, const uint64_t *, bool);
extern void om_encoder_end(void *);

extern void *om_texture_new(const void *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
extern void *om_fence_new(const void *);
extern void om_fence_free(void *);
extern void om_compute_fence(void *, const void *, bool);
extern void om_blit_fence(void *, const void *, bool);
extern void om_render_fence(void *, const void *, bool);
extern void *om_event_new(const void *);
extern void om_event_free(void *);
extern uint64_t om_event_value(const void *);
extern void om_event_set_value(const void *, uint64_t);
extern bool om_command_buffer_event(const void *, const void *, uint64_t, bool);
extern void *om_heap_new(const void *, size_t, bool);
extern void om_heap_free(void *);
extern size_t om_heap_used(const void *);
extern void *om_heap_buffer_new(const void *, size_t);
extern void *om_heap_texture_new(const void *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
extern bool om_blit_buffer_to_texture(void *, const void *, size_t, size_t, const void *, const uint32_t *);
extern bool om_blit_texture_to_buffer(void *, const void *, const uint32_t *, const void *, size_t, size_t);
extern bool om_blit_texture(void *, const void *, const void *);
extern bool om_blit_mipmaps(void *, const void *);
extern void om_pipeline_desc_samples(void *, uint32_t);
extern void om_pass_resolve(void *, uint32_t, const void *);
extern void om_pass_depth_resolve(void *, const void *);
extern void om_pass_visibility(void *, const void *);
extern bool om_render_set_visibility(void *, uint32_t, size_t);
extern void om_render_set_fill_mode(void *, uint32_t);
extern void om_render_set_depth_clip(void *, uint32_t);
extern void om_render_set_depth_bias(void *, float, float, float);
extern void om_texture_free(void *);
extern bool om_texture_write(const void *, uint32_t, uint32_t, const void *, size_t);
extern bool om_texture_read(const void *, uint32_t, uint32_t, void *, size_t);
extern bool om_encoder_set_texture(void *, const void *, uint32_t);
extern bool om_encoder_set_threadgroup_memory(void *, size_t, uint32_t);
extern void *om_blit_new(const void *);
extern bool om_blit_copy(void *, const void *, size_t, const void *, size_t, size_t);
extern bool om_blit_fill(void *, const void *, size_t, size_t, uint8_t);
extern void om_blit_end(void *);
extern uint64_t om4_buffer_address(const void *);
extern void *om4_queue_new(const void *);
extern void om4_queue_free(void *);
extern void *om4_allocator_new(const void *);
extern void om4_allocator_free(void *);
extern bool om4_allocator_reset(const void *);
extern void *om4_command_buffer_new(const void *);
extern void om4_command_buffer_free(void *);
extern bool om4_command_buffer_begin(void *, const void *);
extern bool om4_command_buffer_end(void *);
extern bool om4_queue_commit(const void *, const void *, void *const *, size_t);
extern void om4_queue_event(const void *, const void *, const void *, uint64_t, bool);
extern bool om4_event_wait(const void *, uint64_t, uint64_t);
extern void *om4_table_new(const void *, uint32_t);
extern void om4_table_free(void *);
extern bool om4_table_set_address(const void *, uint64_t, uint32_t);
extern void *om4_encoder_new(void *);
extern void om4_encoder_end(void *);
extern void om4_encoder_set_pipeline(void *, const void *);
extern void om4_encoder_set_table(void *, const void *);
extern bool om4_encoder_set_threadgroup_memory(void *, size_t, uint32_t);
extern bool om4_encoder_dispatch(void *, const uint64_t *, const uint64_t *, bool);
extern bool om4_encoder_dispatch_indirect(void *, uint64_t, const uint64_t *);
extern bool om4_encoder_copy(void *, const void *, size_t, const void *, size_t, size_t);
extern bool om4_encoder_fill(void *, const void *, size_t, size_t, uint8_t);
extern bool om4_encoder_barrier(void *, uint32_t, uint64_t, uint64_t);
extern bool om4_encoder_buffer_to_texture(void *, const void *, size_t, size_t, const void *, const uint32_t *);
extern bool om4_encoder_texture_to_buffer(void *, const void *, const uint32_t *, const void *, size_t, size_t);
extern bool om4_encoder_texture(void *, const void *, const void *);
extern bool om4_encoder_mipmaps(void *, const void *);
extern void *om4_render_new(void *, const void *);
extern void om4_render_end(void *);
extern void om4_render_set_pipeline(void *, const void *);
extern void om4_render_set_table(void *, const void *, uint64_t);
extern bool om4_render_draw(void *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
extern bool om4_render_draw_indexed(void *, uint32_t, size_t, uint32_t, uint64_t, size_t, uint32_t, int32_t, uint32_t);
extern bool om4_encoder_texture_region(void *, const void *, const uint32_t *, const void *, const uint32_t *);
extern bool om4_encoder_texture_images(void *, const void *, const void *, const uint32_t *);
extern bool om4_encoder_fence(void *, const void *, uint64_t, bool);
extern bool om4_render_fence(void *, const void *, uint64_t, bool);
extern void *om4_counter_heap_new(const void *, size_t);
extern void om4_counter_heap_free(void *);
extern bool om4_counter_heap_invalidate(const void *, size_t, size_t);
extern bool om4_counter_heap_resolve(const void *, size_t, size_t, uint64_t *);
extern bool om4_command_buffer_timestamp(void *, const void *, size_t);
extern bool om4_command_buffer_resolve(void *, const void *, size_t, size_t, uint64_t);
extern bool om4_encoder_timestamp(void *, const void *, size_t);
extern bool om4_render_timestamp(void *, const void *, size_t);
extern void *om_layer_new(const void *, uint32_t, uint32_t, uint32_t, size_t);
extern void om_layer_free(void *);
extern void *om_layer_next(const void *);
extern void om_drawable_free(void *);
extern void *om_drawable_texture(const void *);
extern uint64_t om_drawable_id(const void *);
extern double om_drawable_presented_time(const void *);
extern void om_drawable_present(const void *);
extern void om_drawable_on_presented(const void *, void *, void (*)(void *, const uint8_t *, size_t, uint32_t, uint32_t), void (*)(void *));
extern bool om_command_buffer_present(const void *, const void *);
extern void om4_queue_signal_drawable(const void *, const void *, const void *);
extern bool om4_render_draw_indirect(void *, uint32_t, uint64_t);
extern bool om4_render_draw_indexed_indirect(void *, uint32_t, uint32_t, uint64_t, size_t, uint64_t);
extern void om4_render_set_depth_state(void *, const void *);
extern void om4_render_set_cull_mode(void *, uint32_t);
extern void om4_render_set_winding(void *, uint32_t);
extern void om4_render_set_viewport(void *, double, double, double, double, double, double);
extern bool om4_render_set_scissor(void *, uint32_t, uint32_t, uint32_t, uint32_t);
extern void om4_render_set_blend_color(void *, float, float, float, float);
extern void om4_render_set_stencil_reference(void *, uint32_t, uint32_t);
extern void om4_render_set_fill_mode(void *, uint32_t);
extern void om4_render_set_depth_clip(void *, uint32_t);
extern void om4_render_set_depth_bias(void *, float, float, float);
extern bool om4_render_set_visibility(void *, uint32_t, size_t);
extern bool om4_render_barrier(void *, uint32_t, uint64_t, uint64_t);

@implementation MTLTextureDescriptor
+ (MTLTextureDescriptor *)texture2DDescriptorWithPixelFormat:(MTLPixelFormat)pixelFormat
                                                       width:(NSUInteger)width
                                                      height:(NSUInteger)height
                                                   mipmapped:(BOOL)mipmapped {
    MTLTextureDescriptor *d = [MTLTextureDescriptor new];
    d.pixelFormat = pixelFormat;
    d.width = width;
    d.height = height;
    d.usage = MTLTextureUsageShaderRead;
    if (mipmapped) {
        for (NSUInteger side = MAX(width, height); side > 1; side >>= 1) d.mipmapLevelCount += 1;
    }
    return d;
}
+ (MTLTextureDescriptor *)textureCubeDescriptorWithPixelFormat:(MTLPixelFormat)pixelFormat
                                                          size:(NSUInteger)size
                                                     mipmapped:(BOOL)mipmapped {
    MTLTextureDescriptor *d = [self texture2DDescriptorWithPixelFormat:pixelFormat width:size height:size mipmapped:mipmapped];
    d.textureType = MTLTextureTypeCube;
    return d;
}
- (instancetype)init {
    if ((self = [super init])) {
        _textureType = MTLTextureType2D;
        _mipmapLevelCount = 1;
        _sampleCount = 1;
        _arrayLength = 1;
    }
    return self;
}
- (id)copyWithZone:(NSZone *)zone {
    MTLTextureDescriptor *d = [MTLTextureDescriptor new];
    d.pixelFormat = _pixelFormat;
    d.width = _width;
    d.height = _height;
    d.usage = _usage;
    d.textureType = _textureType;
    d.mipmapLevelCount = _mipmapLevelCount;
    d.sampleCount = _sampleCount;
    d.arrayLength = _arrayLength;
    d.storageMode = _storageMode;
    return d;
}
@end

extern void *om_render_pipeline_new(const void *, const void *);
extern void *om_pipeline_desc_new(const void *, const void *);
extern void om_pipeline_desc_free(void *);
extern bool om_pipeline_desc_color(void *, uint32_t, const uint32_t *);
extern bool om_pipeline_desc_attribute(void *, uint32_t, uint32_t, size_t, uint32_t);
extern bool om_pipeline_desc_layout(void *, uint32_t, size_t, uint32_t, uint32_t);
extern void *om_depth_state_new(const void *, uint32_t, bool, const uint32_t *, const uint32_t *);
extern void om_pass_stencil(void *, const void *, const uint8_t *);
extern void om_render_set_viewport(void *, double, double, double, double, double, double);
extern bool om_render_set_scissor(void *, uint32_t, uint32_t, uint32_t, uint32_t);
extern void om_render_set_blend_color(void *, float, float, float, float);
extern void om_render_set_stencil_reference(void *, uint32_t, uint32_t);
extern void om_render_set_winding(void *, uint32_t);
extern bool om_render_draw_indirect(void *, uint32_t, const void *, size_t);
extern bool om_render_draw_indexed_indirect(void *, uint32_t, uint32_t, const void *, size_t, const void *, size_t);
extern void om_depth_state_free(void *);
extern void *om_pass_new(void);
extern void om_pass_free(void *);
extern bool om_pass_color(void *, uint32_t, const void *, const float *);
extern void om_pass_depth(void *, const void *, const float *);
extern void om_render_set_depth_state(void *, const void *);
extern void om_render_set_cull_mode(void *, uint32_t);
extern bool om_render_draw_instanced(void *, uint32_t, uint32_t, uint32_t, uint32_t);
extern bool om_render_draw_indexed(void *, uint32_t, size_t, uint32_t, const void *, size_t, uint32_t);
extern void om_render_pipeline_free(void *);
extern void *om_sampler_new(const void *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, float);
extern void om_sampler_free(void *);
extern void *om_render_new(const void *, const void *);
extern void om_render_set_pipeline(void *, const void *);
extern bool om_render_set_buffer(void *, const void *, size_t, uint32_t, bool);
extern bool om_render_set_texture(void *, const void *, uint32_t);
extern bool om_render_set_sampler(void *, const void *, uint32_t);
extern bool om_render_draw(void *, uint32_t, uint32_t, uint32_t);
extern void om_render_end(void *);

@implementation MTLSamplerDescriptor
- (instancetype)init {
    if ((self = [super init])) {
        _maxAnisotropy = 1;
        _lodMaxClamp = FLT_MAX;
        _normalizedCoordinates = YES;
    }
    return self;
}
@end

@implementation MTLRenderPipelineColorAttachmentDescriptor
- (instancetype)init {
    if ((self = [super init])) {
        _sourceRGBBlendFactor = MTLBlendFactorOne;
        _sourceAlphaBlendFactor = MTLBlendFactorOne;
        _writeMask = MTLColorWriteMaskAll;
    }
    return self;
}
@end

@implementation MTLVertexAttributeDescriptor
@end

@implementation MTLVertexBufferLayoutDescriptor
- (instancetype)init {
    if ((self = [super init])) {
        _stepFunction = MTLVertexStepFunctionPerVertex;
        _stepRate = 1;
    }
    return self;
}
@end

@implementation MTLRenderPassColorAttachmentDescriptor
- (instancetype)init {
    if ((self = [super init])) _clearColor = MTLClearColorMake(0, 0, 0, 1);
    return self;
}
@end

@implementation MTLRenderPassDepthAttachmentDescriptor
- (instancetype)init {
    if ((self = [super init])) _clearDepth = 1.0;
    return self;
}
@end

@implementation MTLStencilDescriptor
- (instancetype)init {
    if ((self = [super init])) {
        _stencilCompareFunction = MTLCompareFunctionAlways;
        _readMask = 0xffffffff;
        _writeMask = 0xffffffff;
    }
    return self;
}
@end

@implementation MTLRenderPassStencilAttachmentDescriptor
@end

@implementation MTLDepthStencilDescriptor
- (instancetype)init {
    if ((self = [super init])) _depthCompareFunction = MTLCompareFunctionAlways;
    return self;
}
@end

// The indexed arrays make an entry the first time it is asked for.
#define OM_ARRAY(Array, Element, limit)                                                       \
    @implementation Array {                                                                   \
      @public                                                                                 \
        NSMutableDictionary<NSNumber *, Element *> *_items;                                   \
    }                                                                                         \
    -(instancetype)init {                                                                     \
        if ((self = [super init])) _items = [NSMutableDictionary dictionary];                 \
        return self;                                                                          \
    }                                                                                         \
    -(Element *)objectAtIndexedSubscript : (NSUInteger)index {                                \
        if (index >= limit) [NSException raise:NSRangeException format:@"OpenMetal: index out of range"]; \
        Element *item = _items[@(index)];                                                     \
        if (!item) _items[@(index)] = item = [Element new];                                   \
        return item;                                                                          \
    }                                                                                         \
    @end

OM_ARRAY(MTLRenderPipelineColorAttachmentDescriptorArray, MTLRenderPipelineColorAttachmentDescriptor, 8)
OM_ARRAY(MTLRenderPassColorAttachmentDescriptorArray, MTLRenderPassColorAttachmentDescriptor, 8)
OM_ARRAY(MTLVertexAttributeDescriptorArray, MTLVertexAttributeDescriptor, 31)
OM_ARRAY(MTLVertexBufferLayoutDescriptorArray, MTLVertexBufferLayoutDescriptor, 31)

@implementation MTLVertexDescriptor
+ (MTLVertexDescriptor *)vertexDescriptor { return [MTLVertexDescriptor new]; }
- (instancetype)init {
    if ((self = [super init])) {
        _attributes = [MTLVertexAttributeDescriptorArray new];
        _layouts = [MTLVertexBufferLayoutDescriptorArray new];
    }
    return self;
}
@end

@implementation MTLRenderPipelineDescriptor
- (NSUInteger)sampleCount { return self.rasterSampleCount; }
- (void)setSampleCount:(NSUInteger)count { self.rasterSampleCount = count; }
- (instancetype)init {
    if ((self = [super init])) _colorAttachments = [MTLRenderPipelineColorAttachmentDescriptorArray new];
    return self;
}
@end

@implementation MTL4RenderPassDescriptor
- (instancetype)init {
    if ((self = [super init])) {
        _colorAttachments = [MTLRenderPassColorAttachmentDescriptorArray new];
        _depthAttachment = [MTLRenderPassDepthAttachmentDescriptor new];
        _stencilAttachment = [MTLRenderPassStencilAttachmentDescriptor new];
    }
    return self;
}
@end

@implementation MTLRenderPassDescriptor
+ (MTLRenderPassDescriptor *)renderPassDescriptor { return [MTLRenderPassDescriptor new]; }
- (instancetype)init {
    if ((self = [super init])) {
        _colorAttachments = [MTLRenderPassColorAttachmentDescriptorArray new];
        _depthAttachment = [MTLRenderPassDepthAttachmentDescriptor new];
        _stencilAttachment = [MTLRenderPassStencilAttachmentDescriptor new];
    }
    return self;
}
@end

static NSMutableArray *OMPending(void);

static NSError *OMError(void) {
    NSString *text = [NSString stringWithUTF8String:om_last_error()] ?: @"unknown error";
    return [NSError errorWithDomain:@"OpenMetal" code:1 userInfo:@{NSLocalizedDescriptionKey : text}];
}

// Wrong API use stops the program, as Metal's validation does.
static void OMRequire(bool ok) {
    if (!ok) [NSException raise:NSInvalidArgumentException format:@"OpenMetal: %s", om_last_error()];
}

// Buffers whose address was asked for. An argument table can reach any of them, so all are copied
// into the core before Metal 4 work starts and back when it has run.
static NSHashTable *OMAddressed(void) {
    static NSHashTable *table;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ table = [NSHashTable weakObjectsHashTable]; });
    return table;
}

@interface OMBuffer : NSObject <MTLBuffer> {
  @public
    void *_core;
    void *_contents;
    NSUInteger _length;
    // set for memory the program owns
    bool _borrowed;
    void (^_deallocator)(void *, NSUInteger);
}
@end
@implementation OMBuffer
@synthesize label = _label;
- (MTLCPUCacheMode)cpuCacheMode { return MTLCPUCacheModeDefaultCache; }
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state { return MTLPurgeableStateNonVolatile; }
- (NSUInteger)allocatedSize { return _length; }
// every buffer's memory is visible to the program
- (MTLStorageMode)storageMode { return MTLStorageModeShared; }
// the whole contents are copied over at commit
- (void)didModifyRange:(NSRange)range {}
- (NSUInteger)length { return _length; }
- (void *)contents { return _contents; }
- (MTLGPUAddress)gpuAddress {
    @synchronized(OMPending()) {
        [OMAddressed() addObject:self];
    }
    return om4_buffer_address(_core);
}
- (void)dealloc {
    om_buffer_free(_core);
    if (!_borrowed) free(_contents);
    else if (_deallocator) _deallocator(_contents, _length);
}
@end

@interface OMTexture : NSObject <MTLTexture> {
  @public
    MTLTextureUsage _usage;
    void *_core;
    void *_stencilCore; // only for a combined depth and stencil format
    NSUInteger _width, _height, _bytesPerPixel, _mipmapLevelCount, _sampleCount, _arrayLength;
    MTLTextureType _textureType;
    MTLPixelFormat _pixelFormat;
}
@end
@implementation OMTexture
@synthesize label = _label;
- (MTLCPUCacheMode)cpuCacheMode { return MTLCPUCacheModeDefaultCache; }
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state { return MTLPurgeableStateNonVolatile; }
- (NSUInteger)allocatedSize { return _width * _height * _bytesPerPixel * _arrayLength; }
- (MTLTextureUsage)usage { return _usage; }
- (BOOL)isFramebufferOnly { return NO; }
- (NSUInteger)width { return _width; }
- (NSUInteger)height { return _height; }
- (NSUInteger)mipmapLevelCount { return _mipmapLevelCount; }
- (NSUInteger)sampleCount { return _sampleCount; }
- (NSUInteger)arrayLength { return _arrayLength; }
- (MTLTextureType)textureType { return _textureType; }
- (MTLPixelFormat)pixelFormat { return _pixelFormat; }
// The core moves whole images, so a region is copied through a full-size one.
- (void)copyRegion:(MTLRegion)region bytes:(uint8_t *)bytes bytesPerRow:(NSUInteger)bytesPerRow level:(NSUInteger)level slice:(NSUInteger)slice write:(bool)write {
    if (_stencilCore) [NSException raise:NSInvalidArgumentException format:@"OpenMetal: the CPU cannot access a combined depth and stencil texture"];
    NSUInteger x = region.origin.x, y = region.origin.y, w = region.size.width, h = region.size.height;
    NSUInteger width = MAX((NSUInteger)1, _width >> level), height = MAX((NSUInteger)1, _height >> level);
    if (level >= _mipmapLevelCount || region.origin.z != 0 || region.size.depth != 1 || x > width || w > width - x || y > height || h > height - y)
        [NSException raise:NSInvalidArgumentException format:@"OpenMetal: the region is outside the texture"];
    size_t row = width * _bytesPerPixel;
    NSMutableData *image = [NSMutableData dataWithLength:row * height];
    uint8_t *all = image.mutableBytes;
    OMRequire(om_texture_read(_core, (uint32_t)level, (uint32_t)slice, all, image.length));
    for (NSUInteger i = 0; i < h; i++) {
        uint8_t *inside = all + (y + i) * row + x * _bytesPerPixel;
        if (write) memcpy(inside, bytes + i * bytesPerRow, w * _bytesPerPixel);
        else memcpy(bytes + i * bytesPerRow, inside, w * _bytesPerPixel);
    }
    if (write) OMRequire(om_texture_write(_core, (uint32_t)level, (uint32_t)slice, all, image.length));
}
- (void)replaceRegion:(MTLRegion)region mipmapLevel:(NSUInteger)level withBytes:(const void *)pixelBytes bytesPerRow:(NSUInteger)bytesPerRow {
    [self copyRegion:region bytes:(uint8_t *)pixelBytes bytesPerRow:bytesPerRow level:level slice:0 write:true];
}
- (void)replaceRegion:(MTLRegion)region mipmapLevel:(NSUInteger)level slice:(NSUInteger)slice withBytes:(const void *)pixelBytes bytesPerRow:(NSUInteger)bytesPerRow bytesPerImage:(NSUInteger)bytesPerImage {
    [self copyRegion:region bytes:(uint8_t *)pixelBytes bytesPerRow:bytesPerRow level:level slice:slice write:true];
}
- (void)getBytes:(void *)pixelBytes bytesPerRow:(NSUInteger)bytesPerRow bytesPerImage:(NSUInteger)bytesPerImage fromRegion:(MTLRegion)region mipmapLevel:(NSUInteger)level slice:(NSUInteger)slice {
    [self copyRegion:region bytes:pixelBytes bytesPerRow:bytesPerRow level:level slice:slice write:false];
}
- (void)getBytes:(void *)pixelBytes bytesPerRow:(NSUInteger)bytesPerRow fromRegion:(MTLRegion)region mipmapLevel:(NSUInteger)level {
    [self copyRegion:region bytes:pixelBytes bytesPerRow:bytesPerRow level:level slice:0 write:false];
}
- (void)dealloc {
    om_texture_free(_core);
    om_texture_free(_stencilCore);
}
@end

static NSUInteger OMLayers(MTLTextureDescriptor *d) {
    if (d.textureType == MTLTextureTypeCube) return 6;
    return d.textureType == MTLTextureType2DArray ? d.arrayLength : 1;
}

static OMTexture *OMMakeTexture(void *core, MTLTextureDescriptor *d) {
    OMTexture *t = [OMTexture new];
    t->_core = core;
    t->_width = d.width;
    t->_height = d.height;
    t->_mipmapLevelCount = d.mipmapLevelCount;
    t->_sampleCount = d.textureType == MTLTextureType2DMultisample ? d.sampleCount : 1;
    t->_arrayLength = d.textureType == MTLTextureType2DArray ? d.arrayLength : 1;
    t->_textureType = d.textureType;
    t->_pixelFormat = d.pixelFormat;
    switch (d.pixelFormat) {
        case MTLPixelFormatR8Unorm:
        case MTLPixelFormatR8Snorm:
        case MTLPixelFormatR8Uint:
        case MTLPixelFormatR8Sint:
        case MTLPixelFormatStencil8:
            t->_bytesPerPixel = 1; break;
        case MTLPixelFormatR16Unorm:
        case MTLPixelFormatR16Uint:
        case MTLPixelFormatR16Sint:
        case MTLPixelFormatR16Float:
        case MTLPixelFormatRG8Unorm:
        case MTLPixelFormatRG8Snorm:
        case MTLPixelFormatRG8Uint:
        case MTLPixelFormatRG8Sint:
            t->_bytesPerPixel = 2; break;
        case MTLPixelFormatRG32Uint:
        case MTLPixelFormatRG32Sint:
        case MTLPixelFormatRG32Float:
        case MTLPixelFormatRGBA16Unorm:
        case MTLPixelFormatRGBA16Uint:
        case MTLPixelFormatRGBA16Sint:
        case MTLPixelFormatRGBA16Float:
            t->_bytesPerPixel = 8; break;
        case MTLPixelFormatRGBA32Uint:
        case MTLPixelFormatRGBA32Sint:
        case MTLPixelFormatRGBA32Float:
            t->_bytesPerPixel = 16; break;
        default: t->_bytesPerPixel = 4; break;
    }
    t->_usage = d.usage;
    return t;
}

@interface OMFence : NSObject <MTLFence> {
  @public
    void *_core;
}
@end
@implementation OMFence
- (void)dealloc { om_fence_free(_core); }
@end

@interface OMEvent : NSObject <MTLSharedEvent> {
  @public
    void *_core;
}
@end

@interface OMFunction : NSObject <MTLFunction> {
  @public
    NSString *_label;
    void *_core;
    NSString *_name;
}
@end
@implementation OMFunction
@synthesize label = _label;
- (NSString *)name { return _name; }
- (MTLFunctionType)functionType { return (MTLFunctionType)om_function_type(_core); }
- (void)dealloc { om_function_free(_core); }
@end

@interface OMLibrary : NSObject <MTLLibrary> {
  @public
    NSString *_label;
    void *_core;
}
@end
@implementation OMLibrary
@synthesize label = _label;
- (NSArray<NSString *> *)functionNames {
    NSMutableArray<NSString *> *names = [NSMutableArray array];
    size_t count = om_library_function_count(_core);
    for (size_t i = 0; i < count; i++) {
        char name[512];
        om_library_function_name(_core, i, name, sizeof name);
        [names addObject:@(name)];
    }
    return names;
}
- (id<MTLFunction>)newFunctionWithName:(NSString *)name {
    void *core = om_function_new(_core, name.UTF8String);
    if (!core) return nil;
    OMFunction *f = [OMFunction new];
    f->_core = core;
    f->_name = [name copy];
    return f;
}
- (void)dealloc { om_library_free(_core); }
@end

@interface OMPipeline : NSObject <MTLComputePipelineState> {
  @public
    NSString *_label;
    void *_core;
}
@end
@implementation OMPipeline
@synthesize label = _label;
- (NSUInteger)maxTotalThreadsPerThreadgroup { return (NSUInteger)om_pipeline_max_threads(_core); }
- (NSUInteger)threadExecutionWidth { return (NSUInteger)om_pipeline_execution_width(_core); }
- (void)dealloc { om_pipeline_free(_core); }
@end

@interface OMSampler : NSObject <MTLSamplerState> {
  @public
    void *_core;
}
@end
@implementation OMSampler
- (void)dealloc { om_sampler_free(_core); }
@end

@interface OMRenderPipeline : NSObject <MTLRenderPipelineState> {
  @public
    NSString *_label;
    void *_core;
}
@end
@implementation OMRenderPipeline
@synthesize label = _label;
- (void)dealloc { om_render_pipeline_free(_core); }
@end

@interface OMDepthState : NSObject <MTLDepthStencilState> {
  @public
    void *_core;
}
@end
@implementation OMDepthState
- (void)dealloc { om_depth_state_free(_core); }
@end

@interface OMCommandBuffer : NSObject <MTLCommandBuffer> {
  @public
    id<MTLDevice> _device;
    id<MTLCommandQueue> _queue;
    void *_core;
    NSMutableArray<MTLCommandBufferHandler> *_scheduled;
    NSMutableSet<OMBuffer *> *_used;
    NSMutableArray<MTLCommandBufferHandler> *_handlers;
    MTLCommandBufferStatus _status;
    NSError *_error;
}
- (void)push;
@end

@implementation MTLComputePipelineDescriptor
@end
@implementation MTLIndirectCommandBufferDescriptor
@end

@interface OMICB : NSObject <MTLIndirectCommandBuffer> {
  @public
    void *_core;
    // the buffers that commands name; their contents go along when the commands run
    NSMutableSet<OMBuffer *> *_used;
}
@end

@interface OMICompute : NSObject <MTLIndirectComputeCommand> {
  @public
    void *_core;
    OMICB *_owner;
}
@end
@implementation OMICompute
- (void)setComputePipelineState:(id<MTLComputePipelineState>)pipeline { OMRequire(om_icb_compute_pipeline(_core, ((OMPipeline *)pipeline)->_core)); }
- (void)setKernelBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    OMBuffer *b = (OMBuffer *)buffer;
    OMRequire(om_icb_compute_buffer(_core, b->_core, offset, (uint32_t)index));
    [_owner->_used addObject:b];
}
- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index { OMRequire(om_icb_compute_memory(_core, length, (uint32_t)index)); }
- (void)concurrentDispatchThreadgroups:(MTLSize)grid threadsPerThreadgroup:(MTLSize)group {
    uint64_t sizes[6] = {grid.width, grid.height, grid.depth, group.width, group.height, group.depth};
    OMRequire(om_icb_compute_dispatch(_core, sizes, false));
}
- (void)concurrentDispatchThreads:(MTLSize)grid threadsPerThreadgroup:(MTLSize)group {
    uint64_t sizes[6] = {grid.width, grid.height, grid.depth, group.width, group.height, group.depth};
    OMRequire(om_icb_compute_dispatch(_core, sizes, true));
}
// commands run one after another, so every command already waits for the one before
- (void)setBarrier {}
- (void)clearBarrier {}
- (void)reset { om_icb_compute_reset(_core); }
- (void)dealloc { om_icb_compute_free(_core); }
@end

@interface OMIRender : NSObject <MTLIndirectRenderCommand> {
  @public
    void *_core;
    OMICB *_owner;
}
@end
@implementation OMIRender
- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)pipeline { OMRequire(om_icb_render_pipeline(_core, ((OMRenderPipeline *)pipeline)->_core)); }
- (void)setVertexBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    OMBuffer *b = (OMBuffer *)buffer;
    OMRequire(om_icb_render_buffer(_core, b->_core, offset, (uint32_t)index, false));
    [_owner->_used addObject:b];
}
- (void)setFragmentBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    OMBuffer *b = (OMBuffer *)buffer;
    OMRequire(om_icb_render_buffer(_core, b->_core, offset, (uint32_t)index, true));
    [_owner->_used addObject:b];
}
- (void)drawPrimitives:(MTLPrimitiveType)type vertexStart:(NSUInteger)start vertexCount:(NSUInteger)count instanceCount:(NSUInteger)instances baseInstance:(NSUInteger)baseInstance {
    OMRequire(om_icb_render_draw(_core, (uint32_t)type, (uint32_t)start, (uint32_t)count, (uint32_t)instances, (uint32_t)baseInstance));
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)type indexCount:(NSUInteger)count indexType:(MTLIndexType)indexType indexBuffer:(id<MTLBuffer>)indices indexBufferOffset:(NSUInteger)offset instanceCount:(NSUInteger)instances baseVertex:(NSInteger)baseVertex baseInstance:(NSUInteger)baseInstance {
    OMBuffer *i = (OMBuffer *)indices;
    OMRequire(om_icb_render_draw_indexed(_core, (uint32_t)type, count, (uint32_t)indexType, i->_core, offset, (uint32_t)instances, (int32_t)baseVertex, (uint32_t)baseInstance));
    [_owner->_used addObject:i];
}
- (void)reset { om_icb_render_reset(_core); }
- (void)dealloc { om_icb_render_free(_core); }
@end

@implementation OMICB
@synthesize label = _label;
- (MTLCPUCacheMode)cpuCacheMode { return MTLCPUCacheModeDefaultCache; }
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state { return MTLPurgeableStateNonVolatile; }
- (NSUInteger)allocatedSize { return 0; }
- (NSUInteger)size { return om_icb_size(_core); }
- (void)resetWithRange:(NSRange)range { OMRequire(om_icb_reset(_core, range.location, range.length)); }
- (id<MTLIndirectComputeCommand>)indirectComputeCommandAtIndex:(NSUInteger)index {
    void *core = om_icb_compute(_core, index);
    OMRequire(core != NULL);
    OMICompute *c = [OMICompute new];
    c->_core = core;
    c->_owner = self;
    return c;
}
- (id<MTLIndirectRenderCommand>)indirectRenderCommandAtIndex:(NSUInteger)index {
    void *core = om_icb_render(_core, index);
    OMRequire(core != NULL);
    OMIRender *c = [OMIRender new];
    c->_core = core;
    c->_owner = self;
    return c;
}
- (void)dealloc { om_icb_free(_core); }
@end

@interface OMEncoder : NSObject <MTLComputeCommandEncoder> {
  @public
    NSMutableDictionary<NSNumber *, id<MTLBuffer>> *_bound;
    void *_core;
    OMCommandBuffer *_buffer;
}
@end
@implementation OMEncoder
@synthesize label = _label;
- (void)setBuffers:(const id<MTLBuffer> [])buffers offsets:(const NSUInteger [])offsets withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; i++)
        if (buffers[i]) [self setBuffer:buffers[i] offset:offsets[i] atIndex:range.location + i];
}
- (void)setTextures:(const id<MTLTexture> [])textures withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; i++)
        if (textures[i]) [self setTexture:textures[i] atIndex:range.location + i];
}
- (void)setSamplerStates:(const id<MTLSamplerState> [])samplers withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; i++)
        if (samplers[i]) [self setSamplerState:samplers[i] atIndex:range.location + i];
}
- (void)setBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    id<MTLBuffer> buffer = _bound[@(index)];
    OMRequire(buffer != nil);
    [self setBuffer:buffer offset:offset atIndex:index];
}
- (void)useHeap:(id<MTLHeap>)heap {}
// dispatches already run one after another
- (void)memoryBarrierWithScope:(MTLBarrierScope)scope {}
- (void)useResources:(const id<MTLResource> [])resources count:(NSUInteger)count usage:(MTLResourceUsage)usage {
    for (NSUInteger i = 0; i < count; i++) [self useResource:resources[i] usage:usage];
}
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)commands withRange:(NSRange)range {
    OMICB *i = (OMICB *)commands;
    OMRequire(om_encoder_execute(_core, i->_core, range.location, range.length));
    [_buffer->_used unionSet:i->_used];
}
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)commands indirectBuffer:(id<MTLBuffer>)range indirectBufferOffset:(NSUInteger)offset {
    OMICB *i = (OMICB *)commands;
    OMBuffer *r = (OMBuffer *)range;
    OMRequire(om_encoder_execute_indirect(_core, i->_core, r->_core, offset));
    [_buffer->_used unionSet:i->_used];
    [_buffer->_used addObject:r];
}
- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage {
    if ([resource isKindOfClass:[OMBuffer class]]) [_buffer->_used addObject:(OMBuffer *)resource];
}
- (void)insertDebugSignpost:(NSString *)string {}
- (void)pushDebugGroup:(NSString *)string {}
- (void)popDebugGroup {}
- (void)setSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    OMRequire(om_encoder_set_sampler(_core, sampler ? ((OMSampler *)sampler)->_core : NULL, (uint32_t)index));
}
- (void)dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)arguments indirectBufferOffset:(NSUInteger)offset threadsPerThreadgroup:(MTLSize)group {
    OMBuffer *a = (OMBuffer *)arguments;
    uint64_t size[3] = {group.width, group.height, group.depth};
    OMRequire(om_encoder_dispatch_indirect(_core, a->_core, offset, size));
    [_buffer->_used addObject:a];
}
- (void)setComputePipelineState:(id<MTLComputePipelineState>)state {
    om_encoder_set_pipeline(_core, ((OMPipeline *)state)->_core);
}
- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    OMBuffer *b = (OMBuffer *)buffer;
    OMRequire(om_encoder_set_buffer(_core, b ? b->_core : NULL, offset, (uint32_t)index));
    if (!_bound) _bound = [NSMutableDictionary dictionary];
    _bound[@(index)] = buffer;
    if (b) [_buffer->_used addObject:b];
}
- (void)setBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    OMRequire(om_encoder_set_bytes(_core, bytes, length, (uint32_t)index));
}
- (void)setTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index {
    OMTexture *t = (OMTexture *)texture;
    OMRequire(om_encoder_set_texture(_core, t ? t->_core : NULL, (uint32_t)index));
}
- (void)updateFence:(id<MTLFence>)fence { om_compute_fence(_core, ((OMFence *)fence)->_core, false); }
- (void)waitForFence:(id<MTLFence>)fence { om_compute_fence(_core, ((OMFence *)fence)->_core, true); }
- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index {
    OMRequire(om_encoder_set_threadgroup_memory(_core, length, (uint32_t)index));
}
- (void)dispatch:(MTLSize)grid group:(MTLSize)group inThreadgroups:(bool)inThreadgroups {
    uint64_t a[3] = {grid.width, grid.height, grid.depth};
    uint64_t b[3] = {group.width, group.height, group.depth};
    OMRequire(om_encoder_dispatch(_core, a, b, inThreadgroups));
}
- (void)dispatchThreads:(MTLSize)threads threadsPerThreadgroup:(MTLSize)group {
    [self dispatch:threads group:group inThreadgroups:false];
}
- (void)dispatchThreadgroups:(MTLSize)threadgroups threadsPerThreadgroup:(MTLSize)group {
    [self dispatch:threadgroups group:group inThreadgroups:true];
}
- (void)endEncoding {
    if (_core) om_encoder_end(_core);
    _core = NULL;
}
- (void)dealloc { [self endEncoding]; }
@end

@interface OMBlit : NSObject <MTLBlitCommandEncoder> {
  @public
    void *_core;
    OMCommandBuffer *_buffer;
}
@end
@implementation OMBlit
@synthesize label = _label;
- (void)resetCommandsInBuffer:(id<MTLIndirectCommandBuffer>)commands withRange:(NSRange)range {
    OMRequire(om_blit_reset_commands(_core, ((OMICB *)commands)->_core, range.location, range.length));
}
- (void)copyIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)source sourceRange:(NSRange)range destination:(id<MTLIndirectCommandBuffer>)destination destinationIndex:(NSUInteger)index {
    OMICB *from = (OMICB *)source, *to = (OMICB *)destination;
    OMRequire(om_blit_copy_commands(_core, from->_core, range.location, range.length, to->_core, index));
    [to->_used unionSet:from->_used];
}
- (void)optimizeIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)commands withRange:(NSRange)range {
    OMRequire(om_blit_optimize_commands(_core, ((OMICB *)commands)->_core, range.location, range.length));
}
- (void)insertDebugSignpost:(NSString *)string {}
- (void)pushDebugGroup:(NSString *)string {}
- (void)popDebugGroup {}
- (void)copyFromTexture:(id<MTLTexture>)source sourceSlice:(NSUInteger)slice sourceLevel:(NSUInteger)level sourceOrigin:(MTLOrigin)origin sourceSize:(MTLSize)size toTexture:(id<MTLTexture>)destination destinationSlice:(NSUInteger)toSlice destinationLevel:(NSUInteger)toLevel destinationOrigin:(MTLOrigin)toOrigin {
    uint32_t region[6] = {(uint32_t)origin.x, (uint32_t)origin.y, (uint32_t)size.width, (uint32_t)size.height, (uint32_t)level, (uint32_t)slice};
    uint32_t to[4] = {(uint32_t)toSlice, (uint32_t)toLevel, (uint32_t)toOrigin.x, (uint32_t)toOrigin.y};
    OMRequire(om_blit_texture_region(_core, ((OMTexture *)source)->_core, region, ((OMTexture *)destination)->_core, to));
}
- (void)copyFromTexture:(id<MTLTexture>)source sourceSlice:(NSUInteger)slice sourceLevel:(NSUInteger)level toTexture:(id<MTLTexture>)destination destinationSlice:(NSUInteger)toSlice destinationLevel:(NSUInteger)toLevel sliceCount:(NSUInteger)slices levelCount:(NSUInteger)levels {
    uint32_t at[6] = {(uint32_t)slice, (uint32_t)level, (uint32_t)toSlice, (uint32_t)toLevel, (uint32_t)slices, (uint32_t)levels};
    OMRequire(om_blit_texture_images(_core, ((OMTexture *)source)->_core, ((OMTexture *)destination)->_core, at));
}
// the program's memory and the GPU's are the same, so there is nothing to copy back
- (void)synchronizeResource:(id<MTLResource>)resource {}
- (void)synchronizeTexture:(id<MTLTexture>)texture slice:(NSUInteger)slice level:(NSUInteger)level {}
- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer
          sourceOffset:(NSUInteger)sourceOffset
              toBuffer:(id<MTLBuffer>)destinationBuffer
     destinationOffset:(NSUInteger)destinationOffset
                  size:(NSUInteger)size {
    OMBuffer *s = (OMBuffer *)sourceBuffer, *d = (OMBuffer *)destinationBuffer;
    OMRequire(om_blit_copy(_core, s->_core, sourceOffset, d->_core, destinationOffset, size));
    [_buffer->_used addObject:s];
    [_buffer->_used addObject:d];
}
- (void)fillBuffer:(id<MTLBuffer>)buffer range:(NSRange)range value:(uint8_t)value {
    OMBuffer *b = (OMBuffer *)buffer;
    OMRequire(om_blit_fill(_core, b->_core, range.location, range.length, value));
    [_buffer->_used addObject:b];
}
- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer
          sourceOffset:(NSUInteger)sourceOffset
     sourceBytesPerRow:(NSUInteger)sourceBytesPerRow
   sourceBytesPerImage:(NSUInteger)sourceBytesPerImage
            sourceSize:(MTLSize)size
             toTexture:(id<MTLTexture>)destinationTexture
      destinationSlice:(NSUInteger)slice
      destinationLevel:(NSUInteger)level
     destinationOrigin:(MTLOrigin)origin {
    if (size.depth != 1 || origin.z != 0) [NSException raise:NSInvalidArgumentException format:@"OpenMetal: 3D textures are not supported"];
    OMBuffer *b = (OMBuffer *)sourceBuffer;
    uint32_t region[6] = {(uint32_t)origin.x, (uint32_t)origin.y, (uint32_t)size.width, (uint32_t)size.height, (uint32_t)level, (uint32_t)slice};
    OMRequire(om_blit_buffer_to_texture(_core, b->_core, sourceOffset, sourceBytesPerRow, ((OMTexture *)destinationTexture)->_core, region));
    [_buffer->_used addObject:b];
}
- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
              sourceSlice:(NSUInteger)slice
              sourceLevel:(NSUInteger)level
             sourceOrigin:(MTLOrigin)origin
               sourceSize:(MTLSize)size
                 toBuffer:(id<MTLBuffer>)destinationBuffer
        destinationOffset:(NSUInteger)destinationOffset
   destinationBytesPerRow:(NSUInteger)destinationBytesPerRow
 destinationBytesPerImage:(NSUInteger)destinationBytesPerImage {
    if (size.depth != 1 || origin.z != 0) [NSException raise:NSInvalidArgumentException format:@"OpenMetal: 3D textures are not supported"];
    OMBuffer *b = (OMBuffer *)destinationBuffer;
    uint32_t region[6] = {(uint32_t)origin.x, (uint32_t)origin.y, (uint32_t)size.width, (uint32_t)size.height, (uint32_t)level, (uint32_t)slice};
    OMRequire(om_blit_texture_to_buffer(_core, ((OMTexture *)sourceTexture)->_core, region, b->_core, destinationOffset, destinationBytesPerRow));
    [_buffer->_used addObject:b];
}
- (void)copyFromTexture:(id<MTLTexture>)sourceTexture toTexture:(id<MTLTexture>)destinationTexture {
    OMRequire(om_blit_texture(_core, ((OMTexture *)sourceTexture)->_core, ((OMTexture *)destinationTexture)->_core));
}
- (void)updateFence:(id<MTLFence>)fence { om_blit_fence(_core, ((OMFence *)fence)->_core, false); }
- (void)waitForFence:(id<MTLFence>)fence { om_blit_fence(_core, ((OMFence *)fence)->_core, true); }
- (void)generateMipmapsForTexture:(id<MTLTexture>)texture {
    OMRequire(om_blit_mipmaps(_core, ((OMTexture *)texture)->_core));
}
- (void)endEncoding {
    if (_core) om_blit_end(_core);
    _core = NULL;
}
- (void)dealloc { [self endEncoding]; }
@end

@interface OMRender : NSObject <MTLRenderCommandEncoder> {
  @public
    NSMutableDictionary<NSNumber *, id<MTLBuffer>> *_vertexBound;
    NSMutableDictionary<NSNumber *, id<MTLBuffer>> *_fragmentBound;
    void *_core;
    OMCommandBuffer *_buffer;
}
@end
@implementation OMRender
@synthesize label = _label;
- (void)setVertexBuffers:(const id<MTLBuffer> [])buffers offsets:(const NSUInteger [])offsets withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; i++)
        if (buffers[i]) [self setVertexBuffer:buffers[i] offset:offsets[i] atIndex:range.location + i];
}
- (void)setVertexTextures:(const id<MTLTexture> [])textures withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; i++)
        if (textures[i]) [self setVertexTexture:textures[i] atIndex:range.location + i];
}
- (void)setVertexSamplerStates:(const id<MTLSamplerState> [])samplers withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; i++)
        if (samplers[i]) [self setVertexSamplerState:samplers[i] atIndex:range.location + i];
}
- (void)setVertexBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    id<MTLBuffer> buffer = _vertexBound[@(index)];
    OMRequire(buffer != nil);
    [self setVertexBuffer:buffer offset:offset atIndex:index];
}
- (void)setFragmentBuffers:(const id<MTLBuffer> [])buffers offsets:(const NSUInteger [])offsets withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; i++)
        if (buffers[i]) [self setFragmentBuffer:buffers[i] offset:offsets[i] atIndex:range.location + i];
}
- (void)setFragmentTextures:(const id<MTLTexture> [])textures withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; i++)
        if (textures[i]) [self setFragmentTexture:textures[i] atIndex:range.location + i];
}
- (void)setFragmentSamplerStates:(const id<MTLSamplerState> [])samplers withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; i++)
        if (samplers[i]) [self setFragmentSamplerState:samplers[i] atIndex:range.location + i];
}
- (void)setFragmentBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    id<MTLBuffer> buffer = _fragmentBound[@(index)];
    OMRequire(buffer != nil);
    [self setFragmentBuffer:buffer offset:offset atIndex:index];
}
- (void)useHeap:(id<MTLHeap>)heap {}
- (void)useHeap:(id<MTLHeap>)heap stages:(MTLRenderStages)stages {}
- (void)memoryBarrierWithScope:(MTLBarrierScope)scope afterStages:(MTLRenderStages)after beforeStages:(MTLRenderStages)before {}
- (void)useResources:(const id<MTLResource> [])resources count:(NSUInteger)count usage:(MTLResourceUsage)usage stages:(MTLRenderStages)stages {
    for (NSUInteger i = 0; i < count; i++) [self useResource:resources[i] usage:usage stages:stages];
}
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)commands withRange:(NSRange)range {
    OMICB *i = (OMICB *)commands;
    OMRequire(om_render_execute(_core, i->_core, range.location, range.length));
    [_buffer->_used unionSet:i->_used];
}
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)commands indirectBuffer:(id<MTLBuffer>)range indirectBufferOffset:(NSUInteger)offset {
    OMICB *i = (OMICB *)commands;
    OMBuffer *r = (OMBuffer *)range;
    OMRequire(om_render_execute_indirect(_core, i->_core, r->_core, offset));
    [_buffer->_used unionSet:i->_used];
    [_buffer->_used addObject:r];
}
- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage stages:(MTLRenderStages)stages {
    if ([resource isKindOfClass:[OMBuffer class]]) [_buffer->_used addObject:(OMBuffer *)resource];
}
- (void)insertDebugSignpost:(NSString *)string {}
- (void)pushDebugGroup:(NSString *)string {}
- (void)popDebugGroup {}
- (void)setVertexTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index {
    OMRequire(om_render_set_vertex_texture(_core, ((OMTexture *)texture)->_core, (uint32_t)index));
}
- (void)setVertexSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    OMRequire(om_render_set_vertex_sampler(_core, ((OMSampler *)sampler)->_core, (uint32_t)index));
}
- (void)drawPrimitives:(MTLPrimitiveType)type vertexStart:(NSUInteger)start vertexCount:(NSUInteger)count instanceCount:(NSUInteger)instances baseInstance:(NSUInteger)baseInstance {
    OMRequire(om_render_draw_base_instance(_core, (uint32_t)type, (uint32_t)start, (uint32_t)count, (uint32_t)instances, (uint32_t)baseInstance));
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)type indexCount:(NSUInteger)count indexType:(MTLIndexType)indexType indexBuffer:(id<MTLBuffer>)indices indexBufferOffset:(NSUInteger)offset instanceCount:(NSUInteger)instances baseVertex:(NSInteger)baseVertex baseInstance:(NSUInteger)baseInstance {
    OMBuffer *i = (OMBuffer *)indices;
    OMRequire(om_render_draw_indexed_base(_core, (uint32_t)type, count, (uint32_t)indexType, i->_core, offset, (uint32_t)instances, (int32_t)baseVertex, (uint32_t)baseInstance));
    [_buffer->_used addObject:i];
}
- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)state {
    om_render_set_pipeline(_core, ((OMRenderPipeline *)state)->_core);
}
- (void)bind:(id<MTLBuffer>)buffer offset:(NSUInteger)offset index:(NSUInteger)index fragment:(bool)fragment {
    OMBuffer *b = (OMBuffer *)buffer;
    OMRequire(om_render_set_buffer(_core, b->_core, offset, (uint32_t)index, fragment));
    if (!_vertexBound) _vertexBound = [NSMutableDictionary dictionary];
    if (!_fragmentBound) _fragmentBound = [NSMutableDictionary dictionary];
    (fragment ? _fragmentBound : _vertexBound)[@(index)] = buffer;
    [_buffer->_used addObject:b];
}
- (void)setVertexBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    [self bind:buffer offset:offset index:index fragment:false];
}
- (void)setFragmentBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    [self bind:buffer offset:offset index:index fragment:true];
}
- (void)setFragmentTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index {
    OMRequire(om_render_set_texture(_core, ((OMTexture *)texture)->_core, (uint32_t)index));
}
- (void)setFragmentSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    OMRequire(om_render_set_sampler(_core, ((OMSampler *)sampler)->_core, (uint32_t)index));
}
- (void)drawPrimitives:(MTLPrimitiveType)primitiveType vertexStart:(NSUInteger)vertexStart vertexCount:(NSUInteger)vertexCount {
    OMRequire(om_render_draw(_core, (uint32_t)primitiveType, (uint32_t)vertexStart, (uint32_t)vertexCount));
}
- (void)drawPrimitives:(MTLPrimitiveType)primitiveType vertexStart:(NSUInteger)vertexStart vertexCount:(NSUInteger)vertexCount instanceCount:(NSUInteger)instanceCount {
    OMRequire(om_render_draw_instanced(_core, (uint32_t)primitiveType, (uint32_t)vertexStart, (uint32_t)vertexCount, (uint32_t)instanceCount));
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType indexCount:(NSUInteger)indexCount indexType:(MTLIndexType)indexType indexBuffer:(id<MTLBuffer>)indexBuffer indexBufferOffset:(NSUInteger)indexBufferOffset instanceCount:(NSUInteger)instanceCount {
    OMBuffer *b = (OMBuffer *)indexBuffer;
    OMRequire(om_render_draw_indexed(_core, (uint32_t)primitiveType, indexCount, (uint32_t)indexType, b->_core, indexBufferOffset, (uint32_t)instanceCount));
    [_buffer->_used addObject:b];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType indexCount:(NSUInteger)indexCount indexType:(MTLIndexType)indexType indexBuffer:(id<MTLBuffer>)indexBuffer indexBufferOffset:(NSUInteger)indexBufferOffset {
    [self drawIndexedPrimitives:primitiveType indexCount:indexCount indexType:indexType indexBuffer:indexBuffer indexBufferOffset:indexBufferOffset instanceCount:1];
}
// The bytes are copied into a buffer of their own, as they must be at the time of this call.
- (void)setVertexBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    [self bind:[_buffer->_device newBufferWithBytes:bytes length:length options:MTLResourceStorageModeShared] offset:0 index:index fragment:false];
}
- (void)setFragmentBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    [self bind:[_buffer->_device newBufferWithBytes:bytes length:length options:MTLResourceStorageModeShared] offset:0 index:index fragment:true];
}
- (void)setDepthStencilState:(id<MTLDepthStencilState>)state {
    om_render_set_depth_state(_core, ((OMDepthState *)state)->_core);
}
- (void)setCullMode:(MTLCullMode)cullMode { om_render_set_cull_mode(_core, (uint32_t)cullMode); }
- (void)updateFence:(id<MTLFence>)fence afterStages:(MTLRenderStages)stages { om_render_fence(_core, ((OMFence *)fence)->_core, false); }
- (void)waitForFence:(id<MTLFence>)fence beforeStages:(MTLRenderStages)stages { om_render_fence(_core, ((OMFence *)fence)->_core, true); }
- (void)setVisibilityResultMode:(MTLVisibilityResultMode)mode offset:(NSUInteger)offset {
    OMRequire(om_render_set_visibility(_core, (uint32_t)mode, offset));
}
- (void)setTriangleFillMode:(MTLTriangleFillMode)mode { om_render_set_fill_mode(_core, (uint32_t)mode); }
- (void)setDepthClipMode:(MTLDepthClipMode)mode { om_render_set_depth_clip(_core, (uint32_t)mode); }
- (void)setDepthBias:(float)bias slopeScale:(float)slope clamp:(float)clamp { om_render_set_depth_bias(_core, bias, slope, clamp); }
- (void)setFrontFacingWinding:(MTLWinding)winding { om_render_set_winding(_core, (uint32_t)winding); }
- (void)setViewport:(MTLViewport)v {
    om_render_set_viewport(_core, v.originX, v.originY, v.width, v.height, v.znear, v.zfar);
}
- (void)setScissorRect:(MTLScissorRect)r {
    OMRequire(om_render_set_scissor(_core, (uint32_t)r.x, (uint32_t)r.y, (uint32_t)r.width, (uint32_t)r.height));
}
- (void)setBlendColorRed:(float)red green:(float)green blue:(float)blue alpha:(float)alpha {
    om_render_set_blend_color(_core, red, green, blue, alpha);
}
- (void)setStencilReferenceValue:(uint32_t)value { om_render_set_stencil_reference(_core, value, value); }
- (void)setStencilFrontReferenceValue:(uint32_t)front backReferenceValue:(uint32_t)back {
    om_render_set_stencil_reference(_core, front, back);
}
- (void)drawPrimitives:(MTLPrimitiveType)primitiveType indirectBuffer:(id<MTLBuffer>)indirectBuffer indirectBufferOffset:(NSUInteger)indirectBufferOffset {
    OMBuffer *a = (OMBuffer *)indirectBuffer;
    OMRequire(om_render_draw_indirect(_core, (uint32_t)primitiveType, a->_core, indirectBufferOffset));
    [_buffer->_used addObject:a];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType indexType:(MTLIndexType)indexType indexBuffer:(id<MTLBuffer>)indexBuffer indexBufferOffset:(NSUInteger)indexBufferOffset indirectBuffer:(id<MTLBuffer>)indirectBuffer indirectBufferOffset:(NSUInteger)indirectBufferOffset {
    OMBuffer *i = (OMBuffer *)indexBuffer, *a = (OMBuffer *)indirectBuffer;
    OMRequire(om_render_draw_indexed_indirect(_core, (uint32_t)primitiveType, (uint32_t)indexType, i->_core, indexBufferOffset, a->_core, indirectBufferOffset));
    [_buffer->_used addObject:i];
    [_buffer->_used addObject:a];
}
- (void)endEncoding {
    if (_core) om_render_end(_core);
    _core = NULL;
}
- (void)dealloc { [self endEncoding]; }
@end

// Committed command buffers that have not finished: they are waiting for an event.
static NSMutableArray *OMPending(void) {
    static NSMutableArray *pending;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ pending = [NSMutableArray array]; });
    return pending;
}

static void OMPushAddressed(void) {
    for (OMBuffer *b in OMAddressed()) OMRequire(om_buffer_write(b->_core, b->_contents, b->_length));
}

static void OMPullAddressed(void) {
    for (OMBuffer *b in OMAddressed()) OMRequire(om_buffer_read(b->_core, b->_contents, b->_length));
}

// Bring back what has been written so far, and finish the command buffers that are done.
static void OMSettle(void) {
    NSArray *all = [OMPending() copy];
    for (OMCommandBuffer *c in all)
        for (OMBuffer *b in c->_used) OMRequire(om_buffer_read(b->_core, b->_contents, b->_length));
    for (OMCommandBuffer *c in all) {
        uint32_t state = om_command_buffer_state(c->_core);
        if (state == 0 || ![OMPending() containsObject:c]) continue;
        [OMPending() removeObject:c];
        if (state == 2) c->_error = OMError();
        c->_status = state == 1 ? MTLCommandBufferStatusCompleted : MTLCommandBufferStatusError;
        NSArray *handlers = [c->_handlers copy];
        [c->_handlers removeAllObjects];
        for (MTLCommandBufferHandler handler in handlers) handler(c);
    }
}

@implementation OMEvent
- (uint64_t)signaledValue { return om_event_value(_core); }
- (void)setSignaledValue:(uint64_t)value {
    @synchronized(OMPending()) {
        for (OMCommandBuffer *p in OMPending()) [p push];
        OMPushAddressed();
        om_event_set_value(_core, value);
        // let the GPU thread finish before copying back
        om4_event_wait(_core, value, 0);
        OMSettle();
        OMPullAddressed();
    }
}
- (BOOL)waitUntilSignaledValue:(uint64_t)value timeoutMS:(uint64_t)milliseconds {
    BOOL reached = om4_event_wait(_core, value, milliseconds);
    @synchronized(OMPending()) {
        OMSettle();
        OMPullAddressed();
    }
    return reached;
}
- (void)dealloc { om_event_free(_core); }
@end

// The attachments of a render pass, as the core's descriptor. The caller frees it.
static void *OMMakePass(MTLRenderPassDescriptor *descriptor) {
    void *pass = om_pass_new();
    for (uint32_t i = 0; i < 8; i++) {
        MTLRenderPassColorAttachmentDescriptor *color = descriptor.colorAttachments[i];
        OMTexture *target = (OMTexture *)color.texture;
        if (!target) continue;
        MTLClearColor c = color.clearColor;
        float clear[4] = {(float)c.red, (float)c.green, (float)c.blue, (float)c.alpha};
        OMRequire(om_pass_color(pass, i, target->_core, color.loadAction == MTLLoadActionClear ? clear : NULL));
        if (color.storeAction == MTLStoreActionMultisampleResolve && color.resolveTexture)
            om_pass_resolve(pass, i, ((OMTexture *)color.resolveTexture)->_core);
    }
    MTLRenderPassDepthAttachmentDescriptor *depth = descriptor.depthAttachment;
    if (depth.texture) {
        float clear = (float)depth.clearDepth;
        om_pass_depth(pass, ((OMTexture *)depth.texture)->_core, depth.loadAction == MTLLoadActionClear ? &clear : NULL);
        if (depth.storeAction == MTLStoreActionMultisampleResolve && depth.resolveTexture)
            om_pass_depth_resolve(pass, ((OMTexture *)depth.resolveTexture)->_core);
    }
    MTLRenderPassStencilAttachmentDescriptor *stencil = descriptor.stencilAttachment;
    if (stencil.texture) {
        uint8_t clear = (uint8_t)stencil.clearStencil;
        OMTexture *st = (OMTexture *)stencil.texture;
        om_pass_stencil(pass, st->_stencilCore ? st->_stencilCore : st->_core, stencil.loadAction == MTLLoadActionClear ? &clear : NULL);
    }
    return pass;
}

@interface OMDrawable : NSObject <CAMetalDrawable> {
  @public
    void *_core;
    id<MTLTexture> _texture;
    CAMetalLayer *_layer;
}
@end
@implementation OMDrawable
- (id<MTLTexture>)texture { return _texture; }
- (CAMetalLayer *)layer { return _layer; }
- (NSUInteger)drawableID { return (NSUInteger)om_drawable_id(_core); }
- (CFTimeInterval)presentedTime { return om_drawable_presented_time(_core); }
- (void)present { om_drawable_present(_core); }
- (void)dealloc { om_drawable_free(_core); }
@end

@implementation OMCommandBuffer
- (void)presentDrawable:(id<MTLDrawable>)drawable {
    OMRequire(om_command_buffer_present(_core, ((OMDrawable *)drawable)->_core));
}
@synthesize label = _label;
- (MTLCommandBufferStatus)status { return _status; }
- (id<MTLDevice>)device { return _device; }
- (id<MTLCommandQueue>)commandQueue { return _queue; }
- (id<MTLComputeCommandEncoder>)computeCommandEncoderWithDispatchType:(MTLDispatchType)type { return [self computeCommandEncoder]; }
// without a screen there is no refresh to wait for
- (void)presentDrawable:(id<MTLDrawable>)drawable atTime:(CFTimeInterval)time { [self presentDrawable:drawable]; }
- (void)presentDrawable:(id<MTLDrawable>)drawable afterMinimumDuration:(CFTimeInterval)duration { [self presentDrawable:drawable]; }
- (CFTimeInterval)time:(int)which {
    double times[4];
    om_command_buffer_times(_core, times);
    return times[which];
}
- (CFTimeInterval)kernelStartTime { return [self time:0]; }
- (CFTimeInterval)kernelEndTime { return [self time:1]; }
- (CFTimeInterval)GPUStartTime { return [self time:2]; }
- (CFTimeInterval)GPUEndTime { return [self time:3]; }
- (void)addScheduledHandler:(MTLCommandBufferHandler)block { [_scheduled addObject:[block copy]]; }
- (void)waitUntilScheduled { om_command_buffer_wait_scheduled(_core); }
- (void)pushDebugGroup:(NSString *)string {}
- (void)popDebugGroup {}
- (NSError *)error { return _error; }
- (id<MTLComputeCommandEncoder>)computeCommandEncoder {
    void *core = om_encoder_new(_core);
    if (!core) return nil;
    OMEncoder *e = [OMEncoder new];
    e->_core = core;
    e->_buffer = self;
    return e;
}
- (id<MTLBlitCommandEncoder>)blitCommandEncoder {
    void *core = om_blit_new(_core);
    if (!core) return nil;
    OMBlit *e = [OMBlit new];
    e->_core = core;
    e->_buffer = self;
    return e;
}
- (id<MTLRenderCommandEncoder>)renderCommandEncoderWithDescriptor:(MTLRenderPassDescriptor *)descriptor {
    void *pass = OMMakePass(descriptor);
    OMBuffer *visibility = (OMBuffer *)descriptor.visibilityResultBuffer;
    if (visibility) {
        om_pass_visibility(pass, visibility->_core);
        [_used addObject:visibility];
    }
    void *core = om_render_new(_core, pass);
    om_pass_free(pass);
    if (!core) return nil;
    OMRender *e = [OMRender new];
    e->_core = core;
    e->_buffer = self;
    return e;
}
- (void)addCompletedHandler:(MTLCommandBufferHandler)block { [_handlers addObject:[block copy]]; }
- (void)push {
    for (OMBuffer *b in _used) OMRequire(om_buffer_write(b->_core, b->_contents, b->_length));
}
- (void)commit {
    @synchronized(OMPending()) {
        // a commit can let waiting command buffers go on, so they need the current contents too
        for (OMCommandBuffer *p in OMPending()) [p push];
        [self push];
        _status = MTLCommandBufferStatusCommitted;
        om_command_buffer_commit(_core);
        [OMPending() addObject:self];
        OMSettle();
    }
    // called here, as soon as the commands are handed over
    NSArray<MTLCommandBufferHandler> *scheduled = [_scheduled copy];
    [_scheduled removeAllObjects];
    for (MTLCommandBufferHandler handler in scheduled) handler(self);
}
- (void)encodeSignalEvent:(id<MTLEvent>)event value:(uint64_t)value {
    OMRequire(om_command_buffer_event(_core, ((OMEvent *)event)->_core, value, false));
}
- (void)encodeWaitForEvent:(id<MTLEvent>)event value:(uint64_t)value {
    OMRequire(om_command_buffer_event(_core, ((OMEvent *)event)->_core, value, true));
}
- (void)waitUntilCompleted {
    if (_status != MTLCommandBufferStatusCommitted) return;
    om_command_buffer_wait(_core);
    @synchronized(OMPending()) {
        OMSettle();
    }
}
- (void)dealloc { om_command_buffer_free(_core); }
@end

@implementation MTLHeapDescriptor
- (instancetype)init {
    if ((self = [super init])) _storageMode = MTLStorageModePrivate;
    return self;
}
@end

@interface OMHeap : NSObject <MTLHeap> {
  @public
    void *_core;
    NSUInteger _size;
    bool _shared;
}
@end
@implementation OMHeap
- (NSUInteger)size { return _size; }
- (NSUInteger)usedSize { return om_heap_used(_core); }
- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options {
    if (!_shared || options != MTLResourceStorageModeShared) return nil;
    void *core = om_heap_buffer_new(_core, length);
    if (!core) return nil;
    OMBuffer *b = [OMBuffer new];
    b->_core = core;
    b->_length = length;
    b->_contents = calloc(1, length ? length : 1);
    return b->_contents ? b : nil;
}
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor {
    void *core = om_heap_texture_new(_core, (uint32_t)descriptor.pixelFormat, (uint32_t)descriptor.width,
                                     (uint32_t)descriptor.height, (uint32_t)OMLayers(descriptor), (uint32_t)descriptor.mipmapLevelCount);
    return core ? OMMakeTexture(core, descriptor) : nil;
}
- (void)dealloc { om_heap_free(_core); }
@end

@interface OMQueue : NSObject <MTLCommandQueue> {
  @public
    id<MTLDevice> _device;
    void *_core;
}
@end
@implementation OMQueue
@synthesize label = _label;
- (id<MTLCommandBuffer>)commandBufferWithUnretainedReferences { return [self commandBuffer]; }
- (id<MTLDevice>)device { return _device; }
- (id<MTLCommandBuffer>)commandBuffer {
    OMCommandBuffer *cb = [OMCommandBuffer new];
    cb->_core = om_command_buffer_new(_core);
    cb->_device = _device;
    cb->_queue = self;
    cb->_scheduled = [NSMutableArray array];
    cb->_used = [NSMutableSet set];
    cb->_handlers = [NSMutableArray array];
    return cb;
}
- (void)dealloc { om_queue_free(_core); }
@end

// ---------------------------------------------------------------- Metal 4 (compute)

@implementation MTL4ArgumentTableDescriptor
@end

@implementation MTLResidencySetDescriptor
@end

@interface OMResidencySet : NSObject <MTLResidencySet> {
  @public
    NSMutableArray *_allocations;
}
@end
@implementation OMResidencySet
- (void)addAllocation:(id<MTLAllocation>)allocation {
    if (![_allocations containsObject:allocation]) [_allocations addObject:allocation];
}
- (void)removeAllocation:(id<MTLAllocation>)allocation { [_allocations removeObject:allocation]; }
- (void)commit {}
@end

@interface OM4ArgumentTable : NSObject <MTL4ArgumentTable> {
  @public
    void *_core;
}
@end
@implementation OM4ArgumentTable
- (void)setAddress:(MTLGPUAddress)address atIndex:(NSUInteger)index {
    OMRequire(om4_table_set_address(_core, address, (uint32_t)index));
}
- (void)dealloc { om4_table_free(_core); }
@end

@interface OM4Allocator : NSObject <MTL4CommandAllocator> {
  @public
    void *_core;
}
@end
@implementation OM4Allocator
- (void)reset { OMRequire(om4_allocator_reset(_core)); }
- (void)dealloc { om4_allocator_free(_core); }
@end

@class OM4Encoder;

@interface OM4CommandBuffer : NSObject <MTL4CommandBuffer> {
  @public
    void *_core;
    __weak id _encoder; // the last compute or render encoder
}
@end

@implementation MTL4CounterHeapDescriptor
@end

@interface OM4CounterHeap : NSObject <MTL4CounterHeap> {
  @public
    void *_core;
    NSInteger _count;
}
@end
@implementation OM4CounterHeap
- (NSInteger)count { return _count; }
- (void)invalidateCounterRange:(NSRange)range { OMRequire(om4_counter_heap_invalidate(_core, range.location, range.length)); }
- (NSData *)resolveCounterRange:(NSRange)range {
    if (range.location > (NSUInteger)_count || range.length > (NSUInteger)_count - range.location) return nil;
    NSMutableData *data = [NSMutableData dataWithLength:range.length * sizeof(uint64_t)];
    if (range.length) OMRequire(om4_counter_heap_resolve(_core, range.location, range.length, data.mutableBytes));
    return data;
}
- (void)dealloc { om4_counter_heap_free(_core); }
@end

@interface OM4Encoder : NSObject <MTL4ComputeCommandEncoder> {
  @public
    void *_core;
    OM4CommandBuffer *_buffer;
}
@end
@implementation OM4Encoder
- (bool)isOpen { return _core != NULL; }
- (void *)open {
    if (!_core) [NSException raise:NSInternalInconsistencyException format:@"OpenMetal: the encoder has ended"];
    return _core;
}
- (void)setComputePipelineState:(id<MTLComputePipelineState>)state {
    om4_encoder_set_pipeline([self open], ((OMPipeline *)state)->_core);
}
- (void)setArgumentTable:(id<MTL4ArgumentTable>)table {
    if (table) om4_encoder_set_table([self open], ((OM4ArgumentTable *)table)->_core);
}
- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index {
    OMRequire(om4_encoder_set_threadgroup_memory([self open], length, (uint32_t)index));
}
- (void)dispatch:(MTLSize)grid group:(MTLSize)group inThreadgroups:(bool)inThreadgroups {
    uint64_t a[3] = {grid.width, grid.height, grid.depth};
    uint64_t b[3] = {group.width, group.height, group.depth};
    OMRequire(om4_encoder_dispatch([self open], a, b, inThreadgroups));
}
- (void)dispatchThreads:(MTLSize)threads threadsPerThreadgroup:(MTLSize)group {
    [self dispatch:threads group:group inThreadgroups:false];
}
- (void)dispatchThreadgroups:(MTLSize)threadgroups threadsPerThreadgroup:(MTLSize)group {
    [self dispatch:threadgroups group:group inThreadgroups:true];
}
- (void)dispatchThreadgroupsWithIndirectBuffer:(MTLGPUAddress)arguments threadsPerThreadgroup:(MTLSize)group {
    uint64_t b[3] = {group.width, group.height, group.depth};
    OMRequire(om4_encoder_dispatch_indirect([self open], arguments, b));
}
// The buffers of a copy or fill need no address, so they are tracked like addressed ones.
- (void)track:(OMBuffer *)buffer {
    @synchronized(OMPending()) {
        [OMAddressed() addObject:buffer];
    }
}
- (void)copyFromBuffer:(id<MTLBuffer>)source sourceOffset:(NSUInteger)sourceOffset toBuffer:(id<MTLBuffer>)destination destinationOffset:(NSUInteger)destinationOffset size:(NSUInteger)size {
    OMBuffer *s = (OMBuffer *)source, *d = (OMBuffer *)destination;
    OMRequire(om4_encoder_copy([self open], s->_core, sourceOffset, d->_core, destinationOffset, size));
    [self track:s];
    [self track:d];
}
- (void)fillBuffer:(id<MTLBuffer>)buffer range:(NSRange)range value:(uint8_t)value {
    OMBuffer *b = (OMBuffer *)buffer;
    OMRequire(om4_encoder_fill([self open], b->_core, range.location, range.length, value));
    [self track:b];
}
- (void)copyFromTexture:(id<MTLTexture>)source toTexture:(id<MTLTexture>)destination {
    OMRequire(om4_encoder_texture([self open], ((OMTexture *)source)->_core, ((OMTexture *)destination)->_core));
}
- (void)copyFromBuffer:(id<MTLBuffer>)source sourceOffset:(NSUInteger)sourceOffset sourceBytesPerRow:(NSUInteger)bytesPerRow sourceBytesPerImage:(NSUInteger)bytesPerImage sourceSize:(MTLSize)size toTexture:(id<MTLTexture>)destination destinationSlice:(NSUInteger)slice destinationLevel:(NSUInteger)level destinationOrigin:(MTLOrigin)origin {
    OMBuffer *s = (OMBuffer *)source;
    uint32_t region[6] = {(uint32_t)origin.x, (uint32_t)origin.y, (uint32_t)size.width, (uint32_t)size.height, (uint32_t)level, (uint32_t)slice};
    OMRequire(om4_encoder_buffer_to_texture([self open], s->_core, sourceOffset, bytesPerRow, ((OMTexture *)destination)->_core, region));
    [self track:s];
}
- (void)copyFromTexture:(id<MTLTexture>)source sourceSlice:(NSUInteger)slice sourceLevel:(NSUInteger)level sourceOrigin:(MTLOrigin)origin sourceSize:(MTLSize)size toBuffer:(id<MTLBuffer>)destination destinationOffset:(NSUInteger)destinationOffset destinationBytesPerRow:(NSUInteger)bytesPerRow destinationBytesPerImage:(NSUInteger)bytesPerImage {
    OMBuffer *d = (OMBuffer *)destination;
    uint32_t region[6] = {(uint32_t)origin.x, (uint32_t)origin.y, (uint32_t)size.width, (uint32_t)size.height, (uint32_t)level, (uint32_t)slice};
    OMRequire(om4_encoder_texture_to_buffer([self open], ((OMTexture *)source)->_core, region, d->_core, destinationOffset, bytesPerRow));
    [self track:d];
}
- (void)copyFromTexture:(id<MTLTexture>)source sourceSlice:(NSUInteger)slice sourceLevel:(NSUInteger)level sourceOrigin:(MTLOrigin)origin sourceSize:(MTLSize)size toTexture:(id<MTLTexture>)destination destinationSlice:(NSUInteger)toSlice destinationLevel:(NSUInteger)toLevel destinationOrigin:(MTLOrigin)toOrigin {
    uint32_t region[6] = {(uint32_t)origin.x, (uint32_t)origin.y, (uint32_t)size.width, (uint32_t)size.height, (uint32_t)level, (uint32_t)slice};
    uint32_t to[4] = {(uint32_t)toSlice, (uint32_t)toLevel, (uint32_t)toOrigin.x, (uint32_t)toOrigin.y};
    OMRequire(om4_encoder_texture_region([self open], ((OMTexture *)source)->_core, region, ((OMTexture *)destination)->_core, to));
}
- (void)copyFromTexture:(id<MTLTexture>)source sourceSlice:(NSUInteger)slice sourceLevel:(NSUInteger)level toTexture:(id<MTLTexture>)destination destinationSlice:(NSUInteger)toSlice destinationLevel:(NSUInteger)toLevel sliceCount:(NSUInteger)slices levelCount:(NSUInteger)levels {
    uint32_t at[6] = {(uint32_t)slice, (uint32_t)level, (uint32_t)toSlice, (uint32_t)toLevel, (uint32_t)slices, (uint32_t)levels};
    OMRequire(om4_encoder_texture_images([self open], ((OMTexture *)source)->_core, ((OMTexture *)destination)->_core, at));
}
- (void)updateFence:(id<MTLFence>)fence afterEncoderStages:(MTLStages)stages {
    OMRequire(om4_encoder_fence([self open], ((OMFence *)fence)->_core, stages, false));
}
- (void)waitForFence:(id<MTLFence>)fence beforeEncoderStages:(MTLStages)stages {
    OMRequire(om4_encoder_fence([self open], ((OMFence *)fence)->_core, stages, true));
}
- (void)writeTimestampWithGranularity:(MTL4TimestampGranularity)granularity intoHeap:(id<MTL4CounterHeap>)heap atIndex:(NSUInteger)index {
    OMRequire(om4_encoder_timestamp([self open], ((OM4CounterHeap *)heap)->_core, index));
}
- (void)generateMipmapsForTexture:(id<MTLTexture>)texture {
    OMRequire(om4_encoder_mipmaps([self open], ((OMTexture *)texture)->_core));
}
- (void)barrierAfterEncoderStages:(MTLStages)after beforeEncoderStages:(MTLStages)before visibilityOptions:(MTL4VisibilityOptions)options {
    OMRequire(om4_encoder_barrier([self open], 0, after, before));
}
- (void)barrierAfterQueueStages:(MTLStages)after beforeStages:(MTLStages)before visibilityOptions:(MTL4VisibilityOptions)options {
    OMRequire(om4_encoder_barrier([self open], 1, after, before));
}
- (void)barrierAfterStages:(MTLStages)after beforeQueueStages:(MTLStages)before visibilityOptions:(MTL4VisibilityOptions)options {
    OMRequire(om4_encoder_barrier([self open], 2, after, before));
}
- (void)endEncoding {
    if (_core) om4_encoder_end(_core);
    _core = NULL;
}
- (void)dealloc { [self endEncoding]; }
@end

@interface OM4Render : NSObject <MTL4RenderCommandEncoder> {
  @public
    void *_core;
    OM4CommandBuffer *_buffer;
}
@end
@implementation OM4Render
- (bool)isOpen { return _core != NULL; }
- (void *)open {
    if (!_core) [NSException raise:NSInternalInconsistencyException format:@"OpenMetal: the encoder has ended"];
    return _core;
}
- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)state {
    om4_render_set_pipeline([self open], ((OMRenderPipeline *)state)->_core);
}
- (void)setArgumentTable:(id<MTL4ArgumentTable>)table atStages:(MTLRenderStages)stages {
    if (table) om4_render_set_table([self open], ((OM4ArgumentTable *)table)->_core, stages);
}
- (void)drawPrimitives:(MTLPrimitiveType)type vertexStart:(NSUInteger)start vertexCount:(NSUInteger)count instanceCount:(NSUInteger)instances baseInstance:(NSUInteger)baseInstance {
    OMRequire(om4_render_draw([self open], (uint32_t)type, (uint32_t)start, (uint32_t)count, (uint32_t)instances, (uint32_t)baseInstance));
}
- (void)drawPrimitives:(MTLPrimitiveType)type vertexStart:(NSUInteger)start vertexCount:(NSUInteger)count instanceCount:(NSUInteger)instances {
    [self drawPrimitives:type vertexStart:start vertexCount:count instanceCount:instances baseInstance:0];
}
- (void)drawPrimitives:(MTLPrimitiveType)type vertexStart:(NSUInteger)start vertexCount:(NSUInteger)count {
    [self drawPrimitives:type vertexStart:start vertexCount:count instanceCount:1 baseInstance:0];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)type indexCount:(NSUInteger)count indexType:(MTLIndexType)indexType indexBuffer:(MTLGPUAddress)indices indexBufferLength:(NSUInteger)length instanceCount:(NSUInteger)instances baseVertex:(NSInteger)baseVertex baseInstance:(NSUInteger)baseInstance {
    OMRequire(om4_render_draw_indexed([self open], (uint32_t)type, count, (uint32_t)indexType, indices, length, (uint32_t)instances, (int32_t)baseVertex, (uint32_t)baseInstance));
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)type indexCount:(NSUInteger)count indexType:(MTLIndexType)indexType indexBuffer:(MTLGPUAddress)indices indexBufferLength:(NSUInteger)length instanceCount:(NSUInteger)instances {
    [self drawIndexedPrimitives:type indexCount:count indexType:indexType indexBuffer:indices indexBufferLength:length instanceCount:instances baseVertex:0 baseInstance:0];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)type indexCount:(NSUInteger)count indexType:(MTLIndexType)indexType indexBuffer:(MTLGPUAddress)indices indexBufferLength:(NSUInteger)length {
    [self drawIndexedPrimitives:type indexCount:count indexType:indexType indexBuffer:indices indexBufferLength:length instanceCount:1 baseVertex:0 baseInstance:0];
}
- (void)updateFence:(id<MTLFence>)fence afterEncoderStages:(MTLStages)stages {
    OMRequire(om4_render_fence([self open], ((OMFence *)fence)->_core, stages, false));
}
- (void)waitForFence:(id<MTLFence>)fence beforeEncoderStages:(MTLStages)stages {
    OMRequire(om4_render_fence([self open], ((OMFence *)fence)->_core, stages, true));
}
- (void)writeTimestampWithGranularity:(MTL4TimestampGranularity)granularity afterStage:(MTLRenderStages)stage intoHeap:(id<MTL4CounterHeap>)heap atIndex:(NSUInteger)index {
    OMRequire(om4_render_timestamp([self open], ((OM4CounterHeap *)heap)->_core, index));
}
- (void)drawPrimitives:(MTLPrimitiveType)type indirectBuffer:(MTLGPUAddress)arguments {
    OMRequire(om4_render_draw_indirect([self open], (uint32_t)type, arguments));
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)type indexType:(MTLIndexType)indexType indexBuffer:(MTLGPUAddress)indices indexBufferLength:(NSUInteger)length indirectBuffer:(MTLGPUAddress)arguments {
    OMRequire(om4_render_draw_indexed_indirect([self open], (uint32_t)type, (uint32_t)indexType, indices, length, arguments));
}
- (void)setDepthStencilState:(id<MTLDepthStencilState>)state { om4_render_set_depth_state([self open], ((OMDepthState *)state)->_core); }
- (void)setCullMode:(MTLCullMode)mode { om4_render_set_cull_mode([self open], (uint32_t)mode); }
- (void)setFrontFacingWinding:(MTLWinding)winding { om4_render_set_winding([self open], (uint32_t)winding); }
- (void)setViewport:(MTLViewport)v { om4_render_set_viewport([self open], v.originX, v.originY, v.width, v.height, v.znear, v.zfar); }
- (void)setScissorRect:(MTLScissorRect)r {
    OMRequire(om4_render_set_scissor([self open], (uint32_t)r.x, (uint32_t)r.y, (uint32_t)r.width, (uint32_t)r.height));
}
- (void)setBlendColorRed:(float)red green:(float)green blue:(float)blue alpha:(float)alpha { om4_render_set_blend_color([self open], red, green, blue, alpha); }
- (void)setStencilReferenceValue:(uint32_t)value { om4_render_set_stencil_reference([self open], value, value); }
- (void)setStencilFrontReferenceValue:(uint32_t)front backReferenceValue:(uint32_t)back { om4_render_set_stencil_reference([self open], front, back); }
- (void)setTriangleFillMode:(MTLTriangleFillMode)mode { om4_render_set_fill_mode([self open], (uint32_t)mode); }
- (void)setDepthClipMode:(MTLDepthClipMode)mode { om4_render_set_depth_clip([self open], (uint32_t)mode); }
- (void)setDepthBias:(float)bias slopeScale:(float)slope clamp:(float)clamp { om4_render_set_depth_bias([self open], bias, slope, clamp); }
- (void)setVisibilityResultMode:(MTLVisibilityResultMode)mode offset:(NSUInteger)offset {
    OMRequire(om4_render_set_visibility([self open], (uint32_t)mode, offset));
}
- (void)barrierAfterEncoderStages:(MTLStages)after beforeEncoderStages:(MTLStages)before visibilityOptions:(MTL4VisibilityOptions)options {
    OMRequire(om4_render_barrier([self open], 0, after, before));
}
- (void)barrierAfterQueueStages:(MTLStages)after beforeStages:(MTLStages)before visibilityOptions:(MTL4VisibilityOptions)options {
    OMRequire(om4_render_barrier([self open], 1, after, before));
}
- (void)barrierAfterStages:(MTLStages)after beforeQueueStages:(MTLStages)before visibilityOptions:(MTL4VisibilityOptions)options {
    OMRequire(om4_render_barrier([self open], 2, after, before));
}
- (void)endEncoding {
    if (_core) om4_render_end(_core);
    _core = NULL;
}
- (void)dealloc { [self endEncoding]; }
@end

@implementation MTL4CompilerDescriptor
@end
@implementation MTL4FunctionDescriptor
@end
@implementation MTL4LibraryFunctionDescriptor
@end
@implementation MTL4ComputePipelineDescriptor
@end
@implementation MTL4CompilerTaskOptions
@end

@implementation MTL4RenderPipelineColorAttachmentDescriptor
- (instancetype)init {
    if ((self = [super init])) {
        _sourceRGBBlendFactor = MTLBlendFactorOne;
        _sourceAlphaBlendFactor = MTLBlendFactorOne;
        _writeMask = MTLColorWriteMaskAll;
    }
    return self;
}
@end

OM_ARRAY(MTL4RenderPipelineColorAttachmentDescriptorArray, MTL4RenderPipelineColorAttachmentDescriptor, 8)

@implementation MTL4RenderPipelineDescriptor
- (instancetype)init {
    if ((self = [super init])) {
        _colorAttachments = [MTL4RenderPipelineColorAttachmentDescriptorArray new];
        _rasterSampleCount = 1;
    }
    return self;
}
@end

static id<MTLFunction> OMNamedFunction(MTL4FunctionDescriptor *descriptor) {
    MTL4LibraryFunctionDescriptor *d = (MTL4LibraryFunctionDescriptor *)descriptor;
    return d.name ? [d.library newFunctionWithName:(NSString *)d.name] : nil;
}

@interface OM4Compiler : NSObject <MTL4Compiler> {
  @public
    id<MTLDevice> _device;
}
@end
@implementation OM4Compiler
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTL4RenderPipelineDescriptor *)descriptor compilerTaskOptions:(MTL4CompilerTaskOptions *)options error:(NSError **)error {
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = OMNamedFunction(descriptor.vertexFunctionDescriptor);
    d.fragmentFunction = OMNamedFunction(descriptor.fragmentFunctionDescriptor);
    d.vertexDescriptor = descriptor.vertexDescriptor;
    d.rasterSampleCount = descriptor.rasterSampleCount;
    for (NSUInteger i = 0; i < 8; i++) {
        MTL4RenderPipelineColorAttachmentDescriptor *from = descriptor.colorAttachments[i];
        MTLRenderPipelineColorAttachmentDescriptor *to = d.colorAttachments[i];
        to.pixelFormat = from.pixelFormat;
        to.blendingEnabled = from.blendingState == MTL4BlendStateEnabled;
        to.sourceRGBBlendFactor = from.sourceRGBBlendFactor;
        to.destinationRGBBlendFactor = from.destinationRGBBlendFactor;
        to.rgbBlendOperation = from.rgbBlendOperation;
        to.sourceAlphaBlendFactor = from.sourceAlphaBlendFactor;
        to.destinationAlphaBlendFactor = from.destinationAlphaBlendFactor;
        to.alphaBlendOperation = from.alphaBlendOperation;
        to.writeMask = from.writeMask;
    }
    return [_device newRenderPipelineStateWithDescriptor:d error:error];
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)descriptor compilerTaskOptions:(MTL4CompilerTaskOptions *)options error:(NSError **)error {
    MTL4LibraryFunctionDescriptor *d = (MTL4LibraryFunctionDescriptor *)descriptor.computeFunctionDescriptor;
    id<MTLFunction> function = d.name ? [d.library newFunctionWithName:(NSString *)d.name] : nil;
    if (!function) {
        if (error) *error = [NSError errorWithDomain:@"OpenMetal" code:1 userInfo:@{NSLocalizedDescriptionKey : @"the descriptor names no function"}];
        return nil;
    }
    return [_device newComputePipelineStateWithFunction:function error:error];
}
@end

@implementation OM4CommandBuffer
- (void)writeTimestampIntoHeap:(id<MTL4CounterHeap>)heap atIndex:(NSUInteger)index {
    [self requireNoEncoder];
    OMRequire(om4_command_buffer_timestamp(_core, ((OM4CounterHeap *)heap)->_core, index));
}
- (void)resolveCounterHeap:(id<MTL4CounterHeap>)heap withRange:(NSRange)range intoBuffer:(MTL4BufferRange)into waitFence:(id<MTLFence>)wait updateFence:(id<MTLFence>)update {
    [self requireNoEncoder];
    if (wait || update) [NSException raise:NSInvalidArgumentException format:@"OpenMetal: fences are not supported when resolving a counter heap"];
    if (range.length > into.length / sizeof(uint64_t)) [NSException raise:NSRangeException format:@"OpenMetal: the results do not fit in the buffer range"];
    OMRequire(om4_command_buffer_resolve(_core, ((OM4CounterHeap *)heap)->_core, range.location, range.length, into.bufferAddress));
}
- (id<MTL4RenderCommandEncoder>)renderCommandEncoderWithDescriptor:(MTL4RenderPassDescriptor *)descriptor {
    [self requireNoEncoder];
    // the two pass descriptors have the same properties
    void *pass = OMMakePass((MTLRenderPassDescriptor *)(id)descriptor);
    OMBuffer *visibility = (OMBuffer *)descriptor.visibilityResultBuffer;
    if (visibility) {
        om_pass_visibility(pass, visibility->_core);
        @synchronized(OMPending()) {
            [OMAddressed() addObject:visibility];
        }
    }
    void *core = om4_render_new(_core, pass);
    om_pass_free(pass);
    if (!core) return nil;
    OM4Render *e = [OM4Render new];
    e->_core = core;
    e->_buffer = self;
    _encoder = e;
    return e;
}
- (void)requireNoEncoder {
    id open = _encoder;
    if (open && [open isOpen]) [NSException raise:NSInternalInconsistencyException format:@"OpenMetal: end the encoder first"];
}
- (void)beginCommandBufferWithAllocator:(id<MTL4CommandAllocator>)allocator {
    [self requireNoEncoder];
    OMRequire(om4_command_buffer_begin(_core, ((OM4Allocator *)allocator)->_core));
}
- (id<MTL4ComputeCommandEncoder>)computeCommandEncoder {
    [self requireNoEncoder];
    void *core = om4_encoder_new(_core);
    if (!core) return nil;
    OM4Encoder *e = [OM4Encoder new];
    e->_core = core;
    e->_buffer = self;
    _encoder = e;
    return e;
}
- (void)endCommandBuffer {
    [self requireNoEncoder];
    OMRequire(om4_command_buffer_end(_core));
}
- (void)dealloc { om4_command_buffer_free(_core); }
@end

@interface OM4Queue : NSObject <MTL4CommandQueue> {
  @public
    id<MTLDevice> _device;
    void *_deviceCore;
    void *_core;
    NSMutableArray *_residency;
}
@end
@implementation OM4Queue
// only free drawables are handed out, so there is nothing to wait for
- (void)waitForDrawable:(id<MTLDrawable>)drawable {}
- (void)signalDrawable:(id<MTLDrawable>)drawable {
    @synchronized(OMPending()) {
        om4_queue_signal_drawable(_deviceCore, _core, ((OMDrawable *)drawable)->_core);
        OMSettle();
        OMPullAddressed();
    }
}
- (void)commit:(const id<MTL4CommandBuffer> _Nonnull [_Nonnull])buffers count:(NSUInteger)count {
    NSMutableData *list = [NSMutableData dataWithLength:MAX(count, (NSUInteger)1) * sizeof(void *)];
    void **cores = list.mutableBytes;
    for (NSUInteger i = 0; i < count; i++) cores[i] = ((OM4CommandBuffer *)buffers[i])->_core;
    @synchronized(OMPending()) {
        for (OMCommandBuffer *p in OMPending()) [p push];
        OMPushAddressed();
        OMRequire(om4_queue_commit(_deviceCore, _core, cores, count));
        OMSettle();
        OMPullAddressed();
    }
}
- (void)event:(id<MTLEvent>)event value:(uint64_t)value wait:(bool)wait {
    @synchronized(OMPending()) {
        for (OMCommandBuffer *p in OMPending()) [p push];
        OMPushAddressed();
        om4_queue_event(_deviceCore, _core, ((OMEvent *)event)->_core, value, wait);
        OMSettle();
        OMPullAddressed();
    }
}
- (void)signalEvent:(id<MTLEvent>)event value:(uint64_t)value { [self event:event value:value wait:false]; }
- (void)waitForEvent:(id<MTLEvent>)event value:(uint64_t)value { [self event:event value:value wait:true]; }
- (void)addResidencySet:(id<MTLResidencySet>)set { [_residency addObject:set]; }
- (void)dealloc { om4_queue_free(_core); }
@end

@interface OMDevice : NSObject <MTLDevice> {
  @public
    void *_core;
}
@end
@implementation OMDevice
- (uint64_t)registryID { return 1; }
- (uint64_t)recommendedMaxWorkingSetSize { return NSProcessInfo.processInfo.physicalMemory / 2; }
// the families a program checks before it starts; not every feature of them is here yet
- (BOOL)supportsFamily:(MTLGPUFamily)family {
    return family == MTLGPUFamilyMac2 || (family >= MTLGPUFamilyCommon1 && family <= MTLGPUFamilyCommon3);
}
- (id<MTLCommandQueue>)newCommandQueueWithMaxCommandBufferCount:(NSUInteger)count { return [self newCommandQueue]; }
- (id<MTLBuffer>)newBufferWithBytesNoCopy:(void *)pointer length:(NSUInteger)length options:(MTLResourceOptions)options deallocator:(void (^)(void *, NSUInteger))deallocator {
    OMBuffer *b = (OMBuffer *)[self newBufferWithLength:length options:options];
    if (!b || !pointer) return nil;
    free(b->_contents);
    b->_contents = pointer;
    b->_borrowed = true;
    b->_deallocator = [deallocator copy];
    return b;
}
- (id<MTLLibrary>)newLibraryWithFile:(NSString *)path error:(NSError **)error {
    return [self newLibraryWithURL:[NSURL fileURLWithPath:path] error:error];
}
- (id<MTLLibrary>)newDefaultLibraryWithBundle:(NSBundle *)bundle error:(NSError **)error {
    NSURL *url = [bundle URLForResource:@"default" withExtension:@"metallib"];
    if (url) return [self newLibraryWithURL:url error:error];
    if (error) *error = [NSError errorWithDomain:@"OpenMetal" code:1 userInfo:@{NSLocalizedDescriptionKey : @"the bundle has no default.metallib"}];
    return nil;
}
- (id<MTLLibrary>)newLibraryWithSource:(NSString *)source options:(MTLCompileOptions *)options error:(NSError **)error {
    if (error) *error = [NSError errorWithDomain:@"OpenMetal" code:1 userInfo:@{NSLocalizedDescriptionKey : @"OpenMetal has no shader compiler yet: build a .metallib instead"}];
    return nil;
}
- (void)newLibraryWithSource:(NSString *)source options:(MTLCompileOptions *)options completionHandler:(MTLNewLibraryCompletionHandler)handler {
    NSError *error = nil;
    handler([self newLibraryWithSource:source options:options error:&error], error);
}
// pipelines are built at once, so the handlers run before these return
- (void)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor completionHandler:(MTLNewRenderPipelineStateCompletionHandler)handler {
    NSError *error = nil;
    handler([self newRenderPipelineStateWithDescriptor:descriptor error:&error], error);
}
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor options:(MTLPipelineOption)options reflection:(id __autoreleasing *)reflection error:(NSError **)error {
    if (reflection) *reflection = nil;
    return [self newRenderPipelineStateWithDescriptor:descriptor error:error];
}
- (void)newComputePipelineStateWithFunction:(id<MTLFunction>)function completionHandler:(MTLNewComputePipelineStateCompletionHandler)handler {
    NSError *error = nil;
    handler([self newComputePipelineStateWithFunction:function error:&error], error);
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithFunction:(id<MTLFunction>)function options:(MTLPipelineOption)options reflection:(id __autoreleasing *)reflection error:(NSError **)error {
    if (reflection) *reflection = nil;
    return [self newComputePipelineStateWithFunction:function error:error];
}
- (id<MTLIndirectCommandBuffer>)newIndirectCommandBufferWithDescriptor:(MTLIndirectCommandBufferDescriptor *)descriptor maxCommandCount:(NSUInteger)count options:(MTLResourceOptions)options {
    uint32_t binds[3] = {(uint32_t)descriptor.maxVertexBufferBindCount, (uint32_t)descriptor.maxFragmentBufferBindCount, (uint32_t)descriptor.maxKernelBufferBindCount};
    uint32_t flags = (descriptor.inheritPipelineState ? 1 : 0) | (descriptor.inheritBuffers ? 2 : 0);
    void *core = om_icb_new(_core, descriptor.commandTypes, flags, binds, count);
    if (!core) return nil;
    OMICB *i = [OMICB new];
    i->_core = core;
    i->_used = [NSMutableSet set];
    return i;
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor options:(MTLPipelineOption)options reflection:(id __autoreleasing *)reflection error:(NSError **)error {
    if (reflection) *reflection = nil;
    OMPipeline *p = (OMPipeline *)[self newComputePipelineStateWithFunction:(id<MTLFunction>)descriptor.computeFunction error:error];
    if (p) p->_label = [descriptor.label copy];
    return p;
}
- (BOOL)hasUnifiedMemory { return YES; }
- (BOOL)isLowPower { return NO; }
- (NSUInteger)maxBufferLength { return (NSUInteger)1 << 32; }
- (MTLSize)maxThreadsPerThreadgroup { return MTLSizeMake(1024, 1024, 64); }
- (BOOL)supportsTextureSampleCount:(NSUInteger)count { return count == 1 || count == 2 || count == 4; }
- (NSUInteger)minimumLinearTextureAlignmentForPixelFormat:(MTLPixelFormat)format { return 16; }
- (id<MTL4CounterHeap>)newCounterHeapWithDescriptor:(MTL4CounterHeapDescriptor *)descriptor error:(NSError **)error {
    void *core = descriptor.type == MTL4CounterHeapTypeTimestamp && descriptor.count > 0 ? om4_counter_heap_new(_core, descriptor.count) : NULL;
    if (!core) {
        if (error) *error = [NSError errorWithDomain:@"OpenMetal" code:1 userInfo:@{NSLocalizedDescriptionKey : @"only timestamp heaps of 1 to 4096 entries are supported"}];
        return nil;
    }
    OM4CounterHeap *h = [OM4CounterHeap new];
    h->_core = core;
    h->_count = descriptor.count;
    return h;
}
- (id<MTL4Compiler>)newCompilerWithDescriptor:(MTL4CompilerDescriptor *)descriptor error:(NSError **)error {
    OM4Compiler *c = [OM4Compiler new];
    c->_device = self;
    return c;
}
- (NSString *)name { return @"OpenMetal CPU"; }
- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options {
    if (options != MTLResourceStorageModeShared) return nil;
    void *core = om_buffer_new(_core, length);
    if (!core) return nil;
    OMBuffer *b = [OMBuffer new];
    b->_core = core;
    b->_length = length;
    b->_contents = calloc(1, length ? length : 1);
    return b->_contents ? b : nil;
}
- (id<MTLBuffer>)newBufferWithBytes:(const void *)pointer length:(NSUInteger)length options:(MTLResourceOptions)options {
    id<MTLBuffer> b = [self newBufferWithLength:length options:options];
    if (b) memcpy(b.contents, pointer, length);
    return b;
}
- (id<MTLLibrary>)newLibraryWithURL:(NSURL *)url error:(NSError **)error {
    NSData *data = [NSData dataWithContentsOfURL:url options:0 error:error];
    if (!data) return nil;
    return [self libraryWithBytes:data.bytes length:data.length error:error];
}
- (id<MTLLibrary>)newLibraryWithData:(dispatch_data_t)data error:(NSError **)error {
    NSMutableData *all = [NSMutableData data];
    dispatch_data_apply(data, ^bool(dispatch_data_t region, size_t offset, const void *bytes, size_t size) {
        [all appendBytes:bytes length:size];
        return true;
    });
    return [self libraryWithBytes:all.bytes length:all.length error:error];
}
- (id<MTLLibrary>)newDefaultLibrary {
    NSURL *url = [[NSBundle mainBundle] URLForResource:@"default" withExtension:@"metallib"];
    return url ? [self newLibraryWithURL:url error:NULL] : nil;
}
- (id<MTLLibrary>)libraryWithBytes:(const void *)bytes length:(NSUInteger)length error:(NSError **)error {
    void *core = om_library_new(_core, bytes, length);
    if (!core) {
        if (error) *error = OMError();
        return nil;
    }
    OMLibrary *l = [OMLibrary new];
    l->_core = core;
    return l;
}
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor {
    bool multisample = descriptor.textureType == MTLTextureType2DMultisample;
    bool combined = descriptor.pixelFormat == MTLPixelFormatDepth32Float_Stencil8;
    void *(^make)(MTLPixelFormat) = ^(MTLPixelFormat format) {
        return om_texture_new(self->_core, (uint32_t)format, (uint32_t)descriptor.width, (uint32_t)descriptor.height,
                              (uint32_t)OMLayers(descriptor), (uint32_t)descriptor.mipmapLevelCount,
                              multisample ? (uint32_t)descriptor.sampleCount : 1);
    };
    void *core = make(combined ? MTLPixelFormatDepth32Float : descriptor.pixelFormat);
    if (!core) return nil;
    OMTexture *t = OMMakeTexture(core, descriptor);
    if (combined && !(t->_stencilCore = make(MTLPixelFormatStencil8))) return nil;
    return t;
}
- (id<MTLSamplerState>)newSamplerStateWithDescriptor:(MTLSamplerDescriptor *)descriptor {
    // coordinates in texels are not supported
    if (!descriptor.normalizedCoordinates) return nil;
    void *core = om_sampler_new(_core, (uint32_t)descriptor.minFilter, (uint32_t)descriptor.magFilter,
                                (uint32_t)descriptor.sAddressMode, (uint32_t)descriptor.tAddressMode, (uint32_t)descriptor.mipFilter,
                                (uint32_t)descriptor.compareFunction, descriptor.lodMinClamp, descriptor.lodMaxClamp);
    if (!core) return nil;
    OMSampler *s = [OMSampler new];
    s->_core = core;
    return s;
}
- (id<MTLDepthStencilState>)newDepthStencilStateWithDescriptor:(MTLDepthStencilDescriptor *)descriptor {
    uint32_t front[6], back[6];
    MTLStencilDescriptor *f = descriptor.frontFaceStencil, *b = descriptor.backFaceStencil;
    void (^fill)(MTLStencilDescriptor *, uint32_t *) = ^(MTLStencilDescriptor *s, uint32_t *out) {
        out[0] = (uint32_t)s.stencilCompareFunction;
        out[1] = (uint32_t)s.stencilFailureOperation;
        out[2] = (uint32_t)s.depthFailureOperation;
        out[3] = (uint32_t)s.depthStencilPassOperation;
        out[4] = s.readMask;
        out[5] = s.writeMask;
    };
    if (f) fill(f, front);
    if (b) fill(b, back);
    void *core = om_depth_state_new(_core, (uint32_t)descriptor.depthCompareFunction, descriptor.isDepthWriteEnabled,
                                    f ? front : NULL, b ? back : NULL);
    if (!core) return nil;
    OMDepthState *s = [OMDepthState new];
    s->_core = core;
    return s;
}
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor error:(NSError **)error {
    OMFunction *vertex = (OMFunction *)descriptor.vertexFunction, *fragment = (OMFunction *)descriptor.fragmentFunction;
    if (!vertex || !fragment) {
        if (error) *error = [NSError errorWithDomain:@"OpenMetal" code:1 userInfo:@{NSLocalizedDescriptionKey : @"both a vertex and a fragment function are needed"}];
        return nil;
    }
    void *d = om_pipeline_desc_new(vertex->_core, fragment->_core);
    bool ok = true;
    for (uint32_t i = 0; ok && i < 8; i++) {
        MTLRenderPipelineColorAttachmentDescriptor *c = descriptor.colorAttachments[i];
        uint32_t state[8] = {c.isBlendingEnabled, (uint32_t)c.sourceRGBBlendFactor, (uint32_t)c.destinationRGBBlendFactor,
            (uint32_t)c.rgbBlendOperation, (uint32_t)c.sourceAlphaBlendFactor, (uint32_t)c.destinationAlphaBlendFactor,
            (uint32_t)c.alphaBlendOperation, (uint32_t)c.writeMask};
        ok = om_pipeline_desc_color(d, i, state);
    }
    MTLVertexDescriptor *v = descriptor.vertexDescriptor;
    for (uint32_t i = 0; ok && v && i < 31; i++) {
        MTLVertexAttributeDescriptor *a = v.attributes[i];
        if (a.format != MTLVertexFormatInvalid)
            ok = om_pipeline_desc_attribute(d, i, (uint32_t)a.format, a.offset, (uint32_t)a.bufferIndex);
        MTLVertexBufferLayoutDescriptor *l = v.layouts[i];
        if (ok && l.stride != 0)
            ok = om_pipeline_desc_layout(d, i, l.stride, (uint32_t)l.stepFunction, (uint32_t)l.stepRate);
    }
    om_pipeline_desc_samples(d, (uint32_t)descriptor.rasterSampleCount);
    void *core = ok ? om_render_pipeline_new(_core, d) : NULL;
    if (!core && error) *error = OMError();
    om_pipeline_desc_free(d);
    if (!core) return nil;
    OMRenderPipeline *p = [OMRenderPipeline new];
    p->_core = core;
    p->_label = [descriptor.label copy];
    return p;
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithFunction:(id<MTLFunction>)function error:(NSError **)error {
    void *core = om_pipeline_new(_core, ((OMFunction *)function)->_core);
    if (!core) {
        if (error) *error = OMError();
        return nil;
    }
    OMPipeline *p = [OMPipeline new];
    p->_core = core;
    return p;
}
- (id<MTLFence>)newFence {
    OMFence *f = [OMFence new];
    f->_core = om_fence_new(_core);
    return f;
}
- (id<MTLSharedEvent>)newSharedEvent {
    OMEvent *e = [OMEvent new];
    e->_core = om_event_new(_core);
    return e;
}
- (id<MTLEvent>)newEvent { return [self newSharedEvent]; }
- (id<MTLHeap>)newHeapWithDescriptor:(MTLHeapDescriptor *)descriptor {
    bool shared = descriptor.storageMode == MTLStorageModeShared;
    void *core = om_heap_new(_core, descriptor.size, shared);
    if (!core) return nil;
    OMHeap *h = [OMHeap new];
    h->_core = core;
    h->_size = descriptor.size;
    h->_shared = shared;
    return h;
}
- (id<MTLCommandQueue>)newCommandQueue {
    OMQueue *q = [OMQueue new];
    q->_core = om_queue_new(_core);
    q->_device = self;
    return q;
}
- (id<MTL4CommandQueue>)newMTL4CommandQueue {
    OM4Queue *q = [OM4Queue new];
    q->_device = self;
    q->_deviceCore = _core;
    q->_core = om4_queue_new(_core);
    q->_residency = [NSMutableArray array];
    return q;
}
- (id<MTL4CommandAllocator>)newCommandAllocator {
    OM4Allocator *a = [OM4Allocator new];
    a->_core = om4_allocator_new(_core);
    return a;
}
- (id<MTL4CommandBuffer>)newCommandBuffer {
    OM4CommandBuffer *c = [OM4CommandBuffer new];
    c->_core = om4_command_buffer_new(_core);
    return c;
}
- (id<MTL4ArgumentTable>)newArgumentTableWithDescriptor:(MTL4ArgumentTableDescriptor *)descriptor error:(NSError **)error {
    void *core = om4_table_new(_core, (uint32_t)descriptor.maxBufferBindCount);
    if (!core) {
        if (error) *error = OMError();
        return nil;
    }
    OM4ArgumentTable *t = [OM4ArgumentTable new];
    t->_core = core;
    return t;
}
- (id<MTLResidencySet>)newResidencySetWithDescriptor:(MTLResidencySetDescriptor *)descriptor error:(NSError **)error {
    OMResidencySet *s = [OMResidencySet new];
    s->_allocations = [NSMutableArray array];
    return s;
}
- (void)dealloc { om_device_free(_core); }
@end

// What a frame's handler holds on to: weakly, so that a frame never shown keeps no layer alive.
@interface OMScreen : NSObject {
  @public
    __weak CAMetalLayer *_layer;
}
@end
@implementation OMScreen
@end

static void OMShow(void *context, const uint8_t *bytes, size_t length, uint32_t width, uint32_t height) {
    @autoreleasepool {
        CAMetalLayer *layer = ((__bridge OMScreen *)context)->_layer;
        if (!layer) return;
        void (^handler)(const void *, NSUInteger, NSUInteger) = layer.frameHandler;
        if (handler) handler(bytes, width, height);
#ifndef OPENMETAL_NO_QUARTZCORE
        CGColorSpaceRef space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        CFDataRef data = CFDataCreate(NULL, bytes, (CFIndex)length);
        CGDataProviderRef provider = CGDataProviderCreateWithCFData(data);
        CGImageRef image = CGImageCreate(width, height, 8, 32, (size_t)width * 4, space,
                                         (CGBitmapInfo)kCGBitmapByteOrder32Little | (CGBitmapInfo)kCGImageAlphaNoneSkipFirst,
                                         provider, NULL, false, kCGRenderingIntentDefault);
        // this is usually the GPU thread, so the change needs a transaction of its own
        [CATransaction begin];
        [CATransaction setDisableActions:YES];
        layer.contents = (__bridge id)image;
        [CATransaction commit];
        [CATransaction flush];
        CGImageRelease(image);
        CGDataProviderRelease(provider);
        CFRelease(data);
        CGColorSpaceRelease(space);
#endif
    }
}
static void OMForgetScreen(void *context) { CFRelease(context); }

@implementation CAMetalLayer {
    void *_core; // made at the first drawable, and again after a change
}
#ifdef OPENMETAL_NO_QUARTZCORE
+ (instancetype)layer { return [self new]; }
#endif
- (instancetype)init {
    if ((self = [super init])) {
        _pixelFormat = MTLPixelFormatBGRA8Unorm;
        _framebufferOnly = YES;
        _maximumDrawableCount = 3;
    }
    return self;
}
- (void)forget {
    if (_core) om_layer_free(_core);
    _core = NULL;
}
- (void)setDevice:(id<MTLDevice>)device { _device = device; [self forget]; }
- (void)setPixelFormat:(MTLPixelFormat)format { _pixelFormat = format; [self forget]; }
- (void)setDrawableSize:(CGSize)size { _drawableSize = size; [self forget]; }
- (void)setMaximumDrawableCount:(NSUInteger)count { _maximumDrawableCount = count; [self forget]; }
- (id<CAMetalDrawable>)nextDrawable {
    if (!_core && _device)
        _core = om_layer_new(((OMDevice *)_device)->_core, (uint32_t)_pixelFormat, (uint32_t)_drawableSize.width,
                             (uint32_t)_drawableSize.height, _maximumDrawableCount);
    void *core = _core ? om_layer_next(_core) : NULL;
    if (!core) return nil;
    OMDrawable *d = [OMDrawable new];
    d->_core = core;
    d->_layer = self;
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:_pixelFormat
                                                                                  width:(NSUInteger)_drawableSize.width
                                                                                 height:(NSUInteger)_drawableSize.height
                                                                              mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget;
    d->_texture = OMMakeTexture(om_drawable_texture(core), td);
    if (_pixelFormat == MTLPixelFormatBGRA8Unorm || _pixelFormat == MTLPixelFormatBGRA8Unorm_sRGB) {
        OMScreen *screen = [OMScreen new];
        screen->_layer = self;
        om_drawable_on_presented(core, (void *)CFBridgingRetain(screen), OMShow, OMForgetScreen);
    }
    return d;
}
- (void)dealloc { [self forget]; }
@end

@implementation MTLCompileOptions
@end

NSArray<id<MTLDevice>> *MTLCopyAllDevices(void) {
    return [[NSArray alloc] initWithObjects:MTLCreateSystemDefaultDevice(), nil];
}

id<MTLDevice> MTLCreateSystemDefaultDevice(void) {
    OMDevice *d = [OMDevice new];
    d->_core = om_device_create();
    return d;
}
