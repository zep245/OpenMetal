// The Metal classes, on top of the OpenMetal core (see src/ffi.rs). Build with ARC.
//
// Shared buffers: `contents` is memory owned here. It is copied into the core when a command
// buffer that uses it is committed, and copied back when that command buffer has run. So unlike
// Apple's Metal, the CPU must not change a buffer between encoding work and `commit` expecting
// an older value, and it sees results only after `commit` returns.
#import <Metal/Metal.h>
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
extern bool om_command_buffer_commit(const void *);
extern void *om_encoder_new(const void *);
extern void om_encoder_set_pipeline(void *, const void *);
extern bool om_encoder_set_buffer(void *, const void *, size_t, uint32_t);
extern bool om_encoder_set_bytes(void *, const void *, size_t, uint32_t);
extern bool om_encoder_dispatch(void *, const uint64_t *, const uint64_t *, bool);
extern void om_encoder_end(void *);

extern void *om_texture_new(const void *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
extern bool om_blit_buffer_to_texture(void *, const void *, size_t, size_t, const void *, const uint32_t *);
extern bool om_blit_texture_to_buffer(void *, const void *, const uint32_t *, const void *, size_t, size_t);
extern bool om_blit_texture(void *, const void *, const void *);
extern bool om_blit_mipmaps(void *, const void *);
extern void om_pipeline_desc_samples(void *, uint32_t);
extern void om_pass_resolve(void *, uint32_t, const void *);
extern void om_pass_visibility(void *, const void *);
extern bool om_render_set_visibility(void *, uint32_t, size_t);
extern void om_render_set_fill_mode(void *, uint32_t);
extern void om_render_set_depth_clip(void *, uint32_t);
extern void om_render_set_depth_bias(void *, float, float, float);
extern void om_texture_free(void *);
extern bool om_texture_write(const void *, uint32_t, const void *, size_t);
extern bool om_texture_read(const void *, uint32_t, void *, size_t);
extern bool om_encoder_set_texture(void *, const void *, uint32_t);
extern bool om_encoder_set_threadgroup_memory(void *, size_t, uint32_t);
extern void *om_blit_new(const void *);
extern bool om_blit_copy(void *, const void *, size_t, const void *, size_t, size_t);
extern bool om_blit_fill(void *, const void *, size_t, size_t, uint8_t);
extern void om_blit_end(void *);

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
- (instancetype)init {
    if ((self = [super init])) {
        _textureType = MTLTextureType2D;
        _mipmapLevelCount = 1;
        _sampleCount = 1;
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
extern void *om_sampler_new(const void *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
extern void om_sampler_free(void *);
extern void *om_render_new(const void *, const void *);
extern void om_render_set_pipeline(void *, const void *);
extern bool om_render_set_buffer(void *, const void *, size_t, uint32_t, bool);
extern bool om_render_set_texture(void *, const void *, uint32_t);
extern bool om_render_set_sampler(void *, const void *, uint32_t);
extern bool om_render_draw(void *, uint32_t, uint32_t, uint32_t);
extern void om_render_end(void *);

@implementation MTLSamplerDescriptor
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
- (instancetype)init {
    if ((self = [super init])) _colorAttachments = [MTLRenderPipelineColorAttachmentDescriptorArray new];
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

static NSError *OMError(void) {
    NSString *text = [NSString stringWithUTF8String:om_last_error()] ?: @"unknown error";
    return [NSError errorWithDomain:@"OpenMetal" code:1 userInfo:@{NSLocalizedDescriptionKey : text}];
}

// Wrong API use stops the program, as Metal's validation does.
static void OMRequire(bool ok) {
    if (!ok) [NSException raise:NSInvalidArgumentException format:@"OpenMetal: %s", om_last_error()];
}

@interface OMBuffer : NSObject <MTLBuffer> {
  @public
    void *_core;
    void *_contents;
    NSUInteger _length;
}
@end
@implementation OMBuffer
@synthesize label = _label;
- (NSUInteger)length { return _length; }
- (void *)contents { return _contents; }
- (void)dealloc {
    om_buffer_free(_core);
    free(_contents);
}
@end

@interface OMTexture : NSObject <MTLTexture> {
  @public
    void *_core;
    NSUInteger _width, _height, _bytesPerPixel, _mipmapLevelCount, _sampleCount;
    MTLPixelFormat _pixelFormat;
}
@end
@implementation OMTexture
@synthesize label = _label;
- (NSUInteger)width { return _width; }
- (NSUInteger)height { return _height; }
- (NSUInteger)mipmapLevelCount { return _mipmapLevelCount; }
- (NSUInteger)sampleCount { return _sampleCount; }
- (MTLPixelFormat)pixelFormat { return _pixelFormat; }
// The core moves whole images, so a region is copied through a full-size one.
- (void)copyRegion:(MTLRegion)region bytes:(uint8_t *)bytes bytesPerRow:(NSUInteger)bytesPerRow level:(NSUInteger)level write:(bool)write {
    NSUInteger x = region.origin.x, y = region.origin.y, w = region.size.width, h = region.size.height;
    NSUInteger width = MAX((NSUInteger)1, _width >> level), height = MAX((NSUInteger)1, _height >> level);
    if (level >= _mipmapLevelCount || region.origin.z != 0 || region.size.depth != 1 || x > width || w > width - x || y > height || h > height - y)
        [NSException raise:NSInvalidArgumentException format:@"OpenMetal: the region is outside the texture"];
    size_t row = width * _bytesPerPixel;
    NSMutableData *image = [NSMutableData dataWithLength:row * height];
    uint8_t *all = image.mutableBytes;
    OMRequire(om_texture_read(_core, (uint32_t)level, all, image.length));
    for (NSUInteger i = 0; i < h; i++) {
        uint8_t *inside = all + (y + i) * row + x * _bytesPerPixel;
        if (write) memcpy(inside, bytes + i * bytesPerRow, w * _bytesPerPixel);
        else memcpy(bytes + i * bytesPerRow, inside, w * _bytesPerPixel);
    }
    if (write) OMRequire(om_texture_write(_core, (uint32_t)level, all, image.length));
}
- (void)replaceRegion:(MTLRegion)region mipmapLevel:(NSUInteger)level withBytes:(const void *)pixelBytes bytesPerRow:(NSUInteger)bytesPerRow {
    [self copyRegion:region bytes:(uint8_t *)pixelBytes bytesPerRow:bytesPerRow level:level write:true];
}
- (void)getBytes:(void *)pixelBytes bytesPerRow:(NSUInteger)bytesPerRow fromRegion:(MTLRegion)region mipmapLevel:(NSUInteger)level {
    [self copyRegion:region bytes:pixelBytes bytesPerRow:bytesPerRow level:level write:false];
}
- (void)dealloc { om_texture_free(_core); }
@end

@interface OMFunction : NSObject <MTLFunction> {
  @public
    void *_core;
    NSString *_name;
}
@end
@implementation OMFunction
- (NSString *)name { return _name; }
- (void)dealloc { om_function_free(_core); }
@end

@interface OMLibrary : NSObject <MTLLibrary> {
  @public
    void *_core;
}
@end
@implementation OMLibrary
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
    void *_core;
}
@end
@implementation OMPipeline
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
    void *_core;
}
@end
@implementation OMRenderPipeline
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
    void *_core;
    NSMutableSet<OMBuffer *> *_used;
    NSMutableArray<MTLCommandBufferHandler> *_handlers;
    MTLCommandBufferStatus _status;
    NSError *_error;
}
@end

@interface OMEncoder : NSObject <MTLComputeCommandEncoder> {
  @public
    void *_core;
    OMCommandBuffer *_buffer;
}
@end
@implementation OMEncoder
@synthesize label = _label;
- (void)setComputePipelineState:(id<MTLComputePipelineState>)state {
    om_encoder_set_pipeline(_core, ((OMPipeline *)state)->_core);
}
- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    OMBuffer *b = (OMBuffer *)buffer;
    OMRequire(om_encoder_set_buffer(_core, b ? b->_core : NULL, offset, (uint32_t)index));
    if (b) [_buffer->_used addObject:b];
}
- (void)setBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    OMRequire(om_encoder_set_bytes(_core, bytes, length, (uint32_t)index));
}
- (void)setTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index {
    OMTexture *t = (OMTexture *)texture;
    OMRequire(om_encoder_set_texture(_core, t ? t->_core : NULL, (uint32_t)index));
}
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
    if (slice != 0 || size.depth != 1 || origin.z != 0) [NSException raise:NSInvalidArgumentException format:@"OpenMetal: only 2D textures are supported"];
    OMBuffer *b = (OMBuffer *)sourceBuffer;
    uint32_t region[5] = {(uint32_t)origin.x, (uint32_t)origin.y, (uint32_t)size.width, (uint32_t)size.height, (uint32_t)level};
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
    if (slice != 0 || size.depth != 1 || origin.z != 0) [NSException raise:NSInvalidArgumentException format:@"OpenMetal: only 2D textures are supported"];
    OMBuffer *b = (OMBuffer *)destinationBuffer;
    uint32_t region[5] = {(uint32_t)origin.x, (uint32_t)origin.y, (uint32_t)size.width, (uint32_t)size.height, (uint32_t)level};
    OMRequire(om_blit_texture_to_buffer(_core, ((OMTexture *)sourceTexture)->_core, region, b->_core, destinationOffset, destinationBytesPerRow));
    [_buffer->_used addObject:b];
}
- (void)copyFromTexture:(id<MTLTexture>)sourceTexture toTexture:(id<MTLTexture>)destinationTexture {
    OMRequire(om_blit_texture(_core, ((OMTexture *)sourceTexture)->_core, ((OMTexture *)destinationTexture)->_core));
}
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
    void *_core;
    OMCommandBuffer *_buffer;
}
@end
@implementation OMRender
@synthesize label = _label;
- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)state {
    om_render_set_pipeline(_core, ((OMRenderPipeline *)state)->_core);
}
- (void)bind:(id<MTLBuffer>)buffer offset:(NSUInteger)offset index:(NSUInteger)index fragment:(bool)fragment {
    OMBuffer *b = (OMBuffer *)buffer;
    OMRequire(om_render_set_buffer(_core, b->_core, offset, (uint32_t)index, fragment));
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

@implementation OMCommandBuffer
@synthesize label = _label;
- (MTLCommandBufferStatus)status { return _status; }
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
    }
    MTLRenderPassStencilAttachmentDescriptor *stencil = descriptor.stencilAttachment;
    if (stencil.texture) {
        uint8_t clear = (uint8_t)stencil.clearStencil;
        om_pass_stencil(pass, ((OMTexture *)stencil.texture)->_core, stencil.loadAction == MTLLoadActionClear ? &clear : NULL);
    }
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
- (void)commit {
    for (OMBuffer *b in _used) OMRequire(om_buffer_write(b->_core, b->_contents, b->_length));
    bool ok = om_command_buffer_commit(_core);
    if (!ok) _error = OMError();
    for (OMBuffer *b in _used) OMRequire(om_buffer_read(b->_core, b->_contents, b->_length));
    _status = ok ? MTLCommandBufferStatusCompleted : MTLCommandBufferStatusError;
    for (MTLCommandBufferHandler handler in _handlers) handler(self);
    [_handlers removeAllObjects];
}
- (void)waitUntilCompleted {
    // the CPU device has finished by the time `commit` returns
}
- (void)dealloc { om_command_buffer_free(_core); }
@end

@interface OMQueue : NSObject <MTLCommandQueue> {
  @public
    id<MTLDevice> _device;
    void *_core;
}
@end
@implementation OMQueue
@synthesize label = _label;
- (id<MTLCommandBuffer>)commandBuffer {
    OMCommandBuffer *cb = [OMCommandBuffer new];
    cb->_core = om_command_buffer_new(_core);
    cb->_device = _device;
    cb->_used = [NSMutableSet set];
    cb->_handlers = [NSMutableArray array];
    return cb;
}
- (void)dealloc { om_queue_free(_core); }
@end

@interface OMDevice : NSObject <MTLDevice> {
  @public
    void *_core;
}
@end
@implementation OMDevice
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
    void *core = om_texture_new(_core, (uint32_t)descriptor.pixelFormat, (uint32_t)descriptor.width, (uint32_t)descriptor.height,
                                (uint32_t)descriptor.mipmapLevelCount, multisample ? (uint32_t)descriptor.sampleCount : 1);
    if (!core) return nil;
    OMTexture *t = [OMTexture new];
    t->_core = core;
    t->_width = descriptor.width;
    t->_height = descriptor.height;
    t->_mipmapLevelCount = descriptor.mipmapLevelCount;
    t->_sampleCount = multisample ? descriptor.sampleCount : 1;
    t->_pixelFormat = descriptor.pixelFormat;
    switch (descriptor.pixelFormat) {
        case MTLPixelFormatR8Unorm:
        case MTLPixelFormatStencil8: t->_bytesPerPixel = 1; break;
        case MTLPixelFormatDepth32Float: t->_bytesPerPixel = 4; break;
        case MTLPixelFormatRGBA16Float: t->_bytesPerPixel = 8; break;
        case MTLPixelFormatRGBA32Float: t->_bytesPerPixel = 16; break;
        default: t->_bytesPerPixel = 4; break;
    }
    return t;
}
- (id<MTLSamplerState>)newSamplerStateWithDescriptor:(MTLSamplerDescriptor *)descriptor {
    void *core = om_sampler_new(_core, (uint32_t)descriptor.minFilter, (uint32_t)descriptor.magFilter,
                                (uint32_t)descriptor.sAddressMode, (uint32_t)descriptor.tAddressMode, (uint32_t)descriptor.mipFilter);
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
- (id<MTLCommandQueue>)newCommandQueue {
    OMQueue *q = [OMQueue new];
    q->_core = om_queue_new(_core);
    q->_device = self;
    return q;
}
- (void)dealloc { om_device_free(_core); }
@end

id<MTLDevice> MTLCreateSystemDefaultDevice(void) {
    OMDevice *d = [OMDevice new];
    d->_core = om_device_create();
    return d;
}
