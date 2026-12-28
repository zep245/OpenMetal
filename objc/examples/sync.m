// Shared events, fences, heaps, and cube and 2D array textures.
// It builds against Apple's Metal or OpenMetal without changes.
#import <Metal/Metal.h>

static void print(const char *name, const uint8_t *bytes, int count) {
    for (int i = 0; i < count; i++) printf("%s %d: %u\n", name, i, bytes[i]);
}

int main(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            fprintf(stderr, "no Metal device\n");
            return 2;
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLCommandQueue> other = [device newCommandQueue];
        id<MTLSharedEvent> event = [device newSharedEvent];
        id<MTLBuffer> source = [device newBufferWithLength:8 options:MTLResourceStorageModeShared];
        id<MTLBuffer> target = [device newBufferWithLength:8 options:MTLResourceStorageModeShared];

        // a copy that waits until the CPU has written its source
        id<MTLCommandBuffer> waiting = [queue commandBuffer];
        [waiting encodeWaitForEvent:event value:1];
        id<MTLBlitCommandEncoder> blit = [waiting blitCommandEncoder];
        [blit copyFromBuffer:source sourceOffset:0 toBuffer:target destinationOffset:0 size:8];
        [blit endEncoding];
        [waiting encodeSignalEvent:event value:2];
        [waiting commit];
        memset(source.contents, 7, 8);
        event.signaledValue = 1;
        [waiting waitUntilCompleted];
        print("after the CPU", target.contents, 8);
        printf("event %llu\n", (unsigned long long)event.signaledValue);

        // the same, let go by another command buffer
        id<MTLCommandBuffer> second = [queue commandBuffer];
        [second encodeWaitForEvent:event value:3];
        blit = [second blitCommandEncoder];
        [blit fillBuffer:target range:NSMakeRange(0, 4) value:9];
        [blit endEncoding];
        [second commit];
        id<MTLCommandBuffer> signal = [other commandBuffer];
        [signal encodeSignalEvent:event value:3];
        [signal commit];
        [second waitUntilCompleted];
        print("after another", target.contents, 8);

        // two encoders ordered by a fence, on a buffer from a heap
        MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
        hd.size = 4096;
        hd.storageMode = MTLStorageModeShared;
        id<MTLHeap> heap = [device newHeapWithDescriptor:hd];
        id<MTLBuffer> scratch = [heap newBufferWithLength:8 options:MTLResourceStorageModeShared];
        id<MTLFence> fence = [device newFence];
        id<MTLCommandBuffer> commands = [queue commandBuffer];
        blit = [commands blitCommandEncoder];
        [blit fillBuffer:scratch range:NSMakeRange(0, 8) value:5];
        [blit updateFence:fence];
        [blit endEncoding];
        blit = [commands blitCommandEncoder];
        [blit waitForFence:fence];
        [blit copyFromBuffer:scratch sourceOffset:0 toBuffer:target destinationOffset:0 size:8];
        [blit endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        if (commands.status != MTLCommandBufferStatusCompleted) return 1;
        print("through the heap", target.contents, 8);

        // one image of a cube map and of an array, written by the CPU and read by a blit
        MTLTextureDescriptor *cd = [MTLTextureDescriptor textureCubeDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm size:2 mipmapped:NO];
        MTLTextureDescriptor *ad = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:2 height:2 mipmapped:NO];
        ad.textureType = MTLTextureType2DArray;
        ad.arrayLength = 3;
        id<MTLTexture> textures[2] = {[device newTextureWithDescriptor:cd], [device newTextureWithDescriptor:ad]};
        NSUInteger slices[2] = {4, 2};
        for (int t = 0; t < 2; t++) {
            uint8_t pixels[16], back[16];
            for (int i = 0; i < 16; i++) pixels[i] = (uint8_t)(t * 100 + i);
            MTLRegion all = MTLRegionMake2D(0, 0, 2, 2);
            [textures[t] replaceRegion:all mipmapLevel:0 slice:slices[t] withBytes:pixels bytesPerRow:8 bytesPerImage:16];
            [textures[t] getBytes:back bytesPerRow:8 bytesPerImage:16 fromRegion:all mipmapLevel:0 slice:slices[t]];
            print("slice", back, 16);
            id<MTLBuffer> copied = [device newBufferWithLength:16 options:MTLResourceStorageModeShared];
            commands = [queue commandBuffer];
            blit = [commands blitCommandEncoder];
            [blit copyFromTexture:textures[t] sourceSlice:slices[t] sourceLevel:0 sourceOrigin:(MTLOrigin){0, 0, 0}
                       sourceSize:MTLSizeMake(2, 2, 1) toBuffer:copied destinationOffset:0 destinationBytesPerRow:8 destinationBytesPerImage:16];
            [blit endEncoding];
            [commands commit];
            [commands waitUntilCompleted];
            if (commands.status != MTLCommandBufferStatusCompleted) return 1;
            print("blit", copied.contents, 16);
        }
    }
    return 0;
}
