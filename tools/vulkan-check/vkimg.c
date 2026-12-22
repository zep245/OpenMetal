// Minimal Vulkan runner for a compute kernel that reads one RGBA32F image (set 1, binding 0,
// sampled) and writes another (set 1, binding 1, storage). Used by run.py to compare the
// translated texture code with the CPU backend.
// usage: vkimg shader.spv entry gx gy gz lx ly lz width height src.bin dst.bin
// Both files hold width*height RGBA float pixels; the result is written to <dst.bin>.vkout.
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#define CK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "%s:%d: Vulkan error %d in %s\n", __FILE__, __LINE__, r_, #x); exit(2); } } while (0)

static uint8_t *readfile(const char *p, size_t *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", p); exit(2); }
    fseek(f, 0, SEEK_END); long len = ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t *b = malloc(len > 0 ? len : 1);
    if (fread(b, 1, len, f) != (size_t)len) exit(2);
    fclose(f); *n = len; return b;
}

static VkPhysicalDeviceMemoryProperties mp;
static VkDevice dev;

static uint32_t find_type(uint32_t bits, VkMemoryPropertyFlags want) {
    for (uint32_t t = 0; t < mp.memoryTypeCount; t++)
        if ((bits & (1u << t)) && (mp.memoryTypes[t].propertyFlags & want) == want) return t;
    fprintf(stderr, "no suitable memory type\n"); exit(2);
}

static void make_buffer(size_t size, VkBuffer *b, VkDeviceMemory *m, void **map) {
    VkBufferCreateInfo bci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, 0, 0, size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE };
    CK(vkCreateBuffer(dev, &bci, 0, b));
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, *b, &mr);
    VkMemoryAllocateInfo mai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, 0, mr.size, find_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) };
    CK(vkAllocateMemory(dev, &mai, 0, m));
    CK(vkBindBufferMemory(dev, *b, *m, 0));
    CK(vkMapMemory(dev, *m, 0, VK_WHOLE_SIZE, 0, map));
}

static void make_image(uint32_t w, uint32_t h, VkImageUsageFlags usage, VkImage *img, VkImageView *view) {
    VkImageCreateInfo ici = { VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
    ici.imageType = VK_IMAGE_TYPE_2D; ici.format = VK_FORMAT_R32G32B32A32_SFLOAT;
    ici.extent = (VkExtent3D){ w, h, 1 }; ici.mipLevels = 1; ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT; ici.tiling = VK_IMAGE_TILING_OPTIMAL; ici.usage = usage;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE; ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    CK(vkCreateImage(dev, &ici, 0, img));
    VkMemoryRequirements mr; vkGetImageMemoryRequirements(dev, *img, &mr);
    VkMemoryAllocateInfo mai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, 0, mr.size, find_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) };
    VkDeviceMemory mem; CK(vkAllocateMemory(dev, &mai, 0, &mem));
    CK(vkBindImageMemory(dev, *img, mem, 0));
    VkImageViewCreateInfo vci = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
    vci.image = *img; vci.viewType = VK_IMAGE_VIEW_TYPE_2D; vci.format = ici.format;
    vci.subresourceRange = (VkImageSubresourceRange){ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    CK(vkCreateImageView(dev, &vci, 0, view));
}

static void barrier(VkCommandBuffer cb, VkImage img, VkImageLayout from, VkImageLayout to, VkAccessFlags sa, VkAccessFlags da, VkPipelineStageFlags ss, VkPipelineStageFlags ds) {
    VkImageMemoryBarrier b = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
    b.srcAccessMask = sa; b.dstAccessMask = da; b.oldLayout = from; b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED; b.image = img;
    b.subresourceRange = (VkImageSubresourceRange){ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    vkCmdPipelineBarrier(cb, ss, ds, 0, 0, 0, 0, 0, 1, &b);
}

int main(int argc, char **argv) {
    if (argc != 13) { fprintf(stderr, "usage: vkimg shader.spv entry gx gy gz lx ly lz width height src.bin dst.bin\n"); return 2; }
    size_t spv_size; uint8_t *spv = readfile(argv[1], &spv_size);
    const char *entry = argv[2];
    uint32_t g[3] = { atoi(argv[3]), atoi(argv[4]), atoi(argv[5]) };
    uint32_t l[3] = { atoi(argv[6]), atoi(argv[7]), atoi(argv[8]) };
    uint32_t W = atoi(argv[9]), H = atoi(argv[10]);
    const char *dstpath = argv[12];
    size_t bytes = (size_t)W * H * 16, n;
    uint8_t *srcdata = readfile(argv[11], &n);
    if (n < bytes) { fprintf(stderr, "source file too small\n"); return 2; }

    VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO, 0, "vkimg", 1, "none", 1, VK_API_VERSION_1_1 };
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, 0, 0, &app };
    VkInstance inst; CK(vkCreateInstance(&ici, 0, &inst));
    uint32_t np = 1; VkPhysicalDevice pd;
    VkResult r = vkEnumeratePhysicalDevices(inst, &np, &pd);
    if ((r != VK_SUCCESS && r != VK_INCOMPLETE) || np == 0) { fprintf(stderr, "no Vulkan device\n"); return 2; }
    uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, 0);
    VkQueueFamilyProperties *qp = malloc(nq * sizeof *qp); vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qp);
    uint32_t qf = 0; for (uint32_t i = 0; i < nq; i++) if (qp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf = i; break; }
    float prio = 1.0f;
    VkDeviceQueueCreateInfo dqci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, 0, 0, qf, 1, &prio };
    VkPhysicalDeviceFeatures feat; memset(&feat, 0, sizeof feat); feat.shaderStorageImageWriteWithoutFormat = VK_TRUE;
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, 0, 0, 1, &dqci };
    dci.pEnabledFeatures = &feat;
    CK(vkCreateDevice(pd, &dci, 0, &dev));
    VkQueue q; vkGetDeviceQueue(dev, qf, 0, &q);
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);

    VkBuffer sb, db; VkDeviceMemory sm_, dm_; void *smap, *dmap;
    make_buffer(bytes, &sb, &sm_, &smap); make_buffer(bytes, &db, &dm_, &dmap);
    memcpy(smap, srcdata, bytes); memset(dmap, 0, bytes);
    VkImage simg, dimg; VkImageView sview, dview;
    make_image(W, H, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, &simg, &sview);
    make_image(W, H, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, &dimg, &dview);

    // set 0 is empty, set 1 holds the two images
    VkDescriptorSetLayoutCreateInfo empty = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    VkDescriptorSetLayout dsl0; CK(vkCreateDescriptorSetLayout(dev, &empty, 0, &dsl0));
    VkDescriptorSetLayoutBinding lb[2] = {
        { 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT },
        { 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT } };
    VkDescriptorSetLayoutCreateInfo dslci = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, 0, 0, 2, lb };
    VkDescriptorSetLayout dsl1; CK(vkCreateDescriptorSetLayout(dev, &dslci, 0, &dsl1));
    VkDescriptorSetLayout dsls[2] = { dsl0, dsl1 };
    VkPipelineLayoutCreateInfo plci = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, 0, 0, 2, dsls };
    VkPipelineLayout pl; CK(vkCreatePipelineLayout(dev, &plci, 0, &pl));

    VkShaderModuleCreateInfo smci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, 0, 0, spv_size, (const uint32_t *)spv };
    VkShaderModule sm; CK(vkCreateShaderModule(dev, &smci, 0, &sm));
    VkSpecializationMapEntry me[3] = { {0, 0, 4}, {1, 4, 4}, {2, 8, 4} };
    VkSpecializationInfo si = { 3, me, sizeof l, l };
    VkComputePipelineCreateInfo cpci = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    cpci.stage = (VkPipelineShaderStageCreateInfo){ VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, 0, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, entry, &si };
    cpci.layout = pl;
    VkPipeline pipe; CK(vkCreateComputePipelines(dev, 0, 1, &cpci, 0, &pipe));

    VkDescriptorPoolSize ps[2] = { { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1 }, { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1 } };
    VkDescriptorPoolCreateInfo dpci = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, 0, 0, 1, 2, ps };
    VkDescriptorPool dp; CK(vkCreateDescriptorPool(dev, &dpci, 0, &dp));
    VkDescriptorSetAllocateInfo dsai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, 0, dp, 1, &dsl1 };
    VkDescriptorSet ds; CK(vkAllocateDescriptorSets(dev, &dsai, &ds));
    VkDescriptorImageInfo ii[2] = { { 0, sview, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL }, { 0, dview, VK_IMAGE_LAYOUT_GENERAL } };
    VkWriteDescriptorSet w[2] = {
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, 0, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &ii[0] },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, 0, ds, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ii[1] } };
    vkUpdateDescriptorSets(dev, 2, w, 0, 0);

    VkCommandPoolCreateInfo cpi = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, 0, 0, qf };
    VkCommandPool cp; CK(vkCreateCommandPool(dev, &cpi, 0, &cp));
    VkCommandBufferAllocateInfo cbai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, 0, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1 };
    VkCommandBuffer cb; CK(vkAllocateCommandBuffers(dev, &cbai, &cb));
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    CK(vkBeginCommandBuffer(cb, &bi));
    VkBufferImageCopy reg = { 0, 0, 0, { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }, { 0, 0, 0 }, { W, H, 1 } };
    barrier(cb, simg, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    vkCmdCopyBufferToImage(cb, sb, simg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &reg);
    barrier(cb, simg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    barrier(cb, dimg, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 1, 1, &ds, 0, 0);
    vkCmdDispatch(cb, g[0], g[1], g[2]);
    barrier(cb, dimg, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    vkCmdCopyImageToBuffer(cb, dimg, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, db, 1, &reg);
    CK(vkEndCommandBuffer(cb));
    VkSubmitInfo sub = { VK_STRUCTURE_TYPE_SUBMIT_INFO, 0, 0, 0, 0, 1, &cb };
    CK(vkQueueSubmit(q, 1, &sub, 0)); CK(vkQueueWaitIdle(q));

    char out[4096]; snprintf(out, sizeof out, "%s.vkout", dstpath);
    FILE *f = fopen(out, "wb"); fwrite(dmap, 1, bytes, f); fclose(f);
    return 0;
}
