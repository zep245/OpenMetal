// Minimal Vulkan compute runner for differential testing.
// usage: vkrun shader.spv entry gx gy gz lx ly lz  binding:file [binding:file ...]
// Each file is uploaded to a storage buffer at that binding; results are written to <file>.vkout.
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

typedef struct { uint32_t binding; const char *path; size_t size; VkBuffer buf; VkDeviceMemory mem; void *map; } Buf;

int main(int argc, char **argv) {
    if (argc < 10) { fprintf(stderr, "usage: vkrun shader.spv entry gx gy gz lx ly lz binding:file...\n"); return 2; }
    size_t spv_size; uint8_t *spv = readfile(argv[1], &spv_size);
    const char *entry = argv[2];
    uint32_t g[3] = { atoi(argv[3]), atoi(argv[4]), atoi(argv[5]) };
    uint32_t l[3] = { atoi(argv[6]), atoi(argv[7]), atoi(argv[8]) };
    int nbuf = argc - 9;
    Buf *bufs = calloc(nbuf, sizeof(Buf));
    for (int i = 0; i < nbuf; i++) {
        char *c = strchr(argv[9 + i], ':');
        *c = 0; bufs[i].binding = atoi(argv[9 + i]); bufs[i].path = c + 1;
    }

    VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO, 0, "vkrun", 1, "none", 1, VK_API_VERSION_1_1 };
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
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, 0, 0, 1, &dqci };
    VkDevice dev; CK(vkCreateDevice(pd, &dci, 0, &dev));
    VkQueue q; vkGetDeviceQueue(dev, qf, 0, &q);
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);

    for (int i = 0; i < nbuf; i++) {
        size_t n; uint8_t *data = readfile(bufs[i].path, &n);
        bufs[i].size = n < 16 ? 16 : n;
        VkBufferCreateInfo bci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, 0, 0, bufs[i].size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE };
        CK(vkCreateBuffer(dev, &bci, 0, &bufs[i].buf));
        VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, bufs[i].buf, &mr);
        uint32_t mt = 0xffffffff;
        for (uint32_t t = 0; t < mp.memoryTypeCount; t++)
            if ((mr.memoryTypeBits & (1u << t)) && (mp.memoryTypes[t].propertyFlags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) == (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) { mt = t; break; }
        if (mt == 0xffffffff) { fprintf(stderr, "no host visible memory\n"); return 2; }
        VkMemoryAllocateInfo mai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, 0, mr.size, mt };
        CK(vkAllocateMemory(dev, &mai, 0, &bufs[i].mem));
        CK(vkBindBufferMemory(dev, bufs[i].buf, bufs[i].mem, 0));
        CK(vkMapMemory(dev, bufs[i].mem, 0, VK_WHOLE_SIZE, 0, &bufs[i].map));
        memset(bufs[i].map, 0, bufs[i].size); memcpy(bufs[i].map, data, n);
    }

    VkDescriptorSetLayoutBinding *lb = calloc(nbuf, sizeof *lb);
    for (int i = 0; i < nbuf; i++) { lb[i].binding = bufs[i].binding; lb[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; lb[i].descriptorCount = 1; lb[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; }
    VkDescriptorSetLayoutCreateInfo dslci = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, 0, 0, nbuf, lb };
    VkDescriptorSetLayout dsl; CK(vkCreateDescriptorSetLayout(dev, &dslci, 0, &dsl));
    VkPipelineLayoutCreateInfo plci = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, 0, 0, 1, &dsl };
    VkPipelineLayout pl; CK(vkCreatePipelineLayout(dev, &plci, 0, &pl));

    VkShaderModuleCreateInfo smci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, 0, 0, spv_size, (const uint32_t *)spv };
    VkShaderModule sm; CK(vkCreateShaderModule(dev, &smci, 0, &sm));
    VkSpecializationMapEntry me[3] = { {0, 0, 4}, {1, 4, 4}, {2, 8, 4} };
    VkSpecializationInfo si = { 3, me, sizeof l, l };
    VkComputePipelineCreateInfo cpci = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    cpci.stage = (VkPipelineShaderStageCreateInfo){ VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, 0, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, entry, &si };
    cpci.layout = pl;
    VkPipeline pipe; CK(vkCreateComputePipelines(dev, 0, 1, &cpci, 0, &pipe));

    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nbuf };
    VkDescriptorPoolCreateInfo dpci = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, 0, 0, 1, 1, &ps };
    VkDescriptorPool dp; CK(vkCreateDescriptorPool(dev, &dpci, 0, &dp));
    VkDescriptorSetAllocateInfo dsai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, 0, dp, 1, &dsl };
    VkDescriptorSet ds; CK(vkAllocateDescriptorSets(dev, &dsai, &ds));
    VkDescriptorBufferInfo *dbi = calloc(nbuf, sizeof *dbi); VkWriteDescriptorSet *w = calloc(nbuf, sizeof *w);
    for (int i = 0; i < nbuf; i++) {
        dbi[i] = (VkDescriptorBufferInfo){ bufs[i].buf, 0, VK_WHOLE_SIZE };
        w[i] = (VkWriteDescriptorSet){ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, 0, ds, bufs[i].binding, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0, &dbi[i] };
    }
    vkUpdateDescriptorSets(dev, nbuf, w, 0, 0);

    VkCommandPoolCreateInfo cpi = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, 0, 0, qf };
    VkCommandPool cp; CK(vkCreateCommandPool(dev, &cpi, 0, &cp));
    VkCommandBufferAllocateInfo cbai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, 0, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1 };
    VkCommandBuffer cb; CK(vkAllocateCommandBuffers(dev, &cbai, &cb));
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    CK(vkBeginCommandBuffer(cb, &bi));
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, 0);
    vkCmdDispatch(cb, g[0], g[1], g[2]);
    CK(vkEndCommandBuffer(cb));
    VkSubmitInfo sub = { VK_STRUCTURE_TYPE_SUBMIT_INFO, 0, 0, 0, 0, 1, &cb };
    CK(vkQueueSubmit(q, 1, &sub, 0)); CK(vkQueueWaitIdle(q));

    for (int i = 0; i < nbuf; i++) {
        char out[4096]; snprintf(out, sizeof out, "%s.vkout", bufs[i].path);
        FILE *f = fopen(out, "wb"); fwrite(bufs[i].map, 1, bufs[i].size, f); fclose(f);
    }
    return 0;
}
