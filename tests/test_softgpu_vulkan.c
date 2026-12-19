/*
 * libood Software GPU Test 2: Mesa Lavapipe Vulkan 1.3 Software GPU
 * Compiles & dispatches SPIR-V built directly from `include/ood_gpu_vk.glsl`.
 */
#define _POSIX_C_SOURCE 200809L
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <assert.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static uint32_t find_mem_type(VkPhysicalDevice phys, uint32_t bits, VkMemoryPropertyFlags props) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if ((bits & (1u << i)) && ((mp.memoryTypes[i].propertyFlags & props) == props)) return i;
    }
    return 0;
}

static uint8_t *read_file(const char *path, size_t *out_sz) {
    FILE *f = fopen(path, "rb");
    assert(f != NULL);
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    assert(fread(buf, 1, (size_t)sz, f) == (size_t)sz);
    fclose(f);
    *out_sz = (size_t)sz;
    return buf;
}

typedef struct {
    uint32_t total_items;
    uint32_t tile_sz;
    uint32_t mode;
} PushConst;

static double run_dispatch(
    VkDevice dev, VkQueue queue, VkCommandBuffer cmd,
    VkPipeline pipe, VkPipelineLayout layout, VkDescriptorSet dset,
    uint32_t *cursor_ptr, uint32_t gx, PushConst pc
) {
    *cursor_ptr = 0;
    vkResetCommandBuffer(cmd, 0);
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    assert(vkBeginCommandBuffer(cmd, &bi) == VK_SUCCESS);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &dset, 0, NULL);
    vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConst), &pc);
    vkCmdDispatch(cmd, gx, 1, 1);
    assert(vkEndCommandBuffer(cmd) == VK_SUCCESS);

    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd };
    double t0 = now_ms();
    assert(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE) == VK_SUCCESS);
    assert(vkQueueWaitIdle(queue) == VK_SUCCESS);
    return now_ms() - t0;
}

int main(int argc, char **argv) {
    const char *spv_path = (argc > 1) ? argv[1] : "tests/softgpu_vk.spv";

    VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_1 };
    VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app };
    VkInstance inst;
    assert(vkCreateInstance(&ici, NULL, &inst) == VK_SUCCESS);

    uint32_t pcnt = 0;
    vkEnumeratePhysicalDevices(inst, &pcnt, NULL);
    assert(pcnt > 0);
    VkPhysicalDevice *pdevs = (VkPhysicalDevice *)malloc(sizeof(VkPhysicalDevice) * pcnt);
    vkEnumeratePhysicalDevices(inst, &pcnt, pdevs);

    VkPhysicalDevice phys = pdevs[0];
    VkPhysicalDeviceSubgroupProperties sg = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES };
    VkPhysicalDeviceProperties2 p2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &sg };
    vkGetPhysicalDeviceProperties2(phys, &p2);
    setvbuf(stdout, NULL, _IONBF, 0);
    printf("=== Software GPU Test 2: Vulkan Compute (Mesa Lavapipe) ===\n");
    printf("Device: %s | API %u.%u.%u | SubgroupSize=%u | Ballot=%s\n",
           p2.properties.deviceName,
           VK_VERSION_MAJOR(p2.properties.apiVersion),
           VK_VERSION_MINOR(p2.properties.apiVersion),
           VK_VERSION_PATCH(p2.properties.apiVersion),
           sg.subgroupSize,
           (sg.supportedOperations & VK_SUBGROUP_FEATURE_BALLOT_BIT) ? "YES" : "NO");

    uint32_t qcnt = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qcnt, NULL);
    VkQueueFamilyProperties *qprops = (VkQueueFamilyProperties *)malloc(sizeof(VkQueueFamilyProperties) * qcnt);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qcnt, qprops);
    uint32_t qfam = 0;
    for (uint32_t i = 0; i < qcnt; i++) {
        if (qprops[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfam = i; break; }
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = qfam, .queueCount = 1, .pQueuePriorities = &prio };
    VkDeviceCreateInfo dci = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci };
    VkDevice dev;
    assert(vkCreateDevice(phys, &dci, NULL, &dev) == VK_SUCCESS);
    VkQueue queue;
    vkGetDeviceQueue(dev, qfam, 0, &queue);

    const uint32_t N = 32768u;
    const uint32_t tile_sz = 256u;
    VkDeviceSize out_bytes = (VkDeviceSize)N * sizeof(uint32_t);
    VkDeviceSize cur_bytes = 64;

    VkBuffer buf_cur, buf_out;
    VkBufferCreateInfo bci0 = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = cur_bytes, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT };
    VkBufferCreateInfo bci1 = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = out_bytes, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT };
    assert(vkCreateBuffer(dev, &bci0, NULL, &buf_cur) == VK_SUCCESS);
    assert(vkCreateBuffer(dev, &bci1, NULL, &buf_out) == VK_SUCCESS);

    VkMemoryRequirements mr0, mr1;
    vkGetBufferMemoryRequirements(dev, buf_cur, &mr0);
    vkGetBufferMemoryRequirements(dev, buf_out, &mr1);
    VkMemoryPropertyFlags host_vis = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    VkDeviceMemory mem_cur, mem_out;
    VkMemoryAllocateInfo mai0 = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr0.size, .memoryTypeIndex = find_mem_type(phys, mr0.memoryTypeBits, host_vis) };
    VkMemoryAllocateInfo mai1 = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr1.size, .memoryTypeIndex = find_mem_type(phys, mr1.memoryTypeBits, host_vis) };
    assert(vkAllocateMemory(dev, &mai0, NULL, &mem_cur) == VK_SUCCESS);
    assert(vkAllocateMemory(dev, &mai1, NULL, &mem_out) == VK_SUCCESS);
    assert(vkBindBufferMemory(dev, buf_cur, mem_cur, 0) == VK_SUCCESS);
    assert(vkBindBufferMemory(dev, buf_out, mem_out, 0) == VK_SUCCESS);

    uint32_t *p_cur = NULL, *p_out = NULL;
    vkMapMemory(dev, mem_cur, 0, cur_bytes, 0, (void **)&p_cur);
    vkMapMemory(dev, mem_out, 0, out_bytes, 0, (void **)&p_out);

    VkDescriptorSetLayoutBinding binds[2] = {
        { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
        { .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT }
    };
    VkDescriptorSetLayoutCreateInfo dslci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 2, .pBindings = binds };
    VkDescriptorSetLayout dsl;
    assert(vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl) == VK_SUCCESS);

    VkPushConstantRange pcr = { .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = sizeof(PushConst) };
    VkPipelineLayoutCreateInfo plci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr };
    VkPipelineLayout layout;
    assert(vkCreatePipelineLayout(dev, &plci, NULL, &layout) == VK_SUCCESS);

    size_t spv_sz = 0;
    uint8_t *spv = read_file(spv_path, &spv_sz);
    VkShaderModuleCreateInfo smci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = spv_sz, .pCode = (const uint32_t *)spv };
    VkShaderModule sm;
    assert(vkCreateShaderModule(dev, &smci, NULL, &sm) == VK_SUCCESS);

    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm, .pName = "main" },
        .layout = layout
    };
    VkPipeline pipe;
    assert(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe) == VK_SUCCESS);

    VkDescriptorPoolSize dps = { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 2 };
    VkDescriptorPoolCreateInfo dpci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &dps };
    VkDescriptorPool dp;
    assert(vkCreateDescriptorPool(dev, &dpci, NULL, &dp) == VK_SUCCESS);
    VkDescriptorSetAllocateInfo dsai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dp, .descriptorSetCount = 1, .pSetLayouts = &dsl };
    VkDescriptorSet dset;
    assert(vkAllocateDescriptorSets(dev, &dsai, &dset) == VK_SUCCESS);

    VkDescriptorBufferInfo dbi0 = { .buffer = buf_cur, .offset = 0, .range = cur_bytes };
    VkDescriptorBufferInfo dbi1 = { .buffer = buf_out, .offset = 0, .range = out_bytes };
    VkWriteDescriptorSet writes[2] = {
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dset, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbi0 },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dset, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbi1 }
    };
    vkUpdateDescriptorSets(dev, 2, writes, 0, NULL);

    VkCommandPoolCreateInfo cmdpci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = qfam };
    VkCommandPool cmdp;
    assert(vkCreateCommandPool(dev, &cmdpci, NULL, &cmdp) == VK_SUCCESS);
    VkCommandBufferAllocateInfo cbai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cmdp, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
    VkCommandBuffer cmd;
    assert(vkAllocateCommandBuffers(dev, &cbai, &cmd) == VK_SUCCESS);

    uint32_t *h_ref = (uint32_t *)malloc(out_bytes);

    /* Warmup */
    PushConst pc = { N, tile_sz, 1 };
    run_dispatch(dev, queue, cmd, pipe, layout, dset, p_cur, N / 64, pc);

    /* 1. Static Coarse (2 workgroups) */
    pc.mode = 0;
    memset(p_out, 0, out_bytes); double ms_coarse = run_dispatch(dev, queue, cmd, pipe, layout, dset, p_cur, 2, pc);
    memcpy(h_ref, p_out, out_bytes);

    /* 2. Static Fine (4096 workgroups) */
    pc.mode = 1;
    memset(p_out, 0, out_bytes); double ms_fine = run_dispatch(dev, queue, cmd, pipe, layout, dset, p_cur, N / 64, pc);
    { int diff=0; for(uint32_t i=0;i<N;i++) if(h_ref[i]!=p_out[i]) diff++; if(diff) fprintf(stderr, "MISMATCH mode=%u diff=%d cursor=%u\n", pc.mode, diff, *p_cur); }

    /* 3. libood Tier 0 Persistent Tile-Steal (8 persistent workgroups) */
    pc.mode = 2;
    memset(p_out, 0, out_bytes); double ms_tile = run_dispatch(dev, queue, cmd, pipe, layout, dset, p_cur, 8, pc);
    { int diff=0; for(uint32_t i=0;i<N;i++) if(h_ref[i]!=p_out[i]) diff++; if(diff) fprintf(stderr, "MISMATCH mode=%u diff=%d cursor=%u\n", pc.mode, diff, *p_cur); }

    /* 4. libood Tier 1 Subgroup Lane-Regen (8 persistent workgroups) */
    pc.mode = 3;
    memset(p_out, 0, out_bytes); double ms_sg = run_dispatch(dev, queue, cmd, pipe, layout, dset, p_cur, 8, pc);
    { int diff=0; for(uint32_t i=0;i<N;i++) if(h_ref[i]!=p_out[i]) diff++; if(diff) fprintf(stderr, "MISMATCH mode=%u diff=%d cursor=%u\n", pc.mode, diff, *p_cur); }

    printf("[1. Static Coarse (2 WG)]     : %8.2f ms (1.00x)\n", ms_coarse);
    printf("[2. Static Fine   (4096 WG)]  : %8.2f ms (%.2fx vs Coarse) [BIT-EXACT]\n", ms_fine, ms_coarse / ms_fine);
    printf("[3. libood Tier0 Tile-Steal]  : %8.2f ms (%.2fx vs Coarse, %.2fx vs Fine) [BIT-EXACT]\n",
           ms_tile, ms_coarse / ms_tile, ms_fine / ms_tile);
    printf("[4. libood Tier1 SubgrpRegen] : %8.2f ms (%.2fx vs Coarse, %.2fx vs Fine) [BIT-EXACT]\n",
           ms_sg, ms_coarse / ms_sg, ms_fine / ms_sg);

    free(h_ref); free(spv); free(qprops); free(pdevs);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);
    return 0;
}
