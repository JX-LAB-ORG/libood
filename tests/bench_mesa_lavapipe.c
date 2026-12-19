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

int main(void) {
    VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_1 };
    VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app };
    VkInstance inst;
    assert(vkCreateInstance(&ici, NULL, &inst) == VK_SUCCESS);

    uint32_t pcnt = 1;
    VkPhysicalDevice phys;
    vkEnumeratePhysicalDevices(inst, &pcnt, &phys);

    uint32_t qcnt = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qcnt, NULL);
    VkQueueFamilyProperties *qp = malloc(sizeof(*qp) * qcnt);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qcnt, qp);
    uint32_t qfam = 0;
    for (uint32_t i = 0; i < qcnt; i++) if (qp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfam = i; break; }
    free(qp);

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = qfam, .queueCount = 1, .pQueuePriorities = &prio };
    VkDeviceCreateInfo dci = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci };
    VkDevice dev;
    assert(vkCreateDevice(phys, &dci, NULL, &dev) == VK_SUCCESS);
    VkQueue queue;
    vkGetDeviceQueue(dev, qfam, 0, &queue);

    const uint32_t N = 4096u;
    VkBuffer buf_cur, buf_out;
    VkBufferCreateInfo bci1 = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = 64, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT };
    VkBufferCreateInfo bci2 = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = N * sizeof(uint32_t), .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT };
    assert(vkCreateBuffer(dev, &bci1, NULL, &buf_cur) == VK_SUCCESS);
    assert(vkCreateBuffer(dev, &bci2, NULL, &buf_out) == VK_SUCCESS);

    VkMemoryRequirements mr1, mr2;
    vkGetBufferMemoryRequirements(dev, buf_cur, &mr1);
    vkGetBufferMemoryRequirements(dev, buf_out, &mr2);
    VkMemoryAllocateInfo mai1 = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr1.size,
        .memoryTypeIndex = find_mem_type(phys, mr1.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) };
    VkMemoryAllocateInfo mai2 = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr2.size,
        .memoryTypeIndex = find_mem_type(phys, mr2.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) };
    VkDeviceMemory mem1, mem2;
    assert(vkAllocateMemory(dev, &mai1, NULL, &mem1) == VK_SUCCESS);
    assert(vkAllocateMemory(dev, &mai2, NULL, &mem2) == VK_SUCCESS);
    vkBindBufferMemory(dev, buf_cur, mem1, 0);
    vkBindBufferMemory(dev, buf_out, mem2, 0);
    uint32_t *cur_ptr = NULL, *out_ptr = NULL;
    vkMapMemory(dev, mem1, 0, 64, 0, (void **)&cur_ptr);
    vkMapMemory(dev, mem2, 0, N * sizeof(uint32_t), 0, (void **)&out_ptr);

    VkDescriptorSetLayoutBinding bindings[2] = {
        { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
        { .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
    };
    VkDescriptorSetLayoutCreateInfo dslci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 2, .pBindings = bindings };
    VkDescriptorSetLayout dsl;
    assert(vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl) == VK_SUCCESS);
    VkPushConstantRange pcr = { .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = sizeof(PushConst) };
    VkPipelineLayoutCreateInfo plci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr };
    VkPipelineLayout layout;
    assert(vkCreatePipelineLayout(dev, &plci, NULL, &layout) == VK_SUCCESS);

    size_t spv_sz = 0;
    uint8_t *spv = read_file("tests/softgpu_vk.spv", &spv_sz);
    VkShaderModuleCreateInfo smci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = spv_sz, .pCode = (const uint32_t *)spv };
    VkShaderModule sm;
    assert(vkCreateShaderModule(dev, &smci, NULL, &sm) == VK_SUCCESS);
    free(spv);

    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm, .pName = "main" },
        .layout = layout
    };
    VkPipeline pipe;
    assert(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe) == VK_SUCCESS);

    VkDescriptorPoolSize dps = { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 2 };
    VkDescriptorPoolCreateInfo dpci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &dps };
    VkDescriptorPool dpool;
    assert(vkCreateDescriptorPool(dev, &dpci, NULL, &dpool) == VK_SUCCESS);
    VkDescriptorSetAllocateInfo dsai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dpool, .descriptorSetCount = 1, .pSetLayouts = &dsl };
    VkDescriptorSet dset;
    assert(vkAllocateDescriptorSets(dev, &dsai, &dset) == VK_SUCCESS);
    VkDescriptorBufferInfo dbi1 = { .buffer = buf_cur, .range = 64 };
    VkDescriptorBufferInfo dbi2 = { .buffer = buf_out, .range = N * sizeof(uint32_t) };
    VkWriteDescriptorSet wds[2] = {
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dset, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbi1 },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dset, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbi2 },
    };
    vkUpdateDescriptorSets(dev, 2, wds, 0, NULL);

    VkCommandPoolCreateInfo cmdpci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = qfam };
    VkCommandPool cpool;
    assert(vkCreateCommandPool(dev, &cmdpci, NULL, &cpool) == VK_SUCCESS);
    VkCommandBufferAllocateInfo cbai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cpool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
    VkCommandBuffer cmd;
    assert(vkAllocateCommandBuffers(dev, &cbai, &cmd) == VK_SUCCESS);

    PushConst pc = { .total_items = N, .tile_sz = 64, .mode = 0 };
    vkResetCommandBuffer(cmd, 0);
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    vkBeginCommandBuffer(cmd, &bi);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &dset, 0, NULL);
    vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConst), &pc);
    vkCmdDispatch(cmd, 64, 1, 1);
    vkEndCommandBuffer(cmd);

    /* Warmup */
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd };
    for (int i = 0; i < 10; i++) {
        *cur_ptr = 0;
        vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);
    }

    /* Bench 1: 500x vkQueueSubmit + vkQueueWaitIdle (typical per-draw/per-pass sync) */
    double t0 = now_ms();
    for (int i = 0; i < 500; i++) {
        *cur_ptr = 0;
        vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);
    }
    double t_sync = now_ms() - t0;

    /* Bench 2: 500x batched vkQueueSubmit (20 submits per vkQueueWaitIdle) */
    t0 = now_ms();
    for (int b = 0; b < 25; b++) {
        for (int i = 0; i < 20; i++) {
            vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
        }
        vkQueueWaitIdle(queue);
    }
    double t_batch = now_ms() - t0;

    uint64_t sum = 0;
    for (uint32_t i = 0; i < N; i++) sum += out_ptr[i];

    printf("Mesa Lavapipe 500x Compute: sync=%.2f ms (%.3f ms/sub) | batched20=%.2f ms (%.3f ms/sub) | sum=%llu\n",
           t_sync, t_sync / 500.0, t_batch, t_batch / 500.0, (unsigned long long)sum);
    return 0;
}
