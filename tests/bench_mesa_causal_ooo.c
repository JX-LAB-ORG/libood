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

typedef struct { uint32_t total_items, tile_sz, mode; } PushConst;

#define RING_SLOTS 4

typedef struct {
    VkBuffer buf_cur, buf_out;
    VkDeviceMemory mem1, mem2;
    uint32_t *cur_ptr, *out_ptr;
    VkDescriptorSet dset;
    VkCommandBuffer cmd;
    VkFence fence;
    int in_flight;
} RingSlot;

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

    VkDescriptorPoolSize dps = { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 2 * RING_SLOTS };
    VkDescriptorPoolCreateInfo dpci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = RING_SLOTS, .poolSizeCount = 1, .pPoolSizes = &dps };
    VkDescriptorPool dpool;
    assert(vkCreateDescriptorPool(dev, &dpci, NULL, &dpool) == VK_SUCCESS);

    VkCommandPoolCreateInfo cmdpci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = qfam };
    VkCommandPool cpool;
    assert(vkCreateCommandPool(dev, &cmdpci, NULL, &cpool) == VK_SUCCESS);

    RingSlot ring[RING_SLOTS];
    PushConst pc = { .total_items = N, .tile_sz = 64, .mode = 0 };
    for (int s = 0; s < RING_SLOTS; s++) {
        RingSlot *r = &ring[s];
        r->in_flight = 0;
        VkBufferCreateInfo bci1 = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = 64, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT };
        VkBufferCreateInfo bci2 = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = N * sizeof(uint32_t), .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT };
        assert(vkCreateBuffer(dev, &bci1, NULL, &r->buf_cur) == VK_SUCCESS);
        assert(vkCreateBuffer(dev, &bci2, NULL, &r->buf_out) == VK_SUCCESS);

        VkMemoryRequirements mr1, mr2;
        vkGetBufferMemoryRequirements(dev, r->buf_cur, &mr1);
        vkGetBufferMemoryRequirements(dev, r->buf_out, &mr2);
        VkMemoryAllocateInfo mai1 = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr1.size,
            .memoryTypeIndex = find_mem_type(phys, mr1.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) };
        VkMemoryAllocateInfo mai2 = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr2.size,
            .memoryTypeIndex = find_mem_type(phys, mr2.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) };
        assert(vkAllocateMemory(dev, &mai1, NULL, &r->mem1) == VK_SUCCESS);
        assert(vkAllocateMemory(dev, &mai2, NULL, &r->mem2) == VK_SUCCESS);
        vkBindBufferMemory(dev, r->buf_cur, r->mem1, 0);
        vkBindBufferMemory(dev, r->buf_out, r->mem2, 0);
        vkMapMemory(dev, r->mem1, 0, 64, 0, (void **)&r->cur_ptr);
        vkMapMemory(dev, r->mem2, 0, N * sizeof(uint32_t), 0, (void **)&r->out_ptr);

        VkDescriptorSetAllocateInfo dsai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dpool, .descriptorSetCount = 1, .pSetLayouts = &dsl };
        assert(vkAllocateDescriptorSets(dev, &dsai, &r->dset) == VK_SUCCESS);
        VkDescriptorBufferInfo dbi1 = { .buffer = r->buf_cur, .range = 64 };
        VkDescriptorBufferInfo dbi2 = { .buffer = r->buf_out, .range = N * sizeof(uint32_t) };
        VkWriteDescriptorSet wds[2] = {
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = r->dset, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbi1 },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = r->dset, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbi2 },
        };
        vkUpdateDescriptorSets(dev, 2, wds, 0, NULL);

        VkCommandBufferAllocateInfo cbai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cpool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
        assert(vkAllocateCommandBuffers(dev, &cbai, &r->cmd) == VK_SUCCESS);
        VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        vkBeginCommandBuffer(r->cmd, &bi);
        vkCmdBindPipeline(r->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(r->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &r->dset, 0, NULL);
        vkCmdPushConstants(r->cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConst), &pc);
        vkCmdDispatch(r->cmd, 64, 1, 1);
        vkEndCommandBuffer(r->cmd);

        VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
        assert(vkCreateFence(dev, &fci, NULL, &r->fence) == VK_SUCCESS);
    }

    /* Warmup */
    {
        VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &ring[0].cmd };
        *ring[0].cur_ptr = 0;
        vkQueueSubmit(queue, 1, &si, ring[0].fence);
        vkWaitForFences(dev, 1, &ring[0].fence, VK_TRUE, UINT64_MAX);
        vkResetFences(dev, 1, &ring[0].fence);
    }

    /* 500x Causal Ring-Buffered Async Pipeline (ZERO vkQueueWaitIdle, strict per-slot causality) */
    uint64_t total_sum = 0;
    double t0 = now_ms();
    for (int i = 0; i < 500; i++) {
        RingSlot *r = &ring[i % RING_SLOTS];
        if (r->in_flight) {
            /* Only wait on THIS oldest slot right before reusing it (FIFO causal retirement) */
            vkWaitForFences(dev, 1, &r->fence, VK_TRUE, UINT64_MAX);
            vkResetFences(dev, 1, &r->fence);
            uint64_t s = 0;
            for (uint32_t j = 0; j < N; j++) s += r->out_ptr[j];
            total_sum += s;
            r->in_flight = 0;
        }
        *r->cur_ptr = 0;
        VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &r->cmd };
        vkQueueSubmit(queue, 1, &si, r->fence);
        r->in_flight = 1;
    }
    /* Drain final in-flight slots in strict causal order */
    for (int k = 0; k < RING_SLOTS; k++) {
        RingSlot *r = &ring[(500 + k) % RING_SLOTS];
        if (r->in_flight) {
            vkWaitForFences(dev, 1, &r->fence, VK_TRUE, UINT64_MAX);
            vkResetFences(dev, 1, &r->fence);
            uint64_t s = 0;
            for (uint32_t j = 0; j < N; j++) s += r->out_ptr[j];
            total_sum += s;
            r->in_flight = 0;
        }
    }
    double t_ring = now_ms() - t0;

    printf("Causal Ring-4 Async (ZERO WaitIdle, 500x readback): %.2f ms (%.3f ms/pass) | total_sum=%llu\n",
           t_ring, t_ring / 500.0, (unsigned long long)total_sum);
    return 0;
}
