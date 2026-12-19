#define _POSIX_C_SOURCE 200809L
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <assert.h>
#include "ood.h"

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

typedef struct {
    VkDevice dev;
    VkQueue queue;
    VkCommandPool cpool;
    VkCommandBuffer cmd;
    VkBuffer buf_cur, buf_out;
    VkDeviceMemory mem1, mem2;
    uint32_t *cur_ptr;
    uint32_t *out_ptr;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout layout;
    VkShaderModule sm;
    VkPipeline pipe;
    VkDescriptorPool dpool;
    VkDescriptorSet dset;
} MesaCtx;

static void mesa_ctx_init(MesaCtx *c, VkPhysicalDevice phys, uint32_t qfam,
                          const uint8_t *spv, size_t spv_sz, uint32_t n_items, uint32_t gx) {
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = qfam, .queueCount = 1, .pQueuePriorities = &prio };
    VkDeviceCreateInfo dci = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci };
    assert(vkCreateDevice(phys, &dci, NULL, &c->dev) == VK_SUCCESS);
    vkGetDeviceQueue(c->dev, qfam, 0, &c->queue);

    VkBufferCreateInfo bci1 = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = 64, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT };
    VkBufferCreateInfo bci2 = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = n_items * sizeof(uint32_t), .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT };
    assert(vkCreateBuffer(c->dev, &bci1, NULL, &c->buf_cur) == VK_SUCCESS);
    assert(vkCreateBuffer(c->dev, &bci2, NULL, &c->buf_out) == VK_SUCCESS);

    VkMemoryRequirements mr1, mr2;
    vkGetBufferMemoryRequirements(c->dev, c->buf_cur, &mr1);
    vkGetBufferMemoryRequirements(c->dev, c->buf_out, &mr2);
    VkMemoryAllocateInfo mai1 = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr1.size,
        .memoryTypeIndex = find_mem_type(phys, mr1.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) };
    VkMemoryAllocateInfo mai2 = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr2.size,
        .memoryTypeIndex = find_mem_type(phys, mr2.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) };
    assert(vkAllocateMemory(c->dev, &mai1, NULL, &c->mem1) == VK_SUCCESS);
    assert(vkAllocateMemory(c->dev, &mai2, NULL, &c->mem2) == VK_SUCCESS);
    vkBindBufferMemory(c->dev, c->buf_cur, c->mem1, 0);
    vkBindBufferMemory(c->dev, c->buf_out, c->mem2, 0);
    vkMapMemory(c->dev, c->mem1, 0, 64, 0, (void **)&c->cur_ptr);
    vkMapMemory(c->dev, c->mem2, 0, n_items * sizeof(uint32_t), 0, (void **)&c->out_ptr);

    VkDescriptorSetLayoutBinding bindings[2] = {
        { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
        { .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
    };
    VkDescriptorSetLayoutCreateInfo dslci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 2, .pBindings = bindings };
    assert(vkCreateDescriptorSetLayout(c->dev, &dslci, NULL, &c->dsl) == VK_SUCCESS);
    VkPushConstantRange pcr = { .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = sizeof(PushConst) };
    VkPipelineLayoutCreateInfo plci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &c->dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr };
    assert(vkCreatePipelineLayout(c->dev, &plci, NULL, &c->layout) == VK_SUCCESS);
    VkShaderModuleCreateInfo smci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = spv_sz, .pCode = (const uint32_t *)spv };
    assert(vkCreateShaderModule(c->dev, &smci, NULL, &c->sm) == VK_SUCCESS);
    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = c->sm, .pName = "main" },
        .layout = c->layout
    };
    assert(vkCreateComputePipelines(c->dev, VK_NULL_HANDLE, 1, &cpci, NULL, &c->pipe) == VK_SUCCESS);

    VkDescriptorPoolSize dps = { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 2 };
    VkDescriptorPoolCreateInfo dpci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &dps };
    assert(vkCreateDescriptorPool(c->dev, &dpci, NULL, &c->dpool) == VK_SUCCESS);
    VkDescriptorSetAllocateInfo dsai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = c->dpool, .descriptorSetCount = 1, .pSetLayouts = &c->dsl };
    assert(vkAllocateDescriptorSets(c->dev, &dsai, &c->dset) == VK_SUCCESS);
    VkDescriptorBufferInfo dbi1 = { .buffer = c->buf_cur, .range = 64 };
    VkDescriptorBufferInfo dbi2 = { .buffer = c->buf_out, .range = n_items * sizeof(uint32_t) };
    VkWriteDescriptorSet wds[2] = {
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = c->dset, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbi1 },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = c->dset, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbi2 },
    };
    vkUpdateDescriptorSets(c->dev, 2, wds, 0, NULL);

    VkCommandPoolCreateInfo cmdpci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = qfam };
    assert(vkCreateCommandPool(c->dev, &cmdpci, NULL, &c->cpool) == VK_SUCCESS);
    VkCommandBufferAllocateInfo cbai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = c->cpool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
    assert(vkAllocateCommandBuffers(c->dev, &cbai, &c->cmd) == VK_SUCCESS);

    PushConst pc = { .total_items = n_items, .tile_sz = 64, .mode = 0 };
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    vkBeginCommandBuffer(c->cmd, &bi);
    vkCmdBindPipeline(c->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipe);
    vkCmdBindDescriptorSets(c->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->layout, 0, 1, &c->dset, 0, NULL);
    vkCmdPushConstants(c->cmd, c->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConst), &pc);
    vkCmdDispatch(c->cmd, gx, 1, 1);
    vkEndCommandBuffer(c->cmd);

    /* Warmup */
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &c->cmd };
    *c->cur_ptr = 0;
    vkQueueSubmit(c->queue, 1, &si, VK_NULL_HANDLE);
    vkQueueWaitIdle(c->queue);
}

typedef struct {
    MesaCtx *ctxs;
    uint32_t n_items;
    uint64_t *slot_sums;
} OooMesaArgs;

static void ooo_mesa_worker(uint32_t wid, size_t begin, size_t end, void *varg) {
    OooMesaArgs *a = (OooMesaArgs *)varg;
    MesaCtx *c = &a->ctxs[wid];
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &c->cmd };
    for (size_t k = begin; k < end; k++) {
        *c->cur_ptr = 0;
        vkQueueSubmit(c->queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(c->queue);
        uint64_t s = 0;
        for (uint32_t i = 0; i < a->n_items; i++) s += c->out_ptr[i];
        a->slot_sums[k] = s;
    }
}

int main(int argc, char **argv) {
    uint32_t gx = (argc > 1) ? (uint32_t)atoi(argv[1]) : 1u;
    int parallel_shadow = (argc > 2) ? atoi(argv[2]) : 0;
    uint32_t N = (gx == 1) ? 64u : 4096u;
    int n_passes = 500;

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

    size_t spv_sz = 0;
    uint8_t *spv = read_file("tests/softgpu_vk.spv", &spv_sz);

    uint64_t *slot_sums = calloc((size_t)n_passes, sizeof(uint64_t));

    if (!parallel_shadow) {
        MesaCtx ctx;
        mesa_ctx_init(&ctx, phys, qfam, spv, spv_sz, N, gx);
        VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &ctx.cmd };
        double t0 = now_ms();
        for (int k = 0; k < n_passes; k++) {
            *ctx.cur_ptr = 0;
            vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE);
            vkQueueWaitIdle(ctx.queue);
            uint64_t s = 0;
            for (uint32_t i = 0; i < N; i++) s += ctx.out_ptr[i];
            slot_sums[k] = s;
        }
        double dt = now_ms() - t0;
        uint64_t total_sum = 0;
        for (int k = 0; k < n_passes; k++) total_sum += slot_sums[k];
        printf("[Seq Mesa]       gx=%2u (%4u items) x%d | %.2f ms (%.3f ms/pass) | total_sum=%llu\n",
               gx, N, n_passes, dt, dt / n_passes, (unsigned long long)total_sum);
    } else {
        ood_cpu_config_t cfg = { .num_threads = 0, .deque_capacity = 1024, .spin_iters = 4000 };
        ood_cpu_pool_t *pool = ood_cpu_create(&cfg);
        uint32_t nt = ood_cpu_num_threads(pool);
        MesaCtx *ctxs = calloc(nt, sizeof(MesaCtx));
        for (uint32_t t = 0; t < nt; t++) mesa_ctx_init(&ctxs[t], phys, qfam, spv, spv_sz, N, gx);

        OooMesaArgs args = { .ctxs = ctxs, .n_items = N, .slot_sums = slot_sums };
        ood_dispatch_opts_t dopts = { .policy = OOD_POLICY_STEAL, .grain_size = 1, .expected_skew = 1 };
        double t0 = now_ms();
        ood_cpu_parallel_for(pool, (size_t)n_passes, &dopts, ooo_mesa_worker, &args);
        double dt = now_ms() - t0;

        uint64_t total_sum = 0;
        for (int k = 0; k < n_passes; k++) total_sum += slot_sums[k];
        printf("[1T-Mesa + OOD]  gx=%2u (%4u items) x%d | %.2f ms (%.3f ms/pass) | total_sum=%llu\n",
               gx, N, n_passes, dt, dt / n_passes, (unsigned long long)total_sum);
        ood_cpu_destroy(pool);
        free(ctxs);
    }
    free(slot_sums);
    free(spv);
    return 0;
}
