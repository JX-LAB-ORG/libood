/*
 * libood Software GPU Test 1: OpenCL (PoCL Open-Source Driver, Tier 0)
 * Directly compiles and runs `include/ood_gpu_cl.cl` on PoCL Software GPU.
 */
#define CL_TARGET_OPENCL_VERSION 120
#define _POSIX_C_SOURCE 200809L
#include <CL/cl.h>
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

static const char *g_cl_src =
"#include \"ood_gpu_cl.cl\"\n"
"\n"
"static inline uint heavy_work(uint idx) {\n"
"    /* First 25% of indices simulate deep glass bounces (32x heavier than sky) */\n"
"    uint iters = (idx < 65536u) ? 960u : 30u;\n"
"    uint x = idx * 747796405u + 2891336453u;\n"
"    for (uint k = 0; k < iters; k++) {\n"
"        x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;\n"
"    }\n"
"    return (x >> 22u) ^ x;\n"
"}\n"
"\n"
"/* 1. Coarse Static Band (2 workgroups, one per CU -> worst-case imbalance) */\n"
"__kernel void k_static_coarse(__global uint *out, uint total_items) {\n"
"    uint gid = get_group_id(0);\n"
"    uint ng  = get_num_groups(0);\n"
"    uint lid = get_local_id(0);\n"
"    uint lsz = get_local_size(0);\n"
"    uint per_g = (total_items + ng - 1u) / ng;\n"
"    uint b = gid * per_g;\n"
"    uint e = b + per_g; if (e > total_items) e = total_items;\n"
"    for (uint i = b + lid; i < e; i += lsz) {\n"
"        out[i] = heavy_work(i);\n"
"    }\n"
"}\n"
"\n"
"/* 2. Fine Static 1D Grid (standard OpenCL 1 work-item per element) */\n"
"__kernel void k_static_fine(__global uint *out, uint total_items) {\n"
"    uint i = get_global_id(0);\n"
"    if (i < total_items) out[i] = heavy_work(i);\n"
"}\n"
"\n"
"/* 3. libood Tier 0 Persistent Tile-Stealing (uses ood_cl_steal_tile) */\n"
"__kernel void k_ood_tile_steal(__global uint *out, uint total_items, uint tile_sz, __global volatile uint *cursor) {\n"
"    __local uint smem_tid;\n"
"    uint total_tiles = (total_items + tile_sz - 1u) / tile_sz;\n"
"    uint lid = get_local_id(0);\n"
"    uint lsz = get_local_size(0);\n"
"    while (1) {\n"
"        uint tid = ood_cl_steal_tile(cursor, total_tiles, &smem_tid);\n"
"        if (tid == 0xFFFFFFFFu) break;\n"
"        uint b = tid * tile_sz;\n"
"        uint e = b + tile_sz; if (e > total_items) e = total_items;\n"
"        for (uint i = b + lid; i < e; i += lsz) {\n"
"            out[i] = heavy_work(i);\n"
"        }\n"
"    }\n"
"}\n";

int main(void) {
    cl_platform_id plat;
    cl_device_id dev;
    cl_uint nplat = 0, ndev = 0;
    assert(clGetPlatformIDs(1, &plat, &nplat) == CL_SUCCESS && nplat > 0);
    assert(clGetDeviceIDs(plat, CL_DEVICE_TYPE_ALL, 1, &dev, &ndev) == CL_SUCCESS && ndev > 0);

    char pname[128] = {0}, dname[128] = {0}, dver[128] = {0};
    cl_uint cus = 0;
    clGetPlatformInfo(plat, CL_PLATFORM_NAME, sizeof(pname), pname, NULL);
    clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(dname), dname, NULL);
    clGetDeviceInfo(dev, CL_DEVICE_VERSION, sizeof(dver), dver, NULL);
    clGetDeviceInfo(dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cus), &cus, NULL);
    printf("=== Software GPU Test 1: OpenCL (%s) ===\n", pname);
    printf("Device: %s | %s | CUs: %u\n", dname, dver, cus);

    cl_int err = 0;
    cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err);
    assert(err == CL_SUCCESS);
    cl_command_queue q = clCreateCommandQueue(ctx, dev, 0, &err);
    assert(err == CL_SUCCESS);

    cl_program prog = clCreateProgramWithSource(ctx, 1, &g_cl_src, NULL, &err);
    assert(err == CL_SUCCESS);
    err = clBuildProgram(prog, 1, &dev, "-Iinclude", NULL, NULL);
    if (err != CL_SUCCESS) {
        size_t log_sz = 0;
        clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, NULL, &log_sz);
        char *log = (char *)malloc(log_sz + 1);
        clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, log_sz, log, NULL);
        log[log_sz] = 0;
        fprintf(stderr, "OpenCL Build Error:\n%s\n", log);
        free(log);
        return 1;
    }

    cl_kernel k_coarse = clCreateKernel(prog, "k_static_coarse", &err); assert(err == CL_SUCCESS);
    cl_kernel k_fine   = clCreateKernel(prog, "k_static_fine", &err);   assert(err == CL_SUCCESS);
    cl_kernel k_ood    = clCreateKernel(prog, "k_ood_tile_steal", &err); assert(err == CL_SUCCESS);

    const cl_uint N = 262144u;
    const cl_uint tile_sz = 512u;
    size_t bytes = (size_t)N * sizeof(uint32_t);
    uint32_t *h_ref = (uint32_t *)malloc(bytes);
    uint32_t *h_cur = (uint32_t *)malloc(bytes);

    cl_mem d_out = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, bytes, NULL, &err); assert(err == CL_SUCCESS);
    cl_mem d_cur = clCreateBuffer(ctx, CL_MEM_READ_WRITE, sizeof(uint32_t), NULL, &err); assert(err == CL_SUCCESS);

    /* Warmup */
    size_t lsz = 64;
    size_t gsz_fine = N;
    clSetKernelArg(k_fine, 0, sizeof(cl_mem), &d_out);
    clSetKernelArg(k_fine, 1, sizeof(cl_uint), &N);
    clEnqueueNDRangeKernel(q, k_fine, 1, NULL, &gsz_fine, &lsz, 0, NULL, NULL);
    clFinish(q);

    /* 1. Static Coarse */
    size_t gsz_coarse = (size_t)cus * lsz;
    clSetKernelArg(k_coarse, 0, sizeof(cl_mem), &d_out);
    clSetKernelArg(k_coarse, 1, sizeof(cl_uint), &N);
    double t0 = now_ms();
    clEnqueueNDRangeKernel(q, k_coarse, 1, NULL, &gsz_coarse, &lsz, 0, NULL, NULL);
    clFinish(q);
    double ms_coarse = now_ms() - t0;
    clEnqueueReadBuffer(q, d_out, CL_TRUE, 0, bytes, h_ref, 0, NULL, NULL);

    /* 2. Static Fine */
    t0 = now_ms();
    clEnqueueNDRangeKernel(q, k_fine, 1, NULL, &gsz_fine, &lsz, 0, NULL, NULL);
    clFinish(q);
    double ms_fine = now_ms() - t0;
    clEnqueueReadBuffer(q, d_out, CL_TRUE, 0, bytes, h_cur, 0, NULL, NULL);
    assert(memcmp(h_ref, h_cur, bytes) == 0);

    /* 3. libood Tier 0 Persistent Tile-Stealing */
    uint32_t zero = 0;
    clEnqueueWriteBuffer(q, d_cur, CL_TRUE, 0, sizeof(uint32_t), &zero, 0, NULL, NULL);
    size_t gsz_ood = (size_t)cus * lsz; /* Exact CU count persistent groups */
    clSetKernelArg(k_ood, 0, sizeof(cl_mem), &d_out);
    clSetKernelArg(k_ood, 1, sizeof(cl_uint), &N);
    clSetKernelArg(k_ood, 2, sizeof(cl_uint), &tile_sz);
    clSetKernelArg(k_ood, 3, sizeof(cl_mem), &d_cur);
    t0 = now_ms();
    clEnqueueNDRangeKernel(q, k_ood, 1, NULL, &gsz_ood, &lsz, 0, NULL, NULL);
    clFinish(q);
    double ms_ood = now_ms() - t0;
    clEnqueueReadBuffer(q, d_out, CL_TRUE, 0, bytes, h_cur, 0, NULL, NULL);
    assert(memcmp(h_ref, h_cur, bytes) == 0);

    printf("[1. Static Coarse (%u WG)] : %8.2f ms (1.00x)\n", cus, ms_coarse);
    printf("[2. Static Fine   (1D)]   : %8.2f ms (%.2fx vs Coarse) [BIT-EXACT]\n", ms_fine, ms_coarse / ms_fine);
    printf("[3. libood Tier0 Steal]   : %8.2f ms (%.2fx vs Coarse, %.2fx vs Fine) [BIT-EXACT]\n",
           ms_ood, ms_coarse / ms_ood, ms_fine / ms_ood);

    free(h_ref); free(h_cur);
    clReleaseMemObject(d_out); clReleaseMemObject(d_cur);
    clReleaseKernel(k_coarse); clReleaseKernel(k_fine); clReleaseKernel(k_ood);
    clReleaseProgram(prog); clReleaseCommandQueue(q); clReleaseContext(ctx);
    return 0;
}
