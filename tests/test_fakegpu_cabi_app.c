/*
 * Unmodified Third-Party CUDA + cuBLAS + CBLAS Binary (ZERO libood headers or linking!)
 * Runs on a GPU-less CPU server transparently via:
 *   ./libood_engine.so --verbose --fakegpu=2 --gemm=dual_i8 ./test_fakegpu_cabi_app
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <dlfcn.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

typedef struct {
    char   name[256];
    char   uuid[16];
    char   luid[8];
    unsigned int luidDeviceNodeMask;
    size_t totalGlobalMem;
    size_t sharedMemPerBlock;
    int    regsPerBlock;
    int    warpSize;
    size_t memPitch;
    int    maxThreadsPerBlock;
    int    maxThreadsDim[3];
    int    maxGridSize[3];
    int    clockRate;
    size_t totalConstMem;
    int    major;
    int    minor;
    size_t textureAlignment;
    size_t texturePitchAlignment;
    int    deviceOverlap;
    int    multiProcessorCount;
    char   _pad[512];
} cuda_prop_t;

int main(void) {
    void *h_rt = dlopen("libcudart.so.12", RTLD_LAZY);
    void *h_cb = dlopen("libcublas.so.12", RTLD_LAZY);
    void *h_bl = dlopen("libopenblas.so",  RTLD_LAZY);
    if (!h_rt || !h_cb || !h_bl) {
        fprintf(stderr, "No GPU/BLAS libraries found (run under ./libood_engine.so --fakegpu=2)\n");
        return 2;
    }

    int (*p_cudaGetDeviceCount)(int *) = dlsym(h_rt, "cudaGetDeviceCount");
    int (*p_cudaGetDeviceProperties)(void *, int) = dlsym(h_rt, "cudaGetDeviceProperties");
    int (*p_cudaMalloc)(void **, size_t) = dlsym(h_rt, "cudaMalloc");
    int (*p_cudaFree)(void *) = dlsym(h_rt, "cudaFree");
    int (*p_cudaMemcpy)(void *, const void *, size_t, int) = dlsym(h_rt, "cudaMemcpy");
    int (*p_cudaDeviceSync)(void) = dlsym(h_rt, "cudaDeviceSynchronize");

    int (*p_cublasCreate)(void **) = dlsym(h_cb, "cublasCreate_v2");
    int (*p_cublasDestroy)(void *) = dlsym(h_cb, "cublasDestroy_v2");
    int (*p_cublasSgemm)(void *, int, int, int, int, int, const float *, const float *, int, const float *, int, const float *, float *, int) = dlsym(h_cb, "cublasSgemm_v2");
    int (*p_cublasSgemmBatched)(void *, int, int, int, int, int, const float *, const float *const[], int, const float *const[], int, const float *, float *const[], int, int) = dlsym(h_cb, "cublasSgemmBatched");

    void (*p_cblas_sgemm)(int, int, int, int, int, int, float, const float *, int, const float *, int, float, float *, int) = dlsym(h_bl, "cblas_sgemm");

    int ndev = 0;
    if (!p_cudaGetDeviceCount || p_cudaGetDeviceCount(&ndev) != 0 || ndev <= 0) {
        fprintf(stderr, "cudaGetDeviceCount failed\n");
        return 3;
    }
    cuda_prop_t prop;
    p_cudaGetDeviceProperties(&prop, 0);
    printf("[App] Detected %d CUDA GPU(s) | Device 0: \"%s\" | CC %d.%d | SMs=%d | VRAM=%llu GB\n",
           ndev, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           (unsigned long long)(prop.totalGlobalMem / (1024ull * 1024ull * 1024ull)));

    /* 1. cuBLAS 512x512x512 GEMM (3 calls to exercise B-cache hit) */
    int N = 512;
    size_t bytes = (size_t)N * N * sizeof(float);
    float *hA = (float *)malloc(bytes), *hB = (float *)malloc(bytes), *hC = (float *)malloc(bytes);
    for (int i = 0; i < N * N; i++) {
        hA[i] = ((float)((i * 37) % 251) - 125.0f) * 0.008f;
        hB[i] = ((float)((i * 73) % 251) - 125.0f) * 0.008f;
    }

    float *dA = NULL, *dB = NULL, *dC = NULL;
    p_cudaMalloc((void **)&dA, bytes);
    p_cudaMalloc((void **)&dB, bytes);
    p_cudaMalloc((void **)&dC, bytes);
    p_cudaMemcpy(dA, hA, bytes, 1);
    p_cudaMemcpy(dB, hB, bytes, 1);

    void *cb = NULL;
    p_cublasCreate(&cb);
    float alpha = 1.0f, beta = 0.0f;
    /* Warmup (populates weight cache in dual_i8 mode) */
    p_cublasSgemm(cb, 0, 0, N, N, N, &alpha, dA, N, dB, N, &beta, dC, N);
    p_cudaDeviceSync();

    double t0 = now_ms();
    for (int r = 0; r < 5; r++) {
        p_cublasSgemm(cb, 0, 0, N, N, N, &alpha, dA, N, dB, N, &beta, dC, N);
    }
    p_cudaDeviceSync();
    double t_cublas = (now_ms() - t0) / 5.0;
    p_cudaMemcpy(hC, dC, bytes, 2);

    /* Spot-check 64 elements against exact Col-Major reference */
    double ref_n2 = 0.0, err_n2 = 0.0;
    for (int j = 0; j < 8; j++) {
        for (int i = 0; i < 8; i++) {
            double acc = 0.0;
            for (int k = 0; k < N; k++) acc += (double)hA[i + k * N] * (double)hB[k + j * N];
            double d = (double)hC[i + j * N] - acc;
            ref_n2 += acc * acc;
            err_n2 += d * d;
        }
    }
    double rel_err = sqrt(err_n2 / ref_n2);
    printf("[App] cublasSgemm_v2 512^3: %.2f ms (%.1f GOPS) | rel_err=%.2e\n",
           t_cublas, (2.0 * N * N * N) / (t_cublas * 1e6), rel_err);

    /* 2. cublasSgemmBatched: 64 x 16x16x16 tiny matrices */
    int B_CNT = 64, TM = 16;
    const float **Aarr = malloc((size_t)B_CNT * sizeof(float *));
    const float **Barr = malloc((size_t)B_CNT * sizeof(float *));
    float **Carr = malloc((size_t)B_CNT * sizeof(float *));
    for (int b = 0; b < B_CNT; b++) {
        Aarr[b] = dA + (b * 256);
        Barr[b] = dB + (b * 256);
        Carr[b] = dC + (b * 256);
    }
    t0 = now_ms();
    for (int r = 0; r < 50; r++) {
        p_cublasSgemmBatched(cb, 0, 0, TM, TM, TM, &alpha, Aarr, TM, Barr, TM, &beta, Carr, TM, B_CNT);
    }
    double t_batched = (now_ms() - t0) / 50.0;
    printf("[App] cublasSgemmBatched 64x16^3: %.3f ms\n", t_batched);

    /* 3. cblas_sgemm RowMajor 512^3 */
    p_cblas_sgemm(101, 111, 111, N, N, N, 1.0f, hA, N, hB, N, 0.0f, hC, N);
    t0 = now_ms();
    for (int r = 0; r < 5; r++) {
        p_cblas_sgemm(101, 111, 111, N, N, N, 1.0f, hA, N, hB, N, 0.0f, hC, N);
    }
    double t_cblas = (now_ms() - t0) / 5.0;
    printf("[App] cblas_sgemm    512^3: %.2f ms (%.1f GOPS)\n",
           t_cblas, (2.0 * N * N * N) / (t_cblas * 1e6));

    /* 4. Unmodified LLM Decode (1x2048x2048) & Large 1024^3 via cblas_sgemm */
    {
        int DM = 1, DN = 2048, DK = 2048;
        float *x = malloc((size_t)DM * DK * 4), *W = malloc((size_t)DK * DN * 4), *y = malloc((size_t)DM * DN * 4);
        for (int i = 0; i < DK; i++) x[i] = ((float)(i % 97) - 48.0f) * 0.02f;
        for (int i = 0; i < DK * DN; i++) W[i] = ((float)((i * 19) % 101) - 50.0f) * 0.01f;
        p_cblas_sgemm(101, 111, 111, DM, DN, DK, 1.0f, x, DK, W, DN, 0.0f, y, DN); /* warmup */
        double t1 = now_ms();
        for (int r = 0; r < 20; r++) p_cblas_sgemm(101, 111, 111, DM, DN, DK, 1.0f, x, DK, W, DN, 0.0f, y, DN);
        double dt_dec = (now_ms() - t1) / 20.0;
        printf("[App] cblas_sgemm Decode 1x2048x2048: %.2f ms (%.1f GOPS)\n", dt_dec, (2.0 * DM * DN * DK) / (dt_dec * 1e6));
        free(x); free(W); free(y);
    }
    p_cublasDestroy(cb);
    p_cudaFree(dA); p_cudaFree(dB); p_cudaFree(dC);
    free(Aarr); free(Barr); free(Carr);
    free(hA); free(hB); free(hC);
    return (rel_err < 1e-3) ? 0 : 1;
}
