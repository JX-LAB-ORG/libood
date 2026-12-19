#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "ood.h"

typedef struct {
    float *out;
} smt_test_ctx_t;

static void sw_row(size_t r, int lane, void *arg) {
    smt_test_ctx_t *c = (smt_test_ctx_t *)arg;
    if (lane == -1) {
        c->out[2 * r]     = (float)r * 1.5f;
        c->out[2 * r + 1] = (float)r * 2.5f;
    } else if (lane == 0) {
        c->out[2 * r]     = (float)r * 1.5f;
    } else {
        c->out[2 * r + 1] = (float)r * 2.5f;
    }
}

static void scout_row(size_t r, void *arg) {
    smt_test_ctx_t *c = (smt_test_ctx_t *)arg;
    __builtin_prefetch(&c->out[2 * r], 1, 3);
}

static void comp_row(size_t r, void *arg) {
    smt_test_ctx_t *c = (smt_test_ctx_t *)arg;
    c->out[2 * r] += 1.0f;
}

int main(void) {
    ood_smt_topology_t topo;
    ood_smt_detect(&topo);
    const char *mstr = topo.mode == OOD_SMT_TRUE_SHARED ? "TRUE_SHARED"
                     : topo.mode == OOD_SMT_VIRTUALIZED_DISJOINT ? "VIRTUALIZED_DISJOINT"
                     : "NONE";
    printf("[test_ood_smt] mode=%s | logical=%d | pairs=%d | compute_scale=%.2fx | hop=%.1f ns\n",
           mstr, topo.num_logical, topo.num_pairs, topo.probe_compute_scale, topo.probe_hop_ns);

    const size_t N = 65536;
    float *out = (float *)calloc(N * 2, sizeof(float));
    smt_test_ctx_t ctx = { out };
    ood_smt_run_shared_weight(&topo, N, sw_row, &ctx);
    ood_smt_run_scout(&topo, N, 16, scout_row, comp_row, &ctx);

    double max_err = 0.0;
    for (size_t r = 0; r < N; r++) {
        double e0 = fabs(out[2 * r] - ((float)r * 1.5f + 1.0f));
        double e1 = fabs(out[2 * r + 1] - ((float)r * 2.5f));
        if (e0 > max_err) max_err = e0;
        if (e1 > max_err) max_err = e1;
    }
    printf("[test_ood_smt] max_err=%.1e [%s]\n", max_err, max_err == 0.0 ? "BIT-EXACT" : "FAIL");
    free(out);
    return max_err == 0.0 ? 0 : 1;
}
