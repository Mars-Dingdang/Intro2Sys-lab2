/*
 * task1.c -- Task 1: Naive scalar SDPA (single-threaded).
 *
 * Implement sdpa_naive() below.  This is a straightforward two-pass
 * softmax: first compute ALL scores, then softmax, then weighted sum.
 *
 * Build & test:
 *   make task1
 *   make check_task1
 */
#include "sdpa.h"
#include "sdpa_utils.h"
#include <math.h>
#include <string.h>
#include <stdlib.h>
// #include <algorithm>

int sdpa_naive(const SDPAParams *params)
{
    if (!params || !params->q || !params->k || !params->v || !params->out)
        return -1;

    const int B  = params->B,  H  = params->H;
    const int M  = params->M,  N  = params->N;
    const int D  = params->D,  DV = params->DV;
    const float scale = params->scale;

    /* Allocate workspace for one query row. */
    float *scores  = (float *)malloc((size_t)N * sizeof(float));
    float *weights = (float *)malloc((size_t)N * sizeof(float));
    if (!scores || !weights) { free(scores); free(weights); return -1; }

    for (int b = 0; b < B; b++) {
        for (int h = 0; h < H; h++) {
            for (int m = 0; m < M; m++) {
                const float *q_row  = params->q + qkv_offset(b, h, m, H, M, D);
                const float *k_base = params->k + qkv_offset(b, h, 0, H, N, D);
                const float *v_base = params->v + qkv_offset(b, h, 0, H, N, DV);
                float       *o_row  = params->out + qkv_offset(b, h, m, H, M, DV);

                /*
                 * TODO: Step 1 -- Compute attention scores.
                 *
                 *   for j in [0, N):
                 *       scores[j] = dot(q_row[0..D-1], K[j, 0..D-1]) * scale
                 *
                 * where K[j] starts at k_base + j * D.
                 */

                for(int j = 0; j < N; ++ j) {
                    float score = 0.0f;
                    const float *k_row = k_base + (size_t)j * D;
                    for(int d = 0; d < D; ++ d) {
                        score += q_row[d] * k_row[d];
                    }
                    scores[j] = score * scale;
                }

                /*
                 * TODO: Step 2 -- Softmax over scores[0..N-1].
                 *
                 *   2a. Find max_score = max(scores[0..N-1])
                 *   2b. weights[j] = expf(scores[j] - max_score)
                 *   2c. sum_w = sum of all weights[j]
                 *   2d. weights[j] /= sum_w
                 *
                 * Note: subtracting max_score before exp() prevents overflow.
                 */

                float max_score = scores[0];
                for (int j = 1; j < N; ++ j) max_score = fmaxf(max_score, scores[j]);
                
                float sum_w = 0.0f;
                for(int j = 0; j < N; ++ j) {
                    weights[j] = expf(scores[j] - max_score);
                    sum_w += weights[j];
                }
                for(int j = 0; j < N; ++ j) weights[j] /= sum_w;

                /*
                 * TODO: Step 3 -- Compute output row as weighted sum of V.
                 *
                 *   for dv in [0, DV):
                 *       o_row[dv] = sum over j of weights[j] * V[j, dv]
                 *
                 * where V[j] starts at v_base + j * DV.
                 * Remember to zero out o_row before accumulating.
                 */

                memset(o_row, 0, sizeof (float) * DV); 
                for(int j = 0; j < N; ++ j) {
                    const float *v_row = v_base + (size_t)j * DV;
                    float w = weights[j];
                    for(int dv = 0; dv < DV; ++ dv) {
                        o_row[dv] += w * v_row[dv];
                    }
                }
            }
        }
    }

    free(scores);
    free(weights);
    return 0;
}

/* Provide stub implementations for other tasks so linking succeeds.  */
/* You do NOT need to modify these.                                   */
int sdpa_online(const SDPAParams *p)   { (void)p; return -1; }
int sdpa_neon(const SDPAParams *p)     { (void)p; return -1; }
int sdpa_threaded(const SDPAParams *p) { (void)p; return -1; }
