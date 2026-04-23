/*
 * task3.c -- Task 3: NEON SIMD-accelerated SDPA (single-threaded).
 *
 * Same online softmax algorithm as Task 2, but using the NEON helper
 * functions you implemented in simd.c for the inner loops.
 *
 * Key optimizations over Task 2:
 *   - dot4_f32_neon: compute 4 Q.K scores at once
 *   - vec_fma4_f32_neon: accumulate 4 weighted V rows at once
 *   - vec_scale_f32_neon / vec_copy_scaled_f32_neon for rescaling
 *
 * Build & test:
 *   make task3
 *   make check_task3
 */
#include "sdpa.h"
#include "sdpa_utils.h"
#include "simd.h"
#include <math.h>
#include <string.h>

static void attention_row_neon(const SDPAParams *p,
                               int b, int h, int m,
                               float *scores, float *acc)
{
    const float *q_row  = p->q + qkv_offset(b, h, m, p->H, p->M, p->D);
    const float *k_base = p->k + qkv_offset(b, h, 0, p->H, p->N, p->D);
    const float *v_base = p->v + qkv_offset(b, h, 0, p->H, p->N, p->DV);
    float       *o_row  = p->out + qkv_offset(b, h, m, p->H, p->M, p->DV);

    const int N  = p->N, D = p->D, DV = p->DV;
    const int BK = p->kv_block;
    const float scale = p->scale;

    memset(acc, 0, (size_t)DV * sizeof(float));
    float m_prev = -INFINITY;
    float l_prev = 0.0f;

    for(int kb = 0; kb < N; kb += BK) {
        int cur = (kb + BK < N) ? BK : (N - kb);

        /* --- Phase A: Compute scores for this block --- */
        float block_max = -INFINITY;
        int t = 0;
        for(; t + 3 < cur; t += 4) {
            float s[4];
            dot4_f32_neon(q_row,
                          k_base + (size_t)(kb+t+0)*D,
                          k_base + (size_t)(kb+t+1)*D,
                          k_base + (size_t)(kb+t+2)*D,
                          k_base + (size_t)(kb+t+3)*D,
                          D, &s[0], &s[1], &s[2], &s[3]);
            for(int i = 0; i < 4; ++ i) {
                s[i] *= scale;
                if(s[i] > block_max) block_max = s[i];
                scores[t+i] = s[i];
            }
        }
        for(; t < cur; ++ t) {
            scores[t] = dot_f32_neon(q_row, k_base + (size_t)(kb+t)*D, D) * scale;
            if(scores[t] > block_max) block_max = scores[t];
        }

        /* --- Phase B: Update online softmax --- */
        float m_new = fmaxf(m_prev, block_max);
        float alpha = isfinite(m_prev) ? expf(m_prev - m_new) : 0.0f;
        if (alpha != 1.0f) vec_scale_f32_neon(acc, alpha, DV);
        float l_new = l_prev * alpha;

        int u = 0;
        for(; u + 3 < cur; u += 4) {
            float w[4];
            for(int i = 0; i < 4; ++ i) w[i] = expf(scores[u+i] - m_new);
            l_new += w[0] + w[1] + w[2] + w[3];
            vec_fma4_f32_neon(acc,
                v_base+(size_t)(kb+u+0) * DV, w[0],
                v_base+(size_t)(kb+u+1) * DV, w[1],
                v_base+(size_t)(kb+u+2) * DV, w[2],
                v_base+(size_t)(kb+u+3) * DV, w[3], DV);
        }
        for(; u < cur; ++ u) {
            float w = expf(scores[u] - m_new);
            l_new += w;
            vec_fma_f32_neon(acc, v_base+(size_t)(kb+u)*DV, w, DV);
        }
        m_prev = m_new;
        l_prev = l_new;
    }

    if(l_prev > 0) {
        vec_copy_scaled_f32_neon(o_row, acc, 1.0f / l_prev, DV);
    }
    else {
        memset(o_row, 0, (size_t)DV * sizeof(float));
    }

    /*
     * TODO: Implement the online softmax loop (same structure as Task 2),
     * but use NEON helpers from simd.c:
     *
     * for (kb = 0; kb < N; kb += BK) {
     *     cur = min(BK, N - kb);
     *
     *     // --- Score computation (process 4 K rows at a time) ---
     *     // for (t = 0; t + 3 < cur; t += 4) {
     *     //     dot4_f32_neon(q_row,
     *     //                   k_base + (kb+t+0)*D,
     *     //                   k_base + (kb+t+1)*D,
     *     //                   k_base + (kb+t+2)*D,
     *     //                   k_base + (kb+t+3)*D,
     *     //                   D, &scores[t], &scores[t+1],
     *     //                   &scores[t+2], &scores[t+3]);
     *     //     scores[t+0] *= scale; ... scores[t+3] *= scale;
     *     //     update block_max
     *     // }
     *     // Handle remainder with dot_f32_neon for single rows.
     *
     *     // --- Online softmax update ---
     *     // m_new = fmaxf(m_prev, block_max)
     *     // alpha = isfinite(m_prev) ? expf(m_prev - m_new) : 0.0f
     *     // if (alpha != 1.0f) vec_scale_f32_neon(acc, alpha, DV)
     *     // l_new = l_prev * alpha
     *     //
     *     // Accumulate V rows (4 at a time):
     *     // for (u = 0; u + 3 < cur; u += 4) {
     *     //     w0..w3 = expf(scores[u+0..3] - m_new)
     *     //     l_new += w0+w1+w2+w3
     *     //     vec_fma4_f32_neon(acc,
     *     //         v_base+(kb+u+0)*DV, w0,
     *     //         v_base+(kb+u+1)*DV, w1,
     *     //         v_base+(kb+u+2)*DV, w2,
     *     //         v_base+(kb+u+3)*DV, w3, DV)
     *     // }
     *     // Handle remainder with vec_fma_f32_neon.
     *     //
     *     // m_prev = m_new; l_prev = l_new;
     * }
     *
     * // Final normalization:
     * // if (l_prev > 0) vec_copy_scaled_f32_neon(o_row, acc, 1/l_prev, DV)
     * // else            memset(o_row, 0, DV*sizeof(float))
     */
}

int sdpa_neon(const SDPAParams *params)
{
    if (!params || !params->q || !params->k || !params->v || !params->out)
        return -1;

    float *scores = aligned_alloc_f32((size_t)params->kv_block);
    float *acc    = aligned_alloc_f32((size_t)params->DV);
    if (!scores || !acc) {
        aligned_free_f32(scores);
        aligned_free_f32(acc);
        return -1;
    }

    for (int b = 0; b < params->B; b++)
        for (int h = 0; h < params->H; h++)
            for (int m = 0; m < params->M; m++)
                attention_row_neon(params, b, h, m, scores, acc);

    aligned_free_f32(scores);
    aligned_free_f32(acc);
    return 0;
}

/* Stubs */
int sdpa_naive(const SDPAParams *p)    { (void)p; return -1; }
int sdpa_online(const SDPAParams *p)   { (void)p; return -1; }
int sdpa_threaded(const SDPAParams *p) { (void)p; return -1; }
