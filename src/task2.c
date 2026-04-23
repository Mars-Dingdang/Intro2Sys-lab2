/*
 * task2.c -- Task 2: Online (blocked) softmax SDPA (single-threaded).
 *
 * Instead of materializing all N scores and doing a two-pass softmax,
 * this version processes K/V in blocks of kv_block rows and maintains
 * running softmax statistics (m_prev, l_prev, acc).  This is the
 * key insight behind FlashAttention.
 *
 * Build & test:
 *   make task2
 *   make check_task2
 */
#include "sdpa.h"
#include "sdpa_utils.h"
#include <math.h>
#include <string.h>

/*
 * Process one query row (b, h, m) using the online softmax algorithm.
 *
 * Parameters:
 *   p      -- SDPA parameters (tensors, dimensions, scale, kv_block)
 *   b,h,m  -- which query row to process
 *   scores -- pre-allocated workspace of size [kv_block]
 *   acc    -- pre-allocated workspace of size [DV]
 */
static void attention_row_online(const SDPAParams *p,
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

    /* Initialize running softmax state. */
    memset(acc, 0, (size_t)DV * sizeof(float));
    float m_prev = -INFINITY;   /* running max of scores   */
    float l_prev = 0.0f;        /* running sum of exp(...) */

    /*
     * TODO: Process K/V in blocks of BK rows.
     *
     * for (int kb = 0; kb < N; kb += BK) {
     *     int cur = min(BK, N - kb);  // rows in this block
     *
     *     // --- Phase A: Compute scores for this block ---
     *     //   for t in [0, cur):
     *     //       scores[t] = dot(q_row, K[kb+t], D) * scale
     *     //   block_max = max(scores[0..cur-1])
     *
     *     // --- Phase B: Update online softmax ---
     *     //   m_new = fmaxf(m_prev, block_max)
     *     //
     *     //   // Rescale previous accumulation to account for new max:
     *     //   alpha = isfinite(m_prev) ? expf(m_prev - m_new) : 0.0f
     *     //   for dv in [0, DV):  acc[dv] *= alpha
     *     //   l_new = l_prev * alpha
     *     //
     *     //   // Accumulate this block's contribution:
     *     //   for t in [0, cur):
     *     //       w = expf(scores[t] - m_new)
     *     //       l_new += w
     *     //       for dv in [0, DV):  acc[dv] += w * V[kb+t, dv]
     *     //
     *     //   m_prev = m_new
     *     //   l_prev = l_new
     * }
     */

    for(int kb = 0; kb < N; kb += BK) {
        int cur = (BK < N - kb) ? BK : (N - kb); // rows in this block
        float block_max = -INFINITY;
        for(int t = 0; t < cur; ++ t) {
            float score = 0.0f;
            const float *k_row = k_base + (size_t)(kb + t) * D;
            for(int d = 0; d < D; ++ d) {
                score += q_row[d] * k_row[d];
            }
            // float *q_now = q_row; // pointer to current element in q_row
            // float *k_now = k_row;
            // int d = 0;
            // for(; d < D; d += 8) { // loop unrolling by 8 for better performance
            //     score += *(q_now ++) * *(k_now ++);
            //     score += *(q_now ++) * *(k_now ++);
            //     score += *(q_now ++) * *(k_now ++);
            //     score += *(q_now ++) * *(k_now ++);
            //     score += *(q_now ++) * *(k_now ++);
            //     score += *(q_now ++) * *(k_now ++);
            //     score += *(q_now ++) * *(k_now ++);
            //     score += *(q_now ++) * *(k_now ++);
            // }
            // for(; d < D; ++ d) {
            //     score += *(q_now ++) * *(k_now ++);
            // }
            scores[t] = score * scale;
            block_max = fmaxf(block_max, scores[t]);
        }

        float m_new = fmaxf(m_prev, block_max);
        float alpha = isfinite(m_prev) ? expf(m_prev - m_new) : 0.0f;
        for(int dv = 0; dv < DV; ++ dv) acc[dv] *= alpha;
        float l_new = l_prev * alpha;
        for(int t = 0; t < cur; ++ t) {
            float w = expf(scores[t] - m_new);
            l_new += w;
            const float *v_row = v_base + (size_t)(kb + t) * DV;
            for(int dv = 0; dv < DV; ++ dv) {
                acc[dv] += w * v_row[dv];
            }
        }

        m_prev = m_new;
        l_prev = l_new;
    }

    /*
     * TODO: Final normalization.
     *
     *   if (l_prev > 0)
     *       for dv in [0, DV):  o_row[dv] = acc[dv] / l_prev
     *   else
     *       memset(o_row, 0, DV * sizeof(float))
     */

     if(l_prev > 0) {
        for(int dv = 0; dv < DV; ++ dv) o_row[dv] = acc[dv] / l_prev;
     }
     else {
        memset(o_row, 0, (size_t)DV * sizeof(float));
     }
}

int sdpa_online(const SDPAParams *params)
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
                attention_row_online(params, b, h, m, scores, acc);

    aligned_free_f32(scores);
    aligned_free_f32(acc);
    return 0;
}

/* Stubs for other tasks. */
int sdpa_naive(const SDPAParams *p)    { (void)p; return -1; }
int sdpa_neon(const SDPAParams *p)     { (void)p; return -1; }
int sdpa_threaded(const SDPAParams *p) { (void)p; return -1; }
