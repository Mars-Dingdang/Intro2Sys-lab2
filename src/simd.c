/*
 * simd.c -- Task 3: ARM NEON SIMD helper functions.
 *
 * Implement the NEON-optimized versions of each function below.
 * The scalar fallbacks (from simd.h) are used as placeholders so that
 * your code compiles and produces correct results before you add NEON.
 *
 * Key NEON intrinsics you will need:
 *
 *   float32x4_t vld1q_f32(const float *ptr)     -- load 4 floats
 *   void        vst1q_f32(float *ptr, float32x4_t v)  -- store 4 floats
 *   float32x4_t vdupq_n_f32(float val)           -- broadcast scalar
 *   float32x4_t vfmaq_f32(acc, a, b)             -- acc + a*b (FMA)
 *   float32x4_t vmulq_f32(a, b)                  -- a * b
 *   float32x4_t vaddq_f32(a, b)                  -- a + b
 *   float       vaddvq_f32(float32x4_t v)        -- horizontal sum (aarch64)
 *
 * Optimization strategy:
 *   - Process 16 elements per loop iteration (4 NEON loads of 4 floats).
 *   - Use 4 independent accumulators to hide the FMA pipeline latency
 *     on Cortex-A72 (~4 cycles).
 *   - Handle remainder elements (n % 16) with a scalar tail loop.
 *
 * Build & test:
 *   make task3
 *   make check_task3
 */
#include "sdpa.h"
#include "simd.h"

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

/* ------------------------------------------------------------------ */
/* dot_f32_neon: dot product of a[0..n-1] and b[0..n-1]               */
/* ------------------------------------------------------------------ */
float dot_f32_neon(const float *RESTRICT a,
                   const float *RESTRICT b, int n)
{
    /*
     * TODO: Replace the scalar fallback with a NEON implementation.
     *
     * Suggested approach:
     *   float32x4_t acc0 = vdupq_n_f32(0.0f);
     *   float32x4_t acc1 = vdupq_n_f32(0.0f);
     *   float32x4_t acc2 = vdupq_n_f32(0.0f);
     *   float32x4_t acc3 = vdupq_n_f32(0.0f);
     *
     *   for (; i + 15 < n; i += 16) {
     *       acc0 = vfmaq_f32(acc0, vld1q_f32(a+i+0),  vld1q_f32(b+i+0));
     *       acc1 = vfmaq_f32(acc1, vld1q_f32(a+i+4),  vld1q_f32(b+i+4));
     *       acc2 = vfmaq_f32(acc2, vld1q_f32(a+i+8),  vld1q_f32(b+i+8));
     *       acc3 = vfmaq_f32(acc3, vld1q_f32(a+i+12), vld1q_f32(b+i+12));
     *   }
     *   // Combine: acc = acc0+acc1+acc2+acc3, then vaddvq_f32(acc)
     *   // Scalar tail loop for remainder.
     */
#if defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f);
    float32x4_t acc3 = vdupq_n_f32(0.0f);

    int i = 0;
    for (; i + 15 < n; i += 16) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i + 0), vld1q_f32(b + i + 0));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        acc2 = vfmaq_f32(acc2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        acc3 = vfmaq_f32(acc3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    float32x4_t acc = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    float sum = vaddvq_f32(acc);
    // Scalar tail loop
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
#else
    return dot_f32_scalar(a, b, n);
#endif
}

/* ------------------------------------------------------------------ */
/* dot4_f32_neon: 4 simultaneous dot products q.k0, q.k1, q.k2, q.k3 */
/* ------------------------------------------------------------------ */
void dot4_f32_neon(const float *RESTRICT q,
                   const float *RESTRICT k0,
                   const float *RESTRICT k1,
                   const float *RESTRICT k2,
                   const float *RESTRICT k3,
                   int d,
                   float *s0, float *s1, float *s2, float *s3)
{
    /*
     * TODO: Replace with NEON.  Load the same q chunk once, multiply
     * against each of k0..k3, accumulate into 4 separate accumulators.
     *
     * This amortizes the cost of loading q across 4 dot products.
     */

#if defined(__aarch64__)
    float32x4_t acc0_0 = vdupq_n_f32(0.0f); 
    float32x4_t acc1_0 = vdupq_n_f32(0.0f); 
    float32x4_t acc2_0 = vdupq_n_f32(0.0f); 
    float32x4_t acc3_0 = vdupq_n_f32(0.0f);

    float32x4_t acc0_1 = vdupq_n_f32(0.0f); 
    float32x4_t acc1_1 = vdupq_n_f32(0.0f); 
    float32x4_t acc2_1 = vdupq_n_f32(0.0f); 
    float32x4_t acc3_1 = vdupq_n_f32(0.0f);

    float32x4_t acc0_2 = vdupq_n_f32(0.0f); 
    float32x4_t acc1_2 = vdupq_n_f32(0.0f); 
    float32x4_t acc2_2 = vdupq_n_f32(0.0f); 
    float32x4_t acc3_2 = vdupq_n_f32(0.0f);

    float32x4_t acc0_3 = vdupq_n_f32(0.0f); 
    float32x4_t acc1_3 = vdupq_n_f32(0.0f); 
    float32x4_t acc2_3 = vdupq_n_f32(0.0f); 
    float32x4_t acc3_3 = vdupq_n_f32(0.0f); 

    int i = 0;
    for(; i + 15 < d; i += 16) {
        float32x4_t q_vec0 = vld1q_f32(q + i + 0);
        float32x4_t q_vec1 = vld1q_f32(q + i + 4);
        float32x4_t q_vec2 = vld1q_f32(q + i + 8);
        float32x4_t q_vec3 = vld1q_f32(q + i + 12);

        acc0_0 = vfmaq_f32(acc0_0, q_vec0, vld1q_f32(k0 + i + 0));
        acc1_0 = vfmaq_f32(acc1_0, q_vec1, vld1q_f32(k0 + i + 4));
        acc2_0 = vfmaq_f32(acc2_0, q_vec2, vld1q_f32(k0 + i + 8));
        acc3_0 = vfmaq_f32(acc3_0, q_vec3, vld1q_f32(k0 + i + 12));

        acc0_1 = vfmaq_f32(acc0_1, q_vec0, vld1q_f32(k1 + i + 0));
        acc1_1 = vfmaq_f32(acc1_1, q_vec1, vld1q_f32(k1 + i + 4));
        acc2_1 = vfmaq_f32(acc2_1, q_vec2, vld1q_f32(k1 + i + 8));
        acc3_1 = vfmaq_f32(acc3_1, q_vec3, vld1q_f32(k1 + i + 12));

        acc0_2 = vfmaq_f32(acc0_2, q_vec0, vld1q_f32(k2 + i + 0));
        acc1_2 = vfmaq_f32(acc1_2, q_vec1, vld1q_f32(k2 + i + 4));
        acc2_2 = vfmaq_f32(acc2_2, q_vec2, vld1q_f32(k2 + i + 8));
        acc3_2 = vfmaq_f32(acc3_2, q_vec3, vld1q_f32(k2 + i + 12));

        acc0_3 = vfmaq_f32(acc0_3, q_vec0, vld1q_f32(k3 + i + 0));
        acc1_3 = vfmaq_f32(acc1_3, q_vec1, vld1q_f32(k3 + i + 4));
        acc2_3 = vfmaq_f32(acc2_3, q_vec2, vld1q_f32(k3 + i + 8));
        acc3_3 = vfmaq_f32(acc3_3, q_vec3, vld1q_f32(k3 + i + 12));
    }
    float32x4_t acc0 = vaddq_f32(vaddq_f32(acc0_0, acc1_0), vaddq_f32(acc2_0, acc3_0));
    float32x4_t acc1 = vaddq_f32(vaddq_f32(acc0_1, acc1_1), vaddq_f32(acc2_1, acc3_1));
    float32x4_t acc2 = vaddq_f32(vaddq_f32(acc0_2, acc1_2), vaddq_f32(acc2_2, acc3_2));
    float32x4_t acc3 = vaddq_f32(vaddq_f32(acc0_3, acc1_3), vaddq_f32(acc2_3, acc3_3));
    float sum0 = vaddvq_f32(acc0);
    float sum1 = vaddvq_f32(acc1);
    float sum2 = vaddvq_f32(acc2);
    float sum3 = vaddvq_f32(acc3);
    for(; i < d; ++ i) {
        sum0 += q[i] * k0[i];
        sum1 += q[i] * k1[i];
        sum2 += q[i] * k2[i];
        sum3 += q[i] * k3[i];
    }
    *s0 = sum0;
    *s1 = sum1;
    *s2 = sum2;
    *s3 = sum3;

#else
    *s0 = dot_f32_scalar(q, k0, d);
    *s1 = dot_f32_scalar(q, k1, d);
    *s2 = dot_f32_scalar(q, k2, d);
    *s3 = dot_f32_scalar(q, k3, d);
#endif
}

/* ------------------------------------------------------------------ */
/* vec_scale_f32_neon: x[i] *= a                                      */
/* ------------------------------------------------------------------ */
void vec_scale_f32_neon(float *RESTRICT x, float a, int n)
{
    /*
     * TODO: Replace with NEON.
     *   float32x4_t av = vdupq_n_f32(a);
     *   // Process 16 per iteration with vmulq_f32 + vst1q_f32
     */
#if defined(__aarch64__)
    float32x4_t av = vdupq_n_f32(a);
    int i = 0;
    for(; i + 15 < n; i += 16) {
        float32x4_t x0 = vld1q_f32(x + i + 0);
        float32x4_t x1 = vld1q_f32(x + i + 4);
        float32x4_t x2 = vld1q_f32(x + i + 8);
        float32x4_t x3 = vld1q_f32(x + i + 12);
        x0 = vmulq_f32(x0, av);
        x1 = vmulq_f32(x1, av);
        x2 = vmulq_f32(x2, av);
        x3 = vmulq_f32(x3, av);
        vst1q_f32(x + i + 0, x0);
        vst1q_f32(x + i + 4, x1);
        vst1q_f32(x + i + 8, x2);
        vst1q_f32(x + i + 12, x3);
    }
    for(; i < n; ++ i) x[i] *= a;
#else
    vec_scale_f32_scalar(x, a, n);
#endif
}

/* ------------------------------------------------------------------ */
/* vec_fma_f32_neon: dst[i] += a * src[i]                             */
/* ------------------------------------------------------------------ */
void vec_fma_f32_neon(float *RESTRICT dst,
                      const float *RESTRICT src, float a, int n)
{
    /*
     * TODO: Replace with NEON.
     *   float32x4_t av = vdupq_n_f32(a);
     *   // load dst, vfmaq_f32(dst, src, av), store
     */
#if defined(__aarch64__)
    float32x4_t av = vdupq_n_f32(a);
    int i = 0;
    for(; i + 15 < n; i += 16) {
        float32x4_t dst0 = vld1q_f32(dst + i + 0);
        float32x4_t dst1 = vld1q_f32(dst + i + 4);
        float32x4_t dst2 = vld1q_f32(dst + i + 8);
        float32x4_t dst3 = vld1q_f32(dst + i + 12);
        float32x4_t src0 = vld1q_f32(src + i + 0);
        float32x4_t src1 = vld1q_f32(src + i + 4);
        float32x4_t src2 = vld1q_f32(src + i + 8);
        float32x4_t src3 = vld1q_f32(src + i + 12);
        dst0 = vfmaq_f32(dst0, src0, av);
        dst1 = vfmaq_f32(dst1, src1, av);
        dst2 = vfmaq_f32(dst2, src2, av);
        dst3 = vfmaq_f32(dst3, src3, av);
        vst1q_f32(dst + i + 0, dst0);
        vst1q_f32(dst + i + 4, dst1);
        vst1q_f32(dst + i + 8, dst2);
        vst1q_f32(dst + i + 12, dst3);
    }
    for(; i < n; ++ i) dst[i] += a * src[i];
#else
    vec_fma_f32_scalar(dst, src, a, n);
#endif
}

/* ------------------------------------------------------------------ */
/* vec_fma4_f32_neon: dst[i] += a0*x0[i]+a1*x1[i]+a2*x2[i]+a3*x3[i] */
/* ------------------------------------------------------------------ */
void vec_fma4_f32_neon(float *RESTRICT dst,
                       const float *RESTRICT x0, float a0,
                       const float *RESTRICT x1, float a1,
                       const float *RESTRICT x2, float a2,
                       const float *RESTRICT x3, float a3,
                       int n)
{
    /*
     * TODO: Replace with NEON.
     * Process 16 elements per iteration.  For each group of 4:
     *   load dst[i..i+3]
     *   vfmaq_f32(d, x0_chunk, av0)
     *   vfmaq_f32(d, x1_chunk, av1)
     *   vfmaq_f32(d, x2_chunk, av2)
     *   vfmaq_f32(d, x3_chunk, av3)
     *   store dst[i..i+3]
     */
#if defined(__aarch64__)
    float32x4_t av0 = vdupq_n_f32(a0); 
    float32x4_t av1 = vdupq_n_f32(a1); 
    float32x4_t av2 = vdupq_n_f32(a2); 
    float32x4_t av3 = vdupq_n_f32(a3);
    int i = 0;
    for(; i + 15 < n; i += 16) {
        float32x4_t dst0 = vld1q_f32(dst + i + 0); 
        float32x4_t dst1 = vld1q_f32(dst + i + 4); 
        float32x4_t dst2 = vld1q_f32(dst + i + 8); 
        float32x4_t dst3 = vld1q_f32(dst + i + 12);
        // float32x4_t x0_0 = vld1q_f32(x0 + i + 0); float32x4_t x0_1 = vld1q_f32(x0 + i + 4); float32x4_t x0_2 = vld1q_f32(x0 + i + 8); float32x4_t x0_3 = vld1q_f32(x0 + i + 12);
        // float32x4_t x1_0 = vld1q_f32(x1 + i + 0); float32x4_t x1_1 = vld1q_f32(x1 + i + 4); float32x4_t x1_2 = vld1q_f32(x1 + i + 8); float32x4_t x1_3 = vld1q_f32(x1 + i + 12);
        // float32x4_t x2_0 = vld1q_f32(x2 + i + 0); float32x4_t x2_1 = vld1q_f32(x2 + i + 4); float32x4_t x2_2 = vld1q_f32(x2 + i + 8); float32x4_t x2_3 = vld1q_f32(x2 + i + 12);
        // float32x4_t x3_0 = vld1q_f32(x3 + i + 0); float32x4_t x3_1 = vld1q_f32(x3 + i + 4); float32x4_t x3_2 = vld1q_f32(x3 + i + 8); float32x4_t x3_3 = vld1q_f32(x3 + i + 12);
        dst0 = vfmaq_f32(dst0, vld1q_f32(x0 + i + 0), av0); 
        dst1 = vfmaq_f32(dst1, vld1q_f32(x0 + i + 4), av0); 
        dst2 = vfmaq_f32(dst2, vld1q_f32(x0 + i + 8), av0); 
        dst3 = vfmaq_f32(dst3, vld1q_f32(x0 + i + 12), av0);

        dst0 = vfmaq_f32(dst0, vld1q_f32(x1 + i + 0), av1); 
        dst1 = vfmaq_f32(dst1, vld1q_f32(x1 + i + 4), av1); 
        dst2 = vfmaq_f32(dst2, vld1q_f32(x1 + i + 8), av1); 
        dst3 = vfmaq_f32(dst3, vld1q_f32(x1 + i + 12), av1);

        dst0 = vfmaq_f32(dst0, vld1q_f32(x2 + i + 0), av2); 
        dst1 = vfmaq_f32(dst1, vld1q_f32(x2 + i + 4), av2); 
        dst2 = vfmaq_f32(dst2, vld1q_f32(x2 + i + 8), av2); 
        dst3 = vfmaq_f32(dst3, vld1q_f32(x2 + i + 12), av2);

        dst0 = vfmaq_f32(dst0, vld1q_f32(x3 + i + 0), av3); 
        dst1 = vfmaq_f32(dst1, vld1q_f32(x3 + i + 4), av3); 
        dst2 = vfmaq_f32(dst2, vld1q_f32(x3 + i + 8), av3); 
        dst3 = vfmaq_f32(dst3, vld1q_f32(x3 + i + 12), av3);

        vst1q_f32(dst + i + 0, dst0); 
        vst1q_f32(dst + i + 4, dst1); 
        vst1q_f32(dst + i + 8, dst2); 
        vst1q_f32(dst + i + 12, dst3);
    }
    for(; i < n; ++ i) {
        dst[i] += a0 * x0[i] + a1 * x1[i] + a2 * x2[i] + a3 * x3[i];
    }
#else
    vec_fma4_f32_scalar(dst, x0, a0, x1, a1, x2, a2, x3, a3, n);
#endif
}

/* ------------------------------------------------------------------ */
/* vec_copy_scaled_f32_neon: dst[i] = a * src[i]                      */
/* ------------------------------------------------------------------ */
void vec_copy_scaled_f32_neon(float *RESTRICT dst,
                              const float *RESTRICT src,
                              float a, int n)
{
    /*
     * TODO: Replace with NEON.
     *   float32x4_t av = vdupq_n_f32(a);
     *   // vmulq_f32(vld1q_f32(src+i), av) -> vst1q_f32(dst+i, ...)
     */
#if defined(__aarch64__)
    float32x4_t av = vdupq_n_f32(a);
    int i = 0;
    for(; i + 15 < n; i += 16) {
        float32x4_t src0 = vld1q_f32(src + i + 0);
        float32x4_t src1 = vld1q_f32(src + i + 4);
        float32x4_t src2 = vld1q_f32(src + i + 8);
        float32x4_t src3 = vld1q_f32(src + i + 12);
        src0 = vmulq_f32(src0, av);
        src1 = vmulq_f32(src1, av);
        src2 = vmulq_f32(src2, av);
        src3 = vmulq_f32(src3, av);
        vst1q_f32(dst + i + 0, src0);
        vst1q_f32(dst + i + 4, src1);
        vst1q_f32(dst + i + 8, src2);
        vst1q_f32(dst + i + 12, src3);
    }
    for(; i < n; ++ i) dst[i] = src[i] * a;
#else
    vec_copy_scaled_f32_scalar(dst, src, a, n);
#endif
}
