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
    return dot_f32_scalar(a, b, n);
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
    *s0 = dot_f32_scalar(q, k0, d);
    *s1 = dot_f32_scalar(q, k1, d);
    *s2 = dot_f32_scalar(q, k2, d);
    *s3 = dot_f32_scalar(q, k3, d);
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
    vec_scale_f32_scalar(x, a, n);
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
    vec_fma_f32_scalar(dst, src, a, n);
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
    vec_fma4_f32_scalar(dst, x0, a0, x1, a1, x2, a2, x3, a3, n);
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
    vec_copy_scaled_f32_scalar(dst, src, a, n);
}
