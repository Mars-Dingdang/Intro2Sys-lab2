/*
 * task4.c -- Task 4: Multi-threaded SDPA with NEON.
 *
 * Distribute the B*H*M query rows across multiple pthreads.
 * Each thread computes its assigned rows using the NEON-accelerated
 * online softmax from Task 3.  Since each thread writes to disjoint
 * output rows, no synchronization is needed on the output tensor.
 *
 * Build & test:
 *   make task4
 *   make check_task4
 *
 * Run with different thread counts:
 *   ./task4 --data data/large/meta.txt --threads 1
 *   ./task4 --data data/large/meta.txt --threads 2
 *   ./task4 --data data/large/meta.txt --threads 4 --pin-cores
 */
#define _GNU_SOURCE
#include "sdpa.h"
#include "sdpa_utils.h"
#include "simd.h"
#include <pthread.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <unistd.h>

#if defined(__linux__)
#include <sched.h>
#endif
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(__linux__)
#include <sched.h>
#endif
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(__linux__)
typedef pthread_barrier_t SDPABarrier;
static int sdpa_barrier_init(SDPABarrier *b, unsigned count) {
    return pthread_barrier_init(b, NULL, count);
}
static int sdpa_barrier_wait(SDPABarrier *b) {
    return pthread_barrier_wait(b);
}
static int sdpa_barrier_destroy(SDPABarrier *b) {
    return pthread_barrier_destroy(b);
}
#else // for macOS
typedef struct {
    pthread_mutex_t mutex;
    pthread_cond_t cond;
    unsigned count;
    unsigned trip;
    unsigned generation;
} SDPABarrier;

static int sdpa_barrier_init(SDPABarrier *b, unsigned count) {
    if (!b || count == 0) return -1;
    b->count = 0;
    b->trip = count;
    b->generation = 0;
    if (pthread_mutex_init(&b->mutex, NULL) != 0) return -1;
    if (pthread_cond_init(&b->cond, NULL) != 0) {
        pthread_mutex_destroy(&b->mutex);
        return -1;
    }
    return 0;
}

static int sdpa_barrier_wait(SDPABarrier *b) {
    pthread_mutex_lock(&b->mutex);
    unsigned gen = b->generation;
    b->count++;
    if (b->count == b->trip) {
        b->generation++;
        b->count = 0;
        pthread_cond_broadcast(&b->cond);
        pthread_mutex_unlock(&b->mutex);
        return 1;
    }
    while (gen == b->generation)
        pthread_cond_wait(&b->cond, &b->mutex);
    pthread_mutex_unlock(&b->mutex);
    return 0;
}

static int sdpa_barrier_destroy(SDPABarrier *b) {
    int rc1 = pthread_cond_destroy(&b->cond);
    int rc2 = pthread_mutex_destroy(&b->mutex);
    return (rc1 == 0 && rc2 == 0) ? 0 : -1;
}
#endif


/*
 * TODO: Define a WorkerArgs struct containing:
 *   - Pointer to the SDPAParams
 *   - Thread ID
 *   - Per-thread workspace: scores[kv_block], acc[DV]
 *   - Pointer to a pthread_barrier_t (for inter-head synchronization)
 */

 typedef struct {
    const SDPAParams *p;
    int tid;
    int num_threads;
    int num_cores;
    float *scores;
    float *acc;
    SDPABarrier *barrier;
 } WorkerArgs;

/*
 * TODO: Implement a static helper function:
 *
 *   static void attention_row_threaded(const SDPAParams *p,
 *                                      int b, int h, int m,
 *                                      float *scores, float *acc)
 *
 * This should be the same NEON-accelerated online softmax as Task 3.
 * You can copy your Task 3 implementation here, or refactor to share code.
 */

 static void attention_row_threaded(const SDPAParams *p, int b, int h, int m, float *scores, float *acc) {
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
 }

/*
 * TODO: Implement the worker entry point:
 *
 *   static void *worker_entry(void *arg)
 *
 * Steps:
 *   1. Cast arg to WorkerArgs*.
 *   2. (Optional) Pin this thread to a CPU core:
 *        #ifdef __linux__
 *        if (p->pin_threads_to_cores) {
 *            cpu_set_t cpuset;
 *            CPU_ZERO(&cpuset);
 *            CPU_SET(tid % num_cores, &cpuset);
 *            pthread_setaffinity_np(pthread_self(), sizeof(cpuset), &cpuset);
 *        }
 *        #endif
 *   3. Process assigned query rows, calling attention_row_threaded
 *      for each.
 *
 * IMPORTANT -- Cache-friendly work distribution:
 *
 *   The Pi 4B has a 1 MB L2 cache SHARED by all 4 cores.
 *   Each attention head's K+V working set is ~256 KB (large dataset).
 *
 *   Naive approach: give each thread a contiguous block of all B*H*M rows.
 *   This means 4 threads work on 4 DIFFERENT heads simultaneously,
 *   needing 4 x 256 KB = 1 MB in L2 -> cache thrashing, SLOWER at 4 threads.
 *
 *   Better approach: ALL threads cooperate on the SAME head at a time,
 *   splitting the M query rows.  Use pthread_barrier_wait() between heads:
 *
 *     int rows_per = (M + num_threads - 1) / num_threads;
 *     int m_begin = tid * rows_per;
 *     int m_end   = min(m_begin + rows_per, M);
 *
 *     for (b = 0..B, h = 0..H):
 *         for (m = m_begin .. m_end):
 *             attention_row(p, b, h, m, scores, acc)
 *         pthread_barrier_wait(&barrier)     // all threads finish this head
 *
 *   This keeps only ONE head's K+V in L2 at a time (256 KB), fitting easily.
 */

 static void *worker_entry(void *arg) {
    WorkerArgs *args = (WorkerArgs *)arg;
    const SDPAParams *p = args->p;
    int tid = args->tid;
    int num_threads = args->num_threads;
    int num_cores = args->num_cores;
    float *scores = args->scores;
    float *acc = args->acc;
    SDPABarrier *barrier = args->barrier;

#ifdef __linux__
    if (p->pin_threads_to_cores) {
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        CPU_SET(tid % num_cores, &cpuset);
        pthread_setaffinity_np(pthread_self(), sizeof(cpuset), &cpuset);
    }
#endif

    const int rows_per_thread = (p->M + num_threads - 1) / num_threads;
    const int m_begin = tid * rows_per_thread;
    const int m_end = (m_begin + rows_per_thread < p->M) ? (m_begin + rows_per_thread) : p->M;
    for(int b = 0; b < p->B; ++ b) {
        for(int h = 0; h < p->H; ++ h) {
            for(int m = m_begin; m < m_end; ++ m) 
                attention_row_threaded(p, b, h, m, scores, acc);
            sdpa_barrier_wait(barrier);
        }
    }
    return NULL;
 }

int sdpa_threaded(const SDPAParams *params)
{
    if (!params || !params->q || !params->k || !params->v || !params->out)
        return -1;

    /*
     * TODO: Implement multi-threaded SDPA.
     *
     * Steps:
     *   1. Determine num_threads:
     *        int ncpus = sdpa_num_cpus();   // provided in sdpa_utils.h
     *        Clamp to [1, min(ncpus, M)]
     *   2. Allocate per-thread workspace (scores, acc) with aligned_alloc_f32
     *   3. Initialize pthread_barrier_t for num_threads participants
     *   4. Launch threads with pthread_create
     *   5. Join all threads with pthread_join
     *   6. Destroy barrier, free all workspaces
     *
     * Single-thread fast path: if num_threads == 1, skip pthread overhead
     * and call the attention function directly in a loop.
     */

    int ncpus = sdpa_num_cpus();
    int num_threads = (params->num_threads > 0) ? params->num_threads : ncpus;
    if(num_threads > ncpus) num_threads = ncpus;
    if(num_threads > params->M) num_threads = params->M;

    if(num_threads == 1) {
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
                    attention_row_threaded(params, b, h, m, scores, acc);
        aligned_free_f32(scores);
        aligned_free_f32(acc);
        return 0;
    }

    pthread_t *threads = (pthread_t *)malloc((size_t)num_threads * sizeof(pthread_t));
    WorkerArgs *args = (WorkerArgs *)calloc((size_t)num_threads, sizeof(WorkerArgs));
    if (!threads || !args) {
        free(threads);
        free(args);
        return -1;
    }
    SDPABarrier barrier;
    if (sdpa_barrier_init(&barrier, (unsigned)num_threads) != 0) {
        free(threads);
        free(args);
        return -1;
    }
    int created = 0;
    int rc = 0;
    for (int t = 0; t < num_threads; ++t) {
        args[t].p = params;
        args[t].tid = t;
        args[t].num_threads = num_threads;
        args[t].num_cores = ncpus;
        args[t].barrier = &barrier;
        args[t].scores = aligned_alloc_f32((size_t)params->kv_block);
        args[t].acc = aligned_alloc_f32((size_t)params->DV);
        if (!args[t].scores || !args[t].acc) {
            rc = -1;
            break;
        }
        if (pthread_create(&threads[t], NULL, worker_entry, &args[t]) != 0) {
            rc = -1;
            break;
        }
        created++;
    }

    for (int t = 0; t < created; ++t) pthread_join(threads[t], NULL);
    sdpa_barrier_destroy(&barrier);
    for (int t = 0; t < num_threads; ++t) {
        aligned_free_f32(args[t].scores);
        aligned_free_f32(args[t].acc);
    }
    free(args);
    free(threads);
    return rc;
    // return -1; /* placeholder -- replace with your implementation */
}

/* Stubs */
int sdpa_naive(const SDPAParams *p)  { (void)p; return -1; }
int sdpa_online(const SDPAParams *p) { (void)p; return -1; }
int sdpa_neon(const SDPAParams *p)   { (void)p; return -1; }
