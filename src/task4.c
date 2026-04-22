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

/*
 * TODO: Define a WorkerArgs struct containing:
 *   - Pointer to the SDPAParams
 *   - Thread ID
 *   - Per-thread workspace: scores[kv_block], acc[DV]
 *   - Pointer to a pthread_barrier_t (for inter-head synchronization)
 */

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

    return -1; /* placeholder -- replace with your implementation */
}

/* Stubs */
int sdpa_naive(const SDPAParams *p)  { (void)p; return -1; }
int sdpa_online(const SDPAParams *p) { (void)p; return -1; }
int sdpa_neon(const SDPAParams *p)   { (void)p; return -1; }
