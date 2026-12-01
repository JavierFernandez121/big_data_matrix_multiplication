/*
 * Assignment 4: the multiplication kernel shared by all versions.
 *
 * Compiled as a shared library (blockkernel.dll on Windows, libblockkernel.so
 * on Linux) and called from Python with ctypes, so that the sequential, the
 * parallel and the distributed versions run exactly the same machine code.
 *
 *   block_matmul_add   C (m x p) += A (m x k) * B (k x p), row-major,
 *                      cache-blocked i-k-j with blocks of bs x bs elements.
 *                      This is the blocked method of Assignment 2, generalised
 *                      to rectangular tiles. Single-threaded.
 *   sequential_matmul  C (n x n) = A * B with the same blocked loops, one
 *                      thread, no OpenMP (the sequential baseline).
 *   parallel_matmul    C (n x n) = A * B with OpenMP threads: each thread
 *                      computes whole row-blocks of C with block_matmul_add.
 *                      Row-blocks of C are disjoint, so no two threads write
 *                      the same element (no locks needed).
 *
 * Build:
 *   gcc -O2 -fopenmp -shared -o blockkernel.dll blockkernel.c        (Windows)
 *   gcc -O2 -fopenmp -shared -fPIC -o libblockkernel.so blockkernel.c (Linux)
 */

#include <string.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

/* C (m x p) += A (m x k) * B (k x p); lda, ldb, ldc are the row lengths. */
static void blocked(const double *a, const double *b, double *c,
                    int m, int k, int p, int lda, int ldb, int ldc, int bs) {
    for (int ii = 0; ii < m; ii += bs)
        for (int kk = 0; kk < k; kk += bs)
            for (int jj = 0; jj < p; jj += bs) {
                int i_end = ii + bs < m ? ii + bs : m;
                int k_end = kk + bs < k ? kk + bs : k;
                int j_end = jj + bs < p ? jj + bs : p;
                for (int i = ii; i < i_end; i++)
                    for (int q = kk; q < k_end; q++) {
                        double aiq = a[(size_t)i * lda + q];
                        for (int j = jj; j < j_end; j++)
                            c[(size_t)i * ldc + j] += aiq * b[(size_t)q * ldb + j];
                    }
            }
}

EXPORT void block_matmul_add(const double *a, const double *b, double *c,
                             int m, int k, int p, int bs) {
    blocked(a, b, c, m, k, p, k, p, p, bs);
}

/* Sequential baseline: C (n x n) = A * B, one thread, no OpenMP. */
EXPORT void sequential_matmul(const double *a, const double *b, double *c, int n, int bs) {
    memset(c, 0, (size_t)n * n * sizeof(double));
    blocked(a, b, c, n, n, n, n, n, n, bs);
}

EXPORT void parallel_matmul(const double *a, const double *b, double *c,
                            int n, int bs, int threads) {
    memset(c, 0, (size_t)n * n * sizeof(double));
    int row_blocks = (n + bs - 1) / bs;
    #pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
    for (int r = 0; r < row_blocks; r++) {
        int i0 = r * bs;
        int rows = i0 + bs < n ? bs : n - i0;
        blocked(a + (size_t)i0 * n, b, c + (size_t)i0 * n, rows, n, n, n, n, n, bs);
    }
}
