import numpy as np
from time import perf_counter
import numba
import matplotlib.pyplot as plt

# Naive matrix multiplication
def naive_matrix_multiply(A, B):
    m, n = A.shape
    n, p = B.shape
    C = np.zeros((m, p))
    for i in range(m):
        for j in range(p):
            for k in range(n):
                C[i, j] += A[i, k] * B[k, j]
    return C

# Cache-aware matrix multiplication (block-based)
@numba.jit(nopython=True)
def cache_aware_matrix_multiply(A, B, block_size=64):
    m, n = A.shape
    n, p = B.shape
    C = np.zeros((m, p))
    for i in range(0, m, block_size):
        for j in range(0, p, block_size):
            for k in range(0, n, block_size):
                for ii in range(i, min(i + block_size, m)):
                    for jj in range(j, min(j + block_size, p)):
                        for kk in range(k, min(k + block_size, n)):
                            C[ii, jj] += A[ii, kk] * B[kk, jj]
    return C

# Plotting function
def plot_results(sizes, naive_times, cache_times):
    x = np.arange(len(sizes))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.bar(x - width/2, naive_times, width, label='Naive', color='skyblue')
    ax.bar(x + width/2, cache_times, width, label='Cache-Aware', color='lightgreen')

    ax.set_ylabel('Execution Time (seconds)')
    ax.set_xlabel('Matrix Size (n x n)')
    ax.set_title('Execution Times: Naive vs. Cache-Aware Matrix Multiplication')
    ax.set_xticks(x)
    ax.set_xticklabels(sizes)
    ax.legend()

    plt.savefig('execution_times.png')
    plt.show()

# Test the implementations for multiple sizes
def main():
    sizes = [500, 1000, 2000]
    naive_times = []
    cache_times = []

    for n in sizes:
        A = np.random.rand(n, n)
        B = np.random.rand(n, n)

        # Naive implementation
        start = perf_counter()
        C_naive = naive_matrix_multiply(A, B)
        naive_time = perf_counter() - start
        naive_times.append(naive_time)
        print(f"Naive {n}x{n} time: {naive_time:.2f} seconds")

        # Cache-aware implementation
        start = perf_counter()
        C_cache = cache_aware_matrix_multiply(A, B)
        cache_time = perf_counter() - start
        cache_times.append(cache_time)
        print(f"Cache-aware {n}x{n} time: {cache_time:.2f} seconds")

        # Verify correctness
        np.testing.assert_almost_equal(C_naive, C_cache, decimal=5)

    return naive_times, cache_times

if __name__ == "__main__":
    naive_times, cache_times = main()
    plot_results([500, 1000, 2000], naive_times, cache_times)