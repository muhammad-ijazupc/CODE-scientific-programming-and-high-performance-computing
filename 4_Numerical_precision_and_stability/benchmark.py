
import numpy as np
import time
import csv
import statistics


def matrix_vector_multiplication(A, x, y):
    np.matmul(A, x, out=y)
    return y


def matrix_matrix_multiplication(A, B, C):
    np.matmul(A, B, out=C)
    return C


# Benchmark settings
problem_sizes = [128, 256, 512, 1024, 2048]

repeats = 10
mv_inner_repeats = 100
mm_inner_repeats = 2

results = []

for dtype in [np.float32, np.float64]:

    print("\n======================================")
    print("Data type:", dtype.__name__)
    print("======================================")

    for N in problem_sizes:

        # Initialize arrays outside timed region
        A = np.full((N, N), 1.0, dtype=dtype)
        B = np.full((N, N), 2.0, dtype=dtype)
        x = np.full(N, 3.0, dtype=dtype)

        y = np.empty(N, dtype=dtype)
        C = np.empty((N, N), dtype=dtype)

        itemsize = A.itemsize

        # Warm-up runs
        matrix_vector_multiplication(A, x, y)
        matrix_matrix_multiplication(A, B, C)

        # Matrix-vector benchmarking
        mv_times = []

        for _ in range(repeats):

            start = time.perf_counter()

            for _ in range(mv_inner_repeats):
                matrix_vector_multiplication(A, x, y)

            end = time.perf_counter()

            mv_times.append(
                (end - start) / mv_inner_repeats
            )

        mv_time = statistics.median(mv_times)

        mv_flops = 2 * N**2 - N
        mv_bytes = (N**2 + 2*N) * itemsize

        mv_gflops = mv_flops / mv_time / 1e9
        mv_bandwidth = mv_bytes / mv_time / 1e9

        # Matrix-matrix benchmarking
        mm_times = []

        for _ in range(repeats):

            start = time.perf_counter()

            for _ in range(mm_inner_repeats):
                matrix_matrix_multiplication(A, B, C)

            end = time.perf_counter()

            mm_times.append(
                (end - start) / mm_inner_repeats
            )

        mm_time = statistics.median(mm_times)

        mm_flops = 2 * N**3 - N**2
        mm_bytes = 3 * N**2 * itemsize

        mm_gflops = mm_flops / mm_time / 1e9
        mm_bandwidth = mm_bytes / mm_time / 1e9

        # Store results
        results.append([
            dtype.__name__,
            N,
            mv_time,
            mv_gflops,
            mv_bandwidth,
            mm_time,
            mm_gflops,
            mm_bandwidth
        ])

        # Display results
        print(f"\nMatrix size: {N} x {N}")

        print("Matrix-vector:")
        print(f"  Time: {mv_time:.6f} seconds")
        print(f"  Performance: {mv_gflops:.4f} GFLOP/s")
        print(f"  Bandwidth: {mv_bandwidth:.4f} GB/s")

        print("Matrix-matrix:")
        print(f"  Time: {mm_time:.6f} seconds")
        print(f"  Performance: {mm_gflops:.4f} GFLOP/s")
        print(f"  Bandwidth: {mm_bandwidth:.4f} GB/s")


# Save benchmark results
with open("benchmark_results.csv", "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "dtype",
        "N",
        "mv_time",
        "mv_GFLOPS",
        "mv_GBps",
        "mm_time",
        "mm_GFLOPS",
        "mm_GBps"
    ])

    writer.writerows(results)


print("\nBenchmark completed successfully.")
print("Results saved to benchmark_results.csv")
