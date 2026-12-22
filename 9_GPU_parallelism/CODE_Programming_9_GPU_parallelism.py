import time
import cupy as cp
import numpy as np


# ------------------------------------------------------------
# Benchmarking helper
# ------------------------------------------------------------

def benchmark(function, *args, gpu=False, repeats=7):
    """Return the median execution time in seconds."""

    # Warm-up
    function(*args)

    if gpu:
        cp.cuda.Stream.null.synchronize()

    times = []

    for _ in range(repeats):
        start = time.perf_counter()
        function(*args)

        if gpu:
            cp.cuda.Stream.null.synchronize()

        times.append(time.perf_counter() - start)

    return np.median(times)


# ------------------------------------------------------------
# 1. Getting started: CPU and GPU arrays
# ------------------------------------------------------------

def getting_started():

    print("\n" + "=" * 65)
    print("1. GETTING STARTED WITH CUPY")
    print("=" * 65)

    # print("CuPy version:", cp.__version__)
    # print("Number of CUDA devices:", cp.cuda.runtime.getDeviceCount())
    # cp.show_config()

    x_cpu = np.linspace(0.0, 10.0, 10**6, dtype=np.float32)
    x_gpu = cp.asarray(x_cpu)

    print("\nCPU array type:", type(x_cpu))
    print("GPU array type:", type(x_gpu))
    print("GPU array device:", x_gpu.device)

    # Element-wise operations are executed on the GPU.
    y_gpu = cp.sin(x_gpu) + x_gpu**2

    # Explicitly transfer the result back to the CPU.
    y_cpu = cp.asnumpy(y_gpu)

    print("Result shape:", y_cpu.shape)
    print("First five values:", y_cpu[:5])


# ------------------------------------------------------------
# 2. Asynchronous execution: why naive timing is wrong
# ------------------------------------------------------------

def asynchronous_execution():

    print("\n" + "=" * 65)
    print("2. ASYNCHRONOUS EXECUTION AND TIMING")
    print("(tip: open a separate terminal and run nvtop to watch GPU activity)")
    print("=" * 65)

    # Set up a large matrix multiplication to demonstrate asynchronous execution
    # Note that we deliberately use float64 to make the GPU work take even longer
    N = 10_000
    A = cp.random.rand(N, N, dtype=cp.float64)
    B = cp.random.rand(N, N, dtype=cp.float64)
    C = cp.empty((N, N), dtype=cp.float64)  # Pre-allocate output so allocation doesn't sync

    # This measures mainly the time needed to enqueue the GPU work.
    start = time.perf_counter()
    cp.matmul(A, B, out=C)
    enqueue_time = time.perf_counter() - start
    print(f"Time measured without synchronisation: {enqueue_time * 1e3:.4f} ms")

    # Correct host-side timing: include the synchronisation.
    cp.cuda.Stream.null.synchronize() # Wait for the queued work to finish.
    start = time.perf_counter()
    cp.matmul(A, B, out=C)
    cp.cuda.Stream.null.synchronize()
    complete_time = time.perf_counter() - start
    print(f"Time including synchronisation:       {complete_time * 1e3:.4f} ms")


# ------------------------------------------------------------
# 3. Small versus large workloads
# ------------------------------------------------------------


def problem_size_experiment():

    def operation_numpy(x):
        return np.sin(x) + x**2

    def operation_cupy(x):
        return cp.sin(x) + x**2

    print("\n" + "=" * 65)
    print("3. EFFECT OF PROBLEM SIZE")
    print("(GPU launch overhead and available parallel work)")
    print("=" * 65)

    sizes = [10**2, 10**3, 10**4, 10**5, 10**6, 10**7]

    print("Computation-only timings (input arrays already allocated):")

    for N in sizes:

        x_cpu = np.linspace(0.0, 10.0, N, dtype=np.float32)
        x_gpu = cp.asarray(x_cpu)

        cpu_time = benchmark(operation_numpy, x_cpu)
        gpu_time = benchmark(operation_cupy, x_gpu, gpu=True)

        print(
            f"N = {N:>9,} | "
            f"CPU = {cpu_time * 1e3:8.4f} ms | "
            f"GPU = {gpu_time * 1e3:8.4f} ms | "
            f"speedup = {cpu_time / gpu_time:7.2f}x"
        )

# ------------------------------------------------------------
# 4. Data transfers: keep data on the GPU
# ------------------------------------------------------------

def data_transfer_experiment():

    def workflow_numpy(x_cpu):
        y = np.sin(x_cpu)
        z = np.cos(y) + y**2
        return z

    def workflow_gpu_one_transfer(x_cpu):
        # Transfer once, perform all operations on the GPU, retrieve once.
        x_gpu = cp.asarray(x_cpu)
        y_gpu = cp.sin(x_gpu)
        z_gpu = cp.cos(y_gpu) + y_gpu**2
        return cp.asnumpy(z_gpu)

    def workflow_gpu_intermediate_transfer(x_cpu):
        # Deliberately transfer an intermediate result to the CPU and back.
        x_gpu = cp.asarray(x_cpu)
        y_gpu = cp.sin(x_gpu)

        y_cpu = cp.asnumpy(y_gpu)
        y_gpu = cp.asarray(y_cpu)

        z_gpu = cp.cos(y_gpu) + y_gpu**2
        return cp.asnumpy(z_gpu)

    print("\n" + "=" * 65)
    print("4. DATA TRANSFERS")
    print("=" * 65)

    N = 10**7
    x_cpu = np.linspace(0.0, 10.0, N, dtype=np.float32)

    cpu_time = benchmark(workflow_numpy, x_cpu)
    gpu_time = benchmark(workflow_gpu_one_transfer, x_cpu, gpu=True)
    gpu_extra_transfer_time = benchmark(workflow_gpu_intermediate_transfer, x_cpu, gpu=True)

    print(f"CPU complete workflow:                      {cpu_time * 1e3:.3f} ms")
    print(f"GPU: transfer once, compute, retrieve:      {gpu_time * 1e3:.3f} ms")
    print(f"GPU: extra (useless) intermediate transfer: {gpu_extra_transfer_time * 1e3:.3f} ms")

# ------------------------------------------------------------
# 5. Reductions on a two-dimensional dataset
# ------------------------------------------------------------

def reduction_experiment():

    def field_statistics_numpy(field):
        mean_value = np.mean(field) # Global reductions: one result for the entire array.
        min_value = np.min(field) # Global reductions: one result for the entire array.
        max_value = np.max(field) # Global reductions: one result for the entire array.
        row_means = np.mean(field, axis=1) # Axis reduction: one result per row.
        return mean_value, min_value, max_value, row_means

    def field_statistics_cupy(field):
        mean_value = cp.mean(field) # Global reductions: one result for the entire array.
        min_value = cp.min(field) # Global reductions: one result for the entire array.
        max_value = cp.max(field) # Global reductions: one result for the entire array.
        row_means = cp.mean(field, axis=1) # Axis reduction: one result per row.
        return mean_value, min_value, max_value, row_means

    print("\n" + "=" * 65)
    print("5. REDUCTIONS")
    print("=" * 65)

    rng = np.random.default_rng(42)
    field_cpu = rng.random((2048, 2048), dtype=np.float32)
    field_gpu = cp.asarray(field_cpu)

    cpu_time = benchmark(field_statistics_numpy, field_cpu)
    gpu_time = benchmark(field_statistics_cupy, field_gpu, gpu=True)

    print(f"CPU time: {cpu_time * 1e3:.3f} ms")
    print(f"GPU time: {gpu_time * 1e3:.3f} ms")
    print(f"Speedup:  {cpu_time / gpu_time:.2f}x")

    gpu_results = field_statistics_cupy(field_gpu)
    print("\nGlobal mean:", float(gpu_results[0].get()))
    print("Global minimum:", float(gpu_results[1].get()))
    print("Global maximum:", float(gpu_results[2].get()))
    print("Shape of row-wise means:", gpu_results[3].shape)

# ------------------------------------------------------------
# 6. Matrix multiplication: a different computational pattern
# ------------------------------------------------------------

def matrix_multiplication_experiment():

    def matrix_product_numpy(A, B):
        return A @ B


    def matrix_product_cupy(A, B):
        return A @ B

    print("\n" + "=" * 65)
    print("6. MATRIX MULTIPLICATION")
    print("(Reuse of input data and different computational pattern)")
    print("=" * 65)

    rng = np.random.default_rng(42)
    sizes = [256, 512, 1024]

    print("Computation-only timings (matrices already allocated):")

    for N in sizes:

        A_cpu = rng.random((N, N), dtype=np.float32)
        B_cpu = rng.random((N, N), dtype=np.float32)

        A_gpu = cp.asarray(A_cpu)
        B_gpu = cp.asarray(B_cpu)

        cpu_time = benchmark(matrix_product_numpy, A_cpu, B_cpu, repeats=5)
        gpu_time = benchmark(matrix_product_cupy, A_gpu, B_gpu, gpu=True, repeats=5)

        # Check numerical agreement for this problem size.
        C_cpu = matrix_product_numpy(A_cpu, B_cpu)
        C_gpu = matrix_product_cupy(A_gpu, B_gpu)
        np.testing.assert_allclose(C_cpu, cp.asnumpy(C_gpu), rtol=1e-4, atol=1e-4)

        print(
            f"N = {N:>4} | "
            f"CPU = {cpu_time * 1e3:8.3f} ms | "
            f"GPU = {gpu_time * 1e3:8.3f} ms | "
            f"speedup = {cpu_time / gpu_time:6.2f}x"
        )

# ------------------------------------------------------------
# 7. Intermediate arrays and operation fusion
# ------------------------------------------------------------

def fusion_experiment():

    def more_work_cupy(x):
        return cp.sin(x) + cp.cos(x) + x**2


    @cp.fuse()
    def fused_operation(x):
        return cp.sin(x) + cp.cos(x) + x**2


    print("\n" + "=" * 65)
    print("7. INTERMEDIATE ARRAYS AND OPERATION FUSION")
    print("=" * 65)

    N = 10**7
    x_gpu = cp.linspace(0.0, 10.0, N, dtype=cp.float32)

    # Benchmark the two implementations
    regular_time = benchmark(more_work_cupy, x_gpu, gpu=True)
    fused_time = benchmark(fused_operation, x_gpu, gpu=True)

    # Check that the results are numerically equivalent
    regular_result = more_work_cupy(x_gpu)
    fused_result = fused_operation(x_gpu)
    cp.cuda.Stream.null.synchronize()
    max_difference = cp.max(cp.abs(regular_result - fused_result)).get()

    print(f"Regular expression: {regular_time * 1e3:.3f} ms")
    print(f"Fused expression:   {fused_time * 1e3:.3f} ms")
    print(f"Maximum absolute difference: {float(max_difference):.3e}")

    print("\nNote: Fusion may reduce kernel launches and intermediate arrays.")
    print("However, it is not guaranteed to improve performance for every expression.")


# ------------------------------------------------------------
# 8. GPU memory and CuPy's memory pool
# ------------------------------------------------------------

def memory_experiment():

    print("\n" + "=" * 65)
    print("8. GPU MEMORY AND MEMORY POOL")
    print("=" * 65)

    free_bytes, total_bytes = cp.cuda.runtime.memGetInfo()
    pool = cp.get_default_memory_pool() # Get the default memory pool used by CuPy.

    print(f"GPU total memory: {total_bytes / 1024**3:.2f} GiB")
    print(f"GPU free memory:  {free_bytes / 1024**3:.2f} GiB")
    print(f"Pool used:        {pool.used_bytes() / 1024**2:.1f} MiB")
    print(f"Pool reserved:    {pool.total_bytes() / 1024**2:.1f} MiB")

    # Allocate a temporary array on the GPU.
    a = cp.empty((2048, 2048), dtype=cp.float32)
    print("\nAfter allocating a 2048 x 2048 float32 array:")
    print(f"Pool used:     {pool.used_bytes() / 1024**2:.1f} MiB")
    print(f"Pool reserved: {pool.total_bytes() / 1024**2:.1f} MiB")

    # Delete the array to free the memory. Note that CuPy keeps deleted memory in its pool for reuse.
    del a
    print("\nAfter deleting the array:")
    print(f"Pool used:     {pool.used_bytes() / 1024**2:.1f} MiB")
    print(f"Pool reserved: {pool.total_bytes() / 1024**2:.1f} MiB")

    # Allocate another array of the same size
    b = cp.empty((2048, 2048), dtype=cp.float32)
    print("\nAfter allocating another 2048 x 2048 float32 array:")
    print(f"Pool used:     {pool.used_bytes() / 1024**2:.1f} MiB")
    print(f"Pool reserved: {pool.total_bytes() / 1024**2:.1f} MiB")

    # Delete the second array to free the memory.
    del b
    print("\nAfter deleting the second array:")
    print(f"Pool used:     {pool.used_bytes() / 1024**2:.1f} MiB")
    print(f"Pool reserved: {pool.total_bytes() / 1024**2:.1f} MiB")

    # Allocate a larger array to demonstrate that the memory pool can grow.
    c = cp.empty((4096, 4096), dtype=cp.float32)
    print("\nAfter allocating a 4096 x 4096 float32 array:")
    print(f"Pool used:     {pool.used_bytes() / 1024**2:.1f} MiB")
    print(f"Pool reserved: {pool.total_bytes() / 1024**2:.1f} MiB*")
    print("*(The pool retains both the previous and the new array blocks: 16.0 + 64.0 = 80.0 MiB)")

    # Delete the larger array to free the memory.
    del c
    print("\nAfter deleting the larger array:")
    print(f"Pool used:     {pool.used_bytes() / 1024**2:.1f} MiB")
    print(f"Pool reserved: {pool.total_bytes() / 1024**2:.1f} MiB")

    # Release unused memory held by the memory pool.
    pool.free_all_blocks()

    print("\nAfter releasing unused memory:")
    print(f"Pool used:     {pool.used_bytes() / 1024**2:.1f} MiB")
    print(f"Pool reserved: {pool.total_bytes() / 1024**2:.1f} MiB")

# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

if __name__ == "__main__":

    # getting_started()
    # asynchronous_execution()
    # problem_size_experiment()
    # data_transfer_experiment()
    # reduction_experiment()
    # matrix_multiplication_experiment()
    # fusion_experiment()
    memory_experiment()
